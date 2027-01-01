"""CI separation (D13) and the Stage 3 review decisions C and D.

Mandatory CI is non-mutating (tracked changes, new untracked and new ignored files all fail it); legacy v1
reporting is a separate manual workflow that fails on any mismatch. The workflows are only parsed; the
comparison and worktree scripts run on temporary files and a temporary git repository. No legacy script
is run. PyYAML is a declared test dependency: these tests import it unconditionally (never skipped).
"""
import importlib.util
import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import yaml

from lightshift.paths import ROOT_DIR

WORKFLOWS = ROOT_DIR / ".github" / "workflows"
LEGACY_SCRIPTS = ("evaluate_pilot.py", "summarize_categories.py", "paired_tests.py", "lighting_drift.py",
                  "grid_calibration_study.py", "make_report.py")
UNITTEST = "python -m unittest discover -s tests -t . -v"


def load_workflow(name):
    data = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    data["on"] = data.pop(True, data.get("on"))          # YAML 1.1 reads the key `on` as True
    return data


def steps(workflow):
    return [step for job in workflow["jobs"].values() for step in job["steps"]]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT_DIR / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DependencyTests(unittest.TestCase):
    def test_pyyaml_is_a_declared_test_dependency_installed_by_ci(self):
        lines = (ROOT_DIR / "requirements-test.txt").read_text(encoding="utf-8").split()
        self.assertEqual(lines, ["PyYAML==6.0.5"])                       # exact pin (Stage 4 adjustment 1)
        self.assertEqual(yaml.__version__, "6.0.5")                       # the pinned version is the one tested
        install = [s["run"] for s in steps(load_workflow("verify.yml")) if "pip install -r" in s.get("run", "")]
        self.assertEqual(len(install), 1)
        self.assertIn("-r requirements-test.txt", install[0])


class MandatoryWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.workflow = load_workflow("verify.yml")
        self.runs = [s["run"].strip() for s in steps(self.workflow) if "run" in s]

    def test_triggers_and_no_legacy_scripts(self):
        self.assertEqual(sorted(self.workflow["on"]), ["pull_request", "push"])
        text = "\n".join(self.runs)
        for script in LEGACY_SCRIPTS:
            self.assertNotIn(script, text)
        self.assertNotIn("experiments/", text)
        scripts = {w for r in self.runs for w in r.split() if w.startswith("scripts/")}
        self.assertEqual(scripts, {"scripts/check_worktree.py"})

    def test_non_mutation_checks_surround_the_tests(self):
        i = self.runs.index(UNITTEST)
        self.assertTrue(self.runs[i - 1].startswith("python scripts/check_worktree.py snapshot"))
        self.assertEqual(self.runs[i + 1], "git diff --exit-code --stat")
        self.assertTrue(self.runs[i + 2].startswith("python scripts/check_worktree.py verify"))
        self.assertIn("--strict", self.runs[i + 2])
        self.assertEqual(len(self.runs), i + 3)                          # nothing runs after the checks
        self.assertNotIn("continue-on-error", json.dumps(steps(self.workflow)))


class LegacyWorkflowTests(unittest.TestCase):
    def test_manual_only_scratch_copy_and_fails_on_mismatch(self):
        legacy = load_workflow("legacy-reporting.yml")
        self.assertEqual(legacy["on"], {"workflow_dispatch": None})     # manual, and no input at all
        all_steps = steps(legacy)
        paths = [s["with"]["path"] for s in all_steps if s.get("uses", "").startswith("actions/checkout")]
        self.assertEqual(paths, ["committed", "scratch"])
        scripted = [s for s in all_steps if any(x in s.get("run", "") for x in LEGACY_SCRIPTS)]
        self.assertEqual(len(scripted), 1)
        self.assertEqual(scripted[0]["working-directory"], "scratch")
        for script in LEGACY_SCRIPTS:
            self.assertIn(f"python experiments/{script}", scripted[0]["run"])
        compare = [s for s in all_steps if "compare_legacy_outputs.py" in s.get("run", "")]
        self.assertEqual(len(compare), 1)
        self.assertIn("--committed committed --regenerated scratch", compare[0]["run"])
        self.assertNotIn("allow-mismatch", json.dumps(all_steps))
        self.assertNotIn("continue-on-error", json.dumps(all_steps))


class CompareScriptTests(unittest.TestCase):
    def setUp(self):
        self.module = load_script("compare_legacy_outputs")
        self.tmp = tempfile.TemporaryDirectory()
        self.a, self.b = Path(self.tmp.name) / "committed", Path(self.tmp.name) / "scratch"

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, root, name, text, newline="\n"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.replace("\n", newline).encode("utf-8"))

    def run_main(self, args):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return self.module.main(args)

    def test_statuses(self):
        files = ("same.csv", "crlf.csv", "num.csv", "text.csv", "shape.csv", "gone.csv", "notregen.csv")
        self.write(self.a, "same.csv", "x,y\n1,2\n")
        self.write(self.b, "same.csv", "x,y\n1,2\n")
        self.write(self.a, "crlf.csv", "x,y\n1,2\n")
        self.write(self.b, "crlf.csv", "x,y\n1,2\n", newline="\r\n")
        self.write(self.a, "num.csv", "x,y\n1,2.0\n3,nan\n")
        self.write(self.b, "num.csv", "x,y\n1,2.5\n3,nan\n")
        self.write(self.a, "text.csv", "x\nPASS\n")
        self.write(self.b, "text.csv", "x\nFAIL\n")
        self.write(self.a, "shape.csv", "x\n1\n")
        self.write(self.b, "shape.csv", "x\n1\n2\n")
        self.write(self.b, "gone.csv", "x\n")
        self.write(self.a, "notregen.csv", "x\n")
        out = self.module.compare(self.a, self.b, files)
        status = {f: r["status"] for f, r in out["files"].items()}
        self.assertEqual(status, {"same.csv": "identical", "crlf.csv": "identical", "num.csv": "differs",
                                  "text.csv": "differs", "shape.csv": "differs", "gone.csv": "missing committed file",
                                  "notregen.csv": "not regenerated"})
        self.assertEqual(out["files"]["num.csv"]["max_abs_numeric_difference"], 0.5)
        self.assertEqual(out["files"]["text.csv"]["non_numeric_differences"], 1)
        self.assertEqual(sorted(out["mismatches"]), sorted(files[2:]))

    def test_mismatch_fails_by_default_override_is_explicit(self):
        report = Path(self.tmp.name) / "report.json"
        args = ["--committed", str(self.a), "--regenerated", str(self.b), "--report", str(report)]
        self.assertEqual(self.run_main(args), 1)                           # nothing regenerated: mismatch
        self.assertEqual(len(json.loads(report.read_text(encoding="utf-8"))["files"]), len(self.module.LEGACY_CSVS))
        self.assertEqual(self.run_main(args + ["--allow-mismatch"]), 0)    # local diagnostic override only
        for f in self.module.LEGACY_CSVS:
            self.write(self.a, f, "x\n1\n")
            self.write(self.b, f, "x\n1\n")
        self.assertEqual(self.run_main(args), 0)
        self.write(self.b, self.module.LEGACY_CSVS[0], "x\n2\n")
        self.assertEqual(self.run_main(args), 1)
        with self.assertRaises(SystemExit):
            self.run_main(args + ["--fail-on-mismatch"])                    # old flag removed


class WorktreeCheckTests(unittest.TestCase):
    """scripts/check_worktree.py on a temporary git repository (synthetic files only)."""

    def setUp(self):
        self.module = load_script("check_worktree")
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name) / "repo"
        self.repo.mkdir()
        self.git("init", "-q")
        (self.repo / ".gitignore").write_text("outputs/\n__pycache__/\n", encoding="utf-8")
        (self.repo / "tracked.txt").write_text("a\n", encoding="utf-8")
        (self.repo / "outputs").mkdir()
        (self.repo / "outputs" / "old.npz").write_bytes(b"0")
        self.git("add", ".gitignore", "tracked.txt")
        self.git("-c", "user.name=test", "-c", "user.email=test@invalid", "commit", "-q", "-m", "fixture")
        self.state = Path(self.tmp.name) / "before.json"

    def tearDown(self):
        self.tmp.cleanup()

    def git(self, *args):
        subprocess.run(["git", "-c", "core.autocrlf=false", *args], cwd=self.repo, check=True, capture_output=True)

    def snapshot(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(self.module.main(["snapshot", str(self.state), "--repo", str(self.repo)]), 0)

    def check(self, strict=True):
        args = ["verify", str(self.state), "--repo", str(self.repo)] + (["--strict"] if strict else [])
        with redirect_stdout(io.StringIO()):
            return self.module.main(args)

    def test_clean_run_passes_and_bytecode_is_ignored(self):
        self.snapshot()
        (self.repo / "__pycache__").mkdir()
        (self.repo / "__pycache__" / "m.cpython-312.pyc").write_bytes(b"0")
        self.assertEqual(self.check(), 0)

    def test_tracked_change_fails(self):
        self.snapshot()
        (self.repo / "tracked.txt").write_text("b\n", encoding="utf-8")
        self.assertEqual(self.check(), 1)

    def test_new_untracked_file_fails(self):
        self.snapshot()
        (self.repo / "left_behind.json").write_text("{}", encoding="utf-8")
        self.assertEqual(self.check(), 1)

    def test_new_ignored_file_inside_an_existing_ignored_folder_fails(self):
        self.snapshot()
        (self.repo / "outputs" / "milestone3").mkdir()
        (self.repo / "outputs" / "milestone3" / "x.npz").write_bytes(b"0")
        self.assertEqual(self.check(), 1)

    def test_strict_requires_a_clean_start(self):
        (self.repo / "untracked_at_start.txt").write_text("x", encoding="utf-8")
        self.snapshot()
        self.assertEqual(self.check(strict=True), 1)
        self.assertEqual(self.check(strict=False), 0)                    # local developer trees


if __name__ == "__main__":
    unittest.main()
