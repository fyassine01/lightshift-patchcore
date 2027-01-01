"""Delivery integration checks: dependency declarations, Docker context, demo workflow, frontend wiring.

No image is built, no network is used, no dataset is read.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from importlib import metadata
from pathlib import Path

import yaml

from lightshift.paths import ROOT_DIR

WORKFLOWS = ROOT_DIR / ".github" / "workflows"


def pins(path: Path) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name, _, version = line.partition("==")
            out[name.strip().lower().replace("_", "-")] = version.strip()
    return out


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def requirement_closure(roots) -> set:
    """Installed distributions reachable from `roots` through their declared (non-extra) requirements."""
    seen, stack = set(), [norm(r) for r in roots]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        try:
            reqs = metadata.requires(name) or []
        except metadata.PackageNotFoundError:
            continue
        for req in reqs:
            if "extra ==" in req:
                continue
            stack.append(norm(re.split(r"[ ;<>=!~\[(]", req, maxsplit=1)[0]))
    return seen


class DependencyTests(unittest.TestCase):
    def test_api_image_requirements_use_the_project_pins(self):
        api = pins(ROOT_DIR / "requirements-api.txt")
        project = {**pins(ROOT_DIR / "requirements.txt"), **pins(ROOT_DIR / "requirements-service.txt")}
        for name, version in api.items():
            self.assertEqual(project.get(name), version, name)
        dockerfile = (ROOT_DIR / "docker" / "api.Dockerfile").read_text(encoding="utf-8")
        for name in ("torch", "torchvision"):
            self.assertIn(f"{name}=={project[name]}", dockerfile)
        self.assertIn("--index-url https://download.pytorch.org/whl/cpu", dockerfile)

    def test_api_import_closure_is_declared_for_the_image(self):
        code = ("import json, sys; from lightshift.service.api import create_app, Settings; "
                "import app.api_v2, lightshift.study.runner, lightshift.study.design, lightshift.study.tables; print(json.dumps(sorted({m.split('.')[0] for m in sys.modules})))")
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "LIGHTSHIFT_STORE_DIR": tmp, "LIGHTSHIFT_LOG_LEVEL": "WARNING"}
            out = subprocess.run([sys.executable, "-c", code], cwd=ROOT_DIR, env=env, capture_output=True,
                                 text=True, check=True).stdout
        modules = set(json.loads(out.strip().splitlines()[-1])) - set(sys.stdlib_module_names)
        dist_of = metadata.packages_distributions()
        imported = {norm(d) for m in modules for d in dist_of.get(m, [])} - {"lightshift-patchcore"}
        declared = set(pins(ROOT_DIR / "requirements-api.txt")) | {"torch", "torchvision"}
        undeclared = imported - requirement_closure(declared)
        # A library may import an optional package when it happens to be installed here (torch.hub -> tqdm,
        # anyio -> sniffio, numpy.f2py -> charset_normalizer, joblib/loky -> psutil). The image needs only
        # what the API REQUIRES: import it again with every undeclared top-level module blocked.
        blocked = sorted({m for m in modules for d in dist_of.get(m, []) if norm(d) in undeclared})
        block = (f"import sys\nfor _m in {blocked!r}:\n    sys.modules[_m] = None\n")
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "LIGHTSHIFT_STORE_DIR": tmp, "LIGHTSHIFT_LOG_LEVEL": "WARNING"}
            r = subprocess.run([sys.executable, "-c", block + code.replace("; ", "\n")], cwd=ROOT_DIR, env=env,
                               capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, f"the API needs an undeclared package {sorted(undeclared)}:\n{r.stderr[-2000:]}")
        self.assertLessEqual(undeclared, {"tqdm", "sniffio", "charset-normalizer", "psutil"},
                             "new optional import: check that the image really does not need it, then list it here")
        # Negative control: blocking a package the API really needs must make the same import fail.
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "LIGHTSHIFT_STORE_DIR": tmp, "LIGHTSHIFT_LOG_LEVEL": "WARNING"}
            control = subprocess.run([sys.executable, "-c", "import sys\nsys.modules['numpy'] = None\n" +
                                      code.replace("; ", "\n")], cwd=ROOT_DIR, env=env, capture_output=True, text=True)
        self.assertNotEqual(control.returncode, 0, "blocking numpy did not break the import: the check is vacuous")

    def test_docker_context_contains_what_the_image_copies(self):
        ignore = (ROOT_DIR / ".dockerignore").read_text(encoding="utf-8").splitlines()
        for pattern in ("*", "!src/**", "!app/**", "!requirements*.txt"):
            self.assertIn(pattern, ignore)
        dockerfile = (ROOT_DIR / "docker" / "api.Dockerfile").read_text(encoding="utf-8")
        copies = re.findall(r"^COPY (\S+)", dockerfile, flags=re.M)
        self.assertEqual(copies, ["requirements-api.txt", "src", "app"])
        self.assertNotIn("results", dockerfile)
        self.assertNotIn("artifacts", dockerfile)


class DemoWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.data = yaml.safe_load((WORKFLOWS / "synthetic-demo.yml").read_text(encoding="utf-8"))
        self.steps = self.data["jobs"]["demo"]["steps"]
        self.runs = [s.get("run", "") for s in self.steps]

    def test_triggers_and_scripts(self):
        self.assertEqual(self.data[True], ["push", "pull_request"])      # PyYAML reads the key `on` as True
        scripts = set(re.findall(r"(scripts/\w+\.py|experiments/\w+\.py)", " ".join(self.runs)))
        self.assertEqual(scripts, {"scripts/check_worktree.py", "scripts/demo_synthetic.py",
                                   "scripts/smoke_multiworker.py"})

    def test_demo_is_surrounded_by_non_mutation_checks(self):
        joined = "\n".join(self.runs)
        snap = joined.index("check_worktree.py snapshot")
        demo = joined.index("demo_synthetic.py")
        verify = joined.index("check_worktree.py verify")
        self.assertLess(snap, demo)
        self.assertLess(demo, verify)
        self.assertIn('--out "$RUNNER_TEMP/demo"', joined)
        self.assertIn("git diff --exit-code --stat", joined)
        self.assertIn("docker compose config --quiet", joined)
        self.assertNotIn("docker compose up", joined)
        self.assertNotIn("docker build", joined)


class FrontendTests(unittest.TestCase):
    def test_every_element_used_by_the_script_exists(self):
        html = (ROOT_DIR / "app" / "static" / "v2" / "index.html").read_text(encoding="utf-8")
        js = (ROOT_DIR / "app" / "static" / "v2" / "app.js").read_text(encoding="utf-8")
        ids = set(re.findall(r'\bid="([^"]+)"', html))
        used = set(re.findall(r'\$\("#([\w-]+)"\)', js))
        self.assertTrue(used)
        self.assertEqual(used - ids, set())
        for tab in re.findall(r'data-tab="([\w-]+)"', html):
            self.assertIn(f"tab-{tab}", ids)
        for ref in re.findall(r'(?:src|href)="/static/([\w.]+)"', html):
            self.assertTrue((ROOT_DIR / "app" / "static" / "v2" / ref).is_file(), ref)

    def test_no_external_resource_is_loaded(self):
        for name in ("index.html", "app.js", "style.css"):
            text = (ROOT_DIR / "app" / "static" / "v2" / name).read_text(encoding="utf-8")
            self.assertNotRegex(text, r"(src|href)=\"https?://")
            self.assertNotIn("fetch(\"http", text)


if __name__ == "__main__":
    unittest.main()
