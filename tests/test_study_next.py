"""QR3-QR6 infrastructure (design, schema, synthetic runners, tables, tracking, CLI). Synthetic only."""
import json
import tempfile
import unittest
from pathlib import Path

from experiments import next_study
from lightshift import tracking
from lightshift.study import design, runner, schemas, tables


class DesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = design.load_study()

    def test_values_come_from_the_frozen_protocol(self):
        self.assertEqual(self.study["resolved"]["alpha"], 0.10)
        self.assertEqual(self.study["resolved"]["seeds"], [0, 1, 2, 3, 4])
        self.assertEqual(self.study["status"], "draft")

    def test_cell_counts(self):
        self.assertEqual(len(design.qr3_cells(self.study)), 16 * 16)
        qr4 = design.qr4_cells(self.study)
        b3 = [c for c in qr4 if c.qr == "qr4-b3"]
        self.assertEqual(sorted(c.n_calibration for c in b3), [0, 1, 5, 9, 19, 20, 30, 50])
        self.assertEqual(sorted(c.n_calibration for c in b3 if c.status == design.NOT_RUN), [0, 1, 5])
        self.assertTrue(all("protocol P2" in c.reason for c in b3 if c.status == design.NOT_RUN))
        b2 = [c for c in qr4 if c.qr == "qr4-b2"]
        self.assertEqual(sorted({c.n_correction for c in b2}), [0, 1, 2, 5, 10, 20, 50])
        qr6 = design.qr6_cells(self.study)
        self.assertEqual(len(qr6), 5 * (2 * 3 + 2))
        self.assertEqual(sum(c.status == design.NOT_RUN for c in qr6), 10)

    def test_pixel_metrics_not_run_for_perspective(self):
        self.assertEqual(design.pixel_metrics_status("perspective")[0], design.NOT_RUN)
        self.assertEqual(design.pixel_metrics_status("blur")[0], design.RUN)

    def test_check_study_refusals(self):
        bad = json.loads(json.dumps(self.study))
        bad["status"] = "frozen"
        with self.assertRaises(ValueError):
            design.check_study(bad)
        bad = json.loads(json.dumps(self.study))
        bad["qr4"]["draws_min"] = 5
        with self.assertRaises(ValueError):
            design.check_study(bad)
        self.assertEqual(self.study["decisions"]["status"], "preliminary")
        bad = json.loads(json.dumps(self.study))
        bad["decisions"]["status"] = "frozen"
        with self.assertRaises(ValueError):
            design.check_study(bad)
        bad = json.loads(json.dumps(self.study))
        bad["decisions"]["api_alpha"] = 0.05
        with self.assertRaises(ValueError):
            design.check_study(bad)


class SchemaTests(unittest.TestCase):
    def good(self, **kw):
        base = dict(qr="qr4-b3", method="B3", family="brightness", level=2, seed=0, draw=0, n_correction=0,
                    n_calibration=20, metrics={"fpr": 0.1, "recall": 0.9, "threshold": 1.0})
        base.update(kw)
        return schemas.record(**base)

    def test_valid_record(self):
        self.assertEqual(self.good()["evidence"], schemas.SYNTHETIC_EVIDENCE)

    def test_real_datasets_are_refused(self):
        for name in schemas.REAL_DATASETS:
            with self.assertRaises(schemas.RealExperimentNotAuthorized):
                self.good(dataset=name)
        with self.assertRaises(schemas.RealExperimentNotAuthorized):
            runner.make_world(0, dataset="visa")

    def test_not_run_needs_a_reason_and_no_metrics(self):
        with self.assertRaises(ValueError):
            self.good(status="NOT RUN", metrics={})
        with self.assertRaises(ValueError):
            self.good(status="NOT RUN", reason="x")
        self.assertEqual(self.good(status="NOT RUN", reason="x", metrics={})["status"], "NOT RUN")

    def test_types_and_metrics_are_checked(self):
        with self.assertRaises(ValueError):
            self.good(level=True)
        with self.assertRaises(ValueError):
            self.good(metrics={"fpr": 0.1})
        rec = self.good()
        rec["extra"] = 1
        with self.assertRaises(ValueError):
            schemas.validate(rec)


class RunnerTests(unittest.TestCase):
    def test_world_groups_are_disjoint_by_id_and_content(self):
        from lightshift.splits import LeakageError
        world = runner.make_world(0)
        leaked = runner.World(**{**world.__dict__, "pool": world.pool + world.test_normal[:1]})
        with self.assertRaises(LeakageError):
            runner.check_world(leaked)
        renamed = [("pool-renamed", im, m) for _, im, m in world.test_normal[:1]]
        with self.assertRaises(LeakageError):           # same image under another id
            runner.check_world(runner.World(**{**world.__dict__, "pool": world.pool + renamed}))

    def test_qr3_cells_end_to_end(self):
        study = design.load_study()
        names = {"vanilla", "B1", "B2a+B3", "B2b+B3", "B2c+B3", "B1+B3"}
        cells = [c for c in design.qr3_cells(study) if c.method in names
                 and (c.family, c.level) in {("reference", 0), ("gamma", 3)}]
        raw = []
        records = runner.run_cells(cells, seeds=[0], draws=1, alpha=0.10, raw=raw)
        self.assertEqual(len(records), len(cells))
        self.assertTrue(all(r["status"] == "RUN" for r in records))
        self.assertEqual(len(raw), len(records))
        self.assertEqual(len(raw[0]["scores"]), 40)
        rows = tables.summarize(records)
        self.assertIn("SYNTHETIC DATA", tables.markdown(rows))
        flagged = {(r["method"], r["family"]) for r in rows if r["note"] == tables.REFERENCE_B1_NOTE}
        self.assertEqual(flagged, {("B1", "reference"), ("B1+B3", "reference")})

    def test_qr4_not_run_cells_and_identity_origin(self):
        study = design.load_study()
        cells = [c for c in design.qr4_cells(study)
                 if (c.qr == "qr4-b3" and c.n_calibration in (5, 9)) or (c.qr == "qr4-b2" and c.n_correction in (0, 2)
                                                                       and c.method == "B2a+B3")]
        records = runner.run_cells(cells, seeds=[0], draws=2, alpha=0.10)
        not_run = [r for r in records if r["status"] == "NOT RUN"]
        self.assertEqual(len(not_run), 1)
        self.assertEqual(not_run[0]["n_calibration"], 5)
        self.assertEqual(len(records), 1 + 3 * 2)

    def test_qr5_costs_fixed_budget(self):
        from lightshift.methods.pipeline import MethodSpec
        recs = runner.run_costs([MethodSpec(), MethodSpec(b1=True), MethodSpec(b2="b2a", b3=True)],
                                alpha=0.10, repeats=1)
        rows = {r["method"]: r["metrics"] for r in recs}
        self.assertEqual(rows["vanilla"]["bank_rows"], rows["B1"]["bank_rows"])
        self.assertGreater(rows["B2a+B3"]["b3_calibration_s"], 0)
        self.assertGreater(rows["vanilla"]["latency_p95_ms"], 0)


class TrackingAndCliTests(unittest.TestCase):
    def test_local_tracker_records_commit_config_and_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = tracking.Tracker("local", root=tmp, experiment="t")
            with t.run("r", seed=3, config={"a": 1}, groups={"calibration": ["x", "y"]}) as run:
                run.log_metrics({"fpr": 0.1}, step=0)
                run.log_dict({"scores": [1.0, 2.0]}, "raw_scores.json")
            runs = tracking.list_local_runs(tmp, "t")
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["status"], "FINISHED")
            self.assertIn("git_commit", runs[0]["tags"])
            self.assertIn("config_sha256", runs[0]["tags"])
            run_dir = next((Path(tmp) / "t").iterdir())
            record = json.loads((run_dir / "artifacts" / "run_record.json").read_text(encoding="utf-8"))
            self.assertEqual(record["groups"], {"calibration": ["x", "y"]})
            self.assertTrue((run_dir / "artifacts" / "raw_scores.json").is_file())

    def test_failed_run_is_marked(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = tracking.Tracker("local", root=tmp, experiment="t")
            with self.assertRaises(RuntimeError):
                with t.run("r", seed=0, config={}):
                    raise RuntimeError("boom")
            self.assertEqual(tracking.list_local_runs(tmp, "t")[0]["status"], "FAILED")

    @unittest.skipIf(tracking.mlflow_available(), "MLflow installed: the missing-backend refusal does not apply")
    def test_mlflow_backend_refused_when_missing(self):
        with self.assertRaises(RuntimeError):
            tracking.Tracker("mlflow", root=".")

    def test_cli_refuses_real_datasets(self):
        self.assertEqual(next_study.main(["--dataset", "visa", "--qr", "qr5"]), 2)

    def test_cli_qr5_writes_records_tables_and_tracking(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(next_study.main(["--qr", "qr5", "--out", tmp, "--tracker", "local"]), 0)
            out = Path(tmp)
            self.assertTrue(schemas.read_jsonl(out / "records_qr5.jsonl"))
            self.assertTrue((out / "summary_qr5.md").read_text(encoding="utf-8").startswith("> SYNTHETIC DATA"))
            runs = tracking.list_local_runs(out / "tracking", "LightShift-PatchCore-next")
            self.assertEqual(runs[0]["status"], "FINISHED")


if __name__ == "__main__":
    unittest.main()
