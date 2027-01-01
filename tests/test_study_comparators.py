"""Common record format for external comparison methods. Synthetic only; no external method is trained or run."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lightshift import patchcore as pc
from lightshift.methods import pipeline as pl
from lightshift.splits import LeakageError
from lightshift.study import comparators as cp
from lightshift.study import design, runner, schemas, tables

SHA = "0" * 64
METHOD = {"name": "mean-colour", "role": "interface-check", "backbone": "none (mean colour)", "source": "this test file",
          "revision": "1", "license": "project code", "config_sha256": SHA, "weights_sha256": "", "trained": False,
          "augmentation_families": [], "test_time": "none", "differences": []}
ALPHA = 0.10


def colour(image):
    return np.asarray(image.convert("RGB"), float).mean((0, 1))


def colour_export(ask, images, **method):
    """Interface check: distance to the mean training colour. Not a comparison method."""
    centre = np.mean([colour(images[i]) for i in ask["groups"]["training"]], 0)
    scores = {g: {i: float(np.linalg.norm(colour(images[i]) - centre)) for i in ask["groups"][g]} for g in cp.SCORED}
    return cp.make_export(ask, METHOD | method, {"training": ask["groups"]["training"], "correction": []}, scores)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = runner.make_world(0)
        cls.where = (cls.world, "gamma", 3, 0, 0)
        cls.ask, cls.images = cp.request(*cls.where)
        cls.export = colour_export(cls.ask, cls.images)
        cls.record = cp.evaluate(cls.export, *cls.where, alpha=ALPHA)


class RequestTests(Base):
    def test_no_label_and_no_real_id(self):
        text = json.dumps(self.ask)
        for items in (self.world.source, self.world.pool, self.world.test_normal, self.world.test_defect):
            for image_id, _, _ in items:
                self.assertNotIn(image_id, text)
        self.assertEqual(set(self.ask), {"export_version", "dataset", "split_sha256", "family", "level", "seed", "draw",
                                         "groups"})
        self.assertNotIn("defect", text)

    def test_order_does_not_reveal_the_label(self):
        defect = {cp._neutral(self.ask["split_sha256"], i) for i, _, _ in self.world.test_defect}
        order = [i in defect for i in self.ask["groups"]["test"]]
        self.assertEqual(sum(order), 20)
        self.assertGreater(sum(a != b for a, b in zip(order, order[1:])), 5)

    def test_groups_are_disjoint_and_sized(self):
        ask, images = cp.request(self.world, "gamma", 3, 10, 20)
        self.assertEqual({g: len(ids) for g, ids in ask["groups"].items()},
                         {"training": 12, "source_calibration": 10, "correction": 10, "calibration": 20, "test": 40})
        self.assertEqual(len(images), 92)                    # no ID in two groups

    def test_repeatable_and_bound_to_the_condition(self):
        self.assertEqual(cp.request(*self.where)[0], self.ask)
        hashes = {cp._sha256(cp.request(self.world, f, lvl, 0, 20, d)[0])
                  for f, lvl, d in (("gamma", 3, 0), ("gamma", 2, 0), ("shade", 3, 0), ("gamma", 3, 1))}
        self.assertEqual(len(hashes), 4)


class PatchCoreThroughTheFormatTests(unittest.TestCase):
    """PatchCore passed as an external method gives the values of the existing runner."""

    def check(self, method, family, level, n_correction, n_calibration):
        world = runner.make_world(0)
        cell = design.Cell("baselines", method, family, level, n_correction, n_calibration)
        expected = runner.run_cells([cell], seeds=[0], draws=1, alpha=ALPHA, secondary=True)[0]
        where = (world, family, level, n_correction, n_calibration)
        ask, images = cp.request(*where)
        g = ask["groups"]
        det = pl.Detector(world.backbone, pl.method_by_name(method, include_optional=False), alpha=ALPHA, percentage=0.1,
                          seed=0, shrinkage=0.1, test_family=family)
        # The coreset depends on the order of the bank images, so they are given in the runner's order.
        training = [cp._neutral(ask["split_sha256"], i) for i, _, _ in world.source]
        self.assertEqual(sorted(training), g["training"])
        det.fit_source([images[i] for i in training], training,
                       source_calibration=[(i, images[i]) for i in g["source_calibration"]])
        source = dict(zip(det.source_calibration_ids, map(float, det.source_calibration_scores)))
        if n_correction:
            det.adapt([images[i] for i in g["correction"]], g["correction"])
        calibration = det.score([images[i] for i in g["calibration"]])[0] if n_calibration else []
        values, patches = det.score([images[i] for i in g["test"]])
        export = cp.make_export(ask, METHOD | {"name": "patchcore"}, {"training": training, "correction": g["correction"]},
                                {"source_calibration": source,
                                 "calibration": dict(zip(g["calibration"], map(float, calibration))),
                                 "test": dict(zip(g["test"], map(float, values)))})
        arrays = dict(zip(g["test"], pc.segmentation_maps(np.stack(patches), 64, 4.0)))
        got = cp.evaluate(json.loads(json.dumps(export)), *where, alpha=ALPHA, maps=arrays)
        self.assertEqual(set(got["metrics"]), set(expected["metrics"]))
        for key, value in expected["metrics"].items():
            if value is None:
                self.assertIsNone(got["metrics"][key])
            else:
                self.assertAlmostEqual(got["metrics"][key], value, places=12, msg=key)
        for key in ("family", "level", "seed", "draw", "n_correction", "n_calibration", "threshold_rule",
                    "undefined_metrics", "dataset", "evidence", "schema_version"):
            self.assertEqual(got[key], expected[key], key)
        return got

    def test_source_threshold(self):
        self.assertEqual(self.check("vanilla", "gamma", 3, 0, 0)["method"], "ext:patchcore")

    def test_target_threshold(self):
        self.assertEqual(self.check("B3", "brightness", 2, 0, 20)["method"], "ext:patchcore+B3")

    def test_target_correction_and_threshold(self):
        self.check("B2a+B3", "shade", 3, 10, 20)

    def test_moved_pixels(self):
        self.assertIsNone(self.check("vanilla", "perspective", 1, 0, 0)["metrics"]["au_pro_030"])


class RecordTests(Base):
    def test_record_survives_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "export.json"
            path.write_text(json.dumps(self.export), encoding="utf-8")
            again = cp.evaluate(cp.read_export(path, self.ask), *self.where, alpha=ALPHA)
            self.assertEqual(again, self.record)
            records = schemas.write_jsonl(Path(tmp) / "r.jsonl", [self.record])
            self.assertEqual(schemas.read_jsonl(records), [self.record])

    def test_computed_fields(self):
        block = self.record["comparator"]
        self.assertEqual((block["alpha"], block["training_images"], block["tested_family_seen"]), (ALPHA, 12, False))
        self.assertEqual(block["export_sha256"], cp._sha256(self.export))
        self.assertEqual(self.record["evidence"], schemas.SYNTHETIC_EVIDENCE)
        self.assertEqual(self.record["undefined_metrics"], {"au_pro_030": cp.NO_MAPS, "au_pro_005": cp.NO_MAPS})
        seen = cp.evaluate(colour_export(self.ask, self.images, augmentation_families=["gamma"]), *self.where, alpha=ALPHA)
        self.assertTrue(seen["comparator"]["tested_family_seen"])

    def test_threshold_ignores_the_test_scores(self):
        other = copy.deepcopy(self.export)
        other["scores"]["test"] = {i: -v for i, v in other["scores"]["test"].items()}
        changed = cp.evaluate(other, *self.where, alpha=ALPHA)
        self.assertEqual(changed["metrics"]["threshold"], self.record["metrics"]["threshold"])
        self.assertNotEqual(changed["metrics"]["auroc"], self.record["metrics"]["auroc"])
        self.assertNotEqual(changed["comparator"]["export_sha256"], self.record["comparator"]["export_sha256"])

    def test_tables_mark_external_methods(self):
        planned = cp.not_run("planned-method", "C1", "gamma", 3, 0, 0, 0, "no authorization")
        rows = {r["method"]: r for r in tables.summarize([self.record, planned])}
        for row in rows.values():
            self.assertEqual(row["note"], tables.EXTERNAL_NOTE)
        self.assertEqual((rows["ext:planned-method"]["run"], rows["ext:planned-method"]["not_run_reason"]),
                         (0, "no authorization"))


class NoComparisonTests(Base):
    """An implemented interface is not a comparison: real comparators can only be recorded as NOT RUN."""

    def test_real_or_trained_methods_cannot_run(self):
        for change in ({"role": "C1"}, {"role": "C2"}, {"trained": True, "weights_sha256": SHA}):
            with self.assertRaises(schemas.ComparisonNotAuthorized):
                cp.evaluate(colour_export(self.ask, self.images, **change), *self.where, alpha=ALPHA)
            with self.assertRaises(schemas.ComparisonNotAuthorized):
                schemas.validate(self.record | {"comparator": self.record["comparator"] | change})

    def test_not_run_claims_nothing_else(self):
        rec = cp.not_run("planned-method", "C2", "gamma", 3, 0, 10, 20, "no authorization")
        self.assertEqual((rec["status"], rec["metrics"], rec["comparator"]),
                         ("NOT RUN", {}, {"name": "planned-method", "role": "C2"}))
        with self.assertRaises(ValueError):
            cp.not_run("planned-method", "C2", "gamma", 3, 0, 10, 20, "")
        with self.assertRaises(ValueError):
            schemas.validate(rec | {"comparator": self.record["comparator"] | rec["comparator"]})

    def test_real_datasets_stay_refused(self):
        for dataset in schemas.REAL_DATASETS:
            with self.assertRaises(schemas.RealExperimentNotAuthorized):
                schemas.validate(self.record | {"dataset": dataset})


class ExportRefusalTests(Base):
    def changed(self, edit):
        out = copy.deepcopy(self.export)
        edit(out)
        return out

    def test_bad_exports(self):
        test = self.ask["groups"]["test"]
        edits = {
            "other request": lambda e: e.update(request_sha256=SHA),
            "version": lambda e: e.update(export_version=2),
            "own threshold": lambda e: e.update(threshold=1.0),
            "labels": lambda e: e["scores"].update(labels={}),
            "missing image": lambda e: e["scores"]["test"].pop(test[0]),
            "extra image": lambda e: e["scores"]["test"].update(new=1.0),
            "missing group": lambda e: e["scores"].pop("source_calibration"),
            "nan": lambda e: e["scores"]["test"].update({test[0]: float("nan")}),
            "infinite": lambda e: e["scores"]["test"].update({test[0]: float("inf")}),
            "text score": lambda e: e["scores"]["test"].update({test[0]: "1"}),
            "boolean score": lambda e: e["scores"]["test"].update({test[0]: True}),
            "image twice": lambda e: e["used_ids"]["training"].append(e["used_ids"]["training"][0]),
            "no licence": lambda e: e["method"].update(license=" "),
            "missing field": lambda e: e["method"].pop("revision"),
            "unknown field": lambda e: e["method"].update(auroc=1.0),
            "adapts on the test set": lambda e: e["method"].update(test_time="test-set"),
            "unknown family": lambda e: e["method"].update(augmentation_families=["fog"]),
            "bad hash": lambda e: e["method"].update(config_sha256="abc"),
            "unknown role": lambda e: e["method"].update(role="C3"),
        }
        for name, edit in edits.items():
            with self.subTest(name), self.assertRaises(ValueError):
                cp.evaluate(self.changed(edit), *self.where, alpha=ALPHA)

    def test_fitting_on_another_group_is_a_leak(self):
        for group in ("test", "source_calibration"):
            for used in ("training", "correction"):
                bad = self.changed(lambda e: e["used_ids"].update({used: [self.ask["groups"][group][0]]}))
                with self.assertRaises(LeakageError):
                    cp.evaluate(bad, *self.where, alpha=ALPHA)

    def test_calibration_images_cannot_correct(self):
        where = (self.world, "gamma", 3, 10, 20)
        ask, images = cp.request(*where)
        export = colour_export(ask, images)
        cp.evaluate(export, *where, alpha=ALPHA)
        export["used_ids"]["correction"] = ask["groups"]["calibration"][:1]
        with self.assertRaises(LeakageError):
            cp.evaluate(export, *where, alpha=ALPHA)

    def test_another_condition_or_draw_is_refused(self):
        for where in ((self.world, "gamma", 2, 0, 0), (self.world, "shade", 3, 0, 0), (self.world, "gamma", 3, 0, 0, 1),
                      (runner.make_world(1), "gamma", 3, 0, 0), (runner.make_world(0, n_pool=50), "gamma", 3, 0, 0)):
            with self.assertRaises(ValueError):
                cp.evaluate(self.export, *where, alpha=ALPHA)

    def test_maps_must_cover_the_test_set(self):
        maps = {i: np.zeros((64, 64)) for i in self.ask["groups"]["test"]}
        cp.evaluate(self.export, *self.where, alpha=ALPHA, maps=maps)
        maps.popitem()
        with self.assertRaises(ValueError):
            cp.evaluate(self.export, *self.where, alpha=ALPHA, maps=maps)


class SchemaTests(Base):
    def test_block_and_name_go_together(self):
        plain = {k: v for k, v in self.record.items() if k != "comparator"}
        block = self.record["comparator"]
        for bad in (plain, self.record | {"qr": "baselines"}, self.record | {"method": "vanilla"},
                    plain | {"qr": "baselines"}, self.record | {"method": "ext:other"},
                    self.record | {"method": "ext:mean-colour+B3"}, self.record | {"layers": ["layer2"]},
                    self.record | {"coreset_percentage": 0.1}, self.record | {"threshold_rule": "target-conformal"},
                    {k: v for k, v in self.record.items() if k != "split_sha256"},
                    self.record | {"comparator": block | {"alpha": 1.5}},
                    self.record | {"comparator": block | {"tested_family_seen": True}},
                    self.record | {"comparator": block | {"training_images": True}},
                    self.record | {"comparator": block | {"export_sha256": ""}},
                    self.record | {"comparator": {k: v for k, v in block.items() if k != "source"}}):
            with self.assertRaises(ValueError):
                schemas.validate(copy.deepcopy(bad))

    def test_patchcore_records_do_not_change(self):
        cell = design.Cell("qr3", "vanilla", "gamma", 3, 0, 0)
        rec = runner.run_cells([cell], seeds=[0], draws=1, alpha=ALPHA)[0]
        self.assertEqual(set(rec), set(schemas.REQUIRED))
        self.assertEqual(rec["schema_version"], 1)


if __name__ == "__main__":
    unittest.main()
