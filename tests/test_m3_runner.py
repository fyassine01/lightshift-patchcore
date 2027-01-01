"""Milestone 3 pilot runner end to end on synthetic objects (tiny random backbone, temporary directories).

No benchmark file is opened: SyntheticDataset generates every image and mask in memory.
"""
import csv
import importlib.util
import io
import json
import os
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torchvision.models.resnet import BasicBlock, ResNet

from lightshift import metrics
from lightshift import patchcore as pc
from lightshift.conformal import conformal_threshold
from lightshift.paths import ROOT_DIR
from lightshift.pilot import access, analysis, artifacts, features, resources, runner
from lightshift.pilot import transforms as pt

SIZES = {"source_calibration": 9, "target_pool": 4}   # 9: conformal minimum at alpha 0.10
SEEDS = [0, 1]
OBJECTS = {"alpha": {"train": 20, "test_normal": 4, "test_anomalous": 4},
           "beta": {"train": 20, "test_normal": 3, "test_anomalous": 3, "mask_encoding": "0/1", "greyscale": True}}


def tiny_backbone():
    torch.manual_seed(0)
    return ResNet(BasicBlock, [1, 1, 1, 1]).eval()


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT_DIR / "experiments" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class RunnerEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.git, cls.ext = cls.root / "git", cls.root / "ext"
        cls.backbone = tiny_backbone()
        cls.dataset = runner.SyntheticDataset(OBJECTS)
        quiet = lambda *a, **k: None  # noqa: E731
        cls.summary = {
            "alpha": runner.run_object(cls.dataset, "alpha", seeds=SEEDS, backbone=cls.backbone, git_dir=cls.git,
                                       external_dir=cls.ext, sizes=SIZES, batch_size=8, expected_raw_shapes=None,
                                       log=quiet),
            "beta": runner.run_object(cls.dataset, "beta", seeds=SEEDS, backbone=cls.backbone, git_dir=cls.git,
                                      external_dir=cls.ext, sizes=SIZES, batch_size=8, greyscale=True,
                                      with_pixel=False, expected_raw_shapes=None, log=quiet)}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_outputs_and_storage_rules(self):
        expected = {"manifest.csv", "scores.csv", "metrics.csv", "drift_statistics.npz", "drift.csv",
                    "external_manifest.json", "run_record.json"}
        for obj in OBJECTS:
            git_files = {p.name for p in (self.git / obj).iterdir()}
            self.assertEqual(git_files, expected, obj)
            bulky = {"pool_channel_sums.npz", "train_channel_sums.npz", "patch_grids.npz"}
            if obj == "alpha":                                       # pixel metrics on: AU-PRO counts too
                bulky.add("au_pro_counts.npz")
            self.assertEqual({p.name for p in (self.ext / obj).iterdir()}, bulky)
            for p in (self.git / obj).iterdir():
                self.assertLess(p.stat().st_size, artifacts.GIT_FILE_LIMIT_BYTES)
                if p.suffix in (".csv", ".json"):
                    artifacts.check_no_user_path(p.read_text(encoding="utf-8"))
            self.assertEqual(artifacts.verify_external_manifest(self.git / obj / "external_manifest.json"), [])
            self.assertEqual(len(json.loads((self.git / obj / "external_manifest.json").read_text())["files"]),
                             len(bulky))
        self.assertEqual({p.name for p in self.root.iterdir()}, {"git", "ext"})

    def test_manifest_groups(self):
        rows = read_csv(self.git / "alpha" / "manifest.csv")
        for s in SEEDS:
            mine = [r for r in rows if int(r["seed"]) == s]
            counts = {g: sum(r["group"] == g for r in mine) for g in ("bank", "source_calibration", "target_pool", "test")}
            self.assertEqual(counts, {"bank": 7, "source_calibration": 9, "target_pool": 4, "test": 8})
        tests = [sorted(r["image_id"] for r in rows if r["group"] == "test" and int(r["seed"]) == s) for s in SEEDS]
        self.assertEqual(tests[0], tests[1])

    def test_run_record(self):
        record = json.loads((self.git / "alpha" / "run_record.json").read_text(encoding="utf-8"))
        extra = record["extra"]
        self.assertEqual((extra["dataset"], extra["seeds"], extra["alpha"]), ("synthetic", SEEDS, 0.10))
        self.assertEqual(extra["order"], list(pt.ORDER))
        self.assertEqual(extra["order_version"], pt.ORDER_VERSION)
        self.assertEqual(len(extra["conditions"]), 22)
        self.assertIn("units", next(c for c in extra["conditions"] if c["family"] == "blur"))
        pool_union = extra["pool_union_images"]
        self.assertLessEqual(pool_union, 8)
        self.assertEqual(extra["forward_passes"], 20 + pool_union * 21 + 8 * 22 + 2 * (7 + 9))
        self.assertEqual(self.summary["alpha"]["forward_passes"], extra["forward_passes"])
        beta = json.loads((self.git / "beta" / "run_record.json").read_text(encoding="utf-8"))["extra"]
        self.assertEqual(len(beta["conditions"]), 19)
        self.assertTrue(beta["greyscale"])

    def test_scores_reproduce_metrics(self):
        for obj in OBJECTS:
            scores = artifacts.read_score_table(self.git / obj / "scores.csv")
            metric_rows = read_csv(self.git / obj / "metrics.csv")
            for s in SEEDS:
                cal = [r["score"] for r in scores if r["seed"] == s and r["group"] == "source_calibration"]
                self.assertEqual(len(cal), 9)
                threshold = conformal_threshold(cal, 0.10)
                for m in (m for m in metric_rows if int(m["seed"]) == s):
                    self.assertEqual(float(m["threshold"]), threshold)
                    rows = [r for r in scores if r["seed"] == s and r["group"] == "test"
                            and r["family"] == m["family"] and r["level"] == int(m["level"])]
                    y = np.array([r["label"] for r in rows])
                    v = np.array([r["score"] for r in rows])
                    self.assertEqual(float(m["auroc"]), metrics.auroc(y, v))
                    self.assertEqual(float(m["fpr"]), metrics.operating_point(y, v, threshold)["fpr"])

    def test_pixel_metrics_rules(self):
        alpha = read_csv(self.git / "alpha" / "metrics.csv")
        for m in alpha:
            if m["family"] == "perspective":
                self.assertEqual((m["au_pro_030"], m["pixel_auroc"]), ("NOT RUN", "NOT RUN"))
            else:
                self.assertTrue(0 <= float(m["au_pro_030"]) <= 1 and 0 <= float(m["pixel_auroc"]) <= 1)
        self.assertTrue(all(m["au_pro_030"] == "NOT RUN" for m in read_csv(self.git / "beta" / "metrics.csv")))

    def test_drift_statistics_reproduce_the_drift_table(self):
        for obj in OBJECTS:
            stats = artifacts.read_drift_statistics(self.git / obj / "drift_statistics.npz")
            table = read_csv(self.git / obj / "drift.csv")
            rebuilt = features.drift_table(stats)
            self.assertEqual(len(table), len(rebuilt))
            for a, b in zip(table, rebuilt):
                self.assertEqual(float(a["drift"]), b["drift"])
                self.assertEqual((int(a["seed"]), a["family"], int(a["level"]), a["layer"]),
                                 (b["seed"], b["family"], b["level"], b["layer"]))
            self.assertEqual(stats["layer2/mu_t"].shape[:2], (2, 22 if obj == "alpha" else 19))

    def test_reload_and_analysis(self):
        objects = [runner.load_object_results(self.git, self.ext, o) for o in OBJECTS]
        self.assertIsNotNone(objects[0].au_pro)
        self.assertIsNone(objects[1].au_pro)
        self.assertTrue(objects[1].greyscale)
        for o in objects:                      # point drift from the external pool sums == the Git drift table
            point = analysis.object_replicates(o, *analysis._identity(o))
            table = {(int(r["seed"]), r["family"], int(r["level"]), r["layer"]): float(r["drift"])
                     for r in read_csv(self.git / o.name / "drift.csv")}
            for k, (family, level) in enumerate(o.conditions):
                for si, s in enumerate(o.seeds):
                    for layer in features.STAT_LAYERS:
                        self.assertAlmostEqual(point["drift"][layer][0, k, si], table[(s, family, level, layer)],
                                               places=9)
        result = analysis.analyze(objects, n_boot=20, seed=0)
        self.assertEqual(set(result["objects"]), set(OBJECTS))
        self.assertEqual(result["overall"]["qr1_secondary_au_pro"]["status"], "NOT RUN")   # beta: no pixels
        alpha_only = analysis.analyze(objects[:1], n_boot=20, seed=0)["overall"]["qr1_secondary_au_pro"]
        self.assertEqual(alpha_only["layer2"]["interval"]["valid_replicates"] +
                         alpha_only["layer2"]["interval"]["invalid_replicates"], 20)
        self.assertLess(alpha_only["grid_vs_exact_max_abs_difference"], 2e-3)
        m3_analyze = load_script("m3_analyze")
        out = m3_analyze.analyze_objects(list(OBJECTS), git_dir=self.git, external_dir=self.ext, n_boot=20)
        self.assertTrue((self.git / "analysis.json").exists())
        self.assertEqual(out["n_boot"], 20)

    def test_runner_scores_equal_patchcore_predict(self):
        rows = read_csv(self.git / "alpha" / "manifest.csv")
        bank = [r["image_id"] for r in rows if int(r["seed"]) == 1 and r["group"] == "bank"]
        tests = [i for i, _ in self.dataset.test_records("alpha")]
        load = lambda ids: torch.stack([pt.pilot_tensor(self.dataset.load_image("alpha", i), "reference", 0)  # noqa: E731
                                        for i in ids])
        pc.fix_seeds(1)
        import dataclasses
        model = pc.PatchCore(dataclasses.replace(pc.PatchCoreConfig(), seed=1), backbone=self.backbone)
        model.fit([load(bank)])
        predicted, _, _ = model.predict(load(tests), with_maps=False)
        stored = {r["image_id"]: r["score"] for r in artifacts.read_score_table(self.git / "alpha" / "scores.csv")
                  if r["seed"] == 1 and r["group"] == "test" and r["family"] == "reference"}
        np.testing.assert_allclose([stored[i] for i in tests], np.asarray(predicted, dtype=float), rtol=1e-5, atol=1e-6)

    def test_mask_and_greyscale_preflight(self):
        alpha, beta = runner.mask_preflight(self.dataset, "alpha"), runner.mask_preflight(self.dataset, "beta")
        self.assertEqual((alpha["status"], alpha["encoding"]["encodings"]), ("PASS", {"0/255": 4}))
        self.assertEqual((beta["status"], beta["encoding"]["encodings"]), ("PASS", {"0/1": 3}))
        self.assertEqual(alpha["crop_check"]["masks_emptied_by_crop"], 0)
        ids = self.dataset.training_ids("beta")[:3]
        self.assertTrue(runner.greyscale_check(self.dataset, "beta", ids)["object_is_greyscale"])
        self.assertFalse(runner.greyscale_check(self.dataset, "alpha", ids[:0] + self.dataset.training_ids("alpha")[:3])
                         ["object_is_greyscale"])

    def test_au_pro_counts_reproduce_the_exact_metric(self):
        o = runner.load_object_results(self.git, self.ext, "alpha")
        point = analysis.object_replicates(o, *analysis._identity(o))
        metric_rows = read_csv(self.git / "alpha" / "metrics.csv")
        checked = 0
        for m in metric_rows:
            k = o.conditions.index((m["family"], int(m["level"])))
            si = o.seeds.index(int(m["seed"]))
            if m["au_pro_030"] == "NOT RUN":
                self.assertTrue(np.isnan(point["au_pro"][0, k, si]))
                continue
            self.assertAlmostEqual(point["au_pro"][0, k, si], float(m["au_pro_030"]), delta=2e-3)
            checked += 1
        self.assertEqual(checked, 19 * 2)                     # 22 conditions minus 3 perspective
        with np.load(self.ext / "alpha" / "au_pro_counts.npz") as data:
            self.assertEqual(data["normal_ge"].dtype, np.uint16)
            self.assertEqual(len(data["normal_total"]), 8)
            self.assertEqual(int(data["normal_total"].sum() + data["region_area"].sum()), 8 * 224 * 224)

    def test_per_image_sufficient_statistics_outside_git(self):
        for name, ids in (("pool_channel_sums.npz", None), ("train_channel_sums.npz", 20)):
            with np.load(self.ext / "alpha" / name) as data:
                n = len(data["image_ids"])
                if ids:
                    self.assertEqual(n, ids)
                for layer, per_image in (("layer2", 28 * 28), ("layer3", 14 * 14), ("embedding", 28 * 28)):
                    self.assertEqual(data[f"{layer}__positions"].tolist(), [per_image] * n)
                    self.assertEqual(data[f"{layer}__sums"].shape[0], n)
                    self.assertEqual(data[f"{layer}__squares"].shape, data[f"{layer}__sums"].shape)
                    self.assertEqual(data[f"{layer}__sums"].dtype, np.float64)
        stats = artifacts.read_drift_statistics(self.git / "alpha" / "drift_statistics.npz")
        allowed = {"mu_s", "sigma_s", "mu_t", "n_positions_source", "n_images_source", "n_positions_target",
                   "n_images_target"}                                        # Git: aggregates only (V2)
        self.assertEqual({k.split("/", 1)[1] for k in stats if "/" in k}, allowed)
        self.assertEqual({k for k in stats if "/" not in k}, {"seeds", "conditions", "eps"})

    def test_backbone_identity(self):
        record = json.loads((self.git / "alpha" / "run_record.json").read_text(encoding="utf-8"))["extra"]["backbone"]
        self.assertEqual(record["kind"], "fixed shared backbone (synthetic run)")
        self.assertEqual(record["state_sha256"], runner.state_sha256(self.backbone))
        beta = json.loads((self.git / "beta" / "run_record.json").read_text(encoding="utf-8"))["extra"]["backbone"]
        self.assertEqual(beta["state_sha256"], record["state_sha256"])            # same backbone, every object
        real = types.SimpleNamespace(name="visa")                                  # nothing is listed or opened
        for backbone_id in (None, {"checkpoint_sha256": "0" * 64, "state_sha256": record["state_sha256"]},
                            {"checkpoint_sha256": pc.WEIGHTS_SHA256, "state_sha256": "0" * 64}):
            with self.assertRaises(ValueError):
                runner.run_object(real, "cashew", seeds=[0], backbone=self.backbone, git_dir=self.root / "x",
                                  external_dir=self.root / "y", backbone_id=backbone_id)
        self.assertFalse((self.root / "x").exists())

    def test_dimension_summary(self):
        ids = self.dataset.training_ids("alpha")[:3]
        dims = runner.dimension_summary(self.dataset, "alpha", ids)
        self.assertEqual((dims["max_width"], dims["max_height"], dims["max_image_pixels"]), (300, 240, 72000))

    def test_dataset_rules(self):
        with self.assertRaises(access.RealDataAccessError):
            runner.run_object(types.SimpleNamespace(name="mvtec_ad"), "screw", seeds=[0], backbone=None,
                              git_dir=self.root / "x", external_dir=self.root / "y")
        with self.assertRaises(ValueError):          # non-protocol group sizes only for synthetic data (D10)
            runner.run_object(types.SimpleNamespace(name="visa"), "cashew", seeds=[0], backbone=None,
                              git_dir=self.root / "x", external_dir=self.root / "y", sizes=SIZES)
        self.assertFalse((self.root / "x").exists())


class ScoringTests(unittest.TestCase):
    def test_score_against_banks_equals_predict(self):
        backbone = tiny_backbone()
        ds = runner.SyntheticDataset({"o": {"train": 6, "test_normal": 2, "test_anomalous": 2}})
        x = lambda ids: torch.stack([pt.pilot_tensor(ds.load_image("o", i), "reference", 0) for i in ids])  # noqa: E731
        models = []
        for s in (0, 1):
            pc.fix_seeds(s)
            m = pc.PatchCore(pc.PatchCoreConfig(seed=s, coreset_percentage=0.5), backbone=backbone)
            m.fit([x(ds.training_ids("o")[3 * s:3 * s + 3])])
            models.append(m)
        test = x([i for i, _ in ds.test_records("o")])
        f, grid = models[0].embed(test)
        image, patch = runner.score_against_banks(f, grid, [m.bank for m in models])
        for si, m in enumerate(models):
            scores, maps, grids = m.predict(test, with_maps=False)
            np.testing.assert_allclose(image[:, si], np.asarray(scores, dtype=float), rtol=1e-6)
        self.assertEqual(patch.shape, (4, 2, 28, 28))


class StageScriptTests(unittest.TestCase):
    def test_stage4_harness_on_a_tiny_synthetic_object(self):
        harness = load_script("m3_synthetic_resource_test")
        self.assertEqual(harness.object_spec("capsules", (1000, 1000))["train"], 542)
        with tempfile.TemporaryDirectory() as d:
            out = harness.run_one("tiny", (200, 160), [0], Path(d), backbone=tiny_backbone(),
                                  spec={"train": 14, "test_normal": 2, "test_anomalous": 2, "size": (200, 160)},
                                  sizes={"source_calibration": 9, "target_pool": 2}, expected_raw_shapes=None)
            self.assertEqual(out["forward_passes"], 14 + 2 * 21 + 4 * 22 + 3 + 9)
            self.assertTrue(out["image_size_is_an_assumption"])
            self.assertTrue((Path(d) / "compact" / "tiny" / "run_record.json").exists())
            self.assertTrue((Path(d) / "bulky" / "tiny" / "patch_grids.npz").exists())

    def test_stage4_precondition_blocks_without_starting_and_projects_outputs(self):
        harness = load_script("m3_synthetic_resource_test")
        self.assertEqual(harness.expected_pool_union(542), round(542 * (1 - (1 - 80 / 542) ** 5)))
        proj = harness.computed_output_bytes("capsules")
        self.assertEqual(proj["external"]["train_channel_sums"], 542 * 2560 * 16)
        self.assertEqual(proj["external"]["patch_grids"], 160 * 22 * 5 * 784 * 4)
        self.assertEqual(proj["nature"], "computed from array shapes; not measured")
        low = {"physical_total": 1, "physical_available": 1, "commit_limit": 1, "commit_available": 10 ** 6}
        with tempfile.TemporaryDirectory() as d, mock.patch("lightshift.pilot.resources.commit_status", return_value=low), \
                mock.patch("subprocess.run") as run, redirect_stdout(io.StringIO()):
            self.assertEqual(harness.main(["--objects", "capsules", "chewinggum", "--out", d]), 0)
            run.assert_not_called()                                    # BLOCKED: no worker started
            summary = json.loads((Path(d) / "stage4_summary.json").read_text(encoding="utf-8"))
        self.assertEqual([o["status"] for o in summary["objects"]], [resources.BLOCKED] * 2)
        self.assertEqual(summary["objects"][0]["precondition"]["needed_estimate"], int(5.3e9))
        self.assertEqual(summary["objects"][1]["precondition"]["needed_estimate"], int(4.2e9))
        self.assertEqual(set(summary["r6_disk_rule_now"]), {"core", "core_plus_capsules"})

    def test_stage4_aupro_validation_case(self):
        validation = load_script("m3_aupro_validation")
        for case in ("ties_3_levels", "rare_defects_invalid", "imbalanced_regions"):
            out = validation.validate(case, 6, 3, 0)
            self.assertEqual(out["status"], "PASS", out)
            self.assertEqual(out["validity_mismatches"], 0)

    def test_stage6_cli_refuses_without_authorization(self):
        cli = load_script("m3_run_pilot")
        self.assertEqual(cli.protocol_seeds(), [0, 1, 2, 3, 4])
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {access.AUTH_DIR_ENV: d}):
            for command in ("masks", "checks", "visual", "run"):
                with self.assertRaises(access.RealDataAccessError, msg=command):
                    cli.main([command])                # empty external directory: no record
            self.assertEqual(list(Path(d).iterdir()), [])
        with mock.patch.dict(os.environ):
            os.environ.pop(access.AUTH_DIR_ENV, None)
            with self.assertRaises(access.RealDataAccessError):
                cli.main(["masks"])                    # variable not set: fail closed


if __name__ == "__main__":
    unittest.main()
