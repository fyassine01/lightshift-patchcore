"""Milestone 2 preparation: reproduction targets, gate, dataset configs and verifier."""
import csv
import hashlib
import json
import shutil
import tempfile
import tomllib
import unittest
from pathlib import Path

from experiments import verify_datasets as vd
from lightshift.reproduction import gate_verdict, load_reproduction

ROOT = Path(__file__).resolve().parents[1]


def touch(path, data=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


class ReproductionConfigTests(unittest.TestCase):
    def setUp(self):
        self.config = load_reproduction()

    def test_gate_targets_are_the_paper_1pct_values(self):
        gate = self.config["gate"]
        self.assertEqual(gate["target"], {"screw": 96.4, "pill": 97.0, "capsule": 98.0})
        for c, v in gate["target"].items():
            self.assertEqual(self.config["paper_1pct"]["image_auroc"][c], v)
        self.assertEqual((gate["max_mean_gap"], gate["max_category_gap"]), (1.0, 2.0))

    def test_paper_rows_are_consistent_with_their_averages(self):
        # each printed value is rounded to 0.1, so the mean of 15 values can
        # differ from the printed average by at most 0.05 + 0.05
        for metric, row in self.config["paper_1pct"].items():
            values = [v for k, v in row.items() if k != "avg"]
            self.assertEqual(len(values), 15, metric)
            self.assertLessEqual(abs(sum(values) / 15 - row["avg"]), 0.1 + 1e-9, metric)

    def test_model_settings_match_the_code_defaults(self):
        from lightshift.patchcore import REFERENCE_COMMIT, PatchCoreConfig
        m, c = self.config["model"], PatchCoreConfig()
        self.assertEqual(self.config["source"]["code_commit"], REFERENCE_COMMIT)
        self.assertEqual(tuple(m["layers"]), c.layers)
        self.assertEqual((m["resize"], m["imagesize"], m["patchsize"]), (c.resize, c.imagesize, c.patchsize))
        self.assertEqual((m["pretrain_embed_dimension"], m["target_embed_dimension"]),
                         (c.pretrain_embed_dimension, c.target_embed_dimension))
        self.assertEqual((m["coreset_percentage"], m["num_nn"], m["seed"]), (c.coreset_percentage, c.num_nn, c.seed))


class GateTests(unittest.TestCase):
    def test_exact_targets_pass(self):
        v = gate_verdict({"screw": 96.4, "pill": 97.0, "capsule": 98.0})
        self.assertEqual(v["status"], "PASS")
        self.assertEqual(v["mean_gap"], 0.0)

    def test_one_category_too_far_fails(self):
        v = gate_verdict({"screw": 93.9, "pill": 97.0, "capsule": 99.0})
        self.assertEqual(v["status"], "FAIL")
        self.assertEqual([r["status"] for r in v["rows"]], ["FAIL", "PASS", "PASS"])

    def test_mean_gap_alone_fails(self):
        v = gate_verdict({"screw": 94.9, "pill": 95.5, "capsule": 96.5})  # each -1.5
        self.assertTrue(all(r["status"] == "PASS" for r in v["rows"]))
        self.assertEqual(v["status"], "FAIL")

    def test_missing_category_is_not_run(self):
        v = gate_verdict({"screw": 96.4, "pill": 97.0})
        self.assertEqual(v["status"], "NOT RUN")
        self.assertEqual(v["missing"], ["capsule"])


class DatasetConfigTests(unittest.TestCase):
    def setUp(self):
        with open(ROOT / "configs" / "datasets.toml", "rb") as handle:
            self.config = tomllib.load(handle)

    def test_visa_counts_add_up_to_the_split_csv_totals(self):
        counts = self.config["visa"]["counts"]
        self.assertEqual(len(counts), 12)
        self.assertEqual([sum(v[i] for v in counts.values()) for i in range(3)], [8659, 962, 1200])

    def test_m2ad_summary_matches_config(self):
        summary = json.loads((ROOT / "results" / "m2ad_metadata" / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["source_sha256"], self.config["m2ad"]["metadata_json_sha256"])
        self.assertEqual(sorted(summary["categories"]), self.config["m2ad"]["categories"])
        self.assertTrue(all(summary["field_checks"].values()))
        self.assertTrue(all(summary["structure_checks"].values()))
        self.assertEqual(len(summary["views"]), 12)
        self.assertEqual(len(summary["illuminations"]), 10)


ALL_MVTEC = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
             "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]


def fake_mvtec_category(root, category, defect="crack"):
    base = Path(root) / category
    touch(base / "train/good/000.png")
    touch(base / "test/good/000.png")
    touch(base / f"test/{defect}/000.png")
    touch(base / f"ground_truth/{defect}/000_mask.png")
    return base


class ReadinessTests(unittest.TestCase):
    """verify_datasets status: FULL_PASS, GATE_PASS, PARTIAL, FAIL, NOT RUN."""

    def setUp(self):
        with open(ROOT / "configs" / "datasets.toml", "rb") as handle:
            self.config = tomllib.load(handle)["mvtec_ad"]
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "MVTec-AD"
        self.root.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def status(self, report=False):
        out = vd.check_dataset("mvtec_ad", self.root, self.config)
        return out if report else out["status"]

    def test_unavailable_root_is_not_run(self):
        self.assertEqual(vd.check_dataset("mvtec_ad", self.root / "absent", self.config)["status"], "NOT RUN")
        self.assertEqual(self.status(), "NOT RUN")  # root exists, no category
        report = vd.check_dataset("mvtec_ad", None, self.config)  # no root configured
        self.assertEqual(report["status"], "NOT RUN")
        self.assertIn("no root configured", report["reason"])

    def test_subset_without_gate_categories_is_partial(self):
        # the case that wrongly gave PASS: bottle, carpet, hazelnut only
        for c in ("bottle", "carpet", "hazelnut"):
            fake_mvtec_category(self.root, c)
        report = self.status(report=True)
        self.assertEqual(report["status"], "PARTIAL")
        self.assertEqual(report["gate_categories"], {"screw": "MISSING", "pill": "MISSING", "capsule": "MISSING"})

    def test_two_of_three_gate_categories_is_partial(self):
        for c in ("screw", "pill"):
            fake_mvtec_category(self.root, c)
        self.assertEqual(self.status(), "PARTIAL")

    def test_three_gate_categories_is_gate_pass(self):
        for c in ("screw", "pill", "capsule", "bottle"):
            fake_mvtec_category(self.root, c)
        report = self.status(report=True)
        self.assertEqual(report["status"], "GATE_PASS")
        self.assertEqual(set(report["gate_categories"].values()), {"valid"})

    def test_all_categories_are_full_pass_only_with_the_paper_totals(self):
        for c in ALL_MVTEC:
            fake_mvtec_category(self.root, c)
        out, problems = vd.verify_mvtec(self.root, self.config, totals=None)
        self.assertEqual(vd.readiness(out["present"], out["missing"], problems, ["screw", "pill", "capsule"]), "FULL_PASS")
        out, problems = vd.verify_mvtec(self.root, self.config, totals=(45, 30))  # 15 x (1 train + 2 test)
        self.assertEqual(problems, [])
        self.assertEqual(vd.readiness(out["present"], out["missing"], problems), "FULL_PASS")
        # the real check uses the paper totals 5,354 / 1,725: fake data does not match them
        self.assertEqual(self.status(), "FAIL")

    def test_corrupt_gate_category_fails(self):
        for c in ("screw", "pill", "capsule"):
            fake_mvtec_category(self.root, c)
        (self.root / "pill/ground_truth/crack/000_mask.png").unlink()
        report = self.status(report=True)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["gate_categories"]["pill"], "invalid")

    def test_corrupt_non_gate_category_fails(self):
        for c in ("screw", "pill", "capsule", "bottle"):
            fake_mvtec_category(self.root, c)
        (self.root / "bottle/train/good/000.png").unlink()
        self.assertEqual(self.status(), "FAIL")

    def test_empty_folders_fail(self):
        for c in ("screw", "pill", "capsule"):
            fake_mvtec_category(self.root, c)
        (self.root / "capsule/test/scratch").mkdir()
        self.assertEqual(self.status(), "FAIL")
        (self.root / "capsule/test/scratch").rmdir()
        (self.root / "screw/test/good/000.png").unlink()
        self.assertEqual(self.status(), "FAIL")

    def test_category_without_defect_type_fails(self):
        for c in ("screw", "pill", "capsule"):
            fake_mvtec_category(self.root, c)
        shutil.rmtree(self.root / "pill/test/crack")
        shutil.rmtree(self.root / "pill/ground_truth")
        report = self.status(report=True)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["gate_categories"]["pill"], "invalid")

    def test_exit_codes(self):
        import io
        from contextlib import redirect_stdout
        for c in ("bottle", "carpet", "hazelnut"):
            fake_mvtec_category(self.root, c)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(vd.main(["mvtec_ad", "--root", str(self.root)]), 0)  # PARTIAL
            (self.root / "bottle/ground_truth/crack/000_mask.png").unlink()
            self.assertEqual(vd.main(["mvtec_ad", "--root", str(self.root)]), 1)  # FAIL

    def test_visa_partial_full_and_not_run(self):
        visa = Path(self.tmp.name) / "visa"
        rows = [("candle", "train", "normal", "candle/Data/Images/Normal/0000.JPG", ""),
                ("cashew", "train", "normal", "cashew/Data/Images/Normal/0000.JPG", "")]
        split = visa / "split_csv/1cls.csv"
        split.parent.mkdir(parents=True)
        with open(split, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["object", "split", "label", "image", "mask"])
            writer.writerows(rows)
        config = {"name": "VisA", "root_env": "VISA_ROOT", "split_csv": "split_csv/1cls.csv",
                  "split_csv_sha256": hashlib.sha256(split.read_bytes()).hexdigest(),
                  "counts": {"candle": [1, 0, 0], "cashew": [1, 0, 0]}}
        touch(visa / rows[0][3])
        self.assertEqual(vd.check_dataset("visa", visa, config)["status"], "PARTIAL")  # cashew absent
        touch(visa / rows[1][3])
        self.assertEqual(vd.check_dataset("visa", visa, config)["status"], "FULL_PASS")
        (visa / rows[1][3]).unlink()  # cashew folder present, its image missing
        self.assertEqual(vd.check_dataset("visa", visa, config)["status"], "FAIL")
        empty = Path(self.tmp.name) / "visa_empty"
        empty.mkdir()
        self.assertEqual(vd.check_dataset("visa", empty, config)["status"], "NOT RUN")


class VerifierTests(unittest.TestCase):
    def test_mvtec_structure(self):
        config = {"categories": ["screw"]}
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "screw"
            touch(base / "train/good/000.png")
            touch(base / "test/good/000.png")
            touch(base / "test/thread/000.png")
            touch(base / "ground_truth/thread/000_mask.png")
            out, problems = vd.verify_mvtec(tmp, config)
            self.assertEqual(problems, [])
            self.assertTrue(out["categories"]["screw"]["valid"])
            self.assertEqual((out["categories"]["screw"]["train_good"], out["categories"]["screw"]["test_defective"]), (1, 1))
            (base / "ground_truth/thread/000_mask.png").unlink()
            _, problems = vd.verify_mvtec(tmp, config)
            self.assertEqual(len(problems), 1)

    def test_visa_split_and_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [("candle", "train", "normal", "candle/Data/Images/Normal/0000.JPG", ""),
                    ("candle", "test", "normal", "candle/Data/Images/Normal/0001.JPG", ""),
                    ("candle", "test", "anomaly", "candle/Data/Images/Anomaly/000.JPG", "candle/Data/Masks/Anomaly/000.png")]
            split = Path(tmp) / "split_csv/1cls.csv"
            split.parent.mkdir(parents=True)
            with open(split, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["object", "split", "label", "image", "mask"])
                writer.writerows(rows)
            for r in rows:
                for p in r[3:]:
                    if p:
                        touch(Path(tmp) / p)
            config = {"split_csv": "split_csv/1cls.csv", "counts": {"candle": [1, 1, 1]},
                      "split_csv_sha256": hashlib.sha256(split.read_bytes()).hexdigest()}
            out, problems = vd.verify_visa(tmp, config)
            self.assertEqual(problems, [])
            self.assertEqual(vd.readiness(out["present"], out["missing"], problems), "FULL_PASS")
            (Path(tmp) / rows[2][4]).unlink()
            config["split_csv_sha256"] = "0" * 64
            _, problems = vd.verify_visa(tmp, config)
            self.assertEqual(len(problems), 2)  # wrong hash and one missing file

    def test_m2ad_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = {"img_path": "Bird/Good/000/A000_I01.png", "mask_path": ""}
            bad = {"img_path": "Bird/NG/hole_1_000/A000_I01.png", "mask_path": "Bird/GT/hole_1_000/A000_mask.png"}
            meta = Path(tmp) / "meta.json"
            meta.write_text(json.dumps({"train": {"Bird": [record]}, "test": {"Bird": [bad]}}), encoding="utf-8")
            touch(Path(tmp) / record["img_path"])
            touch(Path(tmp) / bad["img_path"])
            config = {"metadata_json": "meta.json", "categories": ["Bird", "Car"],
                      "metadata_json_sha256": hashlib.sha256(meta.read_bytes()).hexdigest()}
            out, problems = vd.verify_m2ad(tmp, config)
            self.assertEqual(out["present"], ["Bird"])
            self.assertEqual(out["categories"]["Car"], {"status": "MISSING"})
            self.assertEqual(problems, ["Bird: 0 images and 1 masks missing"])
            self.assertEqual(vd.readiness(out["present"], out["missing"], problems), "FAIL")
            touch(Path(tmp) / bad["mask_path"])
            out, problems = vd.verify_m2ad(tmp, config)
            self.assertEqual(vd.readiness(out["present"], out["missing"], problems), "PARTIAL")

    def test_no_root_is_not_run(self):
        import io
        from contextlib import redirect_stdout
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = vd.main(["visa", "--root", str(ROOT / "does-not-exist")])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(buffer.getvalue())["status"], "NOT RUN")


class ProtocolV22Tests(unittest.TestCase):
    def setUp(self):
        from lightshift.config import load_protocol
        self.protocol = load_protocol()
        self.m2ad = self.protocol["m2ad"]
        self.summary = json.loads((ROOT / "results" / "m2ad_metadata" / "summary.json").read_text(encoding="utf-8"))

    def test_v22_frozen_and_v21_unchanged(self):
        from lightshift.config import PROTOCOL_V21_LOCK, PROTOCOL_V21_TOML, check_frozen, check_v21_preserved
        self.assertEqual((self.protocol["version"], self.protocol["status"]), ("2.2", "frozen"))
        self.assertEqual(check_frozen(self.protocol)["tag"], "protocol-v2.2-frozen")
        check_v21_preserved(self.protocol)
        with open(PROTOCOL_V21_TOML, "rb") as handle:
            v21 = tomllib.load(handle)
        self.assertEqual(check_frozen(v21, PROTOCOL_V21_LOCK)["protocol_sha256"],
                         "2b07012e3768b91d733f9f586c8fd739b267feedd20ea71ceb1c05b6381e9588")

    def test_a_changed_v21_value_is_refused(self):
        import copy
        from lightshift.config import check_v21_preserved
        edited = copy.deepcopy(self.protocol)
        edited["acceptance"]["engineering_margin"] = 0.03
        with self.assertRaises(ValueError):
            check_v21_preserved(edited)

    def test_review_amendments(self):
        from lightshift.config import check_m2ad
        m = self.m2ad
        self.assertEqual((m["view"], m["reference_illumination"]), ("000", "01"))
        self.assertIn("index only", m["reference_illumination_note"])
        self.assertEqual(m["metrics"]["primary"], "view_visible_defect_recall")
        self.assertEqual(m["metrics"]["secondary"], "release_detectable_flag")
        self.assertEqual(m["metrics"]["diagnostic"], "all_specimen_end_to_end_recall")
        self.assertIn("never in the FPR population", m["metrics"]["invisible"])
        self.assertIn("LOW SAMPLE", m["metrics"]["fpr_reporting"])
        g = m["groups"]
        self.assertEqual((g["bank_min"], g["source_calibration_min"], g["target_pool_extra"], g["test_normals_min"]), (5, 9, 10, 5))
        self.assertEqual((g["main_budget"], g["exploratory_budgets"]), (20, [10]))
        self.assertIn("INFERENCE", m["release_gap"])
        self.assertIn("not M2AD-Invariant", m["not_the_official_benchmark"])
        import copy
        for key, value in (("bank_min", 4), ("test_normals_min", 3), ("main_budget", 10)):
            edited = copy.deepcopy(self.protocol)
            edited["m2ad"]["groups"][key] = value
            with self.assertRaises(ValueError, msg=key):
                check_m2ad(edited)

    def test_view_and_illuminations_exist_in_the_metadata(self):
        self.assertIn(self.m2ad["view"], self.summary["views"])
        self.assertEqual(sorted(self.m2ad["target_illuminations"] + [self.m2ad["reference_illumination"]]),
                         self.summary["illuminations"])
        per_view = self.summary["per_view"][self.m2ad["view"]]
        self.assertEqual(sorted(per_view), sorted(self.summary["categories"]))
        self.assertTrue(all(v["visible_defective_specimens"] > 0 for v in per_view.values()))

    def test_budget_cells(self):
        from lightshift.splits import specimen_feasibility
        g = self.m2ad["groups"]
        kwargs = dict(pool_extra=g["target_pool_extra"], source_calibration_min=g["source_calibration_min"],
                      bank_min=g["bank_min"], test_min=g["test_normals_min"])
        for category, entry in self.summary["categories"].items():
            n = entry["normal_specimens_total"]
            for budget, valid in ((10, True), (20, True), (30, False), (50, False)):
                self.assertEqual(specimen_feasibility(n, budget, **kwargs)["valid"], valid, (category, budget))
        self.assertEqual((specimen_feasibility(49, 20)["bank"], specimen_feasibility(49, 20)["test_normals"]), (5, 5))
        self.assertEqual(specimen_feasibility(50, 30)["status"], "NOT RUN (too few specimens)")

    def test_release_listing_matches_metadata(self):
        listing = json.loads((ROOT / "results" / "m2ad_metadata" / "archive_listing.json").read_text(encoding="utf-8"))
        self.assertEqual(listing["totals"], {"images": 119760, "specimens_Good": 499, "specimens_NG": 499})
        for entry in listing["categories"].values():
            self.assertEqual(entry["images_not_in_metadata_count"], 0)
            self.assertEqual(entry["metadata_images_missing_from_zip"], 0)
            self.assertEqual(entry["metadata_masks_missing_from_zip"], 0)

    def test_m2ad_experiments_are_blocked(self):
        from lightshift.config import M2ADBlockedError, require_m2ad_unblocked
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(M2ADBlockedError):
                require_m2ad_unblocked(self.protocol, Path(tmp) / "gate.json")
            gate = Path(tmp) / "gate.json"
            gate.write_text(json.dumps({"verdict": {"status": "NOT RUN"}, "pretrained_weights": True}), encoding="utf-8")
            with self.assertRaises(M2ADBlockedError):
                require_m2ad_unblocked(self.protocol, gate)
            gate.write_text(json.dumps({"verdict": {"status": "PASS"}, "pretrained_weights": False}), encoding="utf-8")
            with self.assertRaises(M2ADBlockedError):
                require_m2ad_unblocked(self.protocol, gate)
            gate.write_text(json.dumps({"verdict": {"status": "PASS"}, "pretrained_weights": True}), encoding="utf-8")
            with self.assertRaises(M2ADBlockedError):  # VisA selection not frozen
                require_m2ad_unblocked(self.protocol, gate, Path(tmp) / "visa_selection.json")
        with self.assertRaises(M2ADBlockedError):  # the repository's own state today
            require_m2ad_unblocked(self.protocol)


class M2ADPopulationTests(unittest.TestCase):
    """Fake records: 12 normal specimens, 3 defective (visible+detectable, visible only, invisible)."""

    def setUp(self):
        def rec(spec, anomalous, image_anomaly=0, detectable=""):
            kind = "NG" if anomalous else "Good"
            return {"img_path": f"Cat/{kind}/{spec}/A000_I02.png", "view": "000", "illumination": "02",
                    "object_name": spec, "object_anomaly": int(anomalous), "image_anomaly": image_anomaly,
                    "detectable": detectable}
        self.records = [rec(f"{i:03d}", False) for i in range(12)] + [
            rec("hole_1_000", True, 1, True), rec("hole_1_001", True, 1, False), rec("scratch_1_002", True, 0, "")]
        self.records.append(dict(self.records[0], img_path="Cat/Good/000/A030_I02.png", view="030"))

    def test_groups_are_disjoint_and_seeded(self):
        from lightshift.m2ad import assign_groups
        groups = {"target_pool_extra": 1, "source_calibration_min": 2, "bank_min": 2, "test_normals_min": 2}
        normal = [f"{i:03d}" for i in range(12)]
        a, b = assign_groups(normal, 5, 3, groups), assign_groups(normal, 5, 3, groups)
        self.assertEqual(a, b)
        names = ("bank", "source_calibration", "target_pool", "test_normals")
        members = [x for n in names for x in a[n]]
        self.assertEqual(sorted(members), normal)
        self.assertEqual([len(a[n]) for n in names], [2, 2, 6, 2])
        self.assertEqual(assign_groups(normal, 9, 3, groups)["status"], "NOT RUN (too few specimens)")

    def test_populations_and_recalls(self):
        from lightshift.m2ad import evaluate, populations
        tests = ["000", "001", "002", "003"]
        pops = populations(self.records, "000", "02", tests)
        self.assertEqual(pops["test_normals"], sorted(f"Cat/Good/{s}/A000_I02.png" for s in tests))
        self.assertEqual(len(pops["view_visible"]), 2)
        self.assertEqual(pops["release_detectable"], ["Cat/NG/hole_1_000/A000_I02.png"])
        self.assertEqual(len(pops["all_defective"]), 3)
        self.assertEqual(pops["invisible"], ["Cat/NG/scratch_1_002/A000_I02.png"])
        scores = {r["img_path"]: 0.0 for r in self.records}
        scores["Cat/Good/000/A000_I02.png"] = 5.0          # one false alarm out of 4
        scores["Cat/NG/hole_1_001/A000_I02.png"] = 5.0     # visible, not "detectable", detected
        scores["Cat/NG/scratch_1_002/A000_I02.png"] = 5.0  # invisible: flagged, still a system failure
        out = evaluate(scores, 1.0, pops, 0.10)
        self.assertEqual(out["fpr"]["fpr"], 0.25)
        self.assertTrue(out["fpr"]["low_sample"])
        self.assertLess(out["fpr"]["ci_low"], 0.25)
        self.assertEqual(out["view_visible_defect_recall"], 0.5)
        self.assertEqual(out["release_detectable_flag"], 0.0)
        self.assertAlmostEqual(out["all_specimen_end_to_end_recall"], 1 / 3)
        self.assertEqual(out["counts"]["invisible"], 1)
        self.assertFalse(out["fpr_control_claimed"])


class ReproductionRunnerTests(unittest.TestCase):
    def test_missing_root_gives_not_run_for_every_category(self):
        from experiments import reproduce_patchcore as rp
        with tempfile.TemporaryDirectory() as tmp:
            gate = rp.drive(Path(tmp) / "absent", ["screw", "pill", "capsule"], 0, True, Path(tmp) / "out", True)
            self.assertEqual(gate["verdict"]["status"], "NOT RUN")
            self.assertEqual({v["status"] for v in gate["categories"].values()}, {"NOT RUN"})
            self.assertTrue((Path(tmp) / "out" / "gate.json").exists())

    def test_runner_on_fake_data_saves_raw_scores_and_never_gives_a_verdict(self):
        from experiments import reproduce_patchcore as rp
        from experiments.check_patchcore_reference import make_fake_mvtec
        with tempfile.TemporaryDirectory() as tmp:
            root, cat = make_fake_mvtec(Path(tmp) / "data", n_train=4, n_test_good=2, n_test_bad=2)
            (root / cat).rename(root / "screw")
            out = Path(tmp) / "out"
            gate = rp.drive(root, ["screw"], 0, False, out, True)
            self.assertEqual(gate["dataset_readiness"]["status"], "PARTIAL")  # pill, capsule missing
            self.assertEqual(gate["categories"]["screw"]["status"], "NOT RUN")
            self.assertFalse((out / "screw" / "scores.csv").exists())
            import shutil
            for c in ("pill", "capsule"):
                shutil.copytree(root / "screw", root / c)
            gate = rp.drive(root, ["screw"], 0, False, out, True)
            self.assertEqual(gate["dataset_readiness"]["status"], "GATE_PASS")
            self.assertEqual(gate["verdict"]["status"], "NOT RUN")
            self.assertIn("random weights", gate["verdict"]["note"])
            with open(out / "screw" / "scores.csv", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 4)
            self.assertEqual(sorted({r["label"] for r in rows}), ["0", "1"])
            self.assertTrue(rows[0]["image_id"].startswith("screw/test/"))
            record = json.loads((out / "screw" / "record.json").read_text(encoding="utf-8"))
            self.assertEqual(record["extra"]["bank"]["bank_size"], int(4 * 784 * 0.01))
            self.assertGreater(record["extra"]["peak_rss_bytes"], 0)
            self.assertEqual(record["group_sizes"], {"bank": 4, "test": 4})
            self.assertIn("commit", record["git"])
            self.assertIn("image_auroc_pct", record["extra"]["metrics"])


if __name__ == "__main__":
    unittest.main()
