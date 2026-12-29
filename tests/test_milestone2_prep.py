"""Milestone 2 preparation: reproduction targets, gate, dataset configs and verifier."""
import csv
import hashlib
import json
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

    def test_no_root_is_not_run(self):
        import io
        from contextlib import redirect_stdout
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = vd.main(["visa", "--root", str(ROOT / "does-not-exist")])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(buffer.getvalue())["status"], "NOT RUN")


class ProtocolV22ProposalTests(unittest.TestCase):
    def setUp(self):
        with open(ROOT / "configs" / "protocol_v2.2_proposal.toml", "rb") as handle:
            self.proposal = tomllib.load(handle)
        self.summary = json.loads((ROOT / "results" / "m2ad_metadata" / "summary.json").read_text(encoding="utf-8"))

    def test_is_a_proposal_and_v21_stays_frozen(self):
        from lightshift.config import check_frozen, load_protocol
        self.assertEqual((self.proposal["version"], self.proposal["status"]), ("2.2", "proposed"))
        frozen = load_protocol()
        self.assertEqual((frozen["version"], frozen["status"]), ("2.1", "frozen"))
        check_frozen(frozen)

    def test_view_and_illuminations_exist_in_the_metadata(self):
        m = self.proposal["m2ad"]
        self.assertIn(m["view"], self.summary["views"])
        self.assertIn(m["reference_illumination"], self.summary["illuminations"])
        self.assertNotIn(m["reference_illumination"], m["target_illuminations"])
        self.assertEqual(sorted(m["target_illuminations"] + [m["reference_illumination"]]), self.summary["illuminations"])
        per_view = self.summary["per_view"][m["view"]]
        self.assertEqual(sorted(per_view), sorted(self.summary["categories"]))
        self.assertTrue(all(v["visible_defective_specimens"] > 0 for v in per_view.values()))

    def test_main_budget_is_feasible_in_every_category(self):
        from lightshift.splits import specimen_feasibility
        g = self.proposal["m2ad"]["groups"]
        for category, entry in self.summary["categories"].items():
            n_normal = entry["normal_specimens_total"]
            cell = specimen_feasibility(n_normal, g["main_budget"], pool_extra=g["target_pool_extra"],
                                        source_calibration_min=g["source_calibration_min"],
                                        bank_min=g["bank_min"], test_min=g["test_normals_min"])
            self.assertTrue(cell["valid"], category)
            self.assertEqual(cell["bank"] + cell["test_normals"] + cell["target_pool"] + cell["source_calibration"],
                             n_normal, category)

    def test_feasibility_rule(self):
        from lightshift.splits import specimen_feasibility
        self.assertEqual((specimen_feasibility(50, 10)["bank"], specimen_feasibility(50, 10)["test_normals"]), (10, 11))
        self.assertEqual((specimen_feasibility(49, 20)["bank"], specimen_feasibility(49, 20)["test_normals"]), (5, 5))
        self.assertEqual(specimen_feasibility(50, 30)["status"], "NOT RUN (too few specimens)")
        self.assertFalse(specimen_feasibility(50, 50)["valid"])

    def test_release_listing_matches_metadata(self):
        listing = json.loads((ROOT / "results" / "m2ad_metadata" / "archive_listing.json").read_text(encoding="utf-8"))
        self.assertEqual(listing["totals"], {"images": 119760, "specimens_Good": 499, "specimens_NG": 499})
        for entry in listing["categories"].values():
            self.assertEqual(entry["images_not_in_metadata_count"], 0)
            self.assertEqual(entry["metadata_images_missing_from_zip"], 0)
            self.assertEqual(entry["metadata_masks_missing_from_zip"], 0)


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
