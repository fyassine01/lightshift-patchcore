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


if __name__ == "__main__":
    unittest.main()
