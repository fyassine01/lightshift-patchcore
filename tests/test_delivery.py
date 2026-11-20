import base64
import os
import sys
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.service import app
from lightshift.calibration import read, transform
from lightshift.metrics import pixel_metrics
from lightshift.paths import BOTTLE_SPLITS_CSV, RESULTS_PILOT_DIR


class ScientificTests(unittest.TestCase):
    def test_localization_perfect(self):
        mask = np.zeros((4, 4), bool)
        mask[1, 1] = True
        auc, pro = pixel_metrics([mask], [mask.astype(float)])
        self.assertAlmostEqual(auc, 1)
        self.assertAlmostEqual(pro, 1)

    def test_equal_region_weight(self):
        mask = np.zeros((6, 6), bool)
        mask[0, 0] = True
        mask[4:, 4:] = True
        heat = np.zeros_like(mask, dtype=float)
        heat[0, 0] = 1
        _, pro = pixel_metrics([mask], [heat])
        self.assertAlmostEqual(pro, 0.575, places=5)

    def test_align_identity(self):
        x = np.random.default_rng(3).normal(size=(4, 5, 6)).astype("float32")
        np.testing.assert_allclose(transform(x, x, x, "channel"), x, atol=1e-6)


class ServiceTests(unittest.TestCase):
    def test_invalid_requests(self):
        client = TestClient(app)
        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(client.post("/predict", json={"image": "!"}).status_code, 422)
        self.assertEqual(client.post("/calibrate", json={"alignment": [], "calibration": []}).status_code, 422)
        self.assertEqual(client.get("/metrics").status_code, 200)
        example = client.get("/example")
        self.assertEqual(example.status_code, 200)
        self.assertTrue(example.json()["adapted"]["alarm"])

    @unittest.skipUnless(os.getenv("MVTEC_AD_ROOT"), "MVTec integration fixture")
    def test_real_prediction_and_calibration(self):
        client = TestClient(app)
        root = Path(os.environ["MVTEC_AD_ROOT"]) / "bottle"

        def encoded(rel):
            return base64.b64encode((root / rel).read_bytes()).decode()

        rel = "test/good/000.png"
        resp = client.post("/predict", json={"image": encoded(rel), "factor": 0.6})
        self.assertEqual(resp.status_code, 200, resp.text[:300])
        expected = next(
            r
            for r in read(RESULTS_PILOT_DIR / "aligned_scores.csv")
            if r["image_path"] == rel and float(r["factor"]) == 0.6
        )
        self.assertAlmostEqual(resp.json()["adapted"]["score"], float(expected["score_b2"]), places=4)
        splits = read(BOTTLE_SPLITS_CSV)

        def group(role):
            return [encoded(r["image_path"]) for r in splits if r["role"] == role][:20]

        calibration = client.post(
            "/calibrate",
            json={"alignment": group("target_b2_pool"), "calibration": group("target_b3_pool")},
        )
        self.assertEqual(calibration.status_code, 200, calibration.text[:300])
        key = calibration.json()["profile"]
        predicted = client.post("/predict", json={"image": encoded(rel), "profile": key})
        self.assertEqual(predicted.status_code, 200)
        self.assertEqual(predicted.json()["adapted"]["threshold"], calibration.json()["threshold"])
        self.assertEqual(client.get("/health").json()["status"], "ok")


if __name__ == "__main__":
    unittest.main()
