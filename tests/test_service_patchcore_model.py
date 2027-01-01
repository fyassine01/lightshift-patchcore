"""The real-model path of API v2, with RANDOM WRN50 weights and synthetic images: software checks only."""
import base64
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from lightshift import patchcore as pc
from lightshift.methods import pipeline as pl, toy
from lightshift.service import models
from lightshift.service.api import Settings, create_app


def b64(image):
    out = io.BytesIO()
    image.save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode()


def picture(i):
    """Wide image (not square): checks that the heatmap follows the centred crop."""
    return Image.fromarray(np.random.default_rng(i).integers(60, 200, (300, 450, 3), dtype=np.uint8))


class PatchCoreModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        pc.fix_seeds(0)
        cls.core = pc.PatchCore(pc.PatchCoreConfig(), pretrained=False)
        bank, calibration = [picture(i) for i in range(3)], [picture(i) for i in range(10, 19)]
        cls.detector = pl.Detector(pl.PatchCoreBackbone(cls.core), pl.MethodSpec(), alpha=0.1, percentage=0.01, seed=0)
        cls.detector.fit_source(bank, range(3), source_calibration=list(zip(range(10, 19), calibration)))
        cls.path = models.write_artifact(Path(cls.tmp.name) / "a.npz", product="piece", status="test, random weights",
                                         detector=cls.detector, reserved_sha256=map(toy.image_sha256, bank + calibration))
        cls.model = models.PatchCoreInspectionModel(cls.path, core=cls.core)
        cls.client = TestClient(create_app(Settings(store_dir=Path(cls.tmp.name) / "store", api_token="t",
                                                    log_level="WARNING"), model=cls.model))

    def test_artifact_gives_the_same_scores_and_threshold(self):
        image = picture(99)
        self.assertEqual(self.model.source_threshold, self.detector.source_threshold)
        features, grid = self.model.features(image)
        score, _ = self.model.score(features, grid, models.b2.NoAlignment())
        self.assertEqual(score, self.detector.score_image(image)[0])

    def test_calibrate_then_predict(self):
        body = {"product": "piece", "lighting": "atelier", "images": [b64(picture(i)) for i in range(100, 110)],
                "confirmed_normal": True, "operator": "test", "b2_variant": "b2b"}
        self.assertEqual(self.client.post("/calibrate", json=body, headers={"X-API-Token": "t"}).status_code, 201)
        r = self.client.post("/predict", json={"image": b64(picture(200)), "product": "piece", "lighting": "atelier"}).json()
        self.assertFalse(r["mock_model"])
        self.assertIn("random weights", r["model_notice"])
        self.assertEqual(r["adapted"]["b2_variant"], "b2b")
        reused = dict(body, images=[b64(picture(0))] + body["images"][1:])
        self.assertEqual(self.client.post("/calibrate", json=reused, headers={"X-API-Token": "t"}).status_code, 409)

    def test_heatmap_is_drawn_on_the_centred_crop(self):
        image = Image.new("RGB", (450, 300), (255, 0, 0))
        image.paste((0, 0, 255), (75, 0, 375, 300))             # the crop sees only the blue centre
        seen = np.asarray(self.model.view(image))
        self.assertEqual(seen.shape, (224, 224, 3))
        self.assertLess(int(seen[..., 0].max()), 5)

    def test_damaged_artifact_is_refused(self):
        with np.load(self.path) as data:
            arrays = dict(data)
        arrays["bank"] = arrays["bank"] + 1
        bad = Path(self.tmp.name) / "bad.npz"
        np.savez(bad, **arrays)
        with self.assertRaises(models.ModelUnavailable):
            models.PatchCoreInspectionModel(bad, core=self.core)
        self.assertEqual(json.loads(str(arrays["meta"]))["status"], "test, random weights")

    def test_missing_artifact_is_refused(self):
        with self.assertRaises(models.ModelUnavailable):
            models.load_model("patchcore")


if __name__ == "__main__":
    unittest.main()
