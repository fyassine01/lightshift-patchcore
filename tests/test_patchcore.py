"""Unit tests for lightshift.patchcore on tiny inputs (no dataset, no weights download).

The stage-by-stage comparison with the authors' code is
experiments/check_patchcore_reference.py; the last test runs it only when
LIGHTSHIFT_PATCHCORE_REF points at a clone and faiss is installed.
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from lightshift import patchcore as pc

ROOT = Path(__file__).resolve().parents[1]


def naive_coreset(features, n_select, start):
    """Plain-Python version of the approximate greedy coreset (no projection)."""
    x = np.asarray(features, dtype=np.float64)
    dist = lambda i: np.sqrt(((x - x[i]) ** 2).sum(1))  # noqa: E731
    anchor = np.mean([dist(s) for s in start], axis=0)
    chosen = []
    for _ in range(n_select):
        i = int(np.argmax(anchor))
        chosen.append(i)
        anchor = np.minimum(anchor, dist(i))
    return chosen


class ConfigTests(unittest.TestCase):
    def test_defaults_are_the_reference_settings(self):
        c = pc.PatchCoreConfig()
        self.assertEqual(c.layers, ("layer2", "layer3"))
        self.assertEqual((c.resize, c.imagesize, c.patchsize, c.patchstride), (256, 224, 3, 1))
        self.assertEqual((c.pretrain_embed_dimension, c.target_embed_dimension), (1024, 1024))
        self.assertEqual((c.coreset_percentage, c.coreset_starting_points, c.coreset_projection_dimension),
                         (0.01, 10, 128))
        self.assertEqual((c.num_nn, c.smoothing_sigma, c.weights), (1, 4.0, "IMAGENET1K_V1"))
        self.assertEqual(json.loads(json.dumps(c.to_dict()))["layers"], ["layer2", "layer3"])

    def test_weights_hash_is_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "w.pth"
            fake.write_bytes(b"not the weights")
            with self.assertRaises(ValueError):
                pc.verify_weights(fake)
            with self.assertRaises(FileNotFoundError):
                pc.verify_weights(Path(tmp) / "missing.pth")


class PatchTests(unittest.TestCase):
    def test_patchify_gathers_the_3x3_neighbourhood(self):
        x = torch.arange(2 * 3 * 5 * 4, dtype=torch.float32).reshape(2, 3, 5, 4)
        patches, grid = pc.patchify(x, 3, 1)
        self.assertEqual(grid, [5, 4])
        self.assertEqual(tuple(patches.shape), (2, 20, 3, 3, 3))
        # patch at row 2, col 1 of image 1 equals the padded window around it
        padded = torch.nn.functional.pad(x, (1, 1, 1, 1))
        self.assertTrue(torch.equal(patches[1, 2 * 4 + 1], padded[1, :, 2:5, 1:4]))

    def test_embedding_shape_and_alignment(self):
        config = pc.PatchCoreConfig(pretrain_embed_dimension=32, target_embed_dimension=16)
        torch.manual_seed(0)
        mid, deep = torch.randn(2, 8, 14, 14), torch.randn(2, 16, 7, 7)
        features, grid = pc.embed_feature_maps([mid, deep], config)
        self.assertEqual(grid, (14, 14))
        self.assertEqual(tuple(features.shape), (2 * 14 * 14, 16))
        # a constant map stays constant after the grid alignment, away from
        # the zero-padded border (patch at row 6, column 6 of the 14 x 14 grid)
        aligned = pc._align_grid(pc.patchify(torch.ones(1, 16, 7, 7))[0], [7, 7], [14, 14])
        self.assertEqual(tuple(aligned.shape), (1, 196, 16, 3, 3))
        self.assertTrue(torch.allclose(aligned[0, 6 * 14 + 6], torch.ones(16, 3, 3)))


class CoresetTests(unittest.TestCase):
    def test_matches_a_naive_implementation(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(300, 128)).astype(np.float32)  # D = projection dim: no projection
        np.random.seed(11)
        got = pc.approximate_greedy_coreset(torch.from_numpy(x), 0.1, 10, 128)
        np.random.seed(11)
        start = np.random.choice(300, 10, replace=False).tolist()
        self.assertEqual(got.tolist(), naive_coreset(x, 30, start))

    def test_size_uniqueness_and_seed(self):
        x = torch.randn(500, 40)
        pc.fix_seeds(5)
        a = pc.approximate_greedy_coreset(x, 0.05)
        pc.fix_seeds(5)
        b = pc.approximate_greedy_coreset(x, 0.05)
        self.assertEqual(len(a), int(500 * 0.05))
        self.assertEqual(len(set(a.tolist())), len(a))
        self.assertEqual(a.tolist(), b.tolist())
        with self.assertRaises(ValueError):
            pc.approximate_greedy_coreset(x, 1.0)

    def test_greedy_picks_outliers_first(self):
        x = torch.zeros(101, 128)
        x[:100] += torch.randn(100, 128) * 0.01
        x[100] = 50.0
        np.random.seed(0)
        self.assertEqual(int(pc.approximate_greedy_coreset(x, 0.02)[0]), 100)


class ScoringTests(unittest.TestCase):
    def test_squared_l2_nearest_matches_brute_force(self):
        rng = np.random.default_rng(0)
        q, b = rng.normal(size=(50, 7)).astype(np.float32), rng.normal(size=(30, 7)).astype(np.float32)
        d, i = pc.squared_l2_nearest(q, b, k=3, chunk=8)
        full = ((q[:, None, :] - b[None]) ** 2).sum(-1)
        np.testing.assert_allclose(d, np.sort(full, 1)[:, :3], rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(i[:, 0], full.argmin(1))
        with self.assertRaises(ValueError):
            pc.squared_l2_nearest(q, b, k=31)

    def test_segmentation_map_size(self):
        maps = pc.segmentation_maps(np.ones((2, 28, 28)), 224, 4.0)
        self.assertEqual(len(maps), 2)
        self.assertEqual(maps[0].shape, (224, 224))
        np.testing.assert_allclose(maps[0], 1.0, atol=1e-6)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.backbone = pc.load_backbone(pretrained=False)

    def test_training_image_scores_zero_with_full_bank(self):
        config = pc.PatchCoreConfig(coreset_percentage=1.0)
        model = pc.PatchCore(config, backbone=self.backbone)
        torch.manual_seed(1)
        images = torch.randn(2, 3, 224, 224)
        report = model.fit([images])
        self.assertEqual((report.images, report.patches, report.bank_size, report.grid), (2, 1568, 1568, (28, 28)))
        scores, patch, maps = model.predict(images[:1])
        self.assertEqual(patch.shape, (1, 28, 28))
        self.assertEqual(maps[0].shape, (224, 224))
        # exact match: zero up to float32 cancellation in |q|^2 - 2qb + |b|^2
        scale = float((model.bank ** 2).sum(1).mean())
        self.assertLess(float(scores[0]), 1e-5 * scale)
        other, _, _ = model.predict(torch.randn(1, 3, 224, 224) * 3, with_maps=False)
        self.assertGreater(float(other[0]), float(scores[0]))

    def test_image_score_is_max_patch_score(self):
        model = pc.PatchCore(pc.PatchCoreConfig(coreset_percentage=0.1), backbone=self.backbone)
        pc.fix_seeds(0)
        model.fit([torch.randn(2, 3, 224, 224)])
        self.assertEqual(model.report.bank_size, int(1568 * 0.1))
        scores, patch, _ = model.predict(torch.randn(2, 3, 224, 224), with_maps=False)
        np.testing.assert_array_equal(scores, patch.reshape(2, -1).max(1))

    def test_predict_before_fit_fails(self):
        with self.assertRaises(RuntimeError):
            pc.PatchCore(backbone=self.backbone).predict(torch.zeros(1, 3, 224, 224))


@unittest.skipUnless(
    os.environ.get("LIGHTSHIFT_PATCHCORE_REF") and importlib.util.find_spec("faiss"),
    "set LIGHTSHIFT_PATCHCORE_REF to a clone of the reference code and install faiss-cpu",
)
class ReferenceEquivalenceTests(unittest.TestCase):
    def test_agrees_with_reference_code(self):
        args = [sys.executable, str(ROOT / "experiments/check_patchcore_reference.py"),
                "--reference", os.environ["LIGHTSHIFT_PATCHCORE_REF"]]
        if not pc.weights_path().exists():
            args.append("--random-weights")
        record = json.loads(subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL))
        self.assertEqual(record["reference_commit"], pc.REFERENCE_COMMIT)
        for run in record["runs"]:
            self.assertEqual(run["image_tensors"]["max_abs"], 0.0)
            self.assertEqual(run["patch_embeddings"]["max_abs"], 0.0)
            self.assertTrue(run["coreset"]["same_indices_in_order"])
            self.assertEqual(run["coreset"]["bank"]["max_abs"], 0.0)
            self.assertLess(run["image_scores"]["max_rel_to_max"], 1e-5)
            self.assertLess(run["segmentation_maps"]["max_rel_to_max"], 1e-5)


if __name__ == "__main__":
    unittest.main()
