"""B1 (invariant bank, fixed budget) and B2 (feature-statistics alignment) on synthetic data only."""
import unittest

import numpy as np
import torch

from lightshift import patchcore as pc
from lightshift import shifts
from lightshift.methods import alignment as b2
from lightshift.methods import invariant_bank as b1
from lightshift.methods import toy


def blocks(rng, n_images, patches, dim, loc=0.0, scale=1.0):
    return [loc + scale * rng.standard_normal((patches, dim)) for _ in range(n_images)]


class StatisticsTests(unittest.TestCase):
    def test_moments_match_numpy_population_moments(self):
        rng = np.random.default_rng(0)
        bl = blocks(rng, 5, 30, 4, loc=2.0, scale=3.0)
        stats = b2.estimate_statistics(bl, [f"i{k}" for k in range(5)], covariance=True)
        x = np.concatenate(bl)
        np.testing.assert_allclose(stats.mean, x.mean(0), rtol=1e-12)
        np.testing.assert_allclose(stats.std, x.std(0), rtol=1e-10)
        np.testing.assert_allclose(stats.covariance, np.cov(x, rowvar=False, bias=True), atol=1e-10)
        self.assertEqual(stats.n_patches, 150)

    def test_ids_must_match_blocks_and_be_unique(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            b2.estimate_statistics(blocks(rng, 2, 3, 2), ["a"])
        with self.assertRaises(ValueError):
            b2.estimate_statistics(blocks(rng, 2, 3, 2), ["a", "a"])


class B2Tests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.source_blocks = blocks(rng, 10, 50, 6, loc=1.0, scale=2.0)
        self.source = b2.estimate_statistics(self.source_blocks, [f"s{i}" for i in range(10)], covariance=True)
        mix = rng.standard_normal((6, 6)) * 0.5 + np.eye(6)
        self.target_blocks = [(0.3 + 0.5 * rng.standard_normal((50, 6))) @ mix for _ in range(8)]
        self.target_ids = [f"t{i}" for i in range(8)]

    def test_b2a_aligned_target_has_source_mean_and_std(self):
        a = b2.make_alignment("b2a").fit(self.source, self.target_blocks, self.target_ids)
        aligned = np.concatenate([a.transform(x) for x in self.target_blocks])
        np.testing.assert_allclose(aligned.mean(0), self.source.mean, atol=1e-5)
        np.testing.assert_allclose(aligned.std(0), self.source.std, rtol=1e-5)
        self.assertEqual(a.record()["target_image_ids"], self.target_ids)

    def test_zero_variance_channel_is_shifted_not_divided(self):
        tb = [x.copy() for x in self.target_blocks]
        for x in tb:
            x[:, 2] = 5.0
        a = b2.make_alignment("b2a").fit(self.source, tb, self.target_ids)
        out = a.transform(tb[0])
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_allclose(out[:, 2], self.source.mean[2], atol=1e-5)
        inst = b2.make_alignment("b2b").fit(self.source)
        self.assertTrue(np.isfinite(inst.transform(tb[0])).all())

    def test_b2b_uses_no_target_images_and_normalises_each_image(self):
        inst = b2.make_alignment("b2b")
        with self.assertRaises(ValueError):
            inst.fit(self.source, self.target_blocks, self.target_ids)
        inst.fit(self.source)
        for x in self.target_blocks[:3]:
            y = inst.transform(x)
            np.testing.assert_allclose(y.mean(0), self.source.mean, atol=1e-5)
            np.testing.assert_allclose(y.std(0), self.source.std, rtol=1e-4)

    def test_b2a_and_b2c_refuse_to_fit_without_target_images(self):
        with self.assertRaises(ValueError):
            b2.make_alignment("b2a").fit(self.source)
        with self.assertRaises(ValueError):
            b2.make_alignment("b2c", shrinkage=0.1).fit(self.source)

    def test_b2c_needs_an_explicit_shrinkage(self):
        with self.assertRaises(ValueError):
            b2.make_alignment("b2c")
        with self.assertRaises(ValueError):
            b2.make_alignment("b2c", shrinkage=1.5)

    def test_b2c_without_shrinkage_matches_source_mean_and_covariance(self):
        a = b2.make_alignment("b2c", shrinkage=0.0, eps=1e-12).fit(self.source, self.target_blocks, self.target_ids)
        aligned = np.concatenate([a.transform(x) for x in self.target_blocks]).astype(np.float64)
        np.testing.assert_allclose(aligned.mean(0), self.source.mean, atol=1e-4)
        np.testing.assert_allclose(np.cov(aligned, rowvar=False, bias=True), self.source.covariance, atol=1e-3)

    def test_b2c_is_identity_when_target_equals_source(self):
        a = b2.make_alignment("b2c", shrinkage=0.2).fit(self.source, self.source_blocks, [f"x{i}" for i in range(10)])
        np.testing.assert_allclose(a.transform(self.source_blocks[0]), self.source_blocks[0], atol=1e-4)

    def test_shrinkage_endpoints(self):
        cov = np.array([[4.0, 1.0], [1.0, 2.0]])
        np.testing.assert_allclose(b2.shrink(cov, 0.0, eps=0), cov)
        np.testing.assert_allclose(b2.shrink(cov, 1.0, eps=0), 3.0 * np.eye(2))

    def test_unknown_variant(self):
        with self.assertRaises(ValueError):
            b2.make_alignment("adabn")


class B1Tests(unittest.TestCase):
    def test_vanilla_budget_is_int_of_percentage(self):
        self.assertEqual(b1.vanilla_budget(78_400, 0.01), 784)
        self.assertEqual(b1.vanilla_budget(1_999, 0.01), 19)
        with self.assertRaises(ValueError):
            b1.vanilla_budget(50, 0.01)

    def test_fixed_budget_coreset_equals_the_authors_coreset_on_the_same_pool(self):
        x = np.random.default_rng(0).standard_normal((1_000, 24)).astype(np.float32)
        budget = b1.vanilla_budget(len(x), 0.05)
        ours = b1.coreset_with_budget(x, budget, seed=3)
        pc.fix_seeds(3)
        ref = pc.approximate_greedy_coreset(torch.as_tensor(x), 0.05)
        np.testing.assert_array_equal(ours, ref)

    def test_fixed_budget_on_any_pool_size(self):
        x = np.random.default_rng(1).standard_normal((997, 8)).astype(np.float32)
        for budget in (1, 7, 50, 996):
            self.assertEqual(len(b1.coreset_with_budget(x, budget, seed=0)), budget)
        with self.assertRaises(ValueError):
            b1.coreset_with_budget(x, 997, seed=0)

    def test_leave_one_family_out(self):
        for family in shifts.LIGHTING_FAMILIES:
            plan = b1.augmentation_plan(family)
            self.assertNotIn(family, {f for f, _, _ in plan})
            self.assertEqual(len(plan), 4 * 3)
        with self.assertRaises(shifts.ShiftLeakError):
            shifts.check_unseen([f for f, _, _ in b1.augmentation_plan(None)], "gamma")

    def test_temperature_skipped_on_greyscale(self):
        plan = b1.augmentation_plan("gamma", greyscale=True)
        self.assertNotIn("temperature", {f for f, _, _ in plan})

    def test_directional_shading(self):
        image = toy.synthetic_set(1, seed=4)[0][1]
        same = b1.directional_shade(image, 2, "left_to_right")
        self.assertEqual(same.tobytes(), shifts.apply_shift(image, "shade", 2).tobytes())
        flat = toy.to_image(np.full((64, 64, 3), 0.8))
        gains = {d: np.asarray(b1.directional_shade(flat, 3, d), dtype=float)[..., 0] for d in b1.SHADE_DIRECTIONS}
        self.assertLess(gains["left_to_right"][:, 0].mean(), gains["left_to_right"][:, -1].mean())
        self.assertGreater(gains["right_to_left"][:, 0].mean(), gains["right_to_left"][:, -1].mean())
        self.assertLess(gains["top_to_bottom"][0].mean(), gains["top_to_bottom"][-1].mean())
        self.assertGreater(gains["bottom_to_top"][0].mean(), gains["bottom_to_top"][-1].mean())
        with self.assertRaises(ValueError):
            b1.augmentation_plan("gamma", shade_directions=("diagonal",))

    def test_vanilla_and_b1_banks_have_the_same_number_of_patches(self):
        backbone = toy.ToyBackbone()
        data = toy.synthetic_set(6, seed=0)
        banks = b1.build_banks([im for _, im, _ in data], [i for i, _, _ in data], backbone,
                               percentage=0.1, seed=0, test_family="brightness")
        vanilla, vrec = banks["vanilla"]
        bank, rec = banks["b1"]
        self.assertEqual(len(vanilla), len(bank))
        self.assertEqual(rec.budget, vrec.budget)
        self.assertEqual(vrec.n_source_patches, 6 * 64)
        self.assertEqual(rec.n_pool_patches, 6 * 64 * 13)
        self.assertNotIn("brightness", {a[0] for a in rec.augmentations})
        self.assertEqual(len(banks["source_features"]), 6)


if __name__ == "__main__":
    unittest.main()
