"""B3 diagnostics, the comparison pipeline and the optional B4 interface, on synthetic data only.

These tests check mechanics and mathematical properties. They are not evidence that any method
improves anomaly detection under real or synthetic lighting.
"""
import unittest

import numpy as np
import torch

from lightshift import conformal, shifts
from lightshift.methods import adapter as b4
from lightshift.methods import pipeline as pl
from lightshift.methods import threshold as b3
from lightshift.methods import toy
from lightshift.splits import LeakageError


class B3Tests(unittest.TestCase):
    def ids(self, n, prefix="c"):
        return [f"{prefix}{i}" for i in range(n)]

    def test_finite_sample_rank_and_minimum(self):
        cal = b3.calibrate(np.arange(20.0), self.ids(20), 0.10)
        self.assertEqual(cal.k, 19)
        self.assertEqual(cal.threshold, 18.0)
        self.assertEqual(b3.calibrate(np.arange(9.0), self.ids(9), 0.10).k, 9)
        self.assertEqual(b3.calibrate(np.arange(19.0), self.ids(19), 0.05).k, 19)
        with self.assertRaises(conformal.InsufficientCalibrationError) as ctx:
            b3.calibrate(np.arange(8.0), self.ids(8), 0.10)
        self.assertEqual(ctx.exception.minimum, 9)

    def test_fpr_distribution_matches_the_reviewed_table(self):
        # docs/chunk02.md: n = 20, alpha = 10 %: 9.5 %, 1.8 to 21.6 %; n = 9: 10.0 %, 0.6 to 28.3 %.
        d20 = b3.fpr_distribution(20, 0.10)
        self.assertAlmostEqual(d20["mean"], 2 / 21)
        self.assertAlmostEqual(d20["p05"], 0.018, delta=0.001)
        self.assertAlmostEqual(d20["p95"], 0.216, delta=0.001)
        d9 = b3.fpr_distribution(9, 0.10)
        self.assertAlmostEqual(d9["mean"], 0.10)
        self.assertAlmostEqual(d9["p05"], 0.006, delta=0.001)
        self.assertAlmostEqual(d9["p95"], 0.283, delta=0.001)

    def test_marginal_coverage_on_simulated_exchangeable_scores(self):
        sim = b3.simulate_coverage(20, 0.10, draws=3000, test_size=500, seed=1)
        self.assertAlmostEqual(sim["mean_fpr"], 2 / 21, delta=0.006)

    def test_ties_keep_the_guarantee_conservative(self):
        sim = b3.simulate_coverage(9, 0.10, draws=3000, test_size=500, seed=2,
                                   sampler=lambda r, size: r.integers(0, 4, size).astype(float))
        self.assertLessEqual(sim["mean_fpr"], 0.10)

    def test_leakage_is_refused(self):
        scores = np.linspace(0, 1, 12)
        with self.assertRaises(LeakageError):
            b3.calibrate(scores, self.ids(12), 0.10, correction_ids=["c3"])
        with self.assertRaises(LeakageError):
            b3.calibrate(scores, self.ids(12), 0.10, bank_ids=["c0"])
        with self.assertRaises(LeakageError):
            b3.calibrate(scores, ["c0"] * 12, 0.10)

    def test_threshold_does_not_depend_on_test_labels(self):
        cal = b3.calibrate(np.random.default_rng(0).normal(size=30), self.ids(30), 0.10)
        before = cal.threshold
        b3.coverage_diagnostics(cal, np.random.default_rng(1).normal(size=40), defect_scores=[5.0, 6.0])
        self.assertEqual(cal.threshold, before)

    def test_p_value_and_threshold_give_the_same_decision(self):
        rng = np.random.default_rng(3)
        cal = b3.calibrate(rng.normal(size=25), self.ids(25), 0.10)
        for x in rng.normal(size=200):
            self.assertEqual(bool(cal.decide(x)), cal.p_value(x) <= 0.10 + 1e-12)

    def test_coverage_diagnostics_flag_low_sample(self):
        cal = b3.calibrate(np.arange(20.0), self.ids(20), 0.10)
        diag = b3.coverage_diagnostics(cal, np.arange(50.0), defect_scores=[30.0, 1.0])
        self.assertEqual(diag["false_positives"], 31)
        self.assertEqual(diag["recall"], 0.5)
        self.assertTrue(diag["reliability"]["low_sample"])

    def test_drift_alarm_asks_for_a_human_check(self):
        rng = np.random.default_rng(4)
        cal = rng.normal(size=50)
        self.assertEqual(b3.drift_alarm(cal, rng.normal(size=10))["status"], "insufficient data")
        self.assertFalse(b3.drift_alarm(cal, rng.normal(size=100))["alarm"])
        shifted = b3.drift_alarm(cal, rng.normal(1.5, 1, size=100))
        self.assertTrue(shifted["alarm"])
        self.assertIn("human check", shifted["action"])

    def test_record_lists_assumptions(self):
        rec = b3.calibrate(np.arange(10.0), self.ids(10), 0.10).record()
        self.assertTrue(any("exchangeable" in a for a in rec["assumptions"]))


class SpecTests(unittest.TestCase):
    def test_ablation_grid_has_sixteen_distinct_combinations(self):
        grid = pl.ablation_grid()
        self.assertEqual(len({s.name for s in grid}), 16)
        self.assertEqual(len({s.name for s in pl.ablation_grid(include_b4=True)}), 32)
        self.assertIn("vanilla", {s.name for s in grid})
        self.assertIn("B1+B2c+B3", {s.name for s in grid})

    def test_names_round_trip(self):
        for spec in pl.COMPARISON + pl.OPTIONAL:
            self.assertEqual(pl.method_by_name(spec.name), spec)


def _images(data):
    return [im for _, im, _ in data], [i for i, _, _ in data]


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backbone = toy.ToyBackbone()
        cls.source = toy.synthetic_set(12, seed=10, prefix="src")
        cls.source_cal = toy.synthetic_set(10, seed=11, prefix="scal")
        target = toy.synthetic_set(30, seed=12, prefix="tgt")
        cls.target = [(i, shifts.apply_shift(im, "brightness", 2), m) for i, im, m in target]

    def detector(self, spec, **kw):
        d = pl.Detector(self.backbone, spec, alpha=0.10, percentage=0.1, seed=0, shrinkage=0.1, **kw)
        return d.fit_source(*_images(self.source), source_calibration=[(i, im) for i, im, _ in self.source_cal])

    def test_every_comparison_method_runs_end_to_end(self):
        correction, calibration = self.target[:10], self.target[10:20]
        for spec in pl.COMPARISON:
            d = self.detector(spec, test_family="brightness" if spec.b1 else None)
            if spec.needs_target_correction:
                d.adapt(*_images(correction))
            if spec.b3:
                d.calibrate(*_images(calibration))
            scores, maps = d.score([im for _, im, _ in self.target[20:]])
            self.assertEqual(scores.shape, (10,))
            self.assertEqual(maps[0].shape, (8, 8))
            self.assertTrue(np.isfinite(d.threshold))
            self.assertEqual(d.record()["method"], spec.name)

    def test_all_sixteen_combinations_and_their_b4_twins_run(self):
        correction, calibration, test = self.target[:10], self.target[10:20], self.target[20:]
        thresholds = {}
        vanilla_rows = len(self.detector(pl.MethodSpec()).bank)
        for spec in pl.ablation_grid(include_b4=True):
            adapter = b4.ResidualAdapter(self.backbone.dim, hidden=8) if spec.b4 else None
            d = self.detector(spec, test_family="brightness" if spec.b1 else None, adapter=adapter)
            if spec.needs_target_correction:
                d.adapt(*_images(correction))
            if spec.b3:
                cal = d.calibrate(*_images(calibration))
                self.assertEqual(set(cal.image_ids) & set(d.alignment.target_ids), set())
            scores, _ = d.score([im for _, im, _ in test])
            self.assertTrue(np.isfinite(scores).all())
            thresholds[spec.name] = d.threshold
            self.assertEqual(d.record()["bank_rows"], vanilla_rows)
        self.assertEqual(len(thresholds), 32)
        # The untrained adapter is the identity, so every B4 twin equals its base method exactly.
        for name, t in thresholds.items():
            if "B4" in name:
                base = name.replace("+B4", "").replace("B4+", "").replace("B4", "") or "vanilla"
                self.assertAlmostEqual(t, thresholds[base], places=5, msg=name)

    def test_b1_and_vanilla_banks_have_equal_size(self):
        v = self.detector(pl.MethodSpec())
        b = self.detector(pl.MethodSpec(b1=True), test_family="gamma")
        self.assertEqual(len(v.bank), len(b.bank))
        self.assertGreater(b.bank_record.n_pool_patches, v.bank_record.n_pool_patches)

    def test_b1_refuses_a_bank_containing_the_tested_family(self):
        d = pl.Detector(self.backbone, pl.MethodSpec(b1=True), alpha=0.1, percentage=0.1, seed=0, test_family="gamma")
        d.fit_source(*_images(self.source))
        self.assertNotIn("gamma", {a[0] for a in d.bank_record.augmentations})

    def test_b3_needs_b2_first_and_refuses_reused_images(self):
        d = self.detector(pl.MethodSpec(b2="b2a", b3=True))
        with self.assertRaises(RuntimeError):
            d.calibrate(*_images(self.target[10:20]))
        d.adapt(*_images(self.target[:10]))
        with self.assertRaises(LeakageError):
            d.calibrate(*_images(self.target[5:15]))
        with self.assertRaises(LeakageError):
            d.adapt(*_images(self.source[:2]))

    def test_b2b_and_vanilla_refuse_correction_images(self):
        for spec in (pl.MethodSpec(b2="b2b", b3=True), pl.MethodSpec(b3=True)):
            with self.assertRaises(ValueError):
                self.detector(spec).adapt(*_images(self.target[:5]))

    def test_b2b_source_calibration_uses_exactly_the_test_transformation(self):
        # D-B2b-src: the source threshold of B2b is set on images normalised exactly as test images are.
        d = self.detector(pl.MethodSpec(b2="b2b"))
        test_path = d.score([im for _, im, _ in self.source_cal])[0]
        np.testing.assert_array_equal(np.array(d.source_calibration_scores), test_path)
        raw = [float(np.max(pl.pc.squared_l2_nearest(self.backbone(im)[0], d.bank, 1)[0])) for _, im, _ in self.source_cal]
        self.assertFalse(np.allclose(raw, test_path))        # the normalisation is really applied
        self.assertEqual(d.source_threshold, conformal.conformal_threshold(test_path, 0.10))

    def test_source_calibration_must_be_disjoint_from_the_bank(self):
        d = pl.Detector(self.backbone, pl.MethodSpec(), alpha=0.1, percentage=0.1, seed=0)
        with self.assertRaises(LeakageError):
            d.fit_source(*_images(self.source), source_calibration=[(i, im) for i, im, _ in self.source[:9]])

    def test_untrained_b4_is_the_identity(self):
        dim = self.backbone.dim
        a = b4.ResidualAdapter(dim, hidden=8)
        x = np.random.default_rng(0).standard_normal((20, dim)).astype(np.float32)
        np.testing.assert_allclose(a.transform(x), x, atol=1e-7)
        plain = self.detector(pl.MethodSpec())
        with_b4 = self.detector(pl.MethodSpec(b4=True), adapter=a)
        image = self.target[25][1]
        self.assertAlmostEqual(plain.score_image(image)[0], with_b4.score_image(image)[0], places=5)
        self.assertIn("not trained", a.record()["status"])

    def test_b4_contrastive_loss_and_collapse_diagnostic(self):
        g = torch.Generator().manual_seed(0)
        x = torch.randn(32, 16, generator=g)
        matched = b4.info_nce_loss(x, x + 0.01 * torch.randn(32, 16, generator=g))
        shuffled = b4.info_nce_loss(x, x[torch.randperm(32, generator=g)])
        self.assertTrue(torch.isfinite(matched))
        self.assertLess(float(matched), float(shuffled))
        self.assertTrue(b4.collapse_diagnostic(np.ones((10, 4)))["collapsed"])
        self.assertFalse(b4.collapse_diagnostic(x.numpy())["collapsed"])
        with self.assertRaises(ValueError):
            pl.Detector(self.backbone, pl.MethodSpec(b4=True), alpha=0.1, percentage=0.1, seed=0)


if __name__ == "__main__":
    unittest.main()
