"""Conformal threshold tests. The first four reproduce docs/chunk07.md; they fail on the reversed PDF formula."""
import math
import unittest

import numpy as np

from lightshift.conformal import (
    InsufficientCalibrationError,
    calibration_draws,
    conformal_threshold,
    expected_fpr,
    is_defect,
    min_calibration_size,
    min_tolerance_size,
    p_value,
    tolerance_threshold,
)


class ReferenceTests(unittest.TestCase):
    """docs/chunk07.md, ported from pytest to unittest."""

    def test_known_value(self):
        self.assertEqual(conformal_threshold(range(1, 20), 0.05), 19)  # n = 19 -> the maximum
        self.assertEqual(conformal_threshold(range(1, 101), 0.05), 96)

    def test_refuses_too_few_images(self):
        for n, alpha in [(5, 0.05), (18, 0.05), (8, 0.10)]:
            with self.subTest(n=n, alpha=alpha), self.assertRaises(ValueError):
                conformal_threshold(range(n), alpha)

    def test_false_positive_rate(self):
        runs = 20_000
        for n, alpha in [(19, 0.05), (20, 0.05), (50, 0.10), (9, 0.10)]:
            with self.subTest(n=n, alpha=alpha):
                rng = np.random.default_rng(0)
                cal, new = rng.lognormal(size=(runs, n)), rng.lognormal(size=runs)
                fpr = np.mean([is_defect(x, conformal_threshold(c, alpha)) for c, x in zip(cal, new)])
                margin = 4 * math.sqrt(alpha * (1 - alpha) / runs)
                self.assertLessEqual(fpr, alpha + margin)  # the guarantee
                self.assertGreaterEqual(fpr, alpha - 1 / (n + 1) - margin)  # the threshold is not too high
                self.assertAlmostEqual(fpr, expected_fpr(n, alpha), delta=margin)

    def test_p_value_gives_same_decision(self):
        rng = np.random.default_rng(1)
        for _ in range(5000):
            n = int(rng.integers(19, 60))
            c, x = rng.normal(size=n), rng.normal(1)
            self.assertEqual(bool(is_defect(x, conformal_threshold(c, 0.05))), p_value(x, c) <= 0.05 + 1e-12)


class EdgeCaseTests(unittest.TestCase):
    def test_minimum_sizes(self):
        self.assertEqual(min_calibration_size(0.10), 9)
        self.assertEqual(min_calibration_size(0.05), 19)
        self.assertEqual(min_calibration_size(0.01), 99)
        for alpha in (0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.02, 0.01):
            with self.subTest(alpha=alpha):
                self.assertEqual(min_calibration_size(alpha), math.ceil(1 / alpha - 1e-12) - 1)

    def test_error_carries_the_minimum(self):
        with self.assertRaises(InsufficientCalibrationError) as ctx:
            conformal_threshold([1.0] * 8, 0.10)
        self.assertEqual((ctx.exception.n, ctx.exception.minimum), (8, 9))

    def test_alpha_10_percent_with_9_images_is_the_maximum(self):
        self.assertEqual(conformal_threshold(list(range(9)), 0.10), 8)
        self.assertEqual(conformal_threshold(list(range(10)), 0.10), 9)
        self.assertEqual(conformal_threshold(list(range(20)), 0.10), 18)  # ceil(21 * 0.9) = 19th smallest

    def test_ties_do_not_trigger_alarm(self):
        threshold = conformal_threshold([1.0] * 20, 0.10)
        self.assertFalse(is_defect(1.0, threshold))
        self.assertGreater(p_value(1.0, [1.0] * 20), 0.10)

    def test_order_does_not_matter(self):
        s = np.random.default_rng(2).normal(size=30)
        self.assertEqual(conformal_threshold(s, 0.1), conformal_threshold(s[::-1], 0.1))

    def test_invalid_inputs(self):
        for bad in ([], [np.nan] * 20, [[1.0] * 20]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                conformal_threshold(bad, 0.1)
        for alpha in (0, 1, -0.1, 1.5):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                conformal_threshold(range(50), alpha)

    def test_p_value_range(self):
        cal = np.arange(9.0)
        self.assertEqual(p_value(100.0, cal), 1 / 10)
        self.assertEqual(p_value(-100.0, cal), 1.0)


class ToleranceTests(unittest.TestCase):
    def test_minimum_sizes(self):
        self.assertEqual(min_tolerance_size(0.10, 0.05), 29)  # docs/chunk10.md
        self.assertEqual(min_tolerance_size(0.05, 0.05), 59)
        with self.assertRaises(InsufficientCalibrationError):
            tolerance_threshold(range(28), 0.10, 0.05)
        self.assertEqual(tolerance_threshold(range(29), 0.10, 0.05), 28)

    def test_holds_with_95_percent_confidence(self):
        rng = np.random.default_rng(3)
        n, alpha, runs = 50, 0.10, 4000
        # The FPR of a threshold t is 1 - F(t); with uniform scores F(t) = t.
        fpr = np.array([1 - tolerance_threshold(rng.uniform(size=n), alpha) for _ in range(runs)])
        self.assertLessEqual((fpr > alpha).mean(), 0.05 + 4 * math.sqrt(0.05 * 0.95 / runs))
        conf = np.array([1 - conformal_threshold(rng.uniform(size=n), alpha) for _ in range(runs)])
        self.assertGreater((conf > alpha).mean(), (fpr > alpha).mean())  # average guarantee is weaker


class DrawTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.pool = rng.normal(size=100)
        self.test = np.r_[rng.normal(size=2000), rng.normal(2.0, size=500)]
        self.labels = np.r_[np.zeros(2000, bool), np.ones(500, bool)]

    def test_mean_fpr_near_alpha(self):
        d = calibration_draws(self.pool, self.test, self.labels, n_cal=20, alpha=0.10, draws=200, seed=0)
        self.assertEqual(len(d.fpr), 200)
        s = d.summary()
        self.assertLess(abs(s["fpr_mean"] - 0.10), 0.04)
        self.assertGreater(s["recall_mean"], 0.3)
        self.assertLessEqual(s["fpr_p05"], s["fpr_mean"])
        self.assertLessEqual(s["fpr_mean"], s["fpr_p95"])

    def test_reproducible(self):
        a = calibration_draws(self.pool, self.test, self.labels, 9, 0.1, 50, seed=7)
        b = calibration_draws(self.pool, self.test, self.labels, 9, 0.1, 50, seed=7)
        np.testing.assert_array_equal(a.thresholds, b.thresholds)

    def test_thresholds_ignore_test_labels(self):
        """Leakage test (docs/chunk06.md): removing or shuffling test labels cannot change any threshold."""
        a = calibration_draws(self.pool, self.test, self.labels, 20, 0.1, 50, seed=3)
        shuffled = np.random.default_rng(9).permutation(self.labels)
        b = calibration_draws(self.pool, self.test, shuffled, 20, 0.1, 50, seed=3)
        np.testing.assert_array_equal(a.thresholds, b.thresholds)

    def test_refuses_too_few(self):
        with self.assertRaises(InsufficientCalibrationError):
            calibration_draws(self.pool, self.test, self.labels, 8, 0.10, 10)
        with self.assertRaises(ValueError):
            calibration_draws(self.pool[:5], self.test, self.labels, 9, 0.10, 10)


if __name__ == "__main__":
    unittest.main()
