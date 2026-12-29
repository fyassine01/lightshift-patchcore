"""Metric tests: toy cases, edge cases and independent reference implementations (docs/chunk07.md)."""
import unittest

import numpy as np
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score

from lightshift.metrics import (
    au_pro,
    auroc,
    average_precision,
    bootstrap_ci,
    channel_drift,
    holm,
    operating_point,
    oracle_threshold,
    pixel_metrics,
    ranking_calibration_losses,
)


def brute_force_au_pro(masks, maps, limit):
    """Reference AU-PRO written from the definition: loop over every threshold."""
    regions = []
    for m, a in zip(masks, maps):
        comp, n = label(m, structure=np.ones((3, 3)))
        regions += [a[comp == i] for i in range(1, n + 1)]
    normal = np.concatenate([a[~m] for m, a in zip(masks, maps)])
    points = [(0.0, 0.0)]
    for t in np.unique(np.concatenate([a.ravel() for a in maps]))[::-1]:
        points.append(((normal >= t).mean(), np.mean([(r >= t).mean() for r in regions])))
    fpr, pro = map(np.array, zip(*points))
    keep = fpr <= limit
    x, y = fpr[keep], pro[keep]
    if x[-1] < limit:
        j = np.argmax(fpr > limit)
        y_lim = pro[j - 1] + (limit - fpr[j - 1]) * (pro[j] - pro[j - 1]) / (fpr[j] - fpr[j - 1])
        x, y = np.r_[x, limit], np.r_[y, y_lim]
    return np.trapezoid(y, x) / limit


class ImageMetricTests(unittest.TestCase):
    def test_auroc_matches_sklearn_with_ties(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            y = rng.integers(0, 2, 60)
            y[:2] = [0, 1]
            s = rng.integers(0, 6, 60).astype(float)  # many ties
            self.assertAlmostEqual(auroc(y, s), roc_auc_score(y, s), places=12)

    def test_auroc_edge_cases(self):
        self.assertEqual(auroc([0, 0, 1, 1], [5, 5, 5, 5]), 0.5)  # all scores equal
        self.assertEqual(auroc([0, 1], [0.0, 1.0]), 1.0)
        self.assertEqual(auroc([0, 1], [1.0, 0.0]), 0.0)
        for labels in ([0, 0, 0], [1, 1]):  # only one class
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                auroc(labels, np.arange(len(labels)))
        with self.assertRaises(ValueError):
            auroc([0, 1], [0.0, np.nan])

    def test_operating_point_counts(self):
        y = [0, 0, 0, 0, 1, 1, 1]
        s = [0.1, 0.2, 0.9, 0.5, 0.8, 0.5, 0.95]
        m = operating_point(y, s, 0.5)  # strictly greater: 0.5 is not an alarm
        self.assertEqual((m["tn"], m["fp"], m["fn"], m["tp"]), (3, 1, 1, 2))
        self.assertAlmostEqual(m["fpr"], 0.25)
        self.assertAlmostEqual(m["recall"], 2 / 3)
        self.assertAlmostEqual(m["balanced_accuracy"], (2 / 3 + 0.75) / 2)
        self.assertAlmostEqual(m["f1"], 2 * 2 / (2 * 2 + 1 + 1))
        self.assertAlmostEqual(m["defect_rate"], 3 / 7)

    def test_flag_everything_and_nothing(self):
        y = np.r_[np.zeros(467), np.ones(1258)]  # MVTec AD test set
        s = np.arange(len(y), dtype=float)
        everything = operating_point(y, s, -1)
        self.assertEqual(everything["fpr"], 1.0)
        self.assertAlmostEqual(everything["f1"], 2 * 1258 / (1725 + 1258), places=12)  # F1 floor of chunk03
        nothing = operating_point(y, s, 1e9)
        self.assertEqual((nothing["fpr"], nothing["recall"], nothing["f1"]), (0.0, 0.0, 0.0))
        self.assertTrue(np.isnan(nothing["precision"]))

    def test_average_precision_reports_defect_rate(self):
        r = average_precision([0, 1, 1, 1], [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(r, {"ap": 1.0, "defect_rate": 0.75})

    def test_ranking_and_calibration_losses(self):
        y = np.r_[np.zeros(100), np.ones(100)].astype(bool)
        ref = np.r_[np.linspace(0, 1, 100), np.linspace(2, 3, 100)]
        shifted = ref + 5.0  # pure score shift: ranking intact, source threshold wrong
        losses = ranking_calibration_losses(y, ref, y, shifted, source_threshold=1.5)
        self.assertAlmostEqual(losses["ranking_loss"], 0.0)
        self.assertAlmostEqual(losses["calibration_loss"], 0.5)
        self.assertGreater(operating_point(y, shifted, oracle_threshold(y, shifted))["balanced_accuracy"], 0.999)


class PixelMetricTests(unittest.TestCase):
    def test_au_pro_matches_brute_force(self):
        rng = np.random.default_rng(1)
        for trial in range(15):
            masks, maps = [], []
            for _ in range(3):
                m = np.zeros((12, 12), bool)
                for _ in range(rng.integers(1, 4)):
                    r, c = rng.integers(0, 10, 2)
                    m[r : r + rng.integers(1, 4), c : c + rng.integers(1, 4)] = True
                masks.append(m)
                maps.append(np.round(rng.normal(size=(12, 12)) + 1.5 * m, 1))  # rounding creates ties
            masks.append(np.zeros((12, 12), bool))  # a defect-free image counts for the FPR
            maps.append(np.round(rng.normal(size=(12, 12)), 1))
            for limit in (0.30, 0.05):
                with self.subTest(trial=trial, limit=limit):
                    self.assertAlmostEqual(au_pro(masks, maps, limit), brute_force_au_pro(masks, maps, limit), places=10)

    def test_perfect_and_equal_region_weight(self):
        mask = np.zeros((4, 4), bool)
        mask[1, 1] = True
        auc, pro = pixel_metrics([mask], [mask.astype(float)])
        self.assertAlmostEqual(auc, 1)
        self.assertAlmostEqual(pro, 1)
        self.assertAlmostEqual(au_pro([mask], [mask.astype(float)], 0.05), 1)
        mask = np.zeros((6, 6), bool)
        mask[0, 0] = True
        mask[4:, 4:] = True
        heat = np.zeros_like(mask, dtype=float)
        heat[0, 0] = 1
        self.assertAlmostEqual(au_pro([mask], [heat], 0.30), 0.575, places=5)  # v1 reference value

    def test_invalid(self):
        with self.assertRaises(ValueError):
            au_pro([np.zeros((3, 3), bool)], [np.zeros((3, 3))])
        with self.assertRaises(ValueError):
            au_pro([np.ones((3, 3), bool)], [np.zeros((2, 2))])


class StatisticsTests(unittest.TestCase):
    def test_bootstrap(self):
        v = np.array([0.1, 0.4, 0.35, 0.8, 0.2, 0.5])
        a, b = bootstrap_ci(v, seed=1), bootstrap_ci(v, seed=1)
        self.assertEqual(a, b)
        self.assertLess(a["low"], a["mean"])
        self.assertLess(a["mean"], a["high"])
        self.assertEqual(a["n_units"], 6)
        self.assertEqual(bootstrap_ci([0.3, 0.3, 0.3])["low"], 0.3)
        with self.assertRaises(ValueError):
            bootstrap_ci([0.5])

    def test_holm(self):
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
        np.testing.assert_allclose(holm([0.5, 0.9]), [1.0, 1.0])

    def test_channel_drift(self):
        self.assertEqual(channel_drift([1, 2], [1, 2], [1, 1]), 0.0)
        self.assertEqual(channel_drift([2, 4, 9], [1, 2, 9], [1, 2, 0]), 1.0)  # zero-variance channel skipped
        with self.assertRaises(ValueError):
            channel_drift([1], [1], [0])


if __name__ == "__main__":
    unittest.main()
