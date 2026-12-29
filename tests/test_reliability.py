"""FPR reliability and dependence-aware intervals (milestone 1 review, points 4 and 5)."""
import copy
import unittest

import numpy as np

from lightshift.config import (
    PROTOCOL_TOML,
    SelectionNotFrozenError,
    check_protocol,
    load_protocol,
    require_frozen_selection,
)
from lightshift.metrics import (
    binomial_ci,
    cluster_bootstrap_ci,
    fpr_reliability,
    fpr_upper_bound,
    min_units_for_margin,
    two_stage_bootstrap_ci,
)


def fpr(alarm, label):
    return alarm[~label].mean()


class FprReliabilityTests(unittest.TestCase):
    def test_zero_alarm_bounds_match_chunk04(self):
        # docs/chunk04.md, problem 5: 12 -> < 22.1 %, 32 -> < 8.9 %, 59 -> < 5.0 %, 467 -> < 0.7 %
        for m, bound in [(12, 0.221), (32, 0.089), (59, 0.050), (467, 0.007)]:
            self.assertAlmostEqual(fpr_upper_bound(0, m), bound, delta=0.0015)
        self.assertGreater(fpr_upper_bound(0, 58), 0.05)
        self.assertLess(fpr_upper_bound(0, 59), 0.05)

    def test_clopper_pearson(self):
        low, high = binomial_ci(10, 100)
        self.assertAlmostEqual(low, 0.0490, places=3)
        self.assertAlmostEqual(high, 0.1762, places=3)
        self.assertEqual(binomial_ci(0, 10)[0], 0.0)
        self.assertEqual(binomial_ci(10, 10)[1], 1.0)
        with self.assertRaises(ValueError):
            binomial_ci(3, 2)

    def test_low_sample_flag(self):
        self.assertEqual(min_units_for_margin(0.10, 0.02), 865)
        small = fpr_reliability(fp=2, n_normal_units=30, alpha=0.10)  # a pool-sized test set is far too small
        self.assertTrue(small["low_sample"])
        self.assertGreater(small["ci_high"] - small["ci_low"], 0.2)
        self.assertFalse(fpr_reliability(fp=90, n_normal_units=900, alpha=0.10)["low_sample"])


class ClusterBootstrapTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.n = 60  # specimens
        normal = rng.random(self.n) < 0.7
        alarm = rng.random(self.n) < np.where(normal, 0.1, 0.8)
        # Each specimen is seen 5 times (5 views/lightings) with the SAME outcome: fully correlated.
        self.k = 5
        self.clusters = np.repeat(np.arange(self.n), self.k)
        self.alarm, self.label = np.repeat(alarm, self.k), np.repeat(~normal, self.k)
        self.unique = (alarm, ~normal)

    def width(self, r):
        return r["high"] - r["low"]

    def test_duplicated_images_do_not_shrink_the_interval(self):
        by_specimen = cluster_bootstrap_ci(fpr, self.clusters, n_boot=3000, seed=1, alarm=self.alarm, label=self.label)
        by_image = cluster_bootstrap_ci(fpr, np.arange(len(self.clusters)), n_boot=3000, seed=1,
                                        alarm=self.alarm, label=self.label)
        one_per_specimen = cluster_bootstrap_ci(fpr, np.arange(self.n), n_boot=3000, seed=1,
                                                alarm=self.unique[0], label=self.unique[1])
        self.assertAlmostEqual(self.width(by_specimen), self.width(one_per_specimen), delta=0.03)
        self.assertLess(self.width(by_image), 0.7 * self.width(by_specimen))  # naive resampling is too optimistic
        self.assertEqual(by_specimen["n_clusters"], self.n)

    def test_reproducible_and_estimate(self):
        a = cluster_bootstrap_ci(fpr, self.clusters, n_boot=500, seed=4, alarm=self.alarm, label=self.label)
        b = cluster_bootstrap_ci(fpr, self.clusters, n_boot=500, seed=4, alarm=self.alarm, label=self.label)
        self.assertEqual(a, b)
        self.assertAlmostEqual(a["estimate"], fpr(*self.unique))
        self.assertLessEqual(a["low"], a["estimate"])
        self.assertLessEqual(a["estimate"], a["high"])

    def test_two_stage(self):
        rng = np.random.default_rng(2)
        cats = {}
        for c in range(6):
            specimens = np.repeat(np.arange(20), 3)
            label = np.repeat(rng.random(20) < 0.5, 3)
            label[:3], label[3:6] = False, True
            alarm = rng.random(60) < np.where(label, 0.8, 0.05 + 0.05 * c)
            cats[f"c{c}"] = {"clusters": specimens, "alarm": alarm, "label": label}
        r = two_stage_bootstrap_ci(fpr, cats, n_boot=1000, seed=0)
        self.assertEqual(r["n_categories"], 6)
        self.assertLess(r["low"], r["estimate"])
        self.assertLess(r["estimate"], r["high"])
        with self.assertRaises(ValueError):
            two_stage_bootstrap_ci(fpr, {"only": cats["c0"]})


class ProtocolReviewTests(unittest.TestCase):
    def setUp(self):
        self.protocol = load_protocol()

    def test_review_decisions(self):
        p = self.protocol
        self.assertEqual(p["calibration"]["alpha"], 0.10)
        self.assertEqual(p["calibration"]["min_calibration_images"], 9)
        self.assertEqual(p["budget"]["primary_budget"], 20)
        self.assertEqual(p["main_comparison"]["budget"], 20)
        self.assertEqual(p["acceptance"]["engineering_margin"], 0.02)
        self.assertIn("NOT a statistical guarantee", PROTOCOL_TOML.read_text(encoding="utf-8"))
        self.assertIn("E[FPR] <= alpha", p["calibration"]["marginal_guarantee"])
        self.assertIn("P(FPR <= alpha)", p["calibration"]["tolerance_guarantee"])
        self.assertEqual(p["datasets"]["m2ad"]["protocol"], "custom single-view cross-illumination protocol")
        self.assertIn("not M2AD-Invariant", p["datasets"]["m2ad"]["not_the_official_benchmark"])

    def test_evaluation_refused_before_visa_selection(self):
        import json
        import tempfile
        from pathlib import Path

        from lightshift.runlog import config_hash

        with self.assertRaises(SelectionNotFrozenError):
            require_frozen_selection(self.protocol, Path("does/not/exist.json"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "visa_selection.json"
            record = dict(frozen_allocation="11+9", frozen_b2_variant="b2a", frozen_by_run="runs/visa.json",
                          frozen_at_commit="abc", protocol_sha256=config_hash(self.protocol))
            path.write_text(json.dumps({**record, "frozen_b2_variant": ""}), encoding="utf-8")
            with self.assertRaises(SelectionNotFrozenError):  # incomplete record
                require_frozen_selection(self.protocol, path)
            path.write_text(json.dumps(record), encoding="utf-8")
            self.assertEqual(require_frozen_selection(self.protocol, path)["frozen_allocation"], "11+9")
            path.write_text(json.dumps({**record, "frozen_allocation": "15+5"}), encoding="utf-8")
            with self.assertRaises(ValueError):  # fewer than 9 calibration images
                require_frozen_selection(self.protocol, path)
            path.write_text(json.dumps({**record, "protocol_sha256": "0" * 64}), encoding="utf-8")
            with self.assertRaises(ValueError):  # selected under another protocol
                require_frozen_selection(self.protocol, path)

    def test_frozen_protocol_matches_its_lock(self):
        # v2.1 (milestone 1 freeze) is kept unchanged next to the active v2.2.
        from lightshift.config import PROTOCOL_V21_LOCK, PROTOCOL_V21_TOML, check_frozen

        v21 = load_protocol(PROTOCOL_V21_TOML)
        lock = check_frozen(v21, PROTOCOL_V21_LOCK)
        self.assertEqual(lock["base_commit"], "9a34db2")
        edited = copy.deepcopy(v21)
        edited["calibration"]["alpha"] = 0.05
        with self.assertRaises(ValueError):
            check_frozen(edited, PROTOCOL_V21_LOCK)
        active = check_frozen(self.protocol)
        self.assertEqual(active["based_on"]["protocol_sha256"], lock["protocol_sha256"])
        edited = copy.deepcopy(self.protocol)
        edited["calibration"]["alpha"] = 0.05
        with self.assertRaises(ValueError):
            check_frozen(edited)

    def test_main_comparison_must_use_primary_budget(self):
        bad = copy.deepcopy(self.protocol)
        bad["main_comparison"]["budget"] = 50
        with self.assertRaises(ValueError):
            check_protocol(bad)


if __name__ == "__main__":
    unittest.main()
