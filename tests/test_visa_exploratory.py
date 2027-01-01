"""The fast path of experiments/visa_exploratory.py against the project's own classes (synthetic features only)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import visa_exploratory as ve                                                   # noqa: E402
import visa_exploratory_report as report                                        # noqa: E402

from lightshift import shifts                                                   # noqa: E402
from lightshift.methods import alignment as b2                                  # noqa: E402


class FastPathTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.source = torch.tensor(rng.normal(1, 2, (6, 40, 16)), dtype=torch.float32)
        self.target = torch.tensor(rng.normal(3, 0.7, (5, 40, 16)), dtype=torch.float32)
        self.stats = b2.estimate_statistics([f.numpy() for f in self.source])
        self.pair = ve.statistics(*ve.moments(self.source))

    def test_b2a_equals_the_project_class(self):
        reference = b2.make_alignment("b2a").fit(self.stats, [f.numpy() for f in self.target], list("abcde"))
        gain, offset = ve.affine(self.pair, ve.statistics(*ve.moments(self.target)))
        for f in self.target:
            np.testing.assert_allclose((f * gain + offset).numpy(), reference.transform(f.numpy()), atol=1e-4)

    def test_cap_limits_the_gain(self):
        target = ve.statistics(*ve.moments(self.target))
        self.assertGreater(float(ve.affine(self.pair, target)[0].max()), 2)
        self.assertLessEqual(float(ve.affine(self.pair, target, 2.0)[0].max()), 2)

    def test_b2b_equals_the_project_class(self):
        reference = b2.make_alignment("b2b").fit(self.stats)
        for f, g in zip(self.target, ve.instance_aligned(self.target, self.pair)):
            np.testing.assert_allclose(g.numpy(), reference.transform(f.numpy()), atol=1e-4)

    def test_coral_power_equals_the_project_class(self):
        stats = b2.estimate_statistics([f.numpy() for f in self.source], covariance=True)
        reference = b2.make_alignment("b2c", 0.1).fit(stats, [f.numpy() for f in self.target], list("abcde"))
        cov = b2.estimate_statistics([f.numpy() for f in self.target], covariance=True).covariance
        matrix = (b2._matrix_power(b2.shrink(cov, 0.1), -0.5, b2.EPS)
                  @ b2._matrix_power(b2.shrink(stats.covariance, 0.1), 0.5, b2.EPS))
        np.testing.assert_allclose(matrix, reference._matrix, atol=1e-9)

    def test_scores_equal_brute_force(self):
        bank = self.source.reshape(-1, 16)[:50]
        brute = ((self.target[:, :, None] - bank) ** 2).sum(-1).min(-1).values
        np.testing.assert_allclose(ve.patch_scores(self.target, bank), brute.numpy(), rtol=1e-3)

    def test_b1_never_contains_the_tested_family(self):
        for family in shifts.LIGHTING_FAMILIES:
            self.assertNotIn(family, {p[0] for p in ve.light_plan(150, family)})
        self.assertEqual({p[0] for p in ve.light_plan(150, "blur")}, set(shifts.LIGHTING_FAMILIES))

    def test_pilot_objects_are_refused(self):
        for obj in ve.PILOT_OBJECTS + ("bottle",):
            with self.assertRaises(ValueError):
                ve.groups_of(obj, 0)


class ReportTest(unittest.TestCase):
    """Alarm rates recomputed by the report equal those stored by the run, for one and several corrections."""

    def setUp(self):
        rng = np.random.default_rng(1)
        labels = np.array([0] * 30 + [1] * 20)
        pool, self.cell = rng.normal(0, 1, (2, 40)), {"labels": labels}
        scores = rng.normal(0, 1, (2, 50)) + 2 * labels
        self.cell["scores|PatchCore"], self.cell["scores|b2a"] = scores[0], scores
        self.cell["draws|PatchCore"] = np.array([[1.0, 0, 0]])
        self.cell["draws|PatchCore+B3"] = ve.rates(pool[0], scores[0], labels, 20, 30, rng)
        self.cell["draws|b2a+B3"] = np.concatenate([ve.rates(p, s, labels, 10, 15, rng) for p, s in zip(pool, scores)])

    def test_rates_match_the_stored_draws(self):
        normal = self.cell["labels"] == 0
        for method, key in (("B3", "PatchCore+B3"), ("b2a+B3", "b2a+B3")):
            q, f1 = report.alarms(self.cell, method)
            self.assertAlmostEqual(q[normal].mean(), self.cell[f"draws|{key}"][:, 1].mean())
            self.assertAlmostEqual(q[~normal].mean(), self.cell[f"draws|{key}"][:, 2].mean())
            self.assertEqual(len(f1), 30)

    def test_a_method_does_not_differ_from_itself(self):
        cells = {c: self.cell for c in [("reference", 0)] + report.SHIFTED}
        out = report.paired_intervals({"x": cells}, "B3", "B3", report.SHIFTED, 100)
        self.assertEqual(out["fpr"], (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
