import unittest

import numpy as np

from lightshift.calibration import cutoff


class ConformalTests(unittest.TestCase):
    def test_supported_and_insufficient_sample_sizes(self):
        self.assertEqual(cutoff(list(range(20))), 19)
        self.assertEqual(cutoff(list(range(5))), float("inf"))

    def test_exchangeable_coverage_by_leave_one_out(self):
        # Chacune des 21 positions est aussi probable pour la prochaine normale.
        values = np.random.default_rng(42).normal(size=21).tolist()
        alarms = [score > cutoff(values[:i] + values[i + 1 :]) for i, score in enumerate(values)]
        self.assertEqual(sum(alarms), 1)

    def test_ties_do_not_trigger_alarm(self):
        self.assertFalse(1 > cutoff([1] * 20))


if __name__ == "__main__":
    unittest.main()
