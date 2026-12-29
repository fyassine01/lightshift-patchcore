"""Run record and protocol tests (docs/chunk07.md: log commit, config, seed, image IDs)."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from lightshift.config import allocation_grid, check_protocol, load_protocol
from lightshift.runlog import config_hash, write_run_record


class RunRecordTests(unittest.TestCase):
    def test_record_contains_what_reproduction_needs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            write_run_record(
                path,
                run_name="unit",
                seed=7,
                config={"alpha": 0.1},
                groups={"calibration": ["b", "a"], "test": ["c"]},
            )
            record = json.loads(path.read_text(encoding="utf-8"))
        for key in ("date_utc", "git", "seed", "config", "config_sha256", "groups", "versions", "hardware"):
            self.assertIn(key, record)
        self.assertEqual(record["groups"]["calibration"], ["a", "b"])
        self.assertEqual(record["group_sizes"], {"calibration": 2, "test": 1})
        self.assertRegex(record["git"]["commit"], r"^([0-9a-f]{40}|unknown)$")
        self.assertIn("numpy", record["versions"])

    def test_config_hash_is_order_independent(self):
        self.assertEqual(config_hash({"a": 1, "b": [1, 2]}), config_hash({"b": [1, 2], "a": 1}))
        self.assertNotEqual(config_hash({"a": 1}), config_hash({"a": 2}))

    def test_seed_must_be_int(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(TypeError):
            write_run_record(Path(tmp) / "r.json", run_name="x", seed="0", config={}, groups={})


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.protocol = load_protocol()

    def test_frozen_values(self):
        self.assertEqual(self.protocol["calibration"]["alpha"], 0.10)
        self.assertEqual(self.protocol["budget"]["total_target_images"], [10, 20, 30, 50])
        grid = allocation_grid(self.protocol)
        for n, pairs in grid.items():
            self.assertIn((0, n), pairs)  # calibration-only control at the same budget
            self.assertTrue(all(c >= 9 and r + c == n for r, c in pairs))

    def test_rule_violations_are_refused(self):
        for path, value in [
            (("calibration", "calibration_draws"), 20),
            (("calibration", "min_calibration_images"), 5),
            (("splits", "seeds"), [0, 1, 2]),
            (("budget", "n_calibration", "20"), [5, 20]),
            (("budget", "n_calibration", "20"), [9, 15]),  # no calibration-only control
        ]:
            bad = copy.deepcopy(self.protocol)
            node = bad
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                check_protocol(bad)


if __name__ == "__main__":
    unittest.main()
