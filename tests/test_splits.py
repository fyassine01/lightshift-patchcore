"""Split and leakage tests (docs/chunk04.md "Problem 3", docs/chunk06.md, docs/chunk07.md)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lightshift.splits import (
    LeakageError,
    allocations,
    assign_images,
    check_disjoint,
    check_manifest,
    draw_allocation,
    group_counts,
    read_manifest,
    split_scenes,
    write_manifest,
)


def records(n_scenes=40, lightings=("ref", "dark", "warm")):
    """One image per scene and lighting, as in M2AD (specimen x illumination)."""
    return [
        dict(image_id=f"s{s:03d}_{light}", scene_id=f"s{s:03d}", lighting=light)
        for s in range(n_scenes)
        for light in lightings
    ]


SIZES = {"bank": 15, "source_calibration": 5, "target_pool": 12}


class SplitTests(unittest.TestCase):
    def test_groups_are_disjoint_and_complete(self):
        scenes = [f"s{i:03d}" for i in range(40)]
        groups = split_scenes(scenes, SIZES, seed=0, rest="test")
        self.assertEqual({k: len(v) for k, v in groups.items()}, {**SIZES, "test": 8})
        self.assertEqual(sorted(sum(groups.values(), [])), scenes)
        check_disjoint(groups)

    def test_deterministic_and_seed_dependent(self):
        scenes = [f"s{i:03d}" for i in range(40)]
        a, b = split_scenes(scenes, SIZES, 0, "test"), split_scenes(scenes, SIZES, 0, "test")
        self.assertEqual(a, b)
        self.assertNotEqual(a, split_scenes(scenes, SIZES, 1, "test"))
        self.assertEqual(a, split_scenes(reversed(scenes), SIZES, 0, "test"))  # input order is irrelevant

    def test_a_scene_never_crosses_groups_under_other_lightings(self):
        rows = records()
        groups = split_scenes({r["scene_id"] for r in rows}, SIZES, seed=3, rest="test")
        manifest = assign_images(rows, groups)
        check_manifest(manifest, require=("bank", "target_pool", "test"))
        scene_groups = {}
        for r in manifest:
            scene_groups.setdefault(r["scene_id"], set()).add(r["group"])
        self.assertTrue(all(len(g) == 1 for g in scene_groups.values()))
        counts = group_counts(manifest)
        self.assertEqual(counts["bank"], {"images": 45, "scenes": 15})

    def test_leak_is_detected(self):
        rows = [
            dict(image_id="s1_ref", scene_id="s1", group="calibration"),
            dict(image_id="s1_dark", scene_id="s1", group="test"),
            dict(image_id="s2_ref", scene_id="s2", group="bank"),
            dict(image_id="s3_ref", scene_id="s3", group="correction"),
        ]
        with self.assertRaises(LeakageError):
            check_manifest(rows)
        with self.assertRaises(LeakageError):
            check_disjoint({"correction": ["a", "b"], "calibration": ["b", "c"]})

    def test_missing_group_and_too_many_scenes(self):
        with self.assertRaises(ValueError):
            check_manifest([dict(image_id="a", scene_id="a", group="bank")])
        with self.assertRaises(ValueError):
            split_scenes(range(10), {"bank": 8, "test": 5}, seed=0)
        with self.assertRaises(ValueError):
            split_scenes(range(10), {"memory": 2}, seed=0)

    def test_manifest_round_trip(self):
        rows = assign_images(records(10), {"test": [f"s{i:03d}" for i in range(10)]})
        with tempfile.TemporaryDirectory() as tmp:
            path = write_manifest(Path(tmp) / "manifest.csv", rows)
            self.assertEqual(read_manifest(path), [{k: str(v) for k, v in r.items()} for r in rows])


class AllocationTests(unittest.TestCase):
    def test_every_allocation_has_9_calibration_images_at_alpha_10(self):
        for n in (10, 20, 30, 50):
            pairs = allocations(n, 0.10)
            self.assertIn((0, n), pairs)  # calibration only
            self.assertTrue(all(c >= 9 and r + c == n and r >= 0 for r, c in pairs))
            self.assertEqual(len(pairs), n - 9 + 1)

    def test_invalid_budgets(self):
        with self.assertRaises(ValueError):
            allocations(8, 0.10)
        with self.assertRaises(ValueError):
            allocations(20, 0.10, [5, 20])

    def test_draw_is_disjoint_and_inside_the_pool(self):
        pool = [f"p{i}" for i in range(50)]
        rng = np.random.default_rng(0)
        for n_corr, n_cal in [(0, 50), (41, 9), (20, 20), (1, 9)]:
            corr, cal = draw_allocation(pool, n_corr, n_cal, rng)
            self.assertEqual((len(corr), len(cal)), (n_corr, n_cal))
            self.assertFalse(set(corr) & set(cal))
            self.assertTrue(set(corr) | set(cal) <= set(pool))
        with self.assertRaises(ValueError):
            draw_allocation(pool, 30, 30, rng)


if __name__ == "__main__":
    unittest.main()
