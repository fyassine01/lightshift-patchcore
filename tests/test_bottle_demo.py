"""Photo groups of scripts/prepare_bottle_demo.py (generated images in a temporary folder, no model)."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_bottle_demo as demo                                              # noqa: E402

GROUPS = {"bank", "source_calibration", "calibration_normales", "test_normales", "test_defauts"}


def fake_bottle(root: Path, train: int = 205) -> Path:
    rng = np.random.default_rng(0)
    for folder, n in (("train/good", train), ("test/good", 12), ("test/broken_large", 8), ("test/contamination", 8)):
        (root / folder).mkdir(parents=True)
        for i in range(n):
            Image.fromarray(rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)).save(root / folder / f"{i:03d}.png")
    return root


class BottleDemoTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_groups_are_disjoint_and_come_from_the_right_set(self):
        groups = demo.draw(fake_bottle(self.root))
        self.assertEqual(set(groups), GROUPS)
        files = [p for group in groups.values() for p in group]
        self.assertEqual(len(files), len(set(files)))
        for name, paths in groups.items():
            self.assertEqual(len(paths), demo.SIZES.get(name, demo.N_TEST))
            split = "test" if name.startswith("test") else "train"
            self.assertEqual({p.parent.parent.name for p in paths}, {split})
            self.assertEqual({p.parent.name == "good" for p in paths}, {name != "test_defauts"})

    def test_draw_is_fixed_by_the_seed(self):
        data = fake_bottle(self.root)
        self.assertEqual(demo.draw(data, 0), demo.draw(data, 0))
        self.assertNotEqual(demo.draw(data, 0), demo.draw(data, 1))

    def test_too_few_training_photos(self):
        with self.assertRaises(ValueError):
            demo.draw(fake_bottle(self.root, train=50))

    def test_photos_are_refused_inside_the_repository(self):
        target = ROOT / "outputs" / "photos_interdites"
        with mock.patch.object(sys, "argv", ["prepare", "--photos", str(target)]), self.assertRaises(SystemExit):
            demo.main()
        self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
