"""Shift generator tests (docs/chunk04.md, docs/chunk05.md)."""
import unittest

import numpy as np
from PIL import Image

from lightshift.shifts import (
    LEVELS,
    LIGHTING_FAMILIES,
    MOVES_PIXELS,
    PARAMETERS,
    ShiftLeakError,
    apply_shift,
    check_unseen,
    conditions,
    describe,
    is_greyscale,
    leave_one_family_out,
)


def colour_image(seed=0, size=(48, 64)):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(20, 236, (*size, 3), dtype=np.uint8))


class ShiftTests(unittest.TestCase):
    def test_every_family_has_every_level(self):
        for family in PARAMETERS:
            self.assertEqual(set(PARAMETERS[family]), set(LEVELS))

    def test_level_zero_is_identity(self):
        img = colour_image()
        for family in PARAMETERS:
            np.testing.assert_array_equal(np.asarray(apply_shift(img, family, 0)), np.asarray(img))

    def test_deterministic_and_same_size(self):
        img = colour_image(1)
        for family in PARAMETERS:
            for level in LEVELS:
                a, b = apply_shift(img, family, level), apply_shift(img, family, level)
                self.assertEqual(a.size, img.size)
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    def test_darkening_families_reduce_mean_monotonically(self):
        img = colour_image(2)
        for family in ("brightness", "gamma", "shade"):
            means = [np.asarray(apply_shift(img, family, level)).mean() for level in (0, *LEVELS)]
            self.assertTrue(all(a > b for a, b in zip(means, means[1:])), family)

    def test_contrast_reduces_spread(self):
        img = colour_image(3)
        spreads = [np.asarray(apply_shift(img, "contrast", level)).std() for level in (0, *LEVELS)]
        self.assertTrue(all(a > b for a, b in zip(spreads, spreads[1:])))

    def test_photometric_shifts_do_not_move_pixels(self):
        """A pixelwise map keeps a mask valid: equal input pixels give equal output pixels."""
        img = np.zeros((32, 40, 3), np.uint8)
        img[:] = (90, 120, 60)  # coloured, so that temperature is allowed
        img[10:20, 5:15] = (200, 180, 150)  # a bright square, the "defect"
        pil = Image.fromarray(img)
        inside = np.zeros((32, 40), bool)
        inside[10:20, 5:15] = True
        for family in ("brightness", "gamma", "temperature"):
            out = np.asarray(apply_shift(pil, family, 2)).astype(int)
            self.assertEqual(len(np.unique(out[inside].reshape(-1, 3), axis=0)), 1, family)
            self.assertEqual(len(np.unique(out[~inside].reshape(-1, 3), axis=0)), 1, family)
        self.assertEqual(MOVES_PIXELS, {"perspective"})

    def test_temperature_refused_on_greyscale(self):
        grey = Image.fromarray(np.full((16, 16), 128, np.uint8), mode="L")
        grey_rgb = grey.convert("RGB")
        self.assertTrue(is_greyscale(grey) and is_greyscale(grey_rgb))
        self.assertFalse(is_greyscale(colour_image()))
        for image in (grey, grey_rgb):
            with self.assertRaises(ValueError):
                apply_shift(image, "temperature", 1)
        apply_shift(grey, "brightness", 1)  # other families stay allowed

    def test_unknown_family_or_level(self):
        for family, level in [("fog", 1), ("brightness", 4), ("fog", 0)]:
            with self.subTest(family=family, level=level), self.assertRaises(ValueError):
                apply_shift(colour_image(), family, level)

    def test_describe_logs_parameters(self):
        self.assertEqual(describe("brightness", 2), {"family": "brightness", "level": 2, "factor": 0.6})
        self.assertEqual(describe("gamma", 3)["exponent"], 2.05)
        self.assertEqual(describe("brightness", 0), {"family": "brightness", "level": 0})

    def test_conditions(self):
        c = conditions()
        self.assertEqual(c[0], ("reference", 0))
        self.assertEqual(len(c), 1 + len(LIGHTING_FAMILIES) * len(LEVELS))


class LeaveOneFamilyOutTests(unittest.TestCase):
    def test_bank_never_contains_the_tested_family(self):
        for family in LIGHTING_FAMILIES:
            bank = leave_one_family_out(family)
            self.assertNotIn(family, bank)
            self.assertEqual(len(bank), len(LIGHTING_FAMILIES) - 1)
            check_unseen(bank, family)

    def test_seen_family_is_refused(self):
        """The v1 'mixed' B1 bank (all five families) tested on brightness must be refused."""
        with self.assertRaises(ShiftLeakError):
            check_unseen(LIGHTING_FAMILIES, "brightness")


if __name__ == "__main__":
    unittest.main()
