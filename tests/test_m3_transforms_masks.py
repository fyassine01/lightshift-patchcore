"""Milestone 3 pilot: image pipeline (D18, R1) and mask pipeline (R3, R4, D20, V1). Synthetic data only."""
import unittest

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter

from lightshift import patchcore as pc
from lightshift.pilot import masks as pm
from lightshift.pilot import transforms as pt
from lightshift.shifts import apply_shift


def random_image(w=320, h=250, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


class ImagePipelineTests(unittest.TestCase):
    def test_reference_is_bit_identical_to_the_milestone2_transform(self):
        for size in ((320, 250), (250, 320), (224, 224), (1000, 700)):
            img = random_image(*size)
            self.assertTrue(torch.equal(pt.pilot_tensor(img, "reference", 0), pc.image_transform()(img)), size)

    def test_shift_is_applied_after_the_crop(self):
        img = random_image()
        canonical = pt.canonical_image(img)
        self.assertEqual(canonical.size, (224, 224))
        expected = ImageEnhance.Contrast(canonical).enhance(0.6)       # mean grey of the 224 x 224 input
        np.testing.assert_array_equal(np.asarray(pt.shifted_canonical(img, "contrast", 2)), np.asarray(expected))
        v1 = pt.canonical_image(apply_shift(img, "contrast", 2))     # v1 order: shift the original first
        self.assertFalse(np.array_equal(np.asarray(v1), np.asarray(expected)))

    def test_blur_radius_is_in_model_input_pixels(self):
        img = random_image(1000, 800)
        canonical = pt.canonical_image(img)
        for level in (1, 2, 3):
            expected = canonical.filter(ImageFilter.GaussianBlur(float(level)))
            np.testing.assert_array_equal(np.asarray(pt.shifted_canonical(img, "blur", level)), np.asarray(expected))
        v1 = pt.canonical_image(apply_shift(img, "blur", 3))         # 3 px on the original: weaker after resizing
        detail = lambda a: np.abs(np.diff(np.asarray(a, dtype=float), axis=1)).mean()  # noqa: E731
        self.assertGreater(detail(v1), detail(pt.shifted_canonical(img, "blur", 3)))

    def test_perspective_displacement_in_model_input_pixels(self):
        self.assertAlmostEqual(pt.perspective_edge_displacement_px(1), 224 * 0.18 / 1.18)
        self.assertEqual([round(pt.perspective_edge_displacement_px(lvl), 1) for lvl in (1, 2, 3)], [34.2, 59.3, 78.5])
        x = np.zeros((224, 224, 3), np.uint8)
        x[:, 150] = 255
        out = np.asarray(apply_shift(Image.fromarray(x), "perspective", 1)).astype(float)[112, :, 0]
        expected = 150 / (1 - 0.18 * 150 / 224)                        # x / (1 + c x / W) = 150
        self.assertLess(abs(np.average(np.arange(224), weights=out) - expected), 1.5)

    def test_conditions_and_logged_units(self):
        colour, grey = pt.conditions(), pt.conditions(greyscale=True)
        self.assertEqual(colour[0], ("reference", 0))
        self.assertEqual((len(colour), len(grey)), (22, 19))
        self.assertNotIn(("temperature", 1), grey)
        self.assertIn("224", pt.describe_condition("blur", 2)["units"])
        self.assertIn("right_edge_displacement_px", pt.describe_condition("perspective", 3))
        self.assertNotIn("units", pt.describe_condition("gamma", 2))
        self.assertEqual(pt.describe_condition("gamma", 2)["order_version"], pt.ORDER_VERSION)

    def test_contrast_shade_and_blur_do_not_move_pixels(self):
        """Extends test_photometric_shifts_do_not_move_pixels (§3.5): the defect stays where it is."""
        background = np.full((64, 64, 3), (90, 120, 60), np.uint8)
        img = background.copy()
        img[27:37, 27:37] = (200, 180, 150)
        square = np.zeros((64, 64), bool)
        square[27:37, 27:37] = True
        for family in ("contrast", "shade", "blur"):
            for level in (1, 2, 3):
                a = np.asarray(apply_shift(Image.fromarray(img), family, level)).astype(float)
                b = np.asarray(apply_shift(Image.fromarray(background), family, level)).astype(float)
                diff = np.abs(a - b).sum(-1)
                if family == "contrast":                               # remove the uniform mean-grey offset
                    diff = np.clip(diff - np.median(diff), 0, None)
                    self.assertGreater(diff[square].min(), 0, level)
                    self.assertFalse(diff[~square].any(), level)
                if family == "shade":                                  # pointwise: only the defect changes
                    # (contrast pivots on each image's own mean grey, and blur spreads the edge)
                    self.assertFalse(diff[~square].any(), (family, level))
                yy, xx = np.mgrid[0:64, 0:64]
                self.assertAlmostEqual(float((diff * yy).sum() / diff.sum()), 31.5, delta=0.5)
                if family != "shade":                                  # shade's gain varies along x
                    self.assertAlmostEqual(float((diff * xx).sum() / diff.sum()), 31.5, delta=0.5)


class MaskEncodingTests(unittest.TestCase):
    def setUp(self):
        self.square = np.zeros((40, 50), np.uint8)
        self.square[10:20, 15:30] = 1

    def test_supported_binary_encodings(self):
        cases = {
            "0/255 L": (Image.fromarray(self.square * 255), "0/255"),
            "0/1 L": (Image.fromarray(self.square), "0/1"),
            "mode 1": (Image.fromarray(self.square.astype(bool)), "0/1"),
            "16 bit": (Image.fromarray((self.square * 255).astype(np.uint16)), "0/255"),
            "RGB equal": (Image.fromarray(np.repeat(self.square[..., None] * 255, 3, -1)), "0/255"),
        }
        for name, (image, encoding) in cases.items():
            binary, used = pm.binarize_mask(image)
            np.testing.assert_array_equal(binary, self.square, name)
            self.assertEqual(used, encoding, name)
        empty, _ = pm.binarize_mask(Image.fromarray(np.zeros((5, 5), np.uint8)))
        self.assertFalse(empty.any())

    def test_unsafe_encodings_stop(self):
        anti_aliased = (self.square * 255).astype(np.uint8)
        anti_aliased[10, 15:30] = 128                                   # {0, 128, 255}: an interpolated edge
        mixed = self.square.copy()
        mixed[0, 0] = 255                                               # {0, 1, 255}: two encodings at once
        bad = {
            "anti-aliased": (Image.fromarray(anti_aliased), [0, 128, 255]),
            "mixed encodings": (Image.fromarray(mixed), [0, 1, 255]),
            "class ids": (Image.fromarray((self.square * 3).astype(np.uint8)), [0, 3]),
            "all 255 but one 7": (Image.fromarray(np.where(self.square, 255, 7).astype(np.uint8)), [7, 255]),
        }
        for name, (image, values) in bad.items():
            with self.assertRaises(pm.MaskEncodingError, msg=name):
                pm.binarize_mask(image)
            self.assertEqual(pm.inspect_mask(image)["values"], values, name)   # logged, not silently fixed
        unreadable = {
            "palette": Image.fromarray(self.square).convert("P"),
            "rgb different": Image.fromarray(np.dstack([self.square * 255, self.square * 0,
                                                        self.square * 255]).astype(np.uint8)),
            "rgba": Image.fromarray(self.square * 255).convert("RGBA"),
        }
        for name, image in unreadable.items():
            with self.assertRaises(pm.MaskEncodingError, msg=name):
                pm.binarize_mask(image)
            self.assertIn("error", pm.inspect_mask(image), name)

    def test_multiclass_needs_the_documented_mapping(self):
        multi = Image.fromarray((self.square * 2).astype(np.uint8))
        multi.putpixel((0, 0), 1)
        with self.assertRaises(pm.MaskEncodingError):
            pm.binarize_mask(multi)
        with self.assertRaises(pm.MaskEncodingError):
            pm.MulticlassMapping({0: 0, 1: 1, 2: 1}, source="")
        with self.assertRaises(pm.MaskEncodingError):
            pm.binarize_mask(multi, pm.MulticlassMapping({0: 0, 2: 1}, source="documented mapping"))
        binary, used = pm.binarize_mask(multi, pm.MulticlassMapping({0: 0, 1: 1, 2: 1}, source="documented mapping"))
        self.assertEqual(int(binary.sum()), int(self.square.sum()) + 1)
        self.assertIn("documented mapping", used)
        palette = Image.fromarray(self.square).convert("P")
        binary, _ = pm.binarize_mask(palette, pm.MulticlassMapping({0: 0, 1: 1}, source="documented palette"))
        np.testing.assert_array_equal(binary, self.square)

    def test_inspection_never_raises_and_summary_stops_on_errors(self):
        good = pm.inspect_mask(Image.fromarray(self.square * 255))
        self.assertEqual((good["mode"], good["values"]), ("L", [0, 255]))
        palette = pm.inspect_mask(Image.fromarray(self.square).convert("P"))
        self.assertIn("error", palette)
        summary = pm.encoding_summary([("a", good), ("b", pm.inspect_mask(Image.fromarray(self.square)))])
        self.assertEqual((summary["status"], summary["encodings"]), ("PASS", {"0/255": 1, "0/1": 1}))
        self.assertEqual(pm.encoding_summary([("a", good), ("p", palette)])["status"], "STOP")


class MaskPipelineTests(unittest.TestCase):
    def test_nearest_resize_keeps_masks_binary_and_matches_image_geometry(self):
        rng = np.random.default_rng(1)
        binary = (rng.random((480, 600)) > 0.7).astype(np.uint8)
        before, after = pm.pilot_mask_pipeline(binary)
        self.assertEqual((before.shape, after.shape), ((256, 320), (224, 224)))
        self.assertTrue(set(np.unique(before)) <= {0, 1} and set(np.unique(after)) <= {0, 1})
        img = np.full((480, 600, 3), 40, np.uint8)
        mask = np.zeros((480, 600), np.uint8)
        img[200:300, 250:400] = 230
        mask[200:300, 250:400] = 1
        bright = np.asarray(pt.canonical_image(Image.fromarray(img)).convert("L")) > 135
        m = pm.pilot_mask_pipeline(mask)[1].astype(bool)
        self.assertGreater((bright & m).sum() / (bright | m).sum(), 0.95)

    def test_evaluation_mask(self):
        self.assertFalse(pm.evaluation_mask(None).any())
        square = np.zeros((240, 300), np.uint8)
        square[100:140, 120:180] = 255
        self.assertEqual(pm.evaluation_mask(Image.fromarray(square)).shape, (224, 224))


def mask_with(box, shape=(480, 600)):
    m = np.zeros(shape, np.uint8)
    y0, y1, x0, x1 = box
    m[y0:y1, x0:x1] = 1
    return m


class CropCheckTests(unittest.TestCase):
    """Original 600 x 480 -> 320 x 256 -> crop x 48..272, y 16..240, i.e. x 90..510, y 30..450 originally."""

    @classmethod
    def setUpClass(cls):
        cls.inside = mask_with((200, 260, 250, 330))
        cls.cropped_out = mask_with((200, 260, 0, 40))                  # left border: lost by the crop
        cls.resize_lost = None
        for x in range(200, 216):                                        # a pixel that nearest downsampling skips
            m = mask_with((241, 242, x, x + 1))
            if not pm.pilot_mask_pipeline(m)[0].any():
                cls.resize_lost = m
                break

    def test_classification_of_each_mask(self):
        self.assertIsNotNone(self.resize_lost, "no skipped pixel found")
        result = pm.crop_check([("in", self.inside), ("crop", self.cropped_out), ("resize", self.resize_lost),
                                ("empty", np.zeros((480, 600), np.uint8))])
        by_id = {r["image_id"]: r for r in result["rows"]}
        self.assertTrue(by_id["crop"]["emptied_by_crop"] and not by_id["crop"]["emptied_by_resize"])
        self.assertTrue(by_id["resize"]["emptied_by_resize"] and not by_id["resize"]["emptied_by_crop"])
        self.assertEqual(by_id["in"]["area_kept_fraction"], 1.0)
        self.assertEqual((result["originally_defective_images"], result["raw_masks_empty"],
                          result["masks_emptied_by_resize"], result["masks_nonempty_before_crop"],
                          result["masks_emptied_by_crop"]), (4, 1, 1, 2, 1))

    def test_v1_formula_and_strict_five_percent_threshold(self):
        def run(n_in, n_crop, n_resize=0):
            entries = [(f"i{i}", self.inside) for i in range(n_in)]
            entries += [(f"c{i}", self.cropped_out) for i in range(n_crop)]
            entries += [(f"r{i}", self.resize_lost) for i in range(n_resize)]
            return pm.crop_check(entries)

        exactly_five = run(95, 5)
        self.assertEqual(exactly_five["crop_loss_percent"], 5.0)
        self.assertEqual(exactly_five["status"], "PASS")                  # not strictly more than 5 %
        self.assertEqual(run(94, 6)["status"], "STOP")
        # V1: the denominator is the masks nonempty before the crop; resize losses are not in the numerator
        r = run(90, 5, n_resize=5)
        self.assertEqual(r["masks_nonempty_before_crop"], 95)
        self.assertAlmostEqual(r["crop_loss_percent"], 100 * 5 / 95)
        self.assertAlmostEqual(r["crop_loss_percent_of_all_defective"], 5.0)
        self.assertEqual(r["status"], "STOP")
        self.assertEqual(r["masks_emptied_by_resize"], 5)

    def test_undefined_denominator_stops(self):
        result = pm.crop_check([("r", self.resize_lost)])
        self.assertIsNone(result["crop_loss_percent"])
        self.assertEqual(result["status"], "STOP")


if __name__ == "__main__":
    unittest.main()
