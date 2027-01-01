"""AP, F1 and AU-PRO (protocol P10): independent references, unusual datasets, no label leak, study records."""
import contextlib
import copy
import inspect
import io
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from experiments import next_study
from lightshift import metrics, secondary_metrics as sm
from lightshift.methods import pipeline as pl
from lightshift.methods import toy
from lightshift.splits import LeakageError
from lightshift.study import design, runner, schemas, tables

LIMITS = (0.30, 0.05)


# ------------------------------------------------------------------ references, written from the definitions
def reference_ap(labels, scores) -> Fraction:
    """Sum over distinct thresholds t, from high to low, of (R(t) - R(previous)) x P(t), decision score >= t."""
    total, previous, positives = Fraction(0), Fraction(0), sum(labels)
    for t in sorted(set(scores), reverse=True):
        called = [y for y, s in zip(labels, scores) if s >= t]
        recall = Fraction(sum(called), positives)
        total += (recall - previous) * Fraction(sum(called), len(called))
        previous = recall
    return total


def reference_f1(labels, scores, threshold) -> Fraction:
    """Harmonic mean of precision and recall, 0 when no defect is found."""
    called = [y for y, s in zip(labels, scores) if s > threshold]
    if not sum(called):
        return Fraction(0)
    precision, recall = Fraction(sum(called), len(called)), Fraction(sum(called), sum(labels))
    return 2 / (1 / precision + 1 / recall)


def regions(mask):
    """8-connected components by flood fill (no scipy)."""
    todo, out = {tuple(p) for p in np.argwhere(mask)}, []
    while todo:
        stack, region = [todo.pop()], []
        while stack:
            r, c = stack.pop()
            region.append((r, c))
            for q in [(r + a, c + b) for a in (-1, 0, 1) for b in (-1, 0, 1)]:
                if q in todo:
                    todo.remove(q)
                    stack.append(q)
        out.append(region)
    return out


def reference_au_pro(masks, maps, limit: Fraction) -> Fraction:
    """Exact: mean overlap over regions against the FPR, for every threshold; trapezoids cut at the limit."""
    found = [(k, r) for k, m in enumerate(masks) for r in regions(m)]
    normal = [a[p] for m, a in zip(masks, maps) for p in zip(*np.nonzero(~np.asarray(m, bool)))]
    points = [(Fraction(0), Fraction(0))]
    for t in sorted({v for a in maps for v in a.ravel().tolist()}, reverse=True):
        fpr = Fraction(sum(v >= t for v in normal), len(normal))
        pro = sum(Fraction(sum(maps[k][p] >= t for p in r), len(r)) for k, r in found) / len(found)
        points.append((fpr, pro))
    area = Fraction(0)
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 >= limit:
            break
        if x1 > limit:
            x1, y1 = limit, y0 + (y1 - y0) * (limit - x0) / (x1 - x0)
        area += (x1 - x0) * (y0 + y1) / 2
    return area / limit


def sklearn_au_pro(masks, maps, limit: float) -> float:
    """scikit-learn's partial AUC with a weight 1/|region| per defect pixel, its McClish scaling undone."""
    weights = [np.ones(np.shape(m)) for m in masks]
    for w, m in zip(weights, masks):
        for region in regions(m):
            for p in region:
                w[p] = 1 / len(region)
    flat = [np.concatenate([np.ravel(a) for a in x]) for x in (masks, maps, weights)]
    scaled = roc_auc_score(flat[0].astype(int), flat[1], sample_weight=flat[2], max_fpr=limit)
    low, high = limit**2 / 2, limit
    return ((2 * scaled - 1) * (high - low) + low) / limit


def threshold(value=0.5, ids=("cal-0", "cal-1"), rule="source-conformal"):
    return sm.FittedThreshold(value, rule, tuple(ids))


def ids(n):
    return [f"test-{i}" for i in range(n)]


def images(rng, n_normal, n_defect, size=7, levels=6):
    """Random masks (none for a normal image) and tied integer anomaly maps, higher inside defects."""
    masks = [np.zeros((size, size), bool) for _ in range(n_normal)]
    for _ in range(n_defect):
        m = rng.random((size, size)) < 0.15
        m[rng.integers(size), rng.integers(size)] = True
        masks.append(m)
    return masks, [(rng.integers(0, levels, m.shape) + 2 * m).astype(float) for m in masks]


# (normal images, defective images)
DATASETS = {"normal-only": (12, 0), "defect-only": (0, 12), "rare defects": (57, 3), "rare normals": (3, 57),
            "mixed": (20, 20), "one of each": (1, 1)}


class ReferenceTests(unittest.TestCase):
    """Exact fractions and scikit-learn, on every mixture that has both classes, with many ties."""

    def test_ap_and_f1(self):
        rng = np.random.default_rng(0)
        for name, (n0, n1) in DATASETS.items():
            if not n0 or not n1:
                continue
            for _ in range(20):
                y = rng.permutation(np.r_[np.zeros(n0, int), np.ones(n1, int)])
                s = (rng.integers(0, 8, len(y)) + 2 * y).astype(float)
                with self.subTest(dataset=name):
                    ap = sm.average_precision(y, s)
                    self.assertAlmostEqual(ap["value"], float(reference_ap(y.tolist(), s.tolist())), places=12)
                    self.assertAlmostEqual(ap["value"], average_precision_score(y, s), places=12)
                    self.assertEqual((ap["defect_rate"], ap["reason"]), (n1 / (n0 + n1), ""))
                    for t in (-1.0, 3.0, 4.5, 100.0):
                        got = sm.f1(y, s, threshold(t), ids(len(y)))["value"]
                        self.assertAlmostEqual(got, float(reference_f1(y.tolist(), s.tolist(), t)), places=12)
                        self.assertAlmostEqual(got, f1_score(y, s > t, zero_division=0), places=12)

    def test_au_pro(self):
        rng = np.random.default_rng(1)
        for name, (n0, n1) in {"defect-only": (0, 3), "rare defects": (8, 1), "mixed": (3, 3), "one of each": (1, 1)}.items():
            for _ in range(8):
                masks, maps = images(rng, n0, n1)
                for limit in LIMITS:
                    with self.subTest(dataset=name, limit=limit):
                        got = sm.au_pro(masks, maps, limit)["value"]
                        self.assertAlmostEqual(got, float(reference_au_pro(masks, maps, Fraction(str(limit)))), places=12)
                        self.assertAlmostEqual(got, sklearn_au_pro(masks, maps, limit), places=10)

    def test_hand_computed_values(self):
        self.assertAlmostEqual(sm.average_precision([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])["value"], 0.5 + 0.5 * 2 / 3)
        # TP 1, FP 1, FN 1 at 0.37
        self.assertEqual(sm.f1([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], threshold(0.37), ids(4))["value"], 0.5)
        # 1 x 11 image, one defect pixel found after 1 of 10 normal pixels: PRO is 0 up to FPR 0.1, then 1.
        mask, heat = np.zeros((1, 11), bool), np.arange(11, 0, -1.0)[None]
        mask[0, 1] = True
        self.assertAlmostEqual(sm.au_pro([mask], [heat], 0.30)["value"], 2 / 3)
        self.assertEqual(sm.au_pro([mask], [heat], 0.05)["value"], 0.0)


class PrevalenceTests(unittest.TestCase):
    def test_ap_follows_the_defect_rate_and_auroc_does_not(self):
        """Gaussian detector of AUROC 0.92 against AP computed from the normal law (docs/chunk05.md: 0.97 and 0.54)."""
        shift = np.sqrt(2) * norm.ppf(0.92)
        t = np.linspace(-8, 11, 40_001)[::-1]
        tpr, fpr = norm.sf(t - shift), norm.sf(t)
        rng = np.random.default_rng(0)
        for rate, documented in ((0.73, 0.97), (0.05, 0.54)):
            analytic = np.trapezoid(rate * tpr / (rate * tpr + (1 - rate) * fpr), tpr)
            y = np.arange(200_000) < rate * 200_000
            s = rng.standard_normal(len(y)) + shift * y
            got = sm.average_precision(y, s)
            self.assertAlmostEqual(got["value"], analytic, delta=0.01)
            self.assertAlmostEqual(analytic, documented, delta=0.01)
            self.assertAlmostEqual(got["defect_rate"], rate, places=6)
            self.assertAlmostEqual(metrics.auroc(y, s), 0.92, delta=0.005)

    def test_an_uninformative_detector_gets_the_defect_rate(self):
        for n0, n1 in ((95, 5), (27, 73)):
            got = sm.average_precision([0] * n0 + [1] * n1, np.zeros(n0 + n1))
            self.assertAlmostEqual(got["value"], got["defect_rate"])
            self.assertAlmostEqual(got["defect_rate"], n1 / 100)

    def test_the_positive_class_is_the_defect(self):
        y, s = np.array([0] * 9 + [1]), np.arange(10.0)
        self.assertEqual(sm.average_precision(y, s)["value"], 1.0)           # the defect has the highest score
        self.assertAlmostEqual(sm.average_precision(y, -s)["value"], 0.1)    # and now the lowest
        self.assertAlmostEqual(sm.average_precision(1 - y, s)["defect_rate"], 0.9)


class AuProLimitTests(unittest.TestCase):
    def test_pixels_beyond_the_limit_do_not_count(self):
        rng = np.random.default_rng(2)
        masks, _ = images(rng, 2, 3, size=12)
        maps = [rng.permutation(144).reshape(12, 12).astype(float) + 150 * (rng.random((12, 12)) < 0.3) * m for m in masks]
        normal = np.sort(np.concatenate([a[~m] for m, a in zip(masks, maps)]))[::-1]
        for limit in LIMITS:
            # Every pixel under the first threshold whose FPR exceeds the limit may change without any effect.
            cut = next(t for t in np.unique(normal)[::-1] if (normal >= t).mean() > limit)
            changed = [np.where(a < cut, -rng.random(a.shape), a) for a in maps]
            self.assertTrue(any((a != b).any() for a, b in zip(maps, changed)))
            self.assertEqual(sm.au_pro(masks, maps, limit), sm.au_pro(masks, changed, limit))
            self.assertNotEqual(metrics.au_pro(masks, maps, 1.0), metrics.au_pro(masks, changed, 1.0))

    def test_normalised_by_the_limit(self):
        mask = np.zeros((20, 20), bool)
        mask[3:6, 3:6] = True
        for limit in LIMITS:
            self.assertAlmostEqual(sm.au_pro([mask], [mask.astype(float)], limit)["value"], 1.0)
            self.assertAlmostEqual(sm.au_pro([mask], [1.0 - mask], limit)["value"], 0.0)
            self.assertAlmostEqual(sm.au_pro([mask], [np.zeros((20, 20))], limit)["value"], limit / 2)   # one tie

    def test_small_and_large_regions_weigh_the_same(self):
        mask = np.zeros((20, 20), bool)
        mask[0, 0] = mask[10:18, 10:18] = True
        for found in (np.s_[0, 0], np.s_[10:18, 10:18]):
            heat = np.zeros((20, 20))
            heat[found] = 1.0
            expected = float(reference_au_pro([mask], [heat], Fraction(3, 10)))
            self.assertAlmostEqual(sm.au_pro([mask], [heat], 0.30)["value"], expected)
            self.assertAlmostEqual(expected, 0.5 + 0.5 * 0.15)

    def test_normal_images_count_in_the_fpr(self):
        mask, heat = np.zeros((10, 10), bool), np.zeros((10, 10))
        mask[0, 0], heat[0, 0], heat[5, :5] = True, 1.0, 2.0
        alone = sm.au_pro([mask], [heat], 0.05)["value"]
        with_normal = sm.au_pro([mask, np.zeros((10, 10), bool)], [heat, np.zeros((10, 10))], 0.05)["value"]
        self.assertEqual(alone, 0.0)                                  # 5 false pixels of 99: over the limit
        self.assertAlmostEqual(with_normal, 1 - (5 / 199) / 0.05, places=2)

    def test_each_name_carries_its_own_limit(self):
        """One defect pixel found at FPR 0.1: nothing under 0.05, two thirds under 0.30."""
        mask, heat = np.zeros((1, 11), bool), np.arange(11, 0, -1.0)[None]
        mask[0, 1] = True
        values, _ = sm.report([1], [11.0], threshold(), ids(1), [mask], [heat])
        self.assertAlmostEqual(values["au_pro_030"], 2 / 3)
        self.assertEqual(values["au_pro_005"], 0.0)

    def test_only_the_two_protocol_limits(self):
        masks, maps = images(np.random.default_rng(0), 1, 1)
        for bad in (0.1, 0.0, 1.0, 30, None):
            with self.subTest(limit=bad), self.assertRaises(ValueError):
                sm.au_pro(masks, maps, bad)


class UndefinedTests(unittest.TestCase):
    def test_every_dataset(self):
        """Which metrics exist for which mixture; a reason exactly when a value is missing."""
        missing = {"normal-only": {"ap", "f1", "au_pro_030", "au_pro_005"}, "defect-only": {"ap"}}
        for name, (n0, n1) in DATASETS.items():
            rng = np.random.default_rng(3)
            masks, maps = images(rng, n0, n1)
            y = [0] * n0 + [1] * n1
            values, undefined = sm.report(y, [a.max() for a in maps], threshold(5.0), ids(len(y)), masks, maps)
            with self.subTest(dataset=name):
                self.assertEqual(set(values), set(sm.KEYS))
                self.assertEqual({k for k, v in values.items() if v is None}, missing.get(name, set()))
                self.assertEqual(set(undefined), missing.get(name, set()))
                self.assertTrue(all(undefined.values()))
                self.assertEqual(values["defect_rate"], n1 / (n0 + n1))
                self.assertTrue(all(0 <= v <= 1 for v in values.values() if v is not None))

    def test_reasons_name_the_missing_class(self):
        self.assertIn(sm.NO_DEFECT, sm.average_precision([0, 0], [1.0, 2.0])["reason"])
        self.assertIn(sm.NO_NORMAL, sm.average_precision([1, 1], [1.0, 2.0])["reason"])
        self.assertIn(sm.NO_DEFECT, sm.f1([0, 0], [1.0, 2.0], threshold(), ids(2))["reason"])
        full = np.ones((3, 3), bool)
        self.assertIn("no normal pixel", sm.au_pro([full], [np.zeros((3, 3))], 0.30)["reason"])
        self.assertIn("no defect pixel", sm.au_pro([~full], [np.zeros((3, 3))], 0.30)["reason"])

    def test_f1_without_any_normal_image_or_any_alarm(self):
        self.assertAlmostEqual(sm.f1([1, 1, 1], [1.0, 2.0, 3.0], threshold(1.5), ids(3))["value"], 0.8)   # recall 2/3
        self.assertEqual(sm.f1([0, 1], [1.0, 2.0], threshold(9.0), ids(2)), {"value": 0.0, "reason": ""})

    def test_pixel_reason_replaces_au_pro_only(self):
        values, undefined = sm.report([0, 1], [1.0, 2.0], threshold(1.5), ids(2), pixel_reason="pixels moved")
        self.assertEqual(undefined, {"au_pro_030": "pixels moved", "au_pro_005": "pixels moved"})
        self.assertEqual((values["ap"], values["f1"]), (1.0, 1.0))


class InvalidInputTests(unittest.TestCase):
    def test_image_inputs(self):
        for y, s in (([], []), ([0, 1], [1.0]), ([0, 2], [1.0, 2.0]), ([-1, 1], [1.0, 2.0]), ([0, float("nan")], [1.0, 2.0]),
                     (["good", "bad"], [1.0, 2.0]), ([0, 1], [1.0, float("nan")]), ([0, 1], [1.0, float("inf")]),
                     ([0, 1], ["a", "b"]), ([[0, 1]], [[1.0, 2.0]]), ([0, 1], [None, 1.0])):
            with self.subTest(y=y, s=s):
                with self.assertRaises(ValueError):
                    sm.average_precision(y, s)
                with self.assertRaises(ValueError):
                    sm.f1(y, s, threshold(), ids(len(y)))

    def test_pixel_inputs(self):
        m, a = np.eye(3, dtype=bool), np.zeros((3, 3))
        for masks, maps in (([], []), ([m], []), ([m], [np.zeros((2, 2))]), ([m * 255], [a]), ([m[0]], [a[0]]),
                            ([m], [np.full((3, 3), np.nan)]), ([m], [np.full((3, 3), np.inf)])):
            with self.assertRaises(ValueError):
                sm.au_pro(masks, maps, 0.30)
        with self.assertRaises(ValueError):                             # one mask for two images
            sm.report([0, 1], [0.0, 1.0], threshold(), ids(2), [m], [a])
        with self.assertRaises(ValueError):                             # neither masks nor a reason
            sm.report([0, 1], [0.0, 1.0], threshold(), ids(2))


class ThresholdOriginTests(unittest.TestCase):
    """F1 never uses test labels (or test images) to select its threshold."""

    def test_a_bare_number_is_refused(self):
        for bad in (0.5, None, "best"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                sm.f1([0, 1], [0.0, 1.0], bad, ids(2))

    def test_an_oracle_rule_or_missing_origin_is_refused(self):
        for kw in ({"rule": "oracle"}, {"rule": "max-f1"}, {"ids": ()}, {"value": float("inf")}, {"value": float("nan")},
                   {"value": True}, {"value": None}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                threshold(**kw)
        with self.assertRaises(ValueError):
            sm.FittedThreshold(0.5, "source-conformal", "cal-0")

    def test_a_threshold_calibrated_on_a_test_image_is_refused(self):
        with self.assertRaises(LeakageError):
            sm.f1([0, 1], [0.0, 1.0], threshold(ids=("cal-0", "test-1")), ids(2))
        for bad in (ids(1), ["test-0", "test-0"]):
            with self.assertRaises(ValueError):
                sm.f1([0, 1], [0.0, 1.0], threshold(), bad)

    def test_the_module_never_calls_the_oracle(self):
        self.assertNotIn("oracle_threshold(", inspect.getsource(sm) + inspect.getsource(runner))

    def test_the_f1_is_the_one_of_the_given_threshold_not_the_best(self):
        y, s = [0, 0, 1, 1], [0.0, 1.0, 2.0, 3.0]
        self.assertEqual(sm.f1(y, s, threshold(1.5), ids(4))["value"], 1.0)
        self.assertAlmostEqual(sm.f1(y, s, threshold(2.5), ids(4))["value"], 2 / 3)

    def test_study_thresholds_ignore_the_test_set(self):
        """Swapped labels, then another test set: same threshold. Swapped labels: same scores, another F1."""
        world = runner.make_world(0)
        swapped = runner.World(**{**world.__dict__, "test_normal": [(i, im, None) for i, im, _ in world.test_defect],
                                  "test_defect": [(i, im, np.eye(64, dtype=bool)) for i, im, _ in world.test_normal]})
        other = runner.World(**{**world.__dict__, "test_normal": runner.make_world(7).test_normal,
                                "test_defect": runner.make_world(7).test_defect})
        for name, n_corr, n_cal in (("vanilla", 0, 0), ("B2a+B3", 10, 20), ("B3tol", 0, 29), ("T4", 0, 20)):
            out = []
            for w in (world, swapped, other):
                spec = pl.method_by_name(name)
                det = runner._Cache().detector(w, spec, "gamma", 0.1, 0.1, 0.1)
                out.append(runner._evaluate(det, w, "gamma", 2, n_corr, n_cal, 0, secondary=True))
            with self.subTest(method=name):
                self.assertEqual(len({r["threshold"] for r in out}), 1)
                self.assertEqual(sorted(out[0]["raw_scores"]), sorted(out[1]["raw_scores"]))
                self.assertNotEqual(out[0]["secondary"][1]["ap"], out[1]["secondary"][1]["ap"])

    def test_each_method_names_its_rule_and_calibration_images(self):
        world = runner.make_world(0)
        expected = {"vanilla": "source-conformal", "B2a": "source-conformal", "B3": "target-conformal",
                    "B3tol": "target-tolerance", "T4": "target-mean3std"}
        for name, rule in expected.items():
            spec = pl.method_by_name(name)
            det = runner._Cache().detector(world, spec, "gamma", 0.1, 0.1, 0.1)
            if det.needs_correction_images:
                det.adapt([im for _, im, _ in world.pool[:5]], [i for i, _, _ in world.pool[:5]])
            if spec.b3:
                det.calibrate([im for _, im, _ in world.pool[5:35]], [i for i, _, _ in world.pool[5:35]])
            fitted = runner.fitted_threshold(det)
            group = world.pool[5:35] if spec.b3 else world.source_calibration
            self.assertEqual((fitted.rule, fitted.value), (rule, det.threshold), name)
            self.assertEqual(set(fitted.calibration_ids), {i for i, _, _ in group}, name)


class DetectorDatasetTests(unittest.TestCase):
    """The whole chain (toy images, bank, scores, maps) on each mixture."""

    @classmethod
    def setUpClass(cls):
        cls.world = runner.make_world(0)
        cls.detector = runner._Cache().detector(cls.world, pl.MethodSpec(), "reference", 0.1, 0.1, 0.1)

    def test_every_mixture(self):
        normal, defect = self.world.test_normal, self.world.test_defect
        for name, items in {"normal-only": normal, "defect-only": defect, "rare defects": normal + defect[:1],
                            "rare normals": normal[:1] + defect, "mixed": normal + defect}.items():
            scores, patches = self.detector.score([im for _, im, _ in items])
            fitted = runner.fitted_threshold(self.detector)
            values, undefined = runner.secondary_report(fitted, items, scores, patches, "reference")
            y = [int(m is not None) for _, _, m in items]
            with self.subTest(dataset=name):
                self.assertEqual(values["defect_rate"], sum(y) / len(y))
                if name == "normal-only":
                    self.assertEqual(set(undefined), {"ap", "f1", "au_pro_030", "au_pro_005"})
                    continue
                self.assertEqual(set(undefined), {"ap"} if name == "defect-only" else set())
                self.assertAlmostEqual(values["f1"], float(reference_f1(y, scores.tolist(), fitted.value)), places=12)
                if name != "defect-only":
                    self.assertAlmostEqual(values["ap"], float(reference_ap(y, scores.tolist())), places=12)
                masks = [np.zeros((64, 64), bool) if m is None else m for _, _, m in items]
                maps = runner.pc.segmentation_maps(np.stack(patches), 64, 4.0)
                for key, limit in (("au_pro_030", 0.30), ("au_pro_005", 0.05)):
                    self.assertAlmostEqual(values[key], sklearn_au_pro(masks, maps, limit), places=9)


class StudyRecordTests(unittest.TestCase):
    CELLS = [design.Cell("qr3", "vanilla", "gamma", 3, 0, 0), design.Cell("qr4-b3", "B3", "brightness", 2, 0, 20),
             design.Cell("qr4-b3", "B3", "brightness", 2, 0, 5, design.NOT_RUN, "too few"),
             design.Cell("qr6", "vanilla", "blur", 1, 0, 0), design.Cell("qr6", "vanilla", "perspective", 1, 0, 0),
             design.Cell("a1-layers", "vanilla", "gamma", 3, 0, 0, coreset_percentage=0.10, layers=("layer3",))]

    @classmethod
    def setUpClass(cls):
        cls.plain = runner.run_cells(cls.CELLS, seeds=[0], draws=2, alpha=0.10)
        with tempfile.TemporaryDirectory() as tmp:
            path = schemas.write_jsonl(Path(tmp) / "r.jsonl",
                                       runner.run_cells(cls.CELLS, seeds=[0], draws=2, alpha=0.10, secondary=True))
            cls.full = schemas.read_jsonl(path)

    def test_the_option_only_adds(self):
        """Without it the new keys are absent; with it every older field and metric keeps its value."""
        self.assertEqual(len(self.plain), len(self.full))
        for old, new in zip(self.plain, self.full):
            self.assertFalse(set(sm.KEYS) & set(old["metrics"]) or {"threshold_rule", "undefined_metrics"} & set(old))
            stripped = {k: v for k, v in new.items() if k not in ("threshold_rule", "undefined_metrics")}
            stripped["metrics"] = {k: v for k, v in new["metrics"].items() if k not in sm.KEYS}
            self.assertEqual(stripped, old)

    def test_recorded_values(self):
        for r in self.full:
            if r["status"] == "NOT RUN":
                self.assertEqual(r["metrics"], {})
                continue
            m = r["metrics"]
            self.assertEqual(m["defect_rate"], 0.5)                       # 20 normal, 20 defective
            self.assertEqual(r["threshold_rule"], "target-conformal" if r["method"] == "B3" else "source-conformal")
            tp, fp = 20 * m["recall"], 20 * m["fpr"]                      # F1 of the recorded operating point
            self.assertAlmostEqual(m["f1"], 2 * tp / (tp + fp + 20))
            moved = r["family"] == "perspective"
            self.assertEqual(set(r["undefined_metrics"]), {"au_pro_030", "au_pro_005"} if moved else set())
            self.assertEqual(m["au_pro_030"] is None, moved)

    def test_tables_show_what_is_undefined(self):
        rows = {r["family"]: r for r in tables.summarize(self.full) if r["qr"] == "qr6"}
        self.assertIsNone(rows["perspective"]["au_pro_030_mean"])
        self.assertIn("au_pro_030 (2 of 2)", rows["perspective"]["undefined_metrics"])
        self.assertIn("moves pixels", rows["perspective"]["undefined_metrics"])
        self.assertEqual(rows["blur"]["undefined_metrics"], "")
        self.assertIsNotNone(rows["blur"]["au_pro_005_mean"])
        plain = tables.summarize(self.plain)[0]
        self.assertFalse({"f1_threshold_rule", "undefined_metrics", "ap_mean"} & set(plain))

    def test_schema_refuses_inconsistent_records(self):
        good = next(r for r in self.full if r["family"] == "perspective")
        schemas.validate(copy.deepcopy(good))

        def bad(metrics=None, drop=(), **fields):
            out = {k: v for k, v in (copy.deepcopy(good) | fields).items() if k not in drop}
            out["metrics"] = {k: v for k, v in (out["metrics"] | (metrics or {})).items() if k not in drop}
            return out
        for rec in (bad(threshold_rule="oracle"), bad(drop=("threshold_rule",)), bad(drop=("undefined_metrics",)),
                    bad(drop=("f1",)), bad(undefined_metrics={}), bad(metrics={"ap": None}), bad(metrics={"ap": 1.2}),
                    bad(metrics={"f1": float("nan")}), bad(metrics={"au_pro_030": 0.5}),
                    bad(undefined_metrics={"au_pro_030": "", "au_pro_005": "x"}),
                    bad(drop=("threshold_rule", "undefined_metrics"))):
            with self.assertRaises(ValueError):
                schemas.validate(rec)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            args = ["--qr", "a1-layers", "--families", "shade", "--out", tmp, "--tracker", "none", "--secondary-metrics"]
            self.assertEqual(next_study.main(args), 0)
            records = schemas.read_jsonl(Path(tmp) / "records_a1-layers.jsonl")
            self.assertTrue(all(set(sm.KEYS) <= set(r["metrics"]) for r in records))
            text = (Path(tmp) / "summary_a1-layers.md").read_text(encoding="utf-8")
            self.assertIn("SYNTHETIC DATA", text.splitlines()[0])
            self.assertIn("source-conformal", text)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(next_study.main(["--dataset", "visa", "--secondary-metrics"]), 2)


if __name__ == "__main__":
    unittest.main()
