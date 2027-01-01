"""Baselines T1-T4, B3-tol, the exploratory B2m and the P3/P4/P8 study design, on synthetic data only.

These tests check mechanics, leakage guards and the allocation rules. They are not evidence that any
baseline is better or worse than another under real or synthetic lighting.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from experiments import next_study
from lightshift import conformal, shifts
from lightshift.methods import alignment as b2
from lightshift.methods import baselines as bl
from lightshift.methods import invariant_bank as b1
from lightshift.methods import pipeline as pl
from lightshift.methods import toy
from lightshift.splits import LeakageError
from lightshift.study import design, runner, schemas, tables

PARAMS = {"t1_budget": "vanilla", "t2_mode": "append", "mixed_weight": 0.5}


def _images(items):
    return [im for _, im, _ in items], [i for i, _, _ in items]


class SpecTests(unittest.TestCase):
    def test_names_and_lookup(self):
        names = [s.name for s in pl.BASELINES]
        self.assertEqual(names, ["T1", "T1+B3", "T2", "T2+B3", "T3gw", "T3gw+B3", "T3hm", "T3hm+B3",
                                 "T4", "B2a+T4", "B3tol", "B2a+B3tol"])
        self.assertEqual([s.name for s in pl.EXPLORATORY], ["B2m", "B2m+B3"])
        for spec in (*pl.BASELINES, *pl.EXPLORATORY):
            self.assertEqual(pl.method_by_name(spec.name), spec)

    def test_invalid_specs_are_refused(self):
        for kw in ({"correction": "t9"}, {"correction": "t1", "b1": True}, {"correction": "t2", "b2": "b2a"},
                   {"correction": "t3gw", "b4": True}, {"threshold_rule": "mean3std"},
                   {"threshold_rule": "tolerance"}, {"b3": True, "threshold_rule": "oracle"}, {"b2": "b2x"}):
            with self.assertRaises(ValueError, msg=kw):
                pl.MethodSpec(**kw)

    def test_frozen_ablation_and_api_variants_are_unchanged(self):
        self.assertEqual(b2.VARIANTS, ("none", "b2a", "b2b", "b2c"))
        self.assertNotIn("b2m", b2.VARIANTS)
        self.assertEqual(len(pl.ablation_grid()), 16)
        self.assertFalse(any(s.correction != "none" or s.b2 == "b2m" for s in pl.ablation_grid(include_b4=True)))

    def test_correction_group_flags(self):
        self.assertTrue(pl.MethodSpec(correction="t1").needs_target_correction)
        self.assertTrue(pl.MethodSpec(correction="t2", b3=True).needs_target_correction)
        self.assertTrue(pl.MethodSpec(b2="b2m").needs_target_correction)
        self.assertFalse(pl.MethodSpec(correction="t3hm", b3=True).needs_target_correction)
        self.assertFalse(pl.MethodSpec(b3=True, threshold_rule="mean3std").needs_target_correction)


class MixedAlignmentTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.src = [rng.normal(1.0, 2.0, (50, 6)).astype(np.float32) for _ in range(3)]
        self.tgt = [rng.normal(-0.5, 0.7, (50, 6)).astype(np.float32) for _ in range(2)]
        self.stats = b2.estimate_statistics(self.src, ["s0", "s1", "s2"])
        self.x = rng.normal(0, 1, (20, 6)).astype(np.float32)

    def test_weight_is_required_and_bounded(self):
        for w in (None, 0, -0.1, 1.5):
            with self.assertRaises(ValueError, msg=w):
                b2.make_alignment("b2m", mixed_weight=w)

    def test_weight_one_is_b2a(self):
        m = b2.make_alignment("b2m", mixed_weight=1.0).fit(self.stats, self.tgt, ["t0", "t1"])
        a = b2.make_alignment("b2a").fit(self.stats, self.tgt, ["t0", "t1"])
        np.testing.assert_allclose(m.transform(self.x), a.transform(self.x), rtol=1e-5, atol=1e-5)

    def test_pooled_moments(self):
        w = 0.3
        m = b2.make_alignment("b2m", mixed_weight=w).fit(self.stats, self.tgt, ["t0", "t1"])
        s, t = self.stats, m.target
        mean = w * t.mean + (1 - w) * s.mean
        std = np.sqrt(w * t.std**2 + (1 - w) * s.std**2 + w * (1 - w) * (t.mean - s.mean) ** 2)
        np.testing.assert_allclose(m.transform(self.x), (self.x - mean) * s.std / std + s.mean, rtol=1e-4, atol=1e-4)
        self.assertEqual(m.record()["params"]["mixed_weight"], w)


class ImageCorrectionTests(unittest.TestCase):
    def test_grey_world_equalises_channel_means(self):
        rng = np.random.default_rng(1)
        x = np.clip(rng.normal(120, 20, (32, 32, 3)) * np.array([1.2, 1.0, 0.7]), 0, 255).astype(np.uint8)
        out = np.asarray(bl.grey_world(Image.fromarray(x)), dtype=float).reshape(-1, 3).mean(0)
        self.assertLess(out.max() - out.min(), 1.0)
        grey = Image.fromarray(np.full((8, 8, 3), 77, np.uint8))
        np.testing.assert_array_equal(np.asarray(bl.grey_world(grey)), np.asarray(grey))

    def test_histogram_matching(self):
        source = [im for _, im, _ in toy.synthetic_set(6, seed=3, prefix="s")]
        matcher = bl.HistogramMatcher()
        with self.assertRaises(RuntimeError):
            matcher(source[0])
        with self.assertRaises(ValueError):
            bl.HistogramMatcher().fit([])
        matcher.fit(source)
        ref = np.mean([np.asarray(im.convert("RGB"), dtype=float).mean() for im in source])
        dark = shifts.apply_shift(source[0], "brightness", 3)
        before = abs(np.asarray(dark.convert("RGB"), dtype=float).mean() - ref)
        after = abs(np.asarray(matcher(dark), dtype=float).mean() - ref)
        self.assertLess(after, before)
        self.assertLess(after, 5.0)

    def test_corrected_backbone_corrects_every_image(self):
        seen = []
        backbone = bl.CorrectedBackbone(lambda im: seen.append(im) or im, lambda im: "corrected", "T3x")
        self.assertEqual(backbone("raw"), "corrected")
        self.assertEqual(seen, ["corrected"])
        self.assertIn("T3x", backbone.version)
        with self.assertRaises(ValueError):
            bl.image_correction("t3zz", [])


class TargetBankTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        self.target = [rng.normal(0, 1, (64, 4)).astype(np.float32) for _ in range(3)]    # 192 patches
        self.source_pool = rng.normal(3, 1, (400, 4)).astype(np.float32)
        self.source_bank = self.source_pool[:40]

    def test_t1_budgets(self):
        pool = np.concatenate(self.target)
        bank = bl.t1_bank(self.target, rule="vanilla", vanilla_rows=40, percentage=0.1, seed=0)
        self.assertEqual(len(bank), 40)
        self.assertTrue(all((pool == row).all(1).any() for row in bank))   # target patches only
        capped = bl.t1_bank(self.target, rule="vanilla", vanilla_rows=10_000, percentage=0.1, seed=0)
        self.assertEqual(len(capped), len(pool) - 1)
        pct = bl.t1_bank(self.target, rule="percentage", vanilla_rows=40, percentage=0.1, seed=0)
        self.assertEqual(len(pct), b1.vanilla_budget(len(pool), 0.1))
        for rule in (None, "equal"):
            with self.assertRaises(ValueError):
                bl.t1_bank(self.target, rule=rule, vanilla_rows=40, percentage=0.1, seed=0)

    def test_t2_modes(self):
        n_target = sum(len(t) for t in self.target)
        app = bl.t2_bank(self.source_bank, None, self.target, mode="append", percentage=0.1, seed=0)
        self.assertEqual(len(app), 40 + b1.vanilla_budget(n_target, 0.1))
        np.testing.assert_array_equal(app[:40], self.source_bank)
        eq = bl.t2_bank(self.source_bank, self.source_pool, self.target, mode="vanilla", percentage=0.1, seed=0)
        self.assertEqual(len(eq), 40)
        with self.assertRaises(ValueError):
            bl.t2_bank(self.source_bank, None, self.target, mode=None, percentage=0.1, seed=0)


class T4Tests(unittest.TestCase):
    def test_mean_plus_three_sample_std(self):
        scores = [1.0, 2.0, 4.0, 7.0]
        t = bl.t4_threshold(scores, ["a", "b", "c", "d"])
        self.assertAlmostEqual(t.threshold, np.mean(scores) + 3 * np.std(scores, ddof=1))
        self.assertEqual(t.guarantee, "none")
        self.assertEqual(t.record()["image_ids"], ["a", "b", "c", "d"])
        with self.assertRaises(ValueError):
            bl.t4_threshold([1.0], ["a"])
        with self.assertRaises(ValueError):
            bl.t4_threshold([1.0, 2.0], ["a"])


class DetectorBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backbone = toy.ToyBackbone()
        cls.source = toy.synthetic_set(12, seed=10, prefix="src")
        cls.source_cal = toy.synthetic_set(10, seed=11, prefix="scal")
        target = toy.synthetic_set(50, seed=12, prefix="tgt")
        cls.target = [(i, shifts.apply_shift(im, "brightness", 2), m) for i, im, m in target]

    def detector(self, spec, **kw):
        kw = {**pl_kwargs(spec), **kw}
        d = pl.Detector(self.backbone, spec, alpha=0.10, percentage=0.1, seed=0, shrinkage=0.1, **kw)
        return d.fit_source(*_images(self.source), source_calibration=[(i, im) for i, im, _ in self.source_cal])

    def test_every_baseline_and_exploratory_method_runs(self):
        correction, calibration, test = self.target[:10], self.target[10:40], self.target[40:]
        for spec in (*pl.BASELINES, *pl.EXPLORATORY):
            d = self.detector(spec)
            if d.needs_correction_images:
                d.adapt(*_images(correction))
            if spec.b3:
                d.calibrate(*_images(calibration))
            scores, _ = d.score([im for _, im, _ in test])
            self.assertTrue(np.isfinite(scores).all(), spec.name)
            self.assertTrue(np.isfinite(d.threshold), spec.name)
            rec = d.record()
            self.assertEqual((rec["method"], rec["correction"], rec["threshold_rule"]),
                             (spec.name, spec.correction, spec.threshold_rule))

    def test_t1_t2_need_an_explicit_parameter(self):
        with self.assertRaises(ValueError):
            pl.Detector(self.backbone, pl.MethodSpec(correction="t1"), alpha=0.1, percentage=0.1, seed=0)
        with self.assertRaises(ValueError):
            pl.Detector(self.backbone, pl.MethodSpec(correction="t2"), alpha=0.1, percentage=0.1, seed=0)
        with self.assertRaises(ValueError):
            pl.Detector(self.backbone, pl.MethodSpec(b2="b2m"), alpha=0.1, percentage=0.1, seed=0)

    def test_target_bank_rescoring_of_the_source_threshold(self):
        vanilla = self.detector(pl.MethodSpec())
        for spec in (pl.MethodSpec(correction="t1"), pl.MethodSpec(correction="t2")):
            d = self.detector(spec).adapt(*_images(self.target[:10]))
            expected = conformal.conformal_threshold(
                [d._score_features(d._source_features(im))[0] for _, im, _ in self.source_cal], 0.10)
            self.assertAlmostEqual(d.threshold, expected, places=6)
            self.assertEqual(d.correction_record.n_target_images, 10)
            self.assertEqual(d.correction_record.vanilla_rows, len(vanilla.bank))
        t2 = self.detector(pl.MethodSpec(correction="t2")).adapt(*_images(self.target[:10]))
        self.assertGreater(len(t2.bank), len(vanilla.bank))      # "append": the bank grows, recorded
        self.assertLessEqual(t2.threshold, vanilla.threshold + 1e-9)   # more rows: distances only shrink
        t1 = self.detector(pl.MethodSpec(correction="t1")).adapt(*_images(self.target[:10]))
        self.assertEqual(len(t1.bank), len(vanilla.bank))

    def test_leakage_and_order_guards(self):
        t2 = self.detector(pl.MethodSpec(correction="t2", b3=True))
        with self.assertRaises(LeakageError):                    # a bank image reused as correction
            t2.adapt(*_images(self.source[:3]))
        with self.assertRaises(RuntimeError):                    # threshold before the bank
            t2.calibrate(*_images(self.target[10:20]))
        with self.assertRaises(ValueError):
            self.detector(pl.MethodSpec(correction="t1")).adapt([], [])
        t4 = self.detector(pl.MethodSpec(b2="b2a", b3=True, threshold_rule="mean3std"))
        t4.adapt(*_images(self.target[:10]))
        with self.assertRaises(LeakageError):                    # correction image reused for T4
            t4.calibrate(*_images(self.target[5:15]))
        t3 = self.detector(pl.MethodSpec(correction="t3hm", b3=True))
        with self.assertRaises(ValueError):                      # T3 has no correction group
            t3.adapt(*_images(self.target[:2]))

    def test_tolerance_threshold_needs_29_images(self):
        self.assertEqual(conformal.min_tolerance_size(0.10, 0.05), 29)
        spec = pl.MethodSpec(b3=True, threshold_rule="tolerance")
        with self.assertRaises(conformal.InsufficientCalibrationError):
            self.detector(spec).calibrate(*_images(self.target[:20]))
        d = self.detector(spec)
        cal = d.calibrate(*_images(self.target[:30]))
        self.assertEqual(d.threshold, cal.tolerance_threshold)
        self.assertGreaterEqual(cal.tolerance_threshold, cal.threshold)

    def test_t3_applies_to_the_bank_and_the_test_images(self):
        d = self.detector(pl.MethodSpec(correction="t3gw"))
        self.assertIsInstance(d.backbone, bl.CorrectedBackbone)
        _, im, _ = self.target[0]
        np.testing.assert_allclose(d.backbone(im)[0], self.backbone(bl.grey_world(im))[0])


def pl_kwargs(spec):
    return runner.method_kwargs(spec, PARAMS)


class DesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = design.load_study()

    def test_allocation_rule(self):
        A = design.allocation
        self.assertEqual(A(pl.MethodSpec(b2="b2a", b3=True), 10, 20), (10, 20))
        self.assertEqual(A(pl.MethodSpec(b3=True), 10, 20), (0, 30))
        self.assertEqual(A(pl.MethodSpec(b2="b2b", b3=True), 10, 20), (0, 30))
        self.assertEqual(A(pl.MethodSpec(correction="t1"), 10, 20), (30, 0))
        self.assertEqual(A(pl.MethodSpec(correction="t3hm"), 10, 20), (0, 0))
        self.assertEqual(A(pl.MethodSpec(), 10, 20), (0, 0))

    def test_every_method_gets_the_same_budget(self):          # P3: the same n for every method
        q = self.study["qr3"]
        n = q["n_correction"] + q["n_calibration"]
        for c in design.qr3_cells(self.study):
            spec = pl.method_by_name(c.method)
            self.assertEqual((c.n_correction, c.n_calibration), design.allocation(spec, q["n_correction"],
                                                                                    q["n_calibration"]))
            if spec.needs_target_correction or spec.b3:
                self.assertEqual(c.n_correction + c.n_calibration, n, c.method)

    def test_baseline_cells(self):
        cells = design.baseline_cells(self.study)
        by = {}
        for c in cells:
            by.setdefault(c.method, set()).add((c.n_correction, c.n_calibration, c.status))
        self.assertEqual(len(by), len(design.BASELINE_COMPARISON))
        self.assertEqual(by["B3tol"], {(0, 30, design.RUN)})
        self.assertEqual({s for _, _, s in by["B2a+B3tol"]}, {design.NOT_RUN})
        self.assertEqual(by["T2+B3"], {(10, 20, design.RUN)})
        self.assertEqual(by["T1"], {(30, 0, design.RUN)})
        self.assertTrue(all("P19" in c.reason for c in cells if c.status == design.NOT_RUN))

    def test_allocation_cells_follow_the_protocol_grid(self):
        r = self.study["resolved"]
        cells = design.allocation_cells(self.study)
        conds = len({(c.family, c.level) for c in cells})
        expected = sum(2 + 2 * sum(1 for k in r["n_calibration_grid"][n] if n - k > 0) for n in r["budgets"])
        self.assertEqual(len(cells), expected * conds)
        self.assertEqual(r["budgets"], [10, 20, 30, 50])
        self.assertTrue(all(c.n_correction + c.n_calibration in r["budgets"] for c in cells))
        self.assertTrue(all(c.n_calibration >= 9 for c in cells))

    def test_parameters_cannot_be_marked_frozen_in_the_draft(self):
        bad = {**self.study, "baselines": {**self.study["baselines"], "parameters_status": "frozen"}}
        with self.assertRaises(ValueError):
            design.check_study(bad)


class P8SelectionTests(unittest.TestCase):
    def rec(self, method, n_corr, n_cal, fpr, recall):
        return {"qr": "p3", "status": "RUN", "method": method, "n_correction": n_corr, "n_calibration": n_cal,
                "metrics": {"fpr": fpr, "recall": recall}}

    def test_rule(self):
        recs = [self.rec("B3", 0, 20, 0.08, 0.50),
                self.rec("B2a+B3", 11, 9, 0.15, 0.99),     # rejected: FPR > alpha + margin
                self.rec("B2a+B3", 10, 10, 0.11, 0.80),
                self.rec("B2a+B3", 5, 15, 0.12, 0.80),     # tie on recall: larger n_cal wins
                self.rec("B2c+B3", 5, 15, 0.09, 0.70)]
        out = tables.p8_selection(recs, 0.10, 0.02)
        b = out["budgets"]["20"]
        self.assertEqual((b["dry_run_choice"]["method"], b["dry_run_choice"]["n_calibration"]), ("B2a+B3", 15))
        self.assertEqual(b["control_b3_only"]["method"], "B3")
        self.assertIn("never written to configs/visa_selection.json", out["note"])
        self.assertTrue(tables.p8_selection([self.rec("B2a+B3", 11, 9, 0.5, 1.0)], 0.1, 0.02)
                        ["budgets"]["20"]["no_accepted_allocation"])


class RunnerAndCliTests(unittest.TestCase):
    def test_baseline_cells_end_to_end(self):
        study = design.load_study()
        cells = [c for c in design.baseline_cells(study) if (c.family, c.level) == ("gamma", 2)]
        records = runner.run_cells(cells, seeds=[0], draws=1, alpha=0.10, method_params=PARAMS)
        self.assertEqual(len(records), len(cells))
        for r in records:
            schemas.validate(r)
        status = {r["method"]: r["status"] for r in records}
        self.assertEqual(status["B2a+B3tol"], "NOT RUN")
        self.assertTrue(all(s == "RUN" for m, s in status.items() if m != "B2a+B3tol"))

    def test_runner_refuses_missing_parameters(self):
        study = design.load_study()
        cells = [c for c in design.baseline_cells(study) if c.method == "T1"][:1]
        with self.assertRaises(ValueError):
            runner.run_cells(cells, seeds=[0], draws=1, alpha=0.10)

    def test_cli_p3_writes_the_dry_run_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(next_study.main(["--qr", "p3", "--families", "gamma", "--draws", "1", "--seeds", "0",
                                              "--out", tmp, "--tracker", "none"]), 0)
            sel = (Path(tmp) / "p8_selection_dry_run.json").read_text(encoding="utf-8")
            self.assertIn("DRY RUN", sel)
            self.assertFalse((Path(tmp) / "visa_selection.json").exists())


if __name__ == "__main__":
    unittest.main()
