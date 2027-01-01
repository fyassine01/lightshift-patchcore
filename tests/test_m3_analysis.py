"""Milestone 3 pilot: QR1 / QR2 analysis (D3, D4, D8, D9, D15, R7). Synthetic arrays only."""
import json
import types
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr

from lightshift import metrics
from lightshift.pilot import analysis as an
from lightshift.pilot import au_pro as ap
from lightshift.pilot import transforms as pt

LAYERS = {"layer2": 6, "layer3": 8, "embedding": 5}


def synthetic_pixels(labels, conds, seeds, rng, size=32):
    """Masks and maps of every test image; AU-PRO exact values and per-image counts per (condition, seed)."""
    yy, xx = np.mgrid[0:size, 0:size]
    masks = []
    for y in labels:
        m = np.zeros((size, size), bool)
        if y:
            cy, cx, r = rng.integers(8, size - 8), rng.integers(8, size - 8), rng.integers(2, 6)
            m = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
        masks.append(m)
    k, s = len(conds), len(seeds)
    exact, cells, maps_out = np.full((k, s), np.nan), {}, {}
    for kk, (family, level) in enumerate(conds):
        for si in range(s):
            strength = 2.0 * (1 - 0.25 * level * rng.uniform(0.3, 1))
            maps = [gaussian_filter(rng.normal(size=(size, size)), 1.5) + strength * gaussian_filter(m * 1.0, 1)
                    for m in masks]
            maps_out[(kk, si)] = maps
            if family == "perspective":
                continue
            exact[kk, si] = metrics.au_pro(masks, maps, 0.30)
            cells[(kk, si)] = ap.image_counts(masks, maps, ap.threshold_grid(masks, maps))
    return masks, maps_out, exact, ap.stack_counts(cells, len(labels), conds, seeds)


def make_object(name="obj", seed=0, n_normal=12, n_anomalous=8, seeds=(0, 1), greyscale=False, au_pro=False,
                pool=10, union=16, ties=False, pixel=False):
    rng = np.random.default_rng(seed)
    conds = pt.conditions(greyscale=greyscale)
    n, k, s = n_normal + n_anomalous, len(conds), len(seeds)
    labels = np.r_[np.zeros(n_normal), np.ones(n_anomalous)].astype(int)
    severity = np.array([lvl for _, lvl in conds], float)
    scores = rng.normal(size=(n, k, s)) + 1.5 * labels[:, None, None] + 0.3 * severity[None, :, None]
    scores -= 0.4 * labels[:, None, None] * severity[None, :, None] * rng.uniform(0.2, 1, (1, k, 1))
    if ties:
        scores = np.round(scores * 2) / 2
    thresholds = np.quantile(scores[labels == 0, 0, :], 0.9, axis=0)
    mu_s = {l: rng.normal(size=(s, c)) for l, c in LAYERS.items()}
    sigma_s = {l: rng.uniform(0.5, 1.5, (s, c)) for l, c in LAYERS.items()}
    sigma_s["layer3"][:, :2] = 0.0                                       # dropped channels
    positions = {l: rng.integers(50, 800, union) for l in LAYERS}       # spatial positions per image
    pool_sums = {l: (rng.normal(size=(union, k, c)) + severity[None, :, None] * rng.uniform(0, 1, (1, k, c)))
                 * positions[l][:, None, None] for l, c in LAYERS.items()}
    members = [np.sort(rng.choice(union, pool, replace=False)) for _ in seeds]
    au, counts = None, None
    if au_pro:
        au = rng.uniform(0.5, 0.9, (k, s))
        au[[i for i, c in enumerate(conds) if c[0] == "perspective"]] = np.nan
    if pixel:
        _, _, au, counts = synthetic_pixels(labels, conds, seeds, rng)
    return an.ObjectResults(name=name, conditions=conds, seeds=list(seeds), labels=labels, scores=scores,
                            thresholds=thresholds, mu_s=mu_s, sigma_s=sigma_s, pool_sums=pool_sums,
                            pool_positions=positions, pool_members=members, greyscale=greyscale, au_pro=au,
                            au_pro_counts=counts)


class VectorisedMetricTests(unittest.TestCase):
    def test_auroc_and_balanced_accuracies_equal_the_reference_metrics(self):
        rng = np.random.default_rng(0)
        for trial in range(20):
            n = int(rng.integers(6, 30))
            y = rng.random((3, n)) < 0.4
            y[:, 0], y[:, 1] = True, False
            s = rng.integers(0, 6, (3, n, 4)).astype(float) if trial % 2 else rng.normal(size=(3, n, 4))
            t = rng.normal(size=4) if trial % 2 == 0 else np.array([2.0, 2.5, 0.0, 5.0])
            au = an.auroc_columns(y, s)
            oracle, source = an.balanced_accuracies(y, s, t)
            for b in range(3):
                for m in range(4):
                    self.assertAlmostEqual(au[b, m], metrics.auroc(y[b], s[b, :, m]), places=12)
                    best = metrics.oracle_threshold(y[b], s[b, :, m])
                    self.assertAlmostEqual(oracle[b, m], metrics.operating_point(y[b], s[b, :, m], best)
                                           ["balanced_accuracy"], places=12)
                    self.assertAlmostEqual(source[b, m], metrics.operating_point(y[b], s[b, :, m], t[m])
                                           ["balanced_accuracy"], places=12)

    def test_spearman(self):
        rng = np.random.default_rng(1)
        x, y = rng.normal(size=(4, 5)), rng.integers(0, 3, (4, 5)).astype(float)
        rho = an.spearman_last_axis(x, y)
        for i in range(4):
            self.assertAlmostEqual(rho[i], spearmanr(x[i], y[i]).statistic, places=12)
        self.assertTrue(np.isnan(an.spearman_last_axis(np.ones(5), np.arange(5.0))))


class ReplicateTests(unittest.TestCase):
    def setUp(self):
        self.obj = make_object(ties=True)
        self.point = an.object_replicates(self.obj, *an._identity(self.obj))

    def test_point_estimates_equal_the_milestone2_metrics(self):
        o, p = self.obj, self.point
        y = o.labels
        for k in range(len(o.conditions)):
            for si in range(len(o.seeds)):
                losses = metrics.ranking_calibration_losses(y, o.scores[:, 0, si], y, o.scores[:, k, si],
                                                            o.thresholds[si])
                self.assertAlmostEqual(p["ranking_loss"][0, k, si], losses["ranking_loss"], places=12)
                self.assertAlmostEqual(p["calibration_loss"][0, k, si], losses["calibration_loss"], places=12)
                self.assertAlmostEqual(p["ba_loss"][0, k, si],
                                       losses["ba_reference_oracle"] - losses["ba_shifted_source"], places=12)
                self.assertAlmostEqual(p["auroc_drop"][0, k, si],
                                       metrics.auroc(y, o.scores[:, 0, si]) - metrics.auroc(y, o.scores[:, k, si]),
                                       places=12)
        self.assertTrue((p["calibration_loss"] >= -1e-12).all())        # oracle >= any threshold

    def test_drift_equals_channel_drift_on_each_seed_pool(self):
        o, p = self.obj, self.point
        for layer in LAYERS:
            for si in range(len(o.seeds)):
                members = o.pool_members[si]
                for k in range(len(o.conditions)):
                    mu_t = o.pool_sums[layer][members, k].sum(0) / o.pool_positions[layer][members].sum()
                    expected = metrics.channel_drift(mu_t, o.mu_s[layer][si], o.sigma_s[layer][si], eps=1e-6)
                    self.assertAlmostEqual(p["drift"][layer][0, k, si], expected, places=10)

    def test_d3_seed_means_first_then_spearman_within_each_cell(self):
        o, p = self.obj, self.point
        index = {c: i for i, c in enumerate(o.conditions)}
        for li, level in enumerate((1, 2, 3)):
            idx = [index[(f, level)] for f in ("brightness", "gamma", "contrast", "temperature", "shade")]
            drift = p["drift"]["layer2"][0][idx].mean(-1)
            drop = p["auroc_drop"][0][idx].mean(-1)
            self.assertAlmostEqual(p["rho_cells"]["layer2"][0, li], spearmanr(drift, drop).statistic, places=12)

    def test_greyscale_objects_drop_temperature_from_the_cells(self):
        grey = make_object(greyscale=True)
        self.assertEqual(len(grey.conditions), 19)
        self.assertEqual([len(idx) for _, idx in an._cells(grey)], [4, 4, 4])
        self.assertEqual([len(idx) for _, idx in an._cells(self.obj)], [5, 5, 5])

    def test_resamples_are_paired_and_weights_equal_duplication(self):
        o = self.obj
        rng = np.random.default_rng(3)
        test_idx, weights = an._draw(o, rng, 4)
        self.assertEqual(test_idx.shape, (4, len(o.labels)))
        self.assertEqual([w.shape for w in weights], [(4, len(m)) for m in o.pool_members])
        self.assertTrue(all((w.sum(1) == len(m)).all() for w, m in zip(weights, o.pool_members)))
        rep = an.object_replicates(o, test_idx, weights)
        for b in range(4):
            y = o.labels[test_idx[b]]
            for k in (0, 5, 13):
                for si in range(len(o.seeds)):           # one image draw shared by every condition and seed
                    if y.all() or not y.any():
                        continue
                    self.assertAlmostEqual(rep["auroc"][b, k, si], metrics.auroc(y, o.scores[test_idx[b], k, si]),
                                           places=12)
            for si, members in enumerate(o.pool_members):
                dup = np.repeat(members, weights[si][b].astype(int))
                mu_t = o.pool_sums["layer3"][dup, 7].sum(0) / o.pool_positions["layer3"][dup].sum()
                expected = metrics.channel_drift(mu_t, o.mu_s["layer3"][si], o.sigma_s["layer3"][si], eps=1e-6)
                self.assertAlmostEqual(rep["drift"]["layer3"][b, 7, si], expected, places=10)


def fake_rep(cal, rank, ba=None):
    """Seed-mean losses of one object, batch of one, for the brightness and gamma cells only."""
    conds = [("reference", 0)] + [(f, lvl) for f in ("brightness", "gamma") for lvl in (1, 2, 3)]
    k = len(conds)
    cal_a, rank_a = np.zeros((1, k)), np.zeros((1, k))
    cal_a[0, 1:4], rank_a[0, 1:4] = cal, rank
    cal_a[0, 4:], rank_a[0, 4:] = cal, rank
    ba_a = cal_a + rank_a if ba is None else ba
    rep = {"seed_mean": {"calibration_loss": cal_a, "ranking_loss": rank_a, "ba_loss": ba_a}}
    return rep, types.SimpleNamespace(conditions=conds)


class SCRTests(unittest.TestCase):
    def test_undefined_below_the_minimum_mean_ba_loss(self):
        rep, obj = fake_rep([0.02, 0.02, 0.02], [0.02, 0.02, 0.0])       # mean BA loss 0.0333
        out = an.scr_from_cells([rep], [obj], "brightness")
        self.assertFalse(out["eligible"][0])
        self.assertTrue(np.isnan(out["scr"][0]))
        rep, obj = fake_rep([0.03, 0.03, 0.03], [0.04, 0.04, 0.0])       # mean BA loss 0.0567
        self.assertTrue(an.scr_from_cells([rep], [obj], "brightness")["eligible"][0])

    def test_above_one_only_with_negative_ranking_loss_and_never_clipped(self):
        rep, obj = fake_rep([0.10, 0.10, 0.10], [-0.03, -0.03, -0.03])
        out = an.scr_from_cells([rep], [obj], "gamma")
        self.assertAlmostEqual(out["scr"][0], 0.30 / 0.21)
        self.assertGreater(out["scr"][0], 1)
        self.assertLess(out["sum_ranking_loss"][0], 0)
        rep, obj = fake_rep([0.10, 0.05, 0.0], [0.05, 0.05, 0.05])
        self.assertTrue(0 <= an.scr_from_cells([rep], [obj], "gamma")["scr"][0] <= 1)

    def test_ratio_of_sums_over_objects(self):
        a, obj = fake_rep([0.30, 0.30, 0.30], [0.0, 0.0, 0.0])
        b, _ = fake_rep([0.0, 0.0, 0.0], [0.10, 0.10, 0.10])
        out = an.scr_from_cells([a, b], [obj, obj], "brightness")
        self.assertEqual(out["n_cells"], 6)
        self.assertAlmostEqual(out["scr"][0], 0.90 / 1.20)                # not the mean of 1.0 and 0.0
        self.assertEqual(an.scr_from_cells([a], [obj], "shade")["n_cells"], 0)


class VerdictTests(unittest.TestCase):
    def test_interval_counts_and_conditional_label(self):
        full = an.interval(np.arange(100.0))
        self.assertEqual((full["valid_replicates"], full["invalid_replicates"], full["conditional"]), (100, 0, False))
        v = np.r_[np.arange(90.0), np.full(10, np.nan)]
        part = an.interval(v)
        self.assertEqual((part["valid_replicates"], part["invalid_replicates"], part["conditional"]), (90, 10, True))
        masked = an.interval(np.arange(10.0), valid=np.arange(10) < 7)
        self.assertEqual(masked["invalid_replicates"], 3)
        self.assertLessEqual(masked["high"], 6)
        empty = an.interval(np.full(5, np.nan))
        self.assertEqual((empty["low"], empty["high"], empty["valid_replicates"]), (None, None, 0))

    def test_qr1_verdict(self):
        self.assertEqual(an.qr1_verdict(0.6, 15, 15)["status"], "PASS")
        self.assertEqual(an.qr1_verdict(0.5, 15, 15)["status"], "PASS")
        self.assertEqual(an.qr1_verdict(0.49, 15, 15)["status"], "FAIL")
        partial = an.qr1_verdict(0.9, 15, 12)
        self.assertEqual((partial["status"], partial["criterion_met"]), ("PARTIAL", True))
        none = an.qr1_verdict(float("nan"), 15, 0)
        self.assertEqual((none["status"], none["criterion_met"], none["mean_rho"]), ("PARTIAL", None, None))
        self.assertIn("not statistical proof", an.qr1_verdict(0.6, 15, 15)["nature"])
        self.assertTrue(an.qr1_verdict(0.6, 15, 15, {"low": 0.4, "high": 0.8})["interval_contains_criterion"])

    def test_qr2_verdict(self):
        self.assertEqual(an.qr2_verdict({"brightness": 0.5, "gamma": 0.9})["status"], "PASS")
        self.assertEqual(an.qr2_verdict({"brightness": 0.49, "gamma": 0.9})["status"], "FAIL")
        partial = an.qr2_verdict({"brightness": None, "gamma": 0.9})
        self.assertEqual((partial["status"], partial["defined"]), ("PARTIAL", "1 of 2"))
        self.assertEqual(an.qr2_verdict({"brightness": 1.4, "gamma": 1.2})["scr"]["brightness"], 1.4)


class AnalyzeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.objects = [make_object("a", 0, au_pro=True), make_object("b", 1, greyscale=True, au_pro=True),
                       make_object("c", 2, au_pro=True)]
        cls.result = an.analyze(cls.objects, n_boot=60, seed=5, chunk=25)

    def test_output_is_json_and_deterministic(self):
        text = json.dumps(self.result, allow_nan=True)
        self.assertEqual(text, json.dumps(an.analyze(self.objects, n_boot=60, seed=5, chunk=7), allow_nan=True))
        self.assertNotEqual(text, json.dumps(an.analyze(self.objects, n_boot=60, seed=6), allow_nan=True))

    def test_overall_structure_and_counts(self):
        overall = self.result["overall"]
        for layer in LAYERS:
            q = overall["qr1"][layer]
            self.assertEqual(q["interval"]["valid_replicates"] + q["interval"]["invalid_replicates"], 60)
            self.assertEqual(len(q["per_seed"]), 2)
            self.assertEqual(q["verdict"]["cells"], 9)
            self.assertIn(q["verdict"]["status"], ("PASS", "FAIL", "PARTIAL"))
            mean = np.mean([v for o in self.result["objects"].values()
                            for v in o["qr1"][layer]["rho_by_level"].values() if v is not None])
            self.assertAlmostEqual(q["mean_rho"], mean, places=12)
        scr = overall["qr2"]["scr"]
        self.assertEqual(scr["brightness"]["role"], "QR2 criterion")
        self.assertEqual(scr["blur"]["role"], "descriptive")
        self.assertEqual(scr["temperature"]["cells"], 6)              # greyscale object excluded
        self.assertEqual(scr["gamma"]["cells"], 9)
        for f, entry in scr.items():
            if entry["scr"] is not None:
                self.assertGreaterEqual(entry["scr"], 0)
                self.assertEqual(entry["scr"] > 1, entry["sum_ranking_loss"] < 0)
            i = entry["interval"]
            self.assertEqual(i["valid_replicates"] + i["invalid_replicates"], 60)
            self.assertEqual(i["conditional"], i["invalid_replicates"] > 0)
        self.assertIn(overall["qr2"]["verdict"]["status"], ("PASS", "FAIL", "PARTIAL"))
        au = overall["qr1_secondary_au_pro"]                       # exact AU-PRO but no per-image counts
        self.assertEqual(au["layer2"]["interval"]["status"], "NOT AVAILABLE")
        self.assertIsNone(au["layer2"]["verdict"])
        self.assertIn("no inferential AU-PRO verdict", au["layer2"]["verdict_withheld"])

    def test_per_object_entries(self):
        b = self.result["objects"]["b"]
        self.assertNotIn("temperature", b["families"])
        self.assertEqual(len(b["conditions"]), 19)
        ref = b["conditions"][0]
        self.assertEqual((ref["family"], ref["flag_auroc_drop_ge_3_points"]), ("reference", False))
        for row in b["conditions"][1:]:
            self.assertEqual(row["flag_auroc_drop_ge_3_points"], row["auroc_drop_seed_mean"] >= 0.03)
        self.assertEqual(len(b["reference_baseline"]), 2)
        self.assertIn("fpr_reliability", b["reference_baseline"][0])

    def test_one_object_overall_interval_equals_its_own(self):
        one = an.analyze(self.objects[:1], n_boot=40, seed=2)
        self.assertEqual(one["overall"]["qr1"]["layer2"]["interval"], one["objects"]["a"]["qr1"]["layer2"]["interval"])

    def test_without_au_pro(self):
        res = an.analyze([make_object("x", 4), make_object("y", 5)], n_boot=10)
        self.assertEqual(res["overall"]["qr1_secondary_au_pro"]["status"], "NOT RUN")

    def test_invalid_inputs(self):
        o = make_object()
        with self.assertRaises(ValueError):
            an.ObjectResults(name="z", conditions=o.conditions[1:], seeds=o.seeds, labels=o.labels,
                             scores=o.scores[:, 1:], thresholds=o.thresholds, mu_s=o.mu_s, sigma_s=o.sigma_s,
                             pool_sums=o.pool_sums, pool_positions=o.pool_positions, pool_members=o.pool_members)
        with self.assertRaises(ValueError):
            an.ObjectResults(name="z", conditions=o.conditions, seeds=o.seeds, labels=np.zeros_like(o.labels),
                             scores=o.scores, thresholds=o.thresholds, mu_s=o.mu_s, sigma_s=o.sigma_s,
                             pool_sums=o.pool_sums, pool_positions=o.pool_positions, pool_members=o.pool_members)
        with self.assertRaises(ValueError):
            an.analyze([])


class AuProCountTests(unittest.TestCase):
    """A: AU-PRO from per-image counts reproduces metrics.au_pro; weights equal image duplication."""

    def data(self, seed, n=16, size=48):
        rng = np.random.default_rng(seed)
        labels = np.arange(n) % 2
        masks, maps, _, _ = synthetic_pixels(labels, [("reference", 0)], [0], rng, size=size)
        return masks, maps[(0, 0)]

    def test_grid_point_equals_the_exact_metric(self):
        for seed in range(5):
            masks, maps = self.data(seed)
            counts = ap.image_counts(masks, maps, ap.threshold_grid(masks, maps))
            point = ap.au_pro_resampled(counts, np.ones((1, len(masks))))[0]
            self.assertAlmostEqual(point, metrics.au_pro(masks, maps, 0.30), delta=1e-3)

    def test_weights_are_image_duplication(self):
        masks, maps = self.data(7)
        grid = ap.threshold_grid(masks, maps)
        counts = ap.image_counts(masks, maps, grid)
        rng = np.random.default_rng(1)
        idx = rng.integers(0, len(masks), (6, len(masks)))
        w = ap.multiplicities(idx, len(masks))
        self.assertTrue((w.sum(1) == len(masks)).all())
        resampled = ap.au_pro_resampled(counts, w)
        for b in range(6):
            dup_m, dup_a = [masks[i] for i in idx[b]], [maps[i] for i in idx[b]]
            dup_counts = ap.image_counts(dup_m, dup_a, grid)          # same grid: identical curve points
            self.assertAlmostEqual(resampled[b], ap.au_pro_resampled(dup_counts, np.ones((1, len(dup_m))))[0],
                                   places=12)
            if any(m.any() for m in dup_m):
                self.assertAlmostEqual(resampled[b], metrics.au_pro(dup_m, dup_a, 0.30), delta=2e-3)

    def test_invalid_replicates(self):
        masks, maps = self.data(3)
        counts = ap.image_counts(masks, maps, ap.threshold_grid(masks, maps))
        normals_only = np.zeros((1, len(masks)))
        normals_only[0, 0::2] = 2                                       # no defective image drawn
        self.assertTrue(np.isnan(ap.au_pro_resampled(counts, normals_only)[0]))
        short = ap.image_counts(masks, maps, ap.threshold_grid(masks, maps, max_fpr=0.2))
        self.assertTrue(np.isnan(ap.au_pro_resampled(short, np.ones((1, len(masks))))[0]))   # curve short of 0.30

    def test_stacking_refuses_moving_masks(self):
        masks, maps = self.data(2)
        a = ap.image_counts(masks, maps, ap.threshold_grid(masks, maps))
        moved = [np.roll(m, 3, axis=1) | np.roll(m, -9, axis=0) for m in masks]
        b = ap.image_counts(moved, maps, ap.threshold_grid(moved, maps))
        with self.assertRaises(ValueError):
            ap.stack_counts({(0, 0): a, (1, 0): b}, len(masks), [("reference", 0), ("gamma", 1)], [0])


class AuProBootstrapTests(unittest.TestCase):
    """A: paired image-level bootstrap of the QR1 secondary outcome (D4, D7)."""

    @classmethod
    def setUpClass(cls):
        cls.objects = [make_object("p", 10, pixel=True), make_object("q", 11, pixel=True, greyscale=True)]
        cls.result = an.analyze(cls.objects, n_boot=40, seed=3, chunk=15)

    def test_pairing_with_the_auroc_draws(self):
        o = self.objects[0]
        rng = np.random.default_rng(0)
        test_idx, weights = an._draw(o, rng, 3)
        rep = an.object_replicates(o, test_idx, weights)
        k = o.conditions.index(("gamma", 2))
        for b in range(3):
            w = ap.multiplicities(test_idx[b:b + 1], len(o.labels))
            for si in range(2):                                  # the same image draw for every seed
                expected = ap.au_pro_resampled(ap.cell(o.au_pro_counts, k, si), w)[0]
                self.assertAlmostEqual(rep["au_pro"][b, k, si], expected, places=12)
                y = o.labels[test_idx[b]]
                if y.any() and not y.all():
                    self.assertAlmostEqual(rep["auroc"][b, k, si], metrics.auroc(y, o.scores[test_idx[b], k, si]))
        persp = o.conditions.index(("perspective", 1))
        self.assertTrue(np.isnan(rep["au_pro"][:, persp]).all())     # NOT RUN for perspective (D7)

    def test_point_estimate_and_interval(self):
        sec = self.result["overall"]["qr1_secondary_au_pro"]
        self.assertEqual(sec["point_estimate"], "exact metrics.au_pro")
        self.assertLess(sec["grid_vs_exact_max_abs_difference"], 2e-3)
        for layer in LAYERS:
            entry = sec[layer]
            i = entry["interval"]
            self.assertEqual(i["valid_replicates"] + i["invalid_replicates"], 40)
            self.assertEqual(i["conditional"], i["invalid_replicates"] > 0)
            self.assertIsNotNone(entry["verdict"])
            self.assertIn(entry["verdict"]["status"], ("PASS", "FAIL", "PARTIAL"))
            self.assertIn("interval_contains_criterion", entry["verdict"])
            self.assertEqual(entry["cells"], 6)
        obj = self.result["objects"]["p"]
        self.assertIn("interval", obj["qr1_secondary_au_pro"]["layer2"])
        gamma = next(r for r in obj["conditions"] if (r["family"], r["level"]) == ("gamma", 1))
        self.assertEqual(gamma["au_pro_030_interval"]["valid_replicates"] +
                         gamma["au_pro_030_interval"]["invalid_replicates"], 40)
        persp = next(r for r in obj["conditions"] if r["family"] == "perspective")
        self.assertIsNone(persp["au_pro_030_seed_mean"])
        self.assertNotIn("au_pro_030_interval", persp)
        primary = json.dumps(self.result["overall"]["qr1"])                 # D7: never merged
        self.assertNotIn("au_pro", primary.lower())

    def test_reproducible_and_chunk_independent(self):
        again = an.analyze(self.objects, n_boot=40, seed=3, chunk=40)
        self.assertEqual(json.dumps(again["overall"]["qr1_secondary_au_pro"], allow_nan=True),
                         json.dumps(self.result["overall"]["qr1_secondary_au_pro"], allow_nan=True))
        other = an.analyze(self.objects, n_boot=40, seed=4)
        self.assertNotEqual(other["overall"]["qr1_secondary_au_pro"]["layer2"]["interval"],
                            self.result["overall"]["qr1_secondary_au_pro"]["layer2"]["interval"])

    def test_invalid_replicates_are_counted_not_zero_filled(self):
        rare = make_object("r", 12, n_normal=14, n_anomalous=1, pixel=True)   # often no defect drawn
        res = an.analyze([rare], n_boot=60, seed=0)
        i = res["overall"]["qr1_secondary_au_pro"]["layer2"]["interval"]
        self.assertGreater(i["invalid_replicates"], 0)
        self.assertTrue(i["conditional"])
        self.assertEqual(i["valid_replicates"] + i["invalid_replicates"], 60)

    def test_no_inferential_verdict_without_interval(self):
        points = [an.object_replicates(o, *an._identity(o)) for o in self.objects]
        none_valid = {"rho": {l: np.full(5, np.nan) for l in LAYERS}, "valid": np.zeros(5, bool)}
        out = an._au_pro_secondary(self.objects, points, none_valid, 0.95)
        self.assertIsNone(out["layer2"]["verdict"])
        self.assertEqual(out["layer2"]["interval"]["valid_replicates"], 0)
        self.assertIsNotNone(out["layer2"]["mean_rho"])                      # descriptive point kept
        no_counts = an._au_pro_secondary(self.objects, points, None, 0.95)
        self.assertIsNone(no_counts["layer2"]["verdict"])
        self.assertEqual(no_counts["layer2"]["interval"]["status"], "NOT AVAILABLE")


class DriftImageUnitTests(unittest.TestCase):
    """B: drift replicates come from per-image sufficient statistics; the unit is the image."""

    def test_replicate_drift_equals_direct_computation_on_duplicated_feature_maps(self):
        rng = np.random.default_rng(8)
        conds = pt.conditions()
        k, c, union = len(conds), 3, 6
        grids = [(4, 4), (3, 5), (2, 2), (4, 1), (3, 3), (5, 2)]      # spatial positions differ per image
        raw = [rng.normal(lvl * 0.2, 1, (k, c, h, w)) for (h, w), lvl in zip(grids, range(union))]
        sums = {"layer2": np.stack([r.sum((2, 3)) for r in raw])}
        positions = {"layer2": np.array([h * w for h, w in grids])}
        base = make_object(seeds=(0,))
        obj = an.ObjectResults(name="d", conditions=conds, seeds=[0], labels=base.labels, scores=base.scores,
                               thresholds=base.thresholds, mu_s={"layer2": rng.normal(size=(1, c))},
                               sigma_s={"layer2": rng.uniform(0.5, 1, (1, c))}, pool_sums=sums,
                               pool_positions=positions, pool_members=[np.array([0, 2, 3, 5])])
        test_idx, weights = an._draw(obj, np.random.default_rng(2), 5)
        self.assertEqual(weights[0].shape, (5, 4))                    # one weight per pool IMAGE
        self.assertTrue(np.array_equal(weights[0], np.round(weights[0])))
        self.assertTrue((weights[0].sum(1) == 4).all())
        rep = an.object_replicates(obj, test_idx, weights)
        for b in range(5):
            drawn = np.repeat(obj.pool_members[0], weights[0][b].astype(int))
            for kk in (0, 7, 20):
                positions_all = np.concatenate([raw[i][kk].reshape(c, -1).T for i in drawn])  # every position
                mu_t = positions_all.mean(0)
                expected = metrics.channel_drift(mu_t, obj.mu_s["layer2"][0], obj.sigma_s["layer2"][0], eps=1e-6)
                self.assertAlmostEqual(rep["drift"]["layer2"][b, kk, 0], expected, places=12)


if __name__ == "__main__":
    unittest.main()
