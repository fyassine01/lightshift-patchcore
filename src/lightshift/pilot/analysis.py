"""QR1 and QR2 analysis of the pilot (docs/MILESTONE3_PILOT_PLAN.md §3, §4, §10, §15, D3, D4, D7, D8, D9, D15, R7).

QR1 (D3): per (object, condition), mean over seeds of the drift (per layer) and of the AUROC drop
(reference - shifted, so rho > 0 supports QR1); Spearman rho over the test families inside each
(object, severity) cell; the QR1 statistic is the mean of rho over objects and severities, per layer.
The per-seed statistic is reported as a spread only. The limit families are not in rho.

QR2 (D8, AMENDED): per (object, seed, condition) the ranking / calibration / BA losses of
metrics.ranking_calibration_losses; seed means; for a family f, the signed contribution ratio
  SCR_f = sum calibration loss / sum BA loss   over 3 levels x all objects,
defined only when the mean BA loss over those cells is >= 0.05. Numerator and denominator are
reported; nothing is clipped. SCR >= 0 whenever defined (calibration loss >= 0); SCR > 1 exactly
when the summed ranking loss is negative.

Intervals (D4, approved with conditions): resampling unit = image. A drawn test image comes with
its reference and every shifted version, and the same draw serves every seed; target-pool images
are drawn per seed with all their conditions. Positions are summed inside each image first, so they
never act as independent samples. Overall: objects first, then images (two-stage). The bank is not
resampled. R7: the SCR eligibility rule is applied in every replicate; valid and invalid counts are
reported; the interval uses valid replicates only and is labelled "conditional" if any was excluded;
an undefined value is never replaced by zero and never clipped.

Criteria (D9): rho >= 0.5 per layer; SCR >= 0.50 for brightness and gamma. Exploratory operational
criteria, not statistical proof.

QR1 secondary (D7): the same rho with the AU-PRO (FPR 0.30) drop in place of the AUROC drop. Point
estimate from the exact metrics.au_pro values; interval from the same paired image draws, the AU-PRO of
every replicate being computed from per-image counts (pilot.au_pro). A replicate is invalid when any
AU-PRO it needs is undefined (no defective image drawn, curve short of the limit); R7 counting applies.
Without an interval no inferential AU-PRO verdict is issued.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import rankdata

from lightshift import shifts
from lightshift.metrics import fpr_reliability, operating_point
from lightshift.pilot import au_pro as ap

RHO_CRITERION = 0.5
SCR_CRITERION = 0.50
SCR_MIN_MEAN_BA_LOSS = 0.05
QR2_FAMILIES = ("brightness", "gamma")
AUROC_DROP_FLAG = 0.03
FPR_RATIO_FLAG = 2.0
EXPLORATORY = "exploratory operational criterion, not statistical proof (D9)"
DIAGNOSTIC = "oracle threshold: diagnostic only, chosen with the test labels"


@dataclass
class ObjectResults:
    """Everything the analysis of one object needs.

    scores [n_test, K, S] image scores, conditions[0] == ("reference", 0); thresholds [S];
    mu_s / sigma_s {layer: [S, C]}; pool_sums {layer: [P, K, C]} per-image channel sums of the
    union of the target pools; pool_positions {layer: [P]} spatial positions of each pool image;
    pool_members [S] index arrays into the union. au_pro [K, S] optional exact AU-PRO at 0.30 (NaN
    where not computed, e.g. perspective); au_pro_counts optional per-image AU-PRO counts
    (au_pro.stack_counts), rows in the order of the test images, for the AU-PRO interval.
    """

    name: str
    conditions: list
    seeds: list
    labels: np.ndarray
    scores: np.ndarray
    thresholds: np.ndarray
    mu_s: dict
    sigma_s: dict
    pool_sums: dict
    pool_positions: dict
    pool_members: list
    greyscale: bool = False
    au_pro: np.ndarray | None = None
    test_ids: list = field(default_factory=list)
    au_pro_counts: dict | None = None

    def __post_init__(self):
        self.conditions = [tuple(c) for c in self.conditions]
        self.labels = np.asarray(self.labels).astype(bool)
        self.scores = np.asarray(self.scores, dtype=float)
        self.thresholds = np.asarray(self.thresholds, dtype=float)
        n, k, s = self.scores.shape
        if self.conditions[0] != ("reference", 0) or k != len(self.conditions) or s != len(self.seeds):
            raise ValueError("scores must be [n_test, K, S] with the reference condition first")
        if len(self.labels) != n or len(self.thresholds) != s or len(self.pool_members) != s:
            raise ValueError("labels, thresholds and pool members must match the scores")
        if self.labels.all() or not self.labels.any():
            raise ValueError("the test set needs normal and anomalous images")
        p = len(next(iter(self.pool_sums.values())))
        self.pool_positions = {layer: np.broadcast_to(np.asarray(v, dtype=np.float64), (p,)).copy()
                               for layer, v in self.pool_positions.items()}
        if self.au_pro_counts is not None and len(self.au_pro_counts["normal_total"]) != n:
            raise ValueError("AU-PRO counts must have one row per test image")


# ---------------------------------------------------------------- vectorised metrics
def auroc_columns(labels, scores) -> np.ndarray:
    """AUROC of every column. labels [B, n] bool, scores [B, n, M] -> [B, M] (average ranks, as metrics.auroc)."""
    y = np.asarray(labels, dtype=bool)
    ranks = rankdata(scores, axis=1)
    n_pos = y.sum(1).astype(float)
    n_neg = y.shape[1] - n_pos
    pos_sum = (ranks * y[:, :, None]).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (pos_sum - (n_pos * (n_pos + 1) / 2)[:, None]) / (n_pos * n_neg)[:, None]


def balanced_accuracies(labels, scores, thresholds) -> tuple[np.ndarray, np.ndarray]:
    """(BA at the oracle threshold, BA at the given threshold) of every column, decision `score > t`.

    labels [B, n], scores [B, n, M], thresholds [M] -> two [B, M] arrays. The oracle maximises over
    the same candidates as metrics.oracle_threshold (every distinct score and one below the minimum).
    """
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=float)
    b, n, m = s.shape
    n_pos = y.sum(1).astype(float)[:, None]
    n_neg = n - n_pos
    order = np.argsort(-s, axis=1, kind="mergesort")
    s_sorted = np.take_along_axis(s, order, axis=1)
    y_sorted = np.take_along_axis(np.broadcast_to(y[:, :, None], s.shape), order, axis=1)
    tp = np.cumsum(y_sorted, axis=1, dtype=float)                         # k = 1..n alarms
    k = np.arange(1, n + 1, dtype=float)[None, :, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        ba = 0.5 * (tp / n_pos[:, None] + 1 - (k - tp) / n_neg[:, None])
        valid = np.ones_like(ba, dtype=bool)
        valid[:, :-1] = s_sorted[:, :-1] > s_sorted[:, 1:]
        oracle = np.maximum(0.5, np.where(valid, ba, -np.inf).max(1))
        alarm = s > np.asarray(thresholds, dtype=float)[None, None, :]
        tp_t = (alarm & y[:, :, None]).sum(1)
        fp_t = (alarm & ~y[:, :, None]).sum(1)
        source = 0.5 * (tp_t / n_pos + 1 - fp_t / n_neg)
    return oracle, source


def spearman_last_axis(x, y) -> np.ndarray:
    """Spearman rho along the last axis (average ranks); NaN when either variable is constant."""
    rx, ry = rankdata(x, axis=-1), rankdata(y, axis=-1)
    rx = rx - rx.mean(-1, keepdims=True)
    ry = ry - ry.mean(-1, keepdims=True)
    den = np.sqrt((rx * rx).sum(-1) * (ry * ry).sum(-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (rx * ry).sum(-1) / np.where(den > 0, den, 1), np.nan)


# ---------------------------------------------------------------- per-object replicate engine
def _families(obj: ObjectResults):
    return tuple(f for f in shifts.LIGHTING_FAMILIES if not (obj.greyscale and f in shifts.COLOUR_ONLY))


def _cells(obj: ObjectResults):
    """(level, [condition indices of the test families at that level]) for every severity."""
    index = {c: i for i, c in enumerate(obj.conditions)}
    families = _families(obj)
    return [(lvl, [index[(f, lvl)] for f in families]) for lvl in shifts.LEVELS]


def object_replicates(obj: ObjectResults, test_idx, pool_weights, with_au_pro: bool = True) -> dict:
    """Seed-mean quantities of one object for a batch of resamples.

    test_idx [B, n] indices into the test images (identity = point estimate); pool_weights: list over
    seeds of [B, L_s] multiplicities of that seed's pool images. Returns arrays with a leading B axis.
    The image is the only resampling unit: scores, masks and maps of a test image, and the channel
    sums of a pool image (all its positions together), always move as one.
    """
    labels = obj.labels[test_idx]                                    # [B, n]
    scores = obj.scores[test_idx]                                    # [B, n, K, S]
    b, n, k, s = scores.shape
    flat = scores.reshape(b, n, k * s)
    auroc = auroc_columns(labels, flat).reshape(b, k, s)
    oracle, source = balanced_accuracies(labels, flat, np.tile(obj.thresholds, k))
    oracle, source = oracle.reshape(b, k, s), source.reshape(b, k, s)
    ranking = oracle[:, :1, :] - oracle
    calibration = oracle - source
    ba_loss = oracle[:, :1, :] - source
    out = {"auroc": auroc, "auroc_drop": auroc[:, :1, :] - auroc,
           "ba_oracle": oracle, "ba_source": source,
           "ranking_loss": ranking, "calibration_loss": calibration, "ba_loss": ba_loss}
    drifts = {}
    for layer, sums in obj.pool_sums.items():
        per_seed = []
        for si in range(s):
            members = obj.pool_members[si]
            w = np.asarray(pool_weights[si], dtype=float)            # [B, L]
            block = sums[members].reshape(len(members), -1)          # [L, K*C]
            positions = w @ obj.pool_positions[layer][members]       # [B] positions of the drawn images
            mu_t = (w @ block).reshape(b, k, -1) / positions[:, None, None]
            mu_s, sd = obj.mu_s[layer][si], obj.sigma_s[layer][si]
            keep = sd > 1e-6
            per_seed.append(np.mean(np.abs(mu_t[..., keep] - mu_s[keep]) / sd[keep], axis=-1))
        drifts[layer] = np.stack(per_seed, axis=-1)                  # [B, K, S]
    out["drift"] = drifts
    # D3: seed means first
    out["seed_mean"] = {key: out[key].mean(-1) for key in ("auroc_drop", "ranking_loss", "calibration_loss", "ba_loss")}
    out["seed_mean"]["drift"] = {layer: d.mean(-1) for layer, d in drifts.items()}
    rho = {}
    for layer, d in out["seed_mean"]["drift"].items():
        rho[layer] = np.stack([spearman_last_axis(d[:, idx], out["seed_mean"]["auroc_drop"][:, idx])
                               for _, idx in _cells(obj)], axis=-1)  # [B, n_levels]
    out["rho_cells"] = rho
    if with_au_pro and obj.au_pro_counts is not None:
        out.update(_au_pro_replicates(obj, test_idx, out["seed_mean"]["drift"]))
    return out


def _au_pro_replicates(obj: ObjectResults, test_idx, seed_mean_drift) -> dict:
    """AU-PRO at 0.30 of every (condition, seed) from the same test draws, then rho as for QR1."""
    c = obj.au_pro_counts
    b = test_idx.shape[0]
    k, s = len(obj.conditions), len(obj.seeds)
    w = ap.multiplicities(test_idx, len(obj.labels))                  # the draw shared with the AUROC
    au = np.full((b, k, s), np.nan)
    for kk in range(k):
        for si in range(s):
            if c["computed"][kk, si]:
                au[:, kk, si] = ap.au_pro_resampled(ap.cell(c, kk, si), w)
    used = sorted({0} | {i for _, idx in _cells(obj) for i in idx})
    drop = (au[:, :1, :] - au).mean(-1)                               # D3: seed means first
    rho = {layer: np.stack([spearman_last_axis(d[:, idx], drop[:, idx]) for _, idx in _cells(obj)], axis=-1)
           for layer, d in seed_mean_drift.items()}
    return {"au_pro": au, "au_pro_seed_mean": au.mean(-1), "au_pro_valid": np.isfinite(au[:, used, :]).all((1, 2)),
            "au_pro_rho_cells": rho}


def _identity(obj: ObjectResults):
    n = len(obj.labels)
    return np.arange(n)[None, :], [np.ones((1, len(m))) for m in obj.pool_members]


def _draw(obj: ObjectResults, rng, b: int):
    """b replicates; the stream is consumed replicate by replicate, so results do not depend on `chunk`."""
    n = len(obj.labels)
    test_idx = np.empty((b, n), dtype=np.int64)
    weights = [np.zeros((b, len(members))) for members in obj.pool_members]
    for i in range(b):
        test_idx[i] = rng.integers(0, n, size=n)                     # test images: shared by conditions and seeds
        for w, members in zip(weights, obj.pool_members):            # target pool: resampled per seed
            w[i] = np.bincount(rng.integers(0, len(members), size=len(members)), minlength=len(members))
    return test_idx, weights


# ---------------------------------------------------------------- pooled statistics
def _family_cells(obj: ObjectResults, family: str):
    index = {c: i for i, c in enumerate(obj.conditions)}
    return [index[(family, lvl)] for lvl in shifts.LEVELS if (family, lvl) in index]


def scr_from_cells(per_object: list, objects: list, family: str) -> dict:
    """SCR of one family from seed-mean losses ([B, K] arrays) of the objects listed (with repeats)."""
    cal, ba, rank, count = 0.0, 0.0, 0.0, 0
    for rep, obj in zip(per_object, objects):
        idx = _family_cells(obj, family)
        if not idx:
            continue
        cal = cal + rep["seed_mean"]["calibration_loss"][:, idx].sum(1)
        ba = ba + rep["seed_mean"]["ba_loss"][:, idx].sum(1)
        rank = rank + rep["seed_mean"]["ranking_loss"][:, idx].sum(1)
        count += len(idx)
    if count == 0:
        return {"n_cells": 0}
    mean_ba = ba / count
    eligible = mean_ba >= SCR_MIN_MEAN_BA_LOSS
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(eligible, cal / np.where(eligible, ba, 1.0), np.nan)
    return {"n_cells": count, "numerator": cal, "denominator": ba, "sum_ranking_loss": rank,
            "mean_ba_loss": mean_ba, "eligible": eligible, "scr": ratio}


def qr1_from_cells(per_object: list, layer: str, key: str = "rho_cells") -> np.ndarray:
    """Mean of rho over every (object, severity) cell, NaN cells excluded -> [B]."""
    stacked = np.concatenate([rep[key][layer] for rep in per_object], axis=1)
    finite = np.isfinite(stacked)
    total = np.where(finite, stacked, 0.0).sum(1)
    count = finite.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def interval(values, valid=None, level: float = 0.95) -> dict:
    """Percentile interval over valid replicates; counts and the "conditional" label (R7)."""
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v) if valid is None else (np.asarray(valid, bool) & np.isfinite(v))
    n_valid, n_invalid = int(ok.sum()), int((~ok).sum())
    out = {"valid_replicates": n_valid, "invalid_replicates": n_invalid,
           "conditional": n_invalid > 0, "level": level}
    if n_valid == 0:
        out.update(low=None, high=None)
        return out
    a = (1 - level) / 2
    out.update(low=float(np.quantile(v[ok], a)), high=float(np.quantile(v[ok], 1 - a)))
    return out


# ---------------------------------------------------------------- verdicts (D9, D15)
def qr1_verdict(mean_rho: float, n_cells: int, n_evaluable: int, ci: dict | None = None) -> dict:
    out = {"criterion": f"mean rho >= {RHO_CRITERION}", "nature": EXPLORATORY,
           "mean_rho": None if not np.isfinite(mean_rho) else float(mean_rho),
           "cells": n_cells, "evaluable_cells": n_evaluable}
    met = bool(np.isfinite(mean_rho) and mean_rho >= RHO_CRITERION)
    out["criterion_met"] = met if n_evaluable else None
    if n_evaluable < n_cells:
        out["status"] = "PARTIAL"
    else:
        out["status"] = "PASS" if met else "FAIL"
    if ci and ci.get("low") is not None:
        out["interval_contains_criterion"] = ci["low"] <= RHO_CRITERION <= ci["high"]
    return out


def qr2_verdict(scr: dict) -> dict:
    """scr: {family: point SCR or None}. PASS / FAIL only when both families are defined (§15)."""
    defined = {f: v for f, v in scr.items() if v is not None and np.isfinite(v)}
    out = {"criterion": f"SCR >= {SCR_CRITERION} for {' and '.join(QR2_FAMILIES)}", "nature": EXPLORATORY,
           "scr": {f: (float(v) if v is not None and np.isfinite(v) else None) for f, v in scr.items()},
           "defined": f"{len(defined)} of {len(QR2_FAMILIES)}",
           "per_family_criterion_met": {f: bool(v >= SCR_CRITERION) for f, v in defined.items()}}
    if len(defined) == len(QR2_FAMILIES):
        out["status"] = "PASS" if all(v >= SCR_CRITERION for v in defined.values()) else "FAIL"
    else:
        out["status"] = "PARTIAL"
    return out


# ---------------------------------------------------------------- full analysis
def _scalar(x):
    return float(np.asarray(x).reshape(-1)[0])


def analyze(objects: list, n_boot: int = 10_000, seed: int = 0, chunk: int = 200, level: float = 0.95) -> dict:
    """Point estimates, per-object and overall intervals, verdicts. JSON-serialisable."""
    if not objects:
        raise ValueError("no object")
    layers = list(objects[0].pool_sums)
    points = [object_replicates(o, *_identity(o)) for o in objects]
    result = {"objects": {}, "overall": {}, "n_boot": n_boot, "bootstrap_seed": seed, "level": level,
              "notes": [DIAGNOSTIC, EXPLORATORY,
                        "resampling unit: image; pairing kept across conditions and seeds (D4)",
                        "bank not resampled: bank variability appears in the seed spread"]}
    for obj, p in zip(objects, points):
        result["objects"][obj.name] = _object_point(obj, p, layers)

    # --- point estimates over all objects
    overall_rho = {layer: _scalar(qr1_from_cells(points, layer)) for layer in layers}
    n_cells = sum(len(_cells(o)) for o in objects)
    evaluable = {layer: int(sum(np.isfinite(p["rho_cells"][layer]).sum() for p in points)) for layer in layers}
    scr_point = {f: scr_from_cells(points, objects, f) for f in shifts.LIGHTING_FAMILIES + shifts.LIMIT_FAMILIES}

    # --- bootstrap: per-object image draws for every replicate, objects drawn on top (two-stage)
    seqs = np.random.SeedSequence(seed).spawn(len(objects) + 1)
    object_rng = np.random.default_rng(seqs[0])
    image_rngs = [np.random.default_rng(q) for q in seqs[1:]]
    object_draws = object_rng.integers(0, len(objects), size=(n_boot, len(objects)))
    boot_rho = {layer: np.full(n_boot, np.nan) for layer in layers}
    boot_scr = {f: {"scr": np.full(n_boot, np.nan), "eligible": np.zeros(n_boot, bool)} for f in scr_point}
    per_object_rho = {o.name: {layer: np.full(n_boot, np.nan) for layer in layers} for o in objects}
    per_object_scr = {o.name: {f: np.full(n_boot, np.nan) for f in QR2_FAMILIES} for o in objects}
    per_object_ok = {o.name: {f: np.zeros(n_boot, bool) for f in QR2_FAMILIES} for o in objects}
    with_au = all(o.au_pro is not None and o.au_pro_counts is not None for o in objects)
    au_rho = {layer: np.full(n_boot, np.nan) for layer in layers}
    au_ok = np.zeros(n_boot, bool)
    au_obj_rho = {o.name: {layer: np.full(n_boot, np.nan) for layer in layers} for o in objects}
    au_obj_ok = {o.name: np.zeros(n_boot, bool) for o in objects}
    au_obj_cond = {o.name: np.full((n_boot, len(o.conditions)), np.nan) for o in objects}
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        reps = [object_replicates(o, *_draw(o, r, b), with_au_pro=with_au) for o, r in zip(objects, image_rngs)]
        sl = slice(start, start + b)
        for j, o in enumerate(objects):
            for layer in layers:
                per_object_rho[o.name][layer][sl] = qr1_from_cells([reps[j]], layer)
            if with_au:
                for layer in layers:
                    au_obj_rho[o.name][layer][sl] = qr1_from_cells([reps[j]], layer, "au_pro_rho_cells")
                au_obj_ok[o.name][sl] = reps[j]["au_pro_valid"]
                au_obj_cond[o.name][sl] = reps[j]["au_pro_seed_mean"]
            for f in QR2_FAMILIES:
                one = scr_from_cells([reps[j]], [o], f)
                if one["n_cells"]:
                    per_object_scr[o.name][f][sl] = one["scr"]
                    per_object_ok[o.name][f][sl] = one["eligible"]
        for i in range(b):
            drawn = object_draws[start + i]
            picked = [_take(reps[j], i) for j in drawn]
            picked_objects = [objects[j] for j in drawn]
            for layer in layers:
                boot_rho[layer][start + i] = _scalar(qr1_from_cells(picked, layer))
            if with_au:
                au_ok[start + i] = all(bool(p["au_pro_valid"][0]) for p in picked)
                for layer in layers:
                    au_rho[layer][start + i] = _scalar(qr1_from_cells(picked, layer, "au_pro_rho_cells"))
            for f in scr_point:
                one = scr_from_cells(picked, picked_objects, f)
                if one["n_cells"]:
                    boot_scr[f]["scr"][start + i] = _scalar(one["scr"])
                    boot_scr[f]["eligible"][start + i] = bool(np.asarray(one["eligible"]).reshape(-1)[0])

    for o in objects:
        entry = result["objects"][o.name]
        for layer in layers:
            entry["qr1"][layer]["interval"] = interval(per_object_rho[o.name][layer], level=level)
        for f in QR2_FAMILIES:
            if f in entry["qr2"]["scr"]:
                entry["qr2"]["scr"][f]["interval"] = interval(per_object_scr[o.name][f], per_object_ok[o.name][f], level)
        if "qr1_secondary_au_pro" in entry:
            sec = entry["qr1_secondary_au_pro"]
            for layer in layers:
                sec[layer]["interval"] = (interval(au_obj_rho[o.name][layer], au_obj_ok[o.name], level) if with_au
                                          else _NO_AU_INTERVAL)
            for k, row in enumerate(entry["conditions"]):
                if row.get("au_pro_030_seed_mean") is not None:
                    row["au_pro_030_interval"] = (interval(au_obj_cond[o.name][:, k], au_obj_ok[o.name], level)
                                                  if with_au else _NO_AU_INTERVAL)

    for layer in layers:
        ci = interval(boot_rho[layer], level=level)
        result["overall"].setdefault("qr1", {})[layer] = {
            "mean_rho": overall_rho[layer], "interval": ci,
            "per_seed": _per_seed_rho(objects, points, layer),
            "verdict": qr1_verdict(overall_rho[layer], n_cells, evaluable[layer], ci)}
    scr_out = {}
    for f, p in scr_point.items():
        if not p["n_cells"]:
            continue
        defined = bool(np.asarray(p["eligible"]).reshape(-1)[0])
        scr_out[f] = {"scr": _scalar(p["scr"]) if defined else None,
                      "status": "defined" if defined else "SCR undefined (mean BA loss < 0.05)",
                      "numerator_sum_calibration_loss": _scalar(p["numerator"]),
                      "denominator_sum_ba_loss": _scalar(p["denominator"]),
                      "sum_ranking_loss": _scalar(p["sum_ranking_loss"]),
                      "mean_ba_loss": _scalar(p["mean_ba_loss"]), "cells": p["n_cells"],
                      "above_one_explained": (_scalar(p["sum_ranking_loss"]) < 0) if defined else None,
                      "interval": interval(boot_scr[f]["scr"], boot_scr[f]["eligible"], level),
                      "role": "QR2 criterion" if f in QR2_FAMILIES else "descriptive"}
    result["overall"]["qr2"] = {"scr": scr_out,
                                "verdict": qr2_verdict({f: scr_out.get(f, {}).get("scr") for f in QR2_FAMILIES})}
    result["overall"]["qr1_secondary_au_pro"] = _au_pro_secondary(
        objects, points, ({"rho": au_rho, "valid": au_ok} if with_au else None), level)
    return result


def _take(rep: dict, i: int) -> dict:
    """Replicate i of a batch, keeping a leading axis of length 1."""
    out = {"seed_mean": {k: v[i:i + 1] for k, v in rep["seed_mean"].items() if k != "drift"},
           "rho_cells": {k: v[i:i + 1] for k, v in rep["rho_cells"].items()}}
    if "au_pro_rho_cells" in rep:
        out["au_pro_rho_cells"] = {k: v[i:i + 1] for k, v in rep["au_pro_rho_cells"].items()}
        out["au_pro_valid"] = rep["au_pro_valid"][i:i + 1]
    return out


def _per_seed_rho(objects, points, layer) -> list:
    """QR1 statistic computed seed by seed (spread only, D3)."""
    out = []
    for si in range(len(objects[0].seeds)):
        cells = []
        for o, p in zip(objects, points):
            drift = p["drift"][layer][0, :, si]
            drop = p["auroc_drop"][0, :, si]
            cells += [float(spearman_last_axis(drift[idx], drop[idx])) for _, idx in _cells(o)]
        v = np.asarray(cells)
        out.append(float(np.nanmean(v)) if np.isfinite(v).any() else None)
    return out


def _object_point(obj: ObjectResults, p: dict, layers) -> dict:
    """Per-object point estimates, reference baseline, descriptive flags and per-condition rows."""
    k_ref = 0
    n_normal = int((~obj.labels).sum())
    reference = []
    for si, seed in enumerate(obj.seeds):
        op = operating_point(obj.labels, obj.scores[:, k_ref, si], obj.thresholds[si])
        reference.append({"seed": seed, "threshold": float(obj.thresholds[si]), "fpr": op["fpr"],
                          "recall": op["recall"], "ba_source": op["balanced_accuracy"],
                          "reference_calibration_loss": float(p["ba_oracle"][0, 0, si] - op["balanced_accuracy"]),
                          "fpr_reliability": fpr_reliability(op["fp"], n_normal, 0.10)})
    rows = []
    for k, (family, lvl) in enumerate(obj.conditions):
        fpr = [operating_point(obj.labels, obj.scores[:, k, si], obj.thresholds[si])["fpr"]
               for si in range(len(obj.seeds))]
        ref_fpr = float(np.mean([r["fpr"] for r in reference]))
        drop = float(p["seed_mean"]["auroc_drop"][0, k])
        row = {"family": family, "level": lvl,
               "role": "reference" if k == 0 else ("test family" if family in shifts.LIGHTING_FAMILIES else "limit family"),
               "auroc_seed_mean": float(p["auroc"][0, k].mean()), "auroc_drop_seed_mean": drop,
               "ranking_loss": float(p["seed_mean"]["ranking_loss"][0, k]),
               "calibration_loss": float(p["seed_mean"]["calibration_loss"][0, k]),
               "ba_loss": float(p["seed_mean"]["ba_loss"][0, k]),
               "fpr_source_seed_mean": float(np.mean(fpr)),
               "drift_seed_mean": {layer: float(p["seed_mean"]["drift"][layer][0, k]) for layer in layers},
               "flag_auroc_drop_ge_3_points": k > 0 and drop >= AUROC_DROP_FLAG,
               "flag_fpr_doubled": (k > 0 and float(np.mean(fpr)) >= FPR_RATIO_FLAG * ref_fpr) if ref_fpr > 0 else None,
               "au_pro_030_seed_mean": (float(np.mean(obj.au_pro[k])) if obj.au_pro is not None
                                        and np.isfinite(obj.au_pro[k]).all() else None),
               "per_seed": {"auroc": p["auroc"][0, k].tolist(),
                            "drift": {layer: p["drift"][layer][0, k].tolist() for layer in layers}}}
        rows.append(row)
    qr1 = {}
    for layer in layers:
        cells = p["rho_cells"][layer][0]
        qr1[layer] = {"rho_by_level": {lvl: (float(v) if np.isfinite(v) else None)
                                       for (lvl, _), v in zip(_cells(obj), cells)},
                      "mean_rho": float(np.nanmean(cells)) if np.isfinite(cells).any() else None}
    scr = {}
    for f in QR2_FAMILIES:
        one = scr_from_cells([p], [obj], f)
        if one["n_cells"]:
            ok = bool(one["eligible"][0])
            scr[f] = {"scr": float(one["scr"][0]) if ok else None,
                      "numerator_sum_calibration_loss": float(one["numerator"][0]),
                      "denominator_sum_ba_loss": float(one["denominator"][0]),
                      "mean_ba_loss": float(one["mean_ba_loss"][0])}
    out = {"reference_baseline": reference, "conditions": rows, "qr1": qr1, "qr2": {"scr": scr},
            "families": list(_families(obj)), "test_normals": n_normal,
            "test_anomalies": int(obj.labels.sum())}
    if obj.au_pro is not None:
        drop = (obj.au_pro[:1, :] - obj.au_pro).mean(-1)
        sec = {}
        for layer in layers:
            drift = p["seed_mean"]["drift"][layer][0]
            cells = [float(spearman_last_axis(drift[idx], drop[idx])) for _, idx in _cells(obj)]
            finite = [v for v in cells if np.isfinite(v)]
            sec[layer] = {"rho_by_level": {lvl: (v if np.isfinite(v) else None) for (lvl, _), v in zip(_cells(obj), cells)},
                          "mean_rho": float(np.mean(finite)) if finite else None}
        out["qr1_secondary_au_pro"] = sec
    return out


_NO_AU_INTERVAL = {"status": "NOT AVAILABLE", "reason": "no per-image AU-PRO counts (pixel metrics not computed)"}


def _au_pro_secondary(objects, points, boot, level) -> dict:
    """QR1 secondary outcome (D7): AU-PRO at 0.30 drop instead of the AUROC drop, its own conclusion.

    Point estimate from the exact AU-PRO values. Interval from the paired image bootstrap (boot). No
    inferential verdict without an interval; the point estimate is then reported as descriptive only.
    """
    if any(o.au_pro is None for o in objects):
        return {"status": "NOT RUN", "reason": "AU-PRO not computed"}
    layers = list(objects[0].pool_sums)
    out = {"nature": EXPLORATORY, "fpr_limit": ap.FPR_LIMIT,
           "point_estimate": "exact metrics.au_pro", "never_merged_with": "QR1 primary (AUROC) verdict (D7)"}
    if boot is not None:
        diffs = np.concatenate([np.abs(p["au_pro"][0] - o.au_pro).ravel() for o, p in zip(objects, points)])
        finite = diffs[np.isfinite(diffs)]
        out["grid_vs_exact_max_abs_difference"] = float(finite.max()) if finite.size else None
    for layer in layers:
        cells = []
        for o, p in zip(objects, points):
            drop = (o.au_pro[:1, :] - o.au_pro).mean(-1)
            drift = p["seed_mean"]["drift"][layer][0]
            cells += [float(spearman_last_axis(drift[idx], drop[idx])) for _, idx in _cells(o)]
        v = np.asarray(cells)
        mean = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
        entry = {"mean_rho": mean if np.isfinite(mean) else None, "cells": len(v),
                 "evaluable_cells": int(np.isfinite(v).sum())}
        ci = interval(boot["rho"][layer], boot["valid"], level) if boot is not None else None
        entry["interval"] = ci if ci is not None else _NO_AU_INTERVAL
        if ci is not None and ci["valid_replicates"] > 0:
            entry["verdict"] = qr1_verdict(mean, len(v), int(np.isfinite(v).sum()), ci)
        else:
            entry["verdict"] = None
            entry["verdict_withheld"] = "no inferential AU-PRO verdict: confidence interval unavailable"
        out[layer] = entry
    return out
