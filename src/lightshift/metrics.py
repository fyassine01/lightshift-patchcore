"""Image and pixel metrics, bootstrap over categories, Holm correction.

Specification: docs/chunk02.md (AUROC per lighting), docs/chunk03.md (balanced-accuracy losses,
drift index), docs/chunk05.md (FPR + recall first, AP with defect rate, AU-PRO at 0.30 and 0.05,
bootstrap over categories, Holm), docs/chunk07.md (edge cases).

Convention: label 1 = defect = positive class; a higher score means more anomalous.
No function here chooses an operating threshold, except `oracle_threshold`, which uses test
labels and is a DIAGNOSTIC tool only (docs/chunk03.md), never a method.
"""
from __future__ import annotations

import math
import warnings
from contextlib import contextmanager

import numpy as np
from scipy.ndimage import label as connected_components
from scipy.stats import beta, norm, rankdata
from sklearn.metrics import average_precision_score


def _labels_scores(labels, scores):
    y = np.asarray(labels).astype(bool).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    if y.shape != s.shape:
        raise ValueError("labels and scores have different lengths")
    if not np.isfinite(s).all():
        raise ValueError("scores must be finite")
    if y.all() or not y.any():
        raise ValueError("both classes are needed (one normal and one defective image at least)")
    return y, s


# ---------------------------------------------------------------- ranking (threshold-free)
def auroc(labels, scores) -> float:
    """Image AUROC = P(defect score > normal score) + 0.5 P(tie), by mid-ranks (Mann-Whitney).

    Compute it for ONE lighting condition at a time: mixing lightings lets a pure score shift lower
    the AUROC (docs/chunk02.md, claim 5).
    """
    y, s = _labels_scores(labels, scores)
    ranks = rankdata(s)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(labels, scores) -> dict:
    """AP with the defect rate, which is the AP of a random detector (docs/chunk05.md)."""
    y, s = _labels_scores(labels, scores)
    return {"ap": float(average_precision_score(y, s)), "defect_rate": float(y.mean())}


# ---------------------------------------------------------------- operating point (threshold given)
def operating_point(labels, scores, threshold: float) -> dict:
    """Metrics at a GIVEN threshold, decision `score > threshold`.

    Primary: fpr and recall. Secondary: precision, f1, balanced_accuracy (docs/chunk05.md).
    """
    y, s = _labels_scores(labels, scores)
    alarm = s > threshold
    tp, fp = int((alarm & y).sum()), int((alarm & ~y).sum())
    fn, tn = int((~alarm & y).sum()), int((~alarm & ~y).sum())
    fpr, recall = fp / (fp + tn), tp / (tp + fn)
    precision = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return dict(
        threshold=float(threshold),
        fpr=fpr,
        recall=recall,
        precision=precision,
        f1=f1,
        balanced_accuracy=(recall + 1 - fpr) / 2,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        defect_rate=float(y.mean()),
    )


def oracle_threshold(labels, scores) -> float:
    """DIAGNOSTIC ONLY: threshold that maximises balanced accuracy, chosen WITH the test labels."""
    y, s = _labels_scores(labels, scores)
    candidates = np.unique(np.r_[s, s.min() - 1.0])
    best = max(candidates, key=lambda t: (operating_point(y, s, t)["balanced_accuracy"], -t))
    return float(best)


def ranking_calibration_losses(ref_labels, ref_scores, shift_labels, shift_scores, source_threshold: float) -> dict:
    """Split the balanced-accuracy loss under a shift into ranking and calibration parts (docs/chunk03.md).

    calibration loss = BA(shifted, oracle threshold) - BA(shifted, source threshold)
    ranking loss     = BA(reference, oracle threshold) - BA(shifted, oracle threshold)
    """
    ba = lambda y, s, t: operating_point(y, s, t)["balanced_accuracy"]  # noqa: E731
    ba_ref_oracle = ba(ref_labels, ref_scores, oracle_threshold(ref_labels, ref_scores))
    ba_shift_oracle = ba(shift_labels, shift_scores, oracle_threshold(shift_labels, shift_scores))
    ba_shift_source = ba(shift_labels, shift_scores, source_threshold)
    return dict(
        ba_reference_oracle=ba_ref_oracle,
        ba_shifted_oracle=ba_shift_oracle,
        ba_shifted_source=ba_shift_source,
        ranking_loss=ba_ref_oracle - ba_shift_oracle,
        calibration_loss=ba_shift_oracle - ba_shift_source,
    )


# ---------------------------------------------------------------- pixel level
def _pro_curve(masks, maps):
    """FPR over normal pixels and mean per-region overlap (PRO), one point per distinct threshold.

    Regions are 8-connected components of each mask. Each region weighs the same, whatever its
    size (Bergmann et al., IJCV 2021). Computed as a weighted ROC: weight 1 for normal pixels,
    1/|region| for defect pixels, normalised by the number of regions.
    """
    masks = [np.asarray(m).astype(bool) for m in masks]
    maps = [np.asarray(a, dtype=float) for a in maps]
    if len(masks) != len(maps) or any(m.shape != a.shape for m, a in zip(masks, maps)):
        raise ValueError("each mask needs an anomaly map of the same shape")
    weights = []
    for m in masks:
        comp, _ = connected_components(m, structure=np.ones((3, 3)))
        sizes = np.bincount(comp.ravel())
        weights.append(np.where(m, 1.0 / np.maximum(sizes[comp], 1), 0.0))
    y = np.concatenate([m.ravel() for m in masks])
    s = np.concatenate([a.ravel() for a in maps])
    w = np.concatenate([x.ravel() for x in weights])
    if not y.any() or y.all():
        raise ValueError("AU-PRO needs defect and normal pixels")
    if not np.isfinite(s).all():
        raise ValueError("anomaly maps must be finite")
    order = np.argsort(-s, kind="mergesort")
    s, y, w = s[order], y[order], w[order]
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]  # last index of each distinct value
    fp = np.cumsum(~y)[last] / (~y).sum()
    pro = np.cumsum(w)[last] / w.sum()
    return np.r_[0.0, fp], np.r_[0.0, pro]


def au_pro(masks, maps, fpr_limit: float = 0.30) -> float:
    """Area under the PRO curve up to `fpr_limit`, divided by `fpr_limit` (1.0 = perfect).

    MVTec AD uses 0.30, MVTec AD 2 uses 0.05: report both, never compare them (docs/chunk05.md).
    """
    if not 0 < fpr_limit <= 1:
        raise ValueError("fpr_limit must be in (0, 1]")
    fpr, pro = _pro_curve(masks, maps)
    i = int(np.searchsorted(fpr, fpr_limit, side="right"))  # first point strictly beyond the limit
    x, z = fpr[:i], pro[:i]
    if i < len(fpr) and x[-1] < fpr_limit:
        t = (fpr_limit - fpr[i - 1]) / (fpr[i] - fpr[i - 1])
        x, z = np.r_[x, fpr_limit], np.r_[z, pro[i - 1] + t * (pro[i] - pro[i - 1])]
    return float(np.trapezoid(z, x) / fpr_limit)


def pixel_auroc(masks, maps) -> float:
    """Pixel AUROC, indicative only: about 2.7 % of MVTec AD test pixels are defective."""
    y = np.concatenate([np.asarray(m).astype(bool).ravel() for m in masks])
    s = np.concatenate([np.asarray(a, dtype=float).ravel() for a in maps])
    return auroc(y, s)


def pixel_metrics(masks, maps):
    """v1 interface: (pixel AUROC, AU-PRO at FPR 0.30)."""
    return pixel_auroc(masks, maps), au_pro(masks, maps, 0.30)


# ---------------------------------------------------------------- drift index
def channel_drift(target_mean, source_mean, source_std, eps: float = 1e-6) -> float:
    """Mean over channels of |mu_target - mu_source| / sigma_source (docs/chunk03.md, QR1)."""
    t, m, sd = (np.asarray(v, dtype=float) for v in (target_mean, source_mean, source_std))
    keep = sd > eps
    if not keep.any():
        raise ValueError("every source channel has zero variance")
    return float(np.mean(np.abs(t[keep] - m[keep]) / sd[keep]))


# ---------------------------------------------------------------- statistics
def bootstrap_ci(values, n_boot: int = 10_000, level: float = 0.95, seed: int = 0) -> dict:
    """Percentile bootstrap of the MEAN, resampling the given units (categories for overall results)."""
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or len(v) < 2 or not np.isfinite(v).all():
        raise ValueError("need at least two finite values (one per category)")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(1)
    a = (1 - level) / 2
    return dict(mean=float(v.mean()), low=float(np.quantile(means, a)), high=float(np.quantile(means, 1 - a)),
                n_units=len(v), n_boot=n_boot, level=level)


def binomial_ci(k: int, m: int, level: float = 0.95) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson interval for a rate k/m."""
    if not 0 <= k <= m or m < 1:
        raise ValueError("need 0 <= k <= m and m >= 1")
    a = 1 - level
    low = 0.0 if k == 0 else float(beta.ppf(a / 2, k, m - k + 1))
    high = 1.0 if k == m else float(beta.ppf(1 - a / 2, k + 1, m - k))
    return low, high


def fpr_upper_bound(fp: int, m: int, level: float = 0.95) -> float:
    """One-sided exact upper bound on the FPR (with fp = 0: 1 - (1 - level)^(1/m), docs/chunk04.md)."""
    if not 0 <= fp <= m or m < 1:
        raise ValueError("need 0 <= fp <= m and m >= 1")
    return 1.0 if fp == m else float(beta.ppf(level, fp + 1, m - fp))


def min_units_for_margin(alpha: float, margin: float, level: float = 0.95) -> int:
    """Independent normal units needed so that a 95 % interval around FPR = alpha has half-width <= margin."""
    z = float(norm.ppf(1 - (1 - level) / 2))
    return math.ceil(z * z * alpha * (1 - alpha) / margin**2 - 1e-9)


def fpr_reliability(fp: int, n_normal_units: int, alpha: float, margin: float = 0.02, level: float = 0.95) -> dict:
    """FPR with its exact interval, and an explicit LOW-SAMPLE flag.

    `n_normal_units` counts INDEPENDENT normal units (specimens or scenes), not images: several
    images of one specimen are not independent. The flag is raised when there are too few units to
    tell the FPR apart from alpha + margin (half-width of the 95 % interval at FPR = alpha > margin).
    A flagged result is reported, marked "indicative", and never used to claim FPR control.
    """
    low, high = binomial_ci(fp, n_normal_units, level)
    needed = min_units_for_margin(alpha, margin, level)
    return dict(
        fpr=fp / n_normal_units,
        ci_low=low,
        ci_high=high,
        upper_bound=fpr_upper_bound(fp, n_normal_units, level),
        n_normal_units=n_normal_units,
        min_units_for_margin=needed,
        low_sample=n_normal_units < needed,
    )


@contextmanager
def _quiet():
    """Undefined resamples (empty class) give NaN; silence numpy's warnings for them only."""
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def _percentile_interval(values, level):
    v = np.asarray(values, dtype=float)
    valid = v[np.isfinite(v)]
    if len(valid) == 0:
        raise ValueError("no valid bootstrap resample")
    a = (1 - level) / 2
    return float(np.quantile(valid, a)), float(np.quantile(valid, 1 - a)), int(len(v) - len(valid))


def cluster_bootstrap_ci(statistic, clusters, n_boot: int = 10_000, level: float = 0.95, seed: int = 0, **arrays) -> dict:
    """Bootstrap that resamples whole CLUSTERS (specimens), keeping all their images together.

    `statistic(**arrays)` returns a number; `arrays` are per-image arrays aligned with `clusters`.
    Use it for per-category results when one specimen gives several images (views, lightings):
    resampling images would treat correlated images as independent and give intervals too narrow.
    Resamples where the statistic is undefined (e.g. no normal image drawn) are dropped and counted.
    """
    clusters = np.asarray(clusters)
    data = {k: np.asarray(v) for k, v in arrays.items()}
    if any(len(v) != len(clusters) for v in data.values()):
        raise ValueError("every array must be aligned with `clusters`")
    ids, inverse = np.unique(clusters, return_inverse=True)
    if len(ids) < 2:
        raise ValueError("need at least two clusters")
    members = [np.flatnonzero(inverse == i) for i in range(len(ids))]
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])
        with _quiet():
            stats.append(statistic(**{k: v[idx] for k, v in data.items()}))
    low, high, dropped = _percentile_interval(stats, level)
    return dict(estimate=float(statistic(**data)), low=low, high=high, n_clusters=len(ids), n_images=len(clusters),
                n_boot=n_boot, dropped_resamples=dropped, level=level)


def two_stage_bootstrap_ci(statistic, categories: dict, n_boot: int = 10_000, level: float = 0.95, seed: int = 0) -> dict:
    """Mean over categories of a per-category statistic, resampling categories, then specimens inside each.

    `categories` maps a category to {"clusters": [...], <array name>: [...], ...}. This is the
    interval used for overall results: it accounts for the variability between categories and for
    the dependence between images of one specimen.
    """
    prepared = []
    for name, d in categories.items():
        clusters = np.asarray(d["clusters"])
        arrays = {k: np.asarray(v) for k, v in d.items() if k != "clusters"}
        ids, inverse = np.unique(clusters, return_inverse=True)
        prepared.append((arrays, [np.flatnonzero(inverse == i) for i in range(len(ids))]))
    if len(prepared) < 2:
        raise ValueError("need at least two categories")
    rng = np.random.default_rng(seed)
    estimate = float(np.mean([statistic(**a) for a, _ in prepared]))
    stats = []
    for _ in range(n_boot):
        values = []
        for c in rng.integers(0, len(prepared), len(prepared)):
            arrays, members = prepared[c]
            idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
            with _quiet():
                values.append(statistic(**{k: v[idx] for k, v in arrays.items()}))
        stats.append(np.mean(values))
    low, high, dropped = _percentile_interval(stats, level)
    return dict(estimate=estimate, low=low, high=high, n_categories=len(prepared), n_boot=n_boot,
                dropped_resamples=dropped, level=level)


def holm(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (step-down, monotone, capped at 1)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    return out
