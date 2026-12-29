"""Image and pixel metrics, bootstrap over categories, Holm correction.

Specification: docs/chunk02.md (AUROC per lighting), docs/chunk03.md (balanced-accuracy losses,
drift index), docs/chunk05.md (FPR + recall first, AP with defect rate, AU-PRO at 0.30 and 0.05,
bootstrap over categories, Holm), docs/chunk07.md (edge cases).

Convention: label 1 = defect = positive class; a higher score means more anomalous.
No function here chooses an operating threshold, except `oracle_threshold`, which uses test
labels and is a DIAGNOSTIC tool only (docs/chunk03.md), never a method.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import label as connected_components
from scipy.stats import rankdata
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


def holm(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (step-down, monotone, capped at 1)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    return out
