"""Secondary metrics of protocol P10 for the study records: AP with the defect rate, F1, AU-PRO at 0.30 and 0.05.

The formulas are those of ``lightshift.metrics``, which is not changed. This module adds strict input checks, and
an explicit answer when a metric is undefined: value ``None`` with a reason, never NaN, 0 or 1 by convention.
Invalid input (wrong type, shape, label or non-finite score) is an error, not an undefined metric.
Definitions and rules: docs/METRICS.md.

Positive class: defect = 1. A higher score is more anomalous. The decision is ``score > threshold``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from lightshift import metrics
from lightshift.splits import LeakageError

AU_PRO_LIMITS = {"au_pro_030": 0.30, "au_pro_005": 0.05}
KEYS = ("ap", "defect_rate", "f1", *AU_PRO_LIMITS)
# Every threshold rule F1 may use. None of them sees a test image or a test label.
THRESHOLD_RULES = {
    "source-conformal": "conformal threshold on source-calibration normal images (reference lighting)",
    "target-conformal": "conformal threshold on target-calibration normal images (B3)",
    "target-tolerance": "tolerance limit on target-calibration normal images (B3-tol, protocol P19)",
    "target-mean3std": "mean + 3 standard deviations of target-calibration normal scores (T4)",
}
NO_DEFECT = "no defective image in the test set"
NO_NORMAL = "no normal image in the test set"


@dataclass(frozen=True)
class FittedThreshold:
    """A decision threshold with its origin: the rule and the calibration images that gave it."""

    value: float
    rule: str
    calibration_ids: tuple

    def __post_init__(self):
        if self.rule not in THRESHOLD_RULES:
            raise ValueError(f"unknown threshold rule {self.rule!r}; expected one of {tuple(THRESHOLD_RULES)}")
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float, np.integer, np.floating)) \
                or not math.isfinite(self.value):
            raise ValueError("the threshold must be a finite number")
        if isinstance(self.calibration_ids, str) or not len(self.calibration_ids):
            raise ValueError("the threshold must name its calibration images")
        object.__setattr__(self, "calibration_ids", tuple(map(str, self.calibration_ids)))


def _binary(values, name: str) -> np.ndarray:
    a = np.asarray(values)
    if a.dtype.kind not in "biuf" or not np.isin(a, (0, 1)).all():
        raise ValueError(f"{name} must contain only 0 and 1 (1 = defect)")
    return a.astype(bool)


def _image_inputs(labels, scores):
    y, s = _binary(labels, "labels"), np.asarray(scores)
    if y.ndim != 1 or s.ndim != 1 or len(y) != len(s) or not len(y):
        raise ValueError("labels and scores must be non-empty one-dimensional arrays of the same length")
    if s.dtype.kind not in "iuf" or not np.isfinite(s).all():
        raise ValueError("scores must be finite numbers")
    return y, s.astype(float)


def average_precision(labels, scores) -> dict:
    """Image AP (defect = positive) and the defect rate of the same test set, which a random detector reaches.

    AP depends on the defect rate: compare two APs only at the same defect rate. Undefined with one class:
    with no defect recall does not exist, and with no normal image AP is 1 whatever the scores.
    """
    y, s = _image_inputs(labels, scores)
    rate = float(y.mean())
    if not y.any():
        return {"value": None, "defect_rate": rate, "reason": f"{NO_DEFECT}: recall is undefined"}
    if y.all():
        return {"value": None, "defect_rate": rate, "reason": f"{NO_NORMAL}: AP is 1 whatever the scores"}
    return {"value": metrics.average_precision(y, s)["ap"], "defect_rate": rate, "reason": ""}


def f1(labels, scores, threshold: FittedThreshold, test_ids) -> dict:
    """F1 = 2 TP / (2 TP + FP + FN) at a threshold fitted BEFORE the test, on other images.

    Takes a ``FittedThreshold``, never a bare number, and refuses a threshold calibrated on a test image.
    Defined as soon as one defective image exists: 0 if none is detected. Without any, recall is undefined.
    """
    if not isinstance(threshold, FittedThreshold):
        raise TypeError("F1 needs a FittedThreshold (value, rule and calibration images), not a bare number")
    y, s = _image_inputs(labels, scores)
    ids = list(map(str, test_ids))
    if len(ids) != len(y) or len(set(ids)) != len(ids):
        raise ValueError("one distinct test ID per score is needed")
    shared = set(ids) & set(threshold.calibration_ids)
    if shared:
        raise LeakageError(f"the F1 threshold was calibrated on {len(shared)} test image(s), e.g. {sorted(shared)[0]!r}")
    if not y.any():
        return {"value": None, "reason": f"{NO_DEFECT}: recall is undefined"}
    alarm = s > threshold.value
    tp, fp, fn = int((alarm & y).sum()), int((alarm & ~y).sum()), int((~alarm & y).sum())
    return {"value": 2 * tp / (2 * tp + fp + fn), "reason": ""}


def au_pro(masks, maps, fpr_limit: float) -> dict:
    """AU-PRO up to ``fpr_limit`` (0.30 or 0.05 only), divided by the limit. The two are not comparable.

    The FPR is counted on every normal pixel of every image given. Undefined without a defect pixel (no region)
    or without a normal pixel (no FPR).
    """
    if fpr_limit not in AU_PRO_LIMITS.values():
        raise ValueError(f"fpr_limit must be one of {sorted(AU_PRO_LIMITS.values())} (protocol P10)")
    masks, maps = [_binary(m, "masks") for m in masks], [np.asarray(a) for a in maps]
    if not masks or len(masks) != len(maps):
        raise ValueError("one anomaly map per mask is needed")
    for m, a in zip(masks, maps):
        if m.ndim != 2 or m.shape != a.shape or not m.size:
            raise ValueError("each mask needs a two-dimensional anomaly map of the same shape")
        if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
            raise ValueError("anomaly maps must contain finite numbers")
    if not any(m.any() for m in masks):
        return {"value": None, "reason": "no defect pixel: there is no region to overlap"}
    if all(m.all() for m in masks):
        return {"value": None, "reason": "no normal pixel: the pixel FPR is undefined"}
    return {"value": metrics.au_pro(masks, maps, fpr_limit), "reason": ""}


def report(labels, scores, threshold: FittedThreshold, test_ids, masks=None, maps=None, pixel_reason: str = ""):
    """(values, undefined): every key of KEYS, ``None`` where undefined, and the reason of each ``None``.

    ``pixel_reason``: why pixel metrics do not apply (for example a shift that moves pixels); AU-PRO is then undefined.
    """
    ap = average_precision(labels, scores)
    out = {"ap": ap, "f1": f1(labels, scores, threshold, test_ids)}
    for name, limit in AU_PRO_LIMITS.items():
        if pixel_reason:
            out[name] = {"value": None, "reason": pixel_reason}
        else:
            if masks is None or maps is None or len(masks) != len(labels):
                raise ValueError("AU-PRO needs one mask and one map per test image, or a pixel_reason")
            out[name] = au_pro(masks, maps, limit)
    values = {k: r["value"] for k, r in out.items()} | {"defect_rate": ap["defect_rate"]}
    return values, {k: r["reason"] for k, r in out.items() if r["value"] is None}
