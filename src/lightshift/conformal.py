"""Split-conformal threshold (B3), conformal p-values and calibration-draw evaluation.

Specification: docs/chunk02.md (formula, minimum n), docs/chunk06.md (marginal guarantee),
docs/chunk07.md (reference code and tests), docs/chunk10.md (tolerance limit).

Every threshold of the project is computed here, from raw scores, without labels.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import beta

_EPS = 1e-9  # protects ceil() against float rounding, e.g. (9 + 1) * 0.9


class InsufficientCalibrationError(ValueError):
    """Raised when there are too few calibration scores for the requested alpha."""

    def __init__(self, n: int, alpha: float, minimum: int, kind: str = "conformal"):
        self.n, self.alpha, self.minimum, self.kind = n, alpha, minimum, kind
        super().__init__(f"{kind} threshold at alpha={alpha} needs at least {minimum} calibration images, got {n}")


def _check_alpha(alpha: float) -> None:
    if not (isinstance(alpha, (int, float)) and 0 < alpha < 1):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")


def _as_scores(scores) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or not np.isfinite(s).all():
        raise ValueError("scores must be a 1-D array of finite numbers")
    return s


def conformal_rank(n: int, alpha: float) -> int:
    """1-based rank k = ceil((n + 1)(1 - alpha)) of the conformal threshold among n sorted scores."""
    _check_alpha(alpha)
    return math.ceil((n + 1) * (1 - alpha) - _EPS)


def min_calibration_size(alpha: float) -> int:
    """Smallest n for which the conformal threshold is finite: ceil(1/alpha) - 1 (19 at 5 %, 9 at 10 %)."""
    _check_alpha(alpha)
    n = 1
    while conformal_rank(n, alpha) > n:
        n += 1
    return n


def conformal_threshold(scores, alpha: float) -> float:
    """k-th SMALLEST calibration score, k = ceil((n + 1)(1 - alpha)).

    Under exchangeability of calibration and test normal images, P(score_test > threshold) <= alpha,
    on average over calibration sets (Bates et al. 2023). Raises InsufficientCalibrationError below
    the minimum size instead of returning an infinite threshold.
    """
    s = np.sort(_as_scores(scores))
    n, k = len(s), conformal_rank(len(s), alpha)
    if k > n:
        raise InsufficientCalibrationError(n, alpha, min_calibration_size(alpha))
    return float(s[k - 1])


def p_value(score: float, scores) -> float:
    """Conformal p-value (1 + #{calibration scores >= score}) / (n + 1)."""
    s = _as_scores(scores)
    if not math.isfinite(score):
        raise ValueError("score must be finite")
    return (1 + int((s >= score).sum())) / (len(s) + 1)


def is_defect(score, threshold: float):
    """Decision rule: defect if the score is STRICTLY greater than the threshold."""
    return np.asarray(score) > threshold


def expected_fpr(n: int, alpha: float) -> float:
    """Exact marginal FPR of the conformal threshold for continuous scores: (n + 1 - k) / (n + 1)."""
    k = conformal_rank(n, alpha)
    if k > n:
        raise InsufficientCalibrationError(n, alpha, min_calibration_size(alpha))
    return (n + 1 - k) / (n + 1)


def _tolerance_rank(n: int, alpha: float, delta: float) -> int | None:
    # FPR of the k-th smallest score is distributed as Beta(n + 1 - k, k) for continuous scores.
    for k in range(1, n + 1):
        if beta.sf(alpha, n + 1 - k, k) <= delta + _EPS:
            return k
    return None


def min_tolerance_size(alpha: float, delta: float = 0.05) -> int:
    """Smallest n for which a tolerance limit exists: (1 - alpha)^n <= delta (29 at 10 %, 59 at 5 %)."""
    _check_alpha(alpha)
    _check_alpha(delta)
    return math.ceil(math.log(delta) / math.log(1 - alpha) - _EPS)


def tolerance_threshold(scores, alpha: float, delta: float = 0.05) -> float:
    """Threshold whose FPR is <= alpha with probability >= 1 - delta over the calibration draw.

    Stronger than the conformal (average) guarantee, needs more images (docs/chunk10.md).
    """
    _check_alpha(delta)
    s = np.sort(_as_scores(scores))
    k = _tolerance_rank(len(s), alpha, delta)
    if k is None:
        raise InsufficientCalibrationError(len(s), alpha, min_tolerance_size(alpha, delta), "tolerance")
    return float(s[k - 1])


@dataclass(frozen=True)
class DrawSummary:
    """FPR and recall at the calibrated threshold, over repeated calibration draws."""

    n_cal: int
    alpha: float
    draws: int
    fpr: np.ndarray
    recall: np.ndarray
    thresholds: np.ndarray

    def summary(self) -> dict:
        q = lambda x, p: float(np.quantile(x, p))  # noqa: E731
        return dict(
            n_cal=self.n_cal,
            alpha=self.alpha,
            draws=self.draws,
            fpr_mean=float(self.fpr.mean()),
            fpr_sd=float(self.fpr.std(ddof=1)) if self.draws > 1 else 0.0,
            fpr_p05=q(self.fpr, 0.05),
            fpr_p95=q(self.fpr, 0.95),
            share_draws_fpr_above_alpha=float((self.fpr > self.alpha).mean()),
            recall_mean=float(self.recall.mean()),
            recall_sd=float(self.recall.std(ddof=1)) if self.draws > 1 else 0.0,
            recall_p05=q(self.recall, 0.05),
            recall_p95=q(self.recall, 0.95),
        )


def calibration_draws(pool_scores, test_scores, test_labels, n_cal: int, alpha: float, draws: int = 200, seed: int = 0):
    """B3 alone: draw n_cal calibration images from a pool of normal scores, `draws` times.

    `pool_scores` are scores of normal target images that are disjoint from the test images.
    Labels are used only to MEASURE FPR and recall, never to set a threshold.
    """
    pool = _as_scores(pool_scores)
    test = _as_scores(test_scores)
    labels = np.asarray(test_labels, dtype=bool)
    if labels.shape != test.shape or labels.all() or not labels.any():
        raise ValueError("test labels must match the scores and contain both normal and defective images")
    if n_cal > len(pool):
        raise ValueError(f"pool has {len(pool)} scores, cannot draw {n_cal}")
    rng = np.random.default_rng(seed)
    thresholds = np.array(
        [conformal_threshold(pool[rng.choice(len(pool), n_cal, replace=False)], alpha) for _ in range(draws)]
    )
    alarms = test[None, :] > thresholds[:, None]
    fpr = alarms[:, ~labels].mean(1)
    recall = alarms[:, labels].mean(1)
    return DrawSummary(n_cal, alpha, draws, fpr, recall, thresholds)
