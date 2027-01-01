"""B3: conformal threshold calibration on target normal images, with diagnostics.

The threshold itself is lightshift.conformal.conformal_threshold (frozen protocol P1, P2, P19):
the k-th SMALLEST of n calibration scores, k = ceil((n + 1)(1 - alpha)); defect iff score > threshold;
fewer than ceil(1/alpha) - 1 scores raise InsufficientCalibrationError. This module adds:

* refusal of calibration images that were used for the bank, the B2 correction or the source
  threshold (exchangeability is broken by reuse, docs/chunk02.md), via splits.LeakageError;
* the distribution of the realised FPR over calibration draws: for continuous scores it is
  Beta(n + 1 - k, k), mean (n + 1 - k)/(n + 1) (docs/chunk02.md, last column of the FPR table);
* coverage diagnostics on normal test scores (empirical FPR with its exact interval and the
  LOW SAMPLE flag of protocol P20, lightshift.metrics.fpr_reliability);
* an explicit exchangeability record and a score-drift alarm (Mann-Whitney, docs/chunk07.md)
  that asks for a human check and never recalibrates by itself.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import numpy as np
from scipy.stats import beta, mannwhitneyu

from lightshift import conformal
from lightshift.metrics import fpr_reliability
from lightshift.splits import LeakageError

EXCHANGEABILITY_ASSUMPTIONS = (
    "Calibration and future normal test images are exchangeable: same product, same lighting, "
    "same acquisition process, drawn without selection on their scores.",
    "Calibration images were checked by a person and are all normal (docs/chunk07.md, rule 3).",
    "Calibration images are disjoint from the images used for the bank, the B2 correction and the "
    "source threshold (enforced here).",
    "The guarantee is marginal: E[FPR] <= alpha on average over calibration draws, not for one draw; "
    "it does not cover lighting that keeps drifting after calibration (docs/PROTOCOL.md 2.1).",
    "The guarantee covers the image-level decision only; heat maps are indicative.",
)
DRIFT_ALARM_LEVEL = 0.01


@dataclass(frozen=True)
class ConformalCalibration:
    alpha: float
    n: int
    k: int
    threshold: float
    scores: tuple
    image_ids: tuple
    expected_fpr: float
    fpr_p05: float
    fpr_p95: float
    tolerance_threshold: float | None
    tolerance_delta: float
    excluded_ids: dict = field(default_factory=dict)
    created_at: str = ""
    assumptions: tuple = EXCHANGEABILITY_ASSUMPTIONS

    def p_value(self, score: float) -> float:
        return conformal.p_value(score, self.scores)

    def decide(self, scores) -> np.ndarray:
        return conformal.is_defect(scores, self.threshold)

    def record(self) -> dict:
        out = asdict(self)
        out["scores"] = list(self.scores)
        out["image_ids"] = list(self.image_ids)
        out["assumptions"] = list(self.assumptions)
        out["excluded_ids"] = {k: len(v) for k, v in self.excluded_ids.items()}
        return out


def fpr_distribution(n: int, alpha: float) -> dict:
    """Realised FPR of the conformal threshold over calibration draws (continuous scores)."""
    k = conformal.conformal_rank(n, alpha)
    if k > n:
        raise conformal.InsufficientCalibrationError(n, alpha, conformal.min_calibration_size(alpha))
    a, b = n + 1 - k, k
    return {"n": n, "k": k, "beta_a": a, "beta_b": b, "mean": a / (n + 1),
            "p05": float(beta.ppf(0.05, a, b)), "p95": float(beta.ppf(0.95, a, b))}


def check_disjoint_ids(calibration_ids, **other_groups) -> None:
    ids = [str(i) for i in calibration_ids]
    if len(set(ids)) != len(ids):
        raise LeakageError("duplicate calibration image ids")
    for name, group in other_groups.items():
        shared = set(ids) & {str(i) for i in group}
        if shared:
            raise LeakageError(f"{len(shared)} calibration image(s) also in {name}, e.g. {sorted(shared)[0]!r}")


def calibrate(scores, image_ids, alpha: float, *, correction_ids=(), bank_ids=(), source_calibration_ids=(),
              tolerance_delta: float = 0.05) -> ConformalCalibration:
    """Conformal threshold on n target normal scores (computed AFTER the B2 alignment, if any)."""
    s = np.asarray(scores, dtype=float)
    ids = tuple(map(str, image_ids))
    if len(ids) != len(s):
        raise ValueError(f"{len(ids)} image ids for {len(s)} scores")
    check_disjoint_ids(ids, correction=correction_ids, bank=bank_ids, source_calibration=source_calibration_ids)
    threshold = conformal.conformal_threshold(s, alpha)
    dist = fpr_distribution(len(s), alpha)
    try:
        tol = conformal.tolerance_threshold(s, alpha, tolerance_delta)
    except conformal.InsufficientCalibrationError:
        tol = None
    order = np.argsort(s, kind="stable")
    return ConformalCalibration(
        alpha=float(alpha), n=len(s), k=dist["k"], threshold=threshold,
        scores=tuple(float(v) for v in s[order]), image_ids=tuple(ids[i] for i in order),
        expected_fpr=dist["mean"], fpr_p05=dist["p05"], fpr_p95=dist["p95"],
        tolerance_threshold=tol, tolerance_delta=tolerance_delta,
        excluded_ids={"correction": tuple(map(str, correction_ids)), "bank": tuple(map(str, bank_ids)),
                      "source_calibration": tuple(map(str, source_calibration_ids))},
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def coverage_diagnostics(calibration: ConformalCalibration, normal_scores, n_normal_units: int | None = None,
                         defect_scores=None, margin: float = 0.02) -> dict:
    """Empirical FPR (and recall) of a calibrated threshold on held-out test scores.

    ``n_normal_units`` is the number of independent normal units (protocol P20); it defaults to the
    number of normal scores, which is right only when every image is its own unit.
    """
    normal = np.asarray(normal_scores, dtype=float)
    if normal.ndim != 1 or len(normal) == 0:
        raise ValueError("need normal test scores")
    fp = int(calibration.decide(normal).sum())
    units = len(normal) if n_normal_units is None else int(n_normal_units)
    out = {"alpha": calibration.alpha, "threshold": calibration.threshold, "n_calibration": calibration.n,
           "expected_fpr": calibration.expected_fpr, "fpr_draw_p05": calibration.fpr_p05,
           "fpr_draw_p95": calibration.fpr_p95, "normal_test_images": len(normal), "false_positives": fp,
           "empirical_fpr": fp / len(normal),
           "reliability": fpr_reliability(fp, units, calibration.alpha, margin) if units == len(normal) else
           {"note": "computed per unit by the caller"}}
    if defect_scores is not None:
        d = np.asarray(defect_scores, dtype=float)
        out["defect_test_images"] = len(d)
        out["recall"] = float(calibration.decide(d).mean()) if len(d) else None
    return out


def simulate_coverage(n: int, alpha: float, draws: int = 2000, test_size: int = 2000, seed: int = 0,
                      sampler=None) -> dict:
    """Monte Carlo check of the marginal guarantee on exchangeable simulated scores."""
    rng = np.random.default_rng(seed)
    sampler = sampler or (lambda r, size: r.lognormal(0.0, 0.5, size))
    fprs = np.empty(draws)
    for i in range(draws):
        t = conformal.conformal_threshold(sampler(rng, n), alpha)
        fprs[i] = float((sampler(rng, test_size) > t).mean())
    return {"n": n, "alpha": alpha, "draws": draws, "mean_fpr": float(fprs.mean()),
            "p05": float(np.quantile(fprs, 0.05)), "p95": float(np.quantile(fprs, 0.95)),
            "share_draws_above_alpha": float((fprs > alpha).mean())}


def drift_alarm(calibration_scores, recent_scores, level: float = DRIFT_ALARM_LEVEL, min_recent: int = 20) -> dict:
    """Two-sided Mann-Whitney test between calibration scores and the latest scores (docs/chunk07.md).

    A rise in real defects also raises this alarm, so it asks for a human check and never recalibrates.
    """
    cal = np.asarray(calibration_scores, dtype=float)
    recent = np.asarray(recent_scores, dtype=float)
    if len(recent) < min_recent:
        return {"status": "insufficient data", "recent": int(len(recent)), "min_recent": min_recent, "alarm": False}
    stat = mannwhitneyu(recent, cal, alternative="two-sided")
    alarm = bool(stat.pvalue < level)
    return {"status": "alarm" if alarm else "ok", "alarm": alarm, "p_value": float(stat.pvalue), "level": level,
            "recent": int(len(recent)), "calibration": int(len(cal)),
            "median_shift": float(np.median(recent) - np.median(cal)),
            "action": "human check required; no automatic recalibration" if alarm else "none"}
