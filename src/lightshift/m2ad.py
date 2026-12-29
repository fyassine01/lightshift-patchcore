"""M2AD custom single-view cross-illumination protocol (protocol v2.2, [m2ad]).

Not the official M2AD-Invariant or M2AD-Synergy benchmark. Works on the
records of the official metadata (meta_unsupervised.json): img_path, view,
illumination, object_name, object_anomaly, image_anomaly, detectable.

Populations at the protocol view and ONE target illumination:
- test normals: normal specimens of the independent test group (FPR; unit = specimen);
- view_visible_defect_recall (primary): defective specimens with image_anomaly = 1;
- release_detectable_flag (secondary sensitivity analysis): the same with
  detectable = true. The released flag is not the paper's criterion;
- all_specimen_end_to_end_recall (system diagnostic): every defective test
  specimen; a defect invisible in the view (image_anomaly = 0) counts as a miss.
Invisible defects are never in the FPR population.
"""
from __future__ import annotations

import numpy as np

from lightshift.metrics import fpr_reliability
from lightshift.splits import specimen_feasibility

GROUP_ORDER = ("bank", "source_calibration", "target_pool", "test_normals")


def category_records(meta: dict, category: str) -> list[dict]:
    return list(meta["train"].get(category, [])) + list(meta["test"].get(category, []))


def specimens(records, anomalous: bool) -> list[str]:
    return sorted({r["object_name"] for r in records if bool(r["object_anomaly"]) == anomalous})


def assign_groups(normal_specimens, budget: int, seed: int, groups: dict) -> dict:
    """Disjoint specimen groups for one category, budget and split seed.

    Returns {"status": "RUN", groups...} or {"status": "NOT RUN (too few specimens)"}.
    """
    cell = specimen_feasibility(
        len(normal_specimens), budget, pool_extra=groups["target_pool_extra"],
        source_calibration_min=groups["source_calibration_min"],
        bank_min=groups["bank_min"], test_min=groups["test_normals_min"])
    if not cell["valid"]:
        return {"status": cell["status"], "cell": cell}
    order = np.random.default_rng(seed).permutation(sorted(normal_specimens)).tolist()
    sizes = [cell["bank"], cell["source_calibration"], cell["target_pool"], cell["test_normals"]]
    out, start = {"status": "RUN", "cell": cell}, 0
    for name, size in zip(GROUP_ORDER, sizes):
        out[name] = order[start:start + size]
        start += size
    return out


def populations(records, view: str, illumination: str, test_normals) -> dict:
    """Image paths of each population at (view, illumination)."""
    here = [r for r in records if r["view"] == view and r["illumination"] == illumination]
    test = set(test_normals)
    defective = [r for r in here if r["object_anomaly"] == 1]
    return {
        "test_normals": sorted(r["img_path"] for r in here if r["object_anomaly"] == 0 and r["object_name"] in test),
        "view_visible": sorted(r["img_path"] for r in defective if r["image_anomaly"] == 1),
        "release_detectable": sorted(r["img_path"] for r in defective
                                     if r["image_anomaly"] == 1 and r["detectable"] is True),
        "all_defective": sorted(r["img_path"] for r in defective),
        "invisible": sorted(r["img_path"] for r in defective if r["image_anomaly"] == 0),
    }


def evaluate(scores: dict, threshold: float, pops: dict, alpha: float) -> dict:
    """FPR with exact interval and LOW SAMPLE flag, and the three recalls.

    scores: img_path -> score; an image is flagged when score > threshold.
    """
    flagged = {p for p, s in scores.items() if s > threshold}
    missing = [p for k in ("test_normals", "all_defective") for p in pops[k] if p not in scores]
    if missing:
        raise KeyError(f"{len(missing)} images have no score, e.g. {missing[0]}")
    if set(pops["invisible"]) & set(pops["test_normals"]):
        raise ValueError("an invisible defect is in the FPR population")
    n_normal = len(pops["test_normals"])
    fp = sum(p in flagged for p in pops["test_normals"])

    def rate(paths):
        return sum(p in flagged for p in paths) / len(paths) if paths else None

    visible = set(pops["view_visible"])
    return {
        "fpr": fpr_reliability(fp, n_normal, alpha) if n_normal else None,
        "view_visible_defect_recall": rate(pops["view_visible"]),
        "release_detectable_flag": rate(pops["release_detectable"]),
        "all_specimen_end_to_end_recall": (sum(p in flagged and p in visible for p in pops["all_defective"])
                                           / len(pops["all_defective"])) if pops["all_defective"] else None,
        "counts": {k: len(v) for k, v in pops.items()},
        "fpr_control_claimed": False,
    }
