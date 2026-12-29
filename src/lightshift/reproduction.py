"""Milestone 2 acceptance gate: compare measured image AUROC with the paper."""
import math
import tomllib
from pathlib import Path

REPRODUCTION_TOML = Path(__file__).resolve().parents[2] / "configs" / "reproduction.toml"


def load_reproduction(path=REPRODUCTION_TOML):
    with open(path, "rb") as handle:
        return tomllib.load(handle)


def gate_verdict(measured, config=None):
    """measured: {category: image AUROC in %}. Missing categories are NOT RUN.

    Returns a dict with one row per gate category and an overall status:
    PASS only if every category is measured, each gap is at most
    max_category_gap and the gap of the means is at most max_mean_gap.
    """
    config = config or load_reproduction()
    gate = config["gate"]
    rows, gaps, missing = [], [], []
    for category in gate["categories"]:
        target = float(gate["target"][category])
        value = measured.get(category)
        if value is None or (isinstance(value, float) and math.isnan(value)):
            rows.append({"category": category, "target": target, "measured": None, "gap": None, "status": "NOT RUN"})
            missing.append(category)
            continue
        gap = float(value) - target
        gaps.append(gap)
        ok = abs(gap) <= gate["max_category_gap"] + 1e-9
        rows.append({"category": category, "target": target, "measured": float(value),
                     "gap": round(gap, 4), "status": "PASS" if ok else "FAIL"})
    if missing:
        return {"rows": rows, "mean_gap": None, "status": "NOT RUN", "missing": missing}
    mean_gap = sum(gaps) / len(gaps)
    ok = abs(mean_gap) <= gate["max_mean_gap"] + 1e-9 and all(r["status"] == "PASS" for r in rows)
    return {"rows": rows, "mean_gap": round(mean_gap, 4), "status": "PASS" if ok else "FAIL", "missing": []}
