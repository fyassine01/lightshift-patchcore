"""Summary tables (CSV and Markdown) from result records. Synthetic tables carry a banner."""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

from lightshift.secondary_metrics import KEYS as SECONDARY_KEYS
from lightshift.shifts import LIGHTING_FAMILIES
from lightshift.study.schemas import EXTERNAL, FACTORS, SYNTHETIC_EVIDENCE

BANNER = f"SYNTHETIC DATA: {SYNTHETIC_EVIDENCE}. No number below describes VisA, MVTec AD or M2AD."
REFERENCE_B1_NOTE = ("reference condition: the B1 bank uses all families (special status, not leave-one-family-out; "
                     "docs/DECISIONS_PENDING.md D-B1-ref)")

EXTERNAL_NOTE = "external method: interface check or NOT RUN, no experimental comparison (docs/COMPARATORS.md)"
REFERENCE_PARTIAL_B1_NOTE = "reference condition: ablation bank, augmented only with the families in b1_families"


def note(row: dict) -> str:
    """Per-row note; marks external methods and the special status of B1 at the unshifted reference condition."""
    if str(row.get("method", "")).startswith(EXTERNAL):
        return EXTERNAL_NOTE
    if row.get("family") == "reference" and "B1" in str(row.get("method", "")).split("+"):
        if row.get("b1_families", "+".join(LIGHTING_FAMILIES)) != "+".join(LIGHTING_FAMILIES):
            return REFERENCE_PARTIAL_B1_NOTE
        return REFERENCE_B1_NOTE
    return ""


def _factor(record, key):
    value = record.get(key, "") if key in FACTORS else record[key]
    return "+".join(value) if isinstance(value, list) else value


def _undefined(run) -> str:
    """Secondary metrics that some records do not have, with the count: their mean covers the other records."""
    found = defaultdict(list)
    for r in run:
        for metric, reason in r.get("undefined_metrics", {}).items():
            found[reason].append(metric)
    return "; ".join(f"{', '.join(f'{m} ({names.count(m)} of {len(run)})' for m in sorted(set(names)))}: {reason}"
                     for reason, names in sorted(found.items()))


def summarize(records, keys=("qr", "method", "family", "level", "n_correction", "n_calibration")) -> list[dict]:
    """One row per design cell. Ablation factors become extra keys only if a record has them."""
    records = list(records)
    keys = (*keys, *(k for k in FACTORS if k not in keys and any(k in r for r in records)))
    secondary = any("threshold_rule" in r for r in records)
    groups = defaultdict(list)
    for r in records:
        groups[tuple(_factor(r, k) for k in keys)].append(r)
    rows = []
    for key, recs in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
        row = dict(zip(keys, key))
        run = [r for r in recs if r["status"] == "RUN"]
        row["records"] = len(recs)
        row["run"] = len(run)
        row["not_run_reason"] = next((r["reason"] for r in recs if r["status"] == "NOT RUN"), "")
        row["note"] = note(row)
        if secondary:
            row["f1_threshold_rule"] = " / ".join(sorted({r["threshold_rule"] for r in run if "threshold_rule" in r}))
            row["undefined_metrics"] = _undefined(run)
        metrics = sorted({m for r in run for m, v in r["metrics"].items() if isinstance(v, (int, float))}
                         | set(SECONDARY_KEYS if secondary else ()))
        for m in metrics:
            values = [float(r["metrics"][m]) for r in run if isinstance(r["metrics"].get(m), (int, float))
                      and not math.isnan(float(r["metrics"][m]))]
            row[f"{m}_mean"] = sum(values) / len(values) if values else None
        rows.append(row)
    return rows


def write_csv(path, rows) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with path.open("w", newline="", encoding="utf-8") as f:
        f.write(f"# {BANNER}\n")
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return path


def _fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def markdown(rows, columns=None) -> str:
    if not rows:
        return f"> {BANNER}\n\n(no records)\n"
    columns = columns or list(rows[0])
    lines = [f"> {BANNER}", "", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(_fmt(r.get(c)) for c in columns) + " |" for r in rows]
    return "\n".join(lines) + "\n"


P8_NOTE = ("DRY RUN of the frozen selection rule P8 on SYNTHETIC records. It selects nothing for the study and "
           "is never written to configs/visa_selection.json: the real selection runs on VisA + synthetic shifts "
           "only (P7), after authorization.")


def p8_selection(records, alpha: float, margin: float) -> dict:
    """Frozen selection rule P8, per budget n, applied to allocation-study ("p3") records.

    For every (method, n_correction, n_calibration): mean FPR and mean recall over all its RUN records
    (conditions, seeds, draws). An allocation is ACCEPTED if mean FPR <= alpha + margin (P18). Among the
    accepted B2 + B3 allocations, the highest mean recall wins; a tie goes to the larger n_calibration.
    The control (B3 only) is reported next to it, never selected.
    """
    groups = defaultdict(list)
    for r in records:
        if r["qr"] == "p3" and r["status"] == "RUN":
            groups[(r["n_correction"] + r["n_calibration"], r["method"], r["n_correction"], r["n_calibration"])].append(r)
    budgets = {}
    for (n, method, n_corr, n_cal), recs in sorted(groups.items()):
        fpr = sum(r["metrics"]["fpr"] for r in recs) / len(recs)
        recall = sum(r["metrics"]["recall"] for r in recs) / len(recs)
        budgets.setdefault(n, []).append({"method": method, "n_correction": n_corr, "n_calibration": n_cal,
                                          "records": len(recs), "mean_fpr": fpr, "mean_recall": recall,
                                          "accepted": fpr <= alpha + margin})
    out = {"note": P8_NOTE, "banner": BANNER, "alpha": alpha, "engineering_margin": margin, "budgets": {}}
    for n, rows in budgets.items():
        candidates = [r for r in rows if r["accepted"] and r["n_correction"] > 0]
        best = max(candidates, key=lambda r: (r["mean_recall"], r["n_calibration"]), default=None)
        control = next((r for r in rows if r["method"] == "B3"), None)
        out["budgets"][str(n)] = {"allocations": rows, "dry_run_choice": best, "control_b3_only": control,
                                  "no_accepted_allocation": best is None}
    return out
