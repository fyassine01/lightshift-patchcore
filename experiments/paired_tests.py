"""Exact paired McNemar tests at fixed thresholds; one row per category, seed and lighting."""
import numpy as np
from scipy.stats import binomtest

from lightshift.calibration import read, save_csv
from lightshift.paths import RESULTS_MULTI_DIR, RESULTS_PILOT_DIR, RESULTS_STATS_DIR


def run():
    scorefiles = [RESULTS_PILOT_DIR / "comparison.csv", *sorted(RESULTS_MULTI_DIR.glob("*/comparison.csv"))]
    rows = []
    for p in scorefiles:
        metrics = read(p)
        if p.parent == RESULTS_PILOT_DIR:
            raw = read(RESULTS_PILOT_DIR / "baseline_scores.csv")
            aligned = {(r["factor"], r["image_path"]): r for r in read(RESULTS_PILOT_DIR / "aligned_scores.csv")}
            values = [
                dict(
                    factor=r["factor"],
                    path=r["image_path"],
                    raw=r["score"],
                    aligned=aligned[r["factor"], r["image_path"]]["score_b2"],
                )
                for r in raw
            ]
        else:
            values = [r for r in read(p.parent / "scores.csv") if r["role"] == "test"]
        for factor in ["1.0", "0.8", "0.6", "0.4"]:
            old, new = [
                next(float(r["threshold"]) for r in metrics if r["method"] == m and r["factor"] == factor)
                for m in ("baseline", "B2+B3")
            ]
            s = [r for r in values if r["factor"] == factor]
            y = np.array([r["path"].split("/")[1] != "good" for r in s])
            a = (np.array([float(r["raw"]) for r in s]) > old) == y
            b = (np.array([float(r["aligned"]) for r in s]) > new) == y
            lost = int((a & ~b).sum())
            gained = int((~a & b).sum())
            prob = binomtest(gained, gained + lost, 0.5).pvalue if gained + lost else 1.0
            rows.append(
                dict(
                    category=metrics[0].get("category", "bottle"),
                    seed=metrics[0].get("seed", 42),
                    factor=factor,
                    gained=gained,
                    lost=lost,
                    p=prob,
                )
            )
    order = np.argsort([r["p"] for r in rows])
    previous = 0.0
    for i, idx in enumerate(order):
        previous = max(previous, min(1.0, rows[idx]["p"] * (len(rows) - i)))
        rows[idx]["holm_p"] = previous
    save_csv(RESULTS_STATS_DIR / "paired_tests.csv", rows)


if __name__ == "__main__":
    run()
