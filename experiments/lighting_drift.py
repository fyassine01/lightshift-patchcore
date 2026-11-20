"""Fixed-condition versus drifting illumination for B3 (unchanged raw scoring)."""
import numpy as np
from sklearn.metrics import f1_score

from lightshift.calibration import read, save_csv
from lightshift.paths import RESULTS_MULTI_DIR, RESULTS_PILOT_DIR, RESULTS_STATS_DIR


def main():
    rows = []
    for comparison in [RESULTS_PILOT_DIR / "comparison.csv", *sorted(RESULTS_MULTI_DIR.glob("*/comparison.csv"))]:
        metrics = read(comparison)
        if comparison.parent == RESULTS_PILOT_DIR:
            scores = [
                dict(factor=r["factor"], path=r["image_path"], raw=r["score"])
                for r in read(RESULTS_PILOT_DIR / "baseline_scores.csv")
            ]
        else:
            scores = [r for r in read(comparison.parent / "scores.csv") if r["role"] == "test"]
        for m in (r for r in metrics if r["method"] == "B3"):
            for factor in ("1.0", "0.8", "0.6", "0.4"):
                sample = [r for r in scores if r["factor"] == factor]
                y = np.array([r["path"].split("/")[1] != "good" for r in sample])
                pred = np.array([float(r["raw"]) for r in sample]) > float(m["threshold"])
                false = int(pred[~y].sum())
                if factor == m["factor"]:
                    assert false == int(m["fp"])
                rows.append(
                    dict(
                        category=m.get("category", "bottle"),
                        seed=m.get("seed", 42),
                        calibration_factor=m["factor"],
                        test_factor=factor,
                        alpha=0.05,
                        fp=false,
                        fpr=pred[~y].mean(),
                        calibration_gap=pred[~y].mean() - 0.05,
                        missed=int((~pred[y]).sum()),
                        f1=f1_score(y, pred),
                    )
                )
    save_csv(RESULTS_STATS_DIR / "lighting_drift.csv", rows)


if __name__ == "__main__":
    main()
