"""Rebuild the four-method image-level comparison on the bottle pilot from saved scores."""
from math import isfinite

from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score

from lightshift.calibration import cutoff, read, save_csv
from lightshift.paths import BOTTLE_SPLITS_CSV, RESULTS_PILOT_DIR


def scores_at(rows, factor, key):
    selected = [r for r in rows if float(r["factor"]) == factor]
    scores = {r["image_path"]: float(r[key]) for r in selected}
    if len(scores) != len(selected) or not all(map(isfinite, scores.values())):
        raise ValueError("Duplicate image or nonfinite score")
    return scores


def compare(directory=RESULTS_PILOT_DIR, splits_csv=BOTTLE_SPLITS_CSV):
    base = read(directory / "baseline_scores.csv")
    aligned = read(directory / "aligned_scores.csv")
    roles = {r["image_path"]: r["role"] for r in read(splits_csv)}
    base_cal = read(directory / "baseline_calibration.csv")
    aligned_cal = read(directory / "aligned_calibration.csv")
    output = []
    for old in read(directory / "steps_05_07.csv"):
        factor = float(old["factor"])
        source = float(old["threshold_source"])
        raw = scores_at(base, factor, "score")
        adapted = scores_at(aligned, factor, "score_b2")
        cal = scores_at(base_cal, factor, "score")
        cal_b2 = scores_at(aligned_cal, factor, "score")
        assert cal.keys() == cal_b2.keys() and len(cal) == 20
        assert all(roles[p] == "target_b3_pool" for p in cal)
        paths = sorted(raw)
        assert raw.keys() == adapted.keys() and set(paths).isdisjoint(roles)
        labels = [int(p.split("/")[1] != "good") for p in paths]
        assert all(p.startswith("test/") for p in paths) and len(paths) == 83 and sum(labels) == 63
        for method, scores, threshold in [
            ("baseline", raw, source),
            ("B3", raw, cutoff(list(cal.values()))),
            ("B2", adapted, source),
            ("B2+B3", adapted, cutoff(list(cal_b2.values()))),
        ]:
            values = [scores[p] for p in paths]
            alarms = [s > threshold for s in values]
            tn, fp, fn, tp = map(int, confusion_matrix(labels, alarms).ravel())
            output.append(
                dict(
                    factor=factor,
                    method=method,
                    threshold=threshold,
                    auroc=roc_auc_score(labels, values),
                    ap=average_precision_score(labels, values),
                    f1=f1_score(labels, alarms),
                    fpr=fp / (tn + fp),
                    recall=tp / (tp + fn),
                    tn=tn,
                    fp=fp,
                    fn=fn,
                    tp=tp,
                )
            )
    save_csv(directory / "comparison.csv", output)
    return output


if __name__ == "__main__":
    for row in compare():
        print(f"{row['factor']:.1f} {row['method']:9} F1={row['f1']:.3f} FP={row['fp']} FN={row['fn']}")
