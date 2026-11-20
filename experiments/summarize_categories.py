"""Check saved decisions and estimate paired F1 differences at fixed thresholds."""
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from lightshift.calibration import cutoff, read, save_csv
from lightshift.paths import RESULTS_MULTI_DIR, RESULTS_PILOT_DIR


def verify_counts(metrics, paths, predictions):
    labels = np.array([p.split("/")[1] != "good" for p in paths])
    actual = tuple(
        int(np.sum(mask))
        for mask in (
            ~labels & ~predictions,
            ~labels & predictions,
            labels & ~predictions,
            labels & predictions,
        )
    )
    expected = tuple(int(metrics[k]) for k in ("tn", "fp", "fn", "tp"))
    if actual != expected:
        raise ValueError(f"Counts disagree for {metrics}")
    return labels


def paired_difference(labels, baseline, combined, rng):
    """Sample healthy and defective originals separately, sharing indices across methods."""
    good, defects = np.where(~labels)[0], np.where(labels)[0]
    neg = rng.choice(good, size=(4000, len(good)), replace=True)
    pos = rng.choice(defects, size=(4000, len(defects)), replace=True)

    def resampled_f1(decisions):
        tp = decisions[pos].sum(1)
        fp = decisions[neg].sum(1)
        return 2 * tp / (len(defects) + tp + fp)

    return np.quantile(resampled_f1(combined) - resampled_f1(baseline), [0.025, 0.975])


def summarize(category, seed, metrics, scores):
    rows = []
    by_defect = []
    for factor in sorted({float(r["factor"]) for r in metrics}, reverse=True):
        subset = [r for r in scores if float(r["factor"]) == factor]
        paths = [r["path"] for r in subset]
        if len(paths) != len(set(paths)) or not all(p.startswith("test/") for p in paths):
            raise ValueError("Duplicate or invalid test paths")
        decisions = {}
        by_method = {}
        for m in (r for r in metrics if float(r["factor"]) == factor):
            method = m["method"]
            field = "aligned" if method in {"B2", "B2+B3"} else "raw"
            values = np.array([float(r[field]) for r in subset])
            pred = values > float(m["threshold"])
            labels = verify_counts(m, paths, pred)
            if not np.isclose(f1_score(labels, pred), float(m["f1"])):
                raise ValueError("F1 disagrees with saved decisions")
            if not np.isclose(roc_auc_score(labels, values), float(m["auroc"])) or not np.isclose(
                average_precision_score(labels, values), float(m["ap"])
            ):
                raise ValueError("Ranking metrics disagree")
            types = np.array([path.split("/")[1] for path in paths])
            for defect in sorted(set(types) - {"good"}):
                alarms = pred[types == defect]
                by_defect.append(
                    dict(
                        category=category,
                        seed=seed,
                        factor=factor,
                        method=method,
                        defect=defect,
                        images=len(alarms),
                        detected=int(alarms.sum()),
                        missed=int((~alarms).sum()),
                        recall=float(alarms.mean()),
                    )
                )
            decisions[method] = pred
            by_method[method] = m
        if set(by_method) != {"baseline", "B2", "B3", "B2+B3"}:
            raise ValueError("Incomplete method comparison")
        base, combo = by_method["baseline"], by_method["B2+B3"]
        low, high = paired_difference(
            labels, decisions["baseline"], decisions["B2+B3"], np.random.default_rng(2026)
        )
        rows.append(
            dict(
                category=category,
                seed=seed,
                factor=factor,
                images=len(paths),
                healthy=int(sum(~labels)),
                defects=int(sum(labels)),
                baseline_fp=base["fp"],
                combined_fp=combo["fp"],
                baseline_fn=base["fn"],
                combined_fn=combo["fn"],
                baseline_f1=base["f1"],
                combined_f1=combo["f1"],
                delta_f1=float(combo["f1"]) - float(base["f1"]),
                delta_ci_low=low,
                delta_ci_high=high,
            )
        )
    return rows, by_defect


def main(pilot_dir=RESULTS_PILOT_DIR, multi_dir=RESULTS_MULTI_DIR):
    aligned = {(r["factor"], r["image_path"]): r["score_b2"] for r in read(pilot_dir / "aligned_scores.csv")}
    scores = [
        dict(
            path=r["image_path"],
            factor=r["factor"],
            raw=r["score"],
            aligned=aligned[r["factor"], r["image_path"]],
        )
        for r in read(pilot_dir / "baseline_scores.csv")
    ]
    all_rows, defect_rows = summarize("bottle", 42, read(pilot_dir / "comparison.csv"), scores)
    folders = sorted(multi_dir.glob("*/comparison.csv"))
    for comparison in folders:
        metrics = read(comparison)
        scores = read(comparison.parent / "scores.csv")
        manifest = read(comparison.parent / "manifest.csv")
        roles = {r["path"]: r["role"] for r in manifest}
        assert len(roles) == len(manifest) and all(roles[r["path"]] == r["role"] for r in scores)
        expected_tests = {p for p, role in roles.items() if role == "test"}
        expected_cal = {p for p, role in roles.items() if role == "target_b3"}
        expected_source = {p for p, role in roles.items() if role == "source_cal"}
        assert len(expected_cal) == len(expected_source) == 20
        assert {r["path"] for r in scores if r["role"] == "source_cal"} == expected_source
        assert len(metrics) == 16
        for factor in ("1.0", "0.8", "0.6", "0.4"):
            at_factor = [r for r in scores if r["factor"] == factor]
            assert {r["path"] for r in at_factor if r["role"] == "test"} == expected_tests
            assert {r["path"] for r in at_factor if r["role"] == "target_b3"} == expected_cal
        source = cutoff([float(r["raw"]) for r in scores if r["role"] == "source_cal"])
        for m in metrics:
            cal = [r for r in scores if r["role"] == "target_b3" and r["factor"] == m["factor"]]
            assert len(cal) == 20
            t = source
            if m["method"] in {"B3", "B2+B3"}:
                field = "raw" if m["method"] == "B3" else "aligned"
                t = cutoff([float(r[field]) for r in cal])
            assert t == float(m["threshold"])
        summary, defects = summarize(
            metrics[0]["category"],
            int(metrics[0]["seed"]),
            metrics,
            [r for r in scores if r["role"] == "test"],
        )
        all_rows.extend(summary)
        defect_rows.extend(defects)
    save_csv(multi_dir / "multicategory_summary.csv", all_rows)
    save_csv(multi_dir / "recall_by_defect.csv", defect_rows)
    print(f"{len(all_rows)} category/seed/brightness combinations verified.")


if __name__ == "__main__":
    main()
