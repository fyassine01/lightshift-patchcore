"""Exact B3 calibration sensitivity on grid with the seed-42 bank and B2 fixed."""
import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch

from lightshift.calibration import cutoff, read, save_csv, select_coreset, statistics
from lightshift.imaging import make_extractor
from lightshift.paths import RESULTS_GRID_B3_DIR, RESULTS_MULTI_DIR

PREVIOUS = RESULTS_MULTI_DIR / "grid_seed42"
OUT = RESULTS_GRID_B3_DIR
FACTORS = (1.0, 0.8, 0.6, 0.4)


def score_pool(root):
    folder = root / "grid"
    train = sorted((folder / "train/good").glob("*.png"))
    random.Random(42).shuffle(train)
    pool = sorted(train[70:120])
    roles = read(PREVIOUS / "manifest.csv")

    def paths(role):
        return [folder / r["path"] for r in roles if r["role"] == role]

    assert len(pool) == 50 and set(paths("target_b3")) <= set(pool)
    assert set(pool).isdisjoint(paths("bank") + paths("source_cal") + paths("target_b2") + paths("test"))
    torch.set_num_threads(4)
    extract = make_extractor(torch.device("cpu"))
    candidates = torch.stack([extract(p) for p in paths("bank")]).flatten(0, 1)
    mean, std = statistics(candidates.split(2048))
    bank = candidates[select_coreset(candidates.numpy(), len(candidates) // 100, 42)]
    del candidates
    original = {
        (float(r["factor"]), r["path"]): r
        for r in read(PREVIOUS / "scores.csv")
        if r["role"] == "target_b3"
    }
    rows = []
    verified = 0
    for factor in FACTORS:
        mu, sigma = statistics(extract(p, factor) for p in paths("target_b2"))
        scale = torch.where(sigma > 1e-6, std / sigma, 1.0)
        for p in pool:
            x = extract(p, factor)
            aligned = ((x - mu) * scale + mean).float()
            raw, adapted = [torch.cdist(v, bank).amin(1).max().item() for v in (x, aligned)]
            rel = p.relative_to(folder).as_posix()
            old = original.get((factor, rel))
            if old is not None:
                np.testing.assert_allclose(
                    [raw, adapted],
                    [float(old["raw"]), float(old["aligned"])],
                    rtol=1e-5,
                    atol=1e-5,
                )
                verified += 1
            rows.append(dict(factor=factor, path=rel, raw=raw, aligned=adapted))
        print(f"Pool scored at {factor}", flush=True)
    assert verified == 80
    save_csv(OUT / "pool_scores.csv", rows)


def analyze():
    pool = read(OUT / "pool_scores.csv")
    previous = read(PREVIOUS / "scores.csv")
    metrics = read(PREVIOUS / "comparison.csv")
    details, summary = [], []
    for factor in FACTORS:
        cal = [r for r in pool if float(r["factor"]) == factor]
        test = [r for r in previous if float(r["factor"]) == factor and r["role"] == "test"]
        assert len({r["path"] for r in cal}) == len(cal) == 50
        assert len({r["path"] for r in test}) == len(test) == 78
        labels = np.array([r["path"].split("/")[1] != "good" for r in test])
        refs = {r["method"]: r for r in metrics if float(r["factor"]) == factor}
        for method, field in [("B3", "raw"), ("B2+B3", "aligned")]:
            scores = np.array([float(r[field]) for r in test])
            ranks = sorted(cal, key=lambda r: float(r[field]))
            historical = refs[method]
            original_cut = cutoff(
                [
                    float(r[field])
                    for r in previous
                    if float(r["factor"]) == factor and r["role"] == "target_b3"
                ]
            )
            assert original_cut == float(historical["threshold"])
            # The maximum of 20 distinct draws has rank k in C(k-1,19) subsets.
            dist = []
            for k in range(20, 51):
                row = ranks[k - 1]
                threshold = float(row[field])
                weight = math.comb(k - 1, 19)
                pred = scores > threshold
                tp, fp = int(sum(pred & labels)), int(sum(pred & ~labels))
                f1 = 2 * tp / (sum(labels) + tp + fp)
                record = dict(
                    factor=factor,
                    method=method,
                    rank=k,
                    path=row["path"],
                    threshold=threshold,
                    subsets=weight,
                    fp=fp,
                    fn=int(sum(labels)) - tp,
                    detected=tp,
                    f1=f1,
                )
                dist.append(record)
            total = math.comb(50, 20)
            assert sum(r["subsets"] for r in dist) == total
            details.extend(dist)
            summary.append(
                dict(
                    factor=factor,
                    method=method,
                    subsets=total,
                    original_f1=historical["f1"],
                    mean_f1=sum(r["f1"] * r["subsets"] for r in dist) / total,
                    prob_f1_below_baseline=sum(
                        r["subsets"] for r in dist if r["f1"] < float(refs["baseline"]["f1"]) - 1e-12
                    )
                    / total,
                    prob_at_most_6_detected=sum(r["subsets"] for r in dist if r["detected"] <= 6) / total,
                    min_detected=min(r["detected"] for r in dist),
                    max_detected=max(r["detected"] for r in dist),
                )
            )
    save_csv(OUT / "threshold_distribution.csv", details)
    save_csv(OUT / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="MVTec AD parent folder; omit to reuse saved pool scores")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.root:
        score_pool(args.root)
    analyze()
