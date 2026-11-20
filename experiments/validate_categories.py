"""Evaluate the LightShift brightness protocol on an MVTec AD category."""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score

from lightshift.calibration import cutoff, save_csv, select_coreset, statistics
from lightshift.imaging import make_extractor
from lightshift.paths import RESULTS_MULTI_DIR


def run(root, category, seed, extract, destination=RESULTS_MULTI_DIR):
    folder = root / category
    train = sorted((folder / "train/good").glob("*.png"))
    test = sorted((folder / "test").glob("*/*.png"))
    if len(train) < 209 or len({p.parent.name == "good" for p in test}) != 2:
        raise ValueError(f"{folder}: need 209 healthy train images and both test classes")
    random.Random(seed).shuffle(train)
    source = train[:20]
    b2 = random.Random(seed).sample(sorted(train[20:70]), 20)
    b3 = random.Random(seed).sample(sorted(train[70:120]), 20)
    bank_paths = sorted(train[120:209])
    splits = {"source_cal": source, "target_b2": b2, "target_b3": b3, "bank": bank_paths, "test": test}
    assert len(set.union(*(set(v) for v in splits.values()))) == sum(map(len, splits.values()))
    out = destination / f"{category}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    save_csv(
        out / "manifest.csv",
        [dict(path=p.relative_to(folder).as_posix(), role=k) for k, paths in splits.items() for p in paths],
    )
    candidates = torch.stack([extract(p).cpu() for p in bank_paths]).flatten(0, 1)
    device = extract(source[0]).device
    mean, std = statistics(candidates.split(2048))
    mean, std = mean.to(device), std.to(device)
    indices = select_coreset(candidates.numpy(), len(candidates) // 100, seed)
    bank = candidates[indices].to(device)
    del candidates

    def score(x):
        return torch.cdist(x, bank).amin(1).max().item()

    source_scores = [score(extract(p)) for p in source]
    threshold = cutoff(source_scores)
    rows = [
        dict(factor=1.0, role="source_cal", path=p.relative_to(folder).as_posix(), raw=v, aligned="")
        for p, v in zip(source, source_scores)
    ]
    metrics = []
    labels = [int(p.parent.name != "good") for p in test]
    for factor in (1.0, 0.8, 0.6, 0.4):
        target_mean, target_std = statistics(extract(p, factor) for p in b2)
        scale = torch.where(target_std > 1e-6, std / target_std, 1.0)
        for role, paths in [("target_b3", b3), ("test", test)]:
            pairs = []
            for path in paths:
                x = extract(path, factor)
                raw = score(x)
                adapted = score(((x - target_mean) * scale + mean).float())
                pairs.append((raw, adapted))
                rows.append(
                    dict(
                        factor=factor,
                        role=role,
                        path=path.relative_to(folder).as_posix(),
                        raw=raw,
                        aligned=adapted,
                    )
                )
            if role == "target_b3":
                t_raw, t_aligned = [cutoff(list(col)) for col in zip(*pairs)]
        for method, col, t in [
            ("baseline", 0, threshold),
            ("B2", 1, threshold),
            ("B3", 0, t_raw),
            ("B2+B3", 1, t_aligned),
        ]:
            scores = [pair[col] for pair in pairs]
            alarms = np.asarray(scores) > t
            tn, fp, fn, tp = confusion_matrix(labels, alarms).ravel()
            metrics.append(
                dict(
                    category=category,
                    seed=seed,
                    factor=factor,
                    method=method,
                    threshold=t,
                    auroc=roc_auc_score(labels, scores),
                    ap=average_precision_score(labels, scores),
                    f1=f1_score(labels, alarms),
                    fpr=fp / (tn + fp),
                    recall=tp / (tp + fn),
                    tn=tn,
                    fp=fp,
                    fn=fn,
                    tp=tp,
                )
            )
        print(category, seed, factor, "done", flush=True)
    save_csv(out / "scores.csv", rows)
    save_csv(out / "comparison.csv", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--categories", nargs="+", default=["grid", "transistor"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--out", type=Path, default=RESULTS_MULTI_DIR)
    args = parser.parse_args()
    torch.set_num_threads(4)
    extractor = make_extractor(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    for category in args.categories:
        for seed in args.seeds:
            run(args.root, category, seed, extractor, args.out)
