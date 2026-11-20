"""Isolate the choice of B2 normals on grid at brightness 0.6."""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score

from lightshift.calibration import cutoff, read, save_csv, select_coreset, statistics
from lightshift.imaging import make_extractor
from lightshift.paths import RESULTS_GRID_DIR, RESULTS_MULTI_DIR


def main(root):
    folder = root / "grid"
    split = RESULTS_MULTI_DIR / "grid_seed42"
    manifest = read(split / "manifest.csv")
    paths = lambda role: [folder / r["path"] for r in manifest if r["role"] == role]
    train = sorted((folder / "train/good").glob("*.png"))
    random.Random(42).shuffle(train)
    pool = sorted(train[20:70])
    torch.set_num_threads(2)
    extract = make_extractor(torch.device("cpu"))
    candidates = torch.stack([extract(p) for p in paths("bank")]).flatten(0, 1)
    mean, std = statistics(candidates.split(2048))
    bank = candidates[select_coreset(candidates.numpy(), len(candidates) // 100, 42)]
    del candidates
    cal, test = paths("target_b3"), paths("test")
    assert set(pool).isdisjoint(set(cal + test + paths("bank") + paths("source_cal")))
    features = {p: extract(p, 0.6) for p in pool + cal + test}
    y = np.array([p.parent.name != "good" for p in test])
    ref = next(r for r in read(split / "comparison.csv") if r["factor"] == "0.6" and r["method"] == "B2+B3")
    rows = []
    for seed in (42, 17, 73, 101, 211):
        group = random.Random(seed).sample(pool, 20)
        mu, sigma = statistics(features[p] for p in group)
        scale = torch.where(sigma > 1e-6, std / sigma, 1.0)

        def score(p):
            return torch.cdist(((features[p] - mu) * scale + mean).float(), bank).amin(1).max().item()

        threshold = cutoff([score(p) for p in cal])
        scores = [score(p) for p in test]
        alarms = np.asarray(scores) > threshold
        if seed == 42:
            np.testing.assert_allclose(threshold, float(ref["threshold"]), rtol=1e-5)
        rows.append(
            dict(
                seed_b2=seed,
                threshold=threshold,
                auroc=roc_auc_score(y, scores),
                f1=f1_score(y, alarms),
                fp=int(alarms[~y].sum()),
                fn=int((~alarms[y]).sum()),
                detected=int(alarms[y].sum()),
            )
        )
    save_csv(RESULTS_GRID_DIR / "grid_b2_sensitivity.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    main(p.parse_args().root)
