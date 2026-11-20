"""Matched-budget ablations on the bottle compact descriptor (8x8, 96 channels)."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from threadpoolctl import threadpool_limits

from lightshift.calibration import cutoff, flatten, matrix_power, save_csv, select_coreset, transform
from lightshift.imaging import FAMILIES
from lightshift.paths import COMPACT_CACHE_DIR, RESULTS_COMPACT_DIR


class Dataset:
    def __init__(self, path):
        self.cache = Path(path)
        self.roles = json.loads((self.cache / "roles.json").read_text())
        self.names = {r: sorted(p for p, v in self.roles.items() if v == r) for r in set(self.roles.values())}
        self.y = np.array([p.split("/")[1] != "good" for p in self.names["test"]])

    def load(self, condition):
        with np.load(self.cache / f"{condition}.npz") as data:
            x = data["x"]
            index = {str(p): i for i, p in enumerate(data["paths"])}
            return {k: x[[index[p] for p in paths]] for k, paths in self.names.items() if paths[0] in index}


def maps(x, bank):
    flat = np.ascontiguousarray(flatten(x))
    b = np.ascontiguousarray(bank)
    norms = (b * b).sum(1)
    chunks = []
    for start in range(0, len(flat), 512):
        rows = flat[start : start + 512]
        square = (rows * rows).sum(1)[:, None] + norms - 2 * (rows @ b.T)
        chunks.append(np.maximum(square.min(1), 0) ** 0.5)
    return np.concatenate(chunks).reshape(x.shape[:2])


def metrics(y, score, threshold):
    pred = score > threshold
    prec, rec, _ = precision_recall_curve(y, score)
    oracle = np.max(2 * prec * rec / np.maximum(prec + rec, 1e-12))
    return dict(
        auroc=roc_auc_score(y, score),
        ap=average_precision_score(y, score),
        f1=f1_score(y, pred),
        fp=int(pred[~y].sum()),
        fn=int((~pred[y]).sum()),
        fpr=pred[~y].mean(),
        f1_oracle=oracle,
        threshold=threshold,
    )


def study(cache=COMPACT_CACHE_DIR):
    data = Dataset(cache)
    clean = data.load("clean_0")
    source = clean["bank"]
    aug = source.copy()
    banks = {"reference": source}
    for i, f in enumerate(FAMILIES):
        shifted = data.load(f + "_2")["bank"]
        # Keep half the original photos, transform the other half, fixed candidate count.
        single = source.copy()
        single[1::2] = shifted[1::2]
        banks[f] = single
        aug[1 + 2 * i :: 10] = shifted[1 + 2 * i :: 10]
    banks["mixed"] = aug
    out = RESULTS_COMPACT_DIR
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    drifts = []
    fixed = lambda role: random.Random(42).sample(range(len(clean[role])), len(clean[role]))
    b2idx = fixed("target_b2_pool")
    b3idx = fixed("target_b3_pool")

    def evaluate(condition, d, bank, src, idx, method, variant="raw", n=20, calibrate=False):
        source_score = maps(clean["source_cal"][:, :, idx], bank).max(1)
        start = time.perf_counter()
        target = d["target_b2_pool"][b2idx[:n], :, idx]
        test = d["test"][:, :, idx]
        cal = d["target_b3_pool"][b3idx[:n], :, idx]
        test = transform(test, target, src, variant)
        threshold = cutoff(source_score.tolist())
        if calibrate and n:
            threshold = cutoff(maps(transform(cal, target, src, variant), bank).max(1).tolist())
        elapsed = (time.perf_counter() - start) * 1000
        scores = maps(test, bank).max(1)
        rows.append(
            dict(
                condition=condition,
                method=method,
                n=n if calibrate or variant in ("channel", "coral") else 0,
                n_b2=n if variant in ("channel", "coral") else 0,
                n_b3=n if calibrate else 0,
                bank_vectors=len(bank),
                dimensions=bank.shape[1],
                calibration_and_alignment_ms=elapsed,
                **metrics(data.y, scores, threshold),
            )
        )

    reps = {}
    for name, arr in banks.items():
        pts = flatten(arr)
        max_frac = 0.25 if name in ("reference", "mixed") else 0.01
        order = select_coreset(pts, int(len(pts) * max_frac), 42)
        reps[name] = pts[order]
    count = int(len(flatten(source)) * 0.01)
    normal = reps["reference"][:count]
    mixed = reps["mixed"][:count]
    conditions = ["clean_0"] + [f"{f}_{l}" for f in FAMILIES for l in (1, 2, 3)] + ["blur_2", "perspective_2"]
    # Position-specific Gaussian comparator with regularized full covariance on 32 components.
    base = source[:, :, :32].astype("float64")
    mu = base.mean(0)
    inv = np.stack([np.linalg.inv(np.cov(base[:, i, :], rowvar=False) + 0.01 * np.eye(32)) for i in range(64)])

    def padim(x):
        delta = x[:, :, :32] - mu
        return np.sqrt(np.maximum(np.einsum("npc,pcd,npd->np", delta, inv, delta, optimize=True), 0)).max(1)

    pthreshold = cutoff(padim(clean["source_cal"]).tolist())
    for condition in conditions:
        d = data.load(condition)
        for name, bank, v, adapt in [
            ("reference", normal, "raw", False),
            ("B1", mixed, "raw", False),
            ("B2", normal, "channel", False),
            ("B3", normal, "raw", True),
            ("B2+B3", normal, "channel", True),
            ("B1+B2+B3", mixed, "channel", True),
            ("instance", normal, "instance", False),
            ("CORAL+B3", normal, "coral", True),
        ]:
            evaluate(condition, d, bank, source, slice(None), name, v, 20, adapt)
        rows.append(
            dict(
                condition=condition,
                method="PaDiM-32",
                n=0,
                n_b2=0,
                n_b3=0,
                bank_vectors=0,
                dimensions=32,
                calibration_and_alignment_ms="",
                **metrics(data.y, padim(d["test"]), pthreshold),
            )
        )
        for j, name in enumerate(("layer2", "layer3")):
            sl = slice(j * 48, (j + 1) * 48)
            tar = flatten(d["target_b2_pool"][b2idx[:20], :, sl])
            src = flatten(source[:, :, sl])
            drifts.append(
                dict(
                    condition=condition,
                    layer=name,
                    mean_rms=float(np.mean((tar.mean(0) - src.mean(0)) ** 2) ** 0.5),
                    std_rms=float(np.mean((tar.std(0) - src.std(0)) ** 2) ** 0.5),
                )
            )
        if condition == "brightness_2":
            for n in (0, 1, 5, 20, 50):
                for method, v, ct in [
                    ("size_B2", "channel", False),
                    ("size_B3", "raw", True),
                    ("size_combined", "channel", True),
                ]:
                    evaluate(condition, d, normal, source, slice(None), method, v if n else "raw", n, ct)
            for name, repset in reps.items():
                fractions = (0.01, 0.10, 0.25) if name in ("reference", "mixed") else (0.01,)
                for frac in fractions:
                    bank = repset[: int(len(flatten(source)) * frac)]
                    evaluate(condition, d, bank, source, slice(None), f"bank_{name}_{frac}", "raw")
            for layer, idx in [("layer2", slice(0, 48)), ("layer3", slice(48, 96))]:
                pts = flatten(source[:, :, idx]).copy()
                bank = pts[select_coreset(pts, count, 42)]
                evaluate(condition, d, bank, source[:, :, idx], idx, layer)
        print("Ablations", condition, flush=True)
    save_csv(out / "metrics.csv", rows)
    save_csv(out / "drift.csv", drifts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=COMPACT_CACHE_DIR)
    with threadpool_limits(limits=2):
        study(parser.parse_args().cache)
