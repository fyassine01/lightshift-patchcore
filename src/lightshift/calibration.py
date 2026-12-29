"""Conformal threshold calibration, coreset selection, feature alignment, and CSV utilities."""
import csv
from math import ceil, inf, isfinite
from pathlib import Path

import numpy as np
import torch


def cutoff(scores, alpha=0.05):
    """LEGACY v1 (commit 733f2c4). Kept only to recompute the archived results in results/.

    Returns inf when n is too small, so the method silently flags nothing (docs/AUDIT.md, W2).
    New code must use lightshift.conformal.conformal_threshold, which raises instead.
    """
    if not scores or not all(map(isfinite, scores)) or not 0 < alpha < 1:
        raise ValueError("Invalid calibration scores or alpha")
    rank = ceil((len(scores) + 1) * (1 - alpha))
    return sorted(scores)[rank - 1] if rank <= len(scores) else inf


def read(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def select_coreset(points, count, seed):
    # Distances are computed in 32 randomly projected dimensions to accelerate greedy k-Center.
    rng = np.random.default_rng(seed)
    projection = rng.standard_normal((points.shape[1], 32), dtype=np.float32)
    small = points @ projection / np.sqrt(np.float32(32))
    nearest = np.full(len(points), np.inf, dtype=np.float32)
    selected = np.empty(count, dtype=np.int64)
    index = int(rng.integers(len(points)))
    for i in range(count):
        selected[i] = index
        delta = small - small[index]
        squared = np.einsum("ij,ij->i", delta, delta)
        np.minimum(nearest, squared, out=nearest)
        nearest[index] = -np.inf
        index = int(nearest.argmax())
    return selected


def statistics(blocks):
    total = squares = 0.0
    count = 0
    for x in blocks:
        x = x.double()
        total = total + x.sum(0)
        squares = squares + x.square().sum(0)
        count += len(x)
    mean = total / count
    return mean, (squares / count - mean.square()).clamp_min(0).sqrt()


def flatten(x):
    return x.reshape(-1, x.shape[-1])


def matrix_power(cov, power):
    val, vec = np.linalg.eigh(cov + np.eye(len(cov)) * 1e-5)
    return (vec * (val**power)) @ vec.T


def transform(x, target, source, variant):
    if variant == "raw":
        return x
    s = flatten(source)
    if variant == "instance":
        m = x.mean(1, keepdims=True)
        sd = x.std(1, keepdims=True)
    else:
        t = flatten(target)
        m = t.mean(0)
        sd = t.std(0)
    if variant == "coral":
        a = matrix_power(np.cov(t, rowvar=False), -0.5) @ matrix_power(np.cov(s, rowvar=False), 0.5)
        return ((x - m) @ a + s.mean(0)).astype("float32")
    return ((x - m) * np.divide(s.std(0), sd, out=np.ones_like(sd), where=sd > 1e-6) + s.mean(0)).astype("float32")
