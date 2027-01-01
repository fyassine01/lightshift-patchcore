"""Channel statistics for the QR1 drift index (docs/MILESTONE3_PILOT_PLAN.md §3.3, §3.4, D5, D6, V2).

* Raw backbone maps: layer2 (WRN50: 512 x 28 x 28) and layer3 (1024 x 14 x 14) at a 224 input.
  Each spatial position is one *descriptive* observation (D6); inference resamples images (D4).
* Supplementary: PatchCore's 1024-d embedding, one observation per patch (784 per image).
* Per image and condition: float64 sums and sums of squares over positions, and the number of
  positions. These per-image sums stay outside Git (R5); from them any group's mean and
  population standard deviation are exact.
* Drift (metrics.channel_drift): mean over channels with sigma_s > 1e-6 of |mu_t - mu_s| / sigma_s.
  Its sufficient statistics -- mu_s, sigma_s per (object, seed, layer, channel) and mu_t per
  (object, seed, layer, channel, condition) -- go in Git (V2).

`embed_with_raw` reads the raw maps through the model's own FeatureExtractor and returns the same
embedding as `PatchCore.embed` (tested); PatchCore itself is not modified.
"""
from __future__ import annotations

import numpy as np
import torch

from lightshift.metrics import channel_drift
from lightshift.patchcore import PatchCore, embed_feature_maps

RAW_LAYERS = ("layer2", "layer3")
EMBEDDING = "embedding"
STAT_LAYERS = RAW_LAYERS + (EMBEDDING,)
WRN50_RAW_SHAPES = {"layer2": (512, 28, 28), "layer3": (1024, 14, 14)}   # 224 x 224 input
DRIFT_EPS = 1e-6


@torch.no_grad()
def embed_with_raw(model: PatchCore, images):
    """(embedding [B*h*w, D], grid, {layer: raw map [B, C, H, W]}), from one forward pass."""
    if tuple(model.config.layers) != RAW_LAYERS:
        raise ValueError(f"the pilot uses layers {RAW_LAYERS}")
    images = images.to(torch.float).to(model.device)
    maps = model.extractor(images)
    features, grid = embed_feature_maps([maps[x] for x in model.config.layers], model.config)
    return features.cpu(), grid, {k: maps[k].cpu() for k in RAW_LAYERS}


def check_raw_shapes(raw: dict, expected=WRN50_RAW_SHAPES) -> None:
    for layer, shape in expected.items():
        got = tuple(raw[layer].shape[1:])
        if got != tuple(shape):
            raise ValueError(f"{layer}: raw map shape {got} != {tuple(shape)}")


def image_channel_sums(features, grid, raw: dict) -> list[dict]:
    """Per image: {layer: (sum [C] float64, sum of squares [C] float64, n_positions)}.

    These three numbers per image, layer and channel are the sufficient statistics of D6: they give
    the spatial-position mean and standard deviation of any set of images (reconstruct). They are
    bulky (one row per image) and stay outside Git; the aggregated mu_s, sigma_s, mu_t go in Git (V2).
    """
    n_images = next(iter(raw.values())).shape[0]
    per_patch = grid[0] * grid[1]
    emb = features.to(torch.float64).reshape(n_images, per_patch, -1)
    out = [dict() for _ in range(n_images)]
    for layer, x in raw.items():
        x = x.to(torch.float64)
        sums, squares = x.sum(dim=(2, 3)).numpy(), (x * x).sum(dim=(2, 3)).numpy()
        n = x.shape[2] * x.shape[3]
        for i in range(n_images):
            out[i][layer] = (sums[i], squares[i], n)
    e_sums, e_squares = emb.sum(dim=1).numpy(), (emb * emb).sum(dim=1).numpy()
    for i in range(n_images):
        out[i][EMBEDDING] = (e_sums[i], e_squares[i], per_patch)
    return out


def reconstruct(sums, squares, counts, weights=None) -> tuple[np.ndarray, np.ndarray]:
    """Spatial-position mean and population std from per-image sufficient statistics (D6, V2).

    sums, squares [N, C] (float64 sums over each image's positions), counts [N] (positions per image).
    weights [N] or [B, N]: image multiplicities of a bootstrap resample (D4). The resampling unit is the
    image: an image's positions always enter together, never one by one. Returns ([.., C], [.., C]).
    """
    sums, squares = np.asarray(sums, dtype=np.float64), np.asarray(squares, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    w = np.ones(len(counts)) if weights is None else np.asarray(weights, dtype=np.float64)
    n = w @ counts
    if np.any(n <= 0):
        raise ValueError("no position to aggregate")
    n = np.asarray(n)[..., None]
    mean = (w @ sums) / n
    var = np.maximum((w @ squares) / n - mean * mean, 0.0)
    return mean, np.sqrt(var)


def aggregate(stats, layer: str) -> dict:
    """Mean and population standard deviation over all positions of the images in `stats` (D6)."""
    stats = list(stats)
    if not stats:
        raise ValueError("no image to aggregate")
    sums = np.stack([s[layer][0] for s in stats])
    squares = np.stack([s[layer][1] for s in stats])
    counts = np.array([s[layer][2] for s in stats])
    mean, std = reconstruct(sums, squares, counts)
    return {"mean": mean, "std": std, "n_positions": int(counts.sum()), "n_images": len(stats)}


def drift(mu_t, mu_s, sigma_s) -> float:
    """The QR1 drift index (metrics.channel_drift, eps = 1e-6)."""
    return channel_drift(mu_t, mu_s, sigma_s, eps=DRIFT_EPS)


def dropped_channels(sigma_s) -> int:
    """Channels excluded by channel_drift (sigma_s <= 1e-6), reported per layer and seed (§3.3)."""
    return int((np.asarray(sigma_s) <= DRIFT_EPS).sum())


def drift_sufficient_statistics(per_seed: dict, conditions) -> dict:
    """Arrays for the Git table of V2.

    `per_seed[seed] = {"source": {layer: aggregate(...)}, "target": {condition: {layer: aggregate(...)}}}`.
    Returns {"seeds", "conditions", "<layer>/mu_s" [S, C], "<layer>/sigma_s" [S, C], "<layer>/mu_t" [S, K, C],
    "<layer>/n_positions_source" [S], "<layer>/n_images_source" [S], "<layer>/n_positions_target" [S, K],
    "<layer>/n_images_target" [S, K], "eps"}.
    """
    seeds = sorted(per_seed)
    conditions = [tuple(c) for c in conditions]
    out = {"seeds": np.array(seeds, dtype=np.int64),
           "conditions": np.array([f"{f}:{lvl}" for f, lvl in conditions]),
           "eps": np.array(DRIFT_EPS)}
    for layer in STAT_LAYERS:
        out[f"{layer}/mu_s"] = np.stack([per_seed[s]["source"][layer]["mean"] for s in seeds])
        out[f"{layer}/sigma_s"] = np.stack([per_seed[s]["source"][layer]["std"] for s in seeds])
        out[f"{layer}/n_positions_source"] = np.array([per_seed[s]["source"][layer]["n_positions"] for s in seeds])
        out[f"{layer}/n_images_source"] = np.array([per_seed[s]["source"][layer]["n_images"] for s in seeds])
        out[f"{layer}/mu_t"] = np.stack(
            [np.stack([per_seed[s]["target"][c][layer]["mean"] for c in conditions]) for s in seeds])
        out[f"{layer}/n_positions_target"] = np.array(
            [[per_seed[s]["target"][c][layer]["n_positions"] for c in conditions] for s in seeds])
        out[f"{layer}/n_images_target"] = np.array(
            [[per_seed[s]["target"][c][layer]["n_images"] for c in conditions] for s in seeds])
    return out


def drift_table(stats: dict) -> list[dict]:
    """Every drift value reconstructed from the V2 sufficient statistics alone."""
    rows = []
    conditions = [str(c) for c in stats["conditions"]]
    for i, seed in enumerate(stats["seeds"].tolist()):
        for k, condition in enumerate(conditions):
            family, level = condition.rsplit(":", 1)
            for layer in STAT_LAYERS:
                mu_s, sd = stats[f"{layer}/mu_s"][i], stats[f"{layer}/sigma_s"][i]
                rows.append(dict(seed=seed, family=family, level=int(level), layer=layer,
                                 drift=drift(stats[f"{layer}/mu_t"][i, k], mu_s, sd),
                                 dropped_channels=dropped_channels(sd)))
    return rows
