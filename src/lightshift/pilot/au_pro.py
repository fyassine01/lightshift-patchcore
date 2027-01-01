"""Per-image sufficient statistics of AU-PRO, for the paired image-level bootstrap (D4, D7).

metrics.au_pro is a weighted ROC over pixels: weight 1 for every normal pixel, 1 / |region| for every
pixel of an 8-connected defect region, each region counting once. If image i is drawn w_i times,
every one of its normal pixels and every one of its regions is counted w_i times. So at any fixed
threshold t the resampled curve point is

    FPR(t) = sum_i w_i FP_i(t) / sum_i w_i N_i,     PRO(t) = sum_r w_img(r) O_r(t) / sum_r w_img(r),

with FP_i(t) the normal pixels of image i scoring >= t, N_i its normal pixels, and O_r(t) the share of
region r scoring >= t. The pilot keeps FP_i, N_i and the per-region counts at a fixed grid of
thresholds (bulky: outside Git, R5). The image is the unit: an image's mask, map and score move together.

Exactness: every threshold of the grid is a pixel score value, so each grid point is an exact point
of the resample's own PRO curve. The only approximation is the trapezoid between grid points, spaced
GRID_STEP apart in the reference (point) FPR. Tests bound the difference from metrics.au_pro.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import label as connected_components

FPR_LIMIT = 0.30                 # QR1 secondary outcome (D7)
GRID_STEP = 0.0005               # spacing of the threshold grid in point FPR
GRID_MAX_FPR = 0.50              # resamples whose curve stays below FPR_LIMIT on the grid are invalid
_MAX_COUNT = np.iinfo(np.uint16).max


def threshold_grid(masks, maps, step: float = GRID_STEP, max_fpr: float = GRID_MAX_FPR) -> np.ndarray:
    """Descending thresholds: one just above the largest normal score (FPR 0), then normal-pixel score
    values at point FPR step, 2 step, ..., max_fpr (alarm: score >= threshold)."""
    normal = np.concatenate([np.asarray(a, float)[~np.asarray(m, bool)] for m, a in zip(masks, maps)])
    if normal.size == 0:
        raise ValueError("AU-PRO needs normal pixels")
    desc = np.sort(normal)[::-1]
    levels = np.arange(1, int(round(max_fpr / step)) + 1) * step
    picks = desc[np.clip(np.ceil(levels * len(desc)).astype(int) - 1, 0, len(desc) - 1)]
    # fixed length (ties repeat a threshold: a zero-width segment, harmless), non-increasing
    return np.r_[np.nextafter(desc[0], np.inf), picks]


def image_counts(masks, maps, thresholds) -> dict:
    """Counts at every threshold, per image (normal pixels) and per 8-connected region."""
    thresholds = np.asarray(thresholds, float)
    normal_total, normal_ge, region_image, region_area, region_ge = [], [], [], [], []
    for i, (m, a) in enumerate(zip(masks, maps)):
        m, a = np.asarray(m, bool), np.asarray(a, float)
        if m.shape != a.shape:
            raise ValueError("each mask needs an anomaly map of the same shape")
        if m.size > _MAX_COUNT:
            raise ValueError("image too large for uint16 counts")
        if not np.isfinite(a).all():
            raise ValueError("anomaly maps must be finite")
        normal = np.sort(a[~m])
        normal_total.append(normal.size)
        normal_ge.append(normal.size - np.searchsorted(normal, thresholds, side="left"))
        comp, n_regions = connected_components(m, structure=np.ones((3, 3)))
        for r in range(1, n_regions + 1):
            pixels = np.sort(a[comp == r])
            region_image.append(i)
            region_area.append(pixels.size)
            region_ge.append(pixels.size - np.searchsorted(pixels, thresholds, side="left"))
    g = len(thresholds)
    return {"thresholds": thresholds,
            "normal_total": np.asarray(normal_total, np.int64),
            "normal_ge": np.asarray(normal_ge, np.uint16).reshape(-1, g),
            "region_image": np.asarray(region_image, np.int64),
            "region_area": np.asarray(region_area, np.int64),
            "region_ge": np.asarray(region_ge, np.uint16).reshape(-1, g)}


def curves(counts: dict, weights) -> tuple[np.ndarray, np.ndarray]:
    """Resampled (FPR, PRO) at every grid threshold. weights [B, n] image multiplicities -> two [B, G]."""
    w = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    n_normal = w @ counts["normal_total"].astype(np.float64)
    fp = w @ counts["normal_ge"].astype(np.float64)
    wr = w[:, counts["region_image"]]                                 # each region weighs as its image
    overlap = counts["region_ge"].astype(np.float64) / counts["region_area"][:, None]
    n_regions = wr.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        fpr = fp / n_normal[:, None]
        pro = (wr @ overlap) / n_regions[:, None]
    return fpr, pro


def area(fpr, pro, limit: float = FPR_LIMIT) -> np.ndarray:
    """Normalised area under PRO up to `limit`, as metrics.au_pro: start at (0, 0), trapezoids, linear
    interpolation at the limit. NaN (invalid replicate) when the PRO is undefined (no region drawn) or
    the curve does not reach the limit on the grid."""
    fpr, pro = np.atleast_2d(fpr), np.atleast_2d(pro)
    b = fpr.shape[0]
    x = np.concatenate([np.zeros((b, 1)), fpr], axis=1)
    z = np.concatenate([np.zeros((b, 1)), pro], axis=1)
    x0, x1, z0, z1 = x[:, :-1], x[:, 1:], z[:, :-1], z[:, 1:]
    a, c = np.minimum(x0, limit), np.minimum(x1, limit)
    width = x1 - x0
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = np.where(width > 0, (z1 - z0) / np.where(width > 0, width, 1.0), 0.0)
    za, zc = z0 + slope * (a - x0), z0 + slope * (c - x0)
    out = ((c - a) * (za + zc) / 2).sum(1) / limit
    invalid = ~np.isfinite(pro).all(1) | ~np.isfinite(fpr).all(1) | (fpr[:, -1] < limit)
    return np.where(invalid, np.nan, out)


def au_pro_resampled(counts: dict, weights, limit: float = FPR_LIMIT) -> np.ndarray:
    """AU-PRO of every resample [B]; the point estimate on the grid with weights of ones."""
    return area(*curves(counts, weights), limit)


def multiplicities(test_idx, n: int) -> np.ndarray:
    """[B, n] image multiplicities of the test draws [B, n] (the same draw for every condition and seed)."""
    test_idx = np.atleast_2d(test_idx)
    w = np.zeros((test_idx.shape[0], n))
    np.add.at(w, (np.repeat(np.arange(test_idx.shape[0]), test_idx.shape[1]), test_idx.ravel()), 1)
    return w


def stack_counts(per_cell: dict, n_images: int, conditions, seeds) -> dict:
    """Arrays for the external file: per_cell[(k, si)] = image_counts(...) of condition k, seed si.

    Regions are the same in every cell (masks never move for the conditions with AU-PRO); cells
    without AU-PRO (perspective) have NaN thresholds and zero counts.
    """
    cells = list(per_cell.values())
    if not cells:
        raise ValueError("no AU-PRO cell")
    first = cells[0]
    g = len(first["thresholds"])
    k_count, s_count = len(conditions), len(seeds)
    out = {"normal_total": first["normal_total"], "region_image": first["region_image"],
           "region_area": first["region_area"],
           "thresholds": np.full((k_count, s_count, g), np.nan),
           "normal_ge": np.zeros((n_images, k_count, s_count, g), np.uint16),
           "region_ge": np.zeros((len(first["region_image"]), k_count, s_count, g), np.uint16),
           "computed": np.zeros((k_count, s_count), bool)}
    for (k, si), c in per_cell.items():
        if len(c["thresholds"]) != g:
            raise ValueError("every cell needs the same grid length")
        for key in ("normal_total", "region_image", "region_area"):
            if not np.array_equal(c[key], first[key]):
                raise ValueError(f"{key} differs between cells: masks must not move")
        out["thresholds"][k, si] = c["thresholds"]
        out["normal_ge"][:, k, si] = c["normal_ge"]
        out["region_ge"][:, k, si] = c["region_ge"]
        out["computed"][k, si] = True
    return out


def cell(stacked: dict, k: int, si: int) -> dict:
    """counts of one (condition, seed) cell from the stacked arrays."""
    return {"thresholds": stacked["thresholds"][k, si], "normal_total": stacked["normal_total"],
            "normal_ge": stacked["normal_ge"][:, k, si], "region_image": stacked["region_image"],
            "region_area": stacked["region_area"], "region_ge": stacked["region_ge"][:, k, si]}
