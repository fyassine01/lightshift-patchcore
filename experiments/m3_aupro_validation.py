"""Stage 4: accelerated AU-PRO bootstrap versus exact metrics.au_pro on synthetic cases (D4, D7).

    python experiments/m3_aupro_validation.py [--resamples 100] [--images 40]

For every case, synthetic 224 x 224 masks and anomaly maps are generated in memory (no benchmark file).
The threshold grid and per-image counts are built once on the full set, as in the runner. Then, for the
identity draw and for `--resamples` image-level resamples, the accelerated value (au_pro.au_pro_resampled
with image multiplicities) is compared with the exact metrics.au_pro of the explicitly duplicated
images. A replicate without any defect pixel is invalid: the exact metric refuses it and the accelerated
value must be NaN. Criterion: absolute error <= 0.002 for every valid replicate and identical validity.
Output: outputs/milestone3/stage4/aupro_validation.json (not Git).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

from lightshift import metrics  # noqa: E402
from lightshift import patchcore as pc  # noqa: E402
from lightshift.pilot import au_pro as ap  # noqa: E402

OUT = ROOT / "outputs" / "milestone3" / "stage4"
TOLERANCE = 0.002
SIZE = 224


def _discs(rng, n, rmin, rmax):
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    m = np.zeros((SIZE, SIZE), bool)
    for _ in range(n):
        r = int(rng.integers(rmin, rmax + 1))
        cy, cx = rng.integers(r, SIZE - r), rng.integers(r, SIZE - r)
        m |= (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    return m


def case_data(name: str, n: int, rng):
    defective = np.arange(n) % 2 == 1
    if name == "rare_defects_invalid":
        defective = np.zeros(n, bool)
        defective[0] = True
    masks = []
    for d in defective:
        if not d:
            masks.append(np.zeros((SIZE, SIZE), bool))
        elif name == "imbalanced_regions":
            big = _discs(rng, 1, 45, 60)
            tiny = np.zeros((SIZE, SIZE), bool)
            for _ in range(12):                                   # 1-4 px regions far from each other
                y, x = rng.integers(2, SIZE - 3, 2)
                tiny[y:y + rng.integers(1, 3), x:x + rng.integers(1, 3)] = True
            masks.append(big | tiny)
        else:
            masks.append(_discs(rng, int(rng.integers(1, 4)), 4, 25))
    strength = {"weak_signal": 0.15, "strong_separation": 6.0}.get(name, 1.2)
    maps = []
    for m in masks:
        if name == "patchcore_pipeline":                        # 28 x 28 grid -> bilinear 224 -> sigma 4
            grid = rng.gamma(2.0, 1.0, (28, 28)).astype(np.float32)
            small = np.asarray(m.reshape(28, 8, 28, 8).mean((1, 3)) > 0.2, np.float32)
            grid += small * rng.uniform(1, 3)
            maps.append(np.asarray(pc.segmentation_maps(grid[None], SIZE, 4.0)[0], dtype=float))
            continue
        a = gaussian_filter(rng.normal(size=(SIZE, SIZE)), 3) * 6
        a = a + strength * gaussian_filter(m.astype(float), 2) * rng.uniform(0.5, 1.5)
        if name == "ties_16_levels":
            a = np.round((a - a.min()) / (np.ptp(a) + 1e-12) * 15)
        elif name == "ties_3_levels":
            a = np.digitize(a, np.quantile(a, [0.6, 0.95])).astype(float)
        maps.append(a.astype(np.float32).astype(float))
    return masks, maps


CASES = ("smooth", "patchcore_pipeline", "ties_16_levels", "ties_3_levels", "imbalanced_regions",
         "rare_defects_invalid", "weak_signal", "strong_separation")


def validate(name: str, n: int, resamples: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    masks, maps = case_data(name, n, rng)
    t0 = time.perf_counter()
    counts = ap.image_counts(masks, maps, ap.threshold_grid(masks, maps))
    build_s = time.perf_counter() - t0
    draws = np.vstack([np.arange(n)[None], rng.integers(0, n, (resamples, n))])
    t0 = time.perf_counter()
    fast = ap.au_pro_resampled(counts, ap.multiplicities(draws, n))
    fast_s = time.perf_counter() - t0
    errors, mismatched_validity, n_invalid = [], 0, 0
    t0 = time.perf_counter()
    for b, idx in enumerate(draws):
        try:
            exact = metrics.au_pro([masks[i] for i in idx], [maps[i] for i in idx], ap.FPR_LIMIT)
        except ValueError:                                       # no defect pixel drawn: undefined
            exact = None
        if exact is None:
            n_invalid += 1
            mismatched_validity += int(np.isfinite(fast[b]))
            continue
        if not np.isfinite(fast[b]):
            mismatched_validity += 1
            continue
        errors.append(abs(float(fast[b]) - exact))
    exact_s = time.perf_counter() - t0
    max_error = max(errors) if errors else None
    passed = mismatched_validity == 0 and max_error is not None and max_error <= TOLERANCE
    return {"case": name, "images": n, "replicates": len(draws), "valid": len(errors), "invalid": n_invalid,
            "validity_mismatches": mismatched_validity, "max_abs_error": max_error,
            "mean_abs_error": float(np.mean(errors)) if errors else None,
            "identity_abs_error": errors[0] if np.isfinite(fast[0]) else None,
            "distinct_scores": int(len(np.unique(np.concatenate([a.ravel() for a in maps])))),
            "regions": int(len(counts["region_area"])),
            "region_area_min_max": [int(counts["region_area"].min()), int(counts["region_area"].max())],
            "seconds": {"build_counts": build_s, "accelerated_all_replicates": fast_s, "exact_all_replicates": exact_s},
            "status": "PASS" if passed else "FAIL"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--resamples", type=int, default=100)
    parser.add_argument("--images", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    cases = [validate(c, args.images, args.resamples, args.seed + i) for i, c in enumerate(CASES)]
    out = {"criterion": f"absolute error <= {TOLERANCE} for every valid replicate; identical validity",
           "fpr_limit": ap.FPR_LIMIT, "grid_step": ap.GRID_STEP, "grid_max_fpr": ap.GRID_MAX_FPR,
           "cases": cases, "status": "PASS" if all(c["status"] == "PASS" for c in cases) else "FAIL",
           "data": "synthetic, generated in memory; no benchmark file"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "aupro_validation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for c in cases:
        print(f"{c['case']:22s} {c['status']}  valid {c['valid']:4d} invalid {c['invalid']:3d} "
              f"mismatch {c['validity_mismatches']}  max err {c['max_abs_error']}")
    print("overall:", out["status"])
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
