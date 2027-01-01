"""Stage 4: time and memory of the full QR1 / QR2 analysis, AU-PRO bootstrap included, at the planned size.

    python experiments/m3_bootstrap_timing.py [--objects cashew chewinggum fryum pipe_fryum capsules] [--n-boot 10000]

Builds, in memory, synthetic ObjectResults with the pilot's real sizes: test and training counts from
configs/datasets.toml, the 5 protocol seeds, 22 conditions, the real groups (pilot.groups on synthetic
ids), WRN50 channel counts (512 + 1024 + 1024), and AU-PRO counts from synthetic 224 x 224 masks and maps.
No benchmark file is opened. Then runs analysis.analyze at the planned resample count and records the
wall time and the process peaks. The synthetic verdicts are meaningless and are NOT written.
The point AU-PRO of each cell is its grid value here (the exact metric only affects the point estimate,
not the bootstrap cost). Output: outputs/milestone3/stage4/bootstrap_timing.json (not Git).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

from lightshift.pilot import analysis, resources  # noqa: E402
from lightshift.pilot import au_pro as ap  # noqa: E402
from lightshift.pilot import groups as pg  # noqa: E402
from lightshift.pilot import transforms as pt  # noqa: E402

OUT = ROOT / "outputs" / "milestone3" / "stage4"
CHANNELS = {"layer2": 512, "layer3": 1024, "embedding": 1024}
POSITIONS = {"layer2": 784, "layer3": 196, "embedding": 784}
SEEDS = [0, 1, 2, 3, 4]
SIZE = 224


def build_object(name: str, counts, rng) -> analysis.ObjectResults:
    n_train, n_normal, n_anom = counts
    conds = pt.conditions()
    k, s, n = len(conds), len(SEEDS), n_normal + n_anom
    train = [f"{name}/train/{i:04d}" for i in range(n_train)]
    test = [f"{name}/test/{i:04d}" for i in range(n)]
    groups = {seed: pg.build_groups(train, test, seed) for seed in SEEDS}
    union = sorted(set().union(*(groups[seed]["target_pool"] for seed in SEEDS)))
    index = {i: j for j, i in enumerate(union)}
    members = [np.array([index[i] for i in groups[seed]["target_pool"]]) for seed in SEEDS]
    labels = np.r_[np.zeros(n_normal), np.ones(n_anom)].astype(int)
    severity = np.array([lvl for _, lvl in conds], float)
    scores = rng.normal(size=(n, k, s)) + labels[:, None, None] - 0.1 * severity[None, :, None] * labels[:, None, None]
    thresholds = np.quantile(scores[labels == 0, 0], 0.9, axis=0)
    pool_sums = {l: (rng.normal(size=(len(union), k, c)) + 0.05 * severity[None, :, None]) * POSITIONS[l]
                 for l, c in CHANNELS.items()}
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    masks, base, signal = [], [], []
    for y in labels:
        m = np.zeros((SIZE, SIZE), bool)
        for _ in range(int(rng.integers(1, 4)) if y else 0):
            r = int(rng.integers(4, 25))
            cy, cx = rng.integers(r, SIZE - r, 2)
            m |= (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
        masks.append(m)
        base.append(gaussian_filter(rng.normal(size=(SIZE, SIZE)), 3).astype(np.float32) * 6)
        signal.append(gaussian_filter(m.astype(np.float32), 2))
    cells, au = {}, np.full((k, s), np.nan)
    for kk, (family, level) in enumerate(conds):
        if family == "perspective":
            continue
        for si in range(s):
            gain = 1.2 * (1 - 0.15 * level * rng.uniform(0.3, 1))
            maps = [(b + gain * g + 0.05 * rng.standard_normal(b.shape, dtype=np.float32)).astype(float)
                    for b, g in zip(base, signal)]
            cells[(kk, si)] = ap.image_counts(masks, maps, ap.threshold_grid(masks, maps))
            au[kk, si] = ap.au_pro_resampled(cells[(kk, si)], np.ones((1, n)))[0]
    return analysis.ObjectResults(
        name=name, conditions=conds, seeds=SEEDS, labels=labels, scores=scores, thresholds=thresholds,
        mu_s={l: rng.normal(size=(s, c)) for l, c in CHANNELS.items()},
        sigma_s={l: rng.uniform(0.5, 1.5, (s, c)) for l, c in CHANNELS.items()},
        pool_sums=pool_sums, pool_positions={l: np.full(len(union), p) for l, p in POSITIONS.items()},
        pool_members=members, au_pro=au, au_pro_counts=ap.stack_counts(cells, n, conds, SEEDS))


def object_bytes(o) -> int:
    return int(sum(v.nbytes for v in o.pool_sums.values()) +
               sum(np.asarray(v).nbytes for v in o.au_pro_counts.values()))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--objects", nargs="+", default=["cashew", "chewinggum", "fryum", "pipe_fryum", "capsules"])
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args(argv)
    counts = tomllib.loads((ROOT / "configs" / "datasets.toml").read_text(encoding="utf-8"))["visa"]["counts"]
    rng = np.random.default_rng(0)
    start = resources.commit_status()
    t0 = time.perf_counter()
    objects = [build_object(o, counts[o], rng) for o in args.objects]
    setup_s = time.perf_counter() - t0
    data_bytes = sum(object_bytes(o) for o in objects)
    before = resources.commit_status()
    t0 = time.perf_counter()
    result = analysis.analyze(objects, n_boot=args.n_boot, seed=0)
    analysis_s = time.perf_counter() - t0
    peaks = resources.process_peaks()
    out = {"objects": args.objects, "n_boot": args.n_boot, "seeds": SEEDS, "conditions": len(objects[0].conditions),
           "per_object": [{"object": o.name, "test_images": len(o.labels), "pool_union": int(o.pool_sums["layer2"].shape[0]), "regions": int(len(o.au_pro_counts["region_area"]))}
                          for o in objects],
           "in_memory_data_bytes": data_bytes, "setup_seconds": setup_s, "analysis_seconds": analysis_s,
           "seconds_per_1000_resamples": analysis_s / args.n_boot * 1000,
           "process_peaks": peaks, "commit_status_start": start, "commit_status_before_analysis": before,
           "au_pro_interval_computed": "interval" in result["overall"]["qr1_secondary_au_pro"].get("layer2", {}),
           "note": "synthetic arrays of the pilot's sizes; verdicts meaningless and not written"}
    if peaks.get("peak_committed") and start:
        out["d12_memory_rule_for_this_process"] = resources.memory_gate(peaks["peak_committed"],
                                                                         start["commit_available"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bootstrap_timing.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("commit_status_start",)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
