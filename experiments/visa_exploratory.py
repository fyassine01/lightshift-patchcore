"""Exploratory study on real VisA images: PatchCore, B1, B2, B3 under simulated lighting shifts.

EXPLORATORY. Not the Milestone 3 pilot, not the protocol's VisA selection, not a confirmatory result:
* run with the user's authorization of 1 January 2027, BEFORE any written supervisor confirmation (D16)
  and BEFORE any OSF registration (D19). It reads no authorization record and creates none;
* objects are deliberately NOT those of the pilot (cashew, chewinggum, fryum, pipe_fryum), which stay unseen;
* it selects nothing: configs/visa_selection.json is never written, the frozen protocol is not modified.

The order of the phases (baseline -> shifts -> B2 -> B3 -> B1 -> limits), recall reported next to the false
positive rate, and B1+B2b+B3 as a candidate follow the organisation of a classmate's project,
https://github.com/zakaria179/lightshift-patchcore (commit e8fd7cd). No code was copied from it.

Design, fixed before the first result:
* groups (disjoint): bank 150, source calibration 20, target pool 50 (training normals); test = official normals
  and the first N_ANOMALY anomalies of a seeded permutation;
* bank: 1 % greedy coreset, same number of vectors for every bank;
* B1 "light": reference image + ONE augmentation per source image (round-robin over the allowed (family, level)),
  not the 12 of the full B1, for lack of memory. Leave one family out is always enforced;
* budget n = 20 target normals. B3, B2b+B3, B1+B3: 20 for the threshold. B2a, capped B2a, B2c: 10 + 10;
* thresholds alpha = 0.10; 200 calibration draws (B2a: 4 correction draws x 50; B2c: 2 x 100).

    python experiments/visa_exploratory.py --object pcb1 [--probe]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lightshift import conformal, patchcore as pc, shifts                       # noqa: E402
from lightshift.methods import alignment as b2, invariant_bank as b1            # noqa: E402
from lightshift.metrics import channel_drift                                    # noqa: E402
from lightshift.pilot import transforms as pt                                   # noqa: E402
from lightshift.pilot.resources import commit_status                            # noqa: E402
from lightshift.splits import check_disjoint, split_scenes                      # noqa: E402

DATA = Path("C:/datasets/LightShift-PatchCore/VisA")
OUT = ROOT / "outputs" / "visa_exploratoire"
OBJECTS = ("candle", "macaroni1", "pcb1", "pcb4")
PILOT_OBJECTS = ("cashew", "chewinggum", "fryum", "pipe_fryum")
SIZES = {"bank": 150, "source_calibration": 20, "target_pool": 50}
N_ANOMALY = 60
ALPHA, PERCENTAGE, BUDGET, N_CORRECTION, CAP, SHRINKAGE = 0.10, 0.01, 20, 10, 2.0, 0.1
DRAWS = {"b2a": 4, "b2a_cap2": 4, "b2c": 2}
LIMIT_LEVEL = 2         # blur and perspective (QR6): one level only, for lack of time
MIN_COMMIT = 0.7e9      # stop before the page file is exhausted
LAYER_SPLIT = 512       # embedding columns 0-511 come from layer2, 512-1023 from layer3 (patchcore.embed_feature_maps)


# ------------------------------------------------------------------ numerical core (tested on synthetic features)
def patch_scores(features, bank, batch: int = 8) -> np.ndarray:
    """[N, P, D] features -> [N, P] squared distances to the nearest bank vector."""
    n, p, d = features.shape
    out = [pc.squared_l2_nearest(features[i:i + batch].reshape(-1, d), bank, 1)[0][:, 0].reshape(-1, p)
           for i in range(0, n, batch)]
    return np.concatenate(out)


def moments(features):
    """Per-image channel means and mean squares in float64: enough for the statistics of any subset."""
    x = [f.double() for f in features]
    return np.stack([f.mean(0).numpy() for f in x]), np.stack([f.square().mean(0).numpy() for f in x])


def statistics(mean, square) -> tuple[np.ndarray, np.ndarray]:
    m = mean.mean(0)
    return m, np.sqrt(np.clip(square.mean(0) - m**2, 0, None))


def affine(source, target, cap: float | None = None):
    """(gain, offset) of B2: x' = x * gain + offset; `cap` limits the gain (demo correction, outside the protocol)."""
    gain = b2._scale(source[1], target[1], b2.EPS)
    if cap is not None:
        gain = np.minimum(gain, cap)
    return torch.tensor(gain, dtype=torch.float32), torch.tensor(source[0] - target[0] * gain, dtype=torch.float32)


def instance_aligned(features, source) -> torch.Tensor:
    """B2b: every image is aligned with its own channel moments."""
    mean, square = moments(features)
    out = torch.empty_like(features)
    for i, f in enumerate(features):
        gain, offset = affine(source, (mean[i], np.sqrt(np.clip(square[i] - mean[i]**2, 0, None))))
        out[i] = f * gain + offset
    return out


def rates(pool, test, labels, n_cal: int, draws: int, rng) -> np.ndarray:
    """[draws, 3] = threshold, FPR, recall of the conformal threshold over random calibration sets."""
    rows = []
    for _ in range(draws):
        t = conformal.conformal_threshold(pool[rng.choice(len(pool), n_cal, replace=False)], ALPHA)
        flagged = conformal.is_defect(test, t)
        rows.append((t, flagged[labels == 0].mean(), flagged[labels == 1].mean()))
    return np.array(rows)


def light_plan(n_images: int, test_family: str | None):
    """One (family, level, direction) per source image; never the tested family."""
    family = test_family if test_family in shifts.LIGHTING_FAMILIES else None
    plan = b1.augmentation_plan(family)
    return [plan[i % len(plan)] for i in range(n_images)]


# ------------------------------------------------------------------ data
def groups_of(obj: str, seed: int) -> tuple[dict, dict]:
    if obj in PILOT_OBJECTS or obj not in OBJECTS:
        raise ValueError(f"{obj!r} is not an object of this study; the pilot objects {PILOT_OBJECTS} stay unseen")
    with (DATA / "split_csv" / "1cls.csv").open(newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["object"] == obj]
    train = [r["image"] for r in rows if r["split"] == "train" and r["label"] == "normal"]
    normal = sorted(r["image"] for r in rows if r["split"] == "test" and r["label"] == "normal")
    anomaly = {r["image"]: r["mask"] for r in rows if r["split"] == "test" and r["label"] == "anomaly"}
    order = np.random.default_rng(seed).permutation(sorted(anomaly))[:N_ANOMALY]
    groups = split_scenes(train, {k: n for k, n in SIZES.items() if k != "bank"}, seed, rest="bank")
    pick = np.random.default_rng([seed, 1]).permutation(len(groups["bank"]))[:SIZES["bank"]]
    groups["bank"] = [groups["bank"][i] for i in sorted(pick)]
    groups["test"] = normal + sorted(map(str, order))
    check_disjoint(groups)
    return groups, {i: anomaly.get(i) for i in groups["test"]}


class Embedder:
    def __init__(self):
        self.model, self.seconds, self.images = pc.PatchCore(pc.PatchCoreConfig()), 0.0, 0

    def __call__(self, pictures) -> torch.Tensor:
        """PIL 224 x 224 images (already shifted) -> [N, 784, 1024]."""
        out, start = [], time.perf_counter()
        for i in range(0, len(pictures), 8):
            x = torch.stack([pt._NORMALIZE(pt._TO_TENSOR(p)) for p in pictures[i:i + 8]])
            out.append(self.model.embed(x)[0].reshape(len(x), -1, 1024))
        self.seconds += time.perf_counter() - start
        self.images += len(pictures)
        return torch.cat(out)


# ------------------------------------------------------------------ one condition
def evaluate(pool, test, labels, source, source_cov, banks, limits, rng, with_coral: bool):
    """Scores, threshold draws and patch maps of every method for one condition."""
    scores, draws, maps, timing = {}, {}, {}, {}

    def fixed(name, pool_x, test_x, bank, aligned=False):
        t0 = time.perf_counter()
        p, t = (np.concatenate([patch_scores(instance_aligned(x[i:i + 8], source) if aligned else x[i:i + 8], bank)
                                for i in range(0, len(x), 8)]) for x in (pool_x, test_x))
        timing[name] = (time.perf_counter() - t0) / (len(p) + len(t))
        scores[name], maps[name] = t.max(1), t.astype(np.float32)
        flagged = conformal.is_defect(scores[name], limits[name])
        draws[name] = np.array([[limits[name], flagged[labels == 0].mean(), flagged[labels == 1].mean()]])
        draws[name + "+B3"] = rates(p.max(1), scores[name], labels, BUDGET, 200, rng)

    fixed("PatchCore", pool, test, banks["vanilla"])
    fixed("B1", pool, test, banks["b1"])
    fixed("B2b", pool, test, banks["vanilla"], aligned=True)
    fixed("B1+B2b", pool, test, banks["b1"], aligned=True)

    mean, square = moments(pool)
    for variant, n_draws in DRAWS.items():
        if variant == "b2c" and not with_coral:
            continue
        kept, fixed_rows, all_scores = [], [], []
        for d in range(n_draws):
            order = rng.permutation(len(pool))
            corr, rest = np.sort(order[:N_CORRECTION]), np.sort(order[N_CORRECTION:])
            target = statistics(mean[corr], square[corr])
            if variant == "b2c":
                cov = b2.estimate_statistics([pool[i].numpy() for i in corr], covariance=True).covariance
                matrix = b2._matrix_power(b2.shrink(cov, SHRINKAGE), -0.5, b2.EPS) @ source_cov
                m = torch.tensor(matrix, dtype=torch.float32)
                mu_t, mu_s = (torch.tensor(v, dtype=torch.float32) for v in (target[0], source[0]))

                def move(x, m=m, mu_t=mu_t, mu_s=mu_s):
                    return (x - mu_t) @ m + mu_s
            else:
                gain, offset = affine(source, target, CAP if variant == "b2a_cap2" else None)

                def move(x, gain=gain, offset=offset):
                    return x * gain + offset
            p = np.concatenate([patch_scores(move(pool[rest[i:i + 8]]), banks["vanilla"])
                                for i in range(0, len(rest), 8)]).max(1)
            t_maps = np.concatenate([patch_scores(move(test[i:i + 8]), banks["vanilla"])
                                     for i in range(0, len(test), 8)])
            t = t_maps.max(1)
            kept.append(rates(p, t, labels, BUDGET - N_CORRECTION, 200 // n_draws, rng))
            flagged = conformal.is_defect(t, limits["PatchCore"])
            fixed_rows.append((limits["PatchCore"], flagged[labels == 0].mean(), flagged[labels == 1].mean()))
            all_scores.append(t)
            if d == 0:
                maps[variant] = t_maps.astype(np.float32)
        scores[variant] = np.stack(all_scores)
        draws[variant], draws[variant + "+B3"] = np.array(fixed_rows), np.concatenate(kept)
    return scores, draws, maps, timing


def run(obj: str, seed: int = 0, conditions=None, probe: bool = False) -> None:
    folder = OUT / f"{obj}_s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    conditions = conditions or [c for c in pt.conditions() if c[0] not in shifts.LIMIT_FAMILIES or c[1] == LIMIT_LEVEL]
    groups, masks = groups_of(obj, seed)
    if probe:
        groups = {k: v[:24] if k != "test" else v[:12] + v[-12:] for k, v in groups.items()}
    labels = np.array([int(masks[i] is not None) for i in groups["test"]])
    t0 = time.perf_counter()
    crops = {g: [pt.canonical_image(Image.open(DATA / i)) for i in ids] for g, ids in groups.items()}
    print(f"{obj}: images lues en {time.perf_counter() - t0:.0f} s", flush=True)

    embed = Embedder()
    t0 = time.perf_counter()
    bank_x = embed(crops["bank"])
    mean, square = moments(bank_x)
    source = statistics(mean, square)
    outer = sum(f.double().T @ f.double() for f in bank_x).numpy() / (bank_x.shape[0] * bank_x.shape[1])
    source_cov = b2._matrix_power(b2.shrink(outer - np.outer(source[0], source[0]), SHRINKAGE), 0.5, b2.EPS)
    flat = bank_x.reshape(-1, bank_x.shape[2])
    budget = b1.vanilla_budget(len(flat), PERCENTAGE)
    vanilla = flat[torch.as_tensor(b1.coreset_with_budget(flat.numpy(), budget, seed))].clone()
    calibration = embed(crops["source_calibration"])
    calibration_b = instance_aligned(calibration, source)

    def limit(x, bank):
        return conformal.conformal_threshold(patch_scores(x, bank).max(1), ALPHA)

    limits = {"PatchCore": limit(calibration, vanilla), "B2b": limit(calibration_b, vanilla)}
    print(f"{obj}: banque {len(vanilla)} vecteurs, {time.perf_counter() - t0:.0f} s, seuils {limits}", flush=True)

    b1_banks = {}

    def b1_bank(family):
        key = family if family in shifts.LIGHTING_FAMILIES else None
        if key not in b1_banks:
            plan = light_plan(len(crops["bank"]), key)
            x = torch.empty(2 * len(flat), flat.shape[1])            # filled in place: one copy in memory
            x[:len(flat)] = flat
            step = 8 * bank_x.shape[1]
            for i in range(0, len(plan), 8):
                part = embed([b1.augment(im, *p) for im, p in zip(crops["bank"][i:i + 8], plan[i:i + 8])])
                x[len(flat) + i // 8 * step:][:part.shape[0] * part.shape[1]] = part.reshape(-1, flat.shape[1])
            bank = x[torch.as_tensor(b1.coreset_with_budget(x.numpy(), budget, seed))].clone()
            b1_banks[key] = (bank, limit(calibration, bank), limit(calibration_b, bank))
        return b1_banks[key]

    for k, (family, level) in enumerate(conditions):
        target = folder / f"{family}_{level}.npz"
        if target.exists() and not probe:
            continue
        if commit_status()["commit_available"] < MIN_COMMIT:
            raise MemoryError("commit memory below the safety margin: stopped, run again to resume")
        t0 = time.perf_counter()
        bank, limits["B1"], limits["B1+B2b"] = b1_bank(family)
        pool = embed([shifts.apply_shift(c, family, level) for c in crops["target_pool"]])
        test = embed([shifts.apply_shift(c, family, level) for c in crops["test"]])
        rng = np.random.default_rng([seed, k])
        scores, draws, maps, timing = evaluate(pool, test, labels, source, source_cov, {"vanilla": vanilla, "b1": bank},
                                               limits, rng, with_coral=family not in shifts.LIMIT_FAMILIES)
        pool_mean = moments(pool)[0].mean(0)
        part = {"layer2": slice(0, LAYER_SPLIT), "layer3": slice(LAYER_SPLIT, None)}
        drift = {n: channel_drift(pool_mean[s], source[0][s], source[1][s]) for n, s in part.items()}
        if not probe:
            tmp = folder / "en_cours.tmp.npz"
            np.savez_compressed(tmp, labels=labels, drift=np.array([drift["layer2"], drift["layer3"]]),
                                **{f"scores|{n}": v for n, v in scores.items()},
                                **{f"draws|{n}": v for n, v in draws.items()},
                                **{f"maps|{n}": v.astype(np.float32) for n, v in maps.items() if n != "b2c"})
            tmp.replace(target)
        free = commit_status()
        print(f"{obj} {family}-{level}: {time.perf_counter() - t0:.0f} s, memoire engageable "
              f"{free['commit_available'] / 1e9:.1f} Go, ms/image "
              f"{ {n: round(v * 1000, 1) for n, v in timing.items()} }", flush=True)
    record = {"status": "EXPLORATORY: before supervisor written confirmation (D16) and OSF registration (D19)",
              "object": obj, "seed": seed, "sizes": {k: len(v) for k, v in groups.items()}, "alpha": ALPHA,
              "percentage": PERCENTAGE, "bank_vectors": len(vanilla), "budget": BUDGET, "n_correction": N_CORRECTION,
              "cap": CAP, "shrinkage": SHRINKAGE, "draws": DRAWS, "groups": groups, "masks": masks,
              "embed_ms_per_image": 1000 * embed.seconds / embed.images, "embedded_images": embed.images}
    if not probe:
        (folder / "run.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"{obj}: termine, {record['embed_ms_per_image']:.0f} ms par image pour WRN50", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--object", required=True, choices=OBJECTS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--probe", action="store_true", help="24 images per group, 2 conditions, nothing written")
    args = parser.parse_args()
    run(args.object, args.seed, [("reference", 0), ("brightness", 2)] if args.probe else None, args.probe)
