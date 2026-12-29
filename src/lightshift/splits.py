"""Disjoint data groups, split by scene (docs/chunk04.md "Problem 3", docs/chunk06.md, docs/chunk10.md).

Vocabulary
* scene: the physical object that may appear several times (several lightings, views or synthetic
  shifts). MVTec AD + synthetic shifts: the original image. M2AD: the specimen. A scene belongs
  to exactly one group, under every lighting.
* Required groups: "bank" (memory bank, source lighting), "correction" (B2 statistics),
  "calibration" (B3 threshold), "test". Optional: "source_calibration" (fixed source threshold of
  the vanilla baseline), "validation". The correction and calibration images of one run are drawn
  from one "target_pool" of normal scenes, and are disjoint from each other inside every draw.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from lightshift.conformal import min_calibration_size

REQUIRED_GROUPS = ("bank", "correction", "calibration", "test")
KNOWN_GROUPS = REQUIRED_GROUPS + ("source_calibration", "validation", "target_pool")


class LeakageError(ValueError):
    """A scene or an image appears in two groups."""


def split_scenes(scene_ids, sizes: dict, seed: int, rest: str | None = None) -> dict:
    """Assign whole scenes to groups.

    `sizes` maps a group to a number of scenes. If `rest` names a group, it receives every scene
    left over. The permutation depends only on the sorted set of scene IDs and on `seed`.
    """
    scenes = sorted(set(map(str, scene_ids)))
    unknown = set(sizes) - set(KNOWN_GROUPS) | ({rest} - set(KNOWN_GROUPS) if rest else set())
    if unknown:
        raise ValueError(f"unknown groups {sorted(unknown)}")
    if any(int(v) < 0 for v in sizes.values()):
        raise ValueError("group sizes must be >= 0")
    needed = sum(int(v) for v in sizes.values())
    if needed > len(scenes):
        raise ValueError(f"{needed} scenes requested, only {len(scenes)} available")
    order = np.random.default_rng(seed).permutation(len(scenes))
    out, start = {}, 0
    for group, size in sizes.items():
        out[group] = sorted(scenes[i] for i in order[start : start + int(size)])
        start += int(size)
    if rest:
        out[rest] = sorted(out.get(rest, []) + [scenes[i] for i in order[start:]])
    check_disjoint(out)
    return out


def check_disjoint(groups: dict) -> None:
    """Raise LeakageError if any scene (or image) ID belongs to two groups."""
    owner = {}
    for group, ids in groups.items():
        for i in ids:
            if i in owner and owner[i] != group:
                raise LeakageError(f"{i!r} is in both {owner[i]!r} and {group!r}")
            owner[i] = group


def check_manifest(rows, require=REQUIRED_GROUPS) -> None:
    """Check a manifest (dicts with image_id, scene_id, group).

    Every image has one group, every scene has one group, required groups are present.
    `require` may be shortened for pool-based manifests where correction/calibration are drawn later.
    """
    image_group, scene_group = {}, {}
    for r in rows:
        img, scene, group = str(r["image_id"]), str(r["scene_id"]), str(r["group"])
        if group not in KNOWN_GROUPS:
            raise ValueError(f"unknown group {group!r}")
        if image_group.setdefault(img, group) != group:
            raise LeakageError(f"image {img!r} is in two groups")
        if scene_group.setdefault(scene, group) != group:
            raise LeakageError(f"scene {scene!r} is in {scene_group[scene]!r} and {group!r}")
    missing = set(require) - set(scene_group.values())
    if missing:
        raise ValueError(f"missing groups {sorted(missing)}")


def assign_images(records, scene_groups: dict) -> list[dict]:
    """Manifest rows for records (dicts with image_id and scene_id) given a scene -> group mapping."""
    owner = {s: g for g, scenes in scene_groups.items() for s in scenes}
    rows = []
    for r in records:
        scene = str(r["scene_id"])
        if scene not in owner:
            raise ValueError(f"scene {scene!r} has no group")
        rows.append({**r, "image_id": str(r["image_id"]), "scene_id": scene, "group": owner[scene]})
    check_manifest(rows, require=())
    return rows


def allocations(n_total: int, alpha: float, n_cal_values=None) -> list[tuple[int, int]]:
    """Valid (n_correction, n_calibration) pairs for a total budget of n target normal images.

    n_calibration >= min_calibration_size(alpha) (9 at alpha = 10 %). n_correction = 0 is
    "calibration only" (B3 alone). Without `n_cal_values`, every valid split is returned.
    """
    minimum = min_calibration_size(alpha)
    if n_total < minimum:
        raise ValueError(f"budget {n_total} < minimum calibration size {minimum} at alpha={alpha}")
    values = range(minimum, n_total + 1) if n_cal_values is None else n_cal_values
    out = []
    for n_cal in values:
        if not minimum <= int(n_cal) <= n_total:
            raise ValueError(f"n_cal={n_cal} outside [{minimum}, {n_total}]")
        out.append((n_total - int(n_cal), int(n_cal)))
    return sorted(set(out))


def draw_allocation(pool_scenes, n_correction: int, n_calibration: int, rng: np.random.Generator):
    """Draw disjoint correction and calibration scenes from the target pool."""
    pool = sorted(set(map(str, pool_scenes)))
    if n_correction < 0 or n_calibration < 0:
        raise ValueError("sizes must be >= 0")
    if n_correction + n_calibration > len(pool):
        raise ValueError(f"pool has {len(pool)} scenes, {n_correction + n_calibration} requested")
    chosen = rng.choice(len(pool), n_correction + n_calibration, replace=False)
    correction = sorted(pool[i] for i in chosen[:n_correction])
    calibration = sorted(pool[i] for i in chosen[n_correction:])
    check_disjoint({"correction": correction, "calibration": calibration})
    return correction, calibration


def write_manifest(path, rows) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
    return path


def read_manifest(path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def group_counts(rows) -> dict:
    counts = defaultdict(lambda: {"images": 0, "scenes": set()})
    for r in rows:
        counts[r["group"]]["images"] += 1
        counts[r["group"]]["scenes"].add(r["scene_id"])
    return {g: {"images": v["images"], "scenes": len(v["scenes"])} for g, v in counts.items()}


def specimen_feasibility(n_specimens: int, budget: int, *, pool_extra: int = 10,
                         source_calibration_min: int = 9, bank_min: int = 5, test_min: int = 5) -> dict:
    """Can one category supply disjoint specimen groups for budget n?

    Groups, disjoint by specimen: bank, source calibration, target pool
    (n + pool_extra specimens, protocol rule) and test normals. The bank and
    the test normals share what is left after the pool and the source
    calibration. Returns the sizes and whether every minimum is met; an
    infeasible cell is reported NOT RUN, never run with smaller groups.
    """
    pool = budget + pool_extra
    left = n_specimens - pool - source_calibration_min
    valid = left >= bank_min + test_min
    bank = max(bank_min, left // 2) if valid else None
    return {
        "budget": budget, "specimens": n_specimens, "target_pool": pool,
        "source_calibration": source_calibration_min, "left_for_bank_and_test": left,
        "valid": valid, "bank": bank, "test_normals": (left - bank) if valid else None,
        "status": "RUN" if valid else "NOT RUN (too few specimens)",
    }
