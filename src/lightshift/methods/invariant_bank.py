"""B1: photometrically invariant memory bank at a fixed coreset budget.

Rules (docs/chunk02.md, docs/chunk05.md, frozen protocol P13):
* Augmentations come from the protocol's shift generator (lightshift.shifts): brightness, gamma,
  contrast, colour temperature and directional shading, levels 1-3, with the same parameters.
* "Leave one family out": a B1 bank evaluated on family F never contains F
  (shifts.leave_one_family_out / shifts.check_unseen). Colour temperature is skipped on
  greyscale images (it is refused by shifts.apply_shift).
* Fixed budget: B1 and vanilla banks have the SAME NUMBER OF PATCHES, the vanilla budget
  int(N_source_patches x coreset_percentage). A percentage of the augmented set would give B1 a
  bigger bank (docs/chunk05.md, ablation 2).
* The coreset is the authors' approximate greedy coreset (lightshift.patchcore), seeded globally.
* Ablation only: ``bank_families`` names the augmentation families explicitly (for example one family
  alone). The bank is still refused if it contains the tested family.

Directional shading: the protocol family ``shade`` is a left -> right ramp. As an augmentation-only
extension, ``shade_directions`` can add the same gains along other directions. The default is the
protocol direction only; any other direction is recorded in the bank record, and never used as a
test condition.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from lightshift import patchcore as pc
from lightshift import shifts

SHADE_DIRECTIONS = ("left_to_right", "right_to_left", "top_to_bottom", "bottom_to_top")
PROTOCOL_SHADE_DIRECTION = "left_to_right"


def vanilla_budget(n_source_patches: int, percentage: float) -> int:
    """Bank size of vanilla PatchCore: int(N x percentage), as patchcore.approximate_greedy_coreset."""
    if not 0 < percentage < 1:
        raise ValueError("percentage must be in (0, 1)")
    budget = int(n_source_patches * percentage)
    if budget < 1:
        raise ValueError("budget below one patch")
    return budget


def coreset_with_budget(features, budget: int, seed: int, starting_points: int = 10,
                        projection_dimension: int = 128) -> np.ndarray:
    """Indices of exactly `budget` rows chosen by the authors' approximate greedy coreset."""
    n = len(features)
    if not 1 <= budget < n:
        raise ValueError(f"budget {budget} must be in [1, {n})")
    percentage = (budget + 0.5) / n          # int(n * p) == budget, and p < 1
    pc.fix_seeds(seed)
    import torch
    idx = pc.approximate_greedy_coreset(torch.as_tensor(np.asarray(features, dtype=np.float32)), percentage,
                                        starting_points, projection_dimension)
    if len(idx) != budget:
        raise AssertionError(f"coreset returned {len(idx)} rows instead of {budget}")
    return idx


def canonical_families(bank_families) -> tuple[str, ...]:
    """Explicit bank families in protocol order; empty, repeated or unknown lists are refused."""
    if isinstance(bank_families, str):
        raise ValueError("bank_families must be a list of family names, not one string")
    wanted = list(bank_families)
    unknown = set(wanted) - set(shifts.LIGHTING_FAMILIES)
    if not wanted or unknown or len(set(wanted)) != len(wanted):
        raise ValueError(f"bank_families must be distinct names from {shifts.LIGHTING_FAMILIES}, got {wanted}")
    return tuple(f for f in shifts.LIGHTING_FAMILIES if f in wanted)


def augmentation_plan(test_family: str | None, greyscale: bool = False, levels=shifts.LEVELS,
                      families=shifts.LIGHTING_FAMILIES, shade_directions=(PROTOCOL_SHADE_DIRECTION,),
                      bank_families=None):
    """(family, level, direction) augmentations allowed in a B1 bank evaluated on `test_family`.

    ``test_family=None`` means a bank that is evaluated only on the reference condition; every family
    may then be used. The bank must never be evaluated on a family it contains (shifts.check_unseen).
    ``bank_families`` (ablation) replaces the leave-one-family-out list by an explicit one.
    """
    if bank_families is not None:
        allowed = canonical_families(bank_families)
        if test_family is not None:
            shifts.check_unseen(allowed, test_family)
    else:
        allowed = shifts.leave_one_family_out(test_family, families) if test_family is not None else tuple(families)
    unknown = set(shade_directions) - set(SHADE_DIRECTIONS)
    if unknown:
        raise ValueError(f"unknown shade direction(s) {sorted(unknown)}")
    plan = []
    for family in allowed:
        if family in shifts.COLOUR_ONLY and greyscale:
            continue
        for level in levels:
            if family == "shade":
                plan.extend(("shade", level, d) for d in shade_directions)
            else:
                plan.append((family, level, None))
    if test_family is not None:
        shifts.check_unseen([f for f, _, _ in plan], test_family)
    if bank_families is not None and not plan:
        raise ValueError(f"no augmentation left for bank_families {allowed}: the bank would be vanilla, not B1")
    return plan


def directional_shade(image: Image.Image, level: int, direction: str) -> Image.Image:
    """The protocol's shade gains along `direction`; left_to_right equals shifts.apply_shift exactly."""
    if direction == PROTOCOL_SHADE_DIRECTION:
        return shifts.apply_shift(image, "shade", level)
    if direction not in SHADE_DIRECTIONS:
        raise ValueError(f"unknown direction {direction!r}")
    params = shifts.PARAMETERS["shade"][level]
    rgb = image.convert("RGB")
    x = np.asarray(rgb).astype(np.float32) / 255
    if direction == "right_to_left":
        x *= np.linspace(params["right_gain"], params["left_gain"], rgb.width)[None, :, None]
    elif direction == "top_to_bottom":
        x *= np.linspace(params["left_gain"], params["right_gain"], rgb.height)[:, None, None]
    else:
        x *= np.linspace(params["right_gain"], params["left_gain"], rgb.height)[:, None, None]
    return Image.fromarray((np.clip(x, 0, 1) * 255).round().astype(np.uint8))


def augment(image: Image.Image, family: str, level: int, direction: str | None = None) -> Image.Image:
    if family == "shade":
        return directional_shade(image, level, direction or PROTOCOL_SHADE_DIRECTION)
    return shifts.apply_shift(image, family, level)


@dataclass
class BankRecord:
    method: str
    budget: int
    n_pool_patches: int
    n_source_images: int
    n_source_patches: int
    seed: int
    test_family: str | None = None
    augmentations: list = field(default_factory=list)
    build_seconds: float = 0.0
    embed_seconds: float = 0.0
    coreset_seconds: float = 0.0
    source_image_ids: list = field(default_factory=list)

    @property
    def families(self) -> tuple[str, ...]:
        """Augmentation families really in the bank's pool, in protocol order; empty for vanilla."""
        present = {a[0] for a in self.augmentations}
        return tuple(f for f in shifts.LIGHTING_FAMILIES if f in present)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def build_banks(images, image_ids, backbone, *, percentage: float, seed: int, test_family: str | None,
                greyscale: bool = False, shade_directions=(PROTOCOL_SHADE_DIRECTION,), with_b1: bool = True,
                bank_families=None, budget: int | None = None):
    """Vanilla and B1 banks with the same patch budget, plus the source features for B2 statistics.

    ``budget`` (ablation) sets the number of bank vectors directly, in place of int(N x percentage).

    Returns a dict with ``source_features`` (list of [P, D] per image, BEFORE any coreset; used for the
    B2 source statistics), ``vanilla`` = (bank, BankRecord) and, if ``with_b1``, ``b1`` = (bank, BankRecord).
    """
    ids = list(map(str, image_ids))
    if len(ids) != len(images) or len(set(ids)) != len(ids):
        raise ValueError("one unique id per source image")
    t0 = time.perf_counter()
    source = [backbone(im)[0] for im in images]
    embed_source = time.perf_counter() - t0
    pool = np.concatenate(source)
    budget = vanilla_budget(len(pool), percentage) if budget is None else budget
    t1 = time.perf_counter()
    v_idx = coreset_with_budget(pool, budget, seed)
    v_core = time.perf_counter() - t1
    out = {"source_features": source, "budget": budget,
           "vanilla": (pool[v_idx], BankRecord("vanilla", budget, len(pool), len(ids), len(pool), seed, None, [],
                                                embed_source + v_core, embed_source, v_core, ids))}
    if with_b1:
        plan = augmentation_plan(test_family, greyscale, shade_directions=shade_directions,
                                 bank_families=bank_families)
        t2 = time.perf_counter()
        augmented = [backbone(augment(im, f, lvl, d))[0] for im in images for f, lvl, d in plan]
        b1_pool = np.concatenate([pool] + augmented)
        embed_b1 = time.perf_counter() - t2 + embed_source
        t3 = time.perf_counter()
        b_idx = coreset_with_budget(b1_pool, budget, seed)
        b_core = time.perf_counter() - t3
        out["b1"] = (b1_pool[b_idx], BankRecord("B1", budget, len(b1_pool), len(ids), len(pool), seed, test_family,
                                                [list(p) for p in plan], embed_b1 + b_core, embed_b1, b_core, ids))
    return out
