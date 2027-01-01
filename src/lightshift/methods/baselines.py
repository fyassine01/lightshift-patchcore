"""Simple baselines T1-T4 (docs/chunk05.md, "Baselines to add"; docs/AUDIT.md, milestone 4).

    T1  bank built only from the n target normal images
    T2  source bank + target patches added (docs/chunk10.md: "the baseline to beat")
    T3  image correction before the network: grey-world (T3gw) or histogram matching (T3hm)
    T4  simple threshold: mean + 3 standard deviations of the target normal scores

Rules (frozen protocol P3, P5; docs/chunk02.md):
* Every method gets the same n target images (P3). T1 and T2 use their correction group to build the
  bank, exactly where B2a/B2c use it to estimate statistics; the calibration group stays disjoint (P5).
* T1/T2 bank budgets have NO default (docs/DECISIONS_PENDING.md, D-T1-budget / D-T2-budget):
    T1 ``vanilla``     the same number of rows as the vanilla source bank (equal memory), capped below
                       the number of target patches; ``percentage``  the vanilla coreset percentage of
                       the target patches.
    T2 ``append``      the vanilla bank plus a coreset of the target patches at the vanilla percentage
                       (the bank grows: reported, never hidden); ``vanilla``  one coreset of the pooled
                       source and target patches at the vanilla budget (equal memory).
* T3 needs no target image: the correction is applied to EVERY image the detector sees (bank,
  source calibration, target groups, test), so bank and test live in the same image space.
  Histogram matching maps each channel to the pooled histogram of the bank's source images.
* T4 is not a conformal threshold and gives no FPR guarantee; it is reported as a baseline for what B3
  adds. It uses the sample standard deviation (ddof = 1) and needs at least 2 calibration images.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from lightshift.methods import invariant_bank as b1

CORRECTIONS = ("none", "t1", "t2", "t3gw", "t3hm")
TARGET_BANK_CORRECTIONS = ("t1", "t2")
IMAGE_CORRECTIONS = ("t3gw", "t3hm")
T1_BUDGETS = ("vanilla", "percentage")
T2_MODES = ("append", "vanilla")
LABELS = {"t1": "T1", "t2": "T2", "t3gw": "T3gw", "t3hm": "T3hm"}
T4_K = 3.0
T4_DDOF = 1


# ----------------------------------------------------------------------------- T3: image corrections
def grey_world(image: Image.Image) -> Image.Image:
    """Scale each RGB channel so that its mean equals the image's mean grey level (identity on greyscale)."""
    rgb = image.convert("RGB")
    x = np.asarray(rgb, dtype=np.float64)
    means = x.reshape(-1, 3).mean(0)
    if np.allclose(means, means[0]) or means.min() <= 0:
        return rgb
    x = x * (means.mean() / means)
    return Image.fromarray(np.clip(x, 0, 255).round().astype(np.uint8))


class HistogramMatcher:
    """Per-channel histogram matching of every image to the pooled histogram of the source images."""

    def __init__(self):
        self.reference_cdf = None
        self.n_reference_images = 0

    def fit(self, images):
        counts = np.zeros((3, 256))
        n = 0
        for im in images:
            x = np.asarray(im.convert("RGB"))
            for c in range(3):
                counts[c] += np.bincount(x[..., c].ravel(), minlength=256)
            n += 1
        if n == 0:
            raise ValueError("histogram matching needs source images")
        self.reference_cdf = np.cumsum(counts, 1) / counts.sum(1, keepdims=True)
        self.n_reference_images = n
        return self

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.reference_cdf is None:
            raise RuntimeError("fit() the reference histogram on the source images first")
        x = np.asarray(image.convert("RGB"))
        out = np.empty_like(x)
        levels = np.arange(256)
        for c in range(3):
            h = np.bincount(x[..., c].ravel(), minlength=256).astype(np.float64)
            cdf = np.cumsum(h) / h.sum()
            mapping = np.interp(cdf, self.reference_cdf[c], levels)
            out[..., c] = np.clip(mapping.round(), 0, 255).astype(np.uint8)[x[..., c]]
        return Image.fromarray(out)


class CorrectedBackbone:
    """``backbone(correct(image))``: T3 applied in front of the feature extractor, for every image."""

    def __init__(self, backbone, correct, name: str):
        self.backbone, self.correct, self.name = backbone, correct, name
        self.version = f"{getattr(backbone, 'version', type(backbone).__name__)}+{name}"

    def __call__(self, image):
        return self.backbone(self.correct(image))


def image_correction(kind: str, source_images):
    if kind == "t3gw":
        return grey_world
    if kind == "t3hm":
        return HistogramMatcher().fit(source_images)
    raise ValueError(f"unknown image correction {kind!r}")


# ----------------------------------------------------------------------------- T1 / T2: target banks
@dataclass
class TargetBankRecord:
    method: str
    rule: str
    rows: int
    vanilla_rows: int
    n_target_images: int
    n_target_patches: int
    target_image_ids: list = field(default_factory=list)
    build_seconds: float = 0.0

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def t1_bank(target_features, *, rule: str, vanilla_rows: int, percentage: float, seed: int) -> np.ndarray:
    """T1: a bank made only of target patches."""
    pool = np.concatenate(target_features)
    if rule == "vanilla":
        budget = min(vanilla_rows, len(pool) - 1)
    elif rule == "percentage":
        budget = b1.vanilla_budget(len(pool), percentage)
    else:
        raise ValueError(f"T1 budget rule must be one of {T1_BUDGETS} (no default)")
    return pool[b1.coreset_with_budget(pool, budget, seed)]


def t2_bank(source_bank, source_pool, target_features, *, mode: str, percentage: float, seed: int) -> np.ndarray:
    """T2: source bank plus target patches."""
    target = np.concatenate(target_features)
    if mode == "append":
        added = target[b1.coreset_with_budget(target, b1.vanilla_budget(len(target), percentage), seed)]
        return np.concatenate([source_bank, added])
    if mode == "vanilla":
        pool = np.concatenate([source_pool, target])
        return pool[b1.coreset_with_budget(pool, len(source_bank), seed)]
    raise ValueError(f"T2 mode must be one of {T2_MODES} (no default)")


# ----------------------------------------------------------------------------- T4: mean + 3 std
@dataclass(frozen=True)
class SimpleThreshold:
    """T4 threshold record. Not conformal: no FPR guarantee."""

    threshold: float
    mean: float
    std: float
    n: int
    k_std: float
    ddof: int
    scores: tuple
    image_ids: tuple
    rule: str = "mean + k * std of the target normal calibration scores (T4, docs/chunk05.md)"
    guarantee: str = "none"

    def record(self) -> dict:
        out = dict(self.__dict__)
        out["scores"], out["image_ids"] = list(self.scores), list(self.image_ids)
        return out


def t4_threshold(scores, image_ids, k_std: float = T4_K, ddof: int = T4_DDOF) -> SimpleThreshold:
    s = np.asarray(scores, dtype=float)
    if len(s) < 2:
        raise ValueError("T4 needs at least 2 calibration scores")
    if len(image_ids) != len(s):
        raise ValueError("one image id per score")
    mean, std = float(s.mean()), float(s.std(ddof=ddof))
    order = np.argsort(s, kind="stable")
    return SimpleThreshold(mean + k_std * std, mean, std, len(s), float(k_std), int(ddof),
                           tuple(float(v) for v in s[order]), tuple(str(image_ids[i]) for i in order))
