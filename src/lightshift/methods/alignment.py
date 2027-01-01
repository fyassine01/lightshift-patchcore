"""B2: feature-statistics alignment, target -> source (docs/chunk02.md, docs/chunk07.md).

Variants (docs/chunk02.md, "Table rows"):
* ``b2a`` per-channel mean and standard deviation estimated on k target normal images
  (inspired by AdaBN; it rescales output features, it does not touch BatchNorm layers):
      x' = (x - mu_t) * sigma_s / sigma_t + mu_s
* ``b2b`` instance normalisation: the same map, with mu_t, sigma_t computed on the image itself
  (no target data; it can partly normalise away a large defect, Pan et al. 2018).
* ``b2c`` regularised covariance alignment inspired by CORAL, applied target -> source
  (the direction of docs/AUDIT.md D8; CORAL's authors transform source -> target):
      x' = (x - mu_t) C_t^{-1/2} C_s^{1/2} + mu_s,   C = (1 - lambda) C + lambda tr(C)/D I + eps I
  ``shrinkage`` (lambda) has no default: docs/AUDIT.md W14 leaves its value to the VisA selection.

Rules enforced here:
* Source statistics come from ALL source patches, before the coreset (docs/chunk07.md); they are
  passed in, never recomputed from a bank.
* Target images used to fit B2 are recorded by ID; lightshift.methods.threshold refuses to calibrate
  B3 on any of them (docs/chunk02.md, "B2 + B3: do not reuse the same images").
* Statistics use population moments (divide by N), accumulated in float64, as in
  lightshift.pilot.features.reconstruct.
* A channel whose standard deviation is <= ``eps`` is shifted but not rescaled (no division by zero).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

VARIANTS = ("none", "b2a", "b2b", "b2c")        # the frozen ablation (16 combinations) and the API
# Exploratory variant, never part of the 16-combination ablation nor accepted by the API:
# ``b2m`` "mixed source and target" statistics (docs/chunk03.md, QR3 consequences; docs/AUDIT.md
# milestone 4). Its target weight has no default (docs/DECISIONS_PENDING.md, D-B2m-weight).
EXPLORATORY_VARIANTS = ("b2m",)
ALL_VARIANTS = VARIANTS + EXPLORATORY_VARIANTS
EPS = 1e-6


@dataclass(frozen=True)
class ChannelStatistics:
    """Per-channel moments of a set of patch features."""

    mean: np.ndarray
    std: np.ndarray
    n_patches: int
    image_ids: tuple = ()
    covariance: np.ndarray | None = None

    @property
    def dim(self) -> int:
        return int(self.mean.shape[0])

    def summary(self) -> dict:
        return {"dim": self.dim, "n_patches": self.n_patches, "n_images": len(self.image_ids),
                "has_covariance": self.covariance is not None}


def estimate_statistics(blocks, image_ids=(), covariance: bool = False) -> ChannelStatistics:
    """Moments of the rows of every block ([P_i, D] arrays, one per image), float64 accumulation."""
    total = squares = outer = None
    count = 0
    n_blocks = 0
    for block in blocks:
        x = np.asarray(block, dtype=np.float64)
        if x.ndim != 2 or len(x) == 0:
            raise ValueError("each block must be a non-empty [patches, channels] array")
        if total is None:
            total, squares = np.zeros(x.shape[1]), np.zeros(x.shape[1])
            outer = np.zeros((x.shape[1], x.shape[1])) if covariance else None
        elif x.shape[1] != total.shape[0]:
            raise ValueError("blocks have different channel counts")
        total += x.sum(0)
        squares += np.square(x).sum(0)
        if covariance:
            outer += x.T @ x
        count += len(x)
        n_blocks += 1
    if count == 0:
        raise ValueError("no features")
    ids = tuple(map(str, image_ids))
    if ids and len(ids) != n_blocks:
        raise ValueError(f"{len(ids)} image ids for {n_blocks} blocks")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate image ids")
    mean = total / count
    std = np.sqrt(np.clip(squares / count - mean**2, 0, None))
    cov = outer / count - np.outer(mean, mean) if covariance else None
    return ChannelStatistics(mean, std, count, ids, cov)


def _matrix_power(cov: np.ndarray, power: float, eps: float) -> np.ndarray:
    values, vectors = np.linalg.eigh((cov + cov.T) / 2)
    values = np.clip(values, eps, None)
    return (vectors * values**power) @ vectors.T


def shrink(cov: np.ndarray, shrinkage: float, eps: float = EPS) -> np.ndarray:
    """(1 - lambda) C + lambda tr(C)/D I + eps I."""
    if not 0 <= shrinkage <= 1:
        raise ValueError("shrinkage must be in [0, 1]")
    d = cov.shape[0]
    return (1 - shrinkage) * cov + (shrinkage * np.trace(cov) / d + eps) * np.eye(d)


def _scale(source_std, target_std, eps):
    return np.where(target_std > eps, source_std / np.where(target_std > eps, target_std, 1.0), 1.0)


@dataclass
class Alignment:
    """Base class: identity. Subclasses set ``variant`` and ``needs_target``."""

    variant: str = "none"
    needs_target: bool = False
    eps: float = EPS
    source: ChannelStatistics | None = None
    target: ChannelStatistics | None = None
    params: dict = field(default_factory=dict)

    @property
    def target_ids(self) -> tuple:
        return self.target.image_ids if self.target is not None else ()

    def fit(self, source: ChannelStatistics, target_blocks=(), target_ids=()):
        """Store the source statistics and, if the variant needs them, estimate target statistics."""
        blocks = list(target_blocks)
        if self.needs_target and not blocks:
            raise ValueError(f"{self.variant} needs target normal images")
        if not self.needs_target and blocks:
            raise ValueError(f"{self.variant} uses no target images; passing some would misreport the budget")
        self.source = source
        if blocks:
            if not target_ids or len(target_ids) != len(blocks):
                raise ValueError("every target block needs its image id")
            self.target = estimate_statistics(blocks, target_ids, covariance=self.variant == "b2c")
            if self.target.dim != source.dim:
                raise ValueError("source and target channel counts differ")
        self._prepare()
        return self

    def _prepare(self):
        pass

    def transform(self, features) -> np.ndarray:
        """Align the patch features of ONE image ([P, D])."""
        return np.asarray(features, dtype=np.float32)

    def record(self) -> dict:
        return {"variant": self.variant, "needs_target": self.needs_target, "params": dict(self.params),
                "target_image_ids": list(self.target_ids),
                "n_target_patches": self.target.n_patches if self.target is not None else 0}


class NoAlignment(Alignment):
    def __init__(self):
        super().__init__(variant="none", needs_target=False)


class ChannelAlignment(Alignment):
    """B2a: per-channel mean and std of the target normals mapped onto the source ones."""

    def __init__(self, eps: float = EPS):
        super().__init__(variant="b2a", needs_target=True, eps=eps)

    def _prepare(self):
        self._scale = _scale(self.source.std, self.target.std, self.eps)

    def transform(self, features):
        x = np.asarray(features, dtype=np.float64)
        return ((x - self.target.mean) * self._scale + self.source.mean).astype(np.float32)


class InstanceAlignment(Alignment):
    """B2b: per-image, per-channel moments (over the image's own patches) mapped onto the source ones."""

    def __init__(self, eps: float = EPS):
        super().__init__(variant="b2b", needs_target=False, eps=eps)

    def transform(self, features):
        x = np.asarray(features, dtype=np.float64)
        mean, std = x.mean(0), x.std(0)
        return ((x - mean) * _scale(self.source.std, std, self.eps) + self.source.mean).astype(np.float32)


class CoralAlignment(Alignment):
    """B2c: regularised covariance alignment, target -> source."""

    def __init__(self, shrinkage: float, eps: float = EPS):
        if shrinkage is None or not 0 <= shrinkage <= 1:
            raise ValueError("b2c needs an explicit shrinkage in [0, 1] (docs/AUDIT.md W14)")
        super().__init__(variant="b2c", needs_target=True, eps=eps, params={"shrinkage": float(shrinkage)})

    def _prepare(self):
        if self.source.covariance is None:
            raise ValueError("b2c needs the source covariance (estimate_statistics(..., covariance=True))")
        lam = self.params["shrinkage"]
        cs = shrink(self.source.covariance, lam, self.eps)
        ct = shrink(self.target.covariance, lam, self.eps)
        self._matrix = _matrix_power(ct, -0.5, self.eps) @ _matrix_power(cs, 0.5, self.eps)

    def transform(self, features):
        x = np.asarray(features, dtype=np.float64)
        return ((x - self.target.mean) @ self._matrix + self.source.mean).astype(np.float32)


class MixedAlignment(Alignment):
    """B2m (exploratory): B2a with the moments of the POOLED source and target patch sets.

    With target weight w in (0, 1], the pooled moments are
        mu_m = w mu_t + (1 - w) mu_s
        var_m = w var_t + (1 - w) var_s + w (1 - w) (mu_t - mu_s)^2
    and x' = (x - mu_m) * sigma_s / sigma_m + mu_s. w = 1 is exactly B2a; w -> 0 tends to the identity.
    This follows the "BatchNorm, source and target mixed" idea reported by SPARC (docs/chunk03.md); the
    weight is an explicit parameter because the patch counts (source >> target) would otherwise make
    the pooled moments almost the source ones.
    """

    def __init__(self, mixed_weight: float, eps: float = EPS):
        if mixed_weight is None or not 0 < mixed_weight <= 1:
            raise ValueError("b2m needs an explicit target weight in (0, 1] (docs/DECISIONS_PENDING.md, D-B2m-weight)")
        super().__init__(variant="b2m", needs_target=True, eps=eps, params={"mixed_weight": float(mixed_weight)})

    def _prepare(self):
        w = self.params["mixed_weight"]
        s, t = self.source, self.target
        self._mean = w * t.mean + (1 - w) * s.mean
        var = w * t.std**2 + (1 - w) * s.std**2 + w * (1 - w) * (t.mean - s.mean) ** 2
        self._scale = _scale(s.std, np.sqrt(var), self.eps)

    def transform(self, features):
        x = np.asarray(features, dtype=np.float64)
        return ((x - self._mean) * self._scale + self.source.mean).astype(np.float32)


def restore(variant: str, source: ChannelStatistics, target: ChannelStatistics | None,
            shrinkage: float | None = None, eps: float = EPS, mixed_weight: float | None = None) -> Alignment:
    """Rebuild a fitted alignment from stored statistics (no image is re-read)."""
    a = make_alignment(variant, shrinkage, eps, mixed_weight=mixed_weight)
    if a.needs_target and target is None:
        raise ValueError(f"{variant} needs stored target statistics")
    a.source, a.target = source, (target if a.needs_target else None)
    a._prepare()
    return a


def make_alignment(variant: str, shrinkage: float | None = None, eps: float = EPS, *,
                   mixed_weight: float | None = None) -> Alignment:
    if variant == "b2m":
        return MixedAlignment(mixed_weight, eps)
    if variant == "none":
        return NoAlignment()
    if variant == "b2a":
        return ChannelAlignment(eps)
    if variant == "b2b":
        return InstanceAlignment(eps)
    if variant == "b2c":
        return CoralAlignment(shrinkage, eps)
    raise ValueError(f"unknown B2 variant {variant!r}; expected one of {VARIANTS}")
