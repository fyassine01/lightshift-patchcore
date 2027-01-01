"""Synthetic images and a toy feature extractor, for tests, the demo and the mock API only.

Nothing here touches a benchmark dataset. The images are procedural textures; the "backbone"
is a fixed random projection of image cells followed by a ReLU, so that photometric shifts
(lightshift.shifts) change the per-channel feature statistics, as a CNN's would. Results
obtained with this module say nothing about PatchCore on real images.

Backbone contract (shared with any real backbone adapter, see pipeline.Backbone):
    backbone(image: PIL.Image) -> (features float32 [h*w, D], grid (h, w))
"""
from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image

from lightshift import patchcore as pc

SYNTHETIC_PRODUCT = "synthetic-texture"


class ToyBackbone:
    """Deterministic cell features: relu(W @ cell + b) on non-overlapping `cell` x `cell` RGB cells."""

    def __init__(self, dim: int = 16, cell: int = 8, image_size: int = 64, seed: int = 0):
        if image_size % cell:
            raise ValueError("image_size must be a multiple of cell")
        rng = np.random.default_rng(seed)
        n_in = cell * cell * 3
        self.dim, self.cell, self.image_size, self.seed = dim, cell, image_size, seed
        self.weights = (rng.standard_normal((n_in, dim)) / np.sqrt(n_in)).astype(np.float32)
        self.bias = (0.1 * rng.standard_normal(dim)).astype(np.float32)
        self.grid = (image_size // cell, image_size // cell)

    @property
    def version(self) -> str:
        digest = hashlib.sha256(self.weights.tobytes() + self.bias.tobytes()).hexdigest()[:12]
        return f"toy-{self.dim}d-{self.cell}px-{self.image_size}-{digest}"

    def __call__(self, image: Image.Image):
        rgb = image.convert("RGB")
        if rgb.size != (self.image_size, self.image_size):
            rgb = rgb.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        x = np.asarray(rgb, dtype=np.float32) / 255.0
        h, w = self.grid
        c = self.cell
        cells = x.reshape(h, c, w, c, 3).transpose(0, 2, 1, 3, 4).reshape(h * w, c * c * 3)
        features = np.maximum(cells @ self.weights + self.bias, 0.0)
        return features.astype(np.float32), self.grid


class ToyLayeredBackbone:
    """Two-level toy network for the layer ablation (A1): a 1/32 scale model of WRN50's layer2 and layer3.

    layer2: 16 channels on a fine grid (the ToyBackbone features). layer3: 32 channels on a grid twice
    coarser, computed from layer2. The maps go through the project's own ``patchcore.embed_feature_maps``
    (3 x 3 patches, alignment to the first layer's grid, pooling), so the patch counts behave as in WRN50:
    layer3 alone has four times fewer patches, and every setting ends with the same vector dimension.
    The weights do not depend on ``layers``: the three settings differ only by the layers used.
    """

    LAYERS = ("layer2", "layer3")
    DIM = 32                                            # WRN50: 1024

    def __init__(self, layers=LAYERS, image_size: int = 64, seed: int = 0):
        layers = tuple(layers)
        if not layers or layers != tuple(x for x in self.LAYERS if x in layers):
            raise ValueError(f"layers must be a non-empty selection of {self.LAYERS}, in this order; got {layers}")
        self.layers = layers
        self._layer2 = ToyBackbone(dim=16, cell=8, image_size=image_size, seed=seed)
        if self._layer2.grid[0] % 2:
            raise ValueError("the layer2 grid must have an even size")
        rng = np.random.default_rng([seed, 3])
        self._w3 = (rng.standard_normal((4 * 16, 32)) / np.sqrt(4 * 16)).astype(np.float32)
        self._b3 = (0.1 * rng.standard_normal(32)).astype(np.float32)
        self.config = pc.PatchCoreConfig(layers=layers, imagesize=image_size, pretrain_embed_dimension=self.DIM,
                                         target_embed_dimension=self.DIM)
        h, w = self._layer2.grid
        self.grid = (h, w) if layers[0] == "layer2" else (h // 2, w // 2)

    @property
    def patches_per_image(self) -> int:
        return self.grid[0] * self.grid[1]

    @property
    def version(self) -> str:
        digest = hashlib.sha256(self._w3.tobytes() + self._b3.tobytes()).hexdigest()[:12]
        return f"toy2-{'+'.join(self.layers)}-{self.DIM}d-{digest}-{self._layer2.version}"

    def feature_maps(self, image: Image.Image) -> dict:
        """Raw maps of both layers, [C, h, w]."""
        f2, (h, w) = self._layer2(image)
        blocks = f2.reshape(h // 2, 2, w // 2, 2, -1).transpose(0, 2, 1, 3, 4).reshape(h * w // 4, -1)
        f3 = np.maximum(blocks @ self._w3 + self._b3, 0.0).astype(np.float32)
        return {"layer2": f2.reshape(h, w, -1).transpose(2, 0, 1), "layer3": f3.reshape(h // 2, w // 2, -1).transpose(2, 0, 1)}

    def __call__(self, image: Image.Image):
        import torch
        maps = self.feature_maps(image)
        features, grid = pc.embed_feature_maps([torch.from_numpy(maps[x].copy())[None] for x in self.layers], self.config)
        return features.numpy(), grid


def texture(rng: np.random.Generator, size: int = 64) -> np.ndarray:
    """Smooth random RGB texture in [0, 1], [size, size, 3]."""
    yy, xx = np.mgrid[0:size, 0:size] / size
    base = np.zeros((size, size, 3))
    for _ in range(4):
        fx, fy = rng.uniform(1, 4, size=2)
        phase = rng.uniform(0, 2 * np.pi)
        colour = rng.uniform(0.05, 0.15, size=3)
        base += np.sin(2 * np.pi * (fx * xx + fy * yy) + phase)[..., None] * colour
    base += np.array([0.55, 0.5, 0.45]) + 0.02 * rng.standard_normal((size, size, 3))
    return np.clip(base, 0, 1)


def add_defect(x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Dark or bright elliptical blob. Returns (image, boolean mask)."""
    size = x.shape[0]
    cy, cx = rng.uniform(0.2, 0.8, size=2) * size
    ry, rx = rng.uniform(0.06, 0.14, size=2) * size
    yy, xx = np.mgrid[0:size, 0:size]
    mask = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
    out = x.copy()
    out[mask] = np.clip(out[mask] + rng.choice([-0.35, 0.35]) + 0.05 * rng.standard_normal((mask.sum(), 3)), 0, 1)
    return out, mask


def to_image(x: np.ndarray) -> Image.Image:
    return Image.fromarray((np.clip(x, 0, 1) * 255).round().astype(np.uint8))


def synthetic_set(n: int, seed: int, defective: bool = False, size: int = 64, prefix: str = "syn"):
    """n synthetic images: list of (image_id, PIL image, mask or None). Same seed -> same images."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        x = texture(rng, size)
        mask = None
        if defective:
            x, mask = add_defect(x, rng)
        out.append((f"{prefix}-{seed}-{'d' if defective else 'n'}{i:04d}", to_image(x), mask))
    return out


def image_sha256(image: Image.Image) -> str:
    rgb = image.convert("RGB")
    return hashlib.sha256(repr(rgb.size).encode() + rgb.tobytes()).hexdigest()
