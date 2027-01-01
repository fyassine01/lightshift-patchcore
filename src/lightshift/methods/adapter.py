"""B4 (OPTIONAL): learned feature adapter. Interface and design only; nothing here is trained by default.

Status: optional (docs/chunk08.md moves B4 to future work; docs/PROTOCOL.md: out of scope of v2.2).
This module fixes the interface so that B4 can be added later without touching the pipeline.

Design (docs/chunk02.md, "B4 (optionnelle)", and the collapse warning of the same chunk):
* A small residual module on FROZEN patch features: x' = x + W2 relu(W1 x), i.e. two 1x1 convolutions
  on the feature grid. W2 starts at zero, so the untrained adapter is the identity and B4 off == B4 on
  before training.
* Training signal: contrastive InfoNCE. Positive pair = the same normal source patch under two
  photometric augmentations (lightshift.methods.invariant_bank.augment); negatives = the other patches
  of the batch. Positives alone let the adapter collapse to a constant output.
* Data: source images only; the same leave-one-family-out rule as B1 applies to the augmentations.
* What varies in its ablation (docs/chunk05.md, item 6): hidden width and number of residual blocks.
* collapse_diagnostic() must be reported with any trained adapter.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

STATUS = "optional: interface and design only, not trained, not evaluated"


class FeatureAdapter(Protocol):
    name: str

    def transform(self, features: np.ndarray) -> np.ndarray:  # [P, D] -> [P, D]
        ...

    def record(self) -> dict:
        ...


class IdentityAdapter:
    name = "none"

    def transform(self, features):
        return np.asarray(features, dtype=np.float32)

    def record(self):
        return {"name": self.name, "status": "identity"}


def _torch():
    import torch
    return torch


class ResidualAdapter:
    """x + W2 relu(W1 x), W2 = 0 at initialisation (identity). Wraps a torch module."""

    name = "b4-residual"

    def __init__(self, dim: int, hidden: int = 64, blocks: int = 1, seed: int = 0):
        torch = _torch()
        gen = torch.Generator().manual_seed(seed)
        self.dim, self.hidden, self.blocks, self.seed = dim, hidden, blocks, seed
        layers = []
        for _ in range(blocks):
            down = torch.nn.Linear(dim, hidden)
            up = torch.nn.Linear(hidden, dim)
            with torch.no_grad():
                down.weight.copy_(torch.randn(hidden, dim, generator=gen) / dim**0.5)
                down.bias.zero_()
                up.weight.zero_()
                up.bias.zero_()
            layers.append(torch.nn.ModuleList([down, up]))
        self.module = torch.nn.ModuleList(layers)
        self.trained_steps = 0

    def forward(self, x):
        torch = _torch()
        for down, up in self.module:
            x = x + up(torch.relu(down(x)))
        return x

    def transform(self, features):
        torch = _torch()
        with torch.no_grad():
            return self.forward(torch.as_tensor(np.asarray(features, dtype=np.float32))).numpy()

    def parameters(self):
        return self.module.parameters()

    def record(self):
        return {"name": self.name, "dim": self.dim, "hidden": self.hidden, "blocks": self.blocks, "seed": self.seed,
                "trained_steps": self.trained_steps, "status": STATUS if not self.trained_steps else "trained (experimental)"}


def info_nce_loss(anchor, positive, temperature: float = 0.1):
    """InfoNCE with in-batch negatives: row i of `positive` is the positive of row i of `anchor`."""
    torch = _torch()
    a = torch.nn.functional.normalize(anchor, dim=1)
    p = torch.nn.functional.normalize(positive, dim=1)
    logits = a @ p.T / temperature
    return torch.nn.functional.cross_entropy(logits, torch.arange(len(a)))


def collapse_diagnostic(outputs) -> dict:
    """Mean per-channel std of adapter outputs; near 0 means collapse to a constant."""
    x = np.asarray(outputs, dtype=np.float64)
    std = x.std(0)
    return {"mean_channel_std": float(std.mean()), "min_channel_std": float(std.min()),
            "collapsed": bool(std.mean() < 1e-4)}
