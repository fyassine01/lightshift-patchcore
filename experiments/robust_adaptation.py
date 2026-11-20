"""Local compact reproduction of robust Sinkhorn adaptation (Liao et al., 2025)."""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from lightshift.calibration import cutoff, flatten, save_csv, select_coreset
from lightshift.imaging import Encoder, shift
from lightshift.paths import COMPACT_CACHE_DIR, RESULTS_COMPACT_DIR, ROOT_DIR

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.compact_study import Dataset, maps, metrics


def assignment(cost, epsilon=0.05, steps=30):
    logk = -cost.detach() / epsilon
    v = torch.zeros(cost.shape[1])
    for _ in range(steps):
        u = -np.log(cost.shape[0]) - torch.logsumexp(logk + v, 1)
        v = -np.log(cost.shape[1]) - torch.logsumexp(logk + u[:, None], 0)
    logplan = logk + u[:, None] + v
    mask = torch.zeros_like(cost, dtype=torch.bool)
    mask.scatter_(1, logplan.argmax(1)[:, None], True)
    mask.scatter_(0, logplan.argmax(0)[None, :], True)
    return mask


def main(root, cache=COMPACT_CACHE_DIR):
    torch.set_num_threads(2)
    data = Dataset(cache)
    clean = data.load("clean_0")
    pts = flatten(clean["bank"])
    bank = pts[select_coreset(pts, len(pts) // 100, 42)]
    threshold = cutoff(maps(clean["source_cal"], bank).max(1).tolist())
    encoder = Encoder()
    encoder.net.requires_grad_(False)
    for m in encoder.net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.weight.requires_grad_(True)
            m.bias.requires_grad_(True)
    opt = torch.optim.Adam([p for p in encoder.net.parameters() if p.requires_grad], lr=1e-4)
    rng = np.random.default_rng(42)
    ch = np.r_[rng.choice(512, 48, replace=False), 512 + rng.choice(1024, 48, replace=False)]
    target = random.Random(42).sample(data.names["target_b2_pool"], 20)

    def load(p):
        with Image.open(root / "bottle" / p) as pic:
            return shift(pic.convert("RGB"), "brightness", 2)

    for start in range(0, 20, 4):
        batch = torch.stack(
            [encoder.transform(load(p).rotate(90 * (i % 4))) for i, p in enumerate(target[start : start + 4])]
        )
        features = encoder.net(batch)
        a = F.avg_pool2d(features["mid"], 3, 1, 1)
        b = F.interpolate(
            F.avg_pool2d(features["deep"], 3, 1, 1),
            size=a.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        z = F.adaptive_avg_pool2d(torch.cat([a, b], 1)[:, ch], (8, 8)).permute(0, 2, 3, 1).reshape(-1, 96)
        c = torch.cdist(z, torch.from_numpy(bank))
        opt.zero_grad()
        c[assignment(c)].mean().backward()
        opt.step()
    scores = []
    for p in data.names["test"]:
        scores.append(maps(encoder.compact([load(p)]), bank).max())
    save_csv(
        RESULTS_COMPACT_DIR / "robust_sinkhorn.csv",
        [dict(condition="brightness_2", method="robust_sinkhorn_local", **metrics(data.y, np.array(scores), threshold))],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=COMPACT_CACHE_DIR)
    a = p.parse_args()
    main(a.root, a.cache)
