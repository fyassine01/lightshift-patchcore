"""Build a restartable bottle feature cache in outputs/compact, excluded from git publication."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from lightshift.calibration import read
from lightshift.imaging import Encoder, FAMILIES, shift
from lightshift.paths import BOTTLE_SPLITS_CSV, COMPACT_CACHE_DIR


def inputs(root):
    roles = {r["image_path"]: r["role"] for r in read(BOTTLE_SPLITS_CSV)}
    roles.update({p.relative_to(root).as_posix(): "test" for p in sorted((root / "test").glob("*/*.png"))})
    return roles


def build(root, cache=COMPACT_CACHE_DIR):
    cache.mkdir(parents=True, exist_ok=True)
    roles = inputs(root)
    (cache / "roles.json").write_text(json.dumps(roles), encoding="utf8")
    net = Encoder()
    torch.set_num_threads(3)
    conditions = (
        [("clean", 0)]
        + [(f, l) for f in FAMILIES for l in (1, 2, 3)]
        + [("blur", 2), ("perspective", 2)]
    )
    for family, level in conditions:
        target = cache / f"{family}_{level}.npz"
        if target.exists():
            continue
        paths = [p for p, r in roles.items() if r != "bank" or level in (0, 2)]
        chunks = []
        for i in range(0, len(paths), 4):
            images = []
            for p in paths[i : i + 4]:
                with Image.open(root / p) as image:
                    images.append(shift(image.convert("RGB"), family, level))
            chunks.append(net.compact(images))
        tmp = target.with_suffix(".tmp.npz")
        np.savez(tmp, paths=np.array(paths), x=np.concatenate(chunks))
        tmp.replace(target)
        print(target.stem, len(paths), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="MVTec AD parent")
    p.add_argument("--cache", type=Path, default=COMPACT_CACHE_DIR)
    a = p.parse_args()
    build(a.root / "bottle", a.cache)
