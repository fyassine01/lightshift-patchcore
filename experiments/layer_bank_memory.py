"""Ablation A1: bank dimensions and memory of the real WRN50 PatchCore for layer2, layer3 and both.

    python experiments/layer_bank_memory.py --out outputs/layer_bank_memory.json

Random weights and images generated in memory: no benchmark file, no pretrained weights, no accuracy. It
measures what the layer choice does to vector dimension, candidate patches and bytes, with the SAME number
of bank vectors in the three settings. Refuses to overwrite an existing output file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from lightshift import patchcore as pc  # noqa: E402
from lightshift.methods import invariant_bank as b1  # noqa: E402
from lightshift.methods import toy  # noqa: E402
from lightshift.methods.pipeline import PatchCoreBackbone  # noqa: E402
from lightshift.pilot import resources  # noqa: E402

EVIDENCE = "synthetic images and random weights: sizes and memory only, no accuracy"
SETTINGS = (("layer2",), ("layer3",), ("layer2", "layer3"))


def measure(n_images: int = 12, percentage: float = 0.01, seed: int = 0, network=None) -> dict:
    """One bank per layer setting, from the same images and the same network."""
    if network is None:
        pc.fix_seeds(seed)
        network = pc.load_backbone(pretrained=False)
    items = toy.synthetic_set(n_images, seed=seed, size=256)
    ids, images = [i for i, _, _ in items], [im for _, im, _ in items]
    backbones = {s: PatchCoreBackbone(pc.PatchCore(pc.PatchCoreConfig(layers=s), backbone=network)) for s in SETTINGS}
    reference = pc.PatchCoreConfig().layers
    reference_patches = n_images * len(backbones[reference](images[0])[0])
    budget = b1.vanilla_budget(reference_patches, percentage)
    raw = backbones[reference].model.extractor(backbones[reference].transform(images[0]).unsqueeze(0))
    rows = []
    for setting, backbone in backbones.items():
        banks = b1.build_banks(images, ids, backbone, percentage=percentage, seed=seed, test_family=None,
                               with_b1=False, budget=budget)
        bank, record = banks["vanilla"]
        rows.append({"layers": list(setting), "raw_channels": sum(int(raw[x].shape[1]) for x in setting),
                     "grid": list(backbone(images[0])[1]), "patches_per_image": record.n_source_patches // n_images,
                     "candidate_patches": record.n_source_patches,
                     "candidate_bytes": int(sum(np.asarray(f).nbytes for f in banks["source_features"])),
                     "bank_vectors": int(bank.shape[0]), "vector_dim": int(bank.shape[1]), "dtype": str(bank.dtype),
                     "bank_bytes": int(bank.nbytes)})
    return {"evidence": EVIDENCE, "network": "wide_resnet50_2, random weights", "images": n_images, "seed": seed,
            "coreset_percentage": percentage, "reference_layers": list(reference),
            "reference_patches": reference_patches, "settings": rows,
            "equal_bank_vectors": len({r["bank_vectors"] for r in rows}) == 1,
            "equal_bank_bytes": len({r["bank_bytes"] for r in rows}) == 1}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--images", type=int, default=12)
    args = p.parse_args(argv)
    if args.out.exists():
        print(f"REFUSED: {args.out} exists", file=sys.stderr)
        return 2
    result = measure(args.images)
    result["process_peaks"] = resources.process_peaks()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
