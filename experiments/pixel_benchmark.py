"""Region-balanced ROC integral and full-resolution pixel benchmark."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from lightshift.calibration import read, save_csv, select_coreset, statistics
from lightshift.detector import Detector
from lightshift.imaging import shift
from lightshift.metrics import pixel_metrics
from lightshift.paths import RESULTS_MULTI_DIR, RESULTS_PIXEL_DIR


def prepare(detector, folder):
    if folder.name == "bottle":
        return
    archive = RESULTS_MULTI_DIR / f"{folder.name}_seed42"
    manifest = read(archive / "manifest.csv")

    def features(role, level):
        for r in manifest:
            if r["role"] == role:
                with Image.open(folder / r["path"]) as image:
                    yield detector.features(shift(image.convert("RGB"), "brightness", level))

    pts = torch.cat(list(features("bank", 0)))
    detector.mean, detector.std = statistics(pts.split(2048))
    detector.bank = pts[select_coreset(pts.numpy(), len(pts) // 100, 42)]
    for i, f in enumerate((1.0, 0.8, 0.6, 0.4)):
        detector.profiles[str(f)] = (*statistics(features("target_b2", i)), 0.0)


def main(root, category):
    folder = root / category
    paths = sorted((folder / "test").glob("*/*.png"))
    if not paths:
        raise ValueError("Missing category test set")
    masks = []
    for p in paths:
        if p.parent.name == "good":
            masks.append(np.zeros((224, 224), bool))
        else:
            with Image.open(folder / "ground_truth" / p.parent.name / f"{p.stem}_mask.png") as img:
                masks.append(np.asarray(img.convert("L").resize((224, 224), Image.Resampling.NEAREST)) > 0)
    detector = Detector()
    prepare(detector, folder)
    RESULTS_PIXEL_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for level, factor in enumerate((1.0, 0.8, 0.6, 0.4)):
        maps = [[], []]
        latency = []
        for image_index, p in enumerate(paths):
            with Image.open(p) as image:
                image = shift(image.convert("RGB"), "brightness", level)
            start = time.perf_counter()
            pair = detector.maps(detector.features(image), detector.profiles[str(factor)])
            latency.append((time.perf_counter() - start) * 1000)
            if category == "bottle" and factor == 0.6 and p.parent.name == "broken_large" and p.stem == "000":
                np.savez_compressed(
                    RESULTS_PIXEL_DIR / "localization_example.npz",
                    raw=pair[0],
                    aligned=pair[1],
                    mask=masks[image_index],
                )
            for group, heat in zip(maps, pair):
                group.append(np.asarray(Image.fromarray(heat).resize((224, 224), Image.Resampling.BILINEAR)))
        for method, group in zip(("baseline", "B2"), maps):
            auc, pro = pixel_metrics(masks, group)
            rows.append(
                dict(
                    factor=factor,
                    method=method,
                    pixel_auroc=auc,
                    aupro_30=pro,
                    paired_inference_median_ms=np.median(latency),
                    paired_inference_p95_ms=np.percentile(latency, 95),
                    bank_bytes=detector.bank.numel() * detector.bank.element_size(),
                    images=len(paths),
                )
            )
        print(factor, rows[-1], flush=True)
    save_csv(RESULTS_PIXEL_DIR / f"pixel_{category}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--categories", nargs="+", choices=["bottle", "grid", "transistor"], default=["bottle"])
    args = p.parse_args()
    for category in args.categories:
        main(args.root, category)
