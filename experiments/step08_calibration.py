"""Calibration des scores B2 avec les normales réservées à B3."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.distance import cdist


def calibrate_aligned(root, images, factors, stats, bank, features, align, destination):
    rows = []
    with TemporaryDirectory() as scratch:
        temporary_image = Path(scratch) / "shift.png"
        for index, factor in enumerate(factors):
            mean = stats[f"target_mean_{index}"]
            std = stats[f"target_std_{index}"]
            for path in images:
                patches = align(features(path, factor, temporary_image), mean, std)
                score = float(cdist(patches, bank).min(axis=1).max())
                if not np.isfinite(score):
                    raise ValueError(f"Score invalide pour {path}")
                rows.append((factor, path.relative_to(root).as_posix(), score))
            print(f"Calibration après B2 terminée pour {factor}", flush=True)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["factor", "image_path", "score"])
        writer.writerows(rows)
