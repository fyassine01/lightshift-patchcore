"""Bottle detector used by the HTTP API and the full-resolution pixel benchmark."""
import numpy as np
import torch

from lightshift.calibration import cutoff, read, statistics
from lightshift.imaging import Encoder
from lightshift.paths import BOTTLE_BANK_NPY, BOTTLE_STATS_NPZ, RESULTS_PILOT_DIR


class Detector:
    def __init__(self):
        torch.set_num_threads(3)
        self.encoder = Encoder()
        self.bank = torch.from_numpy(np.load(BOTTLE_BANK_NPY))
        with np.load(BOTTLE_STATS_NPZ) as stats:
            self.mean = torch.from_numpy(stats["source_mean"])
            self.std = torch.from_numpy(stats["source_std"])
            results = read(RESULTS_PILOT_DIR / "comparison.csv")
            self.profiles = {}
            self.source_threshold = float(results[0]["threshold"])
            for i, factor in enumerate((1.0, 0.8, 0.6, 0.4)):
                threshold = next(
                    float(r["threshold"])
                    for r in results
                    if float(r["factor"]) == factor and r["method"] == "B2+B3"
                )
                self.profiles[str(factor)] = (
                    torch.from_numpy(stats[f"target_mean_{i}"]),
                    torch.from_numpy(stats[f"target_std_{i}"]),
                    threshold,
                )

    def features(self, image):
        return self.encoder.full([image])[0].flatten(1).T.contiguous()

    def maps(self, patches, profile):
        mean, std, _ = profile
        scale = torch.where(std > 1e-6, self.std / std, 1.0)
        aligned = ((patches - mean) * scale + self.mean).float()
        return tuple(torch.cdist(x, self.bank).amin(1).reshape(28, 28).numpy() for x in (patches, aligned))

    def calibrate(self, alignment, calibration):
        mean, std = statistics(self.features(img) for img in alignment)
        scores = [float(self.maps(self.features(img), (mean, std, 0))[1].max()) for img in calibration]
        return mean, std, cutoff(scores)
