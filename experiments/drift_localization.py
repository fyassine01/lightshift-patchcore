"""Channel drift versus ranking and pixel localization on compact bottle descriptors."""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from lightshift.calibration import flatten, read, save_csv, select_coreset
from lightshift.imaging import FAMILIES
from lightshift.metrics import pixel_metrics
from lightshift.paths import COMPACT_CACHE_DIR, RESULTS_COMPACT_DIR, ROOT_DIR

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.compact_study import Dataset, maps


def run(root, cache=COMPACT_CACHE_DIR):
    data = Dataset(cache)
    source = data.load("clean_0")["bank"]
    masks = []
    for rel in data.names["test"]:
        p = Path(rel)
        if p.parent.name == "good":
            masks.append(np.zeros((64, 64), bool))
            continue
        with Image.open(root / "bottle/ground_truth" / p.parent.name / f"{p.stem}_mask.png") as i:
            masks.append(np.asarray(i.convert("L").resize((64, 64), Image.Resampling.NEAREST)) > 0)
    drift = read(RESULTS_COMPACT_DIR / "drift.csv")
    rows = []
    correlations = []
    for j, layer in enumerate(("layer2", "layer3")):
        pts = flatten(source[:, :, j * 48 : (j + 1) * 48]).copy()
        bank = pts[select_coreset(pts, len(pts) // 100, 42)]
        cases = []
        for cond in ["clean_0"] + [f"{f}_{l}" for f in FAMILIES for l in (1, 2, 3)]:
            x = data.load(cond)["test"][:, :, j * 48 : (j + 1) * 48]
            heat = maps(x, bank)
            auc = roc_auc_score(data.y, heat.max(1))
            enlarged = [
                np.asarray(Image.fromarray(m.reshape(8, 8)).resize((64, 64), Image.Resampling.BILINEAR))
                for m in heat
            ]
            pauc, pro = pixel_metrics(masks, enlarged)
            d = next(r for r in drift if r["layer"] == layer and r["condition"] == cond)
            cases.append(
                dict(
                    condition=cond,
                    layer=layer,
                    drift=float(d["mean_rms"]) + float(d["std_rms"]),
                    image_auroc=auc,
                    pixel_auroc=pauc,
                    aupro_30=pro,
                )
            )
        rows.extend(cases)
        for key in ("image_auroc", "aupro_30"):
            rho = spearmanr(
                [r["drift"] for r in cases[1:]],
                [cases[0][key] - r[key] for r in cases[1:]],
            ).statistic
            correlations.append(dict(layer=layer, outcome=key, conditions=15, spearman=rho))
    save_csv(RESULTS_COMPACT_DIR / "layer_pixel.csv", rows)
    save_csv(RESULTS_COMPACT_DIR / "drift_correlations.csv", correlations)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--cache", type=Path, default=COMPACT_CACHE_DIR)
    a = p.parse_args()
    with threadpool_limits(limits=2):
        run(a.root, a.cache)
