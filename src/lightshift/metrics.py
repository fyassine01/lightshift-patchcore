"""Pixel-level AUROC and region-balanced AU-PRO@0.30 localization metrics."""
import numpy as np
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score, roc_curve


def pixel_metrics(masks, maps):
    weights = []
    for mask in masks:
        components, _ = label(mask, structure=np.ones((3, 3)))
        sizes = np.bincount(components.ravel())
        weights.append(np.where(mask, 1 / np.maximum(sizes[components], 1), 1))
    y = np.asarray(masks).ravel()
    s = np.asarray(maps).ravel()
    fpr, pro, _ = roc_curve(y, s, sample_weight=np.asarray(weights).ravel(), drop_intermediate=False)
    # Keep the vertical ROC segments, and clip the final segment at FPR 0.30.
    take = fpr <= 0.3
    x = np.r_[fpr[take], 0.3]
    z = np.r_[pro[take], np.interp(0.3, fpr, pro)]
    return roc_auc_score(y, s), float(np.trapezoid(z, x) / 0.3)
