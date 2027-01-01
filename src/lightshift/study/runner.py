"""Parameterised QR3-QR6 and ablation runners. SYNTHETIC DATA ONLY: any other dataset is refused.

The runners use lightshift.methods.toy (procedural images, toy backbone) so that the whole chain
(groups, B1/B2/B3, metrics, records, tables, tracking) runs end to end without a benchmark. Their
numbers are software checks, never evidence about PatchCore or real lighting. For the real milestone,
only the ``World`` (data source) and the backbone change; the record schema and tables stay.
"""
from __future__ import annotations

import copy
import hashlib
import time
from dataclasses import dataclass

import numpy as np

from lightshift import metrics, secondary_metrics, shifts
from lightshift import patchcore as pc
from lightshift.methods import alignment as b2
from lightshift.methods import invariant_bank as b1
from lightshift.methods import pipeline as pl
from lightshift.methods import toy
from lightshift.pilot import resources
from lightshift.splits import check_disjoint, draw_allocation
from lightshift.study import design
from lightshift.study.schemas import SYNTHETIC, record, require_synthetic


@dataclass
class World:
    """Disjoint synthetic groups for one seed: bank sources, source calibration, target pool, test."""

    seed: int
    backbone: object
    source: list
    source_calibration: list
    pool: list
    test_normal: list
    test_defect: list


def make_world(seed: int, n_source: int = 12, n_source_cal: int = 10, n_pool: int = 40, n_test: int = 20,
               dataset: str = SYNTHETIC) -> World:
    require_synthetic(dataset)
    base = 1000 * (seed + 1)
    world = World(seed, toy.ToyBackbone(seed=0),
                  toy.synthetic_set(n_source, base + 1, prefix="bank"),
                  toy.synthetic_set(n_source_cal, base + 2, prefix="scal"),
                  toy.synthetic_set(n_pool, base + 3, prefix="pool"),
                  toy.synthetic_set(n_test, base + 4, prefix="test"),
                  toy.synthetic_set(n_test, base + 5, defective=True, prefix="test"))
    check_world(world)
    return world


def check_world(world: World) -> None:
    """Bank, source calibration, target pool and test are disjoint by ID and by image content."""
    groups = {"bank": world.source, "source_calibration": world.source_calibration, "target_pool": world.pool,
              "test": world.test_normal + world.test_defect}
    check_disjoint({name: [i for i, _, _ in items] for name, items in groups.items()})
    check_disjoint({name: [toy.image_sha256(im) for _, im, _ in items] for name, items in groups.items()})


def split_sha256(world: World) -> str:
    """Hash of every group of the split: image IDs and pixels, in order."""
    h = hashlib.sha256()
    for name in ("source", "source_calibration", "pool", "test_normal", "test_defect"):
        h.update(name.encode())
        for image_id, image, _ in getattr(world, name):
            h.update(f"{image_id}:{toy.image_sha256(image)};".encode())
    return h.hexdigest()


def reference_patches(world: World) -> int:
    """Source patches of the reference layer setting: the base of the common bank size (layer ablation)."""
    return len(world.source) * toy.ToyLayeredBackbone(design.REFERENCE_LAYERS).patches_per_image


def shifted(items, family: str, level: int):
    if family == "reference" or level == 0:
        return [(i, im.convert("RGB"), m) for i, im, m in items]
    return [(i, shifts.apply_shift(im, family, level), m) for i, im, m in items]


def method_kwargs(spec: pl.MethodSpec, params: dict | None) -> dict:
    """Only the explicit parameters a method needs (T1 budget, T2 mode, B2m weight); none has a default."""
    params = params or {}
    out = {}
    if spec.correction == "t1":
        out["t1_budget"] = params.get("t1_budget")
    if spec.correction == "t2":
        out["t2_mode"] = params.get("t2_mode")
    if spec.b2 == "b2m":
        out["mixed_weight"] = params.get("mixed_weight")
    return out


class _Cache:
    """Fitted detectors of one run (one world per seed).

    The key holds every argument that changes a fitted detector: a cell that differs by coreset size, bank
    families, layers or any other parameter never gets another cell's bank. Callers receive a copy.
    """

    def __init__(self):
        self.fitted = {}

    def detector(self, world: World, spec: pl.MethodSpec, family: str, alpha: float, percentage: float,
                 shrinkage: float, method_params: dict | None = None, b1_families=None, layers=None):
        b1_family = family if family in shifts.LIGHTING_FAMILIES else None
        extra = method_kwargs(spec, method_params)
        if b1_families is not None:
            extra["b1_families"] = b1.canonical_families(b1_families)
        backbone = world.backbone
        if layers is not None:
            backbone = toy.ToyLayeredBackbone(layers)
            extra["bank_budget"] = b1.vanilla_budget(reference_patches(world), percentage)
        key = (world.seed, spec, b1_family if spec.b1 else None, alpha, percentage, shrinkage,
               None if layers is None else tuple(layers), tuple(sorted(extra.items())))
        if key not in self.fitted:
            d = pl.Detector(backbone, spec, alpha=alpha, percentage=percentage, seed=world.seed,
                            shrinkage=shrinkage, test_family=b1_family, **extra)
            d.fit_source([im for _, im, _ in world.source], [i for i, _, _ in world.source],
                         source_calibration=[(i, im) for i, im, _ in world.source_calibration])
            self.fitted[key] = d
        return copy.deepcopy(self.fitted[key])


def fitted_threshold(det: pl.Detector) -> secondary_metrics.FittedThreshold:
    """The detector's own decision threshold, with its rule and its calibration images (for F1)."""
    if not det.spec.b3:
        return secondary_metrics.FittedThreshold(det.threshold, "source-conformal", det.source_calibration_ids)
    rule = {"conformal": "target-conformal", "tolerance": "target-tolerance", "mean3std": "target-mean3std"}
    return secondary_metrics.FittedThreshold(det.threshold, rule[det.spec.threshold_rule], det.calibration.image_ids)


def secondary_report(threshold, items, scores, patches, family: str):
    """(values, undefined) of lightshift.secondary_metrics for scored test items [(id, image, mask or None)].

    Anomaly maps: the project's own segmentation (patch scores resized to the image, Gaussian sigma 4).
    """
    labels = [mask is not None for _, _, mask in items]
    ids = [i for i, _, _ in items]
    status, reason = design.pixel_metrics_status(family)
    if status != design.RUN:
        return secondary_metrics.report(labels, scores, threshold, ids, pixel_reason=reason)
    size = items[0][1].width
    masks = [np.zeros((size, size), bool) if mask is None else mask for _, _, mask in items]
    maps = pc.segmentation_maps(np.stack(patches), size, pc.PatchCoreConfig().smoothing_sigma)
    return secondary_metrics.report(labels, scores, threshold, ids, masks, maps)


def _evaluate(det: pl.Detector, world: World, family: str, level: int, n_corr: int, n_cal: int, draw: int,
              secondary: bool = False):
    shifts.check_unseen(det.bank_record.families, family)     # the bank really used, whatever the cell claims
    pool = shifted(world.pool, family, level)
    by_id = {i: im for i, im, _ in pool}
    rng = np.random.default_rng(10_000 * world.seed + draw)
    corr_ids, cal_ids = draw_allocation(by_id, n_corr, n_cal, rng)
    if det.alignment.needs_target and n_corr == 0:
        det.alignment = b2.NoAlignment()      # QR4 curve origin: no target statistics, B2 is the identity
    if det.needs_correction_images:
        det.adapt([by_id[i] for i in corr_ids], corr_ids)
    if det.spec.b3:
        det.calibrate([by_id[i] for i in cal_ids], cal_ids)
    threshold = fitted_threshold(det) if secondary else None      # fixed before any test image is scored
    normal = shifted(world.test_normal, family, level)
    defect = shifted(world.test_defect, family, level)
    scores, patches = det.score([im for _, im, _ in normal + defect])
    labels = np.r_[np.zeros(len(normal), bool), np.ones(len(defect), bool)]
    op = metrics.operating_point(labels, scores, det.threshold)
    return {"auroc": metrics.auroc(labels, scores), "fpr": op["fpr"], "recall": op["recall"],
            "threshold": float(det.threshold), "balanced_accuracy": op["balanced_accuracy"],
            "raw_scores": [float(s) for s in scores], "groups": {"correction": corr_ids, "calibration": cal_ids},
            "secondary": (threshold.rule, *secondary_report(threshold, normal + defect, scores, patches, family))
            if secondary else None}


def _bank_metrics(det: pl.Detector) -> dict:
    """Memory budget of the bank really used, and the number of candidate patches it was selected from."""
    return {"bank_rows": int(len(det.bank)), "bank_bytes": int(det.bank.nbytes),
            "bank_source_patches": int(det.bank_record.n_source_patches),
            "bank_pool_patches": int(det.bank_record.n_pool_patches)}


def _layer_metrics(det: pl.Detector, world: World) -> dict:
    """Layer ablation: vector dimension, candidate patches before the coreset, patches scored per image."""
    return {"bank_dim": int(det.bank.shape[1]),
            "bank_pool_bytes": int(det.bank_record.n_pool_patches * det.bank.shape[1] * det.bank.itemsize),
            "bank_reference_patches": int(reference_patches(world)), "query_patches": int(det.backbone.patches_per_image)}


def _clean(m: dict) -> dict:
    return {k: v for k, v in m.items() if k not in ("raw_scores", "groups", "secondary")}


def run_cells(cells, *, seeds, draws: int, alpha: float, percentage: float = 0.1, shrinkage: float = 0.1,
              dataset: str = SYNTHETIC, world_kwargs: dict | None = None, raw=None,
              method_params: dict | None = None, secondary: bool = False) -> list[dict]:
    """Evaluate design cells on synthetic worlds. ``raw`` (a list) receives raw scores and group IDs.

    ``secondary``: also record AP with the defect rate, F1 and AU-PRO. Without it, records are what they were.
    """
    require_synthetic(dataset)
    out, cache = [], _Cache()
    kwargs = dict(world_kwargs or {})
    needed = max([c.n_correction + c.n_calibration for c in cells if c.status == design.RUN] or [0])
    kwargs["n_pool"] = max(kwargs.get("n_pool", 40), needed + 10)   # target pool >= n + 10 (protocol)
    for seed in seeds:
        world = make_world(seed, **kwargs)
        split = split_sha256(world) if any(c.layers is not None for c in cells) else None
        for cell in cells:
            layered = {} if cell.layers is None else {"layers": list(cell.layers), "split_sha256": split}
            ablation = cell.coreset_percentage is not None or cell.b1_families is not None or bool(layered)
            size = percentage if cell.coreset_percentage is None else cell.coreset_percentage
            if cell.status == design.NOT_RUN:
                factors = {"coreset_percentage": size, "b1_families": cell.b1_families, **layered} if ablation else {}
                out.append(record(cell.qr, cell.method, cell.family, cell.level, seed, 0, cell.n_correction,
                                  cell.n_calibration, status="NOT RUN", reason=cell.reason, **factors))
                continue
            spec = pl.method_by_name(cell.method, include_optional=False)
            for draw in range(draws):
                det = cache.detector(world, spec, cell.family, alpha, size, shrinkage, method_params,
                                     cell.b1_families, cell.layers)
                factors = ({"coreset_percentage": size, "b1_families": list(det.bank_record.families), **layered}
                           if ablation else {})
                m = _evaluate(det, world, cell.family, cell.level, cell.n_correction, cell.n_calibration, draw,
                              secondary)
                if raw is not None:
                    raw.append({"qr": cell.qr, "method": cell.method, "family": cell.family, "level": cell.level,
                                "seed": seed, "draw": draw, "scores": m["raw_scores"], "groups": m["groups"],
                                **factors})
                keep = _clean(m) | (_bank_metrics(det) if ablation else {}) | (_layer_metrics(det, world) if layered else {})
                if cell.qr in ("qr4-b3", "p3"):
                    keep.pop("auroc"), keep.pop("balanced_accuracy")
                if secondary:
                    rule, values, undefined = m["secondary"]
                    keep |= values
                    factors = {**factors, "threshold_rule": rule, "undefined_metrics": undefined}
                out.append(record(cell.qr, cell.method, cell.family, cell.level, seed, draw, cell.n_correction,
                                  cell.n_calibration, keep, reason=cell.reason, **factors))
    return out


def run_costs(methods=design.QR5_METHODS, *, seed: int = 0, alpha: float, percentage: float = 0.1,
              shrinkage: float = 0.1, repeats: int = 3, dataset: str = SYNTHETIC, family: str = "brightness",
              level: int = 2, method_params: dict | None = None) -> list[dict]:
    """QR5 on synthetic data: bank size and build time, B2/B3 fit times, per-image latency p50/p95."""
    require_synthetic(dataset)
    world = make_world(seed)
    pool = shifted(world.pool, family, level)
    test = [im for _, im, _ in shifted(world.test_normal, family, level)]
    out = []
    for spec in methods:
        det = pl.Detector(world.backbone, spec, alpha=alpha, percentage=percentage, seed=seed, shrinkage=shrinkage,
                          test_family=family if spec.b1 else None, **method_kwargs(spec, method_params))
        det.fit_source([im for _, im, _ in world.source], [i for i, _, _ in world.source],
                       source_calibration=[(i, im) for i, im, _ in world.source_calibration])
        if det.needs_correction_images:
            det.adapt([im for _, im, _ in pool[:10]], [i for i, _, _ in pool[:10]])
        if spec.b3:
            det.calibrate([im for _, im, _ in pool[10:30]], [i for i, _, _ in pool[10:30]])
        latencies = []
        for _ in range(repeats):
            for im in test:
                t0 = time.perf_counter()
                det.score_image(im)
                latencies.append((time.perf_counter() - t0) * 1000)
        peaks = resources.process_peaks()
        m = {"latency_p50_ms": float(np.percentile(latencies, 50)), "latency_p95_ms": float(np.percentile(latencies, 95)),
             "bank_rows": int(len(det.bank)), "bank_bytes": int(det.bank.nbytes),
             "bank_build_s": float(det.timings.get("bank_build_s", 0.0)),
             "source_statistics_s": float(det.timings.get("source_statistics_s", 0.0)),
             "b2_fit_s": float(det.timings.get("b2_fit_s", 0.0)),
             "correction_fit_s": float(det.timings.get("correction_fit_s", 0.0)),
             "b3_calibration_s": float(det.timings.get("b3_calibration_s", 0.0)),
             "process_peak_working_set_bytes": peaks.get("peak_working_set"),
             "process_peak_committed_bytes": peaks.get("peak_committed"),
             "latency_samples": len(latencies)}
        out.append(record("qr5", spec.name, family, level, seed, 0, 10 if spec.needs_target_correction else 0,
                          20 if spec.b3 else 0, m))
    return out
