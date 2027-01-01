"""Interface for external comparison methods (C1, C2): request -> raw scores -> ordinary study record.

INTERFACE ONLY. No external method was trained or run, and the record schema refuses a RUN record of a real
one. The external program gives raw scores; the threshold, the decisions and the metrics are computed here, with
the code used for PatchCore. Synthetic data only. Format, field by field: docs/COMPARATORS.md.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from lightshift import conformal, metrics, secondary_metrics
from lightshift.splits import LeakageError, draw_allocation
from lightshift.study import design, schemas
from lightshift.study.runner import World, check_world, shifted, split_sha256

VERSION = 1
SCORED = ("source_calibration", "calibration", "test")
NO_MAPS = "the external method exported no anomaly map"


def _sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _groups(world: World, family: str, level: int, n_correction: int, n_calibration: int, draw: int) -> dict:
    """Images of each group, as the PatchCore runner draws them: {group: [(id, image, mask or None)]}."""
    pool = {item[0]: item for item in world.pool}
    rng = np.random.default_rng(10_000 * world.seed + draw)
    correction, calibration = draw_allocation(pool, n_correction, n_calibration, rng)
    return {"training": list(world.source), "source_calibration": list(world.source_calibration),
            "correction": shifted([pool[i] for i in correction], family, level),
            "calibration": shifted([pool[i] for i in calibration], family, level),
            "test": shifted(world.test_normal + world.test_defect, family, level)}


def _neutral(split: str, image_id: str) -> str:
    """Real IDs reveal the label (``d0003``, ``crack/000.png``); this one does not, and it gives a mixed order."""
    return hashlib.sha256(f"{split}:{image_id}".encode()).hexdigest()[:16]


def request(world: World, family: str, level: int, n_correction: int, n_calibration: int, draw: int = 0):
    """(request, images): what the external program receives. No label, no real image ID.

    ``request`` is plain JSON; ``images`` maps each neutral ID to its image, under the lighting of its group.
    """
    check_world(world)
    split = split_sha256(world)
    groups = {name: {_neutral(split, i): image for i, image, _ in items} for name, items in
              _groups(world, family, level, n_correction, n_calibration, draw).items()}
    ask = {"export_version": VERSION, "dataset": schemas.SYNTHETIC, "split_sha256": split, "family": family,
           "level": int(level), "seed": int(world.seed), "draw": int(draw),
           "groups": {name: sorted(images) for name, images in groups.items()}}
    return ask, {i: image for images in groups.values() for i, image in images.items()}


def make_export(ask: dict, method: dict, used_ids: dict, scores: dict) -> dict:
    """The export that answers ``ask``. An external program may write the same JSON without this code."""
    return {"export_version": VERSION, "request_sha256": _sha256(ask), "method": method, "used_ids": used_ids,
            "scores": scores}


def check_export(export: dict, ask: dict) -> dict:
    """Refuse an export that answers another request, misses or adds an image, or used a forbidden image."""
    schemas.check_fields(export, {"export_version": int, "request_sha256": str, "method": dict, "used_ids": dict,
                                  "scores": dict}, "export")
    if export["export_version"] != VERSION or export["request_sha256"] != _sha256(ask):
        raise ValueError("the export does not answer this request (split, condition, seed, draw or groups differ)")
    schemas.check_fields(export["method"], schemas.COMPARATOR_DECLARED, "method")
    schemas.require_interface_check(export["method"]["role"], export["method"]["trained"])
    schemas.check_declared(export["method"])
    schemas.check_fields(export["used_ids"], {"training": list, "correction": list}, "used_ids")
    for group, ids in export["used_ids"].items():
        if len(set(ids)) != len(ids):
            raise ValueError(f"used_ids: {group} holds an image twice")
        outside = set(ids) - set(ask["groups"][group])
        if outside:
            raise LeakageError(f"{len(outside)} image(s) used for {group} are not in that group of the request")
    schemas.check_fields(export["scores"], dict.fromkeys(SCORED, dict), "scores")
    for group, scores in export["scores"].items():
        if set(scores) != set(ask["groups"][group]):
            raise ValueError(f"scores: {group} must hold exactly the images of the request")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in scores.values()):
            raise ValueError(f"scores: {group} must hold finite numbers")
    return export


def read_export(path, ask: dict) -> dict:
    return check_export(json.loads(Path(path).read_text(encoding="utf-8")), ask)


def evaluate(export: dict, world: World, family: str, level: int, n_correction: int, n_calibration: int,
             draw: int = 0, *, alpha: float, maps=None) -> dict:
    """One study record from the raw scores. With calibration images the threshold is B3's, else the source one.

    ``maps``: {neutral test ID: two-dimensional map at image size}, or None (AU-PRO is then undefined).
    """
    ask, _ = request(world, family, level, n_correction, n_calibration, draw)
    check_export(export, ask)
    split, method, scores = ask["split_sha256"], export["method"], export["scores"]
    group, rule = (("calibration", "target-conformal") if n_calibration else ("source_calibration", "source-conformal"))
    threshold = secondary_metrics.FittedThreshold(conformal.conformal_threshold(list(scores[group].values()), alpha),
                                                  rule, tuple(scores[group]))      # before any label is read
    test = _groups(world, family, level, n_correction, n_calibration, draw)["test"]
    ids = [_neutral(split, i) for i, _, _ in test]
    labels, values = [mask is not None for _, _, mask in test], [float(scores["test"][i]) for i in ids]
    op = metrics.operating_point(labels, values, threshold.value)
    status, reason = design.pixel_metrics_status(family)
    if status != design.RUN or maps is None:
        pixel = {"pixel_reason": reason if status != design.RUN else NO_MAPS}
    else:
        if set(maps) != set(ids):
            raise ValueError("maps must hold exactly the test images of the request")
        pixel = {"masks": [np.zeros(im.size[::-1], bool) if mask is None else mask for _, im, mask in test],
                 "maps": [maps[i] for i in ids]}
    extra, undefined = secondary_metrics.report(labels, values, threshold, ids, **pixel)
    block = {**method, "alpha": float(alpha), "training_images": len(export["used_ids"]["training"]),
             "tested_family_seen": family in method["augmentation_families"],
             "request_sha256": export["request_sha256"], "export_sha256": _sha256(export)}
    return schemas.record(
        schemas.COMPARATORS, schemas.EXTERNAL + method["name"] + ("+B3" if n_calibration else ""), family, level,
        world.seed, draw, n_correction, n_calibration,
        {"auroc": metrics.auroc(labels, values), "fpr": op["fpr"], "recall": op["recall"],
         "threshold": threshold.value, "balanced_accuracy": op["balanced_accuracy"], **extra},
        split_sha256=split, threshold_rule=rule, undefined_metrics=undefined, comparator=block)


def not_run(name: str, role: str, family: str, level: int, seed: int, n_correction: int, n_calibration: int,
            reason: str) -> dict:
    """A planned comparison that was not run: name, role and reason, and no other claim."""
    return schemas.record(schemas.COMPARATORS, schemas.EXTERNAL + name + ("+B3" if n_calibration else ""), family, level,
                          seed, 0, n_correction, n_calibration, status="NOT RUN", reason=reason,
                          comparator={"name": name, "role": role})
