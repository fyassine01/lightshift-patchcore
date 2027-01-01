"""Replaceable inspection models for the API.

The API only talks to the ``InspectionModel`` interface below. Two implementations:

* ``ToyInspectionModel`` (default, "mock"): the toy backbone of lightshift.methods.toy, a vanilla
  bank built from procedural synthetic textures. It exercises the real B2 and B3 code end to end and
  needs no weights and no dataset. Its scores say nothing about real inspection.
* ``PatchCoreInspectionModel``: the authors-matched WRN50 PatchCore (lightshift.patchcore) with the bank
  artifact named by LIGHTSHIFT_BANK_ARTIFACT, written by scripts/export_bank_artifact.py. The artifact
  states its own status (for example "exploratory"), shown by /health and /predict. Without a valid
  artifact ``load_model("patchcore")`` raises ModelUnavailable.

The model owns: the backbone, the bank, the full source statistics (computed before the coreset), the
source threshold (conformal, on reference-lighting source-calibration images disjoint from the bank) and
the SHA-256 of every image it was built from, so that /calibrate can refuse reused images.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Protocol

import numpy as np

from lightshift import conformal
from lightshift import patchcore as pc
from lightshift.methods import alignment as b2
from lightshift.methods import pipeline as pl
from lightshift.methods import toy

DEFAULT_ALPHA = 0.10


class ModelUnavailable(RuntimeError):
    pass


class InspectionModel(Protocol):
    name: str
    product: str
    version: str
    bank_version: str
    alpha: float
    source_stats: b2.ChannelStatistics
    source_threshold: float
    source_calibration_scores: tuple
    reserved_image_sha256: frozenset

    def features(self, image) -> tuple[np.ndarray, tuple]: ...
    def score(self, features: np.ndarray, grid, alignment: b2.Alignment) -> tuple[float, np.ndarray]: ...
    def describe(self) -> dict: ...


class DetectorModel:
    """Generic model around a fitted vanilla lightshift.methods.pipeline.Detector."""

    def __init__(self, name: str, product: str, detector: pl.Detector, version: str, reserved_sha256,
                 is_mock: bool):
        if not isinstance(is_mock, bool):
            raise TypeError("is_mock must be declared explicitly (True or False)")
        if not is_mock and (isinstance(detector.backbone, toy.ToyBackbone) or product == toy.SYNTHETIC_PRODUCT):
            raise ValueError("a toy backbone or the synthetic product can never be presented as a real model")
        if not is_mock and not isinstance(detector.backbone, pl.PatchCoreBackbone):
            raise ValueError("a real model must use the authors-matched PatchCoreBackbone")
        self.name, self.product, self.detector = name, product, detector
        self.version = version
        self.bank_version = f"{version}-bank{len(detector.bank)}-seed{detector.seed}"
        self.alpha = detector.alpha
        self.source_stats = detector.source_stats
        self.source_threshold = float(detector.source_threshold)
        self.source_calibration_scores = detector.source_calibration_scores
        self.reserved_image_sha256 = frozenset(reserved_sha256)
        self.is_mock = is_mock

    def features(self, image):
        return self.detector.backbone(image)

    def view(self, image):
        """The part of the image the patch map describes (the heatmap is drawn on it)."""
        return image

    def score(self, features, grid, alignment):
        d = alignment.transform(features)
        score, patch = self.detector._score_features(d)
        return score, patch.reshape(grid)

    @property
    def labels(self) -> dict:
        """Method names shown to users. A mock model never uses the name 'PatchCore'."""
        if self.is_mock:
            return {"baseline": "Mock baseline (toy backbone, source threshold)",
                    "adapted": "Mock LightShift ({variant} + B3, toy backbone)",
                    "notice": "MOCK MODEL on synthetic textures: no result is a PatchCore or real-inspection result."}
        return {"baseline": "PatchCore (source threshold)", "adapted": "LightShift ({variant} + B3)", "notice": ""}

    def describe(self) -> dict:
        return {"name": self.name, "product": self.product, "version": self.version, "labels": self.labels,
                "bank_version": self.bank_version, "bank_rows": int(len(self.detector.bank)),
                "feature_dim": self.source_stats.dim, "alpha": self.alpha,
                "source_threshold": self.source_threshold,
                "source_calibration_images": len(self.source_calibration_scores), "mock": self.is_mock}


class ToyInspectionModel(DetectorModel):
    """Mock model on synthetic textures (no weights, no dataset)."""

    def __init__(self, alpha: float = DEFAULT_ALPHA, n_source: int = 16, n_source_cal: int = 19, seed: int = 0):
        backbone = toy.ToyBackbone(seed=0)
        source = toy.synthetic_set(n_source, seed=7001, prefix="bank")
        source_cal = toy.synthetic_set(n_source_cal, seed=7002, prefix="scal")
        det = pl.Detector(backbone, pl.MethodSpec(), alpha=alpha, percentage=0.1, seed=seed)
        det.fit_source([im for _, im, _ in source], [i for i, _, _ in source],
                       source_calibration=[(i, im) for i, im, _ in source_cal])
        reserved = [toy.image_sha256(im) for _, im, _ in source + source_cal]
        super().__init__("toy-mock", toy.SYNTHETIC_PRODUCT, det, backbone.version, reserved, is_mock=True)
        det.source_stats = b2.estimate_statistics(
            [backbone(im)[0] for _, im, _ in source], [i for i, _, _ in source], covariance=True)
        self.source_stats = det.source_stats


ARTIFACT_SCHEMA = 1
ARTIFACT_ARRAYS = ("bank", "source_mean", "source_std", "source_calibration_scores")


def write_artifact(path, *, product: str, status: str, detector: pl.Detector, reserved_sha256) -> Path:
    """Save a fitted vanilla Detector as one .npz (no pickle), with the SHA-256 of its arrays."""
    if not status.strip():
        raise ValueError("the artifact must state its status, for example 'exploratory'")
    if detector.spec != pl.MethodSpec():
        raise ValueError("the API needs the vanilla bank: B2 and B3 are applied by the service")
    arrays = {"bank": np.asarray(detector.bank, np.float32), "source_mean": detector.source_stats.mean,
              "source_std": detector.source_stats.std,
              "source_calibration_scores": np.asarray(detector.source_calibration_scores, np.float64)}
    meta = {"schema": ARTIFACT_SCHEMA, "product": product, "status": status, "backbone": detector.backbone.version,
            "alpha": detector.alpha, "seed": detector.seed, "percentage": detector.percentage,
            "n_source_patches": detector.source_stats.n_patches, "reserved_sha256": sorted(reserved_sha256),
            "arrays_sha256": _arrays_sha256(arrays)}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, meta=np.array(json.dumps(meta)), **arrays)
    return path


def _arrays_sha256(arrays) -> str:
    digest = hashlib.sha256()
    for name in ARTIFACT_ARRAYS:
        digest.update(name.encode() + str(arrays[name].shape).encode() + arrays[name].tobytes())
    return digest.hexdigest()


class PatchCoreInspectionModel(DetectorModel):
    """Real WRN50 PatchCore with a bank read from an artifact; B2 and B3 are applied by the API."""

    def __init__(self, path, alpha: float = DEFAULT_ALPHA, core: pc.PatchCore | None = None):
        path = Path(path)
        try:
            with np.load(path, allow_pickle=False) as data:
                meta = json.loads(str(data["meta"]))
                arrays = {name: data[name] for name in ARTIFACT_ARRAYS}
        except (OSError, KeyError, ValueError) as error:
            raise ModelUnavailable(f"unreadable bank artifact {path.name}: {error}") from error
        if meta.get("schema") != ARTIFACT_SCHEMA or meta["arrays_sha256"] != _arrays_sha256(arrays):
            raise ModelUnavailable(f"bank artifact {path.name}: wrong schema or checksum")
        if meta["alpha"] != alpha:
            raise ModelUnavailable(f"bank artifact made for alpha {meta['alpha']}, the server uses {alpha}")
        backbone = pl.PatchCoreBackbone(core if core is not None else pc.PatchCore(pc.PatchCoreConfig()))
        if backbone.version != meta["backbone"]:
            raise ModelUnavailable("bank artifact made with another backbone")
        det = pl.Detector(backbone, pl.MethodSpec(), alpha=alpha, percentage=meta["percentage"], seed=meta["seed"])
        det.bank = arrays["bank"]
        det.source_stats = b2.ChannelStatistics(arrays["source_mean"], arrays["source_std"], meta["n_source_patches"])
        det.source_calibration_scores = tuple(map(float, arrays["source_calibration_scores"]))
        det.source_threshold = conformal.conformal_threshold(det.source_calibration_scores, alpha)
        self.status = meta["status"]
        super().__init__("patchcore-wrn50", meta["product"], det, f"{backbone.version}-{meta['arrays_sha256'][:12]}",
                         meta["reserved_sha256"], is_mock=False)

    def view(self, image):
        from lightshift.pilot.transforms import canonical_image
        return canonical_image(image)

    @property
    def labels(self) -> dict:
        return {**super().labels, "notice": f"Real WRN50 model. Status: {self.status}"}


def load_model(kind: str | None = None, alpha: float = DEFAULT_ALPHA):
    kind = kind or os.environ.get("LIGHTSHIFT_MODEL", "toy")
    if kind == "toy":
        return ToyInspectionModel(alpha=alpha)
    if kind == "patchcore":
        bank = os.environ.get("LIGHTSHIFT_BANK_ARTIFACT")
        if not bank or not Path(bank).is_file():
            raise ModelUnavailable("PatchCore model needs a bank artifact (LIGHTSHIFT_BANK_ARTIFACT); none is provided "
                                   f"({'unset' if not bank else Path(bank).name}). Use LIGHTSHIFT_MODEL=toy.")
        return PatchCoreInspectionModel(bank, alpha)
    raise ModelUnavailable(f"unknown model kind {kind!r}")


def source_p_value(model, score: float) -> float:
    return conformal.p_value(score, model.source_calibration_scores)
