"""Logic of the Streamlit demo, without any Streamlit import (docs/STREAMLIT_DEMO.md).

Steps 1 to 4, vanilla PatchCore + B3 (step 5, with B2, is in lighting.py). Every number comes from the project code:
    lightshift.patchcore            PatchCoreConfig, PatchCore.fit, PatchCore.predict, image_transform
    lightshift.methods.threshold    calibrate (B3, refuses images shared with the bank)
    lightshift.conformal            is_defect (score strictly greater than the threshold)
B1, the toy backbone and the mock model are not used, and no scientific metric is computed.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

from lightshift import conformal
from lightshift import patchcore as pc
from lightshift.config import check_frozen, load_protocol
from lightshift.methods import alignment as b2
from lightshift.methods import threshold as b3

NOTICE = ("Démonstration exploratoire — PatchCore, B2 et B3, non équivalente à la validation scientifique "
          "officielle de LightShift")
NORMAL, ANOMALY = "NORMAL", "ANOMALIE"
FIT_BATCH = 2                     # batch size of experiments/reproduce_patchcore.py
MAX_BANK_IMAGES = 150             # memory guard of this demo, not a scientific setting
MAX_PIXELS = 40_000_000
THUMB = 160
HEAT_COLOUR = (255, 92, 42)       # same overlay hue as the project APIs
_MODES = {"1", "L", "LA", "P", "PA", "RGB", "RGBA", "CMYK", "YCbCr"}   # 8 bits per channel or less

# PatchCore uses the global Python, NumPy and torch generators: one computation at a time.
LOCK = threading.Lock()


class ImageError(ValueError):
    """The file cannot be used; the message is shown to the user."""


class SeparationError(ValueError):
    """An image is used in two groups that must stay disjoint."""


# ---------------------------------------------------------------- images
@dataclass(frozen=True)
class Item:
    """One uploaded file. image_id is the SHA-256 of the decoded pixels: renaming a file does not change it."""

    name: str
    data: bytes = field(repr=False)
    image_id: str
    size: tuple
    thumbnail: Image.Image = field(repr=False, compare=False)

    def image(self) -> Image.Image:
        return decode(self.data, self.name)


def decode(data: bytes, name: str = "image") -> Image.Image:
    """PNG or JPEG bytes -> upright RGB image, or ImageError."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in ("PNG", "JPEG"):
                raise ImageError(f"{name} : format {im.format} refusé (PNG ou JPEG attendu)")
            if im.width * im.height > MAX_PIXELS:
                raise ImageError(f"{name} : image trop grande ({im.width} × {im.height})")
            if im.mode not in _MODES:
                raise ImageError(f"{name} : mode {im.mode} non pris en charge (8 bits par canal attendus)")
            return ImageOps.exif_transpose(im).convert("RGB")
    except ImageError:
        raise
    except (OSError, ValueError, SyntaxError, UnidentifiedImageError, Image.DecompressionBombError) as error:
        raise ImageError(f"{name} : fichier illisible ou endommagé") from error


def make_item(name: str, data: bytes) -> Item:
    image = decode(data, name)
    digest = hashlib.sha256(f"{image.width}x{image.height}:".encode() + image.tobytes()).hexdigest()
    thumb = image.copy()
    thumb.thumbnail((THUMB, THUMB))
    return Item(name, data, digest, image.size, thumb)


def unique(items) -> tuple[list[Item], list[Item]]:
    """(first occurrence of each image, repeated images)."""
    seen, kept, repeated = set(), [], []
    for item in items:
        (repeated if item.image_id in seen else kept).append(item)
        seen.add(item.image_id)
    return kept, repeated


def shared(items, ids) -> list[Item]:
    ids = set(ids)
    return [item for item in items if item.image_id in ids]


# ---------------------------------------------------------------- configuration
def protocol_alpha() -> float:
    """alpha of the active frozen protocol, after checking it against its lock."""
    protocol = load_protocol()
    check_frozen(protocol)
    return float(protocol["calibration"]["alpha"])


def protocol_version() -> str:
    return str(load_protocol()["version"])


class RecordingPatchCore(pc.PatchCore):
    """PatchCore that can keep the patch features fit() computes: B2 needs the statistics of ALL source
    patches, before the coreset. Nothing in the computation changes."""

    recorded = None

    def embed(self, images):
        features, grid = super().embed(images)
        if self.recorded is not None:
            self.recorded.extend(features.reshape(len(images), -1, features.shape[1]).numpy())
        return features, grid


def new_model(config: pc.PatchCoreConfig | None = None) -> pc.PatchCore:
    """Seed, then load: the order of experiments/reproduce_patchcore.py. Checks the weights' SHA-256."""
    config = config or pc.PatchCoreConfig()
    pc.fix_seeds(config.seed)
    return RecordingPatchCore(config)


# ---------------------------------------------------------------- bank, calibration, inference
@dataclass
class Bank:
    model: pc.PatchCore
    report: pc.FitReport
    image_ids: tuple
    names: tuple
    seconds: float
    source_stats: b2.ChannelStatistics = field(repr=False)


def build_bank(items, progress=None) -> Bank:
    """Load a fresh seeded model and call PatchCore.fit on normal images only."""
    items = list(items)
    if not items:
        raise ValueError("aucune image normale")
    if len(items) > MAX_BANK_IMAGES:
        raise ValueError(f"{len(items)} images : la démonstration est limitée à {MAX_BANK_IMAGES} (mémoire vive)")
    if unique(items)[1]:
        raise SeparationError("la même image apparaît deux fois dans la mémoire")

    with LOCK:
        model = new_model()
        transform = pc.image_transform(model.config)

        def batches():
            for start in range(0, len(items), FIT_BATCH):
                chunk = items[start:start + FIT_BATCH]
                yield torch.stack([transform(item.image()) for item in chunk])
                if progress:            # reached when fit() asks for the next batch: this one is embedded
                    progress(start + len(chunk), len(items))

        model.recorded = []
        t0 = time.perf_counter()
        report = model.fit(batches())
        seconds = time.perf_counter() - t0
        ids = tuple(i.image_id for i in items)
        stats = b2.estimate_statistics(model.recorded, ids)
        model.recorded = None
    return Bank(model, report, ids, tuple(i.name for i in items), seconds, stats)


def _tensor(model, image):
    return pc.image_transform(model.config)(image).unsqueeze(0)


def calibrate(bank: Bank, items, alpha: float, progress=None) -> tuple[b3.ConformalCalibration, float]:
    """B3 on normal images disjoint from the bank: (calibration, seconds).

    Raises lightshift.splits.LeakageError on a shared or repeated image and
    conformal.InsufficientCalibrationError below the minimum size.
    """
    items = list(items)
    ids = [item.image_id for item in items]
    # Same checks as in b3.calibrate, done first so that a refusal does not cost a full scoring pass.
    b3.check_disjoint_ids(ids, bank=bank.image_ids)
    minimum = conformal.min_calibration_size(alpha)
    if len(items) < minimum:
        raise conformal.InsufficientCalibrationError(len(items), alpha, minimum)
    t0 = time.perf_counter()
    scores = []
    with LOCK:
        for n, item in enumerate(items, 1):
            scores.append(float(bank.model.predict(_tensor(bank.model, item.image()), with_maps=False)[0][0]))
            if progress:
                progress(n, len(items))
    return b3.calibrate(scores, ids, alpha, bank_ids=bank.image_ids), time.perf_counter() - t0


@dataclass
class Result:
    name: str
    image_id: str
    score: float
    threshold: float
    decision: str
    seconds: float                       # PatchCore.predict alone, without decoding and display
    patch_scores: np.ndarray = field(repr=False)
    heatmap: np.ndarray = field(repr=False)
    item: Item = field(repr=False)


def analyse(bank: Bank, calibration: b3.ConformalCalibration, item: Item) -> Result:
    if item.image_id in bank.image_ids:
        raise SeparationError(f"{item.name} : image déjà utilisée dans la mémoire")
    if item.image_id in calibration.image_ids:
        raise SeparationError(f"{item.name} : image déjà utilisée pour la calibration")
    if set(calibration.excluded_ids["bank"]) != set(bank.image_ids):
        raise ValueError("le seuil a été calculé avec une autre mémoire : refaire la calibration")
    with LOCK:
        x = _tensor(bank.model, item.image())
        t0 = time.perf_counter()
        scores, patch, maps = bank.model.predict(x)
        seconds = time.perf_counter() - t0
    score = float(scores[0])
    decision = ANOMALY if bool(conformal.is_defect(score, calibration.threshold)) else NORMAL
    return Result(item.name, item.image_id, score, calibration.threshold, decision, seconds, patch[0], maps[0], item)


# ---------------------------------------------------------------- display
def model_view(image: Image.Image, config: pc.PatchCoreConfig) -> Image.Image:
    """The pixels PatchCore sees: the Resize and CenterCrop steps of image_transform itself."""
    return transforms.Compose(pc.image_transform(config).transforms[:2])(image)


def visible_share(size, config: pc.PatchCoreConfig) -> float:
    """Share of the photo's area that is inside the central crop."""
    w, h = size
    return (config.imagesize / config.resize) ** 2 * min(w, h) / max(w, h)


def overlay(view: Image.Image, heatmap: np.ndarray, threshold: float) -> Image.Image:
    """Real map over the analysed crop. Opacity grows from 0 (score 0) to its maximum (2 x threshold and more).

    The scale depends on the threshold only, so the colours of two images can be compared.
    """
    strength = np.clip(np.asarray(heatmap, dtype=float) / max(2 * threshold, 1e-12), 0, 1)
    alpha = (0.85 * strength ** 2)[..., None]
    grey = np.asarray(view.convert("L").convert("RGB"), dtype=float)
    return Image.fromarray(np.uint8(grey * (1 - alpha) + np.array(HEAT_COLOUR) * alpha))


# ---------------------------------------------------------------- summary and export
def summary(results) -> dict:
    anomalies = sum(r.decision == ANOMALY for r in results)
    return {"images": len(results), "anomalies": anomalies, "normales": len(results) - anomalies,
            "temps_moyen_s": float(np.mean([r.seconds for r in results])) if results else None}


def rows(results) -> list[dict]:
    return [{"image": r.name, "score": r.score, "seuil": r.threshold, "prediction": r.decision,
             "temps_s": round(r.seconds, 4)} for r in results]


def spreadsheet_text(text: str) -> str:
    """A file name starting with = + - @ would be run as a formula by a spreadsheet."""
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def to_csv(results) -> bytes:
    out = io.StringIO()
    writer = csv.DictWriter(out, ["image", "score", "seuil", "prediction", "temps_s", "image_sha256", "avertissement"])
    writer.writeheader()
    for row, r in zip(rows(results), results):
        writer.writerow({**row, "image": spreadsheet_text(r.name), "image_sha256": r.image_id, "avertissement": NOTICE})
    return out.getvalue().encode("utf-8-sig")        # BOM: accents are read correctly by Excel


def to_json(results, bank: Bank, calibration: b3.ConformalCalibration) -> bytes:
    data = {
        "avertissement": NOTICE,
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "methode": "PatchCore + B3 sous l'éclairage de référence (étapes 1 à 4, sans B1 ni B2)",
        "protocole": {"version": protocol_version(), "alpha": calibration.alpha},
        "modele": {"backbone": "wide_resnet50_2", "poids_sha256": pc.WEIGHTS_SHA256,
                   "configuration": bank.model.config.to_dict()},
        "memoire": {"images": bank.report.images, "patches_extraits": bank.report.patches,
                    "patches_memorises": bank.report.bank_size, "secondes": round(bank.seconds, 3),
                    "image_sha256": list(bank.image_ids)},
        "calibration": {"images": calibration.n, "rang_k": calibration.k, "seuil": calibration.threshold,
                        "scores_tries": list(calibration.scores), "image_sha256": list(calibration.image_ids)},
        "resume": summary(results),
        "resultats": [{**row, "image_sha256": r.image_id} for row, r in zip(rows(results), results)],
    }
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
