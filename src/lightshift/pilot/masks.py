"""Pilot mask pipeline and crop check (docs/MILESTONE3_PILOT_PLAN.md §5, D20, R3, R4, V1).

R3: masks are not assumed to be 0/255. Each raw mask's PIL mode and value set are inspected.
Supported without a mapping: value sets contained in {0, 1} or in {0, 255}, in modes "1", "L",
"I", "I;16" or "RGB" with three identical channels; value > 0 is a defect. A multiclass mask is
read only through an official, documented mapping (values -> 0/1, with its source). Anything else
-- palette ("P") or alpha modes, other value sets, a mapping without a source or missing values --
raises MaskEncodingError: STOP, the encoding cannot be interpreted safely.

R4: binary mask -> Resize(256) on the short side with NEAREST interpolation -> CenterCrop(224).
The image and the mask use the same Resize/CenterCrop geometry. The Milestone 2 gate mask
transform (bilinear, then "value == 1") is not used here and is not changed.

D20, V1 (per object):
  crop_loss_percent = masks_emptied_by_crop / masks_nonempty_before_crop * 100
"before" = after the nearest-neighbour Resize(256), "after" = after CenterCrop(224). STOP if it is
strictly more than 5 %. Masks emptied by the resize are counted separately and are not in the
numerator; the percentage over all originally defective images is reported separately.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from lightshift import patchcore as pc

CROP_LOSS_STOP_PERCENT = 5          # D20, V1: STOP if strictly more
INTEGER_MODES = ("1", "L", "I", "I;16")
BINARY_ENCODINGS = {"0/1": frozenset({0, 1}), "0/255": frozenset({0, 255})}


class MaskEncodingError(ValueError):
    """STOP: the mask encoding cannot be interpreted safely (R3)."""


@dataclass(frozen=True)
class MulticlassMapping:
    """An official, documented mapping from mask values to 0 (normal) / 1 (defect)."""

    values: dict
    source: str

    def __post_init__(self):
        if not str(self.source).strip():
            raise MaskEncodingError("a multiclass mapping needs its documented source")
        if not self.values or any(v not in (0, 1) for v in self.values.values()):
            raise MaskEncodingError("a multiclass mapping must send every value to 0 or 1")


def mask_values(image: Image.Image) -> np.ndarray:
    """Raw values of a mask as an integer array, without any conversion that could hide its encoding."""
    if image.mode == "RGB":
        x = np.asarray(image)
        if not ((x[..., 0] == x[..., 1]).all() and (x[..., 1] == x[..., 2]).all()):
            raise MaskEncodingError("RGB mask with different channels")
        return x[..., 0].astype(np.int64)
    if image.mode not in INTEGER_MODES:
        raise MaskEncodingError(f"mask mode {image.mode!r} is not supported (R3)")
    return np.asarray(image).astype(np.int64)


def inspect_mask(image: Image.Image) -> dict:
    """Mode and value set of a raw mask (logged per mask in step 6a). Never raises."""
    info = {"mode": image.mode, "size": list(image.size)}
    try:
        values = np.unique(mask_values(image))
        info["values"] = [int(v) for v in values[:32]]
        info["n_values"] = int(len(values))
    except MaskEncodingError as error:
        info["error"] = str(error)
    return info


def encoding_of(values) -> str:
    """Name of the binary encoding a value set belongs to, or raise MaskEncodingError."""
    present = frozenset(int(v) for v in values)
    if not present:
        raise MaskEncodingError("empty mask array")
    if present <= BINARY_ENCODINGS["0/1"]:
        return "0/1"
    if present <= BINARY_ENCODINGS["0/255"]:
        return "0/255"
    raise MaskEncodingError(f"value set {sorted(present)[:8]} is neither {{0, 1}} nor {{0, 255}}; "
                            "a multiclass mask needs its official mapping")


def binarize_mask(image: Image.Image, mapping: MulticlassMapping | None = None) -> tuple[np.ndarray, str]:
    """Binary uint8 mask (1 = defect) at the original resolution, and the encoding used."""
    if mapping is not None:
        if image.mode == "P":
            values = np.asarray(image).astype(np.int64)      # palette indices, mapped explicitly
        else:
            values = mask_values(image)
        unknown = sorted(set(np.unique(values).tolist()) - set(mapping.values))
        if unknown:
            raise MaskEncodingError(f"values {unknown[:8]} are not in the documented mapping")
        lut = {int(k): int(v) for k, v in mapping.values.items()}
        out = np.vectorize(lut.__getitem__, otypes=[np.uint8])(values)
        return out, f"multiclass ({mapping.source})"
    values = mask_values(image)
    encoding = encoding_of(np.unique(values))
    return (values > 0).astype(np.uint8), encoding


def pilot_mask_pipeline(binary: np.ndarray, config=pc.PatchCoreConfig()) -> tuple[np.ndarray, np.ndarray]:
    """Binary mask -> (after nearest Resize(resize), after CenterCrop(imagesize)), both uint8 0/1 (R4)."""
    b = np.asarray(binary)
    if b.ndim != 2 or not np.isin(b, (0, 1)).all():
        raise ValueError("pilot_mask_pipeline needs a 2-D binary 0/1 mask")
    image = Image.fromarray(b.astype(np.uint8))          # 2-D uint8 -> mode "L"
    resized = T.Resize(config.resize, interpolation=InterpolationMode.NEAREST)(image)
    cropped = T.CenterCrop(config.imagesize)(resized)
    return np.asarray(resized, dtype=np.uint8), np.asarray(cropped, dtype=np.uint8)


def evaluation_mask(image: Image.Image | None, config=pc.PatchCoreConfig(), mapping=None) -> np.ndarray:
    """224 x 224 bool mask used for AU-PRO and pixel AUROC in the pilot (zeros for a normal image)."""
    if image is None:
        return np.zeros((config.imagesize, config.imagesize), dtype=bool)
    binary, _ = binarize_mask(image, mapping)
    return pilot_mask_pipeline(binary, config)[1].astype(bool)


def crop_check(entries, config=pc.PatchCoreConfig()) -> dict:
    """Crop check of one object (D20, R4, V1).

    `entries`: iterable of (image_id, binary mask at original resolution) for the object's
    originally defective test images. Returns counts, per-image rows and the STOP decision.
    """
    rows = []
    for image_id, binary in entries:
        before, after = pilot_mask_pipeline(binary, config)
        raw_nonempty = bool(np.asarray(binary).any())
        before_nonempty, after_nonempty = bool(before.any()), bool(after.any())
        rows.append(dict(
            image_id=str(image_id),
            raw_nonempty=raw_nonempty,
            nonempty_before_crop=before_nonempty,
            emptied_by_resize=raw_nonempty and not before_nonempty,
            emptied_by_crop=before_nonempty and not after_nonempty,
            area_kept_fraction=float(after.sum() / before.sum()) if before_nonempty else None,
        ))
    n_defective = len(rows)
    n_before = sum(r["nonempty_before_crop"] for r in rows)
    n_crop = sum(r["emptied_by_crop"] for r in rows)
    out = dict(
        originally_defective_images=n_defective,
        raw_masks_empty=sum(not r["raw_nonempty"] for r in rows),
        masks_emptied_by_resize=sum(r["emptied_by_resize"] for r in rows),
        masks_nonempty_before_crop=n_before,
        masks_emptied_by_crop=n_crop,
        crop_loss_percent=(100.0 * n_crop / n_before) if n_before else None,
        crop_loss_percent_of_all_defective=(100.0 * n_crop / n_defective) if n_defective else None,
        stop_threshold_percent=CROP_LOSS_STOP_PERCENT,
        rows=rows,
    )
    if n_before == 0:
        out["status"] = "STOP"
        out["reason"] = "no mask is nonempty before the crop: the crop loss is undefined"
    elif n_crop * 100 > CROP_LOSS_STOP_PERCENT * n_before:        # strictly more than 5 %, exact integers
        out["status"] = "STOP"
        out["reason"] = f"crop_loss_percent {out['crop_loss_percent']:.2f} > {CROP_LOSS_STOP_PERCENT}"
    else:
        out["status"] = "PASS"
        out["reason"] = f"crop_loss_percent {out['crop_loss_percent']:.2f} <= {CROP_LOSS_STOP_PERCENT}"
    return out


def encoding_summary(inspections) -> dict:
    """Per-object count of modes, encodings and errors from `inspect_mask` results (logged in step 6a)."""
    modes, encodings, errors = {}, {}, []
    for image_id, info in inspections:
        modes[info["mode"]] = modes.get(info["mode"], 0) + 1
        if "error" in info:
            errors.append({"image_id": str(image_id), "error": info["error"]})
            continue
        try:
            name = encoding_of(info["values"]) if info["n_values"] <= 32 else None
            if name is None:
                raise MaskEncodingError("more than 32 distinct values")
        except MaskEncodingError as error:
            errors.append({"image_id": str(image_id), "error": str(error)})
            continue
        encodings[name] = encodings.get(name, 0) + 1
    return {"modes": modes, "encodings": encodings, "errors": errors,
            "status": "STOP" if errors else "PASS"}
