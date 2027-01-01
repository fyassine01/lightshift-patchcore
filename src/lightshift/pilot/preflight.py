"""Visual-check evidence and attribution (docs/MILESTONE3_PILOT_PLAN.md §5, §7.4, D11, R8).

* Sample: per object, the defective test images at positions 1, 11, 21, ... of the split CSV order.
* Evidence: level 3 of the 5 test families plus blur and perspective, on the canonical 224 x 224
  input (R1), with the mask outline (none for perspective, which moves pixels); tiles downscaled for
  layout; an attribution footer and record (R8).
* Objective supplement: ratio of the defect-to-surrounding grey-level contrast after vs before the
  shift, from the mask (surrounding = a ring of RING_PX pixels around the mask).
* Judgement: human or delegated reviewer, never this code and never Claude. `judgement_template`
  writes an empty form; `flag_levels` applies the rule "flagged if invisible in >= 5 of 10".
  The check is complete only after the delegated reviewer has inspected the evidence (D11).
* Sharing: only this minimum evidence, never the dataset in bulk (R8).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from lightshift.pilot import transforms as pt

VISUAL_FAMILIES = pt.TEST_FAMILIES + pt.LIMIT_FAMILIES
VISUAL_LEVEL = 3
SAMPLE_START, SAMPLE_STEP, SAMPLE_SIZE = 1, 10, 10
RING_PX = 8
TILE_PX = 160
FLAG_MIN_INVISIBLE = 5
ATTRIBUTION = {
    "dataset": "VisA (Visual Anomaly dataset)",
    "paper": "Zou et al., \"SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and "
             "Segmentation\", ECCV 2022 (citation to be checked against the source when the report is written)",
    "licence": "CC BY 4.0, as identified by the delegated reviewer from the Amazon Science repository and the "
               "AWS Open Data Registry (R8); licence text not read by Claude",
    "licence_reference": "https://creativecommons.org/licenses/by/4.0/",
    "registry": "https://registry.opendata.aws/visa/",
    "metadata_discrepancy": "a third-party Anomalib licence description conflicts with these sources (C11)",
    "modifications": [
        "resized to 256 pixels on the short side and centre-cropped to 224 x 224",
        "synthetic shifts applied after the crop, family and level stated per tile",
        "masks binarized by the recorded encoding, resized with nearest-neighbour interpolation and cropped",
        "mask outlines drawn; tiles downscaled for layout",
    ],
    "sharing": "minimum evidence for review only; the dataset is never shared in bulk (R8)",
}


def visual_sample(defective_ids_in_csv_order, start: int = SAMPLE_START, step: int = SAMPLE_STEP,
                  size: int = SAMPLE_SIZE) -> list:
    """Images at 1-based positions start, start + step, ... (at most `size`)."""
    ids = list(defective_ids_in_csv_order)
    return [ids[i] for i in range(start - 1, len(ids), step)][:size]


def _grey(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=float)


def contrast_ring(mask: np.ndarray, ring_px: int = RING_PX) -> np.ndarray:
    """Exterior band of the defect mask: pixels outside the mask within `ring_px` (Euclidean) of it."""
    m = np.asarray(mask, dtype=bool)
    return (ndimage.distance_transform_edt(~m) <= ring_px) & ~m


def contrast_ratio(before: Image.Image, after: Image.Image, mask: np.ndarray, ring_px: int = RING_PX):
    """|mean(defect) - mean(ring)| after the shift / the same before. None if undefined.

    Decision E (Stage 3 review): the ring is an 8-pixel-wide exterior band around the defect mask, on
    the canonical 224 x 224 grid (after Resize(256) and CenterCrop(224), before the shift). The ratio
    is DESCRIPTIVE evidence for the visual pre-flight only (D11); it is never a scoring criterion.
    """
    m = np.asarray(mask, dtype=bool)
    if m.shape != (pt.pc.PatchCoreConfig().imagesize,) * 2 or before.size != after.size or \
            before.size != (m.shape[1], m.shape[0]):
        raise ValueError("contrast ratio: mask and images must be on the canonical 224 x 224 grid")
    if not m.any():
        return None
    ring = contrast_ring(m, ring_px)
    if not ring.any():
        return None
    g0, g1 = _grey(before), _grey(after)
    c0 = abs(g0[m].mean() - g0[ring].mean())
    c1 = abs(g1[m].mean() - g1[ring].mean())
    return None if c0 == 0 else float(c1 / c0)


def _outline(image: Image.Image, mask: np.ndarray) -> Image.Image:
    m = np.asarray(mask, dtype=bool)
    edge = m & ~ndimage.binary_erosion(m)
    rgb = np.asarray(image.convert("RGB")).copy()
    rgb[edge] = (255, 0, 0)
    return Image.fromarray(rgb)


def render_contact_sheet(rows, path, attribution: dict = ATTRIBUTION, tile: int = TILE_PX) -> dict:
    """rows: list of (image_id, original PIL image, 224 x 224 bool mask). Writes a PNG and its JSON record.

    Columns: reference, then level 3 of every visual family. Returns the record (contrast ratios included).
    """
    path = Path(path)
    columns = [("reference", 0)] + [(f, VISUAL_LEVEL) for f in VISUAL_FAMILIES]
    header, footer = 18, 28
    sheet = Image.new("RGB", (tile * len(columns), header + tile * len(rows) + footer), "white")
    draw = ImageDraw.Draw(sheet)
    for c, (family, level) in enumerate(columns):
        draw.text((c * tile + 3, 3), f"{family} {level}" if level else family, fill="black")
    record = {"tiles": [], "columns": [f"{f}:{lvl}" for f, lvl in columns], "attribution": attribution,
              "judgement": "not made by this code; recorded by a human or the delegated reviewer (D11)"}
    for r, (image_id, original, mask) in enumerate(rows):
        base = pt.canonical_image(original)
        for c, (family, level) in enumerate(columns):
            shifted = pt.shifted_canonical(original, family, level)
            moves = family == "perspective"
            tile_image = shifted if moves else _outline(shifted, mask)
            sheet.paste(tile_image.resize((tile, tile), Image.Resampling.BILINEAR), (c * tile, header + r * tile))
            record["tiles"].append({"image_id": str(image_id), "family": family, "level": level,
                                    "contrast_ratio": None if (moves or level == 0) else contrast_ratio(base, shifted, mask),
                                    "mask_outline": not moves})
    draw.text((3, header + tile * len(rows) + 4),
              "VisA (Zou et al., ECCV 2022), CC BY 4.0. Modified: resized, cropped, shifted, outlined, downscaled.",
              fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    path.with_suffix(".json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def judgement_template(path, obj: str, image_ids) -> Path:
    """Empty form: one row per (image, family) at level 3; `visible` is filled by the reviewer (yes / no)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["object", "image_id", "family", "level", "visible", "judged_by", "date"])
        for image_id in image_ids:
            for family in VISUAL_FAMILIES:
                writer.writerow([obj, image_id, family, VISUAL_LEVEL, "", "", ""])
    return path


def flag_levels(judgement_rows, min_invisible: int = FLAG_MIN_INVISIBLE) -> dict:
    """{(object, family): {"invisible": n, "judged": m, "flagged": bool}}; refuses an incomplete form."""
    out = {}
    for row in judgement_rows:
        visible = str(row["visible"]).strip().lower()
        if visible not in ("yes", "no"):
            raise ValueError(f"judgement missing for {row['object']} {row['image_id']} {row['family']}")
        key = (row["object"], row["family"])
        entry = out.setdefault(key, {"invisible": 0, "judged": 0})
        entry["judged"] += 1
        entry["invisible"] += visible == "no"
    for entry in out.values():
        entry["flagged"] = entry["invisible"] >= min_invisible
    return out
