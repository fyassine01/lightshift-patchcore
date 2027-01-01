"""Milestone 3 data groups (docs/MILESTONE3_PILOT_PLAN.md §7, D10, D14).

Per object and split seed s (one seed drives the split and the coreset, D14):
* source_calibration: 20 training normals -> fixed source threshold (conformal, alpha = 0.10);
* target_pool: 80 training normals -> mu_t under each condition (D5); kept aside for the next milestone;
* bank: every other training normal -> memory bank, mu_s and sigma_s;
* test: the official test set (normal and anomalous), never split.
Scene = original image, identified by its full relative path (§7.3). The clarification of D10
changes neither the membership nor the provenance of these groups: sizes and sources are those of
PROTOCOL.md §4 ("as MVTec AD" for VisA), and correction / calibration are not drawn.
"""
from __future__ import annotations

import csv
from pathlib import Path

from lightshift.splits import check_disjoint, check_manifest, split_scenes

SOURCE_CALIBRATION = 20
TARGET_POOL = 80
PILOT_GROUPS = ("bank", "source_calibration", "target_pool", "test")
PROTOCOL_SIZES = {"source_calibration": SOURCE_CALIBRATION, "target_pool": TARGET_POOL}


def build_groups(train_ids, test_ids, seed: int, sizes: dict | None = None) -> dict:
    """Groups of one object for one seed. `sizes` other than the protocol's are for synthetic tests only."""
    sizes = dict(PROTOCOL_SIZES if sizes is None else sizes)
    if set(sizes) != set(PROTOCOL_SIZES):
        raise ValueError(f"sizes must give exactly {sorted(PROTOCOL_SIZES)}")
    train = split_scenes(train_ids, sizes, seed, rest="bank")
    if not train["bank"]:
        raise ValueError("no training image left for the bank")
    test = sorted(map(str, test_ids))
    overlap = set(test) & set(map(str, train_ids))
    if overlap:
        raise ValueError(f"{len(overlap)} images are both training and test images")
    groups = {"bank": train["bank"], "source_calibration": train["source_calibration"],
              "target_pool": train["target_pool"], "test": test}
    check_disjoint(groups)
    return groups


def manifest_rows(obj: str, seed: int, groups: dict, labels: dict) -> list[dict]:
    """Manifest of one (object, seed): one row per image, scene = image (§7.3)."""
    rows = []
    for group in PILOT_GROUPS:
        for image_id in groups[group]:
            label = labels.get(image_id, 0) if group == "test" else 0
            rows.append({"object": obj, "seed": seed, "group": group, "image_id": image_id,
                         "scene_id": image_id, "label": int(label)})
    check_manifest(rows, require=PILOT_GROUPS)
    return rows


def read_visa_split(csv_path, obj: str) -> dict:
    """Training ids, test ids, labels and mask paths of one object from a VisA split CSV.

    Columns: object, split, label (normal / anomaly), image, mask. Only call this after
    access.require_real_data_access (R2: reading the CSV is real-data access).
    """
    train, test, labels, masks = [], [], {}, {}
    with Path(csv_path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["object"] != obj:
                continue
            if row["label"] not in ("normal", "anomaly"):
                raise ValueError(f"unknown label {row['label']!r}")
            image_id = row["image"]
            if row["split"] == "train":
                if row["label"] != "normal":
                    raise ValueError(f"anomalous training image {image_id}")
                train.append(image_id)
            elif row["split"] == "test":
                test.append(image_id)
                labels[image_id] = int(row["label"] == "anomaly")
                if labels[image_id]:
                    if not row.get("mask"):
                        raise ValueError(f"anomalous test image without a mask: {image_id}")
                    masks[image_id] = row["mask"]
            else:
                raise ValueError(f"unknown split {row['split']!r}")
    if not train or not test:
        raise ValueError(f"object {obj!r} not found in {Path(csv_path).name}")
    return {"train": train, "test": test, "labels": labels, "masks": masks}
