"""Summarise the official M2AD metadata file (meta_unsupervised.json).

The file comes from jsons.zip in the Hugging Face dataset Darren1988/M2AD.
It lists every image of the official unsupervised split. This script reads
only that file: no image is opened.

    python experiments/inspect_m2ad_metadata.py <meta_unsupervised.json> [--out results/m2ad_metadata/summary.json]

Checks, each reported as a boolean in the summary:
- the file name of every image is A<view>_I<illumination>.png and agrees
  with the "view" and "illumination" fields;
- the specimen folder name agrees with the "object_name" field;
- no specimen is in both train and test (split unit = specimen);
- train contains normal images only;
- every specimen has the same full grid of views x illuminations.
"""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

NAME = re.compile(r"^A(\d{3})_I(\d{2})\.png$")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse(record):
    parts = record["img_path"].split("/")
    if len(parts) != 4:
        raise ValueError(f"unexpected path depth: {record['img_path']}")
    category, kind, specimen, filename = parts
    match = NAME.match(filename)
    return category, kind, specimen, filename, match


def summarise(meta):
    checks = Counter()
    categories = {}
    views_all, lights_all = set(), set()
    for split in ("train", "test"):
        for category, records in meta[split].items():
            entry = categories.setdefault(category, {
                "train": Counter(), "test": Counter(),
                "specimens": {"train": defaultdict(set), "test": defaultdict(set)},
                "grid": defaultdict(set), "kinds": defaultdict(set),
                "specimen_anomaly": {}, "image_anomaly_in_ng": Counter(),
                "mask_paths": 0, "detectable": Counter(),
            })
            for record in records:
                cat, kind, specimen, filename, match = parse(record)
                checks["records"] += 1
                checks["category_ok"] += cat == category == record["cls_name"]
                checks["name_ok"] += bool(match)
                if match:
                    checks["view_ok"] += match.group(1) == record["view"]
                    checks["illumination_ok"] += match.group(2) == record["illumination"]
                checks["specimen_ok"] += specimen == record["object_name"]
                key = (kind, specimen)
                entry[split][kind] += 1
                entry["specimens"][split][kind].add(specimen)
                entry["grid"][key].add((record["view"], record["illumination"]))
                entry["kinds"][specimen].add(kind)
                entry["specimen_anomaly"].setdefault(key, set()).add(record["object_anomaly"])
                if kind != "Good":
                    entry["image_anomaly_in_ng"][record["image_anomaly"]] += 1
                entry["mask_paths"] += bool(record["mask_path"])
                entry["detectable"][str(record["detectable"])] += 1
                views_all.add(record["view"])
                lights_all.add(record["illumination"])

    out = {"categories": {}, "views": sorted(views_all), "illuminations": sorted(lights_all)}
    full_grid = {(v, i) for v in views_all for i in lights_all}
    all_ok = {"split_disjoint": True, "train_normal_only": True, "full_grid": True,
              "anomaly_label_matches_folder": True, "folder_unique_per_specimen": True}
    for category, entry in sorted(categories.items()):
        train_ids = set().union(*entry["specimens"]["train"].values()) if entry["specimens"]["train"] else set()
        test_ids = set().union(*entry["specimens"]["test"].values()) if entry["specimens"]["test"] else set()
        disjoint = not (train_ids & test_ids)
        train_normal = set(entry["train"]) <= {"Good"}
        grids = {len(g) for g in entry["grid"].values()}
        full = all(g == full_grid for g in entry["grid"].values())
        label_ok = all(
            labels == ({0} if kind == "Good" else {1})
            for (kind, _), labels in entry["specimen_anomaly"].items()
        )
        unique_kind = all(len(k) == 1 for k in entry["kinds"].values())
        all_ok["split_disjoint"] &= disjoint
        all_ok["train_normal_only"] &= train_normal
        all_ok["full_grid"] &= full
        all_ok["anomaly_label_matches_folder"] &= label_ok
        all_ok["folder_unique_per_specimen"] &= unique_kind
        n_good = len(entry["specimens"]["train"].get("Good", ())) + len(entry["specimens"]["test"].get("Good", ()))
        out["categories"][category] = {
            "train_images": dict(entry["train"]),
            "test_images": dict(entry["test"]),
            "train_specimens": {k: len(v) for k, v in entry["specimens"]["train"].items()},
            "test_specimens": {k: len(v) for k, v in entry["specimens"]["test"].items()},
            "normal_specimens_total": n_good,
            "train_share_of_normal_specimens": round(
                len(entry["specimens"]["train"].get("Good", ())) / n_good, 4) if n_good else None,
            "images_per_specimen": sorted(grids),
            "ng_images_by_image_anomaly": {str(k): v for k, v in sorted(entry["image_anomaly_in_ng"].items())},
            "records_with_mask_path": entry["mask_paths"],
            "detectable_values": dict(entry["detectable"].most_common(5)),
            "split_disjoint": disjoint,
            "train_normal_only": train_normal,
            "full_grid": full,
        }
    totals = Counter()
    for c in out["categories"].values():
        for split in ("train_images", "test_images"):
            for kind, n in c[split].items():
                totals[f"{split}_{kind}"] += n
        for split in ("train_specimens", "test_specimens"):
            for kind, n in c[split].items():
                totals[f"{split}_{kind}"] += n
    out["totals"] = dict(sorted(totals.items()))
    out["totals"]["images"] = checks["records"]
    out["field_checks"] = {k: checks[k] == checks["records"] for k in
                           ("category_ok", "name_ok", "view_ok", "illumination_ok", "specimen_ok")}
    out["structure_checks"] = all_ok
    return out


def per_view(meta):
    """For each view and category: defective specimens whose defect is visible
    in that view, and detectable / visible images under each illumination.

    Metadata only: used to check that a fixed view leaves defects to detect
    in every category. No detection result is involved.
    """
    table = {}
    for category, records in meta["test"].items():
        for record in records:
            if record["object_anomaly"] != 1:
                continue
            view = table.setdefault(record["view"], {}).setdefault(category, {
                "visible_specimens": set(), "visible_images": Counter(), "detectable_images": Counter()})
            if record["image_anomaly"] == 1:
                view["visible_specimens"].add(record["object_name"])
                view["visible_images"][record["illumination"]] += 1
                view["detectable_images"][record["illumination"]] += record["detectable"] is True
    out = {}
    for v, cats in sorted(table.items()):
        out[v] = {}
        for c, e in sorted(cats.items()):
            out[v][c] = {
                "visible_defective_specimens": len(e["visible_specimens"]),
                "detectable_min_over_illuminations": min(e["detectable_images"].values()) if e["detectable_images"] else 0,
                "detectable_by_illumination": dict(sorted(e["detectable_images"].items())),
            }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("meta", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    with open(args.meta, encoding="utf-8") as handle:
        meta = json.load(handle)
    summary = {"source_file": args.meta.name, "source_sha256": sha256(args.meta)}
    summary.update(summarise(meta))
    summary["per_view"] = per_view(meta)
    text = json.dumps(summary, indent=2, sort_keys=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
