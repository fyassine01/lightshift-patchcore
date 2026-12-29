"""Check a local copy of a dataset against its official structure and split.

    python experiments/verify_datasets.py mvtec_ad [--root PATH] [--out report.json]
    python experiments/verify_datasets.py visa     [--root PATH]
    python experiments/verify_datasets.py m2ad     [--root PATH] [--meta meta_unsupervised.json]

The root defaults to the environment variable named in configs/datasets.toml
(MVTEC_AD_ROOT, VISA_ROOT, M2AD_ROOT), then to its default_root.
No image is decoded: only names, counts and the split files are checked.

Status (readiness):
  FULL_PASS  every category of the dataset is present and valid (MVTec AD:
             and the totals equal the paper's 5,354 / 1,725 images);
  GATE_PASS  MVTec AD only: screw, pill and capsule are each present and
             valid, other categories missing;
  PARTIAL    the categories present are valid, but required ones are missing
             (MVTec AD: at least one gate category);
  FAIL       a present category is corrupt or inconsistent (missing masks or
             files, empty folders, wrong split hash, wrong totals);
  NOT RUN    the dataset is unavailable (no root, or no category in it).
Exit code: 1 for FAIL, 0 otherwise.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import tomllib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS_TOML = ROOT / "configs" / "datasets.toml"
REPRODUCTION_TOML = ROOT / "configs" / "reproduction.toml"
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXT)


FULL_PASS, GATE_PASS, PARTIAL, FAIL, NOT_RUN = "FULL_PASS", "GATE_PASS", "PARTIAL", "FAIL", "NOT RUN"


def readiness(present, missing, problems, gate=None):
    """Classify a checked copy. present/missing: category names; gate: required subset or None."""
    if problems:
        return FAIL
    if not present:
        return NOT_RUN
    if not missing:
        return FULL_PASS
    if gate and set(gate) <= set(present):
        return GATE_PASS
    return PARTIAL


def verify_mvtec(root, config, totals=None):
    problems, categories = [], {}
    for category in config["categories"]:
        base = Path(root) / category
        if not base.is_dir():
            categories[category] = {"status": "MISSING"}
            continue
        train_dirs = sorted(p.name for p in (base / "train").iterdir() if p.is_dir()) if (base / "train").is_dir() else []
        if train_dirs != ["good"]:
            problems.append(f"{category}: train folders {train_dirs} != ['good']")
        test_types = sorted(p.name for p in (base / "test").iterdir() if p.is_dir()) if (base / "test").is_dir() else []
        if "good" not in test_types:
            problems.append(f"{category}: no test/good")
        entry = {"train_good": len(images(base / "train" / "good")) if "good" in train_dirs else 0,
                 "test": {}, "masks_missing": 0, "masks_extra": 0}
        for kind in test_types:
            files = images(base / "test" / kind)
            entry["test"][kind] = len(files)
            if kind == "good":
                if (base / "ground_truth" / "good").exists():
                    problems.append(f"{category}: unexpected ground_truth/good")
                continue
            masks = {p.name for p in images(base / "ground_truth" / kind)} if (base / "ground_truth" / kind).is_dir() else set()
            wanted = {f"{p.stem}_mask.png" for p in files}
            entry["masks_missing"] += len(wanted - masks)
            entry["masks_extra"] += len(masks - wanted)
        if entry["masks_missing"] or entry["masks_extra"]:
            problems.append(f"{category}: {entry['masks_missing']} masks missing, {entry['masks_extra']} extra")
        entry["test_good"] = entry["test"].get("good", 0)
        entry["test_defective"] = sum(n for k, n in entry["test"].items() if k != "good")
        entry["defect_types"] = len([k for k in entry["test"] if k != "good"])
        if entry["train_good"] == 0:
            problems.append(f"{category}: no training image")
        if "good" in test_types and entry["test_good"] == 0:
            problems.append(f"{category}: test/good is empty")
        if entry["defect_types"] == 0:
            problems.append(f"{category}: no defect type in test")
        empty = [k for k, n in entry["test"].items() if k != "good" and n == 0]
        if empty:
            problems.append(f"{category}: empty defect folders {empty}")
        entry["valid"] = not any(p.startswith(f"{category}:") for p in problems)
        categories[category] = entry
    present = [c for c, e in categories.items() if e.get("status") != "MISSING"]
    out = {"categories": categories, "present": present,
           "missing": [c for c in config["categories"] if c not in present]}
    if totals and len(present) == len(config["categories"]):
        n_all = sum(e["train_good"] + e["test_good"] + e["test_defective"] for e in categories.values())
        n_test = sum(e["test_good"] + e["test_defective"] for e in categories.values())
        out["totals"] = {"images": n_all, "test": n_test,
                         "paper_images": totals[0], "paper_test": totals[1]}
        if (n_all, n_test) != tuple(totals):
            problems.append(f"totals {n_all}/{n_test} != paper {totals[0]}/{totals[1]}")
    return out, problems


def verify_visa(root, config):
    """An object whose folder is absent is missing (PARTIAL); a present object with
    missing files, or a wrong split CSV, is a problem (FAIL)."""
    problems = []
    split = Path(root) / config["split_csv"]
    if not split.exists():
        present = [o for o in config["counts"] if (Path(root) / o).is_dir()]
        if not present:
            return {"present": [], "missing": list(config["counts"])}, []
        return {"split_csv": str(split), "present": present, "missing": []}, [f"{split} not found"]
    digest = sha256(split)
    if digest != config["split_csv_sha256"]:
        problems.append(f"split CSV sha256 {digest} != {config['split_csv_sha256']}")
    present = [o for o in config["counts"] if (Path(root) / o).is_dir()]
    counts, missing = Counter(), []
    with open(split, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            counts[(row["object"], row["split"], row["label"])] += 1
            if row["object"] not in present:
                continue
            for column in ("image", "mask"):
                if row.get(column) and not (Path(root) / row[column]).exists():
                    missing.append(row[column])
    observed = {}
    for obj, expected in config["counts"].items():
        got = [counts[(obj, "train", "normal")], counts[(obj, "test", "normal")], counts[(obj, "test", "anomaly")]]
        observed[obj] = got
        if got != list(expected):
            problems.append(f"{obj}: split CSV counts {got} != {list(expected)}")
    if missing:
        problems.append(f"{len(missing)} files listed in the split CSV are missing (first: {missing[0]})")
    return {"split_csv_sha256": digest, "counts": observed, "missing_files": len(missing),
            "present": present, "missing": [o for o in config["counts"] if o not in present]}, problems


def verify_m2ad(root, config, meta_path=None):
    problems = []
    meta_path = Path(meta_path) if meta_path else Path(root) / config["metadata_json"]
    if not meta_path.exists():
        return {"metadata_json": str(meta_path)}, [f"{meta_path} not found"]
    digest = sha256(meta_path)
    if digest != config["metadata_json_sha256"]:
        problems.append(f"metadata sha256 {digest} != {config['metadata_json_sha256']}")
    with open(meta_path, encoding="utf-8") as handle:
        meta = json.load(handle)
    categories = {}
    for category in config["categories"]:
        if not (Path(root) / category).is_dir():
            categories[category] = {"status": "MISSING"}
            continue
        listed = missing = masks_missing = 0
        for split in ("train", "test"):
            for record in meta[split].get(category, []):
                listed += 1
                missing += not (Path(root) / record["img_path"]).exists()
                if record["mask_path"]:
                    masks_missing += not (Path(root) / record["mask_path"]).exists()
        categories[category] = {"listed": listed, "missing_images": missing, "missing_masks": masks_missing}
        if missing or masks_missing:
            problems.append(f"{category}: {missing} images and {masks_missing} masks missing")
    present = [c for c, e in categories.items() if e.get("status") != "MISSING"]
    return {"metadata_sha256": digest, "categories": categories, "present": present,
            "missing": [c for c in config["categories"] if c not in present]}, problems


def dataset_root(config):
    """Environment variable first, then default_root; None when neither is set."""
    value = os.environ.get(config["root_env"]) or config.get("default_root") or ""
    return Path(value) if value else None


def check_dataset(name, root, config, meta=None):
    """Full report for one dataset copy, with its readiness status."""
    report = {"dataset": config["name"], "root_env": config["root_env"], "root": str(root) if root else None}
    if root is None or not Path(root).is_dir():
        where = f"{root} not found" if root is not None else "no root configured"
        report.update({"status": NOT_RUN, "reason": f"dataset unavailable: {where} "
                                                    f"(set {config['root_env']} or pass --root)"})
        return report
    gate = None
    if name == "mvtec_ad":
        with open(REPRODUCTION_TOML, "rb") as handle:
            reproduction = tomllib.load(handle)
        source = reproduction["source"]
        gate = reproduction["gate"]["categories"]
        details, problems = verify_mvtec(root, config, (source["mvtec_total_images"], source["mvtec_test_images"]))
    elif name == "visa":
        details, problems = verify_visa(root, config)
    else:
        details, problems = verify_m2ad(root, config, meta)
    report.update(details)
    report["problems"] = problems
    report["status"] = readiness(details.get("present", []), details.get("missing", []), problems, gate)
    if gate:
        report["gate_categories"] = {c: ("valid" if details["categories"][c].get("valid") else
                                         details["categories"][c].get("status", "invalid")) for c in gate}
    if report["status"] == NOT_RUN:
        report["reason"] = "dataset unavailable: no category found in the root"
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", choices=["mvtec_ad", "visa", "m2ad"])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--meta", type=Path, help="M2AD meta_unsupervised.json if not in the root")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    with open(DATASETS_TOML, "rb") as handle:
        config = tomllib.load(handle)[args.dataset]
    root = args.root or dataset_root(config)
    report = check_dataset(args.dataset, root, config, args.meta)
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 1 if report["status"] == FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
