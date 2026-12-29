"""Milestone 2 gate: vanilla PatchCore, authors' settings, 1 % coreset, on MVTec AD.

    python experiments/reproduce_patchcore.py [--root PATH] [--categories screw pill capsule]

Categories run one after another, each in its own process so that its peak
RAM is measured alone. For each category the worker writes, under
results/reproduction/<category>/:
  scores.csv   raw image scores with image IDs and labels (no threshold);
  record.json  commit, config and its hash, seed, image IDs, versions,
               hardware, runtimes, peak RAM, bank size and metrics.
The driver then writes results/reproduction/gate.json with PASS / FAIL /
NOT RUN per category and overall (lightshift.reproduction.gate_verdict).

Metrics are computed by our own code (lightshift.metrics). Image AUROC
decides the gate. Pixel AUROC and AU-PRO@0.30 are secondary: masks are
resized like the images and a pixel counts as defective only when its value
is 1 after resizing (int cast), as in the reference metrics code.

Nothing is run unless the dataset readiness (experiments/verify_datasets.py)
is FULL_PASS or GATE_PASS; otherwise every category is NOT RUN and the
readiness report is stored in gate.json. --random-weights is for tests only: such a run never gives a
gate verdict.
"""
import argparse
import csv
import ctypes
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from experiments.verify_datasets import (DATASETS_TOML, FULL_PASS, GATE_PASS, check_dataset,  # noqa: E402
                                         dataset_root)
from lightshift import patchcore as pc  # noqa: E402
from lightshift.metrics import au_pro, auroc, pixel_auroc  # noqa: E402
from lightshift.reproduction import gate_verdict, load_reproduction  # noqa: E402
from lightshift.runlog import git_state, write_run_record  # noqa: E402

OUT_DIR = ROOT / "results" / "reproduction"


def peak_rss_bytes():
    """Peak resident memory of this process (Windows: peak working set)."""
    if platform.system() == "Windows":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        query = kernel32.K32GetProcessMemoryInfo
        query.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
        query.restype = ctypes.c_int
        if not query(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return None
        return int(counters.PeakWorkingSetSize)
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if platform.system() == "Darwin" else peak * 1024)


class MVTecImages(torch.utils.data.Dataset):
    """Same file order as the reference MVTecDataset: types sorted, files sorted."""

    def __init__(self, root, category, split, config):
        self.base = Path(root) / category
        self.split = split
        self.image_tf = pc.image_transform(config)
        self.mask_tf = pc.mask_transform(config)
        self.items = []
        for kind in sorted(p.name for p in (self.base / split).iterdir() if p.is_dir()):
            for path in sorted((self.base / split / kind).iterdir()):
                if path.is_file():
                    mask = None
                    if split == "test" and kind != "good":
                        mask = self.base / "ground_truth" / kind / f"{path.stem}_mask.png"
                    self.items.append((kind, path, mask))
        self.size = config.imagesize

    def __len__(self):
        return len(self.items)

    def image_id(self, i):
        kind, path, _ = self.items[i]
        return f"{self.base.name}/{self.split}/{kind}/{path.name}"

    def __getitem__(self, i):
        kind, path, mask = self.items[i]
        image = self.image_tf(Image.open(path).convert("RGB"))
        if mask is not None:
            m = self.mask_tf(Image.open(mask))[0]
        else:
            m = torch.zeros(self.size, self.size)
        return image, m, int(kind != "good")


def run_category(root, category, seed, pretrained, out_dir, with_pixel=True):
    """Worker: fit and score one category; returns the record dict."""
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    config = pc.PatchCoreConfig(seed=seed)
    started = time.perf_counter()
    # Same order as run_patchcore.py: seed, build the backbone, fit through a DataLoader.
    pc.fix_seeds(seed)
    model = pc.PatchCore(config, backbone=pc.load_backbone(config, pretrained=pretrained))
    train = MVTecImages(root, category, "train", config)
    test = MVTecImages(root, category, "test", config)
    loader = torch.utils.data.DataLoader(train, batch_size=2, shuffle=False, num_workers=0)
    report = model.fit(images for images, _, _ in loader)

    scores, labels, maps, masks, batch_seconds = [], [], [], [], []
    predict_start = time.perf_counter()
    for images, m, y in torch.utils.data.DataLoader(test, batch_size=2, shuffle=False, num_workers=0):
        t0 = time.perf_counter()
        s, _, seg = model.predict(images, with_maps=with_pixel)
        batch_seconds.append((time.perf_counter() - t0) / len(images))
        scores.extend(map(float, s))
        labels.extend(int(v) for v in y)
        if with_pixel:
            maps.extend(seg)
            masks.extend(m.numpy().astype(int))
    predict_seconds = time.perf_counter() - predict_start

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "scores.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "defect_type", "label", "score"])
        for i, (score, label) in enumerate(zip(scores, labels)):
            writer.writerow([test.image_id(i), test.items[i][0], label, repr(score)])

    metrics = {"image_auroc_pct": round(100 * auroc(labels, scores), 4)}
    if with_pixel:
        metrics["pixel_auroc_pct"] = round(100 * pixel_auroc(masks, maps), 4)
        metrics["au_pro_030_pct"] = round(100 * au_pro(masks, maps, 0.30), 4)
        metrics["secondary_note"] = "all test images; mask pixel defective iff value == 1 after resize (reference int cast)"
    extra = {
        "category": category,
        "dataset_root": str(root),
        "pretrained_weights": pretrained,
        "weights_sha256": pc.WEIGHTS_SHA256 if pretrained else None,
        "reference_code": {"repository": pc.REFERENCE_REPOSITORY, "commit": pc.REFERENCE_COMMIT},
        "counts": {"train": len(train), "test": len(test), "test_defective": int(sum(labels)),
                   "test_good": int(len(labels) - sum(labels))},
        "bank": {"patches": report.patches, "bank_size": report.bank_size, "grid": list(report.grid),
                 "bytes": int(report.bank_size * config.target_embed_dimension * 4)},
        "runtime_seconds": {"embed_train": round(report.embed_seconds, 3),
                            "coreset": round(report.coreset_seconds, 3),
                            "predict_test": round(predict_seconds, 3),
                            "total": round(time.perf_counter() - started, 3),
                            "per_image_mean": round(float(np.mean(batch_seconds)), 4),
                            "per_image_p95": round(float(np.percentile(batch_seconds, 95)), 4),
                            "note": "per-image values are batch time / batch size (batch 2)"},
        "torch_threads": torch.get_num_threads(),
        "peak_rss_bytes": peak_rss_bytes(),
        "metrics": metrics,
    }
    return write_run_record(
        out_dir / "record.json", run_name=f"patchcore-reproduction-{category}", seed=seed,
        config=config.to_dict(), groups={"bank": [train.image_id(i) for i in range(len(train))],
                                         "test": [test.image_id(i) for i in range(len(test))]},
        extra=extra,
    )


def drive(root, categories, seed, pretrained, out_dir, allow_dirty):
    reproduction = load_reproduction()
    git = git_state()
    gate = {"date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "git": git,
            "dataset_root": str(root) if root else None, "categories": {}, "seed": seed,
            "pretrained_weights": pretrained}
    import tomllib
    with open(DATASETS_TOML, "rb") as handle:
        dataset_config = tomllib.load(handle)["mvtec_ad"]
    readiness = check_dataset("mvtec_ad", root, dataset_config)
    gate["dataset_readiness"] = {k: readiness.get(k) for k in
                                 ("status", "reason", "present", "missing", "problems", "gate_categories")}
    if readiness["status"] not in (FULL_PASS, GATE_PASS):
        for c in categories:
            gate["categories"][c] = {"status": "NOT RUN", "reason": f"dataset readiness {readiness['status']}"}
    else:
        if git.get("dirty") and not allow_dirty:
            raise SystemExit("working tree has uncommitted changes: commit first, or pass --allow-dirty (recorded)")
        for c in categories:
            args = [sys.executable, str(Path(__file__).resolve()), "--worker", c, "--root", str(root),
                    "--seed", str(seed), "--out-dir", str(out_dir)]
            if not pretrained:
                args.append("--random-weights")
            print(f"[{time.strftime('%H:%M:%S')}] {c}: running", flush=True)
            done = subprocess.run(args, capture_output=True, text=True)
            if done.returncode != 0:
                gate["categories"][c] = {"status": "NOT RUN", "reason": "worker failed",
                                         "stderr_tail": done.stderr[-2000:]}
                continue
            record = json.loads((out_dir / c / "record.json").read_text(encoding="utf-8"))
            gate["categories"][c] = {"status": "MEASURED", **record["extra"]["metrics"],
                                     "runtime_seconds": record["extra"]["runtime_seconds"]["total"],
                                     "peak_rss_bytes": record["extra"]["peak_rss_bytes"],
                                     "bank_size": record["extra"]["bank"]["bank_size"]}
            print(f"[{time.strftime('%H:%M:%S')}] {c}: image AUROC {record['extra']['metrics']['image_auroc_pct']}", flush=True)
    measured = {c: v["image_auroc_pct"] for c, v in gate["categories"].items() if v["status"] == "MEASURED"}
    verdict = gate_verdict(measured, reproduction)
    if not pretrained:
        verdict = dict(verdict, status="NOT RUN", note="random weights: test run, no verdict")
        for row in verdict["rows"]:
            row["status"] = "NOT RUN"
    gate["verdict"] = verdict
    for row in verdict["rows"]:
        if row["category"] in gate["categories"]:
            gate["categories"][row["category"]]["status"] = row["status"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gate.json").write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    return gate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--categories", nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--random-weights", action="store_true", help="tests only; never a gate verdict")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        run_category(args.root, args.worker, args.seed, not args.random_weights, args.out_dir / args.worker)
        return 0
    import tomllib
    with open(DATASETS_TOML, "rb") as handle:
        root = args.root or dataset_root(tomllib.load(handle)["mvtec_ad"])
    categories = args.categories or load_reproduction()["gate"]["categories"]
    gate = drive(root, categories, args.seed, not args.random_weights, args.out_dir, args.allow_dirty)
    print(json.dumps({"verdict": gate["verdict"], "categories": gate["categories"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
