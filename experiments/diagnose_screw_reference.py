"""Milestone 2 diagnostic: the authors' own PatchCore code on MVTec AD screw.

Separate from the gate. Nothing under results/reproduction/ is read for
writing, and the gate verdict cannot change. It answers one question: does
the authors' released code (amazon-science/patchcore-inspection, commit
fcaa92f) give screw's published 96.4, or something close to our 95.3064?

    python experiments/diagnose_screw_reference.py --reference <clone at fcaa92f>

The authors' command line (bin/run_patchcore.py) runs unmodified, with the
gate's settings. This launcher adds only:

  1. timm placeholder. src/patchcore/backbones.py does `import timm` at the
     top; timm is used only inside the eval strings of other backbones
     (resnet200, vit_*, efficientnet_*, ...), never for "wideresnet50"
     (`models.wide_resnet50_2(pretrained=True)`). timm is not installed, so
     an empty module is registered:
         sys.modules.setdefault("timm", types.ModuleType("timm"))
  2. CPU device. `--gpu` is a click option with `multiple=True,
     default=[0]`, so the command line cannot give an empty list, and
     cuda:0 does not exist here. The launcher passes click's
     `default_map={"gpu": []}`; the authors' `set_torch_device([])` then
     returns the CPU ("If empty, cpu is used").
  3. Two pass-through observers, because run_patchcore.py does not save
     per-image scores. `PatchCore._predict_dataloader` and
     `metrics.compute_imagewise_retrieval_metrics` are wrapped: each calls the
     original with the same arguments, keeps a copy of its inputs or
     outputs, and returns the original result unchanged.

Outputs in --out (default results/diagnostics/screw_reference/):
  scores.csv     image ID, defect type, label, the authors' raw score
                 (squared L2, faiss IndexFlatL2), its square root, the
                 min-max normalised score their AUROC uses, and our gate score;
  summary.json   AUROCs (theirs, recomputed, ours, paper), command, reference
                 commit and cleanliness, configuration, versions, weights
                 SHA-256, runtime, peak RAM, comparison with our scores;
  reference_run/ the authors' own output folder (results.csv).
"""
import argparse
import csv
import ctypes
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_COMMIT = "fcaa92f124fb1ad74a7acf56726decd4b27cbcad"
WEIGHTS_SHA256 = "95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8"
OUR_GATE_SCORES = ROOT / "results" / "reproduction" / "screw" / "scores.csv"
OUR_AUROC = 95.3064
PAPER_AUROC = 96.4


def peak_rss_bytes():
    """Peak working set of this process (Windows), else ru_maxrss."""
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
        return {"peak_working_set": int(counters.PeakWorkingSetSize),
                "peak_pagefile_usage": int(counters.PeakPagefileUsage)}
    import resource
    return {"ru_maxrss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def git(path, *args):
    return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True).stdout.strip()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("C:/datasets/LightShift-PatchCore/MVTec-AD"))
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "diagnostics" / "screw_reference")
    args = parser.parse_args(argv)

    reference = args.reference.resolve()
    ref_head = git(reference, "rev-parse", "HEAD")
    ref_dirty = bool(git(reference, "status", "--porcelain"))
    if ref_head != REFERENCE_COMMIT or ref_dirty:
        raise SystemExit(f"reference must be a clean checkout of {REFERENCE_COMMIT}: HEAD {ref_head}, dirty {ref_dirty}")
    if (args.out / "summary.json").exists():
        raise SystemExit(f"{args.out} already holds a diagnostic; refusing to overwrite evidence")
    lightshift_git = {"commit": git(ROOT, "rev-parse", "HEAD"), "dirty": bool(git(ROOT, "status", "--porcelain"))}
    args.out.mkdir(parents=True, exist_ok=True)

    # Shim 1: timm placeholder (see the module docstring).
    sys.modules.setdefault("timm", types.ModuleType("timm"))
    sys.path.insert(0, str(reference / "src"))
    sys.path.insert(0, str(reference / "bin"))
    import numpy as np
    import torch
    import torchvision
    import faiss
    import sklearn
    from sklearn.metrics import roc_auc_score
    import patchcore.metrics
    import patchcore.patchcore
    import run_patchcore  # the authors' CLI module, unmodified

    # Observers (shim 3): call the original, keep a copy, return it unchanged.
    seen = {}
    original_predict = patchcore.patchcore.PatchCore._predict_dataloader

    def observed_predict(self, dataloader):
        result = original_predict(self, dataloader)
        seen["raw_scores"] = [float(s) for s in result[0]]
        seen["labels"] = [int(v) for v in result[2]]
        seen["items"] = [(c, a, p) for c, a, p, _ in dataloader.dataset.data_to_iterate]
        return result

    original_metrics = patchcore.metrics.compute_imagewise_retrieval_metrics

    def observed_metrics(weights, labels):
        result = original_metrics(weights, labels)
        seen["normalised_scores"] = [float(w) for w in weights]
        seen["metric_labels"] = [int(v) for v in labels]
        seen["auroc"] = float(result["auroc"])
        return result

    patchcore.patchcore.PatchCore._predict_dataloader = observed_predict
    patchcore.metrics.compute_imagewise_retrieval_metrics = observed_metrics

    reference_run = args.out / "reference_run"
    # Group options before RESULTS_PATH, as in the authors' sample_training.sh.
    cli = ["--seed", "0", "--log_group", "screw_wr50_p001", "--log_project", "milestone2_diagnostic",
           str(reference_run),
           "patch_core", "-b", "wideresnet50", "-le", "layer2", "-le", "layer3",
           "--pretrain_embed_dimension", "1024", "--target_embed_dimension", "1024",
           "--anomaly_scorer_num_nn", "1", "--patchsize", "3",
           "sampler", "-p", "0.01", "approx_greedy_coreset",
           "dataset", "--resize", "256", "--imagesize", "224", "-d", "screw", "mvtec", args.root.as_posix()]
    logging.basicConfig(level=logging.INFO)
    logging.getLogger(__name__).info("Command line arguments: %s", " ".join(cli))
    started = time.perf_counter()
    # Shim 2: --gpu defaults to [0]; an empty list selects the CPU.
    run_patchcore.main.main(args=cli, default_map={"gpu": []}, standalone_mode=False)
    runtime = time.perf_counter() - started

    # Join with our gate scores by image ID.
    ours = {r["image_id"]: r for r in csv.DictReader(open(OUR_GATE_SCORES, encoding="utf-8"))}
    rows = []
    for (classname, anomaly, path), raw, norm, label in zip(
            seen["items"], seen["raw_scores"], seen["normalised_scores"], seen["labels"]):
        image_id = f"{classname}/test/{anomaly}/{Path(path).name}"
        rows.append({"image_id": image_id, "defect_type": anomaly, "label": label,
                     "reference_raw_sq_l2": repr(raw), "reference_sqrt": repr(float(np.sqrt(raw))),
                     "reference_normalised": repr(norm),
                     "ours_gate_score": ours[image_id]["score"] if image_id in ours else ""})
    with open(args.out / "scores.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    ref_sqrt = np.array([float(r["reference_sqrt"]) for r in rows])
    our = np.array([float(r["ours_gate_score"]) for r in rows])
    labels = [r["label"] for r in rows]
    from scipy.stats import spearmanr
    auroc_ref_pct = 100 * seen["auroc"]
    summary = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": "separate diagnostic; cannot change the milestone 2 gate or its PASS verdict",
        "auroc_pct": {
            "reference_code": round(auroc_ref_pct, 4),
            "reference_recomputed_from_raw_scores": round(100 * roc_auc_score(labels, ref_sqrt), 4),
            "ours_gate": OUR_AUROC,
            "ours_recomputed_from_gate_scores_csv": round(100 * roc_auc_score(labels, our), 4),
            "paper_table_s1": PAPER_AUROC,
            "reference_minus_ours": round(auroc_ref_pct - OUR_AUROC, 4),
            "reference_minus_paper": round(auroc_ref_pct - PAPER_AUROC, 4),
        },
        "score_comparison": {
            "images": len(rows),
            "same_image_ids_and_order": [r["image_id"] for r in rows] == list(ours),
            "same_labels": labels == [int(ours[r["image_id"]]["label"]) for r in rows],
            "max_abs_diff_sqrt_vs_ours": float(np.max(np.abs(ref_sqrt - our))),
            "max_rel_diff_sqrt_vs_ours": float(np.max(np.abs(ref_sqrt - our) / np.abs(our))),
            "spearman": float(spearmanr(ref_sqrt, our).statistic),
        },
        "command": {
            "reference_cli": "bin/run_patchcore.py " + " ".join(cli),
            "launcher": "python experiments/diagnose_screw_reference.py --reference <clone> --root " + args.root.as_posix(),
            "shims": ["timm placeholder: sys.modules.setdefault('timm', types.ModuleType('timm'))",
                      "click default_map={'gpu': []} -> set_torch_device([]) -> cpu",
                      "pass-through observers on PatchCore._predict_dataloader and "
                      "metrics.compute_imagewise_retrieval_metrics (record only)"],
            "cli_defaults_left_as_is": {"batch_size": 2, "num_workers": 8, "faiss_num_workers": 8,
                                        "train_val_split": 1, "augment": False, "preprocessing": "mean",
                                        "aggregation": "mean", "patchscore": "max"},
        },
        "reference": {"repository": "https://github.com/amazon-science/patchcore-inspection",
                      "commit": ref_head, "dirty": ref_dirty, "licence": "Apache-2.0 (LICENSE kept in the clone)"},
        "effective_settings_checked_in_code": {
            "backbone": "models.wide_resnet50_2(pretrained=True) = torchvision IMAGENET1K_V1",
            "layers": ["layer2", "layer3"], "resize": 256, "center_crop": 224, "coreset": "approx_greedy_coreset, 1 %",
            "coreset_start_points": 10, "coreset_projection_dim": 128, "seed": 0,
            "k": "1: run_patchcore passes anomaly_scorer_num_nn=..., but PatchCore.load expects anomaly_score_num_nn, "
                 "so the value goes to **kwargs and the default 1 is always used",
            "nn": "faiss IndexFlatL2 (exact, squared L2), CPU", "image_score": "max patch score",
            "auroc": "sklearn roc_auc_score on min-max normalised scores",
        },
        "weights": {"file": str(Path(torch.hub.get_dir()) / "checkpoints" / "wide_resnet50_2-95faca4d.pth"),
                    "sha256": hashlib.sha256((Path(torch.hub.get_dir()) / "checkpoints" /
                                              "wide_resnet50_2-95faca4d.pth").read_bytes()).hexdigest()},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "torchvision": torchvision.__version__, "numpy": np.__version__, "faiss": faiss.__version__,
                     "scikit-learn": sklearn.__version__,
                     "click": importlib.metadata.version("click"), "scipy": importlib.metadata.version("scipy"),
                     "pillow": importlib.metadata.version("pillow")},
        "hardware": {"platform": platform.platform(), "processor": platform.processor(),
                     "cuda": torch.cuda.is_available(), "torch_threads": torch.get_num_threads()},
        "lightshift_git_at_start": lightshift_git,
        "runtime_seconds": round(runtime, 3),
        "peak_memory_bytes": peak_rss_bytes(),
    }
    if summary["weights"]["sha256"] != WEIGHTS_SHA256:
        summary["weights"]["warning"] = "SHA-256 differs from the gate's weights"
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"auroc_pct": summary["auroc_pct"], "score_comparison": summary["score_comparison"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
