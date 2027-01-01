"""Stage 4 harness: synthetic software and resource check of the pilot (docs/MILESTONE3_PILOT_PLAN.md §11, D1, D12).

    python experiments/m3_synthetic_resource_test.py [--objects capsules chewinggum] [--image-size 1000 1000]

Runs the full pilot code path on images generated in memory, with random weights, the real tensor
shapes (224 x 224 input, WRN50) and the real group sizes of each object taken from configs/datasets.toml.
It opens no VisA file, CSV or metadata (R2), and its scores are meaningless and discarded. It measures
the peak working set, the peak committed memory, the time per forward pass and the output sizes.
Image size (Stage 3 review, decision E): 1000 x 1000 is ONE STANDARDIZED SYNTHETIC WORKLOAD, recorded in
the output. It is not a maximum benchmark image size: real sizes are not read before Stage 6, where
step 6b records each object's actual dimensions and the 6d resource gate (resources.dimension_gate)
blocks an object whose largest image exceeds the measured workload. Outputs go under
outputs/milestone3/stage4/ (not Git).

Not run in Stage 3. Each object runs in its own process so that its peak is measured alone.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_OBJECTS = ("capsules", "chewinggum")      # largest candidate first (D12)
OUT = ROOT / "outputs" / "milestone3" / "stage4"


def object_spec(name: str, image_size, datasets_toml: Path = ROOT / "configs" / "datasets.toml") -> dict:
    """Synthetic spec with the counts recorded in the repository (no VisA file is opened)."""
    counts = tomllib.loads(datasets_toml.read_text(encoding="utf-8"))["visa"]["counts"][name]
    return {"train": counts[0], "test_normal": counts[1], "test_anomalous": counts[2],
            "size": tuple(image_size), "mask_encoding": "0/255", "greyscale": False}


# Stage 4's own precondition (plan §20, Stage 4 row; D12): enough commit available for the synthetic test
# itself, about 4.2 GB for a core-sized object and 5.3 GB for capsules (plan ESTIMATES, decimal GB).
# Otherwise the test is reported as BLOCKED - resource constraints and is not started.
STAGE4_NEED_BYTES = {"capsules": int(5.3e9)}
STAGE4_NEED_DEFAULT = int(4.2e9)
CORE_OBJECTS = ("cashew", "chewinggum", "fryum", "pipe_fryum")          # D1; capsules conditional
WRN50_CHANNELS = 512 + 1024 + 1024                                       # layer2, layer3, embedding


def expected_pool_union(n_train: int, pool: int = 80, seeds: int = 5) -> int:
    """Expected distinct images in the union of the target pools (plan §11): N (1 - (1 - 80/N)^5)."""
    return int(round(n_train * (1 - (1 - pool / n_train) ** seeds)))


def computed_output_bytes(name: str, seeds: int = 5, conditions: int = 22, regions_per_defect: int = 3,
                          datasets_toml: Path = ROOT / "configs" / "datasets.toml") -> dict:
    """Output bytes of one object COMPUTED from the array shapes the runner writes (not measured).

    Counts from datasets.toml; the pool union is its expectation; regions per defective image is an
    ASSUMPTION (masks are not read before Stage 6). Git tables are bounded generously.
    """
    from lightshift.pilot import au_pro as ap

    counts = tomllib.loads(datasets_toml.read_text(encoding="utf-8"))["visa"]["counts"][name]
    n_train, n_test = counts[0], counts[1] + counts[2]
    union, grid = expected_pool_union(n_train), int(round(ap.GRID_MAX_FPR / ap.GRID_STEP)) + 1
    regions = regions_per_defect * counts[2]
    external = {
        "pool_channel_sums": union * conditions * WRN50_CHANNELS * 8 * 2,
        "train_channel_sums": n_train * WRN50_CHANNELS * 8 * 2,
        "patch_grids": n_test * conditions * seeds * 28 * 28 * 4,
        "au_pro_counts": conditions * seeds * grid * (8 + 2 * (n_test + regions)),
    }
    git = {"drift_statistics": seeds * WRN50_CHANNELS * 8 * (2 + conditions),
           "scores_csv_bound": (n_test * conditions * seeds + 20 * seeds) * 160}
    return {"object": name, "pool_union_expected": union, "regions_assumed": regions,
            "external": external, "git": git, "total": sum(external.values()) + sum(git.values()),
            "nature": "computed from array shapes; not measured"}


def directory_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file()) if Path(path).exists() else 0


def run_one(name: str, image_size, seeds, out_dir: Path, backbone=None, spec=None, sizes=None,
            expected_raw_shapes="wrn50") -> dict:
    import torch

    from lightshift import patchcore as pc
    from lightshift.pilot import features, resources, runner

    spec = spec or object_spec(name, image_size)
    before = resources.commit_status()
    if backbone is None:
        torch.manual_seed(0)
        backbone = pc.load_backbone(pretrained=False)
    dataset = runner.SyntheticDataset({name: spec})
    summary = runner.run_object(dataset, name, seeds=seeds, backbone=backbone, git_dir=out_dir / "compact",
                                external_dir=out_dir / "bulky", sizes=sizes,
                                expected_raw_shapes=features.WRN50_RAW_SHAPES if expected_raw_shapes == "wrn50" else None)
    passes = summary["forward_passes"]
    total = summary["timings"]["total_s"]
    return {"object": name, "spec": {**spec, "size": list(spec["size"])},
            "image_size_is_an_assumption": True,
            "image_size_role": "one standardized synthetic workload; not a benchmark image-size maximum",
            "seeds": list(seeds),
            "process_peaks": summary["process_peaks"], "system_memory_before": before,
            "timings": summary["timings"], "forward_passes": passes, "pool_union_images": summary["pool_union_images"],
            "seconds_per_forward_pass_overall": total / passes if passes else None,
            "external_bytes": summary["external_bytes"],
            "note": "synthetic images and random weights: no outcome, scores discarded"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--objects", nargs="+", default=list(DEFAULT_OBJECTS))
    parser.add_argument("--image-size", nargs=2, type=int, default=[1000, 1000], metavar=("W", "H"),
                        help="size of the synthetic originals: one standardized workload, not a benchmark maximum")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, default=OUT, help="output folder (default outputs/milestone3/stage4)")
    args = parser.parse_args(argv)
    out_root = args.out
    if args.worker:
        result = run_one(args.worker, args.image_size, args.seeds, out_root / args.worker)
        print(json.dumps(result))
        return 0
    from lightshift.pilot import resources

    results = []
    for name in args.objects:
        need = STAGE4_NEED_BYTES.get(name, STAGE4_NEED_DEFAULT)
        before = resources.commit_status()
        entry = {"object": name, "precondition": {
            "rule": "commit available >= plan estimate for the synthetic test itself (plan §20, D12)",
            "needed_estimate": need, "commit_available": before and before["commit_available"],
            "physical_available": before and before["physical_available"]}}
        if before is None or before["commit_available"] < need:
            entry.update(status=resources.BLOCKED, reason="commit available below the Stage 4 estimate; not started")
            results.append(entry)
            continue
        entry["precondition"]["status"] = "PASS"
        free_before = resources.disk_free(out_root)
        proc = subprocess.run([sys.executable, __file__, "--worker", name, "--image-size", *map(str, args.image_size),
                               "--seeds", *map(str, args.seeds), "--out", str(out_root)], capture_output=True, text=True)
        if proc.returncode:
            entry.update(status="FAIL", stderr_tail=proc.stderr[-2000:])
        else:
            entry.update(json.loads(proc.stdout.strip().splitlines()[-1]))
            entry["status"] = "PASS"
            entry["disk"] = {"free_before": free_before, "free_after": resources.disk_free(out_root),
                             "output_dir_bytes": directory_bytes(out_root / name)}
            peak = entry["process_peaks"].get("peak_committed")
            if peak:
                entry["d12_memory_rule_now"] = resources.memory_gate(peak, before["commit_available"])
        results.append(entry)
    planned = list(CORE_OBJECTS) + ["capsules"]
    projections = [computed_output_bytes(o, len(args.seeds)) for o in planned]
    projected = {"core": sum(p["total"] for p in projections[:4]), "core_plus_capsules": sum(p["total"] for p in projections)}
    free = resources.disk_free(out_root)
    summary = {"objects": results, "image_size": list(args.image_size),
               "image_size_role": "one standardized synthetic workload; not a benchmark image-size maximum",
               "output_projection": {"per_object": projections, **projected},
               "r6_disk_rule_now": {k: resources.disk_gate(v, free) for k, v in projected.items()}}
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "stage4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
