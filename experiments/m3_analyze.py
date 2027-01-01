"""QR1 / QR2 analysis of finished pilot objects (docs/MILESTONE3_PILOT_PLAN.md §3, §4, §10, §15).

    python experiments/m3_analyze.py --objects cashew chewinggum fryum pipe_fryum [--n-boot 10000]

Reads the compact tables in results/milestone3/<object>/ and the per-image channel sums listed in
their external manifests (checked by SHA-256 first), then writes results/milestone3/analysis.json.
NOT RUN in Stage 3.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lightshift.pilot import analysis, artifacts, runner  # noqa: E402


def analyze_objects(objects, git_dir=artifacts.GIT_DIR, external_dir=artifacts.EXTERNAL_DIR, n_boot=10_000,
                    seed=0, out_name="analysis.json") -> dict:
    for obj in objects:
        problems = artifacts.verify_external_manifest(Path(git_dir) / obj / "external_manifest.json")
        if problems:
            raise SystemExit(f"{obj}: external files do not match their manifest: {problems}")
    results = [runner.load_object_results(git_dir, external_dir, obj) for obj in objects]
    out = analysis.analyze(results, n_boot=n_boot, seed=seed)
    artifacts.write_git_json(Path(git_dir) / out_name, out, git_dir)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--objects", nargs="+", required=True)
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args(argv)
    out = analyze_objects(args.objects, n_boot=args.n_boot)
    print(json.dumps(out["overall"], indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
