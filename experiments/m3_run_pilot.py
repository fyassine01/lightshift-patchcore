"""Stage 6 steps of the Milestone 3 pilot on VisA (docs/MILESTONE3_PILOT_PLAN.md §17).

    python experiments/m3_run_pilot.py masks  --objects cashew ...        # step 6a
    python experiments/m3_run_pilot.py checks --objects cashew ...        # step 6b (greyscale, manifests)
    python experiments/m3_run_pilot.py visual --objects cashew ...        # step 6c (evidence, then STOP)
    python experiments/m3_run_pilot.py run    --objects cashew --peak-committed BYTES --projected-bytes BYTES
                                                                           # steps 6d (gate) and 6e (pilot)

Every subcommand first checks the strict authorization record of its step, step_<step>.json in the
directory named by LIGHTSHIFT_M3_AUTH_DIR, an absolute path outside the repository (pilot.access:
supervisor confirmation, OSF registration, plan revision and commit, the user's step authorization:
D16, D19, D21, R2). `run` needs
the records of 6d and 6e. Without them nothing is opened. MVTec AD and M2AD are refused (D2). The dataset
file check of 6b is experiments/verify_datasets.py. NOT RUN in Stage 3.
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lightshift import patchcore as pc  # noqa: E402
from lightshift.pilot import access, artifacts, groups as pg, preflight, resources, runner  # noqa: E402

CORE_OBJECTS = ("cashew", "chewinggum", "fryum", "pipe_fryum")        # D1; capsules only after Stage 4
STEP = {"masks": "6a", "checks": "6b", "visual": "6c", "run": "6e"}


def protocol_seeds() -> list[int]:
    """Split and coreset seeds of the frozen protocol (P14, D14)."""
    config = tomllib.loads((ROOT / "configs" / "protocol_v2.2.toml").read_text(encoding="utf-8"))
    return [int(s) for s in config["splits"]["seeds"]]


def visa_root() -> Path:
    import os

    config = tomllib.loads((ROOT / "configs" / "datasets.toml").read_text(encoding="utf-8"))["visa"]
    return Path(os.environ.get(config["root_env"], config["default_root"]))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=sorted(STEP))
    parser.add_argument("--objects", nargs="+", default=list(CORE_OBJECTS))
    parser.add_argument("--peak-committed", type=int, help="peak committed bytes measured in Stage 4")
    parser.add_argument("--projected-bytes", type=int, help="projected output bytes from Stage 4")
    parser.add_argument("--greyscale-objects", nargs="*", default=[], help="objects found greyscale in step 6b")
    args = parser.parse_args(argv)

    if args.command == "run":
        access.require_real_data_access("6d")
    dataset = runner.VisADataset(visa_root(), STEP[args.command])
    git_dir = artifacts.GIT_DIR
    out, backbone, backbone_id = {}, None, None
    for obj in args.objects:
        if args.command == "masks":
            result = runner.mask_preflight(dataset, obj)
            artifacts.write_git_json(git_dir / obj / "step6a_masks.json", result)
            out[obj] = result["status"]
            if result["status"] != "PASS":
                print(json.dumps(out, indent=2))
                return 2                                                   # STOP (D20, R3)
        elif args.command == "checks":
            train = dataset.training_ids(obj)
            tests = dataset.test_records(obj)
            grey = runner.greyscale_check(dataset, obj, train + [i for i, _ in tests])
            rows = [r for s in protocol_seeds()
                    for r in pg.manifest_rows(obj, s, pg.build_groups(train, [i for i, _ in tests], s), dict(tests))]
            artifacts.write_git_csv(git_dir / obj / "manifest.csv", rows,
                                    ("object", "seed", "group", "image_id", "scene_id", "label"))
            dims = runner.dimension_summary(dataset, obj, train + [i for i, _ in tests])
            artifacts.write_git_json(git_dir / obj / "step6b_checks.json", {"greyscale": grey, "dimensions": dims})
            out[obj] = {"greyscale": grey, "dimensions": dims}
        elif args.command == "visual":
            defective = [i for i, label in dataset.test_records(obj) if label]
            sample = preflight.visual_sample(defective)
            rows = [(i, dataset.load_image(obj, i), runner.pm.evaluation_mask(dataset.load_mask(obj, i)))
                    for i in sample]
            evidence = artifacts.EXTERNAL_DIR / "step6c" / obj
            preflight.render_contact_sheet(rows, evidence / "contact_sheet.png")
            preflight.judgement_template(evidence / "judgement.csv", obj, sample)
            out[obj] = {"evidence": artifacts.relative_location(evidence), "status": "STOP: reviewer inspection (D11)"}
        else:
            if args.peak_committed is None or args.projected_bytes is None:
                parser.error("run needs --peak-committed and --projected-bytes from Stage 4")
            checks = json.loads((git_dir / obj / "step6b_checks.json").read_text(encoding="utf-8"))
            gate = resources.resource_gate(args.peak_committed, args.projected_bytes, artifacts.EXTERNAL_DIR,
                                           max_image_pixels=checks["dimensions"]["max_image_pixels"])
            artifacts.write_git_json(git_dir / obj / "step6d_resource_gate.json", gate)
            if gate["status"] != "PASS":
                out[obj] = gate["status"]
                print(json.dumps(out, indent=2))
                return 3                                                   # BLOCKED (D12, R6)
            if backbone is None:                      # one frozen checkpoint for every object and seed
                backbone = pc.load_backbone(pretrained=True)          # verify_weights checks the file SHA-256
                backbone_id = {"checkpoint_sha256": pc.WEIGHTS_SHA256, "state_sha256": runner.state_sha256(backbone)}
            out[obj] = runner.run_object(dataset, obj, seeds=protocol_seeds(), backbone=backbone, git_dir=git_dir,
                                         external_dir=artifacts.EXTERNAL_DIR, greyscale=obj in args.greyscale_objects,
                                         backbone_id=backbone_id)
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
