"""Write the bank artifact of the real WRN50 model served by the v2 API.

    python scripts/export_bank_artifact.py --object pcb1 --output outputs/artifacts/pcb1.npz
    LIGHTSHIFT_MODEL=patchcore LIGHTSHIFT_BANK_ARTIFACT=outputs/artifacts/pcb1.npz uvicorn app.api_v2:app

Same groups as experiments/visa_exploratory.py (VisA, CC BY 4.0). Status: exploratory, not a validated model.
The idea of serving exported artifacts comes from https://github.com/zakaria179/lightshift-patchcore; own code.
"""
import argparse
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]

import visa_exploratory as ve                                                   # noqa: E402

from lightshift import patchcore as pc                                          # noqa: E402
from lightshift.methods import pipeline as pl, toy                              # noqa: E402
from lightshift.pilot import transforms as pt                                   # noqa: E402
from lightshift.service.models import write_artifact                            # noqa: E402

STATUS = "exploratory (VisA, before the supervisor's written confirmation and the OSF registration)"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--object", required=True, choices=ve.OBJECTS)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    groups, _ = ve.groups_of(args.object, args.seed)
    images, reserved = {"bank": [], "source_calibration": []}, []
    for group, crops in images.items():
        for name in groups[group]:
            with Image.open(ve.DATA / name) as opened:
                full = opened.convert("RGB")
            reserved.append(toy.image_sha256(full))             # the API hashes the full image it receives
            crops.append(pt.canonical_image(full))              # only the 224 x 224 crop stays in memory
    backbone = pl.PatchCoreBackbone(pc.PatchCore(pc.PatchCoreConfig()))
    # The crops are already resized: only ToTensor and Normalize remain (bit-identical, see pilot/transforms.py).
    backbone.transform = lambda image: pt._NORMALIZE(pt._TO_TENSOR(image))
    detector = pl.Detector(backbone, pl.MethodSpec(), alpha=ve.ALPHA, percentage=ve.PERCENTAGE, seed=args.seed)
    detector.fit_source(images["bank"], groups["bank"],
                        source_calibration=list(zip(groups["source_calibration"], images["source_calibration"])))
    path = write_artifact(args.output, product=f"visa-{args.object}", status=STATUS, detector=detector,
                          reserved_sha256=reserved)
    print(f"{path}: {len(detector.bank)} vectors, source threshold {detector.source_threshold:.3f}")


if __name__ == "__main__":
    main()
