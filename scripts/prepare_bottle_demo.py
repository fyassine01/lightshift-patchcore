"""Prepare the jury demonstration on real bottles (MVTec AD): API model and photos, both outside Git.

    python scripts/prepare_bottle_demo.py --photos D:/LightShift-demo/photos_react/bottle

* ``outputs/artifacts/bottle.npz``: bank artifact for the v2 API (LIGHTSHIFT_BANK_ARTIFACT), product ``mvtec-bottle``.
* ``<photos>/<lighting>/``: normal photos for the calibration, then normal and defective photos for the test, under the
  reference lighting and the 15 simulated ones. The draw is fixed by the seed, before any score is computed.

Status: demonstration, outside the frozen protocol. Bottle was chosen because it works well and was already used in v1:
its figures are not an estimate of the performance on other objects. MVTec AD is CC BY-NC-SA 4.0: keep the photos local.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from lightshift import patchcore as pc, shifts                                  # noqa: E402
from lightshift.methods import pipeline as pl, toy                              # noqa: E402
from lightshift.pilot import transforms as pt                                   # noqa: E402
from lightshift.service.models import write_artifact                            # noqa: E402

DATA = Path("C:/datasets/LightShift-PatchCore/MVTec-AD/bottle")
SIZES = {"bank": 150, "source_calibration": 20, "calibration_normales": 30}     # disjoint training normals
N_TEST = 10                                                                     # per class, from the official test set
STATUS = "demonstration on MVTec AD bottle, chosen because it works well, outside the frozen protocol"


def draw(data: Path = DATA, seed: int = 0) -> dict:
    """Disjoint groups of files. Test photos come from the official test set, never from the training set."""
    train = sorted((data / "train" / "good").glob("*.png"))
    if len(train) < sum(SIZES.values()):
        raise ValueError(f"{len(train)} training photos, {sum(SIZES.values())} needed")
    rng, groups, start = np.random.default_rng(seed), {}, 0
    order = rng.permutation(len(train))
    for name, n in SIZES.items():
        groups[name] = [train[i] for i in sorted(order[start:start + n])]
        start += n
    good = sorted((data / "test" / "good").glob("*.png"))
    bad = sorted(p for p in (data / "test").glob("*/*.png") if p.parent.name != "good")
    groups["test_normales"] = [good[i] for i in sorted(rng.permutation(len(good))[:N_TEST])]
    groups["test_defauts"] = [bad[i] for i in sorted(rng.permutation(len(bad))[:N_TEST])]
    return groups


def small(path: Path) -> Image.Image:
    """RGB, short side at 256 px: the first step of the model, so the API does not resize it again."""
    with Image.open(path) as opened:
        return T.Resize(pc.PatchCoreConfig().resize)(opened.convert("RGB"))


def lightings() -> list[tuple[str, str, int]]:
    return [("reference", "reference", 0)] + [(f"{f}-{n}", f, n) for f, n in shifts.conditions(include_reference=False)]


def write_photos(groups: dict, out: Path) -> int:
    count = 0
    prefix = {"calibration_normales": "calibration", "test_normales": "normale", "test_defauts": "defaut"}
    for label, family, level in lightings():
        for group, start in prefix.items():
            folder = out / label / group
            folder.mkdir(parents=True, exist_ok=True)
            for path in groups[group]:
                kind = f"{path.parent.name}_" if group == "test_defauts" else ""
                image = small(path)
                image = image if family == "reference" else shifts.apply_shift(image, family, level)
                image.save(folder / f"{start}_{kind}{path.stem}.png")
                count += 1
    (out / "LISEZMOI.txt").write_text(
        "Photos MVTec AD, categorie bottle, licence CC BY-NC-SA 4.0 : usage non commercial, a garder en local.\n"
        "Eclairages simules par ordinateur. Un dossier par eclairage :\n"
        "  calibration_normales : page Calibrer\n  test_normales, test_defauts : page Inspecter\n", encoding="utf-8")
    return count


def build(groups: dict, seed: int = 0) -> tuple[pl.Detector, list]:
    reserved, crops = [], {}
    for group in ("bank", "source_calibration"):
        crops[group] = []
        for path in groups[group]:
            with Image.open(path) as opened:
                reserved.append(toy.image_sha256(opened.convert("RGB")))         # the original file
            image = small(path)
            reserved.append(toy.image_sha256(image))                             # and its 256 px copy
            crops[group].append(pt.canonical_image(image))
    backbone = pl.PatchCoreBackbone(pc.PatchCore(pc.PatchCoreConfig()))
    backbone.transform = lambda image: pt._NORMALIZE(pt._TO_TENSOR(image))       # the crops are already resized
    detector = pl.Detector(backbone, pl.MethodSpec(), alpha=0.10, percentage=0.01, seed=seed)
    detector.fit_source(crops["bank"], [p.name for p in groups["bank"]], source_calibration=list(
        zip([p.name for p in groups["source_calibration"]], crops["source_calibration"])))
    return detector, reserved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--photos", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "artifacts" / "bottle.npz")
    args = parser.parse_args()
    if ROOT in args.photos.resolve().parents:
        raise SystemExit("keep the MVTec AD photos outside the repository")
    groups = draw()
    print(write_photos(groups, args.photos), "photos in", args.photos)
    detector, reserved = build(groups)
    path = write_artifact(args.output, product="mvtec-bottle", status=STATUS, detector=detector, reserved_sha256=reserved)
    print(f"{path}: {len(detector.bank)} vectors, source threshold {detector.source_threshold:.3f}")


if __name__ == "__main__":
    main()
