"""Measure the bottle demonstration model on the whole official test set (20 normal, 63 defective photos).

    python experiments/bottle_demo_measure.py --lighting brightness-3        # one lighting, about 1 to 2 minutes

Needs outputs/artifacts/bottle.npz (scripts/prepare_bottle_demo.py). Prints the rows of
results/demo_bouteille/eclairages.csv, plus the threshold. One seed, one calibration draw, simulated lighting: a demonstration, not a result of
the frozen protocol. Bottle was chosen because it works well.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import prepare_bottle_demo as demo                                              # noqa: E402

from lightshift import conformal, shifts                                        # noqa: E402
from lightshift.methods import alignment as b2                                  # noqa: E402
from lightshift.service.models import PatchCoreInspectionModel                  # noqa: E402

FIELDS = ("eclairage", "methode", "seuil", "fausses_alarmes", "normales", "defauts_trouves", "defauts")
ALPHA, N_CORRECTION = 0.10, 10


def measure(model, label: str, family: str, level: int) -> list[dict]:
    groups = demo.draw()
    good = sorted((demo.DATA / "test" / "good").glob("*.png"))
    bad = sorted(p for p in (demo.DATA / "test").glob("*/*.png") if p.parent.name != "good")

    def features(path):
        image = demo.small(path)
        return model.features(image if family == "reference" else shifts.apply_shift(image, family, level))

    normal, test = [features(p) for p in groups["calibration_normales"]], [features(p) for p in good + bad]
    defect = np.array([False] * len(good) + [True] * len(bad))
    order = np.random.default_rng(0).permutation(len(normal))
    correction, calibration = order[:N_CORRECTION], [normal[i] for i in order[N_CORRECTION:]]
    b2a = b2.make_alignment("b2a", None).fit(model.source_stats, [normal[i][0] for i in correction], list(map(str, correction)))
    b2b, raw = b2.make_alignment("b2b").fit(model.source_stats), b2.NoAlignment()

    def scores(items, alignment):
        return np.array([model.score(f, grid, alignment)[0] for f, grid in items])

    limits = {"PatchCore": (raw, model.source_threshold),
              "B3": (raw, conformal.conformal_threshold(scores(normal, raw), ALPHA)),
              "B2b+B3": (b2b, conformal.conformal_threshold(scores(normal, b2b), ALPHA)),
              "B2a+B3": (b2a, conformal.conformal_threshold(scores(calibration, b2a), ALPHA))}
    rows = []
    for method, (alignment, limit) in limits.items():
        alarm = scores(test, alignment) > limit
        rows.append(dict(zip(FIELDS, (label, method, round(float(limit), 4), int(alarm[~defect].sum()), len(good),
                                      int(alarm[defect].sum()), len(bad)))))
    return rows


def main() -> None:
    choices = {label: (label, family, level) for label, family, level in demo.lightings()}
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lighting", required=True, choices=choices)
    args = parser.parse_args()
    writer = csv.DictWriter(sys.stdout, FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(measure(PatchCoreInspectionModel(ROOT / "outputs" / "artifacts" / "bottle.npz"), *choices[args.lighting]))


if __name__ == "__main__":
    main()
