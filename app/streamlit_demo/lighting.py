"""Step 5 of the Streamlit demo: PatchCore against LightShift (B2 + B3) under a lighting change.

No Streamlit import. Every building block is project code:
    lightshift.pilot.transforms     lighting shift on the 224 x 224 model input (order of the pilot plan)
    lightshift.methods.alignment    B2a, channel statistics mapped target -> source (embedding space)
    lightshift.methods.threshold    B3 threshold, and the drift alarm that asks for a human check
    lightshift.metrics              channel_drift, the QR1 drift index

Three methods, same target budget n for the two that use target images (protocol, [main_comparison]):
    PatchCore    threshold of step 3 (reference lighting), no target image
    B3 seul      same scores, threshold on all n target normals
    LightShift   k target normals fit B2a, the n - k others set the B3 threshold
B2a can amplify an almost constant channel without limit (docs/STREAMLIT_DEMO.md, "Correctif"). `bounded`
caps its rescaling factor; it is a demonstration fix, outside the frozen protocol.
No label is used and no scientific metric is computed.
"""
from __future__ import annotations

import csv
import io
import json
import time
from dataclasses import dataclass, field

import numpy as np

from app.streamlit_demo import core
from lightshift import conformal, shifts
from lightshift import patchcore as pc
from lightshift.methods import alignment as b2
from lightshift.methods import threshold as b3
from lightshift.metrics import channel_drift
from lightshift.pilot.transforms import pilot_tensor, shifted_canonical

VANILLA, B3_ONLY, LIGHTSHIFT = "PatchCore", "B3 seul", "LightShift (B2+B3)"
METHODS = (VANILLA, B3_ONLY, LIGHTSHIFT)
FAMILIES = {"brightness": "Luminosité", "contrast": "Contraste", "gamma": "Gamma",
            "temperature": "Température de couleur", "shade": "Ombrage directionnel"}
LEVELS = (0, *shifts.LEVELS)
SPLIT_SEED = 0
MAX_RESCALE = 2.0                    # bound of the fix, chosen on synthetic images only
HIGH_THRESHOLD = 1.5                 # display rule: threshold / median of the B3 scores above this -> warning
ADVISED_CORRECTION = 5               # fewer B2 images: unstable statistics (QR4 of the subject expects about 5 to 20)
ROBUST_CALIBRATION = 20              # from 30 target images on, B3 keeps 20: k < n, one outlier cannot set the threshold
SETTINGS_NOTE = ("Réglages de démonstration : la variante de B2 et la répartition B2/B3 ne sont pas encore figées "
                 "par la sélection sur VisA.")


class BoundedAlignment(b2.ChannelAlignment):
    """B2a with sigma_s / sigma_t <= max_rescale. The mean correction is unchanged."""

    def __init__(self, max_rescale: float = MAX_RESCALE):
        super().__init__()
        self.variant, self.params = "b2a_bornee", {"max_rescale": float(max_rescale)}

    def _prepare(self):
        super()._prepare()
        self._scale = np.minimum(self._scale, self.params["max_rescale"])


@dataclass
class TestScore:
    item: core.Item = field(repr=False)
    scores: dict                     # method -> image score
    decisions: dict                  # method -> NORMAL / ANOMALIE
    seconds: dict                    # method -> inference time
    maps: dict = field(repr=False)   # method -> 224 x 224 map


@dataclass
class Level:
    family: str
    level: int
    thresholds: dict                 # method -> threshold
    normal_scores: np.ndarray        # PatchCore scores of the n target normals (held out from step 3)
    drift_before: float              # channel drift of the B3 group, which B2 never saw
    drift_after: float
    alarm: dict
    tests: list
    b3: object = field(repr=False)   # ConformalCalibration of LightShift
    factor_max: float                # largest sigma_s / sigma_t, before the bound
    channels_above: int              # channels whose factor exceeds MAX_RESCALE


@dataclass
class Comparison:
    family: str
    alpha: float
    n_target: int
    n_correction: int
    correction_ids: tuple
    calibration_ids: tuple
    source_scores: tuple
    source_threshold: float
    test_ids: tuple
    levels: dict                     # level -> Level
    seconds: float
    bounded: bool
    names: dict                      # image id -> file name of the target normals


def default_correction(n: int, alpha: float) -> int:
    """Half of the images for B2, as long as B3 keeps its minimum, and 20 from 30 images on (demonstration setting)."""
    return n - max(conformal.min_calibration_size(alpha), n - n // 2, ROBUST_CALIBRATION if n >= 30 else 0)


def split(items, n_correction: int):
    """(B2 group, B3 group): disjoint, drawn with a fixed seed, whatever the upload order."""
    ordered = sorted(items, key=lambda i: i.image_id)
    order = np.random.default_rng(SPLIT_SEED).permutation(len(ordered))
    chosen = [ordered[i] for i in order]
    return chosen[:n_correction], chosen[n_correction:]


def check(bank, calibration, target, tests, n_correction: int, alpha: float, family: str) -> None:
    """Refuse shared images, too few images, and colour shifts on greyscale photos."""
    if family not in FAMILIES:
        raise ValueError(f"famille d'éclairage inconnue : {family!r}")
    if core.unique(target)[1] or core.unique(tests)[1]:
        raise core.SeparationError("images en double")
    used = set(bank.image_ids) | set(calibration.image_ids)
    for group, label in ((target, "normales cibles"), (tests, "à tester")):
        if core.shared(group, used):
            raise core.SeparationError(f"images {label} déjà utilisées dans la mémoire ou la calibration")
    if core.shared(target, [i.image_id for i in tests]):
        raise core.SeparationError("la même image est à la fois normale cible et image à tester")
    if n_correction < 1:
        raise ValueError("B2 a besoin d'au moins une image")
    minimum = conformal.min_calibration_size(alpha)
    if len(target) - n_correction < minimum:
        raise conformal.InsufficientCalibrationError(len(target) - n_correction, alpha, minimum)
    if family in shifts.COLOUR_ONLY:
        grey = [i.name for i in (*target, *tests) if shifts.is_greyscale(i.image())]
        if grey:
            raise ValueError("la température de couleur n'a pas de sens sur des images en niveaux de gris : "
                             + ", ".join(grey))


def score_features(model, features, grid):
    """The steps of PatchCore.predict after the embedding: (score, 224 x 224 map). Tested equal to predict()."""
    distances, _ = pc.squared_l2_nearest(features, model.bank, model.config.num_nn)
    patch = distances.mean(axis=-1).reshape(1, *grid)
    return float(patch.max()), pc.segmentation_maps(patch, model.config.imagesize, model.config.smoothing_sigma)[0]


def _embed(model, item, family, level):
    return model.embed(pilot_tensor(item.image(), family, level, model.config).unsqueeze(0))


def run_level(bank, calibration, target, tests, n_correction, alpha, family, level, tick=lambda: None, *,
              bounded=True) -> Level:
    model, source = bank.model, bank.source_stats
    correction, threshold_group = split(target, n_correction)
    features, vanilla = {}, {}
    for item in target:
        f, grid = _embed(model, item, family, level)
        features[item.image_id] = f.numpy()
        vanilla[item.image_id] = score_features(model, f, grid)[0]
        tick()

    b2_ids = [i.image_id for i in correction]
    b3_ids = [i.image_id for i in threshold_group]
    align = (BoundedAlignment() if bounded else b2.make_alignment("b2a")).fit(
        source, [features[i] for i in b2_ids], b2_ids)
    factors = b2._scale(source.std, align.target.std, align.eps)
    aligned = {i: align.transform(features[i]) for i in b3_ids}
    reserved = {"bank_ids": bank.image_ids, "source_calibration_ids": calibration.image_ids}
    shifted = b3.calibrate([score_features(model, aligned[i], grid)[0] for i in b3_ids], b3_ids, alpha,
                           correction_ids=b2_ids, **reserved)
    all_ids = [i.image_id for i in target]
    only = b3.calibrate([vanilla[i] for i in all_ids], all_ids, alpha, **reserved)
    thresholds = {VANILLA: calibration.threshold, B3_ONLY: only.threshold, LIGHTSHIFT: shifted.threshold}

    def drift(blocks):
        return channel_drift(b2.estimate_statistics(blocks).mean, source.mean, source.std)

    scored = []
    for item in tests:
        t0 = time.perf_counter()
        f, grid = _embed(model, item, family, level)
        t1 = time.perf_counter()
        score_v, map_v = score_features(model, f, grid)
        t2 = time.perf_counter()
        score_l, map_l = score_features(model, align.transform(f.numpy()), grid)
        t3 = time.perf_counter()
        scores = {VANILLA: score_v, B3_ONLY: score_v, LIGHTSHIFT: score_l}
        scored.append(TestScore(
            item, scores,
            {m: core.ANOMALY if bool(conformal.is_defect(scores[m], thresholds[m])) else core.NORMAL for m in METHODS},
            {VANILLA: t2 - t0, B3_ONLY: t2 - t0, LIGHTSHIFT: (t1 - t0) + (t3 - t2)},
            {VANILLA: map_v, LIGHTSHIFT: map_l}))
        tick()
    normal_scores = np.array([vanilla[i] for i in all_ids])
    return Level(family, level, thresholds, normal_scores, drift([features[i] for i in b3_ids]),
                 drift(aligned.values()), b3.drift_alarm(calibration.scores, normal_scores), scored,
                 shifted, float(factors.max()), int((factors > MAX_RESCALE).sum()))


def compare(bank, calibration, target, tests, *, family: str, n_correction: int, alpha: float,
            progress=None, bounded: bool = True) -> Comparison:
    """Reference (level 0) and the three severities of one family."""
    target, tests = list(target), list(tests)
    check(bank, calibration, target, tests, n_correction, alpha, family)
    total, done = len(LEVELS) * (len(target) + len(tests)), 0

    def tick():
        nonlocal done
        done += 1
        if progress:
            progress(done, total)

    t0 = time.perf_counter()
    with core.LOCK:
        levels = {lvl: run_level(bank, calibration, target, tests, n_correction, alpha, family, lvl, tick,
                                 bounded=bounded)
                  for lvl in LEVELS}
    correction, threshold_group = split(target, n_correction)
    return Comparison(family, alpha, len(target), n_correction, tuple(i.image_id for i in correction),
                      tuple(i.image_id for i in threshold_group), tuple(calibration.scores), calibration.threshold,
                      tuple(i.image_id for i in tests), levels, time.perf_counter() - t0, bounded,
                      {i.image_id: i.name for i in target})


# ---------------------------------------------------------------- display and export
def view(item, family, level, config):
    """The shifted pixels the model receives."""
    return shifted_canonical(item.image(), family, level, config)


def threshold_facts(comparison, level) -> dict:
    """Which B3 image sets the LightShift threshold, and whether that threshold is far above the usual scores."""
    c = comparison.levels[level].b3
    median = float(np.median(c.scores))
    return {"image": comparison.names[c.image_ids[c.k - 1]], "rang": c.k, "images": c.n, "seuil": c.threshold,
            "score_median": median, "seuil_est_le_maximum": c.k == c.n,
            "seuil_anormalement_haut": c.threshold > HIGH_THRESHOLD * median}


def normal_rows(comparison) -> list[dict]:
    """PatchCore scores of images known to be normal: step 3, then the target normals at each level."""
    rows = [{"condition": "Calibration", "score": s} for s in comparison.source_scores]
    return rows + [{"condition": f"Niveau {lvl}", "score": float(s)}
                   for lvl, r in comparison.levels.items() for s in r.normal_scores]


def drift_rows(comparison) -> list[dict]:
    """One row per level. The count is descriptive: these images are all normal."""
    out = []
    for lvl, r in comparison.levels.items():
        out.append({"niveau": lvl, "derive_avant_b2": r.drift_before, "derive_apres_b2": r.drift_after,
                    "score_median_normales": float(np.median(r.normal_scores)),
                    "normales_au_dessus_du_seuil_source": int(conformal.is_defect(
                        r.normal_scores, comparison.source_threshold).sum()),
                    "normales": len(r.normal_scores), "alerte": r.alarm["status"], "p_value": r.alarm.get("p_value"),
                    "facteur_b2_max": r.factor_max, "canaux_au_dessus_de_la_borne": r.channels_above})
    return out


def rows(comparison, level=None) -> list[dict]:
    return [{"famille": r.family, "niveau": lvl, "image": t.item.name, "methode": m, "score": t.scores[m],
             "seuil": r.thresholds[m], "prediction": t.decisions[m], "temps_s": round(t.seconds[m], 4)}
            for lvl, r in comparison.levels.items() if level in (None, lvl) for t in r.tests for m in METHODS]


def to_csv(comparison) -> bytes:
    out = io.StringIO()
    writer = csv.DictWriter(out, ["famille", "niveau", "image", "methode", "score", "seuil", "prediction", "temps_s",
                                  "avertissement"])
    writer.writeheader()
    for row in rows(comparison):
        writer.writerow({**row, "image": core.spreadsheet_text(row["image"]), "avertissement": core.NOTICE})
    return out.getvalue().encode("utf-8-sig")


def to_json(comparison, bank) -> bytes:
    c = comparison
    data = {"avertissement": core.NOTICE, "reglages": SETTINGS_NOTE, "protocole": core.protocol_version(),
            "modele": bank.model.config.to_dict(), "alpha": c.alpha, "famille": c.family,
            "parametres": {lvl: shifts.describe(c.family, lvl) for lvl in LEVELS},
            "b2": {"variante": "b2a_bornee" if c.bounded else "b2a", "facteur_maximal": MAX_RESCALE if c.bounded else None,
                   "espace": "embedding PatchCore 1024-d", "images": c.n_correction,
                   "image_sha256": list(c.correction_ids)},
            "b3": {"images": len(c.calibration_ids), "image_sha256": list(c.calibration_ids),
                   "seuils": {lvl: threshold_facts(c, lvl) for lvl in LEVELS}},
            "b3_seul": {"images": c.n_target}, "seuil_source": c.source_threshold,
            "derive": drift_rows(c), "resultats": rows(c)}
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
