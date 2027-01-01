"""Experiment definitions for QR3-QR6 and ablations A1, A2, A4 (configs/study_next.toml, draft), with feasibility rules.

Nothing here runs an experiment. The definitions enumerate cells (method x condition x budget x seed);
each cell is either RUN-able or carries the reason why the frozen rules make it NOT RUN.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from lightshift import shifts
from lightshift.conformal import min_calibration_size, min_tolerance_size
from lightshift.config import PROTOCOL_TOML
from lightshift.methods.pipeline import BASELINES, EXPLORATORY, MethodSpec, ablation_grid
from lightshift.patchcore import PatchCoreConfig
from lightshift.paths import ROOT_DIR

STUDY_TOML = ROOT_DIR / "configs" / "study_next.toml"
ABLATION_QRS = ("a1-layers", "a2-coreset", "a4-b1-family")   # one factor at a time, no target images: one draw per seed
QRS = ("qr3", "qr4", "qr5", "qr6", "baselines", "p3", *ABLATION_QRS)
RUN, NOT_RUN = "RUN", "NOT RUN"
T4_MIN_CALIBRATION = 2
REFERENCE_LAYERS = PatchCoreConfig().layers      # reference configuration: layer2 + layer3


def load_study(path: Path = STUDY_TOML, protocol_path: Path = PROTOCOL_TOML) -> dict:
    with Path(path).open("rb") as f:
        study = tomllib.load(f)
    with Path(protocol_path).open("rb") as f:
        protocol = tomllib.load(f)
    study["resolved"] = {"alpha": protocol["calibration"]["alpha"], "seeds": list(protocol["splits"]["seeds"]),
                         "test_families": list(protocol["shifts"]["test_families"]),
                         "levels": list(protocol["shifts"]["levels"]),
                         "tolerance_delta": protocol["calibration"]["tolerance_delta"],
                         "calibration_draws": protocol["calibration"]["calibration_draws"],
                         "correction_draws_min": protocol["calibration"]["correction_draws_min"],
                         "budgets": list(protocol["budget"]["total_target_images"]),
                         "primary_budget": protocol["budget"]["primary_budget"],
                         "n_calibration_grid": {int(k): list(v) for k, v in protocol["budget"]["n_calibration"].items()},
                         "engineering_margin": protocol["acceptance"]["engineering_margin"],
                         "selection_record": protocol["selection"]["selection_record"]}
    check_study(study)
    return study


def check_study(study: dict) -> None:
    if study.get("status") == "frozen":
        raise ValueError("study_next.toml must not claim to be frozen before the delegated review")
    decisions = study.get("decisions", {})
    if decisions.get("status", "open") not in ("open", "preliminary"):
        raise ValueError("[decisions] must stay open or preliminary until the formal review freezes them")
    if decisions and abs(float(decisions.get("api_alpha", study["resolved"]["alpha"])) - study["resolved"]["alpha"]) > 1e-12:
        raise ValueError("[decisions].api_alpha differs from the protocol alpha")
    if tuple(study["resolved"]["test_families"]) != shifts.LIGHTING_FAMILIES:
        raise ValueError("test families differ from lightshift.shifts")
    if tuple(study["qr6"]["limit_families"]) != shifts.LIMIT_FAMILIES:
        raise ValueError("QR6 limit families differ from lightshift.shifts.LIMIT_FAMILIES")
    if set(study["qr6"]["pixel_metrics_not_run_for"]) != set(shifts.MOVES_PIXELS):
        raise ValueError("pixel metrics must be NOT RUN exactly for the families that move pixels")
    if study["qr4"]["draws_min"] < 20:
        raise ValueError("QR4 needs at least 20 draws per n (docs/chunk03.md)")
    if study["qr4"]["b3_fixed_calibration_for_b2_curve"] < min_calibration_size(study["resolved"]["alpha"]):
        raise ValueError("the fixed B3 calibration of the B2 curve is below the conformal minimum")
    b = study.get("baselines")
    if b is not None:
        if b["n_calibration"] < min_calibration_size(study["resolved"]["alpha"]):
            raise ValueError("[baselines] n_calibration is below the conformal minimum")
        if b.get("parameters_status") == "frozen":
            raise ValueError("[baselines] parameters must not claim to be frozen before the delegated review")
    for name, sizes in (("ablation_coreset", study.get("ablation_coreset", {}).get("percentages")),
                        ("ablation_b1_family", [study.get("ablation_b1_family", {}).get("coreset_percentage")]),
                        ("ablation_layers", [study.get("ablation_layers", {}).get("coreset_percentage")])):
        if name not in study:
            continue
        if not sizes or len(set(sizes)) != len(sizes) or not all(isinstance(p, float) and 0 < p < 1 for p in sizes):
            raise ValueError(f"[{name}] coreset sizes must be distinct fractions in (0, 1)")
        if study[name].get("parameters_status") == "frozen":
            raise ValueError(f"[{name}] parameters must not claim to be frozen before the delegated review")
    if "ablation_layers" in study:
        q = study["ablation_layers"]
        settings = [tuple(s) for s in q["settings"]]
        if sorted(settings) != sorted({("layer2",), ("layer3",), REFERENCE_LAYERS}):
            raise ValueError("[ablation_layers] settings must be layer2, layer3 and both, once each")
        if q["coreset_percentage"] >= 0.25:
            raise ValueError("[ablation_layers] layer3 alone has a quarter of the reference patches: the common "
                             "number of bank vectors must stay below it (coreset_percentage < 0.25)")


@dataclass(frozen=True)
class Cell:
    qr: str
    method: str
    family: str
    level: int
    n_correction: int
    n_calibration: int
    status: str = RUN
    reason: str = ""
    coreset_percentage: float | None = None        # None: the runner's percentage
    b1_families: tuple[str, ...] | None = None     # None: leave one family out (P13)
    layers: tuple[str, ...] | None = None          # None: the world's single-level toy backbone

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _conditions(study, include_reference=True):
    r = study["resolved"]
    return ([("reference", 0)] if include_reference else []) + [(f, lvl) for f in r["test_families"] for lvl in r["levels"]]


def allocation(spec: MethodSpec, n_correction: int, n_calibration: int) -> tuple[int, int]:
    """Per-method use of ONE total budget n = n_correction + n_calibration (frozen protocol P3, P4).

    Every method gets the same n target images (P3). A method with a correction group AND a target
    threshold uses the allocation (n_correction, n_calibration); a method with only a target threshold
    (B3 alone, B2b + B3, T3 + B3, T4) uses all n for calibration (P4: n_correction = 0 is "calibration
    only"); a method with only a correction group (B2a, B2c, T1, T2) uses all n for correction; vanilla,
    B1, B2b and T3 use none.
    """
    n = n_correction + n_calibration
    corr, thr = spec.needs_target_correction, spec.b3
    if corr and thr:
        return n_correction, n_calibration
    if corr:
        return n, 0
    if thr:
        return 0, n
    return 0, 0


def qr3_cells(study) -> list[Cell]:
    q = study["qr3"]
    out = []
    for spec in ablation_grid():
        n_corr, n_cal = allocation(spec, q["n_correction"], q["n_calibration"])
        for family, level in _conditions(study, q["include_reference_condition"]):
            out.append(Cell("qr3", spec.name, family, level, n_corr, n_cal))
    return out


def threshold_feasibility(spec: MethodSpec, n_cal: int, study) -> tuple[str, str]:
    """Minimum calibration size of each target threshold rule (P2, P19; T4 needs a standard deviation)."""
    if not spec.b3:
        return RUN, ""
    alpha = study["resolved"]["alpha"]
    if spec.threshold_rule == "tolerance":
        minimum = min_tolerance_size(alpha, study["resolved"]["tolerance_delta"])
        if n_cal < minimum:
            return NOT_RUN, (f"n_calibration = {n_cal} < {minimum}: no B3-tol tolerance limit at alpha = {alpha}, "
                             f"delta = {study['resolved']['tolerance_delta']} (protocol P19)")
        return RUN, ""
    if spec.threshold_rule == "mean3std":
        if n_cal < T4_MIN_CALIBRATION:
            return NOT_RUN, f"n_calibration = {n_cal} < {T4_MIN_CALIBRATION}: T4 needs a standard deviation"
        return RUN, ""
    return b3_feasibility(n_cal, alpha)


BASELINE_COMPARISON = (MethodSpec(), MethodSpec(b3=True), MethodSpec(b2="b2a", b3=True),
                       MethodSpec(b2="b2b", b3=True), MethodSpec(b2="b2c", b3=True), *BASELINES, *EXPLORATORY)


def baseline_cells(study) -> list[Cell]:
    """Vanilla, the P12 pair (B3 only vs B2 + B3), T1-T4, B3-tol and the exploratory B2m, at one budget."""
    q = study["baselines"]
    out = []
    for spec in BASELINE_COMPARISON:
        n_corr, n_cal = allocation(spec, q["n_correction"], q["n_calibration"])
        status, reason = threshold_feasibility(spec, n_cal, study)
        for family, level in _conditions(study, q["include_reference_condition"]):
            out.append(Cell("baselines", spec.name, family, level, n_corr, n_cal, status, reason))
    return out


def allocation_cells(study, conditions=None) -> list[Cell]:
    """The frozen allocation study (P3, P4, P12): every budget n and n_calibration of the protocol grid.

    Control "calibration only" = B3 with (0, n); B2b + B3 has no correction group, so (0, n) too;
    B2a + B3 and B2c + B3 use (n - n_calibration, n_calibration) for every grid value with
    n_correction > 0. All values come from the frozen protocol, none from study_next.toml.
    """
    r = study["resolved"]
    conds = conditions if conditions is not None else _conditions(study, include_reference=False)
    out = []
    for n in r["budgets"]:
        specs = [(MethodSpec(b3=True), 0, n), (MethodSpec(b2="b2b", b3=True), 0, n)]
        for n_cal in r["n_calibration_grid"][n]:
            if n - n_cal > 0:
                specs += [(MethodSpec(b2=v, b3=True), n - n_cal, n_cal) for v in ("b2a", "b2c")]
        for spec, n_corr, n_cal in specs:
            status, reason = b3_feasibility(n_cal, r["alpha"])
            for family, level in conds:
                out.append(Cell("p3", spec.name, family, level, n_corr, n_cal, status, reason))
    return out


def b1_family_feasibility(bank_families, family: str) -> tuple[str, str]:
    """P13: a B1 bank is never evaluated on a family it contains."""
    if family in bank_families:
        return NOT_RUN, (f"the B1 bank contains the tested family {family!r}: testing on it measures memory, "
                         "not robustness (protocol P13)")
    return RUN, ""


def layer_ablation_cells(study) -> list[Cell]:
    """A1: layer2, layer3 and both, vanilla PatchCore, one factor at a time.

    The three settings have the same NUMBER of bank vectors: int(patches of the reference setting x percentage).
    """
    q = study["ablation_layers"]
    return [Cell("a1-layers", MethodSpec().name, family, level, 0, 0, coreset_percentage=q["coreset_percentage"],
                 layers=tuple(setting))
            for setting in q["settings"] for family, level in _conditions(study, q["include_reference_condition"])]


def coreset_ablation_cells(study) -> list[Cell]:
    """A2: coreset size x {vanilla, B1 leave-one-family-out}. At each size both banks have the same budget."""
    q = study["ablation_coreset"]
    return [Cell("a2-coreset", spec.name, family, level, 0, 0, coreset_percentage=percentage)
            for percentage in q["percentages"] for spec in (MethodSpec(), MethodSpec(b1=True))
            for family, level in _conditions(study, q["include_reference_condition"])]


def b1_family_cells(study) -> list[Cell]:
    """A4: one bank per single augmentation family, tested on every other family (and the reference condition).

    Vanilla and leave-one-family-out B1 at the same coreset size are A2 cells; they are not repeated here.
    """
    q = study["ablation_b1_family"]
    out = []
    for bank_family in study["resolved"]["test_families"]:
        for family, level in _conditions(study, q["include_reference_condition"]):
            status, reason = b1_family_feasibility((bank_family,), family)
            out.append(Cell("a4-b1-family", MethodSpec(b1=True).name, family, level, 0, 0, status, reason,
                            q["coreset_percentage"], (bank_family,)))
    return out


def b3_feasibility(n: int, alpha: float) -> tuple[str, str]:
    minimum = min_calibration_size(alpha)
    if n < minimum:
        return NOT_RUN, f"n_calibration = {n} < {minimum}: no finite conformal threshold at alpha = {alpha} (protocol P2)"
    return RUN, ""


def b2_feasibility(n: int, variant: str) -> tuple[str, str]:
    if variant == "b2b":
        return NOT_RUN, "B2b uses no target images: a budget curve does not apply"
    if n == 0:
        return RUN, "n = 0: no target statistics; B2 is the identity (reported as the curve's origin)"
    return RUN, ""


def qr4_cells(study, family: str = "brightness", level: int = 2) -> list[Cell]:
    q, alpha = study["qr4"], study["resolved"]["alpha"]
    out = []
    b2_ns = sorted(set(q["b2_budgets_spec"]) | set(q["authorization_budgets"]))
    b3_ns = sorted(set(q["b3_budgets_spec"]) | set(q["authorization_budgets"]))
    fixed_cal = q["b3_fixed_calibration_for_b2_curve"]
    for variant in ("b2a", "b2c"):
        for n in b2_ns:
            status, reason = b2_feasibility(n, variant)
            out.append(Cell("qr4-b2", MethodSpec(b2=variant, b3=True).name, family, level, n, fixed_cal, status, reason))
    for n in b3_ns:
        status, reason = b3_feasibility(n, alpha)
        out.append(Cell("qr4-b3", MethodSpec(b3=True).name, family, level, 0, n, status, reason))
    return out


QR5_METHODS = (MethodSpec(), MethodSpec(b1=True), MethodSpec(b3=True), MethodSpec(b2="b2a", b3=True),
               MethodSpec(b2="b2b", b3=True), MethodSpec(b2="b2c", b3=True))
# Cost of the baselines (QR5): T1 and T2 change the bank size; T3 adds an image correction per image.
QR5_BASELINE_METHODS = (MethodSpec(correction="t1"), MethodSpec(correction="t2"), MethodSpec(correction="t3hm"))
QR6_METHODS = (MethodSpec(), MethodSpec(b3=True), MethodSpec(b2="b2a", b3=True), MethodSpec(b2="b2b", b3=True),
               MethodSpec(b2="b2c", b3=True))


def qr6_cells(study) -> list[Cell]:
    q = study["qr6"]
    out = []
    budget = study["qr3"]
    for spec in QR6_METHODS:
        n_corr, n_cal = allocation(spec, budget["n_correction"], budget["n_calibration"])
        for family in q["limit_families"]:
            for level in study["resolved"]["levels"]:
                out.append(Cell("qr6", spec.name, family, level, n_corr, n_cal))
        for family in q["proposed_extra_shifts"]:
            out.append(Cell("qr6", spec.name, family, 0, 0, 0, NOT_RUN, q["proposed_status"]))
    return out


def pixel_metrics_status(family: str) -> tuple[str, str]:
    if family in shifts.MOVES_PIXELS:
        return NOT_RUN, f"{family} moves pixels: defect masks are invalid (docs/PROTOCOL.md section 5)"
    return RUN, ""


def summary(study) -> dict:
    cells = {"qr3": qr3_cells(study), "qr4": qr4_cells(study), "qr6": qr6_cells(study)}
    if "baselines" in study:
        cells["baselines"] = baseline_cells(study)
    cells["p3"] = allocation_cells(study)
    if "ablation_layers" in study:
        cells["a1-layers"] = layer_ablation_cells(study)
    if "ablation_coreset" in study:
        cells["a2-coreset"] = coreset_ablation_cells(study)
    if "ablation_b1_family" in study:
        cells["a4-b1-family"] = b1_family_cells(study)
    return {qr: {"cells": len(c), "run": sum(x.status == RUN for x in c), "not_run": sum(x.status == NOT_RUN for x in c)}
            for qr, c in cells.items()} | {"qr5": {"methods": [m.name for m in QR5_METHODS + QR5_BASELINE_METHODS],
                                                   "measures": study["qr5"]["measures"]}}
