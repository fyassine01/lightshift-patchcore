"""Load and check the frozen protocol.

Active protocol: v2.2 (configs/protocol_v2.2.toml, lock configs/protocol_v2.2.lock.json).
v2.1 stays unchanged in configs/protocol.toml (lock configs/protocol.lock.json, tag
protocol-v2.1-frozen); v2.2 must keep every v2.1 value (check_v21_preserved).
"""
from __future__ import annotations

import json
import tomllib
from pathlib import Path

from lightshift.conformal import min_calibration_size
from lightshift.paths import ROOT_DIR
from lightshift.runlog import config_hash
from lightshift.shifts import LIGHTING_FAMILIES, LEVELS
from lightshift.splits import allocations

PROTOCOL_V21_TOML = ROOT_DIR / "configs" / "protocol.toml"
PROTOCOL_V21_LOCK = ROOT_DIR / "configs" / "protocol.lock.json"
PROTOCOL_TOML = ROOT_DIR / "configs" / "protocol_v2.2.toml"   # active
PROTOCOL_LOCK = ROOT_DIR / "configs" / "protocol_v2.2.lock.json"
V22_ADDED = ("m2ad",)            # the only table v2.2 adds
REPRODUCTION_GATE = ROOT_DIR / "results" / "reproduction" / "gate.json"


def load_protocol(path: Path = PROTOCOL_TOML) -> dict:
    with Path(path).open("rb") as stream:
        config = tomllib.load(stream)
    check_protocol(config)
    return config


def check_protocol(config: dict) -> None:
    """Raise ValueError if the protocol breaks a rule of docs/chunk02-10."""
    cal, budget = config["calibration"], config["budget"]
    alpha = cal["alpha"]
    if cal["min_calibration_images"] != min_calibration_size(alpha):
        raise ValueError("min_calibration_images must equal ceil(1/alpha) - 1")
    if cal["calibration_draws"] < 200:
        raise ValueError("at least 200 calibration draws (docs/chunk05.md)")
    if len(config["splits"]["seeds"]) < 5:
        raise ValueError("at least 5 seeds (docs/chunk05.md)")
    for n in budget["total_target_images"]:
        grid = budget["n_calibration"][str(n)]
        pairs = allocations(n, alpha, grid)  # raises if a split has < 9 calibration images
        if (0, n) not in pairs:
            raise ValueError(f"budget {n}: the calibration-only control (0, {n}) is missing")
        if len(pairs) < 2:
            raise ValueError(f"budget {n}: at least two allocations are needed")
    if budget["primary_budget"] not in budget["total_target_images"]:
        raise ValueError("primary_budget must be one of total_target_images")
    if config["main_comparison"]["budget"] != budget["primary_budget"]:
        raise ValueError("the main comparison must use the primary budget")
    margin = config["acceptance"]["engineering_margin"]
    if not 0 <= margin < alpha:
        raise ValueError("engineering_margin must be in [0, alpha)")
    if config["datasets"]["m2ad"]["protocol"] != "custom single-view cross-illumination protocol":
        raise ValueError("the M2AD experiment is the custom single-view cross-illumination protocol")
    shifts = config["shifts"]
    if set(shifts["test_families"]) - set(LIGHTING_FAMILIES) or set(shifts["levels"]) - set(LEVELS):
        raise ValueError("unknown shift family or level")
    if "m2ad" in config:
        check_m2ad(config)


M2AD_VIEWS = tuple(f"{a:03d}" for a in range(0, 360, 30))
M2AD_ILLUMINATIONS = tuple(f"{i:02d}" for i in range(1, 11))
M2AD_METRICS = {"primary": "view_visible_defect_recall", "secondary": "release_detectable_flag",
                "diagnostic": "all_specimen_end_to_end_recall"}


def check_m2ad(config: dict) -> None:
    """Rules of the M2AD review (protocol v2.2, docs/PROTOCOL.md section 7)."""
    m = config["m2ad"]
    if m["protocol"] != config["datasets"]["m2ad"]["protocol"]:
        raise ValueError("[m2ad] and [datasets.m2ad] must name the same protocol")
    if m["view"] not in M2AD_VIEWS or m["reference_illumination"] not in M2AD_ILLUMINATIONS:
        raise ValueError("unknown M2AD view or illumination")
    targets = m["target_illuminations"]
    if m["reference_illumination"] in targets or sorted(targets + [m["reference_illumination"]]) != list(M2AD_ILLUMINATIONS):
        raise ValueError("target illuminations must be all illuminations except the reference")
    if {k: m["metrics"][k] for k in M2AD_METRICS} != M2AD_METRICS:
        raise ValueError(f"M2AD metric names must be {M2AD_METRICS}")
    g = m["groups"]
    if g["disjoint"] != ["bank", "source_calibration", "target_pool", "test_normals"] or g["unit"] != "specimen":
        raise ValueError("bank, source calibration, target pool and test normals are disjoint by specimen")
    if g["source_calibration_min"] != min_calibration_size(config["calibration"]["alpha"]):
        raise ValueError("source calibration minimum must be the conformal minimum")
    if g["target_pool_extra"] != config["splits"]["target_pool_min_extra"]:
        raise ValueError("M2AD target pool rule must be the v2.1 rule (n + 10)")
    if g["bank_min"] < 5 or g["test_normals_min"] < 5:
        raise ValueError("bank and independent test normals need at least 5 specimens each")
    if g["main_budget"] != config["budget"]["primary_budget"]:
        raise ValueError("the M2AD main budget is the primary budget")
    if set(g["exploratory_budgets"]) - set(config["budget"]["total_target_images"]):
        raise ValueError("exploratory budgets must be protocol budgets")


def _without(config: dict, keys) -> dict:
    return {k: v for k, v in config.items() if k not in keys}


def check_v21_preserved(config: dict, v21_path: Path = PROTOCOL_V21_TOML, v21_lock: Path = PROTOCOL_V21_LOCK) -> None:
    """v2.1 is unchanged on disk, and v2.2 keeps every v2.1 value (only [m2ad] is added)."""
    with Path(v21_path).open("rb") as stream:
        v21 = tomllib.load(stream)
    check_frozen(v21, v21_lock)
    if _without(config, ("version", "status") + V22_ADDED) != _without(v21, ("version", "status")):
        raise ValueError("protocol v2.2 changes a v2.1 value; only the [m2ad] table may be added")


def allocation_grid(config: dict) -> dict:
    """{n_total: [(n_correction, n_calibration), ...]} from the protocol."""
    alpha = config["calibration"]["alpha"]
    budget = config["budget"]
    return {n: allocations(n, alpha, budget["n_calibration"][str(n)]) for n in budget["total_target_images"]}


class SelectionNotFrozenError(RuntimeError):
    """An evaluation was started before the VisA selection was frozen."""


def check_frozen(config: dict, lock_path: Path = PROTOCOL_LOCK) -> dict:
    """A frozen protocol must hash to the value recorded at the freeze (no silent edit)."""
    if config["status"] != "frozen":
        raise ValueError("protocol is not frozen")
    lock = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    if lock["version"] != config["version"] or lock["protocol_sha256"] != config_hash(config):
        raise ValueError(f"protocol {config['version']} differs from the frozen version recorded in {Path(lock_path).name}")
    return lock


def require_frozen_selection(config: dict, record_path: Path | None = None) -> dict:
    """Call at the start of every M2AD or MVTec AD evaluation script (docs/PROTOCOL.md, P21)."""
    sel = config["selection"]
    path = Path(record_path) if record_path else ROOT_DIR / sel["selection_record"]
    if not path.exists():
        raise SelectionNotFrozenError(f"select and freeze on VisA first: {path.name} does not exist")
    record = json.loads(path.read_text(encoding="utf-8"))
    missing = [k for k in sel["selection_fields"] if not str(record.get(k, "")).strip()]
    if missing:
        raise SelectionNotFrozenError(f"incomplete selection record; empty fields: {missing}")
    if record["protocol_sha256"] != config_hash(config):
        raise ValueError("the selection was made under another protocol version")
    n_corr, n_cal = (int(x) for x in record["frozen_allocation"].split("+"))
    pairs = allocation_grid(config)[config["budget"]["primary_budget"]]
    if (n_corr, n_cal) not in pairs:
        raise ValueError(f"frozen allocation {n_corr}+{n_cal} is not in the primary-budget grid {pairs}")
    return {k: record[k] for k in sel["selection_fields"]}


class M2ADBlockedError(RuntimeError):
    """An M2AD image experiment was started before its preconditions (protocol v2.2)."""


def require_m2ad_unblocked(config: dict, gate_path: Path = REPRODUCTION_GATE, selection_path: Path | None = None) -> dict:
    """Call at the start of every M2AD image experiment.

    Needs (1) the PatchCore reproduction gate PASS with pretrained weights and
    (2) the frozen VisA selection (require_frozen_selection).
    """
    path = Path(gate_path)
    if not path.exists():
        raise M2ADBlockedError(f"PatchCore reproduction gate not run: {path.name} missing")
    gate = json.loads(path.read_text(encoding="utf-8"))
    if gate.get("verdict", {}).get("status") != "PASS" or not gate.get("pretrained_weights"):
        raise M2ADBlockedError(f"PatchCore reproduction gate is {gate.get('verdict', {}).get('status')}, not PASS")
    try:
        selection = require_frozen_selection(config, selection_path)
    except SelectionNotFrozenError as error:
        raise M2ADBlockedError(f"VisA selection not frozen: {error}") from error
    return {"gate": gate["verdict"], "selection": selection}
