"""Load and check the frozen protocol (configs/protocol.toml)."""
from __future__ import annotations

import json
import tomllib
from pathlib import Path

from lightshift.conformal import min_calibration_size
from lightshift.paths import ROOT_DIR
from lightshift.runlog import config_hash
from lightshift.shifts import LIGHTING_FAMILIES, LEVELS
from lightshift.splits import allocations

PROTOCOL_TOML = ROOT_DIR / "configs" / "protocol.toml"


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


def allocation_grid(config: dict) -> dict:
    """{n_total: [(n_correction, n_calibration), ...]} from the protocol."""
    alpha = config["calibration"]["alpha"]
    budget = config["budget"]
    return {n: allocations(n, alpha, budget["n_calibration"][str(n)]) for n in budget["total_target_images"]}


class SelectionNotFrozenError(RuntimeError):
    """An evaluation was started before the VisA selection was frozen."""


PROTOCOL_LOCK = ROOT_DIR / "configs" / "protocol.lock.json"


def check_frozen(config: dict, lock_path: Path = PROTOCOL_LOCK) -> dict:
    """A frozen protocol must hash to the value recorded at the freeze (no silent edit)."""
    if config["status"] != "frozen":
        raise ValueError("protocol is not frozen")
    lock = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    if lock["version"] != config["version"] or lock["protocol_sha256"] != config_hash(config):
        raise ValueError("configs/protocol.toml differs from the frozen version recorded in protocol.lock.json")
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
