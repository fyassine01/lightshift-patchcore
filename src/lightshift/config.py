"""Load and check the frozen protocol (configs/protocol.toml)."""
from __future__ import annotations

import tomllib
from pathlib import Path

from lightshift.conformal import min_calibration_size
from lightshift.paths import ROOT_DIR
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
    shifts = config["shifts"]
    if set(shifts["test_families"]) - set(LIGHTING_FAMILIES) or set(shifts["levels"]) - set(LEVELS):
        raise ValueError("unknown shift family or level")


def allocation_grid(config: dict) -> dict:
    """{n_total: [(n_correction, n_calibration), ...]} from the protocol."""
    alpha = config["calibration"]["alpha"]
    budget = config["budget"]
    return {n: allocations(n, alpha, budget["n_calibration"][str(n)]) for n in budget["total_target_images"]}
