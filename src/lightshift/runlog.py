"""Run records: commit, config, seed, image IDs per group, versions, hardware (docs/chunk07.md).

One JSON file per run, written next to its raw scores. With the raw scores and this record,
every threshold can be recomputed without a GPU.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from lightshift.paths import ROOT_DIR

PACKAGES = ("numpy", "scipy", "scikit-learn", "torch", "torchvision", "pillow")


def git_state(root: Path = ROOT_DIR) -> dict:
    """Current commit and whether tracked files differ from it. 'unknown' outside a git checkout."""
    def run(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()

    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None}


def config_hash(config: dict) -> str:
    """SHA-256 of the canonical JSON form of the configuration."""
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def versions(packages=PACKAGES) -> dict:
    out = {"python": platform.python_version()}
    for name in packages:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def hardware() -> dict:
    info = {"platform": platform.platform(), "processor": platform.processor() or platform.machine()}
    try:
        import torch

        info["cuda"] = torch.cuda.is_available()
        info["device"] = torch.cuda.get_device_name(0) if info["cuda"] else "cpu"
        info["torch_threads"] = torch.get_num_threads()
    except ImportError:
        info["cuda"], info["device"] = None, "unknown"
    return info


def run_record(*, run_name: str, seed: int, config: dict, groups: dict, extra: dict | None = None) -> dict:
    """Build the record. `groups` maps a group name to the list of image IDs it used."""
    if not isinstance(seed, int):
        raise TypeError("seed must be an int")
    return dict(
        run_name=run_name,
        date_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        git=git_state(),
        seed=seed,
        config=config,
        config_sha256=config_hash(config),
        groups={g: sorted(map(str, ids)) for g, ids in groups.items()},
        group_sizes={g: len(ids) for g, ids in groups.items()},
        versions=versions(),
        hardware=hardware(),
        extra=extra or {},
    )


def write_run_record(path, **kwargs) -> dict:
    record = run_record(**kwargs)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return record
