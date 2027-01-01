"""Storage rules of the pilot (docs/MILESTONE3_PILOT_PLAN.md D17, D22, R5, V2).

In Git, under results/milestone3/: manifests, run records, per-image scalar score tables, metric
tables, the drift sufficient statistics (V2) and a manifest of every file kept outside Git, with
its SHA-256, size and relative location (R5).
Outside Git, under outputs/milestone3/ (git-ignored): per-image channel sums, patch-score grids /
AU-PRO maps, feature banks and any bulky intermediate. No per-image feature vector, feature bank or
bulky tensor is written to the Git directory (size guard below).

Committed files contain no Windows user path: locations are relative to the repository, or start
with %USERPROFILE%.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

from lightshift.paths import OUTPUTS_DIR, RESULTS_DIR, ROOT_DIR

GIT_DIR = RESULTS_DIR / "milestone3"
EXTERNAL_DIR = OUTPUTS_DIR / "milestone3"
# Git artifact limit (Stage 3 review, decision E): 10 MiB per individual tracked artifact. An artifact
# that must go in Git but exceeds it STOPS the run for the reviewer's approval: it is never written to
# Git, and never silently reclassified as an outside-Git file.
GIT_FILE_LIMIT_BYTES = 10 * 1024 * 1024        # 10 MiB; the V2 table is ~2.5 MB per object
FROZEN_DIRS = ("results/reproduction", "results/diagnostics", "results/pilot", "results/multicategory",
               "results/stats", "results/grid_sensitivity", "configs")
SCORE_FIELDS = ("object", "seed", "group", "image_id", "label", "family", "level", "score")
_USER_PATH = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+(?!Public\b)[^\\/%\s\"']+", re.IGNORECASE)


class StorageRuleError(ValueError):
    """A write would break D17 / D22 / R5 / V2 or the no-user-path rule."""


class ReviewerApprovalRequired(StorageRuleError):
    """A required Git artifact exceeds GIT_FILE_LIMIT_BYTES: stop for the delegated reviewer's approval."""


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_no_user_path(text: str) -> None:
    """Refuse text that contains a Windows user directory or the current home directory."""
    home = str(Path.home())
    if _USER_PATH.search(text) or (home and len(home) > 3 and (home in text or home.replace("\\", "/") in text)):
        raise StorageRuleError("a Windows user path would be written to a committed file; use %USERPROFILE%")


def relative_location(path, root: Path = ROOT_DIR) -> str:
    """Location to record: relative to the repository, else %USERPROFILE%/..., else refused."""
    p = Path(path).resolve()
    for base, prefix in ((Path(root).resolve(), ""), (Path.home().resolve(), "%USERPROFILE%/")):
        try:
            return prefix + p.relative_to(base).as_posix()
        except ValueError:
            continue
    location = p.as_posix()
    check_no_user_path(location)
    return location


def check_git_target(path, git_dir: Path = GIT_DIR) -> Path:
    """A committed output must lie in the Milestone 3 Git directory, never in a frozen result folder."""
    p, base = Path(path).resolve(), Path(git_dir).resolve()
    try:
        p.relative_to(base)
    except ValueError as error:
        raise StorageRuleError(f"{p.name}: committed outputs go under {base.name}/") from error
    try:
        rel = p.relative_to(ROOT_DIR.resolve()).as_posix()
    except ValueError:
        rel = None
    if rel and any(rel == d or rel.startswith(d + "/") for d in FROZEN_DIRS):
        raise StorageRuleError(f"{rel} is a frozen or historical result location")
    return p


def check_git_size(path, limit: int = GIT_FILE_LIMIT_BYTES, name: str | None = None) -> int:
    size = Path(path).stat().st_size
    if size > limit:
        raise ReviewerApprovalRequired(
            f"{name or Path(path).name}: {size} bytes > {limit} (10 MiB limit per tracked artifact); "
            "STOP for the reviewer's approval; not written, not reclassified")
    return size


def _commit(tmp: Path, path: Path) -> Path:
    """Move a finished temporary file into place only if it respects the Git size limit."""
    try:
        check_git_size(tmp, name=path.name)
    except ReviewerApprovalRequired:
        tmp.unlink()
        raise
    os.replace(tmp, path)
    return path


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    return _commit(tmp, path)


def write_git_json(path, data, git_dir: Path = GIT_DIR) -> Path:
    path = check_git_target(path, git_dir)
    text = json.dumps(data, indent=2, ensure_ascii=False, sort_keys=False, default=_json_default)
    check_no_user_path(text)
    return _atomic_write_text(path, text + "\n")


def _json_default(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return x.as_posix()
    raise TypeError(f"not JSON serialisable: {type(x).__name__}")


def write_git_csv(path, rows, fields, git_dir: Path = GIT_DIR) -> Path:
    path = check_git_target(path, git_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: _cell(r.get(k)) for k in fields})
    try:
        check_no_user_path(tmp.read_text(encoding="utf-8"))
    except StorageRuleError:
        tmp.unlink()
        raise
    return _commit(tmp, path)


def _cell(v):
    if isinstance(v, (float, np.floating)):
        return repr(float(v))          # exact round trip of every score
    if isinstance(v, np.integer):
        return int(v)
    return v


def write_score_table(path, rows, git_dir: Path = GIT_DIR) -> Path:
    """Per-image scalar scores (R5, D22): enough to recompute every image-level metric from Git."""
    return write_git_csv(path, rows, SCORE_FIELDS, git_dir)


def read_score_table(path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        r["seed"], r["label"], r["level"], r["score"] = int(r["seed"]), int(r["label"]), int(r["level"]), float(r["score"])
    return rows


def write_drift_statistics(path, stats: dict, git_dir: Path = GIT_DIR) -> Path:
    """V2 sufficient statistics (features.drift_sufficient_statistics) as an uncompressed .npz in Git."""
    path = check_git_target(path, git_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    for key, value in stats.items():
        arr = np.asarray(value)
        if arr.dtype == object:
            raise StorageRuleError(f"{key}: object arrays are not allowed")
    tmp = path.with_name(path.name + ".part.npz")
    np.savez(tmp, **{k.replace("/", "__"): np.asarray(v) for k, v in stats.items()})
    return _commit(tmp, path)


def read_drift_statistics(path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {k.replace("__", "/"): data[k] for k in data.files}


def write_external_npz(path, external_dir: Path = EXTERNAL_DIR, **arrays) -> Path:
    """Bulky arrays outside Git (R5). The caller records the file in the external manifest."""
    path = Path(path).resolve()
    try:
        path.relative_to(Path(external_dir).resolve())
    except ValueError as error:
        raise StorageRuleError(f"{path.name}: bulky outputs go under the external directory") from error
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    return path


class ExternalManifest:
    """Manifest, kept in Git, of the files kept outside Git: location, SHA-256, bytes, role (R5)."""

    def __init__(self):
        self.entries = []

    def add(self, path, role: str, description: str = "") -> dict:
        path = Path(path)
        entry = {"location": relative_location(path), "sha256": sha256_file(path),
                 "bytes": path.stat().st_size, "role": role, "description": description}
        self.entries.append(entry)
        return entry

    def write(self, path, git_dir: Path = GIT_DIR) -> Path:
        return write_git_json(path, {"rule": "files kept outside Git (R5, D22); verify with SHA-256",
                                     "files": sorted(self.entries, key=lambda e: e["location"])}, git_dir)


def verify_external_manifest(path, root: Path = ROOT_DIR) -> list[dict]:
    """Re-hash every listed file; return the entries whose file is missing or differs."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = []
    for e in data["files"]:
        loc = e["location"]
        p = Path(loc.replace("%USERPROFILE%/", str(Path.home()) + "/")) if loc.startswith("%USERPROFILE%/") else (
            Path(loc) if Path(loc).is_absolute() else Path(root) / loc)
        if not p.exists():
            problems.append({**e, "problem": "missing"})
        elif sha256_file(p) != e["sha256"]:
            problems.append({**e, "problem": "sha256 differs"})
    return problems
