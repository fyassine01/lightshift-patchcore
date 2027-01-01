"""Guards that keep the pilot on its approved data (docs/MILESTONE3_PILOT_PLAN.md D2, D16, D19, D21, R2).

* D2: the pilot never evaluates MVTec AD or M2AD. `require_pilot_dataset` refuses them; the
  frozen selection rules of `lightshift.config` are neither modified nor bypassed.
* D21, R2: any access to benchmark images, masks, split CSVs, file names, labels or annotation
  metadata is real-data work. It may happen only after the supervisor's written confirmation (D16)
  and the OSF registration (D19), and only for a step the user has authorized (Stage 6, steps 6a-6e).
  `require_real_data_access` checks a record of these facts before a real dataset is opened.

Authorization record (Stage 3 review, decision E; location: Stage 4 authorization, adjustment 2). One
strict JSON file per step, step_<step>.json, written by the user, never by this code, in the directory
named by the environment variable LIGHTSHIFT_M3_AUTH_DIR. That directory must be an explicitly
configured ABSOLUTE path OUTSIDE the repository: it is resolved (symlinks and junctions followed) and
refused if it, or the record file, resolves inside the repository. Fail closed: no variable, a relative
path, a missing directory or a missing / invalid record all refuse access. Exactly these keys:

    {"schema_version": 1,
     "dataset": "visa",
     "plan": {"revision": 7, "commit": "<40-hex commit of docs/MILESTONE3_PILOT_PLAN.md>"},
     "authorized_step": "6a",
     "supervisor_confirmation": {"reference": "<where the written confirmation is>",
                                 "sha256": "<64-hex SHA-256 of the confirmation document>"},
     "osf_registration": {"reference": "<OSF id or URL>", "version": "<registration version>",
                          "timestamp": "<ISO 8601 with time zone>"},
     "user_authorization": {"step": "6a", "statement": "<the user's explicit authorization>",
                            "date": "<YYYY-MM-DD>"}}

Unknown or missing keys, wrong types, malformed hashes or dates, duplicate keys, NaN, a step that is
not exactly the requested one, or a plan other than the approved revision: access is refused.
"""
from __future__ import annotations

import json
import os
import re
from datetime import date, datetime
from pathlib import Path

from lightshift.paths import ROOT_DIR

PILOT_DATASETS = ("visa",)          # D1, D2
SYNTHETIC = "synthetic"             # in-memory images, Stage 3 tests and Stage 4
REFUSED_DATASETS = ("mvtec_ad", "mvtec", "m2ad", "mvtec_ad_2")
STAGE6_STEPS = ("6a", "6b", "6c", "6d", "6e")
SCHEMA_VERSION = 1
PLAN_REVISION = 7
PLAN_COMMIT = "85a41e47fc2ae7316c38ef1523cc4dee07be62d0"     # "docs: finalize Milestone 3 pilot plan"
AUTH_DIR_ENV = "LIGHTSHIFT_M3_AUTH_DIR"
_HEX40, _HEX64 = re.compile(r"[0-9a-f]{40}"), re.compile(r"[0-9a-f]{64}")
_KEYS = {"schema_version", "dataset", "plan", "authorized_step", "supervisor_confirmation",
         "osf_registration", "user_authorization"}
_SUB_KEYS = {"plan": {"revision", "commit"}, "supervisor_confirmation": {"reference", "sha256"},
             "osf_registration": {"reference", "version", "timestamp"},
             "user_authorization": {"step", "statement", "date"}}


class RealDataAccessError(PermissionError):
    """Real benchmark data requested without valid confirmation, registration and step authorization."""


def require_pilot_dataset(name: str) -> str:
    """Return the dataset name if the pilot may use it; refuse MVTec AD, M2AD and anything unknown (D2)."""
    key = str(name).lower()
    if key in REFUSED_DATASETS:
        raise RealDataAccessError(f"{name!r} is not a Milestone 3 pilot dataset (D2: VisA only)")
    if key not in PILOT_DATASETS + (SYNTHETIC,):
        raise ValueError(f"unknown pilot dataset {name!r}")
    return key


def _refuse(message: str):
    raise RealDataAccessError(f"authorization record: {message}")


def _inside_repository(path: Path) -> bool:
    root = ROOT_DIR.resolve(strict=True)
    resolved = path.resolve(strict=False)                    # follows symlinks and junctions
    return resolved == root or root in resolved.parents


def authorization_dir() -> Path:
    """The configured authorization directory, checked; raises RealDataAccessError (fail closed)."""
    raw = os.environ.get(AUTH_DIR_ENV, "").strip()
    if not raw:
        _refuse(f"{AUTH_DIR_ENV} is not set: no real-data access")
    path = Path(raw)
    if not path.is_absolute():
        _refuse(f"{AUTH_DIR_ENV} must be an absolute path")
    if _inside_repository(path) or _inside_repository(Path(os.path.abspath(raw))):
        _refuse(f"{AUTH_DIR_ENV} resolves inside the repository; genuine records live outside it")
    if not path.is_dir():
        _refuse(f"{AUTH_DIR_ENV} does not name an existing directory")
    return path


def authorization_path(step: str) -> Path:
    if step not in STAGE6_STEPS:
        raise ValueError(f"unknown Stage 6 step {step!r}")
    return authorization_dir() / f"step_{step}.json"


def _strict_load(path: Path) -> dict:
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        _refuse("byte-order mark not allowed")

    def pairs(items):
        keys = [k for k, _ in items]
        if len(keys) != len(set(keys)):
            _refuse("duplicate keys")
        return dict(items)

    def constant(name):
        _refuse(f"non-JSON constant {name}")

    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_constant=constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        _refuse(f"not valid UTF-8 JSON ({error})")
    if not isinstance(data, dict):
        _refuse("top level must be an object")
    return data


def _text(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _refuse(f"{name} must be a non-empty string")
    return value


def validate_record(record: dict, step: str, dataset: str = "visa") -> dict:
    """Validate a parsed record for `step`; return it or raise RealDataAccessError."""
    if set(record) != _KEYS:
        _refuse(f"keys must be exactly {sorted(_KEYS)}")
    for key, sub in _SUB_KEYS.items():
        if not isinstance(record[key], dict) or set(record[key]) != sub:
            _refuse(f"{key} must be an object with exactly {sorted(sub)}")
    if type(record["schema_version"]) is not int or record["schema_version"] != SCHEMA_VERSION:
        _refuse(f"schema_version must be {SCHEMA_VERSION}")
    if record["dataset"] != dataset:
        _refuse(f"dataset must be {dataset!r}")
    plan = record["plan"]
    if type(plan["revision"]) is not int or plan["revision"] != PLAN_REVISION:
        _refuse(f"plan revision must be {PLAN_REVISION}")
    if not isinstance(plan["commit"], str) or not _HEX40.fullmatch(plan["commit"]) or plan["commit"] != PLAN_COMMIT:
        _refuse(f"plan commit must be {PLAN_COMMIT}")
    if record["authorized_step"] != step:
        _refuse(f"authorized_step must be exactly {step!r}")
    sup = record["supervisor_confirmation"]
    _text(sup["reference"], "supervisor_confirmation.reference")
    if not isinstance(sup["sha256"], str) or not _HEX64.fullmatch(sup["sha256"]):
        _refuse("supervisor_confirmation.sha256 must be 64 lower-case hex digits")
    osf = record["osf_registration"]
    _text(osf["reference"], "osf_registration.reference")
    _text(osf["version"], "osf_registration.version")
    try:
        stamp = datetime.fromisoformat(_text(osf["timestamp"], "osf_registration.timestamp"))
    except ValueError:
        _refuse("osf_registration.timestamp must be ISO 8601")
    if stamp.tzinfo is None:
        _refuse("osf_registration.timestamp needs a time zone")
    user = record["user_authorization"]
    if user["step"] != step:
        _refuse(f"user_authorization.step must be exactly {step!r}")
    _text(user["statement"], "user_authorization.statement")
    try:
        date.fromisoformat(_text(user["date"], "user_authorization.date"))
    except ValueError:
        _refuse("user_authorization.date must be YYYY-MM-DD")
    return record


def require_real_data_access(step: str, dataset: str = "visa") -> dict:
    """Check, before any benchmark file is opened, that step `step` is allowed (D16, D19, D21, R2).

    The record is always read from LIGHTSHIFT_M3_AUTH_DIR; there is no other location and no default.
    """
    if step not in STAGE6_STEPS:
        raise ValueError(f"unknown Stage 6 step {step!r}")
    require_pilot_dataset(dataset)
    path = authorization_path(step)
    if path.is_symlink() or _inside_repository(path):
        _refuse("the record file must be a regular file outside the repository (no symlink)")
    if not path.is_file():
        raise RealDataAccessError(
            f"no authorization record for step {step} ({path.name}): supervisor confirmation (D16), OSF "
            "registration (D19) and the user's step authorization must exist before any benchmark file is read")
    return validate_record(_strict_load(path), step, dataset)
