"""Persistent calibration store shared by every API worker (docs/chunk07.md, rules for /calibrate).

* Every calibration is a new immutable record ``calibrations/<id>.json`` (+ ``<id>.npz`` with the B2
  target statistics). Files are created with exclusive mode: nothing is ever overwritten.
* Activation is a separate step: ``active/<product>__<lighting>.json`` is replaced atomically and every
  activation is appended to ``events.jsonl``, so any earlier calibration can be re-activated.
* State lives on disk and is re-read on each request, so several workers see the same active calibration.
* Predictions are appended to ``predictions.jsonl`` (scores and image hash only, never the image).
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_append_lock = threading.Lock()
# Windows refuses to replace (or briefly to open) a file that another thread or worker holds open:
# os.replace raises PermissionError [WinError 5]. Retry for a bounded time, then let the error surface.
RETRY_ATTEMPTS = 100
RETRY_DELAY_S = 0.01


def _retry(fn):
    for attempt in range(RETRY_ATTEMPTS):
        try:
            return fn()
        except PermissionError:
            if attempt == RETRY_ATTEMPTS - 1:
                raise
            time.sleep(RETRY_DELAY_S)


class StoreError(ValueError):
    pass


def check_name(value: str, what: str) -> str:
    if not isinstance(value, str) or not NAME.match(value):
        raise StoreError(f"{what} must match {NAME.pattern}")
    return value


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class CalibrationStore:
    def __init__(self, root):
        self.root = Path(root)
        self.cal_dir = self.root / "calibrations"
        self.active_dir = self.root / "active"
        for d in (self.cal_dir, self.active_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._cache: dict = {}

    # ------------------------------------------------------------ calibrations
    def create(self, record: dict, arrays: dict) -> str:
        check_name(record["product"], "product")
        check_name(record["lighting"], "lighting")
        cal_id = uuid.uuid4().hex
        record = {"calibration_id": cal_id, "created_at": now(), **record}
        npz = self.cal_dir / f"{cal_id}.npz"
        with open(npz, "xb") as f:
            np.savez(f, **arrays)
        with open(self.cal_dir / f"{cal_id}.json", "x", encoding="utf-8") as f:
            json.dump(record, f, indent=2, sort_keys=True)
        self._event({"event": "created", "calibration_id": cal_id, "product": record["product"],
                     "lighting": record["lighting"], "by": record.get("operator")})
        return cal_id

    def get(self, cal_id: str) -> dict:
        if not re.fullmatch(r"[0-9a-f]{32}", cal_id or ""):
            raise KeyError(cal_id)
        if cal_id not in self._cache:
            path = self.cal_dir / f"{cal_id}.json"
            if not path.is_file():
                raise KeyError(cal_id)
            record = json.loads(path.read_text(encoding="utf-8"))
            with np.load(self.cal_dir / f"{cal_id}.npz") as z:
                arrays = {k: z[k] for k in z.files}
            self._cache[cal_id] = (record, arrays)     # records are immutable: safe to cache
        return self._cache[cal_id]

    def list(self, product: str | None = None, lighting: str | None = None) -> list[dict]:
        out = []
        for path in sorted(self.cal_dir.glob("*.json")):
            r = json.loads(path.read_text(encoding="utf-8"))
            if (product is None or r["product"] == product) and (lighting is None or r["lighting"] == lighting):
                out.append(r)
        return sorted(out, key=lambda r: r["created_at"])

    # ------------------------------------------------------------ activation
    def _active_path(self, product: str, lighting: str) -> Path:
        return self.active_dir / f"{check_name(product, 'product')}__{check_name(lighting, 'lighting')}.json"

    def activate(self, cal_id: str, by: str) -> dict:
        record, _ = self.get(cal_id)
        entry = {"calibration_id": cal_id, "activated_at": now(), "by": by}
        path = self._active_path(record["product"], record["lighting"])
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        tmp.write_text(json.dumps(entry), encoding="utf-8")
        _retry(lambda: os.replace(tmp, path))
        self._event({"event": "activated", **entry, "product": record["product"], "lighting": record["lighting"]})
        return entry

    def active(self, product: str, lighting: str) -> str | None:
        path = self._active_path(product, lighting)
        if not path.is_file():
            return None
        return json.loads(_retry(lambda: path.read_text(encoding="utf-8")))["calibration_id"]

    def active_all(self) -> dict:
        out = {}
        for path in self.active_dir.glob("*.json"):
            product, lighting = path.stem.split("__", 1)
            out[f"{product}/{lighting}"] = json.loads(_retry(lambda: path.read_text(encoding="utf-8")))
        return out

    # ------------------------------------------------------------ append-only logs
    def _append(self, name: str, entry: dict):
        line = json.dumps(entry, sort_keys=True) + "\n"
        with _append_lock, open(self.root / name, "a", encoding="utf-8") as f:
            f.write(line)

    def _event(self, entry: dict):
        self._append("events.jsonl", {"at": now(), **entry})

    def events(self) -> list[dict]:
        return self._read("events.jsonl")

    def log_prediction(self, entry: dict) -> str:
        pid = uuid.uuid4().hex
        self._append("predictions.jsonl", {"prediction_id": pid, "at": now(), **entry})
        return pid

    def _read(self, name: str) -> list[dict]:
        path = self.root / name
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def predictions(self, limit: int = 100, product: str | None = None, lighting: str | None = None,
                    calibration_id: str | None = None) -> list[dict]:
        rows = [r for r in self._read("predictions.jsonl")
                if (product is None or r["product"] == product) and (lighting is None or r["lighting"] == lighting)
                and (calibration_id is None or (r.get("adapted") or {}).get("calibration_id") == calibration_id)]
        return rows[-limit:][::-1]

    def writable(self) -> bool:
        probe = self.root / f".probe-{uuid.uuid4().hex}"
        try:
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return True
        except OSError:
            return False
