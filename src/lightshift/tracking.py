"""Experiment tracking: MLflow when it is installed, otherwise a local JSON store with the same calls.

What every run logs (docs/chunk07.md, "MLflow"): Git commit and dirty flag, configuration and its hash,
seed, image IDs of each group and the raw scores (as an artifact), so that every threshold can be
recomputed without the model. lightshift.runlog builds that record; this module only stores it.

Backends:
* ``local`` (default when MLflow is missing): <root>/<experiment>/<run_id>/{run.json, metrics.jsonl, artifacts/}
* ``mlflow``: mlflow.start_run under the tracking URI (default: file store <root>/mlruns, no server)
* ``none``: discards everything (tests that do not check tracking)
"""
from __future__ import annotations

import json
import shutil
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from lightshift import runlog


def mlflow_available() -> bool:
    try:
        import mlflow  # noqa: F401
    except ImportError:
        return False
    return True


def _flat(params: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in params.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = v if isinstance(v, (int, float, str, bool)) or v is None else json.dumps(v)
    return out


class Run:
    """Common interface of one tracked run."""

    run_id: str

    def log_params(self, params: dict): ...
    def log_metrics(self, metrics: dict, step: int | None = None): ...
    def log_artifact(self, path, name: str | None = None): ...
    def log_dict(self, data: dict, name: str): ...
    def set_tags(self, tags: dict): ...


class NullRun(Run):
    run_id = "none"

    def log_params(self, params): pass
    def log_metrics(self, metrics, step=None): pass
    def log_artifact(self, path, name=None): pass
    def log_dict(self, data, name): pass
    def set_tags(self, tags): pass


class LocalRun(Run):
    def __init__(self, directory: Path, run_id: str):
        self.dir, self.run_id = directory, run_id
        (self.dir / "artifacts").mkdir(parents=True, exist_ok=False)
        self.meta = {"run_id": run_id, "params": {}, "tags": {}, "status": "RUNNING",
                     "start_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        self._save()

    def _save(self):
        tmp = self.dir / "run.json.tmp"
        tmp.write_text(json.dumps(self.meta, indent=2, sort_keys=True, default=str), encoding="utf-8")
        tmp.replace(self.dir / "run.json")

    def log_params(self, params):
        self.meta["params"].update(_flat(params))
        self._save()

    def set_tags(self, tags):
        self.meta["tags"].update({k: str(v) for k, v in tags.items()})
        self._save()

    def log_metrics(self, metrics, step=None):
        with (self.dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
            for k, v in metrics.items():
                f.write(json.dumps({"key": k, "value": float(v), "step": step}) + "\n")

    def log_artifact(self, path, name=None):
        shutil.copy2(path, self.dir / "artifacts" / (name or Path(path).name))

    def log_dict(self, data, name):
        (self.dir / "artifacts" / name).write_text(json.dumps(data, indent=2, sort_keys=True, default=str),
                                                    encoding="utf-8")

    def finish(self, status: str):
        self.meta["status"] = status
        self.meta["end_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._save()


class MlflowRun(Run):
    def __init__(self, mlflow, active):
        self.mlflow, self.run_id = mlflow, active.info.run_id

    def log_params(self, params):
        for k, v in _flat(params).items():
            self.mlflow.log_param(k, str(v)[:500])

    def log_metrics(self, metrics, step=None):
        self.mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)

    def log_artifact(self, path, name=None):
        self.mlflow.log_artifact(str(path))

    def log_dict(self, data, name):
        self.mlflow.log_dict(json.loads(json.dumps(data, default=str)), name)

    def set_tags(self, tags):
        self.mlflow.set_tags({k: str(v) for k, v in tags.items()})


class Tracker:
    def __init__(self, backend: str = "auto", root=None, experiment: str = "LightShift-PatchCore-next",
                 tracking_uri: str | None = None):
        if backend == "auto":
            backend = "mlflow" if mlflow_available() else "local"
        if backend not in ("local", "mlflow", "none"):
            raise ValueError(f"unknown tracking backend {backend!r}")
        if backend == "mlflow" and not mlflow_available():
            raise RuntimeError("MLflow is not installed; use backend='local' or install mlflow")
        self.backend, self.experiment = backend, experiment
        self.root = Path(root) if root is not None else None
        if backend in ("local", "mlflow") and self.root is None:
            raise ValueError("a tracking root directory is required")
        self.tracking_uri = tracking_uri or (self.root / "mlruns").resolve().as_uri() if backend == "mlflow" else None

    @contextmanager
    def run(self, name: str, *, seed: int, config: dict, groups: dict | None = None, tags: dict | None = None):
        """Start a run that already carries the run record (commit, config hash, seed, group IDs)."""
        record = runlog.run_record(run_name=name, seed=seed, config=config, groups=groups or {})
        base_tags = {"git_commit": record["git"]["commit"], "git_dirty": record["git"]["dirty"],
                     "config_sha256": record["config_sha256"], **(tags or {})}
        if self.backend == "none":
            yield NullRun()
            return
        if self.backend == "local":
            run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
            run = LocalRun(self.root / self.experiment / run_id, run_id)
            run.set_tags({"run_name": name, **base_tags})
            run.log_params({"seed": seed, "config": config})
            run.log_dict(record, "run_record.json")
            try:
                yield run
            except BaseException:
                run.finish("FAILED")
                raise
            run.finish("FINISHED")
            return
        import mlflow
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment)
        with mlflow.start_run(run_name=name) as active:
            run = MlflowRun(mlflow, active)
            run.set_tags(base_tags)
            run.log_params({"seed": seed, "config": config})
            run.log_dict(record, "run_record.json")
            yield run


def list_local_runs(root, experiment: str = "LightShift-PatchCore-next") -> list[dict]:
    base = Path(root) / experiment
    if not base.is_dir():
        return []
    return [json.loads((d / "run.json").read_text(encoding="utf-8")) for d in sorted(base.iterdir())
            if (d / "run.json").is_file()]
