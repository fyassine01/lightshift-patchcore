"""Import verified result tables into a local MLflow experiment; no external server."""
import argparse
import csv
import hashlib
from pathlib import Path

import mlflow

from lightshift.calibration import save_csv
from lightshift.paths import MLRUNS_DIR, RESULTS_DIR, RESULTS_STATS_DIR


def main(uri):
    mlflow.set_tracking_uri(uri)
    experiment = mlflow.set_experiment("LightShift-PatchCore")
    groups = {
        "image": "multicategory/multicategory_summary.csv",
        "pixel": "pixel/pixel_bottle.csv",
        "grid_B2": "grid_sensitivity/grid_b2_sensitivity.csv",
        "grid_B3": "grid_sensitivity/b3/summary.csv",
        "paired": "stats/paired_tests.csv",
        "cross_light": "stats/lighting_drift.csv",
        "grid_pixel": "pixel/pixel_grid.csv",
        "transistor_pixel": "pixel/pixel_transistor.csv",
        "drift": "compact/drift_correlations.csv",
        "ablations": "compact/metrics.csv",
        "transport": "compact/robust_sinkhorn.csv",
    }
    for key, filename in groups.items():
        path = RESULTS_DIR / filename
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        existing = mlflow.search_runs(
            [experiment.experiment_id],
            filter_string=f"tags.sha256 = '{digest}'",
            output_format="list",
        )
        if any(run.info.status == "FINISHED" for run in existing):
            continue
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        with mlflow.start_run(run_name=key, tags={"sha256": digest}):
            mlflow.log_param("source", filename)
            mlflow.log_param("rows", len(rows))
            for step, r in enumerate(rows):
                vals = {
                    k: float(v)
                    for k, v in r.items()
                    if k
                    in (
                        "auroc",
                        "ap",
                        "f1",
                        "pixel_auroc",
                        "aupro_30",
                        "baseline_f1",
                        "combined_f1",
                        "mean_f1",
                    )
                    and v
                }
                if vals:
                    mlflow.log_metrics(vals, step=step)
            mlflow.log_artifact(str(path))
    records = []
    for name, source in groups.items():
        digest = hashlib.sha256((RESULTS_DIR / source).read_bytes()).hexdigest()
        runs = mlflow.search_runs(
            [experiment.experiment_id],
            filter_string=f"tags.sha256 = '{digest}'",
            output_format="list",
        )
        run = next(r for r in runs if r.info.status == "FINISHED")
        records.append(dict(name=name, source=source, sha256=digest, run_id=run.info.run_id, status=run.info.status))
    save_csv(RESULTS_STATS_DIR / "mlflow_runs.csv", records)
    print(f"{len(records)} verified MLflow runs in {mlflow.get_tracking_uri()}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    destination = p.add_mutually_exclusive_group()
    destination.add_argument("--store", type=Path, default=MLRUNS_DIR)
    destination.add_argument("--db", type=Path, help="Optional SQLite backend for compatible SQLAlchemy installations")
    args = p.parse_args()
    if args.db:
        args.db.parent.mkdir(parents=True, exist_ok=True)
        uri = "sqlite:///" + args.db.resolve().as_posix()
    else:
        args.store.mkdir(parents=True, exist_ok=True)
        uri = args.store.resolve().as_uri()
    main(uri)
