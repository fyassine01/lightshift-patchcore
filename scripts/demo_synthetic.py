"""End-to-end synthetic demonstration: API (mock model), calibration, prediction, drift, study runners,
tracking. Uses procedural textures only; no dataset, no weights, no network.

    python scripts/demo_synthetic.py --out outputs/demo
    python scripts/demo_synthetic.py --out "$RUNNER_TEMP/demo"      # in CI (non-mutating)

Writes under --out: store/ (calibration store), tracking/ (local run), study/ (records and tables) and
demo_report.md. Every number is a software check on synthetic data, not evidence.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from lightshift import tracking  # noqa: E402
from lightshift.service.api import Settings, create_app  # noqa: E402
from lightshift.study import runner, schemas, tables  # noqa: E402
from lightshift.study.design import QR5_METHODS, Cell  # noqa: E402

TOKEN = "demo-token-not-a-secret"


def check(response, code=200):
    if response.status_code != code:
        raise SystemExit(f"{response.request.method} {response.request.url.path}: {response.status_code} {response.text}")
    return response.json()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "demo")
    p.add_argument("--lighting", default="brightness-2")
    p.add_argument("--images", type=int, default=12, help="normal and defective test images each")
    args = p.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    client = TestClient(create_app(Settings(store_dir=out / "store", api_token=TOKEN, log_level="WARNING")))
    tracker = tracking.Tracker("local", root=out / "tracking", experiment="LightShift-demo")
    config = {"lighting": args.lighting, "images": args.images, "model": "toy", "alpha": 0.10}
    lines = [f"# LightShift synthetic demonstration", "", f"> {tables.BANNER}", ""]
    with tracker.run("synthetic-demo", seed=0, config=config, tags={"dataset": "synthetic"}) as run:
        health = check(client.get("/health"))
        lines += [f"1. Health before calibration: **{health['status']}** ({'; '.join(health['warnings'])})"]
        product = health["model"]["product"]
        cal_set = check(client.get("/demo/calibration-set", params={"lighting": args.lighting, "n": 20}))["images"]
        too_few = client.post("/calibrate", headers={"X-API-Token": TOKEN}, json={
            "product": product, "lighting": args.lighting, "images": cal_set[:8], "b2_variant": "b2b",
            "confirmed_normal": True, "operator": "demo"})
        lines += [f"2. Calibration with 8 images refused: HTTP {too_few.status_code}, {too_few.json()['detail']}"]
        cal = check(client.post("/calibrate", headers={"X-API-Token": TOKEN}, json={
            "product": product, "lighting": args.lighting, "images": cal_set, "b2_variant": "b2a",
            "confirmed_normal": True, "operator": "demo"}), 201)
        lines += [f"3. Calibration `{cal['calibration_id']}`: B2a on {cal['n_correction']} images, B3 on "
                  f"{cal['n_calibration']} (k = {cal['k']}), threshold {cal['threshold']:.4g}, expected FPR "
                  f"{cal['expected_fpr']:.3f} (5th-95th percentile over draws {cal['fpr_draw_p05']:.3f}-{cal['fpr_draw_p95']:.3f})"]
        counts = {m: {"fp": 0, "tp": 0} for m in ("baseline", "adapted")}
        for defect in (False, True):
            for i in range(args.images):
                image = check(client.get("/demo/sample", params={"lighting": args.lighting, "defect": defect,
                                                                 "index": 100 + i}))["image"]
                r = check(client.post("/predict", json={"image": image, "product": product, "lighting": args.lighting}))
                for m in counts:
                    if r[m]["decision"] == "defect":
                        counts[m]["tp" if defect else "fp"] += 1
        lines += ["4. Predictions on synthetic samples under the same lighting:", "",
                  "| method | false alarms (normals) | detections (defects) |", "|---|---|---|"]
        for m, c in counts.items():
            lines.append(f"| {m} | {c['fp']} / {args.images} | {c['tp']} / {args.images} |")
            run.log_metrics({f"{m}_false_alarms": c["fp"], f"{m}_detections": c["tp"]})
        metrics = check(client.get("/metrics"))
        drift = check(client.get("/drift", params={"product": product, "lighting": args.lighting}))
        lines += ["", f"5. /metrics: {sum(metrics['requests'].values())} requests; score drift: "
                  f"{next(iter(metrics['score_drift'].values()))['status']}; mean feature drift "
                  f"{drift['feature_drift']['mean']:.3f} sigma"]
        study_dir = out / "study"
        family, level = args.lighting.rsplit("-", 1)
        cells = [Cell("qr3", m, family, int(level), 10 if m.startswith(("B2a", "B2c")) else 0, 20 if m.endswith("B3") else 0)
                 for m in ("vanilla", "B1", "B3", "B1+B3", "B2a+B3", "B2b+B3", "B2c+B3")]
        records = runner.run_cells(cells, seeds=[0], draws=1, alpha=0.10)
        records += runner.run_costs(QR5_METHODS[:3], alpha=0.10, repeats=1)
        schemas.write_jsonl(study_dir / "records.jsonl", records)
        rows = tables.summarize(records)
        (study_dir / "summary.md").write_text(tables.markdown(rows), encoding="utf-8")
        run.log_artifact(study_dir / "records.jsonl")
        lines += [f"6. Study runners (QR3 subset, QR5 subset): {len(records)} records written to `study/records.jsonl`."]
        lines += ["", "Run tracked locally in `tracking/` (commit, configuration hash, seed)."]
        report = out / "demo_report.md"
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        run.log_artifact(report)
    print(report.read_text(encoding="utf-8"))
    print(json.dumps({"out": str(out), "calibration_id": cal["calibration_id"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
