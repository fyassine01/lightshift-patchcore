"""QR3-QR6 and ablation study runner (next milestone). Only --dataset synthetic is accepted today.

    python experiments/next_study.py --qr all --out outputs/next_study --draws 2 --seeds 0
    python experiments/next_study.py --plan            # print the cell counts of the draft design

Writes, under --out: records_<qr>.jsonl (schema lightshift.study.schemas), summary_<qr>.csv/.md and
raw_scores.json (raw scores and group IDs of every draw). Tracks the run with lightshift.tracking.
Synthetic numbers are software checks, not evidence.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lightshift import tracking  # noqa: E402
from lightshift.study import design, runner, schemas, tables  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--qr", choices=(*design.QRS, "all"), default="all")
    p.add_argument("--dataset", default="synthetic")
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "next_study")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--draws", type=int, default=2, help="draws per cell (the design asks for >= 20 in QR4)")
    p.add_argument("--families", nargs="+", default=None,
                   help="restrict the conditions of qr3, baselines, p3 and the ablations (default: all)")
    p.add_argument("--tracker", choices=("auto", "local", "mlflow", "none"), default="local")
    p.add_argument("--secondary-metrics", action="store_true",
                   help="also record AP with the defect rate, F1 and AU-PRO at 0.30 and 0.05 (not for qr5)")
    p.add_argument("--plan", action="store_true")
    args = p.parse_args(argv)
    try:
        schemas.require_synthetic(args.dataset)
    except schemas.RealExperimentNotAuthorized as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 2
    study = design.load_study()
    if args.plan:
        print(json.dumps(design.summary(study), indent=2))
        return 0
    alpha = study["resolved"]["alpha"]
    b = study.get("baselines", {})
    method_params = {"t1_budget": b.get("synthetic_t1_budget"), "t2_mode": b.get("synthetic_t2_mode"),
                     "mixed_weight": b.get("synthetic_b2m_weight")}
    qrs = design.QRS if args.qr == "all" else (args.qr,)
    tracker = tracking.Tracker(args.tracker, root=args.out / "tracking")
    args.out.mkdir(parents=True, exist_ok=True)
    raw = []
    config = {"study": {k: v for k, v in study.items() if k != "resolved"}, "resolved": study["resolved"],
              "seeds": args.seeds, "draws": args.draws, "qrs": list(qrs), "dataset": args.dataset,
              "method_params": method_params, "method_params_status": "synthetic-run values, not selected",
              "secondary_metrics": args.secondary_metrics}
    with tracker.run("next-study-synthetic", seed=args.seeds[0], config=config,
                     tags={"dataset": "synthetic", "evidence": schemas.SYNTHETIC_EVIDENCE}) as run:
        for qr in qrs:
            if qr == "qr5":
                records = runner.run_costs(design.QR5_METHODS + design.QR5_BASELINE_METHODS, seed=args.seeds[0],
                                           alpha=alpha, method_params=method_params)
            else:
                cells = {"qr3": design.qr3_cells, "qr4": design.qr4_cells, "qr6": design.qr6_cells,
                         "baselines": design.baseline_cells, "p3": design.allocation_cells,
                         "a1-layers": design.layer_ablation_cells,
                         "a2-coreset": design.coreset_ablation_cells, "a4-b1-family": design.b1_family_cells}[qr](study)
                if qr in ("qr3", "baselines", "p3", *design.ABLATION_QRS) and args.families:
                    cells = [c for c in cells if c.family in args.families]
                # The ablations use no target images: a second draw would only repeat the same numbers.
                draws = 1 if qr in design.ABLATION_QRS else args.draws
                records = runner.run_cells(cells, seeds=args.seeds, draws=draws, alpha=alpha, raw=raw,
                                           method_params=method_params, secondary=args.secondary_metrics)
            if qr == "p3":
                selection = tables.p8_selection(records, alpha, study["resolved"]["engineering_margin"])
                (args.out / "p8_selection_dry_run.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
                run.log_artifact(args.out / "p8_selection_dry_run.json")
            schemas.write_jsonl(args.out / f"records_{qr}.jsonl", records)
            rows = tables.summarize(records)
            tables.write_csv(args.out / f"summary_{qr}.csv", rows)
            (args.out / f"summary_{qr}.md").write_text(tables.markdown(rows), encoding="utf-8")
            run.log_metrics({f"{qr}_records": len(records), f"{qr}_not_run": sum(r["status"] == "NOT RUN" for r in records)})
            run.log_artifact(args.out / f"records_{qr}.jsonl")
            run.log_artifact(args.out / f"summary_{qr}.md")
            print(f"{qr}: {len(records)} records, {sum(r['status'] == 'NOT RUN' for r in records)} NOT RUN")
        (args.out / "raw_scores.json").write_text(json.dumps(raw), encoding="utf-8")
        run.log_artifact(args.out / "raw_scores.json")
    print(f"written under {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
