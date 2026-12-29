"""Code-level check: does the authors' PatchCore.load() change the backbone's BatchNorm statistics?

    python experiments/check_reference_batchnorm.py --reference <clone at fcaa92f> \
        --out results/diagnostics/screw_reference/batchnorm_check.json

No dataset, no image, no metric. It reproduces only the calls the authors'
command line makes before training: patchcore.backbones.load("wideresnet50")
(torchvision model, constructed in training mode) and the
NetworkFeatureAggregator.feature_dimensions((3, 224, 224)) call inside
PatchCore.load(), which runs one forward pass on an all-ones image. In
training mode that pass updates BatchNorm running statistics (momentum 0.1)
for every BatchNorm before the last extracted layer. PatchCore._embed()
switches to eval() only afterwards.

experiments/check_patchcore_reference.py could not see this: it hands the
reference our backbone, which is already in eval() mode.
"""
import argparse
import json
import subprocess
import sys
import types
from pathlib import Path

REFERENCE_COMMIT = "fcaa92f124fb1ad74a7acf56726decd4b27cbcad"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    head = subprocess.run(["git", "-C", str(args.reference), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    if head != REFERENCE_COMMIT:
        raise SystemExit(f"reference HEAD {head}, expected {REFERENCE_COMMIT}")

    sys.modules.setdefault("timm", types.ModuleType("timm"))  # same placeholder as the diagnostic
    sys.path.insert(0, str(args.reference.resolve() / "src"))
    import torch
    import patchcore.backbones
    import patchcore.common

    torch.manual_seed(0)
    backbone = patchcore.backbones.load("wideresnet50")
    training_after_load = backbone.training
    bns = {n: m for n, m in backbone.named_modules() if isinstance(m, torch.nn.BatchNorm2d)}
    before = {n: (m.running_mean.clone(), m.running_var.clone()) for n, m in bns.items()}
    aggregator = patchcore.common.NetworkFeatureAggregator(backbone, ["layer2", "layer3"], torch.device("cpu"))
    dims = aggregator.feature_dimensions((3, 224, 224))
    per_layer = {}
    for name, m in bns.items():
        d_mean = (m.running_mean - before[name][0]).abs()
        d_var_rel = (m.running_var - before[name][1]).abs() / before[name][1].abs().clamp_min(1e-12)
        if d_mean.max() > 0 or d_var_rel.max() > 0:
            per_layer[name] = {"max_abs_d_running_mean": float(d_mean.max()),
                               "max_rel_d_running_var": float(d_var_rel.max())}
    result = {
        "reference_commit": head,
        "backbone_training_mode_after_load": training_after_load,
        "feature_dimensions": dims,
        "batchnorm_layers": len(bns),
        "batchnorm_layers_changed": len(per_layer),
        "layer4_changed": any(n.startswith("layer4") for n in per_layer),
        "changed": per_layer,
        "note": "code-level check only: no data, no metric. Whether this explains the AUROC gap was not tested.",
    }
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "changed"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
