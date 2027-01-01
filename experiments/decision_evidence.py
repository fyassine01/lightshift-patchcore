"""Technical evidence for the six open scientific decisions (docs/DECISIONS_PENDING.md). Decides nothing.

    python experiments/decision_evidence.py --out outputs/decision_evidence

E1 B2 feature space     exact linear-algebra check on random tensors through lightshift.patchcore
E2 B2c shrinkage        covariance-estimation error on synthetic Gaussian features (D = 1024)
E3 B2b source threshold toy pipeline at the reference lighting (synthetic textures)
E4 QR4 grid             feasibility from the frozen rules (arithmetic)
E5 API allocation       exact FPR distribution of the conformal threshold (Beta), per allocation
E6 B1 shading           bank-pool composition per augmentation plan (arithmetic)

No benchmark file is read: only configs/ and synthetic arrays. E2 and E3 numbers describe synthetic data.
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lightshift import conformal, shifts  # noqa: E402
from lightshift.methods import alignment as b2  # noqa: E402
from lightshift.methods import invariant_bank as b1  # noqa: E402
from lightshift.methods import threshold as b3  # noqa: E402


def e1_feature_space(seed: int = 0) -> dict:
    """Is a per-channel affine map on raw layer2/layer3 maps a per-dimension affine map of the embedding?"""
    import torch

    from lightshift import patchcore as pc
    g = torch.Generator().manual_seed(seed)
    raw = [torch.randn(2, 512, 28, 28, generator=g).abs(), torch.randn(2, 1024, 14, 14, generator=g).abs()]
    scale = [torch.rand(c, generator=g) * 1.5 + 0.25 for c in (512, 1024)]
    shift = [torch.randn(c, generator=g) * 0.5 for c in (512, 1024)]
    shifted = [x * a[None, :, None, None] + b[None, :, None, None] for x, a, b in zip(raw, scale, shift)]
    e0, _ = pc.embed_feature_maps(raw)
    e1, _ = pc.embed_feature_maps(shifted)
    x, y = e0.double().numpy(), e1.double().numpy()
    # best per-dimension affine fit y_d ~ a_d x_d + b_d (least squares) and its residual
    xm, ym = x.mean(0), y.mean(0)
    a = ((x - xm) * (y - ym)).sum(0) / np.clip(((x - xm) ** 2).sum(0), 1e-12, None)
    fit = a * (x - xm) + ym
    rel = float(np.linalg.norm(y - fit) / np.linalg.norm(y - ym))
    # control: an affine map applied to the embedding itself must be fitted exactly (residual ~ 0)
    a_e = np.random.default_rng(seed).uniform(0.25, 1.75, x.shape[1])
    b_e = np.random.default_rng(seed + 1).normal(0, 0.5, x.shape[1])
    yc = x * a_e + b_e
    yc_fit = ((x - xm) * (yc - yc.mean(0))).sum(0) / np.clip(((x - xm) ** 2).sum(0), 1e-12, None) * (x - xm) + yc.mean(0)
    control = float(np.linalg.norm(yc - yc_fit) / np.linalg.norm(yc - yc.mean(0)))
    return {"raw_shapes": [list(t.shape) for t in raw], "embedding_shape": list(x.shape),
            "observations": {"images": int(raw[0].shape[0]), "patches_per_image": int(x.shape[0] // raw[0].shape[0]),
                             "patch_vectors_fitted": int(x.shape[0])},
            "raw_channels": 512 + 1024, "embedding_dim": int(x.shape[1]),
            "control_residual_affine_on_embedding": control,
            "relative_residual_of_best_per_dimension_affine_fit": rel,
            "reading": "0 would mean raw-space and embedding-space B2a are equivalent; >0 means they differ",
            "coral_covariance_entries": {"raw": 1536**2, "embedding": 1024**2}}


def e2_shrinkage(seed: int = 0, dim: int = 1024, n_images=(1, 5, 10, 20), lambdas=(0.0, 0.01, 0.1, 0.3, 1.0),
                 patches_per_image=(784, 49)) -> dict:
    """Relative error of the estimated C^{-1/2} (used by B2c) vs the truth, power-law spectrum.

    784 = iid patches per image (optimistic); 49 = one effective sample per 4x4 block (pessimistic,
    neighbouring patches of a real image are strongly correlated).
    """
    from sklearn.covariance import ledoit_wolf_shrinkage
    rng = np.random.default_rng(seed)
    eig = 1.0 / np.arange(1, dim + 1) ** 1.0
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    true_inv_sqrt = (q * eig**-0.5) @ q.T
    root = (q * np.sqrt(eig)) @ q.T
    rows = []
    for ppi in patches_per_image:
        for n in n_images:
            x = rng.standard_normal((n * ppi, dim)) @ root
            cov = np.cov(x, rowvar=False, bias=True)
            row = {"patches_per_image": ppi, "n_images": n, "samples": n * ppi,
                   "ledoit_wolf_lambda": float(ledoit_wolf_shrinkage(x, assume_centered=False))}
            for lam in lambdas:
                est = b2._matrix_power(b2.shrink(cov, lam), -0.5, b2.EPS)
                row[f"lambda_{lam}"] = float(np.linalg.norm(est - true_inv_sqrt) / np.linalg.norm(true_inv_sqrt))
            rows.append(row)
    return {"dim": dim, "spectrum": "eigenvalue_k = 1/k", "metric": "||C_hat^{-1/2} - C^{-1/2}||_F / ||C^{-1/2}||_F",
            "rows": rows, "true_condition_number": float(eig[0] / eig[-1])}


def e3_b2b_source_threshold(seeds=range(10), n_test: int = 100) -> dict:
    """Reference-lighting FPR of B2b with the source threshold set on normalised vs raw source images."""
    from lightshift import patchcore as pc
    from lightshift.methods import pipeline as pl
    from lightshift.methods import toy
    out = {"normalised_source_calibration": [], "raw_source_calibration": []}
    for seed in seeds:
        bb = toy.ToyBackbone()
        src = toy.synthetic_set(12, 500 + seed, prefix="b")
        cal = toy.synthetic_set(19, 600 + seed, prefix="c")
        test = toy.synthetic_set(n_test, 700 + seed, prefix="t")
        det = pl.Detector(bb, pl.MethodSpec(b2="b2b"), alpha=0.10, percentage=0.1, seed=seed)
        det.fit_source([im for _, im, _ in src], [i for i, _, _ in src], source_calibration=[(i, im) for i, im, _ in cal])
        normal_scores = det.score([im for _, im, _ in test])[0]
        raw_cal = [float(pc.squared_l2_nearest(bb(im)[0], det.bank, 1)[0].max()) for _, im, _ in cal]
        t_raw = conformal.conformal_threshold(raw_cal, 0.10)
        out["normalised_source_calibration"].append(float((normal_scores > det.source_threshold).mean()))
        out["raw_source_calibration"].append(float((normal_scores > t_raw).mean()))
    return {"alpha": 0.10, "n_source_calibration": 19, "expected_fpr_if_consistent": b3.fpr_distribution(19, 0.10)["mean"],
            "mean_fpr": {k: float(np.mean(v)) for k, v in out.items()}, "per_seed": out,
            "note": "toy backbone on synthetic textures; shows only whether the threshold and the test scores live in the same feature space"}


def e4_qr4_grid(alpha: float = 0.10) -> dict:
    study = tomllib.loads((ROOT / "configs" / "study_next.toml").read_text(encoding="utf-8"))["qr4"]
    minimum = conformal.min_calibration_size(alpha)
    pool = 80                                                            # lightshift.pilot.groups.TARGET_POOL
    ns = sorted(set(study["b2_budgets_spec"]) | set(study["b3_budgets_spec"]) | set(study["authorization_budgets"]))
    rows = []
    for n in ns:
        rows.append({"n": n, "in_spec_b2": n in study["b2_budgets_spec"], "in_spec_b3": n in study["b3_budgets_spec"],
                     "in_authorization": n in study["authorization_budgets"],
                     "in_protocol_P3": n in (10, 20, 30, 50),
                     "b3_alone_feasible": n >= minimum,
                     "b2_plus_b3_feasible": n >= minimum + 1,
                     "pool_rule_n_plus_10_with_pool_80": n + 10 <= pool,
                     "m2ad_rule_M8": "RUN" if n in (10, 20) else ("NOT RUN" if n in (30, 50) else "not in M8")})
    return {"alpha": alpha, "min_calibration": minimum, "rows": rows}


def e5_allocation(totals=(20, 30), alpha: float = 0.10) -> dict:
    out = {}
    minimum = conformal.min_calibration_size(alpha)
    for n in totals:
        out[str(n)] = [{"n_correction": n - c, "n_calibration": c, **{k: v for k, v in b3.fpr_distribution(c, alpha).items()
                                                                   if k in ("k", "mean", "p05", "p95")}}
                       for c in range(minimum, n + 1)]
    return {"alpha": alpha, "table": out,
            "reading": "B3's FPR spread depends only on n_calibration; B2's estimate improves with n_correction"}


def e6_shading(families=shifts.LIGHTING_FAMILIES) -> dict:
    rows = []
    for test in families:
        for dirs in ((b1.PROTOCOL_SHADE_DIRECTION,), b1.SHADE_DIRECTIONS):
            plan = b1.augmentation_plan(test, shade_directions=dirs)
            shade = sum(f == "shade" for f, _, _ in plan)
            rows.append({"test_family": test, "shade_directions": len(dirs), "augmentations": len(plan),
                         "shade_share_of_augmentations": shade / len(plan) if plan else 0.0})
    return {"rows": rows, "reading": "at a fixed bank budget, extra directions change the bank's composition"}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "decision_evidence")
    args = p.parse_args(argv)
    result = {"E1_b2_feature_space": e1_feature_space(), "E2_b2c_shrinkage": e2_shrinkage(),
              "E3_b2b_source_threshold": e3_b2b_source_threshold(), "E4_qr4_grid": e4_qr4_grid(),
              "E5_api_allocation": e5_allocation(), "E6_b1_shading": e6_shading(),
              "status": "evidence only; no decision is taken or frozen by this script"}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "decision_evidence.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
