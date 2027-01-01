"""Result-record schema for the QR3-QR6 runners (one JSON object per cell x seed x draw).

Every record names its dataset. While no real-data run is authorized, only ``synthetic`` is accepted,
and synthetic records always carry ``evidence = SYNTHETIC_EVIDENCE``.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

from lightshift import secondary_metrics
from lightshift.shifts import LIGHTING_FAMILIES

SCHEMA_VERSION = 1
SYNTHETIC = "synthetic"
REAL_DATASETS = ("visa", "mvtec_ad", "m2ad", "mvtec_ad_2")
SYNTHETIC_EVIDENCE = "software check on synthetic data; not experimental evidence"
STATUSES = ("RUN", "NOT RUN")
REQUIRED = {
    "schema_version": int, "qr": str, "dataset": str, "method": str, "family": str, "level": int,
    "seed": int, "draw": int, "n_correction": int, "n_calibration": int, "status": str, "reason": str,
    "metrics": dict, "evidence": str,
}
# Ablation factors. Records written before they existed do not have them and stay valid.
# b1_families: the families really in the evaluated bank ([] for vanilla); planned families if NOT RUN.
# layers and split_sha256 (IDs and pixels of every group of the seed's split): layer ablation only.
OPTIONAL = {"coreset_percentage": float, "b1_families": list, "layers": list, "split_sha256": str,
            "threshold_rule": str, "undefined_metrics": dict,       # these two: secondary metrics only
            "comparator": dict}                                     # external methods only (docs/COMPARATORS.md)
FACTORS = ("coreset_percentage", "b1_families", "layers")          # what distinguishes two design cells
BANK_KEYS = ("bank_rows", "bank_bytes", "bank_source_patches", "bank_pool_patches")
# bank_bytes: measured (ndarray.nbytes). bank_pool_bytes: the candidate patches before the coreset.
LAYER_KEYS = ("bank_dim", "bank_pool_bytes", "bank_reference_patches", "query_patches")
ABLATIONS = {"a1-layers": ("coreset_percentage", "b1_families", "layers", "split_sha256"),
             "a2-coreset": ("coreset_percentage", "b1_families"), "a4-b1-family": ("coreset_percentage", "b1_families")}
COMPARATORS = "comparators"        # the qr of every external method; its method name starts with EXTERNAL
EXTERNAL = "ext:"
INTERFACE_CHECK = "interface-check"
COMPARATOR_ROLES = ("C1", "C2", INTERFACE_CHECK)
TEST_TIME = ("none", "per-image")  # adapting on the whole test set would fit on test images
COMPARATOR_PLANNED = {"name": str, "role": str}
COMPARATOR_DECLARED = COMPARATOR_PLANNED | {
    "backbone": str, "source": str, "revision": str, "license": str, "config_sha256": str, "weights_sha256": str,
    "trained": bool, "augmentation_families": list, "test_time": str, "differences": list}
COMPARATOR_FIELDS = COMPARATOR_DECLARED | {
    "alpha": float, "training_images": int, "tested_family_seen": bool, "request_sha256": str, "export_sha256": str}
METRIC_KEYS = {
    "qr3": ("auroc", "fpr", "recall", "threshold", "balanced_accuracy"),
    "qr4-b2": ("auroc", "fpr", "recall", "threshold"),
    "qr4-b3": ("fpr", "recall", "threshold"),
    "qr5": ("latency_p50_ms", "latency_p95_ms", "bank_rows", "bank_bytes", "bank_build_s"),
    "qr6": ("auroc", "fpr", "recall", "threshold"),
    "baselines": ("auroc", "fpr", "recall", "threshold", "balanced_accuracy"),
    "p3": ("fpr", "recall", "threshold"),
    "a1-layers": ("auroc", "fpr", "recall", "threshold", "balanced_accuracy", *BANK_KEYS, *LAYER_KEYS),
    "a2-coreset": ("auroc", "fpr", "recall", "threshold", "balanced_accuracy", *BANK_KEYS),
    "a4-b1-family": ("auroc", "fpr", "recall", "threshold", "balanced_accuracy", *BANK_KEYS),
    COMPARATORS: ("auroc", "fpr", "recall", "threshold", "balanced_accuracy", *secondary_metrics.KEYS),
}


class RealExperimentNotAuthorized(PermissionError):
    """Raised for any dataset other than synthetic: real benchmark runs are not authorized."""


class ComparisonNotAuthorized(PermissionError):
    """Raised for a RUN record of a real external method, or of any trained one: only the interface exists."""


def require_synthetic(dataset: str) -> str:
    if dataset != SYNTHETIC:
        raise RealExperimentNotAuthorized(
            f"dataset {dataset!r}: real benchmark experiments are not authorized; only {SYNTHETIC!r} runs")
    return dataset


def _int(value):
    """numpy integers -> int; bools are passed through so that validate() refuses them."""
    return value if isinstance(value, bool) else int(value)


def record(qr, method, family, level, seed, draw, n_correction, n_calibration, metrics=None,
           status="RUN", reason="", dataset=SYNTHETIC, *, coreset_percentage=None, b1_families=None, layers=None,
           split_sha256=None, threshold_rule=None, undefined_metrics=None, comparator=None) -> dict:
    out = {"schema_version": SCHEMA_VERSION, "qr": qr, "dataset": dataset, "method": method, "family": family,
           "level": _int(level), "seed": _int(seed), "draw": _int(draw), "n_correction": _int(n_correction),
           "n_calibration": _int(n_calibration), "status": status, "reason": reason, "metrics": metrics or {},
           "evidence": SYNTHETIC_EVIDENCE if dataset == SYNTHETIC else "real data"}
    if coreset_percentage is not None:
        out["coreset_percentage"] = float(coreset_percentage)
    if b1_families is not None:
        out["b1_families"] = list(b1_families)
    if layers is not None:
        out["layers"] = list(layers)
    if split_sha256 is not None:
        out["split_sha256"] = split_sha256
    if threshold_rule is not None:
        out["threshold_rule"] = threshold_rule
    if undefined_metrics is not None:
        out["undefined_metrics"] = dict(undefined_metrics)
    if comparator is not None:
        out["comparator"] = dict(comparator)
    validate(out)
    return out


def _validate_ablation(rec: dict) -> None:
    """Ablation factors: types, no bank scored on a family it contains (P13), and the equal-budget rule."""
    for key, kind in OPTIONAL.items():
        if key not in rec:
            if key in ABLATIONS.get(rec["qr"], ()):
                raise ValueError(f"{rec['qr']} record misses {key}")
        elif not isinstance(rec[key], kind):
            raise ValueError(f"{key} must be {kind.__name__}")
    percentage, families = rec.get("coreset_percentage"), rec.get("b1_families")
    if percentage is not None and not 0 < percentage < 1:
        raise ValueError("coreset_percentage must be in (0, 1)")
    if families is not None:
        if len(set(families)) != len(families) or not set(families) <= set(LIGHTING_FAMILIES):
            raise ValueError(f"b1_families must be distinct names from {LIGHTING_FAMILIES}")
        if bool(families) != ("B1" in rec["method"].split("+")):
            raise ValueError("b1_families must be empty exactly for a method without B1")
        if rec["status"] == "RUN" and rec["family"] in families:
            raise ValueError(f"the bank contains the tested family {rec['family']!r} (protocol P13): must be NOT RUN")
    if rec["qr"] in ABLATIONS and rec["status"] == "RUN":
        m = rec["metrics"]
        # Layer ablation: the same number of vectors in every setting, counted on the reference setting.
        base = m["bank_reference_patches"] if rec["qr"] == "a1-layers" else m["bank_source_patches"]
        if m["bank_rows"] != int(base * percentage):
            raise ValueError(f"bank_rows {m['bank_rows']} is not int({base} x {percentage})")


def _validate_secondary(rec: dict) -> None:
    """Secondary metrics (P10): all or none, in [0, 1] or None with a reason, and the rule of the F1 threshold."""
    keys = secondary_metrics.KEYS
    present = [k for k in keys if k in rec["metrics"]]
    fields = [k for k in ("threshold_rule", "undefined_metrics") if k in rec]
    if not present and not fields:
        return
    if len(present) != len(keys) or len(fields) != 2:
        raise ValueError(f"secondary metrics need {keys}, threshold_rule and undefined_metrics together")
    if rec["threshold_rule"] not in secondary_metrics.THRESHOLD_RULES:
        raise ValueError(f"unknown threshold_rule {rec['threshold_rule']!r}")
    undefined = rec["undefined_metrics"]
    if set(undefined) != {k for k in keys if rec["metrics"][k] is None} or not all(
            isinstance(v, str) and v for v in undefined.values()):
        raise ValueError("undefined_metrics must give a reason for exactly the secondary metrics that are None")
    for k in keys:
        v = rec["metrics"][k]
        if v is not None and (not isinstance(v, float) or not 0 <= v <= 1):
            raise ValueError(f"{k} must be a number in [0, 1] or None")


def check_fields(block: dict, fields: dict, name: str) -> None:
    """Exactly these fields, each of its type."""
    if not isinstance(block, dict) or set(block) != set(fields):
        raise ValueError(f"{name} must have exactly the fields {sorted(fields)}")
    for key, kind in fields.items():
        if not isinstance(block[key], kind) or (kind is not bool and isinstance(block[key], bool)):
            raise ValueError(f"{name}: {key} must be {kind.__name__}")


def check_declared(block: dict) -> None:
    """Values of the fields that the external method declares about itself."""
    for key in ("name", "backbone", "source", "revision", "license"):
        if not block[key].strip():
            raise ValueError(f"comparator: {key} is empty")
    for key in ("config_sha256", "weights_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", block[key]) and (key, block[key], block["trained"]) != ("weights_sha256", "", False):
            raise ValueError(f"comparator: {key} must be a SHA-256 (empty only for the weights of an untrained method)")
    if block["test_time"] not in TEST_TIME:
        raise ValueError(f"comparator: test_time must be one of {TEST_TIME}; adapting on the test set is a leak")
    seen = block["augmentation_families"]
    if not all(isinstance(f, str) for f in seen) or len(set(seen)) != len(seen) or not set(seen) <= set(LIGHTING_FAMILIES):
        raise ValueError(f"comparator: augmentation_families must be distinct names from {LIGHTING_FAMILIES}")
    if not all(isinstance(d, str) and d.strip() for d in block["differences"]):
        raise ValueError("comparator: differences must be non-empty sentences")


def require_interface_check(role: str, trained: bool) -> None:
    if role not in COMPARATOR_ROLES:
        raise ValueError(f"comparator role must be one of {COMPARATOR_ROLES}")
    if role != INTERFACE_CHECK or trained:
        raise ComparisonNotAuthorized(
            f"role {role}, trained={trained}: no external method may be trained or compared; only an untrained "
            f"{INTERFACE_CHECK!r} can be RUN")


def _validate_comparator(rec: dict) -> None:
    """External methods: full provenance if RUN, name and role only if NOT RUN, never mixed with PatchCore fields."""
    if (rec["qr"] == COMPARATORS) != ("comparator" in rec) or (rec["qr"] == COMPARATORS) != rec["method"].startswith(EXTERNAL):
        raise ValueError(f"qr {COMPARATORS!r}, a method named {EXTERNAL}... and a comparator block go together")
    if "comparator" not in rec:
        return
    block = rec["comparator"]
    check_fields(block, COMPARATOR_FIELDS if rec["status"] == "RUN" else COMPARATOR_PLANNED, "comparator")
    if not re.fullmatch("[A-Za-z0-9._-]+", block["name"]) or block["role"] not in COMPARATOR_ROLES:
        raise ValueError("comparator: invalid name or role")
    b3 = rec["n_calibration"] > 0
    if rec["method"] != EXTERNAL + block["name"] + ("+B3" if b3 else ""):
        raise ValueError("the method must be ext:<name>, with +B3 exactly when there are calibration images")
    if set(FACTORS) & set(rec):
        raise ValueError("an external method has no PatchCore bank factor")
    if rec["status"] != "RUN":
        return
    require_interface_check(block["role"], block["trained"])
    check_declared(block)
    for key in ("request_sha256", "export_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", block[key]):
            raise ValueError(f"comparator: {key} must be a SHA-256")
    if not 0 < block["alpha"] < 1 or block["training_images"] < 0:
        raise ValueError("comparator: alpha must be in (0, 1) and training_images >= 0")
    if block["tested_family_seen"] != (rec["family"] in block["augmentation_families"]):
        raise ValueError("comparator: tested_family_seen contradicts augmentation_families")
    if "split_sha256" not in rec or rec.get("threshold_rule") != ("target-conformal" if b3 else "source-conformal"):
        raise ValueError("an external record needs its split_sha256 and the conformal threshold of its groups")


def validate(rec: dict) -> dict:
    missing = set(REQUIRED) - set(rec)
    extra = set(rec) - set(REQUIRED) - set(OPTIONAL)
    if missing or extra:
        raise ValueError(f"record keys: missing {sorted(missing)}, unexpected {sorted(extra)}")
    for key, kind in REQUIRED.items():
        if not isinstance(rec[key], kind) or (kind is int and isinstance(rec[key], bool)):
            raise ValueError(f"{key} must be {kind.__name__}")
    if rec["schema_version"] != SCHEMA_VERSION:
        raise ValueError("unknown schema version")
    require_synthetic(rec["dataset"])
    if rec["evidence"] != SYNTHETIC_EVIDENCE:
        raise ValueError("synthetic records must carry the synthetic-evidence label")
    if rec["status"] not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    if rec["status"] == "NOT RUN":
        if not rec["reason"]:
            raise ValueError("a NOT RUN record needs its reason")
        if rec["metrics"]:
            raise ValueError("a NOT RUN record has no metrics")
    else:
        expected = METRIC_KEYS.get(rec["qr"])
        if expected is None:
            raise ValueError(f"unknown qr {rec['qr']!r}")
        absent = [k for k in expected if k not in rec["metrics"]]
        if absent:
            raise ValueError(f"{rec['qr']} record misses metrics {absent}")
        for k, v in rec["metrics"].items():
            if isinstance(v, float) and math.isinf(v):
                raise ValueError(f"metric {k} is infinite")
    _validate_ablation(rec)
    _validate_secondary(rec)
    _validate_comparator(rec)
    return rec


def write_jsonl(path, records) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(validate(r), sort_keys=True) + "\n")
    tmp.replace(path)
    return path


def read_jsonl(path) -> list[dict]:
    return [validate(json.loads(line)) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]
