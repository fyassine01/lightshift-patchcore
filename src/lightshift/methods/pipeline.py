"""Comparison interface for vanilla PatchCore, B1, B2 (a, b, c), B3, their combinations and optional B4.

Flows (docs/chunk07.md, "Corrected pipeline"):
    OFFLINE      source images -> [B1 augmentation] -> features -> full source statistics -> coreset -> bank
    CALIBRATION  checked target normals -> group 1 -> target statistics (B2)
                                       -> group 2 -> alignment -> kNN scores -> threshold (B3)
    ONLINE       image -> features -> alignment (B2) -> [B4] -> kNN score -> decision

Thresholds:
* with B3: the conformal threshold on target calibration scores, computed AFTER the alignment;
* without B3: the source threshold, the conformal threshold on source-calibration images (reference
  lighting, disjoint from the bank) scored by the same detector. B2a and B2c are fitted for one target
  lighting, so source images are scored without them; B2b needs no target data and is applied to every
  image, source-calibration images included.

Any backbone with the contract ``backbone(image) -> (features [P, D], (h, w))`` can be used:
lightshift.methods.toy.ToyBackbone for synthetic data, PatchCoreBackbone for the authors' WRN50 pipeline.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass

import numpy as np

from lightshift import conformal
from lightshift import patchcore as pc
from lightshift.methods import adapter as b4
from lightshift.methods import alignment as b2
from lightshift.methods import baselines as bl
from lightshift.methods import invariant_bank as b1
from lightshift.methods import threshold as b3

B2_LABELS = {"none": "", "b2a": "B2a", "b2b": "B2b", "b2c": "B2c", "b2m": "B2m"}
# Target-calibrated threshold rules (used when b3=True): B3 conformal (marginal guarantee), B3-tol
# tolerance limit (protocol P19, reported as a separate method), T4 mean + 3 std (no guarantee).
THRESHOLD_RULES = ("conformal", "tolerance", "mean3std")
THRESHOLD_LABELS = {"conformal": "B3", "tolerance": "B3tol", "mean3std": "T4"}


@dataclass(frozen=True)
class MethodSpec:
    b1: bool = False
    b2: str = "none"
    b3: bool = False
    b4: bool = False
    correction: str = "none"            # baseline T1, T2, T3gw, T3hm (lightshift.methods.baselines)
    threshold_rule: str = "conformal"   # with b3=True: B3, B3-tol or T4

    def __post_init__(self):
        if self.b2 not in b2.ALL_VARIANTS:
            raise ValueError(f"unknown B2 variant {self.b2!r}")
        if self.correction not in bl.CORRECTIONS:
            raise ValueError(f"unknown correction {self.correction!r}; expected one of {bl.CORRECTIONS}")
        if self.threshold_rule not in THRESHOLD_RULES:
            raise ValueError(f"unknown threshold rule {self.threshold_rule!r}")
        if self.threshold_rule != "conformal" and not self.b3:
            raise ValueError("a target threshold rule needs b3=True (the target calibration group)")
        if self.correction != "none" and (self.b1 or self.b2 != "none" or self.b4):
            raise ValueError("baselines T1-T3 run on the vanilla source pipeline, without B1, B2 or B4")

    @property
    def name(self) -> str:
        parts = [p for p, on in ((bl.LABELS.get(self.correction, ""), self.correction != "none"), ("B1", self.b1),
                                 (B2_LABELS[self.b2], self.b2 != "none"), ("B4", self.b4),
                                 (THRESHOLD_LABELS[self.threshold_rule], self.b3)) if on]
        return "+".join(parts) if parts else "vanilla"

    @property
    def needs_target_correction(self) -> bool:
        return self.b2 in ("b2a", "b2c", "b2m") or self.correction in bl.TARGET_BANK_CORRECTIONS


def ablation_grid(include_b4: bool = False) -> list[MethodSpec]:
    """Full B1 x B2 x B3 plan: 2 x 4 x 2 = 16 combinations (docs/chunk03.md, QR3); x2 with B4."""
    b4_values = (False, True) if include_b4 else (False,)
    return [MethodSpec(x1, x2, x3, x4) for x1, x2, x3, x4 in
            itertools.product((False, True), b2.VARIANTS, (False, True), b4_values)]


COMPARISON = (
    MethodSpec(), MethodSpec(b1=True), MethodSpec(b2="b2a"), MethodSpec(b2="b2b"), MethodSpec(b2="b2c"),
    MethodSpec(b3=True), MethodSpec(b1=True, b3=True), MethodSpec(b2="b2a", b3=True),
    MethodSpec(b2="b2b", b3=True), MethodSpec(b2="b2c", b3=True),
)
OPTIONAL = (MethodSpec(b4=True), MethodSpec(b2="b2a", b3=True, b4=True))
# Simple baselines (docs/chunk05.md) and the two guarantees of protocol P19, each a separate method.
BASELINES = (
    MethodSpec(correction="t1"), MethodSpec(correction="t1", b3=True),
    MethodSpec(correction="t2"), MethodSpec(correction="t2", b3=True),
    MethodSpec(correction="t3gw"), MethodSpec(correction="t3gw", b3=True),
    MethodSpec(correction="t3hm"), MethodSpec(correction="t3hm", b3=True),
    MethodSpec(b3=True, threshold_rule="mean3std"), MethodSpec(b2="b2a", b3=True, threshold_rule="mean3std"),
    MethodSpec(b3=True, threshold_rule="tolerance"), MethodSpec(b2="b2a", b3=True, threshold_rule="tolerance"),
)
# Exploratory B2 variant (docs/chunk03.md): never in the 16-combination ablation nor in the API.
EXPLORATORY = (MethodSpec(b2="b2m"), MethodSpec(b2="b2m", b3=True))


def method_by_name(name: str, include_optional: bool = True) -> MethodSpec:
    for spec in (*ablation_grid(include_b4=include_optional), *BASELINES, *EXPLORATORY):
        if spec.name == name:
            return spec
    raise ValueError(f"unknown method {name!r}")


class PatchCoreBackbone:
    """Adapter from lightshift.patchcore.PatchCore to the backbone contract (needs the WRN50 weights)."""

    def __init__(self, model: pc.PatchCore):
        self.model = model
        self.transform = pc.image_transform(model.config)
        self.version = f"wrn50-{model.config.weights}-{pc.WEIGHTS_SHA256[:12]}"

    def __call__(self, image):
        features, grid = self.model.embed(self.transform(image.convert("RGB")).unsqueeze(0))
        return features.numpy(), grid


class Detector:
    """One method (MethodSpec) for one product, one source lighting and one target lighting."""

    def __init__(self, backbone, spec: MethodSpec, *, alpha: float, percentage: float, seed: int,
                 shrinkage: float | None = None, test_family: str | None = None, greyscale: bool = False,
                 adapter=None, mixed_weight: float | None = None, t1_budget: str | None = None,
                 t2_mode: str | None = None, b1_families=None, bank_budget: int | None = None):
        if spec.b4 and adapter is None:
            raise ValueError("B4 needs an adapter (lightshift.methods.adapter)")
        if spec.correction == "t1" and t1_budget not in bl.T1_BUDGETS:
            raise ValueError(f"T1 needs an explicit t1_budget in {bl.T1_BUDGETS} (docs/DECISIONS_PENDING.md)")
        if spec.correction == "t2" and t2_mode not in bl.T2_MODES:
            raise ValueError(f"T2 needs an explicit t2_mode in {bl.T2_MODES} (docs/DECISIONS_PENDING.md)")
        if b1_families is not None and not spec.b1:
            raise ValueError("b1_families needs a method with B1")
        # None: the frozen leave-one-family-out rule. A list: ablation, still refused on a family it contains.
        self.b1_families = None if b1_families is None else b1.canonical_families(b1_families)
        self.bank_budget = bank_budget      # None: int(source patches x percentage). A number: layer ablation
        self.backbone, self.spec = backbone, spec
        self.alpha, self.percentage, self.seed = alpha, percentage, seed
        self.test_family, self.greyscale = test_family, greyscale
        self.alignment = b2.make_alignment(spec.b2, shrinkage, mixed_weight=mixed_weight)
        self.adapter = adapter if spec.b4 else b4.IdentityAdapter()
        self.t1_budget, self.t2_mode = t1_budget, t2_mode
        self.bank = None
        self.bank_record = None
        self.source_stats = None
        self.source_ids: tuple = ()
        self.source_threshold = None
        self.source_calibration_scores: tuple = ()
        self.source_calibration_ids: tuple = ()
        self.calibration: b3.ConformalCalibration | bl.SimpleThreshold | None = None
        self.correction_record: bl.TargetBankRecord | None = None
        self._correction_ids: tuple = ()
        self._source_bank = None
        self._source_pool = None
        self._source_calibration_images: list = []
        self.timings: dict = {}

    @property
    def needs_correction_images(self) -> bool:
        """True if the method uses a correction group (B2a, B2c, B2m statistics or the T1/T2 bank)."""
        return self.alignment.needs_target or self.spec.correction in bl.TARGET_BANK_CORRECTIONS

    @property
    def correction_ids(self) -> tuple:
        return self.alignment.target_ids or self._correction_ids

    # ---------------------------------------------------------------- offline
    def fit_source(self, images, image_ids, source_calibration=()):
        """Bank (vanilla or B1, same budget), full source statistics and the source threshold.

        ``source_calibration``: (image_id, image) pairs of reference-lighting normals, disjoint from the bank.
        """
        images = list(images)
        if self.spec.correction in bl.IMAGE_CORRECTIONS:
            # T3: every image the detector sees from now on is corrected before the backbone.
            correct = bl.image_correction(self.spec.correction, images)
            self.backbone = bl.CorrectedBackbone(self.backbone, correct, bl.LABELS[self.spec.correction])
        banks = b1.build_banks(images, image_ids, self.backbone, percentage=self.percentage, seed=self.seed,
                               test_family=self.test_family, greyscale=self.greyscale, with_b1=self.spec.b1,
                               bank_families=self.b1_families, budget=self.bank_budget)
        self.bank, self.bank_record = banks["b1"] if self.spec.b1 else banks["vanilla"]
        self._source_bank = self.bank
        if self.spec.correction == "t2" and self.t2_mode == "vanilla":
            self._source_pool = np.concatenate(banks["source_features"])
        if self.spec.correction in bl.TARGET_BANK_CORRECTIONS:
            self._source_calibration_images = [im for _, im in source_calibration]
        self.source_ids = tuple(map(str, image_ids))
        t0 = time.perf_counter()
        self.source_stats = b2.estimate_statistics(banks["source_features"], self.source_ids,
                                                   covariance=self.spec.b2 == "b2c")
        self.timings["source_statistics_s"] = time.perf_counter() - t0
        self.timings["bank_build_s"] = self.bank_record.build_seconds
        if not self.alignment.needs_target:
            self.alignment.fit(self.source_stats)
        if source_calibration:
            ids = [str(i) for i, _ in source_calibration]
            b3.check_disjoint_ids(ids, bank=self.source_ids)
            scores = [self._score_features(self._source_features(im))[0] for _, im in source_calibration]
            self.source_threshold = conformal.conformal_threshold(scores, self.alpha)
            self.source_calibration_scores = tuple(float(s) for s in scores)
            self.source_calibration_ids = tuple(ids)
        return self

    # ---------------------------------------------------------------- calibration flow
    def adapt(self, images, image_ids):
        """Correction group: target normals that set the alignment (B2a/B2c/B2m) or build the bank (T1/T2).

        Must be empty for methods without a correction group (vanilla, B2b, T3, B3 only).
        """
        if self.source_stats is None:
            raise RuntimeError("fit_source() first")
        images = list(images)
        if self.spec.correction in bl.TARGET_BANK_CORRECTIONS:
            return self._fit_target_bank(images, list(map(str, image_ids)))
        if not self.alignment.needs_target:
            if images:
                raise ValueError(f"{self.spec.name} uses no correction images")
            return self
        b3.check_disjoint_ids(list(map(str, image_ids)), bank=self.source_ids,
                              source_calibration=self.source_calibration_ids)
        t0 = time.perf_counter()
        self.alignment.fit(self.source_stats, [self.backbone(im)[0] for im in images], list(map(str, image_ids)))
        self.timings["b2_fit_s"] = time.perf_counter() - t0
        return self

    def _fit_target_bank(self, images, ids):
        """T1 / T2: the correction group builds the bank; the source threshold is re-scored with it."""
        if not images:
            raise ValueError(f"{self.spec.name} needs target normal images for its bank")
        b3.check_disjoint_ids(ids, bank=self.source_ids, source_calibration=self.source_calibration_ids)
        t0 = time.perf_counter()
        feats = [self.backbone(im)[0] for im in images]
        if self.spec.correction == "t1":
            self.bank = bl.t1_bank(feats, rule=self.t1_budget, vanilla_rows=len(self._source_bank),
                                   percentage=self.percentage, seed=self.seed)
            rule = self.t1_budget
        else:
            self.bank = bl.t2_bank(self._source_bank, self._source_pool, feats, mode=self.t2_mode,
                                   percentage=self.percentage, seed=self.seed)
            rule = self.t2_mode
        seconds = time.perf_counter() - t0
        self.timings["correction_fit_s"] = seconds
        self._correction_ids = tuple(ids)
        self.correction_record = bl.TargetBankRecord(bl.LABELS[self.spec.correction], rule, int(len(self.bank)),
                                                     int(len(self._source_bank)), len(ids),
                                                     int(sum(len(f) for f in feats)), list(ids), seconds)
        if self._source_calibration_images:
            # The source threshold must come from the bank that scores the test images.
            scores = [self._score_features(self._source_features(im))[0] for im in self._source_calibration_images]
            self.source_threshold = conformal.conformal_threshold(scores, self.alpha)
            self.source_calibration_scores = tuple(float(s) for s in scores)
        return self

    def calibrate(self, images, image_ids):
        """Target threshold group (B3, B3-tol or T4): target normals, disjoint from the correction group.

        Scores are computed after the correction (B2 alignment, T1/T2 bank, T3 image correction).
        """
        if not self.spec.b3:
            raise ValueError(f"{self.spec.name} has no target threshold (B3, B3-tol or T4)")
        if self.needs_correction_images and not self.correction_ids:
            raise RuntimeError("adapt() first: the correction must be fitted before threshold scores are computed")
        t0 = time.perf_counter()
        scores = self.score(images)[0]
        ids = list(map(str, image_ids))
        if self.spec.threshold_rule == "mean3std":
            b3.check_disjoint_ids(ids, correction=self.correction_ids, bank=self.source_ids,
                                  source_calibration=self.source_calibration_ids)
            self.calibration = bl.t4_threshold(scores, ids)
        else:
            self.calibration = b3.calibrate(scores, ids, self.alpha, correction_ids=self.correction_ids,
                                            bank_ids=self.source_ids, source_calibration_ids=self.source_calibration_ids)
            if self.spec.threshold_rule == "tolerance" and self.calibration.tolerance_threshold is None:
                raise conformal.InsufficientCalibrationError(len(ids), self.alpha,
                                                             conformal.min_tolerance_size(self.alpha), "tolerance")
        self.timings["b3_calibration_s"] = time.perf_counter() - t0
        return self.calibration

    # ---------------------------------------------------------------- online
    def _source_features(self, image):
        f = self.backbone(image)[0]
        return self.alignment.transform(f) if self.spec.b2 == "b2b" else f

    def _score_features(self, features):
        x = self.adapter.transform(features)
        d, _ = pc.squared_l2_nearest(x, self.bank, 1)
        patch = d[:, 0]
        return float(patch.max()), patch

    def score_image(self, image):
        features, grid = self.backbone(image)
        score, patch = self._score_features(self.alignment.transform(features))
        return score, patch.reshape(grid)

    def score(self, images):
        out = [self.score_image(im) for im in images]
        return np.array([s for s, _ in out]), [m for _, m in out]

    @property
    def threshold(self) -> float:
        if self.spec.b3:
            if self.calibration is None:
                raise RuntimeError("calibrate() first")
            if self.spec.threshold_rule == "tolerance":
                return self.calibration.tolerance_threshold
            return self.calibration.threshold
        if self.source_threshold is None:
            raise RuntimeError("no source threshold: pass source_calibration to fit_source()")
        return self.source_threshold

    def p_value(self, score: float) -> float:
        reference = self.calibration.scores if self.spec.b3 else self.source_calibration_scores
        return conformal.p_value(score, reference)

    def decide(self, scores):
        return conformal.is_defect(scores, self.threshold)

    def record(self) -> dict:
        return {"method": self.spec.name, "spec": self.spec.__dict__, "alpha": self.alpha, "seed": self.seed,
                "percentage": self.percentage, "test_family": self.test_family,
                "bank": self.bank_record.to_dict() if self.bank_record else None,
                "bank_rows": None if self.bank is None else int(len(self.bank)),
                "alignment": self.alignment.record(), "adapter": self.adapter.record(),
                "correction": self.spec.correction, "threshold_rule": self.spec.threshold_rule,
                "correction_record": self.correction_record.to_dict() if self.correction_record else None,
                "source_threshold": self.source_threshold,
                "calibration": self.calibration.record() if self.calibration else None,
                "timings": dict(self.timings)}
