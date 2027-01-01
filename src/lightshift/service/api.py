"""LightShift inspection API v2 (docs/chunk07.md, "The API" and "Rules for /calibrate").

POST /predict    image + product + lighting -> for vanilla PatchCore and for LightShift (B2 + B3):
                 score, threshold, p_value, decision, calibration_id, heat map (indicative)
POST /calibrate  checked normal target images -> automatic disjoint B2 / B3 split, refusal below the
                 conformal minimum, human confirmation, token, new immutable versioned record, activation
GET  /health     model, bank, store and active calibrations
GET  /metrics    system metrics and score drift (no labels in production, so no AUROC)
plus /calibrations, /history, /drift, /conditions and, for the mock model only, /demo/* and
/evaluation/synthetic. Endpoints that run the model are plain ``def`` (FastAPI thread pool).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import io
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from lightshift import conformal, shifts
from lightshift.methods import alignment as b2
from lightshift.methods import threshold as b3
from lightshift.methods import toy
from lightshift.paths import ROOT_DIR
from lightshift.service import monitoring
from lightshift.service.models import ModelUnavailable, load_model, source_p_value
from lightshift.service.store import CalibrationStore, StoreError, check_name

HEATMAP_NOTE = "Indicative only: the conformal guarantee (B3) covers the image-level decision, not the heat map."
GUARANTEE = ("B3 (conformal): E[FPR] <= alpha on average over calibration draws, if future normal images are "
             "exchangeable with the calibration images; no guarantee for one calibration set or under further drift.")


PROTOCOL_ALPHA = 0.10     # frozen protocol P1; tests check it equals configs/protocol_v2.2.toml (the image has no configs/)
DEMO_ALLOCATION = ("DEMONSTRATION default n_calibration = max(minimum, ceil(n/2)), mock model only; "
                   "not a scientific setting")


@dataclass
class Settings:
    store_dir: Path
    api_token: str | None = None
    model_kind: str = "toy"
    alpha: float = 0.10                   # protocol P1
    allowed_alphas: tuple = (0.10,)       # a calibrator may not choose another alpha unless the server allows it
    default_b2_variant: str = "b2a"
    b2c_shrinkage: float = 0.1            # DEMO value only; the real value is selected on VisA (docs/AUDIT.md W14)
    b2c_shrinkage_status: str = "demo"    # "demo" | "frozen": a non-mock model refuses B2c while it is "demo"
    b2c_shrinkage_decision: str | None = None   # reference of the approved, frozen lambda decision (required if frozen)
    # Frozen QR3/P3 allocation {n_total: n_correction}. None = not frozen yet (docs/DECISIONS_PENDING.md
    # D-API-alloc): the mock model then uses the DEMONSTRATION default, and a non-mock model requires an
    # explicit n_correction, so the demo default can never become a scientific setting by accident.
    frozen_allocation: dict | None = None
    frozen_allocation_decision: str | None = None   # reference of the approved allocation decision (required)
    max_image_b64_chars: int = 8_000_000
    max_image_pixels: int = 12_000_000
    max_calibration_images: int = 200
    log_level: str = "INFO"
    static_dir: Path = field(default_factory=lambda: ROOT_DIR / "app" / "static" / "v2")

    def __post_init__(self):
        """Refuse settings that would turn a pending scientific decision into a silent default."""
        if abs(self.alpha - PROTOCOL_ALPHA) > 1e-12 or tuple(self.allowed_alphas) != (PROTOCOL_ALPHA,):
            raise ValueError(f"alpha is fixed at the protocol value {PROTOCOL_ALPHA} (docs/DECISIONS_PENDING.md D-alpha)")
        if self.b2c_shrinkage_status not in ("demo", "frozen"):
            raise ValueError("b2c_shrinkage_status must be 'demo' or 'frozen'")
        if self.b2c_shrinkage_status == "frozen" and not (self.b2c_shrinkage_decision or "").strip():
            raise ValueError("a frozen b2c shrinkage needs b2c_shrinkage_decision (reference of the approved decision)")
        if self.b2c_shrinkage_status == "demo" and self.b2c_shrinkage_decision:
            raise ValueError("b2c_shrinkage_decision given while the shrinkage is still 'demo'")
        if self.frozen_allocation is None:
            if self.frozen_allocation_decision:
                raise ValueError("frozen_allocation_decision given without a frozen_allocation")
            return
        if not (self.frozen_allocation_decision or "").strip():
            raise ValueError("frozen_allocation needs frozen_allocation_decision (reference of the approved decision)")
        minimum = conformal.min_calibration_size(PROTOCOL_ALPHA)
        for n, n_corr in self.frozen_allocation.items():
            if type(n) is not int or type(n_corr) is not int or n_corr < 1 or n - n_corr < minimum:
                raise ValueError(f"invalid frozen allocation {n}: {n_corr} (integers, n_correction >= 1, "
                                 f"n_calibration >= {minimum})")

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(store_dir=Path(os.environ.get("LIGHTSHIFT_STORE_DIR", ROOT_DIR / "outputs" / "service_store")),
                   api_token=os.environ.get("LIGHTSHIFT_API_TOKEN") or None,
                   model_kind=os.environ.get("LIGHTSHIFT_MODEL", "toy"),
                   log_level=os.environ.get("LIGHTSHIFT_LOG_LEVEL", "INFO"))


class PredictRequest(BaseModel):
    image: str
    product: str
    lighting: str
    calibration_id: str | None = None


class CalibrateRequest(BaseModel):
    product: str
    lighting: str
    images: list[str]
    alpha: float | None = None
    b2_variant: str | None = None
    n_correction: int | None = None
    confirmed_normal: bool = False
    operator: str = ""
    activate: bool = True


class ActivateRequest(BaseModel):
    operator: str


def _png_b64(image: Image.Image) -> str:
    out = io.BytesIO()
    image.save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode()


def heatmap(image: Image.Image, patch_map: np.ndarray, scale: float, size: int = 224) -> str:
    """Overlay of a patch-score grid on the image, on a colour scale shared by both methods."""
    grid = np.asarray(patch_map, dtype=np.float32)
    up = np.asarray(Image.fromarray(grid).resize((size, size), Image.Resampling.BILINEAR))
    intensity = np.clip(up / max(scale, 1e-12), 0, 1)
    base = np.asarray(image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)).astype(float)
    a = (intensity**2 * 0.8)[..., None]
    blended = np.uint8(base * (1 - a) + np.array([255, 92, 42]) * a)
    return "data:image/png;base64," + _png_b64(Image.fromarray(blended))


def parse_lighting(label: str):
    """'reference' or '<family>-<level>' for the protocol's synthetic conditions; None otherwise."""
    if label == "reference":
        return "reference", 0
    family, _, level = label.rpartition("-")
    if family in shifts.PARAMETERS and level.isdigit() and int(level) in shifts.LEVELS:
        return family, int(level)
    return None


def create_app(settings: Settings | None = None, model=None) -> FastAPI:
    settings = settings or Settings.from_env()
    store = CalibrationStore(settings.store_dir)
    metrics = monitoring.Metrics()
    monitoring.configure_logging(settings.log_level)
    app = FastAPI(title="LightShift inspection API v2", version="2.0.0-dev")
    app.state.settings, app.state.store, app.state.metrics = settings, store, metrics
    alignments: dict = {}
    eval_cache: dict = {}
    loaded: dict = {} if model is None else {"model": model}
    # Building a bank seeds and uses the process-wide random state: two builds at the same time would mix
    # their draws and give different banks. Parallel first requests therefore wait for a single build.
    build_lock = threading.Lock()

    def engine():
        if "model" not in loaded:
            with build_lock:
                if "model" not in loaded:
                    loaded["model"] = load_model(settings.model_kind, settings.alpha)
        return loaded["model"]

    def get_engine():
        try:
            return engine()
        except ModelUnavailable as error:
            raise HTTPException(503, str(error)) from error

    @app.middleware("http")
    async def observe(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Worker-Pid"] = str(os.getpid())      # lets the multi-worker smoke test attribute answers
        route = getattr(request.scope.get("route"), "path", request.url.path)
        elapsed = time.perf_counter() - t0
        metrics.observe(f"{request.method} {route}", response.status_code, elapsed)
        monitoring.log("request", method=request.method, route=route, status=response.status_code,
                       ms=round(elapsed * 1000, 2))
        return response

    # ------------------------------------------------------------ helpers
    def decode(value: str) -> Image.Image:
        if value.startswith("data:"):
            value = value.split(",", 1)[-1]
        if len(value) > settings.max_image_b64_chars:
            raise HTTPException(413, "image too large")
        try:
            raw = base64.b64decode(value, validate=True)
            with Image.open(io.BytesIO(raw)) as im:
                if im.width * im.height > settings.max_image_pixels:
                    raise HTTPException(413, "image has too many pixels")
                return im.convert("RGB")
        except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError) as error:
            raise HTTPException(422, "unreadable PNG or JPEG image (base64)") from error

    def names(product: str, lighting: str):
        try:
            check_name(product, "product")
            check_name(lighting, "lighting")
        except StoreError as error:
            raise HTTPException(422, str(error)) from error
        m = get_engine()
        if product != m.product:
            raise HTTPException(404, f"unknown product {product!r}; this model serves {m.product!r}")
        return m

    def require_token(token: str | None):
        if not settings.api_token:
            raise HTTPException(403, "calibration is disabled: set LIGHTSHIFT_API_TOKEN on the server")
        if not token or not hmac.compare_digest(token.encode(), settings.api_token.encode()):
            raise HTTPException(403, "invalid or missing X-API-Token")

    def load_alignment(m, cal_id: str):
        if cal_id not in alignments:
            record, arrays = store.get(cal_id)
            target = None
            if "target_mean" in arrays:
                target = b2.ChannelStatistics(arrays["target_mean"], arrays["target_std"],
                                              int(arrays["target_n_patches"]), tuple(record["correction_image_sha256"]),
                                              arrays["target_covariance"] if "target_covariance" in arrays else None)
            alignments[cal_id] = b2.restore(record["b2_variant"], m.source_stats, target, record.get("b2c_shrinkage"))
        return alignments[cal_id]

    def summary(record: dict, active_id: str | None = None) -> dict:
        keys = ("calibration_id", "created_at", "product", "lighting", "alpha", "n_total", "n_correction",
                "n_calibration", "b2_variant", "k", "threshold", "expected_fpr", "fpr_draw_p05", "fpr_draw_p95",
                "tolerance_threshold", "bank_version", "model_version", "operator", "allocation_rule",
                "b2c_shrinkage", "b2c_shrinkage_status")
        out = {k: record.get(k) for k in keys}
        out["active"] = record["calibration_id"] == active_id
        return out

    # ------------------------------------------------------------ pages
    if settings.static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=settings.static_dir), name="static")

    @app.get("/", include_in_schema=False)
    def home():
        index = settings.static_dir / "index.html"
        if not index.is_file():
            raise HTTPException(404, "frontend not installed")
        return FileResponse(index)

    # ------------------------------------------------------------ system
    @app.get("/health")
    def health():
        try:
            m = engine()
        except ModelUnavailable as error:
            return JSONResponse({"status": "unavailable", "model": None, "reason": str(error)}, status_code=503)
        active = store.active_all()
        warnings = []
        if not active:
            warnings.append("no active calibration: LightShift decisions are unavailable until POST /calibrate")
        if m.is_mock:
            warnings.append("mock model on synthetic textures: scores say nothing about real inspection")
        writable = store.writable()
        if not writable:
            warnings.append("calibration store is not writable")
        status = "ok" if active and writable else "degraded"
        return {"status": status, "model": m.describe(), "bank_loaded": m.detector.bank is not None,
                "store": {"writable": writable}, "active_calibrations": active, "warnings": warnings}

    @app.get("/metrics")
    def system_metrics():
        snap = metrics.snapshot()
        drift = {}
        for key, entry in store.active_all().items():
            record, _ = store.get(entry["calibration_id"])
            recent = [r["adapted"]["score"] for r in store.predictions(500, calibration_id=entry["calibration_id"])]
            drift[key] = {"calibration_id": entry["calibration_id"], **b3.drift_alarm(record["scores"], recent)}
        snap["score_drift"] = drift
        snap["predictions_logged"] = len(store.predictions(10**9))
        snap["calibrations"] = len(store.list())
        return snap

    @app.get("/conditions")
    def conditions():
        labels = ["reference"] + [f"{f}-{lvl}" for f, lvl in shifts.conditions(include_reference=False)]
        limits = [f"{f}-{lvl}" for f in shifts.LIMIT_FAMILIES for lvl in shifts.LEVELS]
        return {"lighting_labels": labels, "limit_labels": limits, "families": list(shifts.LIGHTING_FAMILIES),
                "levels": list(shifts.LEVELS), "parameters": {f: {str(k): v for k, v in p.items()}
                                                             for f, p in shifts.PARAMETERS.items()},
                "note": "Labels name the lighting of a calibration. On the demo they also select a synthetic shift."}

    # ------------------------------------------------------------ calibration
    @app.post("/calibrate", status_code=201)
    def calibrate(req: CalibrateRequest, x_api_token: str | None = Header(default=None)):
        require_token(x_api_token)
        m = names(req.product, req.lighting)
        if not req.confirmed_normal:
            raise HTTPException(422, "a person must confirm that every calibration image is normal (confirmed_normal)")
        if not req.operator.strip():
            raise HTTPException(422, "operator is required (who checked the images)")
        alpha = settings.alpha if req.alpha is None else req.alpha
        if not any(abs(alpha - a) < 1e-12 for a in settings.allowed_alphas):
            raise HTTPException(422, f"alpha must be one of {list(settings.allowed_alphas)} (server configuration)")
        variant = req.b2_variant or settings.default_b2_variant
        if variant not in b2.VARIANTS:
            raise HTTPException(422, f"b2_variant must be one of {list(b2.VARIANTS)}")
        if len(req.images) > settings.max_calibration_images:
            raise HTTPException(413, f"at most {settings.max_calibration_images} images")
        minimum = conformal.min_calibration_size(alpha)
        n = len(req.images)
        needs_target = variant in ("b2a", "b2c")
        if variant == "b2c" and not m.is_mock and settings.b2c_shrinkage_status != "frozen":
            raise HTTPException(422, "b2c shrinkage is a demonstration value (not selected on VisA): refused for a "
                                     "non-mock model (docs/DECISIONS_PENDING.md D-B2c)")
        if needs_target:
            if req.n_correction is not None:
                n_corr, rule = req.n_correction, "explicit n_correction in the request"
            elif settings.frozen_allocation is not None and n in settings.frozen_allocation:
                n_corr = settings.frozen_allocation[n]
                rule = f"frozen study allocation ({settings.frozen_allocation_decision})"
            elif m.is_mock:
                n_corr = n - max(minimum, n - n // 2)
                rule = DEMO_ALLOCATION
            else:
                raise HTTPException(422, "no frozen QR3/P3 allocation is configured for this number of images: pass "
                                         "n_correction explicitly (docs/DECISIONS_PENDING.md D-API-alloc)")
            if n_corr < 1:
                raise HTTPException(422, {"message": f"{variant} needs at least one correction image besides the "
                                          f"{minimum} calibration images", "minimum_images": minimum + 1, "received": n})
        else:
            if req.n_correction not in (None, 0):
                raise HTTPException(422, f"{variant} uses no correction images: n_correction must be 0")
            n_corr, rule = 0, f"{variant} uses no correction images"
        n_cal = n - n_corr
        if n_corr < 0 or n_cal < minimum:
            raise HTTPException(422, {"message": f"too few calibration images at alpha = {alpha}",
                                      "minimum_calibration_images": minimum, "n_calibration": n_cal,
                                      "minimum_images": minimum + (1 if needs_target else 0)})
        images = [decode(v) for v in req.images]
        shas = [toy.image_sha256(im) for im in images]
        if len(set(shas)) != n:
            raise HTTPException(422, "calibration images must be distinct")
        reused = set(shas) & m.reserved_image_sha256
        if reused:
            raise HTTPException(409, f"{len(reused)} image(s) were used to build the model (bank or source threshold)")
        seed = int(hashlib.sha256("".join(sorted(shas)).encode()).hexdigest()[:16], 16)
        order = np.random.default_rng(seed).permutation(n)
        corr, cal = order[:n_corr], order[n_corr:]
        t0 = time.perf_counter()
        feats = [m.features(im) for im in images]
        if needs_target:
            alignment = b2.make_alignment(variant, settings.b2c_shrinkage if variant == "b2c" else None)
            alignment.fit(m.source_stats, [feats[i][0] for i in corr], [shas[i] for i in corr])
        else:
            alignment = b2.make_alignment(variant).fit(m.source_stats)
        scores = [m.score(feats[i][0], feats[i][1], alignment)[0] for i in cal]
        result = b3.calibrate(scores, [shas[i] for i in cal], alpha, correction_ids=[shas[i] for i in corr],
                              bank_ids=m.reserved_image_sha256)
        monitor = b2.estimate_statistics([f for f, _ in feats], shas)
        elapsed = (time.perf_counter() - t0) * 1000
        record = {"product": req.product, "lighting": req.lighting, "alpha": alpha, "n_total": n,
                  "n_correction": int(n_corr), "n_calibration": int(n_cal), "b2_variant": variant,
                  "b2c_shrinkage": settings.b2c_shrinkage if variant == "b2c" else None,
                  "b2c_shrinkage_status": settings.b2c_shrinkage_status if variant == "b2c" else None,
                  "b2c_shrinkage_decision": settings.b2c_shrinkage_decision if variant == "b2c" else None,
                  "allocation_rule": rule,
                  "k": result.k, "threshold": result.threshold, "scores": list(result.scores),
                  "expected_fpr": result.expected_fpr, "fpr_draw_p05": result.fpr_p05, "fpr_draw_p95": result.fpr_p95,
                  "tolerance_threshold": result.tolerance_threshold, "tolerance_delta": result.tolerance_delta,
                  "calibration_image_sha256": list(result.image_ids),
                  "correction_image_sha256": [shas[i] for i in corr], "split_seed": str(seed),
                  "bank_version": m.bank_version, "model_version": m.version, "model_mock": m.is_mock,
                  "operator": req.operator.strip(), "confirmed_normal": True, "guarantee": GUARANTEE,
                  "assumptions": list(b3.EXCHANGEABILITY_ASSUMPTIONS), "calibration_ms": elapsed}
        arrays = {"monitor_mean": monitor.mean, "monitor_std": monitor.std}
        if alignment.target is not None:
            arrays.update(target_mean=alignment.target.mean, target_std=alignment.target.std,
                          target_n_patches=np.array(alignment.target.n_patches))
            if alignment.target.covariance is not None:
                arrays["target_covariance"] = alignment.target.covariance
        cal_id = store.create(record, arrays)
        if req.activate:
            store.activate(cal_id, req.operator.strip())
        monitoring.log("calibration_created", calibration_id=cal_id, product=req.product, lighting=req.lighting,
                       n=n, variant=variant, activated=req.activate)
        rec, _ = store.get(cal_id)
        return summary(rec, store.active(req.product, req.lighting))

    @app.get("/calibrations")
    def calibrations(product: str | None = None, lighting: str | None = None):
        out = []
        for r in store.list(product, lighting):
            out.append(summary(r, store.active(r["product"], r["lighting"])))
        return {"calibrations": out[::-1]}

    @app.get("/calibrations/{cal_id}")
    def calibration(cal_id: str):
        try:
            record, _ = store.get(cal_id)
        except KeyError as error:
            raise HTTPException(404, "unknown calibration") from error
        return record

    @app.post("/calibrations/{cal_id}/activate")
    def activate(cal_id: str, req: ActivateRequest, x_api_token: str | None = Header(default=None)):
        require_token(x_api_token)
        if not req.operator.strip():
            raise HTTPException(422, "operator is required")
        try:
            return store.activate(cal_id, req.operator.strip())
        except KeyError as error:
            raise HTTPException(404, "unknown calibration") from error

    # ------------------------------------------------------------ prediction
    @app.post("/predict")
    def predict(req: PredictRequest):
        m = names(req.product, req.lighting)
        image = decode(req.image)
        t0 = time.perf_counter()
        feats, grid = m.features(image)
        v_score, v_map = m.score(feats, grid, b2.NoAlignment())
        labels = m.labels
        vanilla = {"method": labels["baseline"], "score": v_score, "threshold": m.source_threshold,
                   "p_value": source_p_value(m, v_score), "decision": "defect" if v_score > m.source_threshold else "normal",
                   "calibration_id": None}
        cal_id = req.calibration_id or store.active(req.product, req.lighting)
        lightshift, reason, l_map = None, None, None
        if cal_id:
            try:
                record, _ = store.get(cal_id)
            except KeyError as error:
                raise HTTPException(404, "unknown calibration_id") from error
            if (record["product"], record["lighting"]) != (req.product, req.lighting):
                raise HTTPException(422, "calibration_id belongs to another product or lighting")
            if record["bank_version"] != m.bank_version:
                raise HTTPException(409, "calibration was made with another bank version")
            l_score, l_map = m.score(feats, grid, load_alignment(m, cal_id))
            lightshift = {"method": labels["adapted"].format(variant=record["b2_variant"]), "score": l_score,
                          "threshold": record["threshold"], "p_value": conformal.p_value(l_score, record["scores"]),
                          "decision": "defect" if l_score > record["threshold"] else "normal",
                          "calibration_id": cal_id, "b2_variant": record["b2_variant"], "alpha": record["alpha"]}
        else:
            reason = f"no active calibration for {req.product}/{req.lighting}: POST /calibrate first"
        latency = (time.perf_counter() - t0) * 1000
        scale = max(float(v_map.max()), float(l_map.max()) if l_map is not None else 0.0)
        seen = m.view(image)            # WRN50 sees a centred crop: the map must be drawn on that crop
        vanilla["heatmap"] = heatmap(seen, v_map, scale)
        if lightshift:
            lightshift["heatmap"] = heatmap(seen, l_map, scale)
        entry = {"product": req.product, "lighting": req.lighting, "image_sha256": toy.image_sha256(image),
                 "model_version": m.version, "mock_model": m.is_mock,
                 "baseline": {k: vanilla[k] for k in ("score", "threshold", "decision")},
                 "adapted": None if not lightshift else {k: lightshift[k] for k in
                                                            ("score", "threshold", "decision", "calibration_id")},
                 "latency_ms": latency}
        pid = store.log_prediction(entry)
        return {"prediction_id": pid, "product": req.product, "lighting": req.lighting, "model_version": m.version,
                "bank_version": m.bank_version, "baseline": vanilla, "adapted": lightshift,
                "adapted_unavailable_reason": reason, "heatmap_note": HEATMAP_NOTE, "latency_ms": latency,
                "mock_model": m.is_mock, "model_notice": labels["notice"],
                "model": {"name": m.name, "version": m.version, "mock": m.is_mock}}

    @app.get("/history")
    def history(limit: int = Query(50, ge=1, le=1000), product: str | None = None, lighting: str | None = None):
        return {"predictions": store.predictions(limit, product, lighting)}

    @app.get("/drift")
    def drift(product: str, lighting: str, calibration_id: str | None = None):
        m = names(product, lighting)
        cal_id = calibration_id or store.active(product, lighting)
        if not cal_id:
            raise HTTPException(404, "no calibration for this product and lighting")
        try:
            record, arrays = store.get(cal_id)
        except KeyError as error:
            raise HTTPException(404, "unknown calibration") from error
        mu_t, mu_s, sd_s = arrays["monitor_mean"], m.source_stats.mean, m.source_stats.std
        keep = sd_s > b2.EPS
        per_channel = np.where(keep, np.abs(mu_t - mu_s) / np.where(keep, sd_s, 1.0), np.nan)
        recent = store.predictions(500, product, lighting, calibration_id=cal_id)
        return {"calibration_id": cal_id, "lighting": lighting,
                "feature_drift": {"definition": "|mu_target - mu_source| / sigma_source per channel (target = all "
                                                "calibration images, raw features)",
                                  "per_channel": [None if math.isnan(v) else float(v) for v in per_channel],
                                  "mean": float(np.nanmean(per_channel)), "dropped_channels": int((~keep).sum())},
                "score_drift": b3.drift_alarm(record["scores"], [r["adapted"]["score"] for r in recent]),
                "calibration_scores": record["scores"], "threshold": record["threshold"],
                "recent_scores": [r["adapted"]["score"] for r in recent][::-1],
                "source_calibration_scores": list(m.source_calibration_scores),
                "source_threshold": m.source_threshold}

    # ------------------------------------------------------------ demo (mock model only)
    def require_mock():
        m = get_engine()
        if not m.is_mock:
            raise HTTPException(404, "demo endpoints exist only for the mock model")
        return m

    def demo_lighting(label: str):
        parsed = parse_lighting(label)
        if parsed is None:
            raise HTTPException(422, "demo lighting must be 'reference' or '<family>-<level>' (see /conditions)")
        return parsed

    def shifted(image, family, level):
        return image if family == "reference" else shifts.apply_shift(image, family, level)

    @app.get("/demo/sample")
    def demo_sample(lighting: str = "reference", defect: bool = False, index: int = Query(0, ge=0, le=9999)):
        require_mock()
        family, level = demo_lighting(lighting)
        _, image, mask = toy.synthetic_set(1, seed=90_000 + 2 * index + int(defect), defective=defect, prefix="demo")[0]
        return {"image": _png_b64(shifted(image, family, level)), "lighting": lighting, "defect": defect,
                "mask": None if mask is None else _png_b64(Image.fromarray(np.uint8(mask) * 255)),
                "note": "synthetic texture (procedural), not a benchmark image"}

    @app.get("/demo/calibration-set")
    def demo_calibration_set(lighting: str = "reference", n: int = Query(20, ge=1, le=100),
                             offset: int = Query(0, ge=0, le=10_000)):
        require_mock()
        family, level = demo_lighting(lighting)
        items = toy.synthetic_set(n + offset, seed=80_000, prefix="cal")[offset:]
        return {"images": [_png_b64(shifted(im, family, level)) for _, im, _ in items], "lighting": lighting,
                "note": "synthetic normal textures, disjoint from the model's bank images"}

    @app.get("/evaluation/synthetic")
    def evaluation(lighting: str = "brightness-2"):
        require_mock()
        family, level = demo_lighting(lighting)
        if lighting not in eval_cache:
            with build_lock:
                if lighting not in eval_cache:
                    from lightshift.study import design, runner, tables
                    cells = [design.Cell("qr3", name, family, level, 10 if name.startswith(("B2a", "B2c")) else 0,
                                         20 if name.endswith("B3") else 0)
                             for name in ("vanilla", "B3", "B2a+B3", "B2b+B3", "B2c+B3")]
                    records = runner.run_cells(cells, seeds=[0], draws=1, alpha=settings.alpha)
                    eval_cache[lighting] = {"lighting": lighting, "banner": tables.BANNER,
                                            "rows": [{"method": r["method"], **r["metrics"]} for r in records]}
        return eval_cache[lighting]

    return app
