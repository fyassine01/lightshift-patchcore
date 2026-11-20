"""Local bottle inspection API. Custom profiles live for the server session."""
import base64
import hashlib
import io
import json
import threading
import time
from functools import lru_cache
from uuid import uuid4

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from lightshift.detector import Detector
from lightshift.imaging import shift
from lightshift.paths import INSPECTION_HTML, RESULTS_PILOT_DIR, RESULTS_PIXEL_DIR

app = FastAPI(title="LightShift | Inspection de bouteilles")
lock = threading.RLock()
custom = {}
counters = {"predictions": 0, "calibrations": 0}


class Prediction(BaseModel):
    image: str
    factor: float = 1.0
    profile: str = ""


class Calibration(BaseModel):
    alignment: list[str]
    calibration: list[str]


@lru_cache(maxsize=1)
def engine():
    return Detector()


def decode(value):
    if len(value) > 8_000_000:
        raise HTTPException(413, "Image trop volumineuse.")
    try:
        raw = base64.b64decode(value, validate=True)
        with Image.open(io.BytesIO(raw)) as im:
            if im.width * im.height > 12_000_000:
                raise HTTPException(413, "Image trop grande.")
            return im.convert("RGB")
    except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError) as error:
        raise HTTPException(422, "Image PNG ou JPEG illisible.") from error


def fingerprint(image):
    return (image.size, hashlib.sha256(image.tobytes()).digest())


def overlay(image, heat, scale):
    # One common colour scale for both views of an inspection.
    intensity = np.asarray(Image.fromarray(heat).resize((224, 224), Image.Resampling.BILINEAR)) / max(scale, 1e-9)
    gray = np.asarray(image.resize((224, 224), Image.Resampling.BILINEAR)).astype(float)
    a = (np.clip(intensity, 0, 1) ** 2 * 0.8)[:, :, None]
    blended = np.uint8(gray * (1 - a) + np.array([255, 92, 42]) * a)
    out = io.BytesIO()
    Image.fromarray(blended).save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


@app.get("/")
def home():
    return FileResponse(INSPECTION_HTML)


@app.get("/example")
def example():
    record = json.loads((RESULTS_PILOT_DIR / "demo_check.json").read_text(encoding="utf8"))
    with np.load(RESULTS_PIXEL_DIR / "localization_example.npz") as files:
        maps = [files["raw"], files["aligned"]]
    scale = max(float(m.max()) for m in maps)
    for name, m in zip(("reference", "adapted"), maps):
        if abs(float(m.max()) - record[name]["score"]) > 1e-4:
            raise RuntimeError("Example maps and scores disagree")
        record[name]["heatmap"] = overlay(Image.new("RGB", (224, 224), (34, 50, 49)), m, scale)
    return record


@app.get("/health")
def health():
    engine()
    return {"status": "ok", "category": "bottle", "weights": "IMAGENET1K_V1"}


@app.get("/metrics")
def metrics():
    with lock:
        return dict(counters, custom_profiles=len(custom))


@app.post("/predict")
def predict(payload: Prediction):
    factors = (1.0, 0.8, 0.6, 0.4)
    if payload.factor not in factors:
        raise HTTPException(422, "Luminosité non disponible.")
    if payload.profile and payload.factor != 1.0:
        raise HTTPException(422, "Un profil personnalisé attend la photo sous son éclairage réel.")
    image = shift(decode(payload.image), "brightness", factors.index(payload.factor))
    with lock:
        model = engine()
        profile = custom.get(payload.profile) if payload.profile else model.profiles[str(payload.factor)]
        if profile is None:
            raise HTTPException(404, "Profil inconnu.")
    start = time.perf_counter()
    maps = model.maps(model.features(image), profile)
    elapsed = (time.perf_counter() - start) * 1000
    scale = max(float(m.max()) for m in maps)
    result = {}
    for name, m, t in zip(("reference", "adapted"), maps, (model.source_threshold, profile[2])):
        score = float(m.max())
        result[name] = dict(score=score, threshold=t, alarm=score > t, heatmap=overlay(image, m, scale))
    with lock:
        counters["predictions"] += 1
    return dict(result, latency_ms=elapsed)


@app.post("/calibrate")
def calibrate(payload: Calibration):
    if any(len(group) != 20 for group in (payload.alignment, payload.calibration)):
        raise HTTPException(422, "Fournir 20 images saines distinctes par groupe.")
    with lock:
        if len(custom) >= 16:
            raise HTTPException(409, "Limite de 16 profils par session.")
        first = list(map(decode, payload.alignment))
        second = list(map(decode, payload.calibration))
        if len(set(map(fingerprint, first + second))) != 40:
            raise HTTPException(422, "Les 40 originales doivent être distinctes.")
        start = time.perf_counter()
        state = engine().calibrate(first, second)
        key = uuid4().hex
        custom[key] = state
        counters["calibrations"] += 1
        return dict(profile=key, threshold=state[2], calibration_ms=(time.perf_counter() - start) * 1000)
