"""FastAPI service serving the HaGRID hand-gesture ResNet18-D classifier via ONNX Runtime.

The ONNX graph embeds scaling (/255), ImageNet normalization and softmax, so the
service only has to resize the image and hand over raw RGB pixels as float32 NHWC.

Low-confidence predictions (plus a small random sample of confident ones) are
logged to the feedback store so they can be labeled at /label and used by
retrain.py.

Model versions live in a registry (model_registry.py). /models lists them, and
/models/activate and /models/rollback hot-swap the live one without a restart
(model_manager.py); both need the X-Admin-Key header to match ADMIN_API_KEY.
"""

import hmac
import io
import logging
import os
import random
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from feedback_store import DISCARDED, LABELED, SKIPPED, FeedbackStore, sampling_reason, uploads_may_be_stored
from gradcam import grad_cam, normalize_pixels, render_overlay, to_png_base64
from model_manager import ModelLoadError, ModelManager
from model_registry import (IntegrityError, JsonModelRegistry, LoadedModel, NoRollbackTarget, Preprocess,
                            VersionNotFound)

logger = logging.getLogger("gesture_api")

# Defaults only; each model version carries its own Preprocess in the registry, and /predict uses that.
INFER_SIZE = Preprocess.infer_size
SIZE_DIVISOR = Preprocess.size_divisor
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
STATIC_DIR = Path(__file__).resolve().parent / "static"


# Returns the (width, height) that scales the short side of a w×h image to target_sz, keeping aspect ratio.
def inference_resize(w: int, h: int, target_sz: int = INFER_SIZE) -> tuple[int, int]:
    return (target_sz, int(h * target_sz / w)) if w <= h else (int(w * target_sz / h), target_sz)


# Resizes so the short side equals target_sz (keeping aspect ratio), then crops to a multiple of divisor.
def resize_for_inference(img: Image.Image, target_sz: int = INFER_SIZE, divisor: int = SIZE_DIVISOR) -> Image.Image:
    new_w, new_h = inference_resize(*img.size, target_sz)
    img = img.resize((new_w, new_h))
    return img.crop((0, 0, new_w - new_w % divisor, new_h - new_h % divisor))


# Converts a PIL image into the (1, H, W, 3) float32 tensor of raw 0-255 values the ONNX model expects,
# using the given model version's preprocessing.
def image_to_input(img: Image.Image, preprocess: Preprocess = Preprocess()) -> np.ndarray:
    # Phones store photos sideways plus an EXIF tag; browsers honour the tag, so the model must too.
    upright = ImageOps.exif_transpose(img)
    resized = resize_for_inference(upright.convert("RGB"), preprocess.infer_size, preprocess.size_divisor)
    return np.asarray(resized, dtype=np.float32)[None]


# Builds the Grad-CAM overlay explaining class_idx, drawn on the upright original image.
def gradcam_response(model: LoadedModel, img: Image.Image, class_idx: int) -> dict:
    pixels = image_to_input(img, model.preprocess)   # exactly what the ONNX model was given
    cfg = model.torch_model.pretrained_cfg
    cam, class_idx = grad_cam(model.torch_model, normalize_pixels(pixels, cfg["mean"], cfg["std"]), class_idx)
    # The heatmap covers the resized-and-cropped input; scale its size back to original-image pixels.
    upright = ImageOps.exif_transpose(img)
    resized_w, resized_h = inference_resize(*upright.size, model.preprocess.infer_size)
    _, input_h, input_w, _ = pixels.shape
    seen = (input_w * upright.width / resized_w, input_h * upright.height / resized_h)
    overlay = render_overlay(upright, cam, seen)
    return {"class": model.class_names[class_idx], "class_index": class_idx,
            "overlay_png_base64": to_png_base64(overlay)}


# Returns the top_k (class, confidence) pairs from a softmax probability vector, highest first.
def top_k_predictions(probs: np.ndarray, class_names: list[str], top_k: int) -> list[dict]:
    order = np.argsort(probs)[::-1][:top_k]
    return [{"class": class_names[i], "confidence": float(probs[i])} for i in order]


# Makes the app's INFO logs (predictions, model switches) visible. uvicorn only configures its own loggers, so
# without this Python's default WARNING threshold silently drops them.
def configure_logging() -> None:
    # Only the app's loggers (gesture_api and gesture_api.*) go to INFO; third-party libraries stay at WARNING.
    logging.getLogger("gesture_api").setLevel(logging.INFO)
    # Adds a stderr handler on the root logger only if nobody (a test runner, a custom log config) already has.
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s %(message)s")


# Reads settings from the environment at startup so tests and deployments can override them.
@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    env = os.environ.get
    app.state.registry = JsonModelRegistry(Path(env("MODELS_DIR", "data/models")))
    app.state.models = ModelManager(app.state.registry)
    app.state.admin_key = env("ADMIN_API_KEY") or None
    app.state.feedback = FeedbackStore(Path(env("FEEDBACK_DIR", "data/feedback")))
    app.state.low_conf_threshold = float(env("LOW_CONFIDENCE_THRESHOLD", "0.6"))
    app.state.random_log_rate = float(env("RANDOM_LOG_RATE", "0.02"))
    app.state.label_token = env("LABEL_TOKEN") or None
    app.state.rng = random.Random()
    yield


app = FastAPI(title="Hand Gesture Classifier", lifespan=lifespan)


# Rejects labeling requests without the right token when LABEL_TOKEN is set, so the public can't poison training data.
def require_label_token(x_label_token: str | None = Header(default=None)) -> None:
    expected = app.state.label_token
    if expected and not hmac.compare_digest(x_label_token or "", expected):
        raise HTTPException(status_code=401, detail="Missing or invalid X-Label-Token")


# Rejects model-management writes unless X-Admin-Key matches ADMIN_API_KEY; with no key configured they're disabled.
def require_admin_key(x_admin_key: str | None = Header(default=None)) -> None:
    expected = app.state.admin_key
    if not expected:
        # Fail closed: an unset key must not mean "anyone may switch the production model".
        raise HTTPException(status_code=503, detail="Model admin API is disabled: set ADMIN_API_KEY on the server")
    # compare_digest takes the same time wherever the first wrong character is, so response timing can't be used
    # to guess the key one character at a time. Bytes, because it rejects non-ASCII str.
    if not hmac.compare_digest((x_admin_key or "").encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Missing or invalid X-Admin-Key")


# Liveness/readiness check reporting the live model version, and whether uploads can be kept (for the page's notice).
@app.get("/health")
def health() -> dict:
    model = app.state.models.get()
    return {"status": "ok", "model_version": model.version, "num_classes": len(model.class_names),
            "uploads_stored": uploads_may_be_stored(app.state.low_conf_threshold, app.state.random_log_rate)}


# Classifies an uploaded image, returns the top_k gestures (plus a Grad-CAM overlay unless explain=false),
# and logs it for labeling if it qualifies.
@app.post("/predict")
async def predict(file: UploadFile = File(...), top_k: int = Query(3, ge=1, le=19),
                  explain: bool = Query(True, description="Include a Grad-CAM heatmap (costs an extra pass)")) -> dict:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB limit")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError) as exc:
        logger.warning("Rejected upload: %s", exc)
        raise HTTPException(status_code=400, detail="File is not a readable image") from exc

    # One reference for the whole request: a model switch mid-request can't mix one version's output with
    # another version's labels.
    model = app.state.models.get()
    probs = model.session.run(None, {model.input_name: image_to_input(img, model.preprocess)})[0][0]
    predictions = top_k_predictions(probs, model.class_names, min(top_k, len(model.class_names)))
    top = predictions[0]

    reason = sampling_reason(top["confidence"], app.state.low_conf_threshold, app.state.random_log_rate, app.state.rng)
    if reason:
        try:
            app.state.feedback.log_prediction(data, (img.format or "png").lower(),
                                              {c: float(p) for c, p in zip(model.class_names, probs)},
                                              model.version, reason)
        except Exception:
            # Logging is best-effort: a full disk must not break predictions for users.
            logger.exception("Failed to log prediction for labeling")
    response = {"predictions": predictions, "model_version": model.version}
    gradcam_ms = None
    if explain and model.torch_model is not None:
        started = time.perf_counter()
        try:
            response["gradcam"] = gradcam_response(model, img, int(np.argmax(probs)))
            gradcam_ms = (time.perf_counter() - started) * 1000
        except Exception:
            # The heatmap is an extra; a failure in it must not cost the user their prediction.
            logger.exception("Grad-CAM failed for %s with %s", top["class"], model.version)
    logger.info("Predicted %s (%.3f) with %s, logged=%s, gradcam_ms=%s", top["class"], top["confidence"],
                model.version, reason, f"{gradcam_ms:.0f}" if gradcam_ms is not None else None)
    return response


# Serves the upload-and-classify page.
@app.get("/", include_in_schema=False)
def index_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


# Serves the labeling page.
@app.get("/label", include_in_schema=False)
def label_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "label.html")


# Returns the next image waiting for a label, with the model's guesses and queue counts.
@app.get("/api/feedback/next", dependencies=[Depends(require_label_token)])
def next_feedback(skip: list[str] = Query(default=[])) -> dict:
    store: FeedbackStore = app.state.feedback
    pred = store.next_pending(exclude=tuple(skip))
    counts = store.counts()
    if pred is None:
        return {"item": None, "counts": counts}
    guesses = sorted(pred.probs.items(), key=lambda kv: kv[1], reverse=True)[:3]
    return {"item": {"id": pred.id, "image_url": f"/api/feedback/{pred.id}/image", "reason": pred.reason,
                     "model_version": pred.model_version,
                     "guesses": [{"class": c, "confidence": p} for c, p in guesses]},
            "classes": app.state.models.get().class_names, "counts": counts}


# Serves a logged image to the labeling page.
@app.get("/api/feedback/{image_id}/image", dependencies=[Depends(require_label_token)])
def feedback_image(image_id: str) -> FileResponse:
    pred = app.state.feedback.get(image_id)
    if pred is None or not app.state.feedback.image_path(pred).exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(app.state.feedback.image_path(pred))


class LabelRequest(BaseModel):
    action: str            # "label" | "skip" | "discard"
    label: str | None = None


# Saves a human decision for a logged image.
@app.post("/api/feedback/{image_id}", dependencies=[Depends(require_label_token)])
def label_feedback(image_id: str, body: LabelRequest) -> dict:
    status = {"label": LABELED, "skip": SKIPPED, "discard": DISCARDED}.get(body.action)
    if status is None:
        raise HTTPException(status_code=422, detail="action must be label, skip or discard")
    if status == LABELED and body.label not in app.state.models.get().class_names:
        raise HTTPException(status_code=422, detail=f"Unknown class {body.label!r}")
    label = body.label if status == LABELED else None
    if not app.state.feedback.set_status(image_id, status, label):
        raise HTTPException(status_code=404, detail="Image not found")
    logger.info("Feedback %s on %s: %s", status, image_id[:12], label)
    return {"ok": True}


class ActivateRequest(BaseModel):
    # Validated at the boundary so nothing path-like ever reaches the registry.
    version: str = Field(pattern=r"^v[0-9]+$", examples=["v2"])


# Lists every registered model version with its metadata, marking the active one.
@app.get("/models")
def list_models() -> dict:
    registry: JsonModelRegistry = app.state.registry
    active = registry.active_version()
    return {"active_version": active,
            "versions": [{**entry, "active": entry["version"] == active} for entry in registry.list_versions()]}


# Returns the version this server process is serving, plus the registry's target if a reload is still pending.
@app.get("/models/active")
def active_model() -> dict:
    serving = app.state.models.get().version
    return {**app.state.registry.get(serving), "registry_active_version": app.state.registry.active_version()}


# Runs a model switch, maps registry/load failures to HTTP errors, and logs who, from, to, outcome and duration.
def run_switch(request: Request, action: str, target: str) -> dict:
    who = f"api ({request.client.host if request.client else 'unknown'})"
    serving = app.state.models.get().version
    started = time.perf_counter()
    try:
        previous, current, changed = app.state.models.activate(target, by=who)
    except (VersionNotFound, IntegrityError, ModelLoadError) as exc:
        # 404: no such version; 409: files missing or changed since registration; 422: intact but won't load/run.
        status = 404 if isinstance(exc, VersionNotFound) else 409 if isinstance(exc, IntegrityError) else 422
        logger.warning("Model %s by %s: %s -> %s FAILED (%d) in %.0f ms: %s", action, who, serving, target,
                       status, (time.perf_counter() - started) * 1000, exc)
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except Exception:
        logger.exception("Model %s by %s: %s -> %s FAILED unexpectedly", action, who, serving, target)
        raise
    logger.info("Model %s by %s: %s -> %s succeeded (changed=%s) in %.0f ms", action, who, previous, current,
                changed, (time.perf_counter() - started) * 1000)
    return {"active_version": current, "previous_version": previous, "changed": changed}


# Switches the live model to any registered version without a restart. Plain def: FastAPI runs it in a worker
# thread, so the ~1 s load doesn't stall /predict on the event loop.
@app.post("/models/activate", dependencies=[Depends(require_admin_key)])
def activate_model(body: ActivateRequest, request: Request) -> dict:
    return run_switch(request, "activate", body.version)


# Switches back to the version that was active before the current one (twice in a row toggles, like `cd -`).
@app.post("/models/rollback", dependencies=[Depends(require_admin_key)])
def rollback_model(request: Request) -> dict:
    try:
        target = app.state.registry.rollback_target()
    except NoRollbackTarget as exc:
        logger.warning("Model rollback refused: %s", exc)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return run_switch(request, "rollback", target)
