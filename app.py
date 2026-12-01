"""FastAPI service serving the HaGRID hand-gesture ResNet18-D classifier via ONNX Runtime.

The ONNX graph embeds scaling (/255), ImageNet normalization and softmax, so the
service only has to resize the image and hand over raw RGB pixels as float32 NHWC.

Low-confidence predictions (plus a small random sample of confident ones) are
logged to the feedback store so they can be labeled at /label and used by
retrain.py. The live model is reloaded automatically when retrain.py promotes one.
"""

import hmac
import io
import logging
import os
import random
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from feedback_store import DISCARDED, LABELED, SKIPPED, FeedbackStore, sampling_reason
from model_registry import ModelHolder

logger = logging.getLogger("gesture_api")

# Matches infer_sz / train_size in main.ipynb; the model saw 288px short sides in training.
INFER_SIZE = 288
# ResNet downsamples by 32; main.ipynb's resize_img crops to a multiple of it.
SIZE_DIVISOR = 32
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
STATIC_DIR = Path(__file__).resolve().parent / "static"


# Resizes so the short side equals target_sz (keeping aspect ratio), then crops to a multiple of divisor.
def resize_for_inference(img: Image.Image, target_sz: int = INFER_SIZE, divisor: int = SIZE_DIVISOR) -> Image.Image:
    w, h = img.size
    if w <= h:
        new_w, new_h = target_sz, int(h * target_sz / w)
    else:
        new_w, new_h = int(w * target_sz / h), target_sz
    img = img.resize((new_w, new_h))
    return img.crop((0, 0, new_w - new_w % divisor, new_h - new_h % divisor))


# Converts a PIL image into the (1, H, W, 3) float32 tensor of raw 0-255 values the ONNX model expects.
def image_to_input(img: Image.Image) -> np.ndarray:
    # Phones store photos sideways plus an EXIF tag; browsers honour the tag, so the model must too.
    upright = ImageOps.exif_transpose(img)
    return np.asarray(resize_for_inference(upright.convert("RGB")), dtype=np.float32)[None]


# Returns the top_k (class, confidence) pairs from a softmax probability vector, highest first.
def top_k_predictions(probs: np.ndarray, class_names: list[str], top_k: int) -> list[dict]:
    order = np.argsort(probs)[::-1][:top_k]
    return [{"class": class_names[i], "confidence": float(probs[i])} for i in order]


# Reads settings from the environment at startup so tests and deployments can override them.
@asynccontextmanager
async def lifespan(app: FastAPI):
    env = os.environ.get
    app.state.models = ModelHolder(Path(env("MODELS_DIR", "data/models")),
                                   Path(env("MODEL_DIR", "data/2026-11-27_03-12-17")))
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


# Liveness/readiness check reporting the live model version.
@app.get("/health")
def health() -> dict:
    model = app.state.models.get()
    return {"status": "ok", "model_version": model.version, "num_classes": len(model.class_names)}


# Classifies an uploaded image, returns the top_k gestures, and logs it for labeling if it qualifies.
@app.post("/predict")
async def predict(file: UploadFile = File(...), top_k: int = Query(3, ge=1, le=19)) -> dict:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB limit")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError) as exc:
        logger.warning("Rejected upload: %s", exc)
        raise HTTPException(status_code=400, detail="File is not a readable image") from exc

    model = app.state.models.get()
    probs = model.session.run(None, {model.input_name: image_to_input(img)})[0][0]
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
    logger.info("Predicted %s (%.3f) with %s, logged=%s", top["class"], top["confidence"], model.version, reason)
    return {"predictions": predictions, "model_version": model.version}


# Serves the labeling page.
# Serves the upload-and-classify page.
@app.get("/", include_in_schema=False)
def index_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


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
