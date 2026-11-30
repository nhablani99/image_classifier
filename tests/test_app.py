import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import app, resize_for_inference, top_k_predictions

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMAGE = ROOT / "pexels-elina-volkova-16191659.jpg"


# Yields a TestClient with the real model loaded, and feedback/registry dirs isolated in a temp folder.
@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FEEDBACK_DIR", str(tmp / "feedback"))
        mp.setenv("MODELS_DIR", str(tmp / "models"))
        mp.setenv("RANDOM_LOG_RATE", "0")
        mp.delenv("LABEL_TOKEN", raising=False)
        with TestClient(app) as c:
            yield c


# Encodes a solid-colour PIL image of the given size as JPEG bytes.
def jpeg_bytes(size=(320, 480)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (120, 80, 40)).save(buf, format="JPEG")
    return buf.getvalue()


# Checks resizing matches main.ipynb's resize_img (short side 288, crop to /32).
@pytest.mark.parametrize("size, expected", [
    ((637, 960), (288, 416)),   # portrait: matches the notebook's 288x416
    ((960, 637), (416, 288)),   # landscape
    ((500, 500), (288, 288)),   # square
    ((100, 150), (288, 416)),   # upscaling small images
])
def test_resize_sets_short_side_and_crops_to_divisor(size, expected):
    assert resize_for_inference(Image.new("RGB", size)).size == expected


# Checks top-k selection returns classes in descending confidence.
def test_top_k_orders_by_confidence():
    preds = top_k_predictions(np.array([0.1, 0.7, 0.2]), ["a", "b", "c"], 2)
    assert [p["class"] for p in preds] == ["b", "c"]


# Checks the health endpoint reports the loaded model's 19 classes.
def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["num_classes"] == 19 and body["model_version"]


# Checks /predict returns top_k sorted probabilities in [0, 1].
def test_predict_returns_top_k_probabilities(client):
    resp = client.post("/predict?top_k=5", files={"file": ("x.jpg", jpeg_bytes(), "image/jpeg")})
    assert resp.status_code == 200
    preds = resp.json()["predictions"]
    assert len(preds) == 5
    confs = [p["confidence"] for p in preds]
    assert confs == sorted(confs, reverse=True) and all(0 <= c <= 1 for c in confs)


# Checks the repo's sample photo gets a confident prediction, as in the notebook.
def test_predict_sample_image_matches_notebook(client):
    with SAMPLE_IMAGE.open("rb") as f:
        resp = client.post("/predict?top_k=1", files={"file": (SAMPLE_IMAGE.name, f, "image/jpeg")})
    assert resp.status_code == 200
    assert resp.json()["predictions"][0]["confidence"] > 0.5


# Checks non-RGB uploads are converted rather than crashing the model.
def test_predict_handles_grayscale_and_rgba(client):
    for mode in ("L", "RGBA"):
        buf = io.BytesIO()
        Image.new(mode, (300, 300)).save(buf, format="PNG")
        resp = client.post("/predict", files={"file": ("x.png", buf.getvalue(), "image/png")})
        assert resp.status_code == 200, mode


# Checks undecodable uploads return 400 instead of 500.
def test_predict_rejects_non_image(client):
    resp = client.post("/predict", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert resp.status_code == 400


# Checks uploads over the 10 MB cap return 413.
def test_predict_rejects_oversized_upload(client):
    resp = client.post("/predict", files={"file": ("big.jpg", b"\0" * (10 * 1024 * 1024 + 1), "image/jpeg")})
    assert resp.status_code == 413


# Checks out-of-range top_k values are rejected with 422.
@pytest.mark.parametrize("top_k", [0, 20])
def test_predict_validates_top_k(client, top_k):
    resp = client.post(f"/predict?top_k={top_k}", files={"file": ("x.jpg", jpeg_bytes(), "image/jpeg")})
    assert resp.status_code == 422


# Checks the upload page is served at / and posts to /predict.
def test_index_page(client):
    resp = client.get("/")
    assert resp.status_code == 200 and "text/html" in resp.headers["content-type"]
    assert "/predict" in resp.text
