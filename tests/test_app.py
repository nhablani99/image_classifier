import base64
import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import app, image_to_input, resize_for_inference, top_k_predictions
from conftest import clone_registry

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMAGE = ROOT / "pexels-elina-volkova-16191659.jpg"


# Yields a TestClient with the real model loaded, and feedback/registry dirs isolated in a temp folder.
@pytest.fixture(scope="module")
def client(tmp_path_factory, registry_template):
    tmp = tmp_path_factory.mktemp("api")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FEEDBACK_DIR", str(tmp / "feedback"))
        mp.setenv("MODELS_DIR", str(clone_registry(registry_template, tmp / "models")))
        mp.setenv("RANDOM_LOG_RATE", "0")
        mp.delenv("LABEL_TOKEN", raising=False)
        with TestClient(app) as c:
            yield c


# Encodes a solid-colour PIL image of the given size as JPEG bytes.
def jpeg_bytes(size=(320, 480)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (120, 80, 40)).save(buf, format="JPEG")
    return buf.getvalue()


# Stores img the way phone cameras do: pixels rotated sideways plus an EXIF tag telling viewers to rotate them back.
def sideways_jpeg_bytes(img: Image.Image) -> bytes:
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation 6: rotate 90° clockwise to display
    buf = io.BytesIO()
    img.rotate(90, expand=True).save(buf, format="JPEG", exif=exif, quality=95)
    return buf.getvalue()


# Checks the model input follows the EXIF orientation the browser shows, not the raw stored pixels.
def test_image_to_input_applies_exif_orientation():
    stored = Image.open(io.BytesIO(sideways_jpeg_bytes(Image.new("RGB", (320, 480)))))
    assert stored.size == (480, 320)  # stored landscape...
    assert image_to_input(stored).shape == (1, 416, 288, 3)  # ...but displayed (and classified) portrait


# Checks a phone-style sideways upload of the sample photo gets the same prediction as the upright photo.
def test_predict_sideways_upload_matches_upright(client):
    upright = client.post("/predict?top_k=1", files={"file": ("u.jpg", SAMPLE_IMAGE.read_bytes(), "image/jpeg")})
    sideways = client.post("/predict?top_k=1",
                           files={"file": ("s.jpg", sideways_jpeg_bytes(Image.open(SAMPLE_IMAGE)), "image/jpeg")})
    up, side = upright.json()["predictions"][0], sideways.json()["predictions"][0]
    # Unfixed, the model still says "mute" but at 0.89 instead of 0.998; the tolerance absorbs JPEG re-encoding only.
    assert side["class"] == up["class"] and abs(side["confidence"] - up["confidence"]) < 0.02


# Decodes the base64 PNG overlay from a /predict response.
def overlay_image(body: dict) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(body["gradcam"]["overlay_png_base64"])))


# Checks /predict adds a Grad-CAM overlay for the top-1 class by default, at the upload's size, without changing other fields.
def test_predict_includes_gradcam_for_top1(client):
    body = client.post("/predict?top_k=3", files={"file": ("x.jpg", jpeg_bytes((320, 480)), "image/jpeg")}).json()
    assert set(body) == {"predictions", "model_version", "gradcam"}
    assert body["gradcam"]["class"] == body["predictions"][0]["class"]
    assert isinstance(body["gradcam"]["class_index"], int)
    overlay = overlay_image(body)
    assert overlay.format == "PNG" and overlay.size == (320, 480)


# Checks explain=false skips the heatmap and returns the original response shape.
def test_predict_explain_false_omits_gradcam(client):
    body = client.post("/predict?explain=false", files={"file": ("x.jpg", jpeg_bytes(), "image/jpeg")}).json()
    assert set(body) == {"predictions", "model_version"}


# Checks the overlay of a phone-style sideways upload is upright, like the browser's preview of it.
def test_gradcam_overlay_is_upright_for_sideways_upload(client):
    body = client.post("/predict", files={"file": ("s.jpg", sideways_jpeg_bytes(Image.open(SAMPLE_IMAGE)),
                                                   "image/jpeg")}).json()
    upright = Image.open(SAMPLE_IMAGE)
    assert overlay_image(body).size == (round(upright.width * 640 / upright.height), 640)


# Checks a Grad-CAM failure still returns the prediction, just without the heatmap.
def test_predict_survives_gradcam_failure(client, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("boom")
    monkeypatch.setattr("app.gradcam_response", broken)
    resp = client.post("/predict", files={"file": ("x.jpg", jpeg_bytes(), "image/jpeg")})
    assert resp.status_code == 200 and "gradcam" not in resp.json() and resp.json()["predictions"]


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


# Checks /health tells the upload page whether uploads can be stored, so its privacy notice matches the server.
def test_health_reports_whether_uploads_are_stored(client):
    assert client.get("/health").json()["uploads_stored"] is True   # default 0.6 threshold logs unsure predictions
    state = client.app.state
    saved = state.low_conf_threshold, state.random_log_rate
    # Restored by hand, not with monkeypatch: Starlette's State keeps values outside __dict__, so monkeypatch's undo
    # deletes them, breaking every later test that shares this module-scoped client.
    try:
        state.low_conf_threshold, state.random_log_rate = 0.0, 0.0
        assert client.get("/health").json()["uploads_stored"] is False  # the public Space's settings
    finally:
        state.low_conf_threshold, state.random_log_rate = saved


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
