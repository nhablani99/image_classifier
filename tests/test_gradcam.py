from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from app import image_to_input
from gradcam import grad_cam, normalize_pixels, render_overlay, target_layer
from model_registry import load_model_dir, load_torch_model

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMAGE = ROOT / "pexels-elina-volkova-16191659.jpg"


# Loads the PyTorch twin of the live model once for the module.
@pytest.fixture(scope="module")
def model(trained_model_dir):
    return load_torch_model(trained_model_dir, 19)


# Loads the class names that go with the model.
@pytest.fixture(scope="module")
def class_names(trained_model_dir):
    return load_model_dir(trained_model_dir).class_names


# Preprocesses a PIL image exactly as the API does and normalizes it for the PyTorch model.
def model_input(model, img: Image.Image) -> torch.Tensor:
    return normalize_pixels(image_to_input(img), model.pretrained_cfg["mean"], model.pretrained_cfg["std"])


# Checks the heatmap matches the input's H×W, lies in [0, 1] and has no NaNs, for a photo and blank images.
@pytest.mark.parametrize("img", [Image.open(SAMPLE_IMAGE), Image.new("RGB", (300, 300), (0, 0, 0)),
                                 Image.new("RGB", (640, 360), (128, 128, 128))], ids=["photo", "black", "gray"])
def test_cam_shape_range_and_finite(model, img):
    x = model_input(model, img)
    cam, _ = grad_cam(model, x)
    assert cam.shape == tuple(x.shape[2:])
    assert np.isfinite(cam).all() and cam.min() >= 0 and cam.max() <= 1


# Checks the top-1 class is the one Grad-CAM explains by default, and the sample photo's is "mute" as in the notebook.
def test_defaults_to_top1_class(model, class_names):
    x = model_input(model, Image.open(SAMPLE_IMAGE))
    _, class_idx = grad_cam(model, x)
    with torch.no_grad():
        assert class_idx == int(model(x).argmax())
    assert class_names[class_idx] == "mute"


# Checks hook-based Grad-CAM equals CAM computed straight from the fc weights. For a ResNet head
# (global average pool -> linear) dLogit_c/dA_k is W[c, k]/(h*w) at every position, so the two must
# agree after normalization; this pins down the hooks, the gradient averaging and the class selection.
def test_matches_cam_from_fc_weights(model):
    x = model_input(model, Image.open(SAMPLE_IMAGE))
    for class_idx in (0, 7, 13):
        cam, _ = grad_cam(model, x, class_idx)
        with torch.no_grad():
            ref = F.relu(torch.einsum("k,khw->hw", model.fc.weight[class_idx], model.forward_features(x)[0]))
        ref = F.interpolate(ref[None, None], size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        ref = (ref - ref.min()) / (ref.max() - ref.min())
        np.testing.assert_allclose(cam, ref.numpy(), atol=1e-4)


# Checks asking for a different class moves the heatmap (the top-1 map and the no_gesture map barely correlate).
def test_other_class_moves_heatmap(model, class_names):
    x = model_input(model, Image.open(SAMPLE_IMAGE))
    top1, _ = grad_cam(model, x)
    other, _ = grad_cam(model, x, class_names.index("no_gesture"))
    assert np.corrcoef(top1.ravel(), other.ravel())[0, 1] < 0.5


# Checks a Grad-CAM pass leaves the shared model clean: no hooks left behind, no weight gradients written.
def test_leaves_model_unchanged(model):
    grad_cam(model, model_input(model, Image.open(SAMPLE_IMAGE)))
    assert all(p.grad is None for p in model.parameters())
    assert not target_layer(model)._forward_hooks
    with torch.inference_mode():  # a leaked hook would raise here
        model(torch.zeros(1, 3, 64, 64))


# Checks concurrent requests each get their own image's heatmap, not a neighbour's activations.
def test_concurrent_calls_match_sequential(model):
    inputs = [model_input(model, Image.open(SAMPLE_IMAGE)),
              model_input(model, Image.open(SAMPLE_IMAGE).transpose(Image.Transpose.FLIP_LEFT_RIGHT))]
    expected = [grad_cam(model, x)[0] for x in inputs]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda i: (i % 2, grad_cam(model, inputs[i % 2])[0]), range(8)))
    for i, cam in results:
        np.testing.assert_array_equal(cam, expected[i])


# Checks the model must be in eval mode, since train-mode BatchNorm would change the heatmap per batch.
def test_rejects_training_mode(model):
    model.train()
    try:
        with pytest.raises(RuntimeError, match="eval mode"):
            grad_cam(model, torch.zeros(1, 3, 64, 64))
    finally:
        model.eval()


# Checks the overlay keeps the original aspect ratio, caps its size, and leaves the strip the model never saw untinted.
def test_overlay_geometry():
    original = Image.new("RGB", (1000, 1600), (10, 200, 30))
    cam = np.ones((416, 288), dtype=np.float32)
    # The model saw the top-left 900×1300 region (the rest was cropped away by preprocessing).
    overlay = render_overlay(original, cam, seen=(900, 1300))
    assert overlay.size == (400, 640)
    px = np.asarray(overlay)
    assert (px[-5:, :] == (10, 200, 30)).all() and (px[:, -5:] == (10, 200, 30)).all()  # cropped strip: original
    assert not (px[:100, :100] == (10, 200, 30)).all()  # seen region: tinted


# Checks small images aren't upscaled and a zero heatmap still produces a valid image.
def test_overlay_small_image_and_flat_cam():
    overlay = render_overlay(Image.new("RGB", (320, 240)), np.zeros((288, 384), np.float32), seen=(320, 240))
    assert overlay.size == (320, 240) and overlay.mode == "RGB"
