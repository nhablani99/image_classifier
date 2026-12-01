"""Grad-CAM (Selvaraju et al., 2017): a heatmap of the image regions that drove a CNN's prediction.

For class c, each channel k of the last conv block's activations A gets an importance
weight alpha_k = mean over positions of d(logit_c)/dA_k, and the heatmap is
ReLU(sum_k alpha_k * A_k). The numbered "Step" comments map to that algorithm.

The served model is ONNX, which can't compute gradients, so this runs on the PyTorch
twin of the same weights (see model_registry.load_torch_model).
"""

import base64
import io
import threading
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image
from torch import nn

OVERLAY_ALPHA = 0.45
# A full-size phone photo as PNG would be megabytes of base64; this is plenty for a browser preview.
MAX_OVERLAY_SIDE = 640

# Hooks are attached to the shared model, so two overlapping passes would capture each other's activations.
_lock = threading.Lock()


# Returns the layer Grad-CAM reads: ResNet's last conv block, whose output feeds global average pooling.
def target_layer(model: nn.Module) -> nn.Module:
    return model.layer4[-1]


# Maps (1, H, W, 3) raw 0-255 pixels to the normalized (1, 3, H, W) tensor the PyTorch model expects,
# mirroring the scaling and normalization export_onnx.InferenceWrapper bakes into the ONNX graph.
def normalize_pixels(pixels: np.ndarray, mean: tuple, std: tuple) -> torch.Tensor:
    x = torch.from_numpy(pixels).permute(0, 3, 1, 2) / 255.0
    return (x - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)


# Captures a layer's output and its gradient for one pass, and always removes the hook afterwards.
@contextmanager
def _capture(layer: nn.Module):
    captured = {}

    # Step 1: the forward hook stores A (1×K×h×w) and attaches a gradient hook that stores dScore/dA.
    def on_forward(module, inputs, output):
        captured["activations"] = output
        output.register_hook(lambda grad: captured.__setitem__("gradients", grad))

    handle = layer.register_forward_hook(on_forward)
    try:
        yield captured
    finally:
        # A leftover hook would fire on every later forward pass (and crash under inference_mode).
        handle.remove()


# Computes the Grad-CAM heatmap of a normalized (1, 3, H, W) input; returns it as H×W floats in [0, 1] plus the class used.
def grad_cam(model: nn.Module, x: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int]:
    if model.training:
        raise RuntimeError("grad_cam needs the model in eval mode (BatchNorm would use batch stats)")
    if x.shape[0] != 1:
        raise ValueError(f"grad_cam takes one image, got a batch of {x.shape[0]}")
    x = x.to(next(model.parameters()).device)

    # enable_grad: callers may be inside no_grad; the gradient is only ever needed for this pass.
    with _lock, _capture(target_layer(model)) as captured, torch.enable_grad():
        logits = model(x)                                       # Step 2: forward pass
        if class_idx is None:
            class_idx = int(logits[0].argmax())                 # Step 2: top-1 unless a class was passed in
        # Step 3: backprop the raw logit, not softmax, which would mix in every other class's score.
        # inputs=[A] stops autograd at A: only pool + fc are traversed and no weight .grad is written
        # to the shared model, so there is nothing to zero.
        logits[0, class_idx].backward(inputs=[captured["activations"]])

    activations = captured["activations"].detach()[0]           # K×h×w
    gradients = captured["gradients"][0]                        # K×h×w
    alpha = gradients.mean(dim=(1, 2))                          # Step 4: one importance weight per channel
    cam = F.relu((alpha[:, None, None] * activations).sum(0))   # Step 5: keep only evidence *for* the class
    cam = F.interpolate(cam[None, None], size=x.shape[2:],      # Step 6: h×w (e.g. 13×9) up to the input H×W
                        mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()                                       # Step 6: min-max normalize to [0, 1]
    peak = cam.max()
    # A flat map (e.g. no positive evidence anywhere) has peak 0; return zeros instead of NaN from 0/0.
    cam = cam / peak if peak > 0 else torch.zeros_like(cam)
    return cam.cpu().numpy().astype(np.float32), class_idx


# Blends cam over the original image at its own aspect ratio (long side capped at max_side).
# seen is the (width, height) of the original's top-left region the model saw; the
# preprocessing crop removed the rest, so that strip is left untinted.
def render_overlay(image: Image.Image, cam: np.ndarray, seen: tuple[float, float],
                   alpha: float = OVERLAY_ALPHA, max_side: int = MAX_OVERLAY_SIDE) -> Image.Image:
    image = image.convert("RGB")
    scale = min(1.0, max_side / max(image.size))
    display = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.BILINEAR)
    seen_w = min(display.width, round(seen[0] * scale))
    seen_h = min(display.height, round(seen[1] * scale))

    heat = Image.fromarray(cam).resize((seen_w, seen_h), Image.Resampling.BILINEAR)   # undo resize/crop
    heat = np.clip(np.asarray(heat), 0.0, 1.0)
    colored = colormaps["jet"](heat)[..., :3] * 255.0           # Step 7: colormap (RGBA in [0, 1] -> RGB 0-255)

    out = np.asarray(display, dtype=np.float32).copy()          # Step 7: the original, un-normalized pixels
    out[:seen_h, :seen_w] = (1 - alpha) * out[:seen_h, :seen_w] + alpha * colored
    return Image.fromarray(out.round().astype(np.uint8))


# Encodes an image as base64 PNG text for a JSON response.
def to_png_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    # No optimize=True: measured at 141 ms vs 18 ms per overlay, for only 7% smaller output.
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
