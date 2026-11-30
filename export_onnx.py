"""Export a timm classifier to a self-contained ONNX file, mirroring export.ipynb.

The exported graph takes raw 0-255 RGB pixels as float32 NHWC with a fixed batch
of 1 and dynamic height/width, and returns softmax probabilities.
"""

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxsim import simplify
from torch import nn


class InferenceWrapper(nn.Module):
    """Bakes input scaling, channels-last permute, normalization and softmax into the model."""

    # Stores the model and normalization stats as buffers so they're exported with the graph.
    def __init__(self, model: nn.Module, mean: tuple, std: tuple):
        super().__init__()
        self.model = model
        self.register_buffer("normalize_mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("normalize_std", torch.tensor(std).view(1, 3, 1, 1))

    # Maps (N, H, W, 3) 0-255 pixels to class probabilities.
    def forward(self, x):
        x = (x / 255.0).permute(0, 3, 1, 2)
        x = (x - self.normalize_mean) / self.normalize_std
        return torch.softmax(self.model(x), dim=1)


# Exports model to onnx_path as a single file with embedded weights, then verifies it against PyTorch.
def export_onnx(model: nn.Module, mean: tuple, std: tuple, onnx_path: Path, atol: float = 1e-4) -> None:
    wrapped = InferenceWrapper(model.cpu().eval(), mean, std).eval()
    onnx_path = Path(onnx_path)
    torch.onnx.export(wrapped, (torch.randn(1, 256, 256, 3),), str(onnx_path),
                      export_params=True, do_constant_folding=False,
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {1: "height", 2: "width"}})
    simplified, ok = simplify(onnx.load(str(onnx_path)))
    if not ok:
        raise RuntimeError("onnxsim could not validate the simplified model")
    onnx.save(simplified, str(onnx_path), save_as_external_data=False)
    Path(f"{onnx_path}.data").unlink(missing_ok=True)
    verify_onnx(wrapped, onnx_path, atol)


# Raises if ONNX Runtime and PyTorch disagree on random inputs of two different sizes.
def verify_onnx(wrapped: nn.Module, onnx_path: Path, atol: float) -> None:
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    for h, w in [(288, 288), (288, 416)]:
        x = rng.integers(0, 256, (1, h, w, 3)).astype(np.float32)
        onnx_out = session.run(None, {"input": x})[0]
        with torch.no_grad():
            torch_out = wrapped(torch.from_numpy(x)).numpy()
        diff = float(np.abs(onnx_out - torch_out).max())
        if diff > atol:
            raise RuntimeError(f"ONNX output differs from PyTorch by {diff} at {h}x{w}")
