"""Tracks which model version is live.

Each version is a folder holding one .onnx and one *classes.json. `current.json`
in the registry root names the live folder; switching versions is an atomic
rename of that file, so the API never sees a half-written pointer and rollback
is just pointing back at an older folder.
"""

import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import onnxruntime as ort
import timm
import torch

logger = logging.getLogger("gesture_api.registry")


@dataclass(frozen=True)
class LoadedModel:
    version: str
    session: ort.InferenceSession
    input_name: str
    class_names: list[str]
    # The same weights in PyTorch, for Grad-CAM (ONNX Runtime can't compute gradients). None when not loaded.
    torch_model: torch.nn.Module | None = None


# Loads the PyTorch copy of a version's weights in eval mode on CPU, or None if the folder has no single .pth.
def load_torch_model(model_dir: Path, num_classes: int) -> torch.nn.Module | None:
    pth_paths = list(model_dir.glob("*.pth"))
    if len(pth_paths) != 1:
        logger.warning("Found %d .pth files in %s; Grad-CAM is off for this version", len(pth_paths), model_dir)
        return None
    # Checkpoints are named after their timm architecture: resnet18d.ra2_in1k.pth (notebook), resnet18d.pth (retrain).
    model = timm.create_model(pth_paths[0].stem, num_classes=num_classes)
    model.load_state_dict(torch.load(pth_paths[0], map_location="cpu", weights_only=True))
    return model.eval()


# Loads the ONNX session and class names from a version folder, failing fast if files are missing.
# with_torch also loads the PyTorch copy for Grad-CAM; only the API needs it.
def load_model_dir(model_dir: Path, version: str | None = None, with_torch: bool = False) -> LoadedModel:
    onnx_paths = list(model_dir.glob("*.onnx"))
    class_paths = list(model_dir.glob("*classes.json"))
    if len(onnx_paths) != 1 or len(class_paths) != 1:
        raise RuntimeError(f"Expected exactly one .onnx and one *classes.json in {model_dir}, "
                           f"found {len(onnx_paths)} and {len(class_paths)}")
    session = ort.InferenceSession(str(onnx_paths[0]), providers=["CPUExecutionProvider"])
    class_names = json.loads(class_paths[0].read_text())["classes"]
    torch_model = load_torch_model(model_dir, len(class_names)) if with_torch else None
    return LoadedModel(version or model_dir.name, session, session.get_inputs()[0].name, class_names, torch_model)


# Reads the live model folder from current.json, falling back to default_dir before any retrain has run.
def current_model_dir(registry_dir: Path, default_dir: Path) -> tuple[Path, str]:
    pointer = registry_dir / "current.json"
    if pointer.exists():
        data = json.loads(pointer.read_text())
        return Path(data["path"]), data["version"]
    return default_dir, default_dir.name


# Atomically points current.json at a new version folder.
def promote(registry_dir: Path, model_dir: Path, version: str) -> None:
    registry_dir.mkdir(parents=True, exist_ok=True)
    tmp = registry_dir / "current.json.tmp"
    tmp.write_text(json.dumps({"version": version, "path": str(model_dir)}))
    os.replace(tmp, registry_dir / "current.json")


class ModelHolder:
    """Serves the live model and reloads it when current.json changes."""

    # Loads the current model immediately so startup fails fast on a broken model.
    def __init__(self, registry_dir: Path, default_dir: Path):
        self._registry_dir = Path(registry_dir)
        self._default_dir = Path(default_dir)
        self._lock = threading.Lock()
        self._mtime = self._pointer_mtime()
        self._model = load_model_dir(*current_model_dir(self._registry_dir, self._default_dir), with_torch=True)
        logger.info("Serving model %s", self._model.version)

    # Returns current.json's mtime, or None if it doesn't exist yet.
    def _pointer_mtime(self) -> float | None:
        try:
            return (self._registry_dir / "current.json").stat().st_mtime_ns
        except FileNotFoundError:
            return None

    # Returns the live model, reloading first if current.json changed; keeps the old model if the new one fails to load.
    def get(self) -> LoadedModel:
        mtime = self._pointer_mtime()
        if mtime != self._mtime:
            with self._lock:
                if mtime != self._mtime:
                    try:
                        self._model = load_model_dir(*current_model_dir(self._registry_dir, self._default_dir),
                                                     with_torch=True)
                        logger.info("Reloaded model %s", self._model.version)
                    except Exception:
                        logger.exception("Failed to load new model; still serving %s", self._model.version)
                    self._mtime = mtime
        return self._model
