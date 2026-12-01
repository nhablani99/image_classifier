"""Holds the live model and swaps it for another version without restarting the server.

A switch is: load the new version fully (hashes checked) -> smoke-test it -> record it in
the registry -> swap one reference. Until the swap, requests keep getting the old model;
if any step fails, the old model stays live and the error goes back to the caller.

Requests take one reference at their start (`model = manager.get()`) and use only that,
so a request in flight during a swap finishes on the model it started with. Python frees
the old model once the last such request drops its reference; everything runs on CPU, so
there is no GPU cache to empty.

Several worker processes each hold their own copy of the model, so a swap done by one is
invisible to the others. Every get() therefore compares the registry's change token (a
stat() of manifest.json) with the last one seen; on a change, a background thread loads
the newly active version while requests keep being served by the current one.
"""

import logging
import threading
import time

import numpy as np

from gradcam import grad_cam, normalize_pixels
from model_registry import LoadedModel, ModelRegistry, RegistryError

logger = logging.getLogger("gesture_api.models")


class ModelLoadError(Exception):
    """A version's files are intact but it can't be loaded or fails the smoke test."""


# Raises unless the model gives one finite probability per class name, and Grad-CAM (if available) runs on it.
def smoke_test(model: LoadedModel) -> None:
    side = model.preprocess.infer_size - model.preprocess.infer_size % model.preprocess.size_divisor
    pixels = np.random.default_rng(0).uniform(0, 255, (1, side, side, 3)).astype(np.float32)
    probs = model.session.run(None, {model.input_name: pixels})[0]
    expected = (1, len(model.class_names))
    # A shape mismatch means the label file doesn't belong to these weights: every prediction would be mislabeled.
    if probs.shape != expected:
        raise ModelLoadError(f"{model.version}: output shape {probs.shape} != {expected} (classes file mismatch?)")
    if not np.all(np.isfinite(probs)) or abs(float(probs.sum()) - 1.0) > 1e-3:
        raise ModelLoadError(f"{model.version}: output is not a probability distribution")
    if model.torch_model is not None:
        # Grad-CAM attaches its hooks per call to whichever model it's given, so nothing needs rebuilding on a swap;
        # this just proves the PyTorch twin and its target layer work before users depend on them.
        cfg = model.torch_model.pretrained_cfg
        cam, _ = grad_cam(model.torch_model, normalize_pixels(pixels, cfg["mean"], cfg["std"]))
        if cam.shape != (side, side) or not np.all(np.isfinite(cam)):
            raise ModelLoadError(f"{model.version}: Grad-CAM produced an invalid heatmap")


class ModelManager:
    """Serves the live model and hot-swaps it on API activation or when the registry changes underneath."""

    # Loads and smoke-tests the active version immediately, so a broken registry stops startup instead of requests.
    def __init__(self, registry: ModelRegistry):
        self._registry = registry
        # Serializes switches in this process, so two activations can't interleave load and swap.
        self._switch_lock = threading.Lock()
        # Guards starting the background reload thread.
        self._reload_lock = threading.Lock()
        self._reload_thread: threading.Thread | None = None
        self._seen_token = registry.change_token()
        active = registry.active_version()
        if active is None:
            raise RegistryError("The registry has no active version; activate one with register_model.py --activate")
        self._model = self._load_validated(active)
        logger.info("Serving model %s", active)

    # Loads a version (hash-checked by the registry) and smoke-tests it. Integrity and not-found errors pass through.
    def _load_validated(self, version: str) -> LoadedModel:
        try:
            model = self._registry.load(version)
        except RegistryError:
            raise
        except Exception as exc:
            raise ModelLoadError(f"{version} failed to load: {exc!r}") from exc
        try:
            smoke_test(model)
        except ModelLoadError:
            raise
        except Exception as exc:
            raise ModelLoadError(f"{version} failed its smoke test: {exc!r}") from exc
        return model

    # Returns the live model, first starting a background reload if another process changed the registry.
    def get(self) -> LoadedModel:
        if self._registry.change_token() != self._seen_token:
            self._start_background_reload()
        # Reading one attribute is atomic, so callers always get a complete model, never a half-swapped one.
        return self._model

    # Starts one reload thread unless one is already running; never blocks the request that noticed the change.
    def _start_background_reload(self) -> None:
        with self._reload_lock:
            if self._reload_thread is not None and self._reload_thread.is_alive():
                return
            self._reload_thread = threading.Thread(target=self._reload, name="model-reload", daemon=True)
            self._reload_thread.start()

    # Brings this process in line with the registry's active version (the multi-worker path).
    def _reload(self) -> None:
        # Read the token before the manifest: if the manifest changes again while we work, the next get() sees a
        # newer token and reloads again, so no change is ever missed.
        token = self._registry.change_token()
        try:
            with self._switch_lock:
                target = self._registry.active_version()
                if target != self._model.version:
                    self._swap(self._load_validated(target))
        except Exception:
            # Keep serving the current model; the token is still marked seen so a broken version isn't retried on
            # every request. Fixing it means activating a version again, which changes the token.
            logger.exception("Background reload failed; still serving %s", self._model.version)
        self._seen_token = token

    # Blocks until any running background reload finishes (for tests and shutdown).
    def wait_for_reload(self, timeout: float | None = None) -> None:
        thread = self._reload_thread
        if thread is not None:
            thread.join(timeout)

    # Switches to version: validate, then record in the registry, then swap. Returns (previous, current, changed).
    def activate(self, version: str, by: str) -> tuple[str, str, bool]:
        with self._switch_lock:
            previous = self._model.version
            if version == previous:
                # Already serving it; just make sure the registry agrees (e.g. after a failed background reload).
                changed = self._registry.set_active(version, by) is not None
                return previous, version, changed
            started = time.perf_counter()
            # 1. Load and smoke-test while the old model keeps serving. Any failure raises here, before anything
            #    is written, so the registry never points at a version that doesn't work.
            new_model = self._load_validated(version)
            # 2. Record the switch, so other workers and the next restart pick the same version.
            self._registry.set_active(version, by)
            # 3. Swap the reference requests read.
            self._swap(new_model)
            logger.info("Activated %s (was %s) in %.0f ms", version, previous, (time.perf_counter() - started) * 1000)
            return previous, version, True

    # Replaces the live model; the old one is freed once in-flight requests that hold it finish.
    def _swap(self, new_model: LoadedModel) -> None:
        old, self._model = self._model, new_model
        logger.info("Swapped model %s -> %s", old.version, new_model.version)
