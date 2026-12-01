"""Model registry: an append-only list of immutable model versions plus a pointer to the live one.

Layout under the registry root (MODELS_DIR, default data/models):

    manifest.json        every version's metadata, active_version, and the switch history
    manifest.json.lock   held by whoever is writing the manifest (API, retrain.py, register_model.py)
    v1/, v2/, ...        one folder per version: one .onnx (+ optional .onnx.data), one *classes.json,
                         optionally one .pth (needed for Grad-CAM and for fine-tuning)

A version folder is copied in at registration, hashed, made read-only and never changed
again. Class names and preprocessing settings are part of the version, so switching
weights always switches the labels and input size that go with them. Loading re-checks
every hash, so a truncated copy or a hand-edited file is refused instead of served.

The ModelRegistry protocol is what the server depends on; JsonModelRegistry is the only
implementation. An MLflow-backed one could replace it without touching the API.
"""

import datetime
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import onnxruntime as ort
import timm
import torch
from filelock import FileLock

logger = logging.getLogger("gesture_api.registry")

MANIFEST_NAME = "manifest.json"
VERSION_PATTERN = re.compile(r"^v(\d+)$")
# Writers hold the lock only for a manifest read-modify-write (milliseconds); 30 s means something is stuck.
LOCK_TIMEOUT_S = 30


class RegistryError(Exception):
    """Base class for registry problems the API reports to the caller."""


class RegistryMissing(RegistryError):
    """No manifest yet: nothing has been registered."""


class VersionNotFound(RegistryError):
    """The requested version isn't in the manifest."""


class IntegrityError(RegistryError):
    """A version's files are missing or differ from the hashes recorded at registration."""


class NoRollbackTarget(RegistryError):
    """There is no earlier active version to go back to."""


@dataclass(frozen=True)
class Preprocess:
    """How an uploaded image becomes model input. Stored per version so a rollback restores the matching settings."""
    # Short side the image is resized to; matches infer_sz / train_size in main.ipynb.
    infer_size: int = 288
    # ResNet downsamples by 32, so both sides are cropped to a multiple of it (main.ipynb's resize_img).
    size_divisor: int = 32


@dataclass(frozen=True)
class LoadedModel:
    version: str
    session: ort.InferenceSession
    input_name: str
    class_names: list[str]
    preprocess: Preprocess = Preprocess()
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


# Returns a model folder's .onnx and *classes.json paths, failing fast unless there is exactly one of each.
def model_files(model_dir: Path) -> tuple[Path, Path]:
    onnx_paths = list(model_dir.glob("*.onnx"))
    class_paths = list(model_dir.glob("*classes.json"))
    if len(onnx_paths) != 1 or len(class_paths) != 1:
        raise RegistryError(f"Expected exactly one .onnx and one *classes.json in {model_dir}, "
                            f"found {len(onnx_paths)} and {len(class_paths)}")
    return onnx_paths[0], class_paths[0]


# Loads the ONNX session and class names from a model folder. with_torch also loads the PyTorch copy for Grad-CAM.
def load_model_dir(model_dir: Path, version: str | None = None, with_torch: bool = False,
                   preprocess: Preprocess = Preprocess()) -> LoadedModel:
    onnx_path, classes_path = model_files(model_dir)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    class_names = json.loads(classes_path.read_text())["classes"]
    torch_model = load_torch_model(model_dir, len(class_names)) if with_torch else None
    return LoadedModel(version=version or model_dir.name, session=session, input_name=session.get_inputs()[0].name,
                       class_names=class_names, preprocess=preprocess, torch_model=torch_model)


# Returns the SHA-256 hex digest of a file, read in 1 MB chunks so large checkpoints don't fill memory.
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


# Returns {file name: sha256} for every file in a flat model folder.
def hash_dir(model_dir: Path) -> dict[str, str]:
    entries = sorted(model_dir.iterdir())
    nested = [p.name for p in entries if not p.is_file()]
    if nested:
        raise RegistryError(f"Model folders must be flat; {model_dir} contains {nested}")
    return {p.name: sha256_file(p) for p in entries}


# Writes data as JSON so readers only ever see the old file or the complete new one, never a half-written mix.
def atomic_write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
            f.flush()
            # Force the bytes to disk before the rename; otherwise a power cut could leave the new name pointing at
            # an empty file.
            os.fsync(f.fileno())
        # os.replace is atomic on POSIX: the name switches from the old file to the new one in a single step.
        os.replace(tmp, path)
    except BaseException:
        # A crash mid-write leaves only this temp file behind; the real manifest is untouched.
        tmp.unlink(missing_ok=True)
        raise


# Returns the commit the code is at, or None outside a git checkout (recorded for traceability only).
def current_git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                             capture_output=True, text=True, timeout=5, check=True)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


# Returns the current UTC time as an ISO-8601 string for manifest timestamps.
def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


class ModelRegistry(Protocol):
    """What the server needs from a registry backend."""

    # Returns every registered version's metadata, oldest first.
    def list_versions(self) -> list[dict]: ...

    # Returns one version's metadata, raising VersionNotFound if it isn't registered.
    def get(self, version: str) -> dict: ...

    # Returns the active version's id (None if nothing has been activated yet).
    def active_version(self) -> str | None: ...

    # Makes version the active one and records the switch in history; returns the history record (None if no-op).
    def set_active(self, version: str, by: str) -> dict | None: ...

    # Returns the version that was active before the current one.
    def rollback_target(self) -> str: ...

    # Copies a model folder in as a new immutable version and returns its metadata.
    def register(self, src_dir: Path, **metadata) -> dict: ...

    # Verifies a version's files and loads it.
    def load(self, version: str, with_torch: bool = True) -> LoadedModel: ...

    # Returns a cheap value that changes whenever the registry may have changed, for polling.
    def change_token(self) -> object: ...


class JsonModelRegistry:
    """ModelRegistry backed by manifest.json and version folders on local disk."""

    # Points the registry at its root folder; nothing is created until the first register().
    def __init__(self, root: Path):
        self.root = Path(root)
        self.manifest_path = self.root / MANIFEST_NAME

    # Returns an exclusive lock on the manifest. A fresh FileLock per call so threads in one process exclude each
    # other too (each opens its own file descriptor).
    def _lock(self) -> FileLock:
        return FileLock(str(self.root / f"{MANIFEST_NAME}.lock"), timeout=LOCK_TIMEOUT_S)

    # Reads the manifest; an empty one is returned only if allow_missing (i.e. for the first registration).
    def _read(self, allow_missing: bool = False) -> dict:
        try:
            return json.loads(self.manifest_path.read_text())
        except FileNotFoundError:
            if allow_missing:
                return {"active_version": None, "versions": [], "history": []}
            raise RegistryMissing(f"No model registry at {self.manifest_path}. Register a model first: "
                                  f"python register_model.py <model folder> --activate") from None

    # Finds a version's entry in a manifest dict.
    @staticmethod
    def _entry(manifest: dict, version: str) -> dict:
        for entry in manifest["versions"]:
            if entry["version"] == version:
                return entry
        raise VersionNotFound(f"Unknown model version {version!r}")

    # Returns every registered version's metadata, oldest first.
    def list_versions(self) -> list[dict]:
        return self._read()["versions"]

    # Returns one version's metadata.
    def get(self, version: str) -> dict:
        return self._entry(self._read(), version)

    # Returns the active version's id.
    def active_version(self) -> str | None:
        return self._read()["active_version"]

    # Returns the folder holding a version's files.
    def version_dir(self, version: str) -> Path:
        return self.root / self.get(version)["path"]

    # Returns the manifest's (inode, mtime, size). os.replace always installs a new inode, so every write changes this
    # even on filesystems whose mtime only has 1-second resolution.
    def change_token(self) -> tuple[int, int, int] | None:
        try:
            st = self.manifest_path.stat()
        except FileNotFoundError:
            return None
        return st.st_ino, st.st_mtime_ns, st.st_size

    # Returns the next free version number, skipping numbers used by folders left behind by an interrupted register.
    def _next_number(self, manifest: dict) -> int:
        used = [int(m.group(1)) for e in manifest["versions"] if (m := VERSION_PATTERN.match(e["version"]))]
        used += [int(m.group(1)) for p in self.root.iterdir() if (m := VERSION_PATTERN.match(p.name))]
        return max(used, default=0) + 1

    # Copies src_dir in as a new read-only version folder and appends its manifest entry.
    def register(self, src_dir: Path, *, notes: str = "", metrics: dict | None = None,
                 preprocess: Preprocess = Preprocess(), source: str | None = None,
                 git_commit: str | None = None) -> dict:
        src_dir = Path(src_dir)
        _, classes_path = model_files(src_dir)        # validate before copying 100+ MB
        class_names = json.loads(classes_path.read_text())["classes"]
        pth_paths = list(src_dir.glob("*.pth"))
        self.root.mkdir(parents=True, exist_ok=True)

        # Copy and hash outside the lock (slow), into a hidden folder no reader will ever look at.
        incoming = self.root / f".incoming-{uuid.uuid4().hex}"
        try:
            shutil.copytree(src_dir, incoming)
            files = hash_dir(incoming)
            for name in files:
                (incoming / name).chmod(0o444)    # read-only: a registered version is never edited in place
            with self._lock():
                manifest = self._read(allow_missing=True)
                version = f"v{self._next_number(manifest)}"
                # os.rename refuses to replace a non-empty folder, so an existing version can never be overwritten.
                os.rename(incoming, self.root / version)
                entry = {"version": version, "path": version, "created_at": utc_now(),
                         "arch": pth_paths[0].stem if len(pth_paths) == 1 else None,
                         "num_classes": len(class_names), "class_names_file": classes_path.name,
                         "preprocess": asdict(preprocess), "files": files, "metrics": metrics or {},
                         "notes": notes, "source": source, "git_commit": git_commit}
                manifest["versions"].append(entry)
                atomic_write_json(self.manifest_path, manifest)
        finally:
            # Only still there if something failed before the rename.
            shutil.rmtree(incoming, ignore_errors=True)
        logger.info("Registered model %s from %s", version, src_dir)
        return entry

    # Marks version active and appends {from, to, at, by} to history; returns that record, or None if already active.
    def set_active(self, version: str, by: str) -> dict | None:
        # The lock makes read-change-write one step, so two writers can't each drop the other's history entry.
        with self._lock():
            manifest = self._read()
            self._entry(manifest, version)
            previous = manifest["active_version"]
            if previous == version:
                return None
            record = {"from": previous, "to": version, "at": utc_now(), "by": by}
            manifest["active_version"] = version
            manifest["history"].append(record)
            atomic_write_json(self.manifest_path, manifest)
        return record

    # Returns the version active before the current one, so rollback works like `cd -`.
    def rollback_target(self) -> str:
        history = self._read()["history"]
        if not history or history[-1]["from"] is None:
            raise NoRollbackTarget("No previously active version to roll back to")
        return history[-1]["from"]

    # Raises IntegrityError unless every file recorded for the version exists with the same SHA-256.
    def verify(self, version: str) -> None:
        entry = self.get(version)
        model_dir = self.root / entry["path"]
        for name, expected in entry["files"].items():
            path = model_dir / name
            if not path.is_file():
                raise IntegrityError(f"{version}: {name} is missing")
            # Hashing every load (~0.3 s for 135 MB) catches truncated copies and edited files before they are served.
            if sha256_file(path) != expected:
                raise IntegrityError(f"{version}: {name} doesn't match its registered SHA-256")

    # Verifies a version's files, then loads it with its own class names and preprocessing.
    def load(self, version: str, with_torch: bool = True) -> LoadedModel:
        self.verify(version)
        entry = self.get(version)
        return load_model_dir(self.root / entry["path"], version, with_torch=with_torch,
                              preprocess=Preprocess(**entry["preprocess"]))
