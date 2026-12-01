import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from conftest import clone_registry, linked_model_src, model_classes, replace_file
from model_manager import ModelLoadError, ModelManager
from model_registry import (IntegrityError, JsonModelRegistry, NoRollbackTarget, Preprocess, RegistryError,
                            RegistryMissing, VersionNotFound)


# Creates a tiny folder shaped like a model version (contents are placeholders; registering doesn't load them).
def fake_model_dir(path: Path, tag: str = "a") -> Path:
    path.mkdir(parents=True)
    (path / "net.onnx").write_bytes(f"onnx-{tag}".encode())
    (path / "net-classes.json").write_text(json.dumps({"classes": ["call", "fist"]}))
    return path


# Returns a registry with n placeholder versions registered (none active).
def fake_registry(tmp_path: Path, n: int) -> JsonModelRegistry:
    registry = JsonModelRegistry(tmp_path / "models")
    for i in range(n):
        registry.register(fake_model_dir(tmp_path / f"src{i}", str(i)))
    return registry


# Checks registering copies the folder, records each file's SHA-256, and leaves the copies read-only.
def test_register_copies_hashes_and_freezes(tmp_path):
    src = fake_model_dir(tmp_path / "src")
    registry = JsonModelRegistry(tmp_path / "models")
    entry = registry.register(src, notes="first", metrics={"val_acc": 0.9}, preprocess=Preprocess(320, 32))
    assert entry["version"] == "v1" and entry["num_classes"] == 2 and entry["preprocess"] == {
        "infer_size": 320, "size_divisor": 32}
    copy = registry.version_dir("v1")
    assert entry["files"]["net.onnx"] == hashlib.sha256(b"onnx-a").hexdigest()
    assert all(not os.access(copy / name, os.W_OK) for name in entry["files"])
    assert (src / "net.onnx").read_bytes() == b"onnx-a"           # source untouched
    assert registry.active_version() is None                        # registering never activates
    assert registry.list_versions() == [entry]


# Checks version ids increase and skip folders left behind by an interrupted registration, so nothing is overwritten.
def test_register_never_reuses_a_version_id(tmp_path):
    registry = fake_registry(tmp_path, 2)
    (registry.root / "v3").mkdir()                                  # orphan from a crash between rename and write
    entry = registry.register(fake_model_dir(tmp_path / "next"))
    assert [e["version"] for e in registry.list_versions()] == ["v1", "v2", "v4"] and entry["version"] == "v4"


# Checks a folder that isn't a model is refused before anything is copied or recorded.
def test_register_rejects_folder_without_model(tmp_path):
    registry = fake_registry(tmp_path, 1)
    (tmp_path / "empty").mkdir()
    with pytest.raises(RegistryError):
        registry.register(tmp_path / "empty")
    assert [e["version"] for e in registry.list_versions()] == ["v1"]
    assert [p.name for p in registry.root.iterdir() if p.is_dir()] == ["v1"]    # no half-copied folder left


# Checks concurrent registrations each get their own version and none is lost from the manifest.
def test_concurrent_registers_keep_every_entry(tmp_path):
    registry = JsonModelRegistry(tmp_path / "models")
    sources = [fake_model_dir(tmp_path / f"src{i}", str(i)) for i in range(8)]
    with ThreadPoolExecutor(8) as pool:
        versions = list(pool.map(lambda src: registry.register(src)["version"], sources))
    assert sorted(versions, key=lambda v: int(v[1:])) == [f"v{i}" for i in range(1, 9)]
    assert len(registry.list_versions()) == 8


# Checks activation is recorded in history and rollback goes back to the previous version, like `cd -`.
def test_set_active_history_and_rollback_target(tmp_path):
    registry = fake_registry(tmp_path, 3)
    with pytest.raises(NoRollbackTarget):
        registry.rollback_target()                                  # nothing active yet
    registry.set_active("v1", by="test")
    with pytest.raises(NoRollbackTarget):
        registry.rollback_target()                                  # v1 had no predecessor
    registry.set_active("v3", by="test")
    assert registry.set_active("v3", by="test") is None             # re-activating is a no-op, not a history entry
    assert registry.rollback_target() == "v1"
    history = json.loads(registry.manifest_path.read_text())["history"]
    assert [(h["from"], h["to"], h["by"]) for h in history] == [(None, "v1", "test"), ("v1", "v3", "test")]


# Checks unknown versions raise VersionNotFound, and a missing manifest raises RegistryMissing.
def test_unknown_version_and_missing_manifest(tmp_path):
    registry = fake_registry(tmp_path, 1)
    with pytest.raises(VersionNotFound):
        registry.set_active("v9", by="test")
    with pytest.raises(VersionNotFound):
        registry.get("v9")
    with pytest.raises(RegistryMissing):
        JsonModelRegistry(tmp_path / "nowhere").active_version()


# Checks a crash at the moment of replacing the manifest leaves the old manifest intact and no temp files behind.
def test_atomic_write_survives_crash(tmp_path, monkeypatch):
    registry = fake_registry(tmp_path, 2)
    registry.set_active("v1", by="test")
    before = registry.manifest_path.read_text()

    # Stands in for the process dying (or the disk failing) right before the rename.
    def crash(src, dst):
        raise OSError("simulated crash")

    monkeypatch.setattr("model_registry.os.replace", crash)
    with pytest.raises(OSError):
        registry.set_active("v2", by="test")
    monkeypatch.undo()
    assert registry.manifest_path.read_text() == before and registry.active_version() == "v1"
    assert not list(registry.root.glob(".*.tmp"))


# Checks the change token moves on every manifest write, which is what other workers poll.
def test_change_token_changes_on_every_write(tmp_path):
    registry = fake_registry(tmp_path, 2)
    tokens = {registry.change_token()}
    registry.set_active("v1", by="test")
    tokens.add(registry.change_token())
    registry.set_active("v2", by="test")
    tokens.add(registry.change_token())
    assert len(tokens) == 3


# Checks loading refuses a version whose file changed or disappeared after registration.
def test_load_refuses_hash_mismatch_and_missing_file(models_dir):
    registry = JsonModelRegistry(models_dir)
    classes = next(registry.version_dir("v1").glob("*classes.json"))
    replace_file(classes, json.dumps({"classes": ["a", "b"]}).encode())   # a hand edit after registration
    with pytest.raises(IntegrityError, match="SHA-256"):
        registry.load("v1")
    classes.unlink()
    with pytest.raises(IntegrityError, match="missing"):
        registry.load("v1")


# Checks a version's own preprocessing and class names come back with it on load.
def test_load_restores_versioned_preprocess_and_labels(registry_template, tmp_path):
    registry = JsonModelRegistry(clone_registry(registry_template, tmp_path / "models"))
    registry.register(linked_model_src(tmp_path / "src", with_pth=False), preprocess=Preprocess(320, 32))
    model = registry.load("v2", with_torch=False)
    assert model.version == "v2" and model.preprocess == Preprocess(320, 32) and len(model.class_names) == 19


# ---- ModelManager: hot swap -------------------------------------------------------------------------------


# Registers a version whose files are intact (hashes match) but whose ONNX file isn't a model; returns its id.
def register_unloadable(models_dir: Path, tmp_path: Path) -> str:
    src = (tmp_path / "broken")
    src.mkdir()
    (src / "net.onnx").write_bytes(b"not onnx")
    (src / "net-classes.json").write_text(json.dumps({"classes": model_classes()}))
    return JsonModelRegistry(models_dir).register(src)["version"]


# Checks activation swaps the served model while a reference taken before the swap keeps working (in-flight request).
def test_activate_swaps_and_inflight_reference_survives(two_version_template, tmp_path):
    registry = JsonModelRegistry(clone_registry(two_version_template, tmp_path / "models"))
    manager = ModelManager(registry)
    in_flight = manager.get()
    assert manager.activate("v2", by="test") == ("v1", "v2", True)
    assert manager.get().version == "v2" and registry.active_version() == "v2"
    assert manager.get().class_names == in_flight.class_names[::-1]
    # The old model object is still fully usable by the request that grabbed it.
    pixels = np.zeros((1, 288, 288, 3), dtype=np.float32)
    assert in_flight.version == "v1" and in_flight.session.run(None, {in_flight.input_name: pixels})[0].shape == (1, 19)


# Checks a version that is intact on disk but can't be loaded is refused and the old one stays live everywhere.
def test_failed_load_keeps_old_model(models_dir, tmp_path):
    broken = register_unloadable(models_dir, tmp_path)
    registry = JsonModelRegistry(models_dir)
    manager = ModelManager(registry)
    with pytest.raises(ModelLoadError):
        manager.activate(broken, by="test")
    assert manager.get().version == "v1" and registry.active_version() == "v1"


# Checks a label file that doesn't match the weights (18 names for 19 outputs) fails the smoke test.
def test_smoke_test_rejects_mismatched_labels(models_dir, tmp_path):
    src = linked_model_src(tmp_path / "src", classes=model_classes()[:-1], with_pth=False)
    mismatched = JsonModelRegistry(models_dir).register(src)["version"]
    manager = ModelManager(JsonModelRegistry(models_dir))
    with pytest.raises(ModelLoadError):
        manager.activate(mismatched, by="test")
    assert manager.get().version == "v1"


# Checks a corrupted version is refused by the manager before it is loaded or recorded.
def test_activate_refuses_corrupted_version(two_version_template, tmp_path):
    registry = JsonModelRegistry(clone_registry(two_version_template, tmp_path / "models"))
    replace_file(next(registry.version_dir("v2").glob("*classes.json")), b"tampered")
    manager = ModelManager(registry)
    with pytest.raises(IntegrityError):
        manager.activate("v2", by="test")
    assert manager.get().version == "v1" and registry.active_version() == "v1"


# Checks a switch made by another process (CLI, retrain.py, another worker) is picked up in the background.
def test_external_switch_reloads_in_background(two_version_template, tmp_path):
    root = clone_registry(two_version_template, tmp_path / "models")
    manager = ModelManager(JsonModelRegistry(root))
    JsonModelRegistry(root).set_active("v2", by="another worker")
    manager.get()                       # notices the change and starts the reload without waiting for it
    manager.wait_for_reload(timeout=60)
    assert manager.get().version == "v2"


# Checks a broken version activated elsewhere doesn't replace the working model in this process.
def test_external_switch_to_broken_version_keeps_old_model(models_dir, tmp_path):
    broken = register_unloadable(models_dir, tmp_path)
    manager = ModelManager(JsonModelRegistry(models_dir))
    JsonModelRegistry(models_dir).set_active(broken, by="another worker")
    manager.get()
    manager.wait_for_reload(timeout=60)
    assert manager.get().version == "v1"


# Checks startup fails fast, rather than serving nothing, when there's no registry yet.
def test_manager_requires_registry(tmp_path):
    with pytest.raises(RegistryMissing):
        ModelManager(JsonModelRegistry(tmp_path / "models"))
