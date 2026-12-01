import json
import os
import shutil
from pathlib import Path

import pytest

from model_registry import JsonModelRegistry

ROOT = Path(__file__).resolve().parent.parent
# The trained model most tests load. It's gitignored (~135 MB); CI downloads it from a GitHub Release (see README).
MODEL_DIR = ROOT / "data" / "2026-11-27_03-12-17"


# Returns the trained model folder, skipping the test if it isn't there, or failing if REQUIRE_MODEL is set (CI),
# so a broken download can't quietly skip two thirds of the suite.
@pytest.fixture(scope="session")
def trained_model_dir() -> Path:
    if not MODEL_DIR.is_dir():
        message = f"Trained model not found at {MODEL_DIR}; see README 'Tests'"
        if os.environ.get("REQUIRE_MODEL"):
            pytest.fail(message)
        pytest.skip(message)
    return MODEL_DIR


# Clones a prepared registry folder to dest, so each test can switch versions without affecting others.
# Version files are hard-linked, not copied (they're 135 MB per version): that's safe because registered files are
# read-only and the manifest is always replaced, never edited in place. Tests that corrupt a file must replace it
# too (see replace_file), or they would corrupt the shared template.
def clone_registry(template: Path, dest: Path) -> Path:
    shutil.copytree(template, dest, copy_function=os.link)
    return dest


# Replaces a file with new contents as a new file, leaving any hard-linked twin untouched.
def replace_file(path: Path, data: bytes) -> None:
    path.unlink()
    path.write_bytes(data)


# Builds a model source folder from the real model's weights (hard-linked; never written) plus a fresh classes
# file, so tests can register variants without copying 135 MB each time.
def linked_model_src(dest: Path, classes: list[str] | None = None, with_pth: bool = True) -> Path:
    dest.mkdir(parents=True)
    for path in MODEL_DIR.iterdir():
        # Skip the classes file (written fresh below) and training metadata; optionally the PyTorch weights.
        if path.suffix == ".json" or (path.suffix == ".pth" and not with_pth):
            continue
        os.link(path, dest / path.name)
    original = json.loads(next(MODEL_DIR.glob("*classes.json")).read_text())["classes"]
    (dest / "model-classes.json").write_text(json.dumps({"classes": original if classes is None else classes}))
    return dest


# Returns the real model's class names.
def model_classes() -> list[str]:
    return json.loads(next(MODEL_DIR.glob("*classes.json")).read_text())["classes"]


# Registers the real trained model once per test session as v1 (active), for tests to clone.
@pytest.fixture(scope="session")
def registry_template(tmp_path_factory, trained_model_dir) -> Path:
    root = tmp_path_factory.mktemp("registry_template") / "models"
    registry = JsonModelRegistry(root)
    registry.register(MODEL_DIR, notes="test baseline")
    registry.set_active("v1", by="test setup")
    return root


# Adds v2 to a copy of the template: the same weights with the class list reversed. Its predictions are
# distinguishable from v1's (different labels for the same output index) without a slow ONNX export, which is
# exactly what proves labels travel with the version on activate and rollback.
@pytest.fixture(scope="session")
def two_version_template(registry_template, tmp_path_factory) -> Path:
    root = clone_registry(registry_template, tmp_path_factory.mktemp("two_versions") / "models")
    src = linked_model_src(tmp_path_factory.mktemp("v2_src") / "src", classes=model_classes()[::-1])
    JsonModelRegistry(root).register(src, notes="reversed labels")
    return root


# Yields a per-test registry root holding v1 (active).
@pytest.fixture
def models_dir(registry_template, tmp_path) -> Path:
    return clone_registry(registry_template, tmp_path / "models")
