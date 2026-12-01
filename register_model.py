"""Register a trained model folder as a new, immutable version in the model registry.

The folder needs one .onnx (plus its .onnx.data if exported with external weights) and
one *classes.json; a .pth alongside enables Grad-CAM and fine-tuning. The files are
copied to <models dir>/vN/, hashed and made read-only; the source folder is untouched.

Usage:
  python register_model.py data/2026-11-27_03-12-17 --notes "notebook baseline" --activate

With --activate the new version is loaded and smoke-tested first, then made active. A
running API notices the change and swaps to it without a restart.
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from model_manager import smoke_test
from model_registry import JsonModelRegistry, Preprocess, RegistryError, current_git_commit

logger = logging.getLogger("gesture_register")


# Collects whatever training metrics the folder already holds (the notebook's or retrain.py's) for the manifest.
def read_metrics(src_dir: Path) -> dict:
    metadata = src_dir / "training_metadata.json"
    if metadata.exists():
        data = json.loads(metadata.read_text())
        return {"val_acc": data.get("metric_value"), "valid_loss": data.get("valid_loss"), "epochs": data.get("epoch")}
    metrics = src_dir / "metrics.json"
    if metrics.exists():
        candidate = json.loads(metrics.read_text()).get("candidate", {})
        return {"reference_acc": candidate.get("reference"), "feedback_test_acc": candidate.get("feedback_test")}
    return {}


# Parses arguments, registers the folder, and optionally activates the new version after a smoke test.
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("src_dir", type=Path, help="model folder to register")
    parser.add_argument("--models-dir", type=Path, default=Path(os.environ.get("MODELS_DIR", "data/models")),
                        help="registry root (default: $MODELS_DIR or data/models)")
    parser.add_argument("--notes", default="", help="free-text note stored with the version")
    parser.add_argument("--infer-size", type=int, default=Preprocess.infer_size,
                        help="short side images are resized to before inference (default: %(default)s)")
    parser.add_argument("--size-divisor", type=int, default=Preprocess.size_divisor,
                        help="crop both sides to a multiple of this (default: %(default)s)")
    parser.add_argument("--activate", action="store_true", help="make the new version live after a smoke test")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    registry = JsonModelRegistry(args.models_dir)
    try:
        entry = registry.register(args.src_dir, notes=args.notes, metrics=read_metrics(args.src_dir),
                                  preprocess=Preprocess(args.infer_size, args.size_divisor),
                                  source=str(args.src_dir), git_commit=current_git_commit())
    except RegistryError as exc:
        logger.error("Not registered: %s", exc)
        return 1
    print(json.dumps(entry, indent=2))
    if args.activate:
        version = entry["version"]
        try:
            # Same check the API runs, so the registry never points at a version the server would refuse.
            smoke_test(registry.load(version))
        except Exception:
            logger.exception("%s is registered but failed its smoke test; not activated", version)
            return 1
        registry.set_active(version, by="register_model.py")
        logger.info("Activated %s", version)
    return 0


if __name__ == "__main__":
    sys.exit(main())
