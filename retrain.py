"""Nightly retrain: fine-tune on new human labels, and promote only if the result is no worse.

Run by launchd/cron (see deploy/). Each run:
  1. purges unlabeled feedback older than the retention window;
  2. exits unless at least MIN_NEW_LABELS labels arrived since the last run;
  3. fine-tunes the live model on labeled feedback (train split) mixed with
     replayed HaGRID images, so it doesn't forget the original data;
  4. exports to ONNX and evaluates old vs new through the *serving* preprocessing on
     (a) a fixed HaGRID reference set and (b) held-out labeled feedback;
  5. registers the candidate as a new version in the model registry (rejected ones too,
     so they can still be activated by hand), and makes it the active version only if it
     passes the gate in gate_decision(). A running API picks the change up without a restart.

Usage: python retrain.py [--force]
"""

import argparse
import datetime
import fcntl
import json
import logging
import random
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image

from app import image_to_input
from export_onnx import export_onnx
from feedback_store import RUN_FAILED, RUN_PROMOTED, RUN_REJECTED, RUN_SKIPPED, FeedbackStore
from model_registry import JsonModelRegistry, LoadedModel, current_git_commit, load_model_dir
from train import Sample, fine_tune, hagrid_samples, load_checkpoint, split_hagrid, stable_bucket

logger = logging.getLogger("gesture_retrain")


@dataclass(frozen=True)
class Config:
    feedback_dir: Path = Path("data/feedback")
    models_dir: Path = Path("data/models")
    dataset_dir: Path = Path("data/dataset/hagrid-classification-512p-no-gesture-150k")
    architecture: str = "resnet18d"
    min_new_labels: int = 100
    retention_days: float = 30
    reference_per_class: int = 100      # 19 classes -> 1,900 fixed reference images
    replay_per_label: int = 8           # HaGRID replay images per feedback training image
    min_replay: int = 2000
    feedback_repeat: int = 4            # oversample feedback so ~1/3 of each epoch is real-world data
    epochs: int = 2
    lr: float = 1e-4
    batch_size: int = 32
    num_workers: int = 2                # 8 GB machine: each worker is a full Python process
    max_reference_drop: float = 0.005   # tolerate at most 0.5 pt drop on HaGRID reference accuracy


# Splits labeled feedback into train and a held-out test set (20%) by image hash, so a test image is never trained on.
def split_feedback(samples: list[tuple[str, Sample]]) -> tuple[list[Sample], list[Sample]]:
    train, test = [], []
    for image_id, sample in samples:
        (test if stable_bucket(image_id) < 20 else train).append(sample)
    return train, test


# Returns top-1 accuracy of an ONNX model on samples, using exactly the API's preprocessing.
def evaluate(model: LoadedModel, samples: list[Sample]) -> float | None:
    if not samples:
        return None
    idx = {c: i for i, c in enumerate(model.class_names)}
    correct = 0
    for s in samples:
        pixels = image_to_input(Image.open(s.path), model.preprocess)
        probs = model.session.run(None, {model.input_name: pixels})[0][0]
        correct += int(np.argmax(probs) == idx[s.label])
    return correct / len(samples)


# Decides promotion: no meaningful regression on HaGRID, and no regression on held-out real-world labels.
def gate_decision(current: dict, candidate: dict, max_reference_drop: float) -> tuple[bool, str]:
    if candidate["reference"] < current["reference"] - max_reference_drop:
        return False, (f"reference accuracy dropped {current['reference']:.4f} -> {candidate['reference']:.4f}")
    if current["feedback_test"] is None:
        return False, "no held-out feedback labels yet; can't show the candidate is better on real data"
    if candidate["feedback_test"] < current["feedback_test"]:
        return False, (f"feedback accuracy dropped {current['feedback_test']:.4f} -> {candidate['feedback_test']:.4f}")
    if candidate["feedback_test"] == current["feedback_test"] and candidate["reference"] <= current["reference"]:
        return False, "candidate is not better on either set"
    return True, "passed"


# Builds the training mix: oversampled feedback plus a random HaGRID replay sample.
def training_mix(feedback_train: list[Sample], replay_pool: list[Sample], cfg: Config, rng: random.Random) -> list[Sample]:
    n_replay = min(len(replay_pool), max(cfg.min_replay, cfg.replay_per_label * len(feedback_train)))
    return feedback_train * cfg.feedback_repeat + rng.sample(replay_pool, n_replay)


# Runs one retrain cycle and returns a summary dict; raises only on programmer/infra errors.
def run(cfg: Config, force: bool = False) -> dict:
    store = FeedbackStore(cfg.feedback_dir)
    purged = store.purge(cfg.retention_days)
    new_labels = store.labels_since(store.last_trained_run_started_at())
    logger.info("Purged %d expired images; %d new labels since the last run that trained", purged, new_labels)
    if new_labels < cfg.min_new_labels and not force:
        return {"status": "skipped", "reason": f"{new_labels} new labels < {cfg.min_new_labels}", "purged": purged}

    labeled = store.labeled()
    fb_train, fb_test = split_feedback([(p.id, Sample(store.image_path(p), p.label)) for p in labeled])
    run_id = store.start_run(labels_used=len(labeled))
    candidate_version, metrics, note = None, {}, ""
    staging_dir = None
    # Stays RUN_FAILED unless a path below finishes normally, so a crash never uses up the labels.
    outcome = RUN_FAILED
    try:
        if not fb_train:
            outcome, note = RUN_SKIPPED, "no feedback images in the training split"
            return {"status": outcome, "reason": note}

        registry = JsonModelRegistry(cfg.models_dir)
        current_version = registry.active_version()
        current_dir = registry.version_dir(current_version)
        current = registry.load(current_version, with_torch=False)   # also verifies the files' hashes
        model_cfg = timm.models.get_pretrained_cfg(f"{cfg.architecture}.ra2_in1k").to_dict()
        mean, std = model_cfg["mean"], model_cfg["std"]

        reference, replay = split_hagrid(hagrid_samples(cfg.dataset_dir), cfg.reference_per_class)
        mix = training_mix(fb_train, replay, cfg, random.Random(run_id))
        logger.info("Fine-tuning %s on %d feedback (x%d) + %d replay images; %d held-out feedback, %d reference",
                    current_version, len(fb_train), cfg.feedback_repeat, len(mix) - len(fb_train) * cfg.feedback_repeat,
                    len(fb_test), len(reference))

        model = load_checkpoint(cfg.architecture, len(current.class_names), next(current_dir.glob("*.pth")))
        losses = fine_tune(model, mix, current.class_names, mean, std, epochs=cfg.epochs, lr=cfg.lr,
                           batch_size=cfg.batch_size, num_workers=cfg.num_workers, seed=run_id)

        # Built in a staging folder; the registry copies it in as vN and the staging copy is deleted afterwards.
        staging_dir = cfg.models_dir / "staging" / datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        staging_dir.mkdir(parents=True)
        torch.save(model.state_dict(), staging_dir / f"{cfg.architecture}.pth")
        # Same labels and preprocessing as the parent: the candidate was fine-tuned with exactly these.
        shutil.copy(next(current_dir.glob("*classes.json")), staging_dir)
        export_onnx(model, mean, std, staging_dir / f"{cfg.architecture}.onnx")
        candidate = load_model_dir(staging_dir, "candidate", preprocess=current.preprocess)

        metrics = {
            "current": {"version": current_version, "reference": evaluate(current, reference),
                        "feedback_test": evaluate(current, fb_test)},
            "candidate": {"reference": evaluate(candidate, reference), "feedback_test": evaluate(candidate, fb_test)},
            "train_losses": losses, "feedback_train": len(fb_train), "feedback_test": len(fb_test),
            "config": {k: str(v) for k, v in asdict(cfg).items()},
        }
        promoted, note = gate_decision(metrics["current"], metrics["candidate"], cfg.max_reference_drop)
        (staging_dir / "metrics.json").write_text(json.dumps({**metrics, "promoted": promoted, "note": note},
                                                             indent=2))
        entry = registry.register(
            staging_dir, notes=f"retrain run {run_id} from {current_version}: {note}",
            metrics={"reference_acc": metrics["candidate"]["reference"],
                     "feedback_test_acc": metrics["candidate"]["feedback_test"], "promoted": promoted},
            preprocess=current.preprocess, source=f"retrain run {run_id}", git_commit=current_git_commit())
        candidate_version = entry["version"]
        metrics["candidate"]["version"] = candidate_version
        if promoted:
            registry.set_active(candidate_version, by=f"retrain run {run_id}")
        outcome = RUN_PROMOTED if promoted else RUN_REJECTED
        logger.info("Candidate %s %s: %s | %s", candidate_version, outcome.upper(), note,
                    json.dumps({k: metrics[k] for k in ("current", "candidate")}))
        return {"status": outcome, "reason": note, "version": candidate_version, "metrics": metrics}
    except Exception as exc:
        note = f"failed: {exc!r}"
        logger.exception("Retrain run %d failed", run_id)
        raise
    finally:
        if staging_dir is not None:
            shutil.rmtree(staging_dir, ignore_errors=True)
        store.finish_run(run_id, outcome, candidate_version, metrics, note)


# Parses arguments, takes a lock so overlapping runs can't happen, and runs one cycle.
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="retrain even if fewer than 100 new labels")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    cfg = Config()
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    with open(cfg.models_dir / "retrain.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.warning("Another retrain is running; exiting")
            return 0
        result = run(cfg, force=args.force)
    logger.info("Result: %s %s", result["status"], result.get("reason", ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
