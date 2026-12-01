import json
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from feedback_store import LABELED, LOW_CONFIDENCE, FeedbackStore
from model_registry import JsonModelRegistry
from retrain import Config, gate_decision, run, split_feedback, training_mix
from train import Sample, SampleDataset, split_hagrid, stable_bucket

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "data" / "2026-11-27_03-12-17"
CLASSES = json.loads(next(MODEL_DIR.glob("*classes.json")).read_text())["classes"]


# Builds Samples with predictable names for split tests.
def fake_samples(n: int, label: str = "call") -> list[Sample]:
    return [Sample(Path(f"{label}/{i:05d}.jpeg"), label) for i in range(n)]


# Checks fine-tuning sees feedback photos upright (as they were labeled in the browser), not as stored sideways.
def test_sample_dataset_applies_exif_orientation(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation 6: rotate 90° clockwise to display
    path = tmp_path / "phone.jpg"
    Image.new("RGB", (480, 320)).save(path, exif=exif)
    img, _ = SampleDataset([Sample(path, "call")], {"call": 0}, tfms=lambda im: im)[0]
    assert img.size == (320, 480)


# Checks stable_bucket is deterministic and roughly uniform.
def test_stable_bucket_is_deterministic_and_spread():
    assert stable_bucket("abc") == stable_bucket("abc")
    buckets = [stable_bucket(str(i)) for i in range(10000)]
    assert 800 < sum(b < 10 for b in buckets) < 1200


# Checks the reference set is capped per class, disjoint from replay, and identical across calls.
def test_split_hagrid_is_fixed_and_disjoint():
    samples = fake_samples(2000, "call") + fake_samples(2000, "fist")
    ref, replay = split_hagrid(samples, per_class=50)
    assert sum(s.label == "call" for s in ref) == 50 and sum(s.label == "fist" for s in ref) == 50
    assert not {s.path for s in ref} & {s.path for s in replay}
    assert all(stable_bucket(s.path.name) >= 10 for s in replay)
    assert split_hagrid(list(reversed(samples)), per_class=50) == (ref, replay)


# Checks feedback splits by id hash so the same image always lands in the same split.
def test_split_feedback_by_hash():
    items = [(f"{i:064x}", Sample(Path(f"{i}.png"), "call")) for i in range(1000)]
    train, test = split_feedback(items)
    assert 150 < len(test) < 250 and len(train) + len(test) == 1000
    assert split_feedback(items[:500])[1] == [s for s in test if int(s.path.stem) < 500]


# Checks the mix oversamples feedback and replays at least min_replay HaGRID images.
def test_training_mix_proportions():
    cfg = Config(feedback_repeat=4, replay_per_label=8, min_replay=100)
    mix = training_mix(fake_samples(20, "fist"), fake_samples(1000), cfg, random.Random(0))
    assert sum(s.label == "fist" for s in mix) == 80 and sum(s.label == "call" for s in mix) == 160


@pytest.mark.parametrize("current, candidate, expected", [
    ({"reference": 0.99, "feedback_test": 0.70}, {"reference": 0.99, "feedback_test": 0.80}, True),
    ({"reference": 0.99, "feedback_test": 0.70}, {"reference": 0.987, "feedback_test": 0.80}, True),   # within 0.5pt
    ({"reference": 0.99, "feedback_test": 0.70}, {"reference": 0.98, "feedback_test": 0.90}, False),   # forgot HaGRID
    ({"reference": 0.99, "feedback_test": 0.70}, {"reference": 0.995, "feedback_test": 0.60}, False),  # worse on real data
    ({"reference": 0.99, "feedback_test": 0.70}, {"reference": 0.99, "feedback_test": 0.70}, False),   # no better
    ({"reference": 0.99, "feedback_test": None}, {"reference": 0.995, "feedback_test": None}, False),  # no evidence
])
# Checks the promotion gate's rules.
def test_gate_decision(current, candidate, expected):
    assert gate_decision(current, candidate, 0.005)[0] is expected


# Builds a tiny HaGRID-shaped dataset and a feedback store with labeled images, and returns a matching Config.
@pytest.fixture
def tiny_env(tmp_path, models_dir):
    rng = np.random.default_rng(0)
    dataset = tmp_path / "dataset"
    for c in CLASSES:
        (dataset / c).mkdir(parents=True)
        for i in range(12):
            Image.fromarray(rng.integers(0, 256, (64, 48, 3), dtype=np.uint8)).save(dataset / c / f"{c}{i}.jpeg")
    store = FeedbackStore(tmp_path / "feedback")
    for i in range(12):
        buf = Image.fromarray(rng.integers(0, 256, (80, 60, 3), dtype=np.uint8))
        path = tmp_path / f"fb{i}.png"
        buf.save(path)
        image_id = store.log_prediction(path.read_bytes(), "png", {"call": 0.4, "fist": 0.6}, "v0", LOW_CONFIDENCE)
        store.set_status(image_id, LABELED, CLASSES[i % len(CLASSES)])
    return replace(Config(), feedback_dir=tmp_path / "feedback", models_dir=models_dir, dataset_dir=dataset, min_new_labels=10,
                   reference_per_class=5, min_replay=20, epochs=1, batch_size=8, num_workers=0), store


# Checks a run is skipped when there are too few new labels.
def test_run_skips_below_label_threshold(tiny_env):
    cfg, _ = tiny_env
    result = run(replace(cfg, min_new_labels=1000))
    assert result["status"] == "skipped"


# Checks a run that crashes mid-way leaves its labels counted as new, so the next run retries instead of skipping.
def test_failed_run_does_not_consume_labels(tiny_env, monkeypatch):
    cfg, _ = tiny_env

    # Stands in for fine-tuning failing partway, e.g. MPS running out of memory.
    def crash(*args, **kwargs):
        raise RuntimeError("simulated out of memory")

    monkeypatch.setattr("retrain.fine_tune", crash)
    with pytest.raises(RuntimeError):
        run(cfg)
    # Still broken, but the second run must try again rather than skip with "0 new labels".
    with pytest.raises(RuntimeError):
        run(cfg)


# Checks the "no training split" early exit doesn't use up labels either.
def test_run_without_training_split_does_not_consume_labels(tiny_env, monkeypatch):
    cfg, _ = tiny_env
    monkeypatch.setattr("retrain.split_feedback", lambda samples: ([], [s for _, s in samples]))
    first, second = run(cfg), run(cfg)
    assert first["status"] == second["status"] == "skipped"
    assert first["reason"] == second["reason"] == "no feedback images in the training split"


# Runs a full retrain cycle end to end on CPU and checks the artifacts and bookkeeping.
def test_run_end_to_end(tiny_env, monkeypatch):
    cfg, store = tiny_env
    monkeypatch.setattr("train.pick_device", lambda: torch.device("cpu"))
    result = run(cfg)
    assert result["status"] in ("promoted", "rejected")
    # Promoted or not, the candidate is registered as the next version, with its files and metrics.
    registry = JsonModelRegistry(cfg.models_dir)
    assert result["version"] == "v2" and registry.get("v2")["metrics"]["promoted"] == (result["status"] == "promoted")
    out_dir = registry.version_dir("v2")
    assert (out_dir / "resnet18d.onnx").exists() and (out_dir / "resnet18d.pth").exists()
    metrics = json.loads((out_dir / "metrics.json").read_text())
    assert metrics["feedback_train"] + metrics["feedback_test"] == 12
    # Only a candidate that passed the gate goes live; the staging copy is cleaned up either way.
    assert registry.active_version() == ("v2" if result["status"] == "promoted" else "v1")
    assert not any((cfg.models_dir / "staging").iterdir())
    # The labels have been consumed, so an immediate second run is skipped.
    assert run(cfg)["status"] == "skipped"


# Checks importing train.py leaves logging enabled, so retrain.log isn't silently empty.
def test_importing_train_keeps_info_logging_enabled():
    import subprocess
    import sys
    code = "import logging, train; print(logging.root.manager.disable)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "0"
