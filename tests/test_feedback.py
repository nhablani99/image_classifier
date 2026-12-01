import io
import random
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import app
from feedback_store import (DISCARDED, LABELED, LOW_CONFIDENCE, PENDING, RANDOM_SAMPLE, RUN_FAILED, RUN_PROMOTED,
                            RUN_REJECTED, RUN_SKIPPED, SKIPPED, FeedbackStore, sampling_reason,
                            uploads_may_be_stored)

ROOT = Path(__file__).resolve().parent.parent
PROBS = {"call": 0.5, "fist": 0.3, "palm": 0.2}


# Encodes a PIL image of the given colour as PNG bytes; distinct colours give distinct ids.
def png_bytes(color=(10, 20, 30), size=(300, 300)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


# Returns a fresh FeedbackStore in a temp dir.
@pytest.fixture
def store(tmp_path):
    return FeedbackStore(tmp_path / "feedback")


# Checks low confidence is always logged and confident predictions only by random sample.
def test_sampling_reason():
    rng = random.Random(0)
    assert sampling_reason(0.59, 0.6, 0.0, rng) == LOW_CONFIDENCE
    assert sampling_reason(0.6, 0.6, 0.0, rng) is None
    assert sampling_reason(0.99, 0.6, 1.0, rng) == RANDOM_SAMPLE


# Checks uploads_may_be_stored agrees with sampling_reason at the extremes: whether anything at all can ever be logged.
@pytest.mark.parametrize("threshold, rate", [(0.0, 0.0), (0.6, 0.0), (0.0, 0.02), (0.6, 0.02)])
def test_uploads_may_be_stored_matches_sampling_reason(threshold, rate):
    rng = random.Random(0)
    # Confidence 0 is the likeliest to be logged; 20,000 draws find a 2% random sample with near certainty.
    ever_logged = any(sampling_reason(0.0, threshold, rate, rng) for _ in range(20000))
    assert uploads_may_be_stored(threshold, rate) is ever_logged


# Checks the random sample rate is roughly honoured.
def test_sampling_rate_is_approximately_respected():
    rng = random.Random(42)
    hits = sum(sampling_reason(0.9, 0.6, 0.02, rng) is not None for _ in range(20000))
    assert 300 < hits < 500


# Checks a logged image is stored by content hash and the same bytes aren't stored twice.
def test_log_prediction_dedupes_by_content(store):
    data = png_bytes()
    image_id = store.log_prediction(data, "png", PROBS, "v1", LOW_CONFIDENCE)
    assert image_id and store.image_path(store.get(image_id)).read_bytes() == data
    assert store.log_prediction(data, "png", PROBS, "v1", LOW_CONFIDENCE) is None
    pred = store.get(image_id)
    assert (pred.pred_class, pred.confidence, pred.status) == ("call", 0.5, PENDING)


# Checks the queue serves oldest first and labeled items leave it.
def test_queue_and_labeling(store):
    a = store.log_prediction(png_bytes((1, 1, 1)), "png", PROBS, "v1", LOW_CONFIDENCE)
    b = store.log_prediction(png_bytes((2, 2, 2)), "png", PROBS, "v1", LOW_CONFIDENCE)
    assert store.next_pending().id == a
    assert store.set_status(a, LABELED, "fist")
    assert store.next_pending().id == b
    assert store.set_status(b, SKIPPED)
    assert store.next_pending() is None
    assert store.counts() == {PENDING: 0, LABELED: 1, SKIPPED: 1, DISCARDED: 0}
    assert [p.label for p in store.labeled()] == ["fist"]


# Checks invalid status/label combinations are rejected.
@pytest.mark.parametrize("status, label", [(LABELED, None), (SKIPPED, "fist"), ("bogus", None)])
def test_set_status_rejects_invalid(store, status, label):
    image_id = store.log_prediction(png_bytes(), "png", PROBS, "v1", LOW_CONFIDENCE)
    with pytest.raises(ValueError):
        store.set_status(image_id, status, label)


# Checks purge deletes old unlabeled/discarded images and their files but keeps labeled ones.
def test_purge_keeps_labeled(store):
    ids = [store.log_prediction(png_bytes((i, i, i)), "png", PROBS, "v1", LOW_CONFIDENCE) for i in range(3)]
    store.set_status(ids[0], LABELED, "palm")
    store.set_status(ids[1], DISCARDED)
    paths = [store.image_path(store.get(i)) for i in ids]
    assert store.purge(30) == 0  # nothing is old yet
    assert store.purge(30, now=paths[0].stat().st_mtime + 31 * 86400) == 2
    assert store.get(ids[0]) and paths[0].exists()
    assert store.get(ids[1]) is None and not paths[1].exists() and not paths[2].exists()


# Checks only runs that trained and evaluated a candidate use up labels; failed and skipped runs leave them new.
@pytest.mark.parametrize("outcome, consumed", [
    (RUN_PROMOTED, True), (RUN_REJECTED, True), (RUN_FAILED, False), (RUN_SKIPPED, False),
])
def test_labels_since_last_trained_run(store, outcome, consumed):
    image_id = store.log_prediction(png_bytes(), "png", PROBS, "v1", LOW_CONFIDENCE)
    store.set_status(image_id, LABELED, "call")
    assert store.labels_since(store.last_trained_run_started_at()) == 1
    run = store.start_run(labels_used=1)
    store.finish_run(run, outcome, "v2", metrics={}, note="test")
    assert store.labels_since(store.last_trained_run_started_at()) == (0 if consumed else 1)


# Checks an unknown run outcome is rejected rather than silently stored.
def test_finish_run_rejects_unknown_outcome(store):
    with pytest.raises(ValueError):
        store.finish_run(store.start_run(labels_used=0), "exploded", None, metrics={}, note="")


# Checks a database created before the outcome column existed is upgraded in place.
def test_store_upgrades_old_retrain_runs_table(tmp_path):
    root = tmp_path / "fb"
    root.mkdir()
    with closing(sqlite3.connect(root / "feedback.db")) as conn:
        conn.execute("CREATE TABLE retrain_runs (id INTEGER PRIMARY KEY AUTOINCREMENT, started_at REAL NOT NULL, "
                     "finished_at REAL, labels_used INTEGER NOT NULL, candidate_version TEXT, "
                     "promoted INTEGER NOT NULL DEFAULT 0, metrics_json TEXT, note TEXT)")
        conn.commit()
    store = FeedbackStore(root)
    store.finish_run(store.start_run(labels_used=0), RUN_REJECTED, "v2", metrics={}, note="")
    assert store.last_trained_run_started_at() > 0


# Yields a client that logs every prediction, so labeling endpoints have something to serve.
@pytest.fixture
def client(tmp_path, monkeypatch, models_dir):
    monkeypatch.setenv("FEEDBACK_DIR", str(tmp_path / "feedback"))
    monkeypatch.setenv("MODELS_DIR", str(models_dir))
    monkeypatch.setenv("LOW_CONFIDENCE_THRESHOLD", "1.01")
    monkeypatch.setenv("RANDOM_LOG_RATE", "0")
    monkeypatch.delenv("LABEL_TOKEN", raising=False)
    with TestClient(app) as c:
        yield c


# Checks a prediction flows through to the labeling queue and a label is saved.
def test_predict_logs_then_label_round_trip(client):
    assert client.post("/predict", files={"file": ("x.png", png_bytes(), "image/png")}).status_code == 200
    item = client.get("/api/feedback/next").json()["item"]
    assert item["reason"] == LOW_CONFIDENCE and len(item["guesses"]) == 3
    assert client.get(item["image_url"]).content == png_bytes()
    assert client.post(f"/api/feedback/{item['id']}", json={"action": "label", "label": "palm"}).status_code == 200
    body = client.get("/api/feedback/next").json()
    assert body["item"] is None and body["counts"][LABELED] == 1


# Checks the label endpoint validates class names, actions and ids.
@pytest.mark.parametrize("payload, status", [
    ({"action": "label", "label": "not_a_class"}, 422),
    ({"action": "label"}, 422),
    ({"action": "explode"}, 422),
])
def test_label_endpoint_validation(client, payload, status):
    client.post("/predict", files={"file": ("x.png", png_bytes(), "image/png")})
    image_id = client.get("/api/feedback/next").json()["item"]["id"]
    assert client.post(f"/api/feedback/{image_id}", json=payload).status_code == status


# Checks labeling an unknown id returns 404.
def test_label_unknown_id(client):
    assert client.post("/api/feedback/nope", json={"action": "skip"}).status_code == 404


# Checks the labeling API requires the token when LABEL_TOKEN is set.
def test_label_token_enforced(client):
    client.app.state.label_token = "secret"
    try:
        assert client.get("/api/feedback/next").status_code == 401
        assert client.get("/api/feedback/next", headers={"X-Label-Token": "secret"}).status_code == 200
        assert client.get("/label").status_code == 200  # the page itself is public; it prompts for the token
    finally:
        client.app.state.label_token = None


# Checks store operations close their SQLite connections (an unclosed one raises ResourceWarning on collection).
def test_store_closes_connections(tmp_path):
    import gc
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        store = FeedbackStore(tmp_path / "fb")
        image_id = store.log_prediction(png_bytes(), "png", PROBS, "v1", LOW_CONFIDENCE)
        store.get(image_id)
        store.counts()
        gc.collect()
    assert not [w for w in caught if issubclass(w.category, ResourceWarning)]


# Child process for the concurrency test: imports the store, says it's ready, waits for "go" on stdin, then opens it.
_OPEN_STORE = """
import sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from feedback_store import FeedbackStore
print("ready", flush=True)
sys.stdin.read(1)
FeedbackStore(Path(sys.argv[2]))
"""


# Opens a FeedbackStore on root from n separate processes released at the same moment; returns their stderr on failure.
def open_store_concurrently(root: Path, n: int) -> list[str]:
    procs = [subprocess.Popen([sys.executable, "-c", _OPEN_STORE, str(ROOT), str(root)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(n)]
    try:
        # Barrier: every child has finished importing before any is released, so they really do start together.
        for proc in procs:
            assert proc.stdout.readline() == b"ready\n"
        for proc in procs:
            proc.stdin.write(b"x")
            proc.stdin.close()
        return [proc.stderr.read().decode() for proc in procs if proc.wait(timeout=60) != 0]
    finally:
        for proc in procs:
            proc.kill()
            proc.wait()


# Checks several workers starting at once on a fresh folder (uvicorn --workers N) all open the store, and it ends in WAL
# mode. Without the init lock, SQLite fails the loser instantly with "database is locked" (39 of 40 trials with 2).
def test_concurrent_first_open_does_not_fail(tmp_path):
    for trial in range(5):
        root = tmp_path / f"trial{trial}"
        failures = open_store_concurrently(root, 4)
        assert not failures, failures[0]
        with closing(sqlite3.connect(root / "feedback.db")) as conn:
            assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
