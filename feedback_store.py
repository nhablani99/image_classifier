"""Storage for logged predictions and the labels a human gives them.

Images live on disk named by the SHA-256 of their bytes (so duplicate uploads are
stored once and the client's filename is never kept); metadata lives in SQLite.
SQLite is used in WAL mode so the API can keep writing while retrain.py reads.
"""

import hashlib
import json
import random
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from filelock import FileLock

PENDING, LABELED, SKIPPED, DISCARDED = "pending", "labeled", "skipped", "discarded"

LOW_CONFIDENCE, RANDOM_SAMPLE = "low_confidence", "random_sample"

RUN_PROMOTED, RUN_REJECTED, RUN_FAILED, RUN_SKIPPED = "promoted", "rejected", "failed", "skipped"
RUN_OUTCOMES = (RUN_PROMOTED, RUN_REJECTED, RUN_FAILED, RUN_SKIPPED)
# Only these runs actually trained on their labels; after a failed or skipped run the same labels are retried.
TRAINED_OUTCOMES = (RUN_PROMOTED, RUN_REJECTED)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id            TEXT PRIMARY KEY,      -- sha256 of image bytes
    ext           TEXT NOT NULL,
    created_at    REAL NOT NULL,
    model_version TEXT NOT NULL,
    pred_class    TEXT NOT NULL,
    confidence    REAL NOT NULL,
    probs_json    TEXT NOT NULL,
    reason        TEXT NOT NULL,         -- low_confidence | random_sample
    status        TEXT NOT NULL DEFAULT 'pending',
    label         TEXT,
    labeled_at    REAL
);
CREATE INDEX IF NOT EXISTS idx_predictions_status ON predictions(status, created_at);
CREATE TABLE IF NOT EXISTS retrain_runs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at        REAL NOT NULL,
    finished_at       REAL,
    labels_used       INTEGER NOT NULL,
    candidate_version TEXT,
    promoted          INTEGER NOT NULL DEFAULT 0,
    metrics_json      TEXT,
    note              TEXT,
    outcome           TEXT                   -- promoted | rejected | failed | skipped; NULL while running
);
"""


@dataclass(frozen=True)
class Prediction:
    id: str
    ext: str
    created_at: float
    model_version: str
    pred_class: str
    confidence: float
    probs: dict[str, float]
    reason: str
    status: str
    label: str | None
    labeled_at: float | None


# Decides whether a prediction should be logged, returning the reason or None.
def sampling_reason(confidence: float, threshold: float, random_rate: float, rng: random.Random) -> str | None:
    if confidence < threshold:
        return LOW_CONFIDENCE
    # Confident predictions are sampled too, otherwise confident mistakes are never seen.
    if rng.random() < random_rate:
        return RANDOM_SAMPLE
    return None


# Returns whether sampling_reason can log anything with these settings (confidence is never below 0, and
# rng.random() is never below 0), so the upload page's privacy notice can say truthfully whether photos are kept.
def uploads_may_be_stored(threshold: float, random_rate: float) -> bool:
    return threshold > 0 or random_rate > 0


class FeedbackStore:
    # Opens (creating if needed) the database and image folder under root.
    def __init__(self, root: Path):
        self.root = Path(root)
        self.images_dir = self.root / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "feedback.db"
        # One process at a time sets the database up. Several uvicorn workers starting together on a fresh database
        # would otherwise all switch it to WAL at once: each holds a read lock while waiting for the others' to go,
        # so SQLite fails all but one instantly with "database is locked", ignoring the busy timeout (waiting could
        # never succeed). The first process through converts it; for the rest the WAL pragma is a lock-free no-op.
        # The lock also stops two processes both adding the outcome column below.
        with FileLock(str(self.root / "feedback.db.init.lock"), timeout=30), self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)
            # Databases created before the outcome column existed need it added; CREATE TABLE IF NOT EXISTS won't.
            if "outcome" not in {row["name"] for row in conn.execute("PRAGMA table_info(retrain_runs)")}:
                conn.execute("ALTER TABLE retrain_runs ADD COLUMN outcome TEXT")

    # Yields a short-lived connection that commits on success, rolls back on error, and is always closed.
    # One per call keeps this safe across FastAPI worker threads. (sqlite3's own `with conn:` commits but never closes.)
    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    # Converts a database row into a Prediction.
    @staticmethod
    def _to_prediction(row: sqlite3.Row) -> Prediction:
        d = dict(row)
        d["probs"] = json.loads(d.pop("probs_json"))
        return Prediction(**d)

    # Returns the on-disk path of a stored image.
    def image_path(self, pred: Prediction) -> Path:
        return self.images_dir / f"{pred.id}.{pred.ext}"

    # Stores the image and its prediction; returns the id, or None if this image was already logged.
    def log_prediction(self, image_bytes: bytes, ext: str, probs: dict[str, float],
                       model_version: str, reason: str) -> str | None:
        image_id = hashlib.sha256(image_bytes).hexdigest()
        pred_class = max(probs, key=probs.get)
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO predictions (id, ext, created_at, model_version, pred_class, "
                "confidence, probs_json, reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (image_id, ext, time.time(), model_version, pred_class, probs[pred_class],
                 json.dumps(probs), reason))
            if cur.rowcount == 0:
                return None
        # Write the file after the row exists; a crash in between leaves a row that purge cleans up.
        path = self.images_dir / f"{image_id}.{ext}"
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(image_bytes)
        tmp.replace(path)
        return image_id

    # Fetches one prediction by id, or None.
    def get(self, image_id: str) -> Prediction | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM predictions WHERE id = ?", (image_id,)).fetchone()
        return self._to_prediction(row) if row else None

    # Returns the oldest pending prediction (closest to expiring), or None when the queue is empty.
    def next_pending(self, exclude: tuple[str, ...] = ()) -> Prediction | None:
        placeholders = ",".join("?" * len(exclude))
        where = f"AND id NOT IN ({placeholders})" if exclude else ""
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT * FROM predictions WHERE status = ? {where} ORDER BY created_at LIMIT 1",
                (PENDING, *exclude)).fetchone()
        return self._to_prediction(row) if row else None

    # Records a human decision; label is required for LABELED and must be None otherwise.
    def set_status(self, image_id: str, status: str, label: str | None = None) -> bool:
        if status not in (LABELED, SKIPPED, DISCARDED):
            raise ValueError(f"Invalid status {status!r}")
        if (status == LABELED) != (label is not None):
            raise ValueError("A label is required exactly when status is 'labeled'")
        with self._connect() as conn:
            cur = conn.execute("UPDATE predictions SET status = ?, label = ?, labeled_at = ? WHERE id = ?",
                               (status, label, time.time(), image_id))
        return cur.rowcount == 1

    # Counts predictions per status, for the labeling page and retrain decisions.
    def counts(self) -> dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute("SELECT status, COUNT(*) FROM predictions GROUP BY status").fetchall()
        return {PENDING: 0, LABELED: 0, SKIPPED: 0, DISCARDED: 0, **{s: n for s, n in rows}}

    # Returns every labeled prediction, oldest label first.
    def labeled(self) -> list[Prediction]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE status = ? ORDER BY labeled_at",
                                (LABELED,)).fetchall()
        return [self._to_prediction(r) for r in rows]

    # Counts labels added after the given timestamp.
    def labels_since(self, since: float) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM predictions WHERE status = ? AND labeled_at > ?",
                                (LABELED, since)).fetchone()[0]

    # Deletes unlabeled (pending/skipped) and discarded images older than max_age_days; labeled ones are kept as training data.
    def purge(self, max_age_days: float, now: float | None = None) -> int:
        cutoff = (now or time.time()) - max_age_days * 86400
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE status != ? AND created_at < ?",
                                (LABELED, cutoff)).fetchall()
            for row in rows:
                self.image_path(self._to_prediction(row)).unlink(missing_ok=True)
            conn.execute("DELETE FROM predictions WHERE status != ? AND created_at < ?", (LABELED, cutoff))
        return len(rows)

    # Records the start of a retrain run and returns its id.
    def start_run(self, labels_used: int) -> int:
        with self._connect() as conn:
            return conn.execute("INSERT INTO retrain_runs (started_at, labels_used) VALUES (?, ?)",
                                (time.time(), labels_used)).lastrowid

    # Records how a retrain run ended; outcome must be one of RUN_OUTCOMES.
    def finish_run(self, run_id: int, outcome: str, candidate_version: str | None, metrics: dict, note: str) -> None:
        if outcome not in RUN_OUTCOMES:
            raise ValueError(f"Invalid run outcome {outcome!r}")
        with self._connect() as conn:
            conn.execute("UPDATE retrain_runs SET finished_at = ?, outcome = ?, candidate_version = ?, promoted = ?, "
                         "metrics_json = ?, note = ? WHERE id = ?",
                         (time.time(), outcome, candidate_version, int(outcome == RUN_PROMOTED),
                          json.dumps(metrics), note, run_id))

    # Returns the start time of the most recent run that trained on its labels (promoted or rejected), or 0 if none.
    def last_trained_run_started_at(self) -> float:
        placeholders = ",".join("?" * len(TRAINED_OUTCOMES))
        with self._connect() as conn:
            row = conn.execute(f"SELECT MAX(started_at) FROM retrain_runs WHERE outcome IN ({placeholders})",
                               TRAINED_OUTCOMES).fetchone()
        return row[0] or 0.0
