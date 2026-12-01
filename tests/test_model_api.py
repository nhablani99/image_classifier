"""End-to-end model versioning through the HTTP API, all inside one running app (no restarts).

v1 is the real model; v2 is the same weights with the class list reversed (see conftest),
so the label a prediction carries tells us exactly which version, with which labels, served it.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import app
from conftest import clone_registry, replace_file
from model_registry import JsonModelRegistry

SAMPLE_IMAGE = Path(__file__).resolve().parent.parent / "pexels-elina-volkova-16191659.jpg"
ADMIN = {"X-Admin-Key": "test-admin-key"}


# Yields a client whose registry holds v1 (active) and v2, with the admin key configured.
@pytest.fixture
def client(two_version_template, tmp_path, monkeypatch):
    monkeypatch.setenv("MODELS_DIR", str(clone_registry(two_version_template, tmp_path / "models")))
    monkeypatch.setenv("FEEDBACK_DIR", str(tmp_path / "feedback"))
    monkeypatch.setenv("RANDOM_LOG_RATE", "0")
    monkeypatch.setenv("LOW_CONFIDENCE_THRESHOLD", "0")
    monkeypatch.setenv("ADMIN_API_KEY", ADMIN["X-Admin-Key"])
    with TestClient(app) as c:
        yield c


# Classifies the sample photo without Grad-CAM and returns (model_version, top class, top confidence).
def predict(client) -> tuple[str, str, float]:
    resp = client.post("/predict?top_k=1&explain=false",
                       files={"file": ("p.jpg", SAMPLE_IMAGE.read_bytes(), "image/jpeg")})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    return body["model_version"], body["predictions"][0]["class"], body["predictions"][0]["confidence"]


# Returns {version: class names} from the registry, to work out which label each version should give.
def class_names_by_version(client) -> dict[str, list[str]]:
    root = client.app.state.registry.root
    return {v: json.loads(next((root / v).glob("*classes.json")).read_text())["classes"] for v in ("v1", "v2")}


# Checks the listing marks the active version and /models/active describes the served one, labels and preprocessing.
def test_list_and_active(client):
    body = client.get("/models").json()
    assert body["active_version"] == "v1"
    assert [(v["version"], v["active"]) for v in body["versions"]] == [("v1", True), ("v2", False)]
    active = client.get("/models/active").json()
    assert active["version"] == "v1" and active["registry_active_version"] == "v1"
    assert active["num_classes"] == 19 and active["preprocess"] == {"infer_size": 288, "size_divisor": 32}


# Checks predict -> activate v2 -> predict -> rollback -> predict, all without a restart, with labels following
# the version each time.
def test_hot_swap_and_rollback_without_restart(client):
    names = class_names_by_version(client)
    version, top_v1, conf_v1 = predict(client)
    assert (version, top_v1) == ("v1", "mute")
    v2_label = names["v2"][names["v1"].index(top_v1)]           # same output neuron, v2's label for it

    resp = client.post("/models/activate", json={"version": "v2"}, headers=ADMIN)
    assert resp.status_code == 200 and resp.json() == {"active_version": "v2", "previous_version": "v1",
                                                       "changed": True}
    version, top, conf = predict(client)
    assert (version, top) == ("v2", v2_label) and conf == pytest.approx(conf_v1)
    assert client.get("/models/active").json()["version"] == "v2"

    resp = client.post("/models/rollback", headers=ADMIN)
    assert resp.status_code == 200 and resp.json()["active_version"] == "v1"
    assert predict(client)[:2] == ("v1", "mute")
    history = json.loads(client.app.state.registry.manifest_path.read_text())["history"]
    assert [(h["from"], h["to"]) for h in history[-2:]] == [("v1", "v2"), ("v2", "v1")]


# Checks a successful switch is logged at INFO with who, from and to (dropped before the app configured logging).
def test_successful_switch_is_logged(client, caplog):
    assert client.post("/models/activate", json={"version": "v2"}, headers=ADMIN).status_code == 200
    switch_logs = [r for r in caplog.records if r.name == "gesture_api" and "Model activate by api" in r.getMessage()]
    assert len(switch_logs) == 1 and switch_logs[0].levelname == "INFO"
    assert "v1 -> v2 succeeded" in switch_logs[0].getMessage()


# Checks activating the version already live succeeds without a history entry.
def test_activate_current_version_is_noop(client):
    resp = client.post("/models/activate", json={"version": "v1"}, headers=ADMIN)
    assert resp.status_code == 200 and resp.json()["changed"] is False


# Checks an unregistered version is 404 and a malformed id is rejected by validation.
@pytest.mark.parametrize("version, status", [("v99", 404), ("../v1", 422), ("", 422)])
def test_activate_unknown_or_invalid_version(client, version, status):
    assert client.post("/models/activate", json={"version": version}, headers=ADMIN).status_code == status
    assert predict(client)[0] == "v1"


# Checks a corrupted version is refused with 409 and the old model keeps serving.
def test_activate_corrupted_version_is_refused(client):
    path = next((client.app.state.registry.root / "v2").glob("*classes.json"))
    replace_file(path, json.dumps({"classes": ["tampered"] * 19}).encode())
    resp = client.post("/models/activate", json={"version": "v2"}, headers=ADMIN)
    assert resp.status_code == 409 and "SHA-256" in resp.json()["detail"]
    assert predict(client)[:2] == ("v1", "mute") and client.get("/models").json()["active_version"] == "v1"


# Checks rollback with no earlier version is 409.
def test_rollback_without_history(client):
    assert client.post("/models/rollback", headers=ADMIN).status_code == 409


# Checks write endpoints need the right key (401), while the read endpoints stay open.
# The bytes case is a non-ASCII key, which hmac.compare_digest would reject as str with a 500 if not encoded first.
@pytest.mark.parametrize("headers", [{}, {"X-Admin-Key": "wrong"}, {"X-Admin-Key": "tést".encode("latin-1")}])
def test_write_endpoints_require_admin_key(client, headers):
    assert client.post("/models/activate", json={"version": "v2"}, headers=headers).status_code == 401
    assert client.post("/models/rollback", headers=headers).status_code == 401
    assert client.get("/models").status_code == 200 and client.get("/models/active").status_code == 200
    assert predict(client)[0] == "v1"


# Checks the write endpoints are disabled (503), not open, when no admin key is configured.
def test_write_endpoints_disabled_without_configured_key(client):
    client.app.state.admin_key = None
    assert client.post("/models/activate", json={"version": "v2"}, headers=ADMIN).status_code == 503
    assert client.post("/models/rollback", headers=ADMIN).status_code == 503


# Checks predictions fired while versions are being switched all succeed, and each carries the label its own
# version gives (never v1's weights with v2's labels, or the reverse).
def test_predictions_during_switches_are_consistent(client):
    names = class_names_by_version(client)
    expected = {"v1": "mute", "v2": names["v2"][names["v1"].index("mute")]}

    # Toggles v1 <-> v2 while predictions run; returns the status codes.
    def switcher() -> list[int]:
        return [client.post("/models/activate", json={"version": v}, headers=ADMIN).status_code
                for v in ["v2", "v1"] * 3]

    with ThreadPoolExecutor(8) as pool:
        switches = pool.submit(switcher)
        results = list(pool.map(lambda _: predict(client), range(40)))
    assert switches.result() == [200] * 6
    assert all(top == expected[version] for version, top, _ in results), results
    assert {version for version, _, _ in results} <= {"v1", "v2"}
    assert JsonModelRegistry(client.app.state.registry.root).active_version() == "v1"
