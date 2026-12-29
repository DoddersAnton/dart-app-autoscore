import time

import pytest
from fastapi.testclient import TestClient

from autoscore import main
from autoscore.cameras import CameraManager
from autoscore.config import CameraSettings
from tests.test_cameras import FakeCapture

pytest.importorskip("cv2")


@pytest.fixture
def client(monkeypatch):
    fake = CameraManager(CameraSettings(devices=["/fake/a", "/fake/b"]), opener=lambda *a: FakeCapture())
    monkeypatch.setattr(main, "cameras", fake)
    with TestClient(main.app) as c:
        end = time.time() + 3
        while time.time() < end and not all(s["ok"] for s in fake.status()):
            time.sleep(0.02)
        yield c


def test_health_and_camera_status(client):
    h = client.get("/api/health").json()
    assert [c["name"] for c in h["cameras"]] == ["Cam 1", "Cam 2"]
    assert all(c["state"] == "running" for c in client.get("/api/cameras").json())


def test_snapshot_is_jpeg(client):
    r = client.get("/api/cameras/1/snapshot.jpg")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert r.content[:2] == b"\xff\xd8"


def test_unknown_camera_404(client):
    assert client.get("/api/cameras/9/snapshot.jpg").status_code == 404


def test_pages_served(client):
    assert "Autoscore" in client.get("/").text
    assert "Aiming guide" in client.get("/preview").text


def test_calibration_flow(client, monkeypatch, tmp_path):
    from autoscore import calibration as calib
    from tests.test_calibration import marked

    monkeypatch.setattr(main, "calibrations", calib.CalibrationStore(tmp_path / "calibration.json"))
    s = client.get("/api/calibration").json()
    assert [t["name"] for t in s["targets"]] == ["D20", "D6", "D3", "D11", "BULL"]
    assert not s["calibrated"] and client.get("/api/cameras/0/overlay.jpg").status_code == 409

    bad = client.post("/api/calibration/0", json={"points": {"D20": [1, 2]}})
    assert bad.status_code == 422 and "at least 4" in bad.json()["detail"]

    ok = client.post("/api/calibration/0", json={"points": {k: list(v) for k, v in marked().items()}})
    assert ok.status_code == 200
    body = ok.json()
    assert body["calibrated"] and body["good"] and body["coverage"]["doubleRingPct"] == 100.0
    assert client.get("/api/cameras/0/overlay.jpg").headers["content-type"] == "image/jpeg"
    assert not client.get("/api/health").json()["calibrated"]  # camera 2 still to do

    client.post("/api/calibration/1", json={"points": {k: list(v) for k, v in marked().items()}})
    assert client.get("/api/health").json()["calibrated"]
    assert client.get("/api/calibration").json()["combined"]["seenBy2Pct"] == 100.0

    assert client.delete("/api/calibration/1").json()["calibrated"] is False
    assert "Calibrate" in client.get("/calibrate").text
