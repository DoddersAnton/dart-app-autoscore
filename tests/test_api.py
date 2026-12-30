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


class StillCapture:
    """Fake camera that keeps returning one picture."""

    def __init__(self, image):
        self.image = image

    def read(self):
        time.sleep(0.01)
        return True, self.image.copy()

    def release(self):
        pass


@pytest.fixture
def board_client(monkeypatch, tmp_path):
    from autoscore import calibration as calib
    from tests.synthetic import render_board

    img = render_board()
    fake = CameraManager(CameraSettings(devices=["/fake/a"]), opener=lambda *a: StillCapture(img))
    monkeypatch.setattr(main, "cameras", fake)
    monkeypatch.setattr(main, "calibrations", calib.CalibrationStore(tmp_path / "calibration.json"))
    monkeypatch.setattr(main, "lens_sessions", {})
    with TestClient(main.app) as c:
        end = time.time() + 3
        while time.time() < end and not fake.status()[0]["ok"]:
            time.sleep(0.02)
        yield c


def test_autodetect_then_save(board_client):
    from tests.synthetic import true_targets

    truth = true_targets()
    r = board_client.post("/api/calibration/0/autodetect", json={"target": "D20", "point": list(truth["D20"])})
    assert r.status_code == 200, r.text
    found = r.json()
    assert found["wires"] >= 15 and found["fitErrorMm"] < 1.0
    saved = board_client.post("/api/calibration/0", json={"points": found["points"], "extra": found["extra"]}).json()
    assert saved["calibrated"] and saved["errorMm"] < 1.0 and len(saved["extra"]) == len(found["extra"])
    # A bad anchor is explained, not a crash.
    bad = board_client.post("/api/calibration/0/autodetect", json={"target": "D20", "point": [5, 5]})
    assert bad.status_code == 422


def test_lens_session_lifecycle(board_client):
    v = board_client.get("/api/lens/0").json()
    assert v["lens"] == {"corrected": False} and v["session"] is None and v["pattern"]["cols"] == 9
    started = board_client.post("/api/lens/0/start").json()
    assert started["session"]["state"] == "collecting"
    assert board_client.get("/api/lens/0/preview.jpg").headers["content-type"] == "image/jpeg"
    # No pattern in view: finishing early explains why.
    r = board_client.post("/api/lens/0/finish")
    assert r.status_code == 422 and "at least" in r.json()["detail"]
    assert board_client.post("/api/lens/0/cancel").json()["session"] is None
    assert board_client.post("/api/lens/0/finish").status_code == 409
    assert board_client.delete("/api/lens/0").json()["lens"] == {"corrected": False}
    assert "Lens correction pattern" in board_client.get("/lens-pattern").text


def test_turn_endpoints(client):
    t = client.get("/api/turn").json()
    assert t["turn"]["darts"] == [] and "state" in t
    assert client.post("/api/turn/darts", json={"segment": 20, "multiplier": 3}).status_code == 200
    assert client.post("/api/turn/darts", json={"segment": 21, "multiplier": 1}).status_code == 422
    assert client.post("/api/turn/darts", json={"segment": 25, "multiplier": 3}).status_code == 422
    t = client.put("/api/turn/darts/1", json={"segment": 19, "multiplier": 3}).json()
    assert t["turn"]["darts"][0]["label"] == "T19" and t["turn"]["total"] == 57
    assert client.put("/api/turn/darts/3", json={"segment": 1, "multiplier": 1}).status_code == 404
    t = client.post("/api/turn/next").json()
    assert t["turn"]["darts"] == [] and t["previous"]["total"] == 57
    assert client.get("/api/health").json()["scoring"]


def test_position_endpoints(client, monkeypatch, tmp_path):
    from autoscore import calibration as calib

    monkeypatch.setattr(main, "calibrations", calib.CalibrationStore(tmp_path / "calibration.json"))
    main.scorer.calibrations = main.calibrations
    p = client.get("/api/position").json()
    assert [c["calibrated"] for c in p["cameras"]] == [False, False] and p["advice"] == []
    assert client.post("/api/position/0/check").status_code == 409
    assert "Camera positions" in client.get("/position").text
