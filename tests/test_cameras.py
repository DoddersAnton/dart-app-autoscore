import threading
import time

import numpy as np
import pytest

from autoscore import cameras as cammod
from autoscore.cameras import Camera, CameraManager, _port_key, port_label
from autoscore.config import CameraSettings


class FakeCapture:
    """Yields `good` frames, then fails every read (like an unplugged camera)."""

    def __init__(self, good: int = 10_000, delay: float = 0.002):
        self.good, self.delay, self.released = good, delay, False
        self.reads = 0

    def read(self):
        time.sleep(self.delay)
        self.reads += 1
        if self.reads > self.good:
            return False, None
        return True, np.full((480, 640, 3), self.reads % 255, np.uint8)

    def release(self):
        self.released = True


def wait_until(pred, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch):
    monkeypatch.setattr(Camera, "RETRY_S", 0.05)


def test_runs_and_reports_frames():
    cam = Camera(0, "/fake/0", opener=lambda *a: FakeCapture())
    cam.start()
    try:
        assert wait_until(lambda: cam.status()["state"] == "running")
        frame = cam.wait_for_frame(0, timeout=1)
        assert frame is not None and frame.image.shape == (480, 640, 3)
        later = cam.wait_for_frame(frame.seq, timeout=1)
        assert later is not None and later.seq > frame.seq
        s = cam.status()
        assert s["ok"] and s["name"] == "Cam 1" and s["size"] == "640x480" and s["frames"] > 0
    finally:
        cam.stop()
    assert cam.state == "stopped"


def test_reconnects_after_camera_stops_sending():
    opened = []

    def opener(*_):
        cap = FakeCapture(good=5)
        opened.append(cap)
        return cap

    cam = Camera(0, "/fake/0", opener=opener)
    cam.start()
    try:
        assert wait_until(lambda: len(opened) >= 3)
        assert cam.reconnects >= 2
        assert all(c.released for c in opened[:-1])
    finally:
        cam.stop()


def test_missing_device_is_reported_and_retried():
    calls = []

    def opener(*_):
        calls.append(1)
        return None

    cam = Camera(0, "/dev/video-does-not-exist", opener=opener)
    cam.start()
    try:
        assert wait_until(lambda: cam.state == "missing" and len(calls) >= 2)
        assert cam.status()["error"] == "Not plugged in" and not cam.status()["ok"]
    finally:
        cam.stop()


def test_open_exception_becomes_error_state():
    def opener(*_):
        raise RuntimeError("driver exploded")

    cam = Camera(0, "/fake/0", opener=opener)
    cam.start()
    try:
        assert wait_until(lambda: cam.state == "error")
        assert "driver exploded" in cam.status()["error"]
    finally:
        cam.stop()


def test_stalled_when_frames_stop_arriving():
    gate = threading.Event()

    class Hangs(FakeCapture):
        def read(self):
            if self.reads >= 3:
                gate.wait(5)  # blocks, like a wedged USB camera
            return super().read()

    now = [0.0]
    cam = Camera(0, "/fake/0", opener=lambda *a: Hangs(), clock=lambda: now[0])
    cam.start()
    try:
        assert wait_until(lambda: cam.frames >= 3)
        assert cam.status()["state"] == "running"
        now[0] += Camera.STALL_S + 1
        assert cam.status()["state"] == "stalled"
    finally:
        gate.set()
        cam.stop()


def test_jpeg_is_cached_per_frame():
    pytest.importorskip("cv2")
    cam = Camera(0, "/fake/0", opener=lambda *a: FakeCapture(delay=0.05))
    cam.start()
    try:
        assert wait_until(lambda: cam.latest() is not None)
        a = cam.jpeg()
        assert a is not None and a[1][:2] == b"\xff\xd8"  # JPEG magic
        if cam.latest().seq == a[0]:
            assert cam.jpeg() is a  # same frame -> same cached bytes
    finally:
        cam.stop()


def test_ports_sort_numerically_and_label():
    paths = [
        "/dev/v4l/by-path/platform-x-usb-0:1.10:1.0-video-index0",
        "/dev/v4l/by-path/platform-x-usb-0:1.2:1.0-video-index0",
        "/dev/v4l/by-path/platform-x-usb-0:1.1:1.0-video-index0",
    ]
    assert [port_label(p) for p in sorted(paths, key=_port_key)] == ["USB port 1.1", "USB port 1.2", "USB port 1.10"]
    assert port_label("/dev/video0") == "video0"


def test_manager_auto_discovers_in_port_order(monkeypatch):
    monkeypatch.setattr(cammod.glob, "glob", lambda _: [
        "/dev/v4l/by-path/p-usb-0:1.3:1.0-video-index0",
        "/dev/v4l/by-path/p-usb-0:1.1:1.0-video-index0",
    ])
    m = CameraManager(CameraSettings(devices="auto"), opener=lambda *a: None)
    assert [c.status()["port"] for c in m.cameras] == ["USB port 1.1", "USB port 1.3"]
    assert [c.name for c in m.cameras] == ["Cam 1", "Cam 2"]
    with pytest.raises(KeyError):
        m.get(5)


def test_manager_explicit_devices():
    m = CameraManager(CameraSettings(devices=["/dev/video4", "/dev/video0"]), opener=lambda *a: None)
    assert [c.device for c in m.cameras] == ["/dev/video4", "/dev/video0"]
