"""USB scoring cameras.

One reader thread per camera keeps the latest frame in memory. A camera that
stops sending frames, or is unplugged, is reopened automatically. Previews
(JPEG) are encoded on demand and cached per frame, so several viewers cost
one encode.
"""

from __future__ import annotations

import glob
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from .config import CameraSettings

# Stable per-port paths. "-usb-0:" skips the duplicate "-usbv2-" links;
# index0 is the video node (index1 is metadata).
BY_PATH_GLOB = "/dev/v4l/by-path/*-usb-0:*-video-index0"
FALLBACK_DEVICES = ["/dev/video0", "/dev/video2", "/dev/video4"]


class Capture(Protocol):
    def read(self) -> tuple[bool, Any]: ...
    def release(self) -> None: ...


Opener = Callable[[str, int, int, int], "Capture | None"]


def _port_key(path: str) -> list[int]:
    """Sort key from the USB port in a by-path name: '...usb-0:1.10:1.0...' -> [1, 10]."""
    m = re.search(r"-usb-\d+:([\d.]+):", path)
    return [int(p) for p in m.group(1).split(".")] if m else [999]


def discover() -> list[str]:
    """USB cameras ordered by port, or the usual /dev/videoN nodes if none are found."""
    found = sorted(glob.glob(BY_PATH_GLOB), key=_port_key)
    return found or FALLBACK_DEVICES


def port_label(device: str) -> str:
    m = re.search(r"-usb-\d+:([\d.]+):", device)
    return f"USB port {m.group(1)}" if m else os.path.basename(device)


def open_v4l2(device: str, width: int, height: int, fps: int) -> Capture | None:
    import cv2

    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        return None
    # MJPEG keeps three cameras inside one USB 2.0 hub's bandwidth.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    # Leave the driver's default buffer count: with only one buffer the camera
    # can't fill the next frame while we read this one, which halves the fps.
    # Reading continuously keeps the queue from going stale.
    return cap


@dataclass(frozen=True)
class Frame:
    seq: int
    at: float  # time.monotonic() when read
    image: Any  # BGR numpy array


class Camera:
    MAX_FAILED_READS = 10  # in a row, then reopen
    RETRY_S = 2.0
    STALL_S = 2.0  # no frame for this long while "running" -> reported as stalled

    def __init__(
        self,
        index: int,
        device: str,
        width: int = 640,
        height: int = 480,
        fps: int = 15,
        quality: int = 70,
        opener: Opener = open_v4l2,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.index = index
        self.device = device
        self.width, self.height, self.target_fps = width, height, fps
        self.quality = quality
        self._opener = opener
        self._clock = clock

        self.state = "stopped"
        self.error: str | None = None
        self.fps = 0.0
        self.frames = 0
        self.reconnects = 0

        self._frame: Frame | None = None
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._jpeg: tuple[int, bytes] | None = None
        self._jpeg_lock = threading.Lock()

    @property
    def name(self) -> str:
        return f"Cam {self.index + 1}"

    # ── lifecycle ──────────────────────────────────────────────────────────
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"camera-{self.index}", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)
        with self._cond:
            self._cond.notify_all()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.state = "starting"
            try:
                cap = self._opener(self.device, self.width, self.height, self.target_fps)
            except Exception as e:  # noqa: BLE001 - any driver error means "retry"
                cap, self.error = None, f"Couldn't open: {e}"
            if cap is None:
                if not os.path.exists(self.device) and self.device.startswith("/dev/"):
                    self.state, self.error = "missing", "Not plugged in"
                else:
                    self.state, self.error = "error", self.error or "Couldn't open the camera"
                self._stop.wait(self.RETRY_S)
                continue

            try:
                self._read_loop(cap)
            finally:
                try:
                    cap.release()
                except Exception:  # noqa: BLE001
                    pass
            if not self._stop.is_set():
                self.reconnects += 1
                self.state, self.fps = "reconnecting", 0.0
                self._stop.wait(self.RETRY_S)
        self.state, self.fps = "stopped", 0.0

    def _read_loop(self, cap: Capture) -> None:
        failed = 0
        window_start, window_frames = self._clock(), 0
        while not self._stop.is_set():
            try:
                ok, image = cap.read()
            except Exception:  # noqa: BLE001
                ok, image = False, None
            if not ok or image is None:
                failed += 1
                if failed >= self.MAX_FAILED_READS:
                    self.error = "Camera stopped sending frames"
                    return
                continue
            failed = 0
            now = self._clock()
            with self._cond:
                seq = self._frame.seq + 1 if self._frame else 1
                self._frame = Frame(seq, now, image)
                self._cond.notify_all()
            self.frames += 1
            self.state, self.error = "running", None
            window_frames += 1
            if now - window_start >= 1.0:
                self.fps = window_frames / (now - window_start)
                window_start, window_frames = now, 0

    # ── frames ─────────────────────────────────────────────────────────────
    def latest(self) -> Frame | None:
        with self._cond:
            return self._frame

    def wait_for_frame(self, after_seq: int = 0, timeout: float = 1.0) -> Frame | None:
        """Blocks until a frame newer than after_seq arrives (or timeout)."""
        with self._cond:
            self._cond.wait_for(
                lambda: (self._frame is not None and self._frame.seq > after_seq) or self._stop.is_set(),
                timeout,
            )
            f = self._frame
        return f if f and f.seq > after_seq else None

    def jpeg(self) -> tuple[int, bytes] | None:
        """Latest frame as JPEG, encoded at most once per frame."""
        frame = self.latest()
        if frame is None:
            return None
        with self._jpeg_lock:
            if self._jpeg and self._jpeg[0] == frame.seq:
                return self._jpeg
            import cv2

            ok, buf = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if not ok:
                return None
            self._jpeg = (frame.seq, buf.tobytes())
            return self._jpeg

    # ── status ─────────────────────────────────────────────────────────────
    def status(self) -> dict:
        frame = self.latest()
        state = self.state
        age = self._clock() - frame.at if frame else None
        if state == "running" and age is not None and age > self.STALL_S:
            state = "stalled"
        shape = getattr(frame.image, "shape", None) if frame else None
        return {
            "index": self.index,
            "name": self.name,
            "device": self.device,
            "port": port_label(self.device),
            "state": state,
            "ok": state == "running",
            "fps": round(self.fps, 1),
            "targetFps": self.target_fps,
            "size": f"{shape[1]}x{shape[0]}" if shape else None,
            "frames": self.frames,
            "reconnects": self.reconnects,
            "error": self.error,
        }


class CameraManager:
    def __init__(self, settings: CameraSettings, opener: Opener = open_v4l2) -> None:
        devices = discover() if settings.devices == "auto" else list(settings.devices)
        self.cameras = [
            Camera(i, d, settings.width, settings.height, settings.fps, settings.preview_quality, opener)
            for i, d in enumerate(devices)
        ]

    def start(self) -> None:
        for c in self.cameras:
            c.start()

    def stop(self) -> None:
        for c in self.cameras:
            c._stop.set()
        for c in self.cameras:
            c.stop()

    def get(self, index: int) -> Camera:
        if not 0 <= index < len(self.cameras):
            raise KeyError(index)
        return self.cameras[index]

    def status(self) -> list[dict]:
        return [c.status() for c in self.cameras]
