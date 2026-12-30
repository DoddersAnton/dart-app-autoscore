"""The scoring loop: watches the cameras and turns changes on the board into darts.

Every tick (about 10 a second) it takes the latest picture from each camera:

- **Moving:** something changed since the last tick (a hand, a dart in
  flight). Wait.
- **Settled:** nothing has moved for a few ticks. Compare each camera with
  the last settled picture ("stable") and decide what happened:
  - nothing → keep waiting;
  - a lot of the picture changed → someone is standing in the way; wait
    (and if it stays like that, start again from the new picture);
  - darts already in this visit have gone (their pixels look like the empty
    board again) → all gone is a **takeout** (the visit ends), one gone
    before the visit was finished is a **bounce-out**;
  - otherwise a **new dart**: find it in each camera (darts.py) and combine
    them into one spot (fusion.py).
- **Quiet:** while the board is empty and nothing happens, the empty
  picture is refreshed (so slow light changes don't build up), and the
  cameras are checked one at a time for movement (drift.py). Small
  movements are fixed automatically; big ones take that camera out of
  scoring until it's recalibrated.

Each dart's pictures are saved (recorder.py) so detection can be tuned on
real throws.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

import numpy as np

from . import calibration as calib
from . import darts as dartmod
from . import drift as driftmod
from . import fusion
from .board import Hit
from .turn import Turn

log = logging.getLogger("autoscore.scorer")

TICK_S = 0.1
SMALL = (160, 120)
MOTION_THRESHOLD = 22  # grey change on the small picture
MOTION_FRACTION = 0.0015  # of the small picture: about 30 pixels
SETTLE_TICKS = 4  # still this many ticks in a row = settled
NOISE_FRACTION = 0.0004  # changed fraction (full size) below this is nothing
OBSTRUCTED_RESET_S = 10.0
REFRESH_EMPTY_S = 5.0
DRIFT_INTERVAL_S = 60.0
DRIFT_QUIET_S = 5.0
REMOVED_FRACTION = 0.6
HAND_FRACTION = 0.03  # biggest movement since the last settle; above this a hand was in view
HISTORY = 10


def _small(image: Any) -> np.ndarray:
    import cv2

    g = cv2.cvtColor(cv2.resize(image, SMALL, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (3, 3), 0)


def _motion(a: np.ndarray, b: np.ndarray, threshold: int = MOTION_THRESHOLD) -> float:
    """Fraction of the (small) picture that changed between two ticks."""
    import cv2

    return float((cv2.absdiff(a, b) > threshold).mean())


@dataclass
class CameraState:
    stable: Any = None  # last settled picture
    empty: Any = None  # picture of the board with no darts in it (this visit)
    small: Any = None  # previous tick, shrunk, for motion
    alert: str | None = None  # why this camera isn't used for scoring
    alert_cal: str | None = None  # the calibration the alert was raised against
    last_check: dict | None = None


@dataclass
class TrackedDart:
    index: int
    masks: dict[int, np.ndarray] = field(default_factory=dict)  # camera -> dart pixels
    recording: Any = None  # where its pictures were saved


class Scorer:
    def __init__(
        self,
        cameras: list[Any],
        calibrations: calib.CalibrationStore,
        wire_warning_mm: float = 1.5,
        recorder: Any = None,
        clock: Callable[[], float] = time.monotonic,
        drift_interval_s: float = DRIFT_INTERVAL_S,
    ) -> None:
        self.cameras = cameras
        self.calibrations = calibrations
        self.wire_warning_mm = wire_warning_mm
        self.recorder = recorder
        self.clock = clock
        self.drift_interval_s = drift_interval_s

        self.lock = threading.RLock()
        self.turn = Turn()
        self.history: deque[Turn] = deque(maxlen=HISTORY)
        self.state = "starting"
        self.message = ""
        self.version = 0
        self.events: deque[dict] = deque(maxlen=50)

        self.cams = [CameraState() for _ in cameras]
        self.tracked: list[TrackedDart] = []
        self.still_ticks = 0
        self.peak_motion = 0.0  # since the last settle
        self.last_motion = clock()
        self.obstructed_since: float | None = None
        self.last_empty_refresh = clock()
        self.last_drift = clock()
        self.drift_next = 0

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ── lifecycle ──────────────────────────────────────────────────────────
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="scorer", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)

    def _run(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                self.step()
            except Exception:  # noqa: BLE001 - keep scoring whatever happens
                log.exception("scorer step failed")
                self._set_state("error", "Scoring hit a problem; carrying on")
            self._stop.wait(max(0.0, TICK_S - (time.monotonic() - started)))

    # ── state ──────────────────────────────────────────────────────────────
    def _changed(self) -> None:
        self.version += 1

    def _set_state(self, state: str, message: str = "") -> None:
        if (state, message) != (self.state, self.message):
            self.state, self.message = state, message
            self._changed()

    def _event(self, kind: str, **data: Any) -> None:
        self.events.append({"kind": kind, "at": time.time(), **data})
        self._changed()

    def _cal(self, i: int) -> calib.CameraCalibration | None:
        return self.calibrations.get(self.cameras[i].device)

    def _usable(self) -> list[int]:
        out = []
        for i, cs in enumerate(self.cams):
            cal = self._cal(i)
            if cal is None:
                continue
            if cs.alert and cs.alert_cal == cal.created_at:
                continue
            cs.alert = None
            out.append(i)
        return out

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "state": self.state,
                "message": self.message,
                "version": self.version,
                "turn": self.turn.to_json(),
                "previous": self.history[-1].to_json() if self.history else None,
                "cameras": [
                    {"index": i, "name": getattr(c, "name", f"Cam {i + 1}"), "calibrated": self._cal(i) is not None,
                     "alert": cs.alert, "lastCheck": cs.last_check}
                    for i, (c, cs) in enumerate(zip(self.cameras, self.cams))
                ],
                "events": list(self.events)[-10:],
            }

    # ── user actions ───────────────────────────────────────────────────────
    def next_turn(self) -> None:
        """Ends the visit now (as if the darts were taken out) and starts watching afresh."""
        with self.lock:
            self._takeout(manual=True)
            self._rebaseline(empty=True)

    def correct(self, index: int, segment: int, multiplier: int) -> bool:
        with self.lock:
            ok = self.turn.correct(index, Hit(segment, multiplier))
            if ok:
                self._event("correct", dart=index, label=Hit(segment, multiplier).label)
                t = next((t for t in self.tracked if t.index == index), None)
                if t and t.recording and self.recorder:
                    self.recorder.label(t.recording, {"segment": segment, "multiplier": multiplier})
            return ok

    def add_manual(self, segment: int, multiplier: int) -> bool:
        with self.lock:
            dart = self.turn.add(Hit(segment, multiplier), 0.0, 0.0, 1.0)
            if dart:
                dart.corrected = True
                self.tracked.append(TrackedDart(dart.index))
                self._event("add", dart=dart.index, label=dart.hit.label)
            return dart is not None

    def remove(self, index: int) -> bool:
        with self.lock:
            ok = self.turn.remove(index)
            if ok:
                self.tracked = [t for t in self.tracked if t.index != index]
                for i, t in enumerate(self.tracked, 1):
                    t.index = i
                self._event("remove", dart=index)
            return ok

    # ── the loop ───────────────────────────────────────────────────────────
    def _rebaseline(self, empty: bool) -> None:
        for i, cs in enumerate(self.cams):
            f = self.cameras[i].latest()
            if f is not None:
                cs.stable = f.image
                if empty:
                    cs.empty = f.image

    def step(self) -> None:
        with self.lock:
            self._step()

    def _step(self) -> None:
        now = self.clock()
        frames = [c.latest() for c in self.cameras]
        if not self.cameras:
            self._set_state("waiting", "No cameras")
            return
        missing = [getattr(c, "name", str(i)) for i, (c, f) in enumerate(zip(self.cameras, frames)) if f is None]
        if missing:
            self._set_state("waiting", f"Waiting for {', '.join(missing)}")
            return
        usable = self._usable()
        if not usable:
            uncal = [getattr(c, "name", str(i)) for i, c in enumerate(self.cameras) if self._cal(i) is None]
            self._set_state("waiting", "Calibrate the cameras to start scoring" if uncal else "Every camera has moved; recalibrate")
            return

        images = [f.image for f in frames]
        smalls = [_small(im) for im in images]
        if any(cs.stable is None for cs in self.cams):
            for cs, im, sm in zip(self.cams, images, smalls):
                cs.stable = cs.empty = im
                cs.small = sm
            self._set_state("ready", "")
            return

        motion = max(_motion(cs.small, sm) for cs, sm in zip(self.cams, smalls))
        for cs, sm in zip(self.cams, smalls):
            cs.small = sm
        if motion > MOTION_FRACTION:
            self.peak_motion = max(self.peak_motion, motion)
            self.still_ticks = 0
            self.last_motion = now
            if self.state in ("ready", "takeout"):
                self._set_state("moving", "")
            return

        self.still_ticks += 1
        if self.still_ticks == SETTLE_TICKS:
            self._settled(images, usable, now)
            self.peak_motion = 0.0
        elif self.still_ticks > SETTLE_TICKS:
            self._quiet(images, usable, now)

    def _after_settle_state(self) -> None:
        if self.turn.is_full:
            self._set_state("takeout", "Take the darts out")
        else:
            self._set_state("ready", "")

    def _settled(self, images: list[Any], usable: list[int], now: float) -> None:
        masks = {i: dartmod.change_mask(self.cams[i].stable, images[i]) for i in usable}
        fractions = {i: dartmod.changed_fraction(m) for i, m in masks.items()}
        if max(fractions.values()) <= NOISE_FRACTION:
            self.obstructed_since = None
            self._after_settle_state()
            return
        busy = [i for i, f in fractions.items() if f > dartmod.BUSY_FRACTION]
        if len(busy) * 2 > len(usable) or len(busy) == len(usable):
            if self.obstructed_since is None:
                self.obstructed_since = now
            self._set_state("obstructed", "Something is in front of the cameras")
            return
        self.obstructed_since = None

        # Darts that have gone. All of them, with a hand in view (or after a
        # full visit): a takeout. Otherwise they fell out: bounce-outs.
        seen = [t for t in self.tracked if t.masks]
        gone = [t for t in seen if self._removed(t, images, usable)]
        all_gone = (bool(seen) and len(gone) == len(seen)) or (
            bool(self.turn.darts) and self._looks_empty(images, usable))
        if all_gone and (self.turn.is_full or self.peak_motion >= HAND_FRACTION):
            self._takeout(manual=False)
            self._accept(images, empty=True)
            return
        if gone:
            if not self.turn.is_full:
                for t in gone:
                    self.turn.bounce(t.index)
                    self._event("bounce", dart=t.index)
            self.tracked = [t for t in self.tracked if t not in gone]
            self._accept(images)
            return

        if self.turn.is_full:
            self._accept(images)
            return

        views = []
        for i in usable:
            cal = self._cal(i)
            v = dartmod.find_dart(self.cams[i].stable, images[i], cal, i, masks[i]) if cal else None
            if v is not None:
                views.append(v)
        loc = fusion.locate(views, self.wire_warning_mm)
        if loc is None:
            self._accept(images)
            return
        dart = self.turn.add(loc.hit, loc.x, loc.y, loc.confidence)
        if dart is not None:
            tracked = TrackedDart(dart.index, {v.camera: v.mask for v in views})
            self.tracked.append(tracked)
            self._event("dart", dart=dart.index, **loc.to_json())
            log.info("dart %d: %s (confidence %.2f, cameras %s)", dart.index, loc.hit.label, loc.confidence, loc.cameras)
            if self.recorder:
                tracked.recording = self.recorder.save_dart(
                    [self.cams[i].stable for i in range(len(self.cams))], images, loc.to_json(),
                    [v.to_json() for v in views],
                )
        self._accept(images)

    def _accept(self, images: list[Any], empty: bool = False) -> None:
        for cs, im in zip(self.cams, images):
            cs.stable = im
            if empty:
                cs.empty = im
        self._after_settle_state()

    def _removed(self, t: TrackedDart, images: list[Any], usable: list[int]) -> bool:
        import cv2

        votes = []
        for i, mask in t.masks.items():
            if i not in usable or self.cams[i].empty is None or not mask.any():
                continue
            diff = cv2.absdiff(self.cams[i].empty, images[i]).max(axis=2)
            votes.append(float((diff[mask] <= dartmod.DIFF_THRESHOLD).mean()) >= REMOVED_FRACTION)
        return bool(votes) and sum(votes) * 2 > len(votes)

    def _looks_empty(self, images: list[Any], usable: list[int]) -> bool:
        return all(
            dartmod.changed_fraction(dartmod.change_mask(self.cams[i].empty, images[i])) <= NOISE_FRACTION
            for i in usable
        )

    def _takeout(self, manual: bool) -> None:
        if self.turn.darts or manual:
            self.turn.takeout()
            self.history.append(self.turn)
            self._event("takeout", turn=self.turn.id, total=self.turn.total, manual=manual)
        self.turn = Turn()
        self.tracked = []
        self._changed()

    def _quiet(self, images: list[Any], usable: list[int], now: float) -> None:
        if self.obstructed_since is not None and now - self.obstructed_since >= OBSTRUCTED_RESET_S:
            # Stayed like that: start again from what the cameras see now.
            self.obstructed_since = None
            self._accept(images, empty=not self.turn.darts)
            self._event("reset", reason="view changed and stayed changed")
            return
        if self.turn.darts or self.state not in ("ready",):
            return
        if now - self.last_empty_refresh >= REFRESH_EMPTY_S:
            self.last_empty_refresh = now
            for cs, im in zip(self.cams, images):
                cs.stable = cs.empty = im
        if now - self.last_motion >= DRIFT_QUIET_S and now - self.last_drift >= self.drift_interval_s:
            self.last_drift = now
            self._drift_check(images)

    def _drift_check(self, images: list[Any]) -> None:
        n = len(self.cameras)
        for k in range(n):
            i = (self.drift_next + k) % n
            if self._cal(i) is not None:
                break
        else:
            return
        self.drift_next = (i + 1) % n
        self.check_camera(i, images[i], auto_fix=True)

    def check_camera(self, i: int, image: Any = None, auto_fix: bool = False) -> dict:
        """Movement check for one camera; with auto_fix, small movements are corrected.

        Safe to call from another thread: the slow part runs without the lock.
        """
        cal = self._cal(i)
        if cal is None:
            return {"ok": False, "error": "Not calibrated"}
        if image is None:
            f = self.cameras[i].latest()
            if f is None:
                return {"ok": False, "error": "No picture"}
            image = f.image
        result = driftmod.check(cal, image)
        with self.lock:
            return self._apply_check(i, cal, result, auto_fix)

    def _apply_check(self, i: int, cal: calib.CameraCalibration, result: driftmod.DriftResult, auto_fix: bool) -> dict:
        out = result.to_json()
        out["at"] = time.time()
        cs = self.cams[i]
        name = getattr(self.cameras[i], "name", f"Cam {i + 1}")
        if result.ok and result.moved_mm is not None and result.moved_mm > driftmod.MOVED_MM:
            if auto_fix and result.can_auto_fix and result.calibration is not None:
                result.calibration.created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                self.calibrations.put(result.calibration)
                out["fixed"] = True
                self._event("recalibrated", camera=i, movedMm=round(result.moved_mm, 1))
                log.info("%s moved %.1f mm; recalibrated", name, result.moved_mm)
            elif result.moved_mm > driftmod.AUTO_FIX_MAX_MM:
                cs.alert = f"{name} has moved about {result.moved_mm:.0f} mm since it was calibrated; recalibrate it"
                cs.alert_cal = cal.created_at
                self._event("camera-moved", camera=i, movedMm=round(result.moved_mm, 1))
        if result.ok and result.moved_mm is not None and result.moved_mm <= driftmod.AUTO_FIX_MAX_MM and (
                out.get("fixed") or result.moved_mm <= driftmod.MOVED_MM):
            cs.alert = None  # lined back up (or fixed): use it again
        cs.last_check = out
        self._changed()
        return out
