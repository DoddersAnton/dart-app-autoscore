"""Has a camera moved since it was calibrated? And where is each camera?

Movement check: the saved calibration says where the doubles should be in the
picture. Auto-detect is run again from there (D20 first, then D3, D6, D11)
and the fresh fit is compared with the saved one: the answer is how far, in
mm on the board, the saved calibration is now out. Small movements (a camera
held on with tape settling, a knock) can be fixed automatically; a big one
can't be trusted, because the remembered D20 may now point at another
segment, so the camera needs calibrating again by hand.

Position: from a calibration alone we can tell where round the board a camera
is (as a clock position, looking at the board), how steeply it looks at the
board, and how big the board is in its picture.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import autodetect
from . import calibration as calib
from .board import BOARD_RADIUS_MM

ANCHOR_ORDER = ("D20", "D3", "D6", "D11")
AUTO_FIX_MAX_MM = 25.0  # beyond this the camera must be recalibrated by hand
MOVED_MM = 1.5  # below this, call it "hasn't moved" (re-detecting a still camera varies by ~1 mm)
MAX_FIT_MM = 2.0  # the fresh fit must be at least this good to be used


@dataclass
class DriftResult:
    ok: bool  # the board was found
    moved_mm: float | None = None
    calibration: calib.CameraCalibration | None = None  # the fresh calibration
    detection: autodetect.Detection | None = None
    anchor: str | None = None
    error: str | None = None

    @property
    def can_auto_fix(self) -> bool:
        return (
            self.ok
            and self.moved_mm is not None
            and self.moved_mm <= AUTO_FIX_MAX_MM
            and self.detection is not None
            and self.detection.fit_error_mm <= MAX_FIT_MM
        )

    def to_json(self) -> dict:
        out: dict = {"ok": self.ok, "error": self.error, "anchor": self.anchor}
        if self.moved_mm is not None:
            out["movedMm"] = round(self.moved_mm, 2)
            out["moved"] = self.moved_mm > MOVED_MM
            out["canAutoFix"] = self.can_auto_fix
            out["tooFar"] = self.moved_mm > AUTO_FIX_MAX_MM
        if self.detection:
            out["fitErrorMm"] = round(self.detection.fit_error_mm, 2)
            out["wires"] = self.detection.wires
        return out


def _board_grid(step: float = 0.1) -> list[tuple[float, float]]:
    r = np.arange(-1.0, 1.0 + 1e-9, step)
    return [(float(x), float(y)) for x in r for y in r if x * x + y * y <= 1.0]


def movement_mm(old: calib.CameraCalibration, new: calib.CameraCalibration) -> float:
    """Mean distance (mm) between where the old and new calibrations put the same picture pixels."""
    w, h = old.image_size
    dists = []
    for b in _board_grid():
        p = old.to_image(*b)
        if p is None or not (0 <= p[0] < w and 0 <= p[1] < h):
            continue
        dists.append(math.dist(b, new.to_board(*p)) * BOARD_RADIUS_MM)
    return float(np.mean(dists)) if dists else float("inf")


def check(cal: calib.CameraCalibration, image: Any) -> DriftResult:
    """Re-detects the board in `image` starting from where `cal` says the doubles are."""
    h, w = image.shape[:2]
    errors = []
    for target in ANCHOR_ORDER:
        p = cal.to_image(*calib.TARGETS[target])
        if p is None or not (3 <= p[0] < w - 3 and 3 <= p[1] < h - 3):
            continue
        try:
            det = autodetect.detect(image, p, cal.lens, target)
            fresh = calib.solve(cal.device, det.points, (w, h), cal.lens, det.extra)
        except (autodetect.AutoDetectError, calib.CalibrationError) as e:
            errors.append(str(e))
            continue
        return DriftResult(True, movement_mm(cal, fresh), fresh, det, target)
    return DriftResult(False, error=errors[0] if errors else "None of the doubles are in view where they used to be")


# ── Where the camera is ─────────────────────────────────────────────────────
def _scale_at(cal: calib.CameraCalibration, b: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Jacobian of board -> undistorted image at board point b."""
    inv = cal.inverse

    def f(q):
        v = inv @ np.array([q[0], q[1], 1.0])
        return v[:2] / v[2]

    return np.column_stack([(f(b + [eps, 0]) - f(b - [eps, 0])) / (2 * eps), (f(b + [0, eps]) - f(b - [0, eps])) / (2 * eps)])


def position(cal: calib.CameraCalibration) -> dict:
    """Where the camera sits round the board and how it sees it.

    clock: 12 = above the 20, 3 = by the 6, 6 = below the 3, 9 = by the 11.
    elevationDeg: angle between the board face and the camera's view of the
    centre (90 = straight on, 0 = edge on).
    """
    j = _scale_at(cal, np.zeros(2))
    _, s, vt = np.linalg.svd(j)
    elevation = math.degrees(math.asin(min(1.0, s[1] / s[0])))
    v = vt[1]  # board direction squashed most: towards/away from the camera
    near = abs(np.linalg.det(_scale_at(cal, 0.8 * v)))
    far = abs(np.linalg.det(_scale_at(cal, -0.8 * v)))
    if far > near:
        v = -v
    angle = math.degrees(math.atan2(v[0], v[1])) % 360.0  # clockwise from the 20
    rim = [cal.to_image(math.sin(a), math.cos(a)) for a in np.linspace(0, 2 * math.pi, 73)]
    rim = [p for p in rim if p is not None]
    xs = [p[0] for p in rim]
    ys = [p[1] for p in rim]
    return {
        "angleDeg": round(angle, 1),
        "clock": round((angle / 30.0) % 12, 1) or 12.0,
        "elevationDeg": round(elevation, 1),
        "boardWidthPx": round(max(xs) - min(xs)) if xs else 0,
        "boardHeightPx": round(max(ys) - min(ys)) if ys else 0,
    }


def spacing(angles: list[float]) -> list[float]:
    """Gaps (degrees) between neighbouring cameras round the board, in order round the board."""
    a = sorted(x % 360 for x in angles)
    if len(a) < 2:
        return []
    return [round((a[(i + 1) % len(a)] - a[i]) % 360, 1) for i in range(len(a))]


def advice(views: list[dict]) -> list[str]:
    """Plain-English tips for placing the cameras. views: [{name, position, coverage}]."""
    tips = []
    for v in views:
        pos, cov, name = v.get("position"), v.get("coverage"), v["name"]
        if not pos:
            continue
        if cov and cov.get("doubleRingPct", 100) < 99:
            tips.append(f"{name}: part of the double ring is out of the picture; turn it or move it back so the whole board is in view")
        if pos["elevationDeg"] < 12:
            tips.append(f"{name}: looks along the board very flat ({pos['elevationDeg']}°); raise it a little so the rings aren't squashed")
        elif pos["elevationDeg"] > 55:
            tips.append(f"{name}: looks at the board quite straight on ({pos['elevationDeg']}°); darts are easier to place from lower down, nearer the board's edge")
        if pos["boardWidthPx"] and pos["boardWidthPx"] < 300:
            tips.append(f"{name}: the board is small in the picture ({pos['boardWidthPx']} px wide); move it closer")
    angles = [v["position"]["angleDeg"] for v in views if v.get("position")]
    if len(angles) >= 2:
        gaps = spacing(angles)
        ideal = 360 / len(angles)
        if min(gaps) < ideal * 0.6:
            tips.append(f"Two cameras are close together round the board ({min(gaps):.0f}° apart). Spread them evenly, about {ideal:.0f}° apart")
    return tips
