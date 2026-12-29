"""Board calibration: maps each camera's picture onto the board.

For each camera the user marks known points on the board in that camera's
picture: where the outer double wire crosses the middle of the 20, 6, 3 and
11, plus (optionally) the bull. From these we solve a homography: image pixel
-> board coordinates (normalised, see board.py: radius 1.0 = outside of the
double ring, +y towards the 20).

A homography assumes a flat board and a lens without distortion. The OV2710
lenses bend straight lines a little near the edges, so the reported error is
what tells us whether lens calibration is needed as well.

Saved in config/calibration.json, keyed by camera device path (stable per USB
port).
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .board import BOARD_RADIUS_MM, RING_RADII_MM, SEGMENT_ANGLE, SEGMENTS


def _on_double_wire(segment: int) -> tuple[float, float]:
    theta = math.radians(SEGMENTS.index(segment) * SEGMENT_ANGLE)
    return (math.sin(theta), math.cos(theta))


# Board positions of the calibration points (normalised board coordinates).
TARGETS: dict[str, tuple[float, float]] = {
    "D20": _on_double_wire(20),
    "D6": _on_double_wire(6),
    "D3": _on_double_wire(3),
    "D11": _on_double_wire(11),
    "BULL": (0.0, 0.0),
}
TARGET_HELP = {
    "D20": "Outer edge of the double ring, middle of the 20",
    "D6": "Outer edge of the double ring, middle of the 6",
    "D3": "Outer edge of the double ring, middle of the 3",
    "D11": "Outer edge of the double ring, middle of the 11",
    "BULL": "Centre of the bull",
}
MIN_POINTS = 4

# Above this mean error (mm on the board) the calibration is flagged.
GOOD_ERROR_MM = 3.0


class CalibrationError(ValueError):
    pass


@dataclass
class CameraCalibration:
    device: str
    points: dict[str, tuple[float, float]]  # target -> image (x, y) pixels
    homography: np.ndarray  # image -> board
    image_size: tuple[int, int]  # (width, height)
    error_mm: float | None  # mean reprojection error; None with exactly 4 points
    created_at: str

    @property
    def inverse(self) -> np.ndarray:
        return np.linalg.inv(self.homography)

    def to_board(self, x: float, y: float) -> tuple[float, float]:
        return _apply(self.homography, [(x, y)])[0]

    def to_image(self, bx: float, by: float) -> tuple[float, float] | None:
        """Board point -> image pixel, or None if it projects behind the camera."""
        p = self.inverse @ np.array([bx, by, 1.0])
        if p[2] <= 1e-9:
            return None
        return (float(p[0] / p[2]), float(p[1] / p[2]))

    def to_json(self) -> dict:
        return {
            "points": {k: [round(v[0], 2), round(v[1], 2)] for k, v in self.points.items()},
            "homography": self.homography.tolist(),
            "imageSize": list(self.image_size),
            "errorMm": None if self.error_mm is None else round(self.error_mm, 2),
            "createdAt": self.created_at,
        }

    @classmethod
    def from_json(cls, device: str, d: dict) -> "CameraCalibration":
        return cls(
            device=device,
            points={k: (float(v[0]), float(v[1])) for k, v in d["points"].items()},
            homography=np.array(d["homography"], dtype=float),
            image_size=(int(d["imageSize"][0]), int(d["imageSize"][1])),
            error_mm=d.get("errorMm"),
            created_at=d.get("createdAt", ""),
        )


def _apply(h: np.ndarray, pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    a = np.hstack([np.asarray(pts, dtype=float), np.ones((len(pts), 1))]) @ h.T
    return [(float(x / w), float(y / w)) for x, y, w in a]


def _homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares homography (normalised DLT) src -> dst, needs >= 4 points."""

    def norm(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = p.mean(axis=0)
        d = np.sqrt(((p - c) ** 2).sum(axis=1)).mean() or 1.0
        s = math.sqrt(2) / d
        t = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
        ph = np.hstack([p, np.ones((len(p), 1))]) @ t.T
        return ph[:, :2], t

    s, ts = norm(src)
    d, td = norm(dst)
    rows = []
    for (x, y), (u, v) in zip(s, d):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    h = vt[-1].reshape(3, 3)
    h = np.linalg.inv(td) @ h @ ts
    return h / h[2, 2]


def solve(device: str, points: dict[str, tuple[float, float]], image_size: tuple[int, int]) -> CameraCalibration:
    unknown = set(points) - set(TARGETS)
    if unknown:
        raise CalibrationError(f"Unknown point(s): {', '.join(sorted(unknown))}")
    if len(points) < MIN_POINTS:
        raise CalibrationError(f"Mark at least {MIN_POINTS} points ({len(points)} so far)")
    names = list(points)
    src = np.array([points[n] for n in names], dtype=float)
    dst = np.array([TARGETS[n] for n in names], dtype=float)
    if len({(round(x), round(y)) for x, y in src}) < len(src):
        raise CalibrationError("Two points are in the same place")
    h = _homography(src, dst)
    if not np.all(np.isfinite(h)) or abs(np.linalg.det(h)) < 1e-12:
        raise CalibrationError("Those points don't make a usable mapping. Check each one is on the right spot")

    cal = CameraCalibration(
        device=device,
        points={n: (float(points[n][0]), float(points[n][1])) for n in names},
        homography=h,
        image_size=image_size,
        error_mm=None,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    # Every point must land in front of the camera.
    for n in names:
        if cal.to_image(*TARGETS[n]) is None:
            raise CalibrationError("Those points don't make a usable mapping. Check each one is on the right spot")
    # The cameras see the front of the board, so the mapping can't be a mirror
    # image. Image y points down and board y points up, so a correct mapping
    # flips orientation: its Jacobian determinant is negative.
    cx, cy = src.mean(axis=0)
    (x0, y0), (x1, y1), (x2, y2) = _apply(h, [(cx, cy), (cx + 1, cy), (cx, cy + 1)])
    if (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0) > 0:
        raise CalibrationError("The points look mirrored. Check the 6 and the 11 aren't swapped")
    if len(names) > MIN_POINTS:
        mapped = _apply(h, [points[n] for n in names])
        errs = [math.dist(m, TARGETS[n]) * BOARD_RADIUS_MM for m, n in zip(mapped, names)]
        cal.error_mm = float(np.mean(errs))
    return cal


# ── Coverage ─────────────────────────────────────────────────────────────────
def _board_samples(step: float = 0.05) -> list[tuple[float, float]]:
    """Grid over the scoring area (radius <= 1)."""
    out = []
    n = int(1 / step)
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            x, y = i * step, j * step
            if x * x + y * y <= 1.0:
                out.append((x, y))
    return out


_SAMPLES = _board_samples()
_RIM = [(math.sin(math.radians(a)), math.cos(math.radians(a))) for a in range(0, 360, 2)]


def _visible(cal: CameraCalibration, pts: list[tuple[float, float]], margin: int = 4) -> list[bool]:
    w, h = cal.image_size
    out = []
    for bx, by in pts:
        p = cal.to_image(bx, by)
        out.append(p is not None and margin <= p[0] < w - margin and margin <= p[1] < h - margin)
    return out


def coverage(cal: CameraCalibration) -> dict:
    """How much of the board this camera sees."""
    area = _visible(cal, _SAMPLES)
    rim = _visible(cal, _RIM)
    missing = sorted({_segment_name(x, y) for (x, y), ok in zip(_RIM, rim) if not ok}, key=SEGMENTS.index)
    return {
        "areaPct": round(100 * sum(area) / len(area), 1),
        "doubleRingPct": round(100 * sum(rim) / len(rim), 1),
        "doubleRingMissing": missing,
    }


def combined_coverage(cals: list[CameraCalibration]) -> dict:
    """Share of the scoring area seen by at least 1 / 2 / 3 cameras."""
    if not cals:
        return {"cameras": 0, "seenBy1Pct": 0.0, "seenBy2Pct": 0.0, "seenBy3Pct": 0.0}
    counts = np.sum([_visible(c, _SAMPLES) for c in cals], axis=0)
    pct = lambda k: round(100 * float(np.mean(counts >= k)), 1)  # noqa: E731
    return {"cameras": len(cals), "seenBy1Pct": pct(1), "seenBy2Pct": pct(2), "seenBy3Pct": pct(3)}


def _segment_name(x: float, y: float) -> int:
    from .board import segment_at

    return segment_at(x, y)


# ── Overlay ──────────────────────────────────────────────────────────────────
def draw_overlay(image: Any, cal: CameraCalibration) -> Any:
    """Draws the board model (rings, wires, numbers, marked points) onto a copy of image."""
    import cv2

    out = image.copy()
    green, yellow, white = (94, 197, 34), (11, 158, 245), (255, 255, 255)

    def poly(pts):
        img_pts = [cal.to_image(x, y) for x, y in pts]
        return np.array([[round(p[0]), round(p[1])] for p in img_pts if p is not None], dtype=np.int32)

    for r_mm in RING_RADII_MM:
        r = r_mm / BOARD_RADIUS_MM
        ring = poly([(r * math.sin(math.radians(a)), r * math.cos(math.radians(a))) for a in range(0, 361, 3)])
        if len(ring) > 1:
            cv2.polylines(out, [ring], False, green, 1, cv2.LINE_AA)
    r0, r1 = RING_RADII_MM[1] / BOARD_RADIUS_MM, 1.0
    for i in range(len(SEGMENTS)):
        a = math.radians(i * SEGMENT_ANGLE + SEGMENT_ANGLE / 2)
        line = poly([(r0 * math.sin(a), r0 * math.cos(a)), (r1 * math.sin(a), r1 * math.cos(a))])
        if len(line) == 2:
            cv2.line(out, tuple(line[0]), tuple(line[1]), green, 1, cv2.LINE_AA)
    for i, seg in enumerate(SEGMENTS):
        a = math.radians(i * SEGMENT_ANGLE)
        p = cal.to_image(1.12 * math.sin(a), 1.12 * math.cos(a))
        if p:
            cv2.putText(out, str(seg), (round(p[0]) - 8, round(p[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, yellow, 1, cv2.LINE_AA)
    for x, y in cal.points.values():
        cv2.drawMarker(out, (round(x), round(y)), white, cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
    return out


# ── Storage ──────────────────────────────────────────────────────────────────
class CalibrationStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._cals: dict[str, CameraCalibration] = {}
        self.load()

    def load(self) -> None:
        self._cals = {}
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text())
            for device, d in data.get("cameras", {}).items():
                self._cals[device] = CameraCalibration.from_json(device, d)
        except (ValueError, KeyError, TypeError):
            # A broken file shouldn't stop the scorer; it just reads as uncalibrated.
            self._cals = {}

    def _save(self) -> None:
        data = {"version": 1, "cameras": {d: c.to_json() for d, c in self._cals.items()}}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".calibration-")
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, self.path)

    def get(self, device: str) -> CameraCalibration | None:
        return self._cals.get(device)

    def put(self, cal: CameraCalibration) -> None:
        self._cals[cal.device] = cal
        self._save()

    def remove(self, device: str) -> None:
        if self._cals.pop(device, None) is not None:
            self._save()

    def all_for(self, devices: list[str]) -> list[CameraCalibration]:
        return [c for d in devices if (c := self._cals.get(d))]
