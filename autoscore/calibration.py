"""Board calibration: maps each camera's picture onto the board.

For each camera the user marks known points on the board in that camera's
picture: where the outer double wire crosses the middle of the 20, 6, 3 and
11, plus (optionally) the bull. Auto-detect (autodetect.py) can also add every
wire it finds on the double ring, and points along the ring itself.

From these we solve a homography: undistorted image pixel -> board
coordinates (normalised, see board.py: radius 1.0 = outside of the double
ring, +y towards the 20). If the camera's lens has been measured (lens.py),
points are undistorted first, so the homography holds across the picture.

Points are stored as raw picture pixels, so a saved calibration is simply
re-solved when its camera's lens is (re)measured.

Saved in config/calibration.json, keyed by camera device path (stable per USB
port).
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .board import BOARD_RADIUS_MM, RING_RADII_MM, SEGMENT_ANGLE, SEGMENTS, segment_at
from .lens import Lens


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

# Extra points: "wire" = a segment wire crossing the outer double wire (exact
# board position); "rim" = a point on the outer double wire whose angle came
# from a fit (constrains the ring's shape, not counted in the error).
WEIGHTS = {"target": 3.0, "wire": 3.0, "rim": 1.0}


class CalibrationError(ValueError):
    pass


@dataclass
class ExtraPoint:
    image: tuple[float, float]  # raw picture pixels
    board: tuple[float, float]  # normalised board coordinates
    kind: str  # "wire" | "rim"

    def to_json(self) -> dict:
        return {"image": [round(self.image[0], 2), round(self.image[1], 2)],
                "board": [round(self.board[0], 6), round(self.board[1], 6)], "kind": self.kind}

    @classmethod
    def from_json(cls, d: dict) -> "ExtraPoint":
        kind = d.get("kind", "wire")
        if kind not in ("wire", "rim"):
            raise CalibrationError(f"Unknown extra point kind: {kind}")
        return cls((float(d["image"][0]), float(d["image"][1])), (float(d["board"][0]), float(d["board"][1])), kind)


@dataclass
class CameraCalibration:
    device: str
    points: dict[str, tuple[float, float]]  # target -> raw image (x, y) pixels
    homography: np.ndarray  # undistorted image -> board
    image_size: tuple[int, int]  # (width, height)
    error_mm: float | None  # mean error over targets + wires; None with exactly 4 points
    created_at: str
    extra: list[ExtraPoint] = field(default_factory=list)
    lens: Lens | None = None

    @property
    def inverse(self) -> np.ndarray:
        return np.linalg.inv(self.homography)

    def _undistort(self, pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return self.lens.undistort(pts) if self.lens else list(pts)

    def to_board(self, x: float, y: float) -> tuple[float, float]:
        return _apply(self.homography, self._undistort([(x, y)]))[0]

    def to_image(self, bx: float, by: float) -> tuple[float, float] | None:
        """Board point -> raw image pixel, or None if it projects behind the camera."""
        p = self.inverse @ np.array([bx, by, 1.0])
        if p[2] <= 1e-9:
            return None
        u = (float(p[0] / p[2]), float(p[1] / p[2]))
        if self.lens:
            # Far outside the picture the lens model is meaningless.
            w, h = self.image_size
            if not (-w <= u[0] <= 2 * w and -h <= u[1] <= 2 * h):
                return u
            return self.lens.distort([u])[0]
        return u

    def to_json(self) -> dict:
        return {
            "points": {k: [round(v[0], 2), round(v[1], 2)] for k, v in self.points.items()},
            "extra": [e.to_json() for e in self.extra],
            "homography": self.homography.tolist(),
            "imageSize": list(self.image_size),
            "errorMm": None if self.error_mm is None else round(self.error_mm, 2),
            "lensCorrected": self.lens is not None,
            "createdAt": self.created_at,
        }


def _apply(h: np.ndarray, pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    a = np.hstack([np.asarray(pts, dtype=float), np.ones((len(pts), 1))]) @ h.T
    return [(float(x / w), float(y / w)) for x, y, w in a]


def _homography(src: np.ndarray, dst: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Weighted least-squares homography (normalised DLT) src -> dst, needs >= 4 points."""

    def norm(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = p.mean(axis=0)
        d = np.sqrt(((p - c) ** 2).sum(axis=1)).mean() or 1.0
        s = math.sqrt(2) / d
        t = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
        ph = np.hstack([p, np.ones((len(p), 1))]) @ t.T
        return ph[:, :2], t

    src, dst = np.asarray(src, dtype=float), np.asarray(dst, dtype=float)
    w = np.ones(len(src)) if weights is None else np.asarray(weights, dtype=float)
    s, ts = norm(src)
    d, td = norm(dst)
    rows = []
    for (x, y), (u, v), wi in zip(s, d, w):
        rows.append(wi * np.array([-x, -y, -1, 0, 0, 0, u * x, u * y, u]))
        rows.append(wi * np.array([0, 0, 0, -x, -y, -1, v * x, v * y, v]))
    _, _, vt = np.linalg.svd(np.asarray(rows))
    h = vt[-1].reshape(3, 3)
    h = np.linalg.inv(td) @ h @ ts
    return h / h[2, 2]


def solve(
    device: str,
    points: dict[str, tuple[float, float]],
    image_size: tuple[int, int],
    lens: Lens | None = None,
    extra: list[ExtraPoint] | None = None,
) -> CameraCalibration:
    extra = list(extra or [])
    unknown = set(points) - set(TARGETS)
    if unknown:
        raise CalibrationError(f"Unknown point(s): {', '.join(sorted(unknown))}")
    if len(points) < MIN_POINTS:
        raise CalibrationError(f"Mark at least {MIN_POINTS} points ({len(points)} so far)")
    names = list(points)
    raw = [tuple(map(float, points[n])) for n in names]
    if len({(round(x), round(y)) for x, y in raw}) < len(raw):
        raise CalibrationError("Two points are in the same place")

    und = lens.undistort(raw) if lens else raw
    und_extra = lens.undistort([e.image for e in extra]) if (lens and extra) else [e.image for e in extra]
    src = np.array(und + und_extra, dtype=float)
    dst = np.array([TARGETS[n] for n in names] + [e.board for e in extra], dtype=float)
    weights = np.array([WEIGHTS["target"]] * len(names) + [WEIGHTS[e.kind] for e in extra])
    h = _homography(src, dst, weights)
    if not np.all(np.isfinite(h)) or abs(np.linalg.det(h)) < 1e-12:
        raise CalibrationError("Those points don't make a usable mapping. Check each one is on the right spot")
    # A homography is only defined up to scale, sign included. Fix the sign so
    # the marked points have positive w; then "in front of the camera" is
    # simply w > 0 (otherwise it depends on whether pixel (0, 0) is below the
    # board's horizon).
    if (h @ np.array([*src[: len(names)].mean(axis=0), 1.0]))[2] < 0:
        h = -h

    cal = CameraCalibration(
        device=device,
        points={n: p for n, p in zip(names, raw)},
        homography=h,
        image_size=image_size,
        error_mm=None,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        extra=extra,
        lens=lens,
    )
    # Every point must land in front of the camera.
    if any((np.array([*p, 1.0]) @ cal.inverse.T)[2] <= 1e-9 for p in dst[: len(names)]):
        raise CalibrationError("Those points don't make a usable mapping. Check each one is on the right spot")
    # The cameras see the front of the board, so the mapping can't be a mirror
    # image. Image y points down and board y points up, so a correct mapping
    # flips orientation: its Jacobian determinant is negative.
    cx, cy = src[: len(names)].mean(axis=0)
    (x0, y0), (x1, y1), (x2, y2) = _apply(h, [(cx, cy), (cx + 1, cy), (cx, cy + 1)])
    if (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0) > 0:
        raise CalibrationError("The points look mirrored. Check the 6 and the 11 aren't swapped")

    # Error over the points with an exact board position (targets + wires).
    exact = [i for i in range(len(src)) if i < len(names) or extra[i - len(names)].kind == "wire"]
    if len(exact) > MIN_POINTS:
        mapped = _apply(h, [tuple(src[i]) for i in exact])
        cal.error_mm = float(np.mean([math.dist(m, tuple(dst[i])) * BOARD_RADIUS_MM for m, i in zip(mapped, exact)]))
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
    missing = sorted({segment_at(x, y) for (x, y), ok in zip(_RIM, rim) if not ok}, key=SEGMENTS.index)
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


# ── Overlay ──────────────────────────────────────────────────────────────────
def draw_overlay(image: Any, cal: CameraCalibration) -> Any:
    """Draws the board model (rings, wires, numbers, marked points) onto a copy of image.

    Lines are drawn as many short pieces so they bend with the lens, like the
    real wires do.
    """
    import cv2

    out = image.copy()
    green, yellow, white = (94, 197, 34), (11, 158, 245), (255, 255, 255)

    def poly(pts):
        img_pts = [cal.to_image(x, y) for x, y in pts]
        return np.array([[round(p[0]), round(p[1])] for p in img_pts if p is not None], dtype=np.int32)

    for r_mm in RING_RADII_MM:
        r = r_mm / BOARD_RADIUS_MM
        ring = poly([(r * math.sin(math.radians(a)), r * math.cos(math.radians(a))) for a in range(0, 361, 2)])
        if len(ring) > 1:
            cv2.polylines(out, [ring], False, green, 1, cv2.LINE_AA)
    r0, r1 = RING_RADII_MM[1] / BOARD_RADIUS_MM, 1.0
    for i in range(len(SEGMENTS)):
        a = math.radians(i * SEGMENT_ANGLE + SEGMENT_ANGLE / 2)
        line = poly([(r * math.sin(a), r * math.cos(a)) for r in np.linspace(r0, r1, 16)])
        if len(line) > 1:
            cv2.polylines(out, [line], False, green, 1, cv2.LINE_AA)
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
    """Board calibrations and lens measurements, in one JSON file.

    Board calibrations are stored as their points and re-solved on load (and
    whenever their camera's lens changes), so they always match the lens.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._cals: dict[str, CameraCalibration] = {}
        self._lenses: dict[str, Lens] = {}
        self.load()

    def load(self) -> None:
        self._cals, self._lenses = {}, {}
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text())
        except ValueError:
            return  # a broken file reads as uncalibrated rather than stopping the scorer
        for device, d in data.get("lenses", {}).items():
            try:
                self._lenses[device] = Lens.from_json(d)
            except (KeyError, TypeError, ValueError):
                pass
        for device, d in data.get("cameras", {}).items():
            try:
                cal = solve(
                    device,
                    {k: (float(v[0]), float(v[1])) for k, v in d["points"].items()},
                    (int(d["imageSize"][0]), int(d["imageSize"][1])),
                    self._lenses.get(device),
                    [ExtraPoint.from_json(e) for e in d.get("extra", [])],
                )
                cal.created_at = d.get("createdAt", cal.created_at)
                self._cals[device] = cal
            except (KeyError, TypeError, ValueError):
                pass

    def _save(self) -> None:
        data = {
            "version": 2,
            "cameras": {d: c.to_json() for d, c in self._cals.items()},
            "lenses": {d: lens.to_json() for d, lens in self._lenses.items()},
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".calibration-")
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, self.path)

    # Board calibrations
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

    # Lenses
    def lens(self, device: str) -> Lens | None:
        return self._lenses.get(device)

    def put_lens(self, device: str, lens: Lens | None) -> str | None:
        """Sets (or clears) a camera's lens and re-solves its board calibration.

        Returns a message if the board calibration had to be dropped.
        """
        if lens is None:
            self._lenses.pop(device, None)
        else:
            self._lenses[device] = lens
        note = None
        old = self._cals.get(device)
        if old:
            try:
                cal = solve(device, old.points, old.image_size, lens, old.extra)
                cal.created_at = old.created_at
                self._cals[device] = cal
            except CalibrationError as e:
                del self._cals[device]
                note = f"The board calibration no longer fits with the new lens and was removed ({e}). Calibrate the board again."
        self._save()
        return note
