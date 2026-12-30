"""Finds a newly landed dart in one camera's picture.

Given the picture before the throw and the picture after it has settled:

1. **Change mask:** pixels that changed (grey level or colour), cleaned up.
   The biggest changed area is the new dart.
2. **Axis:** a straight line fitted through the dart's pixels (after lens
   correction, so it really is straight).
3. **Tip end:** the dart is narrow at the point and wide at the flight, and
   the point has to be on the board.
4. **Board line:** the axis, mapped onto the board by the camera's
   calibration. The dart's axis passes through the spot where it went in, so
   this line on the board passes through the hit, whatever the dart's angle.
   With two or more cameras, the hit is where their lines cross (fusion.py).

Only the tip itself is uncertain along the line (the point is thin and can
disappear into the board's colours), so the tip is a weaker clue than the line.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .calibration import CameraCalibration

DIFF_THRESHOLD = 28  # grey/colour change (0-255) that counts as "changed"
MIN_DART_PX = 60  # changed area smaller than this is noise
MIN_LENGTH_PX = 25  # a dart is long and thin
BUSY_FRACTION = 0.12  # more of the picture than this changed: a person, not a dart
END_FRACTION = 0.2  # how much of each end to measure the width over
MAX_FIT_POINTS = 1500


@dataclass
class DartView:
    """One camera's view of a new dart."""

    camera: int
    tip_image: tuple[float, float]  # raw pixels
    tip: tuple[float, float]  # board (normalised)
    line_point: tuple[float, float]  # board: a point on the axis line (the tip)
    line_dir: tuple[float, float]  # board: unit direction of the axis line
    length_px: float
    area_px: int
    mask: Any  # bool array, the dart's pixels (for spotting a bounce-out later)

    def to_json(self) -> dict:
        return {
            "camera": self.camera,
            "tipImage": [round(self.tip_image[0], 1), round(self.tip_image[1], 1)],
            "tip": [round(self.tip[0], 4), round(self.tip[1], 4)],
            "lengthPx": round(self.length_px, 1),
            "areaPx": self.area_px,
        }


def change_mask(before: Any, after: Any, threshold: int = DIFF_THRESHOLD) -> np.ndarray:
    """Pixels that changed between two BGR pictures, as a bool array."""
    import cv2

    a = cv2.GaussianBlur(before, (3, 3), 0)
    b = cv2.GaussianBlur(after, (3, 3), 0)
    diff = cv2.absdiff(a, b).max(axis=2)
    mask = (diff > threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return mask.astype(bool)


def changed_fraction(mask: np.ndarray) -> float:
    return float(mask.mean())


def _largest_blob(mask: np.ndarray) -> np.ndarray | None:
    import cv2

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[best, cv2.CC_STAT_AREA] < MIN_DART_PX:
        return None
    blob = labels == best
    # Parts of the same dart can be split by a background that matches its
    # colour (a grey barrel on a black segment): add any decent-sized blob
    # lying on the main blob's axis.
    ys, xs = np.nonzero(blob)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    for i in range(1, n):
        if i == best or stats[i, cv2.CC_STAT_AREA] < 12:
            continue
        cx, cy = stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] / 2, stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] / 2
        off = abs((cx - x0) * vy - (cy - y0) * vx)
        if off < 6:
            blob |= labels == i
    return blob


def find_dart(before: Any, after: Any, cal: CameraCalibration, camera: int = 0,
              mask: np.ndarray | None = None) -> DartView | None:
    """The new dart in this camera's picture, or None if there isn't a clear one."""
    import cv2

    if mask is None:
        mask = change_mask(before, after)
    if changed_fraction(mask) > BUSY_FRACTION:
        return None
    blob = _largest_blob(mask)
    if blob is None:
        return None

    ys, xs = np.nonzero(blob)
    raw = np.column_stack([xs, ys]).astype(float)
    if len(raw) > MAX_FIT_POINTS:
        raw = raw[np.linspace(0, len(raw) - 1, MAX_FIT_POINTS).astype(int)]
    und = np.asarray(cal.lens.undistort([tuple(p) for p in raw]) if cal.lens else raw, dtype=np.float32)

    vx, vy, x0, y0 = cv2.fitLine(und, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    d = np.array([vx, vy], float)
    c = np.array([x0, y0], float)
    rel = und - c
    t = rel @ d
    across = rel @ np.array([-d[1], d[0]])
    lo, hi = float(t.min()), float(t.max())
    length = hi - lo
    if length < MIN_LENGTH_PX:
        return None

    # Which end is the point? Narrower, and on the board.
    span = END_FRACTION * length

    def width(end_t: float, inward: float) -> float:
        sel = (t - end_t) * inward <= span
        a = across[sel]
        return float(np.percentile(a, 90) - np.percentile(a, 10)) if len(a) > 3 else 0.0

    ends = [(lo, 1.0), (hi, -1.0)]
    widths = [width(e, s) for e, s in ends]
    on_board = []
    for e, _ in ends:
        bx, by = _und_to_board(cal, tuple(c + d * e))
        on_board.append(math.hypot(bx, by) <= 1.08)
    if on_board[0] != on_board[1]:
        tip_index = 0 if on_board[0] else 1
    else:
        tip_index = 0 if widths[0] <= widths[1] else 1
    tip_t = ends[tip_index][0]
    toward_flight = d * ends[tip_index][1]

    tip_und = c + d * tip_t
    tip_board = _und_to_board(cal, tuple(tip_und))
    further = _und_to_board(cal, tuple(tip_und + toward_flight * max(20.0, length / 2)))
    ld = np.array(further) - np.array(tip_board)
    norm = float(np.hypot(*ld))
    if not math.isfinite(norm) or norm < 1e-9:
        return None
    tip_raw = cal.lens.distort([tuple(tip_und)])[0] if cal.lens else (float(tip_und[0]), float(tip_und[1]))
    return DartView(
        camera=camera,
        tip_image=(float(tip_raw[0]), float(tip_raw[1])),
        tip=tip_board,
        line_point=tip_board,
        line_dir=(float(ld[0] / norm), float(ld[1] / norm)),
        length_px=length,
        area_px=int(blob.sum()),
        mask=blob,
    )


def _und_to_board(cal: CameraCalibration, p: tuple[float, float]) -> tuple[float, float]:
    v = cal.homography @ np.array([p[0], p[1], 1.0])
    return (float(v[0] / v[2]), float(v[1] / v[2]))
