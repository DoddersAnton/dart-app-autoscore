"""Combines the cameras' views of one dart into a single spot on the board.

Each camera gives a line on the board that passes through the hit (the
dart's axis, see darts.py) and a rough tip position along it. The hit is the
point closest to all the lines, nudged towards the tips; with one camera it
is that camera's tip.

A camera whose view disagrees badly with the others (usually because another
dart hides this one) is dropped when there are three.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .board import BOARD_RADIUS_MM, Hit, distance_to_wire_mm, score_point
from .darts import DartView

LINE_WEIGHT = 1.0
TIP_WEIGHT = 0.01  # tips are rough along the line; mainly a tie-break when lines are near parallel
OUTLIER_MM = 8.0
GOOD_RESIDUAL_MM = 2.0
LOW_CONFIDENCE = 0.7


@dataclass
class Located:
    x: float  # board, normalised
    y: float
    hit: Hit
    confidence: float  # 0-1; below LOW_CONFIDENCE the tracker asks the user to check
    residual_mm: float  # how far the cameras' lines are from the answer (rms)
    wire_mm: float  # distance to the nearest wire
    cameras: list[int]

    @property
    def low_confidence(self) -> bool:
        return self.confidence < LOW_CONFIDENCE

    def to_json(self) -> dict:
        return {
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "segment": self.hit.segment,
            "multiplier": self.hit.multiplier,
            "label": self.hit.label,
            "score": self.hit.score,
            "confidence": round(self.confidence, 2),
            "lowConfidence": self.low_confidence,
            "residualMm": round(self.residual_mm, 2),
            "wireMm": round(self.wire_mm, 2),
            "cameras": self.cameras,
        }


def _solve(views: list[DartView]) -> np.ndarray:
    a = np.zeros((2, 2))
    b = np.zeros(2)
    for v in views:
        p = np.array(v.line_point) * BOARD_RADIUS_MM
        n = np.array([-v.line_dir[1], v.line_dir[0]])
        nn = np.outer(n, n) * LINE_WEIGHT
        a += nn
        b += nn @ p
        t = np.array(v.tip) * BOARD_RADIUS_MM
        a += np.eye(2) * TIP_WEIGHT
        b += TIP_WEIGHT * t
    return np.linalg.solve(a, b)


def _line_distances(views: list[DartView], p: np.ndarray) -> list[float]:
    out = []
    for v in views:
        q = np.array(v.line_point) * BOARD_RADIUS_MM
        n = np.array([-v.line_dir[1], v.line_dir[0]])
        out.append(abs(float((p - q) @ n)))
    return out


def locate(views: list[DartView], wire_warning_mm: float = 1.5) -> Located | None:
    views = [v for v in views if v is not None]
    if not views:
        return None
    p = _solve(views)
    if len(views) >= 3 and max(_line_distances(views, p)) > OUTLIER_MM:
        # One camera disagrees. A least-squares answer is dragged towards a bad
        # line, so instead try leaving each camera out: the rest should cross
        # near their own tips, and the camera left out should miss.
        best = None
        for k in range(len(views)):
            rest = views[:k] + views[k + 1:]
            q = _solve(rest)
            cost = sum(math.dist(q, np.array(v.tip) * BOARD_RADIUS_MM) for v in rest) / len(rest)
            cost += 3 * max(_line_distances(rest, q))
            if best is None or cost < best[0]:
                best = (cost, k, q)
        _, k, q = best
        if _line_distances([views[k]], q)[0] > OUTLIER_MM:
            views = views[:k] + views[k + 1:]
            p = q

    if len(views) >= 2:
        residual = math.sqrt(float(np.mean(np.square(_line_distances(views, p)))))
        fit = math.exp(-((residual / (2 * GOOD_RESIDUAL_MM)) ** 2))
    else:
        residual = 0.0
        fit = 0.6  # one camera can't check itself
    x, y = float(p[0] / BOARD_RADIUS_MM), float(p[1] / BOARD_RADIUS_MM)
    wire = distance_to_wire_mm(x, y)
    confidence = fit
    if wire < wire_warning_mm:
        # Always flagged (< LOW_CONFIDENCE), lower the nearer the wire.
        confidence *= 0.45 + 0.24 * (wire / wire_warning_mm)
    return Located(
        x=x, y=y, hit=score_point(x, y), confidence=confidence, residual_mm=residual, wire_mm=wire,
        cameras=sorted(v.camera for v in views),
    )
