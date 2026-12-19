"""Dartboard geometry and scoring.

Board coordinates are normalised: the centre is (0, 0), +y points to the 20,
+x points to the 6, and the outside of the double ring is radius 1.0.
Everything upstream (camera calibration, multi-camera fusion) produces a point
in these coordinates; this module turns it into a score.

Radii follow the WDF/BDO regulation board, in millimetres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

BOARD_RADIUS_MM = 170.0

# Ring boundaries (mm from centre). Wires sit exactly on these radii.
BULL_MM = 6.35
OUTER_BULL_MM = 15.9
TREBLE_IN_MM = 99.0
TREBLE_OUT_MM = 107.0
DOUBLE_IN_MM = 162.0
DOUBLE_OUT_MM = 170.0

RING_RADII_MM = (BULL_MM, OUTER_BULL_MM, TREBLE_IN_MM, TREBLE_OUT_MM, DOUBLE_IN_MM, DOUBLE_OUT_MM)

# Segment numbers clockwise from the top.
SEGMENTS = (20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5)
SEGMENT_ANGLE = 360.0 / len(SEGMENTS)  # 18 degrees


@dataclass(frozen=True)
class Hit:
    """Where a dart scored.

    segment: 1-20, 25 for the bull area, 0 for a miss.
    multiplier: 0 (miss), 1, 2 or 3. The bull is segment 25 x2, so it counts
    as a double for checkouts; the outer bull is 25 x1.
    """

    segment: int
    multiplier: int

    @property
    def score(self) -> int:
        return self.segment * self.multiplier

    @property
    def is_double(self) -> bool:
        return self.multiplier == 2

    @property
    def label(self) -> str:
        if self.multiplier == 0:
            return "MISS"
        if self.segment == 25:
            return "BULL" if self.multiplier == 2 else "25"
        prefix = {1: "", 2: "D", 3: "T"}[self.multiplier]
        return f"{prefix}{self.segment}"


MISS = Hit(0, 0)


def _clockwise_angle_from_top(x: float, y: float) -> float:
    """Angle in degrees, 0 at the top (the 20), increasing clockwise."""
    return (90.0 - math.degrees(math.atan2(y, x))) % 360.0


def segment_at(x: float, y: float) -> int:
    """Which numbered segment (1-20) a point's angle falls in."""
    theta = _clockwise_angle_from_top(x, y)
    index = int(((theta + SEGMENT_ANGLE / 2) % 360.0) // SEGMENT_ANGLE)
    return SEGMENTS[index]


def score_point(x: float, y: float) -> Hit:
    """Score a point given in normalised board coordinates."""
    r_mm = math.hypot(x, y) * BOARD_RADIUS_MM
    if r_mm <= BULL_MM:
        return Hit(25, 2)
    if r_mm <= OUTER_BULL_MM:
        return Hit(25, 1)
    if r_mm > DOUBLE_OUT_MM:
        return MISS

    segment = segment_at(x, y)
    if TREBLE_IN_MM < r_mm <= TREBLE_OUT_MM:
        return Hit(segment, 3)
    if DOUBLE_IN_MM < r_mm <= DOUBLE_OUT_MM:
        return Hit(segment, 2)
    return Hit(segment, 1)


def distance_to_wire_mm(x: float, y: float) -> float:
    """Distance in mm from a point to the nearest wire (ring or segment divider).

    Used for confidence: a dart within a millimetre or two of a wire is easy
    to misread, so the scorer flags it for the user to check.
    """
    r_mm = math.hypot(x, y) * BOARD_RADIUS_MM
    nearest = min(abs(r_mm - ring) for ring in RING_RADII_MM)

    # Segment dividers only run between the outer bull and the double ring.
    if OUTER_BULL_MM < r_mm <= DOUBLE_OUT_MM:
        theta = _clockwise_angle_from_top(x, y)
        offset = (theta + SEGMENT_ANGLE / 2) % SEGMENT_ANGLE  # 0..18 within the segment
        to_divider_deg = min(offset, SEGMENT_ANGLE - offset)
        nearest = min(nearest, r_mm * math.sin(math.radians(to_divider_deg)))
    return nearest


def point_for(segment: int, multiplier: int) -> tuple[float, float]:
    """The centre of a scoring area, in normalised coordinates.

    Handy for tests, calibration checks and drawing hits on the screen.
    """
    if segment == 25:
        r_mm = BULL_MM / 2 if multiplier == 2 else (BULL_MM + OUTER_BULL_MM) / 2
        return (0.0, r_mm / BOARD_RADIUS_MM)
    if segment == 0:
        return (0.0, 1.2)
    r_mm = {
        1: (OUTER_BULL_MM + TREBLE_IN_MM) / 2,
        3: (TREBLE_IN_MM + TREBLE_OUT_MM) / 2,
        2: (DOUBLE_IN_MM + DOUBLE_OUT_MM) / 2,
    }[multiplier]
    theta = math.radians(SEGMENTS.index(segment) * SEGMENT_ANGLE)
    r = r_mm / BOARD_RADIUS_MM
    return (r * math.sin(theta), r * math.cos(theta))
