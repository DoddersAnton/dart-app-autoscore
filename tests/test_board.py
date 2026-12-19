import math

import pytest

from autoscore.board import (
    BOARD_RADIUS_MM,
    MISS,
    SEGMENTS,
    Hit,
    distance_to_wire_mm,
    point_for,
    score_point,
    segment_at,
)


def mm(r_mm: float, theta_deg: float) -> tuple[float, float]:
    """Point at r_mm from centre, theta clockwise from the top."""
    t = math.radians(theta_deg)
    r = r_mm / BOARD_RADIUS_MM
    return (r * math.sin(t), r * math.cos(t))


def test_segment_order_clockwise_from_top():
    assert segment_at(0, 1) == 20
    assert segment_at(1, 0) == 6
    assert segment_at(0, -1) == 3
    assert segment_at(-1, 0) == 11


@pytest.mark.parametrize("segment", SEGMENTS)
@pytest.mark.parametrize("multiplier", [1, 2, 3])
def test_every_scoring_area_round_trips(segment, multiplier):
    assert score_point(*point_for(segment, multiplier)) == Hit(segment, multiplier)


def test_bulls():
    assert score_point(0, 0) == Hit(25, 2)
    assert score_point(*mm(6.0, 45)) == Hit(25, 2)
    assert score_point(*mm(10.0, 200)) == Hit(25, 1)
    assert Hit(25, 2).score == 50 and Hit(25, 2).is_double
    assert Hit(25, 1).score == 25 and not Hit(25, 1).is_double


def test_ring_boundaries():
    assert score_point(*mm(98.9, 0)) == Hit(20, 1)
    assert score_point(*mm(99.1, 0)) == Hit(20, 3)
    assert score_point(*mm(107.1, 0)) == Hit(20, 1)
    assert score_point(*mm(161.9, 0)) == Hit(20, 1)
    assert score_point(*mm(162.1, 0)) == Hit(20, 2)
    assert score_point(*mm(169.9, 0)) == Hit(20, 2)
    assert score_point(*mm(170.1, 0)) == MISS


def test_segment_boundaries_either_side_of_the_20():
    assert score_point(*mm(130, 8.9)) == Hit(20, 1)
    assert score_point(*mm(130, 9.1)) == Hit(1, 1)
    assert score_point(*mm(130, -8.9)) == Hit(20, 1)
    assert score_point(*mm(130, -9.1)) == Hit(5, 1)


def test_labels():
    assert Hit(20, 3).label == "T20"
    assert Hit(16, 2).label == "D16"
    assert Hit(5, 1).label == "5"
    assert Hit(25, 2).label == "BULL"
    assert Hit(25, 1).label == "25"
    assert MISS.label == "MISS"


def test_distance_to_wire():
    # Centre of the treble: 4 mm from either treble wire, far from dividers.
    assert distance_to_wire_mm(*mm(103, 0)) == pytest.approx(4.0)
    # Right on a segment divider.
    assert distance_to_wire_mm(*mm(130, 9)) == pytest.approx(0.0, abs=1e-6)
    # Right on the double wire.
    assert distance_to_wire_mm(*mm(170, 0)) == pytest.approx(0.0, abs=1e-6)
