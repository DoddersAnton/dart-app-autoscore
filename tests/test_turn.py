from autoscore.board import Hit
from autoscore.turn import Turn


def test_three_darts_then_full():
    t = Turn()
    assert t.add(Hit(20, 3), 0, 0.6, 0.9).index == 1
    assert t.add(Hit(20, 3), 0, 0.6, 0.9).index == 2
    assert t.add(Hit(20, 3), 0, 0.6, 0.9).index == 3
    assert t.total == 180
    assert t.add(Hit(1, 1), 0, 0.5, 0.9) is None


def test_bounce_scores_nothing_but_counts_as_thrown():
    t = Turn()
    t.add(Hit(20, 1), 0, 0.5, 0.9)
    assert t.bounce(1)
    assert t.total == 0
    assert len(t.darts) == 1


def test_correction():
    t = Turn()
    t.add(Hit(1, 1), 0, 0.5, 0.4)
    assert t.correct(1, Hit(20, 1))
    assert t.total == 20
    assert t.darts[0].confidence == 1.0


def test_takeout_closes_and_starts_new_turn():
    t = Turn()
    t.add(Hit(19, 3), 0, 0.6, 0.9)
    nxt = t.takeout()
    assert t.closed and t.add(Hit(1, 1), 0, 0.5, 0.9) is None
    assert nxt.id != t.id and nxt.darts == []
