"""Dart detection, fusion and the scoring loop, on a synthetic 3-camera rig."""

import json
import math

import numpy as np
import pytest

from autoscore import calibration as calib
from autoscore import darts, drift, fusion
from autoscore.board import Hit, point_for, score_point
from autoscore.cameras import Frame
from autoscore.recorder import Recorder
from autoscore.scorer import HAND_FRACTION, OBSTRUCTED_RESET_S, SETTLE_TICKS, Scorer
from tests import synthetic as s

pytest.importorskip("cv2")

RIG = s.rig()
CALS = [c.calibration(f"/fake/{i}") for i, c in enumerate(RIG)]
BOARDS = [c.board_image() for c in RIG]


def views_for(tip, tilt=(0.0, 0.0), cams=range(3)):
    out = []
    for i in cams:
        after = s.draw_dart(BOARDS[i], RIG[i], tip, tilt)
        out.append(darts.find_dart(BOARDS[i], after, CALS[i], i))
    return out


# ── one camera ──────────────────────────────────────────────────────────────
@pytest.mark.parametrize("cam", [0, 1, 2])
def test_dart_line_passes_through_the_hit(cam):
    tip = point_for(20, 3)
    v = views_for(tip, (4, -6), [cam])[0]
    assert v is not None
    p = np.array(tip) * 170
    q = np.array(v.line_point) * 170
    n = np.array([-v.line_dir[1], v.line_dir[0]])
    assert abs((p - q) @ n) < 2.0  # mm off the line
    assert math.dist(v.tip, tip) * 170 < 15  # the tip itself is rougher


def test_no_dart_when_nothing_changed():
    assert darts.find_dart(BOARDS[0], BOARDS[0].copy(), CALS[0]) is None


def test_no_dart_when_a_hand_fills_the_view():
    big = BOARDS[0].copy()
    big[50:400, 100:560] = (120, 150, 205)
    assert darts.find_dart(BOARDS[0], big, CALS[0]) is None


# ── fusion ──────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("hit", [Hit(20, 3), Hit(16, 2), Hit(25, 2), Hit(25, 1), Hit(5, 1), Hit(11, 3), Hit(3, 2), Hit(19, 1)])
def test_three_cameras_score_known_darts(hit):
    tip = point_for(hit.segment, hit.multiplier)
    loc = fusion.locate(views_for(tip, (3, -5)))
    assert loc.hit == hit
    assert math.hypot(loc.x - tip[0], loc.y - tip[1]) * 170 < 2.5
    assert loc.cameras == [0, 1, 2]


def test_random_darts_accuracy():
    rng = np.random.default_rng(7)
    errors, wrong_unflagged = [], 0
    for _ in range(25):
        r, a = math.sqrt(rng.uniform(0, 1)), rng.uniform(0, 2 * math.pi)
        tip = (r * math.sin(a), r * math.cos(a))
        loc = fusion.locate(views_for(tip, tuple(rng.uniform(-12, 12, 2))))
        errors.append(math.hypot(loc.x - tip[0], loc.y - tip[1]) * 170)
        if loc.hit != score_point(*tip) and not loc.low_confidence:
            wrong_unflagged += 1
    assert np.mean(errors) < 1.2 and max(errors) < 3.5
    assert wrong_unflagged <= 1


def test_one_camera_still_scores_but_with_low_confidence():
    tip = point_for(20, 1)
    loc = fusion.locate(views_for(tip, cams=[1]))
    assert loc.hit == Hit(20, 1) and loc.cameras == [1]
    assert loc.low_confidence


def test_bad_camera_is_dropped():
    tip = point_for(14, 1)
    vs = views_for(tip)
    bad = vs[2]
    vs[2] = darts.DartView(2, bad.tip_image, (0.5, -0.5), (0.5, -0.5), (1.0, 0.0), bad.length_px, bad.area_px, bad.mask)
    loc = fusion.locate(vs)
    assert loc.hit == Hit(14, 1) and loc.cameras == [0, 1]


def test_near_wire_is_low_confidence():
    # On the wire between 20 and 1, in the single area.
    a = math.radians(9)
    tip = (0.45 * math.sin(a), 0.45 * math.cos(a))
    loc = fusion.locate(views_for(tip))
    assert loc.wire_mm < 1.5 and loc.low_confidence


# ── camera position and movement ───────────────────────────────────────────
def test_camera_position():
    clocks = [drift.position(c)["clock"] for c in CALS]
    elevations = [drift.position(c)["elevationDeg"] for c in CALS]
    assert clocks == pytest.approx([6, 2, 10], abs=0.1)
    assert elevations == pytest.approx([32, 22, 24], abs=0.5)
    assert drift.spacing([180, 60, 300]) == [120, 120, 120]
    assert drift.advice([{"name": f"Cam {i}", "position": drift.position(c), "coverage": calib.coverage(c)}
                         for i, c in enumerate(CALS)]) == []


def test_advice_spots_bunched_and_flat_cameras():
    cams = [s.RigCamera(170, 8), s.RigCamera(190, 30)]
    tips = drift.advice([{"name": f"Cam {i}", "position": drift.position(c.calibration()), "coverage": None}
                         for i, c in enumerate(cams)])
    assert any("very flat" in t for t in tips)
    assert any("close together" in t for t in tips)


def test_drift_check_measures_movement():
    moved = s.RigCamera(60, 22, aim=(6, -4))
    r = drift.check(CALS[1], moved.board_image())
    truth = drift.movement_mm(CALS[1], moved.calibration())
    assert r.ok and r.moved_mm == pytest.approx(truth, abs=1.5)
    assert r.can_auto_fix
    still = drift.check(CALS[1], BOARDS[1])
    assert still.ok and still.moved_mm < drift.MOVED_MM


# ── the scoring loop ────────────────────────────────────────────────────────
class FakeCam:
    def __init__(self, index, image):
        self.index, self.device, self.name = index, f"/fake/{index}", f"Cam {index + 1}"
        self.image, self.seq = image, 0

    def show(self, image):
        self.image = image

    def latest(self):
        self.seq += 1
        return Frame(self.seq, 0.0, self.image)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


@pytest.fixture
def rig(tmp_path):
    store = calib.CalibrationStore(tmp_path / "calibration.json")
    for c in CALS:
        store.put(c)
    cams = [FakeCam(i, BOARDS[i]) for i in range(3)]
    clock = Clock()
    scorer = Scorer(cams, store, recorder=Recorder(tmp_path / "rec"), clock=clock, drift_interval_s=1e9)
    return scorer, cams, clock, store, tmp_path


def tick(scorer, clock, n=1):
    for _ in range(n):
        clock.t += 0.1
        scorer.step()


def show(cams, images):
    for c, im in zip(cams, images):
        c.show(im)


def throw(scorer, cams, clock, board_images, tip, tilt=(0, 0), seed=0):
    """A hand passes, then a dart is in the board. Returns the new pictures."""
    show(cams, [s.draw_hand(im, seed) for im in board_images])
    tick(scorer, clock, 2)
    after = [s.draw_dart(im, RIG[i], tip, tilt) for i, im in enumerate(board_images)]
    show(cams, after)
    tick(scorer, clock, SETTLE_TICKS + 2)
    return after


def test_three_darts_then_takeout(rig):
    scorer, cams, clock, _, tmp = rig
    tick(scorer, clock, 3)
    assert scorer.state == "ready"
    imgs = BOARDS
    for i, hit in enumerate([Hit(20, 3), Hit(20, 1), Hit(5, 1)]):
        imgs = throw(scorer, cams, clock, imgs, point_for(hit.segment, hit.multiplier), (2 * i, -3), seed=i)
        assert [d.hit for d in scorer.turn.darts][-1] == hit
    assert scorer.turn.total == 85 and scorer.state == "takeout"

    # Takeout: a hand, then the empty board.
    show(cams, [s.draw_hand(im, 9) for im in imgs])
    tick(scorer, clock, 2)
    show(cams, BOARDS)
    tick(scorer, clock, SETTLE_TICKS + 2)
    assert scorer.turn.darts == [] and scorer.state == "ready"
    assert scorer.history[-1].total == 85 and scorer.history[-1].closed
    snap = scorer.snapshot()
    assert snap["previous"]["total"] == 85
    assert [e["kind"] for e in snap["events"]].count("dart") == 3
    saved = sorted((tmp / "rec" / "darts").iterdir())
    assert len(saved) == 3 and (saved[0] / "cam1-after.jpg").exists()
    assert json.loads((saved[0] / "meta.json").read_text())["located"]["label"] == "T20"


def test_bounce_out(rig):
    scorer, cams, clock, _, _ = rig
    tick(scorer, clock, 3)
    throw(scorer, cams, clock, BOARDS, point_for(1, 1))
    assert scorer.turn.darts[0].hit == Hit(1, 1)
    # The dart drops out: no hand, the board is as it was.
    show(cams, BOARDS)
    tick(scorer, clock, SETTLE_TICKS + 2)
    assert len(scorer.turn.darts) == 1 and scorer.turn.darts[0].bounced
    assert scorer.turn.total == 0 and not scorer.history


def test_checkout_takeout_before_three_darts(rig):
    scorer, cams, clock, _, _ = rig
    tick(scorer, clock, 3)
    imgs = throw(scorer, cams, clock, BOARDS, point_for(16, 2))
    show(cams, [s.draw_hand(im, 4) for im in imgs])
    tick(scorer, clock, 2)
    assert scorer.peak_motion >= HAND_FRACTION
    show(cams, BOARDS)
    tick(scorer, clock, SETTLE_TICKS + 2)
    assert scorer.history[-1].total == 32 and scorer.turn.darts == []


def test_someone_standing_in_the_way(rig):
    scorer, cams, clock, _, _ = rig
    tick(scorer, clock, 3)
    blocked = [im.copy() for im in BOARDS]
    for im in blocked:
        im[40:440, 60:580] = (90, 110, 160)
    show(cams, blocked)
    tick(scorer, clock, SETTLE_TICKS + 2)
    assert scorer.state == "obstructed" and not scorer.turn.darts
    tick(scorer, clock, int(OBSTRUCTED_RESET_S / 0.1) + 2)
    assert scorer.state == "ready"


def test_corrections_and_manual_darts(rig):
    scorer, cams, clock, _, tmp = rig
    tick(scorer, clock, 3)
    throw(scorer, cams, clock, BOARDS, point_for(20, 1))
    assert scorer.correct(1, 1, 1)
    assert scorer.turn.darts[0].hit == Hit(1, 1) and scorer.turn.darts[0].corrected
    rec = next((tmp / "rec" / "darts").iterdir())
    assert json.loads((rec / "meta.json").read_text())["truth"] == {"segment": 1, "multiplier": 1}
    assert scorer.add_manual(20, 3)
    assert scorer.turn.total == 61
    assert scorer.remove(1)
    assert [d.hit for d in scorer.turn.darts] == [Hit(20, 3)] and scorer.turn.darts[0].index == 1
    scorer.next_turn()
    assert scorer.turn.darts == [] and scorer.history[-1].total == 60


def test_waits_until_calibrated(tmp_path):
    store = calib.CalibrationStore(tmp_path / "c.json")
    scorer = Scorer([FakeCam(0, BOARDS[0])], store, clock=Clock())
    scorer.step()
    assert scorer.state == "waiting" and "Calibrate" in scorer.message


def test_moved_camera_is_fixed_or_taken_out(rig):
    scorer, cams, clock, store, _ = rig
    tick(scorer, clock, 3)
    old = store.get("/fake/1").homography.copy()
    nudged = s.RigCamera(60, 22, aim=(6, -4)).board_image()
    out = scorer.check_camera(1, nudged, auto_fix=True)
    assert out["fixed"] and not np.allclose(store.get("/fake/1").homography, old)
    assert drift.check(store.get("/fake/1"), nudged).moved_mm < drift.MOVED_MM

    knocked = s.RigCamera(60, 22, aim=(70, 30)).board_image()
    out = scorer.check_camera(1, knocked, auto_fix=True)
    if out["ok"] and out.get("tooFar"):
        assert scorer.snapshot()["cameras"][1]["alert"]
        assert 1 not in scorer._usable()
