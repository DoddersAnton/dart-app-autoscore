import threading
import time

import numpy as np
import pytest

pytest.importorskip("cv2")

from autoscore import calibration as calib  # noqa: E402
from autoscore import lens as lensmod  # noqa: E402
from autoscore.cameras import Frame  # noqa: E402
from tests.synthetic import (  # noqa: E402
    G,
    chessboard_image,
    chessboard_image_from_corners,
    chessboard_views,
    lens_model,
    project,
)


def test_distort_and_undistort_round_trip():
    lens = lens_model()
    pts = [(x, y) for x in range(10, 640, 70) for y in range(10, 480, 60)]
    back = lens.distort(lens.undistort(pts))
    assert np.allclose(back, pts, atol=0.01)
    # The lens really bends: corners move a lot, the centre hardly at all.
    und = lens.undistort([(10, 10), (322, 238)])
    assert np.hypot(und[0][0] - 10, und[0][1] - 10) > 20
    assert np.hypot(und[1][0] - 322, und[1][1] - 238) < 0.01


def _flatness_px(corners: np.ndarray) -> float:
    """RMS misfit of a homography from the flat pattern to these corners."""
    import cv2

    obj = lensmod.pattern_points()[:, :2].astype(np.float32)
    h, _ = cv2.findHomography(obj, corners.astype(np.float32))
    proj = cv2.perspectiveTransform(obj.reshape(-1, 1, 2), h).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum((proj - corners) ** 2, axis=1))))


def test_calibrate_recovers_the_lens():
    truth = lens_model()
    lens = lensmod.calibrate(chessboard_views(truth), (640, 480))
    assert lens.rms_px < 0.3
    assert lens.dist[0] == pytest.approx(truth.dist[0], abs=0.03)
    # On views it hasn't seen, the corrected pattern is a true flat grid again.
    raw_fit, corrected_fit = [], []
    for raw in chessboard_views(truth, n=6, seed=11):
        corrected = np.array(lens.undistort([tuple(p) for p in raw]))
        raw_fit.append(_flatness_px(raw))
        corrected_fit.append(_flatness_px(corrected))
    assert max(corrected_fit) < 0.3
    assert np.mean(raw_fit) > 1.5 * np.mean(corrected_fit)


def test_calibrate_needs_enough_views():
    with pytest.raises(lensmod.LensError, match="at least"):
        lensmod.calibrate(chessboard_views(n=4), (640, 480))


def test_find_pattern_in_a_picture():
    import cv2

    img = chessboard_image(np.array([(120, 90), (520, 110), (500, 400), (140, 380)]))
    corners = lensmod.find_pattern(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    assert corners is not None and corners.shape == (54, 2)
    assert lensmod.find_pattern(np.full((480, 640), 128, np.uint8)) is None


class SlideCamera:
    """Fake camera: shows each picture for a few frames, then the next."""

    index, width, height = 0, 640, 480

    def __init__(self, images, repeat=3):
        self.frames = [img for img in images for _ in range(repeat)]
        self.seq = 0

    def wait_for_frame(self, after_seq=0, timeout=1.0):
        if self.seq >= len(self.frames):
            time.sleep(0.01)
            return None
        img = self.frames[self.seq]
        self.seq += 1
        return Frame(self.seq, time.monotonic(), img)


def _pattern_pictures(n=14, seed=5):
    """Pictures of the pattern from n poses of one (straight-lens) camera."""
    return [chessboard_image_from_corners(c) for c in chessboard_views(n=n, seed=seed)]


def test_session_collects_still_new_views_and_solves(monkeypatch):
    monkeypatch.setattr(lensmod.LensSession, "INTERVAL_S", 0.0)
    cam = SlideCamera(_pattern_pictures())
    got = []
    session = lensmod.LensSession(cam, on_done=got.append).start()
    end = time.time() + 20
    while time.time() < end and cam.seq < len(cam.frames):
        time.sleep(0.05)
    assert session.status()["views"] >= lensmod.MIN_VIEWS
    session.finish()
    assert session.state == "done" and got and got[0].rms_px < lensmod.MAX_RMS_PX
    assert session.status()["result"]["corrected"]


def test_session_cancel_and_too_few_views(monkeypatch):
    monkeypatch.setattr(lensmod.LensSession, "INTERVAL_S", 0.0)
    cam = SlideCamera(_pattern_pictures(3))
    session = lensmod.LensSession(cam).start()
    time.sleep(0.5)
    session.finish()
    assert session.state == "failed" and "at least" in session.message
    s2 = lensmod.LensSession(SlideCamera([])).start()
    s2.cancel()
    assert s2.state == "cancelled"


# ── Board calibration through a bent lens ────────────────────────────────────
def _raw_targets(lens):
    return dict(zip(calib.TARGETS, lens.distort(project(G, list(calib.TARGETS.values())))))


def _raw_wires(lens):
    """All 20 wire crossings on the outer double wire, as a bent lens sees them."""
    board = [(np.sin(np.radians(a)), np.cos(np.radians(a))) for a in range(9, 360, 18)]
    return [calib.ExtraPoint(img, brd, "wire") for img, brd in zip(lens.distort(project(G, board)), board)]


def test_board_calibration_corrects_the_lens():
    lens = lens_model()
    raw = _raw_targets(lens)
    wires = _raw_wires(lens)
    with_lens = calib.solve("/dev/t", raw, (640, 480), lens, wires)
    assert with_lens.error_mm == pytest.approx(0, abs=1e-3)
    without = calib.solve("/dev/t", raw, (640, 480), None, wires)
    assert without.error_mm > 0.3  # a straight-lens mapping can't fit the bent points
    # Board -> picture follows the lens: a point near the picture edge lands where the camera sees it.
    bx, by = 0.95 * np.sin(np.radians(250)), 0.95 * np.cos(np.radians(250))
    expected = lens.distort(project(G, [(bx, by)]))[0]
    assert np.allclose(with_lens.to_image(bx, by), expected, atol=0.05)
    assert np.allclose(with_lens.to_board(*expected), (bx, by), atol=1e-4)


def test_store_resolves_boards_when_the_lens_changes(tmp_path):
    lens = lens_model()
    store = calib.CalibrationStore(tmp_path / "calibration.json")
    store.put(calib.solve("/dev/t", _raw_targets(lens), (640, 480), None, _raw_wires(lens)))
    assert store.get("/dev/t").error_mm > 0.3
    assert store.put_lens("/dev/t", lens) is None
    assert store.get("/dev/t").lens is lens and store.get("/dev/t").error_mm < 1e-3
    # Survives a restart, lens included.
    again = calib.CalibrationStore(tmp_path / "calibration.json")
    assert again.lens("/dev/t") is not None and again.get("/dev/t").error_mm < 0.02  # points saved to 0.01 px
    again.put_lens("/dev/t", None)
    assert again.get("/dev/t").lens is None and again.lens("/dev/t") is None


def test_concurrent_status_reads_are_safe(monkeypatch):
    monkeypatch.setattr(lensmod.LensSession, "INTERVAL_S", 0.0)
    cam = SlideCamera(_pattern_pictures(4))
    session = lensmod.LensSession(cam).start()
    errors = []

    def poll():
        try:
            for _ in range(50):
                session.status()
                session.preview(np.zeros((480, 640, 3), np.uint8))
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    t = threading.Thread(target=poll)
    t.start()
    t.join()
    session.cancel()
    assert not errors
