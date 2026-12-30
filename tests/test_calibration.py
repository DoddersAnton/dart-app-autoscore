import math

import numpy as np
import pytest

from autoscore import calibration as calib
from autoscore.board import Hit, point_for, score_point

# A simulated camera looking at the board at an angle: board quad -> image quad.
BOARD_QUAD = np.array([(-1, 1), (1, 1), (1, -1), (-1, -1)], dtype=float)
IMAGE_QUAD = np.array([(110, 60), (520, 90), (560, 430), (70, 400)], dtype=float)
G = calib._homography(BOARD_QUAD, IMAGE_QUAD)  # board -> image


def project(h, pts):
    return calib._apply(h, pts)


def marked(names=("D20", "D6", "D3", "D11", "BULL"), noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    img = project(G, [calib.TARGETS[n] for n in names])
    return {n: (x + rng.normal(0, noise), y + rng.normal(0, noise)) for n, (x, y) in zip(names, img)}


def test_recovers_the_mapping_exactly():
    cal = calib.solve("/dev/test", marked(), (640, 480))
    assert cal.error_mm == pytest.approx(0, abs=1e-6)
    # Any board point round-trips image -> board.
    for seg, mult in [(20, 3), (6, 2), (3, 1), (11, 3), (25, 2)]:
        bx, by = point_for(seg, mult)
        ix, iy = project(G, [(bx, by)])[0]
        assert score_point(*cal.to_board(ix, iy)) == Hit(seg, mult)


def test_four_points_have_no_error_estimate():
    cal = calib.solve("/dev/test", marked(("D20", "D6", "D3", "D11")), (640, 480))
    assert cal.error_mm is None
    x, y = cal.to_board(*project(G, [(0.0, 0.0)])[0])
    assert math.hypot(x, y) < 1e-6


def test_noisy_clicks_give_a_small_error():
    cal = calib.solve("/dev/test", marked(noise=1.0), (640, 480))
    assert 0 < cal.error_mm < calib.GOOD_ERROR_MM


def test_mirrored_points_are_rejected():
    pts = marked()
    pts["D6"], pts["D11"] = pts["D11"], pts["D6"]
    with pytest.raises(calib.CalibrationError, match="mirrored"):
        calib.solve("/dev/test", pts, (640, 480))


def test_too_few_unknown_or_duplicate_points():
    with pytest.raises(calib.CalibrationError, match="at least 4"):
        calib.solve("/dev/test", marked(("D20", "D6", "D3")), (640, 480))
    with pytest.raises(calib.CalibrationError, match="Unknown"):
        calib.solve("/dev/test", {**marked(), "T20": (1, 1)}, (640, 480))
    pts = marked()
    pts["D3"] = pts["D6"]
    with pytest.raises(calib.CalibrationError):
        calib.solve("/dev/test", pts, (640, 480))


def test_full_view_coverage():
    cal = calib.solve("/dev/test", marked(), (640, 480))
    cov = calib.coverage(cal)
    assert cov["areaPct"] == 100.0 and cov["doubleRingPct"] == 100.0 and cov["doubleRingMissing"] == []


def test_clipped_view_reports_missing_segments():
    # Same camera, but the picture is cropped to its left part: the right of the board is out of frame.
    cal = calib.solve("/dev/test", marked(), (640, 480))
    cal.image_size = (330, 480)
    cov = calib.coverage(cal)
    assert cov["doubleRingPct"] < 100 and 6 in cov["doubleRingMissing"] and 11 not in cov["doubleRingMissing"]
    combined = calib.combined_coverage([cal, calib.solve("/dev/b", marked(), (640, 480))])
    assert combined["seenBy1Pct"] == 100.0 and combined["seenBy2Pct"] < 100.0


def test_store_round_trip(tmp_path):
    path = tmp_path / "calibration.json"
    store = calib.CalibrationStore(path)
    cal = calib.solve("/dev/a", marked(), (640, 480))
    store.put(cal)
    again = calib.CalibrationStore(path).get("/dev/a")
    assert again is not None and np.allclose(again.homography, cal.homography, rtol=1e-3, atol=1e-5)
    assert again.points.keys() == cal.points.keys()
    store.remove("/dev/a")
    assert calib.CalibrationStore(path).get("/dev/a") is None


def test_broken_file_reads_as_uncalibrated(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text("{not json")
    assert calib.CalibrationStore(path).get("/dev/a") is None


def test_overlay_draws_on_a_copy():
    pytest.importorskip("cv2")
    cal = calib.solve("/dev/test", marked(), (640, 480))
    img = np.zeros((480, 640, 3), np.uint8)
    out = calib.draw_overlay(img, cal)
    assert out.shape == img.shape and out.any() and not img.any()
