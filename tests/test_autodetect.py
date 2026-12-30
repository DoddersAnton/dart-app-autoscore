import math

import numpy as np
import pytest

pytest.importorskip("cv2")

from autoscore import autodetect, calibration as calib  # noqa: E402
from tests.synthetic import G, distort_image, lens_model, render_board, true_targets  # noqa: E402


def _close(found: dict, truth: dict, tol: float) -> None:
    for name, (x, y) in truth.items():
        fx, fy = found[name]
        assert math.hypot(fx - x, fy - y) < tol, f"{name}: found {fx:.1f},{fy:.1f} expected {x:.1f},{y:.1f}"


def test_finds_the_points_on_a_board():
    img = render_board()
    truth = true_targets()
    d = autodetect.detect(img, truth["D20"])
    assert d.wires >= 15 and d.fit_error_mm < 1.0
    _close(d.points, truth, 2.0)
    # Saving with the extra points gives an honest, small error.
    cal = calib.solve("/dev/t", d.points, (640, 480), None, d.extra)
    assert cal.error_mm < 1.0


def test_a_rough_d20_click_is_enough():
    truth = true_targets()
    x, y = truth["D20"]
    d = autodetect.detect(render_board(), (x + 6, y + 4))
    _close(d.points, truth, 2.0)


def test_green_segment_is_rejected():
    img = render_board()
    # Middle of the 1 (green), on the double ring.
    a = math.radians(18)
    p = calib._apply(G, [(0.97 * math.sin(a), 0.97 * math.cos(a))])[0]
    with pytest.raises(autodetect.AutoDetectError, match="green"):
        autodetect.detect(img, p)


def test_no_board_in_view():
    with pytest.raises(autodetect.AutoDetectError):
        autodetect.detect(np.full((480, 640, 3), 128, np.uint8), (300, 100))


def test_through_a_bent_lens():
    lens = lens_model()
    raw = distort_image(render_board(), lens)
    truth = true_targets(lens=lens)
    d = autodetect.detect(raw, truth["D20"], lens)
    _close(d.points, truth, 2.5)
    cal = calib.solve("/dev/t", d.points, (640, 480), lens, d.extra)
    assert cal.error_mm < 1.5
    # Without the lens, the same picture fits noticeably worse.
    d_bent = autodetect.detect(raw, truth["D20"])
    assert d_bent.fit_error_mm > d.fit_error_mm


def test_can_start_from_another_double():
    truth = true_targets()
    for target in ("D3", "D6", "D11"):
        d = autodetect.detect(render_board(), truth[target], target=target)
        _close(d.points, truth, 2.0)


def test_wrong_colour_for_the_chosen_double():
    truth = true_targets()
    with pytest.raises(autodetect.AutoDetectError, match="6's double is green"):
        autodetect.detect(render_board(), truth["D20"], target="D6")
