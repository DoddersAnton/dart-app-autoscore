"""Synthetic pictures with known answers, for testing calibration without a camera."""

import math

import numpy as np

from autoscore import calibration as calib
from autoscore.board import BOARD_RADIUS_MM, RING_RADII_MM, SEGMENTS
from autoscore.lens import PATTERN, Lens

W, H = 640, 480

# A camera looking at the board at an angle: board quad -> undistorted image quad.
BOARD_QUAD = np.array([(-1, 1), (1, 1), (1, -1), (-1, -1)], dtype=float)
IMAGE_QUAD = np.array([(150, 70), (500, 95), (540, 410), (110, 390)], dtype=float)
G = calib._homography(BOARD_QUAD, IMAGE_QUAD)  # board -> undistorted image

BGR = {
    "red": (40, 40, 200),
    "green": (60, 160, 40),
    "black": (25, 25, 25),
    "cream": (200, 225, 235),
    "surround": (18, 18, 18),
    "wall": (170, 175, 180),
    "wire": (190, 190, 190),
}


def lens_model() -> Lens:
    k = np.array([[520.0, 0, 322.0], [0, 520.0, 238.0], [0, 0, 1]])
    return Lens(k, np.array([-0.28, 0.09, 0.0008, -0.0006, 0.0]), (W, H), 0.2, 15, "test")


def project(h, pts):
    return calib._apply(h, pts)


def render_board(g: np.ndarray = G, wires: bool = True) -> np.ndarray:
    """Board as seen through homography g (board -> image), as a BGR image."""
    inv = np.linalg.inv(g)
    ys, xs = np.mgrid[0:H, 0:W].astype(float)
    p = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
    b = inv @ p
    bx, by = b[0] / b[2], b[1] / b[2]
    r_mm = np.hypot(bx, by) * BOARD_RADIUS_MM
    theta = (90.0 - np.degrees(np.arctan2(by, bx))) % 360.0
    idx = (((theta + 9) % 360) // 18).astype(int)
    even = idx % 2 == 0  # 20 is index 0: red double/treble, black single

    out = np.empty((xs.size, 3), np.uint8)
    out[:] = BGR["wall"]
    out[r_mm <= 225] = BGR["surround"]
    single = r_mm <= 170
    out[single & even] = BGR["black"]
    out[single & ~even] = BGR["cream"]
    rings = ((r_mm > 99) & (r_mm <= 107)) | ((r_mm > 162) & (r_mm <= 170))
    out[rings & even] = BGR["red"]
    out[rings & ~even] = BGR["green"]
    out[r_mm <= 15.9] = BGR["green"]
    out[r_mm <= 6.35] = BGR["red"]
    if wires:
        near_ring = np.min([np.abs(r_mm - r) for r in RING_RADII_MM], axis=0) < 0.5
        off = (theta + 9) % 18
        to_divider = r_mm * np.sin(np.radians(np.minimum(off, 18 - off)))
        near_div = (to_divider < 0.5) & (r_mm > 15.9) & (r_mm <= 170)
        out[(near_ring | near_div) & (r_mm <= 171)] = BGR["wire"]
    return out.reshape(H, W, 3)


def distort_image(undistorted: np.ndarray, lens: Lens) -> np.ndarray:
    """What a camera with this lens would see, given the ideal (undistorted) picture."""
    import cv2

    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    raw = np.stack([xs.ravel(), ys.ravel()], axis=1)
    und = np.array(lens.undistort([tuple(p) for p in raw]), dtype=np.float32)
    mx, my = und[:, 0].reshape(H, W), und[:, 1].reshape(H, W)
    return cv2.remap(undistorted, mx, my, cv2.INTER_LINEAR, borderValue=BGR["wall"])


def true_targets(g: np.ndarray = G, lens: Lens | None = None) -> dict:
    pts = project(g, list(calib.TARGETS.values()))
    if lens:
        pts = lens.distort(pts)
    return dict(zip(calib.TARGETS, pts))


def chessboard_views(lens: Lens | None = None, n: int = 16, seed: int = 3):
    """Corner sets of the pattern seen from n poses (cv2.projectPoints)."""
    import cv2

    from autoscore.lens import pattern_points

    rng = np.random.default_rng(seed)
    k = lens.matrix if lens else np.array([[520.0, 0, 320], [0, 520.0, 240], [0, 0, 1]])
    dist = lens.dist if lens else np.zeros(5)
    obj = pattern_points()
    centre = obj.mean(axis=0)
    views = []
    while len(views) < n:
        rvec = rng.uniform(-0.5, 0.5, 3) * np.array([1, 1, 0.6])
        t = np.array([rng.uniform(-140, 140), rng.uniform(-100, 100), rng.uniform(420, 700)])
        tvec = t - cv2.Rodrigues(rvec)[0] @ centre
        img, _ = cv2.projectPoints(obj, rvec, tvec, k, dist)
        img = img.reshape(-1, 2)
        if (img[:, 0] > 5).all() and (img[:, 0] < W - 5).all() and (img[:, 1] > 5).all() and (img[:, 1] < H - 5).all():
            views.append(img + rng.normal(0, 0.1, img.shape))
    return views


def chessboard_image(corners_quad: np.ndarray) -> np.ndarray:
    """A picture of the printed pattern (with white border) warped to a quad."""
    import cv2

    cols, rows = PATTERN[0] + 1, PATTERN[1] + 1
    sq, border = 40, 30
    pw, ph = cols * sq + 2 * border, rows * sq + 2 * border
    flat = np.full((ph, pw), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                flat[border + r * sq: border + (r + 1) * sq, border + c * sq: border + (c + 1) * sq] = 0
    src = np.float32([(0, 0), (pw, 0), (pw, ph), (0, ph)])
    m = cv2.getPerspectiveTransform(src, np.float32(corners_quad))
    out = cv2.warpPerspective(flat, m, (W, H), borderValue=120)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def chessboard_image_from_corners(corners: np.ndarray) -> np.ndarray:
    """A picture of the printed pattern whose inner corners land on `corners` (no lens bend)."""
    import cv2

    cols, rows = PATTERN[0] + 1, PATTERN[1] + 1
    sq, border = 40, 30
    pw, ph = cols * sq + 2 * border, rows * sq + 2 * border
    flat = np.full((ph, pw), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                flat[border + r * sq: border + (r + 1) * sq, border + c * sq: border + (c + 1) * sq] = 0
    flat_corners = np.float32([(border + (i + 1) * sq, border + (j + 1) * sq) for j in range(PATTERN[1]) for i in range(PATTERN[0])])
    m, _ = cv2.findHomography(flat_corners, np.float32(corners))
    out = cv2.warpPerspective(flat, m, (W, H), borderValue=120)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
