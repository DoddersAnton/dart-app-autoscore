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


# ── 3D rig: cameras round the board and darts at known spots ────────────────
# World coordinates in mm: board face is z = 0, +x towards the 6, +y towards
# the 20, +z out of the board towards the thrower.

class RigCamera:
    """A pinhole camera looking at the board centre from (azimuth, elevation)."""

    def __init__(self, clock_deg: float, elevation_deg: float, distance_mm: float = 430.0, f: float = 520.0,
                 aim: tuple[float, float] = (0.0, 0.0)):
        az, el = math.radians(clock_deg), math.radians(elevation_deg)
        self.centre = np.array([distance_mm * math.cos(el) * math.sin(az),
                                distance_mm * math.cos(el) * math.cos(az),
                                distance_mm * math.sin(el)])
        fwd = np.array([aim[0], aim[1], 0.0]) - self.centre
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        self.R = np.stack([right, down, fwd])
        self.K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
        self.t = -self.R @ self.centre

    def project(self, pts_mm: np.ndarray) -> np.ndarray:
        cam = (self.R @ np.asarray(pts_mm, float).T).T + self.t
        img = (self.K @ cam.T).T
        return img[:, :2] / img[:, 2:3]

    def depth(self, pt_mm) -> float:
        return float((self.R @ np.asarray(pt_mm, float) + self.t)[2])

    @property
    def G(self) -> np.ndarray:
        """Board (normalised) -> image homography."""
        m = self.K @ np.column_stack([self.R[:, 0] * BOARD_RADIUS_MM, self.R[:, 1] * BOARD_RADIUS_MM, self.t])
        return m / m[2, 2]

    def calibration(self, device: str = "cam"):
        """The calibration a perfect calibration pass would give."""
        pts = true_targets(self.G)
        return calib.solve(device, pts, (W, H))

    def board_image(self) -> np.ndarray:
        return render_board(self.G)


DART_PARTS = (  # (from mm, to mm along the dart, radius mm, BGR)
    (0, 28, 1.0, (205, 205, 205)),  # point
    (28, 72, 3.4, (120, 115, 110)),  # barrel
    (72, 108, 2.2, (190, 90, 30)),  # shaft
)
FLIGHT = (100, 140, 16.0, (40, 200, 230))


def dart_axis(tilt_deg: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    tx, ty = (math.radians(a) for a in tilt_deg)
    a = np.array([math.sin(tx), math.sin(ty), 1.0])
    return a / np.linalg.norm(a)


def draw_dart(image: np.ndarray, cam: RigCamera, tip_board: tuple[float, float],
              tilt_deg: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Draws a dart stuck in the board at tip_board (normalised) into image."""
    import cv2

    tip = np.array([tip_board[0] * BOARD_RADIUS_MM, tip_board[1] * BOARD_RADIUS_MM, 0.0])
    axis = dart_axis(tilt_deg)
    out = image.copy()
    # Flight: two crossed fins, drawn as filled quads.
    side = np.cross(axis, [1.0, 0.0, 0.0])
    side /= np.linalg.norm(side)
    other = np.cross(axis, side)
    a0, a1, half, colour = FLIGHT
    for d in (side, other):
        quad = np.array([tip + axis * a0 + d * half * 0.3, tip + axis * a1 + d * half,
                         tip + axis * a1 - d * half, tip + axis * a0 - d * half * 0.3])
        cv2.fillConvexPoly(out, np.round(cam.project(quad) * 16).astype(np.int32), colour, cv2.LINE_AA, 4)
    for a0, a1, radius, colour in reversed(DART_PARTS):
        p = cam.project(np.array([tip + axis * a0, tip + axis * a1]))
        mid = tip + axis * (a0 + a1) / 2
        thick = max(1, round(2 * radius * cam.K[0, 0] / cam.depth(mid)))
        cv2.line(out, tuple(np.round(p[0]).astype(int)), tuple(np.round(p[1]).astype(int)), colour, thick, cv2.LINE_AA)
    return out


def draw_hand(image: np.ndarray, seed: int = 0) -> np.ndarray:
    """A big skin-coloured blob, as when a hand or arm passes in front of a camera."""
    import cv2

    rng = np.random.default_rng(seed)
    out = image.copy()
    c = (int(rng.integers(150, 490)), int(rng.integers(120, 360)))
    cv2.ellipse(out, c, (int(rng.integers(60, 120)), int(rng.integers(40, 90))), float(rng.uniform(0, 180)), 0, 360,
                (120, 150, 205), -1)
    return out


def rig(n: int = 3) -> list[RigCamera]:
    """Cameras spread round the board like a real setup (6, 2 and 10 o'clock)."""
    return [RigCamera(180, 32), RigCamera(60, 22), RigCamera(300, 24)][:n]
