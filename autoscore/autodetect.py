"""Auto-detect calibration points from the board's colours.

Given one camera picture and where the user marked one double (D20, D6, D3
or D11; usually the D20), this:

1. finds the double ring (the largest red/green area) and fits an ellipse to
   its outer edge, dropping outliers such as nearby red logos;
2. finds the bull (the red spot nearest the ring's centre);
3. walks round the ring on rays from the bull, reading red/green, to find
   every segment and the wires between them;
4. labels segments from the user's mark (its colour must match: the 20 and
   3 are red, the 6 and 11 green), going both ways only through clean
   red/green wire crossings;
5. fits a homography to the wires + bull, refined so the whole ring outline
   maps onto the board's outer circle, dropping wires that don't agree.

Rays from the bull are exact: a radial wire is a straight line through the
board's centre, and straight lines stay straight in an undistorted picture.
So when the lens has been measured, detection runs on the undistorted picture
and the results are converted back to raw pixels.

It returns suggested points for the calibration page; nothing is saved until
the user presses Save.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .board import BOARD_RADIUS_MM, SEGMENTS
from .calibration import TARGETS, ExtraPoint, _apply, _homography
from .lens import Lens

STEPS = 1440  # samples round the ring (0.25 degrees)
MIN_WIRES = 5
MAX_WIRE_ERROR_MM = 2.5
RIM_POINTS = 36


class AutoDetectError(ValueError):
    pass


@dataclass
class Detection:
    points: dict[str, tuple[float, float]]  # suggested targets, raw pixels
    extra: list[ExtraPoint]
    wires: int
    segments_labelled: int
    fit_error_mm: float  # mean over wires + bull
    rim_error_mm: float  # mean radial error of the ring outline

    def to_json(self) -> dict:
        return {
            "points": {k: [round(v[0], 1), round(v[1], 1)] for k, v in self.points.items()},
            "extra": [e.to_json() for e in self.extra],
            "wires": self.wires,
            "segmentsLabelled": self.segments_labelled,
            "fitErrorMm": round(self.fit_error_mm, 2),
            "rimErrorMm": round(self.rim_error_mm, 2),
        }


def _colour_masks(image: Any) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    red = ((h < 10) | (h > 165)) & (s > 90) & (v > 60)
    green = (h > 40) & (h < 95) & (s > 70) & (v > 40)
    return red, green


def _ellipse_residual(e: Any, pts: np.ndarray) -> np.ndarray:
    (cx, cy), (a, b), ang = e
    t = np.radians(ang)
    px, py = pts[:, 0] - cx, pts[:, 1] - cy
    u = px * np.cos(t) + py * np.sin(t)
    w = -px * np.sin(t) + py * np.cos(t)
    return np.abs(np.sqrt((u / (a / 2)) ** 2 + (w / (b / 2)) ** 2) - 1) * (a + b) / 4


def _fit_ring(red: np.ndarray, green: np.ndarray) -> tuple[Any, np.ndarray, Any]:
    import cv2

    H, W = red.shape
    both = cv2.morphologyEx(((red | green) * 255).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(both)
    if n < 2:
        raise AutoDetectError("Couldn't find the red and green rings. Is the board well lit and in view?")
    ring_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ring = (labels == ring_label).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(ring, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outer = max(cnts, key=cv2.contourArea)[:, 0, :]
    edge = outer[(outer[:, 0] > 2) & (outer[:, 0] < W - 3) & (outer[:, 1] > 2) & (outer[:, 1] < H - 3)]
    if len(edge) < 50:
        raise AutoDetectError("Couldn't find the outer edge of the double ring")
    pts = edge.astype(np.float32)
    ell = cv2.fitEllipse(pts)
    for tol in (8, 5, 3, 2):
        keep = pts[_ellipse_residual(ell, pts) < tol]
        if len(keep) > 50:
            pts = keep
            ell = cv2.fitEllipse(pts)
    return ell, labels, (stats, ring_label)


def _find_bull(red: np.ndarray, labels: np.ndarray, comp: Any, ell: Any, green: np.ndarray | None = None) -> tuple[float, float]:
    """The red bull: solid red, inside the green outer bull.

    Perspective shifts the ellipse's centre away from the bull, so at steep
    angles the treble ring (whose centre is a hole) or bits of it (red and
    green side by side) can be nearer that centre than the bull is.
    """
    stats, ring_label = comp
    (ecx, ecy), (ea, eb), _ = ell
    best = None
    for i in range(1, len(stats)):
        if i == ring_label or not 10 < stats[i][4] < 4000:
            continue
        here = labels == i
        ys, xs = np.nonzero(here & red)
        if len(xs) < 8:
            continue
        rx, ry = float(xs.mean()), float(ys.mean())
        d = math.hypot(rx - ecx, ry - ecy)
        if d >= max(ea, eb) / 3:
            continue
        # The treble ring can be this small too, but its centre is a hole.
        cy, cx = round(ry), round(rx)
        if not red[max(cy - 1, 0): cy + 2, max(cx - 1, 0): cx + 2].any():
            continue
        concentric = False
        if green is not None:
            gy, gx = np.nonzero(here & green)
            if len(gx) >= 8:
                size = max(stats[i][2], stats[i][3])
                concentric = math.hypot(gx.mean() - rx, gy.mean() - ry) <= max(2.0, 0.15 * size)
        key = (not concentric, d)
        if best is None or key < best[0]:
            best = (key, rx, ry)
    if best is None:
        raise AutoDetectError("Couldn't find the bull")
    return best[1], best[2]


class _Ring:
    """The fitted outer ellipse, seen from the bull."""

    def __init__(self, ell: Any, bull: tuple[float, float]) -> None:
        (self.cx, self.cy), (a, b), ang = ell
        self.a, self.b, self.t = a / 2, b / 2, math.radians(ang)
        self.bx, self.by = bull

    def hit(self, phi: float) -> tuple[float, float, float]:
        """Where the ray from the bull at image angle phi meets the ellipse (x, y, distance)."""
        ct, st = math.cos(self.t), math.sin(self.t)
        ox, oy = self.bx - self.cx, self.by - self.cy
        ox, oy = ox * ct + oy * st, -ox * st + oy * ct
        dx, dy = math.cos(phi), math.sin(phi)
        ux, uy = dx * ct + dy * st, -dx * st + dy * ct
        A = (ux / self.a) ** 2 + (uy / self.b) ** 2
        B = 2 * (ox * ux / self.a**2 + oy * uy / self.b**2)
        C = (ox / self.a) ** 2 + (oy / self.b) ** 2 - 1
        k = (-B + math.sqrt(max(B * B - 4 * A * C, 0.0))) / (2 * A)
        return self.bx + k * dx, self.by + k * dy, k

    def outline(self, step_deg: int = 2) -> list[tuple[float, float]]:
        pts = []
        for i in range(0, 360, step_deg):
            u = math.radians(i)
            pts.append((
                self.cx + self.a * math.cos(u) * math.cos(self.t) - self.b * math.sin(u) * math.sin(self.t),
                self.cy + self.a * math.cos(u) * math.sin(self.t) + self.b * math.sin(u) * math.cos(self.t),
            ))
        return pts


def _segments(ring: _Ring, red: np.ndarray, green: np.ndarray) -> list[tuple[str, int, int]]:
    """Coloured runs round the ring: (colour, first step, last step), clockwise from +x."""
    H, W = red.shape
    samples: list[str | None] = []
    for i in range(STEPS):
        phi = 2 * math.pi * i / STEPS
        x, y, k = ring.hit(phi)
        nr = ng = inside = 0
        for inset in (1.5, 2.5, 3.5, 4.5, 6.0):
            if inset > 0.05 * k:
                break
            ix, iy = int(round(x - inset * math.cos(phi))), int(round(y - inset * math.sin(phi)))
            if 0 <= ix < W and 0 <= iy < H:
                inside += 1
                nr += int(red[iy, ix])
                ng += int(green[iy, ix])
        samples.append(None if inside == 0 else "r" if nr >= 2 and nr > ng else "g" if ng >= 2 and ng > nr else ".")

    runs, cur, start = [], samples[0], 0
    for i, c in enumerate(samples[1:] + ["#"], start=1):
        if c != cur:
            runs.append((cur, start, i - 1))
            cur, start = c, i
    segs = [r for r in runs if r[0] in ("r", "g") and r[2] - r[1] >= STEPS // 288]  # >= 1.25 degrees
    if len(segs) > 1 and segs[0][1] == 0 and segs[-1][2] == STEPS - 1 and segs[0][0] == segs[-1][0]:
        c, s0, _ = segs.pop()
        segs[0] = (c, s0 - STEPS, segs[0][2])
    return sorted(segs, key=lambda r: r[1])


ANCHORS = {"D20": 20, "D6": 6, "D3": 3, "D11": 11}


def detect(image: Any, mark: tuple[float, float], lens: Lens | None = None, target: str = "D20") -> Detection:
    """Suggests calibration points for one camera picture (raw pixels in and out).

    mark: where the user placed `target` (one of ANCHORS), in raw pixels.
    """
    if target not in ANCHORS:
        raise AutoDetectError(f"Auto-detect starts from D20, D6, D3 or D11, not {target}")
    anchor_segment = ANCHORS[target]
    work = lens.undistort_image(image) if lens else image
    click = lens.undistort([mark])[0] if lens else mark
    red, green = _colour_masks(work)

    ell, labels, comp = _fit_ring(red, green)
    bull = _find_bull(red, labels, comp, ell, green)
    ring = _Ring(ell, bull)
    segs = _segments(ring, red, green)
    n = len(segs)
    if n < MIN_WIRES + 1:
        raise AutoDetectError(f"Only found {n} segments on the double ring. Is the whole ring in view and well lit?")

    def wire_gap(j0: int, j1: int) -> int:
        return (segs[j1 % n][1] - segs[j0 % n][2]) % STEPS

    def clean(j0: int, j1: int) -> bool:
        return segs[j0 % n][0] != segs[j1 % n][0] and wire_gap(j0, j1) <= STEPS // 120  # <= 3 degrees

    # Anchor: the run containing the direction of the user's mark.
    phi_click = math.atan2(click[1] - bull[1], click[0] - bull[0]) % (2 * math.pi)
    step = phi_click / (2 * math.pi) * STEPS

    def angular_distance(run: tuple[str, int, int]) -> float:
        lo, hi = run[1], run[2]
        candidates = (step, step - STEPS, step + STEPS)
        if any(lo <= c <= hi for c in candidates):
            return 0.0
        return min(min(abs(c - lo), abs(c - hi)) for c in candidates)

    anchor = min(range(n), key=lambda j: angular_distance(segs[j]))
    expected = "r" if SEGMENTS.index(anchor_segment) % 2 == 0 else "g"
    colour = {"r": "red", "g": "green"}
    if angular_distance(segs[anchor]) > STEPS / 120:
        raise AutoDetectError(
            f"Couldn't read the double ring where you marked {target}; it may be too thin from this camera's angle. "
            "Try marking another double (D20, D6, D3 or D11) where the ring is clearly visible"
        )
    if segs[anchor][0] != expected:
        raise AutoDetectError(
            f"The {target} mark is on a {colour[segs[anchor][0]]} segment, but the {anchor_segment}'s double is "
            f"{colour[expected]}. Check you've marked the {anchor_segment}"
        )

    label = {anchor: anchor_segment}
    for direction in (1, -1):
        j, idx = anchor, SEGMENTS.index(anchor_segment)
        for _ in range(n - 1):
            a, b = (j, j + 1) if direction == 1 else (j - 1, j)
            if not clean(a, b) or ((j + direction) % n) in label:
                break
            j += direction
            idx += direction
            label[j % n] = SEGMENTS[idx % 20]

    # Wires: between consecutive labelled segments. Board angle of the wire on
    # the counter-clockwise side of segment s: index(s) * 18 - 9 degrees.
    src, dst = [bull], [(0.0, 0.0)]
    for j in label:
        k = (j + 1) % n
        if k not in label or not clean(j, k) or SEGMENTS[(SEGMENTS.index(label[j]) + 1) % 20] != label[k]:
            continue
        e0, s1 = segs[j][2], segs[k][1]
        if s1 < e0:
            s1 += STEPS
        phi = 2 * math.pi * ((e0 + s1) / 2) / STEPS
        x, y, _ = ring.hit(phi)
        deg = math.radians(SEGMENTS.index(label[k]) * 18 - 9)
        src.append((x, y))
        dst.append((math.sin(deg), math.cos(deg)))
    if len(src) - 1 < MIN_WIRES:
        raise AutoDetectError(f"Only {len(src) - 1} wires could be identified from {target}; need {MIN_WIRES}")

    H_img, W_img = red.shape
    outline = [p for p in ring.outline() if 0 <= p[0] < W_img and 0 <= p[1] < H_img]

    def refine(src, dst):
        h = _homography(np.array(src), np.array(dst))
        for _ in range(15):
            snapped = [(x / math.hypot(x, y), y / math.hypot(x, y)) for x, y in _apply(h, outline)]
            w = [6.0] * len(src) + [1.0] * len(outline)
            h = _homography(np.array(src + outline), np.array(dst + snapped), np.array(w))
        return h

    h = refine(src, dst)
    for _ in range(6):  # drop wires that disagree (never the bull)
        errs = [math.dist(m, d) * BOARD_RADIUS_MM for m, d in zip(_apply(h, src), dst)]
        worst = max(range(1, len(src)), key=lambda i: errs[i])
        if errs[worst] <= MAX_WIRE_ERROR_MM or len(src) - 1 <= MIN_WIRES:
            break
        del src[worst], dst[worst]
        h = refine(src, dst)

    errs = [math.dist(m, d) * BOARD_RADIUS_MM for m, d in zip(_apply(h, src), dst)]
    rim_err = float(np.mean([abs(math.hypot(x, y) - 1) for x, y in _apply(h, outline)])) * BOARD_RADIUS_MM

    inv = np.linalg.inv(h)

    def to_raw(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return lens.distort(pts) if lens else pts

    targets_und = []
    for tx, ty in TARGETS.values():
        p = inv @ np.array([tx, ty, 1.0])
        targets_und.append((float(p[0] / p[2]), float(p[1] / p[2])))
    points = dict(zip(TARGETS, to_raw(targets_und)))
    points["BULL"] = to_raw([bull])[0]

    extra = [ExtraPoint(img, brd, "wire") for img, brd in zip(to_raw(src[1:]), dst[1:])]
    step_rim = max(1, len(outline) // RIM_POINTS)
    rim_und = outline[::step_rim]
    rim_board = [(x / math.hypot(x, y), y / math.hypot(x, y)) for x, y in _apply(h, rim_und)]
    extra += [ExtraPoint(img, brd, "rim") for img, brd in zip(to_raw(rim_und), rim_board)]

    return Detection(
        points=points,
        extra=extra,
        wires=len(src) - 1,
        segments_labelled=len(label),
        fit_error_mm=float(np.mean(errs)),
        rim_error_mm=rim_err,
    )
