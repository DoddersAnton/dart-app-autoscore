"""Lens correction for the scoring cameras.

Wide lenses bend straight lines, most near the edges of the picture. A board
homography assumes a straight (pinhole) lens, so each camera's bend is
measured once with a printed chessboard and taken out before mapping points
to the board.

Model: OpenCV's pinhole camera with radial (k1, k2) and tangential (p1, p2)
distortion; k3 is fixed at 0, which is steadier with a handful of views.
"Undistorted" pixels use the same camera matrix as the raw picture, so they
stay in roughly the same place on screen.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np

# Inner corners of the printed pattern (columns, rows): a 10 x 7 square board.
PATTERN = (9, 6)
SQUARE_MM = 25.0
MIN_VIEWS = 10
MAX_VIEWS = 20
# Above this RMS reprojection error (pixels) the result is rejected.
MAX_RMS_PX = 1.5


class LensError(ValueError):
    pass


@dataclass
class Lens:
    matrix: np.ndarray  # 3x3 camera matrix
    dist: np.ndarray  # k1, k2, p1, p2, k3
    image_size: tuple[int, int]
    rms_px: float
    views: int
    created_at: str

    def undistort(self, pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """Raw picture pixels -> undistorted pixels."""
        if not pts:
            return []
        # Inverts distort() by fixed-point iteration (as OpenCV does), in numpy
        # so it behaves the same on every OpenCV version.
        fx, fy, cx, cy = self.matrix[0, 0], self.matrix[1, 1], self.matrix[0, 2], self.matrix[1, 2]
        k1, k2, p1, p2, k3 = (list(self.dist.ravel()) + [0.0] * 5)[:5]
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        xd, yd = (p[:, 0] - cx) / fx, (p[:, 1] - cy) / fy
        x, y = xd.copy(), yd.copy()
        for _ in range(60):
            r2 = x * x + y * y
            radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
            dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
            x, y = (xd - dx) / radial, (yd - dy) / radial
        return [(float(u), float(v)) for u, v in zip(fx * x + cx, fy * y + cy)]

    def distort(self, pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """Undistorted pixels -> raw picture pixels (the forward lens model)."""
        if not pts:
            return []
        fx, fy, cx, cy = self.matrix[0, 0], self.matrix[1, 1], self.matrix[0, 2], self.matrix[1, 2]
        k1, k2, p1, p2, k3 = (list(self.dist.ravel()) + [0.0] * 5)[:5]
        p = np.asarray(pts, dtype=np.float64)
        x, y = (p[:, 0] - cx) / fx, (p[:, 1] - cy) / fy
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        return [(float(u), float(v)) for u, v in zip(fx * xd + cx, fy * yd + cy)]

    def undistort_image(self, image: Any) -> Any:
        import cv2

        return cv2.undistort(image, self.matrix, self.dist, None, self.matrix)

    def to_json(self) -> dict:
        return {
            "matrix": self.matrix.tolist(),
            "dist": self.dist.ravel().tolist(),
            "imageSize": list(self.image_size),
            "rmsPx": round(self.rms_px, 3),
            "views": self.views,
            "createdAt": self.created_at,
        }

    @classmethod
    def from_json(cls, d: dict) -> "Lens":
        return cls(
            matrix=np.array(d["matrix"], dtype=float),
            dist=np.array(d["dist"], dtype=float),
            image_size=(int(d["imageSize"][0]), int(d["imageSize"][1])),
            rms_px=float(d["rmsPx"]),
            views=int(d["views"]),
            created_at=d.get("createdAt", ""),
        )

    def summary(self) -> dict:
        k1, k2, p1, p2 = (list(self.dist.ravel()) + [0.0] * 4)[:4]
        return {
            "corrected": True,
            "rmsPx": round(self.rms_px, 2),
            "views": self.views,
            "createdAt": self.created_at,
            "k1": round(float(k1), 4),
            "k2": round(float(k2), 4),
        }


def pattern_points(pattern: tuple[int, int] = PATTERN, square: float = SQUARE_MM) -> np.ndarray:
    cols, rows = pattern
    grid = np.zeros((rows * cols, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    return grid


def calibrate(views: list[np.ndarray], image_size: tuple[int, int], pattern: tuple[int, int] = PATTERN) -> Lens:
    """Solves the lens from chessboard corner sets (each N x 2 pixels)."""
    import cv2

    if len(views) < MIN_VIEWS:
        raise LensError(f"Need at least {MIN_VIEWS} views of the pattern ({len(views)} so far)")
    obj = [pattern_points(pattern)] * len(views)
    img = [v.reshape(-1, 1, 2).astype(np.float32) for v in views]
    rms, k, dist, _, _ = cv2.calibrateCamera(obj, img, image_size, None, None, flags=cv2.CALIB_FIX_K3)
    if not np.isfinite(rms) or rms > MAX_RMS_PX:
        raise LensError(
            f"The lens measurement didn't settle (error {rms:.2f} px). Try again with the pattern flat, still and well lit"
        )
    return Lens(
        matrix=k,
        dist=dist.ravel(),
        image_size=image_size,
        rms_px=float(rms),
        views=len(views),
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def find_pattern(gray: Any, pattern: tuple[int, int] = PATTERN) -> np.ndarray | None:
    """Chessboard corners (N x 2, sub-pixel) or None."""
    import cv2

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(gray, pattern, flags=flags)
    if not found:
        return None
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), crit)
    return corners.reshape(-1, 2)


class LensSession:
    """Collects chessboard views from a live camera in the background.

    A view is kept when the pattern is held still (two frames in a row agree)
    and it isn't a near-copy of a view already kept. At MAX_VIEWS the lens is
    solved automatically; finish() solves early (needs MIN_VIEWS).
    """

    STILL_PX = 1.5  # mean corner movement between frames to count as still
    NEW_PX = 25.0  # mean corner distance from every kept view to count as new
    INTERVAL_S = 0.25  # detection rate (~4 fps keeps the Pi responsive)

    def __init__(self, camera: Any, on_done: Any = None, pattern: tuple[int, int] = PATTERN) -> None:
        self.camera = camera
        self.pattern = pattern
        self.on_done = on_done  # called with the Lens when solved
        self.state = "collecting"  # collecting | solving | done | failed | cancelled
        self.message: str | None = None
        self.views: list[np.ndarray] = []
        self.last_corners: np.ndarray | None = None
        self.image_size: tuple[int, int] | None = None
        self.cells: set[int] = set()  # 3x3 grid cells the kept views have covered
        self.result: Lens | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"lens-{camera.index}", daemon=True)

    def start(self) -> "LensSession":
        self._thread.start()
        return self

    def cancel(self) -> None:
        with self._lock:
            if self.state == "collecting":
                self.state = "cancelled"
        self._stop.set()

    def finish(self) -> None:
        with self._lock:
            if self.state != "collecting":
                return
            self.state = "solving"
        self._stop.set()
        try:
            lens = calibrate(list(self.views), self.image_size or (self.camera.width, self.camera.height), self.pattern)
        except Exception as e:  # noqa: BLE001
            with self._lock:
                self.state, self.message = "failed", str(e)
            return
        if self.on_done:
            self.on_done(lens)
        with self._lock:
            self.result, self.state = lens, "done"
            self.message = f"Lens measured from {lens.views} views (error {lens.rms_px:.2f} px)"

    def _run(self) -> None:
        import cv2

        last_seq, prev = 0, None
        while not self._stop.is_set():
            started = time.monotonic()
            frame = self.camera.wait_for_frame(last_seq, timeout=1.0)
            if frame is None:
                continue
            last_seq = frame.seq
            gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
            self.image_size = (gray.shape[1], gray.shape[0])
            corners = find_pattern(gray, self.pattern)
            self.last_corners = corners
            if corners is None:
                prev = None
            else:
                still = prev is not None and float(np.mean(np.linalg.norm(corners - prev, axis=1))) < self.STILL_PX
                prev = corners
                if still and self._is_new(corners):
                    self._keep(corners)
                    prev = None  # need a fresh still pair for the next view
                    if len(self.views) >= MAX_VIEWS:
                        threading.Thread(target=self.finish, daemon=True).start()
                        return
            self._stop.wait(max(0.0, self.INTERVAL_S - (time.monotonic() - started)))

    def _is_new(self, corners: np.ndarray) -> bool:
        return all(float(np.mean(np.linalg.norm(corners - v, axis=1))) > self.NEW_PX for v in self.views)

    def _keep(self, corners: np.ndarray) -> None:
        w, h = self.image_size or (640, 480)
        for x, y in corners:
            self.cells.add(min(2, int(3 * y / h)) * 3 + min(2, int(3 * x / w)))
        self.views.append(corners)

    def status(self) -> dict:
        return {
            "state": self.state,
            "views": len(self.views),
            "minViews": MIN_VIEWS,
            "maxViews": MAX_VIEWS,
            "cells": sorted(self.cells),
            "seeing": self.last_corners is not None,
            "message": self.message,
            "result": self.result.summary() if self.result else None,
        }

    def preview(self, image: Any) -> Any:
        """Frame with the currently detected corners drawn on it."""
        import cv2

        out = image.copy()
        h, w = out.shape[:2]
        for c in range(9):  # shade the parts of the picture already covered
            if c in self.cells:
                x0, y0 = (c % 3) * w // 3, (c // 3) * h // 3
                overlay = out.copy()
                cv2.rectangle(overlay, (x0, y0), (x0 + w // 3, y0 + h // 3), (94, 197, 34), -1)
                out = cv2.addWeighted(overlay, 0.12, out, 0.88, 0)
        corners = self.last_corners
        if corners is not None:
            cv2.drawChessboardCorners(out, self.pattern, corners.reshape(-1, 1, 2).astype(np.float32), True)
        return out
