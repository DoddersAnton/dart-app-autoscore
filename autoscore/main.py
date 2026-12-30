"""Entry point: serves the 7" screen UI, runs the cameras and the scoring loop."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import autodetect
from . import calibration as calib
from . import config
from . import drift
from . import lens as lensmod
from .board import Hit
from .cameras import Camera, CameraManager
from .recorder import Recorder
from .scorer import Scorer

STATIC = Path(__file__).parent / "web" / "static"
settings = config.load()
cameras = CameraManager(settings.cameras)
calibrations = calib.CalibrationStore(config.CONFIG_DIR / "calibration.json")
lens_sessions: dict[int, lensmod.LensSession] = {}
scorer: Scorer | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global scorer
    cameras.start()
    scorer = Scorer(
        cameras.cameras,
        calibrations,
        wire_warning_mm=settings.low_confidence_wire_mm,
        recorder=Recorder(config.ROOT / "recordings") if settings.record_darts else None,
    )
    scorer.start()
    try:
        yield
    finally:
        for s in lens_sessions.values():
            s.cancel()
        await asyncio.to_thread(scorer.stop)
        await asyncio.to_thread(cameras.stop)


app = FastAPI(title="dart-app-autoscore", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def screen() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/preview")
def preview() -> FileResponse:
    return FileResponse(STATIC / "preview.html")


@app.get("/calibrate")
def calibrate_page() -> FileResponse:
    return FileResponse(STATIC / "calibrate.html")


@app.get("/lens-pattern")
def lens_pattern_page() -> FileResponse:
    return FileResponse(STATIC / "lens-pattern.html")


@app.get("/position")
def position_page() -> FileResponse:
    return FileResponse(STATIC / "position.html")


def _all_calibrated() -> bool:
    return bool(cameras.cameras) and all(calibrations.get(c.device) for c in cameras.cameras)


@app.get("/api/health")
def health() -> dict:
    return {
        "device": settings.device_name,
        "cameras": cameras.status(),
        "calibrated": _all_calibrated(),
        "paired": (config.CONFIG_DIR / "device-token").exists(),
        "scoring": scorer.state if scorer else "starting",
    }


# ── Cameras ──────────────────────────────────────────────────────────────────
def _camera(index: int) -> Camera:
    try:
        return cameras.get(index)
    except KeyError:
        raise HTTPException(404, "No such camera") from None


@app.get("/api/cameras")
def camera_status() -> list[dict]:
    return cameras.status()


@app.get("/api/cameras/{index}/snapshot.jpg")
async def snapshot(index: int) -> Response:
    cam = _camera(index)
    jpeg = await asyncio.to_thread(cam.jpeg)
    if jpeg is None:
        raise HTTPException(503, f"{cam.name} has no picture yet ({cam.state})")
    return Response(jpeg[1], media_type="image/jpeg", headers={"Cache-Control": "no-store"})


BOUNDARY = "frame"


@app.get("/api/cameras/{index}/stream.mjpg")
async def stream(request: Request, index: int, fps: float = Query(5, ge=0.5, le=30)) -> StreamingResponse:
    """Live MJPEG preview. Capped at the camera's own rate; lower fps saves CPU on the Pi."""
    cam = _camera(index)
    interval = 1 / min(fps, cam.target_fps)

    async def frames():
        last_seq = 0
        while not await request.is_disconnected():
            jpeg = await asyncio.to_thread(cam.jpeg)
            if jpeg and jpeg[0] != last_seq:
                last_seq, data = jpeg
                yield (
                    f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(data)}\r\n\r\n".encode()
                    + data
                    + b"\r\n"
                )
            await asyncio.sleep(interval)

    return StreamingResponse(
        frames(),
        media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}",
        headers={"Cache-Control": "no-store"},
    )


# ── Calibration ──────────────────────────────────────────────────────────────
class ExtraIn(BaseModel):
    image: tuple[float, float]
    board: tuple[float, float]
    kind: str = "wire"


class CalibrationIn(BaseModel):
    # target name ("D20", "D6", "D3", "D11", "BULL") -> [x, y] in raw image pixels
    points: dict[str, tuple[float, float]]
    # extra correspondences from auto-detect (wires, ring outline)
    extra: list[ExtraIn] = []


class AutoDetectIn(BaseModel):
    # Where the user marked one double (raw pixels): D20, D6, D3 or D11.
    target: str = "D20"
    point: tuple[float, float]


def _calibration_view(cam: Camera) -> dict:
    cal = calibrations.get(cam.device)
    lens = calibrations.lens(cam.device)
    view: dict = {
        "index": cam.index,
        "name": cam.name,
        "port": cam.status()["port"],
        "calibrated": cal is not None,
        "lens": lens.summary() if lens else {"corrected": False},
    }
    if cal:
        view.update(cal.to_json())
        view["coverage"] = calib.coverage(cal)
        view["good"] = cal.error_mm is None or cal.error_mm <= calib.GOOD_ERROR_MM
    return view


@app.get("/api/calibration")
def calibration_status() -> dict:
    cals = calibrations.all_for([c.device for c in cameras.cameras])
    return {
        "targets": [{"name": n, "help": calib.TARGET_HELP[n]} for n in calib.TARGETS],
        "minPoints": calib.MIN_POINTS,
        "goodErrorMm": calib.GOOD_ERROR_MM,
        "cameras": [_calibration_view(c) for c in cameras.cameras],
        "combined": calib.combined_coverage(cals),
        "calibrated": _all_calibrated(),
    }


@app.post("/api/calibration/{index}")
def save_calibration(index: int, body: CalibrationIn) -> dict:
    cam = _camera(index)
    frame = cam.latest()
    size = (frame.image.shape[1], frame.image.shape[0]) if frame is not None else (cam.width, cam.height)
    try:
        extra = [calib.ExtraPoint.from_json(e.model_dump()) for e in body.extra]
        cal = calib.solve(cam.device, dict(body.points), size, calibrations.lens(cam.device), extra)
    except calib.CalibrationError as e:
        raise HTTPException(422, str(e)) from None
    calibrations.put(cal)
    return _calibration_view(cam)


@app.post("/api/calibration/{index}/autodetect")
async def autodetect_points(index: int, body: AutoDetectIn) -> dict:
    """Suggests all the calibration points from the board's colours (not saved)."""
    cam = _camera(index)
    frame = cam.latest()
    if frame is None:
        raise HTTPException(503, f"{cam.name} has no picture yet ({cam.state})")
    try:
        found = await asyncio.to_thread(
            autodetect.detect, frame.image, body.point, calibrations.lens(cam.device), body.target
        )
    except autodetect.AutoDetectError as e:
        raise HTTPException(422, str(e)) from None
    return found.to_json()


@app.delete("/api/calibration/{index}")
def clear_calibration(index: int) -> dict:
    cam = _camera(index)
    calibrations.remove(cam.device)
    return _calibration_view(cam)


@app.get("/api/cameras/{index}/overlay.jpg")
async def overlay(index: int) -> Response:
    """Live frame with the calibrated board drawn over it, to check the fit."""
    cam = _camera(index)
    cal = calibrations.get(cam.device)
    if cal is None:
        raise HTTPException(409, f"{cam.name} isn't calibrated yet")
    frame = cam.latest()
    if frame is None:
        raise HTTPException(503, f"{cam.name} has no picture yet ({cam.state})")

    def render() -> bytes | None:
        import cv2

        ok, buf = cv2.imencode(".jpg", calib.draw_overlay(frame.image, cal), [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes() if ok else None

    data = await asyncio.to_thread(render)
    if data is None:
        raise HTTPException(500, "Couldn't draw the overlay")
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


# ── Lens correction ──────────────────────────────────────────────────────────
def _lens_view(cam: Camera) -> dict:
    lens = calibrations.lens(cam.device)
    session = lens_sessions.get(cam.index)
    return {
        "index": cam.index,
        "name": cam.name,
        "lens": lens.summary() if lens else {"corrected": False},
        "session": session.status() if session else None,
        "pattern": {"cols": lensmod.PATTERN[0], "rows": lensmod.PATTERN[1], "squareMm": lensmod.SQUARE_MM},
    }


@app.get("/api/lens/{index}")
def lens_status(index: int) -> dict:
    return _lens_view(_camera(index))


@app.post("/api/lens/{index}/start")
def lens_start(index: int) -> dict:
    cam = _camera(index)
    old = lens_sessions.get(index)
    if old:
        old.cancel()

    def done(lens: lensmod.Lens) -> None:
        note = calibrations.put_lens(cam.device, lens)
        if note and (s := lens_sessions.get(index)):
            s.message = note

    lens_sessions[index] = lensmod.LensSession(cam, on_done=done).start()
    return _lens_view(cam)


@app.post("/api/lens/{index}/finish")
async def lens_finish(index: int) -> dict:
    cam = _camera(index)
    session = lens_sessions.get(index)
    if not session:
        raise HTTPException(409, "No lens measurement in progress")
    await asyncio.to_thread(session.finish)
    if session.state == "failed":
        raise HTTPException(422, session.message or "The lens measurement failed")
    return _lens_view(cam)


@app.post("/api/lens/{index}/cancel")
def lens_cancel(index: int) -> dict:
    cam = _camera(index)
    if s := lens_sessions.pop(index, None):
        s.cancel()
    return _lens_view(cam)


@app.delete("/api/lens/{index}")
def lens_delete(index: int) -> dict:
    cam = _camera(index)
    if s := lens_sessions.pop(index, None):
        s.cancel()
    note = calibrations.put_lens(cam.device, None)
    view = _lens_view(cam)
    view["note"] = note
    return view


@app.get("/api/lens/{index}/preview.jpg")
async def lens_preview(index: int) -> Response:
    """Live frame with the detected chessboard corners and covered areas drawn on it."""
    cam = _camera(index)
    session = lens_sessions.get(index)
    frame = cam.latest()
    if frame is None:
        raise HTTPException(503, f"{cam.name} has no picture yet ({cam.state})")

    def render() -> bytes | None:
        import cv2

        image = session.preview(frame.image) if session else frame.image
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return buf.tobytes() if ok else None

    data = await asyncio.to_thread(render)
    if data is None:
        raise HTTPException(500, "Couldn't draw the preview")
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


# ── Scoring ──────────────────────────────────────────────────────────────────
class DartIn(BaseModel):
    segment: int  # 1-20, 25 (bull area) or 0 (miss)
    multiplier: int  # 0-3


def _scorer() -> Scorer:
    if scorer is None:
        raise HTTPException(503, "The scorer is starting")
    return scorer


def _hit(body: DartIn) -> Hit:
    ok = (
        (body.segment == 0 and body.multiplier == 0)
        or (1 <= body.segment <= 20 and body.multiplier in (1, 2, 3))
        or (body.segment == 25 and body.multiplier in (1, 2))
    )
    if not ok:
        raise HTTPException(422, "Not a dart score")
    return Hit(body.segment, body.multiplier)


@app.get("/api/turn")
def turn_state() -> dict:
    """The visit in progress, the previous one, scoring state and camera alerts."""
    return _scorer().snapshot()


@app.post("/api/turn/next")
def turn_next() -> dict:
    _scorer().next_turn()
    return _scorer().snapshot()


@app.post("/api/turn/darts")
def turn_add(body: DartIn) -> dict:
    hit = _hit(body)
    if not _scorer().add_manual(hit.segment, hit.multiplier):
        raise HTTPException(409, "This visit already has three darts")
    return _scorer().snapshot()


@app.put("/api/turn/darts/{n}")
def turn_correct(n: int, body: DartIn) -> dict:
    hit = _hit(body)
    if not _scorer().correct(n, hit.segment, hit.multiplier):
        raise HTTPException(404, "No such dart in this visit")
    return _scorer().snapshot()


@app.delete("/api/turn/darts/{n}")
def turn_remove(n: int) -> dict:
    if not _scorer().remove(n):
        raise HTTPException(404, "No such dart in this visit")
    return _scorer().snapshot()


# ── Camera positions ─────────────────────────────────────────────────────────
@app.get("/api/position")
def positions() -> dict:
    snap = scorer.snapshot()["cameras"] if scorer else []
    views = []
    for cam in cameras.cameras:
        cal = calibrations.get(cam.device)
        extra = next((c for c in snap if c["index"] == cam.index), {})
        views.append({
            "index": cam.index,
            "name": cam.name,
            "calibrated": cal is not None,
            "position": drift.position(cal) if cal else None,
            "coverage": calib.coverage(cal) if cal else None,
            "alert": extra.get("alert"),
            "lastCheck": extra.get("lastCheck"),
        })
    angles = [v["position"]["angleDeg"] for v in views if v["position"]]
    return {
        "cameras": views,
        "spacingDeg": drift.spacing(angles),
        "advice": drift.advice(views),
        "combined": calib.combined_coverage(calibrations.all_for([c.device for c in cameras.cameras])),
        "movedMm": drift.MOVED_MM,
        "autoFixMaxMm": drift.AUTO_FIX_MAX_MM,
    }


@app.post("/api/position/{index}/check")
async def position_check(index: int, fix: bool = False) -> dict:
    """Has this camera moved since calibration? With fix=true, small movements are corrected."""
    cam = _camera(index)
    if calibrations.get(cam.device) is None:
        raise HTTPException(409, f"{cam.name} isn't calibrated yet")
    return await asyncio.to_thread(_scorer().check_camera, index, None, fix)


def run() -> None:
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    run()
