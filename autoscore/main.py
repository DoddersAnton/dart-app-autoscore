"""Entry point: serves the 7" screen UI, runs the cameras and (later) the scoring pipeline."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from pydantic import BaseModel

from . import calibration as calib
from . import config
from .cameras import Camera, CameraManager

STATIC = Path(__file__).parent / "web" / "static"
settings = config.load()
cameras = CameraManager(settings.cameras)
calibrations = calib.CalibrationStore(config.CONFIG_DIR / "calibration.json")


@asynccontextmanager
async def lifespan(_: FastAPI):
    cameras.start()
    try:
        yield
    finally:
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


def _all_calibrated() -> bool:
    return bool(cameras.cameras) and all(calibrations.get(c.device) for c in cameras.cameras)


@app.get("/api/health")
def health() -> dict:
    return {
        "device": settings.device_name,
        "cameras": cameras.status(),
        "calibrated": _all_calibrated(),
        "paired": (config.CONFIG_DIR / "device-token").exists(),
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
class CalibrationIn(BaseModel):
    # target name ("D20", "D6", "D3", "D11", "BULL") -> [x, y] in image pixels
    points: dict[str, tuple[float, float]]


def _calibration_view(cam: Camera) -> dict:
    cal = calibrations.get(cam.device)
    view: dict = {"index": cam.index, "name": cam.name, "port": cam.status()["port"], "calibrated": cal is not None}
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
        cal = calib.solve(cam.device, dict(body.points), size)
    except calib.CalibrationError as e:
        raise HTTPException(422, str(e)) from None
    calibrations.put(cal)
    return _calibration_view(cam)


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


def run() -> None:
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    run()
