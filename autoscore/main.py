"""Entry point: serves the 7" screen UI, runs the cameras and (later) the scoring pipeline."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import config
from .cameras import Camera, CameraManager

STATIC = Path(__file__).parent / "web" / "static"
settings = config.load()
cameras = CameraManager(settings.cameras)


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


@app.get("/api/health")
def health() -> dict:
    return {
        "device": settings.device_name,
        "cameras": cameras.status(),
        "calibrated": (config.CONFIG_DIR / "calibration.json").exists(),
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


def run() -> None:
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    run()
