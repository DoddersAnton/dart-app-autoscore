"""Entry point: serves the 7" screen UI and (from milestone 1) runs the scoring pipeline."""

from __future__ import annotations

from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import config

STATIC = Path(__file__).parent / "web" / "static"
settings = config.load()
app = FastAPI(title="dart-app-autoscore")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def screen() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health() -> dict:
    # Filled in as cameras/pipeline/pairing land.
    return {
        "device": settings.device_name,
        "cameras": {dev: "not started" for dev in settings.cameras.devices},
        "calibrated": (config.CONFIG_DIR / "calibration.json").exists(),
        "paired": (config.CONFIG_DIR / "device-token").exists(),
    }


def run() -> None:
    uvicorn.run(app, host="127.0.0.1", port=settings.port, log_level="info")


if __name__ == "__main__":
    run()
