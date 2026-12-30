"""Settings loaded from config/settings.toml (falls back to the example)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"


@dataclass
class CameraSettings:
    # "auto": every USB camera, ordered by the USB port it's plugged into, so
    # Cam 1/2/3 stay the same across reboots. Or a list of device paths.
    devices: str | list[str] = "auto"
    width: int = 640
    height: int = 480
    fps: int = 15
    # JPEG quality for previews (not used for scoring).
    preview_quality: int = 70


@dataclass
class Settings:
    sgor_url: str = "https://sgor.example.com"
    device_name: str = "Board 1"
    cameras: CameraSettings = field(default_factory=CameraSettings)
    low_confidence_wire_mm: float = 1.5
    # Save the pictures behind each dart in recordings/ (the newest 400), so
    # detection can be tuned on real throws.
    record_darts: bool = True
    # 127.0.0.1: only the Pi's own screen can reach the scorer (the default).
    # 0.0.0.0: reachable from the network, e.g. http://autoscore.local:8080/preview
    host: str = "127.0.0.1"
    port: int = 8080


def load() -> Settings:
    path = CONFIG_DIR / "settings.toml"
    if not path.exists():
        path = CONFIG_DIR / "settings.example.toml"
    data = tomllib.loads(path.read_text())
    cams = CameraSettings(**data.pop("cameras", {}))
    return Settings(cameras=cams, **data)
