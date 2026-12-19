"""Settings loaded from config/settings.toml (falls back to the example)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"


@dataclass
class CameraSettings:
    devices: list[str] = field(default_factory=lambda: ["/dev/video0", "/dev/video2", "/dev/video4"])
    width: int = 640
    height: int = 480
    fps: int = 15


@dataclass
class Settings:
    sgor_url: str = "https://sgor.example.com"
    device_name: str = "Board 1"
    cameras: CameraSettings = field(default_factory=CameraSettings)
    low_confidence_wire_mm: float = 1.5
    port: int = 8080


def load() -> Settings:
    path = CONFIG_DIR / "settings.toml"
    if not path.exists():
        path = CONFIG_DIR / "settings.example.toml"
    data = tomllib.loads(path.read_text())
    cams = CameraSettings(**data.pop("cameras", {}))
    return Settings(cameras=cams, **data)
