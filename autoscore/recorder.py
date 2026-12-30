"""Saves the pictures behind each detected dart, for tuning detection on real throws.

recordings/darts/<time>/ holds, per camera, the picture before and after the
dart landed, plus what was detected (meta.json). When the user corrects a
dart, the correction is added to its meta.json, which makes a labelled test
case. Only the most recent MAX_KEPT are kept.
"""

from __future__ import annotations

import json
import shutil
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

MAX_KEPT = 400


class Recorder:
    def __init__(self, root: Path, max_kept: int = MAX_KEPT, quality: int = 92) -> None:
        self.root = root / "darts"
        self.max_kept = max_kept
        self.quality = quality
        self.last: Path | None = None
        self._lock = threading.Lock()

    def save_dart(self, before: list[Any], after: list[Any], located: dict, views: list[dict]) -> Path | None:
        import cv2

        with self._lock:
            name = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
            d = self.root / name
            try:
                d.mkdir(parents=True, exist_ok=True)
                for i, (b, a) in enumerate(zip(before, after)):
                    if b is not None:
                        cv2.imwrite(str(d / f"cam{i + 1}-before.jpg"), b, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                    if a is not None:
                        cv2.imwrite(str(d / f"cam{i + 1}-after.jpg"), a, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                (d / "meta.json").write_text(json.dumps({"located": located, "views": views}, indent=2))
            except OSError:
                return None
            self.last = d
            self._prune()
            return d

    def label(self, path: Path, label: dict) -> None:
        """Adds what the dart really was (from a user correction)."""
        meta = path / "meta.json"
        try:
            data = json.loads(meta.read_text())
            data["truth"] = label
            meta.write_text(json.dumps(data, indent=2))
        except (OSError, ValueError):
            pass

    def _prune(self) -> None:
        dirs = sorted(p for p in self.root.iterdir() if p.is_dir())
        for p in dirs[: max(0, len(dirs) - self.max_kept)]:
            shutil.rmtree(p, ignore_errors=True)
