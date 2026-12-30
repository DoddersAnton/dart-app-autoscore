"""Per-visit state: up to three darts, bounce-outs and the takeout.

The scorer only records what was hit. 501 maths, busts and checkouts stay in
the SGOR+ dart tracker (or the standalone practice mode on the Pi screen).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count

from .board import Hit

DARTS_PER_TURN = 3
LOW_CONFIDENCE = 0.7
_turn_ids = count(1)


@dataclass
class Dart:
    index: int  # 1-3, order thrown
    hit: Hit
    x: float
    y: float
    confidence: float
    bounced: bool = False
    corrected: bool = False

    @property
    def low_confidence(self) -> bool:
        return self.confidence < LOW_CONFIDENCE

    def to_json(self) -> dict:
        return {
            "index": self.index,
            "segment": self.hit.segment,
            "multiplier": self.hit.multiplier,
            "label": self.hit.label,
            "score": self.hit.score,
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "confidence": round(self.confidence, 2),
            "lowConfidence": self.low_confidence,
            "bounced": self.bounced,
            "corrected": self.corrected,
        }


@dataclass
class Turn:
    id: str = field(default_factory=lambda: f"t_{next(_turn_ids)}")
    darts: list[Dart] = field(default_factory=list)
    closed: bool = False

    @property
    def is_full(self) -> bool:
        return len(self.darts) >= DARTS_PER_TURN

    @property
    def total(self) -> int:
        return sum(d.hit.score for d in self.darts)

    def add(self, hit: Hit, x: float, y: float, confidence: float) -> Dart | None:
        """Record a landed dart. Returns None if the turn is closed or already has three."""
        if self.closed or self.is_full:
            return None
        dart = Dart(len(self.darts) + 1, hit, x, y, confidence)
        self.darts.append(dart)
        return dart

    def bounce(self, index: int) -> bool:
        """A dart fell out: it scores nothing but still counts as thrown."""
        for d in self.darts:
            if d.index == index:
                d.hit = Hit(0, 0)
                d.confidence = 1.0
                d.bounced = True
                return True
        return False

    def correct(self, index: int, hit: Hit) -> bool:
        """The user fixed a misread dart in the tracker."""
        for d in self.darts:
            if d.index == index:
                d.hit = hit
                d.confidence = 1.0
                d.corrected = True
                return True
        return False

    def remove(self, index: int) -> bool:
        """The user deleted a dart that wasn't really thrown (later darts move up)."""
        before = len(self.darts)
        self.darts = [d for d in self.darts if d.index != index]
        for i, d in enumerate(self.darts, 1):
            d.index = i
        return len(self.darts) < before

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "darts": [d.to_json() for d in self.darts],
            "total": self.total,
            "full": self.is_full,
            "closed": self.closed,
        }

    def takeout(self) -> "Turn":
        """Darts pulled from the board: close this turn and start the next."""
        self.closed = True
        return Turn()
