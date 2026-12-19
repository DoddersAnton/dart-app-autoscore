"""Per-visit state: up to three darts, bounce-outs and the takeout.

The scorer only records what was hit. 501 maths, busts and checkouts stay in
the SGOR+ dart tracker (or the standalone practice mode on the Pi screen).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count

from .board import Hit

DARTS_PER_TURN = 3
_turn_ids = count(1)


@dataclass
class Dart:
    index: int  # 1-3, order thrown
    hit: Hit
    x: float
    y: float
    confidence: float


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
                return True
        return False

    def correct(self, index: int, hit: Hit) -> bool:
        """The user fixed a misread dart in the tracker."""
        for d in self.darts:
            if d.index == index:
                d.hit = hit
                d.confidence = 1.0
                return True
        return False

    def takeout(self) -> "Turn":
        """Darts pulled from the board: close this turn and start the next."""
        self.closed = True
        return Turn()
