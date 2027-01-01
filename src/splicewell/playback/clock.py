"""What time it is while playing. Sound is the master when there is a device, else the system clock."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction


class SystemClock:
    """Seconds since ``start``. ``now`` can be swapped for a hand-moved clock in tests."""

    def __init__(self, now: Callable[[], float] = time.perf_counter):
        self.now = now
        self._t0: float | None = None

    def start(self) -> None:
        self._t0 = self.now()

    def stop(self) -> None:
        self._t0 = None

    def elapsed(self) -> float:
        return 0.0 if self._t0 is None else max(0.0, self.now() - self._t0)


@dataclass(frozen=True, slots=True)
class Course:
    """The way playback runs: which timeline frame each tick shows.

    A tick is one frame's time on screen. At speed 4 the pictures still change once a tick,
    they are only four frames apart. ``lo`` and ``hi`` (exclusive) bound the run.
    """

    start: int
    lo: int
    hi: int
    speed: Fraction = Fraction(1)
    loop: bool = False

    def frame(self, tick: int) -> int:
        f = (self.start + tick * self.speed).__floor__()
        if self.loop and self.hi > self.lo:
            if (self.speed > 0 and f >= self.hi) or (self.speed < 0 and f < self.lo):
                f = self.lo + (f - self.lo) % (self.hi - self.lo)
            return f
        return min(max(f, self.lo), self.hi - 1)

    def ended(self, tick: int) -> bool:
        """True when a run with no loop has shown its last frame for a whole tick."""
        if self.loop:
            return False
        p = self.start + tick * self.speed
        return p >= self.hi if self.speed > 0 else p < self.lo
