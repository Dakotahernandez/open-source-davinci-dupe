"""Brings a whole mix to a loudness target on its way out, with a limiter only where peaks need it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..audio.loudness import SILENCE, Reading, measure_render
from ..effects.audio_fx import Limiter

Render = Callable[[int, int], np.ndarray]
MOST_GAIN = 30.0  # dB. Turning up more than this only makes noise


@dataclass(frozen=True, slots=True)
class Level:
    gain: float = 0.0  # dB
    ceiling: float | None = None  # dBTP, None when no peak comes near it
    before: float = SILENCE  # LUFS
    after: float = SILENCE


def apply(level: Level, render: Render, rate: int, start: int) -> Render:
    """The levelled version of ``render``. Call it with blocks in order from ``start``."""
    if level.ceiling is None:
        k = np.float32(10 ** (level.gain / 20))
        return lambda s, n: render(s, n) * k
    limiter = Limiter(rate, 2)
    params = {"gain": level.gain, "ceiling": level.ceiling, "release": 80.0}
    late = limiter.latency
    top = np.float32(10 ** (level.ceiling / 20))  # single-sample clicks can pass a limiter that looks between samples
    primed = False

    def run(s: int, n: int) -> np.ndarray:
        nonlocal primed
        if not primed:  # what comes out is late, so read that much ahead once
            limiter.process(render(start, late), params)
            primed = True
        return np.clip(limiter.process(render(s + late, n), params), -top, top)

    return run


def find(fresh: Callable[[], Render], rate: int, start: int, end: int, target: float, peak: float,
         cancelled: Callable[[], bool] | None = None) -> Level | None:
    """The gain that reaches ``target``. ``fresh`` gives a render that starts clean. None when cancelled."""
    def measured(level: Level | None) -> Reading | None:
        r = bounded(fresh(), end)
        return measure_render(r if level is None else apply(level, r, rate, start), rate, start, end, cancelled=cancelled)

    first = measured(None)
    if first is None:
        return None
    if first.integrated <= -70:
        return Level()
    gain = min(MOST_GAIN, target - first.integrated)
    if first.true_peak + gain <= peak:
        return Level(gain, None, first.integrated, first.integrated + gain)
    level = Level(gain, peak, first.integrated)
    for _ in range(2):  # limiting takes a little loudness away: give it back
        got = measured(level)
        if got is None:
            return None
        level = Level(level.gain, peak, first.integrated, got.integrated)
        short = target - got.integrated
        if abs(short) < 0.1 or gain + 6 < level.gain + short:
            break
        level = Level(level.gain + short, peak, first.integrated, target)
    return level


def bounded(render: Render, end: int) -> Render:
    """Silence after ``end``, so that nothing from beyond the range leaks in through the look-ahead."""
    def run(s: int, n: int) -> np.ndarray:
        have = max(0, min(n, end - s))
        out = np.zeros((n, 2), np.float32)
        if have:
            out[:have] = render(s, have)
        return out

    return run
