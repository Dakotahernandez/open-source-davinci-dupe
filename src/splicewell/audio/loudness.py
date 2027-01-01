"""Loudness by ITU-R BS.1770-4, EBU R 128, EBU Tech 3341 and 3342.

``Loudness`` takes sound as it comes. Integrated loudness counts 400 ms windows every 100 ms, with
the absolute gate at -70 LUFS and the relative gate 10 LU under the mean of what is left.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .dsp import Filter, Upsampler

SILENCE = -120.0  # shown for no sound at all
ABSOLUTE_GATE = -70.0
TARGETS = ((-14.0, "Web video"), (-16.0, "Podcast"), (-23.0, "Broadcast (EBU R 128)"))


def k_weighting(rate: int) -> np.ndarray:
    """The two K-weighting sections at any sample rate (the standard lists them for 48 kHz only)."""
    f, g, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = np.tan(np.pi * f / rate)
    vh = 10 ** (g / 20)
    vb = vh**0.4996667741545416
    a0 = 1 + k / q + k * k
    shelf = [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0,
             1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    f, q = 38.13547087602444, 0.5003270373238773
    k = np.tan(np.pi * f / rate)
    a0 = 1 + k / q + k * k
    cut = [1, -2, 1, 1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    return np.array([shelf, cut])


def lufs(power) -> np.ndarray:
    """Loudness of a K-weighted mean square, already summed over the channels."""
    return -0.691 + 10 * np.log10(np.maximum(power, 1e-13))


def gated(powers: np.ndarray, relative: float = -10.0) -> tuple[np.ndarray, float]:
    """The windows that count, and the relative gate in LUFS."""
    p = powers[lufs(powers) > ABSOLUTE_GATE]
    if len(p) == 0:
        return p, ABSOLUTE_GATE
    gate = float(lufs(p.mean())) + relative
    return p[lufs(p) > gate], gate


@dataclass(slots=True)
class Reading:
    momentary: float = SILENCE  # LUFS, last 400 ms
    short_term: float = SILENCE  # last 3 s
    integrated: float = SILENCE
    range: float = 0.0  # LU
    true_peak: float = SILENCE  # dBTP
    max_momentary: float = SILENCE
    max_short_term: float = SILENCE
    seconds: float = 0.0
    history: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float32))  # each 100 ms: momentary, short term


class Loudness:
    """Feed it sound with ``push``, ask ``reading`` at any time."""

    def __init__(self, rate: int, channels: int = 2):
        self.rate, self.channels = rate, channels
        self.step = round(rate * 0.1)
        self.reset()

    def reset(self) -> None:
        self._k = Filter(self.channels)
        self._sos = k_weighting(self.rate)
        self._up = Upsampler(4, self.channels, 12)
        self._rest = np.zeros(0)
        self._steps: list[float] = []  # mean square of each 100 ms
        self._peak = 0.0

    def push(self, x: np.ndarray) -> None:
        if len(x) == 0:
            return
        x = np.asarray(x, np.float32)
        y = self._k(x, self._sos).astype(np.float64)
        self._peak = max(self._peak, float(np.abs(self._up(x)).max()), float(np.abs(x).max()))
        e = np.concatenate([self._rest, np.einsum("nc,nc->n", y, y)])
        k = len(e) // self.step
        if k:
            self._steps += (e[: k * self.step].reshape(k, self.step).mean(1)).tolist()
        self._rest = e[k * self.step :]

    def _windows(self, size: int) -> np.ndarray:
        s = np.asarray(self._steps)
        if len(s) < size:
            return np.zeros(0)
        c = np.concatenate([[0.0], np.cumsum(s)])
        return (c[size:] - c[:-size]) / size

    def reading(self, history: bool = True) -> Reading:
        r = Reading(seconds=len(self._steps) * 0.1)
        if self._peak > 0:
            r.true_peak = float(20 * np.log10(max(self._peak, 1e-6)))
        m, s = self._windows(4), self._windows(30)
        if len(m):
            lm = np.maximum(lufs(m), SILENCE)
            r.momentary, r.max_momentary = float(lm[-1]), float(lm.max())
            keep, _ = gated(m)
            if len(keep):
                r.integrated = float(lufs(keep.mean()))
        if len(s):
            ls = np.maximum(lufs(s), SILENCE)
            r.short_term, r.max_short_term = float(ls[-1]), float(ls.max())
            keep, _ = gated(s, -20.0)
            if len(keep) > 1:
                lo, hi = np.percentile(lufs(keep), [10, 95])
                r.range = float(hi - lo)
        if history:
            h = np.full((len(self._steps), 2), SILENCE, np.float32)
            if len(m):
                h[3:, 0] = np.maximum(lufs(m), SILENCE)
            if len(s):
                h[29:, 1] = np.maximum(lufs(s), SILENCE)
            r.history = h
        return r


def measure(sound: np.ndarray, rate: int) -> Reading:
    """All readings of a finished piece of sound ``(n, channels)``."""
    x = sound if sound.ndim == 2 else sound[:, None]
    m = Loudness(rate, x.shape[1])
    for i in range(0, len(x), rate):
        m.push(x[i : i + rate])
    return m.reading()


def measure_render(render: Callable[[int, int], np.ndarray], rate: int, start: int, end: int,
                   progress: Callable[[float], None] | None = None, cancelled: Callable[[], bool] | None = None) -> Reading | None:
    """Measure what ``render(start, count)`` gives. None when it was cancelled."""
    m = Loudness(rate)
    for a in range(start, end, rate):
        if cancelled is not None and cancelled():
            return None
        m.push(render(a, min(rate, end - a)))
        if progress is not None:
            progress(min(1.0, (a + rate - start) / max(1, end - start)))
    return m.reading()
