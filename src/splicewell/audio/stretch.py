"""Reading sound at another speed: with the pitch following (varispeed) or kept (stretch).

Both work from a function that gives the source position for any output sample, so constant
speeds, ramps and reverse all take the same path, and any part can be made without what came
before it.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import numpy as np

Read = Callable[[int, int], np.ndarray]  # (start, count) -> (count, channels)
Position = Callable[[np.ndarray], np.ndarray]  # output samples -> source samples, both float64

PHASES = 512
HALF = 16  # sinc lobes on each side at normal speed
MAX_WIDEN = 8.0  # past this speed the filter stops getting longer
STILL = 0.05  # slower than this counts as a held frame, which is silent


@lru_cache(maxsize=64)
def _sinc_table(widen: float) -> tuple[np.ndarray, int]:
    half = int(np.ceil(HALF * widen))
    k = np.arange(-half + 1, half + 1)
    frac = np.arange(PHASES + 1)[:, None] / PHASES
    d = frac - k[None, :]
    cut = 0.95 / widen
    w = np.sinc(d * cut) * np.i0(8.0 * np.sqrt(np.clip(1 - (d / half) ** 2, 0, 1)))
    return (w / w.sum(1, keepdims=True)).astype(np.float32), half


def read_at(read: Read, pos: np.ndarray) -> np.ndarray:
    """Band-limited reading at fractional source positions. The pitch follows the speed."""
    if len(pos) == 0:
        return read(0, 0)
    step = float(np.abs(np.diff(pos)).max()) if len(pos) > 1 else 1.0
    widen = min(max(1.0, np.ceil(step * 8 - 1e-6) / 8), MAX_WIDEN)
    table, half = _sinc_table(widen)
    base = np.floor(pos).astype(np.int64)
    lo, hi = int(base.min()) - half + 1, int(base.max()) + half + 1
    x = read(lo, hi - lo)
    p = (pos - base) * PHASES
    i = np.minimum(p.astype(np.int64), PHASES - 1)
    f = (p - i).astype(np.float32)[:, None]
    w = table[i] * (1 - f) + table[i + 1] * f
    win = np.lib.stride_tricks.sliding_window_view(x, 2 * half, axis=0)[base - half + 1 - lo]
    return np.einsum("nk,nck->nc", w, win)


class Stretch:
    """Speed change with the pitch kept, by overlapping pieces that are lined up to continue each other.

    Output piece ``k`` is centred on output sample ``k * hop`` and taken from near ``position(k * hop)``,
    moved by up to ``search`` samples to where the waveform best carries on from the piece before.
    The chain of pieces starts again every ``SPAN`` pieces, and neighbouring chains are joined where
    they agree best. So any place in an hour-long clip costs at most half a minute of source to reach, and
    gives the same samples whichever way it was reached.
    """

    SPAN = 1024
    JOIN = 48

    def __init__(self, read: Read, position: Position, rate: int):
        self.read, self.position = read, position
        self.hop = round(rate * 0.024)
        self.search = round(rate * 0.010)
        self.coarse = max(1, rate // 8000)
        self._chains: dict[int, list[tuple[float, int, float]]] = {}  # chain -> (source centre, direction, left-over fraction)
        self._joins: dict[int, int] = {}
        n = np.arange(2 * self.hop)
        self.window = (0.5 - 0.5 * np.cos(np.pi * (n + 0.5) / self.hop)).astype(np.float32)

    def _nominal(self, k: int) -> tuple[float, int]:
        a, b = self.position(np.array([k * self.hop - self.hop / 2, k * self.hop + self.hop / 2], np.float64))
        c = float(self.position(np.array([float(k * self.hop)]))[0])
        return c, (1 if b >= a else -1)

    def _along(self, centre: float, d: int, a: int, b: int) -> np.ndarray:
        """Source samples from offset ``a`` to ``b`` around ``centre``, in direction ``d``."""
        c = round(centre)
        return self.read(c + a, b - a) if d > 0 else self.read(c - b + 1, b - a)[::-1]

    def _match(self, want: np.ndarray, area: np.ndarray, pull: float = 0.0) -> float:
        """Offset in ``area`` where ``want`` fits best, to a part of a sample. ``pull`` favours the middle."""
        e = np.concatenate([[0.0], np.cumsum(area * area)])
        m = len(want)
        energy = np.sqrt(np.maximum(e[m:] - e[:-m], 0) * float(want @ want)) + 1e-9
        s = np.correlate(area, want, "valid") / energy
        # Between equal matches (silence, steady tones) take the one nearest the middle.
        mid = (len(s) - 1) / 2
        s = s - pull * np.abs(np.arange(len(s)) - mid) / max(mid, 1)
        i = int(np.argmax(s))
        if pull == 0.0 and 0 < i < len(s) - 1:
            a, b, c = float(s[i - 1]), float(s[i]), float(s[i + 1])
            if (bend := a - 2 * b + c) < 0:
                return i + 0.5 * (a - c) / bend
        return float(i)

    def _step(self, prev: tuple[float, int, float], k: int) -> tuple[float, int, float]:
        nom, d = self._nominal(k)
        h, s, q = self.hop, self.search, self.coarse
        natural = prev[0] + prev[1] * h
        if d == prev[1] and abs(natural - nom) < 1.0:
            return natural, d, prev[2]  # normal speed: the source itself, untouched
        want = self._along(prev[0], prev[1], 0, h).mean(1, dtype=np.float32)
        area = self._along(nom, d, -h - s, s).mean(1, dtype=np.float32)
        if not want.any() or not area.any():
            return nom, d, 0.0
        nq, wq = h // q, (h + 2 * s) // q
        i = self._match(want[: nq * q].reshape(-1, q).mean(1), area[: wq * q].reshape(-1, q).mean(1), 2e-3)
        i = int(i)
        lo = max(0, i * q - q)
        hi = min(2 * s, i * q + q)
        # The best fit falls between samples. Carry the rounding on, so that it never adds up.
        exact = lo + self._match(want, area[lo : hi + h]) + prev[2]
        whole = round(exact)
        return round(nom) + d * (whole - s), d, exact - whole

    def _chain(self, j: int, upto: int) -> list[tuple[float, int, float]]:
        """Pieces of chain ``j`` up to index ``upto`` within it. Chain j starts JOIN pieces early."""
        c = self._chains.get(j)
        if c is None:
            c = self._chains[j] = []
            while len(self._chains) > 64:
                self._chains.pop(next(iter(self._chains)))
        first = j * self.SPAN - self.JOIN
        while len(c) <= upto:
            k = first + len(c)
            c.append(self._step(c[-1], k) if c else (*self._nominal(k), 0.0))
        return c

    def _join(self, j: int) -> int:
        """The first piece taken from chain ``j``, chosen where it best continues chain ``j - 1``."""
        if j not in self._joins:
            a = self._chain(j - 1, self.SPAN + self.JOIN - 1)[self.SPAN :]
            b = self._chain(j, self.JOIN)
            best, at = -2.0, 1
            for i in range(self.JOIN - 1):
                x = self._along(a[i][0], a[i][1], 0, self.hop).mean(1)
                y = self._along(b[i + 1][0], b[i + 1][1], -self.hop, 0).mean(1)
                fit = float(x @ y) / (float(np.sqrt((x @ x) * (y @ y))) + 1e-9) if x.any() or y.any() else 1.0
                if fit > best + 1e-4:
                    best, at = fit, i + 1
            self._joins[j] = j * self.SPAN - self.JOIN + at
        return self._joins[j]

    def piece(self, k: int) -> tuple[float, int, float]:
        j = (k + self.JOIN) // self.SPAN  # the last chain that covers k
        if k < j * self.SPAN and k < self._join(j):
            j -= 1
        return self._chain(j, k - j * self.SPAN + self.JOIN)[k - j * self.SPAN + self.JOIN]

    def render(self, start: int, n: int) -> np.ndarray:
        """Output samples ``start`` to ``start + n``."""
        h = self.hop
        out = None
        for k in range((start + h - 1) // h - 1, (start + n - 1) // h + 2):
            a = k * h - h
            lo, hi = max(a, start), min(a + 2 * h, start + n)
            if lo >= hi:
                continue
            c, d, _ = self.piece(k)
            x = self._along(c, d, lo - a - h, hi - a - h) * self.window[lo - a : hi - a, None]
            if out is None:
                out = np.zeros((n, x.shape[1]), np.float32)
            out[lo - start : hi - start] += x
        return out if out is not None else np.zeros((n, 2), np.float32)
