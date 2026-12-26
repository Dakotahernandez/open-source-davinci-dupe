"""Curves through control points: monotone cubic, so a curve never overshoots its points."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

Points = tuple[tuple[float, float], ...]
IDENTITY: Points = ((0.0, 0.0), (1.0, 1.0))


def _clean(points, periodic: bool) -> tuple[np.ndarray, np.ndarray]:
    """Sorted points with one y for each x."""
    d: dict[float, list[float]] = {}
    for q in points:
        x = float(q[0])
        if periodic:
            x = x % 1.0
        d.setdefault(round(x, 6), []).append(float(q[1]))
    xs = sorted(d)
    # In a periodic curve x = 0 and x = 1 are the same place, so their heights are averaged.
    return np.array(xs, float), np.array([sum(d[x]) / len(d[x]) if periodic else d[x][-1] for x in xs], float)


def _tangents(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fritsch-Butland tangents: weighted harmonic mean of the slopes, zero at a turning point."""
    h = np.diff(x)
    s = np.diff(y) / h
    if len(x) == 2:
        return np.array([s[0], s[0]])
    m = np.zeros(len(x))
    w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    same = s[:-1] * s[1:] > 0
    m[1:-1][same] = ((w1 + w2)[same]) / (w1[same] / s[:-1][same] + w2[same] / s[1:][same])

    def end(h0, h1, s0, s1):
        d = ((2 * h0 + h1) * s0 - h0 * s1) / (h0 + h1)
        if d * s0 <= 0:
            return 0.0
        return 3 * s0 if s0 * s1 <= 0 and abs(d) > 3 * abs(s0) else d

    m[0] = end(h[0], h[1], s[0], s[1])
    m[-1] = end(h[-1], h[-2], s[-1], s[-2])
    return m


def curve_eval(points, x: np.ndarray, periodic: bool = False) -> np.ndarray:
    """The curve at ``x``. Beyond the first and last point it stays flat, or wraps when periodic."""
    x = np.asarray(x, float)
    px, py = _clean(points, periodic)
    if len(px) == 0:
        return np.full(x.shape, 0.5) if periodic else x.copy()
    if len(px) == 1:
        return np.full(x.shape, py[0])
    if periodic:
        x = x - np.floor(x)
        px, py = np.concatenate([px - 1, px, px + 1]), np.concatenate([py, py, py])
    m = _tangents(px, py)
    x = np.clip(x, px[0], px[-1])
    i = np.clip(np.searchsorted(px, x, side="right") - 1, 0, len(px) - 2)
    h = px[i + 1] - px[i]
    t = (x - px[i]) / h
    t2, t3 = t * t, t * t * t
    return ((2 * t3 - 3 * t2 + 1) * py[i] + (t3 - 2 * t2 + t) * h * m[i]
            + (3 * t2 - 2 * t3) * py[i + 1] + (t3 - t2) * h * m[i + 1])


@lru_cache(maxsize=512)
def _cached(points, n: int, periodic: bool) -> np.ndarray:
    lut = curve_eval(points, np.linspace(0, 1, n), periodic).astype(np.float32)
    lut.flags.writeable = False
    return lut


def curve_lut(points, n: int = 1024, periodic: bool = False) -> np.ndarray:
    """``n`` samples of the curve over 0..1 as a read-only float32 array.

    ``points`` are (x, y) pairs. No points gives a straight line (or a flat 0.5 when periodic).
    """
    return _cached(tuple((float(q[0]), float(q[1])) for q in points), n, periodic)


def apply_lut(lut: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Read a 0..1 table at ``x``, linear between entries.

    Outside 0..1 the curve goes on in a straight line at the slope of its last step, so a curve
    that ends in the corner keeps highlights above 1, and one that ends flat holds them.
    """
    n = len(lut)
    t = x * (n - 1)
    i = np.clip(t, 0, n - 2).astype(np.int32)
    f = (t - i).astype(np.float32)
    a = lut[i]
    return a + (lut[i + 1] - a) * f


def is_identity(points) -> bool:
    return all(abs(q[0] - q[1]) < 1e-6 for q in points) and (
        len(points) == 0 or (len(points) > 1 and min(q[0] for q in points) <= 0 and max(q[0] for q in points) >= 1))


def is_flat(points, value: float = 0.5) -> bool:
    return all(abs(q[1] - value) < 1e-6 for q in points)
