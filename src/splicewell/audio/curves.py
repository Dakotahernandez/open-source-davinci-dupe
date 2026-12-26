"""Parameters, fades and pan as smooth arrays, one value for each sample."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..model.params import Animated, Param

KNOT = 32  # animated values are worked out every KNOT samples and joined with straight lines
FLOOR_DB = -96.0  # at or below this a gain is silence


def values(p: Param, frames: np.ndarray) -> np.ndarray:
    """``evaluate`` for many frames at once. Constants give a constant array."""
    frames = np.asarray(frames, np.float64)
    if not isinstance(p, Animated):
        return np.full(frames.shape, float(p))
    keys = p.keys
    if not keys:
        return np.zeros(frames.shape)
    kf = np.array([k.frame for k in keys], np.float64)
    kv = np.array([k.value for k in keys], np.float64)
    if len(keys) == 1:
        return np.full(frames.shape, kv[0])
    i = np.clip(np.searchsorted(kf, frames, "right") - 1, 0, len(keys) - 2)
    span = np.maximum(kf[i + 1] - kf[i], 1e-9)
    x = np.clip((frames - kf[i]) / span, 0, 1)
    y = x.copy()
    for s in np.unique(i):
        k, m = keys[s], i == s
        if k.interp == "hold":
            y[m] = np.where(frames[m] >= kf[s + 1], 1.0, 0.0)
        elif k.interp == "bezier":
            y[m] = _bezier(k.out_handle, k.in_handle, x[m])
    return kv[i] + (kv[i + 1] - kv[i]) * y


def _bezier(a: tuple[float, float], b: tuple[float, float], x: np.ndarray) -> np.ndarray:
    x1, x2 = min(max(a[0], 0.0), 1.0), min(max(b[0], 0.0), 1.0)
    lo, hi = np.zeros_like(x), np.ones_like(x)
    for _ in range(26):
        t = (lo + hi) / 2
        u = 1 - t
        low = 3 * u * u * t * x1 + 3 * u * t * t * x2 + t * t * t < x
        lo, hi = np.where(low, t, lo), np.where(low, hi, t)
    t = (lo + hi) / 2
    u = 1 - t
    return 3 * u * u * t * a[1] + 3 * u * t * t * b[1] + t * t * t


def db_to_gain(db):
    """Linear gain. ``FLOOR_DB`` and below is silence."""
    db = np.asarray(db, np.float64)
    return np.where(db <= FLOOR_DB, 0.0, 10.0 ** (db / 20.0))


@lru_cache(maxsize=1024)
def constant_gain(db: float) -> float:
    return float(db_to_gain(db))


def _knots(start: int, n: int, frames_per_sample: float, offset: float) -> tuple[np.ndarray, np.ndarray]:
    a = start // KNOT
    t = np.arange(a, (start + n - 1) // KNOT + 2) * KNOT
    return t, t * frames_per_sample - offset


def gain_curve(p: Param, start: int, n: int, frames_per_sample: float, offset: float = 0.0):
    """Linear gain for samples ``start`` on: a float when it is constant, else ``(n,)`` float32.

    ``offset`` is the frame that keyframe 0 sits on. Automation is drawn in decibels.
    """
    if not isinstance(p, Animated) or len(p.keys) < 2:
        return constant_gain((p.keys[0].value if p.keys else 0.0) if isinstance(p, Animated) else p)
    t, f = _knots(start, n, frames_per_sample, offset)
    return np.interp(np.arange(start, start + n), t, db_to_gain(values(p, f))).astype(np.float32)


def pan_gains(pan, law: float = 0.0) -> tuple:
    """Left and right gains for ``pan`` in -1..1.

    Law 0 is a balance control: the middle leaves both sides alone and turning it lowers the far
    side. Laws -3, -4.5 and -6 are the level of the middle for a panned mono sound.
    """
    p = np.clip(np.asarray(pan, np.float64), -1, 1)
    if law == 0:
        return np.cos(np.maximum(p, 0) * np.pi / 2), np.cos(np.maximum(-p, 0) * np.pi / 2)
    a = (p + 1) / 2
    left, right = np.cos(a * np.pi / 2), np.sin(a * np.pi / 2)
    if law <= -6:
        return 1 - a, a
    if law <= -4.5:
        return np.sqrt(left * (1 - a)), np.sqrt(right * a)
    return left, right


@lru_cache(maxsize=1024)
def _constant_pan(pan: float, law: float) -> tuple[float, float]:
    l, r = pan_gains(pan, law)
    return float(l), float(r)


def pan_curve(p: Param, start: int, n: int, frames_per_sample: float, offset: float = 0.0, law: float = 0.0) -> tuple:
    if not isinstance(p, Animated) or len(p.keys) < 2:
        v = (p.keys[0].value if p.keys else 0.0) if isinstance(p, Animated) else p
        return _constant_pan(float(v), law)
    t, f = _knots(start, n, frames_per_sample, offset)
    at = np.arange(start, start + n)
    l, r = pan_gains(values(p, f), law)
    return np.interp(at, t, l).astype(np.float32), np.interp(at, t, r).astype(np.float32)


def fade(x: np.ndarray, shape: str) -> np.ndarray:
    """Fade-in gain for ``x`` in 0..1. The matching fade-out is ``fade(1 - x)``."""
    x = np.clip(x, 0, 1)
    if shape == "equal_power":
        return np.sin(x * np.pi / 2)
    if shape == "s_curve":
        return x * x * (3 - 2 * x)
    return x


@lru_cache(maxsize=128)
def speed_table(speed: Animated, duration: int) -> tuple[np.ndarray, float, float]:
    """Source frames passed at each timeline frame 0..duration, and the speed before and after."""
    v = values(speed, np.arange(duration + 1))
    return np.concatenate([[0.0], np.cumsum(v[:-1])]), float(v[0]), float(v[-1])


def travelled(speed: Param, duration: int, frames: np.ndarray) -> np.ndarray:
    """Source frames passed after ``frames`` timeline frames. Agrees with ``model.source_time``."""
    if not isinstance(speed, Animated):
        return frames * float(speed)
    t, a, b = speed_table(speed, duration)
    y = np.interp(frames, np.arange(duration + 1), t)
    return y + np.minimum(frames, 0) * a + np.maximum(frames - duration, 0) * b
