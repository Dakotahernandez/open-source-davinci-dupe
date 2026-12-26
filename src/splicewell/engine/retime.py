"""In-between pictures for clips whose speed or frame rate does not match the timeline.

"blend" mixes the two neighbouring source frames. "flow" follows the movement between them: a
coarse-to-fine Lucas-Kanade flow in both directions, checked against each other, moves both
frames to the wanted moment. Where the two disagree (something uncovered, a cut) it falls back to
the plain mix, which is what it would look like without it.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from fractions import Fraction
from math import floor

import numpy as np
from scipy import ndimage as ndi

FLOW_WIDTH = 360  # motion is measured on a picture about this wide


def neighbours(time: Fraction, fps: Fraction, speed: float) -> tuple[Fraction, Fraction, float]:
    """(time of the frame before, time of the frame after, how far between them 0..1)."""
    pos = Fraction(time) * fps
    n = floor(pos + Fraction(1, 1000))
    w = float(pos - n)
    return n / fps, (n + 1) / fps, 0.0 if w < 0.004 or speed == 0 else min(w, 1.0)


def _gray(img: np.ndarray, step: int) -> np.ndarray:
    h, w = (img.shape[0] // step) * step, (img.shape[1] // step) * step
    x = img[:h, :w, :3] if step == 1 else img[:h, :w, :3].reshape(h // step, step, w // step, step, 3).mean((1, 3))
    return (x @ np.array([0.2126, 0.7152, 0.0722], np.float32)).astype(np.float32)


def _warp(img: np.ndarray, fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
    """``img`` read at each pixel plus the flow, bilinear, edges held."""
    h, w = img.shape[:2]
    x = np.clip(np.arange(w, dtype=np.float32) + fx, 0, w - 1.001)
    y = np.clip(np.arange(h, dtype=np.float32)[:, None] + fy, 0, h - 1.001)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    a, b = x - x0, y - y0
    if img.ndim == 3:
        a, b = a[..., None], b[..., None]
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    return (img[y0, x0] * (1 - a) + img[y0, x1] * a) * (1 - b) + (img[y1, x0] * (1 - a) + img[y1, x1] * a) * b


def flow(a: np.ndarray, b: np.ndarray, levels: int = 6, rounds: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Movement (x, y) in pixels so that ``b[p + flow]`` looks like ``a[p]``, for two grey pictures."""
    pa, pb = [a], [b]
    for _ in range(levels - 1):
        if min(pa[-1].shape) < 24:
            break
        for p in (pa, pb):
            p.append(ndi.zoom(ndi.gaussian_filter(p[-1], 1.0), 0.5, order=1, mode="nearest", grid_mode=True))
    fx = fy = np.zeros(pa[-1].shape, np.float32)
    for la, lb in zip(reversed(pa), reversed(pb), strict=True):
        if fx.shape != la.shape:
            zy, zx = la.shape[0] / fx.shape[0], la.shape[1] / fx.shape[1]
            fx = ndi.zoom(fx, (zy, zx), order=1, mode="nearest", grid_mode=True) * zx
            fy = ndi.zoom(fy, (zy, zx), order=1, mode="nearest", grid_mode=True) * zy
        gy, gx = np.gradient(la)
        s = 2.5
        xx, yy, xy = (ndi.gaussian_filter(v, s, truncate=2.0) for v in (gx * gx, gy * gy, gx * gy))
        reg = 1e-5 + 0.002 * float((xx + yy).mean())
        det = (xx + reg) * (yy + reg) - xy * xy
        for _ in range(rounds):
            diff = la - _warp(lb, fx, fy)
            bx, by = ndi.gaussian_filter(diff * gx, s, truncate=2.0), ndi.gaussian_filter(diff * gy, s, truncate=2.0)
            dx, dy = ((yy + reg) * bx - xy * by) / det, ((xx + reg) * by - xy * bx) / det
            fx, fy = fx + np.clip(dx, -2, 2), fy + np.clip(dy, -2, 2)
        fx, fy = (ndi.gaussian_filter(ndi.median_filter(v, 3), 0.8) for v in (fx, fy))
    return fx.astype(np.float32), fy.astype(np.float32)


class Retimer:
    """Makes in-between pictures and remembers the motion of the last few frame pairs. Thread-safe."""

    def __init__(self, keep: int = 6):
        self._lock = threading.Lock()
        self._flows: OrderedDict[tuple, tuple] = OrderedDict()
        self._keep = keep

    def mix(self, a: np.ndarray, b: np.ndarray, t: float, mode: str, key: tuple = ()) -> np.ndarray:
        if t <= 0 or a.shape != b.shape:
            return a
        if mode != "flow":
            return a + (b - a) * np.float32(t)
        ab, ba, trust = self._motion(a, b, (*key, a.shape))
        t = np.float32(t)
        # The movement at the wanted moment, taken from both ends.
        fx = -(1 - t) * t * ab[0] + t * t * ba[0], -(1 - t) * t * ab[1] + t * t * ba[1]
        fy = (1 - t) * (1 - t) * ab[0] - t * (1 - t) * ba[0], (1 - t) * (1 - t) * ab[1] - t * (1 - t) * ba[1]
        moved = _warp(a, *fx) * (1 - t) + _warp(b, *fy) * t
        plain = a + (b - a) * t
        return (plain + (moved - plain) * trust[..., None]).astype(np.float32)

    def _motion(self, a: np.ndarray, b: np.ndarray, key: tuple):
        with self._lock:
            hit = self._flows.get(key) if len(key) > 1 else None
        if hit is not None:
            return hit
        h, w = a.shape[:2]
        step = max(1, round(w / FLOW_WIDTH))
        ga, gb = _gray(a, step), _gray(b, step)
        ab, ba = flow(ga, gb), flow(gb, ga)
        # Going there and back should end where it started.
        ex, ey = ab[0] + _warp(ba[0], *ab), ab[1] + _warp(ba[1], *ab)
        err = np.abs(ga - _warp(gb, *ab))
        trust = np.clip(1.5 - np.hypot(ex, ey), 0, 1) * np.clip(2 - err / 0.08, 0, 1)
        trust = ndi.gaussian_filter(ndi.minimum_filter(trust, 3), 1.0)

        def full(x, gain=1.0):
            if step == 1:
                return (x * gain).astype(np.float32)
            yy, xx = (np.arange(h) + 0.5) / step - 0.5, (np.arange(w) + 0.5) / step - 0.5
            return _warp_axes(x, yy, xx) * np.float32(gain)

        out = tuple(full(c, step) for c in ab), tuple(full(c, step) for c in ba), full(trust)
        if len(key) > 1:
            with self._lock:
                self._flows[key] = out
                while len(self._flows) > self._keep:
                    self._flows.popitem(last=False)
        return out


def _warp_axes(x: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Bilinear resize by separate row and column positions."""
    h, w = x.shape
    r, c = np.clip(rows, 0, h - 1), np.clip(cols, 0, w - 1)
    r0, c0 = np.minimum(r.astype(int), max(h - 2, 0)), np.minimum(c.astype(int), max(w - 2, 0))
    fr, fc = (r - r0).astype(np.float32)[:, None], (c - c0).astype(np.float32)
    x = x[r0] * (1 - fr) + x[np.minimum(r0 + 1, h - 1)] * fr
    return x[:, c0] * (1 - fc) + x[:, np.minimum(c0 + 1, w - 1)] * fc
