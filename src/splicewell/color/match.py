"""Automatic starting points for a grade. Every function gives back values for the effect
``color.primaries``, so the result shows on the wheels and can be changed by hand.

Pictures are (H, W, 3 or 4) arrays, uint8 or float in the display-referred timeline space.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..effects.color_primaries import PRIMARY_DEFAULTS, apply_primaries
from . import ops
from .white import DISPLAY_GAMMA, balance_matrix, temperature_tint_for

# Oklab, by Bjorn Ottosson (2020), from linear Rec.709.
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def oklab(rgb: np.ndarray) -> np.ndarray:
    lms = ops.spow(np.asarray(rgb, np.float64), DISPLAY_GAMMA) @ _M1.T
    return np.cbrt(lms) @ _M2.T


def _samples(img: np.ndarray, n: int) -> np.ndarray:
    """About ``n`` colours spread evenly over the picture, without empty (transparent) pixels."""
    a = np.asarray(img)
    x = a.reshape(-1, a.shape[-1])
    x = x[:: max(1, len(x) // n)]
    x = x.astype(np.float32) / 255 if a.dtype == np.uint8 else x.astype(np.float32)
    if x.shape[1] > 3:
        x = x[x[:, 3] > 0.5]
    return x[:, :3]


def _wheel(v, neutral: float) -> tuple[float, float, float, float]:
    """Three channel values as a colour part and a master part."""
    v = np.asarray(v, float)
    m = float(v.mean())
    c = v / m if neutral else v - m
    return (*(round(float(q), 5) for q in c), round(m, 5))


def auto_levels(img: np.ndarray, black: float = 0.02, white: float = 0.95, cut: float = 0.002) -> dict[str, Any]:
    """Lift and gain that put the darkest and brightest tones on ``black`` and ``white``.

    ``cut`` is the part of the pixels at each end that is left out, so one stray dot does not decide.
    """
    x = _samples(img, 200_000)
    if len(x) < 16:
        return {}
    lo, hi = np.quantile(ops.luma(x), [cut, 1 - cut])
    if hi - lo < 0.04:
        return {}  # an empty or flat picture: stretching it would only show noise
    slope = min((white - black) / (hi - lo), 4.0)
    base = black - lo * slope if slope < 4.0 else (black + white) / 2 - (lo + hi) / 2 * slope
    gain = slope + base
    if gain <= 0.05:
        return {}
    return {"lift": (0.0, 0.0, 0.0, round(float(base / gain), 5)), "gain": (1.0, 1.0, 1.0, round(float(gain), 5))}


def estimate_white(img: np.ndarray) -> np.ndarray:
    """The colour of the light, as display-referred RGB, from what is nearly grey in the picture."""
    x = np.clip(_samples(img, 60_000), 0, None)
    top = x.max(1)
    x = x[(top > 0.08) & (top < 0.98)]  # clipped pixels have lost their colour
    if len(x) < 16:
        return np.ones(3)
    lin = x.astype(np.float64) ** DISPLAY_GAMMA
    est = np.mean(lin**6, 0) ** (1 / 6)  # shades of grey (Finlayson and Trezzi 2004) to start
    est /= est.mean()
    for _ in range(12):  # then only what comes out nearly grey under that light
        n = lin / est
        s = n.max(1) - n.min(1)
        w = np.exp(-((s / np.maximum(n.max(1), 1e-6)) / 0.25) ** 2) * n.mean(1) ** 0.5
        if w.sum() < 1e-6:
            break
        step = (n / n.sum(1, keepdims=True) * 3 * w[:, None]).sum(0) / w.sum()
        est *= step
        est /= est.mean()
        if np.abs(step - 1).max() < 1e-4:
            break
    return est ** (1 / DISPLAY_GAMMA)


def auto_balance(img: np.ndarray) -> dict[str, Any]:
    """Temperature and tint that make the light in the picture neutral."""
    w = estimate_white(img)
    if np.ptp(w) < 0.004:
        return {}
    t, n = temperature_tint_for(w * 0.5 / w.max())
    return {"temperature": round(t, 2), "tint": round(n, 2)}


def auto_color(img: np.ndarray) -> dict[str, Any]:
    """Balance first, then levels on the balanced picture."""
    b = auto_balance(img)
    x = _samples(img, 100_000)
    if b:
        x = ops.spow(ops.apply_matrix(ops.spow(x, DISPLAY_GAMMA), balance_matrix(b["temperature"], b["tint"])), 1 / DISPLAY_GAMMA)
    return b | auto_levels(x[None].astype(np.float32))


_RANKS = np.linspace(0.02, 0.98, 17)


def _statistics(rgb: np.ndarray) -> np.ndarray:
    """What a match compares: the spread of lightness, the average colour of the dark, middle and
    bright thirds, the strength of colour in each, and more weakly the spread of each channel."""
    lab = oklab(rgb)
    lab = lab[np.argsort(lab[:, 0])]
    ranks = lab[(np.linspace(0, 1, 18)[:-1] * len(lab)).astype(int), 0]
    parts = [ranks]
    n = len(lab)
    for k in range(3):
        ab = lab[k * n // 3 : (k + 1) * n // 3, 1:]
        mean = ab.mean(0)
        parts += [mean * 3, np.sqrt(((ab - mean) ** 2).sum(1).mean() + 1e-8)[None] * 1.5]
    chan = np.sort(rgb, 0)[(_RANKS * (n - 1)).astype(int)]
    return np.concatenate([*parts, chan.ravel() * 0.15])


def match(img: np.ndarray, reference: np.ndarray, samples: int = 1500) -> dict[str, Any]:
    """Primaries that make ``img`` look like ``reference`` in tone, balance and strength of colour.

    The pictures need not show the same thing. Takes a few tenths of a second, so call it from a worker.
    """
    from scipy.optimize import least_squares

    x, r = _samples(img, samples), _samples(reference, samples * 4)
    if len(x) < 16 or len(r) < 16:
        return {}
    target = _statistics(r)

    def params(v) -> dict[str, Any]:
        return PRIMARY_DEFAULTS | {"lift": (*v[0:3], 0.0), "gamma": (*np.exp(v[3:6]), 1.0), "gain": (*np.exp(v[6:9]), 1.0), "saturation": float(np.exp(v[9]))}

    def err(u):
        v = u - 1  # the solver's steps are relative, so it works around 1, not 0
        return np.concatenate([_statistics(apply_primaries(x, params(v))) - target, v * 0.01])

    bound = np.array([0.5] * 3 + [1.0] * 3 + [1.2] * 3 + [1.0])
    fit = least_squares(err, np.ones(10), bounds=(1 - bound, 1 + bound), diff_step=2e-3, max_nfev=40)
    p = params(fit.x - 1)
    return {"lift": _wheel(p["lift"][:3], 0), "gamma": _wheel(p["gamma"][:3], 1), "gain": _wheel(p["gain"][:3], 1), "saturation": round(p["saturation"], 4)}
