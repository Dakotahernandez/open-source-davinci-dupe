"""Small per-pixel helpers shared by the colour effects. Everything takes and gives float32."""

from __future__ import annotations

from math import cos, radians, sin

import numpy as np

# Rec.709 luma weights, applied to the gamma-coded signal (so this is luma, not luminance).
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)

# R'G'B' to Y'CbCr, full range (ITU-R BT.709).
RGB_TO_YCC = np.array([
    [0.2126, 0.7152, 0.0722],
    [-0.2126 / 1.8556, -0.7152 / 1.8556, 0.9278 / 1.8556],
    [0.7874 / 1.5748, -0.7152 / 1.5748, -0.0722 / 1.5748],
])
YCC_TO_RGB = np.linalg.inv(RGB_TO_YCC)


def luma(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def apply_matrix(rgb: np.ndarray, m: np.ndarray) -> np.ndarray:
    return rgb @ np.asarray(m, np.float32).T


def with_rgb(img: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """A new RGBA picture with ``img``'s alpha and the given colours."""
    out = np.empty(img.shape, np.float32)
    out[..., :3] = rgb
    out[..., 3:] = img[..., 3:]
    return out


def spow(x: np.ndarray, g: float) -> np.ndarray:
    """Power that mirrors below zero, so negative values stay finite and keep their sign."""
    return np.sign(x) * np.abs(x) ** g


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


def hue_sat_matrix(hue_deg: float, sat: float) -> np.ndarray:
    """Turn the CbCr plane by ``hue_deg`` (red towards yellow is positive) and scale it. Keeps luma."""
    a = radians(hue_deg)
    c, s = cos(a) * sat, sin(a) * sat
    return YCC_TO_RGB @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ RGB_TO_YCC


def hue_chroma(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hexagon hue in turns (0 red, 1/3 green, 2/3 blue), max minus min, and max."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    c = mx - np.minimum(np.minimum(r, g), b)
    k = 1.0 / np.maximum(c, 1e-6)
    h = np.where(mx == r, (g - b) * k, np.where(mx == g, 2 + (b - r) * k, 4 + (r - g) * k)) / 6
    h = np.where(c > 1e-6, h - np.floor(h), 0)
    return h.astype(np.float32), c, mx


def saturation(c: np.ndarray, mx: np.ndarray) -> np.ndarray:
    """0..1 saturation. The floor under the brightness keeps noise in near-black from counting as colour."""
    return np.clip(c / np.maximum(mx, 0.1), 0, 1)
