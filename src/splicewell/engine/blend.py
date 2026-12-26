"""Blend modes, in numpy and WGSL side by side.

``d`` is the picture below and ``s`` the layer, both straight colour. Modes that make no sense
outside 0..1 limit their inputs first. The others keep brighter-than-white values.
"""

from __future__ import annotations

import numpy as np

# (id, label, group), in menu order. The position is the number the shader gets.
BLEND_MODES: tuple[tuple[str, str, str], ...] = (
    ("normal", "Normal", "Basic"),
    ("darken", "Darken", "Darker"),
    ("multiply", "Multiply", "Darker"),
    ("color_burn", "Color burn", "Darker"),
    ("linear_burn", "Linear burn", "Darker"),
    ("lighten", "Lighten", "Lighter"),
    ("screen", "Screen", "Lighter"),
    ("color_dodge", "Color dodge", "Lighter"),
    ("add", "Add", "Lighter"),
    ("overlay", "Overlay", "Contrast"),
    ("soft_light", "Soft light", "Contrast"),
    ("hard_light", "Hard light", "Contrast"),
    ("vivid_light", "Vivid light", "Contrast"),
    ("linear_light", "Linear light", "Contrast"),
    ("pin_light", "Pin light", "Contrast"),
    ("difference", "Difference", "Compare"),
    ("exclusion", "Exclusion", "Compare"),
    ("subtract", "Subtract", "Compare"),
    ("divide", "Divide", "Compare"),
    ("hue", "Hue", "Color"),
    ("saturation", "Saturation", "Color"),
    ("color", "Color", "Color"),
    ("luminosity", "Luminosity", "Color"),
)
BLEND_INDEX = {m[0]: i for i, m in enumerate(BLEND_MODES)}
_EPS = 1e-4
# Burn and dodge jump from black to white at pure white and black. Values this close count as pure, so
# rounding never shows as speckles.
_SLACK = 1 / 512


def _01(x):
    return np.clip(x, 0, 1)


def _burn(d, s):
    d, s = _01(d), _01(s)
    return 1 - np.minimum(1, np.maximum(1 - d - _SLACK, 0) / np.maximum(s, _EPS))


def _dodge(d, s):
    d, s = _01(d), _01(s)
    return np.minimum(1, np.maximum(d - _SLACK, 0) / np.maximum(1 - s, _EPS))


def _hard(d, s):
    return np.where(s <= 0.5, 2 * d * s, 1 - 2 * (1 - d) * (1 - s))


def _soft(d, s):
    d, s = _01(d), _01(s)
    g = np.where(d <= 0.25, ((16 * d - 12) * d + 4) * d, np.sqrt(d))
    return np.where(s <= 0.5, d - (1 - 2 * s) * d * (1 - d), d + (2 * s - 1) * (g - d))


def _lum(c):
    return c[..., 0:1] * 0.2126 + c[..., 1:2] * 0.7152 + c[..., 2:3] * 0.0722


def _set_lum(c, lum):
    c = c + (lum - _lum(c))
    lo, hi = c.min(-1, keepdims=True), c.max(-1, keepdims=True)
    c = np.where(lo < 0, lum + (c - lum) * lum / np.maximum(lum - lo, _EPS), c)
    return np.where(hi > 1, lum + (c - lum) * (1 - lum) / np.maximum(hi - lum, _EPS), c)


def _sat(c):
    return c.max(-1, keepdims=True) - c.min(-1, keepdims=True)


def _set_sat(c, sat):
    return (c - c.min(-1, keepdims=True)) * sat / np.maximum(_sat(c), _EPS)


BLENDS = {
    "normal": lambda d, s: s,
    "darken": np.minimum,
    "multiply": lambda d, s: d * s,
    "color_burn": _burn,
    "linear_burn": lambda d, s: np.maximum(d + s - 1, 0),
    "lighten": np.maximum,
    "screen": lambda d, s: d + s * (1 - np.minimum(d, 1)),
    "color_dodge": _dodge,
    "add": lambda d, s: d + s,
    "overlay": lambda d, s: _hard(s, d),
    "soft_light": _soft,
    "hard_light": _hard,
    "vivid_light": lambda d, s: np.where(s <= 0.5, _burn(d, 2 * s), _dodge(d, 2 * s - 1)),
    "linear_light": lambda d, s: np.maximum(d + 2 * s - 1, 0),
    "pin_light": lambda d, s: np.where(s <= 0.5, np.minimum(d, 2 * s), np.maximum(d, 2 * s - 1)),
    "difference": lambda d, s: np.abs(d - s),
    "exclusion": lambda d, s: _01(d) + _01(s) - 2 * _01(d) * _01(s),
    "subtract": lambda d, s: np.maximum(d - s, 0),
    "divide": lambda d, s: np.minimum(1, _01(d) / np.maximum(_01(s), _EPS)),
    "hue": lambda d, s: _set_lum(_set_sat(_01(s), _sat(_01(d))), _lum(_01(d))),
    "saturation": lambda d, s: _set_lum(_set_sat(_01(d), _sat(_01(s))), _lum(_01(d))),
    "color": lambda d, s: _set_lum(_01(s), _lum(_01(d))),
    "luminosity": lambda d, s: _set_lum(_01(d), _lum(_01(s))),
}

BLEND_WGSL = """
const B_EPS = 1e-4;
fn b01(x: vec3f) -> vec3f { return clamp(x, vec3f(0.0), vec3f(1.0)); }
fn b_burn(d0: vec3f, s0: vec3f) -> vec3f {
  let d = b01(d0); let s = b01(s0);
  return 1.0 - min(vec3f(1.0), max(1.0 - d - 1.0 / 512.0, vec3f(0.0)) / max(s, vec3f(B_EPS)));
}
fn b_dodge(d0: vec3f, s0: vec3f) -> vec3f {
  let d = b01(d0); let s = b01(s0);
  return min(vec3f(1.0), max(d - 1.0 / 512.0, vec3f(0.0)) / max(1.0 - s, vec3f(B_EPS)));
}
fn b_hard(d: vec3f, s: vec3f) -> vec3f { return select(1.0 - 2.0 * (1.0 - d) * (1.0 - s), 2.0 * d * s, s <= vec3f(0.5)); }
fn b_soft(d0: vec3f, s0: vec3f) -> vec3f {
  let d = b01(d0); let s = b01(s0);
  let g = select(sqrt(d), ((16.0 * d - 12.0) * d + 4.0) * d, d <= vec3f(0.25));
  return select(d + (2.0 * s - 1.0) * (g - d), d - (1.0 - 2.0 * s) * d * (1.0 - d), s <= vec3f(0.5));
}
fn b_lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn b_min(c: vec3f) -> f32 { return min(c.r, min(c.g, c.b)); }
fn b_max(c: vec3f) -> f32 { return max(c.r, max(c.g, c.b)); }
fn b_sat(c: vec3f) -> f32 { return b_max(c) - b_min(c); }
fn b_set_lum(c0: vec3f, lum: f32) -> vec3f {
  var c = c0 + (lum - b_lum(c0));
  let lo = b_min(c); let hi = b_max(c);
  if (lo < 0.0) { c = lum + (c - lum) * lum / max(lum - lo, B_EPS); }
  if (hi > 1.0) { c = lum + (c - lum) * (1.0 - lum) / max(hi - lum, B_EPS); }
  return c;
}
fn b_set_sat(c: vec3f, sat: f32) -> vec3f { return (c - b_min(c)) * sat / max(b_sat(c), B_EPS); }
fn blend(mode: i32, d: vec3f, s: vec3f) -> vec3f {
  let one = vec3f(1.0); let zero = vec3f(0.0);
  switch (mode) {
    case 1: { return min(d, s); }
    case 2: { return d * s; }
    case 3: { return b_burn(d, s); }
    case 4: { return max(d + s - 1.0, zero); }
    case 5: { return max(d, s); }
    case 6: { return d + s * (1.0 - min(d, one)); }
    case 7: { return b_dodge(d, s); }
    case 8: { return d + s; }
    case 9: { return b_hard(s, d); }
    case 10: { return b_soft(d, s); }
    case 11: { return b_hard(d, s); }
    case 12: { return select(b_dodge(d, 2.0 * s - 1.0), b_burn(d, 2.0 * s), s <= vec3f(0.5)); }
    case 13: { return max(d + 2.0 * s - 1.0, zero); }
    case 14: { return select(max(d, 2.0 * s - 1.0), min(d, 2.0 * s), s <= vec3f(0.5)); }
    case 15: { return abs(d - s); }
    case 16: { return b01(d) + b01(s) - 2.0 * b01(d) * b01(s); }
    case 17: { return max(d - s, zero); }
    case 18: { return min(one, b01(d) / max(b01(s), vec3f(B_EPS))); }
    case 19: { return b_set_lum(b_set_sat(b01(s), b_sat(b01(d))), b_lum(b01(d))); }
    case 20: { return b_set_lum(b_set_sat(b01(d), b_sat(b01(s))), b_lum(b01(d))); }
    case 21: { return b_set_lum(b01(s), b_lum(b01(d))); }
    case 22: { return b_set_lum(b01(d), b_lum(b01(s))); }
    default: { return s; }
  }
}
"""
