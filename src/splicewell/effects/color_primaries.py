"""The main grading controls: colour wheels, contrast, balance and the tone sliders.

Order of the primaries, all on the display-referred signal except the balance:
white balance (linear light), lift, gain, offset, gamma, contrast, shadows and highlights,
hue and saturation, midtone detail. Every step is a plain formula, so a grade can be
repeated in any other program (docs/COLOR.md has them).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from ..color import ops, wgsl
from ..color.white import DISPLAY_GAMMA, balance_matrix
from .registry import EffectDef, GpuEffect, GpuPass, ParamDef, register

ZERO = (0.0, 0.0, 0.0, 0.0)
ONE = (1.0, 1.0, 1.0, 1.0)
DETAIL_SIGMA = 12.0  # pixels at timeline size


def wheel_sum(w) -> np.ndarray:
    return np.array([w[0] + w[3], w[1] + w[3], w[2] + w[3]], np.float32)


def wheel_product(w) -> np.ndarray:
    return np.array([w[0] * w[3], w[1] * w[3], w[2] * w[3]], np.float32)


PRIMARIES = (
    ParamDef("lift", "Lift", "wheel", ZERO, -1.0, 1.0, 0.002, group="Wheels", tooltip="Moves the dark end and leaves white alone"),
    ParamDef("gamma", "Gamma", "wheel", ONE, 0.1, 4.0, 0.005, group="Wheels", tooltip="Bends the middle and leaves black and white alone"),
    ParamDef("gain", "Gain", "wheel", ONE, 0.0, 4.0, 0.005, group="Wheels", tooltip="Scales the picture and leaves black alone"),
    ParamDef("offset", "Offset", "wheel", ZERO, -1.0, 1.0, 0.002, group="Wheels", tooltip="Adds the same amount everywhere"),
    ParamDef("temperature", "Temperature", "float", 0.0, -200.0, 200.0, 0.5, group="Balance", tooltip="In mireds. Positive is warmer"),
    ParamDef("tint", "Tint", "float", 0.0, -100.0, 100.0, 0.5, group="Balance", tooltip="Negative is greener, positive more magenta"),
    ParamDef("contrast", "Contrast", "float", 1.0, 0.0, 2.0, 0.005, group="Tone"),
    ParamDef("pivot", "Pivot", "float", 0.41, 0.0, 1.0, 0.005, group="Tone", tooltip="The level that contrast leaves alone"),
    ParamDef("shadows", "Shadows", "float", 0.0, -100.0, 100.0, 1.0, group="Tone"),
    ParamDef("highlights", "Highlights", "float", 0.0, -100.0, 100.0, 1.0, group="Tone"),
    ParamDef("midtone_detail", "Midtone detail", "float", 0.0, -100.0, 100.0, 1.0, group="Tone",
             tooltip="Local contrast. Below zero softens skin"),
    ParamDef("saturation", "Saturation", "float", 1.0, 0.0, 2.0, 0.005, group="Colour"),
    ParamDef("color_boost", "Colour boost", "float", 0.0, -100.0, 100.0, 1.0, group="Colour",
             tooltip="Raises weak colours more than strong ones"),
    ParamDef("hue", "Hue", "float", 0.0, -180.0, 180.0, 0.5, "deg", group="Colour"),
)
PRIMARY_DEFAULTS = {d.id: d.default for d in PRIMARIES}


def _tone_gain(y: np.ndarray, shadows: float, highlights: float) -> np.ndarray:
    """Factor for each pixel from its luma. The luma curve it makes always rises, so tones never swap."""
    k = 1.0
    if shadows:
        s = shadows / 100
        k = 1 + s * (1.8 if s > 0 else 0.9) * (1 - np.clip(y, 0, 1)) ** 3
    if highlights:
        k = k + highlights / 100 * 0.22 * ops.smoothstep(0.4, 1.0, y) / np.maximum(y, 0.4)
    return k


def apply_primaries(rgb: np.ndarray, p: dict, detail: np.ndarray | None = None) -> np.ndarray:
    """``rgb`` is (..., 3) float32. ``detail`` is the fine part of the luma, used for midtone detail."""
    x = rgb
    y0 = ops.luma(rgb) if detail is not None else None
    if p["temperature"] or p["tint"]:
        x = ops.spow(ops.apply_matrix(ops.spow(x, DISPLAY_GAMMA), balance_matrix(p["temperature"], p["tint"])), 1 / DISPLAY_GAMMA)
    lift, gain, offset = wheel_sum(p["lift"]), wheel_product(p["gain"]), wheel_sum(p["offset"])
    x = (x + lift * (1 - x)) * gain + offset
    gamma = np.maximum(wheel_product(p["gamma"]), 0.01)
    if (gamma != 1).any():
        x = np.where(x > 0, np.maximum(x, 1e-9) ** (1 / gamma), x)
    if p["contrast"] != 1:
        x = (x - p["pivot"]) * p["contrast"] + p["pivot"]
    if p["shadows"] or p["highlights"]:
        x = x * _tone_gain(ops.luma(x), p["shadows"], p["highlights"])[..., None]
    if p["hue"] or p["saturation"] != 1:
        x = ops.apply_matrix(x, ops.hue_sat_matrix(p["hue"], p["saturation"]))
    if p["color_boost"]:
        y = ops.luma(x)[..., None]
        c = (x.max(-1, keepdims=True) - x.min(-1, keepdims=True)).clip(0, 1)
        x = y + (x - y) * (1 + p["color_boost"] / 100 * (1 - c) ** 2)
    if detail is not None:
        mid = np.clip(4 * y0 * (1 - y0), 0, 1)
        x = x + (detail * mid * (p["midtone_detail"] / 100))[..., None]
    return x.astype(np.float32, copy=False)


def _primaries(img, p, ctx):
    detail = None
    if p["midtone_detail"]:
        y = ops.luma(img[..., :3])
        detail = y - gaussian_filter(y, max(DETAIL_SIGMA * ctx.scale, 0.3), mode="nearest", truncate=2.5)
    return ops.with_rgb(img, apply_primaries(img[..., :3], p, detail))


_HELPERS = wgsl.LUMA + wgsl.SPOW + wgsl.SSTEP
_PRIMARIES_WGSL = _HELPERS + wgsl.MATRIX + wgsl.MATRIX.replace("mat_mul", "hue_mul").replace("p.m", "p.h") + """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let src = load0(px);
  var x = src.rgb;
  if (p.temperature != 0.0 || p.tint != 0.0) { x = spow(mat_mul(spow(x, 2.4)), 1.0 / 2.4); }
  let lift = p.lift.rgb + p.lift.a; let gain = p.gain.rgb * p.gain.a; let offset = p.offset.rgb + p.offset.a;
  x = (x + lift * (1.0 - x)) * gain + offset;
  let gamma = max(p.gamma.rgb * p.gamma.a, vec3f(0.01));
  x = select(x, pow(max(x, vec3f(1e-9)), 1.0 / gamma), x > vec3f(0.0));
  x = (x - p.pivot) * p.contrast + p.pivot;
  if (p.shadows != 0.0 || p.highlights != 0.0) {
    let y = luma(x); let s = p.shadows / 100.0; let d = 1.0 - clamp(y, 0.0, 1.0);
    x *= 1.0 + s * select(0.9, 1.8, s > 0.0) * d * d * d + p.highlights / 100.0 * 0.22 * sstep(0.4, 1.0, y) / max(y, 0.4);
  }
  x = hue_mul(x);
  if (p.color_boost != 0.0) {
    let y = luma(x); let c = 1.0 - clamp(max(max(x.r, x.g), x.b) - min(min(x.r, x.g), x.b), 0.0, 1.0);
    x = y + (x - y) * (1.0 + p.color_boost / 100.0 * c * c);
  }
  if (p.midtone_detail != 0.0) {
    let y = luma(src.rgb);
    x += (y - samp(uv).r) * clamp(4.0 * y * (1.0 - y), 0.0, 1.0) * p.midtone_detail / 100.0;
  }
  return vec4f(x, src.a);
}"""


def _blur_pass(axis: str, first: bool, taps: int) -> str:
    """Gaussian blur of the luma, ``p.sigma`` in this pass's own pixels."""
    read = "luma(samp(uv + d * f32(i)).rgb)" if first else "samp(uv + d * f32(i)).r"
    return (wgsl.LUMA if first else "") + f"""
fn effect(uv: vec2f, px: vec2i) -> vec4f {{
  let d = vec2f({axis}) / ctx.out; var s = 0.0; var n = 0.0;
  for (var i = -{taps}; i <= {taps}; i++) {{
    let w = exp(-0.5 * f32(i * i) / (p.sigma * p.sigma)); s += {read} * w; n += w;
  }}
  return vec4f(s / n, 0.0, 0.0, 1.0);
}}"""


def _detail_scale(ctx) -> float:
    s = DETAIL_SIGMA * ctx.scale
    return 1.0 if s < 4 else (0.5 if s < 8 else 0.25)


def _primaries_passes(p, ctx):
    last = GpuPass(_PRIMARIES_WGSL)
    if not p["midtone_detail"]:
        return (last,)
    k = _detail_scale(ctx)
    taps = 10 if ctx.scale <= 1.3 else 24
    return GpuPass(_blur_pass("1.0, 0.0", True, taps), k), GpuPass(_blur_pass("0.0, 1.0", False, taps), k), last


register(EffectDef(
    "color.primaries", "Primaries", "color", PRIMARIES,
    cpu=_primaries,
    gpu=GpuEffect(
        _primaries_passes,
        uniforms=lambda p, ctx: wgsl.matrix_uniforms(balance_matrix(p["temperature"], p["tint"]))
        | wgsl.matrix_uniforms(ops.hue_sat_matrix(p["hue"], p["saturation"]), "h")
        | {"sigma": max(DETAIL_SIGMA * ctx.scale, 0.3) * _detail_scale(ctx)},
        uniform_names=wgsl.matrix_names() + wgsl.matrix_names("h") + ("sigma",)),
    identity=lambda p: all(tuple(p[k]) == v if isinstance(v, tuple) else p[k] == v for k, v in PRIMARY_DEFAULTS.items() if k != "pivot"),
    description="Lift, gamma, gain and offset wheels with balance, contrast and saturation",
    tags=("wheels", "balance", "contrast", "grade"),
))


# ---------------------------------------------------------------- tone range wheels


def log_weights(y: np.ndarray, low: float, high: float, soft: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How much of each range a luma belongs to: shadow, midtone, highlight. They always add up to 1."""
    high = max(high, low)
    s = 1 - ops.smoothstep(low - soft, low + soft, y)
    h = ops.smoothstep(high - soft, high + soft, y)
    return s, 1 - s - h, h


def _log_wheels(img, p, ctx):
    x = img[..., :3]
    ws, wm, wh = log_weights(ops.luma(x), p["low_range"], p["high_range"], max(p["softness"], 1e-3))
    out = x + wheel_sum(p["offset"])
    for w, k in ((ws, "shadow"), (wm, "midtone"), (wh, "highlight")):
        d = wheel_sum(p[k])
        if d.any():
            out = out + w[..., None] * d
    return ops.with_rgb(img, out)


register(EffectDef(
    "color.log_wheels", "Tone range wheels", "color",
    (ParamDef("shadow", "Shadow", "wheel", ZERO, -0.5, 0.5, 0.002, group="Wheels"),
     ParamDef("midtone", "Midtone", "wheel", ZERO, -0.5, 0.5, 0.002, group="Wheels"),
     ParamDef("highlight", "Highlight", "wheel", ZERO, -0.5, 0.5, 0.002, group="Wheels"),
     ParamDef("offset", "Offset", "wheel", ZERO, -1.0, 1.0, 0.002, group="Wheels"),
     ParamDef("low_range", "Low range", "float", 0.33, 0.0, 1.0, 0.005, group="Ranges", tooltip="Where shadows give way to midtones"),
     ParamDef("high_range", "High range", "float", 0.55, 0.0, 1.0, 0.005, group="Ranges", tooltip="Where midtones give way to highlights"),
     ParamDef("softness", "Softness", "float", 0.2, 0.02, 0.5, 0.005, group="Ranges")),
    cpu=_log_wheels,
    gpu=GpuEffect((GpuPass(wgsl.LUMA + wgsl.SSTEP + """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let c = load(px); let y = luma(c.rgb); let hi = max(p.high_range, p.low_range); let soft = max(p.softness, 1e-3);
  let s = 1.0 - sstep(p.low_range - soft, p.low_range + soft, y);
  let h = sstep(hi - soft, hi + soft, y);
  return vec4f(c.rgb + p.offset.rgb + p.offset.a + s * (p.shadow.rgb + p.shadow.a) + h * (p.highlight.rgb + p.highlight.a)
    + (1.0 - s - h) * (p.midtone.rgb + p.midtone.a), c.a);
}"""),)),
    identity=lambda p: not any(any(p[k]) for k in ("shadow", "midtone", "highlight", "offset")),
    description="Colour wheels for the shadows, midtones and highlights apart, made for flat log pictures",
    tags=("log", "wheels", "grade"),
))
