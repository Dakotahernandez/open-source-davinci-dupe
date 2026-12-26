"""Custom curves for each channel, and curves that change one quality of a colour by another."""

from __future__ import annotations

import numpy as np

from ..color import ops, wgsl
from ..color.curves import IDENTITY, apply_lut, curve_lut, is_flat, is_identity
from .registry import EffectDef, GpuEffect, GpuPass, ParamDef, register

FLAT = ((0.0, 0.5), (1.0, 0.5))
CHANNELS = ("red", "green", "blue")


def _channel_tables(p, ctx=None) -> dict[str, np.ndarray]:
    return {k: curve_lut(p[k]) for k in ("master", *CHANNELS)}


def _curves(img, p, ctx):
    t = _channel_tables(p)
    x = img[..., :3]
    if is_identity(p["master"]):
        pass
    elif p["keep_color"]:
        y = ops.luma(x)
        x = x + (apply_lut(t["master"], y) - y)[..., None]
    else:
        x = apply_lut(t["master"], x)
    x = np.stack([x[..., i] if is_identity(p[k]) else apply_lut(t[k], x[..., i]) for i, k in enumerate(CHANNELS)], -1)
    return ops.with_rgb(img, x)


register(EffectDef(
    "color.curves", "Curves", "color",
    (ParamDef("master", "Master", "curve", IDENTITY),
     ParamDef("red", "Red", "curve", IDENTITY),
     ParamDef("green", "Green", "curve", IDENTITY),
     ParamDef("blue", "Blue", "curve", IDENTITY),
     ParamDef("keep_color", "Master moves brightness only", "bool", False, animatable=False,
              tooltip="Without this, a steep master curve also makes colours stronger")),
    cpu=_curves,
    gpu=GpuEffect((GpuPass(wgsl.LUMA + "".join(wgsl.lut_reader(t) for t in ("master", "red", "green", "blue")) + """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let c = load(px); var x = c.rgb;
  if (p.keep_color > 0.5) { let y = luma(x); x += read_master(y) - y; }
  else { x = vec3f(read_master(x.r), read_master(x.g), read_master(x.b)); }
  return vec4f(read_red(x.r), read_green(x.g), read_blue(x.b), c.a);
}"""),), tables=_channel_tables, table_names=("master", *CHANNELS)),
    identity=lambda p: all(is_identity(p[k]) for k in ("master", *CHANNELS)),
    description="A master curve, then one for each of red, green and blue",
    tags=("curve", "contrast", "grade"),
))


HUE_CURVES = ("hue_hue", "hue_sat", "hue_lum", "lum_sat", "sat_sat")
PERIODIC = frozenset(("hue_hue", "hue_sat", "hue_lum"))
HUE_RANGE = 180.0  # degrees between the bottom and the top of the hue by hue curve


def _hue_tables(p, ctx=None) -> dict[str, np.ndarray]:
    return {k: curve_lut(p[k], 1024, k in PERIODIC) for k in HUE_CURVES}


def _hold(lut, x):
    return apply_lut(lut, np.clip(x, 0, 1))


def _hue_curves(img, p, ctx):
    x = img[..., :3]
    t = _hue_tables(p)
    h, c, mx = ops.hue_chroma(x)
    y = ops.luma(x)
    w = ops.smoothstep(0, 0.1, c)  # greys have no hue, so ease in over the weakest colours
    shift = (_hold(t["hue_hue"], h) - 0.5) * HUE_RANGE * w
    sat = 1 + (_hold(t["hue_sat"], h) * 2 - 1) * w
    sat = sat * _hold(t["lum_sat"], y) * 2 * _hold(t["sat_sat"], ops.saturation(c, mx)) * 2
    cb, cr = (x[..., 2] - y) / 1.8556, (x[..., 0] - y) / 1.5748
    a = np.deg2rad(shift)
    ca, sa = np.cos(a) * sat, np.sin(a) * sat
    cb, cr = cb * ca - cr * sa, cb * sa + cr * ca
    d = np.stack([1.5748 * cr, (-0.2126 * 1.5748 * cr - 0.0722 * 1.8556 * cb) / 0.7152, 1.8556 * cb], -1)
    gain = 1 + (_hold(t["hue_lum"], h) * 2 - 1) * w
    return ops.with_rgb(img, (y[..., None] + d) * gain[..., None])


register(EffectDef(
    "color.hue_curves", "Hue and saturation curves", "color",
    (ParamDef("hue_hue", "Hue by hue", "curve", FLAT, tooltip="The middle is no change, the ends 90 degrees either way"),
     ParamDef("hue_sat", "Saturation by hue", "curve", FLAT, tooltip="The middle is no change, the bottom grey, the top double"),
     ParamDef("hue_lum", "Brightness by hue", "curve", FLAT, tooltip="The middle is no change, the bottom black, the top double"),
     ParamDef("lum_sat", "Saturation by brightness", "curve", FLAT),
     ParamDef("sat_sat", "Saturation by saturation", "curve", FLAT)),
    cpu=_hue_curves,
    gpu=GpuEffect((GpuPass(wgsl.LUMA + wgsl.SSTEP + wgsl.HUE + "".join(wgsl.lut_reader(t) for t in HUE_CURVES) + """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let s = load(px); let x = s.rgb; let q = hue_chroma(x); let y = luma(x); let w = sstep(0.0, 0.1, q.y);
  let a = radians((read_hue_hue(q.x) - 0.5) * 180.0 * w);
  let sat = (1.0 + (read_hue_sat(q.x) * 2.0 - 1.0) * w) * read_lum_sat(clamp(y, 0.0, 1.0)) * 2.0 * read_sat_sat(saturation(q.y, q.z)) * 2.0;
  let ca = cos(a) * sat; let sa = sin(a) * sat;
  let cb0 = (x.b - y) / 1.8556; let cr0 = (x.r - y) / 1.5748;
  let cb = cb0 * ca - cr0 * sa; let cr = cb0 * sa + cr0 * ca;
  let d = vec3f(1.5748 * cr, (-0.2126 * 1.5748 * cr - 0.0722 * 1.8556 * cb) / 0.7152, 1.8556 * cb);
  return vec4f((y + d) * (1.0 + (read_hue_lum(q.x) * 2.0 - 1.0) * w), s.a);
}"""),), tables=_hue_tables, table_names=HUE_CURVES),
    identity=lambda p: all(is_flat(p[k]) for k in HUE_CURVES),
    description="Change hue, saturation or brightness by the hue, brightness or saturation it starts with",
    tags=("curve", "hue", "secondary", "grade"),
))
