"""Keyers and matte tools: make parts of a picture see-through."""

from __future__ import annotations

import math

import numpy as np

from ._lib import (
    LUMA,
    choice,
    colour,
    fl,
    flag,
    gauss,
    gauss_names,
    gauss_passes,
    gauss_uniforms,
    integer,
    luma,
    mix,
    premul,
    px,
    shader,
    smoothstep,
    with_alpha,
)
from ._matte import REFINE_PARAMS, refine, refine_gpu
from .registry import EffectDef, register

_VIEW = choice("view", "Show", "result", (("result", "Result"), ("matte", "Matte in black and white")), "Output",
               "Look at the matte to spot holes and leftovers")
_VIEW_WGSL = "if (p.view > 0.5) { return vec4f(vec3f(a), 1.0); }"


def _show(rgb, a, p):
    if p["view"] == "matte":
        return with_alpha(np.repeat(a[..., None], 3, -1), np.ones_like(a))
    return with_alpha(rgb, a)


# --- Green and blue screen -----------------------------------------------------------------------
# How much more of the screen's main channel a pixel has than of the other two tells how much screen
# shows through it. That is linear in the mix, so soft edges, smoke and hair come out right.

def _screen(p):
    s = np.asarray(p["color"][:3], np.float32)
    k = 2 if s[2] > s[1] else 1
    other = [i for i in range(3) if i != k]
    return s, k, other, max(float(s[k] - max(s[other[0]], s[other[1]])), 0.05)


def _through(img, p):
    s, k, other, spread = _screen(p)
    main = img[..., k]
    d = main - np.maximum(img[..., other[0]], img[..., other[1]])
    flat = d / spread
    lit = d / np.maximum(main, 0.02) * (max(float(s[k]), 0.05) / spread)
    return np.clip(mix(flat, lit, p["uneven"]) * p["strength"], 0, 1)


def _edge_sigma(p, ctx):
    return max(px(ctx, p["reach"]), 0) / 2


def _solve(img, t, p, ctx):
    """How much screen is in each pixel, given the subject's own colour nearby.

    A warm or dark subject hides some of the screen's channel, so ``t`` alone finds too little screen in
    its soft edges. The subject's colour is an average of close pixels with the least screen in them.
    Then each pixel is split into so much subject, however shaded, and so much screen.
    """
    sigma = _edge_sigma(p, ctx)
    if sigma <= 0.05:
        return t
    s, k, other, spread = _screen(p)
    c = img[..., :3]
    d = c[..., k] - np.maximum(c[..., other[0]], c[..., other[1]])
    w = (np.exp(np.clip((0.12 * spread - d) / 0.04, 0, 8)) * (d < 0.12 * spread)).astype(np.float32)
    near = gauss(with_alpha(c * w[..., None], w), sigma)
    f = near[..., :3] / np.maximum(near[..., 3:], 1e-6)
    ff, fs, ss = (f * f).sum(-1), (f * s).sum(-1), float((s * s).sum())
    cf, cs = (c * f).sum(-1), (c * s).sum(-1)
    det = np.maximum(ff * ss - fs * fs, 1e-4)
    x, y = (ss * cf - fs * cs) / det, (ff * cs - fs * cf) / det
    miss = c - x[..., None] * f - y[..., None] * s
    trust = np.exp(-(miss * miss).sum(-1) / 0.0016) * smoothstep(0.0005, 0.02, near[..., 3]) * (x > -0.05)
    y = (y - 0.05) / 0.95  # a little slack, so that the subject's own shades leave no holes
    share = np.maximum(y, 0) / np.maximum(np.maximum(x, 0) + np.maximum(y, 0), 0.05)
    return mix(t, np.clip(mix(y, share, p["uneven"]) * p["strength"], 0, 1), trust).astype(np.float32)


def _chroma(img, p, ctx):
    s, k, other, _ = _screen(p)
    t = _solve(img, _through(img, p), p, ctx)
    m = np.clip((1 - t - p["black"]) / max(p["white"] - p["black"], 0.01), 0, 1)
    a = refine(m, p, ctx) * img[..., 3]
    c = img[..., :3]
    cut = (t * p["edge_color"])[..., None]
    rgb = np.clip((c - cut * s) / np.maximum(1 - cut, 0.03), np.minimum(c, 0), np.maximum(c, 1))
    lim = np.maximum(rgb[..., other[0]], rgb[..., other[1]])
    extra = np.maximum(rgb[..., k] - lim, 0) * p["spill"]
    rgb[..., k] -= extra
    rgb = rgb + (extra * LUMA[k] * p["spill_light"])[..., None]
    return _show(rgb, a, p)


_CHROMA_WGSL = """
fn split(c: vec3f) -> vec2f { if (p.blue > 0.5) { return vec2f(c.b, max(c.r, c.g)); } return vec2f(c.g, max(c.r, c.b)); }
fn through(c: vec3f) -> f32 {
  let v = split(c); let d = v.x - v.y;
  return clamp(mix(d / p.spread, d / max(v.x, 0.02) * p.lit, p.uneven) * p.strength, 0.0, 1.0);
}
fn start(t: f32) -> vec4f { let m = clamp((1.0 - t - p.black) / max(p.white - p.black, 0.01), 0.0, 1.0); return vec4f(m, m, 0.0, t); }
"""
_CHROMA_NEAR = _CHROMA_WGSL + """
fn src(px: vec2i) -> vec4f {
  let c = load(px).rgb; let v = split(c);
  let w = select(0.0, exp(clamp((0.12 * p.spread + v.y - v.x) / 0.04, 0.0, 8.0)), v.x - v.y < 0.12 * p.spread);
  return vec4f(c * w, w);
}
"""
_CHROMA_SOLVE = _CHROMA_WGSL + """
fn fin(near: vec4f, uv: vec2f, px: vec2i) -> vec4f {
  let c = load0(px).rgb; let t = through(c); let s = p.color.rgb;
  let f = near.rgb / max(near.a, 1e-6);
  let ff = dot(f, f); let fs = dot(f, s); let ss = dot(s, s); let cf = dot(c, f); let cs = dot(c, s);
  let det = max(ff * ss - fs * fs, 1e-4);
  let x = (ss * cf - fs * cs) / det; let y0 = (ff * cs - fs * cf) / det; let y = (y0 - 0.05) / 0.95;
  let miss = c - x * f - y0 * s;
  let trust = exp(-dot(miss, miss) / 0.0016) * fx_smooth(0.0005, 0.02, near.a) * select(0.0, 1.0, x > -0.05);
  let share = max(y, 0.0) / max(max(x, 0.0) + max(y, 0.0), 0.05);
  return start(mix(t, clamp(mix(y, share, p.uneven) * p.strength, 0.0, 1.0), trust));
}
"""


def _chroma_start(p, ctx):
    s = _edge_sigma(p, ctx)
    if s <= 0.05:
        return (shader(_CHROMA_WGSL + "fn effect(uv: vec2f, px: vec2i) -> vec4f { return start(through(load(px).rgb)); }"),)
    return gauss_passes(s, s, ctx, _CHROMA_NEAR, _CHROMA_SOLVE, "n")


def _chroma_uniforms(p, ctx):
    s, k, _, spread = _screen(p)
    e = _edge_sigma(p, ctx)
    return {"blue": float(k == 2), "spread": spread, "lit": max(float(s[k]), 0.05) / spread, **gauss_uniforms(e, e, ctx, prefix="n")}


register(EffectDef(
    "key.chroma", "Green and blue screen", "key",
    (colour("color", "Screen colour", (0.1, 0.65, 0.2, 1.0), "Screen", "Pick it from an evenly lit part of the screen, near the subject"),
     fl("strength", "Strength", 1, 0.3, 3, 0.01, "", "Screen", "Raise it when parts of the screen stay visible"),
     fl("uneven", "Uneven light", 0, 0, 1, 0.01, "", "Screen", "Helps when the screen has shadows. Lower it if dark parts of the subject fade"),
     fl("black", "Clean the screen", 0.05, 0, 0.9, 0.005, "", "Matte", "Makes faint leftovers of the screen fully clear"),
     fl("white", "Fill the subject", 0.97, 0.05, 1, 0.005, "", "Matte", "Lower it to close holes in the subject"),
     fl("reach", "Soft edge width", 24, 0, 150, 1, "px", "Edge", "How wide soft edges and hair are. The subject's colour just inside is used to work out how see-through they are"),
     *REFINE_PARAMS,
     fl("edge_color", "Remove screen from edges", 1, 0, 1, 0.01, "", "Colour", "Takes the screen colour out of soft and see-through parts"),
     fl("spill", "Spill suppression", 0.9, 0, 1, 0.01, "", "Colour", "Takes the screen's reflected light off the subject"),
     fl("spill_light", "Keep brightness", 0.5, 0, 1, 0.01, "", "Colour", "Puts back light lost when spill is removed"),
     _VIEW),
    cpu=_chroma,
    gpu=refine_gpu("", _CHROMA_WGSL + """
fn fin(m: f32, t: f32, px: vec2i) -> vec4f {
  let c = load0(px); let a = m * c.a; """ + _VIEW_WGSL + """
  let cut = t * p.edge_color;
  var o = clamp((c.rgb - cut * p.color.rgb) / max(1.0 - cut, 0.03), min(c.rgb, vec3f(0.0)), max(c.rgb, vec3f(1.0)));
  let v = split(o); let extra = max(v.x - v.y, 0.0) * p.spill;
  let main = select(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), p.blue > 0.5);
  o = o - main * extra + extra * dot(FX_LUMA, main) * p.spill_light;
  return vec4f(o, a);
}
""", _chroma_uniforms, ("blue", "spread", "lit", *gauss_names("n")), _chroma_start),
    description="Removes a green or blue screen, with soft edges and spill handled",
    tags=("chroma key", "green screen", "blue screen", "keyer"),
))

# --- Brightness, any colour, difference from a clean frame ----------------------------------------


def _band(v, p):
    return smoothstep(p["low"] - p["low_soft"], p["low"] + 1e-4, v) * (1 - smoothstep(p["high"] - 1e-4, p["high"] + p["high_soft"], v))


def _luma_key(img, p, ctx):
    m = _band(luma(img), p)
    m = refine(1 - m if p["invert"] else m, p, ctx)
    return _show(img[..., :3], m * img[..., 3], p)


_KEEP_RGB = "fn fin(m: f32, k: f32, px: vec2i) -> vec4f { let c = load0(px); let a = m * c.a; " + _VIEW_WGSL + " return vec4f(c.rgb, a); }\n"

register(EffectDef(
    "key.luma", "Brightness key", "key",
    (fl("low", "Keep from", 0.2, 0, 1, 0.005, "", "Range", "Darker than this becomes see-through"),
     fl("low_soft", "Dark softness", 0.1, 0, 1, 0.005, "", "Range"),
     fl("high", "Keep up to", 1, 0, 1, 0.005, "", "Range", "Brighter than this becomes see-through"),
     fl("high_soft", "Bright softness", 0.1, 0, 1, 0.005, "", "Range"),
     flag("invert", "Invert", False, "Range"), *REFINE_PARAMS, _VIEW),
    cpu=_luma_key,
    gpu=refine_gpu("""
fn matte(px: vec2i) -> f32 {
  let v = dot(load(px).rgb, FX_LUMA);
  let m = fx_smooth(p.low - p.low_soft, p.low + 1e-4, v) * (1.0 - fx_smooth(p.high - 1e-4, p.high + p.high_soft, v));
  return select(m, 1.0 - m, p.invert > 0.5);
}
""", _KEEP_RGB),
    description="Makes dark or bright parts see-through, for smoke, fire or text on black",
    tags=("luma key", "black", "white"),
))


def _color_key(img, p, ctx):
    s = np.asarray(p["color"][:3], np.float32)
    d = img[..., :3] - s
    dl = luma(d)
    dc = d - dl[..., None]
    dist = np.sqrt((dc * dc).sum(-1) + (dl * p["brightness"]) ** 2)
    m = smoothstep(p["tolerance"], p["tolerance"] + p["softness"] + 1e-4, dist)
    m = refine(1 - m if p["invert"] else m, p, ctx)
    return _show(img[..., :3], m * img[..., 3], p)


register(EffectDef(
    "key.color", "Colour key", "key",
    (colour("color", "Colour to remove", (0.9, 0.1, 0.1, 1.0), "Range"),
     fl("tolerance", "Tolerance", 0.2, 0, 1.5, 0.005, "", "Range", "How far from the colour still counts"),
     fl("softness", "Softness", 0.1, 0, 1, 0.005, "", "Range"),
     fl("brightness", "Brightness matters", 0.4, 0, 1, 0.01, "", "Range", "At 0 only hue and saturation are compared"),
     flag("invert", "Keep only this colour", False, "Range"), *REFINE_PARAMS, _VIEW),
    cpu=_color_key,
    gpu=refine_gpu("""
fn matte(px: vec2i) -> f32 {
  let d = load(px).rgb - p.color.rgb; let l = dot(d, FX_LUMA); let c = d - l;
  let m = fx_smooth(p.tolerance, p.tolerance + p.softness + 1e-4, sqrt(dot(c, c) + l * l * p.brightness * p.brightness));
  return select(m, 1.0 - m, p.invert > 0.5);
}
""", _KEEP_RGB),
    description="Makes one colour see-through, whatever it is",
    tags=("remove colour",),
))


def _difference(img, p, ctx):
    ref = ctx.source_at(int(p["frame"]) - int(ctx.frame)) if ctx.source_at else img
    if ref is None or ref.shape != img.shape:
        ref = img
    d = np.abs(img[..., :3] - ref[..., :3]).max(-1)
    m = refine(smoothstep(p["tolerance"], p["tolerance"] + p["softness"] + 1e-4, d), p, ctx)
    return _show(img[..., :3], m * img[..., 3], p)


register(EffectDef(
    "key.difference", "Difference key", "key",
    (integer("frame", "Clean frame", 0, 0, 100000, "Compare", "A frame of this clip, counted from its start, that shows the empty scene"),
     fl("tolerance", "Tolerance", 0.08, 0, 1, 0.005, "", "Compare", "Changes smaller than this are treated as the empty scene"),
     fl("softness", "Softness", 0.08, 0, 1, 0.005, "", "Compare"), *REFINE_PARAMS, _VIEW),
    cpu=_difference, temporal=True,
    description="Keeps what differs from an empty frame of the same locked-off shot",
    tags=("clean plate",),
))

# --- Matte tools ---------------------------------------------------------------------------------


def _fill_outward(img, where, reach):
    """Give pixels that a grown matte uncovers the colour of the nearest visible ones."""
    y, x = np.nonzero(where)
    if not len(x):
        return img
    pm = premul(img)
    total = pm[y, x] * 1e-3
    for ring in range(1, 5):
        for i in range(12):
            a = (i + ring * 0.5) * math.pi / 6
            r = reach * ring / 2.8 + 1
            v = pm[np.clip(np.floor(y + 0.5 + math.sin(a) * r).astype(int), 0, img.shape[0] - 1),
                   np.clip(np.floor(x + 0.5 + math.cos(a) * r).astype(int), 0, img.shape[1] - 1)]
            total = total + v / ring**4
    out = img.copy()
    out[y, x, :3] = np.where(total[:, 3:] > 1e-6, total[:, :3] / np.maximum(total[:, 3:], 1e-6), img[y, x, :3])
    return out


def _matte_tools(img, p, ctx):
    a = refine(img[..., 3], p, ctx)
    a = np.clip((a - p["black"]) / max(p["white"] - p["black"], 0.01), 0, 1)
    if p["grow"] > 0:
        img = _fill_outward(img, a > img[..., 3] + 0.01, px(ctx, p["grow"]))
    return _show(img[..., :3], (1 - a if p["invert"] else a).astype(np.float32), p)


register(EffectDef(
    "key.matte", "Matte tools", "key",
    (*REFINE_PARAMS, fl("black", "Black level", 0, 0, 0.95, 0.005, "", "Levels", "Clears faint parts"),
     fl("white", "White level", 1, 0.05, 1, 0.005, "", "Levels", "Fills nearly solid parts"),
     flag("invert", "Invert", False, "Levels"), _VIEW),
    cpu=_matte_tools,
    gpu=refine_gpu("fn matte(px: vec2i) -> f32 { return load(px).a; }\n", """
fn fill(px: vec2i) -> vec3f {
  let c = load0(px); var t = fx_pm(c) * 1e-3; let reach = p.grow * ctx.scale;
  for (var ring = 1; ring < 5; ring++) {
    let k = f32(ring); let r = reach * k / 2.8 + 1.0;
    for (var i = 0; i < 12; i++) {
      let a = (f32(i) + k * 0.5) * 0.5235987756;
      t += fx_pm(load0(vec2i(floor(vec2f(px) + 0.5 + vec2f(cos(a), sin(a)) * r)))) / (k * k * k * k);
    }
  }
  if (t.a > 1e-6) { return t.rgb / t.a; } return c.rgb;
}
fn fin(m: f32, k: f32, px: vec2i) -> vec4f {
  var a = clamp((m - p.black) / max(p.white - p.black, 0.01), 0.0, 1.0); a = select(a, 1.0 - a, p.invert > 0.5);
  """ + _VIEW_WGSL + """
  let c = load0(px); if (p.grow > 0.0 && select(a, 1.0 - a, p.invert > 0.5) > c.a + 0.01) { return vec4f(fill(px), a); }
  return vec4f(c.rgb, a);
}
"""),
    description="Shrinks, grows, softens or inverts a clip's transparency",
    identity=lambda p: p["grow"] == 0 and p["feather"] == 0 and p["black"] == 0 and p["white"] == 1 and not p["invert"] and p["view"] == "result",
    tags=("alpha", "erode", "dilate", "feather", "choke"),
))
