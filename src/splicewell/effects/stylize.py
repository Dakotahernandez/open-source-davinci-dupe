"""Looks: film grain, broken screens, drawing styles and patterns."""

from __future__ import annotations

import math

import numpy as np

from ._lib import (
    centre_param,
    choice,
    colour,
    fbm,
    fl,
    flag,
    hash01,
    integer,
    luma,
    mix,
    pixels,
    premul,
    px,
    samp,
    shader,
    single,
    smoothstep,
    unpremul,
    vnoise,
    with_alpha,
)
from .registry import EffectDef, GpuEffect, register

# --- Film grain ----------------------------------------------------------------------------------


def _grain_noise(x, y, seed, cell):
    """About -1..1, bell shaped, with grains of ``cell`` pixels."""
    a = vnoise(x / cell, y / cell, seed) + vnoise(x / cell * 1.31 + 31.7, y / cell * 1.31 + 11.9, seed + 1)
    fine = hash01(np.floor(x), np.floor(y), seed + 2) + hash01(np.floor(x), np.floor(y), seed + 3)
    k = float(np.clip((cell - 0.8) / 1.2, 0, 1))
    return (a - 1) * 1.55 * k + (fine - 1) * 0.9 * (1 - k)


def _grain_uniforms(p, ctx):
    n = int(ctx.frame // max(int(p["hold"]), 1)) if p["moving"] else 0
    r = np.random.default_rng([ctx.seed & 0xFFFFFFFF, 71, n + 1_000_000])
    return {"sd": int(r.integers(0, 1 << 22)), "cell": max(px(ctx, p["size"]), 0.3)}


def _grain(img, p, ctx):
    x, y = pixels(*img.shape[:2])
    u = _grain_uniforms(p, ctx)
    c = img[..., :3]
    l = np.clip(luma(c), 0, 1)
    k = p["shadows"] * (1 - l) ** 2 + p["mids"] * 2 * l * (1 - l) + p["highlights"] * l**2
    k = k * p["amount"] / 100 * 0.35
    n = _grain_noise(x, y, u["sd"], u["cell"])[..., None]
    if p["color"] > 0:
        own = np.stack([_grain_noise(x, y, u["sd"] + 10 * (i + 1), u["cell"]) for i in range(3)], -1)
        n = mix(n, own, p["color"] / 100)
    return with_alpha(c + n * k[..., None], img[..., 3])


register(EffectDef(
    "stylize.grain", "Film grain", "stylize",
    (fl("amount", "Amount", 25, 0, 100, 0.5, "%"), fl("size", "Grain size", 2.2, 0.5, 20, 0.1, "px"), fl("color", "Colour", 25, 0, 100, 1, "%", tip="0 is grey grain, 100 gives each colour its own"),
     fl("shadows", "In shadows", 0.7, 0, 2, 0.01, "", "Where"), fl("mids", "In midtones", 1, 0, 2, 0.01, "", "Where"), fl("highlights", "In highlights", 0.3, 0, 2, 0.01, "", "Where"),
     flag("moving", "Moving", True, "Movement"), integer("hold", "New grain every", 1, 1, 12, "Movement", "In frames", "frames")),
    cpu=_grain,
    gpu=single("""
fn grain(q: vec2f, seed: f32) -> f32 {
  let k = clamp((p.cell - 0.8) / 1.2, 0.0, 1.0); var n = 0.0;
  if (k > 0.0) { n += (fx_vnoise(q / p.cell, seed) + fx_vnoise(q / p.cell * 1.31 + vec2f(31.7, 11.9), seed + 1.0) - 1.0) * 1.55 * k; }
  if (k < 1.0) { let i = floor(q); n += (fx_hash(i, seed + 2.0) + fx_hash(i, seed + 3.0) - 1.0) * 0.9 * (1.0 - k); }
  return n;
}
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let c = load(px); let q = vec2f(px) + 0.5; let l = clamp(dot(c.rgb, FX_LUMA), 0.0, 1.0);
  let k = (p.shadows * (1.0 - l) * (1.0 - l) + p.mids * 2.0 * l * (1.0 - l) + p.highlights * l * l) * p.amount / 100.0 * 0.35;
  var n = vec3f(grain(q, p.sd));
  if (p.color > 0.0) { n = mix(n, vec3f(grain(q, p.sd + 10.0), grain(q, p.sd + 20.0), grain(q, p.sd + 30.0)), p.color / 100.0); }
  return vec4f(c.rgb + n * k, c.a);
}""", uniforms=_grain_uniforms, uniform_names=("sd", "cell")),
    description="Moving grain that sits mostly in the midtones, like film",
    identity=lambda p: p["amount"] <= 0,
    tags=("noise", "texture", "analog"),
))

# --- Colour split and glitches -------------------------------------------------------------------


def _split_pm(pm, offsets, edge="extend"):
    """Red, green and blue read at three places. Alpha is the most of the three, and stays consistent with them."""
    r, g, b = (samp(pm, *o, edge) for o in offsets)
    a = np.maximum(np.maximum(r[..., 3], g[..., 3]), b[..., 3])
    return np.stack([r[..., 0], g[..., 1], b[..., 2], a], -1)


def _aberration(img, p, ctx):
    h, w = img.shape[:2]
    x, y = pixels(h, w)
    k = px(ctx, p["amount"])
    if p["mode"] == "lens":
        cx, cy = p["center"][0] * w, p["center"][1] * h
        half = math.hypot(w, h) / 2
        dx, dy = (x - cx) / half, (y - cy) / half
        r = np.sqrt(dx * dx + dy * dy)
        dx, dy = dx * r * k, dy * r * k
    else:
        a = math.radians(p["angle"])
        dx, dy = math.cos(a) * k, math.sin(a) * k
    pm, out = premul(img), 0
    for t in (-0.25, 0.25):  # two reads a colour soften the steps
        out = out + _split_pm(pm, [(x - dx * (1 + t), y - dy * (1 + t)), (x - dx * t, y - dy * t), (x + dx * (1 + t), y + dy * (1 + t))])
    return unpremul(np.asarray(out / 2, np.float32))


register(EffectDef(
    "stylize.aberration", "Colour fringes", "stylize",
    (fl("amount", "Amount", 8, 0, 200, 0.5, "px"), choice("mode", "Kind", "lens", (("lens", "Lens, from the middle out"), ("shift", "Shift sideways"))),
     fl("angle", "Angle", 0, -180, 180, 1, "deg", tip="For a sideways shift"), centre_param()),
    cpu=_aberration,
    gpu=single("""
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let n = ctx.size; let q = uv * n; let k = p.amount * ctx.scale; var d = vec2f(cos(radians(p.angle)), sin(radians(p.angle))) * k;
  if (p.mode < 0.5) { let v = (q - p.center * n) / (length(n) * 0.5); d = v * length(v) * k; }
  var s = vec4f(0.0);
  for (var i = 0; i < 2; i++) {
    let t = f32(i) * 0.5 - 0.25;
    let r = fx_at(q - d * (1.0 + t), n, 0.0); let g = fx_at(q - d * t, n, 0.0); let b = fx_at(q + d * (1.0 + t), n, 0.0);
    s += vec4f(r.r, g.g, b.b, max(max(r.a, g.a), b.a));
  }
  return fx_un(s * 0.5);
}"""),
    description="Splits red and blue apart as a cheap or wide lens does",
    identity=lambda p: p["amount"] <= 0,
    tags=("chromatic aberration", "rgb split", "3d glasses"),
))


def _glitch_uniforms(p, ctx):
    tick = int(ctx.time * p["speed"]) if p["speed"] > 0 else 0
    r = np.random.default_rng([ctx.seed & 0xFFFFFFFF, 83, tick + 1000])
    return {"sd": int(r.integers(0, 1 << 22)), "on": float(r.random() < p["often"] / 100), "roll": float((r.random() - 0.5) * 0.3 * (r.random() < 0.15))}


def _glitch(img, p, ctx):
    u = _glitch_uniforms(p, ctx)
    if not u["on"]:
        return img.copy()
    h, w = img.shape[:2]
    x, y = pixels(h, w)
    k, s, bh = p["amount"] / 100, u["sd"], max(px(ctx, p["blocks"]), 1.0)
    row = np.floor(y / bh)
    wide = np.floor(y / (bh * 3.7) + 0.3)
    slip = (hash01(row, 0, s) - 0.5) * (hash01(row, 1, s) > 1 - 0.35 * k) + (hash01(wide, 2, s) - 0.5) * 0.6 * (hash01(wide, 3, s) > 1 - 0.3 * k)
    slip = slip * k * w * 0.35 + (hash01(np.floor(y), 4, s) - 0.5) * k * px(ctx, 6)
    cell = np.floor(x / (bh * 2.4))
    broken = hash01(cell + 50, row, s) > 1 - 0.05 * k
    sx = x + slip + np.where(broken, (hash01(cell, row + 90, s) - 0.5) * w * 0.4 * k, 0)
    sy = y + u["roll"] * h * k + np.where(broken, (hash01(cell, row + 170, s) - 0.5) * h * 0.2 * k, 0)
    split = px(ctx, p["split"]) * k * (0.4 + 1.2 * hash01(wide, 5, s))
    out = unpremul(_split_pm(premul(img), [(sx - split, sy), (sx, sy), (sx + split, sy)], "tile"))
    line = (hash01(np.floor(y / max(px(ctx, 2), 1)), 6, s) - 0.5) * 0.18 * k
    c = out[..., :3] + line[..., None]
    lit = hash01(cell + 9, row + 33, s) > 1 - 0.02 * k
    return with_alpha(np.where(lit[..., None], c[..., [1, 2, 0]] * 1.3, c), out[..., 3])


register(EffectDef(
    "stylize.glitch", "Glitch", "stylize",
    (fl("amount", "Amount", 50, 0, 100, 1, "%"), fl("often", "How often", 70, 0, 100, 1, "%", tip="Part of the time that the picture is broken"),
     fl("speed", "Changes per s", 12, 0, 60, 0.5), fl("blocks", "Block height", 40, 2, 400, 1, "px"), fl("split", "Colour split", 14, 0, 200, 0.5, "px")),
    cpu=_glitch,
    gpu=single("""
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  if (p.on < 0.5) { return load(px); }
  let n = ctx.size; let q = uv * n; let k = p.amount / 100.0; let s = p.sd; let bh = max(p.blocks * ctx.scale, 1.0);
  let row = floor(q.y / bh); let wide = floor(q.y / (bh * 3.7) + 0.3);
  var slip = (fx_hash(vec2f(row, 0.0), s) - 0.5) * select(0.0, 1.0, fx_hash(vec2f(row, 1.0), s) > 1.0 - 0.35 * k)
           + (fx_hash(vec2f(wide, 2.0), s) - 0.5) * 0.6 * select(0.0, 1.0, fx_hash(vec2f(wide, 3.0), s) > 1.0 - 0.3 * k);
  slip = slip * k * n.x * 0.35 + (fx_hash(vec2f(floor(q.y), 4.0), s) - 0.5) * k * 6.0 * ctx.scale;
  let cell = floor(q.x / (bh * 2.4)); let broken = fx_hash(vec2f(cell + 50.0, row), s) > 1.0 - 0.05 * k;
  var t = vec2f(q.x + slip, q.y + p.roll * n.y * k);
  if (broken) { t += vec2f((fx_hash(vec2f(cell, row + 90.0), s) - 0.5) * n.x * 0.4, (fx_hash(vec2f(cell, row + 170.0), s) - 0.5) * n.y * 0.2) * k; }
  let d = vec2f(p.split * ctx.scale * k * (0.4 + 1.2 * fx_hash(vec2f(wide, 5.0), s)), 0.0);
  let r = fx_at(t - d, n, 3.0); let g = fx_at(t, n, 3.0); let b = fx_at(t + d, n, 3.0);
  let o = fx_un(vec4f(r.r, g.g, b.b, max(max(r.a, g.a), b.a)));
  var c = o.rgb + (fx_hash(vec2f(floor(q.y / max(2.0 * ctx.scale, 1.0)), 6.0), s) - 0.5) * 0.18 * k;
  if (fx_hash(vec2f(cell + 9.0, row + 33.0), s) > 1.0 - 0.02 * k) { c = c.gbr * 1.3; }
  return vec4f(c, o.a);
}""", uniforms=_glitch_uniforms, uniform_names=("sd", "on", "roll")),
    description="Torn lines, slipping blocks and split colours, as from a damaged signal",
    identity=lambda p: p["amount"] <= 0 or p["often"] <= 0,
    tags=("broken", "digital", "datamosh", "vhs"),
))

# --- Old screen ----------------------------------------------------------------------------------


def _crt(img, p, ctx):
    h, w = img.shape[:2]
    x, y = pixels(h, w)
    u, v = x / w * 2 - 1, y / h * 2 - 1
    b = p["curve"] / 100
    u, v = u * (1 + b * 0.12 * v * v) * (1 + b * 0.02), v * (1 + b * 0.16 * u * u) * (1 + b * 0.02)
    out = _split_pm(premul(img), [((u + o * 0.0016 * p["fringe"] / 50 + 1) / 2 * w, (v + 1) / 2 * h) for o in (-1, 0, 1)], "clear")
    c = unpremul(out)[..., :3]
    l = np.clip(luma(c), 0, 1)
    lines = (v + 1) / 2 * p["lines"] + ctx.time * p["roll"]
    # Bright lines are thicker than dark ones. Too many lines for the picture fade to their average instead of
    # making patterns, so a small preview is as bright as the export.
    fits = smoothstep(1.6, 3.0, np.float32(h / max(p["lines"], 1)))
    beam = 0.5 + 0.5 * fits * np.cos(2 * np.pi * lines)
    c = c * (1 - p["scan"] / 100 * (1 - beam) * (1 - 0.45 * l))[..., None]
    cell = max(3.0, 3 * round(px(ctx, 2)))
    i = np.floor((x % cell) / cell * 3)
    stripe = np.stack([np.where(i == j, 1.0, 1 - p["mask"] / 100 * 0.6) for j in range(3)], -1)
    c = c * stripe * (1 + p["mask"] / 100 * 0.35) * (1 + p["scan"] / 100 * 0.3)
    c = c * (1 - 0.35 * p["vignette"] / 100 * np.clip(u * u + v * v, 0, 2))[..., None]
    edge = np.clip((1 - np.abs(u)) * w / 2, 0, 1) * np.clip((1 - np.abs(v)) * h / 2, 0, 1)
    if p["corner"] == "black":
        return with_alpha(c * (edge * out[..., 3])[..., None], np.ones_like(edge))
    return with_alpha(c, edge * out[..., 3])


register(EffectDef(
    "stylize.crt", "Old screen", "stylize",
    (fl("lines", "Lines", 240, 20, 1080, 1, tip="How many scan lines the screen has"), fl("scan", "Line strength", 55, 0, 100, 1, "%"),
     fl("mask", "Colour stripes", 35, 0, 100, 1, "%"), fl("curve", "Curved glass", 40, 0, 100, 1, "%"), fl("fringe", "Colour fringes", 35, 0, 100, 1, "%"),
     fl("vignette", "Dark corners", 45, 0, 100, 1, "%"), fl("roll", "Rolling lines", 0, -60, 60, 0.5, tip="Lines each second"),
     choice("corner", "Surround", "black", (("black", "Black"), ("clear", "Transparent")))),
    cpu=_crt,
    gpu=single("""
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let n = ctx.size; let b = p.curve / 100.0; var t = uv * 2.0 - 1.0;
  t.x = t.x * (1.0 + b * 0.12 * t.y * t.y) * (1.0 + b * 0.02);
  let u0 = uv.x * 2.0 - 1.0; t.y = t.y * (1.0 + b * 0.16 * u0 * u0) * (1.0 + b * 0.02);
  let d = 0.0016 * p.fringe / 50.0; let m = (t + 1.0) * 0.5 * n; let e = vec2f(d * 0.5 * n.x, 0.0);
  let r = fx_at(m - e, n, 1.0); let g = fx_at(m, n, 1.0); let bl = fx_at(m + e, n, 1.0);
  let o = vec4f(r.r, g.g, bl.b, max(max(r.a, g.a), bl.a)); var c = fx_un(o).rgb;
  let l = clamp(dot(c, FX_LUMA), 0.0, 1.0); let lines = (t.y + 1.0) * 0.5 * p.lines + ctx.time * p.roll;
  let fits = fx_smooth(1.6, 3.0, n.y / max(p.lines, 1.0)); let beam = 0.5 + 0.5 * fits * cos(6.283185307 * fract(lines));
  c *= 1.0 - p.scan / 100.0 * (1.0 - beam) * (1.0 - 0.45 * l);
  let i = floor((vec2f(px).x + 0.5) % p.cell / p.cell * 3.0); let dim = 1.0 - p.mask / 100.0 * 0.6;
  c *= vec3f(select(dim, 1.0, i == 0.0), select(dim, 1.0, i == 1.0), select(dim, 1.0, i == 2.0)) * (1.0 + p.mask / 100.0 * 0.35) * (1.0 + p.scan / 100.0 * 0.3);
  c *= 1.0 - 0.35 * p.vignette / 100.0 * clamp(dot(t, t), 0.0, 2.0);
  let f = clamp((1.0 - abs(t)) * n * 0.5, vec2f(0.0), vec2f(1.0)); let edge = f.x * f.y;
  if (p.corner < 0.5) { return vec4f(c * edge * o.a, 1.0); } return vec4f(c, edge * o.a);
}""", uniforms=lambda p, ctx: {"cell": max(3.0, 3.0 * round(px(ctx, 2)))}, uniform_names=("cell",)),
    description="A picture tube with scan lines, colour stripes and curved glass",
    tags=("crt", "scanlines", "television", "retro", "arcade"),
))

# --- Mosaic --------------------------------------------------------------------------------------
_TAPS = 6


def _pixelate(img, p, ctx):
    h, w = img.shape[:2]
    x, y = pixels(h, w)
    s = max(px(ctx, p["size"]), 1.0)
    if s <= 1:
        return img.copy()
    cx, cy = w / 2, h / 2
    row = np.floor((y - cy) / s + 0.5)
    push = 0.5 * (np.abs(row) % 2) if p["shape"] == "bricks" else 0.0
    bx, by = (np.floor((x - cx) / s + 0.5 - push) + push) * s + cx, row * s + cy
    pm = premul(img)
    out = 0
    # Every pixel of a block reads the same places, so the block comes out flat.
    for j in range(_TAPS):
        for i in range(_TAPS):
            out = out + samp(pm, bx + ((i + 0.5) / _TAPS - 0.5) * s, by + ((j + 0.5) / _TAPS - 0.5) * s, "extend")
    out = unpremul(out / _TAPS**2)
    if p["shape"] == "dots":
        d = np.sqrt((x - bx) ** 2 + (y - by) ** 2)
        out[..., 3] = out[..., 3] * np.clip(s * 0.46 - d + 0.5, 0, 1)
        if p["backing"]:
            a = out[..., 3:]
            out = with_alpha(out[..., :3] * a, img[..., 3])
    return out


register(EffectDef(
    "stylize.pixelate", "Mosaic", "stylize",
    (fl("size", "Block size", 32, 1, 400, 1, "px"), choice("shape", "Shape", "squares", (("squares", "Squares"), ("bricks", "Bricks"), ("dots", "Dots"))),
     flag("backing", "Black backing", True)),
    cpu=_pixelate,
    gpu=GpuEffect((shader("fn effect(uv: vec2f, px: vec2i) -> vec4f { return fx_pm(load(px)); }"), shader(f"""
fn effect(uv: vec2f, px: vec2i) -> vec4f {{
  let n = ctx.size; let q = uv * n; let s = max(p.size * ctx.scale, 1.0); let c = n * 0.5; if (s <= 1.0) {{ return load0(px); }}
  let row = floor((q.y - c.y) / s + 0.5); let push = select(0.0, 0.5 * (abs(row) % 2.0), p.shape > 0.5 && p.shape < 1.5);
  let b = vec2f(floor((q.x - c.x) / s + 0.5 - push) + push, row) * s + c; var o = vec4f(0.0);
  for (var j = 0; j < {_TAPS}; j++) {{ for (var i = 0; i < {_TAPS}; i++) {{ o += fx_pat(b + ((vec2f(f32(i), f32(j)) + 0.5) / {_TAPS}.0 - 0.5) * s, n, 0.0); }} }}
  o = fx_un(o / {_TAPS * _TAPS}.0);
  if (p.shape > 1.5) {{ o.a *= clamp(s * 0.46 - length(q - b) + 0.5, 0.0, 1.0); if (p.backing > 0.5) {{ return vec4f(o.rgb * o.a, load0(px).a); }} }}
  return o;
}}"""))),
    description="Large blocks of colour, for a retro look or to hide a face",
    identity=lambda p: p["size"] <= 1,
    tags=("pixelate", "censor", "blocks", "8-bit"),
))

# --- Drawing styles ------------------------------------------------------------------------------


def _light_dark(img):
    return luma(img) * img[..., 3]


def _slope(l, step):
    """Edge strength of a plane, from a 3x3 look at ``step`` pixels."""
    h, w = l.shape
    x, y = pixels(h, w)
    g = {(i, j): samp(l, x + i * step, y + j * step) for i in (-1, 0, 1) for j in (-1, 0, 1)}
    gx = g[1, -1] + 2 * g[1, 0] + g[1, 1] - g[-1, -1] - 2 * g[-1, 0] - g[-1, 1]
    gy = g[-1, 1] + 2 * g[0, 1] + g[1, 1] - g[-1, -1] - 2 * g[0, -1] - g[1, -1]
    return gx / 4, gy / 4


_SLOPE = """
fn ld(q: vec2f) -> f32 {
  let n = ctx.size; let c = clamp(q - 0.5, vec2f(0.0), n - 1.0); let i = vec2i(floor(c)); let f = c - floor(c);
  let a = load(i); let b = load(i + vec2i(1, 0)); let d = load(i + vec2i(0, 1)); let e = load(i + vec2i(1, 1));
  return mix(mix(dot(a.rgb, FX_LUMA) * a.a, dot(b.rgb, FX_LUMA) * b.a, f.x), mix(dot(d.rgb, FX_LUMA) * d.a, dot(e.rgb, FX_LUMA) * e.a, f.x), f.y);
}
fn slope(q: vec2f, s: f32) -> vec2f {
  let a = ld(q + vec2f(-s, -s)); let b = ld(q + vec2f(0.0, -s)); let c = ld(q + vec2f(s, -s)); let d = ld(q + vec2f(-s, 0.0));
  let e = ld(q + vec2f(s, 0.0)); let f = ld(q + vec2f(-s, s)); let g = ld(q + vec2f(0.0, s)); let h = ld(q + vec2f(s, s));
  return vec2f(c + 2.0 * e + h - a - 2.0 * d - f, f + 2.0 * g + h - a - 2.0 * b - c) * 0.25;
}
"""


def _posterize(img, p, ctx):
    c = img[..., :3]
    n = max(int(p["levels"]) - 1, 1)
    l = luma(c)
    v = l if p["mode"] == "light" else c
    t = np.clip(v, 0, 1) * n
    f = np.floor(t)
    w = max(p["smooth"] / 100, 0.02) / 2
    q = (f + smoothstep(0.5 - w, 0.5 + w, t - f)) / n
    if p["mode"] == "light":
        out = c * (q / np.maximum(l, 0.02))[..., None]
    else:
        out = q
    if p["outline"] > 0:
        gx, gy = _slope(_light_dark(img), max(px(ctx, p["width"]), 0.5))
        e = smoothstep(0.08, 0.3, np.sqrt(gx * gx + gy * gy)) * p["outline"] / 100
        out = out * (1 - e)[..., None]
    return with_alpha(out, img[..., 3])


register(EffectDef(
    "stylize.posterize", "Posterise", "stylize",
    (integer("levels", "Levels", 5, 2, 32), fl("smooth", "Smooth steps", 4, 0, 100, 1, "%"),
     choice("mode", "Steps in", "light", (("light", "Brightness"), ("color", "Each colour"))),
     fl("outline", "Ink outline", 0, 0, 100, 1, "%", "Outline"), fl("width", "Outline width", 1.5, 0.5, 12, 0.1, "px", "Outline")),
    cpu=_posterize,
    gpu=single(_SLOPE + """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let c = load(px); let n = max(floor(p.levels + 0.5) - 1.0, 1.0); let l = dot(c.rgb, FX_LUMA); let light = p.mode < 0.5;
  let t = clamp(select(c.rgb, vec3f(l), light), vec3f(0.0), vec3f(1.0)) * n; let f = floor(t); let w = max(p.smooth / 100.0, 0.02) * 0.5;
  let u = clamp((t - f - 0.5 + w) / (2.0 * w), vec3f(0.0), vec3f(1.0)); let q = (f + u * u * (3.0 - 2.0 * u)) / n;
  var o = select(q, c.rgb * q.x / max(l, 0.02), light);
  if (p.outline > 0.0) { o *= 1.0 - fx_smooth(0.08, 0.3, length(slope(vec2f(px) + 0.5, max(p.width * ctx.scale, 0.5)))) * p.outline / 100.0; }
  return vec4f(o, c.a);
}"""),
    description="Fewer shades, with ink lines if you like, for a printed or cartoon look",
    tags=("cartoon", "comic", "toon", "levels"),
))


def _edges(img, p, ctx):
    gx, gy = _slope(_light_dark(img), max(px(ctx, p["width"]), 0.5))
    e = np.clip((np.sqrt(gx * gx + gy * gy) - p["threshold"]) * p["strength"] * 4, 0, 1)[..., None]
    c = img[..., :3]
    line = np.asarray(p["color"][:3], np.float32)
    if p["style"] == "over":
        out = c * (1 - e) + line * e
    elif p["style"] == "neon":
        out = c / np.maximum(c.max(-1, keepdims=True), 0.15) * e
    else:
        out = np.asarray(p["paper"][:3], np.float32) * (1 - e) + line * e
    return with_alpha(out, img[..., 3])


register(EffectDef(
    "stylize.edges", "Outlines", "stylize",
    (choice("style", "Style", "paper", (("paper", "Lines on paper"), ("over", "Lines on the picture"), ("neon", "Glowing lines on black"))),
     fl("strength", "Strength", 2, 0.1, 10, 0.05), fl("threshold", "Threshold", 0.03, 0, 0.5, 0.005, tip="Raise it to drop faint lines"),
     fl("width", "Width", 2, 0.5, 20, 0.1, "px"), colour("color", "Line colour", (0.08, 0.09, 0.12, 1.0)), colour("paper", "Paper colour", (0.96, 0.94, 0.9, 1.0))),
    cpu=_edges,
    gpu=single(_SLOPE + """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let c = load(px); let e = clamp((length(slope(vec2f(px) + 0.5, max(p.width * ctx.scale, 0.5))) - p.threshold) * p.strength * 4.0, 0.0, 1.0);
  if (p.style > 1.5) { return vec4f(c.rgb / max(max(max(c.r, c.g), c.b), 0.15) * e, c.a); }
  return vec4f(mix(select(p.paper.rgb, c.rgb, p.style > 0.5), p.color.rgb, e), c.a);
}"""),
    description="Finds edges and draws them as lines",
    tags=("find edges", "line art", "neon", "drawing"),
))


def _strokes(x, y, tone, angle, width, wobble):
    """Hatching: lines that get thicker as the tone gets darker, 0 paper to 1 pencil."""
    c, s = math.cos(angle), math.sin(angle)
    d = (x * s + y * c) / width + wobble
    f = np.abs(d - np.floor(d) - 0.5) * 2
    return smoothstep(-0.25, 0.25, tone - f)


def _sketch(img, p, ctx):
    h, w = img.shape[:2]
    x, y = pixels(h, w)
    ld = _light_dark(img)
    gx, gy = _slope(ld, max(px(ctx, 1.6), 0.6))
    seed = 900
    wob = vnoise(x / px(ctx, 60), y / px(ctx, 60), seed) * 0.9
    paper = fbm(x / px(ctx, 5), y / px(ctx, 5), seed + 5, 4)
    line = np.clip((np.sqrt(gx * gx + gy * gy) - 0.03) * p["lines"] / 100 * 7, 0, 1)
    dark = 1 - np.clip(ld + (1 - img[..., 3]), 0, 1)
    size = max(px(ctx, p["size"]), 1.5)
    shade = np.clip(dark * 1.7 - 0.35, 0, 1)
    k = _strokes(x, y, shade, math.radians(35), size, wob) * 0.6
    k = np.maximum(k, _strokes(x, y, np.clip(dark * 2.2 - 1.15, 0, 1), math.radians(-40), size * 1.1, wob) * 0.95)
    k = np.maximum(k * p["shading"] / 100, line)
    k = np.clip(k * (0.55 + 0.9 * paper), 0, 1)[..., None]
    pencil = np.asarray(p["color"][:3], np.float32)
    ink = mix(pencil, img[..., :3] * 0.8, p["keep"] / 100)
    sheet = np.asarray(p["paper"][:3], np.float32) * (0.965 + 0.07 * paper)[..., None]
    return with_alpha(sheet * (1 - k) + ink * k, img[..., 3])


register(EffectDef(
    "stylize.sketch", "Pencil sketch", "stylize",
    (fl("lines", "Outlines", 90, 0, 300, 1, "%"), fl("shading", "Shading", 85, 0, 100, 1, "%"), fl("size", "Stroke spacing", 9, 2, 60, 0.5, "px"),
     fl("keep", "Coloured pencil", 0, 0, 100, 1, "%", tip="Takes the strokes' colour from the picture"),
     colour("color", "Pencil", (0.16, 0.16, 0.2, 1.0)), colour("paper", "Paper", (0.97, 0.955, 0.92, 1.0))),
    cpu=_sketch,
    gpu=single(_SLOPE + """
fn strokes(q: vec2f, tone: f32, a: f32, w: f32, wob: f32) -> f32 {
  let d = (q.x * sin(a) + q.y * cos(a)) / w + wob; return fx_smooth(-0.25, 0.25, tone - abs(d - floor(d) - 0.5) * 2.0);
}
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let c = load(px); let q = vec2f(px) + 0.5; let z = ctx.scale;
  let wob = fx_vnoise(q / (60.0 * z), 900.0) * 0.9; let paper = fx_fbm(q / (5.0 * z), 905.0);
  let line = clamp((length(slope(q, max(1.6 * z, 0.6))) - 0.03) * p.lines / 100.0 * 7.0, 0.0, 1.0);
  let dark = 1.0 - clamp(dot(c.rgb, FX_LUMA) * c.a + (1.0 - c.a), 0.0, 1.0); let w = max(p.size * z, 1.5);
  var k = strokes(q, clamp(dark * 1.7 - 0.35, 0.0, 1.0), radians(35.0), w, wob) * 0.6;
  k = max(k, strokes(q, clamp(dark * 2.2 - 1.15, 0.0, 1.0), radians(-40.0), w * 1.1, wob) * 0.95);
  k = clamp(max(k * p.shading / 100.0, line) * (0.55 + 0.9 * paper), 0.0, 1.0);
  return vec4f(mix(p.paper.rgb * (0.965 + 0.07 * paper), mix(p.color.rgb, c.rgb * 0.8, p.keep / 100.0), k), c.a);
}"""),
    description="Hatched pencil strokes on paper",
    tags=("drawing", "pencil", "paper", "hand drawn"),
))


def _emboss(img, p, ctx):
    a = math.radians(p["angle"])
    d = max(px(ctx, p["depth"]), 0.5)
    x, y = pixels(*img.shape[:2])
    l = _light_dark(img)
    dx, dy = math.cos(a) * d, math.sin(a) * d
    e = (samp(l, x + dx, y + dy) - samp(l, x - dx, y - dy)) * p["amount"] / 100
    out = 0.5 + e[..., None] if p["style"] == "metal" else img[..., :3] + e[..., None]
    return with_alpha(np.repeat(out, 3, -1) if p["style"] == "metal" else out, img[..., 3])


register(EffectDef(
    "stylize.emboss", "Emboss", "stylize",
    (fl("amount", "Amount", 100, 0, 500, 1, "%"), fl("depth", "Depth", 2.5, 0.5, 40, 0.1, "px"), fl("angle", "Light angle", -135, -180, 180, 1, "deg"),
     choice("style", "Style", "metal", (("metal", "Grey relief"), ("over", "On the picture")))),
    cpu=_emboss,
    gpu=single(_SLOPE + """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let c = load(px); let q = vec2f(px) + 0.5; let a = radians(p.angle); let d = vec2f(cos(a), sin(a)) * max(p.depth * ctx.scale, 0.5);
  let e = (ld(q + d) - ld(q - d)) * p.amount / 100.0; return vec4f(select(c.rgb, vec3f(0.5), p.style < 0.5) + e, c.a);
}"""),
    description="Looks as if the picture were pressed into metal or paper",
    tags=("relief", "engrave"),
))

_SCREENS = ((15.0, 0), (75.0, 1), (0.0, 2), (45.0, 3))  # angle of each ink


def _halftone(img, p, ctx):
    h, w = img.shape[:2]
    x, y = pixels(h, w)
    s = max(px(ctx, p["size"]), 2.0)
    soft = max(0.06, 0.9 / s)
    pm = premul(img)
    base = math.radians(p["angle"])

    def dots(angle, ink):
        c, n = math.cos(angle), math.sin(angle)
        u, v = ((x - w / 2) * c + (y - h / 2) * n) / s, (-(x - w / 2) * n + (y - h / 2) * c) / s
        u, v = u + 0.0137, v + 0.0211  # keeps cell edges off the middles of pixels
        cu, cv = np.floor(u) + 0.5, np.floor(v) + 0.5
        fu, fv = u - cu, v - cv
        cu, cv = cu - 0.0137, cv - 0.0211
        px_, py_ = (cu * c - cv * n) * s + w / 2, (cu * n + cv * c) * s + h / 2
        t = 0
        for ox, oy in ((-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)):
            t = t + samp(pm, px_ + ox * s, py_ + oy * s)
        tone = np.clip(ink(unpremul(t / 4)), 0, 1)
        if p["shape"] == "lines":
            d, r = np.abs(fv), tone * 0.5
        else:
            d, r = np.sqrt(fu * fu + fv * fv), np.sqrt(tone) * 0.56 + 0.2 * tone**3
        return smoothstep(-soft, soft, r - d) * smoothstep(0, 0.03, tone)

    paper = np.asarray(p["paper"][:3], np.float32)
    if p["mode"] == "mono":
        k = dots(base + math.radians(45), lambda c: 1 - luma(c))[..., None]
        out = paper * (1 - k) + np.asarray(p["ink"][:3], np.float32) * k
    else:
        out = np.broadcast_to(paper, (h, w, 3))
        for angle, i in _SCREENS:
            def ink(c, i=i):
                k = (1 - np.clip(c[..., :3], 0, 1).max(-1)) ** 2  # black ink only where it is really dark
                return k if i == 3 else (1 - np.clip(c[..., i], 0, 1) - k) / np.maximum(1 - k, 0.05)
            m = dots(base + math.radians(angle), ink)[..., None]
            out = out * (1 - m * np.array([(0.95, 0.12, 0.02), (0.05, 0.92, 0.35), (0.0, 0.06, 0.95), (0.9, 0.9, 0.88)][i], np.float32))
    return with_alpha(out, img[..., 3])


register(EffectDef(
    "stylize.halftone", "Halftone print", "stylize",
    (fl("size", "Dot spacing", 14, 2, 120, 0.5, "px"), choice("mode", "Inks", "color", (("color", "Four colours"), ("mono", "One ink"))),
     choice("shape", "Shape", "dots", (("dots", "Dots"), ("lines", "Lines"))), fl("angle", "Angle", 0, -180, 180, 1, "deg"),
     colour("ink", "Ink", (0.08, 0.08, 0.12, 1.0), "Paper and ink", "For one ink"), colour("paper", "Paper", (0.98, 0.96, 0.91, 1.0), "Paper and ink")),
    cpu=_halftone,
    gpu=single("""
fn ink(c: vec3f, i: i32) -> f32 {
  if (i == 4) { return 1.0 - dot(c, FX_LUMA); }
  let v = clamp(c, vec3f(0.0), vec3f(1.0)); let j = 1.0 - max(max(v.r, v.g), v.b); let k = j * j; if (i == 3) { return k; }
  return (1.0 - v[i] - k) / max(1.0 - k, 0.05);
}
fn dots(q: vec2f, a: f32, i: i32) -> f32 {
  let s = max(p.size * ctx.scale, 2.0); let n = ctx.size; let c = cos(a); let d = sin(a); let m = q - n * 0.5; let soft = max(0.06, 0.9 / s);
  let u = vec2f(m.x * c + m.y * d, -m.x * d + m.y * c) / s; let o0 = vec2f(0.0137, 0.0211); let g = floor(u + o0) + 0.5 - o0; let f = u - g;
  let at = vec2f(g.x * c - g.y * d, g.x * d + g.y * c) * s + n * 0.5; let o = 0.25 * s;
  let t = fx_un((fx_at(at + vec2f(-o, -o), n, 0.0) + fx_at(at + vec2f(o, -o), n, 0.0) + fx_at(at + vec2f(-o, o), n, 0.0) + fx_at(at + vec2f(o, o), n, 0.0)) * 0.25);
  let tone = clamp(ink(t.rgb, i), 0.0, 1.0);
  let e = select(sqrt(tone) * 0.56 + 0.2 * tone * tone * tone - length(f), tone * 0.5 - abs(f.y), p.shape > 0.5);
  return fx_smooth(-soft, soft, e) * fx_smooth(0.0, 0.03, tone);
}
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let q = vec2f(px) + 0.5; let b = radians(p.angle); let a = load(px).a;
  if (p.mode > 0.5) { return vec4f(mix(p.paper.rgb, p.ink.rgb, dots(q, b + radians(45.0), 4)), a); }
  var o = p.paper.rgb;
  o *= 1.0 - dots(q, b + radians(15.0), 0) * vec3f(0.95, 0.12, 0.02); o *= 1.0 - dots(q, b + radians(75.0), 1) * vec3f(0.05, 0.92, 0.35);
  o *= 1.0 - dots(q, b, 2) * vec3f(0.0, 0.06, 0.95); o *= 1.0 - dots(q, b + radians(45.0), 3) * vec3f(0.9, 0.9, 0.88);
  return vec4f(o, a);
}"""),
    description="Printed dots in four inks or one",
    tags=("comic", "newspaper", "print", "dots", "pop art"),
))
