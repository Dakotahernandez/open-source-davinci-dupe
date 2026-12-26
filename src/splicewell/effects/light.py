"""Light: glow, rays, flares, leaks, vignette and film halation."""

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
    frame_seed,
    gauss,
    gauss_gpu,
    halve,
    hash01,
    integer,
    luma,
    mix,
    pixels,
    px,
    samp,
    shader,
    single,
    smoothstep,
    with_alpha,
)
from .registry import EffectDef, GpuEffect, register

_ONLY = flag("only", "Show the light alone", False, tip="Shows what is added, on black, to help you set it up")


def _bright(img, p):
    c = np.maximum(img[..., :3], 0)
    k = smoothstep(p["threshold"], p["threshold"] + p["knee"] + 1e-3, c.max(-1)) * img[..., 3]
    return (c * k[..., None]).astype(np.float32)


_BRIGHT = """
fn bright(c0: vec4f) -> vec3f {
  let c = max(c0.rgb, vec3f(0.0)); return c * fx_smooth(p.threshold, p.threshold + p.knee + 1e-3, max(max(c.r, c.g), c.b)) * c0.a;
}
"""


def _add_light(img, light, mode):
    c = img[..., :3]
    out = c + light if mode == "add" else c + light * np.clip(1 - c, 0, 1)
    # Light also shows where the picture is see-through.
    a = np.maximum(img[..., 3], np.clip(light.max(-1), 0, 1))
    pm = out * img[..., 3:4] + light * (1 - img[..., 3:4])
    return with_alpha(np.where(a[..., None] > 1e-5, pm / np.maximum(a, 1e-5)[..., None], 0), a)


_ADD = """
fn add_light(c: vec4f, light: vec3f, add: bool) -> vec4f {
  let o = select(c.rgb + light * clamp(1.0 - c.rgb, vec3f(0.0), vec3f(1.0)), c.rgb + light, add);
  let a = max(c.a, clamp(max(max(light.r, light.g), light.b), 0.0, 1.0));
  if (a <= 1e-5) { return vec4f(0.0); } return vec4f((o * c.a + light * (1.0 - c.a)) / a, a);
}
"""
_BLEND = choice("mode", "Blend", "screen", (("screen", "Gentle"), ("add", "Strong")), "", "Gentle never washes out bright parts")
_THRESHOLD = (fl("threshold", "Threshold", 0.6, 0, 1, 0.005, "", "Source", "Only parts brighter than this give off light"),
              fl("knee", "Threshold softness", 0.3, 0, 1, 0.005, "", "Source"))


def _black(light):
    return with_alpha(light, np.ones(light.shape[:2], np.float32))


# --- Glow ----------------------------------------------------------------------------------------


def _glow(img, p, ctx):
    b = gauss(with_alpha(_bright(img, p), img[..., 3]), *_glow_sigma(p, ctx), "mirror")[..., :3]
    b = b * (1 + b) * np.asarray(p["tint"][:3], np.float32) * p["intensity"]
    return _black(b) if p["only"] else _add_light(img, b, p["mode"])


def _glow_sigma(p, ctx):
    s = max(px(ctx, p["radius"]), 0.1) / 2
    k = p["stretch"] / 100
    return s * (1 + max(k, 0) * 4), s * (1 + max(-k, 0) * 4)


register(EffectDef(
    "light.glow", "Glow", "light",
    (fl("intensity", "Intensity", 1, 0, 5, 0.01), fl("radius", "Radius", 60, 1, 500, 1, "px"),
     fl("stretch", "Stretch", 0, -100, 100, 1, "%", tip="Above zero widens the glow sideways, below zero up and down"),
     *_THRESHOLD, colour("tint", "Tint", (1.0, 0.95, 0.88, 1.0)), _BLEND, _ONLY),
    cpu=_glow,
    gpu=gauss_gpu(_glow_sigma, lambda p: "mirror", src=_BRIGHT + "fn src(px: vec2i) -> vec4f { let c = load(px); return vec4f(bright(c), c.a); }\n", fin=_ADD + """
fn fin(b0: vec4f, uv: vec2f, px: vec2i) -> vec4f {
  let b = b0.rgb * (1.0 + b0.rgb) * p.tint.rgb * p.intensity; if (p.only > 0.5) { return vec4f(b, 1.0); } return add_light(load0(px), b, p.mode > 0.5);
}
"""),
    description="Bright parts spill soft light over what is around them",
    identity=lambda p: p["intensity"] <= 0 and not p["only"],
    tags=("bloom", "dreamy", "neon"),
))

# --- Halation ------------------------------------------------------------------------------------


def _hal_sigma(p, ctx):
    return (max(px(ctx, p["radius"]), 0.1) / 2,) * 2


def _halation(img, p, ctx):
    m = smoothstep(p["threshold"], p["threshold"] + 0.25, luma(img)) * img[..., 3]
    b = gauss(m.astype(np.float32), *_hal_sigma(p, ctx), "mirror")
    ring = np.maximum(b - 0.35 * m, 0) * p["amount"] / 100
    light = ring[..., None] * np.asarray(p["color"][:3], np.float32)
    return _black(light) if p["only"] else _add_light(img, light, "screen")


register(EffectDef(
    "light.halation", "Film halation", "light",
    (fl("amount", "Amount", 80, 0, 300, 1, "%"), fl("radius", "Radius", 28, 1, 200, 0.5, "px"),
     fl("threshold", "Threshold", 0.65, 0, 1, 0.005, tip="Only parts brighter than this get a halo"),
     colour("color", "Halo colour", (1.0, 0.28, 0.08, 1.0)), _ONLY),
    cpu=_halation,
    gpu=gauss_gpu(_hal_sigma, lambda p: "mirror", src="""
fn mask(c: vec4f) -> f32 { return fx_smooth(p.threshold, p.threshold + 0.25, dot(c.rgb, FX_LUMA)) * c.a; }
fn src(px: vec2i) -> vec4f { return vec4f(mask(load(px)), 0.0, 0.0, 1.0); }
""", fin=_ADD + """
fn mask(c: vec4f) -> f32 { return fx_smooth(p.threshold, p.threshold + 0.25, dot(c.rgb, FX_LUMA)) * c.a; }
fn fin(b: vec4f, uv: vec2f, px: vec2i) -> vec4f {
  let c = load0(px); let light = max(b.r - 0.35 * mask(c), 0.0) * p.amount / 100.0 * p.color.rgb;
  if (p.only > 0.5) { return vec4f(light, 1.0); } return add_light(c, light, false);
}
"""),
    description="The warm red halo that film shows around strong highlights",
    identity=lambda p: p["amount"] <= 0 and not p["only"],
    tags=("film", "analog", "red glow"),
))

# --- Light rays ----------------------------------------------------------------------------------

_R1, _R2 = 10, 36


def _rays(img, p, ctx):
    full_h, full_w = img.shape[:2]
    b = halve(with_alpha(_bright(img, p), img[..., 3]))
    h, w = b.shape[:2]
    x, y = pixels(h, w)
    cx, cy = p["center"][0] * w, p["center"][1] * h
    reach = p["length"] / 100
    for n, span, fade in ((_R1, 1 / _R2, 0.0), (_R2, 1.0, p["fade"] * 4)):
        out, total = 0, 0.0
        for i in range(n):
            t = (i + 0.5) / n
            k = 1 - reach * t * span
            g = math.exp(-fade * t)
            out = out + samp(b, cx + (x - cx) * k, cy + (y - cy) * k, "clear") * g
            total += g
        b = out / total
    x, y = pixels(full_h, full_w)
    light = samp(b, x * w / full_w, y * h / full_h)[..., :3] * np.asarray(p["tint"][:3], np.float32) * p["intensity"]
    return _black(light) if p["only"] else _add_light(img, light, p["mode"])


def _ray_pass(n: int, span: str, fade: str):
    return shader(f"""
fn effect(uv: vec2f, px: vec2i) -> vec4f {{
  var s = vec4f(0.0); var t = 0.0; let c = p.center * ctx.tex; let q = uv * ctx.tex;
  for (var i = 0; i < {n}; i++) {{
    let u = (f32(i) + 0.5) / {n}.0; let g = exp(-{fade} * u);
    s += fx_pat(c + (q - c) * (1.0 - p.length / 100.0 * u * {span}), ctx.tex, 1.0) * g; t += g;
  }}
  return s / t;
}}""", 0.5)


register(EffectDef(
    "light.rays", "Light rays", "light",
    (fl("intensity", "Intensity", 2, 0, 10, 0.05), centre_param("Light position", (0.7, 0.2)),
     fl("length", "Length", 70, 1, 100, 1, "%"), fl("fade", "Fade", 0.4, 0, 1, 0.01, tip="How quickly rays die away"),
     *_THRESHOLD, colour("tint", "Tint", (1.0, 0.92, 0.78, 1.0)), _BLEND, _ONLY),
    cpu=_rays,
    gpu=GpuEffect((
        shader(_BRIGHT + """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let i = vec2i(round(uv * ctx.size)); var s = vec4f(0.0);
  for (var j = 0; j < 4; j++) { let c = load(i - vec2i(j & 1, j >> 1)); s += vec4f(bright(c), c.a); }
  return s * 0.25;
}""", 0.5),
        _ray_pass(_R1, f"{1 / _R2}", "0.0"), _ray_pass(_R2, "1.0", "p.fade * 4.0"),
        shader(_ADD + """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let b = samp(uv).rgb * p.tint.rgb * p.intensity; if (p.only > 0.5) { return vec4f(b, 1.0); } return add_light(load0(px), b, p.mode > 0.5);
}"""))),
    description="Beams that stream from a light through what is in front of it",
    identity=lambda p: p["intensity"] <= 0 and not p["only"],
    tags=("god rays", "sun", "volumetric", "beams"),
))

# --- Lens flare ----------------------------------------------------------------------------------
# Our own arrangement of ghosts: place along the line through the middle, radius, colour, edge brightness.
_GHOSTS = np.array([
    (0.35, 0.030, 1.0, 0.75, 0.40, 0.2), (0.62, 0.055, 0.45, 0.85, 1.0, 0.5), (0.80, 0.018, 1.0, 0.95, 0.80, 0.0),
    (1.18, 0.080, 0.30, 0.55, 1.0, 0.8), (1.45, 0.040, 0.55, 1.0, 0.70, 0.3), (1.72, 0.120, 1.0, 0.45, 0.35, 0.9),
    (1.95, 0.050, 0.75, 0.60, 1.0, 0.4), (-0.35, 0.065, 1.0, 0.80, 0.55, 0.7), (2.35, 0.190, 0.40, 0.70, 1.0, 1.0),
], np.float32)


def _flare_light(p, ctx):
    h, w = ctx.height, ctx.width
    x, y = pixels(h, w)
    lx, ly = p["center"][0] * w, p["center"][1] * h
    dx, dy = (x - lx) / h, (y - ly) / h
    s = max(p["size"], 0.01)
    r = np.sqrt(dx * dx + dy * dy) / s
    a = np.arctan2(dy, dx) + math.radians(p["turn"])
    tint = np.asarray(p["tint"][:3], np.float32)
    core = np.exp(-r * 16) * 1.6 + np.exp(-r * 4.2) * 0.42
    beams = (0.5 + 0.5 * np.cos(a * 6)) ** 24 * 0.9 + (0.5 + 0.5 * np.cos(a * 14 + 1.3)) ** 6 * 0.25 * (0.6 + 0.4 * np.cos(a * 5 + 0.7))
    light = ((core + beams * np.exp(-r * 5.5) * p["rays"])[..., None]) * tint
    halo = np.stack([np.exp(-(((r - 0.42 - 0.02 * i) / 0.03) ** 2)) for i in (1, 0, -1)], -1) * (0.55 + 0.45 * np.cos(a * 3 + 1))[..., None]
    light = light + halo * 0.16 * p["ring"]
    streak = np.exp(-np.abs(dy) / s * 90) * np.exp(-np.abs(dx) / s * 2.2) * p["streak"]
    light = light + streak[..., None] * (0.35, 0.6, 1.0)
    mx, my = (0.5 - p["center"][0]) * w / h, 0.5 - p["center"][1]
    for at, size, cr, cg, cb, rim in _GHOSTS:
        d = np.sqrt((dx - mx * at) ** 2 + (dy - my * at) ** 2) / (size * s * 1.4)
        disc = (1 - smoothstep(0.9, 1.0, d)) * (0.35 + rim * 0.65 * smoothstep(0.3, 1.0, d))
        light = light + disc[..., None] * (np.array((cr, cg, cb)) * 0.17 * p["ghosts"])
    return (light * p["intensity"]).astype(np.float32)


def _flare(img, p, ctx):
    light = _flare_light(p, ctx)
    return _black(light) if p["only"] else _add_light(img, light, "screen")


register(EffectDef(
    "light.flare", "Lens flare", "light",
    (centre_param("Light position", (0.7, 0.3)), fl("intensity", "Intensity", 1, 0, 3, 0.01), fl("size", "Size", 1, 0.1, 4, 0.01),
     colour("tint", "Light colour", (1.0, 0.86, 0.66, 1.0)),
     fl("rays", "Star rays", 1, 0, 2, 0.01, "", "Parts"), fl("turn", "Turn rays", 10, -180, 180, 1, "deg", "Parts"),
     fl("ring", "Ring", 1, 0, 2, 0.01, "", "Parts"), fl("ghosts", "Reflections", 1, 0, 3, 0.01, "", "Parts", "The discs across the picture from the light"),
     fl("streak", "Wide streak", 0.5, 0, 3, 0.01, "", "Parts"), _ONLY),
    cpu=_flare,
    gpu=GpuEffect((shader(_ADD + """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let d = (uv - p.center) * ctx.size / ctx.size.y; let s = max(p.size, 0.01); let r = length(d) / s;
  let a = atan2(d.y, d.x) + radians(p.turn);
  let core = exp(-r * 16.0) * 1.6 + exp(-r * 4.2) * 0.42;
  let beams = pow(0.5 + 0.5 * cos(a * 6.0), 24.0) * 0.9 + pow(0.5 + 0.5 * cos(a * 14.0 + 1.3), 6.0) * 0.25 * (0.6 + 0.4 * cos(a * 5.0 + 0.7));
  var light = (core + beams * exp(-r * 5.5) * p.rays) * p.tint.rgb;
  let q = (vec3f(r) - vec3f(0.44, 0.42, 0.40)) / 0.03;
  light += exp(-q * q) * (0.55 + 0.45 * cos(a * 3.0 + 1.0)) * 0.16 * p.ring;
  light += exp(-abs(d.y) / s * 90.0) * exp(-abs(d.x) / s * 2.2) * p.streak * vec3f(0.35, 0.6, 1.0);
  let m = (vec2f(0.5) - p.center) * ctx.size / ctx.size.y;
  for (var i = 0; i < 9; i++) {
    let j = i * 6; let e = length(d - m * tab_ghosts(j)) / (tab_ghosts(j + 1) * s * 1.4);
    let disc = (1.0 - fx_smooth(0.9, 1.0, e)) * (0.35 + tab_ghosts(j + 5) * 0.65 * fx_smooth(0.3, 1.0, e));
    light += disc * vec3f(tab_ghosts(j + 2), tab_ghosts(j + 3), tab_ghosts(j + 4)) * 0.17 * p.ghosts;
  }
  light *= p.intensity; if (p.only > 0.5) { return vec4f(light, 1.0); } return add_light(load(px), light, false);
}"""),), tables=lambda p, ctx: {"ghosts": _GHOSTS.ravel()}, table_names=("ghosts",)),
    description="A bright light shining into the lens, with rays, a ring and reflections",
    identity=lambda p: p["intensity"] <= 0 and not p["only"],
    tags=("sun", "anamorphic", "ghosts"),
))

# --- Light leak ----------------------------------------------------------------------------------


def leak(u, v, t, seed: int):
    """Drifting warm light along the sides, 0..1. ``u, v`` run 0..1 across the picture."""
    n = fbm(u * 1.3 + t * 0.35, v * 0.9 - t * 0.12, seed, 4)
    m = fbm(u * 2.1 - t * 0.2 + 5, v * 1.7 + 3, seed + 90, 4)
    side = np.abs(u - 0.5) * 2
    return np.clip(smoothstep(0.42, 0.85, n * 0.75 + side * 0.32) * 1.25 * (0.55 + 0.9 * m), 0, 1)


LEAK_WGSL = """
fn leak(u: vec2f, t: f32, seed: f32) -> f32 {
  let n = fx_fbm(vec2f(u.x * 1.3 + t * 0.35, u.y * 0.9 - t * 0.12), seed); let m = fx_fbm(vec2f(u.x * 2.1 - t * 0.2 + 5.0, u.y * 1.7 + 3.0), seed + 90.0);
  return clamp(fx_smooth(0.42, 0.85, n * 0.75 + abs(u.x - 0.5) * 0.64) * 1.25 * (0.55 + 0.9 * m), 0.0, 1.0);
}
"""


def _leak(img, p, ctx):
    x, y = pixels(ctx.height, ctx.width)
    k = leak(x / ctx.width / p["size"] + 0.5 - 0.5 / p["size"], y / ctx.height / p["size"], ctx.time * p["speed"], _leak_seed(p, ctx)["sd"])[..., None]
    c1, c2 = (np.asarray(p[c][:3], np.float32) for c in ("color", "color2"))
    light = (k * mix(c1, c2, np.clip(k * 1.6 - 0.6, 0, 1)) * p["intensity"]).astype(np.float32)
    return _black(light) if p["only"] else _add_light(img, light, "screen")


def _leak_seed(p, ctx):
    return {"sd": (int(p["variation"]) * 1013) % 8000000 + 7}


register(EffectDef(
    "light.leak", "Light leak", "light",
    (fl("intensity", "Intensity", 0.9, 0, 3, 0.01), colour("color", "Outer colour", (1.0, 0.22, 0.05, 1.0)), colour("color2", "Inner colour", (1.0, 0.75, 0.35, 1.0)),
     fl("size", "Size", 1, 0.3, 4, 0.01), fl("speed", "Speed", 1, 0, 5, 0.01), integer("variation", "Variation", 1, 0, 1000), _ONLY),
    cpu=_leak,
    gpu=single(_ADD + LEAK_WGSL + """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let k = leak(vec2f(uv.x / p.size + 0.5 - 0.5 / p.size, uv.y / p.size), ctx.time * p.speed, p.sd);
  let light = k * mix(p.color.rgb, p.color2.rgb, clamp(k * 1.6 - 0.6, 0.0, 1.0)) * p.intensity;
  if (p.only > 0.5) { return vec4f(light, 1.0); } return add_light(load(px), light, false);
}""", uniforms=_leak_seed, uniform_names=("sd",)),
    description="Warm light that drifts over the picture, as if it seeped into an old camera",
    identity=lambda p: p["intensity"] <= 0 and not p["only"],
    tags=("film", "retro", "burn"),
))

# --- Vignette ------------------------------------------------------------------------------------


def _vignette(img, p, ctx):
    h, w = img.shape[:2]
    x, y = pixels(h, w)
    round_x = mix(1.0, w / h, p["roundness"] / 100) if w >= h else 1.0
    round_y = mix(1.0, h / w, p["roundness"] / 100) if h > w else 1.0
    dx, dy = (x / w - p["center"][0]) * 2 * round_x, (y / h - p["center"][1]) * 2 * round_y
    r = np.sqrt(dx * dx + dy * dy)
    k = smoothstep(p["size"] - p["softness"] / 2, p["size"] + p["softness"] / 2 + 1e-3, r)[..., None]
    n = _vignette_grain(p, ctx, x, y)[..., None]
    k = np.clip(k + n, 0, 1) * abs(p["amount"]) / 100
    c = img[..., :3]
    if p["amount"] >= 0:
        out = c * (1 - k) + np.asarray(p["color"][:3], np.float32) * k
    else:
        out = c + np.clip(1 - c, 0, 1) * k
    return with_alpha(out, img[..., 3])


def _vignette_grain(p, ctx, x, y):
    return (hash01(x, y, frame_seed(ctx, 60)) - 0.5) / 255  # keeps the slow ramp from showing steps


register(EffectDef(
    "light.vignette", "Vignette", "light",
    (fl("amount", "Amount", 45, -100, 100, 1, "%", tip="Above zero darkens the corners, below zero lightens them"),
     fl("size", "Size", 1.05, 0, 2, 0.01), fl("softness", "Softness", 1, 0, 2, 0.01),
     fl("roundness", "Roundness", 0, 0, 100, 1, "%", tip="At 0 it follows the shape of the frame, at 100 it is a circle"),
     centre_param(), colour("color", "Colour", (0.0, 0.0, 0.0, 1.0))),
    cpu=_vignette,
    gpu=single("""
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let c = load(px); let s = ctx.size;
  let round = vec2f(select(1.0, mix(1.0, s.x / s.y, p.roundness / 100.0), s.x >= s.y), select(1.0, mix(1.0, s.y / s.x, p.roundness / 100.0), s.y > s.x));
  let r = length((uv - p.center) * 2.0 * round);
  let k = clamp(fx_smooth(p.size - p.softness / 2.0, p.size + p.softness / 2.0 + 1e-3, r) + (fx_hash(vec2f(px), p.sd) - 0.5) / 255.0, 0.0, 1.0) * abs(p.amount) / 100.0;
  if (p.amount >= 0.0) { return vec4f(mix(c.rgb, p.color.rgb, k), c.a); }
  return vec4f(c.rgb + clamp(1.0 - c.rgb, vec3f(0.0), vec3f(1.0)) * k, c.a);
}""", uniforms=lambda p, ctx: {"sd": frame_seed(ctx, 60)}, uniform_names=("sd",)),
    description="Darkens or lightens the corners to draw the eye in",
    identity=lambda p: p["amount"] == 0,
    tags=("corners", "edges", "falloff"),
))
