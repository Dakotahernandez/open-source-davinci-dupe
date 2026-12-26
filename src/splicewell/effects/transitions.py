"""Transitions. Progress 0 is exactly the first picture and progress 1 exactly the second.

Values that depend on progress alone, such as eased positions and speeds, are worked out in Python and
handed to both versions, so they can't drift apart.
"""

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
    gauss,
    gauss_gpu,
    hash01,
    integer,
    mix,
    pixels,
    premul,
    px,
    samp,
    shader,
    smoothstep,
    unpremul,
    with_alpha,
)
from .registry import EffectDef, GpuEffect, register

_EASES = (("smooth", "Smooth"), ("linear", "Steady"), ("sharp", "Fast in the middle"), ("out", "Quick start, soft landing"))


def _ease_param(default="smooth"):
    return choice("ease", "Movement", default, _EASES, "Movement")


def ease(kind: str, t: float) -> float:
    if kind == "linear":
        return t
    if kind == "sharp":
        return 16 * t**5 if t < 0.5 else 1 - (-2 * t + 2) ** 5 / 2
    if kind == "out":
        return 1 - (1 - t) ** 3
    return t * t * (3 - 2 * t)


def _speed(kind: str, t: float) -> float:
    """How far the eased position moves for a whole progress, at ``t``."""
    e = 1e-3
    a, b = max(t - e, 0), min(t + e, 1)
    return (ease(kind, b) - ease(kind, a)) / (b - a)


_WGSL = """
fn fx_at_b(q0: vec2f, n: vec2f, edge: f32) -> vec4f {
  let q = fx_fold(q0, n, edge); let k = fx_cover(q, n, edge); if (k <= 0.0) { return vec4f(0.0); } let c = clamp(q - 0.5, vec2f(0.0), n - 1.0); let i = vec2i(floor(c)); let f = c - floor(c);
  let top = mix(fx_pm(load_b(i)), fx_pm(load_b(i + vec2i(1, 0))), f.x);
  let bot = mix(fx_pm(load_b(i + vec2i(0, 1))), fx_pm(load_b(i + vec2i(1, 1))), f.x);
  return mix(top, bot, f.y) * k;
}
fn fx_over(top: vec4f, under: vec4f) -> vec4f { return top + under * (1.0 - top.a); }
"""


def _over(top, under):
    return top + under * (1 - top[..., 3:])


def transition(eid, name, params, run, code="", *, passes=None, uniforms=None, names=(), **kw):
    """``run(a, b, p, ctx, t)`` and ``fn run(q: vec2f, n: vec2f, t: f32) -> vec4f`` give straight pictures.

    With ``passes`` (bodies of the same kind, giving pm pictures), only the last one is made straight.
    """

    def cpu(a, b, p, ctx):
        t = float(ctx.progress)
        if t <= 0:
            return a.copy()
        if t >= 1:
            return b.copy()
        return np.asarray(run(a, b, p, ctx, t), np.float32)

    codes = passes or (code,)
    ready = tuple(shader(_WGSL + c + f"""
fn effect(uv: vec2f, px: vec2i) -> vec4f {{
  if (ctx.progress <= 0.0) {{ return load0(px); }} if (ctx.progress >= 1.0) {{ return load_b(px); }}
  return {"fx_un" if passes and i == len(codes) - 1 else ""}(run(uv * ctx.size, ctx.size, ctx.progress));
}}""") for i, c in enumerate(codes))
    return register(EffectDef(eid, name, "transition", tuple(params), cpu=cpu, gpu=GpuEffect(ready, uniforms=uniforms, uniform_names=tuple(names)), **kw))


def _mixed(a, b, m):
    """Straight pictures blended by ``m``, a number or an (h, w) array."""
    m = m[..., None] if np.ndim(m) else m
    return unpremul(np.asarray(premul(a) * (1 - m) + premul(b) * m, np.float32))


# --- Fades ---------------------------------------------------------------------------------------


def _dip(a, b, p, ctx, t):
    hold = p["hold"] / 100
    k = smoothstep(0, 0.5 - hold / 2, t) if t < 0.5 else 1 - smoothstep(0.5 + hold / 2, 1, t)
    src = a if t < 0.5 else b
    c = np.empty_like(a)
    c[...] = p["color"]
    return _mixed(src, c, float(k))


transition("transition.dip", "Dip to colour", (
    colour("color", "Colour", (0.0, 0.0, 0.0, 1.0)), fl("hold", "Hold", 0, 0, 80, 1, "%", tip="How long the colour stays in full")), _dip, """
fn run(q: vec2f, n: vec2f, t: f32) -> vec4f {
  let px = vec2i(q); let h = p.hold / 200.0; let k = select(1.0 - fx_smooth(0.5 + h, 1.0, t), fx_smooth(0.0, 0.5 - h, t), t < 0.5);
  return fx_un(mix(fx_pm(select(load_b(px), load(px), t < 0.5)), fx_pm(p.color), k));
}""", description="Fades to a colour and out of it again", tags=("fade", "black", "white", "flash"))


def _additive(a, b, p, ctx, t):
    ka, kb = min(1.0, 2 * (1 - t)), min(1.0, 2 * t)
    k = p["strength"] / 100
    ka, kb = mix(1 - t, ka, k), mix(t, kb, k)
    pa, pb = premul(a), premul(b)
    al = np.clip(pa[..., 3] * ka + pb[..., 3] * kb, 0, 1)
    pm = with_alpha(pa[..., :3] * ka + pb[..., :3] * kb, al)
    return unpremul(pm)


transition("transition.additive", "Additive dissolve", (fl("strength", "Brightness", 70, 0, 100, 1, "%"),), _additive, """
fn run(q: vec2f, n: vec2f, t: f32) -> vec4f {
  let px = vec2i(q); let k = p.strength / 100.0; let s = fx_pm(load(px)) * mix(1.0 - t, min(1.0, 2.0 - 2.0 * t), k) + fx_pm(load_b(px)) * mix(t, min(1.0, 2.0 * t), k);
  return fx_un(vec4f(s.rgb, clamp(s.a, 0.0, 1.0)));
}""", description="Both pictures at once, brighter in the middle, like a double exposure", tags=("film", "glow"))


def _blur_sigma(p, ctx):
    t = min(max(ctx.progress, 0), 1)
    return (max(px(ctx, p["radius"]) / 2 * math.sin(math.pi * t) ** 1.5, 0.0),) * 2


register(EffectDef(
    "transition.blur", "Blur dissolve", "transition", (fl("radius", "Blur", 80, 0, 400, 1, "px"),),
    cpu=lambda a, b, p, ctx: a.copy() if ctx.progress <= 0 else b.copy() if ctx.progress >= 1 else unpremul(
        gauss(premul(a) * np.float32(1 - _soft(ctx.progress)) + premul(b) * np.float32(_soft(ctx.progress)), *_blur_sigma(p, ctx), "mirror")),
    gpu=gauss_gpu(_blur_sigma, lambda p: "mirror",
                  src="fn src(px: vec2i) -> vec4f { return mix(fx_pm(load(px)), fx_pm(load_b(px)), fx_smooth(0.2, 0.8, ctx.progress)); }\n",
                  fin="fn fin(b: vec4f, uv: vec2f, px: vec2i) -> vec4f { if (ctx.progress <= 0.0) { return load0(px); } if (ctx.progress >= 1.0) { return load_b(px); } return fx_un(b); }\n"),
    description="Goes out of focus, changes picture and comes back into focus", tags=("defocus", "soft", "dreamy")))


def _soft(t):
    return float(smoothstep(0.2, 0.8, t))


# --- Wipes ---------------------------------------------------------------------------------------
# A wipe is a field of numbers in pixels. An edge travels from its lowest to its highest value, and
# whatever it has passed shows the second picture.

_WIPE_TAIL = (fl("softness", "Softness", 4, 0, 1000, 1, "px", "Edge"), fl("line", "Line width", 0, 0, 200, 0.5, "px", "Edge"),
              colour("line_color", "Line colour", (1.0, 1.0, 1.0, 1.0), "Edge"))


def wipe(eid, name, params, field, code, *, softness=4, uniforms=None, names=(), **kw):
    """``field(x, y, p, ctx, u) -> (values, low, high)``. ``u`` is what ``uniforms`` gave.

    ``code`` is the body of fn field(q: vec2f, n: vec2f) -> vec3f, giving the same three.
    """
    tail = (fl("softness", "Softness", softness, 0, 1000, 1, "px", "Edge", "Width of the blend along the edge"), *_WIPE_TAIL[1:])

    def run(a, b, p, ctx, t):
        h, w = a.shape[:2]
        x, y = pixels(h, w)
        f, lo, hi = field(x, y, p, ctx, uniforms(p, ctx) if uniforms else {})
        s, line = max(px(ctx, p["softness"]), 1.0), px(ctx, p["line"])
        pad = s / 2 + line / 2
        d = lo - pad + (hi - lo + 2 * pad) * t - f
        m = np.clip(d / s + 0.5, 0, 1)
        out = premul(a) * (1 - m)[..., None] + premul(b) * m[..., None]
        if line > 0:
            k = np.clip((line / 2 - np.abs(d)) / min(s, line) + 0.5, 0, 1)[..., None] * p["line_color"][3]
            out = out * (1 - k) + np.array((*p["line_color"][:3], 1), np.float32) * k
        return unpremul(np.asarray(out, np.float32))

    return transition(eid, name, (*params, *tail), run, f"""
fn field(q: vec2f, n: vec2f) -> vec3f {{ {code} }}
fn run(q: vec2f, n: vec2f, t: f32) -> vec4f {{
  let px = vec2i(q); let f = field(q, n); let s = max(p.softness * ctx.scale, 1.0); let line = p.line * ctx.scale; let pad = s * 0.5 + line * 0.5;
  let d = f.y - pad + (f.z - f.y + 2.0 * pad) * t - f.x; let m = clamp(d / s + 0.5, 0.0, 1.0);
  var o = mix(fx_pm(load(px)), fx_pm(load_b(px)), m);
  if (line > 0.0) {{ let k = clamp((line * 0.5 - abs(d)) / min(s, line) + 0.5, 0.0, 1.0) * p.line_color.a; o = mix(o, vec4f(p.line_color.rgb, 1.0), k); }}
  return fx_un(o);
}}""", uniforms=uniforms, names=names, **kw)


def _linear(x, y, p, ctx, u):
    a = math.radians(p["angle"])
    c, s = math.cos(a), math.sin(a)
    r = (abs(c) * ctx.width + abs(s) * ctx.height) / 2
    return (x - ctx.width / 2) * c + (y - ctx.height / 2) * s, -r, r


_LINEAR = "let a = radians(p.angle); let v = vec2f(cos(a), sin(a)); let r = dot(abs(v), n) * 0.5; return vec3f(dot(q - n * 0.5, v), -r, r);"
wipe("transition.wipe", "Wipe", (fl("angle", "Angle", 0, -180, 180, 1, "deg", tip="0 moves to the right, 90 down"),), _linear, _LINEAR,
     description="A straight edge crosses the picture", tags=("linear", "edge"))


def _clock(x, y, p, ctx, u):
    dx, dy = x - p["center"][0] * ctx.width, y - p["center"][1] * ctx.height
    a = (np.arctan2(dx, -dy) - math.radians(p["start"])) / (2 * math.pi)
    a = a - np.floor(a)
    if p["reverse"]:
        a = 1 - a
    if p["hands"] > 1:
        a = a * int(p["hands"])
        a = a - np.floor(a)
    return a * ctx.height * 2, 0, ctx.height * 2


wipe("transition.clock", "Clock wipe", (
    fl("start", "Start angle", 0, -180, 180, 1, "deg"), flag("reverse", "Anticlockwise"), integer("hands", "Hands", 1, 1, 12, tip="Several hands open like a fan"), centre_param()), _clock, """
let d = q - p.center * n; var a = (atan2(d.x, -d.y) - radians(p.start)) / 6.283185307; a = a - floor(a); if (p.reverse > 0.5) { a = 1.0 - a; }
if (p.hands > 1.5) { a = a * floor(p.hands + 0.5); a = a - floor(a); } return vec3f(a * n.y * 2.0, 0.0, n.y * 2.0);""",
     description="Turns around a point like the hand of a clock", tags=("radial", "sweep", "fan"))


def _iris(x, y, p, ctx, u):
    cx, cy = p["center"][0] * ctx.width, p["center"][1] * ctx.height

    def dist(dx, dy):
        dx, dy = np.abs(dx), np.abs(dy)
        if p["shape"] == "circle":
            return np.sqrt(dx * dx + dy * dy)
        if p["shape"] == "oval":
            return np.sqrt((dx * ctx.height / ctx.width) ** 2 + dy * dy)
        if p["shape"] == "diamond":
            return (dx + dy) * 0.70710678
        return np.maximum(dx * ctx.height / ctx.width, dy)

    top = float(max(dist(np.float64(ex - cx), np.float64(ey - cy)) for ex in (0, ctx.width) for ey in (0, ctx.height)))
    d = dist(x - cx, y - cy)
    return (top - d, 0, top) if p["close"] else (d, 0, top)


wipe("transition.iris", "Iris", (
    choice("shape", "Shape", "circle", (("circle", "Circle"), ("oval", "Oval"), ("diamond", "Diamond"), ("box", "Rectangle"))),
    flag("close", "Close inwards", tip="The first picture shrinks away, instead of the second one growing"), centre_param()), _iris, """
let c = p.center * n; let top = max(max(dist(-c, n), dist(n - c, n)), max(dist(vec2f(-c.x, n.y - c.y), n), dist(vec2f(n.x - c.x, -c.y), n)));
let d = dist(q - c, n); return vec3f(select(d, top - d, p.close > 0.5), 0.0, top); }
fn dist(v: vec2f, n: vec2f) -> f32 {
  let d = abs(v); let k = n.y / n.x; if (p.shape < 0.5) { return length(d); } if (p.shape < 1.5) { return length(vec2f(d.x * k, d.y)); }
  if (p.shape < 2.5) { return (d.x + d.y) * 0.70710678; } return max(d.x * k, d.y);""",
     description="A shape opens or closes around a point", tags=("circle", "round", "silent film"))


def _barn(x, y, p, ctx, u):
    f, _, r = _linear(x, y, p, ctx, u)
    f = np.abs(f)
    return (r - f, 0, r) if p["close"] else (f, 0, r)


wipe("transition.barn", "Barn doors", (fl("angle", "Angle", 0, -180, 180, 1, "deg", tip="0 opens sideways, 90 up and down"), flag("close", "Close instead of open")), _barn,
     "let a = radians(p.angle); let v = vec2f(cos(a), sin(a)); let r = dot(abs(v), n) * 0.5; let f = abs(dot(q - n * 0.5, v)); return vec3f(select(f, r - f, p.close > 0.5), 0.0, r);",
     description="Two edges part from the middle", tags=("doors", "split"))


def _blinds(x, y, p, ctx, u):
    f, lo, hi = _linear(x, y, p, ctx, u)
    size = (hi - lo) / int(p["count"])
    k = (f - lo) / size
    return (k - np.floor(k)) * size, 0, size


wipe("transition.blinds", "Blinds", (integer("count", "Slats", 10, 1, 100), fl("angle", "Angle", 90, -180, 180, 1, "deg")), _blinds,
     "let a = radians(p.angle); let v = vec2f(cos(a), sin(a)); let r = dot(abs(v), n) * 0.5; let s = 2.0 * r / floor(p.count + 0.5); let k = (dot(q - n * 0.5, v) + r) / s; return vec3f((k - floor(k)) * s, 0.0, s);",
     softness=2, description="Slats turn from one picture to the other", tags=("venetian", "stripes"))


def _checker(x, y, p, ctx, u):
    s = ctx.width / int(p["columns"])
    cx, cy = np.floor(x / s), np.floor(y / s)
    odd = (cx + cy) % 2
    return ((x / s - cx) + odd) * s, 0, 2 * s


wipe("transition.checker", "Checkerboard", (integer("columns", "Columns", 12, 1, 80),), _checker,
     "let s = n.x / floor(p.columns + 0.5); let c = floor(q / s); return vec3f((q.x / s - c.x + (c.x + c.y) % 2.0) * s, 0.0, 2.0 * s);",
     softness=2, description="Squares fill in, first one colour of the board and then the other", tags=("squares", "board"))


def _blocks(x, y, p, ctx, u):
    s = ctx.width / int(p["columns"])
    cx, cy = np.floor(x / s), np.floor(y / s)
    k = p["direction"] / 100
    v = hash01(cx, cy, u["sd"]) * (1 - k) + k * np.clip((cx + 0.5) * s / ctx.width, 0, 1)
    return v * ctx.height, 0, ctx.height


wipe("transition.blocks", "Random blocks", (
    integer("columns", "Columns", 20, 1, 200), fl("direction", "Left to right", 30, 0, 100, 1, "%", tip="At 0 blocks change anywhere, at 100 in order"), integer("variation", "Variation", 1, 0, 1000)), _blocks, """
let s = n.x / floor(p.columns + 0.5); let c = floor(q / s); let k = p.direction / 100.0;
return vec3f((fx_hash(c, p.sd) * (1.0 - k) + k * clamp((c.x + 0.5) * s / n.x, 0.0, 1.0)) * n.y, 0.0, n.y);""", softness=60,
     uniforms=lambda p, ctx: {"sd": float(p["variation"]) + 300}, names=("sd",), description="Blocks change over one by one", tags=("mosaic", "tiles", "squares"))

_PATTERNS = (("clouds", "Clouds"), ("ink", "Ink"), ("spiral", "Spiral"), ("burst", "Burst"), ("waves", "Waves"), ("scratches", "Brush strokes"))


def _pattern(x, y, p, ctx, u):
    h = ctx.height
    dx, dy = (x - ctx.width / 2) / h, (y - h / 2) / h
    z, sd = p["size"], int(u["sd"])
    r = np.sqrt(dx * dx + dy * dy)
    far = math.hypot(ctx.width / h, 1) / 2
    kind = p["pattern"]
    if kind == "clouds":
        v = (fbm(dx * 3 / z + 9, dy * 3 / z + 9, sd) - 0.2) / 0.6
    elif kind == "ink":
        v = r / far * 0.72 + (fbm(dx * 5 / z + 9, dy * 5 / z + 9, sd) - 0.3) * 0.75
    elif kind == "spiral":
        k = np.arctan2(dy, dx) / (2 * np.pi) + r * 4 / z
        v = (k - np.floor(k)) * 0.45 + r / far * 0.55
    elif kind == "burst":
        a = np.arctan2(dy, dx)
        v = r / far * 0.6 + (0.5 + 0.5 * np.cos(a * np.floor(14 / z + 0.5))) * 0.4
    elif kind == "waves":
        v = (dx / far + 1) / 2 * 0.8 + (0.5 + 0.5 * np.sin(dy * 14 / z + np.sin(dx * 5) * 1.5)) * 0.2
    else:
        v = (dx / far + 1) / 2 * 0.55 + (fbm(dx * 1.2 / z + 9, dy * 26 / z + 9, sd) - 0.2) / 0.6 * 0.45
    v = np.clip(v, 0, 1)
    return (1 - v if p["reverse"] else v) * h, 0, h


wipe("transition.pattern", "Pattern wipe", (
    choice("pattern", "Pattern", "clouds", _PATTERNS), fl("size", "Pattern size", 1, 0.2, 5, 0.01), flag("reverse", "Reverse"), integer("variation", "Variation", 1, 0, 1000)), _pattern, """
let d = (q - n * 0.5) / n.y; let r = length(d); let far = length(vec2f(n.x / n.y, 1.0)) * 0.5; let z = p.size; var v = 0.0; let k = p.pattern;
if (k < 0.5) { v = (fx_fbm(d * 3.0 / z + 9.0, p.sd) - 0.2) / 0.6; }
else if (k < 1.5) { v = r / far * 0.72 + (fx_fbm(d * 5.0 / z + 9.0, p.sd) - 0.3) * 0.75; }
else if (k < 2.5) { let a = atan2(d.y, d.x) / 6.283185307 + r * 4.0 / z; v = (a - floor(a)) * 0.45 + r / far * 0.55; }
else if (k < 3.5) { v = r / far * 0.6 + (0.5 + 0.5 * cos(atan2(d.y, d.x) * floor(14.0 / z + 0.5))) * 0.4; }
else if (k < 4.5) { v = (d.x / far + 1.0) * 0.4 + (0.5 + 0.5 * sin(d.y * 14.0 / z + sin(d.x * 5.0) * 1.5)) * 0.2; }
else { v = (d.x / far + 1.0) * 0.275 + (fx_fbm(vec2f(d.x * 1.2, d.y * 26.0) / z + 9.0, p.sd) - 0.2) / 0.6 * 0.45; }
v = clamp(v, 0.0, 1.0); return vec3f(select(v, 1.0 - v, p.reverse > 0.5) * n.y, 0.0, n.y);""", softness=120,
     uniforms=lambda p, ctx: {"sd": float(p["variation"]) * 7 + 40}, names=("sd",), description="The second picture comes through a pattern, dark parts first", tags=("luma", "gradient", "ink", "clouds"))

# --- Pictures that move --------------------------------------------------------------------------

_DIRS = (("left", "To the left"), ("right", "To the right"), ("up", "Up"), ("down", "Down"))
_VEC = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
_DIR = choice("direction", "Direction", "left", _DIRS)
_TAPS = 16


def _motion(default):
    return fl("blur", "Motion blur", default, 0, 200, 1, "%", "Movement")


def _move_uniforms(p, ctx):
    """Eased position, direction, and how much the position spreads during one exposure."""
    t = min(max(ctx.progress, 0), 1)
    vx, vy = _VEC[p["direction"]]
    return {"e": ease(p["ease"], t), "vx": float(vx), "vy": float(vy), "sp": _speed(p["ease"], t) * p["blur"] / 100 * 0.06}


_MOVE_NAMES = ("e", "vx", "vy", "sp")


def _moving(kind: str):
    """``kind``: push moves both, slide only the second picture (on top), reveal only the first (on top)."""

    def run(a, b, p, ctx, t):
        h, w = a.shape[:2]
        x, y = pixels(h, w)
        u = _move_uniforms(p, ctx)
        pa, pb = premul(a), premul(b)
        n = _TAPS if u["sp"] * max(w, h) > 0.5 else 1
        out = 0
        for i in range(n):
            e = min(max(u["e"] + ((i + 0.5) / n - 0.5) * u["sp"], 0), 1)
            ox, oy = u["vx"] * w * e, u["vy"] * h * e
            bx, by = u["vx"] * w * (e - 1), u["vy"] * h * (e - 1)
            if kind == "reveal":
                top, at = samp(pa, x - ox, y - oy, "clear"), (ox, oy)
                under = pb
            elif kind == "slide":
                top, at = samp(pb, x - bx, y - by, "clear"), (bx, by)
                under = pa
            else:
                out = out + np.clip(samp(pa, x - ox, y - oy, "clear") + samp(pb, x - bx, y - by, "clear"), None, np.inf)
                continue
            if p["shadow"] > 0:
                gap = np.maximum(np.maximum(at[0] - x, x - at[0] - w), np.maximum(at[1] - y, y - at[1] - h))
                near = np.exp(-np.maximum(gap, 0) / h * 18) * p["shadow"] / 100 * 0.7 * min(1.0, 6 * (1 - e) if kind == "slide" else 6 * e)
                under = np.concatenate([under[..., :3] * (1 - near[..., None]), under[..., 3:]], -1)
            out = out + _over(top, under)
        return unpremul(np.asarray(out / n, np.float32))

    body = {
        "push": "s += fx_at(q - v * n * e, n, 1.0) + fx_at_b(q - v * n * (e - 1.0), n, 1.0);",
        "slide": "let o = v * n * (e - 1.0); s += fx_over(fx_at_b(q - o, n, 1.0), shade(fx_pm(load_b_or_a(q)), q - o, n, 1.0 - e));",
        "reveal": "let o = v * n * e; s += fx_over(fx_at(q - o, n, 1.0), shade(fx_pm(load_b_or_a(q)), q - o, n, e));",
    }[kind]
    extra = "" if kind == "push" else f"""
fn load_b_or_a(q: vec2f) -> vec4f {{ return {"load" if kind == "slide" else "load_b"}(vec2i(q)); }}
fn shade(c: vec4f, q: vec2f, n: vec2f, k: f32) -> vec4f {{
  let d = max(-q, q - n); return vec4f(c.rgb * (1.0 - exp(-max(max(d.x, d.y), 0.0) / n.y * 18.0) * p.shadow / 100.0 * 0.7 * min(1.0, 6.0 * k)), c.a);
}}"""
    code = extra + f"""
fn run(q: vec2f, n: vec2f, t: f32) -> vec4f {{
  let v = vec2f(p.vx, p.vy); let c = select(1, {_TAPS}, p.sp * max(n.x, n.y) > 0.5); var s = vec4f(0.0);
  for (var i = 0; i < c; i++) {{ let e = clamp(p.e + ((f32(i) + 0.5) / f32(c) - 0.5) * p.sp, 0.0, 1.0); {body} }}
  return fx_un(s / f32(c));
}}"""
    return run, code


_SHADOW = fl("shadow", "Shadow", 50, 0, 100, 1, "%", tip="Shadow that the moving picture casts on the other")
for _kind, _id, _name, _desc, _tags in (
    ("push", "transition.push", "Push", "The second picture pushes the first one out", ("slide",)),
    ("slide", "transition.slide", "Slide over", "The second picture slides over the first", ("cover",)),
    ("reveal", "transition.reveal", "Slide away", "The first picture slides away and uncovers the second", ("reveal", "uncover")),
):
    _run, _code = _moving(_kind)
    transition(_id, _name, (_DIR, *(() if _kind == "push" else (_SHADOW,)), _ease_param(), _motion(35)), _run, _code,
               uniforms=_move_uniforms, names=_MOVE_NAMES, description=_desc, tags=_tags)


def _split(a, b, p, ctx, t):
    h, w = a.shape[:2]
    x, y = pixels(h, w)
    e = ease(p["ease"], t)
    pa, pb = premul(a), premul(b)
    flat = p["direction"] == "sideways"
    v, n = (x, w) if flat else (y, h)
    side = np.where(v < n / 2, -1.0, 1.0)
    src = v - side * e * n / 2
    open_ = np.abs(v - n / 2) < e * n / 2
    top = samp(pa, src, y, "extend") if flat else samp(pa, x, src, "extend")
    gap = e * n / 2 - np.abs(v - n / 2)
    under = np.concatenate([pb[..., :3] * (1 - np.exp(-np.maximum(gap, 0) / h * 18) * p["shadow"] / 100 * 0.7 * min(1.0, 6 * (1 - e)))[..., None], pb[..., 3:]], -1)
    return unpremul(np.where(open_[..., None], under, top).astype(np.float32))


transition("transition.split", "Split apart", (
    choice("direction", "Direction", "sideways", (("sideways", "Sideways"), ("upright", "Up and down"))), _SHADOW, _ease_param()), _split, """
fn run(q: vec2f, n: vec2f, t: f32) -> vec4f {
  let up = p.direction > 0.5; let v = select(q.x, q.y, up); let m = select(n.x, n.y, up); let half = p.e * m * 0.5; let gap = half - abs(v - m * 0.5);
  if (gap > 0.0) { let b = fx_pm(load_b(vec2i(q))); return fx_un(vec4f(b.rgb * (1.0 - exp(-gap / n.y * 18.0) * p.shadow / 100.0 * 0.7 * min(1.0, 6.0 * (1.0 - p.e))), b.a)); }
  let s = v - select(half, -half, v < m * 0.5); return fx_un(fx_at(select(vec2f(s, q.y), vec2f(q.x, s), up), n, 0.0));
}""", uniforms=lambda p, ctx: {"e": ease(p["ease"], min(max(ctx.progress, 0), 1))}, names=("e",),
           description="The first picture parts in the middle and slides off both ways", tags=("doors", "open"))

# --- Fast camera moves: draw the pictures in place, then smear in two rounds ----------------------
_N1, _N2 = 10, 28


def _smear(draw, path, a, b, p, ctx, t):
    """``draw(x, y) -> pm`` gives the unblurred view. ``path(x, y, k) -> (x, y)`` moves along the smear, k -0.5..0.5."""
    h, w = a.shape[:2]
    x, y = pixels(h, w)
    out = 0
    for i in range(_N1):
        out = out + draw(*path(x, y, ((i + 0.5) / _N1 - 0.5) / _N2))
    pm, out = np.asarray(out / _N1, np.float32), 0
    for i in range(_N2):
        out = out + samp(pm, *path(x, y, (i + 0.5) / _N2 - 0.5), "mirror")
    return unpremul(np.asarray(out / _N2, np.float32))


def _smear_passes(draw: str, path: str) -> tuple[str, str]:
    fn = f"fn path(q: vec2f, n: vec2f, k: f32) -> vec2f {{ {path} }}\n"
    return (fn + f"fn draw(q: vec2f, n: vec2f, t: f32) -> vec4f {{ {draw} }}\n" + f"""
fn run(q: vec2f, n: vec2f, t: f32) -> vec4f {{
  var s = vec4f(0.0); for (var i = 0; i < {_N1}; i++) {{ s += draw(path(q, n, ((f32(i) + 0.5) / {_N1}.0 - 0.5) / {_N2}.0), n, t); }} return s / {_N1}.0;
}}""", fn + f"""
fn run(q: vec2f, n: vec2f, t: f32) -> vec4f {{
  var s = vec4f(0.0); for (var i = 0; i < {_N2}; i++) {{ s += fx_pat(path(q, n, (f32(i) + 0.5) / {_N2}.0 - 0.5), n, 2.0); }} return s / {_N2}.0;
}}""")


def _whip_uniforms(p, ctx):
    u = _move_uniforms({"blur": p["blur"], "ease": "sharp", "direction": p["direction"]}, ctx)
    return {**u, "tr": 2.0 * int(p["spins"]) + 1}


def _whip(a, b, p, ctx, t):
    h, w = a.shape[:2]
    u = _whip_uniforms(p, ctx)
    pa, pb = premul(a), premul(b)
    vx, vy, tr = u["vx"], u["vy"], u["tr"]

    def draw(x, y):
        # A strip of mirrored copies: the first picture at one end, the second at the other.
        if u["e"] < 0.5:
            return samp(pa, x - vx * w * tr * u["e"], y - vy * h * tr * u["e"], "mirror")
        return samp(pb, x + vx * w * tr * (1 - u["e"]), y + vy * h * tr * (1 - u["e"]), "mirror")

    k = u["sp"] * tr
    return _smear(draw, lambda x, y, i: (x + vx * w * k * i, y + vy * h * k * i), a, b, p, ctx, t)


transition("transition.whip", "Whip pan", (_DIR, integer("spins", "Distance", 1, 1, 4, tip="How far the camera seems to travel"), _motion(100)), _whip,
           passes=_smear_passes("""let v = vec2f(p.vx, p.vy) * n * p.tr;
if (p.e < 0.5) { return fx_at(q - v * p.e, n, 2.0); } return fx_at_b(q + v * (1.0 - p.e), n, 2.0);""", "return q + vec2f(p.vx, p.vy) * n * p.sp * p.tr * k;"),
           uniforms=_whip_uniforms, names=(*_MOVE_NAMES, "tr"), description="A very fast pan that smears one picture into the next", tags=("swish", "fast", "camera"))


def _zoom_uniforms(p, ctx):
    t = min(max(ctx.progress, 0), 1)
    e, k = ease("sharp", t), math.log(p["amount"])
    inward = -1.0 if p["reverse"] else 1.0
    return {"za": math.exp(-k * e * inward), "zb": math.exp(k * (1 - e) * inward), "m": float(smoothstep(0.42, 0.58, t)),
            "zk": min(k * _speed("sharp", t) * p["blur"] / 100 * 0.09, 1.2)}


def _cross_zoom(a, b, p, ctx, t):
    h, w = a.shape[:2]
    u = _zoom_uniforms(p, ctx)
    cx, cy = p["center"][0] * w, p["center"][1] * h
    pa, pb = premul(a), premul(b)

    def draw(x, y):
        dx, dy, out = x - cx, y - cy, 0
        if u["m"] < 1:
            out = samp(pa, cx + dx * u["za"], cy + dy * u["za"], "mirror") * (1 - u["m"])
        if u["m"] > 0:
            out = out + samp(pb, cx + dx * u["zb"], cy + dy * u["zb"], "mirror") * u["m"]
        return out

    def path(x, y, i):
        s = math.exp(u["zk"] * i)
        return cx + (x - cx) * s, cy + (y - cy) * s

    return _smear(draw, path, a, b, p, ctx, t)


transition("transition.cross_zoom", "Cross zoom", (
    fl("amount", "Zoom", 4, 1.1, 20, 0.1, "x"), flag("reverse", "Zoom out"), centre_param(), _motion(100)), _cross_zoom,
           passes=_smear_passes("""let c = p.center * n; var o = vec4f(0.0);
if (p.m < 1.0) { o += fx_at(c + (q - c) * p.za, n, 2.0) * (1.0 - p.m); } if (p.m > 0.0) { o += fx_at_b(c + (q - c) * p.zb, n, 2.0) * p.m; } return o;""",
                                "let c = p.center * n; return c + (q - c) * exp(p.zk * k);"),
           uniforms=_zoom_uniforms, names=("za", "zb", "m", "zk"), description="Rushes into the first picture and out of the second", tags=("zoom", "rush", "fast", "warp"))


def _spin_uniforms(p, ctx):
    t = min(max(ctx.progress, 0), 1)
    e, a = ease("sharp", t), math.radians(p["angle"])
    z = 1 + (p["zoom"] - 1) * math.sin(math.pi * e) ** 2
    m = float(e >= 0.5)
    turn = a * e if e < 0.5 else a * (e - 1)
    return {"ck": math.cos(turn) / z, "sk": math.sin(turn) / z, "m": m, "ar": max(min(a * _speed("sharp", t) * p["blur"] / 100 * 0.07, 1.5), -1.5)}


def _spin(a, b, p, ctx, t):
    h, w = a.shape[:2]
    u = _spin_uniforms(p, ctx)
    src = premul(b if u["m"] else a)
    cx, cy = p["center"][0] * w, p["center"][1] * h

    def draw(x, y):
        dx, dy = x - cx, y - cy
        return samp(src, cx + dx * u["ck"] + dy * u["sk"], cy - dx * u["sk"] + dy * u["ck"], "mirror")

    def path(x, y, i):
        c, s = math.cos(u["ar"] * i), math.sin(u["ar"] * i)
        dx, dy = x - cx, y - cy
        return cx + dx * c - dy * s, cy + dx * s + dy * c

    return _smear(draw, path, a, b, p, ctx, t)


transition("transition.spin", "Spin", (
    fl("angle", "Turn", 180, -720, 720, 1, "deg"), fl("zoom", "Zoom in between", 1.3, 1, 4, 0.01, "x"), centre_param(), _motion(100)), _spin,
           passes=_smear_passes("""let c = p.center * n; let d = q - c; let s = c + vec2f(d.x * p.ck + d.y * p.sk, -d.x * p.sk + d.y * p.ck);
if (p.m > 0.5) { return fx_at_b(s, n, 2.0); } return fx_at(s, n, 2.0);""",
                                "let c = p.center * n; let d = q - c; let a = p.ar * k; return c + vec2f(d.x * cos(a) - d.y * sin(a), d.x * sin(a) + d.y * cos(a));"),
           uniforms=_spin_uniforms, names=("ck", "sk", "m", "ar"), description="The camera rolls over into the next picture", tags=("rotate", "roll", "fast"))


def _through_uniforms(p, ctx):
    t = min(max(ctx.progress, 0), 1)
    e = ease(p["ease"], t)
    return {"za": 1 / (1 + (p["amount"] - 1) * e * e), "zb": 1 + (1 - e) * 0.35, "m": float(smoothstep(0.3, 0.85, t))}


def _through(a, b, p, ctx, t):
    h, w = a.shape[:2]
    x, y = pixels(h, w)
    u = _through_uniforms(p, ctx)
    cx, cy = p["center"][0] * w, p["center"][1] * h
    near = samp(premul(a), cx + (x - cx) * u["za"], cy + (y - cy) * u["za"], "clear")
    far = samp(premul(b), cx + (x - cx) * u["zb"], cy + (y - cy) * u["zb"], "mirror")
    return unpremul(np.asarray(near * (1 - u["m"]) + far * u["m"], np.float32))


transition("transition.zoom", "Zoom through", (fl("amount", "Zoom", 4, 1.1, 20, 0.1, "x"), centre_param(), _ease_param()), _through, """
fn run(q: vec2f, n: vec2f, t: f32) -> vec4f {
  let c = p.center * n; return fx_un(fx_at(c + (q - c) * p.za, n, 1.0) * (1.0 - p.m) + fx_at_b(c + (q - c) * p.zb, n, 2.0) * p.m);
}""", uniforms=_through_uniforms, names=("za", "zb", "m"), description="Moves through the first picture into the second", tags=("push in", "dive"))

# --- Broken, burnt and folded --------------------------------------------------------------------


def _glitch_uniforms(p, ctx):
    t = min(max(ctx.progress, 0), 1)
    tick = int(ctx.frame if p["per_frame"] else t * 14)
    r = np.random.default_rng([ctx.seed & 0xFFFFFFFF, 91, tick + 1000])
    return {"sd": int(r.integers(0, 1 << 22)), "k": math.sin(math.pi * t) ** 0.7 * p["amount"] / 100, "sw": float(smoothstep(0.25, 0.75, t))}


def _glitch(a, b, p, ctx, t):
    h, w = a.shape[:2]
    x, y = pixels(h, w)
    u = _glitch_uniforms(p, ctx)
    s, k, bh = u["sd"], u["k"], max(px(ctx, p["blocks"]), 1.0)
    row, cell = np.floor(y / bh), np.floor(x / (bh * 3))
    slip = (hash01(row, 0, s) - 0.5) * (hash01(row, 1, s) < 0.45 * k + 0.05) * k * w * 0.4
    block = hash01(cell, row + 40, s)
    slip = slip + (hash01(cell, row + 90, s) - 0.5) * (block < 0.12 * k) * w * 0.3
    second = np.where(hash01(np.floor(x / (bh * 5) + hash01(row, 7, s)), np.floor(y / (bh * 2)), s + 3) < u["sw"], True, False)
    split = px(ctx, p["split"]) * k * (0.3 + 1.4 * hash01(row, 5, s))
    pa, pb = premul(a), premul(b)
    chans = []
    for i, o in enumerate((-1, 0, 1)):
        q = np.where(second[..., None], samp(pb, x + slip + split * o, y, "tile"), samp(pa, x + slip + split * o, y, "tile"))
        chans.append((q[..., i], q[..., 3]))
    al = np.maximum(np.maximum(chans[0][1], chans[1][1]), chans[2][1])
    out = unpremul(np.stack([chans[0][0], chans[1][0], chans[2][0], al], -1))
    lit = (hash01(cell + 5, row + 11, s) < 0.05 * k)[..., None]
    out[..., :3] = np.where(lit, np.clip(1 - out[..., [2, 0, 1]], 0, 1), out[..., :3])
    return out


transition("transition.glitch", "Glitch", (
    fl("amount", "Amount", 100, 0, 200, 1, "%"), fl("blocks", "Block height", 45, 2, 400, 1, "px"), fl("split", "Colour split", 24, 0, 200, 1, "px"),
    flag("per_frame", "Change at every frame", tip="Off changes 14 times over the whole transition")), _glitch, """
fn run(q: vec2f, n: vec2f, t: f32) -> vec4f {
  let s = p.sd; let bh = max(p.blocks * ctx.scale, 1.0); let row = floor(q.y / bh); let cell = floor(q.x / (bh * 3.0));
  var slip = (fx_hash(vec2f(row, 0.0), s) - 0.5) * select(0.0, 1.0, fx_hash(vec2f(row, 1.0), s) < 0.45 * p.k + 0.05) * p.k * n.x * 0.4;
  slip += (fx_hash(vec2f(cell, row + 90.0), s) - 0.5) * select(0.0, 1.0, fx_hash(vec2f(cell, row + 40.0), s) < 0.12 * p.k) * n.x * 0.3;
  let second = fx_hash(vec2f(floor(q.x / (bh * 5.0) + fx_hash(vec2f(row, 7.0), s)), floor(q.y / (bh * 2.0))), s + 3.0) < p.sw;
  let d = vec2f(p.split * ctx.scale * p.k * (0.3 + 1.4 * fx_hash(vec2f(row, 5.0), s)), 0.0); let m = q + vec2f(slip, 0.0);
  var r: vec4f; var g: vec4f; var b: vec4f;
  if (second) { r = fx_at_b(m - d, n, 3.0); g = fx_at_b(m, n, 3.0); b = fx_at_b(m + d, n, 3.0); } else { r = fx_at(m - d, n, 3.0); g = fx_at(m, n, 3.0); b = fx_at(m + d, n, 3.0); }
  var o = fx_un(vec4f(r.r, g.g, b.b, max(max(r.a, g.a), b.a)));
  if (fx_hash(vec2f(cell + 5.0, row + 11.0), s) < 0.05 * p.k) { o = vec4f(clamp(1.0 - o.brg, vec3f(0.0), vec3f(1.0)), o.a); }
  return o;
}""", uniforms=_glitch_uniforms, names=("sd", "k", "sw"), description="The signal breaks up and comes back as the next picture", tags=("digital", "broken", "vhs"))


def _burn(a, b, p, ctx, t):
    h, w = a.shape[:2]
    x, y = pixels(h, w)
    dx, dy = x / h, y / h
    sd = int(p["variation"]) * 7 + 500
    big = fbm(dx * 1.6 / p["size"] + 3, dy * 1.6 / p["size"] + 3, sd)
    fine = fbm(dx * 9 / p["size"] + 3, dy * 9 / p["size"] + 3, sd + 60)
    f = np.clip((big - 0.22) / 0.56, 0, 1) * 0.86 + fine * 0.14
    d = -0.3 + 1.55 * t - f
    m = smoothstep(-0.02, 0.02, d)
    heat = np.exp(-np.maximum(-d, 0) * 9) * (1 - m) + np.exp(-np.maximum(d, 0) * 14) * m
    heat = heat * min(1.0, 5 * t, 5 * (1 - t)) * p["heat"] / 100
    glow = np.stack([np.clip(heat * 1.9, 0, 1.6), np.clip(heat * 1.9 - 0.45, 0, 1.4) * 0.8, np.clip(heat * 1.9 - 1.15, 0, 1) * 0.9], -1)
    pm = premul(a) * (1 - m)[..., None] + premul(b) * m[..., None]
    char = 1 - 0.75 * np.exp(-((d + 0.06) / 0.05) ** 2) * min(1.0, 5 * t, 5 * (1 - t)) * p["heat"] / 100
    rgb = pm[..., :3] * char[..., None]
    rgb = rgb + glow * np.asarray(p["tint"][:3], np.float32) * np.clip(1.2 - rgb, 0, 1.2)
    al = np.maximum(pm[..., 3], np.clip(glow[..., 0], 0, 1))
    return unpremul(with_alpha(rgb, al))


transition("transition.film_burn", "Film burn", (
    fl("heat", "Heat", 100, 0, 200, 1, "%"), fl("size", "Size", 1, 0.2, 4, 0.01), colour("tint", "Tint", (1.0, 0.9, 0.75, 1.0)), integer("variation", "Variation", 1, 0, 1000)), _burn, """
fn run(q: vec2f, n: vec2f, t: f32) -> vec4f {
  let px = vec2i(q); let u = q / n.y / p.size; let sd = floor(p.variation + 0.5) * 7.0 + 500.0;
  let f = clamp((fx_fbm(u * 1.6 + 3.0, sd) - 0.22) / 0.56, 0.0, 1.0) * 0.86 + fx_fbm(u * 9.0 + 3.0, sd + 60.0) * 0.14;
  let d = -0.3 + 1.55 * t - f; let m = fx_smooth(-0.02, 0.02, d); let fade = min(1.0, min(5.0 * t, 5.0 - 5.0 * t)) * p.heat / 100.0;
  let heat = (exp(-max(-d, 0.0) * 9.0) * (1.0 - m) + exp(-max(d, 0.0) * 14.0) * m) * fade;
  let glow = vec3f(clamp(heat * 1.9, 0.0, 1.6), clamp(heat * 1.9 - 0.45, 0.0, 1.4) * 0.8, clamp(heat * 1.9 - 1.15, 0.0, 1.0) * 0.9);
  let c = mix(fx_pm(load(px)), fx_pm(load_b(px)), m); let e = (d + 0.06) / 0.05;
  let rgb = c.rgb * (1.0 - 0.75 * exp(-e * e) * fade);
  return fx_un(vec4f(rgb + glow * p.tint.rgb * clamp(1.2 - rgb, vec3f(0.0), vec3f(1.2)), max(c.a, clamp(glow.r, 0.0, 1.0))));
}""", description="Hot spots eat through the first picture, as when film jams in a projector", tags=("fire", "leak", "retro", "projector"))


def _mosaic(a, b, p, ctx, t):
    h, w = a.shape[:2]
    x, y = pixels(h, w)
    s = _mosaic_size(p, ctx)["s"]
    pa, pb, m = premul(a), premul(b), _soft(t)
    if s > 1.01:
        bx, by = (np.floor((x - w / 2) / s + 0.5)) * s + w / 2, np.floor((y - h / 2) / s + 0.5) * s + h / 2
        ta, tb = 0, 0
        for j in range(4):
            for i in range(4):
                u, v = bx + ((i + 0.5) / 4 - 0.5) * s, by + ((j + 0.5) / 4 - 0.5) * s
                ta, tb = ta + samp(pa, u, v), tb + samp(pb, u, v)
        pa, pb = ta / 16, tb / 16
    return unpremul(np.asarray(pa * (1 - m) + pb * m, np.float32))


def _mosaic_size(p, ctx):
    t = min(max(ctx.progress, 0), 1)
    return {"s": float(max(1.0, px(ctx, p["size"]) * math.sin(math.pi * t) ** 2))}


transition("transition.mosaic", "Mosaic dissolve", (fl("size", "Largest block", 90, 2, 500, 1, "px"),), _mosaic, passes=("""
fn run(q: vec2f, n: vec2f, t: f32) -> vec4f { return mix(fx_pm(load(vec2i(q))), fx_pm(load_b(vec2i(q))), fx_smooth(0.2, 0.8, t)); }""", """
fn run(q: vec2f, n: vec2f, t: f32) -> vec4f {
  let s = p.s; if (s <= 1.01) { return load(vec2i(q)); }
  let b = floor((q - n * 0.5) / s + 0.5) * s + n * 0.5; var o = vec4f(0.0);
  for (var j = 0; j < 4; j++) { for (var i = 0; i < 4; i++) { o += fx_pat(b + ((vec2f(f32(i), f32(j)) + 0.5) / 4.0 - 0.5) * s, n, 0.0); } }
  return o / 16.0;
}"""), uniforms=_mosaic_size, names=("s",), description="Breaks into larger and larger blocks and resolves as the next picture", tags=("pixelate", "blocks", "8-bit"))


def _ripple(a, b, p, ctx, t):
    h, w = a.shape[:2]
    x, y = pixels(h, w)
    cx, cy = p["center"][0] * w, p["center"][1] * h
    dx, dy = x - cx, y - cy
    r = np.sqrt(dx * dx + dy * dy)
    u = _ripple_uniforms(p, ctx)
    k = np.sin(r / h * 6.2831853 * p["waves"] - t * 6.2831853 * 2.5) * u["k"] * h / np.maximum(r, 1e-3) * np.clip(r / 4, 0, 1)
    m = float(_soft(t))
    return unpremul(np.asarray(samp(premul(a), x + dx * k, y + dy * k, "mirror") * (1 - m) + samp(premul(b), x + dx * k, y + dy * k, "mirror") * m, np.float32))


def _ripple_uniforms(p, ctx):
    return {"k": math.sin(math.pi * min(max(ctx.progress, 0), 1)) * p["height"] / 100 * 0.06}


transition("transition.ripple", "Ripple dissolve", (fl("height", "Strength", 50, 0, 200, 1, "%"), fl("waves", "Waves", 7, 1, 30, 0.5), centre_param()), _ripple, """
fn run(q: vec2f, n: vec2f, t: f32) -> vec4f {
  let d = q - p.center * n; let r = length(d); let m = fx_smooth(0.2, 0.8, t);
  let k = sin(r / n.y * 6.2831853 * p.waves - t * 15.70796325) * p.k * n.y / max(r, 1e-3) * clamp(r / 4.0, 0.0, 1.0);
  return fx_un(fx_at(q + d * k, n, 2.0) * (1.0 - m) + fx_at_b(q + d * k, n, 2.0) * m);
}""", uniforms=_ripple_uniforms, names=("k",), description="Rings of water carry one picture into the next", tags=("water", "dream", "memory"))

# --- Page peel: the first picture rolls up over a cylinder ----------------------------------------


def _peel_uniforms(p, ctx):
    t = min(max(ctx.progress, 0), 1)
    w, h = ctx.width, ctx.height
    a = math.radians(p["angle"])
    ux, uy = -math.cos(a), math.sin(a)
    r = max(p["radius"] / 100 * h, 1.0)
    reach = (abs(ux) * w + abs(uy) * h) / 2
    return {"ux": ux, "uy": uy, "r": r, "at": -reach - r * 0.2 + (1 - ease(p["ease"], t)) * (2 * reach + r * 0.2)}


def _peel(a, b, p, ctx, t):
    """Distance ``d`` is measured from the line where the page leaves the table, towards the lifted corner."""
    h, w = a.shape[:2]
    x, y = pixels(h, w)
    u = _peel_uniforms(p, ctx)
    r, ux, uy = u["r"], -u["ux"], -u["uy"]
    d = (x - w / 2) * ux + (y - h / 2) * uy - u["at"]
    s = np.clip(d / r, -1, 1)
    th = np.arcsin(np.clip(s, 0, 1))
    pa = premul(a)

    def page(arc):
        k = arc - d
        q = samp(pa, x + ux * k, y + uy * k, "clear")
        return q

    flat = page(np.where(d > 0, th * r, d))
    flat = np.where((d > r)[..., None], 0, flat)
    back = page(np.where(d > 0, (math.pi - th) * r, math.pi * r - d))
    back = np.where((d > r)[..., None], 0, back)
    shade_front = 1 - 0.55 * smoothstep(0, 1, np.clip(s, 0, 1)) ** 2
    light = 0.62 + 0.38 * np.sin(np.clip(np.where(d > 0, math.pi - th, math.pi), 0, math.pi) * 0.5 + 0.5) - 0.25 * np.clip(s, 0, 1) ** 4
    paper = np.concatenate([(back[..., :3] * 0.3 + 0.7 * np.asarray(p["paper"][:3], np.float32) * back[..., 3:]) * light[..., None], back[..., 3:]], -1)
    flat = np.concatenate([flat[..., :3] * shade_front[..., None], flat[..., 3:]], -1)
    pb = premul(b)
    fall = np.exp(-np.maximum(d - r * 0.6, 0) / (r * 0.9)) * 0.5 * np.clip((1 - t) * 6, 0, 1)
    under = np.concatenate([pb[..., :3] * (1 - fall)[..., None], pb[..., 3:]], -1)
    return unpremul(np.asarray(_over(paper, _over(flat, under)), np.float32))


transition("transition.peel", "Page peel", (
    fl("angle", "Angle", 35, -80, 80, 1, "deg", tip="Which corner lifts. 0 turns the page like a book"), fl("radius", "Roll size", 14, 2, 60, 0.5, "%", tip="As a part of the picture height"),
    colour("paper", "Back of the page", (0.93, 0.92, 0.9, 1.0)), _ease_param()), _peel, """
fn page(q: vec2f, n: vec2f, u: vec2f, k: f32) -> vec4f { return fx_at(q + u * k, n, 1.0); }
fn run(q: vec2f, n: vec2f, t: f32) -> vec4f {
  let u = vec2f(-p.ux, -p.uy); let r = p.r; let d = dot(q - n * 0.5, u) - p.at; let s = clamp(d / r, 0.0, 1.0); let th = asin(s);
  let b = fx_pm(load_b(vec2i(q))); let fall = exp(-max(d - r * 0.6, 0.0) / (r * 0.9)) * 0.5 * clamp((1.0 - t) * 6.0, 0.0, 1.0);
  let under = vec4f(b.rgb * (1.0 - fall), b.a); if (d > r) { return fx_un(under); }
  var flat_ = page(q, n, u, select(0.0, th * r - d, d > 0.0)); let e = fx_smooth(0.0, 1.0, s); flat_ = vec4f(flat_.rgb * (1.0 - 0.55 * e * e), flat_.a);
  let c = page(q, n, u, select(3.14159265 * r - 2.0 * d, (3.14159265 - th) * r - d, d > 0.0));
  let light = 0.62 + 0.38 * sin(select(3.14159265, 3.14159265 - th, d > 0.0) * 0.5 + 0.5) - 0.25 * s * s * s * s;
  let paper = vec4f((c.rgb * 0.3 + 0.7 * p.paper.rgb * c.a) * light, c.a);
  return fx_un(fx_over(paper, fx_over(flat_, under)));
}""", uniforms=_peel_uniforms, names=("ux", "uy", "r", "at"), description="A corner lifts and the first picture rolls away like a sheet of paper", tags=("fold", "curl", "book"))
