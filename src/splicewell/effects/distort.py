"""Effects that move pixels: lenses, waves, mirrors, pinning and shake.

Each one is a function from a place in the result to a place in the source, written once in numpy and
once in WGSL. ``warp`` does the rest.
"""

from __future__ import annotations

import math

import numpy as np

from ._lib import (
    centre_param,
    choice,
    edge_param,
    fl,
    flag,
    integer,
    pixels,
    premul,
    px,
    samp,
    single,
    unpremul,
)
from .registry import EffectDef, ParamDef, register

_SUB = ((-0.125, -0.375), (0.375, -0.125), (0.125, 0.375), (-0.375, 0.125))


def warp(eid, name, params, where, code, *, edge="extend", smooth=False, uniforms=None, names=(), category="distort", edge_of=None, **kw):
    """Register a distortion.

    ``where(x, y, p, ctx) -> (x, y)`` works in pixels. ``code`` is the body of fn at(q: vec2f) -> vec2f,
    with ``n`` as the size of the picture. ``smooth`` takes four samples a pixel, for effects that shrink parts of the picture.
    ``edge_of`` gives the edge setting from the other params, as (function of p, WGSL), for an effect with no edge param.
    A place far outside the picture (1e6 and more) stays see-through whatever the edge setting.
    """
    has_edge = edge is not None
    params = (*params, edge_param(edge)) if has_edge else tuple(params)
    edge_np, edge_code = edge_of or ((lambda p: p["edge"]), "p.edge") if has_edge or edge_of else ((lambda p: "clear"), "1.0")
    subs = _SUB if smooth else ((0.0, 0.0),)

    def cpu(img, p, ctx):
        h, w = img.shape[:2]
        x, y = pixels(h, w)
        pm = premul(img)
        out, k = 0, 1.0
        if smooth:  # spread the samples only as far as the picture is shrunk there, so the rest stays crisp
            u, v = where(x, y, p, ctx)
            k = 0
            for ox, oy in ((1, 0), (0, 1)):
                a, b = where(x + ox, y + oy, p, ctx)
                k = np.maximum(k, np.sqrt((a - u) ** 2 + (b - v) ** 2))
            k = np.clip(k - 1, 0, 1).astype(np.float32)
        for dx, dy in subs:
            u, v = where(x + dx * k, y + dy * k, p, ctx)
            gone = np.abs(u) > 9e5
            u, v = np.where(gone, 0, u), np.where(gone, 0, v)
            s = samp(pm, u, v, edge_np(p))
            out = out + (np.where(gone[..., None], 0, s) if gone.any() else s)
        return unpremul(np.asarray(out / len(subs), np.float32))

    lines = "".join(f"  s += pick(q + k * vec2f({dx}, {dy}), n);\n" for dx, dy in subs)
    spread = "clamp(max(length(at(q + vec2f(1.0, 0.0), n) - at(q, n)), length(at(q + vec2f(0.0, 1.0), n) - at(q, n))) - 1.0, 0.0, 1.0)" if smooth else "1.0"
    gpu = single(f"""
fn at(q: vec2f, n: vec2f) -> vec2f {{ {code} }}
fn pick(q: vec2f, n: vec2f) -> vec4f {{ let s = at(q, n); if (abs(s.x) > 9e5) {{ return vec4f(0.0); }} return fx_at(s, n, {edge_code}); }}
fn effect(uv: vec2f, px: vec2i) -> vec4f {{
  let n = ctx.size; let q = uv * n; var s = vec4f(0.0); let k = {spread};
{lines}  return fx_un(s / {len(subs)}.0);
}}""", uniforms=uniforms, uniform_names=tuple(names))
    return register(EffectDef(eid, name, category, params, cpu=cpu, gpu=gpu, **kw))


def _c(p, ctx):
    return p["center"][0] * ctx.width, p["center"][1] * ctx.height


# --- Lens shape ----------------------------------------------------------------------------------
# r is 1 at half the diagonal. A positive amount bulges outwards like a wide lens.

def _lens_where(x, y, p, ctx):
    cx, cy = _c(p, ctx)
    half = math.hypot(ctx.width, ctx.height) / 2
    dx, dy = (x - cx) / half / p["scale"], (y - cy) / half / p["scale"]
    r2 = dx * dx + dy * dy
    if p["mode"] == "correct":
        k = 1 + p["k1"] * r2 + p["k2"] * r2 * r2
    else:  # undo that by repeated substitution
        r = np.sqrt(r2)
        u = r
        for _ in range(8):
            u = r / np.maximum(1 + p["k1"] * u * u + p["k2"] * u**4, 0.2)
        k = np.where(r > 1e-6, u / np.maximum(r, 1e-6), 1)
    return cx + dx * k * half, cy + dy * k * half


warp("distort.lens", "Lens correction", (
    choice("mode", "Do", "correct", (("correct", "Straighten a lens"), ("apply", "Add lens bend")), tip="Use the same numbers in both to undo and then restore a lens, for example around text"),
    fl("k1", "Curve", -0.1, -0.6, 0.6, 0.001, tip="Below zero fixes edges that bow outwards, above zero edges that bow inwards"),
    fl("k2", "Outer curve", 0, -0.4, 0.4, 0.001, tip="Acts mostly near the corners"),
    fl("scale", "Zoom", 1, 0.5, 2, 0.001, tip="Raise it to hide empty corners"), centre_param("Lens centre")),
    _lens_where, """
let c = p.center * n; let h = length(n) * 0.5; let d = (q - c) / h / p.scale; let r2 = dot(d, d);
var k = 1.0 + p.k1 * r2 + p.k2 * r2 * r2;
if (p.mode > 0.5) {
  let r = sqrt(r2); var u = r;
  for (var i = 0; i < 8; i++) { u = r / max(1.0 + p.k1 * u * u + p.k2 * u * u * u * u, 0.2); }
  k = select(1.0, u / max(r, 1e-6), r > 1e-6);
}
return c + d * k * h;""", edge="clear",
     description="Straightens the bent lines of wide and action-camera lenses, or adds that bend",
     identity=lambda p: p["k1"] == 0 and p["k2"] == 0 and p["scale"] == 1, tags=("barrel", "pincushion", "fisheye", "action camera"))


def _bulge(x, y, p, ctx):
    cx, cy = _c(p, ctx)
    dx, dy = x - cx, y - cy
    r = np.sqrt(dx * dx + dy * dy) / max(p["radius"] * ctx.height, 1)
    t = np.clip(1 - r, 0, 1)
    k = 1 - p["amount"] / 100 * t * t * (3 - 2 * t) * 0.75
    return cx + dx * k, cy + dy * k


warp("distort.bulge", "Bulge and pinch", (
    fl("amount", "Amount", 60, -100, 100, 1, "%", tip="Above zero bulges, below zero pinches"), fl("radius", "Radius", 0.45, 0.01, 2, 0.005, tip="As a part of the picture height"),
    centre_param()), _bulge, """
let c = p.center * n; let d = q - c; let t = clamp(1.0 - length(d) / max(p.radius * n.y, 1.0), 0.0, 1.0);
return c + d * (1.0 - p.amount / 100.0 * t * t * (3.0 - 2.0 * t) * 0.75);""",
     description="Swells or squeezes the picture around a point", identity=lambda p: p["amount"] == 0, tags=("magnify", "fisheye"))


def _twirl(x, y, p, ctx):
    cx, cy = _c(p, ctx)
    dx, dy = x - cx, y - cy
    t = np.clip(1 - np.sqrt(dx * dx + dy * dy) / max(p["radius"] * ctx.height, 1), 0, 1)
    a = np.radians(p["angle"]) * t * t
    c, s = np.cos(a), np.sin(a)
    return cx + dx * c + dy * s, cy - dx * s + dy * c


warp("distort.twirl", "Twirl", (
    fl("angle", "Angle", 180, -1440, 1440, 1, "deg"), fl("radius", "Radius", 0.6, 0.01, 2, 0.005, tip="As a part of the picture height"), centre_param()), _twirl, """
let c = p.center * n; let d = q - c; let t = clamp(1.0 - length(d) / max(p.radius * n.y, 1.0), 0.0, 1.0);
let a = radians(p.angle) * t * t; let k = cos(a); let s = sin(a); return c + vec2f(d.x * k + d.y * s, -d.x * s + d.y * k);""",
     description="Winds the picture up around a point", identity=lambda p: p["angle"] == 0, tags=("swirl", "vortex"))

# --- Waves ---------------------------------------------------------------------------------------


def _ripple(x, y, p, ctx):
    cx, cy = _c(p, ctx)
    dx, dy = x - cx, y - cy
    r = np.sqrt(dx * dx + dy * dy)
    phase = 2 * np.pi * (r / max(px(ctx, p["wavelength"]), 1) - ctx.time * p["speed"])
    k = np.sin(phase) * px(ctx, p["height"]) * np.exp(-r / ctx.height * p["fade"] * 4) * np.clip(r / 4, 0, 1) / np.maximum(r, 1e-3)
    return x + dx * k, y + dy * k


warp("distort.ripple", "Ripple", (
    fl("height", "Height", 12, 0, 200, 0.5, "px"), fl("wavelength", "Wavelength", 90, 5, 1000, 1, "px"), fl("speed", "Speed", 1, -10, 10, 0.05, tip="Waves each second"),
    fl("fade", "Fade with distance", 0.3, 0, 1, 0.01), centre_param()), _ripple, """
let c = p.center * n; let d = q - c; let r = length(d);
let f = sin(6.283185307 * (r / max(p.wavelength * ctx.scale, 1.0) - ctx.time * p.speed)) * p.height * ctx.scale * exp(-r / n.y * p.fade * 4.0) * clamp(r / 4.0, 0.0, 1.0);
return q + d * f / max(r, 1e-3);""", edge="mirror",
     description="Rings that travel out from a point, as on water", identity=lambda p: p["height"] == 0, tags=("water", "drop"))


def _wave(x, y, p, ctx):
    a = math.radians(p["angle"])
    ux, uy = math.cos(a), math.sin(a)
    along = (x * ux + y * uy) / max(px(ctx, p["wavelength"]), 1) - ctx.time * p["speed"]
    if p["shape"] == "smooth":
        f = np.sin(2 * np.pi * along)
    elif p["shape"] == "triangle":
        f = 4 * np.abs(along - np.floor(along + 0.5)) - 1
    else:
        f = np.sin(2 * np.pi * along) * 0.55 + np.sin(2 * np.pi * along * 1.7 + 1.3) * 0.3 + np.sin(2 * np.pi * along * 3.1 + 4.1) * 0.15
    f = f * px(ctx, p["height"])
    return x - uy * f, y + ux * f


warp("distort.wave", "Wave", (
    fl("height", "Height", 20, 0, 300, 0.5, "px"), fl("wavelength", "Wavelength", 240, 5, 2000, 1, "px"), fl("angle", "Angle", 0, -180, 180, 1, "deg"),
    fl("speed", "Speed", 0.5, -10, 10, 0.05, tip="Waves each second"),
    choice("shape", "Shape", "smooth", (("smooth", "Smooth"), ("triangle", "Zigzag"), ("water", "Uneven water")))), _wave, """
let a = radians(p.angle); let u = vec2f(cos(a), sin(a)); let s = dot(q, u) / max(p.wavelength * ctx.scale, 1.0) - ctx.time * p.speed; let w = 6.283185307 * s;
var f = sin(w); if (p.shape > 1.5) { f = f * 0.55 + sin(w * 1.7 + 1.3) * 0.3 + sin(w * 3.1 + 4.1) * 0.15; } else if (p.shape > 0.5) { f = 4.0 * abs(s - floor(s + 0.5)) - 1.0; }
f *= p.height * ctx.scale; return q + vec2f(-u.y, u.x) * f;""", edge="mirror",
     description="Bends the picture in a moving wave", identity=lambda p: p["height"] == 0, tags=("flag", "heat", "wobble", "underwater"))

# --- Mirrors -------------------------------------------------------------------------------------


def _mirror(x, y, p, ctx):
    cx, cy = _c(p, ctx)
    a = math.radians(p["angle"])
    nx, ny = math.cos(a), math.sin(a)
    d = (x - cx) * nx + (y - cy) * ny
    k = -2 * np.maximum(d, 0)
    return x + nx * k, y + ny * k


warp("distort.mirror", "Mirror", (fl("angle", "Angle", 0, -180, 180, 0.5, "deg", tip="At 0 the left half is copied to the right"), centre_param("Mirror line")), _mirror, """
let a = radians(p.angle); let v = vec2f(cos(a), sin(a)); return q - 2.0 * v * max(dot(q - p.center * n, v), 0.0);""", edge="mirror",
     description="Reflects one side of the picture onto the other", tags=("reflect", "symmetry"))


def _kaleido(x, y, p, ctx):
    cx, cy = _c(p, ctx)
    dx, dy = x - cx, y - cy
    r = np.sqrt(dx * dx + dy * dy) / p["zoom"]
    turn = math.radians(p["turn"] + p["spin"] * ctx.time)
    step = 2 * np.pi / int(p["segments"])
    a = np.arctan2(dy, dx) - turn
    a = np.abs((a - step * np.floor(a / step)) - step / 2) + math.radians(p["angle"])
    sx, sy = p["source"][0] * ctx.width, p["source"][1] * ctx.height
    return sx + r * np.cos(a), sy + r * np.sin(a)


warp("distort.kaleidoscope", "Kaleidoscope", (
    integer("segments", "Segments", 8, 2, 48), fl("angle", "Source angle", 0, -180, 180, 0.5, "deg"), fl("turn", "Turn", 0, -360, 360, 0.5, "deg"),
    fl("spin", "Spin", 0, -360, 360, 1, "deg", tip="Degrees each second"), fl("zoom", "Zoom", 1, 0.1, 8, 0.01), centre_param(),
    ParamDef("source", "Source point", "point", (0.35, 0.5), -1.0, 2.0, 0.001, tooltip="The part of the picture that is repeated")), _kaleido, """
let d = q - p.center * n; let r = length(d) / p.zoom; let k = 6.283185307 / floor(p.segments + 0.5);
var a = atan2(d.y, d.x) - radians(p.turn + p.spin * ctx.time); a = abs(a - k * floor(a / k) - k * 0.5) + radians(p.angle);
return p.source * n + r * vec2f(cos(a), sin(a));""", edge="mirror", smooth=True,
     description="Repeats a slice of the picture around a point", tags=("pattern", "symmetry", "psychedelic"))


def _polar(x, y, p, ctx):
    w, h = ctx.width, ctx.height
    cx, cy = _c(p, ctx)
    reach = h / 2 * p["zoom"]
    turn = math.radians(p["turn"])
    if p["mode"] == "wrap":
        dx, dy = x - cx, y - cy
        r = np.sqrt(dx * dx + dy * dy) / reach
        a = (np.arctan2(dx, -dy) - turn) / (2 * np.pi) + 0.5
        a = a - np.floor(a)
        return np.where(r > 1, 1e6, a * w), (1 - np.clip(r, 0, 1) if p["flip"] else np.clip(r, 0, 1)) * h
    a = (x / w - 0.5) * 2 * np.pi + turn
    r = (1 - y / h if p["flip"] else y / h) * reach
    return cx + np.sin(a) * r, cy - np.cos(a) * r


warp("distort.polar", "Polar", (
    choice("mode", "Do", "wrap", (("wrap", "Wrap into a circle"), ("unwrap", "Unroll a circle"))), flag("flip", "Bottom at the centre", True), fl("turn", "Turn", 0, -360, 360, 0.5, "deg"),
    fl("zoom", "Size", 1, 0.1, 4, 0.01), centre_param()), _polar, """
let c = p.center * n; let reach = n.y * 0.5 * p.zoom; let turn = radians(p.turn);
if (p.mode < 0.5) {
  let d = q - c; let r = length(d) / reach; if (r > 1.0) { return vec2f(1e6, 0.0); }
  var a = (atan2(d.x, -d.y) - turn) / 6.283185307 + 0.5; a = a - floor(a); return vec2f(a * n.x, select(r, 1.0 - r, p.flip > 0.5) * n.y);
}
let a = (q.x / n.x - 0.5) * 6.283185307 + turn; let r = select(q.y / n.y, 1.0 - q.y / n.y, p.flip > 0.5) * reach; return c + vec2f(sin(a), -cos(a)) * r;""", edge="mirror", smooth=True,
     description="Bends the picture into a disc, which turns a wide view into a little planet", tags=("tiny planet", "circle", "tunnel"))

# --- Corner pin ----------------------------------------------------------------------------------
_CORNERS = (("tl", "Top left", (0.0, 0.0)), ("tr", "Top right", (1.0, 0.0)), ("br", "Bottom right", (1.0, 1.0)), ("bl", "Bottom left", (0.0, 1.0)))


def corner_matrix(p, ctx) -> np.ndarray | None:
    """3x3 from places in the result to places in the source, or None when the corners make no usable shape."""
    a, b = [], []
    for pid, _, (u, v) in _CORNERS:
        x, y = p[pid][0] * ctx.width, p[pid][1] * ctx.height
        a += [[u, v, 1, 0, 0, 0, -u * x, -v * x], [0, 0, 0, u, v, 1, -u * y, -v * y]]
        b += [x, y]
    try:
        m = np.append(np.linalg.solve(np.array(a, float), np.array(b, float)), 1).reshape(3, 3)
        if abs(np.linalg.det(m)) < 1e-6 * ctx.width * ctx.height:
            return None
        inv = np.diag((ctx.width, ctx.height, 1.0)) @ np.linalg.inv(m)
    except np.linalg.LinAlgError:
        return None
    # The bottom row must be positive inside the shape, so that nothing behind the viewer is drawn.
    mid = np.mean([p[c[0]] for c in _CORNERS], 0) * (ctx.width, ctx.height)
    s = inv[2] @ (*mid, 1)
    return inv / (np.abs(inv[2]).max() * (1 if s > 0 else -1)) if np.isfinite(inv).all() else None


def _pin(x, y, p, ctx):
    m = corner_matrix(p, ctx)
    if m is None:
        return np.full_like(x, 1e6), y
    z = m[2, 0] * x + m[2, 1] * y + m[2, 2]
    ok = z > 1e-6
    z = np.where(ok, z, 1)
    return np.where(ok, np.clip((m[0, 0] * x + m[0, 1] * y + m[0, 2]) / z, -8e5, 8e5), 1e6), np.clip((m[1, 0] * x + m[1, 1] * y + m[1, 2]) / z, -8e5, 8e5)


def _pin_uniforms(p, ctx):
    m = corner_matrix(p, ctx)
    m = np.zeros((3, 3)) if m is None else m
    return {f"m{i}": float(v) for i, v in enumerate(m.ravel())}


warp("distort.corner_pin", "Corner pin", tuple(ParamDef(i, n, "point", d, -2.0, 3.0, 0.001, group="Corners") for i, n, d in _CORNERS), _pin, """
let v = vec3f(q, 1.0); let z = dot(vec3f(p.m6, p.m7, p.m8), v); if (z <= 1e-6) { return vec2f(1e6, 0.0); }
return clamp(vec2f(dot(vec3f(p.m0, p.m1, p.m2), v), dot(vec3f(p.m3, p.m4, p.m5), v)) / z, vec2f(-8e5), vec2f(8e5));""",
     edge=None, smooth=True, uniforms=_pin_uniforms, names=tuple(f"m{i}" for i in range(9)),
     description="Moves each corner on its own, to place a picture on a screen or a wall",
     identity=lambda p: all(tuple(p[i]) == d for i, _, d in _CORNERS), tags=("perspective", "screen replacement", "four points"))

# --- Shake and gate weave ------------------------------------------------------------------------


def _smooth_noise(ctx, salt: int, t: float) -> float:
    """-1..1, slow and random in ``t``, the same for every render."""
    r = ctx.rng(salt, per_frame=False)
    f, ph, a = r.uniform(0.35, 1.0, 5) * (1, 1.6, 2.7, 4.1, 6.3), r.uniform(0, 2 * np.pi, 5), np.array((1, 0.6, 0.3, 0.12, 0.06))
    return math.tanh(float((np.sin(2 * np.pi * f * t + ph) * a).sum()) / 1.2)


def _shake_values(p, ctx):
    t = ctx.time * p["speed"]
    if p["style"] == "weave":  # film slips a little at every frame, and drifts slowly
        r = ctx.rng(5)
        jx, jy, ja = r.normal(0, 0.35, 3)
        x, y, a = (_smooth_noise(ctx, i, t * 0.4) * 0.8 + j for i, j in ((1, jx * 0.4), (2, jy), (3, ja)))
    else:
        x, y, a = (_smooth_noise(ctx, i, t) for i in (1, 2, 3))
    k = p["amount"] / 100
    x, y, a = x * px(ctx, p["move_x"]) * k, y * px(ctx, p["move_y"]) * k, math.radians(a * p["rotate"] * k)
    zoom = 1.0
    if p["hide_edges"]:
        w, h = ctx.width, ctx.height
        lim = max(p["amount"] / 100, 0) * 1.2
        turn = math.radians(abs(p["rotate"]) * lim)
        zoom = 1 + 2 * lim * max(px(ctx, p["move_x"]) / w, px(ctx, p["move_y"]) / h) + math.sin(min(turn, 1.0)) * max(w / h, h / w)
    return {"sx": x, "sy": y, "ck": math.cos(a) / zoom, "sk": math.sin(a) / zoom}


def _shake(x, y, p, ctx):
    v = _shake_values(p, ctx)
    cx, cy = ctx.width / 2, ctx.height / 2
    dx, dy = x - cx - v["sx"], y - cy - v["sy"]
    return cx + dx * v["ck"] + dy * v["sk"], cy - dx * v["sk"] + dy * v["ck"]


warp("distort.shake", "Camera shake", (
    fl("amount", "Amount", 100, 0, 400, 1, "%"),
    choice("style", "Style", "hand", (("hand", "Handheld"), ("weave", "Film gate weave")), tip="Gate weave is the small unsteadiness of a film projector"),
    fl("speed", "Speed", 1, 0, 20, 0.05), fl("move_x", "Sideways", 14, 0, 300, 0.5, "px"), fl("move_y", "Up and down", 14, 0, 300, 0.5, "px"),
    fl("rotate", "Turn", 0.5, 0, 20, 0.05, "deg"), flag("hide_edges", "Zoom to hide the edges", True)), _shake, """
let c = n * 0.5; let d = q - c - vec2f(p.sx, p.sy); return c + vec2f(d.x * p.ck + d.y * p.sk, -d.x * p.sk + d.y * p.ck);""", edge="mirror",
     uniforms=_shake_values, names=("sx", "sy", "ck", "sk"),
     description="Handheld movement or the slight wander of projected film, the same on every render",
     identity=lambda p: p["amount"] == 0, tags=("handheld", "earthquake", "gate weave", "wobble"))
