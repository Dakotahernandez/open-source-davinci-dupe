"""Blurs. Radii are at timeline size, and a Gaussian's radius is twice its sigma."""

from __future__ import annotations

import math

import numpy as np

from ._lib import (
    box_kernel,
    centre_param,
    choice,
    conv_axis,
    edge_param,
    fl,
    flag,
    gauss,
    gauss_gpu,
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

# --- Gaussian and box ----------------------------------------------------------------------------

_KEEP = flag("keep_alpha", "Keep the outline", tip="Blur the colour only and leave transparency as it is")
_LINK = flag("linked", "Same both ways", True, tip="Use the horizontal amount for the vertical one too")


def _xy(p, a, b):
    return p[a], p[a] if p["linked"] else p[b]


def _sigmas(p, ctx):
    x, y = _xy(p, "radius_x", "radius_y")
    return max(px(ctx, x), 0) / 2, max(px(ctx, y), 0) / 2


def _finish(img, pm, p):
    out = unpremul(pm)
    if p["keep_alpha"]:
        out[..., 3] = img[..., 3]
    return out


register(EffectDef(
    "blur.gaussian", "Gaussian blur", "blur",
    (fl("radius_x", "Horizontal", 20, 0, 500, 0.5, "px", tip="How far the blur reaches sideways"),
     fl("radius_y", "Vertical", 20, 0, 500, 0.5, "px", tip="How far the blur reaches up and down"),
     _LINK, edge_param(), _KEEP),
    cpu=lambda img, p, ctx: _finish(img, gauss(premul(img), *_sigmas(p, ctx), p["edge"]), p),
    gpu=gauss_gpu(_sigmas, lambda p: p["edge"], fin="""
fn fin(b: vec4f, uv: vec2f, px: vec2i) -> vec4f {
  let c = fx_un(b); return vec4f(c.rgb, select(c.a, load0(px).a, p.keep_alpha > 0.5));
}
"""),
    description="A smooth, even blur",
    identity=lambda p: max(_xy(p, "radius_x", "radius_y")) <= 0,
    tags=("soften", "defocus"),
))


def _box_sizes(p, ctx):
    x, y = _xy(p, "size_x", "size_y")
    return max(px(ctx, x), 1.0), max(px(ctx, y), 1.0)


# One pass reads at most 65 pixels each way: wider boxes are split into groups and a comb of groups.
_BOX_TAPS = 32


def _box_axis(pm, size, axis, edge):
    if size <= 1.001:
        return pm
    if size <= 2 * _BOX_TAPS:
        return conv_axis(pm, box_kernel(size), axis, edge)
    group = size / _BOX_TAPS
    pm = conv_axis(pm, box_kernel(group), axis, edge)
    x, y = pixels(*pm.shape[:2])
    out = 0
    for i in range(_BOX_TAPS):
        d = (i + 0.5 - _BOX_TAPS / 2) * group
        out = out + (samp(pm, x + d, y, edge) if axis == 1 else samp(pm, x, y + d, edge))
    return out / _BOX_TAPS


def _box(img, p, ctx):
    sx, sy = _box_sizes(p, ctx)
    pm = premul(img)
    for _ in range(int(p["passes"])):
        pm = _box_axis(_box_axis(pm, sx, 1, p["edge"]), sy, 0, p["edge"])
    return _finish(img, pm, p)


def _box_code(axis: str, comb: bool) -> str:
    size = f"p.b{axis}"
    unit = "vec2f(1.0, 0.0)" if axis == "x" else "vec2f(0.0, 1.0)"
    if comb:
        return f"""
fn effect(uv: vec2f, px: vec2i) -> vec4f {{
  var s = vec4f(0.0); let q = uv * ctx.size;
  for (var i = 0; i < {_BOX_TAPS}; i++) {{ s += fx_pat(q + {unit} * (f32(i) + 0.5 - {_BOX_TAPS / 2}) * {size} / {_BOX_TAPS}.0, ctx.size, p.edge); }}
  return s / {_BOX_TAPS}.0;
}}"""
    return f"""
fn effect(uv: vec2f, px: vec2i) -> vec4f {{
  let size = max(select({size}, {size} / {_BOX_TAPS}.0, {size} > {2 * _BOX_TAPS}.0), 1.0);
  let r = i32(ceil(size * 0.5 - 0.5)); var s = vec4f(0.0); var t = 0.0; let q = uv * ctx.size;
  for (var i = -r; i <= r; i++) {{
    let w = clamp(size * 0.5 + 0.5 - abs(f32(i)), 0.0, 1.0); s += w * fx_pat(q + {unit} * f32(i), ctx.size, p.edge); t += w;
  }}
  return s / t;
}}"""


_TO_PM = "fn effect(uv: vec2f, px: vec2i) -> vec4f { return fx_pm(load(px)); }"
_FROM_PM = "fn effect(uv: vec2f, px: vec2i) -> vec4f { let c = fx_un(load(px)); return vec4f(c.rgb, select(c.a, load0(px).a, p.keep_alpha > 0.5)); }"


def _box_passes(p, ctx):
    sx, sy = _box_sizes(p, ctx)
    out = [shader(_TO_PM)]
    for _ in range(int(p["passes"])):
        for axis, s in (("x", sx), ("y", sy)):
            if s > 1.001:
                out.append(shader(_box_code(axis, False)))
            if s > 2 * _BOX_TAPS:
                out.append(shader(_box_code(axis, True)))
    return (*out, shader(_FROM_PM))


register(EffectDef(
    "blur.box", "Box blur", "blur",
    (fl("size_x", "Width", 20, 0, 500, 0.5, "px"), fl("size_y", "Height", 20, 0, 500, 0.5, "px"), _LINK,
     choice("passes", "Smoothness", "1", (("1", "Hard box"), ("2", "Smoother"), ("3", "Smoothest"))), edge_param(), _KEEP),
    cpu=_box,
    gpu=GpuEffect(_box_passes, uniforms=lambda p, ctx: dict(zip(("bx", "by"), _box_sizes(p, ctx), strict=True)), uniform_names=("bx", "by")),
    description="An even average of a rectangle around each pixel",
    identity=lambda p: max(_xy(p, "size_x", "size_y")) <= 1,
    tags=("average",),
))

# --- Blurs along a path. A short comb smooths the gaps of a longer one, so 12 + 32 reads look like 384. ---

_N1, _N2 = 12, 32


def _path(img, where, edge, keep):
    """Average along ``where(t) -> (x, y)``, with t from -0.5 to 0.5 along the path."""
    pm = premul(img)
    for n, width in ((_N1, 1 / _N2), (_N2, 1.0)):
        out = 0
        for i in range(n):
            out = out + samp(pm, *where(((i + 0.5) / n - 0.5) * width), edge)
        pm = out / n
    out = unpremul(pm)
    if keep:
        out[..., 3] = img[..., 3]
    return out


def _path_gpu(where: str, uniforms, names) -> GpuEffect:
    """``where`` is the body of fn at(q: vec2f, t: f32) -> vec2f, both in pixels."""
    fn = f"fn at(q: vec2f, t: f32) -> vec2f {{ {where} }}\n"
    first = f"""
fn effect(uv: vec2f, px: vec2i) -> vec4f {{
  var s = vec4f(0.0); let q = uv * ctx.size;
  for (var i = 0; i < {_N1}; i++) {{ s += fx_at(at(q, ((f32(i) + 0.5) / {_N1}.0 - 0.5) / {_N2}.0), ctx.size, p.edge); }}
  return s / {_N1}.0;
}}"""
    second = f"""
fn effect(uv: vec2f, px: vec2i) -> vec4f {{
  var s = vec4f(0.0); let q = uv * ctx.size;
  for (var i = 0; i < {_N2}; i++) {{ s += fx_pat(at(q, (f32(i) + 0.5) / {_N2}.0 - 0.5), ctx.size, p.edge); }}
  let c = fx_un(s / {_N2}.0);
  return vec4f(c.rgb, select(c.a, load0(px).a, p.keep_alpha > 0.5));
}}"""
    return GpuEffect((shader(fn + first), shader(fn + second)), uniforms=uniforms, uniform_names=names)


def _dir_uniforms(p, ctx):
    a, n = math.radians(p["angle"]), px(ctx, p["length"])
    dx, dy = math.cos(a) * n, math.sin(a) * n
    k = 0.0 if p["centered"] else 0.25  # the two passes share one path, so each takes half of a one-sided shift
    return {"dx": dx, "dy": dy, "ox": -k * dx, "oy": -k * dy}


def _directional(img, p, ctx):
    u = _dir_uniforms(p, ctx)
    x, y = pixels(*img.shape[:2])
    return _path(img, lambda t: (x + u["ox"] + t * u["dx"], y + u["oy"] + t * u["dy"]), p["edge"], p["keep_alpha"])


register(EffectDef(
    "blur.directional", "Motion blur", "blur",
    (fl("length", "Length", 60, 0, 1000, 1, "px"), fl("angle", "Angle", 0, -180, 180, 0.5, "deg"),
     flag("centered", "Blur both ways", True, tip="Off smears one way only, like a trail"), edge_param(), _KEEP),
    cpu=_directional,
    gpu=_path_gpu("return q + vec2f(p.ox, p.oy) + t * vec2f(p.dx, p.dy);", _dir_uniforms, ("ox", "oy", "dx", "dy")),
    description="A smear along one direction, as if the camera moved",
    identity=lambda p: p["length"] <= 0,
    tags=("directional", "smear", "speed"),
))


def _center(p, ctx):
    return p["center"][0] * ctx.width, p["center"][1] * ctx.height


def _radial(img, p, ctx):
    cx, cy = _center(p, ctx)
    x, y = pixels(*img.shape[:2])
    x, y, a = x - cx, y - cy, math.radians(p["angle"])

    def at(t):
        c, s = math.cos(a * t), math.sin(a * t)
        return cx + x * c - y * s, cy + x * s + y * c

    return _path(img, at, p["edge"], p["keep_alpha"])


register(EffectDef(
    "blur.radial", "Spin blur", "blur",
    (fl("angle", "Amount", 15, 0, 180, 0.5, "deg", tip="How far the picture turns during the blur"), centre_param(), edge_param(), _KEEP),
    cpu=_radial,
    gpu=_path_gpu("let c = p.center * ctx.size; let a = p.rad * t; let v = q - c; let k = cos(a); let s = sin(a); return c + vec2f(v.x * k - v.y * s, v.x * s + v.y * k);",
                  lambda p, ctx: {"rad": math.radians(p["angle"])}, ("rad",)),
    description="A blur that turns around a point",
    identity=lambda p: p["angle"] <= 0,
    tags=("radial", "rotate"),
))


def _zoom(img, p, ctx):
    cx, cy = _center(p, ctx)
    x, y = pixels(*img.shape[:2])
    k = math.log1p(p["amount"] / 100)

    def at(t):
        s = math.exp(k * t)
        return cx + (x - cx) * s, cy + (y - cy) * s

    return _path(img, at, p["edge"], p["keep_alpha"])


register(EffectDef(
    "blur.zoom", "Zoom blur", "blur",
    (fl("amount", "Amount", 25, 0, 200, 0.5, "%", tip="How much the picture grows during the blur"), centre_param(), edge_param(), _KEEP),
    cpu=_zoom,
    gpu=_path_gpu("let c = p.center * ctx.size; return c + (q - c) * exp(p.k * t);", lambda p, ctx: {"k": math.log1p(p["amount"] / 100)}, ("k",)),
    description="A blur that streaks out from a point",
    identity=lambda p: p["amount"] <= 0,
    tags=("radial", "speed", "burst"),
))

# --- Lens blur and tilt-shift: a small disc, then a spiral of that disc, in linear light ----------

_L1, _L2 = 16, 72
_GOLDEN = math.pi * (3 - math.sqrt(5))
_BLADES = {"circle": 0, "pentagon": 5, "hexagon": 6, "octagon": 8}


def _spiral(n: int, blades: int, turn: float) -> np.ndarray:
    """(n, 3): x, y and weight of points that fill a disc or a polygon evenly."""
    i = np.arange(n)
    r, a = np.sqrt((i + 0.5) / n), i * _GOLDEN
    k = np.ones(n)
    if blades:
        step = 2 * math.pi / blades
        k = math.cos(step / 2) / np.cos((a - turn) % step - step / 2)
        k /= math.sqrt(blades * math.sin(step) / (2 * math.pi))  # same area as the disc
    return np.stack([r * k * np.cos(a), r * k * np.sin(a), k * k], 1)


def _to_light(img, gain, threshold):
    """Linear light, stretched above the threshold so that bright spots outweigh what is around them.

    _from_light undoes the stretch, so an evenly bright area keeps its brightness.
    """
    rgb, t = img[..., :3], threshold**2.2
    lin = np.sign(rgb) * np.abs(rgb) ** 2.2
    m = lin.max(-1, keepdims=True)
    lin = lin * (1 + 6 * gain * np.maximum(m - t, 0) ** 2 / np.maximum(m, 1e-6))
    return with_alpha(lin * img[..., 3:4], img[..., 3])


def _from_light(pm, gain, threshold):
    out, t = unpremul(pm), threshold**2.2
    rgb, g = out[..., :3], 6 * gain
    if g > 0:
        m = rgb.max(-1, keepdims=True)
        over = np.maximum(m - t, 0)
        rgb = np.where(over > 0, rgb * (t + 2 * over / (1 + np.sqrt(1 + 4 * g * over))) / np.maximum(m, 1e-6), rgb)
    out[..., :3] = np.sign(rgb) * np.abs(rgb) ** (1 / 2.2)
    return out


def _bokeh(img, radius, p, ctx):
    """``radius`` is a number or an (h, w) array of pixels."""
    h, w = img.shape[:2]
    x, y = pixels(h, w)
    pm = _to_light(img, p["highlights"], p["threshold"])
    turn = math.radians(p.get("rotation", 0.0))
    for pts, size in ((_spiral(_L1, 0, 0), 0.12), (_spiral(_L2, _BLADES[p["shape"]], turn), 0.94)):
        out, total = 0, 0.0
        for dx, dy, k in pts:
            out = out + samp(pm, x + (radius * size * dx).astype(np.float32) if np.ndim(radius) else x + radius * size * dx,
                             y + (radius * size * dy).astype(np.float32) if np.ndim(radius) else y + radius * size * dy, p["edge"]) * np.float32(k)
            total += k
        pm = out / total
    return _from_light(pm, p["highlights"], p["threshold"])


_LIGHT = """
fn to_light(c: vec4f) -> vec4f {
  let v = sign(c.rgb) * pow(abs(c.rgb), vec3f(2.2)); let m = max(max(v.r, v.g), v.b);
  let o = max(m - pow(p.threshold, 2.2), 0.0);
  return vec4f(v * (1.0 + 6.0 * p.highlights * o * o / max(m, 1e-6)) * c.a, c.a);
}
fn from_light(b: vec4f) -> vec4f {
  let c = fx_un(b); let t = pow(p.threshold, 2.2); let m = max(max(c.r, c.g), c.b); let o = max(m - t, 0.0);
  let v = select(c.rgb, c.rgb * (t + 2.0 * o / (1.0 + sqrt(1.0 + 24.0 * p.highlights * o))) / max(m, 1e-6), o > 0.0);
  return vec4f(sign(v) * pow(abs(v), vec3f(1.0 / 2.2)), c.a);
}
"""


def _bokeh_gpu(radius: str, uniforms, names, half) -> GpuEffect:
    """``radius`` is WGSL for the radius at q (pixels of the drawn picture). ``half`` says when to work at half size."""

    def comb(tab, n, size):
        return f"""
{radius}
fn effect(uv: vec2f, px: vec2i) -> vec4f {{
  let q = uv * vec2f(p.fw, p.fh); let r = radius_at(q) * {size}; let k = vec2f(p.fw, p.fh) / vec2f(p.sw, p.sh);
  var s = vec4f(0.0); var t = 0.0;
  for (var i = 0; i < {n}; i++) {{
    let w = tab_{tab}(i * 3 + 2);
    s += w * fx_pat((q + r * vec2f(tab_{tab}(i * 3), tab_{tab}(i * 3 + 1))) / k, vec2f(p.sw, p.sh), p.edge); t += w;
  }}
  return s / t;
}}"""

    def passes(p, ctx):
        k = 0.5 if half(p, ctx) else 1.0
        if k == 1:
            first = shader(_LIGHT + "fn effect(uv: vec2f, px: vec2i) -> vec4f { return to_light(load(px)); }")
        else:
            first = shader(_LIGHT + """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let i = vec2i(round(uv * vec2f(p.fw, p.fh)));
  return 0.25 * (to_light(load(i)) + to_light(load(i - vec2i(1, 0))) + to_light(load(i - vec2i(0, 1))) + to_light(load(i - vec2i(1, 1))));
}""", 0.5)
        end = _LIGHT + radius + """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let c = from_light(samp(uv)); if (p.sw == p.fw) { return c; }
  let r = radius_at(uv * vec2f(p.fw, p.fh));
  let t = clamp(r * 0.5 - 0.5, 0.0, 1.0);  // sharp parts come from the full-size picture
  return fx_un(mix(fx_pm(load0(px)), fx_pm(c), t));
}"""
        return first, shader(comb("small", _L1, 0.12), k), shader(comb("big", _L2, 0.94), k), shader(end)

    def uni(p, ctx):
        k = 0.5 if half(p, ctx) else 1.0
        return {**uniforms(p, ctx), "fw": float(ctx.width), "fh": float(ctx.height),
                "sw": float(max(1, round(ctx.width * k))), "sh": float(max(1, round(ctx.height * k)))}

    def tables(p, ctx):
        return {"small": _spiral(_L1, 0, 0).astype(np.float32).ravel(),
                "big": _spiral(_L2, _BLADES[p["shape"]], math.radians(p.get("rotation", 0.0))).astype(np.float32).ravel()}

    return GpuEffect(passes, tables=tables, table_names=("small", "big"), uniforms=uni, uniform_names=(*names, "fw", "fh", "sw", "sh"))


_SHAPE = choice("shape", "Iris shape", "circle", (("circle", "Circle"), ("pentagon", "Pentagon"), ("hexagon", "Hexagon"), ("octagon", "Octagon")), "Iris")
_HILITE = (fl("highlights", "Highlight boost", 2, 0, 10, 0.05, "", "Highlights", "Makes bright spots bloom into visible discs"),
           fl("threshold", "Highlight level", 0.75, 0, 1, 0.01, "", "Highlights", "How bright a spot must be to get the boost"))

register(EffectDef(
    "blur.lens", "Lens blur", "blur",
    (fl("radius", "Radius", 24, 0, 200, 0.5, "px"), _SHAPE,
     fl("rotation", "Iris rotation", 0, -180, 180, 1, "deg", "Iris"), *_HILITE, edge_param()),
    cpu=lambda img, p, ctx: _bokeh(img, px(ctx, p["radius"]), p, ctx),
    gpu=_bokeh_gpu("fn radius_at(q: vec2f) -> f32 { return p.radius * ctx.scale; }", lambda p, ctx: {}, (),
                   lambda p, ctx: px(ctx, p["radius"]) > 20),
    description="An out-of-focus lens, where bright spots turn into discs",
    identity=lambda p: p["radius"] <= 0,
    tags=("bokeh", "defocus", "iris"),
))


def _tilt_radius(p, ctx):
    cx, cy = _center(p, ctx)
    x, y = pixels(ctx.height, ctx.width)
    a = math.radians(p["angle"])
    d = np.abs(-(x - cx) * math.sin(a) + (y - cy) * math.cos(a)) / ctx.height
    return (smoothstep(p["band"] / 2, p["band"] / 2 + max(p["falloff"], 1e-3), d) * px(ctx, p["radius"])).astype(np.float32)


register(EffectDef(
    "blur.tilt", "Tilt-shift", "blur",
    (fl("radius", "Blur radius", 18, 0, 100, 0.5, "px"), centre_param("Focus point"),
     fl("angle", "Angle", 0, -180, 180, 0.5, "deg", "Focus"),
     fl("band", "Sharp band", 0.18, 0, 1, 0.005, "", "Focus", "Height of the sharp band as a part of the picture height"),
     fl("falloff", "Falloff", 0.3, 0.01, 1, 0.005, "", "Focus", "Distance over which the blur builds up"),
     _SHAPE, *_HILITE, edge_param()),
    cpu=lambda img, p, ctx: _bokeh(img, _tilt_radius(p, ctx), p, ctx),
    gpu=_bokeh_gpu("""
fn radius_at(q: vec2f) -> f32 {
  let v = q - p.center * vec2f(p.fw, p.fh);
  let d = abs(-v.x * p.sn + v.y * p.cs) / p.fh;
  return fx_smooth(p.band * 0.5, p.band * 0.5 + max(p.falloff, 1e-3), d) * p.radius * ctx.scale;
}""", lambda p, ctx: {"sn": math.sin(math.radians(p["angle"])), "cs": math.cos(math.radians(p["angle"]))}, ("sn", "cs"),
                   lambda p, ctx: px(ctx, p["radius"]) > 20),
    description="Keeps a band in focus and blurs the rest, which makes scenes look like miniatures",
    identity=lambda p: p["radius"] <= 0,
    tags=("miniature", "focus", "bokeh"),
))
