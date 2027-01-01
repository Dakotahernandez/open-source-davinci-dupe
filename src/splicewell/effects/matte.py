"""Mattes: greyscale pictures that say where a grading node works. White is on.

Shapes use fractions of the picture, so they fit any size: ``center`` (0.5, 0.5) is the middle,
``width`` and ``height`` are the shape's box as parts of the picture's width and height, and
softness is a part of the picture's height. The points of a free shape are inside that box,
-0.5 to 0.5 each way. A curved point also carries its two handles, as offsets from the point:
``(x, y, in_x, in_y, out_x, out_y)``.
"""

from __future__ import annotations

from functools import lru_cache
from math import cos, radians, sin

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter1d, zoom

from ..color import ops, wgsl
from ..color.images import file_key, load_image
from .registry import EffectDef, GpuEffect, GpuPass, ParamDef, register

F = np.float32

FINISH = (
    ParamDef("clean_black", "Clean black", "float", 0.0, 0.0, 0.9, 0.01, group="Refine", tooltip="Turns faint parts of the matte fully off"),
    ParamDef("clean_white", "Clean white", "float", 0.0, 0.0, 0.9, 0.01, group="Refine", tooltip="Turns nearly full parts fully on"),
    ParamDef("grow", "Grow or shrink", "float", 0.0, -32.0, 32.0, 0.5, "px", group="Refine"),
    ParamDef("blur", "Blur", "float", 0.0, 0.0, 100.0, 0.5, "px", group="Refine"),
    ParamDef("invert", "Invert", "bool", False, animatable=False, group="Refine"),
)


def _clean(m, p):
    if p["clean_black"] or p["clean_white"]:
        return np.clip((m - p["clean_black"]) / max(1 - p["clean_white"] - p["clean_black"], 1e-3), 0, 1)
    return m


def _grow_axis(m, r: float, axis: int):
    n = int(r)
    a = maximum_filter1d(m, 2 * n + 1, axis, mode="nearest") if n else m
    f = r - n
    return a + (maximum_filter1d(m, 2 * n + 3, axis, mode="nearest") - a) * f if f > 1e-3 else a


def finish(m: np.ndarray, p: dict, ctx) -> np.ndarray:
    m = _clean(m.astype(F, copy=False), p)
    r = abs(p["grow"]) * ctx.scale
    if r > 0.01:
        m = m if p["grow"] > 0 else 1 - m
        m = _grow_axis(_grow_axis(m, r, 1), r, 0)
        m = m if p["grow"] > 0 else 1 - m
    s = p["blur"] * ctx.scale / 2
    if s > 0.1:
        m = gaussian_filter(m, s, mode="nearest", truncate=2.5)
    return (1 - m if p["invert"] else m).astype(F, copy=False)


_GROW = """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let r = abs(p.grow) * ctx.scale; let n = i32(r); let flip = p.grow < 0.0; var a = 0.0; var b = 0.0;
  for (var i = -n - 1; i <= n + 1; i++) {
    var v = load(px + AXIS * i).r; if (flip) { v = 1.0 - v; }
    b = max(b, v); if (abs(i) <= n) { a = max(a, v); }
  }
  let v = mix(a, b, r - f32(n));
  return vec4f(select(v, 1.0 - v, flip));
}"""
_BLUR = """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let sig = p.blur * ctx.scale * 0.5 * ctx.out.x / ctx.size.x; let n = i32(ceil(sig * 2.5)); let d = AXIS / ctx.out; var s = 0.0; var t = 0.0;
  for (var i = -n; i <= n; i++) { let w = exp(-0.5 * f32(i * i) / (sig * sig)); s += samp(uv + d * f32(i)).r * w; t += w; }
  return vec4f(s / t);
}"""
_HALF = "fn effect(uv: vec2f, px: vec2i) -> vec4f { return samp(uv); }"
_INVERT = "fn effect(uv: vec2f, px: vec2i) -> vec4f { let m = samp(uv).r; return vec4f(select(m, 1.0 - m, p.invert > 0.5)); }"
_CLEAN = """
fn clean(m: f32) -> f32 {
  if (p.clean_black == 0.0 && p.clean_white == 0.0) { return m; }
  return clamp((m - p.clean_black) / max(1.0 - p.clean_white - p.clean_black, 1e-3), 0.0, 1.0);
}
"""


def finish_passes(raw: str):
    """``raw`` defines ``fn matte(uv, px) -> f32``. The passes that follow it match finish()."""
    alone = GpuPass(_CLEAN + raw + """
fn effect(uv: vec2f, px: vec2i) -> vec4f { let m = clean(matte(uv, px)); return vec4f(select(m, 1.0 - m, p.invert > 0.5)); }""")
    first = GpuPass(_CLEAN + raw + "\nfn effect(uv: vec2f, px: vec2i) -> vec4f { return vec4f(clean(matte(uv, px))); }")

    def passes(p, ctx):
        out = [first]
        if abs(p["grow"]) * ctx.scale > 0.01:
            out += [GpuPass(_GROW.replace("AXIS", a)) for a in ("vec2i(1, 0)", "vec2i(0, 1)")]
        s, k = p["blur"] * ctx.scale / 2, 1.0
        if s > 0.1:
            while s * k > 5 and k > 1 / 16:  # wide blurs run on a smaller picture, halved step by step
                k /= 2
                out.append(GpuPass(_HALF, k))
            out += [GpuPass(_BLUR.replace("AXIS", a), k) for a in ("vec2f(1.0, 0.0)", "vec2f(0.0, 1.0)")]
        return (alone,) if len(out) == 1 else (*out, GpuPass(_INVERT))

    return passes


# ---------------------------------------------------------------- qualifier


def _range(v, lo, hi, soft_lo, soft_hi):
    """1 inside lo..hi, falling to 0 over the soft widths. A range that starts at 0 or ends at 1 has no edge there."""
    m = 1.0
    if lo > 0:
        m = np.clip((v - lo) / max(soft_lo, 1e-3) + 1, 0, 1)
    if hi < 1:
        m = m * np.clip((hi - v) / max(soft_hi, 1e-3) + 1, 0, 1)
    return m


_RANGE_WGSL = """fn in_range(v: f32, lo: f32, hi: f32, slo: f32, shi: f32) -> f32 {
  var m = 1.0;
  if (lo > 0.0) { m = clamp((v - lo) / max(slo, 1e-3) + 1.0, 0.0, 1.0); }
  if (hi < 1.0) { m *= clamp((hi - v) / max(shi, 1e-3) + 1.0, 0.0, 1.0); }
  return m;
}
"""


def _qualifier(img, p, ctx):
    x = img[..., :3]
    m = np.ones(x.shape[:2], F)
    if p["hue_width"] < 360 or p["sat_low"] > 0 or p["sat_high"] < 1:
        h, c, mx = ops.hue_chroma(x)
        if p["hue_width"] < 360:
            d = np.abs((h * 360 - p["hue_center"] + 180) % 360 - 180)
            # Grey has no hue, so it is never picked by one.
            m = np.clip((p["hue_width"] / 2 - d) / max(p["hue_soft"], 0.1) + 1, 0, 1) * ops.smoothstep(0, 0.05, c)
        m = m * _range(ops.saturation(c, mx), p["sat_low"], p["sat_high"], p["sat_low_soft"], p["sat_high_soft"])
    m = m * _range(ops.luma(x), p["lum_low"], p["lum_high"], p["lum_low_soft"], p["lum_high_soft"])
    return finish(m, p, ctx)


def _span(name: str, label: str) -> tuple[ParamDef, ...]:
    return (ParamDef(f"{name}_low", "Low", "float", 0.0, 0.0, 1.0, 0.002, group=label),
            ParamDef(f"{name}_high", "High", "float", 1.0, 0.0, 1.0, 0.002, group=label),
            ParamDef(f"{name}_low_soft", "Low softness", "float", 0.05, 0.0, 1.0, 0.002, group=label),
            ParamDef(f"{name}_high_soft", "High softness", "float", 0.05, 0.0, 1.0, 0.002, group=label))


register(EffectDef(
    "matte.qualifier", "Colour range", "matte",
    (ParamDef("hue_center", "Centre", "float", 0.0, 0.0, 360.0, 0.5, "deg", group="Hue"),
     ParamDef("hue_width", "Width", "float", 360.0, 0.0, 360.0, 0.5, "deg", group="Hue", tooltip="360 takes every hue, and greys too"),
     ParamDef("hue_soft", "Softness", "float", 12.0, 0.0, 180.0, 0.5, "deg", group="Hue"),
     *_span("sat", "Saturation"), *_span("lum", "Brightness"), *FINISH),
    cpu=_qualifier,
    gpu=GpuEffect(finish_passes(wgsl.LUMA + wgsl.SSTEP + wgsl.HUE + _RANGE_WGSL + """
fn matte(uv: vec2f, px: vec2i) -> f32 {
  let x = load(px).rgb; let q = hue_chroma(x); var m = 1.0;
  if (p.hue_width < 360.0) {
    let t = (q.x * 360.0 - p.hue_center + 180.0) / 360.0; let d = abs((t - floor(t)) * 360.0 - 180.0);
    m = clamp((p.hue_width * 0.5 - d) / max(p.hue_soft, 0.1) + 1.0, 0.0, 1.0) * sstep(0.0, 0.05, q.y);
  }
  m *= in_range(saturation(q.y, q.z), p.sat_low, p.sat_high, p.sat_low_soft, p.sat_high_soft);
  return m * in_range(luma(x), p.lum_low, p.lum_high, p.lum_low_soft, p.lum_high_soft);
}""")),
    description="Picks parts of the picture by hue, saturation and brightness",
    tags=("key", "secondary", "hsl"),
))


def _luma_matte(img, p, ctx):
    y = ops.luma(img[..., :3])
    return finish(np.ones(y.shape, F) * _range(y, p["low"], p["high"], p["low_soft"], p["high_soft"]), p, ctx)


register(EffectDef(
    "matte.luma", "Brightness range", "matte",
    (ParamDef("low", "Low", "float", 0.5, 0.0, 1.0, 0.002),
     ParamDef("high", "High", "float", 1.0, 0.0, 1.0, 0.002),
     ParamDef("low_soft", "Low softness", "float", 0.1, 0.0, 1.0, 0.002),
     ParamDef("high_soft", "High softness", "float", 0.1, 0.0, 1.0, 0.002), *FINISH),
    cpu=_luma_matte,
    gpu=GpuEffect(finish_passes(wgsl.LUMA + _RANGE_WGSL + """
fn matte(uv: vec2f, px: vec2i) -> f32 { return in_range(luma(load(px).rgb), p.low, p.high, p.low_soft, p.high_soft); }""")),
    description="Picks the shadows, the middle or the highlights",
    tags=("key", "secondary"),
))


# ---------------------------------------------------------------- shapes

SHAPES = (("ellipse", "Ellipse"), ("rectangle", "Rectangle"), ("gradient", "Gradient"), ("polygon", "Straight lines"), ("bezier", "Curved line"))
CURVE_STEPS = 24
BLOCK = 16


def outline(kind: str, points, steps: int = CURVE_STEPS) -> np.ndarray:
    """The closed outline of a free shape as (n, 2) points in the shape's own box."""
    if len(points) < 2:
        return np.zeros((0, 2))
    q = np.array([[*map(float, pt), 0, 0, 0, 0][:6] for pt in points])
    if kind != "bezier":
        return q[:, :2]
    a, b = q, np.roll(q, -1, 0)
    t = (np.arange(steps) / steps)[None, :, None]
    p0, p3 = a[:, None, :2], b[:, None, :2]
    p1, p2 = p0 + a[:, None, 4:6], p3 + b[:, None, 2:4]
    u = 1 - t
    return (u**3 * p0 + 3 * u * u * t * p1 + 3 * u * t * t * p2 + t**3 * p3).reshape(-1, 2)


def shape_matrix(p: dict, w: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    """(2x2, offset) from the shape's own box (-0.5..0.5) to picture pixels, for overlays and tracking."""
    a = radians(p["rotation"])
    r = np.array([[cos(a), -sin(a)], [sin(a), cos(a)]])
    return r @ np.diag([p["width"] * w, p["height"] * h]), np.array([p["center"][0] * w, p["center"][1] * h])


def _polygon_px(p, w, h) -> np.ndarray:
    q = outline(p["shape"], p["points"])
    if len(q) < 3:
        return np.zeros((0, 2), F)
    m, o = shape_matrix(p, w, h)
    return (q @ m.T + o).astype(F)


def _polygon_distance(q: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Signed distance to a closed outline, negative inside."""
    best = np.full(x.shape, 1e18, F)
    inside = np.zeros(x.shape, bool)
    for (ax, ay), (bx, by) in zip(q, np.roll(q, -1, 0), strict=True):
        ex, ey = bx - ax, by - ay
        dx, dy = x - ax, y - ay
        t = np.clip((dx * ex + dy * ey) / max(ex * ex + ey * ey, 1e-12), 0, 1)
        best = np.minimum(best, (dx - ex * t) ** 2 + (dy - ey * t) ** 2)
        if ay != by:
            inside ^= ((ay <= y) != (by <= y)) & (x < ax + dy * (ex / ey))
    d = np.sqrt(best)
    return np.where(inside, -d, d)


def _edges(p, h: float) -> tuple[float, float]:
    """Pixels inside and outside the line over which the matte changes: a hard edge still spans one pixel."""
    a, b = max(p["soft_in"], 0) * h, max(p["soft_out"], 0) * h
    pad = max(0.0, 1 - a - b) / 2
    return a + pad, b + pad


def _shape_polygon(p, w: int, h: int) -> np.ndarray:
    """Exact near the line. Blocks of pixels that lie wholly on one side of it are filled in one go."""
    q = _polygon_px(p, w, h)
    if not len(q):
        return np.zeros((h, w), F)
    a, b = _edges(p, h)
    bw, bh = -(-w // BLOCK), -(-h // BLOCK)
    cx, cy = np.meshgrid(np.arange(bw, dtype=F) * BLOCK + BLOCK / 2, np.arange(bh, dtype=F) * BLOCK + BLOCK / 2)
    d = _polygon_distance(q, cx, cy)
    reach = BLOCK * 0.7072
    out = np.repeat(np.repeat((d < 0).astype(F), BLOCK, 0), BLOCK, 1)
    near = np.argwhere((d < b + reach) & (d > -a - reach))
    if len(near):
        o = np.arange(BLOCK, dtype=F) + 0.5
        x = near[:, 1, None, None] * F(BLOCK) + o[None, None, :]
        y = near[:, 0, None, None] * F(BLOCK) + o[None, :, None]
        x, y = np.broadcast_arrays(x, y)
        m = _ramp(_polygon_distance(q, x, y), a, b)
        tiles = out.reshape(bh, BLOCK, bw, BLOCK).transpose(0, 2, 1, 3).copy()
        tiles[near[:, 0], near[:, 1]] = m
        out = tiles.transpose(0, 2, 1, 3).reshape(bh * BLOCK, bw * BLOCK)
    return out[:h, :w]


def _ramp(d, a: float, b: float):
    t = np.clip((b - d) / (a + b), 0, 1)
    return (t * t * (3 - 2 * t)).astype(F, copy=False)


def _shape(img, p, ctx):
    h, w = img.shape[:2]
    kind = p["shape"]
    if kind in ("polygon", "bezier"):
        m = _shape_polygon(p, w, h)
    else:
        a = radians(p["rotation"])
        c, s = cos(a), sin(a)
        dx = np.arange(w, dtype=F) + 0.5 - p["center"][0] * w
        dy = (np.arange(h, dtype=F) + 0.5 - p["center"][1] * h)[:, None]
        x, y = np.abs(dx * c + dy * s), dy * c - dx * s
        rx, ry = max(abs(p["width"]) * w / 2, 0.01), max(abs(p["height"]) * h / 2, 0.01)
        if kind == "gradient":
            t = np.clip(0.5 - y / (2 * ry), 0, 1)
            m = t * t * (3 - 2 * t)
        else:
            y = np.abs(y)
            if kind == "ellipse":
                k = np.sqrt((x / rx) ** 2 + (y / ry) ** 2)
                g = np.sqrt((x / (rx * rx)) ** 2 + (y / (ry * ry)) ** 2)
                d = np.maximum(k * (k - 1) / np.maximum(g, 1e-9), -min(rx, ry))
            else:
                r = min(max(p["corner"], 0), 1) * min(rx, ry)
                qx, qy = x - rx + r, y - ry + r
                d = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2) + np.minimum(np.maximum(qx, qy), 0) - r
            m = _ramp(d, *_edges(p, h))
    m = m * p["strength"]
    return (1 - m if p["invert"] else m).astype(F, copy=False)


def _shape_tables(p, ctx):
    if p["shape"] in ("polygon", "bezier"):
        q = _polygon_px(p, ctx.width, ctx.height)
        if len(q):
            return {"pts": q}
    return {"pts": np.zeros(1, F)}


register(EffectDef(
    "matte.shape", "Shape", "matte",
    (ParamDef("shape", "Shape", "choice", "ellipse", choices=SHAPES, animatable=False),
     ParamDef("center", "Centre", "point", (0.5, 0.5), -1.0, 2.0, 0.001, group="Place"),
     ParamDef("width", "Width", "float", 0.5, 0.0, 4.0, 0.002, group="Place", tooltip="As a part of the picture's width"),
     ParamDef("height", "Height", "float", 0.5, 0.0, 4.0, 0.002, group="Place", tooltip="As a part of the picture's height"),
     ParamDef("rotation", "Rotation", "float", 0.0, -360.0, 360.0, 0.5, "deg", group="Place"),
     ParamDef("corner", "Round corners", "float", 0.0, 0.0, 1.0, 0.01, group="Edge", tooltip="For rectangles"),
     ParamDef("soft_in", "Softness inside", "float", 0.05, 0.0, 1.0, 0.002, group="Edge"),
     ParamDef("soft_out", "Softness outside", "float", 0.05, 0.0, 1.0, 0.002, group="Edge"),
     ParamDef("points", "Points", "data", (), group="Edge"),
     ParamDef("strength", "Strength", "float", 1.0, 0.0, 1.0, 0.01),
     ParamDef("invert", "Invert", "bool", False, animatable=False)),
    cpu=_shape,
    gpu=GpuEffect((GpuPass("""
fn poly(q: vec2f) -> f32 {
  let n = i32(arrayLength(&b_pts)) / 2; var best = 1e18; var inside = false;
  if (n < 3) { return 1e6; }
  var a = vec2f(tab_pts(n * 2 - 2), tab_pts(n * 2 - 1));
  for (var i = 0; i < n; i++) {
    let b = vec2f(tab_pts(i * 2), tab_pts(i * 2 + 1)); let e = b - a; let d = q - a;
    let r = d - e * clamp(dot(d, e) / max(dot(e, e), 1e-12), 0.0, 1.0); best = min(best, dot(r, r));
    if ((a.y <= q.y) != (b.y <= q.y)) { if (q.x < a.x + d.y * e.x / e.y) { inside = !inside; } }
    a = b;
  }
  return select(sqrt(best), -sqrt(best), inside);
}
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let at = vec2f(px) + 0.5; let ang = radians(p.rotation); let c = cos(ang); let s = sin(ang);
  let q = at - p.center * ctx.size; let v = vec2f(q.x * c + q.y * s, q.y * c - q.x * s);
  let r = max(abs(vec2f(p.width, p.height)) * ctx.size * 0.5, vec2f(0.01)); let k = i32(p.shape); var m = 0.0;
  if (k == 2) { m = clamp(0.5 - v.y / (2.0 * r.y), 0.0, 1.0); }
  else {
    var d = 0.0;
    if (k == 0) {
      let l = length(v / r); d = max(l * (l - 1.0) / max(length(v / (r * r)), 1e-9), -min(r.x, r.y));
    } else if (k == 1) {
      let cr = clamp(p.corner, 0.0, 1.0) * min(r.x, r.y); let o = abs(v) - r + cr;
      d = length(max(o, vec2f(0.0))) + min(max(o.x, o.y), 0.0) - cr;
    } else { d = poly(at); }
    var a = max(p.soft_in, 0.0) * ctx.size.y; var b = max(p.soft_out, 0.0) * ctx.size.y; let pad = max(0.0, 1.0 - a - b) * 0.5;
    a += pad; b += pad;
    m = clamp((b - d) / (a + b), 0.0, 1.0);
  }
  m = m * m * (3.0 - 2.0 * m) * p.strength;
  return vec4f(select(m, 1.0 - m, p.invert > 0.5));
}"""),), tables=_shape_tables, table_names=("pts",)),
    description="Limits a grade to an ellipse, a rectangle, a gradient or a shape you draw",
    tags=("mask", "window", "vignette", "secondary"),
))


# ---------------------------------------------------------------- picture as a matte

CHANNEL_CHOICES = (("luma", "Brightness"), ("alpha", "Transparency"), ("red", "Red"), ("green", "Green"), ("blue", "Blue"))
MAX_SIDE = 2048


@lru_cache(maxsize=8)
def _channel(key: tuple, channel: str) -> np.ndarray | None:
    img = load_image(key[0])
    if img is None:
        return None
    a = ops.luma(img[..., :3]) if channel == "luma" else img[..., {"red": 0, "green": 1, "blue": 2, "alpha": 3}[channel]]
    k = MAX_SIDE / max(a.shape)
    if k < 1:
        a = zoom(gaussian_filter(a, 0.4 / k), k, order=1, grid_mode=True, mode="nearest")
    a = np.ascontiguousarray(a, F)
    a.flags.writeable = False
    return a


def _matte_picture(p) -> np.ndarray | None:
    key = file_key(p["file"]) if p["file"] else None
    return _channel(key, p["channel"]) if key else None


def _image_scale(a: np.ndarray, p, w: int, h: int) -> tuple[float, float]:
    """Matte pixels for each picture pixel, across and down."""
    ah, aw = a.shape
    sx, sy = aw / w, ah / h
    if p["fit"] == "fill":
        sx = sy = min(sx, sy)
    elif p["fit"] == "fit":
        sx = sy = max(sx, sy)
    return sx, sy


def _image_matte(img, p, ctx):
    h, w = img.shape[:2]
    a = _matte_picture(p)
    if a is None:
        return np.ones((h, w), F)
    ah, aw = a.shape
    sx, sy = _image_scale(a, p, w, h)
    u = (np.arange(w) + 0.5 - w / 2) * sx + aw / 2
    v = (np.arange(h) + 0.5 - h / 2) * sy + ah / 2

    def axis(t, n):
        q = np.clip(t - 0.5, 0, n - 1)
        i = np.minimum(q.astype(np.int32), max(n - 2, 0))
        return i, np.minimum(i + 1, n - 1), (q - i).astype(F), (t >= 0) & (t <= n)

    x0, x1, fx, okx = axis(u, aw)
    y0, y1, fy, oky = axis(v, ah)
    rows0, rows1 = a[y0], a[y1]
    rows = rows0 + (rows1 - rows0) * fy[:, None]
    m = rows[:, x0] * (1 - fx) + rows[:, x1] * fx
    return finish(m * (oky[:, None] & okx[None, :]), p, ctx)


def _image_tables(p, ctx):
    a = _matte_picture(p)
    if a is None:
        return {"info": np.zeros(4, F), "pic": np.zeros(1, F)}
    sx, sy = _image_scale(a, p, ctx.width, ctx.height)
    return {"info": F([a.shape[1], a.shape[0], sx, sy]), "pic": a}


register(EffectDef(
    "matte.image", "Picture matte", "matte",
    (ParamDef("file", "Picture", "file", "", animatable=False),
     ParamDef("channel", "Use", "choice", "luma", choices=CHANNEL_CHOICES, animatable=False),
     ParamDef("fit", "Size", "choice", "stretch", choices=(("stretch", "Stretch"), ("fit", "Fit inside"), ("fill", "Fill")), animatable=False),
     *FINISH),
    cpu=_image_matte,
    gpu=GpuEffect(finish_passes("""
fn pic(x: i32, y: i32, w: i32) -> f32 { return tab_pic(y * w + x); }
fn matte(uv: vec2f, px: vec2i) -> f32 {
  let n = vec2f(tab_info(0), tab_info(1)); if (n.x < 1.0) { return 1.0; }
  let t = (vec2f(px) + 0.5 - ctx.size * 0.5) * vec2f(tab_info(2), tab_info(3)) + n * 0.5;
  if (any(t < vec2f(0.0)) || any(t > n)) { return 0.0; }
  let q = clamp(t - 0.5, vec2f(0.0), n - 1.0); let i = min(vec2i(q), max(vec2i(n) - 2, vec2i(0))); let f = q - vec2f(i);
  let j = min(i + 1, vec2i(n) - 1); let w = i32(n.x);
  return mix(mix(pic(i.x, i.y, w), pic(j.x, i.y, w), f.x), mix(pic(i.x, j.y, w), pic(j.x, j.y, w), f.x), f.y);
}"""), tables=_image_tables, table_names=("info", "pic")),
    description="Uses a still picture as the matte. White is on",
    tags=("mask", "external"),
))
