"""Shadows, borders, frame shapes and burnt-in text."""

from __future__ import annotations

import math

import numpy as np

from ..model.timecode import format_tc, parse_tc
from ._lettering import text_mask
from ._lib import (
    choice,
    colour,
    fl,
    flag,
    gauss,
    gauss_gpu,
    halve,
    pixels,
    premul,
    px,
    samp,
    shader,
    single,
    unpremul,
)
from .registry import EffectDef, GpuEffect, ParamDef, register


def _over(top, under):
    return top + under * (1 - top[..., 3:])


def _tint(color, a):
    """A pm layer of one colour with coverage ``a``."""
    k = (a * color[3])[..., None]
    return (np.array((*color[:3], 1), np.float32) * k).astype(np.float32)


# --- Drop shadow ---------------------------------------------------------------------------------

_ROOM = fl("room", "Make room", 0, 0, 60, 0.5, "%", tip="Shrinks the picture so that there is space around it. Scale the clip up to make up for it")


def _shadow_sigma(p, ctx):
    return (max(px(ctx, p["softness"]), 0) / 2,) * 2


def _shadow_uniforms(p, ctx):
    a, d = math.radians(p["angle"]), px(ctx, p["distance"])
    return {"ox": math.cos(a) * d, "oy": math.sin(a) * d, "zoom": 1 / (1 - p["room"] / 100)}


def _shadow(img, p, ctx):
    u = _shadow_uniforms(p, ctx)
    h, w = img.shape[:2]
    x, y = pixels(h, w)
    pm = premul(img)
    s = samp(pm[..., 3], w / 2 + (x - u["ox"] - w / 2) * u["zoom"], h / 2 + (y - u["oy"] - h / 2) * u["zoom"], "clear")
    if u["zoom"] != 1:
        pm = samp(pm, w / 2 + (x - w / 2) * u["zoom"], h / 2 + (y - h / 2) * u["zoom"], "clear")
    s = gauss(s, *_shadow_sigma(p, ctx), "clear") * p["opacity"] / 100
    under = _tint((*p["color"][:3], 1), s)
    return unpremul(under if p["only"] else _over(pm, under))


register(EffectDef(
    "utility.shadow", "Drop shadow", "utility",
    (fl("distance", "Distance", 18, 0, 300, 0.5, "px"), fl("angle", "Angle", 50, -180, 180, 1, "deg"), fl("softness", "Softness", 24, 0, 300, 0.5, "px"),
     fl("opacity", "Opacity", 60, 0, 100, 1, "%"), colour("color", "Colour", (0.0, 0.0, 0.0, 1.0)), _ROOM, flag("only", "Shadow only")),
    cpu=_shadow,
    gpu=gauss_gpu(_shadow_sigma, lambda p: "clear", src="""
fn src(px: vec2i) -> vec4f {
  let n = vec2f(p.fw, p.fh); let q = vec2f(px) + 0.5 - vec2f(p.ox, p.oy);
  return vec4f(0.0, 0.0, 0.0, fx_at(n * 0.5 + (q - n * 0.5) * p.zoom, n, 1.0).a);
}
""", fin="""
fn at0(q: vec2f, n: vec2f) -> vec4f {
  let c = clamp(q - 0.5, vec2f(0.0), n - 1.0); let i = vec2i(floor(c)); let f = c - floor(c);
  return mix(mix(fx_pm(load0(i)), fx_pm(load0(i + vec2i(1, 0))), f.x), mix(fx_pm(load0(i + vec2i(0, 1))), fx_pm(load0(i + vec2i(1, 1))), f.x), f.y) * fx_cover(q, n, 1.0);
}
fn fin(b: vec4f, uv: vec2f, px: vec2i) -> vec4f {
  let n = vec2f(p.fw, p.fh); let a = b.a * p.opacity / 100.0; let under = vec4f(p.color.rgb * a, a); if (p.only > 0.5) { return fx_un(under); }
  var c: vec4f; if (p.zoom == 1.0) { c = fx_pm(load0(px)); } else { c = at0(n * 0.5 + (vec2f(px) + 0.5 - n * 0.5) * p.zoom, n); }
  return fx_un(c + under * (1.0 - c.a));
}
""", uniforms=_shadow_uniforms, names=("ox", "oy", "zoom")),
    description="A soft shadow behind text, cut-outs and pictures that do not fill the frame",
    identity=lambda p: p["opacity"] <= 0 and p["room"] == 0 and not p["only"],
    tags=("shade", "depth"),
))

# --- Outline: exact distance to the nearest covered pixel, first along rows and then along columns ---
_FAR = 1e3


def _outline_plan(p, ctx):
    """(widths in pixels outside and inside, halvings, reach in the smaller picture)."""
    w = max(px(ctx, p["width"]), 0)
    out_, in_ = {"outside": (w, 0.0), "inside": (0.0, w), "middle": (w / 2, w / 2)}[p["position"]]
    soft = px(ctx, p["softness"])
    reach = max(out_, in_) + soft + 1.5
    k = 0 if reach <= 32 else 1 if reach <= 64 else 2 if reach <= 128 else 3
    return out_, in_, soft, k, math.ceil(reach / 2**k)


def _reach_field(a, r):
    """Distance from each pixel to the nearest one that ``a`` covers, up to ``r``."""
    h, w = a.shape
    cost = np.where(a > 0.02, 1 - a, _FAR).astype(np.float32)
    row = np.full((h, w), _FAR, np.float32)
    pad = np.pad(cost, ((0, 0), (r, r)), constant_values=_FAR)
    for i in range(-r, r + 1):
        np.minimum(row, pad[:, r + i : r + i + w] + abs(i), out=row)
    pad = np.pad(row, ((r, r), (0, 0)), constant_values=_FAR)
    best = np.full((h, w), _FAR**2, np.float32)
    for i in range(-r, r + 1):
        np.minimum(best, pad[r + i : r + i + h] ** 2 + i * i, out=best)
    return np.minimum(np.sqrt(best), _FAR)


def _outline(img, p, ctx):
    wo, wi, soft, k, r = _outline_plan(p, ctx)
    a = img[..., 3]
    small = a
    for _ in range(k):
        small = halve(small[..., None])[..., 0]
    h, w = a.shape
    sh, sw = small.shape
    x, y = pixels(h, w)
    f = 2.0**k

    def cover(plane, width):
        if width <= 0:
            return np.zeros_like(a)
        d = samp(_reach_field(plane, r), x * sw / w, y * sh / h) * f - (f - 1) / 2
        return np.clip((width - d + 1) / (1 + soft) + soft / (1 + soft) / 2, 0, 1)

    pm = premul(img)
    if wi > 0:  # the frame's own edge counts as an edge
        inner = np.pad(1 - small, r, constant_values=1.0)
        d = _reach_field(inner, r)[r:-r, r:-r]
        d = samp(d, x * sw / w, y * sh / h) * f - (f - 1) / 2
        ring = np.clip((wi - d + 1) / (1 + soft) + soft / (1 + soft) / 2, 0, 1)
        pm = _over(_tint(p["color"], ring * a), pm)
        pm[..., 3] = a
    out = _over(pm, _tint(p["color"], cover(small, wo))) if wo > 0 else pm
    if p["only"]:
        out = _tint(p["color"], np.maximum(cover(small, wo) * (1 - a), ring * a if wi > 0 else 0))
    return unpremul(out)


def _outline_passes(p, ctx):
    _, _, _, k, _ = _outline_plan(p, ctx)
    out = []
    cost = "fn cost(a: f32) -> f32 { return select(1e3, 1.0 - a, a > 0.02); }\n"
    if k == 0:
        out.append(shader("fn effect(uv: vec2f, px: vec2i) -> vec4f { return vec4f(load(px).a, 0.0, 0.0, 1.0); }"))
    for j in range(1, k + 1):
        ch = "a" if j == 1 else "r"
        out.append(shader(f"""
fn effect(uv: vec2f, px: vec2i) -> vec4f {{
  let i = vec2i(round(uv * ctx.tex)); return vec4f(0.25 * (load(i).{ch} + load(i - vec2i(1, 0)).{ch} + load(i - vec2i(0, 1)).{ch} + load(i - vec2i(1, 1)).{ch}), 0.0, 0.0, 1.0);
}}""", 0.5**j))
    out.append(shader(cost + """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let n = vec2i(ctx.tex); let r = i32(p.reach); var o = vec2f(1e3);
  for (var i = -r; i <= r; i++) {
    let q = px + vec2i(i, 0); var a = 0.0; if (q.x >= 0 && q.x < n.x) { a = load(q).r; }
    o = min(o, vec2f(cost(a), cost(1.0 - a)) + abs(f32(i)));
  }
  return vec4f(o, 0.0, 1.0);
}""", 0.5**k))
    out.append(shader("""
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let n = vec2i(ctx.tex); let r = i32(p.reach); var o = vec2f(1e3);
  for (var i = -r; i <= r; i++) {
    let q = px + vec2i(0, i); var d = vec2f(1e3, 0.0); if (q.y >= 0 && q.y < n.y) { d = load(q).rg; }
    d = min(d, vec2f(1e2)); o = min(o, sqrt(d * d + f32(i * i)));
  }
  return vec4f(o - vec2f(p.wo, p.wi) / p.f, 0.0, 1.0);  // close to 0 at the edge, where half floats are finest
}""", 0.5**k))
    out.append(shader("""
fn cover(d: f32) -> f32 {
  let s = p.soft; return clamp((-(d * p.f - (p.f - 1.0) * 0.5) + 1.0) / (1.0 + s) + s / (1.0 + s) * 0.5, 0.0, 1.0);
}
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let c = load0(px); let d = samp(uv).rg; var o = fx_pm(c); var ring = 0.0; var halo = 0.0;
  if (p.wi > 0.0) { ring = cover(d.y) * c.a; let k = ring * p.color.a; o = vec4f(p.color.rgb * k + o.rgb * (1.0 - k), c.a); }
  if (p.wo > 0.0) { halo = cover(d.x); let k = halo * p.color.a; o += vec4f(p.color.rgb, 1.0) * k * (1.0 - o.a); }
  if (p.only > 0.5) { return vec4f(p.color.rgb, max(halo * (1.0 - c.a), ring) * p.color.a); }
  return fx_un(o);
}"""))
    return tuple(out)


register(EffectDef(
    "utility.outline", "Outline", "utility",
    (fl("width", "Width", 6, 0, 100, 0.1, "px"), colour("color", "Colour", (1.0, 1.0, 1.0, 1.0)),
     choice("position", "Position", "outside", (("outside", "Outside"), ("inside", "Inside"), ("middle", "On the edge"))),
     fl("softness", "Softness", 0, 0, 60, 0.5, "px"), flag("only", "Outline only")),
    cpu=_outline,
    gpu=GpuEffect(_outline_passes, uniforms=lambda p, ctx: dict(zip(("wo", "wi", "soft", "f", "reach"), (lambda v: (v[0], v[1], v[2], 2.0 ** v[3], v[4]))(_outline_plan(p, ctx)), strict=True)),
                  uniform_names=("wo", "wi", "soft", "f", "reach")),
    description="A line around text and cut-outs, or a frame around a full picture when set to inside",
    identity=lambda p: p["width"] <= 0 and not p["only"],
    tags=("border", "stroke", "sticker"),
))

# --- Rounded corners and frame shapes ------------------------------------------------------------


def _rounded(img, p, ctx):
    h, w = img.shape[:2]
    x, y = pixels(h, w)
    inset = p["inset"] / 100 * min(w, h) / 2
    hw, hh = max(w / 2 - inset, 0), max(h / 2 - inset, 0)
    r = min(px(ctx, p["radius"]), hw, hh)
    qx, qy = np.abs(x - w / 2) - hw + r, np.abs(y - h / 2) - hh + r
    d = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2) + np.minimum(np.maximum(qx, qy), 0) - r
    soft = max(px(ctx, p["softness"]), 0) + 1
    m = np.clip(0.5 - d / soft, 0, 1) if inset or r or p["softness"] else np.ones_like(d)
    pm = premul(img)
    b = px(ctx, p["border"])
    if b > 0:
        k = np.clip(d + b + 0.5, 0, 1)
        pm = _over(_tint(p["border_color"], k), pm)
    return unpremul(np.asarray(pm * m[..., None], np.float32))


register(EffectDef(
    "utility.rounded", "Rounded corners and border", "utility",
    (fl("radius", "Corner radius", 48, 0, 1000, 1, "px"), fl("inset", "Inset", 0, 0, 95, 0.5, "%", tip="Trims the same amount from every side"),
     fl("softness", "Soft edge", 0, 0, 400, 1, "px"), fl("border", "Border width", 0, 0, 200, 0.5, "px", "Border"),
     colour("border_color", "Border colour", (1.0, 1.0, 1.0, 1.0), "Border")),
    cpu=_rounded,
    gpu=single("""
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let n = ctx.size; let inset = p.inset / 100.0 * min(n.x, n.y) * 0.5; let s = max(n * 0.5 - inset, vec2f(0.0)); let r = min(p.radius * ctx.scale, min(s.x, s.y));
  let q = abs(vec2f(px) + 0.5 - n * 0.5) - s + r; let d = length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - r;
  var m = 1.0; if (inset > 0.0 || r > 0.0 || p.softness > 0.0) { m = clamp(0.5 - d / (max(p.softness * ctx.scale, 0.0) + 1.0), 0.0, 1.0); }
  var c = fx_pm(load(px)); let b = p.border * ctx.scale;
  if (b > 0.0) { let k = clamp(d + b + 0.5, 0.0, 1.0) * p.border_color.a; c = vec4f(p.border_color.rgb, 1.0) * k + c * (1.0 - k); }
  return fx_un(c * m);
}"""),
    description="Rounds the corners of the picture and draws a border along them",
    identity=lambda p: p["radius"] == 0 and p["inset"] == 0 and p["softness"] == 0 and p["border"] == 0,
    tags=("picture in picture", "frame", "crop"),
))

_ASPECTS = (("2.39", "2.39:1 widescreen"), ("2.35", "2.35:1 widescreen"), ("2.0", "2:1"), ("1.85", "1.85:1 cinema"), ("1.7778", "16:9"), ("1.6667", "5:3"),
            ("1.3333", "4:3"), ("1.0", "1:1 square"), ("0.8", "4:5 portrait"), ("0.5625", "9:16 vertical"), ("custom", "Custom"))


def _bars_uniforms(p, ctx):
    r = p["custom"] if p["aspect"] == "custom" else float(p["aspect"])
    w, h = ctx.width, ctx.height
    iw, ih = (w, w / r) if r >= w / h else (h * r, h)
    room_x, room_y = (w - iw) / 2, (h - ih) / 2
    return {"cx": w / 2 + room_x * p["shift"] / 100, "cy": h / 2 + room_y * p["shift"] / 100, "hw": iw / 2, "hh": ih / 2,
            "bx": float(room_x > 0.25), "by": float(room_y > 0.25)}


def _bars(img, p, ctx):
    u = _bars_uniforms(p, ctx)
    x, y = pixels(*img.shape[:2])
    m = np.ones(img.shape[:2], np.float32)
    if u["bx"]:
        m = np.clip(u["hw"] - np.abs(x - u["cx"]) + 0.5, 0, 1)
    if u["by"]:
        m = np.clip(u["hh"] - np.abs(y - u["cy"]) + 0.5, 0, 1)
    if p["fill"] == "clear":
        out = img.copy()
        out[..., 3] *= 1 - (1 - m) * p["opacity"] / 100
        return out
    return unpremul(_over(_tint((*p["color"][:3], p["opacity"] / 100), 1 - m), premul(img)))


register(EffectDef(
    "utility.bars", "Aspect bars", "utility",
    (choice("aspect", "Shape", "2.39", _ASPECTS), fl("custom", "Custom ratio", 2.2, 0.2, 5, 0.01, tip="Width divided by height. Used when the shape is Custom"),
     choice("fill", "Bars", "color", (("color", "Colour"), ("clear", "Transparent"))), colour("color", "Colour", (0.0, 0.0, 0.0, 1.0)),
     fl("opacity", "Opacity", 100, 0, 100, 1, "%", tip="Lower it to use the bars as a framing guide"), fl("shift", "Shift", 0, -100, 100, 1, "%", tip="Moves the opening up and down, or sideways")),
    cpu=_bars,
    gpu=single("""
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let c = load(px); let q = vec2f(px) + 0.5; var m = 1.0;
  if (p.bx > 0.5) { m = clamp(p.hw - abs(q.x - p.cx) + 0.5, 0.0, 1.0); } if (p.by > 0.5) { m = clamp(p.hh - abs(q.y - p.cy) + 0.5, 0.0, 1.0); }
  let k = (1.0 - m) * p.opacity / 100.0; if (p.fill > 0.5) { return vec4f(c.rgb, c.a * (1.0 - k)); }
  return fx_un(vec4f(p.color.rgb, 1.0) * k + fx_pm(c) * (1.0 - k));
}""", uniforms=_bars_uniforms, uniform_names=("cx", "cy", "hw", "hh", "bx", "by")),
    description="Black bars, or a transparent crop, for a wider or taller shape",
    identity=lambda p: p["opacity"] <= 0,
    tags=("letterbox", "pillarbox", "crop", "cinematic", "widescreen", "vertical"),
))

# --- Burnt-in text -------------------------------------------------------------------------------
_PLACES = (("top_left", "Top left"), ("top", "Top"), ("top_right", "Top right"), ("left", "Left"), ("middle", "Middle"), ("right", "Right"),
           ("bottom_left", "Bottom left"), ("bottom", "Bottom"), ("bottom_right", "Bottom right"))


def _place(where: str, w: int, h: int, bw: float, bh: float, margin: float) -> tuple[int, int]:
    x = margin if "left" in where else w - bw - margin if "right" in where else (w - bw) / 2
    y = margin if "top" in where else h - bh - margin if "bottom" in where else (h - bh) / 2
    return round(x), round(y)


def burn_text(p, ctx) -> str:
    """The words the burn-in shows for this frame."""
    fps, show = ctx.fps, p["show"]
    drop = bool(ctx.extra.get("drop_frame", False))
    if show == "timecode":
        try:
            start = parse_tc(ctx.extra.get("start_timecode", "00:00:00:00"), fps, drop)
        except ValueError:
            start = 0
        s = format_tc(ctx.timeline_frame + start, fps, drop)
    elif show == "source":
        s = format_tc(math.floor(ctx.source_time * float(fps) + 1e-3), fps)
    elif show == "clip":
        s = format_tc(math.floor(ctx.frame), fps)
    elif show == "frame":
        s = str(ctx.timeline_frame).rjust(5, "0")
    elif show == "clip_frame":
        s = str(math.floor(ctx.frame)).rjust(5, "0")
    else:
        s = ""
    return (p["before"] + s + p["after"]).replace("\\n", "\n")


def _burn_layout(p, ctx):
    size = max(px(ctx, p["size"]), 4.0)
    text = burn_text(p, ctx)
    mask = text_mask(text, size) if text.strip() else np.zeros((1, 1), np.float32)
    h, w = mask.shape
    x, y = _place(p["place"], ctx.width, ctx.height, w, h, px(ctx, p["margin"]))
    return mask, {"tx": float(x), "ty": float(y), "tw": float(w), "th": float(h), "on": float(bool(text.strip()))}


def _burn(img, p, ctx):
    mask, u = _burn_layout(p, ctx)
    if not u["on"]:
        return img.copy()
    h, w = img.shape[:2]
    x0, y0, mh, mw = int(u["tx"]), int(u["ty"]), *mask.shape
    a, b, c, d = max(y0, 0), min(y0 + mh, h), max(x0, 0), min(x0 + mw, w)
    out = img.copy()
    if a >= b or c >= d:
        return out
    m = mask[a - y0 : b - y0, c - x0 : d - x0]
    part = _over(_tint(p["box_color"], np.full(m.shape, p["box"] / 100, np.float32)), premul(img[a:b, c:d]))
    out[a:b, c:d] = unpremul(_over(_tint(p["color"], m), part))
    return out


_BURN_WGSL = single("""
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let c = load(px); let q = px - vec2i(i32(p.tx), i32(p.ty)); let n = vec2i(i32(p.tw), i32(p.th));
  if (p.on < 0.5 || any(q < vec2i(0)) || any(q >= n)) { return c; }
  let b = p.box / 100.0 * p.box_color.a; let m = tab_text(q.y * n.x + q.x) * p.color.a;
  let o = vec4f(p.box_color.rgb, 1.0) * b + fx_pm(c) * (1.0 - b); return fx_un(vec4f(p.color.rgb, 1.0) * m + o * (1.0 - m));
}""", uniforms=lambda p, ctx: _burn_layout(p, ctx)[1], uniform_names=("tx", "ty", "tw", "th", "on"),
                    tables=lambda p, ctx: {"text": _burn_layout(p, ctx)[0].ravel()}, table_names=("text",))

register(EffectDef(
    "utility.burnin", "Timecode and frame number", "utility",
    (choice("show", "Show", "timecode", (("timecode", "Timeline timecode"), ("source", "Time in the source file"), ("clip", "Time in the clip"), ("frame", "Timeline frame number"),
                                         ("clip_frame", "Clip frame number"), ("none", "Only the text below"))),
     ParamDef("before", "Text before", "text", "", animatable=False), ParamDef("after", "Text after", "text", "", animatable=False),
     choice("place", "Place", "bottom", _PLACES, "Layout"), fl("size", "Letter height", 28, 6, 400, 1, "px", "Layout"), fl("margin", "Margin", 40, 0, 1000, 1, "px", "Layout"),
     colour("color", "Colour", (1.0, 1.0, 1.0, 0.95), "Look"), fl("box", "Box opacity", 55, 0, 100, 1, "%", "Look"), colour("box_color", "Box colour", (0.0, 0.0, 0.0, 1.0), "Look")),
    cpu=_burn, gpu=_BURN_WGSL,
    description="Burns timecode, a frame number or a note into the picture, for review copies",
    tags=("burn-in", "counter", "tc", "review", "drawtext"),
))


def _mark_layout(p, ctx):
    size = max(px(ctx, p["size"]), 4.0)
    text = p["text"].replace("\\n", "\n")
    mask = text_mask(text, size, float(p["weight"])) if text.strip() else np.zeros((1, 1), np.float32)
    h, w = mask.shape
    x, y = _place(p["place"], ctx.width, ctx.height, w, h, px(ctx, p["margin"]))
    a = math.radians(p["angle"])
    tiled = p["layout"] == "tiled"
    return mask, {
        "tw": float(w), "th": float(h), "ck": math.cos(a), "sk": math.sin(a), "on": float(bool(text.strip())),
        "mx": ctx.width / 2 if tiled else x + w / 2, "my": ctx.height / 2 if tiled else y + h / 2,
        "gx": w * (1 + p["gap"] / 100), "gy": h * (1 + p["gap"] / 100) * 1.2, "sh": max(px(ctx, 1.5), 1.0),
    }


def _mark(img, p, ctx):
    mask, u = _mark_layout(p, ctx)
    if not u["on"]:
        return img.copy()
    x, y = pixels(*img.shape[:2])

    def cover(ox):
        dx, dy = x - ox - u["mx"], y - ox - u["my"]
        a, b = dx * u["ck"] + dy * u["sk"], -dx * u["sk"] + dy * u["ck"]
        if p["layout"] == "tiled":
            row = np.floor(b / u["gy"] + 0.5)
            a = a + (np.abs(row) % 2) * u["gx"] / 2
            a, b = a - np.floor(a / u["gx"] + 0.5) * u["gx"], b - row * u["gy"]
        return samp(mask, a + u["tw"] / 2, b + u["th"] / 2, "clear")

    k = p["opacity"] / 100
    pm = _over(_tint((0, 0, 0, 1), cover(u["sh"]) * k * p["shadow"] / 100), premul(img))
    return unpremul(_over(_tint((*p["color"][:3], 1), cover(0.0) * k), pm))


register(EffectDef(
    "utility.watermark", "Watermark", "utility",
    (ParamDef("text", "Text", "text", "Draft", animatable=False), choice("layout", "Layout", "single", (("single", "Once"), ("tiled", "All over the picture"))),
     choice("place", "Place", "bottom_right", _PLACES, "Layout"), fl("size", "Letter height", 36, 6, 600, 1, "px", "Layout"), fl("margin", "Margin", 40, 0, 1000, 1, "px", "Layout"),
     fl("angle", "Angle", 0, -180, 180, 1, "deg", "Layout"), fl("gap", "Space between", 60, 0, 400, 1, "%", "Layout", "For text all over the picture"),
     fl("opacity", "Opacity", 45, 0, 100, 1, "%", "Look"), colour("color", "Colour", (1.0, 1.0, 1.0, 1.0), "Look"), fl("weight", "Line thickness", 1.6, 0.5, 4, 0.1, "", "Look"),
     fl("shadow", "Shadow", 60, 0, 100, 1, "%", "Look", "Keeps light text readable on bright pictures")),
    cpu=_mark,
    gpu=single("""
fn ink(i: vec2i) -> f32 { let n = vec2i(i32(p.tw), i32(p.th)); let q = clamp(i, vec2i(0), n - 1); return tab_text(q.y * n.x + q.x); }
fn cover(q0: vec2f) -> f32 {
  let d = q0 - vec2f(p.mx, p.my); var q = vec2f(d.x * p.ck + d.y * p.sk, -d.x * p.sk + d.y * p.ck); let g = vec2f(p.gx, p.gy); let n = vec2f(p.tw, p.th);
  if (p.layout > 0.5) { let row = floor(q.y / g.y + 0.5); q.x += (abs(row) % 2.0) * g.x * 0.5; q = vec2f(q.x - floor(q.x / g.x + 0.5) * g.x, q.y - row * g.y); }
  q += n * 0.5; let k = fx_cover(q, n, 1.0); if (k <= 0.0) { return 0.0; }
  let c = clamp(q - 0.5, vec2f(0.0), n - 1.0); let i = vec2i(floor(c)); let f = c - floor(c);
  return mix(mix(ink(i), ink(i + vec2i(1, 0)), f.x), mix(ink(i + vec2i(0, 1)), ink(i + vec2i(1, 1)), f.x), f.y) * k;
}
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let c = load(px); if (p.on < 0.5) { return c; } let q = vec2f(px) + 0.5; let k = p.opacity / 100.0;
  let s = cover(q - p.sh) * k * p.shadow / 100.0; let m = cover(q) * k;
  let o = vec4f(0.0, 0.0, 0.0, 1.0) * s + fx_pm(c) * (1.0 - s); return fx_un(vec4f(p.color.rgb, 1.0) * m + o * (1.0 - m));
}""", uniforms=lambda p, ctx: _mark_layout(p, ctx)[1], uniform_names=("tw", "th", "ck", "sk", "on", "mx", "my", "gx", "gy", "sh"),
               tables=lambda p, ctx: {"text": _mark_layout(p, ctx)[0].ravel()}, table_names=("text",)),
    description="Your text over the picture, once in a corner or all over",
    identity=lambda p: p["opacity"] <= 0 or not p["text"].strip(),
    tags=("copyright", "logo", "draft", "proof"),
))
