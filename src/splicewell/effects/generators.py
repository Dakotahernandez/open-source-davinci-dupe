"""Generated pictures: gradients, bars, patterns, clouds, particles, and Dakota's seven motion looks.

Every frame is worked out from its time alone, so any frame can be drawn first and a render never
depends on the one before it. The numpy versions work through the picture in bands on a few
threads. The WGSL versions follow the same formulas line by line.

Coordinates: ``u, v`` run 0..1 over the frame at pixel centres. Sizes are for a frame whose short
side is 1080, so a pattern keeps its scale in every timeline.
"""

from __future__ import annotations

import colorsys
import math
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

from .registry import EffectDef, GpuEffect, GpuPass, ParamDef, register

TAU = 2 * math.pi
BAND = 96
_pool = ThreadPoolExecutor(min(4, os.cpu_count() or 1), "generator")


def bands(ctx, fn) -> np.ndarray:
    """Fill a picture with ``fn(u, v, out, rows)``, where u is (1, W), v is (n, 1) and out (n, W, 4)."""
    w, h = ctx.width, ctx.height
    out = np.empty((h, w, 4), np.float32)
    out[..., 3] = 1
    u = ((np.arange(w, dtype=np.float32) + 0.5) / w)[None]
    v = ((np.arange(h, dtype=np.float32) + 0.5) / h)[:, None]
    rows = [slice(y, min(y + BAND, h)) for y in range(0, h, BAND)]
    list(_pool.map(lambda r: fn(u, v[r], out[r], r), rows))
    return out


def unit(ctx) -> float:
    """Pixels being rendered for one point of size."""
    return min(ctx.width, ctx.height) / 1080


def hsv(h, s, v, out) -> None:
    """Hue in turns, any range. Writes RGB into ``out[..., :3]``."""
    h6 = (h - np.floor(h)) * 6
    for i, n in enumerate((5.0, 3.0, 1.0)):
        k = np.mod(n + h6, 6)
        out[..., i] = v - v * s * np.clip(np.minimum(k, 4 - k), 0, 1)


WGSL_HSV = """
fn hsv(h: f32, s: f32, v: f32) -> vec3f {
  let k = (vec3f(5.0, 3.0, 1.0) + fract(h) * 6.0) % 6.0;
  return v - v * s * clamp(min(k, 4.0 - k), vec3f(0.0), vec3f(1.0));
}
"""

# A whole-number hash gives the same bits in numpy and on every graphics card. Sine tricks do not.


def hash_u(x, y, z):
    """uint32 noise from three whole numbers."""
    with np.errstate(over="ignore"):
        x, y, z = (np.asarray(a).astype(np.int64).astype(np.uint32) for a in (x, y, z))
        n = x * np.uint32(1597334677) ^ y * np.uint32(3812015801) ^ z * np.uint32(2798796415)
        n = (n ^ (n >> np.uint32(16))) * np.uint32(2246822519)
        n = (n ^ (n >> np.uint32(13))) * np.uint32(3266489917)
        return n ^ (n >> np.uint32(16))


def hash01(x, y, z) -> np.ndarray:
    return (hash_u(x, y, z) >> np.uint32(8)).astype(np.float32) * np.float32(1 / 16777216)


WGSL_HASH = """
fn hash_u(x: i32, y: i32, z: i32) -> u32 {
  var n = u32(x) * 1597334677u ^ u32(y) * 3812015801u ^ u32(z) * 2798796415u;
  n = (n ^ (n >> 16u)) * 2246822519u;
  n = (n ^ (n >> 13u)) * 3266489917u;
  return n ^ (n >> 16u);
}
fn hash01(x: i32, y: i32, z: i32) -> f32 { return f32(hash_u(x, y, z) >> 8u) / 16777216.0; }
"""


def rnd(seed: int, *at: int) -> float:
    """One number 0..1 for a choice that stays the same through the clip."""
    a = (*at, 0, 0)[:2]
    return float(hash01(a[0], a[1], int(seed) * 7919 + 17))


def num(id, label, default, lo, hi, step=0.01, unit_="", group="", tip="", anim=True) -> ParamDef:
    return ParamDef(id, label, "float", default, lo, hi, step, unit_, animatable=anim, group=group, tooltip=tip)


def col(id, label, default, group="") -> ParamDef:
    return ParamDef(id, label, "color", default, group=group)


def pick(id, label, default, *choices, group="", tip="") -> ParamDef:
    return ParamDef(id, label, "choice", default, choices=tuple(choices), animatable=False, group=group, tooltip=tip)


SEED = ParamDef("seed", "Variation", "int", 1, 1, 9999, 1, animatable=False, tooltip="Another number gives another version")
SPEED = num("speed", "Speed", 1.0, 0, 5, 0.01, "x")


def generator(id, name, params, cpu, code, description="", tags=(), **gpu) -> None:
    register(EffectDef(id, name, "generator", params, cpu=lambda _img, p, ctx: cpu(p, ctx), description=description, tags=tags,
                       gpu=GpuEffect((GpuPass(code),), **gpu) if code else None))


# ---------------------------------------------------------------- gradient

_SHAPES = (("linear", "Straight"), ("radial", "Round"), ("sweep", "Sweep"), ("diamond", "Diamond"))


def _stops(p) -> list[tuple[float, np.ndarray]]:
    n = int(p["count"])
    pos = {2: (0, 1), 3: (0, p["mid1"], 1), 4: (0, p["mid1"], p["mid2"], 1)}[min(max(n, 2), 4)]
    keys = ("a", "d") if n == 2 else ("a", "b", "d") if n == 3 else ("a", "b", "c", "d")
    out, last = [], 0.0
    for x, k in zip(pos, keys, strict=True):
        last = max(last, float(x))
        out.append((last, np.asarray(p[k], np.float32)))
    return out


def _gradient(p, ctx):
    ang = math.radians(p["angle"])
    c, s = math.cos(ang), math.sin(ang)
    asp = ctx.width / ctx.height
    ox, oy = p["center"]
    size = max(p["size"], 1e-3)
    reach = (abs(c) * asp + abs(s)) / 2 * size
    half = math.hypot(asp, 1) / 2 * size
    stops = _stops(p)

    def draw(u, v, out, _r):
        x, y = (u - ox) * asp, v - oy
        kind = p["shape"]
        if kind == "linear":
            t = (x * c + y * s) / (2 * reach) + 0.5
        elif kind == "radial":
            t = np.sqrt(x * x + y * y) / half
        elif kind == "sweep":
            t = np.arctan2(y, x) / TAU - p["angle"] / 360
            t = np.broadcast_to(t - np.floor(t), out.shape[:2]) * 1.0
        else:
            t = (np.abs(x * c + y * s) + np.abs(y * c - x * s)) / (half * 1.2)
        t = np.clip(t, 0, 1)
        if p["smooth"]:
            t = t * t * (3 - 2 * t)
        # Mixed with alpha, so a stop that is clear does not tint its neighbours.
        acc = np.empty((*np.broadcast_shapes(t.shape, out.shape[:2]), 4), np.float32)
        col0 = stops[0][1] * np.array([stops[0][1][3]] * 3 + [1], np.float32)
        acc[...] = col0
        for (p0, _c0), (p1, c1) in zip(stops, stops[1:], strict=False):
            f = np.clip((t - p0) / max(p1 - p0, 1e-5), 0, 1)[..., None]
            acc += (c1 * np.array([c1[3]] * 3 + [1], np.float32) - acc) * f
        a = acc[..., 3:4]
        np.divide(acc[..., :3], a, out=acc[..., :3], where=a > 1e-5)
        out[...] = acc

    return bands(ctx, draw)


generator("generator.gradient", "Gradient", (
    pick("shape", "Shape", "linear", *_SHAPES),
    ParamDef("count", "Colours", "int", 3, 2, 4, 1, animatable=False),
    col("a", "First", (0.09, 0.13, 0.22, 1.0), "Colours"),
    col("b", "Second", (0.55, 0.27, 0.36, 1.0), "Colours"),
    col("c", "Third", (0.86, 0.47, 0.31, 1.0), "Colours"),
    col("d", "Last", (0.98, 0.78, 0.45, 1.0), "Colours"),
    num("mid1", "Second at", 0.5, 0, 1, group="Colours"),
    num("mid2", "Third at", 0.75, 0, 1, group="Colours"),
    num("angle", "Angle", 90.0, -3600, 3600, 1, "deg", "Placement"),
    ParamDef("center", "Centre", "point", (0.5, 0.5), 0, 1, 0.005, group="Placement"),
    num("size", "Size", 1.0, 0.05, 5, 0.01, "x", "Placement"),
    ParamDef("smooth", "Soft ends", "bool", False, animatable=False, group="Placement"),
), _gradient, """
fn pm(c: vec4f) -> vec4f { return vec4f(c.rgb * c.a, c.a); }
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let ang = radians(p.angle); let c = cos(ang); let s = sin(ang);
  let asp = ctx.out.x / ctx.out.y;
  let q = (uv - p.center) * vec2f(asp, 1.0);
  let size = max(p.size, 0.001);
  let half_ = length(vec2f(asp, 1.0)) * 0.5 * size;
  var t = 0.0;
  if (p.shape < 0.5) { t = (q.x * c + q.y * s) / ((abs(c) * asp + abs(s)) * size) + 0.5; }
  else if (p.shape < 1.5) { t = length(q) / half_; }
  else if (p.shape < 2.5) { t = fract(atan2(q.y, q.x) / 6.28318530718 - p.angle / 360.0); }
  else { t = (abs(q.x * c + q.y * s) + abs(q.y * c - q.x * s)) / (half_ * 1.2); }
  t = clamp(t, 0.0, 1.0);
  if (p.smooth > 0.5) { t = t * t * (3.0 - 2.0 * t); }
  let n = clamp(p.count, 2.0, 4.0);
  let m1 = max(p.mid1, 0.0); let m2 = max(p.mid2, m1);
  var o = pm(p.a);
  if (n > 2.5) { o = mix(o, pm(p.b), clamp(t / max(m1, 1e-5), 0.0, 1.0)); }
  if (n > 3.5) { o = mix(o, pm(p.c), clamp((t - m1) / max(m2 - m1, 1e-5), 0.0, 1.0)); }
  let from_ = select(select(0.0, m1, n > 2.5), m2, n > 3.5);
  o = mix(o, pm(p.d), clamp((t - from_) / max(1.0 - from_, 1e-5), 0.0, 1.0));
  if (o.a <= 1e-5) { return o; }
  return vec4f(o.rgb / o.a, o.a);
}""", "Two to four colours, straight, round, sweeping or diamond shaped", ("background", "ramp"))


# ---------------------------------------------------------------- bars


def tone(seconds: float, sample_rate: int = 48000, level_db: float = -20.0, hz: float = 1000.0) -> np.ndarray:
    """The line-up tone that goes with the bars: ``(n, 2)`` float32, a sine at ``level_db`` below full scale."""
    n = round(seconds * sample_rate)
    s = 10 ** (level_db / 20) * np.sin(TAU * hz * np.arange(n) / sample_rate)
    return np.repeat(s[:, None], 2, 1).astype(np.float32)


def _bar_rows(p) -> list[tuple[float, list[tuple[float, tuple]]]]:
    """Rows as (bottom edge, [(right edge, colour or "ramp")]), all as shares of the frame."""
    L = 0.75
    w, y, c, g, m, r, b, k = ((1, 1, 1), (1, 1, 0), (0, 1, 1), (0, 1, 0), (1, 0, 1), (1, 0, 0), (0, 0, 1), (0, 0, 0))

    def lvl(q, a):
        return tuple(a * i for i in q)

    if p["kind"] != "hd":
        a = 1.0 if p["kind"] == "full" else L
        return [(1.0, [((i + 1) / 8, lvl(q, a) if i else (1.0, 1.0, 1.0) if p["kind"] == "full" else lvl(w, a)) for i, q in enumerate((w, y, c, g, m, r, b, k))])]
    # The published HD pattern: side panels one eighth of the width, seven bars across three quarters
    # of it, rows of 7, 1, 1 and 3 twelfths of the height, and a step below and two above black.
    d, e = 1 / 8, 3 / 4 / 7

    def row(*parts):
        x, out = 0.0, []
        for width, q in parts:
            x += width
            out.append((x, q))
        return out

    grey = lvl(w, 0.4)
    return [
        (7 / 12, row((d, grey), *((e, lvl(q, L)) for q in (w, y, c, g, m, r, b)), (d, grey))),
        (8 / 12, row((d, c), (e, w), (6 * e, lvl(w, L)), (d, b))),
        (9 / 12, row((d, y), (e, k), (5 * e, "ramp"), (e, w), (d, r))),
        (1.0, row((d, lvl(w, 0.15)), (1.5 * e, k), (2 * e, w), (5 / 6 * e, k), (e / 3, lvl(w, -0.02)), (e / 3, k), (e / 3, lvl(w, 0.02)),
                  (e / 3, k), (e / 3, lvl(w, 0.04)), (e, k), (d, lvl(w, 0.15)))),
    ]


def _bars(p, ctx):
    w, h = ctx.width, ctx.height
    out = np.ones((h, w, 4), np.float32)
    u, v = (np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h
    top = 0.0
    for bottom, cells in _bar_rows(p):
        line = np.zeros((w, 3), np.float32)
        left = 0.0
        for right, q in cells:
            at = (u >= left) & (u < right + (1 if right > 0.9999 else 0))
            line[at] = ((u[at] - left) / (right - left))[:, None] if q == "ramp" else q
            left = right
        out[(v >= top) & (v < bottom + (1 if bottom > 0.9999 else 0)), :, :3] = line
        top = bottom
    return out


def _bars_tables(p, _ctx):
    rows, cells = [], []
    for bottom, cs in _bar_rows(p):
        rows += [bottom if bottom < 0.9999 else 2.0, len(cells) / 5, len(cs)]
        left = 0.0
        for right, q in cs:
            cells += [right if right < 0.9999 else 2.0, *((0, 0, 0) if q == "ramp" else q), 1 / (right - left) if q == "ramp" else 0.0]
            left = right
    return {"rows": np.array(rows, np.float32), "cells": np.array(cells, np.float32)}


generator("generator.bars", "Colour bars", (
    pick("kind", "Pattern", "hd", ("hd", "HD bars"), ("full", "Eight bars, 100%"), ("ebu", "Eight bars, 75%")),
), _bars, """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  var r = 0;
  while (r < 7 && uv.y >= tab_rows(r * 3)) { r += 1; }
  let first = i32(tab_rows(r * 3 + 1)); let n = i32(tab_rows(r * 3 + 2));
  var i = 0;
  var left = 0.0;
  while (i < n - 1 && uv.x >= tab_cells((first + i) * 5)) { left = tab_cells((first + i) * 5); i += 1; }
  let k = (first + i) * 5;
  let ramp = tab_cells(k + 4);
  return vec4f(vec3f(tab_cells(k + 1), tab_cells(k + 2), tab_cells(k + 3)) + ramp * (uv.x - left), 1.0);
}""", "Test bars for setting up a screen or marking the head of a tape", ("test", "smpte", "calibration"),
          tables=_bars_tables, table_names=("rows", "cells"))


# ---------------------------------------------------------------- checkerboard, grid


def _checker(p, ctx):
    k = unit(ctx)
    n = max(p["size"] * k, 0.5)
    ang = math.radians(p["angle"])
    c, s = math.cos(ang), math.sin(ang)
    a, b = np.asarray(p["a"], np.float32), np.asarray(p["b"], np.float32)
    soft = max(p["soft"] * k, 0.0) + 1.0

    def wave(q):
        """A square wave with edges one pixel wide."""
        q = q / n
        f = np.abs(np.mod(q, 2) - 1) - 0.5  # +-0.5, crossing 0 at each edge
        return np.clip(f * n / soft + 0.5, 0, 1)

    def draw(u, v, out, _r):
        x, y = (u - 0.5) * ctx.width - p["shift"][0] * k, (v - 0.5) * ctx.height - p["shift"][1] * k
        m, o = wave(x * c + y * s), wave(y * c - x * s)
        t = (m * (1 - o) + o * (1 - m))[..., None]
        out[...] = a + (b - a) * t

    return bands(ctx, draw)


generator("generator.checker", "Checkerboard", (
    num("size", "Square size", 90.0, 2, 1000, 1, "pt"),
    col("a", "First", (0.16, 0.17, 0.19, 1.0)),
    col("b", "Second", (0.86, 0.84, 0.78, 1.0)),
    num("angle", "Angle", 0.0, -360, 360, 1, "deg"),
    ParamDef("shift", "Offset", "point", (0.0, 0.0), -2000, 2000, 1, "pt"),
    num("soft", "Softness", 0.0, 0, 200, 1, "pt"),
), _checker, """
fn wave(q0: f32, n: f32, soft: f32) -> f32 {
  let q = q0 / n;
  let f = abs(q - 2.0 * floor(q / 2.0) - 1.0) - 0.5;
  return clamp(f * n / soft + 0.5, 0.0, 1.0);
}
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let k = min(ctx.out.x, ctx.out.y) / 1080.0;
  let n = max(p.size * k, 0.5); let soft = max(p.soft * k, 0.0) + 1.0;
  let ang = radians(p.angle); let c = cos(ang); let s = sin(ang);
  let q = (uv - 0.5) * ctx.out - p.shift * k;
  let m = wave(q.x * c + q.y * s, n, soft); let o = wave(q.y * c - q.x * s, n, soft);
  return mix(p.a, p.b, m * (1.0 - o) + o * (1.0 - m));
}""", "Squares in two colours", ("pattern",))


def _grid(p, ctx):
    k = unit(ctx)
    n = max(p["size"] * k, 1.0)
    lw = max(p["line"] * k, 0.05)
    every = max(int(p["major"]), 1)
    line, major, back = (np.asarray(p[i], np.float32) for i in ("color", "major_color", "back"))

    def cover(q, period, width):
        """How much of each pixel a line covers, lines at whole multiples of ``period``."""
        d = np.abs(q - np.round(q / period) * period)
        return np.clip((width + 1) / 2 - d, 0, 1) * min(width, 1.0)

    def draw(u, v, out, _r):
        x, y = (u - 0.5) * ctx.width - p["shift"][0] * k, (v - 0.5) * ctx.height - p["shift"][1] * k
        if p["dots"]:
            dx, dy = x - np.round(x / n) * n, y - np.round(y / n) * n
            m = np.clip(lw * 1.6 - np.sqrt(dx * dx + dy * dy) + 0.5, 0, 1)
            j = np.zeros_like(m)
        else:
            m = np.maximum(cover(x, n, lw), cover(y, n, lw))
            j = np.maximum(cover(x, n * every, lw * 1.8), cover(y, n * every, lw * 1.8)) if every > 1 else np.zeros_like(m)
        res = np.empty((*m.shape, 4), np.float32)
        res[...] = (*(back[:3] * back[3]), back[3])
        for q, t in ((line, m), (major, j)):
            a = (t * q[3])[..., None]
            res *= 1 - a
            res[..., :3] += q[:3] * a
            res[..., 3:] += a
        al = res[..., 3:4]
        np.divide(res[..., :3], al, out=res[..., :3], where=al > 1e-5)
        out[...] = res

    return bands(ctx, draw)


generator("generator.grid", "Grid", (
    num("size", "Spacing", 60.0, 4, 1000, 1, "pt"),
    num("line", "Line width", 1.5, 0.5, 60, 0.5, "pt"),
    ParamDef("major", "Heavy line every", "int", 4, 1, 20, 1, animatable=False),
    ParamDef("dots", "Dots in place of lines", "bool", False, animatable=False),
    col("color", "Lines", (0.42, 0.62, 0.66, 0.55), "Colours"),
    col("major_color", "Heavy lines", (0.55, 0.80, 0.82, 0.9), "Colours"),
    col("back", "Background", (0.055, 0.09, 0.11, 1.0), "Colours"),
    ParamDef("shift", "Offset", "point", (0.0, 0.0), -2000, 2000, 1, "pt"),
), _grid, """
fn cover(q: f32, period: f32, width: f32) -> f32 {
  let d = abs(q - round(q / period) * period);
  return clamp((width + 1.0) / 2.0 - d, 0.0, 1.0) * min(width, 1.0);
}
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let k = min(ctx.out.x, ctx.out.y) / 1080.0;
  let n = max(p.size * k, 1.0); let lw = max(p.line * k, 0.05); let every = max(p.major, 1.0);
  let q = (uv - 0.5) * ctx.out - p.shift * k;
  var m = 0.0; var j = 0.0;
  if (p.dots > 0.5) {
    m = clamp(lw * 1.6 - length(q - round(q / n) * n) + 0.5, 0.0, 1.0);
  } else {
    m = max(cover(q.x, n, lw), cover(q.y, n, lw));
    if (every > 1.5) { j = max(cover(q.x, n * every, lw * 1.8), cover(q.y, n * every, lw * 1.8)); }
  }
  var o = vec4f(p.back.rgb * p.back.a, p.back.a);
  let a = m * p.color.a; o = o * (1.0 - a) + vec4f(p.color.rgb * a, a);
  let b = j * p.major_color.a; o = o * (1.0 - b) + vec4f(p.major_color.rgb * b, b);
  if (o.a <= 1e-5) { return o; }
  return vec4f(o.rgb / o.a, o.a);
}""", "Lines or dots at an even spacing", ("pattern", "blueprint"))


# ---------------------------------------------------------------- clouds

_KINDS = (("clouds", "Clouds"), ("smoke", "Smoke"), ("ridges", "Ridges"), ("static", "Static"))


def _octave(xs, ys, seed, turn):
    """Gradient noise for one band of rows. The grid lines up with the frame, so it splits by axis."""
    x0, y0 = np.floor(xs).astype(np.int64), np.floor(ys).astype(np.int64)
    fx, fy = (xs - x0).astype(np.float32), (ys - y0).astype(np.float32)
    ix, iy = np.arange(x0[0], x0[-1] + 2), np.arange(y0[0], y0[-1] + 2)
    a = (hash01(ix[None], iy[:, None], seed) + turn) * TAU
    gx, gy = np.cos(a).astype(np.float32), np.sin(a).astype(np.float32)
    wx = fx * fx * fx * (fx * (fx * 6 - 15) + 10)
    wy = fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    cx, cy = x0 - x0[0], y0 - y0[0]
    ax = gx[:, cx] * (fx * (1 - wx)) + gx[:, cx + 1] * ((fx - 1) * wx)
    bx = gy[:, cx] * (1 - wx) + gy[:, cx + 1] * wx
    n = (ax[cy] + fy[:, None] * bx[cy]) * (1 - wy)[:, None]
    n += (ax[cy + 1] + (fy - 1)[:, None] * bx[cy + 1]) * wy[:, None]
    return n


def _clouds(p, ctx):
    a, b = np.asarray(p["a"], np.float32), np.asarray(p["b"], np.float32)
    asp = ctx.width / ctx.height
    kind, seed, oct_ = p["kind"], int(p["seed"]), int(p["detail"])
    t = ctx.time * p["speed"]
    if kind == "static":
        cell = max(p["grain"] * unit(ctx), 1.0)
        tick = int(math.floor(t * 24 + 1e-3))

        def draw(u, v, out, _r):
            x, y = np.floor(u[0] * ctx.width / cell).astype(np.int64), np.floor(v[:, 0] * ctx.height / cell).astype(np.int64)
            n = hash01(x[None], y[:, None], seed * 131 + tick * 977)
            n = np.clip((n - 0.5) * p["contrast"] + p["level"], 0, 1)[..., None]
            out[...] = a + (b - a) * n

        return bands(ctx, draw)
    freq = 5.0 / max(p["scale"], 0.01)
    drift = (p["drift"][0] * t, p["drift"][1] * t)

    def draw(u, v, out, _r):
        x, y = (u[0].astype(np.float64) - 0.5) * asp * freq + 100 - drift[0], (v[:, 0].astype(np.float64) - 0.5) * freq + 100 - drift[1]
        total, amp, norm = np.zeros(out.shape[:2], np.float32), 1.0, 0.0
        for o in range(oct_):
            f = 2.0**o
            n = _octave(x * f + o * 17.3, y * f + o * 9.1, seed * 131 + o, t * 0.08 * (1 + o * 0.35))
            if kind == "smoke":
                n = np.abs(n) * 2 - 0.35
            elif kind == "ridges":
                n = (1 - np.minimum(np.abs(n) * 2.2, 1)) ** 3 - 0.3
            total += n * amp
            norm += amp
            amp *= p["rough"]
        m = np.clip(total / norm * 1.6 * p["contrast"] + p["level"], 0, 1)
        m = (m * m * (3 - 2 * m))[..., None]
        out[...] = a + (b - a) * m

    return bands(ctx, draw)


generator("generator.clouds", "Clouds", (
    pick("kind", "Kind", "clouds", *_KINDS),
    num("scale", "Size", 1.0, 0.05, 10, 0.01, "x"),
    ParamDef("detail", "Detail", "int", 6, 1, 8, 1, animatable=False),
    num("rough", "Roughness", 0.52, 0, 1, 0.01),
    num("contrast", "Contrast", 1.0, 0, 6, 0.01, "x"),
    num("level", "Cover", 0.42, 0, 1, 0.01),
    num("grain", "Grain size", 3.0, 1, 100, 1, "pt", tip="For static only"),
    col("a", "First", (0.20, 0.36, 0.55, 1.0), "Colours"),
    col("b", "Second", (0.90, 0.92, 0.93, 1.0), "Colours"),
    num("speed", "Speed", 1.0, 0, 10, 0.01, "x", "Movement", anim=False),
    ParamDef("drift", "Wind", "point", (0.25, 0.03), -5, 5, 0.01, animatable=False, group="Movement"),
    SEED,
), _clouds, WGSL_HASH + """
fn corner(c: vec2i, f: vec2f, seed: i32, turn: f32) -> f32 {
  let a = (hash01(c.x, c.y, seed) + turn) * 6.28318530718;
  return cos(a) * f.x + sin(a) * f.y;
}
fn noise(q: vec2f, seed: i32, turn: f32) -> f32 {
  let i = vec2i(floor(q)); let f = q - floor(q);
  let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  return mix(mix(corner(i, f, seed, turn), corner(i + vec2i(1, 0), f - vec2f(1.0, 0.0), seed, turn), w.x),
             mix(corner(i + vec2i(0, 1), f - vec2f(0.0, 1.0), seed, turn), corner(i + vec2i(1, 1), f - 1.0, seed, turn), w.x), w.y);
}
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let t = ctx.time * p.speed;
  if (p.kind > 2.5) {
    let cell = max(p.grain * min(ctx.out.x, ctx.out.y) / 1080.0, 1.0);
    let c = vec2i(floor((vec2f(px) + 0.5) / cell));
    let n = hash01(c.x, c.y, i32(p.seed) * 131 + i32(floor(t * 24.0 + 0.001)) * 977);
    return mix(p.a, p.b, clamp((n - 0.5) * p.contrast + p.level, 0.0, 1.0));
  }
  let freq = 5.0 / max(p.scale, 0.01);
  let q = (uv - 0.5) * vec2f(ctx.out.x / ctx.out.y, 1.0) * freq + 100.0 - p.drift * t;
  var total = 0.0; var amp = 1.0; var norm = 0.0; var f = 1.0;
  for (var o = 0; o < i32(p.detail); o += 1) {
    let fo = f32(o);
    var n = noise(q * f + vec2f(fo * 17.3, fo * 9.1), i32(p.seed) * 131 + o, t * 0.08 * (1.0 + fo * 0.35));
    if (p.kind > 1.5) { n = pow(1.0 - min(abs(n) * 2.2, 1.0), 3.0) - 0.3; } else if (p.kind > 0.5) { n = abs(n) * 2.0 - 0.35; }
    total += n * amp; norm += amp; amp *= p.rough; f *= 2.0;
  }
  var m = clamp(total / norm * 1.6 * p.contrast + p.level, 0.0, 1.0);
  m = m * m * (3.0 - 2.0 * m);
  return mix(p.a, p.b, m);
}""", "Moving noise: clouds, smoke, ridges, or the snow of an untuned set", ("noise", "fog", "texture", "static"))


# ---------------------------------------------------------------- drifting specks: particles and stars

LAYERS = 10
_LOOKS = (("soft", "Soft dots"), ("disc", "Discs"), ("ring", "Rings"), ("paper", "Paper"))


def _speck_layers(ctx, count, seed, speed, spread, angle, t, slow):
    """One row for each layer: cell size, sheet offset in cells, and depth 0 (far) to 1 (near).

    A layer is an endless sheet of square cells that slides by, with one speck in each cell. A cell
    that comes back into view is a different cell, so nothing repeats.
    """
    w, h = ctx.width, ctx.height
    cell = math.sqrt(w * h * LAYERS / max(count, 1))
    k = unit(ctx)
    rows = []
    for i in range(LAYERS):
        depth = (i + 0.5) / LAYERS
        v = speed * k * (slow + (1 - slow) * depth) * t / cell
        a = math.radians(angle + (rnd(seed, i, 5) - 0.5) * spread)
        ox, oy = math.cos(a) * v + rnd(seed, i, 1), math.sin(a) * v + rnd(seed, i, 2)
        ix, iy = math.floor(ox), math.floor(oy)
        rows.append((cell, ox - ix, oy - iy, float(ix % 65536), float(iy % 65536), depth))
    return rows


def _speck_tables(rows):
    return np.array(rows, np.float32).reshape(-1)


def _visible(row, i, seed, ctx, reach):
    """Every cell of a layer that can touch the frame: (column, row, hash key)."""
    cell, fx, fy, ix, iy, depth = row
    nx, ny = math.ceil(ctx.width / cell), math.ceil(ctx.height / cell)
    r = 1 + math.ceil(reach / cell - 1e-9)
    cx, cy = np.meshgrid(np.arange(-r, nx + r), np.arange(-r, ny + r))
    return cx.ravel(), cy.ravel()


def _particle_rows(p, ctx):
    return _speck_layers(ctx, p["count"], int(p["seed"]), p["speed"], p["spread"], p["angle"], ctx.time, 0.35)


def _particles(p, ctx):
    k, t, seed = unit(ctx), ctx.time, int(p["seed"])
    w, h = ctx.width, ctx.height
    acc = np.zeros((h, w, 4), np.float32)
    a, b = np.asarray(p["a"], np.float32), np.asarray(p["b"], np.float32)
    look = p["look"]
    for i, row in enumerate(_particle_rows(p, ctx)):
        cell, fx, fy, ix, iy, depth = row
        # Specks never reach past the next cell, so a pixel only has to ask the nine cells around it.
        cx, cy = _visible(row, i, seed, ctx, 0)
        hx, hy, key = cx - int(ix), cy - int(iy), seed * 4096 + i * 16
        r1, r2, r3, r4, r5, r6 = (hash01(hx & 65535, hy & 65535, key + j) for j in range(6))
        sway = np.sin((t * (0.25 + 0.5 * r4) + r5) * TAU) * p["sway"] * k
        rad = np.minimum(p["size"] * k * (1 + (r3 - 0.5) * 2 * p["vary"]) * (0.45 + 0.75 * depth) / 2, cell * 0.46 / (1 + (p["soft"] / 2 if look == "disc" else 0)))
        ang = math.radians(p["angle"])
        reach = cell * 0.5
        sway = np.clip(sway, -reach, reach)
        x = (cx + r1 + fx) * cell - math.sin(ang) * sway
        y = (cy + r2 + fy) * cell + math.cos(ang) * sway
        blink = 1 - p["twinkle"] * (0.5 + 0.5 * np.sin((t * (0.4 + r6 * 1.3) + r4) * TAU))
        alpha = blink * (0.35 + 0.65 * depth)
        soft = np.maximum(rad * p["soft"], 1.0)
        keep = (rad > 0.02) & (x > -reach * 2) & (y > -reach * 2) & (x < w + reach * 2) & (y < h + reach * 2)
        for j in np.nonzero(keep)[0]:
            rr = rad[j]
            m = rr + 1 + soft[j] / 2 * (look == "disc")
            x0, x1, y0, y1 = max(int(x[j] - m), 0), min(int(x[j] + m) + 1, w), max(int(y[j] - m), 0), min(int(y[j] + m) + 1, h)
            if x1 <= x0 or y1 <= y0:
                continue
            dx, dy = (np.arange(x0, x1) + 0.5 - x[j])[None], (np.arange(y0, y1) + 0.5 - y[j])[:, None]
            if look == "paper":
                turn = (t * (0.3 + r6[j]) + r5[j]) * TAU
                flip = abs(math.cos((t * (0.6 + r4[j]) + r3[j]) * TAU)) * 0.85 + 0.15
                c, s = math.cos(turn), math.sin(turn)
                px, py = np.abs(dx * c + dy * s), np.abs(dy * c - dx * s)
                cover = np.clip(rr * 0.8 - px + 0.5, 0, 1) * np.clip(rr * 0.5 * flip - py + 0.5, 0, 1)
            else:
                d = np.sqrt(dx * dx + dy * dy)
                if look == "ring":
                    cover = np.clip(rr - d + 0.5, 0, 1) * np.clip(d - rr * 0.8 + 0.5, 0, 1) + 0.25 * np.clip(rr - d + 0.5, 0, 1)
                    cover = np.minimum(cover, 1)
                elif look == "disc":
                    cover = np.clip((rr - d) / soft[j] + 0.5, 0, 1)
                else:
                    q = np.clip(1 - (d / (rr + 0.5)) ** 2, 0, 1)
                    cover = q * q
                    if rr < 0.5:
                        cover = cover * rr * 2
            q = a + (b - a) * r6[j]
            al = cover * (alpha[j] * q[3])
            spot = acc[y0:y1, x0:x1]
            spot[..., :3] += al[..., None] * q[:3]
            spot[..., 3] += al
    back = np.asarray(p["back"], np.float32)
    # Specks add up without an order, so every renderer gets the same picture.
    n = np.maximum(acc[..., 3:4], 1e-6)
    rgb = acc[..., :3] / n
    al = np.minimum(acc[..., 3:4], 1)
    oa = al + back[3] * (1 - al)
    out = np.empty_like(acc)
    out[..., :3] = np.where(oa > 1e-6, (rgb * al + back[:3] * back[3] * (1 - al)) / np.maximum(oa, 1e-6), 0)
    out[..., 3:4] = oa
    return out


generator("generator.particles", "Particles", (
    pick("look", "Look", "soft", *_LOOKS),
    ParamDef("count", "How many", "int", 160, 1, 1500, 1, animatable=False),
    num("size", "Size", 16.0, 0.5, 400, 0.5, "pt"),
    num("vary", "Size range", 0.6, 0, 1),
    num("soft", "Edge softness", 0.15, 0, 1, tip="For discs"),
    num("speed", "Speed", 50.0, 0, 3000, 1, "pt/s", "Movement", anim=False),
    num("angle", "Direction", -70.0, -360, 360, 1, "deg", "Movement", "0 is right, 90 is down", False),
    num("spread", "Direction range", 40.0, 0, 360, 1, "deg", "Movement", anim=False),
    num("sway", "Sway", 14.0, 0, 200, 1, "pt", "Movement"),
    num("twinkle", "Twinkle", 0.5, 0, 1, group="Movement"),
    col("a", "First", (1.0, 0.86, 0.62, 0.85), "Colours"),
    col("b", "Second", (1.0, 0.64, 0.30, 0.55), "Colours"),
    col("back", "Background", (0.0, 0.0, 0.0, 0.0), "Colours"),
    SEED,
), _particles, WGSL_HASH + """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let k = min(ctx.out.x, ctx.out.y) / 1080.0; let t = ctx.time;
  let q = vec2f(px) + 0.5; let T = 6.28318530718;
  let ang = radians(p.angle); let across = vec2f(-sin(ang), cos(ang));
  var acc = vec4f(0.0);
  for (var i = 0; i < 10; i += 1) {
    let cell = tab_layers(i * 6); let f = vec2f(tab_layers(i * 6 + 1), tab_layers(i * 6 + 2));
    let sheet = vec2i(i32(tab_layers(i * 6 + 3)), i32(tab_layers(i * 6 + 4))); let depth = tab_layers(i * 6 + 5);
    let home = vec2i(floor(q / cell - f));
    let key = i32(p.seed) * 4096 + i * 16;
    for (var gy = -1; gy <= 1; gy += 1) { for (var gx = -1; gx <= 1; gx += 1) {
      let c = home + vec2i(gx, gy); let hc = (c - sheet) & vec2i(65535);
      let r1 = hash01(hc.x, hc.y, key); let r2 = hash01(hc.x, hc.y, key + 1); let r3 = hash01(hc.x, hc.y, key + 2);
      let rad = min(p.size * k * (1.0 + (r3 - 0.5) * 2.0 * p.vary) * (0.45 + 0.75 * depth) / 2.0, cell * 0.46 / (1.0 + select(0.0, p.soft / 2.0, p.look > 0.5 && p.look < 1.5)));
      if (rad <= 0.02) { continue; }
      let r4 = hash01(hc.x, hc.y, key + 3); let r5 = hash01(hc.x, hc.y, key + 4);
      let sway = clamp(sin((t * (0.25 + 0.5 * r4) + r5) * T) * p.sway * k, -cell * 0.5, cell * 0.5);
      let d = q - ((vec2f(c) + vec2f(r1, r2) + f) * cell + across * sway);
      if (max(abs(d.x), abs(d.y)) > rad * (1.0 + p.soft) + 1.5) { continue; }
      let r6 = hash01(hc.x, hc.y, key + 5);
      let l = length(d); var cover = 0.0;
      if (p.look > 2.5) {
        let turn = (t * (0.3 + r6) + r5) * T; let flip = abs(cos((t * (0.6 + r4) + r3) * T)) * 0.85 + 0.15;
        let a = abs(vec2f(d.x * cos(turn) + d.y * sin(turn), d.y * cos(turn) - d.x * sin(turn)));
        cover = clamp(rad * 0.8 - a.x + 0.5, 0.0, 1.0) * clamp(rad * 0.5 * flip - a.y + 0.5, 0.0, 1.0);
      } else if (p.look > 1.5) {
        let inside = clamp(rad - l + 0.5, 0.0, 1.0);
        cover = min(inside * clamp(l - rad * 0.8 + 0.5, 0.0, 1.0) + 0.25 * inside, 1.0);
      } else if (p.look > 0.5) {
        cover = clamp((rad - l) / max(rad * p.soft, 1.0) + 0.5, 0.0, 1.0);
      } else {
        let e = clamp(1.0 - (l / (rad + 0.5)) * (l / (rad + 0.5)), 0.0, 1.0);
        cover = e * e * min(rad * 2.0, 1.0);
      }
      let blink = 1.0 - p.twinkle * (0.5 + 0.5 * sin((t * (0.4 + r6 * 1.3) + r4) * T));
      let col = mix(p.a, p.b, r6);
      let al = cover * blink * (0.35 + 0.65 * depth) * col.a;
      acc += vec4f(col.rgb * al, al);
    } }
  }
  let rgb = acc.rgb / max(acc.a, 1e-6); let al = min(acc.a, 1.0);
  let oa = al + p.back.a * (1.0 - al);
  if (oa <= 1e-6) { return vec4f(0.0); }
  return vec4f((rgb * al + p.back.rgb * p.back.a * (1.0 - al)) / oa, oa);
}""", "Dust, snow, embers or confetti over a picture", ("snow", "dust", "bokeh", "confetti", "embers"),
          tables=lambda p, ctx: {"layers": _speck_tables(_particle_rows(p, ctx))}, table_names=("layers",))


# From starfield.py: stars drift left, near ones faster and brighter, in slightly warm whites.



def _star_rows(p, ctx):
    rows = []
    for i, (cell, *_rest, depth01) in enumerate(_speck_layers(ctx, p["count"], int(p["seed"]), 0, 0, 0, 0, 1)):
        depth = 0.2 + 0.8 * depth01  # the script's range
        v = (60 + 340 * depth) * p["speed"] * unit(ctx) * ctx.time / cell
        ang = math.radians(p["angle"])
        ox, oy = math.cos(ang) * v + rnd(p["seed"], i, 1), math.sin(ang) * v + rnd(p["seed"], i, 2)
        ix, iy = math.floor(ox), math.floor(oy)
        rows.append((cell, ox - ix, oy - iy, float(ix % 65536), float(iy % 65536), depth))
    return rows


def _starfield(p, ctx):
    seed, k = int(p["seed"]), unit(ctx)
    w, h = ctx.width, ctx.height
    back = np.asarray(p["back"], np.float32)
    acc = np.zeros((h, w, 3), np.float32)
    cover_ = np.zeros((h, w), np.float32)
    for i, row in enumerate(_star_rows(p, ctx)):
        cell, fx, fy, ix, iy, depth = row
        cx, cy = _visible(row, i, seed, ctx, 0)
        hx, hy, key = (cx - int(ix)) & 65535, (cy - int(iy)) & 65535, seed * 4096 + i * 16
        r1, r2, r3, r4, r5 = (hash01(hx, hy, key + j) for j in range(5))
        x, y = (cx + r1 + fx) * cell, (cy + r2 + fy) * cell
        rad = np.where(r3 < 0.5, 1.5, 2.5) * p["size"] * k  # half the side of the script's 3 and 5 pixel squares
        rad = np.minimum(rad, cell * 0.5)
        rgb = np.empty((len(x), 4), np.float32)
        hsv(r4 * 0.15 + p["hue"], r5 * 0.25, np.float32(0.4 + 0.6 * depth), rgb)
        n = int(math.ceil(float(rad.max()) + 0.5)) if len(rad) else 0
        bx, by = np.floor(x).astype(int), np.floor(y).astype(int)
        for oy in range(-n, n + 1):
            gy = np.clip(rad + 0.5 - np.abs(by + oy + 0.5 - y), 0, 1) * np.minimum(2 * rad, 1)
            for ox in range(-n, n + 1):
                c = gy * np.clip(rad + 0.5 - np.abs(bx + ox + 0.5 - x), 0, 1) * np.minimum(2 * rad, 1)
                xx, yy = bx + ox, by + oy
                ok = (c > 0) & (xx >= 0) & (yy >= 0) & (xx < w) & (yy < h)
                if ok.any():
                    np.add.at(cover_, (yy[ok], xx[ok]), c[ok])
                    np.add.at(acc, (yy[ok], xx[ok]), rgb[ok, :3] * c[ok, None])
    al = np.minimum(cover_, 1)[..., None]
    rgb = acc / np.maximum(cover_, 1e-6)[..., None]
    oa = al + back[3] * (1 - al)
    out = np.empty((h, w, 4), np.float32)
    out[..., :3] = np.where(oa > 1e-6, (rgb * al + back[:3] * back[3] * (1 - al)) / np.maximum(oa, 1e-6), 0)
    out[..., 3:] = oa
    return out


generator("generator.starfield", "Starfield", (
    ParamDef("count", "Stars", "int", 500, 10, 5000, 10, animatable=False),
    num("size", "Star size", 1.0, 0.2, 8, 0.05, "x"),
    num("speed", "Speed", 1.0, 0, 10, 0.01, "x", anim=False),
    num("angle", "Direction", 180.0, -360, 360, 1, "deg", tip="0 is right, 90 is down, 180 is left", anim=False),
    num("hue", "Tint", 0.0, 0, 1),
    col("back", "Space", (0.0, 0.0, 0.0, 1.0)),
    SEED,
), _starfield, WGSL_HASH + WGSL_HSV + """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let k = min(ctx.out.x, ctx.out.y) / 1080.0;
  let q = vec2f(px) + 0.5;
  var acc = vec4f(0.0);
  for (var i = 0; i < 10; i += 1) {
    let cell = tab_layers(i * 6); let f = vec2f(tab_layers(i * 6 + 1), tab_layers(i * 6 + 2));
    let sheet = vec2i(i32(tab_layers(i * 6 + 3)), i32(tab_layers(i * 6 + 4))); let depth = tab_layers(i * 6 + 5);
    let home = vec2i(floor(q / cell - f));
    let key = i32(p.seed) * 4096 + i * 16;
    for (var gy = -1; gy <= 1; gy += 1) { for (var gx = -1; gx <= 1; gx += 1) {
      let c = home + vec2i(gx, gy); let hc = (c - sheet) & vec2i(65535);
      let at = (vec2f(c) + vec2f(hash01(hc.x, hc.y, key), hash01(hc.x, hc.y, key + 1)) + f) * cell;
      let rad = min(select(2.5, 1.5, hash01(hc.x, hc.y, key + 2) < 0.5) * p.size * k, cell * 0.5);
      let e = clamp(rad + 0.5 - abs(q - at), vec2f(0.0), vec2f(1.0)) * min(2.0 * rad, 1.0);
      let cover = e.x * e.y;
      if (cover <= 0.0) { continue; }
      let rgb = hsv(hash01(hc.x, hc.y, key + 3) * 0.15 + p.hue, hash01(hc.x, hc.y, key + 4) * 0.25, 0.4 + 0.6 * depth);
      acc += vec4f(rgb * cover, cover);
    } }
  }
  let al = min(acc.a, 1.0); let rgb = acc.rgb / max(acc.a, 1e-6);
  let oa = al + p.back.a * (1.0 - al);
  if (oa <= 1e-6) { return vec4f(0.0); }
  return vec4f((rgb * al + p.back.rgb * p.back.a * (1.0 - al)) / oa, oa);
}""", "Stars drifting past at different depths", ("space", "night", "motion"),
          tables=lambda p, ctx: {"layers": _speck_tables(_star_rows(p, ctx))}, table_names=("layers",))


# ---------------------------------------------------------------- the other scripts' looks


@lru_cache(8)
def _polar(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Radius (1 at the top and bottom edge) and angle of every pixel."""
    x = ((np.arange(w, dtype=np.float32) + 0.5) / w * 2 - 1) * (w / h)
    y = ((np.arange(h, dtype=np.float32) + 0.5) / h * 2 - 1)[:, None]
    return np.sqrt(x * x + y * y) + np.float32(1e-6), np.arctan2(y, x)


def _pulse(p, ctx):
    r_, th_ = _polar(ctx.width, ctx.height)
    t = np.float32(ctx.time * p["speed"])
    # The script zooms out for ever and ends up flat. Here the zoom settles, so a long clip keeps its look.
    zoom = np.float32(math.exp(-1.08 * (1 - math.exp(-0.18 * float(t) / 1.08))))

    def draw(_u, _v, out, rows):
        r, th = r_[rows], th_[rows]
        ang = th - 0.7 * t - p["swirl"] / (1.5 + r)
        rs = r * zoom
        hue = 0.22 * p["cycle"] * t + ang / TAU + p["hue"] + np.sin(5 * rs + t * 0.5) * 0.03
        sat = np.clip(0.7 + 0.3 * np.sin(3 * r + t), 0, 1) * p["sat"]
        val = np.exp(-2.5 / p["size"] * rs)
        val *= 0.7 + 0.3 * (0.5 + 0.5 * np.sin(TAU * p["pulse"] * t - 6 * r))
        hsv(hue, sat, val, out)

    return bands(ctx, draw)


generator("generator.circle_pulse", "Colour vortex", (
    SPEED,
    num("pulse", "Pulses", 3.0, 0, 10, 0.05, "/s"),
    num("swirl", "Swirl", 2.5, -20, 20, 0.05),
    num("size", "Glow size", 1.0, 0.1, 5, 0.01, "x"),
    num("cycle", "Colour change", 1.0, 0, 5, 0.01, "x", "Colours"),
    num("hue", "Colour offset", 0.0, 0, 1, group="Colours"),
    num("sat", "Saturation", 1.0, 0, 1, group="Colours"),
), _pulse, WGSL_HSV + """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let q = (uv * 2.0 - 1.0) * vec2f(ctx.out.x / ctx.out.y, 1.0);
  let r = length(q) + 1e-6; let T = 6.28318530718; let t = ctx.time * p.speed;
  let zoom = exp(-1.08 * (1.0 - exp(-0.18 * t / 1.08)));
  let ang = atan2(q.y, q.x) - 0.7 * t - p.swirl / (1.5 + r);
  let rs = r * zoom;
  let hue = 0.22 * p.cycle * t + ang / T + p.hue + sin(5.0 * rs + t * 0.5) * 0.03;
  let sat = clamp(0.7 + 0.3 * sin(3.0 * r + t), 0.0, 1.0) * p.sat;
  let val = exp(-2.5 / p.size * rs) * (0.7 + 0.3 * (0.5 + 0.5 * sin(T * p.pulse * t - 6.0 * r)));
  return vec4f(hsv(hue, sat, val), 1.0);
}""", "A pulsing whirl of changing colours, from circle_pulse", ("motion", "background", "loop"))


OBJECTS = 48


def _falling(p, ctx) -> np.ndarray:
    """The falling specks at this moment: x, y, half size, r, g, b for each, in pixels.

    In the script each starts far out, falls at its own speed and starts again when it crosses the
    edge. Its lap number says which random start it is on, so any moment can be asked for.
    """
    n, seed = int(p["objects"]), int(p["seed"])
    t = ctx.time * p["speed"]
    asp, hz = ctx.width / ctx.height, p["horizon"]
    out = np.zeros((OBJECTS, 6), np.float32)
    for i in range(n):
        s = seed * 100 + i
        speed = 0.12 + 0.23 * rnd(s, 1)
        lap_len = 0.95 / speed  # long enough for the farthest start
        lap = t / lap_len + rnd(s, 2)
        no = int(lap)
        start = 0.54 + 0.36 * rnd(s, 3, no) + hz
        r = start - (lap - no) * lap_len * speed
        if r < hz:
            continue
        a = TAU * rnd(s, 4, no) + 1.2 * t
        fade = min((r - hz) / 0.06, 1.0, (start - r) / 0.05)
        size = (1.5 + int(rnd(s, 5, no) * 3)) * unit(ctx)
        out[i] = ((r * math.cos(a) / asp + 1) / 2 * ctx.width, (r * math.sin(a) + 1) / 2 * ctx.height, size,
                  *(fade * (0.6 + 0.4 * rnd(s, 6 + c, no)) for c in range(3)))
    return out


def _black_hole(p, ctx):
    r_, th_ = _polar(ctx.width, ctx.height)
    t = np.float32(ctx.time * p["speed"])
    hz = max(p["horizon"], 0.01)
    base = rnd(p["seed"], 1)
    rate = 0.15 + 0.3 * rnd(p["seed"], 2)

    def draw(_u, _v, out, rows):
        r, th = r_[rows], th_[rows]
        stretch = 1 + np.exp(-((r / hz) ** np.float32(1.6))) * 3
        # Only the moving part is stretched. Stretching the angle itself leaves a seam on the left.
        flow = (-1.2 * t - p["twist"] / (1.2 + r) - 0.35 * r * t) * stretch
        hue = base + rate * p["cycle"] * t + (th + flow) / TAU - 0.35 * r * t + np.sin(7 * r + t) * 0.04
        inside = r < hz
        sat = np.where(inside, 0.2 * (r / hz), np.clip(1 - np.exp(-np.maximum(r - hz, 0) / 0.08), 0, 1))
        val = np.exp(-2 * r) * 0.9 * p["glow"]
        val = np.where(inside, val * (r / hz), val)
        hsv(hue, sat, val, out)

    out = bands(ctx, draw)
    for x, y, s, cr, cg, cb in _falling(p, ctx):
        if cr + cg + cb <= 0:
            continue
        x0, x1, y0, y1 = max(int(x - s - 1), 0), min(int(x + s) + 2, ctx.width), max(int(y - s - 1), 0), min(int(y + s) + 2, ctx.height)
        if x1 > x0 and y1 > y0:
            c = np.clip(s + 0.5 - np.abs(np.arange(y0, y1) + 0.5 - y), 0, 1)[:, None] * np.clip(s + 0.5 - np.abs(np.arange(x0, x1) + 0.5 - x), 0, 1)
            out[y0:y1, x0:x1, :3] += c[..., None].astype(np.float32) * np.array([cr, cg, cb], np.float32)
    np.minimum(out, 1, out=out)
    return out


generator("generator.black_hole", "Black hole", (
    SPEED,
    num("horizon", "Core size", 0.28, 0.02, 1.5, 0.01),
    num("twist", "Twist", 3.0, -30, 30, 0.1),
    num("glow", "Glow", 1.0, 0, 3, 0.01, "x"),
    ParamDef("objects", "Falling specks", "int", 0, 0, OBJECTS, 1, animatable=False),
    num("cycle", "Colour change", 1.0, 0, 5, 0.01, "x"),
    SEED,
), _black_hole, WGSL_HSV + """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let q = (uv * 2.0 - 1.0) * vec2f(ctx.out.x / ctx.out.y, 1.0);
  let r = length(q) + 1e-6; let T = 6.28318530718; let t = ctx.time * p.speed; let hz = max(p.horizon, 0.01);
  let stretch = 1.0 + exp(-pow(r / hz, 1.6)) * 3.0;
  let flow = (-1.2 * t - p.twist / (1.2 + r) - 0.35 * r * t) * stretch;
  let hue = p.base + p.rate * p.cycle * t + (atan2(q.y, q.x) + flow) / T - 0.35 * r * t + sin(7.0 * r + t) * 0.04;
  var sat = clamp(1.0 - exp(-max(r - hz, 0.0) / 0.08), 0.0, 1.0);
  var val = exp(-2.0 * r) * 0.9 * p.glow;
  if (r < hz) { sat = 0.2 * (r / hz); val = val * (r / hz); }
  var o = hsv(hue, sat, val);
  let at = vec2f(px) + 0.5;
  for (var i = 0; i < i32(p.objects); i += 1) {
    let k = i * 6;
    let c = clamp(tab_specks(k + 2) + 0.5 - abs(at - vec2f(tab_specks(k), tab_specks(k + 1))), vec2f(0.0), vec2f(1.0));
    o += c.x * c.y * vec3f(tab_specks(k + 3), tab_specks(k + 4), tab_specks(k + 5));
  }
  return vec4f(min(o, vec3f(1.0)), 1.0);
}""", "Colour spiralling into a dark core, from spiral_black_hole", ("space", "motion", "background"),
          tables=lambda p, ctx: {"specks": _falling(p, ctx).reshape(-1)}, table_names=("specks",),
          uniforms=lambda p, ctx: {"base": rnd(p["seed"], 1), "rate": 0.15 + 0.3 * rnd(p["seed"], 2)}, uniform_names=("base", "rate"))


def _waves(p, ctx) -> list[tuple[float, ...]]:
    """Three waves: direction x and y in cycles over the frame, phase in turns, then the colour."""
    out = []
    t = ctx.time * p["speed"]
    for i in range(3):
        r = [rnd(int(p["seed"]), i, j) for j in range(6)]
        a, cycles = TAU * r[0], (1 + 5 * r[1]) * p["cycles"]
        phase = r[3] + t * (0.8 + 3.2 * r[2])
        amp = 0.5 + 0.5 * r[5]
        c = colorsys.hsv_to_rgb((r[4] + t * (0.05 + 0.3 * rnd(int(p["seed"]), i, 7))) % 1, 1, 1)
        out.append((math.cos(a) * cycles, math.sin(a) * cycles, phase % 1, *(amp * v for v in c)))
    return out


def _gradient_cycle(p, ctx):
    waves = _waves(p, ctx)

    def draw(u, v, out, _r):
        acc = np.zeros((*out.shape[:2], 3), np.float32)
        for dx, dy, ph, *c in waves:
            s = np.sin(((u - 0.5) * dx + (v - 0.5) * dy + ph) * np.float32(TAU)) * 0.5 + 0.5
            acc += s[..., None] * np.array(c, np.float32)
        if p["wrap"]:
            acc *= 255 / 256
            acc -= np.floor(acc)  # the script lets 8-bit numbers run over, which gives its hard bands
        else:
            np.minimum(acc, 1, out=acc)
        out[..., :3] = acc

    return bands(ctx, draw)


def _wave_uniforms(waves):
    return {f"w{i}{j}": v for i, w in enumerate(waves) for j, v in enumerate(w)}


_WAVE_NAMES = tuple(f"w{i}{j}" for i in range(3) for j in range(6))

generator("generator.gradient_cycle", "Gradient waves", (
    SPEED,
    num("cycles", "Wave count", 1.0, 0.1, 6, 0.01, "x"),
    ParamDef("wrap", "Hard bands", "bool", True, animatable=False, tooltip="Bright parts start again from black"),
    SEED,
), _gradient_cycle, """
fn wave(uv: vec2f, dx: f32, dy: f32, ph: f32) -> f32 { return sin(((uv.x - 0.5) * dx + (uv.y - 0.5) * dy + ph) * 6.28318530718) * 0.5 + 0.5; }
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  var o = wave(uv, p.w00, p.w01, p.w02) * vec3f(p.w03, p.w04, p.w05) + wave(uv, p.w10, p.w11, p.w12) * vec3f(p.w13, p.w14, p.w15)
        + wave(uv, p.w20, p.w21, p.w22) * vec3f(p.w23, p.w24, p.w25);
  if (p.wrap > 0.5) { o = fract(o * 255.0 / 256.0); } else { o = min(o, vec3f(1.0)); }
  return vec4f(o, 1.0);
}""", "Three colour waves crossing, from gradient_cycle", ("motion", "background", "rave"),
          uniforms=lambda p, ctx: _wave_uniforms(_waves(p, ctx)), uniform_names=_WAVE_NAMES)


def _cycle_rgb(p, ctx):
    turns = ctx.time * p["speed"] + p["extra"] * min(max(ctx.frame / max(ctx.duration, 1), 0), 1) + p["hue"]
    return colorsys.hsv_to_rgb(turns % 1, p["sat"], p["val"])


def _color_cycle(p, ctx):
    out = np.ones((ctx.height, ctx.width, 4), np.float32)
    out[..., :3] = _cycle_rgb(p, ctx)
    return out


generator("generator.color_cycle", "Colour cycle", (
    num("speed", "Trips round the wheel", 1.0, 0, 10, 0.01, "/s", anim=False),
    num("extra", "Extra over the clip", 1.0, 0, 10, 0.1, "x", tip="Added evenly from the first frame to the last"),
    num("hue", "Start colour", 0.0, 0, 1),
    num("sat", "Saturation", 1.0, 0, 1),
    num("val", "Brightness", 1.0, 0, 1),
), _color_cycle, "fn effect(uv: vec2f, px: vec2i) -> vec4f { return vec4f(p.red, p.green, p.blue, 1.0); }",
          "The whole frame running through every colour, from color_cycle_4k", ("motion", "test"),
          uniforms=lambda p, ctx: dict(zip(("red", "green", "blue"), _cycle_rgb(p, ctx), strict=True)), uniform_names=("red", "green", "blue"))


def _ball(p, ctx) -> dict[str, float]:
    """Where the ball is. A ball between two walls runs a straight path in a mirrored room."""
    k, seed = unit(ctx), int(p["seed"])
    r = max(p["radius"] * k, 0.5)
    a = math.radians(p["angle"]) if p["angle"] else TAU * rnd(seed, 3)
    go = p["speed"] * k * ctx.time
    out, hits = [], 0
    for size, start, d in ((ctx.width, rnd(seed, 1), math.cos(a)), (ctx.height, rnd(seed, 2), math.sin(a))):
        room = size - 2 * r
        if room <= 0:
            out.append(size / 2)
            continue
        q = start + d * go / room
        n = math.floor(q)
        hits += abs(n)
        q -= n
        out.append(r + room * (1 - q if n % 2 else q))
    c = p["color"][:3]
    if p["change"] and hits:
        c = colorsys.hsv_to_rgb(rnd(seed, 10, hits), 0.55 + 0.35 * rnd(seed, 11, hits), 0.8 + 0.2 * rnd(seed, 12, hits))
    return {"bx": out[0], "by": out[1], "br": r, "cr": c[0], "cg": c[1], "cb": c[2]}


def _bouncing_ball(p, ctx):
    q = _ball(p, ctx)
    back = np.asarray(p["back"], np.float32)
    out = np.empty((ctx.height, ctx.width, 4), np.float32)
    out[...] = back
    m = q["br"] + 1.5
    x0, x1, y0, y1 = max(int(q["bx"] - m), 0), min(int(q["bx"] + m) + 1, ctx.width), max(int(q["by"] - m), 0), min(int(q["by"] + m) + 1, ctx.height)
    dx, dy = np.arange(x0, x1) + 0.5 - q["bx"], (np.arange(y0, y1) + 0.5 - q["by"])[:, None]
    c = np.clip(q["br"] - np.sqrt(dx * dx + dy * dy) + 0.5, 0, 1).astype(np.float32)[..., None]
    oa = c + back[3] * (1 - c)
    ball = np.array([q["cr"], q["cg"], q["cb"]], np.float32)
    out[y0:y1, x0:x1, :3] = np.where(oa > 1e-6, (ball * c + back[:3] * back[3] * (1 - c)) / np.maximum(oa, 1e-6), 0)
    out[y0:y1, x0:x1, 3:] = oa
    return out


generator("generator.bouncing_ball", "Bouncing ball", (
    num("radius", "Ball size", 40.0, 2, 500, 1, "pt"),
    num("speed", "Speed", 450.0, 0, 5000, 10, "pt/s", anim=False),
    num("angle", "Start direction", 35.0, 0, 360, 1, "deg", tip="0 lets the variation choose", anim=False),
    ParamDef("change", "New colour on each bounce", "bool", True, animatable=False),
    col("color", "First colour", (0.91, 0.64, 0.24, 1.0)),
    col("back", "Background", (0.0, 0.0, 0.0, 1.0)),
    SEED,
), _bouncing_ball, """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let c = clamp(p.br - length(vec2f(px) + 0.5 - vec2f(p.bx, p.by)) + 0.5, 0.0, 1.0);
  let oa = c + p.back.a * (1.0 - c);
  if (oa <= 1e-6) { return vec4f(0.0); }
  return vec4f((vec3f(p.cr, p.cg, p.cb) * c + p.back.rgb * p.back.a * (1.0 - c)) / oa, oa);
}""", "A ball that changes colour at each wall, from bouncing_ball", ("motion", "test"),
          uniforms=_ball, uniform_names=("bx", "by", "br", "cr", "cg", "cb"))


def _flow_layers(p, ctx) -> list[tuple[float, ...]]:
    out = []
    t = ctx.time * p["speed"]
    for i, (scale, speed) in enumerate(((1.4, 0.35), (2.3, 0.6), (3.7, 0.9))):
        r = [rnd(int(p["seed"]), i, j) for j in range(3)]
        a = TAU * r[0]
        out.append((math.cos(a) * scale * p["scale"], math.sin(a) * scale * p["scale"], (t * speed) % 1, (r[1] + (0.05 + 0.2 * r[2]) * p["cycle"] * t) % 1))
    return out


def _abstract_flow(p, ctx):
    layers = _flow_layers(p, ctx)
    bend = p["bend"]

    def draw(u, v, out, _r):
        x, y = u * 2 - 1, v * 2 - 1
        if bend:
            x, y = x + bend * 0.25 * np.sin(y * 2.6 + layers[0][2] * TAU), y + bend * 0.25 * np.sin(x * 2.1 + layers[0][2] * TAU)
        acc = np.zeros((*out.shape[:2], 3), np.float32)
        tmp = np.empty(out.shape, np.float32)
        for dx, dy, ph, hue in layers:
            w = np.sin((x * dx + y * dy + ph) * np.float32(TAU)) * 0.5 + 0.5
            hsv(hue + 0.15 * w, 0.6 + 0.4 * w, 0.35 + 0.65 * w, tmp)
            acc += tmp[..., :3]
        out[..., :3] = acc / 3

    return bands(ctx, draw)


_FLOW_NAMES = tuple(f"w{i}{j}" for i in range(3) for j in range(4))

generator("generator.abstract_flow", "Abstract flow", (
    SPEED,
    num("scale", "Wave count", 1.0, 0.1, 6, 0.01, "x"),
    num("bend", "Bend", 0.0, 0, 3, 0.01, tip="0 keeps the waves straight"),
    num("cycle", "Colour change", 1.0, 0, 5, 0.01, "x"),
    SEED,
), _abstract_flow, WGSL_HSV + """
fn layer(q: vec2f, dx: f32, dy: f32, ph: f32, hue: f32) -> vec3f {
  let w = sin((q.x * dx + q.y * dy + ph) * 6.28318530718) * 0.5 + 0.5;
  return hsv(hue + 0.15 * w, 0.6 + 0.4 * w, 0.35 + 0.65 * w);
}
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  var q = uv * 2.0 - 1.0; let a = p.w02 * 6.28318530718;
  q = q + p.bend * 0.25 * vec2f(sin(q.y * 2.6 + a), sin(q.x * 2.1 + a));
  return vec4f((layer(q, p.w00, p.w01, p.w02, p.w03) + layer(q, p.w10, p.w11, p.w12, p.w13) + layer(q, p.w20, p.w21, p.w22, p.w23)) / 3.0, 1.0);
}""", "Layered waves with drifting colours, from abstract_flow", ("motion", "background", "painterly"),
          uniforms=lambda p, ctx: _wave_uniforms(_flow_layers(p, ctx)), uniform_names=_FLOW_NAMES)
