"""Shared maths for the picture effects: numpy helpers and the WGSL that mirrors them.

Coordinates are in pixels with 0.5 at the middle of the first pixel, x right and y down. "pm" means
premultiplied alpha: everything that averages pixels works on pm pictures, so that see-through
edges never pick up the colour hidden behind them.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from scipy import ndimage

from .registry import GpuEffect, GpuPass, ParamDef

EDGES = (("extend", "Extend the edge"), ("clear", "Transparent"), ("mirror", "Mirror"), ("tile", "Tile"))
_SCIPY_MODE = {"extend": "nearest", "clear": "constant", "mirror": "reflect", "tile": "wrap"}
_PAD_MODE = {"extend": "edge", "clear": "constant", "mirror": "symmetric", "tile": "wrap"}
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
EPS = 1e-5


# --- parameters used by many effects -------------------------------------------------------------

def edge_param(default="extend", group="") -> ParamDef:
    return ParamDef("edge", "Outside the frame", "choice", default, choices=EDGES, animatable=False, group=group,
                    tooltip="What to use where the effect reaches past the edge of the picture")


def centre_param(label="Centre", default=(0.5, 0.5), group="") -> ParamDef:
    return ParamDef("center", label, "point", default, -1.0, 2.0, 0.001, group=group,
                    tooltip="Position in the picture. 0.5, 0.5 is the middle")


def fl(pid, label, default, lo, hi, step=0.01, unit="", group="", tip="") -> ParamDef:
    return ParamDef(pid, label, "float", float(default), float(lo), float(hi), step, unit, group=group, tooltip=tip)


def integer(pid, label, default, lo, hi, group="", tip="", unit="") -> ParamDef:
    return ParamDef(pid, label, "int", default, lo, hi, 1, unit, group=group, tooltip=tip)


def flag(pid, label, default=False, group="", tip="") -> ParamDef:
    return ParamDef(pid, label, "bool", default, animatable=False, group=group, tooltip=tip)


def choice(pid, label, default, choices, group="", tip="") -> ParamDef:
    return ParamDef(pid, label, "choice", default, choices=tuple(choices), animatable=False, group=group, tooltip=tip)


def colour(pid, label, default, group="", tip="") -> ParamDef:
    return ParamDef(pid, label, "color", default, group=group, tooltip=tip)


# --- numpy ---------------------------------------------------------------------------------------

_pool: ThreadPoolExecutor | None = None
_WORKERS = max(1, min(8, os.cpu_count() or 1))


def in_bands(fn, n: int, weight: int):
    """Run ``fn(slice)`` over ``n`` rows, in threads when there is enough work, and join the results."""
    if weight < 250_000 or n < 8 or _WORKERS == 1:
        return fn(slice(0, n))
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(_WORKERS, "fx")
    cuts = np.linspace(0, n, _WORKERS + 1).astype(int)
    return np.concatenate(list(_pool.map(fn, [slice(a, b) for a, b in zip(cuts[:-1], cuts[1:], strict=True)])), 0)


def premul(img: np.ndarray) -> np.ndarray:
    out = img * img[..., 3:4]
    out[..., 3] = img[..., 3]
    return out.astype(np.float32, copy=False)


def unpremul(pm: np.ndarray) -> np.ndarray:
    a = pm[..., 3:4]
    out = np.where(a > EPS, pm / np.maximum(a, EPS), 0)
    out[..., 3] = np.where(pm[..., 3] > EPS, pm[..., 3], 0)
    return out.astype(np.float32, copy=False)


def luma(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * LUMA[0] + rgb[..., 1] * LUMA[1] + rgb[..., 2] * LUMA[2]


def with_alpha(rgb: np.ndarray, a: np.ndarray) -> np.ndarray:
    return np.concatenate([rgb, a if a.ndim == 3 else a[..., None]], -1).astype(np.float32, copy=False)


def smoothstep(a, b, x):
    t = np.clip((x - a) / np.maximum(b - a, 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (b - a) * t


def pixels(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Full (h, w) arrays of pixel-centre x and y."""
    x = np.arange(w, dtype=np.float32) + 0.5
    y = np.arange(h, dtype=np.float32) + 0.5
    return np.broadcast_to(x, (h, w)), np.broadcast_to(y[:, None], (h, w))


def _fold(x, n, edge):
    if edge == "mirror":
        t = x / n
        return np.abs(t - 2 * np.round(t / 2)) * n
    if edge == "tile":
        return x - n * np.floor(x / n)
    return x


def samp(pm: np.ndarray, x: np.ndarray, y: np.ndarray, edge: str = "extend") -> np.ndarray:
    """Bilinear samples of a pm picture ``(H, W, 4)`` or a plane ``(H, W)`` at pixel positions."""
    h, w = pm.shape[:2]
    x, y = np.broadcast_arrays(np.asarray(x, np.float32), np.asarray(y, np.float32))
    pm = np.ascontiguousarray(pm, np.float32)
    flat = pm.view(np.complex128).ravel() if pm.ndim == 3 else pm.ravel()

    def band(rows):
        xx, yy = _fold(x[rows], w, edge), _fold(y[rows], h, edge)
        cov = None
        if edge == "clear":
            cov = np.clip(np.minimum(xx, w - xx) + 0.5, 0, 1) * np.clip(np.minimum(yy, h - yy) + 0.5, 0, 1)
        xx, yy = np.clip(xx - 0.5, 0, w - 1), np.clip(yy - 0.5, 0, h - 1)
        x0, y0 = xx.astype(np.int32), yy.astype(np.int32)
        fx, fy = (xx - x0).astype(np.float32), (yy - y0).astype(np.float32)
        right = (x0 < w - 1).astype(np.int32)
        i0 = y0 * w + x0
        i1 = i0 + (y0 < h - 1) * np.int32(w)

        def get(i):
            v = flat.take(i)
            return v.view(np.float32).reshape(*i.shape, 4) if pm.ndim == 3 else v

        if pm.ndim == 3:
            fx, fy = fx[..., None], fy[..., None]
        top = get(i0) * (1 - fx) + get(i0 + right) * fx
        out = top * (1 - fy) + (get(i1) * (1 - fx) + get(i1 + right) * fx) * fy
        if cov is not None:
            out *= cov[..., None] if pm.ndim == 3 else cov
        return out.astype(np.float32, copy=False)

    return in_bands(band, x.shape[0], x.size) if x.ndim > 1 else band(slice(None))


def halve(a: np.ndarray) -> np.ndarray:
    """Half the size, each pixel the average of four, as a first GPU pass of scale 0.5 does it."""
    h, w = a.shape[:2]
    hh, hw = max(1, round(h * 0.5)), max(1, round(w * 0.5))
    x = np.round((np.arange(hw) + 0.5) / hw * w).astype(int)
    y = np.round((np.arange(hh) + 0.5) / hh * h).astype(int)
    x0, x1, y0, y1 = np.clip(x - 1, 0, w - 1), np.clip(x, 0, w - 1), np.clip(y - 1, 0, h - 1), np.clip(y, 0, h - 1)
    rows = a[y0] + a[y1]
    return (rows[:, x0] + rows[:, x1]) * np.float32(0.25)


def gauss_kernel(sigma: float) -> np.ndarray:
    r = max(1, math.ceil(3 * sigma))
    i = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (i / max(sigma, 1e-6)) ** 2)
    return k / k.sum()


def box_kernel(size: float) -> np.ndarray:
    half = max(size, 1.0) / 2
    r = max(0, math.ceil(half - 0.5))
    k = np.clip(half + 0.5 - np.abs(np.arange(-r, r + 1)), 0, 1)
    return k / k.sum()


def conv_axis(a: np.ndarray, kernel: np.ndarray, axis: int, edge: str) -> np.ndarray:
    """1-D convolution along ``axis``, in threads."""
    b = np.moveaxis(a, 1 - axis, 0)  # split across the other axis
    ax = 1 if b.ndim > 1 else 0
    out = in_bands(lambda s: ndimage.correlate1d(b[s], kernel, ax, np.float32, _SCIPY_MODE[edge]), b.shape[0],
                   a.size // 4 * max(1, len(kernel) // 8))
    return np.moveaxis(out, 0, 1 - axis)


def gauss_axis(a: np.ndarray, sigma: float, axis: int, edge: str) -> np.ndarray:
    if sigma < 0.05:
        return a
    f = int(sigma // 6)
    if f < 2:
        return conv_axis(a, gauss_kernel(sigma), axis, edge)
    # Wide: average groups of f pixels, blur those, and come back up.
    n = a.shape[axis]
    pad = math.ceil(3 * sigma) + 2 * f
    pad += (-(n + 2 * pad) % f + 1) // 2
    b = np.pad(a, [(pad, pad + f) if i == axis else (0, 0) for i in range(a.ndim)], _PAD_MODE[edge])
    m = b.shape[axis] // f
    b = np.moveaxis(b, axis, 0)[: m * f]
    b = b.reshape(m, f, *b.shape[1:]).mean(1, dtype=np.float32)
    b = ndimage.correlate1d(b, gauss_kernel(math.sqrt(max((sigma / f) ** 2 - 1 / 12, 0.01))), 0, np.float32, "nearest")
    pos = (np.arange(n) + pad + 0.5) / f - 0.5
    i = np.floor(pos).astype(int)
    t = (pos - i).astype(np.float32).reshape(-1, *[1] * (b.ndim - 1))
    return np.moveaxis(b[i] * (1 - t) + b[np.minimum(i + 1, m - 1)] * t, 0, axis)


def gauss(pm: np.ndarray, sx: float, sy: float | None = None, edge: str = "extend") -> np.ndarray:
    """Gaussian blur of a picture or plane."""
    sy = sx if sy is None else sy
    return gauss_axis(gauss_axis(pm, sx, 1, edge), sy, 0, edge).astype(np.float32, copy=False)


def hash01(x, y, seed: int) -> np.ndarray:
    """0..1 noise from integer lattice positions; the same bits as fx_hash in WGSL."""
    x = np.asarray(x).astype(np.int64).astype(np.uint32)
    y = np.asarray(y).astype(np.int64).astype(np.uint32)
    with np.errstate(over="ignore"):
        v = x * np.uint32(1597334677) ^ y * np.uint32(3812015801) ^ np.uint32(int(seed) & 0xFFFFFF) * np.uint32(2798796415)
        v = (v ^ (v >> np.uint32(15))) * np.uint32(2246822519)
        v = (v ^ (v >> np.uint32(13))) * np.uint32(3266489917)
        v = v ^ (v >> np.uint32(16))
    return (v >> np.uint32(8)).astype(np.float32) * np.float32(1 / 16777216)


def vnoise(x, y, seed: int) -> np.ndarray:
    """Smooth value noise, one cell per unit."""
    ix, iy = np.floor(x), np.floor(y)
    fx, fy = x - ix, y - iy
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b = hash01(ix, iy, seed), hash01(ix + 1, iy, seed)
    c, d = hash01(ix, iy + 1, seed), hash01(ix + 1, iy + 1, seed)
    return ((a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy).astype(np.float32)


def fbm(x, y, seed: int, octaves: int = 4) -> np.ndarray:
    total, amp, norm = 0.0, 0.5, 0.0
    for i in range(octaves):
        total = total + amp * vnoise(x, y, seed + i * 17)
        norm += amp
        amp *= 0.5
        x, y = x * 2.03 + 11.3, y * 2.03 + 7.7
    return total / norm


def frame_seed(ctx, salt: int = 0, per_frame: bool = True) -> int:
    """A 23-bit seed, small enough to pass to the GPU as a float."""
    return int(ctx.rng(salt, per_frame).integers(0, 1 << 23))


def px(ctx, v: float) -> float:
    """A size given at timeline size, in pixels of the picture being drawn."""
    return float(v) * float(ctx.scale)


# --- WGSL ----------------------------------------------------------------------------------------

# Every shader starts with this. fx_at reads this pass's input when it is straight alpha.
WGSL = """
const FX_LUMA = vec3f(0.2126, 0.7152, 0.0722);
fn fx_pm(c: vec4f) -> vec4f { return vec4f(c.rgb * c.a, c.a); }
fn fx_un(c: vec4f) -> vec4f { if (c.a <= 1e-5) { return vec4f(0.0); } return vec4f(c.rgb / c.a, c.a); }
fn fx_smooth(a: f32, b: f32, x: f32) -> f32 {
  let t = clamp((x - a) / max(b - a, 1e-6), 0.0, 1.0); return t * t * (3.0 - 2.0 * t);
}
fn fx_fold(q: vec2f, n: vec2f, edge: f32) -> vec2f {
  if (edge > 2.5) { return q - n * floor(q / n); }
  if (edge > 1.5) { let t = q / n; return abs(t - 2.0 * round(t / 2.0)) * n; }
  return q;
}
fn fx_cover(q: vec2f, n: vec2f, edge: f32) -> f32 {
  if (edge < 0.5 || edge > 1.5) { return 1.0; }
  let c = clamp(min(q, n - q) + 0.5, vec2f(0.0), vec2f(1.0)); return c.x * c.y;
}
fn fx_at(q0: vec2f, n: vec2f, edge: f32) -> vec4f {
  let q = fx_fold(q0, n, edge);
  let k = fx_cover(q, n, edge); if (k <= 0.0) { return vec4f(0.0); }
  let c = clamp(q - 0.5, vec2f(0.0), n - 1.0);
  let i = vec2i(floor(c)); let f = c - floor(c);
  let top = mix(fx_pm(load(i)), fx_pm(load(i + vec2i(1, 0))), f.x);
  let bot = mix(fx_pm(load(i + vec2i(0, 1))), fx_pm(load(i + vec2i(1, 1))), f.x);
  return mix(top, bot, f.y) * k;
}
fn fx_pat(q0: vec2f, n: vec2f, edge: f32) -> vec4f {
  let q = fx_fold(q0, n, edge);
  return samp(clamp(q, vec2f(0.5), n - 0.5) / n) * fx_cover(q, n, edge);
}
fn fx_hash(q: vec2f, seed: f32) -> f32 {
  let x = bitcast<u32>(i32(q.x)); let y = bitcast<u32>(i32(q.y));
  var v = (x * 1597334677u) ^ (y * 3812015801u) ^ (u32(seed) * 2798796415u);
  v = (v ^ (v >> 15u)) * 2246822519u;
  v = (v ^ (v >> 13u)) * 3266489917u;
  v = v ^ (v >> 16u);
  return f32(v >> 8u) / 16777216.0;
}
fn fx_vnoise(q: vec2f, seed: f32) -> f32 {
  let i = floor(q); var f = q - i; f = f * f * (3.0 - 2.0 * f);
  return mix(mix(fx_hash(i, seed), fx_hash(i + vec2f(1.0, 0.0), seed), f.x),
             mix(fx_hash(i + vec2f(0.0, 1.0), seed), fx_hash(i + vec2f(1.0, 1.0), seed), f.x), f.y);
}
fn fx_fbm(q0: vec2f, seed: f32) -> f32 {
  var q = q0; var t = 0.0; var a = 0.5; var n = 0.0;
  for (var i = 0; i < 4; i++) {
    t += a * fx_vnoise(q, seed + f32(i) * 17.0); n += a; a *= 0.5; q = q * 2.03 + vec2f(11.3, 7.7);
  }
  return t / n;
}
"""


def shader(body: str, scale: float = 1.0) -> GpuPass:
    return GpuPass(WGSL + body, scale)


def single(body: str, **kw) -> GpuEffect:
    return GpuEffect((shader(body),), **kw)


# A Gaussian on the GPU: shrink while the blur is wide, up to three strided passes along each axis,
# then come back up with a smooth filter. About 31 reads a pass however wide the blur.

_STAGES = ("h0", "h1", "h2", "v0", "v1", "v2")


def gauss_names(prefix: str = "") -> tuple[str, ...]:
    return tuple(f"{prefix}{s}{k}" for s in _STAGES for k in ("d", "k", "r")) + (f"{prefix}lw", f"{prefix}lh", f"{prefix}gedge")


GAUSS_UNIFORMS = gauss_names()


@lru_cache(256)
def _stages(sigma: float) -> tuple[tuple[float, float, int], ...]:
    """(stride, sigma, taps each side) of passes that add up to ``sigma`` pixels."""
    if sigma < 0.05:
        return ()
    out, total, stride = [], 0.0, 1.0
    for _ in range(3):
        left = math.sqrt(max(sigma * sigma - total, 1e-6))
        reach = 5.0 * stride if out else 10.0
        s = min(left, reach)
        if left > reach and left < reach * 1.3:
            s = reach * 0.8  # leave the next pass a sensible amount
        out.append((stride, s, max(1, math.ceil(3 * s / stride))))
        total += s * s
        if s >= left - 1e-6:
            break
        stride = max(1.0, min(math.sqrt(total) / 0.6, math.sqrt(sigma * sigma - total)))
    return tuple(out)


def gauss_level(sx: float, sy: float) -> int:
    m = min(sx, sy)
    return 0 if m < 10 else min(6, int(math.log2(m / 5)))


def gauss_uniforms(sx: float, sy: float, ctx, edge: str = "extend", prefix: str = "", level: int | None = None) -> dict[str, float]:
    k = gauss_level(sx, sy) if level is None else level
    f = 2.0**k
    lw, lh = max(1, round(ctx.width / f)), max(1, round(ctx.height / f))
    lose = (1 - 4.0**-k) / 12 + 1 / 3 if k else 0.0
    u = dict.fromkeys(GAUSS_UNIFORMS, 0.0)
    u.update(lw=float(lw), lh=float(lh), gedge=float([e[0] for e in EDGES].index(edge)))
    for axis, s, n in (("h", sx, lw / ctx.width), ("v", sy, lh / ctx.height)):
        s = math.sqrt(max((s * n) ** 2 - lose, 0))
        for i, (stride, sig, r) in enumerate(_stages(round(s, 4))):
            u[f"{axis}{i}d"], u[f"{axis}{i}k"], u[f"{axis}{i}r"] = stride, 0.5 * (stride / sig) ** 2, float(r)
    return {prefix + name: v for name, v in u.items()}


def _stage_code(name: str, prefix: str = "", keep_a: bool = False) -> str:
    n, name = prefix, prefix + name
    step = f"vec2f(p.{name}d, 0.0)" if name[len(n)] == "h" else f"vec2f(0.0, p.{name}d)"
    if name.endswith("0"):  # neighbours in pairs, since one filtered read between two pixels gives both
        return f"""
fn effect(uv: vec2f, px: vec2i) -> vec4f {{
  let n = vec2f(p.{n}lw, p.{n}lh); let q = uv * n; let d = {step}; let r = i32(p.{name}r);
  var s = fx_pat(q, n, p.{n}gedge); var t = 1.0; let far = d * f32(r + 1);
  if (any(q - far < vec2f(0.0)) || any(q + far > n)) {{  // near the frame's edge, where pairs may straddle it
    for (var i = 1; i <= r; i++) {{
      let w = exp(-f32(i * i) * p.{name}k); s += w * (fx_pat(q + d * f32(i), n, p.{n}gedge) + fx_pat(q - d * f32(i), n, p.{n}gedge)); t += 2.0 * w;
    }}
    return {"vec4f(s.rgb / t, load(px).a)" if keep_a else "s / t"};
  }}
  for (var i = 1; i <= r; i += 2) {{
    let w1 = exp(-f32(i * i) * p.{name}k); let w2 = select(0.0, exp(-f32((i + 1) * (i + 1)) * p.{name}k), i < r);
    let w = max(w1 + w2, 1e-20); let o = d * (f32(i) + w2 / w);
    s += w * (fx_pat(q + o, n, p.{n}gedge) + fx_pat(q - o, n, p.{n}gedge)); t += 2.0 * w;
  }}
  return {"vec4f(s.rgb / t, load(px).a)" if keep_a else "s / t"};
}}"""
    return f"""
fn effect(uv: vec2f, px: vec2i) -> vec4f {{
  let n = vec2f(p.{n}lw, p.{n}lh); let q = uv * n; let d = {step}; let r = i32(p.{name}r);
  var s = vec4f(0.0); var t = 0.0;
  for (var i = -r; i <= r; i++) {{
    let w = exp(-f32(i * i) * p.{name}k); s += w * fx_pat(q + d * f32(i), n, p.{n}gedge); t += w;
  }}
  return {"vec4f(s.rgb / t, load(px).a)" if keep_a else "s / t"};
}}"""


_UP = """
fn fx_up(uv: vec2f, n: vec2f) -> vec4f {
  let q = uv * n - 0.5; let i = floor(q); let f = q - i;
  let g = 1.0 - f;
  let w0 = g * g * g / 6.0; let w1 = 2.0 / 3.0 - 0.5 * f * f * (2.0 - f);
  let w2 = 2.0 / 3.0 - 0.5 * g * g * (2.0 - g); let w3 = f * f * f / 6.0;
  let a = w0 + w1; let b = w2 + w3;
  let lo = clamp((i - 0.5 + w1 / a) / n, 0.5 / n, 1.0 - 0.5 / n); let hi = clamp((i + 1.5 + w3 / b) / n, 0.5 / n, 1.0 - 0.5 / n);
  return (samp(lo) * a.x + samp(vec2f(hi.x, lo.y)) * b.x) * a.y + (samp(vec2f(lo.x, hi.y)) * a.x + samp(hi) * b.x) * b.y;
}
"""

SRC_PM = "fn src(px: vec2i) -> vec4f { return fx_pm(load(px)); }\n"


def gauss_passes(sx: float, sy: float, ctx, src: str = SRC_PM, fin: str = "", prefix: str = "", level: int | None = None,
                 keep_a: bool = False) -> tuple[GpuPass, ...]:
    """Blur ``src(px)``, which must return a pm colour, and finish with ``fin``.

    ``fin`` defines ``fn fin(b: vec4f, uv: vec2f, px: vec2i) -> vec4f``, given the blurred pm colour.
    ``keep_a`` passes the fourth channel through untouched, at level 0 only.
    """
    k = gauss_level(sx, sy) if level is None else level
    u = gauss_uniforms(sx, sy, ctx, level=k)
    out = []
    if k:
        out.append(shader(src + """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let i = vec2i(round(uv * ctx.size));
  return 0.25 * (src(i) + src(i - vec2i(1, 0)) + src(i - vec2i(0, 1)) + src(i - vec2i(1, 1)));
}""".replace("ctx.size", "vec2f(p.fw, p.fh)"), 0.5))
        for j in range(2, k + 1):
            out.append(shader("fn effect(uv: vec2f, px: vec2i) -> vec4f { return samp(uv); }", 0.5**j))
    else:
        out.append(shader(src + "fn effect(uv: vec2f, px: vec2i) -> vec4f { return src(px); }"))
    out += [shader(_stage_code(s, prefix, keep_a), 0.5**k) for s in _STAGES if u[s + "r"] > 0]
    fin = fin or "fn fin(b: vec4f, uv: vec2f, px: vec2i) -> vec4f { return fx_un(b); }\n"
    read = f"fx_up(uv, vec2f(p.{prefix}lw, p.{prefix}lh))" if k else "load(px)"
    out.append(shader(_UP + fin + f"fn effect(uv: vec2f, px: vec2i) -> vec4f {{ return fin({read}, uv, px); }}"))
    return tuple(out)


def gauss_gpu(sigma, edge=lambda p: "extend", src: str = SRC_PM, fin: str = "", uniforms=None, names=(), **kw) -> GpuEffect:
    """A GpuEffect built on a blur. ``sigma(p, ctx) -> (sx, sy)`` in pixels of the drawn picture."""

    def uni(p, ctx):
        u = gauss_uniforms(*sigma(p, ctx), ctx, edge(p))
        u["fw"], u["fh"] = float(ctx.width), float(ctx.height)
        if uniforms:
            u.update(uniforms(p, ctx))
        return u

    return GpuEffect(lambda p, ctx: gauss_passes(*sigma(p, ctx), ctx, src, fin), uniforms=uni,
                     uniform_names=GAUSS_UNIFORMS + ("fw", "fh") + tuple(names), **kw)
