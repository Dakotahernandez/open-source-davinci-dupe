"""Repairs: noise, banding, flicker and stuck pixels."""

from __future__ import annotations

import numpy as np

from ._lib import (
    choice,
    fl,
    flag,
    frame_seed,
    gauss,
    hash01,
    in_bands,
    integer,
    luma,
    px,
    shader,
    single,
    smoothstep,
    with_alpha,
)
from .registry import EffectDef, GpuEffect, register

# --- Noise in one frame: three rounds of a 5x5 average that skips across edges, each twice as wide ---

_B = (1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16)


def _steps(p, ctx):
    k = max(1.0, float(ctx.scale))
    return [max(1, round(k * 2**i)) for i in range(int(p["size"]))]


def _shift(a, dy, dx, rows):
    """Rows of ``a`` moved by whole pixels, with the edge repeated."""
    h, w = a.shape[:2]
    y = np.clip(np.arange(h)[rows] + dy, 0, h - 1)
    x = np.clip(np.arange(w) + dx, 0, w - 1)
    return a[y][:, x]


def _denoise(img, p, ctx):
    l = luma(img)
    a = img[..., 3]
    y, cb, cr = l, img[..., 2] - l, img[..., 0] - l
    for level, step in enumerate(_steps(p, ctx)):
        sl, sc = _noise_sigmas(p, level)
        stack = np.stack([y, cb, cr, a], -1)

        def band(rows, stack=stack, sl=sl, sc=sc, step=step):
            c = stack[rows]
            sy, sb, sr, ty, tc = 0, 0, 0, 0, 0
            for j in range(5):
                for i in range(5):
                    q = c if i == j == 2 else _shift(stack, (j - 2) * step, (i - 2) * step, rows)
                    d = q - c
                    dl = d[..., 0] ** 2
                    dc = d[..., 1] ** 2 + d[..., 2] ** 2
                    k = _B[i] * _B[j] * (q[..., 3] + 1e-4)
                    wy = k * np.exp(-dl * sl - dc * sc * 0.25)
                    wc = k * np.exp(-dl * sl * 0.25 - dc * sc)
                    sy = sy + wy * q[..., 0]
                    ty = ty + wy
                    sb = sb + wc * q[..., 1]
                    sr = sr + wc * q[..., 2]
                    tc = tc + wc
            return np.stack([sy / ty, sb / tc, sr / tc], -1)

        o = in_bands(band, len(stack), stack.size * 4)
        y, cb, cr = o[..., 0], o[..., 1], o[..., 2]
    y = y + (l - y) * p["keep"]
    r, b = y + cr, y + cb
    g = (y - 0.2126 * r - 0.0722 * b) / 0.7152
    return with_alpha(np.stack([r, g, b], -1), a)


def _noise_sigmas(p, level):
    """1 / (2 sigma^2) for brightness and colour. Later rounds see less noise, so they are stricter."""
    f = 0.6**level
    sl, sc = max(p["luma"] / 100 * 0.2 * f, 1e-4), max(p["chroma"] / 100 * 0.35 * f, 1e-4)
    return 0.5 / sl**2, 0.5 / sc**2


_YCC = """
fn effect(uv: vec2f, px: vec2i) -> vec4f { let c = load(px); let l = dot(c.rgb, FX_LUMA); return vec4f(l, c.b - l, c.r - l, c.a); }"""


def _noise_round(level: int):
    return shader(f"""
fn effect(uv: vec2f, px: vec2i) -> vec4f {{
  let c = load(px); var b = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625); let step = i32(p.st{level});
  var s = vec3f(0.0); var ty = 0.0; var tc = 0.0;
  for (var j = 0; j < 5; j++) {{ for (var i = 0; i < 5; i++) {{
    let q = load(px + vec2i(i - 2, j - 2) * step); let d = q - c; let dl = d.x * d.x * p.sl{level}; let dc = (d.y * d.y + d.z * d.z) * p.sc{level};
    let k = b[i] * b[j] * (q.a + 1e-4); let wy = k * exp(-dl - dc * 0.25); let wc = k * exp(-dl * 0.25 - dc);
    s += vec3f(wy, wc, wc) * q.xyz; ty += wy; tc += wc;
  }} }}
  return vec4f(s / vec3f(ty, tc, tc), c.a);
}}""")


_NOISE_END = shader("""
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let c = load(px); let y = mix(c.x, dot(load0(px).rgb, FX_LUMA), p.keep); let r = y + c.z; let b = y + c.y;
  return vec4f(r, (y - 0.2126 * r - 0.0722 * b) / 0.7152, b, c.a);
}""")


def _noise_uniforms(p, ctx):
    u = {}
    steps = _steps(p, ctx)
    for i in range(4):
        sl, sc = _noise_sigmas(p, i)
        u |= {f"st{i}": float(steps[i]) if i < len(steps) else 1.0, f"sl{i}": sl, f"sc{i}": sc}
    return u


register(EffectDef(
    "repair.denoise", "Reduce noise", "repair",
    (fl("luma", "Brightness noise", 25, 0, 100, 0.5, "%", tip="Raise it until grain in flat areas is gone, then stop"),
     fl("chroma", "Colour noise", 40, 0, 100, 0.5, "%", tip="Coloured speckles can take much more than brightness"),
     integer("size", "Speckle size", 3, 1, 4, tip="Raise it for coarse, blotchy noise"),
     fl("keep", "Keep original grain", 0.1, 0, 1, 0.01, tip="Mixes some of the original back, so skin does not look like plastic")),
    cpu=_denoise,
    gpu=GpuEffect(lambda p, ctx: (shader(_YCC), *(_noise_round(i) for i in range(int(p["size"]))), _NOISE_END),
                  uniforms=_noise_uniforms, uniform_names=tuple(f"{n}{i}" for i in range(4) for n in ("st", "sl", "sc"))),
    description="Smooths noise in flat areas and stops at edges",
    identity=lambda p: p["luma"] <= 0 and p["chroma"] <= 0,
    tags=("noise reduction", "grain", "high iso", "bilateral"),
))

# --- Noise across frames -------------------------------------------------------------------------


def _temporal(img, p, ctx):
    n = int(p["frames"])
    if ctx.source_at is None or n < 1:
        return img.copy()
    limit = p["strength"] / 100 * 0.25
    total, weight = img.copy(), np.ones(img.shape[:2], np.float32)
    reach = max(px(ctx, 2.0), 0.7)
    for o in [*range(-n, 0), *range(1, n + 1)]:
        q = ctx.source_at(o)
        if q is None or q.shape != img.shape:
            continue
        # What moved shows as a difference that survives a small blur, and noise does not.
        d = np.abs(gauss(q[..., :3] - img[..., :3], reach)).max(-1) * (3 if p["protect"] == "strong" else 2 if p["protect"] == "normal" else 1)
        w = 1 - smoothstep(limit * 0.5, limit + 1e-4, d)
        w = w * np.exp(-((np.abs(q[..., :3] - img[..., :3]).max(-1) / (limit * 4 + 1e-4)) ** 2))
        total += q * w[..., None]
        weight += w
    out = total / weight[..., None]
    out[..., 3] = img[..., 3]
    return out.astype(np.float32)


register(EffectDef(
    "repair.denoise_temporal", "Reduce noise over time", "repair",
    (fl("strength", "Strength", 30, 0, 100, 0.5, "%"), integer("frames", "Frames each side", 2, 1, 5, tip="More frames smooth more and take longer"),
     choice("protect", "Protect movement", "normal", (("light", "A little"), ("normal", "Normal"), ("strong", "A lot")),
            tip="Raise it if moving things leave trails")),
    cpu=_temporal, temporal=True,
    description="Averages each still part of the picture with the frames around it, which keeps detail sharp",
    identity=lambda p: p["strength"] <= 0,
    tags=("noise reduction", "temporal"),
))

# --- Flicker -------------------------------------------------------------------------------------


def _levels(img, rows):
    """Average colour of the picture, or of each of 24 bands down it."""
    a = img[..., 3:]
    n = min(24, img.shape[0]) if rows else 1
    edges = np.linspace(0, img.shape[0], n + 1).astype(int)
    v = np.clip(img[..., :3], 0, 1) * a
    return np.stack([v[a0:a1].sum((0, 1)) / max(float(a[a0:a1].sum()), 1e-3) for a0, a1 in zip(edges[:-1], edges[1:], strict=True)])


def _deflicker(img, p, ctx):
    if ctx.source_at is None:
        return img.copy()
    rows = p["mode"] == "bands"
    n = int(p["frames"])
    levels, weights = [], []
    for o in range(-n, n + 1):
        q = img if o == 0 else ctx.source_at(o)
        if q is not None and q.shape == img.shape:
            levels.append(_levels(q, rows))
            weights.append(np.exp(-2 * (o / (n + 0.5)) ** 2))
    levels, w = np.stack(levels), np.array(weights)
    now = _levels(img, rows)
    near = np.exp(-((np.abs(levels - now).max(-1, keepdims=True) / 0.25) ** 2)) * w[:, None, None]  # a cut is not flicker
    want = (levels * near).sum(0) / near.sum(0)
    if not p["color"]:
        now, want = (np.repeat(luma(v)[..., None], 3, -1) for v in (now, want))
    gain = np.clip((want + 0.01) / (now + 0.01), 0.25, 4) ** (p["strength"] / 100)
    if rows and len(gain) > 1:
        y = (np.arange(img.shape[0]) + 0.5) / img.shape[0] * len(gain) - 0.5
        gain = np.stack([np.interp(y, np.arange(len(gain)), gain[:, c]) for c in range(3)], -1)[:, None]
    return with_alpha(img[..., :3] * gain.astype(np.float32), img[..., 3])


register(EffectDef(
    "repair.deflicker", "Remove flicker", "repair",
    (fl("strength", "Strength", 100, 0, 100, 1, "%"),
     integer("frames", "Frames each side", 5, 1, 15, tip="Longer than one flicker, shorter than real changes of light"),
     choice("mode", "Kind", "whole", (("whole", "Whole picture"), ("bands", "Rolling bands")), tip="Rolling bands come from lamps and screens"),
     flag("color", "Even out colour too", True)),
    cpu=_deflicker, temporal=True,
    description="Steadies brightness that pulses from frame to frame, as in time-lapse shots and under some lamps",
    identity=lambda p: p["strength"] <= 0,
    tags=("time-lapse", "lamps", "pulsing"),
))

# --- Banding -------------------------------------------------------------------------------------

_PAIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _band_seeds(p, ctx):
    return {"s1": frame_seed(ctx, 41), "s2": frame_seed(ctx, 42), "s3": frame_seed(ctx, 43)}


def _deband(img, p, ctx):
    h, w = img.shape[:2]
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    s = _band_seeds(p, ctx)
    ang = hash01(x, y, s["s1"]) * 2 * np.pi
    dist = 0.3 + 0.7 * hash01(x, y, s["s2"])
    out = img[..., :3]
    for i in range(3):
        r = px(ctx, p["range"]) * dist * (1 - i / 3)
        dx, dy = np.round(np.cos(ang) * r), np.round(np.sin(ang) * r)
        limit = p["threshold"] / 255 * (1 - 0.25 * i)
        total, ok = 0, True
        for a, b in _PAIRS:
            qx = np.clip(x + a * dx - b * dy, 0, w - 1).astype(np.int32)
            qy = np.clip(y + b * dx + a * dy, 0, h - 1).astype(np.int32)
            q = img[qy, qx]
            total = total + q[..., :3]
            ok = ok & (np.abs(q[..., :3] - out).max(-1) < limit) & (np.abs(q[..., 3] - img[..., 3]) < 0.02)
        out = np.where(ok[..., None], total / 4, out)
    if p["dither"]:
        out = out + ((hash01(x, y, s["s3"]) - 0.5) * p["dither"] / 255)[..., None]
    return with_alpha(out, img[..., 3])


register(EffectDef(
    "repair.deband", "Remove banding", "repair",
    (fl("threshold", "Step size", 4, 0.5, 20, 0.1, tip="Largest step to smooth, in levels out of 255"),
     fl("range", "Reach", 24, 1, 100, 1, "px", tip="About the width of the bands"),
     fl("dither", "Fine grain", 1, 0, 8, 0.1, tip="A touch of noise that hides what is left, also after export")),
    cpu=_deband,
    gpu=single("""
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let c = load(px); let ang = fx_hash(vec2f(px), p.s1) * 6.283185307; let dist = 0.3 + 0.7 * fx_hash(vec2f(px), p.s2);
  var o = c.rgb;
  for (var i = 0; i < 3; i++) {
    let r = p.range * ctx.scale * dist * (1.0 - f32(i) / 3.0);
    let d = vec2i(round(vec2f(cos(ang), sin(ang)) * r)); let limit = p.threshold / 255.0 * (1.0 - 0.25 * f32(i));
    let q0 = load(px + d); let q1 = load(px - d); let q2 = load(px + vec2i(-d.y, d.x)); let q3 = load(px + vec2i(d.y, -d.x));
    let m = max(max(abs(q0.rgb - o), abs(q1.rgb - o)), max(abs(q2.rgb - o), abs(q3.rgb - o)));
    let ma = max(max(abs(q0.a - c.a), abs(q1.a - c.a)), max(abs(q2.a - c.a), abs(q3.a - c.a)));
    if (max(max(m.r, m.g), m.b) < limit && ma < 0.02) { o = (q0.rgb + q1.rgb + q2.rgb + q3.rgb) * 0.25; }
  }
  return vec4f(o + (fx_hash(vec2f(px), p.s3) - 0.5) * p.dither / 255.0, c.a);
}""", uniforms=_band_seeds, uniform_names=("s1", "s2", "s3")),
    description="Smooths visible steps in skies and soft gradients",
    tags=("gradient", "posterised", "sky", "8-bit"),
))

# --- Stuck pixels --------------------------------------------------------------------------------

_RING = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))


def _dead(img, p, ctx):
    n = int(p["size"])
    c = img[..., :3]
    q = np.stack([_shift(c, dy * n, dx * n, slice(None)) for dx, dy in _RING])
    lo, hi = q.min(0), q.max(0)
    bad = ((c > hi + p["threshold"]) | (c < lo - p["threshold"])).any(-1, keepdims=True)
    return with_alpha(np.where(bad, (q.sum(0) - lo - hi) / 6, c), img[..., 3])


register(EffectDef(
    "repair.pixels", "Fix stuck pixels", "repair",
    (fl("threshold", "Threshold", 0.12, 0.01, 1, 0.005, tip="How far a pixel must stand out from all its neighbours"),
     integer("size", "Spot size", 1, 1, 4, unit="px", tip="In pixels of the source. Raise it when the spots are larger than one pixel")),
    cpu=_dead,
    gpu=single("""
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let c = load(px); let n = i32(p.size); var lo = vec3f(1e9); var hi = vec3f(-1e9); var s = vec3f(0.0);
  for (var j = -1; j <= 1; j++) { for (var i = -1; i <= 1; i++) {
    if (i == 0 && j == 0) { continue; }
    let q = load(px + vec2i(i, j) * n).rgb; lo = min(lo, q); hi = max(hi, q); s += q;
  } }
  if (any(c.rgb > hi + p.threshold) || any(c.rgb < lo - p.threshold)) { return vec4f((s - lo - hi) / 6.0, c.a); }
  return c;
}"""),
    description="Replaces single bright or dark dots with the pixels around them",
    tags=("dead pixel", "hot pixel", "dust"),
))
