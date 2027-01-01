"""The few effects the first vertical slice needs. Each shows the pattern to follow."""

from __future__ import annotations

import numpy as np

from .registry import EffectDef, GpuEffect, GpuPass, ParamDef, register


def _exposure(img, p, ctx):
    out = img.copy()
    out[..., :3] *= 2.0 ** p["stops"]
    return out


register(EffectDef(
    "color.exposure", "Exposure", "color",
    (ParamDef("stops", "Exposure", "float", 0.0, -6.0, 6.0, 0.05, "stops"),),
    cpu=_exposure,
    gpu=GpuEffect((GpuPass("""
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let c = load(px);
  return vec4f(c.rgb * exp2(p.stops), c.a);
}"""),)),
    identity=lambda p: p["stops"] == 0,
    description="Scales the picture by a power of two for each stop",
))


def mix_premultiplied(a: np.ndarray, b: np.ndarray, t) -> np.ndarray:
    """Blend two straight-alpha pictures without colour fringes at transparent edges."""
    if a.shape == b.shape and (a[..., 3] == 1).all() and (b[..., 3] == 1).all():
        out = np.empty(a.shape, np.float32)
        for y in range(0, len(a), 32):  # rows that stay in the processor's cache
            p, q, o = a[y : y + 32], b[y : y + 32], out[y : y + 32]
            np.subtract(q, p, out=o)
            o *= np.float32(t)
            o += p
        out[..., 3] = 1
        return out
    aa, ba = a[..., 3:4] * (1 - t), b[..., 3:4] * t
    alpha = aa + ba
    rgb = np.where(alpha > 1e-6, (a[..., :3] * aa + b[..., :3] * ba) / np.maximum(alpha, 1e-6), 0)
    return np.concatenate([rgb, alpha], -1).astype(np.float32)


register(EffectDef(
    "transition.dissolve", "Cross dissolve", "transition", (),
    cpu=lambda a, b, p, ctx: mix_premultiplied(a, b, ctx.progress),
    gpu=GpuEffect((GpuPass("""
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let a = load(px); let b = load_b(px);
  let aa = a.a * (1.0 - ctx.progress); let ba = b.a * ctx.progress;
  let o = aa + ba;
  if (o <= 1e-6) { return vec4f(0.0); }
  return vec4f((a.rgb * aa + b.rgb * ba) / o, o);
}"""),)),
))


def _solid(_img, p, ctx):
    out = np.empty((ctx.height, ctx.width, 4), np.float32)
    out[...] = p["color"]
    return out


register(EffectDef(
    "generator.solid", "Solid colour", "generator",
    (ParamDef("color", "Colour", "color", (0.2, 0.2, 0.2, 1.0)),),
    cpu=_solid,
    gpu=GpuEffect((GpuPass("fn effect(uv: vec2f, px: vec2i) -> vec4f { return p.color; }"),)),
))
