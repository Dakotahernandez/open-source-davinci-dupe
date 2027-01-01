"""Shared matte clean-up for the keyers and matte tools: shrink or grow, then feather."""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from ._lib import GAUSS_UNIFORMS, fl, gauss, gauss_passes, gauss_uniforms, px, shader
from .registry import GpuEffect

REFINE_PARAMS = (
    fl("grow", "Shrink or grow", 0, -50, 50, 0.1, "px", "Edge", "Below zero eats into the edge, above zero pushes it out"),
    fl("feather", "Feather", 0, 0, 100, 0.1, "px", "Edge", "Softens the edge of the matte"),
)


def _reach(p, ctx):
    g = px(ctx, p["grow"])
    lo = math.floor(abs(g))
    return g, lo, abs(g) - lo


def refine(m: np.ndarray, p, ctx) -> np.ndarray:
    g, lo, frac = _reach(p, ctx)
    if abs(g) > 1e-3:
        f = ndimage.minimum_filter1d if g < 0 else ndimage.maximum_filter1d

        def square(r):
            return m if r == 0 else f(f(m, 2 * r + 1, 0, mode="nearest"), 2 * r + 1, 1, mode="nearest")

        m = square(lo) * (1 - frac) + (square(lo + 1) * frac if frac > 0 else 0)
    s = max(px(ctx, p["feather"]), 0) / 2
    return np.clip(gauss(m.astype(np.float32), s), 0, 1)


# The nearest-edge search is split in two: a solid run, then a comb of runs. Two radii travel side
# by side in red and green, so that parts of a pixel come from mixing whole ones.

_MORPH = """
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let d = AXIS; var o = load(px).rg; let grow = p.mgrow > 0.5;
  for (var i = -REACH; i <= REACH; i++) {
    let j = vec2i(clamp(vec2f(OFFSET), -vec2f(LIMIT), vec2f(LIMIT)));
    let v = vec2f(load(px + d * j.x).r, load(px + d * j.y).g);
    o = select(min(o, v), max(o, v), grow);
  }
  return vec4f(o, load(px).ba);
}"""


def _morph_pass(axis: str, comb: bool):
    code = _MORPH.replace("AXIS", "vec2i(1, 0)" if axis == "x" else "vec2i(0, 1)")
    if comb:
        code = code.replace("REACH", "i32(p.mteeth)").replace("OFFSET", "f32(i) * (2.0 * p.mrun + 1.0)").replace("LIMIT", "vec2f(p.mlo - p.mrun, p.mhi - p.mrun)")
    else:
        code = code.replace("REACH", "i32(p.mrun)").replace("OFFSET", "f32(i)").replace("LIMIT", "p.mrun")
    return shader(code)


def _split(lo: int, frac: float) -> tuple[int, int, int]:
    """(widest radius, run radius, comb teeth each side). The run must fit in the smaller radius."""
    hi = lo + (1 if frac > 0 else 0)
    run = min(lo, max(1, round((math.sqrt(2 * hi + 1) - 1) / 2))) if lo else 0
    return hi, run, math.ceil((hi - run) / (2 * run + 1))


def refine_gpu(matte: str, fin: str, uniforms=None, names=(), start=None, **kw) -> GpuEffect:
    """``matte`` defines fn matte(px: vec2i) -> f32 from load. ``fin`` defines fn fin(m: f32, a: f32, px: vec2i) -> vec4f.

    ``start(p, ctx)`` may give passes that replace ``matte``. They end with vec4f(matte, matte, 0, a), and
    that ``a`` reaches ``fin`` untouched.
    """

    def passes(p, ctx):
        g, lo, frac = _reach(p, ctx)
        out = list(start(p, ctx)) if start else [shader(matte + "fn effect(uv: vec2f, px: vec2i) -> vec4f { let m = matte(px); return vec4f(m, m, 0.0, 1.0); }")]
        if abs(g) > 1e-3:
            _, run, teeth = _split(lo, frac)
            for axis in "xy":
                if run:
                    out.append(_morph_pass(axis, False))
                if teeth:
                    out.append(_morph_pass(axis, True))
        s = max(px(ctx, p["feather"]), 0) / 2
        src = "fn src(px: vec2i) -> vec4f { let c = load(px); return vec4f(mix(c.r, c.g, p.mfrac), 0.0, 0.0, c.a); }\n"
        end = "fn fin(b: vec4f, uv: vec2f, px: vec2i) -> vec4f { return fin_matte(clamp(b.r, 0.0, 1.0), b.a, px); }\n"
        return (*out, *gauss_passes(s, s, ctx, src, fin.replace("fn fin(", "fn fin_matte(") + end, level=0, keep_a=True))

    def uni(p, ctx):
        g, lo, frac = _reach(p, ctx)
        hi, run, teeth = _split(lo, frac)
        s = max(px(ctx, p["feather"]), 0) / 2
        u = gauss_uniforms(s, s, ctx, level=0)
        u.update(fw=float(ctx.width), fh=float(ctx.height), mgrow=float(g > 0), mlo=float(lo), mhi=float(hi),
                 mrun=float(run), mteeth=float(teeth), mfrac=frac if abs(g) > 1e-3 else 0.0)
        if uniforms:
            u.update(uniforms(p, ctx))
        return u

    return GpuEffect(passes, uniforms=uni, uniform_names=GAUSS_UNIFORMS + ("fw", "fh", "mgrow", "mlo", "mhi", "mrun", "mteeth", "mfrac", *names), **kw)
