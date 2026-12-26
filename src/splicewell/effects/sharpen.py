"""Sharpening."""

from __future__ import annotations

import numpy as np

from ._lib import fl, flag, gauss, gauss_gpu, luma, pixels, premul, px, samp, smoothstep, unpremul, with_alpha
from .registry import EffectDef, register


def _unsharp(img, p, ctx):
    s = px(ctx, p["radius"]) / 2
    d = img[..., :3] - unpremul(gauss(premul(img), s))[..., :3]
    l = luma(d)[..., None]
    if p["luma_only"]:
        d = np.repeat(l, 3, -1)
    k = smoothstep(p["threshold"] * 0.5, p["threshold"] + 1e-4, np.abs(d).max(-1, keepdims=True))
    return with_alpha(img[..., :3] + d * k * (p["amount"] / 100), img[..., 3])


def _s(p, ctx):
    return (px(ctx, p["radius"]) / 2,) * 2


register(EffectDef(
    "sharpen.unsharp", "Sharpen", "sharpen",
    (fl("amount", "Amount", 80, 0, 500, 1, "%"),
     fl("radius", "Radius", 3, 0.2, 100, 0.1, "px", tip="Width of the edges that get crisper"),
     fl("threshold", "Threshold", 0.01, 0, 0.5, 0.001, tip="Leaves smaller differences alone, so noise is not sharpened"),
     flag("luma_only", "Brightness only", True, tip="Avoids coloured edges")),
    cpu=_unsharp,
    gpu=gauss_gpu(_s, fin="""
fn fin(b: vec4f, uv: vec2f, px: vec2i) -> vec4f {
  let c = load0(px); var d = c.rgb - fx_un(b).rgb; let l = dot(d, FX_LUMA); d = select(d, vec3f(l), p.luma_only > 0.5);
  return vec4f(c.rgb + d * fx_smooth(p.threshold * 0.5, p.threshold + 1e-4, max(max(abs(d.r), abs(d.g)), abs(d.b))) * p.amount / 100.0, c.a);
}
"""),
    description="Makes edges crisper by exaggerating their contrast",
    identity=lambda p: p["amount"] <= 0,
    tags=("unsharp mask", "crisp"),
))

_G5 = (1, 4, 6, 4, 1)


def _detail(img, p, ctx):
    h, w = img.shape[:2]
    l = luma(img)
    out = img[..., :3]
    if p["texture"]:
        x, y = pixels(h, w)
        step = max(px(ctx, 1.5), 0.7)
        low = sum(samp(l, x + (i - 2) * step, y, "extend") * _G5[i] for i in range(5)) / 16
        low = sum(samp(low, x, y + (i - 2) * step, "extend") * _G5[i] for i in range(5)) / 16
        d = l - low
        out = out + (d / (1 + 6 * np.abs(d)) * (p["texture"] / 100 * 2.5))[..., None]
    if p["clarity"]:
        b = luma(unpremul(gauss(premul(img), px(ctx, p["radius"]) / 2)))
        d = l - b
        mid = np.clip(4 * l * (1 - l), 0, 1)
        out = out + (d / (1 + 2.5 * np.abs(d)) * mid * (p["clarity"] / 100 * 1.6))[..., None]
    return with_alpha(out, img[..., 3])


_LOW5 = " + ".join(f"{a * b / 256} * dot(samp0(uv + vec2f({i - 2}.0, {j - 2}.0) * st).rgb, FX_LUMA)" for i, a in enumerate(_G5) for j, b in enumerate(_G5))

register(EffectDef(
    "sharpen.detail", "Texture and clarity", "sharpen",
    (fl("texture", "Texture", 25, -100, 100, 1, "%", tip="Fine detail such as skin, cloth and leaves. Below zero smooths it"),
     fl("clarity", "Clarity", 25, -100, 100, 1, "%", tip="Contrast between neighbouring areas, mostly in the midtones"),
     fl("radius", "Clarity size", 80, 5, 400, 1, "px")),
    cpu=_detail,
    gpu=gauss_gpu(_s, fin=f"""
fn fin(b: vec4f, uv: vec2f, px: vec2i) -> vec4f {{
  let c = load0(px); let l = dot(c.rgb, FX_LUMA); let st = max(1.5 * ctx.scale, 0.7) / ctx.size; var o = c.rgb;
  if (p.texture != 0.0) {{
    let low = {_LOW5};
    let d = l - low; o += d / (1.0 + 6.0 * abs(d)) * p.texture / 40.0;
  }}
  let e = l - dot(fx_un(b).rgb, FX_LUMA);
  o += e / (1.0 + 2.5 * abs(e)) * clamp(4.0 * l * (1.0 - l), 0.0, 1.0) * p.clarity / 62.5;
  return vec4f(o, c.a);
}}
"""),
    description="Brings out or calms fine texture and local contrast, without hard outlines",
    identity=lambda p: p["texture"] == 0 and p["clarity"] == 0,
    tags=("local contrast", "definition", "smooth skin"),
))
