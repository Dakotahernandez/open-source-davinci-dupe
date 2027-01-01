"""Smaller colour tools: channel mixer, balance by a picked grey, CDL, roll-off, toning and view helpers."""

from __future__ import annotations

import numpy as np

from ..color import cdl, ops, wgsl
from ..color.white import DISPLAY_GAMMA, neutral_matrix
from .registry import EffectDef, GpuEffect, GpuPass, ParamDef, register

CHANNELS = ("red", "green", "blue")
F = np.float32


def _gpu(code: str, **kw) -> GpuEffect:
    return GpuEffect((GpuPass(code),), **kw)


def _body(expr: str, before: str = "") -> str:
    """A pass that changes ``x``, the colour, and keeps the alpha."""
    return f"{before}\nfn effect(uv: vec2f, px: vec2i) -> vec4f {{\n  let src = load(px); var x = src.rgb;\n  {expr}\n  return vec4f(x, src.a);\n}}"


# ---------------------------------------------------------------- channel mixer


def _mixer(img, p, ctx):
    x = img[..., :3]
    out = ops.apply_matrix(x, np.array([[p[f"{o}_{i}"] for i in CHANNELS] for o in CHANNELS]))
    if p["preserve_luma"]:
        out = out + (ops.luma(x) - ops.luma(out))[..., None]
    return ops.with_rgb(img, out)


register(EffectDef(
    "color.mixer", "Channel mixer", "color",
    tuple(ParamDef(f"{o}_{i}", f"{o.capitalize()} from {i}", "float", 1.0 if o == i else 0.0, -2.0, 2.0, 0.01, group=f"{o.capitalize()} output")
          for o in CHANNELS for i in CHANNELS)
    + (ParamDef("preserve_luma", "Keep brightness", "bool", False, animatable=False, tooltip="Puts each pixel back to the luma it had"),),
    cpu=_mixer,
    gpu=_gpu(_body("""x = vec3f(dot(x, vec3f(p.red_red, p.red_green, p.red_blue)), dot(x, vec3f(p.green_red, p.green_green, p.green_blue)),
    dot(x, vec3f(p.blue_red, p.blue_green, p.blue_blue)));
  if (p.preserve_luma > 0.5) { x += luma(src.rgb) - luma(x); }""", wgsl.LUMA)),
    identity=lambda p: all(p[f"{o}_{i}"] == (o == i) for o in CHANNELS for i in CHANNELS),
    description="Builds each output channel from red, green and blue",
    tags=("channels", "matrix", "grade"),
))


# ---------------------------------------------------------------- balance by a picked colour


def _white_balance(img, p, ctx):
    x = img[..., :3]
    y = ops.spow(ops.apply_matrix(ops.spow(x, DISPLAY_GAMMA), neutral_matrix(p["neutral"])), 1 / DISPLAY_GAMMA)
    return ops.with_rgb(img, x + (y - x) * p["amount"])


register(EffectDef(
    "color.white_balance", "White balance", "color",
    (ParamDef("neutral", "Should be grey", "color", (0.5, 0.5, 0.5, 1.0), tooltip="Pick something in the picture that is grey or white in life"),
     ParamDef("amount", "Amount", "float", 1.0, 0.0, 1.0, 0.01)),
    cpu=_white_balance,
    gpu=_gpu(_body("x = mix(x, spow(mat_mul(spow(x, 2.4)), 1.0 / 2.4), p.amount);", wgsl.SPOW + wgsl.MATRIX),
             uniforms=lambda p, ctx: wgsl.matrix_uniforms(neutral_matrix(p["neutral"])), uniform_names=wgsl.matrix_names()),
    identity=lambda p: p["amount"] == 0 or (p["neutral"][0] == p["neutral"][1] == p["neutral"][2]),
    description="Makes a picked colour neutral and shifts the rest with it",
    tags=("balance", "neutral"),
))


# ---------------------------------------------------------------- CDL and gamma


def _cdl(img, p, ctx):
    return ops.with_rgb(img, cdl.apply(img[..., :3], cdl.Cdl.from_params(p), p["clamp"]))


register(EffectDef(
    "color.cdl", "CDL", "color",
    (ParamDef("slope", "Slope", "wheel", (1.0,) * 4, 0.0, 4.0, 0.005),
     ParamDef("offset", "Offset", "wheel", (0.0,) * 4, -1.0, 1.0, 0.002),
     ParamDef("power", "Power", "wheel", (1.0,) * 4, 0.1, 4.0, 0.005),
     ParamDef("saturation", "Saturation", "float", 1.0, 0.0, 4.0, 0.005),
     ParamDef("clamp", "Limit to 0 to 1", "bool", False, animatable=False, tooltip="The published rule limits. Leave it off to keep highlights")),
    cpu=_cdl,
    gpu=_gpu(_body("""x = x * p.slope.rgb * p.slope.a + p.offset.rgb + p.offset.a;
  if (p.clamp > 0.5) { x = clamp(x, vec3f(0.0), vec3f(1.0)); }
  x = select(x, pow(max(x, vec3f(1e-9)), p.power.rgb * p.power.a), x > vec3f(0.0));
  let y = luma(x); x = y + (x - y) * p.saturation;
  if (p.clamp > 0.5) { x = clamp(x, vec3f(0.0), vec3f(1.0)); }""", wgsl.LUMA)),
    identity=lambda p: not p["clamp"] and cdl.Cdl.from_params(p) == cdl.Cdl(),
    description="Slope, offset, power and saturation, the grade that ASC CDL files carry",
    tags=("cdl", "grade"),
))

register(EffectDef(
    "color.gamma", "Gamma", "color",
    (ParamDef("gamma", "Gamma", "float", 1.0, 0.1, 5.0, 0.01, tooltip="Above 1 brightens the middle"),),
    cpu=lambda img, p, ctx: ops.with_rgb(img, ops.spow(img[..., :3], 1 / max(p["gamma"], 0.01))),
    gpu=_gpu(_body("x = spow(x, 1.0 / max(p.gamma, 0.01));", wgsl.SPOW)),
    identity=lambda p: p["gamma"] == 1,
    description="A power curve on every channel, black and white stay put",
))


# ---------------------------------------------------------------- roll-off and film


def roll_off(x: np.ndarray, knee: float, peak: float) -> np.ndarray:
    """Straight up to ``knee``, then bends so that ``peak`` lands exactly on 1, then holds."""
    span = max(1 - knee, 1e-4)
    top = max((peak - knee) / span, 1.0)
    t = np.clip((x - knee) / span, 0, top)
    return np.where(x > knee, knee + span * t * (1 + t / (top * top)) / (1 + t), x)


ROLL_WGSL = """fn roll(x: vec3f, knee: f32, peak: f32) -> vec3f {
  let span = max(1.0 - knee, 1e-4); let top = max((peak - knee) / span, 1.0);
  let t = clamp((x - knee) / span, vec3f(0.0), vec3f(top));
  return select(x, knee + span * t * (1.0 + t / (top * top)) / (1.0 + t), x > vec3f(knee));
}
"""


def _soft_clip(img, p, ctx):
    x = roll_off(img[..., :3], p["high_knee"], p["high_peak"])
    return ops.with_rgb(img, 1 - roll_off(1 - x, 1 - p["low_knee"], 1 - p["low_floor"]))


register(EffectDef(
    "color.soft_clip", "Soft clip", "color",
    (ParamDef("high_knee", "Highlights bend from", "float", 0.8, 0.0, 1.0, 0.005, group="Highlights"),
     ParamDef("high_peak", "Level that becomes white", "float", 1.5, 1.0, 8.0, 0.01, group="Highlights"),
     ParamDef("low_knee", "Shadows bend from", "float", 0.05, 0.0, 0.5, 0.005, group="Shadows"),
     ParamDef("low_floor", "Level that becomes black", "float", -0.1, -1.0, 0.0, 0.005, group="Shadows")),
    cpu=_soft_clip,
    gpu=_gpu(_body("x = roll(x, p.high_knee, p.high_peak); x = 1.0 - roll(1.0 - x, 1.0 - p.low_knee, 1.0 - p.low_floor);", ROLL_WGSL)),
    description="Brings values outside black and white back in with a gentle bend instead of a hard edge",
    tags=("highlights", "legal", "film"),
))


def _film(img, p, ctx):
    x = img[..., :3]
    t = np.clip(x, 0, 1)
    k = p["contrast"]
    # An S curve with the slope 1 - k at both ends, carried on in a straight line beyond them.
    x = x + k * t * (1 - t) * (2 * t - 1) - k * (x - t)
    y = ops.luma(x)
    s = 1 - p["shadow_desat"] * (1 - ops.smoothstep(0, 0.4, y)) - p["highlight_desat"] * ops.smoothstep(0.6, 1.0, y)
    x = y[..., None] + (x - y[..., None]) * s[..., None]
    f = 0.2 * p["fade"]
    return ops.with_rgb(img, f + x * (1 - f))


register(EffectDef(
    "color.film", "Film tone", "color",
    (ParamDef("contrast", "Curve", "float", 0.4, 0.0, 1.0, 0.01, tooltip="Bends shadows and highlights like a print"),
     ParamDef("shadow_desat", "Fade colour in shadows", "float", 0.3, 0.0, 1.0, 0.01),
     ParamDef("highlight_desat", "Fade colour in highlights", "float", 0.4, 0.0, 1.0, 0.01),
     ParamDef("fade", "Lifted blacks", "float", 0.0, 0.0, 1.0, 0.01)),
    cpu=_film,
    gpu=_gpu(_body("""let t = clamp(x, vec3f(0.0), vec3f(1.0)); let k = p.contrast;
  x += k * t * (1.0 - t) * (2.0 * t - 1.0) - k * (x - t);
  let y = luma(x); let s = 1.0 - p.shadow_desat * (1.0 - sstep(0.0, 0.4, y)) - p.highlight_desat * sstep(0.6, 1.0, y);
  x = y + (x - y) * s; let f = 0.2 * p.fade; x = f + x * (1.0 - f);""", wgsl.LUMA + wgsl.SSTEP)),
    identity=lambda p: not any(p[k] for k in ("contrast", "shadow_desat", "highlight_desat", "fade")),
    description="A soft S curve with weaker colour at both ends of the scale",
    tags=("film", "look"),
))


# ---------------------------------------------------------------- toning


def _split_tone(img, p, ctx):
    x = img[..., :3]
    y = ops.luma(x)
    w = ops.smoothstep(p["balance"] - 0.4, p["balance"] + 0.4, y)[..., None]
    a, b = (F(p[k][:3]) - ops.luma(F(p[k][:3])) for k in ("shadow_color", "highlight_color"))
    return ops.with_rgb(img, x + (a * (1 - w) + b * w) * p["amount"])


register(EffectDef(
    "color.split_tone", "Split tone", "color",
    (ParamDef("shadow_color", "Shadow colour", "color", (0.2, 0.45, 0.55, 1.0)),
     ParamDef("highlight_color", "Highlight colour", "color", (0.65, 0.5, 0.3, 1.0)),
     ParamDef("balance", "Balance", "float", 0.5, 0.0, 1.0, 0.01, tooltip="The brightness where one colour gives way to the other"),
     ParamDef("amount", "Amount", "float", 0.3, 0.0, 1.0, 0.01)),
    cpu=_split_tone,
    gpu=_gpu(_body("""let w = sstep(p.balance - 0.4, p.balance + 0.4, luma(x));
  let a = p.shadow_color.rgb - luma(p.shadow_color.rgb); let b = p.highlight_color.rgb - luma(p.highlight_color.rgb);
  x += mix(a, b, w) * p.amount;""", wgsl.LUMA + wgsl.SSTEP)),
    identity=lambda p: p["amount"] == 0,
    description="One colour in the shadows and another in the highlights, brightness unchanged",
    tags=("toning", "look"),
))

register(EffectDef(
    "color.tint", "Tint", "color",
    (ParamDef("black", "Black becomes", "color", (0.0, 0.0, 0.0, 1.0)),
     ParamDef("white", "White becomes", "color", (1.0, 0.9, 0.75, 1.0)),
     ParamDef("amount", "Amount", "float", 1.0, 0.0, 1.0, 0.01)),
    cpu=lambda img, p, ctx: ops.with_rgb(img, img[..., :3] + (
        F(p["black"][:3]) + ops.luma(img[..., :3])[..., None] * (F(p["white"][:3]) - F(p["black"][:3])) - img[..., :3]) * p["amount"]),
    gpu=_gpu(_body("x = mix(x, p.black.rgb + luma(x) * (p.white.rgb - p.black.rgb), p.amount);", wgsl.LUMA)),
    identity=lambda p: p["amount"] == 0,
    description="Maps the brightness of the picture onto a line between two colours",
    tags=("duotone", "sepia"),
))


def _black_white(img, p, ctx):
    x = img[..., :3]
    w = F([p["red"], p["green"], p["blue"]])
    t = float(w.sum())
    y = (x @ (w / t if abs(t) > 1e-3 else ops.LUMA))[..., None]
    return ops.with_rgb(img, x + (y - x) * p["amount"])


def _bw_uniforms(p, ctx):
    t = p["red"] + p["green"] + p["blue"]
    w = [p[k] / t for k in CHANNELS] if abs(t) > 1e-3 else ops.LUMA
    return {"wr": w[0], "wg": w[1], "wb": w[2]}


register(EffectDef(
    "color.black_white", "Black and white", "color",
    (ParamDef("red", "Red", "float", 0.2126, -1.0, 2.0, 0.01, tooltip="How bright red things become"),
     ParamDef("green", "Green", "float", 0.7152, -1.0, 2.0, 0.01),
     ParamDef("blue", "Blue", "float", 0.0722, -1.0, 2.0, 0.01),
     ParamDef("amount", "Amount", "float", 1.0, 0.0, 1.0, 0.01)),
    cpu=_black_white,
    gpu=_gpu(_body("x = mix(x, vec3f(dot(x, vec3f(p.wr, p.wg, p.wb))), p.amount);"), uniforms=_bw_uniforms, uniform_names=("wr", "wg", "wb")),
    identity=lambda p: p["amount"] == 0,
    description="Greyscale from a mix of the channels. The mix is scaled so that greys keep their level",
    tags=("monochrome",),
))

register(EffectDef(
    "color.invert", "Invert", "color",
    (ParamDef("amount", "Amount", "float", 1.0, 0.0, 1.0, 0.01),),
    cpu=lambda img, p, ctx: ops.with_rgb(img, img[..., :3] + (1 - 2 * img[..., :3]) * p["amount"]),
    gpu=_gpu(_body("x = mix(x, 1.0 - x, p.amount);")),
    identity=lambda p: p["amount"] == 0,
    description="Swaps light and dark, and each colour for its opposite",
    tags=("negative",),
))


def _posterize(img, p, ctx):
    n = max(2, round(p["levels"]))
    return ops.with_rgb(img, np.minimum(np.floor(np.clip(img[..., :3], 0, 1) * n), n - 1) / F(n - 1))


register(EffectDef(
    "color.posterize", "Limit tones", "color",
    (ParamDef("levels", "Levels", "int", 6, 2, 64, 1),),
    cpu=_posterize,
    gpu=_gpu(_body("let n = max(2.0, round(p.levels)); x = min(floor(clamp(x, vec3f(0.0), vec3f(1.0)) * n), vec3f(n - 1.0)) / (n - 1.0);")),
    description="Leaves only a few steps in each channel",
    tags=("posterise", "posterize", "levels", "banding"),
))


# ---------------------------------------------------------------- view helpers

# (upper luma limit, colour or None for grey, what it means). Display-referred Rec.709 levels.
ZONES: tuple[tuple[float, tuple[float, float, float] | None, str], ...] = (
    (0.0, (0.35, 0.10, 0.55), "Below black"),
    (0.03, (0.20, 0.25, 0.80), "Almost black"),
    (0.38, None, ""),
    (0.44, (0.20, 0.65, 0.30), "Mid grey"),
    (0.52, None, ""),
    (0.58, (0.95, 0.60, 0.65), "Light skin"),
    (0.90, None, ""),
    (0.97, (0.95, 0.85, 0.25), "Almost white"),
    (1.0, (0.95, 0.55, 0.15), "White"),
    (float("inf"), (0.90, 0.15, 0.15), "Above white"),
)


def _false_color(img, p, ctx):
    y = ops.luma(img[..., :3])
    out = np.repeat(np.clip(y, 0, 1)[..., None], 3, -1)
    i = np.searchsorted(np.array([z[0] for z in ZONES[:-1]], F), y, side="left")
    for k, (_, c, _name) in enumerate(ZONES):
        if c is not None:
            out[i == k] = c
    return ops.with_rgb(img, out)


def _zones_wgsl() -> str:
    code = "let y = luma(x); x = vec3f(clamp(y, 0.0, 1.0));\n  "
    for k, (hi, c, _) in enumerate(ZONES):
        cond = f"y <= {hi:f}" if k < len(ZONES) - 1 else "true"
        body = f"x = vec3f({c[0]}, {c[1]}, {c[2]});" if c else ""
        code += ("else " if k else "") + f"if ({cond}) {{ {body} }} "
    return _body(code, wgsl.LUMA)


register(EffectDef(
    "color.false_color", "False colour", "color", (),
    cpu=_false_color,
    gpu=_gpu(_zones_wgsl()),
    description="Shows exposure as colour bands. For checking only, switch it off before you export",
    tags=("exposure", "view", "check"),
))


def _gamut_warning(img, p, ctx):
    x = img[..., :3]
    t = p["tolerance"]
    y = np.clip(x, 0, 1) * 0.5 + 0.15 if p["dim"] else x
    out = np.where((x.max(-1) > 1 + t)[..., None], F(p["high_color"][:3]), y)
    return ops.with_rgb(img, np.where((x.min(-1) < -t)[..., None], F(p["low_color"][:3]), out))


register(EffectDef(
    "color.gamut_warning", "Gamut and clipping warning", "color",
    (ParamDef("tolerance", "Ignore less than", "float", 0.004, 0.0, 0.2, 0.001),
     ParamDef("high_color", "Above white", "color", (0.95, 0.15, 0.2, 1.0)),
     ParamDef("low_color", "Below black or outside the gamut", "color", (0.15, 0.5, 0.95, 1.0)),
     ParamDef("dim", "Dim the rest", "bool", True, animatable=False)),
    cpu=_gamut_warning,
    gpu=_gpu(_body("""if (p.dim > 0.5) { x = clamp(x, vec3f(0.0), vec3f(1.0)) * 0.5 + 0.15; }
  let s = src.rgb;
  if (max(max(s.r, s.g), s.b) > 1.0 + p.tolerance) { x = p.high_color.rgb; }
  if (min(min(s.r, s.g), s.b) < -p.tolerance) { x = p.low_color.rgb; }""")),
    description="Marks values that Rec.709 can't hold. For checking only, switch it off before you export",
    tags=("view", "check", "legal"),
))
