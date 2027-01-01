"""Changes pictures from one colour space to another, such as camera log to Rec.709."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..color import ops, spaces, wgsl
from ..color.spaces import PRIMARIES_CHOICES, TRANSFER_CHOICES, TRANSFERS
from .registry import EffectDef, GpuEffect, GpuPass, ParamDef, register

LIMIT = 60000.0  # the most the graphics card's half floats hold, near enough
TONE_CHOICES = (("color", "On, keep colours strong"), ("channels", "On, bright colours fade to white"), ("off", "Off"))


def _tone_mapped(p) -> bool:
    """Only a range larger than a screen's needs folding in, and only when the result is for a screen."""
    return p["tone_map"] != "off" and TRANSFERS[p["in_transfer"]].kind != "display" and TRANSFERS[p["out_transfer"]].kind == "display"


@lru_cache(maxsize=64)
def _scales(src: str, dst: str) -> np.ndarray:
    return spaces.gamut_scales(spaces.gamut_limits(src, dst))


def _transform(img, p, ctx):
    x = spaces.decode(p["in_transfer"], img[..., :3])
    x = np.clip(x * np.float32(2.0 ** p["exposure"]), -LIMIT, LIMIT)
    x = ops.apply_matrix(x, spaces.rgb_to_rgb(p["in_primaries"], p["out_primaries"]))
    if p["compress_gamut"]:
        s = _scales(p["in_primaries"], p["out_primaries"])
        if s.any():
            x = spaces.compress_gamut(x, s)
    if _tone_mapped(p):
        if p["tone_map"] == "channels":
            x = spaces.tone_curve(x, p["white"])
        else:
            m = x.max(-1, keepdims=True)
            x = x * np.where(m > spaces.TONE_KNEE, spaces.tone_curve(m, p["white"]) / np.maximum(m, 1e-6), 1)
    x = spaces.encode(p["out_transfer"], x.astype(np.float32, copy=False))
    return ops.with_rgb(img, np.clip(x, -LIMIT, LIMIT))


# ---------------------------------------------------------------- the same in WGSL

_S = spaces


def _gamma(g: float) -> tuple[str, str]:
    return f"return sign(x) * pow(abs(x), {1 / g});", f"return sign(y) * pow(abs(y), {g});"


def _canon(scale: float, gain: float, off: float) -> tuple[str, str]:
    return (f"let t = x / 0.9; return {off} + sign(t) * {scale} * lg(abs(t) * {gain} + 1.0);",
            f"let d = y - {off}; return sign(d) * (p10(abs(d) / {scale}) - 1.0) / {gain} * 0.9;")


_A, _B = _S._A709, _S._B709
_L3 = _S._C3

# (encode body of x, decode body of y) for each transfer function
_CURVES: dict[str, tuple[str, str]] = {
    "linear": ("return x;", "return y;"),
    "srgb": ("let a = abs(x); return sign(x) * select(1.055 * pow(max(a, 1e-9), 1.0 / 2.4) - 0.055, 12.92 * a, a <= 0.0031308);",
             "let a = abs(y); return sign(y) * select(pow((a + 0.055) / 1.055, 2.4), a / 12.92, a <= 0.04045);"),
    "gamma22": _gamma(2.2), "gamma24": _gamma(2.4), "gamma26": _gamma(2.6),
    "rec709": (f"if (x < {_B}) {{ return 4.5 * x; }} return {_A} * pow(x, 0.45) - {_A - 1};",
               f"if (y < {4.5 * _B}) {{ return y / 4.5; }} return pow((y + {_A - 1}) / {_A}, {1 / 0.45});"),
    "slog3": ("if (x >= 0.01125) { return (420.0 + lg((x + 0.01) / 0.19) * 261.5) / 1023.0; } return (x * 76.2102946929 / 0.01125 + 95.0) / 1023.0;",
              "let c = y * 1023.0; if (c >= 171.2102946929) { return p10((c - 420.0) / 261.5) * 0.19 - 0.01; } return (c - 95.0) * 0.01125 / 76.2102946929;"),
    "slog2": (f"""let t = x / 0.9; var v = t * 3.53881278538813 + 0.030001222851889303;
  if (t >= 0.0) {{ v = 0.432699 * lg(155.0 * t / 219.0 + 0.037584) + 0.646596; }} return v * {_S._VS} + {_S._VO};""",
              f"""let v = (y - {_S._VO}) / {_S._VS}; var t = (v - 0.030001222851889303) / 3.53881278538813;
  if (v >= 0.030001222851889303) {{ t = (p10((v - 0.646596) / 0.432699) - 0.037584) * 219.0 / 155.0; }} return t * 0.9;"""),
    "clog": _canon(0.45310179, 10.1596, 0.12512248),
    "clog2": _canon(0.24136077, 87.099375, 0.092864125),
    "clog3": ("""let t = x / 0.9; if (t < -0.014) { return -0.36726845 * lg(1.0 - 14.98325 * t) + 0.12783901; }
  if (t <= 0.014) { return 1.9754798 * t + 0.12512219; } return 0.36726845 * lg(14.98325 * t + 1.0) + 0.12240537;""",
              """if (y < 0.097465473) { return -(p10((0.12783901 - y) / 0.36726845) - 1.0) / 14.98325 * 0.9; }
  if (y <= 0.15277891) { return (y - 0.12512219) / 1.9754798 * 0.9; } return (p10((y - 0.12240537) / 0.36726845) - 1.0) / 14.98325 * 0.9;"""),
    "logc3": (f"if (x > {_L3[6]}) {{ return {_L3[2]} * lg({_L3[0]} * x + {_L3[1]}) + {_L3[3]}; }} return {_L3[4]} * x + {_L3[5]};",
              f"if (y > {_L3[4] * _L3[6] + _L3[5]}) {{ return (p10((y - {_L3[3]}) / {_L3[2]}) - {_L3[1]}) / {_L3[0]}; }} return (y - {_L3[5]}) / {_L3[4]};"),
    "logc4": (f"if (x >= {_S._C4T}) {{ return (log2({_S._C4A} * x + 64.0) - 6.0) / 14.0 * {_S._C4B} + {_S._C4C}; }} return (x - ({_S._C4T})) / {_S._C4S};",
              f"if (y >= 0.0) {{ return (exp2(min(14.0 * (y - {_S._C4C}) / {_S._C4B} + 6.0, 50.0)) - 64.0) / {_S._C4A}; }} return y * {_S._C4S} + ({_S._C4T});"),
    "log3g10": ("let t = x + 0.01; if (t < 0.0) { return t * 15.1927; } return 0.224282 * lg(t * 155.975327 + 1.0);",
                "if (y < 0.0) { return y / 15.1927 - 0.01; } return (p10(y / 0.224282) - 1.0) / 155.975327 - 0.01;"),
    "vlog": ("if (x < 0.01) { return 5.6 * x + 0.125; } return 0.241514 * lg(x + 0.00873) + 0.598206;",
             "if (y < 0.181) { return (y - 0.125) / 5.6; } return p10((y - 0.598206) / 0.241514) - 0.00873;"),
    "dlog": ("if (x <= 0.0078) { return 6.025 * x + 0.0929; } return lg(x * 0.9892 + 0.0108) * 0.256663 + 0.584555;",
             "if (y <= 0.14) { return (y - 0.0929) / 6.025; } return (p10(3.89616 * y - 2.27752) - 0.0108) / 0.9892;"),
    "flog2": ("if (x < 0.000889) { return 8.799461 * x + 0.092864; } return 0.245281 * lg(5.555556 * x + 0.064829) + 0.384316;",
              "if (y < 0.100686685370811) { return (y - 0.092864) / 8.799461; } return (p10((y - 0.384316) / 0.245281) - 0.064829) / 5.555556;"),
    "pq": (f"let v = pow(max(x * {_S.REFERENCE_WHITE / 10000}, 1e-20), {_S._M1}); return pow(({_S._C1} + {_S._C2} * v) / (1.0 + {_S._C3PQ} * v), {_S._M2});",
           f"let v = pow(clamp(y, 0.0, 1.0), {1 / _S._M2}); return pow(max(v - {_S._C1}, 0.0) / ({_S._C2} - {_S._C3PQ} * v), {1 / _S._M1}) * {10000 / _S.REFERENCE_WHITE};"),
    "hlg": (f"let e = x * {_S.HLG_WHITE}; if (e <= {1 / 12}) {{ return sign(e) * sqrt(3.0 * abs(e)); }} return {_S._HA} * log(12.0 * e - {_S._HB}) + {_S._HC};",
            f"if (y <= 0.5) {{ return sign(y) * y * y / 3.0 / {_S.HLG_WHITE}; }} return (exp(min((y - {_S._HC}) / {_S._HA}, 40.0)) + {_S._HB}) / 12.0 / {_S.HLG_WHITE};"),
    "acescct": ("if (x <= 0.0078125) { return 10.5402377416545 * x + 0.0729055341958355; } return (log2(x) + 9.72) / 17.52;",
                "if (y <= 0.155251141552511) { return (y - 0.0729055341958355) / 10.5402377416545; } return exp2(min(y * 17.52 - 9.72, 50.0));"),
    "acescc": (f"if (x < {2.0**-15}) {{ return (log2({2.0**-16} + max(x, 0.0) * 0.5) + 9.72) / 17.52; }} return (log2(x) + 9.72) / 17.52;",
               f"let v = exp2(min(y * 17.52 - 9.72, 50.0)); if (y <= {(9.72 - 15) / 17.52}) {{ return (v - {2.0**-16}) * 2.0; }} return v;"),
}


@lru_cache(maxsize=512)
def _shader(src: str, dst: str) -> tuple[GpuPass, ...]:
    return (GpuPass(f"""fn lg(x: f32) -> f32 {{ return log(max(x, 1e-10)) * 0.4342944819; }}
fn p10(x: f32) -> f32 {{ return exp(clamp(x, -30.0, 15.0) * 2.302585093); }}
fn enc(x: f32) -> f32 {{ {_CURVES[dst][0]} }}
fn dec(y: f32) -> f32 {{ {_CURVES[src][1]} }}
fn squeeze(v: f32, top: f32, s: f32) -> f32 {{
  let d = (top - v) / max(top, 1e-6); if (d <= {_S.GAMUT_THRESHOLD} || s <= 0.0 || top <= 1e-6) {{ return v; }}
  let n = (d - {_S.GAMUT_THRESHOLD}) / s;
  return top - ({_S.GAMUT_THRESHOLD} + s * n / pow(1.0 + pow(n, {_S.GAMUT_POWER}), 1.0 / {_S.GAMUT_POWER})) * top;
}}
fn tone(x: f32) -> f32 {{
  if (x <= {_S.TONE_KNEE}) {{ return x; }}
  let span = 1.0 - {_S.TONE_KNEE}; let top = max((p.white - {_S.TONE_KNEE}) / span, 1.0); let t = min((x - {_S.TONE_KNEE}) / span, top);
  return {_S.TONE_KNEE} + span * t * (1.0 + t / (top * top)) / (1.0 + t);
}}
{wgsl.MATRIX}
fn effect(uv: vec2f, px: vec2i) -> vec4f {{
  let c = load(px); let lim = vec3f({LIMIT});
  var x = mat_mul(clamp(vec3f(dec(c.r), dec(c.g), dec(c.b)) * exp2(p.exposure), -lim, lim));
  let top = max(max(x.r, x.g), x.b); x = vec3f(squeeze(x.r, top, p.sr), squeeze(x.g, top, p.sg), squeeze(x.b, top, p.sb));
  if (p.tone > 1.5) {{ x = vec3f(tone(x.r), tone(x.g), tone(x.b)); }}
  else if (p.tone > 0.5) {{ let m = max(max(x.r, x.g), x.b); x *= tone(m) / max(m, 1e-6) * step({_S.TONE_KNEE}, m) + 1.0 - step({_S.TONE_KNEE}, m); }}
  return vec4f(clamp(vec3f(enc(x.r), enc(x.g), enc(x.b)), -lim, lim), c.a);
}}"""),)


def _uniforms(p, ctx):
    s = _scales(p["in_primaries"], p["out_primaries"]) if p["compress_gamut"] else (0.0, 0.0, 0.0)
    tone = 0.0 if not _tone_mapped(p) else 2.0 if p["tone_map"] == "channels" else 1.0
    return wgsl.matrix_uniforms(spaces.rgb_to_rgb(p["in_primaries"], p["out_primaries"])) | {"sr": s[0], "sg": s[1], "sb": s[2], "tone": tone}


register(EffectDef(
    "color.space_transform", "Colour space change", "color",
    (ParamDef("in_primaries", "From gamut", "choice", "rec709", choices=PRIMARIES_CHOICES, animatable=False, group="From"),
     ParamDef("in_transfer", "From curve", "choice", "gamma24", choices=TRANSFER_CHOICES, animatable=False, group="From"),
     ParamDef("out_primaries", "To gamut", "choice", "rec709", choices=PRIMARIES_CHOICES, animatable=False, group="To"),
     ParamDef("out_transfer", "To curve", "choice", "gamma24", choices=TRANSFER_CHOICES, animatable=False, group="To"),
     ParamDef("exposure", "Exposure", "float", 0.0, -6.0, 6.0, 0.05, "stops", group="Fit", tooltip="Applied in linear light"),
     ParamDef("tone_map", "Fit bright parts", "choice", "color", choices=TONE_CHOICES, animatable=False, group="Fit",
              tooltip="Used when a camera or HDR curve becomes a screen curve"),
     ParamDef("white", "Level that becomes white", "float", 8.0, 1.0, 64.0, 0.1, group="Fit", tooltip="1 is a white sheet of paper. 8 is three stops above it"),
     ParamDef("compress_gamut", "Bring in colours outside the gamut", "bool", True, animatable=False, group="Fit")),
    cpu=_transform,
    gpu=GpuEffect(lambda p, ctx: _shader(p["in_transfer"], p["out_transfer"]), uniforms=_uniforms,
                  uniform_names=(*wgsl.matrix_names(), "sr", "sg", "sb", "tone")),
    identity=lambda p: p["in_primaries"] == p["out_primaries"] and p["in_transfer"] == p["out_transfer"] and p["exposure"] == 0,
    description="Turns camera log or HDR pictures into Rec.709, or one colour space into another",
    tags=("log", "gamut", "hdr", "camera", "input"),
))
