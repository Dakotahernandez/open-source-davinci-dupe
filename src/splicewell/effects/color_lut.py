"""Look files: .cube, .3dl and Hald pictures."""

from __future__ import annotations

import numpy as np

from ..color import lut as luts
from ..color import ops
from .registry import EffectDef, GpuEffect, GpuPass, ParamDef, register


def _lut(img, p, ctx):
    lut = luts.load(p["file"])
    if lut is None:
        return img.copy()
    x = img[..., :3]
    y = lut.apply(x)
    k = p["intensity"]
    return ops.with_rgb(img, y if k == 1 else x + (y - x) * k)


def _tables(p, ctx) -> dict[str, np.ndarray]:
    lut = luts.load(p["file"])
    none = np.zeros(1, np.float32)
    if lut is None:
        return {"info": np.zeros(14, np.float32), "shaper": none, "cube": none}
    n1 = 0 if lut.shaper is None else len(lut.shaper)
    n3 = 0 if lut.cube is None else len(lut.cube)
    return {"info": np.array([n1, n3, *lut.shaper_min, *lut.shaper_max, *lut.cube_min, *lut.cube_max], np.float32),
            "shaper": none if n1 == 0 else lut.shaper, "cube": none if n3 == 0 else lut.cube}


register(EffectDef(
    "color.lut", "LUT", "color",
    (ParamDef("file", "File", "file", "", animatable=False, tooltip="A .cube or .3dl file, or a Hald picture"),
     ParamDef("intensity", "Intensity", "float", 1.0, 0.0, 1.0, 0.01)),
    cpu=_lut,
    gpu=GpuEffect((GpuPass("""
fn info3(i: i32) -> vec3f { return vec3f(tab_info(i), tab_info(i + 1), tab_info(i + 2)); }
fn shape(x: f32, c: i32, n: i32) -> f32 {
  let t = clamp(x, 0.0, 1.0) * f32(n - 1); let i = min(i32(t), n - 2);
  return mix(tab_shaper(i * 3 + c), tab_shaper(i * 3 + 3 + c), t - f32(i));
}
fn node(i: i32) -> vec3f { return vec3f(tab_cube(i * 3), tab_cube(i * 3 + 1), tab_cube(i * 3 + 2)); }
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let c = load(px); var x = c.rgb;
  let n1 = i32(tab_info(0)); let n = i32(tab_info(1));
  if (n1 > 1) {
    let v = (x - info3(2)) / (info3(5) - info3(2));
    x = vec3f(shape(v.r, 0, n1), shape(v.g, 1, n1), shape(v.b, 2, n1));
  }
  if (n > 1) {
    let t = clamp((x - info3(8)) / (info3(11) - info3(8)), vec3f(0.0), vec3f(1.0)) * f32(n - 1);
    let i = min(vec3i(t), vec3i(n - 2)); let f = t - vec3f(i); let nn = n * n;
    let base = i.r + n * i.g + nn * i.b; let top = base + 1 + n + nn;
    var first = nn; if (f.r >= f.g && f.r >= f.b) { first = 1; } else if (f.g >= f.b) { first = n; }
    var last = 1; if (f.b <= f.r && f.b <= f.g) { last = nn; } else if (f.g <= f.r) { last = n; }
    let f1 = max(max(f.r, f.g), f.b); let f3 = min(min(f.r, f.g), f.b); let f2 = f.r + f.g + f.b - f1 - f3;
    x = node(base) * (1.0 - f1) + node(base + first) * (f1 - f2) + node(top - last) * (f2 - f3) + node(top) * f3;
  }
  return vec4f(mix(c.rgb, x, p.intensity), c.a);
}"""),), tables=_tables, table_names=("info", "shaper", "cube")),
    identity=lambda p: not p["file"] or p["intensity"] == 0,
    description="Applies a look file. Use a colour space change before it when the file expects log",
    tags=("look", "cube", "grade"),
))
