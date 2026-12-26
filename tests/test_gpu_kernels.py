import numpy as np
import pytest

from parity import check_parity, gpu_runner, test_image
from splicewell.effects import registry
from splicewell.effects.registry import EffectDef, GpuEffect, GpuPass, ParamDef, RenderContext
from splicewell.engine.gpu.device import ShaderError

pytestmark = pytest.mark.gpu


def run(d, params, img=None, img_b=None, **ctx):
    r = gpu_runner()
    up = lambda x: None if x is None else r.rec.upload(np.asarray(x, np.float32))  # noqa: E731
    h, w = (90, 160) if img is None else img.shape[:2]
    return r.rec.read(r.run(d, d.defaults() | params, RenderContext(w, h, **ctx), up(img), up(img_b))).astype(np.float32)


def test_basic_effects():
    check_parity("color.exposure", {"stops": 1.5})
    check_parity("color.exposure", {"stops": -3})
    check_parity("transition.dissolve", progress=0.3)
    check_parity("generator.solid", {"color": (0.1, 0.5, 0.9, 0.5)})


def test_every_kind_of_param_reaches_the_shader():
    d = EffectDef("test.params", "x", "generator", (
        ParamDef("filter", "f", "float", 0.25), ParamDef("n", "n", "int", 3), ParamDef("on", "on", "bool", True),
        ParamDef("mode", "m", "choice", "b", choices=(("a", "A"), ("b", "B"), ("c", "C"))), ParamDef("tint", "t", "color", (0.1, 0.2, 0.3)),
        ParamDef("at", "a", "point", (0.5, 0.75)), ParamDef("words", "w", "text", "hello"),
    ), gpu=GpuEffect((GpuPass("""
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  if (px.y == 0) { return vec4f(p.filter, p.n, p.on, p.mode); }
  if (px.y == 1) { return p.tint; }
  if (px.y == 2) { return vec4f(p.at, p.gain, tab_lut(px.x)); }
  if (px.y == 3) { return vec4f(ctx.size, ctx.frame, ctx.progress); }
  return vec4f(uv, ctx.scale, ctx.time);
}"""),), tables=lambda p, c: {"lut": np.arange(4) * 0.5}, table_names=("lut",), uniforms=lambda p, c: {"gain": len(p["words"])},
        uniform_names=("gain",)))
    out = run(d, {}, frame=48.0, progress=0.5, scale=0.25)
    assert np.allclose(out[0, 0], (0.25, 3, 1, 1), atol=1e-3)
    assert np.allclose(out[1, 9], (0.1, 0.2, 0.3, 1), atol=1e-3)
    assert np.allclose(out[2, 1], (0.5, 0.75, 5, 0.5), atol=1e-3)
    assert out[2, 100, 3] == 1.5  # tables clamp at the end
    assert np.allclose(out[3, 0], (160, 90, 48, 0.5), atol=1e-3)
    assert np.allclose(out[45, 80], (80.5 / 160, 45.5 / 90, 0.25, 2), atol=1e-3)


def test_passes_scale_and_original():
    box = "fn effect(uv: vec2f, px: vec2i) -> vec4f { return samp(uv); }"
    d = EffectDef("test.multi", "x", "blur", gpu=GpuEffect((GpuPass(box, 0.5), GpuPass("""
fn effect(uv: vec2f, px: vec2i) -> vec4f { return vec4f(ctx.tex, ctx.out); }""", 0.5), GpuPass("""
fn effect(uv: vec2f, px: vec2i) -> vec4f { if (px.x == 0) { return load(px); } return load0(px); }"""))))
    img = test_image()
    out = run(d, {}, img)
    assert out[0, 0].tolist() == [80, 45, 80, 45]
    assert np.allclose(out[:, 1:], img[:, 1:], atol=2e-3)


def test_shader_mistakes_name_the_effect_and_line():
    d = EffectDef("test.broken", "x", "blur", gpu=GpuEffect((GpuPass("""
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let c = load(px);
  return vec4f(c.rgb * strength, c.a);
}"""),)))
    with pytest.raises(ShaderError, match=r"test\.broken, line 4: .*strength") as e:
        run(d, {}, test_image())
    assert "return vec4f(c.rgb * strength, c.a);" in str(e.value)
    with pytest.raises(ShaderError, match="line 4"):  # and again from the cache
        run(d, {}, test_image())
    check_parity("color.exposure", {"stops": 1})  # the device still works


def test_textures_are_reused():
    dev = gpu_runner().rec.dev
    d = registry.get("color.exposure")
    run(d, {"stops": 1}, test_image())
    made = dev.stats["textures"]
    for _ in range(5):
        run(d, {"stops": 1}, test_image())
    assert dev.stats["textures"] == made
