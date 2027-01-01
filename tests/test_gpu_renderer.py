"""Whole plans on the graphics card against the numpy renderer."""

from __future__ import annotations

import threading
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from parity import gpu_runner, test_image
from splicewell.effects import registry
from splicewell.effects.registry import EffectDef, GpuEffect, GpuPass, ParamDef
from splicewell.engine.blend import BLEND_MODES
from splicewell.engine.cpu import CpuRenderer
from splicewell.engine.gpu.renderer import GpuRenderer
from splicewell.engine.plan import FramePlan, FxPlan, LayerPlan, NodePlan, TransformPlan, TransitionPlan

pytestmark = pytest.mark.gpu
W, H = 160, 90


def _ramp_matte(img, p, ctx):
    return np.repeat(np.linspace(0, 1, img.shape[1], dtype=np.float32)[None], img.shape[0], 0)


@pytest.fixture(autouse=True)
def test_only_effects():
    defs = [
        EffectDef("test.cpu_only", "x", "stylize", cpu=lambda i, p, c: np.concatenate([1 - i[..., :3], i[..., 3:]], -1)),
        EffectDef("test.ramp", "x", "matte", cpu=_ramp_matte, gpu=GpuEffect((GpuPass(
            "fn effect(uv: vec2f, px: vec2i) -> vec4f { return vec4f(f32(px.x) / (ctx.size.x - 1.0)); }"),))),
        EffectDef("test.ramp_cpu", "x", "matte", cpu=_ramp_matte),
        EffectDef("test.broken", "x", "color", cpu=lambda i, p, c: i * np.float32(0.5), gpu=GpuEffect((GpuPass("fn effect() -> nonsense"),))),
        EffectDef("test.near", "x", "blur", (ParamDef("n", "n", "int", 1),), cpu=lambda i, p, c: (i + c.source_at(-p["n"])) / 2, temporal=True),
    ]
    for d in defs:
        registry._effects[d.id] = d
    yield
    for d in defs:
        registry._effects.pop(d.id)


class Source:
    def __init__(self):
        self.pics = {
            "a": (test_image(320, 180, 0), False), "b": (test_image(320, 180, 1), False), "wide": (test_image(500, 101, 2), False),
            "solid": (np.concatenate([np.clip(test_image(333, 187, 3)[..., :3], 0, 1), np.ones((187, 333, 1), np.float32)], -1), True),
        }

    def picture(self, path, kind, time, max_size=None):
        if path not in self.pics:
            return None
        img = np.clip(self.pics[path][0], 0, 1)
        return np.roll(img, int(time * 24) * 3, 1).astype(np.float32)

    def picture_u8(self, path, kind, time, max_size=None):
        img = self.picture(path, kind, time, max_size)
        if img is None:
            return None
        return (img * 65535 + 0.5).astype(np.uint16) if path == "wide" else (img * 255 + 0.5).astype(np.uint8)


def layer(path="a", **kw):
    img, opaque = SRC.pics.get(path, (np.zeros((9, 16, 4)), True))
    return LayerPlan("c", "media", path=path, media_kind="video", native=img.shape[1::-1], opaque=opaque, source_fps=Fraction(24), **kw)


def plan(*items, **kw):
    kw.setdefault("background", (0.1, 0.2, 0.3, 1.0))
    return FramePlan(W, H, Fraction(24), 5, tuple(items), **kw)


SRC = Source()
_made = {}


def gpu() -> GpuRenderer:
    if "r" not in _made:
        _made["r"] = GpuRenderer(SRC, gpu_runner().rec.dev)
    return _made["r"]


def same(p: FramePlan, w=W, h=H, mean=1.0, worst=8.0, cpu_frames=0):
    r = gpu()
    before = r.stats["cpu_frames"]
    got, want = r.render(p, w, h), CpuRenderer(SRC).render(p, w, h)
    assert r.stats["cpu_frames"] - before == cpu_frames, "drawn on the processor"
    assert got.shape == want.shape and np.isfinite(got).all()
    d = np.abs(np.concatenate([got[..., :3] * got[..., 3:], got[..., 3:]], -1) - np.concatenate([want[..., :3] * want[..., 3:], want[..., 3:]], -1)) * 255
    assert d.mean() <= mean and d.max() <= worst, (d.mean(), d.max(), np.unravel_index(d.argmax(), d.shape))
    return got


@pytest.mark.parametrize("t", [
    TransformPlan(),
    TransformPlan(x=11, y=-7),
    TransformPlan(x=20.4, y=3.3, rotation=33, scale_x=0.8, scale_y=0.8),
    TransformPlan(scale_x=0.09, scale_y=0.09),
    TransformPlan(scale_x=0.13, scale_y=0.6, rotation=-12, anchor_x=20),
    TransformPlan(scale_x=2.7, scale_y=2.2, flip_h=True),
    TransformPlan(crop=(0.1, 0.2, 0.15, 0.05), crop_soft=9, rotation=5, flip_v=True),
    TransformPlan(fit="fill"), TransformPlan(fit="stretch"), TransformPlan(fit="none", scale_x=0.7),
], ids=str)
@pytest.mark.parametrize("path", ["a", "wide", "solid"])
def test_transforms(t, path):
    same(plan(layer(path, transform=t, opacity=0.9)))


def test_output_sizes():
    p = plan(layer("solid"), layer("a", transform=TransformPlan(scale_x=0.4, scale_y=0.4, x=40, rotation=10)))
    for w, h in ((W * 2, H * 2), (80, 45), (81, 47), (90, 160), (1, 1)):
        same(p, w, h)


@pytest.mark.parametrize("mode", [m[0] for m in BLEND_MODES])
def test_blend_modes_match(mode):
    # The steep modes magnify the last bits of a half float near black and white.
    steep = mode in ("color_burn", "color_dodge", "vivid_light", "divide", "hue", "saturation", "soft_light")
    same(plan(layer("a"), layer("b", blend=mode, opacity=0.8)), worst=40 if steep else 8)


def test_effects_with_and_without_shaders():
    fx = lambda *ids: tuple(FxPlan(i, registry.get(i).defaults() | ({"stops": 0.7} if "exposure" in i else {})) for i in ids)  # noqa: E731
    same(plan(layer(effects=fx("color.exposure"))))
    r = gpu()
    n = r.stats["cpu_effects"]
    same(plan(layer(effects=fx("color.exposure", "test.cpu_only", "test.cpu_only", "color.exposure"))))
    assert r.stats["cpu_effects"] == n + 2
    same(plan(layer("b", time=Fraction(4, 24), effects=fx("test.near"))))
    same(plan(layer(effects=fx("test.broken"))))  # a refused shader falls back to numpy
    same(plan(layer(effects=fx("test.broken"))))


def test_grades():
    ex = lambda s: (FxPlan("color.exposure", {"stops": s}),)  # noqa: E731
    n = lambda i, s=0.0, matte=(), inv=False, inputs=("",), mix="serial", op=1.0, base="": NodePlan(  # noqa: E731
        i, ex(s) if s else (), tuple(FxPlan(m, {}) for m in matte), inv, inputs, mix, op, *([base] if base else []))
    from splicewell.model.types import GRADE_INPUT as I

    same(plan(layer(grade=(n("1", 1, inputs=(I,)), n("2", -1, ("test.ramp",), inputs=("1",))))))
    same(plan(layer(grade=(n("1", 1, ("test.ramp", "test.ramp_cpu"), True, inputs=(I,), op=0.6),))))
    par = (n("0", 0.3, inputs=(I,)), n("1", 1, inputs=("0",)), n("2", -1, ("test.ramp",), inputs=("0",)), n("3", 0.2, inputs=("1", "2"), mix="parallel", base="0"))
    same(plan(layer(grade=par)), worst=12)
    lay = par[:3] + (n("3", inputs=("1", "2"), mix="layer"),)
    same(plan(layer(grade=lay)))
    same(plan(layer("solid"), grade=par), worst=12)


def test_transitions_adjustments_groups_and_generators():
    adj = LayerPlan("a", "adjustment", effects=(FxPlan("color.exposure", {"stops": -1.0}),), opacity=0.7)
    tr = TransitionPlan("transition.dissolve", {}, 0.3, layer("a"), layer("b", transform=TransformPlan(scale_x=0.5, scale_y=0.5)))
    same(plan(layer("solid"), tr, adj))
    same(plan(replace(tr, a=None)))
    same(plan(replace(tr, a=layer("gone"), b=layer("gone"))))
    same(plan(tr, replace(adj, transform=TransformPlan(crop=(0.3, 0, 0, 0.3), crop_soft=10, rotation=8), blend="screen")))
    inner = FramePlan(200, 200, Fraction(30), 9, (layer("a"), adj), background=(0, 0, 0, 0))
    same(plan(layer("solid"), LayerPlan("g", "group", group=inner, transform=TransformPlan(rotation=15), opacity=0.5)))
    solid = LayerPlan("s", "generator", generator=FxPlan("generator.solid", {"color": (0.9, 0.3, 0.1, 0.8)}), transform=TransformPlan(scale_x=0.3, x=30))
    same(plan(layer("solid"), solid))
    same(plan())


def test_missing_file_shows_what_is_below():
    out = same(plan(layer("solid"), layer("gone")))
    assert not gpu().complete and out[40, 40, :3].sum() > 0
    same(plan(layer("solid")))
    assert gpu().complete


def test_retimed_layers():
    same(plan(layer("solid", time=Fraction(5, 48), retime="blend", speed=0.5)))
    same(plan(layer("solid", time=Fraction(5, 48), retime="flow", speed=0.5)))


def test_integer_pictures_and_several_in_flight():
    r, c = gpu(), CpuRenderer(SRC)
    ps = [plan(layer("solid", time=Fraction(i, 24)), layer("a", opacity=0.5)) for i in range(4)]
    flying = [r.begin(p, W, H) for p in ps]
    for p, f in zip(ps, flying, strict=True):
        got = f.result()
        assert got.dtype == np.uint8 and (got[..., 3] == 255).all()
        assert np.abs(got.astype(int) - c.render_u8(p, W, H)).max() <= 3
    clear = replace(ps[0], background=(0, 0, 0, 0), items=ps[0].items[1:])
    for kw in ({}, {"alpha": True}):
        d = r.render_u16(clear, W, H, **kw).astype(int) - c.render_u16(clear, W, H, **kw)
        assert np.abs(d).max() <= 6 * 257
    d8 = r.render_u8(plan(background=(0.3, 0.3, 0.3, 1)), W, H, dither=True)
    assert len(np.unique(d8[..., 0])) == 2


def test_two_threads_at_once():
    r1, r2 = gpu(), GpuRenderer(SRC, gpu_runner().rec.dev)
    ps = [plan(layer("solid", time=Fraction(i, 24)), layer("b", transform=TransformPlan(rotation=i * 10, scale_x=0.5, scale_y=0.5))) for i in range(6)]
    want = [CpuRenderer(SRC).render_u8(p, W, H).astype(int) for p in ps]
    bad = []

    def work(r, order):
        for i in order:
            try:
                if np.abs(r.render_u8(ps[i], W, H) - want[i]).max() > 8:
                    bad.append(i)
            except Exception as e:
                bad.append(e)

    ts = [threading.Thread(target=work, args=a) for a in ((r1, range(6)), (r1, range(5, -1, -1)), (r2, [0, 3, 1, 4, 2, 5]), (r2, [5, 5, 0, 0]))]
    [t.start() for t in ts]
    [t.join(60) for t in ts]
    assert not bad
    assert not r1.failure and not r2.failure
    r2.close()


def test_failures_fall_back_and_recover(monkeypatch):
    from splicewell.engine.gpu.device import Device

    dev = Device()
    r = GpuRenderer(SRC, dev)
    p = plan(layer("solid"))
    want = CpuRenderer(SRC).render_u8(p, W, H).astype(int)
    ok = lambda x: np.abs(x - want).max() <= 3  # noqa: E731
    assert ok(r.render_u8(p, W, H))
    # Out of memory once: tidy up and try again.
    real, calls = r.rec.texture, []

    def once(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise dev.wgpu.GPUOutOfMemoryError("Out of memory")
        return real(*a, **k)

    monkeypatch.setattr(r.rec, "texture", once)
    assert ok(r.render_u8(p, W, H)) and r.stats["cpu_frames"] == 0
    # The device is gone: a new one is opened.
    dev.raw.destroy()
    assert ok(r.render_u8(p, W, H))
    assert r.stats["device_resets"] == 1 and not r.failure
    n = r.stats["cpu_frames"]
    assert ok(r.render_u8(p, W, H)) and r.stats["cpu_frames"] == n
    # It never works again: the processor takes over and says why.
    monkeypatch.setattr(GpuRenderer, "_render", lambda *a: 1 / 0)
    for _ in range(8):
        assert ok(r.render_u8(p, W, H))
    assert "processor" in r.failure and r.name.startswith("CPU")


def test_too_large_a_picture_is_drawn_on_the_processor(monkeypatch):
    r = gpu()
    monkeypatch.setattr(r.dev, "max_size", 100)
    same(plan(layer("solid")), cpu_frames=1)
    assert not r.failure


def test_make_renderer():
    from splicewell.engine.select import list_adapters, make_renderer

    assert isinstance(make_renderer(SRC, "cpu"), CpuRenderer)
    a = list_adapters()
    assert a and {"id", "name", "backend", "type", "software"} == set(a[0])
    assert isinstance(make_renderer(SRC, "gpu"), GpuRenderer)
    assert make_renderer(SRC, "no such card").render(plan(), 8, 8).shape == (8, 8, 4)


def test_a_held_picture_is_sent_once_and_a_changed_one_again():
    pic = np.full((H, W, 4), 200, np.uint8)
    pic[..., 3] = 255

    class One:
        def picture_u8(self, *a):
            return pic

    r = GpuRenderer(One(), gpu_runner().rec.dev)
    for i in range(3):
        assert r.render_u8(plan(layer("solid", time=Fraction(i, 60))), W, H)[5, 5, 0] == 200
    assert r.stats["uploads"] == 1
    pic = np.full((H, W, 4), 90, np.uint8)
    pic[..., 3] = 255
    assert r.render_u8(plan(layer("solid")), W, H)[5, 5, 0] == 90
    r.close()


def test_a_title_at_rest_is_sent_once():
    still = np.full((H, W, 4), 0.5, np.float32)
    still.setflags(write=False)
    registry._effects["test.title"] = EffectDef("test.title", "x", "title", cpu=lambda i, p, c: still)
    try:
        r = GpuRenderer(SRC, gpu_runner().rec.dev)
        for f in range(3):
            l = LayerPlan("t", "generator", generator=FxPlan("test.title", {}), frame=f, duration=9)
            out = r.render_u8(plan(l, background=(0, 0, 0, 0)), W, H)
            assert abs(int(out[5, 5, 0]) - 64) <= 1
        assert r.stats["uploads"] == 1
        r.close()
    finally:
        registry._effects.pop("test.title")
