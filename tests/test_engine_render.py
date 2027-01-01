"""The renderer's geometry, layering and edge cases, on synthetic pictures with no files."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from splicewell.engine.blend import BLEND_MODES, BLENDS
from splicewell.engine.cpu import CpuRenderer
from splicewell.engine.geometry import decode_size, first_visible
from splicewell.engine.plan import FramePlan, FxPlan, LayerPlan, TransformPlan, TransitionPlan, plan_frame
from splicewell.engine.retime import Retimer
from splicewell.model import (
    Animated,
    Clip,
    Keyframe,
    MediaItem,
    Transition,
    VideoInfo,
    new_project,
    new_timeline,
    replace_track,
)
from splicewell.model.types import source_time

W, H = 64, 36


class Pictures:
    """A FrameSource that draws: ``path`` names a function or a colour."""

    def __init__(self, **pics):
        self.pics, self.asked = pics, []

    def picture(self, path, kind, time, max_size=None):
        self.asked.append((path, time, max_size))
        p = self.pics.get(path)
        if p is None:
            return None
        img = p(time) if callable(p) else p
        img = np.asarray(img, np.float32)
        if img.ndim == 1:
            c, img = img, np.ones((H, W, 4), np.float32)
            img[..., : len(c)] = c
        img = img.copy()
        img.setflags(write=False)
        return img


def media(path, native=(W, H), **kw):
    kw.setdefault("opaque", True)
    return LayerPlan("c", "media", path=path, media_kind="video", native=native, **kw)


def plan(*items, size=(W, H), **kw):
    return FramePlan(*size, Fraction(24), 0, tuple(items), **kw)


RED, GREEN, BLUE = (1.0, 0, 0), (0, 1.0, 0), (0, 0, 1.0)
SRC = Pictures(red=RED, green=GREEN, blue=BLUE, half=(0.5, 0.5, 0.5, 0.5))


def draw(p, src=SRC, w=None, h=None):
    return CpuRenderer(src).render(p, w or p.width, h or p.height)


def test_rotated_and_scaled_square_lands_on_the_expected_pixels():
    sq = np.zeros((100, 100, 4), np.float32)
    sq[...] = (0.2, 0.6, 1.0, 1.0)
    t = TransformPlan(x=30, y=-10, scale_x=0.5, scale_y=0.25, rotation=90, fit="none")
    out = draw(plan(media("sq", (100, 100), transform=t), size=(200, 100), background=(0, 0, 0, 0)), Pictures(sq=sq))
    a = out[..., 3]
    # 50 x 25 turned a quarter is 25 wide and 50 high, centred on (130, 40).
    ys, xs = np.nonzero(a > 0.4)
    assert (xs.min(), xs.max() + 1) == (117, 143) and (ys.min(), ys.max() + 1) == (15, 65)
    assert abs(a.sum() - 1250) < 1
    assert np.allclose(out[40, 130], (0.2, 0.6, 1, 1), atol=1e-6)


def test_rotation_is_clockwise_and_flips_mirror():
    img = np.ones((H, W, 4), np.float32)
    img[:, : W // 2, :3], img[:, W // 2 :, :3] = RED, BLUE
    src = Pictures(p=img)
    out = draw(plan(media("p", transform=TransformPlan(rotation=90))), src)
    assert out[H // 2 - 8, W // 2, 0] == 1 and out[H // 2 + 8, W // 2, 2] == 1  # left side is now on top
    out = draw(plan(media("p", transform=TransformPlan(flip_h=True))), src)
    assert out[10, 5, 2] == 1 and out[10, 60, 0] == 1


def test_enlarged_picture_has_no_see_through_edge():
    out = draw(plan(media("red"), background=(0, 0, 0, 0)), w=W * 3, h=H * 3)
    assert np.allclose(out, (1, 0, 0, 1))


def test_shrinking_does_not_shimmer():
    fine = np.ones((512, 512, 4), np.float32)
    fine[..., :3] = (np.indices((512, 512)).sum(0) % 2)[..., None]  # one-pixel checks average to grey
    for scale in (0.5, 0.3, 0.11):
        out = draw(plan(media("f", (512, 512), transform=TransformPlan(scale_x=scale, scale_y=scale, rotation=20)), size=(512, 512)), Pictures(f=fine))
        assert np.abs(out[240:272, 240:272, :3] - 0.5).max() < 0.03, scale


def test_crop_and_softness():
    t = TransformPlan(crop=(0.25, 0, 0, 0.5))
    a = draw(plan(media("red", transform=t), background=(0, 0, 0, 0)))[..., 3]
    assert a[:18, 16:].min() == 1 and a[:, :16].max() == 0 and a[18:].max() == 0
    a = draw(plan(media("red", transform=replace(t, crop_soft=8)), background=(0, 0, 0, 0)))[..., 3]
    assert 0.4 < a[5, 16] < 0.7 and a[5, 21] == 1 and a[5, 11] == 0 and a[0, 30] == 1 and a[5, 63] == 1


@pytest.mark.parametrize("t", [
    TransformPlan(scale_x=0), TransformPlan(scale_y=0), TransformPlan(crop=(0.5, 0.5, 0, 0)), TransformPlan(x=1000), TransformPlan(y=-37)])
def test_unseen_layers_are_not_even_decoded(t):
    src = Pictures(red=RED)
    assert np.allclose(draw(plan(media("red", transform=t)), src), (0, 0, 0, 1))
    assert not src.asked


def test_opaque_layer_hides_those_below_but_not_when_its_file_is_missing():
    src = Pictures(red=RED, green=GREEN)
    p = plan(media("red"), media("green"))
    assert first_visible(p, W, H) == 1 and np.allclose(draw(p, src), (0, 1, 0, 1))
    assert [a[0] for a in src.asked] == ["green"]
    r = CpuRenderer(src)
    assert np.allclose(r.render(plan(media("red"), media("gone")), W, H), (1, 0, 0, 1)) and not r.complete
    r.render(p, W, H)
    assert r.complete
    for top in (media("green", opacity=0.5), media("green", opaque=False), media("green", blend="add"),
                media("green", transform=TransformPlan(scale_x=0.9)), media("green", effects=(FxPlan("blur.unknown", {}),))):
        assert first_visible(plan(media("red"), top), W, H) == 0


def test_transition_with_a_missing_side():
    for a, b, want in ((media("red"), media("gone"), RED), (None, media("green"), GREEN), (media("gone"), media("gone"), (0, 0, 0))):
        out = draw(plan(TransitionPlan("transition.dissolve", {}, 0.25 if a and b else 0.75, a, b)))
        assert np.allclose(out[..., :3], np.array(want) * 0.75, atol=1e-6)


def test_adjustment_layer():
    adj = LayerPlan("a", "adjustment", effects=(FxPlan("color.exposure", {"stops": -1.0}),))
    assert np.allclose(draw(plan(media("red"), adj)), (0.5, 0, 0, 1))
    assert np.allclose(draw(plan(media("red"), replace(adj, opacity=0.5))), (0.75, 0, 0, 1))
    half = draw(plan(media("red"), replace(adj, transform=TransformPlan(crop=(0.5, 0, 0, 0)))))
    assert np.allclose(half[:, :31], (1, 0, 0, 1)) and np.allclose(half[:, 33:], (0.5, 0, 0, 1))
    # Over a see-through picture it must not make it more solid.
    out = draw(plan(media("half", opaque=False), adj, background=(0, 0, 0, 0)))
    assert np.allclose(out, (0.25, 0.25, 0.25, 0.5))
    # And over a transition.
    out = draw(plan(TransitionPlan("transition.dissolve", {}, 0.5, media("red"), media("blue")), adj))
    assert np.allclose(out, (0.25, 0, 0.25, 1))


def test_group_and_another_output_shape():
    inner = FramePlan(100, 50, Fraction(30), 3, (media("green", transform=TransformPlan(scale_x=0.5, scale_y=0.5)),), background=(0, 0, 0, 0))
    out = draw(plan(media("red"), LayerPlan("g", "group", group=inner)))
    assert np.allclose(out[18, 32], (0, 1, 0, 1)) and np.allclose(out[2, 2], (1, 0, 0, 1))
    tall = draw(plan(media("red")), w=64, h=100)  # bars above and below, not a stretched picture
    assert np.allclose(tall[50], (1, 0, 0, 1)) and np.allclose(tall[5], (0, 0, 0, 1)) and np.allclose(tall[95], (0, 0, 0, 1))


def test_zoomed_4k_clip_is_decoded_bigger():
    p = plan(size=(1920, 1080))
    l = media("x", (3840, 2160))
    assert decode_size(l, p, 1920, 1080) == (1920, 1080)
    assert decode_size(replace(l, transform=TransformPlan(scale_x=1.8, scale_y=1.8)), p, 1920, 1080) == (3840, 2160)
    assert decode_size(replace(l, transform=TransformPlan(fit="none")), p, 960, 540) == (1920, 1080)
    # fit "none" keeps its size on screen when it was decoded smaller
    small = np.ones((18, 32, 4), np.float32)
    out = draw(plan(media("s", (32 * 2, 18 * 2), transform=TransformPlan(fit="none")), size=(128, 72), background=(0, 0, 0, 0)), Pictures(s=small))
    assert abs(out[..., 3].sum() - 64 * 36) < 1


@pytest.mark.parametrize("mode", [m[0] for m in BLEND_MODES])
def test_blend_modes(mode):
    d, s = (x.reshape(-1, 1, 1).repeat(3, 2).astype(np.float32) for x in np.meshgrid(np.linspace(0, 1, 11), np.linspace(0, 1, 11)))
    out = np.asarray(BLENDS[mode](d, s))
    assert np.isfinite(out).all() and out.min() >= -1e-6 and out.max() <= 2 + 1e-6
    neutral = {"multiply": 1, "color_burn": 1, "linear_burn": 1, "darken": 1, "divide": 1, "screen": 0, "lighten": 0, "add": 0, "color_dodge": 0,
               "difference": 0, "exclusion": 0, "subtract": 0, "soft_light": 0.5, "hard_light": 0.5, "vivid_light": 0.5, "linear_light": 0.5, "pin_light": 0.5}
    if mode in neutral:
        assert np.allclose(BLENDS[mode](d, np.full_like(d, neutral[mode])), d, atol=2e-3)


def test_color_blend_modes_take_the_right_part():
    d, s = np.array([[[0.6, 0.4, 0.3]]]), np.array([[[0.2, 0.3, 0.7]]])
    lum = lambda c: float(c @ (0.2126, 0.7152, 0.0722))  # noqa: E731
    assert abs(lum(BLENDS["color"](d, s)[0, 0]) - lum(d[0, 0])) < 1e-6
    assert abs(lum(BLENDS["luminosity"](d, s)[0, 0]) - lum(s[0, 0])) < 1e-6
    sat = BLENDS["saturation"](d, s)[0, 0]
    assert abs((sat.max() - sat.min()) - 0.5) < 1e-6 and sat.argmax() == 0


def test_integer_output():
    r = CpuRenderer(SRC)
    out = r.render_u8(plan(media("half", opaque=False), background=(0, 0, 0, 0)), W, H)
    assert out.dtype == np.uint8 and out[3, 3].tolist() == [64, 64, 64, 255]
    assert r.render_u8(plan(media("half", opaque=False), background=(0, 0, 0, 0)), W, H, alpha=True)[3, 3].tolist() == [128, 128, 128, 128]
    assert r.render_u16(plan(media("red")), W, H)[0, 0].tolist() == [65535, 0, 0, 65535]
    grey = Pictures(g=(100.5 / 255,) * 3)
    d = CpuRenderer(grey).render_u8(plan(media("g")), W, H, dither=True)[..., 0]
    assert set(np.unique(d)) == {100, 101} and abs(d.mean() - 100.5) < 0.05


# ---- retiming


def moving(time):
    """A soft pattern that moves 8 pixels to the right in each frame of 24."""
    n = float(time * 24)
    y, x = np.mgrid[:120, :200].astype(np.float32)
    x = x - 8 * n
    v = 0.5 + 0.2 * np.sin(x / 7) * np.cos(y / 9) + 0.2 * np.sin(x / 17 + y / 13)
    return np.stack([v, v, 1 - v, np.ones_like(v)], -1)


def test_in_between_frames():
    a, b, mid = moving(Fraction(2, 24)), moving(Fraction(3, 24)), moving(Fraction(5, 48))
    r = Retimer()
    near = (slice(10, -10), slice(20, -20))
    blend = np.abs(r.mix(a, b, 0.5, "blend") - mid)[near].mean()
    flow = np.abs(r.mix(a, b, 0.5, "flow") - mid)[near].mean()
    assert flow < 0.01 and flow < blend / 5
    # A cut has no movement to follow: it must look like the plain mix, not like a smear.
    cut = 1 - np.roll(b, 60, 1)
    cut[..., 3] = 1
    assert np.abs(r.mix(a, cut, 0.5, "flow") - r.mix(a, cut, 0.5, "blend")).mean() < 0.06


def test_renderer_mixes_neighbouring_frames():
    src = Pictures(count=lambda t: (float(t * 24) / 10,) * 3)
    l = media("count", source_fps=Fraction(24), time=Fraction(5, 48), retime="blend", speed=0.5)
    assert np.allclose(draw(plan(l), src)[0, 0, :3], 0.25, atol=1e-6)
    assert [a[1] for a in src.asked] == [Fraction(2, 24), Fraction(3, 24)]
    src.asked.clear()
    draw(plan(replace(l, time=Fraction(3, 24))), src)
    assert len(src.asked) == 1  # exactly on a frame


# ---- the planner


def item(**kw):
    return MediaItem("m", "m", "red", "video", Fraction(10), VideoInfo(W, H, Fraction(24)), **kw)


def project(*clips, transitions=(), **kw):
    p = new_project(width=W, height=H, **kw)
    tl = p.timelines[0]
    tl = replace_track(tl, replace(tl.tracks[0], clips=clips, transitions=transitions))
    return replace(p, media=(item(),), timelines=(tl,)), tl.id


def clip(id, start, dur, **kw):
    return Clip(id, "media", id, start, dur, media_id="m", **kw)


def test_fades_gaps_and_disabled_clips():
    p, tid = project(clip("a", 0, 10, fade_in=4, fade_out=4), clip("b", 20, 5, enabled=False))
    op = [plan_frame(p, tid, f).items[0].opacity for f in range(10)]
    assert np.allclose(op, [0.2, 0.4, 0.6, 0.8, 1, 1, 0.8, 0.6, 0.4, 0.2])
    assert all(plan_frame(p, tid, f).items == () for f in (-1, 10, 19, 22, 25, 9999))


def test_compound_with_another_frame_rate():
    p, _ = project()
    inner = new_timeline("in", 1, 0, width=W, height=H, fps=Fraction(30))
    inner = replace_track(inner, replace(inner.tracks[0], clips=(clip("i", 0, 300),)))
    outer = new_timeline("out", 1, 0, width=W, height=H, fps=Fraction(24))
    c = Clip("g", "compound", "g", 0, 48, timeline_id=inner.id)
    outer = replace_track(outer, replace(outer.tracks[0], clips=(c,)))
    p = p.with_timeline(inner).with_timeline(outer)
    assert [plan_frame(p, outer.id, f).items[0].group.frame for f in (0, 4, 8, 24, 47)] == [0, 5, 10, 30, 58]
    loop = replace_track(inner, replace(inner.tracks[0], clips=(replace(c, timeline_id=inner.id),)))
    plan_frame(p.with_timeline(loop), inner.id, 0)  # a timeline inside itself ends


def test_speed_ramp_is_monotone_and_quick():
    c = clip("a", 0, 20000, speed=Animated((Keyframe(0, 1.0), Keyframe(10000, 3.0))))
    t = [source_time(c, f, Fraction(24)) for f in (0, 1, 2, 5000, 5001, 19999)]
    assert t == sorted(t) and t[0] == 0
    assert abs(float(t[3]) - (5000 + 5000**2 / 10000) / 24) < 0.05
    import time

    s = time.perf_counter()
    for f in range(19000, 19100):
        source_time(c, f, Fraction(24))
    assert time.perf_counter() - s < 0.2


def test_transition_knows_its_own_frame():
    p, tid = project(clip("a", 0, 10), clip("b", 10, 10, source_in=Fraction(1)), transitions=(Transition("t", "transition.dissolve", "a", "b", 6, 8),))
    i = plan_frame(p, tid, 9).items[0]
    assert (i.frame, i.duration) == (3, 8) and i.a.clip_id == "a" and i.b.frame == -1
