from fractions import Fraction

import numpy as np
import pytest

from parity import check_parity
from splicewell.effects import registry
from splicewell.effects._lettering import _STROKES, text_mask
from splicewell.effects.registry import RenderContext
from splicewell.effects.utility import burn_text


def run(eid, img, **p):
    d = registry.get(eid)
    h, w = img.shape[:2]
    assert not set(p) - {q.id for q in d.params}
    return d.cpu(img, d.defaults() | p, RenderContext(w, h))


def card(h=80, w=120):
    """A red card in the middle of an empty picture."""
    img = np.zeros((h, w, 4), np.float32)
    img[25:55, 40:80] = (0.8, 0.1, 0.1, 1)
    return img


def full(v=0.5, h=90, w=160):
    img = np.full((h, w, 4), v, np.float32)
    img[..., 3] = 1
    return img


def test_shadow_falls_where_the_angle_says():
    out = run("utility.shadow", card(), distance=10, angle=0, softness=0, opacity=50)
    assert np.allclose(out[40, 85], (0, 0, 0, 0.5)) and out[40, 35, 3] == 0
    assert np.allclose(out[40, 60], (0.8, 0.1, 0.1, 1), atol=1e-5)
    only = run("utility.shadow", card(), distance=10, angle=0, softness=0, opacity=50, only=True)
    assert np.allclose(only[40, 60], (0, 0, 0, 0.5))
    small = run("utility.shadow", full(), room=20, distance=0)
    assert small[45, 80, 0] == 0.5 and small[1, 1, 3] < 0.3


@pytest.mark.parametrize("width", [3, 7.5, 50])
def test_outline_has_the_width_asked_for_all_round(width):
    img = np.zeros((200, 240, 4), np.float32)
    y, x = np.mgrid[:200, :240]
    r = np.hypot(x - 119.5, y - 99.5)
    img[..., 3] = np.clip(40.5 - r, 0, 1)
    out = run("utility.outline", img, width=width)
    seen = out[..., 3].sum()
    want = np.pi * (40 + width) ** 2
    assert abs(np.sqrt(seen / np.pi) - np.sqrt(want / np.pi)) < 0.6
    ring = (r > 42) & (r < 40 + width - 2)
    assert out[ring][:, :3].min() > 0.99 if ring.any() else True


def test_outline_inside_frames_a_full_picture():
    out = run("utility.outline", full(), width=5, position="inside", color=(0, 1, 0, 1))
    assert np.allclose(out[45, 2], (0, 1, 0, 1), atol=1e-3) and np.allclose(out[45, 12, :3], 0.5) and out[..., 3].min() == 1


def test_rounded_corners_and_border():
    out = run("utility.rounded", full(), radius=20, border=4)
    assert out[0, 0, 3] == 0 and out[45, 80, 3] == 1 and out[0, 80, 3] == 1
    assert np.allclose(out[45, 1, :3], 1) and np.allclose(out[45, 10, :3], 0.5)
    assert abs((1 - out[..., 3]).sum() - (4 - np.pi) * 400) < 15


def test_bars_match_their_shape():
    img = full(0.5, 1080, 1920)[::4, ::4]
    out = run("utility.bars", img, aspect="2.39")
    clear = (out[:, 200, 0] > 0.4).sum()
    assert abs(480 / clear - 2.39) < 0.03 and out[0, 200, 0] == 0
    out = run("utility.bars", img, aspect="1.0", fill="clear")
    assert abs((out[100, :, 3] > 0.5).sum() - 270) <= 1
    assert np.array_equal(run("utility.bars", img, aspect="1.7778"), img)


def test_burn_in_counts_like_the_timeline():
    d = registry.get("utility.burnin")
    ctx = RenderContext(640, 360, timeline_frame=1800, frame=12, fps=Fraction(30000, 1001), source_time=2.0,
                        extra={"start_timecode": "01:00:00;00", "drop_frame": True})
    say = lambda **p: burn_text(d.defaults() | p, ctx)  # noqa: E731
    assert say() == "01:01:00;02"
    assert say(show="frame", before="Frame ") == "Frame 01800"
    assert say(show="clip_frame") == "00012" and say(show="clip") == "00:00:00:12"
    assert say(show="source") == "00:00:01:29"
    assert say(show="none", before="Line one\\nline two") == "Line one\nline two"
    assert np.array_equal(d.cpu(full(), d.defaults() | {"show": "none"}, RenderContext(160, 90)), full())


@pytest.mark.parametrize("place,at", [("top_left", (0, 0)), ("bottom_right", (1, 1)), ("middle", (0.5, 0.5))])
def test_burn_in_lands_in_its_place(place, at):
    img = full(0.5, 180, 320)
    out = run("utility.burnin", img, place=place, size=12, margin=10)
    y, x = np.nonzero(np.abs(out - img).max(-1) > 0.05)
    cy, cx = (y.min() + y.max()) / 2 / 180, (x.min() + x.max()) / 2 / 320
    assert (abs(cy - 0.5) < 0.03 and abs(cx - 0.5) < 0.03) if at == (0.5, 0.5) else ((cy > 0.5) == bool(at[0]) and (cx > 0.5) == bool(at[1]))
    assert out[..., :3].max() > 0.9


def test_lettering_covers_plain_text_and_every_letter_differs():
    for code in range(33, 127):
        assert chr(code) in _STROKES, chr(code)
    marks = {}
    for ch in _STROKES:
        m = text_mask(ch, 24.0)
        assert m.max() == 1 and m.sum() > 7, ch
        assert m[0].max() == 0 and m[:, 0].max() == 0, f"{ch} is cut off"
        marks[ch] = m
    chars = [c for c in _STROKES if c.isalnum()]
    for i, a in enumerate(chars):
        for b in chars[i + 1 :]:
            assert np.abs(marks[a] - marks[b]).sum() > 6, (a, b)
    assert np.array_equal(text_mask("\u00e9", 24.0), marks["e"])
    assert text_mask("a\nbcd", 24.0).shape[0] > 1.8 * marks["a"].shape[0]


def test_watermark_once_and_all_over():
    img = full(0.3, 180, 320)
    one = np.abs(run("utility.watermark", img, size=12, margin=6) - img).max(-1) > 0.05
    assert one[90:, 160:].sum() > 50 and one[:90].sum() == 0
    many = np.abs(run("utility.watermark", img, size=12, layout="tiled", angle=30) - img).max(-1) > 0.05
    assert all(many[a : a + 90, b : b + 160].sum() > 100 for a in (0, 90) for b in (0, 160))


@pytest.mark.gpu
@pytest.mark.parametrize("eid,params", [
    ("utility.shadow", {}), ("utility.shadow", {"room": 25, "distance": 60, "softness": 90}), ("utility.outline", {}),
    ("utility.outline", {"width": 30, "position": "middle", "softness": 10}), ("utility.outline", {"width": 90, "position": "inside", "only": True}),
    ("utility.rounded", {"inset": 10, "border": 20, "softness": 12}), ("utility.bars", {}), ("utility.bars", {"aspect": "0.8", "fill": "clear", "shift": 40, "opacity": 60}),
    ("utility.burnin", {}), ("utility.burnin", {"place": "top_left", "size": 120, "margin": 0}), ("utility.watermark", {"size": 90}),
    ("utility.watermark", {"layout": "tiled", "angle": -20, "text": "Not for sale"}),
])
def test_gpu(eid, params):
    check_parity(eid, params, scale=0.25)


@pytest.mark.gpu
def test_wide_outline_at_full_size():
    img = np.zeros((300, 400, 4), np.float32)
    y, x = np.mgrid[:300, :400]
    img[..., 3] = np.clip(60 - np.hypot(x - 180, y - 150), 0, 1)
    for width in (40, 90):
        check_parity("utility.outline", {"width": width}, img, scale=1.0, tol_max=16 / 255)  # half floats: a sixteenth of a pixel
