import threading
from fractions import Fraction

import numpy as np
import pytest

from splicewell.effects import registry
from splicewell.effects.presets import _TITLES
from splicewell.effects.registry import RenderContext
from splicewell.effects.titles import format_timer
from splicewell.text import fonts
from splicewell.text.layout import layout

pytestmark = pytest.mark.usefixtures("qapp")
TITLES = [d.id for d in registry.all_effects("title")]


def draw(tid, w=480, h=270, frame=60, duration=120, tw=1920, fps=24, **params):
    d = registry.get(tid)
    return d.cpu(None, d.defaults() | params, RenderContext(w, h, w / tw, frame, frame, Fraction(fps), duration))


def ink(img):
    """Bounding box of what was drawn, as shares of the frame."""
    ys, xs = np.nonzero(img[..., 3] > 0.3)
    h, w = img.shape[:2]
    return xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h


@pytest.mark.parametrize("tid", TITLES)
def test_every_title_draws(tid):
    a = draw(tid)
    assert a.shape == (270, 480, 4) and a.dtype == np.float32
    assert np.isfinite(a).all() and a[..., 3].min() >= 0 and a[..., 3].max() <= 1.0001
    assert a[..., 3].max() > 0.5


@pytest.mark.parametrize("p", _TITLES, ids=lambda p: p.id)
def test_presets_use_real_params_and_draw(p):
    d = registry.get(p.type)
    assert set(p.params) <= {x.id for x in d.params}
    for x in d.params:
        if x.kind == "choice" and x.id in p.params:
            assert p.params[x.id] in [c[0] for c in x.choices]
    assert draw(p.type, **p.params)[..., 3].max() > 0.5


@pytest.mark.parametrize("tid", TITLES)
def test_portrait_4k_and_tiny_sizes(tid):
    assert draw(tid, 152, 270, tw=1080)[..., 3].any()
    assert draw(tid, 2, 2).shape == (2, 2, 4)
    # The type follows the frame: a 4K timeline gives the same picture as an HD one.
    assert np.abs(draw(tid, tw=3840) - draw(tid, tw=1920)).mean() < 0.001


def test_edges_keep_the_text_colour():
    a = draw("title.text", color=(0.9, 0.2, 0.1, 1.0), shadow=0.0)
    edge = (a[..., 3] > 0.02) & (a[..., 3] < 0.98)
    assert edge.sum() > 100
    np.testing.assert_allclose(a[edge][:, :3], [[0.9, 0.2, 0.1]] * edge.sum(), atol=0.01)


def test_half_size_breaks_lines_at_the_same_words():
    kw = dict(text="A rather long title that has to wrap over a few lines to fit", size=120.0, shadow=0.0)
    full, half = draw("title.text", 960, 540, **kw), draw("title.text", 480, 270, **kw)
    small = full.reshape(270, 2, 480, 2, 4)[..., 3].mean((1, 3))
    assert np.abs(small - half[..., 3]).mean() < 0.004
    np.testing.assert_allclose(ink(full), ink(half), atol=0.006)


def test_wrap_align_and_position():
    left = ink(draw("title.text", text="Hi", align="left", shadow=0.0))
    right = ink(draw("title.text", text="Hi", align="right", shadow=0.0))
    assert abs(left[0] - 0.08) < 0.01 and abs(right[2] - 0.92) < 0.01
    mid = ink(draw("title.text", text="HHH", shadow=0.0))
    assert abs((mid[0] + mid[2]) / 2 - 0.5) < 0.01 and abs((mid[1] + mid[3]) / 2 - 0.5) < 0.01
    assert len(layout("one two three four", wrap=3).lines) > 1
    assert len(layout("one two three four").lines) == 1


def test_a_still_title_is_drawn_once():
    a, b = draw("title.text", frame=40), draw("title.text", frame=80)
    assert a is b and not a.flags.writeable
    # Once its entry is over, a moving title is still as well.
    kw = dict(in_anim="letters", out_anim="fade", in_time=0.5, out_time=0.5)
    assert draw("title.text", frame=40, **kw) is draw("title.text", frame=80, **kw)


@pytest.mark.parametrize("kind", ["fade", "slide_left", "slide_right", "rise", "drop", "zoom", "wipe", "type", "words", "letters"])
def test_entries_and_exits(kind):
    kw = dict(text="Three small words", in_anim=kind, out_anim=kind, in_time=1.0, out_time=1.0, shadow=0.0)
    cover = [draw("title.text", frame=f, **kw)[..., 3].sum() for f in (0, 8, 16, 24, 60, 95, 104, 112, 119)]
    rest = cover[4]
    assert cover[3] == pytest.approx(rest) == cover[5]
    assert cover[0] < 0.4 * rest and cover[8] < 0.4 * rest
    assert cover[0] < cover[1] <= cover[2] * 1.05 and cover[8] < cover[7] <= cover[6] * 1.05


def test_typewriter_shows_letters_in_reading_order():
    a = draw("title.text", text="abcdefgh", in_anim="type", in_time=2.0, ease="linear", frame=24, shadow=0.0)
    full = draw("title.text", text="abcdefgh", shadow=0.0)
    assert ink(a)[0] == pytest.approx(ink(full)[0], abs=0.01) and ink(a)[2] < ink(full)[2] - 0.05


def test_entry_longer_than_the_clip():
    kw = dict(in_anim="fade", out_anim="fade", in_time=5.0, out_time=5.0)
    peak = max(draw("title.text", frame=f, duration=10, **kw)[..., 3].max() for f in range(10))
    assert 0.6 < peak <= 1
    draw("title.text", frame=0, duration=1, **kw)


@pytest.mark.parametrize("txt", ["", "   ", "\n\n", "👩‍🚀🎬👍🏽 go", "שלום עולם abc", "مرحبا بالعالم", "漢字かな", "e\u0301a\u0302", "\ud83d", "a\0b\tc", "ﷺ" * 3,
                                 "x" * 400])
@pytest.mark.parametrize("kind", ["none", "letters", "type"])
def test_odd_text_never_fails(txt, kind):
    for tid in ("title.text", "title.subtitle"):
        kw = {"in_anim": kind} if tid == "title.text" else {}
        draw(tid, 160, 90, frame=3, text=txt, **kw)


def test_right_to_left_types_from_the_right():
    kw = dict(text="שלום", shadow=0.0)
    full = ink(draw("title.text", **kw))
    part = ink(draw("title.text", in_anim="type", in_time=2.0, ease="linear", frame=26, **kw))
    assert part[2] == pytest.approx(full[2], abs=0.01) and part[0] > full[0] + 0.01


def test_emoji_has_colour():
    a = draw("title.text", text="🎬", size=400.0, shadow=0.0)
    if "Noto Color Emoji" not in fonts.families():
        pytest.skip("the usual colour emoji font is not here")
    solid = a[a[..., 3] > 0.9][:, :3]
    assert solid.std(0).max() > 0.05


def test_worker_threads():
    out, errors = {}, []

    def work(i):
        try:
            for f in range(6):
                out[i, f] = draw("title.lower_third", 320, 180, frame=f, name="Avery", role=f"Thread {i % 2}")
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors
    np.testing.assert_array_equal(out[0, 5], out[2, 5])


def test_credits_move_evenly():
    kw = dict(text="Someone", w=240, h=135, duration=100)
    y = []
    for f in range(40, 56):
        a = draw("title.scroll", frame=f, **kw)[..., 3]
        y.append((a.sum(1) * np.arange(135)).sum() / a.sum())
    f = np.arange(40, 56)
    straight = np.polyval(np.polyfit(f, y, 1), f)
    assert np.abs(y - straight).max() < 0.12  # pixels, about what sampling the centre of ink costs
    assert not draw("title.scroll", frame=0, **kw)[..., 3].any() and not draw("title.scroll", frame=99, **kw)[..., 3].any()


def test_countdown_and_timer_numbers():
    d = dict(start=3, style="plain")
    seen = [draw("title.countdown", frame=f, **d) for f in (12, 36, 60)]
    assert np.abs(seen[0] - seen[1]).max() > 0.5 and np.abs(seen[1] - seen[2]).max() > 0.5
    assert not draw("title.countdown", frame=73, **d)[..., 3].any()
    assert draw("title.countdown", frame=80, done="Go", **d)[..., 3].any()
    assert format_timer(3661.25, "auto") == "1:01:01"
    assert format_timer(61.25, "hundredths") == "01:01.25"
    assert format_timer(1.5, "frames", 24) == "00:00:01:12"
    assert format_timer(-4, "ms") == "00:00"


def test_subtitle_strips_tags():
    a = draw("title.subtitle", text="<b>Hello</b> {\\an8}there")
    np.testing.assert_array_equal(a, draw("title.subtitle", text="Hello there"))
    assert np.abs(a - draw("title.subtitle", text="<i>Hello there</i>")).max() > 0.3


def test_fonts_fall_back():
    assert fonts.families()[:3] == ["Sans", "Serif", "Mono"]
    assert fonts.is_missing("No Such Face 9") and not fonts.is_missing("Sans")
    assert fonts.resolve_family("No Such Face 9") == fonts.resolve_family("Sans")
    draw("title.text", family="No Such Face 9")
