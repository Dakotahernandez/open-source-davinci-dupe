import threading
from fractions import Fraction

import numpy as np
import pytest

from parity import check_parity
from splicewell.effects import registry
from splicewell.effects.generators import hash01, tone
from splicewell.effects.presets import PRESETS, split_id
from splicewell.effects.registry import RenderContext

pytestmark = pytest.mark.usefixtures("qapp")
ALL = [d.id for d in registry.all_effects("generator")]
LOOKS = [p for p in PRESETS if p.type.startswith("generator.")]
WGSL = [d.id for d in registry.all_effects("generator") if d.gpu]


def draw(gid, w=320, h=180, frame=30, duration=120, tw=1920, fps=24, **params):
    d = registry.get(gid)
    return d.cpu(None, d.defaults() | params, RenderContext(w, h, w / tw, frame, frame, Fraction(fps), duration))


@pytest.mark.parametrize("gid", ALL)
def test_shape_and_repeat(gid):
    a = draw(gid)
    assert a.shape == (180, 320, 4) and a.dtype == np.float32
    assert np.isfinite(a).all() and a[..., 3].min() >= 0 and a[..., 3].max() <= 1
    draw(gid, frame=77)  # drawing another frame first changes nothing
    np.testing.assert_array_equal(a, draw(gid))
    assert draw(gid, 3, 5).shape == (5, 3, 4)
    assert np.isfinite(draw(gid, 101, 180, tw=1080)).all()
    assert np.isfinite(draw(gid, frame=24 * 3600)).all()


@pytest.mark.gpu
@pytest.mark.parametrize("gid", WGSL)
def test_wgsl_matches(gid):
    # Bands that start again from black differ by a rounding step at the jump, checked below.
    check_parity(gid, {"wrap": False} if gid == "generator.gradient_cycle" else {}, frame=31.0)


@pytest.mark.gpu
@pytest.mark.parametrize("p", [p for p in LOOKS if registry.get(p.type).gpu], ids=lambda p: p.id)
def test_wgsl_matches_looks(p):
    check_parity(p.type, p.params, frame=100.0)


@pytest.mark.gpu
def test_wgsl_matches_other_choices():
    check_parity("generator.gradient_cycle", {}, tol_max=1.1)
    for kind in ("full", "ebu"):
        check_parity("generator.bars", {"kind": kind})
    for shape in ("linear", "diamond"):
        check_parity("generator.gradient", {"shape": shape, "angle": 33.0, "count": 4, "mid1": 0.2, "a": (1.0, 0.0, 0.0, 0.0)})
    check_parity("generator.particles", {"look": "ring", "count": 40, "size": 120.0, "back": (0.1, 0.2, 0.3, 0.5)})
    check_parity("generator.checker", {"angle": 30.0, "soft": 40.0, "shift": (33.0, -70.0)})


@pytest.mark.parametrize("p", LOOKS, ids=lambda p: p.id)
def test_looks_use_real_params(p):
    d = registry.get(p.type)
    assert set(p.params) <= {x.id for x in d.params}
    assert draw(p.type, **p.params)[..., 3].max() > 0.05
    assert split_id(p.id) == (p.type, p.params) and split_id(p.type) == (p.type, {})


@pytest.mark.parametrize("gid", [g for g in ALL if g not in ("generator.starfield", "generator.gradient_cycle", "generator.clouds", "generator.chart")])
def test_half_size_looks_the_same(gid):
    a, b = draw(gid, 640, 360), draw(gid, 320, 180)
    small = (a * np.array([1, 1, 1, 1], np.float32)).reshape(180, 2, 320, 2, 4).mean((1, 3))
    assert np.abs(small - b).mean() < 0.02


def test_moving_ones_move():
    for gid in ("circle_pulse", "black_hole", "gradient_cycle", "color_cycle", "bouncing_ball", "starfield", "abstract_flow", "clouds", "particles", "leader"):
        assert np.abs(draw("generator." + gid) - draw("generator." + gid, frame=37)).max() > 0.05, gid


def test_bars_have_the_published_values():
    a = draw("generator.bars", 1920, 1080)
    x = [int(1920 * (1 / 8 + 3 / 28 * (i + 0.5))) for i in range(7)]
    want = [(0.75, 0.75, 0.75), (0.75, 0.75, 0), (0, 0.75, 0.75), (0, 0.75, 0), (0.75, 0, 0.75), (0.75, 0, 0), (0, 0, 0.75)]
    np.testing.assert_allclose(a[300, x, :3], want)
    np.testing.assert_allclose(a[300, [10, 1910], :3], 0.4)
    ramp = a[int(1080 * 8.5 / 12), :, 0]
    assert ramp[int(1920 * (1 / 8 + 3 / 28 * 3.5))] == pytest.approx(0.5, abs=0.01)
    low = np.unique(np.round(a[1000, 1100:1650, 0], 3))
    np.testing.assert_allclose(low, [-0.02, 0, 0.02, 0.04], atol=1e-6)


def test_tone():
    t = tone(0.5)
    assert t.shape == (24000, 2) and np.abs(t).max() == pytest.approx(0.1, rel=1e-3)
    assert np.argmax(np.abs(np.fft.rfft(t[:, 0]))) == 500  # 1000 Hz in half a second


def test_ball_stays_inside_and_changes_colour():
    seen = set()
    for f in range(0, 2400, 37):
        a = draw("generator.bouncing_ball", 160, 90, frame=f)
        lit = a[..., :3].max(-1) > 0.3
        ys, xs = np.nonzero(lit)
        assert 20 < lit.sum() < 60
        assert xs.min() >= 0 and xs.max() <= 159 and np.ptp(xs) <= 8 and np.ptp(ys) <= 8
        seen.add(tuple(np.round(a[ys[len(ys) // 2], xs[len(xs) // 2], :3], 2)))
    assert len(seen) > 10


def test_ball_moves_at_its_speed():
    at = []
    for f in (0, 6, 12):
        a = draw("generator.bouncing_ball", 960, 540, frame=f, angle=20.0, seed=3)[..., :3].max(-1)
        ys, xs = np.nonzero(a > 0.3)
        at.append((xs.mean(), ys.mean()))
    step = np.hypot(*(np.array(at[1]) - at[0]))
    assert step == pytest.approx(450 / 2 / 4, abs=1.0)


def test_star_count():
    a = draw("generator.starfield", 960, 540, count=500, size=1.0)[..., :3].max(-1)
    from scipy.ndimage import label

    n = label(a > 0.15, np.ones((3, 3)))[1]
    assert 380 < n < 560


def test_colour_cycle_follows_the_script():
    # hue = seconds + share of the clip
    np.testing.assert_allclose(draw("generator.color_cycle", 4, 4, frame=8, duration=100000)[0, 0, :3], (0, 1, 0), atol=0.01)


def test_hash_is_even():
    x, y = np.meshgrid(np.arange(200), np.arange(200))
    v = hash01(x, y, 3)
    assert abs(v.mean() - 0.5) < 0.01 and abs(np.corrcoef(v[:, :-1].ravel(), v[:, 1:].ravel())[0, 1]) < 0.02
    assert np.histogram(v, 10)[0].min() > 3700


def test_threads():
    out = {}
    ts = [threading.Thread(target=lambda i=i: out.__setitem__(i, draw("generator.circle_pulse", 160, 90))) for i in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert all(np.array_equal(out[0], out[i]) for i in out)
