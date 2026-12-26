"""The grading effects and mattes: known answers, and numpy against WGSL."""

import numpy as np
import pytest

from parity import check_parity, test_image
from splicewell.color import ops
from splicewell.color.white import balance_matrix, temperature_tint_for
from splicewell.effects import registry
from splicewell.effects.registry import RenderContext

test_image.__test__ = False
CTX = RenderContext(160, 90, scale=160 / 1920)
IDS = [d.id for d in registry.all_effects() if d.id.startswith(("color.", "matte."))]
WHEEL = (0.05, -0.02, 0.01, 0.03)

VARIANTS = [
    ("color.primaries", {"lift": WHEEL, "gamma": (1.1, 0.9, 1.0, 1.2), "gain": (1.2, 1.0, 0.8, 1.1), "offset": (0.02, 0, -0.02, 0.01)}),
    ("color.primaries", {"temperature": 40.0, "tint": -20.0, "contrast": 1.3, "saturation": 1.4, "hue": 25.0}),
    ("color.primaries", {"shadows": 60.0, "highlights": -70.0, "color_boost": 50.0}),
    ("color.primaries", {"shadows": -60.0, "highlights": 70.0, "color_boost": -50.0}),
    ("color.primaries", {"midtone_detail": 80.0}),
    ("color.log_wheels", {"shadow": WHEEL, "midtone": (0, 0.03, 0, 0), "highlight": (0.05, 0, -0.05, -0.02), "offset": (0, 0, 0, 0.01)}),
    ("color.curves", {"master": ((0, 0.05), (0.3, 0.2), (0.7, 0.85), (1, 1)), "red": ((0, 0), (0.5, 0.6), (1, 0.9)), "blue": ((0, 0.1), (1, 1))}),
    ("color.curves", {"master": ((0, 0), (0.3, 0.2), (0.7, 0.85), (1, 1)), "keep_color": True}),
    ("color.hue_curves", {"hue_hue": ((0, 0.6), (0.4, 0.4), (0.8, 0.5)), "hue_sat": ((0.1, 0.8), (0.6, 0.2)), "hue_lum": ((0, 0.4), (0.5, 0.6))}),
    ("color.hue_curves", {"lum_sat": ((0, 0.2), (0.5, 0.6), (1, 0.3)), "sat_sat": ((0, 0.5), (1, 0.3))}),
    ("color.mixer", {"red_green": 0.3, "green_blue": -0.2, "blue_red": 0.1}),
    ("color.mixer", {"red_green": 0.3, "red_red": 0.5, "preserve_luma": True}),
    ("color.white_balance", {"neutral": (0.6, 0.5, 0.35, 1.0)}),
    ("color.cdl", {"slope": (1.2, 1, 0.9, 1), "offset": (0.02, 0, -0.03, 0), "power": (0.9, 1, 1.2, 1), "saturation": 0.8}),
    ("color.cdl", {"slope": (1.2, 1, 0.9, 1), "power": (0.9, 1, 1.2, 1), "saturation": 1.3, "clamp": True}),
    ("color.gamma", {"gamma": 1.8}),
    ("color.soft_clip", {}),
    ("color.film", {"fade": 0.5}),
    ("color.split_tone", {}),
    ("color.tint", {"black": (0.1, 0, 0.2, 1)}),
    ("color.black_white", {"red": 0.6, "green": 0.3, "blue": 0.3}),
    ("color.invert", {}),
    ("color.gamut_warning", {}),
    ("matte.qualifier", {"hue_center": 20.0, "hue_width": 60.0, "sat_low": 0.2, "lum_high": 0.8}),
    ("matte.qualifier", {"hue_center": 200.0, "hue_width": 90.0, "hue_soft": 40.0, "clean_black": 0.1, "clean_white": 0.2, "blur": 40.0, "invert": True}),
    ("matte.qualifier", {"lum_low": 0.4, "lum_low_soft": 0.3, "grow": 26.0}),
    ("matte.qualifier", {"lum_low": 0.4, "lum_low_soft": 0.3, "grow": -26.0, "blur": 100.0}),
    ("matte.luma", {}),
    ("matte.shape", {"rotation": 30.0}),
    ("matte.shape", {"shape": "rectangle", "rotation": -20.0, "corner": 0.4, "soft_in": 0.0, "soft_out": 0.0}),
    ("matte.shape", {"shape": "gradient", "rotation": 15.0, "strength": 0.7, "invert": True}),
    ("matte.shape", {"shape": "polygon", "points": ((-0.5, -0.5), (0.5, -0.2), (0.1, 0.5), (-0.1, 0.0)), "soft_out": 0.1}),
    ("matte.shape", {"shape": "bezier", "points": ((-0.5, 0, 0, 0.3, 0, -0.3), (0.5, 0, 0, -0.3, 0, 0.3)), "rotation": 10.0}),
    ("matte.image", {}),
]


@pytest.mark.gpu
@pytest.mark.parametrize("eid, params", VARIANTS, ids=[f"{v[0]}-{i}" for i, v in enumerate(VARIANTS)])
def test_wgsl_matches_numpy(eid, params):
    check_parity(eid, params)


@pytest.mark.parametrize("eid", IDS)
def test_contract(eid):
    """Input untouched, alpha kept, right shape and type, finite on wild values."""
    d = registry.get(eid)
    img = test_image().copy()
    img[0, 0, :3], img[0, 1, :3], img[0, 2, :3] = (-3, 40, 0), (-1, -1, -1), (100, 100, 100)
    before = img.copy()
    for params in [{}] + [v[1] for v in VARIANTS if v[0] == eid]:
        out = d.cpu(img, d.defaults() | params, CTX)
        assert np.array_equal(img, before)
        assert out.dtype == np.float32 and np.isfinite(out).all()
        if d.category == "matte":
            assert out.shape == img.shape[:2] and out.min() >= 0 and out.max() <= 1
        else:
            assert out.shape == img.shape and np.array_equal(out[..., 3], img[..., 3])
    assert d.gpu is not None and d.description


@pytest.mark.parametrize("eid", [i for i in IDS if (d := registry.get(i)).identity and d.identity(d.defaults())])
def test_identity_means_no_change(eid):
    d = registry.get(eid)
    assert np.allclose(d.cpu(test_image(), d.defaults(), CTX), test_image(), atol=2e-6)


def run(eid, rgb, **params):
    d = registry.get(eid)
    img = np.ones((1, 1, 4), np.float32)
    img[..., :3] = rgb
    return d.cpu(img, d.defaults() | params, CTX)[0, 0, :3]


def test_wheels_hold_their_ends():
    assert np.allclose(run("color.primaries", 1.0, lift=(0.2, 0, 0, 0)), 1)
    assert np.allclose(run("color.primaries", 0.0, lift=(0.2, 0, 0, 0.1)), (0.3, 0.1, 0.1))
    assert np.allclose(run("color.primaries", 0.0, gain=(2, 1, 1, 1)), 0)
    assert np.allclose(run("color.primaries", 0.5, gain=(2, 1, 1, 1.5)), (1.5, 0.75, 0.75))
    g = run("color.primaries", 0.25, gamma=(2, 1, 1, 1))
    assert np.allclose(g, (0.5, 0.25, 0.25))
    assert np.allclose(run("color.primaries", 0.41, contrast=1.7), 0.41)
    assert np.allclose(run("color.primaries", 1.5, contrast=2.0, pivot=0.5), 2.5)  # nothing is clipped


def test_hue_and_saturation_keep_luma():
    x = np.float32([0.7, 0.3, 0.2])
    for p in ({"hue": 90.0}, {"saturation": 1.8}, {"color_boost": 80.0}, {"saturation": 0.0}):
        assert abs(ops.luma(run("color.primaries", x, **p)) - ops.luma(x)) < 1e-5
    y = run("color.primaries", np.float32([0.6, 0.1, 0.1]), hue=40.0)
    assert y[1] > y[2]  # red turns towards yellow


def test_temperature_and_tint_directions():
    r, g, b = run("color.primaries", 0.5, temperature=30.0)
    assert r > g > b
    r, g, b = run("color.primaries", 0.5, tint=30.0)
    assert g < r and g < b
    y = ops.apply_matrix(np.float32([0.18] * 3), balance_matrix(30.0, 0.0))
    assert abs(float(ops.luma(y)) - 0.18) < 1e-4  # luminance of grey is kept in linear light


@pytest.mark.parametrize("p", [{"shadows": s, "highlights": h} for s in (-100.0, 100.0) for h in (-100.0, 100.0)])
def test_tone_sliders_never_swap_tones(p):
    d = registry.get("color.primaries")
    img = np.ones((1, 2000, 4), np.float32)
    img[..., :3] = np.linspace(-0.2, 1.8, 2000, dtype=np.float32)[:, None]
    out = d.cpu(img, d.defaults() | p, CTX)[0, :, 0]
    assert (np.diff(out) > -1e-6).all()


def test_highlights_bring_back_values_above_white():
    assert run("color.primaries", 1.2, highlights=-100.0)[0] == pytest.approx(0.98, abs=1e-5)


def test_mixer_and_black_white():
    assert np.allclose(run("color.mixer", (0.2, 0.4, 0.6), red_red=0.0, red_blue=1.0), (0.6, 0.4, 0.6))
    out = run("color.mixer", (0.2, 0.4, 0.6), red_red=0.0, red_blue=1.0, preserve_luma=True)
    assert ops.luma(out) == pytest.approx(float(ops.luma(np.float32([0.2, 0.4, 0.6]))), abs=1e-6)
    assert np.allclose(run("color.black_white", 0.37, red=3.0, green=1.0, blue=0.5), 0.37)


def test_picked_neutral_turns_grey():
    pick = (0.6, 0.5, 0.35, 1.0)
    out = run("color.white_balance", pick[:3], neutral=pick)
    assert np.ptp(out) < 1e-4
    t, n = temperature_tint_for(pick)
    out = run("color.primaries", pick[:3], temperature=t, tint=n)
    assert np.ptp(out) < 2e-3 and t < 0


def test_soft_clip_lands_on_white():
    assert np.allclose(run("color.soft_clip", 1.5), 1, atol=1e-6)
    assert np.allclose(run("color.soft_clip", -0.1), 0, atol=1e-6)
    assert np.allclose(run("color.soft_clip", 0.5), 0.5, atol=1e-6)
    assert 0.9 < run("color.soft_clip", 1.1)[0] < 1


def test_qualifier_picks_by_hue():
    d = registry.get("matte.qualifier")
    img = np.ones((1, 4, 4), np.float32)
    img[0, :, :3] = [(0.8, 0.2, 0.2), (0.2, 0.8, 0.2), (0.5, 0.5, 0.5), (0.8, 0.2, 0.3)]
    m = d.cpu(img, d.defaults() | {"hue_center": 355.0, "hue_width": 30.0, "hue_soft": 5.0}, CTX)
    assert np.allclose(m, [[1, 0, 0, 1]])
    assert np.allclose(d.cpu(img, d.defaults(), CTX), 1)


def test_shape_place_and_area():
    d = registry.get("matte.shape")
    img = np.zeros((200, 400, 4), np.float32)
    hard = {"soft_in": 0.0, "soft_out": 0.0}
    m = d.cpu(img, d.defaults() | hard | {"width": 0.5, "height": 0.5}, CTX)
    assert m.sum() == pytest.approx(np.pi * 100 * 50, rel=0.005)
    m = d.cpu(img, d.defaults() | hard | {"shape": "rectangle", "center": (0.25, 0.5), "width": 0.2, "height": 0.5}, CTX)
    assert m.sum() == pytest.approx(80 * 100, rel=0.005) and m[100, 100] == 1 and m[100, 300] == 0
    box = ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))
    q = d.cpu(img, d.defaults() | hard | {"shape": "polygon", "points": box, "center": (0.25, 0.5), "width": 0.2, "height": 0.5}, CTX)
    assert np.abs(q - m).max() < 0.02
    g = d.cpu(img, d.defaults() | {"shape": "gradient"}, CTX)
    assert g[0, 0] == 1 and g[-1, 0] == 0 and abs(g[99:101, 0].mean() - 0.5) < 0.01


def test_blocks_match_the_plain_sum():
    """The quick polygon fill gives what the slow one does."""
    from splicewell.effects import matte

    p = registry.get("matte.shape").defaults() | {"shape": "bezier", "rotation": 33.0, "soft_in": 0.1, "soft_out": 0.2,
                                                   "points": ((-0.5, 0, 0, 0.4, 0, -0.4), (0.5, 0.1, -0.1, -0.3, 0.1, 0.3), (0, 0.5))}
    w, h = 211, 117
    x, y = np.meshgrid(np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5)
    want = matte._ramp(matte._polygon_distance(matte._polygon_px(p, w, h), x, y), *matte._edges(p, h))
    assert np.abs(matte._shape_polygon(p, w, h) - want).max() < 1e-6
