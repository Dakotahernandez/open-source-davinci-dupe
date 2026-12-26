"""Repairs, light, distortion and stylising: what each one is for, and that both versions agree."""

import numpy as np
import pytest

from parity import check_parity, test_image
from splicewell.effects import registry
from splicewell.effects.registry import RenderContext


def run(eid, img, frame=0.0, scale=1.0, source_at=None, seed=3, **p):
    d = registry.get(eid)
    h, w = img.shape[:2]
    unknown = set(p) - {q.id for q in d.params}
    assert not unknown
    return d.cpu(img, d.defaults() | p, RenderContext(w, h, scale, frame=frame, seed=seed, source_at=source_at))


def flat(v=0.5, h=60, w=80):
    img = np.ones((h, w, 4), np.float32)
    img[..., :3] = v
    return img


def noisy(img, sigma, seed):
    out = img.copy()
    out[..., :3] += np.random.default_rng(seed).normal(0, sigma, img[..., :3].shape).astype(np.float32)
    return out


def step():
    img = flat(0.3)
    img[:, 40:, :3] = (0.8, 0.6, 0.4)
    return img


# --- repairs

def test_denoise_smooths_flat_parts_and_keeps_the_edge():
    clean = step()
    out = run("repair.denoise", noisy(clean, 0.03, 0), luma=40, chroma=60, keep=0)
    err = out - clean
    assert err[:, 5:30, :3].std() < 0.03 * 0.35
    assert out[:, 41, 0].mean() - out[:, 38, 0].mean() > 0.45


def test_denoise_over_time_uses_still_parts_only():
    clean = step()
    frames = {o: noisy(clean, 0.03, o + 10) for o in range(-2, 3)}
    for o in frames:  # a small thing that moves
        frames[o][20:30, 20 + 10 * o : 30 + 10 * o if o < 5 else 80, :3] = 1.0
    out = run("repair.denoise_temporal", frames[0], source_at=frames.get, strength=40)
    assert (out - clean)[40:, :, :3].std() < 0.03 * 0.55
    assert out[22:28, 22:28, :3].min() > 0.95  # still there
    assert np.abs(out[22:28, 34:38, :3] - 0.3).max() < 0.12  # and no trail


def test_deflicker_evens_out_brightness_but_not_a_cut():
    clean = test_image(80, 45)
    gains = [1 + 0.15 * np.sin(i * 2.3) for i in range(-5, 6)]
    at = lambda o: np.concatenate([clean[..., :3] * np.float32(gains[o + 5]), clean[..., 3:]], -1)  # noqa: E731
    before = [at(o)[..., :3].mean() for o in range(-2, 3)]
    after = [run("repair.deflicker", at(o), source_at=lambda q, o=o: at(int(np.clip(o + q, -5, 5))), frames=3)[..., :3].mean() for o in range(-2, 3)]
    assert np.std(after) < 0.4 * np.std(before)
    dark = flat(0.05)
    out = run("repair.deflicker", flat(0.8), source_at=lambda q: dark if q < 0 else flat(0.8))
    assert np.abs(out[..., 0] - 0.8).max() < 0.02


def test_rolling_bands_are_flattened():
    y = np.arange(60)
    def at(o):
        img = flat(0.5)
        img[..., :3] *= (1 + 0.1 * np.sin(y / 60 * 4 * np.pi + o * 2.1))[:, None, None].astype(np.float32)
        return img
    out = run("repair.deflicker", at(0), source_at=at, frames=6, mode="bands")
    assert out[..., 0].std() < 0.45 * at(0)[..., 0].std()


def test_deband_smooths_steps_but_not_detail():
    img = flat(0.5, 60, 200)
    img[..., :3] = (np.floor(np.linspace(100, 112, 200)) / 255)[:, None]
    out = run("repair.deband", img, threshold=3, range=30, dither=0)
    assert len(np.unique(out[30, :, 0].round(5))) > 3 * len(np.unique(img[30, :, 0]))
    assert np.abs(out - img).max() < 2 / 255
    assert np.array_equal(run("repair.deband", step(), dither=0)[..., :3], step()[..., :3])


def test_stuck_pixels_go_and_lines_stay():
    img = step()
    img[10, 10, :3] = (1, 0, 0)
    img[30, 60, 2] = 1
    img[50, :, :3] = 1  # a line is not a stuck pixel
    out = run("repair.pixels", img)
    assert np.allclose(out[10, 10, :3], 0.3) and np.allclose(out[30, 60, :3], (0.8, 0.6, 0.4), atol=1e-5)
    assert (out[50, 1:-1, :3] == 1).all()


# --- light

def lamp():
    img = flat(0.05, 91, 121)
    img[42:49, 57:64, :3] = 1
    return img


def test_glow_spreads_from_bright_parts_only():
    out = run("light.glow", lamp(), radius=20)
    assert out[45, 50, 0] > 0.08 and out[45, 50, 0] > out[45, 40, 0] > 0.055
    assert np.allclose(run("light.glow", flat(0.3)), flat(0.3), atol=1e-5)
    wide = run("light.glow", lamp(), radius=20, stretch=100, only=True)[..., 0]
    assert wide[45, 20] > 4 * wide[5, 60]


def test_glow_shows_over_transparency():
    img = lamp()
    img[..., 3] = 0
    img[42:49, 57:64, 3] = 1
    out = run("light.glow", img, radius=20)
    assert out[45, 50, 3] > 0.03 and out[2, 2, 3] < 0.01


def test_halation_is_warm():
    out = run("light.halation", lamp(), radius=14)[45, 52]
    assert out[0] > 0.1 and out[0] - 0.05 > 5 * (out[2] - 0.05)


def test_rays_point_away_from_the_light():
    img = lamp()
    out = run("light.rays", img, center=(0.5, 0.0), only=True)[..., 0]
    assert out[70, 60] > 0.05 and out[70, 60] > 10 * out[20, 60] and out[45, 100] < 0.01


def test_flare_leak_and_vignette():
    img = flat(0.2, 90, 160)
    out = run("light.flare", img, center=(0.25, 0.3))
    assert np.unravel_index(out[..., :3].sum(-1).argmax(), (90, 160)) == (26, 39) or out[27, 40, 0] > 0.9
    assert (out[..., :3] >= img[..., :3] - 1e-6).all()
    a, b = run("light.leak", img, frame=0), run("light.leak", img, frame=48)
    assert np.abs(a - b).max() > 0.02 and a[..., 0].mean() > a[..., 2].mean()
    v = run("light.vignette", img, amount=80)
    assert v[45, 80, 0] > 0.19 and v[0, 0, 0] < 0.1
    assert run("light.vignette", img, amount=-80)[0, 0, 0] > 0.4


# --- distortion

def test_lens_correction_undoes_the_bend():
    img = test_image(160, 90).copy()
    img[..., 3] = 1
    from splicewell.effects._lib import gauss

    img = gauss(img, 1.5)
    p = {"k1": 0.18, "k2": 0.05}
    back = run("distort.lens", run("distort.lens", img, mode="apply", **p), mode="correct", **p)
    assert np.abs(back - img)[15:-15, 20:-20].mean() < 0.01


def test_corner_pin_puts_the_corners_where_asked():
    img = flat(0.0, 100, 200)
    img[:50, :100, 0] = img[:50, 100:, 1] = img[50:, 100:, 2] = 1
    out = run("distort.corner_pin", img, tl=(0.25, 0.25), tr=(0.75, 0.1), br=(0.9, 0.9), bl=(0.1, 0.8))
    assert out[2, 2, 3] == 0 and out[50, 100, 3] == 1
    assert out[28, 54, 0] > 0.95 and out[16, 146, 1] > 0.95 and out[85, 174, 2] > 0.95
    crossed = run("distort.corner_pin", img, tl=(0, 0), tr=(0, 0), br=(0, 0), bl=(0, 0))
    assert crossed[..., 3].max() == 0


def test_mirror_twirl_and_waves():
    img = test_image(120, 80).copy()
    img[..., 3] = 1
    out = run("distort.mirror", img)
    assert np.allclose(out, out[:, ::-1], atol=1e-4) and np.allclose(out[:, :60], img[:, :60], atol=1e-4)
    out = run("distort.twirl", img, radius=0.3)
    assert np.allclose(out[:10], img[:10], atol=1e-4) and np.abs(out - img)[35:45, 50:70].max() > 0.05
    a, b = run("distort.wave", img, frame=0), run("distort.wave", img, frame=12, speed=1.0)
    assert np.abs(a - b).mean() > 0.01


def test_shake_is_smooth_repeats_exactly_and_hides_its_edges():
    img = test_image(160, 90).copy()
    img[..., 3] = 1
    from splicewell.effects.distort import _shake_values

    p = registry.get("distort.shake").defaults() | {"edge": "clear"}
    path = [_shake_values(p, RenderContext(1920, 1080, frame=f, seed=9)) for f in range(200)]
    x = np.array([v["sx"] for v in path])
    assert 3 < np.abs(x).max() < 20 and np.abs(np.diff(x)).max() < 6.5
    for f in (0, 31, 77):
        out = run("distort.shake", img, frame=f, scale=160 / 1920, edge="clear", amount=300)
        assert out[..., 3].min() > 0.999
        assert np.array_equal(out, run("distort.shake", img, frame=f, scale=160 / 1920, edge="clear", amount=300))
    assert not np.array_equal(run("distort.shake", img, frame=3), run("distort.shake", img, frame=3, seed=4))


# --- looks

def test_grain_sits_where_asked_and_averages_to_nothing():
    dark, mid = flat(0.02, 200, 200), flat(0.5, 200, 200)
    p = {"amount": 60, "shadows": 0, "mids": 1, "highlights": 0}
    n = run("stylize.grain", mid, **p) - mid
    assert 0.02 < n[..., 0].std() < 0.15 and abs(n[..., :3].mean()) < 0.01
    assert (run("stylize.grain", dark, **p) - dark)[..., 0].std() < 0.15 * n[..., 0].std()
    assert not np.array_equal(run("stylize.grain", mid, frame=1), run("stylize.grain", mid, frame=2))
    assert np.array_equal(run("stylize.grain", mid, frame=1, hold=2), run("stylize.grain", mid, frame=0, hold=2))
    grey = run("stylize.grain", mid, color=0)
    assert np.allclose(grey[..., 0], grey[..., 2])


def test_mosaic_blocks_are_flat_and_keep_the_average():
    img = test_image(160, 80).copy()
    img[..., 3] = 1
    out = run("stylize.pixelate", img, size=16)
    block = out[33:47, 73:87]
    assert np.ptp(block, axis=(0, 1)).max() < 1e-4
    assert abs(out.mean() - img.mean()) < 0.02


def test_posterize_halftone_edges_and_emboss():
    ramp = flat(0, 40, 256)
    ramp[..., :3] = np.linspace(0, 1, 256)[:, None]
    out = run("stylize.posterize", ramp, levels=4, smooth=0, mode="color")
    assert np.isclose(out[0, :, 0, None], np.arange(4) / 3, atol=1e-3).any(1).mean() > 0.95 and out[0, 0, 0] == 0 and out[0, -1, 0] == 1
    big = np.repeat(np.repeat(ramp, 5, 0), 1, 1)
    dots = run("stylize.halftone", big, size=8, mode="mono", ink=(0, 0, 0, 1), paper=(1, 1, 1, 1))[..., 0]
    parts = [dots[:, a : a + 32].mean() for a in range(0, 256, 32)]
    assert all(b > a for a, b in zip(parts[:-1], parts[1:], strict=True)) and parts[0] < 0.15 and parts[-1] > 0.9
    e = run("stylize.edges", step(), color=(0, 0, 0, 1), paper=(1, 1, 1, 1))[30, :, 0]
    assert e[10] > 0.99 and e[39:41].max() < 0.1
    assert np.allclose(run("stylize.emboss", flat())[..., :3], 0.5)


def test_colour_fringes_and_glitch():
    out = run("stylize.aberration", step(), mode="shift", amount=6)
    assert out[30, 43, 0] < 0.4 and out[30, 36, 2] > 0.35
    img = test_image(160, 90)
    assert np.array_equal(run("stylize.glitch", img, often=0), img)
    assert np.abs(run("stylize.glitch", img, often=100, amount=80) - img).mean() > 0.02


LOOKS = [d.id for d in registry.all_effects() if d.category in ("repair", "light", "distort", "stylize") and d.gpu]


@pytest.mark.gpu
@pytest.mark.parametrize("eid", LOOKS)
def test_gpu(eid):
    from test_effects_sweep import random_params

    check_parity(eid)
    d = registry.get(eid)
    rng = np.random.default_rng(12)
    for scale in (0.4, 1 / 12):
        check_parity(eid, random_params(d, rng), scale=scale, frame=31.0)
