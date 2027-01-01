import numpy as np
import pytest
from scipy import ndimage

from parity import check_parity
from splicewell.effects import registry
from splicewell.effects.registry import RenderContext


def run(eid, img, frame=0, source_at=None, **p):
    d = registry.get(eid)
    h, w = img.shape[:2]
    return d.cpu(img, d.defaults() | p, RenderContext(w, h, frame=frame, source_at=source_at))


def screen_shot(screen, noise=0.006):
    """A soft-edged subject, skin above and grey cloth below, over a coloured screen: (picture, colour, alpha)."""
    h, w = 180, 240
    y, x = np.mgrid[:h, :w]
    a = np.clip((60 - np.hypot(x - 120, y - 90)) / 10, 0, 1)
    a[:, 30:34] = np.where(np.arange(h) % 40 < 25, 0.5, 0)[:, None]  # half see-through strands
    a = ndimage.gaussian_filter(a, 0.8)[..., None]
    subject = np.where((y < 90)[..., None], (0.8, 0.58, 0.48), (0.5, 0.48, 0.45)) * (1 + 0.12 * np.sin(x / 9))[..., None]
    rgb = subject * a + np.array(screen[:3]) * (1 - a) + np.random.default_rng(0).normal(0, noise, (h, w, 3))
    return np.concatenate([rgb, np.ones((h, w, 1))], -1).astype(np.float32), subject.astype(np.float32), a[..., 0].astype(np.float32)


@pytest.mark.parametrize("screen", [(0.1, 0.65, 0.2, 1), (0.12, 0.25, 0.8, 1)])
def test_screen_key_recovers_the_soft_edge_and_its_colour(screen):
    img, subject, a = screen_shot(screen)
    out = run("key.chroma", img, color=screen)
    got = out[..., 3]
    assert np.quantile(got[a < 0.001], 0.999) < 0.01, "the empty screen must be fully clear"
    assert got[a > 0.999].min() > 0.97, "the subject must have no holes"
    assert np.abs(got - a).mean() < 0.006
    edge = (a > 0.3) & (a < 0.95)
    assert np.abs(got - a)[edge].mean() < 0.06
    # over a new background, the result is close to the true picture: no coloured fringe
    bg = np.array((0.7, 0.3, 0.6), np.float32)
    true = subject * a[..., None] + bg * (1 - a[..., None])
    comp = out[..., :3] * got[..., None] + bg * (1 - got[..., None])
    assert np.abs(comp - true)[edge].mean() < 0.03
    assert np.abs(comp - true).mean() < 0.012


def test_spill_is_taken_off_the_subject():
    img = np.ones((4, 4, 4), np.float32) * (0.5, 0.62, 0.5, 1)
    img = img.astype(np.float32)
    out = run("key.chroma", img, spill=1.0, spill_light=0.0, strength=0.3, white=0.5, edge_color=0.0)
    assert np.allclose(out[..., :3], 0.5, atol=1e-3) and (out[..., 3] > 0.99).all()


def test_shrink_and_feather_the_key():
    img, _, _ = screen_shot((0.1, 0.65, 0.2, 1))
    base = run("key.chroma", img)[..., 3]
    small = run("key.chroma", img, grow=-4)[..., 3]
    soft = run("key.chroma", img, feather=16)[..., 3]
    assert small.sum() < base.sum() * 0.93 and (small <= base + 1e-5).all()
    assert np.abs(np.diff(soft, axis=1)).max() < np.abs(np.diff(base, axis=1)).max() * 0.6


def test_matte_tools_grow_by_the_given_pixels_and_bring_colour():
    img = np.zeros((60, 60, 4), np.float32)
    img[20:40, 20:40] = (0.9, 0.2, 0.1, 1)
    out = run("key.matte", img, grow=5.5)
    row = out[30, :, 3]
    assert row[15:45].min() == 1 and abs(row[14] - 0.5) < 1e-3 and row[13] == 0
    assert np.abs(out[30, 14:46, :3] - (0.9, 0.2, 0.1)).max() < 1e-3
    assert run("key.matte", img, grow=-5)[30, :, 3].sum() == 10
    assert run("key.matte", img, invert=True)[30, 30, 3] == 0


def test_brightness_colour_and_difference_keys():
    ramp = np.ones((4, 101, 4), np.float32)
    ramp[..., :3] = np.linspace(0, 1, 101)[:, None]
    a = run("key.luma", ramp, low=0.5, low_soft=0.1)[0, :, 3]
    assert a[38] == 0 and a[51] == 1 and 0.4 < a[45] < 0.6
    two = np.ones((4, 8, 4), np.float32) * np.float32((0.9, 0.1, 0.1, 1))
    two[:, 4:, :3] = (0.1, 0.2, 0.9)
    a = run("key.color", two)[..., 3]
    assert a[:, :4].max() == 0 and a[:, 4:].min() == 1
    empty = np.ones((20, 20, 4), np.float32) * np.float32(0.5)
    empty[..., 3] = 1
    now = empty.copy()
    now[5:10, 5:10, :3] = 0.9
    a = run("key.difference", now, frame=12, source_at=lambda o: empty if o == -12 else now)[..., 3]
    assert a[5:10, 5:10].min() == 1 and a.sum() == 25


@pytest.mark.gpu
@pytest.mark.parametrize("eid,params", [
    ("key.chroma", {}), ("key.chroma", {"color": (0.1, 0.2, 0.8, 1), "grow": -13, "feather": 40, "uneven": 0.5}), ("key.chroma", {"reach": 0, "view": "matte"}),
    ("key.luma", {"grow": 20}), ("key.color", {"feather": 30, "invert": True}), ("key.matte", {"grow": 37.5}), ("key.matte", {"grow": -50, "feather": 8}),
])
def test_gpu(eid, params):
    check_parity(eid, params)
