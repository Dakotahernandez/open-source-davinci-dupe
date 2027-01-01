import numpy as np
import pytest

from parity import check_parity, test_image
from splicewell.effects import registry
from splicewell.effects._lib import gauss, samp
from splicewell.effects.registry import RenderContext


def run(eid, img, **p):
    d = registry.get(eid)
    h, w = img.shape[:2]
    return d.cpu(img, d.defaults() | p, RenderContext(w, h))


def dot(w=161, h=121):
    img = np.zeros((h, w, 4), np.float32)
    img[..., 3] = 1
    img[h // 2, w // 2, :3] = 100
    return img


def spread(plane):
    """Standard deviation in x and y of the light in a picture."""
    y, x = np.mgrid[: plane.shape[0], : plane.shape[1]]
    t = plane.sum()
    mx, my = (plane * x).sum() / t, (plane * y).sum() / t
    return np.sqrt((plane * (x - mx) ** 2).sum() / t), np.sqrt((plane * (y - my) ** 2).sum() / t)


@pytest.mark.parametrize("radius", [6, 20, 40])
def test_gaussian_has_the_width_it_says(radius):
    out = run("blur.gaussian", dot(301, 301), radius_x=radius)[..., 0]
    assert abs(out.sum() - 100) < 0.5
    sx, sy = spread(out)
    assert abs(sx - radius / 2) < 0.05 * radius and abs(sy - radius / 2) < 0.05 * radius


def test_wide_gaussian_shortcut_matches_the_long_way():
    img = np.random.default_rng(0).random((90, 160), np.float32)
    from scipy.ndimage import gaussian_filter

    for mode, theirs in (("extend", "nearest"), ("clear", "constant"), ("mirror", "reflect")):
        assert np.abs(gauss(img, 20, edge=mode) - gaussian_filter(img, 20, mode=theirs)).max() < 0.004


def test_no_hidden_colour_leaks_from_see_through_pixels():
    img = np.zeros((40, 40, 4), np.float32)
    img[..., 1] = 1  # hidden green
    img[10:30, 10:30] = (1, 0, 0, 1)
    for eid, p in (("blur.gaussian", {"radius_x": 12}), ("blur.lens", {"radius": 6, "highlights": 0}), ("blur.directional", {"length": 14}),
                   ("blur.box", {"size_x": 9}), ("blur.radial", {"angle": 30}), ("blur.zoom", {"amount": 40})):
        out = run(eid, img, **p)
        seen = out[..., 3] > 0.01
        assert seen.sum() > 400
        assert np.abs(out[seen][:, :3] - (1, 0, 0)).max() < 0.01, eid


def test_motion_blur_only_moves_along_its_angle():
    sx, sy = spread(run("blur.directional", dot(), length=30, angle=0)[..., 0])
    assert abs(sx - 30 / np.sqrt(12)) < 0.6 and sy < 0.5
    sx, sy = spread(run("blur.directional", dot(), length=30, angle=90)[..., 0])
    assert sx < 0.5 and sy > 8
    one_way = run("blur.directional", dot(), length=30, angle=0, centered=False)[60, :, 0]
    assert abs((one_way * np.arange(161)).sum() / one_way.sum() - 95) < 1


def test_lens_blur_makes_even_discs_and_keeps_flat_areas():
    out = run("blur.lens", dot(), radius=20, highlights=0)[..., 0] ** 2.2
    y, x = np.mgrid[:121, :161]
    r = np.hypot(x - 80, y - 60)
    assert out[r > 24].max() < 0.02 * out.max()
    assert out[r < 16].std() / out[r < 16].mean() < 0.35
    flat = np.full((20, 30, 4), 0.9, np.float32)
    flat[..., 3] = 1
    assert np.abs(run("blur.lens", flat, radius=8, highlights=5) - flat).max() < 1e-3


def test_tilt_shift_keeps_the_band_sharp():
    img = test_image(160, 90)
    out = run("blur.tilt", img, radius=10, band=0.3, falloff=0.1)
    assert np.abs(out[40:50, :, :3] - img[40:50, :, :3])[img[40:50, :, 3] > 0.5].max() < 2e-3
    assert np.abs(out[:12] - img[:12]).max() > 0.2


def test_sampler_edges():
    row = np.arange(4, dtype=np.float32)[None] + 1
    at = np.array([[-0.5, -1.5, 4.5, 5.5]], np.float32)
    assert samp(row, at, 0.5, "extend").tolist() == [[1, 1, 4, 4]]
    assert samp(row, at, 0.5, "mirror").tolist() == [[1, 2, 4, 3]]
    assert samp(row, at, 0.5, "tile").tolist() == [[4, 3, 1, 2]]
    assert samp(row, at, 0.5, "clear").tolist() == [[0, 0, 0, 0]]


@pytest.mark.gpu
@pytest.mark.parametrize("eid,params", [
    ("blur.gaussian", {"radius_x": 90}), ("blur.gaussian", {"radius_x": 300, "edge": "mirror", "linked": False, "radius_y": 0}),
    ("blur.gaussian", {"radius_x": 200, "edge": "clear", "keep_alpha": True}), ("blur.box", {"size_x": 60, "passes": "2"}),
    ("blur.directional", {"length": 300, "angle": 30, "centered": False}), ("blur.radial", {"angle": 40, "edge": "clear"}),
    ("blur.zoom", {"amount": 80, "edge": "tile"}), ("blur.lens", {"radius": 60, "shape": "hexagon"}), ("blur.lens", {"radius": 200}),
    ("blur.tilt", {"angle": 20}),
])
def test_gpu(eid, params):
    check_parity(eid, params)
