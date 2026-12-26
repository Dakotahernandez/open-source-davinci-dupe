import numpy as np
import pytest

from parity import check_parity
from splicewell.effects import registry
from splicewell.effects.registry import RenderContext


def run(eid, img, **p):
    d = registry.get(eid)
    h, w = img.shape[:2]
    return d.cpu(img, d.defaults() | p, RenderContext(w, h))


def edge():
    img = np.ones((40, 80, 4), np.float32)
    img[..., :3] = np.clip((np.arange(80) - 37) / 6, 0, 1)[:, None] * 0.4 + 0.3
    return img


def test_sharpen_steepens_edges_and_leaves_flat_areas():
    img = edge()
    out = run("sharpen.unsharp", img, amount=150, radius=6)
    assert np.diff(out[20, :, 0]).max() > np.diff(img[20, :, 0]).max() * 1.3
    assert np.abs(out[:, :15] - img[:, :15]).max() < 1e-4


def test_threshold_leaves_noise_alone():
    img = edge()
    img[..., :3] += np.random.default_rng(0).normal(0, 0.004, (40, 80, 1)).astype(np.float32)
    out = run("sharpen.unsharp", img, amount=300, radius=3, threshold=0.05)
    assert np.abs(out[:, :20] - img[:, :20]).max() < 0.002
    # brightness only: a coloured edge keeps the difference between its channels
    img[:, 40:, 0] = 0.9
    out = run("sharpen.unsharp", img, amount=100)
    assert np.allclose(out[..., 0] - out[..., 1], img[..., 0] - img[..., 1], atol=1e-5)


def test_texture_works_on_fine_detail_and_clarity_on_broad():
    x = np.arange(200)
    fine = np.ones((40, 200, 4), np.float32)
    fine[..., :3] = (0.5 + 0.05 * np.sin(x * np.pi / 2))[:, None]
    broad = fine.copy()
    broad[..., :3] = (0.5 + 0.05 * np.sin(x * 2 * np.pi / 80))[:, None]
    gain = lambda img, **p: run("sharpen.detail", img, **p)[20, 60:140, 0].std() / img[20, 60:140, 0].std()  # noqa: E731
    assert gain(fine, texture=100, clarity=0) > 1.8 and gain(broad, texture=100, clarity=0) < 1.1
    assert gain(broad, texture=0, clarity=100, radius=80) > 1.5
    assert gain(fine, texture=-40, clarity=0) < 0.6


@pytest.mark.gpu
@pytest.mark.parametrize("eid,params", [("sharpen.unsharp", {}), ("sharpen.unsharp", {"radius": 100, "luma_only": False}), ("sharpen.detail", {}),
                                        ("sharpen.detail", {"texture": -80, "clarity": 90, "radius": 300})])
def test_gpu(eid, params):
    check_parity(eid, params)
