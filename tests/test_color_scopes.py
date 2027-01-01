import time

import numpy as np
import pytest

from splicewell.color import scopes


def flat(rgb, h=120, w=160):
    return np.full((h, w, 3), rgb, np.uint8)


def brightest_row(img):
    return int(img[2:-2, :, :3].astype(int).sum((1, 2)).argmax()) + 2


@pytest.mark.parametrize("h", [160, 288, 700])
@pytest.mark.parametrize("v", [0, 64, 200, 255])
def test_waveform_puts_a_level_on_its_row(h, v):
    got = brightest_row(scopes.waveform(flat((v, v, v)), 100, h))
    assert abs(got - scopes.level_y(v / 255, h)) <= max(1, h / 255 / 2)


def test_waveform_columns_follow_the_picture():
    img = flat((0, 0, 0))
    img[:, 80:] = 255
    out = scopes.waveform(img, 200, 288)[..., :3].astype(int).sum(-1)
    top, low = round(scopes.level_y(1, 288)), round(scopes.level_y(0, 288))
    assert out[top, 150] > out[top, 50] + 200 and out[low, 50] > out[low, 150] + 200


def test_parade_keeps_channels_apart():
    out = scopes.parade(flat((255, 128, 0)), 300, 288).astype(int)
    for k, level in enumerate((1, 128 / 255, 0)):
        part = out[:, 100 * k + 10 : 100 * k + 90, k]
        assert abs(int(part.sum(1).argmax()) - scopes.level_y(level, 288)) <= 1


def test_vectorscope_hits_the_boxes():
    size = 320
    grid = scopes._vector_grid(size, 1.0, True)
    for (name, x, y), (_, c) in zip(scopes.vector_marks(size), scopes.BARS, strict=True):
        out = scopes.vectorscope(flat(tuple(round(q * 191.25) for q in c)), size)[..., :3].astype(float) - grid
        yy, xx = np.unravel_index(out.sum(-1).argmax(), (size, size))
        assert abs(xx - x) < 2 and abs(yy - y) < 2, name
    out = scopes.vectorscope(flat((90, 90, 90)), size)[..., :3].astype(float) - grid
    yy, xx = np.nonzero(out.sum(-1) > out.sum(-1).max() / 2)
    assert abs(yy.mean() - 160) < 1 and abs(xx.mean() - 160) < 1


def test_histogram_counts_everything():
    img = np.random.default_rng(1).integers(0, 256, (90, 160, 4), np.uint8)
    n = scopes.histogram_counts(img)
    assert (n.sum(1) == 90 * 160).all() and n[0, 17] == (img[..., 0] == 17).sum()


def test_chromaticity_finds_white_and_red():
    size = 320
    grid = scopes._chroma_grid(size, ("rec709",))
    for rgb, xy in (((200, 200, 200), (0.3127, 0.3290)), ((200, 0, 0), (0.64, 0.33)), ((0, 0, 200), (0.15, 0.06))):
        out = scopes.chromaticity(flat(rgb), size)[..., :3].astype(float) - grid
        y, x = np.unravel_index(np.abs(out).sum(-1).argmax(), (size, size))
        want = scopes.chroma_xy(*xy, size)
        assert abs(x - want[0]) < 2.5 and abs(y - want[1]) < 2.5
    assert scopes.chromaticity(flat((0, 0, 0)), size).shape == (size, size, 4)


@pytest.mark.parametrize("shape", [(1, 1), (3, 2), (1080, 607), (9, 700)])
def test_odd_sizes(shape):
    img = np.random.default_rng(1).integers(0, 256, (*shape, 3), np.uint8)
    for f in (scopes.waveform, scopes.parade, scopes.vectorscope, scopes.histogram, scopes.chromaticity):
        assert f(img).dtype == np.uint8
    assert scopes.waveform(img, 33, 21, "rgb").shape == (21, 33, 4) and scopes.parade(img, 7, 9).shape == (9, 7, 4)


@pytest.mark.slow
def test_quick_enough_for_playback():
    img = np.random.default_rng(1).integers(0, 256, (540, 960, 4), np.uint8)
    for f in (scopes.waveform, scopes.parade, scopes.vectorscope, scopes.histogram, scopes.chromaticity):
        f(img)
        best = 9.0
        for _ in range(10):
            t = time.perf_counter()
            f(img)
            best = min(best, time.perf_counter() - t)
        assert best < 0.06, f.__name__  # about 0.01 on a free machine
