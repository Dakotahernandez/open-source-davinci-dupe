import numpy as np
import pytest

from parity import check_parity
from splicewell.effects import registry
from splicewell.effects.registry import RenderContext

RED, BLUE = (0.9, 0.1, 0.1, 1.0), (0.1, 0.1, 0.9, 1.0)


def flat(color, h=60, w=100):
    img = np.empty((h, w, 4), np.float32)
    img[...] = color
    return img


def run(eid, t, a=None, b=None, frame=5.0, **p):
    d = registry.get(eid)
    a, b = flat(RED) if a is None else a, flat(BLUE) if b is None else b
    assert not set(p) - {q.id for q in d.params}
    return d.cpu(a, b, d.defaults() | p, RenderContext(a.shape[1], a.shape[0], a.shape[1] / 1920, frame, progress=t, seed=5))


def share(img):
    """How much of the picture shows the second clip."""
    return float((img[..., 2] > 0.5).mean())


WIPES = ["transition.wipe", "transition.clock", "transition.iris", "transition.barn", "transition.blinds", "transition.checker", "transition.blocks",
         "transition.pattern"]


@pytest.mark.parametrize("eid", WIPES)
def test_wipes_uncover_steadily(eid):
    parts = [share(run(eid, t)) for t in np.linspace(0, 1, 11)]
    assert parts[0] == 0 and parts[-1] == 1
    assert all(b >= a - 1e-6 for a, b in zip(parts[:-1], parts[1:], strict=True))
    assert 0.15 < parts[5] < 0.85


def test_wipe_direction_edge_and_line():
    out = run("transition.wipe", 0.5)
    assert out[30, 10, 2] > 0.8 and out[30, 90, 0] > 0.8
    assert run("transition.wipe", 0.5, angle=90)[5, 50, 2] > 0.8
    soft = run("transition.wipe", 0.5, softness=600)[30, :, 2]
    assert ((soft > 0.15) & (soft < 0.85)).sum() > 15
    line = run("transition.wipe", 0.5, line=100, line_color=(0, 1, 0, 1))
    assert line[30, 50, 1] > 0.95 and line[30, 5, 2] > 0.8


def test_dip_and_additive():
    assert np.allclose(run("transition.dip", 0.5, color=(1, 1, 1, 1)), 1)
    assert np.allclose(run("transition.dip", 0.4, hold=50)[..., :3], 0)
    mid = run("transition.additive", 0.5, strength=100)
    assert np.allclose(mid[..., :3], (1.0, 0.2, 1.0), atol=1e-4)


@pytest.mark.parametrize("eid", ["transition.push", "transition.slide", "transition.reveal"])
@pytest.mark.parametrize("direction,seen", [("left", (30, 95)), ("right", (30, 4)), ("up", (56, 50)), ("down", (3, 50))])
def test_moves_enter_from_the_right_side(eid, direction, seen):
    out = run(eid, 0.4, direction=direction, blur=0, shadow=0) if eid != "transition.push" else run(eid, 0.4, direction=direction, blur=0)
    assert out[seen][2] > 0.8 and share(out) < 0.5
    assert out[..., 3].min() > 0.99  # no gap between the pictures


def test_push_really_moves_the_first_picture_and_slide_does_not():
    a = flat(RED)
    a[:, 40:44] = (0, 1, 0, 1)
    at = lambda eid: int(run(eid, 0.3, a=a, ease="linear", blur=0)[30, :, 1].argmax())  # noqa: E731
    assert at("transition.push") in range(10, 14) and at("transition.slide") in range(40, 44) and at("transition.reveal") in range(10, 14)


def test_fast_moves_smear_in_the_middle_and_change_picture():
    x = np.arange(100)
    a, b = flat(RED), flat(BLUE)
    a[..., 1] = b[..., 1] = 0.5 + 0.4 * np.sign(np.sin(x * 0.6))
    a[..., 1] *= (0.8 + 0.2 * np.sign(np.sin(np.arange(60) * 0.6)))[:, None]
    for eid in ("transition.whip", "transition.cross_zoom", "transition.spin"):
        sharp, mid = run(eid, 0.02, a=a, b=b), run(eid, 0.5, a=a, b=b)
        assert np.abs(np.diff(mid[..., 1], axis=1)).mean() < 0.5 * np.abs(np.diff(sharp[..., 1], axis=1)).mean(), eid
        assert share(run(eid, 0.3, a=a, b=b)) < 0.05 and share(run(eid, 0.7, a=a, b=b)) > 0.95, eid
        assert mid[..., 3].min() > 0.99


def test_glitch_repeats_and_film_burn_is_hot():
    assert np.array_equal(run("transition.glitch", 0.5), run("transition.glitch", 0.5))
    burn = run("transition.film_burn", 0.5)
    assert ((burn[..., 0] > 0.95) & (burn[..., 1] > 0.4)).mean() > 0.03


def test_peel_shows_all_three_layers():
    out = run("transition.peel", 0.5)
    whole = out.reshape(-1, 4)
    near = lambda c: (np.abs(whole[:, :3] - c[:3]).max(1) < 0.1).mean()  # noqa: E731
    paper = ((whole[:, 0] > 0.55) & (whole[:, 1] > 0.35)).mean()
    assert near(RED) > 0.1 and near(BLUE) > 0.1 and paper > 0.05


@pytest.mark.gpu
@pytest.mark.parametrize("eid", [d.id for d in registry.all_effects("transition") if d.gpu])
def test_gpu(eid):
    from test_effects_sweep import random_params

    d = registry.get(eid)
    check_parity(eid, progress=0.35)
    check_parity(eid, random_params(d, np.random.default_rng(4)), progress=0.7, scale=0.3)
    for t in (0.0, 1.0):
        assert check_parity(eid, progress=t)[1] < 1.5 / 255
