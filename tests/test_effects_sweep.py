"""Rules every picture effect and transition must keep, tried on all of them with random values."""

from __future__ import annotations

import numpy as np
import pytest

from parity import test_image
from splicewell.effects import registry
from splicewell.effects.registry import PICTURE_CATEGORIES, RenderContext

FILTERS = [d.id for d in registry.all_effects() if d.category in PICTURE_CATEGORIES and d.cpu]
TRANSITIONS = [d.id for d in registry.all_effects("transition") if d.cpu]


def random_params(d, rng) -> dict:
    out = d.defaults()
    for q in d.params:
        if q.kind == "float":
            out[q.id] = float(q.min + (q.max - q.min) * rng.random() ** 2)
        elif q.kind == "int":
            out[q.id] = int(round(q.min + (q.max - q.min) * rng.random() ** 2))
        elif q.kind == "bool":
            out[q.id] = bool(rng.integers(2))
        elif q.kind == "choice":
            out[q.id] = q.choices[rng.integers(len(q.choices))][0]
        elif q.kind == "color":
            out[q.id] = (*(float(x) for x in rng.random(3)), 1.0)
        elif q.kind == "point":
            out[q.id] = (float(rng.random()), float(rng.random()))
    return out


def context(w, h, progress=0.4, frame=7.0, imgs=None):
    ctx = RenderContext(w, h, w / 1920, frame, 40, duration=48, progress=progress, seed=77)
    if imgs is not None:
        ctx.source_at = lambda o: imgs[o % len(imgs)]
    return ctx


def premultiplied(x):
    return np.concatenate([x[..., :3] * x[..., 3:], x[..., 3:]], -1)


def check(out, w, h):
    assert out.shape == (h, w, 4) and out.dtype == np.float32
    assert np.isfinite(out).all()
    assert out[..., 3].min() >= -1e-4 and out[..., 3].max() <= 1.001, "alpha must stay in 0..1"


def call(d, img, img_b, p, ctx):
    return d.cpu(img, img_b, p, ctx) if d.category == "transition" else d.cpu(img, p, ctx)


@pytest.mark.parametrize("eid", FILTERS + TRANSITIONS)
def test_any_values_at_any_size(eid):
    d = registry.get(eid)
    rng = np.random.default_rng(5)
    for w, h in ((1, 1), (7, 3), (3, 40), (48, 27)):
        a, b = (np.random.default_rng(i).random((h, w, 4), np.float32) for i in (1, 2))
        a[..., 3] = np.round(a[..., 3] * 2) / 2
        a.setflags(write=False)
        b.setflags(write=False)
        for _ in range(3):
            p = random_params(d, rng)
            ctx = context(w, h, float(rng.random()), imgs=(a, b))
            out = call(d, a, b, p, ctx)
            check(out, w, h)
            assert np.array_equal(out, call(d, a, b, p, ctx)), f"two renders of one frame differ: {p}"


@pytest.mark.parametrize("eid", FILTERS)
def test_values_that_do_nothing_do_nothing(eid):
    d = registry.get(eid)
    if d.identity is None:
        return
    img = test_image(48, 27)
    low = {q.id: min(max(0, q.min), q.max) for q in d.params if q.kind in ("float", "int")}
    for p in (d.defaults(), d.defaults() | low):
        if d.identity(p):
            out = d.cpu(img, p, context(48, 27, imgs=(img,)))
            assert np.abs(premultiplied(out) - premultiplied(img)).max() < 2e-3, f"says it does nothing, but changes the picture: {p}"


@pytest.mark.parametrize("eid", TRANSITIONS)
def test_transitions_start_at_a_and_end_at_b(eid):
    d = registry.get(eid)
    a, b = premultiplied(test_image(64, 36)), premultiplied(test_image(64, 36, 1))
    rng = np.random.default_rng(3)
    for p in (d.defaults(), random_params(d, rng), random_params(d, rng)):
        def at(t, p=p):
            return premultiplied(d.cpu(test_image(64, 36), test_image(64, 36, 1), p, context(64, 36, t, t * 24)))

        assert np.abs(at(0.0) - a).max() < 1e-5
        assert np.abs(at(1.0) - b).max() < 1e-5
        # and it gets there smoothly, with no jump on the first or last frame
        assert np.abs(at(0.002) - a).mean() < 0.05, p
        assert np.abs(at(0.998) - b).mean() < 0.05, p


def test_labels_and_ranges_are_complete():
    for d in registry.all_effects():
        if d.category not in (*PICTURE_CATEGORIES, "transition"):
            continue
        assert d.name[0].isupper() and "\u2014" not in d.name + d.description
        ids = [q.id for q in d.params]
        assert len(ids) == len(set(ids)), d.id
        for q in d.params:
            assert q.label and "\u2014" not in q.label + q.tooltip
            if q.kind in ("float", "int"):
                assert q.min <= q.default <= q.max and q.step > 0, (d.id, q.id)
            if q.kind == "choice":
                assert q.default in [c[0] for c in q.choices], (d.id, q.id)



def test_threads_that_ask_first_together_all_get_the_whole_set():
    """The first picture is drawn by several threads. None of them may see a half filled list."""
    import subprocess
    import sys

    code = ("from concurrent.futures import ThreadPoolExecutor as P\nfrom splicewell.effects import registry as r\n"
            "from splicewell.model import EffectInstance\n"
            "with P(6) as p: got = list(p.map(lambda i: len(r.resolve(EffectInstance('title.text', {}), 0)), range(6)))\n"
            "assert min(got) > 10, got\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("eid", ["stylize.crt", "stylize.grain"])
def test_a_small_preview_is_as_bright_as_the_export(eid):
    d = registry.get(eid)
    means = []
    for w, h in ((1280, 720), (640, 360)):
        x, y = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
        img = np.stack([0.3 + 0.4 * x, 0.6 - 0.3 * y, 0.35 + 0.2 * x * y, np.ones_like(x)], -1).astype(np.float32)
        means.append(d.cpu(img, d.defaults(), context(w, h))[..., :3].clip(0, 1).mean((0, 1)))
    assert np.abs(means[0] - means[1]).max() < 0.02, means

