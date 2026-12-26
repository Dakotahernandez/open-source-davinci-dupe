import threading
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from splicewell.engine.cache import CachedRenderer, plan_key
from splicewell.engine.cpu import CpuRenderer
from splicewell.engine.plan import FramePlan, FxPlan, LayerPlan, TransformPlan


class Grey:
    def __init__(self):
        self.asked, self.gen, self.missing = 0, 0, set()

    def generation(self, path):
        return self.gen

    def picture(self, path, kind, time, max_size=None):
        self.asked += 1
        return None if path in self.missing else np.full((9, 16, 4), 0.5, np.float32)


def layer(path="p", **kw):
    return LayerPlan("c", "media", path=path, media_kind="video", native=(16, 9), **kw)


def plan(*items, frame=0):
    return FramePlan(16, 9, Fraction(24), frame, items)


def test_key_is_stable_and_sees_every_difference():
    base = plan(layer(effects=(FxPlan("x", {"a": 1.0, "b": ((0, 1), (1, 0.5))}),)))
    same = plan(replace(layer(effects=(FxPlan("x", {"b": ((0, 1), (1, 0.5)), "a": 1.0}),)), clip_id="other"))
    assert plan_key(base) == plan_key(same)
    assert plan_key(plan()).hex() == plan_key(plan()).hex()
    others = [plan(layer()), plan(layer(opacity=0.5)), plan(layer(time=Fraction(1, 3))), plan(layer(transform=TransformPlan(x=1e-9))), plan(),
              plan(frame=1), plan(layer(effects=(FxPlan("x", {"a": 1.0, "b": ((0, 1), (1, 0.6))}),))), plan(layer("q")),
              plan(layer(effects=(FxPlan("x", {"m": np.zeros(2000)}),))), plan(layer(effects=(FxPlan("x", {"m": np.eye(2000)[1000]}),)))]
    assert len({plan_key(p) for p in [base, *others]}) == len(others) + 1
    assert plan_key(base, 16, 9) != plan_key(base, 9, 16)


def test_cache_hits_limits_and_stale_files():
    src = Grey()
    r = CachedRenderer(CpuRenderer(src), limit=16 * 9 * 4 * 3)
    a = r.render_u8(plan(layer()), 16, 9)
    assert r.render_u8(plan(layer()), 16, 9) is a and not a.flags.writeable and src.asked == 1
    assert r.begin(plan(layer()), 16, 9).result() is a and r.has(plan(layer()), 16, 9)
    src.gen = 1  # the file changed
    assert not r.has(plan(layer()), 16, 9)
    r.render_u8(plan(layer()), 16, 9)
    assert src.asked == 2
    for i in range(5):
        r.render_u8(plan(layer(), frame=i), 16, 9)
    s = r.cache_stats
    assert s["frames"] == 3 and s["bytes"] <= s["limit"] and s["hits"] == 3
    src.missing.add("gone")
    r.render_u8(plan(layer("gone")), 16, 9)
    assert not r.has(plan(layer("gone")), 16, 9)
    assert r.name == "CPU" and r.render(plan(), 4, 4).shape == (4, 4, 4)
    r.close()
    assert r.cache_stats["frames"] == 0


def test_a_renderer_made_in_the_background():
    gate = threading.Event()

    def make():
        gate.wait(5)
        return CpuRenderer(Grey())

    r = CachedRenderer(make)
    r.limit = 10**6  # needs no renderer yet
    gate.set()
    assert r.render_u8(plan(layer()), 16, 9).shape == (9, 16, 4) and r.name == "CPU"
    bad = CachedRenderer(lambda: 1 / 0)
    with pytest.raises(RuntimeError, match="cannot be drawn"):
        bad.render_u8(plan(), 4, 4)


def test_playback_settings_reach_their_parts(tmp_path, monkeypatch, qapp):
    monkeypatch.setenv("SPLICEWELL_HOME", str(tmp_path))
    from splicewell.engine import select
    from splicewell.ui.services import Services

    s = Services()
    try:
        s.settings.set("playback.cache_mb", 400)
        assert s.media._limit == 200 << 20 and s.renderer.limit == 100 << 20
        s.settings.set("playback.gpu_adapter", "cpu")
        assert isinstance(select.make_renderer(s.media), CpuRenderer)
        s.settings.set("playback.hardware_decoding", False)
        assert s.media.hwaccel == ""
    finally:
        s.close()
        select.set_preferred("")
