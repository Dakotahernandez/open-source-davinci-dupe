"""Buttons that measure the picture: auto balance, matching shots, following a shape, and grade files."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from splicewell.color import cdl
from splicewell.color import lut as luts
from splicewell.color.match import oklab
from splicewell.engine.cpu import CpuRenderer
from splicewell.engine.plan import plan_frame
from splicewell.model.params import Animated
from splicewell.model.types import EffectInstance, Grade, GradeNode, replace_clip
from splicewell.ui.grading import panel
from splicewell.ui.services import Services
from splicewell.ui.session import EditorSession
from test_grading_nodes import solid_project


@pytest.fixture
def w(qtbot):
    s, sv = EditorSession(solid_project(3)), Services()
    bars = EffectInstance("generator.gradient")
    tl = s.timeline
    for c in tl.video_tracks()[0].clips:
        tl = replace_clip(tl, replace(c, generator=bars))
    s.open_project(s.project.with_timeline(tl))
    sv.notes = []
    sv.notify = lambda text, level="warn", action="", do=None: sv.notes.append(text)
    x = panel.create(s, sv)
    qtbot.addWidget(x)
    x.resize(1120, 400)
    x.show()
    yield x
    x.target.worker.close()
    sv.close()


def grade_clip(s, i, params):
    c = s.timeline.video_tracks()[0].clips[i]
    s.edit_timeline("Grade", lambda tl: replace_clip(tl, replace(c, grade=Grade((GradeNode(effects=(EffectInstance("color.primaries", params),)),)))))


def looks(s, i):
    f = s.timeline.video_tracks()[0].clips[i].start + 5
    img = CpuRenderer(None).render(plan_frame(s.project, s.timeline_id, f), 64, 36)
    return oklab(img[..., :3].reshape(-1, 3).clip(0, 1)).mean(0)


def test_match_to_the_shot_before_is_one_undo_step(w, qtbot):
    s = w.session
    grade_clip(s, 0, {"temperature": 60.0, "gain": (0.7, 0.7, 0.7, 1.0)})
    s.set_playhead(s.timeline.video_tracks()[0].clips[1].start + 5)
    gap = np.abs(looks(s, 0) - looks(s, 1)).max()
    before = s.project
    w.services.actions.refresh()
    w.services.actions.trigger("grade.match_before")
    qtbot.waitUntil(lambda: s.project is not before, timeout=8000)
    assert np.abs(looks(s, 0) - looks(s, 1)).max() < gap * 0.25
    assert w.target.value("color.primaries", "gain") != (1.0,) * 4, "it shows on the wheels"
    s.undo()
    assert s.project is before


def test_match_to_a_kept_reference_and_auto_colour(w, qtbot):
    s, act = w.session, w.services.actions
    grade_clip(s, 2, {"tint": 50.0, "lift": (0.1, 0.1, 0.1, 0.0)})
    act.refresh()
    assert not act["grade.match_reference"].isEnabled()
    s.set_playhead(s.timeline.video_tracks()[0].clips[2].start + 5)
    act.trigger("grade.keep_reference")
    qtbot.waitUntil(lambda: w.auto.reference is not None, timeout=8000)
    s.set_playhead(5)
    gap = np.abs(looks(s, 0) - looks(s, 2)).max()
    act.refresh()
    act.trigger("grade.match_reference")
    qtbot.waitUntil(lambda: bool(w.target.grade.nodes), timeout=8000)
    assert np.abs(looks(s, 0) - looks(s, 2)).max() < gap * 0.3
    s.undo()
    act.refresh()
    act.trigger("grade.auto_levels")
    qtbot.waitUntil(lambda: s.undo_label() == "Auto levels", timeout=8000)


def test_a_result_for_another_clip_is_dropped(w, qtbot):
    s = w.session
    said = []
    s.status.connect(said.append)
    w.auto.levels()
    s.set_playhead(s.timeline.video_tracks()[0].clips[1].start + 1)
    qtbot.waitUntil(lambda: any("picked meanwhile" in x for x in said), timeout=8000)
    assert not any(c.grade.nodes for c in s.timeline.video_tracks()[0].clips)


def test_a_shape_follows_the_picture_both_ways(w, qtbot, monkeypatch):
    s, a = w.session, w.auto
    noise = gaussian_filter(np.random.default_rng(2).random((180, 420)), 2).astype(np.float32)
    noise = (noise - noise.min()) / np.ptp(noise)
    monkeypatch.setattr(a, "_pictures", lambda _clip: lambda f: noise[:, 100 - f: 420 - f])  # two pixels are 1/160 of the width
    w.show_tool("shapes")
    tool = w.made["shapes"]
    s.set_playhead(20)
    tool.add("ellipse")
    before = s.project
    a.track("both")
    assert tool.halt.isVisible() and not tool.track.isVisible()
    qtbot.waitUntil(lambda: a.tracking is None, timeout=20000)
    path = w.target.raw("matte.shape", "center", w.target.shape.id)
    assert isinstance(path, Animated) and len(path.keys) == 48 and tool.track.isVisible()
    for k in path.keys:
        assert k.value[0] == pytest.approx(0.5 + (k.frame - 20) / 320, abs=0.004)
    s.undo()
    assert s.project is before, "one undo step"
    s.redo()
    a.clear_path()
    assert not a.has_path and w.target.value("matte.shape", "center", w.target.shape.id)[0] == pytest.approx(0.5, abs=0.004)


def test_tracking_can_be_stopped_and_says_when_there_is_nothing_to_follow(w, qtbot, monkeypatch):
    a = w.auto
    w.show_tool("shapes")
    w.made["shapes"].add("ellipse")
    flat = np.full((90, 160), 0.5, np.float32)
    monkeypatch.setattr(a, "_pictures", lambda _clip: lambda f: flat)
    a.track("forward")
    qtbot.waitUntil(lambda: a.tracking is None, timeout=8000)
    assert "too little detail" in w.services.notes[0] and not a.has_path
    rng = np.random.default_rng(1)
    pics = gaussian_filter(rng.random((90, 160)), 1.5).astype(np.float32)
    monkeypatch.setattr(a, "_pictures", lambda _clip: lambda f: pics)
    a.track("forward")
    a.stop()
    qtbot.waitUntil(lambda: a.tracking is None, timeout=8000)
    assert not a.has_path, "stopping leaves the shape as it was"


def test_lut_and_cdl_files(w, qtbot, tmp_path):
    s, a = w.session, w.auto
    w.target.set("color.primaries", {"gain": (1.2, 1.0, 0.8, 1.0), "saturation": 1.3, "shadows": 20.0}, "Grade")
    a.write_lut(str(tmp_path / "look.cube"), 17)
    qtbot.waitUntil(lambda: (tmp_path / "look.cube").exists(), timeout=8000)
    x = np.float32([[[0.4, 0.5, 0.6]]])
    from splicewell.engine.cpu import run_grade
    from splicewell.engine.plan import grade_plan

    want = run_grade(np.dstack([x, np.ones((1, 1), np.float32)]), grade_plan(w.target.grade, 0), w.target.base_ctx)
    assert luts.read(tmp_path / "look.cube").apply(x)[0, 0] == pytest.approx(want[0, 0, :3], abs=0.01)
    a.write_cdl(str(tmp_path / "look.cc"))
    assert "shadows" in w.services.notes[-1]
    c = cdl.read(tmp_path / "look.cc")[0]
    assert c.slope == pytest.approx((1.2, 1.0, 0.8)) and c.saturation == pytest.approx(1.3)
    s.set_playhead(60)
    assert a.use_cdl(c) and w.target.find("color.cdl").params["slope"][:3] == pytest.approx((1.2, 1.0, 0.8))
