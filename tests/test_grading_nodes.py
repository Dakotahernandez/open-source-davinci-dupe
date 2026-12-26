from dataclasses import replace

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt

from helpers import make_clip, project_with
from splicewell.model.types import GRADE_INPUT, Clip, EffectInstance, Track, new_project, replace_track
from splicewell.ui.grading import graph, nodes
from splicewell.ui.grading.target import target_for
from splicewell.ui.services import Services
from splicewell.ui.session import EditorSession


def solid_project(n=1, frames=48):
    p = new_project()
    tl = p.timelines[0]
    v = tl.video_tracks()[0]
    fx = EffectInstance("generator.solid", {"color": (0.4, 0.3, 0.2, 1.0)})
    clips = tuple(Clip(f"c{i}", "generator", f"Solid {i}", i * frames, frames, generator=fx) for i in range(n))
    return p.with_timeline(replace_track(tl, replace(v, clips=clips)))


@pytest.fixture
def panel(qtbot):
    s, sv = EditorSession(solid_project(2)), Services()
    w = nodes.create(s, sv)
    qtbot.addWidget(w)
    w.resize(520, 420)
    w.show()
    yield w
    w.target.worker.close()
    sv.close()


def test_add_nodes_and_undo(panel):
    s, t = panel.session, panel.target
    assert t.grade.nodes == () and len(t.shown.nodes) == 1
    panel.services.actions.trigger("grade.add_serial")
    assert len(t.grade.nodes) == 2 and s.node_id == t.grade.nodes[-1].id
    panel.services.actions.trigger("grade.add_parallel")
    assert [n.mix for n in t.grade.nodes].count("parallel") == 1
    panel.canvas.add("layer")
    panel.canvas.delete_selected()
    panel.canvas.toggle_selected()
    assert not t.node.enabled
    while s.undo_label():
        s.undo()
    assert t.grade.nodes == ()


def test_edits_make_the_first_node_and_drop_defaults(panel):
    t = panel.target
    assert t.set("color.exposure", {"stops": 1.0}, "Exposure")
    assert t.value("color.exposure", "stops") == 1.0 and len(t.grade.nodes) == 1
    assert t.set("color.exposure", {"stops": 0.0}, "Exposure")
    assert t.node.effects == (), "an effect at its defaults is dropped"
    assert not t.set("color.missing", {"x": 1}, "Nothing")


def test_keys(panel):
    t, s = panel.target, panel.session
    t.set("color.exposure", {"stops": 1.0}, "Exposure")
    t.toggle_key("color.exposure", ["stops"])
    s.set_playhead(10)
    t.set("color.exposure", {"stops": 2.0}, "Exposure")
    s.set_playhead(5)
    assert t.value("color.exposure", "stops") == 1.5 and not t.has_key("color.exposure", ["stops"])
    t.go_to_key("color.exposure", ["stops"], 1)
    assert s.playhead == 10
    t.toggle_key("color.exposure", ["stops"])
    t.go_to_key("color.exposure", ["stops"], -1)
    t.toggle_key("color.exposure", ["stops"])
    assert s.playhead == 0 and t.raw("color.exposure", "stops") == 1.0


def test_timeline_level_and_locked_track(panel):
    t, s = panel.target, panel.session
    panel.level_buttons["timeline"].click()
    t.set("color.exposure", {"stops": 1.0}, "Exposure")
    assert s.timeline.grade.nodes and not s.current_clip().grade.nodes
    t.set_level("clip")
    s.edit_timeline("Lock", lambda tl: replace_track(tl, replace(tl.tracks[0], locked=True)))
    assert not t.set("color.exposure", {"stops": 1.0}, "Exposure") and not s.current_clip().grade.nodes


def test_copy_to_selected_clips(panel):
    t, s = panel.target, panel.session
    t.set("color.exposure", {"stops": 1.0}, "Exposure")
    t.copy()
    s.set_selection({"c0", "c1"})
    assert t.put_on_selected(s.timeline.find_clip("c0")[1].grade, "Apply grade") == 1
    a, b = (s.timeline.find_clip(i)[1].grade for i in ("c0", "c1"))
    assert a.nodes[0].effects[0].params == b.nodes[0].effects[0].params and a.nodes[0].id != b.nodes[0].id


def test_rewire_with_the_mouse(panel, qtbot):
    c, t = panel.canvas, panel.target
    c.add("serial")
    c.add("serial")
    one, two, three = (n.id for n in t.shown.nodes)
    qtbot.waitUntil(lambda: c._fitted and c.zoom <= 1)
    c.fit()

    def drag(a, b):
        a, b = (QPoint(round(p.x()), round(p.y())) for p in (c.to_view(a), c.to_view(b)))
        qtbot.mousePress(c, Qt.LeftButton, pos=a)
        qtbot.mouseMove(c, (a + b) / 2)
        qtbot.mouseMove(c, b)
        qtbot.mouseRelease(c, Qt.LeftButton, pos=b)

    g = t.shown
    drag(c._out_port(g, one), c.rect(graph.node(g, three)).center())
    assert graph.node(t.shown, three).inputs == (one,) and graph.loose(t.shown) == {two}
    g = t.shown
    drag(c._out_port(g, three), c.rect(graph.node(g, one)).center())
    assert t.shown == g, "a circle is refused"
    before = graph.node(g, two)
    drag(c.rect(before).center(), c.rect(before).center() + QPointF(60, 40))
    assert graph.node(t.shown, two).x != before.x or graph.node(t.shown, two).y != before.y
    c.setFocus()
    qtbot.keyClick(c, Qt.Key_Left)
    qtbot.keyClick(c, Qt.Key_Delete)
    assert len(t.shown.nodes) == 2


def test_thumbnails_of_a_real_clip(qtbot, tmp_path):
    p, _ = project_with([make_clip(tmp_path / "a.mp4", 12, (160, 90), audio=False)], 12)
    s, sv = EditorSession(p), Services()
    w = nodes.create(s, sv)
    qtbot.addWidget(w)
    w.resize(400, 300)
    w.show()
    t = target_for(s, sv)
    qtbot.waitUntil(lambda: GRADE_INPUT in w.canvas._pictures, timeout=5000)
    t.set("color.exposure", {"stops": -6.0}, "Exposure")
    nid = t.node.id
    qtbot.waitUntil(lambda: nid in w.canvas._pictures, timeout=5000)
    assert w.canvas._pictures[nid].pixelColor(200, 100).red() < 10 < w.canvas._pictures[GRADE_INPUT].pixelColor(200, 100).red()
    t.worker.close()
    sv.close()


def test_empty_timeline_and_missing_file(qtbot):
    s, sv = EditorSession(), Services()
    w = nodes.create(s, sv)
    qtbot.addWidget(w)
    w.show()
    assert not w.target.active and not w.target.set("color.exposure", {"stops": 1.0}, "x")
    w.canvas.add("serial")
    w.grab()
    tl = s.timeline
    track: Track = tl.tracks[0]
    s.edit_timeline("x", lambda t: replace_track(t, replace(track, clips=(Clip("m", "media", "Lost", 0, 10, media_id="none"),))))
    w.canvas.add("serial")
    qtbot.waitUntil(lambda: w.target.worker.idle, timeout=3000)
    w.grab()
    assert len(w.target.grade.nodes) == 2
    sv.close()


def test_step_between_clips(panel):
    s = panel.session
    panel.steps[1].click()
    assert s.playhead == 48 and panel.target.clip.id == "c1" and panel.neighbour(1) is None
    s.set_selection({"c1"})
    panel.step_clip(-1)
    assert s.playhead == 0 and s.selection == {"c0"}


def test_with_nothing_selected_a_title_does_not_take_the_grade():
    from splicewell.model.types import Clip, Track

    p = solid_project(1)
    tl = p.timelines[0]
    under = tl.video_tracks()[0].clips[0]
    over = [Clip(k, k, k, under.start, under.duration, generator=EffectInstance("title.plain")) for k in ("adjustment", "title")]
    tl = replace(tl, tracks=(*tl.video_tracks(), *(Track(c.id, "video", c.name, (c,)) for c in over)))
    s = EditorSession(p.with_timeline(tl))
    s.set_playhead(under.start)
    assert s.current_clip().id == under.id
    s.edit_timeline("Hide", lambda t: replace(t, tracks=(replace(t.tracks[0], muted=True), *t.tracks[1:])))
    assert s.current_clip().id == "adjustment"
    s.set_selection({"title"})
    assert s.current_clip().id == "title", "what is selected always wins"


def test_stepping_between_clips_passes_titles_by(panel):
    s, t = panel.session, panel.target
    tl = s.timeline
    v = tl.video_tracks()[0]
    words = Clip("words", "title", "Words", 96, 10, generator=EffectInstance("title.plain"))
    last = replace(v.clips[0], id="c9", start=106)
    s.edit_timeline("Add", lambda tl: replace_track(tl, replace(v, clips=(*v.clips, words, last))))
    s.set_playhead(50)
    assert t.clip.id == "c1" and t.neighbour(1).id == "c9"
    s.set_selection({"words"})
    assert t.neighbour(-1).id == "c1"
