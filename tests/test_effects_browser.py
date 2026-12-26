import json
from dataclasses import replace

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from splicewell.effects import registry
from splicewell.effects.registry import EffectDef
from splicewell.model import Clip, new_project, ops
from splicewell.model.types import MediaItem, VideoInfo, replace_track
from splicewell.ui.effects_browser import previews
from splicewell.ui.effects_browser.apply import MIME, apply_effect
from splicewell.ui.effects_browser.panel import catalogue, create
from splicewell.ui.session import EditorSession

SOUND, JOIN = "audio.browser_test", "transition.browser_test"


@pytest.fixture(autouse=True)
def test_effects(monkeypatch):
    """Two effects that exist only during these tests."""
    registry.all_effects()
    monkeypatch.setitem(registry._effects, SOUND, EffectDef(SOUND, "Browser test sound", "audio", make=lambda rate, ch: None))
    monkeypatch.setitem(registry._effects, JOIN, EffectDef(JOIN, "Browser test", "transition", cpu=lambda a, b, p, ctx: a))


@pytest.fixture
def session(qapp):
    """V1: two touching 48 frame clips with a second of handles, and a gap. A1: their linked sound."""
    from fractions import Fraction

    p = new_project()
    m = MediaItem("m", "m", "/none.mp4", "video", Fraction(4), VideoInfo(320, 180, Fraction(24)))
    p = replace(p, media=(m,))
    tl = p.timelines[0]
    v, a = tl.video_tracks()[0], tl.audio_tracks()[0]
    vc = [Clip(f"v{i}", "media", f"c{i}", i * 48, 48, media_id="m", source_in=Fraction(1), link_id=f"l{i}") for i in (0, 1)]
    ac = [replace(c, id=f"a{i}") for i, c in enumerate(vc)]
    tl = replace_track(replace_track(tl, replace(v, clips=tuple(vc))), replace(a, clips=tuple(ac)))
    s = EditorSession(p.with_timeline(tl))
    s.said = []
    s.status.connect(s.said.append)
    return s


def clip(s, cid):
    return s.timeline.find_clip(cid)[1]


def test_filter_goes_on_every_selected_picture(session):
    session.set_selection({"v0", "v1", "a0"})
    assert apply_effect(session, "blur.gaussian")
    assert [len(clip(session, i).effects) for i in ("v0", "v1", "a0")] == [1, 1, 0]
    assert clip(session, "v0").effects[0].id != clip(session, "v1").effects[0].id
    session.undo()  # one step
    assert not clip(session, "v0").effects and not clip(session, "v1").effects


def test_filter_uses_the_clip_under_the_playhead(session):
    session.set_playhead(50)
    assert apply_effect(session, "color.exposure")
    assert clip(session, "v1").effects and not clip(session, "v0").effects
    session.set_playhead(500)
    assert not apply_effect(session, "color.exposure") and "playhead" in session.said[-1]


def test_filter_reasons(session):
    session.set_selection({"a0"})
    assert not apply_effect(session, "color.exposure") and "picture" in session.said[-1]
    t = session.timeline.video_tracks()[0]
    session.edit_timeline("Lock", lambda tl: ops.set_track(tl, t.id, locked=True))
    session.set_selection({"v0"})
    for e in ("color.exposure", "transition.dissolve"):
        assert not apply_effect(session, e) and "locked" in session.said[-1]
    assert not apply_effect(session, "no.such.effect") and not apply_effect(session, "matte.shape")


def test_transition_on_the_nearest_cut(session):
    session.set_playhead(40)
    assert apply_effect(session, "transition.dissolve")
    (tr,) = session.timeline.video_tracks()[0].transitions
    assert (tr.clip_a, tr.clip_b, tr.start, tr.duration) == ("v0", "v1", 36, 24)
    assert session.selection == {tr.id}
    # With a transition selected, another one takes its place.
    assert apply_effect(session, JOIN)
    (tr2,) = session.timeline.video_tracks()[0].transitions
    assert tr2.type == JOIN and tr2.start == 36


def test_transition_on_selected_clips(session):
    session.set_playhead(96)
    session.set_selection({"v0", "v1"})
    assert apply_effect(session, "transition.dissolve")
    assert session.timeline.video_tracks()[0].transitions[0].start == 36  # their shared cut, not the nearer end
    session.undo()
    session.set_selection({"v1"})
    session.set_playhead(95)
    assert apply_effect(session, "transition.dissolve")
    tr = session.timeline.video_tracks()[0].transitions[0]
    assert (tr.clip_a, tr.clip_b, tr.end) == ("v1", "", 96)


def test_transition_reasons(qapp, session):
    session.set_playhead(9000)
    assert not apply_effect(session, "transition.dissolve") and "near a cut" in session.said[-1]
    s = EditorSession()
    said = []
    s.status.connect(said.append)
    assert not apply_effect(s, "transition.dissolve") and "Add clips" in said[-1]


def test_title_goes_above_the_content(session):
    session.set_playhead(10)
    assert apply_effect(session, "title.lower_third@slab")
    v = session.timeline.video_tracks()
    (c,) = v[1].clips
    assert (c.kind, c.start, c.duration, c.name) == ("title", 10, 120, "Lower third, slab")
    assert c.generator.type == "title.lower_third" and c.generator.params["style"] == "slab"
    assert session.selection == {c.id}
    assert apply_effect(session, "generator.solid")  # V2 is taken now, so a track is added
    assert len(session.timeline.video_tracks()) == 3
    session.undo()
    assert len(session.timeline.video_tracks()) == 2
    session.set_playhead(400)
    assert apply_effect(session, "generator.solid")
    assert session.timeline.video_tracks()[0].clips[-1].start == 400  # nothing there: the lowest track


def test_title_at_a_place(session):
    t = session.timeline.video_tracks()[1]
    assert apply_effect(session, "title.text", frame=33, track_id=t.id, params={"text": "Hi"})
    c = session.timeline.video_tracks()[1].clips[0]
    assert c.start == 33 and c.generator.params == {"text": "Hi"}
    assert not apply_effect(session, "title.text", frame=0, track_id=session.timeline.audio_tracks()[0].id)


def test_sound_effects(session):
    session.set_selection({"v0"})
    assert apply_effect(session, SOUND)  # the sound linked to a selected picture
    assert clip(session, "a0").effects and not clip(session, "v0").effects
    t = session.timeline.audio_tracks()[0]
    assert apply_effect(session, SOUND, {t.id}) and session.timeline.track(t.id).effects
    assert apply_effect(session, SOUND, {"master"}) and session.timeline.master_effects
    session.set_selection(set())
    session.set_playhead(5000)
    assert not apply_effect(session, SOUND) and "sound" in session.said[-1]


# ---------------------------------------------------------------- the panel


class Services:
    def __init__(self, path):
        from splicewell.config import Settings
        from splicewell.ui.actions import ActionRegistry

        self.settings, self.actions = Settings(path), ActionRegistry()


@pytest.fixture
def panel(qtbot, session, tmp_path):
    w = create(session, Services(tmp_path / "s.json"))
    qtbot.addWidget(w)
    w.resize(420, 500)
    w.show()
    yield w
    w.previews.close()


def shown(w):
    return [i.id for i in w.model.items]


def test_search_and_categories(panel):
    everything = shown(panel)
    assert len(everything) == len({i.id for i in catalogue()}) > 40
    assert not any(i.startswith("matte.") for i in everything)
    panel.show_category("title")
    assert shown(panel) and all(i.startswith("title.") for i in shown(panel))
    panel.search.setText("snow")
    assert shown(panel)[0] == "generator.particles@snow" and panel.category() == "all"
    assert panel.current() == "generator.particles@snow"
    panel.search.setText("zzzz")
    assert not shown(panel) and "zzzz" in panel.empty.text() and not panel.use.isEnabled()
    panel.show_category("generator")
    QTest.keyClick(panel.search, Qt.Key_Escape)
    assert not panel.search.text()


def test_favourites_are_kept(panel, session, tmp_path):
    panel.toggle_favourite("title.text")
    panel.toggle_favourite("generator.solid")
    panel.show_category("fav")
    assert shown(panel) == ["title.text", "generator.solid"]
    again = create(session, Services(tmp_path / "s.json"))
    assert again.favourites == ["title.text", "generator.solid"]
    again.previews.close()
    panel.toggle_favourite("title.text")
    panel.toggle_favourite("generator.solid")
    assert not shown(panel) and "star" in panel.empty.text()


def test_enter_and_double_click_apply(panel, session, qtbot):
    panel.search.setText("test chart")
    QTest.keyClick(panel.search, Qt.Key_Return)
    assert session.timeline.video_tracks()[1].clips[0].generator.type == "generator.chart"
    r = panel.grid.visualRect(panel.model.index(0))
    at = panel.grid.itemDelegate().picture_rect(r).center()
    session.set_playhead(1000)
    QTest.mouseDClick(panel.grid.viewport(), Qt.LeftButton, Qt.NoModifier, at)
    assert session.timeline.duration == 1120
    panel.show_category("recent")
    assert shown(panel) == ["generator.chart"]


def test_star_click(panel):
    panel.show_category("transition")
    r = panel.grid.visualRect(panel.model.index(0))
    QTest.mouseClick(panel.grid.viewport(), Qt.LeftButton, Qt.NoModifier, panel.grid.itemDelegate().star_rect(r).center())
    assert panel.favourites == ["transition.dissolve"]


def test_drag_data(panel):
    panel.search.setText("lower third slab")
    m = panel.model.mimeData([panel.model.index(0)])
    d = json.loads(bytes(m.data(MIME)))
    assert d["type"] == "title.lower_third" and d["category"] == "title" and d["params"] == {"style": "slab"}


def test_previews_arrive_and_move(panel, qtbot):
    panel.show_category("transition")
    p = panel.previews
    qtbot.waitUntil(lambda: p.stills.get("transition.dissolve") is not None, timeout=8000)
    assert (p.stills["transition.dissolve"].width(), p.stills["transition.dissolve"].height()) == (previews.W, previews.H)
    r = panel.grid.visualRect(panel.model.index(0))
    QTest.mouseMove(panel.grid.viewport(), panel.grid.itemDelegate().picture_rect(r).center())
    panel.grid._heat("transition.dissolve")
    qtbot.waitUntil(lambda: len(p.films.get("transition.dissolve", ())) == previews.FRAMES, timeout=8000)
    first, last = p.films["transition.dissolve"][0], p.films["transition.dissolve"][-1]
    assert first != last
    qtbot.waitUntil(lambda: panel.tick > 2, timeout=3000)
    panel.grid._heat("")
    assert not panel._timer.isActive()


def test_every_preview_draws(qapp):
    blank = []
    for it in catalogue():
        s = previews.scene(it.id)
        if s is None:
            blank.append(it.id)
            continue
        assert s.draw(s.still).width() == previews.W, it.id
    assert SOUND in blank and len([b for b in blank if not b.startswith("audio.")]) <= 3, blank


def test_grid_fills_its_width(panel, qtbot):
    for w in (300, 420, 700):
        panel.resize(w, 500)
        qtbot.wait(20)
        cols = panel.grid.viewport().width() // panel.grid.gridSize().width()
        left = panel.grid.viewport().width() - cols * panel.grid.gridSize().width()
        assert 0 <= left < cols + 2
        assert panel.grid.indexAt(QPoint(5 + panel.grid.gridSize().width() * (cols - 1), 20)).isValid()


def test_sound_generators_go_on_a_sound_track(session):
    session.set_playhead(10)
    assert apply_effect(session, "audio.tone")
    a = session.timeline.audio_tracks()
    assert (a[1].clips[0].kind, a[1].clips[0].start) == ("generator", 10)


def test_drops_of_looks_and_sounds_on_the_timeline(panel, session):
    from splicewell.ui.timeline.controller import TimelineController

    c = TimelineController.__new__(TimelineController)
    c.session = session

    def drop(find, track):
        panel.search.setText(find)
        d = json.loads(bytes(panel.model.mimeData([panel.model.index(0)]).data(MIME)))
        return c.drop_effect(d["type"], track, 12, 5, d["params"], d["name"])

    assert drop("snow", session.timeline.video_tracks()[1])
    clip = session.timeline.video_tracks()[1].clips[0]
    assert clip.start == 12 and clip.name == "Snow" and clip.generator.params["count"] == 420
    assert not drop("test tone", session.timeline.video_tracks()[1])
    assert drop("test tone", session.timeline.audio_tracks()[1])
    assert session.timeline.audio_tracks()[1].clips[0].kind == "generator"


def test_no_two_picture_effects_share_a_name():
    from collections import Counter

    from splicewell.effects import registry

    names = Counter(d.name for c in ("color", "stylize", "blur", "distort", "light", "key", "utility", "repair") for d in registry.all_effects(c))
    assert [n for n, k in names.items() if k > 1] == []
