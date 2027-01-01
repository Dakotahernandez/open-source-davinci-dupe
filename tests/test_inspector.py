from dataclasses import replace

import pytest

from helpers import project_with
from splicewell.model import (
    Animated,
    Clip,
    EffectInstance,
    Keyframe,
    Transition,
    evaluate,
    replace_track,
)
from splicewell.ui.inspector import edits, presets
from splicewell.ui.inspector.common import targets_of
from splicewell.ui.inspector.panel import create
from splicewell.ui.inspector.stack import copied_effects, copy_effects
from splicewell.ui.services import Services
from splicewell.ui.session import EditorSession

E = EffectInstance


@pytest.fixture
def s(clips):
    p, _ = project_with([clips["a"], clips["b"]], frames=24)
    tl = p.timelines[0]
    v1, v2 = tl.video_tracks()
    tl = replace_track(tl, replace(v1, transitions=(Transition("tr", "transition.dissolve", v1.clips[0].id, v1.clips[1].id, 20, 8),)))
    title = Clip("title", "title", "Words", 0, 30, generator=E("title.text", id="g"))
    tl = replace_track(tl, replace(v2, clips=(title, Clip("solid", "generator", "Solid", 30, 20, generator=E("generator.solid", id="g2")))))
    return EditorSession(replace(p, timelines=(tl,)))


@pytest.fixture
def panel(qtbot, s):
    services = Services()
    w = create(s, services)
    w._services = services
    qtbot.addWidget(w)
    w.resize(380, 900)
    w.show()
    yield w
    services.close()


def trigger(actions, cid):
    actions.refresh()  # the main window does this after every edit
    actions.trigger(cid)


def media(s, i=0):
    return s.timeline.video_tracks()[0].clips[i]


def clip(s, cid):
    return s.timeline.find_clip(cid)[1]


def tabs(w):
    return [w.tabs.tabData(i) for i in range(w.tabs.count())]


# ---------------------------------------------------------------- pure edits


def test_move_effect():
    fx = ("a", "b", "c")
    assert edits.move_effect(fx, 0, 3) == ("b", "c", "a") and edits.move_effect(fx, 2, 0) == ("c", "a", "b")
    assert edits.move_effect(fx, 1, 1) is fx and edits.move_effect(fx, 1, 2) is fx and edits.move_effect(fx, 1, 3) == ("a", "c", "b")


def test_effects_json_round_trip():
    a = Animated((Keyframe(0, 1.0), Keyframe(9, 2.0, "bezier")))
    e = E("color.exposure", {"stops": a})
    out = edits.effects_from_json(edits.effects_to_json([e]))
    assert out[0].params == e.params and out[0].id != e.id
    for bad in ("", "{}", "[1]", '[{"x": 1}]', "nonsense"):
        assert edits.effects_from_json(bad) == ()


@pytest.mark.parametrize("kind", [k for k, _l in edits.RAMPS])
@pytest.mark.parametrize("n", [1, 2, 30, 240])
def test_ramps_use_the_same_footage(kind, n):
    r = edits.ramp(kind, n, 1.5)
    assert edits.mean_speed(r, n) == pytest.approx(1.5, rel=1e-3)
    assert all(k.value > 0 for k in r.keys) and len({k.frame for k in r.keys}) == len(r.keys)


def test_presets(tmp_path, monkeypatch):
    monkeypatch.setenv("SPLICEWELL_CONFIG", str(tmp_path))
    presets.save("My look!", [E("color.exposure", {"stops": 1.0})])
    presets.save("Loud", [E("sound.x")], "sound")
    (tmp_path / "presets/effects/bad.json").write_text("{")
    (name, fx, path), = presets.load_all()
    assert name == "My look!" and fx[0].params == {"stops": 1.0}
    assert [n for n, _f, _p in presets.load_all("sound")] == ["Loud"]
    presets.delete(path)
    assert presets.load_all() == []


def test_transition_alignment(s):
    v = s.timeline.video_tracks()[0]
    tr = v.transitions[0]
    at = lambda start: edits.alignment(v, replace(tr, start=start))  # noqa: E731
    assert (at(20), at(24), at(16), at(18)) == ("center", "start", "end", "custom")
    t = replace(tr, params={"softness": 1, "other": 2})
    assert edits.set_transition_type(t, "transition.dissolve") is t


def test_targets(s):
    tl, c = s.timeline, media(s)
    t = targets_of(tl, frozenset({c.id}))
    sound = tl.audio_tracks()[0].clips[0].id
    assert t.picture == (c.id,) and t.sound == (sound,) and t.clips == (c.id,), "a clip brings its own sound along"
    t = targets_of(tl, frozenset({c.id, sound}))
    assert t.retime == (c.id,), "linked clips change speed once"
    assert targets_of(tl, frozenset({sound})).picture == ()
    assert targets_of(tl, frozenset({"title", "solid"})).generator == (), "different generators cannot be edited together"
    assert targets_of(tl, frozenset({"tr"})).kind == "transition"
    assert targets_of(tl, frozenset({tl.tracks[0].id})).kind == "track"
    assert targets_of(tl, frozenset()).kind == targets_of(None, frozenset({"x"})).kind == "timeline"


# ---------------------------------------------------------------- the panel


def test_every_selection_has_its_pages(panel, s):
    assert panel.tab == "timeline"
    s.set_selection({media(s).id})
    assert tabs(panel) == ["video", "effects", "audio", "file"] and panel.tab == "video"
    for t in tabs(panel):
        panel.show_tab(t)
        assert panel.tab == t
    s.set_selection({"title"})
    assert tabs(panel) == ["title", "video", "effects"] and panel.tab == "title"
    s.set_selection({media(s).id})
    assert panel.tab == "file", "the tab picked for a kind of clip comes back"
    s.set_selection({"tr"})
    assert panel.tab == "transition"
    s.set_selection({s.timeline.audio_tracks()[0].id})
    assert panel.tab == "track"
    s.edit_timeline("x", lambda tl: replace(tl, name="N"))
    assert panel.tab == "track", "an edit does not drop a selected track"
    s.set_selection(())
    assert panel.tab == "timeline"


def row(page, label):
    from splicewell.ui.widgets import RowBase

    return next(r for r in page.findChildren(RowBase) if r.label_text == label)


def test_video_edits(panel, s):
    c = media(s)
    s.set_selection({c.id})
    page = panel.pages["video"]
    row(page, "Position")._edited(0, 40.0, True)
    row(page, "Opacity")._edited(0, 0.5, True)
    row(page, "Fade in")._edited(0, 500, True)
    row(page, "Fade out")._edited(0, 5, True)
    page.flips[0].click()
    new = clip(s, c.id)
    assert new.transform.x == 40 and new.opacity == 0.5 and new.transform.flip_h
    assert (new.fade_in, new.fade_out) == (24, 0), "fades stay inside the clip"
    page.transform.reset_requested.emit()
    assert clip(s, c.id).transform == c.transform and clip(s, c.id).opacity == 0.5


def test_speed(panel, s):
    c, sound = media(s, 1), s.timeline.audio_tracks()[0].clips[1]
    s.set_selection({c.id})
    sec = panel.pages["video"].speed
    sec.ripple = True
    for v in (1.5, 3.0, 2.0):
        sec.speed._edited(0, v, False)
    sec.speed._edited(0, 2.0, True)
    assert clip(s, c.id).duration == 12 and clip(s, sound.id).speed == 2.0, "the sound follows"
    assert s.undo_label() and (s.undo() or clip(s, c.id)) == c, "a drag is one step"
    sec.length._edited(0, 48, True)
    assert clip(s, c.id).duration == 48 and clip(s, c.id).speed == pytest.approx(0.5)
    sec._reverse(True, True)
    assert clip(s, c.id).speed == pytest.approx(-0.5)
    sec.reset_requested.emit()
    assert clip(s, c.id).speed == 1 and clip(s, c.id).duration == 24
    sec.set_ramp("dip")
    r = clip(s, c.id)
    assert isinstance(r.speed, Animated) and abs(r.duration - 24) <= 1 and clip(s, sound.id).speed == r.speed
    assert sec.ramp.text() == "Change the ramp"


def test_mixed_selection(panel, s):
    a, b = media(s), media(s, 1)
    s.update_clip("x", a.id, lambda c: replace(c, opacity=0.2))
    s.set_selection({a.id, b.id})
    r = row(panel.pages["video"], "Opacity")
    assert r.field.number.mixed and panel.header.name.text() == "2 clips"
    r._edited(0, 0.7, True)
    assert clip(s, a.id).opacity == clip(s, b.id).opacity == 0.7 and not r.field.number.mixed


def test_effect_stack(panel, s):
    c = media(s)
    s.set_selection({c.id})
    panel.show_tab("effects")
    st = panel.pages["effects"].stack
    st.add("color.exposure")
    st.add("transition.dissolve")
    assert [e.type for e in clip(s, c.id).effects] == ["color.exposure"], "a transition is not a clip effect"
    st._cards[0].editor.rows["stops"]._edited(0, 2.0, True)
    st._edit("Duplicate", lambda f: f + edits.fresh(f))
    st._cards[1].editor.rows["stops"]._edited(0, 1.0, True)
    st.move(1, 0)
    assert [e.params["stops"] for e in clip(s, c.id).effects] == [1.0, 2.0]
    assert [x.editor.rows["stops"].field.value() for x in st._cards] == [1.0, 2.0]
    cards = list(st._cards)
    st.set_enabled(0, False)
    assert st._cards == cards and not st._cards[0].switch.value(), "switching off does not rebuild the list"
    copy_effects(st.effects())
    assert len(copied_effects()) == 2 and copied_effects(True) == ()
    b = media(s, 1)
    s.set_selection({b.id})
    st.paste()
    assert len(clip(s, b.id).effects) == 2 and clip(s, b.id).effects[0].id != clip(s, c.id).effects[0].id
    s.set_selection({b.id, c.id})
    st._cards[0].editor.rows["stops"]._edited(0, 3.0, True)
    assert clip(s, b.id).effects[0].params["stops"] == clip(s, c.id).effects[0].params["stops"] == 3.0
    st.remove(0)
    s.set_selection({c.id})
    st.remove(0)
    s.set_selection({b.id, c.id})
    assert not st._cards and st.empty.text().startswith("The selected clips")


def test_title_text_is_live(panel, s):
    s.set_selection({"title"})
    ed = panel.pages["title"].editor
    text = next(r for r in ed.rows.values() if r.parts[0][0].kind == "text")
    text.field.edit.setPlainText("Hello")
    pid = text.parts[0][0].id
    assert clip(s, "title").generator.params[pid] == "Hello"


def test_title_looks(panel, s, tmp_path, monkeypatch):
    monkeypatch.setenv("SPLICEWELL_CONFIG", str(tmp_path))
    s.set_selection({"title"})
    page = panel.pages["title"]
    get = lambda: clip(s, "title").generator.params  # noqa: E731
    page.editor.rows["text"]._edited(0, "Mine", True)
    page.apply_look("Big", {"text": "Theirs", "size": 170.0, "not_there": 1})
    assert get() == {"text": "Mine", "size": 170.0}, "a look keeps the words"
    presets.save("Saved", [clip(s, "title").generator], "title")
    page.apply_look("Small", {"size": 20.0})
    (_name, fx, _path), = presets.load_all("title")
    page.apply_look("Saved", fx[0].params)
    assert get()["size"] == 170.0


def test_transition_page(panel, s):
    s.set_selection({"tr"})
    page = panel.pages["transition"]
    get = lambda: s.timeline.video_tracks()[0].transitions[0]  # noqa: E731
    page._align("start", True)
    assert get().start == 24
    row(page, "Length")._edited(0, 4, True)
    assert (get().start, get().duration) == (24, 4)


def test_timeline_page(panel, s):
    page = panel.pages["timeline"]
    page._size("1080x1920", True)
    assert (s.timeline.width, s.timeline.height) == (1080, 1920)
    row(page, "Starts at")._edited(0, "10:00:00:00", True)
    assert s.timeline.start_timecode == "10:00:00:00"
    row(page, "Starts at")._edited(0, "soon", True)
    assert s.timeline.start_timecode == "10:00:00:00"
    row(page, "Volume")._edited(0, -3.0, True)
    assert s.timeline.master_gain_db == -3


def test_header(panel, s):
    c = media(s)
    s.set_selection({c.id})
    h = panel.header
    h.name.setText("Beach")
    h.name.setModified(True)
    s.set_selection({"title"})
    assert clip(s, c.id).name == "Beach" and clip(s, "title").name == "Words", "a typed name goes to the clip it was typed for"
    h.switch.toggle()
    assert not clip(s, "title").enabled


def test_locked_track(panel, s):
    c = media(s)
    s.edit_timeline("lock", lambda tl: replace_track(tl, replace(tl.tracks[0], locked=True)))
    s.set_selection({c.id})
    r = row(panel.pages["video"], "Opacity")
    assert not r.isEnabled() and "locked" in panel.header.info.text()
    s.undo()
    assert r.isEnabled()


def test_missing_file_and_empty_project(panel, s):
    c = media(s)
    s.apply("x", lambda p: replace(p, media=tuple(replace(m, path="/gone.mp4") for m in p.media)))
    s.set_selection({c.id})
    panel.show_tab("file")
    assert panel.pages["file"].missing.isVisible()
    from splicewell.model import Project

    s.open_project(Project())
    assert panel.tab == "timeline" and panel.header.name.text() == "No timeline"


def test_only_changes_refresh(panel, s, monkeypatch):
    """Playing back must not touch rows that are not animated."""
    from splicewell.ui.widgets import RowBase

    c = media(s)
    s.update_clip("x", c.id, lambda k: replace(k, opacity=Animated((Keyframe(0, 0.0), Keyframe(20, 1.0)))))
    s.set_selection({c.id})
    shown = []
    real = RowBase._show
    monkeypatch.setattr(RowBase, "_show", lambda self, st: (shown.append(self.label_text), real(self, st)))
    page = panel.pages["video"]
    for f in range(1, 11):
        s.set_playhead(f)
    from splicewell.ui.widgets import sync_for

    sync_for(s)._playhead()
    assert set(shown) <= {"Opacity"}
    assert row(page, "Opacity").field.value() == pytest.approx(0.5)


# ---------------------------------------------------------------- commands


def test_key_commands(panel, s):
    a = panel.services.actions
    c = media(s)
    s.set_selection({c.id})
    row(panel.pages["video"], "Opacity")._edited(0, 0.5, True)
    s.set_playhead(5)
    trigger(a, "key.toggle")
    s.set_playhead(15)
    trigger(a, "key.toggle")
    assert [k.frame for k in clip(s, c.id).opacity.keys] == [5, 15]
    trigger(a, "key.previous")
    assert s.playhead == 5
    trigger(a, "key.toggle")
    trigger(a, "key.next")
    assert s.playhead == 15 and evaluate(clip(s, c.id).opacity, 0) == 0.5


def test_attribute_commands(panel, s):
    a = panel.services.actions
    src, dst = media(s), media(s, 1)
    s.update_clip("x", src.id, lambda k: replace(k, opacity=0.3, transform=replace(k.transform, x=9.0, crop_left=0.2)))
    s.set_selection({src.id})
    trigger(a, "clip.copy_attributes")
    s.set_selection({dst.id})
    cmds = panel.commands
    assert {"opacity", "transform", "crop"} <= cmds.available()
    cmds.paste_attributes({"transform"})
    assert clip(s, dst.id).transform.x == 9 and clip(s, dst.id).opacity == 1 and clip(s, dst.id).transform.crop_left == 0
    trigger(a, "clip.reset_transform")
    assert clip(s, dst.id).transform == dst.transform




def test_sound_effects_on_a_clip(panel, s):
    sound = s.timeline.audio_tracks()[0].clips[1]
    s.set_selection({sound.id})
    st = panel.pages["audio"].stack
    st.add("audio.eq")
    eid = clip(s, sound.id).effects[0].id
    st.open_window(eid)
    w = st._windows[eid]
    w.set_params("x", {"b2_gain": 3.0})
    assert clip(s, sound.id).effects[0].params["b2_gain"] == 3.0 and sound.name in w.where.text()
    st.remove(0)
    assert not st._windows, "the window closes with its effect"


def test_transition_looks_fit_the_track(panel, s):
    a1 = s.timeline.audio_tracks()[0]
    x = Transition("ta", "audio.crossfade", a1.clips[0].id, a1.clips[1].id, 20, 8)
    s.edit_timeline("x", lambda tl: replace_track(tl, replace(a1, transitions=(x,))))
    s.set_selection({"ta"})
    looks = panel.pages["transition"].type._choices
    assert all(k.startswith("audio.") for k, _l in looks) and looks
    s.set_selection({"tr"})
    looks = panel.pages["transition"].type._choices
    assert not any(k.startswith("audio.") for k, _l in looks) and looks


def test_reading_colours_another_way(panel, s):
    from splicewell.media import tags

    c = media(s)
    s.set_selection({c.id})
    panel.show_tab("file")
    page = panel.pages["file"]
    item = lambda: s.project.media_item(c.media_id)  # noqa: E731
    page._read_as("matrix", "bt709")
    page._read_as("range", "full")
    assert tags.choices(item()) == {"matrix": "bt709", "range": "full"} and page.reading["range"][1].value() == "full"
    page._read_as("range", "")
    assert tags.choices(item()) == {"matrix": "bt709"}
    page.colour.reset_requested.emit()
    assert tags.META not in item().meta and page.reading["matrix"][1].value() == ""


def test_changing_the_selection_drops_what_was_being_typed(panel, s):
    a, b = media(s), media(s, 1)
    s.set_selection({a.id})
    r = row(panel.pages["video"], "Position")
    r.fields[0].begin_edit("77")
    s.set_selection({b.id})
    assert r.fields[0]._edit is None and clip(s, a.id).transform.x == clip(s, b.id).transform.x == 0
    s.set_selection({"title"})
    text = panel.pages["title"].editor.rows["text"].field
    text.edit.setFocus()
    text.edit.insertPlainText("x")
    s.edit_timeline("x", lambda tl: replace_track(tl, replace(tl.tracks[0], clips=(*tl.tracks[0].clips, Clip(
        "t2", "title", "T", 60, 10, generator=E("title.text", {"text": "Other"}, id="g9"))))))
    s.set_selection({"t2"})
    assert text.value() == "Other"


def test_dragging_a_card_to_another_place(panel, s):
    from PySide6.QtCore import QPoint

    c = media(s)
    s.set_selection({c.id})
    panel.show_tab("effects")
    st = panel.pages["effects"].stack
    for t in ("color.exposure", "blur.gaussian"):
        st.add(t)
    st.layout().activate()
    end = st.mapToGlobal(QPoint(50, st._cards[1].geometry().bottom() + 5))
    st._cards[0].header.drag_moved.emit(end)
    assert st._mark == 2 and st._line.isVisible()
    st._cards[0].header.drag_done.emit(end)
    assert [e.type for e in clip(s, c.id).effects] == ["blur.gaussian", "color.exposure"] and not st._line.isVisible()


def test_a_still_has_a_length_but_no_speed(panel, s):
    c = media(s, 1)
    s.apply("x", lambda p: replace(p, media=tuple(replace(m, kind="image") for m in p.media)))
    s.set_selection({c.id})
    sec = panel.pages["video"].speed
    assert sec.length.isVisible() and not sec.speed.isVisible() and not sec.reverse.isVisible()
    sec.length._edited(0, 100, True)
    assert (clip(s, c.id).duration, clip(s, c.id).speed) == (100, 1.0)


def test_adding_an_effect_opens_its_settings(s, panel):
    from splicewell.ui.effects_browser.apply import apply_effect

    s.set_selection({"solid"})
    panel.show_tab("video")
    assert apply_effect(s, "color.exposure")
    c = s.selected_clips()
    assert len(c) == 1 and c[0].effects and panel.tab == "effects"
    panel.show_tab("video")
    s.undo()
    assert panel.tab == "video", "taking one away leaves the page alone"
    panel.show_tab("video")
    s.update_clip("Move", c[0].id, lambda x: replace(x, opacity=0.5))
    assert panel.tab == "video"


def test_a_screen_colour_is_picked_from_the_picture_before_the_key(s, panel, monkeypatch):
    from splicewell.ui.widgets import color as widget

    c = media(s)
    s.set_selection({c.id})
    s.update_clip("Key", c.id, lambda x: replace(x, effects=(E("key.chroma", id="k"),)))
    panel.show_tab("effects")
    said = []
    s.source_colors.connect(said.append)
    field = next(f for f in panel.findChildren(widget.ColorField) if f.isVisible())
    field.open()
    pickers = []
    monkeypatch.setattr(widget, "_Picking", lambda parent: pickers.append(widget_stub(parent)) or pickers[-1])
    field.picker.start_pick()
    assert said == [True]
    pickers[0].picked.emit((0.1, 0.7, 0.2))
    assert said == [True, False] and next(iter(media(s).effects[0].params.values()))[:3] == pytest.approx((0.1, 0.7, 0.2))


def widget_stub(parent):
    from PySide6.QtCore import QObject, Signal

    class Picking(QObject):
        picked = Signal(object)

    return Picking(parent)
