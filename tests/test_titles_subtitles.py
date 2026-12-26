from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QTextCursor
from PySide6.QtTest import QTest

from splicewell.config import Settings
from splicewell.engine.cpu import CpuRenderer
from splicewell.engine.plan import plan_frame
from splicewell.model import new_project, ops
from splicewell.ui.actions import ActionRegistry
from splicewell.ui.session import EditorSession
from splicewell.ui.subtitles import edits
from splicewell.ui.subtitles.panel import create


def timeline(*cues, **kw):
    """A timeline with one subtitle track. Each cue is (start, end, text)."""
    tl = ops.add_track(new_project(**kw).timelines[0], "subtitle")
    tid = tl.tracks[-1].id
    for a, b, text in cues:
        tl, _ = edits.add_cue(tl, tid, a, text, b - a)
    return tl, tid


def cues(tl):
    return [(c.start, c.end, c.text) for c in edits.subtitle_tracks(tl)[0].clips]


def ids(tl):
    return [c.id for c in edits.subtitle_tracks(tl)[0].clips]


def test_reading_speed():
    tl, _ = timeline((0, 24, "x" * 30), (24, 72, "Fine to read"), (72, 120, "a" * 44))
    a, b, c = (edits.reading(x, tl.fps) for x in edits.subtitle_tracks(tl)[0].clips)
    assert a.speed == 30 and a.level == 2 and "too fast" in a.why
    assert b.level == 0 and not b.why
    assert c.level == 2 or "44" in c.why
    assert edits.reading(replace(edits.subtitle_tracks(tl)[0].clips[1], text="<i>Fine</i>"), tl.fps).longest == 4


def test_split_in_the_middle_at_a_time_and_at_a_letter():
    tl, _ = timeline((0, 48, "First part, then the rest"))
    i = ids(tl)[0]
    assert [t for *_x, t in cues(edits.split_cue(tl, i))] == ["First part,", "then the rest"]
    new = cues(edits.split_cue(tl, i, frame=10))
    assert [(a, b) for a, b, _ in new] == [(0, 10), (10, 48)] and " ".join(t for *_x, t in new) == "First part, then the rest"
    at = cues(edits.split_cue(tl, i, at=5))
    assert [t for *_x, t in at] == ["First", "part, then the rest"] and at[0][1] == round(48 * 5 / 25)
    one, _ = timeline((0, 48, "Word"))
    assert edits.split_cue(one, ids(one)[0]) is one
    assert [t for *_x, t in cues(edits.split_cue(one, ids(one)[0], frame=20))] == ["Word", "Word"]


def test_merge():
    tl, _ = timeline((0, 20, "One"), (30, 50, "two"), (50, 90, "three"))
    a, b, c = ids(tl)
    assert cues(edits.merge_cues(tl, [a, b])) == [(0, 50, "One two"), (50, 90, "three")]
    assert cues(edits.merge_cues(tl, [a, c])) == [(0, 90, "One two three")]
    assert edits.merge_cues(tl, [a]) is tl
    long, _ = timeline((0, 20, "a" * 20 + " " + "b" * 10), (20, 40, "c" * 25))
    assert cues(edits.merge_cues(long, ids(long)))[0][2].count("\n") == 1


def test_times_stop_at_the_neighbours():
    tl, _ = timeline((0, 20, "a"), (30, 50, "b"), (60, 80, "c"))
    b = ids(tl)[1]
    assert cues(edits.set_times(tl, b, start=10))[1][:2] == (20, 50)
    assert cues(edits.set_times(tl, b, end=999))[1][:2] == (30, 60)
    assert cues(edits.set_times(tl, b, end=5))[1][:2] == (30, 31)
    assert cues(edits.set_times(tl, b, start=55))[1][:2] == (55, 60)
    assert edits.set_times(tl, b, start=30) is tl


def test_shift():
    tl, tid = timeline((10, 20, "a"), (30, 50, "b"))
    assert [x[0] for x in cues(edits.shift(tl, tid, 5))] == [15, 35]
    assert [x[0] for x in cues(edits.shift(tl, tid, -100))] == [0, 20]
    assert [x[0] for x in cues(edits.shift(tl, tid, -100, after=25))] == [10, 20]
    locked = ops.set_track(tl, tid, locked=True)
    assert edits.shift(locked, tid, 5) is locked and edits.set_text(locked, ids(locked)[0], "x") is locked


def test_add_finds_room():
    tl, tid = timeline((0, 20, "a"), (30, 50, "b"))
    new, i = edits.add_cue(tl, tid, 5)
    assert new.find_clip(i)[1].start == 20 and new.find_clip(i)[1].end == 30
    new2, i2 = edits.add_cue(new, tid, 5)
    assert new2.find_clip(i2)[1].start == 50


# ---------------------------------------------------------------- on the picture


class NoMedia:
    def picture(self, *_a, **_k):
        return None


def picture(tl, frame, w=480, h=270):
    p = replace(new_project(), timelines=(tl,))
    return CpuRenderer(NoMedia()).render(plan_frame(p, tl.id, frame), w, h)


def test_burn_in(qapp):
    tl, tid = timeline((10, 20, "Hello there"))
    assert not picture(tl, 5)[..., :3].any()
    on = picture(tl, 10)
    ys = np.nonzero(on[..., :3].max((1, 2)) > 0.8)[0]
    assert ys.min() > 270 * 0.8 and ys.max() < 270 * 0.95
    assert not picture(edits.set_meta(tl, tid, burn_in=False), 10)[..., :3].any()
    assert not picture(ops.set_track(tl, tid, muted=True), 10)[..., :3].any()
    top = picture(edits.set_meta(tl, tid, style={"place": "top", "gone": 1}), 10)
    assert np.nonzero(top[..., :3].max((1, 2)) > 0.8)[0].max() < 270 * 0.2


def test_two_speakers_do_not_overprint(qapp):
    tl, _ = timeline((0, 20, "First speaker"))
    tl = ops.add_track(tl, "subtitle")
    tl, _i = edits.add_cue(tl, tl.tracks[-1].id, 0, "Second speaker", 20)
    p = replace(new_project(), timelines=(tl,))
    items = plan_frame(p, tl.id, 5).items
    assert len(items) == 1 and items[0].generator.params["text"] == "First speaker\nSecond speaker"


def test_subtitles_draw_over_everything(qapp):
    from splicewell.model.types import Clip, EffectInstance

    tl, _ = timeline((0, 20, "Hello there"))
    solid = Clip("s", "generator", "Solid", 0, 20, generator=EffectInstance("generator.solid", {"color": (0.0, 0.0, 1.0, 1.0)}))
    tl = ops.overwrite(tl, {tl.video_tracks()[-1].id: [solid]}, 0)
    a = picture(tl, 5)
    assert a[0, 0, 2] == 1 and (a[..., 0] > 0.9).any()


# ---------------------------------------------------------------- the panel


class Services:
    def __init__(self, path):
        self.settings, self.actions = Settings(path), ActionRegistry()


@pytest.fixture
def panel(qtbot, tmp_path):
    tl, _ = timeline((0, 24, "Hello there"), (24, 72, "How are you today?"), (80, 120, "Well, thanks"))
    s = EditorSession(replace(new_project(), timelines=(tl,)))
    s.said = []
    s.status.connect(s.said.append)
    w = create(s, Services(tmp_path / "s.json"))
    qtbot.addWidget(w)
    w.resize(400, 700)
    w.show()
    return w


def test_empty_state_and_first_subtitle(qtbot, tmp_path):
    s = EditorSession()
    w = create(s, Services(tmp_path / "s.json"))
    qtbot.addWidget(w)
    assert w.stack.currentIndex() == 0
    w.first_new.click()
    assert w.stack.currentIndex() == 1 and len(cues(s.timeline)) == 1
    s.undo()  # track and subtitle in one step
    assert w.stack.currentIndex() == 0 and not edits.subtitle_tracks(s.timeline)


def test_selection_goes_both_ways(panel):
    s = panel.session
    panel.table.selectRow(1)
    assert s.selection == {ids(s.timeline)[1]} and panel.words.toPlainText() == "How are you today?"
    s.set_selection({ids(s.timeline)[2]})
    assert [c.text for c in panel.chosen()] == ["Well, thanks"] and panel.words.toPlainText() == "Well, thanks"
    s.set_selection(())
    assert not panel.chosen() and panel.words.isReadOnly()
    s.set_playhead(30)
    assert panel.table.now == 1


def test_typing_is_one_undo_step(panel):
    s = panel.session
    panel.table.selectRow(0)
    panel.words.moveCursor(QTextCursor.End)
    QTest.keyClicks(panel.words, " friend")
    assert cues(s.timeline)[0][2] == "Hello there friend"
    assert s.timeline.find_clip(ids(s.timeline)[0])[1].name == "Hello there friend"
    s.undo()
    assert cues(s.timeline)[0][2] == "Hello there" and panel.words.toPlainText() == "Hello there"


def test_edit_times_in_the_list(panel, qtbot):
    m = panel.model
    assert m.data(m.index(1, 0)) == "01:00:01:00"
    assert m.setData(m.index(1, 1), "01:00:02:12")
    qtbot.waitUntil(lambda: cues(panel.session.timeline)[1][1] == 60)
    assert not m.setData(m.index(1, 1), "what")


def test_split_merge_delete_shift(panel):
    s = panel.session
    panel.table.selectRow(1)
    c = panel.words.textCursor()
    c.setPosition(3)
    panel.words.setTextCursor(c)
    panel.split()
    assert [x[2] for x in cues(s.timeline)] == ["Hello there", "How", "are you today?", "Well, thanks"]
    s.set_selection(set(ids(s.timeline)[1:3]))
    panel.merge()
    assert cues(s.timeline)[1] == (24, 72, "How are you today?")
    panel.shift(12)
    assert [x[0] for x in cues(s.timeline)] == [12, 36, 92] and "+0.50" in s.said[-1]
    s.set_selection({ids(s.timeline)[0]})
    QTest.keyClick(panel.table, Qt.Key_Delete)
    assert len(cues(s.timeline)) == 2 and s.selection == {ids(s.timeline)[0]}


def test_style_and_burn_in(panel):
    s = panel.session
    t = edits.subtitle_tracks(s.timeline)[0]
    panel.burn.edited.emit(False, True)
    assert s.timeline.track(t.id).meta["burn_in"] is False
    row = next(r for r in panel.rows if r.parts[0][0].id == "look") if hasattr(panel.rows[0], "parts") else panel.rows[0]
    row.field.edited.emit("box", True)
    assert s.timeline.track(t.id).meta["style"] == {"look": "box"}
    panel.style_box.reset_requested.emit()
    assert "style" not in s.timeline.track(t.id).meta


def test_import_and_export(panel, tmp_path):
    s = panel.session
    f = tmp_path / "in.srt"
    f.write_text("1\n00:00:01,000 --> 00:00:02,500\nOne\n\n2\n00:00:03,000 --> 00:00:04,000\nTwo\nlines\n")
    assert panel.import_file(str(f))
    t = panel.track()
    assert [(c.start, c.end, c.text) for c in t.clips] == [(24, 60, "One"), (72, 96, "Two\nlines")]
    assert len(edits.subtitle_tracks(s.timeline)) == 2
    out = tmp_path / "out.vtt"
    assert panel.export_file(str(out))
    assert out.read_text().startswith("WEBVTT") and "00:00:03.000 --> 00:00:04.000\nTwo\nlines" in out.read_text()


def test_a_long_film(panel):
    s = panel.session
    tl, tid = timeline()
    from splicewell.model.types import Clip, replace_track

    many = tuple(Clip(f"{i:012x}", "subtitle", "x", i * 50, 45, text=f"Line number {i}") for i in range(3000))
    tl = replace_track(tl, replace(tl.track(tid), clips=many))
    s.open_project(replace(new_project(), timelines=(replace(tl, fps=Fraction(24)),)))
    s.set_playhead(50 * 2990)
    assert panel.table.now == 2990 and panel.model.rowCount() == 3000
