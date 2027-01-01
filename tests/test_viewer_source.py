"""The source viewer: opening, marks, keys that follow the focus, and placing on the timeline."""

import json
from dataclasses import replace
from fractions import Fraction

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QHBoxLayout, QLineEdit, QWidget

from helpers import make_clip, project_with, read_number
from splicewell.media.probe import probe
from splicewell.ui.services import Services
from splicewell.ui.session import EditorSession
from splicewell.ui.viewer import program, source


@pytest.fixture
def ui(qtbot, clips, tmp_path):
    p, _ = project_with([clips["a"], clips["b"]])
    s = EditorSession(p)
    sv = Services()
    sv.attach(s)
    root = QWidget()
    lay = QHBoxLayout(root)
    w, v = source.create(s, sv), program.create(s, sv)
    lay.addWidget(w)
    lay.addWidget(v)
    root.addActions([c.action for c in sv.actions.commands.values()])
    qtbot.addWidget(root)
    root.resize(1100, 500)
    root.show()
    root.activateWindow()
    yield s, sv, w, v
    sv.close()


def test_opens_and_seeks(ui, qtbot):
    s, sv, w, _v = ui
    b = s.project.media[1]
    s.preview_media_requested.emit(b.id)
    assert w.player.duration == 48 and w.title.text() == b.name
    w.bar.moved.emit(20)
    qtbot.waitUntil(lambda: w.player.last_frame_index == 20 and w.player._asked is None, timeout=5000)
    assert read_number(w.player.last_frame[..., :3]) == 1020
    s.preview_media_requested.emit(s.project.media[0].id)
    assert w.player.position == 0
    s.preview_media_requested.emit(b.id)
    assert w.player.position == 20, "each clip remembers where it was"


def test_marks_go_to_the_media_item(ui):
    s, _sv, w, _v = ui
    m = s.project.media[0]
    w.open(m.id)
    w.player.seek(10)
    QTest.keyClick(w.view, Qt.Key_I)
    w.player.seek(19)
    QTest.keyClick(w.view, Qt.Key_O)
    it = s.project.media_item(m.id)
    assert (it.mark_in, it.mark_out) == (Fraction(10, 24), Fraction(20, 24))
    assert w.length.text() == "00:00:00:10"
    assert w.player.position == 19
    s.undo()
    assert s.project.media_item(m.id).mark_out is None
    s.redo()
    w.player.seek(30)
    w.mark_in()  # past the old out point, which then means nothing
    assert s.project.media_item(m.id).mark_out is None


def test_keys_act_on_the_viewer_with_focus(ui, qtbot):
    s, sv, w, v = ui
    w.open(s.project.media[0].id)
    w.view.setFocus()
    qtbot.waitUntil(lambda: sv.source_focused, timeout=2000)
    sv.actions.trigger("playback.forward_one")
    assert w.player.position == 1 and s.playhead == 0
    v.view.setFocus()
    assert not sv.source_focused
    sv.actions.trigger("playback.forward_one")
    assert w.player.position == 1 and s.playhead == 1


def test_only_one_viewer_plays(ui):
    s, sv, w, _v = ui
    w.open(s.project.media[0].id)
    w.player.play()
    sv.player.play()
    assert sv.player.playing and not w.player.playing
    w.player.play()
    assert w.player.playing and not sv.player.playing


def test_place_uses_the_marked_part(ui):
    s, _sv, w, _v = ui
    m = s.project.media[1]
    w.open(m.id)
    w.player.seek(6)
    w.mark_in()
    w.player.seek(11)
    w.mark_out()
    s.set_playhead(10)
    w.place("insert")
    v = s.timeline.tracks[0]
    new = next(c for c in v.clips if c.start == 10)
    assert (new.duration, new.source_in, new.media_id) == (6, Fraction(6, 24), m.id)
    assert s.playhead == 16 and s.timeline.duration == 54
    w.place("append")
    assert s.timeline.tracks[0].clips[-1].start == 54


def test_drag_says_which_part(ui):
    s, _sv, w, _v = ui
    m = s.project.media[0]
    w.open(m.id)
    d = w.drag_data("audio")
    assert json.loads(bytes(d.data(source.MEDIA_MIME)).decode()) == [m.id]
    assert bytes(d.data(source.PARTS_MIME)) == b"audio"
    assert not w.drag_data().hasFormat(source.PARTS_MIME)


def test_scrub_bar_drags_marks_in_one_step(ui):
    s, _sv, w, _v = ui
    m = s.project.media[0]
    w.open(m.id)
    w.mark_in(12)
    y = w.bar.height() // 2
    from PySide6.QtCore import QPoint

    QTest.mousePress(w.bar, Qt.LeftButton, Qt.NoModifier, QPoint(round(w.bar.x_of(12)), y))
    for f in (15, 18, 24):
        QTest.mouseMove(w.bar, QPoint(round(w.bar.x_of(f + 0.5)), y))
    QTest.mouseRelease(w.bar, Qt.LeftButton, Qt.NoModifier, QPoint(round(w.bar.x_of(24.5)), y))
    assert s.project.media_item(m.id).mark_in == Fraction(24, 24)
    s.undo()
    assert s.project.media_item(m.id).mark_in == Fraction(12, 24)


def test_sound_only_and_deleted_items(ui, qtbot, tmp_path):
    s, sv, w, _v = ui
    import av
    import numpy as np

    path = tmp_path / "tone.wav"
    with av.open(str(path), "w") as c:
        st = c.add_stream("pcm_s16le", rate=48000)
        st.layout = "mono"
        x = (np.sin(np.arange(48000) / 20) * 8000).astype(np.int16)[None]
        f = av.AudioFrame.from_ndarray(x, "s16", "mono")
        f.sample_rate = 48000
        c.mux(st.encode(f))
        c.mux(st.encode(None))
    item = probe(path)
    s.add_media([item])
    w.open(item.id)
    assert w.player.duration == 24
    qtbot.waitUntil(lambda: sv.waves.get(str(path)) is not None or sv.waves.get(item.path) is not None, timeout=5000)
    w.view.grab()
    assert w.view._wave is not None
    s.apply("Remove", lambda p: replace(p, media=p.media[:-1]))
    assert w.item is None and not w.play.isEnabled()


def test_typing_in_a_field_is_not_taken(ui):
    s, _sv, w, _v = ui
    w.open(s.project.media[0].id)
    e = QLineEdit(w)
    e.show()
    e.setFocus()
    QTest.keyClicks(e, "io")
    assert e.text() == "io" and w.item.mark_in is None


def test_odd_rate_marks_are_exact(tmp_path, ui):
    s, _sv, w, _v = ui
    item = probe(make_clip(tmp_path / "ntsc.mp4", 30, (160, 90), Fraction(30000, 1001), audio=False))
    s.add_media([item])
    w.open(item.id)
    assert w.player.duration == 30
    w.mark_in(7)
    w.mark_out(20)
    tl = w.player.timeline
    assert (tl.in_point, tl.out_point) == (7, 21)
    assert w.item.mark_in == Fraction(7 * 1001, 30000)


def test_dropping_the_sound_alone(ui, qtbot):
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QDragEnterEvent, QDropEvent

    from splicewell.ui.timeline import panel
    from splicewell.ui.timeline.canvas import TimelineCanvas

    s, sv, w, _v = ui
    t = panel.create(s, sv)
    qtbot.addWidget(t)
    t.resize(900, 300)
    t.show()
    w.open(s.project.media[0].id)
    c = t.findChild(TimelineCanvas)
    before = [len(x.clips) for x in s.timeline.tracks]
    data, at = w.drag_data("audio"), QPointF(c.width() - 60, c.height() - 60)
    c.dragEnterEvent(QDragEnterEvent(at.toPoint(), Qt.CopyAction, data, Qt.LeftButton, Qt.NoModifier))
    c.dropEvent(QDropEvent(at, Qt.CopyAction, data, Qt.LeftButton, Qt.NoModifier))
    kinds = {x.kind: len(x.clips) for x in s.timeline.tracks if x.clips}
    assert sum(len(x.clips) for x in s.timeline.tracks) == sum(before) + 1
    assert kinds["video"] == 2


def test_insert_in_the_middle_of_a_clip_goes_to_the_end_of_the_new_one(ui, qtbot):
    from splicewell.ui.timeline import panel

    s, sv, w, _v = ui
    qtbot.addWidget(panel.create(s, sv))
    m = s.project.media[1]
    s.preview_media_requested.emit(m.id)
    w.mark_in(6)
    w.mark_out(11)
    s.set_playhead(10)
    w.place("insert")
    assert s.playhead == 16
    assert {c.media_id for c in s.selected_clips()} == {m.id} and len(s.selected_clips()) == 2


def test_match_frame_opens_the_exact_frame(ui, qtbot):
    s, sv, w, _v = ui
    b = s.project.media[1]
    for n in (0, 7, 47):
        sv.show_source_time(b.id, Fraction(n) / w.player.timeline.fps if w.player.timeline else Fraction(n, 24))
        assert w.media_id == b.id and w.player.position == n
