"""The timeline panel, driven with real mouse and key events, checked on the model they leave."""

from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction

import pytest
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication

from splicewell.model import AudioInfo, Clip, MediaItem, VideoInfo, new_id, new_project, ops
from splicewell.model.params import Animated
from splicewell.ui.session import EditorSession
from splicewell.ui.timeline import panel as timeline_panel
from splicewell.ui.timeline.canvas import EFFECT_MIME, MEDIA_MIME, RULER
from splicewell.ui.timeline.hits import fade_handle_x
from splicewell.ui.timeline.paint import line_y, name_height

L, NONE = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
SHIFT, CTRL, ALT = Qt.KeyboardModifier.ShiftModifier, Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.AltModifier


class FakeServices:
    """Enough for the panel, with no decoding threads."""

    def __init__(self):
        from splicewell.ui.actions import ActionRegistry

        self.actions = ActionRegistry()


def item(mid, seconds=10, fps=Fraction(24), size=(1920, 1080), sound=True):
    return MediaItem(mid, f"{mid}.mp4", f"/nowhere/{mid}.mp4", "video", Fraction(seconds), VideoInfo(*size, fps),
                     AudioInfo(48000, 2) if sound else None)


def project(cuts=((48, 24), (48, 48), (48, 24))):
    """V1 and A1 with linked clips laid end to end: (length, frames of head handle)."""
    items = tuple(item(f"m{i}") for i in range(len(cuts)))
    p = replace(new_project(), media=items)
    tl, at = p.timelines[0], 0
    v1, a1 = tl.video_tracks()[0], tl.audio_tracks()[0]
    for m, (n, head) in zip(items, cuts, strict=True):
        v, a = ops.media_clips(m, tl, at, Fraction(head, 24), Fraction(head + n, 24))
        tl = ops.overwrite(tl, {v1.id: [v], a1.id: [a]}, at)
        at += n
    return p.with_timeline(tl)


class Driver:
    def __init__(self, qtbot, p=None, services=None):
        self.s = EditorSession(p or project())
        self.sv = services or FakeServices()
        self.w = timeline_panel.create(self.s, self.sv)
        self.w.ctrl.match_first = None
        qtbot.addWidget(self.w)
        self.w.resize(1200, 460)
        self.w.show()
        QApplication.processEvents()
        self.c, self.v = self.w.canvas, self.w.view
        self.v.ppf, self.v.x = 5.0, 0.0
        self.v.changed.emit()
        self.s.set_playhead(400)
        self.v.set_x(0)

    @property
    def tl(self):
        return self.s.timeline

    def clips(self, kind="video", i=0):
        return [t for t in self.tl.tracks if t.kind == kind][i].clips

    def spans(self, kind="video", i=0):
        return [(c.start, c.end) for c in self.clips(kind, i)]

    def at(self, frame, kind="video", i=0, y=None) -> QPointF:
        """A point over ``frame`` on a track, by default low in the clip, clear of handles."""
        row = self.v.row_of([t for t in self.tl.tracks if t.kind == kind][i].id)
        return QPointF(self.v.fx(frame), RULER + self.v.ry(row) + (row.h - 6 if y is None else y))

    def ruler(self, frame, y=20) -> QPointF:
        return QPointF(self.v.fx(frame), y)

    def mouse(self, kind, pos, mods=NONE, button=L):
        t = {"press": QMouseEvent.Type.MouseButtonPress, "move": QMouseEvent.Type.MouseMove, "release": QMouseEvent.Type.MouseButtonRelease,
             "double": QMouseEvent.Type.MouseButtonDblClick}[kind]
        held = button if kind != "release" else Qt.MouseButton.NoButton
        e = QMouseEvent(t, pos, self.c.mapToGlobal(pos), button if kind != "move" else Qt.MouseButton.NoButton, held, mods)
        QApplication.sendEvent(self.c, e)

    def drag(self, a, b, mods=NONE, button=L, release=True, steps=4):
        self.mouse("press", a, mods, button)
        for i in range(1, steps + 1):
            self.mouse("move", a + (b - a) * i / steps, mods, button)
        if release:
            self.mouse("release", b, mods, button)

    def click(self, pos, mods=NONE):
        self.mouse("press", pos, mods)
        self.mouse("release", pos, mods)

    def do(self, command):
        self.sv.actions.refresh()
        self.sv.actions.trigger(command)

    def undo_depth(self):
        return len(self.s._undo)


@pytest.fixture
def d(qtbot):
    return Driver(qtbot)


def test_move_is_one_undo_step_and_keeps_sound_in_sync(d):
    before = d.s.project
    d.drag(d.at(110), d.at(130))
    assert d.spans() == [(0, 48), (48, 96), (116, 164)] == d.spans("audio")
    assert d.undo_depth() == 1
    d.s.undo()
    assert d.s.project is before


def test_nothing_changes_until_release_and_escape_cancels(d, qtbot):
    before = d.s.project
    d.drag(d.at(110), d.at(150), release=False)
    assert d.s.project is before
    assert d.c.tl is not d.tl, "the drag shows a preview"
    qtbot.keyClick(d.c, Qt.Key.Key_Escape)
    d.mouse("release", d.at(150))
    assert d.s.project is before and d.undo_depth() == 0


def test_move_snaps_to_clip_edges_and_n_switches_it_off(d):
    d.drag(d.at(110), d.at(130))  # leaves a gap at 96..116
    d.drag(d.at(130), d.at(111))  # one frame from touching
    assert d.spans()[2] == (96, 144)
    d.s.undo()
    d.do("timeline.snap")
    d.drag(d.at(130), d.at(111))
    assert d.spans()[2] == (97, 145)


def test_drag_to_another_track_and_past_the_last_adds_one(d):
    d.drag(d.at(110), d.at(110, i=1))
    assert d.spans(i=1) == [(96, 144)] and len(d.spans()) == 2
    assert d.spans("audio") == [(0, 48), (48, 96), (96, 144)], "linked sound stays on its track"
    top = QPointF(d.v.fx(110), RULER + d.v.top() - d.v.y - 12)
    d.drag(d.at(110, i=1), top)
    assert len(d.tl.video_tracks()) == 3 and d.spans(i=2) == [(96, 144)]


def test_alt_drag_duplicates(d):
    d.drag(d.at(20), d.at(20 + 200), ALT)
    assert d.spans() == [(0, 48), (48, 96), (96, 144), (200, 248)]
    assert {c.start for c in d.s.selected_clips()} == {200}
    assert d.undo_depth() == 1


def test_ctrl_drag_inserts(d):
    d.drag(d.at(110), d.at(61), CTRL)  # the third clip goes in at the first cut, near frame 48
    assert d.spans() == [(0, 48), (48, 96), (96, 144)] == d.spans("audio")
    assert [c.name for c in d.clips()] == ["m0.mp4", "m2.mp4", "m1.mp4"]


def test_trim_stops_at_the_end_of_the_footage(d):
    d.drag(d.at(143.2), d.at(700))  # 240 frames of source, 24 used before the in point
    assert d.spans()[2] == (96, 96 + 240 - 24) == d.spans("audio")[2]
    d.drag(d.at(0.6), d.at(12.4))
    assert d.spans()[0] == (12, 48)
    assert d.clips()[0].source_in == Fraction(36, 24)


def test_trim_tool_ripples_rolls_slips_and_slides(d):
    d.do("tool.trim")
    d.drag(d.at(47), d.at(37))  # out edge of the first clip
    assert d.spans() == [(0, 38), (38, 86), (86, 134)] == d.spans("audio")
    d.s.undo()
    d.drag(d.at(48.2), d.at(58.2))
    assert d.spans() == [(0, 58), (58, 96), (96, 144)] == d.spans("audio")
    d.s.undo()
    d.drag(d.at(70), d.at(60))
    assert d.spans()[1] == (48, 96) and d.clips()[1].source_in == Fraction(58, 24)
    d.s.undo()
    d.drag(d.at(70, y=6), d.at(76, y=6))
    assert d.spans() == [(0, 54), (54, 102), (102, 144)]
    d.s.undo()
    assert d.undo_depth() == 0


def test_slip_stops_at_the_start_of_the_source(d):
    d.do("tool.trim")
    d.drag(d.at(70), d.at(170))
    assert d.clips()[1].source_in == 0


def test_razor_cuts_the_linked_clips_and_shift_cuts_all(d):
    d.do("tool.razor")
    d.mouse("move", d.at(20))
    d.click(d.at(20))
    assert d.spans()[:2] == [(0, 20), (20, 48)] == d.spans("audio")[:2]
    tl = d.tl
    v2 = tl.video_tracks()[1]
    d.s.edit_timeline("x", lambda tl: ops.overwrite(tl, {v2.id: [Clip(new_id(), "title", "T", 60, 40)]}, 60))
    d.mouse("move", d.at(80))
    d.click(d.at(80), SHIFT)
    assert (60, 80) in d.spans(i=1) and (80, 96) in d.spans()


def test_rubber_band_and_modifier_selection(d):
    d.drag(QPointF(d.v.fx(170), d.at(0, i=1).y()), d.at(60, "audio"))
    assert {c.start for c in d.s.selected_clips()} == {48, 96}
    d.click(d.at(200))
    assert not d.s.selection
    d.click(d.at(20))
    assert len(d.s.selection) == 2, "the linked sound comes along"
    d.click(d.at(110), SHIFT)
    assert len(d.s.selection) == 6, "everything between"
    d.click(d.at(60), CTRL)
    assert {c.start for c in d.s.selected_clips()} == {0, 96}
    d.click(d.at(60), ALT)
    assert len(d.s.selection) == 1


def test_gap_can_be_clicked_and_closed(d, qtbot):
    d.drag(d.at(110), d.at(130))
    d.click(d.at(100))
    assert d.w.ctrl.gap[1:] == (96, 116)
    d.do("edit.ripple_delete")
    assert d.spans()[2] == (96, 144) and d.w.ctrl.gap is None


def test_fade_handles(d):
    c = d.clips("audio")[0]
    row = d.v.row_of(d.tl.audio_tracks()[0].id)
    x, _ = fade_handle_x(d.v, c, "audio")
    a = QPointF(x, d.at(0, "audio", y=name_height(row.h) + 6).y())
    d.drag(a, a + QPointF(12 * d.v.ppf, 0))
    assert d.clips("audio")[0].audio.fade_in == 12 and d.undo_depth() == 1
    assert d.clips()[0].fade_in == 0


def test_volume_line_drags_and_alt_click_keys_it(d, qtbot):
    row = d.v.row_of(d.tl.audio_tracks()[0].id)
    y = line_y(0.0, "audio", row.h)
    a = d.at(20, "audio", y=y)
    d.drag(a, a + QPointF(0, 6))
    g = d.clips("audio")[0].audio.gain_db
    assert -20 < g < -4 and d.undo_depth() == 1
    a = d.at(20, "audio", y=line_y(g, "audio", row.h))
    d.click(a, ALT)
    g2 = d.clips("audio")[0].audio.gain_db
    assert isinstance(g2, Animated) and g2.keys[0].frame == 20 and g2.keys[0].value == g
    d.click(a, ALT)
    assert d.clips("audio")[0].audio.gain_db == g, "Alt+click on the key takes it away"
    d.drag(a, a + QPointF(0, -20), release=False)
    assert d.clips("audio")[0].audio.gain_db != g, "level drags are heard at once"
    qtbot.keyClick(d.c, Qt.Key.Key_Escape)
    assert d.clips("audio")[0].audio.gain_db == g


def test_transition_add_and_drag_its_edge(d):
    d.s.set_playhead(50)
    d.do("clip.transition")
    tr = d.tl.video_tracks()[0].transitions[0]
    assert (tr.start, tr.duration) == (36, 24) and d.tl.audio_tracks()[0].transitions
    d.drag(d.at(tr.end + 0.2), d.at(tr.end + 6.2))
    tr = d.tl.video_tracks()[0].transitions[0]
    assert (tr.start, tr.end) == (30, 66)
    d.click(d.at(48))
    assert d.s.selection == {tr.id}
    d.do("edit.delete")
    assert not d.tl.video_tracks()[0].transitions and len(d.clips()) == 3


def test_scrub_markers_and_range_on_the_ruler(d, qtbot):
    d.drag(d.ruler(10), d.ruler(30.5))
    assert d.s.playhead == 30 and d.undo_depth() == 0
    d.do("mark.marker")
    d.s.set_playhead(80)
    d.drag(d.ruler(30, 26), d.ruler(41, 26))
    assert [m.frame for m in d.tl.markers] == [41] and d.undo_depth() == 2
    d.s.set_playhead(10)
    d.do("mark.in")
    d.s.set_playhead(99)
    d.do("mark.out")
    assert (d.tl.in_point, d.tl.out_point) == (10, 100)
    d.drag(d.ruler(100, 6), d.ruler(120, 6))
    assert d.tl.out_point == 120
    d.do("mark.clear")
    assert (d.tl.in_point, d.tl.out_point) == (None, None)


def test_keyboard_commands(d, qtbot):
    d.s.set_playhead(20)
    d.do("clip.split")
    assert d.spans()[:2] == [(0, 20), (20, 48)] == d.spans("audio")[:2]
    d.do("clip.trim_head")  # nothing: the playhead is on the cut
    d.s.set_playhead(60)
    d.do("clip.trim_head")
    assert d.spans() == [(0, 20), (20, 48), (48, 84), (84, 132)] == d.spans("audio")
    assert d.s.playhead == 48
    d.s.set_playhead(60)
    d.do("clip.trim_tail")
    assert d.spans()[2:] == [(48, 60), (60, 108)]
    d.do("timeline.next_edit")
    assert d.s.playhead == 108
    d.do("timeline.previous_edit")
    assert d.s.playhead == 60
    d.click(d.at(30))
    d.do("edit.ripple_delete")
    assert d.spans() == [(0, 20), (20, 32), (32, 80)] == d.spans("audio")
    d.do("edit.select_all")
    d.do("clip.enable")
    assert not any(c.enabled for c in d.clips())


def test_copy_paste_duplicate_nudge(d):
    d.click(d.at(110))
    d.do("edit.copy")
    d.s.set_playhead(200)
    d.do("edit.paste")
    assert d.spans()[-1] == (200, 248) == d.spans("audio")[-1] and d.s.playhead == 248
    d.do("clip.nudge_right_more")
    d.do("clip.nudge_right_more")
    assert d.spans()[-1] == (210, 258) and d.undo_depth() == 2, "nudges in a row are one step"
    d.do("edit.duplicate")
    assert d.spans()[-1] == (258, 306)


def test_locked_track_does_not_move(d):
    t = d.tl.video_tracks()[0]
    d.w.headers.press_part(t, "lock")
    d.drag(d.at(110), d.at(160))
    assert d.spans() == [(0, 48), (48, 96), (96, 144)]


def test_header_buttons_rename_and_height(d, qtbot):
    h, t = d.w.headers, d.tl.audio_tracks()[0]
    row = d.v.row_of(t.id)
    qtbot.mouseClick(h, L, NONE, h.parts(row)["name"].center())
    assert d.s.selection == {t.id}, "a click on the name shows the track in the inspector"
    for part, field in (("mute", "muted"), ("solo", "solo"), ("lock", "locked")):
        qtbot.mouseClick(h, L, NONE, h.parts(row)[part].center())
        assert getattr(d.tl.audio_tracks()[0], field)
    assert d.w.ctrl.target("audio").id != t.id, "a locked track takes no new clips"
    qtbot.mouseDClick(h, L, NONE, h.parts(row)["name"].center())
    h._editor.setText("Voice")
    qtbot.keyClick(h._editor, Qt.Key.Key_Return)
    assert d.tl.audio_tracks()[0].name == "Voice"
    n = d.undo_depth()
    y = int(d.v.ry(d.v.row_of(t.id))) + RULER + row.h
    qtbot.mousePress(h, L, NONE, QPoint(100, y))
    for dy in (5, 20, 40):
        qtbot.mouseMove(h, QPoint(100, y + dy))
    h._drag_to(QPointF(100, y + 40))
    qtbot.mouseRelease(h, L, NONE, QPoint(100, y + 40))
    assert d.tl.audio_tracks()[0].height == 96 and d.undo_depth() == n + 1


def test_wheel_zooms_at_the_pointer(d):
    x = 400.0
    f = d.v.xf(x)
    e = QWheelEvent(QPointF(x, 100), d.c.mapToGlobal(QPointF(x, 100)), QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton, CTRL,
                    Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(d.c, e)
    assert d.v.ppf > 5.5 and abs(d.v.xf(x) - f) < 0.5
    d.do("view.zoom_fit")
    assert d.v.fx(0) >= 0 and d.v.fx(d.tl.duration) <= d.v.width


def _drop(d, mime, pos, mods=NONE):
    enter = QDragEnterEvent(pos.toPoint(), Qt.DropAction.CopyAction, mime, L, mods)
    d.c.dragEnterEvent(enter)
    from PySide6.QtGui import QDragMoveEvent

    d.c.dragMoveEvent(QDragMoveEvent(pos.toPoint(), Qt.DropAction.CopyAction, mime, L, mods))
    d.c.grab()  # the ghost paints
    d.c.dropEvent(QDropEvent(pos, Qt.DropAction.CopyAction, mime, L, mods))


def test_drop_media_on_a_track_above_and_insert(d):
    mime = QMimeData()
    mime.setData(MEDIA_MIME, json.dumps(["m0"]).encode())
    _drop(d, mime, d.at(145))
    assert d.spans()[-1] == (144, 384) == d.spans("audio")[-1], "it snaps to the last clip"
    _drop(d, mime, QPointF(d.v.fx(49), RULER + 4) if d.v.top() - d.v.y > 8 else QPointF(d.v.fx(49), RULER + d.v.top() - d.v.y - 8))
    assert len(d.tl.video_tracks()) == 3 and d.spans(i=2)[0][0] == 48
    n = len(d.clips())
    _drop(d, mime, d.at(48), CTRL)
    assert len(d.clips()) == n + 1 and (48, 288) in d.spans()


def test_drop_effect_and_transition(d):
    for eid, frame in (("color.exposure", 20), ("transition.dissolve", 50)):
        mime = QMimeData()
        mime.setData(EFFECT_MIME, json.dumps({"type": eid}).encode())
        _drop(d, mime, d.at(frame))
    assert [e.type for e in d.clips()[0].effects] == ["color.exposure"]
    assert d.tl.video_tracks()[0].transitions[0].type == "transition.dissolve"
    mime = QMimeData()
    mime.setData(EFFECT_MIME, json.dumps({"type": "generator.solid", "name": "Red", "params": {"color": [1, 0, 0, 1]}}).encode())
    _drop(d, mime, d.at(300))
    c = d.clips()[-1]
    assert c.name == "Red" and c.kind == "generator" and c.generator.params["color"] == (1, 0, 0, 1)


def test_source_placement(d):
    d.s.preview_media_requested.emit("m1")
    d.s.set_playhead(48)
    d.do("timeline.insert")
    assert d.spans()[:3] == [(0, 48), (48, 288), (288, 336)] and d.s.playhead == 288
    d.do("timeline.append")
    assert d.spans()[-1] == (384, 624)


def test_track_drag_reorders(d, qtbot):
    d.do("timeline.add_video")
    ids = [t.id for t in d.tl.video_tracks()]
    d.w.ctrl.move_track(ids[0], 1)
    assert [t.id for t in d.tl.video_tracks()] == [ids[1], ids[0], ids[2]]


def test_empty_and_missing_timeline_paint(qtbot):
    d = Driver(qtbot, new_project())
    d.w.grab()
    d.do("view.zoom_fit")
    d.s.open_project(replace(new_project(), timelines=()))
    d.w.grab()
    d.sv.actions.refresh()


def test_files_from_the_desktop_are_accepted(d):
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile("/tmp/x.mp4")])
    got = []
    d.w.canvas.files_dropped.disconnect()
    d.w.canvas.files_dropped.connect(lambda p, w: got.append((p, w["frame"])))
    _drop(d, mime, d.at(145))
    assert got == [(["/tmp/x.mp4"], 144)]


def _key(d, key, mods=NONE):
    from PySide6.QtTest import QTest

    QApplication.processEvents()  # commands are switched on and off after each change
    QTest.keyClick(d.c, key, mods)


def test_real_keys_reach_the_commands(d):
    K = Qt.Key
    d.w.activateWindow()
    d.c.setFocus()
    QApplication.processEvents()
    d.s.set_playhead(20)
    _key(d, K.Key_B, CTRL)
    assert (20, 48) in d.spans()
    _key(d, K.Key_Down)
    assert d.s.playhead == 48
    _key(d, K.Key_T)
    assert d.s.tool == "trim"
    _key(d, K.Key_A)
    assert d.s.tool == "select"
    _key(d, K.Key_A, CTRL)
    assert len(d.s.selection) == 8
    _key(d, K.Key_Escape)
    d.click(d.at(110))
    _key(d, K.Key_Period)
    assert d.spans()[-1] == (97, 145)
    _key(d, K.Key_Backspace)
    assert len(d.clips()) == 3
    d.click(d.at(30))
    _key(d, K.Key_Delete)
    assert d.spans() == [(0, 20), (20, 68)]
    _key(d, K.Key_I)
    _key(d, K.Key_M)
    assert d.tl.in_point == 20 and d.tl.markers[0].frame == 20
    _key(d, K.Key_X, ALT)
    assert d.tl.in_point is None
    _key(d, K.Key_N)
    assert not d.s.snapping and not d.sv.actions["timeline.snap"].isChecked()


def test_every_command_runs_on_an_empty_and_a_full_timeline(d, monkeypatch):
    """No command raises, whatever is selected. Commands that open a dialog are tested below."""
    skip = {"clip.speed", "clip.compound", "clip.rename", "timeline.new", "timeline.settings"}
    ids = [i for i in d.sv.actions.commands if i not in skip]
    monkeypatch.setattr(d.w.commands, "edit_marker", lambda m: None)
    full = d.s.project
    for p in (full, new_project()):
        for select in (False, True):
            for i in ids:
                d.s.open_project(p)
                d.s.set_playhead(20)
                if select:
                    d.w.ctrl.select_all()
                d.do(i)
    d.w.grab()


def test_dialogs(qtbot):
    from splicewell.ui.timeline import dialogs as D

    p = project()
    tl = p.timelines[0]
    n = D.TimelineDialog(None, name="Second", like=tl)
    qtbot.addWidget(n)
    n._pick(next(i for i, s in enumerate(D.SIZES) if s[1:] == (1080, 1920)))
    n.rate.setCurrentIndex(3)
    n.drop.setChecked(True)
    n.start.setText("01:00:00;00")
    n.accept()
    out = n.result_timeline()
    assert (out.width, out.height, out.fps, out.drop_frame) == (1080, 1920, Fraction(30000, 1001), True)
    n = D.TimelineDialog(None, tl)
    qtbot.addWidget(n)
    assert not n.rate.isEnabled(), "clips sit on whole frames, so the rate is fixed"
    n.start.setText("nonsense")
    n.accept()
    assert n.result() == 0 and not n.problem.isHidden()

    s = D.SpeedDialog(tl.video_tracks()[0].clips[0], tl.fps)
    qtbot.addWidget(s)
    s.percent.setValue(200)
    assert s.length.text() == "00:00:01:00" and s.speed() == 2.0
    s.length.setText("00:00:04:00")
    s._from_length()
    s.reverse.setChecked(True)
    assert s.speed() == -0.5

    tall = item("tall", fps=Fraction(30), size=(1080, 1920))
    assert D.match_fields(tall, tl) == {"width": 1080, "height": 1920, "fps": Fraction(30), "drop_frame": False}
    assert D.match_fields(item("same"), tl) is None
    small = item("small", fps=Fraction(30), size=(tl.width // 2, tl.height // 2))
    assert D.match_fields(small, tl) == {"width": tl.width, "height": tl.height, "fps": Fraction(30), "drop_frame": False}
    turned = item("phone", fps=Fraction(30), size=(1080, 1920))
    turned = replace(turned, video=replace(turned.video, rotation=90))
    assert D.match_fields(turned, tl)["height"] == 1920, "the size in the library already counts the turn"


def test_speed_and_compound(d):
    d.click(d.at(20))
    d.w.ctrl.set_speed([d.clips()[0].id], 2.0, True)
    assert d.spans() == [(0, 24), (24, 72), (72, 120)] == d.spans("audio")
    d.w.ctrl.make_compound("Opening")
    c = d.clips()[0]
    assert c.kind == "compound" and len(d.s.project.timelines) == 2
    d.mouse("double", d.at(10))
    assert d.s.timeline_id == c.timeline_id and d.spans() == [(0, 24)]
    assert d.w.picker.count() == 2


def test_first_clip_can_set_the_timeline(qtbot):
    d = Driver(qtbot, replace(new_project(), media=(item("m0", fps=Fraction(30), size=(1080, 1920)),)))
    from splicewell.ui.timeline.dialogs import match_fields

    d.w.ctrl.match_first = lambda items: match_fields(items[0], d.tl)
    d.w.ctrl.insert_media(["m0"])
    assert (d.tl.width, d.tl.height, d.tl.fps) == (1080, 1920, 30) and d.spans() == [(0, 300)]
    assert d.undo_depth() == 1


def test_no_shortcut_is_taken_twice(qtbot, caplog):
    from splicewell.ui.main_window import MainWindow

    w = MainWindow()
    qtbot.addWidget(w)
    for pid in w.page_buttons:
        w.show_page(pid)
    ours = [r.getMessage() for r in caplog.records if "is already used by" in r.getMessage()]
    assert not [m for m in ours if any(x in m for x in ("clip.", "timeline.", "mark.", "tool.", "edit."))], ours
    w.close()


def test_source_edits_with_marks(d):
    d.s.preview_media_requested.emit("m1")
    d.s.edit_timeline("x", lambda tl: ops.set_range(tl, 48, 60))
    d.do("timeline.overwrite")
    assert (48, 60) in d.spans() and d.clips()[1].name == "m1.mp4" and len(d.clips()) == 4
    d.do("timeline.fit")
    c = next(c for c in d.clips() if c.start == 48)
    assert c.duration == 12 and c.speed == 20
    d.do("mark.clear")
    d.s.set_playhead(0)
    d.do("timeline.top")
    assert d.spans(i=1) == [(0, 240)]


def test_replace_match_extend_join_and_swap(d):
    d.do("tool.select")
    d.click(d.at(60))
    d.s.preview_media_requested.emit("m2")
    d.do("timeline.replace")
    assert d.clips()[1].media_id == "m2" and d.spans()[1] == (48, 96)
    d.do("clip.swap_right")
    assert [c.media_id for c in d.clips()] == ["m0", "m2", "m2"]
    d.s.set_playhead(20)
    got = []
    d.s.preview_media_requested.connect(got.append)
    d.do("timeline.match_frame")
    assert got == ["m0"]
    d.do("edit.select_none")
    d.do("clip.split")
    assert len(d.clips()) == 4
    d.do("clip.join")
    assert len(d.clips()) == 3
    d.s.set_playhead(150)
    d.click(d.at(110))
    d.do("clip.extend")
    assert d.spans()[-1] == (96, 150) == d.spans("audio")[-1]


def test_lost_sync_is_shown_and_repaired(d):
    d.do("timeline.linked")
    d.drag(d.at(110, "audio"), d.at(130, "audio"))
    late = d.w.painter.late
    assert list(late.values()) == [20]
    d.w.grab()
    d.do("clip.resync_move")
    assert d.spans("audio")[-1] == (96, 144) and not d.w.painter.late


def test_multicam_is_made_and_cut_with_number_keys(d):
    from splicewell.ui.timeline.multicam import MulticamDialog, place

    items = list(d.s.project.media)
    box = MulticamDialog(items, "Cameras")
    assert box.way() == "sound" and not box.ways["timecode"].isEnabled()
    d.s.set_playhead(200)
    place(d.w.ctrl, items, [Fraction(0), Fraction(1), Fraction(2)], "Cameras")
    c = d.clips()[-1]
    assert c.kind == "compound" and c.angle == 1 and c.start == 200
    d.w.activateWindow()
    d.c.setFocus()
    d.s.set_playhead(250)
    _key(d, Qt.Key.Key_2)
    assert [(c.start, c.angle) for c in d.clips()[-2:]] == [(200, 1), (250, 2)]
    _key(d, Qt.Key.Key_7)
    assert d.clips()[-1].angle == 2, "there are only three cameras"


def test_drop_a_timeline_and_one_part_only(d):
    from splicewell.model import new_timeline
    from splicewell.ui.timeline.canvas import PARTS_MIME

    inner = replace(new_timeline("Inner"), tracks=d.tl.tracks)
    d.s.apply("x", lambda p: p.with_timeline(inner))
    mime = QMimeData()
    mime.setData(MEDIA_MIME, json.dumps([inner.id]).encode())
    _drop(d, mime, d.at(160))
    assert d.clips()[-1].kind == "compound" and d.clips()[-1].duration == 144
    mime = QMimeData()
    mime.setData(MEDIA_MIME, json.dumps(["m0"]).encode())
    mime.setData(PARTS_MIME, b"audio")
    n = len(d.clips())
    _drop(d, mime, d.at(320))
    assert len(d.clips()) == n and d.clips("audio")[-1].media_id == "m0" and not d.clips("audio")[-1].link_id


def test_subtitle_is_edited_in_place(d, qtbot):
    from PySide6.QtWidgets import QLineEdit

    d.s.set_playhead(10)
    d.do("timeline.subtitle")
    d.mouse("double", d.at(20, "subtitle", y=40))
    ed = d.c.findChild(QLineEdit)
    ed.setText("First line / second line")
    qtbot.keyClick(ed, Qt.Key.Key_Return)
    assert d.clips("subtitle")[0].text == "First line\nsecond line"


@pytest.mark.parametrize("seed", range(4))
def test_random_drags_never_break_the_timeline(qtbot, seed):
    """Every tool, modifier and place, including off the edges. The timeline must stay valid and undo must return to the start."""
    import random

    r = random.Random(seed)
    d = Driver(qtbot, project(((48, 24), (30, 0), (90, 100), (12, 5), (60, 60))))
    v2 = d.tl.video_tracks()[1].id
    d.s.edit_timeline("x", lambda tl: ops.overwrite(tl, {v2: [Clip(new_id(), "title", "T", 30, 40), Clip(new_id(), "adjustment", "A", 90, 50)]}, 30))
    d.s.set_playhead(50)
    d.do("clip.transition")
    d.do("mark.marker")
    first, depth = d.s.project, d.undo_depth()
    tools = ("select", "select", "trim", "razor", "slip", "slide", "hand", "zoom")
    mods = (NONE, NONE, NONE, SHIFT, CTRL, ALT, CTRL | ALT)
    for step in range(60):
        d.s.set_tool(r.choice(tools))
        w, h = d.c.width(), d.c.height()
        a = QPointF(r.uniform(0, w), r.uniform(0, h))
        b = QPointF(a.x() + r.gauss(0, 120), a.y() + r.gauss(0, 60)) if r.random() < 0.85 else a
        d.mouse("move", a)
        d.drag(a, b, r.choice(mods), steps=3, release=r.random() < 0.95)
        d.c.cancel_gesture()
        if r.random() < 0.2:
            more = ("edit.undo", "edit.redo") if d.undo_depth() > depth else ()
            d.do(r.choice(("edit.ripple_delete", "clip.split", "clip.trim_head", "clip.transition", "edit.duplicate", "clip.nudge_left", *more)))
        problems = ops.validate(d.tl)
        assert not problems, (step, d.s.undo_label(), problems)
        if step % 10 == 0:
            d.w.grab()
    while d.undo_depth() > depth:
        d.s.undo()
    assert d.s.project == first


def test_modes_and_default_transition_are_remembered(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("SPLICEWELL_HOME", str(tmp_path))
    from splicewell.config import Settings

    sv = FakeServices()
    sv.settings = Settings()
    d = Driver(qtbot, services=sv)
    d.do("timeline.snap")
    d.s.set_playhead(50)
    d.do("clip.transition")
    tr = d.tl.video_tracks()[0].transitions[0]
    d.w.commands._set_length(tr, 12)
    d.w.commands._default_transition(d.tl.video_tracks()[0].transitions[0])
    sv2 = FakeServices()
    sv2.settings = sv.settings
    d = Driver(qtbot, services=sv2)
    assert not d.s.snapping and not sv2.actions["timeline.snap"].isChecked()
    d.s.set_playhead(50)
    d.do("clip.transition")
    assert d.tl.video_tracks()[0].transitions[0].duration == 12


def test_files_dropped_from_the_desktop_are_imported_and_placed(qtbot, clips):
    """The whole way through the real window, importer and probe."""
    from splicewell.ui.main_window import MainWindow

    s = EditorSession(new_project())
    w = MainWindow(s)
    qtbot.addWidget(w)
    w.show()
    w.show_page("edit")
    p = w.panel("timeline")
    p.ctrl.match_first = None
    d = Driver.__new__(Driver)
    d.c, d.v, d.s = p.canvas, p.view, s
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(clips[k])) for k in "ab"])
    _drop(d, mime, d.at(0) + QPointF(3, 0))
    qtbot.waitUntil(lambda: s.timeline.duration > 0, timeout=8000)
    assert d.spans() == [(0, 48), (48, 96)] == d.spans("audio")
    assert [m.name for m in s.project.media] == ["a.mp4", "b.mp4"]
    s.mark_saved("")
    w.close()


def test_music_dropped_with_pictures_goes_under_them(d):
    music = MediaItem("song", "song.wav", "/nowhere/song.wav", "audio", Fraction(60), None, AudioInfo(44100, 2))
    d.s.add_media([music])
    ids = ["song", "m0", "m1"]
    mime = QMimeData()
    mime.setData(MEDIA_MIME, json.dumps(ids).encode())
    before = d.spans()

    def drop(pos, mods=NONE):
        d.c.dragEnterEvent(QDragEnterEvent(pos.toPoint(), Qt.DropAction.CopyAction, mime, L, mods))
        d.c.dropEvent(QDropEvent(pos, Qt.DropAction.CopyAction, mime, L, mods))

    drop(d.at(200))
    assert d.spans()[len(before):] == [(200, 440), (440, 680)], "no gap where the music was"
    assert d.spans("audio", 0)[-2:] == [(200, 440), (440, 680)]
    assert d.spans("audio", 1) == [(200, 1640)]
    d.do("edit.undo")
    drop(d.at(0), CTRL)
    assert d.spans()[:3] == [(0, 240), (240, 480), (480, 528)], "later clips make room for the pictures, not for the music"
    assert d.spans("audio", 1) == [(0, 1440)]
    d.do("edit.undo")
    drop(d.at(200, "audio"))
    assert d.spans("audio", 0)[-1][1] == 200 + 1440 + 240 + 240, "on a sound track they still go one after another"


def test_music_gets_a_new_track_when_the_lower_ones_are_taken(d):
    music = MediaItem("song", "song.wav", "/nowhere/song.wav", "audio", Fraction(60), None, AudioInfo(44100, 2))
    d.s.add_media([music])
    vs, aus = d.tl.video_tracks(), d.tl.audio_tracks()
    d.w.ctrl.place([music], 0, "overwrite", None, aus[1])
    d.w.ctrl.place([d.s.project.media_item("m0"), music], 300, "overwrite", vs[0], aus[0])
    assert d.spans("audio", 1) == [(0, 1440)] and d.spans("audio", 2) == [(300, 1740)]


def test_first_clip_is_shown_whole(qtbot):
    p = replace(new_project(), media=(item("long", 600),))
    d = Driver(qtbot, p)
    d.w._fitted = True
    d.w.ctrl.place(p.media, 0, "overwrite", d.tl.video_tracks()[0], d.tl.audio_tracks()[0])
    qtbot.waitUntil(lambda: 0 < d.v.fx(d.tl.duration) <= d.v.width)


def test_a_clip_placed_on_a_hidden_row_scrolls_into_sight(d):
    for _ in range(8):
        d.w.ctrl.add_track("video")
    top = d.tl.video_tracks()[-1]
    d.v.scroll_y(d.v.bottom())
    c = Clip(new_id(), "generator", "x", 0, 50)
    d.s.edit_timeline("x", lambda tl: ops.overwrite(tl, {top.id: [c]}, 0))
    d.s.set_selection({c.id})
    r = d.v.row_of(top.id)
    assert d.v.y <= r.y and r.bottom <= d.v.y + d.v.height


def test_match_frame_prefers_the_selected_picture(d):
    v = d.tl.video_tracks()
    d.w.ctrl.place([d.s.project.media_item("m2")], 0, "overwrite", v[1], None)
    seen = []
    d.s.preview_media_requested.connect(seen.append)
    d.s.set_playhead(10)
    d.s.set_selection(())
    d.w.ctrl.match_frame()
    d.s.set_selection({d.clips()[0].id})
    d.w.ctrl.match_frame()
    assert seen == ["m2", "m0"]


def test_stepping_out_of_a_compound_clip_returns_to_the_same_place(d):
    d.s.set_selection({c.id for c in (d.clips()[1], d.clips("audio")[1])})
    d.w.ctrl.make_compound("Inner")
    outer = d.s.timeline_id
    d.s.set_playhead(60)
    d.w.ctrl.open_clip(d.clips()[1])
    assert d.tl.name == "Inner" and d.s.playhead == 0 and not d.w.back.isHidden()
    d.do("timeline.back")
    assert d.s.timeline_id == outer and d.s.playhead == 60 and d.w.back.isHidden()


def test_first_drop_starts_at_zero(qtbot):
    d = Driver(qtbot, replace(new_project(), media=(item("m"),)))
    mime = QMimeData()
    mime.setData(MEDIA_MIME, json.dumps(["m"]).encode())
    _drop(d, mime, d.at(90))
    assert d.spans() == [(0, 240)]
    QApplication.processEvents()  # the view fits the first clip
    d.s.set_playhead(0)
    _drop(d, mime, d.at(300))
    assert d.spans()[-1][0] > 250, "only the first one does"


def test_a_mixed_lot_suggests_its_most_used_format(qtbot, monkeypatch):
    lot = (item("wide", 6, Fraction(60), (3840, 2160)), item("a", 20, Fraction(30)), item("b", 10, Fraction(30)))
    d = Driver(qtbot, replace(new_project(), media=lot))
    monkeypatch.setattr(timeline_panel.MatchDialog, "exec", lambda _s: True)
    got = d.w._match_first(lot)
    assert (got["width"], got["height"], got["fps"]) == (1920, 1080, 30)


def test_shift_flips_snapping_during_a_drag(d):
    d.drag(d.at(110), d.at(130))  # leaves a gap at 96..116
    d.drag(d.at(130), d.at(111), SHIFT)  # one frame from touching
    assert d.spans()[2] == (97, 145)
    d.s.undo()
    d.do("timeline.snap")
    d.drag(d.at(130), d.at(111), SHIFT)
    assert d.spans()[2] == (96, 144)
