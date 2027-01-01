from dataclasses import replace

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from splicewell.model import Animated, Clip, EffectInstance, Keyframe, new_project, replace_track
from splicewell.ui.keyframes.panel import create
from splicewell.ui.session import EditorSession


def anim(*pairs, interp="linear"):
    return Animated(tuple(Keyframe(f, v, interp) for f, v in pairs))


@pytest.fixture
def s():
    p = new_project()
    tl = p.timelines[0]
    c = Clip("c0", "generator", "C", 100, 100, opacity=anim((10, 0.0), (50, 1.0)), generator=EffectInstance("generator.solid", id="g"),
             effects=(EffectInstance("color.exposure", {"stops": anim((10, -1.0), (90, 1.0))}, id="e"),))
    d = Clip("c1", "generator", "D", 200, 50, generator=EffectInstance("generator.solid", id="g2"))
    tl = replace_track(tl, replace(tl.tracks[0], clips=(c, d)))
    s = EditorSession(replace(p, timelines=(tl,)))
    s.set_selection({"c0"})
    s.set_playhead(130)
    return s


@pytest.fixture
def w(qtbot, s):
    w = create(s, None)
    qtbot.addWidget(w)
    w.set_curves(False)
    w.resize(1000, 320)
    w.show()
    return w


def opacity(s):
    return s.timeline.find_clip("c0")[1].opacity


def stops(s):
    return s.timeline.find_clip("c0")[1].effects[0].params["stops"]


def frames(a):
    return [k.frame for k in a.keys]


def at(c, lane, i):
    """Where a key is drawn."""
    x = c.lanes[lane]
    k = x.param.keys[i]
    if c.curves:
        return QPointF(c.x_of(x.offset + k.frame), c.y_of(k.value))
    r = next(r for r in c.rows() if r.lane is x)
    return QPointF(c.x_of(x.offset + k.frame), r.y + r.h / 2)


def send(c, kind, pos, button=Qt.LeftButton, mods=Qt.NoModifier):
    move = kind == QEvent.MouseMove
    held = Qt.NoButton if kind == QEvent.MouseButtonRelease else button
    QApplication.sendEvent(c, QMouseEvent(kind, pos, c.mapToGlobal(pos), Qt.NoButton if move else button, held, mods))


def drag(c, a, *to, mods=Qt.NoModifier, release=True):
    send(c, QEvent.MouseButtonPress, a, mods=mods)
    for p in to:
        send(c, QEvent.MouseMove, p, mods=mods)
    if release:
        send(c, QEvent.MouseButtonRelease, to[-1] if to else a, mods=mods)


def test_lanes_and_fit(w, s):
    c = w.canvas
    assert [x.label for x in c.lanes] == ["Opacity", "Exposure"]
    assert c.left <= c.x_of(100) and c.x_of(199) <= c.width()
    s.set_selection({"c1"})
    assert not c.lanes and not w.add_button.isEnabled()
    assert not w.grab().isNull()
    s.set_selection(())
    assert len(c.lanes) == 2, "with nothing selected it follows the clip at the playhead"
    s.set_playhead(210)
    assert not c.lanes


def test_drag_a_key_is_one_undo_step(w, s):
    c = w.canvas
    s.snapping = False
    p = at(c, 0, 1)
    drag(c, p, p + QPointF(5, 0), p + QPointF(10 * c.ppf, 0), p + QPointF(20 * c.ppf, 0))
    assert frames(opacity(s)) == [10, 70] and stops(s) == anim((10, -1.0), (90, 1.0))
    assert c.sel == {c.lanes[0].key: frozenset({1})}
    p = at(c, 0, 1)
    drag(c, p, p + QPointF(500 * c.ppf, 0))
    assert frames(opacity(s)) == [10, 99], "a key does not leave its clip"
    s.undo(), s.undo()
    assert frames(opacity(s)) == [10, 50] and not s.undo_label()


def test_snapping_to_the_playhead(w, s):
    c = w.canvas
    p = at(c, 0, 1)
    drag(c, p, p + QPointF(-19.3 * c.ppf, 0))
    assert frames(opacity(s)) == [10, 30]


def test_escape_puts_a_drag_back(w, s):
    c = w.canvas
    p = at(c, 0, 1)
    drag(c, p, p + QPointF(20 * c.ppf, 0), release=False)
    assert frames(opacity(s)) != [10, 50]
    QTest.keyClick(c, Qt.Key_Escape)
    assert frames(opacity(s)) == [10, 50]


def test_box_select_delete_and_copy(w, s):
    c = w.canvas
    a, b = at(c, 0, 0), at(c, 1, 0)
    drag(c, a - QPointF(10, 8), b + QPointF(10, 8))
    assert c.count() == 2
    QTest.keyClick(c, Qt.Key_C, Qt.ControlModifier)
    s.set_playhead(170)
    QTest.keyClick(c, Qt.Key_V, Qt.ControlModifier)
    assert frames(opacity(s)) == [10, 50, 70] and frames(stops(s)) == [10, 70, 90]
    c.select({c.lanes[0].key: {0, 1, 2}})
    QTest.keyClick(c, Qt.Key_Delete)
    assert opacity(s) == 0.0 and [x.label for x in c.lanes] == ["Exposure"]


def test_shift_click_and_groups(w, s):
    c = w.canvas
    drag(c, at(c, 0, 0))
    drag(c, at(c, 1, 1), mods=Qt.ShiftModifier)
    assert c.count() == 2
    drag(c, at(c, 1, 1), mods=Qt.ShiftModifier)
    assert c.count() == 1
    head = next(r for r in c.rows() if r.lane is None)
    drag(c, QPointF(c.x_of(150), head.y + head.h / 2))
    assert c.sel == {c.lanes[0].key: frozenset({1})}


def test_stretch(w, s):
    c = w.canvas
    c.select_all()
    _a, b = c._bar()
    drag(c, QPointF(b, 20), QPointF(c.x_of(150), 20))
    assert frames(opacity(s)) == [10, 30] and frames(stops(s)) == [10, 50]


def test_curves_move_values_and_handles(w, s):
    w.set_curves(True)
    c = w.canvas
    p = at(c, 0, 1)
    to = QPointF(p.x(), c.y_of(0.5))
    drag(c, p, p + QPointF(0, 10), to, mods=Qt.ShiftModifier)
    assert opacity(s).keys[1].value == pytest.approx(0.5, abs=0.02) and frames(opacity(s)) == [10, 50]
    c.select({c.lanes[0].key: {0}})
    w.shapes["ease"].click()
    lane, i, side, part, pos, _k = next(iter(c._handles()))
    assert (i, side) == (0, "out")
    drag(c, pos, QPointF(c.x_of(110 + 30), pos.y()))
    assert opacity(s).keys[0].out_handle[0] == pytest.approx(0.75, abs=0.02)
    assert not w.grab().isNull()


def test_toolbar(w, s):
    c = w.canvas
    assert not w.delete_button.isEnabled() and not w.time.isEnabled()
    c.select({c.lanes[0].key: {1}})
    assert w.time.value() == 150 and w.value.value() == 1.0 and w.value.text(True) == "100%"
    w.time.edited.emit(160, True)
    w.value.edited.emit(0.25, True)
    assert frames(opacity(s)) == [10, 60] and opacity(s).keys[1].value == 0.25
    w.shapes["hold"].click()
    assert opacity(s).keys[0].interp == "hold"
    c.active = {c.lanes[1].key}
    c.select({})
    w.add_button.click()
    assert frames(stops(s)) == [10, 30, 90]


def test_double_click_adds_a_key(w, s):
    c = w.canvas
    p = at(c, 0, 0)
    send(c, QEvent.MouseButtonDblClick, QPointF(c.x_of(125), p.y()))
    assert frames(opacity(s)) == [10, 25, 50]


def test_ruler_moves_the_playhead(w, s):
    c = w.canvas
    drag(c, QPointF(c.x_of(120), 5), QPointF(c.x_of(140), 5))
    assert s.playhead == 140


def test_shortcuts_are_left_alone_without_a_selection(w):
    c = w.canvas
    e = QKeyEvent(QEvent.ShortcutOverride, Qt.Key_Delete, Qt.NoModifier)
    e.ignore()
    QApplication.sendEvent(c, e)
    assert not e.isAccepted()
    c.select_all()
    QApplication.sendEvent(c, e)
    assert e.isAccepted()


def test_track_volume(w, s):
    a1 = s.timeline.audio_tracks()[0]
    s.edit_timeline("x", lambda tl: replace_track(tl, replace(a1, gain_db=anim((0, 0.0), (240, -6.0)))))
    s.set_selection({a1.id})
    c = w.canvas
    assert [x.label for x in c.lanes] == ["Volume"] and c.x_of(240) <= c.width()
    c.select({c.lanes[0].key: {1}})
    c.nudge(-10, 5)
    assert s.timeline.track(a1.id).gain_db.keys[1] == Keyframe(230, -5.5)


def test_undo_keeps_a_valid_selection(w, s):
    c = w.canvas
    c.select({c.lanes[0].key: {1}})
    c.add_key(c.lanes[0], 120)
    s.undo()
    assert all(i < len(x.param.keys) for x, keys in c.chosen() for i in keys)
    s.open_project(new_project())
    assert not c.lanes and not w.grab().isNull()
