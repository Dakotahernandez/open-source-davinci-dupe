from dataclasses import replace

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

from splicewell.effects.registry import EffectDef, ParamDef
from splicewell.model import (
    Animated,
    Clip,
    EffectInstance,
    Grade,
    GradeNode,
    Keyframe,
    Transition,
    evaluate,
    new_project,
    replace_track,
)
from splicewell.ui.session import EditorSession
from splicewell.ui.widgets import (
    ChoiceField,
    ColorField,
    ColorPicker,
    CurveField,
    EffectEditor,
    NumberField,
    PairRow,
    ParamRow,
    PathBinding,
    Section,
    SliderField,
    TextField,
    calculate,
    make_field,
)
from splicewell.ui.widgets.color import from_hex, to_hex
from splicewell.ui.widgets.paths import find_owner, get_path, update_param


def mouse(w, kind, x, y=8, button=Qt.LeftButton, mods=Qt.NoModifier):
    p = QPointF(x, y)
    held = Qt.NoButton if kind == QEvent.MouseButtonRelease else button
    b = Qt.NoButton if kind == QEvent.MouseMove else button
    QApplication.sendEvent(w, QMouseEvent(kind, p, QPointF(w.mapToGlobal(QPoint(int(x), int(y)))), b, held, mods))


def drag(w, xs, mods=Qt.NoModifier, release=True):
    mouse(w, QEvent.MouseButtonPress, xs[0], mods=mods)
    for x in xs[1:]:
        mouse(w, QEvent.MouseMove, x, mods=mods)
    if release:
        mouse(w, QEvent.MouseButtonRelease, xs[-1], mods=mods)


def log(field):
    out = []
    field.edited.connect(lambda v, d: out.append((v, d)))
    return out


def make_session(n=2):
    p = new_project()
    tl = p.timelines[0]
    v = tl.video_tracks()[0]
    clips = tuple(Clip(f"c{i}", "generator", f"C{i}", i * 50, 50, generator=EffectInstance("generator.solid", id=f"g{i}"),
                       effects=(EffectInstance("color.exposure", id=f"e{i}"),)) for i in range(n))
    tr = Transition("t0", "transition.dissolve", "c0", "c1", 45, 10)
    tl = replace_track(tl, replace(v, clips=clips, transitions=(tr,)))
    s = EditorSession(replace(p, timelines=(tl,)))
    s.set_selection({"c0"})
    return s


def show(qtbot, *widgets):
    w = QWidget()
    lay = QVBoxLayout(w)
    for x in widgets:
        lay.addWidget(x)
    qtbot.addWidget(w)
    widgets[0]._window = w  # Python owns the window: keep it for the whole test
    w.resize(380, 300)
    w.show()
    return w


@pytest.mark.parametrize("text,value", [
    ("1920/2", 960), ("(3+4)*2", 14), ("-5", -5), ("50 %", 50), ("12px", 12), ("1,5", 1.5), ("90\u00b0", 90), ("+=10", 110), ("*=0.5", 50),
    ("2**3", 8), (".5", 0.5), ("", None), ("abc", None), ("1/0", None), ("9**999", None), ("__import__('os')", None), ("1e400", None),
])
def test_calculate(text, value):
    assert calculate(text, 100) == value


def test_number_typing(qtbot):
    f = NumberField(0, -100, 5000, 1)
    out = log(f)
    show(qtbot, f)
    QTest.mouseClick(f, Qt.LeftButton)
    ed = f._edit
    assert ed is not None and ed.selectedText() == "0"
    QTest.keyClicks(ed, "1920/2")
    QTest.keyClick(ed, Qt.Key_Return)
    assert out == [(960.0, True)] and f._edit is None
    f.begin_edit()
    QTest.keyClicks(f._edit, "99999")
    QTest.keyClick(f._edit, Qt.Key_Return)
    assert f.value() == 5000
    f.begin_edit()
    QTest.keyClicks(f._edit, "7")
    QTest.keyClick(f._edit, Qt.Key_Escape)
    assert f.value() == 5000


def test_number_drag_fine_and_coarse(qtbot):
    f = NumberField(0, -1000, 1000, 1, soft=(0, 100))
    out = log(f)
    show(qtbot, f)
    drag(f, [10, 14, 24])
    assert out[-1] == (10.0, True) and out[0] == (10.0, False)
    drag(f, [10, 14, 24], Qt.ShiftModifier)
    assert f.value() == pytest.approx(11)
    drag(f, [10, 14, 34], Qt.ControlModifier)
    assert f.value() == 100, "a drag stops at the soft limit"
    drag(f, [10, 14, 34], release=False)
    QTest.keyClick(f, Qt.Key_Escape)
    assert f.value() == 100


def test_wheel_needs_focus(qtbot):
    f = NumberField(5, 0, 10, 1)
    show(qtbot, f)

    class E:
        def __init__(self): self.ok = True
        def ignore(self): self.ok = False
        def accept(self): pass
        def angleDelta(self): return QPoint(0, 120)
        def modifiers(self): return Qt.NoModifier

    e = E()
    f.wheelEvent(e)
    assert f.value() == 5 and not e.ok
    f.window().activateWindow()
    f.setFocus()
    qtbot.waitUntil(f.hasFocus)
    f.wheelEvent(E())
    assert f.value() == 6


def test_percent_and_integer_display():
    f = make_field(ParamDef("a", "Amount", "float", 0.5, 0, 1, 0.01, "%"))
    assert isinstance(f, SliderField) and f.number.text(unit=True) == "50%"
    i = NumberField(3, 0, 10, 1, integer=True)
    i.set_value(4.6)
    assert i.value() == 5 and isinstance(i.value(), int)


def test_frequencies_move_by_a_share(qtbot):
    f = make_field(ParamDef("f", "Frequency", "float", 1000.0, 20, 20000, 1, "Hz"))
    show(qtbot, f)
    drag(f.number, [10, 14, 24])
    assert f.value() == pytest.approx(1000 * 1.01**10, abs=1)
    assert f.groove._x(632.5) == pytest.approx(f.groove.width() / 2, abs=1), "the middle of the track is the middle in octaves"


def test_every_param_kind_has_a_field(qtbot):
    for k, d in (("float", 0.0), ("int", 1), ("bool", True), ("choice", "a"), ("color", (0.0, 0.0, 0.0, 1.0)), ("point", (0.5, 0.5)),
                 ("wheel", (0.1, 0.0, 0.0, 0.2)), ("text", "Hi"), ("file", ""), ("font", ""), ("curve", ((0.0, 0.0), (1.0, 1.0)))):
        f = make_field(ParamDef("p", "P", k, d, choices=(("a", "A"), ("b", "B"))))
        show(qtbot, f)
        f.set_value(d)
        assert f.value() == d
        f.set_mixed(True)
        assert not f.grab().isNull()


def test_colour_field_and_picker(qtbot):
    assert from_hex("#f80") == from_hex("ff8800") and len(from_hex("#11223344")) == 4 and from_hex("zz") is None
    assert to_hex((1, 0.5, 0)) == "#ff8000"
    p = ColorPicker((0.2, 0.2, 0.2, 0.5))
    show(qtbot, p)
    out = log(p)
    p.hue._at(type("E", (), {"position": lambda s: QPointF(p.hue.width() / 3, 1)})(), False)
    p.square.moved.emit(1.0, 1.0, True)
    assert out[-1][0][1] > 0.98 and out[-1][0][3] == 0.5 and out[-1][1]
    p.hex.setText("#ff0000")
    p.hex.editingFinished.emit()
    assert p.value()[:3] == (1, 0, 0)
    f = ColorField((1.0, 0.0, 0.0))
    show(qtbot, f)
    got = log(f)
    f.open()
    f.picker.edited.emit((0.0, 1.0, 0.0), True)
    assert got == [((0.0, 1.0, 0.0), True)]
    f.picker.close()
    assert f.picker is None


def test_text_field_is_live(qtbot):
    f = TextField("a", lines=3)
    show(qtbot, f)
    out = log(f)
    f.edit.insertPlainText("b")
    assert out == [("ba", False)]
    f._finished()
    assert out[-1] == ("ba", True)
    n = len(out)
    f.set_value("other")
    assert len(out) == n, "showing a value is not an edit"


def test_curve_field(qtbot):
    f = CurveField()
    show(qtbot, f)
    out = log(f)
    drag(f, [f.width() / 2, f.width() / 2])
    assert len(f.value()) == 3 and out[-1][1]
    c = f._pos(f.value()[1])
    mouse(f, QEvent.MouseButtonPress, c.x(), c.y(), Qt.RightButton)
    assert len(f.value()) == 2


def test_choice_keeps_unknown_values():
    f = ChoiceField((("a", "A"),), "zz")
    assert f.value() == "zz"
    f.set_mixed(True)
    assert f.currentIndex() == -1
    f.set_value("a")
    assert f.value() == "a"


def test_section(qtbot):
    s = Section("Title", enable=True, reset=True, menu=lambda m: m.addAction("x"))
    show(qtbot, s)
    QTest.mouseClick(s.header, Qt.LeftButton, pos=QPoint(10, 10))
    assert not s.is_open and not s.body.isVisible()
    got = []
    s.toggled.connect(got.append)
    QTest.mouseClick(s.switch, Qt.LeftButton)
    assert got == [False]


def test_paths():
    s = make_session()
    tl = s.timeline
    _t, c = find_owner(tl, "c0")
    assert get_path(c, ("effects", "e0", "stops")) == 0.0 and get_path(c, ("effects", 0, "stops")) == 0.0
    assert get_path(c, ("effects", "gone", "stops")) is None
    tl2 = update_param(tl, "c0", ("effects", "e0", "stops"), lambda v: v + 2)
    assert get_path(find_owner(tl2, "c0")[1], ("effects", "e0", "stops")) == 2
    assert find_owner(tl2, "c1")[1] is find_owner(tl, "c1")[1]
    assert update_param(tl, "c0", ("effects", "e0", "stops"), lambda v: v) is tl
    assert update_param(tl, "c0", ("transform", "x"), lambda v: 0.0) is tl
    node = GradeNode("n1", effects=(EffectInstance("color.exposure", id="x"),))
    tl3 = update_param(tl, "c0", ("grade",), lambda g: Grade((node,)))
    tl3 = update_param(tl3, "c0", ("grade", "n1", "effects", "x", "stops"), lambda v: 1.5)
    assert get_path(find_owner(tl3, "c0")[1], ("grade", "n1", "effects", "x", "stops")) == 1.5
    assert update_param(tl, "", ("name",), lambda n: "New").name == "New"
    locked = replace_track(tl, replace(tl.tracks[0], locked=True))
    assert update_param(locked, "c0", ("opacity",), lambda v: 0.1) is locked


def test_param_row_with_plain_functions(qtbot):
    s = make_session()
    calls = []

    def set_(v, merge):
        calls.append((v, merge))
        s.update_clip("Opacity", "c0", lambda c: replace(c, opacity=v), merge)

    row = ParamRow(s, ParamDef("o", "Opacity", "float", 1.0, 0, 1, 0.01, "%"), lambda: s.timeline.find_clip("c0")[1].opacity, set_)
    show(qtbot, row)
    n = row.field.number
    drag(n, [40, 36, 26])
    assert s.timeline.find_clip("c0")[1].opacity == pytest.approx(0.9)
    assert calls[-1][1] and row.reset_button.isVisible()
    s.undo()
    assert s.timeline.find_clip("c0")[1].opacity == 1.0 and not s.undo_label(), "a drag is one undo step"
    assert row.field.value() == 1.0 and not row.reset_button.isVisible()


def test_param_row_keyframes(qtbot):
    s = make_session()
    b = PathBinding(s, ["c0"], ("opacity",))
    row = ParamRow(s, ParamDef("o", "Opacity", "float", 1.0, 0, 1, 0.01, "%"), b)
    show(qtbot, row)
    row.toggle_key()
    s.set_playhead(20)
    row.refresh()
    assert row.keys.animated and not row.keys.here and row.keys.has_prev and not row.keys.has_next
    row._edited(0, 0.0, True)
    p = s.timeline.find_clip("c0")[1].opacity
    assert [k.frame for k in p.keys] == [0, 20] and evaluate(p, 10) == 0.5
    s.set_playhead(10)
    row.refresh(playhead_only=True)
    assert row.field.value() == pytest.approx(0.5), "values follow the playhead"
    row.go_key(1)
    assert s.playhead == 20
    row.toggle_key()
    row.go_key(-1)
    row.toggle_key()
    assert s.timeline.find_clip("c0")[1].opacity == 1.0


def test_mixed_values_keep_their_difference(qtbot):
    s = make_session()
    s.update_clip("x", "c1", lambda c: replace(c, transform=replace(c.transform, x=100.0)))
    row = ParamRow(s, ParamDef("x", "X", "float", 0.0, -9999, 9999, 1), PathBinding(s, ["c0", "c1"], ("transform", "x")), slider=False)
    show(qtbot, row)
    assert row.field.mixed
    drag(row.field, [10, 14, 20])
    xs = [s.timeline.find_clip(c)[1].transform.x for c in ("c0", "c1")]
    assert xs == [6, 106]
    row._edited(0, 5.0, True)
    assert [s.timeline.find_clip(c)[1].transform.x for c in ("c0", "c1")] == [5, 5] and not row.field.mixed
    s.undo(), s.undo()
    assert [s.timeline.find_clip(c)[1].transform.x for c in ("c0", "c1")] == [0, 100]


def test_linked_pair_keeps_proportions(qtbot):
    s = make_session()
    s.update_clip("x", "c0", lambda c: replace(c, transform=replace(c.transform, scale_y=2.0)))
    d = ParamDef("s", "Scale", "float", 1.0, -10, 10, 0.01, "%")
    row = PairRow(s, "Scale", [(d, PathBinding(s, ["c0"], ("transform", a))) for a in ("scale_x", "scale_y")], linkable=True)
    show(qtbot, row)
    assert not row.link.isChecked()
    row.link.setChecked(True)
    row._edited(0, 2.0, True)
    t = s.timeline.find_clip("c0")[1].transform
    assert (t.scale_x, t.scale_y) == (2.0, 4.0)
    row.link.setChecked(False)
    row._edited(1, 1.0, True)
    t = s.timeline.find_clip("c0")[1].transform
    assert (t.scale_x, t.scale_y) == (2.0, 1.0)


def test_effect_editor(qtbot):
    s = make_session()
    e = EffectEditor(s, "c0", ("effects", "e0"))
    g = EffectEditor(s, "c0", ("generator",))
    t = EffectEditor(s, "t0", ())
    show(qtbot, e, g, t)
    assert list(e.rows) == ["stops"] and list(g.rows) == ["color"] and not t.rows
    e.rows["stops"]._edited(0, 1.5, True)
    assert s.timeline.find_clip("c0")[1].effects[0].params == {"stops": 1.5}
    e.reset()
    assert s.timeline.find_clip("c0")[1].effects[0].params == {}
    s.update_clip("swap", "c0", lambda c: replace(c, effects=()))
    assert not e.rows, "the editor empties when its effect is removed"


def test_every_effect_can_be_edited(qtbot):
    from splicewell.effects import registry

    s = make_session()
    e = EffectEditor(s, "c0", ("effects", "e0"))
    show(qtbot, e)
    for d in registry.all_effects():
        s.update_clip("swap", "c0", lambda c, d=d: replace(c, effects=(replace(c.effects[0], type=d.id, params={}),)))
        assert len(e.rows) == sum(p.kind != "data" for p in d.params), d.id
    s.update_clip("swap", "c0", lambda c: replace(c, effects=(replace(c.effects[0], type="color.cdl", params={}),)))
    e.rows["slope"].fields[0].fields[1].edited.emit(1.0, False)
    e.rows["slope"]._nudged(0, (0.0, 0.25, 0.0, 0.0), True)
    assert s.timeline.find_clip("c0")[1].effects[0].params["slope"] == (1.0, 1.25, 1.0, 1.0)


def test_animated_colour_survives_a_round_trip():
    a = Animated((Keyframe(0, (0.0, 0.0, 0.0, 1.0)), Keyframe(10, (1.0, 0.0, 0.0, 1.0))))
    assert evaluate(a, 5)[0] == 0.5
    assert EffectDef("x", "X", "color").defaults() == {}


def test_eyedropper_takes_the_picture_value(qtbot):
    class View(QWidget):
        def color_at(self, pos):
            return 0.25, 0.5, 0.75

    v, f = View(), ColorField((1.0, 1.0, 1.0, 0.5))
    w = show(qtbot, v, f)
    out = log(f)
    f.open()
    f.picker.start_pick()
    assert not f.picker.isVisible()
    at = v.mapToGlobal(QPoint(5, 5))
    QApplication.sendEvent(w, QMouseEvent(QEvent.MouseButtonPress, QPointF(5, 5), QPointF(at), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
    assert out == [((0.25, 0.5, 0.75, 0.5), True)] and f.picker.isVisible()
    f.picker.close()
