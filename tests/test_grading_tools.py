"""The grading tools: value mapping, point edits, ranges, and the panel driven like a person would."""

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt

from splicewell.engine.cpu import CpuRenderer, run_grade
from splicewell.engine.plan import grade_plan, plan_frame
from splicewell.model.params import Animated
from splicewell.model.types import EffectInstance, replace_track
from splicewell.ui.grading import curves, panel, secondary, wheels
from splicewell.ui.grading.matteview import MatteView
from splicewell.ui.grading.target import ORDER
from splicewell.ui.services import Services
from splicewell.ui.session import EditorSession
from test_grading_nodes import solid_project


@pytest.fixture
def tools(qtbot):
    s, sv = EditorSession(solid_project(3)), Services()
    w = panel.create(s, sv)
    qtbot.addWidget(w)
    w.resize(1120, 400)
    w.show()
    yield w
    w.target.worker.close()
    sv.close()


def drag(qtbot, w, a, b, steps=4, mods=Qt.NoModifier):
    a, b = QPointF(a), QPointF(b)
    qtbot.mousePress(w, Qt.LeftButton, mods, a.toPoint())
    for i in range(1, steps + 1):
        qtbot.mouseMove(w, (a + (b - a) * i / steps).toPoint())
    qtbot.mouseRelease(w, Qt.LeftButton, mods, b.toPoint())


# ---- wheels


@pytest.mark.parametrize("neutral", [0.0, 1.0])
def test_puck_and_value_are_inverse(neutral):
    for x, y in ((0, 0), (0.5, 0), (-0.3, 0.6), (0.7, -0.7)):
        v = wheels.value_from_puck(x, y, (neutral + 0.1,) * 3 + (0.4,), neutral, 0.25)
        assert v[3] == 0.4 and sum(v[:3]) / 3 == pytest.approx(neutral + 0.1, abs=1e-4)
        assert wheels.puck_from_value(v, neutral, 0.25) == pytest.approx((x, y), abs=2e-2)


def test_puck_towards_a_hue_lifts_that_channel():
    for i, a in enumerate(wheels.ANGLES):
        v = wheels.value_from_puck(np.cos(a), np.sin(a), (0, 0, 0, 0), 0, 0.25)
        assert v[i] == max(v[:3]) == pytest.approx(0.25, abs=1e-4)


def test_wheel_drag_is_one_undo_step(tools, qtbot):
    t, s = tools.target, tools.session
    box = tools.rows["wheels"].boxes[0]
    c = QPointF(box.wheel.rect().center())
    drag(qtbot, box.wheel, c, c + QPointF(0, -30), 6)
    v = t.value("color.primaries", "lift")
    assert v[0] > 0 > v[1] and v[3] == 0, "up on the wheel is towards red"
    drag(qtbot, box.dial, box.dial.rect().center(), box.dial.rect().center() + QPoint(30, 0))
    assert t.value("color.primaries", "lift")[3] == pytest.approx(0.03, abs=0.005)
    s.undo()
    assert t.value("color.primaries", "lift") == v
    s.undo()
    assert t.grade.nodes == () and s.undo_label() == ""


def test_bars_keyboard_and_reset(tools, qtbot):
    t = tools.target
    tools.show_view("bars")
    box = tools.rows["wheels"].boxes[2]
    r = box.bars._slot(0)
    drag(qtbot, box.bars, r.center(), r.center() - QPointF(0, 40))
    v = t.value("color.primaries", "gain")
    assert v[0] > 1.05 and v[1:] == (1, 1, 1)
    qtbot.keyClick(box.bars, Qt.Key_Right)
    qtbot.keyClick(box.bars, Qt.Key_Up)
    assert t.value("color.primaries", "gain")[1] > 1
    qtbot.keyClick(box.bars, Qt.Key_Delete)
    assert t.node.effects == ()


def test_wheel_keys(tools):
    t, s = tools.target, tools.session
    box = tools.rows["wheels"].boxes[1]
    box.keys.toggled.emit()
    s.set_playhead(10)
    box._edited((1.2, 1.0, 1.0, 1.0), True)
    raw = t.raw("color.primaries", "gamma")
    assert isinstance(raw, Animated) and [k.frame for k in raw.keys] == [0, 10]
    s.set_playhead(5)
    assert t.value("color.primaries", "gamma")[0] == pytest.approx(1.1)
    box.keys.go.emit(1)
    assert s.playhead == 10


def test_effects_keep_their_order_in_a_node(tools):
    t = tools.target
    for fx, v in (("color.lut", {"intensity": 0.5}), ("color.curves", {"red": ((0, 0.1), (1, 1))}), ("color.primaries", {"contrast": 1.2})):
        assert t.set(fx, v, "x")
    kinds = [e.type for e in t.node.effects]
    assert kinds == sorted(kinds, key=ORDER.index)


# ---- curves


def test_curve_points():
    line = ((0.0, 0.0), (1.0, 1.0))
    pts, i = curves.add_point(line, 0.5)
    assert i == 1 and pts[1] == (0.5, 0.5)
    moved = curves.move_point(pts, 1, 2.0, 2.0)
    assert moved[1][0] < 1 and moved[1][1] == 1.0, "held between its neighbours"
    assert curves.remove_point(pts, 1, line) == line
    assert curves.remove_point(((0.0, 0.2), (1.0, 1.0)), 0, line) == line, "an end goes back to its corner"
    assert curves.add_point(pts, 0.5)[0] == pts


def test_hue_curve_points_wrap():
    flat = ((0.0, 0.5), (1.0, 0.5))
    pts, i = curves.add_point(flat, 0.0, 0.8, periodic=True)
    assert len(pts) == 3 and pts[i] == (0.0, 0.8) and max(p[0] for p in pts) < 1
    assert curves.move_point(pts, i, -0.3, 0.9, True)[i][0] == 0.0
    side = next(k for k in range(3) if k != i)
    two = curves.remove_point(pts, side, flat, True)
    assert len(two) == 2
    assert curves.remove_point(two, two.index((0.0, 0.8)), flat, True) == flat


def test_curve_mouse(tools, qtbot):
    t = tools.target
    tools.show_tool("curves")
    c = tools.made["curves"].canvas
    a = c.to_view((0.5, 0.5))
    drag(qtbot, c, a, a + QPointF(0, -30))
    pts = t.value("color.curves", "master")
    assert len(pts) == 3 and pts[1][0] == pytest.approx(0.5, abs=0.01) and pts[1][1] > 0.55
    assert tools.made["curves"].x.isEnabled() and tools.made["curves"].y.value() == pytest.approx(pts[1][1], abs=0.01)
    tools.session.undo()
    assert t.grade.nodes == (), "adding and dragging a point is one step"
    tools.session.redo()
    c.remove(1)
    assert t.node.effects == ()


def test_sample_a_hue(tools):
    tools.show_tool("hue_curves")
    h = tools.made["hue_curves"]
    h.show_kind("hue_sat")
    h.sample(0.02)
    pts = tools.target.value("color.hue_curves", "hue_sat")
    assert len(pts) == 3 and h.canvas.points[h.canvas.index][0] == pytest.approx(0.02)


def test_histograms():
    img = np.zeros((10, 10, 4), np.float32)
    img[:5] = (1, 0, 0, 1)
    h = curves.channel_histogram(img)
    assert h["red"][-1] == 1 and h["red"][:-1].sum() == 0, "see-through pixels are not counted"
    assert np.argmax(curves.quality_histogram(img, "hue")) == 0
    assert curves.quality_histogram(np.zeros((4, 4, 4), np.float32), "sat").sum() == 0


# ---- colour range


def picks(p, rgb):
    from splicewell.effects import registry
    from splicewell.effects.registry import RenderContext

    d = registry.get("matte.qualifier")
    img = np.array([[[*rgb, 1.0]]], np.float32)
    return float(d.cpu(img, d.defaults() | p, RenderContext(1, 1))[0, 0])


SKIN, SKY, LEAF = (0.8, 0.55, 0.45), (0.3, 0.5, 0.85), (0.25, 0.5, 0.2)


def test_range_from_a_colour():
    p = secondary.range_from_color(SKIN)
    assert picks(p, SKIN) == 1 and picks(p, SKY) == 0 and picks(p, LEAF) == 0
    grey = secondary.range_from_color((0.5, 0.5, 0.5))
    assert picks(grey, (0.5, 0.5, 0.5)) == 1 and picks(grey, SKIN) == 0
    red = secondary.range_from_color((0.8, 0.2, 0.22))
    assert picks(red, (0.8, 0.22, 0.2)) == 1, "the hue range wraps round"


def test_widen_and_narrow():
    from splicewell.effects import registry

    d = registry.get("matte.qualifier").defaults()
    p = d | secondary.range_from_color(SKIN)
    p |= secondary.widen(p, LEAF)
    assert picks(p, LEAF) > 0.99 and picks(p, SKIN) == 1
    p |= secondary.narrow(p, LEAF)
    assert picks(p, LEAF) < 0.02 and picks(p, SKIN) > 0.9
    assert secondary.widen(p, SKIN) == {}


def test_range_bars(tools, qtbot):
    t = tools.target
    tools.show_tool("qualifier")
    q = tools.made["qualifier"]
    b = q.bars["lum"]
    x = b._x(0.5)
    drag(qtbot, b, QPointF(x, 10), QPointF(x + 1, 10))
    lo, hi = t.value("matte.qualifier", "lum_low"), t.value("matte.qualifier", "lum_high")
    assert lo == pytest.approx(0.4, abs=0.03) and hi == pytest.approx(0.6, abs=0.03)
    drag(qtbot, b, QPointF(b._x(hi), 10), QPointF(b._x(0.8), 10))
    assert t.value("matte.qualifier", "lum_high") == pytest.approx(0.8, abs=0.02)
    q.bars["lum"].reset()
    assert t.node.matte == ()


# ---- shapes and mattes


def test_shapes(tools):
    t = tools.target
    tools.show_tool("shapes")
    s = tools.made["shapes"]
    s.add("ellipse")
    first = t.shape.id
    s.add("polygon")
    assert len(t.shapes) == 2 and t.shape.id != first and s.list.count() == 2
    s.rest.fields["rotation"]._write(30.0, True)
    assert t.value("matte.shape", "rotation", t.shape.id) == 30 and t.value("matte.shape", "rotation", first) == 0
    s.list.setCurrentRow(0)
    assert t.shape.id == first
    s.x.fields["center"]._write(0.25, True)
    assert t.value("matte.shape", "center", first) == (0.25, 0.5)
    t.reset("matte.shape", None, iid=first)
    assert len(t.shapes) == 2, "a shape stays even with every value at its default"
    s.remove()
    assert len(t.shapes) == 1


def test_matte_view_draws_the_matte(tools):
    t, s = tools.target, tools.session
    t.add_effect("matte.shape", {"shape": "rectangle", "width": 0.5, "height": 0.5, "soft_in": 0.0, "soft_out": 0.0})
    plan = plan_frame(s.project, s.timeline_id, 0)
    r = CpuRenderer(tools.services.media)
    for mode, inside, outside in (("matte", (1, 1, 1), (0, 0, 0)), ("isolate", (0.4, 0.3, 0.2), (0.314,) * 3)):
        out = r.render(MatteView(t.clip.id, t.node.id, mode)(plan), 64, 36)
        assert out[18, 32, :3] == pytest.approx(inside, abs=0.01) and out[1, 1, :3] == pytest.approx(outside, abs=0.01)
    assert MatteView("other", t.node.id, "matte")(plan).items == plan.items


# ---- whole grades


def test_copy_paste_bypass_and_apply(tools):
    t, s, act = tools.target, tools.session, tools.services.actions
    t.set("color.primaries", {"contrast": 1.3}, "Contrast")
    act.refresh()
    act.trigger("grade.copy")
    act.trigger("grade.bypass")
    tools.refresh()
    assert not t.grade.enabled and tools.buttons["grade.bypass"].isChecked()
    act.trigger("grade.bypass")
    s.set_playhead(50)
    act.refresh()
    act.trigger("grade.paste")
    assert s.current_clip().id == "c1" and t.value("color.primaries", "contrast") == 1.3
    s.set_selection({"c1", "c2"})
    act.refresh()
    act.trigger("grade.apply_selected")
    assert s.timeline.find_clip("c2")[1].grade.nodes
    act.trigger("grade.reset")
    assert not t.grade.nodes


def test_every_tool_opens_on_anything(tools, qtbot):
    s = tools.session
    for clear in (False, True):
        if clear:
            s.edit_timeline("Clear", lambda tl: replace_track(tl, replace(tl.tracks[0], clips=())))
        for v in tools.views:
            tools.show_view(v)
        for i in tools.tools:
            tools.show_tool(i)
            tools.grab()
    assert set(tools.made) == set(tools.tools) and not tools.wheels.isEnabled()


def test_other_effects_and_mixer(tools):
    t = tools.target
    tools.show_tool("other")
    tools.made["other"].put("color.film")
    tools.show_tool("mixer")
    tools.made["mixer"].fields[1]._write(0.5, True)
    assert {e.type for e in t.node.effects} == {"color.film", "color.mixer"}
    img = np.full((2, 2, 4), 0.4, np.float32)
    out = run_grade(img, grade_plan(t.grade, 0), t.base_ctx)
    assert out[0, 0, 0] > out[0, 0, 1]
    assert isinstance(t.find("color.film"), EffectInstance)


def test_lut_browser(tools, qtbot, tmp_path):
    lines = ["LUT_3D_SIZE 2"] + [f"{1 - r} {1 - g_} {1 - b}" for b in (0, 1) for g_ in (0, 1) for r in (0, 1)]
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "Negative.cube").write_text("\n".join(lines))
    (tmp_path / "broken.cube").write_text("nothing")
    tools.show_tool("luts")
    w = tools.made["luts"]
    w.set_folder(str(tmp_path), keep=False)
    qtbot.waitUntil(lambda: w.list.count() == 2, timeout=3000)
    good = str(tmp_path / "sub" / "Negative.cube")
    qtbot.waitUntil(lambda: good in w._pics, timeout=3000)
    assert not w._pics[good].isNull()
    w.use(str(tmp_path / "broken.cube"))
    assert tools.target.node.effects == ()
    w.use(good)
    assert tools.target.value("color.lut", "file") == good
    qtbot.waitUntil(w.amount.isEnabled, timeout=2000)
    w.search.setText("zzz")
    assert all(w.list.item(i).isHidden() for i in range(2))


def test_controls_leave_alt_and_arrows_to_the_window(tools):
    """Alt+Down goes to the next clip, also while a wheel or a curve point has the keyboard."""
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtGui import QKeyEvent

    wheel = tools.rows["wheels"].boxes[0].wheel
    bar = secondary.RangeBar("hue", "Hue")
    for w in (wheel, bar):
        for mods, keeps in ((Qt.NoModifier, True), (Qt.ShiftModifier, True), (Qt.AltModifier, False), (Qt.ControlModifier, False)):
            e = QKeyEvent(QEvent.ShortcutOverride, Qt.Key_Down, mods)
            e.ignore()
            QCoreApplication.sendEvent(w, e)
            assert e.isAccepted() is keeps, (w, mods)
