from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import Qt

from splicewell.effects import registry
from splicewell.effects.registry import RenderContext
from splicewell.ui.grading import panel, picker
from splicewell.ui.services import Services
from splicewell.ui.session import EditorSession
from test_grading_nodes import solid_project
from test_grading_tools import picks

VIEW = None  # the handlers here never look at the view


@pytest.fixture
def tools(qtbot):
    overlays = pytest.importorskip("splicewell.ui.viewer.overlays")
    s, sv = EditorSession(solid_project(2)), Services()
    if getattr(sv, "overlays", None) is None:
        sv.overlays = overlays.OverlayManager()
    w = panel.create(s, sv)
    qtbot.addWidget(w)
    w.resize(1120, 400)
    w.show()
    qtbot.waitUntil(lambda: w.target.base is not None, timeout=3000)
    yield w
    w.target.worker.close()
    sv.close()


@pytest.mark.parametrize("rgb", [(0.6, 0.5, 0.4), (0.3, 0.33, 0.42), (0.55, 0.5, 0.5), (0.4, 0.4, 0.4)])
def test_balance_makes_the_picked_colour_grey(rgb):
    warm, tint = picker.neutral_balance(rgb)
    d = registry.get("color.primaries")
    img = np.array([[[*rgb, 1.0]]], np.float32)
    out = d.cpu(img, d.defaults() | {"temperature": warm, "tint": tint}, RenderContext(1, 1))[0, 0, :3]
    assert np.ptp(out) < 0.01
    if len(set(rgb)) == 1:
        assert abs(warm) < 1 and abs(tint) < 1


def test_sample():
    img = np.zeros((10, 20, 4), np.float32)
    img[:, 10:] = (1, 0.5, 0.25, 1)
    assert picker.sample(img, 0.8, 0.5) == (1, 0.5, 0.25)
    assert picker.sample(img, 0.2, 0.5) is None and picker.sample(img, 1.2, 0.5) is None


def test_pick_a_range_from_the_viewer(tools, qtbot):
    t, ov = tools.target, tools.services.overlays
    tools.show_tool("qualifier")
    q = tools.made["qualifier"]
    b = q.pickers["set"]
    qtbot.mouseClick(b, Qt.LeftButton)
    assert b.isChecked() and ov.press(900, 500, VIEW, Qt.NoModifier)
    ov.move(905, 500, VIEW, Qt.NoModifier)
    ov.release()
    assert not b.isChecked()
    p = {k: v for k, v in t.find("matte.qualifier").params.items()}
    assert picks(p, (0.4, 0.3, 0.2)) == 1 and picks(p, (0.2, 0.3, 0.6)) == 0
    tools.session.undo()
    assert t.grade.nodes == ()
    qtbot.mouseClick(b, Qt.LeftButton)
    assert ov.key(Qt.Key_Escape) and not b.isChecked() and not ov.press(900, 500, VIEW, Qt.NoModifier)


def test_the_picked_colour_is_the_nodes_input(tools, qtbot):
    t = tools.target
    t.set("color.primaries", {"saturation": 0.0}, "Grey")
    from splicewell.ui.grading import graph

    g, nid = graph.add_serial(t.grade)
    t.edit("Add", lambda _g: g)
    tools.session.set_node(nid)
    img = picker.node_input(t)
    assert np.ptp(img[5, 5, :3]) < 1e-3
    tools.session.set_node(g.nodes[0].id)
    assert np.ptp(picker.node_input(t)[5, 5, :3]) > 0.1


def test_balance_button_and_moved_clips(tools, qtbot):
    t, s, ov = tools.target, tools.session, tools.services.overlays
    s.update_clip("Move", "c0", lambda c: replace(c, transform=replace(c.transform, x=960.0)))
    qtbot.mouseClick(tools.balance, Qt.LeftButton)
    assert ov.press(100, 500, VIEW, Qt.NoModifier)
    ov.release()
    assert t.node.effects == (), "nothing of the clip is there"
    qtbot.mouseClick(tools.balance, Qt.LeftButton)
    ov.press(1500, 500, VIEW, Qt.NoModifier)
    ov.release()
    assert t.value("color.primaries", "temperature") < -10, "a warm colour needs cooling"


def test_curves_take_points_from_the_picture(tools, qtbot):
    tools.show_tool("curves")
    c = tools.made["curves"]
    c.show_channel("red")
    c.picked((0.4, 0.3, 0.2))
    c.picked((0.41, 0.3, 0.2))
    assert [p[0] for p in tools.target.value("color.curves", "red")] == [0.0, pytest.approx(0.4), 1.0]
    tools.show_tool("hue_curves")
    h = tools.made["hue_curves"]
    h.show_kind("hue_sat")
    h.picked((0.4, 0.3, 0.2))
    assert len(h.canvas.points) == 3
    h.show_kind("lum_sat")
    h.picked((0.4, 0.3, 0.2))
    assert len(h.canvas.points) == 3
