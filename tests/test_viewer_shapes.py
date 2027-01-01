"""Handles for effect points and for the shapes that limit a grade, driven by mouse on the picture."""

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from splicewell.effects import registry
from splicewell.effects.matte import outline
from splicewell.model import (
    Clip,
    EffectInstance,
    Grade,
    GradeNode,
    Transform,
    new_id,
    new_project,
    replace_track,
)
from splicewell.ui.services import Services
from splicewell.ui.session import EditorSession
from splicewell.ui.viewer.handles import places
from splicewell.ui.viewer.picture import PictureView
from splicewell.ui.viewer.shapes import _split

SQUARE = ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))


@pytest.fixture
def ui(qtbot):
    made = []

    def make(shape=None, transform=Transform(), size=(1920, 1080), effects=()):
        p = new_project(width=size[0], height=size[1])
        tl = p.timelines[0]
        matte = (EffectInstance("matte.shape", shape),) if shape is not None else ()
        c = Clip(new_id(), "generator", "Box", 0, 100, transform=transform, effects=effects, grade=Grade((GradeNode(matte=matte),)),
                 generator=EffectInstance("generator.solid", {"color": (1.0, 0.5, 0.0, 1.0)}))
        s = EditorSession(p.with_timeline(replace_track(tl, replace(tl.tracks[0], clips=(c,)))))
        sv = Services()
        sv.attach(s)
        w = PictureView(sv.overlays)
        qtbot.addWidget(w)
        w.resize(900, 600)
        w.set_picture_size(*size)
        w.set_picture(np.zeros((36, 64, 4), np.uint8))
        w.show()
        s.set_selection({c.id})
        sv.overlays.set_mode("points")
        made.append(sv)
        return s, sv, w

    yield make
    for sv in made:
        sv.close()


def clip(s):
    return s.timeline.tracks[0].clips[0]


def shape(s):
    return registry.resolve(clip(s).grade.nodes[0].matte[0], s.playhead)


def drag(w, a, b, mods=Qt.NoModifier):
    v = w.view()
    p, q = v.to_widget(*a), v.to_widget(*b)
    x, y = v.to_picture(p)
    assert w.overlays.press(x, y, v, mods), f"nothing to drag at {a}"
    for k in (0.5, 1.0):
        w.overlays.move(*v.to_picture(p + (q - p) * k), v, mods)
    w.overlays.release()


def test_ellipse_moves_and_resizes_in_one_step(ui):
    s, _sv, w = ui({"width": 0.4, "height": 0.4})
    drag(w, (960, 480), (1060, 580))
    assert shape(s)["center"] == pytest.approx((0.5 + 100 / 1920, 0.5 + 100 / 1080), abs=0.001)
    s.undo()
    assert shape(s)["center"] == (0.5, 0.5) and not s.undo_label()
    drag(w, (960 + 384, 540), (960 + 576, 540))
    assert shape(s)["width"] == pytest.approx(0.6, abs=0.002) and shape(s)["height"] == 0.4


def test_shape_follows_a_turned_and_scaled_clip(ui):
    s, _sv, w = ui({"shape": "rectangle", "width": 0.5, "height": 0.5}, Transform(scale_x=0.5, scale_y=0.5, rotation=90, x=200))
    # The clip's right is now down on the screen, at half size.
    drag(w, (1160, 540 + 240), (1160, 540 + 336))
    assert shape(s)["width"] == pytest.approx(0.7, abs=0.003) and shape(s)["height"] == 0.5


def test_softness_and_turn(ui):
    s, sv, w = ui({"width": 0.4, "height": 0.4, "soft_out": 0.0})
    h = next(o for o in sv.overlays._items if type(o).__name__ == "ShapeHandles")
    v = w.view()
    f = h.frames()[-1][1]
    at = v.to_picture(h._soft(f, v)["soft_out"])
    drag(w, at, (at[0], at[1] + 108))
    assert shape(s)["soft_out"] == pytest.approx(0.1, abs=0.002)
    knob = v.to_picture(h._knob(h.frames()[-1][1], v))
    drag(w, knob, (960 + (540 - knob[1]), 540))
    assert shape(s)["rotation"] == 90


def test_gradient_lines(ui):
    s, _sv, w = ui({"shape": "gradient", "width": 1.0, "height": 0.5})
    drag(w, (400, 540 + 270), (400, 540 + 405))
    assert shape(s)["height"] == pytest.approx(0.75, abs=0.003)


def test_polygon_points(ui):
    s, _sv, w = ui({"shape": "polygon", "width": 0.5, "height": 0.5, "points": SQUARE})
    drag(w, (480, 270), (288, 270))
    p = shape(s)
    # The box grew to hold the point, and the other corners stayed.
    assert p["width"] == pytest.approx(0.6, abs=0.002)
    assert p["points"][0] == pytest.approx((-0.5, -0.5), abs=0.002)
    assert (p["center"][0] + p["points"][2][0] * p["width"]) == pytest.approx(0.75, abs=0.002)
    assert s.undo_label() == "Move point"
    v = w.view()
    QTest.mouseDClick(w, Qt.LeftButton, Qt.NoModifier, v.to_widget(1000, 810).toPoint())
    assert len(shape(s)["points"]) == 5
    assert w.overlays.key(Qt.Key_Delete)
    assert len(shape(s)["points"]) == 4
    for _ in range(3):
        s.undo()
    assert shape(s)["points"] == SQUARE


def test_curved_point_handles_stay_in_line(ui):
    pts = ((0.0, -0.5, -0.27, 0.0, 0.27, 0.0), (0.5, 0.0, 0.0, -0.27, 0.0, 0.27), (0.0, 0.5, 0.27, 0.0, -0.27, 0.0), (-0.5, 0.0, 0.0, 0.27, 0.0, -0.27))
    s, _sv, w = ui({"shape": "bezier", "width": 0.5, "height": 0.5, "points": pts})
    v = w.view()
    QTest.mouseClick(w, Qt.LeftButton, Qt.NoModifier, v.to_widget(960, 270).toPoint())
    drag(w, (960 + 0.27 * 960, 270), (960 + 200, 270 + 100))
    q = shape(s)["points"][0]
    a, b = np.array(q[2:4]) * (960, 540), np.array(q[4:6]) * (960, 540)
    assert abs(a[0] * b[1] - a[1] * b[0]) < 5 and a @ b < 0
    assert np.linalg.norm(a) == pytest.approx(0.27 * 960, rel=0.02)


def test_adding_a_point_keeps_the_curve():
    pts = [[0.0, -0.5, -0.27, 0.0, 0.27, 0.0], [0.5, 0.0, 0.0, -0.27, 0.0, 0.27], [0.0, 0.5, 0.27, 0.0, -0.27, 0.0], [-0.5, 0.0, 0.0, 0.27, 0.0, -0.27]]
    new = _split(pts, 3, 0.5)
    assert len(new) == 5
    a, b = outline("bezier", pts, 64), outline("bezier", new, 64)
    far = max(np.min(np.hypot(*(a - q).T)) for q in b)
    assert far < 0.01


def test_picking_another_shape(ui):
    s, sv, w = ui({"width": 0.3, "height": 0.3, "center": (0.25, 0.5)})
    n = clip(s).grade.nodes[0]
    two = EffectInstance("matte.shape", {"width": 0.3, "height": 0.3, "center": (0.75, 0.5)})
    s.update_clip("Add", clip(s).id, lambda c: replace(c, grade=Grade((replace(n, matte=(*n.matte, two)),))))
    drag(w, (1440, 500), (1440, 600))
    m = clip(s).grade.nodes[0].matte
    assert m[1].params["center"][1] > 0.55 and m[0].params["center"] == (0.25, 0.5)
    assert sv.overlays._items[-1].target.shape_id == two.id


def test_every_place_param_can_be_dragged(ui):
    d = next(d for d in registry.all_effects() if d.category in registry.PICTURE_CATEGORIES and places(d))
    pid = places(d)[0]
    s, sv, w = ui(transform=Transform(scale_x=0.5, scale_y=0.5))
    sv.overlays.set_mode("transform")
    s.update_clip("Add", clip(s).id, lambda c: replace(c, effects=(EffectInstance(d.id, {pid.id: (0.4, 0.4)}),)))
    assert sv.overlays.mode == "points", "a new effect with places shows its handles"
    a = 480 + 0.4 * 960, 270 + 0.4 * 540
    drag(w, a, (a[0] + 96, a[1] + 108))
    assert clip(s).effects[0].params[pid.id] == pytest.approx((0.5, 0.6), abs=0.003)
    w.grab()


def test_timeline_grade_shapes_cover_the_whole_picture(ui):
    s, sv, w = ui({"width": 0.3, "height": 0.3}, Transform(scale_x=0.2, scale_y=0.2))
    h = sv.overlays._items[-1]
    h.target.set_level("timeline")
    s.edit_timeline("Grade", lambda tl: replace(tl, grade=Grade((GradeNode(matte=(EffectInstance("matte.shape", {"width": 0.5, "height": 0.5}),)),))))
    drag(w, (960 + 480, 540), (960 + 576, 540))
    assert s.timeline.grade.nodes[0].matte[0].params["width"] == pytest.approx(0.6, abs=0.003)
