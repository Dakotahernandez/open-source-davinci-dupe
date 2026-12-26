import json

import numpy as np
import pytest

from splicewell.effects import registry
from splicewell.effects.registry import RenderContext
from splicewell.engine.cpu import run_grade
from splicewell.engine.plan import grade_plan
from splicewell.model.params import Animated
from splicewell.model.serialize import project_from_data, project_to_data
from splicewell.ui.grading import graph, lookfile, looks
from splicewell.ui.grading.builtin_looks import LOOKS, grade_of
from splicewell.ui.services import Services
from splicewell.ui.session import EditorSession
from test_grading_nodes import solid_project


@pytest.fixture
def panel(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("SPLICEWELL_HOME", str(tmp_path / "home"))
    s, sv = EditorSession(solid_project(2)), Services()
    w = looks.create(s, sv)
    qtbot.addWidget(w)
    w.resize(280, 460)
    w.show()
    yield w
    w.target.worker.close()
    sv.close()


def ramp():
    x = np.linspace(0, 1, 64, dtype=np.float32)
    img = np.ones((36, 64, 4), np.float32)
    img[..., 0], img[..., 1], img[..., 2] = x, np.linspace(0, 1, 36, dtype=np.float32)[:, None], x[::-1]
    return img


@pytest.mark.parametrize("look", LOOKS, ids=lambda x: x.id)
def test_built_in_looks(look):
    g = grade_of(look)
    for n in g.nodes:
        for e in (*n.effects, *n.matte):
            d = registry.get(e.type)
            assert d and set(e.params) <= {p.id for p in d.params}, f"{look.id}: {e.type}"
    assert sum(len(n.effects) + len(n.matte) for n in g.nodes) == sum(len(r) for _, r in look.nodes)
    img = ramp()
    out = run_grade(img, grade_plan(g, 0), RenderContext(64, 36, 64 / 1920))
    d = np.abs(out[..., :3] - img[..., :3]).mean()
    assert np.isfinite(out).all() and 0.01 < d < 0.35
    y = out[..., :3] @ np.array([0.2126, 0.7152, 0.0722])
    assert y.max() < 1.3 and y.min() > -0.3


def test_grab_apply_rename_delete(panel, qtbot, monkeypatch):
    t, s = panel.target, panel.session
    t.set("color.primaries", {"contrast": 1.4}, "Contrast")
    t.toggle_key("color.primaries", ["contrast"])
    qtbot.waitUntil(lambda: t.base is not None, timeout=3000)
    panel.grab_still()
    still = s.project.stills[0]
    assert still.name == "Solid 0" and not lookfile.picture_from(still.image).isNull()
    assert not any(isinstance(v, Animated) for n in still.grade.nodes for e in n.effects for v in e.params.values())
    assert panel.tab == "saved" and panel.picked is still
    s.set_playhead(60)
    panel.use(still.id)
    assert t.clip.id == "c1" and t.value("color.primaries", "contrast") == 1.4 and t.node.id != still.grade.nodes[-1].id
    panel.append(still.id)
    assert len(t.grade.nodes) == 2
    monkeypatch.setattr(looks.QInputDialog, "getText", lambda *_a, **_k: ("Harsh", True))
    panel.rename(still.id)
    panel.grab_still()
    assert [x.name for x in s.project.stills] == ["Harsh", "Solid 1"]
    panel.delete(still.id)
    assert len(s.project.stills) == 1 and panel.lists["saved"].count() == 1
    assert project_from_data(json.loads(json.dumps(project_to_data(s.project)))) == s.project


def test_append_to_an_empty_grade_adds_no_spare_node(panel):
    panel.show_tab("builtin")
    panel.append("cold_harbour")
    assert [n.label for n in panel.target.grade.nodes] == ["Balance", "Tone"]


def test_look_files(panel, tmp_path, qtbot):
    panel.show_tab("builtin")
    panel.lists["builtin"].setCurrentRow(1)
    path = lookfile.save(tmp_path / "Mine", panel.picked)
    assert path.name == "Mine.splicewell-look"
    again = lookfile.load(path)
    old = panel.picked.grade
    assert again.name == "Cold harbour" and [n.effects[0].params for n in again.grade.nodes] == [n.effects[0].params for n in old.nodes]
    assert not {n.id for n in again.grade.nodes} & {n.id for n in old.nodes}
    notes = []
    panel.services.notify = lambda text, *_a: notes.append(text)
    assert panel.import_paths([path, path]) == 2 and len(panel.session.project.stills) == 2
    bad = tmp_path / "bad.splicewell-look"
    for text in ("{", "[]", '{"app": "splicewell", "kind": "look", "version": 9}',
                 '{"app": "splicewell", "kind": "look", "version": 1, "grade": {"nodes": [{"effects": 3}]}}',
                 '{"app": "splicewell", "kind": "look", "version": 1, "grade": 5}'):
        bad.write_text(text)
        assert panel.import_paths([bad]) == 0
    assert len(notes) == 5 and all("bad.splicewell-look" in n for n in notes)


def test_built_in_pictures_follow_the_clip(panel, qtbot):
    panel.show_tab("builtin")
    w = panel.lists["builtin"]
    qtbot.waitUntil(lambda: isinstance(w.item(0).data(looks.PIC), looks.QPixmap), timeout=5000)
    assert not w.item(0).data(looks.PIC).isNull()
    panel.grab()


def test_compare_uses_the_viewer_wipe(panel, qtbot):
    from types import SimpleNamespace

    panel.player = SimpleNamespace(reference=None, compare=False, last_frame=np.full((9, 16, 4), 90, np.uint8), last_frame_index=0, bypass="")
    panel.grab_still()
    panel.toggle_compare()
    assert panel.player.compare and panel.player.reference.shape == (9, 16, 4)
    assert abs(int(panel.player.reference[4, 8, 0]) - 90) < 4
    panel.toggle_compare()
    assert not panel.player.compare and panel.player.reference is None


def test_fresh_grade_runs_the_same():
    g = grade_of(LOOKS[-1])
    img, ctx = ramp(), RenderContext(64, 36, 0.03)
    assert np.array_equal(run_grade(img, grade_plan(g, 0), ctx), run_grade(img, grade_plan(graph.fresh(g), 0), ctx))


def test_delete_in_the_list_is_not_the_window_shortcut(panel, qtbot):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent

    panel.grab_still()
    w = panel.lists["saved"]
    e = QKeyEvent(QEvent.ShortcutOverride, Qt.Key_Delete, Qt.NoModifier)
    e.ignore()
    w.event(e)
    assert e.isAccepted()
    qtbot.keyClick(w, Qt.Key_Delete)
    assert panel.session.project.stills == ()
