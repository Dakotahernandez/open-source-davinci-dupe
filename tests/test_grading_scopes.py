from types import SimpleNamespace

import numpy as np
import pytest

from splicewell.ui.grading import scopes
from splicewell.ui.services import Services
from splicewell.ui.session import EditorSession
from test_grading_nodes import solid_project


@pytest.fixture
def panel(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("SPLICEWELL_HOME", str(tmp_path))
    s, sv = EditorSession(solid_project()), Services()
    w = scopes.create(s, sv)
    qtbot.addWidget(w)
    w.resize(460, 380)
    yield w
    w.worker.close()
    w.target.worker.close()
    sv.close()


def hand_fed(w):
    """Stop the small picture of the clip from taking the place of the frames a test sends."""
    w.player = SimpleNamespace(last_frame=picture(0))


def picture(level):
    return np.full((90, 160, 4), level, np.uint8)


@pytest.mark.parametrize("kind", [k for k, _ in scopes.KINDS])
def test_every_kind_draws(kind):
    a = scopes.draw(kind, picture(128), 200, 120, 1.0)
    assert a.dtype == np.uint8 and a.shape[2] == 4 and a.shape[0] == 120


def test_only_measures_while_shown(panel, qtbot):
    hand_fed(panel)
    panel._frame(picture(200), 0)
    qtbot.wait(60)
    assert panel.panes[0].image is None and panel.worker.idle
    panel.show()
    panel._frame(picture(200), 0)
    qtbot.waitUntil(lambda: all(p.image is not None for p in panel.panes[: panel.count]), timeout=3000)
    panel.grab()


def test_trace_follows_the_level(panel, qtbot):
    hand_fed(panel)
    panel.set_count(1)
    panel.panes[0].set_kind("waveform")
    panel.show()
    rows = []
    for level in (51, 204):
        panel.panes[0].image = None
        panel._frame(picture(level), 0)
        qtbot.waitUntil(lambda: panel.panes[0].image is not None, timeout=3000)
        im = panel.panes[0].image
        x = im.width() // 2
        rows.append(max(range(im.height()), key=lambda y: im.pixelColor(x, y).green()) / im.height())
    assert rows[0] == pytest.approx(0.78, abs=0.04) and rows[1] == pytest.approx(0.22, abs=0.04)


def test_many_frames_do_not_queue_up(panel, qtbot, monkeypatch):
    hand_fed(panel)
    calls = []
    monkeypatch.setattr(scopes, "draw", lambda kind, rgb, w, h, gain: calls.append(int(rgb[0, 0, 0])) or np.zeros((8, 8, 4), np.uint8))
    panel.set_count(1)
    panel.show()
    for i in range(100):
        panel._frame(picture(i), i)
        qtbot.wait(1)
    qtbot.waitUntil(lambda: bool(calls) and calls[-1] == 99, timeout=3000)
    assert len(calls) < 15


def test_choices_are_kept(panel, qtbot):
    panel.set_count(4)
    panel.panes[2].set_kind("chromaticity")
    again = scopes.create(panel.session, panel.services)
    qtbot.addWidget(again)
    assert again.count == 4 and again.panes[2].kind == "chromaticity"
    again.worker.close()


def test_without_a_player_the_small_picture_is_measured(panel, qtbot):
    panel.show()
    qtbot.waitUntil(lambda: panel.panes[0].image is not None, timeout=3000)


def test_letters_round_the_vectorscope_stay_inside(qtbot):
    from splicewell.color import scopes as measure

    for size in ((226, 340), (240, 200), (180, 300)):
        w = scopes.ScopePane("vectorscope", lambda: None)
        qtbot.addWidget(w)
        w.resize(*size)
        r = w._box()
        for name, x, _y in measure.vector_marks(round(r.width())):
            c = r.width() / 2
            side = r.left() + x + (11 if x > c else -11)
            assert 6 <= side <= size[0] - 6, (size, name)
