from dataclasses import replace

import pytest

from helpers import decode_file, project_with
from splicewell.export import presets
from splicewell.model import Marker
from splicewell.ui.export import panel as export_panel
from splicewell.ui.export import queue as queue_panel
from splicewell.ui.services import Services
from splicewell.ui.session import EditorSession


@pytest.fixture
def ui(clips, tmp_path, monkeypatch, qtbot):
    monkeypatch.setenv("SPLICEWELL_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SPLICEWELL_RENDERER", "cpu")
    p, _ = project_with([clips["a"]], frames=24, width=320, height=180)
    session, services = EditorSession(p), Services()
    services.notes = []
    services.notify = lambda text, level="warn", action="", do=None: services.notes.append((level, text))
    services.attach(session)
    services.exports.set(folder=str(tmp_path))
    x = export_panel.create(session, services)
    qtbot.addWidget(x)
    x.resize(512, 700)
    x.show()
    yield session, services, x, tmp_path
    services.close()


def ready(qtbot, x, ok=True):
    qtbot.waitUntil(lambda: x._ready is ok and not x._check.isActive(), timeout=8000)


def pick(field, value):
    """What a person choosing from a drop-down does."""
    i = field.findData(value)
    assert i >= 0, value
    field.setCurrentIndex(i)
    field.edited.emit(value, True)


def test_every_preset_shows_and_checks(ui, qtbot):
    _s, services, x, _d = ui
    for p in presets.PRESETS.values():
        x.use(p)
        assert services.exports.state.preset == p.id and p.name in x.title.text() and not x.reset.isVisible()
        if p.id == "master-dnxhr":
            continue
        ready(qtbot, x)
        assert x.guess.text().startswith("Timeline 1")


def test_changing_the_form(ui, qtbot):
    _s, services, x, _d = ui
    st = lambda: services.exports.state.settings  # noqa: E731
    x.use(presets.PRESETS["online-1080"])
    pick(x.size, "size:1080x1920")
    assert (st().width, st().height) == (1080, 1920) and x.reset.isVisible() and x.rows["fit"].isVisible()
    pick(x.box, "webm")
    assert st().video_codec == "vp9" and st().audio_codec == "opus" and x.rows["alpha"].isVisible()
    pick(x.box, "mov")
    pick(x.codec, "prores")
    assert st().profile == "standard" and x.rows["profile"].isVisible() and not x.rows["quality"].isVisible() and not x.rows["depth"].isVisible()
    pick(x.box, "wav")
    assert st().video_codec == "" and not x.picture.isVisible() and st().audio_codec == "pcm24" and not x.advanced.isVisible()
    pick(x.box, "mp4")
    assert st().video_codec == "h264" and x.picture.isVisible()
    pick(x.quality, "bitrate")
    assert st().video_bitrate > 0 and x.rows["mbps"].isVisible()
    x.mbps.edited.emit(12.5, True)
    assert st().video_bitrate == 12_500_000
    x.sound.toggled.emit(False)
    assert st().audio_codec == "" and not x.rows["kbps"].isVisible()
    x.reset.click()
    assert st() == presets.PRESETS["online-1080"].settings()


def test_save_and_use_own_preset(ui, qtbot):
    _s, services, x, _d = ui
    pick(x.rate, None)
    pick(x.quality, "draft")
    x.save_preset("Rough cut")
    assert services.exports.state.preset == "mine:rough-cut" and x.list.item(0).text() == "Mine"
    x.use(presets.PRESETS["gif"])
    x.use(presets.find("Rough cut"))
    assert services.exports.state.settings.quality == "draft"
    x._delete(presets.find("Rough cut"))
    assert services.exports.state.preset == "custom" and x.list.item(0).text() == "Online"


def test_export_now_and_queue_panel(ui, qtbot):
    session, services, x, d = ui
    q = services.exports.queue
    y = queue_panel.create(session, services)
    qtbot.addWidget(y)
    y.resize(360, 400)
    y.show()
    assert y.empty.isVisible()
    x.use(presets.PRESETS["custom"])
    pick(x.size, "timeline")
    pick(x.speed, "fast")
    x.name.edited.emit("First {fps}", True)
    ready(qtbot, x)
    x.go(False)
    assert len(y.rows) == 1 and y.run.isVisible() and y.run.text() == "Start"
    x.name.edited.emit("Second", True)
    ready(qtbot, x)
    with qtbot.waitSignal(q.idle, timeout=20000):
        x.go(True)
        assert q.current.name == "Second"
    assert [i.state for i in q.items] == ["done", "done"]
    assert len(decode_file(d / "First 24.mp4")[0]) == 24 and (d / "Second.mp4").exists()
    assert ("info", f"Second.mp4 is ready, {services.notes[0][1].split(', ')[1]}") in services.notes
    qtbot.waitUntil(lambda: not services.jobs.visible(), timeout=2000)
    assert "took" in next(iter(y.rows.values())).state.text()
    q.clear_finished()
    assert not y.rows and y.empty.isVisible()


def test_quitting_asks_while_an_export_runs(ui, qtbot, monkeypatch):
    from splicewell.ui.export import service

    _s, services, x, _d = ui
    asked = []
    monkeypatch.setattr(service, "ask", lambda *a: asked.append(a) or "stay")
    assert services.exports.may_quit(None) and not asked
    with qtbot.waitSignal(services.exports.queue.idle, timeout=30000):
        services.exports.set(settings=replace(services.exports.state.settings, short_side=0, speed="fast"))
        services.exports.quick()
        assert not services.exports.may_quit(None) and "still exporting" in asked[0][1]


def test_reorder_by_keys(ui, qtbot):
    session, services, x, _d = ui
    y = queue_panel.create(session, services)
    qtbot.addWidget(y)
    q = services.exports.queue
    ready(qtbot, x)
    for _ in range(3):
        services.exports.submit(False)
    a, b, c = (i.id for i in q.items)
    assert len({i.settings.path for i in q.items}) == 3
    y.nudge(a, 1)
    assert [i.id for i in q.items] == [b, a, c]
    y.nudge(c, -1)
    assert [i.id for i in q.items] == [b, c, a]
    y._target = b
    y._drop(a)
    assert [i.id for i in q.items] == [a, b, c]


def test_missing_media_and_empty_timeline(ui, qtbot):
    session, services, x, _d = ui
    ready(qtbot, x)
    p = session.project
    session.apply("Lose it", lambda p: replace(p, media=(replace(p.media[0], path="/gone/beach.mp4"),)))
    ready(qtbot, x, False)
    qtbot.waitUntil(lambda: "beach.mp4" in x.warning.text(), timeout=5000)
    assert x.anyway.isVisible() and not x.now_button.isEnabled()
    x.anyway.setChecked(True)
    ready(qtbot, x)
    session.open_project(replace(p, timelines=(replace(p.timelines[0], tracks=()),)))
    qtbot.waitUntil(lambda: "empty" in x.warning.text(), timeout=5000)
    assert not x.now_button.isEnabled()
    services.exports.quick()
    assert services.notes[-1] == ("warn", "There is nothing in this range to export.")


def test_sections_and_memory(ui, qtbot):
    session, services, x, d = ui
    session.edit_timeline("Mark", lambda tl: replace(tl, markers=(Marker(10, "Two"),)))
    x.span.edited.emit("sections", True)
    names = [n for n, _ in services.exports.plan()]
    assert names == ["Timeline 1 Section 1", "Timeline 1 Two"]
    x.use(presets.PRESETS["gif"])
    services.exports.remember()
    from splicewell.ui.export.service import State

    again = State.read(Services().settings["export.last"])
    assert again == services.exports.state and again.span == "sections" and again.folder == str(d)
    assert State.read({"preset": 3}) == State()


def test_a_typed_name_stays_with_its_project(ui, qtbot):
    session, services, x, d = ui
    center, first = services.exports, session.project
    center.set(name="Final cut")
    session.open_project(first)
    assert center.state.name == "Final cut"
    session.open_project(replace(first, id="another"))
    assert center.state.name == "{timeline}" and center.state.folder == str(d)
    center.set(name="{project} master")
    session.open_project(first)
    assert center.state.name == "{project} master"


def test_narrow_panel_swaps_the_list_for_a_drop_down(ui, qtbot):
    x = ui[2]
    assert x.side.isVisible() and not x.preset_box.isVisible()
    x.resize(400, 700)
    qtbot.waitUntil(lambda: x.preset_box.isVisible(), timeout=2000)
    pick(x.preset_box, "gif")
    assert ui[1].exports.state.preset == "gif"


def test_a_grade_that_is_off_is_told_before_export(ui, qtbot):
    from splicewell.model.types import EffectInstance, Grade, GradeNode, replace_clip

    s, _services, x, _d = ui
    ready(qtbot, x)
    assert not x.warning.text()
    c = s.timeline.video_tracks()[0].clips[0]
    g = Grade((GradeNode(effects=(EffectInstance("color.exposure", {"stops": 1.0}),)),), enabled=False)
    s.edit_timeline("Grade", lambda tl: replace_clip(tl, replace(c, grade=g)))
    qtbot.waitUntil(lambda: "turned off" in x.warning.text(), timeout=5000)
    assert c.name in x.warning.text() and x._ready
