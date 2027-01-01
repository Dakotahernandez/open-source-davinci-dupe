import json
import sys
from dataclasses import replace

import pytest

from splicewell.projectio import store
from splicewell.ui.dialogs import ask as asking
from splicewell.ui.main_window import MainWindow
from splicewell.ui.services import Services


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("SPLICEWELL_HOME", str(tmp_path / "home"))
    return tmp_path


@pytest.fixture
def window(home, qtbot):
    w = MainWindow()
    w.show()
    yield w
    w.session.mark_saved(w.session.path)
    w.close()


def rename(w, name):
    w.session.edit_timeline("Rename timeline", lambda tl: replace(tl, name=name))


def test_menus_come_from_the_registry(window, qtbot):
    a = window.services.actions
    texts = lambda m: [x.text() for x in window.menus.menus[m].actions() if not x.isSeparator()] if m in window.menus.menus else []  # noqa: E731
    assert "Save" in texts("File") and texts("File")[-1] == "Quit"
    ran = []
    a.add("clip.test", "Test it", lambda: ran.append(1), "Ctrl+Alt+Shift+T", "Clip", "x", enabled=lambda: bool(ran))
    qtbot.waitUntil(lambda: "Test it" in texts("Clip"))
    assert not a["clip.test"].isEnabled()
    ran.append(0)
    window.menus.menus["Clip"].aboutToShow.emit()
    assert a["clip.test"].isEnabled()
    a.trigger("clip.test")
    assert ran == [0, 1]


def test_undo_says_what_it_undoes(window):
    rename(window, "x")
    window.services.actions.refresh()
    assert window.services.actions["edit.undo"].text() == "Undo rename timeline"


def test_first_shortcut_wins_and_choices_beat_defaults(window):
    a = window.services.actions
    a.add("t.one", "One", lambda: None, "Ctrl+Alt+1")
    a.add("t.two", "Two", lambda: None, "Ctrl+Alt+1")
    assert a.owner("Ctrl+Alt+1").id == "t.one" and a["t.two"].shortcut().isEmpty()
    a.set_overrides({"t.two": "Ctrl+Alt+1"})
    assert a.owner("Ctrl+Alt+1").id == "t.two" and a["t.one"].shortcut().isEmpty()


def test_save_open_and_recent(window, home, qtbot):
    d, f = window.documents, home / "Trip.splicewell"
    rename(window, "Cut 1")
    d._write(str(f), wait=False)
    qtbot.waitUntil(lambda: not window.session.dirty)
    assert window.windowTitle().startswith("Trip") and d.recent() == [str(f)]
    d.new()
    assert window.session.path == ""
    d.open(f)
    qtbot.waitUntil(lambda: window.session.path == str(f))
    assert window.session.timeline.name == "Cut 1" and not window.session.dirty and window.isEnabled()


def test_edits_during_a_save_stay_unsaved(window, home, qtbot):
    rename(window, "a")
    window.documents._write(str(home / "x.splicewell"), wait=False)
    rename(window, "b")
    qtbot.waitUntil(lambda: window.session.path != "")
    assert window.session.dirty


def test_unsaved_changes_are_asked_about(window, monkeypatch, home):
    rename(window, "a")
    monkeypatch.setattr(asking, "ask", lambda *a, **k: "cancel")
    window.close()
    assert window.isVisible() and not window.documents.new()
    monkeypatch.setattr(asking, "ask", lambda *a, **k: "discard")
    assert window.documents.new() and not window.session.dirty


def test_autosave_and_recovery(home, qtbot):
    a = MainWindow()
    rename(a, "Precious")
    a.documents.autosave()
    qtbot.waitUntil(lambda: a.documents._kept is a.session.project)
    a.documents.recovery._lock.drop()  # the process dies
    b = MainWindow()
    (lost,) = b.documents.lost()
    assert b.documents.recover(lost)
    assert b.session.timeline.name == "Precious" and b.session.dirty
    assert b.documents.recovery.folder.joinpath("project.splicewell").exists() and not lost.folder.exists()
    for w in (a, b):
        w.session.mark_saved("")
        w.close()


def test_a_change_is_kept_within_seconds(window, qtbot):
    window.services.settings.set("autosave.seconds", 1)
    for n in ("one", "two"):
        rename(window, n)
        qtbot.waitUntil(lambda: window.documents._kept is window.session.project, timeout=5000)


def test_damaged_file_opens_the_newest_backup(window, home, monkeypatch):
    f = home / "d.splicewell"
    for n in ("one", "two"):
        rename(window, n)
        store.save(window.session.project, f)
    f.write_bytes(b"\0\0")
    asked = []
    monkeypatch.setattr(asking, "ask", lambda _p, title, *_a, **_k: asked.append(title) or "backup")
    window.session.mark_saved("")
    window.documents.open(f, wait=True)
    assert asked == ["This project file is damaged"]
    assert window.session.timeline.name == "one" and window.session.dirty and window.session.path == str(f)


def test_layout_comes_back_and_resets(home, qtbot):
    w = MainWindow()
    w.show()
    page = w.page
    outer = w._outer[page]
    if outer.count() < 2:
        pytest.skip("one row only")
    before = outer.sizes()
    outer.setSizes([300, 700])
    got = outer.sizes()
    w.close()
    w2 = MainWindow()
    w2.show()
    sizes = w2._outer[page].sizes()  # shares, since a small screen may make the window lower
    assert abs(sizes[0] / sum(sizes) - got[0] / sum(got)) < 0.1  # the panels' smallest heights count for more there
    w2.reset_layout()
    sizes = w2._outer[page].sizes()
    assert abs(sizes[0] / sum(sizes) - before[0] / sum(before)) < 0.08
    w2.close()


def test_a_broken_panel_is_told_not_fatal(home, qtbot, monkeypatch):
    from splicewell.ui import main_window as mw

    real = mw.importlib.import_module

    def imp(name, *a):
        if name.endswith("inspector.panel") or name.endswith("timeline.panel") or name.endswith("viewer.program"):
            raise RuntimeError("boom")
        return real(name, *a)

    monkeypatch.setattr(mw.importlib, "import_module", imp)
    w = MainWindow()
    assert "viewer" not in w.panels or any("viewer panel could not start" in n.text for n in w.notices.items)
    w.close()


def test_jobs_report_cancel_and_fail(home, qtbot):
    s = Services()
    got, bad = [], []

    def slow(job):
        while True:
            job.report(0.5, "half")
            job.check()

    j = s.jobs.run("Slow", slow)
    qtbot.waitUntil(lambda: j.progress == 0.5)
    with qtbot.waitSignal(j.cancelled_):
        j.cancel()
    s.jobs.run("Fine", lambda _j: 42, got.append)
    s.jobs.run("Bad", lambda _j: 1 / 0, failed=bad.append)
    qtbot.waitUntil(lambda: got == [42] and bad == ["division by zero"])
    ext = s.jobs.add("Outside")
    ext.report(0.2)
    ext.finish("x")
    qtbot.waitUntil(lambda: not s.jobs.jobs)
    s.close()


def test_settings_file_is_forgiving(tmp_path):
    from splicewell.config import Settings

    f = tmp_path / "settings.json"
    f.write_text(json.dumps({"autosave.seconds": 0, "autosave.on": "yes", "from.the.future": 3}))
    s = Settings(f)
    assert s["autosave.seconds"] == 1 and s["autosave.on"] is True
    seen = []
    s.on_change(lambda k, v: seen.append((k, v)))
    s.set("autosave.seconds", 90)
    s.reset("autosave.")
    assert seen == [("autosave.seconds", 90), ("autosave.seconds", 3)]
    assert json.loads(f.read_text())["from.the.future"] == 3
    f.write_text("{oops")
    assert Settings(f)["autosave.seconds"] == 3


def test_two_windows_keep_each_others_settings(tmp_path):
    from splicewell.config import Settings

    a, b = Settings(tmp_path / "s.json"), Settings(tmp_path / "s.json")
    a.set("autosave.seconds", 90)
    b.set("playback.cache_mb", 512)
    c = Settings(tmp_path / "s.json")
    assert (c["autosave.seconds"], c["playback.cache_mb"]) == (90, 512)


def test_a_file_someone_else_saved_is_not_replaced_silently(window, home, monkeypatch):
    f = store.save(window.session.project, home / "Shared.splicewell")
    window.documents.open(f, wait=True)
    rename(window, "mine")
    theirs = replace(window.session.project, settings={"by": "someone else"})
    store.save(theirs, f)
    answers = iter(["cancel", "replace"])
    monkeypatch.setattr(asking, "ask", lambda *a, **k: next(answers))
    assert not window.documents.save(wait=True) and store.load(f).settings == {"by": "someone else"}
    assert window.documents.save(wait=True) and store.load(f).timelines[0].name == "mine"
    assert store.load(store.list_backups(f)[0][0]).settings == {"by": "someone else"}
    rename(window, "again")
    assert window.documents.save(wait=True)  # no question about our own save


def test_begin_starts_every_panel(window, qtbot):
    window.begin()
    want = {pid for _pg, pid in window._slots}
    qtbot.waitUntil(lambda: set(window.panels) == want, timeout=15000)
    assert None not in window.panels.values()
    used = {}
    for c in window.services.actions.commands.values():
        if c.default:
            used.setdefault(c.default, []).append(c.id)
    assert {k: v for k, v in used.items() if len(v) > 1} == {}, "two commands have the same shortcut"
    if sys.platform != "linux":
        return  # sizes below are measured with one known font
    for pid in window.page_buttons:
        window.show_page(pid)
        need = window.minimumSizeHint()
        assert need.width() <= 1280 and need.height() <= 720, f"the {pid} page does not fit a small laptop"
    for name, menu in window.menus.menus.items():
        assert menu.sizeHint().height() <= 720, f"the {name} menu is too tall, fold a group in menus.py"


def test_closing_asks_before_it_stops_work(window, monkeypatch, qtbot):
    job = window.services.jobs.add("Collecting Film")
    asked = []
    monkeypatch.setattr(asking, "ask", lambda _p, _t, text, *_a, **_k: asked.append(text) or "no")
    window.close()
    assert window.isVisible() and asked == ["Collecting Film is not finished."]
    job.finish()
    qtbot.waitUntil(lambda: not window.services.jobs.jobs)



def test_tabs_are_remembered_by_name(home, qtbot):
    w = MainWindow()
    w.show()
    w.show_panel("subtitles")
    w.show_panel("effects")
    w.show_panel("source")
    d = w._layout_of("edit")
    assert {"subtitles", "effects"} <= set(d["front"]) and "library" not in d["front"]
    w.close()
    w2 = MainWindow()
    front = lambda: {p for (g, p), (lay, tabs) in w2._slots.items() if g == "edit" and tabs.currentWidget() is lay.parentWidget()}  # noqa: E731
    assert {"subtitles", "effects", "viewer"} <= front(), "an empty source viewer does not cover the result"
    w2.reset_layout()
    assert {"inspector", "library", "viewer"} <= front()
    w2._set_layout("edit", {**d, "front": ["gone", "subtitles"]})
    assert "subtitles" in front()
    w2._set_layout("edit", {**{k: v for k, v in d.items() if k != "front"}, "tabs": [[1, 0, 0], [1]]})
    assert "timeline" in front(), "numbers from an older version are left alone"
    w2.session.mark_saved("")
    w2.close()


def test_add_title_command_puts_the_cursor_in_its_text(window, qtbot):
    from PySide6.QtWidgets import QPlainTextEdit

    window.show_page("edit")
    qtbot.waitUntil(lambda: "effects.add_title" in window.services.actions, timeout=8000)
    window.show_panel("subtitles")
    window.services.actions.trigger("effects.add_title")
    c = window.session.selected_clips()[0]
    assert c.kind == "title"
    field = next(e for e in window.panel("inspector").findChildren(QPlainTextEdit) if not e.isHidden())
    assert field.textCursor().hasSelection() and window.panel("inspector").isVisible()


def test_playing_brings_the_viewer_in_front_of_the_source(window):
    window.show_page("edit")
    window.show_panel("source")
    lay, tabs = window._slots["edit", "viewer"]
    assert tabs.currentWidget() is not lay.parentWidget()
    window.services.player.state_changed.emit(True)
    assert tabs.currentWidget() is lay.parentWidget()


def test_no_menu_takes_the_alt_key_of_a_command(window):
    """Alt+S would do nothing at all when both a menu and a command answer to it."""
    assert window.menus.menus["File"].title() == "&File"
    window.services.actions.add("test.alt", "Test", lambda: None, "Alt+F")
    window.menus.build()
    used = {k.toString() for c in window.services.actions.commands.values() for k in c.action.shortcuts()}
    for name, menu in window.menus.menus.items():
        i = menu.title().find("&")
        assert i < 0 or f"Alt+{menu.title()[i + 1].upper()}" not in used, name

