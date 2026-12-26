import os
import shutil
from fractions import Fraction

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent, QKeySequence

from helpers import project_with
from splicewell.projectio import store
from splicewell.ui import palette
from splicewell.ui.documents import poster_path, when_text, write_poster
from splicewell.ui.main_window import MainWindow


@pytest.fixture
def window(tmp_path, monkeypatch, qtbot):
    monkeypatch.setenv("SPLICEWELL_HOME", str(tmp_path / "home"))
    w = MainWindow()
    w.show()
    yield w
    w.session.mark_saved(w.session.path)
    w.close()


def test_palette_finds_and_runs(window, qtbot):
    p = window.palette
    ran = []
    window.services.actions.add("x.zap", "Zap the frobnicator", lambda: ran.append(1), "", "Clip")
    assert p.matches("zap")[0].id == "x.zap" and p.matches("frob zap")[0].id == "x.zap"
    assert p.matches("svas")[0].id == "file.save_as"
    assert p.matches("qqqq") == []
    p.open()
    qtbot.keyClicks(p.edit, "zap")
    qtbot.keyClick(p.edit, Qt.Key_Return)
    assert ran == [1] and not p.isVisible()
    assert p.matches("")[0].id == "x.zap"  # what was used last comes first


def test_palette_scores_word_starts_over_scattered_letters():
    assert palette.score("sp", "Split clip") > palette.score("sp", "Paste special") > palette.score("slp", "Split clip") > 0


def test_shortcut_editor(window, qtbot, tmp_path):
    from splicewell.ui.settings.keyboard import KeyboardPage, KeyCapture, export_keys, import_keys

    page = KeyboardPage(window.services)
    qtbot.addWidget(page)
    a = window.services.actions
    page.assign("file.save_as", "Ctrl+S")
    assert "It was Save" in page.message.text()
    assert a["file.save"].shortcut().isEmpty() and window.settings["keys"] == {"file.save": "", "file.save_as": "Ctrl+S"}
    export_keys(a, tmp_path / "k.splicekeys")
    page._reset_all()
    assert a["file.save"].shortcut() == QKeySequence("Ctrl+S") and window.settings["keys"] == {}
    page._store(import_keys(a, tmp_path / "k.splicekeys"))
    assert a["file.save_as"].shortcut() == QKeySequence("Ctrl+S")
    page.search.setText("ctrl+s")
    assert not page.items["file.save_as"].isHidden() and page.items["file.quit"].isHidden()
    (tmp_path / "bad.splicekeys").write_text("[]")
    with pytest.raises(ValueError, match="not a file with shortcuts"):
        import_keys(a, tmp_path / "bad.splicekeys")
    cap, got = KeyCapture(), []
    qtbot.addWidget(cap)
    cap.captured.connect(got.append)
    for k, m in ((Qt.Key_Control, Qt.ControlModifier), (Qt.Key_B, Qt.ControlModifier | Qt.ShiftModifier),
                 (Qt.Key_Plus, Qt.KeypadModifier), (Qt.Key_Backspace, Qt.NoModifier)):
        cap.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, k, m))
    assert got == ["Ctrl+Shift+B", "+", ""]


def test_settings_window_opens_every_section(window, qtbot):
    from splicewell.ui.settings.dialog import SettingsDialog

    d = SettingsDialog(window.services, window, "Keyboard")
    qtbot.addWidget(d)
    assert d.stack.currentIndex() == d.list.currentRow() == 5
    qtbot.waitUntil(lambda: d.cache_label.text() not in ("", "Counting"))


def test_relink_dialog_finds_a_moved_folder(window, qtbot, clips, tmp_path):
    from splicewell.ui.dialogs.relink import RelinkDialog

    (tmp_path / "in").mkdir()
    for k in "ab":
        shutil.copy(clips[k], tmp_path / "in" / f"{k}.mp4")
    p, _ = project_with([tmp_path / "in" / "a.mp4", tmp_path / "in" / "b.mp4"])
    (tmp_path / "in").rename(tmp_path / "out")
    window.session.open_project(p)
    d = RelinkDialog(window.session, window.services, window)
    assert len(d.items) == 2 and not d.ok.isEnabled()
    d.search_in(str(tmp_path / "out"))
    qtbot.waitUntil(lambda: len(d.chosen) == 2)
    d.chosen.clear()
    d.choose(d.items[0], str(tmp_path / "out" / d.items[0].name))
    assert len(d.chosen) == 2  # the other one followed
    d._apply()
    assert all(os.path.exists(m.path) for m in window.session.project.media)
    window.session.undo()
    assert not any(os.path.exists(m.path) for m in window.session.project.media)


def test_archive_dialog_runs_in_the_background(window, qtbot, clips, tmp_path):
    from splicewell.ui.dialogs.archive import ArchiveDialog

    p, _ = project_with([clips["a"]])
    window.session.open_project(p)
    d = ArchiveDialog(window.session, window.services, window, "Packed")
    d.folder.setText(str(tmp_path))
    qtbot.waitUntil(lambda: "1 file," in d.size.text())
    d._go()
    qtbot.waitUntil(lambda: any("Collected Packed" in n.text for n in window.notices.items))
    assert store.load(tmp_path / "Packed" / "Packed.splicewell").media[0].path == str(tmp_path / "Packed" / "Media" / "a.mp4")


def test_new_project_form_and_project_settings(window, qtbot):
    from splicewell.ui.dialogs.new_project import NewProjectForm
    from splicewell.ui.dialogs.project_settings import ProjectSettingsDialog
    from splicewell.ui.formats import timeline_format

    f = NewProjectForm()
    qtbot.addWidget(f)
    f.rate.set_value("30000/1001")
    f.size.set_value("custom")
    f._size_changed()
    f.width_.set_value(1001)
    name, kw = f.values()
    assert (name, kw) == ("Untitled", {"width": 1002, "height": 1080, "fps": Fraction(30000, 1001)})
    window.documents.new(name, **kw)
    assert timeline_format(window.session.project)["fps"] == Fraction(30000, 1001)
    d = ProjectSettingsDialog(window.session, window.services, window)
    d.rate.set_value("25")
    d._apply()
    assert window.session.project.settings == {"timeline.fps": Fraction(25)}
    assert window.session.timeline.fps == Fraction(30000, 1001)


def test_welcome_and_back(window, qtbot, tmp_path, clips):
    p, tid = project_with([clips["a"]])
    f = store.save(p, tmp_path / "Film.splicewell")
    window.documents.add_recent(str(f))
    window.documents.add_recent(str(tmp_path / "gone.splicewell"))
    window.begin()
    assert window.stack.currentWidget() is window.welcome
    assert [(c.name, c.missing) for c in window.welcome.grid.cards] == [("gone", True), ("Film", False)]
    window.welcome.grid.cards[1].click()
    qtbot.waitUntil(lambda: window.session.path == str(f))
    assert window.stack.currentWidget() is not window.welcome
    window.documents.close_project()
    assert window.stack.currentWidget() is window.welcome and window.session.path == ""
    write_poster(p, tid, 3, poster_path(f))
    assert poster_path(f).stat().st_size > 500


def test_versions_dialog_opens_an_older_one(window, tmp_path, clips):
    from dataclasses import replace

    from splicewell.ui.dialogs.versions import VersionsDialog

    p, _ = project_with([clips["a"]])
    f = store.save(replace(p, settings={"n": 1}), tmp_path / "V.splicewell")
    store.save(replace(p, settings={"n": 2}), f)
    window.documents.open(f, wait=True)
    d = VersionsDialog(window.documents, window)
    assert d.list.count() == 1
    d._open()
    assert window.session.project.settings == {"n": 1} and window.session.dirty and window.session.path == str(f)


def test_errors_nobody_caught_are_told_once_and_the_work_kept(window, qtbot, monkeypatch):
    import sys
    from dataclasses import replace

    from splicewell.ui import crash

    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    import threading

    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    crash.CrashGuard(window)
    window.session.edit_timeline("x", lambda tl: replace(tl, name="keep me"))
    for _ in range(2):
        try:
            raise ZeroDivisionError("boom")
        except ZeroDivisionError:
            sys.excepthook(*sys.exc_info())
    qtbot.waitUntil(lambda: bool(window.notices.items))
    assert [n.text for n in window.notices.items] == [
        "Something went wrong and the last step may not have finished. Your unsaved work was put in a safe place."]
    assert window.documents.recovery.folder.joinpath("project.splicewell").exists()
    text = crash.diagnostics(window.services)
    assert "FFmpeg" in text and "Splicewell" in text


def test_dates_read_like_people_write():
    from datetime import datetime

    now = datetime(2026, 5, 5, 12)
    assert when_text(datetime(2026, 5, 5, 9, 5), now) == "Today at 09:05"
    assert when_text(datetime(2026, 5, 4, 23, 0), now) == "Yesterday at 23:00"
    assert when_text(datetime(2026, 3, 3), now) == "3 March 2026"


def test_settings_reach_the_parts_that_use_them(window):
    s = window.settings
    s.set("playback.quality", "half")
    assert window.services.player.quality == "half"
    window.services.player.quality = "quarter"
    assert s["playback.quality"] == "quarter"
    s.set("playback.cache_mb", 256)
    assert window.services.media._limit == 128 << 20  # half, the finished frames get the rest
    assert window.services.renderer.limit == window.services.player.store.budget == 64 << 20
    s.set("audio.device", "Somewhere")
    assert window.services.sound_device.device == "Somewhere"
    s.reset("audio.")
    assert window.services.sound_device.device is None
