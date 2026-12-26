"""Every command in every state: nothing raises, no error is logged, and what opens also closes."""

import logging
import sys
import time
from dataclasses import replace

import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication, QDialog, QMenu

from helpers import project_with
from splicewell.model import new_project
from splicewell.ui.main_window import MainWindow

# These end the window, or put a program outside it on the screen.
SKIP = {"file.quit", "help.show_log"}


class Watch(logging.Handler):
    """Collects exceptions and logged errors, and puts away whatever opens."""

    def __init__(self):
        super().__init__(logging.ERROR)
        self.bad: list[str] = []
        self.now = ""
        self.opened: set[str] = set()
        self.on = False

    def start(self):
        self.on = True
        QTimer.singleShot(5, self.put_away)

    def emit(self, r):
        self.bad.append(f"{self.now}: {r.getMessage()} {r.exc_info[1]!r}" if r.exc_info else f"{self.now}: {r.getMessage()}")

    def hook(self, kind, e, tb):
        import traceback

        self.bad.append(f"{self.now}: " + "".join(traceback.format_exception(kind, e, tb)[-4:]))

    def put_away(self):
        if not self.on:
            return
        QTimer.singleShot(5, self.put_away)  # first, since what closes here may open another and wait for it
        pop = QApplication.activePopupWidget()
        if isinstance(pop, QMenu):
            pop.close()
        for w in QApplication.topLevelWidgets():
            if isinstance(w, QDialog) and w.isVisible():
                self.opened.add(type(w).__name__)
                w.reject()


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    from helpers import make_clip

    d = tmp_path_factory.mktemp("sweep")
    return [make_clip(d / "one.mp4", size=(64, 36)), make_clip(d / "two.mp4", size=(64, 36), offset=100)]


def spin(ms: float) -> None:
    end = time.monotonic() + ms / 1000
    while True:
        QApplication.processEvents(QEventLoop.AllEvents, 20)  # with no limit it need not end while playing
        if time.monotonic() >= end:
            return
        time.sleep(0.001)


@pytest.fixture
def window(tmp_path, monkeypatch, qtbot):
    monkeypatch.setenv("SPLICEWELL_HOME", str(tmp_path / "home"))
    w = MainWindow()
    w.show()
    for pid in ("edit", "grade", "sound", "export", "edit"):
        w.show_page(pid)
    yield w
    w.session.mark_saved(w.session.path)
    w._may_stop_jobs = lambda: True  # it asks about work that is still going on
    w.close()


def clips_of(files, frames):
    return project_with(files, frames)[0]


def lock_all(p):
    tl = p.timelines[0]
    return p.with_timeline(replace(tl, tracks=tuple(replace(t, locked=True) for t in tl.tracks)))


def lose_media(p):
    return replace(p, media=tuple(replace(m, path=m.path + ".gone", id=m.id) for m in p.media))


STATES = {
    # name: (which project, what is selected, playing)
    "empty": (lambda m: new_project(), "none", False),
    "no timeline": (lambda m: replace(new_project(), timelines=()), "none", False),
    "one clip": (lambda m: clips_of(m[:1], 24), "all", False),
    "many, none selected": (lambda m: clips_of(m * 6, 8), "none", False),
    "many, all selected": (lambda m: clips_of(m * 6, 8), "all", False),
    "playing": (lambda m: clips_of(m * 6, 8), "first", True),
    "locked": (lambda m: lock_all(clips_of(m * 6, 8)), "all", False),
    "missing media": (lambda m: lose_media(clips_of(m * 6, 8)), "first", False),
}


@pytest.mark.slow
@pytest.mark.parametrize("state", STATES)
def test_every_command(window, media, state, monkeypatch):
    make, select, playing = STATES[state]
    s, a, watch = window.session, window.services.actions, Watch()
    monkeypatch.setattr(sys, "excepthook", watch.hook)
    logging.getLogger("splicewell").addHandler(watch)
    watch.start()
    project = make(media)

    def reset():
        window.services.player.pause()
        s.open_project(project)
        s.set_media_selection([m.id for m in project.media][:1])
        ids = [c.id for t in s.timeline.tracks for c in t.clips] if s.timeline else []
        s.set_selection(ids if select == "all" else ids[:1] if select == "first" else ())
        s.set_playhead(10)
        if playing:
            window.services.player.play()
        a.refresh()

    try:
        ran = 0
        for page in ("edit", "grade"):
            window.show_page(page)
            for id in list(a.commands):
                if id in SKIP or (page == "grade" and not id.startswith(("grade.", "key.", "view."))):
                    continue
                reset()
                watch.now = f"{page} {id}"
                spin(0)
                if a[id].isEnabled():
                    a.trigger(id)
                    ran += 1
                    spin(4)
                    if window.isFullScreen():
                        a.trigger("view.fullscreen")
                    # and it can be undone
                    watch.now += " (undo)"
                    s.undo()
                    spin(0)
        watch.now = "after"
        spin(300)
        assert not QApplication.activeModalWidget()
        assert ran > 20
        assert not watch.bad, "\n".join(watch.bad)
    finally:
        watch.on = False
        logging.getLogger("splicewell").removeHandler(watch)
        window.services.player.pause()
        s.open_project(new_project())
