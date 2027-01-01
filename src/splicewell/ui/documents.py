"""Opening, saving, autosave and recovery, for the one project a window holds."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import threading
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QImage
from PySide6.QtWidgets import QFileDialog, QWidget

from .. import APP_NAME, PROJECT_SUFFIX
from ..config import cache_dir
from ..model.types import Project, new_project
from ..projectio import store
from ..projectio.recovery import Lost, RecoveryStore
from .dialogs import ask as asking
from .services import Services
from .session import EditorSession

log = logging.getLogger(__name__)
FILTER = f"{APP_NAME} projects (*{PROJECT_SUFFIX})"
RECENT_LIMIT = 12


def when_text(t: datetime, now: datetime | None = None) -> str:
    """"Today at 14:05", "Yesterday at 09:10", "3 March 2026"."""
    days = ((now or datetime.now()).date() - t.date()).days
    if days == 0:
        return f"Today at {t:%H:%M}"
    if days == 1:
        return f"Yesterday at {t:%H:%M}"
    return f"{t.day} {t:%B %Y}"


def _stamp(path: str) -> tuple[int, int] | None:
    try:
        st = os.stat(path)
        return st.st_mtime_ns, st.st_size
    except OSError:
        return None


def poster_path(project_path: str | os.PathLike) -> Path:
    key = hashlib.sha1(os.path.normcase(os.path.abspath(project_path)).encode("utf-8", "replace")).hexdigest()[:16]
    return cache_dir() / "posters" / f"{key}.jpg"


def write_poster(project: Project, timeline_id: str, frame: int, dst: Path) -> None:
    """A small picture of the timeline for the welcome screen."""
    import numpy as np

    from ..engine.cpu import CpuRenderer
    from ..engine.plan import plan_frame
    from ..media.reader import MediaSource

    tl = project.timeline(timeline_id)
    if tl is None or not tl.duration:
        return
    k = min(320 / tl.width, 320 / tl.height)
    w, h = max(2, round(tl.width * k)), max(2, round(tl.height * k))
    source = MediaSource(cache_bytes=64 << 20)
    try:
        renderer = CpuRenderer(source)
        for f in (min(frame, tl.duration - 1), tl.duration // 3, tl.duration // 2):
            img = renderer.render(plan_frame(project, timeline_id, f), w, h)
            if img[..., :3].max() > 0.05:
                break
        rgb = (np.clip(img[..., :3], 0, 1) * 255).astype(np.uint8).copy(order="C")
        dst.parent.mkdir(parents=True, exist_ok=True)
        QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888).save(str(dst), "JPG", 85)
    finally:
        source.close()


class Documents(QObject):
    recent_changed = Signal()
    opened = Signal()  # a project was created or opened from here
    closed = Signal()  # go back to the welcome screen

    def __init__(self, session: EditorSession, services: Services, window: QWidget | None = None):
        super().__init__(window)
        self.session, self.services, self.window = session, services, window
        self.settings = services.settings
        self.recovery = RecoveryStore()
        self._saving = False
        self._again: str | None = None
        self._io = threading.Lock()  # one writer of the project file at a time
        self._kept: Project | None = None  # the snapshot that is in the recovery folder
        self._autosaving = False
        self._on_disk: tuple[str, tuple[int, int] | None] = ("", None)  # the project file as we last saw it
        self._timer = QTimer(self)  # runs from the first change that is not kept yet
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.autosave)
        session.project_changed.connect(lambda _a, _b: self._set_timer())
        self._off = self.settings.on_change(lambda k, _v: self._set_timer() if k.startswith("autosave.") else None)

    def _set_timer(self) -> None:
        if not self.settings["autosave.on"]:
            self._timer.stop()
        elif self.session.dirty and not self._timer.isActive():
            self._timer.start(self.settings["autosave.seconds"] * 1000)

    @property
    def title(self) -> str:
        return Path(self.session.path).stem if self.session.path else self.session.project.name

    # ---- new and open
    def new(self, name: str = "Untitled", **timeline_kw) -> bool:
        if not self.may_discard():
            return False
        self.recovery.clear()
        self.session.open_project(new_project(name, **timeline_kw))
        self.opened.emit()
        return True

    def open_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self.window, "Open project", self.settings.folder("open"), FILTER)
        if path:
            self.open(path)

    def open(self, path: str | os.PathLike, wait: bool = False) -> bool:
        """Read the project on a worker thread and show it. True when it began (or, with ``wait``, worked)."""
        path = os.path.abspath(os.path.expanduser(os.fspath(path)))
        if not self.may_discard():
            return False
        lost = self._newer_lost(path)
        if lost:
            a = asking.ask(self.window, "Open the unsaved changes?",
                           f"{Path(path).stem} has changes from {when_text(lost.when).lower()} that were not saved "
                           f"before {APP_NAME} closed.",
                           [("recover", "Open with the changes"), ("file", "Open the saved file")])
            if a == "recover":
                return self.recover(lost, checked=True)
        self.settings.remember_folder("open", path)
        if wait:
            try:
                self._show(store.load(path), path)
                return True
            except store.ProjectError as e:
                self._open_failed(path, e)
                return False
        self._busy(True)

        def work(_job):
            try:
                return store.load(path)
            except store.ProjectError as e:
                return e

        def done(r):
            self._busy(False)
            if isinstance(r, Project):
                self._show(r, path)
            else:
                self._open_failed(path, r)

        def failed(m):
            self._busy(False)
            asking.tell(self.window, "The project did not open", m)

        self.services.jobs.run(f"Opening {Path(path).name}", work, done, failed, own_thread=True)
        return True

    def _busy(self, on: bool) -> None:
        if self.window:
            self.window.setEnabled(not on)
        if on:
            QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        else:
            QGuiApplication.restoreOverrideCursor()

    def _show(self, project: Project, path: str, dirty: bool = False) -> None:
        self.recovery.clear()
        self._kept = None
        self._on_disk = (path, _stamp(path))
        self.session.open_project(project, path, dirty=dirty)
        if path:
            self.add_recent(path)
            if not poster_path(path).exists():
                self._poster(project, path)
        self.opened.emit()

    def _open_failed(self, path: str, e: store.ProjectError) -> None:
        if isinstance(e, store.DamagedFile):
            good = store.newest_good_backup(path)
            if good:
                a = asking.ask(self.window, "This project file is damaged",
                               f"{e} An earlier version from {when_text(good[1]).lower()} is fine. "
                               "Opening it does not change the damaged file until you save.",
                               [("backup", "Open the earlier version"), ("no", "Cancel")])
                if a == "backup":
                    self.open_version(good[0], path)
                return
        if not os.path.exists(path):
            self.forget_recent(path)
        asking.tell(self.window, "The project did not open", str(e))

    def open_version(self, file: str | os.PathLike, path: str) -> bool:
        """Open an earlier version as unsaved changes of the project at ``path``."""
        try:
            project = store.load(file, Path(path).parent)
        except store.ProjectError as e:
            asking.tell(self.window, "That version did not open", str(e))
            return False
        self._show(project, path, dirty=True)
        self.autosave()
        return True

    def close_project(self) -> bool:
        if not self.may_discard():
            return False
        self.recovery.clear()
        self.session.open_project(new_project())
        self.closed.emit()
        return True

    def may_discard(self) -> bool:
        """Ask about unsaved changes. False means stay here."""
        if not self.session.dirty:
            return True
        a = asking.ask(self.window, f"Save changes to {self.title}?",
                       "Your changes are lost if you do not save them.",
                       [("save", "Save"), ("discard", "Do not save"), ("cancel", "Cancel")])
        if a == "save":
            return self.save(wait=True)
        return a == "discard"

    # ---- save
    def save(self, wait: bool = False) -> bool:
        if not self.session.path:
            return self.save_as(wait)
        path = self.session.path
        now = _stamp(path)
        if not self._saving and now is not None and self._on_disk[0] == path and now != self._on_disk[1]:
            a = asking.ask(self.window, f"{Path(path).name} was changed outside this window",
                           "Another window or person saved it after you opened it. Replacing it keeps their version under "
                           "File, Earlier versions.",
                           [("as", "Save as..."), ("replace", "Replace"), ("cancel", "Cancel")])
            if a != "replace":
                return a == "as" and self.save_as(wait)
        return self._write(path, wait)

    def save_as(self, wait: bool = False) -> bool:
        path = self._ask_path("Save project as", self.title)
        return bool(path) and self._write(path, wait)

    def save_copy(self) -> None:
        """Write a copy somewhere else and go on with this file."""
        path = self._ask_path("Save a copy", f"{self.title} copy")
        if path:
            project = self.session.project
            self.services.jobs.run("Saving a copy", lambda _j: str(store.save(project, path)),
                                   lambda p: self.session.status.emit(f"Saved a copy as {Path(p).name}"),
                                   lambda m: asking.tell(self.window, "The copy was not saved", m), own_thread=True)

    def _ask_path(self, title: str, name: str) -> str:
        folder = str(Path(self.session.path).parent) if self.session.path else self.settings.folder("open")
        path, _ = QFileDialog.getSaveFileName(self.window, title, os.path.join(folder, name + PROJECT_SUFFIX), FILTER)
        if path and not path.lower().endswith(PROJECT_SUFFIX):
            path += PROJECT_SUFFIX
            if os.path.exists(path) and asking.ask(
                    self.window, f"Replace {Path(path).name}?", "A project with this name is already in that folder.",
                    [("yes", "Replace"), ("no", "Cancel")]) != "yes":
                return ""
        return path

    def _write(self, path: str, wait: bool) -> bool:
        project, keep = self.session.project, self.settings["autosave.backups"]
        if wait:
            QGuiApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                with self._io:
                    out = store.save(project, path, keep)
            except store.ProjectError as e:
                QGuiApplication.restoreOverrideCursor()
                asking.tell(self.window, "The project was not saved", str(e))
                return False
            QGuiApplication.restoreOverrideCursor()
            self._saved(project, str(out))
            return True
        if self._saving:
            self._again = path  # saved again as soon as this one is done
            return True
        self._saving = True

        def work(_job):
            with self._io:
                return str(store.save(project, path, keep))

        def after():
            self._saving = False
            again, self._again = self._again, None
            if again and self.session.dirty:
                self._write(again, False)

        def done(out):
            self._saved(project, out)
            after()

        def failed(m):
            self._again = None
            after()
            asking.tell(self.window, "The project was not saved", m)

        self.services.jobs.run("Saving", work, done, failed, quiet=True, own_thread=True)
        return True

    def _saved(self, project: Project, path: str) -> None:
        self.session.mark_saved(path, project)
        self._on_disk = (path, _stamp(path))
        if not self.session.dirty:
            self.recovery.clear()
            self._kept = None
        self.settings.remember_folder("open", path)
        self.add_recent(path)
        self.session.status.emit(f"Saved {Path(path).name}")
        self._poster(project, path)

    def _poster(self, project: Project, path: str) -> None:
        tl, frame = self.session.timeline_id, self.session.playhead
        self.services.jobs.run("Project picture", lambda _j: write_poster(project, tl, frame, poster_path(path)),
                               lambda _r: self.recent_changed.emit(), lambda m: log.info("no poster: %s", m), quiet=True)

    # ---- recent projects
    def recent(self) -> list[str]:
        return [p for p in self.settings["recent"] if isinstance(p, str)]

    def add_recent(self, path: str) -> None:
        path = os.path.abspath(path)
        rest = [p for p in self.recent() if os.path.normcase(p) != os.path.normcase(path)]
        self.settings.set("recent", ([path] + rest)[:RECENT_LIMIT])
        self.recent_changed.emit()

    def forget_recent(self, path: str = "") -> None:
        """Take one project off the list, or all of them. The files stay."""
        self.settings.set("recent", [p for p in self.recent() if path and p != path])
        self.recent_changed.emit()

    # ---- autosave and recovery
    def autosave(self) -> None:
        """Keep unsaved work in the recovery folder, on a worker thread."""
        project = self.session.project
        if not self.session.dirty or project is self._kept or self._autosaving:
            return
        self._autosaving = True
        path, gen = self.session.path, self.recovery.generation

        def done(ok):
            self._autosaving = False
            if ok:
                self._kept = project
            if self.session.project is not project:
                self._set_timer()  # the person went on working meanwhile

        def failed(m):
            self._autosaving = False
            self._timer.start(60_000)  # not at once: the disk may be full
            self.services.notify(f"Autosave did not work: {m}. Save your project to be safe.", "error")

        self.services.jobs.run("Autosave", lambda _j: self.recovery.write(project, path, gen), done, failed,
                               quiet=True, own_thread=True)

    def emergency_save(self) -> bool:
        """After an unexpected error: keep the work right now, on this thread."""
        if not self.session.dirty:
            return False
        with contextlib.suppress(Exception):
            return self.recovery.write(self.session.project, self.session.path)
        return False

    def lost(self) -> list[Lost]:
        return self.recovery.find_lost()

    def _newer_lost(self, path: str) -> Lost | None:
        try:
            saved = datetime.fromtimestamp(os.path.getmtime(path))
        except OSError:
            return None
        same = os.path.normcase(path)
        return next((x for x in self.lost() if x.path and os.path.normcase(x.path) == same and x.when >= saved), None)

    def recover(self, lost: Lost, checked: bool = False) -> bool:
        if not checked and not self.may_discard():
            return False
        try:
            project = RecoveryStore.recover(lost)
        except store.ProjectError as e:
            asking.tell(self.window, "The unsaved work did not open", str(e))
            return False
        self._show(project, lost.path, dirty=True)
        # Into this window's own folder first, so the work is never without a copy.
        try:
            if self.recovery.write(project, lost.path):
                self._kept = project
                RecoveryStore.discard(lost)
        except OSError as e:
            log.warning("recovered work could not be kept again: %s", e)
        self.session.status.emit("Recovered your unsaved work. Save it to keep it.")
        return True

    def close(self) -> None:
        self._timer.stop()
        self._off()
        self.recovery.close()
