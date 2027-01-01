"""What the export page, the menu commands and the queue share: current settings, file names and news."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QStandardPaths, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QSystemTrayIcon

from ... import APP_NAME
from ...export import presets
from ...export.plan import ExportSettings, duration_text, size_text, split_ranges
from ...export.queue import QueueItem, RenderQueue
from ...model.serialize import _plain, to_data
from ...model.types import Timeline
from ..dialogs.ask import ask

RANGES = {"all": "Whole timeline", "marks": "In point to out point", "clips": "Each clip as its own file", "sections": "Each marker section as its own file"}
DEFAULT_NAME = "{timeline}"


@dataclass(frozen=True, slots=True)
class State:
    preset: str = presets.FIRST
    settings: ExportSettings = presets.PRESETS[presets.FIRST].settings()  # path is filled in at the end
    name: str = DEFAULT_NAME
    folder: str = ""  # "" is chosen from the project
    span: str = "all"

    def data(self) -> dict[str, Any]:
        return dict(preset=self.preset, values=to_data(presets.values_of(self.settings)), name=self.name, folder=self.folder, span=self.span)

    @staticmethod
    def read(d: dict[str, Any]) -> State:
        try:
            known = {f.name for f in fields(ExportSettings)} - set(presets.NOT_IN_PRESETS)
            values = {k: _plain(v) for k, v in d["values"].items() if k in known}
            s = State(str(d["preset"]), ExportSettings("", **values), str(d["name"]), str(d["folder"]), d["span"] if d["span"] in RANGES else "all")
            presets.extension(s.settings)
            return s
        except (KeyError, TypeError, ValueError, AttributeError):
            return State()


class ExportCenter(QObject):
    changed = Signal()  # the state

    def __init__(self, session, services):
        super().__init__()
        self.session, self.services = session, services
        self.queue = RenderQueue(self, audio=services.audio)
        last = services.settings["export.last"]
        self.state = State.read(last)
        self._named_in = str(last.get("project", "")) if isinstance(last, dict) else ""  # the project a typed name belongs to
        session.project_opened.connect(self._opened)
        self.queue.adapter = services.settings["playback.gpu_adapter"]
        services.settings.on_change(lambda k, v: setattr(self.queue, "adapter", v) if k == "playback.gpu_adapter" else None)
        self._jobs: dict[str, Any] = {}
        self._tray: QSystemTrayIcon | None = None
        q = self.queue
        q.changed.connect(self._sync_jobs)
        q.updated.connect(self._report)
        q.ended.connect(self._ended)
        a = services.actions
        a.add("file.export", "Export...", lambda: session.page_requested.emit("export"), "", "File", "export")
        a.add("file.quick_export", "Quick export", self.quick, "Ctrl+E", "File", "export", enabled=self.has_content)

    # ---- the state
    def set(self, **kw: Any) -> None:
        new = replace(self.state, **kw)
        if "name" in kw:
            self._named_in = self.session.project.id
        if new != self.state:
            self.state = new
            self.changed.emit()

    def _opened(self) -> None:
        """A name typed for one project is wrong for the next. A pattern such as {project} fits them all."""
        if "{" not in self.state.name and self._named_in != self.session.project.id:
            self.set(name=DEFAULT_NAME)

    def remember(self) -> None:
        self.services.settings.set("export.last", self.state.data() | {"project": self._named_in})

    def has_content(self) -> bool:
        tl = self.session.timeline
        return tl is not None and tl.duration > 0

    def folder(self) -> str:
        if self.state.folder:
            return self.state.folder
        if self.session.path:
            return os.path.dirname(self.session.path)
        return QStandardPaths.writableLocation(QStandardPaths.MoviesLocation) or str(Path.home())

    def plan(self) -> list[tuple[str, ExportSettings]]:
        """(name, settings) of each file the present choices would write."""
        tl = self.session.timeline
        if tl is None:
            return []
        st = self.state
        spans = split_ranges(tl, st.span)
        if st.preset == "still":
            at = min(self.session.playhead, max(0, tl.duration - 1))
            spans = [("", at, at + 1)] if tl.duration else []
        return [self._one(tl, section, a, b, len(spans) > 1) for section, a, b in spans]

    def _one(self, tl: Timeline, section: str, a: int, b: int, many: bool) -> tuple[str, ExportSettings]:
        st = self.state
        preset = presets.find(st.preset)
        name = presets.fill_name(st.name or DEFAULT_NAME, self.session.project, tl, st.settings, preset.name if preset else "", section if many else "")
        path = os.path.join(self.folder(), name + presets.extension(st.settings))
        whole = a == 0 and b == tl.duration
        return name, replace(st.settings, path=path, start=None if whole else a, end=None if whole else b)

    # ---- doing it
    def submit(self, start: bool, keep_both: bool = True) -> list[QueueItem]:
        """Queue every file of the plan. With ``keep_both`` a name in use gets a number, else the file is replaced."""
        session, out, taken = self.session, [], self.queue.paths()
        for name, s in self.plan():
            if keep_both or s.path in taken:
                s = replace(s, path=presets.free_path(s.path, taken))
                name = os.path.splitext(os.path.basename(s.path))[0]
            taken.append(s.path)
            out.append(self.queue.add(session.project, session.timeline_id, s, name))
        if out:
            self.remember()
        if out and start:
            for it in reversed(out):  # in front of what waits already
                first = next((o for o in self.queue.waiting if o not in out), None)
                if first is not None:
                    self.queue.move(it.id, next(o.id for o in self.queue.waiting))
            self.queue.start()
        return out

    def quick(self) -> None:
        """Export now with the settings used last, without leaving the page."""
        items = self.submit(start=True)
        if items:
            what = items[0].name if len(items) == 1 else f"{len(items)} files"
            self.session.status.emit(f"Exporting {what} to {self.folder()}")
        else:
            self.services.notify("There is nothing in this range to export.", "warn")

    # ---- news
    def _sync_jobs(self) -> None:
        """The running export shows at the foot of the window like other long work."""
        it = self.queue.current
        if it is not None and it.id not in self._jobs:
            self._jobs[it.id] = self.services.jobs.add(f"Exporting {it.name}", lambda i=it.id: self.queue.cancel(i))
        self.services.actions.refresh()

    def _report(self, item_id: str) -> None:
        it, job = self.queue.item(item_id), self._jobs.get(item_id)
        if it is not None and job is not None:
            job.report(it.progress, f"{duration_text(it.left)} left" if it.left is not None else "")

    def _ended(self, it: QueueItem) -> None:
        job = self._jobs.pop(it.id, None)
        if job is not None:
            job.finish()  # failures are told below, with a button
        if it.state == "done":
            self.services.notify(f"{os.path.basename(it.path)} is ready, {size_text(it.size)}.", "info", "Open folder", lambda: show_in_folder(it.path))
        elif it.state == "failed":
            self.services.notify(f"{it.name} was not exported. {it.error}", "error", "Show", lambda: self.session.page_requested.emit("export"))
        if it.state != "cancelled" and not any(o is not it for o in self.queue.waiting):
            self._call(it)

    def _call(self, it: QueueItem) -> None:
        if not self.services.settings["export.tell"]:
            return
        QApplication.beep()
        w = QApplication.activeWindow()
        if w is not None:
            return
        for top in QApplication.topLevelWidgets():
            QApplication.alert(top)
        if QSystemTrayIcon.isSystemTrayAvailable() and QSystemTrayIcon.supportsMessages():
            if self._tray is None:
                self._tray = QSystemTrayIcon(QApplication.windowIcon(), self)
            self._tray.show()
            self._tray.showMessage(APP_NAME, f"{it.name} is ready." if it.state == "done" else f"{it.name} was not exported.")
            QTimer.singleShot(15000, self._tray.hide)

    def may_quit(self, parent) -> bool:
        """Ask before quitting stops an export. It waits in the queue and starts over next time."""
        it = self.queue.current
        return it is None or ask(parent, f"{it.name} is still exporting", "If you quit now, it stops and waits in the render queue for next time.",
                                 [("quit", "Quit"), ("stay", "Go on exporting")]) == "quit"

    def close(self) -> None:
        self.remember()
        self.queue.close()


def show_in_folder(path: str) -> None:
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    QDesktopServices.openUrl(QUrl.fromLocalFile(folder))


def open_file(path: str) -> None:
    QDesktopServices.openUrl(QUrl.fromLocalFile(path))
