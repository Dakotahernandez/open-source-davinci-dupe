"""Find missing media: search a folder for all of it, or point at one file."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHeaderView,
    QTreeWidget,
    QTreeWidgetItem,
    QWidget,
)

from ...media.probe import probe
from ...model.types import MediaItem
from ...projectio import relink
from ...projectio.files import missing_media, used_media
from ..services import Services
from ..session import EditorSession
from ..theme import color
from .base import Dialog, dim


class RelinkDialog(Dialog):
    def __init__(self, session: EditorSession, services: Services, parent: QWidget | None = None,
                 items: list[MediaItem] | None = None):
        """``items`` limits the list to some media, which may also be media that is not missing."""
        super().__init__(parent, "Find missing media", 760)
        self.resize(820, 460)
        self.session, self.services = session, services
        self.items = list(items) if items is not None else missing_media(session.project)
        self.chosen: dict[str, str] = {}
        self._job = None
        self.body.addWidget(dim("Choose a folder and the app looks through it, folders inside it included, for files with the same "
                                "name. Finding one file by hand also finds the others that moved with it."))
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["File", "Was at", "Now"])
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setTextElideMode(Qt.ElideMiddle)
        self.tree.setAccessibleName("Missing media")
        h = self.tree.header()
        h.setStretchLastSection(False)
        h.setSectionResizeMode(0, QHeaderView.Interactive)
        h.resizeSection(0, 200)
        h.setSectionResizeMode(1, QHeaderView.Stretch)
        h.setSectionResizeMode(2, QHeaderView.Stretch)
        self.body.addWidget(self.tree, 1)
        self.state = dim("")
        self.body.addWidget(self.state)
        self.search_button = self.button("Search a folder...", self._search, left=True)
        self.one_button = self.button("Find this file...", self._one, left=True)
        self.button("Cancel", self.reject)
        self.ok = self.button("Relink", self._apply, primary=True)
        used = used_media(session.project)
        self.rows: dict[str, QTreeWidgetItem] = {}
        for m in sorted(self.items, key=lambda m: (m.id not in used, m.name.lower())):
            it = QTreeWidgetItem([m.name, str(Path(m.path).parent), ""])
            it.setToolTip(1, m.path)
            it.setData(0, Qt.UserRole, m.id)
            self.tree.addTopLevelItem(it)
            self.rows[m.id] = it
        if self.items:
            self.tree.setCurrentItem(self.tree.topLevelItem(0))
        self.tree.itemDoubleClicked.connect(lambda *_a: self._one())
        self.tree.itemSelectionChanged.connect(self._update)
        self.finished.connect(lambda _r: self._job and self._job.cancel())
        self._update()

    def _update(self) -> None:
        for mid, it in self.rows.items():
            p = self.chosen.get(mid, "")
            it.setText(2, p or "Not found yet")
            it.setToolTip(2, p)
            it.setForeground(2, color("text" if p else "text_faint"))
        n, total = len(self.chosen), len(self.items)
        if self._job is None:
            self.state.setText(f"{n} of {total} found" if total else "Every media file is where it should be.")
        self.ok.setEnabled(n > 0)
        self.ok.setText(f"Relink {n} file{'s' if n != 1 else ''}" if n else "Relink")
        self.one_button.setEnabled(len(self.tree.selectedItems()) == 1)
        self.search_button.setEnabled(bool(total))

    # ---- all of them
    def _search(self) -> None:
        if self._job is not None:
            self._job.cancel()
            return
        folder = QFileDialog.getExistingDirectory(self, "Search in", self.services.settings.folder("media"))
        if folder:
            self.services.settings.remember_folder("media", folder)
            self.search_in(folder)

    def search_in(self, folder: str) -> None:
        want = [m for m in self.items if m.id not in self.chosen]

        def work(job):
            return relink.search(want, folder, lambda n: job.report(None, f"{n} files looked at"), job.check)

        def done(found):
            self._ended()
            self.chosen |= {k: v[0].path for k, v in found.items() if v}
            self._update()

        self._job = self.services.jobs.run("Looking for media", work, done, lambda m: (self._ended(), self.state.setText(m)),
                                           quiet=True, own_thread=True)
        self._job.changed.connect(lambda j=self._job: self.state.setText(j.detail or "Looking") if j.active else None)
        self._job.cancelled_.connect(self._ended)
        self.search_button.setText("Stop looking")

    def _ended(self) -> None:
        self._job = None
        self.search_button.setText("Search a folder...")
        self._update()

    # ---- one
    def _one(self) -> None:
        sel = self.tree.selectedItems()
        if len(sel) != 1:
            return
        item = next(m for m in self.items if m.id == sel[0].data(0, Qt.UserRole))
        ext = Path(item.path).suffix
        path, _ = QFileDialog.getOpenFileName(self, f"Find {item.name}", self.services.settings.folder("media"),
                                              f"Same type (*{ext} *{ext.upper()});;All files (*)" if ext else "All files (*)")
        if path:
            self.services.settings.remember_folder("media", path)
            self.choose(item, path)

    def choose(self, item: MediaItem, path: str) -> None:
        self.chosen[item.id] = path
        others = relink.follow([m for m in self.items if m.id not in self.chosen], item.path, path)
        self.chosen |= others
        self._update()

        def look(_job):
            return relink.differences(item, probe(path))

        def told(diff):
            if self.chosen.get(item.id) == path and diff:
                self.state.setText(f"Note that {os.path.basename(path)} is not the same as before: {', '.join(diff)}.")

        def bad(m):
            if self.chosen.get(item.id) == path:
                del self.chosen[item.id]
                self._update()
                self.state.setText(m)

        self.services.jobs.run("Checking a file", look, told, bad, quiet=True, own_thread=True)

    def _apply(self) -> None:
        paths = dict(self.chosen)
        self.session.apply("Relink media", lambda p: relink.relink(p, paths))
        self.session.status.emit(f"Relinked {len(paths)} file{'s' if len(paths) != 1 else ''}")
        self.accept()
