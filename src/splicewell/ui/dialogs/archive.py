"""Collect a project and its media into one folder."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QWidget,
)

from ...projectio import archive
from ...projectio.store import ProjectError
from ..services import Services
from ..session import EditorSession
from ..settings.dialog import size_text
from . import ask as asking
from .base import Dialog, Form, dim


class ArchiveDialog(Dialog):
    def __init__(self, session: EditorSession, services: Services, parent: QWidget | None = None, name: str = ""):
        super().__init__(parent, "Collect project and media", 560)
        self.session, self.services = session, services
        self.body.addWidget(dim("Copies the project with every file it uses into a new folder. The folder opens on any computer. "
                                "Your own files stay where they are."))
        f = Form(110, 360)
        self.name = QLineEdit(name or session.project.name)
        self.name.textChanged.connect(lambda _t: self._check())
        f.row("Folder name", self.name)
        where = QWidget()
        row = QHBoxLayout(where)
        row.setContentsMargins(0, 0, 0, 0)
        self.folder = QLineEdit(services.settings.folder("archive"))
        self.folder.textChanged.connect(lambda _t: self._check())
        choose = QPushButton("Choose...")
        choose.setAutoDefault(False)
        choose.clicked.connect(self._choose)
        row.addWidget(self.folder, 1)
        row.addWidget(choose)
        f.row("Put it in", where)
        self.used = QCheckBox("Only media that is on a timeline")
        self.used.toggled.connect(lambda _on: self._measure())
        f.row("Include", self.used)
        self.body.addWidget(f)
        self.proxies = QCheckBox("Proxies too")
        self.proxies.toggled.connect(lambda _on: self._measure())
        if any(m.proxy_path for m in session.project.media):
            f.row("", self.proxies)
        self.size = dim("Counting")
        self.body.addWidget(self.size)
        self.body.addStretch(1)
        self.button("Cancel", self.reject)
        self.ok = self.button("Collect", self._go, primary=True)
        self._turn = 0
        self._measure()
        self._check()

    def _choose(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Put the folder in", self.folder.text())
        if d:
            self.folder.setText(d)

    def _check(self) -> None:
        self.ok.setEnabled(bool(self.name.text().strip()) and Path(self.folder.text()).is_dir())

    def _measure(self) -> None:
        self._turn += 1
        turn, project, used, prox = self._turn, self.session.project, self.used.isChecked(), self.proxies.isChecked()

        def show(p):
            if turn == self._turn:
                text = f"{len(p.copies)} file{'s' if len(p.copies) != 1 else ''}, {size_text(p.size)}"
                if p.missing:
                    text += f". {len(p.missing)} missing file{'s are' if len(p.missing) != 1 else ' is'} left out."
                self.size.setText(text)

        self.services.jobs.run("Counting", lambda _j: archive.plan(project, used, prox), show,
                               lambda m: self.size.setText(m), quiet=True, own_thread=True)

    def _go(self) -> None:
        project, name, folder = self.session.project, self.name.text().strip(), self.folder.text()
        used, prox, services = self.used.isChecked(), self.proxies.isChecked(), self.services
        parent = self.parentWidget()
        services.settings.remember_folder("archive", folder)

        def work(job):
            try:
                return archive.collect(project, folder, name, used, prox, job.report, job.check)
            except ProjectError as e:
                return e

        def done(r):
            if isinstance(r, ProjectError):
                asking.tell(parent, "The project was not collected", str(r))
                return
            file, missing = r
            text = f"Collected {file.stem}." + (f" {len(missing)} missing file{'s were' if len(missing) != 1 else ' was'} left out."
                                                if missing else "")
            services.notify(text, "warn" if missing else "info", "Show folder",
                            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(file.parent))))

        services.jobs.run(f"Collecting {name}", work, done)
        self.accept()
