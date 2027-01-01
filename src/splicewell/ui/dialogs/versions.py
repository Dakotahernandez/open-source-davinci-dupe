"""Open an earlier version of this project."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QWidget

from ...projectio.store import list_backups
from ..documents import Documents, when_text
from .base import Dialog, dim


class VersionsDialog(Dialog):
    def __init__(self, documents: Documents, parent: QWidget | None = None):
        super().__init__(parent, "Earlier versions", 420)
        self.documents = documents
        path = documents.session.path
        have = list_backups(path) if path else []
        self.body.addWidget(dim("Each save keeps the version before it. Opening one changes nothing until you save."
                                if have else "There are no earlier versions yet. One is kept each time you save over this project."))
        self.list = QListWidget()
        self.list.setMinimumHeight(220)
        self.list.setAccessibleName("Earlier versions")
        for file, when, n in have:
            it = QListWidgetItem(f"{when_text(when)}   version {n}")
            it.setData(Qt.UserRole, str(file))
            self.list.addItem(it)
        self.list.setVisible(bool(have))
        self.list.itemActivated.connect(lambda _i: self._open())
        self.body.addWidget(self.list, 1)
        self.button("Close" if not have else "Cancel", self.reject)
        if have:
            self.button("Open", self._open, primary=True)
            self.list.setCurrentRow(0)

    def _open(self) -> None:
        it = self.list.currentItem()
        if it and self.documents.may_discard() and self.documents.open_version(it.data(Qt.UserRole), self.documents.session.path):
            self.accept()
