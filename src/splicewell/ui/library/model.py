"""The rows as a Qt model, shared by the grid and the list so that they share one selection."""

from __future__ import annotations

import json
from collections.abc import Callable

from PySide6.QtCore import QAbstractTableModel, QMimeData, QModelIndex, Qt

from . import MIME
from .rows import Row, cell, tooltip

BIN_MIME = "application/x-splicewell-bin"  # a drag of bins inside the library
COLUMNS = (("name", "Name"), ("length", "Length"), ("size", "Picture"), ("rate", "Rate"), ("format", "Format"), ("uses", "Used"),
           ("date", "File date"))
ROW = Qt.UserRole + 1


def _flags(kind: str, first: bool):
    f = Qt.ItemIsEnabled | Qt.ItemIsSelectable
    if first:
        f |= Qt.ItemIsEditable
    if kind != "timeline":
        f |= Qt.ItemIsDragEnabled
    if kind == "bin":
        f |= Qt.ItemIsDropEnabled
    return f


FLAGS = {(k, first): _flags(k, first) for k in ("bin", "timeline", "media") for first in (True, False)}  # asked for thousands of times


class LibraryModel(QAbstractTableModel):
    def __init__(self, rename: Callable[[Row, str], None], parent=None):
        super().__init__(parent)
        self.rows: list[Row] = []
        self._rename = rename

    def set_rows(self, rows: list[Row]) -> bool:
        """False when only the contents of rows changed, so views keep their place and selection."""
        if [(r.kind, r.id) for r in rows] == [(r.kind, r.id) for r in self.rows]:
            old, self.rows = self.rows, rows
            changed = [i for i, (a, b) in enumerate(zip(old, rows, strict=True)) if a is not b and a != b]
            if changed:
                self.dataChanged.emit(self.index(changed[0], 0), self.index(changed[-1], len(COLUMNS) - 1))
            return False
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()
        return True

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(COLUMNS)

    def row(self, index: QModelIndex) -> Row | None:
        return self.rows[index.row()] if index.isValid() and index.row() < len(self.rows) else None

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole):
        r = self.row(index)
        if r is None:
            return None
        if role == ROW:
            return r
        if role in (Qt.DisplayRole, Qt.EditRole):
            return cell(r, COLUMNS[index.column()][0])
        if role == Qt.ToolTipRole:
            return tooltip(r) or None
        if role == Qt.AccessibleTextRole:
            return f"{r.name}, missing" if r.missing else r.name
        return None

    def setData(self, index: QModelIndex, value, role: int = Qt.EditRole) -> bool:
        r = self.row(index)
        if r is None or role != Qt.EditRole or not str(value).strip() or value == r.name:
            return False
        self._rename(r, str(value).strip())
        return True

    def headerData(self, section: int, orientation, role: int = Qt.DisplayRole):
        return COLUMNS[section][1] if role == Qt.DisplayRole and orientation == Qt.Horizontal else None

    def flags(self, index: QModelIndex):
        r = self.row(index)
        if r is None:
            return Qt.ItemIsDropEnabled
        return FLAGS[r.kind, index.column() == 0]

    def mimeTypes(self) -> list[str]:
        return [MIME, BIN_MIME]

    def mimeData(self, indexes) -> QMimeData | None:
        rows = [self.rows[i] for i in sorted({x.row() for x in indexes})]
        mime = QMimeData()
        for kind, name in (("media", MIME), ("bin", BIN_MIME)):
            ids = [r.id for r in rows if r.kind == kind]
            if ids:
                mime.setData(name, json.dumps(ids).encode())
        return mime if mime.formats() else None


def ids_in(mime: QMimeData, name: str) -> list[str]:
    if not mime.hasFormat(name):
        return []
    try:
        ids = json.loads(bytes(mime.data(name)))
    except ValueError:
        return []
    return [i for i in ids if isinstance(i, str)] if isinstance(ids, list) else []
