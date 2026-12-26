"""The bin list, the grid and the list view: selection, hover scrubbing, drags and drops."""

from __future__ import annotations

import json
from collections.abc import Callable

from PySide6.QtCore import QMimeData, QModelIndex, QPoint, QRect, Qt, Signal
from PySide6.QtGui import QDrag, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHeaderView,
    QListView,
    QTreeView,
    QTreeWidget,
    QTreeWidgetItem,
)

from ...model.types import Project
from .. import icons
from ..theme import C, color
from . import MIME
from .cards import CardDelegate, CardPainter, ListDelegate
from .edits import bin_children
from .importer import dropped_files
from .model import BIN_MIME, COLUMNS, ids_in
from .rows import ALL, ROOT, TIMELINES


def _wanted(mime) -> bool:
    if mime.hasFormat(MIME) or mime.hasFormat(BIN_MIME):
        return True
    files = dropped_files(mime)  # a dropped project file is for the window
    return any(not f.lower().endswith((".splw", ".splicewell")) for f in files)


class DropMixin:
    """Takes files from the desktop and items from the library. ``place_at`` says which bin is under the pointer."""

    def init_drops(self, dropped: Callable) -> None:
        self._dropped = dropped
        self.setAcceptDrops(True)

    def place_at(self, pos: QPoint) -> str | None:
        """A bin id, or None for the bin that is open."""
        return None

    def _internal_ok(self, e) -> bool:
        # Dropping items on the bin they are already in does nothing, so say so with the pointer.
        inside = e.mimeData().hasFormat(MIME) or e.mimeData().hasFormat(BIN_MIME)
        return not inside or self.place_at(e.position().toPoint()) is not None

    def dragEnterEvent(self, e) -> None:
        if _wanted(e.mimeData()):
            e.setDropAction(Qt.MoveAction if e.mimeData().hasFormat(MIME) or e.mimeData().hasFormat(BIN_MIME) else Qt.CopyAction)
            e.accept()
        else:
            e.ignore()

    def dragMoveEvent(self, e) -> None:
        super().dragMoveEvent(e)  # scrolls near the edges
        self.show_target(e.position().toPoint())
        if _wanted(e.mimeData()) and self._internal_ok(e):
            e.setDropAction(Qt.MoveAction if e.mimeData().hasFormat(MIME) or e.mimeData().hasFormat(BIN_MIME) else Qt.CopyAction)
            e.accept()
        else:
            e.ignore()

    def dragLeaveEvent(self, e) -> None:
        super().dragLeaveEvent(e)
        self.show_target(None)

    def dropEvent(self, e) -> None:
        self.show_target(None)
        place = self.place_at(e.position().toPoint())
        mime = e.mimeData()
        if not _wanted(mime) or not self._internal_ok(e):
            e.ignore()
            return
        e.acceptProposedAction() if not mime.hasFormat(MIME) else e.accept()
        self._dropped(place, ids_in(mime, MIME), ids_in(mime, BIN_MIME), dropped_files(mime))

    def show_target(self, pos: QPoint | None) -> None:
        pass


class ItemMixin(DropMixin):
    """What the grid and the list have in common."""

    def init_items(self, painter: CardPainter) -> None:
        self.cards = painter
        self.setMouseTracking(True)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setEditTriggers(QAbstractItemView.EditKeyPressed)
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragDrop)
        self.setDropIndicatorShown(False)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.verticalScrollBar().setSingleStep(24)
        self.setFrameShape(QFrame.NoFrame)
        self._target = None

    def picture_rect(self, index: QModelIndex):
        first = index.siblingAtColumn(0)
        return self.itemDelegate().picture(self.visualRect(first))

    def mouseMoveEvent(self, e) -> None:
        super().mouseMoveEvent(e)
        if e.buttons():
            return
        index = self.indexAt(e.position().toPoint())
        hover = None
        if index.isValid():
            row = self.model().row(index)
            box = self.picture_rect(index)
            if row.kind == "media" and row.obj.video and row.obj.duration and not row.missing and box.contains(e.position().toPoint()):
                hover = (row.id, min(0.9999, max(0.0, (e.position().x() - box.x()) / box.width())))
        self._set_hover(hover)

    def leaveEvent(self, e) -> None:
        super().leaveEvent(e)
        self._set_hover(None)

    def _set_hover(self, hover) -> None:
        if hover != self.cards.hover:
            self.cards.hover = hover
            self.viewport().update()

    def place_at(self, pos: QPoint) -> str | None:
        index = self.indexAt(pos)
        row = self.model().row(index) if index.isValid() else None
        return row.id if row is not None and row.kind == "bin" else None

    def show_target(self, pos: QPoint | None) -> None:
        index = self.indexAt(pos) if pos is not None and self.place_at(pos) is not None else None
        if index != self._target:
            self._target = index
            self.viewport().update()

    def paintEvent(self, e) -> None:
        super().paintEvent(e)
        if self._target is not None and self._target.isValid():
            q = QPainter(self.viewport())
            q.setPen(color("accent"))
            q.drawRect(self.visualRect(self._target).adjusted(1, 1, -2, -2))

    def startDrag(self, actions) -> None:
        model = self.model()
        rows = sorted({i for r in self.selectionModel().selection() for i in range(r.top(), r.bottom() + 1)})
        indexes = [model.index(i, 0) for i in rows if model.rows[i].kind != "timeline"]
        mime = self.model().mimeData(indexes)
        if mime is None:
            return
        self._set_hover(None)
        d = QDrag(self)
        d.setMimeData(mime)
        d.setPixmap(self._drag_picture(indexes))
        d.setHotSpot(QPoint(-8, -8))
        d.exec(Qt.CopyAction | Qt.MoveAction, Qt.CopyAction)

    def _drag_picture(self, indexes) -> QPixmap:
        dpr = self.devicePixelRatioF()
        pm = QPixmap(round(104 * dpr), round(60 * dpr))
        pm.setDevicePixelRatio(dpr)
        pm.fill(Qt.transparent)
        q = QPainter(pm)
        q.setFont(self.font())
        box = QRect(1, 1, 102, 58)
        self.cards.thumb(q, box, self.model().row(indexes[0]))
        q.setPen(color("accent"))
        q.drawRect(box.adjusted(0, 0, -1, -1))
        if len(indexes) > 1:
            self.cards.chip(q, 100, 4, str(len(indexes)), right=True, tint="accent")
        q.end()
        return pm


class GridView(ItemMixin, QListView):
    def __init__(self, painter: CardPainter, dropped, parent=None):
        super().__init__(parent)
        self.setViewMode(QListView.IconMode)
        self.setMovement(QListView.Static)
        self.setResizeMode(QListView.Adjust)
        self.setUniformItemSizes(True)
        self.setSelectionRectVisible(True)
        self.setSpacing(0)
        self.delegate = CardDelegate(painter, self)
        self.setItemDelegate(self.delegate)
        self.init_items(painter)
        self.init_drops(dropped)
        self._wide = 132
        self.hint = ""  # drawn in the free space below the cards

    def paintEvent(self, e) -> None:
        super().paintEvent(e)
        if not self.hint:
            return
        n = self.model().rowCount()
        top = self.visualRect(self.model().index(n - 1, 0)).bottom() if n else 0
        room = QRect(12, top, self.viewport().width() - 24, self.viewport().height() - top)
        if room.height() < 90:
            return
        q = QPainter(self.viewport())
        s = 28
        q.drawPixmap(room.center().x() - s // 2, room.center().y() - s, icons.pixmap("import", s, C["text_faint"], self.devicePixelRatioF()))
        q.setPen(color("text_dim"))
        q.drawText(QRect(room.x(), room.center().y() + 8, room.width(), 40), Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap, self.hint)

    def set_card_width(self, w: int) -> None:
        self._wide = w
        self._fit()

    def _fit(self) -> None:
        """Cards share the width evenly. Room for the scroll bar is always kept: if the cards grew when it goes,
        they could need it again, and the view would switch between the two for ever."""
        bar = self.verticalScrollBar()
        room = self.width() - 2 * self.frameWidth() - bar.sizeHint().width() - 1
        n = max(1, round(room / self._wide + 0.2))
        w = max(72, min(room, room // n)) if room > 80 else self._wide
        if w != self.delegate.width:
            self.delegate.width = w
            self.setGridSize(self.delegate.size())
            self.scheduleDelayedItemsLayout()

    def resizeEvent(self, e) -> None:
        self._fit()
        super().resizeEvent(e)


class TableView(ItemMixin, QTreeView):
    sort_asked = Signal(str)

    def __init__(self, painter: CardPainter, dropped, parent=None):
        super().__init__(parent)
        self.setRootIsDecorated(False)
        self.setUniformRowHeights(True)
        self.setAllColumnsShowFocus(True)
        self.setItemDelegateForColumn(0, ListDelegate(painter, self))
        h = self.header()
        h.setSectionsMovable(False)
        h.setStretchLastSection(False)
        h.setSectionsClickable(True)
        h.setSortIndicatorShown(True)
        h.sectionClicked.connect(lambda i: self.sort_asked.emit(COLUMNS[i][0]))
        self.init_items(painter)
        self.init_drops(dropped)

    def itemDelegate(self, *a):
        return self.itemDelegateForColumn(0)

    def setModel(self, model) -> None:
        super().setModel(model)
        h = self.header()
        for i, w in enumerate((190, 58, 86, 62, 62, 50, 118)):
            h.resizeSection(i, w)
        h.setSectionResizeMode(0, QHeaderView.Interactive)
        self._named = False
        h.sectionResized.connect(self._resized)

    def _resized(self, i: int, _old: int, _new: int) -> None:
        self._named = self._named or (i == 0 and not self._fitting)

    _fitting = False

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        if not self._named:  # until the person sets a width, the name gets what is left over
            h = self.header()
            rest = sum(h.sectionSize(i) for i in range(1, h.count()))
            self._fitting = True
            h.resizeSection(0, max(180, self.viewport().width() - rest))
            self._fitting = False


class BinTree(DropMixin, QTreeWidget):
    """Everything, timelines, and the bins as a tree."""

    renamed = Signal(str, str)

    def __init__(self, dropped, parent=None):
        super().__init__(parent)
        self.setHeaderHidden(True)
        self.setIndentation(12)
        self.setFrameShape(QFrame.NoFrame)
        self.setEditTriggers(QAbstractItemView.EditKeyPressed)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.setTextElideMode(Qt.ElideRight)
        self.setUniformRowHeights(True)
        self.setDragDropMode(QAbstractItemView.DragDrop)
        self.setDragEnabled(True)
        self.setAccessibleName("Bins")
        self.setStyleSheet(f"QTreeWidget {{ background: {C['bg']}; }} QTreeWidget::item {{ padding: 3px 0; }}")
        self.items: dict[str, QTreeWidgetItem] = {}
        self._filling = False
        self._shown = None
        self.itemChanged.connect(self._changed)
        self.init_drops(dropped)

    def fill(self, p: Project, place: str) -> None:
        state = (p.bins, place)
        if state == self._shown:
            return
        self._shown = state
        self._filling = True
        closed = {k for k, i in self.items.items() if not i.isExpanded() and i.childCount()}
        self.clear()
        self.items = {}

        def add(parent, key: str, name: str, icon: str) -> QTreeWidgetItem:
            it = QTreeWidgetItem(parent, [name])
            it.setData(0, Qt.UserRole, key)
            it.setIcon(0, icons.icon(icon, 16))
            it.setToolTip(0, name)
            self.items[key] = it
            return it

        add(self, ALL, "All media", "layers")
        add(self, TIMELINES, "Timelines", "timeline")
        root = add(self, ROOT, "Main bin", "library")

        def grow(parent: QTreeWidgetItem, bin_id: str) -> None:
            for b in bin_children(p, bin_id):
                it = add(parent, b.id, b.name, "folder")
                it.setFlags(it.flags() | Qt.ItemIsEditable)
                grow(it, b.id)

        grow(root, ROOT)
        for k, it in self.items.items():
            it.setExpanded(k not in closed)
        self.setCurrentItem(self.items.get(place, root))
        self._filling = False

    def place(self) -> str:
        it = self.currentItem()
        return it.data(0, Qt.UserRole) if it else ROOT

    def rename(self, bin_id: str) -> None:
        it = self.items.get(bin_id)
        if it is not None and it.flags() & Qt.ItemIsEditable:
            self.scrollToItem(it)
            self.editItem(it, 0)

    def _changed(self, it: QTreeWidgetItem, _col: int) -> None:
        if not self._filling:
            self._shown = None  # a refused name must be put back
            self.renamed.emit(it.data(0, Qt.UserRole), it.text(0))

    def place_at(self, pos: QPoint) -> str | None:
        it = self.itemAt(pos)
        key = it.data(0, Qt.UserRole) if it else ROOT
        return None if key in (ALL, TIMELINES) else key

    def show_target(self, pos: QPoint | None) -> None:
        for it in self.items.values():
            it.setBackground(0, Qt.transparent)
        place = self.place_at(pos) if pos is not None else None
        if place in self.items:
            self.items[place].setBackground(0, color("active"))

    def startDrag(self, actions) -> None:
        key = self.place()
        if key in (ALL, TIMELINES, ROOT):
            return
        mime = QMimeData()
        mime.setData(BIN_MIME, json.dumps([key]).encode())
        d = QDrag(self)
        d.setMimeData(mime)
        d.setPixmap(icons.pixmap("folder", 28, C["accent"], self.devicePixelRatioF()))
        d.exec(Qt.MoveAction)
