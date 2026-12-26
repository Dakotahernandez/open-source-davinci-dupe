"""Small shared parts of the grade page: icon buttons, and lists of pictures."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEvent, QRectF, QSize, Qt
from PySide6.QtGui import QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QListWidget, QStyle, QStyledItemDelegate, QToolButton

from ..icons import icon
from ..theme import color

PIC = Qt.UserRole + 1  # the item data that holds a tile's picture


def keeps_key(e: QEvent, *keys: int) -> bool:
    """True when a widget should take one of ``keys`` ahead of the window's shortcuts. With Ctrl or Alt
    held it is a command, such as Alt+Down for the next clip, so then it goes to the window."""
    return e.type() == QEvent.ShortcutOverride and e.key() in keys and not e.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier)


def tool_button(glyph: str, tip: str, fn=None, checkable: bool = False) -> QToolButton:
    b = QToolButton(checkable=checkable)
    b.setIcon(icon(glyph, 18))
    b.setIconSize(QSize(18, 18))
    b.setToolTip(tip)
    b.setAccessibleName(tip.split("\n")[0])
    if fn:
        b.clicked.connect(lambda _=False: fn())
    return b


class PictureTile(QStyledItemDelegate):
    """A picture with its name below, used by the LUT list and the looks."""

    def __init__(self, parent, size: QSize):
        super().__init__(parent)
        self.size = size

    def sizeHint(self, _o, _i) -> QSize:
        return QSize(self.size.width() + 10, self.size.height() + 28)

    def paint(self, q: QPainter, o, index) -> None:
        q.save()
        q.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        r = QRectF(o.rect).adjusted(4, 3, -4, -3)
        pic = QRectF(r.left(), r.top(), r.width(), r.height() - 20)
        on, over = bool(o.state & QStyle.State_Selected), bool(o.state & QStyle.State_MouseOver)
        path = QPainterPath()
        path.addRoundedRect(pic, 4, 4)
        q.fillPath(path, color("field"))
        pm = index.data(PIC)
        if isinstance(pm, QPixmap) and not pm.isNull():
            q.save()
            q.setClipPath(path)
            k = max(pic.width() / pm.width(), pic.height() / pm.height())
            s = QRectF(0, 0, pm.width() * k, pm.height() * k)
            s.moveCenter(pic.center())
            q.drawPixmap(s, pm, QRectF(pm.rect()))
            q.restore()
        q.setPen(QPen(color("accent" if on else "text_faint" if over else "line"), 2 if on else 1))
        q.setBrush(Qt.NoBrush)
        q.drawPath(path)
        q.setPen(color("text" if on or over else "text_dim"))
        text = q.fontMetrics().elidedText(index.data(Qt.DisplayRole) or "", Qt.ElideRight, int(r.width()) - 4)
        q.drawText(QRectF(r.left() + 2, pic.bottom() + 2, r.width() - 4, 18), Qt.AlignLeft | Qt.AlignVCenter, text)
        q.restore()


class KeyList(QListWidget):
    """A list that keeps some keys for itself, ahead of the window's shortcuts: ``keys`` maps a key to a call."""

    def __init__(self) -> None:
        super().__init__()
        self.keys: dict[int, Callable[[], object]] = {}

    def event(self, e) -> bool:
        if e.type() == QEvent.ShortcutOverride and e.key() in self.keys and not e.modifiers():
            e.accept()
            return True
        return super().event(e)

    def keyPressEvent(self, e) -> None:
        if e.key() in self.keys and not e.modifiers():
            self.keys[e.key()]()
        else:
            super().keyPressEvent(e)


class _Tiles(KeyList):
    """Tiles that share the width between them, so there is never an empty strip at the side."""

    def __init__(self, size: QSize):
        super().__init__()
        self._least, self._shape = size.width(), size.height() / size.width()
        self._tile = PictureTile(self, QSize(size))
        self.setItemDelegate(self._tile)

    def resizeEvent(self, e) -> None:
        room = self.width() - self.verticalScrollBar().sizeHint().width() - 4
        columns = max(1, (room + 4) // (self._least + 10))
        w = room // columns - 10
        if w > 20 and w != self._tile.size.width():
            self._tile.size = QSize(w, round(w * self._shape))
            self.scheduleDelayedItemsLayout()
        super().resizeEvent(e)


def picture_list(size: QSize, name: str) -> KeyList:
    """``size`` is the smallest picture; they grow to fill the width."""
    w = _Tiles(size)
    w.setViewMode(QListWidget.IconMode)
    w.setResizeMode(QListWidget.Adjust)
    w.setMovement(QListWidget.Static)
    w.setUniformItemSizes(True)
    w.setMouseTracking(True)
    w.setSpacing(0)
    w.setAccessibleName(name)
    w.setVerticalScrollMode(QListWidget.ScrollPerPixel)
    w.setContextMenuPolicy(Qt.CustomContextMenu)
    w.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    return w
