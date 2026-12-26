"""A titled, collapsible block of rows."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QPoint, QRectF, QSettings, Qt, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from ..icons import icon, pixmap
from ..theme import color
from . import glyphs  # noqa: F401
from .fields import BoolField

HEADER_H = 30


class _Header(QWidget):
    clicked = Signal()
    drag_moved = Signal(QPoint)  # global position, only when draggable
    drag_done = Signal(QPoint)
    menu_wanted = Signal(QPoint)

    def __init__(self, title: str, draggable: bool):
        super().__init__()
        self.open, self.draggable, self._hover = True, draggable, False
        self._press: QPoint | None = None
        self._dragging = self._ring = False
        self.setFixedHeight(HEADER_H)
        self.setFocusPolicy(Qt.TabFocus)
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(26, 0, 8, 0)
        self.row.setSpacing(2)
        self.label = QLabel(title)
        self.label.setProperty("role", "heading")
        self.label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.row.addWidget(self.label, 1)

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.fillRect(self.rect(), color("line" if self._hover else "raised"))
        if self.hasFocus() and self._ring:
            q.setPen(color("focus"))
            q.drawRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5))
        q.drawPixmap(7, (self.height() - 16) // 2, pixmap("chevron_down" if self.open else "chevron_right", 16, color("text_dim").name()))

    def focusInEvent(self, e) -> None:
        self._ring = e.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason)
        super().focusInEvent(e)

    def enterEvent(self, _e) -> None:
        self._hover = True
        self.update()

    def leaveEvent(self, _e) -> None:
        self._hover = False
        self.update()

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton:
            self._press = e.globalPosition().toPoint()

    def mouseMoveEvent(self, e) -> None:
        if self._press is None or not self.draggable:
            return
        p = e.globalPosition().toPoint()
        if not self._dragging and abs(p.y() - self._press.y()) > 5:
            self._dragging = True
            self.setCursor(Qt.ClosedHandCursor)
        if self._dragging:
            self.drag_moved.emit(p)

    def mouseReleaseEvent(self, e) -> None:
        if e.button() != Qt.LeftButton or self._press is None:
            return
        self._press = None
        if self._dragging:
            self._dragging = False
            self.unsetCursor()
            self.drag_done.emit(e.globalPosition().toPoint())
        elif self.rect().contains(e.position().toPoint()):
            self.clicked.emit()

    def contextMenuEvent(self, e) -> None:
        self.menu_wanted.emit(e.globalPos())

    def keyPressEvent(self, e) -> None:
        if e.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.clicked.emit()
        elif e.key() == Qt.Key_Menu:
            self.menu_wanted.emit(self.mapToGlobal(QPoint(20, self.height())))
        else:
            super().keyPressEvent(e)


class Section(QWidget):
    """Header with a title and, when asked for, an on/off switch, a reset button and a menu.

    ``menu`` fills a QMenu each time it opens. The open state is remembered under ``key``.
    """

    toggled = Signal(bool)  # the enable switch
    reset_requested = Signal()
    opened = Signal(bool)

    def __init__(self, title: str, key: str = "", enable: bool = False, reset: bool = False,
                 menu: Callable[[QMenu], None] | None = None, draggable: bool = False, open_: bool = True,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.key, self._menu = key, menu
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 1)
        lay.setSpacing(0)
        self.header = _Header(title, draggable)
        lay.addWidget(self.header)
        self.body = QWidget()
        self.rows = QVBoxLayout(self.body)
        self.rows.setContentsMargins(12, 8, 8, 10)
        self.rows.setSpacing(4)
        lay.addWidget(self.body)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self.reset_button = self.menu_button = self.switch = None
        if reset:
            b = self.reset_button = self._button("reset", "Reset this section")
            b.clicked.connect(self.reset_requested)
        if menu:
            b = self.menu_button = self._button("more", "More")
            b.clicked.connect(lambda: self.show_menu(b.mapToGlobal(QPoint(0, b.height()))))
        if enable:
            s = self.switch = BoolField(True)
            s.setToolTip("On or off")
            s.edited.connect(lambda v, _d: self.toggled.emit(v))
            self.header.row.addSpacing(4)
            self.header.row.addWidget(s)
        self.header.clicked.connect(lambda: self.set_open(not self.header.open))
        self.header.menu_wanted.connect(self.show_menu)
        self.set_open(self._remembered(open_), False)

    def tool(self, name: str, tip: str) -> QToolButton:
        """One more button in the header, before the others."""
        b = self._button(name, tip)
        self.header.row.removeWidget(b)
        self.header.row.insertWidget(1, b)
        return b

    def _button(self, name: str, tip: str) -> QToolButton:
        b = QToolButton()
        b.setIcon(icon(name, 16))
        b.setToolTip(tip)
        b.setFixedSize(24, 24)
        b.setFocusPolicy(Qt.TabFocus)
        self.header.row.addWidget(b)
        return b

    def _remembered(self, default: bool) -> bool:
        return QSettings().value(f"sections/{self.key}", default, bool) if self.key else default

    def set_title(self, t: str) -> None:
        self.header.label.setText(t)

    def add(self, w: QWidget) -> QWidget:
        self.rows.addWidget(w)
        return w

    @property
    def is_open(self) -> bool:
        return self.header.open

    def set_open(self, on: bool, remember: bool = True) -> None:
        self.header.open = on
        self.body.setVisible(on)
        self.header.update()
        if remember and self.key:
            QSettings().setValue(f"sections/{self.key}", on)
        self.opened.emit(on)

    def set_enabled_state(self, on: bool) -> None:
        if self.switch is not None:
            self.switch.set_value(on)
        self.header.label.setStyleSheet("" if on else f"color: {color('text_dim').name()};")

    def show_menu(self, pos: QPoint) -> None:
        if self._menu is None:
            return
        m = QMenu(self)
        self._menu(m)
        if m.actions():
            m.exec(pos)
        m.deleteLater()
