"""The other fields: choice, switch, text, point, file, font and curve.

Every field has ``edited(value, done)``, ``set_value``, ``set_mixed``, ``value`` and ``busy``.
"""

from __future__ import annotations

import os

from PySide6.QtCore import QPointF, QRectF, QSettings, QSize, Qt, Signal
from PySide6.QtGui import QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QPlainTextEdit,
    QSizePolicy,
    QStyledItemDelegate,
    QToolButton,
    QWidget,
)

from ...text.fonts import families, resolve_family
from ..icons import icon, pixmap
from ..theme import RADIUS, color
from . import glyphs  # noqa: F401
from .number import FIELD_H, NumberField


class ChoiceField(QComboBox):
    """A drop-down of (value, label) pairs."""

    edited = Signal(object, bool)
    busy = False

    def __init__(self, choices=(), value=None, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedHeight(FIELD_H)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumContentsLength(4)
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMaxVisibleItems(24)
        self._extra = False
        self.set_choices(choices)
        if value is not None:
            self.set_value(value)
        self.activated.connect(lambda i: self.edited.emit(self.itemData(i), True))

    def set_choices(self, choices) -> None:
        choices = tuple((c, c) if isinstance(c, str) else tuple(c) for c in choices)
        if choices == getattr(self, "_choices", None):
            return
        self._choices = choices
        old = self.currentData()
        self.clear()
        for v, label in choices:
            self.addItem(str(label), v)
        self.setCurrentIndex(self.findData(old))

    def value(self):
        return self.currentData()

    def set_value(self, v) -> None:
        i = self.findData(v)
        if i < 0:  # keep a value we do not know, instead of showing a wrong one
            self.addItem(str(v), v)
            i = self.count() - 1
        if i != self.currentIndex():
            self.setCurrentIndex(i)

    def set_mixed(self, on: bool) -> None:
        if on:
            self.setPlaceholderText("Mixed")
            self.setCurrentIndex(-1)

    def wheelEvent(self, e) -> None:
        super().wheelEvent(e) if self.hasFocus() else e.ignore()

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        on, r = self.isEnabled(), QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        q.setPen(color("focus" if self.hasFocus() else "text_faint" if self.underMouse() and on else "line"))
        q.setBrush(color("field"))
        q.drawRoundedRect(r, RADIUS, RADIUS)
        q.drawPixmap(self.width() - 21, (self.height() - 14) // 2, pixmap("chevron_down", 14, color("text_dim" if on else "text_faint").name()))
        mixed = self.currentIndex() < 0
        q.setPen(color("text_faint" if not on else "text_dim" if mixed else "text"))
        text = self.placeholderText() if mixed else self.currentText()
        room = r.adjusted(7, 0, -24, 0)
        q.drawText(room, Qt.AlignVCenter | Qt.AlignLeft, q.fontMetrics().elidedText(text, Qt.ElideRight, int(room.width())))


class BoolField(QWidget):
    """An on/off switch."""

    edited = Signal(object, bool)
    busy = False

    def __init__(self, value: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self._value, self._mixed, self._hover = bool(value), False, False
        self.setFixedSize(30, FIELD_H)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.PointingHandCursor)

    def value(self) -> bool:
        return self._value

    def set_value(self, v) -> None:
        if bool(v) != self._value or self._mixed:
            self._value, self._mixed = bool(v), False
            self.update()

    def set_mixed(self, on: bool) -> None:
        if on != self._mixed:
            self._mixed = on
            self.update()

    def toggle(self) -> None:
        self._value, self._mixed = (True if self._mixed else not self._value), False
        self.update()
        self.edited.emit(self._value, True)

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton:
            self.toggle()
        else:
            e.ignore()

    def keyPressEvent(self, e) -> None:
        if e.key() in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
            self.toggle()
        else:
            super().keyPressEvent(e)

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        r = QRectF(1, self.height() / 2 - 7.5, 28, 15)
        on = self._value and not self._mixed
        q.setPen(QPen(color("focus" if self.hasFocus() else "accent" if on else "text_faint"), 1))
        q.setBrush(color("accent" if on else "field"))
        q.setOpacity(1.0 if self.isEnabled() else 0.45)
        q.drawRoundedRect(r, 7.5, 7.5)
        q.setPen(Qt.NoPen)
        q.setBrush(color("accent_text" if on else "text_dim"))
        x = r.center().x() if self._mixed else r.right() - 7.5 if on else r.left() + 7.5
        if self._mixed:
            q.drawRoundedRect(QRectF(x - 4, r.center().y() - 1, 8, 2), 1, 1)
        else:
            q.drawEllipse(QPointF(x, r.center().y()), 4.5, 4.5)


class _Lines(QPlainTextEdit):
    left = Signal()

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key_Escape:
            self.clearFocus()
        else:
            super().keyPressEvent(e)

    def focusOutEvent(self, e) -> None:
        super().focusOutEvent(e)
        self.left.emit()


class TextField(QWidget):
    """One line of text, or several with ``lines`` above 1. ``live`` sends every keystroke."""

    edited = Signal(object, bool)

    def __init__(self, value: str = "", lines: int = 1, live: bool = True, placeholder: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self._multi = lines > 1
        self._live = live
        self._set = False
        self._changed = False
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        if self._multi:
            e = self.edit = _Lines()
            e.setTabChangesFocus(True)
            e.setFixedHeight(lines * e.fontMetrics().lineSpacing() + 14)
            e.document().setDocumentMargin(1)
            e.textChanged.connect(self._typed)
            e.left.connect(self._finished)
        else:
            e = self.edit = QLineEdit()
            e.setFixedHeight(FIELD_H)
            e.textEdited.connect(lambda _t: self._typed())
            e.editingFinished.connect(self._finished)
        e.setPlaceholderText(placeholder)
        self._placeholder = placeholder
        lay.addWidget(e)
        self.setFocusProxy(e)
        self.set_value(value)

    def value(self) -> str:
        return self.edit.toPlainText() if self._multi else self.edit.text()

    @property
    def busy(self) -> bool:
        return self._changed and self.edit.hasFocus()

    def set_value(self, v) -> None:
        self.edit.setPlaceholderText(self._placeholder)
        v = "" if v is None else str(v)
        if v == self.value():
            return
        self._set = True
        if self._multi:
            pos = self.edit.textCursor().position()
            self.edit.setPlainText(v)
            c = self.edit.textCursor()
            c.setPosition(min(pos, len(v)))
            self.edit.setTextCursor(c)
        else:
            self.edit.setText(v)
        self._set = False

    def set_mixed(self, on: bool) -> None:
        if on:
            self.set_value("")
            self.edit.setPlaceholderText("Mixed")

    def abandon(self) -> None:
        self._changed = False

    def _typed(self) -> None:
        if not self._set:
            self._changed = True
            if self._live:
                self.edited.emit(self.value(), False)

    def _finished(self) -> None:
        if self._changed:
            self._changed = False
            self.edited.emit(self.value(), True)


class PointField(QWidget):
    """Two numbers for a point or a pair."""

    edited = Signal(object, bool)
    nudged = Signal(object, bool)
    reset_requested = Signal()

    def __init__(self, value=(0.0, 0.0), lo=None, hi=None, step: float = 1.0, unit: str = "", prefixes=("X", "Y"),
                 parent: QWidget | None = None, **kw):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.fields = [NumberField(value[i], lo, hi, step, unit, prefix=prefixes[i], **kw) for i in range(2)]
        for i, f in enumerate(self.fields):
            lay.addWidget(f, 1)
            f.edited.connect(lambda _v, done: self.edited.emit(self.value(), done))
            f.nudged.connect(lambda d, done, i=i: self.nudged.emit((d, 0.0) if i == 0 else (0.0, d), done))
            f.reset_requested.connect(self.reset_requested)

    def value(self) -> tuple[float, float]:
        return tuple(f.value() for f in self.fields)

    def abandon(self) -> None:
        for f in self.fields:
            f.abandon()

    def set_value(self, v) -> None:
        for f, x in zip(self.fields, v, strict=False):
            if not f.busy:
                f.set_value(x)

    def set_mixed(self, on: bool) -> None:
        for f in self.fields:
            f.set_mixed(on)

    @property
    def busy(self) -> bool:
        return all(f.busy for f in self.fields)


class WheelField(QWidget):
    """The four numbers of a colour wheel: red, green, blue, and one for all three."""

    edited = Signal(object, bool)
    nudged = Signal(object, bool)
    reset_requested = Signal()
    NAMES = ("R", "G", "B", "All")

    def __init__(self, value=(0.0, 0.0, 0.0, 0.0), lo=None, hi=None, step: float = 0.01, parent: QWidget | None = None):
        super().__init__(parent)
        lay = QGridLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.fields = [NumberField(value[i], lo, hi, step, prefix=n) for i, n in enumerate(self.NAMES)]
        for i, f in enumerate(self.fields):
            lay.addWidget(f, i // 2, i % 2)
            f.edited.connect(lambda _v, done: self.edited.emit(self.value(), done))
            f.nudged.connect(lambda d, done, i=i: self.nudged.emit(tuple(d if k == i else 0.0 for k in range(4)), done))
            f.reset_requested.connect(self.reset_requested)

    value, set_value, set_mixed, busy = PointField.value, PointField.set_value, PointField.set_mixed, PointField.busy


class FileField(QWidget):
    """A file path with a browse button. Files can be dropped on it."""

    edited = Signal(object, bool)

    def __init__(self, value: str = "", filters: str = "", title: str = "Choose a file", parent: QWidget | None = None):
        super().__init__(parent)
        self.filters, self.title = filters, title
        self._path, self._mixed = "", False
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.name = QLineEdit()
        self.name.setReadOnly(True)
        self.name.setFixedHeight(FIELD_H)
        self.name.setPlaceholderText("No file")
        self.clear_button = QToolButton()
        self.clear_button.setIcon(icon("close", 12))
        self.clear_button.setToolTip("Remove the file")
        self.button = QToolButton()
        self.button.setIcon(icon("folder"))
        self.button.setToolTip("Browse")
        for b in (self.clear_button, self.button):
            b.setFixedSize(FIELD_H, FIELD_H)
        lay.addWidget(self.name, 1)
        lay.addWidget(self.clear_button)
        lay.addWidget(self.button)
        self.button.clicked.connect(self.browse)
        self.clear_button.clicked.connect(lambda: self._choose(""))
        self.setAcceptDrops(True)
        self.set_value(value)

    busy = False

    def value(self) -> str:
        return self._path

    def set_value(self, v) -> None:
        self._path = str(v or "")
        missing = bool(self._path) and not os.path.exists(self._path)
        self.name.setText(os.path.basename(self._path))
        self.name.setToolTip(f"{self._path}\nThis file is missing." if missing else self._path)
        self.name.setStyleSheet(f"color: {color('danger').name()};" if missing else "")
        self.name.setPlaceholderText("No file")
        self.clear_button.setVisible(bool(self._path))

    def set_mixed(self, on: bool) -> None:
        if on:
            self.set_value("")
            self.name.setPlaceholderText("Mixed")

    def _choose(self, path: str) -> None:
        self.set_value(path)
        self.edited.emit(path, True)

    def browse(self) -> None:
        key = "widgets/last_folder"
        start = os.path.dirname(self._path) if self._path else str(QSettings().value(key, "") or "")
        path, _ = QFileDialog.getOpenFileName(self, self.title, start, self.filters)
        if path:
            QSettings().setValue(key, os.path.dirname(path))
            self._choose(path)

    def dragEnterEvent(self, e) -> None:
        if any(u.isLocalFile() for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        path = next((u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()), "")
        if path:
            e.acceptProposedAction()
            self._choose(path)


class _FontDelegate(QStyledItemDelegate):
    """Shows each family name in its own face, made only for the rows on screen."""

    def initStyleOption(self, opt, index) -> None:
        super().initStyleOption(opt, index)
        f = QFont(resolve_family(index.data()))
        f.setPixelSize(15)
        opt.font = f

    def sizeHint(self, opt, index) -> QSize:
        return QSize(160, 24)


class FontField(ChoiceField):
    """The font families on this computer. Type to jump to one."""

    _families: tuple[str, ...] = ()

    def __init__(self, value: str = "", parent: QWidget | None = None):
        if not FontField._families:
            FontField._families = tuple(families())  # "Sans", "Serif" and "Mono" first, which every computer has
        super().__init__(tuple((f, f) for f in FontField._families), parent=parent)
        self.setItemDelegate(_FontDelegate(self))
        self.view().setMinimumWidth(240)
        self.set_value(value or "Sans")


class CurveField(QWidget):
    """A small editable curve of (x, y) points from 0 to 1. Click adds a point, right-click removes one."""

    edited = Signal(object, bool)

    def __init__(self, value=((0.0, 0.0), (1.0, 1.0)), parent: QWidget | None = None):
        super().__init__(parent)
        self._pts = tuple(tuple(p) for p in value)
        self._mixed, self._at = False, -1
        self.setFixedHeight(130)
        self.setMinimumWidth(100)
        self.setCursor(Qt.CrossCursor)

    @property
    def busy(self) -> bool:
        return self._at >= 0

    def value(self):
        return self._pts

    def set_value(self, v) -> None:
        self._pts, self._mixed = tuple(tuple(p) for p in v), False
        self.update()

    def set_mixed(self, on: bool) -> None:
        self._mixed = on
        self.update()

    def _box(self) -> QRectF:
        return QRectF(self.rect()).adjusted(6, 6, -6, -6)

    def _pos(self, p) -> QPointF:
        b = self._box()
        return QPointF(b.left() + p[0] * b.width(), b.bottom() - p[1] * b.height())

    def _hit(self, pos: QPointF) -> int:
        d = [(self._pos(p) - pos).manhattanLength() for p in self._pts]
        i = min(range(len(d)), key=d.__getitem__, default=-1)
        return i if i >= 0 and d[i] < 12 else -1

    def _move(self, pos: QPointF, done: bool) -> None:
        b, i = self._box(), self._at
        x = min(max((pos.x() - b.left()) / b.width(), 0.0), 1.0)
        y = min(max((b.bottom() - pos.y()) / b.height(), 0.0), 1.0)
        lo = self._pts[i - 1][0] + 0.005 if i > 0 else 0.0
        hi = self._pts[i + 1][0] - 0.005 if i < len(self._pts) - 1 else 1.0
        self._pts = self._pts[:i] + ((min(max(x, lo), max(lo, hi)), y),) + self._pts[i + 1 :]
        self.update()
        self.edited.emit(self._pts, done)

    def mousePressEvent(self, e) -> None:
        i = self._hit(e.position())
        if e.button() == Qt.RightButton:
            if i >= 0 and len(self._pts) > 2:
                self._pts = self._pts[:i] + self._pts[i + 1 :]
                self.update()
                self.edited.emit(self._pts, True)
        elif e.button() == Qt.LeftButton:
            if i < 0:
                b = self._box()
                x = min(max((e.position().x() - b.left()) / b.width(), 0.0), 1.0)
                i = sum(p[0] < x for p in self._pts)
                self._pts = self._pts[:i] + ((x, 0.0),) + self._pts[i:]
            self._at = i
            self._move(e.position(), False)

    def mouseMoveEvent(self, e) -> None:
        if self._at >= 0:
            self._move(e.position(), False)

    def mouseReleaseEvent(self, e) -> None:
        if self._at >= 0:
            self._at = -1
            self.edited.emit(self._pts, True)

    def contextMenuEvent(self, e) -> None:
        e.accept()

    def _samples(self, n: int = 128) -> list[float]:
        try:
            from ...color.curves import curve_lut

            return [float(v) for v in curve_lut(self._pts, n)]
        except Exception:  # straight lines when the grading maths is not there or refuses the points
            import numpy as np

            return [float(v) for v in np.interp(np.linspace(0, 1, n), *zip(*self._pts, strict=True))]

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        q.setPen(color("line"))
        q.setBrush(color("field"))
        q.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), RADIUS, RADIUS)
        b = self._box()
        q.setPen(color("line_soft"))
        for i in range(1, 4):
            q.drawLine(QPointF(b.left() + b.width() * i / 4, b.top()), QPointF(b.left() + b.width() * i / 4, b.bottom()))
            q.drawLine(QPointF(b.left(), b.top() + b.height() * i / 4), QPointF(b.right(), b.top() + b.height() * i / 4))
        if self._mixed:
            q.setPen(color("text_dim"))
            q.drawText(b, Qt.AlignCenter, "Mixed")
            return
        ys = self._samples()
        q.setPen(QPen(color("accent"), 1.5))
        q.setBrush(Qt.NoBrush)
        q.drawPolyline(QPolygonF([self._pos((i / (len(ys) - 1), min(max(y, 0), 1))) for i, y in enumerate(ys)]))
        for i, p in enumerate(self._pts):
            q.setBrush(color("accent" if i == self._at else "text"))
            q.setPen(color("field"))
            q.drawEllipse(self._pos(p), 4, 4)
