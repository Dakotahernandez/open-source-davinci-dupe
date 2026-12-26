"""Colour entry: a swatch with its hex value, and our own compact picker."""

from __future__ import annotations

import colorsys
import re

from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, QRectF, QSettings, QSize, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QApplication,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..icons import icon
from ..theme import RADIUS, color
from . import glyphs  # noqa: F401
from .number import FIELD_H, NumberField

SWATCHES = ("#ffffff", "#c8c8c8", "#808080", "#404040", "#000000", "#e0604c", "#e8a33d", "#f1d36b", "#7fb069", "#4fb3a5",
            "#5b8fc4", "#8b6bb0", "#c9688f", "#7a4a32")
MAX_RECENT = 7


def to_hex(c) -> str:
    return "#" + "".join(f"{round(min(max(float(v), 0), 1) * 255):02x}" for v in c[:3])


def from_hex(text: str) -> tuple[float, ...] | None:
    """(r, g, b) or (r, g, b, a) from ``#rgb``, ``#rrggbb`` or ``#rrggbbaa``, with or without the ``#``."""
    s = text.strip().lstrip("#")
    if not re.fullmatch(r"[0-9a-fA-F]+", s):
        return None
    if len(s) in (3, 4):
        s = "".join(ch * 2 for ch in s)
    if len(s) not in (6, 8):
        return None
    return tuple(int(s[i : i + 2], 16) / 255 for i in range(0, len(s), 2))


def qcolor(c, alpha: bool = True) -> QColor:
    v = [min(max(float(x), 0.0), 1.0) for x in c]
    return QColor.fromRgbF(v[0], v[1], v[2], v[3] if alpha and len(v) > 3 else 1.0)


def paint_checks(q: QPainter, r: QRectF, size: int = 4) -> None:
    q.fillRect(r, QColor("#9a9a9a"))
    x0, y0 = int(r.left()), int(r.top())
    for j in range(int(r.height()) // size + 1):
        for i in range(int(r.width()) // size + 1):
            if (i + j) & 1:
                q.fillRect(QRectF(x0 + i * size, y0 + j * size, size, size).intersected(r), QColor("#6a6a6a"))


class _Picking(QObject):
    """Takes the next click anywhere in the app and reports the colour under it."""

    picked = Signal(object)

    def __init__(self, parent: QObject):
        super().__init__(parent)
        QGuiApplication.setOverrideCursor(Qt.CrossCursor)
        QApplication.instance().installEventFilter(self)

    @staticmethod
    def colour_at(pos: QPoint) -> tuple[float, float, float] | None:
        w = QApplication.widgetAt(pos)
        if w is None:
            return None
        local = w.mapFromGlobal(pos)
        at = getattr(w, "color_at", None)  # a viewer can give the exact picture value
        if callable(at):
            c = at(local)
            if c is not None:
                return tuple(float(v) for v in c[:3])
        c = w.grab(QRect(local, QSize(1, 1))).toImage().pixelColor(0, 0)
        return c.redF(), c.greenF(), c.blueF()

    def eventFilter(self, obj, e) -> bool:
        t = e.type()
        if t == QEvent.MouseButtonPress:
            c = self.colour_at(e.globalPosition().toPoint()) if e.button() == Qt.LeftButton else None
            self._finish(c)
            return True
        if t == QEvent.KeyPress and e.key() == Qt.Key_Escape:
            self._finish(None)
            return True
        return t in (QEvent.MouseButtonRelease, QEvent.MouseButtonDblClick)

    def _finish(self, c) -> None:
        QApplication.instance().removeEventFilter(self)
        QGuiApplication.restoreOverrideCursor()
        self.picked.emit(c)
        self.deleteLater()


class _Square(QWidget):
    """Saturation across, brightness down, for one hue."""

    moved = Signal(float, float, bool)

    def __init__(self):
        super().__init__()
        self.h, self.s, self.v = 0.0, 0.0, 1.0
        self.setFixedHeight(130)
        self.setCursor(Qt.CrossCursor)

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect())
        path = QPainterPath()
        path.addRoundedRect(r, RADIUS, RADIUS)
        q.setClipPath(path)
        q.fillRect(r, QColor.fromHsvF(min(self.h, 0.9999), 1, 1))
        g = QLinearGradient(0, 0, r.width(), 0)
        g.setColorAt(0, QColor(255, 255, 255))
        g.setColorAt(1, QColor(255, 255, 255, 0))
        q.fillRect(r, g)
        g = QLinearGradient(0, 0, 0, r.height())
        g.setColorAt(0, QColor(0, 0, 0, 0))
        g.setColorAt(1, QColor(0, 0, 0))
        q.fillRect(r, g)
        p = QPointF(self.s * r.width(), (1 - self.v) * r.height())
        q.setPen(QPen(QColor(0, 0, 0, 160), 3))
        q.drawEllipse(p, 5, 5)
        q.setPen(QPen(QColor("white"), 1.5))
        q.drawEllipse(p, 5, 5)

    def _at(self, e, done: bool) -> None:
        self.s = min(max(e.position().x() / max(1, self.width()), 0.0), 1.0)
        self.v = 1 - min(max(e.position().y() / max(1, self.height()), 0.0), 1.0)
        self.update()
        self.moved.emit(self.s, self.v, done)

    def mousePressEvent(self, e) -> None:
        self._at(e, False)

    def mouseMoveEvent(self, e) -> None:
        self._at(e, False)

    def mouseReleaseEvent(self, e) -> None:
        self._at(e, True)


class _Strip(QWidget):
    """The hue strip, or the alpha strip when ``alpha`` is set."""

    moved = Signal(float, bool)

    def __init__(self, alpha: bool = False):
        super().__init__()
        self.alpha, self.t, self.base = alpha, 0.0, QColor("white")
        self.setFixedHeight(14)
        self.setCursor(Qt.PointingHandCursor)

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(0, 1, 0, -1)
        path = QPainterPath()
        path.addRoundedRect(r, 3, 3)
        q.setClipPath(path)
        g = QLinearGradient(0, 0, r.width(), 0)
        if self.alpha:
            paint_checks(q, r)
            a = QColor(self.base)
            a.setAlpha(0)
            g.setColorAt(0, a)
            g.setColorAt(1, self.base)
        else:
            for i in range(7):
                g.setColorAt(i / 6, QColor.fromHsvF(min(i / 6, 0.9999), 1, 1))
        q.fillRect(r, g)
        q.setClipping(False)
        x = 3 + self.t * (r.width() - 6)
        q.setPen(QPen(QColor(0, 0, 0, 160), 1))
        q.setBrush(QColor("white"))
        q.drawRoundedRect(QRectF(x - 2.5, 0.5, 5, self.height() - 1), 2, 2)

    def _at(self, e, done: bool) -> None:
        self.t = min(max((e.position().x() - 3) / max(1, self.width() - 6), 0.0), 1.0)
        self.update()
        self.moved.emit(self.t, done)

    def mousePressEvent(self, e) -> None:
        self._at(e, False)

    def mouseMoveEvent(self, e) -> None:
        self._at(e, False)

    def mouseReleaseEvent(self, e) -> None:
        self._at(e, True)


class _Chip(QWidget):
    clicked = Signal(object)

    def __init__(self, rgb):
        super().__init__()
        self.rgb = rgb
        self.setFixedSize(26, 18)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(to_hex(rgb))

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        q.setPen(color("line"))
        q.setBrush(qcolor(self.rgb, False))
        q.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 3, 3)

    def mousePressEvent(self, _e) -> None:
        self.clicked.emit(self.rgb)


class ColorPicker(QWidget):
    """Square, hue, alpha, numbers and swatches. ``edited(rgba, done)``."""

    edited = Signal(object, bool)
    picking = Signal(bool)  # True while the next click anywhere takes a colour
    closed = Signal()

    def __init__(self, value=(1.0, 1.0, 1.0, 1.0), alpha: bool = True, parent: QWidget | None = None):
        super().__init__(parent)
        self.has_alpha = alpha
        self._rgba = [1.0, 1.0, 1.0, 1.0]
        self._hsv = (0.0, 0.0, 1.0)
        self.setFixedWidth(240)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)
        self.square, self.hue, self.alpha = _Square(), _Strip(), _Strip(True)
        lay.addWidget(self.square)
        lay.addWidget(self.hue)
        lay.addWidget(self.alpha)
        self.alpha.setVisible(alpha)
        self.hue.setToolTip("Hue")
        self.alpha.setToolTip("Opacity")
        row = QHBoxLayout()
        row.setSpacing(6)
        self.hex = QLineEdit()
        self.hex.setMaxLength(9)
        self.hex.setFixedHeight(FIELD_H)
        self.hex.setToolTip("Hex value")
        self.pick = QToolButton()
        self.pick.setIcon(icon("eyedropper"))
        self.pick.setToolTip("Pick a colour from the window")
        self.pick.setFixedSize(FIELD_H + 2, FIELD_H)
        row.addWidget(self.hex, 1)
        row.addWidget(self.pick)
        lay.addLayout(row)
        nums = QHBoxLayout()
        nums.setSpacing(4)
        self.nums = []
        for i, ch in enumerate("RGBA" if alpha else "RGB"):
            n = NumberField(0, 0, 255, 1, integer=True, prefix=ch)
            n.setMinimumWidth(40)
            n.edited.connect(lambda v, done, i=i: self._num(i, v, done))
            nums.addWidget(n, 1)
            self.nums.append(n)
        lay.addLayout(nums)
        grid = QGridLayout()
        grid.setSpacing(4)
        for i, h in enumerate(SWATCHES):
            chip = _Chip(from_hex(h))
            chip.clicked.connect(self._chip)
            grid.addWidget(chip, i // 7, i % 7)
        for i, h in enumerate(self._recent()):
            rgb = from_hex(h)
            if rgb:
                chip = _Chip(rgb)
                chip.clicked.connect(self._chip)
                grid.addWidget(chip, 2, i)
        lay.addLayout(grid)
        self.square.moved.connect(lambda s, v, done: self._set_hsv(self._hsv[0], s, v, done))
        self.hue.moved.connect(lambda t, done: self._set_hsv(t, self._hsv[1], self._hsv[2], done))
        self.alpha.moved.connect(self._alpha)
        self.hex.editingFinished.connect(self._hexed)
        self.pick.clicked.connect(self.start_pick)
        self.set_value(value)

    @staticmethod
    def _recent() -> list[str]:
        v = QSettings().value("widgets/recent_colours", []) or []
        return [v] if isinstance(v, str) else list(v)[:MAX_RECENT]

    def remember(self) -> None:
        h = to_hex(self._rgba)
        if h not in SWATCHES:
            QSettings().setValue("widgets/recent_colours", [h, *[x for x in self._recent() if x != h]][:MAX_RECENT])

    def value(self) -> tuple[float, ...]:
        return tuple(self._rgba if self.has_alpha else self._rgba[:3])

    def set_value(self, c) -> None:
        self._rgba = [float(x) for x in c[:3]] + [float(c[3]) if len(c) > 3 else 1.0]
        r, g, b = (min(max(v, 0.0), 1.0) for v in self._rgba[:3])
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        # Greys have no hue and black has no saturation: keep the last ones so the handles stay put.
        self._hsv = (h if s > 0 and v > 0 else self._hsv[0], s if v > 0 else self._hsv[1], v)
        self._show()

    def _show(self) -> None:
        self.square.h, self.square.s, self.square.v = self._hsv
        self.hue.t, self.alpha.t = self._hsv[0], self._rgba[3]
        self.alpha.base = qcolor(self._rgba, False)
        for w in (self.square, self.hue, self.alpha):
            w.update()
        if not self.hex.hasFocus():
            self.hex.setText(to_hex(self._rgba))
        for n, v in zip(self.nums, self._rgba, strict=False):
            if not n.busy:
                n.set_value(min(max(v, 0), 1) * 255)

    def _emit(self, done: bool) -> None:
        self.edited.emit(self.value(), done)

    def _set_hsv(self, h, s, v, done) -> None:
        self._hsv = (h, s, v)
        self._rgba[:3] = colorsys.hsv_to_rgb(h, s, v)
        self._show()
        self._emit(done)

    def _alpha(self, a, done) -> None:
        self._rgba[3] = a
        self._show()
        self._emit(done)

    def _num(self, i, v, done) -> None:
        c = list(self._rgba)
        c[i] = v / 255
        self.set_value(c)
        self._emit(done)

    def _chip(self, rgb) -> None:
        self.set_value((*rgb, self._rgba[3]))
        self._emit(True)

    def _hexed(self) -> None:
        c = from_hex(self.hex.text())
        if c is None:
            self.hex.setText(to_hex(self._rgba))
        elif to_hex(c) != to_hex(self._rgba) or len(c) == 4:
            self.set_value((*c[:3], c[3] if len(c) == 4 else self._rgba[3]))
            self._emit(True)

    def start_pick(self) -> None:
        picker = _Picking(self)
        win = self.window()
        popup = win.windowFlags() & Qt.Popup == Qt.Popup
        if popup:
            win.hide()  # a popup would swallow the click
        self.picking.emit(True)
        picker.picked.connect(lambda c: self._picked(c, win if popup else None))

    def _picked(self, c, win) -> None:
        self.picking.emit(False)
        if c is not None:
            self._chip(c)
        if win is not None:
            win.show()

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.fillRect(self.rect(), color("raised"))
        q.setPen(color("line"))
        q.drawRect(self.rect().adjusted(0, 0, -1, -1))

    def closeEvent(self, e) -> None:
        self.remember()
        self.closed.emit()
        super().closeEvent(e)


class ColorField(QWidget):
    """The swatch and hex value of a colour. Click it to open the picker."""

    edited = Signal(object, bool)
    picking = Signal(bool)  # True while the next click anywhere takes a colour

    def __init__(self, value=(1.0, 1.0, 1.0, 1.0), alpha: bool = True, parent: QWidget | None = None):
        super().__init__(parent)
        self._value = tuple(value)
        self._alpha = alpha and len(self._value) != 3
        self._mixed = False
        self.picker: ColorPicker | None = None
        self.setFixedHeight(FIELD_H)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumWidth(80)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.PointingHandCursor)

    def value(self) -> tuple[float, ...]:
        return self._value

    @property
    def busy(self) -> bool:
        return False

    def set_value(self, v) -> None:
        self._mixed = False
        v = tuple(v)
        if v != self._value:
            self._value = v
            self.update()
            if self.picker is not None and self.picker.value() != v:
                self.picker.set_value(v)

    def set_mixed(self, on: bool) -> None:
        if on != self._mixed:
            self._mixed = on
            self.update()

    def _edited(self, v, done) -> None:
        self._mixed = False
        n = len(self._value)
        self._value = tuple(v)[:n] if n == 3 else tuple(v)
        self.update()
        self.edited.emit(self._value, done)

    def open(self) -> None:
        if self.picker is not None:
            return
        p = self.picker = ColorPicker(self._value, self._alpha, self)
        p.setWindowFlags(Qt.Popup | Qt.FramelessWindowHint)
        p.setAttribute(Qt.WA_DeleteOnClose)
        p.edited.connect(self._edited)
        p.picking.connect(self.picking)
        p.closed.connect(self._closed)
        p.adjustSize()
        below = self.mapToGlobal(QPoint(0, self.height() + 4))
        screen = self.screen().availableGeometry()
        x = min(max(below.x(), screen.left() + 4), screen.right() - p.width() - 4)
        y = below.y() if below.y() + p.height() < screen.bottom() else max(screen.top(), below.y() - p.height() - self.height() - 8)
        p.move(x, y)
        p.show()

    def _closed(self) -> None:
        self.picker = None

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton:
            self.open()
        else:
            e.ignore()

    def keyPressEvent(self, e) -> None:
        if e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.open()
        else:
            super().keyPressEvent(e)

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        q.setPen(color("focus" if self.hasFocus() else "line"))
        q.setBrush(color("field"))
        q.drawRoundedRect(r, RADIUS, RADIUS)
        sw = QRectF(4, 4, 40, self.height() - 8)
        path = QPainterPath()
        path.addRoundedRect(sw, 2, 2)
        q.save()
        q.setClipPath(path)
        if self._mixed:
            q.fillRect(sw, color("raised"))
        else:
            c = qcolor(self._value)
            if c.alpha() < 255:
                paint_checks(q, sw)
                q.fillRect(QRectF(sw.left(), sw.top(), sw.width() / 2, sw.height()), qcolor(self._value, False))
                q.fillRect(QRectF(sw.center().x(), sw.top(), sw.width() / 2, sw.height()), c)
            else:
                q.fillRect(sw, c)
        q.restore()
        q.setPen(color("line"))
        q.setBrush(Qt.NoBrush)
        q.drawRoundedRect(sw, 2, 2)
        q.setPen(color("text_dim" if self._mixed or not self.isEnabled() else "text"))
        tr = r.adjusted(51, 0, -7, 0)
        q.drawText(tr, Qt.AlignVCenter | Qt.AlignLeft, "Mixed" if self._mixed else to_hex(self._value).upper())
        if not self._mixed and len(self._value) > 3 and self._value[3] < 0.9995:
            q.setPen(color("text_faint"))
            q.drawText(tr, Qt.AlignVCenter | Qt.AlignRight, f"{self._value[3] * 100:.0f}%")


