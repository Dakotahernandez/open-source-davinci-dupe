"""The hand-drawn parts of a channel strip: scale, fader, meter and pan knob."""

from __future__ import annotations

import math
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

from ..theme import color

TOP_DB, FLOOR_DB = 12.0, -96.0
# Where levels sit on the way up, close to what mixing desks use: fine around 0, coarse far down.
_DB = np.array([-96.0, -60, -50, -40, -30, -20, -15, -10, -5, 0, 5, 10, 12])
_AT = np.array([0.0, 0.055, 0.10, 0.165, 0.265, 0.405, 0.49, 0.59, 0.70, 0.815, 0.91, 0.975, 1.0])
MARKS = (10, 5, 0, -5, -10, -15, -20, -30, -40, -60)
PAD = 9  # room above and below the scale, so the fader cap is never cut off


def level_to_pos(db: float) -> float:
    """0 at the bottom, 1 at the top."""
    return float(np.interp(db, _DB, _AT))


def pos_to_level(p: float) -> float:
    return float(np.interp(p, _AT, _DB))


def level_text(db: float) -> str:
    if db <= FLOOR_DB:
        return "Off"
    s = f"{db:.1f}"
    return "0.0" if s == "-0.0" else s if db < 0 else f"+{s}" if db > 0 else s


def to_db(x: float) -> float:
    return 20 * math.log10(x) if x > 1e-6 else -120.0


def _small(q: QPainter, px: int = 9) -> None:
    f = q.font()
    f.setPixelSize(px)
    q.setFont(f)


class _Scaled(QWidget):
    """A widget whose height carries the shared level scale."""

    def y(self, db: float) -> float:
        return self.height() - PAD - level_to_pos(db) * (self.height() - 2 * PAD)

    def db(self, y: float) -> float:
        return pos_to_level((self.height() - PAD - y) / max(1, self.height() - 2 * PAD))


class Fader(_Scaled):
    """Drag to set, Shift for fine steps, double click for 0 dB, wheel and arrows for half steps."""

    edited = Signal(float, bool)  # dB, done
    pressed = Signal()

    def __init__(self, name: str = "Level"):
        super().__init__()
        self.value, self._drag, self._hover = 0.0, None, False
        self.setFixedWidth(46)
        self.setMinimumHeight(90)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.setAccessibleName(name)
        self.setToolTip("Drag to set the level. Shift is finer, double click goes to 0 dB")

    @property
    def busy(self) -> bool:
        return self._drag is not None

    def set_value(self, db: float) -> None:
        db = min(max(float(db), FLOOR_DB), TOP_DB)
        if abs(db - self.value) > 1e-3:
            self.value = db
            self.update()

    def _commit(self, db: float, done: bool) -> None:
        db = min(max(db, FLOOR_DB), TOP_DB)
        db = round(db, 1) if db > -60 else round(db)
        self.value = float(db)
        self.update()
        self.edited.emit(self.value, done)

    def mousePressEvent(self, e) -> None:
        if e.button() != Qt.LeftButton:
            return e.ignore()
        y, cap = e.position().y(), self.y(self.value)
        self._drag = (y, cap if abs(y - cap) < 14 else y)
        self.pressed.emit()
        if self._drag[0] == self._drag[1] and abs(y - cap) >= 14:
            self._commit(self.db(y), False)
        self.update()

    def mouseMoveEvent(self, e) -> None:
        if self._drag is None:
            return
        y0, cap = self._drag
        y = e.position().y()
        k = 0.15 if e.modifiers() & Qt.ShiftModifier else 1.0
        cap += (y - y0) * k
        self._drag = (y, cap)
        db = self.db(cap)
        if abs(cap - self.y(0)) < 3 and k == 1.0:
            db = 0.0  # a light catch at 0 dB
        self._commit(db, False)
        QToolTip.showText(e.globalPosition().toPoint(), f"{level_text(self.value)} dB", self)

    def mouseReleaseEvent(self, e) -> None:
        if e.button() == Qt.LeftButton and self._drag is not None:
            self._drag = None
            self._commit(self.value, True)

    def mouseDoubleClickEvent(self, _e) -> None:
        self.pressed.emit()
        self._drag = None
        self._commit(0.0, True)

    def _nudge(self, d: float) -> None:
        self.pressed.emit()
        self._commit(self.value + d, True)

    def wheelEvent(self, e) -> None:
        d = e.angleDelta().y()
        if d and self.hasFocus():
            self._nudge((0.5 if d > 0 else -0.5) * (0.2 if e.modifiers() & Qt.ShiftModifier else 1))
            e.accept()
        else:
            e.ignore()

    def keyPressEvent(self, e) -> None:
        step = {Qt.Key_Up: 0.5, Qt.Key_Down: -0.5, Qt.Key_PageUp: 3, Qt.Key_PageDown: -3}.get(e.key())
        if step:
            self._nudge(step)
        elif e.key() in (Qt.Key_Backspace, Qt.Key_Delete):
            self._nudge(-self.value)
        else:
            super().keyPressEvent(e)

    def enterEvent(self, _e) -> None:
        self._hover = True
        self.update()

    def leaveEvent(self, _e) -> None:
        self._hover = False
        self.update()

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        x = 13.0
        _small(q)
        fm, last = q.fontMetrics(), -99.0
        for m in MARKS:
            y = self.y(m)
            q.setPen(QPen(color("text_faint", 210 if m == 0 else 110), 1))
            q.drawLine(QPointF(x + 7, y), QPointF(x + 12, y))
            if y - last >= 12:
                q.setPen(color("text_dim" if m == 0 else "text_faint"))
                q.drawText(QPointF(x + 15, y + fm.ascent() / 2 - 1), str(abs(m)))
                last = y
        q.setPen(Qt.NoPen)
        q.setBrush(color("field"))
        q.drawRoundedRect(QRectF(x - 1.5, PAD - 3, 3, self.height() - 2 * PAD + 6), 1.5, 1.5)
        y = round(self.y(self.value)) + 0.0
        cap = QRectF(x - 10, y - 9, 20, 18)
        live = self._drag is not None or self._hover or self.hasFocus()
        g = QLinearGradient(cap.topLeft(), cap.bottomLeft())
        top, low = color("text_dim" if live else "text_faint"), color("line")
        g.setColorAt(0, top)
        g.setColorAt(0.42, low)
        g.setColorAt(0.58, low)
        g.setColorAt(1, top.darker(150))
        q.setBrush(g)
        q.setPen(QPen(color("bg"), 1))
        q.drawRoundedRect(cap, 3, 3)
        q.setPen(QPen(color("accent" if self._drag is not None else "text"), 1.6))
        q.drawLine(QPointF(x - 7, y), QPointF(x + 7, y))


class Meter(_Scaled):
    """Peak and RMS bars for left and right, a held peak line, and a light that stays on after an over."""

    HOLD, FALL = 1.4, 26.0  # seconds a peak stays, and dB a second it falls by after that

    def __init__(self, wide: bool = False):
        super().__init__()
        self.bar = 7 if wide else 5
        self.setFixedWidth(2 * self.bar + 3 + 2)
        self.setMinimumHeight(90)
        self.peak = [-120.0, -120.0]
        self.rms = [-120.0, -120.0]
        self.held = [-120.0, -120.0]
        self._held_at = [0.0, 0.0]
        self.most = -120.0
        self.clipped = False
        self._at = time.monotonic()
        self.setToolTip("Bright is the average, dim is the peak. The light at the top means the sound went over 0 dB. Click to clear it")

    def feed(self, values: tuple[float, float, float, float] | None, now: float | None = None) -> None:
        """New linear values, or None for silence. Call it for every picture, so that it can fall."""
        now = time.monotonic() if now is None else now
        dt, self._at = min(max(now - self._at, 0.0), 0.5), now
        v = values or (0.0, 0.0, 0.0, 0.0)
        before = (*self.peak, *self.rms, *self.held)
        for i in (0, 1):
            p, r = to_db(v[i]), to_db(v[2 + i])
            self.peak[i] = max(p, self.peak[i] - self.FALL * dt, -120.0)
            self.rms[i] = r if r > self.rms[i] else max(r, self.rms[i] - self.FALL * 0.8 * dt, -120.0)
            if p >= self.held[i]:
                self.held[i], self._held_at[i] = p, now
            elif now - self._held_at[i] > self.HOLD:
                self.held[i] = max(self.held[i] - self.FALL * dt, -120.0)
            self.most = max(self.most, p)
            if v[i] > 1.0:
                self.clipped = True
        if any(max(a, -97) != max(b, -97) for a, b in zip(before, (*self.peak, *self.rms, *self.held), strict=True)):
            self.update()

    def clear(self) -> None:
        self.clipped, self.most = False, -120.0
        self.update()

    def mousePressEvent(self, _e) -> None:
        self.clear()

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        bottom, top, h0 = self.y(FLOOR_DB), self.y(6.0), self.y(0.0)
        g = QLinearGradient(0, bottom, 0, top)
        span = bottom - top or 1

        def stop(db: float) -> float:
            return min(max((bottom - self.y(db)) / span, 0.0), 1.0)

        for db, name in ((-96, "ok"), (-20, "ok"), (-9, "accent"), (-3, "accent"), (0, "danger"), (6, "danger")):
            g.setColorAt(stop(db), color(name))
        for i in (0, 1):
            x = 1 + i * (self.bar + 3)
            q.fillRect(QRectF(x, top, self.bar, bottom - top), color("field"))
            q.setOpacity(0.42)
            y = max(self.y(self.peak[i]), top)
            q.fillRect(QRectF(x, y, self.bar, bottom - y), g)
            q.setOpacity(1.0)
            y = max(self.y(self.rms[i]), top)
            q.fillRect(QRectF(x, y, self.bar, bottom - y), g)
            if self.held[i] > -90:
                y = max(self.y(self.held[i]), top + 1)
                q.fillRect(QRectF(x, y - 1, self.bar, 1.5), color("danger" if self.held[i] > 0 else "text"))
        q.fillRect(QRectF(1, h0, self.width() - 2, 1), color("bg", 200))
        q.setPen(Qt.NoPen)
        q.setRenderHint(QPainter.Antialiasing)
        q.setBrush(color("danger") if self.clipped else color("field"))
        q.drawRoundedRect(QRectF(1, max(top - 7, 0), self.width() - 2, 4), 1.5, 1.5)


class Knob(QWidget):
    """Left to right. Drag up or down, double click for the middle."""

    edited = Signal(float, bool)
    pressed = Signal()

    def __init__(self):
        super().__init__()
        self.value, self._drag, self._hover = 0.0, None, False
        self.setFixedHeight(40)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setAccessibleName("Pan")
        self.setToolTip("Drag up or down to pan. Shift is finer, double click goes to the middle")

    @property
    def busy(self) -> bool:
        return self._drag is not None

    def sizeHint(self) -> QSize:
        return QSize(60, 40)

    def set_value(self, v: float) -> None:
        v = min(max(float(v), -1.0), 1.0)
        if abs(v - self.value) > 1e-4:
            self.value = v
            self.update()

    def text(self) -> str:
        n = round(abs(self.value) * 100)
        return "C" if n == 0 else f"{'L' if self.value < 0 else 'R'}{n}"

    def _commit(self, v: float, done: bool) -> None:
        v = min(max(v, -1.0), 1.0)
        self.value = 0.0 if abs(v) < 0.02 else round(v, 2)
        self.update()
        self.edited.emit(self.value, done)

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton:
            self._drag = (e.position().y() - e.position().x(), self.value)
            self.pressed.emit()
            self.update()

    def mouseMoveEvent(self, e) -> None:
        if self._drag is not None:
            at = e.position().y() - e.position().x()
            v = self._drag[1] + (self._drag[0] - at) / (600 if e.modifiers() & Qt.ShiftModifier else 110)
            self._drag = (at, min(max(v, -1.0), 1.0))
            self._commit(v, False)

    def mouseReleaseEvent(self, e) -> None:
        if e.button() == Qt.LeftButton and self._drag is not None:
            self._drag = None
            self._commit(self.value, True)

    def mouseDoubleClickEvent(self, _e) -> None:
        self._drag = None
        self.pressed.emit()
        self._commit(0.0, True)

    def keyPressEvent(self, e) -> None:
        step = {Qt.Key_Up: 0.05, Qt.Key_Right: 0.05, Qt.Key_Down: -0.05, Qt.Key_Left: -0.05}.get(e.key())
        if step:
            self.pressed.emit()
            self._commit(self.value + step, True)
        else:
            super().keyPressEvent(e)

    def enterEvent(self, _e) -> None:
        self._hover = True
        self.update()

    def leaveEvent(self, _e) -> None:
        self._hover = False
        self.update()

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        c, r = QPointF(self.width() / 2, 14.5), 11.0
        box = QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r)
        q.setPen(QPen(color("field"), 3, Qt.SolidLine, Qt.FlatCap))
        q.drawArc(box, int(-45 * 16), int(270 * 16))
        q.setPen(QPen(color("accent"), 3, Qt.SolidLine, Qt.FlatCap))
        q.drawArc(box, 90 * 16, int(-self.value * 135 * 16))
        q.setPen(Qt.NoPen)
        q.setBrush(color("line" if self._hover or self.busy else "raised"))
        q.drawEllipse(c, r - 3.5, r - 3.5)
        a = math.radians(self.value * 135 - 90)
        q.setPen(QPen(color("text"), 1.6, Qt.SolidLine, Qt.RoundCap))
        q.drawLine(c + QPointF(math.cos(a), math.sin(a)) * 2, c + QPointF(math.cos(a), math.sin(a)) * (r - 4))
        _small(q, 10)
        q.setPen(color("text_dim"))
        q.drawText(QRectF(0, 27, self.width(), 13), Qt.AlignCenter, self.text())
