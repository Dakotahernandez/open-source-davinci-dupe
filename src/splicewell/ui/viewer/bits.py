"""Small controls both viewers use: tool buttons, the timecode box and sound meters."""

from __future__ import annotations

import math

from PySide6.QtCore import QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QFontDatabase, QLinearGradient, QPainter
from PySide6.QtWidgets import QLineEdit, QSizePolicy, QToolButton, QWidget

from ...model.timecode import format_tc, parse_tc
from .. import theme
from ..icons import icon
from . import glyphs  # noqa: F401  (adds the icons)


def tool(name: str, tip: str, fn=None, checkable: bool = False, action=None) -> QToolButton:
    """A small icon button. It never takes the keyboard, so Space goes on playing."""
    b = QToolButton()
    b.setIcon(icon(name))
    b.setIconSize(QSize(18, 18))
    b.setFocusPolicy(Qt.NoFocus)
    b.setCheckable(checkable)
    b.setAutoRaise(True)
    b.setAccessibleName(tip)

    def tooltip() -> None:
        key = action.shortcut().toString() if action is not None else ""
        b.setToolTip(f"{tip} ({key})" if key else tip)

    tooltip()
    if action is not None:
        action.changed.connect(tooltip)
    if fn is not None:
        b.clicked.connect(lambda _=False: fn())
    return b


class TimecodeBox(QLineEdit):
    """Shows a position, and takes a typed one: a timecode, digits only, or +/- an amount."""

    entered = Signal(int)  # frame counted from 0

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.fps, self.drop, self.base, self.frame = 24, False, 0, 0
        f = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        f.setPixelSize(13)
        self.setFont(f)
        self.setStyleSheet("font-size: 13px;")
        self.setAlignment(Qt.AlignCenter)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setToolTip("Type a timecode and press Enter. +12 or -1:00 moves by that much.")
        self.setAccessibleName("Timecode")
        self.setFixedWidth(self.fontMetrics().horizontalAdvance("00:00:00:00") + 26)
        self.returnPressed.connect(self._go)

    def setup(self, fps, drop: bool, start: str) -> None:
        self.fps, self.drop = fps, drop
        try:
            self.base = parse_tc(start, fps, drop)
        except ValueError:
            self.base = 0
        self.show_frame(self.frame)

    def show_frame(self, frame: int) -> None:
        self.frame = frame
        if not (self.hasFocus() and self.isModified()):
            self.setText(format_tc(self.base + frame, self.fps, self.drop))

    def _go(self) -> None:
        text = self.text().strip()
        try:
            n = parse_tc(text, self.fps, self.drop)
        except ValueError:
            self.selectAll()
            return
        if text[:1] in "+-" and text:
            frame = self.frame + n
        else:
            # "10:00" on a timeline that starts at one hour means ten seconds in.
            frame = n - self.base if n >= self.base else n
        self.setModified(False)
        self.clearFocus()
        self.entered.emit(max(0, frame))
        self.show_frame(self.frame)

    def focusInEvent(self, e) -> None:
        super().focusInEvent(e)
        QTimer.singleShot(0, self.selectAll)

    def focusOutEvent(self, e) -> None:
        super().focusOutEvent(e)
        self.setModified(False)
        self.show_frame(self.frame)

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key_Escape:
            self.setModified(False)
            self.clearFocus()
            return
        super().keyPressEvent(e)


class Meters(QWidget):
    """Two bars for the sound of the mix, beside the picture."""

    FLOOR = -60.0

    def __init__(self, read, parent: QWidget | None = None):
        """``read`` gives (peak left, peak right) as linear values, or None."""
        super().__init__(parent)
        self.read = read
        self.level = [self.FLOOR, self.FLOOR]
        self.hold = [self.FLOOR, self.FLOOR]
        self._age = [0, 0]
        self.setFixedWidth(20)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        self.setToolTip("Sound level of the mix, in dB below full scale")
        self._timer = QTimer(self, interval=40)
        self._timer.timeout.connect(self._tick)

    def run(self, on: bool) -> None:
        if on:
            self._timer.start()

    def _tick(self) -> None:
        v = self.read()
        moving = False
        for i in (0, 1):
            db = 20 * math.log10(max(v[i], 1e-6)) if v else self.FLOOR
            now = max(db, self.level[i] - 1.2, self.FLOOR)
            moving |= now > self.FLOOR
            self.level[i] = now
            self._age[i] += 1
            if now >= self.hold[i] or self._age[i] > 30:
                self.hold[i], self._age[i] = now, 0
        self.update()
        if not v and not moving:
            self._timer.stop()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        r = QRectF(self.rect()).adjusted(2, 6, -2, -6)
        w = (r.width() - 2) / 2
        g = QLinearGradient(0, r.bottom(), 0, r.top())
        g.setColorAt(0, theme.color("ok"))
        g.setColorAt(1 - 12 / 60, theme.color("ok"))
        g.setColorAt(1 - 11 / 60, theme.color("accent"))
        g.setColorAt(1 - 3 / 60, theme.color("accent"))
        g.setColorAt(1 - 2.9 / 60, theme.color("danger"))
        g.setColorAt(1, theme.color("danger"))
        for i in (0, 1):
            x = r.x() + i * (w + 2)
            p.fillRect(QRectF(x, r.y(), w, r.height()), theme.color("field"))
            h = r.height() * (min(self.level[i], 0.0) - self.FLOOR) / -self.FLOOR
            p.fillRect(QRectF(x, r.bottom() - h, w, h), g)
            if self.hold[i] > self.FLOOR:
                y = r.bottom() - r.height() * (min(self.hold[i], 0.0) - self.FLOOR) / -self.FLOOR
                p.fillRect(QRectF(x, y, w, 1.5), theme.color("danger" if self.hold[i] >= 0 else "text"))
        p.setPen(theme.color("line"))
        for db in (-6, -12, -24, -48):
            y = r.bottom() - r.height() * (db - self.FLOOR) / -self.FLOOR
            p.drawLine(int(r.left()), int(y), int(r.right()), int(y))
        p.end()
