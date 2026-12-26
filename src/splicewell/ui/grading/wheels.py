"""Colour wheels and channel bars. A wheel's value is ``(red, green, blue, master)``."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QSizePolicy, QVBoxLayout, QWidget

from ..theme import color
from ..widgets import KeyNav, NumberField
from .target import GradeTarget

Value = tuple[float, float, float, float]
# Hues sit where a vectorscope shows them, so the puck and the scope trace move the same way.
ANGLES = tuple(math.radians(a) for a in (105, 225, 345))
CHANNEL_COLORS = ("#e06a5f", "#6fbf73", "#5f9be0", "#d9d6cf")
POWER = 1.7  # the puck moves the colour gently near the middle
FINE = 0.2


@dataclass(frozen=True, slots=True)
class WheelSpec:
    effect: str
    param: str
    label: str
    neutral: float  # 0 for wheels that add, 1 for wheels that multiply
    reach: float  # change of one channel with the puck at the rim
    dial: float  # change of the master for each pixel on the dial
    tip: str = ""

    @property
    def zero(self) -> Value:
        return (self.neutral,) * 4


def puck_from_value(v: Value, neutral: float, reach: float) -> tuple[float, float]:
    """Puck position in a unit circle, up is positive, for the colour part of a value."""
    d = [c - neutral for c in v[:3]]
    x = 2 / 3 * sum(c * math.cos(a) for c, a in zip(d, ANGLES, strict=True)) / reach
    y = 2 / 3 * sum(c * math.sin(a) for c, a in zip(d, ANGLES, strict=True)) / reach
    r = math.hypot(x, y)
    if r < 1e-9:
        return 0.0, 0.0
    k = min(1.0, r) ** (1 / POWER) / r
    return x * k, y * k


def value_from_puck(x: float, y: float, old: Value, neutral: float, reach: float) -> Value:
    """The value with its colour moved to the puck. The channels' average stays where it was."""
    r = math.hypot(x, y)
    k = (min(1.0, r) ** POWER / r) if r > 1e-9 else 0.0
    x, y = x * k * reach, y * k * reach
    mean = sum(old[:3]) / 3
    return (*(round(mean + x * math.cos(a) + y * math.sin(a), 5) for a in ANGLES), old[3])


def _disc(size: int, ratio: float) -> QPixmap:
    """The hue ring with its dark, softly tinted middle."""
    n = max(8, round(size * ratio))
    c = (n - 1) / 2
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    x, y = (x - c) / (n / 2), (c - y) / (n / 2)
    r, a = np.hypot(x, y), np.arctan2(y, x)
    rgb = np.stack([0.5 + 0.5 * np.cos(a - h) for h in ANGLES], -1)
    rgb /= rgb.max(-1, keepdims=True)
    px = 2 / n
    inner = 1 - max(5.0 * ratio, n * 0.035) * px
    ring = np.clip((r - inner) / px + 0.5, 0, 1)[..., None]
    field = np.array([0x17, 0x18, 0x1A], np.float32) / 255
    tint = field + (rgb * 0.62 - field) * (np.clip(r / inner, 0, 1) ** 2.2 * 0.34)[..., None]
    out = tint * (1 - ring) + (rgb * 0.70 + 0.06) * ring
    alpha = np.clip((1 - px - r) / px + 0.5, 0, 1)
    buf = np.dstack([out * alpha[..., None], alpha])
    data = np.ascontiguousarray(np.clip(buf * 255 + 0.5, 0, 255).astype(np.uint8))
    img = QImage(data.tobytes(), n, n, 4 * n, QImage.Format_RGBA8888_Premultiplied)
    pm = QPixmap.fromImage(img.copy())
    pm.setDevicePixelRatio(ratio)
    return pm


class _Control(QWidget):
    """Shared by the wheel, the dial and the bars: one value, drags that end, and arrow keys."""

    edited = Signal(object, bool)  # new value, done
    reset_requested = Signal(str)  # "all" "color" "master"

    def __init__(self, spec: WheelSpec, parent: QWidget | None = None):
        super().__init__(parent)
        self.spec = spec
        self.value: Value = spec.zero
        self._last: QPointF | None = None
        self._settle = QTimer(self, singleShot=True, interval=450)
        self._settle.timeout.connect(lambda: self.edited.emit(self.value, True))
        self.setFocusPolicy(Qt.StrongFocus)

    @property
    def busy(self) -> bool:
        return self._last is not None

    def set_value(self, v: Value) -> None:
        if v != self.value:
            self.value = v
            self.update()

    def _change(self, v: Value, done: bool = False) -> None:
        self.value = v
        self.update()
        self.edited.emit(v, done)

    def _finish(self) -> None:
        if self._last is not None:
            self._last = None
            self.edited.emit(self.value, True)
            self.update()

    def mouseReleaseEvent(self, e) -> None:
        if e.button() == Qt.LeftButton:
            self._finish()

    def focusInEvent(self, e) -> None:
        super().focusInEvent(e)
        self.update()

    def focusOutEvent(self, e) -> None:
        super().focusOutEvent(e)
        self.update()

    def event(self, e) -> bool:
        if e.type() == QEvent.ShortcutOverride and e.key() in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down, Qt.Key_Delete, Qt.Key_Backspace):
            e.accept()
            return True
        return super().event(e)

    def keyPressEvent(self, e) -> None:
        step = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, 1), Qt.Key_Down: (0, -1)}.get(e.key())
        if step:
            k = FINE if e.modifiers() & Qt.ShiftModifier else 1.0
            self._nudge(step[0] * k, step[1] * k)
            self._settle.start()
        elif e.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            self.reset_requested.emit("all")
        else:
            super().keyPressEvent(e)

    def _nudge(self, dx: float, dy: float) -> None:
        raise NotImplementedError


class Wheel(_Control):
    """The disc: drag anywhere on it to push the colour. Shift moves it finely."""

    def __init__(self, spec: WheelSpec, parent: QWidget | None = None):
        super().__init__(spec, parent)
        self.setMinimumSize(74, 74)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAccessibleName(f"{spec.label} colour")
        self.setToolTip(f"{spec.tip}\nDrag to push the colour, hold Shift for fine moves, double click to reset" if spec.tip else "")
        self._pm: QPixmap | None = None
        self._puck = (0.0, 0.0)

    def _circle(self) -> tuple[QPointF, float]:
        return QPointF(self.width() / 2, self.height() / 2), min(self.width(), self.height()) / 2 - 1

    def _reach(self) -> float:
        """Pixels from the middle to where the puck stops."""
        return self._circle()[1] * 0.86

    def mousePressEvent(self, e) -> None:
        c, r = self._circle()
        d = e.position() - c
        if e.button() == Qt.LeftButton and math.hypot(d.x(), d.y()) <= r:
            self._last = e.position()
            self._puck = puck_from_value(self.value, self.spec.neutral, self.spec.reach)
            self.setFocus()
            self.update()
        else:
            e.ignore()

    def mouseMoveEvent(self, e) -> None:
        if self._last is None:
            return
        d = e.position() - self._last
        self._last = e.position()
        k = (FINE if e.modifiers() & Qt.ShiftModifier else 1.0) / self._reach()
        self._move(self._puck[0] + d.x() * k, self._puck[1] - d.y() * k)

    def _move(self, x: float, y: float) -> None:
        r = math.hypot(x, y)
        if r > 1:
            x, y = x / r, y / r
        self._puck = (x, y)
        self._change(value_from_puck(x, y, self.value, self.spec.neutral, self.spec.reach))

    def _nudge(self, dx: float, dy: float) -> None:
        x, y = puck_from_value(self.value, self.spec.neutral, self.spec.reach)
        self._move(x + dx * 0.02, y + dy * 0.02)

    def mouseDoubleClickEvent(self, _e) -> None:
        self._last = None
        self.reset_requested.emit("color")

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        c, r = self._circle()
        ratio = self.devicePixelRatioF()
        size = round(r * 2)
        if self._pm is None or self._pm.width() != max(8, round(size * ratio)):
            self._pm = _disc(size, ratio)
        if not self.isEnabled():
            q.setOpacity(0.35)
        q.drawPixmap(QPointF(c.x() - size / 2, c.y() - size / 2), self._pm)
        q.setPen(QPen(color("text", 40), 1))
        q.drawLine(QPointF(c.x() - r * 0.8, c.y()), QPointF(c.x() + r * 0.8, c.y()))
        q.drawLine(QPointF(c.x(), c.y() - r * 0.8), QPointF(c.x(), c.y() + r * 0.8))
        if self.hasFocus():
            q.setPen(QPen(color("focus"), 1.2))
            q.setBrush(Qt.NoBrush)
            q.drawEllipse(c, r + 0.4, r + 0.4)
        x, y = self._puck if self.busy else puck_from_value(self.value, self.spec.neutral, self.spec.reach)
        p = QPointF(c.x() + x * self._reach(), c.y() - y * self._reach())
        if x or y:
            q.setPen(QPen(color("text", 110), 1.2))
            q.drawLine(c, p)
        q.setPen(QPen(color("bg"), 1))
        g = QRadialGradient(p - QPointF(1.5, 1.5), 7)
        g.setColorAt(0, color("#ffffff"))
        g.setColorAt(1, color("#b9b6ae"))
        q.setBrush(g)
        q.drawEllipse(p, 6 if self.busy else 5, 6 if self.busy else 5)


class Dial(_Control):
    """A strip that turns like a thumb wheel and moves all channels together."""

    def __init__(self, spec: WheelSpec, parent: QWidget | None = None):
        super().__init__(spec, parent)
        self.setFixedHeight(16)
        self.setMinimumWidth(60)
        self.setCursor(Qt.SizeHorCursor)
        self.setAccessibleName(f"{spec.label} master")
        self.setToolTip("Drag sideways to move all channels together, double click to reset")

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton:
            self._last = e.position()
            self.setFocus()
        else:
            e.ignore()

    def mouseMoveEvent(self, e) -> None:
        if self._last is not None:
            dx = e.position().x() - self._last.x()
            self._last = e.position()
            self._turn(dx * (FINE if e.modifiers() & Qt.ShiftModifier else 1.0))

    def _turn(self, px: float) -> None:
        self._change((*self.value[:3], round(self.value[3] + px * self.spec.dial, 5)))

    def _nudge(self, dx: float, dy: float) -> None:
        self._turn((dx or dy) * 2)

    def wheelEvent(self, e) -> None:
        if self.hasFocus():
            self._turn((3 if e.angleDelta().y() > 0 else -3) * (FINE if e.modifiers() & Qt.ShiftModifier else 1.0))
            self._settle.start()
            e.accept()
        else:
            e.ignore()

    def mouseDoubleClickEvent(self, _e) -> None:
        self._last = None
        self.reset_requested.emit("master")

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 1.5, -0.5, -1.5)
        path = QPainterPath()
        path.addRoundedRect(r, 6, 6)
        q.fillPath(path, color("field"))
        if not self.isEnabled():
            q.setOpacity(0.35)
        q.save()
        q.setClipPath(path)
        # Ridges around a drum: they crowd together and fade towards the ends.
        mid, half = r.center().x(), r.width() / 2
        turn = (self.value[3] - self.spec.neutral) / self.spec.dial / 9.0
        for i in range(-14, 15):
            a = (i + turn % 1.0) * 0.12
            if abs(a) < math.pi / 2:
                x = mid + half * math.sin(a) / math.sin(math.pi / 2)
                q.setPen(QPen(color("text", int(110 * math.cos(a) ** 1.5) + 8), 1))
                q.drawLine(QPointF(x, r.top() + 3), QPointF(x, r.bottom() - 3))
        q.restore()
        moved = abs(self.value[3] - self.spec.neutral) > 1e-6
        q.setPen(QPen(color("accent" if moved else "text_dim"), 1.6))
        q.drawLine(QPointF(mid, r.top() + 1), QPointF(mid, r.bottom() - 1))
        q.setPen(QPen(color("focus" if self.hasFocus() else "line"), 1))
        q.setBrush(Qt.NoBrush)
        q.drawPath(path)


class Bars(_Control):
    """Four upright sliders: red, green, blue and all of them."""

    NAMES = ("Red", "Green", "Blue", "All")
    SHOWN = (3, 0, 1, 2)  # left to right

    def __init__(self, spec: WheelSpec, parent: QWidget | None = None):
        super().__init__(spec, parent)
        self.setMinimumSize(74, 74)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAccessibleName(f"{spec.label} bars")
        self.setToolTip(f"{spec.tip}\nDrag a bar up or down, hold Shift for fine moves, double click to reset it")
        self._bar = 3

    def _slot(self, i: int) -> QRectF:
        gap = 8.0
        w = min(22.0, (self.width() - gap * 5) / 4)
        left = (self.width() - (w * 4 + gap * 3)) / 2
        return QRectF(left + self.SHOWN.index(i) * (w + gap), 4, w, self.height() - 8)

    def _at(self, x: float) -> int:
        return min(range(4), key=lambda i: abs(self._slot(i).center().x() - x))

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton:
            self._bar = self._at(e.position().x())
            self._last = e.position()
            self.setFocus()
            self.update()
        else:
            e.ignore()

    def mouseMoveEvent(self, e) -> None:
        if self._last is not None:
            dy = self._last.y() - e.position().y()
            self._last = e.position()
            self._shift(dy * (FINE if e.modifiers() & Qt.ShiftModifier else 1.0))

    def _shift(self, px: float) -> None:
        v = list(self.value)
        v[self._bar] = round(v[self._bar] + px * self.spec.reach * 2 / max(40, self.height()), 5)
        self._change(tuple(v))

    def _nudge(self, dx: float, dy: float) -> None:
        if dx:
            self._bar = self.SHOWN[(self.SHOWN.index(self._bar) + (1 if dx > 0 else -1)) % 4]
            self.update()
        else:
            self._shift(dy)

    def mouseDoubleClickEvent(self, e) -> None:
        self._last = None
        v = list(self.value)
        v[self._at(e.position().x())] = self.spec.neutral
        self._change(tuple(v), True)

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        if not self.isEnabled():
            q.setOpacity(0.35)
        for i in range(4):
            r = self._slot(i)
            path = QPainterPath()
            path.addRoundedRect(r, 4, 4)
            q.fillPath(path, color("field"))
            mid = r.center().y()
            t = max(-1.0, min(1.0, (self.value[i] - self.spec.neutral) / self.spec.reach))
            y = mid - t * (r.height() / 2 - 4)
            q.save()
            q.setClipPath(path)
            q.fillRect(QRectF(r.left(), min(y, mid), r.width(), abs(y - mid)), color(CHANNEL_COLORS[i], 120))
            q.fillRect(QRectF(r.left(), y - 1.5, r.width(), 3), color(CHANNEL_COLORS[i]))
            q.restore()
            q.setPen(QPen(color("text", 60), 1))
            q.drawLine(QPointF(r.left(), mid), QPointF(r.right(), mid))
            on = self.hasFocus() and i == self._bar
            q.setPen(QPen(color("focus" if on else "line"), 1.2 if on else 1))
            q.setBrush(Qt.NoBrush)
            q.drawPath(path)


def fitting_font(base: QFont, text: str, room: float) -> QFont:
    """The font at 11 pixels, or a little smaller when ``text`` would not fit in ``room``."""
    f = QFont(base)
    for px in (11, 10, 9):
        f.setPixelSize(px)
        if QFontMetricsF(f).horizontalAdvance(text) <= room:
            break
    return f


class Readout(NumberField):
    """One channel's number, small, with its colour underneath."""

    def __init__(self, tint: str, value: float, step: float):
        super().__init__(value, None, None, step, decimals=2)
        self.tint = tint
        f = self.font()
        f.setPixelSize(11)
        self.setFont(f)
        self.setFixedHeight(20)

    def sizeHint(self) -> QSize:
        return QSize(40, 20)

    def minimumSizeHint(self) -> QSize:
        return QSize(25, 20)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self.decimals = 3 if self.width() >= 38 else 2

    def begin_edit(self, text: str | None = None) -> None:
        super().begin_edit(text)
        if self._edit is not None:
            self._edit.setStyleSheet("padding: 0; font-size: 11px;")

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        q.setPen(Qt.NoPen)
        q.setBrush(color("field"))
        q.drawRoundedRect(r, 3, 3)
        q.setBrush(color(self.tint, 200 if self.isEnabled() else 60))
        q.drawRoundedRect(QRectF(r.left() + 4, r.bottom() - 1.5, r.width() - 8, 2), 1, 1)
        if self.hasFocus() or self._hover:
            q.setPen(QPen(color("focus" if self.hasFocus() else "text_faint"), 1))
            q.setBrush(Qt.NoBrush)
            q.drawRoundedRect(r, 3, 3)
        if self._edit is None:
            text = self.text()
            q.setFont(fitting_font(self.font(), text, self.width() - 2))
            q.setPen(color("text" if self.isEnabled() else "text_faint"))
            q.drawText(r.adjusted(0, -1, 0, -1), Qt.AlignCenter, text)


class WheelBox(QWidget):
    """One wheel with its name, key button, dial and numbers, joined to the grade."""

    copied: Value | None = None  # shared by all wheels, for copy and paste between them

    def __init__(self, target: GradeTarget, spec: WheelSpec, parent: QWidget | None = None):
        super().__init__(parent)
        self.target, self.spec = target, spec
        self.wheel, self.bars, self.dial = Wheel(spec), Bars(spec), Dial(spec)
        self.bars.hide()
        self.fields = [Readout(CHANNEL_COLORS[i], spec.neutral, 0.005) for i in range(4)]
        self.name = QLabel(spec.label)
        self.name.setProperty("role", "heading")
        self.name.setToolTip(spec.tip)
        self.keys = KeyNav()
        head = QHBoxLayout()
        head.setContentsMargins(2, 0, 0, 0)
        head.setSpacing(4)
        head.addWidget(self.name)
        head.addStretch(1)
        head.addWidget(self.keys)
        nums = QHBoxLayout()
        nums.setSpacing(2)
        nums.setContentsMargins(0, 0, 0, 0)
        for i in Bars.SHOWN:
            nums.addWidget(self.fields[i], 1)
            self.fields[i].setAccessibleName(f"{spec.label} {Bars.NAMES[i].lower()}")
            self.fields[i].edited.connect(lambda v, done, i=i: self._typed(i, v, done))
            self.fields[i].reset_requested.connect(lambda i=i: self._typed(i, spec.neutral, True))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 0, 4, 0)
        lay.setSpacing(4)
        lay.addLayout(head)
        lay.addWidget(self.wheel, 1)
        lay.addWidget(self.bars, 1)
        lay.addWidget(self.dial)
        lay.addLayout(nums)
        for c in (self.wheel, self.bars, self.dial):
            c.edited.connect(self._edited)
            c.reset_requested.connect(self.reset)
        self.keys.toggled.connect(lambda: target.toggle_key(spec.effect, [spec.param]))
        self.keys.go.connect(lambda step: target.go_to_key(spec.effect, [spec.param], step))
        self.refresh()

    def show_bars(self, on: bool) -> None:
        self.wheel.setVisible(not on)
        self.bars.setVisible(on)

    @property
    def value(self) -> Value:
        v = self.target.value(self.spec.effect, self.spec.param)
        return tuple(float(x) for x in v) if v is not None else self.spec.zero

    def _edited(self, v: Value, done: bool) -> None:
        key = f"grade.{self.spec.effect}.{self.spec.param}"
        self.target.set(self.spec.effect, {self.spec.param: v}, f"{self.spec.label} wheel", merge=key)
        if done:
            self.target.session.end_merge()
        self._show(v)

    def _typed(self, i: int, x: float, done: bool) -> None:
        v = list(self.value)
        v[i] = float(x)
        self._edited(tuple(v), done)

    def reset(self, part: str = "all") -> None:
        v, n = self.value, self.spec.neutral
        new = {"all": self.spec.zero, "color": (n, n, n, v[3]), "master": (*v[:3], n)}[part]
        if part == "all":
            self.target.reset(self.spec.effect, [self.spec.param], f"Reset {self.spec.label.lower()}")
        else:
            self._edited(new, True)

    def _show(self, v: Value) -> None:
        for c in (self.wheel, self.bars, self.dial):
            if not c.busy:
                c.set_value(v)
        for f, x in zip(self.fields, v, strict=True):
            if not f.busy:
                f.set_value(x)

    def refresh(self) -> None:
        t, s = self.target, self.spec
        self._show(self.value)
        frames, f = t.key_frames(s.effect, [s.param]), t.frame
        self.keys.set_state(bool(frames), t.has_key(s.effect, [s.param]), any(k < f for k in frames), any(k > f for k in frames))

    def contextMenuEvent(self, e) -> None:
        m, s, t = QMenu(self), self.spec, self.target
        m.addAction(f"Reset {s.label.lower()}", lambda: self.reset("all")).setEnabled(self.value != s.zero)
        m.addAction("Reset colour only", lambda: self.reset("color"))
        m.addAction("Reset master only", lambda: self.reset("master"))
        m.addSeparator()
        m.addAction("Copy values", self._copy)
        a = m.addAction("Paste values", self._paste)
        a.setEnabled(WheelBox.copied is not None)
        m.addSeparator()
        has = t.has_key(s.effect, [s.param])
        m.addAction("Remove key" if has else "Add key", lambda: t.toggle_key(s.effect, [s.param]))
        m.exec(e.globalPos())

    def _copy(self) -> None:
        WheelBox.copied = tuple(x - self.spec.neutral for x in self.value)

    def _paste(self) -> None:
        if WheelBox.copied is not None:
            self._edited(tuple(x + self.spec.neutral for x in WheelBox.copied), True)


PRIMARY = tuple(WheelSpec("color.primaries", *a) for a in (
    ("lift", "Lift", 0.0, 0.25, 0.001, "Moves the dark end and leaves white alone"),
    ("gamma", "Gamma", 1.0, 0.6, 0.003, "Bends the middle and leaves black and white alone"),
    ("gain", "Gain", 1.0, 0.6, 0.003, "Scales the picture and leaves black alone"),
    ("offset", "Offset", 0.0, 0.25, 0.001, "Adds the same amount everywhere"),
))
RANGES = tuple(WheelSpec("color.log_wheels", *a) for a in (
    ("shadow", "Shadow", 0.0, 0.25, 0.001, "Pushes only the dark tones"),
    ("midtone", "Midtone", 0.0, 0.25, 0.001, "Pushes only the middle tones"),
    ("highlight", "Highlight", 0.0, 0.25, 0.001, "Pushes only the bright tones"),
    ("offset", "Offset", 0.0, 0.25, 0.001, "Adds the same amount everywhere"),
))


class WheelRow(QWidget):
    """Wheels side by side."""

    def __init__(self, target: GradeTarget, specs: tuple[WheelSpec, ...], filter_: Callable[[WheelSpec], bool] | None = None):
        super().__init__()
        self.boxes = [WheelBox(target, s) for s in specs if filter_ is None or filter_(s)]
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        for b in self.boxes:
            lay.addWidget(b, 1)

    def show_bars(self, on: bool) -> None:
        for b in self.boxes:
            b.show_bars(on)

    def refresh(self) -> None:
        for b in self.boxes:
            b.refresh()
