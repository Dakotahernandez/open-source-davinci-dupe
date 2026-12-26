"""Number entry: drag to scrub, click to type (with simple maths), arrows and wheel to step."""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QCursor, QGuiApplication, QPainter, QPainterPath
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLineEdit, QSizePolicy, QWidget

from ..theme import RADIUS, color

FIELD_H = 24
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.Mod: operator.mod}
UNIT_TEXT = {"deg": "\u00b0", "%": "%"}


def calculate(text: str, current: float = 0.0) -> float | None:
    """The value of ``1920/2``, ``(3+4)*2``, ``+=10`` or ``*=1.5``. None when it is not a number."""
    s = text.strip().replace(",", ".").replace("\u2212", "-").replace("\u00d7", "*").replace("\u00f7", "/")
    m = re.match(r"^([-+*/])=(.+)$", s)
    if m:
        s = f"({current!r}){m[1]}({m[2]})"
    # A unit typed after the number is fine: "50 %", "12px", "-3 dB", "90°".
    s = re.sub(r"(?<=[\d.)])\s*(%|\u00b0|[a-zA-Z]+)\s*$", "", s)
    if not s or len(s) > 200:
        return None

    def ev(n) -> float:
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and (abs(b) > 64 or abs(a) > 1e6):
                raise ValueError
            return _OPS[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return -ev(n.operand) if isinstance(n.op, ast.USub) else ev(n.operand)
        raise ValueError

    try:
        v = ev(ast.parse(s.lstrip(), mode="eval").body)
        return float(v) if not isinstance(v, complex) and math.isfinite(v) else None
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, TypeError, RecursionError, MemoryError):
        return None


class _Editor(QLineEdit):
    """The text box shown while typing."""

    step = Signal(int, object)
    cancel = Signal()

    def keyPressEvent(self, e) -> None:
        if e.key() in (Qt.Key_Up, Qt.Key_Down):
            self.step.emit(1 if e.key() == Qt.Key_Up else -1, e.modifiers())
        elif e.key() == Qt.Key_Escape:
            self.cancel.emit()
        else:
            super().keyPressEvent(e)
            if e.key() in (Qt.Key_Return, Qt.Key_Enter):
                e.accept()  # a line edit passes it on, which would start typing again


class NumberField(QWidget):
    """A number in model units, shown as ``value * factor`` with a unit.

    ``edited(value, done)`` fires while dragging with done False, then once with done True.
    With mixed values a drag gives ``nudged(change, done)`` instead, so each target keeps its own.
    """

    edited = Signal(object, bool)
    nudged = Signal(object, bool)
    reset_requested = Signal()

    def __init__(self, value: float = 0.0, lo: float | None = None, hi: float | None = None, step: float = 1.0, unit: str = "",
                 decimals: int | None = None, factor: float = 1.0, integer: bool = False, soft: tuple[float, float] | None = None,
                 bar: bool = False, prefix: str = "", show: Callable[[float], str] | None = None,
                 read: Callable[[str], float | None] | None = None, log: bool = False, parent: QWidget | None = None):
        """``show`` and ``read`` replace the plain number text, for timecode and the like. With ``log`` a
        drag changes the value by a share of itself, which suits frequencies."""
        super().__init__(parent)
        self._show, self._read = show, read
        self.lo, self.hi = lo, hi  # typed values may go this far
        self.soft = soft or ((lo, hi) if lo is not None and hi is not None else None)  # dragging stops here
        self.step, self.unit, self.factor, self.integer, self.prefix = step or 1.0, unit, factor, integer, prefix
        if decimals is None:
            decimals = 0 if integer else max(0, min(3, math.ceil(-math.log10(abs(self.step * factor)) - 1e-9)))
        self.decimals = decimals
        self.log = log and self.soft is not None and self.soft[0] > 0
        self.bar = bar and self.soft is not None
        self._value, self._mixed, self._off = self._cast(value), False, False
        self._press: QPointF | None = None
        self._drag = False
        self._start, self._acc, self._last_x, self._delta = 0.0, 0.0, 0.0, 0.0
        self._hover = False
        self._edit: _Editor | None = None
        self._settle = QTimer(self)  # joins quick wheel turns and arrow presses into one undo step
        self._settle.setSingleShot(True)
        self._settle.setInterval(450)
        self._settle.timeout.connect(lambda: self.edited.emit(self._value, True))
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.SizeHorCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WA_OpaquePaintEvent, False)

    # ---- value
    def _cast(self, v: float):
        return int(round(v)) if self.integer else float(v)

    def value(self):
        return self._value

    def set_value(self, v) -> None:
        self.set_mixed(False)
        v = self._cast(v)
        if v != self._value:
            self._value = v
            self.update()

    def set_mixed(self, on: bool) -> None:
        if on != self._mixed:
            self._mixed = on
            self.update()

    @property
    def mixed(self) -> bool:
        return self._mixed

    @property
    def busy(self) -> bool:
        """True while the user drags or types, so nothing may overwrite the text."""
        return self._drag or self._edit is not None

    def clamp(self, v: float, soft: bool = False) -> float:
        lo, hi = self.lo, self.hi
        if soft and self.soft:
            # A typed value beyond the soft range does not jump back when dragging starts.
            lo, hi = min(self.soft[0], self._start), max(self.soft[1], self._start)
        if lo is not None:
            v = max(lo, v)
        if hi is not None:
            v = min(hi, v)
        return self._cast(v)

    def text(self, unit: bool = False) -> str:
        if self._mixed:
            return "Mixed"
        if self._show:
            return self._show(self._value)
        shown = self._value * self.factor
        s = f"{shown:.{self.decimals}f}"
        if float(s) == 0 and s.startswith("-"):
            s = s[1:]
        if unit and self.unit:
            s += self.unit_text()
        return s

    def unit_text(self) -> str:
        u = UNIT_TEXT.get(self.unit)
        return u if u else (f" {self.unit}" if self.unit else "")

    def _commit(self, v: float, done: bool) -> None:
        v = self.clamp(v)
        changed = v != self._value or self._mixed
        self._mixed = False
        self._value = v
        self.update()
        if changed or done:
            self.edited.emit(v, done)

    def step_by(self, n: int, mods=Qt.NoModifier) -> None:
        d = n * (max(self.step, abs(self._value) * 0.01) if self.log else self.step) * self._speed(mods)
        if self.integer:
            d = math.copysign(max(1, abs(round(d))), d)
        if self._mixed:
            self.nudged.emit(d, True)
        else:
            self._start = self._value
            self._commit(round(round((self._value + d) / self.step * 1e4) / 1e4 * self.step, 9), False)
            self._settle.start()

    @staticmethod
    def _speed(mods) -> float:
        return 0.1 if mods & Qt.ShiftModifier else 10.0 if mods & Qt.ControlModifier else 1.0

    # ---- mouse
    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.RightButton and self._drag:
            self._cancel_drag()
        elif e.button() == Qt.LeftButton:
            if self._settle.isActive():
                self._settle.stop()
                self.edited.emit(self._value, True)
            self.setFocus(Qt.MouseFocusReason)
            self._press = e.globalPosition()
            self._last_x = self._press.x()
            self._start, self._acc, self._delta = self._value, 0.0, 0.0
        else:
            e.ignore()

    def mouseMoveEvent(self, e) -> None:
        if self._press is None:
            return
        x = e.globalPosition().x()
        if not self._drag:
            if abs(x - self._press.x()) < 3:
                return
            self._drag = True
            self._last_x = x
            self.update()
            return
        self._acc += (x - self._last_x) * self._speed(e.modifiers())
        self._last_x = x
        self._wrap(e.globalPosition())
        self._scrub()

    def _wrap(self, pos: QPointF) -> None:
        """Carry the pointer to the other side of the screen at its edge, so a drag never runs out of room."""
        screen = QGuiApplication.screenAt(pos.toPoint())
        if screen is None or QGuiApplication.platformName() in ("offscreen", "wayland", "minimal"):
            return
        r = screen.geometry()
        x = pos.x()
        to = r.left() + 4 if x >= r.right() - 1 else r.right() - 4 if x <= r.left() + 1 else None
        if to is not None:
            QCursor.setPos(screen, int(to), int(pos.y()))
            self._last_x = to

    def _scrub(self) -> None:
        change = self._acc * self.step if not self.log else self._start * 1.01**self._acc - self._start
        if self._mixed or self._delta:
            if self.integer:
                change = round(change)
            if change != self._delta:
                self.nudged.emit(change - self._delta, False)
                self._delta = change
                self._mixed = True
            return
        v = self.clamp(self._start + change, soft=True)
        if not self.integer:
            v = round(v / (self.step * 0.1)) * (self.step * 0.1)
            v = self.clamp(round(v, 9), soft=True)
        if v != self._value:
            self._value = v
            self.update()
            self.edited.emit(v, False)

    def _cancel_drag(self) -> None:
        self._drag, self._press = False, None
        if self._delta:
            self.nudged.emit(-self._delta, True)
            self._delta = 0.0
        else:
            self._value = self._start
            self.edited.emit(self._start, True)
        self.update()

    def mouseReleaseEvent(self, e) -> None:
        if e.button() != Qt.LeftButton or self._press is None:
            return
        self._press = None
        if self._drag:
            self._drag = False
            if self._delta:
                self._delta = 0.0
                self.nudged.emit(0, True)
            else:
                self.edited.emit(self._value, True)
            self.update()
        else:
            self.begin_edit()

    def wheelEvent(self, e) -> None:
        if not self.hasFocus():
            e.ignore()  # let the panel scroll
            return
        d = e.angleDelta().y() or e.angleDelta().x()
        if d:
            self.step_by(1 if d > 0 else -1, e.modifiers())
        e.accept()

    def enterEvent(self, e) -> None:
        self._hover = True
        self.update()

    def leaveEvent(self, e) -> None:
        self._hover = False
        self.update()

    # ---- keyboard
    def keyPressEvent(self, e) -> None:
        k = e.key()
        if self._drag and k == Qt.Key_Escape:
            self._cancel_drag()
        elif k in (Qt.Key_Up, Qt.Key_Down):
            self.step_by(1 if k == Qt.Key_Up else -1, e.modifiers())
        elif k in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_F2):
            self.begin_edit()
        elif k in (Qt.Key_Backspace, Qt.Key_Delete):
            self.reset_requested.emit()
        elif e.text() and e.text() in "0123456789.-+(" and not e.modifiers() & (Qt.ControlModifier | Qt.AltModifier):
            self.begin_edit(e.text())
        else:
            super().keyPressEvent(e)

    def focusInEvent(self, e) -> None:
        super().focusInEvent(e)
        if e.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason) and self._edit is None:
            self.begin_edit()
        self.update()

    def focusOutEvent(self, e) -> None:
        super().focusOutEvent(e)
        self.update()

    def abandon(self) -> None:
        """Stop typing or dragging without an edit: the field is about to show something else."""
        self._press, self._drag, self._delta = None, False, 0.0
        self._settle.stop()
        self._end_edit(False)

    def begin_edit(self, text: str | None = None) -> None:
        if self._edit is not None or not self.isEnabled():
            return
        ed = self._edit = _Editor(self)
        ed.setFrame(False)
        ed.setStyleSheet("padding: 0 4px;")
        ed.setGeometry(self.rect())
        ed.setText(text if text is not None else ("" if self._mixed else self._plain_text()))
        if self._mixed:
            ed.setPlaceholderText("Mixed")
        ed.step.connect(self._edit_step)
        ed.cancel.connect(lambda: self._end_edit(False))
        ed.returnPressed.connect(lambda: self._end_edit(True, True))
        ed.editingFinished.connect(lambda: self._end_edit(True))
        ed.show()
        ed.setFocus(Qt.OtherFocusReason)
        if text is None:
            ed.selectAll()
        self.setFocusProxy(None)

    def _parse(self, text: str) -> float | None:
        """Typed text as a value in model units."""
        if self._read:
            v = self._read(text)
            if v is not None:
                return v
        v = calculate(text, self._value * self.factor)
        return None if v is None else v / self.factor

    def _plain_text(self) -> str:
        if self._show:
            return self._show(self._value)
        s = f"{self._value * self.factor:.{max(self.decimals, 3)}f}" if not self.integer else str(self._value)
        return s.rstrip("0").rstrip(".") or "0" if "." in s else s

    def _edit_step(self, n: int, mods) -> None:
        v = self._parse(self._edit.text())
        if v is not None:
            self._value = self.clamp(v)
        self._mixed = False
        self.step_by(n, mods)
        self._edit.setText(self._plain_text())
        self._edit.selectAll()

    def _end_edit(self, keep: bool, leave: bool = False) -> None:
        ed, self._edit = self._edit, None
        if ed is None:
            return
        text = ed.text()
        ed.blockSignals(True)
        had = ed.hasFocus()
        if had:
            self.setFocus(Qt.OtherFocusReason)  # before hiding it, or Qt moves the focus as if Tab was pressed
        ed.hide()
        ed.deleteLater()
        if leave:
            self.clearFocus()  # so that the space bar plays again
        if keep and text.strip() and (self._mixed or text != self._plain_text()):
            v = self._parse(text)
            if v is None:
                QApplication.beep()
            else:
                self._start = self._value
                self._commit(v, True)
        self.update()

    def resizeEvent(self, e) -> None:
        if self._edit:
            self._edit.setGeometry(self.rect())

    # ---- paint
    def sizeHint(self) -> QSize:
        return QSize(72, FIELD_H)

    def minimumSizeHint(self) -> QSize:
        return QSize(44, FIELD_H)

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(r, RADIUS, RADIUS)
        q.fillPath(path, color("field"))
        on = self.isEnabled()
        if self.bar and not self._mixed and on:
            lo, hi = self.soft
            zero = min(max(0.0, lo), hi) if lo < 0 < hi else lo
            a, b = sorted(r.left() + r.width() * (min(max(v, lo), hi) - lo) / ((hi - lo) or 1) for v in (zero, self._value))
            q.save()
            q.setClipPath(path)
            q.fillRect(QRectF(a, r.top(), b - a, r.height()), color("accent", 46))
            q.fillRect(QRectF((b if self._value >= zero else a) - 0.75, r.top(), 1.5, r.height()), color("accent", 170))
            q.restore()
        edge = "accent" if self._drag else "focus" if self.hasFocus() else "text_faint" if self._hover and on else "line"
        q.setPen(color(edge))
        q.drawPath(path)
        if self._edit:
            return
        inner = r.adjusted(7, 0, -7, 0)
        fm = q.fontMetrics()
        need = fm.horizontalAdvance(self.text())
        if inner.width() < need:
            inner = r.adjusted(3, 0, -3, 0)
        if self.prefix and fm.horizontalAdvance(self.prefix) + 5 + need <= inner.width():
            q.setPen(color("text_faint"))
            q.drawText(inner, Qt.AlignVCenter | Qt.AlignLeft, self.prefix)
            inner.setLeft(inner.left() + fm.horizontalAdvance(self.prefix) + 5)
        unit = "" if self._mixed else self.unit_text()
        num = self.text()
        if unit and fm.horizontalAdvance(num + unit) > inner.width():
            unit = ""
        if unit:
            q.setPen(color("text_faint"))
            q.drawText(inner, Qt.AlignVCenter | Qt.AlignRight, unit.strip())
            inner.setRight(inner.right() - fm.horizontalAdvance(unit))
        q.setPen(color("text_faint" if not on else "text_dim" if self._mixed else "text"))
        q.drawText(inner, Qt.AlignVCenter | Qt.AlignRight, fm.elidedText(num, Qt.ElideRight, int(inner.width()) + 1))


class SliderField(QWidget):
    """A track to drag along with a number beside it, for values with a clear range."""

    edited = Signal(object, bool)
    nudged = Signal(object, bool)
    reset_requested = Signal()

    def __init__(self, value: float = 0.0, lo: float = 0.0, hi: float = 1.0, step: float = 0.01, unit: str = "",
                 soft: tuple[float, float] | None = None, number_width: int = 68, parent: QWidget | None = None, **kw):
        super().__init__(parent)
        self.number = NumberField(value, lo, hi, step, unit, soft=soft, **kw)
        self.number.setFixedWidth(number_width)
        self._number_width = number_width
        self.groove = _Groove(self.number)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        lay.addWidget(self.groove, 1)
        lay.addWidget(self.number)
        self.number.edited.connect(self._on)
        self.number.nudged.connect(self.nudged)
        self.number.reset_requested.connect(self.reset_requested)

    def resizeEvent(self, e) -> None:
        """With little room the number stays and the track goes. It can still be dragged."""
        super().resizeEvent(e)
        wide = self.width() >= self._number_width + 48
        self.groove.setVisible(wide)
        self.number.setFixedWidth(self._number_width if wide else max(40, self.width()))

    def minimumSizeHint(self) -> QSize:
        return QSize(56, FIELD_H)

    def _on(self, v, done) -> None:
        self.groove.update()
        self.edited.emit(v, done)

    def value(self):
        return self.number.value()

    def set_value(self, v) -> None:
        self.number.set_value(v)
        self.groove.update()

    def abandon(self) -> None:
        self.groove.down = False
        self.number.abandon()

    def set_mixed(self, on: bool) -> None:
        self.number.set_mixed(on)
        self.groove.update()

    @property
    def busy(self) -> bool:
        return self.number.busy or self.groove.down


class _Groove(QWidget):
    def __init__(self, number: NumberField):
        super().__init__()
        self.n, self.down, self._hover = number, False, False
        self.setFixedHeight(FIELD_H)
        self.setCursor(Qt.PointingHandCursor)

    def _x(self, v: float) -> float:
        lo, hi = self.n.soft or (0.0, 1.0)
        if self.n.log:
            return 6 + (self.width() - 12) * math.log(min(max(v, lo), hi) / lo) / (math.log(hi / lo) or 1)
        return 6 + (self.width() - 12) * (min(max(v, lo), hi) - lo) / ((hi - lo) or 1)

    def _set(self, e) -> None:
        lo, hi = self.n.soft or (0.0, 1.0)
        t = min(max((e.position().x() - 6) / max(1, self.width() - 12), 0.0), 1.0)
        v = lo * (hi / lo) ** t if self.n.log else lo + (hi - lo) * t
        if lo < 0 < hi and abs(self._x(0) - e.position().x()) < 4:
            v = 0.0
        v = round(v / self.n.step) * self.n.step
        self.n._commit(round(v, 9), False)

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton:
            self.down = True
            self._set(e)

    def mouseMoveEvent(self, e) -> None:
        if self.down:
            self._set(e)

    def mouseReleaseEvent(self, e) -> None:
        if self.down and e.button() == Qt.LeftButton:
            self.down = False
            self.n.edited.emit(self.n.value(), True)
            self.update()

    def mouseDoubleClickEvent(self, e) -> None:
        self.n.reset_requested.emit()

    def enterEvent(self, e) -> None:
        self._hover = True
        self.update()

    def leaveEvent(self, e) -> None:
        self._hover = False
        self.update()

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        y, on = self.height() / 2, self.isEnabled()
        lo, hi = self.n.soft or (0.0, 1.0)
        q.setPen(Qt.NoPen)
        q.setBrush(color("line"))
        q.drawRoundedRect(QRectF(6, y - 1.5, self.width() - 12, 3), 1.5, 1.5)
        x0, x = self._x(0 if lo < 0 < hi else lo), self._x(self.n.value())
        if self.n.mixed:
            return
        q.setBrush(color("accent" if on else "text_faint"))
        q.drawRoundedRect(QRectF(min(x0, x), y - 1.5, abs(x - x0), 3), 1.5, 1.5)
        if lo < 0 < hi:
            q.setBrush(color("text_faint"))
            q.drawRect(QRectF(x0 - 0.5, y - 4, 1, 8))
        q.setBrush(color("focus" if self.down else "text" if on else "text_faint"))
        rad = 5.5 if self._hover or self.down else 5
        q.drawEllipse(QPointF(x, y), rad, rad)
