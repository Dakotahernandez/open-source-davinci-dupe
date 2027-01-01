"""Small fields for one parameter of the current node, tied to the grade target."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QFont, QPainter, QPolygonF
from PySide6.QtWidgets import QGridLayout, QMenu, QWidget

from ..theme import color
from ..widgets import NumberField
from .target import GradeTarget


class ParamField(NumberField):
    """A number with its name inside the box, and a mark while it is animated.

    ``iid`` gives the effect instance to work on, for kinds a node can hold several of.
    """

    def __init__(self, target: GradeTarget, effect: str, pid: str, label: str = "", iid: Callable[[], str] | None = None,
                 factor: float = 1.0, unit: str | None = None, decimals: int | None = None, item: int = -1):
        d = target.definition(effect, pid)
        v = d.default if item < 0 else d.default[item]
        super().__init__(v, d.min, d.max, d.step, d.unit if unit is None else unit, decimals, factor, d.kind == "int")
        self.caption = label or d.label
        self.target, self.effect, self.pid, self.item = target, effect, pid, item
        self._iid = iid or (lambda: "")
        self._default = v
        self._places = self.decimals
        self._name = d.label
        self.anim, self.key_here = False, False
        self.setAccessibleName(label or d.label)
        self.setToolTip((d.tooltip + "\n" if d.tooltip else "") + "Drag to change, click to type, right click for keys and reset")
        self.edited.connect(self._write)
        self.reset_requested.connect(self.reset)

    def sizeHint(self) -> QSize:
        return QSize(100, 24)

    def minimumSizeHint(self) -> QSize:
        return QSize(60, 24)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        if self._places == 3:
            self.decimals = 2 if self.width() < 112 else 3

    def _write(self, v, done: bool) -> None:
        if self.item >= 0:
            old = list(self.target.value(self.effect, self.pid, self._iid()))
            old[self.item] = float(v)
            v = tuple(old)
        self.target.set(self.effect, {self.pid: v}, self._name, f"grade.{self.effect}.{self.pid}.{self._iid()}", self._iid())
        if done:
            self.target.session.end_merge()

    def reset(self) -> None:
        self.target.reset(self.effect, [self.pid], f"Reset {self._name.lower()}", self._iid())

    def refresh(self) -> None:
        t, iid = self.target, self._iid()
        v = t.value(self.effect, self.pid, iid)
        if v is not None and not self.busy:
            self.set_value(v if self.item < 0 else v[self.item])
        state = (t.animated(self.effect, [self.pid], iid), t.has_key(self.effect, [self.pid], iid))
        if state != (self.anim, self.key_here):
            self.anim, self.key_here = state
            self.update()

    def contextMenuEvent(self, e) -> None:
        t, iid, pids = self.target, self._iid(), [self.pid]
        m = QMenu(self)
        m.addAction("Reset", self.reset).setEnabled(t.differs(self.effect, pids, iid))
        d = t.definition(self.effect, self.pid)
        if d.animatable:
            m.addSeparator()
            m.addAction("Remove key" if t.has_key(self.effect, pids, iid) else "Add key", lambda: t.toggle_key(self.effect, pids, iid))
            if self.anim:
                m.addAction("Go to previous key", lambda: t.go_to_key(self.effect, pids, -1, iid))
                m.addAction("Go to next key", lambda: t.go_to_key(self.effect, pids, 1, iid))
        m.exec(e.globalPos())

    def paintEvent(self, e) -> None:
        super().paintEvent(e)
        if self._edit is not None:
            return
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        on = self.isEnabled()
        q.setPen(color("text_dim" if on else "text_faint"))
        room = self.width() - 15 - q.fontMetrics().horizontalAdvance(self.text(True))
        if q.fontMetrics().horizontalAdvance(self.caption) > room:
            f = QFont(self.font())
            f.setPixelSize(11)
            q.setFont(f)
        q.drawText(QRectF(7, 0, max(0, room), self.height()), Qt.AlignVCenter | Qt.AlignLeft,
                   q.fontMetrics().elidedText(self.caption, Qt.ElideRight, max(0, room)))
        if on and self.item < 0 and abs(self._value - self._default) > 1e-9:
            # How far the value is from where it started, along the bottom edge.
            lo, hi = self.soft
            x0, x1 = (4 + (self.width() - 8) * (min(max(v, lo), hi) - lo) / ((hi - lo) or 1) for v in (self._default, self._value))
            q.setPen(Qt.NoPen)
            q.setBrush(color("accent"))
            q.drawRoundedRect(QRectF(min(x0, x1), self.height() - 3, max(2.0, abs(x1 - x0)), 2), 1, 1)
        if self.anim:
            c = QPointF(self.width() - 5.5, 5.5)
            q.setPen(color("accent"))
            q.setBrush(color("accent") if self.key_here else Qt.NoBrush)
            q.drawPolygon(QPolygonF([c + QPointF(0, -3), c + QPointF(3, 0), c + QPointF(0, 3), c + QPointF(-3, 0)]))


class FieldGrid(QWidget):
    """Param fields in rows of equal width. ``items`` are (param id, short label)."""

    def __init__(self, target: GradeTarget, effect: str, items: Sequence[tuple[str, str]], columns: int,
                 iid: Callable[[], str] | None = None, **kw):
        super().__init__()
        lay = QGridLayout(self)
        lay.setContentsMargins(4, 0, 4, 0)
        lay.setHorizontalSpacing(6)
        lay.setVerticalSpacing(4)
        self.fields: dict[str, ParamField] = {}
        for i, (pid, label) in enumerate(items):
            if target.definition(effect, pid) is None:
                continue
            f = self.fields[pid] = ParamField(target, effect, pid, label, iid, **kw)
            lay.addWidget(f, i // columns, i % columns)
        for c in range(columns):
            lay.setColumnStretch(c, 1)

    def refresh(self) -> None:
        for f in self.fields.values():
            f.refresh()
