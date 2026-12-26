"""Parameter rows: label, field, reset and keyframe buttons, kept in step with the project.

Use :class:`ParamRow` for one parameter you read and write yourself, or :class:`EffectEditor` for
every parameter of an effect. Rows follow the playhead and undo without help.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import count
from typing import Any

from PySide6.QtCore import QPointF, QSize, Qt, Signal
from PySide6.QtGui import QIcon, QPainter, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from ...effects.registry import EffectDef, ParamDef
from ...effects.registry import get as get_effect
from ...model.params import Animated, evaluate, remove_key, set_key, set_value
from ..icons import icon, pixmap
from ..theme import color
from . import glyphs  # noqa: F401
from .binding import Binding, CallBinding, PathBinding, sync_for
from .color import ColorField
from .fields import (
    BoolField,
    ChoiceField,
    CurveField,
    FileField,
    FontField,
    PointField,
    TextField,
    WheelField,
)
from .number import FIELD_H, NumberField, SliderField
from .paths import find_owner, get_path

LABEL_W = 104
KEYABLE = ("float", "int", "color", "wheel", "point")  # kinds with values in between
_serial = count()


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(a - b) < 1e-9
        except TypeError:
            return False
    return a == b


def display_factor(d: ParamDef) -> float:
    """100 for a 0..1 amount that is shown as a percentage."""
    return 100.0 if d.unit == "%" and d.kind in ("float", "point") and d.step <= 0.05 else 1.0


def make_field(d: ParamDef, soft: tuple[float, float] | None = None, slider: bool | None = None) -> QWidget:
    """The field for a ParamDef. ``soft`` is the range a drag or slider covers inside min..max."""
    k = d.kind
    if k in ("float", "int"):
        lo, hi = soft or (d.min, d.max)
        log = d.unit == "Hz" and lo > 0 and hi / lo >= 50
        if slider is None and log:
            slider = True
        if slider is None:  # a slider helps when the whole range fits a hand movement
            slider = (hi - lo) / (d.step or 1) <= 2000 and hi - lo < 5000
        kw = dict(unit=d.unit, integer=k == "int", factor=display_factor(d), soft=soft, log=log)
        step = d.step if k == "float" else max(1, round(d.step))
        return SliderField(d.default, d.min, d.max, step, **kw) if slider else NumberField(d.default, d.min, d.max, step, **kw)
    if k == "bool":
        return BoolField(d.default)
    if k == "choice":
        return ChoiceField(d.choices, d.default)
    if k == "color":
        return ColorField(d.default, alpha=len(d.default) > 3)
    if k == "wheel":
        return WheelField(d.default, d.min, d.max, d.step)
    if k == "point":
        return PointField(d.default, d.min, d.max, d.step, d.unit, factor=display_factor(d))
    if k == "text":
        return TextField(d.default, lines=3)
    if k == "file":
        return FileField(d.default, title=d.label)
    if k == "font":
        return FontField(d.default)
    if k == "curve":
        return CurveField(d.default)
    raise ValueError(f"no field for a {k} param")


class KeyNav(QWidget):
    """Previous key, the key diamond, next key. The arrows appear once the parameter is animated."""

    toggled = Signal()
    go = Signal(int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedSize(46, FIELD_H)
        self.setMouseTracking(True)
        self.animated = self.here = self.has_prev = self.has_next = False
        self._over = -1

    def set_state(self, animated: bool, here: bool, prev: bool, next_: bool) -> None:
        s = (animated, here, prev, next_)
        if s != (self.animated, self.here, self.has_prev, self.has_next):
            self.animated, self.here, self.has_prev, self.has_next = s
            self.update()

    def _part(self, pos) -> int:
        return 0 if pos.x() < 14 else 2 if pos.x() >= self.width() - 14 else 1

    def mouseMoveEvent(self, e) -> None:
        p = self._part(e.position())
        if p != self._over:
            self._over = p
            self.setToolTip(("Previous keyframe", "Remove this keyframe" if self.here else "Add a keyframe here", "Next keyframe")[p]
                            if p == 1 or self.animated else "")
            self.update()

    def leaveEvent(self, _e) -> None:
        self._over = -1
        self.update()

    def mousePressEvent(self, e) -> None:
        if e.button() != Qt.LeftButton:
            e.ignore()
            return
        p = self._part(e.position())
        if p == 1:
            self.toggled.emit()
        elif (p == 0 and self.has_prev) or (p == 2 and self.has_next):
            self.go.emit(p - 1)

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        cy, on = self.height() / 2, self.isEnabled()
        if self.animated:
            q.setPen(Qt.NoPen)
            for part, x, s, live in ((0, 7, -1, self.has_prev), (2, self.width() - 7, 1, self.has_next)):
                c = color("text" if self._over == part and live else "text_dim" if live else "line")
                q.setBrush(c)
                q.drawPolygon(QPolygonF([QPointF(x - 2 * s, cy - 3.5), QPointF(x + 2.5 * s, cy), QPointF(x - 2 * s, cy + 3.5)]))
        c = QPointF(self.width() / 2, cy)
        r = 5.0
        poly = QPolygonF([c + QPointF(0, -r), c + QPointF(r, 0), c + QPointF(0, r), c + QPointF(-r, 0)])
        line = "accent" if self.animated else "text_dim" if self._over == 1 and on else "text_faint"
        q.setPen(color(line))
        q.setBrush(color("accent") if self.here else color("field") if self.animated else Qt.NoBrush)
        q.drawPolygon(poly)


def label_width(row_width: int) -> int:
    """Labels give up some room in a narrow panel. Every row of the same width gets the same answer."""
    return min(LABEL_W, max(72, round(row_width * 0.32)))


class _Label(QLabel):
    double_clicked = Signal()

    def __init__(self, text: str):
        super().__init__(text)
        self.full = text
        self.setFixedWidth(LABEL_W)
        self.setProperty("role", "dim")

    def resizeEvent(self, e) -> None:
        super().setText(self.fontMetrics().elidedText(self.full, Qt.ElideRight, self.width()))

    def mouseDoubleClickEvent(self, _e) -> None:
        self.double_clicked.emit()


class RowBase(QWidget):
    """A label, some fields bound to params, a reset button and one keyframe control for them all."""

    changed = Signal()

    def __init__(self, session, label: str, parts: Sequence[tuple[ParamDef, Binding]], keyable: bool = True, tooltip: str = "",
                 parent: QWidget | None = None, soft: tuple[float, float] | None = None, slider: bool | None = None,
                 make: Callable[[ParamDef], QWidget] | None = None, resettable: bool = True):
        """``make`` builds the field when the one for the param's kind does not fit. A name or a length
        has no default worth going back to: pass ``resettable=False``."""
        super().__init__(parent)
        self._make, self._resettable = make, resettable
        self.session, self.parts = session, list(parts)
        self.label_text = label
        self.keyable = keyable and all(d.animatable and d.kind in KEYABLE for d, _b in parts)
        for _d, b in self.parts:
            if isinstance(b, PathBinding) and not b.label:
                b.label = label
        self._merge = ""
        self._animated = False
        self._shown: Any = None
        lay = self.lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.label = _Label(label)
        tip = "\n".join(t for t in (label if len(label) > 14 else "", tooltip, "Double-click to reset" if resettable else "") if t)
        self.label.setToolTip(tip)
        lay.addWidget(self.label)
        self.fields: list[QWidget] = []
        self._build(soft, slider)
        self.reset_button = QToolButton()
        self.reset_button.setIcon(icon("reset", 14))
        self.reset_button.setIconSize(QSize(14, 14))
        self.reset_button.setFixedSize(20, 20)
        self.reset_button.setStyleSheet("padding: 0;")
        self.reset_button.setToolTip("Reset")
        self.reset_button.setFocusPolicy(Qt.NoFocus)
        p = self.reset_button.sizePolicy()
        p.setRetainSizeWhenHidden(True)
        self.reset_button.setSizePolicy(p)
        self.reset_button.setVisible(False)
        lay.addWidget(self.reset_button)
        self.keys = KeyNav()
        lay.addWidget(self.keys)
        if not self.keyable:
            self.keys.setVisible(False)
            p = self.keys.sizePolicy()
            p.setRetainSizeWhenHidden(True)
            self.keys.setSizePolicy(p)
        for w in (self.label, self.reset_button, self.keys):
            lay.setAlignment(w, Qt.AlignTop if self._tall() else Qt.AlignVCenter)
        self.label.setFixedHeight(FIELD_H)
        if self._tall():
            self.reset_button.setFixedHeight(FIELD_H)
        self.label.double_clicked.connect(self.reset)
        self.reset_button.clicked.connect(self.reset)
        self.keys.toggled.connect(self.toggle_key)
        self.keys.go.connect(self.go_key)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        sync_for(session).add(self)
        self.refresh()

    def _tall(self) -> bool:
        return any(d.kind in ("text", "curve", "wheel") for d, _b in self.parts)

    def _build(self, soft, slider) -> None:
        for i, (d, _b) in enumerate(self.parts):
            f = self._make(d) if self._make else make_field(d, soft, slider)
            self._attach(i, f)
            self._add_field(f)

    def _add_field(self, f: QWidget) -> None:
        if isinstance(f, BoolField):
            self.lay.addWidget(f)
            self.lay.addStretch(1)
        else:
            self.lay.addWidget(f, 1)

    def _attach(self, i: int, f: QWidget) -> None:
        self.fields.append(f)
        f.edited.connect(lambda v, done, i=i: self._edited(i, v, done))
        if hasattr(f, "nudged"):
            f.nudged.connect(lambda v, done, i=i: self._nudged(i, v, done))
        if hasattr(f, "reset_requested"):
            f.reset_requested.connect(self.reset)

    # ---- editing
    def _write(self, targets: Sequence[int], fn: Callable[[int, Any, float], Any], label: str, done: bool) -> None:
        """Change parts ``targets`` as one undo step. Drags share a merge key until ``done``."""
        if not self._merge:
            self._merge = f"param-{next(_serial)}"
        for i in targets:
            d, b = self.parts[i]
            b.edit(label, lambda p, f, i=i: fn(i, p, f), self._merge)
        if done:
            self._merge = ""
            self.session.end_merge()
        self.changed.emit()

    def _name(self) -> str:
        return f"Change {self.label_text.lower()}"

    def _edited(self, i: int, value: Any, done: bool) -> None:
        self._write([i], lambda _i, p, f: set_value(p, f, value), self._name(), done)

    def _nudged(self, i: int, change: Any, done: bool) -> None:
        d = self.parts[i][0]

        def add(_i, p, f):
            v = evaluate(p, f)
            if isinstance(v, tuple):
                new = tuple(a + b for a, b in zip(v, change, strict=False))
            else:
                new = min(max(v + change, d.min), d.max)
                new = int(round(new)) if d.kind == "int" else new
            return set_value(p, f, new)

        self._write([i], add, self._name(), done)

    def reset(self) -> None:
        if not self._resettable:
            return
        self._write(range(len(self.parts)), lambda i, _p, _f: self.parts[i][0].default, f"Reset {self.label_text.lower()}", True)
        self.refresh()

    def clear_keys(self) -> None:
        self._write(range(len(self.parts)), lambda _i, p, f: evaluate(p, f), f"Remove {self.label_text.lower()} keyframes", True)

    # ---- keyframes
    def toggle_key(self) -> None:
        self.refresh()  # the state on screen may be a moment behind the playhead
        here = self.keys.here

        def go(_i, p, f):
            if here:
                return remove_key(p, f)
            return set_key(p, f, evaluate(p, f))

        self._write(range(len(self.parts)), go, "Remove keyframe" if here else "Add keyframe", True)
        self.refresh()

    def go_key(self, direction: int) -> None:
        best = None
        for _d, b in self.parts:
            for p, f in b.items():
                for k in p.keys if isinstance(p, Animated) else ():
                    d = k.frame - f
                    if d * direction > 0.01 and (best is None or abs(d) < abs(best)):
                        best = d
        if best is not None:
            self.parts[0][1].go_to(best)

    def abandon(self) -> None:
        """The selection changed: what was being typed or dragged belonged to the clips before."""
        self._merge = ""
        for f in self.fields:
            if getattr(f, "busy", False) and hasattr(f, "abandon"):
                f.abandon()

    # ---- showing
    def refresh(self, playhead_only: bool = False) -> None:
        if playhead_only and not self._animated:
            return
        state, anim, here, prev, nxt, differs = [], False, True, False, False, False
        for d, b in self.parts:
            items = b.items()
            vals = []
            for p, f in items:
                v = evaluate(p, f)
                vals.append(v)
                if isinstance(p, Animated):
                    anim = differs = True
                    frames = [k.frame for k in p.keys]
                    here &= any(abs(x - f) < 0.01 for x in frames)
                    prev |= bool(frames) and frames[0] < f - 0.01
                    nxt |= bool(frames) and frames[-1] > f + 0.01
                else:
                    here = False
                    differs |= not _same(v, d.default)
            mixed = any(not _same(v, vals[0]) for v in vals[1:])
            state.append((bool(vals), mixed, vals[0] if vals else None))
        self._animated = anim
        self.keys.set_state(anim, anim and here, prev, nxt)
        locked = any(b.locked() for _d, b in self.parts)
        on = all(s[0] for s in state) and not locked
        full = (state, differs, on)
        if full == self._shown and not any(getattr(f, "busy", False) for f in self.fields):
            # Compared with what the project holds, not with the field, which may show a refused edit.
            if all(m or _same(f.value(), v) for f, (_h, m, v) in zip(self.fields, state, strict=False)):
                return
        self._shown = full
        if self.isEnabled() != on:
            self.setEnabled(on)
        self.reset_button.setVisible(differs and on and self._resettable)
        self._show(state)

    def _show(self, state) -> None:
        for f, (has, mixed, v) in zip(self.fields, state, strict=False):
            if getattr(f, "busy", False) or not has:
                continue
            if mixed:
                f.set_mixed(True)
            else:
                if isinstance(f, (NumberField, SliderField, PointField, WheelField, BoolField, ColorField, CurveField)):
                    f.set_mixed(False)
                f.set_value(v)

    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.refresh()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self.label.setFixedWidth(label_width(self.width()))

    def contextMenuEvent(self, e) -> None:
        m = QMenu(self)
        if self._resettable:
            m.addAction("Reset", self.reset)
            m.addSeparator()
        if self.keyable:
            m.addAction("Remove this keyframe" if self.keys.here else "Add a keyframe here", self.toggle_key)
            m.addAction("Remove all keyframes", self.clear_keys).setEnabled(self.keys.animated)
        if m.actions():
            m.exec(e.globalPos())
        m.deleteLater()


class ParamRow(RowBase):
    """One parameter. ``get() -> Param`` reads it raw, ``set_(param, merge)`` writes it back.

    ``set_`` should pass ``merge`` on to ``session.apply`` so that a drag is one undo step. A
    ``set_`` with one argument works too. ``frame()`` gives the frame its keys count from; it
    defaults to the playhead inside the current clip. ``get`` may be a Binding instead.
    """

    def __init__(self, session, param_def: ParamDef, get: Callable[[], Any] | Binding, set_: Callable[..., Any] | None = None,
                 keyable: bool = True, frame: Callable[[], float] | None = None, parent: QWidget | None = None, **kw):
        b = get if isinstance(get, Binding) else CallBinding(session, get, set_, frame)
        super().__init__(session, param_def.label, [(param_def, b)], keyable, param_def.tooltip, parent, **kw)

    @property
    def field(self) -> QWidget:
        return self.fields[0]


class PairRow(RowBase):
    """Two numbers with one keyframe button, such as a position. ``linkable`` adds a lock that keeps their ratio."""

    def __init__(self, session, label: str, parts: Sequence[tuple[ParamDef, Binding]], prefixes=("X", "Y"), linkable: bool = False,
                 keyable: bool = True, tooltip: str = "", parent: QWidget | None = None, resettable: bool = True):
        self.prefixes, self.link = prefixes, None
        self._linkable = linkable
        super().__init__(session, label, parts, keyable, tooltip, parent, resettable=resettable)
        if self.link is not None:
            self.link.setChecked(all(_same(self.fields[0].value(), f.value()) for f in self.fields))

    def _build(self, soft, slider) -> None:
        for i, (d, _b) in enumerate(self.parts):
            f = NumberField(d.default, d.min, d.max, d.step, d.unit, factor=display_factor(d), prefix=self.prefixes[i], integer=d.kind == "int")
            self._attach(i, f)
            self.lay.addWidget(f, 1)
            if i == 0 and self._linkable:
                b = self.link = QToolButton(checkable=True)
                b.setIconSize(QSize(14, 14))
                b.setFixedSize(16, 20)
                b.setStyleSheet("QToolButton, QToolButton:checked { padding: 0; background: transparent; border-color: transparent; }")
                b.toggled.connect(lambda on, b=b: b.setIcon(QIcon(pixmap("link" if on else "unlink", 14, color("accent" if on else "text_faint").name()))))
                b.setToolTip("Keep the proportions")
                b.setFocusPolicy(Qt.NoFocus)
                b.setChecked(True)
                self.lay.addWidget(b)

    def _edited(self, i, value, done) -> None:
        if self.link is None or not self.link.isChecked():
            super()._edited(i, value, done)
            return
        items = self.parts[i][1].items()
        old = evaluate(*items[0]) if items else 0.0
        ratio = value / old if old else None
        d = self.parts[1 - i][0]

        def go(j, p, f):
            if j == i:
                return set_value(p, f, value)
            v = value if ratio is None else evaluate(p, f) * ratio
            return set_value(p, f, min(max(v, d.min), d.max))

        self._write((i, 1 - i), go, self._name(), done)

    def _nudged(self, i, change, done) -> None:
        super()._nudged(i, change, done and not (self.link and self.link.isChecked()))
        if self.link is not None and self.link.isChecked():
            super()._nudged(1 - i, change, done)


class EffectEditor(QWidget):
    """Every parameter of one effect, title, generator or transition, in groups.

    ``path`` leads to the effect from its owner: ``("effects", effect id)``, ``("generator",)``,
    ``("grade", node id, "effects", effect id)``, or ``()`` for a transition. ``clip_id`` may be a
    clip, transition or track id, "" for the timeline, or a function giving several ids.
    """

    changed = Signal()

    def __init__(self, session, clip_id: str | Callable[[], Sequence[str]], path: tuple = (), parent: QWidget | None = None,
                 skip: Sequence[str] = ()):
        super().__init__(parent)
        self.session, self.path, self._skip = session, tuple(path), tuple(skip)
        self._ids = clip_id if callable(clip_id) else (lambda: (clip_id,))
        self.rows: dict[str, ParamRow] = {}
        self._type: str | None = None
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(4)
        sync_for(session).add(self)
        self.refresh()

    def effect(self):
        ids = tuple(self._ids())
        _t, owner = find_owner(self.session.timeline, ids[0]) if ids else (None, None)
        return get_path(owner, self.path) if owner is not None else None

    def definition(self) -> EffectDef | None:
        e = self.effect()
        return get_effect(e.type) if e is not None else None

    def refresh(self, playhead_only: bool = False) -> None:
        if playhead_only:
            return
        e = self.effect()
        t = e.type if e is not None else ""
        if t != self._type:
            self._type = t
            self._rebuild(get_effect(t) if t else None)

    def _rebuild(self, d: EffectDef | None) -> None:
        self.rows.clear()
        while self._lay.count():
            w = self._lay.takeAt(0).widget()
            if w:
                w.hide()
                w.deleteLater()
        if d is None:
            if self._type:
                self._note(f"This effect is not available here ({self._type}). It is kept in the project.")
            return
        group = ""
        for p in d.params:
            if p.kind == "data" or p.id in self._skip:
                continue
            if p.group != group:
                group = p.group
                if group:
                    head = QLabel(group)
                    head.setProperty("role", "heading")
                    head.setContentsMargins(0, 10 if self.rows else 0, 0, 2)
                    self._lay.addWidget(head)
            row = ParamRow(self.session, p, PathBinding(self.session, self._ids, (*self.path, p.id), p.label))
            row.changed.connect(self.changed)
            if isinstance(row.field, ColorField) and (d.category == "key" or (d.id, p.id) == ("color.white_balance", "neutral")):
                # A screen colour can only be picked while the screen is still there.
                row.field.picking.connect(self.session.source_colors)
            self.rows[p.id] = row
            self._lay.addWidget(row)
        if not self.rows:
            self._note("Nothing to adjust.")

    def _note(self, text: str) -> None:
        note = QLabel(text)
        note.setWordWrap(True)
        note.setProperty("role", "dim")
        self._lay.addWidget(note)

    def reset(self) -> None:
        """Put every param back to its default in one undo step."""
        from dataclasses import replace

        from .paths import update_param

        ids = tuple(self._ids())

        def go(tl):
            for i in ids:
                tl = update_param(tl, i, self.path, lambda e: replace(e, params={}) if e.params else e)
            return tl

        self.session.edit_timeline("Reset effect", go)


__all__ = ["EffectEditor", "KeyNav", "PairRow", "ParamRow", "RowBase", "display_factor", "label_width", "make_field", "LABEL_W"]
