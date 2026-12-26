"""The keyframe panel: a toolbar over the canvas."""

from __future__ import annotations

from PySide6.QtCore import QSettings, QSize, Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QScrollBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...model.timecode import parse_tc
from ..icons import ICONS, icon
from ..widgets import NumberField
from ..widgets.rows import display_factor
from .canvas import KeyCanvas, start_frame
from .edits import SHAPES, shape_of

for _name, _path in {
    "ease": "M 4 15 C 11 15 9 5 16 5",
    "ease_in": "M 4 15 C 11 15 14 11 16 5",
    "ease_out": "M 4 15 C 6 9 9 5 16 5",
    "hold": "M 4 15 L 16 15 L 16 5",
    "key_add": "M 8 4.5 L 13.5 10 L 8 15.5 L 2.5 10 Z M 15.5 3 L 15.5 8 M 13 5.5 L 18 5.5",
    "key_rows": "M 3 6 L 17 6 M 3 14 L 17 14 M 7 3.8 L 9.2 6 L 7 8.2 L 4.8 6 Z M 13 11.8 L 15.2 14 L 13 16.2 L 10.8 14 Z",
    "linear": "M 4 15 L 16 5",
}.items():
    ICONS.setdefault(_name, _path)


class KeyframePanel(QWidget):
    def __init__(self, session, services, parent: QWidget | None = None):
        super().__init__(parent)
        self.session, self.services = session, services
        self.canvas = c = KeyCanvas(session)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        bar = QWidget()
        bar.setFixedHeight(36)
        row = self.row = QHBoxLayout(bar)
        row.setContentsMargins(8, 0, 8, 0)
        row.setSpacing(2)
        row.setSizeConstraint(QLayout.SetNoConstraint)  # the panel may be narrower than all the tools
        self.views = QButtonGroup(self)
        self.key_view = self._tool("key_rows", "Rows of keys", checkable=True)
        self.curve_view = self._tool("curve", "Curves", checkable=True)
        for b in (self.key_view, self.curve_view):
            self.views.addButton(b)
        self._line()
        self.shapes: dict[str, QToolButton] = {}
        for name, (label, *_x) in SHAPES.items():
            b = self.shapes[name] = self._tool(name, f"{label}: the shape after the selected keys", checkable=True)
            b.clicked.connect(lambda _on, name=name: (c.set_shape(name), self._selected()))
        self._line()
        self.add_button = self._tool("key_add", "Add a key at the playhead")
        self.add_button.clicked.connect(lambda: c.add_key())
        self.delete_button = self._tool("trash", "Delete the selected keys")
        self.delete_button.clicked.connect(c.delete)
        self.fit_button = self._tool("fit", "Show the whole clip")
        self.fit_button.clicked.connect(c.fit)
        row.addStretch(1)

        def read(text: str):
            tl = session.timeline
            try:
                return parse_tc(text, tl.fps, tl.drop_frame) - start_frame(tl) if tl and any(ch in text for ch in ":;") else None
            except ValueError:
                return None

        self.time = NumberField(0, 0, None, 1, integer=True, show=lambda v: c.timecode(v), read=read)
        self.time.setFixedWidth(88)
        self.time.setToolTip("Time of the first selected key")
        self.time.edited.connect(lambda v, done: done and c.move_to(v))
        self.value = NumberField(0, None, None, 0.01)
        self.value.setFixedWidth(84)
        self.value.setToolTip("Value of the selected keys")
        self.value.edited.connect(lambda v, done: done and c.set_values(v))
        self.time_label, self.value_label = QLabel("At"), QLabel("Value")
        for lab, f in ((self.time_label, self.time), (self.value_label, self.value)):
            lab.setProperty("role", "dim")
            row.addWidget(lab)
            row.addSpacing(4)
            row.addWidget(f)
            row.addSpacing(6)
        lay.addWidget(bar)
        body = QHBoxLayout()
        body.setSpacing(0)
        body.addWidget(c, 1)
        self.scroll = QScrollBar(Qt.Vertical)
        body.addWidget(self.scroll)
        lay.addLayout(body, 1)
        self.scroll.valueChanged.connect(lambda v: v != round(c.scroll) and c.set_scroll(v))
        c.scrolled.connect(self._scrolled)
        c.lanes_changed.connect(self._scrolled)
        c.lanes_changed.connect(self._selected)
        c.selection_changed.connect(self._selected)
        self.key_view.clicked.connect(lambda: self.set_curves(False))
        self.curve_view.clicked.connect(lambda: self.set_curves(True))
        self.set_curves(QSettings().value("keyframes/curves", False, bool))
        self._selected()

    def _tool(self, name: str, tip: str, checkable: bool = False) -> QToolButton:
        b = QToolButton(checkable=checkable)
        b.setIcon(icon(name, 16))
        b.setIconSize(QSize(16, 16))
        b.setFixedSize(28, 26)
        b.setToolTip(tip)
        b.setFocusPolicy(Qt.NoFocus)
        self.row.addWidget(b)
        return b

    def _line(self) -> None:
        f = QFrame()
        f.setFixedSize(1, 18)
        f.setStyleSheet("background: palette(mid);")
        self.row.addSpacing(5)
        self.row.addWidget(f)
        self.row.addSpacing(5)

    def set_curves(self, on: bool) -> None:
        self.canvas.curves = on
        self.canvas._fit_values()
        (self.curve_view if on else self.key_view).setChecked(True)
        QSettings().setValue("keyframes/curves", on)
        self._scrolled()
        self.canvas.update()

    def _scrolled(self) -> None:
        c, most = self.canvas, round(self.canvas.max_scroll())
        self.scroll.setVisible(most > 0)
        self.scroll.setRange(0, most)
        self.scroll.setPageStep(max(1, c.height() - 24))
        self.scroll.setSingleStep(24)
        self.scroll.setValue(round(c.scroll))

    def _selected(self) -> None:
        c = self.canvas
        chosen = c.chosen()
        keys = [(x, x.param.keys[i]) for x, sel in chosen for i in sel if i < len(x.param.keys)]
        shapes = {shape_of(k) for _x, k in keys}
        for name, b in self.shapes.items():
            b.setEnabled(bool(keys))
            b.setChecked(shapes == {name})
        self.delete_button.setEnabled(bool(keys))
        self.add_button.setEnabled(bool(c.lanes))
        self.fit_button.setEnabled(bool(c.lanes))
        self.time.setEnabled(bool(keys))
        if keys and not self.time.busy:
            self.time.set_value(min(x.offset + k.frame for x, k in keys))
        d = chosen[0][0].d if chosen else None
        one = bool(keys) and all(not isinstance(k.value, tuple) for _x, k in keys) and len({x.path for x, _k in keys}) == 1
        self.value.setEnabled(one)
        if one and not self.value.busy:
            f = self.value
            f.step, f.unit, f.factor = (d.step, d.unit, display_factor(d)) if d else (0.01, "", 1.0)
            f.lo, f.hi = chosen[0][0].limits
            f.decimals = 0 if f.step * f.factor >= 1 else 1 if f.step * f.factor >= 0.1 else 2
            vals = {round(float(k.value), 6) for _x, k in keys}
            f.set_value(keys[0][1].value)
            f.set_mixed(len(vals) > 1)
            f.update()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        wide = self.width() > 580
        for w in (self.time_label, self.value_label):
            w.setVisible(wide)
        for w in (self.time, self.value):
            w.setVisible(self.width() > 480)

    def sizeHint(self) -> QSize:
        return QSize(700, 260)


def create(session, services) -> QWidget:
    return KeyframePanel(session, services)
