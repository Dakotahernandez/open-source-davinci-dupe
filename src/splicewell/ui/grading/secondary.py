"""Tools that limit a node to part of the picture: a colour range, and shapes."""

from __future__ import annotations

import colorsys
import math
from dataclasses import replace

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..icons import icon
from ..theme import color
from ..widgets import KeyNav
from .auto import auto_for
from .bits import KeyList, keeps_key, tool_button
from .fields import FieldGrid
from .matteview import MODES, view_for
from .target import GradeTarget

QUALIFIER, SHAPE = "matte.qualifier", "matte.shape"
SPANS = {"sat": ("sat_low", "sat_high", "sat_low_soft", "sat_high_soft"), "lum": ("lum_low", "lum_high", "lum_low_soft", "lum_high_soft")}
HUE = ("hue_center", "hue_width", "hue_soft")


# ---- what a picked colour does to the range


def hue_sat_luma(rgb) -> tuple[float, float, float]:
    r, g, b = (min(max(float(x), 0.0), 1.0) for x in rgb[:3])
    h, s, _v = colorsys.rgb_to_hsv(r, g, b)
    return h * 360, s, 0.2126 * r + 0.7152 * g + 0.0722 * b


def range_from_color(rgb) -> dict[str, float]:
    """A first selection around a picked colour."""
    h, s, y = hue_sat_luma(rgb)
    out = {"sat_low_soft": 0.1, "sat_high_soft": 0.1, "lum_low_soft": 0.1, "lum_high_soft": 0.1}
    if s < 0.08:  # a grey has no hue worth picking by
        out |= {"hue_center": 0.0, "hue_width": 360.0, "sat_low": 0.0, "sat_high": s + 0.08}
    else:
        out |= {"hue_center": h, "hue_width": 30.0, "hue_soft": 12.0, "sat_low": max(0.0, s - 0.22), "sat_high": min(1.0, s + 0.22)}
    out |= {"lum_low": max(0.0, y - 0.2), "lum_high": min(1.0, y + 0.2)}
    return {k: round(v, 4) for k, v in out.items()}


def widen(p: dict[str, float], rgb) -> dict[str, float]:
    """Stretch the ranges just far enough to take in one more colour."""
    h, s, y = hue_sat_luma(rgb)
    out = {}
    if p["hue_width"] < 360 and s >= 0.08:
        d = (h - p["hue_center"] + 180) % 360 - 180
        half = p["hue_width"] / 2
        if abs(d) > half:
            grow = abs(d) - half
            out["hue_width"] = min(360.0, p["hue_width"] + grow)
            out["hue_center"] = (p["hue_center"] + math.copysign(grow / 2, d)) % 360
    for name, v in (("sat", s), ("lum", y)):
        if v < p[f"{name}_low"]:
            out[f"{name}_low"] = max(0.0, v - 0.01)
        if v > p[f"{name}_high"]:
            out[f"{name}_high"] = min(1.0, v + 0.01)
    return {k: round(v, 4) for k, v in out.items()}


def narrow(p: dict[str, float], rgb) -> dict[str, float]:
    """Pull in the one edge that loses least while leaving this colour out."""
    h, s, y = hue_sat_luma(rgb)
    ways = []
    if s >= 0.08:
        d = (h - p["hue_center"] + 180) % 360 - 180
        half, edge = p["hue_width"] / 2, abs(d) - p["hue_soft"] - 1
        if abs(d) < half + p["hue_soft"] and p["hue_width"] < 360:
            new_half = (half + max(edge, 0)) / 2
            shift = -math.copysign((half - max(edge, 0)) / 2, d)
            ways.append(((half - max(edge, 0)) / max(half, 1), {"hue_width": max(2.0, 2 * new_half), "hue_center": (p["hue_center"] + shift) % 360}))
    for name, v in (("sat", s), ("lum", y)):
        lo, hi, ls, hs = (p[k] for k in SPANS[name])
        span = max(hi - lo, 1e-3)
        if lo - ls < v < hi + hs:
            if v + ls + 0.01 < hi:
                ways.append(((v + ls + 0.01 - lo) / span, {f"{name}_low": min(1.0, v + ls + 0.01)}))
            if v - hs - 0.01 > lo:
                ways.append(((hi - v + hs + 0.01) / span, {f"{name}_high": max(0.0, v - hs - 0.01)}))
    if not ways:
        return {}
    return {k: round(v, 4) for k, v in min(ways, key=lambda w: w[0])[1].items()}


class RangeBar(QWidget):
    """A strip of colour with the chosen part lit up. Drag its middle, its edges, or the soft ends."""

    edited = Signal(object, bool)  # {param: value}, done

    def __init__(self, kind: str, name: str):
        super().__init__()
        self.kind = kind  # "hue" "sat" "lum"
        self.values: dict[str, float] = {}
        self._drag: tuple[str, float, dict[str, float]] | None = None
        self._part = "mid"
        self.setMinimumSize(80, 27)
        self.setMaximumHeight(46)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setAccessibleName(name)
        self.setToolTip("Drag the middle to move, the edges to resize, the small ends for softness")

    @property
    def busy(self) -> bool:
        return self._drag is not None

    def set_values(self, v: dict[str, float]) -> None:
        if v != self.values:
            self.values = v
            self.update()

    # Positions run 0..1 along the bar. The hue bar wraps.
    def span(self) -> tuple[float, float, float, float]:
        """Outer low, low, high, outer high. For hue they may lie outside 0..1."""
        v = self.values
        if self.kind == "hue":
            c, w, s = v["hue_center"] / 360, v["hue_width"] / 720, v["hue_soft"] / 360
            return c - w - s, c - w, c + w, c + w + s
        lo, hi, a, b = (v[k] for k in SPANS[self.kind])
        return lo - (a if lo > 0 else 0), lo, hi, hi + (b if hi < 1 else 0)

    def box(self) -> QRectF:
        return QRectF(self.rect()).adjusted(5, 3, -5, -9)

    def _x(self, t: float) -> float:
        b = self.box()
        return b.left() + t * b.width()

    def full(self) -> bool:
        v = self.values
        return not v or (v["hue_width"] >= 360 if self.kind == "hue" else v[SPANS[self.kind][0]] <= 0 and v[SPANS[self.kind][1]] >= 1)

    def _hit(self, x: float) -> str:
        if not self.values:
            return ""
        a, lo, hi, b = self.span()
        turns = (-1, 0, 1) if self.kind == "hue" else (0,)
        best, dist = "", 7.0
        for name, t in (("soft_low", a), ("soft_high", b), ("low", lo), ("high", hi)):
            if self.kind == "hue" and self.full():
                break
            for k in turns:
                d = abs(self._x(t + k) - x)
                if d < dist and not (name.startswith("soft") and abs(t - (lo if name == "soft_low" else hi)) < 1e-6):
                    best, dist = name, d
        if best:
            return best
        inside = any(self._x(lo + k) <= x <= self._x(hi + k) for k in turns)
        return "mid" if inside and not self.full() else "new"

    def mousePressEvent(self, e) -> None:
        if e.button() != Qt.LeftButton or not self.values:
            return
        self.setFocus()
        part = self._hit(e.position().x())
        b = self.box()
        t = min(max((e.position().x() - b.left()) / b.width(), 0), 1)
        if part == "new":
            # A press on the bare strip starts a small range there.
            if self.kind == "hue":
                self._emit({"hue_center": t * 360, "hue_width": 40.0})
            else:
                lo, hi, *_ = SPANS[self.kind]
                self._emit({lo: max(0.0, t - 0.1), hi: min(1.0, t + 0.1)})
            part = "mid"
        self._part = part
        self._drag = (part, e.position().x(), dict(self.values))

    def mouseMoveEvent(self, e) -> None:
        if self._drag is None:
            part = self._hit(e.position().x())
            self.setCursor(Qt.SizeAllCursor if part == "mid" else Qt.PointingHandCursor if part == "new" else Qt.SizeHorCursor)
            return
        part, x0, old = self._drag
        k = 0.2 if e.modifiers() & Qt.ShiftModifier else 1.0
        self._shift(part, (e.position().x() - x0) * k / self.box().width(), old)

    def _shift(self, part: str, d: float, old: dict[str, float]) -> None:
        if self.kind == "hue":
            c, w, s = (old[k] for k in HUE)
            d *= 360
            if part == "mid":
                self._emit({"hue_center": (c + d) % 360})
            elif part in ("low", "high"):
                d = -d if part == "low" else d
                width = min(max(w + d, 2.0), 360.0)
                self._emit({"hue_width": width, "hue_center": (c + (width - w) / 2 * (-1 if part == "low" else 1)) % 360})
            else:
                self._emit({"hue_soft": min(max(s + (-d if part == "soft_low" else d), 0.0), 180.0)})
            return
        names = SPANS[self.kind]
        lo, hi, a, b = (old[k] for k in names)
        if part == "mid":
            d = min(max(d, -lo), 1 - hi)
            self._emit({names[0]: lo + d, names[1]: hi + d})
        elif part == "low":
            self._emit({names[0]: min(max(lo + d, 0.0), hi)})
        elif part == "high":
            self._emit({names[1]: max(min(hi + d, 1.0), lo)})
        elif part == "soft_low":
            self._emit({names[2]: min(max(a - d, 0.0), 1.0)})
        else:
            self._emit({names[3]: min(max(b + d, 0.0), 1.0)})

    def _emit(self, v: dict[str, float], done: bool = False) -> None:
        v = {k: round(x, 4) for k, x in v.items()}
        self.values = {**self.values, **v}
        self.update()
        self.edited.emit(v, done)

    def mouseReleaseEvent(self, e) -> None:
        if self._drag is not None and e.button() == Qt.LeftButton:
            self._drag = None
            self.edited.emit({}, True)

    def mouseDoubleClickEvent(self, _e) -> None:
        self._drag = None
        self.reset()

    def reset(self) -> None:
        if self.kind == "hue":
            self._emit({"hue_center": 0.0, "hue_width": 360.0, "hue_soft": 12.0}, True)
        else:
            self._emit(dict(zip(SPANS[self.kind], (0.0, 1.0, 0.05, 0.05), strict=True)), True)

    def event(self, e) -> bool:
        if keeps_key(e, Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down, Qt.Key_Delete):
            e.accept()
            return True
        return super().event(e)

    def keyPressEvent(self, e) -> None:
        parts = ["soft_low", "low", "mid", "high", "soft_high"]
        if e.key() in (Qt.Key_Left, Qt.Key_Right) and self.values:
            d = (0.002 if e.modifiers() & Qt.ShiftModifier else 0.01) * (1 if e.key() == Qt.Key_Right else -1)
            self._shift(self._part, d, dict(self.values))
            self.edited.emit({}, True)
        elif e.key() in (Qt.Key_Up, Qt.Key_Down):
            self._part = parts[(parts.index(self._part) + (1 if e.key() == Qt.Key_Up else -1)) % 5]
            self.update()
        elif e.key() == Qt.Key_Delete:
            self.reset()
        else:
            super().keyPressEvent(e)

    def focusInEvent(self, e) -> None:
        super().focusInEvent(e)
        self.update()

    def focusOutEvent(self, e) -> None:
        super().focusOutEvent(e)
        self.update()

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        b = self.box()
        path = QPainterPath()
        path.addRoundedRect(b, 3, 3)
        g = QLinearGradient(b.left(), 0, b.right(), 0)
        if self.kind == "hue":
            for i in range(13):
                c = color("#000")
                c.setHsvF((i / 12) % 1.0, 0.72, 0.82)
                g.setColorAt(i / 12, c)
        elif self.kind == "sat":
            g.setColorAt(0, color("#7c7c7c"))
            g.setColorAt(1, color("#d06a35"))
        else:
            g.setColorAt(0, color("#0b0b0b"))
            g.setColorAt(1, color("#f2f2f2"))
        q.fillPath(path, g)
        if not self.values:
            return
        full = self.full()
        a, lo, hi, z = self.span()
        q.save()
        q.setClipPath(path)
        shade = color("bg", 205)
        turns = (-1, 0, 1) if self.kind == "hue" else (0,)
        if not full:
            # Everything that is not picked is dimmed, with a slope over the soft ends.
            dim = QPainterPath()
            dim.addRect(b)
            for k in turns:
                keep = QPolygonF([QPointF(self._x(a + k), b.bottom()), QPointF(self._x(lo + k), b.top()),
                                  QPointF(self._x(hi + k), b.top()), QPointF(self._x(z + k), b.bottom())])
                p = QPainterPath()
                p.addPolygon(keep)
                p.closeSubpath()
                dim = dim.subtracted(p)
            q.fillPath(dim, shade)
        q.restore()
        q.setPen(QPen(color("focus" if self.hasFocus() else "line"), 1))
        q.setBrush(Qt.NoBrush)
        q.drawPath(path)
        if full:
            return
        for k in turns:
            for name, t in (("low", lo), ("high", hi)):
                x = self._x(t + k)
                if b.left() - 1 <= x <= b.right() + 1:
                    on = self.hasFocus() and self._part == name
                    q.setPen(QPen(color("focus" if on else "text"), 2))
                    q.drawLine(QPointF(x, b.top() - 1), QPointF(x, b.bottom() + 1))
            for name, t in (("soft_low", a), ("soft_high", z)):
                x = self._x(t + k)
                if b.left() - 1 <= x <= b.right() + 1:
                    on = self.hasFocus() and self._part == name
                    q.setPen(Qt.NoPen)
                    q.setBrush(color("focus" if on else "text_dim"))
                    q.drawPolygon(QPolygonF([QPointF(x, b.bottom() + 1), QPointF(x + 4, b.bottom() + 7), QPointF(x - 4, b.bottom() + 7)]))


class MatteBar(QWidget):
    """Invert, and how the viewer shows the matte of the current node."""

    def __init__(self, target: GradeTarget):
        super().__init__()
        self.target = target
        self.mode = "off"
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.invert = QPushButton("Invert", checkable=True)
        self.invert.setToolTip("Grade everything outside the selection instead")
        self.invert.clicked.connect(lambda on: target.edit_node("Invert matte", lambda n: replace(n, invert_matte=on)))
        lay.addWidget(self.invert)
        self.modes: dict[str, QPushButton] = {}
        group = QButtonGroup(self)
        names = {"off": "Picture", "matte": "Matte", "isolate": "On grey"}
        for m, tip in MODES:
            b = QPushButton(names[m], checkable=True)
            b.setToolTip(f"Viewer shows: {tip.lower()}")
            b.clicked.connect(lambda _=False, m=m: self.show_mode(m))
            group.addButton(b)
            self.modes[m] = b
            lay.addWidget(b)
        self.modes["off"].setChecked(True)
        self.player = getattr(target.services, "player", None)
        if not hasattr(self.player, "plan_view"):
            for b in self.modes.values():
                b.hide()

    def show_mode(self, mode: str) -> None:
        self.mode = mode
        self.modes[mode].setChecked(True)
        self.apply()

    def apply(self) -> None:
        if hasattr(self.player, "plan_view"):
            self.player.plan_view = view_for(self.target, self.mode)

    def refresh(self) -> None:
        n = self.target.node
        self.invert.setChecked(n.invert_matte)
        self.setEnabled(self.target.editable and bool(n.matte))
        if self.isVisible():
            self.apply()

    def hideEvent(self, e) -> None:
        # Leaving the tool must never leave a matte on screen.
        super().hideEvent(e)
        if self.mode != "off":
            self.show_mode("off")


class Qualifier(QWidget):
    """Picks part of the picture by hue, saturation and brightness."""

    def __init__(self, target: GradeTarget):
        super().__init__()
        self.target = target
        from .picker import picker_for

        top = QHBoxLayout()
        top.setSpacing(2)
        self.pickers: dict[str, QToolButton] = {}
        for how, glyph, tip in (("set", "eyedropper", "Pick a colour in the viewer. Drag to take in more"),
                                ("add", "pick_add", "Add a colour to the range"), ("cut", "pick_cut", "Take a colour out of the range")):
            b = self.pickers[how] = picker_for(target).button(glyph, tip, lambda rgb, how=how: self.picked(how, rgb))
            b.pressed.connect(self._fresh)
            top.addWidget(b)
        self.matte = MatteBar(target)
        self.keys = KeyNav()
        self.keys.toggled.connect(lambda: target.toggle_key(QUALIFIER, self._keyed()))
        self.keys.go.connect(lambda s: target.go_to_key(QUALIFIER, self._keyed(), s))
        self.clear = tool_button("reset", "Reset the colour range", lambda: target.reset(QUALIFIER, None, "Reset colour range"))
        top.addWidget(self.matte)
        top.addStretch(1)
        top.addWidget(self.keys)
        top.addWidget(self.clear)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 0, 4, 0)
        lay.setSpacing(4)
        lay.addLayout(top)
        self.bars: dict[str, RangeBar] = {}
        for kind, name in (("hue", "Hue"), ("sat", "Saturation"), ("lum", "Brightness")):
            row = QHBoxLayout()
            row.setSpacing(6)
            label = QLabel(name)
            label.setProperty("role", "dim")
            label.setFixedWidth(68)
            bar = self.bars[kind] = RangeBar(kind, name)
            bar.edited.connect(self._edited)
            row.addWidget(label)
            row.addWidget(bar, 1)
            lay.addLayout(row, 4)
        self.grid = FieldGrid(target, QUALIFIER, (("clean_black", "Clean black"), ("clean_white", "Clean white"), ("grow", "Grow"), ("blur", "Blur")), 2)
        self.grid.layout().setContentsMargins(0, 0, 0, 0)
        lay.addSpacing(4)
        lay.addWidget(self.grid)
        lay.addStretch(1)
        self._started = False

    @staticmethod
    def _keyed() -> list[str]:
        return [*HUE, *SPANS["sat"], *SPANS["lum"]]

    def values(self) -> dict[str, float]:
        return {k: float(self.target.value(QUALIFIER, k)) for k in self._keyed()}

    def _edited(self, v: dict, done: bool) -> None:
        if v:
            self.target.set(QUALIFIER, v, "Colour range", merge="grade.qualifier")
        if done:
            self.target.session.end_merge()

    def _fresh(self) -> None:
        self._started = False

    def picked(self, how: str, rgb) -> None:
        """The first colour of a drag sets the range, the rest of the drag widens it."""
        old = self.values()
        if how == "set" and not self._started:
            new = range_from_color(rgb)
        else:
            new = narrow(old, rgb) if how == "cut" else widen(old, rgb)
        self._started = True
        if new:
            self.target.set(QUALIFIER, new, "Pick colour", merge="grade.pick")

    def refresh(self) -> None:
        t = self.target
        v = self.values()
        for b in self.bars.values():
            if not b.busy:
                b.set_values(v)
        self.grid.refresh()
        self.matte.refresh()
        self.clear.setEnabled(t.differs(QUALIFIER))
        frames, f = t.key_frames(QUALIFIER, self._keyed()), t.frame
        self.keys.set_state(bool(frames), t.has_key(QUALIFIER, self._keyed()), any(k < f for k in frames), any(k > f for k in frames))


SHAPE_KINDS = (("ellipse", "Ellipse", "ellipse"), ("rectangle", "Rectangle", "rectangle"), ("gradient", "Gradient", "gradient"),
               ("polygon", "Straight lines", "polygon"), ("bezier", "Curved line", "freeform"))
FIRST = {
    "ellipse": {"width": 0.34, "height": 0.5, "soft_in": 0.08, "soft_out": 0.08},
    "rectangle": {"shape": "rectangle", "width": 0.4, "height": 0.4},
    "gradient": {"shape": "gradient", "width": 1.0, "height": 0.5, "soft_in": 0.0, "soft_out": 0.0},
    "polygon": {"shape": "polygon", "width": 0.4, "height": 0.5, "points": ((-0.5, 0.5), (0.0, -0.5), (0.5, 0.5))},
    "bezier": {"shape": "bezier", "width": 0.4, "height": 0.55, "points": (
        (0.0, -0.5, -0.27, 0.0, 0.27, 0.0), (0.5, 0.0, 0.0, -0.27, 0.0, 0.27), (0.0, 0.5, 0.27, 0.0, -0.27, 0.0), (-0.5, 0.0, 0.0, 0.27, 0.0, -0.27))},
}


class Shapes(QWidget):
    """The shapes that limit the current node. Where several meet, only the part they share is graded."""

    def __init__(self, target: GradeTarget):
        super().__init__()
        self.target = target
        top = QHBoxLayout()
        top.setSpacing(2)
        self.adders = {}
        for kind, name, glyph in SHAPE_KINDS:
            b = self.adders[kind] = tool_button(glyph, f"Add {name.lower()}", lambda k=kind: self.add(k))
            top.addWidget(b)
        self.matte = MatteBar(target)
        top.addSpacing(6)
        top.addWidget(self.matte)
        top.addStretch(1)
        self.list = KeyList()
        self.list.keys = {Qt.Key_Delete: self.remove, Qt.Key_Backspace: self.remove}
        self.list.setMinimumWidth(110)
        self.list.setAccessibleName("Shapes on this node")
        self.list.setStyleSheet(f"QListWidget {{ background: {color('field').name()}; border-radius: 4px; }}")
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._menu)
        self.list.currentItemChanged.connect(lambda it, _old: it is not None and not self._filling and target.set_shape(it.data(Qt.UserRole)))
        self.list.itemChanged.connect(lambda it: self._filling or target.enable_effect(it.data(Qt.UserRole), it.checkState() == Qt.Checked))
        self._filling = False

        def iid() -> str:
            return target.shape.id if target.shape else "none"

        self.iid = iid
        self.x = FieldGrid(target, SHAPE, (("center", "X"),), 1, iid, item=0, factor=100.0, unit="%", decimals=1)
        self.y = FieldGrid(target, SHAPE, (("center", "Y"),), 1, iid, item=1, factor=100.0, unit="%", decimals=1)
        self.size = FieldGrid(target, SHAPE, (("width", "Width"), ("height", "Height")), 2, iid, factor=100.0, unit="%", decimals=1)
        self.rest = FieldGrid(target, SHAPE, (("rotation", "Turn"), ("corner", "Corners"), ("soft_in", "Soft in"), ("soft_out", "Soft out")), 2, iid)
        self.strength = FieldGrid(target, SHAPE, (("strength", "Strength"),), 1, iid)
        self.invert = QPushButton("Invert shape", checkable=True)
        self.invert.setToolTip("Take the outside of this shape")
        self.invert.clicked.connect(lambda on: target.set(SHAPE, {"invert": bool(on)}, "Invert shape", iid=iid()))
        self.keys = KeyNav()
        self.keys.toggled.connect(lambda: target.toggle_key(SHAPE, self._keyed(), iid()))
        self.keys.go.connect(lambda s: target.go_to_key(SHAPE, self._keyed(), s, iid()))
        self.delete = tool_button("trash", "Delete this shape", self.remove)
        self.box = QWidget()
        fields = QVBoxLayout(self.box)
        fields.setContentsMargins(0, 0, 0, 0)
        fields.setSpacing(4)
        pair = QHBoxLayout()
        pair.setSpacing(6)
        last = QHBoxLayout()
        last.setSpacing(6)
        for w in (self.x, self.y, self.size, self.rest, self.strength):
            w.layout().setContentsMargins(0, 0, 0, 0)
        pair.addWidget(self.x, 1)
        pair.addWidget(self.y, 1)
        last.addWidget(self.strength, 1)
        last.addWidget(self.invert, 1)
        self.auto = auto_for(target)
        self.track = QPushButton("Track")
        self.track.setToolTip("Make this shape follow what it covers now")
        m = QMenu(self.track)
        for way, text in (("forward", "Forwards from here"), ("back", "Backwards from here"), ("both", "Both ways")):
            m.addAction(text, lambda way=way: self.auto.track(way))
        m.addSeparator()
        for key, text in (("size", "Follow size"), ("turn", "Follow turning")):
            a = m.addAction(text)
            a.setCheckable(True)
            a.setChecked(self.auto.follow[key])
            a.toggled.connect(lambda on, key=key: self.auto.follow.update({key: on}))
        m.addSeparator()
        path = (m.addAction("Smooth the path", self.auto.smooth), m.addAction("Clear the path", self.auto.clear_path))
        m.aboutToShow.connect(lambda: [a.setEnabled(self.auto.has_path) for a in path])
        self.track.setMenu(m)
        self.halt = QPushButton()
        self.halt.setToolTip("Stop following the shape")
        self.halt.clicked.connect(self.auto.stop)
        self.auto.changed.connect(self._tracking)
        tail = QHBoxLayout()
        tail.addWidget(self.track)
        tail.addWidget(self.halt)
        tail.addStretch(1)
        tail.addWidget(self.keys)
        tail.addWidget(self.delete)
        for w in (pair, self.size, self.rest, last, tail):
            fields.addWidget(w) if isinstance(w, QWidget) else fields.addLayout(w)
        fields.addStretch(1)
        self.empty = QLabel("Add a shape to grade only part of the picture.\nDrag it in the viewer to place it."
                            if getattr(target.services, "overlays", None) else "Add a shape to grade only part of the picture.")
        self.empty.setWordWrap(True)
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setProperty("role", "dim")
        body = QHBoxLayout()
        body.setSpacing(8)
        body.addWidget(self.list, 2)
        body.addWidget(self.box, 3)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 0, 4, 4)
        lay.setSpacing(6)
        lay.addLayout(top)
        lay.addLayout(body, 1)
        lay.addWidget(self.empty, 1)
        target.shape_changed.connect(lambda _i: self.refresh())
        self._tracking()

    def _tracking(self) -> None:
        job = self.auto.tracking
        on, off = (self.track, self.halt) if job is None else (self.halt, self.track)
        held = off.hasFocus()
        on.show()
        if held:  # else the focus would go on to the delete button
            on.setFocus()
        off.hide()
        if job is not None:
            self.halt.setText("Stopping" if job.cancelled else f"Stop, {round(100 * (job.progress or 0))}%")

    @staticmethod
    def _keyed() -> list[str]:
        return ["center", "width", "height", "rotation", "corner", "soft_in", "soft_out", "strength"]

    def add(self, kind: str) -> None:
        params = dict(FIRST[kind])
        # A new shape steps aside so that it does not hide under the one before.
        n = len(self.target.shapes)
        if n:
            params["center"] = (0.5 + 0.04 * (n % 5), 0.5 + 0.04 * (n % 5))
        made = self.target.add_effect(SHAPE, params, "Add shape")
        if made:
            self.target.set_shape(made)

    def remove(self) -> None:
        if self.target.shape:
            self.target.remove_effect(self.target.shape.id, "Delete shape")

    def _menu(self, pos) -> None:
        it = self.list.itemAt(pos)
        if it is None:
            return
        self.target.set_shape(it.data(Qt.UserRole))
        e = self.target.shape
        m = QMenu(self)
        m.addAction("Duplicate", lambda: self.target.set_shape(self.target.add_effect(SHAPE, e.params, "Duplicate shape")))
        m.addAction("Delete", self.remove)
        m.exec(self.list.mapToGlobal(pos))

    def refresh(self) -> None:
        t = self.target
        shapes, here = t.shapes, t.shape
        names = {k: n for k, n, _ in SHAPE_KINDS}
        glyphs = {k: g for k, _, g in SHAPE_KINDS}
        rows = []
        for i, e in enumerate(shapes):
            kind = t.value(SHAPE, "shape", e.id)
            rows.append((e.id, f"{i + 1}  {names.get(kind, 'Shape')}", glyphs.get(kind, "shapes"), e.enabled))
        self._filling = True
        if rows != getattr(self, "_rows", None):
            self._rows = rows
            self.list.clear()
            for iid, text, glyph, on in rows:
                it = QListWidgetItem(icon(glyph), text)
                it.setData(Qt.UserRole, iid)
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Checked if on else Qt.Unchecked)
                self.list.addItem(it)
        if here:
            self.list.setCurrentRow(next(i for i, r in enumerate(rows) if r[0] == here.id))
        self._filling = False
        for w in (self.list, self.box):
            w.setVisible(bool(shapes))
        self.empty.setVisible(not shapes)
        self.matte.refresh()
        if here:
            kind = t.value(SHAPE, "shape", here.id)
            for g in (self.x, self.y, self.size, self.rest, self.strength):
                g.refresh()
            self.rest.fields["corner"].setEnabled(kind == "rectangle")
            for f in ("soft_in", "soft_out"):
                self.rest.fields[f].setEnabled(kind != "gradient")
            self.invert.setChecked(bool(t.value(SHAPE, "invert", here.id)))
            pids = self._keyed()
            frames, f = t.key_frames(SHAPE, pids, here.id), t.frame
            self.keys.set_state(bool(frames), t.has_key(SHAPE, pids, here.id), any(k < f for k in frames), any(k > f for k in frames))
