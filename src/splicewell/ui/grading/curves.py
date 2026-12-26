"""Curve editors: one for each channel, and curves that change a colour by its hue or strength.

``CurveCanvas`` is the widget, ``plan_*`` below are the point edits, free of Qt.
"""

from __future__ import annotations

import colorsys

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...color.curves import curve_eval
from ..icons import icon
from ..theme import color
from ..widgets import BoolField, ChoiceField, KeyNav, NumberField
from . import graph
from .picker import picker_for
from .target import GradeTarget

Points = tuple[tuple[float, float], ...]
GAP = 0.004  # points stay this far apart
LINES = {"master": "#e6e4df", "red": "#e8746a", "green": "#74c57a", "blue": "#6fa6ea"}
HUES = (("Red", 0.0), ("Yellow", 1 / 6), ("Green", 1 / 3), ("Cyan", 0.5), ("Blue", 2 / 3), ("Magenta", 5 / 6))


# ---- point edits


def flat(points: Points) -> bool:
    return all(abs(p[1] - 0.5) < 1e-6 for p in points)


def add_point(points: Points, x: float, y: float | None = None, periodic: bool = False) -> tuple[Points, int]:
    """Add a point on the curve at ``x`` (or at height ``y``). Returns the points and its index."""
    x = min(max(x, 0.0), 1.0) if not periodic else x % 1.0
    if y is None:
        y = float(curve_eval(points, np.array([x]), periodic)[0])
    if periodic and flat(points):
        # Shoulders on both sides keep a first change to the hues around it.
        side = 1 / 9
        pts = sorted([((x - side) % 1.0, 0.5), (x, y), ((x + side) % 1.0, 0.5)])
        return tuple(pts), pts.index((x, y))
    if periodic:
        points = tuple(p for p in points if p[0] < 1.0 or not any(q[0] == 0.0 for q in points))
    near = next((i for i, p in enumerate(points) if abs(p[0] - x) < GAP), None)
    if near is not None:
        return points, near
    pts = sorted([*points, (round(x, 5), round(min(max(y, 0.0), 1.0), 5))])
    return tuple(pts), next(i for i, p in enumerate(pts) if p[0] == round(x, 5))


def move_point(points: Points, i: int, x: float, y: float, periodic: bool = False) -> Points:
    """Move point ``i``, held between its neighbours."""
    lo = points[i - 1][0] + GAP if i > 0 else 0.0
    hi = points[i + 1][0] - GAP if i < len(points) - 1 else 1.0
    if periodic and len(points) > 1:
        # The ends meet: neither may cross the other round the back.
        if i == 0:
            lo = max(0.0, points[-1][0] - 1 + GAP)
        if i == len(points) - 1:
            hi = min(1.0, points[0][0] + 1 - GAP)
    x = min(max(x, lo), max(lo, hi))
    new = (round(x, 5), round(min(max(y, 0.0), 1.0), 5))
    return points if new == points[i] else (*points[:i], new, *points[i + 1:])


def remove_point(points: Points, i: int, default: Points, periodic: bool = False) -> Points:
    """Take point ``i`` out. A curve keeps its two ends, and an end that is removed goes back to its corner."""
    if not periodic and i in (0, len(points) - 1):
        return (default[0], *points[1:]) if i == 0 else (*points[:-1], default[-1])
    rest = (*points[:i], *points[i + 1:])
    return default if len(rest) < 2 or (periodic and flat(rest)) else rest


# ---- histograms


def channel_histogram(img: np.ndarray, bins: int = 256) -> dict[str, np.ndarray]:
    """Counts for luma ("master") and each channel, scaled so that a usual peak is 1."""
    rgb = img[..., :3][img[..., 3] > 0.01]
    y = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    out = {}
    for name, v in (("master", y), ("red", rgb[:, 0]), ("green", rgb[:, 1]), ("blue", rgb[:, 2])):
        h = np.histogram(np.clip(v, 0, 1), bins, (0, 1))[0].astype(np.float32)
        out[name] = _scaled(h)
    return out


def quality_histogram(img: np.ndarray, kind: str, bins: int = 128) -> np.ndarray:
    """How much of the picture has each hue, luma or saturation."""
    rgb = np.clip(img[..., :3][img[..., 3] > 0.01], 0, 1)
    if not len(rgb):
        return np.zeros(bins, np.float32)
    mx, mn = rgb.max(-1), rgb.min(-1)
    c = mx - mn
    if kind == "lum":
        return _scaled(np.histogram(rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32), bins, (0, 1))[0].astype(np.float32))
    if kind == "sat":
        return _scaled(np.histogram(c / np.maximum(mx, 1e-6), bins, (0, 1))[0].astype(np.float32))
    k = np.maximum(c, 1e-6)
    r, g, b = rgb.T
    h = np.where(mx == r, ((g - b) / k) % 6, np.where(mx == g, (b - r) / k + 2, (r - g) / k + 4)) / 6
    return _scaled(np.histogram(h, bins, (0, 1), weights=c)[0].astype(np.float32))


def _scaled(h: np.ndarray) -> np.ndarray:
    top = np.percentile(h[h > 0], 99) if (h > 0).any() else 1.0
    return np.minimum(h / max(float(top), 1e-6), 1.0) ** 0.6


# ---- the widget


class CurveCanvas(QWidget):
    """Edits one curve. Others can be shown behind it."""

    edited = Signal(object, bool)  # points, done
    picked = Signal(int)  # selected point changed

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.points: Points = ((0.0, 0.0), (1.0, 1.0))
        self.default: Points = self.points
        self.periodic = False
        self.backdrop = "tone"  # "tone" "hue" "lum" "sat"
        self.effect = "tone"  # what the height means: "tone" "hue" "sat" "lum"
        self.line = LINES["master"]
        self.others: list[tuple[Points, str]] = []
        self.histogram: np.ndarray | None = None
        self.histogram_color = "text"
        self.index = -1
        self._drag: tuple[QPointF, tuple[float, float]] | None = None
        self._hover = -1
        self._settle = QTimer(self, singleShot=True, interval=450)
        self._settle.timeout.connect(lambda: self.edited.emit(self.points, True))
        self.setMinimumSize(140, 100)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setAccessibleName("Curve")

    def sizeHint(self) -> QSize:
        return QSize(320, 220)

    @property
    def busy(self) -> bool:
        return self._drag is not None or self._settle.isActive()

    def set_points(self, points: Points) -> None:
        if points != self.points:
            self.points = points
            if self.index >= len(points):
                self.select(-1)
            self.update()

    def select(self, i: int) -> None:
        if i != self.index:
            self.index = i
            self.picked.emit(i)
            self.update()

    def _change(self, points: Points, done: bool) -> None:
        self.points = points
        self.update()
        self.edited.emit(points, done)

    # ---- geometry
    def box(self) -> QRectF:
        return QRectF(self.rect()).adjusted(8, 8, -8, -8)

    def to_view(self, p) -> QPointF:
        b = self.box()
        return QPointF(b.left() + p[0] * b.width(), b.bottom() - p[1] * b.height())

    def from_view(self, q: QPointF) -> tuple[float, float]:
        b = self.box()
        return (q.x() - b.left()) / max(1, b.width()), (b.bottom() - q.y()) / max(1, b.height())

    def hit(self, pos: QPointF) -> int:
        best, dist = -1, 11.0
        for i, p in enumerate(self.points):
            d = (self.to_view(p) - pos)
            r = (d.x() ** 2 + d.y() ** 2) ** 0.5
            if r < dist:
                best, dist = i, r
        return best

    # ---- mouse and keys
    def mousePressEvent(self, e) -> None:
        self.setFocus()
        if e.button() != Qt.LeftButton:
            return
        i = self.hit(e.position())
        if i < 0:
            x, y = self.from_view(e.position())
            if not -0.02 <= x <= 1.02:
                return
            on = float(curve_eval(self.points, np.array([min(max(x, 0), 1)]), self.periodic)[0])
            # A press near the line adds the point on it, so nothing jumps.
            near = abs(on - y) * self.box().height() < 12
            pts, i = add_point(self.points, x, None if near else y, self.periodic)
            self._change(pts, False)
        self.select(i)
        self._drag = (e.position(), self.points[i])
        self.update()

    def mouseMoveEvent(self, e) -> None:
        if self._drag is None:
            i = self.hit(e.position())
            if i != self._hover:
                self._hover = i
                self.setCursor(Qt.SizeAllCursor if i >= 0 else Qt.CrossCursor)
                self.update()
            return
        start, at = self._drag
        k = 0.2 if e.modifiers() & Qt.ShiftModifier else 1.0
        b = self.box()
        d = e.position() - start
        x, y = at[0] + d.x() * k / b.width(), at[1] - d.y() * k / b.height()
        self._drag = (e.position(), (x, y))
        if e.modifiers() & Qt.ControlModifier:
            x = self.points[self.index][0]
        self._change(move_point(self.points, self.index, x, y, self.periodic), False)

    def mouseReleaseEvent(self, e) -> None:
        if self._drag is not None and e.button() == Qt.LeftButton:
            self._drag = None
            self.edited.emit(self.points, True)
            self.update()

    def mouseDoubleClickEvent(self, e) -> None:
        i = self.hit(e.position())
        if e.button() == Qt.LeftButton and i >= 0:
            self.remove(i)

    def contextMenuEvent(self, e) -> None:
        i = self.hit(QPointF(e.pos()))
        if i >= 0 and e.reason() == e.Reason.Mouse:
            self.remove(i)
            return
        m = QMenu(self)
        m.addAction("Remove point", lambda: self.remove(self.index)).setEnabled(self.index >= 0)
        m.addAction("Reset curve", self.reset).setEnabled(self.points != self.default)
        m.exec(e.globalPos())

    def remove(self, i: int) -> None:
        if 0 <= i < len(self.points):
            self._drag = None
            pts = remove_point(self.points, i, self.default, self.periodic)
            self.select(-1)
            self._change(pts, True)

    def reset(self) -> None:
        self.select(-1)
        self._change(self.default, True)

    def leaveEvent(self, _e) -> None:
        self._hover = -1
        self.update()

    def event(self, e) -> bool:
        if e.type() == QEvent.ShortcutOverride and self.index >= 0 and e.key() in (
            Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down, Qt.Key_Delete, Qt.Key_Backspace
        ):
            e.accept()
            return True
        return super().event(e)

    def keyPressEvent(self, e) -> None:
        step = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, 1), Qt.Key_Down: (0, -1)}.get(e.key())
        i = self.index
        if step and 0 <= i < len(self.points):
            k = 0.002 if e.modifiers() & Qt.ShiftModifier else 0.01
            x, y = self.points[i]
            self._change(move_point(self.points, i, x + step[0] * k, y + step[1] * k, self.periodic), False)
            self._settle.start()
        elif e.key() in (Qt.Key_Delete, Qt.Key_Backspace) and i >= 0:
            self.remove(i)
        elif e.key() in (Qt.Key_PageUp, Qt.Key_PageDown) and self.points:
            self.select((i + (1 if e.key() == Qt.Key_PageDown else -1)) % len(self.points))
        else:
            super().keyPressEvent(e)

    def focusInEvent(self, e) -> None:
        super().focusInEvent(e)
        self.update()

    def focusOutEvent(self, e) -> None:
        super().focusOutEvent(e)
        self.update()

    # ---- painting
    def _curve(self, points: Points) -> QPolygonF:
        b = self.box()
        n = max(2, int(b.width()))
        xs = np.linspace(0, 1, n)
        ys = np.clip(curve_eval(points, xs, self.periodic), 0, 1)
        return QPolygonF([QPointF(b.left() + x * b.width(), b.bottom() - y * b.height()) for x, y in zip(xs, ys, strict=True)])

    def _hue_brush(self, sat: float, val: float, alpha: float) -> QLinearGradient:
        b = self.box()
        g = QLinearGradient(b.left(), 0, b.right(), 0)
        for i in range(13):
            c = color("#000000")
            c.setRgbF(*colorsys.hsv_to_rgb((i / 12) % 1.0, sat, val), alpha)
            g.setColorAt(i / 12, c)
        return g

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        b = self.box()
        clip = QPainterPath()
        clip.addRoundedRect(b.adjusted(-0.5, -0.5, 0.5, 0.5), 3, 3)
        q.fillPath(clip, color("field"))
        if not self.isEnabled():
            q.setOpacity(0.4)
        q.save()
        q.setClipPath(clip)
        if self.backdrop == "hue":
            q.fillRect(b, self._hue_brush(0.75, 0.6, 0.30))
        elif self.backdrop in ("lum", "sat"):
            g = QLinearGradient(b.left(), 0, b.right(), 0)
            g.setColorAt(0, color("#000000", 90))
            g.setColorAt(1, color("#ffffff" if self.backdrop == "lum" else "accent", 46))
            q.fillRect(b, g)
        if self.histogram is not None:
            h = self.histogram
            path = QPainterPath(b.bottomLeft())
            for i, v in enumerate(h):
                path.lineTo(b.left() + (i + 0.5) / len(h) * b.width(), b.bottom() - float(v) * b.height() * 0.8)
            path.lineTo(b.bottomRight())
            path.closeSubpath()
            q.fillPath(path, self._hue_brush(0.7, 0.8, 0.38) if self.backdrop == "hue" else color(self.histogram_color, 34))
        grid = color("text", 20)
        q.setPen(QPen(grid, 1))
        cols = 6 if self.backdrop == "hue" else 4
        for i in range(1, cols):
            x = b.left() + b.width() * i / cols
            q.drawLine(QPointF(x, b.top()), QPointF(x, b.bottom()))
        for i in range(1, 4):
            y = b.top() + b.height() * i / 4
            q.setPen(QPen(color("text", 60) if self.backdrop != "tone" and i == 2 else grid, 1))
            q.drawLine(QPointF(b.left(), y), QPointF(b.right(), y))
        if self.backdrop == "tone":
            q.setPen(QPen(color("text", 38), 1, Qt.DashLine))
            q.drawLine(b.bottomLeft(), b.topRight())
        q.setBrush(Qt.NoBrush)
        for pts, c in self.others:
            q.setPen(QPen(color(c, 110), 1.2))
            q.drawPolyline(self._curve(pts))
        q.setPen(QPen(color(self.line), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        q.drawPolyline(self._curve(self.points))
        q.restore()
        q.setPen(QPen(color("accent_dim" if self.hasFocus() else "line"), 1))
        q.setBrush(Qt.NoBrush)
        q.drawPath(clip)
        shown = () if self.periodic and self.points == self.default else self.points
        for i, p in enumerate(shown):
            on = i == self.index
            r = 5.5 if on or i == self._hover else 4.5
            q.setPen(QPen(color("bg" if on else self.line), 1.6))
            q.setBrush(color("accent" if on else "field"))
            q.drawEllipse(self.to_view(p), r, r)


class _CurveTool(QWidget):
    """What both curve pages share: the canvas, the in and out numbers and the key button."""

    effect = ""
    pick_tip = ""

    def picked(self, rgb) -> None:
        raise NotImplementedError

    def __init__(self, target: GradeTarget):
        super().__init__()
        self.target = target
        self.param = ""
        self.canvas = CurveCanvas()
        self.keys = KeyNav()
        self.x = NumberField(0, 0, 1, 1 / 255, factor=255.0, decimals=0, prefix="In")
        self.y = NumberField(0, 0, 1, 1 / 255, factor=255.0, decimals=0, prefix="Out")
        for f, name in ((self.x, "Point input"), (self.y, "Point output")):
            f.setFixedWidth(76)
            f.setAccessibleName(name)
            f.edited.connect(self._typed)
        self.reset_button = QToolButton()
        self.reset_button.setIcon(icon("reset"))
        self.reset_button.setToolTip("Reset this curve")
        self.reset_button.clicked.connect(self.canvas.reset)
        self.pick_button = picker_for(target).button("eyedropper", self.pick_tip, self.picked)
        self.top = QHBoxLayout()
        self.top.setSpacing(4)
        self.bottom = QHBoxLayout()
        self.bottom.setSpacing(6)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 0, 4, 0)
        lay.setSpacing(4)
        lay.addLayout(self.top)
        lay.addWidget(self.canvas, 1)
        lay.addLayout(self.bottom)
        self.canvas.edited.connect(self._edited)
        self.canvas.picked.connect(lambda _i: self._numbers())
        self.keys.toggled.connect(lambda: target.toggle_key(self.effect, [self.param]))
        self.keys.go.connect(lambda s: target.go_to_key(self.effect, [self.param], s))
        target.base_changed.connect(self.histogram_soon)
        self._hist_grade = None

    def _edited(self, points: Points, done: bool) -> None:
        self.target.set(self.effect, {self.param: points}, "Curve", merge=f"grade.{self.effect}.{self.param}")
        if done:
            self.target.session.end_merge()
        self._numbers()

    def _typed(self, _v, done: bool) -> None:
        i = self.canvas.index
        if i >= 0:
            pts = move_point(self.canvas.points, i, self.x.value(), self.y.value(), self.canvas.periodic)
            self.canvas.set_points(pts)
            self._edited(pts, done)

    def _numbers(self) -> None:
        i = self.canvas.index
        on = 0 <= i < len(self.canvas.points)
        for f, k in ((self.x, 0), (self.y, 1)):
            f.setEnabled(on)
            if on and not f.busy:
                f.set_value(self.canvas.points[i][k])

    def refresh(self) -> None:
        t = self.target
        v = t.value(self.effect, self.param)
        if v is not None and not self.canvas.busy:
            self.canvas.set_points(tuple((float(a), float(b)) for a, b in v))
        frames, f = t.key_frames(self.effect, [self.param]), t.frame
        self.keys.set_state(bool(frames), t.has_key(self.effect, [self.param]), any(k < f for k in frames), any(k > f for k in frames))
        self._numbers()
        self.reset_button.setEnabled(self.canvas.points != self.canvas.default)
        n = t.node
        key = (n.inputs, t.base is None, [x for x in t.shown.nodes if x.id in graph.ancestors(t.shown, n.id)])
        if key != self._hist_grade:
            self._hist_grade = key
            self.histogram_soon()

    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.target.wake()
        self._hist_grade = None
        self.refresh()

    def histogram_soon(self) -> None:
        """Measure the picture that comes into this node."""
        t = self.target
        if not self.isVisible():
            return
        if t.base is None:
            self._got_histogram({})
            return
        src = t.node.inputs[0]
        job = None if src == "input" else t.graded(graph.upto(t.shown, src), t.frame)
        base = t.base
        t.worker.run(f"histogram {self.effect}", lambda: self.measure(job() if job else base), self._got_histogram)

    def measure(self, img: np.ndarray) -> dict:
        raise NotImplementedError

    def _got_histogram(self, h: dict) -> None:
        self._hists = h
        self.canvas.histogram = h.get(self.histogram_name())
        self.canvas.update()

    def histogram_name(self) -> str:
        return self.param


class ToneCurves(_CurveTool):
    """Custom curves for the picture as a whole and each channel."""

    effect = "color.curves"
    pick_tip = "Pick a place in the viewer to add a point at its level"

    def __init__(self, target: GradeTarget):
        super().__init__(target)
        self.param = "master"
        self._hists: dict = {}
        self.buttons: dict[str, QPushButton] = {}
        group = QButtonGroup(self)
        for pid, text, tip in (("master", "All", "All channels together"), ("red", "Red", ""), ("green", "Green", ""), ("blue", "Blue", "")):
            b = QPushButton(text, checkable=True)
            b.setToolTip(tip)
            if pid != "master":
                b.setStyleSheet(f"QPushButton {{ color: {LINES[pid]}; }}")
            b.clicked.connect(lambda _=False, p=pid: self.show_channel(p))
            group.addButton(b)
            self.buttons[pid] = b
            self.top.addWidget(b)
        self.top.addStretch(1)
        self.top.addWidget(self.pick_button)
        self.top.addWidget(self.keys)
        self.top.addWidget(self.reset_button)
        self.keep = BoolField(False)
        self.keep.setAccessibleName("Keep colour strength")
        self.keep.setToolTip("The All curve then changes brightness only. Without this, a steep curve also makes colours stronger.")
        self.keep.edited.connect(lambda v, _d: target.set(self.effect, {"keep_color": bool(v)}, "Curve mode"))
        self.bottom.addWidget(self.x)
        self.bottom.addWidget(self.y)
        self.bottom.addStretch(1)
        self.keep_label = QLabel("Keep colour strength")
        self.keep_label.setProperty("role", "dim")
        self.bottom.addWidget(self.keep)
        self.bottom.addWidget(self.keep_label)
        self.show_channel("master")

    def picked(self, rgb) -> None:
        c = self.canvas
        level = {"red": rgb[0], "green": rgb[1], "blue": rgb[2]}.get(self.param, 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])
        near = next((i for i, p in enumerate(c.points) if abs(p[0] - level) < 0.03), None)
        if near is not None:
            c.select(near)  # a drag over one tone must not leave a row of points
            return
        pts, i = add_point(c.points, level)
        c.set_points(pts)
        c.select(i)
        self._edited(pts, False)

    def show_channel(self, pid: str) -> None:
        self.param = pid
        self.buttons[pid].setChecked(True)
        self.canvas.line = LINES[pid]
        self.canvas.histogram_color = LINES[pid]
        self.canvas.histogram = self._hists.get(pid)
        self.canvas.select(-1)
        self.keep.setVisible(pid == "master")
        self.keep_label.setVisible(pid == "master")
        self.refresh()

    def refresh(self) -> None:
        self.canvas.others = [(tuple(v), LINES[p]) for p in LINES if p != self.param
                              for v in (self.target.value(self.effect, p),) if v is not None and tuple(v) != self.canvas.default]
        super().refresh()
        self.keep.set_value(bool(self.target.value(self.effect, "keep_color")))
        self.canvas.update()

    def measure(self, img: np.ndarray) -> dict:
        return channel_histogram(img)


class HueCurves(_CurveTool):
    """Curves that pick colours by hue, brightness or strength."""

    effect = "color.hue_curves"
    pick_tip = "Pick a colour in the viewer to add points around it"
    KINDS = (("hue_hue", "Hue by hue", "hue"), ("hue_sat", "Saturation by hue", "hue"), ("hue_lum", "Brightness by hue", "hue"),
             ("lum_sat", "Saturation by brightness", "lum"), ("sat_sat", "Saturation by saturation", "sat"))

    def __init__(self, target: GradeTarget):
        super().__init__(target)
        self._hists = {}
        self.canvas.default = ((0.0, 0.5), (1.0, 0.5))
        self.canvas.points = self.canvas.default
        self.kind = ChoiceField([(k, label) for k, label, _ in self.KINDS], "hue_hue")
        self.kind.setAccessibleName("Curve kind")
        self.kind.edited.connect(lambda v, _d: self.show_kind(v))
        self.kind.setSizeAdjustPolicy(ChoiceField.AdjustToContents)
        self.top.addWidget(self.kind)
        self.top.addStretch(1)
        self.top.addWidget(self.pick_button)
        self.top.addWidget(self.keys)
        self.top.addWidget(self.reset_button)
        self.bottom.addWidget(self.x)
        self.bottom.addWidget(self.y)
        self.bottom.addStretch(1)
        self.swatches: list[QToolButton] = []
        for name, h in HUES:
            b = QToolButton()
            b.setFixedSize(20, 20)
            b.setToolTip(f"Add a point for {name.lower()}")
            b.setAccessibleName(f"Add a point for {name.lower()}")
            c = color("#000000")
            c.setHsvF(h, 0.62, 0.86)
            b.setStyleSheet(f"QToolButton {{ background: {c.name()}; border: 2px solid {color('panel').name()}; border-radius: 9px; }}"
                            f"QToolButton:hover, QToolButton:focus {{ border-color: {color('focus').name()}; }}")
            b.clicked.connect(lambda _=False, h=h: self.sample(h))
            self.swatches.append(b)
            self.bottom.addWidget(b)
        self.show_kind("hue_hue")

    def show_kind(self, pid: str) -> None:
        self.param = pid
        self.kind.set_value(pid)
        axis = next(a for k, _l, a in self.KINDS if k == pid)
        self.canvas.backdrop = axis
        self.canvas.periodic = axis == "hue"
        self.canvas.line = "#f0eee8"
        self.canvas.histogram = self._hists.get(axis)
        self.canvas.select(-1)
        for b in self.swatches:
            b.setVisible(axis == "hue")
        self.x.factor, self.x.unit = (360.0, "deg") if axis == "hue" else (100.0, "%")
        self.x.step, self.y.step = 1 / self.x.factor, 0.005
        self.y.factor, self.y.unit = 100.0, "%"
        self.refresh()

    def picked(self, rgb) -> None:
        r, g, b = (min(max(x, 0.0), 1.0) for x in rgb)
        h, sat, _v = colorsys.rgb_to_hsv(r, g, b)
        c = self.canvas
        x = {"hue": h, "lum": 0.2126 * r + 0.7152 * g + 0.0722 * b, "sat": sat}[c.backdrop]
        gap = 0.06 if c.periodic else 0.03
        near = next((i for i, p in enumerate(c.points) if min(abs(p[0] - x), 1 - abs(p[0] - x) if c.periodic else 1) < gap), None)
        if near is not None and c.points != c.default:
            c.select(near)
        elif c.periodic:
            if sat > 0.05:
                self.sample(h)
        else:
            pts, i = add_point(c.points, x)
            c.set_points(pts)
            c.select(i)
            self._edited(pts, False)

    def sample(self, hue: float, spread: float = 1 / 9) -> None:
        """Three points around a hue, the middle one selected, ready to drag."""
        c = self.canvas
        if not c.periodic:
            return
        pts, _ = add_point(c.points, hue, None, True)
        if not flat(c.points):
            for side in (-spread, spread):
                pts, _ = add_point(pts, hue + side, None, True)
        c.points = pts
        i = min(range(len(pts)), key=lambda k: min(abs(pts[k][0] - hue), 1 - abs(pts[k][0] - hue)))
        c.select(i)
        c.edited.emit(pts, True)
        c.update()

    def measure(self, img: np.ndarray) -> dict:
        return {k: quality_histogram(img, k) for k in ("hue", "lum", "sat")}

    def histogram_name(self) -> str:
        return self.canvas.backdrop


__all__ = ["CurveCanvas", "HueCurves", "ToneCurves", "add_point", "channel_histogram", "move_point", "quality_histogram",
           "remove_point"]
