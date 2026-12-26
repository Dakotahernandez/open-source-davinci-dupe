"""Picking a colour from the viewer as it comes into the current node, before the node changes it."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QToolButton

from ...effects import registry
from ...engine.cpu import run_effects
from ...engine.plan import fx_plans
from . import graph
from .secondary import tool_button
from .target import ORDER, GradeTarget

RGB = tuple[float, float, float]


def node_input(target: GradeTarget) -> np.ndarray | None:
    """The small picture that comes into the current node."""
    if target.base is None:
        return None
    src = target.node.inputs[0]
    return target.base if src == "input" else target.graded(graph.upto(target.shown, src), target.frame)()


def sample(img: np.ndarray, u: float, v: float) -> RGB | None:
    """The average of a few pixels around a place given as parts of the picture. None outside it."""
    h, w = img.shape[:2]
    if not (0 <= u < 1 and 0 <= v < 1):
        return None
    x, y = int(u * w), int(v * h)
    box = img[max(y - 1, 0): y + 2, max(x - 1, 0): x + 2].reshape(-1, 4)
    box = box[box[:, 3] > 0.05]
    return tuple(float(c) for c in box[:, :3].mean(0)) if len(box) else None


def neutral_balance(rgb: RGB) -> tuple[float, float]:
    """The warmth and tint that turn ``rgb`` into a grey."""
    from scipy.optimize import minimize

    from ...color.white import DISPLAY_GAMMA, balance_matrix

    lin = np.clip(np.array(rgb, float), 1e-4, None) ** DISPLAY_GAMMA

    def off(p) -> float:
        x = np.clip(np.asarray(balance_matrix(p[0], p[1])) @ lin, 1e-9, None)
        x = x / x.sum()
        return float(((x - 1 / 3) ** 2).sum() * 1e4 + 1e-7 * (p[0] ** 2 + p[1] ** 2))

    best = minimize(off, (0.0, 0.0), method="Nelder-Mead", options={"xatol": 0.05, "fatol": 1e-7, "maxiter": 400}).x
    return tuple(float(np.clip(round(v, 1), -100, 100)) for v in best)


def before_primaries(target: GradeTarget, rgb: RGB) -> RGB:
    """A picked colour after the effects that run before the wheels in this node."""
    first = tuple(e for e in target.node.effects if e.type in ORDER[: ORDER.index("color.primaries")] and registry.get(e.type))
    if not first:
        return rgb
    out = run_effects(np.array([[[*rgb, 1.0]]], np.float32), fx_plans(first, target.frame), target.base_ctx)
    return tuple(float(c) for c in out[0, 0, :3])


def _make_overlay(picker: Picker):
    from ..viewer.overlays import Overlay

    class PickOverlay(Overlay):
        z = 100

        def visible(self) -> bool:
            return picker.on

        def press(self, x, y, view, mods) -> bool:
            picker.at(x, y)
            return True

        def move(self, x, y, view, mods) -> None:
            picker.at(x, y)

        def release(self) -> None:
            picker.stop()

        def key(self, key: int) -> bool:
            if key == Qt.Key_Escape:
                picker.stop()
                return True
            return False

        def cursor(self, x, y, view):
            return Qt.CrossCursor

    return PickOverlay()


class Picker(QObject):
    """One for the grade page, see :func:`picker_for`. ``available`` is False where there is no viewer."""

    changed = Signal(object)  # the owner that is picking now, or None

    def __init__(self, target: GradeTarget):
        super().__init__(target)
        self.target = target
        self.owner: object = None
        self._then: Callable[[RGB], None] | None = None
        self._img: np.ndarray | None = None
        self.overlays = getattr(target.services, "overlays", None)
        self.available = hasattr(self.overlays, "register")
        if self.available:
            self.overlays.register(_make_overlay(self))

    @property
    def on(self) -> bool:
        return self._then is not None

    def start(self, owner: object, then: Callable[[RGB], None]) -> None:
        """The next press on the picture calls ``then``, and again while it is dragged."""
        self._img = node_input(self.target)
        if self._img is None:
            self.stop()
            return
        self.owner, self._then = owner, then
        self.target.session.status.emit("Click or drag on the picture to pick a colour. Escape stops.")
        self.changed.emit(owner)
        self.overlays.update()

    def stop(self) -> None:
        if self.on:
            self.owner = self._then = self._img = None
            self.target.session.end_merge()
            self.changed.emit(None)
            self.overlays.update()

    def at(self, x: float, y: float) -> None:
        """A press or drag at timeline pixels ``x, y``."""
        rgb = sample(self._img, *self._place(x, y)) if self.on else None
        if rgb is not None:
            self._then(rgb)

    def _place(self, x: float, y: float) -> tuple[float, float]:
        from ..viewer.geometry import place

        s = self.target.session
        tl, c = s.timeline, self.target.clip
        pl = place(s.project, tl, c, s.playhead) if c is not None and c.kind != "adjustment" else None
        return pl.to_source(x, y) if pl is not None else (x / tl.width, y / tl.height)

    def button(self, glyph: str, tip: str, then: Callable[[RGB], None]) -> QToolButton:
        """A button that is down while its pick is on."""
        b = tool_button(glyph, tip, checkable=True)
        b.clicked.connect(lambda on: self.start(b, then) if on else self.stop())
        b.setVisible(self.available)
        self.changed.connect(lambda owner: b.setChecked(owner is b))
        return b


def picker_for(target: GradeTarget) -> Picker:
    p = getattr(target, "_picker", None)
    if p is None:
        p = target._picker = Picker(target)
    return p
