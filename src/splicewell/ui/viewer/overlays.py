"""Things drawn on the program picture that can be dragged: ``services.overlays``.

Any panel may ``register`` an :class:`Overlay`. All positions are picture coordinates: timeline pixels
from the top left, whatever the zoom, pan or preview quality.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QPainter


@dataclass(frozen=True, slots=True)
class ViewTransform:
    """Where the picture sits in the widget."""

    width: int  # timeline size
    height: int
    scale: float  # widget pixels for one picture pixel
    x: float  # widget position of the picture's top left
    y: float

    def to_widget(self, x: float, y: float) -> QPointF:
        return QPointF(self.x + x * self.scale, self.y + y * self.scale)

    def to_picture(self, p: QPointF) -> tuple[float, float]:
        return (p.x() - self.x) / self.scale, (p.y() - self.y) / self.scale

    def rect(self) -> QRectF:
        return QRectF(self.x, self.y, self.width * self.scale, self.height * self.scale)


class Overlay:
    """Subclass and register. ``paint`` gets a painter in widget coordinates.

    ``press`` returns True to take the drag: ``move`` and ``release`` follow. Make one undo step by
    passing one ``merge`` key to the session while dragging and ``session.end_merge()`` on release.
    """

    z = 0  # higher is drawn later and asked first

    def visible(self) -> bool:
        return True

    def paint(self, painter: QPainter, view: ViewTransform) -> None: ...

    def press(self, x: float, y: float, view: ViewTransform, mods: Qt.KeyboardModifier) -> bool:
        return False

    def move(self, x: float, y: float, view: ViewTransform, mods: Qt.KeyboardModifier) -> None: ...

    def release(self) -> None: ...

    def double_click(self, x: float, y: float, view: ViewTransform) -> bool:
        return False

    def key(self, key: int) -> bool:
        return False

    def cursor(self, x: float, y: float, view: ViewTransform) -> Qt.CursorShape | None:
        """The pointer to show at this place, or None when nothing here can be dragged."""
        return None


class OverlayManager(QObject):
    changed = Signal()  # repaint, please
    mode_changed = Signal(str)
    picking_changed = Signal(bool)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._items: list[Overlay] = []
        self._grabbed: Overlay | None = None
        self._pick: Callable[[tuple[float, float, float]], None] | None = None
        self._pick_live = False
        self.mode = "transform"  # which built-in handles show: see handles.MODES
        self.enabled = True

    # ---- for everyone
    def register(self, overlay: Overlay) -> Overlay:
        if overlay not in self._items:
            self._items.append(overlay)
            self._items.sort(key=lambda o: o.z)
            self.changed.emit()
        return overlay

    def remove(self, overlay: Overlay) -> None:
        if overlay in self._items:
            self._items.remove(overlay)
            if self._grabbed is overlay:
                self._grabbed = None
            self.changed.emit()

    def update(self) -> None:
        self.changed.emit()

    def set_mode(self, mode: str) -> None:
        if mode != self.mode:
            self.mode = mode
            self.mode_changed.emit(mode)
            self.changed.emit()

    def pick_color(self, callback: Callable[[tuple[float, float, float]], None], live: bool = False) -> None:
        """Next click on the picture calls back with (r, g, b) 0..1. ``live`` keeps calling through a drag.

        Escape cancels, and the callback is then never called.
        """
        self._pick, self._pick_live = callback, live
        self.picking_changed.emit(True)
        self.changed.emit()

    def cancel_pick(self) -> None:
        if self._pick is not None:
            self._pick = None
            self.picking_changed.emit(False)
            self.changed.emit()

    @property
    def picking(self) -> bool:
        return self._pick is not None

    # ---- for the viewer
    def picked(self, rgb: tuple[float, float, float], final: bool) -> None:
        fn = self._pick
        if fn is None or not (final or self._pick_live):
            return
        if final:
            self.cancel_pick()
        fn(rgb)

    @property
    def grabbed(self) -> bool:
        return self._grabbed is not None

    def _shown(self) -> list[Overlay]:
        return [o for o in self._items if o.visible()] if self.enabled else []

    def paint(self, painter: QPainter, view: ViewTransform) -> None:
        for o in self._shown():
            painter.save()
            o.paint(painter, view)
            painter.restore()

    def press(self, x: float, y: float, view: ViewTransform, mods) -> bool:
        for o in reversed(self._shown()):
            if o.press(x, y, view, mods):
                self._grabbed = o
                self.changed.emit()
                return True
        return False

    def move(self, x: float, y: float, view: ViewTransform, mods) -> None:
        if self._grabbed is not None:
            self._grabbed.move(x, y, view, mods)
            self.changed.emit()

    def release(self) -> None:
        o, self._grabbed = self._grabbed, None
        if o is not None:
            o.release()
            self.changed.emit()

    def double_click(self, x: float, y: float, view: ViewTransform) -> bool:
        return any(o.double_click(x, y, view) for o in reversed(self._shown()))

    def key(self, key: int) -> bool:
        return any(o.key(key) for o in reversed(self._shown()))

    def cursor(self, x: float, y: float, view: ViewTransform):
        for o in reversed(self._shown()):
            c = o.cursor(x, y, view)
            if c is not None:
                return c
        return None
