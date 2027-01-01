"""Pointer shapes that say what a press will do. Drawn here, so they look the same on every system."""

from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QCursor, QPainter, QPainterPath, QPen, QPixmap


def _arrow(p: QPainterPath, x: float, y: float, d: float) -> None:
    """A small triangle pointing left (d < 0) or right."""
    p.moveTo(x, y)
    p.lineTo(x - 5 * d, y - 4)
    p.lineTo(x - 5 * d, y + 4)
    p.closeSubpath()


def _shape(name: str) -> tuple[QPainterPath, QPainterPath]:
    """(stroked lines, filled parts) on a 24 x 24 grid with the hot spot in the middle."""
    s, f = QPainterPath(), QPainterPath()

    def bracket(x: float, d: float, h: float = 7) -> None:
        s.moveTo(x + 3 * d, 12 - h)
        s.lineTo(x, 12 - h)
        s.lineTo(x, 12 + h)
        s.lineTo(x + 3 * d, 12 + h)

    if name in ("trim_in", "ripple_in"):
        bracket(12, 1)
        _arrow(f, 3, 12, -1)
        _arrow(f, 22, 12, 1)
    elif name in ("trim_out", "ripple_out"):
        bracket(12, -1)
        _arrow(f, 2, 12, -1)
        _arrow(f, 21, 12, 1)
    elif name == "roll":
        bracket(10, -1)
        bracket(14, 1)
        _arrow(f, 1, 12, -1)
        _arrow(f, 23, 12, 1)
    elif name == "slip":
        s.addRect(5, 6, 14, 12)
        _arrow(f, 7, 12, -1)
        _arrow(f, 17, 12, 1)
    elif name == "slide":
        s.addRect(8, 6, 8, 12)
        _arrow(f, 1, 12, -1)
        _arrow(f, 23, 12, 1)
    elif name == "razor":
        s.moveTo(12, 2)
        s.lineTo(12, 22)
        f.addRect(13.5, 6, 7, 9)
    elif name == "key":
        f.moveTo(12, 7)
        f.lineTo(17, 12)
        f.lineTo(12, 17)
        f.lineTo(7, 12)
        f.closeSubpath()
    if name.startswith("ripple"):  # a wavy line under it: what follows moves too
        s.moveTo(5, 22)
        s.cubicTo(8, 19, 10, 24, 12, 22)
        s.cubicTo(14, 19, 16, 24, 19, 22)
    return s, f


@lru_cache(maxsize=32)
def cursor(name: str) -> QCursor:
    plain = {"arrow": Qt.CursorShape.ArrowCursor, "hand": Qt.CursorShape.OpenHandCursor, "grab": Qt.CursorShape.ClosedHandCursor,
             "zoom": Qt.CursorShape.CrossCursor, "level": Qt.CursorShape.SizeVerCursor, "point": Qt.CursorShape.PointingHandCursor,
             "size": Qt.CursorShape.SizeHorCursor, "no": Qt.CursorShape.ForbiddenCursor}
    if name in plain:
        return QCursor(plain[name])
    pm = QPixmap(48, 48)
    pm.fill(Qt.GlobalColor.transparent)
    q = QPainter(pm)
    q.setRenderHint(QPainter.RenderHint.Antialiasing)
    q.scale(2, 2)
    lines, solid = _shape(name)
    edge = QPen(QColor(0, 0, 0, 210), 3.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    q.setPen(edge)
    q.drawPath(lines)
    q.drawPath(solid)
    q.setPen(QPen(QColor("white"), 1.5))
    q.drawPath(lines)
    q.setPen(Qt.PenStyle.NoPen)
    q.setBrush(QColor("white"))
    q.drawPath(solid)
    q.end()
    pm.setDevicePixelRatio(2)
    return QCursor(pm, 12, 12)


__all__ = ["cursor"]
