"""Our own line icons, as SVG path data on a 20 x 20 grid. Add yours here, sorted by name."""

from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

from .theme import C

# Tiny path language: M x y, L x y, C x1 y1 x2 y2 x y, Z, O cx cy r (circle). A leading "F" fills.
ICONS = {
    "add": "M 10 4 L 10 16 M 4 10 L 16 10",
    "close": "M 5 5 L 15 15 M 15 5 L 5 15",
    "end": "F M 5 5 L 12 10 L 5 15 Z M 14 5 L 15.5 5 L 15.5 15 L 14 15 Z",
    "pause": "F M 5.5 4.5 L 8.5 4.5 L 8.5 15.5 L 5.5 15.5 Z M 11.5 4.5 L 14.5 4.5 L 14.5 15.5 L 11.5 15.5 Z",
    "play": "F M 6 4 L 16 10 L 6 16 Z",
    "start": "F M 15 5 L 8 10 L 15 15 Z M 4.5 5 L 6 5 L 6 15 L 4.5 15 Z",
}


def _path(data: str) -> tuple[QPainterPath, bool]:
    parts = data.split()
    fill = parts[0] == "F"
    if fill:
        parts = parts[1:]
    p, i = QPainterPath(), 0
    count = {"M": 2, "L": 2, "C": 6, "O": 3, "Z": 0}
    while i < len(parts):
        op = parts[i]
        n = [float(x) for x in parts[i + 1 : i + 1 + count[op]]]
        i += 1 + count[op]
        if op == "M":
            p.moveTo(*n)
        elif op == "L":
            p.lineTo(*n)
        elif op == "C":
            p.cubicTo(*n)
        elif op == "O":
            p.addEllipse(QPointF(n[0], n[1]), n[2], n[2])
        else:
            p.closeSubpath()
    return p, fill


@lru_cache(maxsize=512)
def pixmap(name: str, size: int = 20, colour: str = C["text"], ratio: float = 2.0) -> QPixmap:
    pm = QPixmap(int(size * ratio), int(size * ratio))
    pm.fill(Qt.transparent)
    q = QPainter(pm)
    q.setRenderHint(QPainter.Antialiasing)
    q.setWindow(QRectF(0, 0, 20, 20).toRect())
    path, fill = _path(ICONS[name])
    if fill:
        q.fillPath(path, QColor(colour))
    else:
        q.strokePath(path, QPen(QColor(colour), 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    q.end()
    pm.setDevicePixelRatio(ratio)
    return pm


def icon(name: str, size: int = 20) -> QIcon:
    ic = QIcon(pixmap(name, size))
    ic.addPixmap(pixmap(name, size, C["text_faint"]), QIcon.Disabled)
    return ic
