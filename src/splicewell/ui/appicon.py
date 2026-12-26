"""The app's own icon, drawn in code: two strips of film meeting at a slanted cut."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPainterPath, QPixmap, QPolygonF

SIZES = (16, 24, 32, 48, 64, 128, 256)


def icon_image(size: int) -> QImage:
    """The icon at ``size`` pixels square."""
    img = QImage(size, size, QImage.Format_ARGB32)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(size / 100, size / 100)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#1d2024"))
    p.drawRoundedRect(QRectF(3, 3, 94, 94), 21, 21)
    strip = QPainterPath()
    strip.addRoundedRect(QRectF(13, 30, 74, 40), 7, 7)
    p.setClipPath(strip)
    gap = 0 if size < 24 else 2.2
    p.setBrush(QColor("#5f8db8"))
    p.drawPolygon(QPolygonF([QPointF(13, 30), QPointF(60 - gap, 30), QPointF(44 - gap, 70), QPointF(13, 70)]))
    p.setBrush(QColor("#e8a33d"))
    p.drawPolygon(QPolygonF([QPointF(60 + gap, 30), QPointF(87, 30), QPointF(87, 70), QPointF(44 + gap, 70)]))
    if size >= 32:  # the holes along the film's edges turn to mush when smaller
        p.setBrush(QColor("#1d2024"))
        for x in (19, 30, 65, 76):
            for y in (34.5, 61.0):
                p.drawRoundedRect(QRectF(x, y, 5, 4.5), 1.2, 1.2)
    p.setClipping(False)
    p.setBrush(QColor("#e6e4df"))  # the playhead, on the cut
    p.drawPolygon(QPolygonF([QPointF(45, 15), QPointF(59, 15), QPointF(59, 21), QPointF(52, 28), QPointF(45, 21)]))
    if size >= 32:
        p.drawRoundedRect(QRectF(51, 24, 2, 58), 1, 1)
    p.end()
    return img


def app_icon() -> QIcon:
    icon = QIcon()
    for s in SIZES:
        icon.addPixmap(QPixmap.fromImage(icon_image(s)))
    return icon
