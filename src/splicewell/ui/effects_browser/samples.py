"""The small pictures that previews are made from. Drawn here, so nothing is shipped or borrowed."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF


def _start(w: int, h: int) -> tuple[QImage, QPainter]:
    img = QImage(w, h, QImage.Format_RGBA32FPx4_Premultiplied)
    img.fill(0)
    q = QPainter(img)
    q.setRenderHint(QPainter.Antialiasing)
    q.scale(w / 320, h / 180)  # everything below is drawn on a 320 x 180 sheet
    q.setPen(Qt.NoPen)
    return img, q


def _done(img: QImage, q: QPainter) -> np.ndarray:
    q.end()
    a = np.frombuffer(img.constBits(), np.float32).reshape(img.height(), img.width(), 4).copy()
    al = a[..., 3:4]
    np.divide(a[..., :3], al, out=a[..., :3], where=al > 1e-5)
    a.setflags(write=False)
    return a


def _sky(q: QPainter, *stops: tuple[float, str], bottom: float = 180) -> None:
    g = QLinearGradient(0, 0, 0, bottom)
    for t, c in stops:
        g.setColorAt(t, QColor(c))
    q.fillRect(QRectF(0, 0, 320, bottom), g)


def _hills(q: QPainter, base: float, height: float, colour: str, freq: float, phase: float) -> None:
    p = QPainterPath(QPointF(0, 180))
    for x in range(0, 325, 5):
        y = base - height * (0.5 + 0.32 * math.sin(x * freq + phase) + 0.18 * math.sin(x * freq * 2.3 + phase * 1.7))
        p.lineTo(x, y)
    p.lineTo(320, 180)
    q.fillPath(p, QColor(colour))


@lru_cache(16)
def lake(w: int, h: int) -> np.ndarray:
    """Morning on a lake with a red sail: soft gradients, hard edges, bright, dark and saturated parts."""
    img, q = _start(w, h)
    _sky(q, (0, "#4f86a8"), (0.55, "#a9c3bf"), (1, "#f0cf9e"), bottom=112)
    q.setBrush(QColor("#fff3cf"))
    q.drawEllipse(QPointF(232, 62), 15, 15)
    q.setBrush(QColor(255, 243, 207, 50))
    q.drawEllipse(QPointF(232, 62), 27, 27)
    _hills(q, 112, 60, "#7d97a3", 0.021, 0.6)
    _hills(q, 114, 38, "#4e6f76", 0.034, 2.1)
    _hills(q, 114, 18, "#2d4a49", 0.06, 4.0)
    g = QLinearGradient(0, 112, 0, 180)
    for t, c in ((0, "#c9bd9b"), (0.25, "#6d9a9e"), (1, "#234c5a")):
        g.setColorAt(t, QColor(c))
    q.fillRect(QRectF(0, 112, 320, 68), g)
    for i in range(17):  # light on the water
        y = 115 + i * 3.4
        n = 26 - i * 0.7
        q.fillRect(QRectF(232 - n / 2 + 7 * math.sin(i * 2.1), y, n * (0.55 + 0.45 * math.sin(i * 1.3) ** 2), 1.2), QColor(255, 236, 190, 190 - i * 8))
    q.setBrush(QColor("#d94f38"))
    q.drawPolygon(QPolygonF([QPointF(101, 66), QPointF(101, 130), QPointF(138, 130)]))
    q.setBrush(QColor("#f4e9d2"))
    q.drawPolygon(QPolygonF([QPointF(97, 74), QPointF(97, 130), QPointF(76, 130)]))
    q.setBrush(QColor("#3a2620"))
    q.drawPolygon(QPolygonF([QPointF(68, 133), QPointF(146, 133), QPointF(133, 146), QPointF(82, 146)]))
    q.setPen(QPen(QColor("#3a2620"), 2))
    q.drawLine(QPointF(99, 62), QPointF(99, 134))
    q.setPen(Qt.NoPen)
    q.fillRect(QRectF(80, 148, 56, 2), QColor(20, 30, 34, 120))
    q.fillRect(QRectF(90, 153, 42, 1.6), QColor(217, 79, 56, 110))
    return _done(img, q)


@lru_cache(16)
def town(w: int, h: int) -> np.ndarray:
    """A street of houses at night, the second picture of a transition."""
    img, q = _start(w, h)
    _sky(q, (0, "#1b1b3a"), (0.6, "#51365f"), (1, "#b0566a"))
    q.setBrush(QColor("#f5e6c8"))
    q.drawEllipse(QPointF(70, 42), 13, 13)
    for i in range(26):
        q.setBrush(QColor(255, 255, 255, 90 + i * 37 % 130))
        q.drawEllipse(QPointF(i * 97 % 320, i * 41 % 70), 0.8, 0.8)
    x = -6
    for i, (bw, bh) in enumerate(((44, 70), (36, 98), (52, 60), (40, 84), (34, 112), (56, 72), (42, 92), (50, 64))):
        q.fillRect(QRectF(x, 164 - bh, bw, bh + 16), QColor(("#2b2440", "#38294b", "#241f38")[i % 3]))
        q.setBrush(QColor("#1d1930"))
        q.drawPolygon(QPolygonF([QPointF(x - 3, 164 - bh), QPointF(x + bw / 2, 164 - bh - 16), QPointF(x + bw + 3, 164 - bh)]))
        for r in range(int(bh // 20)):
            for c in range(int(bw // 14)):
                if (i * 7 + r * 5 + c * 3) % 4:
                    q.fillRect(QRectF(x + 6 + c * 13, 164 - bh + 9 + r * 19, 6, 9), QColor("#f7b84e" if (r + c + i) % 3 else "#fbe3a6"))
        x += bw
    q.fillRect(QRectF(0, 164, 320, 16), QColor("#14121f"))
    return _done(img, q)


@lru_cache(16)
def green(w: int, h: int) -> np.ndarray:
    """A potted plant and a cup before a green screen, for keying effects."""
    img, q = _start(w, h)
    _sky(q, (0, "#2fb457"), (1, "#249a48"))
    q.setBrush(QColor("#c96a3c"))
    q.drawPolygon(QPolygonF([QPointF(116, 112), QPointF(204, 112), QPointF(192, 180), QPointF(128, 180)]))
    q.setBrush(QColor("#e08a55"))
    q.drawRoundedRect(QRectF(110, 104, 100, 16), 3, 3)
    for a, n, c in ((-62, 66, "#efb7c2"), (-24, 84, "#d86a86"), (12, 90, "#efb7c2"), (48, 70, "#d86a86"), (80, 50, "#f3d6c0")):
        q.save()
        q.translate(160, 108)
        q.rotate(a)
        q.setBrush(QColor(c))
        p = QPainterPath(QPointF(0, 0))
        p.cubicTo(-22, -n * 0.4, -14, -n * 0.85, 0, -n)
        p.cubicTo(14, -n * 0.85, 22, -n * 0.4, 0, 0)
        q.drawPath(p)
        q.restore()
    return _done(img, q)


def checks(w: int, h: int, cell: float = 8.0) -> np.ndarray:
    """What shows behind transparent parts."""
    x, y = np.meshgrid(np.arange(w) * 320 / w // cell, np.arange(h) * 180 / h // cell)
    return np.where((x + y) % 2, 0.22, 0.30)[..., None].astype(np.float32)
