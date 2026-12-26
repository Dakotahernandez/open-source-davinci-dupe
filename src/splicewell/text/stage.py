"""The drawing surface for titles: Qt paints, numpy composites, straight float RGBA comes out.

Coordinates are timeline pixels whatever the render size. ``Stage.u`` is the unit that type sizes
use: one pixel on a frame whose short side is 1080, so a title looks the same in HD, 4K and
vertical video.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QTransform
from scipy.ndimage import gaussian_filter

from .layout import REF, Block, Glyph


def qcolor(c, alpha: float = 1.0) -> QColor:
    c = (*c, 1.0)[:4] if len(c) < 4 else c
    q = QColor()
    q.setRgbF(*(float(min(max(v, 0.0), 1.0)) for v in c[:3]), float(min(max(c[3] * alpha, 0.0), 1.0)))
    return q


@dataclass(frozen=True, slots=True)
class Shadow:
    color: tuple[float, ...]
    dx: float
    dy: float
    blur: float


@dataclass(frozen=True, slots=True)
class Unit:
    """How one letter or word is drawn at this moment."""

    alpha: float = 1.0
    dx: float = 0.0
    dy: float = 0.0
    scale: float = 1.0


SHOWN = Unit()


class Stage:
    def __init__(self, ctx):
        self.w, self.h, self.s = ctx.width, ctx.height, float(ctx.scale)
        self.tw, self.th = round(self.w / self.s, 4), round(self.h / self.s, 4)
        self.u = min(self.tw, self.th) / 1080
        self.acc: np.ndarray | None = None  # premultiplied
        self._box = [self.w, self.h, 0, 0]

    # ---- layers
    @contextmanager
    def layer(self, rect=None, opacity: float = 1.0, shadow: Shadow | None = None, mask: Callable | None = None,
              transform: QTransform | None = None):
        """Paint in timeline pixels inside ``with stage.layer(rect) as q``.

        ``rect`` is (left, top, right, bottom), the area drawn in. The whole layer then gets its
        opacity and shadow at once, so overlapping parts do not show through each other.
        ``mask(x, y)`` gets timeline coordinates of the pixel centres and returns coverage 0..1.
        """
        m = 0.0
        if shadow and shadow.color[-1] > 0:
            m = 3 * shadow.blur + max(abs(shadow.dx), abs(shadow.dy)) + 2
        l, t, r, b = rect or (0, 0, self.tw, self.th)
        x0, y0 = int(max(np.floor(l * self.s) - 2, np.floor(-m * self.s))), int(max(np.floor(t * self.s) - 2, np.floor(-m * self.s)))
        x1 = int(min(np.ceil(r * self.s) + 2, self.w + np.ceil(m * self.s)))
        y1 = int(min(np.ceil(b * self.s) + 2, self.h + np.ceil(m * self.s)))
        visible = opacity > 0 and x1 > x0 and y1 > y0
        img = QImage(max(x1 - x0, 1) if visible else 1, max(y1 - y0, 1) if visible else 1, QImage.Format_RGBA32FPx4_Premultiplied)
        img.fill(0)
        q = QPainter(img)
        q.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform | QPainter.TextAntialiasing)
        q.translate(-x0, -y0)
        q.scale(self.s, self.s)
        if transform is not None:
            q.setTransform(transform, True)
        try:
            yield q
        finally:
            q.end()
        if not visible:
            return
        a = np.frombuffer(img.constBits(), np.float32).reshape(img.height(), img.width(), 4)
        if mask is not None:
            xs = (np.arange(x0, x1, dtype=np.float32) + 0.5) / self.s
            ys = ((np.arange(y0, y1, dtype=np.float32) + 0.5) / self.s)[:, None]
            a = a * np.broadcast_to(np.asarray(mask(xs, ys), np.float32), a.shape[:2])[..., None]
        if m:
            self._shadow(a, x0, y0, shadow, opacity)
        self._over(a, x0, y0, opacity)

    def _shadow(self, a, x0, y0, sh: Shadow, opacity: float) -> None:
        pad = int(np.ceil(3 * sh.blur * self.s)) + 1
        sigma = sh.blur * self.s / 2
        cover = np.pad(a[..., 3], pad)
        # A wide blur of a small picture looks the same and costs far less.
        k = max(1, int(sigma / 3))
        if k > 1:
            hh, ww = cover.shape
            cover = np.pad(cover, ((0, -hh % k), (0, -ww % k)))
            small = cover.reshape(cover.shape[0] // k, k, cover.shape[1] // k, k).mean((1, 3))
            small = gaussian_filter(small, sigma / k, truncate=3, mode="constant")
            cover = _enlarge(small, k)[:hh, :ww]
        elif sigma > 0.2:
            cover = gaussian_filter(cover, sigma, truncate=3, mode="constant")
        dx, dy = sh.dx * self.s, sh.dy * self.s
        ix, iy = int(np.floor(dx)), int(np.floor(dy))
        fx, fy = dx - ix, dy - iy
        if fx > 1e-3 or fy > 1e-3:
            c = np.pad(cover, ((1, 0), (1, 0)))
            cover = (c[1:, 1:] * (1 - fx) + c[1:, :-1] * fx) * (1 - fy) + (c[:-1, 1:] * (1 - fx) + c[:-1, :-1] * fx) * fy
        col = np.array([*sh.color[:3], 1.0], np.float32)
        self._over(cover[..., None] * (sh.color[3] * col), x0 - pad + ix, y0 - pad + iy, opacity)

    def _over(self, a: np.ndarray, x0: int, y0: int, opacity: float) -> None:
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x0 + a.shape[1], self.w), min(y0 + a.shape[0], self.h)
        if cx1 <= cx0 or cy1 <= cy0:
            return
        a = a[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]
        if opacity < 1:
            a = a * np.float32(opacity)
        if self.acc is None:
            self.acc = np.zeros((self.h, self.w, 4), np.float32)
            self.acc[cy0:cy1, cx0:cx1] = a
        else:
            d = self.acc[cy0:cy1, cx0:cx1]
            d *= 1 - a[..., 3:4]
            d += a
        b = self._box
        self._box = [min(b[0], cx0), min(b[1], cy0), max(b[2], cx1), max(b[3], cy1)]

    def result(self) -> np.ndarray:
        """Straight alpha. Edge pixels keep the full colour, so nothing gets a dark or light rim."""
        if self.acc is None:
            return np.zeros((self.h, self.w, 4), np.float32)
        x0, y0, x1, y1 = self._box
        d = self.acc[y0:y1, x0:x1]
        # Rows with nothing in them, as between the lines of a credits roll, need no work.
        rows = np.flatnonzero(d[..., 3].max(1) > 1e-5)
        for part in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1) if len(rows) else ():
            band = d[part[0] : part[-1] + 1]
            a = band[..., 3:4]
            k = np.divide(1, a, out=np.ones_like(a), where=a > 1e-5)
            band[..., :3] *= k
        return self.acc

    # ---- shapes
    def rect(self, l, t, r, b, color, radius: float = 0.0, **layer) -> None:
        if r - l <= 0 or b - t <= 0:
            return
        with self.layer((l, t, r, b), **layer) as q:
            fill_rect(q, l, t, r, b, color, radius)

    def text(self, block: Block, x: float, y: float, size: float, color, align: str = "left", stroke: float = 0.0,
             stroke_color=(0, 0, 0, 1), unit: Callable[[Glyph], Unit] | None = None, rows: tuple[int, int] | None = None,
             **layer) -> None:
        """Draw ``block`` with its first baseline at ``y``. ``x`` is the left, centre or right edge, by ``align``."""
        k = size / REF
        first, last = rows or (0, len(block.lines))
        over = stroke + size * 0.35
        w = block.width * k
        left = x - {"left": 0, "center": w / 2, "right": w}[align]
        rect = (left - over, y + block.lines[first].y * k - block.ascent * k - over if last > first else y,
                left + w + over, y + (block.lines[last - 1].y + block.descent) * k + over if last > first else y)
        if unit is not None:
            grow = size * 1.2
            rect = (rect[0] - grow, rect[1] - grow, rect[2] + grow, rect[3] + grow)
        with self.layer(rect, **layer) as q:
            paint_block(q, block, x, y, size, color, align, stroke, stroke_color, unit, (first, last))


def fill_rect(q: QPainter, l, t, r, b, color, radius: float = 0.0) -> None:
    q.setPen(Qt.NoPen)
    q.setBrush(color if isinstance(color, QBrush) else qcolor(color))
    box = QRectF(l, t, r - l, b - t)
    radius = min(radius, (r - l) / 2, (b - t) / 2)
    if radius > 0:
        q.drawRoundedRect(box, radius, radius)
    else:
        q.drawRect(box)


def line(q: QPainter, x0, y0, x1, y1, width, color, cap=Qt.FlatCap) -> None:
    q.setPen(QPen(qcolor(color), width, Qt.SolidLine, cap, Qt.MiterJoin))
    q.drawLine(QPointF(x0, y0), QPointF(x1, y1))


def paint_block(q: QPainter, block: Block, x, y, size, color, align="left", stroke=0.0, stroke_color=(0, 0, 0, 1),
                unit=None, rows=None) -> None:
    k = size / REF
    fill = qcolor(color)
    pen = QPen(qcolor(stroke_color), 2 * stroke / k, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin) if stroke > 0 and k > 0 else None
    first, last = rows or (0, len(block.lines))
    base = q.worldTransform()
    for outline in ((True, False) if pen else (False,)):
        for ln in block.lines[first:last]:
            lx = x - {"left": 0, "center": ln.width * k / 2, "right": ln.width * k}[align]
            if unit is None:
                q.setWorldTransform(QTransform(k, 0, 0, k, lx, y + ln.y * k) * base)
                q.setOpacity(1)
                if outline:
                    q.strokePath(ln.path, pen)
                else:
                    q.fillPath(ln.path, fill)
                    for g in ln.pictures:
                        q.setOpacity(fill.alphaF())
                        q.setPen(fill)
                        q.setFont(g.cluster[1])
                        q.drawText(QPointF(g.x, g.y - ln.y), g.cluster[0])
                continue
            for g in ln.glyphs:
                m = unit(g)
                if m.alpha <= 0:
                    continue
                cx, cy = (g.x + g.advance / 2) * k, g.y * k - block.cap * k / 2
                t = QTransform(k, 0, 0, k, g.x * k, g.y * k)
                if m.scale != 1:
                    t = t * QTransform(m.scale, 0, 0, m.scale, cx * (1 - m.scale), cy * (1 - m.scale))
                q.setWorldTransform(t * QTransform.fromTranslate(lx + m.dx, y + m.dy) * base)
                q.setOpacity(min(m.alpha, 1.0))
                if g.path is None:
                    if not outline:
                        q.setOpacity(min(m.alpha, 1.0) * fill.alphaF())
                        q.setPen(fill)
                        q.setFont(g.cluster[1])
                        q.drawText(QPointF(0, 0), g.cluster[0])
                elif outline:
                    q.strokePath(g.path, pen)
                else:
                    q.fillPath(g.path, fill)
    q.setWorldTransform(base)
    q.setOpacity(1)


def _enlarge(a: np.ndarray, k: int) -> np.ndarray:
    """Bilinear enlargement by a whole factor."""
    for axis in (0, 1):
        n = a.shape[axis]
        pos = np.clip((np.arange(n * k) + 0.5) / k - 0.5, 0, n - 1)
        i = np.minimum(pos.astype(int), max(n - 2, 0))
        f = (pos - i).astype(np.float32)
        f = f[:, None] if axis == 0 else f
        a = np.take(a, i, axis) * (1 - f) + np.take(a, np.minimum(i + 1, n - 1), axis) * f
    return a


# ---------------------------------------------------------------- finished pictures

CACHE_BYTES = 256 << 20


class PictureCache:
    """Finished pictures by everything that shaped them. Shared by all threads.

    A title that is not moving gives back the very same array for every frame, so a renderer can
    also keep its upload. The arrays are read only.
    """

    def __init__(self, limit: int = CACHE_BYTES):
        self.limit, self.size = limit, 0
        self.lock = threading.Lock()
        self.items: OrderedDict[tuple, np.ndarray] = OrderedDict()

    def get(self, key, make: Callable[[], np.ndarray]) -> np.ndarray:
        with self.lock:
            hit = self.items.get(key)
            if hit is not None:
                self.items.move_to_end(key)
                return hit
        pic = make()
        pic.setflags(write=False)
        with self.lock:
            if key in self.items:
                return self.items[key]
            self.items[key] = pic
            self.size += pic.nbytes
            while self.size > self.limit and len(self.items) > 1:
                self.size -= self.items.popitem(last=False)[1].nbytes
        return pic


pictures = PictureCache()


def freeze(v):
    """A hashable twin of a param value."""
    if isinstance(v, dict):
        return tuple(sorted((k, freeze(x)) for k, x in v.items()))
    return tuple(freeze(x) for x in v) if isinstance(v, (list, tuple)) else v


__all__ = ["SHOWN", "PictureCache", "Shadow", "Stage", "Unit", "fill_rect", "freeze",
           "line", "paint_block", "pictures", "qcolor"]
