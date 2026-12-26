"""The picture area: fits, zooms and pans a frame, with guides, a split wipe and overlays on top."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

from .. import theme
from .overlays import OverlayManager, ViewTransform

ZOOM_MIN, ZOOM_MAX = 0.05, 16.0
SURROUND = QColor("#0d0d0e")  # neutral: colour beside a picture changes how the picture looks


def to_qimage(img: np.ndarray, alpha: bool = False) -> QImage:
    """A QImage over the array itself. Keep the array alive as long as the image."""
    h, w = img.shape[:2]
    return QImage(img.data, w, h, img.strides[0], QImage.Format_RGBA8888 if alpha else QImage.Format_RGBX8888)


def squares() -> QBrush:
    """The pattern that stands for "nothing here"."""
    pm = QPixmap(16, 16)
    pm.fill(QColor("#4a4a4a"))
    q = QPainter(pm)
    for x, y in ((0, 0), (8, 8)):
        q.fillRect(x, y, 8, 8, QColor("#333333"))
    q.end()
    return QBrush(pm)


class PictureView(QWidget):
    zoom_changed = Signal(float)  # 0 is "fit"
    view_resized = Signal(int, int)  # device pixels the picture covers
    clicked = Signal(float, float)  # picture coordinates, when no overlay took the press
    double_clicked = Signal()
    wipe_moved = Signal(float)

    def __init__(self, overlays: OverlayManager | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.overlays = overlays
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(160, 90)
        self.margin = 6
        self.zoom = 0.0  # 0 fits the picture to the widget
        self.pan = QPointF(0, 0)  # widget pixels from centred
        self.guides: set[str] = set()  # "action" "title" "thirds" "centre" "social"
        self.wipe: float | None = None  # 0..1 across the picture, None for off
        self.transparency = False  # the pictures carry alpha: draw squares behind them
        self.message = ""  # shown instead of a picture
        self.note = ""  # a line at the foot of the picture
        self.pic_size = (1920, 1080)
        self._img: np.ndarray | None = None
        self._before: np.ndarray | None = None
        self._cache: tuple[tuple, QPixmap] | None = None
        self._serial = 0
        self._drag: tuple[str, QPointF, QPointF] | None = None
        self._covered = (0, 0)
        if overlays is not None:
            overlays.changed.connect(self.update)
            overlays.picking_changed.connect(lambda on: self.setCursor(Qt.CrossCursor) if on else self.unsetCursor())

    def sizeHint(self) -> QSize:
        return QSize(640, 380)

    # ---- content
    def set_picture(self, img: np.ndarray | None, before: np.ndarray | None = None) -> None:
        self._img, self._before = img, before
        self._serial += 1
        self.update()

    def set_picture_size(self, w: int, h: int) -> None:
        if (w, h) != self.pic_size and w > 0 and h > 0:
            self.pic_size = (w, h)
            self._moved()

    @property
    def image(self) -> np.ndarray | None:
        return self._img

    # ---- view
    def view(self) -> ViewTransform:
        w, h = self.pic_size
        s = self.zoom or self.fit_scale()
        x, y = (self.width() - w * s) / 2, (self.height() - h * s) / 2
        if self.zoom:
            x, y = x + self.pan.x(), y + self.pan.y()
        return ViewTransform(w, h, s, x, y)

    def fit_scale(self) -> float:
        w, h = self.pic_size
        return max(0.01, min((self.width() - 2 * self.margin) / w, (self.height() - 2 * self.margin) / h))

    def set_zoom(self, zoom: float, about: QPointF | None = None) -> None:
        """0 fits. Otherwise widget pixels for a picture pixel, keeping ``about`` still on screen."""
        old = self.view()
        self.zoom = 0.0 if zoom <= 0 else min(max(zoom, ZOOM_MIN), ZOOM_MAX)
        if not self.zoom:
            self.pan = QPointF(0, 0)
        elif about is not None:
            px, py = old.to_picture(about)
            w, h = self.pic_size
            self.pan = QPointF(about.x() - px * self.zoom - (self.width() - w * self.zoom) / 2,
                               about.y() - py * self.zoom - (self.height() - h * self.zoom) / 2)
        self._hold_pan()
        self.zoom_changed.emit(self.zoom)
        self._moved()

    def actual_size(self) -> None:
        """One picture pixel on one screen pixel."""
        self.set_zoom(1.0 / self.devicePixelRatioF(), QPointF(self.width() / 2, self.height() / 2))

    def _hold_pan(self) -> None:
        """Never let the picture leave the widget altogether."""
        s = self.zoom
        if s:
            mx = (self.width() + self.pic_size[0] * s) / 2 - 40
            my = (self.height() + self.pic_size[1] * s) / 2 - 40
            self.pan = QPointF(min(max(self.pan.x(), -mx), mx), min(max(self.pan.y(), -my), my))

    def _moved(self) -> None:
        v = self.view()
        r = self.devicePixelRatioF()
        covered = (round(v.width * v.scale * r), round(v.height * v.scale * r))
        if covered != self._covered:
            self._covered = covered
            self.view_resized.emit(*covered)
        self.update()

    def resizeEvent(self, e) -> None:
        self._hold_pan()
        self._moved()

    # ---- painting
    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        v = self.view()
        p.drawPixmap(0, 0, self._base(v))
        if self._img is not None:
            if not self.message:
                self._paint_guides(p, v)
            if self.overlays is not None and v.scale > 0:
                p.setRenderHint(QPainter.Antialiasing)
                self.overlays.paint(p, v)
            if self.wipe is not None and self._before is not None:
                self._paint_wipe(p, v)
        if self.note and self._img is not None:
            r = v.rect().intersected(QRectF(self.rect()))
            w = p.fontMetrics().horizontalAdvance(self.note) + 20
            box = QRectF(r.center().x() - w / 2, r.bottom() - 34, w, 24)
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 0, 0, 170))
            p.drawRoundedRect(box, 4, 4)
            p.setPen(theme.color("accent"))
            p.drawText(box, Qt.AlignCenter, self.note)
        if self.message:
            p.setPen(theme.color("text_dim"))
            p.drawText(self.rect().adjusted(24, 0, -24, 0), Qt.AlignCenter | Qt.TextWordWrap, self.message)
        p.end()

    def _base(self, v: ViewTransform) -> QPixmap:
        """Picture and surround. Kept, so dragging a handle does not scale the picture again."""
        ratio = self.devicePixelRatioF()
        key = (self._serial, v, self.wipe, self.size(), ratio, self.transparency)
        if self._cache and self._cache[0] == key:
            return self._cache[1]
        pm = self._cache[1] if self._cache and self._cache[1].size() == self.size() * ratio else QPixmap(self.size() * ratio)
        pm.setDevicePixelRatio(ratio)
        pm.fill(SURROUND)
        if self._img is not None:
            q = QPainter(pm)
            r = v.rect()
            zoomed = v.width * v.scale * ratio / self._img.shape[1]
            q.setRenderHint(QPainter.SmoothPixmapTransform, zoomed < 3)
            if self.transparency:
                q.fillRect(r, squares())
            q.drawImage(r, to_qimage(self._img, self.transparency))
            if self.wipe is not None and self._before is not None:
                q.setClipRect(QRectF(r.x(), r.y(), r.width() * self.wipe, r.height()))
                if self.transparency:
                    q.fillRect(r, squares())
                q.drawImage(r, to_qimage(self._before, self.transparency))
            q.end()
        self._cache = (key, pm)
        return pm

    def _paint_wipe(self, p: QPainter, v: ViewTransform) -> None:
        r = v.rect()
        x = r.x() + r.width() * self.wipe
        p.setPen(QPen(theme.color("accent"), 1.5))
        p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
        p.setBrush(theme.color("accent"))
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(x, r.center().y()), 5, 5)
        p.setPen(theme.color("text"))
        f = QFont(self.font())
        f.setPixelSize(11)
        p.setFont(f)
        for text, rect, align in (("Before", QRectF(x - 70, r.top() + 6, 62, 18), Qt.AlignRight),
                                  ("After", QRectF(x + 8, r.top() + 6, 62, 18), Qt.AlignLeft)):
            if r.left() - 4 <= rect.left() and rect.right() <= r.right() + 4:
                p.fillRect(p.boundingRect(rect, align | Qt.AlignVCenter, text).adjusted(-4, -1, 4, 1), QColor(0, 0, 0, 140))
                p.drawText(rect, align | Qt.AlignVCenter, text)

    def _paint_guides(self, p: QPainter, v: ViewTransform) -> None:
        if not self.guides:
            return
        r = v.rect()
        p.setRenderHint(QPainter.Antialiasing, False)

        def lines(draw) -> None:  # dark under light, so guides show on any picture
            for pen in (QPen(QColor(0, 0, 0, 110), 3), QPen(QColor(255, 255, 255, 170), 1)):
                p.setPen(pen)
                draw()

        def inset(k: float) -> QRectF:
            return r.adjusted(r.width() * k, r.height() * k, -r.width() * k, -r.height() * k)

        if "action" in self.guides:
            lines(lambda: p.drawRect(inset(0.035)))
        if "title" in self.guides:
            lines(lambda: p.drawRect(inset(0.05)))
        if "thirds" in self.guides:
            def thirds():
                for i in (1, 2):
                    x, y = r.x() + r.width() * i / 3, r.y() + r.height() * i / 3
                    p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
                    p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            lines(thirds)
        if "centre" in self.guides:
            c, n = r.center(), min(r.width(), r.height()) * 0.05

            def cross():
                p.drawLine(QPointF(c.x() - n, c.y()), QPointF(c.x() + n, c.y()))
                p.drawLine(QPointF(c.x(), c.y() - n), QPointF(c.x(), c.y() + n))
            lines(cross)
        if "social" in self.guides:
            self._paint_social(p, r)

    def _paint_social(self, p: QPainter, r: QRectF) -> None:
        """Where phone apps commonly put buttons and captions over an upright video."""
        w = min(r.width(), r.height() * 9 / 16)
        f = QRectF(r.center().x() - w / 2, r.y(), w, r.height())
        h = f.height()
        shade = QColor(224, 96, 76, 60)
        zones = (QRectF(f.x(), f.y(), w, h * 0.12), QRectF(f.x(), f.bottom() - h * 0.2, w, h * 0.2),
                 QRectF(f.right() - w * 0.17, f.bottom() - h * 0.55, w * 0.17, h * 0.35))
        for z in zones:
            p.fillRect(z, shade)
        p.setPen(QPen(QColor(255, 255, 255, 170), 1, Qt.DashLine))
        p.drawRect(QRectF(f.x() + w * 0.06, f.y() + h * 0.12, w * 0.77, h * 0.68))
        if f.width() < r.width() - 2:
            p.drawRect(f)

    # ---- mouse and keys
    def _near_wipe(self, pos: QPointF) -> bool:
        if self.wipe is None or self._before is None:
            return False
        r = self.view().rect()
        return abs(pos.x() - (r.x() + r.width() * self.wipe)) < 6 and r.top() <= pos.y() <= r.bottom()

    def _sample(self, pos: QPointF) -> tuple[float, float, float] | None:
        """Average of the 3 x 3 pixels under the pointer."""
        if self._img is None:
            return None
        v = self.view()
        x, y = v.to_picture(pos)
        if not (0 <= x < v.width and 0 <= y < v.height):
            return None
        h, w = self._img.shape[:2]
        i, j = int(x * w / v.width), int(y * h / v.height)
        box = self._img[max(j - 1, 0) : j + 2, max(i - 1, 0) : i + 2, :3]
        r, g, b = (float(c) / 255 for c in box.reshape(-1, 3).mean(0))
        return r, g, b

    def color_at(self, pos) -> tuple[float, float, float] | None:
        """For the eyedropper of a colour field: the picture's own value, free of overlays and scaling."""
        return self._sample(QPointF(pos))

    def mousePressEvent(self, e) -> None:
        pos, ov = e.position(), self.overlays
        if e.button() == Qt.MiddleButton or (e.button() == Qt.LeftButton and e.modifiers() & Qt.AltModifier and not (ov and ov.picking)
                                             and self.zoom and self._cursor_at(pos) is None):
            self._drag = ("pan", pos, QPointF(self.pan))
            self.setCursor(Qt.ClosedHandCursor)
            return
        if e.button() != Qt.LeftButton:
            return super().mousePressEvent(e)
        if ov is not None and ov.picking:
            self._drag = ("pick", pos, pos)
            if rgb := self._sample(pos):
                ov.picked(rgb, False)
            return
        if self._near_wipe(pos):
            self._drag = ("wipe", pos, pos)
            return
        v = self.view()
        x, y = v.to_picture(pos)
        if self._img is not None and ov is not None and ov.press(x, y, v, e.modifiers()):
            self._drag = ("overlay", pos, pos)
            return
        self._drag = ("click", pos, pos)

    def mouseMoveEvent(self, e) -> None:
        pos = e.position()
        kind = self._drag[0] if self._drag else ""
        v = self.view()
        if kind == "pan":
            if not self.zoom:
                self.zoom = self.fit_scale()  # moving a fitted picture turns "fit" off
                self.zoom_changed.emit(self.zoom)
            self.pan = self._drag[2] + pos - self._drag[1]
            self._hold_pan()
            self._moved()
        elif kind == "pick":
            if rgb := self._sample(pos):
                self.overlays.picked(rgb, False)
        elif kind == "wipe":
            r = v.rect()
            self.wipe = min(max((pos.x() - r.x()) / r.width(), 0.0), 1.0)
            self.wipe_moved.emit(self.wipe)
            self.update()
        elif kind == "overlay":
            self.overlays.move(*v.to_picture(pos), v, e.modifiers())
        elif not kind and not (self.overlays and self.overlays.picking):
            c = Qt.SplitHCursor if self._near_wipe(pos) else self._cursor_at(pos)
            self.setCursor(c) if c is not None else self.unsetCursor()

    def _cursor_at(self, pos: QPointF):
        if self.overlays is None or self._img is None:
            return None
        v = self.view()
        return self.overlays.cursor(*v.to_picture(pos), v)

    def mouseReleaseEvent(self, e) -> None:
        kind, start = (self._drag[0], self._drag[1]) if self._drag else ("", None)
        self._drag = None
        if kind == "pan":
            self.unsetCursor()
        elif kind == "overlay":
            self.overlays.release()
        elif kind == "pick":
            if rgb := self._sample(e.position()):
                self.overlays.picked(rgb, True)
        elif kind == "click" and (e.position() - start).manhattanLength() < 5:
            self.clicked.emit(*self.view().to_picture(e.position()))

    def mouseDoubleClickEvent(self, e) -> None:
        if e.button() != Qt.LeftButton:
            return
        v = self.view()
        if self.overlays is not None and self._img is not None and self.overlays.double_click(*v.to_picture(e.position()), v):
            return
        self.double_clicked.emit()

    def wheelEvent(self, e) -> None:
        d = e.angleDelta()
        steps = (d.y() or d.x()) / 120
        if e.pixelDelta().isNull() or e.modifiers() & (Qt.ControlModifier | Qt.MetaModifier) or not self.zoom:
            if steps:
                self.set_zoom((self.zoom or self.fit_scale()) * 1.15 ** steps, e.position())
        else:  # a trackpad scroll moves the zoomed picture
            self.pan += QPointF(e.pixelDelta())
            self._hold_pan()
            self._moved()
        e.accept()

    def event(self, e) -> bool:
        if e.type() == QEvent.NativeGesture and e.gestureType() == Qt.ZoomNativeGesture:
            self.set_zoom((self.zoom or self.fit_scale()) * math.exp(e.value()), e.position())
            return True
        return super().event(e)

    def keyPressEvent(self, e) -> None:
        ov = self.overlays
        if ov is not None:
            if e.key() == Qt.Key_Escape and ov.picking:
                return ov.cancel_pick()
            if ov.key(e.key()):
                return
        super().keyPressEvent(e)

    def grab_area(self) -> QRect:
        return self.view().rect().toRect()
