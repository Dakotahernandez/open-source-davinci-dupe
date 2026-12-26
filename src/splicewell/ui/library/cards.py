"""Draws library items: cards for the grid, and the first column of the list."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from PySide6.QtCore import QModelIndex, QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QFont, QFontMetrics, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QLineEdit,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
)

from ...media.sequence import reader_kind
from ...media.tags import read_path
from ...model.types import MediaItem, Timeline
from .. import icons
from ..theme import C, color
from .model import ROW
from .rows import Row, picture_text, short_length

PAD = 5
CLIP_COLOURS = {"media": "clip_video", "title": "clip_title", "generator": "clip_generator", "adjustment": "clip_adjust",
                "compound": "clip_compound", "subtitle": "clip_subtitle"}


def poster_time(m: MediaItem) -> Fraction:
    """A little way in, because first frames are often black."""
    if m.kind == "image" or not m.video:
        return Fraction(0)
    if m.mark_in is not None:
        return m.mark_in
    fps = m.video.fps
    return Fraction(int(min(m.duration / 10, Fraction(3)) * fps)) / fps


class CardPainter:
    """The picture part, shared by both views. Asks the services for what is on screen and nothing else."""

    def __init__(self, services):
        self.services = services
        self.active_timeline = ""
        self.hover: tuple[str, float] | None = None  # media id and how far across its picture the pointer is

    def thumb(self, q: QPainter, box: QRect, row: Row, small: bool = False) -> None:
        q.fillRect(box, color("field"))
        if row.kind == "bin":
            self._folder(q, box, row, small)
        elif row.kind == "timeline":
            self._map(q, box, row.obj)
        elif row.obj.video:
            self._picture(q, box, row, small)
        else:
            self._wave(q, box, row.obj)
        if row.missing:
            self._missing(q, box, small)

    def _folder(self, q: QPainter, box: QRect, row: Row, small: bool) -> None:
        s = min(box.height() - (6 if small else 16), 52)
        q.drawPixmap(box.center().x() - s // 2, box.center().y() - s // 2, icons.pixmap("folder", s, C["text_dim"], q.device().devicePixelRatioF()))

    def _picture(self, q: QPainter, box: QRect, row: Row, small: bool) -> None:
        m = row.obj
        t = poster_time(m)
        hover = self.hover[1] if self.hover and self.hover[0] == m.id and m.duration else None
        if hover is not None:
            # As many steps as the picture is wide enough to tell apart, on real frames.
            steps = max(12, box.width() // 4)
            t = Fraction(int(m.duration * int(hover * steps) / steps * m.video.fps)) / m.video.fps
        h = round(box.height() * q.device().devicePixelRatioF())
        v = m.video
        if v.width * box.height() > v.height * box.width():  # wider than the box
            h = max(1, round(h * v.height * box.width() / (v.width * box.height())))
        img = None if row.missing else self.services.thumbs.get(read_path(m), reader_kind(m), t, h)
        if img is None:
            img = self.services.thumbs.near(read_path(m), t, h)
        if img is not None:
            k = min(box.width() / img.width(), box.height() / img.height())
            w, hh = round(img.width() * k), round(img.height() * k)
            at = QRect(box.x() + (box.width() - w) // 2, box.y() + (box.height() - hh) // 2, w, hh)
            if v.has_alpha:
                q.fillRect(at, color("raised"))
            q.setRenderHint(QPainter.SmoothPixmapTransform)
            q.drawImage(at, img)
        elif not row.missing:
            s = 16 if small else 24
            q.drawPixmap(box.center().x() - s // 2, box.center().y() - s // 2,
                         icons.pixmap("image" if m.kind == "image" else "film", s, C["text_faint"], q.device().devicePixelRatioF()))
        if hover is not None:
            x = box.x() + hover * box.width()
            q.setPen(QPen(color("accent"), 1.5))
            q.drawLine(QPointF(x, box.top()), QPointF(x, box.bottom() + 1))

    def _wave(self, q: QPainter, box: QRect, m: MediaItem) -> None:
        q.fillRect(box, color("clip_audio", 90))
        peaks = self.services.waves.get(m.path)
        mid = box.center().y() + 0.5
        if peaks is None or not m.duration:
            q.setPen(QPen(color("wave", 120), 1))
            q.drawLine(QPointF(box.left(), mid), QPointF(box.right(), mid))
            return
        a = peaks.slice(0.0, float(m.duration), box.width())
        a = a / max(0.05, float(np.abs(a).max())) * (box.height() / 2 - 3)
        xs = np.arange(len(a)) + box.x() + 0.5
        top = [QPointF(x, mid - y) for x, y in zip(xs, np.maximum(a[:, 1], 0.5), strict=True)]
        low = [QPointF(x, mid - y) for x, y in zip(xs[::-1], np.minimum(a[::-1, 0], -0.5), strict=True)]
        q.setPen(Qt.NoPen)
        q.setBrush(color("wave", 210))
        q.drawPolygon(QPolygonF(top + low))

    def _map(self, q: QPainter, box: QRect, tl: Timeline) -> None:
        """A small drawing of the timeline's own tracks and clips."""
        tracks = [t for t in reversed(tl.video_tracks())] + list(tl.audio_tracks())
        rows = [t for t in tracks if t.clips][:7]
        if not rows:
            s = min(28, box.height() - 6)
            q.drawPixmap(box.center().x() - s // 2, box.center().y() - s // 2,
                         icons.pixmap("timeline", s, C["text_faint"], q.device().devicePixelRatioF()))
            return
        inner = box.adjusted(6, 6, -6, -6)
        h = min(12.0, inner.height() / len(rows))
        y = inner.y() + (inner.height() - h * len(rows)) / 2
        k = inner.width() / max(1, tl.duration)
        q.setPen(Qt.NoPen)
        for t in rows:
            last = -1.0
            for c in t.clips:
                x0, x1 = inner.x() + c.start * k, inner.x() + c.end * k
                if x1 - last < 0.5:
                    continue  # hundreds of clips narrower than a pixel
                last = x1
                name = "clip_audio" if t.kind == "audio" else CLIP_COLOURS.get(c.kind, "clip_video")
                q.fillRect(QRectF(x0, y + 0.75, max(1.0, x1 - x0 - 0.75), max(1.0, h - 1.5)), color(name))
            y += h

    def _missing(self, q: QPainter, box: QRect, small: bool) -> None:
        q.fillRect(box, color("bg", 190))
        s = 14 if small else 20
        dpr = q.device().devicePixelRatioF()
        if small or box.height() < 48:
            q.drawPixmap(box.center().x() - s // 2, box.center().y() - s // 2, icons.pixmap("warning", s, C["danger"], dpr))
            return
        q.drawPixmap(box.center().x() - s // 2, box.center().y() - s, icons.pixmap("warning", s, C["danger"], dpr))
        q.setPen(color("danger"))
        q.drawText(QRect(box.x(), box.center().y() + 2, box.width(), 16), Qt.AlignCenter, "File missing")

    def chip(self, q: QPainter, x: int, y: int, text: str = "", icon: str = "", right: bool = False, tint: str = "text") -> int:
        """A small dark label on the picture. Returns its width."""
        fm = q.fontMetrics()
        w = (fm.horizontalAdvance(text) + 8) if text else 18
        r = QRect(x - w if right else x, y, w, 16)
        q.setRenderHint(QPainter.Antialiasing)
        q.setPen(Qt.NoPen)
        q.setBrush(color("bg", 200))
        q.drawRoundedRect(r, 3, 3)
        if text:
            q.setPen(color(tint))
            q.drawText(r, Qt.AlignCenter, text)
        else:
            q.drawPixmap(r.x() + 3, r.y() + 2, icons.pixmap(icon, 12, C[tint], q.device().devicePixelRatioF()))
        return w


    def name_colour(self, row: Row):
        """The open timeline is marked, and missing files stand out."""
        return color("danger" if row.missing else "accent" if row.id == self.active_timeline else "text")

    @staticmethod
    def stars_width(n: int) -> int:
        return n * 11 + 5

    def stars(self, q: QPainter, x: int, y: int, n: int) -> None:
        q.setRenderHint(QPainter.Antialiasing)
        q.setPen(Qt.NoPen)
        q.setBrush(color("bg", 200))
        q.drawRoundedRect(QRect(x, y, self.stars_width(n), 16), 3, 3)
        pm = icons.pixmap("star_filled", 12, C["accent"], q.device().devicePixelRatioF())
        for i in range(n):
            q.drawPixmap(x + 2 + i * 11, y + 2, pm)


class _Editing(QStyledItemDelegate):
    def createEditor(self, parent, option, index: QModelIndex):
        e = QLineEdit(parent)
        e.setFrame(True)
        return e

    def setEditorData(self, editor: QLineEdit, index: QModelIndex) -> None:
        name = index.data(Qt.EditRole)
        editor.setText(name)
        editor.setSelection(0, name.rfind(".") if index.data(ROW).kind == "media" and "." in name[1:] else len(name))

    def setModelData(self, editor: QLineEdit, model, index: QModelIndex) -> None:
        model.setData(index, editor.text(), Qt.EditRole)


class CardDelegate(_Editing):
    """One card: the picture, the name, and a line with length and size."""

    def __init__(self, painter: CardPainter, parent=None):
        super().__init__(parent)
        self.p = painter
        self.width = 132

    def size(self) -> QSize:
        return QSize(self.width, 2 * PAD + self.picture_height() + 36)

    def picture_height(self) -> int:
        return round((self.width - 2 * PAD) * 9 / 16)

    def picture(self, rect: QRect) -> QRect:
        return QRect(rect.x() + PAD, rect.y() + PAD, self.width - 2 * PAD, self.picture_height())

    def sizeHint(self, option, index) -> QSize:
        return self.size()

    def updateEditorGeometry(self, editor, option, index) -> None:
        b = self.picture(option.rect)
        editor.setGeometry(b.x() - 2, b.bottom() + 2, b.width() + 4, 22)

    def paint(self, q: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        row: Row = index.data(ROW)
        if row is None:
            return
        q.save()
        rect = option.rect
        on, over = bool(option.state & QStyle.State_Selected), bool(option.state & QStyle.State_MouseOver)
        if on or over:
            q.setRenderHint(QPainter.Antialiasing)
            q.setPen(QPen(color("accent"), 1) if on else Qt.NoPen)
            q.setBrush(color("accent_dim", 130) if on else color("raised"))
            q.drawRoundedRect(QRectF(rect).adjusted(1.5, 1.5, -1.5, -1.5), 4, 4)
            q.setRenderHint(QPainter.Antialiasing, False)
        box = self.picture(rect)
        self.p.thumb(q, box, row)
        self._marks(q, box, row)
        fm = q.fontMetrics()
        x, w = box.x() + 1, box.width() - 2
        if row.kind == "media" and row.obj.color_tag:
            q.setRenderHint(QPainter.Antialiasing)
            q.setPen(Qt.NoPen)
            q.setBrush(color(row.obj.color_tag))
            q.drawEllipse(QPointF(x + 4, box.bottom() + 12.5), 4, 4)
            x, w = x + 12, w - 12
        q.setPen(self.p.name_colour(row))
        q.drawText(QRect(x, box.bottom() + 4, w, 17), Qt.AlignVCenter | Qt.AlignLeft, fm.elidedText(row.name, Qt.ElideMiddle, w))
        q.setPen(color("text_dim"))
        q.drawText(QRect(box.x() + 1, box.bottom() + 20, box.width() - 2, 16), Qt.AlignVCenter | Qt.AlignLeft,
                   fm.elidedText(self._under(row), Qt.ElideRight, box.width() - 2))
        q.restore()

    def _under(self, row: Row) -> str:
        if row.kind == "bin":
            return f"{row.count} item{'s' * (row.count != 1)}" if row.count else "Empty"
        if row.kind == "timeline":
            return f"{picture_text(row)} timeline"
        if row.obj.video:
            return picture_text(row)
        return f"{row.obj.audio.sample_rate / 1000:g} kHz sound"

    def _marks(self, q: QPainter, box: QRect, row: Row) -> None:
        f = QFont(q.font())
        f.setPixelSize(11)
        q.setFont(f)
        if row.kind != "bin" and (row.obj.duration if row.kind == "timeline" else row.obj.duration > 0):
            secs = Fraction(row.obj.duration) / row.obj.fps if row.kind == "timeline" else row.obj.duration
            self.p.chip(q, box.right() - 3, box.bottom() - 18, short_length(secs), right=True)
        if row.kind == "media":
            m = row.obj
            if m.rating:
                self.p.stars(q, box.x() + 4, box.y() + 4, m.rating)
            x = box.right() - 3
            if row.uses:
                x -= self.p.chip(q, x, box.y() + 4, icon="check", right=True, tint="ok") + 3
            making = self.p.services.proxies.state(m.id)
            if m.proxy_path or making is not None:
                self.p.chip(q, x, box.y() + 4, icon="proxy", right=True, tint="text_dim" if making is not None else "info")
            if making is not None:
                q.fillRect(QRect(box.x(), box.bottom() - 2, box.width(), 3), color("bg"))
                q.fillRect(QRect(box.x(), box.bottom() - 2, round(box.width() * making), 3), color("accent"))
        f.setPixelSize(12)
        q.setFont(f)


class ListDelegate(_Editing):
    """The first column of the list: a small picture, a tag and the name."""

    HEIGHT = 30
    THUMB = QSize(44, 25)

    def __init__(self, painter: CardPainter, parent=None):
        super().__init__(parent)
        self.p = painter

    def sizeHint(self, option, index) -> QSize:
        return QSize(120, self.HEIGHT)

    def picture(self, rect: QRect) -> QRect:
        return QRect(rect.x() + 3, rect.y() + (rect.height() - self.THUMB.height()) // 2, self.THUMB.width(), self.THUMB.height())

    def updateEditorGeometry(self, editor, option, index) -> None:
        b = self.picture(option.rect)
        editor.setGeometry(b.right() + 4, option.rect.y() + 3, option.rect.right() - b.right() - 6, option.rect.height() - 6)

    def paint(self, q: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        row: Row = index.data(ROW)
        if row is None:
            return
        q.save()
        if option.state & QStyle.State_Selected:
            q.fillRect(option.rect, color("accent_dim"))
        elif option.state & QStyle.State_MouseOver:
            q.fillRect(option.rect, color("raised"))
        box = self.picture(option.rect)
        self.p.thumb(q, box, row, small=True)
        x = box.right() + 7
        if row.kind == "media" and row.obj.color_tag:
            q.setRenderHint(QPainter.Antialiasing)
            q.setPen(Qt.NoPen)
            q.setBrush(color(row.obj.color_tag))
            q.drawEllipse(QPointF(x + 4, option.rect.center().y() + 0.5), 4, 4)
            x += 13
        w = option.rect.right() - x - 4
        if row.kind == "media" and row.obj.rating:
            # One star and its number, so that the name keeps the room.
            at = option.rect.right() - 26
            q.drawPixmap(at, option.rect.center().y() - 5, icons.pixmap("star_filled", 12, C["accent"], q.device().devicePixelRatioF()))
            q.setPen(color("accent"))
            q.drawText(QRect(at + 14, option.rect.y(), 10, option.rect.height()), Qt.AlignVCenter, str(row.obj.rating))
            w -= 28
        q.setPen(self.p.name_colour(row))
        q.drawText(QRect(x, option.rect.y(), w, option.rect.height()), Qt.AlignVCenter,
                   QFontMetrics(q.font()).elidedText(row.name, Qt.ElideMiddle, w))
        q.restore()
