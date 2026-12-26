"""Draws clips into cached tiles, so that scrolling and playback only copy pictures.

A tile is one track over TILE pixels at one zoom. It is drawn again only when a clip in it is
a different object, or a thumbnail or waveform it wanted has arrived.
"""

from __future__ import annotations

import math
import os
from collections import OrderedDict
from fractions import Fraction

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRect, QRectF, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetricsF, QImage, QPainter, QPen, QPixmap, QPolygonF

from ...model.params import Animated, evaluate
from ...model.types import Clip, MediaItem, Project, Timeline, Track, source_time
from ..theme import TAGS, color
from .view import Row, View, clips_between

TILE = 512
NAME_H = 16
KIND_COLOR = {"media": "clip_video", "title": "clip_title", "generator": "clip_generator", "adjustment": "clip_adjust",
              "compound": "clip_compound", "subtitle": "clip_subtitle"}
GAIN_TOP = 12.0  # dB at the top of the volume line


def gain_to_pos(db: float) -> float:
    """Height of the volume line, 0 at the bottom and 1 at the top. Fine near 0 dB, coarse below."""
    return 0.0 if db <= -60 else 10 ** ((db - GAIN_TOP) / 60)


def pos_to_gain(t: float) -> float:
    return -60.0 if t <= 0.0631 else min(GAIN_TOP, GAIN_TOP + 60 * math.log10(t))


def name_height(h: int) -> int:
    """Room for the name above the picture. Low tracks draw the name over it instead."""
    return NAME_H if h >= 42 else 0


def body_rect(row_h: int) -> tuple[int, int]:
    """Top and bottom of a clip's picture area inside its row."""
    return 1 + name_height(row_h), row_h - 2


def line_param(clip: Clip, track_kind: str):
    return clip.audio.gain_db if track_kind == "audio" else clip.opacity


def line_pos(value: float, track_kind: str) -> float:
    return gain_to_pos(value) if track_kind == "audio" else min(max(float(value), 0.0), 1.0)


def line_y(value: float, track_kind: str, row_h: int) -> float:
    top, bottom = body_rect(row_h)
    return bottom - 2 - (bottom - top - 4) * line_pos(value, track_kind)


def line_value(y: float, track_kind: str, row_h: int) -> float:
    top, bottom = body_rect(row_h)
    t = min(max((bottom - 2 - y) / max(bottom - top - 4, 1), 0.0), 1.0)
    return pos_to_gain(t) if track_kind == "audio" else t


def clip_color(clip: Clip, track_kind: str) -> QColor:
    if clip.color_tag in TAGS:
        c = QColor(TAGS[clip.color_tag])
        return QColor.fromHsvF(max(c.hsvHueF(), 0.0), c.hsvSaturationF() * 0.75, c.valueF() * 0.62)
    if track_kind == "audio":
        return color("clip_audio")
    return color(KIND_COLOR.get(clip.kind, "clip_video"))


def speed_text(clip: Clip) -> str:
    if isinstance(clip.speed, Animated):
        return "Ramp"
    return "" if clip.speed == 1 else ("Freeze" if clip.speed == 0 else f"{float(clip.speed) * 100:.4g}%")


def effect_count(clip: Clip) -> int:
    return len(clip.effects) + sum(len(n.effects) for n in clip.grade.nodes)


class OfflineWatch(QObject):
    """Checks which media files exist, on a worker thread, since a network drive may be slow."""

    changed = Signal()
    _done = Signal(object, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.missing: frozenset[str] = frozenset()  # media ids
        self._media: tuple[MediaItem, ...] | None = None
        self._busy = False
        self._again = False
        self._done.connect(self._finish)

    def check(self, media: tuple[MediaItem, ...], force: bool = False) -> None:
        if media is self._media and not force:
            return
        self._media = media
        if self._busy:
            self._again = True
            return
        self._busy = True
        watch, items = self, [(m.id, m.path) for m in media if m.path]

        class Job(QRunnable):
            def run(self) -> None:
                gone = frozenset(i for i, path in items if not os.path.exists(path))
                try:
                    watch._done.emit(gone, media)
                except RuntimeError:
                    pass  # the window closed meanwhile

        QThreadPool.globalInstance().start(Job())

    def _finish(self, gone: frozenset[str], _media) -> None:
        self._busy = False
        if gone != self.missing:
            self.missing = gone
            self.changed.emit()
        if self._again:
            self._again = False
            self.check(self._media, force=True)


class ClipPainter(QObject):
    """Tiles of clips, plus the lists of media they need."""

    updated = Signal()

    def __init__(self, view: View, services, parent=None):
        super().__init__(parent)
        self.view = view
        self.thumbs = getattr(services, "thumbs", None)
        self.waves = getattr(services, "waves", None)
        self.offline = OfflineWatch(self)
        self.offline.changed.connect(self.updated)
        self.project: Project | None = None
        self.tl: Timeline | None = None
        self._media: dict[str, MediaItem] = {}
        self._media_src = None
        self._tiles: OrderedDict[tuple, tuple[tuple, set[str], QPixmap]] = OrderedDict()
        self._stale: set[str] = set()  # paths with news since the tiles were drawn
        self._elided: dict[tuple[str, int], str] = {}
        self.font = QFont()
        self.font.setPixelSize(11)
        self.small = QFont()
        self.small.setPixelSize(10)
        self.metrics = QFontMetricsF(self.font)
        self.small_metrics = QFontMetricsF(self.small)
        self.hatch = _hatch(color("text", 40))
        self.hatch_bad = _hatch(color("danger", 120))
        for src in (self.thumbs, self.waves):
            if src is not None and hasattr(src, "ready"):
                src.ready.connect(self._ready)

    def _ready(self, path: str) -> None:
        self._stale.add(path)
        self.updated.emit()

    def set_project(self, project: Project, tl: Timeline | None) -> None:
        self.project, self.tl = project, tl
        if project.media is not self._media_src:
            self._media_src = project.media
            self._media = {m.id: m for m in project.media}
            self.offline.check(project.media)

    def media(self, clip: Clip) -> MediaItem | None:
        return self._media.get(clip.media_id)

    def is_offline(self, clip: Clip) -> bool:
        return clip.kind == "media" and (clip.media_id not in self._media or clip.media_id in self.offline.missing)

    def clear(self) -> None:
        self._tiles.clear()

    # ---- tiles
    def draw_row(self, p: QPainter, row: Row, dpr: float, x0: int = 0, x1: int | None = None) -> None:
        """Draw the part of a row between view x ``x0`` and ``x1``."""
        v = self.view
        if self._stale:
            for key in [k for k, t in self._tiles.items() if t[1] & self._stale]:
                del self._tiles[key]
            self._stale.clear()
        x1 = v.width if x1 is None else x1
        y = int(v.ry(row))
        sx = int(v.x)
        for i in range((x0 + sx) // TILE, (x1 + sx - 1) // TILE + 1):
            pm = self._tile(row, i, dpr)
            if pm is not None:
                p.drawPixmap(i * TILE - sx, y, pm)

    def _tile(self, row: Row, i: int, dpr: float) -> QPixmap | None:
        v, t = self.view, row.track
        f0, f1 = i * TILE / v.ppf, (i + 1) * TILE / v.ppf
        clips = clips_between(t, f0 - 1 / v.ppf, f1 + 1 / v.ppf)
        if not clips:
            return None
        trans = tuple(x for x in t.transitions if x.end >= f0 and x.start <= f1)
        gone = tuple(self.is_offline(c) for c in clips) if self.offline.missing or not self._media else ()
        sig = (clips, trans, gone, tuple(self._media.get(c.media_id) for c in clips))
        key = (t.id, i, v.ppf, row.h, dpr)
        hit = self._tiles.get(key)
        if hit is not None and _same(hit[0], sig):
            self._tiles.move_to_end(key)
            return hit[2]
        pm = QPixmap(math.ceil(TILE * dpr), math.ceil(row.h * dpr))
        pm.setDevicePixelRatio(dpr)
        pm.fill(Qt.GlobalColor.transparent)
        want: set[str] = set()
        q = QPainter(pm)
        q.setFont(self.font)
        ox = i * TILE
        for c in clips:
            self._clip(q, c, t, row.h, ox, want)
        for x in trans:
            self._transition(q, x, row.h, ox)
        q.end()
        self._tiles[key] = (sig, want, pm)
        self._tiles.move_to_end(key)
        while len(self._tiles) > 400:
            self._tiles.popitem(last=False)
        return pm

    def elide(self, text: str, width: float) -> str:
        w = int(width) // 4 * 4
        key = (text, w)
        out = self._elided.get(key)
        if out is None:
            if len(self._elided) > 20000:
                self._elided.clear()
            out = self._elided[key] = self.metrics.elidedText(text, Qt.TextElideMode.ElideRight, w)
        return out

    # ---- one clip
    def _clip(self, p: QPainter, c: Clip, t: Track, h: int, ox: int, want: set[str]) -> None:
        ppf = self.view.ppf
        x0, x1 = round(c.start * ppf) - ox, round(c.end * ppf) - ox
        w = max(x1 - x0 - 1, 1)  # one pixel of gap shows the cut
        vx0, vx1 = max(x0, -4), min(x0 + w, TILE + 4)
        if vx1 <= vx0:
            return
        base = clip_color(c, t.kind)
        offline = self.is_offline(c)
        if offline:
            base = QColor("#5c2f2b")
        if not c.enabled:
            g = base.lightness()
            base = QColor(g // 2 + 18, g // 2 + 19, g // 2 + 21)
        top, bottom = 1, h - 2
        nh = name_height(h)
        full = QRect(vx0, top, vx1 - vx0, bottom - top)
        p.fillRect(full, base)
        body = QRect(vx0, top + nh, vx1 - vx0, bottom - top - nh)
        if w >= 6:
            if t.kind == "audio":
                p.fillRect(body, base.darker(150))
                if not offline:
                    self._wave(p, c, x0, body, want)
            elif c.kind == "subtitle":
                pass
            elif nh or h >= 34:
                p.fillRect(body, base.darker(130))
                if c.kind == "media" and not offline:
                    self._film(p, c, x0, body, want)
        if offline and w >= 6:
            p.fillRect(body, self.hatch_bad)
        if not c.enabled:
            p.fillRect(full, color("bg", 120))
        if w >= 6:
            self._fades(p, c, t.kind, x0, w, top, bottom, h)
            if nh:
                self._line(p, c, t.kind, x0, w, h, vx0, vx1)
        # light top edge and dark right edge, so neighbours read as separate pieces
        p.fillRect(QRect(vx0, top, vx1 - vx0, 1), base.lighter(135))
        if w >= 26:
            self._labels(p, c, t, x0, w, top, h, offline)

    def _labels(self, p: QPainter, c: Clip, t: Track, x0: int, w: int, top: int, h: int, offline: bool) -> None:
        nh = name_height(h) or min(NAME_H, h - 4)
        right = x0 + w - 4
        text_x = x0 + 5
        p.setFont(self.small)
        badges = []
        speed = speed_text(c)
        if speed:
            badges.append((speed, "info"))
        n = effect_count(c)
        if n:
            badges.append(("fx" if n == 1 else f"fx {n}", "accent"))
        if w > 64:
            for text, col in badges:
                bw = self.small_metrics.horizontalAdvance(text) + 8
                if right - bw < text_x + 24:
                    break
                r = QRectF(right - bw, top + (nh - 11) / 2, bw, 12)
                p.fillRect(r, color("bg", 170))
                p.setPen(color(col))
                p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)
                right -= bw + 3
        if c.link_id and w > 70:
            _link_glyph(p, text_x, top + nh / 2, color("text", 150))
            text_x += 13
        p.setFont(self.font)
        text = c.text.replace("\n", " ") if c.kind == "subtitle" and c.text else (c.name or c.kind.capitalize())
        if offline:
            text = f"Missing: {text}"
        room = right - text_x
        if room < 14:
            return
        text = self.elide(text, room)
        base_y = top + (nh + self.metrics.ascent() - self.metrics.descent()) / 2
        if not name_height(h):  # over the picture: a dark plate keeps it readable
            p.fillRect(QRectF(text_x - 3, top + 1, min(self.metrics.horizontalAdvance(text) + 6, room + 4), nh), color("bg", 130))
            base_y = top + 1 + (nh + self.metrics.ascent() - self.metrics.descent()) / 2
        p.setPen(color("text_dim" if not c.enabled else "text"))
        p.drawText(QPointF(text_x, base_y), text)

    def _film(self, p: QPainter, c: Clip, x0: int, body: QRect, want: set[str]) -> None:
        item = self.media(c)
        if item is None or item.video is None or self.thumbs is None or body.height() < 16:
            return
        vi = item.video
        vw, vh = (vi.height, vi.width) if vi.rotation % 180 else (vi.width, vi.height)
        tw = max(8.0, body.height() * vw * float(vi.pixel_aspect or 1) / max(vh, 1))
        want.add(item.path)
        height = round(body.height() * p.device().devicePixelRatio())
        near = getattr(self.thumbs, "near", None)
        ppf, fps = self.view.ppf, self.tl.fps
        p.save()
        p.setClipRect(body)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        still = item.kind == "image"
        # Cells are pinned to the source, so trimming a head slides the clip's edge, not its pictures.
        speed = 1.0 if isinstance(c.speed, Animated) else float(c.speed)
        spp = speed / (ppf * float(fps))  # source seconds for each pixel
        phase = (float(c.source_in) / spp) % tw if spp and not still else 0.0
        step = _time_grid(tw * abs(spp)) if spp else Fraction(1)
        k = math.floor((body.left() - x0 + phase) / tw)
        x = x0 - phase + k * tw
        while x < body.right() + 1:
            cx = max(x, x0)
            if still:
                ts = Fraction(0)
            else:
                if isinstance(c.speed, Animated):
                    ts = source_time(c, round(max(0.0, (cx - x0) / ppf)), fps)
                else:
                    ts = c.source_in + Fraction((x + tw * 0.02 - x0) * spp).limit_denominator(100000)
                ts = max(Fraction(0), math.floor(ts / step) * step)
                if item.duration and ts >= item.duration:
                    ts = max(Fraction(0), item.duration - Fraction(1, 10))
            img = self.thumbs.get(item.path, item.kind, ts, height)
            if img is None and near is not None:
                img = near(item.path, ts, height)  # something close by until the right one is ready
            if img is not None and not img.isNull():
                p.drawImage(QRectF(x, body.top(), tw, body.height()), img)
                p.fillRect(QRectF(x + tw - 0.5, body.top(), 1, body.height()), color("bg", 90))
            x += tw
        p.restore()

    def _wave(self, p: QPainter, c: Clip, x0: int, body: QRect, want: set[str]) -> None:
        item = self.media(c)
        if item is None or item.audio is None or self.waves is None or body.height() < 6:
            return
        want.add(item.path)
        peaks = self.waves.get(item.path)
        if peaks is None:
            p.fillRect(QRect(body.left(), body.center().y(), body.width(), 1), color("wave", 90))
            return
        ppf, fps = self.view.ppf, self.tl.fps
        left, cols = body.left(), body.width()
        f = (np.arange(cols) + left - x0) / ppf  # frames from the clip's start
        if isinstance(c.speed, Animated):
            t0 = float(source_time(c, max(0, int(f[0])), fps))
            t1 = float(source_time(c, max(1, int(f[-1]) + 1), fps))
        else:
            k = float(c.speed) / float(fps)
            t0, t1 = float(c.source_in) + f[0] * k, float(c.source_in) + (f[-1] + 1 / ppf) * k
        back = t1 < t0
        data = np.asarray(peaks.slice(min(t0, t1), max(t0, t1), cols), np.float32)
        if len(data) != cols:
            return
        if back:
            data = data[::-1]
        g = c.audio.gain_db
        if isinstance(g, Animated):
            db = np.array([evaluate(g, x) for x in f[:: 4]], np.float32)
            gain = np.interp(np.arange(cols), np.arange(0, cols, 4), 10 ** (db / 20))
        else:
            gain = np.full(cols, 10 ** (float(g) / 20), np.float32)
        if c.audio.fade_in:
            gain = gain * np.clip(f / c.audio.fade_in, 0, 1)
        if c.audio.fade_out:
            gain = gain * np.clip((c.duration - f) / c.audio.fade_out, 0, 1)
        data = np.clip(data * gain[:, None], -1, 1)
        h = body.height()
        mid = h / 2
        # Coverage of each pixel by the bar from max to min: smooth edges with no path to fill.
        hi, lo = mid - data[:, 1] * (mid - 1) - 0.5, mid - data[:, 0] * (mid - 1) + 0.5
        yy = np.arange(h, dtype=np.float32)[:, None]
        cover = np.clip(np.minimum(yy + 1, lo) - np.maximum(yy, hi), 0, 1)
        col = color("wave")
        a = cover * (0.45 if not c.enabled else 0.9)
        px = np.empty((h, cols, 4), np.uint8)
        px[..., 0], px[..., 1], px[..., 2], px[..., 3] = a * col.blue(), a * col.green(), a * col.red(), a * 255
        img = QImage(px.data, cols, h, cols * 4, QImage.Format.Format_ARGB32_Premultiplied)
        p.drawImage(QPointF(left, body.top()), img)

    def _fades(self, p: QPainter, c: Clip, kind: str, x0: int, w: int, top: int, bottom: int, h: int) -> None:
        fi, fo = (c.audio.fade_in, c.audio.fade_out) if kind == "audio" else (c.fade_in, c.fade_out)
        if not fi and not fo:
            return
        ppf = self.view.ppf
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        t = top + name_height(h)
        for n, x, d in ((fi, x0, 1), (fo, x0 + w, -1)):
            if not n:
                continue
            fx = x + d * min(n * ppf, w)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(color("bg", 150))
            p.drawPolygon(QPolygonF([QPointF(x, t), QPointF(fx, t), QPointF(x, bottom)]))
            p.setPen(QPen(color("text", 200), 1.2))
            p.drawLine(QPointF(x, bottom), QPointF(fx, t))
        p.restore()

    def _line(self, p: QPainter, c: Clip, kind: str, x0: int, w: int, h: int, vx0: int, vx1: int, strong: bool = False) -> None:
        if c.kind == "subtitle":
            return
        param = line_param(c, kind)
        animated = isinstance(param, Animated)
        if kind != "audio" and not animated and param >= 1 and not strong:
            return
        ppf = self.view.ppf
        p.save()
        p.setClipRect(QRect(vx0, 0, vx1 - vx0, h))
        col = color("focus" if strong else "text", 255 if strong else 150)
        p.setPen(QPen(col, 1.4 if strong else 1.0))
        if not animated:
            y = line_y(param, kind, h)
            p.drawLine(QPointF(vx0, y), QPointF(vx1, y))
        else:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            pts = [QPointF(x, line_y(evaluate(param, (x - x0) / ppf), kind, h)) for x in range(vx0, vx1 + 3, 3)]
            p.drawPolyline(QPolygonF(pts))
            p.setBrush(col)
            p.setPen(QPen(color("bg"), 1))
            for k in param.keys:
                x = x0 + k.frame * ppf
                if vx0 - 5 < x < vx1 + 5:
                    y = line_y(k.value, kind, h)
                    p.drawPolygon(QPolygonF([QPointF(x - 4, y), QPointF(x, y - 4), QPointF(x + 4, y), QPointF(x, y + 4)]))
        p.restore()

    def draw_line(self, p: QPainter, c: Clip, row: Row) -> None:
        """The level line drawn strongly over the tiles, for a selected or hovered clip."""
        v = self.view
        x0, x1 = v.px(c.start), v.px(c.end)
        p.save()
        p.translate(0, v.ry(row))
        self._line(p, c, row.track.kind, x0, x1 - x0, row.h, max(0, x0), min(v.width, x1 - 1), True)
        p.restore()

    def _transition(self, p: QPainter, x, h: int, ox: int) -> None:
        from ...effects import registry

        ppf = self.view.ppf
        x0, x1 = round(x.start * ppf) - ox, round(x.end * ppf) - ox
        top, bottom = body_rect(h)
        r = QRectF(x0, top, max(x1 - x0 - 1, 3), bottom - top)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(color("text", 190), 1))
        p.setBrush(color("bg", 175))
        p.drawRect(r.adjusted(0.5, 0.5, -0.5, -0.5))
        p.setPen(QPen(color("text", 120), 1))
        p.setBrush(color("text", 38))
        p.drawPolygon(QPolygonF([QPointF(r.left() + 1, r.top() + 1), QPointF(r.left() + 1, r.bottom() - 1), QPointF(r.right() - 1, r.bottom() - 1)]))
        if r.width() > 46 and r.height() >= 14:
            d = registry.get(x.type)
            p.setFont(self.small)
            p.setPen(color("text"))
            p.drawText(r.adjusted(4, 0, -4, 0), Qt.AlignmentFlag.AlignCenter,
                       self.small_metrics.elidedText(d.name if d else x.type, Qt.TextElideMode.ElideRight, r.width() - 8))
        p.restore()


def _same(a: tuple, b: tuple) -> bool:
    """Same objects, not equal ones: comparing whole clips would cost more than drawing them."""
    for x, y in zip(a, b, strict=True):
        if len(x) != len(y) or any(i is not j for i, j in zip(x, y, strict=True)):
            return False
    return True


def _time_grid(seconds: float) -> Fraction:
    """A power of two step no longer than ``seconds``, so nearby zooms ask for the same thumbnails."""
    e = math.floor(math.log2(max(seconds, 1 / 64)))
    return Fraction(2) ** e


def _hatch(c: QColor) -> QBrush:
    pm = QPixmap(8, 8)
    pm.fill(Qt.GlobalColor.transparent)
    q = QPainter(pm)
    q.setRenderHint(QPainter.RenderHint.Antialiasing)
    q.setPen(QPen(c, 1.2))
    for d in (-8, 0, 8):
        q.drawLine(d - 1, 9, d + 9, -1)
    q.end()
    return QBrush(pm)


def _link_glyph(p: QPainter, x: float, y: float, c: QColor) -> None:
    p.setPen(QPen(c, 1))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRect(QRectF(x, y - 2, 5, 4))
    p.drawRect(QRectF(x + 4, y - 2, 5, 4))
