"""The timeline's picture and pointer: ruler and tracks in one painted widget."""

from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction

from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QFontMetricsF, QGuiApplication, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QLineEdit, QToolTip, QWidget

from ...model import ops
from ...model.timecode import format_tc, parse_tc
from ...model.types import Timeline, source_time
from ..theme import color
from . import gestures as g
from .cursors import cursor
from .dialogs import upright
from .hits import Hit, fade_handle_x, has_handles, hit_test, ruler_hit
from .paint import ClipPainter, clip_color, name_height, shown_name
from .view import clamp_height, clips_between

RULER = 36
MEDIA_MIME = "application/x-splicewell-media"
PARTS_MIME = "application/x-splicewell-media-parts"  # b"video" or b"audio": only that part of the media
EFFECT_MIME = "application/x-splicewell-effect"
Mod = Qt.KeyboardModifier
SCROLL_ZONE = 26
PREVIEW_H = 72  # height of the frames shown while trimming


class TimelineCanvas(QWidget):
    menu_requested = Signal(object, object)  # Hit or ("ruler", marker), global position
    marker_edit_requested = Signal(object)
    files_dropped = Signal(list, object)  # paths, a dict saying where

    def __init__(self, ctrl, painter: ClipPainter, parent=None):
        super().__init__(parent)
        self.ctrl, self.session, self.view = ctrl, ctrl.session, ctrl.view
        self.painter = painter
        self.gesture: g.Gesture | None = None
        self.hover = Hit()
        self.anchor = ""  # last clicked clip, for Shift+click
        self.mouse: QPointF | None = None
        self._press_button = Qt.MouseButton.NoButton
        self._drop: dict | None = None
        self._playhead_x = 0
        self.playing = False
        self._last_mods = Mod.NoModifier
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setMinimumHeight(120)
        self.setAccessibleName("Timeline")
        self.small = QFont()
        self.small.setPixelSize(11)
        self.fm = QFontMetricsF(self.small)
        self._scroll = QTimer(self)
        self._scroll.setInterval(25)
        self._scroll.timeout.connect(self._autoscroll)
        s = self.session
        s.project_changed.connect(lambda _o, _n: self.reload())
        s.timeline_changed.connect(lambda _i: self.reload())
        s.selection_changed.connect(self.update)
        s.selection_changed.connect(self._describe)
        s.selection_changed.connect(self._reveal_selected)
        s.playhead_changed.connect(self._playhead_moved)
        s.tool_changed.connect(lambda _t: self._refresh_hover())
        self.view.changed.connect(self.update)
        ctrl.gap_changed.connect(self.update)
        painter.updated.connect(self.update)
        self.reload()

    def sizeHint(self) -> QSize:
        return QSize(900, 320)

    # ---- state
    @property
    def tl(self) -> Timeline | None:
        """What is drawn: the drag's preview, or the project."""
        if self.gesture is not None and self.gesture.preview is not None:
            return self.gesture.preview
        return self.session.timeline

    def reload(self) -> None:
        if self.gesture is not None and self.gesture.base is not self.session.timeline and not isinstance(self.gesture, g.Live):
            if self.session.timeline is None or self.session.timeline.id != self.gesture.base.id:
                self.gesture = None
        self._show(self.tl)

    def _show(self, tl: Timeline | None) -> None:
        y = self.view.y
        self.view.set_timeline(tl)
        if self.gesture is not None:
            self.view.y = y  # rows must not jump under the hand
        self.painter.set_project(self.session.project, tl, final=self.gesture is None)
        self.view.changed.emit()

    def resizeEvent(self, e) -> None:
        self.view.resize(self.width(), max(1, self.height() - RULER))

    def _reveal_selected(self) -> None:
        """A clip that a command just placed or picked may be on a track out of sight. Clicks are left alone."""
        sel = self.session.selection
        if sel and self.gesture is None and not QGuiApplication.mouseButtons():
            self.view.reveal_rows([r for r in self.view.rows if any(c.id in sel for c in r.track.clips)])

    def _playhead_moved(self, frame: int) -> None:
        v = self.view
        if self.gesture is None:
            if self.playing and self.ctrl.follow == "smooth":
                v.set_x(frame * v.ppf - v.width / 2)
            elif self.playing and self.ctrl.follow == "page":
                x = v.fx(frame)
                if x > v.width - 12 or x < 0:
                    v.set_x(frame * v.ppf - v.width * 0.06)
            elif not self.playing:
                v.reveal(frame)
        for x in (self._playhead_x, v.px(frame)):
            self.update(x - 9, 0, 19, self.height())
        self._playhead_x = v.px(frame)

    # ---- painting
    def paintEvent(self, e) -> None:
        p = QPainter(self)
        r = e.rect()
        tl = self.tl
        p.fillRect(r, color("bg"))
        if tl is None:
            p.setPen(color("text_dim"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "There is no timeline yet. Make one with New timeline.")
            return
        x0, x1 = r.left(), r.right() + 1
        p.save()
        p.setClipRect(QRect(0, RULER, self.width(), self.height() - RULER).intersected(r))
        p.translate(0, RULER)
        self._paint_tracks(p, tl, x0, x1)
        self._paint_over(p, tl, x0, x1)
        p.restore()
        if r.top() < RULER:
            self._paint_ruler(p, tl, x0, x1)
        self._paint_playhead(p)
        if self.gesture is not None and self.gesture.started and self.gesture.tip:
            self._paint_tip(p, self.gesture.tip, self.gesture.pos, self._pictures(self.gesture.pictures))
        elif self._drop and self._drop.get("tip"):
            self._paint_tip(p, self._drop["tip"], self._drop["pos"])

    def _paint_tracks(self, p: QPainter, tl: Timeline, x0: int, x1: int) -> None:
        v, dpr = self.view, self.devicePixelRatioF()
        self.painter.begin()
        solo = {k: any(t.solo for t in tl.tracks if t.kind == k) for k in ("video", "audio")}
        w = x1 - x0
        for row in v.rows:
            y = int(v.ry(row))
            if y > v.height or y + row.h < 0:
                continue
            t = row.track
            p.fillRect(QRect(x0, y, w, row.h - 1), color("panel"))
            self.painter.draw_row(p, row, dpr, x0, x1)
            if t.muted or (solo.get(t.kind) and not t.solo):
                p.fillRect(QRect(x0, y, w, row.h - 1), color("bg", 150))
            if t.locked:
                p.setBrushOrigin(-int(v.x) % 8, 0)
                p.fillRect(QRect(x0, y, w, row.h - 1), self.painter.hatch)
        if tl.in_point is not None or tl.out_point is not None:
            a = v.px(tl.in_point or 0)
            b = v.px(tl.out_point) if tl.out_point is not None else v.width
            p.fillRect(QRect(a, 0, b - a, v.height), color("text", 9))
            p.setPen(QPen(color("text", 90), 1, Qt.PenStyle.DotLine))
            for f in (tl.in_point, tl.out_point):
                if f is not None:
                    p.drawLine(v.px(f), 0, v.px(f), v.height)

    def _paint_over(self, p: QPainter, tl: Timeline, x0: int, x1: int) -> None:
        v, sel = self.view, self.session.selection
        gap = self.ctrl.gap
        if gap and (row := v.row_of(gap[0])):
            a, b = v.px(gap[1]), v.px(gap[2])
            p.setPen(QPen(color("focus"), 1))
            p.setBrush(color("focus", 36))
            p.drawRect(QRectF(a + 0.5, v.ry(row) + 1.5, max(b - a - 2, 1), row.h - 4))
        self._sticky_names(p, tl, x0)
        if sel:
            self._outlines(p, sel, x0, x1)
        self._paint_handles(p)
        ges = self.gesture
        if ges is not None and ges.started:
            ges.paint(p)
            if isinstance(ges, g.MoveClips) and ges.mods & Mod.ControlModifier and ges.last:
                g.draw_insert_mark(p, v.px(ges.first + ges.last[0]), 0, v.height)
        snap = ges.snap if ges is not None else (self._drop or {}).get("snap")
        if snap is not None:
            p.setPen(QPen(color("focus"), 1, Qt.PenStyle.DashLine))
            p.drawLine(v.px(snap), 0, v.px(snap), v.height)
        if ges is None and self.session.tool == "razor" and self.mouse is not None and self.hover.clip is not None:
            self._paint_razor(p)
        if self._drop:
            self._paint_ghost(p)

    def _outlines(self, p: QPainter, sel: frozenset[str], x0: int, x1: int) -> None:
        """Frames around what is selected, drawn as filled edges in one call, which is much faster than strokes."""
        v, edges = self.view, []

        def frame(a: int, y: int, b: int, h: int) -> None:
            n = 2 if b - a > 5 else 1
            a, b = max(a, -8), min(b, v.width + 8)
            edges.extend((QRect(a, y, b - a, n), QRect(a, y + h - n, b - a, n), QRect(a, y, n, h), QRect(b - n, y, n, h)))

        f0, f1 = v.xf(x0 - 3), v.xf(x1 + 3)
        for row in v.rows:
            y = int(v.ry(row))
            if y > v.height or y + row.h < 0:
                continue
            for c in clips_between(row.track, f0, f1):
                if c.id in sel:
                    a = v.px(c.start)
                    frame(a, y + 1, max(v.px(c.end) - 1, a + 1), row.h - 3)
            nh = name_height(row.h)
            for t in row.track.transitions:
                if t.id in sel:
                    frame(v.px(t.start) - 1, y + 1 + nh, v.px(t.end), row.h - 3 - nh)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color("accent"))
        p.drawRects(edges)

    def _sticky_names(self, p: QPainter, tl: Timeline, x0: int) -> None:
        """A clip that starts left of the view shows its name at the edge of the view."""
        if x0 > 300:
            return
        v, f0 = self.view, self.view.xf(0)
        p.setFont(self.painter.font)
        for row in v.rows:
            for c in clips_between(row.track, f0, f0 + 1):
                a, b = v.px(c.start), v.px(c.end)
                nh = name_height(row.h)
                if a < 0 and b > 60 and nh and c.kind != "subtitle":
                    text = self.painter.elide(shown_name(c), min(b - 20, 260))
                    y = v.ry(row) + 1
                    tw = self.painter.metrics.horizontalAdvance(text)
                    base = clip_color(c, row.track.kind) if c.enabled else color("raised")
                    p.fillRect(QRectF(0, y + 1, tw + (27 if a > -40 and c.link_id else 12), nh - 1), base)
                    p.setPen(color("text", 210))
                    m = self.painter.metrics
                    p.drawText(QPointF(6, y + (nh + m.ascent() - m.descent()) / 2), text)

    def _paint_handles(self, p: QPainter) -> None:
        """Fade handles and the level line, on the clip under the pointer and on a single selection."""
        if self.session.tool != "select" or self.tl is None:
            return
        hover = self.gesture.hit if self.gesture is not None and self.gesture.hit else self.hover
        if isinstance(self.gesture, (g.MoveClips, g.RubberBand)) and self.gesture.started:
            return
        show = {}
        if hover.clip is not None:
            show[hover.clip.id] = True
        if len(self.session.selection) <= 4:
            show.update({i: True for i in self.session.selection})
        for cid in show:
            found = self.tl.find_clip(cid)
            row = self.view.row_of(found[0].id) if found else None
            if row is None or row.track.locked or not has_handles(self.view, found[1], row):
                continue
            c, kind, v = found[1], found[0].kind, self.view
            if kind == "audio" or cid in self.session.selection:
                hot = hover.clip is not None and hover.clip.id == cid and hover.kind in ("line", "key")
                if hot or kind != "audio":
                    self.painter.draw_line(p, c, row)
            p.save()
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            y = v.ry(row) + name_height(row.h) + 6
            for x, which in zip(fade_handle_x(v, c, kind), ("fade_in", "fade_out"), strict=True):
                hot = hover.kind == which and hover.clip is not None and hover.clip.id == cid
                p.setPen(QPen(color("bg"), 1))
                p.setBrush(color("focus" if hot else "text"))
                p.drawEllipse(QPointF(x, y), 4.5 if hot else 3.5, 4.5 if hot else 3.5)
            p.restore()

    def _paint_razor(self, p: QPainter) -> None:
        f, snap = self._razor_frame()
        v = self.view
        x = v.px(f)
        rows = v.rows if self._mods() & Mod.ShiftModifier else [self.hover.row]
        if not (self._mods() & Mod.ShiftModifier):
            ids = self.ctrl.with_links({self.hover.clip.id})
            rows = [r for r in v.rows if any(c.id in ids for c in r.track.clips)]
        p.setPen(QPen(color("focus" if snap else "text"), 1))
        for row in rows:
            p.drawLine(QPointF(x + 0.5, v.ry(row) + 1), QPointF(x + 0.5, v.ry(row) + row.h - 3))

    def _paint_ghost(self, p: QPainter) -> None:
        d = self._drop
        v = self.view
        if d.get("insert") and d.get("boxes"):
            g.draw_insert_mark(p, v.px(d["frame"]), 0, v.height)
        for y, h, f0, f1, ok in d.get("boxes", ()):
            a, b = v.px(f0), v.px(f1)
            col = "focus" if ok else "danger"
            p.setPen(QPen(color(col), 1.5))
            p.setBrush(color(col, 60))
            p.drawRect(QRectF(a + 0.5, y + 1.5, max(b - a - 2, 3), h - 4))

    # ---- ruler
    def _steps(self, fps: Fraction) -> tuple[int, int]:
        """(frames between labels, frames between small ticks)"""
        n = max(1, round(fps))
        need = (self.fm.horizontalAdvance("00:00:00:00") + 26) / self.view.ppf
        for step, sub in ((1, 1), (2, 1), (5, 1), (10, 2)):
            if step >= need and step < n:
                return step, sub
        for s, parts in ((1, 4 if n % 4 == 0 else 5), (2, 4), (5, 5), (10, 5), (15, 3), (30, 6), (60, 4), (120, 4), (300, 5), (600, 5),
                         (900, 3), (1800, 6), (3600, 4), (7200, 4), (18000, 5), (36000, 5)):
            if s * n >= need:
                return s * n, max(1, s * n // parts)
        return 36000 * n, 7200 * n

    def _paint_ruler(self, p: QPainter, tl: Timeline, x0: int, x1: int) -> None:
        v = self.view
        p.fillRect(QRect(x0, 0, x1 - x0, RULER), color("panel"))
        if tl.in_point is not None or tl.out_point is not None:
            a = max(-4, v.px(tl.in_point or 0))
            b = min(v.width + 4, v.px(tl.out_point) if tl.out_point is not None else v.px(tl.duration))
            p.fillRect(QRect(a, 0, b - a, 16), color("accent", 46))
            p.fillRect(QRect(a, 0, b - a, 2), color("accent"))
            for f, d in ((tl.in_point, 1), (tl.out_point, -1)):
                if f is not None:
                    x = v.px(f)
                    p.fillRect(QRect(x if d > 0 else x - 2, 0, 2, 16), color("accent"))
                    p.fillRect(QRect(x if d > 0 else x - 6, 14, 6, 2), color("accent"))
        step, sub = self._steps(tl.fps)
        offset = self.start_offset(tl)
        p.setFont(self.small)
        f = max(0, int(v.xf(x0 - 100)) // sub * sub)
        end = v.xf(x1 + 4)
        minor, major, label = color("text_faint", 150), color("text_faint"), color("text_dim")
        while f <= end:
            x = v.px(f)
            if f % step == 0:
                p.fillRect(QRect(x, RULER - 12, 1, 12), major)
                p.setPen(label)
                p.drawText(QPointF(x + 5, 14), format_tc(f + offset, tl.fps, tl.drop_frame))
            else:
                p.fillRect(QRect(x, RULER - 6, 1, 6), minor)
            f += sub
        p.fillRect(QRect(x0, RULER - 1, x1 - x0, 1), color("line"))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for m in tl.markers:
            x = v.px(m.frame)
            w = v.px(m.frame + m.duration) - x if m.duration > 1 else 0
            if x > x1 + 8 or x + w < x0 - 200:
                continue
            col = color(m.color)
            if w:
                p.fillRect(QRect(x, RULER - 8, w, 7), color(m.color, 130))
                p.fillRect(QRect(x + w - 2, RULER - 10, 2, 9), col)
            p.setPen(QPen(color("bg"), 1))
            p.setBrush(col)
            p.drawPolygon(QPolygonF([QPointF(x - 5, RULER - 16), QPointF(x + 5, RULER - 16), QPointF(x + 5, RULER - 8),
                                     QPointF(x, RULER - 2), QPointF(x - 5, RULER - 8)]))
            if m.name:
                nxt = min((v.px(n.frame) for n in tl.markers if n.frame > m.frame), default=10**9)
                room = min(nxt - x - 14, 140)
                if room > 20:
                    text = self.fm.elidedText(m.name, Qt.TextElideMode.ElideRight, room)
                    p.fillRect(QRectF(x + 7, RULER - 15, self.fm.horizontalAdvance(text) + 4, 13), color("panel", 220))
                    p.setPen(col.lighter(125))
                    p.drawText(QPointF(x + 9, RULER - 4), text)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)

    @staticmethod
    def start_offset(tl: Timeline) -> int:
        try:
            return parse_tc(tl.start_timecode, tl.fps, tl.drop_frame)
        except ValueError:
            return 0

    def _paint_playhead(self, p: QPainter) -> None:
        x = self.view.px(self.session.playhead)
        self._playhead_x = x
        if x < -8 or x > self.width() + 8:
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color("playhead"))
        p.drawPolygon(QPolygonF([QPointF(x - 6, RULER - 16), QPointF(x + 7, RULER - 16), QPointF(x + 7, RULER - 8),
                                 QPointF(x + 0.5, RULER - 1), QPointF(x - 6, RULER - 8)]))
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        p.fillRect(QRect(x, RULER - 4, 1, self.height()), color("playhead"))

    def _pictures(self, frames) -> list[tuple]:
        """[(image or None, width)] for the frames that a trim shows beside its tip."""
        out, thumbs = [], self.painter.thumbs
        if thumbs is None:
            return out
        for c, f in frames:
            item = self.painter.media(c)
            if item is None or item.video is None or self.painter.is_offline(c):
                continue
            t = max(Fraction(0), source_time(c, f, self.tl.fps)) if item.kind != "image" else Fraction(0)
            h = round(PREVIEW_H * self.devicePixelRatioF())
            img = thumbs.get(item.path, item.kind, t, h)
            if img is None:  # the nearest picture the film strip already has, until the exact one is ready
                img = next((x for k in (1, 2, 4) if (x := thumbs.near(item.path, t, h // k)) is not None), None)
            w, vh = upright(item.video)
            out.append((img, min(PREVIEW_H * w / max(vh, 1), 220)))
        return out

    def _paint_tip(self, p: QPainter, lines: list[str], pos: QPointF, pictures=()) -> None:
        p.setFont(self.small)
        pw = sum(w for _i, w in pictures) + 4 * max(len(pictures) - 1, 0)
        w = max(max(self.fm.horizontalAdvance(s) for s in lines) + 16, pw + 8 if pictures else 0)
        lh, ph = 15, PREVIEW_H + 4 if pictures else 0
        h = lh * len(lines) + 8 + ph
        x = pos.x() + 16
        y = pos.y() + RULER + 18
        if x + w > self.width() - 4:
            x = pos.x() - w - 12
        if y + h > self.height() - 4:
            y = pos.y() + RULER - h - 12
        x, y = max(4, min(x, self.width() - w - 4)), max(4, min(y, self.height() - h - 4))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(color("line"), 1))
        p.setBrush(color("bg", 238))
        p.drawRoundedRect(QRectF(round(x) + 0.5, round(y) + 0.5, w, h), 4, 4)
        px = round(x) + 4
        for img, iw in pictures:
            r = QRectF(px, round(y) + 4, iw, PREVIEW_H)
            p.fillRect(r, color("field"))
            if img is not None:
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                p.drawImage(r, img)
            px += iw + 4
        for i, s in enumerate(lines):
            p.setPen(color("text" if i == 0 else "text_dim"))
            p.drawText(QPointF(round(x) + 8, round(y) + ph + 15 + i * lh), s)

    # ---- pointer
    def _mods(self):
        return self._last_mods

    def _local(self, pos: QPointF) -> QPointF:
        return QPointF(pos.x(), pos.y() - RULER)

    def _hit(self, pos: QPointF) -> Hit:
        return hit_test(self.view, self.session.timeline, pos, self.session.selection, self.session.tool)

    def _refresh_hover(self) -> None:
        if self.mouse is not None:
            self._hover(self.mouse)
        self.update()

    def _hover(self, pos: QPointF) -> None:
        self.mouse = pos
        old = self.hover
        if pos.y() < RULER:
            self.hover = Hit()
            kind, _m = ruler_hit(self.view, self.session.timeline, pos.x(), pos.y())
            self.setCursor(cursor("size" if kind in ("in", "out", "marker_end") else "point" if kind == "marker" else "arrow"))
        else:
            self.hover = self._hit(self._local(pos))
            self.setCursor(cursor(self._cursor_for(self.hover)))
        a, b = old, self.hover
        if (a.kind, a.key, a.clip and a.clip.id) != (b.kind, b.key, b.clip and b.clip.id) or self.session.tool == "razor":
            self.update()

    def _cursor_for(self, h: Hit) -> str:
        tool = self.session.tool
        if tool in ("hand", "zoom"):
            return tool
        locked = h.row is not None and h.row.track.locked
        if locked and h.kind not in ("empty", "none"):
            return "no"
        if tool == "razor":
            return "razor" if h.clip is not None else "arrow"
        if tool in ("slip", "slide"):
            return tool if h.clip is not None else "arrow"
        ripple = tool == "trim"
        if h.kind == "clip" and ripple:
            return "slide" if h.upper else "slip"
        return {"edge_in": "ripple_in" if ripple else "trim_in", "edge_out": "ripple_out" if ripple else "trim_out", "cut": "roll",
                "fade_in": "size", "fade_out": "size", "line": "level", "key": "key", "trans_in": "size", "trans_out": "size"}.get(h.kind, "arrow")

    def _start(self, pos: QPointF, mods) -> g.Gesture | None:
        """Which gesture a left press starts, by tool and by what is under the pointer."""
        h, tool = self._hit(pos), self.session.tool
        if tool == "hand":
            return g.Pan(self, pos, mods)
        if tool == "zoom":
            return g.ZoomBox(self, pos, mods, h)
        if h.row is not None and h.row.track.locked:
            self.ctrl.say(f"{h.row.track.name} is locked")
            return None
        if h.kind in ("empty", "none", "above", "below", "middle"):
            return g.RubberBand(self, pos, mods, h) if tool != "razor" else None
        if tool == "razor":
            f, _s = self._razor_frame()
            self.ctrl.split_at(f, None if mods & Mod.ShiftModifier else h.clip.id)
            return None
        if h.kind in ("trans", "trans_in", "trans_out"):
            keep = self.session.selection if mods & (Mod.ShiftModifier | Mod.ControlModifier) else frozenset()
            self.session.set_selection(keep | {h.trans.id})
            return g.TransitionEdge(self, pos, mods, h) if h.kind != "trans" else None
        if tool == "slip" or (tool == "trim" and h.kind == "clip" and not h.upper):
            return g.Slip(self, pos, mods, h)
        if tool == "slide" or (tool == "trim" and h.kind == "clip"):
            return g.Slide(self, pos, mods, h)
        if h.kind == "cut":
            return g.Roll(self, pos, mods, h)
        if h.kind in ("edge_in", "edge_out"):
            return g.Trim(self, pos, mods, h, h.kind[5:], tool == "trim")
        if h.kind in ("fade_in", "fade_out"):
            return g.Fade(self, pos, mods, h)
        if h.kind == "key" or (h.kind == "line" and not mods & (Mod.ShiftModifier | Mod.ControlModifier)):
            return g.Level(self, pos, mods, h)
        return g.MoveClips(self, pos, mods, h)

    def _razor_frame(self) -> tuple[int, bool]:
        f = self.view.xf(self.mouse.x())
        if self.session.snapping and self.tl:
            f2 = self.session.playhead
            if abs(f2 - f) * self.view.ppf <= g.SNAP_PX:
                return f2, True
            pts = ops.snap_points(self.tl, set())
            best = min(pts, key=lambda q: abs(q - f), default=None)
            if best is not None and abs(best - f) * self.view.ppf <= g.SNAP_PX / 2:
                return best, True
        return max(0, round(f)), False

    def mousePressEvent(self, e) -> None:
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if self.gesture is not None or self.session.timeline is None:
            return
        pos, mods = e.position(), e.modifiers()
        self._last_mods = mods
        self.mouse = pos
        self._press_button = e.button()
        if e.button() == Qt.MouseButton.MiddleButton:
            self.gesture = g.Pan(self, self._local(pos), mods)
            self.setCursor(cursor("grab"))
        elif e.button() == Qt.MouseButton.LeftButton:
            if pos.y() < RULER:
                kind, m = ruler_hit(self.view, self.session.timeline, pos.x(), pos.y())
                if kind in ("marker", "marker_end"):
                    self.gesture = g.MarkerDrag(self, self._local(pos), mods, m, kind == "marker_end")
                elif kind in ("in", "out"):
                    self.gesture = g.RangeDrag(self, self._local(pos), mods, kind)
                else:
                    self.gesture = g.Scrub(self, self._local(pos), mods)
            else:
                self.gesture = self._start(self._local(pos), mods)
                if isinstance(self.gesture, g.Pan):
                    self.setCursor(cursor("grab"))
            self.update()

    def mouseMoveEvent(self, e) -> None:
        self._last_mods = e.modifiers()
        if self.gesture is None:
            self._hover(e.position())
            return
        self.mouse = e.position()
        self._move(e.modifiers())

    def _move(self, mods) -> None:
        ges = self.gesture
        ges.moved(self._local(self.mouse), mods)
        if self.gesture is not ges:
            return
        if ges.started and ges.preview is not None:
            self._show(ges.preview)
        self.update()
        x = self.mouse.x()
        if ges.started and ges.autoscroll and (x < ges.zone or x > self.width() - ges.zone):
            if not self._scroll.isActive():
                self._scroll.start()
        else:
            self._scroll.stop()

    def _autoscroll(self) -> None:
        ges = self.gesture
        if ges is None or self.mouse is None:
            self._scroll.stop()
            return
        x = self.mouse.x()
        over = x - (self.width() - ges.zone) if x > self.width() / 2 else x - ges.zone
        if (over > 0) != (x > self.width() / 2) or over == 0:
            self._scroll.stop()
            return
        v, old = self.view, self.view.x
        room = v.x + over * 0.5
        # going right may pass the end of the last clip: a drag may need the space
        v.x = float(round(min(max(0.0, room), max(v.max_x(), v.x) + (20 if over > 0 else 0))))
        if v.x != old:
            v.changed.emit()
            self._move(self._last_mods)

    def mouseReleaseEvent(self, e) -> None:
        ges = self.gesture
        if ges is None or e.button() != self._press_button:
            return
        self._scroll.stop()
        ges.mods = e.modifiers()
        ges.finish() if ges.started else ges.click()
        self._end_gesture()
        self._hover(e.position())

    def _end_gesture(self) -> None:
        self.gesture = None
        self._show(self.session.timeline)
        self.update()

    def cancel_gesture(self) -> bool:
        if self.gesture is None:
            return False
        self._scroll.stop()
        ges, self.gesture = self.gesture, None
        ges.cancel()
        self._end_gesture()
        return True

    def mouseDoubleClickEvent(self, e) -> None:
        if e.button() != Qt.MouseButton.LeftButton:
            return
        pos = e.position()
        if pos.y() < RULER:
            kind, m = ruler_hit(self.view, self.session.timeline, pos.x(), pos.y())
            if m is not None:
                self.marker_edit_requested.emit(m)
                return
            self.mousePressEvent(e)
            return
        h = self._hit(self._local(pos))
        if h.kind == "clip" and self.session.tool == "select":
            if h.clip.kind == "subtitle":
                self.edit_subtitle(h.clip.id)
            else:
                self.ctrl.open_clip(h.clip)
        else:
            self.mousePressEvent(e)

    def edit_subtitle(self, clip_id: str) -> None:
        """Type over a subtitle where it stands."""
        found = self.tl.find_clip(clip_id)
        row = self.view.row_of(found[0].id) if found else None
        if row is None or row.track.locked:
            return
        c, v = found[1], self.view
        x0, x1 = max(0, v.px(c.start)), min(self.width(), v.px(c.end))
        ed = QLineEdit(c.text.replace("\n", " / "), self)
        ed.setToolTip("Type / between two lines")
        ed.setAccessibleName("Subtitle text")
        h = min(26, row.h)
        ed.setGeometry(min(x0, self.width() - 240), int(RULER + v.ry(row) + (row.h - h) / 2), max(240, x1 - x0), h)
        ed.selectAll()
        ed.show()
        ed.setFocus()

        def done() -> None:
            if ed.isVisible():
                ed.hide()
                text = "\n".join(part.strip() for part in ed.text().split(" / "))
                self.ctrl._clips("Edit subtitle", {clip_id}, lambda c: replace(c, text=text))
                ed.deleteLater()

        ed.editingFinished.connect(done)

    def _describe(self) -> None:
        """What a screen reader says about the selection."""
        clips = self.session.selected_clips()
        names = ", ".join(shown_name(c) for c in clips[:3])
        self.setAccessibleDescription(f"{len(clips)} selected: {names}" if clips else "Nothing selected")

    def leaveEvent(self, _e) -> None:
        if self.gesture is None:
            self.mouse, self.hover = None, Hit()
            self.update()

    def contextMenuEvent(self, e) -> None:
        if self.cancel_gesture():
            return
        pos = QPointF(e.pos())
        if e.reason() == e.Reason.Keyboard:
            self.menu_requested.emit(Hit("clip" if self.session.selected_clips() else "empty"), self.mapToGlobal(QPointF(60, RULER + 20)).toPoint())
            return
        if pos.y() < RULER:
            _k, m = ruler_hit(self.view, self.session.timeline, pos.x(), pos.y())
            self.menu_requested.emit(("ruler", m, self.view.frame_at(pos.x())), e.globalPos())
            return
        h = self._hit(self._local(pos))
        if h.clip is not None and h.clip.id not in self.session.selection:
            self.session.set_selection(self.ctrl.with_links({h.clip.id}))
        elif h.trans is not None and h.trans.id not in self.session.selection:
            self.session.set_selection({h.trans.id})
        elif h.kind == "empty":
            self.session.set_selection(())
            self.ctrl.set_gap(self.ctrl.gap_at(h.row.track, self.view.frame_at(pos.x())))
        self.menu_requested.emit(h, e.globalPos())

    def wheelEvent(self, e) -> None:
        v, d, px, mods = self.view, e.angleDelta(), e.pixelDelta(), e.modifiers()
        dx, dy = (px.x(), px.y()) if not px.isNull() else (d.x() * 0.75, d.y() * 0.75)
        if mods & Mod.ControlModifier:
            if mods & Mod.ShiftModifier:
                self.scale_heights(1 if (dy or dx) > 0 else -1)
            else:
                v.zoom_at(v.ppf * 1.0022 ** ((dy or dx) / 0.75), e.position().x())
        else:
            lo, hi = v.y_range()
            if mods & (Mod.ShiftModifier | Mod.AltModifier) or hi - lo < 1:
                dx, dy = dx or dy, 0
            if dy:
                v.scroll_y(v.y - dy)
            if dx:
                v.set_x(v.x - dx)
        if self.gesture is None:
            self._hover(e.position())
        else:
            self.mouse = e.position()
            self._move(mods)
        e.accept()

    def scale_heights(self, step: int) -> None:
        self.ctrl.edit("Track height", lambda tl: replace(tl, tracks=tuple(
            replace(t, height=clamp_height(t.height * 1.15 ** step + step)) for t in tl.tracks)), merge="heights")

    def keyPressEvent(self, e) -> None:
        k, mods = e.key(), e.modifiers()
        if k == Qt.Key.Key_Escape:
            if not self.cancel_gesture():
                self.ctrl.select_none()
        elif self.gesture is not None and k in (Qt.Key.Key_Control, Qt.Key.Key_Alt, Qt.Key.Key_Shift):
            self._modifier(mods, k, True)
        elif k in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            n = self.ctrl.second if mods & Mod.ShiftModifier else 1
            self.session.set_playhead(self.session.playhead + (n if k == Qt.Key.Key_Right else -n))
        elif k == Qt.Key.Key_Home:
            self.session.set_playhead(0)
        elif k == Qt.Key.Key_End and self.session.timeline:
            self.session.set_playhead(self.session.timeline.duration)
        else:
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e) -> None:
        if self.gesture is not None and e.key() in (Qt.Key.Key_Control, Qt.Key.Key_Alt, Qt.Key.Key_Shift):
            self._modifier(e.modifiers(), e.key(), False)
        else:
            super().keyReleaseEvent(e)

    def _modifier(self, mods, key, down: bool) -> None:
        """Pressing or letting go of a modifier changes the drag at once, without a mouse move."""
        flag = {Qt.Key.Key_Control: Mod.ControlModifier, Qt.Key.Key_Alt: Mod.AltModifier, Qt.Key.Key_Shift: Mod.ShiftModifier}[key]
        mods = mods | flag if down else mods & ~flag
        self._last_mods = mods
        if self.gesture.started:
            self._move(mods)

    def event(self, e) -> bool:
        if e.type() == QEvent.Type.ToolTip:
            self._tooltip(e)
            return True
        return super().event(e)

    def _tooltip(self, e) -> None:
        pos, tl = QPointF(e.pos()), self.session.timeline
        text = ""
        if tl is None or self.gesture is not None:
            return
        if pos.y() < RULER:
            _k, m = ruler_hit(self.view, tl, pos.x(), pos.y())
            if m is not None:
                text = "\n".join(x for x in (m.name or "Marker", m.note) if x)
        else:
            h = self._hit(self._local(pos))
            if h.clip is not None:
                c = h.clip
                text = f"{c.name}\n{format_tc(c.start + self.start_offset(tl), tl.fps, tl.drop_frame)}, {g.short_tc(c.duration, tl)} long"
                item = self.painter.media(c)
                if self.painter.is_offline(c):
                    text += f"\nThe file is missing: {item.path if item else 'not in the library'}"
                if not c.enabled:
                    text += "\nDisabled"
            elif h.trans is not None:
                text = f"Transition, {g.short_tc(h.trans.duration, tl)}"
        QToolTip.showText(e.globalPos(), text, self) if text else QToolTip.hideText()

    # ---- drops
    def _payload(self, mime) -> dict | None:
        try:
            if mime.hasFormat(MEDIA_MIME):
                ids = json.loads(bytes(mime.data(MEDIA_MIME)).decode())
                p, here = self.session.project, self.session.timeline_id
                items = [m for m in (p.media_item(i) or (p.timeline(i) if i != here else None) for i in ids) if m]
                part = bytes(mime.data(PARTS_MIME)).decode() if mime.hasFormat(PARTS_MIME) else ""
                return {"kind": "media", "items": items, "part": part} if items else None
            if mime.hasFormat(EFFECT_MIME):
                d = json.loads(bytes(mime.data(EFFECT_MIME)).decode())
                return {"kind": "effect", "type": d["type"], "name": str(d.get("name") or ""), "params": _tuples(d.get("params") or {})}
        except (ValueError, KeyError, TypeError):
            return None
        if mime.hasUrls():
            paths = [u.toLocalFile() for u in mime.urls() if u.isLocalFile()]
            return {"kind": "files", "paths": paths} if paths else None
        return None

    def dragEnterEvent(self, e) -> None:
        self._drop = self._payload(e.mimeData())
        if self._drop and self.session.timeline:
            e.acceptProposedAction()

    def dragMoveEvent(self, e) -> None:
        if not self._drop:
            e.ignore()
            return
        ok = self._place_drop(self._local(e.position()), e.modifiers())
        if ok:
            e.setDropAction(Qt.DropAction.CopyAction)
            e.accept()
        else:
            e.ignore()
        x = e.position().x()
        if x > self.width() - SCROLL_ZONE or x < SCROLL_ZONE:
            self.view.set_x(self.view.x + (20 if x > SCROLL_ZONE else -20))
        self.update()

    def dragLeaveEvent(self, _e) -> None:
        self._drop = None
        self.update()

    def _place_drop(self, pos: QPointF, mods) -> bool:
        """Work out where the drop would land, for the ghost and for the drop itself."""
        d, v, tl = self._drop, self.view, self.session.timeline
        row, zone = v.row_at(pos.y()), v.zone(pos.y())
        d.update(pos=pos, boxes=[], tip=[], snap=None, insert=bool(mods & Mod.ControlModifier), row=row, zone=zone)
        f = v.xf(pos.x())
        if d["kind"] == "effect":
            return self._place_effect(d, row, f)
        if row is not None and row.track.locked:
            d["tip"] = [f"{row.track.name} is locked"]
            return False
        clips = []  # (has picture, has sound, start, length)
        at = 0
        items = d.get("items", ())
        part = d.get("part")
        beds = self.ctrl.beds(items, None if part == "audio" else True, None if part == "video" or (row and row.track.kind == "audio") else True)
        for m in (m for i, m in enumerate(items) if i not in beds):
            vc, ac = self.ctrl._clips_for(m, tl, 0)
            n = max((c.duration for c in (vc, ac) if c), default=0)
            clips.append((vc is not None, ac is not None, at, n))
            at += n
        if not clips:
            clips = [(True, True, 0, self.ctrl.second * 4)]  # files: their length is not known yet
            at = clips[0][3]
        pts = sorted({0, self.session.playhead, *ops.snap_points(tl, set())}) if self.session.snapping else []
        best = min(((q - e) for q in pts for e in (0, at)), key=lambda s: abs(s - f), default=None)
        start = round(f)
        if best is not None and best >= 0 and abs(best - f) * v.ppf <= g.SNAP_PX:
            start = best
            d["snap"] = best if best in pts else best + at
        if self.session.snapping and not self.ctrl.has_clips():
            start = d["snap"] = 0  # the first clip starts the video, without a black hole before it
        start = max(0, start)
        any_v = any(c[0] for c in clips) and d.get("part") != "audio"
        any_a = any(c[1] for c in clips) and d.get("part") != "video"
        vt, at_ = self._drop_tracks(row, zone, any_v, any_a)
        d.update(frame=start, video=vt, audio=at_)
        ok = False
        for has_v, has_a, off, n in clips:
            for has, t, kind in ((has_v, vt, "video"), (has_a, at_, "audio")):
                if not has or t is None:
                    continue
                if t == "new":
                    y, h = (v.top() - 56 - v.y, 56) if kind == "video" else (v.bottom() - v.y, 56)
                else:
                    r = v.row_of(t.id)
                    y, h = v.ry(r), r.h
                d["boxes"].append((y, h, start + off, start + off + n, True))
                ok = True
        if beds and at_ is not None:
            n = sum(self.ctrl._clips_for(items[i], tl, 0)[1].duration for i in beds)
            t = self.ctrl.bed_track(tl, at_, start, start + n)
            r = v.row_of(t.id) if t else None
            y, h = (v.ry(r), r.h) if r else (v.bottom() - v.y + (56 if at_ == "new" else 0), 56)
            d["boxes"].append((y, h, start, start + n, True))
            ok = True
        d["tip"] = [format_tc(start + self.start_offset(tl), tl.fps, tl.drop_frame)]
        if "new" in (vt, at_):
            d["tip"].append("On a new track")
        if d["insert"]:
            d["tip"].append("Insert, later clips move along")
        return ok

    def _drop_tracks(self, row, zone: str, any_v: bool, any_a: bool):
        """(track for the picture, track for the sound): a Track, "new" or None."""
        tl = self.session.timeline
        vs, aus = tl.video_tracks(), tl.audio_tracks()

        def free(tracks, i):
            """Track ``i`` when it is not locked, else the first open one."""
            if tracks and not tracks[min(i, len(tracks) - 1)].locked:
                return tracks[min(i, len(tracks) - 1)]
            return next((t for t in tracks if not t.locked), "new")

        target_a = self.ctrl.target("audio") or free(aus, 0)
        if row is None or row.track.kind == "subtitle":
            if zone == "below":
                return None, ("new" if any_a else None)
            if zone == "above":
                return ("new" if any_v else None), (target_a if any_a else None)
            return (free(vs, 0) if any_v else None), (free(aus, 0) if any_a else None)
        if row.track.kind == "audio":
            return None, (row.track if any_a else None)
        i = next(k for k, t in enumerate(vs) if t.id == row.track.id)
        return (row.track if any_v else None), (free(aus, i) if any_a else None)

    def _place_effect(self, d: dict, row, f: float) -> bool:
        from ...effects import registry

        v, e = self.view, registry.get(d["type"])
        if e is None or row is None:
            return False
        t = row.track
        if t.locked:
            d["tip"] = [f"{t.name} is locked"]
            return False
        d["frame"] = max(0, int(f))
        y = v.ry(row)
        if e.category == "transition":
            cut = self.ctrl.cut_near(round(f), [t], 60 / v.ppf)
            if cut is None or t.kind == "subtitle":
                d["tip"] = ["Drop it on a cut"]
                return False
            at, n = (cut[2].start if cut[2] else cut[1].end), self.ctrl.fit_transition(self.session.timeline, cut[1], cut[2], self.ctrl.transition_frames)[0]
            a, b = (n // 2 if cut[1] and cut[2] else n if cut[1] else 0), 0
            b = n - a
            d["boxes"], d["frame"] = [(y, row.h, at - a, at + b, True)], at
            d["tip"] = [d["name"] or e.name]
            return True
        if e.category in ("generator", "title", "audio_generator"):
            sound = e.category == "audio_generator"
            if t.kind != ("audio" if sound else "video"):
                d["tip"] = ["Drop it on a sound track" if sound else "Drop it on a picture track"]
                return False
            pts = {0, self.session.playhead, *ops.snap_points(self.session.timeline, set())} if self.session.snapping else set()
            near = min(pts, key=lambda q: abs(q - f), default=None)
            if near is not None and abs(near - f) * v.ppf <= g.SNAP_PX:
                d["frame"] = d["snap"] = near
            d["boxes"] = [(y, row.h, d["frame"], d["frame"] + self.ctrl.second * 5, True)]
            d["tip"] = [d["name"] or e.name]
            return True
        clip = next((c for c in t.clips if c.start <= f < c.end), None)
        want = "audio" if e.category == "audio" else "video"
        if clip is None or t.kind != want:
            d["tip"] = ["Drop it on a clip" if t.kind == want else ("This effect is for sound" if want == "audio" else "This effect is for pictures")]
            return False
        d["boxes"] = [(y, row.h, clip.start, clip.end, True)]
        d["tip"] = [f"{d['name'] or e.name} on {clip.name}"]
        return True

    def dropEvent(self, e) -> None:
        d = self._drop
        if not d or not self._place_drop(self._local(e.position()), e.modifiers()):
            self.dragLeaveEvent(None)
            return
        self._drop = None
        e.setDropAction(Qt.DropAction.CopyAction)
        e.accept()
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if d["kind"] == "effect":
            self.ctrl.drop_effect(d["type"], d["row"].track, d["frame"], 60 / self.view.ppf, d["params"], d["name"])
        elif d["kind"] == "files":
            self.files_dropped.emit(d["paths"], {k: d[k] for k in ("frame", "video", "audio", "insert")})
        else:
            self.place_items(d["items"], d)
        self.update()

    def place_items(self, items, where: dict) -> None:
        self.ctrl.place(items, where["frame"], "insert" if where["insert"] else "overwrite", where["video"], where["audio"], "Add clips")


def _tuples(v):
    """JSON has no tuples, and the model holds nothing that can be changed in place."""
    if isinstance(v, dict):
        return {k: _tuples(x) for k, x in v.items()}
    return tuple(map(_tuples, v)) if isinstance(v, list) else v


__all__ = ["EFFECT_MIME", "MEDIA_MIME", "RULER", "TimelineCanvas"]
