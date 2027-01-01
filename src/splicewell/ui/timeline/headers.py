"""The column left of the tracks: names, switches, targets and heights."""

from __future__ import annotations

import math

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QLineEdit, QToolTip, QWidget

from ...model.timecode import format_tc, parse_tc
from ..icons import pixmap
from ..theme import TAGS, C, color
from .canvas import RULER
from .paint import gain_to_pos
from .view import Row, clamp_height

WIDTH = 196
ICON = 18


class TimecodeField(QLineEdit):
    """Shows the playhead. Type a timecode and press Enter to go there."""

    def __init__(self, session, offset, parent=None):
        super().__init__(parent)
        self.session, self.offset = session, offset
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setToolTip("The playhead. Type a timecode, or +10 and -10 to move by frames, then press Enter")
        self.setAccessibleName("Playhead timecode")
        self.setStyleSheet(f"QLineEdit {{ background: transparent; border: 1px solid transparent; color: {C['accent']};"
                           f" font-size: 16px; font-weight: 600; padding: 0; }} QLineEdit:focus {{ border-color: {C['focus']}; background: {C['field']}; }}")
        self.returnPressed.connect(self._go)
        self.editingFinished.connect(self.show_playhead)
        session.playhead_changed.connect(lambda _f: self.show_playhead())
        self.show_playhead()

    def show_playhead(self) -> None:
        tl = self.session.timeline
        if tl and not (self.hasFocus() and self.isModified()):
            self.setText(format_tc(self.session.playhead + self.offset(tl), tl.fps, tl.drop_frame))

    def _go(self) -> None:
        tl, text = self.session.timeline, self.text().strip()
        self.setModified(False)
        try:
            if text[:1] in "+-" and text[1:].isdigit():
                self.session.set_playhead(self.session.playhead + int(text))
            elif text:
                self.session.set_playhead(parse_tc(text, tl.fps, tl.drop_frame) - self.offset(tl))
        except ValueError:
            self.session.status.emit(f"{text} is not a timecode")
        self.show_playhead()
        self.selectAll()

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key.Key_Escape:
            self.setModified(False)
            self.show_playhead()
            self.clearFocus()
        else:
            super().keyPressEvent(e)


class TrackHeaders(QWidget):
    menu_requested = Signal(object, object)  # Row or None, global position

    def __init__(self, ctrl, canvas, parent=None):
        super().__init__(parent)
        self.ctrl, self.session, self.view, self.canvas = ctrl, ctrl.session, ctrl.view, canvas
        self.setFixedWidth(WIDTH)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setAccessibleName("Track headers")
        self.time = TimecodeField(self.session, canvas.start_offset, self)
        self.time.setGeometry(8, 4, WIDTH - 17, RULER - 9)
        self.font_ = QFont()
        self.font_.setPixelSize(12)
        self.small = QFont()
        self.small.setPixelSize(10)
        self.hot: tuple[str, str] = ("", "")  # (track id or zone, part)
        self._drag: dict | None = None
        self._editor: QLineEdit | None = None
        self._levels: dict[str, tuple[float, float]] = {}
        self._meters = QTimer(self)
        self._meters.setInterval(40)
        self._meters.timeout.connect(self._read_meters)
        self._drawn: tuple = ()  # the rows and the scroll last seen, since zooming and scrolling sideways change nothing here
        self.view.changed.connect(self._view_changed)
        ctrl.targets_changed.connect(self.update)
        self.session.selection_changed.connect(self.update)
        self.session.timeline_changed.connect(lambda _i: self.time.show_playhead())
        self.session.project_changed.connect(lambda _o, _n: self.time.show_playhead())

    def sizeHint(self) -> QSize:
        return QSize(WIDTH, 200)

    def _view_changed(self) -> None:
        now = (self.view.rows, self.view.y, self.view.height)
        if not self._drawn or now[0] is not self._drawn[0] or now[1:] != self._drawn[1:]:
            self._drawn = now
            self.update()

    # ---- where the parts are
    def parts(self, row: Row) -> dict[str, QRect]:
        """Rectangles inside a row, in widget coordinates."""
        y = int(self.view.ry(row)) + RULER
        two = row.h >= 46
        cy = y + (13 if two else (row.h - 1) // 2)
        out = {"target": QRect(8, cy - 9, 26, 18)}
        names = {"video": ("lock", "sync", "mute", "solo"), "audio": ("lock", "sync", "mute", "solo"), "subtitle": ("lock", "sync", "mute")}[row.track.kind]
        if two:
            x, iy = 38, y + 26 + max(0, min((row.h - 46) // 2, 4))
        else:
            x, iy = WIDTH - 11 - len(names) * (ICON + 3), cy - ICON // 2
        right = WIDTH - 12 if two else x - 4
        for n in names:
            out[n] = QRect(x, iy, ICON, ICON)
            x += ICON + (6 if two else 3)
        out["name"] = QRect(39, cy - 9, right - 39, 18)
        return out

    def adder(self, zone: str) -> QRect:
        """The button for a new track above the top row or below the last one."""
        v = self.view
        y = (v.top() - v.y - 28) if zone == "above" else (v.bottom() - v.y + 8)
        return QRect(8, int(y) + RULER, WIDTH - 17, 21)

    def hit(self, pos: QPoint) -> tuple[Row | None, str]:
        if pos.y() < RULER:
            return None, ""
        for zone in ("above", "below"):
            if self.adder(zone).contains(pos):
                return None, zone
        y = pos.y() - RULER
        # the edge away from the middle changes the height
        for r in self.view.rows:
            edge = self.view.ry(r) + (r.h if r.track.kind == "audio" else 0)
            if abs(y - edge) <= 3:
                return r, "height"
        row = self.view.row_at(y)
        if row is None:
            return None, ""
        for name, rect in self.parts(row).items():
            if rect.adjusted(-1, -1, 1, 1).contains(pos):
                return row, name
        return row, "body"

    # ---- sound levels while playing
    def show_meters(self, on: bool) -> None:
        if on:
            self._meters.start()
        else:
            self._meters.stop()
            self._levels = {}
            self.update()

    def _read_meters(self) -> None:
        now = getattr(getattr(self.ctrl.services, "mixer", None), "meters", None) or {}
        levels = {}
        for t in self.view.rows:
            tid = t.track.id
            if t.track.kind == "audio":
                old = self._levels.get(tid, (0.0, 0.0))
                peak = now.get(tid, (0.0, 0.0))
                levels[tid] = tuple(max(gain_to_pos(20 * math.log10(max(x, 1e-6))), o - 0.05) for x, o in zip(peak[:2], old, strict=True))
        if levels != self._levels:
            self._levels = levels
            self.update(self.width() - 10, RULER, 10, self.height() - RULER)

    # ---- painting
    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), color("bg"))
        p.setClipRect(QRect(0, RULER, self.width(), self.height() - RULER))
        for row in self.view.rows:
            self._row(p, row)
        if self.session.timeline is not None:
            for zone, text in (("above", "Add picture track"), ("below", "Add sound track")):
                r = self.adder(zone)
                hot = self.hot == (zone, zone)
                p.setFont(self.font_)
                p.setPen(color("text" if hot else "text_faint"))
                if hot:
                    p.fillRect(r, color("raised"))
                p.drawPixmap(QPoint(r.left() + 4, r.top() + 3), pixmap("add", 15, C["text" if hot else "text_faint"]))
                p.drawText(r.adjusted(24, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
        d = self._drag
        if d and d["part"] == "body" and d.get("to") is not None:
            p.fillRect(QRect(0, int(d["line"]) + RULER - 1, self.width(), 2), color("focus"))
        p.setClipping(False)
        p.fillRect(QRect(0, 0, self.width(), RULER), color("panel"))
        p.fillRect(QRect(0, RULER - 1, self.width(), 1), color("line"))
        p.fillRect(QRect(self.width() - 1, 0, 1, self.height()), color("line"))

    def _row(self, p: QPainter, row: Row) -> None:
        t = row.track
        y = int(self.view.ry(row)) + RULER
        if y > self.height() or y + row.h < RULER:
            return
        p.fillRect(QRect(0, y, self.width(), row.h - 1), color("raised" if self.hot[0] == t.id or t.id in self.session.selection else "panel"))
        if t.color_tag in TAGS:
            p.fillRect(QRect(0, y, 3, row.h - 1), color(t.color_tag))
        parts = self.parts(row)
        p.save()
        p.setClipRect(QRect(0, max(y, RULER), self.width(), row.h - 1))
        on = t.kind != "subtitle" and self.ctrl.is_target(t)
        r = parts["target"]
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        code = self._code(row)
        p.setPen(QPen(color("accent" if on else "line"), 1))
        p.setBrush(color("active") if on else Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(r).adjusted(0.5, 0.5, -0.5, -0.5), 3, 3)
        p.setFont(self.small)
        p.setPen(color("text" if on else "text_dim"))
        p.drawText(r, Qt.AlignmentFlag.AlignCenter, code)
        p.setFont(self.font_)
        name = t.name if t.name != code else {"video": "Picture", "audio": "Sound", "subtitle": "Subtitles"}[t.kind] + f" {code[1:]}"
        p.setPen(color("text_dim" if t.muted else "text"))
        nr = parts["name"]
        p.drawText(nr, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, QFontMetrics(self.font_).elidedText(name, Qt.TextElideMode.ElideRight, nr.width()))
        for part, rect in parts.items():
            if part in ("target", "name"):
                continue
            ic, active, tone = self._state(t, part)
            hot = self.hot == (t.id, part)
            if hot:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(color("line"))
                p.drawRoundedRect(QRectF(rect), 3, 3)
            p.drawPixmap(rect.topLeft() + QPoint(1, 1), pixmap(ic, 16, C[tone if active else ("text_dim" if hot else "text_faint")]))
        p.restore()
        for i, level in enumerate(self._levels.get(t.id, ())):
            h = row.h - 5
            n = round(h * min(level, 1.0))
            loud = gain_to_pos(-6)
            for a, b, tone in ((0.0, loud, "ok"), (loud, gain_to_pos(0), "accent"), (gain_to_pos(0), 1.0, "danger")):
                lo, hi = round(h * a), min(n, round(h * b))
                if hi > lo:
                    p.fillRect(QRect(self.width() - 9 + i * 4, y + 2 + h - hi, 3, hi - lo), color(tone))

    @staticmethod
    def _state(t, part: str) -> tuple[str, bool, str]:
        """(icon, lit, colour)"""
        if part == "lock":
            return ("lock", True, "danger") if t.locked else ("unlock", False, "")
        if part == "sync":
            return "sync", t.sync_lock, "text_dim"
        if part == "solo":
            return "solo", t.solo, "accent"
        if t.kind == "audio":
            return ("mute", True, "danger") if t.muted else ("volume", True, "text_dim")
        return ("eye_off", True, "danger") if t.muted else ("eye", True, "text_dim")

    def _code(self, row: Row) -> str:
        same = [t.id for t in (r.track for r in sorted(self.view.rows, key=lambda r: r.index)) if t.kind == row.track.kind]
        return f"{row.track.kind[0].upper()}{same.index(row.track.id) + 1}"

    # ---- pointer
    def mouseMoveEvent(self, e) -> None:
        pos = e.position()
        if self._drag:
            self._drag_to(pos)
            return
        row, part = self.hit(pos.toPoint())
        hot = (row.track.id if row else part, part)
        if hot != self.hot:
            self.hot = hot
            self.setCursor(Qt.CursorShape.SizeVerCursor if part == "height" else Qt.CursorShape.ArrowCursor)
            self.update()

    def leaveEvent(self, _e) -> None:
        self.hot = ("", "")
        self.update()

    def mousePressEvent(self, e) -> None:
        self._close_editor()
        self.canvas.setFocus(Qt.FocusReason.MouseFocusReason)
        if e.button() != Qt.MouseButton.LeftButton:
            return
        row, part = self.hit(e.position().toPoint())
        if part == "above":
            self.ctrl.add_track("video")
        elif part == "below":
            self.ctrl.add_track("audio")
        elif row is None:
            return
        elif part in ("height", "body", "name"):
            self._drag = {"part": "height" if part == "height" else "body", "track": row.track.id, "y": e.position().y(),
                          "h": row.h, "sign": 1 if row.track.kind == "audio" else -1, "on": False}
        else:
            self.press_part(row.track, part)

    def press_part(self, t, part: str) -> None:
        c = self.ctrl
        if part == "target":
            if t.kind != "subtitle":
                c.toggle_target(t)
        elif part == "lock":
            c.track_update(t.id, "Unlock track" if t.locked else "Lock track", locked=not t.locked)
        elif part == "sync":
            c.track_update(t.id, "Sync lock", sync_lock=not t.sync_lock)
        elif part == "solo":
            c.track_update(t.id, "Solo track", solo=not t.solo)
        elif part == "mute":
            word = ("Unmute" if t.muted else "Mute") if t.kind == "audio" else ("Show" if t.muted else "Hide")
            c.track_update(t.id, f"{word} track", muted=not t.muted)

    def _drag_to(self, pos: QPointF) -> None:
        d = self._drag
        dy = pos.y() - d["y"]
        if d["part"] == "height":
            h = clamp_height(d["h"] + dy * d["sign"])
            self.ctrl.track_update(d["track"], "Track height", merge="track-height", height=h)
            return
        if not d["on"] and abs(dy) < 6:
            return
        d["on"] = True
        rows = [r for r in self.view.rows if r.track.kind == self.view.row_of(d["track"]).track.kind]
        y = pos.y() - RULER + self.view.y
        order = [r.track.id for r in rows]  # top to bottom
        slot = sum(1 for r in rows if y > r.y + r.h / 2)
        i = order.index(d["track"])
        d["to"] = slot if slot not in (i, i + 1) else None
        d["line"] = (rows[slot].y if slot < len(rows) else rows[-1].bottom) - self.view.y
        self.setCursor(Qt.CursorShape.ClosedHandCursor)
        self.update()

    def mouseReleaseEvent(self, _e) -> None:
        d, self._drag = self._drag, None
        self.session.end_merge()
        if d and d["part"] == "body" and d.get("to") is not None:
            kind = self.view.row_of(d["track"]).track.kind
            order = [r.track.id for r in self.view.rows if r.track.kind == kind]
            i, to = order.index(d["track"]), d["to"]
            order.insert(to, None)
            order.remove(d["track"])
            order[order.index(None)] = d["track"]
            k = order.index(d["track"])
            if k != i:
                self.ctrl.place_track(d["track"], k if kind == "audio" else len(order) - 1 - k)
        elif d and d["part"] == "body" and not d["on"]:
            self.session.set_selection({d["track"]})  # the inspector then shows the track
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.update()

    def mouseDoubleClickEvent(self, e) -> None:
        row, part = self.hit(e.position().toPoint())
        if row is not None and part in ("name", "body"):
            self.rename(row.track.id)
        elif row is not None and part == "height":
            self.ctrl.track_update(row.track.id, "Track height", height=56)
        else:
            self.mousePressEvent(e)

    def contextMenuEvent(self, e) -> None:
        row, _part = self.hit(e.pos())
        self.menu_requested.emit(row, e.globalPos())

    def wheelEvent(self, e) -> None:
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.canvas.scale_heights(1 if e.angleDelta().y() > 0 else -1)
        else:
            self.view.scroll_y(self.view.y - (e.pixelDelta().y() or e.angleDelta().y() * 0.75))
        e.accept()

    # ---- renaming in place
    def rename(self, track_id: str) -> None:
        row = self.view.row_of(track_id)
        if row is None:
            return
        self._close_editor()
        ed = self._editor = QLineEdit(row.track.name, self)
        ed.setGeometry(self.parts(row)["name"].adjusted(-3, -2, 0, 2))
        ed.setStyleSheet("padding: 0 2px;")
        ed.selectAll()
        ed.show()
        ed.setFocus()

        def done() -> None:
            if self._editor is ed:
                self._editor = None
                name = ed.text().strip()
                if name and name != row.track.name:
                    self.ctrl.track_update(track_id, "Rename track", name=name)
                ed.deleteLater()

        ed.editingFinished.connect(done)

    def _close_editor(self) -> None:
        if self._editor is not None:
            self._editor.clearFocus()

    def event(self, e) -> bool:
        if e.type() == QEvent.Type.ToolTip:
            row, part = self.hit(e.pos())
            text = self._tip(row, part)
            QToolTip.showText(e.globalPos(), text, self) if text else QToolTip.hideText()
            return True
        return super().event(e)

    def _tip(self, row: Row | None, part: str) -> str:
        if row is None:
            return {"above": "Add a picture track on top", "below": "Add a sound track at the bottom"}.get(part, "")
        t = row.track
        if part == "target":
            if t.kind == "subtitle":
                return ""
            return "New clips land on this track. Click to switch it off" if self.ctrl.is_target(t) else "Click to put new clips on this track"
        return {
            "lock": "Unlock this track" if t.locked else "Lock this track against changes",
            "sync": "Follows ripple edits on other tracks. Click to keep it still" if t.sync_lock else "Stays still during ripple edits. Click to make it follow",
            "solo": "Stop solo" if t.solo else ("Hear only this track" if t.kind == "audio" else "Show only this track"),
            "mute": (("Unmute" if t.muted else "Mute") if t.kind == "audio" else ("Show this track" if t.muted else "Hide this track")),
            "name": f"{t.name}. Double click to rename, drag to reorder",
            "height": "Drag to change the height. Double click for the normal height",
        }.get(part, "")
