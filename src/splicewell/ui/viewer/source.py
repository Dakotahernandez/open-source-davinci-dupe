"""The source viewer: look at one library item by itself, mark a part of it and put it on the timeline."""

from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction
from math import floor

from PySide6.QtCore import QEvent, QMimeData, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QDrag, QKeySequence, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QApplication,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...audio.device import AudioOut
from ...audio.mixer import Mixer
from ...model import ops
from ...model.timecode import format_tc
from ...model.types import Clip, MediaItem, Project, Timeline, Track
from ...playback.controller import Player
from .. import theme
from ..icons import icon
from ..wiring import use_player_settings
from .bits import Meters, TimecodeBox, tool
from .commands import Meter, sync
from .picture import PictureView, to_qimage

MEDIA_MIME = "application/x-splicewell-media"
PARTS_MIME = "application/x-splicewell-media-parts"  # b"video" or b"audio" when only one part is dragged
WAVE_FLOOR = 0.02


def media_project(item: MediaItem, fallback: Timeline | None) -> Project:
    """A project that holds nothing but ``item``, at its own size and rate."""
    v = item.video
    fps = v.fps if v and v.fps > 0 and item.kind != "image" else fallback.fps if fallback else Fraction(24)
    size = (v.width, v.height) if v else (1920, 1080)
    n = 1 if item.kind == "image" else max(1, (item.duration * fps + Fraction(1, 100)).__floor__())
    clip = Clip("source-v", "media", item.name, 0, n, media_id=item.id)
    tracks = (Track("v", "video", "V1", (clip,) if v else ()),
              Track("a", "audio", "A1", (replace(clip, id="source-a"),) if item.audio and item.kind != "image" else ()))
    a = None if item.mark_in is None else min(max(0, round(item.mark_in * fps)), n - 1)
    b = None if item.mark_out is None else min(max(1, round(item.mark_out * fps)), n)
    tl = Timeline(f"source:{item.id}", item.name, size[0], size[1], fps, fallback.sample_rate if fallback else 48000, tracks,
                  start_timecode=item.start_timecode, in_point=a, out_point=b)
    return Project(id="source", name=item.name, media=(item,), timelines=(tl,))


class ScrubBar(QWidget):
    """The viewer's own little timeline: position, marks and the sound's shape."""

    moved = Signal(int)
    marked = Signal(str, int)  # "in" or "out", frame

    def __init__(self, player: Player, waves):
        super().__init__()
        self.player, self.waves = player, waves
        self.item: MediaItem | None = None
        self._drag = ""
        self._wave: tuple[tuple, QPixmap] | None = None
        self.setMinimumHeight(30)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMouseTracking(True)
        self.setAccessibleName("Position in the clip")

    def set_item(self, item: MediaItem | None) -> None:
        self.item = item
        self.update()

    def _area(self) -> QRectF:
        return QRectF(self.rect()).adjusted(6, 1, -6, -1)

    def x_of(self, frame: float) -> float:
        r = self._area()
        return r.x() + r.width() * frame / max(self.player.duration, 1)

    def frame_at(self, x: float) -> int:
        r, n = self._area(), max(self.player.duration, 1)
        return min(max(int((x - r.x()) / r.width() * n), 0), n - 1)

    def _marks(self) -> tuple[int, int]:
        tl = self.player.timeline
        return (tl.in_point or 0, tl.out_point if tl.out_point is not None else tl.duration) if tl else (0, 0)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        r, tl = self._area(), self.player.timeline
        p.fillRect(r, theme.color("field"))
        if tl is None or self.item is None:
            return
        self._draw_wave(p, r)
        a, b = self._marks()
        xa, xb = self.x_of(a), self.x_of(b)
        if tl.in_point is not None or tl.out_point is not None:
            shade = theme.color("bg", 170)
            p.fillRect(QRectF(r.left(), r.top(), xa - r.left(), r.height()), shade)
            p.fillRect(QRectF(xb, r.top(), r.right() - xb, r.height()), shade)
            p.fillRect(QRectF(xa, r.bottom() - 2, xb - xa, 2), theme.color("accent"))
            p.setPen(QPen(theme.color("accent"), 2))
            for x, d, on in ((xa, 5, tl.in_point is not None), (xb, -5, tl.out_point is not None)):
                if on:
                    p.drawPolyline(QPolygonF([QPointF(x + d, r.top() + 1), QPointF(x, r.top() + 1), QPointF(x, r.bottom() - 1), QPointF(x + d, r.bottom() - 1)]))
        x = self.x_of(self.player.position)
        p.setPen(QPen(theme.color("playhead"), 1.5))
        p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(theme.color("playhead"))
        p.drawPolygon(QPolygonF([QPointF(x - 5, r.top()), QPointF(x + 5, r.top()), QPointF(x, r.top() + 6)]))
        p.end()

    def _draw_wave(self, p: QPainter, r: QRectF) -> None:
        if self.item.audio is None or self.waves is None or self.item.kind == "image":
            return
        peaks = self.waves.get(self.item.path)
        if peaks is None:
            return
        key = (self.item.path, r.width(), r.height(), id(peaks), getattr(peaks, "duration", 0))
        if self._wave is None or self._wave[0] != key:
            self._wave = (key, wave_pixmap(peaks, float(self.item.duration), int(r.width()), int(r.height()), self.devicePixelRatioF()))
        p.drawPixmap(r.topLeft(), self._wave[1])

    def _grip(self, x: float) -> str:
        tl = self.player.timeline
        if tl is None:
            return ""
        a, b = self._marks()
        if tl.in_point is not None and abs(x - self.x_of(a)) < 5:
            return "in"
        if tl.out_point is not None and abs(x - self.x_of(b)) < 5:
            return "out"
        return "seek"

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton and self.item is not None:
            self._drag = self._grip(e.position().x())
            self.mouseMoveEvent(e)

    def mouseMoveEvent(self, e) -> None:
        x = e.position().x()
        if self._drag == "seek":
            self.moved.emit(self.frame_at(x))
        elif self._drag:
            self.marked.emit(self._drag, self.frame_at(x))
        else:
            self.setCursor(Qt.SizeHorCursor if self._grip(x) in ("in", "out") else Qt.ArrowCursor)

    def mouseReleaseEvent(self, _e) -> None:
        if self._drag in ("in", "out"):
            self.marked.emit("done", 0)
        self._drag = ""


def wave_pixmap(peaks, seconds: float, w: int, h: int, ratio: float) -> QPixmap:
    pm = QPixmap(max(1, round(w * ratio)), max(1, round(h * ratio)))
    pm.setDevicePixelRatio(ratio)
    pm.fill(Qt.transparent)
    if w < 2 or seconds <= 0:
        return pm
    data = peaks.slice(0.0, seconds, w)
    q = QPainter(pm)
    mid, k = h / 2, h / 2 - 2
    top = [QPointF(i, mid - max(float(v), WAVE_FLOOR) * k) for i, v in enumerate(data[:, 1])]
    low = [QPointF(i, mid - min(float(v), -WAVE_FLOOR) * k) for i, v in enumerate(data[:, 0])]
    q.setRenderHint(QPainter.Antialiasing)
    q.setPen(Qt.NoPen)
    q.setBrush(theme.color("clip_audio"))
    q.drawPolygon(QPolygonF(top + low[::-1]))
    q.end()
    return pm


class SourcePicture(PictureView):
    """The picture, or the sound's shape for an item that has none. Drag it to the timeline."""

    drag_wanted = Signal(str)

    def __init__(self, player: Player, waves):
        super().__init__()
        self.player, self.waves = player, waves
        self.item: MediaItem | None = None
        self._wave: tuple[tuple, QPixmap] | None = None

    def mouseMoveEvent(self, e) -> None:
        if self._drag and self._drag[0] == "click" and self.item is not None:
            if (e.position() - self._drag[1]).manhattanLength() >= QApplication.startDragDistance():
                self._drag = None
                self.drag_wanted.emit("")
            return
        super().mouseMoveEvent(e)

    def paintEvent(self, e) -> None:
        super().paintEvent(e)
        it = self.item
        if it is None or it.video is not None:
            return
        p = QPainter(self)
        r = QRectF(self.rect()).adjusted(12, 12, -12, -12)
        peaks = self.waves.get(it.path) if self.waves else None
        if peaks is None:
            p.setPen(theme.color("text_dim"))
            p.drawText(r, Qt.AlignCenter, "Reading the sound")
        else:
            key = (it.path, r.size(), id(peaks), getattr(peaks, "duration", 0))
            if self._wave is None or self._wave[0] != key:
                self._wave = (key, wave_pixmap(peaks, float(it.duration), int(r.width()), int(r.height()), self.devicePixelRatioF()))
            p.drawPixmap(r.topLeft(), self._wave[1])
            x = r.x() + r.width() * self.player.position / max(self.player.duration, 1)
            p.setPen(QPen(theme.color("playhead"), 1.5))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
        p.end()


class DragPart(QToolButton):
    """An icon to drag onto the timeline: the picture alone or the sound alone."""

    wanted = Signal()

    def __init__(self, glyph: str, tip: str):
        super().__init__()
        self.setIcon(icon(glyph))
        self.setToolTip(tip)
        self.setAccessibleName(tip)
        self.setFocusPolicy(Qt.NoFocus)
        self.setAutoRaise(True)
        self.setCursor(Qt.OpenHandCursor)
        self._from = None

    def mousePressEvent(self, e) -> None:
        self._from = e.position()

    def mouseMoveEvent(self, e) -> None:
        if self._from is not None and (e.position() - self._from).manhattanLength() >= QApplication.startDragDistance():
            self._from = None
            self.wanted.emit()

    def mouseReleaseEvent(self, _e) -> None:
        self._from = None


class SourceViewer(QWidget):
    def __init__(self, session, services):
        super().__init__()
        self.session, self.services = session, services
        self.mixer = Mixer(services.audio)
        out = AudioOut()
        self.mixer.pending = lambda: out.pending  # the meters wait for the sound to be heard
        self.player = p = Player(lambda: services.renderer, self.mixer, out, parent=self)
        p.peers = services.player.peers
        p.peers.append(p)
        use_player_settings(services)
        p.proxies = services.player.proxies
        services.source_player = p
        services.show_source_time = self.show_time
        self.media_id = ""
        self._places: dict[str, int] = {}
        waves = getattr(services, "waves", None)
        self.view = SourcePicture(p, waves)
        self.view.setAccessibleName("Source picture")
        self.view.message = "Double-click a clip in the library to look at it here"
        self.bar = ScrubBar(p, waves)
        self.meters = Meters(Meter(p, self.mixer))
        self.setAcceptDrops(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 4)
        lay.setSpacing(2)
        lay.addLayout(self._top())
        mid = QHBoxLayout()
        mid.setSpacing(4)
        mid.addWidget(self.view, 1)
        mid.addWidget(self.meters)
        lay.addLayout(mid, 1)
        lay.addWidget(self.bar)
        lay.addLayout(self._bottom())
        self.setFocusProxy(self.view)

        p.frame_ready.connect(lambda img, _f: self.view.set_picture(img))
        p.position_changed.connect(self._moved)
        p.state_changed.connect(self._state)
        p.failed.connect(session.status)
        p.loop_changed.connect(lambda _on: sync(services))
        self.view.view_resized.connect(p.set_view_size)
        self.view.drag_wanted.connect(self.start_drag)
        self.bar.moved.connect(p.seek)
        self.bar.marked.connect(self._drag_mark)
        self.tc.entered.connect(p.seek)
        services.player.quality_changed.connect(self._quality)
        session.preview_media_requested.connect(self.open)
        session.project_changed.connect(self._project)
        session.project_opened.connect(lambda: self.open(""))
        if waves is not None and hasattr(waves, "ready"):
            waves.ready.connect(self._wave_ready)
        QApplication.instance().focusChanged.connect(self._focus)
        self._enable()

    # ---- building
    def _top(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(4, 0, 0, 0)
        self.title = QLabel()
        self.title.setProperty("role", "heading")
        self.title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        row.addWidget(self.title, 1)
        self.only_picture = DragPart("video", "Drag to the timeline: picture without its sound")
        self.only_sound = DragPart("audio", "Drag to the timeline: sound without its picture")
        self.only_picture.wanted.connect(lambda: self.start_drag("video"))
        self.only_sound.wanted.connect(lambda: self.start_drag("audio"))
        row.addWidget(self.only_picture)
        row.addWidget(self.only_sound)
        self.zoom = tool("full_screen", "Fit the picture", lambda: self.view.set_zoom(0))
        self.zoom.hide()
        self.view.zoom_changed.connect(lambda z: self.zoom.setVisible(bool(z)))
        row.addWidget(self.zoom)
        return row

    def _bottom(self) -> QGridLayout:
        a, p, grid = self.services.actions, self.player, QGridLayout()
        self.tc = TimecodeBox()
        grid.addWidget(self.tc, 0, 0, Qt.AlignLeft)
        row = QHBoxLayout()
        row.setSpacing(1)
        self.play = tool("play", "Play or pause", p.toggle, action=a["playback.toggle"])
        self.play.setFixedWidth(36)
        for b in (tool("mark_in", "Mark in", self.mark_in), tool("back_one", "Back one frame", lambda: p.step(-1)), self.play,
                  tool("forward_one", "Forward one frame", lambda: p.step(1)), tool("mark_out", "Mark out", self.mark_out)):
            row.addWidget(b)
        grid.addLayout(row, 0, 1)
        right = QHBoxLayout()
        right.setSpacing(1)
        self.length = QLabel()
        self.length.setProperty("role", "dim")
        self.length.setToolTip("Length from in to out")
        right.addStretch(1)
        right.addWidget(self.length)
        right.addSpacing(6)
        self.put = [tool(g, tip, lambda m=m: self.place(m)) for g, tip, m in (
            ("insert", "Insert at the playhead, later clips move along", "insert"),
            ("overwrite", "Overwrite at the playhead", "overwrite"), ("append", "Add after the last clip", "append"))]
        for b in self.put:
            right.addWidget(b)
        grid.addLayout(right, 0, 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(2, 1)
        return grid

    # ---- what is shown
    @property
    def item(self) -> MediaItem | None:
        return self.session.project.media_item(self.media_id) if self.media_id else None

    def open(self, media_id: str) -> None:
        if self.media_id:
            self._places[self.media_id] = self.player.position
        self.player.pause()
        self.media_id = media_id if self.session.project.media_item(media_id) else ""
        self._load()
        if self.media_id:
            self.player.seek(min(self._places.get(media_id, 0), max(self.player.duration - 1, 0)))
            self.view.set_zoom(0)
            if self.window().isVisible():
                self.view.setFocus()
        self._focus(None, QApplication.focusWidget())

    def show_time(self, media_id: str, time: Fraction) -> None:
        """Open an item at a moment of it, in source seconds."""
        self.open(media_id)
        tl = self.player.timeline
        if self.media_id and tl:
            self.player.seek(min(max(floor(time * tl.fps + Fraction(1, 100)), 0), max(self.player.duration - 1, 0)))

    def _load(self) -> None:
        it = self.item
        self.view.item = it
        self.bar.set_item(it)
        if it is None:
            self.player.set_scene(None, "")
            self.view.message = "Double-click a clip in the library to look at it here"
            self.view.set_picture(None)
        else:
            p = media_project(it, self.session.timeline)
            tl = p.timelines[0]
            self.view.message = ""
            self.view.set_picture_size(tl.width, tl.height)
            if it.video is None:
                self.view.set_picture(None)
            self.tc.setup(tl.fps, False, tl.start_timecode)
            self.player.set_scene(p, tl.id)
        self._enable()

    def _enable(self) -> None:
        it, tl = self.item, self.player.timeline
        self.title.setText(it.name if it else "")
        self.title.setToolTip(it.path if it else "")
        for b in [*self.put, self.play]:
            b.setEnabled(it is not None)
        self.only_picture.setVisible(bool(it and it.video and it.audio and it.kind != "image"))
        self.only_sound.setVisible(self.only_picture.isVisibleTo(self))
        self.bar.setVisible(it is None or it.kind != "image")
        if it and tl:
            a, b = tl.in_point or 0, tl.out_point if tl.out_point is not None else tl.duration
            self.length.setText("" if it.kind == "image" else format_tc(b - a, tl.fps))
        else:
            self.length.setText("")
        self.bar.update()

    def _project(self, old, new) -> None:
        if self.media_id and (old.media is not new.media) and old.media_item(self.media_id) is not new.media_item(self.media_id):
            self._load()

    def _wave_ready(self, path: str) -> None:
        if self.view.item is not None and path == self.view.item.path:
            self.bar.update()
            self.view.update()

    def _quality(self) -> None:
        if self.player.proxies != self.services.player.proxies:
            self.player.proxies = self.services.player.proxies

    def _moved(self, frame: int) -> None:
        self.tc.show_frame(frame)
        self.bar.update()
        if self.view.item is not None and self.view.item.video is None:
            self.view.update()

    def _state(self, playing: bool) -> None:
        self.play.setIcon(icon("pause" if playing else "play"))
        self.meters.run(playing)

    # ---- marks
    def _mark(self, label: str, start, end, merge: str | None = None) -> None:
        mid = self.media_id
        self.session.apply(label, lambda p: replace(p, media=tuple(replace(m, mark_in=start, mark_out=end) if m.id == mid else m for m in p.media)), merge)

    def mark_in(self, frame: int | None = None, merge: str | None = None) -> None:
        it, tl = self.item, self.player.timeline
        if it and tl and it.kind != "image":
            t = Fraction(self.player.position if frame is None else frame) / tl.fps
            self._mark("Mark in", t, it.mark_out if it.mark_out is None or it.mark_out > t else None, merge)

    def mark_out(self, frame: int | None = None, merge: str | None = None) -> None:
        """The frame on screen is the last one used."""
        it, tl = self.item, self.player.timeline
        if it and tl and it.kind != "image":
            t = Fraction((self.player.position if frame is None else frame) + 1) / tl.fps
            self._mark("Mark out", it.mark_in if it.mark_in is None or it.mark_in < t else None, t, merge)

    def clear_marks(self) -> None:
        if self.item:
            self._mark("Clear in and out", None, None)

    def _drag_mark(self, which: str, frame: int) -> None:
        tl = self.player.timeline
        if which == "done":
            self.session.end_merge()
        elif which == "in":
            self.mark_in(min(frame, (tl.out_point or tl.duration) - 1), "source-mark")
        else:
            self.mark_out(max(frame, tl.in_point or 0), "source-mark")

    # ---- to the timeline
    def place(self, mode: str) -> None:
        """Insert, overwrite or append the marked part."""
        it = self.item
        if it is None or self.session.timeline is None:
            return
        cmd = f"timeline.{mode}"
        if cmd in self.services.actions.commands:  # the timeline knows which tracks are targeted
            self.services.actions.refresh()
            self.services.actions.trigger(cmd)
            return
        at = [0]

        def go(tl: Timeline) -> Timeline:
            v, a = (next((t for t in ts if not t.locked), None) for ts in (tl.video_tracks(), tl.audio_tracks()))
            frame = self.session.playhead
            if mode == "append":
                frame = max((t.clips[-1].end for t in (v, a) if t and t.clips), default=0)
            vc, ac = ops.media_clips(it, tl, frame)
            by = {t.id: [c] for t, c in ((v, vc), (a, ac)) if t is not None and c is not None}
            at[0] = max((c.end for c in (vc, ac) if c), default=frame)
            return (ops.insert if mode == "insert" else ops.overwrite)(tl, by, frame) if by else tl

        if self.session.edit_timeline(mode.capitalize(), go):
            self.session.set_playhead(at[0])

    def drag_data(self, parts: str = "") -> QMimeData:
        m = QMimeData()
        m.setData(MEDIA_MIME, json.dumps([self.media_id]).encode())
        if parts:
            m.setData(PARTS_MIME, parts.encode())
        return m

    def start_drag(self, parts: str = "") -> None:
        if self.item is None:
            return
        drag = QDrag(self)
        drag.setMimeData(self.drag_data(parts))
        img = self.player.last_frame
        if img is not None and parts != "audio" and self.item.video is not None:
            pm = QPixmap.fromImage(to_qimage(img)).scaled(120, 90, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            drag.setPixmap(pm)
            drag.setHotSpot(pm.rect().center())
        drag.exec(Qt.CopyAction)

    def dragEnterEvent(self, e) -> None:
        if e.mimeData().hasFormat(MEDIA_MIME) and e.source() is not self:
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        try:
            ids = json.loads(bytes(e.mimeData().data(MEDIA_MIME)).decode())
        except ValueError:
            return
        if ids:
            e.acceptProposedAction()
            self.session.preview_media_requested.emit(str(ids[0]))

    # ---- keyboard: this viewer's keys while it has focus
    def _focus(self, _old, now) -> None:
        if now is not None:
            on = bool(self.media_id) and (now is self or self.isAncestorOf(now))
            if on != self.services.source_focused:
                self.services.source_focused = on
                self.title.setStyleSheet(f"color: {theme.C['accent']};" if on else "")
                sync(self.services)

    def _own_key(self, e) -> str:
        """The mark command a key press means here. Those keys belong to the timeline everywhere else."""
        key = QKeySequence(e.keyCombination()).toString()
        cmds = self.services.actions.commands
        for id, default in (("mark.in", "I"), ("mark.out", "O"), ("mark.clear", "Alt+X")):
            now = cmds[id].action.shortcut().toString() if id in cmds else default
            if key and key == now:
                return id
        return ""

    def event(self, e) -> bool:
        if e.type() == QEvent.ShortcutOverride and self.item is not None and self._own_key(e):
            e.accept()
            return True
        return super().event(e)

    def keyPressEvent(self, e) -> None:
        what = self._own_key(e) if self.item is not None else ""
        if what:
            return {"mark.in": self.mark_in, "mark.out": self.mark_out, "mark.clear": self.clear_marks}[what]()
        super().keyPressEvent(e)

    def hideEvent(self, e) -> None:
        self.player.pause()
        self._focus(None, self.window())
        super().hideEvent(e)


def create(session, services) -> QWidget:
    return SourceViewer(session, services)
