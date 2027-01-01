"""The program viewer: the finished picture, its transport and everything around it."""

from __future__ import annotations

import os
import threading

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from ...effects.registry import resolve
from ...effects.titles import frames_at_rest
from ...engine.plan import plan_frame
from ...model.timecode import format_tc
from ...playback.frames import render_u8
from ..icons import icon
from .bits import Meters, TimecodeBox, tool
from .commands import Meter
from .geometry import clip_at
from .handles import MODES
from .picture import PictureView, to_qimage

ZOOMS = ((0, "Fit"), (0.25, "25%"), (0.5, "50%"), (1, "100%"), (2, "200%"), (4, "400%"))
QUALITY = (("auto", "Auto"), ("full", "Full"), ("half", "Half"), ("quarter", "Quarter"))
GUIDES = (("action", "Action safe area"), ("title", "Title safe area"), ("thirds", "Thirds"), ("centre", "Centre"),
          ("social", "Phone app areas for upright video"))


def menu_button(tip: str) -> QToolButton:
    b = QToolButton()
    b.setPopupMode(QToolButton.InstantPopup)
    b.setFocusPolicy(Qt.NoFocus)
    b.setAutoRaise(True)
    b.setToolTip(tip)
    b.setAccessibleName(tip)
    b.setStyleSheet("QToolButton::menu-indicator { image: none; }")
    b.setMenu(QMenu(b))
    return b


class CleanFeed(QWidget):
    """The picture alone, for a full screen or a second display."""

    closed = Signal()

    def __init__(self, services, title: str):
        super().__init__(None, Qt.Window)
        self.setWindowTitle(title)
        self.view = PictureView()
        self.view.margin = 0
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.view)
        self.addActions([c.action for c in services.actions.commands.values()])
        QShortcut(QKeySequence(Qt.Key_Escape), self, self.close)
        self.view.double_clicked.connect(self.close)
        self._idle = QTimer(self, singleShot=True, interval=1500)
        self._idle.timeout.connect(lambda: self.view.setCursor(Qt.BlankCursor))
        self.view.installEventFilter(self)

    def eventFilter(self, _o, e) -> bool:
        if e.type() == QEvent.MouseMove:
            self.view.unsetCursor()
            self._idle.start()
        return False

    def closeEvent(self, e) -> None:
        super().closeEvent(e)
        self.closed.emit()


class ProgramViewer(QWidget):
    _saved = Signal(str, str)  # path, problem

    def __init__(self, session, services):
        super().__init__()
        self.session, self.services, self.player = session, services, services.player
        self.feeds: dict[str, CleanFeed] = {}  # "full" and "second"
        ov = services.overlays
        self.view = PictureView(ov)
        self.view.setAccessibleName("Program picture")
        self.rest = QPushButton(self.view)  # over the picture while the selected title is still coming in
        self.rest.setFocusPolicy(Qt.NoFocus)
        self.rest.setCursor(Qt.PointingHandCursor)
        self.rest.setToolTip("Moves the playhead to where the whole title is in place")
        self.rest.clicked.connect(self._to_rest)
        self.rest.hide()
        self.view.installEventFilter(self)
        self.meters = Meters(Meter(self.player, services.mixer))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 4)
        lay.setSpacing(2)
        self._commands()
        lay.addLayout(self._top())
        mid = QHBoxLayout()
        mid.setSpacing(4)
        mid.addWidget(self.view, 1)
        mid.addWidget(self.meters)
        lay.addLayout(mid, 1)
        lay.addLayout(self._bottom())

        p = self.player
        p.frame_ready.connect(self._frame)
        p.position_changed.connect(self.tc.show_frame)
        p.state_changed.connect(self._state)
        p.dropped.connect(self._drops)
        p.loop_changed.connect(self.loop.setChecked)
        p.quality_changed.connect(self._labels)
        p.failed.connect(session.status)
        self.tc.entered.connect(p.seek)
        self.view.zoom_changed.connect(lambda _z: self._labels())
        self.view.view_resized.connect(lambda _w, _h: self._sizes())
        self.view.clicked.connect(self._click)
        self.view.double_clicked.connect(self._edit_title)
        ov.mode_changed.connect(self._mode)
        ov.changed.connect(self._tools)
        session.project_changed.connect(lambda _o, _n: self._timeline())
        session.timeline_changed.connect(lambda _t: self._timeline())
        session.playhead_changed.connect(lambda _f: ov.update() if not p.playing else None)
        session.selection_changed.connect(ov.update)
        for sig in (session.playhead_changed, session.selection_changed, session.project_changed, p.state_changed):
            sig.connect(self._rest_soon)
        self._rest = QTimer(self, singleShot=True, interval=60)
        self._rest.timeout.connect(self._show_rest)
        self._saved.connect(self._still_saved)
        QGuiApplication.instance().applicationStateChanged.connect(self._back)
        self._seen = None
        self._timeline()
        self._mode(ov.mode)
        self._drops(0)
        self.setFocusProxy(self.view)
        if p.last_frame is not None:
            self._frame(p.last_frame, p.last_frame_index)

    # ---- building
    def _commands(self) -> None:
        a = self.services.actions
        a.add("view.full_screen", "Full screen picture", lambda: self.toggle_feed("full"), "Shift+F", "View", "picture", checkable=True)
        a.add("view.second_screen", "Picture in its own window", lambda: self.toggle_feed("second"), "", "View", "picture", checkable=True)
        a.add("view.picture_fit", "Fit the picture", lambda: self.view.set_zoom(0), "Shift+0", "View", "zoom")
        a.add("view.picture_actual", "Picture at 100%", self.view.actual_size, "Ctrl+1", "View", "zoom")
        a.add("view.compare", "Before and after wipe", self._toggle_wipe, "Ctrl+Alt+W", "View", "compare", checkable=True)
        a.add("view.bypass", "Leave out grades", self._toggle_bypass, "Ctrl+Shift+D", "View", "compare", checkable=True)
        a.add("view.save_frame", "Save this frame as a picture", self.save_frame, "Ctrl+Shift+E", "View", "compare")

    def _top(self) -> QHBoxLayout:
        a, row = self.services.actions, QHBoxLayout()
        row.setSpacing(1)
        self.mode_buttons: dict[str, QToolButton] = {}
        for mode, glyph in (("transform", "move_handles"), ("crop", "crop"), ("points", "points")):
            b = tool(glyph, MODES[mode], lambda m=mode: self.services.overlays.set_mode("off" if self.services.overlays.mode == m else m), True)
            self.mode_buttons[mode] = b
            row.addWidget(b)
        row.addStretch(1)
        self.zoom_button = menu_button("Picture size")
        for z, label in ZOOMS:
            self.zoom_button.menu().addAction(label, lambda z=z: self.view.set_zoom(z / self.devicePixelRatioF()))
        self.quality_button = menu_button("Preview quality")
        self.quality_button.menu().aboutToShow.connect(self._quality_menu)
        self.guides_button = menu_button("Guides")
        self.guides_button.setIcon(icon("guides"))
        for key, label in GUIDES:
            act = self.guides_button.menu().addAction(label)
            act.setCheckable(True)
            act.toggled.connect(lambda on, k=key: self._guide(k, on))
        self.guides_button.menu().addSeparator()
        act = self.guides_button.menu().addAction("Transparency as squares")
        act.setCheckable(True)
        act.toggled.connect(self._transparency)
        row.addWidget(self.zoom_button)
        row.addWidget(self.quality_button)
        row.addWidget(self.guides_button)
        self.wipe_button = tool("compare", "Before and after wipe", lambda: a.trigger("view.compare"), True, a["view.compare"])
        self.bypass_button = tool("eye", "Leave out grades", lambda: a.trigger("view.bypass"), True, a["view.bypass"])
        row.addWidget(self.wipe_button)
        row.addWidget(self.bypass_button)
        row.addWidget(tool("camera", "Save this frame as a picture", lambda: a.trigger("view.save_frame"), action=a["view.save_frame"]))
        row.addWidget(tool("second_screen", "Picture in its own window", lambda: a.trigger("view.second_screen"), action=a["view.second_screen"]))
        row.addWidget(tool("full_screen", "Full screen picture", lambda: a.trigger("view.full_screen"), action=a["view.full_screen"]))
        return row

    def _bottom(self) -> QGridLayout:
        a, p, grid = self.services.actions, self.player, QGridLayout()
        grid.setContentsMargins(0, 2, 0, 0)
        self.tc = TimecodeBox()
        grid.addWidget(self.tc, 0, 0, Qt.AlignLeft)
        row = QHBoxLayout()
        row.setSpacing(1)
        self.play = tool("play", "Play or pause", p.toggle, action=a["playback.toggle"])
        self.play.setFixedWidth(36)
        self.loop = tool("loop", "Loop", lambda: setattr(p, "loop", not p.loop), True, a["playback.loop"])
        self.loop.setChecked(p.loop)
        for b in (tool("start", "Go to the start", p.to_start, action=a["playback.start"]),
                  tool("back_one", "Back one frame", lambda: p.step(-1), action=a["playback.back_one"]), self.play,
                  tool("forward_one", "Forward one frame", lambda: p.step(1), action=a["playback.forward_one"]),
                  tool("end", "Go to the end", p.to_end, action=a["playback.end"]), self.loop):
            row.addWidget(b)
        grid.addLayout(row, 0, 1)
        right = QHBoxLayout()
        self.drop_label = QLabel()
        self.drop_label.setProperty("role", "dim")
        self.drop_label.setToolTip("Pictures left out since playback began because they were not ready in time")
        self.length = QLabel()
        self.length.setProperty("role", "dim")
        self.length.setToolTip("Length of the timeline")
        right.addStretch(1)
        right.addWidget(self.drop_label)
        right.addSpacing(8)
        right.addWidget(self.length)
        self.sound_button = menu_button("Listening volume")
        self.sound_button.setIcon(icon("volume"))
        self._volume()
        right.addWidget(self.sound_button)
        grid.addLayout(right, 0, 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(2, 1)
        return grid

    def _volume(self) -> None:
        """How loud you hear it. The mix and the export stay as they are."""
        st, m = self.services.settings, self.sound_button.menu()
        box = QWidget()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(12, 6, 12, 6)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(0, 100)
        slider.setValue(st["playback.volume"])
        slider.setFixedWidth(130)
        slider.setAccessibleName("Listening volume")
        value = QLabel(f"{slider.value()}%")
        value.setMinimumWidth(36)

        def show(v: int) -> None:
            value.setText(f"{v}%")
            self.sound_button.setIcon(icon("volume" if v else "mute"))
            for p in self.player.peers:
                if p.sound is not None and p.sound.device is not None:
                    p.sound.device.volume = (v / 100) ** 2

        slider.valueChanged.connect(show)
        slider.valueChanged.connect(lambda _v: self._keep_volume.start())
        self._keep_volume = QTimer(self, singleShot=True, interval=400)
        self._keep_volume.timeout.connect(lambda: st.set("playback.volume", slider.value()))
        lay.addWidget(slider)
        lay.addWidget(value)
        act = QWidgetAction(m)
        act.setDefaultWidget(box)
        m.addAction(act)
        m.addAction(self.services.actions["playback.scrub_sound"])
        show(slider.value())

    # ---- keeping up
    def _frame(self, img, _frame: int) -> None:
        for v in self._views():
            v.set_picture(img, self.player.before_frame)
        self.view.note = "" if self.player.complete else "A media file is missing or cannot be read"

    def _back(self, state) -> None:
        """Back in the app: a file that was missing may be there again."""
        if state == Qt.ApplicationActive and not self.player.complete and not self.player.playing:
            self.player.refresh()

    def _views(self) -> list[PictureView]:
        return [self.view] + [f.view for f in self.feeds.values()]

    def _sizes(self) -> None:
        sizes = [v._covered for v in self._views() if v.isVisible() or v is self.view]
        self.player.set_view_size(max(w for w, _ in sizes), max(h for _, h in sizes))
        self._labels()

    def _timeline(self) -> None:
        tl = self.session.timeline
        if tl is None:
            self.view.message = "There is no timeline. Make one to start editing."
            self.view.set_picture(None)
            return
        look = (tl.id, tl.width, tl.height, tl.fps, tl.drop_frame, tl.start_timecode)
        if look != self._seen:
            self._seen = look
            for v in self._views():
                v.set_picture_size(tl.width, tl.height)
            self.tc.setup(tl.fps, tl.drop_frame, tl.start_timecode)
            self._labels()
        self.length.setText(format_tc(tl.duration, tl.fps, tl.drop_frame))
        self.view.message = "" if tl.duration else (
            "Drag clips from the library to the timeline" if self.session.project.media else
            "Start by adding your files to the library. Drop them there, or use Import media in the File menu.")
        self.services.overlays.update()

    def _state(self, playing: bool) -> None:
        self.play.setIcon(icon("pause" if playing else "play"))
        self.meters.run(playing)
        self.services.overlays.enabled = not playing
        self.services.overlays.update()

    # ---- a title that is still coming in
    def _title_moving(self) -> tuple[str, int] | None:
        """(what it does, the nearest frame where it stands still) for a selected title at the playhead that is on its way in or out."""
        tl, f = self.session.timeline, self.session.playhead
        c = next((c for c in self.session.selected_clips() if c.kind == "title" and c.start <= f < c.end), None)
        if tl is None or c is None or c.generator is None:
            return None
        a, b = frames_at_rest(resolve(c.generator, f - c.start), float(tl.fps), c.duration)
        if a <= f - c.start < b:
            return None
        return ("in", c.start + a) if f - c.start < a else ("out", c.start + b - 1)

    def _rest_soon(self, *_a) -> None:
        if not self._rest.isActive():
            self._rest.start()

    def _show_rest(self) -> None:
        now = None if self.player.playing or not self.services.overlays.enabled else self._title_moving()
        if now:
            self.rest.setText("This title is still coming in. Show it in place" if now[0] == "in" else "This title is leaving. Show it in place")
            self.rest.adjustSize()
            self.rest.move((self.view.width() - self.rest.width()) // 2, self.view.height() - self.rest.height() - 14)
        self.rest.setVisible(now is not None)

    def _to_rest(self) -> None:
        now = self._title_moving()
        if now:
            self.player.seek(now[1])

    def eventFilter(self, o, e) -> bool:
        if o is self.view and e.type() == QEvent.Resize and self.rest.isVisible():
            self._rest_soon()
        return False

    def _drops(self, n: int) -> None:
        self.drop_label.setText(f"{n} dropped" if n else "")

    def _labels(self) -> None:
        shown = self.view.view().scale * self.devicePixelRatioF()
        self.zoom_button.setText(f"{shown:.0%}" if self.view.zoom else f"Fit {shown:.0%}")
        self.quality_button.setText(dict(QUALITY)[self.player.quality])

    def _quality_menu(self) -> None:
        m, p = self.quality_button.menu(), self.player
        m.clear()
        tl = self.session.timeline
        for key, label in QUALITY:
            if tl and key != "auto":
                k = {"full": 1, "half": 2, "quarter": 4}[key]
                label += f"  ({tl.width // k} x {tl.height // k})"
            act = m.addAction(label, lambda k=key: self.services.settings.set("playback.quality", k))
            act.setCheckable(True)
            act.setChecked(p.quality == key)
        m.addSeparator()
        m.addAction(self.services.actions["playback.proxies"])

    def _tools(self) -> None:
        """The window turns handles off on pages where nothing is placed."""
        for b in self.mode_buttons.values():
            if b.isHidden() == self.services.overlays.enabled:
                b.setVisible(self.services.overlays.enabled)

    def _mode(self, mode: str) -> None:
        for k, b in self.mode_buttons.items():
            b.setChecked(k == mode)

    # ---- acting
    def _guide(self, key: str, on: bool) -> None:
        self.view.guides ^= {key} if on != (key in self.view.guides) else set()
        self.guides_button.setChecked(bool(self.view.guides))
        self.view.update()

    def _transparency(self, on: bool) -> None:
        self.player.alpha = on
        for v in self._views():
            v.transparency = on
            v.update()

    def _click(self, x: float, y: float) -> None:
        tl = self.session.timeline
        if tl is None or self.services.overlays.mode == "off" or self.player.playing:
            return
        c = clip_at(self.session.project, tl, self.session.playhead, x, y)
        ids = {c.id} if c else set()
        if c and c.link_id and self.session.linked_selection:
            ids |= {o.id for t in tl.tracks for o in t.clips if o.link_id == c.link_id}
        self.session.set_selection(ids)

    def _edit_title(self) -> None:
        """A double click on a title: its first click selected it."""
        c = next((c for c in self.session.selected_clips() if c.kind == "title"), None)
        if c is not None and not self.player.playing:
            self.services.edit_title(c.id)

    def _toggle_wipe(self) -> None:
        on = not self.player.compare
        self.player.compare = on
        for v in self._views():
            v.wipe = (v.wipe if v.wipe is not None else 0.5) if on else None
        self.wipe_button.setChecked(on)
        self.services.actions["view.compare"].setChecked(on)

    def _toggle_bypass(self) -> None:
        on = not self.player.bypass
        self.player.bypass = "grade" if on else ""
        self.bypass_button.setChecked(on)
        self.bypass_button.setIcon(icon("eye_off" if on else "eye"))
        self.services.actions["view.bypass"].setChecked(on)

    def toggle_feed(self, which: str) -> None:
        if which in self.feeds:
            self.feeds[which].close()
            return
        feed = self.feeds[which] = CleanFeed(self.services, "Picture")
        tl = self.session.timeline
        if tl:
            feed.view.set_picture_size(tl.width, tl.height)
        feed.view.wipe, feed.view.transparency = self.view.wipe, self.view.transparency
        feed.view.set_picture(self.player.last_frame, self.player.before_frame)
        feed.view.view_resized.connect(lambda _w, _h: self._sizes())
        feed.closed.connect(lambda: self._feed_closed(which))
        here = self.screen()
        other = next((s for s in QGuiApplication.screens() if s is not here), None)
        if which == "full":
            feed.setGeometry(here.geometry())
            feed.showFullScreen()
        elif other is not None:
            feed.setGeometry(other.geometry())
            feed.showFullScreen()
        else:
            feed.resize(960, 540)
            feed.show()
        self.services.actions[f"view.{'full_screen' if which == 'full' else 'second_screen'}"].setChecked(True)

    def _feed_closed(self, which: str) -> None:
        feed = self.feeds.pop(which, None)
        if feed is not None:
            feed.deleteLater()
            self.services.actions[f"view.{'full_screen' if which == 'full' else 'second_screen'}"].setChecked(False)
            self._sizes()

    def save_frame(self, path: str = "") -> None:
        """Draw this frame at full size, off the UI thread, and write it as PNG."""
        project, tid, tl, frame = self.session.project, self.session.timeline_id, self.session.timeline, self.session.playhead
        if tl is None:
            return
        if not path:
            stamp = format_tc(self.tc.base + frame, tl.fps, tl.drop_frame).replace(":", "").replace(";", "")
            folder = os.path.dirname(self.session.path) or os.path.expanduser("~")
            path, _ = QFileDialog.getSaveFileName(self, "Save frame", os.path.join(folder, f"{tl.name} {stamp}.png"), "PNG picture (*.png)")
            if not path:
                return
        if not path.lower().endswith(".png"):
            path += ".png"

        def work() -> None:
            problem = ""
            try:
                img = render_u8(self.services.renderer, plan_frame(project, tid, frame), tl.width, tl.height)
                if not to_qimage(img).save(path, "PNG"):
                    problem = "the file could not be written"
            except Exception as e:
                problem = str(e)
            self._saved.emit(path, problem)

        threading.Thread(target=work, name="save-frame", daemon=True).start()

    def _still_saved(self, path: str, problem: str) -> None:
        name = os.path.basename(path)
        self.session.status.emit(f"{name} was not saved: {problem}" if problem else f"Saved {name}")

    def closeEvent(self, e) -> None:
        for f in list(self.feeds.values()):
            f.close()
        super().closeEvent(e)


def create(session, services) -> QWidget:
    return ProgramViewer(session, services)
