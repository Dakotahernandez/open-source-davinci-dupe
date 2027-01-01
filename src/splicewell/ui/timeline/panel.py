"""The timeline panel: toolbar, track headers, the painted canvas and the scroll bars."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, QSize, Qt, QTimer
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QScrollBar,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..icons import icon
from .canvas import TimelineCanvas
from .commands import Commands
from .controller import TimelineController
from .dialogs import MatchDialog, match_fields
from .headers import TrackHeaders
from .paint import ClipPainter


class TimelinePanel(QWidget):
    def __init__(self, session, services, parent=None):
        super().__init__(parent)
        self.session, self.services = session, services
        self.ctrl = services.timeline = TimelineController(session, services, parent=self)
        self.view = self.ctrl.view
        self.painter = ClipPainter(self.view, services, self)
        self.canvas = TimelineCanvas(self.ctrl, self.painter)
        self.headers = TrackHeaders(self.ctrl, self.canvas)
        self.commands = Commands(self.ctrl, self.canvas, self.headers, self)
        self.ctrl.match_first = self._match_first
        self._views: dict[str, tuple[float, float, float]] = {}  # zoom and scroll of each timeline
        self._shown = session.timeline_id
        self._fitted = False

        self.hbar, self.vbar = QScrollBar(Qt.Orientation.Horizontal), QScrollBar(Qt.Orientation.Vertical)
        self.hbar.valueChanged.connect(lambda x: self.view.set_x(x))
        self.vbar.valueChanged.connect(self._vscroll)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(0)
        grid.addWidget(self.headers, 0, 0)
        grid.addWidget(self.canvas, 0, 1)
        grid.addWidget(self.vbar, 0, 2)
        grid.addWidget(self.hbar, 1, 1)
        grid.setColumnStretch(1, 1)
        grid.setRowStretch(0, 1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._toolbar())
        lay.addLayout(grid, 1)
        self.setFocusProxy(self.canvas)

        self.canvas.menu_requested.connect(lambda what, at: self.commands.canvas_menu(what).popup(at))
        self.canvas.marker_edit_requested.connect(self.commands.edit_marker)
        self.canvas.files_dropped.connect(self._files)
        self.headers.menu_requested.connect(lambda row, at: self.commands.header_menu(row).popup(at))
        self.view.changed.connect(self._bars)
        session.timeline_changed.connect(self._switched)
        session.project_opened.connect(self._opened)
        session.project_changed.connect(self._project)
        self._names()
        self._bars()
        self._player = None
        QTimer.singleShot(0, self._find_player)
        self._find_player()

    def sizeHint(self) -> QSize:
        return QSize(1100, 400)

    # ---- toolbar
    def _button(self, command: str) -> QToolButton:
        b = QToolButton()
        a = self.services.actions[command]
        b.setDefaultAction(a)
        b.setIconSize(QSize(18, 18))
        b.setFixedSize(28, 26)
        b.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._tips.append((b, a))
        return b

    def _retip(self) -> None:
        for b, a in self._tips:
            key = a.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
            tip = a.text().rstrip(".") + (f" ({key})" if key else "")
            b.setToolTip(tip + (f"\n{a.statusTip()}" if a.statusTip() else ""))
            b.setAccessibleName(a.text())

    def _toolbar(self) -> QWidget:
        self._tips: list = []
        bar = QWidget()
        bar.setFixedHeight(36)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(8, 4, 8, 4)
        lay.setSpacing(3)

        def line() -> None:
            f = QFrame()
            f.setFixedSize(1, 18)
            f.setStyleSheet("background: palette(mid);")
            lay.addSpacing(5)
            lay.addWidget(f)
            lay.addSpacing(5)

        for t in ("select", "trim", "razor", "hand", "zoom"):
            lay.addWidget(self._button(f"tool.{t}"))
        line()
        lay.addWidget(self._button("timeline.snap"))
        lay.addWidget(self._button("timeline.linked"))
        self.services.actions["mark.marker"].setIcon(icon("marker"))
        lay.addWidget(self._button("mark.marker"))
        line()
        self.back = self._button("timeline.back")
        self.back.hide()
        lay.addWidget(self.back)
        self.picker = QComboBox()
        self.picker.setMinimumWidth(120)
        self.picker.setMaximumWidth(240)
        self.picker.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.picker.setToolTip("Switch to another timeline")
        self.picker.setAccessibleName("Timeline")
        self.picker.activated.connect(lambda i: self.session.set_timeline(self.picker.itemData(i)))
        self.picker.activated.connect(lambda _i: self.canvas.setFocus())  # so that Space plays again
        lay.addWidget(self.picker, 1)
        self.services.actions["timeline.new"].setIcon(icon("add"))
        self.services.actions["timeline.settings"].setIcon(icon("settings"))
        lay.addWidget(self._button("timeline.new"))
        lay.addWidget(self._button("timeline.settings"))
        lay.addStretch(2)
        lay.addWidget(self._button("view.zoom_fit"))
        lay.addWidget(self._button("view.zoom_out"))
        self.zoom = QSlider(Qt.Orientation.Horizontal)
        self.zoom.setRange(0, 1000)
        self.zoom.setFixedWidth(130)
        self.zoom.setToolTip("Zoom. Ctrl and the mouse wheel zoom at the pointer")
        self.zoom.setAccessibleName("Timeline zoom")
        self.zoom.valueChanged.connect(self._zoomed)
        lay.addWidget(self.zoom)
        lay.addWidget(self._button("view.zoom_in"))
        self._retip()
        self.services.actions.keys_changed.connect(self._retip)
        return bar

    def _zoomed(self, v: int) -> None:
        x = self.view.fx(self.session.playhead)
        self.view.zoom_at(self.view.ppf_at(v / 1000), x if 0 <= x <= self.view.width else self.view.width / 2)

    def _names(self) -> None:
        with QSignalBlocker(self.picker):
            self.picker.clear()
            for t in self.session.project.timelines:
                self.picker.addItem(t.name, t.id)
            self.picker.setCurrentIndex(self.picker.findData(self.session.timeline_id))
        outer = self.ctrl.back_to()
        self.back.setVisible(outer is not None)
        if outer:
            self.back.setToolTip(f"Back to {outer.name}")

    # ---- scroll bars
    def _bars(self) -> None:
        v = self.view
        with QSignalBlocker(self.hbar), QSignalBlocker(self.vbar), QSignalBlocker(self.zoom):
            self.hbar.setRange(0, int(max(v.max_x(), v.x)))
            self.hbar.setPageStep(v.width)
            self.hbar.setSingleStep(40)
            self.hbar.setValue(int(v.x))
            lo, hi = v.y_range()
            self.vbar.setRange(int(lo), int(hi))
            self.vbar.setPageStep(v.height)
            self.vbar.setSingleStep(20)
            self.vbar.setValue(int(v.y))
            self.zoom.setValue(round(v.zoom_pos() * 1000))
        self.vbar.setEnabled(hi - lo >= 1)

    def _vscroll(self, y: int) -> None:
        self.view.scroll_y(y)

    # ---- following the project
    def _switched(self, timeline_id: str) -> None:
        v = self.view
        if self._shown:
            self._views[self._shown] = (v.ppf, v.x, v.y)
        self._shown = timeline_id
        self._names()
        if timeline_id in self._views:
            v.ppf, v.x, v.y = self._views[timeline_id]
            v.set_y(v.y)
            v.changed.emit()
        else:
            self.commands.fit()

    def _opened(self) -> None:
        self._views.clear()
        self._shown = ""

    def _project(self, old, new) -> None:
        a, b = old.timelines, new.timelines
        was, now = old.timeline(self.session.timeline_id), self.session.timeline
        if was and now and was is not now and not was.duration and now.duration and self._fitted:
            QTimer.singleShot(0, self.commands.fit)  # the first clip: show all of it
        if a is not b and [(t.id, t.name) for t in a] != [(t.id, t.name) for t in b]:
            self._names()

    def showEvent(self, e) -> None:
        super().showEvent(e)
        if not self._fitted:
            self._fitted = True
            QTimer.singleShot(0, self.commands.fit)
        self.painter.offline.check(self.session.project.media, force=True)
        self._find_player()

    def _find_player(self) -> None:
        p = getattr(self.services, "player", None)
        if p is not None and self._player is None and hasattr(p, "state_changed"):
            self._player = p
            p.state_changed.connect(self._playing)

    def _playing(self, on) -> None:
        self.canvas.playing = bool(on)
        self.headers.show_meters(bool(on))

    # ---- placing clips
    def _match_first(self, items) -> dict | None:
        tl = self.session.timeline
        films = [m for m in items if getattr(m, "video", None) and getattr(m, "kind", "") != "image"]
        share: dict = {}  # seconds of each format: of a mixed lot the most used one counts, not the first
        for m in films:
            k = (m.video.width, m.video.height, m.video.fps)
            share[k] = share.get(k, 0) + m.duration
        item = next((m for m in films if share[(m.video.width, m.video.height, m.video.fps)] == max(share.values())), None)
        fields = match_fields(item, tl) if item else None
        return fields if fields and MatchDialog(item, tl, self, fields).exec() else None

    def _files(self, paths, where: dict) -> None:
        """Files dropped from the desktop: import them, then place them where they were dropped."""
        from ..library.importer import import_files

        tid = self.session.timeline_id

        def place(ids) -> None:
            tl = self.session.timeline
            items = [m for m in (self.session.project.media_item(i) for i in ids) if m]
            if tl is None or tl.id != tid or not items:
                return
            # tracks as they are now, since the import ran on while the person worked
            spots = {k: v if v in (None, "new") else tl.track(v.id) for k, v in where.items() if k in ("video", "audio")}
            self.canvas.place_items(items, {**where, **spots})

        import_files(self.session, self.services, paths, done=place)


def create(session, services) -> QWidget:
    return TimelinePanel(session, services)
