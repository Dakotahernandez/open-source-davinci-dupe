"""The mixer: a strip for every sound track, and the master."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...model import ops
from ...model.params import Animated
from ..icons import icon
from ..theme import color
from . import commands
from .automation import Writer
from .fxwindow import EffectWindow
from .strip import Strip

TICK = 33
PAN_LAWS = ((0.0, "Balance, the middle stays at 0 dB"), (-3.0, "Middle at -3 dB"), (-4.5, "Middle at -4.5 dB"), (-6.0, "Middle at -6 dB"))


class MixerPanel(QWidget):
    def __init__(self, session, services):
        super().__init__()
        self.session, self.services = session, services
        self.writer = Writer(session, services, self)
        self.strips: dict[str, Strip] = {}
        self.windows: dict[tuple[str, str], EffectWindow] = {}
        self._tl = None

        bar = QHBoxLayout()
        bar.setContentsMargins(8, 4, 8, 4)
        bar.setSpacing(4)
        head = QLabel("Mixer")
        head.setProperty("role", "heading")
        bar.addWidget(head)
        bar.addStretch(1)
        for name, text, tip, fn in (
            ("mic", "Record voice", "Record a voice-over from a microphone onto a track", lambda: commands.record_voice(session, services)),
            ("volume", "Duck", "Turn music down under speech by writing level keyframes", lambda: commands.duck(session, services)),
            ("add", "Track", "Add a sound track", self.add_track),
        ):
            b = QToolButton()
            b.setIcon(icon(name, 16))
            b.setIconSize(QSize(15, 15))
            b.setText(text)
            b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, fn=fn: fn())
            bar.addWidget(b)

        more = QToolButton()
        more.setIcon(icon("more", 16))
        more.setToolTip("Mixer options")
        more.setAccessibleName("Mixer options")
        more.clicked.connect(lambda: self._options(more))
        bar.addWidget(more)

        self.row = QWidget()
        self._lay = QHBoxLayout(self.row)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(0)
        self.empty = QLabel("No sound tracks yet.")
        self.empty.setProperty("role", "dim")
        self.empty.setAlignment(Qt.AlignCenter)
        self._lay.addWidget(self.empty)
        self._lay.addStretch(1)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(self.row)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.master = Strip(session, self.writer, "")
        self.master.open_effect.connect(self.open_effect)
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self.scroll, 1)
        body.addWidget(self.master)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addLayout(bar)
        rule = QFrame()
        rule.setFixedHeight(1)
        rule.setStyleSheet(f"background: {color('line_soft').name()};")
        lay.addWidget(rule)
        lay.addLayout(body, 1)

        self._timer = QTimer(self, interval=TICK)
        self._timer.timeout.connect(self._tick)
        session.project_changed.connect(lambda _o, _n: self.refresh())
        session.timeline_changed.connect(lambda _i: self.refresh())
        session.project_opened.connect(self.refresh)
        session.playhead_changed.connect(lambda _f: self._follow())
        self.refresh()

    # ---- strips
    def refresh(self) -> None:
        tl = self.session.timeline
        if tl is self._tl and tl is not None:
            return
        self._tl = tl
        tracks = tl.audio_tracks() if tl else ()
        ids = [t.id for t in tracks]
        if ids != list(self.strips):
            for tid in [t for t in self.strips if t not in ids]:
                s = self.strips.pop(tid)
                s.hide()
                s.deleteLater()
                self.writer.armed.discard(tid)
            for i, tid in enumerate(ids):
                s = self.strips.get(tid)
                if s is None:
                    s = self.strips[tid] = Strip(self.session, self.writer, tid)
                    s.open_effect.connect(self.open_effect)
                self._lay.insertWidget(i, s)
            self.strips = {tid: self.strips[tid] for tid in ids}
        self.empty.setVisible(not ids)
        for s in (*self.strips.values(), self.master):
            s.refresh()
        self._moving = [s for s in (*self.strips.values(), self.master) if (o := s.owner()) is not None and any(
            isinstance(p, Animated) for p in ((o.master_gain_db,) if s.master else (o.gain_db, o.pan)))]
        for key, w in list(self.windows.items()):
            if w.effect() is None:
                self.windows.pop(key)
                w.close()

    def _follow(self) -> None:
        if self.isVisible():
            for s in self._moving:
                s.refresh_levels()

    def add_track(self) -> None:
        if self.session.timeline is not None:
            self.session.edit_timeline("Add sound track", lambda tl: ops.add_track(tl, "audio"))

    def _options(self, button: QToolButton) -> None:
        m = QMenu(self)
        m.setAttribute(Qt.WA_DeleteOnClose)
        law = float(self.session.project.settings.get("audio.pan_law", 0.0) or 0.0)
        sub = m.addMenu("Pan law")
        for v, text in PAN_LAWS:
            a = sub.addAction(text, lambda v=v: self.set_pan_law(v))
            a.setCheckable(True)
            a.setChecked(v == law)
        m.addAction("Clear the over lights", self.clear_lights)
        m.popup(button.mapToGlobal(button.rect().bottomLeft()))

    def set_pan_law(self, law: float) -> None:
        self.session.apply("Change pan law", lambda p: replace(p, settings={**p.settings, "audio.pan_law": law}))

    def clear_lights(self) -> None:
        for s in (*self.strips.values(), self.master):
            s.meter.clear()

    # ---- meters
    def showEvent(self, e) -> None:
        super().showEvent(e)
        self._timer.start()
        self._follow()

    def hideEvent(self, e) -> None:
        super().hideEvent(e)
        self._timer.stop()

    def _tick(self) -> None:
        player = getattr(self.services, "player", None)
        got = self.services.mixer.meters if player is not None and player.playing else {}
        for tid, s in self.strips.items():
            s.meter.feed(got.get(tid))
        self.master.meter.feed(got.get("master"))

    # ---- effect windows
    def open_effect(self, tid: str, eid: str) -> EffectWindow:
        w = self.windows.get((tid, eid))
        if w is None:
            w = self.windows[tid, eid] = EffectWindow(self.session, self.services, tid, eid, self)
            w.closed.connect(lambda k=(tid, eid): self.windows.pop(k, None))
            w.place(self)
        w.show()
        w.raise_()
        w.activateWindow()
        return w


def create(session, services) -> QWidget:
    return MixerPanel(session, services)
