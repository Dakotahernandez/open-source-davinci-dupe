"""How loud the programme is: live while it plays, or measured over the whole timeline."""

from __future__ import annotations

import threading

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ...audio import ops
from ...audio.loudness import SILENCE, TARGETS, Loudness, Reading, measure_render
from ...audio.mixer import frame_to_sample
from ..theme import color
from ..widgets import ChoiceField, NumberField
from .graphs import _path, _px


def clock(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


class Tile(QFrame):
    """One reading: a small title, the number and its unit."""

    def __init__(self, title: str, unit: str, tip: str, big: bool = False):
        super().__init__()
        self.setToolTip(tip)
        self.setObjectName("tile")
        self.setStyleSheet(f"#tile {{ background: {color('raised').name()}; border-radius: 4px; }}")
        self.big = big
        head = QLabel(title)
        head.setProperty("role", "dim")
        self.number = QLabel("-")
        self.unit = QLabel(unit)
        self.unit.setProperty("role", "dim")
        self.note = QLabel("")
        self.note.setProperty("role", "dim")
        self.note.setVisible(big)
        row = QHBoxLayout()
        row.setSpacing(5)
        row.addWidget(self.number, 0, Qt.AlignBaseline)
        row.addWidget(self.unit, 0, Qt.AlignBaseline)
        row.addStretch(1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 7, 10, 7)
        lay.setSpacing(1)
        lay.addWidget(head)
        lay.addLayout(row)
        if big:
            lay.addWidget(self.note)
        lay.addStretch(1)
        self.show_value(None)

    def show_value(self, v: float | None, name: str = "text", note: str = "") -> None:
        self.number.setText("-" if v is None or v <= SILENCE + 0.5 else f"{v:.1f}")
        self.number.setStyleSheet(f"color: {color(name).name()}; font-size: {30 if self.big else 17}px; font-weight: 600;")
        self.note.setText(note)


class History(QWidget):
    """Short-term loudness as a line over momentary, with the target across."""

    def __init__(self):
        super().__init__()
        self.data, self.target, self.seconds = np.zeros((0, 2), np.float32), -14.0, 0.0
        self.setMinimumHeight(90)

    def set_data(self, data: np.ndarray, target: float) -> None:
        self.data, self.target = data, target
        self.update()

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        _px(q, 9)
        box = QRectF(28, 4, self.width() - 34, self.height() - 22)
        q.fillRect(box, color("field"))
        top = max(-5.0, self.target + 9)
        low = min(-41.0, self.target - 18)

        def y(v):
            return box.bottom() - (np.clip(v, low, top) - low) / (top - low) * box.height()

        for db in range(-60, 1, 6 if box.height() > 120 else 12):
            if low < db < top:
                yy = float(y(db))
                q.setPen(QPen(color("line", 120), 1))
                q.drawLine(QPointF(box.left(), yy), QPointF(box.right(), yy))
                q.setPen(color("text_faint"))
                q.drawText(QRectF(0, yy - 6, 23, 12), Qt.AlignRight | Qt.AlignVCenter, str(db))
        n = len(self.data)
        q.setPen(color("text_faint"))
        total = 4.0 * np.ceil(max(n * 0.1, 8.0) / 4)
        for i in range(5):
            x = box.left() + box.width() * i / 4
            r = QRectF(x - 24, box.bottom() + 3, 48, 12)
            r.moveLeft(min(max(r.left(), box.left()), box.right() - 48))
            q.drawText(r, Qt.AlignLeft if i == 0 else Qt.AlignRight if i == 4 else Qt.AlignCenter, clock(total * i / 4))
        q.setClipRect(box)
        if n > 1:
            cols = max(2, int(box.width()))
            at = np.linspace(0, n, min(cols, n) + 1).astype(int)
            m = np.maximum.reduceat(self.data[:, 0], at[:-1])
            s = np.maximum.reduceat(self.data[:, 1], at[:-1])
            x = box.left() + (at[:-1] + 0.5) * 0.1 / total * box.width()
            fill = _path(np.concatenate([[x[0]], x, [x[-1]]]), np.concatenate([[box.bottom()], y(m), [box.bottom()]]))
            q.fillPath(fill, color("info", 60))
            ok = s > SILENCE + 1
            if ok.sum() > 1:
                q.setPen(QPen(color("text"), 1.6))
                q.drawPath(_path(x[ok], y(s[ok])))
        yy = float(y(self.target))
        q.setPen(QPen(color("accent"), 1.2, Qt.DashLine))
        q.drawLine(QPointF(box.left(), yy), QPointF(box.right(), yy))
        q.setClipping(False)
        if n < 2:
            q.setPen(color("text_faint"))
            _px(q, 12)
            q.drawText(box, Qt.AlignCenter, "Play the timeline, or analyse all of it")


class LoudnessPanel(QWidget):
    def __init__(self, session, services):
        super().__init__()
        self.session, self.services = session, services
        self.live: Loudness | None = None
        self._lock = threading.Lock()
        self.whole: tuple[Reading, object, str] | None = None  # reading, project, timeline id
        self._shown: Reading | None = None
        self.job = None

        self.integrated = Tile("Integrated", "LUFS", "Loudness of all of it, quiet parts left out by the standard's gates", True)
        self.short = Tile("Short term", "LUFS", "The last 3 seconds")
        self.momentary = Tile("Momentary", "LUFS", "The last 0.4 seconds")
        self.range = Tile("Range", "LU", "How far quiet and loud parts lie apart")
        self.peak = Tile("True peak", "dBTP", "The highest level, also between the samples")
        grid = QGridLayout()
        grid.setSpacing(6)
        grid.addWidget(self.integrated, 0, 0, 2, 1)
        for i, t in enumerate((self.short, self.momentary, self.range, self.peak)):
            grid.addWidget(t, i // 2, 1 + i % 2)
        grid.setColumnStretch(0, 5)
        grid.setColumnStretch(1, 4)
        grid.setColumnStretch(2, 4)

        self.history = History()
        self.source = QLabel()
        self.source.setProperty("role", "dim")
        self.preset = ChoiceField([(t, f"{name}, {t:.0f} LUFS") for t, name in TARGETS] + [(0.0, "My own")], -14.0)
        self.preset.edited.connect(lambda v, _d: self._set_target(v) if v else None)
        self.target = NumberField(-14.0, -40.0, -5.0, 0.5, "LUFS")
        self.target.setFixedWidth(84)
        self.target.edited.connect(lambda v, _d: self._set_target(v))
        aim = QHBoxLayout()
        aim.setSpacing(8)
        lab = QLabel("Target")
        aim.addWidget(lab)
        aim.addWidget(self.preset, 1)
        aim.addWidget(self.target)
        self.analyse = QPushButton("Analyse timeline")
        self.analyse.setToolTip("Measure the whole timeline in the background")
        self.analyse.clicked.connect(self.run)
        self.match = QPushButton("Match target")
        self.match.setToolTip("Set the master level so that the timeline lands on the target. A limiter is added when peaks would go over -1 dBTP")
        self.match.clicked.connect(self.match_target)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.bar.hide()
        act = QHBoxLayout()
        act.setSpacing(8)
        act.addWidget(self.analyse)
        act.addWidget(self.match)
        act.addWidget(self.source, 1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)
        lay.addLayout(grid)
        lay.addWidget(self.history, 1)
        lay.addLayout(aim)
        lay.addLayout(act)
        lay.addWidget(self.bar)

        self._timer = QTimer(self, interval=200)
        self._timer.timeout.connect(self._tick)
        player = services.player
        if player is not None:
            player.state_changed.connect(self._playing)
        session.project_changed.connect(lambda _o, _n: self._show())
        session.timeline_changed.connect(lambda _i: self._forget())
        session.project_opened.connect(self._forget)
        self._show()

    # ---- live
    def _playing(self, on: bool) -> None:
        listeners = self.services.mixer.listeners
        if on and self.isVisible():
            tl = self.session.timeline
            with self._lock:
                self.live = Loudness(tl.sample_rate)
            if self._heard not in listeners:
                listeners.append(self._heard)
            self._timer.start()
        elif not on:
            if self._heard in listeners:
                listeners.remove(self._heard)
            self._timer.stop()
            self._show()

    def showEvent(self, e) -> None:
        super().showEvent(e)
        p = self.services.player
        if p is not None and p.playing and self._heard not in self.services.mixer.listeners:
            self._playing(True)

    def _heard(self, _start: int, block: np.ndarray) -> None:
        """Called by the mixer on the sound thread."""
        with self._lock:
            if self.live is not None:
                self.live.push(block)

    def _tick(self) -> None:
        if self.isVisible():
            self._show()

    def _forget(self) -> None:
        self.whole = None
        with self._lock:
            self.live = None
        self._show()

    # ---- whole timeline
    def run(self) -> None:
        if self.job is not None:
            self.job.cancel()
            return
        project, tid = self.session.project, self.session.timeline_id
        tl = project.timeline(tid)
        if tl is None or tl.duration == 0:
            self.services.notify("There is nothing on the timeline to measure.", "info")
            return
        mixer = self.services.mixer.fork()
        end = frame_to_sample(tl.duration, tl)

        def work(job):
            return measure_render(lambda a, n: mixer.render(project, tid, a, n), tl.sample_rate, 0, end, job.report, lambda: job.cancelled)

        def done(r) -> None:
            self._over()
            if r is not None and self.session.timeline_id == tid:
                self.whole = (r, project.timeline(tid), tid)
                with self._lock:
                    self.live = None
                self._show()

        def failed(message: str) -> None:
            self._over()
            self.services.notify(f"The timeline could not be measured: {message}")

        self.job = self.services.jobs.run("Measuring loudness", work, done, failed)
        self.job.cancelled_.connect(self._over)
        self.job.changed.connect(self._progress)
        self.analyse.setText("Stop")
        self.bar.setRange(0, 1000)
        self.bar.setValue(0)
        self.bar.show()

    def _progress(self) -> None:
        if self.job is not None and self.job.progress is not None:
            self.bar.setValue(round(self.job.progress * 1000))

    def _over(self) -> None:
        self.job = None
        self.analyse.setText("Analyse timeline")
        self.bar.hide()

    def match_target(self) -> None:
        if self.whole is None:
            return
        r = self.whole[0]
        by = self.target.value() - r.integrated
        self.session.edit_timeline("Match loudness", lambda tl: ops.match_loudness(tl, by, r.true_peak))
        self.run()

    # ---- showing
    def _set_target(self, v: float) -> None:
        self.target.set_value(v)
        self.preset.set_value(v if v in [t for t, _n in TARGETS] else 0.0)
        self._show()

    def _show(self) -> None:
        with self._lock:
            live = self.live.reading() if self.live is not None else None
        stale = self.whole is not None and self.whole[1] is not self.session.timeline
        r = live if live is not None else self.whole[0] if self.whole else None
        self._shown = r
        aim = self.target.value()
        if r is None or r.integrated <= SILENCE:
            self.integrated.show_value(None)
        else:
            d = r.integrated - aim
            note = "On target" if abs(d) <= 0.5 else f"{abs(d):.1f} LU {'over' if d > 0 else 'under'} the target"
            self.integrated.show_value(r.integrated, "ok" if abs(d) <= 1 else "accent", note)
        self.short.show_value(r.short_term if live is not None else r.max_short_term if r else None)
        self.momentary.show_value(r.momentary if live is not None else r.max_momentary if r else None)
        self.range.show_value(r.range if r and r.seconds > 3 else None)
        self.peak.show_value(r.true_peak if r else None, "danger" if r and r.true_peak > -1 else "text")
        self.short.unit.setText("LUFS" if live is not None or r is None else "LUFS max")
        self.momentary.unit.setText("LUFS" if live is not None or r is None else "LUFS max")
        self.history.set_data(r.history if r else np.zeros((0, 2), np.float32), aim)
        self.match.setEnabled(self.whole is not None and not stale and self.whole[0].integrated > SILENCE and self.job is None)
        if live is not None:
            text = f"Since play started, {clock(live.seconds)}"
        elif self.whole is None:
            text = ""
        else:
            text = "The timeline has changed since" if stale else f"Whole timeline, {clock(r.seconds)}"
        self.source.setText(text)


def create(session, services) -> QWidget:
    return LoudnessPanel(session, services)
