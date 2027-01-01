"""The window of one sound effect, opened from a strip. It stays open beside the main window."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...audio.mixer import frame_to_sample
from ...effects import registry
from ...effects.audio_fx import EQ_BANDS, noise_profile
from ...model.params import set_value
from ..icons import icon
from ..theme import color
from ..widgets import BoolField, ChoiceField, EffectEditor, ParamRow, PathBinding, sync_for
from ..widgets.paths import find_owner, get_path, local_frame, update_param
from .graphs import BAND_COLOURS, EqGraph, LevelGraph

WITH_LEVELS = ("audio.compressor", "audio.limiter", "audio.gate", "audio.deesser", "audio.ducker", "audio.voice")


class EffectWindow(QWidget):
    closed = Signal()

    def __init__(self, session, services, tid: str, eid: str, parent: QWidget | None = None):
        super().__init__(parent, Qt.Tool)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.session, self.services, self.tid, self.eid = session, services, tid, eid
        self.path = ("master_effects" if tid == "" else "effects", eid)
        e = self.effect()
        self.definition = d = registry.get(e.type)
        self.setStyleSheet("EffectWindow { background: %s; }" % color("panel").name())  # noqa: UP031
        self.setAttribute(Qt.WA_StyledBackground)

        self.on = BoolField(e.enabled)
        self.on.setToolTip("Turn the effect on or off")
        self.on.edited.connect(self._enable)
        name = QLabel(d.name if d else e.type)
        name.setProperty("role", "heading")
        self.where = QLabel()
        self.where.setProperty("role", "dim")
        reset = QToolButton()
        reset.setIcon(icon("reset", 16))
        reset.setToolTip("Back to the defaults")
        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(self.on)
        head.addWidget(name)
        head.addWidget(self.where)
        head.addStretch(1)
        head.addWidget(reset)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(10)
        lay.addLayout(head)
        self.graph: QWidget | None = None
        self.editor = EffectEditor(session, tid, self.path)
        reset.clicked.connect(self.editor.reset)
        if d is None:
            lay.addWidget(self.editor)
        elif d.id == "audio.eq":
            self._equaliser(lay)
        else:
            if d.id in WITH_LEVELS:
                self.graph = LevelGraph(d.id, self.values, self.processor)
                self.graph.setFixedHeight(210 if d.id in ("audio.compressor", "audio.gate") else 110)
                lay.addWidget(self.graph)
            if d.id == "audio.ducker":
                self._sidechain(lay)
            if d.id == "audio.denoise":
                self._learn(lay)
            lay.addWidget(self.editor)
        lay.addStretch(1)
        self.setMinimumWidth(600 if self.definition is not None and self.definition.id == "audio.eq" else 500 if self.graph is not None else 400)
        self.setWindowTitle(d.name if d else e.type)
        sync_for(session).add(self)
        self.refresh()

    # ---- the effect
    def effect(self):
        _t, owner = find_owner(self.session.timeline, self.tid)
        return get_path(owner, self.path) if owner is not None else None

    def _frame(self) -> int:
        """The playhead as this owner's keys count it: a clip's keys start at the clip."""
        return local_frame(find_owner(self.session.timeline, self.tid)[1], self.session.playhead)

    def values(self) -> dict:
        e = self.effect()
        return registry.resolve(e, self._frame()) if e is not None else self.definition.defaults()

    def processor(self):
        """The running effect, while the timeline plays."""
        p = self.services.player
        if p is None or not p.playing:
            return None
        return self.services.mixer.processor(self.session.timeline_id, self.tid or "master", self.eid)

    def _rate(self) -> int:
        tl = self.session.timeline
        return tl.sample_rate if tl else 48000

    def refresh(self, playhead_only: bool = False) -> None:
        e = self.effect()
        if e is None:
            return
        self.on.set_value(e.enabled)
        tl = self.session.timeline
        t = find_owner(tl, self.tid)[1] if self.tid else None
        self.where.setText(f"on {t.name}" if t else "on the master")
        if self.graph is not None:
            self.graph.update()

    def _enable(self, on: bool, _done: bool) -> None:
        self.session.edit_timeline("Turn effect on or off", lambda tl: update_param(tl, self.tid, self.path, lambda e: replace(e, enabled=on)))

    def set_params(self, label: str, values: dict, done: bool = True) -> None:
        head = self._frame()

        def go(tl):
            for k, v in values.items():
                tl = update_param(tl, self.tid, (*self.path, k), lambda old, v=v: set_value(old, head, v))
            return tl

        self.session.edit_timeline(label, go, f"fx-{self.eid}")
        if done:
            self.session.end_merge()

    # ---- special parts
    def _equaliser(self, lay) -> None:
        def tap():
            p = self.processor()
            return getattr(p, "tap", None) if p is not None else None

        g = self.graph = EqGraph(self.values, self._rate, tap)
        g.setMinimumSize(560, 250)
        g.moved.connect(lambda _b, v, done: self.set_params("Change equaliser", v, done))
        g.chosen.connect(self._show_band)
        lay.addWidget(g, 1)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.bands, group = {}, QButtonGroup(self)
        for n, (b, label, _k) in enumerate(EQ_BANDS, 1):
            btn = QPushButton(f"{n}  {label}")
            btn.setCheckable(True)
            c = color(BAND_COLOURS[b])
            btn.setStyleSheet(f"QPushButton {{ padding: 3px 4px; font-size: 11px; border-bottom: 2px solid {c.name()}; }}"
                              f"QPushButton:checked {{ background: {color('line').name()}; border-color: {c.name()}; }}")
            btn.clicked.connect(lambda _=False, b=b: self._show_band(b))
            group.addButton(btn)
            self.bands[b] = btn
            row.addWidget(btn, 1)
        lay.addLayout(row)
        self._rows: dict[str, list[ParamRow]] = {}
        for p in self.definition.params:
            band = p.id.split("_")[0] if "_" in p.id else "out"
            r = ParamRow(self.session, p, PathBinding(self.session, (self.tid,), (*self.path, p.id), p.label))
            self._rows.setdefault(band, []).append(r)
            lay.addWidget(r)
        self._show_band("b2")

    def _show_band(self, band: str) -> None:
        self.graph.band = band
        self.bands[band].setChecked(True)
        for b, rows in self._rows.items():
            for r in rows:
                r.setVisible(b in (band, "out"))
        self.graph.update()

    def _sidechain(self, lay) -> None:
        """Which track the ducker listens to."""
        row = QHBoxLayout()
        label = QLabel("Listen to")
        self.source = ChoiceField()
        self.source.edited.connect(lambda v, _d: self.set_params("Choose what turns it down", {"source": v}))
        row.addWidget(label)
        row.addWidget(self.source, 1)
        lay.addLayout(row)
        base = self.refresh

        def refresh(playhead_only: bool = False) -> None:
            base(playhead_only)
            if not playhead_only and self.effect() is not None:
                tl = self.session.timeline
                self.source.set_choices([("", "Choose a track")] + [(t.id, t.name) for t in tl.audio_tracks() if t.id != self.tid])
                have = self.values()["source"]
                self.source.set_value(have if tl.track(have) else "")

        self.refresh = refresh

    def _learn(self, lay) -> None:
        """Takes the noise from the marked range, or from one second at the playhead."""
        row = QHBoxLayout()
        self.learn = QPushButton("Learn the noise")
        self.learn.setToolTip("Mark a range with In and Out where only the noise is heard, then press this. With no range it takes one second at the playhead")
        self.learn.clicked.connect(self.learn_noise)
        self.learned = QLabel()
        self.learned.setProperty("role", "dim")
        row.addWidget(self.learn)
        row.addWidget(self.learned, 1)
        lay.addLayout(row)
        base = self.refresh

        def refresh(playhead_only: bool = False) -> None:
            base(playhead_only)
            if self.effect() is not None:
                self.learned.setText("Learned" if self.values()["profile"] else "Nothing learned yet")

        self.refresh = refresh

    def learn_noise(self) -> None:
        project, tid = self.session.project, self.session.timeline_id
        tl = project.timeline(tid)
        rate = tl.sample_rate
        a = frame_to_sample(self.session.playhead, tl)
        b = a + rate
        if tl.in_point is not None and tl.out_point is not None and tl.out_point > tl.in_point:
            a, b = frame_to_sample(tl.in_point, tl), frame_to_sample(tl.out_point, tl)
        # What reaches this effect: the track with only the effects before it.
        field = self.path[0]

        def before(o):
            es = getattr(o, field)
            i = next((i for i, e in enumerate(es) if e.id == self.eid), 0)
            return replace(o, **{field: es[:i]})

        if self.tid:
            track, owner = find_owner(tl, self.tid)
            t = before(owner) if track is None else replace(track, clips=(before(owner),), transitions=(), effects=())
            tl = replace(tl, tracks=(replace(t, muted=False, solo=False, gain_db=0.0, pan=0.0),), master_effects=(), master_gain_db=0.0)
        else:
            tl = replace(before(tl), master_gain_db=0.0)
        project = project.with_timeline(tl)
        mixer = self.services.mixer.fork()
        self.learn.setEnabled(False)

        def work(_job):
            x = mixer.render(project, tid, a, min(b - a, 20 * rate))
            return noise_profile(x, rate) if np.abs(x).max() > 1e-6 else None

        def done(profile) -> None:
            self.learn.setEnabled(True)
            if profile is None:
                self.services.notify("There is no sound at that place to learn from.")
            elif self.effect() is not None:
                self.set_params("Learn noise", {"profile": profile, "mode": "learned"})

        def failed(message: str) -> None:
            self.learn.setEnabled(True)
            self.services.notify(f"The noise could not be learned: {message}")

        self.services.jobs.run("Learning the noise", work, done, failed, quiet=True)

    # ---- window
    def place(self, panel: QWidget) -> None:
        """Above the mixer, moved a little for each window that is already open."""
        self.adjustSize()
        n = len(getattr(panel, "windows", ())) % 6
        at = panel.mapToGlobal(QPoint(16 + 26 * n, -self.height() - 40 + 26 * n))
        screen = panel.screen().availableGeometry() if panel.screen() else None
        if screen is not None:
            at.setX(min(max(at.x(), screen.left() + 8), max(screen.left() + 8, screen.right() - self.width() - 8)))
            at.setY(min(max(at.y(), screen.top() + 30), max(screen.top() + 30, screen.bottom() - self.height() - 8)))
        self.move(at)

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(e)

    def closeEvent(self, e) -> None:
        self.closed.emit()
        super().closeEvent(e)
