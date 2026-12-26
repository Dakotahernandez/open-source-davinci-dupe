"""The Analyse button of the Stabilise effect, for the inspector."""

from __future__ import annotations

from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget

from ..effects.stabilize import analyse_clip, covers
from .widgets import sync_for
from .widgets.paths import find_owner, get_path, update_param


class StabilizeRow(QWidget):
    """Measures the camera path of one clip in the background and stores it in effect ``effect_id``."""

    _running: dict[tuple[str, str], object] = {}  # (clip, effect) -> Job, so that a rebuilt inspector finds it again

    def __init__(self, session, services, clip_id: str, effect_id: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.session, self.services, self.key = session, services, (clip_id, effect_id)
        self.path = ("effects", effect_id, "track")
        self.button = QPushButton()
        self.button.clicked.connect(self._pressed)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(4)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setProperty("role", "dim")
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(self.button)
        row.addWidget(self.note, 1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 8)
        lay.setSpacing(6)
        lay.addLayout(row)
        lay.addWidget(self.bar)
        sync_for(session).add(self)
        if self.job is not None:
            self._follow(self.job)
        self.refresh()

    @property
    def job(self):
        return self._running.get(self.key)

    def track(self):
        return get_path(find_owner(self.session.timeline, self.key[0])[1], self.path) or ()

    def refresh(self, playhead_only: bool = False) -> None:
        if playhead_only:
            return
        job, track = self.job, self.track()
        self.bar.setVisible(job is not None)
        if job is not None:
            self.button.setText("Cancel")
            self.note.setText("Measuring the camera's movement")
            return
        self.button.setText("Analyse again" if track else "Analyse clip")
        if not track:
            self.note.setText("Not analysed yet. The effect starts to work after this.")
        elif not covers(track, self.session.project, self.session.timeline.id, self.key[0]):
            self.note.setText("The clip now shows frames that were not analysed. Analyse it again.")
        else:
            self.note.setText("Analysed. Changes below need no new analysis.")

    def _pressed(self) -> None:
        if self.job is not None:
            self.job.cancel()
            return
        project, tl, clip_id = self.session.project, self.session.timeline.id, self.key[0]
        media, name = self.services.media, find_owner(self.session.timeline, clip_id)[1].name

        def work(job):
            return analyse_clip(project, tl, clip_id, media, lambda n, total: job.report(n / total), lambda: job.cancelled)

        # These must outlive this widget: the inspector may be rebuilt while the work goes on.
        session, key, path, running = self.session, self.key, self.path, self._running

        def done(track):
            running.pop(key, None)
            if track:
                session.edit_timeline("Analyse camera movement", lambda t: update_param(t, key[0], path, lambda _old: track))

        job = self.services.jobs.run(f"Analysing {name}", work, done)
        running[key] = job
        for end in (job.failed, job.cancelled_):
            end.connect(lambda *_: running.pop(key, None))
        self._follow(job)
        self.refresh()

    def _follow(self, job) -> None:
        job.changed.connect(self._moved)
        for end in (job.finished, job.failed, job.cancelled_):
            end.connect(self._ended)

    def _moved(self) -> None:
        if self.job is not None:
            self.bar.setValue(round((self.job.progress or 0) * 1000))

    def _ended(self, *_args) -> None:
        self.refresh()
