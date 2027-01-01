"""The jobs indicator in the status bar and its list."""

from __future__ import annotations

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .icons import icon
from .jobs import Job, JobManager


def _bar(width: int) -> QProgressBar:
    b = QProgressBar()
    b.setTextVisible(False)
    b.setFixedSize(width, 6)
    return b


def _show(bar: QProgressBar, progress: float | None) -> None:
    bar.setRange(0, 0 if progress is None else 1000)
    if progress is not None:
        bar.setValue(round(progress * 1000))


class _Row(QWidget):
    def __init__(self, job: Job):
        super().__init__()
        self.job = job
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        col = QVBoxLayout()
        col.setSpacing(3)
        self.title = QLabel()
        self.title.setTextFormat(Qt.PlainText)
        self.bar = _bar(260)
        self.detail = QLabel()
        self.detail.setProperty("role", "dim")
        for w in (self.title, self.bar, self.detail):
            col.addWidget(w)
        lay.addLayout(col, 1)
        self.stop = QToolButton()
        self.stop.setIcon(icon("close"))
        self.stop.setToolTip("Cancel")
        self.stop.setAccessibleName(f"Cancel {job.title}")
        self.stop.clicked.connect(job.cancel)
        self.stop.setVisible(job.can_cancel)
        lay.addWidget(self.stop)
        job.changed.connect(self.update_row)
        self.update_row()

    def update_row(self) -> None:
        j = self.job
        fm = self.title.fontMetrics()
        self.title.setText(fm.elidedText(j.title, Qt.ElideMiddle, 260))
        self.title.setToolTip(j.title)
        state = "Stopping" if j.cancelled else "Waiting" if j.state == "waiting" else ""
        self.detail.setText(fm.elidedText(state or j.detail or (f"{j.progress:.0%}" if j.progress is not None else "Working"),
                                          Qt.ElideRight, 260))
        self.stop.setEnabled(not j.cancelled)
        if j.state == "waiting":
            self.bar.setRange(0, 1)
            self.bar.setValue(0)
        else:
            _show(self.bar, j.progress)


class JobsButton(QToolButton):
    """Hidden while nothing runs."""

    def __init__(self, jobs: JobManager):
        super().__init__()
        self.jobs = jobs
        self.setToolTip("Background work")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 0, 8, 0)
        self.bar = _bar(80)
        self.text = QLabel()
        for w in (self.bar, self.text):
            w.setAttribute(Qt.WA_TransparentForMouseEvents)
            lay.addWidget(w)
        self.popup = QFrame(self, Qt.Popup)
        self.popup.setObjectName("jobs")
        self.popup_lay = QVBoxLayout(self.popup)
        self.popup_lay.setSpacing(10)
        self.rows: dict[int, _Row] = {}
        self.clicked.connect(self.open_list)
        jobs.changed.connect(self.refresh)
        self.refresh()

    def sizeHint(self):
        return self.layout().sizeHint()

    def refresh(self) -> None:
        shown = self.jobs.visible()
        self.setVisible(bool(shown))
        if shown:
            known = [j.progress for j in shown if j.progress is not None]
            _show(self.bar, sum(known) / len(shown) if known else None)
            t = shown[0].title if len(shown) == 1 else f"{len(shown)} jobs"
            self.text.setText(self.fontMetrics().elidedText(t, Qt.ElideMiddle, 240))
            self.setAccessibleName(f"Background work: {t}")
            self.updateGeometry()
        if self.popup.isVisible():
            self._sync(shown)

    def _sync(self, shown: list[Job]) -> None:
        for key in [k for k, r in self.rows.items() if r.job not in shown]:
            r = self.rows.pop(key)
            r.hide()
            r.deleteLater()
        for j in shown:
            if id(j) not in self.rows:
                self.rows[id(j)] = r = _Row(j)
                self.popup_lay.addWidget(r)
        if not shown:
            self.popup.hide()
        self.popup.adjustSize()

    def open_list(self) -> None:
        self._sync(self.jobs.visible())
        size = self.popup.sizeHint()
        at = self.mapToGlobal(QPoint(self.width() - size.width(), -size.height() - 4))
        self.popup.move(at)
        self.popup.show()
