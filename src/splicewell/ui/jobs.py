"""Long work in the background, shown in one place at the foot of the window.

    services.jobs.run("Making proxy for beach.mov", work, done=use_result)

``work(job)`` runs on a worker thread. It calls ``job.report(0.4)`` as it goes and
``job.check()`` where it can stop. ``done(result)`` runs back on the UI thread. Work that
has its own thread calls ``services.jobs.add(title, cancel=fn)`` and then ``report`` and
``finish`` or ``fail`` on the job it gets, from any thread. Call ``run``, ``add`` and
``cancel`` on the UI thread.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, Qt, Signal

log = logging.getLogger(__name__)
WORKERS = 3


class Cancelled(Exception):
    """Raised by ``job.check()`` after the person pressed Cancel."""


class Job(QObject):
    changed = Signal()
    finished = Signal(object)  # the result
    failed = Signal(str)
    cancelled_ = Signal()
    _tick = Signal(float, str)
    _end = Signal(str, object)

    def __init__(self, title: str, cancel: Callable[[], None] | None = None, quiet: bool = False):
        super().__init__()
        self.title = title
        self.detail = ""
        self.progress: float | None = None  # 0..1, or None when unknown
        self.state = "waiting"  # "waiting" "running" "done" "failed" "cancelled"
        self.quiet = quiet  # not counted in the status bar
        self.can_cancel = True
        self.error = ""
        self._stop = threading.Event()
        self._on_cancel = cancel
        self._last = 0.0
        self._tick.connect(self._ticked, Qt.QueuedConnection)
        self._end.connect(self._ended, Qt.QueuedConnection)

    # ---- from any thread
    @property
    def cancelled(self) -> bool:
        return self._stop.is_set()

    def check(self) -> None:
        if self._stop.is_set():
            raise Cancelled

    def report(self, progress: float | None, detail: str = "") -> None:
        now = time.monotonic()
        if now - self._last > 0.05 or progress in (0, 1):
            self._last = now
            self._tick.emit(-1.0 if progress is None else float(progress), detail)

    def finish(self, result: Any = None) -> None:
        self._end.emit("cancelled" if self.cancelled else "done", result)

    def fail(self, message: str) -> None:
        self._end.emit("cancelled" if self.cancelled else "failed", message)

    def cancel(self) -> None:
        if self.active and not self._stop.is_set():
            self._stop.set()
            if self._on_cancel:
                self._on_cancel()
            self.changed.emit()

    @property
    def active(self) -> bool:
        return self.state in ("waiting", "running")

    # ---- on the UI thread
    def _ticked(self, progress: float, detail: str) -> None:
        if self.active:
            self.state = "running"
            self.progress = None if progress < 0 else min(progress, 1.0)
            if detail:
                self.detail = detail
            self.changed.emit()

    def _ended(self, state: str, value: object) -> None:
        if not self.active:
            return
        self.state = state
        self.changed.emit()
        if state == "done":
            self.finished.emit(value)
        elif state == "failed":
            self.error = str(value)
            self.failed.emit(self.error)
        else:
            self.cancelled_.emit()


class JobManager(QObject):
    changed = Signal()  # a job started, moved on or ended
    job_failed = Signal(object)  # the Job, for the notice in the window

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.jobs: list[Job] = []  # waiting and running
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._threads: list[threading.Thread] = []
        self._own: list[threading.Thread] = []
        self._closed = False

    def run(self, title: str, work: Callable[[Job], Any], done: Callable[[Any], None] | None = None,
            failed: Callable[[str], None] | None = None, quiet: bool = False, own_thread: bool = False) -> Job:
        """Queue ``work`` for a worker thread. Without ``failed`` an error shows as a notice.

        ``own_thread`` starts at once instead of waiting behind long jobs. ``quiet`` jobs are not listed.
        """
        job = self._track(Job(title, quiet=quiet), done, failed)
        if own_thread:
            t = threading.Thread(target=self._do, args=(job, work), name="job-own", daemon=True)
            self._own = [x for x in self._own if x.is_alive()] + [t]
            t.start()
            return job
        self._queue.put((job, work))
        if len(self._threads) < WORKERS:
            t = threading.Thread(target=self._worker, name=f"job-{len(self._threads)}", daemon=True)
            self._threads.append(t)
            t.start()
        return job

    def add(self, title: str, cancel: Callable[[], None] | None = None, quiet: bool = False) -> Job:
        """Show work that runs on a thread of its own. Without ``cancel`` it can not be stopped."""
        job = self._track(Job(title, cancel, quiet), None, None)
        job.can_cancel = cancel is not None
        job.state = "running"
        self.changed.emit()
        return job

    def _track(self, job: Job, done, failed) -> Job:
        self.jobs.append(job)
        if done:
            job.finished.connect(done)
        if failed:
            job.failed.connect(failed)
        else:
            job.failed.connect(lambda _m, j=job: self.job_failed.emit(j))
        job.changed.connect(lambda j=job: self._job_changed(j))
        self.changed.emit()
        return job

    def _job_changed(self, job: Job) -> None:
        if not job.active and job in self.jobs:
            self.jobs.remove(job)
        self.changed.emit()

    def visible(self) -> list[Job]:
        return [j for j in self.jobs if not j.quiet]

    def _worker(self) -> None:
        while True:
            job, work = self._queue.get()
            if job is None:
                return
            self._do(job, work)

    @staticmethod
    def _do(job: Job, work: Callable[[Job], Any]) -> None:
        try:
            if job.cancelled:
                job.finish()
                return
            job.report(None)
            try:
                job.finish(work(job))
            except Cancelled:
                job._stop.set()
                job.finish()
            except Exception as e:
                log.exception("job failed: %s", job.title)
                job.fail(str(e) or type(e).__name__)
        except RuntimeError:  # the window and its jobs are gone
            pass

    def close(self, wait: float = 3.0) -> None:
        """Ask everything to stop and give it a moment."""
        if self._closed:
            return
        self._closed = True
        for j in list(self.jobs):
            j.cancel()
        for _ in self._threads:
            self._queue.put((None, None))
        end = time.monotonic() + wait
        for t in self._threads + self._own:
            t.join(max(0.0, end - time.monotonic()))
