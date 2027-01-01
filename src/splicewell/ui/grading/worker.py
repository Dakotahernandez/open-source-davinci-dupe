"""One background thread for the grade page's small pictures, newest request first."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal

log = logging.getLogger(__name__)


class _Job(QRunnable):
    def __init__(self, owner: Worker, slot: str, fn: Callable[[], Any]):
        super().__init__()
        self.owner, self.slot, self.fn = owner, slot, fn

    def run(self) -> None:
        try:
            out = self.fn()
        except Exception:
            log.exception("grade page job %s failed", self.slot)
            out = None
        try:
            self.owner._done.emit(self.slot, out)
        except RuntimeError:  # the window closed meanwhile
            pass


class Worker(QObject):
    """``run(slot, fn, then)`` calls ``fn`` in a thread and ``then(result)`` on the UI thread.

    While a slot is busy only its newest request is kept, so a drag never builds up a queue.
    """

    _done = Signal(str, object)

    def __init__(self, parent: QObject | None = None, threads: int = 1):
        super().__init__(parent)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(threads)
        self._busy: dict[str, Callable[[Any], None]] = {}
        self._next: dict[str, tuple[Callable[[], Any], Callable[[Any], None]]] = {}
        self._done.connect(self._finish, Qt.QueuedConnection)

    def run(self, slot: str, fn: Callable[[], Any], then: Callable[[Any], None]) -> None:
        if slot in self._busy:
            self._next[slot] = (fn, then)
            return
        self._busy[slot] = then
        self._pool.start(_Job(self, slot, fn))

    def cancel(self, slot: str) -> None:
        self._next.pop(slot, None)
        if slot in self._busy:
            self._busy[slot] = lambda _out: None

    @property
    def idle(self) -> bool:
        return not self._busy

    def _finish(self, slot: str, out: Any) -> None:
        then = self._busy.pop(slot, None)
        queued = self._next.pop(slot, None)
        if queued:
            self.run(slot, *queued)
        if then is not None and out is not None:
            then(out)

    def close(self) -> None:
        self._next.clear()
        self._busy.clear()
        self._pool.clear()
        self._pool.waitForDone(3000)
