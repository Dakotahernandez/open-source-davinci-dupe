"""A small worker pool where the newest request wins and what fell off the screen is forgotten."""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable

from PySide6.QtCore import QObject, QTimer, Signal

log = logging.getLogger(__name__)


class NewestFirst:
    """Runs ``work(keys)`` on daemon threads. ``group(key)`` says which keys are cheaper done together."""

    def __init__(self, work: Callable[[list], None], workers: int, limit: int, name: str,
                 group: Callable[[Hashable], Hashable] | None = None, batch: int = 1):
        self._work, self._workers, self._limit, self._name = work, workers, limit, name
        self._group, self._batch = group, batch
        self._cond = threading.Condition()
        self._pending: OrderedDict[Hashable, None] = OrderedDict()
        self._running: set[Hashable] = set()
        self._threads: list[threading.Thread] = []
        self._stop = False

    def ask(self, key: Hashable) -> None:
        with self._cond:
            if self._stop or key in self._running:
                return
            self._pending[key] = None
            self._pending.move_to_end(key)
            while len(self._pending) > self._limit:
                self._pending.popitem(last=False)
            if len(self._threads) < self._workers:
                t = threading.Thread(target=self._run, name=self._name, daemon=True)
                self._threads.append(t)
                t.start()
            self._cond.notify()

    def forget(self, match: Callable[[Hashable], bool] | None = None) -> None:
        with self._cond:
            for k in [k for k in self._pending if match is None or match(k)]:
                del self._pending[k]

    def __len__(self) -> int:
        with self._cond:
            return len(self._pending) + len(self._running)

    @property
    def stopping(self) -> bool:
        return self._stop

    def _take(self) -> list:
        key = next(reversed(self._pending))
        keys = [key]
        if self._group and self._batch > 1:
            g = self._group(key)
            for k in reversed(self._pending):
                if len(keys) >= self._batch:
                    break
                if k != key and self._group(k) == g:
                    keys.append(k)
        for k in keys:
            del self._pending[k]
        self._running.update(keys)
        return keys

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._pending and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                keys = self._take()
            try:
                self._work(keys)
            except Exception:
                log.exception("%s job failed", self._name)
            finally:
                with self._cond:
                    self._running.difference_update(keys)

    def close(self, timeout: float = 3.0) -> None:
        with self._cond:
            self._stop = True
            self._pending.clear()
            self._cond.notify_all()
        for t in self._threads:
            t.join(timeout)


class ReadySignal(QObject):
    """Gathers paths marked on any thread and announces each once, a few times a second, on the UI thread."""

    ready = Signal(str)
    _wake = Signal()

    def __init__(self, parent: QObject | None = None, interval_ms: int = 40):
        super().__init__(parent)
        self._lock = threading.Lock()
        self._paths: set[str] = set()
        self._interval = interval_ms
        self._wake.connect(self._later)

    def mark(self, path: str) -> None:
        with self._lock:
            first = not self._paths
            self._paths.add(path)
        if first:
            try:
                self._wake.emit()
            except RuntimeError:  # the app is closing
                pass

    def _later(self) -> None:
        QTimer.singleShot(self._interval, self._flush)

    def _flush(self) -> None:
        with self._lock:
            paths, self._paths = self._paths, set()
        for p in paths:
            self.ready.emit(p)
