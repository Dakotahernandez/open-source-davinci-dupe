"""Notices when media files vanish, come back or change on disk, without touching the disk on the UI thread."""

from __future__ import annotations

import os

from PySide6.QtCore import QObject, QTimer, Signal

SECONDS = 6


class FileWatch(QObject):
    changed = Signal()  # ``missing`` is different

    def __init__(self, services, parent=None):
        super().__init__(parent)
        self.services = services
        self.missing: frozenset[str] = frozenset()
        self._paths: tuple[str, ...] = ()
        self._stamps: dict[str, tuple | None] = {}
        self._busy = self._again = False
        self._timer = QTimer(self, interval=SECONDS * 1000)
        self._timer.timeout.connect(self.look)

    def follow(self, paths) -> None:
        paths = tuple(dict.fromkeys(paths))
        if paths != self._paths:
            self._paths = paths
            self.look()

    def active(self, on: bool) -> None:
        """Only while the library is on screen."""
        if on:
            self._timer.start()
            self.look()
        else:
            self._timer.stop()

    def look(self) -> None:
        if self._busy:
            self._again = True
            return
        if not self._paths:
            self._done({})
            return
        self._busy = True
        paths = self._paths

        def work(job) -> dict:
            out = {}
            for p in paths:
                job.check()
                try:
                    st = os.stat(p)
                    out[p] = (st.st_size, st.st_mtime_ns)
                except OSError:
                    out[p] = None
            return out

        job = self.services.jobs.run("Checking media files", work, self._done, lambda _m: self._done(None), quiet=True, own_thread=True)
        job.cancelled_.connect(lambda: self._done(None))

    def _done(self, stamps: dict | None) -> None:
        self._busy = False
        if stamps is not None:
            fresh = [p for p, s in stamps.items() if p in self._stamps and self._stamps[p] != s]
            for p in fresh:
                self.forget(p)
            self._stamps = stamps
            if fresh and getattr(self.services, "player", None) is not None:  # what is on screen may come from them
                for player in self.services.player.peers:
                    player.refresh()
            missing = frozenset(p for p, s in stamps.items() if s is None)
            if missing != self.missing:
                self.missing = missing
                self.changed.emit()
        if self._again:
            self._again = False
            self.look()

    def forget(self, path: str) -> None:
        """The file is not what it was: drop every picture and sound kept from it."""
        s = self.services
        for part, name in ((s.thumbs, "invalidate"), (s.waves, "invalidate"), (s.media, "forget"), (s.audio, "forget")):
            fn = getattr(part, name, None)
            if fn is not None:
                fn(path)
