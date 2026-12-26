"""The render queue: exports waiting, running and finished, one at a time in a background thread.

Each job keeps the project as it was when it was added, so editing goes on meanwhile. Jobs and
history are written to disk and come back after a restart. All methods are for the UI thread.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal

from ..audio.mixer import Mixer
from ..config import data_dir, write_atomic
from ..model.serialize import from_data, project_from_data, project_to_data, to_data
from ..model.types import Project, new_id
from . import exporter
from .plan import ExportCancelled, ExportError, ExportSettings, size_text

log = logging.getLogger(__name__)
KEEP_FINISHED = 50
OVER = ("done", "failed", "cancelled")


@dataclass(eq=False)
class QueueItem:
    name: str
    timeline_id: str
    settings: ExportSettings
    project: Project | None = None  # None until loaded back from disk
    snapshot: str = ""  # file name of the project on disk
    id: str = field(default_factory=new_id)
    state: str = "waiting"  # "waiting" "running" "done" "failed" "cancelled"
    progress: float = 0.0
    done: int = 0
    total: int = 0
    fps: float = 0.0  # frames rendered a second
    left: float | None = None  # seconds to go
    took: float = 0.0
    size: int = 0  # of the finished file, or the guess while running
    note: str = ""  # such as a change of encoder
    error: str = ""
    path: str = ""  # what was written
    ended: float = 0.0  # clock time
    thumb: np.ndarray | None = None  # small uint8 RGBA picture

    SAVED = ("name", "timeline_id", "snapshot", "id", "state", "progress", "took", "size", "note", "error", "path", "ended")


class _Meter:
    """Speed and time left, from the last few seconds, not counting pauses."""

    def __init__(self) -> None:
        self.marks: deque[tuple[float, int]] = deque()
        self.start = time.monotonic()
        self.paused = 0.0

    def now(self) -> float:
        return time.monotonic() - self.start - self.paused

    def add(self, done: int, total: int) -> tuple[float, float | None]:
        t = self.now()
        self.marks.append((t, done))
        while len(self.marks) > 2 and self.marks[0][0] < t - 12:
            self.marks.popleft()
        (t0, d0), (t1, d1) = self.marks[0], self.marks[-1]
        fps = (d1 - d0) / (t1 - t0) if t1 > t0 else 0.0
        overall = done / t if t > 0 else 0.0
        rate = (fps + overall) / 2 if fps and overall else fps or overall
        return fps, (total - done) / rate if rate > 0 and t > 1 else None


class RenderQueue(QObject):
    changed = Signal()  # items added, removed, moved, or one changed state
    updated = Signal(str)  # progress or picture of the item with this id
    ended = Signal(object)  # a QueueItem that is done, failed or cancelled
    idle = Signal()  # nothing left to run
    _tick = Signal(str, int, int, float, object, object)
    _picture = Signal(str, object)
    _said = Signal(str, str)
    _over = Signal(str, str, str)

    def __init__(self, parent: QObject | None = None, folder: Path | None = None, audio: Any = None):
        super().__init__(parent)
        self.items: list[QueueItem] = []
        self.paused = False
        self.adapter = ""  # graphics card to draw with, see engine.select
        self.on = False  # goes on to the next waiting item
        self._folder = folder or data_dir() / "exports"
        self._audio = audio  # shared decoded sound, optional
        self._current: QueueItem | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._go = threading.Event()
        self._go.set()
        self._meter = _Meter()
        self._poster: np.ndarray | None = None  # a picture from the first half of the running export
        self._disk = ThreadPoolExecutor(1, thread_name_prefix="queue-save")
        self._closed = False
        self._tick.connect(self._on_tick, Qt.QueuedConnection)
        self._picture.connect(self._on_picture, Qt.QueuedConnection)
        self._said.connect(self._on_said, Qt.QueuedConnection)
        self._over.connect(self._on_over, Qt.QueuedConnection)
        self._load()

    # ---- reading
    def item(self, item_id: str) -> QueueItem | None:
        return next((i for i in self.items if i.id == item_id), None)

    @property
    def current(self) -> QueueItem | None:
        return self._current

    @property
    def waiting(self) -> list[QueueItem]:
        return [i for i in self.items if i.state == "waiting"]

    def paths(self) -> list[str]:
        """Files that waiting and running items will write."""
        return [i.settings.path for i in self.items if i.state in ("waiting", "running")]

    # ---- changing
    def add(self, project: Project, timeline_id: str, settings: ExportSettings, name: str = "", first: bool = False) -> QueueItem:
        """Add a snapshot of ``project``. Checks nothing slow; the job itself reports what is wrong."""
        it = QueueItem(name or os.path.basename(settings.path), timeline_id, settings, project)
        same = next((o for o in self.items if o.project is project and o.snapshot), None)
        it.snapshot = same.snapshot if same else f"{it.id}.json"
        if same is None:
            self._disk.submit(self._write_snapshot, it.snapshot, project)
        at = next((k for k, o in enumerate(self.items) if o.state == "waiting"), len(self.items)) if first else len(self.items)
        self.items.insert(at, it)
        self._touch()
        return it

    def start(self) -> None:
        self.on = True
        self.resume()
        self._next()
        self.changed.emit()

    def pause(self) -> None:
        if self._current is not None and not self.paused:
            self.paused = True
            self._go.clear()
            self._paused_at = time.monotonic()
            self.changed.emit()

    def resume(self) -> None:
        if self.paused:
            self.paused = False
            self._meter.paused += time.monotonic() - self._paused_at
            self._go.set()
            self.changed.emit()

    def stop(self) -> None:
        """Finish the running job, start no other."""
        self.on = False
        self.changed.emit()

    def cancel(self, item_id: str) -> None:
        it = self.item(item_id)
        if it is None:
            return
        if it is self._current:
            self._stop.set()
            self.resume()
        elif it.state == "waiting":
            it.state, it.ended = "cancelled", time.time()
            self._touch()
            self.ended.emit(it)

    def retry(self, item_id: str) -> None:
        it = self.item(item_id)
        if it is None or it.state not in OVER:
            return
        it.state, it.error, it.note, it.progress, it.left, it.path, it.done, it.size = "waiting", "", "", 0.0, None, "", 0, 0
        self.items.remove(it)
        self.items.append(it)
        self._touch()
        if self.on or self._current is None:
            self.start()

    def remove(self, item_id: str) -> None:
        it = self.item(item_id)
        if it is not None and it is not self._current:
            self.items.remove(it)
            self._touch()

    def clear_finished(self) -> None:
        self.items = [i for i in self.items if i.state not in OVER]
        self._touch()

    def move(self, item_id: str, before_id: str = "") -> None:
        """Put a waiting item in front of another, or at the end."""
        it = self.item(item_id)
        if it is None or it.state != "waiting" or item_id == before_id:
            return
        self.items.remove(it)
        k = next((n for n, o in enumerate(self.items) if o.id == before_id), len(self.items))
        self.items.insert(k, it)
        self._touch()

    def close(self, wait: float = 10.0) -> None:
        """The app is quitting: stop cleanly. What was running waits for the next start."""
        if self._closed:
            return
        self._closed = True
        self.on = False
        t, it = self._thread, self._current
        self._stop.set()
        self._go.set()
        if t is not None:
            t.join(wait)
        if it is not None and it.state == "running":
            it.state, it.progress = "waiting", 0.0
        self._save()
        self._disk.shutdown(wait=True)

    # ---- running
    def _next(self) -> None:
        if self._current is not None or not self.on or self._closed:
            return
        it = next((i for i in self.items if i.state == "waiting"), None)
        if it is None:
            self.on = False
            self.changed.emit()
            self.idle.emit()
            return
        self._current = it
        it.state, it.progress, it.thumb = "running", 0.0, None
        self._stop.clear()
        self._meter = _Meter()
        self._last, self._poster = 0.0, None
        self._thread = threading.Thread(target=self._work, args=(it,), name="export", daemon=True)
        self._thread.start()
        self._touch()

    def _cancelled(self) -> bool:
        self._go.wait()
        return self._stop.is_set()

    def _work(self, it: QueueItem) -> None:
        state, text = "failed", ""
        try:
            project = it.project
            if project is None:
                project = it.project = project_from_data(json.loads((self._folder / it.snapshot).read_text("utf-8")))
            mixer = Mixer(self._audio)
            text = exporter.export(
                project, it.timeline_id, it.settings, mixer=mixer, adapter=self.adapter, progress=lambda i, n: self._progress(it, i, n),
                cancelled=self._cancelled, preview=lambda img, _f: self._picture.emit(it.id, img), message=lambda t: self._said.emit(it.id, t),
            )
            state = "done"
        except ExportCancelled:
            state = "cancelled"
        except (ExportError, ValueError) as e:
            text = str(e)
        except FileNotFoundError:
            text = "The saved copy of this project is gone. Add the export again."
        except Exception as e:
            log.exception("export %s", it.settings.path)
            text = f"Something went wrong ({type(e).__name__}: {e}). The log has the details."
        with contextlib.suppress(RuntimeError):  # the app is gone
            self._over.emit(it.id, state, text)

    def _progress(self, it: QueueItem, done: int, total: int) -> None:
        now = time.monotonic()
        if now - self._last < 0.15 and done < total:
            return
        self._last = now
        fps, left = self._meter.add(done, total)
        size = None
        if 0 < done < total and it.settings.container not in ("png", "tiff", "jpeg", "gif"):
            with contextlib.suppress(OSError):
                written = os.path.getsize(exporter.partial_path(it.settings.path))
                size = int(written * total / done) if written > 200_000 else None  # before that it is still in buffers
        self._tick.emit(it.id, done, total, fps, left, size)

    # ---- back on the UI thread
    def _on_tick(self, item_id: str, done: int, total: int, fps: float, left, size) -> None:
        it = self.item(item_id)
        if it is not None and it.state == "running":
            it.done, it.total, it.fps, it.left, it.progress = done, total, fps, left, done / max(1, total)
            it.took = self._meter.now()
            if size is not None and it.progress > 0.03:
                it.size = size
            self.updated.emit(item_id)

    def _on_picture(self, item_id: str, img) -> None:
        it = self.item(item_id)
        if it is not None:
            it.thumb = img
            if it.progress <= 0.45:
                self._poster = img
            self.updated.emit(item_id)

    def _on_said(self, item_id: str, text: str) -> None:
        it = self.item(item_id)
        if it is not None:
            it.note = text
            self.updated.emit(item_id)

    def _on_over(self, item_id: str, state: str, text: str) -> None:
        it, self._current = self._current, None
        self._thread = None
        if it is None:
            return
        self.paused = False
        self._go.set()
        if self._closed:
            return
        it.state, it.ended, it.took, it.left = state, time.time(), self._meter.now(), None
        if state == "done":
            it.path, it.progress = text, 1.0
            it.thumb = self._poster if self._poster is not None else it.thumb  # the end is often black
            it.size = _size_of(text)
        else:
            it.error = text
        over = [i for i in self.items if i.state in OVER]
        for old in over[: max(0, len(over) - KEEP_FINISHED)]:
            self.items.remove(old)
        self._touch()
        self.ended.emit(it)
        self._next()

    # ---- disk
    def _touch(self) -> None:
        self._save()
        self.changed.emit()

    def _save(self) -> None:
        rows = []
        for i in self.items:
            d = {k: getattr(i, k) for k in QueueItem.SAVED}
            if d["state"] == "running":
                d["state"], d["progress"] = "waiting", 0.0
            rows.append(d | {"settings": to_data(i.settings)})
        self._disk.submit(self._write_index, json.dumps({"items": rows}, ensure_ascii=False).encode(), {i.snapshot for i in self.items})

    def _write_index(self, data: bytes, used: set[str]) -> None:
        try:
            write_atomic(self._folder / "queue.json", data)
            for f in self._folder.glob("*.json"):
                if f.name != "queue.json" and f.name not in used:
                    f.unlink(missing_ok=True)
        except OSError as e:
            log.warning("render queue not saved: %s", e)

    def _write_snapshot(self, name: str, project: Project) -> None:
        try:
            write_atomic(self._folder / name, json.dumps(project_to_data(project), ensure_ascii=False).encode())
        except OSError as e:
            log.warning("render queue not saved: %s", e)

    def _load(self) -> None:
        try:
            rows = json.loads((self._folder / "queue.json").read_text("utf-8"))["items"]
        except FileNotFoundError:
            return
        except (OSError, ValueError, KeyError, TypeError) as e:
            log.warning("render queue not read: %s", e)
            return
        for d in rows:
            try:
                s = from_data(ExportSettings, d["settings"])
                it = QueueItem(d["name"], d["timeline_id"], s, snapshot=d["snapshot"])
                for k in QueueItem.SAVED:
                    setattr(it, k, d[k])
                self.items.append(it)
            except (KeyError, TypeError, ValueError) as e:
                log.warning("one export in the queue was not read: %s", e)


def _size_of(path: str) -> int:
    with contextlib.suppress(OSError):
        if os.path.isdir(path):
            return sum(e.stat().st_size for e in os.scandir(path))
        return os.path.getsize(path)
    return 0


__all__ = ["QueueItem", "RenderQueue", "size_text"]
