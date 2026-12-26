"""Brings files and folders into the project without holding up the window.

``import_files`` is the one way in, for the dialog, for drops on the library and for drops on the timeline.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

from PySide6.QtCore import QMimeData, QObject, Signal

from ...media.probe import MEDIA_SUFFIXES, probe, probe_sequence
from ...media.sequence import group_sequences
from ...model.types import Bin, MediaItem, Project, new_id

SKIP_NAMES = {"thumbs.db", "desktop.ini"}


@dataclass(frozen=True, slots=True)
class Found:
    path: str
    bins: tuple[str, ...]  # names of the folders it was in, from the dropped folder down
    sequence: bool = False


def scan(paths: Sequence[str], cancelled: Callable[[], bool] = lambda: False) -> tuple[list[Found], list[str]]:
    """Media files in the order given, folders searched to the bottom. Second: files that are not media."""
    out: list[Found] = []
    unknown: list[str] = []
    seen: set[str] = set()

    def add(files: list[str], bins: tuple[str, ...], picked: bool) -> None:
        firsts, rest = group_sequences(files)
        order = {f: i for i, f in enumerate(files)}
        for f in sorted(firsts + rest, key=order.__getitem__):
            real = os.path.realpath(f)
            if real in seen:
                continue
            seen.add(real)
            if os.path.splitext(f)[1].lower() in MEDIA_SUFFIXES:
                out.append(Found(f, bins, f in firsts))
            elif picked:
                unknown.append(f)

    loose = []
    for p in map(os.path.abspath, paths):
        if not os.path.isdir(p):
            loose.append(p)
            continue
        root = os.path.basename(p.rstrip("/\\")) or p
        for folder, dirs, names in os.walk(p):
            if cancelled():
                return out, unknown
            dirs[:] = sorted((d for d in dirs if not d.startswith((".", "$"))), key=str.casefold)
            rel = os.path.relpath(folder, p)
            bins = (root, *([] if rel == "." else rel.split(os.sep)))
            add([os.path.join(folder, n) for n in sorted(names, key=str.casefold)
                 if not n.startswith(".") and n.lower() not in SKIP_NAMES], bins, False)
    add(loose, (), True)
    return out, unknown


def fingerprint(path: str, size: int) -> str:
    """Tells a copy of a file from another file of the same size, by its ends and middle."""
    h = hashlib.blake2b(str(size).encode(), digest_size=16)
    with open(path, "rb") as f:
        for at in (0, size // 2, max(0, size - 65536)):
            f.seek(at)
            h.update(f.read(65536))
    return h.hexdigest()


def add_to_project(p: Project, items: Sequence[tuple[MediaItem, tuple[str, ...]]], bin_id: str) -> Project:
    """Adds items, making the bins their folder names ask for and using bins that are already there."""
    if bin_id and not any(b.id == bin_id for b in p.bins):
        bin_id = ""
    bins = list(p.bins)
    known = {(b.parent_id, b.name): b.id for b in bins}
    media = []
    for item, names in items:
        parent = bin_id
        for n in names:
            if (parent, n) not in known:
                known[parent, n] = new_id()
                bins.append(Bin(known[parent, n], n, parent))
            parent = known[parent, n]
        media.append(replace(item, bin_id=parent))
    return replace(p, bins=tuple(bins), media=p.media + tuple(media)) if media else p


class Import(QObject):
    """One import. Items appear in the library a batch at a time, as one undo step."""

    _batch = Signal(object)
    done = Signal(list)  # the media ids: new ones, and those already in the library

    def __init__(self, session, services, paths: Sequence[str], bin_id: str, allow_copies: bool):
        super().__init__()
        self.session, self.services = session, services
        self.paths = [os.fspath(p) for p in paths]
        self.bin_id, self.allow_copies = bin_id, allow_copies
        self.project_id = session.project.id
        self.media = session.project.media  # what was there before
        self.ids: list[str] = []
        self.errors: list[str] = []
        self.copies: list[str] = []
        self.already = 0
        self._merge = f"import-{new_id()}"
        self._batch.connect(self._add)

    def work(self, job) -> None:
        job.report(None, "Looking for media")
        found, unknown = scan(self.paths, lambda: job.cancelled)
        self.errors += [f"{os.path.basename(p)} is not a kind of media that can be imported." for p in unknown]
        by_path = {os.path.realpath(m.path): m.id for m in self.media}
        by_size: dict[int, list[MediaItem]] = {}
        for m in self.media:
            by_size.setdefault(m.file_size, []).append(m)
        prints: dict[str, str] = {}
        ready: list = []
        lock = threading.Lock()

        def look(f: Found):
            if job.cancelled:
                return None
            old = by_path.get(os.path.realpath(f.path))
            if old:
                return old
            try:
                item = probe_sequence(f.path) if f.sequence else probe(f.path)
                if not self.allow_copies and not f.sequence:
                    with lock:
                        same = list(by_size.get(item.file_size, ()))
                    mine = fingerprint(item.path, item.file_size) if same else ""
                    for m in same:
                        if m.id not in prints:
                            try:
                                prints[m.id] = fingerprint(m.path, m.file_size)
                            except OSError:
                                prints[m.id] = ""
                        if prints[m.id] == mine:
                            return item.path, m.id
                    with lock:
                        by_size.setdefault(item.file_size, []).append(item)
                return item, f.bins
            except ValueError as e:
                return e

        shown = time.monotonic()
        with ThreadPoolExecutor(3, "import") as pool:
            for i, r in enumerate(pool.map(look, found)):
                if isinstance(r, str):
                    self.already += 1
                    self.ids.append(r)
                elif isinstance(r, ValueError):
                    self.errors.append(str(r))
                elif isinstance(r, tuple) and isinstance(r[0], str):
                    self.copies.append(r[0])
                    self.ids.append(r[1])
                elif r is not None:
                    ready.append(r)
                    self.ids.append(r[0].id)
                job.report((i + 1) / len(found), os.path.basename(found[i].path))
                if ready and time.monotonic() - shown > 0.5:
                    self._batch.emit(ready)
                    ready, shown = [], time.monotonic()
        if ready:
            self._batch.emit(ready)
        job.check()

    def _add(self, batch: list) -> None:
        if self.session.project.id == self.project_id:  # another project may have been opened meanwhile
            self.session.apply("Import media", lambda p: add_to_project(p, batch, self.bin_id), merge=self._merge)

    def finish(self, _result=None) -> None:
        self.session.end_merge()
        if self.session.project.id != self.project_id:
            return
        have = {m.id for m in self.session.project.media}
        ids = list(OrderedDict.fromkeys(i for i in self.ids if i in have))
        new = len(ids) - len([i for i in ids if any(m.id == i for m in self.media)])
        if ids:
            self.session.set_media_selection(ids)
        said = []
        if new:
            said.append(f"Imported {new} item{'s' * (new != 1)}")
        if self.already:
            said.append(f"{self.already} already in the library")
        if said:
            self.session.status.emit(", ".join(said))
        if self.copies:
            n = len(self.copies)
            self.services.notify(
                f"{os.path.basename(self.copies[0])} is a copy of a clip that is already in the library, so it was left out." if n == 1
                else f"{n} files are copies of clips that are already in the library, so they were left out.",
                "info", "Import anyway",
                lambda: import_files(self.session, self.services, self.copies, self.bin_id, allow_copies=True))
        if self.errors:
            n = len(self.errors)
            if n == 1:
                self.services.notify(self.errors[0], "warn")
            else:
                self.services.notify(f"{n} files could not be imported.", "warn", "Show", lambda: show_errors(self.errors))
        elif not ids:
            self.services.notify("There was no media to import there.", "info")
        self.done.emit(ids)


def show_errors(errors: Sequence[str]) -> None:
    from PySide6.QtWidgets import QApplication, QMessageBox

    box = QMessageBox(QMessageBox.Warning, "Import media", f"{len(errors)} files could not be imported.", QMessageBox.Ok,
                      QApplication.activeWindow())
    box.setInformativeText("\n".join(errors[:12]) + (f"\nand {len(errors) - 12} more" if len(errors) > 12 else ""))
    box.setDetailedText("\n".join(errors) if len(errors) > 12 else "")
    box.open()


_running: set[Import] = set()


def import_files(session, services, paths, bin_id: str = "", done: Callable[[list[str]], None] | None = None,
                 allow_copies: bool = False) -> Import:
    """Probe ``paths`` (files and folders) in the background and add them to the project.

    ``done(ids)`` is called on the UI thread with the media ids, so a drop on the timeline can place them.
    Files already in the library are not added twice, and their ids are given all the same.
    """
    run = Import(session, services, paths, bin_id, allow_copies)
    if done:
        run.done.connect(done)
    _running.add(run)  # held until it ends

    def end(_r=None):
        run.finish()
        _running.discard(run)

    def failed(message: str) -> None:
        services.notify(f"The import stopped: {message}", "error")
        end()

    n = len(run.paths)
    job = services.jobs.run(f"Importing {os.path.basename(run.paths[0])}" if n == 1 else f"Importing {n} items", run.work, end, failed)
    job.cancelled_.connect(end)
    return run


def dropped_files(mime: QMimeData) -> list[str]:
    """The local files and folders in a drag from the desktop."""
    return [u.toLocalFile() for u in mime.urls() if u.isLocalFile()] if mime.hasUrls() else []
