"""Autosave to a recovery folder, and finding work that a crash left behind.

Each running window has its own folder with a lock that the system lets go of when the process
ends, however it ends. A folder with a project in it and no holder of its lock is lost work.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .. import PROJECT_SUFFIX
from ..config import data_dir, write_atomic
from ..model.types import Project, new_id
from .store import Encoder, ProjectError, load

log = logging.getLogger(__name__)
FILE = "project" + PROJECT_SUFFIX


def recovery_root() -> Path:
    return data_dir() / "recovery"


class FolderLock:
    """Held by one owner at a time, on every system, and freed when the process dies."""

    def __init__(self, folder: Path):
        self.path = folder / "lock"
        self._f = None

    def take(self) -> bool:
        try:
            f = open(self.path, "a+b")  # noqa: SIM115 (held open on purpose)
        except OSError:
            return False
        try:
            if os.name == "nt":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            return False
        self._f = f
        return True

    def drop(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None


@dataclass(frozen=True, slots=True)
class Lost:
    """Work that can be brought back."""

    folder: Path
    name: str
    path: str  # the project file it belongs to, "" when it was never saved
    when: datetime


class RecoveryStore:
    """One window's recovery folder."""

    def __init__(self, root: Path | None = None):
        self.root = root or recovery_root()
        self.folder = self.root / new_id()
        self._lock: FolderLock | None = None
        self._encoder = Encoder()
        self._busy = threading.Lock()
        self._cleared = 0

    @property
    def generation(self) -> int:
        """Goes up with each ``clear``. Pass it to ``write`` so that a slow autosave which began
        before a save can not put back what the save made pointless."""
        return self._cleared

    def write(self, project: Project, path: str, generation: int | None = None) -> bool:
        """Keep a snapshot. Safe from any thread."""
        with self._busy:
            if generation is not None and generation != self._cleared:
                return False
            if self._lock is None:
                self.folder.mkdir(parents=True, exist_ok=True)
                lock = FolderLock(self.folder)
                lock.take()
                self._lock = lock
            base = Path(path).absolute().parent if path else None
            write_atomic(self.folder / FILE, self._encoder.encode(project, base))
            write_atomic(self.folder / "about.json", json.dumps(
                {"name": Path(path).stem if path else project.name, "path": path,
                 "when": datetime.now().isoformat(timespec="seconds"), "pid": os.getpid()}).encode())
            return True

    def clear(self) -> None:
        """The work is safe elsewhere, or the person chose to let it go."""
        with self._busy:
            self._cleared += 1
            for n in (FILE, "about.json"):
                with contextlib.suppress(OSError):
                    (self.folder / n).unlink(missing_ok=True)

    def close(self) -> None:
        self.clear()
        with self._busy:
            if self._lock:
                self._lock.drop()
                self._lock = None
                shutil.rmtree(self.folder, ignore_errors=True)

    # ---- other windows' leftovers
    def find_lost(self) -> list[Lost]:
        """Newest first. Folders of running windows are skipped, empty leftovers are swept away."""
        out = []
        try:
            folders = [f for f in self.root.iterdir() if f.is_dir() and f != self.folder]
        except OSError:
            return []
        for f in folders:
            lock = FolderLock(f)
            if not lock.take():
                continue
            try:
                about = json.loads((f / "about.json").read_text("utf-8"))
                if (f / FILE).is_file():
                    out.append(Lost(f, str(about["name"]), str(about["path"]), datetime.fromisoformat(about["when"])))
                    continue
            except (OSError, ValueError, KeyError):
                if (f / FILE).is_file():  # the note is gone but the work is not
                    out.append(Lost(f, "Untitled", "", datetime.fromtimestamp((f / FILE).stat().st_mtime)))
                    continue
            finally:
                lock.drop()
            shutil.rmtree(f, ignore_errors=True)
        return sorted(out, key=lambda x: x.when, reverse=True)

    @staticmethod
    def recover(lost: Lost) -> Project:
        return load(lost.folder / FILE, Path(lost.path).parent if lost.path else None)

    @staticmethod
    def discard(lost: Lost) -> None:
        lock = FolderLock(lost.folder)
        if lock.take():
            lock.drop()
            shutil.rmtree(lost.folder, ignore_errors=True)


__all__ = ["FILE", "FolderLock", "Lost", "ProjectError", "RecoveryStore", "recovery_root"]
