"""Where the app keeps its files, and the settings that belong to the person rather than to a project.

Nothing here needs Qt, so any thread or tool may read it. Set ``SPLICEWELL_HOME`` to keep
settings, recovery files and caches in one folder of your choice (tests and portable copies do).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import APP_NAME

log = logging.getLogger(__name__)

# Every setting with its default. The default's type is the setting's type.
DEFAULTS: dict[str, Any] = {
    "general.show_welcome": True,  # show the welcome screen at start
    "autosave.on": True,
    "autosave.seconds": 3,  # after a change, so a crash costs at most that much work
    "autosave.backups": 20,  # earlier versions kept for each project
    "playback.volume": 100,  # percent, for listening only
    "playback.scrub_sound": True,
    "playback.idle_cache": True,  # draw the frames around the playhead while resting
    "playback.gpu_adapter": "",  # "" lets the app choose, "cpu" turns the graphics card off
    "playback.quality": "auto",  # "auto" "full" "half" "quarter"
    "playback.cache_mb": 1024,
    "playback.hardware_decoding": False,
    "timeline.snapping": True,
    "timeline.linked": True,  # picture and sound are selected together
    "timeline.follow": "page",  # "page" "smooth" "off": what the timeline does while playing
    "timeline.transition": "transition.dissolve",  # what Add transition uses
    "timeline.transition_seconds": 1.0,
    "audio.device": "",  # "" follows the system
    "appearance.ui_scale": 100,  # percent, read once at start
    "keys": {},  # command id -> shortcut text, only where it differs from the default
    "recent": [],  # project files, newest first
    "window.geometry": "",
    "window.layout": {},  # page id -> splitter sizes and tabs
    "window.page": "",
    "folders": {},  # purpose -> last folder used in a file dialog
    "palette.recent": [],
    "export.last": {},  # the export page as it was left
    "export.tell": True,  # a sound and a system note when the queue is through
    "grade.scopes": {},  # panes, their kinds and brightness on the grade page
    "effects.favourites": [],  # effect ids, and ids of ready-made looks
    "effects.recent": [],  # the last ones used, newest first
}
LIMITS = {
    "playback.volume": (0, 100),
    "autosave.seconds": (1, 3600), "autosave.backups": (1, 200), "playback.cache_mb": (128, 65536),
    "appearance.ui_scale": (75, 250), "timeline.transition_seconds": (0.04, 10.0),
}


def _dir(kind: str) -> Path:
    home = os.environ.get("SPLICEWELL_HOME")
    if home:
        return Path(home) / kind
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA" if kind == "cache" else "APPDATA")
        root = Path(base) if base else Path.home() / "AppData" / ("Local" if kind == "cache" else "Roaming")
        return root / APP_NAME / "Cache" if kind == "cache" else root / APP_NAME
    if sys.platform == "darwin":
        lib = Path.home() / "Library"
        return lib / "Caches" / APP_NAME if kind == "cache" else lib / "Application Support" / APP_NAME
    var, rel = {"cache": ("XDG_CACHE_HOME", ".cache"), "config": ("XDG_CONFIG_HOME", ".config"),
                "data": ("XDG_DATA_HOME", ".local/share")}[kind]
    base = os.environ.get(var)
    return (Path(base) if base else Path.home() / rel) / APP_NAME.lower()


def config_dir() -> Path:
    """Settings live here."""
    return _dir("config")


def data_dir() -> Path:
    """Things worth keeping: recovery files, backups, presets, the log."""
    return _dir("data")


def cache_dir() -> Path:
    """Things that can be made again: thumbnails, waveforms, proxies."""
    return Path(os.environ.get("SPLICEWELL_CACHE") or _dir("cache"))


def write_atomic(path: Path, data: bytes) -> None:
    """Write all of ``data`` or leave the old file as it was, even if the power goes."""
    path = Path(os.path.realpath(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name[:80]}.{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if path.exists():
            with contextlib.suppress(OSError):
                shutil.copymode(path, tmp)
        _replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
    if os.name == "posix":  # make the rename itself durable
        with contextlib.suppress(OSError):
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)


def _replace(src: Path, dst: Path) -> None:
    import time

    for wait in (0.02, 0.05, 0.1, 0.25, 0.5, None):
        try:
            os.replace(src, dst)
            return
        except PermissionError:  # Windows: a virus scanner or indexer has the file open for a moment
            if wait is None or os.name != "nt":
                raise
            time.sleep(wait)


class Settings:
    """``settings["autosave.seconds"]`` reads, ``settings.set(key, value)`` writes and saves."""

    def __init__(self, path: Path | None = None):
        self.path = path or config_dir() / "settings.json"
        self._values: dict[str, Any] = {}
        self._listeners: list[Callable[[str, Any], None]] = []
        self._stamp: tuple[int, int] | None = None  # the file as last read or written here
        self._load()

    def _file_stamp(self) -> tuple[int, int] | None:
        try:
            st = self.path.stat()
            return st.st_mtime_ns, st.st_size
        except OSError:
            return None

    def _load(self) -> None:
        self._stamp = self._file_stamp()
        try:
            raw = json.loads(self.path.read_text("utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("not an object")
        except FileNotFoundError:
            return
        except (OSError, ValueError) as e:
            log.warning("settings could not be read, using defaults: %s", e)
            with contextlib.suppress(OSError):
                os.replace(self.path, self.path.with_suffix(".damaged.json"))
            return
        self._values = {}
        for k, v in raw.items():
            if k in DEFAULTS:
                with contextlib.suppress(TypeError, ValueError):
                    self._values[k] = _coerce(k, v)
            else:
                self._values[k] = v  # written by a newer version: keep it

    def __getitem__(self, key: str) -> Any:
        v = self._values.get(key, DEFAULTS[key])
        return v.copy() if isinstance(v, (dict, list)) else v

    def set(self, key: str, value: Any) -> None:
        value = _coerce(key, value)
        if value == self[key]:
            return
        if self._file_stamp() != self._stamp:  # a second window changed something: keep that too
            self._load()
        if value == DEFAULTS[key]:
            self._values.pop(key, None)
        else:
            self._values[key] = value
        self.save()
        for fn in list(self._listeners):
            fn(key, value)

    def on_change(self, fn: Callable[[str, Any], None]) -> Callable[[], None]:
        """Call ``fn(key, value)`` after each change. Returns a function that stops it."""
        self._listeners.append(fn)
        return lambda: self._listeners.remove(fn) if fn in self._listeners else None

    def reset(self, prefix: str = "") -> None:
        """Back to defaults for every key that starts with ``prefix``."""
        for k in [k for k in self._values if k.startswith(prefix) and k in DEFAULTS]:
            self.set(k, DEFAULTS[k])

    def save(self) -> None:
        try:
            write_atomic(self.path, json.dumps(self._values, indent=1, ensure_ascii=False, sort_keys=True).encode())
            self._stamp = self._file_stamp()
        except OSError as e:
            log.warning("settings could not be saved: %s", e)

    # ---- small helpers used in several places
    def folder(self, purpose: str) -> str:
        """The folder last used for ``purpose`` ("open", "media", "export"), or the home folder."""
        f = self["folders"].get(purpose, "")
        return f if f and os.path.isdir(f) else str(Path.home())

    def remember_folder(self, purpose: str, path: str | os.PathLike) -> None:
        p = Path(path)
        self.set("folders", self["folders"] | {purpose: str(p if p.is_dir() else p.parent)})


def _coerce(key: str, value: Any) -> Any:
    d = DEFAULTS[key]
    if isinstance(d, bool):
        if not isinstance(value, bool):
            raise TypeError(f"{key} is on or off")
        return value
    if isinstance(d, int):
        value = int(value)
        lo, hi = LIMITS.get(key, (value, value))
        return min(max(value, lo), hi)
    if isinstance(d, str):
        if not isinstance(value, str):
            raise TypeError(f"{key} is text")
        return value
    if not isinstance(value, type(d)):
        raise TypeError(f"{key} has the wrong type")
    return value
