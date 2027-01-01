"""Where rebuildable files live: thumbnails, waveform peaks and proxies. Safe to delete at any time."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

LIMIT_BYTES = 4 * 1024**3


def cache_dir(*parts: str) -> Path:
    """A folder in the user's cache, made when needed. ``SPLICEWELL_CACHE`` moves the whole cache."""
    root = os.environ.get("SPLICEWELL_CACHE")
    if root:
        base = Path(root)
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "Splicewell" / "Cache"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches" / "Splicewell"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "splicewell"
    d = base.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def file_stamp(path: str) -> str:
    """Changes when the file does. Raises OSError when the file is not there."""
    st = os.stat(path)
    return f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}"


def cache_file(folder: str, key: str, suffix: str) -> Path:
    h = hashlib.sha1(key.encode()).hexdigest()
    return cache_dir(folder, h[:2]) / f"{h}{suffix}"


def write_atomic(path: Path, data: bytes) -> None:
    """Written beside and renamed, so a crash or a second copy of the app never sees half a file."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{os.urandom(3).hex()}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def prune(folder: str, limit: int = LIMIT_BYTES) -> int:
    """Removes the oldest files until the folder is under ``limit`` bytes. Returns how many went."""
    files = []
    for root, _dirs, names in os.walk(cache_dir(folder)):
        for n in names:
            p = os.path.join(root, n)
            try:
                st = os.stat(p)
            except OSError:
                continue
            files.append((max(st.st_atime, st.st_mtime), st.st_size, p))
    total, gone = sum(f[1] for f in files), 0
    for _t, size, p in sorted(files):
        if total <= limit:
            break
        try:
            os.remove(p)
        except OSError:
            continue
        total -= size
        gone += 1
    return gone
