"""Reads still pictures for LUT images and mattes. Kept apart from media/ so grading has no other needs."""

from __future__ import annotations

import os
from collections import OrderedDict
from threading import Lock

import av
import numpy as np

_cache: OrderedDict[tuple, np.ndarray] = OrderedDict()
_lock = Lock()


def file_key(path: str) -> tuple | None:
    """Changes when the file changes, None when it is not there."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return path, st.st_mtime_ns, st.st_size


def load_image(path: str) -> np.ndarray | None:
    """The first picture in a file as float32 RGBA 0..1, or None when it can't be read. Do not write to it."""
    key = file_key(path)
    if key is None:
        return None
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    try:
        with av.open(path) as c:
            f = next(c.decode(video=0))
            deep = f.format.components[0].bits > 8
            a = f.to_ndarray(format="rgba64le" if deep else "rgba")
    except (av.FFmpegError, OSError, StopIteration, ValueError, IndexError):
        return None
    out = a.astype(np.float32) / (65535 if deep else 255)
    out.flags.writeable = False
    with _lock:
        _cache[key] = out
        while len(_cache) > 8:
            _cache.popitem(last=False)
    return out
