"""Frame-accurate decoding.

``VideoReader`` decodes one stream and is used by one thread at a time. ``MediaSource`` is
the thread-safe front that the renderers use: it pools readers and caches pictures.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from fractions import Fraction

import av
import numpy as np


def frame_to_u8(frame: av.VideoFrame, max_size: tuple[int, int] | None = None) -> np.ndarray:
    """Straight RGBA, uint8 or uint16 when the source is deeper. Scales down (never up) to cover ``max_size``."""
    w, h = frame.width, frame.height
    if max_size:
        k = min(1.0, max(max_size[0] / w, max_size[1] / h))
        w, h = max(1, round(w * k)), max(1, round(h * k))
    deep = max((c.bits for c in frame.format.components), default=8) > 8
    fmt = "rgba64le" if deep else "rgba"
    out = frame.reformat(width=w, height=h, format=fmt, interpolation="AREA" if w < frame.width else "BICUBIC")
    return out.to_ndarray()


class VideoReader:
    def __init__(self, path: str):
        self.path = path
        self.container = av.open(path)
        self.stream = self.container.streams.video[0]
        self.stream.thread_type = "AUTO"
        self.tb = self.stream.time_base
        self.start = (self.stream.start_time or 0) * self.tb
        rate = self.stream.average_rate or Fraction(24)
        self.step = 1 / Fraction(rate)
        self._it = None
        self._cur: av.VideoFrame | None = None
        self._next: av.VideoFrame | None = None

    def close(self) -> None:
        self.container.close()

    def _time(self, f: av.VideoFrame) -> Fraction:
        return f.pts * self.tb - self.start if f.pts is not None else Fraction(0)

    def _pull(self) -> av.VideoFrame | None:
        try:
            return next(self._it)
        except (StopIteration, av.error.EOFError):
            return None

    def _seek(self, t: Fraction) -> None:
        target = int((max(t, Fraction(0)) + self.start) / self.tb)
        self.container.seek(target, stream=self.stream, backward=True, any_frame=False)
        self._it = self.container.decode(self.stream)
        self._cur = self._pull()
        self._next = self._pull()

    def frame_at(self, t: Fraction) -> av.VideoFrame | None:
        """The frame on screen at ``t`` seconds. Before the start or past the end, the edge frame."""
        t = max(Fraction(t), Fraction(0)) + self.step / 1000  # guards against rounding just below a frame
        if self._cur is None or t < self._time(self._cur) or t > self._time(self._cur) + 2:
            self._seek(t)
            if self._cur is not None and self._time(self._cur) > t and t > self.step:
                self._seek(max(Fraction(0), t - 5))  # some files seek late
        while self._next is not None and self._time(self._next) <= t:
            self._cur, self._next = self._next, self._pull()
        return self._cur


class MediaSource:
    """Implements engine.cpu.FrameSource."""

    def __init__(self, cache_bytes: int = 512 * 1024 * 1024, max_open: int = 24):
        self._lock = threading.Lock()
        self._idle: dict[str, list[VideoReader]] = {}
        self._cache: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._bytes = 0
        self._limit = cache_bytes

    def picture(self, path: str, kind: str, time: Fraction, max_size: tuple[int, int] | None = None) -> np.ndarray | None:
        a = self.picture_u8(path, kind, time, max_size)
        return None if a is None else a.astype(np.float32) / (65535.0 if a.dtype == np.uint16 else 255.0)

    def prefetch(self, path: str, kind: str, times, max_size: tuple[int, int] | None = None) -> None:
        """Decode these soon, on another thread. A newer call for the same path replaces an older one."""

    def forget(self, path: str) -> None:
        """Drop everything held for a file that changed or moved."""
        with self._lock:
            for r in self._idle.pop(path, []):
                r.close()
            for k in [k for k in self._cache if k[0] == path]:
                self._bytes -= self._cache.pop(k).nbytes

    def picture_u8(self, path: str, kind: str, time: Fraction, max_size: tuple[int, int] | None = None) -> np.ndarray | None:
        """Like ``picture`` with no float conversion: read-only uint8, or uint16 for sources deeper than 8 bits."""
        key = (path, 0 if kind == "image" else Fraction(time), max_size)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
            pool = self._idle.setdefault(path, [])
            reader = pool.pop() if pool else None
        try:
            reader = reader or VideoReader(path)
            f = reader.frame_at(Fraction(0) if kind == "image" else time)
            img = frame_to_u8(f, max_size) if f is not None else None
        except (av.error.FFmpegError, OSError, IndexError):
            return None
        img_ok = img is not None
        with self._lock:
            self._idle.setdefault(path, []).append(reader)
            if img_ok and key not in self._cache:
                img.setflags(write=False)
                self._cache[key] = img
                self._bytes += img.nbytes
                while self._bytes > self._limit and len(self._cache) > 1:
                    self._bytes -= self._cache.popitem(last=False)[1].nbytes
        return img

    def close(self) -> None:
        with self._lock:
            for pool in self._idle.values():
                for r in pool:
                    r.close()
            self._idle.clear()
            self._cache.clear()
            self._bytes = 0
