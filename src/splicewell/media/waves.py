"""Waveform peaks: the loudest and quietest sample in short steps, at several zoom levels."""

from __future__ import annotations

import io
import threading
import time
from collections import OrderedDict

import av
import numpy as np

from .cache import cache_file, file_stamp, prune, write_atomic
from .jobs import NewestFirst, ReadySignal
from .timing import audio_stream, time_zero

STEP = 128  # samples in one step of the finest level
FACTOR = 4  # each level is this much coarser than the one before


class Peaks:
    """Immutable, so it can be read on any thread. ``done`` is False while the file is still being read."""

    def __init__(self, base: np.ndarray, rate: float, done: bool = True):
        self.rate = rate  # finest steps for each second
        self.done = done
        self.levels = [base]  # each (n, 2) int16: min, max
        while len(self.levels[-1]) > 64:
            a = self.levels[-1]
            idx = np.arange(0, len(a), FACTOR)
            self.levels.append(np.stack([np.minimum.reduceat(a[:, 0], idx), np.maximum.reduceat(a[:, 1], idx)], 1))

    @property
    def duration(self) -> float:
        return len(self.levels[0]) / self.rate

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in self.levels)

    def slice(self, t0: float, t1: float, columns: int) -> np.ndarray:
        """Min and max of ``columns`` equal parts of ``t0..t1`` seconds, float32 ``(columns, 2)`` in -1..1.

        Silent outside the sound. ``t1`` before ``t0`` gives the parts in reverse, for clips played backwards.
        """
        if columns <= 0:
            return np.zeros((0, 2), np.float32)
        if t1 < t0:
            return self.slice(t1, t0, columns)[::-1]
        per = (t1 - t0) * self.rate / columns  # finest steps in each column
        level = 0
        while level + 1 < len(self.levels) and per >= 2 * FACTOR:
            per /= FACTOR
            level += 1
        a = self.levels[level]
        edges = (t0 + (t1 - t0) * np.arange(columns + 1) / columns) * (self.rate / FACTOR**level)
        i0 = np.floor(edges[:-1] + 1e-6).astype(np.int64)
        i1 = np.maximum(np.ceil(edges[1:] - 1e-6).astype(np.int64), i0 + 1)
        inside = (i1 > 0) & (i0 < len(a))
        out = np.zeros((columns, 2), np.float32)
        if not inside.any():
            return out
        i0, i1 = np.clip(i0[inside], 0, len(a)), np.clip(i1[inside], 0, len(a))
        lo = i0[0]
        part = np.concatenate([a[lo : i1[-1]], np.zeros((1, 2), np.int16)])  # so an end index is always valid
        idx = np.empty(2 * len(i0), np.int64)
        idx[0::2], idx[1::2] = i0 - lo, i1 - lo
        out[inside, 0] = np.minimum.reduceat(part[:, 0], idx)[::2]
        out[inside, 1] = np.maximum.reduceat(part[:, 1], idx)[::2]
        return out / 32767.0


def read_peaks(path: str, progress=None, cancelled=None) -> Peaks | None:
    """Decodes the first sound stream. ``progress`` gets growing Peaks for long files. None when there is no sound."""
    with av.open(path) as c:
        s = audio_stream(c)
        if s is None:
            return None
        zero = time_zero(c)
        for other in c.streams:
            if other is not s:
                other.discard = type(other.discard).all  # so the demuxer reads past them quickly
        rate = s.codec_context.sample_rate
        done: list[np.ndarray] = []
        rest = np.zeros(0, np.float32), np.zeros(0, np.float32)
        lead = None
        rs = av.AudioResampler("fltp")
        shown, wait = time.monotonic(), 0.4

        def add(x: np.ndarray, last: bool = False) -> None:
            nonlocal rest
            lo, hi = np.concatenate([rest[0], x.min(0)]), np.concatenate([rest[1], x.max(0)])
            n = len(lo) if last else len(lo) // STEP * STEP
            if n:
                idx = np.arange(0, n, STEP)
                pair = np.stack([np.minimum.reduceat(lo[:n], idx), np.maximum.reduceat(hi[:n], idx)], 1)
                done.append((np.clip(np.nan_to_num(pair), -1, 1) * 32767).astype(np.int16))
            rest = lo[n:], hi[n:]

        def frames():
            nonlocal lead
            try:
                for p in c.demux(s):
                    try:
                        got = s.codec_context.decode(p)
                    except av.error.InvalidDataError:
                        continue  # one damaged packet
                    for f in got:
                        if lead is None:
                            lead = round((f.pts * f.time_base - zero) * rate) if f.pts is not None else 0
                            if lead > 0:
                                yield np.zeros((1, lead), np.float32)
                        for r in rs.resample(f):
                            yield r.to_ndarray()
            except av.error.FFmpegError:
                pass  # keep what could be read
            for r in rs.resample(None):
                yield r.to_ndarray()

        skip = 0
        for x in frames():
            if cancelled and cancelled():
                return None
            if lead is not None and lead < 0 and skip < -lead:
                k = min(-lead - skip, x.shape[1])
                skip += k
                x = x[:, k:]
            if x.shape[1]:
                add(x)
            if progress and done and time.monotonic() - shown > wait:
                wait *= 1.5
                progress(Peaks(np.concatenate(done), rate / STEP, done=False))
                shown = time.monotonic()
        if len(rest[0]):
            add(np.zeros((1, 0), np.float32), last=True)
        return Peaks(np.concatenate(done) if done else np.zeros((0, 2), np.int16), rate / STEP)


class WaveService(ReadySignal):
    def __init__(self, workers: int = 2, memory: int = 256 * 1024 * 1024):
        super().__init__()
        self._mem_lock = threading.Lock()
        self._peaks: OrderedDict[str, Peaks] = OrderedDict()
        self._failed: set[str] = set()
        self._memory = memory
        self._pruned = False
        self.jobs = NewestFirst(self._work, workers, 2000, "waves")

    def get(self, path: str) -> Peaks | None:
        """The peaks, or None while they are made. A long file first gives a part, with ``done`` False."""
        with self._mem_lock:
            p = self._peaks.get(path)
            if p is not None:
                self._peaks.move_to_end(path)
                return p
            if path in self._failed:
                return None
        self.jobs.ask(path)
        return None

    def invalidate(self, path: str) -> None:
        self.jobs.forget(lambda k: k == path)
        with self._mem_lock:
            self._peaks.pop(path, None)
            self._failed.discard(path)

    def _keep(self, path: str, peaks: Peaks) -> None:
        with self._mem_lock:
            self._peaks[path] = peaks
            total = sum(p.nbytes for p in self._peaks.values())
            while total > self._memory and len(self._peaks) > 1:
                total -= self._peaks.popitem(last=False)[1].nbytes
        self.mark(path)

    def _work(self, keys: list) -> None:
        if not self._pruned:
            self._pruned = True
            prune("waves")
        for path in keys:
            peaks = None
            try:
                file = cache_file("waves", file_stamp(path), ".npz")
                if file.exists():
                    try:
                        with np.load(file) as z:
                            peaks = Peaks(z["base"], float(z["rate"]))
                    except (OSError, ValueError, KeyError):
                        peaks = None
                if peaks is None:
                    peaks = read_peaks(path, lambda p, path=path: self._keep(path, p), lambda: self.jobs.stopping)
                    if peaks is not None:
                        buf = io.BytesIO()
                        np.savez(buf, base=peaks.levels[0], rate=peaks.rate)
                        write_atomic(file, buf.getvalue())
            except (OSError, av.error.FFmpegError, ValueError):
                peaks = None
            if peaks is None:
                with self._mem_lock:
                    self._failed.add(path)
            else:
                self._keep(path, peaks)

    def close(self) -> None:
        self.jobs.close()
