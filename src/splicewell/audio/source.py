"""Random access to the sound in media files, decoded in pieces.

Sample 0 of a file is the moment its first picture is shown (or its first sound, when it has no
picture), the same zero the video reader uses. Start offsets, edit lists and encoder priming are
taken from the timestamps, so sound that starts late or early lands where the camera had it.

A file is never held whole. Pieces of about a second and a half are decoded when asked for, kept
in a cache with a size limit, and the piece after the one being read is decoded ahead in a thread.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from functools import lru_cache
from math import gcd
from pathlib import Path

import av
import numpy as np
from av.stream import Discard

from .filters import firwin, upfirdn

log = logging.getLogger(__name__)

PIECE = 1 << 16  # samples in one cached piece
WARM = 0.35  # seconds decoded and thrown away after a seek, so the decoder has settled
SKIP_AHEAD = 6.0  # decode on instead of seeking when the target is this close, in seconds
ATTACHED_PICTURE = 0x400
WRAP = 2.0**33 / 90000  # transport stream clocks start over after this many seconds
MOST_OPEN = 12  # files that keep their decoders. Systems let a program open a few hundred, some only 256
RETRY = 3.0  # seconds before a file that failed to open is tried again

_SCALE = {"u1": 128.0, "i2": 32768.0, "i4": 2147483648.0, "i8": 9223372036854775808.0}


def frame_samples(f: av.AudioFrame) -> np.ndarray:
    """An audio frame as float32 ``(n, channels)``."""
    a = f.to_ndarray()
    ch = len(f.layout.channels)
    a = a.T if f.format.is_planar else a.reshape(-1, ch)
    if a.dtype.kind != "f":
        scale = _SCALE[a.dtype.str[1:]]
        a = a.astype(np.float32 if a.dtype.itemsize < 4 else np.float64)
        a = (a - 128.0) / 128.0 if scale == 128.0 else a / scale
    return a.astype(np.float32, copy=False)


# ---------------------------------------------------------------- channels to stereo

_M = 0.5**0.5  # ITU-R BS.775: centre and surrounds at -3 dB, no low frequency channel
_MIX = {
    "FL": (1, 0), "FR": (0, 1), "FC": (_M, _M), "BL": (_M, 0), "BR": (0, _M), "SL": (_M, 0), "SR": (0, _M), "BC": (0.5, 0.5),
    "FLC": (1, 0), "FRC": (0, 1), "TFL": (_M, 0), "TFR": (0, _M), "TBL": (_M, 0), "TBR": (0, _M), "WL": (_M, 0), "WR": (0, _M),
    "DL": (1, 0), "DR": (0, 1), "TC": (0.5, 0.5), "TFC": (0.5, 0.5), "TBC": (0.5, 0.5), "LFE": (0, 0), "LFE2": (0, 0),
}  # fmt: skip
_BY_COUNT = {2: ("FL", "FR"), 3: ("FL", "FR", "LFE"), 4: ("FL", "FR", "BL", "BR"), 5: ("FL", "FR", "FC", "BL", "BR"),
             6: ("FL", "FR", "FC", "LFE", "BL", "BR"), 8: ("FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR")}


@lru_cache(maxsize=256)
def stereo_matrix(names: tuple[str, ...], channel_map: str = "auto") -> np.ndarray:
    """``(channels, 2)`` float32: multiply ``(n, channels)`` samples by it to get stereo."""
    n = len(names)
    m = np.zeros((n, 2), np.float32)
    if channel_map in ("left", "right") or channel_map.startswith("ch"):
        k = {"left": 0, "right": 1}.get(channel_map)
        k = int(channel_map[2:]) - 1 if k is None else k
        m[min(k, n - 1)] = 1
        return m
    if n == 1:
        m[0] = 1  # one channel plays at full level on both sides
        return m
    known = sum(c in _MIX for c in names)
    used = names if known == n else _BY_COUNT.get(n, ())
    if used:
        for i, c in enumerate(used):
            m[i] = _MIX[c]
    else:
        m[:] = 1 / np.sqrt(n)
    if channel_map == "swap":
        m = m[:, ::-1].copy()
    elif channel_map == "mono":
        m = np.repeat(m.mean(1, keepdims=True), 2, 1)
    return m


# ---------------------------------------------------------------- one open file


class _Reader:
    """Decodes one stream forwards from any point. Used by one thread at a time."""

    def __init__(self, path: str):
        self.c = av.open(Path(path))
        try:
            self.s = self.c.streams.audio[0]
            ctx = self.s.codec_context
            self.rate = ctx.sample_rate or 48000
            self.names = tuple(ch.name for ch in ctx.layout.channels)
            self.tb = self.s.time_base
            video = next((v for v in self.c.streams.video if not int(v.disposition) & ATTACHED_PICTURE), None)
            if video is not None:
                self.zero = float((video.start_time or 0) * video.time_base)
            else:
                self.zero = float((self.s.start_time or 0) * self.tb)
            for other in self.c.streams:
                if other is not self.s:
                    other.discard = Discard.all
            dur = float(self.s.duration * self.tb) if self.s.duration else (self.c.duration or 0) / av.time_base
            self.length = max(0, round(dur * self.rate))  # from the header, corrected when the end is reached
        except Exception:
            self.c.close()
            raise
        # Matroska and others keep times in whole milliseconds. Frames of a fixed size then
        # give the exact place back: snap to a grid of that size from the first full frame.
        self.wraps = self.tb == Fraction(1, 90000)
        self.coarse = float(self.tb) * self.rate > 1.5
        self.grid: tuple[int, int] | None = None
        self.pos = 0  # index of the next sample that ``frames`` gives
        self._it = None
        self._begin()
        if not self.names:
            self.c.close()
            raise ValueError("the sound stream is empty")

    def close(self) -> None:
        self.c.close()

    def _index(self, f: av.AudioFrame) -> int | None:
        if f.pts is None:
            return None
        t = float(f.pts * f.time_base) - self.zero
        if self.wraps:
            t = (t + WRAP / 2) % WRAP - WRAP / 2
        return round(t * self.rate)

    def _decode(self):
        while True:
            try:
                yield next(self._raw)
            except (StopIteration, av.error.EOFError):
                return
            except av.error.InvalidDataError:
                continue  # one damaged packet, go on with the next

    def _begin(self) -> None:
        """Start from the first sample of the file."""
        if self._it is not None:
            self.c.seek(self.s.start_time or 0, stream=self.s, backward=True)
        self._raw = self.c.decode(self.s)
        self._it = self._decode()
        first = next((f for f in self._it if f.samples), None)
        if first is not None and not self.names:  # transport streams tell the layout with the first frame
            self.names = tuple(ch.name for ch in first.layout.channels)
            self.rate = first.sample_rate
        self._held = [first] if first is not None else []
        self.pos = (self._index(first) or 0) if first is not None else 0
        if self.coarse and self.grid is None and first is not None:
            sizes, at = [first.samples], self.pos
            for f in self._it:
                self._held.append(f)
                sizes.append(f.samples)
                if len(sizes) >= 6:
                    break
            full = sizes[1:-1]
            if len(full) >= 3 and min(full) == max(full):
                self.grid = (at + sizes[0], full[0])

    def seek(self, target: int) -> None:
        """Move so that the next samples are at or before ``target``."""
        for back in (WARM, 5.0):
            t = target / self.rate - back
            if t < 1.0:
                break
            try:
                self.c.seek(int((t + self.zero) / float(self.tb)), stream=self.s, backward=True, any_frame=False)
            except av.error.FFmpegError:
                break
            self._raw = self.c.decode(self.s)
            self._it = self._decode()
            f = next((f for f in self._it if f.samples and f.pts is not None), None)
            if f is None:
                continue
            at = self._index(f)
            if self.grid:
                o, g = self.grid
                near = o + round((at - o) / g) * g
                if abs(near - at) <= max(2, self.rate * 0.002):
                    at = near
            if at <= target:
                self._held, self.pos = [f], at
                return
        self._begin()

    def frames(self):
        """Pairs (index of the first sample, samples), in order, with no overlap. Gaps in time stay gaps."""
        tol = self.rate * (0.03 if self.coarse else 0.008)
        while True:
            f = self._held.pop(0) if self._held else next(self._it, None)
            if f is None:
                return
            if not f.samples:
                continue
            x = frame_samples(f)
            if x.shape[1] != len(self.names):
                x = np.pad(x, ((0, 0), (0, max(0, len(self.names) - x.shape[1]))))[:, : len(self.names)]
            at = self._index(f)
            if at is not None and abs(at - self.pos) > tol:
                if at < self.pos:
                    x = x[self.pos - at :]
                else:
                    self.pos = at
            start = self.pos
            self.pos += len(x)
            if len(x):
                yield start, x


class SoundFile:
    """One file's sound as numbered pieces. Thread safe through its own lock."""

    def __init__(self, path: str):
        self.path = path
        self.lock = threading.Lock()
        r = _Reader(path)
        self.rate, self.names, self.length = r.rate, r.names, r.length
        self.start = r.pos  # may be before or after 0, see the module text
        self.end: int | None = None  # exact, once decoding reached it
        self._readers = [r]
        self.closed = False

    def close(self) -> None:
        with self.lock:
            self.closed = True
            self._rest()

    def rest(self) -> bool:
        """Let go of the file on disk until it is needed again. False when it is in use now."""
        if not self.lock.acquire(blocking=False):
            return False
        try:
            self._rest()
            return True
        finally:
            self.lock.release()

    def _rest(self) -> None:
        for r in self._readers:
            r.close()
        self._readers.clear()


    def decode(self, piece: int, keep: Callable[[int, np.ndarray], None]) -> np.ndarray:
        """Decode ``piece``. Whole pieces passed on the way are given to ``keep`` too."""
        ch = len(self.names)
        a, b = piece * PIECE, (piece + 1) * PIECE
        out = np.zeros((PIECE, ch), np.float32)
        if self.closed:  # replaced or relinked while this was asked for
            return out
        if b <= self.start or (self.end is not None and a >= self.end):
            return out
        near = [r for r in self._readers if 0 <= a - r.pos <= SKIP_AHEAD * self.rate or (r.pos == self.start and a <= r.pos < b)]
        if near:
            r = max(near, key=lambda r: r.pos)
        else:
            if len(self._readers) < 3:
                self._readers.append(_Reader(self.path))
            r = self._readers.pop()
            self._readers.insert(0, r)
            r.seek(a)
        cur, buf = r.pos // PIECE, None
        done = False
        for at, x in r.frames():
            while len(x):
                k = at // PIECE
                if k != cur or buf is None:
                    buf = out if k == piece else np.zeros((PIECE, ch), np.float32)
                    whole = at % PIECE == 0 or at <= self.start
                    cur = k
                i = at - k * PIECE
                m = min(len(x), PIECE - i)
                buf[i : i + m] = x[:m]
                x, at = x[m:], at + m
                if i + m == PIECE and k < piece and whole:
                    keep(k, buf)
                if at >= b:
                    if len(x):  # the rest of this frame belongs to the next piece
                        r.pos = at
                        r._held.insert(0, _Rest(x, at))
                    done = True
                    break
            if done:
                break
        else:
            self.end = max(self.end or 0, r.pos)
        return out


class _Rest:
    """The unused end of a decoded frame, put back in front of the reader."""

    def __init__(self, x: np.ndarray, at: int):
        self.x, self.at, self.samples, self.pts = x, at, len(x), None


_plain = frame_samples


def frame_samples(f) -> np.ndarray:  # noqa: F811
    return f.x if isinstance(f, _Rest) else _plain(f)


# ---------------------------------------------------------------- rate conversion


@lru_cache(maxsize=64)
def _filter(up: int, down: int) -> tuple[np.ndarray, int]:
    """Low-pass for a rational rate change. Its delay is a whole number of output samples."""
    wide = max(up, down)
    delay = int(np.ceil(40 * wide / down))  # in output samples
    half = delay * down
    h = firwin(2 * half + 1, 0.94 / wide, window=("kaiser", 9.0)) * up
    return h.astype(np.float64), delay


def convert_rate(read: Callable[[int, int], np.ndarray], src_rate: int, rate: int, start: int, n: int) -> np.ndarray:
    """``n`` samples at ``rate`` from ``start``, where ``read`` gives samples at ``src_rate``.

    Sample ``m`` is always the source at exactly ``m / rate`` seconds, whatever the request.
    """
    if src_rate == rate:
        return read(start, n)
    g = gcd(src_rate, rate)
    up, down = rate // g, src_rate // g
    h, delay = _filter(up, down)
    q = (start - delay) // up
    first = q * down  # source index, so the output's phase is always the same
    skip = start + delay - q * up
    count = skip + n
    need = (count * down + up - 1) // up + 1
    x = read(first, need)
    return upfirdn(h, x, up, down, axis=0)[skip : skip + n].astype(np.float32, copy=False)


# ---------------------------------------------------------------- the shared cache


class AudioSource:
    """Decoded sound for every open file. Thread safe, shared by playback, export and analysis."""

    def __init__(self, cache_bytes: int = 384 * 1024 * 1024):
        self._lock = threading.Lock()
        self._files: dict[str, SoundFile] = {}
        self._used: OrderedDict[str, None] = OrderedDict()  # files that were decoded from, the latest last
        self._broken: dict[str, float] = {}
        self._cache: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()
        self._bytes, self._limit = 0, cache_bytes
        self._busy: set[tuple[str, int]] = set()
        self._pool = ThreadPoolExecutor(2, "audio-decode")

    def file(self, path: str) -> SoundFile | None:
        """The open file, or None when it is missing or holds no sound."""
        with self._lock:
            f = self._files.get(path)
            if f is not None:
                return f
            if time.monotonic() - self._broken.get(path, -1e9) < RETRY:
                return None
        try:
            f = SoundFile(path)
        except (av.error.FFmpegError, OSError, IndexError, ValueError) as e:
            log.warning("no sound from %s: %s", path, e)
            with self._lock:
                self._broken[path] = time.monotonic()
            return None
        with self._lock:
            other = self._files.setdefault(path, f)
        if other is not f:
            f.close()
        else:
            self._touch(f)
        return other

    def _touch(self, f: SoundFile) -> None:
        """``f`` was opened or decoded from. The files unused for longest let go of theirs."""
        with self._lock:
            self._used[f.path] = None
            self._used.move_to_end(f.path)
            old = [self._files[p] for p in list(self._used)[:-MOST_OPEN] if p in self._files]
        for g in old:
            if g.rest():
                with self._lock:
                    self._used.pop(g.path, None)

    def _put(self, f: SoundFile, k: int, x: np.ndarray) -> None:
        x.setflags(write=False)
        key = (f.path, k)
        with self._lock:
            if key in self._cache or self._files.get(f.path) is not f:  # or it was replaced meanwhile
                return
            self._cache[key] = x
            self._bytes += x.nbytes
            while self._bytes > self._limit and len(self._cache) > 2:
                self._bytes -= self._cache.popitem(last=False)[1].nbytes

    def _get(self, key: tuple[str, int]) -> np.ndarray | None:
        with self._lock:
            x = self._cache.get(key)
            if x is not None:
                self._cache.move_to_end(key)
            return x

    def piece(self, f: SoundFile, k: int) -> np.ndarray:
        key = (f.path, k)
        x = self._get(key)
        if x is None:
            made = False
            with f.lock:
                x = self._get(key)
                if x is None:
                    try:
                        x = f.decode(k, lambda i, b: self._put(f, i, b))
                    except (av.error.FFmpegError, OSError, IndexError, ValueError) as e:
                        log.warning("decoding %s failed: %s", f.path, e)
                        x = np.zeros((PIECE, len(f.names)), np.float32)
                    self._put(f, k, x)
                    made = True
            if made:
                self._touch(f)
        return x

    def _outside(self, f: SoundFile, k: int) -> bool:
        return (k + 1) * PIECE <= f.start or (f.end is not None and k * PIECE >= f.end)

    def read(self, path: str, start: int, n: int) -> np.ndarray:
        """``(n, channels)`` at the file's own rate. Silence outside the file."""
        f = self.file(path)
        if f is None:
            return np.zeros((n, 1), np.float32)
        a, b = start // PIECE, (start + n - 1) // PIECE
        if a == b and not self._outside(f, a):
            x = self.piece(f, a)[start - a * PIECE : start - a * PIECE + n]
        else:
            x = np.zeros((n, len(f.names)), np.float32)
            for k in range(a, b + 1):
                if self._outside(f, k):
                    continue
                p = k * PIECE
                lo, hi = max(start, p), min(start + n, p + PIECE)
                x[lo - start : hi - start] = self.piece(f, k)[lo - p : hi - p]
        self._ahead(f, b + 1)
        return x

    def _ahead(self, f: SoundFile, k: int) -> None:
        key = (f.path, k)
        if key in self._cache or key in self._busy or self._outside(f, k) or k * PIECE > f.length + PIECE:
            return
        with self._lock:
            if key in self._cache or key in self._busy:
                return
            self._busy.add(key)

        def work() -> None:
            try:
                self.piece(f, k)
            except Exception:
                log.exception("decoding ahead failed")
            finally:
                with self._lock:
                    self._busy.discard(key)

        try:
            self._pool.submit(work)
        except RuntimeError:  # closing
            self._busy.discard(key)

    def prefetch(self, path: str, t0: float, t1: float) -> None:
        """Decode seconds ``t0`` to ``t1`` of a file in the background."""

        def work() -> None:
            f = self.file(path)
            if f is not None:
                for k in range(int(t0 * f.rate) // PIECE, int(t1 * f.rate) // PIECE + 1):
                    self._ahead(f, k)

        try:
            self._pool.submit(work)
        except RuntimeError:
            pass

    def ready(self, path: str, t0: float, t1: float) -> bool:
        """True when those seconds can be read with no decoding."""
        with self._lock:
            f = self._files.get(path)
            if f is None:
                return path in self._broken
            return all(
                (path, k) in self._cache or self._outside(f, k)
                for k in range(int(t0 * f.rate) // PIECE, int(t1 * f.rate) // PIECE + 1)
            )

    def samples(self, path: str, rate: int) -> np.ndarray:
        """A whole file as stereo ``(n, 2)`` at ``rate``. For short files and tests only."""
        f = self.file(path)
        if f is None:
            return np.zeros((0, 2), np.float32)
        m = stereo_matrix(f.names)
        n = int(f.length * rate / f.rate)
        return convert_rate(lambda s, k: self.read(path, s, k) @ m, f.rate, rate, 0, n)

    def forget(self, path: str) -> None:
        """Drop a file that was replaced on disk or relinked."""
        with self._lock:
            f = self._files.pop(path, None)
            self._used.pop(path, None)
            self._broken.pop(path, None)
            for key in [k for k in self._cache if k[0] == path]:
                self._bytes -= self._cache.pop(key).nbytes
        if f is not None:
            f.close()

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
        with self._lock:
            files = list(self._files.values())
            self._files.clear()
            self._cache.clear()
            self._bytes = 0
        for f in files:
            f.close()
