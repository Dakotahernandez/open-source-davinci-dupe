"""Frame-accurate decoding.

``VideoReader`` decodes one stream and is used by one thread at a time. ``MediaSource`` is
the thread-safe front that the renderers use: it pools readers and caches pictures.

How exactness is kept: packets carry the time of every picture before anything is decoded, so
the reader knows which picture is on screen at ``t`` and checks that it returned that one.
"""

from __future__ import annotations

import logging
import os
import threading
import time as clock
from bisect import bisect_right, insort
from collections import OrderedDict, deque
from fractions import Fraction

import av
import numpy as np

from .convert import Converter, Orientation, frame_turns
from .sequence import kind_rate, sequence_files
from .tags import MARK, Reading, split
from .timing import start_of, video_stream

log = logging.getLogger(__name__)
FOREVER = Fraction(10**9)
REVERSE_BYTES = 160 * 1024 * 1024  # decoded pictures kept by a reader that is running backwards
FORWARD_BYTES = 40 * 1024 * 1024  # and forwards, for frames drawn side by side and small steps back
ERRORS = (av.error.FFmpegError, OSError, IndexError, ValueError)


def alpha_decoder(stream):
    """WebM keeps transparency in a side channel that only libvpx reads. None for all other streams."""
    name = stream.codec_context.name
    if name in ("vp8", "vp9", "libvpx", "libvpx-vp9") and stream.metadata.get("alpha_mode", stream.metadata.get("ALPHA_MODE")) == "1":
        ctx = av.CodecContext.create("libvpx-vp9" if "9" in name else "libvpx", "r")
        ctx.extradata = stream.codec_context.extradata
        if hasattr(ctx, "pkt_timebase"):  # PyAV 19 and newer
            ctx.pkt_timebase = stream.time_base
        return ctx
    return None


def open_container(path: str, hwaccel: str = ""):
    """Hardware decoding falls back to software by itself, both here and inside FFmpeg."""
    if hwaccel:
        try:
            from av.codec.hwaccel import HWAccel

            return av.open(path, hwaccel=HWAccel(device_type=hwaccel, allow_software_fallback=True))
        except Exception as e:  # no such device, driver or codec support
            log.info("hardware decoding with %s is not available for %s: %s", hwaccel, path, e)
    return av.open(path)


Look = tuple[Orientation, str, Reading]  # all that a Converter needs to know about a file


def look_of(frame: av.VideoFrame, stream, reading: Reading) -> Look:
    sar = stream.sample_aspect_ratio
    return Orientation(*frame_turns(frame), Fraction(sar) if sar else Fraction(1)), stream.codec_context.name, reading


class VideoReader:
    """Finds the picture on screen at a time. Keeps a few decoded pictures around the current place."""

    def __init__(self, path: str, hwaccel: str = "", threads: int = 0):
        self.path = path
        path, self.reading = split(path)
        self.container = open_container(path, hwaccel)
        s = video_stream(self.container)
        if s is None:
            self.container.close()
            raise ValueError("no picture in this file")
        self.stream = s
        for other in self.container.streams:
            if other is not s:
                other.discard = type(other.discard).all
        self.ctx = alpha_decoder(s) or s.codec_context
        self.ctx.thread_type = "AUTO"
        # More threads than this gain little and each holds a picture.
        self.ctx.thread_count = threads or min(8, os.cpu_count() or 1)
        self.tb = Fraction(s.time_base)
        self.start = start_of(s)
        self._start_pts = s.start_time or 0
        rate = s.average_rate or s.base_rate or Fraction(24)
        self.step = 1 / Fraction(rate)
        # Times are rounded to ticks in the file, so a frame may be marked up to a tick late.
        self.eps = self.tb if self.tb < self.step / 4 else self.step / 1000
        self._step_ticks = max(1, round(self.step / self.tb))
        self._seekable = True
        self._indexed = self.container.format.name.startswith("mov") and len(s.index_entries) > 0
        self._gop = Fraction(2)  # how far ahead it is worth decoding on rather than seeking, when there is no index
        # Passing over pictures that no other needs. Other decoders, AV1's for one, read the setting only once.
        self._skip_ok = self.ctx.name in ("h264", "hevc", "mpeg2video")
        self.used = 0.0
        self.look: Look | None = None
        self._buf: deque[tuple[Fraction, av.VideoFrame]] = deque()  # by time; the last one is look-ahead
        self._it = None
        self._eof = False
        self._head = False  # the first picture in _buf is the first of the file
        self._keep = self._normal = 3
        self._forward = 0  # requests in a row that moved ahead
        self._last = Fraction(-1)
        self._skip_to: int | None = None
        self._pts: list[int] = []  # packet times seen since the last seek, sorted
        self._lost: set[int] = set()  # pictures that do not come out even when decoded in full

    @property
    def weight(self) -> int:
        """About how many bytes the decoder holds: the pictures it refers back to and one for each thread."""
        fmt = self.ctx.pix_fmt or ""
        deep = 2 if any(d in fmt for d in ("10", "12", "16", "p010")) else 1
        chroma = 3 if "444" in fmt or "rgb" in fmt or "gbr" in fmt else 2 if "422" in fmt else 1.5
        return int(self.ctx.width * self.ctx.height * chroma * deep * (8 + self.ctx.thread_count))

    def close(self) -> None:
        self._buf.clear()
        self._it = None
        self.container.close()

    @property
    def held(self) -> int:
        """Bytes of the pictures waiting here."""
        return len(self._buf) * self._bytes_each() if self._buf else 0

    def let_go(self) -> None:
        """Drop the waiting pictures but keep the file open. The next picture needs a seek."""
        self._buf.clear()
        self._it = None
        self.ctx.flush_buffers()  # else the decoder keeps their memory for itself
        self._keep = self._normal

    # ---- packets to pictures
    def _packets(self, first):
        yield from first
        try:
            yield from self.container.demux(self.stream)
        except (av.error.FFmpegError, OSError) as e:
            log.info("%s ends early: %s", self.path, e)

    def _pictures(self, first: list, floor: int | None):
        last = None
        flushed = False
        for p in self._packets(first):
            pts = p.pts
            if pts is not None:
                insort(self._pts, pts)
                if len(self._pts) > 2048:
                    del self._pts[:1024]
            quick = self._skip_to is not None and pts is not None and pts + max(p.duration or 0, self._step_ticks) < self._skip_to
            mode = "NONREF" if quick else "DEFAULT"
            if self.ctx.skip_frame != mode:
                self.ctx.skip_frame = mode
            flushed = p.size == 0
            try:
                got = self.ctx.decode(p)
            except av.error.EOFError:
                break
            except av.error.FFmpegError:
                continue  # a damaged picture: the one before it stays on screen
            for f in got:
                pts = f.pts
                if pts is None:
                    pts = self._start_pts if last is None else last + self._step_ticks
                if floor is not None and pts < floor:
                    continue  # leans on pictures from before the place we jumped to
                last = pts
                yield Fraction(pts) * self.tb - self.start, f
        if not flushed:
            try:
                for f in self.ctx.decode(None):
                    if f.pts is not None and (floor is None or f.pts >= floor):
                        yield Fraction(f.pts) * self.tb - self.start, f
            except av.error.FFmpegError:
                pass

    def _pull(self) -> bool:
        item = next(self._it, None) if self._it is not None else None
        if item is None:
            self._eof = True
            return False
        if self._buf and item[0] <= self._buf[-1][0]:
            return True  # a repeated time: the first picture wins
        self._buf.append(item)
        if self._normal == 3:
            self._normal = max(4, min(9, FORWARD_BYTES // self._bytes_each()))
            self._keep = max(self._keep, self._normal)
        while len(self._buf) > self._keep:
            self._buf.popleft()
            self._head = False
        return True

    def _reopen(self) -> None:
        """For files that cannot seek, such as GIF."""
        self.container.close()
        self.container = av.open(split(self.path)[0])
        self.stream = video_stream(self.container)
        self.ctx = alpha_decoder(self.stream) or self.stream.codec_context
        self.ctx.thread_type = "AUTO"

    def _seek(self, t: Fraction, exact: bool = False) -> None:
        """Get ready to decode from the last key picture at or before ``t``."""
        target = int((t + self.start) / self.tb)
        self._buf.clear()
        self._it = None
        self._eof = False
        self._pts = []
        # Keep the two pictures before it too: a step back is common.
        self._skip_to = None if exact or not self._skip_ok else target - 2 * self._step_ticks
        pos = target
        first: list = []
        at_start = False
        for attempt in range(12):
            if attempt >= 10 or pos <= self._start_pts:
                at_start = True
                pos = self._start_pts
            try:
                if not self._seekable:
                    raise av.error.PermissionError(1, "not seekable")
                # A little before the start, so files whose first packet time is negative begin at the beginning.
                self.container.seek(pos - (self._step_ticks * 16 if at_start else 0), stream=self.stream)
                if self.ctx is not self.stream.codec_context:
                    self.ctx.flush_buffers()
            except (av.error.FFmpegError, OSError):
                self._seekable = False
                self._reopen()
                at_start = True
            first, key = self._to_key()
            if key is not None and key.pts is None and not at_start:
                self._seekable = False  # a bare stream with no times: only counting from the start is right
                continue
            if key is None:
                if at_start:
                    break
                pos = min(pos, target) - self._step_ticks * 25 * 4**attempt
                continue
            if at_start or key.pts is None or key.pts <= target:
                break
            pos = min(pos, key.dts if key.dts is not None else key.pts, key.pts) - 1
        key = first[-1] if first else None
        floor = key.pts if key is not None and key.is_keyframe and not at_start else None
        self._head = at_start
        self._it = self._pictures(first, floor)

    def _to_key(self):
        """Reads on to the next key packet. Returns the packets to decode and that packet, or None at the end."""
        early = []
        for i, p in enumerate(self.container.demux(self.stream)):
            if p.is_keyframe and p.size:
                return [p], p
            early.append(p)
            if i > 2000:
                break
        return early, None

    # ---- the way in
    def cost(self, t: Fraction) -> float:
        """Roughly how many pictures must be decoded to show ``t``. Used to pick a reader."""
        if not self._buf:
            return 40.0
        t = t + self.eps
        if self._buf[0][0] <= t < self._buf[-1][0]:
            return 0.0
        ahead = float((t - self._buf[-1][0]) / self.step)
        return ahead if 0 <= ahead and not self._must_seek(t) else 40.0

    def _must_seek(self, t: Fraction) -> bool:
        if not self._buf:
            return True
        if t < self._buf[0][0]:
            return not self._head
        pos = self._buf[-1][0]
        if t <= pos or self._eof:
            return False
        if self._indexed:
            ix = self.stream.index_entries
            i = ix.search_timestamp(int((t + self.start) / self.tb))
            return i >= 0 and ix[i].timestamp > (pos + self.start) / self.tb + self._step_ticks
        return t - pos > self._gop

    def locate(self, t: Fraction) -> tuple[av.VideoFrame, Fraction, Fraction] | None:
        """The picture on screen at ``t`` seconds and the times it covers. Past an end, the edge picture."""
        t = max(Fraction(t), Fraction(0)) + self.eps
        got = self._locate(t)
        due = bisect_right(self._pts, int((t + self.start) / self.tb)) - 1
        due = self._pts[due] if due >= 0 else None
        if got is not None and due is not None and due not in self._lost and got[1] < Fraction(due) * self.tb - self.start:
            # A later picture was due and did not come out: it was passed over as unneeded (uneven frame
            # lengths, or the last frame of the file) or it is damaged. Decode the stretch in full.
            self._seek(t, exact=True)
            again = self._advance(t)
            if again is not None and again[1] > got[1]:
                self._skip_ok = False
            else:
                self._lost.add(due)
            got = again or got
        return got

    def _locate(self, t: Fraction):
        if self._must_seek(t):
            back = self._buf[0][0] - t if self._buf else None
            self._forward = 0
            if back is not None and 0 < back < 3:
                self._keep = max(4, min(96, REVERSE_BYTES // self._bytes_each()))
                # Decode a stretch that ends here, so the next steps back are already waiting.
                lead = t - self.step * (self._keep - 3)
                old = self._buf[0][0]
                self._seek(max(lead, Fraction(0)))
                if self._buf and self._buf[0][0] > old:  # pragma: no cover - defensive
                    self._seek(t)
            else:
                self._keep = self._normal
                pos = self._buf[-1][0] if self._buf else None
                self._seek(t)
                if pos is not None and pos < t and self._pull() and self._buf[0][0] < pos:
                    self._gop = max(self._gop, (t - self._buf[0][0]) * 2)  # that seek only lost time
        else:
            self._forward = self._forward + 1 if t > self._last else 0
            if self._forward > 12 and self._keep > self._normal:
                self._keep = self._normal
                while len(self._buf) > self._keep and self._buf[1][0] <= t:
                    self._buf.popleft()
                    self._head = False
        self._last = t
        return self._advance(t)

    def _bytes_each(self) -> int:
        return sum(p.buffer_size for p in self._buf[-1][1].planes) or 1

    def _advance(self, t: Fraction):
        while not self._eof and (not self._buf or self._buf[-1][0] <= t):
            if not self._pull():
                break
        if not self._buf:
            return None
        i = bisect_right(self._buf, t, key=lambda x: x[0]) - 1
        if i < 0:
            i, begin = 0, Fraction(-1)  # before the first picture
        else:
            begin = self._buf[i][0]
        end = self._buf[i + 1][0] if i + 1 < len(self._buf) else FOREVER
        # The next picture in the file, which may be one that was passed over and so is not in the buffer.
        shown = round((self._buf[i][0] + self.start) / self.tb)
        k = bisect_right(self._pts, shown)
        if k < len(self._pts):
            end = min(end, Fraction(self._pts[k]) * self.tb - self.start)
        return self._buf[i][1], begin, end

    def frame_at(self, t: Fraction) -> av.VideoFrame | None:
        got = self.locate(t)
        return got[0] if got else None

    def fetch(self, t: Fraction):
        """(frame, how to show it, start, end), or None. ``how to show it`` is what ``Converter`` needs."""
        got = self.locate(t)
        if got is None:
            return None
        if self.look is None:
            self.look = look_of(got[0], self.stream, self.reading)
        return got[0], self.look, got[1], got[2]


class StillReader:
    """One picture, kept decoded while it is in use."""

    eps = Fraction(0)
    held = 0

    def __init__(self, path: str):
        self.path = path
        self.used = 0.0
        self._frame = None

    def cost(self, t) -> float:
        return 0.0

    def close(self) -> None:
        self._frame = None

    def fetch(self, t):
        if self._frame is None:
            self._frame, self._look = load_still(self.path)
        return self._frame, self._look, Fraction(-1), FOREVER


def load_still(path: str, reading: Reading | None = None) -> tuple[av.VideoFrame, Look]:
    path, own = split(path)
    with av.open(path) as c:
        s = c.streams.video[0]
        s.codec_context.thread_type = "SLICE"
        frame = next(iter(c.decode(s)), None)
        if frame is None:
            raise ValueError("no picture in this file")
        return frame, look_of(frame, s, reading or own)


class SequenceReader:
    """Numbered pictures. In a gap, the picture before it stays."""

    held = 0

    def __init__(self, path: str, rate: Fraction):
        self.path = path
        self.rate = rate
        self.eps = 1 / rate / 1000
        self.used = 0.0
        real, self.reading = split(path)
        self.first, self.last, self.files = sequence_files(real)
        self.numbers = sorted(self.files)

    def cost(self, t) -> float:
        return 1.0

    def close(self) -> None:
        pass

    def fetch(self, t):
        if not self.numbers:
            return None
        n = self.first + int((max(Fraction(t), Fraction(0)) + self.eps) * self.rate)
        i = max(0, bisect_right(self.numbers, n) - 1)
        have = self.numbers[i]
        frame, look = load_still(self.files[have], self.reading)
        a = Fraction(have - self.first) / self.rate if i else Fraction(-1)
        b = Fraction(self.numbers[i + 1] - self.first) / self.rate if i + 1 < len(self.numbers) else FOREVER
        return frame, look, a, b


class _Shelf:
    """Cached pictures of one file at one size, found by the stretch of time each covers."""

    __slots__ = ("starts", "items", "eps")

    def __init__(self, eps: Fraction):
        self.starts: list[Fraction] = []
        self.items: dict[Fraction, tuple[Fraction, np.ndarray]] = {}
        self.eps = eps

    def find(self, t: Fraction) -> tuple[Fraction, np.ndarray] | None:
        t = max(t, Fraction(0)) + self.eps
        i = bisect_right(self.starts, t) - 1
        if i >= 0:
            a = self.starts[i]
            end, img = self.items[a]
            if t < end:
                return a, img
        return None


class MediaSource:
    """Implements engine.cpu.FrameSource. Safe to call from any thread."""

    def __init__(self, cache_bytes: int = 512 * 1024 * 1024, max_open: int = 16, hwaccel: str = "", threads: int = 0):
        self._cond = threading.Condition()
        self._idle: dict[str, list] = {}
        self._open = 0
        self._max_open = max_open
        self._shelves: dict[tuple, _Shelf] = {}
        self._lru: OrderedDict[tuple, int] = OrderedDict()  # (shelf key, start) -> bytes
        self._bytes = 0
        self._limit = cache_bytes
        self._floats: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._bad: dict[str, float] = {}
        self._gen: dict[str, int] = {}  # bumped by forget, so a slow decode of an old file is not kept
        self._jobs: OrderedDict[tuple, deque] = OrderedDict()  # prefetch: shelf key -> times
        self._doing: dict[tuple, dict[Fraction, int]] = {}  # shelf key -> times being made, by any thread
        self._reading: dict[str, list[Fraction]] = {}  # path -> where its busy readers are
        self._converters: OrderedDict[tuple, list[Converter]] = OrderedDict()
        self._fetching: set[tuple] = set()
        self._threads: list[threading.Thread] = []
        self._closed = False
        self._decode_threads = threads  # 0 suits playback; less leaves room for it
        self.hwaccel = hwaccel  # "" | "cuda" | "d3d11va" | "videotoolbox" | "vaapi", for files opened from now on

    # ---- pictures
    def picture(self, path: str, kind: str, time: Fraction, max_size: tuple[int, int] | None = None) -> np.ndarray | None:
        """Straight float32 RGBA, read-only, no larger than needed to cover ``max_size``. None when it can't be read."""
        a = self.picture_u8(path, kind, time, max_size)
        if a is None:
            return None
        with self._cond:
            hit = self._floats.get(id(a))
            if hit is not None:
                self._floats.move_to_end(id(a))
                return hit[1]
        f = np.multiply(a, np.float32(1 / 65535 if a.dtype == np.uint16 else 1 / 255), dtype=np.float32)
        f.setflags(write=False)
        with self._cond:
            self._floats[id(a)] = (a, f)  # holds ``a`` too, so its id stays its own
            while len(self._floats) > 4:
                self._floats.popitem(last=False)
        return f

    def picture_u8(self, path: str, kind: str, time: Fraction, max_size: tuple[int, int] | None = None) -> np.ndarray | None:
        """Like ``picture`` with no float conversion: read-only uint8, or uint16 for sources deeper than 8 bits."""
        return self._get((path, kind, max_size), Fraction(time))

    def _get(self, key: tuple, time: Fraction) -> np.ndarray | None:
        with self._cond:
            while True:
                img = self._find(key, time)
                if img is not None:
                    return img
                # Another thread is on this very picture: waiting is quicker than decoding it twice.
                if not self._doing.get(key, {}).get(time) or not self._cond.wait(5):
                    break
            busy = self._doing.setdefault(key, {})
            busy[time] = busy.get(time, 0) + 1
        try:
            return self._decode(key, time)
        finally:
            with self._cond:
                busy[time] -= 1
                if not busy[time]:
                    del busy[time]
                if not busy and self._doing.get(key) is busy:
                    del self._doing[key]
                self._cond.notify_all()

    def cached(self, path: str, kind: str, time: Fraction, max_size: tuple[int, int] | None = None) -> bool:
        with self._cond:
            return self._find((path, kind, max_size), Fraction(time)) is not None

    def _find(self, key: tuple, time: Fraction) -> np.ndarray | None:
        shelf = self._shelves.get(key)
        got = shelf.find(time) if shelf else None
        if got is None:
            return None
        self._lru.move_to_end((key, got[0]))
        return got[1]

    def _decode(self, key: tuple, time: Fraction) -> np.ndarray | None:
        path, kind, max_size = key
        with self._cond:
            if self._closed or clock.monotonic() < self._bad.get(path, 0):
                return None
            gen = self._gen.get(path, 0)
        reader = None
        try:
            reader = self._take(path, kind, time)
            got = reader.fetch(time)
        except BaseException as e:
            if reader is not None:  # out of the count whatever went wrong, or others would wait for it
                with self._cond:
                    self._open -= 1
                    self._left(path, time)
                reader.close()
            if not isinstance(e, ERRORS):
                raise
            log.info("could not read %s: %s", path, e)
            with self._cond:
                self._bad[path] = clock.monotonic() + 2  # do not hammer a missing file at 60 frames a second
            return None
        # Give the reader back before the slow colour work, so the next picture can be decoded meanwhile.
        eps = reader.eps
        self._give(path, kind, reader, gen, time)
        if got is None:
            return None
        frame, look, a, b = got
        try:
            img = self._convert(key, look, frame)
        except ERRORS as e:
            log.info("could not convert %s: %s", path, e)
            return None
        img.setflags(write=False)
        with self._cond:
            if gen != self._gen.get(path, 0):
                return img
            shelf = self._shelves.setdefault(key, _Shelf(eps))
            if a in shelf.items:
                return shelf.items[a][1]
            shelf.items[a] = (b, img)
            insort(shelf.starts, a)
            self._lru[key, a] = img.nbytes
            self._bytes += img.nbytes
            while self._bytes > self._limit and len(self._lru) > 1:
                (k, start), size = self._lru.popitem(last=False)
                self._bytes -= size
                s = self._shelves[k]
                del s.items[start]
                s.starts.remove(start)
                if not s.starts:
                    del self._shelves[k]
        return img

    def _convert(self, key: tuple, look, frame: av.VideoFrame) -> np.ndarray:
        k = (key, look)
        with self._cond:
            pool = self._converters.get(k)
            c = pool.pop() if pool else None
        c = c or Converter(*look)
        img = c(frame, key[2])
        with self._cond:
            self._converters.setdefault(k, []).append(c)
            self._converters.move_to_end(k)
            while len(self._converters) > 24:
                self._converters.popitem(last=False)
        return img

    # ---- readers
    def _left(self, path: str, time: Fraction) -> None:
        at = self._reading[path]
        at.remove(time)
        if not at:
            del self._reading[path]
        self._cond.notify_all()

    def _take(self, path: str, kind: str, time: Fraction):
        """The idle reader nearest to ``time``, or a new one when all are far off and few are open."""
        doomed = []
        with self._cond:
            while True:
                pool = self._idle.get(path)
                best = min(pool, key=lambda r: r.cost(time)) if pool else None
                near = best is not None and best.cost(time) < 40
                # Frames drawn side by side want neighbouring pictures. One reader gives them all by decoding
                # once, so wait for the one that is close by instead of opening another that starts over.
                busy = self._reading.get(path, ())
                if near or kind == "image" or not any(-1 < time - t < 2 for t in busy) or not self._cond.wait(5):
                    break
            self._reading.setdefault(path, []).append(time)
            if best is not None and (near or len(pool) + len(busy) >= 3 or self._open >= self._max_open):
                pool.remove(best)
                return best
            self._open += 1
            while self._open > self._max_open:
                spare = [(r.used, p, r) for p, rs in self._idle.items() for r in rs]
                if not spare:
                    break
                _u, p, r = min(spare, key=lambda x: x[0])
                self._idle[p].remove(r)
                self._open -= 1
                doomed.append(r)
        for r in doomed:
            r.close()
        try:
            if kind == "image":
                return StillReader(path)
            if kind.startswith("sequence"):
                return SequenceReader(path, kind_rate(kind))
            return VideoReader(path, self.hwaccel, self._decode_threads)
        except BaseException:
            with self._cond:
                self._open -= 1
                self._left(path, time)
            raise

    def _give(self, path: str, kind: str, reader, gen: int, time: Fraction) -> None:
        reader.used = clock.monotonic()
        with self._cond:
            self._left(path, time)
            if not self._closed and gen == self._gen.get(path, 0) and self._open <= self._max_open:
                self._idle.setdefault(path, []).append(reader)
                doomed = self._too_heavy(reader)
                self._thin()
            else:
                self._open -= 1
                doomed = [reader]
        for r in doomed:
            r.close()

    def _too_heavy(self, keep) -> list:
        """Idle readers to close, oldest first, so that decoders of large pictures do not fill the memory."""
        idle = sorted(((r.used, p, r) for p, rs in self._idle.items() for r in rs if r is not keep), key=lambda x: x[0])
        total = getattr(keep, "weight", 0) + sum(getattr(r, "weight", 0) for _, _, r in idle)
        out = []
        for _, p, r in idle:
            if total <= max(self._limit, 256 * 1024 * 1024):
                break
            if w := getattr(r, "weight", 0):
                self._idle[p].remove(r)
                self._open -= 1
                total -= w
                out.append(r)
        return out

    def _thin(self) -> None:
        """Readers that ran backwards hold many pictures. Those unused for longest let go when it adds up."""
        rest = sorted((r for rs in self._idle.values() for r in rs if r.held), key=lambda r: r.used, reverse=True)
        total = 0
        for i, r in enumerate(rest):
            total += r.held
            if i and total > self._limit // 4:
                total -= r.held
                r.let_go()

    # ---- ahead of time
    def prefetch(self, path: str, kind: str, times, max_size: tuple[int, int] | None = None) -> None:
        """Decode these soon on other threads, in the order given. A newer call for the same file and size replaces this one.

        An empty ``times`` cancels.
        """
        key = (path, kind, max_size)
        with self._cond:
            want = deque(t for t in map(Fraction, times) if self._find(key, t) is None)
            self._jobs.pop(key, None)
            if not want or self._closed:
                return
            self._jobs[key] = want
            if len(self._threads) < 3 and len(self._threads) < len(self._jobs) + len(self._fetching):
                t = threading.Thread(target=self._run, name="prefetch", daemon=True)
                self._threads.append(t)
                t.start()
            self._cond.notify_all()

    def _run(self) -> None:
        while True:
            with self._cond:
                while True:
                    if self._closed:
                        return
                    # One thread for each file and size: two would fight over its place in the file.
                    key = next((k for k in self._jobs if k not in self._fetching), None)
                    if key is not None:
                        break
                    self._cond.wait()
                times = self._jobs[key]
                time = times.popleft()
                if times:
                    self._jobs.move_to_end(key)  # take turns between layers
                else:
                    del self._jobs[key]
                if self._find(key, time) is not None:
                    continue
                self._fetching.add(key)
            try:
                self._get(key, time)
            except Exception:  # whoever needs the picture meets the same error, and this thread goes on
                log.exception("decoding ahead failed for %s", key[0])
            finally:
                with self._cond:
                    self._fetching.discard(key)
                    self._cond.notify_all()

    # ---- housekeeping
    def set_limit(self, cache_bytes: int) -> None:
        """Memory for decoded pictures. Takes effect with the next one."""
        self._limit = max(int(cache_bytes), 32 * 1024 * 1024)

    def generation(self, path: str) -> int:
        """Goes up each time ``forget`` is called for the file, for caches built on these pictures."""
        return self._gen.get(path, 0)

    def forget(self, path: str) -> None:
        """Drop everything held for a file that changed, moved or must be free to delete."""
        with self._cond:
            other = {p for p in (*self._idle, *self._gen, *(k[0] for k in self._shelves), *(k[0] for k in self._jobs)) if p.startswith(path + MARK)}
        for p in other:  # the same file, read with other colour tags
            self.forget(p)
        with self._cond:
            self._gen[path] = self._gen.get(path, 0) + 1
            self._bad.pop(path, None)
            readers = self._idle.pop(path, [])
            self._open -= len(readers)
            for k in [k for k in self._jobs if k[0] == path]:
                del self._jobs[k]
            for k in [k for k in self._shelves if k[0] == path]:
                for a in self._shelves.pop(k).starts:
                    self._bytes -= self._lru.pop((k, a))
            self._floats.clear()
        for r in readers:
            r.close()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._jobs.clear()
            readers = [r for pool in self._idle.values() for r in pool]
            self._idle.clear()
            self._shelves.clear()
            self._lru.clear()
            self._floats.clear()
            self._bytes = 0
            self._open -= len(readers)
            self._cond.notify_all()
        for t in self._threads:
            t.join(3)
        for r in readers:
            r.close()
