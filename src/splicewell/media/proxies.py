"""Small stand-in files that are quick to decode, with the same picture at the same time as the original.

They are Motion JPEG in a MOV file. Measured at 1080p on this decoder, processor time for each frame:
MJPEG 4.2 ms, H.264 all-intra 6.9, DNxHR LB 8.3, ProRes Proxy 11.8. MJPEG is also the quickest to
write and the smallest. It has 8 bits, which is enough to cut with; exports read the originals.

The picture goes through the normal converter first, so turned, wide-pixel and HDR sources come
out upright, square and in Rec.709. Sound is not copied, the mixer always reads the original.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PySide6.QtCore import QObject, Signal

from ..model.types import MediaItem, Project
from .cache import cache_dir
from .convert import Converter
from .reader import FOREVER, SequenceReader, VideoReader

log = logging.getLogger(__name__)
SCALES = {"Half size": Fraction(1, 2), "Quarter size": Fraction(1, 4)}


class ProxyCancelled(Exception):
    pass


def can_proxy(item: MediaItem) -> bool:
    """Stills need none, and Motion JPEG would lose transparency."""
    return item.kind in ("video", "sequence") and item.video is not None and not item.video.has_alpha


def proxy_name(item: MediaItem, scale: Fraction) -> str:
    stem = re.sub(r"[^\w\- ]+", "_", os.path.splitext(item.name)[0]).strip()[:60] or "clip"
    return f"{stem} {item.id} {scale.denominator}.mov"


def make_proxy(item: MediaItem, out: str | Path, scale: Fraction = Fraction(1, 2), progress: Callable[[float], None] | None = None,
               cancelled: Callable[[], bool] | None = None) -> str:
    """Writes the proxy and returns its path. Nothing is left behind when it fails or is cancelled."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.stem}.partial{out.suffix}")
    w, h = (max(16, round(x * scale / 2) * 2) for x in (item.video.width, item.video.height))
    if item.kind == "sequence":
        reader = SequenceReader(item.path, item.video.fps)
        tb = 1 / item.video.fps
        end = item.duration
    else:
        reader = VideoReader(item.path)
        tb, end = reader.tb, None
    # Finer ticks than the source, so that a change of picture falls at the same instant for the reader,
    # which allows each file one tick of rounding.
    tick = tb / 16 if tb > Fraction(1, 10**7) else tb
    try:
        with av.open(str(tmp), "w", format="mov") as c:
            v = c.add_stream("mjpeg", rate=item.video.fps, options={"qmin": "3", "qmax": "4"})
            cc = v.codec_context
            cc.width, cc.height, cc.pix_fmt, cc.color_range, cc.time_base = w, h, "yuvj420p", 2, tick
            t = Fraction(0)
            last = -1
            convert = None
            while end is None or t < end:
                if cancelled and cancelled():
                    raise ProxyCancelled
                got = reader.fetch(t)
                if got is None:
                    break
                frame, look, start, stop = got
                convert = convert or Converter(*look)
                img = convert(frame, (w, h))
                if img.dtype == np.uint16:
                    img = (img >> 8).astype(np.uint8)
                # The same matrix and range that the reader assumes for Motion JPEG.
                f = av.VideoFrame.from_ndarray(np.ascontiguousarray(img), "rgba").reformat(
                    w, h, "yuvj420p", interpolation="AREA", dst_colorspace=5, dst_color_range=2)
                f.pts, f.time_base = max(last + 1, round((start - reader.eps) / tick) + 1 if start > 0 else 0), tick
                last = f.pts
                c.mux(v.encode(f))
                if progress and item.duration:
                    progress(min(1.0, float(stop / item.duration)) if stop < FOREVER else 1.0)
                if stop >= FOREVER:
                    break
                t = stop
            if last < 0:
                raise ValueError("no picture could be read")
            c.mux(v.encode(None))
        os.replace(tmp, out)
    finally:
        reader.close()
        tmp.unlink(missing_ok=True)
    return str(out)


def set_proxy(p: Project, media_id: str, path: str) -> Project:
    if not any(m.id == media_id and m.proxy_path != path for m in p.media):
        return p
    return replace(p, media=tuple(replace(m, proxy_path=path) if m.id == media_id else m for m in p.media))


class ProxyService(QObject):
    """Makes proxies one after another in the background and puts them into the project."""

    changed = Signal(str)  # media id: queued, further along or done
    finished = Signal(str, str, str)  # media id, path ("" when it failed), reason

    def __init__(self) -> None:
        super().__init__()
        self._cond = threading.Condition()
        self._jobs: OrderedDict[str, tuple[MediaItem, Fraction, str]] = OrderedDict()
        self._now = ""
        self._done = 0.0
        self._skip: set[str] = set()
        self._stop = False
        self._thread: threading.Thread | None = None
        self._session = None
        self._jobs_list = None  # the window's list of work in progress
        self._shown = None
        self._asked = 0
        self.changed.connect(self._show)
        self.finished.connect(self._store)

    def bind(self, session, jobs=None) -> None:
        """Finished proxies go into this session's project. ``jobs`` is a ``ui.jobs.JobManager`` to show progress in."""
        self._jobs_list = jobs
        if self._session is None:
            session.project_opened.connect(self.cancel)
        self._session = session

    def folder(self) -> Path:
        """The folder set in the project, else beside the saved project, or in the cache until it is saved."""
        own = self._session.project.settings.get("proxy.folder", "") if self._session else ""
        if own:
            return Path(own)
        path = self._session.path if self._session else ""
        return Path(path).with_name(f"{Path(path).stem} proxies") if path else cache_dir("proxies")

    def make(self, items: list[MediaItem], scale: Fraction = Fraction(1, 2)) -> int:
        """Queues what can have a proxy. Returns how many."""
        items = [m for m in items if can_proxy(m)]
        folder = self.folder()
        with self._cond:
            if self._stop:
                return 0
            for m in items:
                self._skip.discard(m.id)
                if m.id != self._now:
                    self._jobs[m.id] = (m, scale, str(folder / proxy_name(m, scale)))
            if self._thread is None and self._jobs:
                self._thread = threading.Thread(target=self._run, name="proxies", daemon=True)
                self._thread.start()
            self._cond.notify()
        for m in items:
            self.changed.emit(m.id)
        return len(items)

    def state(self, media_id: str) -> float | None:
        """0..1 while it is queued or being made, else None."""
        with self._cond:
            return self._done if media_id == self._now else 0.0 if media_id in self._jobs else None

    def pending(self) -> int:
        with self._cond:
            return len(self._jobs) + bool(self._now)

    def cancel(self, media_id: str = "") -> None:
        """One, or all of them when no id is given."""
        with self._cond:
            ids = [media_id] if media_id else [*self._jobs, self._now]
            for i in ids:
                self._jobs.pop(i, None)
                if i and i == self._now:
                    self._skip.add(i)
        for i in ids:
            if i:
                self.changed.emit(i)

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._jobs and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                mid, (item, scale, out) = self._jobs.popitem(last=False)
                self._now, self._done = mid, 0.0
            shown = 0.0

            def progress(x: float, mid=mid) -> None:
                nonlocal shown
                self._done = x
                if x - shown >= 0.01:
                    shown = x
                    self.changed.emit(mid)

            path = reason = ""
            try:
                path = make_proxy(item, out, scale, progress, lambda mid=mid: self._stop or mid in self._skip)
            except ProxyCancelled:
                reason = "cancelled"
            except (av.error.FFmpegError, OSError, ValueError) as e:
                log.warning("proxy for %s failed: %s", item.path, e)
                reason = f"No proxy could be made for {item.name} ({e})."
            with self._cond:
                self._now = ""
                self._skip.discard(mid)
                if self._stop:
                    return
            self.finished.emit(mid, path, reason)
            self.changed.emit(mid)

    def _show(self, _media_id: str) -> None:
        """One line for all the proxies being made, with one Cancel."""
        if self._jobs_list is None:
            return
        left = self.pending()
        if not left:
            if self._shown is not None:
                self._shown.finish()
            self._shown = None
            self._asked = 0
            return
        if self._shown is None:
            self._shown = self._jobs_list.add("Making proxies", cancel=self.cancel)
        self._asked = max(self._asked, left)
        self._shown.report((self._asked - left + self._done) / self._asked, f"{left} to go")

    def _store(self, media_id: str, path: str, reason: str) -> None:
        if self._session is None:
            return
        if path:
            self._session.apply("Make proxies", lambda p: set_proxy(p, media_id, path), merge="proxies")
            left = self.pending()
            self._session.status.emit(f"Proxy ready, {left} to go" if left else "Proxies are ready")
        elif reason != "cancelled":
            self._session.status.emit(reason)

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._jobs.clear()
            self._cond.notify_all()
        if self._thread:
            self._thread.join(5)
