"""Small pictures of media for the library, the timeline and hover scrubbing.

``get`` never blocks: it answers from memory or queues the work and returns None. The
``ready`` signal then names the path, and the caller paints again and asks again. Asking on
every paint is what keeps a request alive, so scrolling past clips costs nothing.
"""

from __future__ import annotations

import threading
from bisect import bisect_left, insort
from collections import OrderedDict
from fractions import Fraction

import numpy as np
from PySide6.QtCore import QBuffer, QIODevice, Qt
from PySide6.QtGui import QImage

from .cache import cache_file, file_stamp, prune, write_atomic
from .jobs import NewestFirst, ReadySignal
from .reader import MediaSource
from .tags import MARK

HEIGHTS = (36, 54, 72, 108, 144, 216, 288, 432)
QUEUE_LIMIT = 400


def _bucket(height: int) -> int:
    return next((h for h in HEIGHTS if h >= height), HEIGHTS[-1])


def to_qimage(rgba: np.ndarray) -> QImage:
    """A deep copy of a uint8 RGBA array, in the format that paints fastest."""
    a = np.ascontiguousarray(rgba)
    h, w = a.shape[:2]
    img = QImage(a.data, w, h, w * 4, QImage.Format_RGBA8888)
    opaque = bool(a[..., 3].min() == 255)
    return img.convertToFormat(QImage.Format_RGB32 if opaque else QImage.Format_ARGB32_Premultiplied).copy()


class ThumbService(ReadySignal):
    def __init__(self, source: MediaSource | None = None, workers: int = 2, memory: int = 192 * 1024 * 1024):
        super().__init__()
        # Its own readers, so thumbnails never make playback lose its place in a file.
        self._source = source or MediaSource(cache_bytes=24 * 1024 * 1024, max_open=8, threads=2)
        self._memory = memory
        self._used = 0
        self._mem_lock = threading.Lock()
        self._images: OrderedDict[tuple, QImage] = OrderedDict()  # (path, time, height) -> picture
        self._scaled: OrderedDict[tuple, QImage] = OrderedDict()
        self._times: dict[tuple[str, int], list[Fraction]] = {}
        self._failed: set[tuple] = set()
        self._pruned = False
        self.jobs = NewestFirst(self._work, workers, QUEUE_LIMIT, "thumbs", group=lambda k: (k[0], k[3]), batch=8)

    def get(self, path: str, kind: str, time: Fraction, height: int) -> QImage | None:
        """The picture at ``time`` source seconds, exactly ``height`` pixels high, or None while it is made.

        ``path`` may come from ``tags.read_path``, and ``kind`` from ``sequence.reader_kind``.
        """
        t = Fraction(0) if kind == "image" else max(Fraction(time), Fraction(0))
        b = _bucket(height)
        key = (path, t, b)
        with self._mem_lock:
            img = self._images.get(key)
            if img is not None:
                self._images.move_to_end(key)
                return self._fit(key, img, height)
            if key in self._failed:
                return None
        self.jobs.ask((path, kind, t, b))
        return None

    def near(self, path: str, time: Fraction, height: int) -> QImage | None:
        """The closest picture already in memory, to show while the right one is made. Queues nothing."""
        b = _bucket(height)
        with self._mem_lock:
            times = self._times.get((path, b))
            if not times:
                return None
            i = bisect_left(times, time)
            t = min(times[max(0, i - 1) : i + 1], key=lambda x: abs(x - time))
            key = (path, t, b)
            return self._fit(key, self._images[key], height)

    def _fit(self, key: tuple, img: QImage, height: int) -> QImage:
        if img.height() == height:
            return img
        k = (*key, height)
        out = self._scaled.get(k)
        if out is None:
            out = img.scaledToHeight(max(1, height), Qt.SmoothTransformation)
            self._scaled[k] = out
            while len(self._scaled) > 600:
                self._scaled.popitem(last=False)
        return out

    def invalidate(self, path: str) -> None:
        """Forget a file that changed, was relinked or came back."""
        def mine(k: tuple) -> bool:
            return k[0] == path or k[0].startswith(path + MARK)

        self.jobs.forget(mine)
        with self._mem_lock:
            for key in [k for k in self._images if mine(k)]:
                self._drop(key)
            self._failed = {k for k in self._failed if not mine(k)}
        self._source.forget(path)

    def _drop(self, key: tuple) -> None:
        img = self._images.pop(key)
        self._used -= img.sizeInBytes()
        for k in [k for k in self._scaled if k[:3] == key]:
            del self._scaled[k]
        times = self._times[key[0], key[2]]
        del times[bisect_left(times, key[1])]
        if not times:
            del self._times[key[0], key[2]]

    def _keep(self, key: tuple, img: QImage) -> None:
        with self._mem_lock:
            if key in self._images:
                return
            self._images[key] = img
            insort(self._times.setdefault((key[0], key[2]), []), key[1])
            self._used += img.sizeInBytes()
            while self._used > self._memory and len(self._images) > 1:
                self._drop(next(iter(self._images)))

    def _work(self, keys: list) -> None:
        if not self._pruned:
            self._pruned = True
            prune("thumbs")
        for path, kind, t, h in sorted(keys, key=lambda k: k[2]):
            if self.jobs.stopping:
                return
            img = None
            try:
                real, _mark, reading = path.partition(MARK)
                name = f"{file_stamp(real)}|{reading}|{kind}|{t}|{h}"
                files = [cache_file("thumbs", name, s) for s in (".jpg", ".png")]
                hit = next((f for f in files if f.exists()), None)
                if hit:
                    img = QImage(str(hit))
                    img = img.convertToFormat(QImage.Format_ARGB32_Premultiplied if img.hasAlphaChannel() else QImage.Format_RGB32)
                if img is None or img.isNull():
                    arr = self._source.picture_u8(path, kind, t, (1, h))
                    if arr is not None:
                        if arr.dtype != np.uint8:
                            arr = (arr >> 8).astype(np.uint8)
                        img = to_qimage(arr)
                        self._save(img, files)
            except OSError:
                img = None
            if img is None or img.isNull():
                with self._mem_lock:
                    self._failed.add((path, t, h))
                continue
            self._keep((path, t, h), img)
            self.mark(path)

    def _save(self, img: QImage, files) -> None:
        alpha = img.hasAlphaChannel()
        buf = QBuffer()
        buf.open(QIODevice.WriteOnly)
        if img.save(buf, "PNG" if alpha else "JPEG", 60 if alpha else 88):
            write_atomic(files[1 if alpha else 0], bytes(buf.data()))

    def close(self) -> None:
        self.jobs.close()
        self._source.close()
