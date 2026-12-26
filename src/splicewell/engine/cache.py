"""Remembers finished frames by what is in them.

The key is a hash of the whole FramePlan, so nothing has to say when a frame goes stale: an edit
gives another plan and another key, and undoing it finds the old picture again.
"""

from __future__ import annotations

import hashlib
import struct
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import fields, is_dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from .cpu import Ready, Renderer
from .plan import FramePlan, LayerPlan, TransitionPlan

_FIELDS: dict[type, tuple[str, ...]] = {}
# Names and ids that do not change the picture, so a duplicated clip shares its frames.
_SKIP = {"clip_id", "media_id"}


def _feed(put, x: Any) -> None:
    t = type(x)
    if t is float or t is np.float64 or t is np.float32:
        put(b"f" + struct.pack("<d", x))
    elif t is str:
        b = x.encode("utf-8", "surrogatepass")
        put(b"s%d:" % len(b) + b)
    elif t is bool or x is None:
        put(b"T" if x else b"N" if x is None else b"F")
    elif t is int:
        put(b"i%d;" % x)
    elif t is Fraction:
        put(b"q%d/%d;" % (x.numerator, x.denominator))
    elif t is tuple or t is list:
        put(b"(%d:" % len(x))
        for v in x:
            _feed(put, v)
    elif t is dict:
        put(b"{%d:" % len(x))
        for k in sorted(x, key=str):
            _feed(put, k)
            _feed(put, x[k])
    elif isinstance(x, np.ndarray):
        put(b"a" + str((x.dtype.str, x.shape)).encode())
        put(np.ascontiguousarray(x).tobytes())
    elif is_dataclass(x):
        names = _FIELDS.get(t)
        if names is None:
            names = _FIELDS[t] = tuple(f.name for f in fields(t) if f.name not in _SKIP)
        put(b"d" + t.__name__.encode())
        for n in names:
            _feed(put, getattr(x, n))
    else:
        put(b"r" + repr(x).encode())


def plan_key(plan: FramePlan, *also: Any) -> bytes:
    """The same 16 bytes for the same picture, in every run of the app. ``also``: size, format and so on."""
    h = hashlib.blake2b(digest_size=16)
    _feed(h.update, plan)
    _feed(h.update, also)
    return h.digest()


def media_paths(plan: FramePlan) -> set[str]:
    out: set[str] = set()
    for item in plan.items:
        for l in (item.a, item.b) if isinstance(item, TransitionPlan) else (item,):
            if isinstance(l, LayerPlan):
                if l.source == "media":
                    out.add(l.path)
                elif l.group is not None:
                    out |= media_paths(l.group)
    return out


class CachedRenderer:
    """A renderer with a memory for its 8-bit frames, the ones the viewer asks for.

    Pictures it returns may be shared, so they are read-only. Frames with something missing, such as an
    offline file, are not kept. Everything else goes straight to the renderer inside.

    ``inner`` may be a function that makes the renderer. It then runs in a thread, since opening a graphics
    card can take a second, and the first picture waits for it.
    """

    def __init__(self, inner: Renderer | Callable[[], Renderer], limit: int = 256 * 1024 * 1024):
        self._ready = threading.Event()
        self._inner: Renderer | None = None
        self._failed: Exception | None = None
        self.limit = limit
        self.hits = self.misses = 0
        self._lock = threading.Lock()
        self._local = threading.local()
        self._kept: OrderedDict[bytes, np.ndarray] = OrderedDict()
        self._bytes = 0
        if hasattr(inner, "render"):
            self._inner = inner
            self._ready.set()
        else:
            threading.Thread(target=self._open, args=(inner,), name="open-renderer", daemon=True).start()

    def _open(self, make: Callable[[], Renderer]) -> None:
        try:
            self._inner = make()
        except Exception as e:
            self._failed = e
        finally:
            self._ready.set()

    @property
    def ready_inner(self) -> Renderer | None:
        """The renderer inside, or None while it is being made."""
        return self._inner

    @property
    def inner(self) -> Renderer:
        self._ready.wait()
        if self._inner is None:
            raise RuntimeError(f"Pictures cannot be drawn: {self._failed}") from self._failed
        return self._inner

    def __getattr__(self, name: str):
        if name.startswith("_"):  # not made yet, or a special method that the renderer has no say in
            raise AttributeError(name)
        if name.startswith("render"):
            self._local.kept = False
        return getattr(self.inner, name)

    @property
    def complete(self) -> bool:
        """As the renderers' own. A kept frame always is, since only complete ones are kept."""
        return getattr(self._local, "kept", False) or getattr(self.inner, "complete", True)

    def _key(self, plan: FramePlan, w: int, h: int, dither: bool, alpha: bool) -> bytes:
        # A file that changed on disk raises its generation in the source.
        generation = getattr(getattr(self.inner, "source", None), "generation", None)
        files = sorted((p, generation(p)) for p in media_paths(plan)) if generation else ()
        return plan_key(plan, w, h, dither, alpha, files)

    def render_u8(self, plan: FramePlan, width: int, height: int, dither: bool = False, alpha: bool = False) -> np.ndarray:
        key = self._key(plan, width, height, dither, alpha)
        with self._lock:
            hit = self._kept.get(key)
            if hit is not None:
                self._kept.move_to_end(key)
                self.hits += 1
                self._local.kept = True
                return hit
            self.misses += 1
            self._local.kept = False
        img = self.inner.render_u8(plan, width, height, dither=dither, alpha=alpha)
        if getattr(self.inner, "complete", True) and img.nbytes <= self.limit:
            img.setflags(write=False)
            with self._lock:
                old = self._kept.pop(key, None)
                self._bytes += img.nbytes - (old.nbytes if old is not None else 0)
                self._kept[key] = img
                while self._bytes > self.limit:
                    self._bytes -= self._kept.popitem(last=False)[1].nbytes
        return img

    def begin(self, plan: FramePlan, width: int, height: int, kind: str = "u8", **kw):
        if kind == "u8":
            with self._lock:
                hit = self._kept.get(self._key(plan, width, height, kw.get("dither", False), kw.get("alpha", False)))
            if hit is not None:
                self.hits += 1
                self._local.kept = True
                return Ready(hit)
        self._local.kept = False
        return self.inner.begin(plan, width, height, kind, **kw)

    def has(self, plan: FramePlan, width: int, height: int) -> bool:
        with self._lock:
            return self._key(plan, width, height, False, False) in self._kept

    def clear(self) -> None:
        with self._lock:
            self._kept.clear()
            self._bytes = 0

    @property
    def cache_stats(self) -> dict[str, int]:
        with self._lock:
            return {"hits": self.hits, "misses": self.misses, "frames": len(self._kept), "bytes": self._bytes, "limit": self.limit}

    def close(self) -> None:
        self.clear()
        self.inner.close()
