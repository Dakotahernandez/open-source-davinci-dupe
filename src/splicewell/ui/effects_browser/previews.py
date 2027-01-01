"""Small live pictures of every effect, rendered on one background thread and kept."""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from PySide6.QtGui import QImage

from ...effects import registry
from ...effects.presets import split_id
from ...effects.registry import EffectDef, RenderContext
from . import samples

log = logging.getLogger(__name__)

W, H = 256, 144
FPS = 12
SECONDS = 2.0  # what a hover plays
FRAMES = round(SECONDS * FPS)
STILL_AT = 0.45  # share of a transition shown when nothing moves
MOVING = ("transition", "generator", "title")
_S_CURVE = ((0.0, 0.0), (0.25, 0.13), (0.75, 0.9), (1.0, 1.0))
# Effects that do nothing until a value is set get one that shows what they are for.
DEMO: dict[str, dict[str, Any]] = {
    "color.exposure": {"stops": 0.7},
    "color.gamma": {"gamma": 1.7},
    "color.cdl": {"saturation": 1.9},
    "distort.corner_pin": {"tl": (0.14, 0.06), "tr": (0.95, 0.18), "br": (0.84, 0.93), "bl": (0.05, 0.8)},
}


def animates(effect_id: str) -> bool:
    d = registry.get(split_id(effect_id)[0])
    return d is not None and d.category in MOVING and "sound" not in d.tags and d.id not in ("generator.solid", "generator.bars", "generator.chart")


def demo_params(d: EffectDef, img: np.ndarray, ctx: RenderContext) -> dict[str, Any] | None:
    """Params that make the effect visible, or None when nothing simple does."""
    p = d.defaults() | DEMO.get(d.id, {})
    if d.id in DEMO or not (d.identity and d.identity(p)):
        return p
    for q in d.params:
        if q.kind in ("float", "int"):
            tries: tuple = (q.default + (q.max - q.default) * 0.35, q.default + (q.min - q.default) * 0.35)
        elif q.kind == "curve":
            tries = (_S_CURVE,)
        elif q.kind == "color":
            tries = ((*(min(c * 1.25 + 0.1, 1.0) for c in q.default[:1]), *q.default[1:]),)
        elif q.kind == "wheel":
            tries = ((0.09, 0.0, -0.10, 0.0),)
        else:
            continue
        for v in tries:
            t = p | {q.id: v}
            try:
                if not d.identity(t) and np.abs(d.cpu(img, t, ctx)[..., :3] - img[..., :3]).mean() > 0.015:
                    return t
            except Exception:
                log.debug("no preview for %s with %s", d.id, q.id, exc_info=True)
    return None


def to_qimage(a: np.ndarray, back: np.ndarray | None = None) -> QImage:
    if back is None:
        back = samples.checks(a.shape[1], a.shape[0])
    rgb = a[..., :3] * a[..., 3:4] + back * (1 - a[..., 3:4])
    u8 = np.empty((*a.shape[:2], 4), np.uint8)
    u8[..., :3] = np.clip(np.nan_to_num(rgb) * 255 + 0.5, 0, 255)
    u8[..., 3] = 255
    return QImage(u8.data, a.shape[1], a.shape[0], a.shape[1] * 4, QImage.Format_RGBX8888).copy()


def _ctx(w, h, i: int = 0, n: int = FRAMES, scale: float | None = None, **kw) -> RenderContext:
    return RenderContext(w, h, scale or w / 1920, i, i, Fraction(FPS), n, **kw)


def _title_window(a: np.ndarray) -> tuple[int, int, int, int]:
    """The part of a big render to show: around what was drawn, never less than half the frame."""
    h, w = a.shape[:2]
    ys, xs = np.nonzero(a[..., 3] > 0.05)
    if not len(xs):
        return 0, 0, w, h
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    cw = max((x1 - x0) * 1.24, (y1 - y0) * 1.35 * w / h, w * 0.34)
    if cw >= w * 0.9:
        return 0, 0, w, h
    ch = cw * h / w
    x = min(max((x0 + x1) / 2 - cw / 2, 0), w - cw)
    y = min(max((y0 + y1) / 2 - ch / 2, 0), h - ch)
    return round(x), round(y), round(x + cw), round(y + ch)


def _scale(img: QImage) -> QImage:
    from PySide6.QtCore import Qt

    return img if (img.width(), img.height()) == (W, H) else img.scaled(W, H, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)


@dataclass(slots=True)
class _Scene:
    """Draws frame ``i`` of one effect's preview."""

    draw: Callable[[int], QImage]
    still: int


def scene(effect_id: str) -> _Scene | None:
    """How to draw a preview. None when the effect has no picture, as with sound."""
    kind, extra = split_id(effect_id)
    d = registry.get(kind)
    if d is None or d.cpu is None or d.category in ("audio", "audio_generator", "matte") or "sound" in d.tags:
        return None
    if d.category == "transition":
        a, b = samples.lake(W, H), samples.town(W, H)
        p = d.defaults() | extra

        def transition(i: int) -> QImage:
            t = min(max((i / (FRAMES - 1) - 0.12) / 0.76, 0.0), 1.0)
            ctx = _ctx(W, H, i, progress=t)
            return to_qimage(np.asarray(a if t <= 0 else b if t >= 1 else d.cpu(a, b, p, ctx), np.float32))

        return _Scene(transition, round(FRAMES * (0.32 if d.id == "transition.dip" else STILL_AT)))
    if d.category == "generator":
        p = d.defaults() | extra
        n = FRAMES if "start" not in p else round(p["start"] * FPS)
        back = samples.lake(W, H)[..., :3] * 0.6
        if d.id in ("generator.particles", "generator.starfield"):
            p["size"] *= 2.4  # specks this small would be lost
        return _Scene(lambda i: to_qimage(d.cpu(None, p, _ctx(W, H, i, n)), back), FRAMES // 2)
    if d.category == "title":
        p = d.defaults() | extra
        big_w, big_h = 640, 360
        back = samples.lake(big_w, big_h)[..., :3] * 0.5
        # Slow entries are hurried along so that a short hover shows the whole movement.
        for k, top in (("in_time", 0.9), ("out_time", 0.45)):
            if k in p:
                p[k] = min(p[k], top)
        if d.id == "title.crawl":
            p["speed"] = 900.0
        rest = round(FRAMES * 0.6)

        def raw(i: int) -> np.ndarray:
            return d.cpu(None, p, _ctx(big_w, big_h, i))

        x0, y0, x1, y1 = _title_window(raw(rest))

        def drawn(i: int) -> QImage:
            a = raw(i)
            return _scale(to_qimage(a[y0:y1, x0:x1], back[y0:y1, x0:x1]))

        return _Scene(drawn, rest)
    img = samples.green(W, H) if d.category == "key" else samples.lake(W, H)
    ctx = _ctx(W, H, 6, scale=W / 1000)  # sizes in pixels are shown larger than life, or a small blur would not show
    ctx.source_at = lambda k: np.roll(img, int(k) * 3, 1)
    p = demo_params(d, img, ctx)
    if p is None:
        return None
    p |= extra
    return _Scene(lambda _i: to_qimage(np.asarray(d.cpu(img, p, ctx), np.float32)), 0)


class _Worker(QRunnable):
    """Draws what is waiting, one after the other, the moving preview first."""

    def __init__(self, owner: Previews):
        super().__init__()
        self.owner = owner

    def run(self) -> None:
        o = self.owner
        try:
            while (job := o.next()) is not None:
                effect_id, moving = job
                try:
                    self.film(effect_id) if moving else self.still(effect_id)
                except RuntimeError:
                    raise
                except Exception:
                    log.warning("no preview for %s", effect_id, exc_info=True)
                    o.done.emit(effect_id, -2 if moving else -1, None)
        except RuntimeError:  # the window or the program closed while this ran
            log.debug("previews stopped", exc_info=True)

    def still(self, effect_id: str) -> None:
        s = scene(effect_id)
        self.owner.done.emit(effect_id, -1, s and s.draw(s.still))

    def film(self, effect_id: str) -> None:
        s = scene(effect_id)
        for i in range(FRAMES):
            if s is None or self.owner.closed or self.owner.hovered != effect_id:
                self.owner.done.emit(effect_id, -2, None)
                return
            self.owner.done.emit(effect_id, i, s.draw(i))


class Previews(QObject):
    """``still(id)`` gives a picture, or None and then ``ready(id)`` when it is made."""

    ready = Signal(str)
    done = Signal(str, int, object)  # from the worker: id, frame (-1 for the still, -2 stopped), QImage or None

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.pool = QThreadPool()
        self.pool.setMaxThreadCount(1)
        self.stills: dict[str, QImage | None] = {}
        self.films: OrderedDict[str, list[QImage]] = OrderedDict()
        self.hovered = ""
        self.closed = False
        self._lock = threading.Lock()
        self._waiting: dict[str, None] = {}  # stills to make, in the order asked for
        self._film = ""  # the moving preview to make next
        self._busy = False
        self._making = ""
        self.done.connect(self._arrived)

    # ---- asked for by the grid
    def still(self, effect_id: str) -> QImage | None:
        if effect_id not in self.stills and effect_id != self._making:
            with self._lock:
                self._waiting.setdefault(effect_id)
            self._wake()
        return self.stills.get(effect_id)

    def has_no_picture(self, effect_id: str) -> bool:
        return effect_id in self.stills and self.stills[effect_id] is None

    def forget_waiting(self) -> None:
        """The view moved on: only what is painted next is worth making."""
        with self._lock:
            self._waiting.clear()

    def hover(self, effect_id: str) -> None:
        """Start making the moving preview of what the pointer is on. "" stops."""
        self.hovered = effect_id
        if effect_id and effect_id not in self.films and animates(effect_id):
            self.films[effect_id] = []
            with self._lock:
                self._film = effect_id
            self._wake()

    def frame(self, effect_id: str, i: int) -> QImage | None:
        """Frame ``i`` of the moving preview, or the newest one there is while it is still being made."""
        film = self.films.get(effect_id)
        return film[min(i % FRAMES, len(film) - 1)] if film else None

    # ---- the worker's side
    def _wake(self) -> None:
        with self._lock:
            if self._busy or self.closed:
                return
            self._busy = True
        self.pool.start(_Worker(self))

    def next(self) -> tuple[str, bool] | None:
        with self._lock:
            if not self.closed and self._film:
                job, self._film = (self._film, True), ""
                return job
            if not self.closed and self._waiting:
                self._making = next(iter(self._waiting))
                del self._waiting[self._making]
                return self._making, False
            self._busy = False
            return None

    def _arrived(self, effect_id: str, i: int, img: QImage | None) -> None:
        if i == -1:
            self.stills[effect_id] = img
            self.ready.emit(effect_id)
        elif i == -2:
            self.films.pop(effect_id, None)
        else:
            self.films.setdefault(effect_id, []).append(img)
            if i == FRAMES - 1:
                while len(self.films) > 24:
                    self.films.popitem(last=False)

    def close(self) -> None:
        self.closed = True
        self.pool.waitForDone(3000)
