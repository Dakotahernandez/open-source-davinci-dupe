"""Steadies a shaky shot.

Two steps. ``analyse`` measures how the camera moved between frames and gives a path, which is stored in
the effect's ``track`` param. Drawing then smooths that path and moves each frame by the difference, so
the amount of smoothing can be changed at any time with no new analysis.

A move is a turn and a scale (one complex number ``a``) followed by a shift (another, ``b``), about the
middle of the picture: ``z' = a z + b``, in picture widths. The path takes places in the first
frame to places in each later one.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Iterable
from fractions import Fraction
from functools import lru_cache

import numpy as np

from ..model.types import source_time
from ._lib import choice, fl, flag, luma
from .distort import warp
from .registry import ParamDef

SIZE = 384  # width that frames are measured at
_BLOCK = 64
_GRID = (5, 7)

Track = tuple[tuple[float, float, float, float, float], ...]  # (source seconds, shift x, shift y, turn, log scale)


# --- Measuring -----------------------------------------------------------------------------------


def _window(h: int, w: int) -> np.ndarray:
    return np.outer(np.hanning(h + 2)[1:-1], np.hanning(w + 2)[1:-1]).astype(np.float32)


def _shift_between(fa: np.ndarray, fb: np.ndarray, h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Phase correlation of stacks of transforms: how far b has moved from a (x, y), and how sure that is."""
    c = fb * np.conj(fa)
    c /= np.abs(c) + 1e-3 * np.abs(c).mean((-2, -1), keepdims=True) + 1e-9
    # Fine detail is mostly noise in small pictures, so it counts less.
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None]
    r = np.fft.irfft2(c * np.exp(-(fx * fx + fy * fy) / 0.045), s=(h, w))
    flat = r.reshape(*r.shape[:-2], -1)
    i = flat.argmax(-1)
    y, x = i // w, i % w

    def at(dy, dx):
        return np.take_along_axis(flat, (((y + dy) % h) * w + (x + dx) % w)[..., None], -1)[..., 0]

    top = at(0, 0)

    def part(lo, hi):  # the top of a bell curve through three values
        lo, mid, hi = (np.log(np.maximum(v, top * 1e-3) + 1e-12) for v in (lo, top, hi))
        d = lo - 2 * mid + hi
        return np.clip(np.where(d < -1e-9, 0.5 * (lo - hi) / np.where(d < -1e-9, d, -1), 0), -0.5, 0.5)

    sx, sy = x + part(at(0, -1), at(0, 1)), y + part(at(-1, 0), at(1, 0))
    spread = flat.std(-1) + 1e-9
    return np.where(sx > w / 2, sx - w, sx), np.where(sy > h / 2, sy - h, sy), top / spread


def _patches(img: np.ndarray, ys: np.ndarray, xs: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape
    r = np.arange(size)
    p = img[np.clip(ys[:, None, None] + r[None, :, None], 0, h - 1), np.clip(xs[:, None, None] + r[None, None, :], 0, w - 1)]
    return (p - p.mean((-2, -1), keepdims=True)) * _window(size, size)


def _fit(z: np.ndarray, v: np.ndarray, weight: np.ndarray) -> tuple[complex, complex]:
    """The move ``z -> a z + b`` that most blocks agree on. Blocks on moving people lose their say."""
    a, b, w = 1 + 0j, 0j, weight.copy()
    for step in range(12):
        t = w.sum()
        if t < 1e-6:
            return 1 + 0j, 0j
        mz, mv = (w * z).sum() / t, (w * v).sum() / t
        dz, dv = z - mz, v - mv
        a = (w * dv * np.conj(dz)).sum() / max((w * np.abs(dz) ** 2).sum(), 1e-12)
        if abs(abs(a) - 1) > 0.2:
            a = a / abs(a) if abs(a) > 1e-6 else 1 + 0j
        b = mv - a * mz
        miss = np.abs(v - a * z - b)
        k = max(0.0015, 1.5 * float(np.median(miss)) if step < 6 else 0.002)
        w = weight / (1 + (miss / k) ** 2) ** 2
    return complex(a), complex(b)


def small_grey(img: np.ndarray, size: int = SIZE) -> np.ndarray:
    """A small brightness picture for measuring."""
    g = luma(np.clip(img[..., :3], 0, 1)) * img[..., 3]
    f = max(1, g.shape[1] // size)
    if f > 1:
        h, w = g.shape[0] // f * f, g.shape[1] // f * f
        g = g[:h, :w].reshape(h // f, f, w // f, f).mean((1, 3))
    return g.astype(np.float32)


def motion_between(a: np.ndarray, b: np.ndarray) -> tuple[complex, complex]:
    """The move that takes grey picture ``a`` to ``b``, in widths about the middle."""
    h, w = a.shape
    if min(h, w) < 16 or a.shape != b.shape or max(a.std(), b.std()) < 1e-4:
        return 1 + 0j, 0j
    win = _window(h, w)
    dx, dy, sure = _shift_between(np.fft.rfft2((a - a.mean()) * win), np.fft.rfft2((b - b.mean()) * win), h, w)
    if sure < 5:  # nothing in common, such as a cut
        return 1 + 0j, 0j
    size = min(_BLOCK, h, w)
    gy, gx = np.meshgrid(np.linspace(0, h - size, _GRID[0]), np.linspace(0, w - size, _GRID[1]), indexing="ij")
    ys, xs = gy.ravel().round().astype(int), gx.ravel().round().astype(int)
    z = ((xs + size / 2 - w / 2) + 1j * (ys + size / 2 - h / 2)) / w
    pa = _patches(a, ys, xs, size)
    fa, texture = np.fft.rfft2(pa), pa.std((-2, -1))
    move_a, move_b = 1 + 0j, complex(dx, dy) / w
    for _ in range(3):  # look again where the last answer says each block went
        to = move_a * z + move_b
        ox, oy = np.round(to.real * w + w / 2 - size / 2).astype(int), np.round(to.imag * w + h / 2 - size / 2).astype(int)
        inside = (ox > -size / 4) & (oy > -size / 4) & (ox < w - size * 0.75) & (oy < h - size * 0.75)
        sx, sy, sure = _shift_between(fa, np.fft.rfft2(_patches(b, oy, ox, size)), size, size)
        v = ((ox + sx + size / 2 - w / 2) + 1j * (oy + sy + size / 2 - h / 2)) / w
        good = inside & (texture > 2e-3) & (np.hypot(sx, sy) < size * 0.4)
        weight = np.where(good, np.clip(sure - 4, 0, 12) * np.minimum(texture, 0.05), 0)
        if (weight > 0).sum() < 4:
            return move_a, move_b
        move_a, move_b = _fit(z, v, weight)
    return move_a, move_b


def analyse(frames: Iterable[tuple[float, np.ndarray | None]], progress: Callable[[int], None] | None = None,
            cancelled: Callable[[], bool] = lambda: False) -> Track:
    """The camera path through ``(source seconds, picture)`` pairs in order of time. Empty when cancelled."""
    out: list[tuple[float, float, float, float, float]] = []
    last, a, b, turn = None, 1 + 0j, 0j, 0.0
    for i, (t, img) in enumerate(frames):
        if cancelled():
            return ()
        if img is not None:
            g = small_grey(img)
            if last is not None:
                ma, mb = motion_between(last, g)
                a, b = ma * a, ma * b + mb
                turn += math.atan2(ma.imag, ma.real)
            last = g
        out.append((round(float(t), 6), round(b.real, 7), round(b.imag, 7), round(turn, 7), round(math.log(max(abs(a), 1e-6)), 7)))
        if progress:
            progress(i + 1)
    return tuple(out)


# --- Analysing a clip in the background ------------------------------------------------------------


def clip_times(project, timeline_id: str, clip_id: str) -> tuple[object, list[Fraction]] | None:
    """The clip's media item and the source times to measure, a little past both ends for its handles."""
    tl = project.timeline(timeline_id)
    found = tl.find_clip(clip_id) if tl else None
    item = project.media_item(found[1].media_id) if found and found[1].kind == "media" else None
    if item is None or item.video is None or item.kind == "image":
        return None
    clip = found[1]
    ends = [source_time(clip, f, tl.fps) for f in np.linspace(0, clip.duration, 17)]
    fps = Fraction(item.video.fps) or tl.fps
    lo, hi = max(min(ends) - 1, Fraction(0)), max(ends) + 1
    length = Fraction(getattr(item, "duration", 0) or 0)
    if length > 0:
        hi = min(hi, length)
    first, last = math.ceil(lo * fps), max(math.ceil(lo * fps), math.ceil(hi * fps) - 1)
    return item, [Fraction(n) / fps for n in range(first, last + 1)]


class Analysis:
    """Measures a clip in a thread of its own.

    ``on_progress(done, total)`` and ``on_done(track or None, message)`` are called from that thread, so a
    window must pass them on with a signal. ``cancel()`` stops it, and then on_done gets None and "".
    """

    def __init__(self, project, timeline_id: str, clip_id: str, source, on_progress=None, on_done=None):
        self._stop = threading.Event()
        self._args = (project, timeline_id, clip_id, source, on_progress, on_done)
        self.track: Track | None = None
        self.message = ""
        self.thread = threading.Thread(target=self._run, name="stabilise", daemon=True)

    def start(self) -> Analysis:
        self.thread.start()
        return self

    def cancel(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        project, timeline_id, clip_id, source, on_progress, on_done = self._args
        try:
            found = clip_times(project, timeline_id, clip_id)
            if found is None:
                self.message = "Only video clips can be stabilised."
            else:
                item, times = found
                size = (SIZE * 2, SIZE * 2)
                frames = ((float(t), source.picture(item.path, item.kind, t, size)) for t in times)
                track = analyse(frames, (lambda n: on_progress(n, len(times))) if on_progress else None, self._stop.is_set)
                if not self._stop.is_set():
                    self.track = track
        except Exception as e:  # a broken file must end in a message, not in a dead thread
            self.message = f"The clip could not be analysed: {e}"
        if on_done:
            on_done(self.track, self.message)


# --- Smoothing and drawing -------------------------------------------------------------------------


@lru_cache(32)
def corrections(track: Track, mode: str, smooth: float, strength: float, turn: bool, scale: bool, tall: float, auto_zoom: bool,
                limit: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(times, a, b, zoom): each frame of the result is read at ``a z / zoom + b``. ``tall`` is height over width."""
    m = np.array(track, float).reshape(-1, 5)
    t, n = m[:, 0], len(m)
    pa, pb = np.exp(m[:, 4] + 1j * m[:, 3]), m[:, 1] + 1j * m[:, 2]
    rows = np.stack([pa.real, pa.imag, pb.real, pb.imag, m[:, 3], m[:, 4]], 1)
    if mode == "lock" or n == 1:
        mean = np.repeat(rows.mean(0, keepdims=True), n, 0)
    else:
        s = max(smooth / max(float(np.median(np.diff(t))), 1e-6), 1e-3)
        r = min(int(3 * s) + 1, 20 * n)
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
        # Past its ends the path goes on turned about its last point, so a pan keeps its speed there.
        at = np.arange(-r, n + r)
        end = np.clip(at, 0, n - 1)
        fold = np.clip(2 * end - at, 0, n - 1)
        ext = np.where((np.abs(at - end) < n)[:, None], 2 * rows[end] - rows[fold], rows[end])
        mean = np.stack([np.convolve(ext[:, i], k / k.sum(), "valid") for i in range(6)], 1)
    # Where the average of the neighbouring frames puts this frame, whatever frame the path started from.
    ma = (mean[:, 0] + 1j * mean[:, 1]) / pa
    move = (mean[:, 2] + 1j * mean[:, 3] - ma * pb) * strength
    angle = (mean[:, 4] - rows[:, 4]) * strength * turn
    grow = (mean[:, 5] - rows[:, 5]) * strength * scale
    a = np.exp(-grow - 1j * angle)
    b = -a * move
    zoom = 1.0
    if auto_zoom and len(a):
        corners = np.array([0.5 + 0.5j * tall, 0.5 - 0.5j * tall, -0.5 + 0.5j * tall, -0.5 - 0.5j * tall])
        lo, hi = 1.0, max(limit, 1.0)
        for _ in range(18):
            mid = (lo + hi) / 2
            q = a[:, None] * corners / mid + b[:, None]
            if np.abs(q.real).max() <= 0.5 and np.abs(q.imag).max() <= 0.5 * tall:
                hi = mid
            else:
                lo = mid
        zoom = hi
    return t, a, b, zoom


def _uniforms(p, ctx):
    track = p["track"]
    if not track:
        return {"ar": 1.0, "ai": 0.0, "br": 0.0, "bi": 0.0}
    track = track if isinstance(track[0], tuple) else tuple(tuple(r) for r in track)
    t, a, b, zoom = corrections(track, p["mode"], float(p["smooth"]), p["strength"] / 100, bool(p["turn"]), bool(p["scale"]), round(ctx.height / ctx.width, 6),
                                p["borders"] == "zoom", p["limit"] / 100)
    zoom *= p["zoom"] / 100
    v = [float(np.interp(ctx.source_time, t, c)) for c in (a.real, a.imag, b.real, b.imag)]
    return {"ar": v[0] / zoom, "ai": v[1] / zoom, "br": v[2] * ctx.width, "bi": v[3] * ctx.width}


def _where(x, y, p, ctx):
    u = _uniforms(p, ctx)
    cx, cy = ctx.width / 2, ctx.height / 2
    dx, dy = x - cx, y - cy
    return cx + dx * u["ar"] - dy * u["ai"] + u["br"], cy + dx * u["ai"] + dy * u["ar"] + u["bi"]


warp("repair.stabilize", "Stabilise", (
    choice("mode", "Camera", "smooth", (("smooth", "Smooth movement"), ("lock", "Hold still, as on a tripod")), tip="Hold still suits shots that were meant not to move"),
    fl("smooth", "Smoothness", 0.8, 0.05, 5, 0.05, "s", tip="Shakes shorter than this go, and slower movement stays"), fl("strength", "Strength", 100, 0, 100, 1, "%"),
    flag("turn", "Steady turning", True), flag("scale", "Steady zooming", True),
    choice("borders", "Borders", "zoom", (("zoom", "Zoom in to hide them"), ("mirror", "Fill them by mirroring"), ("clear", "Leave them transparent")), "Framing"),
    fl("limit", "Most zoom allowed", 140, 100, 300, 1, "%", "Framing", "Very shaky shots may need more. Borders that still show are mirrored"),
    fl("zoom", "Extra zoom", 100, 50, 300, 1, "%", "Framing"),
    ParamDef("track", "Camera path", "data", (), animatable=False)),
    _where, "let d = q - n * 0.5; return n * 0.5 + vec2f(d.x * p.ar - d.y * p.ai + p.br, d.x * p.ai + d.y * p.ar + p.bi);", edge=None,
    edge_of=(lambda p: "clear" if p["borders"] == "clear" else "mirror", "select(2.0, 1.0, p.borders > 1.5)"), category="repair",
    uniforms=_uniforms, names=("ar", "ai", "br", "bi"),
    description="Takes the shake out of handheld shots. Analyse the clip once, then adjust",
    identity=lambda p: not p["track"], tags=("stabilizer", "shake", "handheld", "steady"))
