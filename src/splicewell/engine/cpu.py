"""The reference renderer, in numpy. Slow and plain on purpose: the GPU one is checked against it."""

from __future__ import annotations

import threading
from fractions import Fraction
from math import ceil, floor
from typing import Protocol

import numpy as np

from ..effects import registry
from ..effects.registry import RenderContext
from ..model.types import GRADE_INPUT
from .blend import BLENDS
from .geometry import (
    Placement,
    base_scale,
    bounds,
    decode_size,
    effect_scale,
    first_visible,
    is_opaque_cover,
    output_scale,
    place,
)
from .plan import FramePlan, FxPlan, LayerPlan, NodePlan, TransitionPlan
from .retime import Retimer, neighbours


class FrameSource(Protocol):
    def picture(self, path: str, kind: str, time, max_size: tuple[int, int] | None = None) -> np.ndarray | None:
        """Straight RGBA float32 at ``time`` seconds, no larger than needed for ``max_size``."""


class Renderer(Protocol):
    def render(self, plan: FramePlan, width: int, height: int) -> np.ndarray:
        """The finished frame as RGBA float32 ``(height, width, 4)``, straight alpha."""

    def render_u8(self, plan: FramePlan, width: int, height: int, dither: bool = False, alpha: bool = False) -> np.ndarray:
        """uint8 RGBA over black and opaque, or straight alpha with ``alpha``. The quick way to the viewer."""

    def render_u16(self, plan: FramePlan, width: int, height: int, alpha: bool = False) -> np.ndarray:
        """The same with 16 bits, for exports."""

    def begin(self, plan: FramePlan, width: int, height: int, kind: str = "u8", **kw):
        """Start a picture and return something with ``result()``. Two or three in flight keep a GPU busy."""


STRIP = 32  # rows worked on at a time: they stay in the processor's cache, several times quicker than whole pictures


def over(dst: np.ndarray, src: np.ndarray, blend: str = "normal") -> np.ndarray:
    """Composite straight-alpha ``src`` over ``dst``."""
    sa, da = src[..., 3:4], dst[..., 3:4]
    plain = blend == "normal" or blend not in BLENDS
    if plain and (sa == 1).all():
        return src
    s, d = src[..., :3], dst[..., :3]
    opaque = bool((da == 1).all())
    if not plain:
        f = BLENDS[blend](d, s)
        s = f if opaque else s * (1 - da) + f * da
    out = np.empty_like(dst)
    if opaque and plain:
        for y in range(0, len(dst), STRIP):
            a, b, o, top = sa[y : y + STRIP], dst[y : y + STRIP], out[y : y + STRIP], src[y : y + STRIP]
            if not a.any():
                o[...] = b
                continue
            np.subtract(top, b, out=o)
            o *= np.repeat(a.ravel(), 4).reshape(o.shape)  # four numbers a pixel, so that whole rows multiply at once
            o += b
            o[..., 3] = 1
        return out
    if opaque:
        out[..., :3] = d + (s - d) * sa
        out[..., 3] = 1
        return out
    out_a = sa + da * (1 - sa)
    out[..., :3] = np.where(out_a > 1e-6, (s * sa + d * da * (1 - sa)) / np.maximum(out_a, 1e-6), 0)
    out[..., 3:] = out_a
    return out


def adjust(below: np.ndarray, changed: np.ndarray, amount, blend: str = "normal") -> np.ndarray:
    """An adjustment layer: ``below`` turned into ``changed`` by ``amount`` (0..1, a number or a (H, W, 1) picture)."""
    if blend != "normal" and blend in BLENDS:
        changed = np.concatenate([BLENDS[blend](below[..., :3], changed[..., :3]), changed[..., 3:]], -1).astype(np.float32)
    if isinstance(amount, (int, float)) and amount >= 1:
        return changed
    aa, ba = below[..., 3:4] * (1 - amount), changed[..., 3:4] * amount
    alpha = aa + ba
    rgb = np.where(alpha > 1e-6, (below[..., :3] * aa + changed[..., :3] * ba) / np.maximum(alpha, 1e-6), 0)
    return np.concatenate([rgb, alpha], -1).astype(np.float32)


def _halve(pm: np.ndarray, axis: int) -> np.ndarray:
    """Average neighbouring pairs along ``axis``. An odd last pixel stands alone."""
    n = pm.shape[axis]
    if n < 2:
        return pm
    x = np.moveaxis(pm, axis, 0)
    out = (x[0 : n - 1 : 2] + x[1:n:2]) * np.float32(0.5)
    if n % 2:
        out = np.concatenate([out, x[-1:]], 0)
    return np.moveaxis(out, 0, axis)


def _taps(pos: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinear: (first index, second index, weight of the second), edges held."""
    x = np.clip(pos - 0.5, 0, n - 1)
    i = np.floor(x).astype(np.int32)
    return i, np.minimum(i + 1, n - 1), (x - i).astype(np.float32)


def _cubic(pos: np.ndarray, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Catmull-Rom: four (index, weight) pairs, edges held. Crisper than bilinear when enlarging or turning."""
    x = np.clip(pos, 0, n) - 0.5
    i = np.floor(x).astype(np.int32)
    f = (x - i).astype(np.float32)
    w = (f * (-0.5 + f * (1 - 0.5 * f)), 1 + f * f * (-2.5 + 1.5 * f), f * (0.5 + f * (2 - 1.5 * f)), f * f * (-0.5 + 0.5 * f))
    return [(np.clip(i + k - 1, 0, n - 1), w[k]) for k in range(4)]


def _averaged(positions: list[np.ndarray], n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """The mean of bilinear reads at each of ``positions``, as (index, weight) pairs."""
    k = np.float32(1 / len(positions))
    return [t for pos in positions for i, j, f in (_taps(pos, n),) for t in ((i, (1 - f) * k), (j, f * k))]


def _separable(img: np.ndarray, down: list, across: list) -> np.ndarray:
    """Weighted sums of rows, then of columns. In strips that stay in the processor's cache, with no big spare arrays."""
    h, w, sw = len(down[0][0]), len(across[0][0]), img.shape[1]
    out = np.empty((h, w, 4), np.float32)
    left, right = min(int(i.min()) for i, _ in across), max(int(i.max()) for i, _ in across) + 1
    img, across = img[:, left:right], [(i - left, np.repeat(f, 4)) for i, f in across]
    sw = right - left
    packed = np.dtype((np.void, 16))  # a whole pixel at once is much quicker to pick than four numbers
    got = np.empty((STRIP, w), packed)
    for r in range(0, h, STRIP):
        n = min(STRIP, h - r)
        lo = min(int(i[r : r + n].min()) for i, _ in down)
        hi = max(int(i[r : r + n].max()) for i, _ in down) + 1
        mix = np.zeros((n, hi - lo), np.float32)
        for i, f in down:
            np.add.at(mix, (np.arange(n), i[r : r + n] - lo), f[r : r + n])
        rows = (mix @ np.ascontiguousarray(img[lo:hi]).reshape(hi - lo, -1)).reshape(n, sw, 4)
        whole = rows.view(packed)[..., 0]
        dst, one = out[r : r + n].reshape(n, -1), got[:n]
        for k, (i, f) in enumerate(across):
            np.take(whole, i, axis=1, out=one, mode="clip")
            part = one.view(np.float32)
            if k:
                part *= f
                dst += part
            else:
                np.multiply(part, f, out=dst)
    return out


def _edge(pos: np.ndarray, lo: float, hi: float, soft_lo: float, soft_hi: float) -> np.ndarray:
    return np.clip((pos - lo) / soft_lo + 0.5, 0, 1) * np.clip((hi - pos) / soft_hi + 0.5, 0, 1)


def resample(img: np.ndarray, p: Placement, w: int, h: int) -> np.ndarray:
    """Straight-alpha ``img`` drawn at its place on a ``w`` x ``h`` transparent picture.

    Shrinking averages the source: halvings first, then two bilinear reads each way inside every
    output pixel. Enlarging and turning use a cubic. The GPU does the same steps.
    """
    sh, sw = img.shape[:2]
    x0, y0, x1, y1 = bounds(p)
    x0, y0 = max(0, floor(x0)), max(0, floor(y0))
    x1, y1 = min(w, ceil(x1)), min(h, ceil(y1))
    out = np.zeros((h, w, 4), np.float32)  # costs nothing until it is written to
    if x1 <= x0 or y1 <= y0:
        return out
    if p.is_copy:
        dx, dy = p.offset  # source = output + offset
        x0, y0, x1, y1 = max(x0, -dx), max(y0, -dy), min(x1, sw - dx), min(y1, sh - dy)
        if x1 <= x0 or y1 <= y0:
            return out
        piece = img[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        oh, ow = piece.shape[:2]
        out[y0 : y0 + oh, x0 : x0 + ow] = piece
        if not p.is_whole:
            ax = _edge(np.arange(x0, x0 + ow) + 0.5 + dx, p.rect[0], p.rect[2], p.soft[0], p.soft[2])
            ay = _edge(np.arange(y0, y0 + oh) + 0.5 + dy, p.rect[1], p.rect[3], p.soft[1], p.soft[3])
            out[y0 : y0 + oh, x0 : x0 + ow, 3] *= (ay[:, None] * ax[None, :]).astype(np.float32)
        return out
    pm = img
    solid = bool((img[..., 3] == 1).all())
    if not solid:
        pm = img.copy()
        pm[..., :3] *= img[..., 3:4]
    hx, hy = p.halvings
    for _ in range(hy):
        pm = _halve(pm, 0)
    for _ in range(hx):
        pm = _halve(pm, 1)
    kx, ky = 0.5**hx, 0.5**hy
    m = p.matrix
    offs = (-0.25, 0.25)  # of the two reads each way, in output pixels
    ox, oy = np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5
    if abs(m[0, 1]) < 1e-9 and abs(m[1, 0]) < 1e-9:  # not turned: rows and columns can be done apart
        ypos, xpos = (m[1, 1] * oy + m[1, 2]) * ky, (m[0, 0] * ox + m[0, 2]) * kx
        if p.is_cubic:
            down, across = _cubic(ypos, pm.shape[0]), _cubic(xpos, pm.shape[1])
        else:
            down = _averaged([m[1, 1] * (oy + o) * ky + m[1, 2] * ky for o in offs], pm.shape[0])
            across = _averaged([m[0, 0] * (ox + o) * kx + m[0, 2] * kx for o in offs], pm.shape[1])
        res = _separable(pm, down, across)
        cov = _edge(m[1, 1] * oy + m[1, 2], p.rect[1], p.rect[3], p.soft[1], p.soft[3])[:, None] * _edge(
            m[0, 0] * ox + m[0, 2], p.rect[0], p.rect[2], p.soft[0], p.soft[2])[None, :]
    else:
        X, Y = np.meshgrid(ox, oy)
        res = 0
        if p.is_cubic:
            cols = _cubic((m[0, 0] * X + m[0, 1] * Y + m[0, 2]) * kx, pm.shape[1])
            for r, fy in _cubic((m[1, 0] * X + m[1, 1] * Y + m[1, 2]) * ky, pm.shape[0]):
                for i, fx in cols:
                    res = res + pm[r, i] * (fx * fy)[..., None]
        for a in () if p.is_cubic else offs:
            for b in offs:
                u = m[0, 0] * (X + a) + m[0, 1] * (Y + b) + m[0, 2]
                v = m[1, 0] * (X + a) + m[1, 1] * (Y + b) + m[1, 2]
                i, j, fx = _taps(u * kx, pm.shape[1])
                r, q, fy = _taps(v * ky, pm.shape[0])
                fx, fy = fx[..., None], fy[..., None]
                res = res + (pm[r, i] * (1 - fx) + pm[r, j] * fx) * (1 - fy) + (pm[q, i] * (1 - fx) + pm[q, j] * fx) * fy
        if not p.is_cubic:
            res = res * np.float32(0.25)
        cov = _edge(m[0, 0] * X + m[0, 1] * Y + m[0, 2], p.rect[0], p.rect[2], p.soft[0], p.soft[2]) * _edge(
            m[1, 0] * X + m[1, 1] * Y + m[1, 2], p.rect[1], p.rect[3], p.soft[1], p.soft[3])
    res = np.asarray(res, np.float32)
    if not solid:
        np.clip(res[..., 3], 0, 1, out=res[..., 3])
        a = res[..., 3:4]
        res[..., :3] = np.where(a > 1e-6, res[..., :3] / np.maximum(a, 1e-6), 0)
        res[..., 3] *= cov.astype(np.float32)
    else:
        res[..., 3] = cov
    if res.shape == out.shape:
        return res
    out[y0:y1, x0:x1] = res
    return out


def run_effects(img, effects: tuple[FxPlan, ...], ctx: RenderContext) -> np.ndarray:
    for fx in effects:
        d = registry.get(fx.type)
        if d and d.cpu:
            img = np.asarray(d.cpu(img, fx.params, ctx), np.float32)
    return img


def run_grade(img: np.ndarray, nodes: tuple[NodePlan, ...], ctx: RenderContext, done: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Run the node graph. The last node is the result. ``done`` receives every node's picture by id."""
    done = {} if done is None else done
    done[GRADE_INPUT] = img
    layers: dict[str, tuple[np.ndarray, np.ndarray | float]] = {}  # each node's picture before its matte, and the matte
    out = img
    for n in nodes:
        ids = [i for i in n.inputs if i in done] or [GRADE_INPUT]
        src = done[ids[0]]
        if n.mix == "parallel" and len(ids) > 1:
            base = done.get(n.base, img)
            src = base + sum(done[i] - base for i in ids)
        elif n.mix == "layer":
            for i in ids[1:]:
                pic, m = layers.get(i, (img, 1.0))
                src = src + (pic - src) * m
        raw = run_effects(src, n.effects, ctx)
        m: np.ndarray | float = n.opacity
        if n.matte:
            matte = np.ones(img.shape[:2], np.float32)
            for fx in n.matte:
                d = registry.get(fx.type)
                if d and d.cpu:
                    matte = matte * d.cpu(src, fx.params, ctx)
            m = ((1 - matte if n.invert_matte else matte) * n.opacity)[..., None]
        out = raw if n.opacity == 1 and not n.matte else src + (raw - src) * m
        out = out.astype(np.float32, copy=False)
        done[n.id] = out
        layers[n.id] = (raw, m)
    return out


def noise(w: int, h: int, frame: int) -> np.ndarray:
    """Dither pattern, -0.5..0.5: interleaved gradient noise, moved along for each frame."""
    x = np.arange(w) + 0.5 + 5.588238 * (frame % 64)
    y = np.arange(h)[:, None] + 0.5 + 5.588238 * (frame % 64)
    return ((52.9829189 * ((0.06711056 * x + 0.00583715 * y) % 1)) % 1 - 0.5).astype(np.float32)[..., None]


def to_integers(img: np.ndarray, dtype, dither: bool = False, alpha: bool = False, frame: int = 0) -> np.ndarray:
    """Float picture to uint8 or uint16 RGBA: over black and opaque, or straight with ``alpha``."""
    top = np.float32(np.iinfo(dtype).max)
    a = np.clip(img[..., 3:4], 0, 1)
    rgb = img[..., :3] if alpha or (a == 1).all() else img[..., :3] * a
    out = np.empty(img.shape, dtype)
    x = rgb * top
    x += np.float32(0.5)
    if dither:
        x += noise(img.shape[1], img.shape[0], frame)
    np.fmax(x, 0, out=x)  # also turns NaN into black
    out[..., :3] = np.minimum(x, top, out=x)
    out[..., 3:] = a * top + 0.5 if alpha else np.iinfo(dtype).max
    return out


def fetch(source: FrameSource, retimer: Retimer, l: LayerPlan, size: tuple[int, int], offset: float = 0) -> np.ndarray | None:
    """The decoded picture for a media layer, in-between frames included. ``offset`` is in source seconds."""
    time = l.time + Fraction(offset).limit_denominator(1000000) if offset else l.time
    if l.retime in ("blend", "flow") and l.source_fps > 0:
        ta, tb, w = neighbours(time, l.source_fps, l.speed)
        if w > 0:
            a, b = source.picture(l.path, l.media_kind, ta, size), source.picture(l.path, l.media_kind, tb, size)
            if a is None or b is None:
                return b if a is None else a
            return retimer.mix(a, b, w, l.retime, (l.path, ta))
    return source.picture(l.path, l.media_kind, time, size)


def direct_u8(source: FrameSource, plan: FramePlan, w: int, h: int) -> np.ndarray | None:
    """The frame straight from the decoder, when it is one untouched picture that fits exactly. Else None."""
    raw = getattr(source, "picture_u8", None)
    first = first_visible(plan, w, h)
    if raw is None or plan.grade or len(plan.items) != first + 1 or isinstance(plan.items[first], TransitionPlan):
        return None
    l = plan.items[first]
    if l.effects or l.grade or not is_opaque_cover(l, plan, w, h):
        return None
    if l.retime != "nearest" and neighbours(l.time, l.source_fps, l.speed)[2] > 0:
        return None
    size = decode_size(l, plan, w, h)
    if abs(size[0] - w) > 1 or abs(size[1] - h) > 1:
        return None
    img = raw(l.path, l.media_kind, l.time, size)
    if img is None or img.dtype != np.uint8:
        return None
    p = place(l.transform, img.shape[1], img.shape[0], plan.width, plan.height, w, h, l.native)
    if p is None or not (p.is_identity and p.is_whole and img.shape[:2] == (h, w)):
        return None
    out = img.copy()
    out[..., 3] = 255
    return out


class CpuRenderer:
    name = "CPU"

    def __init__(self, source: FrameSource):
        self.source = source
        self.retimer = Retimer()
        self._local = threading.local()

    @property
    def complete(self) -> bool:
        """False when the last picture this thread rendered lacks something, such as a missing file."""
        return getattr(self._local, "complete", True)

    @staticmethod
    def context(plan: FramePlan, item: LayerPlan | TransitionPlan | None, w: int, h: int) -> RenderContext:
        return RenderContext(
            w, h, output_scale(plan.width, plan.height, w, h), item.frame if item else plan.frame, plan.frame, plan.fps,
            item.duration if item else 1, seed=item.seed if item else 0,
            source_time=float(item.time) if isinstance(item, LayerPlan) else 0.0,
            extra={"start_timecode": plan.start_timecode, "drop_frame": plan.drop_frame},
        )

    def close(self) -> None:
        """Nothing is held open. The GPU renderer has more to do here."""

    def layer_context(self, plan: FramePlan, l: LayerPlan, sw: int, sh: int, w: int, h: int) -> RenderContext:
        """What a layer's effects are told: they run on the source picture at its own size, before it is placed."""
        ctx = self.context(plan, l, sw, sh)
        ctx.scale = effect_scale(l, sw, sh, plan, w, h)
        if l.source == "media":
            size = decode_size(l, plan, w, h)
            step = l.speed / float(plan.fps)

            def at(offset: int) -> np.ndarray:
                p = fetch(self.source, self.retimer, l, size, offset * step)
                if p is None or p.shape[:2] != (sh, sw):
                    p = fetch(self.source, self.retimer, l, size)
                return p

            ctx.source_at = at
        return ctx

    def layer(self, plan: FramePlan, l: LayerPlan, w: int, h: int, below: np.ndarray | None = None) -> np.ndarray | None:
        """The layer at output size, opacity applied, ready to composite. None when there is nothing to see."""
        got = self._placed(plan, l, w, h, below)
        return got[0] if got else None

    def _placed(self, plan: FramePlan, l: LayerPlan, w: int, h: int, below) -> tuple[np.ndarray, tuple[slice, slice]] | None:
        """The same, and the box of rows and columns that it can touch."""
        if l.opacity <= 0:
            return None
        got = self._drawn(plan, l, w, h, below)
        if got is None:
            return None
        img, p = got
        if not (p.is_identity and p.is_whole):
            img = resample(img, p, w, h)
        elif l.opacity < 1:
            img = img.copy()
        if l.opacity < 1:
            img[..., 3] *= l.opacity
        x0, y0, x1, y1 = bounds(p)
        return img, (slice(max(0, floor(y0)), max(0, ceil(y1))), slice(max(0, floor(x0)), max(0, ceil(x1))))

    def _drawn(self, plan: FramePlan, l: LayerPlan, w: int, h: int, below: np.ndarray | None) -> tuple[np.ndarray, Placement] | None:
        """The layer's own picture with its effects and grade, and where it goes."""
        canvas = l.source in ("adjustment", "generator")
        tw, th = plan.width, plan.height
        if canvas and place(l.transform, w, h, tw, th, w, h, canvas=True) is None:
            return None
        if l.source == "media" and all(l.native) and place(l.transform, *l.native, tw, th, w, h, l.native) is None:
            return None
        if l.source == "adjustment":
            img = below
        elif l.source == "generator":
            d = registry.get(l.generator.type)
            if d is None or d.cpu is None:
                return None
            img = np.asarray(d.cpu(None, l.generator.params, self.context(plan, l, w, h)), np.float32)
        elif l.source == "group":
            size = group_size(l, plan, w, h)
            if place(l.transform, *size, tw, th, w, h, (l.group.width, l.group.height)) is None:
                return None
            img = self._render(l.group, *size)
        else:
            img = fetch(self.source, self.retimer, l, decode_size(l, plan, w, h))
        if img is None:
            self._local.complete = False
            return None
        sh, sw = img.shape[:2]
        native = (l.group.width, l.group.height) if l.source == "group" else l.native
        p = place(l.transform, sw, sh, tw, th, w, h, native, canvas)
        if p is None:
            return None
        if l.effects or l.grade:
            ctx = self.layer_context(plan, l, sw, sh, w, h)
            img = run_grade(run_effects(img, l.effects, ctx), l.grade, ctx)
        return img, p

    def _adjustment(self, plan: FramePlan, l: LayerPlan, w: int, h: int, canvas: np.ndarray) -> np.ndarray:
        got = self._drawn(plan, l, w, h, canvas) if l.opacity > 0 else None
        if got is None:
            return canvas
        img, p = got
        if p.is_identity and p.is_whole:
            return adjust(canvas, img, l.opacity, l.blend)
        cover = resample(np.ones((h, w, 4), np.float32), p, w, h)[..., 3:4]
        img = resample(img, p, w, h)
        img[..., 3:] = np.where(cover > 1e-6, img[..., 3:] / np.maximum(cover, 1e-6), 0)  # the edge is in ``cover``
        return adjust(canvas, img, cover * l.opacity, l.blend)

    def _transition(self, plan: FramePlan, item: TransitionPlan, w: int, h: int, canvas: np.ndarray) -> np.ndarray:
        blank = np.zeros((h, w, 4), np.float32)
        a, b = (self.layer(plan, x, w, h, canvas) if x else None for x in (item.a, item.b))
        d = registry.get(item.type)
        if d is None or d.cpu is None:
            d = registry.get("transition.dissolve")
        ctx = self.context(plan, item, w, h)
        ctx.progress = item.progress
        img = np.asarray(d.cpu(blank if a is None else a, blank if b is None else b, item.params, ctx), np.float32)
        return over(canvas, img, (item.b or item.a).blend)

    def _render(self, plan: FramePlan, w: int, h: int) -> np.ndarray:
        first = first_visible(plan, w, h)
        while True:
            canvas = np.empty((h, w, 4), np.float32)
            canvas.reshape(h, -1)[:] = np.tile(np.asarray(plan.background, np.float32), w)
            ours = True  # False while the canvas is a picture that something else may still use
            for i, item in enumerate(plan.items[first:]):
                if isinstance(item, TransitionPlan):
                    canvas, ours = self._transition(plan, item, w, h, canvas), False
                elif item.source == "adjustment":
                    canvas, ours = self._adjustment(plan, item, w, h, canvas), False
                else:
                    got = self._placed(plan, item, w, h, canvas)
                    if got is not None:
                        img, box = got
                        if (box[0].stop - box[0].start) * (box[1].stop - box[1].start) < 0.8 * w * h:
                            canvas = canvas if ours else canvas.copy()
                            canvas[box] = over(canvas[box], img[box], item.blend)
                            ours = True
                        else:
                            canvas = over(canvas, img, item.blend)
                            ours = canvas is not img
                    elif i == 0 and first:  # the picture that hid the rest is missing, so show the rest
                        first = 0
                        break
            else:
                break
        if plan.grade:
            canvas = run_grade(canvas, plan.grade, self.context(plan, None, w, h))
        return canvas

    def render(self, plan: FramePlan, width: int, height: int) -> np.ndarray:
        self._local.complete = True
        out = self._render(plan, width, height)
        # A layer that fills the frame may be the source's own cached picture, which nobody may write to.
        return out if out.flags.writeable and out.flags.owndata else out.copy()

    def render_u8(self, plan: FramePlan, width: int, height: int, dither: bool = False, alpha: bool = False) -> np.ndarray:
        """uint8 RGBA: opaque over black, or straight alpha when asked."""
        self._local.complete = True
        if (out := direct_u8(self.source, plan, width, height)) is not None:
            return out
        return to_integers(self._render(plan, width, height), np.uint8, dither, alpha, plan.frame)

    def render_u16(self, plan: FramePlan, width: int, height: int, alpha: bool = False) -> np.ndarray:
        self._local.complete = True
        return to_integers(self._render(plan, width, height), np.uint16, False, alpha)

    def begin(self, plan: FramePlan, width: int, height: int, kind: str = "u8", **kw) -> Ready:
        """Same call as the GPU renderer, where the work goes on in the background. ``kind``: "u8", "u16" or "float"."""
        fn = {"u8": self.render_u8, "u16": self.render_u16, "float": self.render}[kind]
        return Ready(fn(plan, width, height, **kw))


class Ready:
    """A finished picture, for callers that hold several in flight."""

    def __init__(self, picture: np.ndarray):
        self._picture = picture

    def result(self) -> np.ndarray:
        return self._picture


def group_size(l: LayerPlan, plan: FramePlan, w: int, h: int) -> tuple[int, int]:
    """How big to draw a nested timeline: as many pixels as it fills here, and never more than it has."""
    gw, gh = l.group.width, l.group.height
    t = l.transform
    bx, by = base_scale(t, gw, gh, plan.width, plan.height, (gw, gh))
    k = max(bx, by) * output_scale(plan.width, plan.height, w, h) * max(abs(t.scale_x), abs(t.scale_y), 1.0)
    k = min(1.0, k)
    return max(1, round(gw * k)), max(1, round(gh * k))
