"""The reference renderer, in numpy. Slow and plain on purpose: the GPU one is checked against it."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ..effects import registry
from ..effects.registry import RenderContext
from ..model.types import GRADE_INPUT
from .plan import FramePlan, FxPlan, LayerPlan, NodePlan, TransformPlan, TransitionPlan


class FrameSource(Protocol):
    def picture(self, path: str, kind: str, time, max_size: tuple[int, int] | None = None) -> np.ndarray | None:
        """Straight RGBA float32 at ``time`` seconds, no larger than needed for ``max_size``."""


class Renderer(Protocol):
    def render(self, plan: FramePlan, width: int, height: int) -> np.ndarray:
        """The finished frame as RGBA float32 ``(height, width, 4)``, straight alpha."""


def over(dst: np.ndarray, src: np.ndarray, blend: str = "normal") -> np.ndarray:
    """Composite straight-alpha ``src`` over ``dst``."""
    sa, da = src[..., 3:4], dst[..., 3:4]
    s, d = src[..., :3], dst[..., :3]
    if blend != "normal":
        fn = BLENDS.get(blend, BLENDS["normal"])
        s = s * (1 - da) + fn(d, s) * da
    out_a = sa + da * (1 - sa)
    rgb = np.where(out_a > 1e-6, (s * sa + d * da * (1 - sa)) / np.maximum(out_a, 1e-6), 0)
    return np.concatenate([rgb, out_a], -1).astype(np.float32)


BLENDS = {
    "normal": lambda d, s: s,
    "add": lambda d, s: d + s,
    "multiply": lambda d, s: d * s,
    "screen": lambda d, s: 1 - (1 - d) * (1 - s),
    "overlay": lambda d, s: np.where(d <= 0.5, 2 * d * s, 1 - 2 * (1 - d) * (1 - s)),
    "darken": np.minimum,
    "lighten": np.maximum,
    "difference": lambda d, s: np.abs(d - s),
}


def layer_matrix(t: TransformPlan, sw: int, sh: int, tw: int, th: int, scale: float, native: tuple[int, int] = (0, 0)) -> np.ndarray:
    """3x3 matrix from output pixel centres to source pixel centres.

    ``sw, sh`` is the source picture as decoded, ``tw, th`` the full timeline size and
    ``native`` the source's own size when it was decoded smaller (only fit "none" needs it).
    """
    if t.fit == "stretch":
        bx, by = tw / sw, th / sh
    elif t.fit == "fill":
        bx = by = max(tw / sw, th / sh)
    elif t.fit == "none":
        bx, by = (native[0] or sw) / sw, (native[1] or sh) / sh
    else:
        bx = by = min(tw / sw, th / sh)
    sx = bx * t.scale_x * (-1 if t.flip_h else 1) * scale
    sy = by * t.scale_y * (-1 if t.flip_v else 1) * scale
    a = np.deg2rad(t.rotation)
    c, s = np.cos(a), np.sin(a)
    ax, ay = t.anchor_x * scale, t.anchor_y * scale
    out_c = np.array([[1, 0, tw * scale / 2 + t.x * scale + ax], [0, 1, th * scale / 2 + t.y * scale + ay], [0, 0, 1]], float)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)
    anchor = np.array([[1, 0, -ax], [0, 1, -ay], [0, 0, 1]], float)
    sc = np.array([[sx or 1e-9, 0, 0], [0, sy or 1e-9, 0], [0, 0, 1]], float)
    src_c = np.array([[1, 0, -sw / 2], [0, 1, -sh / 2], [0, 0, 1]], float)
    return np.linalg.inv(out_c @ rot @ anchor @ sc @ src_c)


def sample(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bilinear, in pixel-centre coordinates (0.5 is the first pixel), transparent outside."""
    h, w = img.shape[:2]
    pm = np.empty((h + 2, w + 2, 4), np.float32)
    pm.fill(0)
    pm[1:-1, 1:-1, :3] = img[..., :3] * img[..., 3:4]
    pm[1:-1, 1:-1, 3] = img[..., 3]
    x = np.clip(u + 0.5, 0, w + 0.999)
    y = np.clip(v + 0.5, 0, h + 0.999)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    fx, fy = (x - x0)[..., None].astype(np.float32), (y - y0)[..., None].astype(np.float32)
    x1, y1 = np.minimum(x0 + 1, w + 1), np.minimum(y0 + 1, h + 1)
    out = (pm[y0, x0] * (1 - fx) + pm[y0, x1] * fx) * (1 - fy) + (pm[y1, x0] * (1 - fx) + pm[y1, x1] * fx) * fy
    a = out[..., 3:4]
    out[..., :3] = np.where(a > 1e-6, out[..., :3] / np.maximum(a, 1e-6), 0)
    return out


def apply_transform(img: np.ndarray, t: TransformPlan, tw: int, th: int, w: int, h: int, native=(0, 0)) -> np.ndarray:
    sh, sw = img.shape[:2]
    scale = w / tw
    if any(t.crop):
        img = crop(img, t, tw)
    m = layer_matrix(t, sw, sh, tw, th, scale, native)
    if (sw, sh) == (w, h) and np.allclose(m, np.eye(3), atol=1e-6):
        return img
    x = np.arange(w, dtype=np.float32) + 0.5
    y = (np.arange(h, dtype=np.float32) + 0.5)[:, None]
    return sample(img, m[0, 0] * x + m[0, 1] * y + m[0, 2], m[1, 0] * x + m[1, 1] * y + m[1, 2])


def crop(img: np.ndarray, t: TransformPlan, tw: int) -> np.ndarray:
    h, w = img.shape[:2]
    l, r, top, b = t.crop
    soft = max(t.crop_soft * w / tw, 1e-3)
    x, y = np.arange(w) + 0.5, np.arange(h) + 0.5
    mx = np.clip((x - l * w) / soft + 0.5, 0, 1) * np.clip((w - r * w - x) / soft + 0.5, 0, 1)
    my = np.clip((y - top * h) / soft + 0.5, 0, 1) * np.clip((h - b * h - y) / soft + 0.5, 0, 1)
    out = img.copy()
    out[..., 3] *= (my[:, None] * mx[None, :]).astype(np.float32)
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


class CpuRenderer:
    name = "CPU"

    def __init__(self, source: FrameSource):
        self.source = source

    def _ctx(self, plan: FramePlan, layer: LayerPlan | None, w: int, h: int) -> RenderContext:
        return RenderContext(
            w, h, w / plan.width, layer.frame if layer else plan.frame, plan.frame, plan.fps,
            layer.duration if layer else 1, seed=layer.seed if layer else 0,
            source_time=float(layer.time) if layer else 0.0,
            extra={"start_timecode": plan.start_timecode, "drop_frame": plan.drop_frame},
        )

    def layer(self, plan: FramePlan, l: LayerPlan, w: int, h: int, below: np.ndarray | None = None) -> np.ndarray | None:
        """The layer at output size, opacity applied, ready to composite."""
        ctx = self._ctx(plan, l, w, h)
        if l.source == "adjustment":
            if below is None:
                return None
            img = below
        elif l.source == "generator":
            d = registry.get(l.generator.type)
            if d is None or d.cpu is None:
                return None
            img = np.asarray(d.cpu(None, l.generator.params, ctx), np.float32)
        elif l.source == "group":
            gw, gh = l.group.width, l.group.height
            k = min(1.0, w / plan.width)
            img = self.render(l.group, max(1, round(gw * k)), max(1, round(gh * k)))
        else:
            img = self.source.picture(l.path, l.media_kind, l.time, (w, h))
            if img is None:
                return None
        # Effects run on the source picture at its own size, before it is placed.
        ectx = self._ctx(plan, l, img.shape[1], img.shape[0])
        if l.source == "media":
            def at(offset: int):
                p = self.source.picture(l.path, l.media_kind, l.time + offset / plan.fps, (w, h))
                return p if p is not None else img
            ectx.source_at = at
        # Pixel sizes are meant at timeline size, so scale by how big this picture is beside it.
        ectx.scale = 1 / min(plan.width / img.shape[1], plan.height / img.shape[0])
        img = run_effects(img, l.effects, ectx)
        img = run_grade(img, l.grade, ectx)
        img = apply_transform(img, l.transform, plan.width, plan.height, w, h, l.native)
        if l.opacity != 1:
            img = img.copy()
            img[..., 3] *= l.opacity
        return img

    def render(self, plan: FramePlan, width: int, height: int) -> np.ndarray:
        canvas = np.empty((height, width, 4), np.float32)
        canvas[...] = plan.background
        for item in plan.items:
            if isinstance(item, TransitionPlan):
                blank = np.zeros((height, width, 4), np.float32)
                a = self.layer(plan, item.a, width, height, canvas) if item.a else None
                b = self.layer(plan, item.b, width, height, canvas) if item.b else None
                d = registry.get(item.type) or registry.get("transition.dissolve")
                ctx = self._ctx(plan, None, width, height)
                ctx.progress = item.progress
                img = d.cpu(blank if a is None else a, blank if b is None else b, item.params, ctx)
                canvas = over(canvas, img, (item.b or item.a).blend)
            else:
                img = self.layer(plan, item, width, height, canvas)
                if img is not None:
                    canvas = over(canvas, img, item.blend)
        if plan.grade:
            canvas = run_grade(canvas, plan.grade, self._ctx(plan, None, width, height))
        return canvas
