"""Where a layer lands on the output, shared by both renderers so they cannot disagree.

Coordinates are in pixels with the first pixel's centre at 0.5. Every layer is described by a
matrix from output positions to source positions, a visible rectangle of the source and how
many source pixels one output pixel covers.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import floor, log2

import numpy as np

from ..effects import registry
from .plan import FramePlan, FxPlan, LayerPlan, TransformPlan, TransitionPlan

# Effects of these kinds never make an opaque picture see-through.
ALPHA_SAFE = {"color", "sharpen"}


@dataclass(frozen=True, slots=True)
class Placement:
    matrix: np.ndarray  # 3x3, output pixel -> source pixel
    size: tuple[int, int]  # source picture
    rect: tuple[float, float, float, float]  # visible part of it: left, top, right, bottom
    soft: tuple[float, float, float, float]  # width of each edge's ramp in source pixels
    foot: tuple[float, float]  # source pixels under one output pixel, along the source's x and y

    @property
    def halvings(self) -> tuple[int, int]:
        """How often to halve the source before sampling, so that small copies do not shimmer."""
        return tuple(max(0, min(12, floor(log2(max(f, 1e-9)) + 1e-4))) for f in self.foot)

    @property
    def is_cubic(self) -> bool:
        """Enlarged, only turned, or shrunk by halving alone: read with a cubic. Else averaged."""
        hx, hy = self.halvings
        return max(self.foot[0] * 0.5**hx, self.foot[1] * 0.5**hy) <= 1.02

    @property
    def is_identity(self) -> bool:
        return self.is_copy and self.offset == (0, 0)

    @property
    def is_copy(self) -> bool:
        """True when pixels are moved by whole steps with no scaling (one hundredth of a pixel is let go)."""
        m, (w, h) = self.matrix, self.size
        dx, dy = m[0, 2], m[1, 2]
        return (abs(m[0, 0] - 1) * w < 0.02 and abs(m[1, 1] - 1) * h < 0.02 and abs(m[0, 1]) * h < 0.02 and abs(m[1, 0]) * w < 0.02
                and abs(dx - round(dx)) < 0.01 and abs(dy - round(dy)) < 0.01)

    @property
    def offset(self) -> tuple[int, int]:
        return round(self.matrix[0, 2]), round(self.matrix[1, 2])

    @property
    def is_whole(self) -> bool:
        return self.rect == (0, 0, *self.size)


def output_scale(tw: int, th: int, w: int, h: int) -> float:
    """Output pixels for one timeline pixel. Another shape than the timeline's gets bars."""
    return min(w / tw, h / th)


def base_scale(t: TransformPlan, sw: int, sh: int, tw: int, th: int, native: tuple[int, int] = (0, 0)) -> tuple[float, float]:
    """Timeline pixels for one source pixel before the user's own scaling.

    ``sw, sh`` is the source as decoded, ``native`` its own size when it was decoded smaller
    (only fit "none" needs it).
    """
    if t.fit == "stretch":
        return tw / sw, th / sh
    if t.fit == "fill":
        k = max(tw / sw, th / sh)
    elif t.fit == "none":
        return (native[0] or sw) / sw, (native[1] or sh) / sh
    else:
        k = min(tw / sw, th / sh)
    return k, k


def layer_matrix(t: TransformPlan, sw: int, sh: int, tw: int, th: int, scale: float, native: tuple[int, int] = (0, 0),
                 out: tuple[int, int] | None = None, canvas: bool = False) -> np.ndarray:
    """3x3 matrix from output pixel centres to source pixel centres. ``canvas``: the source is as big as the output."""
    w, h = out or (tw * scale, th * scale)
    bx, by = (1 / scale, 1 / scale) if canvas else base_scale(t, sw, sh, tw, th, native)
    sx = bx * t.scale_x * (-1 if t.flip_h else 1) * scale
    sy = by * t.scale_y * (-1 if t.flip_v else 1) * scale
    a = np.deg2rad(t.rotation)
    c, s = np.cos(a), np.sin(a)
    ax, ay = t.anchor_x * scale, t.anchor_y * scale
    out_c = np.array([[1, 0, w / 2 + t.x * scale + ax], [0, 1, h / 2 + t.y * scale + ay], [0, 0, 1]], float)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)
    anchor = np.array([[1, 0, -ax], [0, 1, -ay], [0, 0, 1]], float)
    sc = np.array([[sx or 1e-9, 0, 0], [0, sy or 1e-9, 0], [0, 0, 1]], float)
    src_c = np.array([[1, 0, -sw / 2], [0, 1, -sh / 2], [0, 0, 1]], float)
    return np.linalg.inv(out_c @ rot @ anchor @ sc @ src_c)


def place(t: TransformPlan, sw: int, sh: int, tw: int, th: int, w: int, h: int, native: tuple[int, int] = (0, 0),
          canvas: bool = False) -> Placement | None:
    """None when the layer cannot be seen: scaled to nothing, fully cropped or off the frame."""
    if abs(t.scale_x) < 1e-5 or abs(t.scale_y) < 1e-5:
        return None
    left, right, top, bottom = (min(max(float(c), 0.0), 1.0) for c in t.crop)
    if left + right >= 1 or top + bottom >= 1:
        return None
    k = output_scale(tw, th, w, h)
    m = layer_matrix(t, sw, sh, tw, th, k, native, (w, h), canvas)
    foot = float(np.hypot(m[0, 0], m[0, 1])), float(np.hypot(m[1, 0], m[1, 1]))
    rect = left * sw, top * sh, (1 - right) * sw, (1 - bottom) * sh
    bx, by = (1 / k, 1 / k) if canvas else base_scale(t, sw, sh, tw, th, native)
    sx, sy = max(t.crop_soft, 0) / bx, max(t.crop_soft, 0) / by
    # Only cropped edges get the softness. Every edge is at least one output pixel wide, which smooths it.
    soft = tuple(max(f, s if c > 0 else 0.0) for f, s, c in ((foot[0], sx, left), (foot[1], sy, top), (foot[0], sx, right), (foot[1], sy, bottom)))
    p = Placement(m, (sw, sh), rect, soft, foot)
    x0, y0, x1, y1 = bounds(p)
    return None if x1 <= 0 or y1 <= 0 or x0 >= w or y0 >= h else p


def bounds(p: Placement) -> tuple[float, float, float, float]:
    """The box on the output that the layer can touch."""
    l, t, r, b = p.rect
    l, t, r, b = l - p.soft[0] / 2, t - p.soft[1] / 2, r + p.soft[2] / 2, b + p.soft[3] / 2
    q = np.linalg.inv(p.matrix) @ np.array([[l, r, r, l], [t, t, b, b], [1, 1, 1, 1]], float)
    return float(q[0].min()), float(q[1].min()), float(q[0].max()), float(q[1].max())


def covers(p: Placement, w: int, h: int) -> bool:
    """True when every output pixel lies fully inside the layer."""
    q = p.matrix @ np.array([[0.5, w - 0.5, w - 0.5, 0.5], [0.5, 0.5, h - 0.5, h - 0.5], [1, 1, 1, 1]], float)
    (l, t, r, b), e = p.rect, 0.02
    return bool(q[0].min() >= l + p.soft[0] / 2 - e and q[0].max() <= r - p.soft[2] / 2 + e
                and q[1].min() >= t + p.soft[1] / 2 - e and q[1].max() <= b - p.soft[3] / 2 + e)


def decode_size(l: LayerPlan, plan: FramePlan, w: int, h: int) -> tuple[int, int]:
    """How big a decoded picture this layer needs, so a zoom into a 4K clip stays sharp.

    The zoom counts in steps of two, so an animated one does not decode a new size for each frame.
    """
    t, k = l.transform, output_scale(plan.width, plan.height, w, h)
    zoom = max(abs(t.scale_x), abs(t.scale_y), 1e-6)
    zoom = 2.0 ** min(3, max(0, int(np.ceil(log2(zoom) - 0.01))))
    nw, nh = l.native
    if t.fit == "none" and nw and nh:
        dw, dh = nw * k * zoom, nh * k * zoom
    elif t.fit == "fit" and nw and nh:
        f = min(plan.width / nw, plan.height / nh) * k * zoom
        dw, dh = nw * f, nh * f
    else:
        dw, dh = w * zoom, h * zoom
    return max(1, round(dw)), max(1, round(dh))


def effect_scale(l: LayerPlan, sw: int, sh: int, plan: FramePlan, w: int, h: int) -> float:
    """Source pixels for one timeline pixel: what an effect multiplies its pixel sizes by."""
    if l.source in ("adjustment", "generator"):
        return output_scale(plan.width, plan.height, w, h)
    bx, by = base_scale(l.transform, sw, sh, plan.width, plan.height, l.native)
    return float(1 / np.sqrt(bx * by))


def _keeps_alpha(effects: tuple[FxPlan, ...]) -> bool:
    return all((d := registry.get(e.type)) is not None and d.category in ALPHA_SAFE for e in effects)


def is_opaque_cover(l: LayerPlan, plan: FramePlan, w: int, h: int) -> bool:
    if l.source != "media" or not l.opaque or l.opacity < 1 or l.blend != "normal" or not all(l.native):
        return False
    if not _keeps_alpha(l.effects) or not all(_keeps_alpha(n.effects) for n in l.grade):
        return False
    p = place(l.transform, *l.native, plan.width, plan.height, w, h, l.native)
    return p is not None and covers(p, w, h)


def first_visible(plan: FramePlan, w: int, h: int) -> int:
    """Index of the lowest item that can be seen: whatever is under an opaque full-frame layer is skipped."""
    for i in range(len(plan.items) - 1, 0, -1):
        item = plan.items[i]
        if isinstance(item, TransitionPlan):
            continue
        if is_opaque_cover(item, plan, w, h):
            return i
    return 0
