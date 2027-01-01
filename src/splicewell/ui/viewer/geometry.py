"""Where a clip's picture lies on the timeline picture. No Qt widgets here, only numbers."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ...engine.geometry import layer_matrix
from ...engine.plan import TransformPlan, _transform
from ...model.params import set_value
from ...model.types import Clip, Project, Timeline, Transform


@dataclass(frozen=True, slots=True)
class Placement:
    """A clip at one moment: ``out`` maps source pixels to timeline pixels, ``back`` the reverse."""

    clip: Clip | None
    frame: int  # since the clip's start
    width: int  # source picture size
    height: int
    out: np.ndarray
    back: np.ndarray
    values: object  # TransformPlan: the transform's plain numbers now
    canvas: tuple[int, int]

    def to_canvas(self, u: float, v: float) -> tuple[float, float]:
        """Timeline pixels for a place in the source, given as 0..1 across and down."""
        p = self.out @ (u * self.width, v * self.height, 1.0)
        return float(p[0]), float(p[1])

    def to_source(self, x: float, y: float) -> tuple[float, float]:
        p = self.back @ (x, y, 1.0)
        return float(p[0]) / self.width, float(p[1]) / self.height

    @property
    def corners(self) -> list[tuple[float, float]]:
        return [self.to_canvas(u, v) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))]

    @property
    def cropped(self) -> list[tuple[float, float]]:
        l, r, t, b = self.values.crop
        return [self.to_canvas(u, v) for u, v in ((l, t), (1 - r, t), (1 - r, 1 - b), (l, 1 - b))]

    @property
    def center(self) -> tuple[float, float]:
        return self.to_canvas(0.5, 0.5)

    @property
    def pivot(self) -> tuple[float, float]:
        v = self.values
        return self.canvas[0] / 2 + v.x + v.anchor_x, self.canvas[1] / 2 + v.y + v.anchor_y

    def contains(self, x: float, y: float) -> bool:
        u, v = self.to_source(x, y)
        l, r, t, b = self.values.crop
        return l <= u <= 1 - r and t <= v <= 1 - b


def source_size(project: Project, tl: Timeline, clip: Clip) -> tuple[int, int] | None:
    if clip.kind == "media":
        item = project.media_item(clip.media_id)
        return (item.video.width, item.video.height) if item and item.video else None
    if clip.kind == "compound":
        inner = project.timeline(clip.timeline_id)
        return (inner.width, inner.height) if inner else None
    return (tl.width, tl.height) if clip.kind in ("title", "generator") else None


def place(project: Project, tl: Timeline, clip: Clip, frame: int) -> Placement | None:
    """``frame`` is a timeline frame. None for clips with no picture of their own."""
    size = source_size(project, tl, clip)
    if size is None or not size[0] or not size[1]:
        return None
    f = frame - clip.start
    v = _transform(clip, f)
    back = layer_matrix(v, *size, tl.width, tl.height, 1.0, size, canvas=clip.kind in ("title", "generator"))
    return Placement(clip, f, *size, np.linalg.inv(back), back, v, (tl.width, tl.height))


def whole(tl: Timeline, clip: Clip | None = None, frame: int = 0) -> Placement:
    """The timeline picture itself, for what works on all of it: adjustment clips and the timeline's grade."""
    return Placement(clip, frame, tl.width, tl.height, np.eye(3), np.eye(3), TransformPlan(), (tl.width, tl.height))


def clip_at(project: Project, tl: Timeline, frame: int, x: float, y: float) -> Clip | None:
    """The topmost clip whose picture covers a point."""
    solo = any(t.solo for t in tl.video_tracks())
    for t in reversed(tl.video_tracks()):
        if t.muted or (solo and not t.solo):
            continue
        for c in t.clips:
            if c.start <= frame < c.end and c.enabled:
                p = place(project, tl, c, frame)
                if p is not None and p.contains(x, y):
                    return c
    return None


def with_transform(clip: Clip, frame: float, **values: float) -> Clip:
    """Set transform values at ``frame``, keying the ones that are animated."""
    t: Transform = clip.transform
    return replace(clip, transform=replace(t, **{k: set_value(getattr(t, k), frame, v) for k, v in values.items()}))


def rotate(x: float, y: float, degrees: float) -> tuple[float, float]:
    a = np.deg2rad(degrees)
    c, s = float(np.cos(a)), float(np.sin(a))
    return x * c - y * s, x * s + y * c


@dataclass(frozen=True, slots=True)
class Snap:
    dx: float = 0.0
    dy: float = 0.0
    xs: tuple[float, ...] = ()  # guide lines to draw
    ys: tuple[float, ...] = ()


def snap_box(points: list[tuple[float, float]], canvas: tuple[int, int], reach: float) -> Snap:
    """How far to nudge a box so its edges or centre meet the picture's edges or centre."""

    def axis(vals: list[float], size: float) -> tuple[float, tuple[float, ...]]:
        lo, hi = min(vals), max(vals)
        own = (lo, (lo + hi) / 2, hi)
        targets = (0.0, size / 2, size)
        best = min(((t - o) for o in own for t in targets), key=abs)
        # The centre of a box that covers the picture is worth more than one of its edges.
        mid = size / 2 - own[1]
        if abs(mid) <= reach and abs(mid) <= abs(best) + reach / 2:
            best = mid
        if abs(best) > reach:
            return 0.0, ()
        return best, tuple(t for t in targets if any(abs(o + best - t) < 0.01 for o in own))

    dx, xs = axis([p[0] for p in points], canvas[0])
    dy, ys = axis([p[1] for p in points], canvas[1])
    return Snap(dx, dy, xs, ys)
