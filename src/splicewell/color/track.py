"""Follows a shape or a point through a clip.

Method: corners are picked inside the shape, and each is followed with pyramidal Lucas-Kanade
matching (Bouguet's scheme, with brightness and contrast evened out for each patch). All corners
together give one movement, turn and change of size, and those that disagree are dropped. Patches
are compared with an anchor picture, not with the frame before, so errors do not pile up. A new
anchor is taken only when the old one no longer matches well.

Positions are in pixels of the pictures given, pixel centres at 0.5. Pictures are 2-D float32.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from math import atan2, cos, degrees, hypot, sin
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter, sobel

from ..model.params import Animated, Keyframe, Param
from ..model.types import Clip, Project, Timeline, source_time
from . import ops

F = np.float32
HALF = 7  # patches are 15 x 15 pixels
MIN_POINTS = 4


def to_gray(img: np.ndarray, max_side: int = 960) -> np.ndarray:
    """A picture (uint8 or float, 3 or 4 channels) as the grey one the tracker reads, made smaller when large."""
    a = np.asarray(img)
    step = max(1, -(-max(a.shape[:2]) // max_side)) if max(a.shape[:2]) > max_side * 1.5 else 1
    y = ops.luma(a[..., :3].astype(F))
    if a.dtype == np.uint8:
        y = y / 255
    if step > 1:
        h, w = (y.shape[0] // step) * step, (y.shape[1] // step) * step
        y = y[:h, :w].reshape(h // step, step, w // step, step).mean((1, 3))
    return y.astype(F, copy=False)


@dataclass(frozen=True)
class Move:
    """Scale, turn (radians) and shift: q = scale * R(angle) * p + (x, y)."""

    scale: float = 1.0
    angle: float = 0.0
    x: float = 0.0
    y: float = 0.0

    def matrix(self) -> np.ndarray:
        c, s = cos(self.angle) * self.scale, sin(self.angle) * self.scale
        return np.array([[c, -s], [s, c]])

    def apply(self, p: np.ndarray) -> np.ndarray:
        return p @ self.matrix().T + (self.x, self.y)

    def after(self, first: Move) -> Move:
        """The move that does ``first`` and then this one."""
        q = self.apply(np.array([first.x, first.y]))
        return Move(self.scale * first.scale, self.angle + first.angle, float(q[0]), float(q[1]))


class _Pyramid:
    """A picture at full, half, quarter ... size with its slopes."""

    def __init__(self, img: np.ndarray, levels: int):
        self.img = [img]
        for _ in range(levels - 1):
            a = gaussian_filter(self.img[-1], 1.0, mode="nearest")
            h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
            a = a[:h, :w]
            self.img.append((a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) * F(0.25))
        self.dx = [sobel(a, 1, mode="nearest") / 8 for a in self.img]
        self.dy = [sobel(a, 0, mode="nearest") / 8 for a in self.img]


def _levels(shape: tuple[int, int]) -> int:
    return max(1, min(5, int(np.log2(max(min(shape) / 24, 1))) + 1))


def _read(a: np.ndarray, p: np.ndarray) -> np.ndarray:
    return map_coordinates(a, (p[..., 1] - 0.5, p[..., 0] - 0.5), order=1, mode="nearest", output=F)


_O = np.stack(np.meshgrid(np.arange(-HALF, HALF + 1), np.arange(-HALF, HALF + 1)), -1).reshape(-1, 2).astype(float)
_W = np.exp(-(_O**2).sum(1) / (2 * (HALF * 0.6) ** 2)).astype(F)
_W /= _W.sum()


def _even(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Patches with their average taken out and their contrast set to 1, and that contrast."""
    p = p - (p * _W).sum(1, keepdims=True)
    s = np.sqrt((p * p * _W).sum(1, keepdims=True)) + F(1e-4)
    return p / s, s


def lucas_kanade(a: _Pyramid, b: _Pyramid, points: np.ndarray, guess: Move, steps: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Where ``points`` of picture ``a`` are in ``b``, starting from ``guess``, and how alike the patches are (1 is the same)."""
    d = np.zeros_like(points)
    m = guess.matrix()
    like = np.zeros(len(points))
    for lv in range(len(a.img) - 1, -1, -1):
        k = 0.5**lv
        at = guess.apply(points) * k
        t, _ = _even(_read(a.img[lv], points[:, None] * k + _O[None]))
        off = _O @ m.T
        live = np.ones(len(points), bool)
        for _ in range(steps):
            if not live.any():
                break
            q = (at + d * k)[live][:, None] + off[None]
            cur, s = _even(_read(b.img[lv], q))
            gx, gy = _read(b.dx[lv], q) / s, _read(b.dy[lv], q) / s
            gx, gy = gx - (gx * _W).sum(1, keepdims=True), gy - (gy * _W).sum(1, keepdims=True)
            e = t[live] - cur
            xx, yy, xy = (gx * gx * _W).sum(1) + 1e-6, (gy * gy * _W).sum(1) + 1e-6, (gx * gy * _W).sum(1)
            ex, ey = (gx * e * _W).sum(1), (gy * e * _W).sum(1)
            det = np.maximum(xx * yy - xy * xy, 1e-12)
            step = np.stack([(yy * ex - xy * ey) / det, (xx * ey - xy * ex) / det], -1)
            n = np.hypot(step[:, 0], step[:, 1])
            step *= np.minimum(1, 3 / np.maximum(n, 1e-9))[:, None]
            idx = np.flatnonzero(live)
            d[idx] += step / k
            live[idx[n < 0.01]] = False
        if lv == 0:
            cur, _ = _even(_read(b.img[0], (at + d)[:, None] + off[None]))
            like = (cur * t * _W).sum(1)
    return guess.apply(points) + d, like


def corners(img: np.ndarray, mask: np.ndarray | None = None, limit: int = 60, spacing: int = 6) -> np.ndarray:
    """The strongest corners (Shi and Tomasi) inside ``mask``, best first."""
    gx, gy = sobel(img, 1) / 8, sobel(img, 0) / 8
    a, b, c = (gaussian_filter(q, 2.5) for q in (gx * gx, gy * gy, gx * gy))
    r = (a + b) / 2 - np.sqrt(((a - b) / 2) ** 2 + c * c)
    if mask is not None:
        r = np.where(mask, r, 0)
    edge = 4
    r[:edge] = r[-edge:] = 0
    r[:, :edge] = r[:, -edge:] = 0
    top = float(r.max())
    if top <= 1e-9:
        return np.zeros((0, 2))
    ys, xs = np.nonzero((r == maximum_filter(r, spacing * 2 + 1)) & (r > max(top * 0.01, 1e-8)))
    order = np.argsort(-r[ys, xs])[:limit]
    return np.stack([xs[order] + 0.5, ys[order] + 0.5], -1)


def fit_move(p: np.ndarray, q: np.ndarray, w: np.ndarray, rotation: bool = True, scale: bool = True) -> Move:
    """Weighted least squares for q = scale * R * p + shift (Umeyama)."""
    w = w / w.sum()
    cp, cq = w @ p, w @ q
    a, b = p - cp, q - cq
    dot = float((w * (a * b).sum(1)).sum())
    cross = float((w * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])).sum())
    size = float((w * (a * a).sum(1)).sum())
    ang = atan2(cross, dot) if rotation and size > 1e-9 else 0.0
    k = (hypot(dot, cross) if rotation else max(dot, 1e-9)) / size if scale and size > 1e-9 else 1.0
    m = Move(k, ang)
    t = cq - m.apply(cp)
    return Move(k, ang, float(t[0]), float(t[1]))


def robust_move(p: np.ndarray, q: np.ndarray, rotation: bool = True, scale: bool = True) -> tuple[Move, np.ndarray]:
    """The move most points agree on, and which ones do."""
    rng = np.random.default_rng(7)
    best, best_err = None, np.inf
    pick = 1 if not (rotation or scale) else 2
    if len(p) > pick:
        for _ in range(60):
            i = rng.choice(len(p), pick, replace=False)
            m = fit_move(p[i], q[i], np.ones(pick), rotation, scale)
            e = float(np.median(np.hypot(*(m.apply(p) - q).T)))
            if e < best_err:
                best, best_err = m, e
    if best is None:
        best = fit_move(p, q, np.ones(len(p)), rotation, scale)
    ok = np.ones(len(p), bool)
    for _ in range(5):
        e = np.hypot(*(best.apply(p) - q).T)
        limit = min(max(0.5, 3 * float(np.median(e))), 3.0)  # more than 3 pixels off is not agreement
        ok = e < limit
        if ok.sum() < pick:
            break
        best = fit_move(p[ok], q[ok], 1 / (0.05 + e[ok]), rotation, scale)
    return best, ok


@dataclass
class Track:
    frames: list[int] = field(default_factory=list)
    moves: list[Move] = field(default_factory=list)  # from the first frame to each frame
    quality: list[float] = field(default_factory=list)  # 0..1
    lost_at: int | None = None  # the frame where it had to stop
    message: str = ""


def follow(get: Callable[[int], np.ndarray], frames: Iterable[int], mask: np.ndarray, rotation: bool = True, scale: bool = True,
           progress: Callable[[int], bool] | None = None) -> Track:
    """Follow what is inside ``mask`` (true on the first frame) over ``frames``, in either direction.

    ``get(frame)`` returns the grey picture. ``progress(done)`` may return False to stop early.
    """
    out = Track()
    it = iter(frames)
    first = next(it, None)
    if first is None:
        return out
    img = get(first)
    lv = _levels(img.shape)
    anchor, anchor_move = _Pyramid(img, lv), Move()
    pts = corners(img, mask)
    out.frames.append(first)
    out.moves.append(Move())
    out.quality.append(1.0)
    if len(pts) < (MIN_POINTS if rotation or scale else 1):
        out.lost_at, out.message = first, "There is too little detail inside the shape to follow. Make it larger or move it to something with edges."
        return out
    full = rotation or scale
    prev, prev_pyr = Move(), anchor  # prev: from anchor to the last frame
    speed = Move()
    h, w = img.shape
    for n, f in enumerate(it, 1):
        pyr = _Pyramid(get(f), lv)

        def attempt(src: _Pyramid, points: np.ndarray, guess: Move, pyr: _Pyramid = pyr):
            q, like = lucas_kanade(src, pyr, points, guess)
            inside = (q[:, 0] > 0) & (q[:, 0] < w) & (q[:, 1] > 0) & (q[:, 1] < h)
            good = inside & (like > 0.6)
            if good.sum() < (MIN_POINTS if full else 1):
                return None, 0.0
            m, ok = robust_move(points[good], q[good], rotation, scale)
            if not ok.any():
                return None, 0.0
            share = ok.sum() / len(points)
            return m, float(share * np.median(like[good][ok]))

        m, score = attempt(anchor, pts, speed.after(prev))
        if m is None or score < 0.5:
            m2, s2 = attempt(anchor, pts, prev)
            if m2 is not None and s2 > score:
                m, score = m2, s2
        if (m is None or score < 0.45) and prev_pyr is not anchor:
            # The anchor has gone stale (light, angle, something in front): go on from the last frame.
            region = anchor_move_region(mask, prev.after(anchor_move))
            pts2 = corners(prev_pyr.img[0], region)
            if len(pts2) >= (MIN_POINTS if full else 1):
                m2, s2 = attempt(prev_pyr, pts2, Move())
                if m2 is not None and s2 > score:
                    anchor, anchor_move, pts, prev = prev_pyr, prev.after(anchor_move), pts2, Move()
                    m, score = m2, s2
        if m is None or score < 0.25 or not 0.5 < m.scale / prev.scale < 2:
            out.lost_at, out.message = f, f"Lost the shape at frame {f}. Set it by hand there and track again from that frame."
            return out
        inv = _invert(prev)
        speed = m.after(inv)
        # Movement carries on, but a guessed turn or zoom does more harm than good over one frame.
        c = m.apply(pts.mean(0)) - prev.apply(pts.mean(0))
        speed = Move(1.0, 0.0, float(c[0]), float(c[1]))
        prev, prev_pyr = m, pyr
        out.frames.append(f)
        out.moves.append(m.after(anchor_move))
        out.quality.append(min(1.0, score))
        if progress is not None and progress(n) is False:
            out.message = "Stopped"
            return out
    return out


def _invert(m: Move) -> Move:
    inv = Move(1 / m.scale, -m.angle)
    t = inv.apply(np.array([m.x, m.y]))
    return Move(inv.scale, inv.angle, -float(t[0]), -float(t[1]))


def anchor_move_region(mask: np.ndarray, m: Move) -> np.ndarray:
    """``mask`` carried along by ``m``."""
    h, w = mask.shape
    y, x = np.mgrid[:h, :w] + 0.5
    p = _invert(m).apply(np.stack([x, y], -1).reshape(-1, 2))
    return map_coordinates(mask.astype(F), (p[:, 1] - 0.5, p[:, 0] - 0.5), order=0, mode="constant").reshape(h, w) > 0.5


def track_shape(get: Callable[[int], np.ndarray], frames: Iterable[int], params: dict[str, Any], rotation: bool = True, scale: bool = True,
                progress: Callable[[int], bool] | None = None) -> tuple[dict[str, Animated], Track]:
    """Keyframes for a ``matte.shape`` effect that make it follow what it covers on the first frame.

    ``get(frame)`` returns the clip's own picture before the grade, any size (see ``to_gray``).
    ``params`` are the shape's plain values at the first of ``frames``. The keys are at the same frame
    numbers, so pass frames counted from the clip's start. To track backwards pass them in falling
    order. The second result says how well it went, and where it stopped.
    """
    from ..effects import registry
    from ..effects.registry import RenderContext

    frames = list(frames)
    if not frames:
        return {}, Track()

    def gray(f: int) -> np.ndarray:
        a = get(f)
        return a if a.ndim == 2 else to_gray(a)

    first = gray(frames[0])
    h, w = first.shape
    d = registry.get("matte.shape")
    p = d.defaults() | params
    hard = p | {"soft_in": 0.0, "soft_out": 0.02, "strength": 1.0, "invert": False}
    mask = d.cpu(np.zeros((h, w, 4), F), hard, RenderContext(w, h)) > 0.5
    t = follow(lambda f: first if f == frames[0] else gray(f), frames, mask, rotation, scale, progress)
    centre = np.array([p["center"][0] * w, p["center"][1] * h])
    keys: dict[str, list[Keyframe]] = {"center": []}
    if scale:
        keys |= {"width": [], "height": []}
    if rotation:
        keys["rotation"] = []
    for f, m in zip(t.frames, t.moves, strict=True):
        q = m.apply(centre)
        keys["center"].append(Keyframe(f, (float(q[0] / w), float(q[1] / h))))
        if scale:
            keys["width"].append(Keyframe(f, float(p["width"] * m.scale)))
            keys["height"].append(Keyframe(f, float(p["height"] * m.scale)))
        if rotation:
            keys["rotation"].append(Keyframe(f, float(p["rotation"] + degrees(m.angle))))
    return {k: Animated(tuple(sorted(v, key=lambda q: q.frame))) for k, v in keys.items()}, t


def track_point(get: Callable[[int], np.ndarray], frames: Iterable[int], point: tuple[float, float], radius: float = 0.03,
                progress: Callable[[int], bool] | None = None) -> tuple[Animated, Track]:
    """Keyframes for a "point" param (fractions of the picture) that stays on one detail.

    ``radius`` is the size of the area around the point that is looked at, as a part of the picture's height.
    """
    out, t = track_shape(get, frames, {"center": point, "height": radius * 2, "width": radius * 2, "shape": "rectangle"}, False, False, progress)
    return out.get("center", Animated(())), t


def clip_pictures(project: Project, timeline: Timeline, clip: Clip, source, size: tuple[int, int] = (960, 540)) -> Callable[[int], np.ndarray]:
    """The ``get`` for a media clip: its own picture, before effects and grade, at a frame counted from the
    clip's start. ``source`` is a ``media.reader.MediaSource`` or anything with its ``picture``."""
    item = project.media_item(clip.media_id)
    if item is None or item.video is None:
        raise ValueError("Only clips with a picture file can be tracked.")

    def get(frame: int) -> np.ndarray:
        img = source.picture(item.path, item.kind, source_time(clip, frame, timeline.fps), size)
        if img is None:
            raise ValueError(f"{item.name} could not be read at frame {frame}.")
        return img

    return get


def merge_keys(old: Param, new: Animated) -> Animated:
    """``old`` with the frames that ``new`` covers replaced by it. Keys outside stay."""
    if not new.keys or not isinstance(old, Animated):
        return new
    a, b = new.keys[0].frame, new.keys[-1].frame
    return Animated(tuple(sorted((*(k for k in old.keys if not a <= k.frame <= b), *new.keys), key=lambda k: k.frame)))


def smooth_keys(a: Animated, amount: float) -> Animated:
    """Take shake out of tracked keys. ``amount`` is the width of the average in frames, ends stay where they are."""
    if amount <= 0 or len(a.keys) < 3:
        return a
    x = np.array([k.frame for k in a.keys], float)
    v = np.array([k.value if isinstance(k.value, tuple) else (k.value,) for k in a.keys], float)
    w = np.exp(-(((x[:, None] - x[None]) / amount) ** 2) / 2)
    # Each key gets a window as wide as its nearer end allows, so the average is never one-sided.
    room = np.minimum(x - x[0], x[-1] - x)
    w *= np.abs(x[:, None] - x[None]) <= room[:, None] + 1e-6
    s = w @ v / w.sum(1, keepdims=True)
    out = []
    for k, q in zip(a.keys, s, strict=True):
        out.append(Keyframe(k.frame, tuple(map(float, q)) if isinstance(k.value, tuple) else float(q[0]), k.interp, k.out_handle, k.in_handle))
    return Animated(tuple(out))


__all__ = ["Move", "Track", "clip_pictures", "corners", "follow", "merge_keys", "smooth_keys", "to_gray", "track_point", "track_shape"]
