"""Keyframe edits as pure functions, and the list of animated parameters of a clip or track.

Keys are named by their index in ``Animated.keys``. Functions that move keys also return the new
indexes of the moved ones, so a selection can follow them.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from ...effects import registry
from ...effects.registry import ParamDef
from ...model.ops_core import add_key_on_curve
from ...model.params import Animated, Keyframe, Param, evaluate
from ...model.types import Clip, EffectInstance, Timeline, Track, Transition
from ..widgets.paths import find_owner, get_path, update_param

# id -> (label, interp, out handle, in handle). The shape is that of the movement after the key.
SHAPES: dict[str, tuple[str, str, tuple[float, float], tuple[float, float]]] = {
    "linear": ("Straight", "linear", (0.33, 0.0), (0.67, 1.0)),
    "hold": ("Hold", "hold", (0.33, 0.0), (0.67, 1.0)),
    "ease_in": ("Start slowly", "bezier", (0.55, 0.0), (0.85, 0.85)),
    "ease_out": ("End slowly", "bezier", (0.15, 0.15), (0.45, 1.0)),
    "ease": ("Start and end slowly", "bezier", (0.42, 0.0), (0.58, 1.0)),
}


def _rebuild(keys: Sequence[Keyframe], moved: Collection[int]) -> tuple[Animated, frozenset[int]]:
    """Sort keys and drop a still one where a moved one landed. ``moved`` are indexes into ``keys``."""
    best: dict[float, tuple[bool, Keyframe]] = {}
    for i, k in enumerate(keys):
        f = round(k.frame, 6)
        if f not in best or (i in moved) >= best[f][0]:
            best[f] = (i in moved, k)
    order = sorted(best.values(), key=lambda x: x[1].frame)
    return Animated(tuple(k for _m, k in order)), frozenset(i for i, (m, _k) in enumerate(order) if m)


def _limit(v: float, lo: float | None, hi: float | None) -> float:
    if lo is not None:
        v = max(lo, v)
    return min(hi, v) if hi is not None else v


def shift_value(value: Any, change: float, part: int | None = None, lo: float | None = None, hi: float | None = None) -> Any:
    """``value`` plus ``change``, for all parts of a colour or point or only for ``part``."""
    if isinstance(value, tuple):
        return tuple(_limit(v + change, lo, hi) if part is None or i == part else v for i, v in enumerate(value))
    new = _limit(value + change, lo, hi)
    return round(new) if isinstance(value, int) and not isinstance(value, bool) else new


def move_keys(a: Animated, keys: Collection[int], frames: float = 0, value: float = 0.0, part: int | None = None,
              lo: float | None = None, hi: float | None = None) -> tuple[Animated, frozenset[int]]:
    """Move keys in time and value. A moved key replaces a still one it lands on."""
    out = [replace(k, frame=k.frame + frames, value=shift_value(k.value, value, part, lo, hi) if value else k.value) if i in keys else k
           for i, k in enumerate(a.keys)]
    return _rebuild(out, frozenset(keys))


def scale_keys(a: Animated, keys: Collection[int], pivot: float, factor: float) -> tuple[Animated, frozenset[int]]:
    """Stretch or squeeze keys in time around ``pivot``. They stay on whole frames."""
    out = [replace(k, frame=round(pivot + (k.frame - pivot) * factor)) if i in keys else k for i, k in enumerate(a.keys)]
    return _rebuild(out, frozenset(keys))


def delete_keys(a: Animated, keys: Collection[int]) -> Param:
    """Without these keys. When none are left the value of the first removed one stays."""
    left = tuple(k for i, k in enumerate(a.keys) if i not in keys)
    if left or not a.keys:
        return Animated(left)
    return a.keys[min(keys)].value


def set_shape(a: Animated, keys: Collection[int], shape: str) -> Animated:
    """Give the segments after these keys a shape. The last key on its own means the segment before it."""
    _label, interp, out_h, in_h = SHAPES[shape]
    last = len(a.keys) - 1
    keys = {last - 1} if set(keys) == {last} and last > 0 else set(keys)
    return Animated(tuple(replace(k, interp=interp, out_handle=out_h, in_handle=in_h) if i in keys else k for i, k in enumerate(a.keys)))


def shape_of(k: Keyframe) -> str:
    """The name of the key's shape, or "custom"."""
    if k.interp in ("linear", "hold"):
        return k.interp
    for name, (_l, interp, o, i) in SHAPES.items():
        if interp == "bezier" and all(abs(x - y) < 1e-3 for x, y in zip((*k.out_handle, *k.in_handle), (*o, *i), strict=True)):
            return name
    return "custom"


def set_handle(a: Animated, key: int, side: str, pos: tuple[float, float]) -> Animated:
    """Move one bezier handle of the segment after ``key``: side "out" is at the key, "in" at the next one."""
    x, y = min(max(pos[0], 0.0), 1.0), min(max(pos[1], -4.0), 5.0)
    k = a.keys[key]
    if k.interp != "bezier":
        k = replace(k, interp="bezier", out_handle=(1 / 3, 1 / 3), in_handle=(2 / 3, 2 / 3))
    k = replace(k, **{"out_handle" if side == "out" else "in_handle": (x, y)})
    return Animated(a.keys[:key] + (k,) + a.keys[key + 1 :])


def insert_key(a: Animated, frame: float) -> tuple[Animated, int]:
    """A new key on the curve, which keeps its shape. Returns the key's index too."""
    new = add_key_on_curve(a, frame)
    return new, min(range(len(new.keys)), key=lambda i: abs(new.keys[i].frame - frame))


def snap(frame: float, targets: Collection[float], reach: float) -> float:
    """The nearest target within ``reach`` frames, else the nearest whole frame."""
    best = min(targets, key=lambda t: abs(t - frame), default=None)
    return best if best is not None and abs(best - frame) <= reach else round(frame)


def snap_shift(frames: Collection[float], shift: float, targets: Collection[float], reach: float) -> float:
    """The shift nearest to ``shift`` that puts one of the moved ``frames`` on a target."""
    best = None
    for f in frames:
        for t in targets:
            d = t - f
            if abs(d - shift) <= reach and (best is None or abs(d - shift) < abs(best - shift)):
                best = d
    return best if best is not None else round(shift)


def curve_points(a: Animated, part: int | None = None, steps: int = 24) -> list[tuple[float, float]]:
    """(frame, value) points that draw the curve between its first and last key."""
    def pick(v):
        return float(v[part]) if isinstance(v, tuple) else float(v)

    out: list[tuple[float, float]] = []
    for k, n in zip(a.keys, a.keys[1:], strict=False):
        out.append((k.frame, pick(k.value)))
        if k.interp == "hold":
            out.append((n.frame, pick(k.value)))
        elif k.interp == "bezier":
            span = n.frame - k.frame
            out += [(k.frame + span * i / steps, pick(evaluate(a, k.frame + span * i / steps))) for i in range(1, steps)]
    if a.keys:
        out.append((a.keys[-1].frame, pick(a.keys[-1].value)))
    return out


# ---------------------------------------------------------------- lanes


@dataclass(frozen=True, slots=True)
class Lane:
    """One animated parameter."""

    owner_id: str
    path: tuple
    section: str
    label: str
    param: Animated
    offset: int  # timeline frame of the owner's frame 0
    d: ParamDef | None = None
    length: int = 0  # frames of the owner, 0 for a track

    @property
    def key(self) -> tuple:
        return self.owner_id, self.path

    @property
    def parts(self) -> int:
        """How many numbers a value holds."""
        v = self.param.keys[0].value if self.param.keys else 0.0
        return len(v) if isinstance(v, tuple) else 1

    @property
    def limits(self) -> tuple[float | None, float | None]:
        return (self.d.min, self.d.max) if self.d and self.d.kind in ("float", "int", "point") else (0.0, 1.0) if self.d and self.d.kind == "color" else (None, None)


def _n(label: str, lo: float, hi: float, unit: str = "", step: float = 0.01) -> ParamDef:
    return ParamDef(label.lower(), label, "float", 0.0, lo, hi, step, unit)


_FAR = 100_000.0
CLIP_LANES: tuple[tuple[tuple, str, ParamDef], ...] = (
    *((("transform", p), "Transform", d) for p, d in (
        ("x", _n("Position X", -_FAR, _FAR, "px", 1)), ("y", _n("Position Y", -_FAR, _FAR, "px", 1)),
        ("scale_x", _n("Scale X", -100, 100, "%")), ("scale_y", _n("Scale Y", -100, 100, "%")),
        ("rotation", _n("Rotation", -36000, 36000, "deg", 0.1)), ("anchor_x", _n("Anchor X", -_FAR, _FAR, "px", 1)),
        ("anchor_y", _n("Anchor Y", -_FAR, _FAR, "px", 1)))),
    *((("transform", f"crop_{p}"), "Crop", _n(f"Crop {p}", 0, 1, "%")) for p in ("left", "right", "top", "bottom")),
    (("transform", "crop_soft"), "Crop", _n("Crop softness", 0, 2000, "px", 1)),
    (("opacity",), "Opacity", _n("Opacity", 0, 1, "%")),
    (("speed",), "Speed", _n("Speed", -100, 100, "%")),
    (("audio", "gain_db"), "Sound", _n("Volume", -100, 24, "dB", 0.1)),
    (("audio", "pan"), "Sound", _n("Pan", -1, 1, "%")),
)


def _effect_lanes(e: EffectInstance | None, path: tuple, owner_id: str, offset: int, length: int, prefix: str = "") -> Iterator[Lane]:
    if e is None:
        return
    d = registry.get(e.type)
    for pid, v in e.params.items():
        if isinstance(v, Animated) and v.keys:
            p = d.param(pid) if d else None
            yield Lane(owner_id, (*path, pid), prefix + (d.name if d else e.type), p.label if p else pid, v, offset, p, length)


def clip_lanes(clip: Clip) -> list[Lane]:
    out = []
    for path, section, d in CLIP_LANES:
        v = get_path(clip, path)
        if isinstance(v, Animated) and v.keys:
            out.append(Lane(clip.id, path, section, d.label, v, clip.start, d, clip.duration))
    at = (clip.id, clip.start, clip.duration)
    out += _effect_lanes(clip.generator, ("generator",), *at)
    for e in clip.effects:
        out += _effect_lanes(e, ("effects", e.id), *at)
    for i, n in enumerate(clip.grade.nodes):
        name = f"{n.label or f'Node {i + 1}'}: "
        for kind in ("effects", "matte"):
            for e in getattr(n, kind):
                out += _effect_lanes(e, ("grade", n.id, kind, e.id), *at, name)
    return out


def track_lanes(t: Track) -> list[Lane]:
    out = [Lane(t.id, (p,), f"Track {t.name}", label, v, 0, d) for p, label, d in (
        ("gain_db", "Volume", CLIP_LANES[-2][2]), ("pan", "Pan", CLIP_LANES[-1][2]))
        if isinstance(v := getattr(t, p), Animated) and v.keys]
    for e in t.effects:
        out += _effect_lanes(e, ("effects", e.id), t.id, 0, 0, f"Track {t.name}: ")
    return out


def lanes_for(tl: Timeline | None, clip: Clip | None, track_ids: Collection[str] = (), transition_id: str = "") -> list[Lane]:
    """The lanes of a clip, of the sound linked to it, and of the tracks they are on when those are animated."""
    if tl is None:
        return []
    out: list[Lane] = []
    if transition_id:
        _t, x = find_owner(tl, transition_id)
        if isinstance(x, Transition):
            out += _effect_lanes(EffectInstance(x.type, x.params), (), x.id, x.start, x.duration)
    clips = [clip] if clip else []
    if clip and clip.link_id:
        clips += [c for t in tl.tracks for c in t.clips if c.link_id == clip.link_id and c.id != clip.id]
    for c in clips:
        out += clip_lanes(c)
    ids = {c.id for c in clips}
    for t in tl.tracks:
        if t.id in track_ids or any(c.id in ids for c in t.clips):
            out += track_lanes(t)
    return out


def set_lane(tl: Timeline, lane: Lane, value: Param) -> Timeline:
    return update_param(tl, lane.owner_id, lane.path, lambda _p: value)


# ---------------------------------------------------------------- copying


@dataclass(frozen=True, slots=True)
class CopiedLane:
    path: tuple
    effect: str  # the type of the effect it came from, "" for the clip's own settings
    kind: str
    keys: tuple[Keyframe, ...]  # frames count from the first copied key of all lanes


@dataclass(frozen=True, slots=True)
class CopiedKeys:
    lanes: tuple[CopiedLane, ...] = field(default=())


def _effect_type(tl: Timeline, lane: Lane) -> str:
    if len(lane.path) < 2 or lane.path[0] in ("transform", "audio"):
        return ""
    e = get_path(find_owner(tl, lane.owner_id)[1], lane.path[:-1])
    return e.type if isinstance(e, EffectInstance) else ""


def _kind(d: ParamDef | None) -> str:
    return "number" if d is None or d.kind in ("float", "int") else d.kind


def copy_keys(tl: Timeline, chosen: Sequence[tuple[Lane, Collection[int]]]) -> CopiedKeys:
    first = min((lane.offset + lane.param.keys[i].frame for lane, keys in chosen for i in keys), default=0)
    return CopiedKeys(tuple(
        CopiedLane(lane.path, _effect_type(tl, lane), _kind(lane.d),
                   tuple(replace(lane.param.keys[i], frame=lane.offset + lane.param.keys[i].frame - first) for i in sorted(keys)))
        for lane, keys in chosen if keys))


def _target_path(owner: Any, c: CopiedLane) -> tuple | None:
    """Where copied keys belong on another clip: the same setting, or the same setting of the same effect."""
    if get_path(owner, c.path) is not None:
        e = get_path(owner, c.path[:-1]) if c.effect else None
        if not c.effect or getattr(e, "type", "") == c.effect:
            return c.path
    if c.effect:
        if getattr(getattr(owner, "generator", None), "type", None) == c.effect:
            return ("generator", c.path[-1])
        for e in getattr(owner, "effects", ()):
            if e.type == c.effect:
                return ("effects", e.id, c.path[-1])
    return None


def merge_keys(p: Param, keys: Sequence[Keyframe], shift: float) -> tuple[Animated, frozenset[int]]:
    old = list(p.keys) if isinstance(p, Animated) else []
    new = [replace(k, frame=k.frame + shift) for k in keys]
    return _rebuild(old + new, frozenset(range(len(old), len(old) + len(new))))


def paste_keys(tl: Timeline, data: CopiedKeys, owner_ids: Sequence[str], frame: int, onto: Lane | None = None) -> Timeline:
    """Paste at timeline ``frame``. One copied lane may go ``onto`` another lane of the same kind."""
    if onto is not None and len(data.lanes) == 1 and data.lanes[0].kind == _kind(onto.d):
        lo, hi = onto.limits
        keys = [replace(k, value=shift_value(k.value, 0.0, None, lo, hi)) for k in data.lanes[0].keys]
        return update_param(tl, onto.owner_id, onto.path, lambda p: merge_keys(p, keys, frame - onto.offset)[0])
    for i in owner_ids:
        for c in data.lanes:
            owner = find_owner(tl, i)[1]
            path = _target_path(owner, c) if owner is not None else None
            if path is not None:
                shift = frame - (owner.start if isinstance(owner, (Clip, Transition)) else 0)
                tl = update_param(tl, i, path, lambda p, c=c, shift=shift: merge_keys(p, c.keys, shift)[0])
    return tl
