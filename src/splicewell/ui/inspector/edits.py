"""The inspector's own edits, as pure functions on clips, tracks and timelines."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from ...effects import registry
from ...model.params import Animated, Keyframe, evaluate
from ...model.serialize import from_data, to_data
from ...model.types import Clip, EffectInstance, Timeline, Track, Transform, Transition, new_id
from ..widgets.paths import update_owner

EFFECTS_MIME = "application/x-splicewell-effects"

# ---------------------------------------------------------------- effect stacks. An owner is a clip or a track.


def edit_effects(tl: Timeline, ids: Sequence[str], fn: Callable[[tuple[EffectInstance, ...]], tuple[EffectInstance, ...]]) -> Timeline:
    for i in ids:
        def go(o):
            new = fn(o.effects)
            return o if new == o.effects else replace(o, effects=new)
        tl = update_owner(tl, i, go)
    return tl


def move_effect(effects: tuple, old: int, new: int) -> tuple:
    """Take the effect at ``old`` and put it before the one now at ``new`` (which may be the end)."""
    if not 0 <= old < len(effects) or new in (old, old + 1):
        return effects
    rest = effects[:old] + effects[old + 1 :]
    at = new - 1 if new > old else new
    return rest[:at] + (effects[old],) + rest[at:]


def remove_effect(effects: tuple, index: int) -> tuple:
    return effects[:index] + effects[index + 1 :]


def replace_effect(effects: tuple, index: int, fn: Callable[[EffectInstance], EffectInstance]) -> tuple:
    return tuple(fn(e) if i == index else e for i, e in enumerate(effects))


def fresh(effects: Sequence[EffectInstance]) -> tuple[EffectInstance, ...]:
    """The same effects with new ids, for a copy."""
    return tuple(replace(e, id=new_id()) for e in effects)


def effects_to_json(effects: Sequence[EffectInstance]) -> str:
    return json.dumps([to_data(e) for e in effects])


def effects_from_json(text: str) -> tuple[EffectInstance, ...]:
    """Empty when the text is not a list of effects."""
    try:
        data = json.loads(text)
        out = tuple(from_data(EffectInstance, d) for d in data if isinstance(d, dict) and isinstance(d.get("type"), str))
        return fresh(out)
    except (ValueError, TypeError, KeyError, AttributeError):
        return ()


# ---------------------------------------------------------------- resets


def reset_fields(obj: Any, names: Sequence[str]) -> Any:
    """``obj`` with these dataclass fields back at the defaults of its type."""
    blank = {Transform: Transform()}.get(type(obj)) or (Clip("", "", "", 0, 1) if isinstance(obj, Clip) else type(obj)())
    change = {n: getattr(blank, n) for n in names if getattr(obj, n) != getattr(blank, n)}
    return replace(obj, **change) if change else obj


TRANSFORM = ("x", "y", "scale_x", "scale_y", "rotation", "anchor_x", "anchor_y", "flip_h", "flip_v", "fit")
CROP = ("crop_left", "crop_right", "crop_top", "crop_bottom", "crop_soft")


def reset_transform(clip: Clip, names: Sequence[str] = TRANSFORM) -> Clip:
    t = reset_fields(clip.transform, names)
    return clip if t is clip.transform else replace(clip, transform=t)


# ---------------------------------------------------------------- speed ramps

RAMPS: tuple[tuple[str, str], ...] = (
    ("ease_in", "Speed up"), ("ease_out", "Slow down"), ("dip", "Slow in the middle"), ("burst", "Fast in the middle"),
    ("pulse", "Fast, slow, fast, slow"),
)
_SHAPES = {
    "ease_in": ((0, 0.4), (1, 2.0)), "ease_out": ((0, 2.0), (1, 0.4)), "dip": ((0, 1.6), (0.35, 0.3), (0.65, 0.3), (1, 1.6)),
    "burst": ((0, 0.5), (0.35, 2.4), (0.65, 2.4), (1, 0.5)), "pulse": ((0, 2.0), (0.33, 0.5), (0.66, 2.0), (1, 0.5)),
}


def mean_speed(speed: Any, duration: int) -> float:
    """The average over the clip: source frames used for each frame shown."""
    if not isinstance(speed, Animated):
        return float(speed)
    n = max(1, duration)
    return sum(evaluate(speed, f) for f in range(n)) / n


def ramp(kind: str, duration: int, mean: float = 1.0) -> Animated:
    """A smooth ramp that uses the same stretch of the source as a constant ``mean`` speed."""
    last = max(1, duration - 1)
    ease = dict(interp="bezier", out_handle=(0.42, 0.0), in_handle=(0.58, 1.0))
    keys = tuple(Keyframe(round(x * last), v, **ease) for x, v in _SHAPES[kind])
    keys = tuple(k for i, k in enumerate(keys) if i == 0 or k.frame > keys[i - 1].frame)
    k = mean / (mean_speed(Animated(keys), duration) or 1.0)
    return Animated(tuple(replace(x, value=round(x.value * k, 6)) for x in keys))


def reversed_speed(speed: Any) -> Any:
    if isinstance(speed, Animated):
        return Animated(tuple(replace(k, value=-k.value) for k in speed.keys))
    return -speed


def is_reversed(speed: Any) -> bool:
    return evaluate(speed, 0) < 0


# ---------------------------------------------------------------- transitions


def cut_of(track: Track, tr: Transition) -> int | None:
    """The timeline frame of the cut (or clip edge) this transition sits on."""
    b = next((c for c in track.clips if c.id == tr.clip_b), None)
    if b is not None:
        return b.start
    a = next((c for c in track.clips if c.id == tr.clip_a), None)
    return a.end if a is not None else None


def alignment(track: Track, tr: Transition) -> str:
    """"center", "start" (begins at the cut), "end" (ends at the cut) or "custom"."""
    cut = cut_of(track, tr)
    if cut is None:
        return "custom"
    if tr.start == cut:
        return "start"
    if tr.end == cut:
        return "end"
    return "center" if abs(tr.start - (cut - tr.duration // 2)) <= 1 else "custom"


def set_transition_type(tr: Transition, type_: str) -> Transition:
    """Another look. Settings that both have by the same name are kept."""
    if type_ == tr.type:
        return tr
    d = registry.get(type_)
    keep = {p.id for p in d.params} if d else set()
    return replace(tr, type=type_, params={k: v for k, v in tr.params.items() if k in keep})


# ---------------------------------------------------------------- attributes

# (parts of model.ops.ATTRIBUTES, label), in the order the paste box lists them
ATTRIBUTE_GROUPS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("transform",), "Position, scale and rotation"), (("crop",), "Crop"), (("opacity", "blend"), "Opacity and blend mode"),
    (("fades",), "Picture fades"), (("effects",), "Effects"), (("grade",), "Grade"), (("speed",), "Speed"),
    (("volume", "pan"), "Volume and pan"), (("audio_fades",), "Sound fades"),
)


def parts_in(clip: Clip, sound: bool) -> set[str]:
    """The attributes of a copied clip that differ from a new clip's, so are worth pasting."""
    blank, a = Clip("", clip.kind, "", 0, 1), clip.audio
    tests = {"volume": a.gain_db != 0, "pan": a.pan != 0, "audio_fades": bool(a.fade_in or a.fade_out)} if sound else {
        "transform": reset_transform(clip) is not clip, "crop": reset_transform(clip, CROP) is not clip,
        "opacity": clip.opacity != 1.0, "blend": clip.blend_mode != "normal", "fades": bool(clip.fade_in or clip.fade_out),
        "grade": bool(clip.grade.nodes),
    }
    tests["effects"] = bool(clip.effects)
    tests["speed"] = clip.speed != blank.speed
    return {k for k, v in tests.items() if v}
