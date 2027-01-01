"""Parameter values that may be constant or animated with keyframes.

Every animatable number, colour or point in a project is a ``Param``: either a plain
value or an :class:`Animated`. Read one with :func:`evaluate`, never directly.
Keyframe positions are in timeline frames relative to the start of the owning clip.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace
from typing import Any

Interp = str  # "linear" | "hold" | "bezier"


@dataclass(frozen=True, slots=True)
class Keyframe:
    frame: float
    value: Any
    interp: Interp = "linear"  # shape of the segment that STARTS at this key
    # Bezier handles as fractions of the segment: (x 0..1, y where 0 is this value and 1 the next).
    out_handle: tuple[float, float] = (0.33, 0.0)
    in_handle: tuple[float, float] = (0.67, 1.0)  # handle arriving at the NEXT key


@dataclass(frozen=True, slots=True)
class Animated:
    keys: tuple[Keyframe, ...]

    def shifted(self, delta: float) -> Animated:
        return Animated(tuple(replace(k, frame=k.frame + delta) for k in self.keys))

    def scaled(self, factor: float) -> Animated:
        return Animated(tuple(replace(k, frame=k.frame * factor) for k in self.keys))


Param = Any  # float | int | bool | str | tuple[float, ...] | Animated


def is_animated(p: Param) -> bool:
    return isinstance(p, Animated)


def _bez(a: float, b: float, t: float) -> float:
    u = 1 - t
    return 3 * u * u * t * a + 3 * u * t * t * b + t * t * t


def _ease(k: Keyframe, x: float) -> float:
    if k.interp == "hold":
        return 0.0
    if k.interp != "bezier":
        return x
    x1 = min(max(k.out_handle[0], 0.0), 1.0)
    x2 = min(max(k.in_handle[0], 0.0), 1.0)
    lo, hi = 0.0, 1.0
    for _ in range(32):
        mid = (lo + hi) / 2
        if _bez(x1, x2, mid) < x:
            lo = mid
        else:
            hi = mid
    return _bez(k.out_handle[1], k.in_handle[1], (lo + hi) / 2)


def _lerp(a: Any, b: Any, t: float) -> Any:
    if isinstance(a, bool) or isinstance(a, str):
        return a
    if isinstance(a, (tuple, list)):
        return tuple(_lerp(x, y, t) for x, y in zip(a, b, strict=False))
    return a + (b - a) * t


def evaluate(p: Param, frame: float) -> Any:
    """Value of ``p`` at ``frame`` (relative to the clip start)."""
    if not isinstance(p, Animated):
        return p
    keys = p.keys
    if not keys:
        return 0.0
    if frame <= keys[0].frame:
        return keys[0].value
    if frame >= keys[-1].frame:
        return keys[-1].value
    i = bisect_right([k.frame for k in keys], frame) - 1
    a, b = keys[i], keys[i + 1]
    span = b.frame - a.frame
    x = (frame - a.frame) / span if span > 0 else 1.0
    return _lerp(a.value, b.value, _ease(a, x))


def set_key(p: Param, frame: float, value: Any, interp: Interp = "linear") -> Animated:
    """Return ``p`` with a key at ``frame``, keeping an existing key's interpolation."""
    keys = list(p.keys) if isinstance(p, Animated) else []
    for i, k in enumerate(keys):
        if abs(k.frame - frame) < 1e-6:
            keys[i] = replace(k, value=value)
            return Animated(tuple(keys))
    keys.append(Keyframe(frame, value, interp))
    keys.sort(key=lambda k: k.frame)
    return Animated(tuple(keys))


def remove_key(p: Param, frame: float) -> Param:
    """Return ``p`` without the key at ``frame``; the last key removed leaves a constant."""
    if not isinstance(p, Animated):
        return p
    keys = tuple(k for k in p.keys if abs(k.frame - frame) >= 1e-6)
    return Animated(keys) if keys else (p.keys[0].value if p.keys else 0.0)


def set_value(p: Param, frame: float, value: Any) -> Param:
    """What an inspector edit does: key an animated param, replace a constant one."""
    return set_key(p, frame, value) if isinstance(p, Animated) else value


def map_params(params: dict[str, Param], fn) -> dict[str, Param]:
    """Apply ``fn`` to every Animated in a params dict, returning a new dict."""
    return {k: fn(v) if isinstance(v, Animated) else v for k, v in params.items()}
