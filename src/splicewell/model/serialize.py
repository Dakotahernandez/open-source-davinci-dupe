"""Project <-> plain JSON data. Unknown keys are ignored so newer files still open."""

from __future__ import annotations

import dataclasses
import types as pytypes
import typing
from fractions import Fraction
from typing import Any

from . import types as T
from .params import Animated, Keyframe

SCHEMA_VERSION = 1


def to_data(obj: Any) -> Any:
    if isinstance(obj, Fraction):
        return {"$frac": f"{obj.numerator}/{obj.denominator}"}
    if isinstance(obj, Animated):
        return {"$anim": [[k.frame, to_data(k.value), k.interp, list(k.out_handle), list(k.in_handle)] for k in obj.keys]}
    if dataclasses.is_dataclass(obj):
        return {f.name: to_data(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): to_data(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [to_data(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):  # numpy scalar
        return obj.item()
    return obj


def _plain(v: Any) -> Any:
    if isinstance(v, dict):
        if "$frac" in v:
            return Fraction(v["$frac"])
        if "$anim" in v:
            return Animated(tuple(Keyframe(k[0], _plain(k[1]), k[2], tuple(k[3]), tuple(k[4])) for k in v["$anim"]))
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, list):
        return tuple(_plain(x) for x in v)
    return v


_hints: dict[type, dict[str, Any]] = {}


def _build(tp: Any, v: Any) -> Any:
    if v is None:
        return None
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin in (typing.Union, pytypes.UnionType):
        inner = [a for a in args if a is not type(None)]
        return _build(inner[0], v) if len(inner) == 1 else _plain(v)
    if dataclasses.is_dataclass(tp) and isinstance(v, dict):
        hints = _hints.setdefault(tp, typing.get_type_hints(tp, vars(T)))
        return tp(**{f.name: _build(hints[f.name], v[f.name]) for f in dataclasses.fields(tp) if f.name in v})
    if origin is tuple and isinstance(v, list) and args and dataclasses.is_dataclass(args[0]):
        return tuple(_build(args[0], x) for x in v)
    return _plain(v)


def project_to_data(p: T.Project) -> dict[str, Any]:
    return {"app": "splicewell", "schema": SCHEMA_VERSION, "project": to_data(p)}


def project_from_data(d: dict[str, Any]) -> T.Project:
    if d.get("app") != "splicewell" or "project" not in d:
        raise ValueError("This is not a Splicewell project file.")
    return _build(T.Project, d["project"])


def from_data(tp: type, d: Any) -> Any:
    """Rebuild any model type (for clipboards and presets)."""
    return _build(tp, d)
