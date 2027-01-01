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


_fields: dict[type, tuple[str, ...]] = {}


def to_data(obj: Any) -> Any:
    tp = type(obj)
    if obj is None or tp in (str, int, float, bool):
        return obj
    names = _fields.get(tp)
    if names is not None:
        return {n: to_data(getattr(obj, n)) for n in names}
    if isinstance(obj, Fraction):
        return {"$frac": f"{obj.numerator}/{obj.denominator}"}
    if isinstance(obj, Animated):
        return {"$anim": [[k.frame, to_data(k.value), k.interp, list(k.out_handle), list(k.in_handle)] for k in obj.keys]}
    if dataclasses.is_dataclass(obj):
        names = _fields[tp] = tuple(f.name for f in dataclasses.fields(obj))
        return {n: to_data(getattr(obj, n)) for n in names}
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
        return tuple([_plain(x) for x in v])
    return v


_builders: dict[type, dict[str, Any]] = {}  # model type -> field -> what turns its data into a value


def _builder(tp: Any) -> Any:
    """How to read a value of type ``tp``: a function, or a model type to build."""
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin in (typing.Union, pytypes.UnionType):
        inner = [a for a in args if a is not type(None)]
        return _builder(inner[0]) if len(inner) == 1 else _plain
    if dataclasses.is_dataclass(tp):
        return lambda v: _build(tp, v)
    if origin is tuple and args and dataclasses.is_dataclass(args[0]):
        return lambda v: tuple([_build(args[0], x) for x in v]) if isinstance(v, list) else _plain(v)
    return _plain


def _build(tp: type, v: Any) -> Any:
    if v is None:
        return None
    if not isinstance(v, dict):
        return _plain(v)
    b = _builders.get(tp)
    if b is None:
        hints = typing.get_type_hints(tp, vars(T))
        b = _builders[tp] = {f.name: _builder(hints[f.name]) for f in dataclasses.fields(tp)}
    out = {}
    for k, x in v.items():
        fn = b.get(k)
        if fn is not None:
            t = type(x)
            out[k] = x if t is str or t is float or t is int or t is bool else fn(x)
    return tp(**out)


def project_to_data(p: T.Project) -> dict[str, Any]:
    return {"app": "splicewell", "schema": SCHEMA_VERSION, "project": to_data(p)}


def project_from_data(d: dict[str, Any]) -> T.Project:
    if d.get("app") != "splicewell" or "project" not in d:
        raise ValueError("This is not a Splicewell project file.")
    return _build(T.Project, d["project"])


def from_data(tp: type, d: Any) -> Any:
    """Rebuild any model type (for clipboards and presets)."""
    return _builder(tp)(d)
