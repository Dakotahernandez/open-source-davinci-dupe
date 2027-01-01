"""Finds and replaces one parameter anywhere in a timeline, by owner id and path.

The owner is a clip, transition or track id, or "" for the timeline itself. Paths:

  ("opacity",)  ("transform", "x")  ("audio", "gain_db")  ("gain_db",)
  ("effects", effect id or index, param id)          ("generator", param id)
  ("grade", node id, "effects" or "matte", effect id or index, param id)
  ("master_effects", effect id, param id)            (param id,) on a transition

Nothing here knows about widgets, so every edit can be tested without a window.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any

from ...effects import registry
from ...model.types import Clip, EffectInstance, Grade, Timeline, Track, Transition, replace_track

Path = tuple  # of str and int
Owner = Clip | Transition | Track | Timeline

_missing = object()


# The timeline on screen with everything in it by id. Rows ask for the same few owners all the time.
_shown: tuple[Timeline | None, dict[str, tuple[Track | None, Owner]]] = (None, {})


def index(tl: Timeline | None) -> None:
    """Make ``find_owner`` quick for this timeline. It costs one walk, so it is for the one on screen."""
    global _shown
    if tl is not None and _shown[0] is not tl:
        d: dict[str, tuple[Track | None, Owner]] = {}
        for t in tl.tracks:
            d[t.id] = None, t
            for x in (*t.clips, *t.transitions):
                d[x.id] = t, x
        _shown = tl, d


def find_owner(tl: Timeline | None, owner_id: str) -> tuple[Track | None, Owner | None]:
    """The track holding the owner (None for a track or the timeline) and the owner."""
    if tl is None:
        return None, None
    if owner_id in ("", tl.id):
        return None, tl
    if _shown[0] is tl:
        return _shown[1].get(owner_id, (None, None))
    for t in tl.tracks:
        if t.id == owner_id:
            return None, t
        for c in t.clips:
            if c.id == owner_id:
                return t, c
        for x in t.transitions:
            if x.id == owner_id:
                return t, x
    return None, None


def is_locked(tl: Timeline | None, owner_id: str) -> bool:
    track, owner = find_owner(tl, owner_id)
    return bool(track and track.locked) or (isinstance(owner, Track) and owner.locked)


def local_frame(owner: Owner | None, frame: int) -> int:
    """Timeline ``frame`` as the frame number this owner's keys use."""
    return frame - owner.start if isinstance(owner, (Clip, Transition)) else frame


def _index(items: tuple, key: Any) -> int:
    if isinstance(key, int):
        return key if 0 <= key < len(items) else -1
    return next((i for i, x in enumerate(items) if x.id == key), -1)


def get_path(obj: Any, path: Path) -> Any:
    """The value at ``path``, or None when some part of it is gone. Effect defaults are filled in."""
    for i, key in enumerate(path):
        if obj is None:
            return None
        if isinstance(obj, tuple):
            n = _index(obj, key)
            obj = obj[n] if n >= 0 else None
        elif isinstance(obj, (EffectInstance, Transition)):
            v = obj.params.get(key, _missing)
            if v is _missing:
                d = registry.get(obj.type)
                p = d.param(key) if d else None
                v = p.default if p else None
            return v if i == len(path) - 1 else None
        elif isinstance(obj, Grade) and key not in ("nodes", "enabled"):
            n = _index(obj.nodes, key)
            obj = obj.nodes[n] if n >= 0 else None
        else:
            obj = getattr(obj, key, None)
    return obj


def update_path(obj: Any, path: Path, fn: Callable[[Any], Any]) -> Any:
    """``obj`` with ``fn`` applied at ``path``. The same object comes back when nothing changed."""
    if not path:
        return fn(obj)
    key, rest = path[0], path[1:]
    if obj is None:
        return None
    if isinstance(obj, tuple):
        n = _index(obj, key)
        if n < 0:
            return obj
        new = update_path(obj[n], rest, fn)
        return obj if new is obj[n] else obj[:n] + ((new,) if new is not None else ()) + obj[n + 1 :]
    if isinstance(obj, (EffectInstance, Transition)):
        if rest:
            return obj
        old = get_path(obj, (key,))
        new = fn(old)
        if new is old or (type(new) is type(old) and new == old):
            return obj
        return replace(obj, params={**obj.params, key: new})
    if isinstance(obj, Grade) and key not in ("nodes", "enabled"):
        nodes = update_path(obj.nodes, path, fn)
        return obj if nodes is obj.nodes else replace(obj, nodes=nodes)
    if not dataclasses.is_dataclass(obj) or not hasattr(obj, key):
        return obj
    old = getattr(obj, key)
    new = update_path(old, rest, fn)
    return obj if new is old or (type(new) is type(old) and new == old) else replace(obj, **{key: new})


def update_owner(tl: Timeline, owner_id: str, fn: Callable[[Owner], Owner]) -> Timeline:
    """Replace a clip, transition, track or the timeline itself. Locked tracks stay as they are."""
    track, owner = find_owner(tl, owner_id)
    if owner is None or is_locked(tl, owner_id):
        return tl
    new = fn(owner)
    if new is owner:
        return tl
    if isinstance(owner, Timeline):
        return new
    if isinstance(owner, Track):
        return replace_track(tl, new)
    if isinstance(owner, Clip):
        clips = tuple(sorted((new if c.id == owner_id else c for c in track.clips), key=lambda c: c.start))
        return replace_track(tl, replace(track, clips=clips))
    return replace_track(tl, replace(track, transitions=tuple(new if x.id == owner_id else x for x in track.transitions)))


def update_owners(tl: Timeline, owner_ids: Iterable[str], fn: Callable[[Owner], Owner]) -> Timeline:
    """``update_owner`` for many. Clips change in one pass, so a slider can hold thousands of them."""
    ids = set(owner_ids)
    tracks = []
    for t in tl.tracks:
        if not t.locked and any(c.id in ids for c in t.clips):
            clips = tuple(fn(c) if c.id in ids else c for c in t.clips)
            ids.difference_update(c.id for c in t.clips)
            if any(a is not b for a, b in zip(clips, t.clips, strict=True)):
                t = replace(t, clips=tuple(sorted(clips, key=lambda c: c.start)))
        tracks.append(t)
    if any(a is not b for a, b in zip(tracks, tl.tracks, strict=True)):
        tl = replace(tl, tracks=tuple(tracks))
    for i in ids:  # transitions, tracks and the timeline: never many
        tl = update_owner(tl, i, fn)
    return tl


def update_param(tl: Timeline, owner_id: str, path: Path, fn: Callable[[Any], Any]) -> Timeline:
    return update_owner(tl, owner_id, lambda o: update_path(o, path, fn))
