"""Every file a project leans on: media, proxies, and files that effects read, such as LUTs."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import replace

from ..effects import registry
from ..model.types import EffectInstance, Grade, MediaItem, Project
from .store import media_exists


def map_effects(project: Project, fn: Callable[[EffectInstance], EffectInstance]) -> Project:
    """``fn`` applied to every effect in the project. What does not change stays the same object."""

    def many(xs: tuple[EffectInstance, ...]) -> tuple[EffectInstance, ...]:
        new = tuple([fn(x) for x in xs])
        return xs if all(a is b for a, b in zip(xs, new, strict=True)) else new

    def change(o, **kw):
        kw = {k: v for k, v in kw.items() if v is not getattr(o, k)}
        return replace(o, **kw) if kw else o

    def grade(g: Grade) -> Grade:
        nodes = tuple([change(n, effects=many(n.effects), matte=many(n.matte)) for n in g.nodes])
        return g if all(a is b for a, b in zip(g.nodes, nodes, strict=True)) else replace(g, nodes=nodes)

    def clip(c):
        return change(c, effects=many(c.effects), grade=grade(c.grade), generator=fn(c.generator) if c.generator else None)

    def same(old, new):
        return old if all(a is b for a, b in zip(old, new, strict=True)) else new

    tls = tuple([change(t, tracks=same(t.tracks, tuple([
        change(k, clips=same(k.clips, tuple([clip(c) for c in k.clips])), effects=many(k.effects)) for k in t.tracks])),
        master_effects=many(t.master_effects), grade=grade(t.grade)) for t in project.timelines])
    stills = tuple([change(s, grade=grade(s.grade)) for s in project.stills])
    return change(project, timelines=same(project.timelines, tls), stills=same(project.stills, stills))


def _file_params(e: EffectInstance) -> list[str]:
    d = registry.get(e.type)
    return [p.id for p in d.params if p.kind == "file" and isinstance(e.params.get(p.id), str) and e.params[p.id]] if d else []


def effect_files(project: Project) -> list[str]:
    """Paths named by effects, each once."""
    out: dict[str, None] = {}

    def look(e: EffectInstance) -> EffectInstance:
        for k in _file_params(e):
            out[e.params[k]] = None
        return e

    map_effects(project, look)
    return list(out)


def with_paths(project: Project, new: dict[str, str]) -> Project:
    """The project with each path in ``new`` swapped, in media, proxies and effects."""
    media = tuple([replace(m, path=new.get(m.path, m.path), proxy_path=new.get(m.proxy_path, m.proxy_path))
                   if m.path in new or m.proxy_path in new else m for m in project.media])

    def fix(e: EffectInstance) -> EffectInstance:
        hits = {k: new[e.params[k]] for k in _file_params(e) if e.params[k] in new}
        return replace(e, params=e.params | hits) if hits else e

    return map_effects(replace(project, media=media), fix)


def item_files(m: MediaItem) -> list[str]:
    """The files behind a media item: one, or each picture of a numbered sequence."""
    if m.kind == "sequence":
        from ..media.sequence import sequence_files

        try:
            return list(sequence_files(m.path)[2].values()) or [m.path]
        except OSError:
            return [m.path]
    return [m.path]


def used_media(project: Project) -> set[str]:
    """Ids of media that a clip on some timeline uses."""
    return {c.media_id for tl in project.timelines for t in tl.tracks for c in t.clips if c.media_id}


def missing_media(project: Project) -> list[MediaItem]:
    return [m for m in project.media if not media_exists(m.path)]


def tail_match(a: str, b: str) -> int:
    """How many folder names two paths share, counted from the end."""
    pa = a.replace("\\", "/").lower().split("/")[:-1]
    pb = os.fspath(b).replace("\\", "/").lower().split("/")[:-1]
    n = 0
    while n < min(len(pa), len(pb)) and pa[-1 - n] == pb[-1 - n]:
        n += 1
    return n
