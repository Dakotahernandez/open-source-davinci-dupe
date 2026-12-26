"""Edits built on ``ops``: compound clips, three and four point edits, selection, match frame."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

from .ops_core import Work
from .types import Clip, Project, Timeline, Track, new_id

__all__ = ["compound_from"]


def compound_from(project: Project, timeline_id: str, ids: Iterable[str], name: str) -> tuple[Project, str]:
    """(the new project, the new timeline's id). The id is "" when there was nothing to put in.

    Subtitles stay where they are, since a compound clip has only picture and sound.
    """
    tl = project.timeline(timeline_id)
    if tl is None:
        return project, ""
    w = Work(tl)
    chosen = {i: x for i, x in w.find(ids).items() if w.track(x[0]).kind in ("video", "audio")}
    if not chosen:
        return project, ""
    f0 = min(c.start for _, c in chosen.values())
    f1 = max(c.end for _, c in chosen.values())
    inner_id = new_id()
    used = [t for t in tl.tracks if any(tid == t.id for tid, _ in chosen.values())]
    for t in used:
        w.swap(t.id, {i: None for i, (tid, _) in chosen.items() if tid == t.id})
    link = new_id() if {t.kind for t in used} == {"video", "audio"} else ""
    home: dict[str, str] = {}
    for kind in ("video", "audio"):
        mine = [t.id for t in used if t.kind == kind]
        if not mine:
            continue
        free = [t for t in mine if not any(c.start < f1 and c.end > f0 for c in w.clips[t])]
        home[kind] = free[0] if free else w.add_track(kind)
        w.put(home[kind], Clip(new_id(), "compound", name, f0, f1 - f0, timeline_id=inner_id, link_id=link))
    inner_tracks = []
    for t in used:
        clips = tuple(replace(c, start=c.start - f0) for c in t.clips if c.id in chosen)
        trans = tuple(replace(x, start=x.start - f0) for x in t.transitions
                      if (x.clip_a in chosen or not x.clip_a) and (x.clip_b in chosen or not x.clip_b))
        n = Track(new_id(), t.kind, t.name, clips, trans)
        if t.id != home[t.kind]:  # the outer track no longer adds these, so they go inside
            n = replace(n, gain_db=t.gain_db, pan=t.pan, effects=t.effects)
        inner_tracks.append(n)
    inner = Timeline(inner_id, name, tl.width, tl.height, tl.fps, tl.sample_rate, tuple(inner_tracks), start_timecode="00:00:00:00")
    return project.with_timeline(w.done()).with_timeline(inner), inner_id

