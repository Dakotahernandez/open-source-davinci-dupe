"""Changes to bins, clips and timelines in the library, as pure functions on the project."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import replace
from fractions import Fraction

from ...model import ops
from ...model.types import Bin, MediaItem, Project, Timeline, new_id, new_timeline


# ---- bins
def bin_children(p: Project, bin_id: str) -> list[Bin]:
    return sorted((b for b in p.bins if b.parent_id == bin_id), key=lambda b: b.name.casefold())


def bin_tree(p: Project, bin_id: str) -> set[str]:
    """The bin and every bin inside it. "" is the root and gives all of them."""
    out, todo = {bin_id}, [bin_id]
    while todo:
        b = todo.pop()
        for c in p.bins:
            if c.parent_id == b and c.id not in out:
                out.add(c.id)
                todo.append(c.id)
    return out


def bin_path(p: Project, bin_id: str) -> str:
    names, seen = [], set()
    while bin_id and bin_id not in seen:
        seen.add(bin_id)
        b = next((b for b in p.bins if b.id == bin_id), None)
        if b is None:
            break
        names.append(b.name)
        bin_id = b.parent_id
    return " / ".join(reversed(names))


def free_name(p: Project, parent_id: str, name: str = "New bin") -> str:
    taken = {b.name for b in p.bins if b.parent_id == parent_id}
    n, out = 2, name
    while out in taken:
        out, n = f"{name} {n}", n + 1
    return out


def add_bin(p: Project, name: str, parent_id: str = "", bin_id: str = "") -> Project:
    return replace(p, bins=p.bins + (Bin(bin_id or new_id(), name, parent_id),))


def rename_bin(p: Project, bin_id: str, name: str) -> Project:
    name = name.strip()
    if not name:
        return p
    return replace(p, bins=tuple(replace(b, name=name) if b.id == bin_id else b for b in p.bins))


def move_bin(p: Project, bin_id: str, parent_id: str) -> Project:
    """Nothing happens when the target is the bin itself or lies inside it."""
    if not bin_id or parent_id in bin_tree(p, bin_id):
        return p
    return replace(p, bins=tuple(replace(b, parent_id=parent_id) if b.id == bin_id else b for b in p.bins))


def remove_bin(p: Project, bin_id: str) -> Project:
    """Its clips and inner bins move up to the bin that held it. No media is removed."""
    b = next((b for b in p.bins if b.id == bin_id), None)
    if b is None:
        return p
    bins = tuple(replace(x, parent_id=b.parent_id) if x.parent_id == bin_id else x for x in p.bins if x.id != bin_id)
    return replace(p, bins=bins, media=tuple(replace(m, bin_id=b.parent_id) if m.bin_id == bin_id else m for m in p.media))


# ---- clips
def change_media(p: Project, ids: Iterable[str], **fields) -> Project:
    ids = set(ids)
    new = tuple(replace(m, **fields) if m.id in ids else m for m in p.media)
    return p if new == p.media else replace(p, media=new)


def usage(p: Project) -> Counter:
    """How many timeline clips use each media id. A linked picture and its sound count as one."""
    out: Counter = Counter()
    for tl in p.timelines:
        out.update(m for m, _link in {(c.media_id, c.link_id or c.id) for t in tl.tracks for c in t.clips if c.media_id})
    return out


def _without(tl: Timeline, gone) -> Timeline:
    """The timeline without the clips that ``gone(clip)`` picks, and without their transitions."""
    dead = {c.id for t in tl.tracks for c in t.clips if gone(c)}
    if not dead:
        return tl
    tracks = tuple(replace(t, clips=tuple(c for c in t.clips if c.id not in dead),
                           transitions=tuple(x for x in t.transitions if x.clip_a not in dead and x.clip_b not in dead))
                   for t in tl.tracks)
    return replace(tl, tracks=tracks)


def remove_media(p: Project, ids: Iterable[str]) -> Project:
    """Takes the items out of the library, and the clips that use them off every timeline."""
    ids = set(ids)
    if not any(m.id in ids for m in p.media):
        return p
    return replace(p, media=tuple(m for m in p.media if m.id not in ids),
                   timelines=tuple(_without(tl, lambda c: c.media_id in ids) for tl in p.timelines))


# ---- timelines
def timeline_users(p: Project, timeline_id: str) -> int:
    """How many compound clips show this timeline."""
    return sum(c.timeline_id == timeline_id for tl in p.timelines for t in tl.tracks for c in t.clips)


def remove_timeline(p: Project, timeline_id: str) -> Project:
    """Also takes the compound clips that show it off the other timelines. The last timeline stays."""
    if len(p.timelines) < 2 or p.timeline(timeline_id) is None:
        return p
    return replace(p, timelines=tuple(_without(tl, lambda c: c.timeline_id == timeline_id)
                                      for tl in p.timelines if tl.id != timeline_id))


def rename_timeline(p: Project, timeline_id: str, name: str) -> Project:
    tl, name = p.timeline(timeline_id), name.strip()
    return p.with_timeline(replace(tl, name=name)) if tl and name and name != tl.name else p


def timeline_name(p: Project, name: str) -> str:
    taken = {t.name for t in p.timelines}
    n, out = 2, name
    while out in taken:
        out, n = f"{name} {n}", n + 1
    return out


def copy_timeline(p: Project, timeline_id: str, new: str) -> Project:
    tl = p.timeline(timeline_id)
    if tl is None:
        return p
    i = p.timelines.index(tl)
    # Clip ids are only looked up inside one timeline, so the copy can share them.
    copy = replace(tl, id=new, name=timeline_name(p, f"{tl.name} copy"))
    return replace(p, timelines=p.timelines[: i + 1] + (copy,) + p.timelines[i + 1 :])


def timeline_from(p: Project, items: Sequence[MediaItem], timeline_id: str) -> Project:
    """A new timeline with the size and rate of the first item that has a picture, and the items on it in order."""
    if not items:
        return p
    lead = next((m for m in items if m.video and m.kind != "image"), next((m for m in items if m.video), None))
    kw = {}
    if lead is not None:
        # Encoders want even sizes.
        kw = {"width": max(16, lead.video.width // 2 * 2), "height": max(16, lead.video.height // 2 * 2)}
        if lead.kind != "image":
            kw["fps"] = Fraction(lead.video.fps)
    name = items[0].name.rsplit(".", 1)[0]
    tl = replace(new_timeline(timeline_name(p, name), **kw), id=timeline_id)
    v, a = tl.video_tracks()[0].id, tl.audio_tracks()[0].id
    frame = 0
    for m in items:
        vc, ac = ops.media_clips(m, tl, frame, m.mark_in, m.mark_out)
        tl = ops.overwrite(tl, {t: [c] for t, c in ((v, vc), (a, ac)) if c is not None}, frame)
        frame = tl.duration
    return replace(p, timelines=p.timelines + (tl,))
