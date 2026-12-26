"""Every timeline edit, as pure functions ``Timeline -> Timeline``.

Shared rules
------------
* Nothing changes on a locked track. An edit that is impossible returns the timeline it was given
  (the same object), so a caller can test ``new is old``.
* ``linked=True`` takes the clips linked to the named ones along: picture and sound stay in step.
* Lengths and offsets are in timeline frames. Drags may pass any ``dframes``; it is held to what fits.
* ``source_len`` keeps an edit inside the media. Pass the Project (best: it knows every clip,
  still and compound clip), or a dict of seconds by media id, or one length in seconds, where 0 means
  endless. Without it only the start of the source is respected.
* Ripple edits move every unlocked track whose sync lock is on. See ``Work.ripple`` for what happens
  when something is in the way.
* Transitions ride with their cut. They are shortened when a clip gets too short for them and go
  when their two clips no longer touch.

More operations live in ``ops_edit`` (three and four point edits, selection, match frame, compound
clips), ``ops_multicam`` and ``ops_check``; all are available from here.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from math import floor

from .ops_core import (
    BIG,
    SLACK,
    Sources,
    Work,
    at_start,
    clamp_fades,
    cut_clip,
    handles,
    is_endless,
    map_keys,
    source_range,
    trim_head,
    trim_tail,
)
from .params import Animated, Param, evaluate
from .types import (
    Clip,
    Marker,
    MediaItem,
    Project,
    Timeline,
    Track,
    Transition,
    new_id,
    source_time,
)

STILL_SECONDS = 5  # how long a still picture is when it is first placed


def max_handles(project: Project, tl: Timeline, clip: Clip) -> tuple[int, int | None]:
    """How many frames the clip can grow at its head and at its tail.

    The tail is None when it is endless. An endless head is given as the room up to frame 0.
    """
    head, tail = handles(clip, tl.fps, project)
    return (clip.start if head is None else head), tail


# ---------------------------------------------------------------- moving


def move_clips(tl: Timeline, ids: Iterable[str], dframes: int, dtrack: int = 0, linked: bool = True,
               mode: str = "overwrite") -> Timeline:
    """Move clips in time and between tracks.

    ``dtrack`` counts away from the picture and sound border: +1 is V1 to V2, or A1 to A2. It applies
    to the kinds of track that ``ids`` names; clips that only follow by their link stay on their own
    track. Tracks are added when a move goes past the last one.
    "overwrite" replaces what is under the clips. "insert" closes the space they left, then opens
    space where they land, on the tracks they touch.
    """
    w = Work(tl)
    ids = set(ids)
    named = {t.kind for t in tl.tracks for c in t.clips if c.id in ids and not t.locked}
    moving = w.find(ids, linked)
    if not moving:
        return tl
    s0 = min(c.start for _, c in moving.values())
    e0 = max(c.end for _, c in moving.values())
    dframes = max(int(dframes), -s0)
    to: dict[str, str] = {}  # source track to target track
    for kind in {t.kind for t in tl.tracks}:
        order = [t.id for t in w.of_kind(kind)]
        used = [order.index(tid) for tid, _ in moving.values() if tid in order]
        if not used:
            continue
        step = max(dtrack, -min(used)) if kind in named else 0
        for _ in range(max(used) + step + 1 - len(order)):
            order.append(w.add_track(kind))
        for i in used:
            to[order[i]] = order[i + step]
    if any(not w.free(t) for t in to.values()) or (dframes == 0 and all(a == b for a, b in to.items())):
        return tl
    for tid in {t for t, _ in moving.values()}:
        w.swap(tid, {i: None for i, (t, _) in moving.items() if t == tid})
    if mode == "insert":
        touched = _touched(w, set(to) | set(to.values()), min(s0, s0 + dframes))
        at = s0 + dframes
        for a, b in w.close_holes(list(moving.values()), only=touched):
            at = at if at <= a else max(a, at - (b - a))
        w.open_gap(at, e0 - s0, set(to.values()), only=touched)
        dframes = at - s0
    placed = [(to[tid], at_start(c, c.start + dframes)) for tid, c in moving.values()]
    for tid, c in placed:
        w.clear(tid, c.start, c.end)
    w.relink()
    for tid, c in placed:
        w.put(tid, c)
    return w.done()


def _touched(w: Work, tracks: set[str], frame: int) -> set[str]:
    """The tracks to ripple when others are left alone: these, and those of clips linked to theirs after ``frame``."""
    tracks = set(tracks)
    while True:
        links = {c.link_id for t in tracks for c in w.clips[t] if c.link_id and c.end > frame}
        more = {t.id for t in w.tracks if t.id not in tracks and not t.locked and any(c.link_id in links for c in w.clips[t.id])}
        if not more:
            return tracks
        tracks |= more


# ---------------------------------------------------------------- trimming


def _limit(d: int, lo: int, hi: int) -> int:
    lo, hi = min(lo, 0), max(hi, 0)
    return max(lo, min(d, hi))


def trim(tl: Timeline, clip_id: str, edge: str, dframes: int, ripple: bool = False, linked: bool = True,
         source_len: Sources = None) -> Timeline:
    """Move a clip's "in" or "out" edge by ``dframes`` (right is positive).

    Without ripple the edge stops at the next clip. With ripple the clips after it move along; an
    "in" trim then keeps the clip where it starts and changes what it starts with. A title or a cutaway
    over another shot is trimmed without ripple, so that the shot under it stays whole.
    """
    w = Work(tl)
    group = w.find((clip_id,), linked)
    if clip_id not in group or edge not in ("in", "out"):
        return tl
    whole, group = group, _outermost(group, clip_id, edge)
    if ripple and edge == "in" and len(group) == 1 < len({t for t, _ in whole.values()}):
        # An inner piece that starts later in its source leaves the sound it was cut over.
        tid, c = group[clip_id]
        group = {clip_id: (tid, replace(c, link_id=""))}
    if ripple:
        c, goes = whole[clip_id][1], dframes if edge == "in" else -dframes  # frames taken off
        span = (c.start, c.start + max(goes, 1)) if edge == "in" else (c.end - max(goes, 0), c.end + (goes <= 0))
        ripple = not w.beneath(group.values(), *span)
    lo, hi = -BIG, BIG
    for tid, c in group.values():
        head, tail = handles(c, tl.fps, source_len)
        before, after = (None, None) if ripple else w.neighbours(tid, c)
        if edge == "in":
            hi = min(hi, c.duration - 1)
            if head is not None:
                lo = max(lo, -head)
            if not ripple:
                lo = max(lo, (before.end if before else 0) - c.start)
        else:
            lo = max(lo, 1 - c.duration)
            if tail is not None:
                hi = min(hi, tail)
            if after:
                hi = min(hi, after.start - c.end)
    d = _limit(int(dframes), lo, hi)
    if d == 0:
        return tl
    ends = {tid: c.end for tid, c in group.values()}
    main = group[clip_id][1]
    if ripple and edge == "in":
        # The head goes, so what follows it (on other tracks too) moves up to the clip's start.
        for tid, c in group.values():
            n = trim_head(c, d, tl.fps, is_endless(c, source_len))
            w.swap(tid, {c.id: replace(n, start=c.start)})
        s = main.start
        w.ripple(s + d if d > 0 else s, -d, ends, skip=group, hole=(s, s + d) if d > 0 else (s, s))
        return w.done()
    for tid, c in group.values():
        w.swap(tid, {c.id: trim_head(c, d, tl.fps, is_endless(c, source_len)) if edge == "in" else trim_tail(c, d)})
    if ripple:
        w.ripple(main.end, d, ends, skip=group)
    return w.done()


def _outermost(group: dict[str, tuple[str, Clip]], clip_id: str, edge: str) -> dict[str, tuple[str, Clip]]:
    """One clip for each track. When a linked picture was cut in pieces over one sound, a trim of the
    sound's end belongs to the last piece, and a trim inside the picture leaves the sound alone."""
    pick: dict[str, tuple[str, Clip]] = {}
    for tid, c in group.values():
        k = pick.get(tid)
        if k is None or (c.start < k[1].start if edge == "in" else c.end > k[1].end):
            pick[tid] = (tid, c)
    out = {c.id: (tid, c) for tid, c in pick.values()}
    return out if clip_id in out else {clip_id: group[clip_id]}


def roll(tl: Timeline, clip_a: str, clip_b: str, dframes: int, linked: bool = True, source_len: Sources = None) -> Timeline:
    """Move the cut between two touching clips. Nothing else moves."""
    w = Work(tl)
    pairs = _cut_pairs(w, clip_a, clip_b, linked)
    if not pairs:
        return tl
    lo, hi = -BIG, BIG
    for _, a, b in pairs:
        tail, head = handles(a, tl.fps, source_len)[1], handles(b, tl.fps, source_len)[0]
        lo = max(lo, 1 - a.duration, -BIG if head is None else -head)
        hi = min(hi, b.duration - 1, BIG if tail is None else tail)
    d = _limit(int(dframes), lo, hi)
    if d == 0:
        return tl
    for tid, a, b in pairs:
        w.swap(tid, {a.id: trim_tail(a, d), b.id: trim_head(b, d, tl.fps, is_endless(b, source_len))})
    return w.done()


def _cut_pairs(w: Work, clip_a: str, clip_b: str, linked: bool) -> list[tuple[str, Clip, Clip]]:
    """The cut between two clips, and the same cut between the clips linked to them."""
    ga, gb = w.find((clip_a,), linked), w.find((clip_b,), linked)
    if clip_a not in ga or clip_b not in gb:
        return []
    out = [(ta, a, b) for ta, a in ga.values() for tb, b in gb.values() if ta == tb and a.end == b.start and a.id != b.id]
    return out if any(a.id == clip_a and b.id == clip_b for _, a, b in out) else []


def slip(tl: Timeline, clip_id: str, dframes: int, linked: bool = True, source_len: Sources = None) -> Timeline:
    """Show a different part of the source in the same place. Positive shows later footage."""
    w = Work(tl)
    group = {i: x for i, x in w.find((clip_id,), linked).items() if not is_endless(x[1], source_len)}
    if clip_id not in group:
        return tl
    lo, hi = -BIG, BIG
    for _, c in group.values():
        a, b = _slip_room(c, tl.fps, source_len)
        lo, hi = max(lo, a), min(hi, b)
    d = _limit(int(dframes), lo, hi)
    if d == 0:
        return tl
    for tid, c in group.values():
        by = source_time(c, d, tl.fps) - c.source_in if not isinstance(c.speed, Animated) else Fraction(d) / tl.fps
        marks = tuple(replace(m, frame=m.frame - d) for m in c.markers)
        w.swap(tid, {c.id: replace(c, source_in=c.source_in + by, markers=marks)})
    return w.done()


def _slip_room(c: Clip, fps: Fraction, sources: Sources) -> tuple[int, int]:
    if not isinstance(c.speed, Animated):
        head, tail = handles(c, fps, sources)
        return -BIG if head is None else -head, BIG if tail is None else tail
    from .ops_core import source_seconds

    a, b = source_range(c, fps)
    n = source_seconds(c, sources)
    return -floor(a * fps + SLACK), BIG if n is None else floor((n - b) * fps + SLACK)


def slide(tl: Timeline, clip_id: str, dframes: int, linked: bool = True, source_len: Sources = None) -> Timeline:
    """Move a clip between its neighbours, which give way: one gets longer, the other shorter."""
    w = Work(tl)
    group = w.find((clip_id,), linked)
    if clip_id not in group:
        return tl
    lo, hi = -BIG, BIG
    before, after = [], []  # neighbours that give way
    for tid, c in group.values():
        a, b = w.neighbours(tid, c)
        lo = max(lo, -c.start)
        if a and a.id not in group:
            if a.end == c.start:
                before.append((tid, a.id))
                tail = handles(a, tl.fps, source_len)[1]
                lo, hi = max(lo, 1 - a.duration), min(hi, BIG if tail is None else tail)
            else:
                lo = max(lo, a.end - c.start)
        if b and b.id not in group:
            if b.start == c.end:
                after.append((tid, b.id))
                head = handles(b, tl.fps, source_len)[0]
                lo, hi = max(lo, -BIG if head is None else -head), min(hi, b.duration - 1)
            else:
                hi = min(hi, b.start - c.end)
    d = _limit(int(dframes), lo, hi)
    if d == 0:
        return tl
    for tid in {t for t, _ in group.values()}:
        w.swap(tid, {i: replace(c, start=c.start + d) for i, (t, c) in group.items() if t == tid})
    for tid, i in before:
        w.swap(tid, {i: trim_tail(w.find((i,))[i][1], d)})
    for tid, i in after:
        b = w.find((i,))[i][1]
        w.swap(tid, {i: trim_head(b, d, tl.fps, is_endless(b, source_len))})
    return w.done()


# ---------------------------------------------------------------- cutting and removing


def split(tl: Timeline, frame: int, ids: Iterable[str] | None = None, linked: bool = True) -> Timeline:
    """Cut clips at ``frame``: the named ones, or with None all of them on every unlocked track."""
    w = Work(tl)
    only = None if ids is None else set(w.find(ids, linked))
    for t in w.tracks:
        if not t.locked:
            w.cut(t.id, int(frame), only)
    return w.done()


def delete(tl: Timeline, ids: Iterable[str], ripple: bool = False, linked: bool = False) -> Timeline:
    """Remove clips, and transitions too when ``ids`` names them. Ripple closes the space they leave,
    except where they lie over another shot: a title that goes takes nothing from the picture under it."""
    w = Work(tl)
    ids = set(ids)
    locked = {t.id for t in tl.tracks if t.locked}
    w.trans = [x for x in w.trans if x[0].id not in ids or x[3] in locked]
    gone = w.find(ids, linked)
    for tid in {t for t, _ in gone.values()}:
        w.swap(tid, {i: None for i, (t, _) in gone.items() if t == tid})
    if ripple:
        w.close_holes(list(gone.values()))
    return w.done()


def lift(tl: Timeline, f0: int, f1: int, tracks: Iterable[str] | None = None) -> Timeline:
    """Empty a range and leave the space. ``tracks`` limits it, else every unlocked track."""
    w = Work(tl)
    for t in w.tracks:
        if not t.locked and (tracks is None or t.id in tracks):
            w.clear(t.id, f0, f1)
    return w.done()


def extract(tl: Timeline, f0: int, f1: int, tracks: Iterable[str] | None = None) -> Timeline:
    """Take a range out of the named tracks, and of every sync-locked one, and close the space."""
    if f1 <= f0:
        return tl
    w = Work(tl)
    direct = set(tracks) if tracks is not None else {t.id for t in tl.tracks if t.sync_lock}
    follow = w.ripple_tracks(direct)
    for t in follow:
        w.clear(t, f0, f1)
    w.relink()
    w.ripple(f1, f0 - f1, direct)
    return w.done()


def close_gap(tl: Timeline, track_id: str, frame: int) -> Timeline:
    """Close the empty space at ``frame`` on a track. Nothing is cut: where clips on other tracks fill
    part of it, only the rest closes, and when they fill all of it only linked clips follow."""
    w = Work(tl)
    if not w.free(track_id):
        return tl
    cs = tl.track(track_id).clips
    if any(c.start <= frame < c.end for c in cs):
        return tl
    g1 = min((c.start for c in cs if c.start > frame), default=None)
    if g1 is None:
        return tl
    g0 = max((c.end for c in cs if c.end <= frame), default=0)
    from .ops_core import subtract_ranges

    mine = {c.link_id for c in cs if c.link_id and c.start >= g1}
    busy = []
    for t in w.ripple_tracks((track_id,)):
        if t != track_id and any(c.start >= g1 or (c.end > g1 and c.link_id in mine) for c in w.clips[t]):
            busy += [(c.start, c.end) for c in w.clips[t] if c.start < g1 and c.end > g0 and c.link_id not in mine]
    free = subtract_ranges((g0, g1), busy)
    if free:
        for a, b in reversed(free):
            w.ripple(b, a - b, (track_id,))
        return w.done()
    partners = _touched(w, {track_id}, g1)
    if any(c.start < g1 and c.end > g0 and c.link_id not in mine for t in partners for c in w.clips[t]):
        return tl
    w.ripple(g1, g0 - g1, (track_id,), only=partners)
    return w.done()


# ---------------------------------------------------------------- placing


def _arrivals(w: Work, clips_by_track: Mapping[str, Sequence[Clip]], frame: int) -> tuple[list[tuple[str, Clip]], int]:
    """Clips moved so that the first starts at ``frame``, with ids and links new to this timeline."""
    items = [(t, c) for t, cs in clips_by_track.items() if w.free(t) for c in cs if c is not None]
    if not items:
        return [], 0
    base = min(c.start for _, c in items)
    have = {c.id for cs in w.clips.values() for c in cs}
    links = {c.link_id for cs in w.clips.values() for c in cs}
    fresh: dict[str, str] = {}
    out = []
    for t, c in items:
        ch: dict = {"start": c.start - base + max(0, int(frame))}
        if c.id in have or not c.id:
            ch["id"] = new_id()
        if c.link_id in links and c.link_id:
            ch["link_id"] = fresh.setdefault(c.link_id, new_id())
        n = clamp_fades(replace(c, **ch))
        have.add(n.id)
        out.append((t, n))
    return out, max(c.end for _, c in out) - max(0, int(frame))


def insert(tl: Timeline, clips_by_track: Mapping[str, Sequence[Clip]], frame: int) -> Timeline:
    """Put clips in at ``frame`` and push what was there later, on every sync-locked track.

    The clips keep their distance from each other; the first one lands on ``frame``.
    """
    w = Work(tl)
    items, length = _arrivals(w, clips_by_track, frame)
    if not items:
        return tl
    w.open_gap(max(0, int(frame)), length, {t for t, _ in items})
    return _place(w, items)


def overwrite(tl: Timeline, clips_by_track: Mapping[str, Sequence[Clip]], frame: int) -> Timeline:
    """Put clips in at ``frame`` over what is there. Nothing else moves."""
    w = Work(tl)
    items, _ = _arrivals(w, clips_by_track, frame)
    return _place(w, items) if items else tl


def _place(w: Work, items: list[tuple[str, Clip]]) -> Timeline:
    for t, c in items:
        w.clear(t, c.start, c.end)
    w.relink()
    for t, c in items:
        w.put(t, c)
    return w.done()


def media_clips(item: MediaItem, tl: Timeline, frame: int, mark_in: Fraction | None = None,
                mark_out: Fraction | None = None) -> tuple[Clip | None, Clip | None]:
    """The linked picture and sound clips for a media item, starting at ``frame``.

    ``mark_in`` and ``mark_out`` are source seconds; without them the item's own marks count.
    """
    still = item.kind == "image" or (item.duration <= 0 and item.video is not None)
    t0 = Fraction(0)
    if still:
        length = round(STILL_SECONDS * tl.fps)
    else:
        a = mark_in if mark_in is not None else item.mark_in
        b = mark_out if mark_out is not None else item.mark_out
        t0 = max(Fraction(0), Fraction(a or 0))
        t1 = min(Fraction(b), item.duration) if b is not None else item.duration
        length = max(1, floor((t1 - t0) * tl.fps + SLACK))
    link = new_id() if item.video and item.audio and not still else ""

    def clip() -> Clip:
        return Clip(new_id(), "media", item.name, max(0, int(frame)), length, media_id=item.id, source_in=t0, link_id=link)

    return clip() if item.video else None, clip() if item.audio and not still else None


# ---------------------------------------------------------------- copying


@dataclass(frozen=True, slots=True)
class ClipboardData:
    """Copied clips. ``items`` are (track kind, track index among that kind, clip)."""

    items: tuple[tuple[str, int, Clip], ...] = ()
    transitions: tuple[Transition, ...] = ()

    @property
    def start(self) -> int:
        return min((c.start for _, _, c in self.items), default=0)

    @property
    def duration(self) -> int:
        return max((c.end for _, _, c in self.items), default=0) - self.start


def copy_clips(tl: Timeline, ids: Iterable[str]) -> ClipboardData:
    ids = set(ids)
    items, trans = [], []
    count: dict[str, int] = {}
    for t in tl.tracks:
        i = count.get(t.kind, 0)
        count[t.kind] = i + 1
        items += [(t.kind, i, c) for c in t.clips if c.id in ids]
        trans += [x for x in t.transitions if (not x.clip_a or x.clip_a in ids) and (not x.clip_b or x.clip_b in ids)]
    return ClipboardData(tuple(items), tuple(trans))


def paste(tl: Timeline, data: ClipboardData, frame: int, track_offset: int = 0, mode: str = "overwrite") -> Timeline:
    """Paste at ``frame`` on the same tracks, moved by ``track_offset``. Adds tracks when needed."""
    if not data.items:
        return tl
    w = Work(tl)
    d = max(0, int(frame)) - data.start
    ids: dict[str, str] = {}
    links: dict[str, str] = {}
    items = []
    low = {k: min(i for kk, i, _ in data.items if kk == k) for k in {k for k, _, _ in data.items}}
    for kind, i, c in data.items:
        i += max(track_offset, -low[kind])
        while len(w.of_kind(kind)) <= i:
            w.add_track(kind)
        tid = w.of_kind(kind)[i].id
        if not w.free(tid):
            continue
        ids[c.id] = new_id()
        link = links.setdefault(c.link_id, new_id()) if c.link_id else ""
        items.append((tid, replace(c, id=ids[c.id], link_id=link, start=c.start + d)))
    if not items:
        return tl
    if mode == "insert":
        w.open_gap(data.start + d, data.duration, {t for t, _ in items})
    for t, c in items:
        w.clear(t, c.start, c.end)
    w.relink()
    where = {c.id: c for _, c in items}
    for t, c in items:
        w.put(t, c)
    for x in data.transitions:
        a, b = ids.get(x.clip_a, ""), ids.get(x.clip_b, "")
        if (x.clip_a and not a) or (x.clip_b and not b):
            continue
        cut = where[b].start if b else where[a].end
        x = replace(x, id=new_id(), clip_a=a, clip_b=b, start=x.start + d)
        w.trans.append([x, max(0, cut - x.start), max(0, x.end - cut), ""])
    return w.done()


def duplicate(tl: Timeline, ids: Iterable[str], frame: int, track_offset: int = 0) -> Timeline:
    """Copies of the clips with the first starting at ``frame``, over what is there."""
    return paste(tl, copy_clips(tl, ids), frame, track_offset)


ATTRIBUTES = ("transform", "crop", "opacity", "blend", "fades", "effects", "grade", "speed", "volume", "pan", "audio_fades")
_CROP = ("crop_left", "crop_right", "crop_top", "crop_bottom", "crop_soft")


def paste_attributes(tl: Timeline, data: ClipboardData, ids: Iterable[str], parts: Iterable[str]) -> Timeline:
    """Give clips the look or sound of the copied one. ``parts`` holds names from ATTRIBUTES.

    Picture clips take from the first copied picture clip, sound clips from the first sound clip.
    """
    src: dict[str, Clip] = {}
    for kind, _, c in data.items:
        src.setdefault(kind, c)
    parts, w = set(parts), Work(tl)
    for tid, c in w.find(ids).values():
        s = src.get(w.track(tid).kind)
        if s is None or s.id == c.id:
            continue
        ch: dict = {}
        if "transform" in parts or "crop" in parts:
            base, look = (s.transform, c.transform) if "transform" in parts else (c.transform, s.transform)
            keep = base if ("crop" in parts) == ("transform" in parts) else look if "crop" in parts else c.transform
            ch["transform"] = replace(base, **{k: getattr(keep, k) for k in _CROP})
        for part, names in (("opacity", ("opacity",)), ("blend", ("blend_mode",)), ("fades", ("fade_in", "fade_out")), ("grade", ("grade",))):
            if part in parts:
                ch.update({k: getattr(s, k) for k in names})
        if "effects" in parts:
            ch["effects"] = tuple(replace(e, id=new_id()) for e in s.effects)
        au = {k: getattr(s.audio, k) for p, ks in (("volume", ("gain_db",)), ("pan", ("pan",)), ("audio_fades", ("fade_in", "fade_out", "fade_shape")))
              if p in parts for k in ks}
        if au:
            ch["audio"] = replace(c.audio, **au)
        w.swap(tid, {c.id: clamp_fades(replace(c, **ch))})
    out = w.done()
    if "speed" in parts:
        s = src.get("video") or src.get("audio")
        for i in list(ids):
            if s and out.find_clip(i):
                out = set_speed(out, i, s.speed, linked=False)
    return out


# ---------------------------------------------------------------- speed


def set_speed(tl: Timeline, clip_id: str, speed: Param, ripple: bool = False, linked: bool = True) -> Timeline:
    """Play the same stretch of source faster, slower or backwards (negative).

    The clip gets shorter or longer to match, and its keyframes stay with their pictures. Without
    ripple a slower clip stops where the next one starts. ``speed`` may be Animated for a ramp, with
    keys in frames of the new clip. Speed 0 holds the first frame and keeps the length.
    """
    w = Work(tl)
    group = w.find((clip_id,), linked)
    group = {i: x for i, x in group.items() if x[1].kind in ("media", "compound")}
    if clip_id not in group or all(c.speed == speed for _, c in group.values()):
        return tl
    tracks: dict[str, list[Clip]] = {}
    for tid, c in sorted(group.values(), key=lambda x: x[1].start):
        tracks.setdefault(tid, []).append(c)
    for tid, cs in tracks.items():  # something else sits between two linked pieces: they cannot stay in step
        if any(cs[0].start < c.start < cs[-1].start and c.id not in group for c in w.clips[tid]):
            home, main = group[clip_id]
            main = replace(main, link_id="")
            group, tracks = {clip_id: (home, main)}, {home: [main]}
            break
    home = group[clip_id][0]
    main = tracks[home][0]
    lead = _respeed(main, speed, tl.fps)
    new = {i: lead if c is main else _respeed_with(c, main, lead, speed, tl.fps) for i, (_, c) in group.items()}
    shift = main.start - min(new[c.id].start for c in tracks[home])
    delta = max(new[c.id].end for c in tracks[home]) + shift - tracks[home][-1].end
    if ripple and delta:  # over another shot nothing else moves
        at = tracks[home][-1].end
        ripple = not w.beneath(group.values(), min(at + delta, at), at + (delta > 0))
    for tid, cs in tracks.items():
        floor_at, stop = w.neighbours(tid, cs[0])[0], w.neighbours(tid, cs[-1])[1]
        floor_at = floor_at.end if floor_at else 0
        stop = stop.start + (delta if ripple else 0) if stop else BIG
        out: dict[str, Clip | None] = {}
        for c in sorted((new[c.id] for c in cs), key=lambda c: c.start):
            n = replace(c, start=c.start + shift)
            if n.start < floor_at < n.end:
                n = trim_head(n, floor_at - n.start, tl.fps)
            if n.start < stop < n.end:
                n = trim_tail(n, stop - n.end)
            if n.start < floor_at or n.end > stop:  # no room for it beside its new partner: it stays, unlinked
                n = replace(group[n.id][1], link_id="") if len(cs) == 1 else None
            out[n.id if n else c.id] = n
            floor_at = n.end if n else floor_at
        w.swap(tid, out)
    if ripple and delta:
        w.ripple(tracks[home][-1].end, delta, {tid: cs[-1].end for tid, cs in tracks.items()}, skip=group)
    return w.done()


def _respeed_with(c: Clip, main: Clip, lead: Clip, speed: Param, fps: Fraction) -> Clip:
    """A linked clip's new place and source, so that it stays in step with ``main``, now ``lead``.

    Sound that starts before its picture still does, by an amount that fits the new speed.
    """
    if c.speed != main.speed or isinstance(c.speed, Animated) or c.speed == 0 or speed == 0:
        return _respeed(c, speed, fps)
    # On the main clip's clock: where this clip's source starts and ends.
    shift = source_time(c, main.start - c.start, fps) - main.source_in
    lo, hi = (x - shift for x in source_range(c, fps))
    m_lo, m_hi = source_range(main, fps)
    if (lo, hi) == (m_lo, m_hi):
        n = _respeed(c, speed, fps)
        return replace(n, start=lead.start, source_in=lead.source_in + shift)
    back = float(evaluate(speed, 0)) < 0
    near, far = ((m_hi - hi), (m_hi - lo)) if back else ((lo - m_lo), (hi - m_lo))
    n0 = _frames_for(speed, near * fps)
    n1 = max(n0 + 1, _frames_for(speed, far * fps))
    k = (n1 - n0) / c.duration
    n = map_keys(c, lambda a: a.scaled(k), speed=False)
    n = replace(n, markers=tuple(replace(m, frame=round(m.frame * k)) for m in n.markers))
    sp = speed.shifted(-n0) if isinstance(speed, Animated) else speed
    return clamp_fades(replace(n, start=lead.start + n0, duration=n1 - n0, speed=sp, source_in=source_time(lead, n0, fps) + shift))


def _frames_for(speed: Param, dist: Fraction) -> int:
    """Frames it takes to play ``dist`` normal-speed frames of source, counted from the clip's start."""
    if not isinstance(speed, Animated):
        x = dist / abs(Fraction(speed).limit_denominator(100000))
        return floor(x + SLACK) if x >= 0 else -floor(-x + SLACK)
    n, used = 0, 0.0
    while abs(n) < 1_000_000:
        v = abs(float(evaluate(speed, n if dist >= 0 else n - 1)))
        if used + v > abs(dist) + SLACK or v == 0:
            break
        used += v
        n += 1 if dist >= 0 else -1
    return n


def _respeed(c: Clip, speed: Param, fps: Fraction) -> Clip:
    lo, hi = source_range(c, fps)
    span = (hi - lo) * fps  # source used, in frames of normal speed
    frozen = not isinstance(c.speed, Animated) and c.speed == 0
    if isinstance(speed, Animated):
        n, used, limit = 0, 0.0, max(c.duration, int(span) + 1) * 100
        while used < span - SLACK and n < limit:
            v = abs(float(evaluate(speed, n)))
            if v == 0 and speed.keys and n >= speed.keys[-1].frame:
                break
            used += v
            n += 1
        dur = c.duration if frozen else max(1, n)
        back = speed.keys and float(speed.keys[0].value) < 0
        src = hi - Fraction(abs(float(evaluate(speed, 0)))).limit_denominator(100000) / fps if back else lo
    elif speed == 0:
        dur, src = c.duration, c.source_in
    else:
        s = abs(Fraction(speed).limit_denominator(100000))
        dur = c.duration if frozen else max(1, floor(span / s + SLACK))
        src = max(Fraction(0), hi - s / fps) if speed < 0 else lo
        if frozen:
            src = c.source_in
    if dur != c.duration:
        k = dur / c.duration
        c = map_keys(c, lambda a: a.scaled(k), speed=False)
        c = replace(c, markers=tuple(replace(m, frame=round(m.frame * k)) for m in c.markers))
    return clamp_fades(replace(c, speed=speed, duration=dur, source_in=src))


def freeze_frame(tl: Timeline, clip_id: str, frame: int, duration: int | None = None, ripple: bool = True) -> Timeline:
    """Hold the picture at timeline ``frame``.

    With ``duration`` the clip is cut there and a hold of that length goes in between, pushing what
    follows later (or covering it without ripple). With None the rest of the clip from ``frame`` on
    becomes the hold.
    """
    found = tl.find_clip(clip_id)
    if not found or found[0].locked or found[0].kind != "video" or not found[1].start <= frame < found[1].end:
        return tl
    track, c = found
    part = c if frame == c.start else cut_clip(c, frame, tl.fps)[1]
    hold = replace(part, id=new_id(), speed=0.0, link_id="", markers=())
    hold = map_keys(hold, lambda a: evaluate(a, 0), speed=False)
    if duration is None:
        return overwrite(tl, {track.id: [hold]}, frame)
    hold = clamp_fades(replace(hold, duration=max(1, int(duration)), fade_in=0, fade_out=0))
    return (insert if ripple else overwrite)(tl, {track.id: [hold]}, frame)


# ---------------------------------------------------------------- links, state


def link(tl: Timeline, ids: Iterable[str]) -> Timeline:
    """Link clips so that they move and trim together."""
    w = Work(tl)
    group = w.find(ids)
    if len(group) < 2:
        return tl
    fresh = new_id()
    for tid, c in group.values():
        w.swap(tid, {c.id: replace(c, link_id=fresh)})
    return w.done()


def unlink(tl: Timeline, ids: Iterable[str]) -> Timeline:
    w = Work(tl)
    for tid, c in w.find(ids, True).values():
        if c.link_id:
            w.swap(tid, {c.id: replace(c, link_id="")})
    return w.done()


def set_enabled(tl: Timeline, ids: Iterable[str], enabled: bool) -> Timeline:
    w = Work(tl)
    for tid, c in w.find(ids).values():
        if c.enabled != enabled:
            w.swap(tid, {c.id: replace(c, enabled=enabled)})
    return w.done()


# ---------------------------------------------------------------- tracks


def add_track(tl: Timeline, kind: str, index: int | None = None) -> Timeline:
    """Add a track at ``index`` among its kind, or after the last one (on top, for video)."""
    w = Work(tl)
    w.add_track(kind, index)
    return w.done()


def remove_track(tl: Timeline, track_id: str) -> Timeline:
    """Remove a track with everything on it."""
    t = tl.track(track_id)
    if t is None or t.locked:
        return tl
    w = Work(tl)
    w.tracks.remove(t)
    del w.clips[track_id]
    w.trans = [x for x in w.trans if x[3] != track_id]
    w.renumber()
    return w.done()


def move_track(tl: Timeline, track_id: str, index: int) -> Timeline:
    """Put a track at ``index`` among its kind."""
    t = tl.track(track_id)
    if t is None:
        return tl
    w = Work(tl)
    same = [x for x in w.of_kind(t.kind) if x.id != track_id]
    index = max(0, min(index, len(same)))
    same.insert(index, t)
    order = iter(same)
    w.tracks = [next(order) if x.kind == t.kind else x for x in w.tracks]
    w.renumber()
    return w.done()


def rename_track(tl: Timeline, track_id: str, name: str) -> Timeline:
    return set_track(tl, track_id, name=name.strip()) if name.strip() else tl


def set_track(tl: Timeline, track_id: str, **changes) -> Timeline:
    """Change a track's own settings: muted, solo, locked, sync_lock, height, gain_db ..."""
    t = tl.track(track_id)
    if t is None or all(getattr(t, k) == v for k, v in changes.items()):
        return tl
    new: Track = replace(t, **changes)
    return replace(tl, tracks=tuple(new if x is t else x for x in tl.tracks))


# ---------------------------------------------------------------- transitions


def add_transition(tl: Timeline, clip_a: str, clip_b: str, type: str, duration: int, align: str = "center",
                   params: dict | None = None, source_len: Sources = None) -> Timeline:
    """Join two touching clips, or fade one edge when the other id is "".

    ``align`` puts it around the cut ("center"), after it ("start") or before it ("end"). It takes the
    place of a transition already on that cut. With ``source_len`` it is held to the unused footage
    on each side, since both pictures play during the whole transition.
    """
    return add_transitions(tl, [(clip_a, clip_b, type, duration, align, params)], source_len)


def add_transitions(tl: Timeline, joins: Iterable[tuple], source_len: Sources = None) -> Timeline:
    """``add_transition`` for many cuts in one pass: (clip_a, clip_b, type, duration, align, params) of each."""
    w = Work(tl)
    where = {c.id: (t.id, c) for t in tl.tracks if not t.locked for c in t.clips}
    nothing = ("", None)
    after = {x[0].clip_a: x for x in w.trans if x[0].clip_a}  # by the clip they lead out of
    before = {x[0].clip_b: x for x in w.trans if x[0].clip_b}  # and into
    gone: set[int] = set()
    for clip_a, clip_b, type, duration, align, params in joins:
        (ta, a), (tb, b) = where.get(clip_a, nothing), where.get(clip_b, nothing)
        if (clip_a and a is None) or (clip_b and b is None) or (a is None and b is None):
            continue
        if a and b and (ta != tb or a.end != b.start):
            continue
        pre, post = _around_cut(a, b, max(1, int(duration)), align, tl.fps, source_len)
        # Make room beside transitions at the other ends of the two clips.
        if a and (x := before.get(a.id)):
            pre = min(pre, a.duration - x[2])
        if b and (x := after.get(b.id)):
            post = min(post, b.duration - x[1])
        if pre + post < 1:
            continue
        for x in (after.pop(clip_a, None), before.pop(clip_b, None)):
            if x is not None:
                gone.add(id(x))
                if before.get(x[0].clip_b) is x:
                    del before[x[0].clip_b]
                if after.get(x[0].clip_a) is x:
                    del after[x[0].clip_a]
        tid, cut = ta or tb, b.start if b else a.end
        x = [Transition(new_id(), type, clip_a, clip_b, cut - pre, pre + post, dict(params or {})), pre, post, tid]
        w.trans.append(x)
        if clip_a:
            after[clip_a] = x
        if clip_b:
            before[clip_b] = x
    w.trans = [x for x in w.trans if id(x) not in gone]
    return w.done()


def _around_cut(a: Clip | None, b: Clip | None, duration: int, align: str, fps, sources: Sources) -> tuple[int, int]:
    """Frames before and after the cut for a transition, held to the clips and their unused source."""
    if a is None:
        return 0, min(duration, b.duration)
    if b is None:
        return min(duration, a.duration), 0
    pre = {"start": 0, "end": duration}.get(align, duration // 2)
    post = duration - pre
    if sources is not None:
        tail, head = handles(a, fps, sources)[1], handles(b, fps, sources)[0]
        pre = pre if head is None else min(pre, head)
        post = post if tail is None else min(post, tail)
    return min(pre, a.duration), min(post, b.duration)


def remove_transitions(tl: Timeline, ids: Iterable[str]) -> Timeline:
    ids = set(ids)
    w = Work(tl)
    w.trans = [x for x in w.trans if x[0].id not in ids or w.track(x[3]).locked]
    return w.done()


def set_transition_duration(tl: Timeline, transition_id: str, duration: int, align: str | None = None,
                            source_len: Sources = None) -> Timeline:
    """Change a transition's length. It keeps its place on the cut unless ``align`` says otherwise."""
    w = Work(tl)
    x = next((x for x in w.trans if x[0].id == transition_id), None)
    if x is None or w.track(x[3]).locked:
        return tl
    tr, pre, post, tid = x
    by = {c.id: c for c in w.clips[tid]}
    a, b = by.get(tr.clip_a), by.get(tr.clip_b)
    if align is None:
        align = "end" if a and b and post == 0 else "start" if a and b and pre == 0 else "center"
    x[1], x[2] = _around_cut(a, b, max(1, int(duration)), align, tl.fps, source_len)
    for y, p, q, _ in w.trans:
        if a and y.clip_b == a.id:
            x[1] = min(x[1], a.duration - q)
        if b and y.clip_a == b.id:
            x[2] = min(x[2], b.duration - p)
    return w.done() if x[1] + x[2] > 0 else tl


def update_transition(tl: Timeline, transition_id: str, **changes) -> Timeline:
    """Change a transition's type or params."""
    for t in tl.tracks:
        for x in t.transitions:
            if x.id == transition_id and not t.locked:
                new = replace(x, **changes)
                return tl if new == x else set_track(tl, t.id, transitions=tuple(new if y is x else y for y in t.transitions))
    return tl


# ---------------------------------------------------------------- markers and ranges


def add_marker(tl: Timeline, marker: Marker | int, name: str = "", **fields) -> Timeline:
    """Add a marker, given whole or as a frame with name, note, color and duration."""
    m = marker if isinstance(marker, Marker) else Marker(max(0, int(marker)), name, **fields)
    return replace(tl, markers=tuple(sorted((*tl.markers, m), key=lambda x: x.frame)))


def remove_marker(tl: Timeline, marker_id: str) -> Timeline:
    left = tuple(m for m in tl.markers if m.id != marker_id)
    return tl if len(left) == len(tl.markers) else replace(tl, markers=left)


def update_marker(tl: Timeline, marker_id: str, **changes) -> Timeline:
    new = tuple(sorted((replace(m, **changes) if m.id == marker_id else m for m in tl.markers), key=lambda x: x.frame))
    return tl if new == tl.markers else replace(tl, markers=new)


def set_range(tl: Timeline, in_point: int | None, out_point: int | None) -> Timeline:
    """Set the in and out points (out is exclusive). A range that ends before it starts drops the older end."""
    if in_point is not None and out_point is not None and out_point <= in_point:
        in_point, out_point = (in_point, None) if out_point == tl.out_point else (None, out_point)
    return tl if (in_point, out_point) == (tl.in_point, tl.out_point) else replace(tl, in_point=in_point, out_point=out_point)


def snap_points(tl: Timeline, exclude_ids: Iterable[str] = ()) -> list[int]:
    """Frames worth snapping to: clip edges, markers, the in and out points and the start."""
    skip = set(exclude_ids)
    pts = {0}
    for t in tl.tracks:
        for c in t.clips:
            if c.id not in skip:
                pts.add(c.start)
                pts.add(c.start + c.duration)
    for m in tl.markers:
        pts.add(m.frame)
        if m.duration:
            pts.add(m.frame + m.duration)
    pts |= {p for p in (tl.in_point, tl.out_point) if p is not None}
    return sorted(pts)


# ---------------------------------------------------------------- compound clips


def make_compound(project: Project, timeline_id: str, ids: Iterable[str], name: str = "Compound clip") -> Project:
    """Put clips into a timeline of their own and leave one linked picture and sound clip in their place."""
    from .ops_edit import compound_from

    return compound_from(project, timeline_id, ids, name)[0]


from .ops_check import validate, validate_project  # noqa: E402,F401
from .ops_edit import *  # noqa: E402,F403
from .ops_multicam import *  # noqa: E402,F403
