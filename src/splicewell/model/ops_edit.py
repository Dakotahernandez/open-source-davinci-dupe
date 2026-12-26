"""Edits built on ``ops``: three and four point edits, selection, match frame, joining, compound clips."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from math import ceil, floor

from . import ops
from .ops_core import (
    SLACK,
    Sources,
    Work,
    _map_effects,
    clamp_fades,
    handles,
    is_endless,
    map_keys,
    subtract_ranges,
    trim_head,
    trim_tail,
)
from .params import Animated
from .types import (
    Clip,
    MediaItem,
    Project,
    Timeline,
    Track,
    Transition,
    new_id,
    source_time,
)

__all__ = [
    "MatchFrame", "add_transitions_at_cuts", "append", "clips_at", "clips_in_range", "close_all_gaps", "compound_clips",
    "compound_from", "decompose", "edit_source", "fit_to_fill", "gaps", "is_through_edit", "join_through_edits", "match_frame",
    "nudge", "out_of_sync", "place_on_top", "replace_source", "resync", "select_from", "set_duration", "swap_clips",
    "three_point", "through_edits", "trim_to",
]


# ---------------------------------------------------------------- three and four point edits


def three_point(item: MediaItem, tl: Timeline, playhead: int, mark_in: Fraction | None = None, mark_out: Fraction | None = None,
                use_range: bool = True, fit: bool = False) -> tuple[Clip | None, Clip | None, int]:
    """Clips for a source edit and the frame to put them at, from up to four marks.

    The source marks are in seconds. On the timeline the in and out points count, else the playhead.
    * In and out on the timeline: the clip fills that range, from the source in point on. With only a
      source out point it is filled backwards from there. When both ends of both are marked the source
      out point gives way, or with ``fit`` the speed changes so that everything fits.
    * Only an out point on the timeline: the source ends there.
    """
    a = mark_in if mark_in is not None else item.mark_in
    b = mark_out if mark_out is not None else item.mark_out
    r0, r1 = (tl.in_point, tl.out_point) if use_range else (None, None)
    v, s = ops.media_clips(item, tl, 0, a, b)
    lead = v or s
    if lead is None:
        return None, None, playhead
    at = playhead if r0 is None else r0
    if r1 is not None and r0 is None:
        room = min(lead.duration, r1)
        v, s = (c and trim_head(c, lead.duration - room, tl.fps) for c in (v, s))
        at = r1 - room
    elif r0 is not None and r1 is not None:
        want = r1 - r0
        still = item.kind == "image"
        if fit and not still:
            speed = float(Fraction(lead.duration, want)) if b is None else float((Fraction(b) - Fraction(a or 0)) * tl.fps / want)
            v, s = (c and clamp_fades(replace(c, duration=want, speed=speed)) for c in (v, s))
        elif a is None and b is not None:  # back from the source out point
            grow = want - lead.duration
            v, s = (c and trim_head(c, max(-grow, -floor(c.source_in * tl.fps + SLACK)), tl.fps) for c in (v, s))
            at = r1 - (v or s).duration
        else:
            room = floor((item.duration - lead.source_in) * tl.fps + SLACK)
            size = want if still else max(1, min(want, room))
            v, s = (c and trim_tail(c, size - c.duration) for c in (v, s))
    return (v and replace(v, start=at)), (s and replace(s, start=at)), at


def edit_source(tl: Timeline, item: MediaItem, playhead: int, video_track: str = "", audio_track: str = "", mode: str = "insert",
                mark_in: Fraction | None = None, mark_out: Fraction | None = None, use_range: bool = True) -> Timeline:
    """Edit a media item into the timeline.

    ``mode`` is "insert", "overwrite", "fit" (overwrite the marked range at the speed that fills it),
    "append" or "top" (on the first free video track above). An empty track id leaves that part out.
    """
    v, a, at = three_point(item, tl, playhead, mark_in, mark_out, use_range and mode not in ("append", "top"), mode == "fit")
    if v and a and not (video_track and audio_track):
        v, a = replace(v, link_id=""), replace(a, link_id="")
    put = {}
    if v and video_track:
        put[video_track] = [v]
    if a and audio_track:
        put[audio_track] = [a]
    if not put:
        return tl
    if mode == "append":
        return append(tl, put)
    if mode == "top":
        return place_on_top(tl, v if video_track else None, a if audio_track else None, at)
    return (ops.insert if mode == "insert" else ops.overwrite)(tl, put, at)


def fit_to_fill(tl: Timeline, item: MediaItem, video_track: str = "", audio_track: str = "", mark_in: Fraction | None = None,
                mark_out: Fraction | None = None) -> Timeline:
    """Fill the range between the timeline's in and out points with the marked source, at whatever speed that takes."""
    if tl.in_point is None or tl.out_point is None:
        return tl
    return edit_source(tl, item, 0, video_track, audio_track, "fit", mark_in, mark_out)


def append(tl: Timeline, clips_by_track: Mapping[str, Sequence[Clip]]) -> Timeline:
    """Put clips after the last clip of the tracks they go to."""
    end = max((t.clips[-1].end for t in tl.tracks if t.id in clips_by_track and t.clips), default=0)
    return ops.overwrite(tl, clips_by_track, end)


def place_on_top(tl: Timeline, video: Clip | None, audio: Clip | None, frame: int) -> Timeline:
    """Put a clip above everything at ``frame``, and its sound on the first free audio track. Nothing is replaced."""
    w = Work(tl)
    put: dict[str, list[Clip]] = {}
    for c, kind in ((video, "video"), (audio, "audio")):
        if c is None:
            continue
        f0, f1 = frame, frame + c.duration
        order = w.of_kind(kind)
        used = [i for i, t in enumerate(order) if any(x.start < f1 and x.end > f0 for x in w.clips[t.id])]
        free = [t for i, t in enumerate(order) if not t.locked and i not in used and (kind == "audio" or i > max(used, default=-1))]
        put[free[0].id if free else w.add_track(kind)] = [c]
    return ops.overwrite(w.done(), put, frame) if put else tl


def replace_source(tl: Timeline, clip_id: str, item: MediaItem, source_in: Fraction | None = None, frame: int | None = None,
                   linked: bool = True) -> Timeline:
    """Show other media in a clip's place, keeping its effects, grade, sound settings and length.

    ``source_in`` (default the item's in point) lands on timeline ``frame`` (default the clip's
    first). Media too short to fill the place leaves space at the end.
    """
    w = Work(tl)
    group = w.find((clip_id,), linked)
    if clip_id not in group:
        return tl
    still = item.kind == "image"
    anchor = group[clip_id][1].start if frame is None else frame
    t = Fraction(source_in if source_in is not None else item.mark_in or 0)
    for tid, c in group.values():
        kind = w.track(tid).kind
        if c.kind != "media" or (kind == "video" and item.video is None) or (kind == "audio" and item.audio is None):
            continue
        n = replace(c, media_id=item.id, name=item.name, speed=c.speed if not isinstance(c.speed, Animated) and c.speed > 0 else 1.0)
        n = replace(n, source_in=Fraction(0) if still else t)
        if not still:
            src = source_time(n, c.start - anchor, tl.fps)
            step = Fraction(n.speed).limit_denominator(100000) / tl.fps
            src = max(Fraction(0), min(src, item.duration - step * c.duration))
            n = replace(n, source_in=src)
            tail = handles(replace(n, duration=1), tl.fps, item.duration)[1]
            if tail is not None and tail + 1 < n.duration:
                n = trim_tail(n, tail + 1 - n.duration)
        w.swap(tid, {c.id: n})
    return w.done()


# ---------------------------------------------------------------- small edits


def trim_to(tl: Timeline, clip_id: str, edge: str, frame: int, ripple: bool = False, linked: bool = True, source_len: Sources = None) -> Timeline:
    """Bring a clip's edge to ``frame``: "trim start to playhead" and "extend to playhead"."""
    found = tl.find_clip(clip_id)
    if not found:
        return tl
    return ops.trim(tl, clip_id, edge, frame - (found[1].start if edge == "in" else found[1].end), ripple, linked, source_len)


def set_duration(tl: Timeline, clip_id: str, duration: int, ripple: bool = False, linked: bool = True, source_len: Sources = None) -> Timeline:
    found = tl.find_clip(clip_id)
    return ops.trim(tl, clip_id, "out", max(1, duration) - found[1].duration, ripple, linked, source_len) if found else tl


def nudge(tl: Timeline, ids: Iterable[str], dframes: int, linked: bool = True) -> Timeline:
    """Move clips a little, stopping at their neighbours instead of covering them."""
    w = Work(tl)
    group = w.find(ids, linked)
    lo, hi = -min((c.start for _, c in group.values()), default=0), None
    for tid in {t for t, _ in group.values()}:
        cs = sorted(w.clips[tid], key=lambda c: c.start)
        for a, b in zip(cs, cs[1:], strict=False):
            if a.id not in group and b.id in group:
                lo = max(lo, a.end - b.start)
            elif a.id in group and b.id not in group:
                hi = b.start - a.end if hi is None else min(hi, b.start - a.end)
    d = max(lo, dframes) if hi is None else max(lo, min(hi, dframes))
    if not group or d == 0:
        return tl
    for tid in {t for t, _ in group.values()}:
        w.swap(tid, {i: replace(c, start=c.start + d) for i, (t, c) in group.items() if t == tid})
    return w.done()


def swap_clips(tl: Timeline, clip_a: str, clip_b: str, linked: bool = True) -> Timeline:
    """Exchange two clips, with their linked clips. On one track what lies between them keeps its order
    and moves over by the difference in length, so nothing after the later clip moves."""
    w = Work(tl)
    ga, gb = w.find((clip_a,), linked), w.find((clip_b,), linked)
    if clip_a not in ga or clip_b not in gb or clip_a == clip_b or set(ga) & set(gb):
        return tl
    (ta, a), (tb, b) = ga[clip_a], gb[clip_b]
    if ta != tb:
        moves = [(ga, b.start - a.start), (gb, a.start - b.start)]
        to = {ta: tb, tb: ta}
    else:
        if a.start > b.start:
            (ga, a), (gb, b) = (gb, b), (ga, a)
        tracks = {t for t, _ in (*ga.values(), *gb.values())}
        links: set[str] = set()
        between = {}
        for t in tracks:
            for c in w.clips[t]:
                if c.id not in ga and c.id not in gb and a.start <= c.start and c.end <= b.end:
                    between[c.id] = (t, c)
                    links.add(c.link_id)
        for t in w.tracks:
            if not t.locked:
                between |= {c.id: (t.id, c) for c in w.clips[t.id] if c.link_id and c.link_id in links and c.id not in ga and c.id not in gb}
        moves = [(between, b.duration - a.duration), (ga, b.end - a.duration - a.start), (gb, a.start - b.start)]
        to = {}
    everyone = {i for g, _ in moves for i in g}
    for t in {t for g, _ in moves for t, _ in g.values()}:
        w.swap(t, dict.fromkeys(everyone))
    for group, d in moves:
        lead = a.id if group is ga else b.id
        for t, c in group.values():
            n = replace(c, start=c.start + d)
            if n.start < 0:
                if n.end <= 0:
                    continue
                n = trim_head(n, -n.start, tl.fps, is_endless(c))
            tid = to.get(t, t) if c.id == lead else t
            w.clear(tid, n.start, n.end)
            w.put(tid, n)
    return w.done()


def add_transitions_at_cuts(tl: Timeline, ids: Iterable[str], type: str, duration: int, source_len: Sources = None) -> Timeline:
    """A transition on every cut between two of the clips. Cuts that have one already keep it."""
    ids, joins = set(ids), []
    for t in tl.tracks:
        have = {(x.clip_a, x.clip_b) for x in t.transitions}
        joins += [(a.id, b.id, type, duration, "center", None) for a, b in zip(t.clips, t.clips[1:], strict=False)
                  if a.id in ids and b.id in ids and a.end == b.start and (a.id, b.id) not in have]
    return ops.add_transitions(tl, joins, source_len) if joins else tl


# ---------------------------------------------------------------- gaps


def gaps(tl: Timeline, track_id: str) -> list[tuple[int, int]]:
    """The empty stretches of a track before its last clip."""
    t = tl.track(track_id)
    return subtract_ranges((0, t.clips[-1].end), ((c.start, c.end) for c in t.clips)) if t and t.clips else []


def close_all_gaps(tl: Timeline, track_id: str | None = None) -> Timeline:
    """Close every gap on a track, or with None every stretch where all sync-locked tracks are empty."""
    if track_id is not None:
        for _, b in reversed(gaps(tl, track_id)):
            tl = ops.close_gap(tl, track_id, b - 1)
        return tl
    w = Work(tl)
    tids = w.ripple_tracks(())
    clips = [(c.start, c.end) for t in tids for c in w.clips[t]]
    empty = subtract_ranges((0, max((e for _, e in clips), default=0)), clips)
    if not empty:
        return tl
    w._close_plain(empty, set(), None)
    return w.done()


# ---------------------------------------------------------------- finding and selecting


def select_from(tl: Timeline, frame: int, forward: bool = True, track_ids: Iterable[str] | None = None) -> frozenset[str]:
    """Clips from ``frame`` on (a clip under it counts), or all those before it."""
    only = None if track_ids is None else set(track_ids)
    return frozenset(c.id for t in tl.tracks if not t.locked and (only is None or t.id in only) for c in t.clips
                     if (c.end > frame if forward else c.start < frame))


def clips_at(tl: Timeline, frame: int, track_ids: Iterable[str] | None = None) -> list[tuple[Track, Clip]]:
    """What is under ``frame``, top video track first, then sound."""
    only = None if track_ids is None else set(track_ids)
    order = [t for t in reversed(tl.tracks) if t.kind == "video"] + [t for t in tl.tracks if t.kind != "video"]
    return [(t, c) for t in order if only is None or t.id in only for c in t.clips if c.start <= frame < c.end]


def clips_in_range(tl: Timeline, f0: int, f1: int, track_ids: Iterable[str] | None = None) -> frozenset[str]:
    """Clips that touch ``[f0, f1)``, for a rubber band."""
    only = None if track_ids is None else set(track_ids)
    return frozenset(c.id for t in tl.tracks if only is None or t.id in only for c in t.clips if c.start < f1 and c.end > f0)


@dataclass(frozen=True, slots=True)
class MatchFrame:
    media_id: str
    time: Fraction  # source seconds
    clip_id: str
    track_id: str
    timeline_id: str  # the timeline holding the clip: another one when it is inside a compound clip


def match_frame(project: Project, tl: Timeline, frame: int, track_id: str | None = None, depth: int = 0) -> MatchFrame | None:
    """Which media, and which moment of it, is on top at ``frame``. Looks into compound clips."""
    for t, c in clips_at(tl, frame, None if track_id is None else (track_id,)):
        if not c.enabled or (t.muted and track_id is None):
            continue
        at = source_time(c, frame - c.start, tl.fps)
        if c.kind == "media":
            return MatchFrame(c.media_id, at, c.id, t.id, tl.id)
        if c.kind == "compound" and depth < 8 and (inner := project.timeline(c.timeline_id)):
            own = [x.id for x in inner.tracks if x.kind == t.kind]
            if c.angle:
                own = own[c.angle - 1:c.angle]
            if (m := match_frame(project, replace(inner, tracks=tuple(x for x in inner.tracks if x.id in own)),
                                 floor(at * inner.fps + Fraction(1, 1000)), None, depth + 1)):
                return m
    return None


def out_of_sync(tl: Timeline) -> dict[str, int]:
    """Linked clips that slipped against their partner, as {clip id: frames late}. Early is negative.

    Sound is measured against the picture it is linked to, and other clips against the first of the link.
    """
    groups: dict[str, list[tuple[int, Clip]]] = {}
    for i, t in enumerate(tl.tracks):
        for c in t.clips:
            if c.link_id and c.kind in ("media", "compound"):
                groups.setdefault(c.link_id, []).append((i, c))
    out = {}
    for g in groups.values():
        if len(g) < 2:
            continue
        for _, c in g[1:]:
            same = [a for _, a in g if a.id != c.id and (a.media_id, a.timeline_id, a.speed) == (c.media_id, c.timeline_id, c.speed)
                    and a.start < c.end and a.end > c.start]
            if not same or isinstance(c.speed, Animated) or c.speed == 0:
                continue
            a = same[0]
            if a.start == c.start and a.source_in == c.source_in:
                continue  # as nearly all are: this runs after every edit, over the whole timeline
            v = Fraction(c.speed).limit_denominator(100000)
            late = (source_time(a, c.start - a.start, tl.fps) - c.source_in) * tl.fps / v
            if abs(late) >= Fraction(1, 2):
                out[c.id] = round(late)
    return out


def resync(tl: Timeline, clip_id: str, by: str = "move") -> Timeline:
    """Bring a clip back in step with its partner, by moving it or by slipping what it plays."""
    late = out_of_sync(tl).get(clip_id)
    if not late:
        return tl
    if by == "slip":
        return ops.slip(tl, clip_id, late, linked=False)
    return ops.move_clips(tl, [clip_id], -late, linked=False)


# ---------------------------------------------------------------- through edits


def is_through_edit(a: Clip, b: Clip, fps: Fraction) -> bool:
    """True when a cut can be taken out with no visible or audible change."""
    return a.end == b.start and _joined(a, b, fps) is not None


def _joined(a: Clip, b: Clip, fps: Fraction) -> Clip | None:
    if a.kind != b.kind or a.media_id != b.media_id or a.timeline_id != b.timeline_id or a.angle != b.angle:
        return None
    if a.fade_out or b.fade_in or a.audio.fade_out or b.audio.fade_in:
        return None
    if a.kind != "adjustment" and abs(source_time(a, a.duration, fps) - b.source_in) > Fraction(1, 1000) / fps:
        return None
    whole = trim_tail(a, b.duration)
    back = trim_head(b, -a.duration, fps)
    same = replace(
        back, id=a.id, start=a.start, name=a.name, link_id=a.link_id, color_tag=a.color_tag, markers=a.markers, source_in=a.source_in,
        fade_in=a.fade_in, fade_out=a.fade_out, audio=replace(back.audio, fade_in=a.audio.fade_in, fade_out=a.audio.fade_out),
        effects=tuple(replace(e, id=x.id) for e, x in zip(back.effects, a.effects, strict=False)) if len(back.effects) == len(a.effects) else back.effects,
    )
    if same != whole:
        return None
    marks = a.markers + tuple(replace(m, frame=m.frame + a.duration) for m in b.markers)
    return clamp_fades(replace(whole, markers=marks, fade_out=b.fade_out, audio=replace(whole.audio, fade_out=b.audio.fade_out)))


def through_edits(tl: Timeline, ids: Iterable[str] | None = None) -> list[tuple[str, str, str]]:
    """Cuts that change nothing, as (track id, clip before, clip after)."""
    ids = None if ids is None else set(ids)
    return [(t.id, a.id, b.id) for t in tl.tracks for a, b in zip(t.clips, t.clips[1:], strict=False)
            if a.end == b.start and (ids is None or a.id in ids or b.id in ids) and _joined(a, b, tl.fps)]


def join_through_edits(tl: Timeline, ids: Iterable[str] | None = None) -> Timeline:
    """Take out cuts that change nothing: all of them, or those on the named clips. A cut with a transition stays."""
    ids = None if ids is None else set(ids)
    w = Work(tl)
    busy = {x[0].clip_a for x in w.trans if x[0].clip_a and x[0].clip_b}
    merged: dict[str, str] = {}
    for t in tl.tracks:
        if t.locked or len(t.clips) < 2:
            continue
        out = [t.clips[0]]
        for before, b in zip(t.clips, t.clips[1:], strict=False):
            a = out[-1]
            named = ids is None or before.id in ids or b.id in ids
            if named and before.id not in busy and a.end == b.start and (n := _joined(a, b, tl.fps)):
                out[-1] = n
                merged[b.id] = a.id
            else:
                out.append(b)
        w.clips[t.id] = out
    if not merged:
        return tl
    for x in w.trans:
        x[0] = replace(x[0], clip_a=merged.get(x[0].clip_a, x[0].clip_a), clip_b=merged.get(x[0].clip_b, x[0].clip_b))
    return w.done()


# ---------------------------------------------------------------- compound clips


def _shift_track(t: Track, d: int) -> Track:
    """A track's own keyframes, moved by ``d`` frames."""
    fn = lambda a: a.shifted(d)  # noqa: E731
    return replace(t, gain_db=fn(t.gain_db) if isinstance(t.gain_db, Animated) else t.gain_db,
                   pan=fn(t.pan) if isinstance(t.pan, Animated) else t.pan, effects=_map_effects(t.effects, fn))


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
    held = {t for t, _ in chosen.values()}
    used = [t for t in tl.tracks if t.id in held]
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
        n = Track(new_id(), t.kind, t.name, clips, trans, muted=t.muted)
        if t.id != home[t.kind]:  # the outer track no longer adds these, so they go inside
            n = _shift_track(replace(n, gain_db=t.gain_db, pan=t.pan, effects=t.effects), -f0)
        inner_tracks.append(n)
    inner = Timeline(inner_id, name, tl.width, tl.height, tl.fps, tl.sample_rate, tuple(inner_tracks), start_timecode="00:00:00:00")
    tidy = Work(inner)
    tidy.renumber()
    return project.with_timeline(w.done()).with_timeline(tidy.done()), inner_id


def compound_clips(project: Project, inner_id: str, tl: Timeline, frame: int, angle: int = 0) -> tuple[Clip | None, Clip | None]:
    """Linked picture and sound clips that play another timeline, like ``media_clips`` for media.

    None for both when the other timeline is empty, or holds ``tl`` somewhere inside it.
    """
    inner = project.timeline(inner_id)
    if inner is None or not inner.duration or _contains(project, inner_id, tl.id):
        return None, None
    n = max(1, floor(Fraction(inner.duration) / inner.fps * tl.fps + SLACK))
    has = {t.kind for t in inner.tracks if t.clips}
    link = new_id() if {"video", "audio"} <= has else ""
    make = lambda: Clip(new_id(), "compound", inner.name, max(0, frame), n, timeline_id=inner_id, link_id=link, angle=angle)  # noqa: E731
    return make() if "video" in has else None, make() if "audio" in has else None


def _contains(project: Project, outer: str, inner: str, seen: frozenset[str] = frozenset()) -> bool:
    if outer == inner:
        return True
    tl = project.timeline(outer)
    if tl is None or outer in seen:
        return False
    return any(_contains(project, i, inner, seen | {outer}) for i in {c.timeline_id for t in tl.tracks for c in t.clips if c.kind == "compound"})


def decompose(project: Project, timeline_id: str, clip_id: str) -> Project:
    """Put a compound clip's own clips back in its place, on its track and the ones after it.

    A clip that shows one angle gives the clips of that angle only. Works for clips that play
    forwards at a constant speed; otherwise nothing changes. The inner timeline stays in the project.
    """
    tl = project.timeline(timeline_id)
    if tl is None:
        return project
    w = Work(tl)
    group = {i: x for i, x in w.find((clip_id,), True).items() if x[1].kind == "compound"}
    if clip_id not in group:
        return project
    links: dict[tuple[str, str], str] = {}
    for tid, c in group.values():
        inner = project.timeline(c.timeline_id)
        if inner is None or isinstance(c.speed, Animated) or c.speed <= 0:
            return project
        w.swap(tid, {c.id: None})
        kind = w.track(tid).kind
        rate = tl.fps / inner.fps / Fraction(c.speed).limit_denominator(100000)  # outer frames for each inner frame
        first = c.source_in * inner.fps
        own = [t for t in inner.tracks if t.kind == kind]
        if c.angle:
            own = own[c.angle - 1:c.angle]
        solo = any(t.solo for t in own)
        level = [t.id for t in w.of_kind(kind)].index(tid)
        for t in own:
            if not t.clips:
                continue
            names, clips = {}, []
            for x in t.clips:
                s = c.start + ceil((x.start - first) * rate - Fraction(1, 2))
                e = c.start + ceil((x.end - first) * rate - Fraction(1, 2))
                if e <= c.start or s >= c.end or e <= s:
                    continue
                n = replace(x, id=new_id(), start=s, duration=e - s)
                if rate != 1:
                    n = map_keys(n, lambda a, k=float(rate): a.scaled(k), speed=False)
                    if isinstance(n.speed, Animated):
                        k = float(c.speed)
                        n = replace(n, speed=Animated(tuple(replace(q, frame=q.frame * float(rate), value=q.value * k) for q in n.speed.keys)))
                    else:
                        n = replace(n, speed=n.speed * c.speed)
                    n = replace(n, markers=tuple(replace(m, frame=round(m.frame * rate)) for m in n.markers))
                if s < c.start:
                    n = trim_head(n, c.start - s, tl.fps)
                if n.end > c.end:
                    n = trim_tail(n, c.end - n.end)
                key = (c.timeline_id, x.link_id)
                n = replace(n, link_id=links.setdefault(key, new_id()) if x.link_id else "", enabled=x.enabled and c.enabled and not t.muted and (t.solo or not solo))
                names[x.id] = n.id
                clips.append(clamp_fades(n))
            if not clips:
                continue
            f0, f1 = min(x.start for x in clips), max(x.end for x in clips)
            while True:
                order = w.of_kind(kind)
                if level >= len(order):
                    w.add_track(kind)
                    continue
                if not order[level].locked and not any(x.start < f1 and x.end > f0 for x in w.clips[order[level].id]):
                    break
                level += 1
            home = w.of_kind(kind)[level].id
            for n in clips:
                w.put(home, n)
            by = {n.id: n for n in clips}
            for x in t.transitions:
                if (x.clip_a and x.clip_a not in names) or (x.clip_b and x.clip_b not in names):
                    continue
                a, b = names.get(x.clip_a, ""), names.get(x.clip_b, "")
                cut = by[b].start if b else by[a].end
                inner_cut = next(k.start for k in t.clips if k.id == x.clip_b) if b else next(k.end for k in t.clips if k.id == x.clip_a)
                pre, post = round((inner_cut - x.start) * rate), round((x.end - inner_cut) * rate)
                w.trans.append([Transition(new_id(), x.type, a, b, cut - pre, pre + post, x.params), pre, post, home])
            level += 1
    return project.with_timeline(w.done())

