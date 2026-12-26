"""The machinery under ``ops``: clip surgery, a working copy of a timeline, and rippling.

``Work`` is a mutable scratch copy that lives inside one operation. The operation changes it and
``done`` turns it back into an immutable Timeline, sharing every track that did not change and
settling the transitions. Nothing here is shared between calls, so the public functions stay pure.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping
from dataclasses import fields, replace
from fractions import Fraction
from math import floor
from operator import attrgetter

from .params import Animated, Param, evaluate, map_params
from .types import (
    Clip,
    EffectInstance,
    Grade,
    Marker,
    Project,
    Timeline,
    Track,
    new_id,
    source_time,
)

BIG = 1 << 40
SLACK = Fraction(1, 10)  # frames of rounding error allowed at the end of a file
KIND_ORDER = {"video": 0, "audio": 1, "subtitle": 2}

# What a function's ``source_len`` may be: a length in seconds, a dict of lengths in seconds by media
# or timeline id, or the Project to look them up in. A length of 0 means endless (stills). With None
# the end of the source is not known, and only its start is respected.
Sources = None | int | float | Fraction | Mapping | Project


# ---------------------------------------------------------------- keyframes


def _map_effects(effects: tuple[EffectInstance, ...], fn) -> tuple[EffectInstance, ...]:
    if not any(isinstance(v, Animated) for e in effects for v in e.params.values()):
        return effects
    return tuple(replace(e, params=map_params(e.params, fn)) for e in effects)


def _map_grade(grade: Grade, fn) -> Grade:
    nodes = tuple(
        n if _map_effects(n.effects, fn) is n.effects and _map_effects(n.matte, fn) is n.matte
        else replace(n, effects=_map_effects(n.effects, fn), matte=_map_effects(n.matte, fn)) for n in grade.nodes
    )
    return grade if all(a is b for a, b in zip(nodes, grade.nodes, strict=True)) else replace(grade, nodes=nodes)


_TRANSFORM_KEYS = ("x", "y", "scale_x", "scale_y", "rotation", "anchor_x", "anchor_y", "crop_left", "crop_right",
                   "crop_top", "crop_bottom", "crop_soft")


def map_keys(clip: Clip, fn: Callable[[Animated], Param], speed: bool = True) -> Clip:
    """Apply ``fn`` to every animated value the clip owns."""
    ch: dict = {}
    t = {k: fn(v) for k in _TRANSFORM_KEYS if isinstance(v := getattr(clip.transform, k), Animated)}
    if t:
        ch["transform"] = replace(clip.transform, **t)
    if isinstance(clip.opacity, Animated):
        ch["opacity"] = fn(clip.opacity)
    if speed and isinstance(clip.speed, Animated):
        ch["speed"] = fn(clip.speed)
    a = {k: fn(v) for k in ("gain_db", "pan") if isinstance(v := getattr(clip.audio, k), Animated)}
    if a:
        ch["audio"] = replace(clip.audio, **a)
    if (fx := _map_effects(clip.effects, fn)) is not clip.effects:
        ch["effects"] = fx
    if (g := _map_grade(clip.grade, fn)) is not clip.grade:
        ch["grade"] = g
    if clip.generator and (fx := _map_effects((clip.generator,), fn))[0] is not clip.generator:
        ch["generator"] = fx[0]
    return replace(clip, **ch) if ch else clip


# ---------------------------------------------------------------- one clip

_FIELDS = tuple(f.name for f in fields(Clip))
_values = attrgetter(*_FIELDS)
_START = _FIELDS.index("start")


def at_start(clip: Clip, start: int) -> Clip:
    """``replace(clip, start=start)`` at a fraction of the cost, for ripples that move thousands of clips."""
    v = _values(clip)
    return Clip(*v[:_START], start, *v[_START + 1:])


def clamp_fades(clip: Clip) -> Clip:
    """Fades never longer than the clip, and never crossing."""
    d, a = clip.duration, clip.audio
    fi, ai = min(clip.fade_in, d), min(a.fade_in, d)
    fo, ao = min(clip.fade_out, d - fi), min(a.fade_out, d - ai)
    if (ai, ao) != (a.fade_in, a.fade_out):
        clip = replace(clip, audio=replace(a, fade_in=ai, fade_out=ao))
    return clip if (fi, fo) == (clip.fade_in, clip.fade_out) else replace(clip, fade_in=fi, fade_out=fo)


def is_endless(clip: Clip, sources: Sources = None) -> bool:
    """True when a clip can be made as long as you like: titles, generators, stills, freezes."""
    if clip.kind not in ("media", "compound"):
        return True
    if not isinstance(clip.speed, Animated) and clip.speed == 0:
        return True
    n = source_seconds(clip, sources)
    return n is not None and n <= 0


def source_seconds(clip: Clip, sources: Sources) -> Fraction | None:
    """Length of the clip's source. None when unknown, 0 when endless."""
    if sources is None:
        return None
    if isinstance(sources, Project):
        if clip.kind == "compound":
            inner = sources.timeline(clip.timeline_id)
            return None if inner is None else Fraction(inner.duration) / inner.fps or None
        item = sources.media_item(clip.media_id)
        return None if item is None else item.duration
    if isinstance(sources, Mapping):
        n = sources.get(clip.timeline_id if clip.kind == "compound" else clip.media_id)
        return None if n is None else Fraction(n)
    return Fraction(sources)


def source_range(clip: Clip, fps: Fraction) -> tuple[Fraction, Fraction]:
    """The stretch of the source the clip uses, in seconds: (first, just after the last), low to high.

    A frame at speed s covers |s| / fps seconds, starting at its own source time, also in reverse.
    """
    if not isinstance(clip.speed, Animated):
        a = clip.source_in
        b = source_time(clip, clip.duration - 1, fps)
        return min(a, b), max(a, b) + abs(Fraction(clip.speed).limit_denominator(100000)) / fps
    lo = hi = acc = 0.0
    for f in range(clip.duration):
        v = float(evaluate(clip.speed, f))
        lo, hi = min(lo, acc), max(hi, acc + abs(v))
        acc += v
    q = 1000000
    return (clip.source_in + Fraction(lo).limit_denominator(q) / fps, clip.source_in + Fraction(hi).limit_denominator(q) / fps)


def _ramp_room(clip: Clip, fps: Fraction, length: Fraction | None, step: int) -> int | None:
    """Frames a speed-ramped clip can grow at its head (step -1) or tail (+1)."""
    keys = clip.speed.keys
    if not keys:
        return None
    edge = keys[-1].frame if step > 0 else keys[0].frame
    f = clip.duration if step > 0 else -1
    pos = float(source_time(clip, clip.duration, fps) * fps) if step > 0 else float(clip.source_in * fps)
    top = float(length * fps) if length is not None else float("inf")
    slack, n = float(SLACK), 0
    while True:
        v = float(evaluate(clip.speed, f))
        if step < 0:
            pos -= v
        if (f - edge) * step >= 0:  # the speed is constant from here on
            if v == 0:
                return None
            # Room left before the source runs out in the direction this edge travels.
            if step > 0:
                room = (top - pos) / v if v > 0 else (pos / -v) + 1
            else:
                room = pos / v + 1 if v > 0 else (top - pos + v) / -v + 1
            return None if room == float("inf") else max(0, n + max(0, floor(room + slack)))
        if pos < -slack * abs(v) or pos + abs(v) > top + slack * abs(v):
            return n
        if step > 0:
            pos += v
        n, f = n + 1, f + step


def handles(clip: Clip, fps: Fraction, sources: Sources = None) -> tuple[int | None, int | None]:
    """Frames of unused source before and after the clip. None where there is no limit."""
    if is_endless(clip, sources):
        return None, None
    length = source_seconds(clip, sources)
    if isinstance(clip.speed, Animated):
        return _ramp_room(clip, fps, length, -1), _ramp_room(clip, fps, length, 1)
    step = abs(Fraction(clip.speed).limit_denominator(100000)) / fps
    lo, hi = source_range(clip, fps)
    below = max(0, floor(lo / step + SLACK))
    above = None if length is None else max(0, floor((length - hi) / step + SLACK))
    return (below, above) if clip.speed > 0 else (above, below)


def trim_head(clip: Clip, d: int, fps: Fraction, endless: bool = False) -> Clip:
    """Take ``d`` frames off the front, or add them when negative. The rest stays where it was."""
    if d == 0:
        return clip
    src = source_time(clip, d, fps)
    if endless and clip.kind == "media":
        src = max(Fraction(0), src)
    c = map_keys(clip, lambda a: a.shifted(-d))
    marks = tuple(replace(m, frame=m.frame - d) for m in clip.markers) if clip.markers else ()
    return clamp_fades(replace(c, start=clip.start + d, duration=clip.duration - d, source_in=src, markers=marks))


def trim_tail(clip: Clip, d: int) -> Clip:
    """Make the clip ``d`` frames longer at its end, or shorter when negative."""
    return clip if d == 0 else clamp_fades(replace(clip, duration=clip.duration + d))


def cut_clip(clip: Clip, frame: int, fps: Fraction) -> tuple[Clip, Clip]:
    """Two clips that play exactly like the one, joined at timeline ``frame``. The right one has a new id."""
    n = frame - clip.start
    left = replace(trim_tail(replace(clip, fade_out=0, audio=replace(clip.audio, fade_out=0)), n - clip.duration),
                   markers=tuple(m for m in clip.markers if m.frame < n))
    right = replace(clip, id=new_id(), fade_in=0, audio=replace(clip.audio, fade_in=0),
                    markers=tuple(m for m in clip.markers if m.frame >= n))
    return left, trim_head(right, n, fps)


# ---------------------------------------------------------------- the working copy


class Work:
    def __init__(self, tl: Timeline):
        self.tl = tl
        self.fps = tl.fps
        self.tracks: list[Track] = list(tl.tracks)
        self.clips: dict[str, list[Clip]] = {t.id: list(t.clips) for t in tl.tracks}
        # Transitions are kept as (transition, frames before the cut, frames after it), so they ride
        # along with their cut wherever it goes.
        self.trans: list[list] = []
        for t in tl.tracks:
            if t.transitions:
                by = {c.id: c for c in t.clips}
                for x in t.transitions:
                    a, b = by.get(x.clip_a), by.get(x.clip_b)
                    cut = b.start if b else a.end if a else x.start
                    self.trans.append([x, max(0, cut - x.start), max(0, x.end - cut), t.id])
        self.markers = tl.markers
        self.in_point, self.out_point = tl.in_point, tl.out_point
        self.cuts: list[tuple[str, int]] = []  # links whose clips were cut, and where

    # ---- looking things up
    def track(self, tid: str) -> Track | None:
        return next((t for t in self.tracks if t.id == tid), None)

    def free(self, tid: str) -> bool:
        t = self.track(tid)
        return t is not None and not t.locked

    def of_kind(self, kind: str) -> list[Track]:
        return [t for t in self.tracks if t.kind == kind]

    def find(self, ids: Iterable[str], linked: bool = False) -> dict[str, tuple[str, Clip]]:
        """Clips on unlocked tracks by id, with those linked to them when asked."""
        ids = set(ids)
        links = {c.link_id for cs in self.clips.values() for c in cs if c.id in ids and c.link_id} if linked else ()
        return {c.id: (t.id, c) for t in self.tracks if not t.locked for c in self.clips[t.id]
                if c.id in ids or (c.link_id and c.link_id in links)}

    def neighbours(self, tid: str, clip: Clip) -> tuple[Clip | None, Clip | None]:
        before = after = None
        for c in self.clips[tid]:
            if c.id == clip.id:
                continue
            if c.start < clip.start:
                if before is None or c.start > before.start:
                    before = c
            elif after is None or c.start < after.start:
                after = c
        return before, after

    # ---- changing clips
    def swap(self, tid: str, new: dict[str, Clip | None]) -> None:
        """Replace clips on a track by id. None removes one."""
        self.clips[tid] = [n for c in self.clips[tid] if (n := new.get(c.id, c)) is not None]

    def put(self, tid: str, clip: Clip) -> None:
        self.clips[tid].append(clip)

    def cut(self, tid: str, frame: int, ids: set[str] | None = None) -> dict[str, str]:
        """Cut the clips crossing ``frame`` on a track. Returns {id of the left part: id of the right}."""
        made, out = {}, []
        for c in self.clips[tid]:
            if c.start < frame < c.end and (ids is None or c.id in ids):
                left, right = cut_clip(c, frame, self.fps)
                made[c.id] = right.id
                out += (left, right)
                if c.link_id:
                    self.cuts.append((c.link_id, frame))
            else:
                out.append(c)
        if made:
            self.clips[tid] = out
            for x in self.trans:
                if x[0].clip_a in made:  # what followed the clip now follows its right part
                    x[0] = replace(x[0], clip_a=made[x[0].clip_a])
        return made

    def clear(self, tid: str, f0: int, f1: int, keep: Iterable[str] = ()) -> None:
        """Empty ``[f0, f1)`` on a track, trimming and cutting what reaches into it."""
        if f1 <= f0 or not any(c.start < f1 and c.end > f0 for c in self.clips[tid]):
            return
        keep = set(keep)
        inside = {c.id for c in self.clips[tid] if c.start < f0 and c.end > f1 and c.id not in keep}
        if inside:
            self.cut(tid, f1, inside)
        out = []
        for c in self.clips[tid]:
            if c.start >= f1 or c.end <= f0 or c.id in keep:
                out.append(c)
            elif c.start < f0:
                out.append(trim_tail(c, f0 - c.end))
            elif c.end > f1:
                out.append(trim_head(c, f1 - c.start, self.fps, is_endless(c)))
        self.clips[tid] = out

    def relink(self) -> None:
        """After cuts, give the parts right of each cut a link of their own.

        A linked clip that still runs across the cut holds both sides together, so then nothing changes.
        """
        if not self.cuts:
            return
        links = {k for k, _ in self.cuts}
        members: dict[str, list[tuple[str, Clip]]] = {}
        for tid, cs in self.clips.items():
            for c in cs:
                if c.link_id in links:
                    members.setdefault(c.link_id, []).append((tid, c))
        new: dict[str, dict[str, Clip]] = {}
        for link, frame in sorted(set(self.cuts), key=lambda x: -x[1]):
            group = members.get(link, [])
            right = [(t, c) for t, c in group if c.start >= frame]
            if not right or len(right) == len(group) or any(c.start < frame < c.end for _, c in group):
                continue
            fresh = new_id() if len(right) > 1 else ""
            for t, c in right:
                new.setdefault(t, {})[c.id] = replace(c, link_id=fresh)
            members[link] = [(t, c) for t, c in group if c.start < frame]
        for tid, d in new.items():
            self.swap(tid, d)
        self.cuts = []

    # ---- rippling
    def ripple_tracks(self, direct: Iterable[str], only: set[str] | None = None) -> list[str]:
        direct = set(direct)
        return [t.id for t in self.tracks if not t.locked and (t.id in direct or (t.sync_lock if only is None else t.id in only))]

    def beneath(self, edited: Iterable[tuple[str, Clip]], f0: int, f1: int) -> list[tuple[int, int]]:
        """Where in ``[f0, f1)`` the edited clips lie over other shots, on tracks that a ripple would move.

        Closing the space of a title or a cutaway must not take the same stretch out of the shot under it.
        For a picture that is every clip on a lower picture track. For sound without a picture it is every
        picture, and the sound that belongs to one.
        """
        edited = list(edited)
        mine, links = {t for t, _ in edited}, {c.link_id for _, c in edited if c.link_id}
        pictures = [t.id for t in self.of_kind("video")]
        low = min((pictures.index(t) for t in mine if t in pictures), default=None)
        out = []
        for t in self.ripple_tracks(()):
            if t in mine or (t in pictures and low is not None and pictures.index(t) > low) or (t not in pictures and low == 0):
                continue
            for c in self.clips[t]:
                if c.start < f1 and c.end > f0 and (t in pictures or c.link_id) and c.link_id not in links:
                    out.append((max(c.start, f0), min(c.end, f1)))
        return sorted(out)

    def ripple(self, at: int, delta: int, direct: Mapping[str, int] | Iterable[str] = (), skip: Iterable[str] = (),
               only: set[str] | None = None, hole: tuple[int, int] | None = None) -> None:
        """Shift everything from ``at`` on by ``delta`` frames, on every track that follows ripple edits.

        ``direct`` names the tracks being edited, each with its own ``at`` when given as a dict: a cut
        between a clip and the next need not be on the same frame for picture and sound.

        When clips move left and another track still has something in the way, that stretch is cut out
        of it too, which keeps the later clips of all tracks in step. A clip that nothing follows, such
        as a music bed, is left whole.
        """
        if delta == 0:
            return
        self.relink()
        ats = dict(direct) if isinstance(direct, Mapping) else dict.fromkeys(direct, at)
        skip = set(skip)
        tids = self.ripple_tracks(ats, only)
        at_of = {t: ats.get(t, at) for t in tids}
        movers = self._movers(tids, at_of, skip)
        if delta < 0:
            self._make_room(tids, ats, at, delta, movers, skip)
            movers = self._movers(tids, at_of, skip)
        self._split_links(tids, movers)
        r0, r1 = hole or ((at + delta, at) if delta < 0 else (at, at))
        for t in tids:
            m = movers[t]
            if not m:
                continue
            stay = [c for c in self.clips[t] if c.id not in m]
            wall = max((c.end for c in stay if c.id not in skip or c.start < at_of[t]), default=0)
            out, run_over = [], []
            for c in sorted((c for c in self.clips[t] if c.id in m), key=lambda c: c.start):
                n = at_start(c, c.start + delta)
                if n.end <= 0:  # it would leave the timeline: it stays, and what follows stops at it
                    out.append(replace(c, link_id=""))
                    wall = max(wall, c.end)
                    continue
                if n.start < 0:
                    n = trim_head(n, -n.start, self.fps, is_endless(c))
                if delta < 0 and n.start < wall:
                    if n.end > wall:
                        n = trim_head(n, wall - n.start, self.fps, is_endless(c))
                    else:
                        run_over.append(n)
                out.append(n)
            self.clips[t] = stay
            for n in run_over:
                self.clear(t, n.start, n.end)
            self.clips[t] += out
            self._move_automation(t, r0, r1, delta)
        self.move_marks(r0, r1, delta)

    def _movers(self, tids: list[str], at_of: dict[str, int], skip: set[str]) -> dict[str, set[str]]:
        movers = {t: {c.id for c in self.clips[t] if c.start >= at_of[t] and c.id not in skip} for t in tids}
        links = {c.link_id for t in tids for c in self.clips[t] if c.link_id and c.id in movers[t]}
        if links:  # a clip running across the cut goes with the picture or sound it is linked to
            for t in tids:
                for c in self.clips[t]:
                    if c.link_id in links and c.end > at_of[t] and c.id not in skip:
                        movers[t].add(c.id)
        return movers

    def _make_room(self, tids, ats, at: int, delta: int, movers, skip: set[str]) -> None:
        blocked = set()
        for t in tids:
            if t in ats:
                continue
            first = min((c.start for c in self.clips[t] if c.id in movers[t] and c.start >= at), default=None)
            if first is not None and max((c.end for c in self.clips[t] if c.id not in movers[t]), default=0) > first + delta:
                blocked.add(t)
        if not blocked:
            return
        in_way = {t: [c for c in self.clips[t] if c.id not in movers[t] and c.start < at and c.end > at + delta] for t in tids}
        grown = True
        while grown:  # the sound of a picture that is cut has to be cut as well
            links = {c.link_id for t in blocked for c in in_way[t] if c.link_id}
            more = {t for t in tids if t not in ats and t not in blocked and any(c.link_id in links for c in in_way[t])}
            grown = bool(more)
            blocked |= more
        for t in blocked:
            self.clear(t, at + delta, at, movers[t] | skip)
        self.relink()

    def _split_links(self, tids: list[str], movers: dict[str, set[str]]) -> None:
        """Clips left behind by their linked partner are no longer in step, so the link ends."""
        stay = {c.link_id for t in tids for c in self.clips[t] if c.link_id and c.id not in movers[t]}
        go: dict[str, list[tuple[str, Clip]]] = {}
        for t in tids:
            for c in self.clips[t]:
                if c.link_id in stay and c.id in movers[t]:
                    go.setdefault(c.link_id, []).append((t, c))
        for group in go.values():
            fresh = new_id() if len(group) > 1 else ""
            for t, c in group:
                self.swap(t, {c.id: replace(c, link_id=fresh)})

    def open_gap(self, frame: int, length: int, direct: Iterable[str], only: set[str] | None = None) -> None:
        """Make ``length`` empty frames at ``frame``, cutting clips that run across it."""
        for t in self.ripple_tracks(direct, only):
            self.cut(t, frame)
        self.relink()
        self.ripple(frame, length, direct, only=only)

    def close_holes(self, removed: list[tuple[str, Clip]], only: set[str] | None = None) -> list[tuple[int, int]]:
        """Close the space that removed clips left. Returns the closed ranges, last first.

        Space over another shot stays open, see ``beneath``."""
        direct = {t for t, _ in removed}
        holes = merge_ranges((c.start, c.end) for _, c in removed)
        if not holes:
            return []
        # Sound that leads into the next shot, or trails from the one before, does not hold a hole open.
        begin: dict[str, int] = {}
        finish: dict[str, int] = {}
        for t in self.ripple_tracks(direct, only):
            for c in self.clips[t]:
                if c.link_id:
                    begin[c.link_id] = max(begin.get(c.link_id, 0), c.start)
                    finish[c.link_id] = min(finish.get(c.link_id, BIG), c.end)
        busy: list[tuple[int, int]] = []
        for t in direct:
            for c in self.clips[t]:
                i = bisect_right(holes, (c.start, BIG)) - 1
                for r0, r1 in holes[max(i, 0):]:
                    if r0 >= c.end:
                        break
                    if c.start < r1 and not (
                        c.link_id and ((c.end > r1 and begin[c.link_id] >= r1) or (c.start < r0 and finish[c.link_id] <= r0))
                    ):
                        busy.append((max(c.start, r0), min(c.end, r1)))
        if only is None:
            groups: dict[str, list[tuple[str, Clip]]] = {}
            for t, c in removed:
                groups.setdefault(c.link_id or c.id, []).append((t, c))
            for g in groups.values():
                for _, c in g:
                    busy += self.beneath(g, c.start, c.end)
        busy.sort()
        ranges = []
        for h in holes:
            i = bisect_right(busy, h)
            ranges += subtract_ranges(h, busy[bisect_right(busy, (h[0], -1)):max(i, bisect_right(busy, (h[1], -1)))])
        if not self._close_plain(ranges, direct, only):
            for a, b in reversed(ranges):
                self.ripple(b, a - b, direct, only=only)
        return ranges[::-1]

    def _close_plain(self, ranges: list[tuple[int, int]], direct: set[str], only: set[str] | None) -> bool:
        """Close many empty ranges in one pass. False, with nothing done, when any clip is in the way."""
        ends = [b for _, b in ranges]
        gone = [0]
        for a, b in ranges:
            gone.append(gone[-1] + b - a)
        by: dict[str, dict[str, int]] = {}
        links: dict[str, int] = {}
        for t in self.ripple_tracks(direct, only):
            moves = by[t] = {}
            last = max((c.start for c in self.clips[t]), default=0)
            for c in self.clips[t]:
                i = bisect_right(ends, c.start)
                if i < len(ranges) and ranges[i][0] < c.end and (c.link_id or c.start != last):
                    return False
                if c.link_id and links.setdefault(c.link_id, gone[i]) != gone[i]:
                    return False
                if gone[i]:
                    moves[c.id] = gone[i]
        self.relink()
        for t, moves in by.items():
            if moves:
                self.clips[t] = [at_start(c, c.start - moves[c.id]) if c.id in moves else c for c in self.clips[t]]
                for a, b in reversed(ranges):
                    self._move_automation(t, a, b, a - b)
        for a, b in reversed(ranges):
            self.move_marks(a, b, a - b)
        return True

    def _move_automation(self, tid: str, r0: int, r1: int, delta: int) -> None:
        t = self.track(tid)
        fn = lambda a: move_automation(a, r0, r1, delta)  # noqa: E731
        ch = {k: fn(v) for k in ("gain_db", "pan") if isinstance(v := getattr(t, k), Animated)}
        if (fx := _map_effects(t.effects, fn)) is not t.effects:
            ch["effects"] = fx
        if ch:
            self.tracks[self.tracks.index(t)] = replace(t, **ch)

    def move_marks(self, r0: int, r1: int, delta: int) -> None:
        """Move timeline markers and the in and out points with a ripple.

        A marker inside a removed stretch moves to the cut, so no note is ever lost.
        """

        def at(f: int, is_end: bool = False) -> int:
            if delta > 0:
                return f + delta if f > r0 or (f == r0 and not is_end) else f
            return f if f <= r0 else max(r0, f + delta) if f >= r1 else r0

        out: list[Marker] = []
        for m in self.markers:
            f = at(m.frame)
            d = max(0, at(m.frame + m.duration, True) - f) if m.duration else 0
            out.append(m if (f, d) == (m.frame, m.duration) else replace(m, frame=f, duration=d))
        if any(a is not b for a, b in zip(out, self.markers, strict=True)):
            self.markers = tuple(sorted(out, key=lambda m: m.frame))
        i, o = self.in_point, self.out_point
        ni, no = None if i is None else at(i), None if o is None else at(o, True)
        if ni is not None and no is not None and no <= ni:
            ni = no = None  # everything between them is gone
        self.in_point, self.out_point = ni, no

    # ---- tracks
    def add_track(self, kind: str, index: int | None = None) -> str:
        same = self.of_kind(kind)
        i = len(same) if index is None else max(0, min(index, len(same)))
        t = Track(new_id(), kind, f"{kind[0].upper()}{i + 1}")
        if i < len(same):
            pos = self.tracks.index(same[i])
        else:
            pos = sum(1 for x in self.tracks if KIND_ORDER.get(x.kind, 3) <= KIND_ORDER.get(kind, 3))
        self.tracks.insert(pos, t)
        self.clips[t.id] = []
        self.renumber()
        return t.id

    def renumber(self) -> None:
        """Tracks still called V1, A2 and so on are named after their place. Other names stay."""
        n = {"video": 0, "audio": 0, "subtitle": 0}
        for i, t in enumerate(self.tracks):
            n[t.kind] = n.get(t.kind, 0) + 1
            k = t.kind[0].upper()
            if t.name[:1] == k and t.name[1:].isdigit() and t.name != f"{k}{n[t.kind]}":
                self.tracks[i] = replace(t, name=f"{k}{n[t.kind]}")

    # ---- back to a Timeline
    def _settle_transitions(self, clips: dict[str, tuple[Clip, ...]]) -> dict[str, list]:
        out: dict[str, list] = {}
        if not self.trans:
            return out
        need = {i for x in self.trans for i in (x[0].clip_a, x[0].clip_b) if i}
        at = {c.id: (tid, c) for tid, cs in clips.items() for c in cs if c.id in need}
        for x, pre, post, _ in self.trans:
            ta, a = at.get(x.clip_a, ("", None))
            tb, b = at.get(x.clip_b, ("", None))
            if (x.clip_a and a is None) or (x.clip_b and b is None) or (a is None and b is None):
                continue
            if a and b and (ta != tb or a.end != b.start):
                continue
            pre = min(pre, a.duration) if a else 0
            post = min(post, b.duration) if b else 0
            out.setdefault(ta or tb, []).append((b.start if b else a.end, pre, post, x))
        for tid, xs in out.items():
            xs.sort(key=lambda x: x[0])
            done, last = [], 0
            for cut, pre, post, x in xs:
                pre = min(pre, cut - last) if done else pre
                if pre + post < 1 or (done and cut < last):
                    continue
                if (x.start, x.duration) != (cut - pre, pre + post):
                    x = replace(x, start=cut - pre, duration=pre + post)
                done.append(x)
                last = x.end
            out[tid] = done
        return out

    def done(self) -> Timeline:
        self.relink()
        clips = {t: tuple(sorted(cs, key=lambda c: c.start)) for t, cs in self.clips.items()}
        trans = self._settle_transitions(clips)
        tracks = []
        for t in self.tracks:
            cs, xs = clips[t.id], tuple(trans.get(t.id, ()))
            same = len(cs) == len(t.clips) and all(a is b for a, b in zip(cs, t.clips, strict=True))
            tracks.append(t if same and xs == t.transitions else replace(t, clips=t.clips if same else cs, transitions=xs))
        tl = self.tl
        ch: dict = {}
        if len(tracks) != len(tl.tracks) or any(a is not b for a, b in zip(tracks, tl.tracks, strict=True)):
            ch["tracks"] = tuple(tracks)
        if self.markers is not tl.markers:
            ch["markers"] = self.markers
        if (self.in_point, self.out_point) != (tl.in_point, tl.out_point):
            ch.update(in_point=self.in_point, out_point=self.out_point)
        return replace(tl, **ch) if ch else tl


# ---------------------------------------------------------------- ranges and automation


def merge_ranges(ranges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def subtract_ranges(r: tuple[int, int], busy: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    out, pos = [], r[0]
    for a, b in merge_ranges(busy):
        if a > pos:
            out.append((pos, min(a, r[1])))
        pos = max(pos, b)
    if pos < r[1]:
        out.append((pos, r[1]))
    return [(a, b) for a, b in out if b > a]


def _split_bezier(k, x: float):
    """Handles of a bezier segment cut at fraction ``x`` of its width: (left, right, progress there)."""
    x1, y1 = min(max(k.out_handle[0], 0.0), 1.0), k.out_handle[1]
    x2, y2 = min(max(k.in_handle[0], 0.0), 1.0), k.in_handle[1]
    lo, hi = 0.0, 1.0
    for _ in range(40):
        t = (lo + hi) / 2
        u = 1 - t
        if 3 * u * u * t * x1 + 3 * u * t * t * x2 + t * t * t < x:
            lo = t
        else:
            hi = t

    def mix(p, q):
        return p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t

    p0, p1, p2, p3 = (0.0, 0.0), (x1, y1), (x2, y2), (1.0, 1.0)
    a, b, c = mix(p0, p1), mix(p1, p2), mix(p2, p3)
    d, e = mix(a, b), mix(b, c)
    m = mix(d, e)

    def norm(p, s, w):
        return (p[0] - s[0]) / (w[0] or 1.0), (p[1] - s[1]) / (w[1] or 1.0)

    right = (1 - m[0], 1 - m[1])
    return (norm(a, p0, m), norm(d, p0, m)), (norm(e, m, right), norm(c, m, right)), m[1]


def add_key_on_curve(p: Animated, frame: float) -> Animated:
    """A key at ``frame`` that leaves the curve exactly as it is."""
    keys = list(p.keys)
    if not keys or any(abs(k.frame - frame) < 1e-6 for k in keys):
        return p
    from .params import Keyframe

    v = evaluate(p, frame)
    if frame < keys[0].frame:
        return Animated((Keyframe(frame, v), *keys))
    if frame > keys[-1].frame:
        return Animated((*keys, Keyframe(frame, v)))
    i = max(j for j, k in enumerate(keys) if k.frame < frame)
    k, nxt = keys[i], keys[i + 1]
    if k.interp == "bezier":
        left, right, _ = _split_bezier(k, (frame - k.frame) / (nxt.frame - k.frame))
        keys[i] = replace(k, out_handle=left[0], in_handle=left[1])
        keys.insert(i + 1, Keyframe(frame, v, "bezier", right[0], right[1]))
    else:
        keys.insert(i + 1, Keyframe(frame, v, k.interp))
    return Animated(tuple(keys))


def move_automation(p: Animated, r0: int, r1: int, delta: int) -> Param:
    """Track keyframes after a ripple: they stay with the sound they were drawn over."""
    if not p.keys:
        return p
    if delta >= 0:
        if delta == 0 or p.keys[-1].frame < r0:
            return p
        if p.keys[0].frame >= r0:
            return p.shifted(delta)
        q = add_key_on_curve(p, r0)
        held = evaluate(p, r0)
        left = tuple(k for k in q.keys if k.frame < r0)
        from .params import Keyframe

        return Animated(left + (Keyframe(r0, held, "hold"),) + tuple(replace(k, frame=k.frame + delta) for k in q.keys if k.frame >= r0))
    if p.keys[-1].frame < r0:
        return p
    if p.keys[0].frame >= r1:
        return p.shifted(delta)
    q = add_key_on_curve(p, r1)
    left = tuple(k for k in q.keys if k.frame < r0)
    if r0 > 0 and left and left[-1].frame < r0 - 1:
        q2 = add_key_on_curve(p, r0 - 1)
        left = tuple(k for k in q2.keys if k.frame < r0)
    return Animated(left + tuple(replace(k, frame=k.frame + delta) for k in q.keys if k.frame >= r1))
