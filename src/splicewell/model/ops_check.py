"""``validate``: does a timeline keep the promises the rest of the app relies on?"""

from __future__ import annotations

from fractions import Fraction

from .ops_core import KIND_ORDER
from .types import Project, Timeline


def validate(tl: Timeline) -> list[str]:
    """Problems found, in plain words. An empty list means the timeline is sound."""
    bad: list[str] = []
    seen: set[str] = set()

    def once(i: str, what: str) -> None:
        if not i:
            bad.append(f"{what} has no id")
        elif i in seen:
            bad.append(f"{what} {i} uses an id twice")
        seen.add(i)

    if tl.fps <= 0:
        bad.append("frame rate is not positive")
    order = [KIND_ORDER.get(t.kind, -1) for t in tl.tracks]
    if -1 in order:
        bad.append("unknown kind of track")
    if order != sorted(order):
        bad.append("tracks are not in the order video, audio, subtitle")
    for t in tl.tracks:
        once(t.id, "track")
        end = 0
        by = {}
        for c in t.clips:
            who = f"clip {c.id} on {t.name}"
            once(c.id, "clip")
            by[c.id] = c
            if type(c.start) is not int or type(c.duration) is not int:
                bad.append(f"{who} has a position that is not a whole number")
            if c.duration < 1:
                bad.append(f"{who} is {c.duration} frames long")
            if c.start < 0:
                bad.append(f"{who} starts before 0")
            if c.start < end:
                bad.append(f"{who} overlaps the clip before it or is out of order")
            end = max(end, c.end)
            if not isinstance(c.source_in, Fraction):
                bad.append(f"{who} has a source position that is not exact")
            if c.fade_in < 0 or c.fade_out < 0 or c.fade_in + c.fade_out > c.duration:
                bad.append(f"{who} has picture fades longer than itself")
            if c.audio.fade_in < 0 or c.audio.fade_out < 0 or c.audio.fade_in + c.audio.fade_out > c.duration:
                bad.append(f"{who} has sound fades longer than itself")
        last = 0
        for x in t.transitions:
            who = f"transition {x.id} on {t.name}"
            once(x.id, "transition")
            a, b = by.get(x.clip_a), by.get(x.clip_b)
            if (x.clip_a and a is None) or (x.clip_b and b is None) or (a is None and b is None):
                bad.append(f"{who} names a clip that is not on the track")
                continue
            if a and b and a.end != b.start:
                bad.append(f"{who} joins clips that do not touch")
            cut = b.start if b else a.end
            if x.duration < 1:
                bad.append(f"{who} is {x.duration} frames long")
            if not x.start <= cut <= x.end:
                bad.append(f"{who} is away from its cut")
            if x.start < (a.start if a else cut) or x.end > (b.end if b else cut):
                bad.append(f"{who} is longer than its clips")
            if x.start < last:
                bad.append(f"{who} overlaps the transition before it or is out of order")
            last = max(last, x.end)
    marks = [m.frame for m in tl.markers]
    for m in tl.markers:
        once(m.id, "marker")
        if m.frame < 0 or m.duration < 0:
            bad.append(f"marker {m.id} is out of range")
    if marks != sorted(marks):
        bad.append("markers are out of order")
    if tl.in_point is not None and tl.out_point is not None and tl.out_point <= tl.in_point:
        bad.append("the out point is not after the in point")
    return bad


def validate_project(p: Project) -> list[str]:
    """Each timeline, and what its clips refer to."""
    bad: list[str] = []
    media = {m.id for m in p.media}
    timelines = {t.id: t for t in p.timelines}
    if len(timelines) != len(p.timelines):
        bad.append("two timelines share an id")
    uses: dict[str, set[str]] = {}
    for tl in p.timelines:
        bad += [f"{tl.name}: {x}" for x in validate(tl)]
        inner = uses.setdefault(tl.id, set())
        for t in tl.tracks:
            for c in t.clips:
                if c.kind == "media" and c.media_id not in media:
                    bad.append(f"{tl.name}: clip {c.id} uses media that is not in the project")
                if c.kind == "compound":
                    if c.timeline_id not in timelines:
                        bad.append(f"{tl.name}: compound clip {c.id} has no timeline")
                    inner.add(c.timeline_id)
    for start in uses:  # a compound clip that contains itself would never finish drawing
        todo, done = list(uses[start]), set()
        while todo:
            i = todo.pop()
            if i == start:
                bad.append(f"{timelines[start].name}: contains itself")
                break
            if i not in done:
                done.add(i)
                todo += uses.get(i, ())
    return bad
