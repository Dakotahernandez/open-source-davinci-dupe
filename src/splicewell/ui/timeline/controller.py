"""What the timeline's commands do. No painting and no mouse here, so other panels may call it too
(``services.timeline``), for example to place a clip from the source viewer."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace

from PySide6.QtCore import QObject, Signal

from ...effects import registry
from ...model import ops
from ...model.types import (
    Clip,
    EffectInstance,
    Marker,
    Timeline,
    Track,
    new_id,
    replace_clip,
)
from .view import View

AUDIO_CATEGORIES = ("audio",)


class TimelineController(QObject):
    targets_changed = Signal()
    gap_changed = Signal()
    follow_changed = Signal()

    def __init__(self, session, services, view: View | None = None, parent=None):
        super().__init__(parent)
        self.session = session
        self.services = services
        self.view = view or View()
        self.clipboard = None
        self.source_id = ""  # media last opened in the source viewer
        self.gap: tuple[str, int, int] | None = None  # a selected empty space: track, first and last frame
        self.follow = self.pref("timeline.follow", "page")  # "page" | "smooth" | "off"
        session.snapping = self.pref("timeline.snapping", True)
        session.linked_selection = self.pref("timeline.linked", True)
        self.outer: list[str] = []  # the timelines the person stepped in from, outermost first
        self._targets: dict[tuple[str, str], str] = {}  # (timeline id, kind) -> track id
        # Asked before the first clip goes on an empty timeline: timeline fields to change to fit it, or None.
        self.match_first: Callable[[list], dict | None] | None = None
        session.preview_media_requested.connect(self._opened)
        session.selection_changed.connect(lambda: self.session.selection and self.set_gap(None))
        session.project_changed.connect(lambda _o, _n: self._check_gap())
        session.timeline_changed.connect(lambda _i: self.set_gap(None))

    # ---- small helpers
    def pref(self, key: str, default):
        settings = getattr(self.services, "settings", None)
        return default if settings is None else settings[key]

    def set_pref(self, key: str, value) -> None:
        settings = getattr(self.services, "settings", None)
        if settings is not None:
            settings.set(key, value)

    @property
    def transition_frames(self) -> int:
        return max(2, round(self.pref("timeline.transition_seconds", 1.0) * self.tl.fps)) if self.tl else 24

    @property
    def tl(self) -> Timeline | None:
        return self.session.timeline

    @property
    def selection(self) -> frozenset[str]:
        return self.session.selection

    @property
    def second(self) -> int:
        """Frames in about one second."""
        return max(1, round(self.tl.fps)) if self.tl else 24

    def say(self, text: str) -> None:
        self.session.status.emit(text)

    def edit(self, label: str, fn, merge: str | None = None) -> bool:
        return self.session.edit_timeline(label, fn, merge)

    def has_clips(self) -> bool:
        return bool(self.tl and any(t.clips for t in self.tl.tracks))

    def clips(self) -> list[Clip]:
        return self.session.selected_clips()

    def has_selection(self) -> bool:
        return bool(self.selection)

    def _opened(self, media_id: str) -> None:
        self.source_id = media_id

    def set_gap(self, gap) -> None:
        if gap != self.gap:
            self.gap = gap
            self.gap_changed.emit()

    def _check_gap(self) -> None:
        if self.gap and self.tl:
            t = self.tl.track(self.gap[0])
            if t is None or self.gap_at(t, self.gap[1]) != self.gap:
                self.set_gap(None)

    @staticmethod
    def gap_at(track: Track, frame: int):
        """The empty space around ``frame`` when a clip follows it."""
        prev = 0
        for c in track.clips:
            if frame < c.start:
                return (track.id, prev, c.start)
            if frame < c.end:
                return None
            prev = c.end
        return None

    # ---- links
    def with_links(self, ids: Iterable[str], tl: Timeline | None = None, always: bool = False) -> set[str]:
        ids = set(ids)
        tl = tl or self.tl
        if tl is None or not (self.session.linked_selection or always):
            return ids
        links = {c.link_id for t in tl.tracks for c in t.clips if c.id in ids and c.link_id}
        return ids | {c.id for t in tl.tracks for c in t.clips if c.link_id in links} if links else ids

    # ---- which tracks an insert lands on
    def target(self, kind: str) -> Track | None:
        """The track of ``kind`` that takes new clips, or None when it is switched off."""
        tl = self.tl
        if tl is None:
            return None
        tid = self._targets.get((tl.id, kind))
        if tid == "":
            return None
        tracks = [t for t in tl.tracks if t.kind == kind]
        return next((t for t in tracks if t.id == tid), None) or next((t for t in tracks if not t.locked), None)

    def is_target(self, track: Track) -> bool:
        t = self.target(track.kind)
        return t is not None and t.id == track.id

    def toggle_target(self, track: Track) -> None:
        if self.tl:
            self._targets[self.tl.id, track.kind] = "" if self.is_target(track) else track.id
            self.targets_changed.emit()

    # ---- clipboard
    def copy(self) -> None:
        ids = {c.id for c in self.clips()}
        if ids:
            self.clipboard = self.services.copied_clips = ops.copy_clips(self.tl, ids)  # the inspector pastes attributes from it
            self.say(f"Copied {_count(len(ids), 'clip')}")

    def cut(self) -> None:
        if self.clips():
            self.copy()
            self._delete("Cut", False)

    def _ids(self) -> set[str]:
        return {c.id for t in self.tl.tracks for c in t.clips} if self.tl else set()

    def _edit_and_select(self, label: str, fn) -> bool:
        """Run an edit that makes clips and select what is new."""
        old = self._ids()
        if self.edit(label, fn):
            self.session.set_selection(self._ids() - old)
            return True
        return False

    def paste(self) -> None:
        if self.clipboard is None:
            return
        frame, data = self.session.playhead, self.clipboard
        if self._edit_and_select("Paste", lambda tl: ops.paste(tl, data, frame)):
            self.session.set_playhead(max((c.end for c in self.clips()), default=frame))
        else:
            self.say("Nothing pasted. The tracks it came from may be locked")

    def duplicate(self) -> None:
        clips = self.clips()
        if clips:
            ids, end = {c.id for c in clips}, max(c.end for c in clips)
            self._edit_and_select("Duplicate", lambda tl: ops.duplicate(tl, ids, end))

    # ---- removing
    def _delete(self, label: str, ripple: bool) -> None:
        ids = set(self.selection)
        if not ids:
            if self.gap:
                tid, f0, _f1 = self.gap
                if self.edit("Close gap", lambda tl: ops.close_gap(tl, tid, f0)):
                    self.set_gap(None)
            return

        first = min((c.start for c in self.clips()), default=None)
        old = self.tl
        if self.edit(label, lambda tl: ops.delete(tl, ids, ripple)):
            self.session.set_selection(())
            if ripple and first is not None and self.tl == ops.delete(old, ids):
                if any(c.start >= first for t in self.tl.tracks for c in t.clips):
                    self.say("Deleted. The later clips stay where they are, so that the shot under it stays whole")
            elif ripple and first is not None and self.session.playhead > first:
                self.session.set_playhead(first)
        else:
            self.say("Nothing deleted. The track may be locked")

    def delete(self) -> None:
        self._delete("Delete", False)

    def ripple_delete(self) -> None:
        self._delete("Ripple delete", True)

    def range(self) -> tuple[int, int] | None:
        tl = self.tl
        if tl is None or (tl.in_point is None and tl.out_point is None):
            return None
        a = tl.in_point or 0
        b = tl.out_point if tl.out_point is not None else tl.duration
        return (a, b) if b > a else None

    def lift(self) -> None:
        r = self.range()
        if r:
            self.edit("Lift range", lambda tl: ops.lift(tl, *r))

    def extract(self) -> None:
        r = self.range()
        if r and self.edit("Extract range", lambda tl: ops.set_range(ops.extract(tl, *r), None, None)):
            self.session.set_playhead(r[0])

    def close_gap(self) -> None:
        """The selected gap, else the one under the playhead on every unlocked track that has one."""
        if self.gap:
            self._delete("Close gap", True)
            return
        f = self.session.playhead

        def go(tl: Timeline) -> Timeline:
            for t in tl.tracks:
                if not t.locked and self.gap_at(t, f):
                    return ops.close_gap(tl, t.id, f)
            return tl

        if not self.edit("Close gap", go):
            self.say("There is no gap at the playhead")

    # ---- cutting at the playhead
    def under_playhead(self, inside: bool = True) -> list[Clip]:
        """Clips a playhead command works on: the selected ones there, else the ones on the target tracks."""
        tl, f = self.tl, self.session.playhead
        if tl is None:
            return []

        def hit(c: Clip) -> bool:
            return c.start < f < c.end if inside else c.start <= f < c.end

        there = [(t, c) for t in tl.tracks if not t.locked for c in t.clips if hit(c)]
        chosen = [c for _t, c in there if c.id in self.selection]
        if chosen:
            return chosen
        targets = {t.id for t in (self.target("video"), self.target("audio")) if t}
        return [c for t, c in there if t.id in targets] or [c for t, c in there]

    def split(self, all_tracks: bool = False) -> None:
        f = self.session.playhead
        ids = None
        if not all_tracks:
            chosen = [c.id for c in self.clips() if c.start < f < c.end]
            ids = self.with_links(chosen) if chosen else None
        if not self.edit("Split", lambda tl: ops.split(tl, f, ids, linked=False)):
            self.say("There is no clip to split at the playhead")

    def split_at(self, frame: int, clip_id: str | None) -> bool:
        ids = None if clip_id is None else self.with_links({clip_id})
        return self.edit("Split", lambda tl: ops.split(tl, frame, ids, linked=False))

    def trim_to_playhead(self, edge: str, ripple: bool) -> None:
        f, clips = self.session.playhead, self.under_playhead()
        if not clips:
            self.say("There is no clip to trim at the playhead")
            return
        seen: set[str] = set()
        todo = []
        for c in clips:
            if c.id not in seen:
                seen |= self.with_links({c.id})
                todo.append(c)
        if ripple and len(todo) > 1:
            todo = todo[:1] if not (self.selection & {c.id for c in todo}) else todo
        linked = self.session.linked_selection
        start = todo[0].start

        def go(tl: Timeline) -> Timeline:
            for c in todo:
                d = f - c.start if edge == "in" else f - c.end
                tl = ops.trim(tl, c.id, edge, d, ripple=ripple, linked=linked, source_len=self.session.project)
            return tl

        if self.edit("Trim start to playhead" if edge == "in" else "Trim end to playhead", go) and ripple and edge == "in":
            self.session.set_playhead(start)

    def nudge(self, d: int) -> None:
        ids = {c.id for c in self.clips()}
        if ids:
            linked = self.session.linked_selection
            if not self.edit("Nudge", lambda tl: ops.nudge(tl, ids, d, linked=linked), merge="nudge"):
                self.say("The clip cannot move further that way")

    def extend(self) -> None:
        """Bring the nearest edge of each selected clip to the playhead."""
        f, clips = self.session.playhead, self.clips()
        done: set[str] = set()
        todo = []
        for c in clips:
            if c.id not in done:
                done |= self.with_links({c.id})
                todo.append((c.id, "in" if abs(c.start - f) < abs(c.end - f) else "out"))

        def go(tl: Timeline) -> Timeline:
            for cid, edge in todo:
                tl = ops.trim_to(tl, cid, edge, f, linked=self.session.linked_selection, source_len=self.session.project)
            return tl

        if todo and not self.edit("Extend to playhead", go):
            self.say("There is no more footage to extend the clip with")

    def join(self) -> None:
        ids = {c.id for c in self.clips()} or None
        if not self.edit("Join cuts", lambda tl: ops.join_through_edits(tl, ids)):
            self.say("There are no cuts that can be joined. Both sides must play on from the same source")

    def swap(self, step: int) -> None:
        """Trade places with the clip before (-1) or after (1)."""
        clips = [c for c in self.clips()]
        first = next((c for c in clips if self.tl.find_clip(c.id)[0].kind == "video"), clips[0] if clips else None)
        if first is None:
            return
        track = self.tl.find_clip(first.id)[0].clips
        i = next(k for k, c in enumerate(track) if c.id == first.id) + step
        if 0 <= i < len(track):
            other = track[i].id
            self.edit("Swap clips", lambda tl: ops.swap_clips(tl, first.id, other, linked=self.session.linked_selection))

    def close_all_gaps(self) -> None:
        if not self.edit("Close all gaps", lambda tl: ops.close_all_gaps(tl)):
            self.say("There are no gaps that run through every track")

    def out_of_sync(self) -> dict[str, int]:
        return ops.out_of_sync(self.tl) if self.tl else {}

    def resync(self, by: str) -> None:
        late = self.out_of_sync()
        ids = [c.id for c in self.clips() if c.id in late] or list(late)

        def go(tl: Timeline) -> Timeline:
            for i in ids:
                tl = ops.resync(tl, i, by)
            return tl

        if not self.edit("Bring back in sync", go):
            self.say("Every linked clip is in sync")

    def take_apart(self) -> None:
        clips = [c for c in self.clips() if c.kind == "compound"]
        if clips:
            old = self._ids()
            if self.session.apply("Take compound clip apart", lambda p: ops.decompose(p, self.session.timeline_id, clips[0].id)):
                self.session.set_selection(self._ids() - old)
            else:
                self.say("This compound clip cannot be taken apart, because its speed was changed")

    def match_frame(self) -> None:
        """Open the picture under the playhead in the source viewer, at the same moment."""
        tl, f = self.tl, self.session.playhead
        chosen = [t.id for t in tl.tracks for c in t.clips if c.id in self.selection and c.start <= f < c.end and t.kind == "video"] if tl else []
        find = lambda track: ops.match_frame(self.session.project, tl, f, track)  # noqa: E731
        m = (find(chosen[-1]) if chosen else None) or (find(None) if tl else None)
        if m is None:
            self.say("There is no clip from a file at the playhead")
            return
        self.session.preview_media_requested.emit(m.media_id)
        show = getattr(self.services, "show_source_time", None)
        if show is not None:
            show(m.media_id, m.time)

    # ---- multicam
    def multicam(self) -> Clip | None:
        return ops.multicam_clip_at(self.tl, self.session.playhead) if self.tl else None

    def angle(self, n: int) -> None:
        c = self.multicam()
        if c is None or not 1 <= n <= len(ops.angle_names(self.session.project, c)):
            return
        f = self.session.playhead
        self.edit(f"Cut to angle {n}", lambda tl: ops.cut_to_angle(tl, f, n))

    def set_angle(self, n: int) -> None:
        ids = [c.id for c in self.clips()]
        self.edit(f"Change to angle {n}", lambda tl: ops.set_angle(tl, ids, n))

    # ---- moving about
    def edit_points(self) -> list[int]:
        tl = self.tl
        if tl is None:
            return [0]
        pts = {0}
        for t in tl.tracks:
            for c in t.clips:
                pts.add(c.start)
                pts.add(c.end)
        return sorted(pts)

    def go_edit(self, step: int) -> None:
        self._go(self.edit_points(), step)

    def go_marker(self, step: int) -> None:
        if self.tl:
            self._go(sorted({m.frame for m in self.tl.markers}), step)

    def _go(self, points: list[int], step: int) -> None:
        f = self.session.playhead
        ahead = [p for p in points if (p > f if step > 0 else p < f)]
        if ahead:
            self.session.set_playhead(ahead[0] if step > 0 else ahead[-1])

    # ---- selection
    def select_all(self) -> None:
        if self.tl:
            self.session.set_selection(c.id for t in self.tl.tracks if not t.locked for c in t.clips)

    def select_none(self) -> None:
        self.set_gap(None)
        self.session.set_selection(())

    def select_forward(self, back: bool = False) -> None:
        f = self.session.playhead
        if self.tl:
            self.session.set_selection(c.id for t in self.tl.tracks if not t.locked for c in t.clips
                                       if (c.end <= f if back else c.start >= f))

    # ---- in, out and markers
    def set_in(self, frame: int | None = None) -> None:
        f = self.session.playhead if frame is None else frame
        self.edit("Mark in", lambda tl: ops.set_range(tl, f, tl.out_point if tl.out_point is not None and tl.out_point > f else None))

    def set_out(self, frame: int | None = None) -> None:
        f = self.session.playhead + 1 if frame is None else frame
        self.edit("Mark out", lambda tl: ops.set_range(tl, tl.in_point if tl.in_point is not None and tl.in_point < f else None, f))

    def clear_range(self) -> None:
        self.edit("Clear in and out", lambda tl: ops.set_range(tl, None, None))

    def mark_selection(self) -> None:
        clips = self.clips() or self.under_playhead(False)
        if clips:
            a, b = min(c.start for c in clips), max(c.end for c in clips)
            self.edit("Mark clip", lambda tl: ops.set_range(tl, a, b))

    def marker_at(self, frame: int) -> Marker | None:
        return next((m for m in self.tl.markers if m.frame <= frame < m.frame + max(m.duration, 1)), None) if self.tl else None

    def add_marker(self, frame: int | None = None, colour: str = "teal") -> Marker | None:
        f = self.session.playhead if frame is None else frame
        m = Marker(f, color=colour)
        return m if self.edit("Add marker", lambda tl: ops.add_marker(tl, m)) else None

    def update_marker(self, m: Marker, label: str = "Edit marker", merge: str | None = None) -> None:
        self.edit(label, lambda tl: ops.update_marker(tl, m.id, **_marker_fields(m)), merge)

    def remove_marker(self, marker_id: str) -> None:
        self.edit("Delete marker", lambda tl: ops.remove_marker(tl, marker_id))

    def clear_markers(self) -> None:
        self.edit("Delete all markers", lambda tl: replace(tl, markers=()) if tl.markers else tl)

    # ---- clip state
    def toggle_enabled(self) -> None:
        clips = self.clips() or self.under_playhead(False)
        if clips:
            on = not all(c.enabled for c in clips)
            ids = self.with_links(c.id for c in clips)
            self.edit("Enable clip" if on else "Disable clip", lambda tl: ops.set_enabled(tl, ids, on))

    def link(self) -> None:
        ids = {c.id for c in self.clips()}
        if len(ids) > 1:
            self.edit("Link clips", lambda tl: ops.link(tl, ids))

    def unlink(self) -> None:
        ids = self.with_links((c.id for c in self.clips()), always=True)
        if ids:
            self.edit("Unlink clips", lambda tl: ops.unlink(tl, ids))

    def set_color(self, tag: str) -> None:
        ids = {c.id for c in self.clips()}
        self._clips("Clip colour", ids, lambda c: replace(c, color_tag=tag))

    def rename_clip(self, clip_id: str, name: str) -> None:
        self._clips("Rename clip", {clip_id}, lambda c: replace(c, name=name))

    def _clips(self, label: str, ids, fn, merge: str | None = None) -> bool:
        ids = set(ids)

        def go(tl: Timeline) -> Timeline:
            return replace(tl, tracks=tuple(
                t if t.locked or not any(c.id in ids for c in t.clips)
                else replace(t, clips=tuple(fn(c) if c.id in ids else c for c in t.clips)) for t in tl.tracks))

        return bool(ids) and self.edit(label, go, merge)

    def set_speed(self, ids, speed, ripple: bool, keep_pitch: bool = True) -> None:
        ids = list(ids)

        def go(tl: Timeline) -> Timeline:
            done: set[str] = set()
            for cid in ids:
                if cid in done:
                    continue
                found = tl.find_clip(cid)
                if found is None or found[0].locked:
                    continue
                group = self.with_links({cid}, tl)
                done |= group
                tl = ops.set_speed(tl, cid, speed, ripple, linked=self.session.linked_selection)
                for g in group:
                    f = tl.find_clip(g)
                    if f and f[1].audio.preserve_pitch != keep_pitch:
                        tl = replace_clip(tl, replace(f[1], audio=replace(f[1].audio, preserve_pitch=keep_pitch)))
            return tl

        self.edit("Change speed", go)

    # ---- transitions
    def cut_near(self, frame: int, tracks: Iterable[Track], reach: float) -> tuple[Track, Clip | None, Clip | None] | None:
        """The nearest clip edge to ``frame`` within ``reach``: (track, clip ending there, clip starting there)."""
        best, dist = None, reach + 1e-6
        for t in tracks:
            for i, c in enumerate(t.clips):
                if abs(c.start - frame) < dist:
                    prev = t.clips[i - 1] if i and t.clips[i - 1].end == c.start else None
                    best, dist = (t, prev, c), abs(c.start - frame)
                if abs(c.end - frame) < dist and not (i + 1 < len(t.clips) and t.clips[i + 1].start == c.end):
                    best, dist = (t, c, None), abs(c.end - frame)
        return best

    def fit_transition(self, tl: Timeline, a: Clip | None, b: Clip | None, want: int) -> tuple[int, bool]:
        """Longest duration up to ``want`` that the clips' spare footage covers, and whether it does."""
        p = self.session.project
        want = max(2, min(want, *(c.duration for c in (a, b) if c)))
        if a is None or b is None:
            return want, True
        tail, head = ops.max_handles(p, tl, a)[1], ops.max_handles(p, tl, b)[0]
        room = min(want, *(2 * x for x in (tail, head) if x is not None)) if (tail, head) != (None, None) else want
        return (room, True) if room >= 4 else (want, False)

    def put_transition(self, tl: Timeline, type_id: str, a: Clip | None, b: Clip | None, want: int, params: dict | None = None) -> Timeline:
        return self.put_transitions(tl, type_id, [(a, b)], want, params)

    def put_transitions(self, tl: Timeline, type_id: str, pairs, want: int, params: dict | None = None) -> Timeline:
        joins, held = [], False
        for a, b in pairs:
            d, ok = self.fit_transition(tl, a, b, want)
            held |= not ok
            joins.append((a.id if a else "", b.id if b else "", type_id, d, "center" if a and b else ("end" if a else "start"), params or None))
        if held:
            self.say("These clips have no spare footage at the cut, so the edge frames are held during the transition")
        return ops.add_transitions(tl, joins)

    def add_default_transition(self) -> None:
        tl = self.tl
        if tl is None:
            return
        want, type_id = self.transition_frames, self.pref("timeline.transition", "transition.dissolve")
        if registry.get(type_id) is None:
            type_id = "transition.dissolve"
        sel = {c.id for c in self.clips()}
        jobs: list[tuple[str, str]] = []
        if sel:
            for t in tl.tracks:
                if t.locked or t.kind == "subtitle":
                    continue
                for i, c in enumerate(t.clips):
                    prev = t.clips[i - 1] if i and t.clips[i - 1].end == c.start else None
                    nxt = t.clips[i + 1] if i + 1 < len(t.clips) and t.clips[i + 1].start == c.end else None
                    if c.id in sel:
                        jobs.append((prev.id if prev else "", c.id))
                        if nxt is None or nxt.id not in sel:
                            jobs.append((c.id, nxt.id if nxt else ""))
        else:
            tracks = [t for t in (self.target("video"), self.target("audio")) if t and not t.locked]
            for t in tracks:
                cut = self.cut_near(self.session.playhead, [t], self.second * 2)
                if cut:
                    jobs.append((cut[1].id if cut[1] else "", cut[2].id if cut[2] else ""))
        if not jobs:
            self.say("Select a clip, or put the playhead near a cut")
            return

        def go(tl: Timeline) -> Timeline:
            by = {c.id: c for t in tl.tracks for c in t.clips}
            return self.put_transitions(tl, type_id, [(by.get(a), by.get(b)) for a, b in jobs], want)

        self.edit("Add transition", go)

    def drop_effect(self, type_id: str, track: Track | None, frame: int, reach: float, params: dict | None = None, name: str = "") -> bool:
        """Put an effect where it was dropped: on the clip there, on the nearest cut, or as a new clip."""
        d = registry.get(type_id)
        if d is None or track is None or track.locked:
            return False
        params, name = params or {}, name or d.name
        if d.category == "transition":
            cut = self.cut_near(frame, [track], reach)
            return bool(cut) and self.edit("Add transition", lambda tl: self.put_transition(tl, type_id, cut[1], cut[2], self.transition_frames, params))
        if d.category in ("generator", "title", "audio_generator"):
            if track.kind != ("audio" if d.category == "audio_generator" else "video"):
                return False
            clip = Clip(new_id(), d.category.removeprefix("audio_"), name, frame, self.second * 5, generator=EffectInstance(type_id, params))
            return self._edit_and_select(f"Add {name.lower()}", lambda tl: ops.overwrite(tl, {track.id: [clip]}, frame))
        clip = next((c for c in track.clips if c.start <= frame < c.end), None)
        if clip is None or (d.category in AUDIO_CATEGORIES) != (track.kind == "audio") or d.category == "matte":
            return False
        if self._clips(f"Add {name.lower()}", {clip.id}, lambda c: replace(c, effects=c.effects + (EffectInstance(type_id, params),))):
            self.session.set_selection({clip.id})
            return True
        return False

    # ---- new clips
    def source_items(self) -> list:
        """The clip open in the source viewer, else what is selected in the library."""
        p = self.session.project
        opened = p.media_item(self.source_id) if self.source_id else None
        return [opened] if opened else [m for m in map(p.media_item, self.session.media_selection) if m]

    def _clips_for(self, m, tl: Timeline, at: int) -> tuple[Clip | None, Clip | None]:
        if isinstance(m, Timeline):
            return ops.compound_clips(self.session.project, m.id, tl, at)
        return ops.media_clips(m, tl, at, m.mark_in, m.mark_out)

    def place(self, items, frame: int, mode: str = "overwrite", video=None, audio=None, label: str = "") -> int:
        """Lay media items (or whole timelines) end to end from ``frame``. Returns the frame after the last one.

        ``video`` and ``audio`` are tracks, "new" for a track to be added, or None to leave that part out.
        Sound without a picture that comes along with pictures, such as music, goes under them from ``frame``
        on a sound track of its own.
        """
        end = [frame]
        beds = self.beds(items, video, audio)
        fresh = self._fresh(items)

        def add(tl: Timeline, kind: str) -> tuple[Timeline, Track]:
            old = {t.id for t in tl.tracks}
            tl = ops.add_track(tl, kind)
            return tl, next(t for t in tl.tracks if t.id not in old)

        def go(tl: Timeline) -> Timeline:
            nonlocal video, audio
            base, tl = tl, replace(tl, **fresh)
            if video == "new":
                tl, video = add(tl, "video")
            if audio == "new":
                tl, audio = add(tl, "audio")
            vs, au, at = [], [], frame
            for m in (m for i, m in enumerate(items) if i not in beds):
                v, a = self._clips_for(m, tl, at)
                v, a = v if video is not None else None, a if audio is not None else None
                if v is None or a is None:  # one part alone has nothing to be linked to
                    v, a = v and replace(v, link_id=""), a and replace(a, link_id="")
                vs += [v] if v else []
                au += [a] if a else []
                at = max((c.end for c in (v, a) if c), default=at)
            by = {t.id: c for t, c in ((video, vs), (audio, au)) if t is not None and c}
            if not by:
                return base
            end[0] = at
            tl = (ops.insert if mode == "insert" else ops.overwrite)(tl, by, frame)
            under, to = [], frame
            for i in sorted(beds):
                a = self._clips_for(items[i], tl, to)[1]
                under.append(a)
                to = a.end
            if under:  # after the insert, so that long music does not push the later clips away
                home = self.bed_track(tl, audio, frame, to)
                if home is None:
                    tl, home = add(tl, "audio")
                tl = ops.overwrite(tl, {home.id: under}, frame)
            return tl

        if self._edit_and_select(label or ("Insert" if mode == "insert" else "Overwrite"), go):
            return end[0]
        return frame

    def beds(self, items, video, audio) -> set[int]:
        """Which items lie under the others instead of between them: those with only sound, next to some with a picture."""
        if video is None or audio is None or self.tl is None:
            return set()
        kinds = [tuple(c is not None for c in self._clips_for(m, self.tl, 0)) for m in items]
        return {i for i, k in enumerate(kinds) if k == (False, True)} if any(v for v, _a in kinds) else set()

    @staticmethod
    def bed_track(tl: Timeline, audio, f0: int, f1: int) -> Track | None:
        """The first open sound track below ``audio`` with nothing from ``f0`` to ``f1``. None when one has to be added."""
        tracks = tl.audio_tracks()
        i = next((k for k, t in enumerate(tracks) if isinstance(audio, Track) and t.id == audio.id), len(tracks) - 1)
        return next((t for t in tracks[i + 1:] if not t.locked and not any(c.start < f1 and c.end > f0 for c in t.clips)), None)

    def _fresh(self, items) -> dict:
        """Changes that fit an empty timeline to its first clip, when the person wants them."""
        return (self.match_first(items) or {}) if self.match_first and not self.has_clips() else {}

    def from_source(self, mode: str) -> None:
        """Put what the source viewer (or the library) shows on the target tracks.

        ``mode`` is "insert", "overwrite", "append", "top" or "fit". In and out points on the
        timeline count, as in any three point edit.
        """
        items = self.source_items()
        if not items:
            self.say("Open a clip in the source viewer or select one in the library first")
            return
        v, a = self.target("video"), self.target("audio")
        if len(items) > 1 and mode not in ("top", "fit"):
            self._place_many(items, mode, v, a)
            return
        if mode == "fit" and self.range() is None:
            self.say("Mark an in and an out point on the timeline first")
            return
        item, fresh, f = items[0], self._fresh(items), self.session.playhead
        label = {"insert": "Insert", "overwrite": "Overwrite", "append": "Append", "top": "Place on top", "fit": "Fit to fill"}[mode]
        if self._edit_and_select(label, lambda tl: ops.edit_source(
                replace(tl, **fresh) if fresh else tl, item, f, v.id if v else "", a.id if a else "", mode)):
            new = self.clips()
            if new:
                # A clip that was cut in two has a new second half as well: that is not what was placed.
                at = min(c.start for c in new)
                placed = [c for c in new if c.start == at]
                self.session.set_selection({c.id for c in placed})
                self.session.set_playhead(max(c.end for c in placed))
        else:
            self.say("Nothing was placed. Pick a target track that is not locked")

    def _place_many(self, items, mode: str, v, a) -> None:
        frame = self.session.playhead
        if mode == "append":
            frame = max((t.clips[-1].end for t in (v, a) if t and t.clips), default=0)
        end = self.place(items, frame, "insert" if mode == "insert" else "overwrite", v, a, "Append" if mode == "append" else "")
        if end == frame:
            self.say("Nothing was placed. Pick a target track that is not locked")
        else:
            self.session.set_playhead(end)

    def replace_from_source(self) -> None:
        """Swap the picture and sound of the selected clip for the source, keeping effects, grade and length."""
        items, clips = self.source_items(), self.clips() or self.under_playhead(False)
        if not items or not clips:
            self.say("Select a clip on the timeline and open its replacement in the source viewer")
            return
        first = next((c for c in clips if self.tl.find_clip(c.id)[0].kind == "video"), clips[0])
        if not self.edit("Replace clip", lambda tl: ops.replace_source(tl, first.id, items[0], linked=self.session.linked_selection)):
            self.say("Nothing was replaced. It works for clips made from a file, on a track that is not locked")

    def insert_media(self, media_ids, mode: str = "append") -> None:
        """For other panels: place these library items on the target tracks."""
        p = self.session.project
        items = [m for m in (p.media_item(i) or p.timeline(i) for i in media_ids) if m]
        if items:
            self._place_many(items, mode, self.target("video"), self.target("audio"))

    def add_generated(self, kind: str) -> None:
        """An adjustment clip or a subtitle at the playhead."""
        f = self.session.playhead
        if kind == "subtitle":
            clip = Clip(new_id(), "subtitle", "Subtitle", f, self.second * 2, text="Subtitle")

            def go(tl: Timeline) -> Timeline:
                if not any(t.kind == "subtitle" for t in tl.tracks):
                    tl = ops.add_track(tl, "subtitle")
                track = next(t for t in tl.tracks if t.kind == "subtitle")
                return ops.overwrite(tl, {track.id: [clip]}, f)
        else:
            clip = Clip(new_id(), "adjustment", "Adjustment", f, self.second * 5)

            def go(tl: Timeline) -> Timeline:
                tracks = [t for t in tl.video_tracks() if not t.locked]
                free = next((t for t in reversed(tracks) if not any(c.start < clip.end and c.end > f for c in t.clips)), None)
                if free is None or free is tracks[0]:
                    tl = ops.add_track(tl, "video")
                    free = tl.video_tracks()[-1]
                return ops.overwrite(tl, {free.id: [clip]}, f)
        self._edit_and_select(f"Add {kind}", go)

    def freeze_frame(self) -> None:
        clips = [c for c in self.under_playhead() if self.tl.find_clip(c.id)[0].kind == "video"]
        if not clips:
            self.say("Put the playhead inside a picture clip first")
            return
        cid, f, n = clips[0].id, self.session.playhead, self.second * 2
        self._edit_and_select("Freeze frame", lambda tl: ops.freeze_frame(tl, cid, f, n))

    def make_compound(self, name: str) -> None:
        ids = {c.id for c in self.clips()}
        if ids:
            old = self._ids()
            if self.session.apply("Make compound clip", lambda p: ops.make_compound(p, self.session.timeline_id, ids, name)):
                self.session.set_selection(self._ids() - old)

    def open_clip(self, clip: Clip) -> None:
        """What a double click does: step into a compound clip, type a title's text, or show the source."""
        if clip.kind == "compound" and self.session.project.timeline(clip.timeline_id):
            self.outer = [*self._trail(), self.session.timeline_id]
            self.session.set_timeline(clip.timeline_id)
        elif clip.media_id:
            self.session.preview_media_requested.emit(clip.media_id)
        elif clip.kind == "title":
            self.services.edit_title(clip.id)

    def _trail(self) -> list[str]:
        """The way in, as long as each step still holds the next as a compound clip."""
        p, way = self.session.project, [*self.outer, self.session.timeline_id]
        holds = lambda a, b: (tl := p.timeline(a)) and any(c.timeline_id == b for t in tl.tracks for c in t.clips)  # noqa: E731
        return self.outer if all(holds(a, b) for a, b in zip(way, way[1:], strict=False)) else []

    def back_to(self) -> Timeline | None:
        """The timeline to go back to from inside a compound clip."""
        way = self._trail()
        return self.session.project.timeline(way[-1]) if way else None

    def step_out(self) -> None:
        way = self._trail()
        if way:
            self.outer = way[:-1]
            self.session.set_timeline(way[-1])

    # ---- tracks
    def track_update(self, track_id: str, label: str, merge: str | None = None, **fields) -> None:
        self.edit(label, lambda tl: ops.set_track(tl, track_id, **fields), merge)

    def add_track(self, kind: str, index: int | None = None) -> None:
        self.edit(f"Add {_kind_word(kind)} track", lambda tl: ops.add_track(tl, kind, index))

    def remove_track(self, track_id: str) -> None:
        self.edit("Delete track", lambda tl: ops.remove_track(tl, track_id))

    def remove_empty_tracks(self) -> None:
        def go(tl: Timeline) -> Timeline:
            for kind in ("video", "audio", "subtitle"):
                tracks = [t for t in tl.tracks if t.kind == kind]
                empty = [t for t in tracks if not t.clips]
                if len(empty) == len(tracks) and kind != "subtitle":
                    empty = empty[1:]
                for t in empty:
                    tl = ops.remove_track(tl, t.id)
            return tl

        if not self.edit("Delete empty tracks", go):
            self.say("There are no empty tracks")

    def move_track(self, track_id: str, step: int) -> None:
        """Move a track one place up (+1) or down (-1) on screen."""
        tl = self.tl
        track = tl.track(track_id)
        same = [t.id for t in tl.tracks if track and t.kind == track.kind]
        if track is None:
            return
        j = same.index(track_id) + (step if track.kind != "audio" else -step)
        if 0 <= j < len(same):
            self.edit("Move track", lambda tl: ops.move_track(tl, track_id, j))

    def place_track(self, track_id: str, index: int) -> None:
        """Put a track at ``index`` among its kind, counted from the picture and sound border."""
        self.edit("Move track", lambda tl: ops.move_track(tl, track_id, index))

    # ---- timelines
    def new_timeline(self, tl: Timeline) -> None:
        self.session.apply("New timeline", lambda p: p.with_timeline(tl))
        self.session.set_timeline(tl.id)

    def duplicate_timeline(self) -> None:
        tl = self.tl
        if tl:
            self.new_timeline(replace(tl, id=new_id(), name=f"{tl.name} copy"))

    def delete_timeline(self) -> None:
        tl, p = self.tl, self.session.project
        if tl is None or len(p.timelines) < 2:
            self.say("A project keeps at least one timeline")
        elif any(c.timeline_id == tl.id for x in p.timelines for t in x.tracks for c in t.clips):
            self.say("A compound clip uses this timeline, so it was kept")
        else:
            self.session.apply("Delete timeline", lambda p: replace(p, timelines=tuple(t for t in p.timelines if t.id != tl.id)))

    def set_follow(self, mode: str) -> None:
        self.follow = mode
        self.set_pref("timeline.follow", mode)
        self.follow_changed.emit()


def _marker_fields(m: Marker) -> dict:
    return {"frame": m.frame, "name": m.name, "note": m.note, "color": m.color, "duration": m.duration}


def _count(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _kind_word(kind: str) -> str:
    return {"video": "picture", "audio": "sound"}.get(kind, kind)
