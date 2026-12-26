"""Puts an effect where it belongs: on clips, on a cut, on a track, or as a new clip."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from typing import Any

from ...effects import registry
from ...effects.presets import split_id
from ...model import ops
from ...model.types import Clip, EffectInstance, Timeline, Track, new_id

MIME = "application/x-splicewell-effect"
SECONDS = 5  # length of a new title or generator


def apply_effect(session, type_id: str, target_ids: Iterable[str] | None = None, params: dict[str, Any] | None = None,
                 frame: int | None = None, track_id: str = "") -> bool:
    """Apply an effect or a ready-made look in one undo step. False, with a reason in the status bar, when nothing fits.

    ``type_id`` is an effect id or the id of a look from ``effects.presets``. ``target_ids`` are clips,
    tracks, transitions or "master"; without them the selection is used, then the playhead. ``frame``
    and ``track_id`` say where a new title or generator goes.
    """
    kind, start = split_id(type_id)
    d = registry.get(kind)
    tl = session.timeline
    if d is None:
        return _no(session, "This effect is not in this version of the app")
    if tl is None:
        return _no(session, "Open or create a timeline first")
    start = {**start, **(params or {})}
    ids = set(target_ids) if target_ids is not None else set(session.selection)
    if d.category in ("title", "generator", "audio_generator"):
        return _new_clip(session, tl, d, start, _name(type_id, d), session.playhead if frame is None else frame, track_id)
    if d.category == "transition":
        return _transition(session, tl, d, start, ids)
    if d.category == "audio_generator":
        from ..mixer.commands import insert_generator

        return insert_generator(session, d.id, start, session.playhead if frame is None else frame, track_id)
    if d.category == "audio":
        return _sound(session, tl, d, start, ids)
    if d.category == "matte":
        return _no(session, "Mattes are added to a grade node on the Grade page")
    return _filter(session, tl, d, start, ids, _name(type_id, d))


def _no(session, why: str) -> bool:
    session.status.emit(why)
    return False


def _name(type_id: str, d) -> str:
    from ...effects.presets import PRESETS

    return next((p.name for p in PRESETS if p.id == type_id), d.name)


def _some(n: int, what: str = "clip") -> str:
    return f"{n} {what}{'' if n == 1 else 's'}"


# ---------------------------------------------------------------- picture effects


def _filter(session, tl: Timeline, d, params, ids: set[str], name: str) -> bool:
    chosen = [(t, c) for t in tl.tracks for c in t.clips if c.id in ids]
    if not chosen:
        c = session.current_clip()
        found = tl.find_clip(c.id) if c else None
        chosen = [found] if found else []
    if not chosen:
        return _no(session, "Select a clip, or put the playhead over one, then try again")
    pictures = [(t, c) for t, c in chosen if t.kind == "video"]
    if not pictures:
        return _no(session, f"{name} changes the picture, and the selected clips have none")
    free = {c.id for t, c in pictures if not t.locked}
    if not free:
        return _no(session, "The track is locked. Unlock it first")

    def go(tl: Timeline) -> Timeline:
        return _map_clips(tl, free, lambda c: replace(c, effects=(*c.effects, EffectInstance(d.id, dict(params)))))

    session.edit_timeline(f"Add {name.lower()}", go)
    session.status.emit(f"Added {name.lower()} to {_some(len(free))}")
    return True


def _map_clips(tl: Timeline, ids: set[str], fn) -> Timeline:
    return replace(tl, tracks=tuple(
        replace(t, clips=tuple(fn(c) if c.id in ids else c for c in t.clips)) if any(c.id in ids for c in t.clips) else t for t in tl.tracks))


# ---------------------------------------------------------------- transitions


def cuts(tl: Timeline, ids: set[str] | None = None, sound: bool = False) -> list[tuple[int, Track, Clip | None, Clip | None]]:
    """Every clip edge on unlocked picture tracks (or sound tracks): (frame, track, clip ending there, clip starting there).

    With ``ids`` only edges of those clips are given, and only the shared one when it joins two of them.
    """
    out = []
    for t in tl.audio_tracks() if sound else tl.video_tracks():
        if t.locked:
            continue
        for i, c in enumerate(t.clips):
            prev = t.clips[i - 1] if i and t.clips[i - 1].end == c.start else None
            out.append((c.start, t, prev, c))
            if i + 1 == len(t.clips) or t.clips[i + 1].start != c.end:
                out.append((c.end, t, c, None))
    if ids is not None:
        out = [x for x in out if any(c is not None and c.id in ids for c in x[2:])]
        inner = [x for x in out if x[2] is not None and x[3] is not None and x[2].id in ids and x[3].id in ids]
        out = inner or out
    return out


def _transition(session, tl: Timeline, d, params, ids: set[str]) -> bool:
    label = f"Add {d.name.lower()}"
    sound = "sound" in d.tags  # a sound crossfade goes on sound tracks, every other one on picture tracks
    tracks = tl.audio_tracks() if sound else tl.video_tracks()
    old = [x for t in tracks for x in t.transitions if x.id in ids]
    if old:
        def swap(tl: Timeline) -> Timeline:
            for x in old:
                tl = ops.update_transition(tl, x.id, type=d.id, params=dict(params))
            return tl

        if session.edit_timeline(f"Change to {d.name.lower()}", swap):
            session.status.emit(f"Changed {_some(len(old), 'transition')} to {d.name.lower()}")
            return True
        return _no(session, f"This is already {d.name.lower()}, or its track is locked")
    clip_ids = {c.id for t in tracks for c in t.clips if c.id in ids}
    near = cuts(tl, clip_ids or None, sound)
    if not near:
        if any(t.clips for t in tracks):
            return _no(session, "The track is locked. Unlock it first")
        return _no(session, "Add clips to the timeline first. A transition goes on the cut between two clips")
    both = [x for x in near if x[2] is not None and x[3] is not None and x[2].id in clip_ids and x[3].id in clip_ids]
    if both:
        picked = both  # several joined clips are selected: one on each cut between them
    else:
        # The nearest edge wins. On a tie take a real cut, then the higher track.
        order = {t.id: i for i, t in enumerate(tl.tracks)}
        picked = [min(near, key=lambda x: (abs(x[0] - session.playhead), x[2] is None or x[3] is None, -order[x[1].id]))]
        if not clip_ids and abs(picked[0][0] - session.playhead) > 10 * tl.fps:
            return _no(session, "Move the playhead near a cut, or select two clips that touch")
    second = max(2, round(tl.fps / 4 if sound else tl.fps))
    held = False
    made: list[str] = []

    def go(tl: Timeline) -> Timeline:
        nonlocal held
        for _f, _t, a, b in picked:
            n, ok = _fit(session.project, tl, a, b, second)
            held |= not ok
            new = ops.add_transition(tl, a.id if a else "", b.id if b else "", d.id, n, "center" if a and b else "end" if a else "start", dict(params))
            before = {x.id for t in tl.tracks for x in t.transitions}
            made.extend(x.id for t in new.tracks for x in t.transitions if x.id not in before)
            tl = new
        return tl

    if not session.edit_timeline(label, go):
        return _no(session, "There is no room for a transition here. Another one already fills this clip")
    session.set_selection(made)
    if held:
        session.status.emit("These clips have no spare footage at the cut, so their edge frames are held during the transition")
    else:
        where = "to the start of the clip" if picked[0][2] is None else "to the end of the clip" if picked[0][3] is None else "at the cut"
        session.status.emit(f"Added {d.name.lower()} {where if len(picked) == 1 else f'on {len(picked)} cuts'}")
    return True


def _fit(project, tl: Timeline, a: Clip | None, b: Clip | None, want: int) -> tuple[int, bool]:
    """The length up to ``want`` that the unused footage covers, and whether there is enough of it."""
    want = max(2, min(want, *(c.duration for c in (a, b) if c)))
    if a is None or b is None:
        return want, True
    room = [2 * x for x in (ops.max_handles(project, tl, a)[1], ops.max_handles(project, tl, b)[0]) if x is not None]
    n = min([want, *room])
    return (n, True) if n >= 4 else (want, False)


# ---------------------------------------------------------------- titles and generators


def _new_clip(session, tl: Timeline, d, params, name: str, frame: int, track_id: str) -> bool:
    n = max(1, round(SECONDS * tl.fps))
    frame = max(0, int(frame))
    kind = "audio" if d.category == "audio_generator" else "video"
    clip = Clip(new_id(), "title" if d.category == "title" else "generator", name, frame, n, generator=EffectInstance(d.id, dict(params)))
    if track_id:
        t = tl.track(track_id)
        if t is None or t.kind != kind:
            return _no(session, f"{name} goes on a {'sound' if kind == 'audio' else 'picture'} track")
        if t.locked:
            return _no(session, "The track is locked. Unlock it first")

    def go(tl: Timeline) -> Timeline:
        t = tl.track(track_id) if track_id else _free_track(tl, kind, frame, frame + n)
        if t is None:
            have = {t.id for t in tl.tracks}
            tl = ops.add_track(tl, kind)
            t = next(t for t in tl.tracks if t.id not in have)
        return ops.overwrite(tl, {t.id: [clip]}, frame)

    if not session.edit_timeline(f"Add {name.lower()}", go):
        return _no(session, f"{name} could not be placed here")
    session.set_selection({clip.id})
    found = session.timeline.find_clip(clip.id)
    session.status.emit(f"Added {name.lower()} on {found[0].name}" if found else f"Added {name.lower()}")
    return True


def _free_track(tl: Timeline, kind: str, f0: int, f1: int) -> Track | None:
    """A free, unlocked track that is switched on: for pictures the lowest above everything in this range."""
    tracks = tl.video_tracks() if kind == "video" else tl.audio_tracks()
    busy = [any(c.start < f1 and c.end > f0 for c in t.clips) for t in tracks]
    first = max((i for i, b in enumerate(busy) if b), default=-1) + 1 if kind == "video" else 0
    solo = any(t.solo for t in tracks)
    return next((t for t, b in list(zip(tracks, busy, strict=True))[first:] if not b and not t.locked and not t.muted and (t.solo or not solo)), None)


# ---------------------------------------------------------------- sound


def _sound(session, tl: Timeline, d, params, ids: set[str]) -> bool:
    label, inst = f"Add {d.name.lower()}", lambda: EffectInstance(d.id, dict(params))
    if "master" in ids:
        session.edit_timeline(label, lambda tl: replace(tl, master_effects=(*tl.master_effects, inst())))
        session.status.emit(f"Added {d.name.lower()} to the master")
        return True
    tracks = [t for t in tl.audio_tracks() if t.id in ids]
    clips = [(t, c) for t in tl.audio_tracks() for c in t.clips if c.id in ids]
    if not tracks and not clips:
        links = {c.link_id for t in tl.video_tracks() for c in t.clips if c.id in ids and c.link_id}
        clips = [(t, c) for t in tl.audio_tracks() for c in t.clips if c.link_id in links and c.link_id]
    if not tracks and not clips:
        if ids:
            return _no(session, f"{d.name} is for sound. Select a sound clip or a sound track")
        clips = [(t, c) for t in tl.audio_tracks() for c in t.clips if c.start <= session.playhead < c.end and not t.muted][:1]
    if not tracks and not clips:
        return _no(session, f"{d.name} is for sound. Select a sound clip or a sound track")
    if tracks:
        free = {t.id for t in tracks if not t.locked}
    else:
        free = {c.id for t, c in clips if not t.locked}
    if not free:
        return _no(session, "The track is locked. Unlock it first")

    def go(tl: Timeline) -> Timeline:
        if tracks:
            return replace(tl, tracks=tuple(replace(t, effects=(*t.effects, inst())) if t.id in free else t for t in tl.tracks))
        return _map_clips(tl, free, lambda c: replace(c, effects=(*c.effects, inst())))

    session.edit_timeline(label, go)
    session.status.emit(f"Added {d.name.lower()} to {_some(len(free), 'track' if tracks else 'clip')}")
    return True


__all__ = ["MIME", "apply_effect", "cuts"]
