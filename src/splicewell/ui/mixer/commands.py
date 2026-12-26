"""The commands of the Sound menu."""

from __future__ import annotations

from fractions import Fraction

from PySide6.QtWidgets import QApplication

from ...audio import ops as sound
from ...model import ops
from ...model.types import Track


def _window():
    return QApplication.activeWindow()


def install(session, services) -> None:
    add = services.actions.add

    def tl():
        return session.timeline

    def selected() -> list:
        return [c for t in tl().audio_tracks() if not t.locked for c in t.clips if c.id in session.selection] if tl() else []

    def has_sound() -> bool:
        return tl() is not None and any(t.clips for t in tl().audio_tracks())

    def add_track() -> None:
        session.edit_timeline("Add sound track", lambda t: ops.add_track(t, "audio"))

    add("sound.record", "Record voice...", lambda: record_voice(session, services), menu="Sound", group="new", enabled=lambda: tl() is not None)
    add("sound.track", "Add sound track", add_track, menu="Sound", group="new", enabled=lambda: tl() is not None)
    add("sound.tone", "Insert test tone", lambda: insert_generator(session, "audio.tone"), menu="Sound", group="new",
        enabled=lambda: tl() is not None)
    add("sound.noise", "Insert noise", lambda: insert_generator(session, "audio.noise"), menu="Sound", group="new",
        enabled=lambda: tl() is not None)
    add("sound.normalise", "Normalise clips...", lambda: normalise(session, services), menu="Sound", group="level", enabled=lambda: bool(selected()))
    add("sound.duck", "Duck music under speech...", lambda: duck(session, services), menu="Sound", group="level", enabled=has_sound)
    add("sound.crossfades", "Crossfade the cuts of selected clips", lambda: crossfade_cuts(session, services), menu="Sound", group="level",
        enabled=lambda: bool(selected()))


def free_track(session, frame: int, length: int) -> Track | None:
    """A sound track with room at ``frame``: the first unlocked one that is empty there."""
    tl = session.timeline
    for t in tl.audio_tracks():
        if not t.locked and not any(c.start < frame + length and c.end > frame for c in t.clips):
            return t
    return None


def insert_generator(session, effect_id: str, params: dict | None = None, frame: int | None = None, track_id: str = "",
                     seconds: float = 5.0) -> bool:
    """A tone or noise clip at the playhead, on ``track_id`` or on the first sound track with room."""
    tl = session.timeline
    if tl is None:
        return False
    n = max(1, round(seconds * tl.fps))
    at = session.playhead if frame is None else max(0, frame)
    clip = sound.generator_clip(effect_id, at, n, **(params or {}))
    given = tl.track(track_id) if track_id else None
    if given is not None and (given.kind != "audio" or given.locked):
        given = None

    def go(tl):
        t = given or free_track(session, at, n)
        if t is None:
            tl = ops.add_track(tl, "audio")
            t = tl.audio_tracks()[-1]
        return ops.overwrite(tl, {t.id: [clip]}, at)

    done = session.edit_timeline(f"Insert {clip.name.lower()}", go)
    session.set_selection([clip.id])
    return done


def crossfade_cuts(session, services, seconds: float = 0.1) -> None:
    """A short crossfade on every cut between two touching clips where at least one is selected."""
    ids = set(session.selection)
    sources = session.project

    def go(tl):
        n = max(2, round(Fraction(seconds).limit_denominator(1000) * tl.fps))
        for t in tl.audio_tracks():
            have = {x.clip_a for x in t.transitions}
            for a, b in zip(t.clips, t.clips[1:], strict=False):
                if a.end == b.start and a.id not in have and (a.id in ids or b.id in ids) and not t.locked:
                    tl = ops.add_transition(tl, a.id, b.id, "audio.crossfade", n, "center", source_len=sources)
        return tl

    if not session.edit_timeline("Crossfade cuts", go):
        services.notify("There is no cut to crossfade. Select clips that touch another clip.", "info")


def record_voice(session, services):
    from .dialogs import VoiceRecorder

    d = VoiceRecorder(session, services, _window())
    d.show()
    return d


def normalise(session, services):
    from .dialogs import NormaliseDialog

    d = NormaliseDialog(session, services, _window())
    d.show()
    return d


def duck(session, services):
    from .dialogs import DuckDialog

    d = DuckDialog(session, services, _window())
    d.show()
    return d

