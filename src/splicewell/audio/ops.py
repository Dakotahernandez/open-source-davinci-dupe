"""Sound edits that need to listen first: normalise, duck, and finding silence.

The slow half measures and can run in a worker. The other half is a pure ``Timeline -> Timeline``
edit made from what was measured, to be run through the session so that it can be undone.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
from fractions import Fraction

import numpy as np

from ..effects import registry
from ..model.params import Animated, Keyframe, Param
from ..model.types import Clip, EffectInstance, Project, Timeline, new_id, replace_track
from .curves import FLOOR_DB
from .dsp import to_db
from .loudness import SILENCE, measure_render
from .mixer import Mixer, frame_to_sample

MAX_BOOST = 40.0  # dB: near-silence is not pulled up to the target


def shift_gain(p: Param, delta: float) -> Param:
    """Add ``delta`` dB to a gain, keys included."""
    if isinstance(p, Animated):
        return Animated(tuple(replace(k, value=max(FLOOR_DB, k.value + delta)) for k in p.keys))
    return max(FLOOR_DB, float(p) + delta)


def only_clips(project: Project, timeline_id: str, ids: Iterable[str]) -> Project:
    """The project with nothing audible but these clips: no track or master effects and gains."""
    ids = set(ids)
    tl = project.timeline(timeline_id)
    tracks = tuple(
        replace(t, clips=tuple(replace(c, enabled=True) for c in t.clips if c.id in ids), transitions=(), effects=(), gain_db=0.0, pan=0.0,
                muted=False, solo=False)
        for t in tl.tracks if t.kind == "audio"
    )  # fmt: skip
    return project.with_timeline(replace(tl, tracks=tracks, master_effects=(), master_gain_db=0.0))


def measure_clips(project: Project, timeline_id: str, ids: Iterable[str], mixer: Mixer, progress: Callable[[float], None] | None = None,
                  cancelled: Callable[[], bool] | None = None) -> dict[str, tuple[float, float]]:
    """{clip id: (loudness in LUFS, true peak in dBTP)} of each clip as it is now, gains and effects on it included."""
    tl = project.timeline(timeline_id)
    clips = [c for t in tl.audio_tracks() for c in t.clips if c.id in set(ids)]
    out = {}
    for i, c in enumerate(clips):
        alone = only_clips(project, timeline_id, [c.id])
        m = mixer.fork()
        a, b = frame_to_sample(c.start, tl), frame_to_sample(c.end, tl)
        r = measure_render(lambda s, n, m=m, p=alone: m.render(p, timeline_id, s, n), tl.sample_rate, a, b,
                           (lambda f, i=i: progress((i + f) / len(clips))) if progress else None, cancelled)
        if r is None:
            return {}
        # A clip shorter than one loudness window is judged by its peak instead.
        out[c.id] = (r.integrated if r.integrated > SILENCE else r.true_peak - 3.0 if r.seconds < 0.4 else SILENCE, r.true_peak)
    return out


def normalise_gains(levels: dict[str, tuple[float, float]], mode: str = "loudness", target: float = -16.0, together: bool = False,
                    ceiling: float = -1.0) -> dict[str, float]:
    """dB to add to each clip. ``mode`` is "loudness" or "peak".

    ``together`` moves all clips by one amount, set by the loudest, so that their balance stays.
    Loudness never pushes a peak over ``ceiling``.
    """
    out = {}
    for cid, (loud, peak) in levels.items():
        if peak <= -90:
            continue
        gain = target - (peak if mode == "peak" else loud)
        if mode != "peak":
            gain = min(gain, ceiling - peak)
        out[cid] = min(gain, MAX_BOOST)
    if together and out:
        least = min(out.values())
        out = dict.fromkeys(out, least)
    return out


def add_clip_gain(tl: Timeline, gains: dict[str, float]) -> Timeline:
    for t in tl.tracks:
        if t.locked or not any(c.id in gains for c in t.clips):
            continue
        clips = tuple(replace(c, audio=replace(c.audio, gain_db=shift_gain(c.audio.gain_db, gains[c.id]))) if c.id in gains else c
                      for c in t.clips)
        tl = replace_track(tl, replace(t, clips=clips))
    return tl


def match_loudness(tl: Timeline, by: float, true_peak: float, ceiling: float = -1.0) -> Timeline:
    """Make the whole mix ``by`` dB louder. Peaks that would pass ``ceiling`` go through a master limiter."""
    fx = tl.master_effects
    i = next((i for i in reversed(range(len(fx))) if fx[i].type == "audio.limiter" and fx[i].enabled), -1)
    if i < 0 and true_peak + by <= ceiling:
        return replace(tl, master_gain_db=shift_gain(tl.master_gain_db, by))
    if i < 0:
        fx, i = (*fx, EffectInstance("audio.limiter", {"ceiling": ceiling})), len(fx)
    lim = fx[i]
    was = lim.params.get("gain", 0.0)
    return replace(tl, master_effects=(*fx[:i], replace(lim, params={**lim.params, "gain": shift_gain(was, by)}), *fx[i + 1 :]))


# ---------------------------------------------------------------- speech and silence


def loud_parts(render: Callable[[int, int], np.ndarray], rate: int, start: int, end: int, threshold: float = -40.0,
               hold: float = 0.5, shortest: float = 0.08, progress: Callable[[float], None] | None = None,
               cancelled: Callable[[], bool] | None = None) -> list[tuple[int, int]]:
    """Sample ranges louder than ``threshold`` dB. Gaps shorter than ``hold`` seconds are bridged."""
    step = max(1, rate // 50)
    levels = []
    piece = step * 100
    for a in range(start, end, piece):
        if cancelled is not None and cancelled():
            return []
        x = render(a, min(piece, end - a))
        pad = -len(x) % step
        x = np.pad(x, ((0, pad), (0, 0))) if pad else x
        levels.append(np.sqrt((x.reshape(-1, step, x.shape[1]) ** 2).mean((1, 2))))
        if progress is not None:
            progress(min(1.0, (a + piece - start) / max(1, end - start)))
    if not levels:
        return []
    on = to_db(np.concatenate(levels)) > threshold
    d = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    out: list[tuple[int, int]] = []
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True):
        a, b = start + int(a) * step, min(end, start + int(b) * step)
        if out and a - out[-1][1] < hold * rate:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return [(a, b) for a, b in out if b - a >= shortest * rate]


def speech_parts(project: Project, timeline_id: str, track_ids: Iterable[str], mixer: Mixer, **kw) -> list[tuple[int, int]]:
    """Where the given tracks have sound, in timeline frames."""
    tl, ids = project.timeline(timeline_id), set(track_ids)
    only = project.with_timeline(replace(tl, tracks=tuple(replace(t, muted=t.id not in ids, solo=False) for t in tl.tracks),
                                         master_effects=(), master_gain_db=0.0))
    m = mixer.fork()
    end = frame_to_sample(tl.duration, tl)
    parts = loud_parts(lambda s, n: m.render(only, timeline_id, s, n), tl.sample_rate, 0, end, **kw)
    per = tl.sample_rate / float(tl.fps)
    return [(int(a // per), int(-(-b // per))) for a, b in parts]


def duck_track(tl: Timeline, track_id: str, parts: list[tuple[int, int]], amount: float = 12.0, down: float = 0.25, up: float = 0.8) -> Timeline:
    """Write gain keys on a track: ``amount`` dB lower during ``parts`` (frames), with fades in seconds around them.

    What the track had stays as its level between the parts. Keys that were there are replaced.
    """
    t = tl.track(track_id)
    if t is None or t.locked or not parts:
        return tl
    base = t.gain_db
    level = float(base.keys[0].value) if isinstance(base, Animated) and base.keys else 0.0 if isinstance(base, Animated) else float(base)
    fps = float(tl.fps)
    fall, rise = max(1, round(down * fps)), max(1, round(up * fps))
    keys: list[Keyframe] = []
    for i, (a, b) in enumerate(parts):
        before = parts[i - 1][1] if i else None
        if before is not None and a - before < fall + rise:
            keys = [k for k in keys if k.frame <= before]  # no room to come back up: stay down
        else:
            if a - fall >= 0:
                keys.append(Keyframe(a - fall, level))
        keys.append(Keyframe(a, level - amount))
        keys.append(Keyframe(b, level - amount))
        keys.append(Keyframe(b + rise, level))
    clean = [k for i, k in enumerate(keys) if i == 0 or k.frame > keys[i - 1].frame]
    return replace_track(tl, replace(t, gain_db=Animated(tuple(clean))))


# ---------------------------------------------------------------- new clips


def generator_clip(effect_id: str, start: int, duration: int, **params) -> Clip:
    """A test tone or noise clip for a sound track. ``effect_id`` is "audio.tone" or "audio.noise"."""
    d = registry.get(effect_id)
    if d is None or d.category != "audio_generator":
        raise ValueError(f"not a sound generator: {effect_id}")
    return Clip(new_id(), "generator", d.name, start, max(1, duration), generator=EffectInstance(effect_id, params))


def recording_clip(media_id: str, name: str, start: int, seconds: float, late: float, tl: Timeline) -> Clip:
    """The clip for a finished recording that began at frame ``start``. ``late`` is the device's delay in seconds."""
    skip = Fraction(max(0, round(late * tl.sample_rate)), tl.sample_rate)
    frames = int((Fraction(round(seconds * tl.sample_rate), tl.sample_rate) - skip) * tl.fps)
    return Clip(new_id(), "media", name, start, max(1, frames), media_id=media_id, source_in=skip)
