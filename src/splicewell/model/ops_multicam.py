"""Multicam: line cameras up by their sound or timecode, then cut between them.

A multicam clip is a compound clip whose inner timeline has one video and one audio track for each
angle. ``Clip.angle`` picks the track that plays, so changing the camera is one small edit, and
every trim, transition and grade works as on any other clip.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from math import ceil, floor

import numpy as np

from .ops_core import SLACK, Work
from .timecode import parse_tc
from .types import Clip, MediaItem, Project, Timeline, Track, new_id

__all__ = ["AudioSync", "angle_names", "cut_to_angle", "make_multicam", "multicam_clip_at", "offsets_by_timecode",
           "set_angle", "sync_audio", "sync_offsets_by_audio"]

COARSE_HZ = 200  # rate of the loudness-change signal that finds the rough offset


@dataclass(frozen=True, slots=True)
class AudioSync:
    offsets: tuple[Fraction, ...]  # seconds after the first signal starts that each one starts; may be negative
    confidence: tuple[float, ...]  # 0 no match .. 1 certain; the reference has 1


# ---------------------------------------------------------------- lining sound up


def _mono(x) -> np.ndarray:
    """Samples (n,) or (n, channels), as float mono."""
    a = np.asarray(x, np.float32)
    return a.mean(1) if a.ndim == 2 else a


def _onsets(x: np.ndarray, rate: float) -> np.ndarray:
    """How much louder it gets, ``COARSE_HZ`` times a second. Close and far microphones agree on this."""
    hop = rate / COARSE_HZ
    n = int(len(x) / hop)
    if n < 2:
        return np.zeros(0, np.float32)
    total = np.concatenate([[0.0], np.cumsum(np.asarray(x, np.float64) ** 2)])
    edges = np.minimum((np.arange(n + 1) * hop).astype(np.int64), len(x))
    power = np.diff(total[edges]) / max(hop, 1)
    level = np.log10(power + max(float(power.max()) * 1e-5, 1e-12))
    out = np.maximum(np.diff(level, prepend=level[:1]), 0)
    return (out - out.mean()).astype(np.float32)


def _correlate(a: np.ndarray, b: np.ndarray, least: int) -> tuple[np.ndarray, int]:
    """Likeness of ``a`` with ``b`` started ``lag`` later, for lags from -(len(b) - 1). Returns (values, first lag).

    Normalised by what overlaps, so short overlaps compete fairly; those under ``least`` count as 0.
    """
    from scipy.signal import fftconvolve

    c = fftconvolve(a, b[::-1])
    ea = np.concatenate([[0.0], np.cumsum(a.astype(np.float64) ** 2)])
    eb = np.concatenate([[0.0], np.cumsum(b.astype(np.float64) ** 2)])
    lag = np.arange(-(len(b) - 1), len(a))
    lo, hi = np.maximum(lag, 0), np.minimum(lag + len(b), len(a))
    pa, pb = ea[hi] - ea[lo], eb[hi - lag] - eb[lo - lag]
    size = np.sqrt(np.maximum(pa * pb, 1e-20))
    floor_ = 0.05 * np.sqrt(ea[-1] * eb[-1]) + 1e-12  # quiet stretches must not win by dividing by nearly nothing
    out = c / np.maximum(size, floor_)
    out[(hi - lo) < least] = 0
    return out, -(len(b) - 1)


def _pair(a: np.ndarray, b: np.ndarray, oa: np.ndarray, ob: np.ndarray, rate: float) -> tuple[float, float]:
    """(seconds after ``a`` starts that ``b`` starts, confidence)."""
    if len(oa) < 2 or len(ob) < 2 or not oa.any() or not ob.any():
        return 0.0, 0.0
    least = min(COARSE_HZ, len(oa) // 2, len(ob) // 2)
    c, first = _correlate(oa, ob, max(least, 2))
    k = int(np.argmax(c))
    peak = float(c[k])
    away = np.abs(np.arange(len(c)) - k) > COARSE_HZ // 10
    second = float(c[away].max()) if away.any() else 0.0
    sure = max(0.0, min(1.0, (peak - max(second, 0)) / max(peak, 1e-9) * 2)) * min(1.0, max(peak, 0) * 2)
    offset = (k + first) / COARSE_HZ
    return _refine(a, b, offset, rate), sure


def _refine(a: np.ndarray, b: np.ndarray, offset: float, rate: float, seconds: float = 8.0) -> float:
    """Sharpen a rough offset to the sample, on the loudest shared stretch."""
    reach = int(rate * 2.5 / COARSE_HZ) + 1
    shift = round(offset * rate)
    lo, hi = max(0, shift), min(len(a), shift + len(b))
    if hi - lo < rate / 10 or rate < COARSE_HZ * 4:
        return offset
    n = int(min(hi - lo, seconds * rate))
    if hi - lo > n:
        power = np.concatenate([[0.0], np.cumsum(b[lo - shift:hi - shift].astype(np.float64) ** 2)])
        steps = np.arange(0, hi - lo - n + 1, max(1, n // 4))
        lo += int(steps[np.argmax(power[steps + n] - power[steps])])
    seg = b[lo - shift:lo - shift + n]
    start = max(0, lo - reach)
    win = a[start:lo + n + reach]
    if len(win) < len(seg) or not seg.any() or not win.any():
        return offset
    from scipy.signal import fftconvolve

    c = np.abs(fftconvolve(win - win.mean(), (seg - seg.mean())[::-1], mode="valid"))
    k = int(np.argmax(c))
    frac = 0.0
    if 0 < k < len(c) - 1:
        l, m, r = float(c[k - 1]), float(c[k]), float(c[k + 1])
        frac = 0.5 * (l - r) / (l - 2 * m + r) if l - 2 * m + r else 0.0
    return (start + k + frac - (lo - shift)) / rate


def sync_audio(signals: Sequence, rate: float) -> AudioSync:
    """Line recordings of the same event up by their sound.

    ``signals`` are samples, mono or with channels, all at ``rate``. 8000 a second is plenty, and quick.
    Every recording is matched with every other, and the surest matches decide, so a camera that shares
    nothing with the first can still be placed through a third one.
    """
    xs = [_mono(s) for s in signals]
    if len(xs) < 2:
        return AudioSync(tuple(Fraction(0) for _ in xs), tuple(1.0 for _ in xs))
    on = [_onsets(x, rate) for x in xs]
    n = len(xs)
    longest = max(range(n), key=lambda i: len(xs[i]))
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if n <= 12 or longest in (i, j)]
    found = {(i, j): _pair(xs[i], xs[j], on[i], on[j], rate) for i, j in pairs}
    at, sure = {0: 0.0}, {0: 1.0}
    while len(at) < n:  # grow from the first recording, always along the surest match left
        i, j = max((p for p in pairs if (p[0] in at) != (p[1] in at)), key=lambda p: found[p][1])
        d, c = found[i, j]
        if i in at:
            at[j], sure[j] = at[i] + d, min(c, sure[i])
        else:
            at[i], sure[i] = at[j] - d, min(c, sure[j])
    return AudioSync(tuple(Fraction(at[i]).limit_denominator(1_000_000) if sure[i] else Fraction(0) for i in range(n)),
                     tuple(round(sure[i], 3) for i in range(n)))


def sync_offsets_by_audio(signals: Sequence, rate: float) -> list[Fraction]:
    """Seconds after the first recording starts that each one starts. See ``sync_audio``."""
    return list(sync_audio(signals, rate).offsets)


def offsets_by_timecode(items: Sequence[MediaItem]) -> list[Fraction]:
    """The same from the timecode the cameras wrote, for cameras that were jammed together."""
    at = []
    for m in items:
        fps = m.video.fps if m.video else Fraction(24)
        try:
            at.append(Fraction(parse_tc(m.start_timecode, fps)) / fps)
        except ValueError:
            at.append(Fraction(0))
    return [t - at[0] for t in at] if at else []


# ---------------------------------------------------------------- building and cutting


def make_multicam(project: Project, media_ids: Sequence[str], offsets: Sequence[Fraction] | None = None, name: str = "Multicam",
                  like: Timeline | None = None) -> tuple[Project, str]:
    """A timeline with a video and an audio track for each camera. Returns (project, its id).

    ``offsets`` are seconds each recording starts after the first. Size and rate come from ``like``, else
    from the first camera. Drop the result
    on a timeline with ``compound_clips(..., angle=1)``.
    """
    items = [m for i in media_ids if (m := project.media_item(i)) is not None]
    if not items:
        return project, ""
    offs = [Fraction(o) for o in offsets] if offsets is not None else [Fraction(0)] * len(items)
    base = min(offs)
    info = next((m.video for m in items if m.video), None)
    if like is not None:
        width, height, fps, rate = like.width, like.height, like.fps, like.sample_rate
    else:
        width, height = (info.width, info.height) if info else (1920, 1080)
        if info and info.rotation % 180:
            width, height = height, width
        fps, rate = info.fps if info else Fraction(24), 48000
    videos, audios = [], []
    for i, (m, o) in enumerate(zip(items, offs, strict=True)):
        t = o - base
        start = ceil(t * fps - Fraction(1, 1000))
        lead = max(Fraction(0), Fraction(start) / fps - t)  # keeps step closer than a frame
        length = max(1, floor((m.duration - lead) * fps + SLACK)) if m.kind != "image" else round(60 * fps)
        link = new_id() if m.video and m.audio else ""
        label = f"Angle {i + 1}: {m.name}"

        def clip(m=m, start=start, length=length, lead=lead, link=link) -> tuple[Clip, ...]:
            return (Clip(new_id(), "media", m.name, start, length, media_id=m.id, source_in=lead, link_id=link),)

        videos.append(Track(new_id(), "video", label, clip() if m.video else ()))
        audios.append(Track(new_id(), "audio", label, clip() if m.audio else ()))
    inner = Timeline(new_id(), name, width, height, fps, rate, (*videos, *audios), start_timecode="00:00:00:00")
    return project.with_timeline(inner), inner.id


def angle_names(project: Project, clip: Clip) -> list[str]:
    """Names of the angles a multicam clip can show, first is angle 1."""
    inner = project.timeline(clip.timeline_id) if clip.kind == "compound" else None
    return [t.name for t in inner.tracks if t.kind == "video"] if inner else []


def multicam_clip_at(tl: Timeline, frame: int) -> Clip | None:
    """The top clip at ``frame`` that shows one angle."""
    for t in reversed(tl.video_tracks()):
        for c in t.clips:
            if c.start <= frame < c.end and c.kind == "compound" and c.angle and not t.locked:
                return c
    return None


def cut_to_angle(tl: Timeline, frame: int, angle: int, with_sound: bool = False) -> Timeline:
    """Cut to another camera at ``frame``, up to the next cut. On the first frame of a clip its camera changes.

    The sound goes on as it was, unless ``with_sound``.
    """
    c = multicam_clip_at(tl, frame)
    if c is None or angle < 1:
        return tl
    w = Work(tl)
    linked = w.find((c.id,), True)
    for i, (tid, x) in linked.items():
        if x.kind != "compound" or not x.angle or x.angle == angle or not x.start <= frame < x.end:
            continue
        if i != c.id and not with_sound:
            continue
        right = i if x.start == frame else w.cut(tid, frame, {i})[i]
        now = next(k for k in w.clips[tid] if k.id == right)
        w.swap(tid, {right: replace(now, angle=angle)})
    return w.done()


def set_angle(tl: Timeline, ids: Sequence[str], angle: int) -> Timeline:
    """Change the camera of whole clips, with no cut."""
    w = Work(tl)
    for tid, c in w.find(ids).values():
        if c.kind == "compound" and c.angle and c.angle != angle and angle >= 1:
            w.swap(tid, {c.id: replace(c, angle=angle)})
    return w.done()

