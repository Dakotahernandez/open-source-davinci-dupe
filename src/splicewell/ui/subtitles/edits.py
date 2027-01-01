"""Edits on subtitle tracks, as pure functions ``Timeline -> Timeline``."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace

from ...model.types import Clip, Timeline, Track, new_id, replace_track

READ_FAST = 17  # characters a second that most people read with ease
READ_LIMIT = 21  # above this many will not finish
LINE_LIMIT = 42  # characters in one line
MAX_LINES = 2
SHORTEST = 0.8  # seconds

_TAG = re.compile(r"<[^<>]*>")


def subtitle_tracks(tl: Timeline | None) -> tuple[Track, ...]:
    return tuple(t for t in tl.tracks if t.kind == "subtitle") if tl else ()


def free_track(tl: Timeline, track_id: str) -> Track | None:
    t = tl.track(track_id)
    return t if t is not None and t.kind == "subtitle" and not t.locked else None


@dataclass(frozen=True, slots=True)
class Reading:
    """How easy a subtitle is to read."""

    speed: float  # characters a second
    longest: int  # characters in its longest line
    lines: int
    seconds: float

    @property
    def level(self) -> int:
        """0 is fine, 1 is quick, 2 is too much for many people."""
        if self.speed > READ_LIMIT or self.longest > LINE_LIMIT * 1.25 or self.lines > MAX_LINES + 1:
            return 2
        return 1 if self.speed > READ_FAST or self.longest > LINE_LIMIT or self.lines > MAX_LINES or self.seconds < SHORTEST else 0

    @property
    def why(self) -> str:
        """The first thing to fix, or ""."""
        if self.speed > READ_FAST:
            return f"{self.speed:.0f} characters a second is {'too fast for many people' if self.speed > READ_LIMIT else 'quick'}. Shorten the text or show it longer."
        if self.longest > LINE_LIMIT:
            return f"One line has {self.longest} characters. Up to {LINE_LIMIT} fit well."
        if self.lines > MAX_LINES:
            return f"{self.lines} lines cover a lot of the picture. Split it in two."
        if self.seconds < SHORTEST:
            return "It is on screen for less than a second."
        return ""


def reading(clip: Clip, fps) -> Reading:
    lines = [_TAG.sub("", x).strip() for x in clip.text.strip().split("\n")]
    n = sum(len(x) for x in lines) + max(len(lines) - 1, 0)
    seconds = float(clip.duration / fps)
    return Reading(n / seconds, max(map(len, lines)), len(lines), seconds)


def label(text: str) -> str:
    """The clip's name on the timeline."""
    return (_TAG.sub("", text).strip().split("\n")[0][:40]) or "Subtitle"


def set_text(tl: Timeline, clip_id: str, text: str) -> Timeline:
    found = tl.find_clip(clip_id)
    if not found or found[0].locked or found[1].text == text:
        return tl
    return _swap(tl, found[0], {clip_id: [replace(found[1], text=text, name=label(text))]})


def _swap(tl: Timeline, track: Track, new: dict[str, list[Clip]]) -> Timeline:
    clips = tuple(sorted((x for c in track.clips for x in new.get(c.id, [c])), key=lambda c: c.start))
    return replace_track(tl, replace(track, clips=clips))


def set_times(tl: Timeline, clip_id: str, start: int | None = None, end: int | None = None) -> Timeline:
    """Move one edge or both, held between the subtitles before and after it."""
    found = tl.find_clip(clip_id)
    if not found or found[0].locked:
        return tl
    t, c = found
    i = t.clips.index(c)
    lo = t.clips[i - 1].end if i else 0
    hi = t.clips[i + 1].start if i + 1 < len(t.clips) else None
    a, b = c.start if start is None else int(start), c.end if end is None else int(end)
    if start is not None and end is None and a >= c.end:  # moved past its own end: keep the length
        b = a + c.duration
    a = max(a, lo)
    if hi is not None:
        a, b = min(a, hi - 1), min(b, hi)
    b = max(b, a + 1)
    return tl if (a, b) == (c.start, c.end) else _swap(tl, t, {clip_id: [replace(c, start=a, duration=b - a)]})


def split_point(text: str, share: float) -> int:
    """The best place to break ``text`` near ``share`` of its length: a new line, a sentence, a comma, a space."""
    n = len(text)
    want = share * n
    best, cost = 0, float("inf")
    for i in range(1, n):
        if not text[i - 1].isspace():
            continue
        before = text[:i].rstrip()
        bonus = 0.30 if text[i - 1] == "\n" else 0.26 if before[-1:] in ".!?\u2026" else 0.12 if before[-1:] in ",;:" else 0
        c = abs(i - want) / n - bonus
        if c < cost and before and text[i:].strip():
            best, cost = i, c
    return best


def split_cue(tl: Timeline, clip_id: str, frame: int | None = None, at: int | None = None) -> Timeline:
    """Cut a subtitle in two. ``frame`` cuts at that time, ``at`` after that many characters of its text.

    With one of them the other is worked out from it, with neither it is cut in the middle.
    """
    found = tl.find_clip(clip_id)
    if not found or found[0].locked or found[1].duration < 2:
        return tl
    t, c = found
    n = max(len(c.text), 1)
    if at is None or not 0 < at < n:
        at = split_point(c.text, (frame - c.start) / c.duration if frame is not None else 0.5)
        if not at and frame is None:
            return tl  # one word cannot be split in the middle
    if frame is None:
        frame = c.start + round(c.duration * at / n)
    frame = min(max(frame, c.start + 1), c.end - 1)
    left, right = c.text[:at].strip() if at else c.text, c.text[at:].strip() if at else c.text
    a = replace(c, duration=frame - c.start, text=left, name=label(left))
    b = replace(c, id=new_id(), start=frame, duration=c.end - frame, text=right, name=label(right))
    return _swap(tl, t, {clip_id: [a, b]})


def merge_cues(tl: Timeline, ids: Iterable[str]) -> Timeline:
    """Join subtitles of one track into the first of them, with everything between."""
    ids = set(ids)
    for t in subtitle_tracks(tl):
        at = [i for i, c in enumerate(t.clips) if c.id in ids]
        if t.locked or len(at) < 2:
            continue
        run = t.clips[at[0] : at[-1] + 1]
        text = _joined([c.text.strip() for c in run if c.text.strip()])
        one = replace(run[0], duration=run[-1].end - run[0].start, text=text, name=label(text))
        return _swap(tl, t, {c.id: [one] if c is run[0] else [] for c in run})
    return tl


def _joined(parts: list[str]) -> str:
    """One line where it fits, else two of about the same length."""
    flat = " ".join(" ".join(p.split()) for p in parts)
    if len(flat) <= LINE_LIMIT:
        return flat
    if len(parts) == 2 and all("\n" not in p and len(p) <= LINE_LIMIT for p in parts):
        return "\n".join(parts)
    at = split_point(flat, 0.5) if len(flat) <= 2 * LINE_LIMIT + 1 else 0
    return f"{flat[:at].strip()}\n{flat[at:].strip()}" if at else flat


def shift(tl: Timeline, track_id: str, frames: int, after: int = 0) -> Timeline:
    """Move every subtitle that starts at ``after`` or later. Nothing goes before the start or over a neighbour."""
    t = free_track(tl, track_id)
    if t is None or not frames:
        return tl
    moving = [c for c in t.clips if c.start >= after]
    if not moving:
        return tl
    floor = max((c.end for c in t.clips if c.start < after), default=0)
    frames = max(int(frames), floor - moving[0].start)
    return _swap(tl, t, {c.id: [replace(c, start=c.start + frames)] for c in moving}) if frames else tl


def add_cue(tl: Timeline, track_id: str, frame: int, text: str = "", length: int | None = None) -> tuple[Timeline, str]:
    """A new subtitle at ``frame``, as long as there is room for. Gives (timeline, its id), "" when nothing fits.

    When another subtitle is showing at ``frame``, the new one starts after it.
    """
    t = free_track(tl, track_id)
    if t is None:
        return tl, ""
    length = length or max(1, round(2 * tl.fps))
    frame = max(0, int(frame))
    for c in t.clips:
        if c.start <= frame < c.end:
            frame = c.end
    after = min((c.start for c in t.clips if c.start >= frame), default=None)
    if after is not None:
        length = min(length, after - frame)
    if length < 1:
        return tl, ""
    c = Clip(new_id(), "subtitle", label(text), frame, length, text=text)
    return replace_track(tl, replace(t, clips=tuple(sorted((*t.clips, c), key=lambda c: c.start)))), c.id


def set_meta(tl: Timeline, track_id: str, **values) -> Timeline:
    t = tl.track(track_id)
    if t is None:
        return tl
    meta = {k: v for k, v in {**t.meta, **values}.items() if v is not None}
    return tl if meta == t.meta else replace_track(tl, replace(t, meta=meta))
