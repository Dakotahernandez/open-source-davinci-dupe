"""SubRip (.srt) and WebVTT (.vtt) subtitles, to and from subtitle tracks."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, replace
from fractions import Fraction
from math import ceil
from pathlib import Path

from ...model.timecode import format_clock, seconds_to_frames
from ...model.types import Clip, Timeline, Track, new_id
from .common import InterchangeError, decode_text


@dataclass(frozen=True, slots=True)
class Cue:
    start: Fraction  # seconds
    end: Fraction
    text: str


_TIME = r"(?:(\d+):)?(\d{1,2}):(\d{1,2})(?:[.,](\d{1,3}))?"
_ARROW = re.compile(rf"^\s*{_TIME}\s*-->\s*{_TIME}(.*)$")
_TAGS = re.compile(r"</?(?:b|i|u|s|c|v|font|ruby|rt|lang)(?:[ .][^<>]*)?/?>|<\d[\d:.]*>|\{\\[^{}]*\}", re.I)


def _seconds(h, m, s, f) -> Fraction:
    return Fraction(int(h or 0) * 3600 + int(m) * 60 + int(s)) + Fraction(int((f or "0").ljust(3, "0")), 1000)


def read_subtitles(text: str) -> list[Cue]:
    """Cues from SRT or VTT text, in time order. Styling is taken out, broken cues are passed over."""
    vtt = text.lstrip("\ufeff \r\n\t").startswith("WEBVTT")
    lines = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[Cue] = []
    i = 0
    while i < len(lines):
        m = _ARROW.match(lines[i])
        i += 1
        if not m:
            continue
        g = m.groups()
        t0, t1 = _seconds(*g[0:4]), _seconds(*g[4:8])
        body = []
        while i < len(lines) and not _ARROW.match(lines[i]):
            if not lines[i].strip():
                # Some files have blank lines inside a cue. It ends where a number or a new cue follows.
                j = i + 1
                while j < len(lines) and not lines[j].strip():
                    j += 1
                if vtt or j >= len(lines) or _ARROW.match(lines[j]) or (lines[j].strip().isdigit() and j + 1 < len(lines) and _ARROW.match(lines[j + 1])):
                    break
            body.append(lines[i])
            i += 1
        else:
            # The next cue came with no blank line: its number is not our text.
            if i < len(lines) and body and body[-1].strip().isdigit():
                body.pop()
        words = _TAGS.sub("", "\n".join(body))
        words = html.unescape(words) if vtt else words.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
        words = "\n".join(x.strip().replace("\u200e", "") for x in words.split("\n")).strip()
        if t1 > t0 and words:
            out.append(Cue(t0, t1, words))
    out.sort(key=lambda c: (c.start, c.end))
    return out


def read_subtitle_file(path: str | Path) -> list[Cue]:
    try:
        data = Path(path).read_bytes()
    except OSError as e:
        raise InterchangeError(f"{Path(path).name} could not be read: {e.strerror or e}.") from e
    cues = read_subtitles(decode_text(data))
    if not cues:
        raise InterchangeError(f"No subtitles were found in {Path(path).name}.")
    return cues


def cues_to_tracks(cues: list[Cue], fps: Fraction, name: str = "", offset: int = 0) -> list[Track]:
    """Subtitle tracks for the cues. Those shown at the same time go on a second track, and so on."""
    rows: list[list[Clip]] = []
    for c in sorted(cues, key=lambda c: c.start):
        a = seconds_to_frames(c.start + Fraction(1, 2) / fps, fps) + offset
        b = max(a + 1, seconds_to_frames(c.end + Fraction(1, 2) / fps, fps) + offset)
        if a < 0:
            continue
        clip = Clip(new_id(), "subtitle", c.text.split("\n")[0][:40], a, b - a, text=c.text)
        row = next((r for r in rows if r[-1].end <= a), None)
        if row is None:
            # Two cues that only meet by rounding share a frame: the first gives it up.
            row = next((r for r in rows if r[-1].end == a + 1 and r[-1].duration > 1), None)
            if row:
                row[-1] = replace(row[-1], duration=row[-1].duration - 1)
        if row is None:
            rows.append(row := [])
        row.append(clip)
    return [Track(new_id(), "subtitle", (name or "S") + (f" {i + 1}" if name and i else "" if name else str(i + 1)), tuple(r)) for i, r in enumerate(rows)]


def add_subtitles(tl: Timeline, cues: list[Cue], name: str = "", offset: int = 0) -> Timeline:
    """Add the cues to a timeline on subtitle tracks of their own."""
    tracks = cues_to_tracks(cues, tl.fps, name, offset)
    if not tracks:
        return tl
    n = sum(1 for t in tl.tracks if t.kind == "subtitle")
    if not name:
        tracks = [replace(t, name=f"S{n + i + 1}") for i, t in enumerate(tracks)]
    return replace(tl, tracks=tl.tracks + tuple(tracks))


def cues_from_track(tl: Timeline, track: Track | str | None = None, in_range: bool = False) -> list[Cue]:
    """Cues of one subtitle track, or with None of all that are switched on. ``in_range`` starts the
    clock at the in point, for an export of only that part."""
    if isinstance(track, str):
        track = tl.track(track)
    tracks = [track] if track else [t for t in tl.tracks if t.kind == "subtitle" and not t.muted]
    f0 = tl.in_point or 0 if in_range else 0
    f1 = tl.out_point if in_range and tl.out_point is not None else None
    out = []
    for t in tracks:
        for c in t.clips:
            a, b = max(c.start, f0), c.end if f1 is None else min(c.end, f1)
            if c.enabled and c.text.strip() and b > a:
                out.append(Cue(Fraction(a - f0) / tl.fps, Fraction(b - f0) / tl.fps, c.text))
    return sorted(out, key=lambda c: (c.start, c.end))


def _lines(text: str) -> str:
    """No blank lines, which would end the cue."""
    return "\n".join(x.rstrip() for x in text.replace("\r", "").split("\n") if x.strip()).replace("-->", "\u2192")


def write_srt(cues: list[Cue]) -> str:
    return "".join(f"{i}\n{_clock(c.start, ',')} --> {_clock(c.end, ',')}\n{_lines(c.text)}\n\n" for i, c in enumerate(cues, 1))


def write_vtt(cues: list[Cue]) -> str:
    body = "".join(f"{_clock(c.start, '.')} --> {_clock(c.end, '.')}\n{html.escape(_lines(c.text), quote=False)}\n\n" for c in cues)
    return "WEBVTT\n\n" + body


def _clock(t: Fraction, mark: str) -> str:
    return format_clock(Fraction(ceil(t * 1000 - Fraction(1, 2)), 1000), mark)
