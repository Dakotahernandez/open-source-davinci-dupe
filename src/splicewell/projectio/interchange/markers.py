"""Markers as a spreadsheet, and as chapters for a video description."""

from __future__ import annotations

import csv
import io

from ...model.timecode import format_tc, parse_tc
from ...model.types import Marker, Timeline

COLUMNS = ("Name", "Timecode", "End timecode", "Seconds", "Color", "Note")


def _start(tl: Timeline) -> int:
    try:
        return parse_tc(tl.start_timecode, tl.fps, tl.drop_frame)
    except ValueError:
        return 0


def _cell(s: str) -> str:
    """Text a spreadsheet will not take for a formula."""
    return "'" + s if s[:1] in ("=", "+", "-", "@", "\t", "\r") else s


def markers_to_csv(tl: Timeline) -> str:
    t0 = _start(tl)
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\r\n")
    w.writerow(COLUMNS)
    for m in tl.markers:
        tc = lambda f: format_tc(f + t0, tl.fps, tl.drop_frame)  # noqa: E731
        w.writerow((_cell(m.name), tc(m.frame), tc(m.frame + m.duration) if m.duration else "", f"{float(m.frame / tl.fps):.3f}",
                    m.color, _cell(m.note)))
    return out.getvalue()


def markers_from_csv(text: str, tl: Timeline) -> tuple[Marker, ...]:
    """Markers from a sheet written by ``markers_to_csv``, or any with Name and Timecode columns."""
    t0 = _start(tl)
    out = []
    for row in csv.DictReader(io.StringIO(text.lstrip("\ufeff"))):
        r = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items() if not isinstance(v, list)}
        try:
            f = parse_tc(r.get("timecode") or r.get("start") or "", tl.fps, tl.drop_frame) - t0
            end = parse_tc(r["end timecode"], tl.fps, tl.drop_frame) - t0 if r.get("end timecode") else f
        except ValueError:
            continue
        strip = lambda s: s[1:] if s[:1] == "'" and s[1:2] in ("=", "+", "-", "@") else s  # noqa: E731
        if f >= 0:
            out.append(Marker(f, strip(r.get("name", "")), strip(r.get("note", "")), r.get("color") or "teal", max(0, end - f)))
    return tuple(sorted(out, key=lambda m: m.frame))


def _clock(seconds: int, hours: bool) -> str:
    m, s = divmod(seconds, 60)
    return f"{m // 60}:{m % 60:02d}:{s:02d}" if hours else f"{m}:{s:02d}"


def _chapters(tl: Timeline, color: str | None, intro: str) -> list[tuple[int, str]]:
    marks = [m for m in tl.markers if color is None or m.color == color]
    # Round up, or a chapter would begin on the last frames of the one before.
    out: list[tuple[int, str]] = []
    for i, m in enumerate(marks, 1):
        s = -int(-m.frame // tl.fps)
        name = " ".join((m.name or m.note).split()) or f"Chapter {i}"
        if out and out[-1][0] == s:
            continue
        out.append((s, name))
    if out and out[0][0] != 0:
        out.insert(0, (0, intro))
    return out


def chapters_text(tl: Timeline, color: str | None = None, intro: str = "Intro") -> str:
    """One line for each marker, such as ``2:05 Second harbour``, ready for a YouTube description.

    The list has to begin at 0:00, so a line called ``intro`` is added when no marker is there.
    ``color`` limits it to markers of one color.
    """
    ch = _chapters(tl, color, intro)
    long = any(s >= 3600 for s, _ in ch)
    return "\n".join(f"{_clock(s, long)} {n}" for s, n in ch)


def chapter_problems(tl: Timeline, color: str | None = None) -> list[str]:
    """Why YouTube would not show these as chapters. It asks for three or more, each at least 10 seconds."""
    ch = _chapters(tl, color, "Intro")
    out = []
    if len(ch) < 3:
        out.append(f"YouTube shows chapters from three on, and there {'is' if len(ch) == 1 else 'are'} {len(ch)}.")
    ends = [s for s, _ in ch[1:]] + [int(tl.duration / tl.fps)]
    for (s, n), e in zip(ch, ends, strict=False):
        if e - s < 10:
            out.append(f"\u201c{n}\u201d is shorter than 10 seconds.")
    return out
