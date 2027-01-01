"""CMX3600 edit decision lists.

An EDL has one video track, up to four sound tracks here, cuts, dissolves and speeds. A line starting
with ``* SPLICEWELL:`` notes the exact frame rate and start, which the format has no place for.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path

from ...model.timecode import COMMON_RATES, can_drop, format_tc, nominal, parse_tc
from ...model.types import (
    AudioInfo,
    Clip,
    Marker,
    Project,
    Timeline,
    Track,
    Transition,
    new_id,
    source_time,
)
from .common import (
    DISSOLVE,
    Imported,
    InterchangeError,
    MediaBook,
    Warnings,
    constant_speed,
    decode_text,
    flat,
    one_line,
    start_frames,
)

LOC_COLORS = {"coral": "RED", "rose": "MAGENTA", "plum": "MAGENTA", "blue": "BLUE", "teal": "CYAN", "moss": "GREEN", "amber": "YELLOW",
              "sand": "WHITE"}
FROM_LOC = {"red": "coral", "green": "moss", "blue": "blue", "cyan": "teal", "yellow": "amber", "magenta": "plum", "white": "sand"}


def _reels(project: Project, tl: Timeline) -> dict[str, str]:
    """A name of up to eight letters and digits for each file, all different."""
    out: dict[str, str] = {}
    used = {"AX", "BL"}
    for t in tl.tracks:
        for c in t.clips:
            m = project.media_item(c.media_id)
            if m is None or m.id in out:
                continue
            base = re.sub(r"[^A-Z0-9_]", "", Path(m.name or m.path).stem.upper())[:8] or "REEL"
            name, n = base, 1
            while name in used:
                n += 1
                name = base[: 8 - len(str(n))] + str(n)
            used.add(name)
            out[m.id] = name
    return out


@dataclass(slots=True)
class _Event:
    rec: int
    order: int
    lines: list[str] = field(default_factory=list)  # the part after the event number
    notes: list[str] = field(default_factory=list)


def write(project: Project, tl: Timeline, video_track: str = "", sound: bool = True) -> tuple[str, list[str]]:
    """EDL text and warnings. ``video_track`` picks the track, else the lowest one with clips."""
    warn = Warnings()
    tl = flat(project, tl, warn)
    drop = tl.drop_frame and can_drop(tl.fps)
    t0 = parse_tc(tl.start_timecode, tl.fps, drop)
    videos = [t for t in tl.video_tracks() if t.clips]
    video = tl.track(video_track) or (videos[0] if videos else None)
    if len(videos) > 1:
        warn.add(f"An EDL holds one video track. Only {video.name} was written.")
    tracks = [(video, "V", 0)] if video else []
    if sound:
        heard = [t for t in tl.audio_tracks() if t.clips]
        tracks += [(t, "A" if i == 0 else f"A{i + 1}", i + 1) for i, t in enumerate(heard[:4])]
        if len(heard) > 4:
            warn.add("Only the first four sound tracks were written.")
    reels = _reels(project, tl)
    events: list[_Event] = []
    for t, channel, order in tracks:
        events += _track_events(project, tl, t, channel, order, reels, t0, drop, warn)
    events.sort(key=lambda e: (e.rec, e.order))
    out = [f"TITLE: {one_line(tl.name, 70)}", f"FCM: {'DROP FRAME' if drop else 'NON-DROP FRAME'}",
           f"* SPLICEWELL: RATE {tl.fps.numerator}/{tl.fps.denominator} START {format_tc(t0, tl.fps, drop)}", ""]
    for n, e in enumerate(events, 1):
        out += [f"{n:03d}  {x}" if x[:3] != "M2 " else x for x in e.lines] + e.notes + [""]
    for m in tl.markers:
        out.append(f"* LOC: {format_tc(m.frame + t0, tl.fps, drop)} {LOC_COLORS.get(m.color, 'CYAN'):<7} {one_line(m.name or m.note)}")
    return "\n".join(out).rstrip() + "\n", list(warn)


def _track_events(project, tl: Timeline, t: Track, channel: str, order: int, reels, t0: int, drop: bool, warn: Warnings) -> list[_Event]:
    fps = tl.fps
    into = {x.clip_b: x for x in t.transitions if x.clip_b}
    out_of = {x.clip_a: x for x in t.transitions if x.clip_a}
    clips = {c.id: c for c in t.clips}
    rec = lambda f: format_tc(f + t0, fps, drop)  # noqa: E731
    events = []

    def source(c: Clip, frame: int) -> int:
        """Source timecode, as a frame count, at a timeline frame."""
        if c.kind != "media":
            return frame - c.start
        return start_frames(project.media_item(c.media_id), fps, drop) + round(source_time(c, frame - c.start, fps) * fps)

    def span(c: Clip, a: int, b: int, how: str) -> str:
        v = constant_speed(c, fps, warn) if c.kind == "media" else Fraction(1)
        s0 = source(c, a)
        n = max(round((b - a) * abs(v)), 1 if b > a and v else 0)
        if v < 0:  # an EDL gives the low end first and says so with a negative speed
            s0 = max(0, s0 + 1 - n) if b > a else s0
        elif v == 0:
            n = 1 if b > a else 0
        return line(reels.get(c.media_id, "AX"), how, s0, s0 + n, a, b)

    def line(reel: str, how: str, s0: int, s1: int, a: int, b: int) -> str:
        return f"{reel:<8} {channel:<5} {how:<8} {format_tc(s0, fps, drop)} {format_tc(s1, fps, drop)} {rec(a)} {rec(b)}"

    def notes(c: Clip, kind: str = "FROM") -> list[str]:
        m = project.media_item(c.media_id) if c.kind == "media" else None
        if m is None and c.kind not in ("media", "adjustment"):
            warn.add("Titles and generators are written as placeholders.")
        got = [f"* {kind} CLIP NAME: {one_line(c.name if m is None else m.name)}"]
        return got + ([f"* SOURCE FILE: {m.path}"] if m and m.path and "\n" not in m.path else [])

    def speed_line(c: Clip, a: int) -> list[str]:
        v = constant_speed(c, fps, warn) if c.kind == "media" else Fraction(1)
        if v == 1:
            return []
        return [f"M2   {reels.get(c.media_id, 'AX'):<8} {float(v * nominal(fps)):+08.3f}".replace("+", " ") + f"      {format_tc(source(c, a), fps, drop)}"]

    for c in t.clips:
        if c.kind == "adjustment":
            warn.add("Adjustment clips are left out.")
            continue
        if not c.enabled:
            warn.add("Switched-off clips are left out.")
            continue
        x, y = into.get(c.id), out_of.get(c.id)
        a, b = x.start if x else c.start, y.start if y else c.end
        if x is None and c.fade_in and channel == "V":
            x = Transition("", DISSOLVE, "", c.id, c.start, c.fade_in)
        fade = Transition("", DISSOLVE, c.id, "", c.end - c.fade_out, c.fade_out) if y is None and c.fade_out and channel == "V" else None
        if fade:
            b = fade.start
        if x:
            if x.type != DISSOLVE:
                warn.add("Every transition is written as a dissolve.")
            before = clips.get(x.clip_a)
            how = f"D    {x.duration:03d}"
            first = span(before, a, a, "C") if before else line("BL", "C", 0, 0, a, a)
            e = _Event(a, order, [first, span(c, a, max(b, a), how), *speed_line(c, a)],
                       (notes(before) if before else []) + notes(c, "TO"))
            events.append(e)
        elif b > a:
            events.append(_Event(a, order, [span(c, a, b, "C"), *speed_line(c, a)], notes(c)))
        end = y if y and not y.clip_b else fade
        if end:
            events.append(_Event(end.start, order, [span(c, end.start, end.start, "C"),
                                                    line("BL", f"D    {end.duration:03d}", 0, end.duration, end.start, end.end)], notes(c)))
    return events


# ---------------------------------------------------------------- reading

_TC = r"(\d\d?[:;.]\d\d[:;.]\d\d[:;.,]\d\d\d?)"
_EVENT = re.compile(rf"^\s*(\d+)\s+(\S+)\s+(\S+)\s+(C|D|W\d*|K\S*)\s+(?:(\d+)\s+)?{_TC}\s+{_TC}\s+{_TC}\s+{_TC}", re.I)
_SPEED = re.compile(rf"^\s*M2\s+(\S+)\s+([+-]?[\d.]+)\s*(?:{_TC})?", re.I)
_CHANNEL = re.compile(r"A(\d*)", re.I)


@dataclass(slots=True)
class _Line:
    n: int
    reel: str
    channels: tuple[str, ...]
    how: str
    length: int
    s0: int
    s1: int
    r0: int
    r1: int
    name: str = ""
    path: str = ""
    speed: Fraction | None = None


def _channels(text: str) -> tuple[str, ...]:
    text = text.upper()
    if text == "B":
        return "V", "A1"
    if text == "NONE":
        return ()
    if text.startswith("AA"):
        text = "A1/A2" + text[2:]
    out = ["V"] if "V" in text else []
    return (*out, *(f"A{n or 1}" for n in _CHANNEL.findall(text)))


def read(data: bytes, path: Path | None = None, fps=None, like=None) -> Imported:
    text = decode_text(data)
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    warn = Warnings()
    note = re.search(rf"^\* SPLICEWELL: RATE (\d+)/(\d+) START {_TC}", text, re.M)
    found = [m for x in lines if (m := _EVENT.match(x))]
    if not found:
        raise InterchangeError(f"No edits were found in {path.name if path else 'the EDL'}. It has to be a CMX3600 list.")
    drop = any(re.match(r"\s*FCM:\s*DROP", x, re.I) for x in lines) or any(";" in m.group(8) for m in found)
    if fps is not None:
        fps = Fraction(fps)
    elif note and int(note.group(2)):
        fps = Fraction(int(note.group(1)), int(note.group(2)))
    else:
        top = max(int(re.split(r"[:;.,]", m.group(k))[-1]) for m in found for k in range(6, 10))
        fps = Fraction(like) if like is not None and nominal(like) > top and (can_drop(like) or not drop) else _guess(top, drop)
        warn.add(f"The EDL does not say its frame rate. It was read at {float(fps):.2f}.".replace(".00.", "."))
    drop = drop and can_drop(fps)

    def tc(s: str) -> int:
        try:
            return parse_tc(re.sub(r"[;.,]", ":", s), fps, drop)
        except ValueError as e:
            raise InterchangeError(f"The EDL has timecode {s}, which does not exist at {float(fps):.3f} frames a second.") from e

    events: list[_Line] = []
    markers, title = [], path.stem if path else "EDL"
    current: list[_Line] = []
    for x in lines:
        if m := _EVENT.match(x):
            n, reel, ch, how, length = int(m.group(1)), m.group(2), _channels(m.group(3)), m.group(4).upper(), int(m.group(5) or 0)
            e = _Line(n, reel, ch, how, length, *(tc(m.group(k)) for k in range(6, 10)))
            if not (current and current[-1].n == n and how != "C"):
                current = []
            current.append(e)
            events.append(e)
        elif m := _SPEED.match(x):
            for e in events[-2:]:
                if e.reel == m.group(1) and e in current:
                    e.speed = (Fraction(m.group(2)) / nominal(fps)).limit_denominator(1000)
        elif m := re.match(r"\s*TITLE:\s*(.*\S)", x, re.I):
            title = m.group(1)
        elif m := re.match(r"\s*\*\s*(FROM|TO) CLIP NAME:\s*(.*\S)", x, re.I):
            if current:
                current[-1 if m.group(1).upper() == "TO" else 0].name = m.group(2)
        elif m := re.match(r"\s*\*\s*SOURCE FILE:\s*(.*\S)", x, re.I):
            if current:
                _last = next((e for e in reversed(current) if e.name and not e.path), current[-1])
                _last.path = m.group(1)
        elif m := re.match(rf"\s*\*\s*LOC:\s*{_TC}\s+(\S+)\s*(.*)", x, re.I):
            markers.append((tc(m.group(1)), m.group(2).lower(), m.group(3).strip()))
    start = tc(note.group(3)) if note else min(e.r0 for e in events) // (3600 * nominal(fps)) * 3600 * nominal(fps)
    if drop and not note:
        start = tc(f"{int(re.split('[:;]', format_tc(min(e.r0 for e in events), fps, True))[0]):02d}:00:00:00")
    return _build(events, markers, title, start, fps, drop, warn)


def _guess(top: int, drop: bool) -> Fraction:
    if drop:
        return Fraction(60000 if top >= 30 else 30000, 1001)
    return next(r for _, r in COMMON_RATES if r.denominator == 1 and r > top)


def _build(events: list[_Line], markers, title: str, start: int, fps: Fraction, drop: bool, warn: Warnings) -> Imported:
    book = MediaBook()
    names: dict[str, tuple[str, str]] = {}
    for e in events:  # a reel named once is known everywhere
        if e.name or e.path:
            names.setdefault(e.reel, (e.name, e.path))
    clips: dict[str, list[Clip]] = {}
    trans: dict[str, list[Transition]] = {}
    for e in sorted(events, key=lambda e: e.r0):  # some lists are in the order of the tapes
        for ch in e.channels:
            row = clips.setdefault(ch, [])
            r0, r1 = e.r0 - start, e.r1 - start
            if r0 < 0:
                warn.add("Edits before the start of the timeline were left out.")
                continue
            black = e.reel.upper() in ("BL", "BLK", "BLACK")
            if black:
                if e.how != "C" and e.length and row and row[-1].end == r0:  # to black: the clip keeps playing under it
                    row[-1] = replace(row[-1], duration=row[-1].duration + e.length)
                    trans.setdefault(ch, []).append(Transition(new_id(), DISSOLVE, row[-1].id, "", r0, e.length))
                continue
            if r1 <= r0:
                continue
            name, path = (e.name, e.path) if e.name or e.path else names.get(e.reel, ("", ""))
            item = book.get(name or e.reel, path, Fraction(0), None, None)
            if ch != "V":
                item = book.get(name or e.reel, path, audio=AudioInfo(48000, 2))
            v = e.speed if e.speed is not None else Fraction(1)
            if e.speed is None and e.s1 > e.s0 and abs((e.s1 - e.s0) - (r1 - r0)) > 1:
                v = Fraction(e.s1 - e.s0, r1 - r0)  # no speed line, but the lengths tell
            s0 = e.s1 - 1 if v < 0 else e.s0
            c = Clip(new_id(), "media", name or e.reel, r0, r1 - r0, media_id=item.id, source_in=Fraction(s0) / fps, speed=float(v))
            if row and row[-1].end > c.start:
                row[-1] = replace(row[-1], duration=max(1, c.start - row[-1].start))
                warn.add("Overlapping edits were trimmed.")
            if e.how != "C" and e.length:
                if e.how != "D":
                    warn.add("Wipes were read as dissolves.")
                c = _dissolve(row, c, r0, min(e.length, c.duration), fps, trans.setdefault(ch, []))
            row.append(c)
    tracks = [Track(new_id(), "video", "V1", tuple(clips.get("V", ())), tuple(trans.get("V", ())))]
    for i, ch in enumerate(sorted((k for k in clips if k != "V"), key=lambda k: int(k[1:])), 1):
        tracks.append(Track(new_id(), "audio", f"A{i}", tuple(clips[ch]), tuple(trans.get(ch, ()))))
    if len(tracks) == 1:
        tracks.append(Track(new_id(), "audio", "A1"))
    # Picture and sound of the same moment of a file belong together.
    same: dict[tuple, list[str]] = {}
    for t in tracks:
        for c in t.clips:
            same.setdefault((c.media_id, c.start, c.end, c.source_in, c.speed), []).append(c.id)
    links = {i: link for ids in same.values() if len(ids) > 1 and (link := new_id()) for i in ids}
    tracks = [replace(t, clips=tuple(replace(c, link_id=links.get(c.id, "")) for c in t.clips)) for t in tracks]
    marks = tuple(sorted((Marker(f - start, n, color=FROM_LOC.get(k, "teal")) for f, k, n in markers if f >= start), key=lambda m: m.frame))
    media = tuple(replace(m, video=None, audio=m.audio, meta={"absolute_timecode": True}) for m in book.items.values())
    tl = Timeline(new_id(), title, fps=fps, tracks=tuple(tracks), markers=marks, start_timecode=format_tc(start, fps, drop), drop_frame=drop)
    return Imported((tl,), media, tuple(warn))


def _dissolve(row: list[Clip], c: Clip, r0: int, n: int, fps: Fraction, trans: list[Transition]) -> Clip:
    """The list says where a dissolve starts. The cut goes in its middle, which plays the same."""
    if row and row[-1].end == r0:
        cut = min(n // 2, c.duration - 1)
        row[-1] = replace(row[-1], duration=row[-1].duration + cut)
        c = replace(c, source_in=source_time(c, cut, fps), start=c.start + cut, duration=c.duration - cut)
        trans.append(Transition(new_id(), DISSOLVE, row[-1].id, c.id, r0, n))
    else:
        trans.append(Transition(new_id(), DISSOLVE, "", c.id, r0, n))
    return c
