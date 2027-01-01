"""What the interchange formats share."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

from ...model import ops
from ...model.ops_core import Work, clamp_fades, trim_head
from ...model.params import Animated, evaluate
from ...model.timecode import nominal, parse_tc
from ...model.types import (
    AudioInfo,
    Clip,
    EffectInstance,
    MediaItem,
    Project,
    Timeline,
    VideoInfo,
    new_id,
)

DISSOLVE = "transition.dissolve"
TITLE = "title.text"


class InterchangeError(ValueError):
    """The file cannot be read or written. The message is fit to show."""


@dataclass(frozen=True, slots=True)
class Imported:
    timelines: tuple[Timeline, ...] = ()
    media: tuple[MediaItem, ...] = ()
    warnings: tuple[str, ...] = ()


class Warnings(list):
    """Each warning once, in the order they came up."""

    def add(self, text: str) -> None:
        if text not in self:
            self.append(text)


# ---------------------------------------------------------------- media


def path_to_url(path: str) -> str:
    p = path.replace("\\", "/")
    if len(p) > 1 and p[1] == ":":
        p = "/" + p
    return "file://" + quote(p, safe="/:") if p.startswith("/") else quote(p, safe="/:")


def url_to_path(url: str, base: Path | None = None) -> str:
    """A local path from a file URL, a plain path, or one relative to the timeline file."""
    if not url:
        return ""
    u = urlparse(url)
    if u.scheme and len(u.scheme) > 1:
        if u.scheme != "file":
            return ""
        p = unquote(u.path)
        if u.netloc and u.netloc.lower() != "localhost":
            p = f"//{u.netloc}{p}"
    else:
        p = unquote(url) if "%" in url else url
    if len(p) > 2 and p[0] == "/" and p[2] == ":":
        p = p[1:]
    if base is not None and p and not (p.startswith(("/", "\\")) or p[1:2] == ":"):
        p = os.path.normpath(os.path.join(base.parent, p))
    return p


class MediaBook:
    """Collects the media a file names. The same file gives the same item."""

    def __init__(self) -> None:
        self.items: dict[str, MediaItem] = {}

    def get(self, name: str, path: str = "", duration: Fraction = Fraction(0), video: VideoInfo | None = None,
            audio: AudioInfo | None = None, start_timecode: str = "00:00:00:00", kind: str = "") -> MediaItem:
        key = path or name
        m = self.items.get(key)
        if m is None:
            kind = kind or ("video" if video or not audio else "audio")
            m = MediaItem(new_id(), name or Path(path).name or "Untitled", path, kind, duration, video, audio, start_timecode=start_timecode)
        else:  # seen again, maybe for its sound this time
            m = replace(m, duration=max(m.duration, duration), video=m.video or video, audio=m.audio or audio)
            if m.video and m.kind == "audio":
                m = replace(m, kind="video")
        self.items[key] = m
        return m


def start_seconds(item: MediaItem | None, fps: Fraction) -> Fraction:
    """A file's own start timecode, in seconds of real time at its rate."""
    if item is None:
        return Fraction(0)
    rate = item.video.fps if item.video and item.video.fps else fps
    try:
        return Fraction(parse_tc(item.start_timecode, rate, ";" in item.start_timecode)) / rate
    except ValueError:
        return Fraction(0)


def start_frames(item: MediaItem | None, fps: Fraction, drop: bool) -> int:
    """The same as a frame count whose label at ``fps`` reads like the file's."""
    if item is None:
        return 0
    rate = item.video.fps if item.video and item.video.fps else fps
    text = item.start_timecode.replace(";", ":").replace(".", ":")
    head, _, ff = text.rpartition(":")
    try:
        ff = min(int(ff) * nominal(fps) // nominal(rate), nominal(fps) - 1)
        return parse_tc(f"{head}:{ff:02d}", fps, drop)
    except ValueError:
        return 0


def merge(project: Project, got: Imported, probe: Callable[[str], MediaItem] | None = None) -> Project:
    """Add imported timelines and media to a project.

    Media that the project has already, by path or else by a file name that only one item has, is used
    as it is. Files that exist but are new are opened with ``probe`` (``media.probe.probe``), so call
    this from a worker thread when you pass it. The rest is added offline, to be relinked.
    """
    by_path = {os.path.normcase(m.path): m for m in project.media if m.path}
    names: dict[str, list[MediaItem]] = {}
    for m in project.media:
        for n in {m.name.lower(), Path(m.path).name.lower(), Path(m.path).stem.lower()} - {""}:
            names.setdefault(n, []).append(m)
    swap: dict[str, MediaItem] = {}
    new = []
    for m in got.media:
        old = by_path.get(os.path.normcase(m.path)) if m.path else None
        if old is None:
            same = names.get(Path(m.path).name.lower() if m.path else m.name.lower(), [])
            old = same[0] if len(same) == 1 and not (m.path and os.path.exists(m.path)) else None
        if old is None and probe is not None and m.path and os.path.exists(m.path):
            try:
                old = probe(m.path)
                new.append(old)
            except Exception:  # an unreadable file stays in as offline media
                old = None
        if old is None:
            new.append(m)
        else:
            swap[m.id] = old
    have = {t.id for t in project.timelines}
    ids = {t.id: new_id() for t in got.timelines if t.id in have}

    def fix(c: Clip, fps: Fraction, drop: bool) -> Clip:
        if c.timeline_id in ids:
            c = replace(c, timeline_id=ids[c.timeline_id])
        if c.media_id in swap:
            old, was = swap[c.media_id], next(m for m in got.media if m.id == c.media_id)
            src = c.source_in
            if was.meta.get("absolute_timecode"):  # the file gave source timecode, not time into the file
                src = max(Fraction(0), src - start_frames(old, fps, drop) / fps)
            c = replace(c, media_id=old.id, source_in=src)
        return c

    out = tuple(replace(t, id=ids.get(t.id, t.id), tracks=tuple(replace(k, clips=tuple(fix(c, t.fps, t.drop_frame) for c in k.clips)) for k in t.tracks))
                for t in got.timelines)
    return replace(project, media=project.media + tuple(new), timelines=project.timelines + out)


# ---------------------------------------------------------------- timelines


def flat(project: Project, tl: Timeline, warn: Warnings) -> Timeline:
    """Compound and multicam clips replaced by what is in them."""
    for _ in range(1000):
        c = next((c for t in tl.tracks for c in t.clips if c.kind == "compound" and project.timeline(c.timeline_id)
                  and not isinstance(c.speed, Animated) and c.speed > 0), None)
        if c is None:
            break
        open_tl = replace(tl, tracks=tuple(replace(t, locked=False) for t in tl.tracks))
        done = ops.decompose(project.with_timeline(open_tl), tl.id, c.id).timeline(tl.id)
        if done is open_tl:
            break
        if c.effects or c.grade.nodes or c.opacity != 1.0 or c.transform != Clip("", "", "", 0, 1).transform:
            warn.add("Effects set on a compound clip as a whole are left out.")
        tl = done
    if any(c.kind == "compound" for t in tl.tracks for c in t.clips):
        warn.add("Compound clips that play backwards or with a speed ramp are left out.")
        tl = replace(tl, tracks=tuple(replace(t, clips=tuple(c for c in t.clips if c.kind != "compound"),
                                              transitions=tuple(x for x in t.transitions if not _names(x, t))) for t in tl.tracks))
    return tl


def _names(x, track) -> bool:
    return any(c.kind == "compound" and c.id in (x.clip_a, x.clip_b) for c in track.clips)


def still_value(p, frame: float, what: str, warn: Warnings) -> float:
    """A plain number for a format that holds no keyframes here."""
    if isinstance(p, Animated):
        warn.add(f"Keyframes on {what} are written as one value.")
    return float(evaluate(p, frame))


def constant_speed(c: Clip, fps: Fraction, warn: Warnings) -> Fraction:
    """The clip's speed; for a ramp the average, which ends on the right frame."""
    if not isinstance(c.speed, Animated):
        return Fraction(c.speed).limit_denominator(100000)
    warn.add("Speed ramps are written as one average speed.")
    return ((ops.source_time(c, c.duration, fps) - c.source_in) * fps / c.duration).limit_denominator(100000)


def title_text(c: Clip) -> str:
    g = c.generator
    if g is None:
        return c.text or c.name
    lines = [v for k in ("text", "title", "line1", "name", "heading", "line2", "subtitle", "role", "body")
             if isinstance(v := g.params.get(k), str) and v]
    return "\n".join(dict.fromkeys(lines)) or c.name


def title_clip(name: str, text: str, start: int, duration: int) -> Clip:
    return Clip(new_id(), "title", name or text.split("\n")[0][:40] or "Title", start, duration,
                generator=EffectInstance(TITLE, {"text": text}))


def decode_text(data: bytes) -> str:
    """Text from a file of unknown encoding: UTF with or without a mark, else Western."""
    for mark, enc in ((b"\xef\xbb\xbf", "utf-8-sig"), (b"\xff\xfe", "utf-16"), (b"\xfe\xff", "utf-16")):
        if data.startswith(mark):
            return data.decode(enc, "replace")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1252", "replace")


def one_line(text: str, limit: int = 200) -> str:
    return " ".join(str(text).split())[:limit]


def tidy(tl: Timeline) -> Timeline:
    """Clips in order, whole and with no overlaps, whatever the file said."""
    tracks = []
    for t in tl.tracks:
        clips, end = [], 0
        for c in sorted(t.clips, key=lambda c: c.start):
            if c.start < end:
                c = trim_head(c, end - c.start, tl.fps) if c.end > end else None
            if c is not None and c.duration > 0:
                clips.append(clamp_fades(c))
                end = c.end
        tracks.append(t if len(clips) == len(t.clips) and all(a is b for a, b in zip(clips, t.clips, strict=True)) else replace(t, clips=tuple(clips)))
    return Work(replace(tl, tracks=tuple(tracks))).done()
