"""What the library lists: bins, clips and timelines as rows, filtered, sorted and put in words."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Set
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from functools import lru_cache

from ...model.types import Bin, MediaItem, Project, Timeline
from . import edits

ALL, TIMELINES, ROOT = "*", "#", ""  # places in the bin list that are not bins
KINDS = {"video": "Video", "audio": "Sound", "image": "Still", "sequence": "Image sequence", "timeline": "Timeline"}
CODECS = {"h264": "H.264", "hevc": "H.265", "prores": "ProRes", "dnxhd": "DNxHR", "mjpeg": "JPEG", "vp9": "VP9", "vp8": "VP8",
          "libvpx-vp9": "VP9", "libdav1d": "AV1", "av1": "AV1", "mpeg4": "MPEG-4", "mpeg2video": "MPEG-2", "aac": "AAC", "mp3": "MP3",
          "mp3float": "MP3", "flac": "FLAC", "opus": "Opus", "libopus": "Opus", "vorbis": "Vorbis", "ac3": "AC-3", "png": "PNG",
          "webp": "WebP", "tiff": "TIFF", "exr": "OpenEXR", "gif": "GIF", "ffv1": "FFV1", "bmp": "BMP"}


@dataclass(frozen=True, slots=True)
class Row:
    kind: str  # "bin" | "timeline" | "media"
    id: str
    obj: Bin | Timeline | MediaItem
    uses: int = 0
    missing: bool = False
    count: int = 0  # things in a bin

    @property
    def name(self) -> str:
        return self.obj.name


@dataclass(frozen=True, slots=True)
class Filter:
    text: str = ""
    kinds: frozenset[str] = frozenset()  # empty is all of them
    rating: int = 0
    tags: frozenset[str] = frozenset()
    used: bool | None = None
    missing: bool = False

    @property
    def count(self) -> int:
        """How many filters are on, not counting the search text."""
        return bool(self.kinds) + bool(self.rating) + bool(self.tags) + (self.used is not None) + self.missing

    @property
    def active(self) -> bool:
        return bool(self.text.strip()) or self.count > 0

    def cleared(self) -> Filter:
        return Filter()


@dataclass(frozen=True, slots=True)
class Order:
    key: str = "name"
    down: bool = False


SORTS = {"name": "Name", "length": "Length", "date": "File date", "added": "Order added", "kind": "Kind", "rating": "Rating",
         "size": "Picture size", "uses": "Times used"}
_DIGITS = re.compile(r"(\d+)")


@lru_cache(maxsize=20000)
def natural(name: str) -> list:
    """Sorts clip 2 before clip 10."""
    return [(0, int(x), "") if x.isdigit() else (1, 0, x) for x in _DIGITS.split(name.casefold()) if x]


def length(row: Row) -> Fraction:
    if row.kind == "media":
        return row.obj.duration
    return Fraction(row.obj.duration) / row.obj.fps if row.kind == "timeline" else Fraction(0)


def _key(row: Row, key: str, added: Mapping[str, int]):
    o = row.obj
    if key == "length":
        return length(row)
    if key == "date":
        return o.file_mtime if row.kind == "media" else 0
    if key == "added":
        return added.get(row.id, 0)
    if key == "kind":
        return list(KINDS).index(o.kind) if row.kind == "media" and o.kind in KINDS else 9
    if key == "rating":
        return o.rating if row.kind == "media" else 0
    if key == "size":
        return (o.video.width * o.video.height if o.video else 0) if row.kind == "media" else o.width * o.height
    if key == "uses":
        return row.uses
    return 0


def _text(m: MediaItem) -> str:
    parts = [m.name, os.path.basename(m.path), KINDS.get(m.kind, ""), m.color_tag, *m.keywords]
    parts += [codec_name(i.codec) for i in (m.video, m.audio) if i]
    return " ".join(parts).casefold()


def matches(row: Row, f: Filter, words: list[str]) -> bool:
    o = row.obj
    if row.kind == "bin":
        return bool(words) and not f.count and all(w in o.name.casefold() for w in words)
    if row.kind == "timeline":
        ok = not f.kinds or "timeline" in f.kinds
        return ok and not f.rating and not f.tags and f.used is None and not f.missing and all(w in o.name.casefold() for w in words)
    if f.kinds and o.kind not in f.kinds or o.rating < f.rating or f.tags and o.color_tag not in f.tags:
        return False
    if f.used is not None and bool(row.uses) != f.used or f.missing and not row.missing:
        return False
    return not words or (lambda t: all(w in t for w in words))(_text(o))


def build(p: Project, place: str, f: Filter, order: Order, uses: Mapping[str, int], missing: Set[str]) -> list[Row]:
    """The rows for one place. A search or filter looks through the bins inside it too."""
    words = f.text.casefold().split()
    deep = f.active
    inside = edits.bin_tree(p, place) if deep and place not in (ALL, TIMELINES) else {place}
    rows: list[Row] = []
    if place not in (ALL, TIMELINES):
        counts: dict[str, int] = {}
        for m in p.media:
            counts[m.bin_id] = counts.get(m.bin_id, 0) + 1
        for b in p.bins:
            counts[b.parent_id] = counts.get(b.parent_id, 0) + 1
        for b in p.bins:
            if b.parent_id in inside and (not deep or matches(Row("bin", b.id, b), f, words)):
                rows.append(Row("bin", b.id, b, count=counts.get(b.id, 0)))
    if place in (ROOT, TIMELINES):
        rows += [r for tl in p.timelines if matches(r := Row("timeline", tl.id, tl), f, words)]
    if place != TIMELINES:
        for m in p.media:
            if place == ALL or m.bin_id in inside:
                r = Row("media", m.id, m, uses.get(m.id, 0), m.path in missing)
                if not deep or matches(r, f, words):
                    rows.append(r)
    added = {x.id: i for i, x in enumerate((*p.timelines, *p.media))}
    rank = {"bin": 0, "timeline": 1, "media": 2}
    # Three stable sorts: names always decide a tie, and bins and timelines stay in front.
    if order.key != "added":
        rows.sort(key=lambda r: natural(r.name), reverse=order.down and order.key == "name")
    if order.key != "name":
        rows.sort(key=lambda r: _key(r, order.key, added), reverse=order.down)
    rows.sort(key=lambda r: rank[r.kind])
    return rows


# ---- words
def short_length(seconds: Fraction) -> str:
    s = float(seconds)
    if s < 10:
        return f"{s:.1f} s"
    s = round(s)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def rate_text(fps: Fraction) -> str:
    return f"{float(fps):.3f}".rstrip("0").rstrip(".")


def bytes_text(n: int) -> str:
    size, unit = float(n), 0
    while size >= 1000 and unit < 4:
        size, unit = size / 1000, unit + 1
    return f"{size:.0f} {'bytes KB MB GB TB'.split()[unit]}" if not unit or size >= 100 else f"{size:.1f} {'bytes KB MB GB TB'.split()[unit]}"


def codec_name(codec: str) -> str:
    return "PCM" if codec.startswith("pcm_") else CODECS.get(codec, codec.upper())


def codec_text(m: MediaItem) -> str:
    info = m.video or m.audio
    return codec_name(info.codec) if info else ""


def channels_text(n: int) -> str:
    return {1: "mono", 2: "stereo", 6: "5.1", 8: "7.1"}.get(n, f"{n} channels")


def picture_text(row: Row) -> str:
    if row.kind == "timeline":
        return f"{row.obj.width} x {row.obj.height}"
    v = row.obj.video if row.kind == "media" else None
    return f"{v.width} x {v.height}" if v else ""


def date_text(m: MediaItem) -> str:
    return datetime.fromtimestamp(m.file_mtime).strftime("%Y-%m-%d %H:%M") if m.file_mtime else ""


def cell(row: Row, column: str) -> str:
    """Text for the list view."""
    o = row.obj
    if column == "name":
        return o.name
    if row.kind == "bin":
        return (f"{row.count} item{'s' * (row.count != 1)}") if column == "length" else ""
    if column == "length":
        return short_length(length(row)) if length(row) else ""
    if column == "size":
        return picture_text(row)
    if column == "rate":
        if row.kind == "timeline":
            return rate_text(o.fps)
        return rate_text(o.video.fps) if o.video and o.kind != "image" else ""
    if column == "format":
        return codec_text(o) if row.kind == "media" else "Timeline"
    if row.kind == "timeline":
        return ""
    if column == "uses":
        return str(row.uses) if row.uses else ""
    if column == "date":
        return date_text(o)
    return ""


def details(rows: list[Row]) -> str:
    """The line at the foot of the panel for what is selected."""
    if len(rows) > 1:
        total = sum((length(r) for r in rows), Fraction(0))
        return f"{len(rows)} selected" + (f", {short_length(total)} in all" if total else "")
    if not rows:
        return ""
    r = rows[0]
    if r.kind == "bin":
        return cell(r, "length")
    parts = [picture_text(r)]
    if r.kind == "timeline":
        parts += [f"{rate_text(r.obj.fps)} fps", short_length(length(r)) if r.obj.duration else "empty"]
        return "  ".join(parts)
    m = r.obj
    v = m.video
    if v:
        if m.kind != "image":
            parts.append(f"{rate_text(v.fps)} fps" + (", uneven" if m.meta.get("variable_rate") else ""))
        parts.append(codec_name(v.codec) + (f" {v.bit_depth}-bit" if v.bit_depth > 8 else ""))
        if v.transfer in ("hlg", "pq"):
            parts.append("HDR")
        if v.has_alpha:
            parts.append("transparent")
    if m.audio:
        parts.append(f"{m.audio.sample_rate / 1000:g} kHz {channels_text(m.audio.channels)}")
    if m.duration:
        parts.append(short_length(m.duration))
    if m.start_timecode != "00:00:00:00":
        parts.append(f"from {m.start_timecode}")
    if m.file_size:
        parts.append(bytes_text(m.file_size))
    return "  ".join(x for x in parts if x)


def tooltip(row: Row) -> str:
    if row.kind != "media":
        return ""
    m = row.obj
    lines = [m.name, details([row]), m.path]
    if row.missing:
        lines.append("This file is missing. It may have been moved, or its drive is not connected.")
    if n := m.meta.get("missing_frames"):
        lines.append(f"{n} numbers are missing from this sequence. The picture before each gap is held.")
    if row.uses:
        lines.append(f"Used {row.uses} time{'s' * (row.uses != 1)}")
    return "\n".join(x for x in lines if x)


