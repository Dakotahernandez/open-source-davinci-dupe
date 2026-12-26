"""Ready-made export settings, the person's own ones, and file names made from tokens."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field, fields, replace
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

from ..config import config_dir, write_atomic
from ..model.serialize import _plain, to_data
from ..model.timecode import rate_label
from ..model.types import Project, Timeline
from . import encoders as enc
from .plan import ExportSettings

log = logging.getLogger(__name__)
NOT_IN_PRESETS = ("path", "start", "end", "title")


@dataclass(frozen=True, slots=True)
class Preset:
    id: str
    name: str
    note: str
    group: str
    values: dict[str, Any] = field(default_factory=dict)  # fields of ExportSettings that differ from its defaults
    icon: str = "film"
    mine: bool = False

    def settings(self, path: str = "", **over: Any) -> ExportSettings:
        return ExportSettings(path, **{**self.values, **over})


def _online(side: int, **kw: Any) -> dict[str, Any]:
    return dict(container="mp4", video_codec="h264", audio_codec="aac", audio_bitrate=320_000, short_side=side, keyframe_seconds=2.0, **kw)


def _master(container: str, codec: str, profile: str, sound: str = "pcm24", **kw: Any) -> dict[str, Any]:
    return dict(container=container, video_codec=codec, profile=profile, audio_codec=sound, timecode=True, chapters=container != "mxf", bit_depth=10,
                chroma="422", **kw)


PRESETS: dict[str, Preset] = {p.id: p for p in (
    Preset("online-1080", "Online video 1080p", "H.264 MP4 for video sites such as YouTube and Vimeo", "Online", _online(1080)),
    Preset("online-1440", "Online video 1440p", "Video sites give this size a cleaner picture than 1080p", "Online", _online(1440)),
    Preset("online-4k", "Online video 4K", "Large and sharp, slow to upload", "Online", _online(2160)),
    Preset("vertical", "Vertical short", "1080 x 1920 for phones: Shorts, Reels and TikTok", "Online", _online(0, width=1080, height=1920, fit="fill"), "file"),
    Preset("square", "Square", "1080 x 1080 for feeds", "Online", _online(0, width=1080, height=1080, fit="fill"), "stop"),
    Preset("small", "Small file for sending", "720p H.264 for mail and chat", "Online",
           dict(container="mp4", video_codec="h264", audio_codec="aac", audio_bitrate=128_000, short_side=720, quality="draft", speed="slow"), "download"),
    Preset("modern", "Smallest at full size", "AV1 in MP4 at the timeline's size, for browsers and recent devices", "Online",
           dict(container="mp4", video_codec="av1", audio_codec="aac", bit_depth=10, quality="good"), "download"),
    Preset("master-prores", "Master, ProRes 422 HQ", "10 bit MOV to keep, grade or cut again", "Master", _master("mov", "prores", "hq"), "save"),
    Preset("master-prores-alpha", "Master with transparency", "ProRes 4444 MOV that keeps see-through areas", "Master",
           {**_master("mov", "prores", "4444"), "alpha": True, "chroma": "444"}, "layers"),
    Preset("master-dnxhr", "Master, DNxHR HQX", "10 bit MXF to keep, grade or cut again", "Master", _master("mxf", "dnxhr", "hqx"), "save"),
    Preset("master-ffv1", "Master, FFV1", "10 bit MKV that loses nothing after the render", "Master", _master("mkv", "ffv1", "", "flac"), "save"),
    Preset("web-alpha", "Web video with transparency", "VP9 WebM for overlays on web pages", "Loops and pictures",
           dict(container="webm", video_codec="vp9", audio_codec="opus", alpha=True), "layers"),
    Preset("gif", "GIF loop", "480 pixels high, 15 frames a second, no sound", "Loops and pictures",
           dict(container="gif", video_codec="gif", audio_codec="", short_side=480, fps=Fraction(15)), "loop"),
    Preset("webp", "WebP loop", "Smaller and cleaner than GIF, no sound", "Loops and pictures",
           dict(container="webp", video_codec="webp", audio_codec="", short_side=480, fps=Fraction(15)), "loop"),
    Preset("sequence", "Picture sequence", "A 16 bit PNG for each frame, with transparency", "Loops and pictures",
           dict(container="png", video_codec="png", audio_codec="", bit_depth=16, alpha=True), "image"),
    Preset("still", "Still picture", "The frame at the playhead as PNG", "Loops and pictures", dict(container="png", video_codec="png", audio_codec=""), "image"),
    Preset("podcast", "Podcast sound", "MP3 at the usual loudness for podcasts, -16 LUFS", "Sound",
           dict(container="mp3", video_codec="", audio_codec="mp3", audio_bitrate=192_000, loudness=-16.0), "mic"),
    Preset("sound-master", "Sound master", "24 bit WAV", "Sound", dict(container="wav", video_codec="", audio_codec="pcm24"), "audio"),
    Preset("custom", "Custom", "Choose everything yourself", "Custom", dict(container="mp4", video_codec="h264", audio_codec="aac"), "settings"),
)}
FIRST = "online-1080"


# ---------------------------------------------------------------- the person's own


def values_of(s: ExportSettings) -> dict[str, Any]:
    """What makes ``s`` differ from the defaults, without the parts that belong to one export."""
    base = ExportSettings("")
    return {f.name: getattr(s, f.name) for f in fields(s) if f.name not in NOT_IN_PRESETS and getattr(s, f.name) != getattr(base, f.name)}


def _folder() -> Path:
    return config_dir() / "export_presets"


def load_mine() -> list[Preset]:
    out, known = [], {f.name for f in fields(ExportSettings)}
    folder = _folder()
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        try:
            d = json.loads(path.read_text("utf-8"))
            values = {k: _plain(v) for k, v in d["values"].items() if k in known and k not in NOT_IN_PRESETS}
            enc.container(values.get("container", "mp4"))
            out.append(Preset(f"mine:{path.stem}", str(d["name"]), str(d.get("note", "")), "Mine", values, "bookmark", True))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            log.warning("export preset %s not used: %s", path.name, e)
    return sorted(out, key=lambda p: p.name.casefold())


def save_mine(name: str, s: ExportSettings, note: str = "") -> Preset:
    """Save, over one of the same name if there is one."""
    name = name.strip() or "My preset"
    old = next((p for p in load_mine() if p.name.casefold() == name.casefold()), None)
    if old:
        stem = old.id.split(":", 1)[1]
    else:
        base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "preset"
        stem, n = base, 2
        while (_folder() / f"{stem}.json").exists():
            stem, n = f"{base}-{n}", n + 1
    values = values_of(s)
    write_atomic(_folder() / f"{stem}.json", json.dumps({"name": name, "note": note, "values": to_data(values)}, indent=1, ensure_ascii=False).encode())
    return Preset(f"mine:{stem}", name, note, "Mine", values, "bookmark", True)


def delete_mine(preset_id: str) -> None:
    stem = preset_id.split(":", 1)[1]
    (_folder() / f"{Path(stem).name}.json").unlink(missing_ok=True)


def find(name: str) -> Preset | None:
    """By id or by name, own ones too."""
    if name in PRESETS:
        return PRESETS[name]
    every = [*PRESETS.values(), *load_mine()]
    return next((p for p in every if name.casefold() in (p.id.casefold(), p.name.casefold())), None)


def usable(presets: Iterable[Preset]) -> list[Preset]:
    """Leaves out those whose encoder this FFmpeg lacks."""
    out = []
    for p in presets:
        v = p.values.get("video_codec", "")
        try:
            ok = (not v or enc.software(enc.find(v)[0]) is not None) and (
                not p.values.get("audio_codec") or enc.present(enc.find_sound(p.values["audio_codec"]).encoder))
        except KeyError:
            ok = False
        if ok:
            out.append(p)
    return out


# ---------------------------------------------------------------- file names

TOKENS = {
    "{project}": "Project name", "{timeline}": "Timeline name", "{section}": "Clip or section name", "{preset}": "Preset name",
    "{size}": "Picture size, 1920x1080", "{fps}": "Frame rate", "{codec}": "Video format", "{date}": "Date, 2026-01-31", "{time}": "Time, 14-05",
}


_BAD = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def clean_name(text: str) -> str:
    """Safe as a file name on every system."""
    text = _BAD.sub("-", text).strip(" .-")
    if re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)", text):
        text += "_"
    return text.encode()[:180].decode(errors="ignore") or "Untitled"


def fill_name(pattern: str, project: Project, tl: Timeline, s: ExportSettings, preset: str = "", section: str = "", now: datetime | None = None) -> str:
    from .plan import output_size

    now = now or datetime.now()
    w, h = output_size(tl, s)
    codec = ""
    if s.video_codec:
        try:
            codec = enc.find(s.video_codec)[0].label
        except KeyError:
            codec = s.video_codec
    values = {
        "project": project.name, "timeline": tl.name, "section": section, "preset": preset, "size": f"{w}x{h}", "fps": rate_label(s.fps or tl.fps),
        "codec": codec, "date": f"{now:%Y-%m-%d}", "time": f"{now:%H-%M}",
    }
    text = re.sub(r"\{(\w+)\}", lambda m: _BAD.sub("-", values.get(m[1], m[0])).strip(" -"), pattern)
    if section and "{section}" not in pattern:
        text = f"{text} {section}"
    return clean_name(re.sub(r"\s+", " ", text))


def free_path(path: str, taken: Iterable[str] = ()) -> str:
    """``path``, or with a number added while something has that name already."""
    p, taken = Path(path), set(taken)
    n, q = 2, p
    while str(q) in taken or q.exists() or (q.suffix in (".png", ".jpg", ".tif") and q.with_suffix("").is_dir()):
        q = p.with_name(f"{p.stem} {n}{p.suffix}")
        n += 1
    return str(q)


def extension(s: ExportSettings) -> str:
    return enc.container(s.container).ext


def with_size(s: ExportSettings, w: int, h: int) -> ExportSettings:
    return replace(s, width=w, height=h, short_side=0)
