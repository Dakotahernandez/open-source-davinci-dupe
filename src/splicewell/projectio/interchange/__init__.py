"""Reading and writing timelines, subtitles and markers in formats other programs know.

``export_timeline`` and ``import_timelines`` pick the format from the file name. An import gives an
``Imported``: finished timelines, the media they name (not opened or checked) and warnings in plain
words. ``merge`` puts it into a project, using media the project already has.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from ...model.types import Project, Timeline
from . import edl, fcpxml, otio
from .common import Imported, InterchangeError, merge, tidy
from .markers import chapter_problems, chapters_text, markers_from_csv, markers_to_csv
from .subtitles import (
    Cue,
    add_subtitles,
    cues_from_track,
    cues_to_tracks,
    read_subtitle_file,
    read_subtitles,
    write_srt,
    write_vtt,
)


@dataclass(frozen=True, slots=True)
class Format:
    id: str
    name: str
    suffix: str
    note: str


FORMATS = (
    Format("otio", "OpenTimelineIO", ".otio", "Every track, with all of Splicewell's own settings kept for opening here again."),
    Format("fcpxml", "FCPXML 1.9", ".fcpxml", "Every track: cuts, transitions, volume, position, scale, rotation, opacity and plain titles."),
    Format("edl", "CMX3600 EDL", ".edl", "One video track with its cuts, dissolves and speeds, and the sound tracks."),
)


def export_timeline(project: Project, timeline_id: str, path: str | Path, format: str = "", **options) -> list[str]:
    """Write a timeline. Returns warnings about what the format cannot hold."""
    path = Path(path)
    fid = format or path.suffix.lower().lstrip(".")
    tl = project.timeline(timeline_id)
    if tl is None:
        raise InterchangeError("That timeline is not in the project.")
    module = {"otio": otio, "fcpxml": fcpxml, "edl": edl}.get(fid)
    if module is None:
        raise InterchangeError(f"Splicewell cannot write {path.suffix or 'this kind of'} files.")
    text, warnings = module.write(project, tl, **options)
    path.write_text(text, encoding="utf-8", newline="\r\n" if fid == "edl" else "\n")
    return warnings


def import_timelines(path: str | Path, fps=None, like=None) -> Imported:
    """Read an .otio, .fcpxml, .fcpxmld or .edl file.

    An EDL does not say its frame rate. Give it as ``fps`` when it is known; ``like`` is only a guess,
    used when the file has no hint of its own and its timecode fits."""
    path = Path(path)
    kind = path.suffix.lower().lstrip(".")
    if kind == "fcpxmld":  # a folder with the document inside
        path, kind = path / "Info.fcpxml", "fcpxml"
    try:
        data = path.read_bytes()
    except OSError as e:
        raise InterchangeError(f"{path.name} could not be read: {e.strerror or e}.") from e
    readers = {"otio": lambda: otio.read(data, path), "fcpxml": lambda: fcpxml.read(data, path), "edl": lambda: edl.read(data, path, fps, like)}
    if kind not in readers:
        raise InterchangeError(f"Splicewell cannot open {path.suffix or 'this kind of'} files as timelines.")
    try:
        got = readers[kind]()
        return replace(got, timelines=tuple(tidy(t) for t in got.timelines))
    except InterchangeError:
        raise
    except (ValueError, TypeError, LookupError, ArithmeticError, AttributeError, RecursionError) as e:
        raise InterchangeError(f"{path.name} is damaged, or holds something Splicewell cannot read.") from e


__all__ = [
    "FORMATS", "Cue", "Format", "Imported", "InterchangeError", "Timeline", "add_subtitles", "chapter_problems", "chapters_text",
    "cues_from_track", "cues_to_tracks", "export_timeline", "import_timelines", "markers_from_csv", "markers_to_csv", "merge",
    "read_subtitle_file", "read_subtitles", "write_srt", "write_vtt",
]
