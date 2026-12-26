"""Numbered pictures (shot_0001.png, shot_0002.png ...) as one item.

The item's path is the first picture's own file, so finding, relinking and backing up work as
for any file. Its rate lives in ``VideoInfo.fps`` and travels to the readers in the kind, as
``sequence@24000/1001``, because a renderer passes only path, kind and time.
"""

from __future__ import annotations

import os
import re
from fractions import Fraction
from functools import lru_cache

from ..model.types import MediaItem

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".exr", ".dpx", ".tga"}
_NUMBER = re.compile(r"^(.*?)(\d+)(\.[^.]+)$")
DEFAULT_RATE = Fraction(24)


def reader_kind(item: MediaItem) -> str:
    """The kind to give ``MediaSource`` and the thumbnail service for this item."""
    if item.kind == "sequence" and item.video:
        return f"sequence@{item.video.fps}"
    return item.kind


def kind_rate(kind: str) -> Fraction:
    try:
        return Fraction(kind.partition("@")[2] or DEFAULT_RATE)
    except (ValueError, ZeroDivisionError):
        return DEFAULT_RATE


def split_number(name: str) -> tuple[str, int, int, str] | None:
    """``shot_0007.png`` -> ("shot_", 7, 4, ".png")."""
    m = _NUMBER.match(name)
    return (m[1], int(m[2]), len(m[2]), m[3]) if m else None


@lru_cache(maxsize=64)
def _files(folder: str, prefix: str, suffix: str, _stamp: int) -> dict[int, str]:
    found = {}
    with os.scandir(folder) as it:
        for e in it:
            if e.name.startswith(prefix):
                s = split_number(e.name)
                if s and s[0] == prefix and s[3].lower() == suffix.lower():
                    found[s[1]] = e.path
    return found


def sequence_files(path: str) -> tuple[int, int, dict[int, str]]:
    """First and last number, and the file of each number, for the sequence that ``path`` starts.

    Pictures before ``path`` are left out. A missing number is a gap, not the end.
    """
    folder, name = os.path.split(os.path.abspath(path))
    s = split_number(name)
    if s is None:
        return 0, 0, {0: path}
    files = _files(folder, s[0], s[3], os.stat(folder).st_mtime_ns)
    files = {n: f for n, f in files.items() if n >= s[1]}
    return (min(files), max(files), files) if files else (s[1], s[1], {})


def group_sequences(paths: list[str], shortest: int = 5) -> tuple[list[str], list[str]]:
    """Splits picture files into (first file of each run, all the others).

    A run is ``shortest`` or more pictures of one name with numbers close together, so a
    folder of holiday photos is not mistaken for a film unless its numbers really run on.
    """
    runs: dict[tuple, list[tuple[int, str]]] = {}
    rest = []
    for p in paths:
        folder, name = os.path.split(p)
        s = split_number(name) if os.path.splitext(name)[1].lower() in IMAGE_SUFFIXES else None
        if s:
            runs.setdefault((folder, s[0], s[3].lower()), []).append((s[1], p))
        else:
            rest.append(p)
    firsts = []
    for found in runs.values():
        found.sort()
        span = found[-1][0] - found[0][0] + 1
        if len(found) >= shortest and span <= len(found) * 1.2:
            firsts.append(found[0][1])
        else:
            rest += [p for _n, p in found]
    return firsts, rest
