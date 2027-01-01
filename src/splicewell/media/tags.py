"""How the picture values of a file are to be read when its own colour tags are missing or wrong.

The choice lives in ``MediaItem.meta["colour"]``, as in ``{"matrix": "bt601", "range": "full"}``. The planner
writes it behind the file's path, so that every cache between the file and the screen keeps the two
readings apart. Only the readers take it off again.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..model.types import MediaItem

MARK = "\0colour:"
META = "colour"
MATRICES = {"bt601": 6, "bt709": 1, "bt2020": 9}
RANGES = {"video": 1, "full": 2}
SPACES = {  # (primaries, transfer), numbered as in H.273
    "bt709": (1, 1), "bt2020": (9, 14), "p3": (12, 13), "pq": (9, 16), "hlg": (9, 18),
}


@dataclass(frozen=True, slots=True)
class Reading:
    """What to believe instead of the file. 0 and None leave the file's own answer."""

    matrix: int = 0
    range: int = 0
    space: tuple[int, int] | None = None


FILE = Reading()


def choices(item: MediaItem) -> dict[str, str]:
    """The person's choices for this file: any of "matrix", "range" and "space"."""
    c = item.meta.get(META)
    return dict(c) if isinstance(c, dict) else {}


def read_path(item: MediaItem) -> str:
    """The path to decode, with the choices behind it when there are any."""
    c = choices(item)
    text = ";".join(f"{k}={c[k]}" for k in ("matrix", "range", "space") if c.get(k))
    return item.path + MARK + text if text else item.path


def split(path: str) -> tuple[str, Reading]:
    """The file's real path and how to read it."""
    real, mark, text = path.partition(MARK)
    if not mark:
        return path, FILE
    c = dict(p.partition("=")[::2] for p in text.split(";"))
    return real, Reading(MATRICES.get(c.get("matrix", ""), 0), RANGES.get(c.get("range", ""), 0), SPACES.get(c.get("space", "")))
