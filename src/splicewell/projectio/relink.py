"""Finds media that moved, and points the project at it again."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

from ..model.types import MediaItem, Project
from .files import tail_match
from .store import media_exists


@dataclass(frozen=True, slots=True)
class Found:
    path: str
    exact: bool  # same name and same size
    shared: int  # folders in common with the old path, from the end


def base_name(path: str) -> str:
    """The file name of a path written on any system."""
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def search(items: Iterable[MediaItem], folder: str, progress: Callable[[int], None] | None = None,
           check: Callable[[], None] | None = None) -> dict[str, list[Found]]:
    """Look for the files of ``items`` anywhere under ``folder``: item id -> matches, best first.

    A match has the same name. The same size counts most, then how alike the folders are.
    ``check`` may raise to stop. ``progress`` gets the number of files seen.
    """
    items = list(items)
    by_name: dict[str, list[MediaItem]] = {}
    for m in items:
        by_name.setdefault(base_name(m.path).lower(), []).append(m)
    out: dict[str, list[Found]] = {m.id: [] for m in items}
    seen = 0
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("$RECYCLE.BIN", "System Volume Information")]
        if check:
            check()
        seen += len(files)
        if progress:
            progress(seen)
        for f in files:
            for m in by_name.get(f.lower(), ()):
                p = os.path.join(root, f)
                try:
                    size = os.path.getsize(p)
                except OSError:
                    continue
                out[m.id].append(Found(p, bool(m.file_size) and size == m.file_size, tail_match(m.path, p)))
    for v in out.values():
        v.sort(key=lambda x: (not x.exact, -x.shared, len(x.path)))
    return out


def follow(items: Iterable[MediaItem], old: str, new: str) -> dict[str, str]:
    """After ``old`` was found at ``new``, where the others must be if the whole folder moved with it."""
    a, b = old.replace("\\", "/").split("/"), os.path.normpath(new).replace("\\", "/").split("/")
    while a and b and a[-1].lower() == b[-1].lower():
        a.pop()
        b.pop()
    prefix, target = "/".join(a), "/".join(b)
    out = {}
    for m in items:
        p = m.path.replace("\\", "/")
        if p.lower().startswith(prefix.lower() + "/"):
            guess = os.path.normpath(f"{target}/{p[len(prefix) + 1:]}")
            if media_exists(guess):
                out[m.id] = guess
    return out


def relink(project: Project, paths: dict[str, str]) -> Project:
    """Give media items new paths. Clips keep their ids, times and effects."""

    def one(m: MediaItem) -> MediaItem:
        p = paths.get(m.id)
        if not p or p == m.path:
            return m
        try:
            st = os.stat(p)
            m = replace(m, file_size=st.st_size, file_mtime=st.st_mtime)
        except OSError:
            pass
        same = base_name(m.path).lower() == base_name(p).lower()
        return replace(m, path=os.path.abspath(p), name=m.name if same or m.name != base_name(m.path) else base_name(p),
                       proxy_path=m.proxy_path if media_exists(m.proxy_path) else "")

    media = tuple([one(m) for m in project.media])
    return project if all(a is b for a, b in zip(media, project.media, strict=True)) else replace(project, media=media)


def differences(item: MediaItem, new: MediaItem) -> list[str]:
    """What would change for clips if ``new`` stood in for ``item``. Empty when it fits."""
    out = []
    if item.video and not new.video:
        out.append("it has no picture")
    if item.audio and not new.audio:
        out.append("it has no sound")
    if item.duration and new.duration and new.duration < item.duration - (1 / item.video.fps if item.video else 0):
        out.append(f"it is {float(item.duration - new.duration):.1f} s shorter")
    if item.video and new.video:
        if (item.video.width, item.video.height) != (new.video.width, new.video.height):
            out.append(f"its picture is {new.video.width} x {new.video.height}")
        if abs(item.video.fps - new.video.fps) > 0.01:
            out.append(f"it runs at {float(new.video.fps):.3g} fps")
    return out
