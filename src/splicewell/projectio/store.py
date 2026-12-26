"""Project files: save, open, earlier versions.

A ``.splicewell`` file is JSON with one clip or media file to a line, so version control shows
small differences. Media paths are written whole and also relative to the project file. When both
lead to a file the relative one wins, so a copied project folder uses its own media.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import os
import re
import shutil
import threading
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .. import PROJECT_SUFFIX, __version__
from ..config import data_dir, write_atomic
from ..model.serialize import SCHEMA_VERSION, project_from_data, to_data
from ..model.types import MediaItem, Project, Timeline, Track


class ProjectError(ValueError):
    """The message is written for the person using the app."""


class NewerVersion(ProjectError):
    pass


class DamagedFile(ProjectError):
    pass


# Schema n -> function that turns a version n file into version n + 1. Files are plain data here.
MIGRATIONS: dict[int, Callable[[dict[str, Any]], dict[str, Any]]] = {}


def migrate(d: dict[str, Any], target: int = SCHEMA_VERSION) -> dict[str, Any]:
    v = d.get("schema", 1)
    if not isinstance(v, int):
        raise DamagedFile("The project file has no readable version number.")
    if v > target:
        raise NewerVersion(
            f"This project was saved by a newer Splicewell ({d.get('saved_by') or 'version unknown'}). "
            f"You have {__version__}. Update the app to open it.")
    while v < target:
        d = MIGRATIONS[v](d)
        v += 1
        d["schema"] = v
    return d


# ---------------------------------------------------------------- writing


def _dumps(v: Any) -> str:
    return json.dumps(to_data(v), ensure_ascii=False, separators=(",", ":"))


class Encoder:
    """Turns projects into text. Clips and media that did not change since the last call are not
    encoded again, which keeps autosave of a long project cheap."""

    def __init__(self) -> None:
        self._seen: dict[int, tuple[Any, str]] = {}
        self._lock = threading.Lock()

    def encode(self, project: Project, base: Path | None) -> bytes:
        with self._lock:
            old, new = self._seen, {}

            def line(o: Any) -> str:
                hit = old.get(id(o))
                text = hit[1] if hit is not None and hit[0] is o else _dumps(o)
                new[id(o)] = (o, text)  # keeps ``o`` alive, so its id stays its own
                return text

            def lines(items) -> str:
                return "[\n" + ",\n".join(line(x) for x in items) + "\n]" if items else "[]"

            def obj(o: Any, special: dict[str, str]) -> str:
                return "{" + ",".join(f'"{f.name}":{special[f.name] if f.name in special else _dumps(getattr(o, f.name))}'
                                      for f in dataclasses.fields(o)) + "}"

            def track(t: Track) -> str:
                return obj(t, {"clips": lines(t.clips)})

            def timeline(t: Timeline) -> str:
                return obj(t, {"tracks": "[\n" + ",\n".join(map(track, t.tracks)) + "\n]"})

            body = obj(project, {
                "media": lines(project.media),
                "timelines": "[\n" + ",\n".join(map(timeline, project.timelines)) + "\n]",
                "stills": lines(project.stills),
            })
            self._seen = new
        head = {"app": "splicewell", "schema": SCHEMA_VERSION, "saved_by": __version__,
                "saved_at": datetime.now(UTC).isoformat(timespec="seconds")}
        rel = _relative_paths(project, base) if base else {}
        return (json.dumps(head, ensure_ascii=False)[:-1] + ',\n"relative":' + _dumps(rel) + ',\n"project":' + body
                + "}\n").encode("utf-8", "surrogatepass")


def _relative_paths(project: Project, base: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for m in project.media:
        entry = {}
        for field in ("path", "proxy_path"):
            p = getattr(m, field)
            if p:
                with contextlib.suppress(ValueError):  # another drive on Windows has no relative path
                    entry[field] = os.path.relpath(p, base).replace(os.sep, "/")
        out[m.id] = entry
    return out


_encoder = Encoder()


def save(project: Project, path: str | os.PathLike, backups: int = 20, encoder: Encoder | None = None) -> Path:
    """Write ``project`` to ``path``. The file is either the old one or the new one, never half of each.

    The version it replaces goes to the backup folder first.
    """
    path = Path(path).expanduser().absolute()
    if path.suffix.lower() != PROJECT_SUFFIX:
        path = path.with_name(path.name + PROJECT_SUFFIX)
    data = (encoder or _encoder).encode(replace(project, name=path.stem), Path(os.path.realpath(path)).parent)
    try:
        if backups and path.exists():
            with contextlib.suppress(OSError):  # a full or locked backup folder must not stop a save
                make_backup(path, backups)
        write_atomic(path, data)
    except OSError as e:
        raise ProjectError(f"Could not save to {path}: {e.strerror or e}. Your earlier file is unchanged. "
                           "Try Save as with another folder.") from e
    return path


# ---------------------------------------------------------------- reading


def load(path: str | os.PathLike, base: str | os.PathLike | None = None) -> Project:
    """Read a project. ``base`` is the folder its relative paths start from, when that is not the
    file's own (backups and recovery files). Raises ProjectError with a message to show."""
    path = Path(path).expanduser().absolute()
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raise ProjectError(f"{path} is not there any more. It may have been moved or renamed.") from None
    except OSError as e:
        raise ProjectError(f"Could not read {path}: {e.strerror or e}.") from e
    try:
        d = json.loads(raw.decode("utf-8", "surrogatepass"))
    except (ValueError, RecursionError) as e:
        raise DamagedFile(f"{path.name} is damaged and can not be read.") from e
    if not isinstance(d, dict) or d.get("app") != "splicewell" or not isinstance(d.get("project"), dict):
        raise DamagedFile(f"{path.name} is not a Splicewell project.")
    d = migrate(d)
    try:
        project = project_from_data(d)
        # Touch what every panel relies on, so damage shows here and not later.
        for tl in project.timelines:
            for t in tl.tracks:
                for c in t.clips:
                    if not (isinstance(c.start, int) and isinstance(c.duration, int) and c.duration > 0):
                        raise ValueError("clip times")
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, ZeroDivisionError) as e:
        raise DamagedFile(f"{path.name} is damaged and can not be read.") from e
    if not project.timelines:
        from ..model.types import new_timeline

        project = replace(project, timelines=(new_timeline(),))
    rel = d.get("relative")
    root = Path(base) if base else Path(os.path.realpath(path)).parent
    return resolve_paths(project, rel if isinstance(rel, dict) else {}, root)


def media_exists(path: str) -> bool:
    """Whether a media path leads to something. Numbered pictures count when one of them is there."""
    if not path:
        return False
    if os.path.exists(path):
        return True
    m = re.search(r"%0?(\d*)d", os.path.basename(path))
    if not m:
        return False
    folder, name = os.path.split(path)
    head, tail = name[: m.start()], name[m.end():]
    try:
        with os.scandir(folder) as it:
            return any(e.name.startswith(head) and e.name.endswith(tail) for e in it)
    except OSError:
        return False


def resolve_paths(project: Project, rel: dict[str, dict[str, str]], root: Path) -> Project:
    def pick(m: MediaItem, field: str) -> str:
        absolute, r = getattr(m, field), (rel.get(m.id) or {}).get(field)
        if not absolute or not isinstance(r, str):
            return absolute
        near = os.path.normpath(os.path.join(root, *r.split("/")))
        if near == absolute or not media_exists(near):
            return absolute
        return near

    media = []
    for m in project.media:
        p, x = pick(m, "path"), pick(m, "proxy_path")
        media.append(m if p == m.path and x == m.proxy_path else replace(m, path=p, proxy_path=x))
    return replace(project, media=tuple(media))


# ---------------------------------------------------------------- earlier versions


def backup_dir(path: str | os.PathLike) -> Path:
    p = Path(path).absolute()
    stem = re.sub(r"[^\w\- ]", "_", p.stem)[:60]
    return data_dir() / "backups" / f"{stem}-{hashlib.sha1(os.path.normcase(str(p)).encode('utf-8', 'replace')).hexdigest()[:10]}"


def make_backup(path: Path, keep: int = 20) -> Path | None:
    folder = backup_dir(path)
    folder.mkdir(parents=True, exist_ok=True)
    have = list_backups(path)
    n = have[0][2] + 1 if have else 1
    dst = folder / f"{n:05d}_{datetime.now():%Y-%m-%d_%H%M%S}{PROJECT_SUFFIX}"
    tmp = dst.with_suffix(".tmp")
    shutil.copyfile(path, tmp)
    os.replace(tmp, dst)
    _thin(list_backups(path), keep)
    return dst


def list_backups(path: str | os.PathLike) -> list[tuple[Path, datetime, int]]:
    """Earlier versions of the project at ``path``, newest first: (file, when, number)."""
    out = []
    with contextlib.suppress(OSError):
        for f in backup_dir(path).glob(f"*{PROJECT_SUFFIX}"):
            m = re.fullmatch(r"(\d+)_(\d{4}-\d\d-\d\d_\d{6})", f.stem)
            if m:
                out.append((f, datetime.strptime(m[2], "%Y-%m-%d_%H%M%S"), int(m[1])))
    return sorted(out, key=lambda x: x[2], reverse=True)


def thin(times: list[datetime], keep: int, now: datetime) -> list[int]:
    """Which of ``times`` (newest first) to drop: the newest quarter stay, then one an hour for a day,
    then one a day, and never more than ``keep``."""
    fresh, kept, drop, slots = max(1, keep // 4), 0, [], set()
    for i, t in enumerate(times):
        slot = (t.date(), t.hour) if now - t < timedelta(days=1) else (t.date(), None)
        if i < fresh or (kept < keep and slot not in slots):
            kept += 1
            slots.add(slot)
        else:
            drop.append(i)
    return drop


def _thin(have: list[tuple[Path, datetime, int]], keep: int) -> None:
    if len(have) <= keep:
        return  # thin only when there are too many, so a short history stays whole
    for i in thin([t for _, t, _ in have], keep, datetime.now()):
        with contextlib.suppress(OSError):
            have[i][0].unlink()


def newest_good_backup(path: str | os.PathLike) -> tuple[Path, datetime] | None:
    """The newest earlier version that can really be opened."""
    for f, when, _n in list_backups(path):
        try:
            load(f, Path(path).absolute().parent)
            return f, when
        except ProjectError:
            continue
    return None


