"""Collects a project and every file it needs into one folder that opens anywhere."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from .. import PROJECT_SUFFIX
from ..model.types import Project
from .files import effect_files, item_files, used_media, with_paths
from .store import ProjectError, media_exists, save

BLOCK = 4 << 20


@dataclass(slots=True)
class Plan:
    """What an archive would hold, worked out before a byte is copied."""

    project: Project
    copies: dict[str, str] = field(default_factory=dict)  # source file -> path inside the archive
    paths: dict[str, str] = field(default_factory=dict)  # path in the project -> path inside the archive
    missing: list[str] = field(default_factory=list)
    size: int = 0


def plan(project: Project, only_used: bool = False, proxies: bool = False) -> Plan:
    if only_used:
        used = used_media(project)
        project = replace(project, media=tuple([m for m in project.media if m.id in used]))
    if not proxies:
        project = replace(project, media=tuple([replace(m, proxy_path="") if m.proxy_path else m for m in project.media]))
    out = Plan(project)
    taken: set[str] = set()

    def place(folder: str, name: str) -> str:
        stem, ext = os.path.splitext(name)
        n, k = f"{folder}/{name}", 2
        while n.lower() in taken:
            n, k = f"{folder}/{stem} ({k}){ext}", k + 1
        taken.add(n.lower())
        return n

    def one(path: str, folder: str) -> None:
        if path in out.paths:
            return
        if not os.path.isfile(path):
            out.missing.append(path)
            return
        out.paths[path] = out.copies[path] = place(folder, os.path.basename(path))
        out.size += os.path.getsize(path)

    for m in project.media:
        if not media_exists(m.path):
            out.missing.append(m.path)
        elif m.kind == "sequence":  # its pictures stay together, with their numbers
            files = item_files(m)
            folder = place("Media", Path(m.path).stem.rstrip("0123456789").rstrip("._- ") or "Sequence")
            for f in files:
                out.copies[f] = f"{folder}/{os.path.basename(f)}"
                out.size += os.path.getsize(f)
            out.paths[m.path] = f"{folder}/{os.path.basename(m.path)}"
        else:
            one(m.path, "Media")
        if m.proxy_path:
            one(m.proxy_path, "Proxies") if os.path.isfile(m.proxy_path) else None
    for f in effect_files(project):
        one(f, "Other files")
    return out


def collect(project: Project, folder: str | os.PathLike, name: str = "", only_used: bool = False, proxies: bool = False,
            progress: Callable[[float, str], None] | None = None, check: Callable[[], None] | None = None) -> tuple[Path, list[str]]:
    """Make ``folder/name/`` with the project file and copies of its media.

    Returns the new project file and the paths that were missing. ``check`` may raise to stop, and
    then, as after an error, the half-made folder is taken away again.
    """
    name = "".join(c if c not in '<>:"/\\|?*' else "_" for c in (name or project.name)).strip(" .") or "Project"
    root = Path(folder).expanduser().absolute() / name
    if root.exists():
        raise ProjectError(f"There is already a folder called {name} there. Choose another folder or name.")
    p = plan(project, only_used, proxies)
    try:
        free = shutil.disk_usage(Path(folder)).free
    except OSError as e:
        raise ProjectError(f"Could not write to {folder}: {e.strerror or e}.") from e
    if p.size * 1.01 + (16 << 20) > free:
        raise ProjectError(f"This needs {p.size / 1e9:.1f} GB and only {free / 1e9:.1f} GB is free there.")
    done = 0
    try:
        root.mkdir(parents=True)
        for src, rel in p.copies.items():
            dst = root.joinpath(*rel.split("/"))
            dst.parent.mkdir(parents=True, exist_ok=True)
            with open(src, "rb") as a, open(dst, "wb") as b:
                while chunk := a.read(BLOCK):
                    if check:
                        check()
                    b.write(chunk)
                    done += len(chunk)
                    if progress:
                        progress(done / max(1, p.size), os.path.basename(src))
            shutil.copystat(src, dst)
        new = with_paths(p.project, {k: str(root.joinpath(*v.split("/"))) for k, v in p.paths.items()})
        file = save(new, root / (name + PROJECT_SUFFIX), backups=0)
    except BaseException as e:
        shutil.rmtree(root, ignore_errors=True)
        if isinstance(e, OSError):
            raise ProjectError(f"Copying stopped: {e.strerror or e}. Nothing was left behind.") from e
        raise
    return file, p.missing
