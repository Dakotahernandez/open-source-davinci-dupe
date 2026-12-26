"""Saved effect stacks and title looks, one JSON file each in the user's settings folder.

``kind`` keeps them apart: "picture", "sound" or "title".
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import QStandardPaths

from ...model.types import EffectInstance
from .edits import effects_from_json, effects_to_json

log = logging.getLogger(__name__)


def folder() -> Path:
    base = os.environ.get("SPLICEWELL_CONFIG") or QStandardPaths.writableLocation(QStandardPaths.AppConfigLocation)
    return Path(base) / "presets" / "effects"


def _file(name: str, kind: str) -> Path:
    slug = re.sub(r"[^\w-]+", "-", name.strip().lower()).strip("-") or "preset"
    return folder() / f"{kind}-{slug}.json"


def save(name: str, effects: Sequence[EffectInstance], kind: str = "picture") -> Path:
    path = _file(name, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"app": "splicewell", "name": name.strip(), "kind": kind, "effects": json.loads(effects_to_json(effects))},
                              indent=1), "utf-8")
    tmp.replace(path)
    return path


def load_all(kind: str = "picture") -> list[tuple[str, tuple[EffectInstance, ...], Path]]:
    """(name, effects with new ids, file), by name. Files that cannot be read are skipped."""
    out = []
    for path in folder().glob("*.json") if folder().is_dir() else ():
        try:
            d = json.loads(path.read_text("utf-8"))
            if d.get("app") == "splicewell" and d.get("kind") == kind:
                fx = effects_from_json(json.dumps(d["effects"]))
                if fx:
                    out.append((str(d["name"]), fx, path))
        except (OSError, ValueError, KeyError, AttributeError):
            log.warning("skipped the preset file %s", path)
    return sorted(out, key=lambda x: x[0].lower())


def delete(path: Path) -> None:
    path.unlink(missing_ok=True)
