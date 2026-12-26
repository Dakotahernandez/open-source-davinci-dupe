"""Look files: one grade with its name and picture, as JSON. And pictures as text for saved looks."""

from __future__ import annotations

import base64
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QBuffer, QIODevice, Qt
from PySide6.QtGui import QImage

from ...config import write_atomic
from ...model.params import Animated, evaluate
from ...model.serialize import from_data, to_data
from ...model.types import EffectInstance, Grade, GradeNode, Still, new_id
from . import graph

SUFFIX = ".splicewell-look"
VERSION = 1
PICTURE_WIDTH = 640
MAX_BYTES = 32_000_000


class LookError(ValueError):
    """The message is written for the person using the app."""


def held(grade: Grade, frame: float) -> Grade:
    """The grade as it stands at ``frame``, with no keys left in it."""

    def fx(items: tuple[EffectInstance, ...]) -> tuple[EffectInstance, ...]:
        return tuple(
            replace(e, params={k: evaluate(v, frame) for k, v in e.params.items()}) if any(isinstance(v, Animated) for v in e.params.values()) else e
            for e in items)

    return replace(grade, enabled=True, nodes=tuple(replace(n, effects=fx(n.effects), matte=fx(n.matte)) for n in graph.tidy(grade).nodes))


# ---- pictures


def picture_text(img: np.ndarray | QImage) -> str:
    """A small JPEG as a data address, which is how a saved look keeps its picture in the project."""
    q = img
    if isinstance(img, np.ndarray):
        a = np.ascontiguousarray(img[..., :3])
        q = QImage(a.tobytes(), a.shape[1], a.shape[0], 3 * a.shape[1], QImage.Format_RGB888)
    if max(q.width(), q.height()) > PICTURE_WIDTH:
        q = q.scaled(PICTURE_WIDTH, PICTURE_WIDTH, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    buf = QBuffer()
    buf.open(QIODevice.WriteOnly)
    q.convertToFormat(QImage.Format_RGB888).save(buf, "JPG", 88)
    return "data:image/jpeg;base64," + base64.b64encode(bytes(buf.data())).decode()


def picture_from(text: str) -> QImage:
    """The picture of a saved look. A null image when there is none or it is damaged."""
    if not text.startswith("data:image/") or "," not in text:
        return QImage()
    try:
        return QImage.fromData(base64.b64decode(text.split(",", 1)[1], validate=True))
    except ValueError:
        return QImage()


def as_array(q: QImage) -> np.ndarray:
    q = q.convertToFormat(QImage.Format_RGBA8888)
    a = np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.bytesPerLine())
    return a[:, : q.width() * 4].reshape(q.height(), q.width(), 4).copy()


# ---- files


def save(path: str | os.PathLike, still: Still) -> Path:
    path = Path(path)
    if path.suffix.lower() != SUFFIX:
        path = path.with_name(path.name + SUFFIX)
    data = {"app": "splicewell", "kind": "look", "version": VERSION, "name": still.name, "grade": to_data(still.grade), "image": still.image}
    try:
        write_atomic(path, (json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode())
    except OSError as e:
        raise LookError(f"Could not save the look to {path}: {e.strerror or e}.") from e
    return path


def load(path: str | os.PathLike) -> Still:
    path = Path(path)
    try:
        if path.stat().st_size > MAX_BYTES:
            raise LookError(f"{path.name} is too large to be a look.")
        d = json.loads(path.read_bytes())
    except OSError as e:
        raise LookError(f"Could not read {path.name}: {e.strerror or e}.") from e
    except (ValueError, RecursionError) as e:
        raise LookError(f"{path.name} is damaged and can't be read.") from e
    if not isinstance(d, dict) or d.get("app") != "splicewell" or d.get("kind") != "look":
        raise LookError(f"{path.name} is not a look file.")
    if not isinstance(d.get("version"), int) or d["version"] > VERSION:
        raise LookError(f"{path.name} was made by a newer version of the app.")
    try:
        grade = from_data(Grade, d["grade"])
        sound = isinstance(grade, Grade) and all(
            isinstance(n, GradeNode) and isinstance(n.id, str) and isinstance(n.inputs, tuple) and isinstance(n.opacity, (int, float))
            and isinstance(n.x, (int, float)) and isinstance(n.y, (int, float))
            and all(isinstance(e, EffectInstance) and isinstance(e.type, str) and isinstance(e.params, dict) for e in (*n.effects, *n.matte))
            for n in grade.nodes)
        if not sound:
            raise ValueError
        grade = graph.fresh(grade)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError) as e:
        raise LookError(f"{path.name} is damaged and can't be read.") from e
    image = d.get("image") if isinstance(d.get("image"), str) else ""
    if picture_from(image).isNull():
        image = ""
    return Still(new_id(), str(d.get("name") or path.stem)[:80], grade, image)
