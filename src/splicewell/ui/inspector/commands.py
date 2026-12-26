"""Commands about parameters: keyframes from the keyboard, copied attributes, resets."""

from __future__ import annotations

from collections.abc import Iterator

from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QLabel, QVBoxLayout, QWidget

from ...model import ops
from ...model.params import Animated, evaluate, remove_key, set_key
from ...model.types import Clip, Transition
from ..widgets.binding import LastParam, sync_for
from ..widgets.paths import find_owner, get_path, index, local_frame, update_owner, update_param
from . import edits


def animated_values(obj) -> Iterator[Animated]:
    """Every animated value inside a clip, track or transition, wherever it sits."""
    from dataclasses import fields, is_dataclass

    if isinstance(obj, Animated):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from animated_values(v)
    elif isinstance(obj, tuple):
        for v in obj:
            if is_dataclass(v):
                yield from animated_values(v)
    elif is_dataclass(obj):
        for f in fields(obj):
            v = getattr(obj, f.name)
            if isinstance(v, (Animated, dict, tuple)) or is_dataclass(v):
                yield from animated_values(v)


class Commands:
    def __init__(self, session, services, parent: QWidget):
        self.session, self.services, self.parent = session, services, parent

    @property
    def copied(self) -> ops.ClipboardData | None:
        """Clips last copied, here or on the timeline, so that Copy and then Paste attributes works."""
        return getattr(self.services, "copied_clips", None)

    @copied.setter
    def copied(self, data: ops.ClipboardData | None) -> None:
        self.services.copied_clips = data

    # ---- targets
    def owners(self) -> tuple[str, ...]:
        """The selected clips, transition or track, else the clip at the playhead."""
        s = self.session
        index(s.timeline)
        if s.selection:
            return tuple(i for i in sorted(s.selection) if find_owner(s.timeline, i)[1] is not None)
        c = s.current_clip()
        return (c.id,) if c else ()

    def picture_clips(self) -> tuple[str, ...]:
        tl = self.session.timeline
        return tuple(i for i in self.owners() if (f := find_owner(tl, i))[0] is not None and f[0].kind == "video" and isinstance(f[1], Clip))

    # ---- keyframes
    def last(self) -> LastParam | None:
        """The last changed param, on what is selected now. It falls back to the owners it was changed on."""
        last = sync_for(self.session).last
        if last is None:
            return None
        tl = self.session.timeline
        now = tuple(i for i in self.owners() if get_path(find_owner(tl, i)[1], last.path) is not None)
        old = tuple(i for i in last.owner_ids if get_path(find_owner(tl, i)[1], last.path) is not None)
        ids = now or old
        return LastParam(ids, last.path, last.label) if ids else None

    def toggle_key(self) -> None:
        last, s = self.last(), self.session
        if last is None:
            s.status.emit("Change a setting first. The key then goes on that setting.")
            return
        tl, head = s.timeline, s.playhead
        state = [(get_path(o, last.path), local_frame(o, head)) for i in last.owner_ids if (o := find_owner(tl, i)[1]) is not None]
        if not all(isinstance(evaluate(p, f), (int, float, tuple)) and not isinstance(evaluate(p, f), bool) for p, f in state):
            s.status.emit(f"{last.label} cannot have keyframes.")
            return
        here = all(isinstance(p, Animated) and any(abs(k.frame - f) < 0.01 for k in p.keys) for p, f in state)

        def go(t):
            for i in last.owner_ids:
                f = local_frame(find_owner(t, i)[1], head)
                t = update_param(t, i, last.path, lambda p, f=f: remove_key(p, f) if here else set_key(p, f, evaluate(p, f)))
            return t

        s.edit_timeline("Remove keyframe" if here else "Add keyframe", go)
        s.status.emit(f"{'Removed a' if here else 'Added a'} keyframe for {last.label.lower()}")

    def key_frames(self) -> list[int]:
        """Timeline frames of every key on the current clips or track."""
        out = set()
        for i in self.owners():
            _t, o = find_owner(self.session.timeline, i)
            base = o.start if isinstance(o, (Clip, Transition)) else 0
            if isinstance(o, Clip) or isinstance(o, Transition):
                values = animated_values(o)
            else:
                values = (v for v in (getattr(o, "gain_db", None), getattr(o, "pan", None)) if isinstance(v, Animated))
            out |= {round(k.frame + base) for v in values for k in v.keys}
        return sorted(out)

    def go_key(self, direction: int) -> None:
        head = self.session.playhead
        frames = [f for f in self.key_frames() if (f - head) * direction > 0]
        if frames:
            self.session.set_playhead(min(frames) if direction > 0 else max(frames))

    # ---- attributes
    def copy_attributes(self) -> None:
        tl = self.session.timeline
        ids = [i for i in self.owners() if isinstance(find_owner(tl, i)[1], Clip)]
        if ids:
            self.copied = ops.copy_clips(tl, ids)
            self.session.status.emit("Copied the settings of the clip")

    def paste_attributes(self, parts: set[str] | None = None) -> None:
        if self.copied is None or not self.copied.items:
            return
        ids = self.owners()
        if parts is None:
            box = PasteBox(self.available(), self.parent.window())
            if box.exec() != QDialog.Accepted:
                return
            parts = box.parts()
        if parts:
            data = self.copied
            self.session.edit_timeline("Paste attributes", lambda tl: ops.paste_attributes(tl, data, ids, parts))

    def available(self) -> set[str]:
        out: set[str] = set()
        for kind, _i, c in self.copied.items if self.copied else ():
            out |= edits.parts_in(c, kind == "audio")
        return out

    def reset_transform(self) -> None:
        ids = self.picture_clips()

        def go(tl):
            for i in ids:
                tl = update_owner(tl, i, lambda c: edits.reset_transform(edits.reset_transform(c), edits.CROP))
            return tl

        self.session.edit_timeline("Reset transform", go)


class PasteBox(QDialog):
    """Pick which settings to paste. What the copied clip has changed starts ticked."""

    def __init__(self, available: set[str], parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Paste attributes")
        self.setMinimumWidth(300)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 12)
        lay.setSpacing(8)
        lay.addWidget(QLabel("Paste onto the selected clips"))
        self.boxes = []
        for parts, label in edits.ATTRIBUTE_GROUPS:
            b = QCheckBox(label)
            b.setChecked(bool(set(parts) & available))
            self.boxes.append((parts, b))
            lay.addWidget(b)
        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        ok = bb.addButton("Paste", QDialogButtonBox.AcceptRole)
        ok.setProperty("role", "primary")
        ok.setDefault(True)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addSpacing(6)
        lay.addWidget(bb)
        for _p, b in self.boxes:
            b.toggled.connect(lambda _on: ok.setEnabled(bool(self.parts())))
        ok.setEnabled(bool(self.parts()))

    def parts(self) -> set[str]:
        return {p for parts, b in self.boxes if b.isChecked() for p in parts}


def register(session, services, parent: QWidget) -> Commands:
    c, a = Commands(session, services, parent), services.actions
    has = lambda: bool(c.owners())  # noqa: E731
    a.add("key.toggle", "Add or remove a keyframe", c.toggle_key, "Alt+K", "Clip", "keys", lambda: c.last() is not None)
    a.add("key.previous", "Go to the previous keyframe", lambda: c.go_key(-1), "Alt+[", "Clip", "keys", has)
    a.add("key.next", "Go to the next keyframe", lambda: c.go_key(1), "Alt+]", "Clip", "keys", has)
    a.add("clip.copy_attributes", "Copy attributes", c.copy_attributes, "Ctrl+Alt+C", "Clip", "attributes", has)
    a.add("clip.paste_attributes", "Paste attributes...", c.paste_attributes, "Ctrl+Alt+V", "Clip", "attributes",
          lambda: c.copied is not None and has())
    a.add("clip.reset_transform", "Reset transform", c.reset_transform, "Ctrl+Alt+R", "Clip", "attributes", lambda: bool(c.picture_clips()))
    return c
