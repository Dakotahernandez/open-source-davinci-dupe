"""EditorSession: the one object every panel talks to.

Panels never talk to each other. They read ``session.project``, change it with
``session.apply`` and redraw on signals. All calls are on the UI thread.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from PySide6.QtCore import QObject, Signal

from ..model.types import Clip, MediaItem, Project, Timeline, new_project

UNDO_LIMIT = 500


class EditorSession(QObject):
    project_changed = Signal(object, object)  # old Project, new Project. Compare parts with ``is``.
    project_opened = Signal()  # a different project was loaded or created
    timeline_changed = Signal(str)  # active timeline id
    playhead_changed = Signal(int)
    selection_changed = Signal()  # clips, transitions or tracks on the timeline
    media_selection_changed = Signal()
    node_changed = Signal(str)  # selected grade node id
    tool_changed = Signal(str)
    page_requested = Signal(str)  # page id, for example "edit"
    status = Signal(str)  # short text for the status bar
    dirty_changed = Signal(bool)
    play_requested = Signal(float)  # speed; 0 stops. The playback controller listens.
    source_colors = Signal(bool)  # True while a colour is picked that must come from the picture before its effects
    preview_media_requested = Signal(str)  # media id to open in the source viewer

    def __init__(self, project: Project | None = None):
        super().__init__()
        self._project = project or new_project()
        self._timeline_id = self._project.timelines[0].id if self._project.timelines else ""
        self._undo: list[tuple[str, Project]] = []
        self._redo: list[tuple[str, Project]] = []
        self._merge: str | None = None
        self._saved: Project | None = self._project
        self._was_dirty = False
        self.path = ""  # project file, "" until saved
        self.playhead = 0
        self._places: dict[str, int] = {}  # where the playhead was on the timelines shown before
        self.selection: frozenset[str] = frozenset()  # clip, transition and track ids
        self._picked: tuple[object, object, list[Clip]] = (None, None, [])  # timeline, selection and the clips it names
        self.media_selection: tuple[str, ...] = ()
        self.node_id = ""
        self.tool = "select"  # "select" "trim" "razor" "slip" "slide" "hand" "zoom"
        self.snapping = True
        self.linked_selection = True

    # ---- project and undo
    @property
    def project(self) -> Project:
        return self._project

    @property
    def dirty(self) -> bool:
        return self._project is not self._saved

    def apply(self, label: str, fn: Callable[[Project], Project], merge: str | None = None) -> bool:
        """Run a pure edit and record it for undo. False when it changed nothing.

        Give drags one ``merge`` key so the whole drag is a single undo step, and call
        ``end_merge`` on release.
        """
        old = self._project
        new = fn(old)
        if new is old or new == old:
            return False
        if not (merge and merge == self._merge and self._undo):
            self._undo.append((label, old))
            del self._undo[:-UNDO_LIMIT]
        self._merge = merge
        self._redo.clear()
        self._swap(new)
        return True

    def edit_timeline(self, label: str, fn: Callable[[Timeline], Timeline], merge: str | None = None) -> bool:
        def go(p: Project) -> Project:
            tl = p.timeline(self._timeline_id)
            new = fn(tl) if tl else None
            return p if new is None or new is tl else p.with_timeline(new)

        return self.apply(label, go, merge)

    def end_merge(self) -> None:
        self._merge = None

    def undo(self) -> None:
        if self._undo:
            label, old = self._undo.pop()
            self._redo.append((label, self._project))
            self._merge = None
            self._swap(old)
            self.status.emit(f"Undid {label.lower()}")

    def redo(self) -> None:
        if self._redo:
            label, new = self._redo.pop()
            self._undo.append((label, self._project))
            self._merge = None
            self._swap(new)
            self.status.emit(f"Redid {label.lower()}")

    def undo_label(self) -> str:
        return self._undo[-1][0] if self._undo else ""

    def redo_label(self) -> str:
        return self._redo[-1][0] if self._redo else ""

    def _swap(self, new: Project) -> None:
        old, self._project = self._project, new
        if new.timeline(self._timeline_id) is None:
            self._timeline_id = new.timelines[0].id if new.timelines else ""
            self.timeline_changed.emit(self._timeline_id)
        tl = self.timeline
        if tl:
            ids = {t.id for t in tl.tracks} | {c.id for t in tl.tracks for c in t.clips} | {x.id for t in tl.tracks for x in t.transitions}
            if not self.selection <= ids:
                self.set_selection(self.selection & ids)
        self.project_changed.emit(old, new)
        self._check_dirty()

    def _check_dirty(self) -> None:
        if self.dirty != self._was_dirty:
            self._was_dirty = self.dirty
            self.dirty_changed.emit(self.dirty)

    def open_project(self, project: Project, path: str = "", dirty: bool = False) -> None:
        """``dirty`` is for recovered work, which has no saved file that matches it."""
        self._project = project
        self._saved = None if dirty else project
        self.path = path
        self._undo.clear()
        self._redo.clear()
        self._places.clear()
        self._merge = None
        self._timeline_id = project.timelines[0].id if project.timelines else ""
        self.selection, self.media_selection, self.node_id, self.playhead = frozenset(), (), "", 0
        self.project_opened.emit()
        self.timeline_changed.emit(self._timeline_id)
        self.playhead_changed.emit(0)
        self.selection_changed.emit()
        self.media_selection_changed.emit()
        self._check_dirty()

    def mark_saved(self, path: str, project: Project | None = None) -> None:
        """Call with the snapshot that was written, since edits may go on during a save."""
        self.path = path
        self._saved = project or self._project
        self._check_dirty()

    # ---- timeline, playhead, selection
    @property
    def timeline(self) -> Timeline | None:
        return self._project.timeline(self._timeline_id)

    @property
    def timeline_id(self) -> str:
        return self._timeline_id

    def set_timeline(self, timeline_id: str) -> None:
        if timeline_id != self._timeline_id and self._project.timeline(timeline_id):
            self._places[self._timeline_id] = self.playhead
            self._timeline_id = timeline_id
            self.selection = frozenset()
            self.playhead = self._places.get(timeline_id, 0)
            self.timeline_changed.emit(timeline_id)
            self.selection_changed.emit()
            self.playhead_changed.emit(self.playhead)

    def set_playhead(self, frame: int) -> None:
        frame = max(0, int(frame))
        if frame != self.playhead:
            self.playhead = frame
            self.playhead_changed.emit(frame)

    def set_selection(self, ids) -> None:
        ids = frozenset(ids)
        if ids != self.selection:
            self.selection = ids
            self.selection_changed.emit()

    def set_media_selection(self, ids) -> None:
        ids = tuple(ids)
        if ids != self.media_selection:
            self.media_selection = ids
            self.media_selection_changed.emit()

    def set_node(self, node_id: str) -> None:
        if node_id != self.node_id:
            self.node_id = node_id
            self.node_changed.emit(node_id)

    def set_tool(self, tool: str) -> None:
        if tool != self.tool:
            self.tool = tool
            self.tool_changed.emit(tool)

    def selected_clips(self) -> list[Clip]:
        """Asked many times after each edit by commands and panels, so the last answer is kept."""
        tl, sel = self.timeline, self.selection
        if self._picked[0] is not tl or self._picked[1] is not sel:
            self._picked = (tl, sel, [c for t in tl.tracks for c in t.clips if c.id in sel] if tl and sel else [])
        return list(self._picked[2])

    def current_clip(self) -> Clip | None:
        """What the inspector and grading work on: the selected clip, else the best one at the playhead.

        With nothing selected that is the top clip with a picture of its own, since a title over a
        shot is hardly ever what someone means to grade. Then an adjustment clip, then a title.
        """
        sel = self.selected_clips()
        tl = self.timeline
        if sel or tl is None:
            return next((c for c in sel if c.kind != "subtitle"), None) if sel else None
        tracks = [t for t in tl.video_tracks() if not t.muted]
        tracks = [t for t in tracks if t.solo] or tracks
        here = [c for t in reversed(tracks) for c in t.clips if c.start <= self.playhead < c.end]
        return min(here, key=lambda c: (not c.enabled, {"adjustment": 1, "title": 2}.get(c.kind, 0)), default=None)

    def update_clip(self, label: str, clip_id: str, fn: Callable[[Clip], Clip], merge: str | None = None) -> bool:
        from ..model.types import replace_clip

        def go(tl: Timeline) -> Timeline:
            found = tl.find_clip(clip_id)
            return replace_clip(tl, fn(found[1])) if found and not found[0].locked else tl

        return self.edit_timeline(label, go, merge)

    def add_media(self, items: list[MediaItem]) -> None:
        if items:
            self.apply("Import media", lambda p: replace(p, media=p.media + tuple(items)))
