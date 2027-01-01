"""Registers the timeline's commands, with their menus and shortcuts, and builds its pop-up menus."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QIcon, QPixmap
from PySide6.QtWidgets import QInputDialog, QMenu

from ...effects import registry
from ...model import ops
from ...model.types import Timeline
from ..formats import timeline_format
from ..icons import icon
from ..theme import TAGS, color
from .dialogs import MarkerDialog, SpeedDialog, TimelineDialog
from .hits import Hit

TOOLS = (("select", "Select", "A", "Select and move clips, trim edges, change fades and levels"),
         ("trim", "Trim", "T", "Edges ripple, cuts roll, the picture slips, the name bar slides"),
         ("razor", "Razor", "B", "Click a clip to cut it. Shift cuts every track"),
         ("slip", "Slip", "Y", "Drag inside a clip to show another part of its source"),
         ("slide", "Slide", "U", "Drag a clip between its neighbours"),
         ("hand", "Hand", "H", "Drag to scroll"),
         ("zoom", "Zoom", "Z", "Click to zoom in, Alt+click to zoom out, drag to zoom to a range"))


class Commands(QObject):
    def __init__(self, ctrl, canvas, headers, panel):
        super().__init__(panel)
        self.ctrl, self.canvas, self.headers, self.panel = ctrl, canvas, headers, panel
        self.session, self.view = ctrl.session, ctrl.view
        self.reg = ctrl.services.actions
        self.actions: list[QAction] = []
        self._refresh = QTimer(self)
        self._refresh.setSingleShot(True)
        self._refresh.setInterval(0)
        self._refresh.timeout.connect(self._refresh_now)
        self._angles = 0  # how many cameras the multicam clip at the playhead has
        for sig in (self.session.selection_changed, ctrl.gap_changed):
            sig.connect(self._refresh.start)
        self.session.project_changed.connect(lambda _o, _n: self._refresh.start())
        self.session.timeline_changed.connect(lambda _i: self._refresh.start())
        self._register()
        self.session.playhead_changed.connect(self._count_angles)
        self.session.media_selection_changed.connect(self._refresh.start)
        self.session.tool_changed.connect(lambda _t: self.sync())
        ctrl.follow_changed.connect(self.sync)
        self.sync()
        self.reg.refresh()

    def _add(self, id, label, fn, key="", menu="", group="", enabled=None, checkable=False, ic="", tip="", local=False) -> QAction:
        a = self.reg.add(id, label, fn, key, menu, group, enabled, checkable, icon(ic) if ic else None)
        if local:
            # Keys that lists and text fields also use, such as Delete, count only while the timeline has the focus.
            a.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        if tip:
            a.setStatusTip(tip)
        self.panel.addAction(a)
        self.actions.append(a)
        return a

    def _register(self) -> None:
        c, s, add = self.ctrl, self.session, self._add
        sel, any_ = lambda: bool(s.selected_clips()), c.has_clips
        pick = c.has_selection
        gone = lambda: pick() or c.gap is not None  # noqa: E731
        for tool, label, key, tip in TOOLS:
            add(f"tool.{tool}", f"{label} tool", lambda t=tool: self._tool(t), key, "Timeline", "tools", checkable=True,
                ic=tool, tip=tip)

        if "edit.undo" not in self.reg.commands:
            add("edit.undo", "Undo", s.undo, "Ctrl+Z", "Edit", "undo", lambda: bool(s.undo_label()))
            add("edit.redo", "Redo", s.redo, "Ctrl+Shift+Z", "Edit", "undo", lambda: bool(s.redo_label()))
        add("edit.cut", "Cut", c.cut, "Ctrl+X", "Edit", "clipboard", sel, local=True)
        add("edit.copy", "Copy", self._copy, "Ctrl+C", "Edit", "clipboard", sel, local=True)
        can_paste = lambda: c.clipboard is not None  # noqa: E731
        add("edit.paste", "Paste", c.paste, "Ctrl+V", "Edit", "clipboard", can_paste, local=True)
        add("edit.duplicate", "Duplicate", c.duplicate, "Alt+D", "Edit", "clipboard", sel)
        add("edit.delete", "Delete and leave a gap", c.delete, "Backspace", "Edit", "delete", gone, local=True)
        r = add("edit.ripple_delete", "Delete and close the gap", c.ripple_delete, "Shift+Backspace", "Edit", "delete", gone, local=True)
        add("edit.delete_key", "Delete and close the gap with the Delete key", c.ripple_delete, "Del", "", "delete", gone, local=True)
        r.setStatusTip("Later clips move left to fill the space")
        add("edit.close_gap", "Close gap", c.close_gap, "Alt+G", "Edit", "delete", any_)
        add("edit.close_all_gaps", "Close all gaps", c.close_all_gaps, "", "Edit", "delete", any_)
        add("edit.select_playhead", "Select clip at playhead", self._select_playhead, "Shift+S", "Edit", "select", any_)
        add("edit.select_all", "Select all", c.select_all, "Ctrl+A", "Edit", "select", any_, local=True)
        add("edit.select_none", "Select none", c.select_none, "Ctrl+Alt+A", "Edit", "select", gone)
        add("edit.select_forward", "Select everything after the playhead", c.select_forward, "Alt+Y", "Edit", "select", any_)
        add("edit.select_backward", "Select everything before the playhead", lambda: c.select_forward(True), "Ctrl+Alt+Y", "Edit", "select", any_)

        add("clip.split", "Split at playhead", c.split, "Ctrl+B", "Clip", "cut", any_)
        add("clip.split_all", "Split all tracks at playhead", lambda: c.split(True), "Ctrl+Shift+B", "Clip", "cut", any_)
        add("clip.trim_head", "Trim start to playhead", lambda: c.trim_to_playhead("in", True), "Q", "Clip", "cut", any_,
            tip="Removes what is before the playhead and closes the gap")
        add("clip.trim_tail", "Trim end to playhead", lambda: c.trim_to_playhead("out", True), "W", "Clip", "cut", any_,
            tip="Removes what is after the playhead and closes the gap")
        add("clip.trim_head_gap", "Trim start to playhead, leave a gap", lambda: c.trim_to_playhead("in", False), "Shift+Q", "Clip", "cut", any_)
        add("clip.trim_tail_gap", "Trim end to playhead, leave a gap", lambda: c.trim_to_playhead("out", False), "Shift+W", "Clip", "cut", any_)
        for id_, label, d, key in (("left", "Nudge left", -1, ","), ("right", "Nudge right", 1, "."),
                                   ("left_more", "Nudge left 5 frames", -5, "Shift+,"), ("right_more", "Nudge right 5 frames", 5, "Shift+.")):
            add(f"clip.nudge_{id_}", label, lambda d=d: c.nudge(d), key, "Clip", "nudge", sel)
        add("clip.transition", "Add transition", c.add_default_transition, "Ctrl+T", "Clip", "change", any_, tip="On the selected clips, or at the cut near the playhead")
        add("clip.speed", "Speed...", self.speed, "Ctrl+R", "Clip", "change", sel)
        add("clip.freeze", "Freeze frame", c.freeze_frame, "Shift+R", "Clip", "change", any_, tip="Holds the picture at the playhead for two seconds")
        add("clip.extend", "Extend to playhead", c.extend, "E", "Clip", "cut", sel, tip="Brings the nearest edge of the selected clip to the playhead")
        add("clip.join", "Join cuts that change nothing", c.join, "Ctrl+J", "Clip", "cut", any_, tip="Takes out cuts whose two sides play on without a jump")
        add("clip.swap_left", "Swap with the clip before", lambda: c.swap(-1), "Ctrl+Shift+,", "Clip", "nudge", sel)
        add("clip.swap_right", "Swap with the clip after", lambda: c.swap(1), "Ctrl+Shift+.", "Clip", "nudge", sel)
        late = lambda: bool(self.canvas.painter.late)  # noqa: E731
        add("clip.resync_move", "Move back in sync", lambda: c.resync("move"), "", "Clip/Sync", "sync", late)
        add("clip.resync_slip", "Slip back in sync", lambda: c.resync("slip"), "", "Clip/Sync", "sync", late)
        add("clip.enable", "Enable or disable", c.toggle_enabled, "D", "Clip", "state", any_)
        add("clip.link", "Link", c.link, "Ctrl+L", "Clip", "state", lambda: len(s.selected_clips()) > 1)
        add("clip.unlink", "Unlink", c.unlink, "Ctrl+Alt+L", "Clip", "state", lambda: any(x.link_id for x in s.selected_clips()))
        add("clip.compound", "New compound clip...", self.compound, "Alt+Shift+C", "Clip", "state", sel)
        add("clip.take_apart", "Take compound clip apart", c.take_apart, "", "Clip", "state", lambda: any(x.kind == "compound" for x in s.selected_clips()))
        many = lambda: len([m for m in map(s.project.media_item, s.media_selection) if m and m.video]) > 1  # noqa: E731
        add("clip.multicam", "New multicam clip from the library...", self.multicam, "", "Clip/Multicam", "new", many,
            tip="Select the recordings of every camera in the library first")
        for n in range(1, 10):
            add(f"clip.angle_{n}", f"Cut to angle {n}", lambda n=n: c.angle(n), str(n), "Clip/Multicam", "angles",
                lambda n=n: n <= self._angles, local=True)
        add("clip.rename", "Rename clip...", self.rename_clip, "F2", "Clip", "state", lambda: bool(sel()))

        have = lambda: s.timeline is not None and bool(c.source_items())  # noqa: E731
        add("timeline.insert", "Insert from source", lambda: c.from_source("insert"), "F9", "Timeline", "place", have,
            tip="Puts the source clip at the playhead and moves later clips along")
        add("timeline.overwrite", "Overwrite from source", lambda: c.from_source("overwrite"), "F10", "Timeline", "place", have,
            tip="Puts the source clip at the playhead over what is there")
        add("timeline.append", "Append from source", lambda: c.from_source("append"), "F12", "Timeline", "place", have,
            tip="Puts the source clip after the last clip")
        add("timeline.top", "Place source on top", lambda: c.from_source("top"), "Shift+F12", "Timeline", "place", have,
            tip="Puts the source clip on the first free track above, over nothing")
        add("timeline.fit", "Fit source to in and out", lambda: c.from_source("fit"), "Shift+F10", "Timeline", "place", lambda: have() and c.range() is not None,
            tip="Changes the speed of the source clip so that it fills the marked range")
        add("timeline.replace", "Replace clip with source", c.replace_from_source, "Ctrl+F10", "Timeline", "place", lambda: have() and sel(),
            tip="Keeps the effects, the grade and the length")
        add("timeline.match_frame", "Match frame", c.match_frame, "F", "Timeline", "place", any_, tip="Opens the picture at the playhead in the source viewer")
        add("timeline.back", "Back out of the compound clip", c.step_out, "Shift+Esc", "Timeline", "timelines", lambda: c.back_to() is not None, ic="back",
            tip="Returns to the timeline that holds this compound clip")
        add("timeline.new", "New timeline...", self.new_timeline, "Ctrl+Alt+N", "Timeline", "timelines")
        add("timeline.duplicate", "Duplicate timeline", c.duplicate_timeline, "", "Timeline", "timelines", lambda: s.timeline is not None)
        add("timeline.delete", "Delete timeline", c.delete_timeline, "", "Timeline", "timelines", lambda: len(s.project.timelines) > 1)
        add("timeline.settings", "Timeline settings...", self.settings, "", "Timeline", "timelines", lambda: s.timeline is not None)
        for kind, label in (("video", "Add picture track"), ("audio", "Add sound track"), ("subtitle", "Add subtitle track")):
            add(f"timeline.add_{kind}", label, lambda k=kind: c.add_track(k), "", "Timeline", "tracks", lambda: s.timeline is not None)
        add("timeline.remove_empty", "Delete empty tracks", c.remove_empty_tracks, "", "Timeline", "tracks", lambda: s.timeline is not None)
        add("timeline.adjustment", "Add adjustment clip", lambda: c.add_generated("adjustment"), "", "Timeline", "new", lambda: s.timeline is not None,
            tip="Its effects change every track below it")
        add("timeline.subtitle", "Add subtitle at playhead", lambda: c.add_generated("subtitle"), "", "Timeline", "new", lambda: s.timeline is not None)
        add("timeline.snap", "Snapping", self._snap, "N", "Timeline", "modes", checkable=True, ic="magnet",
            tip="Drags catch on clip edges, the playhead, markers and the in and out points")
        add("timeline.linked", "Linked selection", self._linked, "Ctrl+Shift+L", "Timeline", "modes", checkable=True, ic="link",
            tip="Picture and sound of one clip are selected and moved together")

        add("mark.in", "Mark in", c.set_in, "I", "Mark", "range")
        add("mark.out", "Mark out", c.set_out, "O", "Mark", "range")
        add("mark.clip", "Mark in and out around the clip", c.mark_selection, "X", "Mark", "range", any_)
        ranged = lambda: c.range() is not None  # noqa: E731
        add("mark.clear", "Clear in and out", c.clear_range, "Alt+X", "Mark", "range", lambda: bool(s.timeline) and (s.timeline.in_point, s.timeline.out_point) != (None, None))
        add("mark.lift", "Lift range, leave a gap", c.lift, ";", "Mark", "range edit", ranged)
        add("mark.extract", "Extract range, close the gap", c.extract, "'", "Mark", "range edit", ranged)
        add("mark.marker", "Add marker", self.marker, "M", "Mark", "markers", tip="Press it again on a marker to edit that marker")
        add("mark.next_marker", "Next marker", lambda: c.go_marker(1), "Shift+Down", "Mark", "markers", lambda: bool(s.timeline and s.timeline.markers), local=True)
        add("mark.previous_marker", "Previous marker", lambda: c.go_marker(-1), "Shift+Up", "Mark", "markers", lambda: bool(s.timeline and s.timeline.markers), local=True)
        add("mark.clear_markers", "Delete all markers", c.clear_markers, "", "Mark", "markers", lambda: bool(s.timeline and s.timeline.markers))

        add("timeline.next_edit", "Next edit", lambda: c.go_edit(1), "Down", "Playback", "edits", any_, local=True)
        add("timeline.previous_edit", "Previous edit", lambda: c.go_edit(-1), "Up", "Playback", "edits", any_, local=True)
        for mode, label in (("page", "Page the timeline while playing"), ("smooth", "Scroll the timeline smoothly while playing"), ("off", "Keep the timeline still while playing")):
            add(f"view.follow_{mode}", label, lambda m=mode: c.set_follow(m), "", "View", "timeline follow", checkable=True)

        add("view.zoom_in", "Zoom timeline in", lambda: self.zoom(1.5), "Ctrl+=", "View", "timeline zoom", ic="zoom_in")
        add("view.zoom_out", "Zoom timeline out", lambda: self.zoom(1 / 1.5), "Ctrl+-", "View", "timeline zoom", ic="zoom_out")
        add("view.zoom_fit", "Fit timeline to window", self.fit, "Shift+Z", "View", "timeline zoom", ic="fit")
        add("view.zoom_selection", "Zoom to selection", self.zoom_selection, "Alt+Z", "View", "timeline zoom", pick)

    # ---- state shown on buttons and menus
    def _refresh_now(self) -> None:
        clip = self.ctrl.multicam()
        self._angles = len(ops.angle_names(self.session.project, clip)) if clip else 0
        self.reg.refresh()

    def _count_angles(self, _frame: int) -> None:
        clip = self.ctrl.multicam()
        n = len(ops.angle_names(self.session.project, clip)) if clip else 0
        if n != self._angles:
            self._angles = n
            for i in range(1, 10):
                self.reg[f"clip.angle_{i}"].setEnabled(i <= n)

    def _select_playhead(self) -> None:
        clips = self.ctrl.under_playhead(False)
        if clips:
            self.session.set_selection(self.ctrl.with_links({clips[0].id}))

    def sync(self) -> None:
        for tool, *_ in TOOLS:
            self.reg[f"tool.{tool}"].setChecked(self.session.tool == tool)
        self.reg["timeline.snap"].setChecked(self.session.snapping)
        self.reg["timeline.linked"].setChecked(self.session.linked_selection)
        for m in ("page", "smooth", "off"):
            self.reg[f"view.follow_{m}"].setChecked(self.ctrl.follow == m)

    def _tool(self, tool: str) -> None:
        self.session.set_tool(tool)
        self.sync()
        self.session.status.emit(next(tip for t, _l, _k, tip in TOOLS if t == tool))

    def _snap(self) -> None:
        self.session.snapping = not self.session.snapping
        self.ctrl.set_pref("timeline.snapping", self.session.snapping)
        self.session.status.emit("Snapping on" if self.session.snapping else "Snapping off")
        self.sync()

    def _linked(self) -> None:
        self.session.linked_selection = not self.session.linked_selection
        self.ctrl.set_pref("timeline.linked", self.session.linked_selection)
        self.session.status.emit("Linked selection on" if self.session.linked_selection else "Linked selection off")
        self.sync()

    def _copy(self) -> None:
        self.ctrl.copy()
        self.reg.refresh()

    # ---- zoom
    def zoom(self, factor: float) -> None:
        x = self.view.fx(self.session.playhead)
        self.view.zoom_at(self.view.ppf * factor, x if 0 <= x <= self.view.width else self.view.width / 2)

    def fit(self) -> None:
        if self.session.timeline:
            self.view.frame_rows()
            self.view.show_range(0, max(self.session.timeline.duration, self.ctrl.second * 10))

    def zoom_selection(self) -> None:
        clips = self.session.selected_clips()
        if clips:
            self.view.show_range(min(c.start for c in clips), max(c.end for c in clips))

    # ---- things that ask first
    def speed(self) -> None:
        clips = self.session.selected_clips()
        if not clips:
            return
        first = next((c for c in clips if self.session.timeline.find_clip(c.id)[0].kind == "video"), clips[0])
        tl = self.session.timeline
        sound = any(c.audio and tl.find_clip(i)[0].kind == "audio" for i in self.ctrl.with_links(c.id for c in clips) for c in [tl.find_clip(i)[1]])
        d = SpeedDialog(first, tl.fps, self.panel, sound)
        if d.exec():
            self.ctrl.set_speed([c.id for c in clips], d.speed(), d.ripple.isChecked(), d.pitch.isChecked())

    def compound(self) -> None:
        names = {t.name for t in self.session.project.timelines}
        n = next(i for i in range(1, 9999) if f"Compound {i}" not in names)
        name, ok = QInputDialog.getText(self.panel, "New compound clip", "Name", text=f"Compound {n}")
        if ok:
            self.ctrl.make_compound(name.strip() or f"Compound {n}")

    def multicam(self) -> None:
        from .multicam import MulticamDialog, build

        p = self.session.project
        items = [m for m in map(p.media_item, self.session.media_selection) if m and m.video]
        if len(items) < 2:
            return
        names = {t.name for t in p.timelines}
        n = next(i for i in range(1, 9999) if f"Multicam {i}" not in names)
        d = MulticamDialog(items, f"Multicam {n}", self.panel)
        if d.exec():
            build(self.ctrl, items, d.name.text().strip() or f"Multicam {n}", d.way())

    def rename_clip(self) -> None:
        clips = self.session.selected_clips()
        if clips:
            name, ok = QInputDialog.getText(self.panel, "Rename clip", "Name", text=clips[0].name)
            if ok and name.strip():
                self.ctrl._clips("Rename clip", {c.id for c in clips if c.id == clips[0].id or (c.link_id and c.link_id == clips[0].link_id)},
                                 lambda c: replace(c, name=name.strip()))

    def marker(self) -> None:
        m = self.ctrl.marker_at(self.session.playhead) if self.session.timeline else None
        if m is None:
            self.ctrl.add_marker()
        else:
            self.edit_marker(m)

    def edit_marker(self, m) -> None:
        tl = self.session.timeline
        d = MarkerDialog(m, tl, self.canvas.start_offset(tl), self.panel)
        code = d.exec()
        if code == d.DELETE:
            self.ctrl.remove_marker(m.id)
        elif code:
            self.ctrl.update_marker(d.value())

    def new_timeline(self) -> None:
        names = {t.name for t in self.session.project.timelines}
        n = next(i for i in range(1, 9999) if f"Timeline {i}" not in names)
        like = Timeline("", "", **timeline_format(self.session.project))
        d = TimelineDialog(self.panel, name=f"Timeline {n}", like=like)
        if d.exec():
            self.ctrl.new_timeline(d.result_timeline())

    def settings(self) -> None:
        tl = self.session.timeline
        if tl:
            d = TimelineDialog(self.panel, tl)
            if d.exec():
                fields = d.fields()
                self.ctrl.edit("Timeline settings", lambda t: replace(t, **fields))

    # ---- pop-up menus
    def _menu(self, *ids) -> QMenu:
        m = QMenu(self.panel)
        for i in ids:
            m.addSeparator() if i is None else m.addAction(self.reg[i])
        return m

    def _colours(self, menu: QMenu, current: str, pick) -> None:
        sub = menu.addMenu("Colour")
        group = QActionGroup(sub)
        for name in ("", *TAGS):
            a = sub.addAction(name.capitalize() or "Normal")
            if name:
                pm = QPixmap(14, 14)
                pm.fill(color(name))
                a.setIcon(QIcon(pm))
            a.setCheckable(True)
            a.setChecked(name == current)
            group.addAction(a)
            a.triggered.connect(lambda _=False, n=name: pick(n))

    def canvas_menu(self, what) -> QMenu:
        self.reg.refresh()
        c = self.ctrl
        if isinstance(what, tuple):  # the ruler
            _k, m, frame = what
            if m is None:
                menu = QMenu(self.panel)
                menu.addAction("Add marker here", lambda: c.add_marker(frame))
                menu.addAction("Mark in here", lambda: c.set_in(frame))
                menu.addAction("Mark out here", lambda: c.set_out(frame + 1))
                menu.addAction(self.reg["mark.clear"])
                menu.addSeparator()
                menu.addAction(self.reg["mark.clear_markers"])
                menu.addAction(self.reg["timeline.settings"])
                return menu
            menu = QMenu(self.panel)
            menu.addAction("Edit marker...", lambda: self.edit_marker(m))
            self._colours(menu, m.color, lambda n: c.update_marker(replace(m, color=n or "teal")))
            menu.addAction("Delete marker", lambda: c.remove_marker(m.id))
            return menu
        h: Hit = what
        if h.trans is not None:
            return self._transition_menu(h)
        if h.clip is not None or h.kind == "clip":
            menu = self._menu("edit.cut", "edit.copy", "edit.duplicate", None, "edit.delete", "edit.ripple_delete", None,
                              "clip.split", "clip.transition", "clip.speed", "clip.freeze", None, "clip.enable", "clip.link", "clip.unlink",
                              "clip.compound", "clip.rename")
            clips = self.session.selected_clips()
            self._colours(menu, clips[0].color_tag if clips else "", c.set_color)
            if "clip.paste_attributes" in self.reg.commands:  # from the inspector
                menu.insertAction(self.reg["edit.duplicate"], self.reg["clip.paste_attributes"])
            if any(x.id in self.canvas.painter.late for x in clips):
                menu.addAction(self.reg["clip.resync_move"])
                menu.addAction(self.reg["clip.resync_slip"])
            if h.clip is not None and h.clip.kind == "compound":
                menu.addAction("Open compound clip", lambda: c.open_clip(h.clip))
                menu.addAction(self.reg["clip.take_apart"])
                names = ops.angle_names(self.session.project, h.clip) if h.clip.angle else []
                if names:
                    sub = menu.addMenu("Angle")
                    for n, name in enumerate(names, 1):
                        a = sub.addAction(name, lambda n=n: c.set_angle(n))
                        a.setCheckable(True)
                        a.setChecked(n == h.clip.angle)
            elif h.clip is not None and h.clip.media_id:
                menu.addAction("Show in source viewer", lambda: c.open_clip(h.clip))
                menu.addAction(self.reg["timeline.match_frame"])
                menu.addAction(self.reg["timeline.replace"])
            return menu
        return self._menu("edit.paste", "edit.close_gap", None, "timeline.insert", "timeline.overwrite", "timeline.append", None,
                          "timeline.adjustment", "timeline.subtitle", None, "timeline.add_video", "timeline.add_audio", "timeline.add_subtitle",
                          "timeline.remove_empty", None, "timeline.settings")

    def _transition_menu(self, h: Hit) -> QMenu:
        c, tr = self.ctrl, h.trans
        menu = QMenu(self.panel)
        kinds = menu.addMenu("Change to")
        for e in registry.all_effects("transition"):
            a = kinds.addAction(e.name, lambda e=e: c.edit("Change transition", lambda tl: ops.update_transition(tl, tr.id, type=e.id, params={})))
            a.setCheckable(True)
            a.setChecked(e.id == tr.type)
        length = menu.addMenu("Length")
        s = c.second
        for text, n in (("Quarter second", s // 4), ("Half second", s // 2), ("1 second", s), ("2 seconds", s * 2)):
            length.addAction(text, lambda n=n: self._set_length(tr, max(1, n)))
        a = menu.addAction("Use for Add transition", lambda: self._default_transition(tr))
        a.setCheckable(True)
        a.setChecked(c.pref("timeline.transition", "transition.dissolve") == tr.type and c.transition_frames == tr.duration)
        menu.addSeparator()
        menu.addAction("Delete transition", lambda: c.edit("Delete transition", lambda tl: ops.remove_transitions(tl, {tr.id})))
        return menu

    def _default_transition(self, tr) -> None:
        self.ctrl.set_pref("timeline.transition", tr.type)
        self.ctrl.set_pref("timeline.transition_seconds", round(float(tr.duration / self.session.timeline.fps), 4))
        self.ctrl.say("Add transition now uses this kind and length")

    def _set_length(self, tr, n: int) -> None:
        tl = self.session.timeline
        a, b = ((f[1] if (f := tl.find_clip(i)) else None) if i else None for i in (tr.clip_a, tr.clip_b))
        n = self.ctrl.fit_transition(tl, a, b, n)[0]
        self.ctrl.edit("Change transition length", lambda tl: ops.set_transition_duration(tl, tr.id, n))

    def header_menu(self, row) -> QMenu:
        self.reg.refresh()
        c = self.ctrl
        if row is None:
            return self._menu("timeline.add_video", "timeline.add_audio", "timeline.add_subtitle", "timeline.remove_empty")
        t = row.track
        menu = QMenu(self.panel)
        menu.addAction("Rename track", lambda: self.headers.rename(t.id))
        self._colours(menu, t.color_tag, lambda n: c.track_update(t.id, "Track colour", color_tag=n))
        heights = menu.addMenu("Height")
        for text, n in (("Small", 28), ("Normal", 56), ("Large", 92), ("Very large", 150)):
            heights.addAction(text, lambda n=n: c.track_update(t.id, "Track height", height=n))
        heights.addSeparator()
        heights.addAction("Same for all tracks", lambda: c.edit("Track height", lambda tl: replace(tl, tracks=tuple(replace(x, height=t.height) for x in tl.tracks))))
        menu.addSeparator()
        for part, on in (("lock", t.locked), ("sync", t.sync_lock), ("mute", t.muted), ("solo", t.solo)):
            if part == "solo" and t.kind == "subtitle":
                continue
            text = {"lock": "Locked", "sync": "Follows ripple edits", "mute": "Muted" if t.kind == "audio" else "Hidden", "solo": "Solo"}[part]
            a = menu.addAction(text, lambda p=part: self.headers.press_part(t, p))
            a.setCheckable(True)
            a.setChecked(on)
        menu.addSeparator()
        menu.addAction("Select every clip on this track", lambda: self.session.set_selection(x.id for x in t.clips)).setEnabled(bool(t.clips) and not t.locked)
        same = [r for r in self.view.rows if r.track.kind == t.kind]
        i = next(k for k, r in enumerate(same) if r.track.id == t.id)
        menu.addAction("Move up", lambda: c.move_track(t.id, 1)).setEnabled(i > 0)
        menu.addAction("Move down", lambda: c.move_track(t.id, -1)).setEnabled(i < len(same) - 1)
        at = [r.track.id for r in sorted(same, key=lambda r: r.index)].index(t.id)
        up, down = (at + 1, at) if t.kind != "audio" else (at, at + 1)
        menu.addAction("Add track above", lambda: c.add_track(t.kind, up))
        menu.addAction("Add track below", lambda: c.add_track(t.kind, down))
        menu.addAction(self.reg["timeline.remove_empty"])
        menu.addSeparator()
        menu.addAction("Delete track", lambda: c.remove_track(t.id)).setEnabled(not t.locked and (len(same) > 1 or t.kind == "subtitle"))
        return menu

