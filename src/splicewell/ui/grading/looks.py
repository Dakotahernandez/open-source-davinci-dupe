"""Saved looks: grab the current grade with its picture, use it again, share it as a file."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ...engine.cpu import run_grade
from ...engine.plan import grade_plan
from ...model.types import Grade, Still, new_id
from . import (
    glyphs,  # noqa: F401  (adds the icons)
    graph,
    lookfile,
)
from .auto import auto_for
from .bits import PIC, picture_list, tool_button
from .builtin_looks import LOOKS, grade_of
from .nodes import to_image
from .target import target_for

TILE = QSize(88, 50)


def sample_picture() -> np.ndarray:
    """Sky over a warm horizon and dark ground, for showing looks while there is no clip to show them on."""
    h, w = 72, 128
    v, u = np.mgrid[0:h, 0:w].astype(np.float32) / h
    u = u * h / w
    t = np.clip(v / 0.62, 0, 1)[..., None] ** 1.3
    img = np.float32([0.27, 0.43, 0.68]) * (1 - t) + np.float32([0.94, 0.73, 0.52]) * t
    for level, height, shade in ((0.60, 0.05, (0.38, 0.42, 0.46)), (0.72, 0.06, (0.22, 0.30, 0.18))):
        ground = np.clip((v - level - height * np.sin(u * 7 + level * 20)) * 60, 0, 1)[..., None]
        img = img * (1 - ground) + np.float32(shade) * ground
    return np.dstack([img, np.ones((h, w))]).astype(np.float32)


class LooksPanel(QWidget):
    def __init__(self, session, services):
        super().__init__()
        self.session, self.services = session, services
        t = self.target = target_for(session, services)
        self.player = getattr(services, "player", None)
        t.watch(self)
        self.setAcceptDrops(True)
        self.builtin = {b.id: Still(b.id, b.name, grade_of(b)) for b in LOOKS}
        self._stills: tuple[Still, ...] = ()
        self._comparing = ""
        self.tab = ""
        self.lists: dict[str, QListWidget] = {}

        self.tabs: dict[str, QPushButton] = {}
        group = QButtonGroup(self)
        bar = QHBoxLayout()
        bar.setSpacing(2)
        for key, text in (("saved", "Saved"), ("builtin", "Built in")):
            b = self.tabs[key] = QPushButton(text, checkable=True)
            b.clicked.connect(lambda _=False, k=key: self.show_tab(k))
            group.addButton(b)
            bar.addWidget(b)
        bar.addStretch(1)
        add = services.actions.add
        self.grab_action = add("grade.grab_still", "Save this look", self.grab_still, "Ctrl+Alt+G", "Grade", "looks", enabled=lambda: t.active)
        add("grade.import_look", "Import look files", self.import_files, "", "Grade", "looks")
        add("grade.export_look", "Export the picked look", self.export_file, "", "Grade", "looks", enabled=lambda: self.picked is not None)
        self.grab_button = tool_button("camera", "Save the current grade as a look, with this picture", self.grab_still)
        bar.addWidget(self.grab_button)
        bar.addWidget(tool_button("import", "Import look files", self.import_files))
        self.stack = QStackedWidget()
        for key, name in (("saved", "Saved looks"), ("builtin", "Built-in looks")):
            w = self.lists[key] = picture_list(TILE, name)
            w.itemDoubleClicked.connect(lambda it: self.use(it.data(Qt.UserRole)))
            w.currentItemChanged.connect(lambda _a, _b: self._picked())
            w.customContextMenuRequested.connect(self._menu)
            w.keys = {k: lambda: self.picked and self.use(self.picked.id) for k in (Qt.Key_Return, Qt.Key_Enter)}
            self.stack.addWidget(w)
        self.lists["saved"].keys |= {Qt.Key_Delete: lambda: self.picked and self.delete(self.picked.id),
                                     Qt.Key_F2: lambda: self.picked and self.rename(self.picked.id)}
        self.empty = QLabel("Save a look with the camera button. It keeps the whole grade and a picture, and you can use it on any clip.")
        self.empty.setWordWrap(True)
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setProperty("role", "dim")
        self.empty.setContentsMargins(16, 0, 16, 0)
        self.stack.addWidget(self.empty)
        for b in LOOKS:
            it = QListWidgetItem(b.name)
            it.setData(Qt.UserRole, b.id)
            it.setToolTip(f"{b.about}\nDouble click to use it")
            self.lists["builtin"].addItem(it)
        self.apply_button = QPushButton("Apply")
        self.apply_button.setToolTip("Replace the current grade with this look")
        self.apply_button.clicked.connect(lambda: self.use(self.picked.id))
        self.append_button = QPushButton("Add nodes")
        self.append_button.setToolTip("Put this look's nodes after the ones that are there")
        self.append_button.clicked.connect(lambda: self.append(self.picked.id))
        self.compare_button = tool_button("wipe", "Compare this look's picture with the viewer", self.toggle_compare, checkable=True)
        self.compare_button.setVisible(hasattr(self.player, "reference"))
        foot = QHBoxLayout()
        foot.setSpacing(4)
        foot.addWidget(self.apply_button, 1)
        foot.addWidget(self.append_button, 1)
        foot.addWidget(self.compare_button)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 6)
        lay.setSpacing(6)
        lay.addLayout(bar)
        lay.addWidget(self.stack, 1)
        lay.addLayout(foot)
        t.changed.connect(self.refresh)
        t.base_changed.connect(self._draw_builtin)
        if hasattr(self.player, "quality_changed"):
            self.player.quality_changed.connect(self._wipe_changed)
        self.show_tab("saved" if session.project.stills else "builtin")

    # ---- which looks
    def show_tab(self, key: str) -> None:
        self.tab = key
        self.tabs[key].setChecked(True)
        self.refresh()
        self._picked()

    def still(self, sid: str) -> Still | None:
        return self.builtin.get(sid) or next((s for s in self.session.project.stills if s.id == sid), None)

    @property
    def picked(self) -> Still | None:
        it = self.lists[self.tab].currentItem() if self.tab else None
        return self.still(it.data(Qt.UserRole)) if it is not None else None

    def _picked(self) -> None:
        s = self.picked
        ok = s is not None and self.target.editable
        self.apply_button.setEnabled(ok)
        self.append_button.setEnabled(ok)
        self.compare_button.setEnabled(bool(s and s.image))
        if s and self._comparing and s.image and s.id != self._comparing:
            self._compare(s)
        self.target.refresh_commands()

    def refresh(self) -> None:
        stills = self.session.project.stills
        if stills is not self._stills:
            self._fill(stills)
        self.stack.setCurrentWidget(self.empty if self.tab == "saved" and not stills else self.lists[self.tab])
        self.grab_button.setEnabled(self.target.active)
        ok = self.picked is not None and self.target.editable
        self.apply_button.setEnabled(ok)
        self.append_button.setEnabled(ok)

    def _fill(self, stills: tuple[Still, ...]) -> None:
        w = self.lists["saved"]
        old = {w.item(i).data(Qt.UserRole): w.item(i).data(PIC) for i in range(w.count())}
        images = {s.id: s.image for s in self._stills}
        here = w.currentItem().data(Qt.UserRole) if w.currentItem() else ""
        self._stills = stills
        w.blockSignals(True)
        w.clear()
        for s in stills:
            it = QListWidgetItem(s.name)
            it.setData(Qt.UserRole, s.id)
            n = len(s.grade.nodes)
            it.setToolTip(f"{s.name}, {n} node{'' if n == 1 else 's'}\nDouble click to use it")
            pm = old.get(s.id) if images.get(s.id) == s.image else None
            if pm is None:
                pm = QPixmap.fromImage(lookfile.picture_from(s.image).scaledToWidth(320, Qt.SmoothTransformation)) if s.image else QPixmap()
            it.setData(PIC, pm)
            w.addItem(it)
            if s.id == here:
                w.setCurrentItem(it)
        w.blockSignals(False)
        self._picked()

    # ---- built-in looks on the current picture
    def _draw_builtin(self) -> None:
        base = self.target.base
        if not self.isVisible():
            return
        base = base[::2, ::2] if base is not None else sample_picture()  # the tiles are small
        ctx = replace(self.target.base_ctx, width=base.shape[1], height=base.shape[0], scale=self.target.base_ctx.scale / 2)
        looks = {k: s.grade for k, s in self.builtin.items()}

        def job():
            return {k: to_image(run_grade(base, grade_plan(g, 0), ctx)) for k, g in looks.items()}

        self.target.worker.run("built-in looks", job, self._drawn)

    def _drawn(self, pics) -> None:
        w = self.lists["builtin"]
        for i in range(w.count()):
            it = w.item(i)
            it.setData(PIC, QPixmap.fromImage(pics[it.data(Qt.UserRole)]))

    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.target.wake()
        self._draw_builtin()

    def hideEvent(self, e) -> None:
        super().hideEvent(e)
        self.stop_compare()

    # ---- making and keeping
    def _name(self, wish: str) -> str:
        used = {s.name for s in self.session.project.stills}
        if wish not in used:
            return wish
        stem = re.sub(r" \d+$", "", wish)
        return next(f"{stem} {i}" for i in range(2, 10_000) if f"{stem} {i}" not in used)

    def _picture(self) -> str:
        p = self.player
        if p is not None and p.last_frame is not None and p.last_frame_index == self.session.playhead and not p.bypass:
            return lookfile.picture_text(p.last_frame)
        if self.target.base is None:
            return ""
        g = self.target.graded(self.target.shown, self.target.frame)()
        return lookfile.picture_text((np.clip(g[..., :3] * g[..., 3:4], 0, 1) * 255 + 0.5).astype(np.uint8))

    def grab_still(self) -> None:
        """Keep the grade as it stands at the playhead, with the picture on screen."""
        if not self.target.active:
            return
        clip = self.target.clip
        name = self._name(Path(clip.name).stem if clip and clip.name else "Look")
        s = Still(new_id(), name, lookfile.held(self.target.shown, self.target.frame), self._picture())
        self.session.apply("Save look", lambda p: replace(p, stills=(*p.stills, s)))
        self.show_tab("saved")
        self.lists["saved"].setCurrentRow(self.lists["saved"].count() - 1)

    def _change(self, label: str, sid: str, fn) -> None:
        self.session.apply(label, lambda p: replace(p, stills=tuple(x for s in p.stills for x in ([fn(s)] if s.id == sid else [s]) if x)))
        self.refresh()

    def rename(self, sid: str) -> None:
        s = self.still(sid)
        text, ok = QInputDialog.getText(self, "Rename look", "Name", text=s.name)
        if ok and text.strip():
            self._change("Rename look", sid, lambda x: replace(x, name=text.strip()[:80]))

    def update_from_clip(self, sid: str) -> None:
        g, pic = lookfile.held(self.target.shown, self.target.frame), self._picture()
        self._change("Update look", sid, lambda x: replace(x, grade=g, image=pic))

    def delete(self, sid: str) -> None:
        self._change("Delete look", sid, lambda _x: None)

    # ---- using
    def use(self, sid: str) -> None:
        s = self.still(sid)
        if s and self.target.put(s.grade, f"Apply look {s.name}"):
            self.session.status.emit(f"Applied {s.name}")

    def append(self, sid: str) -> None:
        s = self.still(sid)
        if s is None:
            return
        made: list[Grade] = []

        def go(g: Grade) -> Grade:
            made.append(graph.append(g if not graph.is_neutral(g) else Grade(), s.grade))
            return made[-1]

        if self.target.edit(f"Add look {s.name}", go):
            self.session.set_node(graph.output_id(made[-1]))

    def use_on_selected(self, sid: str) -> None:
        s = self.still(sid)
        n = self.target.put_on_selected(s.grade, f"Apply look {s.name}")
        self.session.status.emit(f"Applied {s.name} to {n} clip{'' if n == 1 else 's'}")

    # ---- comparing in the viewer
    def toggle_compare(self) -> None:
        if self._comparing:
            self.stop_compare()
        elif self.picked and self.picked.image:
            self._compare(self.picked)

    def _compare(self, s: Still) -> None:
        q = lookfile.picture_from(s.image)
        if q.isNull():
            return
        self._comparing = s.id
        self.player.reference = lookfile.as_array(q)
        if not self.player.compare:
            self._wipe(True)
        self.compare_button.setChecked(True)

    def _wipe(self, on: bool) -> None:
        """The viewer owns the wipe line, so its command switches it."""
        if "view.compare" in self.services.actions.commands:
            if self.player.compare != on:
                self.services.actions.trigger("view.compare")
        else:
            self.player.compare = on

    def stop_compare(self) -> None:
        if self._comparing:
            self._comparing = ""
            self._wipe(False)
            self.player.reference = None
        self.compare_button.setChecked(False)

    def _wipe_changed(self) -> None:
        if self._comparing and not self.player.compare:
            self.stop_compare()

    # ---- files
    def import_files(self) -> None:
        start = self.services.settings.folder("looks")
        paths, _ = QFileDialog.getOpenFileNames(self, "Import looks", start, f"Looks (*{lookfile.SUFFIX})")
        self.import_paths(paths)

    def import_paths(self, paths) -> int:
        good, bad = [], []
        for p in paths:
            try:
                s = lookfile.load(p)
                good.append(replace(s, name=self._name(s.name)))
            except lookfile.LookError as e:
                bad.append(str(e))
        if good:
            self.services.settings.remember_folder("looks", paths[0])
            self.session.apply("Import looks", lambda p: replace(p, stills=(*p.stills, *good)))
            self.show_tab("saved")
        if bad:
            self.services.notify("\n".join(bad[:4]), "warn")
        return len(good)

    def export_file(self) -> None:
        s = self.picked
        if s is None:
            return
        safe = re.sub(r'[\\/:*?"<>|]+', " ", s.name).strip() or "Look"
        start = Path(self.services.settings.folder("looks")) / (safe + lookfile.SUFFIX)
        path, _ = QFileDialog.getSaveFileName(self, "Export look", str(start), f"Looks (*{lookfile.SUFFIX})")
        if path:
            try:
                out = lookfile.save(path, s)
                self.services.settings.remember_folder("looks", out)
                self.session.status.emit(f"Saved {out.name}")
            except lookfile.LookError as e:
                self.services.notify(str(e), "error")

    def dragEnterEvent(self, e) -> None:
        if any(u.toLocalFile().lower().endswith(lookfile.SUFFIX) for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        self.import_paths([u.toLocalFile() for u in e.mimeData().urls() if u.toLocalFile().lower().endswith(lookfile.SUFFIX)])

    def _menu(self, pos) -> None:
        w = self.lists[self.tab]
        it = w.itemAt(pos)
        if it is None:
            return
        w.setCurrentItem(it)
        self.menu_for(it.data(Qt.UserRole)).exec(w.viewport().mapToGlobal(pos))

    def menu_for(self, sid: str) -> QMenu:
        m, t, s = QMenu(self), self.target, self.still(sid)
        m.addAction("Apply", lambda: self.use(sid)).setEnabled(t.editable)
        m.addAction("Add its nodes after the current ones", lambda: self.append(sid)).setEnabled(t.editable)
        m.addAction("Apply to selected clips", lambda: self.use_on_selected(sid)).setEnabled(bool(self.session.selected_clips()))
        if sid not in self.builtin:
            m.addSeparator()
            m.addAction("Rename", lambda: self.rename(sid))
            m.addAction("Match this clip to its picture", lambda: auto_for(t).match_still(s.name, s.image)).setEnabled(t.editable and bool(s.image))
            m.addAction("Update from the current grade", lambda: self.update_from_clip(sid)).setEnabled(t.active)
            m.addAction("Delete", lambda: self.delete(sid))
        m.addSeparator()
        m.addAction("Export look file", self.export_file)
        return m


def create(session, services) -> QWidget:
    return LooksPanel(session, services)
