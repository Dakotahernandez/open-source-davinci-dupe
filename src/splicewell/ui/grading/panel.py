"""The grading tools: wheels on the left, one of the other tools on the right."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from PySide6.QtCore import QPointF, QSize, Qt
from PySide6.QtGui import QKeySequence, QPainter
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...effects import registry
from ...model.types import Grade
from ..icons import icon
from ..theme import color
from . import glyphs, graph  # noqa: F401  (glyphs adds the icons)
from .auto import auto_for
from .bits import tool_button
from .fields import FieldGrid
from .picker import before_primaries, neutral_balance, picker_for
from .target import GradeTarget, target_for
from .wheels import PRIMARY, RANGES, WheelRow

ADJUST = (("contrast", "Contrast"), ("pivot", "Pivot"), ("saturation", "Saturation"), ("hue", "Hue"), ("color_boost", "Boost"),
          ("temperature", "Warmth"), ("tint", "Tint"), ("shadows", "Shadows"), ("highlights", "Highlights"), ("midtone_detail", "Detail"))


def _tools() -> list[tuple[str, str, str, str, Callable[[GradeTarget], QWidget]]]:
    """(id, name, icon, effect it needs, maker) for the right side."""
    from .curves import HueCurves, ToneCurves
    from .extras import MixerTool, OtherEffects, SpaceTool
    from .luts import LutTool
    from .secondary import Qualifier, Shapes

    return [
        ("curves", "Curves", "curve", "color.curves", ToneCurves),
        ("hue_curves", "Hue and saturation curves", "hue_wave", "color.hue_curves", HueCurves),
        ("qualifier", "Colour range", "eyedropper", "matte.qualifier", Qualifier),
        ("shapes", "Shapes", "shapes", "matte.shape", Shapes),
        ("luts", "LUTs", "cube", "color.lut", LutTool),
        ("space", "Colour space", "space", "color.space_transform", SpaceTool),
        ("mixer", "Channel mixer", "channels", "color.mixer", MixerTool),
        ("other", "More effects", "sparkle", "color.exposure", OtherEffects),
    ]


class GradingPanel(QWidget):
    def __init__(self, session, services):
        super().__init__()
        self.session, self.services = session, services
        t = self.target = target_for(session, services)
        t.watch(self)
        self.setObjectName("grading")
        self.split = QSplitter(Qt.Horizontal)
        self.split.setChildrenCollapsible(False)
        self.split.addWidget(self._left())
        self.split.addWidget(self._right())
        self.split.setStretchFactor(0, 3)
        self.split.setStretchFactor(1, 2)
        self.split.setSizes([690, 430])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.split)
        self._commands()
        t.changed.connect(self.refresh)
        self.refresh()

    # ---- left: wheels and the values under them
    def _left(self) -> QWidget:
        t = self.target
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(8, 4, 8, 8)
        lay.setSpacing(6)
        self.bar = QHBoxLayout()
        self.bar.setSpacing(2)
        lay.addLayout(self.bar)
        self.views: dict[str, QPushButton] = {}
        group = QButtonGroup(self)
        for vid, name, tip in (("wheels", "Wheels", "Lift, gamma, gain and offset"), ("bars", "Bars", "The same values as sliders for each channel"),
                               ("ranges", "Tone ranges", "Wheels for shadows, midtones and highlights apart")):
            if registry.get("color.log_wheels" if vid == "ranges" else "color.primaries") is None:
                continue
            b = self.views[vid] = QPushButton(name, checkable=True)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, v=vid: self.show_view(v))
            group.addButton(b)
            self.bar.addWidget(b)
        self.balance = picker_for(t).button("balance", "Pick something grey or white in the viewer to balance the colours", self.balance_on)
        self.bar.addSpacing(4)
        self.bar.addWidget(self.balance)
        self.auto = auto_for(t)
        self.auto_button = tool_button("wand", "Balance this shot or match it to another")
        self.auto_button.setPopupMode(QToolButton.InstantPopup)
        self.auto_button.setStyleSheet("QToolButton::menu-indicator { image: none; }")
        self.bar.addWidget(self.auto_button)
        self.bar.addStretch(1)
        self.wheels = QStackedWidget()
        self.rows: dict[str, WheelRow] = {}
        self.grids: dict[str, FieldGrid] = {}
        if registry.get("color.primaries"):
            self.rows["wheels"], self.grids["wheels"] = WheelRow(t, PRIMARY), FieldGrid(t, "color.primaries", ADJUST, 5)
        if registry.get("color.log_wheels"):
            self.rows["ranges"] = WheelRow(t, RANGES)
            self.grids["ranges"] = FieldGrid(t, "color.log_wheels", (("low_range", "Shadows end"), ("high_range", "Highlights start"),
                                                                    ("softness", "Softness")), 3)
        for k, row in self.rows.items():
            page = QWidget()
            pl = QVBoxLayout(page)
            pl.setContentsMargins(0, 0, 0, 0)
            pl.setSpacing(8)
            pl.addWidget(row, 1)
            pl.addWidget(self.grids[k])
            self.wheels.addWidget(page)
        lay.addWidget(self.wheels, 1)
        self.view = ""
        return box

    def show_view(self, view: str) -> None:
        if view not in self.views:
            return
        self.view = view
        self.views[view].setChecked(True)
        if view != "ranges":
            self.rows["wheels"].show_bars(view == "bars")
        self.wheels.setCurrentIndex(list(self.rows).index("ranges" if view == "ranges" else "wheels"))
        self.refresh()

    # ---- right: one tool at a time
    def _right(self) -> QWidget:
        box = QFrame()
        box.setObjectName("grade_tools")
        box.setStyleSheet(f"#grade_tools {{ border-left: 1px solid {color('line_soft').name()}; }}")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(6, 4, 6, 8)
        lay.setSpacing(6)
        bar = QHBoxLayout()
        bar.setSpacing(1)
        self.tool_name = QLabel()
        self.tool_name.setProperty("role", "heading")
        bar.addWidget(self.tool_name, 1)
        self.stack = QStackedWidget()
        self.tools: dict[str, tuple[str, Callable, QToolButton]] = {}
        self.made: dict[str, QWidget] = {}
        self.dots: dict[str, bool] = {}
        group = QButtonGroup(self)
        for tid, name, glyph, needs, make in _tools():
            if registry.get(needs) is None:
                continue
            b = _ToolTab(glyph, name)
            b.clicked.connect(lambda _=False, i=tid: self.show_tool(i))
            group.addButton(b)
            bar.addWidget(b)
            self.tools[tid] = (name, make, b)
        lay.addLayout(bar)
        lay.addWidget(self.stack, 1)
        self.tool = ""
        return box

    def show_tool(self, tid: str) -> None:
        if tid not in self.tools:
            return
        name, make, b = self.tools[tid]
        if tid not in self.made:
            self.made[tid] = make(self.target)
            self.stack.addWidget(self.made[tid])
        self.tool = tid
        b.setChecked(True)
        self.tool_name.setText(name)
        self.stack.setCurrentWidget(self.made[tid])
        overlays = getattr(self.services, "overlays", None)
        if hasattr(overlays, "set_mode") and self.isVisible():
            # Shapes are dragged in the viewer, so the clip's own handles step aside for them.
            overlays.set_mode("points" if tid == "shapes" else "off")
        picker_for(self.target).stop()
        self.refresh()

    # ---- commands
    def _commands(self) -> None:
        t, add = self.target, self.services.actions.add
        ok, has = (lambda: t.editable), (lambda: t.editable and bool(t.grade.nodes))
        items = (
            ("grade.copy", "Copy grade", t.copy, "Alt+C", "copy", lambda: t.active),
            ("grade.paste", "Paste grade", t.paste, "Alt+V", "paste", lambda: t.can_paste),
            ("grade.apply_selected", "Apply grade to selected clips", self.apply_to_selected, "", "layers", lambda: t.clip is not None and len(self.session.selection) > 1),
            ("grade.reset_node", "Reset node", self.reset_node, "Shift+Home", "reset", lambda: ok() and bool(t.node.effects or t.node.matte)),
            ("grade.reset", "Reset whole grade", self.reset_grade, "Ctrl+Shift+Home", "trash", has),
            ("grade.bypass", "Turn grade off", self.toggle_bypass, "Shift+D", "power", has),
        )
        acts = {}
        for cid, label, fn, key, _glyph, on in items:
            acts[cid] = add(cid, label, fn, key, "Grade", "whole grade", enabled=on,
                             checked=(lambda: t.active and not t.grade.enabled) if cid == "grade.bypass" else None)
        self.buttons: dict[str, QToolButton] = {}

        def button(cid: str, glyph: str, tip: str) -> None:
            key = next(i[3] for i in items if i[0] == cid)
            tip += f" ({QKeySequence(key).toString(QKeySequence.NativeText)})" if key else ""
            b = tool_button(glyph, tip, lambda: self.services.actions.trigger(cid), checkable=cid == "grade.bypass")
            acts[cid].enabledChanged.connect(b.setEnabled)
            b.setEnabled(acts[cid].isEnabled())
            self.buttons[cid] = b
            self.bar.addWidget(b)

        button("grade.copy", "copy", "Copy grade")
        button("grade.paste", "paste", "Paste grade")
        button("grade.apply_selected", "layers", "Give every selected clip this grade")
        button("grade.reset_node", "reset", "Reset this node")
        self.compare = tool_button("before_after", "Hold to see the picture without its grade")
        self.compare.pressed.connect(lambda: self._before(True))
        self.compare.released.connect(lambda: self._before(False))
        self.compare.setVisible(hasattr(self.services.player, "bypass"))
        self.bar.addWidget(self.compare)
        button("grade.bypass", "power", "Turn this grade off, in exports too")
        self.more = tool_button("more", "More")
        self.more.setPopupMode(QToolButton.InstantPopup)
        self.more.setStyleSheet("QToolButton::menu-indicator { image: none; }")
        m = QMenu(self.more)
        for cid in ("grade.copy", "grade.paste", "grade.apply_selected", "grade.reset_node", "grade.reset"):
            m.addAction(acts[cid])
        self.more.setMenu(m)
        self.bar.addWidget(self.more)
        self._auto_commands(m)
        self.show_view(next(iter(self.views), ""))
        self.show_tool(next(iter(self.tools), ""))

    def _auto_commands(self, more: QMenu) -> None:
        t, a, add = self.target, self.auto, self.services.actions.add
        ok = lambda: t.editable  # noqa: E731
        used = lambda: t.active and not graph.is_neutral(t.grade)  # noqa: E731
        groups = (
            (("grade.auto_color", "Auto colour", a.color, ok), ("grade.auto_balance", "Auto balance", a.balance, ok),
             ("grade.auto_levels", "Auto levels", a.levels, ok)),
            (("grade.match_before", "Match to the shot before", lambda: a.match_neighbour(-1), lambda: ok() and t.level == "clip" and t.neighbour(-1) is not None),
             ("grade.match_after", "Match to the shot after", lambda: a.match_neighbour(1), lambda: ok() and t.level == "clip" and t.neighbour(1) is not None)),
            (("grade.keep_reference", "Use this shot as the reference", a.keep_reference, lambda: t.active),
             ("grade.match_reference", "Match to the reference", a.match_reference, lambda: ok() and a.reference is not None)),
        )
        m = QMenu(self.auto_button)
        for i, group in enumerate(groups):
            if i:
                m.addSeparator()
            for cid, label, fn, on in group:
                m.addAction(add(cid, label, fn, "", "Grade", "auto", enabled=on))
        self.auto_button.setMenu(m)
        more.addSeparator()
        for cid, label, fn, on in (("grade.export_lut", "Export grade as a LUT", a.export_lut, used),
                                   ("grade.export_cdl", "Export node as a colour decision list", a.export_cdl, used),
                                   ("grade.import_cdl", "Import a colour decision list", a.import_cdl, ok)):
            more.addAction(add(cid, label, fn, "", "Grade", "files", enabled=on))

    def _before(self, on: bool) -> None:
        self.services.player.bypass = "grade" if on else ""

    def balance_on(self, rgb) -> None:
        """Set warmth and tint so that a picked colour turns grey."""
        warm, tint = neutral_balance(before_primaries(self.target, rgb))
        self.target.set("color.primaries", {"temperature": warm, "tint": tint}, "Balance colours", merge="grade.balance")

    def reset_node(self) -> None:
        self.target.edit_node("Reset node", lambda n: replace(n, effects=(), matte=(), invert_matte=False, opacity=1.0))

    def reset_grade(self) -> None:
        self.target.edit("Reset grade", lambda _g: Grade())

    def toggle_bypass(self) -> None:
        on = not self.target.grade.enabled
        self.target.edit("Turn grade on" if on else "Turn grade off", lambda g: replace(g, enabled=on))

    def apply_to_selected(self) -> None:
        n = self.target.put_on_selected(self.target.grade, "Apply grade")
        self.session.status.emit(f"Grade applied to {n} clip{'' if n == 1 else 's'}" if n else "The other selected clips have this grade already")

    # ---- state
    def refresh(self) -> None:
        t = self.target
        if not self.views and not self.tools:
            return
        ok = t.editable
        self.wheels.setEnabled(ok)
        self.stack.setEnabled(ok)
        self.balance.setEnabled(ok)
        self.auto_button.setEnabled(t.active)
        self.compare.setEnabled(t.active)
        view = "ranges" if self.view == "ranges" else "wheels"
        if view in self.rows:
            self.rows[view].refresh()
            self.grids[view].refresh()
        if self.tool in self.made:
            self.made[self.tool].refresh()
        n = t.node
        used = {e.type for e in (*n.effects, *n.matte)}
        needs = {tid: fx for tid, _n, _g, fx, _m in _tools()}
        for tid, (_name, _make, b) in self.tools.items():
            b.set_used(needs[tid] in used)
        self.buttons["grade.bypass"].setChecked(t.active and not t.grade.enabled)

    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.target.wake()
        self.refresh()
        overlays = getattr(self.services, "overlays", None)
        if hasattr(overlays, "set_mode"):
            overlays.set_mode("points" if self.tool == "shapes" else "off")

    def hideEvent(self, e) -> None:
        super().hideEvent(e)
        picker_for(self.target).stop()
        overlays = getattr(self.services, "overlays", None)
        if hasattr(overlays, "set_mode"):
            overlays.set_mode("transform")


class _ToolTab(QToolButton):
    """An icon that stays down for the open tool, with a dot when this node uses the tool."""

    def __init__(self, glyph: str, name: str):
        super().__init__(checkable=True)
        self.setIcon(icon(glyph, 18))
        self.setIconSize(QSize(18, 18))
        self.setToolTip(name)
        self.setAccessibleName(name)
        self.used = False

    def set_used(self, on: bool) -> None:
        if on != self.used:
            self.used = on
            self.update()

    def paintEvent(self, e) -> None:
        super().paintEvent(e)
        if self.used:
            q = QPainter(self)
            q.setRenderHint(QPainter.Antialiasing)
            q.setPen(Qt.NoPen)
            q.setBrush(color("accent"))
            q.drawEllipse(QPointF(self.width() - 5, 5), 2.4, 2.4)


def create(session, services) -> QWidget:
    return GradingPanel(session, services)
