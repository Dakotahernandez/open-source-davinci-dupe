"""The channel mixer, and every other colour effect a node can hold."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ...effects import registry
from ..icons import icon
from ..widgets import BoolField, ChoiceField, EffectEditor
from .fields import ParamField
from .secondary import tool_button
from .target import GradeTarget
from .wheels import CHANNEL_COLORS

CHANNELS = ("red", "green", "blue")
OWN_TOOL = ("color.primaries", "color.log_wheels", "color.curves", "color.hue_curves", "color.lut", "color.mixer",
            "color.space_transform")


class MixerTool(QWidget):
    """Each output channel as a mix of the three inputs."""

    EFFECT = "color.mixer"

    def __init__(self, target: GradeTarget):
        super().__init__()
        self.target = target
        grid = QGridLayout(self)
        grid.setContentsMargins(4, 0, 4, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        self.fields: list[ParamField] = []
        for i, c in enumerate(CHANNELS):
            head = QLabel(f"From {c}")
            head.setProperty("role", "dim")
            grid.addWidget(head, 0, i + 1)
        for r, out in enumerate(CHANNELS):
            name = QLabel(out.capitalize())
            name.setStyleSheet(f"color: {CHANNEL_COLORS[r]}; font-weight: 600;")
            grid.addWidget(name, r + 1, 0)
            for i, c in enumerate(CHANNELS):
                f = ParamField(target, self.EFFECT, f"{out}_{c}", " ")
                f.caption = ""
                f.setAccessibleName(f"{out.capitalize()} from {c}")
                self.fields.append(f)
                grid.addWidget(f, r + 1, i + 1)
        self.keep = BoolField(False)
        self.keep.setAccessibleName("Keep brightness")
        self.keep.edited.connect(lambda v, _d: target.set(self.EFFECT, {"preserve_luma": bool(v)}, "Channel mixer"))
        foot = QHBoxLayout()
        foot.addWidget(self.keep)
        label = QLabel("Keep brightness")
        label.setProperty("role", "dim")
        foot.addWidget(label)
        foot.addStretch(1)
        self.reset = tool_button("reset", "Reset the channel mixer", lambda: target.reset(self.EFFECT, None, "Reset channel mixer"))
        foot.addWidget(self.reset)
        grid.addLayout(foot, 4, 0, 1, 4)
        grid.setRowStretch(5, 1)
        for i in (1, 2, 3):
            grid.setColumnStretch(i, 1)

    def refresh(self) -> None:
        for f in self.fields:
            f.refresh()
        self.keep.set_value(bool(self.target.value(self.EFFECT, "preserve_luma")))
        self.reset.setEnabled(self.target.differs(self.EFFECT))


class SpaceTool(QWidget):
    """Turns a camera's log picture into the timeline's colours. It runs before the node's other tools."""

    EFFECT = "color.space_transform"

    def __init__(self, target: GradeTarget):
        super().__init__()
        self.target = target
        self._shown = None
        names = dict(target.definition(self.EFFECT, "in_primaries").choices)
        self.camera = ChoiceField([("", "Choose a camera")] + [(k, text) for k, (text, p, _t) in CAMERAS.items() if p in names], "")
        self.camera.setAccessibleName("Camera")
        self.camera.edited.connect(lambda k, _d: self.use_camera(k))
        self.off = tool_button("reset", "Take the colour space change off this node", lambda: target.reset(self.EFFECT, None, "Reset colour space"))
        top = QHBoxLayout()
        label = QLabel("Footage from")
        label.setProperty("role", "dim")
        top.addWidget(label)
        top.addWidget(self.camera, 1)
        top.addWidget(self.off)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 0, 4, 0)
        lay.setSpacing(6)
        lay.addLayout(top)
        lay.addWidget(self.scroll, 1)

    def use_camera(self, key: str) -> None:
        if key:
            _text, gamut, curve = CAMERAS[key]
            self.target.set(self.EFFECT, {"in_primaries": gamut, "in_transfer": curve, "out_primaries": "rec709", "out_transfer": "gamma24"},
                            "Colour space change")

    def refresh(self) -> None:
        t = self.target
        e = t.find(self.EFFECT)
        self.off.setEnabled(e is not None)
        now = (t.value(self.EFFECT, "in_primaries"), t.value(self.EFFECT, "in_transfer")) if e else None
        self.camera.set_value(next((k for k, (_n, p, c) in CAMERAS.items() if (p, c) == now), ""))
        clip = t.clip
        key = (clip.id if clip else "", t.node.id, e.id if e else "")
        if key == self._shown:
            return
        self._shown = key
        if e is not None:
            body = EffectEditor(t.session, key[0], ("grade", t.node.id, "effects", e.id))
        else:
            body = QLabel("Flat camera footage needs this first. Choose the camera it came from, and the picture gets its normal colours.")
            body.setWordWrap(True)
            body.setAlignment(Qt.AlignCenter)
            body.setProperty("role", "dim")
        self.scroll.setWidget(body)


# Name, gamut and curve, as the makers pair them.
CAMERAS = {
    "sony_cine": ("Sony S-Log3, S-Gamut3.Cine", "sgamut3cine", "slog3"),
    "sony": ("Sony S-Log3, S-Gamut3", "sgamut3", "slog3"),
    "canon3": ("Canon Log 3", "canon_cinema", "clog3"),
    "canon2": ("Canon Log 2", "canon_cinema", "clog2"),
    "arri3": ("ARRI LogC3", "arri_wg3", "logc3"),
    "arri4": ("ARRI LogC4", "arri_wg4", "logc4"),
    "red": ("RED Log3G10", "red_wide", "log3g10"),
    "panasonic": ("Panasonic V-Log", "vgamut", "vlog"),
    "dji": ("DJI D-Log", "dgamut", "dlog"),
    "fuji": ("Fujifilm F-Log2", "rec2020", "flog2"),
}


class OtherEffects(QWidget):
    """Colour effects with no tool of their own: pick one to add it to the node, and set it up here."""

    def __init__(self, target: GradeTarget):
        super().__init__()
        self.target = target
        self._shown: tuple | None = None
        self.add = QPushButton("Add effect")
        self.add.setIcon(icon("add"))
        self.menu = QMenu(self.add)
        for d in registry.all_effects("color"):
            if d.id not in OWN_TOOL and d.cpu:
                a = self.menu.addAction(d.name, lambda i=d.id: self.put(i))
                a.setToolTip(d.description)
        self.menu.setToolTipsVisible(True)
        self.add.setMenu(self.menu)
        top = QHBoxLayout()
        top.addWidget(self.add)
        top.addStretch(1)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 0, 4, 0)
        lay.setSpacing(6)
        lay.addLayout(top)
        lay.addWidget(self.scroll, 1)

    def put(self, type_id: str) -> None:
        self.target.add_effect(type_id, None, f"Add {registry.get(type_id).name.lower()}")

    def refresh(self) -> None:
        t = self.target
        self.add.setEnabled(t.editable)
        fx = [e for e in t.node.effects if e.type not in OWN_TOOL and registry.get(e.type)] if t.active else []
        clip = t.clip
        key = (clip.id if clip else "", t.node.id, tuple((e.id, e.enabled) for e in fx))
        if key == self._shown:
            return
        self._shown = key
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 8, 0)
        lay.setSpacing(6)
        for e in fx:
            head = QHBoxLayout()
            name = QLabel(registry.get(e.type).name)
            name.setProperty("role", "heading")
            on = BoolField(e.enabled)
            on.setToolTip("On or off")
            on.edited.connect(lambda v, _d, i=e.id: t.enable_effect(i, bool(v)))
            head.addWidget(on)
            head.addWidget(name)
            head.addStretch(1)
            head.addWidget(tool_button("trash", "Remove this effect", lambda i=e.id: t.remove_effect(i)))
            lay.addLayout(head)
            if registry.get(e.type).params:
                lay.addWidget(EffectEditor(t.session, key[0], ("grade", t.node.id, "effects", e.id)))
        if not fx:
            text = QLabel("Film tone, split tone, soft clip and more. What you add here runs after this node's own tools.")
            text.setWordWrap(True)
            text.setAlignment(Qt.AlignCenter)
            text.setProperty("role", "dim")
            lay.addStretch(1)
            lay.addWidget(text)
        lay.addStretch(1)
        self.scroll.setWidget(body)
