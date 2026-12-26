"""Dialogs of the timeline panel. Each returns values; the controller makes the edit."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...model.params import Animated
from ...model.timecode import can_drop, format_tc, parse_tc
from ...model.types import Clip, Marker, Timeline, new_timeline
from ..theme import TAGS, C

SIZES = (("HD 1920 x 1080", 1920, 1080), ("Ultra HD 3840 x 2160", 3840, 2160), ("HD 1280 x 720", 1280, 720),
         ("Vertical 1080 x 1920", 1080, 1920), ("Vertical 720 x 1280", 720, 1280), ("Square 1080 x 1080", 1080, 1080),
         ("Portrait 1080 x 1350", 1080, 1350), ("Cinema 2048 x 1080", 2048, 1080), ("Cinema 4096 x 2160", 4096, 2160),
         ("Wide 2560 x 1080", 2560, 1080), ("Classic 1440 x 1080", 1440, 1080))
RATES = (("23.976", Fraction(24000, 1001)), ("24", Fraction(24)), ("25", Fraction(25)), ("29.97", Fraction(30000, 1001)), ("30", Fraction(30)),
         ("48", Fraction(48)), ("50", Fraction(50)), ("59.94", Fraction(60000, 1001)), ("60", Fraction(60)), ("120", Fraction(120)))
SAMPLE_RATES = (44100, 48000, 96000)


def _buttons(dlg: QDialog, ok: str) -> QDialogButtonBox:
    box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    b = box.button(QDialogButtonBox.StandardButton.Ok)
    b.setText(ok)
    b.setProperty("role", "primary")
    box.accepted.connect(dlg.accept)
    box.rejected.connect(dlg.reject)
    return box


def _dim(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setProperty("role", "dim")
    lab.setWordWrap(True)
    return lab


class TimelineDialog(QDialog):
    """Makes a timeline, or changes the settings of one when ``tl`` is given."""

    def __init__(self, parent: QWidget | None = None, tl: Timeline | None = None, name: str = "Timeline", like: Timeline | None = None):
        super().__init__(parent)
        self.tl = tl
        src = tl or like or Timeline("", name)
        self.setWindowTitle("Timeline settings" if tl else "New timeline")
        self.setMinimumWidth(400)
        form = QFormLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(9)
        self.name = QLineEdit(tl.name if tl else name)
        self.name.selectAll()
        form.addRow("Name", self.name)
        self.preset = QComboBox()
        for text, w, h in SIZES:
            self.preset.addItem(text, (w, h))
        self.preset.addItem("Custom", None)
        form.addRow("Picture size", self.preset)
        self.width_, self.height_ = QSpinBox(), QSpinBox()
        for box, v in ((self.width_, src.width), (self.height_, src.height)):
            box.setRange(16, 16384)
            box.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
            box.setSingleStep(2)
            box.setValue(v)
            box.valueChanged.connect(self._sync_preset)
        swap = QPushButton("Turn")
        swap.setToolTip("Swap width and height")
        swap.clicked.connect(self._turn)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.width_, 1)
        row.addWidget(QLabel("x"))
        row.addWidget(self.height_, 1)
        row.addWidget(swap)
        form.addRow("", row)
        self.preset.activated.connect(self._pick)
        self.rate = QComboBox()
        for text, fps in RATES:
            self.rate.addItem(f"{text} frames per second", fps)
        i = next((k for k, (_t, f) in enumerate(RATES) if f == src.fps), -1)
        if i < 0:
            self.rate.addItem(f"{float(src.fps):.3f} frames per second", src.fps)
            i = self.rate.count() - 1
        self.rate.setCurrentIndex(i)
        self.rate.currentIndexChanged.connect(self._rate_changed)
        form.addRow("Frame rate", self.rate)
        busy = tl is not None and any(t.clips for t in tl.tracks)
        if busy:
            self.rate.setEnabled(False)
            form.addRow("", _dim("The frame rate can only change while the timeline is empty, because clips are placed on whole frames."))
        self.drop = QCheckBox("Drop frame timecode")
        self.drop.setToolTip("Skips frame numbers so that the timecode keeps up with the clock at 29.97 and 59.94")
        self.drop.setChecked(src.drop_frame)
        form.addRow("", self.drop)
        self.start = QLineEdit(src.start_timecode)
        form.addRow("Starts at", self.start)
        self.sound = QComboBox()
        for r in sorted({*SAMPLE_RATES, src.sample_rate}):
            self.sound.addItem(f"{r:,} Hz".replace(",", " "), r)
        self.sound.setCurrentIndex(self.sound.findData(src.sample_rate))
        form.addRow("Sound", self.sound)
        if tl is None:
            self.v, self.a = QSpinBox(), QSpinBox()
            row = QHBoxLayout()
            row.setSpacing(8)
            for box, text, n in ((self.v, "picture", 2), (self.a, "sound", 2)):
                box.setRange(1, 24)
                box.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
                box.setFixedWidth(48)
                box.setValue(n)
                row.addWidget(box)
                row.addWidget(QLabel(text))
                row.addSpacing(8)
            row.addStretch(1)
            form.addRow("Tracks", row)
        self.problem = QLabel()
        self.problem.setStyleSheet(f"color: {C['danger']};")
        self.problem.hide()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 12)
        lay.setSpacing(12)
        lay.addLayout(form)
        lay.addWidget(self.problem)
        lay.addWidget(_buttons(self, "Save" if tl else "Create"))
        self._sync_preset()
        self._rate_changed()

    def _pick(self, i: int) -> None:
        size = self.preset.itemData(i)
        if size:
            self.width_.setValue(size[0])
            self.height_.setValue(size[1])

    def _turn(self) -> None:
        w, h = self.width_.value(), self.height_.value()
        self.width_.setValue(h)
        self.height_.setValue(w)

    def _sync_preset(self) -> None:
        size = (self.width_.value(), self.height_.value())
        self.preset.setCurrentIndex(next((i for i, (_t, w, h) in enumerate(SIZES) if (w, h) == size), len(SIZES)))

    def _rate_changed(self) -> None:
        ok = can_drop(self.rate.currentData())
        self.drop.setEnabled(ok)
        if not ok:
            self.drop.setChecked(False)

    def fields(self) -> dict:
        # Odd sizes cannot be encoded by the common formats, so go to the next even number.
        return {"name": self.name.text().strip() or "Timeline", "width": self.width_.value() // 2 * 2, "height": self.height_.value() // 2 * 2,
                "fps": self.rate.currentData(), "drop_frame": self.drop.isChecked(), "sample_rate": self.sound.currentData(),
                "start_timecode": self.start.text().strip() or "00:00:00:00"}

    def result_timeline(self) -> Timeline:
        f = self.fields()
        return replace(self.tl, **f) if self.tl else new_timeline(video=self.v.value(), audio=self.a.value(), **f)

    def accept(self) -> None:
        f = self.fields()
        try:
            n = parse_tc(f["start_timecode"], f["fps"], f["drop_frame"])
            self.start.setText(format_tc(n, f["fps"], f["drop_frame"]))
        except ValueError:
            self.problem.setText("The start timecode must look like 01:00:00:00")
            self.problem.show()
            self.start.setFocus()
            return
        super().accept()


class SpeedDialog(QDialog):
    def __init__(self, clip: Clip, fps: Fraction, parent: QWidget | None = None, sound: bool = True):
        super().__init__(parent)
        self.setWindowTitle("Clip speed")
        self.setMinimumWidth(340)
        speed = 1.0 if isinstance(clip.speed, Animated) else float(clip.speed)
        self.fps = fps
        self.span = clip.duration * abs(speed or 1.0)  # frames at normal speed
        self.percent = QDoubleSpinBox()
        self.percent.setRange(1, 10000)
        self.percent.setDecimals(2)
        self.percent.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.percent.setSuffix(" %")
        self.percent.setValue(abs(speed or 1.0) * 100)
        self.length = QLineEdit(format_tc(clip.duration, fps))
        self.reverse = QCheckBox("Play backwards")
        self.reverse.setChecked(speed < 0)
        self.ripple = QCheckBox("Move later clips to fit the new length")
        self.ripple.setChecked(True)
        self.pitch = QCheckBox("Keep the pitch of the sound")
        self.pitch.setChecked(clip.audio.preserve_pitch)
        self.pitch.setVisible(sound)
        form = QFormLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(9)
        form.addRow("Speed", self.percent)
        quick = QHBoxLayout()
        quick.setSpacing(4)
        for v in (25, 50, 100, 200, 400):
            b = QPushButton(f"{v}%")
            b.setAutoDefault(False)
            b.clicked.connect(lambda _=False, v=v: self.percent.setValue(v))
            quick.addWidget(b)
        form.addRow("", quick)
        form.addRow("Length", self.length)
        for w in (self.reverse, self.ripple, self.pitch):
            form.addRow("", w)
        if isinstance(clip.speed, Animated):
            form.addRow(_dim("This clip has a speed ramp. A new speed here replaces it."))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 12)
        lay.setSpacing(12)
        lay.addLayout(form)
        lay.addWidget(_buttons(self, "Change speed"))
        self.percent.valueChanged.connect(lambda v: self.length.setText(format_tc(max(1, round(self.span / (v / 100))), fps)))
        self.length.editingFinished.connect(self._from_length)
        self.percent.selectAll()

    def _from_length(self) -> None:
        try:
            n = max(1, parse_tc(self.length.text(), self.fps))
        except ValueError:
            n = max(1, round(self.span / (self.percent.value() / 100)))
        if abs(self.span / (self.percent.value() / 100) - n) >= 0.5:
            self.percent.setValue(self.span / n * 100)
        self.length.setText(format_tc(n, self.fps))

    def speed(self) -> Fraction | float:
        v = Fraction(self.percent.value()).limit_denominator(10000) / 100
        v = -v if self.reverse.isChecked() else v
        return float(v)


class TagRow(QWidget):
    """A row of colour buttons."""

    def __init__(self, current: str, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.group = QButtonGroup(self)
        self._names = {}
        for name, value in TAGS.items():
            b = QToolButton(checkable=True)
            b.setFixedSize(24, 22)
            b.setToolTip(name.capitalize())
            b.setAccessibleName(name.capitalize())
            b.setStyleSheet(f"QToolButton {{ background: {value}; border: 2px solid transparent; border-radius: 4px; }}"
                            f"QToolButton:checked, QToolButton:focus {{ border-color: {C['text']}; }}")
            b.setChecked(name == current)
            self.group.addButton(b)
            self._names[b] = name
            lay.addWidget(b)
        lay.addStretch(1)

    def value(self) -> str:
        return self._names.get(self.group.checkedButton(), "teal")


class MarkerDialog(QDialog):
    DELETE = 2

    def __init__(self, marker: Marker, tl: Timeline, offset: int = 0, parent: QWidget | None = None):
        super().__init__(parent)
        self.marker, self.tl, self.offset = marker, tl, offset
        self.setWindowTitle("Marker")
        self.setMinimumWidth(360)
        self.name = QLineEdit(marker.name)
        self.name.setPlaceholderText("Marker")
        self.note = QPlainTextEdit(marker.note)
        self.note.setFixedHeight(72)
        self.note.setTabChangesFocus(True)
        self.at = QLineEdit(format_tc(marker.frame + offset, tl.fps, tl.drop_frame))
        self.length = QLineEdit(format_tc(marker.duration, tl.fps))
        self.tags = TagRow(marker.color)
        form = QFormLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(9)
        for text, w in (("Name", self.name), ("Note", self.note), ("Time", self.at), ("Length", self.length), ("Colour", self.tags)):
            form.addRow(text, w)
        box = _buttons(self, "Save")
        gone = QPushButton("Delete marker")
        gone.setAutoDefault(False)
        gone.clicked.connect(lambda: self.done(self.DELETE))
        box.addButton(gone, QDialogButtonBox.ButtonRole.ResetRole)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 12)
        lay.setSpacing(12)
        lay.addLayout(form)
        lay.addWidget(box)

    def value(self) -> Marker:
        def read(field: QLineEdit, old: int, offset: int, drop: bool) -> int:
            try:
                return max(0, parse_tc(field.text(), self.tl.fps, drop) - offset)
            except ValueError:
                return old

        return replace(self.marker, name=self.name.text().strip(), note=self.note.toPlainText().strip(), color=self.tags.value(),
                       frame=read(self.at, self.marker.frame, self.offset, self.tl.drop_frame), duration=read(self.length, self.marker.duration, 0, False))


ATTRIBUTE_LABELS = {"transform": "Position, scale and rotation", "crop": "Crop", "opacity": "Opacity", "blend": "Blend mode", "fades": "Picture fades",
                    "effects": "Effects", "grade": "Grade", "speed": "Speed", "volume": "Volume", "pan": "Pan", "audio_fades": "Sound fades"}


class AttributesDialog(QDialog):
    last: frozenset[str] = frozenset({"transform", "crop", "opacity", "effects", "grade"})

    def __init__(self, parts, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Paste attributes")
        self.setMinimumWidth(300)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 12)
        lay.setSpacing(6)
        lay.addWidget(QLabel("Take these from the copied clip"))
        lay.addSpacing(4)
        self.boxes = {}
        for part in parts:
            b = QCheckBox(ATTRIBUTE_LABELS.get(part, part.replace("_", " ").capitalize()))
            b.setChecked(part in self.last)
            self.boxes[part] = b
            lay.addWidget(b)
        lay.addSpacing(8)
        lay.addWidget(_buttons(self, "Paste"))

    def value(self) -> frozenset[str]:
        AttributesDialog.last = frozenset(k for k, b in self.boxes.items() if b.isChecked())
        return self.last


class MatchDialog(QDialog):
    """Asked when the first clip does not fit an empty timeline."""

    def __init__(self, item, tl: Timeline, parent: QWidget | None = None):
        super().__init__(parent)
        v = item.video
        self.setWindowTitle("Match the timeline to this clip?")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 12)
        lay.setSpacing(12)
        w, h = upright(v)
        lay.addWidget(QLabel(f"{item.name} is {w} x {h} at {float(v.fps):.5g} frames per second."))
        lay.addWidget(_dim(f"The timeline is {tl.width} x {tl.height} at {float(tl.fps):.5g}. The frame rate cannot change once clips are on it."))
        box = QDialogButtonBox()
        yes = box.addButton("Change the timeline", QDialogButtonBox.ButtonRole.AcceptRole)
        yes.setProperty("role", "primary")
        box.addButton("Keep it as it is", QDialogButtonBox.ButtonRole.RejectRole)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        lay.addWidget(box, 0, Qt.AlignmentFlag.AlignRight)


def upright(v) -> tuple[int, int]:
    return (v.height, v.width) if v.rotation % 180 else (v.width, v.height)


def match_fields(item, tl: Timeline) -> dict | None:
    """What to change so that an empty timeline fits a clip. None when it fits already."""
    v = item.video
    if v is None or item.kind not in ("video", "sequence") or not v.fps:
        return None
    w, h = (x // 2 * 2 for x in upright(v))
    fps = min((f for _t, f in RATES), key=lambda f: abs(float(f) - float(v.fps)))
    if abs(float(fps) - float(v.fps)) > 0.02:
        fps = tl.fps  # an unusual or variable rate: keep the timeline's
    if (w, h, fps) == (tl.width, tl.height, tl.fps):
        return None
    return {"width": w, "height": h, "fps": fps, "drop_frame": tl.drop_frame and can_drop(fps)}
