"""The export settings: a list of presets, everything they set, and what will come out."""

from __future__ import annotations

import os
from dataclasses import replace
from fractions import Fraction

from PySide6.QtCore import QPoint, QSize, Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from ...export import encoders as enc
from ...export import plan, presets
from ...model.timecode import COMMON_RATES, rate_label
from ..dialogs.ask import ask
from ..icons import icon
from ..theme import C, color
from ..widgets.fields import BoolField, ChoiceField, TextField
from ..widgets.number import NumberField
from ..widgets.section import Section
from .service import DEFAULT_NAME, RANGES, ExportCenter

LABEL_W = 92
SIDES = (2160, 1440, 1080, 720, 480)
SHAPES = {(1080, 1920): "Vertical", (1080, 1080): "Square", (1080, 1350): "Portrait 4:5"}
LOUDNESS = ((None, "Leave as mixed"), (-14.0, "-14 LUFS, online video"), (-16.0, "-16 LUFS, podcasts"), (-23.0, "-23 LUFS, European TV"), (-24.0, "-24 LUFS, American TV"))
CHROMA = {"420": "4:2:0, the usual", "422": "4:2:2", "444": "4:4:4, sharpest colour"}
SUBTITLES = (("", "In the picture, as on the timeline"), ("none", "Leave out"), ("soft", "Separate, can be switched on"), ("srt", "SRT file beside it"), ("vtt", "VTT file beside it"))


class Row(QWidget):
    def __init__(self, label: str, *widgets: QWidget, tip: str = ""):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.label = QLabel(label)
        self.label.setProperty("role", "dim")
        self.label.setFixedWidth(LABEL_W)
        lay.addWidget(self.label)
        switch = isinstance(widgets[0], BoolField)
        for w in widgets:
            lay.addWidget(w, 0 if switch or isinstance(w, QToolButton) else 1)
        if switch:
            lay.addStretch(1)
        if tip:
            self.setToolTip(tip)
        for w in widgets:
            w.setAccessibleName(label)


class ExportPanel(QWidget):
    def __init__(self, session, services):
        super().__init__()
        self.session, self.services = session, services
        self.center: ExportCenter = services.exports
        self._loading = False
        self._turn = 0  # the newest check, so late answers of older ones are dropped
        self._ready = False
        self._check = QTimer(self, singleShot=True, interval=120)
        self._check.timeout.connect(self._ask_plan)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        top = QHBoxLayout()
        top.setSpacing(0)
        lay.addLayout(top, 1)
        self.side = self._build_presets()
        top.addWidget(self.side)
        top.addWidget(self._build_form(), 1)
        lay.addWidget(self._build_footer())
        self.center.changed.connect(self._show)
        session.project_changed.connect(self._later)
        session.timeline_changed.connect(lambda _t: self._show())
        session.project_opened.connect(self._show)
        session.playhead_changed.connect(lambda _f: self.center.state.preset == "still" and self._later())
        self.fill_presets()
        self._show()
        services.jobs.run("Looking for encoders", lambda _j: enc.check_all(), lambda _r: self._show(), lambda _m: None, quiet=True, own_thread=True)

    # ---- presets
    def _build_presets(self) -> QWidget:
        box = QWidget()
        box.setFixedWidth(176)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 4, 0, 6)
        lay.setSpacing(4)
        self.list = QListWidget()
        self.list.setIconSize(QSize(16, 16))
        self.list.setAccessibleName("Export presets")
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setTextElideMode(Qt.ElideRight)
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._preset_menu)
        self.list.itemClicked.connect(self._pick)
        self.list.itemActivated.connect(self._pick)
        lay.addWidget(self.list, 1)
        self.save_button = QPushButton("Save as preset...")
        self.save_button.clicked.connect(lambda: self.save_preset())
        row = QHBoxLayout()
        row.setContentsMargins(8, 0, 8, 0)
        row.addWidget(self.save_button)
        lay.addLayout(row)
        return box

    def fill_presets(self) -> None:
        self.list.clear()
        group = ""
        mine = presets.load_mine()
        for p in presets.usable([*mine, *presets.PRESETS.values()]):
            if p.group != group:
                group = p.group
                head = QListWidgetItem(group)
                head.setFlags(Qt.NoItemFlags)
                head.setForeground(QColor(C["text_dim"]))
                head.setSizeHint(QSize(10, 26))
                self.list.addItem(head)
            it = QListWidgetItem(icon(p.icon, 16), p.name)
            it.setData(Qt.UserRole, p.id)
            it.setToolTip(f"{p.name}\n{p.note}" if p.note else p.name)
            it.setSizeHint(QSize(10, 26))
            self.list.addItem(it)
        self.preset_box.set_choices([(p.id, p.name) for p in presets.usable([*mine, *presets.PRESETS.values()])])
        self._mark()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        narrow = self.width() < 480
        self.side.setVisible(not narrow)
        self.preset_box.setVisible(narrow)
        self.keep.setVisible(narrow)

    def _mark(self) -> None:
        self.preset_box.set_value(self.center.state.preset)
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.UserRole) == self.center.state.preset:
                self.list.setCurrentRow(i)
                self.list.scrollToItem(self.list.item(i))
                return
        self.list.setCurrentRow(-1)

    def _pick(self, it: QListWidgetItem) -> None:
        p = presets.find(it.data(Qt.UserRole) or "")
        if p is not None:
            self.use(p)

    def use(self, p: presets.Preset) -> None:
        keep = {} if p.id != "custom" else presets.values_of(self.center.state.settings)
        s = p.settings(**keep) if p.id == "custom" else p.settings()
        self.center.set(preset=p.id, settings=replace(s, title=self.center.state.settings.title))

    def save_preset(self, name: str = "") -> None:
        old = presets.find(self.center.state.preset)
        if not name:
            name, ok = QInputDialog.getText(self, "Save as preset", "Name of the preset", text=old.name if old and old.mine else "")
            if not ok or not name.strip():
                return
        p = presets.save_mine(name, self.center.state.settings)
        self.center.set(preset=p.id)
        self.fill_presets()
        self._show()

    def _preset_menu(self, pos: QPoint) -> None:
        it = self.list.itemAt(pos)
        p = presets.find(it.data(Qt.UserRole) or "") if it else None
        if p is None:
            return
        m = QMenu(self)
        m.addAction("Use", lambda: self.use(p))
        if p.mine:
            m.addAction("Replace with the present settings", lambda: self.save_preset(p.name))
            m.addAction("Rename...", lambda: self._rename(p))
            m.addSeparator()
            m.addAction("Delete", lambda: self._delete(p))
        m.exec(self.list.mapToGlobal(pos))
        m.deleteLater()

    def _rename(self, p: presets.Preset) -> None:
        name, ok = QInputDialog.getText(self, "Rename preset", "Name of the preset", text=p.name)
        if ok and name.strip() and name.strip() != p.name:
            new = presets.save_mine(name, p.settings(), p.note)
            if new.id != p.id:
                presets.delete_mine(p.id)
            if self.center.state.preset == p.id:
                self.center.set(preset=new.id)
            self.fill_presets()

    def _delete(self, p: presets.Preset) -> None:
        presets.delete_mine(p.id)
        if self.center.state.preset == p.id:
            self.center.set(preset="custom")
        self.fill_presets()

    # ---- the form
    def _build_form(self) -> QWidget:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.rows: dict[str, Row] = {}

        def choice(key, label, change, tip="") -> ChoiceField:
            f = ChoiceField()
            f.edited.connect(lambda v, _d: self._edit(change, v))
            self.rows[key] = Row(label, f, tip=tip)
            return f

        def switch(key, label, change, tip="") -> BoolField:
            f = BoolField()
            f.edited.connect(lambda v, _d: self._edit(change, v))
            self.rows[key] = Row(label, f, tip=tip)
            return f

        def number(key, label, change, **kw) -> NumberField:
            f = NumberField(**kw)
            f.edited.connect(lambda v, _d: self._edit(change, v))
            self.rows[key] = Row(label, f)
            return f

        def field(name):
            return lambda s, v: replace(s, **{name: v})

        # what is chosen, and how to get back to it
        head = QWidget()
        h = QHBoxLayout(head)
        h.setContentsMargins(12, 8, 8, 8)
        self.title = QLabel()
        self.title.setWordWrap(True)
        self.title.setTextFormat(Qt.RichText)
        h.addWidget(self.title, 1)
        self.preset_box = ChoiceField()  # stands in for the list when the panel is narrow
        self.preset_box.setAccessibleName("Export preset")
        self.preset_box.edited.connect(lambda v, _d: self.use(presets.find(v)))
        lay.addWidget(self.preset_box)
        lay.setAlignment(self.preset_box, Qt.AlignTop)
        self.preset_box.hide()
        self.keep = QToolButton()
        self.keep.setIcon(icon("save", 16))
        self.keep.setToolTip("Save as preset")
        self.keep.setAccessibleName("Save as preset")
        self.keep.clicked.connect(lambda: self.save_preset())
        self.keep.hide()
        self.reset = QToolButton()
        self.reset.setIcon(icon("reset", 16))
        self.reset.setToolTip("Back to the preset's own settings")
        self.reset.setAccessibleName("Reset to preset")
        self.reset.clicked.connect(lambda: self.use(presets.find(self.center.state.preset)))
        h.addWidget(self.reset, 0, Qt.AlignTop)
        h.addWidget(self.keep, 0, Qt.AlignTop)
        lay.addWidget(head)

        # file
        self.name = TextField(live=True, placeholder=DEFAULT_NAME)
        self.name.edited.connect(lambda v, _d: self.center.set(name=v.strip() or DEFAULT_NAME))
        tokens = QToolButton()
        tokens.setIcon(icon("add", 16))
        tokens.setToolTip("Insert a part that is filled in for each file")
        tokens.clicked.connect(lambda: self._token_menu(tokens))
        self.rows["name"] = Row("Name", self.name, tokens)
        tokens.setAccessibleName("Insert a name part")
        self.folder = TextField(live=False)
        self.folder.edited.connect(lambda v, _d: self.center.set(folder=os.path.expanduser(v.strip())))
        browse = QToolButton()
        browse.setIcon(icon("folder_open", 16))
        browse.setToolTip("Choose a folder")
        browse.clicked.connect(self._browse)
        self.rows["folder"] = Row("Folder", self.folder, browse)
        browse.setAccessibleName("Choose a folder")
        self.span = ChoiceField([(k, v) for k, v in RANGES.items()])
        self.span.edited.connect(lambda v, _d: self.center.set(span=v))
        self.rows["span"] = Row("Range", self.span)
        self.box = choice("box", "Format", self._set_box)
        file = Section("File", "export.file")
        for k in ("name", "folder", "span", "box"):
            file.add(self.rows[k])

        # picture
        self.codec = choice("codec", "Codec", self._set_codec)
        self.profile = choice("profile", "Profile", field("profile"))
        self.size = choice("size", "Size", self._set_size)
        self.w = NumberField(1920, 16, 16384, 2, integer=True, prefix="W")
        self.h = NumberField(1080, 16, 16384, 2, integer=True, prefix="H")
        self.w.edited.connect(lambda v, _d: self._edit(field("width"), v))
        self.h.edited.connect(lambda v, _d: self._edit(field("height"), v))
        self.rows["custom"] = Row("", self.w, self.h)
        self.fit = choice("fit", "Other shape", field("fit"))
        self.fit.set_choices((("fit", "Add bars"), ("fill", "Fill, cut the edges")))
        self.rate = choice("rate", "Frame rate", field("fps"))
        self.quality = choice("quality", "Quality", self._set_quality)
        self.level = number("level", "", field("level"), value=20, lo=0, hi=255, step=1, prefix="Level")
        self.mbps = number("mbps", "", lambda s, v: replace(s, video_bitrate=round(v * 1e6)), value=20, lo=0.1, hi=2000, step=0.5, unit="Mbit/s", soft=(0.5, 200))
        self.alpha = switch("alpha", "Transparency", field("alpha"), "Keep see-through areas instead of black")
        self.picture = Section("Picture", "export.picture", enable=True)
        self.picture.toggled.connect(self._picture_on)
        for k in ("codec", "profile", "size", "custom", "fit", "rate", "quality", "level", "mbps", "alpha"):
            self.picture.add(self.rows[k])

        # sound
        self.sound_codec = choice("sound", "Codec", field("audio_codec"))
        self.kbps = choice("kbps", "Bit rate", field("audio_bitrate"))
        self.kbps.set_choices([(k * 1000, f"{k} kbit/s") for k in (64, 96, 128, 160, 192, 256, 320)])
        self.hz = choice("hz", "Sample rate", field("sample_rate"))
        self.channels = choice("channels", "Channels", field("channels"))
        self.channels.set_choices(((2, "Stereo"), (1, "Mono")))
        self.loud = choice("loud", "Loudness", field("loudness"), "Measures the whole mix first, then sets its level")
        self.loud.set_choices(LOUDNESS)
        self.sound = Section("Sound", "export.sound", enable=True)
        self.sound.toggled.connect(self._sound_on)
        for k in ("sound", "kbps", "hz", "channels", "loud"):
            self.sound.add(self.rows[k])

        # extras
        self.film_title = TextField(placeholder="None", live=True)
        self.film_title.edited.connect(lambda v, _d: self._edit(field("title"), v))
        self.rows["title"] = Row("Title", self.film_title, tip="Written in the file, some players show it")
        self.subs = choice("subs", "Subtitles", field("subtitles"))
        self.chapters = switch("chapters", "Chapters", field("chapters"), "One for each timeline marker")
        self.tc = switch("tc", "Timecode", field("timecode"), "Write the timeline's timecode in the file")
        self.extras = Section("Extras", "export.extras", open_=False)
        for k in ("title", "subs", "chapters", "tc"):
            self.extras.add(self.rows[k])

        # advanced
        self.encoder = choice("encoder", "Encoder", field("video_codec"), "Automatic uses the graphics chip when it can make this format, else software")
        self.speed = choice("speed", "Speed", field("speed"))
        self.speed.set_choices([(k, enc.SPEED_LABELS[k]) for k in enc.SPEEDS])
        self.depth = choice("depth", "Colour depth", field("bit_depth"))
        self.chroma = choice("chroma", "Colour detail", field("chroma"))
        self.key = choice("key", "Key frames", field("keyframe_seconds"), "Closer together is quicker to jump around in, further apart is smaller")
        self.key.set_choices(((0.0, "Automatic"), (0.5, "Every half second"), (1.0, "Every second"), (2.0, "Every 2 seconds"), (5.0, "Every 5 seconds")))
        self.full = switch("full", "Full range", field("full_range"), "For special uses. Most players expect this off")
        self.dither = switch("dither", "Hide banding", field("dither"), "Adds very fine noise to smooth skies and gradients, for a slightly larger file")
        self.advanced = Section("Advanced", "export.advanced", open_=False)
        for k in ("encoder", "speed", "depth", "chroma", "key", "full", "dither"):
            self.advanced.add(self.rows[k])
        for s in (file, self.picture, self.sound, self.extras, self.advanced):
            lay.addWidget(s)
        lay.addStretch(1)
        area.setWidget(body)
        return area

    def _build_footer(self) -> QWidget:
        box = QWidget()
        box.setObjectName("exportFooter")
        box.setStyleSheet(f"#exportFooter {{ border-top: 1px solid {C['line']}; }}")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(12, 8, 12, 10)
        lay.setSpacing(4)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.guess = QLabel()
        self.guess.setProperty("role", "dim")
        self.guess.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.guess.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.warning = QLabel()
        self.warning.setWordWrap(True)
        self.anyway = QCheckBox("Export without the missing files")
        self.anyway.toggled.connect(lambda on: self._edit(lambda s, v: replace(s, skip_missing=v), on))
        for w in (self.summary, self.guess, self.warning, self.anyway):
            lay.addWidget(w)
        row = QHBoxLayout()
        row.setContentsMargins(0, 4, 0, 0)
        row.addStretch(1)
        self.add_button = QPushButton("Add to queue")
        self.add_button.clicked.connect(lambda: self.go(False))
        self.now_button = QPushButton("Export now")
        self.now_button.setProperty("role", "primary")
        self.now_button.clicked.connect(lambda: self.go(True))
        row.addWidget(self.add_button)
        row.addWidget(self.now_button)
        lay.addLayout(row)
        for w in (self.summary, self.warning, self.anyway):
            w.hide()
        self.guess.setText("Checking")
        self.add_button.setEnabled(False)
        self.now_button.setEnabled(False)
        return box

    # ---- changes from the form
    def _edit(self, change, value) -> None:
        if not self._loading:
            self.center.set(settings=change(self.center.state.settings, value))

    def _set_box(self, s, box: str):
        c = enc.CONTAINERS[box]
        old = enc.container(s.container)
        video, sound = s.video_codec, s.audio_codec
        if not c.video:
            video = ""
        elif not video or enc.find(video)[0].id not in c.video:
            video = c.video[0]
        if not c.sound:
            sound = ""
        elif sound and enc.find_sound(sound).id not in c.sound or not sound and not old.sound:
            sound = c.sound[0]
        s = replace(s, container=box, video_codec=video, audio_codec=sound, level=None)
        return replace(s, subtitles="" if s.subtitles == "soft" and not c.subtitles else s.subtitles, profile="" if video and video != s.video_codec else s.profile)

    def _set_codec(self, s, codec: str):
        c = enc.CODECS[codec]
        return replace(s, video_codec=codec, profile=c.profiles[min(2, len(c.profiles) - 1)][0] if c.profiles else "", level=None)

    def _set_size(self, s, v: str):
        kind, _, what = v.partition(":")
        if kind == "side":
            return replace(s, width=0, height=0, short_side=int(what))
        if kind == "size":
            w, h = (int(x) for x in what.split("x"))
            return replace(s, width=w, height=h, short_side=0)
        tl = self.session.timeline
        if kind == "custom" and tl is not None:
            w, h = plan.output_size(tl, s)
            if (w, h) in SHAPES:
                w += 2  # else the choice would jump back to the named size
            return replace(s, width=w, height=h, short_side=0)
        return replace(s, width=0, height=0, short_side=0)

    def _set_quality(self, s, v: str):
        if v == "bitrate":
            tl = self.session.timeline
            guess = 20_000_000
            if tl is not None and s.video_codec:
                w, h = plan.output_size(tl, s)
                guess = enc.video_bits_per_second(enc.find(s.video_codec)[0], w, h, float(s.fps or tl.fps), s.quality, "", (8, "420", False))
            return replace(s, video_bitrate=max(500_000, round(guess / 500_000) * 500_000), level=None)
        if v == "level":
            e = self._encoder(s)
            return replace(s, video_bitrate=0, level=float(e.levels[enc.QUALITIES.index(s.quality)]) if e else None)
        return replace(s, quality=v, level=None, video_bitrate=0)

    def _picture_on(self, on: bool) -> None:
        s = self.center.state.settings
        c = enc.container(s.container)
        if on and not c.video:
            self._edit(self._set_box, "mp4")
        else:
            self._edit(lambda s, v: replace(s, video_codec=v), c.video[0] if on else "")

    def _sound_on(self, on: bool) -> None:
        c = enc.container(self.center.state.settings.container)
        self._edit(lambda s, v: replace(s, audio_codec=v), c.sound[0] if on and c.sound else "")

    def _token_menu(self, button: QToolButton) -> None:
        m = QMenu(self)
        for token, what in presets.TOKENS.items():
            m.addAction(what, lambda t=token: self._insert(t))
        m.exec(button.mapToGlobal(QPoint(0, button.height())))
        m.deleteLater()

    def _insert(self, token: str) -> None:
        self.name.edit.insert(token)
        self.center.set(name=self.name.value().strip() or DEFAULT_NAME)

    def _browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Folder for exports", self.center.folder())
        if d:
            self.center.set(folder=d)

    # ---- showing the state
    def _encoder(self, s) -> enc.Encoder | None:
        """The one encoder a level would mean, or None while Automatic could pick either of several."""
        if not s.video_codec:
            return None
        codec, e = enc.find(s.video_codec)
        if e is None:
            have = enc.available(codec.id)
            e = have[0] if len(have) == 1 else None
        return e

    def _show(self) -> None:
        st, tl = self.center.state, self.session.timeline
        s = st.settings
        box = enc.container(s.container)
        self._loading = True
        try:
            p = presets.find(st.preset)
            changed = p is not None and p.id != "custom" and presets.values_of(replace(s, skip_missing=False)) != presets.values_of(p.settings())
            name = p.name if p else "Custom"
            note = "Changed from the preset" if changed else p.note if p else ""
            self.title.setText(f"<b>{_html(name)}</b><br><span style='color:{C['text_dim']}'>{_html(note)}</span>")
            self.reset.setVisible(changed)
            self._mark()
            if not self.name.busy:
                self.name.set_value("" if st.name == DEFAULT_NAME else st.name)
                self.name.edit.setCursorPosition(0)
                self.name.edit.setPlaceholderText(presets.fill_name(DEFAULT_NAME, self.session.project, tl, s) if tl else "")
            if not self.folder.busy:
                self.folder.set_value(self.center.folder())
            self.folder.edit.setToolTip(self.center.folder())
            self.span.set_value(st.span)
            self.box.set_choices([(c.id, c.label) for c in enc.CONTAINERS.values() if any(enc.available(v) for v in c.video) or (not c.video and c.sound)])
            self.box.set_value(box.id)
            visible = {k: True for k in self.rows}
            visible["span"] = st.preset != "still"

            codec, chosen = enc.find(s.video_codec) if s.video_codec and box.video else (None, None)
            self.picture.setVisible(bool(box.video))
            self.picture.set_enabled_state(codec is not None)
            self.picture.switch.setVisible(bool(box.sound))
            if codec is not None:
                self._show_picture(s, tl, box, codec, chosen, visible)
            else:
                visible |= dict.fromkeys(("codec", "profile", "size", "custom", "fit", "rate", "quality", "level", "mbps", "alpha"), False)
            for k in ("encoder", "speed", "depth", "chroma", "key", "full", "dither"):
                visible[k] = visible[k] and codec is not None

            self.sound.setVisible(bool(box.sound))
            self.sound.set_enabled_state(bool(s.audio_codec))
            self.sound.switch.setVisible(bool(box.video))
            a = enc.find_sound(s.audio_codec) if s.audio_codec else None
            self.sound_codec.set_choices([(c, enc.SOUND[c].label) for c in box.sound])
            self.sound_codec.set_value(a.id if a else None) if a else None
            if a and a.lossy:
                self.kbps.set_value(s.audio_bitrate or a.bit_rate)
            rates = [r for r in (44100, 48000, 88200, 96000) if a and (not a.rates or r in a.rates)]
            self.hz.set_choices([(0, f"Same as timeline ({tl.sample_rate / 1000:g} kHz)" if tl else "Same as timeline"), *((r, f"{r / 1000:g} kHz") for r in rates)])
            self.hz.set_value(s.sample_rate)
            self.channels.set_value(s.channels)
            self.loud.set_value(s.loudness)
            visible |= dict.fromkeys(("sound", "kbps", "hz", "channels", "loud"), a is not None)
            visible["kbps"] = a is not None and a.lossy
            visible["loud"] = a is not None

            if not self.film_title.busy:
                self.film_title.set_value(s.title)
            has_subs = tl is not None and any(t.kind == "subtitle" and t.clips for t in tl.tracks)
            self.subs.set_choices([x for x in SUBTITLES if x[0] != "soft" or box.subtitles])
            self.subs.set_value(s.subtitles)
            self.chapters.set_value(s.chapters)
            self.tc.set_value(s.timecode)
            pictures = codec is not None and codec.id in enc.PICTURES
            visible["title"] = not pictures and box.id not in ("gif", "webp")
            visible["subs"] = has_subs and codec is not None and not pictures
            visible["chapters"], visible["tc"] = box.chapters, box.timecode and codec is not None
            self.extras.setVisible(any(visible[k] for k in ("title", "subs", "chapters", "tc")))
            self.advanced.setVisible(any(visible[k] for k in ("encoder", "speed", "depth", "chroma", "key", "full", "dither")))
            for k, on in visible.items():
                self.rows[k].setVisible(on)
            self.anyway.setChecked(s.skip_missing)
        finally:
            self._loading = False
        self._later()

    def _show_picture(self, s, tl, box, codec, chosen, visible) -> None:
        self.codec.set_choices([(c, enc.CODECS[c].label) for c in box.video if enc.available(c)])
        self.codec.set_value(codec.id)
        self.codec.setToolTip(codec.note)
        visible["codec"] = len(box.video) > 1
        self.profile.set_choices([(p[0], p[1]) for p in codec.profiles])
        if codec.profiles:
            self.profile.set_value(s.profile or codec.profiles[min(2, len(codec.profiles) - 1)][0])
        visible["profile"] = bool(codec.profiles)

        tw, th = (tl.width, tl.height) if tl else (1920, 1080)
        shape = replace(s, width=0, height=0)
        sizes = [("timeline", f"Same as timeline, {tw} x {th}")]
        for side in SIDES:
            w, h = plan.output_size(tl, replace(shape, short_side=side)) if tl else (side * 16 // 9, side)
            sizes.append((f"side:{side}", f"{'4K' if side == 2160 else f'{side}p'}, {w} x {h}"))
        sizes += [(f"size:{w}x{h}", f"{label}, {w} x {h}") for (w, h), label in SHAPES.items()]
        self.size.set_choices([*sizes, ("custom", "Custom")])
        custom = False
        if s.width and s.height:
            custom = (s.width, s.height) not in SHAPES
            self.size.set_value("custom" if custom else f"size:{s.width}x{s.height}")
            self.w.set_value(s.width)
            self.h.set_value(s.height)
        else:
            self.size.set_value(f"side:{s.short_side}" if s.short_side else "timeline")
        visible["custom"] = custom
        w, h = plan.output_size(tl, s) if tl else (tw, th)
        f = plan.framing(tl, w, h, "fit") if tl else None
        visible["fit"] = f is not None and (f.rw < f.w or f.rh < f.h)
        self.fit.set_value(s.fit)

        rates = [(None, f"Same as timeline ({rate_label(tl.fps)})" if tl else "Same as timeline")]
        rates += [(r, label) for label, r in COMMON_RATES if codec.id not in ("gif", "webp") or r <= 50]
        if codec.id in ("gif", "webp"):
            rates[1:1] = [(Fraction(n), str(n)) for n in (10, 12, 15, 20)]
        self.rate.set_choices(rates)
        self.rate.set_value(s.fps)

        exact = self._encoder(s)
        q = [(k, enc.QUALITY_LABELS[k]) for k in enc.QUALITIES]
        if exact is not None and exact.range_hint:
            q.append(("level", "Exact level"))
        if not codec.fixed_rate and codec.id not in ("jpeg", "webp", "mjpeg"):
            q.append(("bitrate", "Bit rate"))
        self.quality.set_choices(q)
        how = "bitrate" if s.video_bitrate else "level" if s.level is not None else s.quality
        self.quality.set_value(how)
        visible["quality"] = not codec.fixed_rate
        visible["level"], visible["mbps"] = visible["quality"] and how == "level", visible["quality"] and how == "bitrate"
        if s.level is not None:
            self.level.set_value(s.level)
        self.level.setToolTip(exact.range_hint if exact else "")
        self.rows["level"].label.setText(exact.range_hint if exact else "")
        self.mbps.set_value(s.video_bitrate / 1e6 or 20)
        self.alpha.set_value(s.alpha)
        visible["alpha"] = not codec.profiles and enc.keeps_alpha(codec.id, box.id)

        have = enc.available(codec.id)
        best = enc.choose(codec, plan.picked_format(codec, s, box.id), True) if enc.checked(codec.encoders[0]) is not None else None
        self.encoder.set_choices([(codec.id, f"Automatic ({best.label})" if best else "Automatic"), *((e.id, e.label) for e in have)])
        self.encoder.set_value(s.video_codec if chosen is None or chosen in have else codec.id)
        visible["encoder"] = len(have) > 1
        self.speed.set_value(s.speed)
        visible["speed"] = any(e.speeds[0] for e in ([chosen] if chosen else have))
        formats = {k for e in ([chosen] if chosen else have) for k in e.formats}
        key = plan.picked_format(codec, s, box.id)
        depths = sorted({k[0] for k in formats})
        self.depth.set_choices([(d, f"{d} bit") for d in depths])
        self.depth.set_value(key[0])
        visible["depth"] = len(depths) > 1 and not codec.profiles
        kinds = [c for c in CHROMA if (key[0], c, key[2]) in formats]
        self.chroma.set_choices([(c, CHROMA[c]) for c in kinds])
        self.chroma.set_value(key[1])
        visible["chroma"] = len(kinds) > 1 and not codec.profiles
        self.key.set_value(s.keyframe_seconds)
        visible["key"] = not codec.intra and codec.id != "webp"
        self.full.set_value(s.full_range)
        visible["full"] = codec.matrix == "bt709" and codec.id not in ("gif", "png", "tiff")
        self.dither.set_value(s.dither)
        visible["dither"] = key[0] == 8 and codec.id != "gif"

    # ---- what will come out
    def _later(self, *_a) -> None:
        self._check.start()

    def _ask_plan(self) -> None:
        """Checks touch the disk and may open an encoder, so they run in a thread."""
        self._turn += 1
        turn, project, tid = self._turn, self.session.project, self.session.timeline_id
        jobs = self.center.plan()
        if not jobs:
            self._answer(turn, None, "There is nothing in this range to export." if self.center.has_content() else "The timeline is empty.")
            return

        def work(_job):
            first, total, seconds, missing, off, error = None, 0, 0.0, [], [], ""
            for _name, s in jobs:
                try:
                    j = plan.prepare(project, tid, s, allow_missing=True)
                except (plan.ExportError, ValueError) as e:
                    error = str(e)
                    break
                first = first or j
                total += plan.estimate_bytes(j)
                seconds += j.seconds
                missing += plan.missing_media(project, j.timeline, j.start, j.end)
                if j.codec:
                    off += plan.grades_off(project, j.timeline, j.start, j.end)
            return first, total, seconds, list(dict.fromkeys(missing)), error, off

        self.services.jobs.run("Checking the export", work, lambda r: self._answer(turn, r), lambda m: self._answer(turn, None, m), quiet=True, own_thread=True)

    def _answer(self, turn: int, result, trouble: str = "") -> None:
        if not isValid(self) or turn != self._turn:  # the window may be gone by now
            return
        jobs = self.center.plan()
        first, total, seconds, missing, error, off = result or (None, 0, 0.0, [], trouble, [])
        skip = self.center.state.settings.skip_missing
        self.summary.setText(_describe(first) if first else "")
        self.summary.setVisible(first is not None)
        if first:
            name = os.path.basename(jobs[0][1].path) if len(jobs) == 1 else f"{len(jobs)} files"
            self.guess.setText(f"{name}, {plan.duration_text(seconds)}, about {plan.size_text(total)}")
        self.guess.setVisible(first is not None)
        text = error
        if not error and missing:
            text = f"{len(missing)} media file{'s are' if len(missing) > 1 else ' is'} missing: {_names([os.path.basename(m) for m in missing])}."
        if not error and off:
            note = f"The grade is turned off on {_names(list(dict.fromkeys(off)))}, and the export leaves it out too."
            text = f"{text}\n{note}" if text else note
        self.warning.setText(text)
        self.warning.setStyleSheet(f"color: {color('danger' if error and result else 'accent').name()};")
        self.warning.setVisible(bool(text))
        self.anyway.setVisible(bool(missing) and not error)
        self._ready = first is not None and not error and (skip or not missing)
        self.add_button.setEnabled(self._ready)
        self.now_button.setEnabled(self._ready)

    def go(self, now: bool) -> None:
        if not self._ready:
            return
        there = [s.path for _n, s in self.center.plan() if os.path.exists(s.path) and s.path not in self.center.queue.paths()]
        keep = True
        if there:
            what = os.path.basename(there[0]) if len(there) == 1 else f"{len(there)} of these files"
            answer = ask(self, f"{what} {'is' if len(there) == 1 else 'are'} already there", "Replacing cannot be undone. Keeping both adds a number to the new name.",
                         [("both", "Keep both"), ("replace", "Replace"), ("cancel", "Cancel")])
            if answer == "cancel":
                return
            keep = answer == "both"
        self.center.submit(now, keep)


def _names(items: list[str]) -> str:
    return ", ".join(items[:3]) + (f" and {len(items) - 3} more" if len(items) > 3 else "")


def _html(t: str) -> str:
    return t.replace("&", "&amp;").replace("<", "&lt;")


def _describe(j: plan.Job) -> str:
    out = []
    if j.codec:
        out += [f"{j.framing.w} x {j.framing.h}", f"{rate_label(j.fps)} fps"]
        profile = next((p[1] for p in j.codec.profiles if p[0] == j.settings.profile), "")
        out.append(f"{j.codec.label} {profile}".strip().split(",")[0] + (f" by {j.encoder.label}" if j.encoder.hardware else ""))
        if j.key[0] > 8:
            out.append(f"{j.key[0]} bit")
    if j.sound:
        out.append(f"{j.sound.label.split(',')[0]} sound")
    return ", ".join(out)


def create(session, services) -> QWidget:
    return ExportPanel(session, services)
