"""The windows behind the Sound menu: normalise, duck, and recording a voice."""

from __future__ import annotations

import statistics
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QStandardPaths, Qt, QTimer
from PySide6.QtWidgets import QCheckBox, QGridLayout, QLabel, QProgressBar, QWidget

from ... import APP_NAME
from ...audio import ops as sound
from ...audio.device import AudioIn, input_devices
from ...audio.mixer import frame_to_sample
from ...audio.recording import write_wav
from ...config import data_dir
from ...media.probe import probe
from ...model import ops
from ..dialogs.base import Dialog, Form, dim
from ..widgets import BoolField, ChoiceField, NumberField
from .loudness import clock


class NormaliseDialog(Dialog):
    """Brings the selected clips to a loudness or a peak level through their own clip gain."""

    def __init__(self, session, services, parent: QWidget | None = None):
        super().__init__(parent, "Normalise clips", 460)
        self.session, self.services = session, services
        tl = session.timeline
        self.ids = [c.id for t in tl.audio_tracks() if not t.locked for c in t.clips if c.id in session.selection]
        n = len(self.ids)
        self.body.addWidget(dim(f"Changes the level of {n} selected clip{'s' if n != 1 else ''}. Track and master levels stay as they are."))
        form = Form(120, 250)
        self.mode = ChoiceField((("loudness", "Loudness"), ("peak", "Highest peak")), "loudness")
        self.mode.edited.connect(lambda v, _d: self._mode(v))
        self.target = NumberField(-16.0, -40.0, 0.0, 0.5, "LUFS")
        self.together = BoolField(False)
        form.row("Measure by", self.mode)
        form.row("Bring to", self.target)
        form.row("Move all alike", self.together, "Keeps the balance between the clips. The loudest one lands on the target.")
        self.body.addWidget(form)
        self.button("Cancel", self.reject)
        self.go = self.button("Normalise", self.run, primary=True)

    def _mode(self, m: str) -> None:
        self.target.unit = "LUFS" if m == "loudness" else "dBTP"
        self.target.set_value(-16.0 if m == "loudness" else -3.0)
        self.target.update()

    def run(self):
        project, tid, ids = self.session.project, self.session.timeline_id, self.ids
        mode, target, together = self.mode.value(), self.target.value(), self.together.value()
        mixer, session, services = self.services.mixer, self.session, self.services

        def work(job):
            return sound.measure_clips(project, tid, ids, mixer, job.report, lambda: job.cancelled)

        def done(levels: dict) -> None:
            gains = sound.normalise_gains(levels, mode, target, together)
            if not gains:
                services.notify("The selected clips are silent, so there is nothing to normalise.", "info")
            elif session.timeline_id == tid:
                session.edit_timeline("Normalise clips", lambda tl: sound.add_clip_gain(tl, gains))

        self.accept()
        return services.jobs.run("Measuring clips", work, done)


class DuckDialog(Dialog):
    """Writes level keyframes that lower one track while others have sound."""

    def __init__(self, session, services, parent: QWidget | None = None):
        super().__init__(parent, "Duck music under speech", 480)
        self.session, self.services = session, services
        tracks = [t for t in session.timeline.audio_tracks() if t.clips]
        self.body.addWidget(dim("Listens to the speech tracks and writes level keyframes on the music track, which you can change afterwards. "
                                "Level keyframes already on that track are replaced."))
        form = Form(120, 250)
        self.music = ChoiceField([(t.id, t.name) for t in tracks if not t.locked])
        if self.music.count():
            named = next((i for i in range(self.music.count()) if "music" in self.music.itemText(i).lower()), self.music.count() - 1)
            self.music.setCurrentIndex(named)
        self.music.edited.connect(lambda _v, _d: self._sync())
        form.row("Lower", self.music)
        box = QWidget()
        grid = QGridLayout(box)
        grid.setContentsMargins(0, 2, 0, 2)
        grid.setHorizontalSpacing(14)
        self.speech = {}
        for i, t in enumerate(tracks):
            c = self.speech[t.id] = QCheckBox(box.fontMetrics().elidedText(t.name, Qt.ElideRight, 130))
            c.setToolTip(t.name)
            grid.addWidget(c, i // 2, i % 2)
        if tracks:
            self.speech[tracks[0].id].setChecked(True)
        form.field_width = 330
        form.row("While these speak", box)
        form.field_width = 120
        self.amount = NumberField(12.0, 1.0, 40.0, 0.5, "dB")
        self.threshold = NumberField(-40.0, -70.0, 0.0, 0.5, "dB")
        self.down = NumberField(0.25, 0.02, 5.0, 0.01, "s")
        self.up = NumberField(0.8, 0.02, 10.0, 0.01, "s")
        form.row("Turn down by", self.amount)
        form.row("Speech is over", self.threshold)
        form.row("Fade down", self.down)
        form.row("Fade back", self.up)
        self.body.addWidget(form)
        self.button("Cancel", self.reject)
        self.go = self.button("Write keyframes", self.run, primary=True)
        for c in self.speech.values():
            c.toggled.connect(lambda _on: self._sync())
        self._sync()

    def _sources(self) -> list[str]:
        return [i for i, c in self.speech.items() if c.isChecked() and i != self.music.value()]

    def _sync(self) -> None:
        for i, c in self.speech.items():
            c.setEnabled(i != self.music.value())
        self.go.setEnabled(bool(self.music.value()) and bool(self._sources()))

    def run(self):
        project, tid, session, services = self.session.project, self.session.timeline_id, self.session, self.services
        music, ids = self.music.value(), self._sources()
        threshold, amount, down, up = self.threshold.value(), self.amount.value(), self.down.value(), self.up.value()

        def work(job):
            return sound.speech_parts(project, tid, ids, services.mixer, threshold=threshold, progress=job.report, cancelled=lambda: job.cancelled)

        def done(parts) -> None:
            if not parts:
                services.notify("No speech was found over that level. Try a lower one.", "info")
            elif session.timeline_id == tid:
                session.edit_timeline("Duck music", lambda tl: sound.duck_track(tl, music, parts, amount, down, up))

        self.accept()
        return services.jobs.run("Listening for speech", work, done)


class InputMeter(QProgressBar):
    def __init__(self):
        super().__init__()
        self.setRange(0, 100)
        self.setTextVisible(False)
        self.setFixedHeight(8)

    def feed(self, level: float) -> None:
        db = 20 * np.log10(max(level, 1e-5))
        self.setValue(max(round((db + 60) / 60 * 100), self.value() - 6, 0))


class VoiceRecorder(Dialog):
    """Records while the timeline plays, then puts the take on a track where it was spoken."""

    def __init__(self, session, services, parent: QWidget | None = None, make_input=AudioIn):
        super().__init__(parent, "Record voice", 460)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.session, self.services, self._make = session, services, make_input
        self.input: AudioIn | None = None
        self.state = "idle"  # "idle" "count" "recording"
        self._pairs: list[tuple[float, int]] = []
        self._start = 0
        self._count = 0
        form = Form(110, 290)
        self.device = ChoiceField()
        self.track = ChoiceField()
        self.countdown = BoolField(True)
        self.quiet = BoolField(True)
        form.row("Microphone", self.device)
        form.row("Put it on", self.track)
        form.row("Count down first", self.countdown)
        form.row("Mute the timeline", self.quiet, "Turn this off only with headphones on, or the recording picks up the speakers.")
        self.form = form
        self.body.addWidget(form)
        self.meter = InputMeter()
        self.body.addWidget(self.meter)
        self.text = QLabel()
        self.text.setAlignment(Qt.AlignCenter)
        self.text.setMinimumHeight(34)
        self.text.setStyleSheet("font-size: 18px; font-weight: 600;")
        self.body.addWidget(self.text)
        self.again = self.button("Look for microphones", self._look, left=True)
        self.button("Close", self.close)
        self.go = self.button("Record", self.toggle, primary=True)
        self._timer = QTimer(self, interval=40)
        self._timer.timeout.connect(self._tick)
        self._second = QTimer(self, interval=1000)
        self._second.timeout.connect(self._counted)
        self._fill(input_devices())
        self._tracks()
        session.project_changed.connect(self._changed)
        self._say()

    # ---- choices
    def _look(self) -> None:
        self._fill(input_devices(rescan=not self.services.player.playing))

    def _fill(self, devices) -> None:
        if self._make is not AudioIn:
            devices = devices or [type("D", (), {"name": "Microphone"})]
        self.device.set_choices([(None, "The system's microphone")] + [(d.name, d.name) for d in devices] if devices else [(None, "None found")])
        self.device.setCurrentIndex(0)
        self.have = bool(devices)
        self._say()

    def _changed(self, _old, _new) -> None:
        if self.state == "idle":
            self._tracks()

    def _tracks(self) -> None:
        tl = self.session.timeline
        now = self.track.value()
        self.track.set_choices([("", "A new track")] + [(t.id, t.name) for t in tl.audio_tracks() if not t.locked] if tl else [("", "A new track")])
        self.track.set_value(now if now is not None and tl and (now == "" or tl.track(now)) else "")

    def _say(self) -> None:
        if not hasattr(self, "go"):
            return
        if self.state == "idle":
            self.text.setText("" if self.have else "No microphone was found")
        self.go.setText("Record" if self.state == "idle" else "Stop")
        self.go.setEnabled(self.have)
        self.form.setEnabled(self.state == "idle")
        self.again.setEnabled(self.state == "idle")

    # ---- recording
    def toggle(self) -> None:
        if self.state == "idle":
            self.begin()
        else:
            self.stop()

    def begin(self) -> None:
        tl = self.session.timeline
        if tl is None:
            return
        self.input = self._make(rate=tl.sample_rate, device=self.device.value())
        try:
            self.input.start()
        except RuntimeError as e:
            self.input = None
            self.text.setText("")
            self.services.notify(str(e))
            return
        self.services.player.pause()
        self._start = self.session.playhead
        self._timer.start()
        if self.countdown.value():
            self.state, self._count = "count", 3
            self.text.setText("3")
            self._second.start()
        else:
            self._roll()
        self._say()

    def _counted(self) -> None:
        self._count -= 1
        if self._count > 0:
            self.text.setText(str(self._count))
        else:
            self._second.stop()
            self._roll()

    def _output(self):
        s = self.services.player.sound
        return s.device if s is not None else None

    def _roll(self) -> None:
        self.state, self._pairs = "recording", []
        self._began = time.perf_counter()
        out, tl = self._output(), self.session.timeline
        if out is not None:
            self._volume, out.volume = out.volume, 0.0 if self.quiet.value() else out.volume
        if self.session.playhead < tl.duration - 1:
            self.services.player.play(1.0)
        self._say()

    def _tick(self) -> None:
        if self.input is None:
            return
        self.meter.feed(self.input.level)
        if self.state != "recording":
            return
        self.text.setText(clock(time.perf_counter() - self._began))
        player, tl = self.services.player, self.session.timeline
        out = self._output()
        if player.playing and out is not None and out.running:
            at = out.position()
            if at > frame_to_sample(self._start, tl):
                self._pairs.append((time.perf_counter(), at))

    def _late(self, rate: int) -> float:
        """Seconds recorded before the sound of the first frame was heard."""
        first = self.input.first_at
        if first is None:
            return 0.0
        start = frame_to_sample(self._start, self.session.timeline)
        if self._pairs:
            zero = statistics.median(t - (at - start) / rate for t, at in self._pairs)
        else:
            zero = self._began
        return max(0.0, zero - first)

    def stop(self) -> None:
        """End the take and put it on the timeline."""
        was, self.state = self.state, "idle"
        self._timer.stop()
        self._second.stop()
        self.meter.setValue(0)
        if self.input is None:
            return self._say()
        x = self.input.stop()
        self.services.player.pause()
        out = self._output()
        if was == "recording" and out is not None:
            out.volume = self._volume
        if was == "recording" and len(x):
            self._keep(x, self._late(self.input.rate))
        self.input = None
        self._say()

    def folder(self) -> Path:
        if self.session.path:
            return Path(self.session.path).parent / "Recordings"
        music = QStandardPaths.writableLocation(QStandardPaths.MusicLocation)
        return Path(music) / f"{APP_NAME} recordings" if music else data_dir() / "recordings"

    def _keep(self, x: np.ndarray, late: float) -> None:
        tl, rate = self.session.timeline, self.input.rate
        if len(x) / rate - late < 2 / float(tl.fps):
            return
        try:
            folder = self.folder()
            folder.mkdir(parents=True, exist_ok=True)
            n = 1
            while (path := folder / f"Voice {n}.wav").exists():
                n += 1
            write_wav(path, x, rate)
            item = probe(path)
        except (OSError, ValueError) as e:
            self.services.notify(f"The recording could not be saved: {e}", "error")
            return
        clip = sound.recording_clip(item.id, path.stem, self._start, len(x) / rate, late, tl)
        to, at, tid = self.track.value(), self._start, tl.id
        def go(p):
            t = p.timeline(tid)
            target = t.track(to) if to else None
            if target is None or target.locked:
                t = ops.add_track(t, "audio")
                target = t.audio_tracks()[-1]
            t = ops.overwrite(t, {target.id: [clip]}, at)
            return replace(p, media=(*p.media, item)).with_timeline(t)

        self.session.apply("Record voice", go)
        self.session.set_selection([clip.id])
        self.session.set_playhead(at)
        self.text.setText(f"Kept as {path.stem}")

    def closeEvent(self, e) -> None:
        if self.state != "idle":
            self.stop()
        super().closeEvent(e)

    def reject(self) -> None:  # Escape
        self.close()

