"""Makes a multicam clip from the clips selected in the library, lined up by sound, timecode or start."""

from __future__ import annotations

from fractions import Fraction

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QRadioButton,
    QVBoxLayout,
)

from ...model import ops

RATE = 8000  # samples a second are plenty to line sound up


class MulticamDialog(QDialog):
    def __init__(self, items, name: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("New multicam clip")
        self.setMinimumWidth(380)
        self.name = QLineEdit(name)
        self.name.selectAll()
        form = QFormLayout()
        form.setHorizontalSpacing(16)
        form.addRow("Name", self.name)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 12)
        lay.setSpacing(8)
        lay.addLayout(form)
        lay.addSpacing(4)
        lay.addWidget(QLabel(f"Line up {len(items)} clips by"))
        sound = sum(1 for m in items if m.audio) > 1
        coded = any(m.start_timecode not in ("", "00:00:00:00") for m in items)
        self.ways = {"sound": QRadioButton("Their sound"), "timecode": QRadioButton("Their timecode"), "start": QRadioButton("Their first frames")}
        self.ways["sound"].setEnabled(sound)
        self.ways["sound"].setToolTip("Finds the same sound in every recording" if sound else "At least two of the clips need sound")
        self.ways["timecode"].setEnabled(coded)
        self.ways["timecode"].setToolTip("For cameras whose clocks were set together" if coded else "None of the clips carry a timecode")
        for w in self.ways.values():
            lay.addWidget(w)
        self.ways["sound" if sound else "timecode" if coded else "start"].setChecked(True)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        ok = box.button(QDialogButtonBox.StandardButton.Ok)
        ok.setText("Create")
        ok.setProperty("role", "primary")
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        lay.addSpacing(8)
        lay.addWidget(box)

    def way(self) -> str:
        return next(k for k, w in self.ways.items() if w.isChecked())


def build(ctrl, items, name: str, way: str) -> None:
    """Find the offsets (on a worker when sound has to be read) and put the clip at the playhead."""
    if way == "sound":
        audio, media = ctrl.services.audio, [(m.path, m.audio is not None) for m in items]

        def work(job):
            signals = []
            for i, (path, has) in enumerate(media):
                job.check()
                job.report(i / (len(media) + 1), "Reading sound")
                signals.append(audio.samples(path, RATE) if has else [0.0])
            job.report(len(media) / (len(media) + 1), "Lining up")
            return ops.sync_audio(signals, RATE)

        def done(sync) -> None:
            unsure = [m.name for m, c in zip(items, sync.confidence, strict=True) if not c]
            if unsure:
                ctrl.say(f"No matching sound was found for {', '.join(unsure[:3])}, so it starts with the first clip")
            place(ctrl, items, list(sync.offsets), name)

        ctrl.services.jobs.run(f"Lining up {len(items)} clips by sound", work, done=done)
        return
    place(ctrl, items, ops.offsets_by_timecode(items) if way == "timecode" else [Fraction(0)] * len(items), name)


def place(ctrl, items, offsets, name: str) -> None:
    s, frame = ctrl.session, ctrl.session.playhead
    v, a = ctrl.target("video"), ctrl.target("audio")
    old = ctrl._ids()

    def go(p):
        tl = p.timeline(s.timeline_id)
        ids = [m.id for m in items if p.media_item(m.id)]
        if tl is None or len(ids) != len(items):
            return p
        p, inner = ops.make_multicam(p, ids, offsets, name, tl)
        vc, ac = ops.compound_clips(p, inner, tl, frame, 1)
        by = {t.id: [c] for t, c in ((v, vc), (a, ac)) if t is not None and c is not None}
        return p.with_timeline(ops.overwrite(tl, by, frame)) if by else p

    if s.apply("New multicam clip", go):
        s.set_selection(ctrl._ids() - old)
        ctrl.say("Press 1 to 9 at the playhead to cut to another angle")
