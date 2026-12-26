"""Menu commands that trade timelines and markers with other programs."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtWidgets import QApplication, QFileDialog

from ..projectio import interchange as ix

OPEN_FILTER = "Timelines (*.otio *.fcpxml *.edl);;All files (*)"


def install(session, services, window=None) -> None:
    """Add the commands. The main window calls this once."""
    InterchangeCommands(session, services, window).add()


class InterchangeCommands:
    def __init__(self, session, services, window=None):
        self.session, self.services, self.window = session, services, window

    def add(self) -> None:
        a = self.services.actions
        some = lambda: bool(self.session.timeline and self.session.timeline.duration)  # noqa: E731
        marks = lambda: bool(self.session.timeline and self.session.timeline.markers)  # noqa: E731
        a.add("file.import_timeline", "Import timeline...", self.ask_import, "", "File", "trade")
        a.add("file.export_timeline", "Export timeline for another editor...", self.ask_export, "", "File", "trade", enabled=some)
        a.add("mark.export", "Export markers as a table...", self.ask_export_markers, "", "Mark", "trade", enabled=marks)
        a.add("mark.import", "Import markers from a table...", self.ask_import_markers, "", "Mark", "trade",
              enabled=lambda: self.session.timeline is not None)
        a.add("mark.copy_chapters", "Copy markers as video chapters", self.copy_chapters, "", "Mark", "trade", enabled=marks)

    def _say(self, text: str, level: str = "info") -> None:
        self.services.notify(text, level)

    def _name(self) -> str:
        return "".join(c if c not in '\\/:*?"<>|' else "-" for c in self.session.timeline.name).strip() or "Timeline"

    # ---- timelines
    def ask_import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self.window, "Import timeline", self.services.settings.folder("open"), OPEN_FILTER)
        if path:
            self.services.settings.remember_folder("open", path)
            self.import_file(path)

    def import_file(self, path: str):
        """Read a timeline file in the background, find its media and add both to the project."""
        project = self.session.project
        have = {os.path.normcase(m.path) for m in project.media if m.path}
        like = self.session.timeline.fps if self.session.timeline else None

        def work(job):
            from ..media.probe import probe

            got = ix.import_timelines(path, like=like)
            found = {}
            for i, m in enumerate(got.media):
                job.check()
                job.report(i / max(len(got.media), 1), m.name)
                if m.path and os.path.normcase(m.path) not in have and os.path.exists(m.path):
                    try:
                        found[m.path] = probe(m.path)
                    except Exception:  # it stays in the project as offline media
                        continue
            return got, found

        def done(result) -> None:
            got, found = result
            count = len(self.session.project.timelines)
            self.session.apply("Import timeline", lambda p: ix.merge(p, got, found.__getitem__))
            p = self.session.project
            if len(p.timelines) > count:
                self.session.set_timeline(p.timelines[count].id)
            names = {m.id for m in p.media}
            missing = sum(1 for m in got.media if m.id in names and m.path not in found)
            notes = list(got.warnings)
            if missing:
                notes.append(f"{missing} media file{'s were' if missing > 1 else ' was'} not found. Use Find missing media in the File menu.")
            title = Path(path).name
            self._say(f"Imported {title}. " + " ".join(notes) if notes else f"Imported {title}.", "warn" if notes else "info")

        return self.services.jobs.run(f"Importing {Path(path).name}", work, done, lambda m: self._say(m, "error"))

    def ask_export(self) -> None:
        folder = self.services.settings.folder("export")
        kinds = {f"{f.name} (*{f.suffix})": f for f in ix.FORMATS}
        path, chosen = QFileDialog.getSaveFileName(self.window, "Export timeline for another editor", os.path.join(folder, self._name() + ix.FORMATS[0].suffix),
                                                   ";;".join(kinds))
        if not path:
            return
        suffixes = {f.suffix for f in ix.FORMATS}
        fmt = kinds.get(chosen, ix.FORMATS[0])
        if Path(path).suffix.lower() not in suffixes:
            path += fmt.suffix
        elif Path(path).suffix.lower() != fmt.suffix and Path(path).stem == self._name():
            path = str(Path(path).with_suffix(fmt.suffix))  # only the kind was changed in the dialog
        self.services.settings.remember_folder("export", path)
        self.export_file(path)

    def export_file(self, path: str):
        project, tid = self.session.project, self.session.timeline_id

        def done(notes) -> None:
            name = Path(path).name
            self._say(f"Wrote {name}. " + " ".join(notes) if notes else f"Wrote {name}.", "warn" if notes else "info")

        return self.services.jobs.run(f"Writing {Path(path).name}", lambda job: ix.export_timeline(project, tid, path), done,
                                      lambda m: self._say(m, "error"))

    # ---- markers
    def ask_export_markers(self) -> None:
        folder = self.services.settings.folder("export")
        path, _ = QFileDialog.getSaveFileName(self.window, "Export markers", os.path.join(folder, self._name() + " markers.csv"), "Table (*.csv)")
        if path:
            try:
                # The mark at the start makes spreadsheets read accents correctly.
                Path(path).write_text(ix.markers_to_csv(self.session.timeline), encoding="utf-8-sig", newline="")
            except OSError as e:
                self._say(f"The markers could not be written: {e.strerror or e}.", "error")
                return
            self._say(f"Wrote {Path(path).name}.")

    def ask_import_markers(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self.window, "Import markers", self.services.settings.folder("export"), "Table (*.csv);;All files (*)")
        if path:
            self.import_markers(path)

    def import_markers(self, path: str) -> None:
        from dataclasses import replace

        from ..projectio.interchange.common import decode_text

        try:
            marks = ix.markers_from_csv(decode_text(Path(path).read_bytes()), self.session.timeline)
        except OSError as e:
            self._say(f"{Path(path).name} could not be read: {e.strerror or e}.", "error")
            return
        if not marks:
            self._say("No markers were found. The table needs a column called Timecode, and Name for their names.", "warn")
            return
        self.session.edit_timeline("Import markers", lambda tl: replace(tl, markers=tuple(sorted(tl.markers + marks, key=lambda m: m.frame))))
        self._say(f"Added {len(marks)} marker{'s' if len(marks) > 1 else ''}.")

    def copy_chapters(self) -> None:
        tl = self.session.timeline
        QApplication.clipboard().setText(ix.chapters_text(tl))
        problems = ix.chapter_problems(tl)
        self._say("Copied the chapters. " + " ".join(problems) if problems else "Copied the chapters. Paste them into the video description.",
                  "warn" if problems else "info")
