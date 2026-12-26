"""Import and export of timelines and markers from the menus."""

from dataclasses import replace

from PySide6.QtWidgets import QApplication

from helpers import project_with
from splicewell.model import Marker, Project, ops
from splicewell.ui import interchange
from splicewell.ui.actions import ActionRegistry
from splicewell.ui.jobs import JobManager
from splicewell.ui.session import EditorSession


class Services:
    def __init__(self):
        self.actions, self.jobs, self.said = ActionRegistry(), JobManager(), []

    def notify(self, text, level="warn", action="", do=None):
        self.said.append((level, text))


def test_out_and_back(qtbot, clips, tmp_path):
    p, tid = project_with([clips["a"], clips["b"]])
    tl = replace(p.timelines[0], name="Cut 1", markers=(Marker(0, "Start"), Marker(30, "Turn")))
    s, sv = EditorSession(p.with_timeline(tl)), Services()
    interchange.install(s, sv)
    ui = interchange.InterchangeCommands(s, sv)
    for kind in ("otio", "fcpxml", "edl"):
        with qtbot.waitSignal(ui.export_file(str(tmp_path / f"cut.{kind}")).finished, timeout=5000):
            pass
        assert sv.said[-1][1].startswith(f"Wrote cut.{kind}.")
        fresh = EditorSession(Project())
        back = interchange.InterchangeCommands(fresh, sv)
        with qtbot.waitSignal(back.import_file(str(tmp_path / f"cut.{kind}")).finished, timeout=5000):
            pass
        qtbot.waitUntil(lambda fresh=fresh: fresh.timeline is not None)
        assert sv.said[-1] == ("info", f"Imported cut.{kind}."), kind
        assert [m.path for m in fresh.project.media] == [m.path for m in p.media] and fresh.project.media[0].video == p.media[0].video
        got = fresh.timeline
        assert ops.validate_project(fresh.project) == []
        assert [(c.start, c.end, c.source_in) for c in got.tracks[0].clips] == [(c.start, c.end, c.source_in) for c in tl.tracks[0].clips]
        assert [m.name for m in got.markers] == ["Start", "Turn"]
        fresh.undo()
        assert not fresh.project.timelines
    bad = tmp_path / "x.otio"
    bad.write_text("{")
    ui.import_file(str(bad))
    qtbot.waitUntil(lambda: sv.said[-1][0] == "error")


def test_markers_and_chapters(qtbot, tmp_path):
    s, sv = EditorSession(), Services()
    ui = interchange.InterchangeCommands(s, sv)
    s.edit_timeline("x", lambda tl: ops.add_marker(ops.add_marker(tl, 0, "One"), 24 * 30, "Two"))
    ui.copy_chapters()
    assert QApplication.clipboard().text() == "0:00 One\n0:30 Two" and sv.said[-1][0] == "warn"
    f = tmp_path / "m.csv"
    f.write_text("Name,Timecode\nThree,01:00:10:00\n")
    ui.import_markers(str(f))
    assert [m.name for m in s.timeline.markers] == ["One", "Three", "Two"]
    f.write_text("a,b\n1,2\n")
    ui.import_markers(str(f))
    assert sv.said[-1][0] == "warn" and len(s.timeline.markers) == 3
