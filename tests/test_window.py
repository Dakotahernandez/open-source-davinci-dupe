from splicewell.ui.main_window import MainWindow
from splicewell.ui.session import EditorSession


def test_window_opens(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    w.show()
    for pid in w.page_buttons:
        w.show_page(pid)
        assert w.page == pid
    assert None not in w.panels.values(), "a panel failed to start, see the log"


def test_undo_merges_a_drag(qtbot):
    from dataclasses import replace

    s = EditorSession()
    for i in range(5):
        s.edit_timeline("Rename", lambda tl, i=i: replace(tl, name=f"n{i}"), merge="drag")
    s.end_merge()
    assert s.timeline.name == "n4" and s.dirty
    s.undo()
    assert s.timeline.name == "Timeline 1" and not s.dirty
    s.redo()
    assert s.timeline.name == "n4"
