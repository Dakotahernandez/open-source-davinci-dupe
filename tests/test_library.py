import json
import os
import shutil
from dataclasses import replace
from fractions import Fraction

import pytest
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QDropEvent

from helpers import make_clip, project_with
from splicewell.media.probe import probe
from splicewell.model import new_id
from splicewell.model.types import Bin
from splicewell.ui.library import MIME, edits
from splicewell.ui.library.importer import import_files, scan
from splicewell.ui.library.model import BIN_MIME
from splicewell.ui.library.panel import create
from splicewell.ui.library.rows import ALL, ROOT, TIMELINES, Filter, Order, build, natural
from splicewell.ui.services import Services
from splicewell.ui.session import EditorSession


@pytest.fixture
def app(qtbot, monkeypatch):
    """(session, services, notes): notes collects what the person was told."""
    session, services, notes = EditorSession(), Services(), []
    monkeypatch.setattr(services, "notify", lambda text, level="warn", action="", do=None: notes.append((text, action, do)))
    yield session, services, notes
    services.close()


@pytest.fixture
def panel(app, qtbot):
    p = create(app[0], app[1])
    qtbot.addWidget(p)
    p.resize(420, 520)
    p.show()
    return p


def wait_import(qtbot, *a, **kw):
    got = []
    import_files(*a, done=got.append, **kw)
    qtbot.waitUntil(lambda: bool(got), timeout=15000)
    return got[0]


# ---- edits


def test_bins_nest_and_never_loop(clips):
    p, _ = project_with([clips["a"]])
    p = edits.add_bin(edits.add_bin(edits.add_bin(p, "A", "", "a"), "B", "a", "b"), "C", "b", "c")
    assert edits.move_bin(p, "a", "c") is p and edits.move_bin(p, "a", "a") is p
    assert edits.bin_path(p, "c") == "A / B / C" and edits.bin_tree(p, "a") == {"a", "b", "c"}
    p = edits.change_media(p, [p.media[0].id], bin_id="b")
    q = edits.remove_bin(p, "b")
    assert q.media[0].bin_id == "a" and next(b for b in q.bins if b.id == "c").parent_id == "a"
    assert edits.free_name(p, "", "A") == "A 2"
    # A damaged file with a loop must not hang.
    bad = replace(p, bins=(Bin("x", "X", "y"), Bin("y", "Y", "x")))
    assert edits.bin_path(bad, "x") and edits.bin_tree(bad, "x") == {"x", "y"}


def test_remove_takes_clips_and_transitions(clips):
    p, tid = project_with([clips["a"], clips["b"]])
    a, b = p.media
    assert edits.usage(p) == {a.id: 1, b.id: 1}, "a picture and its sound are one use"
    q = edits.remove_media(p, [a.id])
    assert q.media == (b,) and edits.usage(q) == {b.id: 1}
    assert edits.remove_media(p, ["nothing"]) is p


def test_timeline_from_clips_matches_the_first(clips, tmp_path):
    odd = probe(make_clip(tmp_path / "odd.mp4", 30, size=(180, 320), fps=Fraction(30000, 1001)))
    p, _ = project_with([clips["a"]])
    p = replace(p, media=(*p.media, odd))
    q = edits.timeline_from(p, [odd, p.media[0]], "new")
    tl = q.timeline("new")
    assert (tl.width, tl.height, tl.fps, tl.name) == (180, 320, Fraction(30000, 1001), "odd")
    v = tl.video_tracks()[0].clips
    assert [c.media_id for c in v] == [odd.id, p.media[0].id] and v[0].duration == 30 and v[1].start == v[0].end
    assert len(tl.audio_tracks()[0].clips) == 2
    assert edits.remove_timeline(edits.remove_timeline(q, "new"), p.timelines[0].id).timelines, "the last one stays"
    assert edits.copy_timeline(q, "new", "n2").timeline("n2").name == "odd copy"


# ---- rows


def test_search_filter_and_order(clips):
    p, _ = project_with([clips["a"]])
    m = p.media[0]
    items = [replace(m, id=f"m{i}", name=f"Clip {i}.mp4", rating=i % 4, color_tag="teal" if i % 5 == 0 else "", bin_id="b" if i > 5 else "",
                     duration=Fraction(20 - i)) for i in range(12)]
    p = replace(p, media=tuple(items), bins=(Bin("b", "Beach"),))

    def names(place, f=Filter(), order=Order(), uses=(), missing=frozenset()):
        return [r.name for r in build(p, place, f, order, dict(uses), missing)]

    assert names(ROOT) == ["Beach", "Timeline 1", *(f"Clip {i}.mp4" for i in range(6))]
    assert names("b") == [f"Clip {i}.mp4" for i in range(6, 12)], "2 comes before 10"
    assert names(TIMELINES) == ["Timeline 1"] and len(names(ALL)) == 12
    assert names(ROOT, Filter("clip 1")) == ["Clip 1.mp4", "Clip 10.mp4", "Clip 11.mp4"], "a search looks inside bins"
    assert names(ROOT, Filter("beach")) == ["Beach"] and names("b", Filter("clip 1")) == ["Clip 10.mp4", "Clip 11.mp4"]
    assert names(ALL, Filter(rating=3)) == ["Clip 3.mp4", "Clip 7.mp4", "Clip 11.mp4"]
    assert names(ALL, Filter(tags=frozenset({"teal"}))) == ["Clip 0.mp4", "Clip 5.mp4", "Clip 10.mp4"]
    assert names(ALL, Filter(used=True), uses={"m4": 2}) == ["Clip 4.mp4"] and len(names(ALL, Filter(used=False), uses={"m4": 2})) == 11
    assert names(ALL, Filter(missing=True)) == [] and len(names(ALL, Filter(missing=True), missing={m.path})) == 12
    assert names(ALL, Filter(kinds=frozenset({"audio"}))) == []
    assert names(ALL, order=Order("length"))[0] == "Clip 11.mp4" and names(ALL, order=Order("name", True))[0] == "Clip 11.mp4"
    assert names(ALL, order=Order("rating", True))[:4] == ["Clip 3.mp4", "Clip 7.mp4", "Clip 11.mp4", "Clip 2.mp4"]


def test_natural_order_mixes_digits_and_words():
    assert sorted(["b", "10", "2 a", "a2", "a10", ""], key=natural) == ["", "2 a", "10", "a2", "a10", "b"]


# ---- import


def test_import_a_folder_tree(app, clips, qtbot, tmp_path):
    session, services, notes = app
    root = tmp_path / "Shoot"
    (root / "Day 1").mkdir(parents=True)
    shutil.copy(clips["a"], root / "one.mp4")
    shutil.copy(clips["b"], root / "Day 1" / "two.mp4")
    (root / "notes.txt").write_text("x")
    (root / ".hidden.mp4").write_bytes(b"x")
    (root / "broken.mp4").write_bytes(b"junk" * 99)
    ids = wait_import(qtbot, session, services, [str(root)])
    p = session.project
    assert [m.name for m in p.media] == ["one.mp4", "two.mp4"] and [m.id for m in p.media] == ids
    assert [edits.bin_path(p, m.bin_id) for m in p.media] == ["Shoot", "Shoot / Day 1"]
    assert len(notes) == 1 and "broken.mp4 is damaged" in notes[0][0], "a text file in a folder is no error"
    assert session.media_selection == tuple(ids)
    session.undo()
    assert not session.project.media and not session.project.bins, "one undo step"


def test_import_twice_and_copies(app, clips, qtbot, tmp_path):
    session, services, notes = app
    first = wait_import(qtbot, session, services, [clips["a"]])
    assert wait_import(qtbot, session, services, [clips["a"]]) == first and len(session.project.media) == 1
    copy = tmp_path / "copy.mp4"
    shutil.copy(clips["a"], copy)
    assert wait_import(qtbot, session, services, [copy]) == first and len(session.project.media) == 1
    assert "copy.mp4 is a copy" in notes[0][0]
    notes[0][2]()  # import anyway
    qtbot.waitUntil(lambda: len(session.project.media) == 2, timeout=5000)
    changed = tmp_path / "changed.mp4"
    data = bytearray(clips["a"].read_bytes())
    data[-20] ^= 255
    changed.write_bytes(data)
    qtbot.wait(20)
    wait_import(qtbot, session, services, [changed])
    assert len(session.project.media) == 3, "same size, not the same file"


def test_import_says_what_it_can_not_take(app, qtbot, tmp_path):
    session, services, notes = app
    (tmp_path / "a.docx").write_text("x")
    assert wait_import(qtbot, session, services, [tmp_path / "a.docx"]) == []
    assert "a.docx is not a kind of media" in notes[0][0]
    (tmp_path / "e").mkdir()
    wait_import(qtbot, session, services, [tmp_path / "e"])
    assert "no media" in notes[1][0]


def test_scan_finds_sequences(tmp_path):
    for i in range(6):
        (tmp_path / f"s_{i:03d}.png").write_bytes(b"")
    (tmp_path / "x.wav").write_bytes(b"")
    found, unknown = scan([str(tmp_path / f"s_{i:03d}.png") for i in range(6)] + [str(tmp_path / "x.wav")])
    assert [(os.path.basename(f.path), f.sequence) for f in found] == [("s_000.png", True), ("x.wav", False)] and not unknown


# ---- the panel


def names(panel):
    return [r.name for r in panel.model.rows]


def test_panel_shows_picks_and_renames(panel, app, clips, qtbot):
    session, services, _ = app
    assert services.actions["file.import"].shortcut().toString() == "Ctrl+I"
    session.add_media([probe(clips["a"]), probe(clips["b"])])
    a, b = session.project.media
    assert names(panel) == ["Timeline 1", "a.mp4", "b.mp4"]
    panel.select([b.id])
    assert session.media_selection == (b.id,)
    session.set_media_selection([a.id])
    assert [r.id for r in panel.selected()] == [a.id]
    got = []
    session.preview_media_requested.connect(got.append)
    panel.open(panel.selected()[0])
    assert got == [a.id]
    panel.model.setData(panel.model.index(1, 0), "Best take", Qt.EditRole)
    assert session.project.media_item(a.id).name == "Best take" and [r.id for r in panel.selected()] == [a.id]
    panel.set_list(True)
    assert panel.views.currentWidget() is panel.list and [r.id for r in panel.selected()] == [a.id]
    panel.rate(4)
    panel.tag("moss")
    m = session.project.media_item(a.id)
    assert (m.rating, m.color_tag) == (4, "moss")
    panel.search.setText("best")
    assert names(panel) == ["Best take"]
    panel.search.setText("zzz")
    assert panel.views.currentWidget() is panel.empty
    panel.clear_filter()
    assert len(names(panel)) == 3 and panel.search.text() == ""


def drop(widget, mime, pos):
    e = QDropEvent(QPointF(pos), Qt.CopyAction | Qt.MoveAction, mime, Qt.LeftButton, Qt.NoModifier)
    widget.dropEvent(e)
    return e.isAccepted()


def test_drag_items_into_bins(panel, app, clips):
    session = app[0]
    session.add_media([probe(clips["a"]), probe(clips["b"])])
    session.apply("x", lambda p: edits.add_bin(edits.add_bin(p, "Night", "", "n"), "Inner", "n", "i"))
    a, b = session.project.media
    row = [r.id for r in panel.model.rows].index(a.id)
    mime = panel.model.mimeData([panel.model.index(row, c) for c in range(3)])
    assert json.loads(bytes(mime.data(MIME))) == [a.id]
    at = panel.tree.visualItemRect(panel.tree.items["n"]).center()
    assert drop(panel.tree, mime, at) and session.project.media_item(a.id).bin_id == "n"
    folder = panel.grid.visualRect(panel.model.index(0, 0)).center()
    mime = QMimeData()
    mime.setData(MIME, json.dumps([b.id]).encode())
    assert drop(panel.grid, mime, folder) and session.project.media_item(b.id).bin_id == "n"
    assert not drop(panel.grid, mime, QPoint(panel.grid.width() - 5, panel.grid.height() - 5)), "already in this bin"
    mime = QMimeData()
    mime.setData(BIN_MIME, b'["n"]')
    drop(panel.tree, mime, panel.tree.visualItemRect(panel.tree.items["i"]).center())
    assert next(x for x in session.project.bins if x.id == "n").parent_id == "", "a bin can not go into itself"
    mime.setData(BIN_MIME, b'["i"]')
    drop(panel.tree, mime, panel.tree.visualItemRect(panel.tree.items[ROOT]).center())
    assert next(x for x in session.project.bins if x.id == "i").parent_id == ""


def test_drop_files_from_the_desktop(panel, app, clips, qtbot):
    session = app[0]
    session.apply("x", lambda p: edits.add_bin(p, "Night", "", "n"))
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(clips["a"]))])
    assert drop(panel.tree, mime, panel.tree.visualItemRect(panel.tree.items["n"]).center())
    qtbot.waitUntil(lambda: bool(session.project.media), timeout=5000)
    assert session.project.media[0].bin_id == "n"
    qtbot.waitUntil(lambda: panel.place == "n")
    assert names(panel) == ["a.mp4"]


def test_remove_warns_only_when_used(panel, app, clips, monkeypatch):
    session = app[0]
    session.add_media([probe(clips["a"]), probe(clips["b"])])
    a, b = session.project.media
    panel.select([a.id])
    panel.new_timeline()
    assert session.timeline.name == "a" and session.timeline.duration == 48
    asked = []
    import splicewell.ui.dialogs.ask as mod

    monkeypatch.setattr(mod, "ask", lambda _w, title, text, buttons, detail="": asked.append(text) or answer)
    answer = "cancel"
    panel.select([b.id])
    panel.remove()
    assert not asked and [m.id for m in session.project.media] == [a.id]
    panel.select([a.id])
    panel.remove()
    assert "a.mp4 is used by 1 clip " in asked[0] and session.project.media
    answer = "remove"
    panel.remove()
    assert not session.project.media and session.timeline.duration == 0
    session.undo()
    assert session.timeline.duration == 48


def test_missing_files_show_and_come_back(panel, app, clips, qtbot, tmp_path):
    session = app[0]
    p = tmp_path / "x.mp4"
    shutil.copy(clips["a"], p)
    session.add_media([probe(p)])
    m = session.project.media[0]
    qtbot.waitUntil(lambda: panel.watch._stamps.get(m.path) is not None, timeout=3000)
    for _ in range(100):
        try:
            os.rename(p, tmp_path / "y")
            break
        except PermissionError:  # Windows does not rename a file that a thumbnail is being read from
            qtbot.wait(100)
    else:
        pytest.skip("the file stays open here, so it cannot go missing")
    panel.watch.look()
    qtbot.waitUntil(lambda: panel.model.rows[-1].missing, timeout=3000)
    panel.set_filter(missing=True)
    assert names(panel) == ["x.mp4"]
    os.rename(tmp_path / "y", p)
    panel.watch.look()
    qtbot.waitUntil(lambda: names(panel) == [], timeout=3000)


def test_a_lost_proxy_falls_back_to_the_original(panel, app, clips, qtbot, tmp_path):
    session = app[0]
    px = tmp_path / "p.mov"
    px.write_bytes(b"x")
    session.add_media([replace(probe(clips["a"]), proxy_path=str(px))])
    qtbot.waitUntil(lambda: panel.watch._stamps.get(str(px)) is not None, timeout=3000)
    px.unlink()
    panel.watch.look()
    qtbot.waitUntil(lambda: session.project.media[0].proxy_path == "", timeout=3000)


def test_hover_scrubs_through_the_clip(panel, app, clips, qtbot):
    session, services, _ = app
    session.add_media([probe(clips["a"])])
    m = session.project.media[0]
    asked = []
    real = services.thumbs.get
    services.thumbs.get = lambda path, kind, t, h: asked.append(t) or real(path, kind, t, h)
    box = panel.grid.picture_rect(panel.model.index(1, 0))
    qtbot.mouseMove(panel.grid.viewport(), QPoint(box.x() + 2, box.center().y()))
    qtbot.mouseMove(panel.grid.viewport(), QPoint(box.x() + box.width() * 3 // 4, box.center().y()))
    assert panel.cards.hover and panel.cards.hover[0] == m.id and 0.7 < panel.cards.hover[1] < 0.8
    asked.clear()
    panel.grid.viewport().repaint()
    assert any(abs(t - Fraction(3, 2)) < Fraction(1, 8) and (t * 24).denominator == 1 for t in asked), "on a real frame"


def test_five_thousand_items_paint_only_what_shows(panel, app, clips):
    session, services, _ = app
    m = probe(clips["a"])
    session.add_media([replace(m, id=new_id(), name=f"{i}.mp4") for i in range(5000)])
    asked = []
    services.thumbs.get = lambda *a: asked.append(a)
    panel.grid.verticalScrollBar().setValue(panel.grid.verticalScrollBar().maximum() // 2)
    panel.grid.viewport().repaint()
    assert 0 < len(asked) < 60
    asked.clear()
    panel.set_list(True)
    panel.list.viewport().repaint()
    assert 0 < len(asked) < 80
    panel.list.selectAll()
    assert len(panel.selected()) == 5001


def test_menus_offer_only_what_applies(panel, app, clips):
    session = app[0]
    session.add_media([probe(clips["a"])])
    m = session.project.media[0]

    def labels(menu):
        return [a.text() for a in menu.actions() if a.text()]

    panel.select([m.id])
    assert {"Open in source viewer", "Rename", "New timeline from clip", "Make proxies", "Show in folder"} <= set(labels(panel.item_menu()))
    panel.select([session.project.timelines[0].id])
    assert labels(panel.item_menu()) == ["Open timeline", "Rename", "Duplicate", "Remove from project"]


def test_new_bin_from_the_menu(panel, app):
    session, services, _ = app
    services.actions.trigger("file.new_bin")
    services.actions.trigger("file.new_bin")
    assert [b.name for b in session.project.bins] == ["New bin", "New bin 2"]
    panel.go(session.project.bins[0].id)
    session.undo()
    session.undo()
    assert panel.place == ROOT and not session.project.bins


def test_cards_keep_their_width_when_the_scroll_bar_comes_and_goes(panel, app, qtbot):
    """They once grew without it, needed it again, and the window hung in an endless change of layout."""
    from PySide6.QtCore import QCoreApplication, Qt

    panel.show()
    for w in range(180, 480, 13):
        panel.grid.resize(w, 300)
        got = []
        for policy in (Qt.ScrollBarAlwaysOn, Qt.ScrollBarAlwaysOff):
            panel.grid.setVerticalScrollBarPolicy(policy)
            QCoreApplication.processEvents()
            panel.grid._fit()
            got.append(panel.grid.delegate.width)
        assert got[0] == got[1]
