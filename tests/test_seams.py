"""Where parts meet: things that only go wrong when several of them work together."""

import os
import shutil
import threading
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from helpers import project_with, read_number
from splicewell.audio.source import AudioSource
from splicewell.media.reader import MediaSource
from splicewell.model import Clip, new_id, ops
from splicewell.ui.library.watch import FileWatch
from splicewell.ui.services import Services
from splicewell.ui.session import EditorSession


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("SPLICEWELL_HOME", str(tmp_path / "home"))
    return tmp_path


@pytest.fixture
def services(home, qtbot):
    s = Services()
    yield s
    s.close()


def test_picture_follows_a_file_that_is_written_again(services, clips, home, qtbot):
    """The same path with other content, as when a shot is rendered again in another program."""
    path = home / "shot.mp4"
    shutil.copy(clips["a"], path)
    session = EditorSession(project_with([path], 24)[0])
    services.attach(session)
    watch = FileWatch(services)
    watch.follow([str(path)])
    player = services.player
    qtbot.waitUntil(lambda: player.last_frame is not None and player._asked is None and str(path) in watch._stamps, timeout=10000)
    assert read_number(player.last_frame) == 0
    shutil.copy(clips["b"], path)
    os.utime(path, ns=(1, 1))
    watch.look()
    qtbot.waitUntil(lambda: read_number(player.last_frame) == 1000, timeout=10000)


def test_sound_keeps_few_files_open(tmp_path, clips):
    """A long project has more files than a system lets one program hold open."""
    fd = "/proc/self/fd"
    if not os.path.isdir(fd):
        pytest.skip("counts open files the Linux way")
    paths = []
    for i in range(60):
        paths.append(str(tmp_path / f"{i}.mp4"))
        os.link(clips["a"], paths[-1])
    src = AudioSource()
    try:
        before = len(os.listdir(fd))
        first = src.read(paths[0], 0, 48000)
        for p in paths:
            src.read(p, 0, 1000)
        assert len(os.listdir(fd)) - before < 40
        src._cache.clear()  # and one that was put away is read again as it was
        assert np.array_equal(src.read(paths[0], 0, 48000), first)
    finally:
        src.close()


def test_sound_of_a_replaced_file_is_not_kept(tmp_path, clips):
    """A piece that was being decoded while the file was replaced must not come back into the cache."""
    path = tmp_path / "x.mp4"
    shutil.copy(clips["a"], path)
    src = AudioSource()
    try:
        old = src.file(str(path))
        src.forget(str(path))
        src.piece(old, 0)  # a reader that still held the old file
        assert (str(path), 0) not in src._cache
        assert not old._readers  # and nothing stays open that no one will close
    finally:
        src.close()


def test_reader_is_given_back_after_an_unexpected_error(clips, monkeypatch):
    """Else the next picture near it waits for a reader that never returns."""
    src = MediaSource()
    try:
        from splicewell.media import reader

        real = reader.VideoReader.fetch
        monkeypatch.setattr(reader.VideoReader, "fetch", lambda self, t: (_ for _ in ()).throw(MemoryError("full")))
        with pytest.raises(MemoryError):
            src.picture(str(clips["a"]), "video", Fraction(0))
        assert src._open == 0 and not src._reading
        monkeypatch.setattr(reader.VideoReader, "fetch", real)
        assert read_number(src.picture(str(clips["a"]), "video", Fraction(1, 24))) == 1
    finally:
        src.close()


def test_files_played_backwards_do_not_fill_the_memory(tmp_path, clips):
    """A decoder keeps the memory of every picture that ever waited in it, until it is closed."""
    src = MediaSource()
    try:
        for i in range(12):
            p = str(tmp_path / f"{i}.mp4")
            os.link(clips["a"], p)
            for k in (40, 39, 38):
                assert read_number(src.picture(p, "video", Fraction(k, 24))) == k
        idle = [r for rs in src._idle.values() for r in rs]
        assert min(r._most for r in idle) > 4
        src._limit = 0  # so that the least it allows, 256 MB, counts
        for r in idle:
            r._most = 1000
        src.picture(p, "video", Fraction(37, 24))
        assert src._open < 6
    finally:
        src.close()


def test_prefetch_outlives_an_unexpected_error(clips, monkeypatch, qtbot):
    src = MediaSource()
    try:
        real, seen = src._decode, []

        def bad(key, time):
            seen.append(time)
            raise RuntimeError("no memory")

        src._decode = bad
        for i in range(4):
            src.prefetch(str(clips["a"]), "video", [Fraction(i, 24)], (64, 36 + i))
        qtbot.waitUntil(lambda: len(seen) == 4)
        src._decode = real
        src.prefetch(str(clips["a"]), "video", [Fraction(5, 24)], (64, 36))
        qtbot.waitUntil(lambda: src.cached(str(clips["a"]), "video", Fraction(5, 24), (64, 36)))
        assert all(t.is_alive() for t in src._threads)
    finally:
        src.close()


def test_cache_setting_reaches_every_cache_once(services, clips):
    session = EditorSession(project_with([clips["a"]], 24)[0])
    services.attach(session)
    calls = []
    real = services.media.set_limit
    services.media.set_limit = lambda n: (calls.append(n), real(n))
    services.settings.set("playback.cache_mb", 400)
    assert calls == [200 << 20]
    assert services.renderer.limit == 100 << 20


def test_the_person_hears_when_the_graphics_card_is_given_up(services, clips):
    services.attach(EditorSession(project_with([clips["a"]], 24)[0]))
    said = []
    services.notify = lambda text, level="warn", *a: said.append(text)
    services.renderer.inner.failure = ""
    services._look_after()
    services.renderer.inner.failure = "The graphics card stopped working"
    services._look_after()
    services._look_after()
    assert said == ["The graphics card stopped working"]


def test_a_slider_on_thousands_of_clips(qtbot):
    """One pass over the timeline for each step of a drag, not one for each clip."""
    import time

    from splicewell.model import new_project, replace_track
    from splicewell.ui.widgets.binding import PathBinding

    p = new_project()
    tl = p.timelines[0]
    many = tuple(Clip(new_id(), "adjustment", "x", i * 10, 10) for i in range(3000))
    tl = replace_track(tl, replace(tl.video_tracks()[0], clips=many))
    s = EditorSession(p.with_timeline(tl))
    ids = [c.id for c in many]
    b = PathBinding(s, ids, ("opacity",))
    t0 = time.process_time()
    b.edit("Opacity", lambda _p, _f: 0.5)
    assert time.process_time() - t0 < 0.5
    assert all(c.opacity == 0.5 for c in s.timeline.video_tracks()[0].clips)


def test_selected_clips_follow_edits(qtbot):
    p = project_with([], 1)[0]
    tl = ops.overwrite(p.timelines[0], {p.timelines[0].tracks[0].id: [Clip("c", "adjustment", "x", 0, 10)]}, 0)
    s = EditorSession(p.with_timeline(tl))
    assert s.selected_clips() == []
    s.set_selection(["c"])
    s.selected_clips().clear()  # what a caller does with the list is its own business
    assert [c.start for c in s.selected_clips()] == [0]
    s.edit_timeline("Move", lambda t: ops.move_clips(t, ["c"], 5))
    assert [c.start for c in s.selected_clips()] == [5]


def test_threads_end_with_the_services(home, qtbot):
    before = set(threading.enumerate())
    s = Services()
    s.attach(EditorSession())
    s.close()
    left = [t.name for t in threading.enumerate() if t not in before and t.is_alive() and not t.name.startswith(("open-renderer", "Poller"))]
    assert not [n for n in left if "wgpu" not in n.lower() and "Thread-" not in n], left


def test_many_transitions_in_one_pass():
    """The same as one after the other, and quick enough for a whole long timeline."""
    import time

    from splicewell.model import new_project, replace_track

    tl = new_project().timelines[0]
    many = tuple(Clip(f"c{i}", "adjustment", "x", i * 10, 10) for i in range(1500))
    tl = replace_track(tl, replace(tl.video_tracks()[0], clips=many))
    joins = [(f"c{i}", f"c{i + 1}", "transition.dissolve", 8 + i % 9, ("center", "start", "end")[i % 3], None) for i in range(1499)]
    look = lambda t: [(x.clip_a, x.clip_b, x.start, x.duration) for x in t.tracks[0].transitions]  # noqa: E731
    one = tl
    for j in [*joins[:60], *joins[10:40:3]]:
        one = ops.add_transition(one, *j)
    assert look(ops.add_transitions(tl, [*joins[:60], *joins[10:40:3]])) == look(one)
    t0 = time.process_time()
    assert len(look(ops.add_transitions(tl, joins))) > 1000
    assert time.process_time() - t0 < 1
