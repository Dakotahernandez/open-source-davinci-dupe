import json
import time
from dataclasses import replace
from datetime import datetime
from fractions import Fraction

import pytest

from helpers import decode_file, project_with
from splicewell.export import presets
from splicewell.export.plan import ExportSettings
from splicewell.export.queue import RenderQueue
from splicewell.model import new_project, new_timeline


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("SPLICEWELL_HOME", str(tmp_path / "home"))
    return tmp_path


@pytest.fixture
def job(clips):
    p, tid = project_with([clips["a"]], frames=48, width=320, height=180)
    return p, tid


@pytest.fixture
def queue(home, qtbot):
    q = RenderQueue()
    yield q
    q.close()


def settings(path, **kw):
    return ExportSettings(str(path), speed="fast", **kw)


def test_runs_in_order_with_progress(queue, job, home, qtbot):
    a, b = (queue.add(*job, settings(home / f"{n}.mp4", end=12)) for n in "ab")
    seen, order = [], []
    queue.updated.connect(lambda i: seen.append((i, queue.item(i).progress)))
    queue.ended.connect(lambda i: order.append(i.name))
    with qtbot.waitSignal(queue.idle, timeout=20000):
        queue.start()
        assert queue.current is a and b.state == "waiting"
    assert order == ["a.mp4", "b.mp4"] and a.state == b.state == "done"
    assert a.size == (home / "a.mp4").stat().st_size and a.progress == 1 and a.thumb is not None
    assert {i for i, _ in seen} == {a.id, b.id} and len(decode_file(home / "b.mp4")[0]) == 12


def test_edits_do_not_reach_a_job_and_it_survives_a_restart(queue, job, home, qtbot):
    p, tid = job
    queue.add(p, tid, settings(home / "a.mp4", end=10, fps=Fraction(24)), "Mine")
    queue.close()
    q = RenderQueue()
    it = q.items[0]
    assert it.name == "Mine" and it.state == "waiting" and it.project is None and it.settings.fps == 24
    with qtbot.waitSignal(q.idle, timeout=20000):
        q.start()
    assert it.state == "done" and it.project == p
    q.close()
    assert json.loads((home / "home" / "data" / "exports" / "queue.json").read_text())["items"][0]["state"] == "done"


def test_pause_cancel_retry(queue, job, home, qtbot):
    it = queue.add(*job, settings(home / "a.mp4"))
    with qtbot.waitSignal(queue.updated, timeout=10000):
        queue.start()
    queue.pause()
    qtbot.wait(150)
    at = it.done
    qtbot.wait(250)
    assert it.done == at and queue.paused and it.state == "running"
    with qtbot.waitSignal(queue.ended, timeout=10000):
        queue.cancel(it.id)
    assert it.state == "cancelled" and not [f for f in home.iterdir() if f.name != "home"]
    with qtbot.waitSignal(queue.idle, timeout=20000):
        queue.retry(it.id)
    assert it.state == "done" and (home / "a.mp4").exists()


def test_failure_goes_on_to_the_next(queue, job, home, qtbot):
    p, tid = job
    bad = queue.add(replace(p, media=(replace(p.media[0], path="/gone.mp4"),)), tid, settings(home / "a.mp4"))
    good = queue.add(p, tid, settings(home / "b.mp4", end=4))
    with qtbot.waitSignal(queue.idle, timeout=20000):
        queue.start()
    assert bad.state == "failed" and "/gone.mp4" in bad.error and good.state == "done"


def test_reorder_and_clear(queue, job, home):
    a, b, c = (queue.add(*job, settings(home / n)) for n in ("a.mp4", "b.mp4", "c.mp4"))
    queue.move(c.id, a.id)
    assert queue.items == [c, a, b]
    queue.move(c.id)
    assert queue.items == [a, b, c]
    first = queue.add(*job, settings(home / "d.mp4"), first=True)
    assert queue.items[0] is first
    queue.cancel(b.id)
    queue.clear_finished()
    assert queue.items == [first, a, c] and len({i.snapshot for i in queue.items}) == 1


def test_quitting_while_rendering_keeps_the_job(queue, job, home, qtbot):
    it = queue.add(*job, settings(home / "a.mp4"))
    with qtbot.waitSignal(queue.updated, timeout=10000):
        queue.start()
    t = time.monotonic()
    queue.close()
    assert time.monotonic() - t < 5 and it.state == "waiting"
    assert RenderQueue().items[0].state == "waiting" and not (home / "a.partial.mp4").exists()


# ---------------------------------------------------------------- presets


def test_presets_are_valid():
    from splicewell.export import encoders as enc

    for p in presets.PRESETS.values():
        s = p.settings("x")
        c = enc.container(s.container)
        assert not s.video_codec or s.video_codec in c.video, p.id
        assert not s.audio_codec or s.audio_codec in c.sound, p.id
        assert "\u2014" not in p.name + p.note
    assert len(presets.usable(presets.PRESETS.values())) == len(presets.PRESETS)


def test_own_presets(home):
    s = ExportSettings("ignored.mp4", video_codec="hevc", fps=Fraction(30000, 1001), quality="best", start=4)
    p = presets.save_mine("Client copy", s, "For Anna")
    assert presets.load_mine() == [p] and p.settings("z").fps == Fraction(30000, 1001)
    assert p.settings("z") == replace(s, path="z", start=None)
    assert presets.save_mine("client COPY", replace(s, quality="good")).id == p.id
    assert presets.find("client copy").values["quality"] == "good"
    (home / "home" / "config" / "export_presets" / "bad.json").write_text("{nope")
    assert len(presets.load_mine()) == 1
    presets.delete_mine(p.id)
    assert presets.load_mine() == []


def test_file_names(tmp_path):
    p, tl = replace(new_project(), name="Trip: 2026/Rome?"), new_timeline("Main cut", fps=Fraction(24000, 1001))
    s = ExportSettings("", short_side=720, video_codec="h264")
    now = datetime(2026, 1, 31, 14, 5)
    assert presets.fill_name("{project} {size} {fps} {codec} {date} {time}", p, tl, s, now=now) == "Trip- 2026-Rome 1280x720 23.976 H.264 2026-01-31 14-05"
    assert presets.fill_name("{timeline}", p, tl, s, section="Intro") == "Main cut Intro"
    assert presets.fill_name("///", p, tl, s) == "Untitled" and presets.clean_name("con") == "con_"
    f = tmp_path / "a.mp4"
    assert presets.free_path(str(f)) == str(f)
    f.touch()
    assert presets.free_path(str(f), [str(tmp_path / "a 2.mp4")]) == str(tmp_path / "a 3.mp4")
