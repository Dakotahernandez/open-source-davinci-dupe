import json
import os
import shutil
from dataclasses import replace
from datetime import datetime, timedelta
from fractions import Fraction

import pytest

from splicewell.model import (
    Animated,
    AudioInfo,
    Clip,
    EffectInstance,
    Grade,
    GradeNode,
    Keyframe,
    MediaItem,
    VideoInfo,
    new_id,
    new_project,
    replace_track,
)
from splicewell.projectio import store
from splicewell.projectio.recovery import FILE, FolderLock, RecoveryStore


def sample(n=20, folder="/nowhere"):
    p = new_project("Holiday")
    media = tuple(MediaItem(new_id(), f"m{i}.mov", os.path.join(folder, "clips", f"m{i}.mov"), "video", Fraction(1001, 100),
                            VideoInfo(1920, 1080, Fraction(24000, 1001)), AudioInfo(48000, 2)) for i in range(5))
    tl = p.timelines[0]
    glow = EffectInstance("color.exposure", {"amount": Animated((Keyframe(0, 0.5), Keyframe(9, 2.0, "bezier")))})
    clips = tuple(Clip(new_id(), "media", "Ünï", i * 10, 10, media_id=media[i % 5].id, source_in=Fraction(i, 24),
                       effects=(glow,), grade=Grade((GradeNode(effects=(glow,)),))) for i in range(n))
    return replace(p, media=media, timelines=(replace_track(tl, replace(tl.tracks[0], clips=clips)),))


def test_round_trip(tmp_path):
    p = sample()
    f = store.save(p, tmp_path / "Holiday")
    assert f.name == "Holiday.splicewell"
    assert store.load(f) == p


def test_warm_encoder_writes_the_same(tmp_path):
    p, e = sample(), store.Encoder()
    e.encode(p, tmp_path)
    tl = p.timelines[0]
    t = tl.tracks[0]
    p2 = replace(p, timelines=(replace_track(tl, replace(t, clips=t.clips[1:])),))
    warm = json.loads(e.encode(p2, tmp_path))["project"]
    assert warm == json.loads(store.Encoder().encode(p2, tmp_path))["project"]


def test_unknown_effects_and_their_values_survive(tmp_path):
    p = sample(1)
    tl = p.timelines[0]
    c = replace(tl.tracks[0].clips[0], effects=(EffectInstance("future.thing", {"a": (1, 2.5), "b": {"c": "x"}}),))
    p = p.with_timeline(replace_track(tl, replace(tl.tracks[0], clips=(c,))))
    q = store.load(store.save(p, tmp_path / "a.splicewell"))
    q = store.load(store.save(q, tmp_path / "a.splicewell"))
    assert q.timelines[0].tracks[0].clips[0].effects == c.effects


def test_moved_folder_finds_its_media(tmp_path):
    old = tmp_path / "old"
    (old / "clips").mkdir(parents=True)
    for i in range(5):
        (old / "clips" / f"m{i}.mov").write_bytes(b"x")
    f = store.save(sample(folder=str(old)), old / "p.splicewell")
    shutil.copytree(old, tmp_path / "copy")
    assert store.load(f).media[0].path == str(old / "clips" / "m0.mov")
    copied = store.load(tmp_path / "copy" / "p.splicewell")
    assert copied.media[0].path == str(tmp_path / "copy" / "clips" / "m0.mov")  # its own, not the first folder's
    old.rename(tmp_path / "new")
    assert store.load(tmp_path / "new" / "p.splicewell").media[4].path == str(tmp_path / "new" / "clips" / "m4.mov")


def test_failed_write_leaves_the_old_file(tmp_path, monkeypatch):
    f = store.save(sample(2), tmp_path / "a.splicewell")
    before = f.read_bytes()

    def full(fd):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", full)
    with pytest.raises(store.ProjectError, match="No space left"):
        store.save(sample(3), f)
    assert f.read_bytes() == before
    assert [x.name for x in tmp_path.iterdir()] == ["a.splicewell"]


@pytest.mark.parametrize("data", [b"", b"{", b"[]", b"\xff\xfe\x00", b'{"app":"other"}', b'{"app":"splicewell","schema":1,"project":{"timelines":[{"id":"x","name":"n","tracks":[{"id":"t"}]}]}}'])
def test_damaged_files_say_so(tmp_path, data):
    f = tmp_path / "bad.splicewell"
    f.write_bytes(data)
    with pytest.raises(store.DamagedFile):
        store.load(f)


def test_newer_version_is_refused_with_a_reason(tmp_path):
    f = store.save(sample(1), tmp_path / "a.splicewell")
    d = json.loads(f.read_text("utf-8"))
    d["schema"], d["saved_by"] = 99, "4.0"
    f.write_text(json.dumps(d), "utf-8")
    with pytest.raises(store.NewerVersion, match="newer Splicewell"):
        store.load(f)


def test_migrations_run_in_order(monkeypatch):
    monkeypatch.setitem(store.MIGRATIONS, 1, lambda d: d | {"a": 1})
    monkeypatch.setitem(store.MIGRATIONS, 2, lambda d: d | {"b": d["a"] + 1})
    assert store.migrate({"schema": 1}, 3) == {"schema": 3, "a": 1, "b": 2}


def test_backups_and_the_newest_good_one(tmp_path):
    f = tmp_path / "b.splicewell"
    for i in range(1, 5):
        store.save(sample(i), f)
    have = store.list_backups(f)
    assert [n for _, _, n in have] == [3, 2, 1]
    assert len(store.load(have[0][0], tmp_path).timelines[0].tracks[0].clips) == 3
    have[0][0].write_bytes(b"{")
    assert store.newest_good_backup(f)[0] == have[1][0]


def test_thinning_keeps_new_ones_close_and_old_ones_far_apart():
    now = datetime(2026, 5, 5, 12)
    times = [now - timedelta(minutes=5 * i) for i in range(40)] + [now - timedelta(days=d, hours=h) for d in range(2, 30) for h in (0, 1)]
    keep = [t for i, t in enumerate(times) if i not in set(store.thin(times, 20, now))]
    assert len(keep) == 20 and keep[:5] == times[:5]
    assert now - keep[-1] > timedelta(days=5)


def test_large_project_saves_quickly(tmp_path):
    import time

    p = sample(2000)
    store.save(p, tmp_path / "big.splicewell")
    t = time.perf_counter()
    store.save(p, tmp_path / "big.splicewell")
    assert time.perf_counter() - t < 0.6  # about 0.015 s on a desktop, loose for busy test machines


# ---- recovery


def test_crash_leaves_work_that_the_next_start_finds(tmp_path):
    a = RecoveryStore(tmp_path)
    p = sample(3)
    a.write(p, "/films/Holiday.splicewell")
    b = RecoveryStore(tmp_path)
    assert b.find_lost() == []  # the first one is still running
    a._lock.drop()  # what the system does when a process dies
    (lost,) = b.find_lost()
    assert (lost.name, lost.path) == ("Holiday", "/films/Holiday.splicewell")
    assert b.recover(lost).timelines == p.timelines
    b.discard(lost)
    assert b.find_lost() == []


def test_clean_exit_leaves_nothing(tmp_path):
    a = RecoveryStore(tmp_path)
    a.write(sample(1), "")
    a.close()
    assert list(tmp_path.iterdir()) == []


def test_slow_autosave_does_not_undo_a_save(tmp_path):
    a = RecoveryStore(tmp_path)
    gen = a.generation
    a.clear()
    assert not a.write(sample(1), "", gen)
    assert not (a.folder / FILE).exists()


def test_lock_frees_when_the_process_dies(tmp_path):
    import subprocess
    import sys

    code = ("import sys, pathlib; from splicewell.projectio.recovery import FolderLock; "
            "l = FolderLock(pathlib.Path(sys.argv[1])); print(l.take(), flush=True); sys.stdin.read()")
    pr = subprocess.Popen([sys.executable, "-c", code, str(tmp_path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env=os.environ | {"PYTHONPATH": os.pathsep.join(__import__("sys").path)})
    assert pr.stdout.readline().strip() == b"True"
    assert not FolderLock(tmp_path).take()
    pr.kill()
    pr.wait()
    assert FolderLock(tmp_path).take()
