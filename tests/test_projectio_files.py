import os
import shutil
from dataclasses import replace
from fractions import Fraction

import pytest

from helpers import project_with
from splicewell.engine.cpu import CpuRenderer
from splicewell.engine.plan import plan_frame
from splicewell.media.reader import MediaSource
from splicewell.model import EffectInstance, Grade, GradeNode, MediaItem, new_id, replace_track
from splicewell.projectio import archive, relink, store
from splicewell.projectio.files import effect_files, missing_media


@pytest.fixture
def film(tmp_path, clips):
    """Two files with the same name in two folders, a LUT, and one item that no clip uses."""
    d = tmp_path / "shoot"
    (d / "a").mkdir(parents=True)
    (d / "b").mkdir()
    shutil.copy(clips["a"], d / "a" / "clip.mp4")
    shutil.copy(clips["b"], d / "b" / "clip.mp4")
    (d / "look.cube").write_text("LUT_3D_SIZE 2\n" + "\n".join(f"{r} {g} {b}" for b in (0, 1) for g in (0, 1) for r in (0, 1)))
    p, tid = project_with([d / "a" / "clip.mp4", d / "b" / "clip.mp4"])
    tl = p.timelines[0]
    v = tl.video_tracks()[0]
    lut = EffectInstance("color.lut", {"file": str(d / "look.cube")})
    c = replace(v.clips[0], grade=Grade((GradeNode(effects=(lut,)),)))
    p = p.with_timeline(replace_track(tl, replace(v, clips=(c, *v.clips[1:]))))
    spare = MediaItem(new_id(), "spare.wav", str(d / "spare.wav"), "audio", Fraction(1))
    (d / "spare.wav").write_bytes(b"0" * 100)
    return replace(p, media=p.media + (spare,)), tid, d


def number(p, tid, frame):
    from helpers import read_number

    s = MediaSource()
    try:
        return read_number(CpuRenderer(s).render(plan_frame(p, tid, frame), 320, 180))
    finally:
        s.close()


def test_archive_opens_from_anywhere(film, tmp_path):
    p, tid, d = film
    seen = []
    f, missing = archive.collect(p, tmp_path, "Out", progress=lambda x, n: seen.append(x))
    assert missing == [] and seen[-1] == 1
    shutil.move(f.parent, tmp_path / "else")
    shutil.rmtree(d)
    q = store.load(tmp_path / "else" / "Out.splicewell")
    assert all(m.path.startswith(str(tmp_path / "else")) for m in q.media)
    assert number(q, tid, 3) == 3 and number(q, tid, 30) == 1006
    assert sorted(os.path.basename(m.path) for m in q.media) == ["clip (2).mp4", "clip.mp4", "spare.wav"]


def test_archive_of_used_media_only_and_effect_files(film, tmp_path):
    p, _tid, _d = film
    f, _ = archive.collect(p, tmp_path, "Small", only_used=True)
    q = store.load(f)
    assert len(q.media) == 2
    (lut,) = effect_files(q)
    assert lut == str(f.parent / "Other files" / "look.cube")


def test_cancelled_archive_leaves_nothing(film, tmp_path):
    def stop():
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError):
        archive.collect(film[0], tmp_path, "Gone", check=stop)
    assert not (tmp_path / "Gone").exists()


def test_search_prefers_the_same_size_then_the_same_folder(film, tmp_path):
    p, tid, d = film
    d.rename(tmp_path / "moved")
    assert len(missing_media(p)) == 3
    found = relink.search(missing_media(p), str(tmp_path))
    q = relink.relink(p, {k: v[0].path for k, v in found.items() if v})
    assert missing_media(q) == []
    assert q.media[1].path == str(tmp_path / "moved" / "b" / "clip.mp4")
    assert number(q, tid, 30) == 1006


def test_one_found_file_leads_to_its_neighbours(film, tmp_path):
    p, _tid, d = film
    d.rename(tmp_path / "moved")
    m = p.media[0]
    got = relink.follow(p.media, m.path, str(tmp_path / "moved" / "a" / "clip.mp4"))
    assert got[p.media[1].id] == str(tmp_path / "moved" / "b" / "clip.mp4") and len(got) == 3


def test_follow_reads_paths_from_windows(tmp_path):
    (tmp_path / "day1").mkdir()
    (tmp_path / "day1" / "x.mov").write_bytes(b"1")
    (tmp_path / "day1" / "y.mov").write_bytes(b"1")
    items = [MediaItem(n, n + ".mov", rf"E:\Film\day1\{n}.mov", "video") for n in "xy"]
    got = relink.follow(items, items[0].path, str(tmp_path / "day1" / "x.mov"))
    assert got["y"] == str(tmp_path / "day1" / "y.mov")
