import random
from dataclasses import replace
from fractions import Fraction

import pytest

from helpers import make_clip, read_number
from splicewell.media.probe import probe
from splicewell.media.proxies import ProxyCancelled, ProxyService, make_proxy
from splicewell.media.reader import MediaSource
from splicewell.ui.jobs import JobManager
from splicewell.ui.session import EditorSession
from test_media_reader import X264, write


def test_proxy_shows_the_same_frame_at_the_same_time(tmp_path):
    tb, rng = Fraction(1, 1000), random.Random(2)
    pts = [0]
    for _ in range(39):
        pts.append(pts[-1] + rng.choice([17, 33, 50, 400]))
    files = {
        write(tmp_path / "a.mkv", 40, Fraction(24000, 1001), opts=X264 | {"bf": "3"}): [Fraction(i * 1001, 24000) for i in range(40)],
        write(tmp_path / "b.mp4", 40, Fraction(30), opts=X264, pts=pts, tb=tb): [Fraction(p + 8, 1000) for p in pts],
    }
    s = MediaSource()
    for path, times in files.items():
        m = probe(path)
        seen = []
        out = make_proxy(m, tmp_path / "out" / f"{m.id}.mov", Fraction(1, 2), seen.append)
        p = probe(out)
        assert (p.video.width, p.video.height, p.video.nb_frames, p.audio) == (160, 90, 40, None)
        assert seen[-1] == 1.0 and seen == sorted(seen)
        order = list(range(40))
        rng.shuffle(order)
        for i in order:
            assert read_number(s.picture(out, "video", times[i])) == read_number(s.picture(path, "video", times[i])) == i
        a, b = s.picture(out, "video", times[3]), s.picture(path, "video", times[3], (160, 90))
        assert abs(a - b).mean() * 255 < 2.5, "same colours"


def test_cancel_and_failure_leave_nothing(clips, tmp_path):
    m = probe(clips["a"])
    with pytest.raises(ProxyCancelled):
        make_proxy(m, tmp_path / "x.mov", cancelled=lambda: True)
    with pytest.raises((OSError, ValueError)):
        make_proxy(replace(m, path=str(tmp_path / "gone.mp4")), tmp_path / "x.mov")
    assert not list(tmp_path.iterdir())


def test_service_puts_them_in_the_project(clips, tmp_path, qtbot):
    session, service = EditorSession(), ProxyService()
    items = [probe(clips["a"]), probe(clips["b"]), probe(make_clip(tmp_path / "c.mp4", 5))]
    session.add_media(items)
    session.path = str(tmp_path / "Film.splw")
    jobs = JobManager()
    service.bind(session, jobs)
    assert service.make(items) == 3 and service.pending() >= 2
    assert [j.title for j in jobs.visible()] == ["Making proxies"]
    qtbot.waitUntil(lambda: all(m.proxy_path for m in session.project.media), timeout=20000)
    assert all((tmp_path / "Film proxies") in [*__import__("pathlib").Path(m.proxy_path).parents] for m in session.project.media)
    qtbot.waitUntil(lambda: not jobs.jobs, timeout=3000)
    service.close()
    jobs.close()
