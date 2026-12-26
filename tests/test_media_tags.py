from dataclasses import replace
from fractions import Fraction

import numpy as np

from helpers import project_with
from splicewell.engine.plan import plan_frame
from splicewell.media import tags
from splicewell.media.reader import MediaSource
from splicewell.model import MediaItem


def item(**c):
    return MediaItem("m", "a", "/x/a.mp4", "video", meta={"note": 1, **({tags.META: c} if c else {})})


def test_path_round_trip():
    assert tags.read_path(item()) == "/x/a.mp4" and tags.split("/x/a.mp4") == ("/x/a.mp4", tags.FILE)
    real, r = tags.split(tags.read_path(item(matrix="bt601", range="full", space="pq")))
    assert real == "/x/a.mp4" and r == tags.Reading(6, 2, (9, 16))
    assert tags.split(tags.read_path(item(matrix="nonsense")))[1] == tags.FILE


def test_choices_change_the_picture(clips):
    src = MediaSource()
    try:
        path = str(clips["a"])
        look = lambda **c: src.picture_u8(tags.read_path(replace(item(**c), path=path)), "video", Fraction(1, 2)).astype(int)  # noqa: E731
        plain, full, m709 = look(), look(range="full"), look(matrix="bt709")
        # Video levels stretched 16..235 to 0..255. Read as full they stay where they are.
        want = plain[..., 1] * 219 / 255 + 16
        mid = (plain[..., 1] > 10) & (plain[..., 1] < 245)
        assert np.abs(full[..., 1] - want)[mid].mean() < 2
        assert np.abs(m709 - plain).mean() > 0.5, "a small file is read as Rec. 601 unless told otherwise"
        assert np.array_equal(look(), plain), "readings do not mix in the cache"
        src.forget(path)
        assert not src._idle.get(tags.read_path(replace(item(range="full"), path=path)))
    finally:
        src.close()


def test_the_plan_carries_the_choice(clips):
    p, tid = project_with([clips["a"]])
    m = replace(p.media[0], proxy_path="/proxy.mp4")
    p = replace(p, media=(m,))
    assert plan_frame(p, tid, 0, use_proxies=True).items[0].path == "/proxy.mp4"
    p = replace(p, media=(replace(m, meta={tags.META: {"range": "full"}}),))
    assert tags.split(plan_frame(p, tid, 0, use_proxies=True).items[0].path) == (m.path, tags.Reading(range=2))
