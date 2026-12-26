from fractions import Fraction

import numpy as np

from helpers import read_number
from splicewell.media.cache import prune
from splicewell.media.thumbs import ThumbService
from splicewell.media.waves import Peaks, WaveService, read_peaks


def rgb(img):
    a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())[:, : img.width() * 4]
    return a.reshape(img.height(), img.width(), 4)[..., 2::-1]


def test_thumbs_queue_then_answer(clips, qtbot):
    s = ThumbService()
    path = str(clips["a"])
    assert s.get(path, "video", Fraction(1), 90) is None
    qtbot.waitUntil(lambda: s.get(path, "video", Fraction(1), 90) is not None, timeout=5000)
    img = s.get(path, "video", Fraction(1), 90)
    assert (img.width(), img.height()) == (160, 90) and read_number(rgb(img)) == 24
    assert s.near(path, Fraction(3, 2), 90) is not None
    s.close()
    again = ThumbService()  # from the disk this time
    again._source.picture_u8 = None
    with qtbot.waitSignal(again.ready, timeout=5000) as sig:
        assert again.get(path, "video", Fraction(1), 90) is None
    assert sig.args == [path] and again.get(path, "video", Fraction(1), 90) is not None
    again.close()


def test_scrolling_drops_old_requests(clips):
    s = ThumbService(workers=0)
    for i in range(5000):
        s.get(str(clips["a"]), "video", Fraction(i, 100), 48)
    assert len(s.jobs) == 400
    s.close()


def test_missing_file_is_asked_once(qtbot, tmp_path, clips):
    s = ThumbService()
    p = tmp_path / "gone.mp4"
    s.get(str(p), "video", Fraction(0), 48)
    qtbot.waitUntil(lambda: len(s.jobs) == 0 and bool(s._failed))
    assert s.get(str(p), "video", Fraction(0), 48) is None and len(s.jobs) == 0
    p.write_bytes(clips["a"].read_bytes())
    s.invalidate(str(p))
    qtbot.waitUntil(lambda: s.get(str(p), "video", Fraction(0), 48) is not None, timeout=5000)
    s.close()


def test_waves_show_the_beeps(clips, qtbot):
    s = WaveService()
    path = str(clips["a"])
    assert s.get(path) is None
    qtbot.waitUntil(lambda: s.get(path) is not None and s.get(path).done, timeout=5000)
    p = s.get(path)
    x = p.slice(0, 2, 200)  # 10 ms columns
    assert x.shape == (200, 2) and x.dtype == np.float32
    loud = np.flatnonzero(x[:, 1] > 0.2)
    assert {50, 51, 52, 100, 101, 150} <= set(loud) and x[20:48].max() < 0.05
    assert np.array_equal(p.slice(2, 0, 200), x[::-1])
    assert not p.slice(-5, -3, 10).any() and not p.slice(50, 60, 10).any()
    s.close()


def test_peaks_levels_agree():
    rng = np.random.default_rng(0)
    v = rng.integers(-32767, 32767, (100_000, 2))
    base = np.stack([v.min(1), v.max(1)], 1).astype(np.int16)
    p = Peaks(base, 375.0)
    for cols, (t0, t1) in ((700, (3.0, 200.0)), (50, (0.0, 266.0)), (900, (10.0, 10.5))):
        got = p.slice(t0, t1, cols)
        e = (t0 + (t1 - t0) * np.arange(cols + 1) / cols) * 375
        for c in range(0, cols, 37):
            a, b = int(e[c]), max(int(np.ceil(e[c + 1])), int(e[c]) + 1)
            # a coarser level may reach a little past the column, never less
            assert got[c, 0] * 32767 <= base[a:b, 0].min() + 1 and got[c, 1] * 32767 >= base[a:b, 1].max() - 1


def test_no_sound_has_no_peaks(tmp_path):
    from helpers import make_clip

    assert read_peaks(str(make_clip(tmp_path / "s.mp4", 4, audio=False))) is None


def test_prune_keeps_the_newest(monkeypatch, tmp_path):
    import os

    monkeypatch.setenv("SPLICEWELL_CACHE", str(tmp_path))
    d = tmp_path / "thumbs" / "aa"
    d.mkdir(parents=True)
    for i in range(5):
        (d / f"{i}").write_bytes(b"x" * 100)
        os.utime(d / f"{i}", (1000 + i, 1000 + i))
    assert prune("thumbs", 250) == 3 and sorted(os.listdir(d)) == ["3", "4"]
