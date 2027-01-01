"""A loose guard on repaint time: 2,000 clips with about 500 in view."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from statistics import median
from time import perf_counter

from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication

from splicewell.model import Clip, new_id, new_project, new_timeline
from test_timeline_ui import Driver, item


def big_project():
    items = tuple(item(f"m{i}", 60) for i in range(5))
    tl = new_timeline(video=5, audio=5)
    tracks = []
    for k, t in enumerate(tl.tracks):
        clips, at = [], 0
        for i in range(200):
            n = 20 + (i * 7 + k * 13) % 40
            m = items[(i + k) % 5]
            clips.append(Clip(new_id(), "media", m.name, at, n, media_id=m.id, link_id=f"l{k % 5}-{i}", source_in=Fraction(i % 100, 24)))
            at += n
        tracks.append(replace(t, clips=tuple(clips)))
    return replace(new_project(), media=items, timelines=(replace(tl, tracks=tuple(tracks)),))


def test_repaint_stays_quick_with_thousands_of_clips(qtbot):
    d = Driver(qtbot, big_project())
    d.w.resize(1600, 800)
    QApplication.processEvents()
    d.v.zoom_at(0.7, 0)
    seen = sum(1 for r in d.v.rows for c in r.track.clips if d.v.fx(c.start) < d.v.width and d.v.fx(c.end) > 0)
    assert 350 < seen < 1200

    def paints(change, n=15):
        out = []
        for i in range(n):
            change(i)
            pm = QPixmap(d.c.size())
            t = perf_counter()
            d.c.render(pm)
            out.append((perf_counter() - t) * 1000)
        return median(out)

    for _ in range(40):  # let the tiles fill up
        d.c.render(QPixmap(d.c.size()))
    still = paints(lambda i: None)
    scroll = paints(lambda i: d.v.set_x(i * 25))
    zoom = paints(lambda i: d.v.zoom_at(0.7 * 1.02**i, 500))
    print(f"still {still:.1f} ms, scroll {scroll:.1f} ms, zoom {zoom:.1f} ms, {seen} clips in view")
    # The aim is 8 ms on a normal computer. Shared test machines get room.
    assert still < 20 and scroll < 30 and zoom < 45
