"""The program viewer: handles, zoom, wipe, colour picking and timecode entry, driven by mouse."""

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest

from splicewell.model import Clip, EffectInstance, Transform, new_id, new_project, replace_track
from splicewell.ui.services import Services
from splicewell.ui.session import EditorSession
from splicewell.ui.viewer import program
from splicewell.ui.viewer.geometry import clip_at, place, snap_box


@pytest.fixture
def ui(qtbot):
    made = []

    def make(transform=Transform(), size=(1920, 1080), kind="generator"):
        p = new_project(width=size[0], height=size[1])
        tl = p.timelines[0]
        c = Clip(new_id(), kind, "Box", 0, 100, transform=transform,
                 generator=EffectInstance("generator.solid", {"color": (1.0, 0.5, 0.0, 1.0)}))
        s = EditorSession(p.with_timeline(replace_track(tl, replace(tl.tracks[0], clips=(c,)))))
        sv = Services()
        sv.attach(s)
        w = program.create(s, sv)
        qtbot.addWidget(w)
        w.resize(800, 560)
        w.show()
        s.set_selection({c.id})
        qtbot.waitUntil(lambda: sv.player.last_frame is not None, timeout=5000)
        made.append(sv)
        return s, sv, w

    yield make
    for sv in made:
        sv.close()


def drag(view, a, b, mods=Qt.NoModifier, steps=4):
    """Drag between two picture positions."""
    v = view.view()
    p, q = v.to_widget(*a), v.to_widget(*b)
    QTest.mousePress(view, Qt.LeftButton, mods, p.toPoint())
    for i in range(1, steps + 1):
        at = p + (q - p) * i / steps
        QTest.mouseMove(view, at.toPoint())
        # offscreen, QTest moves carry no modifiers, so tell the overlay what is held
        if mods != Qt.NoModifier:
            view.overlays.move(*v.to_picture(QPointF(at.toPoint())), v, mods)
    if mods != Qt.NoModifier:
        view._drag = None
        view.overlays.release()
        return
    QTest.mouseRelease(view, Qt.LeftButton, mods, q.toPoint())


def clip(s):
    return s.timeline.tracks[0].clips[0]


@pytest.mark.parametrize("size", [(1920, 1080), (1080, 1920)])
def test_move_is_one_undo_step(ui, size):
    s, _sv, w = ui(Transform(scale_x=0.5, scale_y=0.5), size)
    c = size[0] / 2, size[1] / 2
    drag(w.view, (c[0] + 100, c[1] + 100), (c[0] + 250, c[1] + 180))
    px = 1.5 / w.view.view().scale
    assert clip(s).transform.x == pytest.approx(150, abs=px) and clip(s).transform.y == pytest.approx(80, abs=px)
    s.undo()
    assert clip(s).transform.x == 0
    assert not s.undo_label()


def test_move_snaps_to_the_centre(ui):
    s, sv, w = ui(Transform(scale_x=0.5, scale_y=0.5, x=300, y=100))
    drag(w.view, (1360, 740), (1066, 644))
    assert clip(s).transform.x == 0 and clip(s).transform.y == 0
    assert sv.overlays._items[0].snap.xs == ()


def test_corner_scales_and_keeps_shape(ui):
    s, _sv, w = ui(Transform(scale_x=0.5, scale_y=0.25))
    # the corner is at centre + (480, 135); go to 1.5 times that
    drag(w.view, (960 + 480, 540 + 135), (960 + 720, 540 + 202))
    t = clip(s).transform
    assert t.scale_x == pytest.approx(0.75, abs=0.01)
    assert t.scale_x / t.scale_y == pytest.approx(2, abs=0.01)
    assert t.x == t.y == 0


def test_corner_with_alt_holds_the_far_corner(ui):
    s, sv, w = ui(Transform(scale_x=0.5, scale_y=0.5, rotation=20, anchor_x=60, anchor_y=-30))
    tl = s.timeline
    before = place(s.project, tl, clip(s), 0)
    a = before.corners[2]
    far = before.corners[0]
    drag(w.view, a, (a[0] - 150, a[1] - 90), Qt.AltModifier)
    after = place(s.project, s.timeline, clip(s), 0)
    assert after.corners[0] == pytest.approx(far, abs=0.2)
    assert after.values.scale_x < 0.5


def test_turn_and_anchor(ui):
    s, _sv, w = ui(Transform(scale_x=0.4, scale_y=0.4))
    h = w.services.overlays._items[0]
    v = w.view.view()
    knob = v.to_picture(h._turn_point(h.placement(), v))
    r = 540 - knob[1]
    drag(w.view, knob, (960 + r, 540), steps=8)
    assert clip(s).transform.rotation == 90
    pl = place(s.project, s.timeline, clip(s), 0)
    drag(w.view, pl.pivot, (1100, 640))
    after = place(s.project, s.timeline, clip(s), 0)
    assert after.pivot == pytest.approx((1100, 640), abs=2 / v.scale)
    assert np.allclose(after.corners, pl.corners, atol=0.1), "moving the anchor must not move the picture"


def test_handles_key_animated_values(ui):
    from splicewell.model import Animated, Keyframe

    s, _sv, w = ui(Transform(scale_x=0.5, scale_y=0.5, x=Animated((Keyframe(0, 0.0), Keyframe(50, 100.0)))))
    s.set_playhead(25)
    drag(w.view, (1010, 640), (1210, 640))
    x = clip(s).transform.x
    assert [k.frame for k in x.keys] == [0, 25, 50]
    assert x.keys[1].value == pytest.approx(250, abs=3)


def test_crop(ui):
    s, sv, w = ui(Transform(scale_x=0.5, scale_y=0.5, rotation=90))
    sv.overlays.set_mode("crop")
    pl = place(s.project, s.timeline, clip(s), 0)
    drag(w.view, pl.to_canvas(0, 0.5), pl.to_canvas(0.25, 0.5))
    t = clip(s).transform
    assert t.crop_left == pytest.approx(0.25, abs=0.01) and t.crop_right == t.crop_top == 0
    pl = place(s.project, s.timeline, clip(s), 0)
    drag(w.view, pl.to_canvas(0.6, 0.5), pl.to_canvas(0.5, 0.5))
    assert clip(s).transform.crop_left == pytest.approx(0.15, abs=0.01)
    assert clip(s).transform.crop_right == pytest.approx(0.1, abs=0.01)


def test_click_picks_the_clip_under_the_pointer(ui):
    s, _sv, w = ui(Transform(scale_x=0.25, scale_y=0.25))
    s.set_selection(())
    v = w.view.view()
    QTest.mouseClick(w.view, Qt.LeftButton, Qt.NoModifier, v.to_widget(100, 100).toPoint())
    assert not s.selection
    QTest.mouseClick(w.view, Qt.LeftButton, Qt.NoModifier, v.to_widget(960, 540).toPoint())
    assert s.selection == {clip(s).id}
    assert clip_at(s.project, s.timeline, 0, 960 + 241, 540) is None


def test_zoom_keeps_the_place_under_the_pointer(ui):
    _s, sv, w = ui()
    at = QPointF(300, 200)
    before = w.view.view().to_picture(at)
    w.view.set_zoom(2.0, at)
    assert w.view.view().to_picture(at) == pytest.approx(before, abs=0.01)
    w.view.set_zoom(0)
    r = w.view.view().rect()
    assert w.view.rect().contains(r.toRect().adjusted(1, 1, -1, -1))
    assert sv.player.scale == 0.5, "a small viewer needs no full-size pictures"


def test_pick_colour(ui):
    _s, sv, w = ui()
    got = []
    sv.overlays.pick_color(got.append)
    QTest.mouseClick(w.view, Qt.LeftButton, Qt.NoModifier, w.view.view().to_widget(960, 540).toPoint())
    assert got[0] == pytest.approx((1, 0.5, 0), abs=0.01)
    assert not sv.overlays.picking
    sv.overlays.pick_color(got.append)
    QTest.keyClick(w.view, Qt.Key_Escape)
    assert not sv.overlays.picking and len(got) == 1


def test_timecode_box(ui):
    s, _sv, w = ui()
    for text, want in (("01:00:01:00", 24), ("+12", 36), ("-1:00", 12), ("2:00", 48), ("rubbish", 48)):
        w.tc.setFocus()
        w.tc.setText(text)
        w.tc.setModified(True)
        w.tc.returnPressed.emit()
        assert s.playhead == want
    w.tc.setModified(False)
    w.tc.show_frame(48)
    assert w.tc.text() == "01:00:02:00"


def test_wipe_shows_both(ui, qtbot):
    s, sv, w = ui()
    from splicewell.model import Grade, GradeNode

    g = Grade((GradeNode(effects=(EffectInstance("color.exposure", {"stops": -3.0}),)),))
    s.update_clip("Grade", clip(s).id, lambda c: replace(c, grade=g))
    sv.actions.trigger("view.compare")
    qtbot.waitUntil(lambda: sv.player.before_frame is not None and sv.player._asked is None, timeout=5000)
    s.set_selection(())
    img = w.view.grab().toImage()
    r = w.view.view().rect()
    y = int(r.center().y()) + 60
    left, right = (img.pixelColor(int(r.x() + r.width() * k), y).red() for k in (0.25, 0.75))
    assert left > 200 and right < 100
    x = int(r.center().x())
    QTest.mousePress(w.view, Qt.LeftButton, Qt.NoModifier, QPoint(x, y))
    QTest.mouseMove(w.view, QPoint(x + 100, y))
    QTest.mouseRelease(w.view, Qt.LeftButton, Qt.NoModifier, QPoint(x + 100, y))
    assert w.view.wipe > 0.6


def test_save_frame(ui, qtbot, tmp_path):
    from PySide6.QtGui import QImage

    s, _sv, w = ui()
    with qtbot.waitSignal(s.status, timeout=5000):
        w.save_frame(str(tmp_path / "still"))
    img = QImage(str(tmp_path / "still.png"))
    assert (img.width(), img.height()) == (1920, 1080)
    assert img.pixelColor(5, 5).red() == 255


def test_snap_box():
    s = snap_box([(3, 100), (203, 300)], (1000, 1000), 5)
    assert (s.dx, s.dy) == (-3, 0) and s.xs == (0.0,)


def test_full_screen_feed_gets_pictures(ui, qtbot):
    s, sv, w = ui()
    sv.actions.trigger("view.second_screen")
    feed = w.feeds["second"]
    s.set_playhead(7)
    qtbot.waitUntil(lambda: feed.view.image is sv.player.last_frame and sv.player.last_frame_index == 7, timeout=5000)
    feed.close()
    assert not w.feeds and not sv.actions["view.second_screen"].isChecked()


def test_reference_picture_and_plan_view(ui, qtbot):
    s, sv, w = ui()
    pl = sv.player
    ref = np.full((20, 20, 4), 77, np.uint8)
    pl.reference = ref
    pl.compare = True
    qtbot.waitUntil(lambda: pl.before_frame is ref and pl._asked is None, timeout=5000)
    pl.compare = False
    pl.reference = None
    pl.plan_view = lambda plan: replace(plan, items=())
    qtbot.waitUntil(lambda: pl._asked is None and pl.last_frame[0, 0, 0] == 0, timeout=5000)
    pl.plan_view = None
    qtbot.waitUntil(lambda: pl._asked is None and pl.last_frame[0, 0, 0] == 255, timeout=5000)
    assert pl.before_frame is None


def test_settings_reach_the_player(ui):
    _s, sv, w = ui()
    sv.settings.set("playback.quality", "quarter")
    assert sv.player.quality == "quarter" and w.quality_button.text() == "Quarter"
    sv.settings.set("playback.volume", 0)
    assert sv.player.sound.device.volume == 0
    sv.settings.set("playback.cache_mb", 256)
    assert sv.player.store.budget == 64 * 1024 * 1024
    sv.settings.reset("playback.")


def test_missing_file_is_said_on_the_picture(ui, qtbot, tmp_path):
    from splicewell.model import MediaItem, VideoInfo

    s, sv, w = ui()
    from fractions import Fraction

    m = MediaItem("m1", "gone.mp4", str(tmp_path / "gone.mp4"), "video", Fraction(5), VideoInfo(320, 180, Fraction(24)))
    s.add_media([m])
    s.update_clip("Swap", clip(s).id, lambda c: replace(c, kind="media", generator=None, media_id="m1"))
    qtbot.waitUntil(lambda: bool(w.view.note), timeout=5000)
    s.undo()  # back to a picture that the renderer has kept
    qtbot.waitUntil(lambda: not w.view.note, timeout=5000)


def test_transparency_shows_squares(ui, qtbot):
    s, sv, w = ui(Transform(scale_x=0.5, scale_y=0.5))
    w._transparency(True)
    qtbot.waitUntil(lambda: sv.player._asked is None and sv.player.last_frame[0, 0, 3] == 0, timeout=5000)
    s.set_selection(())
    img = w.view.grab().toImage()
    r = w.view.view().rect()
    seen = {img.pixelColor(int(r.x()) + 20 + 8 * i, int(r.y()) + 20).red() for i in range(4)}
    assert len(seen) == 2 and min(seen) > 40
    w._transparency(False)
    qtbot.waitUntil(lambda: sv.player.last_frame[0, 0, 3] == 255, timeout=5000)


def test_opening_a_project_goes_back_to_the_start(ui):
    s, sv, w = ui()
    s.set_playhead(30)
    assert w.tc.text().endswith("01:06")
    s.open_project(new_project())
    assert sv.player.position == 0 and w.tc.text() == "01:00:00:00" and w.view.message


def test_a_title_coming_in_offers_to_show_it_in_place(ui, qtbot):
    s, sv, w = ui()
    c = s.timeline.video_tracks()[0].clips[0]
    t = replace(c, id=new_id(), kind="title", generator=EffectInstance("title.text", {"in_anim": "fade", "out_anim": "fade", "in_time": 1.0, "out_time": 1.0}))
    s.edit_timeline("x", lambda tl: replace_track(tl, replace(tl.tracks[0], clips=(t,))))
    s.set_selection({t.id})
    qtbot.waitUntil(lambda: w.rest.isVisible())
    QTest.mouseClick(w.rest, Qt.LeftButton)
    assert s.playhead == 24
    qtbot.waitUntil(lambda: not w.rest.isVisible())
    s.set_playhead(98)
    qtbot.waitUntil(lambda: w.rest.isVisible())
    w.rest.click()
    assert s.playhead == 75
    s.set_playhead(3)
    s.set_selection(())
    qtbot.wait(100)
    assert not w.rest.isVisible(), "only for a title that is being worked on"
    s.update_clip("x", t.id, lambda c: replace(c, generator=EffectInstance("title.text")))
    s.set_selection({t.id})
    qtbot.wait(100)
    assert not w.rest.isVisible(), "a title that does not move is in place from its first frame"
