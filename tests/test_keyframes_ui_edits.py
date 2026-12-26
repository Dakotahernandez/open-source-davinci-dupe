from dataclasses import replace

import pytest

from splicewell.model import (
    Animated,
    Clip,
    EffectInstance,
    Keyframe,
    Track,
    evaluate,
    new_project,
    replace_track,
)
from splicewell.ui.keyframes import edits as K


def anim(*pairs, interp="linear"):
    return Animated(tuple(Keyframe(f, v, interp) for f, v in pairs))


def frames(a):
    return [k.frame for k in a.keys]


A = anim((0, 0.0), (10, 1.0), (20, 0.5))


def test_move_in_time_and_value():
    b, sel = K.move_keys(A, {1}, 5, 0.5, lo=0, hi=1)
    assert frames(b) == [0, 15, 20] and b.keys[1].value == 1.0 and sel == {1}
    b, sel = K.move_keys(A, {0}, 15)
    assert frames(b) == [10, 15, 20] and sel == {1}, "keys stay sorted and the selection follows"
    b, sel = K.move_keys(A, {0}, 10)
    assert frames(b) == [10, 20] and b.keys[0].value == 0.0 and sel == {0}, "a moved key replaces the one it lands on"
    assert K.move_keys(A, {0, 1, 2}, 0)[0] == A


def test_move_one_part_of_a_colour():
    a = anim((0, (0.1, 0.2, 0.3, 1.0)))
    b, _ = K.move_keys(a, {0}, 0, 0.5, part=1, lo=0, hi=1)
    assert b.keys[0].value == pytest.approx((0.1, 0.7, 0.3, 1.0))
    assert K.shift_value(3, 1.6) == 5


def test_scale_and_delete():
    b, sel = K.scale_keys(A, {0, 1, 2}, 0, 2)
    assert frames(b) == [0, 20, 40] and sel == {0, 1, 2}
    b, sel = K.scale_keys(A, {0, 1, 2}, 20, -1)
    assert frames(b) == [20, 30, 40] and b.keys[0].value == 0.5, "dragging past the other end turns them round"
    assert frames(K.delete_keys(A, {1})) == [0, 20]
    assert K.delete_keys(A, {0, 1, 2}) == 0.0


@pytest.mark.parametrize("name", K.SHAPES)
def test_shapes(name):
    b = K.set_shape(A, {0}, name)
    assert K.shape_of(b.keys[0]) == name and b.keys[1:] == A.keys[1:]
    lo, hi = evaluate(b, 2), evaluate(b, 8)
    if name == "ease_in":
        assert lo < 0.2 and hi < 0.8
    if name == "ease_out":
        assert lo > 0.2 and hi > 0.8
    if name == "ease":
        assert lo < 0.2 and hi > 0.8
    if name == "hold":
        assert lo == hi == 0
    assert K.set_shape(A, {2}, name).keys[1] == replace(A.keys[1], interp=b.keys[0].interp, out_handle=b.keys[0].out_handle,
                                                        in_handle=b.keys[0].in_handle), "the last key shapes the way into it"


def test_handles():
    b = K.set_handle(A, 0, "out", (2.0, 0.5))
    assert b.keys[0].interp == "bezier" and b.keys[0].out_handle == (1.0, 0.5) and K.shape_of(b.keys[0]) == "custom"


def test_insert_keeps_the_curve():
    a = K.set_shape(A, {0}, "ease")
    b, i = K.insert_key(a, 4)
    assert i == 1 and frames(b) == [0, 4, 10, 20]
    for f in (1, 3, 5, 7, 9):
        assert evaluate(b, f) == pytest.approx(evaluate(a, f), abs=1e-4)


def test_snapping():
    assert K.snap(9.2, (10, 50), 2) == 10 and K.snap(5.4, (10, 50), 2) == 5
    assert K.snap_shift((0, 10), 8.6, (20,), 2) == 10 and K.snap_shift((0,), 3.4, (20,), 2) == 3


def test_curve_points():
    pts = K.curve_points(K.set_shape(A, {0}, "hold"))
    assert pts == [(0, 0.0), (10, 0.0), (10, 1.0), (20, 0.5)]
    assert len(K.curve_points(K.set_shape(A, {0}, "ease"))) == 26


@pytest.fixture
def tl():
    p = new_project()
    t = p.timelines[0]
    v, a = t.video_tracks()[0], t.audio_tracks()[0]
    c = Clip("c0", "generator", "C", 100, 50, link_id="l", opacity=A, generator=EffectInstance("generator.solid", id="g"),
             effects=(EffectInstance("color.exposure", {"stops": A}, id="e0"),))
    c1 = Clip("c1", "generator", "D", 150, 50, effects=(EffectInstance("color.exposure", id="e1"),))
    s = Clip("s0", "media", "S", 100, 50, link_id="l")
    t = replace_track(t, replace(v, clips=(c, c1)))
    return replace_track(t, replace(a, clips=(s,), gain_db=anim((0, 0.0), (200, -6.0))))


def test_lanes(tl):
    lanes = K.lanes_for(tl, tl.find_clip("c0")[1])
    assert [(x.section, x.label, x.offset) for x in lanes] == [("Opacity", "Opacity", 100), ("Exposure", "Exposure", 100), ("Track A1", "Volume", 0)]
    assert K.lanes_for(tl, tl.find_clip("c1")[1]) == [] and K.lanes_for(None, None) == []
    a1: Track = tl.audio_tracks()[0]
    assert [x.owner_id for x in K.lanes_for(tl, None, (a1.id,))] == [a1.id]


def test_copy_and_paste(tl):
    lanes = K.lanes_for(tl, tl.find_clip("c0")[1])
    data = K.copy_keys(tl, [(lanes[0], {1, 2}), (lanes[1], {1})])
    assert [k.frame for k in data.lanes[0].keys] == [0, 10]
    new = K.paste_keys(tl, data, ["c1"], 160)
    c = new.find_clip("c1")[1]
    assert frames(c.opacity) == [10, 20] and frames(c.effects[0].params["stops"]) == [10], "found the same effect on the other clip"
    one = K.copy_keys(tl, [(lanes[0], {0, 1})])
    new = K.paste_keys(tl, one, ["c0"], 130, onto=lanes[1])
    assert frames(new.find_clip("c0")[1].effects[0].params["stops"]) == [0, 10, 20, 30, 40]
