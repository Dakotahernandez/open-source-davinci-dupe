"""Each edit on small timelines, checked frame by frame."""

from dataclasses import replace
from fractions import Fraction

import pytest

from splicewell.model import (
    Animated,
    AudioInfo,
    Clip,
    Keyframe,
    Marker,
    MediaItem,
    Project,
    VideoInfo,
    evaluate,
    ops,
    replace_clip,
    replace_track,
    source_time,
)
from splicewell.model.types import new_timeline

F = Fraction


def item(id="m", seconds=100, still=False):
    return MediaItem(id, id, f"/{id}.mp4", "image" if still else "video", F(0 if still else seconds),
                     VideoInfo(320, 180, F(24)), None if still else AudioInfo(48000, 2))


def lay(spec, fps=24, **kw):
    """Timeline from {"V1": [("id", start, end, source_in in frames[, link])]}."""
    tl = new_timeline(video=3, audio=3, fps=F(fps), **kw)
    for t in tl.tracks:
        clips = tuple(Clip(s[0], "media", s[0], s[1], s[2] - s[1], media_id="m", source_in=F(s[3] if len(s) > 3 else 0, 24),
                           link_id=s[4] if len(s) > 4 else "") for s in spec.get(t.name, ()))
        tl = replace_track(tl, replace(t, clips=clips))
    return tl


def shape(tl):
    """{"V1": [(id, start, end, source frame)]} with new ids shown as "*"."""
    known = {"a", "b", "c", "A", "B", "C", "x", "y", "z", "p", "P", "n", "N", "bed"}
    return {t.name: [(c.id if c.id in known else "*", c.start, c.end, c.source_in * tl.fps) for c in t.clips] for t in tl.tracks if t.clips}


def tid(tl, name):
    return next(t.id for t in tl.tracks if t.name == name)


def ok(tl):
    assert ops.validate(tl) == []
    return tl


PAIR = {"V1": [("A", 0, 100, 10, "1"), ("B", 100, 200, 50, "2"), ("C", 200, 300, 0, "3")],
        "A1": [("a", 0, 100, 10, "1"), ("b", 100, 200, 50, "2"), ("c", 200, 300, 0, "3")]}


def test_trim_and_limits():
    tl = lay(PAIR)
    t = ok(ops.trim(tl, "B", "in", 20))
    assert shape(t)["V1"][1] == ("B", 120, 200, 70) and shape(t)["A1"][1] == ("b", 120, 200, 70)
    assert shape(ops.trim(t, "B", "in", -50))["V1"][1] == ("B", 100, 200, 50)  # the clip before stops it
    assert shape(ops.trim(tl, "B", "out", -500))["V1"][1] == ("B", 100, 101, 50)
    assert ops.trim(tl, "B", "out", 5) is tl  # C is in the way
    t = ops.trim(tl, "A", "in", 30, linked=False)
    assert shape(t)["V1"][0] == ("A", 30, 100, 40) and shape(t)["A1"][0] == ("a", 0, 100, 10)
    assert shape(ops.trim(tl, "C", "out", 5000, source_len=F(400, 24)))["V1"][2] == ("C", 200, 600, 0)
    assert shape(ops.trim(tl, "A", "in", -500, ripple=True))["V1"][:2] == [("A", 0, 110, 0), ("B", 110, 210, 50)]


def test_ripple_trim_moves_the_rest():
    tl = lay({**PAIR, "V2": [("x", 250, 260)], "A2": [("bed", 0, 400)]}, markers=(Marker(50), Marker(90), Marker(150)), in_point=60, out_point=210)
    t = ok(ops.trim(tl, "A", "out", -20, ripple=True))
    assert shape(t)["V1"] == [("A", 0, 80, 10), ("B", 80, 180, 50), ("C", 180, 280, 0)]
    assert shape(t)["V2"] == [("x", 230, 240, 0)] and shape(t)["A2"] == [("bed", 0, 400, 0)]
    assert [m.frame for m in t.markers] == [50, 80, 130] and (t.in_point, t.out_point) == (60, 190)
    t = ok(ops.trim(tl, "A", "in", 20, ripple=True))
    assert shape(t)["V1"][:2] == [("A", 0, 80, 30), ("B", 80, 180, 50)] and [m.frame for m in t.markers] == [30, 70, 130]
    t = ok(ops.trim(tl, "A", "out", 7, ripple=True))
    assert shape(t)["A1"] == [("a", 0, 107, 10), ("b", 107, 207, 50), ("c", 207, 307, 0)] and t.out_point == 217


def test_ripple_cuts_what_is_in_the_way_only_when_it_must():
    tl = lay({**PAIR, "V2": [("x", 90, 150, 0), ("y", 150, 210, 0)]})
    t = ok(ops.trim(tl, "A", "out", -20, ripple=True))
    assert shape(t)["V2"] == [("x", 90 - 10, 130, 10), ("y", 130, 190, 0)] or shape(t)["V2"][-1] == ("y", 130, 190, 0)
    locked = ops.set_track(tl, tid(tl, "V2"), sync_lock=False)
    assert shape(ops.trim(locked, "A", "out", -20, ripple=True))["V2"] == shape(tl)["V2"]


def test_ripple_with_sound_leading_the_picture():
    tl = lay({"V1": [("P", 0, 100, 0, "p"), ("A", 100, 200, 0, "1"), ("B", 200, 300, 50, "2")],
              "A1": [("p", 0, 100, 0, "p"), ("a", 100, 190, 0, "1"), ("b", 190, 300, 40, "2")]})
    t = ok(ops.trim(tl, "A", "out", -10, ripple=True))
    assert shape(t)["V1"][2] == ("B", 190, 290, 50) and shape(t)["A1"][1:] == [("a", 100, 180, 0), ("b", 180, 290, 40)]
    t = ok(ops.delete(tl, ["A", "a"], ripple=True))
    assert shape(t)["V1"] == [("P", 0, 100, 0), ("B", 100, 200, 50)]
    assert shape(t)["A1"] == [("p", 0, 100, 0), ("b", 100, 200, 50)]


def test_roll_slip_slide():
    tl = lay(PAIR)
    t = ok(ops.roll(tl, "A", "B", 15))
    assert shape(t)["V1"][:2] == [("A", 0, 115, 10), ("B", 115, 200, 65)] == [(i.upper(), *r) for i, *r in shape(t)["A1"][:2]]
    assert shape(ops.roll(tl, "A", "B", -99999))["V1"][0][2] == 50
    assert ops.roll(tl, "A", "C", 5) is tl
    t = ok(ops.slip(tl, "B", 7))
    assert shape(t)["V1"][1] == ("B", 100, 200, 57) and shape(t)["A1"][1] == ("b", 100, 200, 57)
    assert shape(ops.slip(tl, "B", -70))["V1"][1][3] == 0
    assert shape(ops.slip(tl, "B", 700, source_len=F(200, 24)))["V1"][1][3] == 100
    t = ok(ops.slide(tl, "B", 30))
    assert shape(t)["V1"] == [("A", 0, 130, 10), ("B", 130, 230, 50), ("C", 230, 300, 30)]
    assert shape(ops.slide(tl, "B", -999))["V1"][0:2] == [("A", 0, 100, 10), ("B", 100, 200, 50)]  # C has no footage before it


def test_move():
    tl = lay(PAIR)
    t = ok(ops.move_clips(tl, ["A"], 150))
    assert shape(t)["V1"] == [("B", 100, 150, 50), ("A", 150, 250, 10), ("C", 250, 300, 50)]
    assert [x[1:] for x in shape(t)["A1"]] == [x[1:] for x in shape(t)["V1"]]
    t = ok(ops.move_clips(tl, ["B"], 0, dtrack=1))
    assert shape(t)["V2"] == [("B", 100, 200, 50)] and shape(t)["A1"] == shape(tl)["A1"]
    t = ok(ops.move_clips(tl, ["B", "b"], -500, dtrack=4))
    assert len(t.video_tracks()) == 5 and shape(t)["V5"] == [("B", 0, 100, 50)] and shape(t)["A5"] == [("b", 0, 100, 50)]
    assert [x.name for x in t.tracks] == ["V1", "V2", "V3", "V4", "V5", "A1", "A2", "A3", "A4", "A5"]
    assert ops.move_clips(tl, ["B"], 0) is tl
    t = ok(ops.move_clips(tl, ["A"], 200, mode="insert"))
    assert [x[0] for x in shape(t)["V1"]] == ["B", "A", "C"] and shape(t)["V1"][1] == ("A", 100, 200, 10)
    t = ok(ops.move_clips(tl, ["C"], -200, mode="insert"))
    assert shape(t)["V1"] == [("C", 0, 100, 0), ("A", 100, 200, 10), ("B", 200, 300, 50)]


def test_overwrite_in_the_middle_of_a_clip():
    tl = lay({"V1": [("A", 0, 300, 5)]})
    new = Clip("n", "media", "n", 0, 50, media_id="m")
    t = ok(ops.overwrite(tl, {tid(tl, "V1"): [new]}, 100))
    assert shape(t)["V1"] == [("A", 0, 100, 5), ("n", 100, 150, 0), ("*", 150, 300, 155)]
    t = ok(ops.insert(tl, {tid(tl, "V1"): [new]}, 100))
    assert shape(t)["V1"] == [("A", 0, 100, 5), ("n", 100, 150, 0), ("*", 150, 350, 105)]
    again = ok(ops.insert(t, {tid(tl, "V1"): [new]}, 0))
    assert len({c.id for c in again.tracks[0].clips}) == 4


def test_split_plays_the_same_and_links_the_halves():
    tl = lay(PAIR)
    t = ok(ops.split(tl, 150))
    v, a = t.video_tracks()[0].clips, t.audio_tracks()[0].clips
    assert [c.start for c in v] == [0, 100, 150, 200] and v[2].source_in == F(100, 24)
    assert v[2].link_id == a[2].link_id != v[1].link_id == a[1].link_id == "2"
    assert ops.split(tl, 200) is tl
    only = ops.split(tl, 150, ["B"], linked=False)
    assert len(only.video_tracks()[0].clips) == 4 and len(only.audio_tracks()[0].clips) == 3


def test_split_a_speed_ramp_is_exact():
    ramp = Animated((Keyframe(0, 1.0, "bezier"), Keyframe(40, 3.0), Keyframe(80, -1.0)))
    tl = lay({"V1": [("A", 0, 100, 5)]})
    c = replace(tl.tracks[0].clips[0], speed=ramp, opacity=Animated((Keyframe(10, 0.0), Keyframe(90, 1.0, "bezier"))), fade_in=8, fade_out=9)
    tl = replace_track(tl, replace(tl.tracks[0], clips=(c,)))
    for at in (1, 33, 57, 99):
        left, right = ok(ops.split(tl, at)).tracks[0].clips
        for f in range(100):
            part, g = (left, f) if f < at else (right, f - at)
            assert abs(source_time(part, g, F(24)) - source_time(c, f, F(24))) < F(1, 10**5)
            assert abs(evaluate(part.opacity, g) - evaluate(c.opacity, f)) < 1e-9
        assert (left.fade_in, left.fade_out, right.fade_in, right.fade_out) == (min(8, at), 0, 0, min(9, 100 - at))


def test_delete_lift_extract():
    tl = lay(PAIR)
    assert shape(ops.delete(tl, ["B"]))["V1"] == [("A", 0, 100, 10), ("C", 200, 300, 0)]
    t = ok(ops.delete(tl, ["B", "b"], ripple=True))
    assert shape(t)["V1"] == [("A", 0, 100, 10), ("C", 100, 200, 0)] and shape(t)["A1"][1] == ("c", 100, 200, 0)
    t = ok(ops.lift(tl, 50, 150))
    assert shape(t)["V1"] == [("A", 0, 50, 10), ("B", 150, 200, 100), ("C", 200, 300, 0)]
    t = ok(ops.extract(tl, 120, 170))
    assert shape(t)["V1"] == [("A", 0, 100, 10), ("B", 100, 120, 50), ("*", 120, 150, 120), ("C", 150, 250, 0)]
    # a clip on another track that the hole does not free stays whole
    tl = lay({"V1": [("A", 0, 100), ("B", 150, 200)], "V2": [("x", 50, 120)]})
    assert shape(ops.delete(tl, ["A", "x"], ripple=True))["V1"] == [("B", 30, 80, 0)]


def test_close_gap():
    tl = lay({"V1": [("A", 0, 100), ("B", 150, 200)], "V2": [("x", 110, 120), ("y", 160, 170)]})
    assert shape(ops.close_gap(tl, tid(tl, "V1"), 120))["V1"][1][1] == 110
    assert ops.close_gap(tl, tid(tl, "V1"), 50) is tl and ops.close_gap(tl, tid(tl, "V1"), 500) is tl
    full = lay({"V1": [("A", 0, 100), ("B", 150, 200)], "V2": [("x", 90, 160), ("y", 160, 170)]})
    assert shape(ok(ops.close_gap(full, tid(full, "V1"), 120))) == {"V1": [("A", 0, 100, 0), ("B", 100, 150, 0)], "V2": shape(full)["V2"]}


def test_locked_tracks_never_change():
    tl = lay(PAIR)
    tl = ops.set_track(tl, tid(tl, "A1"), locked=True)
    before = tl.audio_tracks()[0]
    for t in (ops.trim(tl, "A", "out", -20, ripple=True), ops.move_clips(tl, ["A"], 20), ops.split(tl, 150),
              ops.delete(tl, ["B", "b"], ripple=True), ops.extract(tl, 10, 20), ops.lift(tl, 0, 500)):
        assert t is not tl and t.audio_tracks()[0] is before
    assert ops.trim(tl, "a", "in", 5) is tl and ops.delete(tl, ["a"]) is tl and ops.remove_track(tl, before.id) is tl


def test_transitions_follow_their_cut():
    tl = ops.add_transition(lay(PAIR), "A", "B", "transition.dissolve", 20)
    x = ok(tl).tracks[0].transitions[0]
    assert (x.start, x.duration) == (90, 20)
    x = ok(ops.trim(tl, "A", "out", -20, ripple=True)).tracks[0].transitions[0]
    assert (x.start, x.duration) == (70, 20)
    x = ok(ops.trim(tl, "A", "in", 96)).tracks[0].transitions[0]
    assert (x.start, x.end) == (96, 110)
    assert not ops.trim(tl, "A", "out", -20).tracks[0].transitions
    t = ok(ops.split(tl, 150))
    assert t.tracks[0].transitions[0].clip_b == "B"
    t = ok(ops.split(tl, 50))
    assert t.tracks[0].transitions[0].clip_a == t.tracks[0].clips[1].id
    t = ok(ops.move_clips(tl, ["A", "B"], 500, dtrack=1))
    assert t.tracks[1].transitions[0].start == 590 and not t.tracks[0].transitions
    for align, want in (("start", (100, 110)), ("end", (90, 100)), ("center", (95, 105))):
        x = ops.add_transition(tl, "A", "B", "t", 10, align).tracks[0].transitions
        assert [(i.start, i.end) for i in x] == [want]
    assert not ops.add_transition(lay(PAIR), "A", "C", "t", 10).tracks[0].transitions
    t = ok(ops.add_transition(ops.add_transition(tl, "", "A", "t", 500), "C", "", "t", 30))
    assert [(i.start, i.end) for i in t.tracks[0].transitions] == [(0, 90), (90, 110), (270, 300)]
    t = ok(ops.set_transition_duration(tl, tl.tracks[0].transitions[0].id, 41))
    assert (t.tracks[0].transitions[0].start, t.tracks[0].transitions[0].end) == (80, 121)
    held = ops.add_transition(lay(PAIR), "A", "B", "t", 20, source_len=F(113, 24)).tracks[0].transitions[0]
    assert (held.start, held.end) == (90, 103)
    assert not ops.remove_transitions(tl, [held.id, tl.tracks[0].transitions[0].id]).tracks[0].transitions


def test_speed():
    tl = lay(PAIR)
    t = ok(ops.set_speed(tl, "B", 2.0, ripple=True))
    assert shape(t)["V1"][1:] == [("B", 100, 150, 50), ("C", 150, 250, 0)] and shape(t)["A1"][2] == ("c", 150, 250, 0)
    assert shape(ops.set_speed(tl, "B", 0.5))["V1"][1] == ("B", 100, 200, 50)  # held by C
    back = ops.set_speed(tl, "B", -1.0)
    c = back.find_clip("B")[1]
    assert [source_time(c, f, F(24)) for f in (0, 99)] == [F(149, 24), F(50, 24)]
    assert ops.set_speed(back, "B", 1.0) == tl
    ramp = Animated((Keyframe(0, 1.0), Keyframe(50, 3.0)))
    c = ops.set_speed(tl, "B", ramp, ripple=True).find_clip("B")[1]
    assert c.duration == 50 or abs(source_time(c, c.duration, F(24)) - F(150, 24)) < F(3, 24)
    p = Project(media=(item(seconds=10),))
    assert ops.max_handles(p, back, back.find_clip("B")[1]) == (90, 50)
    assert ops.max_handles(p, tl, tl.find_clip("B")[1]) == (50, 90)


def test_freeze():
    tl = lay(PAIR)
    t = ok(ops.freeze_frame(tl, "B", 130, 24))
    v = t.tracks[0].clips
    assert [(c.start, c.end) for c in v] == [(0, 100), (100, 130), (130, 154), (154, 224), (224, 324)]
    assert source_time(v[2], 10, F(24)) == F(80, 24) == source_time(v[3], 0, F(24))
    t = ok(ops.freeze_frame(tl, "B", 130))
    assert [(c.start, c.end, c.speed) for c in t.tracks[0].clips][1:3] == [(100, 130, 1.0), (130, 200, 0.0)]


def test_copy_paste_duplicate():
    tl = ops.add_transition(lay(PAIR), "A", "B", "t", 20)
    data = ops.copy_clips(tl, ["A", "a", "B", "b"])
    t = ok(ops.paste(tl, data, 1000, track_offset=2))
    assert shape(t)["V3"] == [("*", 1000, 1100, 10), ("*", 1100, 1200, 50)] and t.tracks[2].transitions[0].start == 1090
    v, a = t.video_tracks()[2].clips, t.audio_tracks()[2].clips
    assert v[0].link_id == a[0].link_id != "1"
    assert shape(ok(ops.duplicate(tl, ["A"], 300)))["V1"][-1] == ("*", 300, 400, 10)
    t = ok(ops.paste(tl, data, 100, mode="insert"))
    assert t.duration == 500
    hot = replace_clip(tl, replace(tl.find_clip("A")[1], opacity=0.5, transform=replace(tl.find_clip("A")[1].transform, x=9, crop_top=0.2)))
    d = ops.copy_clips(hot, ["A"])
    c = ops.paste_attributes(hot, d, ["B"], {"transform"}).find_clip("B")[1]
    assert (c.transform.x, c.transform.crop_top, c.opacity) == (9, 0.0, 1.0)
    c = ops.paste_attributes(hot, d, ["B"], {"crop", "opacity"}).find_clip("B")[1]
    assert (c.transform.x, c.transform.crop_top, c.opacity) == (0.0, 0.2, 0.5)


def test_media_clips():
    tl = new_timeline(fps=F(24000, 1001))
    v, a = ops.media_clips(item(seconds=F(1001, 500)), tl, 10)
    assert v.duration == a.duration == 48 and v.link_id == a.link_id and v.start == 10
    v, a = ops.media_clips(item(still=True), tl, 0)
    assert v.duration == 120 and a is None
    v, _ = ops.media_clips(item(seconds=4), new_timeline(), 0, F(1), F(2))
    assert (v.duration, v.source_in) == (24, 1)
    p = Project(media=(item("m", still=True),))
    assert ops.max_handles(p, tl, replace(v, start=33)) == (33, None)


def test_tracks():
    tl = new_timeline(video=2, audio=1)
    t = ok(ops.add_track(tl, "video", 0))
    assert [x.name for x in t.tracks] == ["V1", "V2", "V3", "A1"] and t.tracks[1].id == tl.tracks[0].id
    t = ok(ops.add_track(ops.add_track(t, "subtitle"), "audio"))
    assert [x.name for x in t.tracks] == ["V1", "V2", "V3", "A1", "A2", "S1"]
    t = ops.rename_track(t, t.tracks[0].id, "Faces")
    t = ok(ops.move_track(t, t.tracks[0].id, 5))
    assert [x.name for x in t.tracks] == ["V1", "V2", "Faces", "A1", "A2", "S1"]
    assert [x.name for x in ops.remove_track(t, t.tracks[0].id).tracks] == ["V1", "Faces", "A1", "A2", "S1"]


def test_compound():
    tl = ops.add_transition(lay(PAIR), "B", "C", "t", 20)
    p = Project(media=(item(),), timelines=(tl,))
    q = ops.make_compound(p, tl.id, ["B", "b", "C", "c"], "Part")
    assert ops.validate_project(q) == [] and len(q.timelines) == 2
    outer, inner = q.timelines
    v, a = outer.video_tracks()[0].clips[1], outer.audio_tracks()[0].clips[1]
    assert (v.kind, v.start, v.end, v.link_id) == ("compound", 100, 300, a.link_id) and v.timeline_id == inner.id
    assert shape(inner)["V1"] == [("B", 0, 100, 50), ("C", 100, 200, 0)] and inner.tracks[0].transitions[0].start == 90
    assert ops.make_compound(p, tl.id, [], "x") is p


def test_markers_and_snap():
    tl = lay({"V1": [("A", 10, 20), ("B", 40, 50)]})
    tl = ops.add_marker(ops.add_marker(tl, 33, "late", color="red", duration=4), Marker(5, id="k"))
    assert [m.frame for m in tl.markers] == [5, 33]
    assert ops.snap_points(tl, ["B"]) == [0, 5, 10, 20, 33, 37]
    tl = ops.update_marker(tl, "k", frame=60)
    assert [m.id == "k" for m in tl.markers] == [False, True] and len(ops.remove_marker(tl, "k").markers) == 1


@pytest.mark.parametrize("n", [2000])
def test_quick_on_a_long_edit(n):
    import time

    v = [(f"v{i}", i * 50, i * 50 + 50, 20, f"L{i}") for i in range(n // 2)]
    a = [(f"a{i}", i * 50, i * 50 + 50, 20, f"L{i}") for i in range(n // 2)]
    tl = lay({"V1": v, "A1": a})
    t0 = time.perf_counter()
    ops.trim(tl, "v10", "out", -5, ripple=True)
    ops.move_clips(tl, ["v10"], 5000)
    ops.split(tl, 25025)
    ops.delete(tl, ["v3", "a3"], ripple=True)
    assert time.perf_counter() - t0 < 0.5


def test_ripple_never_cuts_the_shot_under_a_title_or_cutaway():
    tl = lay({**PAIR, "V2": [("x", 120, 180, 0, "9"), ("y", 210, 240)], "A2": [("p", 120, 180, 0, "9")], "A3": [("bed", 0, 400)]})
    assert shape(ops.delete(tl, ["x", "p"], ripple=True)) == shape(ops.delete(tl, ["x", "p"]))
    assert shape(ops.trim(tl, "x", "out", -20, ripple=True)) == shape(ops.trim(tl, "x", "out", -20))
    assert shape(ops.trim(tl, "x", "in", 20, ripple=True)) == shape(ops.trim(tl, "x", "in", 20))
    assert shape(ops.trim(tl, "x", "out", 10, ripple=True))["V1"] == shape(tl)["V1"], "and no hole opens in it either"
    assert shape(ops.set_speed(tl, "x", 2.0, ripple=True))["V1"] == shape(tl)["V1"]
    assert shape(ops.set_speed(tl, "x", 0.5, ripple=True))["V1"] == shape(tl)["V1"]
    # what lies over a shot that goes is still shortened with it, and a sound effect takes no picture along
    t = ok(ops.delete(tl, ["B", "b"], ripple=True))
    assert shape(t)["V1"] == [("A", 0, 100, 10), ("C", 100, 200, 0)] and shape(t)["V2"] == [("y", 110, 140, 0)]
    tl = lay({**PAIR, "A2": [("n", 20, 40), ("N", 210, 220)]})
    assert shape(ops.delete(tl, ["n"], ripple=True))["V1"] == shape(tl)["V1"]
    # over nothing the space closes as always
    tl = lay({"V1": [("A", 0, 100), ("B", 200, 300)], "V2": [("x", 50, 150)]})
    assert shape(ok(ops.delete(tl, ["x"], ripple=True)))["V1"] == [("A", 0, 100, 0), ("B", 150, 250, 0)]
