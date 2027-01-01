"""Three and four point edits, joins, selection, compound clips and multicam."""

from dataclasses import replace
from fractions import Fraction as F

import numpy as np

from splicewell.engine.plan import plan_frame
from splicewell.model import Animated, Keyframe, MediaItem, Project, VideoInfo, ops, replace_clip, source_time
from splicewell.model.types import new_timeline
from test_ops import PAIR, item, lay, ok, shape, tid


def test_three_point():
    m = item("n", seconds=10)
    tl = new_timeline()
    v, a, at = ops.three_point(m, tl, 48, F(1), F(3))
    assert (v.start, v.duration, v.source_in, at) == (48, 48, 1, 48) and a.link_id == v.link_id
    marked = replace(tl, in_point=10, out_point=34)
    v, _, at = ops.three_point(m, marked, 0, F(1))
    assert (at, v.duration, v.source_in) == (10, 24, 1)
    v, _, at = ops.three_point(m, marked, 0, None, F(5))  # backwards from the source out point
    assert (at, v.duration, v.source_in) == (10, 24, 4)
    v, _, at = ops.three_point(m, replace(tl, out_point=100), 0, F(1), F(2))  # ends at the timeline's out point
    assert (at, v.end, v.source_in) == (76, 100, 1)
    v, a, at = ops.three_point(m, marked, 0, F(2), F(4), fit=True)
    assert (v.duration, v.speed, v.source_in, a.speed) == (24, 2.0, 2, 2.0)
    v, _, _ = ops.three_point(m, marked, 0, F(19, 2))  # not enough footage
    assert v.duration == 12
    v, _, _ = ops.three_point(item("s", still=True), replace(tl, in_point=0, out_point=500), 0)
    assert v.duration == 500


def test_edit_source():
    tl = lay(PAIR)
    m = item("n", seconds=2)
    v1, a1 = tid(tl, "V1"), tid(tl, "A1")
    t = ok(ops.edit_source(tl, m, 100, v1, a1))
    assert t.duration == 348 and shape(t)["V1"][2] == ("B", 148, 248, 50)
    t = ok(ops.edit_source(tl, m, 90, v1, "", "overwrite"))
    assert shape(t)["V1"][1] == ("*", 90, 138, 0) and shape(t)["A1"] == shape(tl)["A1"]
    assert ok(ops.edit_source(tl, m, 0, v1, a1, "append")).duration == 348
    t = ok(ops.edit_source(tl, m, 50, v1, a1, "top"))
    assert shape(t)["V2"] == shape(t)["A2"] == [("*", 50, 98, 0)]
    t = ok(ops.edit_source(ops.edit_source(ops.edit_source(tl, m, 50, v1, a1, "top"), m, 60, v1, a1, "top"), m, 70, v1, a1, "top"))
    assert shape(t)["V4"] == [("*", 70, 118, 0)]
    t = ok(ops.fit_to_fill(replace(tl, in_point=100, out_point=200), m, v1, a1))
    c = t.tracks[0].clips[1]
    assert (c.start, c.end) == (100, 200) and abs(source_time(c, 100, F(24)) - 2) < F(1, 1000)
    assert ops.edit_source(tl, m, 0) is tl


def test_replace_source():
    tl = lay(PAIR)
    tl = replace_clip(tl, replace(tl.find_clip("B")[1], opacity=0.3))
    t = ok(ops.replace_source(tl, "B", item("n", seconds=100), F(10), frame=150))
    v, a = t.find_clip("B")[1], t.find_clip("b")[1]
    assert (v.media_id, v.opacity, v.duration, v.source_in, a.source_in) == ("n", 0.3, 100, F(10) - F(50, 24), F(10) - F(50, 24))
    assert ops.replace_source(tl, "B", item("n", seconds=2), F(1)).find_clip("B")[1].duration == 48


def test_small_edits():
    tl = lay(PAIR)
    assert shape(ops.trim_to(tl, "A", "out", 60, ripple=True))["V1"][1] == ("B", 60, 160, 50)
    assert ops.set_duration(tl, "A", 30).find_clip("a")[1].duration == 30
    gap = ops.trim(tl, "B", "in", 10)
    assert ops.nudge(gap, ["B"], -50).find_clip("b")[1].start == 100 and ops.nudge(gap, ["B"], 1) is gap
    assert ops.nudge(gap, ["C"], 5).find_clip("C")[1].start == 205


def test_swap():
    tl = lay({"V1": [("A", 0, 100, 10, "1"), ("B", 100, 130, 50, "2"), ("C", 130, 200, 0, "3")],
              "A1": [("a", 0, 100, 10, "1"), ("b", 100, 130, 50, "2"), ("c", 130, 200, 0, "3")]})
    t = ok(ops.swap_clips(tl, "A", "B"))
    assert shape(t)["V1"] == [("B", 0, 30, 50), ("A", 30, 130, 10), ("C", 130, 200, 0)]
    assert [x[1:] for x in shape(t)["A1"]] == [x[1:] for x in shape(t)["V1"]]
    t = ok(ops.swap_clips(tl, "C", "A"))
    assert shape(t)["V1"] == [("C", 0, 70, 0), ("B", 70, 100, 50), ("A", 100, 200, 10)]
    assert ops.swap_clips(tl, "A", "A") is tl and ops.swap_clips(tl, "A", "a") is tl


def test_gaps_and_selection():
    tl = lay({"V1": [("A", 10, 100), ("B", 150, 200), ("C", 230, 240)], "A1": [("a", 90, 160)]})
    assert ops.gaps(tl, tid(tl, "V1")) == [(0, 10), (100, 150), (200, 230)]
    t = ok(ops.close_all_gaps(tl))
    assert shape(t)["V1"] == [("A", 0, 90, 0), ("B", 140, 190, 0), ("C", 190, 200, 0)] and shape(t)["A1"] == [("a", 80, 150, 0)]
    t = ok(ops.close_all_gaps(tl, tid(tl, "V1")))
    assert ops.gaps(t, tid(t, "V1")) == []
    assert ops.select_from(tl, 150) == {"B", "C", "a"} and ops.select_from(tl, 150, False) == {"A", "a"}
    assert ops.clips_in_range(tl, 100, 150) == {"a"}
    assert [c.id for _, c in ops.clips_at(tl, 95)] == ["A", "a"]


def test_through_edits():
    ramp = Animated((Keyframe(0, 0.0, "bezier"), Keyframe(90, 1.0)))
    tl = lay(PAIR)
    tl = replace_clip(tl, replace(tl.find_clip("B")[1], opacity=ramp, speed=2.0, fade_in=5, fade_out=7))
    tl = replace_clip(tl, replace(tl.find_clip("b")[1], speed=2.0))
    tl = ops.add_transition(tl, "B", "C", "t", 10)
    cut = ops.split(ops.split(tl, 130), 170)
    assert len(ops.through_edits(cut)) == 4 and ops.through_edits(tl) == []
    back = ok(ops.join_through_edits(cut))
    assert back.tracks == tl.tracks
    assert len(ops.join_through_edits(cut, ["B"]).tracks[0].clips) == 4
    changed = ops.replace_source(cut, cut.tracks[0].clips[2].id, item("z"), F(1))
    assert ops.through_edits(changed) == []


def test_match_frame_looks_into_compound_clips():
    tl = lay(PAIR)
    p = Project(media=(item(),), timelines=(tl,))
    m = ops.match_frame(p, tl, 120)
    assert (m.media_id, m.time, m.clip_id) == ("m", F(70, 24), "B")
    q = ops.make_compound(p, tl.id, ["A", "a", "B", "b"], "x")
    m2 = ops.match_frame(q, q.timelines[0], 120)
    assert (m2.media_id, m2.time) == ("m", F(70, 24)) and m2.timeline_id == q.timelines[1].id
    assert ops.match_frame(p, tl, 999) is None


def test_out_of_sync_and_back():
    tl = ops.trim(lay(PAIR), "C", "in", 20)
    assert ops.out_of_sync(tl) == {}
    late = ops.move_clips(tl, ["b"], 9, linked=False)
    assert ops.out_of_sync(late) == {"b": 9}
    assert ops.out_of_sync(ops.resync(late, "b")) == {} == ops.out_of_sync(ok(ops.resync(late, "b", "slip")))


def test_compound_and_back():
    tl = ops.add_transition(lay({**PAIR, "V2": [("x", 120, 180, 3)]}), "B", "C", "t", 20)
    p = Project(media=(item(),), timelines=(tl,))
    q = ops.make_compound(p, tl.id, ["B", "b", "C", "c", "x"], "Part")
    assert ops.validate_project(q) == []
    cid = q.timelines[0].tracks[0].clips[1].id
    back = ok(ops.decompose(q, tl.id, cid).timelines[0])
    assert [[x[1:] for x in v] for v in shape(back).values()] == [[x[1:] for x in v] for v in shape(tl).values()]
    assert [(x.start, x.duration) for x in back.tracks[0].transitions] == [(190, 20)]
    assert ops.out_of_sync(back) == {} and back.tracks[0].clips[1].link_id
    # trimmed and sped up, it still gives what the compound clip showed
    t2 = ops.set_speed(ops.trim(q.timelines[0], cid, "in", 40), cid, 2.0)
    q2 = q.with_timeline(t2)
    back = ok(ops.decompose(q2, tl.id, cid).timelines[0])
    for f in range(140, 220):
        a, b = ops.match_frame(q2, t2, f), ops.match_frame(q2, back, f)
        assert (a is None) == (b is None) and (a is None or (a.media_id, abs(a.time - b.time) <= F(1, 24)) == (b.media_id, True)), f
    v, a = ops.compound_clips(q, q.timelines[1].id, new_timeline(fps=F(30)), 5)
    assert v.duration == 250 and v.link_id == a.link_id
    assert ops.compound_clips(q, tl.id, q.timelines[1], 0) == (None, None)  # it would hold itself


def multicam():
    items = tuple(replace(item(f"m{i}", seconds=20), video=VideoInfo(320, 180, F(25))) for i in range(3))
    p, mid = ops.make_multicam(Project(media=items), ["m0", "m1", "m2"], [F(0), F(-2), F(1, 2)])
    tl = new_timeline(fps=F(25))
    v, a = ops.compound_clips(p, mid, tl, 0, angle=1)
    tl = ops.insert(tl, {tl.tracks[0].id: [v], tl.audio_tracks()[0].id: [a]}, 0)
    return p.with_timeline(tl), tl


def test_multicam():
    p, tl = multicam()
    assert ops.validate_project(p) == []
    inner = p.timelines[0]
    assert inner.fps == 25 and [t.clips[0].start for t in inner.video_tracks()] == [50, 0, 63]
    assert inner.video_tracks()[2].clips[0].source_in == F(63, 25) - F(5, 2)
    tl = ok(ops.cut_to_angle(tl, 100, 2))
    tl = ok(ops.cut_to_angle(tl, 200, 3, with_sound=True))
    assert [c.angle for c in tl.tracks[0].clips] == [1, 2, 3] and [c.angle for c in tl.audio_tracks()[0].clips] == [1, 3]
    assert ops.cut_to_angle(tl, 150, 2) is tl
    again = ops.cut_to_angle(tl, 100, 3)
    assert [c.angle for c in again.tracks[0].clips] == [1, 3, 3]
    p = p.with_timeline(tl)
    for f, media, t in ((60, "m0", F(10, 25)), (120, "m1", F(120, 25)), (220, "m2", F(220, 25) - F(5, 2))):
        m = ops.match_frame(p, tl, f)
        assert (m.media_id, m.time) == (media, t)
        layer = plan_frame(p, tl.id, f).items[0].group.items[0]
        assert (layer.media_id, layer.time) == (media, t)
    flat = ok(ops.decompose(p, tl.id, tl.tracks[0].clips[1].id).timeline(tl.id))
    assert flat.tracks[0].clips[1].media_id == "m1"
    assert ops.angle_names(p, tl.tracks[0].clips[0])[1] == "Angle 2: m1"


def scene(seconds, rate, seed=0):
    r = np.random.default_rng(seed)
    n = int(seconds * rate)
    x = np.zeros(n)
    for t in r.uniform(0, seconds, int(seconds * 3)):
        i, k = int(t * rate), int(r.uniform(0.03, 0.3) * rate)
        env = np.exp(-np.arange(k) / k * 5)
        burst = r.normal(size=k) * env * r.uniform(0.1, 1)
        x[i:i + k] += burst[:max(0, min(k, n - i))]
    return x


def test_sync_by_sound():
    rate = 8000
    x = scene(40, rate)
    r = np.random.default_rng(1)

    def record(t0, t1, gain, noise, muffle):
        y = np.convolve(x[int(t0 * rate):int(t1 * rate)], np.ones(muffle) / muffle, "same") * gain
        return (y + r.normal(size=len(y)) * noise).astype(np.float32)

    signals = [record(5, 25, 1.0, 0.002, 1), record(2.5, 38, 0.3, 0.02, 5), np.stack([record(18.123, 40, 0.1, 0.005, 9)] * 2, 1)]
    got = ops.sync_audio(signals, rate)
    assert np.allclose([float(o) for o in got.offsets], [0, -2.5, 13.123], atol=0.002)
    assert min(got.confidence) > 0.4
    # two that share nothing are placed through the third
    got = ops.sync_offsets_by_audio([record(0, 12, 1, 0.003, 1), record(28, 40, 1, 0.003, 1), record(1, 39, 1, 0.003, 3)], rate)
    assert np.allclose([float(o) for o in got], [0, 28, 1], atol=0.002)
    lost = ops.sync_audio([x[:rate * 10], scene(10, rate, 9)], rate)
    assert lost.confidence[1] < 0.3
    assert ops.sync_audio([np.zeros(100), np.zeros(5)], rate).confidence[1] == 0
    assert ops.sync_offsets_by_audio([], rate) == []


def test_sync_by_timecode():
    cams = [MediaItem(str(i), "", "", "video", F(9), VideoInfo(1, 1, F(25)), start_timecode=t) for i, t in enumerate(("10:00:00:00", "10:00:02:05", "09:59:59:00"))]
    assert ops.offsets_by_timecode(cams) == [0, F(55, 25), -1]


def test_multicam_sound(clips):
    from splicewell.audio.mixer import Mixer
    from splicewell.media.probe import probe

    a, b = probe(clips["a"]), probe(clips["b"])  # beeps of 1000 Hz and 440 Hz at the same times
    p, mid = ops.make_multicam(Project(media=(a, b)), [a.id, b.id])
    tl = new_timeline(fps=F(24))
    v, s = ops.compound_clips(p, mid, tl, 0, angle=1)
    tl = ops.insert(tl, {tl.tracks[0].id: [v], tl.audio_tracks()[0].id: [s]}, 0)
    tl = ops.cut_to_angle(tl, 18, 2, with_sound=True)
    p = p.with_timeline(tl)
    x = Mixer().render(p, tl.id, 0, 72000)[:, 0]

    def pitch(t):
        k = np.abs(np.fft.rfft(x[int(t * 48000):int((t + 0.03) * 48000)], 48000))
        return int(np.argmax(k))

    assert abs(pitch(0.505) - 1000) < 40 and abs(pitch(1.005) - 440) < 40
