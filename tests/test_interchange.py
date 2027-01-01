"""Timelines out to other formats and back."""

import json
import random
import xml.etree.ElementTree as ET
from dataclasses import replace
from fractions import Fraction as F

import pytest

from splicewell.model import (
    Animated,
    AudioInfo,
    Clip,
    ClipAudio,
    EffectInstance,
    Keyframe,
    Marker,
    MediaItem,
    Project,
    Track,
    Transform,
    VideoInfo,
    new_id,
    ops,
    replace_clip,
    replace_track,
    source_time,
)
from splicewell.model.timecode import can_drop
from splicewell.model.types import new_timeline
from splicewell.projectio import interchange as ix

RATES = (F(24), F(24000, 1001), F(25), F(30000, 1001), F(60000, 1001))


def sample(fps=F(24), drop=False, simple=False, seed=1):
    """A timeline with cuts, gaps, transitions, speeds and layers, and the project that holds it."""
    r = random.Random(seed)
    items = tuple(MediaItem(f"id{i}", f"shot {i}.mov", f"/media/day {i}/shot {i}.mov", "video", F(100), VideoInfo(1280, 720, fps),
                            AudioInfo(48000, 2), start_timecode=f"{i:02d}:00:10:05") for i in range(1, 4))
    music = MediaItem("music", "song.wav", "/media/song.wav", "audio", F(200), None, AudioInfo(48000, 2))
    still = MediaItem("still", "map.png", "/media/map.png", "image", F(0), VideoInfo(800, 600, F(24)))
    tl = new_timeline("Harbour & <cut>", fps=fps, drop_frame=drop, start_timecode="01:00:00;00" if drop else "01:00:00:00")
    v1, a1 = tl.tracks[0], tl.audio_tracks()[0]
    vs, au, pos = [], [], 0
    for i in range(8):
        m, n, link = items[i % 3], r.randint(30, 90), new_id()
        if i in (2, 5):
            pos += 12
        c = Clip(new_id(), "media", m.name, pos, n, media_id=m.id, source_in=F(r.randint(200, 900)) / fps, link_id=link)
        vs.append(c)
        au.append(replace(c, id=new_id()))
        pos += n
    tl = replace_track(replace_track(tl, replace(v1, clips=tuple(vs))), replace(a1, clips=tuple(au)))
    tl = ops.add_transition(tl, vs[0].id, vs[1].id, "transition.dissolve", 12)
    tl = ops.add_transition(tl, vs[3].id, vs[4].id, "transition.dissolve", 20)
    for i, v in ((6, 2.0), (7, -1.0)):
        tl = ops.set_speed(tl, vs[i].id, v, ripple=True)
    if not simple:
        tl = ops.overwrite(tl, {tl.tracks[1].id: [Clip(new_id(), "media", "map", 0, 50, media_id="still")]}, 40)
        words = EffectInstance("title.text", {"text": "Low tide\nsix o'clock", "size": 90.0})
        tl = ops.overwrite(tl, {tl.tracks[1].id: [Clip(new_id(), "title", "Opening", 0, 60, generator=words)]}, 120)
    tl = ops.overwrite(tl, {tl.audio_tracks()[1].id: [Clip(new_id(), "media", "song", 0, pos, media_id="music", audio=ClipAudio(gain_db=-12.0))]}, 0)
    tl = replace(tl, markers=(Marker(10, "Start here", "a note", "coral"), Marker(200, "Later", color="teal", duration=24)))
    assert ops.validate(tl) == []
    return Project(name="Harbour", media=(*items, music, still), timelines=(tl,)), tl


def back(p, path, fps=None):
    got = ix.import_timelines(path, fps)
    q = ix.merge(p, got)
    for t in q.timelines[len(p.timelines):]:
        assert ops.validate(t) == []
    return q, q.timelines[len(p.timelines)], got


def rows(tl, kind="video", media_only=True):
    return [[(c.media_id, c.start, c.end, c.source_in, c.speed) for c in t.clips if c.kind == "media" or not media_only]
            for t in tl.tracks if t.kind == kind and any(c.kind == "media" for c in t.clips)]


def picture(p, tl, frame):
    m = ops.match_frame(p, tl, frame)
    return m and (m.media_id, round(m.time * tl.fps, 2))


# ---------------------------------------------------------------- EDL


@pytest.mark.parametrize("fps", RATES)
@pytest.mark.parametrize("drop", [False, True])
def test_edl_round_trip(tmp_path, fps, drop):
    p, tl = sample(fps, drop, simple=True)
    out = tmp_path / "a.edl"
    ix.export_timeline(p, tl.id, out)
    q, t, got = back(p, out)
    assert t.fps == fps and q.media == p.media
    assert t.drop_frame == (drop and can_drop(fps))
    assert rows(t) == rows(tl) and rows(t, "audio") == rows(tl, "audio")
    assert [(x.start, x.duration) for x in t.tracks[0].transitions] == [(x.start, x.duration) for x in tl.tracks[0].transitions]
    assert [(m.frame, m.name) for m in t.markers] == [(10, "Start here"), (200, "Later")]
    assert all(c.link_id for c in t.tracks[0].clips)
    assert got.media[0].path.startswith("/media/")


def test_edl_text():
    p, tl = sample(simple=True)
    text, warn = ix.edl.write(p, tl)
    lines = text.split("\n")
    assert lines[0] == "TITLE: Harbour & <cut>" and lines[1] == "FCM: NON-DROP FRAME"
    assert lines[4].startswith("001  SHOT1    V     C        ") and lines[4].endswith("01:00:00:00 01:00:" + lines[4][-5:])
    assert any("D    012" in x for x in lines) and any(x.startswith("M2   SHOT1     048.0") for x in lines) and any(" -024.0" in x for x in lines)
    assert "* FROM CLIP NAME: shot 1.mov" in lines
    assert warn == []


FOREIGN = """TITLE:   REEL 3 LOCK
FCM: NON-DROP FRAME

001  A001C003 V     C        01:02:03:04 01:02:05:04 01:00:00:00 01:00:02:00
* FROM CLIP NAME:  A001C003.MXF
002  A001C003 AA/V  C        01:02:05:04 01:02:05:04 01:00:02:00 01:00:02:00
002  B002C001 AA/V  D    024 10:00:00:00 10:00:03:00 01:00:02:00 01:00:05:00
* FROM CLIP NAME:  A001C003.MXF
* TO CLIP NAME:  B002C001.MXF
003  BL       V     C        00:00:00:00 00:00:01:00 01:00:05:00 01:00:06:00
004  AX       V     C        00:00:00:00 00:00:02:00 01:00:06:00 01:00:08:00
005  AX       V     C        00:00:02:00 00:00:02:00 01:00:08:00 01:00:08:00
005  BL       V     D    012 00:00:00:00 00:00:00:12 01:00:08:00 01:00:08:12
"""


def test_edl_from_elsewhere(tmp_path):
    f = tmp_path / "x.edl"
    f.write_bytes(FOREIGN.replace("\n", "\r\n").encode())
    q, t, got = back(Project(), f)
    assert t.name == "REEL 3 LOCK" and t.fps == 24 and "frame rate" in got.warnings[0]
    v = t.tracks[0]
    assert [(c.name, c.start, c.end) for c in v.clips] == [("A001C003.MXF", 0, 60), ("B002C001.MXF", 60, 120), ("AX", 144, 204)]
    assert [(x.start, x.duration, bool(x.clip_b)) for x in v.transitions] == [(48, 24, True), (192, 12, False)]
    assert v.clips[1].source_in == F(36000) + F(12, 24)
    assert len(t.audio_tracks()) == 2
    # with the file known, source timecode becomes a place in the file
    m = MediaItem("b", "B002C001.MXF", "/x/B002C001.MXF", "video", F(60), VideoInfo(10, 10, F(24)), start_timecode="09:59:50:00")
    t2 = ix.merge(Project(media=(m,)), got).timelines[0]
    assert (t2.tracks[0].clips[1].media_id, t2.tracks[0].clips[1].source_in) == ("b", F(10) + F(12, 24))
    f.write_text("nothing here")
    with pytest.raises(ix.InterchangeError):
        ix.import_timelines(f)


def test_edl_fades_and_layers(tmp_path):
    p, tl = sample()
    c = tl.tracks[0].clips[2]
    tl = replace_clip(tl, replace(c, fade_in=10, fade_out=8))
    p = p.with_timeline(tl)
    warn = ix.export_timeline(p, tl.id, tmp_path / "a.edl")
    assert any("one video track" in w for w in warn)
    t = back(p, tmp_path / "a.edl")[1]
    assert rows(t)[0] == rows(tl)[0]
    fades = [(x.start, x.duration) for x in t.tracks[0].transitions if not (x.clip_a and x.clip_b)]
    assert fades == [(c.start, 10), (c.end - 8, 8)]


# ---------------------------------------------------------------- FCPXML


@pytest.mark.parametrize("fps", RATES)
def test_fcpxml_round_trip(tmp_path, fps):
    p, tl = sample(fps, fps == F(30000, 1001))
    c = tl.tracks[0].clips[2]
    c = replace(c, opacity=0.5, fade_in=6, blend_mode="screen",
                transform=Transform(100.0, -50.0, 1.5, 0.75, 12.5, 10.0, 20.0, 0.1, 0.2, 0.05, 0.3, flip_h=True, fit="fill"))
    tl = replace_clip(tl, c)
    a = next(x for x in tl.audio_tracks()[0].clips if x.link_id == c.link_id)
    tl = replace_clip(tl, replace(a, audio=ClipAudio(gain_db=-6.5, pan=-0.25, fade_in=5, fade_out=7)))
    late = tl.audio_tracks()[0].clips[4]  # sound that no longer matches its picture hangs on its own lane
    tl = ops.trim(tl, late.id, "out", -4, linked=False)
    p = p.with_timeline(tl)
    out = tmp_path / "a.fcpxml"
    warn = ix.export_timeline(p, tl.id, out)
    assert warn == []
    q, t, got = back(p, out)
    assert (t.name, t.fps, t.width, t.height, t.start_timecode) == (tl.name, fps, 1920, 1080, tl.start_timecode)
    assert q.media == p.media and got.warnings == ()
    assert rows(t) == rows(tl)
    assert rows(t, "audio") == rows(tl, "audio")
    assert [(x.start, x.duration) for x in t.tracks[0].transitions] == [(x.start, x.duration) for x in tl.tracks[0].transitions]
    n = t.tracks[0].clips[2]
    for k in ("x", "y", "scale_x", "scale_y", "rotation", "anchor_x", "anchor_y", "crop_left", "crop_right", "crop_top", "crop_bottom"):
        assert abs(getattr(n.transform, k) - getattr(c.transform, k)) < 1e-3, k
    assert (n.transform.flip_h, n.transform.fit, n.opacity, n.fade_in, n.blend_mode) == (True, "fill", 0.5, 6, "screen")
    s = next(x for x in t.audio_tracks()[0].clips if x.start == a.start)
    assert (s.audio.gain_db, s.audio.pan, s.audio.fade_in, s.audio.fade_out) == (-6.5, -0.25, 5, 7) and s.link_id == n.link_id
    title = next(x for x in t.tracks[1].clips if x.kind == "title")
    assert title.generator.params["text"] == "Low tide\nsix o'clock" and title.generator.params["size"] == 90
    assert [(m.frame, m.name, m.note, m.duration) for m in t.markers] == [(10, "Start here", "a note", 0), (200, "Later", "", 24)]


def test_fcpxml_structure():
    p, tl = sample()
    text, _ = ix.fcpxml.write(p, tl)
    root = ET.fromstring(text)
    spine = root.find("library/event/project/sequence/spine")
    pos = F(3600)
    for e in spine:  # the storyline has no holes and no overlaps
        off, dur = (F(e.get(k).removesuffix("s")) for k in ("offset", "duration"))
        if e.tag != "transition":
            assert off == pos
            pos += dur
    assert pos - 3600 == F(tl.duration, 24)
    ids = [e.get("id") for e in root.find("resources")]
    assert len(ids) == len(set(ids)) and all(e.get("ref") in ids for e in root.iter() if e.get("ref") and e.tag != "text-style")
    assert root.find("resources/asset/media-rep").get("src") == "file:///media/day%201/shot%201.mov"


FCPX = """<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE fcpxml>
<fcpxml version="1.10"><resources>
<format id="r1" name="FFVideoFormat1080p2997" frameDuration="1001/30000s" width="1920" height="1080"/>
<asset id="r2" name="beach" start="0s" duration="300300/30000s" hasVideo="1" hasAudio="1" format="r1"><media-rep kind="original-media" src="beach.mov"/></asset>
<media id="r3" name="Nest"><sequence format="r1" duration="30030/30000s" tcStart="0s"><spine>
 <asset-clip ref="r2" offset="0s" duration="30030/30000s" start="60060/30000s" name="beach"/></spine></sequence></media>
</resources><library><event><project name="P"><sequence format="r1" tcStart="0s" tcFormat="NDF"><spine>
 <asset-clip ref="r2" offset="0s" name="one" duration="60060/30000s" audioRole="dialogue">
   <asset-clip ref="r2" lane="1" offset="15015/30000s" name="over" duration="15015/30000s" srcEnable="video"/>
   <asset-clip ref="r2" lane="2" offset="15015/30000s" name="top" duration="15015/30000s" srcEnable="video"/>
   <audio ref="r2" lane="-1" offset="0s" duration="30030/30000s" name="fx"/>
   <marker start="10010/30000s" duration="1001/30000s" value="hey"/>
 </asset-clip>
 <gap name="Gap" offset="60060/30000s" start="3600s" duration="30030/30000s"><spine lane="1" offset="3600s">
   <asset-clip ref="r2" name="s1" offset="0s" duration="15015/30000s"/><transition name="Cross Dissolve" offset="10010/30000s" duration="10010/30000s"/>
   <asset-clip ref="r2" name="s2" offset="15015/30000s" start="90090/30000s" duration="15015/30000s"/></spine></gap>
 <ref-clip ref="r3" offset="90090/30000s" name="Nest" duration="30030/30000s"/>
 <clip offset="120120/30000s" name="old" duration="30030/30000s" start="0s"><video ref="r2" offset="0s" duration="300300/30000s"><audio ref="r2" lane="-1" offset="0s" duration="300300/30000s"/></video></clip>
</spine></sequence></project></event></library></fcpxml>"""


def test_fcpxml_from_elsewhere(tmp_path):
    f = tmp_path / "x.fcpxml"
    f.write_text(FCPX)
    q, t, got = back(Project(), f)
    assert t.fps == F(30000, 1001)
    v = [[(c.name, c.start, c.end) for c in k.clips] for k in t.video_tracks()]
    assert v[0] == [("one", 0, 60), ("Nest", 90, 120), ("old", 120, 150)]
    assert v[1] == [("over", 15, 30), ("s1", 60, 75), ("s2", 75, 90)] and v[2] == [("top", 15, 30)]
    x = t.video_tracks()[1].transitions[0]
    assert (x.start, x.duration) == (70, 10)
    a = [[c.name for c in k.clips] for k in t.audio_tracks()]
    assert a[0][:1] == ["one"] and any("fx" in r for r in a) and "old" in a[0]
    assert [(m.frame, m.name) for m in t.markers] == [(10, "hey")]
    nest = q.timelines[1]
    assert nest.name == "Nest" and nest.tracks[0].clips[0].source_in == F(60060, 30000)
    assert got.media[0].path == str(tmp_path / "beach.mov") and len(got.media) == 1
    for bad in ("<a", "<xmeml/>", '<!DOCTYPE x [<!ENTITY a "b">]><fcpxml/>', "<fcpxml/>"):
        f.write_text(bad)
        with pytest.raises(ix.InterchangeError):
            ix.import_timelines(f)


# ---------------------------------------------------------------- OTIO


@pytest.mark.parametrize("fps", RATES)
def test_otio_keeps_everything(tmp_path, fps):
    p, tl = sample(fps)
    c = tl.tracks[0].clips[2]
    ramp = Animated((Keyframe(0, 0.0, "bezier"), Keyframe(20, 1.0)))
    tl = replace_clip(tl, replace(c, opacity=ramp, effects=(EffectInstance("blur.gaussian", {"radius": ramp}),), markers=(Marker(3, "in clip"),)))
    tl = replace(tl, tracks=tl.tracks + (Track(new_id(), "subtitle", "S1", (Clip(new_id(), "subtitle", "Hi", 5, 20, text="Hi\nthere"),)),))
    p = p.with_timeline(tl)
    out = tmp_path / "a.otio"
    ix.export_timeline(p, tl.id, out)
    q, t, got = back(p, out)
    assert q.media == p.media and got.warnings == ()

    def plain(x):
        same = {c.id: "" for k in x.tracks for c in k.clips}
        return [replace(k, clips=tuple(replace(c, id="") for c in k.clips),
                        transitions=tuple(replace(y, id="", clip_a=same.get(y.clip_a, "?"), clip_b=same.get(y.clip_b, "?")) for y in k.transitions)) for k in x.tracks]

    assert plain(t) == plain(tl)
    assert [replace(m, id="") for m in t.markers] == [replace(m, id="") for m in tl.markers]


def test_otio_plain_part_alone(tmp_path):
    """What another program sees, with our own metadata taken out."""
    p, tl = sample(F(30000, 1001))
    text, _ = ix.otio.write(p, tl)

    def strip(o):
        if isinstance(o, dict):
            return {k: {} if k == "metadata" else strip(v) for k, v in o.items()}
        return [strip(x) for x in o] if isinstance(o, list) else o

    f = tmp_path / "x.otio"
    f.write_text(json.dumps(strip(json.loads(text))))
    q, t, _ = back(p, f)
    assert t.fps == tl.fps and t.start_timecode == tl.start_timecode
    for got, want in zip(rows(t), rows(tl), strict=True):
        for a, b in zip(got, want, strict=True):
            assert (a[:3], a[4]) == (b[:3], b[4]) and abs(a[3] - b[3]) < F(1, 10**4)
    assert next(c for c in t.tracks[1].clips if c.kind == "title").generator.params["text"].startswith("Low tide")
    assert [(x.start, x.duration) for x in t.tracks[0].transitions] == [(x.start, x.duration) for x in tl.tracks[0].transitions]


def test_otio_compound_clips(tmp_path):
    p, tl = sample()
    p = ops.make_compound(p, tl.id, [c.id for t in tl.tracks for c in t.clips if c.start < 200 and c.media_id != "music"], "Nest")
    out = tmp_path / "a.otio"
    ix.export_timeline(p, tl.id, out)
    q, t, got = back(Project(media=p.media), out)
    assert ops.validate_project(q) == [] and len(q.timelines) == 2
    for f in range(0, p.timelines[0].duration, 7):
        a, b = ops.match_frame(p, p.timelines[0], f), ops.match_frame(q, t, f)
        assert (a and (a.media_id, a.time)) == (b and (b.media_id, b.time)), f
    # the flat formats open the compound clip up
    for kind in ("edl", "fcpxml"):
        ix.export_timeline(p, tl.id, tmp_path / f"a.{kind}")
        t = back(p, tmp_path / f"a.{kind}")[1]
        assert rows(t)[0] == rows(tl)[0]


def test_otio_bad_files(tmp_path):
    f = tmp_path / "x.otio"
    for bad in ("", "[]", "{}", '{"OTIO_SCHEMA":"Clip.1"}', '{"OTIO_SCHEMA":"Timeline.1","tracks":{"OTIO_SCHEMA":"Stack.1","children":[{"OTIO_SCHEMA":"Track.1","children":5}]}}'):
        f.write_text(bad)
        with pytest.raises(ix.InterchangeError):
            ix.import_timelines(f)
    old = {"OTIO_SCHEMA": "Timeline.1", "name": "old", "tracks": {"OTIO_SCHEMA": "Stack.1", "children": [
        {"OTIO_SCHEMA": "Track.1", "kind": "Video", "children": [
            {"OTIO_SCHEMA": "Clip.1", "name": "c", "source_range": None, "media_reference": {
                "OTIO_SCHEMA": "ExternalReference.1", "target_url": "c.mov",
                "available_range": {"OTIO_SCHEMA": "TimeRange.1", "start_time": {"rate": 25, "value": 50}, "duration": {"rate": 25, "value": 100}}}}]}]}}
    f.write_text(json.dumps(old))
    c = ix.import_timelines(f).timelines[0].tracks[0].clips[0]
    assert (c.start, c.duration, c.source_in) == (0, 96, 0)


def test_empty_timeline(tmp_path):
    tl = new_timeline()
    p = Project(timelines=(tl,))
    for kind in ("otio", "fcpxml"):
        ix.export_timeline(p, tl.id, tmp_path / f"a.{kind}")
        assert back(p, tmp_path / f"a.{kind}")[1].duration == 0
    ix.export_timeline(p, tl.id, tmp_path / "a.edl")
    with pytest.raises(ix.InterchangeError):
        ix.export_timeline(p, tl.id, tmp_path / "a.doc")


def test_source_time_survives_reverse():
    p, tl = sample()
    c = next(c for c in tl.tracks[0].clips if c.speed == -1.0)
    assert source_time(c, 0, tl.fps) > source_time(c, 5, tl.fps)


# ---------------------------------------------------------------- subtitles

SRT = """\ufeff1\r
00:00:01,000 --> 00:00:02,500\r
<i>Hello</i> &amp; {\\an8}welcome\r
second line\r
\r
2\r
00:00:02,500 --> 00:00:04,000\r
Next 5 < 6\r
\r
\r
3\r
00:00:03,000 --> 00:00:05,000 X1:10 X2:20\r
At the same time\r
4\r
00:00:06.5 --> 00:00:07.25\r
2024\r
\r
in the end\r
5\r
00:00:08,000 --> 00:00:08,000\r
gone\r
"""
VTT = """WEBVTT - title

NOTE a remark
that goes on

STYLE
::cue { color: red }

intro
00:01.000 --> 00:02.500 align:start position:10%
<v Mira>Hello</v> &lt;you&gt; <00:00:01.500><c.loud>there</c>

01:00:00.000 --> 01:00:01.000
An hour in
"""


def test_reading_subtitles(tmp_path):
    c = ix.read_subtitles(SRT)
    assert [(float(x.start), float(x.end), x.text) for x in c] == [
        (1.0, 2.5, "Hello & welcome\nsecond line"), (2.5, 4.0, "Next 5 < 6"), (3.0, 5.0, "At the same time"), (6.5, 7.25, "2024\n\nin the end")]
    c = ix.read_subtitles(VTT)
    assert [(float(x.start), float(x.end), x.text) for x in c] == [(1.0, 2.5, "Hello <you> there"), (3600, 3601, "An hour in")]
    f = tmp_path / "x.srt"
    f.write_bytes("1\n00:00:01,000 --> 00:00:02,000\ncafé\n".encode("cp1252"))
    assert ix.read_subtitle_file(f)[0].text == "café"
    f.write_bytes("1\n00:00:01,000 --> 00:00:02,000\ncafé\n".encode("utf-16"))
    assert ix.read_subtitle_file(f)[0].text == "café"
    f.write_text("nope")
    with pytest.raises(ix.InterchangeError):
        ix.read_subtitle_file(f)


@pytest.mark.parametrize("fps", RATES)
def test_subtitles_round_trip(fps):
    tl = ix.add_subtitles(new_timeline(fps=fps), ix.read_subtitles(SRT))
    assert ops.validate(tl) == [] and [t.name for t in tl.tracks if t.kind == "subtitle"] == ["S1", "S2"]
    cues = ix.cues_from_track(tl)
    for write in (ix.write_srt, ix.write_vtt):
        again = ix.add_subtitles(new_timeline(fps=fps), ix.read_subtitles(write(cues)))
        assert [[(c.start, c.end, c.text.replace("\n\n", "\n")) for c in t.clips] for t in tl.tracks if t.kind == "subtitle"] == \
               [[(c.start, c.end, c.text) for c in t.clips] for t in again.tracks if t.kind == "subtitle"]
    part = ix.cues_from_track(replace(tl, in_point=round(2 * fps), out_point=round(3 * fps)), in_range=True)
    assert part[0].start == 0 and part[0].text.startswith("Hello") and all(c.end <= F(round(3 * fps) - round(2 * fps)) / fps for c in part)
    assert ix.write_vtt([ix.Cue(F(0), F(1), "a < b --> c")]).split("\n")[3] == "a &lt; b \u2192 c"


# ---------------------------------------------------------------- markers


def test_markers():
    tl = new_timeline(fps=F(30000, 1001), drop_frame=True, start_timecode="01:00:00;00")
    marks = (Marker(45, "Boats, \"loud\"", "line one\nline two", "coral"), Marker(1800, "=SUM(A1)", duration=30), Marker(200000, "The end"))
    tl = replace(tl, markers=marks)
    sheet = ix.markers_to_csv(tl)
    assert "'=SUM(A1)" in sheet and "01:01:00;02" in sheet
    assert [replace(m, id="") for m in ix.markers_from_csv(sheet, tl)] == [replace(m, id="") for m in marks]


def test_chapters():
    tl = new_timeline(fps=F(25))
    tl = replace(tl, markers=(Marker(25 * 65 + 1, "Harbour  wall"), Marker(25 * 70, "", ""), Marker(25 * 200, "Home", color="coral")))
    assert ix.chapters_text(tl) == "0:00 Intro\n1:06 Harbour wall\n1:10 Chapter 2\n3:20 Home"
    assert any("Harbour" in x for x in ix.chapter_problems(tl))
    assert ix.chapters_text(tl, "coral") == "0:00 Intro\n3:20 Home" and "from three on" in ix.chapter_problems(tl, "coral")[0]
    long = replace(tl, markers=(Marker(0, "A"), Marker(25 * 3661, "B")))
    assert ix.chapters_text(long) == "0:00:00 A\n1:01:01 B" and ix.chapters_text(new_timeline()) == ""


def test_damaged_files_never_crash(tmp_path):
    p, tl = sample(seed=4)
    r = random.Random(5)
    for kind in ("edl", "fcpxml", "otio"):
        f = tmp_path / f"a.{kind}"
        ix.export_timeline(p, tl.id, f)
        good = f.read_text()
        for _ in range(60):
            s = good
            for _ in range(r.randint(1, 6)):
                i, n = r.randrange(len(s)), r.randint(1, 30)
                s = s[:i] + r.choice(("", "0", "-1", "null", "\"", "9" * 9, s[-n:])) + s[i + r.choice((0, 1, n)):]
            f.write_text(s)
            try:
                got = ix.import_timelines(f)
            except ix.InterchangeError:
                continue
            for t in got.timelines:
                ops.validate(t)
