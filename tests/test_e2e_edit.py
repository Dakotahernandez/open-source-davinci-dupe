"""A realistic edit, from files of mixed kinds to a finished one, measured and not judged by eye."""

import os
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from helpers import beep_times, decode_file, make_clip, read_number
from splicewell.engine.cpu import CpuRenderer
from splicewell.engine.plan import plan_frame
from splicewell.export import encoders as enc
from splicewell.export import presets
from splicewell.export.exporter import ExportSettings, export
from splicewell.media.probe import probe
from splicewell.media.reader import MediaSource
from splicewell.model import (
    Clip,
    ClipAudio,
    EffectInstance,
    Grade,
    GradeNode,
    Marker,
    Transition,
    new_id,
    new_project,
    source_time,
)

FILM, NTSC = Fraction(24000, 1001), Fraction(30000, 1001)
W, H = 640, 360


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    d = tmp_path_factory.mktemp("e2e")
    every = tuple(k / 2 for k in range(1, 9))
    return [probe(p) for p in (
        make_clip(d / "film.mp4", 72, (640, 360), FILM, rate=48000, beep_at=every),
        make_clip(d / "pal.mov", 75, (320, 180), Fraction(25), rate=44100, beep_at=every, offset=1000),
        make_clip(d / "ntsc.mkv", 120, (480, 270), NTSC, rate=32000, beep_at=every, offset=2000),
        make_clip(d / "phone.mp4", 180, (180, 320), Fraction(60), rate=48000, beep_at=every, offset=3000),
    )]


def cut(item, start, n, at="0", **kw):
    return Clip(new_id(), "media", item.name, start, n, media_id=item.id, source_in=Fraction(at), **kw)


@pytest.fixture(scope="module")
def edit(media):
    """150 frames at 25: film, dissolve, PAL, NTSC at double speed with a grade, phone clip in the corner, title, blur."""
    film, pal, ntsc, phone = media
    red = GradeNode(effects=(EffectInstance("color.exposure", {"stops": 0.5}),))
    a = cut(film, 0, 40, "1/4")
    b = cut(pal, 40, 35, "1/2")
    c = cut(ntsc, 75, 40, "3/16", speed=2.0, grade=Grade((red,)))
    d = cut(pal, 115, 35, "0", effects=(EffectInstance("blur.gaussian", {"radius_x": 30.0, "radius_y": 30.0}),))
    corner = cut(phone, 80, 30, "1/2")
    corner = replace(corner, transform=replace(corner.transform, scale_x=0.4, scale_y=0.4, x=220.0, y=90.0))
    title = Clip(new_id(), "title", "Hello", 5, 25, generator=EffectInstance("title.text", {"text": "HELLO", "size": 200.0, "color": (1.0, 1.0, 1.0, 1.0)}))
    p = new_project("Edit", width=W, height=H, fps=Fraction(25), video=2, audio=2)
    tl = p.timelines[0]
    v1, v2, a1, a2 = tl.tracks
    fades = ClipAudio(fade_in=5, fade_out=5)
    v1 = replace(v1, clips=(a, b, c, d), transitions=(Transition(new_id(), "transition.dissolve", a.id, b.id, 35, 10),))
    v2 = replace(v2, clips=(title, corner))
    sa, sb = cut(film, 0, 40, "1/4", audio=fades), cut(pal, 40, 35, "1/2")
    a1 = replace(a1, clips=(sa, sb, cut(pal, 115, 35, "0")), transitions=(Transition(new_id(), "transition.dissolve", sa.id, sb.id, 35, 10),))
    a2 = replace(a2, clips=(cut(phone, 80, 30, "1/2"),), gain_db=-6.0)
    tl = replace(tl, tracks=(v1, v2, a1, a2), markers=(Marker(40, "Second shot"), Marker(115, "Out of focus")))
    return replace(p, media=tuple(media), timelines=(tl,)), tl.id


def number_at(p, tl, clip, frame):
    """The number the source shows at a timeline frame."""
    item = p.media_item(clip.media_id)
    first = {"film.mp4": 0, "pal.mov": 1000, "ntsc.mkv": 2000, "phone.mp4": 3000}[item.name]
    return first + int(source_time(clip, frame - clip.start, tl.fps) * item.video.fps + Fraction(1, 1000))


@pytest.mark.e2e
@pytest.mark.slow
def test_the_whole_edit(edit, tmp_path):
    p, tid = edit
    tl = p.timelines[0]
    out = tmp_path / "edit.mp4"
    export(p, tid, ExportSettings(str(out), chapters=True))
    frames, sound, rate = decode_file(out)
    assert len(frames) == 150 and abs(len(sound) / rate - 6) < 0.03
    a, b, c, d = tl.tracks[0].clips
    for clip, at in ((a, (0, 3, 20, 34)), (b, (46, 60, 74)), (c, (75, 76, 95, 114))):
        for f in at:
            assert read_number(frames[f]) == number_at(p, tl, clip, f), f
    corner = tl.tracks[1].clips[1]
    for f in (80, 95, 109):
        h, w = round(H * 0.4), round(H * 0.4 * 180 / 320)
        x, y = round(W / 2 + 220 - w / 2), round(H / 2 + 90 - h / 2)
        assert read_number(frames[f][y : y + h, x : x + w]) == number_at(p, tl, corner, f), f
    # What was written looks like what the renderer drew, everywhere and in flat places.
    r = CpuRenderer(MediaSource())
    for f in (10, 40, 90, 130):
        want = r.render(plan_frame(p, tid, f), W, H)[..., :3].clip(0, 1) * 255
        diff = np.abs(frames[f].astype(np.float32) - want)
        assert diff.mean() < 2.5, f
        flat = [(slice(150, 170), slice(20, 40)), (slice(300, 330), slice(300, 330))]
        for s in flat:
            assert np.abs(frames[f][s].mean((0, 1)) - want[s].mean((0, 1))).max() < 2.5, (f, s)
    assert frames[15][120:240, 100:540].min(-1).max() > 235  # the title is there
    # Beeps: each source beeps every half second from its own start.
    want = sorted([x - 0.25 for x in (0.5, 1.0, 1.5)] + [40 / 25 + x - 0.5 for x in (1.0, 1.5)] + [115 / 25 + x for x in (0.5, 1.0)]
                  + [80 / 25 + x - 0.5 for x in (1.0, 1.5)])
    got = beep_times(sound, rate, 0.04)
    for t in want:
        if t < 1.3 or t > 1.9:  # leave the crossfade out, where levels are low
            assert min(abs(t - g) for g in got) < 0.01, (t, got)
    with av.open(str(out)) as f:
        assert [round(float(ch["start"] * ch["time_base"]), 2) for ch in f.chapters()] == [0.0, 1.6, 4.6]


@pytest.mark.e2e
@pytest.mark.slow
@pytest.mark.parametrize("rate,box,sound", [(44100, "mp4", "aac"), (48000, "mov", "pcm24"), (32000, "mkv", "opus")])
def test_no_drift_in_a_minute(tmp_path, rate, box, sound):
    """29.97 with sound at another rate on a 23.976 timeline: beeps and pictures stay put to the end."""
    beeps = (0.5, 1.0, 15.0, 30.0, 45.0, 59.0, 59.5)
    item = probe(make_clip(tmp_path / "long.mov", 1800, (160, 90), NTSC, rate=rate, beep_at=beeps))
    p = new_project(width=160, height=90, fps=FILM)
    tl = p.timelines[0]
    n = 1438  # 59.98 s
    v, a = cut(item, 0, n), cut(item, 0, n)
    tl = replace(tl, tracks=tuple(replace(t, clips=(v,)) if t is tl.video_tracks()[0] else replace(t, clips=(a,)) if t is tl.audio_tracks()[0] else t
                                  for t in tl.tracks))
    p = replace(p, media=(item,), timelines=(tl,))
    out = tmp_path / f"out.{box}"
    export(p, tl.id, ExportSettings(str(out), box, audio_codec=sound, speed="fast"))
    frames, snd, hz = decode_file(out)
    with av.open(str(out)) as c:
        first = next(c.decode(audio=0))
        lead = float(first.pts * first.time_base)
        times = [float(f.pts * f.time_base) for f in c.decode(video=0)] if box != "mkv" else None
    assert np.allclose(np.array(beep_times(snd, hz)) + lead, beeps, atol=0.01)
    assert len(frames) == n
    for f in (0, 1, 24, 360, 720, 1200, n - 1):
        assert read_number(frames[f]) == int(Fraction(f) / FILM * NTSC + Fraction(1, 1000)), f
    if times:
        assert abs(times[-1] - float((len(times) - 1) / FILM)) < 0.002 or len(times) < n


def playable(path: str, preset: presets.Preset) -> None:
    s = preset.settings()
    if os.path.isdir(path):
        files = sorted(Path(path).iterdir())
        assert len(files) == 4
        path = str(files[2])
    with av.open(path) as c:
        assert bool(c.streams.video) == bool(s.video_codec) and bool(c.streams.audio) == bool(s.audio_codec)
        if s.video_codec:
            f = [x for x in c.decode(video=0)]
            assert f and (min(f[0].width, f[0].height) == (s.short_side or min(s.width or W, s.height or H)))
            assert f[-1].to_ndarray(format="rgb24").std() > 10
    if s.audio_codec:
        with av.open(path) as c:
            assert sum(f.samples for f in c.decode(audio=0)) > 1000


SMALL = ("small", "gif", "still", "podcast", "sound-master", "sequence")


@pytest.mark.e2e
@pytest.mark.parametrize("pid", [pytest.param(k, marks=() if k in SMALL else pytest.mark.slow) for k in presets.PRESETS])
def test_every_preset_writes_a_playable_file(edit, tmp_path, pid):
    p, tid = edit
    preset = presets.PRESETS[pid]
    path = str(tmp_path / f"o{presets.extension(preset.settings())}")
    n = 1 if pid == "still" else 25 if not preset.values["video_codec"] else 4
    playable(export(p, tid, preset.settings(path, start=8, end=8 + n, hardware=False)), preset)
    assert not [f for f in os.listdir(tmp_path) if "partial" in f]


@pytest.mark.e2e
@pytest.mark.slow
def test_every_codec_in_every_container(edit, tmp_path):
    p, tid = edit
    for box in enc.CONTAINERS.values():
        for codec in box.video or ("",):
            for sound in box.sound or ("",):
                out = str(tmp_path / f"{box.id}-{codec}-{sound}{box.ext}")
                done = export(p, tid, ExportSettings(out, box.id, codec, sound, width=256, height=144, start=0, end=3, hardware=False, speed="fast"))
                done = done if os.path.isfile(done) else str(sorted(Path(done).iterdir())[0])
                with av.open(done) as c:
                    if codec:
                        assert read_number(next(c.decode(video=0)).to_ndarray(format="rgb24")) == 5, (box.id, codec)  # a quarter second into 23.976
