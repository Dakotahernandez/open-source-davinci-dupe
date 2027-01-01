import wave
from dataclasses import replace
from fractions import Fraction

import av
import numpy as np
import pytest

from helpers import beep_times, project_with
from splicewell.audio.mixer import GRID, Mixer, frame_to_sample
from splicewell.media.probe import probe
from splicewell.model import (
    Animated,
    Clip,
    ClipAudio,
    EffectInstance,
    Keyframe,
    Timeline,
    Track,
    Transition,
    new_id,
    new_project,
    replace_track,
)

R = 48000


def write_wav(path, x, rate=R):
    x = np.asarray(x, np.float32)
    x = x[:, None] if x.ndim == 1 else x
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1]), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes((np.clip(x, -1, 1) * 32767).round().astype("<i2").tobytes())
    return path


def tone(f, seconds, level=0.25, rate=R):
    return level * np.sin(2 * np.pi * f * np.arange(int(seconds * rate)) / rate)


@pytest.fixture(scope="module")
def sounds(tmp_path_factory):
    d = tmp_path_factory.mktemp("sounds")
    rng = np.random.default_rng(4)
    return {
        "dc": write_wav(d / "dc.wav", np.full((4 * R, 2), 0.25)),
        "tone": write_wav(d / "tone.wav", np.stack([tone(440, 4), tone(660, 4)], 1)),
        "tone441": write_wav(d / "tone441.wav", tone(440, 4, rate=44100), 44100),
        "noise": write_wav(d / "noise.wav", rng.normal(size=(4 * R, 2)) * 0.1),
        "beeps": write_wav(d / "beeps.wav", tone(1000, 4) * ((np.arange(4 * R) % (R // 2)) < 1920)),
    }


def one(path, clips=({},), fps=Fraction(24), track=None, **tl_kw):
    """A project with clips of one file on A1. Each dict gives Clip fields."""
    p = new_project(fps=fps, **tl_kw)
    m = probe(path)
    tl = p.timelines[0]
    made = tuple(Clip(**({"id": new_id(), "kind": "media", "name": "c", "start": 0, "duration": 48, "media_id": m.id} | c)) for c in clips)
    a = replace(tl.audio_tracks()[0], clips=made, **(track or {}))
    return replace(p, media=(m,), timelines=(replace_track(tl, a),)), tl.id


def fx(kind, **p):
    return EffectInstance(kind, p)


def edit(p, tid, fn, i=0):
    tl = p.timeline(tid)
    return p.with_timeline(replace_track(tl, fn(tl.audio_tracks()[i])))


def test_block_size_never_changes_the_sound(sounds):
    clips = [
        dict(audio=ClipAudio(gain_db=Animated((Keyframe(0, -12.0), Keyframe(30, 0.0, "bezier"), Keyframe(40, -6.0))), fade_in=6)),
        dict(start=48, speed=1.5, source_in=Fraction(1, 2), audio=ClipAudio(pan=0.4)),
        dict(start=96, duration=24, speed=0.7, audio=ClipAudio(preserve_pitch=False), effects=(fx("audio.reverb"),)),
    ]
    track = dict(effects=(fx("audio.eq", b1_gain=6.0), fx("audio.compressor", threshold=-30.0)), gain_db=-3.0,
                 pan=Animated((Keyframe(0, -1.0), Keyframe(100, 1.0))))
    p, tid = one(sounds["noise"], clips, track=track, master_effects=(fx("audio.limiter"),))
    n = 4 * R
    whole = Mixer().render(p, tid, 0, n)
    for size in (512, 4096):
        m = Mixer()
        assert np.array_equal(np.concatenate([m.render(p, tid, a, min(size, n - a)) for a in range(0, n, size)]), whole)
    m = Mixer()
    m.render(p, tid, 3 * R, 700)
    assert np.array_equal(m.render(p, tid, 0, 9000), whole[:9000]), "a jump back starts clean"
    late = Mixer().render(p, tid, 2 * R + 77, 9000)
    assert np.abs(late - whole[2 * R + 77 :][:9000]).max() < 2e-3, "pre-roll brings effects to where they would be"


def test_edges_are_exact_and_do_not_click(sounds):
    p, tid = one(sounds["dc"], [dict(start=10, duration=11)], fps=Fraction(30000, 1001))
    tl = p.timeline(tid)
    x = Mixer().render(p, tid, 0, R)[:, 0]
    a, b = frame_to_sample(10, tl), frame_to_sample(21, tl)
    on = np.flatnonzero(x)
    assert (on[0], on[-1]) == (a, b - 1)
    assert np.allclose(x[a + 48 : b - 48], 0.25, atol=1e-4)
    assert np.abs(np.diff(x)).max() < 0.25 / 40


def test_a_split_take_plays_on_untouched(sounds):
    for path in (sounds["noise"], sounds["tone441"]):
        for fps in (Fraction(24), Fraction(30000, 1001)):
            whole, tid = one(path, [dict(source_in=Fraction(1, 7))], fps=fps)
            cut = [dict(duration=17, source_in=Fraction(1, 7)), dict(start=17, duration=31, source_in=Fraction(1, 7) + 17 / fps)]
            parts, tid2 = one(path, cut, fps=fps)
            n = frame_to_sample(48, whole.timeline(tid)) - 100
            assert np.abs(Mixer().render(whole, tid, 0, n) - Mixer().render(parts, tid2, 0, n)).max() < 1e-6


def test_fades_pan_and_automation(sounds):
    for shape, half in (("linear", 0.5), ("equal_power", 0.7071), ("s_curve", 0.5)):
        p, tid = one(sounds["dc"], [dict(audio=ClipAudio(fade_in=24, fade_out=12, fade_shape=shape))])
        x = Mixer().render(p, tid, 0, 2 * R)[:, 0] / 0.25
        assert x[R // 2] == pytest.approx(half, abs=1e-3) and x[-R // 4] == pytest.approx(half, abs=1e-3) and x[R + 100] == pytest.approx(1, abs=1e-3)
        assert np.abs(np.diff(x)).max() < 2e-4
    p, tid = one(sounds["dc"], [dict(audio=ClipAudio(pan=1.0))])
    x = Mixer().render(p, tid, R, 100)
    assert np.allclose(x[:, 0], 0, atol=1e-6) and np.allclose(x[:, 1], 0.25, atol=1e-4)
    p, tid = one(sounds["dc"], track=dict(gain_db=Animated((Keyframe(12, 0.0), Keyframe(36, -20.0)))), master_gain_db=6.0206)
    x = Mixer().render(p, tid, 0, 2 * R)[:, 0] / 0.5
    assert x[R // 4] == pytest.approx(1, abs=1e-3) and x[R] == pytest.approx(10 ** (-10 / 20), rel=1e-3) and x[-200] == pytest.approx(0.1, rel=2e-3)
    assert np.abs(np.diff(x[300:-300])).max() < 1e-4, "no steps in the automation"


def test_crossfades(sounds):
    for shape, mid in (("equal_power", 2 * 0.7071), ("equal_gain", 1.0)):
        clips = [dict(id="a", duration=24), dict(id="b", start=24, duration=24, source_in=Fraction(1))]
        p, tid = one(sounds["dc"], clips)
        p = edit(p, tid, lambda t, s=shape: replace(t, transitions=(Transition("t", "audio.crossfade", "a", "b", 18, 12, {"shape": s}),)))
        x = Mixer().render(p, tid, 0, 2 * R)[:, 0] / 0.25
        assert x[R] == pytest.approx(mid, abs=2e-3) and x[R // 2] == pytest.approx(1, abs=2e-3)
        assert np.abs(np.diff(x[200:-200])).max() < 2e-4


@pytest.mark.parametrize("suffix,codec", [("mp4", "aac"), ("mov", "pcm_s16le"), ("mkv", "aac"), ("mp3", "libmp3lame")])
@pytest.mark.parametrize("late", [0.0, 0.25])
def test_sound_lands_within_a_millisecond(tmp_path, suffix, codec, late):
    if suffix == "mp3" and late:
        return
    path, rate = tmp_path / f"x.{suffix}", 44100
    x = np.random.default_rng(1).normal(size=6 * rate) * 0.1 * (np.arange(6 * rate) // 9000 % 2)
    x = np.convolve(x, np.ones(16) / 4, "same").astype(np.float32)
    with av.open(str(path), "w") as c:
        if suffix != "mp3":
            v = c.add_stream("libx264", rate=25, options={"preset": "ultrafast"})
            v.width, v.height, v.pix_fmt = 64, 64, "yuv420p"
        a = c.add_stream(codec, rate=rate)
        a.layout = "stereo"
        if suffix != "mp3":
            for i in range(150):
                f = av.VideoFrame.from_ndarray(np.full((64, 64, 3), i, np.uint8), "rgb24")
                f.pts, f.time_base = i, Fraction(1, 25)
                c.mux(v.encode(f))
            c.mux(v.encode(None))
        rs = av.AudioResampler(a.codec_context.format, "stereo", rate)
        for k in range(0, len(x), 1024):
            f = av.AudioFrame.from_ndarray(np.stack([x[k : k + 1024]] * 2), "fltp", "stereo")
            f.sample_rate, f.pts, f.time_base = rate, k + int(late * rate), Fraction(1, rate)
            for g in rs.resample(f):
                c.mux(a.encode(g))
        c.mux(a.encode(None))
    p, tid = one(path, [dict(duration=150)], fps=Fraction(25), sample_rate=rate)
    for start in (0, 3 * rate):  # from the top, and after a seek into the file
        got = Mixer().render(p, tid, start, rate)[:, 0]
        want = np.zeros(2 * rate)
        lo = start - int(late * rate) - rate // 2
        want[max(0, -lo) :] = x[max(lo, 0) : lo + 2 * rate]
        size = 1 << 18
        cc = np.fft.irfft(np.fft.rfft(got, size) * np.conj(np.fft.rfft(want, size)), size)
        k = int(np.argmax(cc))
        k = k - size if k > size // 2 else k
        assert abs(k + rate // 2) <= rate / 1000


def test_speed_reverse_and_ramps(sounds):
    def pitch(x):
        s = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        return np.argmax(s) * R / len(x)

    for speed in (0.5, 1.5, -1.0, -2.0):
        p, tid = one(sounds["tone"], [dict(speed=speed, duration=30, source_in=Fraction(0 if speed > 0 else 7, 2))])
        x = Mixer().render(p, tid, 4800, R)[:, 0]
        assert pitch(x) == pytest.approx(440, abs=1.5) and np.abs(x).max() < 0.27
        if abs(speed) != 1:
            q = edit(p, tid, lambda t: replace(t, clips=(replace(t.clips[0], audio=ClipAudio(preserve_pitch=False)),)))
            assert pitch(Mixer().render(q, tid, 4800, R)[:, 0]) == pytest.approx(440 * abs(speed), abs=1.5)
    # beeps every half second, at twice the speed: every quarter
    for keep in (True, False):
        p, tid = one(sounds["beeps"], [dict(speed=2.0, duration=35, audio=ClipAudio(preserve_pitch=keep))])
        got = beep_times(Mixer().render(p, tid, 0, 3 * R // 2), R, 0.05)
        assert np.allclose(got, [0, 0.25, 0.5, 0.75, 1.0, 1.25], atol=0.012 if keep else 0.001)
    ramp = Animated((Keyframe(0, 1.0), Keyframe(47, 3.0)))
    p, tid = one(sounds["beeps"], [dict(speed=ramp, audio=ClipAudio(preserve_pitch=False))])
    from splicewell.model import source_time

    c = p.timeline(tid).audio_tracks()[0].clips[0]
    got = beep_times(Mixer().render(p, tid, 0, 2 * R), R, 0.05)
    at = [float(source_time(c, t * 24, Fraction(24))) for t in got]
    assert len(at) == 8 and np.allclose(at, np.arange(8) / 2, atol=0.004), "sound follows the same ramp as the picture"
    p, tid = one(sounds["tone"], [dict(speed=0.0)])
    assert not Mixer().render(p, tid, 0, R).any()


def test_rates_and_channels(sounds, tmp_path):
    p, tid = one(sounds["tone441"])
    x = Mixer().render(p, tid, 0, 2 * R)
    want = tone(440, 2)
    assert np.abs(x[500:-500, 0] - want[500:-500]).max() < 2e-3 and np.array_equal(x[:, 0], x[:, 1])
    for cmap, f in (("left", (440, 440)), ("right", (660, 660)), ("swap", (660, 440))):
        p, tid = one(sounds["tone"], [dict(audio=ClipAudio(channel_map=cmap))])
        x = Mixer().render(p, tid, 4800, R)
        assert tuple(int(np.argmax(np.abs(np.fft.rfft(x[:, i])))) for i in (0, 1)) == f
    six = np.zeros((R, 6))
    six[:, 2] = 0.5  # centre
    six[:, 3] = 0.9  # low frequency channel, left out
    six[:, 5] = 0.1  # right surround
    path = tmp_path / "six.wav"
    with av.open(str(path), "w") as c:
        a = c.add_stream("pcm_s16le", rate=R)
        a.layout = "5.1"
        f = av.AudioFrame.from_ndarray((six * 32767).astype(np.int16).reshape(1, -1).copy(), "s16", "5.1")
        f.sample_rate, f.pts = R, 0
        c.mux(a.encode(f))
        c.mux(a.encode(None))
    p, tid = one(path, [dict(duration=20)])
    x = Mixer().render(p, tid, 9600, 10)[5]
    assert np.allclose(x, [0.5 * 0.7071, 0.6 * 0.7071], atol=1e-3)


def test_mute_solo_disabled_and_missing(sounds, tmp_path):
    p, tid = one(sounds["dc"])
    tl = p.timeline(tid)
    a1, a2 = tl.audio_tracks()
    both = p.with_timeline(replace_track(tl, replace(a2, clips=(replace(a1.clips[0], id="z"),))))
    level = lambda q: float(Mixer().render(q, tid, R, 10)[0, 0])  # noqa: E731
    assert level(both) == pytest.approx(0.5, abs=1e-3)
    assert level(edit(both, tid, lambda t: replace(t, solo=True))) == pytest.approx(0.25, abs=1e-3)
    assert level(edit(both, tid, lambda t: replace(t, muted=True))) == pytest.approx(0.25, abs=1e-3)
    assert level(edit(p, tid, lambda t: replace(t, clips=(replace(t.clips[0], enabled=False),)))) == 0
    gone = replace(p, media=(replace(p.media[0], path=str(tmp_path / "gone.wav")),))
    assert level(gone) == 0
    assert Mixer().render(p, "nothing", 0, 10).shape == (10, 2)
    empty = new_project()
    assert not Mixer().render(empty, empty.timelines[0].id, 0, 5000).any()


def test_compound_clips(sounds):
    p, tid = one(sounds["tone441"], [dict(duration=72)])
    inner = replace(p.timeline(tid), id="inner", sample_rate=44100, fps=Fraction(30))
    inner = replace_track(inner, replace(inner.audio_tracks()[0], clips=(replace(inner.audio_tracks()[0].clips[0], duration=90),)))
    outer = Timeline("outer", "o", tracks=(Track("t", "audio", "A1", clips=(
        Clip("k", "compound", "k", 24, 48, timeline_id="inner", source_in=Fraction(1, 2)),)),))
    q = replace(p, timelines=(outer, inner))
    x = Mixer().render(q, "outer", 0, 3 * R)[:, 0]
    assert not x[:R].any()
    want = 0.25 * np.sin(2 * np.pi * 440 * (np.arange(2 * R) / R + 0.5))
    assert np.abs(x[R + 200 : -200] - want[200:-200]).max() < 3e-3
    fast = q.with_timeline(replace_track(outer, replace(outer.tracks[0], clips=(replace(outer.tracks[0].clips[0], speed=1.25),))))
    y = Mixer().render(fast, "outer", R, R)[:, 0]
    assert np.argmax(np.abs(np.fft.rfft(y))) == pytest.approx(440, abs=1)
    loop = q.with_timeline(replace_track(inner, replace(inner.audio_tracks()[0], clips=(Clip("x", "compound", "x", 0, 10, timeline_id="outer"),))))
    Mixer().render(loop, "outer", 0, R)  # a timeline that holds itself ends somewhere


def test_edits_while_playing_do_not_click(sounds):
    p, tid = one(sounds["dc"], [dict(duration=90)])
    m, out = Mixer(), []
    tl = p.timeline(tid)
    steps = {4: lambda q: edit(q, tid, lambda t: replace(t, gain_db=-12.0)), 8: lambda q: edit(q, tid, lambda t: replace(t, muted=True)),
             12: lambda q: edit(q, tid, lambda t: replace(t, muted=False)), 16: lambda q: edit(q, tid, lambda t: replace(t, clips=())),
             20: lambda q: q.with_timeline(replace(tl, master_gain_db=-6.0))}
    for i in range(26):
        p = steps.get(i, lambda q: q)(p)
        out.append(m.render(p, tid, R // 2 + i * 1024, 1024))
    x = np.concatenate(out)[:, 0]
    assert np.abs(np.diff(x)).max() < 0.25 / 1000 * 1.2
    assert x[8 * 1024 - 1] == pytest.approx(0.25 * 10 ** (-12 / 20), abs=1e-3)
    assert x[12 * 1024 - 1] == 0 and x[20 * 1024 - 1] == 0 and x[-1] == pytest.approx(0.125, abs=1e-3)


def test_meters_and_ducking(sounds):
    p, tid = one(sounds["tone"])
    tl = p.timeline(tid)
    a1, a2 = tl.audio_tracks()
    music = replace(a2, clips=(replace(a1.clips[0], id="z", duration=48),),
                    effects=(fx("audio.ducker", source=a1.id, amount=20.0, attack=5.0),))
    q = p.with_timeline(replace_track(tl, music))
    m = Mixer()
    m.render(q, tid, 0, R)
    got = m.meters
    assert set(got) == {a1.id, a2.id, "master"}
    assert got[a1.id][0] == pytest.approx(0.25, rel=0.02) and got[a1.id][2] == pytest.approx(0.25 / 2**0.5, rel=0.03)
    assert got[a2.id][0] == pytest.approx(0.025, rel=0.05)
    m.pending = lambda: R  # nothing was heard yet
    assert m.meters[a1.id][0] == pytest.approx(0.25, rel=0.02)


def test_getting_ready_in_the_background(sounds):
    import time

    p, tid = one(sounds["noise"])
    m = Mixer()
    assert not m.ready(p, tid, 0, R)
    m.prefetch(p, tid, 0, R)
    t0 = time.monotonic()
    while not m.ready(p, tid, 0, R) and time.monotonic() - t0 < 5:
        time.sleep(0.01)
    assert m.ready(p, tid, 0, R)


def test_the_cache_stays_small(sounds):
    from splicewell.audio.source import AudioSource

    src = AudioSource(cache_bytes=600_000)
    p, tid = one(sounds["noise"], [dict(duration=96)])
    a = Mixer(src).render(p, tid, 0, 4 * R)
    assert src._bytes <= 600_000 + (1 << 16) * 8
    assert np.array_equal(a, Mixer().render(p, tid, 0, 4 * R))
    src.close()


def test_pieces_are_the_same_through_many_clips(sounds):
    clips = [dict(start=i * 2, duration=2, source_in=Fraction(i % 40, 12)) for i in range(400)]
    p, tid = one(sounds["noise"], clips)
    m = Mixer()
    x = m.render(p, tid, 0, 10 * GRID)
    assert np.abs(x).max() > 0.2
    assert np.array_equal(Mixer().render(p, tid, 30 * R, 5000), m.render(p, tid, 30 * R, 5000))


def test_old_helper_project_still_mixes(clips):
    p, tid = project_with([clips["a"], clips["b"]])
    x = Mixer().render(p, tid, 0, 2 * R)
    assert np.allclose(beep_times(x, R), [0.5, 1.5], atol=0.003)


@pytest.mark.slow
def test_eight_tracks_run_ten_times_faster_than_real_time(sounds):
    import time

    p, tid = one(sounds["noise"], [dict(duration=96)], audio=8)
    tl = p.timeline(tid)
    c = tl.audio_tracks()[0].clips[0]
    for t in tl.audio_tracks():
        effects = (fx("audio.eq", lc_on=True, ls_gain=2.0, b1_gain=3.0, b2_gain=-3.0, b3_gain=2.0, hs_gain=2.0), fx("audio.compressor"))
        tl = replace_track(tl, replace(t, clips=(replace(c, id=new_id()),), effects=effects))
    p, m = p.with_timeline(tl), Mixer()
    m.render(p, tid, 0, R // 2)
    t0 = time.process_time()
    m.render(p, tid, R // 2, 3 * R)
    assert 3 / (time.process_time() - t0) > 10
