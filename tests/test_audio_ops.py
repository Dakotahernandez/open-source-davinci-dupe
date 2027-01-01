from dataclasses import replace

import numpy as np
import pytest

from splicewell.audio import ops
from splicewell.audio.loudness import measure
from splicewell.audio.mixer import Mixer
from splicewell.model import Animated, Keyframe, evaluate, new_project, replace_track
from test_audio_mixer import R, one, tone, write_wav


@pytest.fixture(scope="module")
def talk(tmp_path_factory):
    d = tmp_path_factory.mktemp("talk")
    on = (np.arange(4 * R) >= R) & (np.arange(4 * R) < 2 * R)
    return write_wav(d / "talk.wav", tone(300, 4, 0.3) * on)


def test_normalise(talk, tmp_path):
    quiet = write_wav(tmp_path / "q.wav", tone(1000, 4, 0.02))
    p, tid = one(quiet, [dict(id="a"), dict(id="b", start=48, duration=24)])
    p = p.with_timeline(ops.add_clip_gain(p.timeline(tid), {"b": -6.0}))
    levels = ops.measure_clips(p, tid, ["a", "b"], Mixer())
    assert levels["a"][0] - levels["b"][0] == pytest.approx(6, abs=0.1)
    gains = ops.normalise_gains(levels, "loudness", -20.0)
    done = p.with_timeline(ops.add_clip_gain(p.timeline(tid), gains))
    assert measure(Mixer().render(done, tid, 0, 2 * R), R).integrated == pytest.approx(-20, abs=0.1)
    assert measure(Mixer().render(done, tid, 2 * R, R), R).integrated == pytest.approx(-20, abs=0.1)
    peak = ops.normalise_gains(levels, "peak", -3.0, together=True)
    assert peak["a"] == peak["b"] == pytest.approx(-3 - 20 * np.log10(0.02), abs=0.1)
    assert ops.normalise_gains({"x": (-40.0, -2.0)}, "loudness", -14)["x"] == pytest.approx(1.0)  # held by the peak
    assert ops.normalise_gains({"x": (-120.0, -120.0)}) == {}


def test_gain_shift_moves_every_key():
    a = Animated((Keyframe(0, -3.0), Keyframe(9, 0.0)))
    assert [k.value for k in ops.shift_gain(a, 2.0).keys] == [-1.0, 2.0]


def test_duck_music_under_speech(talk):
    p, tid = one(talk, [dict(duration=96)])
    tl = p.timeline(tid)
    speech, music = tl.audio_tracks()
    parts = ops.speech_parts(p, tid, [speech.id], Mixer())
    assert parts == [(24, 48)]
    out = ops.duck_track(tl, music.id, parts, 12.0, 0.25, 0.5)
    g = out.track(music.id).gain_db
    assert [evaluate(g, f) for f in (0, 18, 24, 40, 48, 60, 90)] == [0, 0, -12, -12, -12, 0, 0]
    close = ops.duck_track(tl, music.id, [(24, 40), (45, 60)], 12.0, 0.25, 0.8).track(music.id).gain_db
    assert all(evaluate(close, f) == -12 for f in range(24, 61))
    locked = replace_track(tl, replace(music, locked=True))
    assert ops.duck_track(locked, music.id, parts) is locked


def test_generators_and_recordings():
    p = new_project()
    tl = p.timelines[0]
    c = ops.generator_clip("audio.tone", 0, 48, freq=440.0, level=-12.0)
    p = p.with_timeline(replace_track(tl, replace(tl.audio_tracks()[0], clips=(c,))))
    x = Mixer().render(p, tl.id, 4800, R)
    assert np.argmax(np.abs(np.fft.rfft(x[:, 0]))) == 440 and np.abs(x).max() == pytest.approx(10 ** (-12 / 20), rel=1e-3)
    n = ops.generator_clip("audio.noise", 0, 48, level=-30.0)
    q = p.with_timeline(replace_track(tl, replace(tl.audio_tracks()[0], clips=(n,))))
    x = Mixer().render(q, tl.id, 4800, R)
    assert 20 * np.log10(x.std()) == pytest.approx(-30, abs=1)
    r = ops.recording_clip("m", "Voice", 10, 2.0, 0.05, tl)
    assert (r.start, r.duration, float(r.source_in)) == (10, 46, 0.05)
