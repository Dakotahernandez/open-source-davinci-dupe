import time
from fractions import Fraction

import av
import numpy as np
import pytest

from splicewell.audio.dsp import Downsampler, Upsampler, _os_filter
from splicewell.audio.mixer import Mixer
from splicewell.audio.source import PIECE, AudioSource, convert_rate, stereo_matrix
from test_audio_mixer import R, one


@pytest.mark.parametrize("suffix,codec,options", [("mp3", "libmp3lame", {"q": "5"}), ("m4a", "aac", {}), ("mkv", "pcm_s16le", {})])
def test_far_places_are_exact_and_quick(tmp_path, suffix, codec, options):
    path, rate = str(tmp_path / f"x.{suffix}"), 44100
    t = np.arange(rate) / rate
    with av.open(path, "w") as c:
        a = c.add_stream(codec, rate=rate, options=options)
        a.layout = "mono"
        rs = av.AudioResampler(a.codec_context.format, "mono", rate)
        for s in range(90):  # every second has its own pitch
            f = av.AudioFrame.from_ndarray((0.3 * np.sin(2 * np.pi * (300 + 10 * s) * t) * (t < 0.5)).astype(np.float32)[None], "fltp", "mono")
            f.sample_rate, f.pts, f.time_base = rate, s * rate, Fraction(1, rate)
            for g in rs.resample(f):
                c.mux(a.encode(g))
        c.mux(a.encode(None))
    src = AudioSource()
    for s in (80, 3, 41, 42, 20):
        x = src.read(path, s * rate - 4410, rate)[:, 0]
        assert abs(np.flatnonzero(np.abs(x) > 0.05)[0] - 4410) < 12
        seg = x[6000:6000 + 14700]
        assert abs(np.argmax(np.abs(np.fft.rfft(seg * np.hanning(len(seg)), rate))) - (300 + 10 * s)) <= 2
    assert len(src._cache) <= 25, "only what was near a request is decoded"
    src.close()


def test_outside_and_missing():
    src = AudioSource()
    assert src.read("/nowhere.wav", 0, 100).shape == (100, 1) and src.samples("/nowhere.wav", R).shape == (0, 2)
    assert src.ready("/nowhere.wav", 0, 1), "nothing to wait for"
    src.close()


def test_reading_across_pieces(tmp_path):
    from test_audio_mixer import write_wav

    x = np.random.default_rng(0).normal(size=PIECE + 5000) * 0.1
    path = str(write_wav(tmp_path / "n.wav", x))
    src = AudioSource()
    got = src.read(path, PIECE - 1000, 9000)[:, 0]
    want = np.zeros(9000)
    want[:6000] = x[PIECE - 1000 :]
    assert np.abs(got - want).max() < 1e-4
    assert np.abs(src.read(path, -50, 100)[:50]).max() == 0
    src.close()


@pytest.mark.parametrize("a,b", [(44100, 48000), (48000, 44100), (96000, 48000), (22050, 48000)])
def test_rate_conversion(a, b):
    f = min(a, b) * 0.35
    read = lambda s, n: np.sin(2 * np.pi * f * np.arange(s, s + n) / a)[:, None]  # noqa: E731
    y = convert_rate(read, a, b, 12345, 6000)[:, 0]
    assert np.abs(y - np.sin(2 * np.pi * f * np.arange(12345, 18345) / b)).max() < 3e-5
    assert np.array_equal(np.concatenate([convert_rate(read, a, b, 12345 + k, 500)[:, 0] for k in range(0, 6000, 500)]), y)
    if a > b:
        high = lambda s, n: np.sin(2 * np.pi * b * 0.55 * np.arange(s, s + n) / a)[:, None]  # noqa: E731
        assert np.abs(convert_rate(high, a, b, 0, 6000)).max() < 1e-4, "nothing folds back"


def test_oversampling_matches_a_plain_filter():
    from scipy.signal import upfirdn

    x = np.random.default_rng(0).normal(size=(3000, 2)).astype(np.float32)
    u, d = Upsampler(4, 2), Downsampler(4, 2)
    y = np.concatenate([u(x[:777]), u(x[777:])])
    assert np.abs(y - upfirdn(_os_filter(4), x, 4, 1, axis=0)[: len(y)]).max() < 1e-5
    z = np.concatenate([d(y[:3108]), d(y[3108:])])
    w = upfirdn(_os_filter(4) / 4, y, 1, 4, axis=0)[: len(z)]
    assert np.abs(z - w).max() < 1e-5


def test_downmix():
    m = stereo_matrix(("FL", "FR", "FC", "LFE", "BL", "BR"))
    assert np.allclose(m[:, 0], [1, 0, 0.7071, 0, 0.7071, 0], atol=1e-4)
    assert np.array_equal(stereo_matrix(("FC",)), [[1, 1]])
    assert stereo_matrix(("AUX0",) * 7).shape == (7, 2)
    assert np.array_equal(stereo_matrix(("FL", "FR"), "ch2"), [[0, 0], [1, 1]])


def test_pan_laws(tmp_path):
    from dataclasses import replace

    from test_audio_mixer import write_wav

    p, tid = one(write_wav(tmp_path / "dc.wav", np.full((R, 2), 0.25)), [dict(duration=20)])
    for law in (0.0, -3.0, -4.5, -6.0):
        q = replace(p, settings={"audio.pan_law": law})
        x = Mixer().render(q, tid, R // 2, 10)
        assert 20 * np.log10(x[5, 0] / 0.25) == pytest.approx(law, abs=0.03)


def test_decoding_ahead(tmp_path):
    from test_audio_mixer import write_wav

    path = str(write_wav(tmp_path / "n.wav", np.zeros(4 * PIECE)))
    src = AudioSource()
    src.read(path, 0, 100)
    end = time.monotonic() + 5
    while (path, 1) not in src._cache and time.monotonic() < end:
        time.sleep(0.005)
    assert (path, 1) in src._cache and (path, 3) not in src._cache
    src.close()
