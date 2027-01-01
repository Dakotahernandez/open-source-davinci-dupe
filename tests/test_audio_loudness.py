"""Known cases of EBU Tech 3341 (loudness meters) and 3342 (loudness range)."""

import numpy as np
import pytest

from splicewell.audio.dsp import true_peak
from splicewell.audio.loudness import Loudness, k_weighting, measure

R = 48000


def tone(parts, f=1000.0, rate=R):
    """Stereo sine, in step in both channels, at each (dBFS, seconds) in turn."""
    level = np.concatenate([np.full(int(s * rate), 10 ** (d / 20)) for d, s in parts])
    x = level * np.sin(2 * np.pi * f * np.arange(len(level)) / rate)
    return np.repeat(x[:, None], 2, 1).astype(np.float32)


@pytest.mark.parametrize("level", [-23.0, -33.0])
@pytest.mark.parametrize("rate", [48000, 44100])
def test_steady_tone(level, rate):  # 3341 cases 1 and 2
    r = measure(tone([(level, 8)], rate=rate), rate)
    for v in (r.integrated, r.momentary, r.short_term):
        assert v == pytest.approx(level, abs=0.1)
    assert r.range == pytest.approx(0, abs=0.1)
    assert r.true_peak == pytest.approx(level, abs=0.1)


@pytest.mark.parametrize("parts", [
    [(-36, 10), (-23, 60), (-36, 10)],  # case 3: the relative gate
    [(-72, 10), (-36, 10), (-23, 60), (-36, 10), (-72, 10)],  # case 4: the absolute gate
    [(-26, 20), (-20, 20.1), (-26, 20)],  # case 5
])
def test_gating(parts):
    assert measure(tone(parts), R).integrated == pytest.approx(-23.0, abs=0.1)


@pytest.mark.parametrize("parts,lra", [([(-20, 20), (-30, 20)], 10), ([(-20, 20), (-15, 20)], 5), ([(-40, 20), (-20, 20)], 20),
                                       ([(-50, 20), (-35, 20), (-20, 20), (-35, 20), (-50, 20)], 15)])
def test_loudness_range(parts, lra):  # 3342 cases 1 to 4
    assert measure(tone(parts), R).range == pytest.approx(lra, abs=1.0)


def test_momentary_and_short_term_maxima():  # like 3341 cases 9 and 12
    r = measure(tone([(-20, 1.34), (-30, 1.66)] * 5), R)
    assert r.short_term == pytest.approx(-23, abs=0.1)
    r = measure(tone([(-20, 0.18), (-30, 0.22)] * 25), R)
    assert r.momentary == pytest.approx(-23, abs=0.15)


def test_true_peak_between_samples():  # 3341 case 15 and on: a quarter of the rate, 45 degrees off
    t = np.arange(R)
    x = 0.5 * np.sin(2 * np.pi * t / 4 + np.pi / 4)
    assert np.abs(x).max() < 0.36
    assert 20 * np.log10(true_peak(x)) == pytest.approx(-6.0, abs=0.3)
    assert measure(np.repeat(x[:, None], 2, 1), R).true_peak == pytest.approx(-6.0, abs=0.3)


def test_pieces_and_silence():
    x = tone([(-20, 3.21), (-28, 2)])
    a, b = Loudness(R), Loudness(R)
    a.push(x)
    for i in range(0, len(x), 777):
        b.push(x[i : i + 777])
    ra, rb = a.reading(), b.reading()
    assert ra.integrated == pytest.approx(rb.integrated, abs=1e-6) and ra.history.shape == rb.history.shape == (52, 2)
    quiet = measure(np.zeros((R, 2)), R)
    assert quiet.integrated == -120 and quiet.true_peak == -120
    assert measure(np.zeros((0, 2)), R).integrated == -120


def test_the_standard_table_at_48k():
    want = [[1.53512485958697, -2.69169618940638, 1.19839281085285, 1, -1.69065929318241, 0.73248077421585],
            [1, -2, 1, 1, -1.99004745483398, 0.99007225036621]]
    assert np.allclose(k_weighting(48000), want, atol=1e-8)
