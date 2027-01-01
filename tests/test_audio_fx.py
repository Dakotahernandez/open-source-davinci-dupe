import os

import numpy as np
import pytest

from splicewell.audio.dsp import response, true_peak
from splicewell.effects import registry
from splicewell.effects.audio_fx import compressor_curve, eq_response, eq_sections, noise_profile

R = 48000
AUDIO = [d.id for d in registry.all_effects("audio")]


def run(eid, x, block=2048, rate=R, key=None, **params):
    """Through the effect in blocks, with its latency taken out."""
    d = registry.get(eid)
    proc = d.make(rate, 2)
    p = d.defaults() | params
    x = np.asarray(x, np.float32)
    x = np.repeat(x[:, None], 2, 1) if x.ndim == 1 else x
    fed = np.concatenate([x, np.zeros((proc.latency, 2), np.float32)])
    out = []
    for i in range(0, len(fed), block):
        if key is not None:
            proc.key = key[i : i + len(fed[i : i + block])]
        out.append(proc.process(fed[i : i + block], p))
        assert out[-1].dtype == np.float32 and out[-1].shape == fed[i : i + block].shape
    return np.concatenate(out)[proc.latency :], proc


def sine(f, seconds, level=0.0, rate=R):
    return 10 ** (level / 20) * np.sin(2 * np.pi * f * np.arange(int(seconds * rate)) / rate)


def rms_db(x):
    return 10 * np.log10(np.mean(np.asarray(x, np.float64) ** 2) + 1e-20)


def gain_at(eid, f, **p):
    """Measured gain in dB for a steady tone."""
    x = sine(f, 0.8, -20)
    y, _ = run(eid, x, **p)
    return rms_db(y[R // 2 :, 0]) - rms_db(x[R // 2 :])


def noise(seconds, level=-20.0, seed=1):
    return np.random.default_rng(seed).normal(size=(int(seconds * R), 2)) * 10 ** (level / 20)


@pytest.mark.parametrize("eid", AUDIO)
def test_every_effect_is_sound_and_ignores_how_it_is_cut(eid):
    x = noise(0.4, -18).astype(np.float32)
    key = np.roll(x, 5000, 0)
    a, _ = run(eid, x, 2048, key=np.concatenate([key, key[:9000]]))
    b, proc = run(eid, x, 700, key=np.concatenate([key, key[:9000]]))
    assert np.isfinite(a).all() and np.abs(a).max() < 4
    assert np.abs(a - b).max() < 2e-4
    d = registry.get(eid)
    q, _ = run(eid, np.zeros((6000, 2)), key=np.zeros((20000, 2)))
    assert np.abs(q).max() < 1e-6, "silence in, silence out"
    assert d.description and all(d.params)
    if d.identity and d.identity(d.defaults()):
        assert np.allclose(a, x, atol=1e-6)


def test_equaliser_matches_its_curve():
    p = dict(lc_on=True, lc_freq=100, lc_slope="24", ls_freq=200, ls_gain=4, b1_freq=500, b1_gain=-6, b1_q=2, b2_freq=2000,
             b2_gain=5, hs_gain=3, hc_on=True, hc_freq=14000, hc_slope="12", gain=1.5)
    full = registry.get("audio.eq").defaults() | p
    for f in (60, 210, 500, 2000, 9000, 15000):
        assert gain_at("audio.eq", f, **p) == pytest.approx(eq_response(full, np.array([f]))[0], abs=0.05)
    assert eq_response(full, np.array([500]), band="b1")[0] == pytest.approx(-6, abs=1e-6)
    lc = registry.get("audio.eq").defaults() | dict(lc_on=True, lc_freq=200, lc_slope="24")
    a, b, c = eq_response(lc, np.array([200, 50, 25]))
    assert a == pytest.approx(-3.01, abs=0.02) and b - c == pytest.approx(24, abs=0.3)
    assert len(eq_sections(registry.get("audio.eq").defaults(), R)) == 0


def test_equaliser_changes_without_a_click():
    d = registry.get("audio.eq")
    proc, x = d.make(R, 2), np.repeat(sine(300, 0.2, -6)[:, None], 2, 1).astype(np.float32)
    a = proc.process(x[:4096], d.defaults() | {"b1_gain": 3, "b1_freq": 300})
    b = proc.process(x[4096:], d.defaults() | {"b1_gain": -9, "b1_freq": 300})
    y = np.concatenate([a, b])[:, 0]
    assert np.abs(np.diff(y, 2))[2000:].max() < 3e-3


def test_compressor_curve_and_timing():
    p = dict(threshold=-20, ratio=4, knee=0, attack=10, release=200, makeup=2)
    y, proc = run("audio.compressor", np.concatenate([sine(1000, 1, -8), sine(1000, 1, -30)]), **p)
    # 12 dB over at 4:1 loses 9 dB. A sine's level moves, so the held peak is what counts.
    assert 20 * np.log10(np.abs(y[R // 2 : R]).max()) == pytest.approx(-8 - 9 + 2, abs=0.3)
    assert rms_db(y[-R // 4 :, 0]) == pytest.approx(-30 - 3.01 + 2, abs=0.2)
    assert compressor_curve(-20, -20, 4, 12) == pytest.approx(0.75 * 12 / 8)
    assert compressor_curve(-10, -20, 4, 12) == pytest.approx(7.5)
    # attack: 63 percent of the way after 10 ms. A square wave keeps the level steady.
    step = np.concatenate([np.full(4800, 10 ** (-40 / 20)), np.full(9600, 10 ** (-8 / 20))])
    y, _ = run("audio.compressor", step, **(p | {"makeup": 0}))
    r = 20 * np.log10(step[4800:] / y[4800:, 0])
    assert r[480] == pytest.approx(9 * 0.632, abs=0.1)
    down = np.concatenate([np.full(9600, 10 ** (-8 / 20)), np.full(19200, 10 ** (-40 / 20))])
    y, _ = run("audio.compressor", down, **(p | {"makeup": 0, "attack": 0.1}))
    r = 20 * np.log10(down[9600:] / y[9600:, 0])
    assert r[9600] == pytest.approx(9 * 0.368, abs=0.1)


def test_limiter_holds_the_true_peak():
    t = np.arange(R) / R
    x = 1.6 * np.sin(2 * np.pi * (R / 4) * t + np.pi / 4) * (np.sin(2 * np.pi * 3 * t) > 0)  # peaks fall between samples
    x += noise(1, -14)[:, 0]
    y, proc = run("audio.limiter", x, ceiling=-1.0)
    assert 20 * np.log10(true_peak(y)) < -0.9
    assert 20 * np.log10(true_peak(x)) > 3
    quiet = sine(500, 0.3, -12)
    y, proc = run("audio.limiter", quiet)
    assert np.abs(y[:, 0] - quiet).max() < 1e-5 and proc.reduction == 0


@pytest.mark.parametrize("gain", [0, 12])
def test_limiter_stops_a_click_of_one_sample(gain):
    x = np.zeros(R)
    x[R // 2] = 1.0
    y, _ = run("audio.limiter", x, ceiling=-1.0, gain=gain)
    assert -1.2 < 20 * np.log10(np.abs(y).max()) < -1.0


def test_gate_and_expander():
    x = np.concatenate([sine(500, 0.5, -20), sine(500, 0.8, -60), sine(500, 0.5, -20)])
    y, _ = run("audio.gate", x, threshold=-40, range=30, ratio=20, hold=20, release=50)
    n = int(1.1 * R)
    assert rms_db(y[n : n + 4800, 0]) == pytest.approx(-90 - 3, abs=0.6)
    assert rms_db(y[-9600:, 0]) == pytest.approx(-23, abs=0.1)


def test_deesser_only_touches_the_high_part():
    x = sine(400, 1, -20) + sine(7500, 1, -14) * (np.arange(R) > R // 2)
    y, proc = run("audio.deesser", x, threshold=-30, range=12)

    def level(s, f):
        w = np.hanning(len(s))
        return 20 * np.log10(np.abs(np.fft.rfft(s * w))[round(f * len(s) / R)])

    late, was = y[-R // 4 :, 0], x[-R // 4 :]
    assert level(late, 7500) - level(was, 7500) < -9
    assert abs(level(late, 400) - level(was, 400)) < 0.2


def test_ducker_follows_the_other_track():
    speech = np.zeros((2 * R, 2), np.float32)
    speech[R // 2 : R] = noise(0.5, -20)
    y, _ = run("audio.ducker", sine(300, 2, -10), key=speech, amount=12, attack=50, release=100)
    assert rms_db(y[: R // 3, 0]) == pytest.approx(-13, abs=0.1)
    assert rms_db(y[int(0.85 * R) : R, 0]) == pytest.approx(-25, abs=0.4)
    assert rms_db(y[-R // 8 :, 0]) == pytest.approx(-13, abs=0.2)


def test_reverb_decay_time_is_what_it_says():
    x = np.zeros(int(2.2 * R))
    x[100] = 1
    for decay in (0.8, 2.0):
        y, _ = run("audio.reverb", x, decay=decay, damping=0, mix=100, low_cut=20, predelay=20)
        assert np.abs(y[: 100 + 950]).max() < 1e-7
        e = np.cumsum((y.astype(np.float64) ** 2).sum(1)[::-1])[::-1]
        db = 10 * np.log10(e / e[0])
        t5, t25 = np.argmax(db < -5), np.argmax(db < -25)
        assert (t25 - t5) / R * 3 == pytest.approx(decay, rel=0.12)
    assert abs(np.corrcoef(y[5000:60000].T)[0, 1]) < 0.35, "left and right differ"


def test_echo_lands_on_time():
    x = np.zeros(R)
    x[0] = 1
    y, _ = run("audio.delay", x, time=100, feedback=50, tone=20000, mix=100)
    peaks = [int(np.argmax(np.abs(y[k - 200 : k + 200, 0]))) + k - 200 for k in (4800, 9600)]
    assert peaks == [4800, 9600]
    y, _ = run("audio.delay", x, time=100, feedback=50, ping_pong=True, mix=100)
    assert np.abs(y[4700:4900, 0]).max() > 10 * np.abs(y[4700:4900, 1]).max()
    assert np.abs(y[9500:9700, 1]).max() > 10 * np.abs(y[9500:9700, 0]).max()


def test_saturation_adds_harmonics_and_no_aliases():
    y, _ = run("audio.saturation", sine(7000, 1, -3), drive=15, tone=20000)
    s = 20 * np.log10(np.abs(np.fft.rfft(y[:, 0] * np.blackman(len(y)))) + 1e-9)
    s -= s.max()
    assert s[21000] > -25
    s[[k for h in (7000, 14000, 21000) for k in range(h - 6, h + 7)]] = -200
    assert s[100:20000].max() < -60


def test_width_trim_and_telephone():
    x = noise(0.5)
    y, _ = run("audio.width", x, width=0)
    assert np.allclose(y[:, 0], y[:, 1], atol=1e-6)
    y, _ = run("audio.width", x, width=200)
    assert np.allclose(y[:, 0] + y[:, 1], x[:, 0] + x[:, 1], atol=1e-5)
    assert rms_db(y[:, 0] - y[:, 1]) - rms_db(x[:, 0] - x[:, 1]) == pytest.approx(6.02, abs=0.01)
    y, _ = run("audio.trim", x, gain=-6.0206, invert_left=True)
    assert np.allclose(y, x * [-0.5, 0.5], atol=1e-5)
    assert gain_at("audio.telephone", 100) < -40 and gain_at("audio.telephone", 9000) < -40 < gain_at("audio.telephone", 1500)


def test_hum_goes_and_the_voice_stays():
    for f, kept in ((50, False), (100, False), (150, False), (75, True), (1000, True)):
        x = sine(f, 3, -20)
        y, _ = run("audio.dehum", x)
        d = rms_db(y[2 * R :, 0]) - rms_db(x[2 * R :])
        assert (abs(d) < 0.8) if kept else d < -30, (f, d)


def test_noise_reduction():
    hiss = noise(4, -50, seed=5)
    voice = np.repeat((sine(440, 4, -20) * ((np.arange(4 * R) // (R // 2)) % 2))[:, None], 2, 1)
    learned = noise_profile(hiss[:R], R)
    assert len(learned) == 64
    for p in (dict(mode="adaptive"), dict(mode="learned", profile=learned)):
        y, _ = run("audio.denoise", voice + hiss, amount=18, **p)
        gap, talk = slice(int(3.2 * R), int(3.45 * R)), slice(int(3.6 * R), int(3.9 * R))
        assert rms_db(y[gap]) - rms_db(hiss[gap]) < -13, p
        assert rms_db(y[talk]) == pytest.approx(rms_db(voice[talk]), abs=0.4)
        assert np.corrcoef(y[talk, 0], voice[talk, 0])[0, 1] > 0.999  # in step, so the latency is right


def test_response_of_nothing_is_flat():
    assert np.allclose(response(np.array([[1, 0, 0, 1, 0, 0]]), np.array([20, 1000]), R), 0)


def test_maths_library_keeps_to_one_thread():
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS")}
    code = "import splicewell, os; assert os.environ['OPENBLAS_NUM_THREADS'] == '1'"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60, env=env)


def test_starting_does_not_load_the_slow_filter_library():
    import subprocess
    import sys

    code = "import sys, splicewell.ui.main_window; assert 'scipy.signal' not in sys.modules and 'scipy.stats' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
