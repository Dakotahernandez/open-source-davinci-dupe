import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from splicewell.audio.device import AudioIn, AudioOut, _varispeed


class FakeStream:
    """Calls back like a sound card does, faster than real time when told to."""

    made: list = []

    def __init__(self, samplerate, callback, device=None, channels=2, dtype="float32", latency=0.0, block=480, alive=lambda: True):
        self.rate, self.cb, self.block, self.alive = samplerate, callback, block, alive
        self.latency = 0.01
        self.heard: list[np.ndarray] = []
        self.on = False
        FakeStream.made.append(self)

    def start(self):
        self.on = True
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        due = time.perf_counter()
        while self.on:
            if self.alive():
                out = np.empty((self.block, 2), np.float32)
                self.cb(out, self.block, SimpleNamespace(outputBufferDacTime=0.01, currentTime=0.0), None)
                self.heard.append(out)
            due += self.block / self.rate
            time.sleep(max(0, due - time.perf_counter()))

    def abort(self):
        self.on = False

    close = stop = abort


def ramp(start, n):
    return np.repeat((np.arange(start, start + n, dtype=np.float32) % 1000 / 1000)[:, None], 2, 1)


def test_every_sample_is_played_in_order_and_the_clock_follows():
    out = AudioOut(stream_factory=FakeStream)
    assert out.available
    out.start(ramp, 5000)
    t0 = time.perf_counter()
    while out.position() < 5000 + 9600 and time.perf_counter() - t0 < 3:
        time.sleep(0.01)
    took = time.perf_counter() - t0
    pos = out.position()
    out.stop()
    assert 0.15 < took < 1.5 and pos >= 14600
    heard = np.concatenate(FakeStream.made[-1].heard)[:, 0]
    first = np.argmax(np.abs(np.diff(heard)) > 0)
    real = heard[first + 1 : first + 1 + 9000]
    k = round(float(real[0]) * 1000)
    assert k == 1 or k == 0
    assert np.allclose(real, (np.arange(len(real)) + k) % 1000 / 1000, atol=1e-6)
    assert abs(out.position() - pos) < 2000  # stays where it stopped


def test_no_device_keeps_time_in_silence(monkeypatch):
    monkeypatch.setattr("splicewell.audio.device.output_devices", lambda rescan=False: [])
    out = AudioOut()
    assert not out.available
    asked = []
    out.start(lambda s, n: (asked.append(s), np.zeros((n, 2), np.float32))[1], 48000, speed=-1.0)
    time.sleep(0.25)
    assert out.silent and 48000 - 48000 * 0.6 < out.position() < 48000 - 48000 * 0.1
    out.stop()
    assert asked


def test_a_lost_device_does_not_stop_the_clock(monkeypatch):
    monkeypatch.setattr("splicewell.audio.device.STALL", 0.1)
    alive = [True]
    n = [0]

    def factory(**kw):
        n[0] += 1
        if n[0] > 1:
            raise RuntimeError("gone")
        return FakeStream(alive=lambda: alive[0], **kw)

    out = AudioOut(stream_factory=factory)
    out.start(ramp, 0)
    until = time.perf_counter() + 5
    while out.position() <= 0 and time.perf_counter() < until:  # a busy computer can take a while to start
        time.sleep(0.01)
    alive[0] = False
    a = out.position()
    time.sleep(0.4)
    b = out.position()
    assert out.silent and b > a > 0
    out.stop()


def test_varispeed_keeps_the_wave_and_reverses():
    def sine(s, n):
        return np.repeat(np.sin(2 * np.pi * 440 * np.arange(s, s + n) / 48000)[:, None], 2, 1).astype(np.float32)

    for step in (0.5, 2.0, -1.0, 44100 / 48000):
        got = _varispeed(sine, 30000.25, step, 2000)[:, 0]
        want = np.sin(2 * np.pi * 440 * (30000.25 + step * np.arange(2000)) / 48000)
        assert np.abs(got - want).max() < 2e-3


def test_recording_from_a_fake_microphone():
    class Mic:
        latency = 0.02

        def __init__(self, callback, samplerate, channels, **kw):
            self.cb = callback

        def start(self):
            for i in range(4):
                self.cb(np.full((100, 1), i / 10, np.float32), 100, None, None)

        def stop(self):
            pass

        close = stop

    m = AudioIn(stream_factory=Mic)
    m.start()
    assert abs(m.level - 0.3) < 1e-6 and m.running
    assert m.stop().shape == (400, 1) and not m.running


def test_a_device_that_comes_back_plays_on_from_the_same_place(monkeypatch):
    monkeypatch.setattr("splicewell.audio.device.STALL", 0.3)
    monkeypatch.setattr("splicewell.audio.device.RETRY", 0.15)
    state = SimpleNamespace(there=True)

    def make(**kw):
        if not state.there:
            raise RuntimeError("no such device")
        return FakeStream(alive=lambda: state.there, **kw)

    def wait(what, limit=3.0):
        t0 = time.perf_counter()
        while not what() and time.perf_counter() - t0 < limit:
            time.sleep(0.005)
        assert what()

    out = AudioOut(stream_factory=make)
    out.start(ramp, 0)
    wait(lambda: out.position() > 4800)
    state.there = False
    wait(lambda: out.silent)
    before = out.position()
    wait(lambda: out.position() > before + 2400)  # the picture goes on without sound
    state.there = True
    wait(lambda: not out.silent)
    at = out.position()
    wait(lambda: out.position() > at + 4800)
    out.stop()
    heard = np.concatenate(FakeStream.made[-1].heard)[:, 0]
    real = heard[np.argmax(heard > 0) :]
    assert round(float(real[0]) * 1000) == pytest.approx(at % 1000, abs=2)


def test_the_default_device_stands_in_for_a_missing_one(monkeypatch):
    from splicewell.audio import device

    asked = []

    class Sd:
        @staticmethod
        def OutputStream(**kw):
            asked.append(kw["device"])
            return FakeStream(**kw)

    monkeypatch.setattr(device, "_sd", lambda: Sd)
    monkeypatch.setattr(device, "output_devices", lambda rescan=False: [device.DeviceInfo("Speakers", "Test", 2, 48000, True)])
    out = AudioOut(device="Headphones")
    out.start(ramp, 0)
    t0 = time.perf_counter()
    while not asked and time.perf_counter() - t0 < 3:
        time.sleep(0.005)
    out.stop()
    assert asked == [None]
