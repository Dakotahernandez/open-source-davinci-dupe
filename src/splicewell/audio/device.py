"""Sound output and input devices, and the clock that playback follows.

``AudioOut`` pulls finished sound from a render function in a worker thread, keeps a short ring
buffer full and lets the device callback empty it. ``position`` says which sample is leaving the
speakers now, so the picture can follow the sound. With no device, or when the device goes away,
the same object keeps time from the computer's clock and stays silent.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

RenderFn = Callable[[int, int], np.ndarray]  # (start sample, count) -> (count, 2) float32
CHUNK = 1024  # samples made at a time by the worker
LATENCY = 0.1  # seconds the device holds. With 0.04, busy drawing threads kept its callback waiting often enough to crackle
STALL = 1.0  # seconds without a callback before the device is taken as gone


RETRY = 3.0  # seconds between looks for a device that went away while playing

_library = threading.RLock()  # PortAudio must not start over while a stream is being opened or is running
_streams: set[int] = set()


def _opened(stream):
    _streams.add(id(stream))
    return stream


def _closed(stream) -> None:
    _streams.discard(id(stream))


def _sd():
    """The sounddevice module, or None when PortAudio is missing or cannot start (no sound server on Linux)."""
    try:
        import sounddevice

        return sounddevice
    except Exception:  # besides ImportError and OSError, its own error when PortAudio finds no server
        return None


@dataclass(frozen=True, slots=True)
class DeviceInfo:
    name: str
    host: str
    channels: int
    sample_rate: int
    default: bool = False


def _devices(kind: str, rescan: bool) -> list[DeviceInfo]:
    sd = _sd()
    if sd is None:
        return []
    try:
        with _library:
            if rescan and not _streams:  # PortAudio lists devices once, so a new headset needs a restart of the library
                sd._terminate()
                sd._initialize()
            hosts = sd.query_hostapis()
            default = sd.default.device[0 if kind == "input" else 1]
            return [
                DeviceInfo(d["name"], hosts[d["hostapi"]]["name"], d[f"max_{kind}_channels"], int(d["default_samplerate"]), i == default)
                for i, d in enumerate(sd.query_devices())
                if d[f"max_{kind}_channels"] > 0
            ]
    except Exception as e:
        log.warning("could not list sound devices: %s", e)
        return []


def output_devices(rescan: bool = False) -> list[DeviceInfo]:
    return _devices("output", rescan)


def input_devices(rescan: bool = False) -> list[DeviceInfo]:
    return _devices("input", rescan)


class _Ring:
    """Single writer, single reader. Counters only grow, so neither side needs a lock."""

    def __init__(self, size: int):
        self.data = np.zeros((size, 2), np.float32)
        self.size, self.written, self.read = size, 0, 0

    @property
    def fill(self) -> int:
        return self.written - self.read

    def push(self, x: np.ndarray) -> None:
        i = self.written % self.size
        k = min(len(x), self.size - i)
        self.data[i : i + k] = x[:k]
        self.data[: len(x) - k] = x[k:]
        self.written += len(x)

    def pull(self, out: np.ndarray) -> int:
        """Fill ``out`` as far as there is sound, silence after it. Returns the count of real samples."""
        n = min(len(out), self.fill)
        i = self.read % self.size
        k = min(n, self.size - i)
        out[:k] = self.data[i : i + k]
        out[k:n] = self.data[: n - k]
        out[n:] = 0
        self.read += n
        return n


def _varispeed(render: RenderFn, pos: float, step: float, n: int, rate_limit: float = 8.0) -> np.ndarray:
    """``n`` samples read from ``pos`` at ``step`` source samples each, forwards or backwards."""
    taps = int(16 * max(1.0, min(abs(step), rate_limit)))
    a, b = pos, pos + step * (n - 1)
    lo = int(np.floor(min(a, b))) - taps
    hi = int(np.ceil(max(a, b))) + taps + 1
    src = render(lo, hi - lo)
    p = pos - lo + step * np.arange(n)
    base = np.floor(p).astype(np.int64)
    k = np.arange(-taps + 1, taps + 1)
    d = (p - base)[:, None] - k[None, :]
    cut = 1.0 / max(1.0, abs(step))
    w = np.sinc(d * cut) * cut * np.cos(np.clip(d / taps, -1, 1) * np.pi / 2) ** 2
    w /= w.sum(1, keepdims=True)
    idx = np.clip(base[:, None] + k[None, :], 0, len(src) - 1)
    return np.einsum("nk,nkc->nc", w, src[idx]).astype(np.float32)


class AudioOut:
    """Plays what a render function gives. One player owns one of these."""

    def __init__(self, rate: int = 48000, device: str | None = None, stream_factory=None, buffer_seconds: float = 0.12):
        self.rate = rate
        self.device = device  # name, None for the system's default, which also stands in when the named one is gone
        self.buffer_seconds = buffer_seconds
        self.volume = 1.0  # monitoring level, never part of the mix
        self.underruns = 0
        self._factory = stream_factory
        self._lock = threading.RLock()
        self._stream = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._reset(0, 1.0)

    def _reset(self, start: int, speed: float) -> None:
        self._start, self._speed = int(start), float(speed)
        self._ring = _Ring(int(self.rate * max(0.5, self.buffer_seconds * 3)))
        self._primed = threading.Event()
        self._out_rate = self.rate
        self._mark = None  # (time the marked sample is heard, samples played before it)
        self._last_cb = 0.0
        self._best = 0.0  # position never steps back
        self._made = 0
        self._silent_from: tuple[float, float] | None = None  # (clock, samples already played)

    # ---- state
    @property
    def available(self) -> bool:
        """True when there is a device to play on. The default one stands in when the chosen one is gone."""
        return self._factory is not None or bool(output_devices())

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def silent(self) -> bool:
        """True while running with no device, on the computer's clock."""
        return self._silent_from is not None

    # ---- control
    def start(self, render_fn: RenderFn, start_sample: int, speed: float = 1.0) -> None:
        """Play from ``start_sample``. ``speed`` may be negative. Returns at once."""
        with self._lock:
            self.stop()
            self._reset(start_sample, speed)
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._work, args=(render_fn, self._stop), name="audio-out", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            pos = self.position() if self.running else self._start
            self._stop.set()
            if self._thread is not None and self._thread is not threading.current_thread():
                self._thread.join(3)
            self._thread = None
            self._close()
            self._start, self._best, self._silent_from, self._mark = pos, 0.0, None, None

    def set_device(self, name: str | None) -> None:
        """Takes effect at the next start."""
        self.device = name

    def position(self) -> int:
        """The timeline sample being heard now."""
        if self._silent_from is not None:
            t0, base = self._silent_from
            played = base + (time.perf_counter() - t0) * self._out_rate
        elif self._mark is not None:
            t0, base = self._mark
            played = min(max(base + (time.perf_counter() - t0) * self._out_rate, 0.0), float(self._ring.read))
        else:
            played = 0.0
        self._best = max(self._best, played)
        return max(0, round(self._start + self._best * self._speed * self.rate / self._out_rate))

    @property
    def pending(self) -> int:
        """Samples made but not heard yet, so that meters can wait for the sound."""
        if not self.running:
            return 0
        self.position()
        return max(0, round((self._made - self._best) * self.rate / self._out_rate))

    # ---- worker side
    def _open(self):
        sd = _sd()
        rates, device = [self.rate], self.device
        if self._factory is None:
            found = output_devices() if sd is not None else []
            if not found or not any(device in (None, d.name) for d in found):
                found = output_devices(rescan=True)  # it may have come back since the list was made
            if sd is None or not found:
                return None
            if not any(d.name == device for d in found):
                device = None
            info = next((d for d in found if (d.name == device if device else d.default)), None)
            if info and info.sample_rate != self.rate:
                rates.append(info.sample_rate)
        for rate in rates:
            try:
                make = self._factory or sd.OutputStream
                with _library:
                    s = _opened(make(samplerate=rate, device=device, channels=2, dtype="float32", latency=LATENCY, callback=self._callback))
                    self._best *= rate / self._out_rate
                    self._out_rate = rate
                    try:
                        s.start()
                    except Exception:
                        _closed(s)
                        s.close()
                        raise
                self._last_cb = time.perf_counter()
                return s
            except Exception as e:
                log.info("sound device refused %d Hz: %s", rate, e)
        return None

    def _close(self) -> None:
        s, self._stream = self._stream, None
        if s is not None:
            try:
                s.abort()
                s.close()
            except Exception as e:
                log.info("closing the sound device: %s", e)
            finally:
                _closed(s)

    def _callback(self, out: np.ndarray, frames: int, info, status) -> None:
        now = time.perf_counter()
        self._last_cb = now
        if not self._primed.is_set():
            out[:] = 0
            return
        before = self._ring.read
        if out.shape[1] == 2:
            got = self._ring.pull(out)
        else:  # mono or surround device
            two = np.empty((frames, 2), np.float32)
            got = self._ring.pull(two)
            out[:] = 0
            out[:, : min(2, out.shape[1])] = two if out.shape[1] > 1 else two.mean(1, keepdims=True)
        if self.volume != 1.0:
            out *= self.volume
        if got < frames:
            self.underruns += 1
        wait = 0.0
        try:
            wait = info.outputBufferDacTime - info.currentTime
        except AttributeError:
            pass
        if not 0 < wait < 1:
            wait = float(getattr(self._stream, "latency", 0.0) or 0.0)
        self._mark = (now + wait, before)

    def _render(self, fn: RenderFn, made: int, n: int) -> np.ndarray:
        step = self._speed * self.rate / self._out_rate
        try:
            if step == 1.0:
                x = fn(self._start + made, n)
            else:
                x = _varispeed(fn, self._start + made * step, step, n)
        except Exception:
            log.exception("sound render failed")
            return np.zeros((n, 2), np.float32)
        return np.clip(x, -1.0, 1.0)

    def _work(self, fn: RenderFn, stop: threading.Event) -> None:
        self._stream = self._open()
        if self._stream is None:
            self._go_silent()
        made, lost, tried = 0, False, 0.0
        target = int(self.buffer_seconds * self._out_rate)
        # Going backwards re-primes the mixer for each piece, so make fewer and longer ones.
        piece = CHUNK if self._speed > 0 else CHUNK * 8
        target = max(target, piece * 2) if self._speed < 0 else target
        while not stop.is_set():
            self._made = made
            if self._silent_from is not None:
                # Keep rendering on the clock, so that meters and the caches stay alive.
                ahead = made - (time.perf_counter() - self._silent_from[0]) * self._out_rate - self._silent_from[1]
                if lost and time.perf_counter() - tried > RETRY:
                    made = self._reopen(made)
                    tried = time.perf_counter()
                elif ahead < target:
                    if ahead < -self._out_rate:  # fell far behind: skip, there is nothing to hear
                        made += int(-ahead)
                    self._render(fn, made, piece)
                    made += piece
                else:
                    stop.wait(0.01)
                continue
            if self._ring.fill < target:
                self._ring.push(self._render(fn, made, piece))
                made += piece
                if self._ring.fill >= target:
                    self._primed.set()
            else:
                stop.wait(0.004)
            if time.perf_counter() - self._last_cb > STALL:
                log.warning("the sound device stopped, trying to open one again")
                self._close()
                output_devices(rescan=self._factory is None)
                made = self._reopen(made)
                lost, tried = True, time.perf_counter()

    def _reopen(self, made: int) -> int:
        """Try the device again, going on from the sample that was heard last. Without one, the clock runs on. Gives the next sample to make."""
        self.position()  # brings _best up to now
        self._primed.clear()
        self._mark = None
        self._stream = self._open()
        if self._stream is None:
            if self._silent_from is None:
                self._go_silent()
            self._primed.set()
            return made
        self._silent_from = None
        ring = _Ring(self._ring.size)
        ring.read = ring.written = at = int(self._best)
        self._ring = ring
        return at

    def _go_silent(self) -> None:
        self._silent_from = (time.perf_counter(), self._best)
        self._primed.set()


class AudioIn:
    """Records a microphone. ``take`` gives everything so far, ``level`` the latest peak."""

    def __init__(self, rate: int = 48000, device: str | None = None, stream_factory=None, channels: int = 1):
        self.rate, self.device, self.channels = rate, device, channels
        self._factory = stream_factory
        self._stream = None
        self._parts: list[np.ndarray] = []
        self.level = 0.0
        self.latency = 0.0
        self.first_at: float | None = None  # perf_counter time at which the first sample was spoken

    @property
    def available(self) -> bool:
        if self._factory is not None:
            return True
        return any(self.device is None or d.name == self.device for d in input_devices())

    @property
    def running(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        """Raises RuntimeError with a readable reason when no microphone can be opened."""
        self._parts, self.level, self.first_at = [], 0.0, None
        sd = _sd()
        if self._factory is None and (sd is None or not self.available):
            raise RuntimeError("No microphone was found. Connect one and try again.")
        try:
            self.latency = 0.0
            with _library:
                s = _opened((self._factory or sd.InputStream)(samplerate=self.rate, device=self.device, channels=self.channels, dtype="float32",
                                                              callback=self._callback))
            lat = getattr(s, "latency", 0.0) or 0.0
            self.latency = float(lat[0] if isinstance(lat, (tuple, list)) else lat)
            try:
                s.start()
            except Exception:
                _closed(s)
                s.close()
                raise
        except Exception as e:
            raise RuntimeError(f"The microphone could not be opened: {e}") from e
        self._stream = s

    def _callback(self, data: np.ndarray, frames: int, info, status) -> None:
        if self.first_at is None:
            self.first_at = time.perf_counter() - len(data) / self.rate - self.latency
        self._parts.append(np.array(data, np.float32))
        self.level = float(np.abs(data).max(initial=0.0))

    @property
    def seconds(self) -> float:
        return sum(len(p) for p in self._parts) / self.rate

    def take(self) -> np.ndarray:
        return np.concatenate(self._parts) if self._parts else np.zeros((0, self.channels), np.float32)

    def stop(self) -> np.ndarray:
        s, self._stream = self._stream, None
        if s is not None:
            try:
                s.stop()
                s.close()
            except Exception as e:  # unplugged: what was recorded until then still counts
                log.info("closing the microphone: %s", e)
            finally:
                _closed(s)
        self.level = 0.0
        return self.take()
