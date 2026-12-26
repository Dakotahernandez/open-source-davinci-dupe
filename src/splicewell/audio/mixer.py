"""The mixer: a project and a range of samples in, finished stereo sound out.

There is no device and no clock here. Playback, export and analysis all call ``Mixer.render``, so
what is heard is what is written.

How it stays exact
------------------
* Sound is made in blocks of ``GRID`` samples that sit on a fixed grid from sample 0, and a request
  of any size is cut from them. Asking for 512, 4096 or everything at once gives the same samples.
* Clips are read by position, never by running forward, so any place can be reached directly.
* Effects that remember (filters, compressors, reverbs) are the exception. They run forward without
  a break while requests follow each other. After a jump they are reset and first fed the sound that
  comes before the new place: as much as the slowest effect in the chain asks for, up to
  ``Mixer.preroll`` seconds, and never from before the first clip.
* An effect with latency (a limiter that looks ahead) is fed that much early, so nothing shifts.
* An edit made while playing continues from the running state. Gains slide to their new value over
  one block, and moved or cut clips are crossfaded over it.

Order: clip source, speed, clip effects, clip gain, fades, pan -> track effects, track gain, pan ->
sum -> master effects, master gain.
"""

from __future__ import annotations

import math
import threading
from bisect import bisect_right
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np

from ..effects import registry
from ..model.params import Animated, evaluate
from ..model.types import Clip, EffectInstance, Project, Timeline, Track
from . import curves
from .source import AudioSource, convert_rate, stereo_matrix
from .stretch import STILL, Stretch, read_at

GRID = 2048
SUB = 256  # effects with moving parameters are updated this often
EDGE = 0.001  # seconds of fade at a hard cut, so that it does not click
MAX_DEPTH = 8  # compound clips inside compound clips


def db(x):
    """Decibels to linear gain."""
    return 10.0 ** (np.asarray(x, np.float64) / 20.0)


def frame_to_sample(frame: int, tl: Timeline) -> int:
    return round(Fraction(frame) * tl.sample_rate / tl.fps)


def sample_to_frame(sample: float, tl: Timeline) -> float:
    return sample * float(tl.fps) / tl.sample_rate


# ---------------------------------------------------------------- where clips start, end and overlap


@dataclass(frozen=True, slots=True)
class Ramp:
    """A gain change over samples ``[a, b)``. ``way`` is 1 for in and -1 for out."""

    a: int
    b: int
    way: int
    shape: str

    def gain(self, start: int, n: int) -> np.ndarray | None:
        """None when it is 1 all through the range."""
        if (self.way > 0 and start >= self.b) or (self.way < 0 and start + n <= self.a):
            return None
        x = (np.arange(start, start + n) + 0.5 - self.a) / max(1, self.b - self.a)
        return curves.fade(x if self.way > 0 else 1 - x, self.shape).astype(np.float32)


@dataclass(frozen=True, slots=True)
class Slot:
    clip: Clip
    v0: int  # first and last sample heard, handles used by crossfades included
    v1: int
    ramps: tuple[Ramp, ...]


_SHAPES = {"equal_power": "equal_power", "equal_gain": "linear", "smooth": "s_curve"}


def _plays_on(a: Clip, b: Clip, tl: Timeline) -> bool:
    """True when ``b`` goes on in the same take exactly where ``a`` stops, as after a split."""
    if (a.kind, a.media_id, a.timeline_id, a.generator) != (b.kind, b.media_id, b.timeline_id, b.generator):
        return False
    if a.audio.channel_map != b.audio.channel_map or a.audio.preserve_pitch != b.audio.preserve_pitch:
        return False
    if a.kind == "generator":
        return True
    if abs(evaluate(a.speed, a.duration) - evaluate(b.speed, 0)) > 1e-3:
        return False
    went = float(curves.travelled(a.speed, a.duration, np.array([float(a.duration)]))[0]) / float(tl.fps)
    return abs(float(a.source_in - b.source_in) + went) < 1.5 / tl.sample_rate


def track_slots(track: Track, tl: Timeline) -> list[Slot]:
    """The heard range and edge ramps of every clip that makes sound, in order."""
    edge = max(2, round(EDGE * tl.sample_rate))
    head: dict[str, tuple] = {}
    tail: dict[str, tuple] = {}
    for tr in track.transitions:
        s0, s1 = frame_to_sample(tr.start, tl), frame_to_sample(tr.end, tl)
        shape = _SHAPES.get(str(tr.params.get("shape", "equal_power")), "equal_power")
        tail[tr.clip_a] = head[tr.clip_b] = (s0, s1, shape)
    out = []
    clips = track.clips
    for i, c in enumerate(clips):
        if not c.enabled:
            continue
        c0, c1 = frame_to_sample(c.start, tl), frame_to_sample(c.end, tl)
        v0, v1, ramps = c0, c1, []
        before = clips[i - 1] if i and clips[i - 1].enabled and clips[i - 1].end == c.start else None
        after = clips[i + 1] if i + 1 < len(clips) and clips[i + 1].enabled and clips[i + 1].start == c.end else None
        # A split take is blended over the cut, which leaves it untouched. Any other hard edge gets
        # a very short fade of its own, inside the clip, so nothing outside the clip is ever heard.
        before = before if before is not None and _plays_on(before, c, tl) else None
        after = after if after is not None and _plays_on(c, after, tl) else None
        e = min(edge // 2, (c1 - c0) // 4)
        if c.id in head:
            s0, s1, shape = head[c.id]
            v0 = min(s0, c0)
            ramps.append(Ramp(s0, s1, 1, shape))
        elif c.audio.fade_in <= 0:
            if before is not None and before.audio.fade_out <= 0 and before.id not in tail:
                v0 = c0 - e
                ramps.append(Ramp(c0 - e, c0 + e, 1, "linear"))
            else:
                ramps.append(Ramp(c0, c0 + 2 * e, 1, "linear"))
        if c.id in tail:
            s0, s1, shape = tail[c.id]
            v1 = max(s1, c1)
            ramps.append(Ramp(s0, s1, -1, shape))
        elif c.audio.fade_out <= 0:
            if after is not None and after.audio.fade_in <= 0 and after.id not in head:
                v1 = c1 + e
                ramps.append(Ramp(c1 - e, c1 + e, -1, "linear"))
            else:
                ramps.append(Ramp(c1 - 2 * e, c1, -1, "linear"))
        if c.audio.fade_in > 0:
            ramps.append(Ramp(c0, frame_to_sample(c.start + min(c.audio.fade_in, c.duration), tl), 1, c.audio.fade_shape))
        if c.audio.fade_out > 0:
            ramps.append(Ramp(frame_to_sample(c.end - min(c.audio.fade_out, c.duration), tl), c1, -1, c.audio.fade_shape))
        out.append(Slot(c, v0, v1, tuple(ramps)))
    return out


# ---------------------------------------------------------------- effects in a row


def _usable(effects: tuple[EffectInstance, ...]) -> list[tuple[EffectInstance, registry.EffectDef]]:
    out = []
    for e in effects:
        d = registry.get(e.type) if e.enabled else None
        if d is not None and d.category == "audio" and d.make is not None:
            out.append((e, d))
    return out


class Chain:
    """The running effects of one clip, track or master."""

    def __init__(self, rate: int):
        self.rate = rate
        self.sig: tuple = ()
        self.procs: list = []
        self.next: int | None = None  # the output sample that would follow without a break
        self.quiet = 0  # samples of silence fed in a row
        self.asleep = False
        self.latency = 0
        self.fixed: dict[str, tuple] = {}
        self.effects: tuple | None = None
        self.use: list = []

    def prepare(self, effects: tuple[EffectInstance, ...]) -> list:
        """Make the processors for ``effects``. Kept ones keep running, any change starts the chain afresh."""
        if effects is self.effects:
            return self.use
        use = _usable(effects)
        self.effects, self.use = effects, use
        sig = tuple((e.id, e.type) for e, _ in use)
        if sig != self.sig:
            old = {s: p for s, p in zip(self.sig, self.procs, strict=True)}
            self.procs = [old.get((e.id, e.type)) or d.make(self.rate, 2) for e, d in use]
            self.sig, self.next = sig, None
            self.latency = sum(p.latency for p in self.procs)
        return use

    def run(self, effects, read: Callable[[int, int], np.ndarray], start: int, n: int, first: int, preroll: float,
            frame: Callable[[float], float], key: Callable[[str, int, int], np.ndarray] | None = None) -> np.ndarray:
        """Output samples ``start`` on. ``read`` gives input, which is silent before sample ``first``."""
        use = self.prepare(effects)
        if not use:
            return read(start, n)
        if self.next != start:
            for p in self.procs:
                p.reset()
            back = int(min(preroll, max(p.settle for p in self.procs)) * self.rate)
            at = max(start - back, min(start, first))
            for p in self.procs:
                p.seek(at)
            self.quiet = 0
            end = start + self.latency
            while at < end:
                m = min(GRID, end - at)
                self._feed(use, read(at, m), at, frame, key)
                at += m
        x = read(start + self.latency, n)
        self.next = start + n
        if x.any():
            self.quiet = 0
        else:
            self.quiet += n
            if self.quiet > self.latency + n + int(max(p.tail for p in self.procs) * self.rate):
                if not self.asleep:
                    for p in self.procs:
                        p.reset()
                    self.asleep = True
                for p in self.procs:
                    p.seek(start + n + self.latency)
                return x
        self.asleep = False
        return self._feed(use, x, start + self.latency, frame, key)

    def _still(self, e: EffectInstance) -> dict:
        """Plain params of an effect that does not move: the same dict for as long as it is not edited."""
        have = self.fixed.get(e.id)
        if have is None or have[0] is not e:
            have = self.fixed[e.id] = (e, registry.resolve(e, 0.0))
        return have[1]

    def _feed(self, use, x: np.ndarray, at: int, frame, key) -> np.ndarray:
        """Push input samples ``at`` on through every effect."""
        n, late = len(x), 0
        for (e, _d), p in zip(use, self.procs, strict=True):
            moving = any(isinstance(v, Animated) for v in e.params.values())
            step = SUB if moving else n
            parts = []
            for i in range(0, n, max(1, step)):
                m = min(step, n - i)
                params = registry.resolve(e, frame(at - late - p.latency + i + m / 2)) if moving else self._still(e)
                if p.wants_key:
                    tid = str(params.get("source", "") or "")
                    p.key = key(tid, at - late + i, m) if key is not None and tid else None
                parts.append(p.process(x[i : i + m], params))
            x = parts[0] if len(parts) == 1 else np.concatenate(parts)
            late += p.latency
        return x


# ---------------------------------------------------------------- one timeline


class _Stream:
    """The running state of one timeline: its grid blocks and its effects."""

    def __init__(self, mixer: Mixer, depth: int = 0, keep: int = 16):
        self.mixer, self.depth, self.keep = mixer, depth, keep
        self.blocks: OrderedDict[int, np.ndarray] = OrderedDict()
        self.sig: tuple = ()
        self.last_end: int | None = None
        self.next_block: int | None = None
        self.chains: dict[str, Chain] = {}
        self.slots: dict[str, tuple] = {}
        self.stretches: OrderedDict[tuple, Stretch] = OrderedDict()
        self.nested: dict[str, _Stream] = {}
        self.readers: dict[str, tuple] = {}
        self.nests: set[str] = set()  # compound clips in the timeline
        self.angle: tuple = ()  # (id of the whole timeline, angle, timeline with only its track, the whole one)
        self.block_start = 0
        self.ends: dict[str, tuple[float, float]] = {}  # gains at the end of the block before
        self.heard: dict[str, bool] = {}
        self.old: tuple[Project, Timeline] | None = None  # while the block after an edit is made
        self.before: tuple[Project, Timeline] | None = None

    # ---- blocks
    def read(self, project: Project, tl: Timeline, start: int, n: int) -> np.ndarray:
        if not self.sig or self.sig[0] is not tl:
            self.nests = {c.id for t in tl.audio_tracks() for c in t.clips if c.kind == "compound"}
            self._prune(tl)
        sig = (tl, project.media, project.timelines if self.nests else None, project.settings.get("audio.pan_law"))
        if len(sig) != len(self.sig) or any(a is not b for a, b in zip(sig[:3], self.sig[:3], strict=True)) or sig[3] != self.sig[3]:
            going_on = self.last_end == start and self.before is not None
            keep = self.blocks.get(start // GRID) if going_on and start % GRID else None
            self.blocks.clear()
            if keep is not None:
                self.blocks[start // GRID] = keep
            self.old = self.before if going_on else None
            if not going_on:
                self.next_block = None
            self.sig = sig
        self.before = (project, tl)
        self.last_end = start + n
        out = np.zeros((n, 2), np.float32)
        k0, k1 = start // GRID, (start + n - 1) // GRID
        for k in range(k0, k1 + 1):
            b = self.blocks.get(k)
            if b is None:
                b = self.block(project, tl, k)
                self.blocks[k] = b
                while len(self.blocks) > self.keep:
                    self.blocks.popitem(last=False)
            p = k * GRID
            lo, hi = max(start, p), min(start + n, p + GRID)
            out[lo - start : hi - start] = b[lo - p : hi - p]
        return out

    def _prune(self, tl: Timeline) -> None:
        ids = {"master"} | {t.id for t in tl.tracks} | {c.id for t in tl.tracks for c in t.clips if c.effects}
        self.chains = {k: v for k, v in self.chains.items() if k in ids}
        self.nested = {k: v for k, v in self.nested.items() if k in self.nests}
        self.slots = {k: v for k, v in self.slots.items() if k in ids}
        self.readers.clear()

    def block(self, project: Project, tl: Timeline, k: int) -> np.ndarray:
        s = self.block_start = k * GRID
        follows = self.next_block == k
        if not follows:
            self.ends.clear()
            self.heard.clear()
            for c in self.chains.values():
                c.next = None
        edited = follows and self.old is not None
        if not edited:
            self.old = None
        fps = float(tl.fps) / tl.sample_rate
        meters: dict[str, tuple] = {}
        law = float(project.settings.get("audio.pan_law", 0.0) or 0.0)
        tracks = tl.audio_tracks()
        solo = any(t.solo for t in tracks)
        live = {t.id for t in tracks if not t.muted and (t.solo or not solo)}
        firsts = [sl[0].v0 for t in tracks if (sl := self._slots(t, tl))]
        first = min(firsts, default=0)

        def tracks_sum(a: int, n: int) -> np.ndarray:
            mix = np.zeros((n, 2), np.float32)
            for t in tracks:
                on = t.id in live
                was = self.heard.get(t.id, on)
                self.heard[t.id] = on
                if not on and not (edited and was):
                    meters[t.id] = (0.0, 0.0, 0.0, 0.0)
                    continue
                x = self._track(project, tl, t, a, n, live)
                if x is None:
                    meters[t.id] = (0.0, 0.0, 0.0, 0.0)
                    self.ends.pop(t.id, None)
                    continue
                x = self._level(x, t.id, t.gain_db, t.pan, a, n, fps, law, edited)
                if on != was:
                    ramp = np.linspace(0, 1, n, dtype=np.float32)[:, None]
                    x = x * (ramp if on else 1 - ramp)
                if self.depth == 0:
                    meters[t.id] = meter(x)
                mix += x
            return mix

        chain = self._chain("master", tl)
        out = chain.run(tl.master_effects, tracks_sum, s, GRID, first, self.mixer.preroll, lambda t: t * fps, self._key(project, tl, live))
        out = self._level(out, "master", tl.master_gain_db, 0.0, s, GRID, fps, 0.0, edited)
        if self.depth == 0:
            meters["master"] = meter(out)
            self.mixer._metered(s, meters, out)
        self.old = None
        self.next_block = k + 1
        out = np.ascontiguousarray(out, np.float32)
        out.setflags(write=False)
        return out

    def _level(self, x, cid: str, gain_db, pan, s: int, n: int, fps: float, law: float, edited: bool) -> np.ndarray:
        """Gain and pan. After an edit the change is spread over the block."""
        g = curves.gain_curve(gain_db, s, n, fps)
        l, r = curves.pan_curve(pan, s, n, fps, 0.0, law)
        l, r = g * l, g * r
        if np.isscalar(l) and np.isscalar(r) and not edited:
            self.ends[cid] = (l, r)
            return x if l == 1.0 and r == 1.0 else x * np.array([l, r], np.float32)
        a0, b0 = (l if np.ndim(l) == 0 else l[0]), (r if np.ndim(r) == 0 else r[0])
        was = self.ends.get(cid) if edited else None
        self.ends[cid] = (float(l if np.ndim(l) == 0 else l[-1]), float(r if np.ndim(r) == 0 else r[-1]))
        if was is not None and (abs(was[0] - a0) > 1e-7 or abs(was[1] - b0) > 1e-7):
            away = np.linspace(1, 0, n, dtype=np.float32)
            l, r = l + (was[0] - a0) * away, r + (was[1] - b0) * away
        if np.ndim(l) == 0 and np.ndim(r) == 0:
            return x if l == 1.0 and r == 1.0 else x * np.array([l, r], np.float32)
        out = np.empty_like(x)
        out[:, 0], out[:, 1] = x[:, 0] * l, x[:, 1] * r
        return out

    # ---- tracks and clips
    def _chain(self, cid: str, tl: Timeline) -> Chain:
        c = self.chains.get(cid)
        if c is None or c.rate != tl.sample_rate:
            c = self.chains[cid] = Chain(tl.sample_rate)
        return c

    def _slots(self, t: Track, tl: Timeline) -> list[Slot]:
        have = self.slots.get(t.id)
        if have is None or have[0] is not t or have[1] != (tl.fps, tl.sample_rate):
            sl = track_slots(t, tl)
            have = self.slots[t.id] = (t, (tl.fps, tl.sample_rate), sl, [x.v0 for x in sl])
        return have[2]

    def _key(self, project, tl, live):
        def key(tid: str, a: int, n: int) -> np.ndarray:
            t = tl.track(tid)
            x = self._clips(project, tl, t, a, n) if t is not None and tid in live else None
            return x if x is not None else np.zeros((n, 2), np.float32)

        return key

    def _track(self, project, tl, t: Track, a: int, n: int, live) -> np.ndarray | None:
        """A track before its fader, or None when nothing plays."""

        def read(s: int, m: int) -> np.ndarray:
            x = self._clips(project, tl, t, s, m)
            return x if x is not None else np.zeros((m, 2), np.float32)

        if not any(e.enabled for e in t.effects):
            return self._clips(project, tl, t, a, n)
        slots = self._slots(t, tl)
        fps = float(tl.fps) / tl.sample_rate
        return self._chain(t.id, tl).run(t.effects, read, a, n, slots[0].v0 if slots else a, self.mixer.preroll, lambda s: s * fps,
                                         self._key(project, tl, live))

    def _clips(self, project, tl, t: Track, s: int, n: int) -> np.ndarray | None:
        x = self._clips_of(project, tl, t, s, n)
        if self.old is None or s < self.block_start:
            return x
        # The first block after an edit: blend from what the clips gave before it.
        p0, t0 = self.old
        was = t0.track(t.id)
        if was is None or was.clips is t.clips and was.transitions is t.transitions or any(c.effects for c in was.clips):
            return x
        y = self._clips_of(p0, t0, was, s, n)
        if x is None and y is None:
            return None
        w = np.linspace(0, 1, n, dtype=np.float32)[:, None]
        return (0 if x is None else x * w) + (0 if y is None else y * (1 - w))

    def _clips_of(self, project, tl, t: Track, s: int, n: int) -> np.ndarray | None:
        slots = self._slots(t, tl)
        if not slots:
            return None
        starts = [x.v0 for x in slots]
        out = None
        i = bisect_right(starts, s + n - 1) - 1
        while i >= 0:
            sl = slots[i]
            if sl.v1 <= s:
                # Ranges only overlap with direct neighbours, so nothing earlier reaches here.
                if i == 0 or slots[i - 1].v1 <= s:
                    break
                i -= 1
                continue
            lo, hi = max(s, sl.v0), min(s + n, sl.v1)
            if lo < hi:
                x = self._clip(project, tl, sl, lo, hi - lo)
                if x is not None:
                    if out is None:
                        out = np.zeros((n, 2), np.float32)
                    out[lo - s : hi - s] += x
            i -= 1
        return out

    def _clip(self, project, tl, sl: Slot, s: int, n: int) -> np.ndarray | None:
        c = sl.clip
        have = self.readers.get(c.id)
        if have is None or have[0] is not c or have[1] is not project or have[2] is not tl:
            have = (c, project, tl, self._source(project, tl, c))
            if have[3] is not None or c.kind != "media":  # a missing file is looked for again
                self.readers[c.id] = have
        read = have[3]
        if read is None:
            return None
        fps = float(tl.fps) / tl.sample_rate
        if any(e.enabled for e in c.effects) and _usable(c.effects):
            def gated(a: int, m: int) -> np.ndarray:
                if a >= sl.v0:
                    return read(a, m)
                k = min(m, sl.v0 - a)
                return np.concatenate([np.zeros((k, 2), np.float32), read(a + k, m - k)]) if k < m else np.zeros((m, 2), np.float32)

            x = self._chain(c.id, tl).run(c.effects, gated, s, n, sl.v0, self.mixer.preroll, lambda t: t * fps - c.start)
        else:
            x = read(s, n)
        x = self._level_clip(x, c, s, n, fps)
        for r in sl.ramps:
            g = r.gain(s, n)
            if g is not None:
                x = x * g[:, None]
        return x

    def _level_clip(self, x, c: Clip, s: int, n: int, fps: float) -> np.ndarray:
        g = curves.gain_curve(c.audio.gain_db, s, n, fps, c.start)
        l, r = curves.pan_curve(c.audio.pan, s, n, fps, c.start)
        if isinstance(g, float) and isinstance(l, float):
            return x if g == l == r == 1.0 else x * np.array([g * l, g * r], np.float32)
        out = np.empty_like(x)
        out[:, 0], out[:, 1] = x[:, 0] * g * l, x[:, 1] * g * r
        return out

    # ---- where the sound comes from
    def _stereo(self, project: Project, tl: Timeline, c: Clip):
        """(rate, read) of the clip's own sound in stereo, at the source's rate. None when it has none."""
        if c.kind == "compound":
            inner = project.timeline(c.timeline_id)
            if inner is None or self.depth >= MAX_DEPTH:
                return None
            st = self.nested.get(c.id)
            if st is None:
                st = self.nested[c.id] = _Stream(self.mixer, self.depth + 1, keep=96)
            if c.angle:  # multicam: only that sound track, kept so that the stream sees the same object each time
                if st.angle[:2] != (id(inner), c.angle):
                    st.angle = (id(inner), c.angle, replace(inner, tracks=inner.audio_tracks()[c.angle - 1:c.angle]), inner)
                inner = st.angle[2]
            m = stereo_matrix(("FL", "FR"), c.audio.channel_map) if c.audio.channel_map != "auto" else None

            def nested(a: int, n: int) -> np.ndarray:
                if n <= 0:
                    return np.zeros((0, 2), np.float32)
                x = st.read(project, inner, a, n)
                return x if m is None else x @ m

            return inner.sample_rate, nested
        if c.kind == "generator" and c.generator is not None:
            d = registry.get(c.generator.type)
            if d is None or d.category != "audio_generator" or d.make is None:
                return None
            gen, params = d.make(tl.sample_rate, 2), registry.resolve(c.generator, 0.0)
            return tl.sample_rate, lambda a, n: gen.render(a, n, params)
        item = project.media_item(c.media_id)
        if c.kind != "media" or item is None or item.audio is None:
            return None
        src = self.mixer.source
        f = src.file(item.path)
        if f is None:
            return None
        mat = stereo_matrix(f.names, c.audio.channel_map)
        if mat.shape == (2, 2) and np.array_equal(mat, np.eye(2, dtype=np.float32)):
            return f.rate, lambda a, n: src.read(item.path, a, n)
        return f.rate, lambda a, n: src.read(item.path, a, n) @ mat

    def _source(self, project: Project, tl: Timeline, c: Clip):
        """A function of (timeline sample, count) that gives the clip's sound, handles included."""
        got = self._stereo(project, tl, c)
        if got is None:
            return None
        rate, native = got
        R = tl.sample_rate
        at0 = Fraction(c.start) * R / tl.fps  # exact place of the clip's start, in samples
        speed = c.speed
        if isinstance(speed, Animated) and len({k.value for k in speed.keys}) == 1:
            speed = speed.keys[0].value
        if not isinstance(speed, Animated):
            v = Fraction(speed).limit_denominator(100000)
            if v == 0:
                return None
            if abs(v) == 1:
                # Whole samples: both sides of a cut in one take land on the same grid.
                off = round(c.source_in * R - v * at0)
                if v == 1:
                    return lambda s, n: convert_rate(native, rate, R, s + off, n)
                return lambda s, n: convert_rate(native, rate, R, off - s - n + 1, n)[::-1]
        zero, base = float(c.source_in), float(at0)
        fps, per = float(tl.fps), float(tl.fps) / R

        def place(t: np.ndarray, r: float) -> np.ndarray:
            """Source sample at rate ``r`` for timeline samples ``t`` counted from the clip's start."""
            return (zero + curves.travelled(speed, c.duration, t * per) / fps) * r

        if c.audio.preserve_pitch:
            c0 = round(at0)
            key = (c.id, c.media_id, c.timeline_id, c.source_in, speed, c.duration, c.audio.channel_map, R, tl.fps, round(c0 - base, 3))
            st = self.stretches.get(key)
            if st is None:
                st = Stretch(None, lambda t: place(t + (c0 - base), R), R)
                self.stretches[key] = st
                while len(self.stretches) > 128:
                    self.stretches.popitem(last=False)
            st.read = lambda a, n: convert_rate(native, rate, R, a, n)

            def read(s: int, n: int) -> np.ndarray:
                return st.render(s - c0, n)
        else:
            def read(s: int, n: int) -> np.ndarray:
                return read_at(native, place(np.arange(s, s + n) - base, rate))

        if not isinstance(speed, Animated):
            return read

        def gated(s: int, n: int) -> np.ndarray:
            f = (np.arange(s, s + n) - base) * per
            v = np.abs(curves.values(speed, f))
            x = read(s, n)
            return x if v.min(initial=1.0) >= STILL else x * np.clip(v / STILL, 0, 1)[:, None].astype(np.float32)

        return gated


def meter(x: np.ndarray) -> tuple[float, float, float, float]:
    """Peak left, peak right, RMS left, RMS right, linear."""
    if len(x) == 0:
        return 0.0, 0.0, 0.0, 0.0
    l, r = x[:, 0].copy(), x[:, 1].copy()  # side by side in memory is many times quicker
    n = len(x)
    return (max(float(l.max()), -float(l.min())), max(float(r.max()), -float(r.min())),
            math.sqrt(float(l @ l) / n), math.sqrt(float(r @ r) / n))


# ---------------------------------------------------------------- the front


class Mixer:
    """Thread safe. One mixer follows one position at a time: use ``fork`` for work beside playback."""

    def __init__(self, source: AudioSource | None = None, preroll: float = 2.0):
        self.source = source or AudioSource()
        self.preroll = preroll  # most seconds fed to effects before a new place
        self._lock = threading.RLock()
        self._streams: OrderedDict[str, _Stream] = OrderedDict()
        self._meters: deque[tuple[int, int, dict]] = deque(maxlen=128)  # (samples made up to here, start, values)
        self._made = 0
        self.pending: Callable[[], int] | None = None  # samples made but not heard yet, set by the player's owner
        self.listeners: list[Callable[[int, np.ndarray], None]] = []  # called with (start, block) of each new master block

    def fork(self) -> Mixer:
        """A second mixer over the same decoded sound, for export or analysis while this one plays."""
        return Mixer(self.source, self.preroll)

    def render(self, project: Project, timeline_id: str, start: int, n: int) -> np.ndarray:
        """``n`` samples of the finished stereo mix from sample ``start``, float32 ``(n, 2)``."""
        tl = project.timeline(timeline_id)
        if tl is None or n <= 0:
            return np.zeros((max(n, 0), 2), np.float32)
        with self._lock:
            st = self._streams.get(timeline_id)
            if st is None:
                st = self._streams[timeline_id] = _Stream(self)
                while len(self._streams) > 4:
                    self._streams.popitem(last=False)
            self._streams.move_to_end(timeline_id)
            return st.read(project, tl, start, n)

    def reset(self) -> None:
        """Forget the running state, so that the next render starts clean."""
        with self._lock:
            self._streams.clear()

    def processor(self, timeline_id: str, owner: str, effect_id: str):
        """The running effect of a track, clip or "master", for its display. None when it is not running."""
        st = self._streams.get(timeline_id)
        chain = st.chains.get(owner) if st is not None else None
        if chain is None:
            return None
        return next((p for (i, _t), p in zip(chain.sig, chain.procs, strict=False) if i == effect_id), None)

    # ---- meters
    def _metered(self, start: int, values: dict, block: np.ndarray) -> None:
        self._made += len(block)
        self._meters.append((self._made, start, values))
        for fn in list(self.listeners):
            fn(start, block)

    @property
    def meters(self) -> dict[str, tuple[float, float, float, float]]:
        """{track id or "master": (peak left, peak right, RMS left, RMS right)} of the sound heard now."""
        have = list(self._meters)
        if not have:
            return {}
        heard = self._made - (self.pending() if self.pending is not None else 0)
        return next((m for made, _s, m in have if made >= heard), have[-1][2])

    # ---- getting ready
    def _reads(self, project: Project, timeline_id: str, start: int, n: int):
        """(path, first second, last second) of every file heard in a range."""
        tl = project.timeline(timeline_id)
        if tl is None:
            return
        for t in tl.audio_tracks():
            for c in t.clips:
                c0, c1 = frame_to_sample(c.start, tl), frame_to_sample(c.end, tl)
                item = project.media_item(c.media_id)
                if not c.enabled or c1 <= start or c0 >= start + n or item is None or item.audio is None:
                    continue
                f = (np.array([max(start, c0), min(start + n, c1)]) - c0) * float(tl.fps) / tl.sample_rate
                p = float(c.source_in) + curves.travelled(c.speed, c.duration, f) / float(tl.fps)
                yield item.path, max(0.0, float(p.min())), max(0.0, float(p.max()))

    def prefetch(self, project: Project, timeline_id: str, start: int, n: int) -> None:
        """Decode what a range needs in the background."""
        for r in self._reads(project, timeline_id, start, n):
            self.source.prefetch(*r)

    def ready(self, project: Project, timeline_id: str, start: int, n: int) -> bool:
        """True when ``render`` for this range will not wait for the disk."""
        return all(self.source.ready(*r) for r in self._reads(project, timeline_id, start, n))
