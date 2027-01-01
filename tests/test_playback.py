"""Playback timing, measured in simulated time: no sleeping and no real device."""

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from splicewell.audio.mixer import frame_to_sample
from splicewell.engine.plan import plan_frame
from splicewell.model import (
    Clip,
    EffectInstance,
    Grade,
    GradeNode,
    new_id,
    new_project,
    replace_clip,
    replace_track,
)
from splicewell.playback.clock import Course, SystemClock
from splicewell.playback.controller import PlaybackController, Player
from splicewell.playback.sound import SoundOut
from splicewell.ui.session import EditorSession


def project(frames=240, fps=Fraction(24), **kw):
    p = new_project(width=64, height=36, fps=fps, **kw)
    tl = p.timelines[0]
    c = Clip(new_id(), "generator", "Colour", 0, frames, generator=EffectInstance("generator.solid"))
    return p.with_timeline(replace_track(tl, replace(tl.tracks[0], clips=(c,))))


class NumberRenderer:
    """Writes the frame number and a tag from the plan into the picture."""

    def __init__(self):
        self.drawn = []

    def render_u8(self, plan, w, h):
        self.drawn.append(plan.frame)
        img = np.zeros((h, w, 4), np.uint8)
        img[0, 0, :2] = plan.frame & 255, plan.frame >> 8
        img[0, 0, 2] = round(plan.items[0].opacity * 100) if plan.items else 0
        return img


class FakeDevice:
    """Sound output on the simulated clock, with some latency before the first sample is heard."""

    available = True
    rate = 48000

    def __init__(self, sim, latency=0.05):
        self.sim, self.latency = sim, latency
        self.running = False

    def start(self, render, first, speed=1.0):
        self.render, self.first, self.speed, self.t0, self.running = render, first, speed, self.sim.t + self.latency, True

    def stop(self):
        self.running = False

    def position(self):
        return round(self.first + max(0.0, self.sim.t - self.t0) * self.rate * self.speed)


class Sim:
    """Runs a player with ``workers`` that each take ``cost`` seconds a picture."""

    def __init__(self, proj, cost=0.001, workers=1, device=False, session=None):
        self.t, self.cost, self.workers = 0.0, cost, workers
        self.renderer = NumberRenderer()
        self.device = FakeDevice(self) if device else None
        self.player = Player(lambda: self.renderer, clock=SystemClock(lambda: self.t), threads=0, timers=False)
        if device:
            self.player.sound = SoundOut(object(), self.device, threaded=False)
        self.busy = []
        self.shown = []  # (time, frame)
        self.player.frame_ready.connect(lambda img, f: self.shown.append((self.t, f, img)))
        self.player.set_scene(proj, proj.timelines[0].id)
        self.settle()

    def settle(self):
        for _ in range(200):
            self.step(self.cost)
            if not self.busy:
                return

    def step(self, dt=0.002):
        self.t += dt
        for item in [b for b in self.busy if b[0] <= self.t + 1e-9]:
            self.busy.remove(item)
            result = self.player.store.run(item[1])
            item[1].seconds = self.cost
            self.player.store.finish(item[1], result)
        while len(self.busy) < self.workers and (job := self.player.store.take()) is not None:
            self.busy.append((self.t + self.cost, job))
        self.player.advance()

    def run(self, seconds, dt=0.002):
        end = self.t + seconds
        while self.t < end:
            self.step(dt)


def number(img):
    return int(img[0, 0, 0]) + 256 * int(img[0, 0, 1])


@pytest.mark.parametrize("fps", [Fraction(24), Fraction(24000, 1001), Fraction(30000, 1001), Fraction(60000, 1001)])
def test_pictures_follow_the_sound(fps):
    s = Sim(project(600, fps), cost=0.004, device=True)
    s.player.play()
    s.shown.clear()
    at = []
    s.player.frame_ready.connect(lambda _i, f: at.append((f, s.device.position() / 48000 * float(fps))))
    s.run(4)
    assert len(at) > 3.5 * fps
    assert all(-0.01 < heard - f < 1.01 for f, heard in at)
    assert [f for f, _ in at] == list(range(len(at)))
    assert s.player.drops == 0
    assert all(number(img) == f for _, f, img in s.shown)


def test_slow_renderer_drops_and_counts():
    s = Sim(project(2400), cost=2.6 / 24, device=True)
    s.player.quality = "full"
    s.settle()
    s.player.play()
    s.shown.clear()
    s.run(5)
    ticks = s.player.position + 1
    shown = len({f for _, f, _ in s.shown})
    assert ticks == pytest.approx(5 * 24, abs=10)
    assert abs(shown + s.player.drops - ticks) <= 1
    assert shown >= ticks / 3 - 3, "every picture drawn should be drawn in time to be seen"
    late = [t * 24 for t, f, _ in s.shown if f and abs((t - s.device.t0) * 24 - f) > 1.1]
    assert not late


def test_auto_quality_backs_off_then_recovers():
    s = Sim(project(4000), cost=0.09)
    s.player.play()
    s.run(4)
    assert s.player.size == (16, 10)
    s.cost = 0.002
    s.run(6)
    assert s.player.size == (64, 36)
    assert s.player.quality == "auto"


def test_seek_never_shows_an_older_request():
    s = Sim(project(), cost=0.05)
    s.player.play()
    s.run(0.5)
    s.player.pause()
    s.shown.clear()
    for f in (100, 150, 200):
        s.player.seek(f)
        s.step(0.004)
    s.run(0.5)
    frames = [f for _, f, _ in s.shown]
    assert frames == sorted(frames) and frames[-1] == 200
    assert set(frames) <= {100, 150, 200}
    assert number(s.player.last_frame) == 200
    s.player.play()
    s.run(0.3)
    s.shown.clear()
    s.player.seek(20)
    s.run(0.3)
    assert all(20 <= f < 40 for _, f, _ in s.shown)


def test_seek_is_quick_and_skips_what_was_passed_over():
    s = Sim(project(), cost=0.05)
    s.renderer.drawn.clear()
    for f in range(10, 200):
        s.player.seek(f)
    s.run(0.2)
    assert s.shown[-1][1] == 199
    assert len(s.renderer.drawn) <= 3


def test_edit_while_playing_has_no_gap():
    p = project()
    s = Sim(p, cost=0.01, workers=2)
    s.player.play()
    s.run(1)
    tl = p.timelines[0]
    q = p.with_timeline(replace_clip(tl, replace(tl.tracks[0].clips[0], opacity=0.5)))
    s.player.set_scene(q, tl.id)
    t = s.t
    s.shown.clear()
    s.run(1)
    assert s.player.drops == 0
    new = [at for at, _, img in s.shown if img[0, 0, 2] == 50]
    assert new and new[0] - t < 0.15
    assert all(img[0, 0, 2] == 50 for at, _, img in s.shown if at > new[0])


def test_a_drag_faster_than_drawing_still_moves():
    p = project()
    s = Sim(p, cost=0.05)
    tl = p.timelines[0]
    s.shown.clear()
    for i in range(50):
        c = replace(tl.tracks[0].clips[0], opacity=1 - i / 100)
        s.player.set_scene(p.with_timeline(replace_clip(tl, c)), tl.id)
        s.step(0.01)
    during = [int(img[0, 0, 2]) for _, _, img in s.shown]
    assert len(during) >= 5 and during == sorted(during, reverse=True)
    s.run(0.3)
    assert s.player.last_frame[0, 0, 2] == 51 and s.player.last_frame.shape[1] == 64


def test_edit_elsewhere_keeps_the_pictures():
    p = project()
    s = Sim(p, cost=0.01)
    n = len(s.renderer.drawn)
    tl = p.timelines[0]
    s.player.set_scene(p.with_timeline(replace(tl, name="Other name")), tl.id)
    s.run(0.2)
    assert len(s.renderer.drawn) == n


def test_shuttle_steps_through_the_speeds():
    s = Sim(project(4000))
    pl = s.player
    seen = []
    for d in (1, 1, 1, 1, 1, -1, -1, -1, -1, -1, 0):
        pl.jkl(d)
        seen.append(pl.speed)
    assert seen == [1, 2, 4, 8, 8, 4, 2, 1, -1, -2, 0]
    assert not pl.playing


def test_shuttle_covers_the_ground():
    s = Sim(project(4000), device=True)
    s.player.play(4)
    s.run(2)
    assert s.player.position == pytest.approx(4 * 48, abs=10)
    assert all(f % 4 == 0 for _, f, _ in s.shown)
    s.player.play(-2)
    a = s.player.position
    s.run(1)
    assert s.player.position == pytest.approx(a - 48, abs=6)


def test_stops_on_the_last_frame_and_plays_again_from_the_start():
    s = Sim(project(12))
    states = []
    s.player.state_changed.connect(states.append)
    s.player.play()
    s.run(1)
    assert states == [True, False] and s.player.position == 11 and number(s.player.last_frame) == 11
    s.player.play()
    s.run(0.1)
    assert s.player.position < 5


def test_loop_stays_in_the_range():
    p = project()
    tl = replace(p.timelines[0], in_point=20, out_point=30)
    s = Sim(p.with_timeline(tl), device=True)
    s.player.loop = True
    s.player.seek(20)
    s.settle()
    s.shown.clear()
    s.player.play()
    s.run(2)
    assert [f for _, f, _ in s.shown][:25] == [20 + i % 10 for i in range(25)]
    assert s.player.playing
    s.player.loop = False
    s.run(0.2)
    assert s.player.playing


def test_play_in_to_out_and_around():
    p = project()
    s = Sim(p.with_timeline(replace(p.timelines[0], in_point=20, out_point=30)))
    s.shown.clear()
    s.player.play_in_to_out()
    s.run(1)
    assert [f for _, f, _ in s.shown] == list(range(20, 30))
    s.player.seek(100)
    s.settle()
    s.player.play_around(0.5)
    assert s.player.position == 88
    s.run(2)
    assert not s.player.playing and s.player.position == 100


def test_empty_timeline_does_nothing():
    s = Sim(new_project())
    s.player.play()
    assert not s.player.playing
    s.player.step(-1)
    assert s.player.position == 0 and s.player.last_frame.shape[2] == 4


def test_a_failing_picture_is_reported_once_and_playback_goes_on(caplog):
    s = Sim(project())
    said = []
    s.player.failed.connect(said.append)
    s.renderer.render_u8 = lambda *a: 1 / 0
    s.player.refresh()
    s.player.play()
    s.run(0.5)
    assert len(said) == 1 and s.player.playing and s.player.position > 5


def test_loop_sound_wraps_on_the_sample():
    p = project(fps=Fraction(30000, 1001))
    tl = p.timelines[0]

    class Ramp:
        def render(self, _p, _t, start, n):
            return np.repeat(np.arange(start, start + n, dtype=np.float64)[:, None], 2, 1)

    out = SoundOut(Ramp(), FakeDevice(None), threaded=False)
    out.set_scene(p, tl.id)
    out.prepare(Course(12, 10, 17, loop=True), tl)
    lo, hi = frame_to_sample(10, tl), frame_to_sample(17, tl)
    x = np.concatenate([out._render(lo + i * 1000, 1000)[:, 0] for i in range(60)])
    jumps = np.flatnonzero(np.diff(x) < 0)
    assert x.min() == lo and x.max() in (hi - 1, hi)
    want = [round((k + 1) * 7 * 1601.6) - 1 for k in range(len(jumps))]
    assert np.abs(jumps - want).max() <= 1
    once = SoundOut(Ramp(), FakeDevice(None), threaded=False)
    once.set_scene(p, tl.id)
    once.prepare(Course(10, 10, 17), tl)
    y = once._render(hi - 10, 20)[:, 0]
    assert y[9] == hi - 1 and not y[10:].any()


def test_bypass_and_compare_draw_without_the_grade():
    p = project()
    tl = p.timelines[0]
    c = tl.tracks[0].clips[0]
    grade = Grade((GradeNode(effects=(EffectInstance("color.exposure", {"stops": 1.0}),)),))
    p = p.with_timeline(replace_clip(tl, replace(c, grade=grade)))
    from splicewell.playback.frames import Scene

    assert plan_frame(p, tl.id, 0).items[0].grade
    assert not Scene(p, tl.id, bypass="grade").plan(0).items[0].grade
    s = Sim(p)
    s.player.compare = True
    s.settle()
    assert s.player.before_frame is not None


def test_threads_deliver_and_stop(qtbot):
    from splicewell.ui.services import Services

    session = EditorSession(project(48))
    services = Services()
    pl = PlaybackController(session, services)
    with qtbot.waitSignal(pl.frame_ready, check_params_cb=lambda _i, f: f == 30, timeout=5000):
        session.set_playhead(30)
    pl.play(8)
    qtbot.waitUntil(lambda: not pl.playing, timeout=5000)
    assert session.playhead == 47
    threads = list(pl.store._threads)
    pl.close()
    assert not any(t.is_alive() for t in threads)


def test_cache_stays_within_its_budget():
    s = Sim(project())
    s.player.store.budget = 64 * 36 * 4 * 30
    s.player.play()
    s.run(5)
    assert s.player.store._bytes <= s.player.store.budget
    assert len(s.player.cached_frames) <= 30 and s.player.drops == 0


def test_real_threads_stay_in_step_with_a_device(qtbot):
    """A stand-in sound card that pulls blocks in real time, with the real output code and real workers."""
    import threading
    import time

    from splicewell.audio.device import AudioOut
    from splicewell.audio.mixer import Mixer

    class Card:
        latency = 0.03

        def __init__(self, samplerate, callback, **_kw):
            self.rate, self.callback, self.on = samplerate, callback, False

        def start(self):
            self.on = True
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()

        def run(self):
            t0, n = time.perf_counter(), 0
            while self.on:
                self.callback(np.zeros((480, 2), np.float32), 480, None, None)
                n += 480
                time.sleep(max(0, t0 + n / self.rate - time.perf_counter()))

        def abort(self):
            self.on = False
            self.thread.join(1)

        stop = abort

        def close(self):
            pass

    r = NumberRenderer()
    out = AudioOut(stream_factory=Card)
    pl = Player(lambda: r, Mixer(), out)
    p = project(240)
    pl.set_scene(p, p.timelines[0].id)
    seen = []
    pl.play()
    pl.frame_ready.connect(lambda img, f: seen.append((f, out.position() / 48000 * 24, number(img))))
    qtbot.waitUntil(lambda: pl.position >= 24, timeout=8000)
    pl.pause()
    pl.close()
    assert len(seen) > 12
    assert all(-0.05 <= heard - f < 1.5 and n == f for f, heard, n in seen[1:-1])
    assert not pl.sound.device.running


def test_colours_are_taken_from_the_plain_picture(qtbot):
    from splicewell.ui.services import Services

    session, services = EditorSession(project(48)), Services()
    pl = PlaybackController(session, services)
    try:
        pl.bypass = "grade"
        session.source_colors.emit(True)
        assert pl.bypass == "all"
        session.source_colors.emit(False)
        assert pl.bypass == "grade"
        session.source_colors.emit(True)
        session.apply("Rename", lambda p: replace(p, name="x"))
        assert pl.bypass == "grade", "an edit always brings the finished picture back"
    finally:
        pl.close()
        services.close()
