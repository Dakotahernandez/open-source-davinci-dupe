import time
from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt

from splicewell.audio.device import AudioIn
from splicewell.model import Animated, EffectInstance, Keyframe, evaluate, replace_track
from splicewell.ui.mixer import automation, bits, commands
from splicewell.ui.mixer.dialogs import DuckDialog, NormaliseDialog, VoiceRecorder
from splicewell.ui.mixer.loudness import LoudnessPanel
from splicewell.ui.mixer.panel import MixerPanel
from splicewell.ui.services import Services
from splicewell.ui.session import EditorSession
from test_audio_mixer import R, one, tone, write_wav


@pytest.fixture
def desk(qtbot, tmp_path, monkeypatch):
    """A session with a 4 s sound on A1 and the same on A2."""
    monkeypatch.setenv("SPLICEWELL_HOME", str(tmp_path / "home"))
    on = (np.arange(4 * R) >= R) & (np.arange(4 * R) < 2 * R)
    p, tid = one(write_wav(tmp_path / "a.wav", tone(500, 4, 0.2) * np.where(on, 1, 0.001)), [dict(id="a", duration=96)])
    tl = p.timeline(tid)
    a1, a2 = tl.audio_tracks()
    p = p.with_timeline(replace_track(tl, replace(a2, clips=(replace(a1.clips[0], id="b"),))))
    s, v = EditorSession(p), Services()
    v.attach(s)
    yield s, v
    v.close()


def track(s, i):
    return s.timeline.audio_tracks()[i]


def test_scale_goes_there_and_back():
    for db in (-96, -50, -12.5, 0, 6, 12):
        assert bits.pos_to_level(bits.level_to_pos(db)) == pytest.approx(db, abs=1e-6)
    assert bits.level_text(-96) == "Off" and bits.level_text(3) == "+3.0" and bits.level_text(0) == "0.0"


def test_strips_follow_the_project(desk, qtbot):
    s, v = desk
    m = MixerPanel(s, v)
    qtbot.addWidget(m)
    m.resize(700, 500)
    m.show()
    assert len(m.strips) == 2
    m.add_track()
    assert len(m.strips) == 3
    s.undo()
    assert len(m.strips) == 2
    a = m.strips[track(s, 0).id]
    f = a.fader
    qtbot.mousePress(f, Qt.LeftButton, pos=QPointF(13, f.y(0.0)).toPoint())
    for db in (-3, -6, -10):
        qtbot.mouseMove(f, QPointF(13, f.y(db)).toPoint())
    qtbot.mouseRelease(f, Qt.LeftButton, pos=QPointF(13, f.y(-10)).toPoint())
    assert track(s, 0).gain_db == pytest.approx(-10, abs=0.6) == a.number.value()
    s.undo()
    assert track(s, 0).gain_db == 0.0 and a.fader.value == 0.0, "one drag is one step"
    a.mute.click()
    a.solo.click()
    assert track(s, 0).muted and track(s, 0).solo
    m.master.fader._nudge(-2)
    assert s.timeline.master_gain_db == -2
    a.knob._commit(0.5, True)
    assert track(s, 0).pan == 0.5


def test_effect_slots(desk, qtbot):
    s, v = desk
    m = MixerPanel(s, v)
    qtbot.addWidget(m)
    m.show()
    a = m.strips[track(s, 0).id]
    for e in ("audio.eq", "audio.compressor", "audio.ducker", "audio.denoise"):
        a.add_effect(e)
    a.add_effect("blur.gaussian")
    kinds = lambda: [e.type for e in track(s, 0).effects]  # noqa: E731
    assert kinds() == ["audio.eq", "audio.compressor", "audio.ducker", "audio.denoise"] and len(a.rows) == 4 and len(m.windows) == 4
    assert track(s, 0).effects[2].params["source"] == track(s, 1).id
    a.move_effect(track(s, 0).effects[0].id, 1)
    assert kinds()[:2] == ["audio.compressor", "audio.eq"]
    a.toggle_effect(track(s, 0).effects[0].id)
    assert not track(s, 0).effects[0].enabled and not a.rows[0].effect.enabled
    eq = next(w for w in m.windows.values() if w.definition.id == "audio.eq")
    eq.graph.moved.emit("b2", {"b2_gain": 5.0, "b2_freq": 900.0}, True)
    assert track(s, 0).effects[1].params == {"b2_gain": 5.0, "b2_freq": 900.0} and eq.values()["b2_gain"] == 5.0
    eq._show_band("lc")
    eq.grab()
    noise = next(w for w in m.windows.values() if w.definition.id == "audio.denoise")
    noise.learn_noise()
    qtbot.waitUntil(lambda: noise.values()["mode"] == "learned", timeout=8000)
    assert len(noise.values()["profile"]) == 64 and noise.learned.text() == "Learned"
    a.remove_effect(track(s, 0).effects[1].id)
    assert len(m.windows) == 3, "its window closes with it"
    m.master.add_effect("audio.limiter")
    assert s.timeline.master_effects[0].type == "audio.limiter"
    for w in list(m.windows.values()):
        w.close()
    assert not m.windows


def test_writing_automation(desk, qtbot):
    s, v = desk
    tid = track(s, 0).id
    old = Animated((Keyframe(0, -6.0), Keyframe(80, -6.0)))
    s.edit_timeline("x", lambda tl: replace_track(tl, replace(tl.track(tid), gain_db=old)))
    w = automation.Writer(s, v)
    v.player.playing = True
    try:
        s.playhead = 10
        w.begin(tid, "gain_db")
        assert not w.move(tid, "gain_db", 0.0, "", "m"), "not armed"
        w.arm(tid, True)
        w.begin(tid, "gain_db")
        for f in range(10, 41):
            s.playhead = f
            assert w.move(tid, "gain_db", -6.0 + (f - 10) * 0.4, "", "m")
        live = track(s, 0).gain_db
        assert evaluate(live, 60) == pytest.approx(6.0), "the level stays where the fader is held"
        w.end(tid, "gain_db")
    finally:
        v.player.playing = False
    g = track(s, 0).gain_db
    assert len(g.keys) < 9, "a straight ride needs few keys"
    for f in range(10, 41):
        assert evaluate(g, f) == pytest.approx(-6.0 + (f - 10) * 0.4, abs=0.3)
    assert evaluate(g, 5) == -6.0 and evaluate(g, 46) == -6.0 and evaluate(g, 90) == -6.0
    s.end_merge()
    s.undo()
    assert track(s, 0).gain_db == old, "a pass is one step"


def test_loudness_panel_measures_and_matches(desk, qtbot):
    s, v = desk
    p = LoudnessPanel(s, v)
    qtbot.addWidget(p)
    p.resize(520, 380)
    p.show()
    p._set_target(-23.0)
    p.run()
    qtbot.waitUntil(lambda: p.whole is not None, timeout=15000)
    assert p.match.isEnabled() and "Whole timeline" in p.source.text()
    p.match_target()
    qtbot.waitUntil(lambda: p.job is None, timeout=15000)
    assert p.whole[0].integrated == pytest.approx(-23, abs=0.2) and p.integrated.note.text() == "On target"
    s.edit_timeline("x", lambda tl: replace(tl, master_gain_db=0.0))
    assert not p.match.isEnabled() and "changed" in p.source.text()
    p.grab()


def test_normalise_and_duck_dialogs(desk, qtbot):
    s, v = desk
    s.set_selection(["a"])
    d = NormaliseDialog(s, v)
    qtbot.addWidget(d)
    d.mode.set_value("peak")
    d._mode("peak")
    d.run()
    qtbot.waitUntil(lambda: s.undo_label() == "Normalise clips", timeout=8000)
    assert track(s, 0).clips[0].audio.gain_db == pytest.approx(-3 - 20 * np.log10(0.2), abs=0.1)
    d = DuckDialog(s, v)
    qtbot.addWidget(d)
    assert d.music.value() == track(s, 1).id and d._sources() == [track(s, 0).id]
    d.run()
    qtbot.waitUntil(lambda: s.undo_label() == "Duck music", timeout=8000)
    g = track(s, 1).gain_db
    assert evaluate(g, 5) == 0 and evaluate(g, 36) == -12 and evaluate(g, 90) == 0


def test_generators_and_crossfades(desk, qtbot):
    s, v = desk
    s.set_playhead(24)
    v.actions.trigger("sound.tone")
    made = track(s, 2)
    assert made.clips[0].generator.type == "audio.tone" and made.clips[0].start == 24
    from splicewell.model import ops

    s.edit_timeline("Split", lambda tl: ops.split(tl, 48, ["a"]))
    s.set_selection([c.id for c in track(s, 0).clips])
    commands.crossfade_cuts(s, v)
    x = track(s, 0).transitions
    assert len(x) == 1 and x[0].type == "audio.crossfade" and x[0].start < 48 < x[0].end


def test_recording_lands_where_it_was_spoken(desk, qtbot, tmp_path):
    s, v = desk

    class Mic:
        """Gives 0.25 s of silence and then a steady tone, all at once."""

        latency = 0.0

        def __init__(self, callback, samplerate, **kw):
            self.cb, self.rate = callback, samplerate

        def start(self):
            self.cb(np.full((self.rate // 2, 1), 0.25, np.float32), self.rate // 2, None, None)

        def stop(self):
            pass

        close = stop

    d = VoiceRecorder(s, v, make_input=lambda **kw: AudioIn(stream_factory=Mic, **kw))
    s.path = str(tmp_path / "film.splicewell")
    qtbot.addWidget(d)
    d.show()
    d.countdown.set_value(False)
    s.set_playhead(12)
    d.begin()
    assert d.state == "recording"
    start = 12 * 2000
    first = d.input.first_at
    d._pairs = [(first + 0.1 + k / 100, start + int(k / 100 * R)) for k in range(5)]  # play was heard 0.1 s into the take
    d._timer.stop()
    d.stop()
    clip = track(s, 2).clips[0]
    assert clip.start == 12 and float(clip.source_in) == pytest.approx(0.1, abs=1e-3) and clip.duration == 9
    item = s.project.media[-1]
    assert item.path.endswith("Voice 1.wav") and (tmp_path / "Recordings" / "Voice 1.wav").exists()
    x = v.mixer.render(s.project, s.timeline_id, 14 * 2000, 100)
    assert np.abs(x).max() > 0.2
    s.undo()
    assert len(s.timeline.audio_tracks()) == 2 and len(s.project.media) == 1, "one step"
    assert not v.player.playing
    time.sleep(0)


def test_no_microphone_says_so(desk, qtbot, monkeypatch):
    monkeypatch.setattr("splicewell.ui.mixer.dialogs.input_devices", lambda rescan=False: [])
    s, v = desk
    d = VoiceRecorder(s, v)
    qtbot.addWidget(d)
    assert not d.go.isEnabled() and "No microphone" in d.text.text()


def test_meter_falls_and_the_light_stays(qtbot):
    m = bits.Meter()
    qtbot.addWidget(m)
    m.feed((1.2, 0.5, 0.4, 0.2), now=0.0)
    assert m.clipped and m.peak[0] == pytest.approx(1.58, abs=0.01)
    for i in range(1, 100):
        m.feed(None, now=i * 0.05)
    assert m.peak[0] < -90 and m.held[0] < -60 and m.clipped
    m.clear()
    assert not m.clipped


def test_unknown_and_locked(desk, qtbot):
    s, v = desk
    tid = track(s, 0).id
    s.edit_timeline("x", lambda tl: replace_track(tl, replace(tl.track(tid), effects=(EffectInstance("audio.gone"),), locked=True)))
    m = MixerPanel(s, v)
    qtbot.addWidget(m)
    a = m.strips[tid]
    assert a.rows[0].name == "audio.gone" and not a.fader.isEnabled()
    m.open_effect(tid, track(s, 0).effects[0].id).close()


def test_track_names_pan_law_and_automation(desk, qtbot):
    s, v = desk
    m = MixerPanel(s, v)
    qtbot.addWidget(m)
    m.show()
    a = m.strips[track(s, 0).id]
    a.title.begin()
    a.title._edit.setText("Voice")
    a.title._done()
    assert track(s, 0).name == "Voice" == a.title.name
    m.set_pan_law(-3.0)
    assert s.project.settings["audio.pan_law"] == -3.0
    s.edit_timeline("x", lambda tl: replace_track(tl, replace(track(s, 0), gain_db=Animated((Keyframe(0, 0.0), Keyframe(40, -8.0))))))
    s.set_playhead(20)
    assert a.fader.value == pytest.approx(-4, abs=0.01), "the fader rides its automation"
    a._clear_automation()
    assert track(s, 0).gain_db == pytest.approx(-4)


def test_live_loudness_listens_while_playing(desk, qtbot):
    s, v = desk
    p = LoudnessPanel(s, v)
    qtbot.addWidget(p)
    p.show()
    v.player.play(1.0)
    qtbot.waitUntil(lambda: p.live is not None and p.live.reading().seconds > 0.4, timeout=8000)
    assert "Since play started" in p.source.text() or p._timer.isActive()
    v.player.pause()
    assert not v.mixer.listeners and p._shown.history.shape[1] == 2


def test_the_effects_browser_puts_sound_things_on_sound_tracks(desk, qtbot):
    from splicewell.model import ops
    from splicewell.ui.effects_browser.apply import apply_effect
    from splicewell.ui.effects_browser.panel import catalogue

    s, _v = desk
    assert {i.category for i in catalogue() if i.id in ("audio.tone", "audio.noise")} == {"audio"}
    s.edit_timeline("Split", lambda tl: ops.split(tl, 48, ["a"]))
    s.set_selection([])
    s.set_playhead(50)
    assert apply_effect(s, "audio.crossfade")
    assert len(track(s, 0).transitions) == 1 and not any(t.transitions for t in s.timeline.video_tracks())
    assert apply_effect(s, "audio.noise", frame=100, track_id=track(s, 1).id)
    c = track(s, 1).clips[-1]
    assert (c.start, c.generator.type) == (100, "audio.noise")


def test_recorder_closes_by_button_and_escape(desk, qtbot):
    s, v = desk
    for close in (lambda d: d.close(), lambda d: qtbot.keyClick(d, Qt.Key_Escape)):
        d = VoiceRecorder(s, v)
        qtbot.addWidget(d)
        d.show()
        close(d)
        assert not d.isVisible()
