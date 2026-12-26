from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from helpers import beep_times, decode_file, project_with, read_number
from splicewell.engine.cpu import CpuRenderer
from splicewell.engine.plan import plan_frame
from splicewell.export.exporter import ExportSettings, export
from splicewell.media.reader import MediaSource
from splicewell.model import Animated, Keyframe, Transition, evaluate, new_id, replace_track, source_time
from splicewell.model.serialize import project_from_data, project_to_data


def test_project_round_trips(clips):
    p, _ = project_with([clips["a"], clips["b"]])
    tl = p.timelines[0]
    c = tl.tracks[0].clips[0]
    c = replace(c, opacity=Animated((Keyframe(0, 0.0), Keyframe(10, 1.0, "bezier"))), source_in=Fraction(1001, 24000))
    p = p.with_timeline(replace_track(tl, replace(tl.tracks[0], clips=(c,) + tl.tracks[0].clips[1:])))
    import json

    assert project_from_data(json.loads(json.dumps(project_to_data(p)))) == p


def test_keyframes():
    a = Animated((Keyframe(0, 0.0), Keyframe(10, 1.0, "hold"), Keyframe(20, 5.0)))
    assert [evaluate(a, f) for f in (-5, 5, 15, 30)] == [0.0, 0.5, 1.0, 5.0]


def test_frames_are_exact(clips):
    p, tid = project_with([clips["a"], clips["b"]])
    r = CpuRenderer(MediaSource())
    for f in (0, 23, 24, 5, 47, 30):
        assert read_number(r.render(plan_frame(p, tid, f), 320, 180)) == (f if f < 24 else 1000 + f - 24)


def test_transition_uses_handles(clips):
    p, tid = project_with([clips["a"], clips["b"]])
    tl = p.timelines[0]
    v = tl.tracks[0]
    b = replace(v.clips[1], source_in=Fraction(12, 24))
    v = replace(v, clips=(v.clips[0], b), transitions=(Transition(new_id(), "transition.dissolve", v.clips[0].id, b.id, 20, 8),))
    p = p.with_timeline(replace_track(tl, v))
    item = plan_frame(p, tid, 26).items[0]
    assert item.a.time == Fraction(26, 24) and item.b.time == source_time(b, 2, tl.fps)
    assert 0 < item.progress < 1


@pytest.mark.e2e
def test_import_cut_export(clips, tmp_path):
    p, tid = project_with([clips["a"], clips["b"]], width=320, height=180)
    out = tmp_path / "out.mp4"
    export(p, tid, ExportSettings(str(out)))
    frames, sound, rate = decode_file(out)
    assert [read_number(f) for f in frames] == list(range(24)) + list(range(1000, 1024))
    assert np.allclose(beep_times(sound, rate), [0.5, 1.5], atol=0.012)
    want = CpuRenderer(MediaSource()).render(plan_frame(p, tid, 10), 320, 180)[..., :3] * 255
    assert np.abs(frames[10].astype(float) - want).mean() < 3
    assert not list(tmp_path.glob("*.partial*"))
