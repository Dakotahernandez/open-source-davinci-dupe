import threading
from fractions import Fraction

import numpy as np
import pytest

from parity import check_parity
from splicewell.effects import registry
from splicewell.effects._lib import fbm, pixels, samp
from splicewell.effects.registry import RenderContext
from splicewell.effects.stabilize import (
    analyse,
    analyse_clip,
    corrections,
    covers,
    motion_between,
    small_grey,
)
from splicewell.model import EffectInstance

W, H = 384, 216


@pytest.fixture(scope="module")
def world():
    """A wide textured scene that a camera can look at."""
    x, y = pixels(540, 900)
    g = 0.55 * fbm(x / 40, y / 40, 3) + 0.45 * fbm(x / 9, y / 9, 8)
    g = (g - g.min()) / (g.max() - g.min())
    rgb = np.stack([g, np.clip(g * 1.2 - 0.1, 0, 1), 1 - g, np.ones_like(g)], -1)
    return rgb.astype(np.float32)


def look(world, dx=0.0, dy=0.0, turn=0.0, scale=1.0, person=None):
    """The scene moves by (dx, dy) pixels, turns and grows about the middle of the picture."""
    x, y = pixels(H, W)
    a = np.exp(1j * np.radians(turn)) * scale
    z = ((x - W / 2 - dx) + 1j * (y - H / 2 - dy)) / a
    out = samp(world, z.real + 450, z.imag + 270)
    if person is not None:
        out[60:200, int(person) : int(person) + 70, :3] = (0.8, 0.3, 0.2)
        out[70:190:9, int(person) + 5 : int(person) + 60, :3] = 0.1
    return out


def test_measures_shift_turn_and_zoom_past_a_moving_person(world):
    a = small_grey(look(world, person=100))
    b = small_grey(look(world, 5.3, -3.6, 1.2, 1.015, person=112))
    m, s = motion_between(a, b)
    assert abs(s.real * W - 5.3) < 0.35 and abs(s.imag * W + 3.6) < 0.35
    assert abs(np.degrees(np.angle(m)) - 1.2) < 0.1 and abs(abs(m) - 1.015) < 0.003
    assert motion_between(np.zeros((50, 50), np.float32), np.zeros((50, 50), np.float32)) == (1, 0)


def shaky(n=48, pan=1.0):
    rng = np.random.default_rng(4)
    j = lambda k: np.convolve(rng.normal(0, k, n + 4), [0.2, 0.6, 1, 0.6, 0.2], "valid")  # noqa: E731
    return [(pan * (i - n / 2) + a, b, c) for i, a, b, c in zip(range(n), j(3), j(3), j(0.5), strict=True)]


@pytest.mark.slow
def test_steadies_a_pan_and_keeps_the_pan(world):
    moves = shaky()
    frames = [look(world, *m) for m in moves]
    track = analyse((i / 24, f) for i, f in enumerate(frames))
    assert len(track) == 48
    d = registry.get("repair.stabilize")
    p = d.defaults() | {"track": track, "smooth": 0.6, "borders": "clear", "zoom": 100}

    def leftover(src):  # how the picture moves from frame to frame
        return np.array([motion_between(small_grey(a), small_grey(b)) for a, b in zip(src[8:-9], src[9:-8], strict=True)])

    steady = [d.cpu(f, p, RenderContext(W, H, W / 1920, frame=i, source_time=i / 24)) for i, f in enumerate(frames)]
    before, after = leftover(frames), leftover([np.where(s[..., 3:] > 0, s, f) for s, f in zip(steady, frames, strict=True)])
    jump = lambda v: np.abs(np.diff(v[:, 1])).mean() * W  # noqa: E731
    assert jump(after) < 0.2 * jump(before)
    assert np.degrees(np.abs(np.angle(after[:, 0]))).mean() < 0.2 * np.degrees(np.abs(np.angle(before[:, 0]))).mean()
    assert abs(after[:, 1].real.mean() * W - 1.0) < 0.35  # the pan is still there


def path_of(moves):
    a, b, out, last = 1 + 0j, 0j, [], (1 + 0j, 0j)
    for i, (dx, dy, turn) in enumerate(moves):
        now = (np.exp(1j * np.radians(turn)), complex(dx, dy) / W)
        ma = now[0] / last[0]
        mb = now[1] - ma * last[1]
        a, b, last = ma * a, ma * b + mb, now
        out.append((i / 24, b.real, b.imag, float(np.angle(a)), 0.0))
    return tuple(out)


def test_auto_zoom_hides_the_borders_and_no_more():
    track = path_of(shaky())
    tall = H / W
    t, a, b, zoom = corrections(track, "smooth", 0.8, 1.0, True, True, tall, True, 3.0)
    assert 1.01 < zoom < 1.3
    corner = np.array([0.5 + 0.5j * tall, 0.5 - 0.5j * tall, -0.5 + 0.5j * tall, -0.5 - 0.5j * tall])
    for z, inside in ((zoom, True), (zoom * 0.99, False)):
        q = a[:, None] * corner / z + b[:, None]
        assert (np.abs(q.real).max() <= 0.5 + 1e-6 and np.abs(q.imag).max() <= 0.5 * tall + 1e-6) == inside


def test_result_does_not_depend_on_where_the_path_began():
    track = path_of(shaky(pan=6.0))
    later = []
    for t, x, y, turn, grow in track:  # the same moves, counted from a view ten pictures away
        b = complex(x, y) + np.exp(grow + 1j * turn) * (10 - 3j)
        later.append((t, b.real, b.imag, turn, grow))
    later = tuple(later)
    r1 = corrections(track, "smooth", 0.5, 1.0, True, True, 0.5625, False, 2.0)
    r2 = corrections(later, "smooth", 0.5, 1.0, True, True, 0.5625, False, 2.0)
    assert np.allclose(r1[1], r2[1], atol=1e-6) and np.allclose(r1[2], r2[2], atol=1e-6)


def test_hold_still_cancels_everything(world):
    moves = shaky(12, pan=0.0)
    d = registry.get("repair.stabilize")
    p = d.defaults() | {"track": path_of(moves), "mode": "lock", "borders": "clear"}
    out = [d.cpu(look(world, *m), p, RenderContext(W, H, source_time=i / 24)) for i, m in enumerate(moves)]
    mid = np.stack(out)[:, 60:-60, 80:-80, :3]
    assert mid.std(0).mean() < 0.012
    assert np.stack([look(world, *m) for m in moves])[:, 60:-60, 80:-80, :3].std(0).mean() > 0.04


class Shot:
    """A frame source whose picture moves one pixel to the right at every frame."""

    def __init__(self, world):
        self.world, self.threads = world, set()

    def picture(self, path, kind, time, max_size=None):
        self.threads.add(threading.current_thread().name)
        return look(self.world, float(time) * 24)


def project_with_shot():
    from dataclasses import replace

    from splicewell.model import Clip, MediaItem, VideoInfo, new_id, new_project, replace_track

    item = MediaItem(new_id(), "shot", path="shot.mov", kind="video", video=VideoInfo(W, H, Fraction(24)), duration=Fraction(1))
    clip = Clip(new_id(), "media", "shot", 0, 12, media_id=item.id, effects=(EffectInstance("repair.stabilize", id="fx"),))
    p = new_project()
    tl = replace_track(p.timelines[0], replace(p.timelines[0].video_tracks()[0], clips=(clip,)))
    return replace(p, media=(item,), timelines=(tl,)), tl.id, clip.id


def test_analyses_a_clip_with_its_handles_and_stops_when_told(world):
    p, tl, clip = project_with_shot()
    seen = []
    track = analyse_clip(p, tl, clip, Shot(world), lambda n, total: seen.append((n, total)))
    assert len(track) == 24 and seen[-1] == (24, 24) and abs(track[-1][1] * W - 23) < 1
    assert covers(track, p, tl, clip) and not covers(track[:6], p, tl, clip)
    assert analyse_clip(p, tl, clip, Shot(world), cancelled=lambda: True) == ()
    with pytest.raises(ValueError, match="Only video clips"):
        analyse_clip(p, tl, "nothing", Shot(world))


def test_the_inspector_can_analyse_and_the_result_is_one_undo_step(qtbot, world):
    from splicewell.ui.jobs import JobManager
    from splicewell.ui.session import EditorSession
    from splicewell.ui.stabilize_row import StabilizeRow

    p, _tl, clip = project_with_shot()
    s = EditorSession(p)

    class Services:
        jobs, media = JobManager(), Shot(world)

    w = StabilizeRow(s, Services, clip, "fx")
    qtbot.addWidget(w)
    assert w.button.text() == "Analyse clip" and "Not analysed" in w.note.text()
    w.button.click()
    assert w.button.text() == "Cancel"
    qtbot.waitUntil(lambda: bool(s.timeline.find_clip(clip)[1].effects[0].params.get("track")), timeout=20000)
    qtbot.waitUntil(lambda: w.button.text() == "Analyse again", timeout=2000)
    assert "MainThread" not in Services.media.threads
    s.undo()
    assert "track" not in s.timeline.find_clip(clip)[1].effects[0].params
    Services.jobs.close()


def test_a_saved_path_survives_the_project_file():
    from splicewell.model.serialize import _plain, to_data

    track = path_of(shaky(6))
    assert _plain(to_data(track)) == track


@pytest.mark.gpu
@pytest.mark.parametrize("borders", ["zoom", "mirror", "clear"])
def test_gpu(borders):
    check_parity("repair.stabilize", {"track": path_of(shaky()), "borders": borders, "zoom": 110.0}, source_time=0.63)
