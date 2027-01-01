import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, map_coordinates

from splicewell.color import track
from splicewell.model.params import Animated, Keyframe, evaluate

H, W = 270, 480


def texture(seed, sigma=2.0, h=H, w=W):
    a = gaussian_filter(np.random.default_rng(seed).random((h, w)), sigma)
    return ((a - a.min()) / np.ptp(a)).astype(np.float32)


BACK, FRONT = texture(1, 3.0), texture(2, 2.0)
C0 = np.array([170.0, 130.0])


def truth(f):
    """Centre, scale and degrees of the moving disc."""
    return C0 + (3.1 * f, 18 * np.sin(f / 9)), 1 + 0.008 * f, 0.9 * f


def frame(f, noise=0.01, light=0.0):
    c, s, a = truth(f)
    y, x = np.mgrid[:H, :W] + 0.5
    r = np.deg2rad(a)
    dx, dy = x - c[0], y - c[1]
    u, v = (dx * np.cos(r) + dy * np.sin(r)) / s, (dy * np.cos(r) - dx * np.sin(r)) / s
    front = map_coordinates(FRONT, (v + C0[1] - 0.5, u + C0[0] - 0.5), order=1, mode="nearest")
    m = np.clip(48 - np.hypot(u, v) + 0.5, 0, 1)
    img = BACK * 0.7 * (1 - m) + front * m
    return (img * (1 - light * f) + np.random.default_rng(f).normal(0, noise, img.shape)).astype(np.float32)


SHAPE = {"shape": "ellipse", "center": (C0[0] / W, C0[1] / H), "width": 80 / W, "height": 80 / H, "rotation": 10.0}


def errors(keys, t):
    e = []
    for f in t.frames:
        c, s, a = truth(f)
        got = evaluate(keys["center"], f)
        e.append((np.hypot(got[0] * W - c[0], got[1] * H - c[1]), abs(evaluate(keys["width"], f) / SHAPE["width"] - s),
                  abs(evaluate(keys["rotation"], f) - 10 - a)))
    return np.max(e, 0)


def test_follows_position_size_and_turn():
    keys, t = track.track_shape(frame, range(0, 31, 1), SHAPE)
    assert t.lost_at is None and t.frames == list(range(31))
    move, size, turn = errors(keys, t)
    assert move < 0.6 and size < 0.01 and turn < 0.6, (move, size, turn)
    assert min(t.quality) > 0.5


def test_backwards_with_changing_light():
    c, s, a = truth(20)
    start = SHAPE | {"center": (c[0] / W, c[1] / H), "width": SHAPE["width"] * s, "height": SHAPE["height"] * s, "rotation": 10.0 + a}
    keys, t = track.track_shape(lambda f: frame(f, light=0.02), range(20, -1, -1), start)
    assert t.lost_at is None and [k.frame for k in keys["center"].keys] == list(range(21))
    move, size, turn = errors(keys, t)
    assert move < 0.8 and size < 0.015 and turn < 0.8, (move, size, turn)


def test_point_only():
    keys, t = track.track_point(lambda f: np.roll(BACK, (2 * f, -5 * f), (0, 1)), range(12), (0.5, 0.4), 0.06)
    assert t.lost_at is None
    x, y = evaluate(keys, 11)
    assert abs(x * W - (240 - 55)) < 0.3 and abs(y * H - (108 + 22)) < 0.3


def test_says_when_it_can_not():
    flat = np.full((H, W), 0.5, np.float32)
    keys, t = track.track_shape(lambda f: flat, range(5), SHAPE)
    assert t.lost_at == 0 and "too little detail" in t.message and len(keys["center"].keys) == 1
    cut = track.track_shape(lambda f: frame(f) if f < 5 else texture(50 + f, 4.0), range(12), SHAPE)[1]
    assert cut.lost_at == 5 and cut.frames == [0, 1, 2, 3, 4]
    stopped = track.track_shape(frame, range(12), SHAPE, progress=lambda n: n < 3)[1]
    assert stopped.frames == [0, 1, 2, 3] and stopped.lost_at is None


def test_to_gray():
    assert track.to_gray(np.full((2160, 3840, 4), 255, np.uint8)).shape == (540, 960)
    assert track.to_gray(np.full((9, 8, 3), 0.5, np.float32))[0, 0] == pytest.approx(0.5)


def test_smoothing_keeps_ends_and_straight_lines():
    a = Animated(tuple(Keyframe(i, (i * 2.0, 1.0)) for i in range(20)))
    s = track.smooth_keys(a, 3)
    assert np.allclose([k.value for k in s.keys], [k.value for k in a.keys])
    rough = Animated(tuple(Keyframe(i, i + (-1.0) ** i) for i in range(20)))
    v = np.array([k.value for k in track.smooth_keys(rough, 2).keys])
    assert v[0] == 1 and np.abs(np.diff(v[4:-4], 2)).max() < 0.2


def test_merge_keeps_keys_outside():
    old = Animated(tuple(Keyframe(i, float(i)) for i in (0, 10, 20, 30)))
    new = Animated((Keyframe(8, 1.0), Keyframe(20, 2.0)))
    assert [(k.frame, k.value) for k in track.merge_keys(old, new).keys] == [(0, 0.0), (8, 1.0), (20, 2.0), (30, 30.0)]
    assert track.merge_keys(5.0, new) is new


def test_reads_a_real_clip(tmp_path):
    """From an encoded file, through the clip's in point, to keys in clip frames."""
    import av

    from helpers import project_with
    from splicewell.media.reader import MediaSource

    path = tmp_path / "m.mp4"
    with av.open(str(path), "w") as c:
        v = c.add_stream("libx264", rate=24, options={"crf": "14", "preset": "veryfast"})
        v.width, v.height, v.pix_fmt = W, H, "yuv420p"
        for f in range(16):
            g = (np.clip(frame(f), 0, 1) * 255).astype(np.uint8)
            c.mux(v.encode(av.VideoFrame.from_ndarray(np.repeat(g[..., None], 3, -1), "rgb24")))
        c.mux(v.encode(None))
    p, tid = project_with([path], 10)
    tl = p.timeline(tid)
    clip = tl.video_tracks()[0].clips[0]
    get = track.clip_pictures(p, tl, clip, MediaSource())
    keys, t = track.track_shape(get, range(10), SHAPE)
    assert t.lost_at is None and (errors(keys, t) < (0.8, 0.015, 0.8)).all()
