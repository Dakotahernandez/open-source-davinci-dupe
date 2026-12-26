"""Draws a few short clips, records some made-up sound and puts them in a finished little edit.

    python scripts/make_sample_project.py demo
    python -m splicewell demo/demo.splicewell

Everything is made by the code below, so there is nothing to download and nobody to credit.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

W, H, FPS, RATE = 1280, 720, 24, 48000
SECONDS = 8
TAU = 2 * np.pi


# ---------------------------------------------------------------- pictures: t in seconds -> (H, W, 3) 0..1


def grid():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    return x / W, y / H


X, Y = grid()


def mix(a, b, t):
    return a + (b - a) * t


def smooth(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0, 1)
    return t * t * (3 - 2 * t)


def rgb(*c):
    return np.array(c, np.float32)


def hill(x, seed, rough=1.0):
    """A ridge line: a few sines that never line up."""
    r = np.random.default_rng(seed)
    out = np.zeros_like(x)
    for k in range(1, 6):
        out += np.sin(x * TAU * k * 0.7 + r.uniform(0, TAU)) * rough / (k * 1.6)
    return out


def sunrise(t):
    """The sun climbs behind three ridges that slide past at their own speeds."""
    p = t / SECONDS
    sun = (0.62 - 0.05 * p, 0.62 - 0.33 * p)
    sky = mix(rgb(0.99, 0.62, 0.36), rgb(0.16, 0.24, 0.45), np.clip(1.15 - Y * 1.6 - 0.15 * p, 0, 1)[..., None])
    d = np.hypot((X - sun[0]) * W / H, Y - sun[1])
    sky = sky + np.exp(-d * 5)[..., None] * rgb(0.5, 0.33, 0.12) * (0.6 + 0.6 * p)
    img = mix(sky, rgb(1.0, 0.93, 0.76), smooth(0.075, 0.07, d)[..., None])
    line = X[0]
    for i, (base, colour) in enumerate(((0.60, rgb(0.45, 0.33, 0.44)), (0.72, rgb(0.25, 0.22, 0.34)), (0.86, rgb(0.09, 0.11, 0.17)))):
        top = base - 0.055 * hill(line * (0.8 + 0.25 * i) + t * (0.008 + 0.018 * i), 7 + i)
        m = smooth(-0.0015, 0.0015, Y - top[None, :])[..., None]
        fog = np.clip(1 - (Y - top[None, :]) * 5, 0, 1)[..., None] * 0.18
        img = mix(img, colour + fog * rgb(0.9, 0.6, 0.45), m)
    return img


def harbour(t):
    """Out-of-focus lights over dark water."""
    r = np.random.default_rng(3)
    img = mix(rgb(0.03, 0.05, 0.10), rgb(0.07, 0.10, 0.19), (1 - Y)[..., None]).astype(np.float32)
    colours = (rgb(1.0, 0.65, 0.25), rgb(0.95, 0.35, 0.28), rgb(0.35, 0.75, 0.85), rgb(1.0, 0.88, 0.65))
    for _ in range(46):
        x0, y0, size = r.uniform(-0.05, 1.05), r.uniform(0.18, 0.56), r.uniform(0.012, 0.05)
        c, speed, phase = colours[r.integers(4)], r.uniform(-0.02, 0.02), r.uniform(0, TAU)
        glow = 0.60 + 0.25 * np.sin(phase + t * r.uniform(0.6, 2.0))
        for y, k, stretch in ((y0, 1.0, 1.0), (1.16 - y0 * 0.95, 0.35, 0.35)):  # the light, then its reflection
            x = x0 + speed * t + (0.006 * np.sin(y0 * 40 + t * 3) if k < 1 else 0)
            cx, cy, rad = int(x * W), int(y * H), int(size * H * (1 if k == 1 else 2.6)) + 3
            xs, ys = slice(max(cx - rad, 0), max(cx + rad, 0)), slice(max(cy - rad, 0), max(cy + rad, 0))
            if X[ys, xs].size == 0:
                continue
            d = np.hypot((X[ys, xs] - x) * W / H, (Y[ys, xs] - y) * stretch) / size
            disc = smooth(1.0, 0.86, d) * (0.7 + 0.3 * smooth(0.6, 1.0, d))
            img[ys, xs] += disc[..., None] * c * (glow * k)
    ripple = 0.5 + 0.5 * np.sin(Y * 260 + np.sin(X * 14 + t) * 3 + t * 4)
    img *= 1 - 0.35 * (smooth(0.585, 0.60, Y) * ripple)[..., None]
    return img


def waves(t):
    """Paper-cut waves, one behind the other, with a small boat."""
    img = mix(rgb(0.98, 0.90, 0.76), rgb(0.97, 0.75, 0.62), Y[..., None])
    colours = (rgb(0.55, 0.77, 0.77), rgb(0.27, 0.60, 0.65), rgb(0.13, 0.42, 0.52), rgb(0.06, 0.25, 0.36))
    for i, c in enumerate(colours):
        base, speed = 0.46 + 0.13 * i, (0.10 + 0.05 * i) * (1 if i % 2 else -1)
        top = base + 0.030 * np.sin(X * TAU * (2.4 - 0.3 * i) + t * TAU * speed * 2) + 0.012 * np.sin(X * TAU * 5 - t * 1.4 + i)
        if i == 2:  # the boat sits between the second and third wave
            bx = 0.22 + 0.055 * t
            by = 0.585 + 0.022 * np.sin(bx * TAU * 2 + t * 1.3)
            tilt = 0.08 * np.cos(t * 1.3)
            u, v = (X - bx) * W / H, Y - by
            u, v = u * np.cos(tilt) + v * np.sin(tilt), -u * np.sin(tilt) + v * np.cos(tilt)
            hull = (v > 0) & (v < 0.075) & (np.abs(u) < 0.13 - v * 0.7)
            sail = (v < -0.012) & (v > -0.25) & (u > 0.006) & (u < (v + 0.25) * 0.52)
            jib = (v < -0.012) & (v > -0.20) & (u < -0.006) & (-u < (v + 0.20) * 0.40)
            for shape, colour in ((hull, rgb(0.72, 0.27, 0.22)), (sail, rgb(0.99, 0.97, 0.92)), (jib, rgb(0.93, 0.66, 0.28))):
                img = np.where(shape[..., None], colour, img)
        m = smooth(-0.001, 0.001, Y - top)[..., None]
        shade = np.clip((Y - top) * 14, 0, 1)[..., None]  # a soft light edge along the top
        img = mix(img, mix(c + 0.12, c, shade), m)
    return img


def bloom(t):
    """Petals that open and turn."""
    x, y = (X - 0.5) * W / H, Y - 0.5
    r, a = np.hypot(x, y), np.arctan2(y, x)
    img = mix(rgb(0.13, 0.09, 0.20), rgb(0.05, 0.05, 0.10), np.clip(r * 1.4, 0, 1)[..., None])
    grow = 0.35 + 0.65 * (1 - np.cos(min(t / 5, 1) * np.pi)) / 2
    colours = (rgb(0.36, 0.20, 0.48), rgb(0.70, 0.26, 0.47), rgb(0.93, 0.45, 0.38), rgb(0.98, 0.76, 0.42))
    for i, c in enumerate(colours):
        n = 9 - i
        edge = (0.45 - 0.095 * i) * grow * (0.72 + 0.28 * np.abs(np.cos(n * (a + t * 0.16 * (-1) ** i + i) / 2)))
        light = 0.75 + 0.25 * np.clip(r / np.maximum(edge, 1e-3), 0, 1)
        img = mix(img, c * light[..., None], smooth(0.002, -0.002, r - edge)[..., None])
    return img


CLIPS = {"Sunrise ridge": sunrise, "Harbour lights": harbour, "Paper sea": waves, "Night bloom": bloom}


# ---------------------------------------------------------------- sound: seconds -> (n,) or (n, 2) samples


def noise(n, seed, low, high):
    """Noise between two frequencies."""
    f = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    hz = np.fft.rfftfreq(n, 1 / RATE)
    out = np.fft.irfft(f * ((hz > low) & (hz < high)) / np.sqrt(np.maximum(hz, 20)), n)
    return out / np.abs(out).max()


def ambience(name):
    n = SECONDS * RATE
    t = np.arange(n) / RATE
    if name == "Sunrise ridge":  # wind and a few birds
        out = 0.10 * noise(n, 1, 80, 700) * (0.6 + 0.4 * np.sin(t * 0.9))
        for i, at in enumerate((0.8, 1.05, 2.9, 3.1, 3.3, 5.6, 5.85)):
            u = np.clip((t - at) / 0.16, 0, 1)
            out += 0.07 * np.sin(TAU * (2600 + 300 * (i % 3)) * t + 9 * np.sin(u * np.pi)) * np.sin(u * np.pi)
    elif name == "Harbour lights":  # a low hum and a bell buoy
        out = 0.06 * noise(n, 2, 40, 260)
        for at in (1.0, 4.2, 7.0):
            u = np.maximum(t - at, 0)
            out += 0.10 * (t >= at) * np.exp(-u * 2.2) * (np.sin(TAU * 660 * u) + 0.5 * np.sin(TAU * 1583 * u))
    elif name == "Paper sea":
        out = 0.22 * noise(n, 3, 150, 3500) * (0.35 + 0.65 * (0.5 + 0.5 * np.sin(t * TAU / 3.6)) ** 2)
    else:
        out = 0.05 * np.sin(TAU * 110 * t) * (0.5 + 0.5 * np.sin(t * TAU / 4)) + 0.03 * noise(n, 4, 300, 1200)
    return np.stack([out, np.roll(out, 180)], 1) * 2.2


def music(seconds):
    """A slow four-chord loop: plucked notes over soft pads, 96 beats a minute."""
    n, beat = int(seconds * RATE), 60 / 96
    out = np.zeros((n + RATE * 3, 2))
    chords = ((57, 60, 64, 69), (53, 57, 60, 65), (48, 55, 60, 64), (55, 59, 62, 67))

    def add(note, at, length, level, pan, decay):
        k = int(length * RATE)
        t = np.arange(k) / RATE
        hz = 440 * 2 ** ((note - 69) / 12)
        env = np.minimum(t / 0.008, 1) * np.exp(-t * decay) * np.clip((length - t) / 0.2, 0, 1)
        s = sum(np.sin(TAU * hz * h * t) / h**1.8 for h in (1, 2, 3, 4)) * env * level
        i = int(at * RATE)
        end = min(i + k, len(out))
        out[i:end] += (s[: end - i, None] * [np.cos(pan * np.pi / 2), np.sin(pan * np.pi / 2)])

    for bar in range(int(seconds / (4 * beat)) + 1):
        at, chord = bar * 4 * beat, chords[bar % 4]
        if at >= seconds:
            break
        for i, note in enumerate(chord):
            add(note - 12, at, 4 * beat + 0.4, 0.045, 0.25 + 0.17 * i, 0.25)
        for step, i in enumerate((0, 2, 1, 3, 2, 1, 3, 2)):
            add(chord[i] + 12, at + step * beat / 2, 1.2, 0.09, 0.3 + 0.4 * (step % 2), 3.2)
        add(chord[0] - 24, at, 2.0, 0.13, 0.5, 1.4)
    out = out[:n]
    out[-RATE:] *= np.linspace(1, 0, RATE)[:, None]
    return out / np.abs(out).max() * 0.75


# ---------------------------------------------------------------- files


def write_clip(folder, name):
    import av

    path = Path(folder) / f"{name}.mp4"
    sound = ambience(name).astype(np.float32)
    grain = np.random.default_rng(0).normal(0, 0.006, (H + 64, W + 64, 1)).astype(np.float32)
    with av.open(str(path), "w", options={"movflags": "+faststart"}) as c:
        v = c.add_stream("libx264", rate=FPS, options={"crf": "17", "preset": "veryfast"})
        v.width, v.height, v.pix_fmt = W, H, "yuv420p"
        v.codec_context.gop_size = FPS
        v.codec_context.color_primaries = v.codec_context.color_trc = v.codec_context.colorspace = 1
        v.codec_context.color_range = 1
        a = c.add_stream("aac", rate=RATE)
        a.layout = "stereo"
        a.codec_context.bit_rate = 192_000
        for i in range(SECONDS * FPS):
            dx, dy = i * 37 % 64, i * 23 % 64
            img = CLIPS[name](i / FPS) + grain[dy : dy + H, dx : dx + W]  # a little grain hides banding
            f = av.VideoFrame.from_ndarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), "rgb24")
            c.mux(v.encode(f.reformat(format="yuv420p", dst_colorspace="ITU709")))
        c.mux(v.encode(None))
        for k in range(0, len(sound), 1024):
            f = av.AudioFrame.from_ndarray(np.ascontiguousarray(sound[k : k + 1024].T), "fltp", "stereo")
            f.sample_rate, f.pts, f.time_base = RATE, k, Fraction(1, RATE)
            c.mux(a.encode(f))
        c.mux(a.encode(None))
    return path


def write_music(folder, seconds):
    import wave

    path = Path(folder) / "Slow tide (music).wav"
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((np.clip(music(seconds), -1, 1) * 32767).astype("<i2").tobytes())
    return path


# ---------------------------------------------------------------- the edit


def build(paths, music_path):
    """Four shots with a dissolve, a title, a warm grade, fades and mixed sound."""
    from splicewell.effects import registry
    from splicewell.media.probe import probe
    from splicewell.model import (
        Animated,
        Clip,
        ClipAudio,
        EffectInstance,
        Grade,
        GradeNode,
        Keyframe,
        Marker,
        Track,
        Transform,
        Transition,
        new_id,
        new_project,
        replace_track,
    )

    def fx(kind, **params):
        """The effect when this version has it, with only the params it knows."""
        d = registry.get(kind)
        return EffectInstance(kind, {k: v for k, v in params.items() if d.param(k)}) if d else None

    items = [probe(p) for p in paths]
    song = probe(music_path)
    p = new_project("Splicewell demo", width=W, height=H, fps=Fraction(FPS))
    p = replace(p, media=(*items, song))
    tl = replace(p.timelines[0], name="Demo edit")
    v1, v2 = tl.video_tracks()[:2]
    a1, a2 = tl.audio_tracks()[:2]

    # Shot: which clip, first second used, length in frames.
    shots = ((0, 1.0, 108), (2, 1.5, 96), (1, 1.0, 84), (3, 0.5, 120))
    pictures, sounds, at = [], [], 0
    for n, (i, first, length) in enumerate(shots):
        item, link = items[i], new_id()
        clip = Clip(new_id(), "media", item.name, at, length, media_id=item.id, source_in=Fraction(first), link_id=link)
        sound = replace(clip, id=new_id(), audio=ClipAudio(gain_db=-3.0, fade_in=12, fade_out=12))
        if n == 0:
            clip = replace(clip, fade_in=24)
            grade = fx("color.primaries", temperature=0.12, contrast=1.08, saturation=1.12) or fx("color.exposure", stops=0.15)
            clip = replace(clip, grade=Grade((GradeNode(label="Warmer", effects=(grade,)),)))
        if n == 2:  # a slow push in
            grow = Animated((Keyframe(0, 1.0, "bezier"), Keyframe(length - 1, 1.12)))
            clip = replace(clip, transform=Transform(scale_x=grow, scale_y=grow))
        if n == 3:
            clip = replace(clip, fade_out=30)
        pictures.append(clip)
        sounds.append(sound)
        at += length
    cut = pictures[1].start
    dissolve = Transition(new_id(), "transition.dissolve", pictures[0].id, pictures[1].id, cut - 12, 24)
    v1 = replace(v1, clips=tuple(pictures), transitions=(dissolve,))

    titles = []
    for kind, words, start, length in TITLES:
        d = registry.get(kind)
        if d is None:
            continue
        text = {q.id: words[k] for k, q in enumerate(q for q in d.params if q.kind == "text") if k < len(words)}
        titles.append(Clip(new_id(), "title", words[0], start, length, generator=EffectInstance(kind, text), fade_in=12, fade_out=12))
    v2 = replace(v2, clips=tuple(titles))

    a1 = replace(a1, name="Location sound", clips=tuple(sounds))
    # The music dips while the bell rings in the third shot.
    low, bell = -13.0, pictures[2].start
    level = Animated((Keyframe(0, -7.0), Keyframe(bell - 12, -7.0), Keyframe(bell, low), Keyframe(bell + 60, low), Keyframe(bell + 84, -7.0)))
    a2 = replace(a2, name="Music", clips=(
        Clip(new_id(), "media", song.name, 0, at, media_id=song.id, audio=ClipAudio(gain_db=level, fade_out=36)),))
    for t in (v1, v2, a1, a2):
        assert isinstance(t, Track)
        tl = replace_track(tl, t)
    tl = replace(tl, markers=(Marker(bell, "Bell", "The music dips here so that the bell can be heard"),))
    return p.with_timeline(tl)


TITLES = (
    ("title.text", ("A day by the water",), 30, 66),
    ("title.lower_third", ("Paper sea", "Made entirely in code"), 120, 60),
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", nargs="?", type=Path, default=Path("demo"))
    ap.add_argument("--keep", action="store_true", help="use the clips already in the folder")
    folder = ap.parse_args().folder.expanduser().resolve()
    media = folder / "media"
    media.mkdir(parents=True, exist_ok=True)
    print(f"Drawing {len(CLIPS)} clips. This takes a minute or so.", flush=True)
    paths = [media / f"{n}.mp4" for n in CLIPS]
    if not (ap.parse_args().keep and all(p.is_file() for p in paths)):
        with ProcessPoolExecutor(max_workers=4) as pool:
            for p in pool.map(write_clip, [str(media)] * len(CLIPS), CLIPS):
                print(f"  {p.name}", flush=True)
    song = write_music(media, 17)
    print(f"  {song.name}")
    from splicewell.projectio import store

    out = folder / "demo.splicewell"
    store.save(build(paths, song), out)
    print(f"Done. Open it with:\n  python -m splicewell \"{out}\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())
