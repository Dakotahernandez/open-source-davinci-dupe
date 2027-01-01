"""How long one frame takes on this computer, stage by stage.

    python tools/bench_render.py                 the best graphics card, then the processor
    python tools/bench_render.py --adapter gpu --sizes 1080p 4k --frames 60
    python tools/bench_render.py --list          the graphics adapters found here
    python tools/bench_render.py --media clip.mp4 --media other.mov

Without --media it draws moving test pictures in memory, so decoding is not measured. The stage
times come from a separate slow run that waits for the graphics card after every stage, so they add up to more
than the "frame" time, which is what counts.
"""

from __future__ import annotations

import argparse
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from splicewell.effects import registry  # noqa: E402
from splicewell.engine.plan import (  # noqa: E402
    FramePlan,
    FxPlan,
    LayerPlan,
    NodePlan,
    TransformPlan,
    TransitionPlan,
)
from splicewell.engine.select import list_adapters, make_renderer  # noqa: E402
from splicewell.model.types import GRADE_INPUT  # noqa: E402

SIZES = {"720p": (1280, 720), "1080p": (1920, 1080), "1440p": (2560, 1440), "4k": (3840, 2160)}


class Drawn:
    """Eight pictures for each file name, made once, so that every frame is a new upload."""

    def __init__(self, w: int, h: int):
        x, y = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
        base = np.stack([x, y, 0.5 + 0.5 * np.sin(x * 40) * np.cos(y * 30), np.ones_like(x)], -1)
        base = (base * 255).astype(np.uint8)
        self.pics = {}
        for n, name in enumerate(("a", "b", "c")):
            self.pics[name] = [np.roll(base, (n * 90 + i * 8, i * 16), (0, 1)) for i in range(8)]

    def picture_u8(self, path, kind, t, max_size=None):
        return self.pics[path][int(t * 24 + Fraction(1, 100)) % 8]

    def picture(self, path, kind, t, max_size=None):
        return self.picture_u8(path, kind, t, max_size).astype(np.float32) / 255


def fx(type_id: str, **params) -> FxPlan | None:
    d = registry.get(type_id)
    return FxPlan(type_id, d.defaults() | {k: v for k, v in params.items() if d.param(k)}) if d else None


def some(*effects) -> tuple[FxPlan, ...]:
    return tuple(e for e in effects if e)


def layer(path, native, frame, **kw) -> LayerPlan:
    return LayerPlan("c", "media", path=path, media_kind="video", native=native, time=Fraction(frame, 24), source_fps=Fraction(24),
                     opaque=True, frame=frame, duration=1000, **kw)


def scenes(paths, natives, w: int, h: int):
    """name -> plan(frame), from the simplest to a heavy one."""
    grade = (NodePlan("1", some(fx("color.primaries", contrast=1.2, saturation=1.1), fx("color.exposure", stops=0.3)), (), False, (GRADE_INPUT,), "serial", 1.0),
             NodePlan("2", some(fx("color.curves"), fx("color.exposure", stops=-0.2)), some(fx("matte.shape")), False, ("1",), "serial", 0.9))
    corner = TransformPlan(x=w * 0.3, y=h * 0.3, scale_x=0.3, scale_y=0.3, rotation=4)
    a, b, c = paths
    na, nb, nc = natives
    plan = lambda f, *items: FramePlan(w, h, Fraction(24), f, items)  # noqa: E731
    return {
        "one clip": lambda f: plan(f, layer(a, na, f)),
        "one graded clip": lambda f: plan(f, layer(a, na, f, grade=grade)),
        "typical: graded clip, blurred clip in the corner, title": lambda f: plan(
            f, layer(a, na, f, grade=grade), layer(b, nb, f, transform=corner, effects=some(fx("blur.gaussian", radius=8, amount=8))),
            LayerPlan("t", "generator", generator=fx("title.text") or fx("generator.solid"), frame=f, duration=1000,
                      transform=TransformPlan(crop=(0.1, 0.1, 0.8, 0.05)))),
        "heavy: dissolve of two graded clips, two corners, adjustment": lambda f: plan(
            f, TransitionPlan("transition.dissolve", {}, 0.5, layer(a, na, f, grade=grade), layer(b, nb, f, grade=grade)),
            layer(c, nc, f, transform=corner, blend="screen"), layer(b, nb, f, transform=TransformPlan(x=-w * 0.3, scale_x=0.25, scale_y=0.25)),
            LayerPlan("adj", "adjustment", effects=some(fx("blur.gaussian", radius=4, amount=4), fx("color.exposure", stops=0.1)), frame=f, duration=1000)),
    }


def measure(r, make, w: int, h: int, frames: int, flight: int) -> tuple[float, float, dict[str, float]]:
    """(ms for a frame on its own, ms for each frame with several in flight, ms by stage)."""
    for f in range(2):
        r.render_u8(make(f), w, h)
    t = time.perf_counter()
    for f in range(frames):
        r.render_u8(make(f), w, h)
    alone = (time.perf_counter() - t) / frames
    waiting = []
    t = time.perf_counter()
    for f in range(frames):
        waiting.append(r.begin(make(f), w, h))
        if len(waiting) >= flight:
            waiting.pop(0).result()
    for p in waiting:
        p.result()
    stream = (time.perf_counter() - t) / frames
    stages: dict[str, float] = {}
    if hasattr(r, "timings"):
        r.timings = {}
        n = min(frames, 8)
        for f in range(n):
            r.render_u8(make(f), w, h)
        stages, r.timings = {k: v / n * 1000 for k, v in r.timings.items()}, None
    return alone * 1000, stream * 1000, stages


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", action="append", help='"gpu", "cpu" or an id from --list; may be given more than once')
    ap.add_argument("--sizes", nargs="+", choices=list(SIZES), default=["1080p", "4k"])
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--flight", type=int, default=3, help="frames in flight for the streaming figure")
    ap.add_argument("--media", action="append", default=[], help="use real files, up to three")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for x in list_adapters():
            print(f"{x['id']:28} {x['name']} ({x['backend']}, {x['type']})")
        return
    for adapter in a.adapter or ["gpu", "cpu"]:
        for size in a.sizes:
            w, h = SIZES[size]
            if a.media:
                from splicewell.media.probe import probe
                from splicewell.media.reader import MediaSource

                items = [probe(p) for p in (a.media * 3)[:3]]
                source, paths, natives = MediaSource(), [i.path for i in items], [(i.video.width, i.video.height) for i in items]
            else:
                source, paths, natives = Drawn(w, h), ("a", "b", "c"), [(w, h)] * 3
            r = make_renderer(source, adapter)
            print(f"\n{size} on {r.name}")
            for name, make in scenes(paths, natives, w, h).items():
                frames = a.frames if r.name != "CPU" else max(2, a.frames // 10)
                alone, stream, stages = measure(r, make, w, h, frames, a.flight)
                print(f"  {name}\n    frame {alone:8.1f} ms ({1000 / alone:5.1f} fps)    streaming {stream:8.1f} ms ({1000 / stream:5.1f} fps)")
                if stages:
                    print("    " + "   ".join(f"{k} {v:.1f}" for k, v in stages.items()))
            stats = getattr(r, "stats", {})
            if stats.get("cpu_effects") or stats.get("cpu_frames"):
                print(f"  on the processor: {stats['cpu_effects']} effects, {stats['cpu_frames']} whole frames")
            r.close()
            if a.media:
                source.close()


if __name__ == "__main__":
    main()
