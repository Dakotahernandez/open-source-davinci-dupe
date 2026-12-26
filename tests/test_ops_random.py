"""Random edits by the thousand, against rules that must always hold."""

import random
import uuid
from dataclasses import replace
from fractions import Fraction

import pytest

from splicewell.model import Animated, Clip, Keyframe, Marker, new_id, ops, replace_track, source_time
from splicewell.model.ops_core import move_automation
from splicewell.model.types import new_timeline

FPS = Fraction(24)
MEDIA = {f"m{i}": Fraction(200 + 37 * i, 24) for i in range(6)}
PROJECT_SOURCES = dict(MEDIA, still=Fraction(0))


def random_timeline(r: random.Random, n: int = 8):
    tl = new_timeline(video=3, audio=3)
    pos = 0
    for _ in range(n):
        pos += r.choice((0, 0, 0, r.randint(1, 30)))
        m = r.choice(list(MEDIA))
        size = int(MEDIA[m] * 24)
        d = r.randint(2, 80)
        s = r.randint(0, size - d)
        link = new_id()
        lead = r.choice((0, 0, r.randint(0, 5)))
        v = Clip(new_id(), "media", m, pos, d, media_id=m, source_in=Fraction(s, 24), link_id=link)
        tl = ops.overwrite(tl, {tl.video_tracks()[0].id: [v]}, pos)
        lead = min(lead, s, pos)
        a = Clip(new_id(), "media", m, pos - lead, d + lead, media_id=m, source_in=Fraction(s - lead, 24), link_id="")
        tl = ops.overwrite(tl, {tl.audio_tracks()[0].id: [a]}, pos - lead)
        if tl.find_clip(v.id) and tl.find_clip(a.id):
            tl = ops.link(tl, [v.id, a.id])
        if r.random() < 0.3:
            x = Clip(new_id(), "title", "t", 0, r.randint(1, 40))
            tl = ops.overwrite(tl, {r.choice(tl.tracks[1:3]).id: [x]}, r.randint(0, pos + d))
        pos += d
    if r.random() < 0.5:
        bed = Clip(new_id(), "media", "m5", 0, 300, media_id="m5")
        tl = ops.overwrite(tl, {tl.audio_tracks()[2].id: [bed]}, 0)
    marks = tuple(Marker(f, duration=r.choice((0, 9))) for f in sorted(r.randrange(pos + 1) for _ in range(4)))
    return replace(tl, markers=marks, in_point=r.choice((None, 5)), out_point=r.choice((None, pos // 2 + 6)))


def in_step(tl) -> bool:
    """Linked clips show the same source time at every frame they share."""
    groups: dict[str, list] = {}
    for t in tl.tracks:
        for c in t.clips:
            if c.link_id:
                groups.setdefault(c.link_id, []).append(c)
    for g in groups.values():
        for c in g[1:]:
            a, b = g[0], c
            f0, f1 = max(a.start, b.start), min(a.end, b.end) - 1
            for f in {f0, f1} if f1 >= f0 else {f0}:
                if abs(source_time(a, f - a.start, FPS) - source_time(b, f - b.start, FPS)) > Fraction(1, 10**4):
                    return False
    return True


def in_media(tl) -> bool:
    for t in tl.tracks:
        for c in t.clips:
            if c.kind == "media" and c.media_id in MEDIA and c.speed != 0 and c.duration > 1:
                lo, hi = ops.source_range(c, FPS)
                if lo < -Fraction(1, 200) * 4 or hi > MEDIA[c.media_id] + Fraction(4, 200):
                    return False
    return True


def random_edit(r: random.Random, tl):
    clips = [c for t in tl.tracks for c in t.clips]
    if not clips:
        return "none", tl
    c = r.choice(clips)
    d = r.choice((r.randint(-12, 12), r.randint(-200, 200)))
    end = tl.duration + 10
    f = r.choice((r.randrange(end), c.start, c.end))
    g = f + r.randint(1, 60)
    tracks = [t for t in tl.tracks if t.kind == "video"]
    src = PROJECT_SOURCES
    kind = r.randrange(24)
    pair = {tracks[0].id: [Clip(new_id(), "media", "m0", 0, 20, media_id="m0", link_id="q")],
            tl.audio_tracks()[0].id: [Clip(new_id(), "media", "m0", 0, 20, media_id="m0", link_id="q")]}
    after = next((n for t in tl.tracks for n in t.clips if n.start == c.end and any(k is c for k in t.clips)), None)
    trans = [x.id for t in tl.tracks for x in t.transitions]
    both = [c.id] + [x.id for x in clips if x.link_id and x.link_id == c.link_id]
    return (
        lambda: ("trim in", ops.trim(tl, c.id, "in", d, source_len=src)),
        lambda: ("trim out", ops.trim(tl, c.id, "out", d, source_len=src)),
        lambda: ("ripple in", ops.trim(tl, c.id, "in", d, ripple=True, source_len=src)),
        lambda: ("ripple out", ops.trim(tl, c.id, "out", d, ripple=True, source_len=src)),
        lambda: ("roll", ops.roll(tl, c.id, after.id if after else "", d, source_len=src)),
        lambda: ("slip", ops.slip(tl, c.id, d, source_len=src)),
        lambda: ("slide", ops.slide(tl, c.id, d, source_len=src)),
        lambda: ("split", ops.split(tl, f)),
        lambda: ("split one", ops.split(tl, r.randrange(c.start, c.end), [c.id])),
        lambda: ("move", ops.move_clips(tl, [c.id], d, r.choice((0, 0, 1, -1)))),
        lambda: ("insert move", ops.move_clips(tl, [c.id], d, r.choice((0, 0, 1)), mode="insert")),
        lambda: ("move many", ops.move_clips(tl, [x.id for x in clips if r.random() < 0.3], d)),
        lambda: ("delete", ops.delete(tl, both if r.random() < 0.5 else [c.id])),
        lambda: ("ripple delete", ops.delete(tl, both, ripple=True)),
        lambda: ("ripple delete many", ops.delete(tl, [x.id for x in clips if r.random() < 0.15], ripple=True, linked=True)),
        lambda: ("insert", ops.insert(tl, pair, f)),
        lambda: ("overwrite", ops.overwrite(tl, pair, f)),
        lambda: ("lift", ops.lift(tl, f, g)),
        lambda: ("extract", ops.extract(tl, f, g)),
        lambda: ("close gap", ops.close_gap(tl, r.choice(tl.tracks).id, f)),
        lambda: ("transition", ops.add_transition(tl, c.id, after.id if after else "", "t", r.randint(1, 40), r.choice(("start", "center", "end")))),
        lambda: ("transition length", ops.set_transition_duration(tl, r.choice(trans), r.randint(1, 50)) if trans else tl),
        lambda: ("speed", ops.set_speed(tl, c.id, r.choice((1.0, 2.0, 0.5, -1.0, -2.0)), ripple=r.random() < 0.7)),
        lambda: ("duplicate", ops.duplicate(tl, both, f)),
    )[kind]()


def run(seed: int, steps: int, patch) -> None:
    r = random.Random(seed)
    ids = random.Random(seed)
    patch.setattr(uuid, "uuid4", lambda: uuid.UUID(int=ids.getrandbits(128)))  # the same edits every time
    tl = random_timeline(r)
    assert ops.validate(tl) == [] and in_step(tl) and in_media(tl), seed
    if r.random() < 0.3:
        tl = ops.set_track(tl, tl.tracks[r.choice((1, 2, 5))].id, locked=True)
    for i in range(steps):
        name, new = random_edit(r, tl)
        assert ops.validate(new) == [], (seed, i, name, ops.validate(new))
        for a, b in zip([t for t in tl.tracks if t.locked], [t for t in new.tracks if t.locked], strict=True):
            assert a.clips is b.clips and a.transitions is b.transitions, (seed, i, name)
        assert in_step(new), (seed, i, name)
        assert in_media(new), (seed, i, name)
        tl = new
        if tl.duration > 4000:
            break


@pytest.mark.parametrize("block", range(4))
def test_random_edits(block, monkeypatch):
    for seed in range(block * 10, block * 10 + 10):
        run(seed, 30, monkeypatch)


def test_seeds_that_once_failed(monkeypatch):
    for seed in (6148, 1549, 2031, 2283, 1613):
        run(seed, 60, monkeypatch)


@pytest.mark.slow
@pytest.mark.parametrize("block", range(6))
def test_random_edits_long(block, monkeypatch):
    for seed in range(1000 + block * 100, 1100 + block * 100):
        run(seed, 60, monkeypatch)


# ---------------------------------------------------------------- compared with a frame by frame model


def content(tl):
    """What each track plays at each frame, as {track id: {frame: (media, source frame)}}."""
    return {t.id: {f: (c.name, c.kind, c.source_in * 24 + f - c.start) for c in t.clips for f in range(c.start, c.end)} for t in tl.tracks}


def test_edits_match_a_frame_model():
    for seed in range(60):
        r = random.Random(seed)
        tl = random_timeline(r, 6)
        was = content(tl)
        f = r.randrange(tl.duration)
        g = f + r.randint(1, 90)
        assert content(ops.split(tl, f)) == was
        now = content(ops.lift(tl, f, g))
        assert now == {t: {k: v for k, v in m.items() if not f <= k < g} for t, m in was.items()}
        now = content(ops.extract(tl, f, g))
        assert now == {t: {k if k < f else k - (g - f): v for k, v in m.items() if not f <= k < g} for t, m in was.items()}
        new = Clip("new", "media", "new", 0, 17, media_id="m1", source_in=Fraction(3, 24))
        v1 = tl.tracks[0].id
        put = {k: ("new", "media", 3 + k - f) for k in range(f, f + 17)}
        now = content(ops.overwrite(tl, {v1: [new]}, f))
        assert now == {t: {**m, **put} if t == v1 else m for t, m in was.items()}
        now = content(ops.insert(tl, {v1: [new]}, f))
        moved = {t: {k if k < f else k + 17: v for k, v in m.items()} for t, m in was.items()}
        assert now == {t: {**m, **put} if t == v1 else m for t, m in moved.items()}


def test_keyframes_stay_with_their_pictures():
    ramp = Animated((Keyframe(0, 0.0, "bezier"), Keyframe(30, 1.0), Keyframe(60, 0.25)))
    for seed in range(40):
        r = random.Random(seed)
        c = Clip("k", "media", "m0", 50, 60, media_id="m0", source_in=Fraction(40, 24), opacity=ramp)
        tl = new_timeline()
        tl = replace_track(tl, replace(tl.tracks[0], clips=(c,)))
        want = {source_time(c, f, FPS): ramp and ops.evaluate(ramp, f) for f in range(60)}
        for _ in range(6):
            cs = tl.tracks[0].clips
            p, d = r.choice(cs), r.randint(1, 5)
            tl = r.choice((
                ops.trim(tl, p.id, "in", d, ripple=r.random() < 0.5),
                ops.trim(tl, p.id, "out", -d, ripple=True),
                ops.split(tl, r.randrange(p.start, p.end)),
                ops.move_clips(tl, [p.id], r.randint(-9, 9)),
            ))
        for p in tl.tracks[0].clips:
            for f in range(p.duration):
                assert abs(ops.evaluate(p.opacity, f) - want[source_time(p, f, FPS)]) < 1e-9


def test_track_automation_rides_with_ripples():
    curve = Animated((Keyframe(0, 0.0, "bezier"), Keyframe(100, -10.0, "bezier"), Keyframe(180, 4.0), Keyframe(200, 0.0)))
    for r0, r1 in ((20, 60), (90, 130), (110, 190), (0, 50)):
        moved = move_automation(curve, r0, r1, r0 - r1)
        for f in range(0, 220):
            if not r0 <= f < r1:
                g = f if f < r0 else f - (r1 - r0)
                assert abs(ops.evaluate(moved, g) - ops.evaluate(curve, f)) < 1e-6, (r0, r1, f)
        opened = move_automation(curve, r0, r0, 25)
        for f in range(0, 220):
            assert abs(ops.evaluate(opened, f if f < r0 else f + 25) - ops.evaluate(curve, f)) < 1e-6


def wild_timeline(r: random.Random):
    """Odd rates, ramps, reversed clips, stills, holds, fades and transitions together."""
    fps = r.choice((Fraction(24000, 1001), Fraction(30000, 1001), Fraction(25), Fraction(60)))
    tl = replace(random_timeline(r, 6), fps=fps)
    for t in tl.tracks:
        for c in t.clips:
            speed = r.choice((1.0, 1.0, 1.7, -0.6, 0.0, Animated((Keyframe(0, 1.0, "bezier"), Keyframe(20, 2.5), Keyframe(40, -1.0)))))
            still = r.random() < 0.15
            tl = replace_track(tl, replace(tl.track(t.id), clips=tuple(replace(
                x, speed=speed, media_id="still" if still else x.media_id, source_in=Fraction(r.randint(0, 90), 24), link_id=r.choice((x.link_id, "")),
                opacity=r.choice((1.0, Animated((Keyframe(3, 0.0), Keyframe(9, 1.0))))),
            ) if x.id == c.id else x for x in tl.track(t.id).clips)))
    return tl


def wild_edit(r: random.Random, tl):
    clips = [c for t in tl.tracks for c in t.clips]
    if r.random() < 0.5 or len(clips) < 2:
        return random_edit(r, tl)
    c, e = r.choice(clips), r.choice(clips)
    f = r.randrange(tl.duration + 5)
    some = [x.id for x in clips if r.random() < 0.3]
    linked = r.random() < 0.5
    ramp = Animated((Keyframe(0, r.uniform(0.2, 3)), Keyframe(r.randint(5, 60), r.uniform(-2, 3))))
    return (
        lambda: ("swap", ops.swap_clips(tl, c.id, e.id, linked)),
        lambda: ("nudge", ops.nudge(tl, some, r.randint(-20, 20), linked)),
        lambda: ("join", ops.join_through_edits(tl, r.choice((None, some)))),
        lambda: ("close all", ops.close_all_gaps(tl, r.choice((None, r.choice(tl.tracks).id)))),
        lambda: ("paste", ops.paste(tl, ops.copy_clips(tl, some), f, r.randint(-1, 2), r.choice(("insert", "overwrite")))),
        lambda: ("ramp", ops.set_speed(tl, c.id, ramp, ripple=linked)),
        lambda: ("speed", ops.set_speed(tl, c.id, r.choice((0.0, 0.33, -1.25, 8.0)), linked, r.random() < 0.7)),
        lambda: ("freeze", ops.freeze_frame(tl, c.id, r.randrange(c.start, c.end), r.choice((None, 1, 30)), linked)),
        lambda: ("insert many", ops.move_clips(tl, some, r.randint(-90, 90), r.randint(-1, 1), linked, "insert")),
        lambda: ("cuts", ops.add_transitions_at_cuts(tl, some, "t", r.randint(1, 30))),
        lambda: ("sync lock", ops.set_track(tl, r.choice(tl.tracks).id, sync_lock=linked)),
        lambda: ("track", r.choice((ops.add_track(tl, "video", 0), ops.move_track(tl, tl.tracks[0].id, 1), ops.remove_track(tl, tl.tracks[-1].id) if len(tl.audio_tracks()) > 1 else tl))),
        lambda: ("attributes", ops.paste_attributes(tl, ops.copy_clips(tl, [c.id]), some, ops.ATTRIBUTES)),
        lambda: ("resync", ops.resync(tl, c.id, r.choice(("move", "slip")))),
    )[r.randrange(14)]()


def run_wild(seed: int, steps: int, patch) -> None:
    from splicewell.model import Project

    r, ids = random.Random(seed), random.Random(seed)
    patch.setattr(uuid, "uuid4", lambda: uuid.UUID(int=ids.getrandbits(128)))
    tl = wild_timeline(r)
    for i in range(steps):
        name, new = wild_edit(r, tl)
        assert ops.validate(new) == [], (seed, i, name, ops.validate(new))
        assert new == tl or new is not tl
        tl = new
        if i % 10 == 9:
            some = [c.id for t in tl.tracks for c in t.clips if r.random() < 0.3]
            p = Project(timelines=(tl,))
            q = ops.make_compound(p, tl.id, some)
            if q is not p:
                assert ops.validate(q.timelines[0]) == [] == ops.validate(q.timelines[1]), (seed, i)
                box = next(c for t in q.timelines[0].tracks for c in t.clips if c.timeline_id == q.timelines[1].id)
                back = ops.decompose(q, tl.id, box.id).timelines[0]
                assert ops.validate(back) == [], (seed, i, ops.validate(back))
        if tl.duration > 4000 or sum(len(t.clips) for t in tl.tracks) > 150:
            break


def test_wild_edits(monkeypatch):
    for seed in range(25):
        run_wild(seed, 25, monkeypatch)


@pytest.mark.slow
@pytest.mark.parametrize("block", range(6))
def test_wild_edits_long(block, monkeypatch):
    for seed in range(100 + block * 100, 200 + block * 100):
        run_wild(seed, 60, monkeypatch)
