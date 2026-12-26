import numpy as np
import pytest

from splicewell.color import bake, cdl, lut, match, ops
from splicewell.effects import registry
from splicewell.effects.color_primaries import PRIMARY_DEFAULTS, apply_primaries
from splicewell.model.types import EffectInstance, Grade, GradeNode


def scene(seed=0, n=120):
    """Smooth blobs of believable colours over a wide range of light."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:n, : n * 2] / n
    base = np.array([0.45, 0.43, 0.40])
    img = np.ones((n, n * 2, 3)) * base * (0.25 + 0.75 * x[..., None])
    for _ in range(14):
        c = rng.uniform(0.15, 0.85) + rng.uniform(-0.12, 0.12, 3)
        img += (c - img) * np.exp(-((x - rng.uniform(0, 2)) ** 2 + (y - rng.random()) ** 2) / rng.uniform(0.01, 0.08))[..., None]
    return np.clip(img, 0.02, 0.97).astype(np.float32)


def test_match_finds_a_known_grade():
    img = scene()
    want = apply_primaries(img, PRIMARY_DEFAULTS | {"lift": (0.04, 0, -0.02, 0.02), "gamma": (1.1, 1.0, 0.95, 1.1), "gain": (1.05, 1, 0.85, 0.95), "saturation": 1.25})
    p = match.match(img, want)
    got = apply_primaries(img, PRIMARY_DEFAULTS | p)
    assert np.abs(got - want).mean() < 0.012 and np.abs(img - want).mean() > 0.05
    assert set(p) <= set(PRIMARY_DEFAULTS)


def test_match_other_content_moves_the_statistics():
    a, b = scene(1), apply_primaries(scene(2), PRIMARY_DEFAULTS | {"temperature": 35.0, "gain": (1, 1, 1, 0.75)})
    out = apply_primaries(a, PRIMARY_DEFAULTS | match.match(a, b))
    far = np.abs(match.oklab(a).mean((0, 1)) - match.oklab(b).mean((0, 1)))
    near = np.abs(match.oklab(out).mean((0, 1)) - match.oklab(b).mean((0, 1)))
    assert (near < 0.012).all() and far.max() > 0.04


@pytest.mark.parametrize("cast", [35.0, -45.0])
def test_auto_balance_takes_out_a_cast(cast):
    y, x = np.mgrid[:80, :160] / 80
    img = np.repeat((0.1 + 0.4 * x)[..., None], 3, -1)  # a grey world with two coloured things in it
    img[10:30, 20:50], img[50:75, 90:130] = (0.7, 0.2, 0.15), (0.15, 0.3, 0.6)
    lit = apply_primaries(img.astype(np.float32), PRIMARY_DEFAULTS | {"temperature": cast, "tint": 8.0})
    fixed = apply_primaries(lit, PRIMARY_DEFAULTS | match.auto_balance(lit))
    assert np.ptp(lit[40, 60]) > 0.05 and np.ptp(fixed[40, 60]) < 0.012


def test_auto_levels_and_dull_input():
    img = scene() * 0.4 + 0.2
    p = match.auto_levels(img)
    y = ops.luma(apply_primaries(img, PRIMARY_DEFAULTS | p))
    assert np.quantile(y, 0.002) == pytest.approx(0.02, abs=0.004) and np.quantile(y, 0.998) == pytest.approx(0.95, abs=0.004)
    for flat in (np.zeros((9, 9, 4), np.uint8), np.full((9, 9, 3), 0.5, np.float32), np.ones((1, 1, 3), np.uint8)):
        assert match.auto_levels(flat) == {} and match.auto_balance(flat) == {} and isinstance(match.match(flat, flat), dict)


def test_bake_grade_equals_the_grade(tmp_path):
    prim = {"lift": (0.02, 0, 0, 0.02), "saturation": 1.2, "contrast": 1.15}
    grade = Grade((
        GradeNode("a", effects=(EffectInstance("color.primaries", prim),)),
        GradeNode("b", label="Sky", effects=(EffectInstance("color.exposure", {"stops": 1.0}),), matte=(EffectInstance("matte.shape"),)),
        GradeNode("c", effects=(EffectInstance("color.curves", {"master": ((0, 0), (0.5, 0.58), (1, 1))}), EffectInstance("color.false_color"))),
    ))
    table, left = bake.bake_grade(grade, size=33, title="Look")
    assert left == ["Sky: Shape"]
    lut.write_cube(table, tmp_path / "look.cube")
    x = scene(4)
    want = np.ones((*x.shape[:2], 4), np.float32)
    want[..., :3] = apply_primaries(x, PRIMARY_DEFAULTS | prim)
    d = registry.get("color.curves")
    want = d.cpu(want, d.defaults() | {"master": ((0, 0), (0.5, 0.58), (1, 1))}, None)[..., :3]
    got = lut.read(tmp_path / "look.cube").apply(x)
    assert np.abs(got - want).mean() < 1 / 255 and np.abs(got - want).max() < 4 / 255
    empty, none = bake.bake_grade(Grade())
    assert np.allclose(empty.apply(x), x, atol=1e-5) and none == []


def test_cdl_files(tmp_path):
    a = cdl.Cdl((1.1, 1.0, 0.9), (0.01, 0.0, -0.02), (0.95, 1.0, 1.1), 0.9, "shot 1", "Warm")
    b = cdl.Cdl(id="shot 2")
    for name, items in (("x.ccc", [a, b]), ("x.cdl", [a, b]), ("x.cc", [a])):
        cdl.write(tmp_path / name, items)
        assert cdl.read(tmp_path / name) == items
    plain = "<ColorCorrection id='q'><SOPNode><Slope>1 2 3</Slope></SOPNode><SATNode><Saturation>0.5</Saturation></SATNode></ColorCorrection>"
    assert cdl.parse(plain) == [cdl.Cdl(slope=(1, 2, 3), saturation=0.5, id="q")]
    for bad in ("<a/>", "nope", "<!DOCTYPE x><ColorCorrection/>", "<ColorCorrection><Slope>1 2</Slope></ColorCorrection>"):
        with pytest.raises(cdl.CdlError):
            cdl.parse(bad)
    with pytest.raises(cdl.CdlError):
        cdl.write(tmp_path / "y.cc", [a, b])


def test_cdl_from_primaries():
    x = scene(3)
    p = PRIMARY_DEFAULTS | {"lift": (0.05, 0, 0, 0.02), "gamma": (1.2, 1, 0.9, 1), "gain": (1, 1.1, 1, 1.05), "offset": (0, 0, 0.02, 0), "saturation": 0.8}
    c, lost = cdl.from_primaries(p)
    assert lost == [] and np.allclose(cdl.apply(x, c), apply_primaries(x, p), atol=1e-5)
    c, lost = cdl.from_primaries(PRIMARY_DEFAULTS | {"contrast": 1.3})
    assert lost == [] and np.allclose(cdl.apply(x, c), apply_primaries(x, PRIMARY_DEFAULTS | {"contrast": 1.3}), atol=1e-5)
    assert cdl.from_primaries(p | {"contrast": 1.3, "hue": 4.0})[1] == ["contrast", "hue"]
