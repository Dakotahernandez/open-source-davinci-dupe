"""The node graph edits, checked on the numbers the reference engine gives for them."""

import random

import numpy as np
import pytest

from splicewell.effects.registry import RenderContext
from splicewell.engine.cpu import run_grade
from splicewell.engine.plan import grade_plan
from splicewell.model.types import GRADE_INPUT, EffectInstance, Grade, GradeNode
from splicewell.ui.grading import graph as g


def gain(stops, **kw):
    """A node that multiplies the picture by 2 ** stops."""
    return GradeNode(effects=(EffectInstance("color.exposure", {"stops": float(stops)}),), **kw)


def run(grade, value=0.1):
    img = np.full((2, 2, 4), value, np.float32)
    img[..., 3] = 1
    out = run_grade(img, grade_plan(grade, 0), RenderContext(2, 2))
    return round(float(out[0, 0, 0]), 5)


def check(grade):
    """What the engine needs: inputs come first, one input for plain nodes, unique ids."""
    seen = {GRADE_INPUT}
    loose, out = g.loose(grade), g.output_id(grade)
    for n in grade.nodes:
        # A loose node may read the output, which still comes last. Its picture goes nowhere.
        assert n.inputs and set(n.inputs) - ({out} if n.id in loose else set()) <= seen, "reads a later node"
        assert g.is_mixer(n) or len(n.inputs) == 1
        assert n.id not in seen
        seen.add(n.id)
    assert g.tidy(grade) is grade


def test_serial_chain():
    a, first = g.ensure_node(Grade())
    assert len(a.nodes) == 1 and a.nodes[0].inputs == (GRADE_INPUT,)
    a = g.update_node(a, first, effects=gain(1).effects)
    a, last = g.add_serial(a, first, gain(1))
    a, mid = g.add_serial(a, first, gain(-3))
    check(a)
    assert [n.id for n in a.nodes] == [first, mid, last]
    assert run(a) == pytest.approx(0.05)
    a, head = g.add_serial(a, first, gain(1), before=True)
    check(a)
    assert a.nodes[0].id == head and g.output_id(a) == last
    assert run(a) == pytest.approx(0.1)


def test_parallel_adds_each_change_once():
    # x2, then two branches (x2 and x4) from there: 0.2 + 0.2 + 0.6
    a, first = g.add_serial(Grade(), new=gain(1))
    a, n = g.add_serial(a, first, gain(1))
    a, p = g.add_branch(a, n, "parallel", gain(2))
    check(a)
    mixer = a.nodes[-1]
    assert mixer.mix == "parallel" and mixer.inputs == (n, p)
    assert run(a) == pytest.approx(1.0)
    b, extra = g.add_branch(a, n, "parallel", gain(0))
    assert len(b.nodes) == len(a.nodes) + 1 and b.nodes[-1].inputs == (n, p, extra), "joins the mixer there is"
    c, extra = g.add_branch(a, mixer.id, "parallel", gain(1))
    assert run(c) == pytest.approx(1.2) and extra in c.nodes[-1].inputs


def test_layer_order_and_switched_off_layer():
    a, n = g.add_serial(Grade(), new=gain(1))
    a, top = g.add_branch(a, n, "layer", gain(2))
    check(a)
    assert run(a) == pytest.approx(0.4), "the later layer covers the first"
    assert run(g.update_node(a, top, opacity=0.5)) == pytest.approx(0.3)
    assert run(g.update_node(a, top, enabled=False)) == pytest.approx(0.2), "a layer that is off shows the one below"


def test_layer_matte_counts_once():
    from splicewell.effects import registry

    d = registry.EffectDef("test.half_matte", "Half", "matte", cpu=lambda img, p, ctx: np.full(img.shape[:2], 0.5, np.float32))
    registry._load()
    registry._effects.setdefault(d.id, d)
    try:
        a, n = g.add_serial(Grade(), new=gain(1))
        a, _ = g.add_branch(a, n, "layer", gain(2, matte=(EffectInstance(d.id),)))
        assert run(a) == pytest.approx(0.3)
    finally:
        registry._effects.pop(d.id)


def test_remove_closes_the_gap():
    a, one = g.add_serial(Grade(), new=gain(1))
    a, two = g.add_serial(a, one, gain(1))
    a, three = g.add_serial(a, two, gain(1))
    b = g.remove(a, [two])
    check(b)
    assert [n.id for n in b.nodes] == [one, three] and run(b) == pytest.approx(0.4)
    assert g.output_id(g.remove(a, [three])) == two
    assert g.remove(a, [one, two, three]).nodes == ()
    assert g.remove(a, ["nothing"]) is a


def test_removing_a_branch_drops_its_mixer():
    a, one = g.add_serial(Grade(), new=gain(1))
    a, two = g.add_serial(a, one, gain(1))
    p, branch = g.add_branch(a, two, "parallel", gain(3))
    back = g.remove(p, [branch])
    check(back)
    assert back == a
    mixer = p.nodes[-1].id
    assert g.output_id(g.remove(p, [mixer])) == two


def test_no_circles():
    a, one = g.add_serial(Grade(), new=gain(1))
    a, two = g.add_serial(a, one, gain(1))
    a, three = g.add_serial(a, two, gain(1))
    assert not g.can_connect(a, three, one) and g.connect(a, three, one) is a
    assert not g.can_connect(a, one, one) and not g.can_connect(a, one, two), "itself, or a wire that exists"
    b = g.connect(a, one, three)
    check(b)
    assert g.loose(b) == {two} and g.output_id(b) == three and run(b) == pytest.approx(0.4)
    assert run(g.set_output(b, two)) == pytest.approx(0.4) and g.loose(g.set_output(b, two)) == {three}
    assert run(g.disconnect(a, two, three)) == pytest.approx(0.2)


def test_rewire_mixer_inputs():
    a, one = g.add_serial(Grade(), new=gain(1))
    a, top = g.add_branch(a, one, "layer", gain(2))
    mixer = g.output_id(a)
    b = g.connect(a, GRADE_INPUT, mixer)
    check(b)
    assert g.node(b, mixer).inputs == (one, top, GRADE_INPUT)
    c = g.connect(a, GRADE_INPUT, mixer, replacing=top)
    assert g.node(c, mixer).inputs == (one, GRADE_INPUT)
    assert g.node(g.disconnect(a, one, mixer), mixer).inputs == (top,)


def test_tidy_repairs_bad_graphs():
    a = GradeNode(id="a", inputs=("b",))
    b = GradeNode(id="b", inputs=("a", "missing"))
    c = GradeNode(id="c")
    fixed = g.tidy(Grade((a, b, c)))
    check(fixed)
    assert fixed.nodes[-1].id == "c" and fixed.nodes[-1].inputs == ("b",), "no inputs means the node before it"
    old = Grade((gain(1, id="x"), gain(1, id="y")))
    assert run(old) == run(g.tidy(old)) == pytest.approx(0.4)
    assert g.tidy(Grade()) == Grade()


def test_upto_gives_a_nodes_own_picture():
    a, one = g.add_serial(Grade(), new=gain(1))
    a, two = g.add_serial(a, one, gain(1))
    a, p = g.add_branch(a, two, "parallel", gain(2))
    assert run(g.upto(a, one)) == pytest.approx(0.2)
    assert run(g.upto(a, p)) == pytest.approx(0.8)
    assert run(g.upto(a, g.output_id(a))) == run(a)


def test_append_and_fresh():
    a, _ = g.add_serial(Grade(), new=gain(1))
    b, _ = g.add_branch(g.add_serial(Grade(), new=gain(1))[0], "", "parallel", gain(1))
    both = g.append(a, b)
    check(both)
    assert run(both) == pytest.approx(0.2 + 0.2 + 0.2)
    assert len({n.id for n in both.nodes}) == 4
    twice = g.append(both, both)
    check(twice)
    assert len({e.id for n in twice.nodes for e in n.effects}) == 6
    assert g.append(Grade(), a).nodes[0].effects[0].params == a.nodes[0].effects[0].params


def test_layout_has_no_overlaps_and_respects_moved_nodes():
    a, one = g.add_serial(Grade(), new=gain(1))
    a, two = g.add_serial(a, one)
    a, p = g.add_branch(a, two, "parallel")
    a, q = g.add_branch(a, p, "layer")

    def apart(grade):
        spots = [(n.x, n.y) for n in grade.nodes]
        assert all(abs(x - u) >= 100 or abs(y - v) >= 90 for i, (x, y) in enumerate(spots) for u, v in spots[i + 1:])

    apart(a)
    assert a == g.auto_layout(a)
    moved = g.update_node(a, one, x=-50.0, y=33.0)
    b, new = g.add_serial(moved, two)
    apart(b)
    assert (g.node(b, one).x, g.node(b, one).y) == (-50.0, 33.0)
    assert g.node(b, new).x > g.node(b, two).x


def test_random_edits_stay_valid():
    rng = random.Random(7)
    for _ in range(40):
        a = Grade()
        for _step in range(25):
            ids = [n.id for n in a.nodes] or [""]
            i, j = rng.choice(ids), rng.choice(ids)
            what = rng.randrange(7)
            if what == 0:
                a = g.add_serial(a, i, before=rng.random() < 0.3)[0]
            elif what in (1, 2):
                a = g.add_branch(a, i, rng.choice(g.MIXES))[0]
            elif what == 3 and rng.random() < 0.5:
                a = g.remove(a, [i])
            elif what == 4:
                a = g.connect(a, rng.choice([i, GRADE_INPUT]), j, replacing=rng.choice([*ids, ""]))
            elif what == 5:
                a = g.set_output(a, i)
            elif g.node(a, j):
                a = g.disconnect(a, i, j)
            check(a)
            check(g.auto_layout(a))
