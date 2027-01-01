"""Pure edits of a grade's node graph: Grade in, Grade out. No Qt here.

Every function hands back a *tidy* grade, which is what ``engine.cpu.run_grade`` expects:
each node names its inputs, a node comes after everything it reads, and the output node is last.
The one exception is a loose node (see ``loose``) hung behind the output: it runs before it, and
nothing uses what it makes.
"""

from __future__ import annotations

from dataclasses import replace

from ...model.types import GRADE_INPUT, EffectInstance, Grade, GradeNode, new_id

MIXES = ("parallel", "layer")
COL, ROW = 164.0, 118.0  # spacing used by the automatic layout


def node(grade: Grade, node_id: str) -> GradeNode | None:
    return next((n for n in grade.nodes if n.id == node_id), None)


def output_id(grade: Grade) -> str:
    return grade.nodes[-1].id if grade.nodes else ""


def is_mixer(n: GradeNode) -> bool:
    return n.mix in MIXES


def ancestors(grade: Grade, node_id: str) -> set[str]:
    """Ids of every node ``node_id`` is made from, itself left out."""
    wires = {n.id: n.inputs for n in grade.nodes}
    seen: set[str] = set()
    todo = list(wires.get(node_id, ()))
    while todo:
        i = todo.pop()
        if i in wires and i not in seen:
            seen.add(i)
            todo.extend(wires[i])
    return seen


def consumers(grade: Grade, node_id: str) -> list[GradeNode]:
    return [n for n in grade.nodes if node_id in n.inputs]


def tidy(grade: Grade, output: str = "") -> Grade:
    """Name every input, drop wires that lead nowhere or in a circle, and sort. ``output`` ends up last."""
    if not grade.nodes:
        return grade
    ids = {n.id for n in grade.nodes}
    output = output if output in ids else grade.nodes[-1].id
    wires: dict[str, tuple[str, ...]] = {}
    prev = GRADE_INPUT
    for n in grade.nodes:
        w = tuple(dict.fromkeys(i for i in n.inputs if (i in ids or i == GRADE_INPUT) and i != n.id))
        if not is_mixer(n):
            w = w[:1]
        wires[n.id] = w or ((prev,) if not n.inputs else (GRADE_INPUT,))
        prev = n.id
    order: list[str] = []
    state: dict[str, int] = {}

    def visit(i: str) -> None:
        state[i] = 1
        keep = []
        for j in wires[i]:
            if j == GRADE_INPUT:
                keep.append(j)
            elif state.get(j) == 1:
                continue  # a circle: leave this wire out
            else:
                if j not in state:
                    visit(j)
                keep.append(j)
        wires[i] = tuple(keep) or (GRADE_INPUT,)
        state[i] = 2
        order.append(i)

    # The output's own chain is walked first so that a circle is cut outside it. Loose nodes run before it.
    visit(output)
    chain, order = order, []
    for n in grade.nodes:
        if n.id not in state:
            visit(n.id)
    by_id = {n.id: n for n in grade.nodes}
    # A loose node may hang off the chain, so it goes after what it reads, but never after the output.
    seq = [*chain[:-1], *order, chain[-1]]
    nodes = tuple(by_id[i] if by_id[i].inputs == wires[i] else replace(by_id[i], inputs=wires[i]) for i in seq)
    return grade if nodes == grade.nodes else replace(grade, nodes=nodes)


def ensure_node(grade: Grade, node_id: str = "") -> tuple[Grade, str]:
    """A tidy grade with at least one node, and the id to work on: ``node_id`` when it exists, else the output."""
    grade = tidy(grade)
    if not grade.nodes:
        grade = auto_layout(replace(grade, nodes=(GradeNode(inputs=(GRADE_INPUT,)),)))
    return grade, node_id if node(grade, node_id) else grade.nodes[-1].id


def update_node(grade: Grade, node_id: str, **changes) -> Grade:
    n = node(grade, node_id)
    if n is None or all(getattr(n, k) == v for k, v in changes.items()):
        return grade
    return replace(grade, nodes=tuple(replace(x, **changes) if x.id == node_id else x for x in grade.nodes))


# ---- adding and removing


def _rewire(grade: Grade, old: str, new: str, skip: str = "") -> Grade:
    """Point everything that read ``old`` at ``new``."""
    return replace(grade, nodes=tuple(
        replace(n, inputs=tuple(new if i == old else i for i in n.inputs)) if n.id != skip and old in n.inputs else n
        for n in grade.nodes
    ))


def _place(before: Grade, after: Grade) -> Grade:
    """Lay new nodes out: afresh when the user never moved a node, else in free space near their input."""
    if before == auto_layout(before):
        return auto_layout(after)
    known = {n.id: n for n in before.nodes}
    done = {n.id: (n.x, n.y) for n in before.nodes if node(after, n.id)}
    out = after
    for n in after.nodes:
        if n.id in known:
            continue
        spots = [done[i] for i in n.inputs if i in done]
        x = max((s[0] for s in spots), default=-COL) + COL
        y = spots[0][1] if spots else 0.0
        reads = [c for c in consumers(after, n.id) if c.id in done]
        # Push the nodes after it along when they are in the way.
        if any(done[c.id][0] < x + COL * 0.9 for c in reads):
            for k in {c.id for c in after.nodes if c.id in done and n.id in ancestors(after, c.id)}:
                done[k] = (done[k][0] + COL, done[k][1])
        while any(abs(px - x) < COL * 0.8 and abs(py - y) < ROW * 0.8 for px, py in done.values()):
            y += ROW
        done[n.id] = (x, y)
    for i, (x, y) in done.items():
        out = update_node(out, i, x=x, y=y)
    return out


def add_serial(grade: Grade, at: str = "", new: GradeNode | None = None, before: bool = False) -> tuple[Grade, str]:
    """Put a node after (or before) ``at``, in its line. Without ``at`` it goes after the output."""
    old = grade = tidy(grade)
    new = new or GradeNode()
    if not grade.nodes:
        return ensure_node(replace(grade, nodes=(replace(new, inputs=(GRADE_INPUT,)),)), new.id)
    out = output_id(grade)
    at = at if node(grade, at) else out
    if before:
        first = node(grade, at).inputs
        if is_mixer(node(grade, at)):
            first = first[:1]
        new = replace(new, inputs=first, mix="serial")
        nodes = tuple(replace(n, inputs=(new.id, *n.inputs[1:])) if n.id == at else n for n in grade.nodes)
        grade = replace(grade, nodes=(new, *nodes))
    else:
        new = replace(new, inputs=(at,), mix="serial")
        grade = _rewire(grade, at, new.id)
        grade = replace(grade, nodes=(*grade.nodes, new))
        out = new.id if at == out else out
    return _place(old, tidy(grade, out)), new.id


def add_branch(grade: Grade, at: str = "", mix: str = "parallel", new: GradeNode | None = None) -> tuple[Grade, str]:
    """Put a node beside ``at``, reading the same picture, and join the two in a mixer node."""
    old = grade = ensure_node(grade, at)[0]
    out = output_id(grade)
    at = at if node(grade, at) else out
    here = node(grade, at)
    new = replace(new or GradeNode(), mix="serial")
    joined = here if here.mix == mix else next((c for c in consumers(grade, at) if c.mix == mix), None)
    if joined is not None:
        # There is a mixer already: add one more input to it.
        side = here if here is not joined else node(grade, joined.inputs[0])
        new = replace(new, inputs=side.inputs[:1] if side else (GRADE_INPUT,))
        nodes = tuple(replace(n, inputs=(*n.inputs, new.id)) if n.id == joined.id else n for n in grade.nodes)
        grade = replace(grade, nodes=(*nodes, new))
    else:
        new = replace(new, inputs=here.inputs[:1])
        mixer = GradeNode(mix=mix, inputs=(at, new.id))
        grade = _rewire(grade, at, mixer.id)
        grade = replace(grade, nodes=(*grade.nodes, new, mixer))
        out = mixer.id if at == out else out
    return _place(old, tidy(grade, out)), new.id


def remove(grade: Grade, ids) -> Grade:
    """Take nodes out and close the gap: what read them now reads their input."""
    grade = tidy(grade)
    for i in ids:
        grade = _remove_one(grade, i)
    return grade


def _remove_one(grade: Grade, node_id: str) -> Grade:
    gone = node(grade, node_id)
    if gone is None:
        return grade
    auto = grade == auto_layout(grade)
    src = gone.inputs[0]
    out = output_id(grade)
    rest = []
    for n in grade.nodes:
        if n.id == node_id:
            continue
        if node_id in n.inputs:
            others = [i for i in n.inputs if i != node_id]
            covered = any(src == i or src == GRADE_INPUT or src in ancestors(grade, i) for i in others)
            keep = others if is_mixer(n) and covered else [src if i == node_id else i for i in n.inputs]
            n = replace(n, inputs=tuple(dict.fromkeys(keep)))
        rest.append(n)
    if node_id == out:
        out = src if src != GRADE_INPUT else (rest[-1].id if rest else "")
    grade = tidy(replace(grade, nodes=tuple(rest)), out)
    for n in grade.nodes:
        if is_mixer(n) and len(n.inputs) < 2:  # a mixer with one input left has nothing to join
            grade = _remove_one(grade, n.id) if not n.effects else update_node(grade, n.id, mix="serial")
            break
    return auto_layout(grade) if auto else grade


# ---- wires


def can_connect(grade: Grade, src: str, dst: str) -> bool:
    """Whether a wire from ``src`` to ``dst`` is new and makes no circle."""
    grade = tidy(grade)
    d = node(grade, dst)
    if d is None or src == dst or src in d.inputs or (src != GRADE_INPUT and node(grade, src) is None):
        return False
    return src == GRADE_INPUT or dst not in ancestors(grade, src)


def connect(grade: Grade, src: str, dst: str, replacing: str = "") -> Grade:
    """Wire ``src`` into ``dst``. A plain node has one input, so its old wire goes; a mixer gains one,
    unless ``replacing`` names the input to swap."""
    if not can_connect(grade, src, dst):
        return grade
    grade = tidy(grade)
    d = node(grade, dst)
    if replacing in d.inputs:
        inputs = tuple(src if i == replacing else i for i in d.inputs)
    else:
        inputs = (*d.inputs, src) if is_mixer(d) else (src,)
    return tidy(update_node(grade, dst, inputs=inputs))


def disconnect(grade: Grade, src: str, dst: str) -> Grade:
    """Cut one input of a mixer. A plain node always keeps its input, so cutting that gives it the clip's picture."""
    grade = tidy(grade)
    d = node(grade, dst)
    if d is None or src not in d.inputs:
        return grade
    return tidy(update_node(grade, dst, inputs=tuple(i for i in d.inputs if i != src) or (GRADE_INPUT,)))


def set_output(grade: Grade, node_id: str) -> Grade:
    return tidy(grade, node_id) if node(grade, node_id) else grade


def loose(grade: Grade) -> set[str]:
    """Nodes that do not reach the output."""
    out = output_id(grade)
    return {n.id for n in grade.nodes} - ancestors(grade, out) - {out}


def upto(grade: Grade, node_id: str) -> Grade:
    """The part of the graph that makes ``node_id``'s picture, for its thumbnail."""
    grade = tidy(grade)
    want = ancestors(grade, node_id) | {node_id}
    nodes = [n for n in grade.nodes if n.id in want]
    return tidy(replace(grade, nodes=tuple(nodes)), node_id)


# ---- copying


def fresh(grade: Grade) -> Grade:
    """The same grade with new node and effect ids, so that it can be used twice in one project."""
    grade = tidy(grade)
    ids = {n.id: new_id() for n in grade.nodes}

    def fx(items: tuple[EffectInstance, ...]) -> tuple[EffectInstance, ...]:
        return tuple(replace(e, id=new_id()) for e in items)

    return replace(grade, nodes=tuple(
        replace(n, id=ids[n.id], inputs=tuple(ids.get(i, i) for i in n.inputs), effects=fx(n.effects), matte=fx(n.matte))
        for n in grade.nodes
    ))


def append(grade: Grade, other: Grade) -> Grade:
    """Run ``other`` after ``grade``."""
    grade, other = tidy(grade), fresh(other)
    if not grade.nodes:
        return replace(other, enabled=grade.enabled)
    if not other.nodes:
        return grade
    end = output_id(grade)
    dx = max(n.x for n in grade.nodes) + COL - min(n.x for n in other.nodes)
    both = replace(grade, nodes=grade.nodes + tuple(
        replace(n, inputs=tuple(end if i == GRADE_INPUT else i for i in n.inputs), x=n.x + dx) for n in other.nodes
    ))
    both = tidy(both, output_id(other))
    return auto_layout(both) if grade == auto_layout(grade) else both


def is_neutral(grade: Grade) -> bool:
    """True when nothing in the grade can change the picture."""
    return not any(n.effects or n.matte or is_mixer(n) for n in grade.nodes)


# ---- layout


def auto_layout(grade: Grade) -> Grade:
    """Left to right by depth, with the branches of a mixer stacked below one another."""
    grade = tidy(grade)
    if not grade.nodes:
        return grade
    by_id = {n.id: n for n in grade.nodes}
    depth: dict[str, int] = {GRADE_INPUT: -1}

    def deep(i: str) -> int:
        if i not in depth:
            depth[i] = 1 + max(deep(j) for j in by_id[i].inputs)
        return depth[i]

    rows: dict[str, int] = {}

    def place(i: str, row: int) -> int:
        """Set the row of ``i`` and what feeds it. Returns the first row below them all."""
        if i == GRADE_INPUT or i in rows:
            return row
        rows[i] = row
        below = row
        for j in by_id[i].inputs:
            below = max(below, place(j, below))
        return max(row + 1, below)

    below = place(output_id(grade), 0)
    for n in reversed(grade.nodes):
        if n.id not in rows:
            below = place(n.id, below)
    nodes = []
    for n in grade.nodes:
        x, y = deep(n.id) * COL, rows[n.id] * ROW
        nodes.append(n if (n.x, n.y) == (x, y) else replace(n, x=x, y=y))
    return grade if all(a is b for a, b in zip(nodes, grade.nodes, strict=True)) else replace(grade, nodes=tuple(nodes))
