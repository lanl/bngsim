"""Held copies: a model whose switches read a branch vector (issue #2051).

Phase 3.4 of the integrator refactor (#1781). The previous engine decides every
comparison and kink from the state each time a rate law is evaluated. The
contract (``docs/development/integrator-contract.md``, G1) holds each switch's
branch between crossings instead: a value ``b[k]`` per switch of the switch
table (``bngsim._switch_table``), which only a crossing changes.

:func:`held_model` builds that model beside the loaded one, and leaves the
loaded one and its runs as they were. Its functions and derived parameters
read one internal parameter per switch, its branch slot, in place of the
comparison or kink the switch stands for. Both the interpreter and generated C
read the copy's texts, so both read ``b``; so do the analytic Jacobian and the
sensitivity right-hand side, built from the same texts. A run sets ``b`` from its
plan; :meth:`HeldModel.fill` sets it from the live comparisons at a state,
through probes read on a clone of the loaded model.

What a slot holds, by construct:

- a comparison, a value read as a truth value, ``equal``, ``not_equal``, and
  each part of ``inrange``, ``max``, ``min``, ``abs``, ``clamp`` and
  ``iclamp``: 1 where the switch's first side holds (``g > 0``, or ``g >= 0``
  for a kink and ``inrange``) and 0 where it does not;
- ``floor``, ``ceil``, ``trunc``, ``round``, ``rint``, ``roundn``, ``sgn`` and
  ``sign``: the call's value, which is constant between its surfaces;
- ``frac(u)``: ``trunc(u)``, and the copy reads ``u - b``;
- ``a % m``: the quotient the remainder is taken by, which for ExprTk's
  ``%`` (C's ``fmod``) is ``trunc(a/m)``, and the copy reads ``a - b*m``;
- a table read: the number of knots at or below the index, the first only
  where the index is past it, 0 to n, and the copy reads the table's piece
  there.

With ``b`` filled from the state, the copy's right-hand side is the model's to the
bit, but for ``a % m``, where ``a - b*m`` rounds where ``fmod`` does not.

Contract D8: where the switch table marks a branch as not finite past its
surface (``Mark`` with ``on_surface`` False), the copy reads that branch at the
surface while the state is past it. For ``abs``, whose sides are ``u`` and
``-u``, that is 0. Otherwise the residual must be affine in the quantities the
state moves that it reads (observables, functions; time where it reads nothing
else), with coefficients of parameters alone. With one, that quantity is put
at the value that makes the residual 0 (the species is clamped); with more,
the state is projected on the surface, each quantity moving by its share of
the residual's gradient. Each is put in the branch and in every function it
reads that reads it, and for an observable of one species every observable of
that species moves with it. The surface is reached only to rounding, so an
operation the table marks on that side (``sqrt``, a power that is not whole,
``acos``, ...) is read at the edge of its domain there: its limit from the
branch's own side, never a NaN of an ulp. A model whose marked residual is not
affine so has no held copy (:class:`HeldCopyError`).

A branch not finite on the surface itself is read so too where what makes it so
is in parts of it that go to 0 there (``S*I/N`` where ``N > 0`` and N holds S
and I, ``X*log(X)``): each such part reads 0. A part that only stays bounded
(``I/N``) is left as written (:mod:`bngsim._surface_limits`).

Refused by name, as ``SimulationError`` with the code
``solver.branch_not_finite`` (:meth:`HeldModel.check`): any other branch marked
not finite on the surface itself (``log(X)`` at X = 0), once the state is on or
past its surface with the branch held; and a branch read at its surface whose
value is not finite there either (``(X - c)^p`` with ``p`` below 0, which the
table marks only past its surface, a power a parameter sets being read as one
that may not be whole).
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import NamedTuple, TypeGuard

from ._exceptions import SimulationError
from ._expr_tree import (
    _NAME_TEXT,
    Arith,
    Call,
    Compare,
    Func,
    If,
    Neg,
    Node,
    Num,
    Sym,
    TableFunction,
    Time,
    parse,
    to_exprtk,
)
from ._expr_tree import with_children as _with_children
from ._surface_limits import QuietParts
from ._switch_table import (
    ModelText,
    Switch,
    SwitchTable,
    TableSpec,
    _deciding_if,
    breaking_knots,
    read_switches,
)

#: The prefix of a branch slot's name; a name the model has is passed over.
SLOT_PREFIX = "bngsim_branch_"

#: Where a held text may read a slot: a switch in any other expression (an
#: event's) stays live, but for the comparisons :func:`_held_triggers` holds.
_HELD_WHERE = ("function", "parameter")

#: The constructs whose slot holds 1 or 0 by side and whose node the slot
#: stands for whole.
_TWO_STATE = frozenset(("compare", "truth", "equal", "not_equal"))
#: The constructs whose slot holds the call's own value.
_VALUED = frozenset(("floor", "ceil", "trunc", "round", "rint", "roundn", "sgn", "sign"))

#: A text a D8 branch grows to by putting a function's body in place of its
#: name may be this long at most.
_MAX_PUT_TEXT = 200_000

_ONE = Num("1")
_ZERO = Num("0")
_HALF = Num("0.5")


class HeldCopyError(ValueError):
    """A held copy that cannot be made: a branch D8 marks whose surface the
    copy cannot put it on, or a switch whose node it cannot find."""


@dataclass(frozen=True)
class Slot:
    """One switch's branch slot: the switch's id in the table, the internal
    parameter the held texts read, and the probe that reads the live value of
    ``b`` at a state."""

    switch: int
    name: str
    construct: str
    owner: str
    probe: str


@dataclass(frozen=True)
class Refusal:
    """A branch the table marks not finite on its surface, or past it.

    With ``on_surface``, switch ``switch``'s ``side`` is refused while the slot
    holds that side and the residual is past the surface, or on it where the
    right-hand side comes out not finite (an arm another switch does not
    read, or ``exp(log(X))``, is finite there). Without, the
    side is read at the surface while the state is past it, and refused there
    only where that reading is not finite either (``z^(a - 1)`` with ``a``
    below 1, which the table cannot tell from its text). ``probe`` is the
    index of the residual's probe, ``holds`` the switch's."""

    switch: int
    side: int
    slot: int
    probe: int
    owner: str
    text: str
    on_surface: bool = True
    holds: str = ">"


class Edge(NamedTuple):
    """A switch that can round onto its surface: the indexes of the probes of its residual's two
    sides, or of the residual alone, and the switch."""

    probes: tuple[int, ...]
    switch: Switch

    def on_it(self, read: Callable[[int], float]) -> bool:
        """Whether the residual is on the surface to the bit, its probes read by ``read``."""
        s = self.switch
        g = read(self.probes[0])
        if len(self.probes) == 2:
            return g == read(self.probes[1])
        if s.surfaces == "zero":
            return g == 0.0
        if s.surfaces == "knots":
            return g in s.knots
        if not math.isfinite(g):
            return False
        return (g if s.surfaces == "integers" else g + 0.5) % 1.0 == 0.0


# ─── Trees ────────────────────────────────────────────────────────────────────


def _rebuild(
    tree: Node, visit: Callable[[Node, tuple[int, ...], list[Node], list[Node]], Node]
) -> Node:
    """``tree`` rebuilt bottom-up: ``visit(node, path, new_kids, ancestors)``
    gives each node's replacement from its children's. Without recursion, so
    a deep ``if`` chain does not reach Python's limit."""
    done: list[Node] = []
    ancestors: list[Node] = []
    path: list[int] = []
    stack: list[tuple[bool, Node, int]] = [(True, tree, -1)]
    while stack:
        enter, node, i = stack.pop()
        if enter:
            if i >= 0:
                path.append(i)
            children = node.children
            stack.append((False, node, i))
            ancestors.append(node)
            stack.extend((True, children[j], j) for j in range(len(children) - 1, -1, -1))
            continue
        ancestors.pop()
        n = len(node.children)
        kids = done[len(done) - n :] if n else []
        if n:
            del done[len(done) - n :]
        done.append(visit(node, tuple(path), kids, ancestors))
        if i >= 0:
            path.pop()
    return done[0]


def _paths(tree: Node) -> dict[tuple[int, ...], tuple[Node, list[Node]]]:
    """Each node of ``tree`` by its path, with its ancestors."""
    out: dict[tuple[int, ...], tuple[Node, list[Node]]] = {}
    stack: list[tuple[Node, tuple[int, ...], list[Node]]] = [(tree, (), [])]
    while stack:
        node, path, anc = stack.pop()
        out[path] = (node, anc)
        kids = node.children
        for j in range(len(kids) - 1, -1, -1):
            stack.append((kids[j], (*path, j), [*anc, node]))
    return out


def _minus(a: Node, b: Node) -> Node:
    """``a - b``, as the switch table writes a residual."""
    if isinstance(b, Num) and b.value == 0:
        return a
    if isinstance(a, Num) and a.value == 0:
        return Neg(b)
    return Arith("-", a, b)


def _number(x: float) -> Node:
    """A literal for ``x``, exact: Python's shortest text that reads back to
    it."""
    if not math.isfinite(x):
        raise HeldCopyError(f"a table's data holds {x!r}, which no literal writes")
    text = repr(abs(x))
    return Neg(Num(text)) if math.copysign(1.0, x) < 0 else Num(text)


def _written(text: str) -> Node:
    """A literal as a table function's data writes it (with its sign)."""
    return Neg(Num(text[1:])) if text.startswith("-") else Num(text)


def _table_data(
    node: Node, tables: Mapping[str, TableSpec]
) -> tuple[Node, list[Node], list[Node], bool]:
    """What a table read is read at, its knots, its values at them, and whether
    it is a step table, the numbers as literals."""
    if isinstance(node, TableFunction):
        x = node.index if node.index is not None else Time()
        xs, ys = [_written(t) for t in node.xs], [_written(t) for t in node.ys]
        return x, xs, ys, (node.method or "linear").lower() == "step"
    assert isinstance(node, Call)
    t = tables[node.name]
    x = Time() if t.index is None else Sym(t.index)
    xs, ys = [_number(v) for v in t.xs], [_number(v) for v in t.ys]
    return x, xs, ys, (t.method or "linear").lower() == "step"


def table_breaks(node: Node, tables: Mapping[str, TableSpec]) -> tuple[int, ...]:
    """The knots, by index, that part the pieces of a table read."""
    if isinstance(node, TableFunction):
        x, y = [float(v) for v in node.xs], [float(v) for v in node.ys]
        return breaking_knots(node.method or "linear", x, y)
    assert isinstance(node, Call)
    t = tables[node.name]
    return breaking_knots(t.method or "linear", t.xs, t.ys)


def _by_halves(leaves: Sequence[Node], passed: Callable[[int], Node]) -> Node:
    """``leaves[i]``, ``i`` the number of the tests ``passed(1)``, ``passed(2)``, ...
    that hold, each of which holds only where the one before it does. A test of a NaN
    fails, so there it is ``leaves[0]``.

    The tests are halved: the piece of a table of n points is log2(n) tests deep. With
    one inside the next, a table of 5000 points was past the depth the parser takes and
    was refused, and one of 1000 took 12 s to make a Simulator of."""

    def pick(lo: int, hi: int) -> Node:
        if hi - lo == 1:
            return leaves[lo]
        mid = (lo + hi) // 2
        return If(passed(mid), pick(mid, hi), pick(lo, mid))

    return pick(0, len(leaves))


def table_piece(node: Node, at: Node, tables: Mapping[str, TableSpec]) -> Node:
    """The number of the piece a table read is on where its index is ``at``:
    how many of the knots it breaks at that is at or past."""
    _, xs, _, _ = _table_data(node, tables)
    breaks = table_breaks(node, tables)
    count = _by_halves(
        [Num(str(i)) for i in range(len(breaks) + 1)],
        lambda i: Compare(">=", at, xs[breaks[i - 1]]),
    )
    return If(Compare("==", at, at), count, at)


def _is_name(n: Node) -> TypeGuard[Sym | Call]:
    """A name: a symbol, or a call with no arguments, which the engine reads
    as the symbol."""
    return isinstance(n, Sym) or (isinstance(n, Call) and not n.args)


def _neg(n: Node) -> Node:
    """``-n``, with a double minus taken off."""
    return n.operand if isinstance(n, Neg) else Neg(n)


def _slot(name: str) -> Node:
    return Sym(name)


def _iff(cond: Node, then: Node, otherwise: Node) -> Node:
    return If(cond, then, otherwise)


def _at_or_past(side: int, g: Node) -> Node:
    """The test that the state is on the surface ``g = 0`` or past ``side``'s
    part of it."""
    return Compare("<=" if side == 0 else ">=", g, _ZERO)


def _past(holds: str, side: int, g: Node) -> Node:
    """The test that the state is past ``side``'s part of a switch that holds
    on side 0 where ``g`` ``holds`` 0."""
    if holds == ">":
        return Compare("<=", g, _ZERO) if side == 0 else Compare(">", g, _ZERO)
    return Compare("<", g, _ZERO) if side == 0 else Compare(">=", g, _ZERO)


# ─── The construction ─────────────────────────────────────────────────────────


@dataclass
class _Owner:
    where: str
    name: str
    text: str
    tree: Node
    switches: list[Switch]


@dataclass
class _Build:
    """What building a held copy reads: the model's names and texts, its
    switch table, and the trees made so far."""

    text: ModelText
    table: SwitchTable
    symbols: frozenset[str]
    parameters: frozenset[str]
    observables: dict[str, tuple[tuple[int, float], ...]]
    function_text: dict[str, str]
    tables: dict[str, TableSpec]
    slots: dict[int, Slot] = field(default_factory=dict)
    # By switch, the slot name its held text reads (:func:`_slots_read`).
    reads: dict[int, str] = field(default_factory=dict)
    owners: dict[str, _Owner] = field(default_factory=dict)
    held: dict[str, Node] = field(default_factory=dict)
    opening: set[str] = field(default_factory=set)
    # D8: the marked sides of each switch, and each switch's residual and
    # holding side as the held tree reads it.
    past_marks: dict[int, set[int]] = field(default_factory=dict)
    # ...and the operations each marked side feeds, as written.
    past_texts: dict[tuple[int, int], set[str]] = field(default_factory=dict)
    # ...and the held node of each part of a branch that goes to 0 on the
    # surface or stays bounded there (SwitchTable.quiet), by id, with its text
    # as written, which its slots change.
    written: dict[int, tuple[Node, str]] = field(default_factory=dict)
    held_g: dict[int, Node] = field(default_factory=dict)
    held_probe: dict[int, Node] = field(default_factory=dict)
    trees: dict[str, Node] = field(default_factory=dict)

    # ── slots ──

    def give_slots(
        self, switches: Sequence[Switch], by_owner: dict[str, list[Switch]], taken: set[str]
    ) -> dict[int, int]:
        """Give each condition its slot, and return whose slot the held texts
        read for each switch (:func:`_same_condition`)."""
        first = _same_condition(switches)
        for s in switches:
            if first[s.id] != s.id:
                continue
            self.slots[s.id] = Slot(
                switch=s.id,
                name=_fresh(f"{SLOT_PREFIX}{s.id}", taken),
                construct=s.construct,
                owner=s.owner,
                probe=_probe(s, by_owner[s.owner], self.tables),
            )
        self.reads = {i: self.slots[j].name for i, j in first.items()}
        return first

    # ── names ──

    def body(self, name: str) -> Node | None:
        """A function's tree as written, or ``None`` for a name that is not a
        function's."""
        if name not in self.function_text:
            return None
        if name not in self.trees:
            self.trees[name] = parse(self.function_text[name], symbols=self.symbols)
        return self.trees[name]

    def final(self, name: str) -> Node:
        """A function's held tree (its tree as written where it holds no
        switch), D8's clamps in."""
        if name in self.held:
            return self.held[name]
        owner = self.owners.get(name)
        if owner is None:
            body = self.body(name)
            assert body is not None
            return body
        if name in self.opening:
            raise HeldCopyError(
                f"function {name!r} reads itself through the functions a D8 branch "
                "puts in place, so the branch cannot be put on its surface"
            )
        self.opening.add(name)
        try:
            self.held[name] = self._transform(owner)
        finally:
            self.opening.discard(name)
        return self.held[name]

    # ── one expression ──

    def _transform(self, owner: _Owner) -> Node:
        by_path: dict[tuple[int, ...], list[Switch]] = {}
        for s in owner.switches:
            by_path.setdefault(s.path, []).append(s)
        nodes = _paths(owner.tree)
        # The `if` each truth-valued switch decides, and with what polarity.
        deciding: dict[tuple[int, ...], list[tuple[Switch, int]]] = {}
        for s in owner.switches:
            node, anc = nodes[s.path]
            if to_exprtk(node) != to_exprtk(s.node):
                raise HeldCopyError(
                    f"switch {s.id} of {owner.where} {owner.name!r} is not at its path in "
                    "the text as parsed again"
                )
            if s.construct in ("compare", "truth", "inrange", "equal", "not_equal"):
                d, pol = _deciding_if(list(anc), list(s.path))
                if d is not None:
                    # ancestors[j] is the node at path[:j].
                    j = next(j for j in range(len(anc) - 1, -1, -1) if anc[j] is d)
                    deciding.setdefault(s.path[:j], []).append((s, pol))

        quiet = {text for q in self.table.quiet.values() for text in q.zero | q.bounded}

        def visit(node: Node, path: tuple[int, ...], kids: list[Node], _anc) -> Node:
            out = held(node, path, kids)
            if quiet and (text := to_exprtk(node)) in quiet:
                self.written[id(out)] = (out, text)
            return out

        def held(node: Node, path: tuple[int, ...], kids: list[Node]) -> Node:
            here = sorted(by_path.get(path, ()), key=lambda s: s.part)
            out = _with_children(node, kids)
            truth = None
            for s in here:
                if s.construct == "truth":
                    truth = s
            parts = [s for s in here if s.construct != "truth"]
            if parts:
                out = self._held_node(node, kids, parts)
            if truth is not None:
                self.held_g[truth.id] = out
                self.held_probe[truth.id] = If(out, _ONE, _ZERO)
                out = _slot(self.reads[truth.id])
            elif isinstance(node, If) and path in deciding:
                # An `if` its truth slot stands for reads neither arm, and
                # has none to clamp.
                out = self._clamp_arms(out, deciding[path])
            return out

        return _rebuild(owner.tree, visit)

    def _held_node(self, node: Node, kids: list[Node], parts: list[Switch]) -> Node:
        """A switched node with its slots in place of its comparisons."""
        c = parts[0].construct
        b = [_slot(self.reads[s.id]) for s in parts]
        if c in ("equal", "not_equal", "mod"):
            # Read as the engine reads them: `equal` and `not_equal` within its
            # tolerance, and `%` as fmod, whose quotient trunc(a/m) misses where
            # a/m rounds up to a whole number (1 % 0.1).
            self.held_probe[parts[0].id] = _read_probe(c, _with_children(node, kids))
        if c in _TWO_STATE:
            s = parts[0]
            if c == "compare":
                a, z = kids
                op = node.op  # type: ignore[attr-defined]
                if op in (">", ">="):
                    self.held_g[s.id] = _minus(a, z)
                elif op in ("<", "<="):
                    self.held_g[s.id] = _minus(z, a)
                else:
                    self.held_g[s.id] = _minus(a, z)
            elif c in ("equal", "not_equal"):
                self.held_g[s.id] = _minus(kids[0], kids[1])
            return b[0]
        if c in _VALUED:
            s = parts[0]
            if c == "roundn":
                # Match ExprTk / bngsim_roundn digit clamping: clamp(0, floor(n), 16).
                clamped_n = Func("clamp", (Num("0"), Func("floor", (kids[1],)), Num("16")))
                self.held_g[s.id] = Arith("*", kids[0], Arith("^", Num("10"), clamped_n))
            else:
                self.held_g[s.id] = kids[0]
            return b[0]
        if c == "frac":
            self.held_g[parts[0].id] = kids[0]
            return Arith("-", kids[0], b[0])
        if c == "mod":
            self.held_g[parts[0].id] = Arith("/", kids[0], kids[1])
            return Arith("-", kids[0], Arith("*", b[0], kids[1]))
        if c == "inrange":
            lo, v, hi = kids
            self.held_g[parts[0].id] = _minus(v, lo)
            self.held_g[parts[1].id] = _minus(hi, v)
            return Arith("*", b[0], b[1])
        if c == "abs":
            (u,) = kids
            s = parts[0]
            self.held_g[s.id] = u
            sides = [u, Neg(u)]
            for side in self.past_marks.get(s.id, ()):
                sides[side] = _iff(_past(">=", side, u), _ZERO, sides[side])
            return _iff(b[0], sides[0], sides[1])
        if c in ("max", "min"):
            head = kids[0]
            for k, s in enumerate(parts):
                nxt = kids[k + 1]
                g = _minus(head, nxt) if c == "max" else _minus(nxt, head)
                self.held_g[s.id] = g
                sides = [head, nxt]
                for side in self.past_marks.get(s.id, ()):
                    sides[side] = self._clamped(s, side, sides[side], g)
                head = _iff(b[k], sides[0], sides[1])
            return head
        if c == "clamp":
            lo, v, hi = kids
            g0, g1 = _minus(v, lo), _minus(hi, v)
            self.held_g[parts[0].id] = g0
            self.held_g[parts[1].id] = g1
            inner = [v, hi]
            for side in self.past_marks.get(parts[1].id, ()):
                inner[side] = self._clamped(parts[1], side, inner[side], g1)
            outer = [_iff(b[1], inner[0], inner[1]), lo]
            for side in self.past_marks.get(parts[0].id, ()):
                outer[side] = self._clamped(parts[0], side, outer[side], g0)
            return _iff(b[0], outer[0], outer[1])
        if c == "iclamp":
            lo, v, hi = kids
            self.held_g[parts[0].id] = _minus(v, lo)
            self.held_g[parts[1].id] = _minus(hi, v)
            self.held_g[parts[2].id] = _minus(Arith("+", lo, hi), Arith("*", Num("2"), v))
            return _iff(Arith("*", b[0], b[1]), _iff(b[2], lo, hi), v)
        if c == "table":
            if isinstance(node, TableFunction):
                idx_node: Node = kids[0] if kids else Time()
            else:
                assert isinstance(node, Call)
                t = self.tables[node.name]
                idx_node = Time() if t.index is None else Sym(t.index)
            self.held_g[parts[0].id] = idx_node
            return self._held_table(node, kids, b[0])
        raise HeldCopyError(f"no held form for a switch on {c}")

    def _held_table(self, node: Node, kids: list[Node], b: Node) -> Node:
        """A table read as its piece numbered ``b``: how many of the knots it
        breaks at its index has passed (:func:`table_breaks`), as
        ``TableFunction::evaluate_at`` reads it."""
        x, xs, ys, step = _table_data(node, self.tables)
        if isinstance(node, TableFunction) and kids:
            x = kids[0]
        breaks = table_breaks(node, self.tables)
        pieces: list[Node] = [ys[0]]
        for j, k in zip(breaks, breaks[1:], strict=False):
            if step:
                pieces.append(ys[j])
            else:
                frac = Arith("/", Arith("-", x, xs[j]), Arith("-", xs[k], xs[j]))
                pieces.append(Arith("+", ys[j], Arith("*", frac, Arith("-", ys[k], ys[j]))))
        if breaks:
            pieces.append(ys[-1])
        # A b that is not a number passes no test, and falls through to itself.
        pieces[0] = _iff(Compare("<", b, Num("0.5")), pieces[0], b)
        return _by_halves(pieces, lambda j: Compare(">=", b, Num(f"{j - 0.5}")))

    # ── D8 ──

    def _clamp_arms(self, node: Node, deciders: list[tuple[Switch, int]]) -> Node:
        """An ``if`` whose arms a marked comparison picks, each marked arm read
        at the surface while the state is past it."""
        assert isinstance(node, If)
        cond, then, otherwise = node.cond, node.then, node.otherwise
        for s, pol in deciders:
            marked = self.past_marks.get(s.id)
            if not marked:
                continue
            g = self.held_g.get(s.id)
            if g is None or s.holds not in (">", ">="):
                raise HeldCopyError(
                    f"switch {s.id} ({to_exprtk(s.node)!r} in {s.owner!r}) is marked "
                    "not finite past its surface, but has no side past it"
                )
            if pol == 0:
                # The arm either side may pick: the state is past the side the
                # slot holds.
                b = _slot(self.reads[s.id])
                past = _iff(b, _past(s.holds, 0, g), _past(s.holds, 1, g))
                then = _iff(past, self._put(s, (0, 1), then, g), then)
                otherwise = _iff(past, self._put(s, (0, 1), otherwise, g), otherwise)
                continue
            for side in sorted(marked):
                takes_then = (side == 0) == (pol > 0)
                quiet = self.table.quiet.get((s.id, side))
                past = _past(s.holds, side, g) if quiet is None else _at_or_past(side, g)
                if takes_then:
                    then = _iff(past, self._put(s, (side,), then, g, quiet), then)
                else:
                    otherwise = _iff(past, self._put(s, (side,), otherwise, g, quiet), otherwise)
        return If(cond, then, otherwise)

    def _clamped(self, s: Switch, side: int, value: Node, g: Node) -> Node:
        return _iff(_past(s.holds, side, g), self._put(s, (side,), value, g), value)

    def _put(
        self,
        s: Switch,
        sides: tuple[int, ...],
        arm: Node,
        g: Node,
        quiet: QuietParts | None = None,
    ) -> Node:
        """``arm``, switch ``s``'s branch on ``sides``, read on its surface:
        the quantities ``g`` reads put where ``g`` is 0 (:meth:`_solve`). The
        operations the table marks on those sides are read at the edge of
        their domain there, which is the value the branch approaches on its
        own side: the surface is put only to rounding, and ``sqrt`` of an ulp
        below 0 is no number.

        The branch's ``quiet`` parts, not finite on the surface as written,
        read their limit there, 0, or, for one that is only bounded, are left
        as written. Then a residual that cannot be solved leaves the rest as it
        is."""
        texts: set[str] = set()
        for side in sides:
            texts |= self.past_texts.get((s.id, side), set())
        try:
            values = self._solve(s, g)
        except HeldCopyError:
            if quiet is None:
                raise
            values = {}
        out = self._substitute(s, arm, values, texts, g, quiet)
        if len(to_exprtk(out)) > _MAX_PUT_TEXT:
            raise HeldCopyError(
                f"switch {s.id}'s branch on its surface ({to_exprtk(s.node)!r} in "
                f"{s.owner!r}) is longer than {_MAX_PUT_TEXT} characters written out"
            )
        return out

    def _func_moves(self, name: str, seen: frozenset[str] = frozenset()) -> bool:
        """Whether function ``name``'s held body reads anything a run moves
        between crossings (time, an observable or a species): a function like
        ``st() = if(Tobs < 10, on, on2)`` reads only parameters and its branch
        slot in the held copy, so it stays constant between crossings."""
        if name in seen or name in self.opening:
            return True
        if name not in self.function_text:
            return False
        tree = self.final(name)
        slots = {sl.name for sl in self.slots.values()}
        stack = [tree]
        while stack:
            n = stack.pop()
            if isinstance(n, Time):
                return True
            if isinstance(n, TableFunction) and n.index is None:
                return True
            if _is_name(n) and n.name not in slots:
                if n.name in self.function_text:
                    if self._func_moves(n.name, seen | {name}):
                        return True
                elif n.name not in self.parameters:
                    return True
            stack.extend(n.children)
        return False

    def _leaves(self, g: Node) -> set[tuple]:
        """The quantities a residual reads that a run moves: names that are
        not parameters (nor slots, nor functions whose held body reads only
        parameters and slots, which hold between crossings), and time."""
        slots = {sl.name for sl in self.slots.values()}
        out: set[tuple] = set()
        stack = [g]
        while stack:
            n = stack.pop()
            if isinstance(n, Time):
                out.add(("time",))
            elif _is_name(n) and n.name not in slots:
                if n.name in self.function_text:
                    if self._func_moves(n.name):
                        out.add(("name", n.name))
                elif n.name not in self.parameters:
                    out.add(("name", n.name))
            stack.extend(n.children)
        return out

    def _solve(self, s: Switch, g: Node) -> dict[tuple, Node]:
        """Where the quantities ``g`` reads are put to make it 0: the state's
        projection on the surface, along the residual's gradient. With one
        quantity, the value that makes ``g`` 0 (a species clamped). With more,
        each moves by its coefficient's share, ``L_i - a_i*g/sum(a_j^2)``, so
        ``g`` must be affine in them. Time is moved only where it is all ``g``
        reads: a surface that reads the state is reached by moving the state."""
        leaves = self._leaves(g)
        if len(leaves) > 1:
            leaves.discard(("time",))
        if not leaves:
            raise HeldCopyError(
                f"switch {s.id}'s branch is marked not finite past its surface, and its "
                f"residual {to_exprtk(g)!r} (in {s.owner!r}) reads nothing a run moves, "
                "so the held copy cannot put the branch on the surface"
            )
        order = sorted(leaves)
        forms = {}
        for leaf in order:
            form = _affine(g, leaf)
            if form is None or (len(order) > 1 and form[0] is not None and self._leaves(form[0])):
                raise HeldCopyError(
                    f"switch {s.id}'s branch is marked not finite past its surface, and its "
                    f"residual {to_exprtk(g)!r} (in {s.owner!r}) is not affine in "
                    f"{_leaf_text(leaf)}, so the held copy cannot put the branch on the surface"
                )
            forms[leaf] = form
        if all(a is None for a, _ in forms.values()):
            raise HeldCopyError(
                f"switch {s.id}'s residual {to_exprtk(g)!r} does not move with "
                f"{' or '.join(_leaf_text(leaf) for leaf in order)}"
            )
        if len(order) == 1:
            (leaf,) = order
            a, c = forms[leaf]
            assert a is not None  # a residual that does not move with it is refused above
            if c is None:
                return {leaf: _ZERO}
            return {leaf: _neg(c) if a == _ONE else _neg(Arith("/", c, a))}
        moving = [(leaf, a) for leaf, (a, _) in forms.items() if a is not None]
        squares = [a if a == _ONE else Arith("*", a, a) for _, a in moving]
        norm = squares[0]
        for sq in squares[1:]:
            norm = Arith("+", norm, sq)
        share = Arith("/", g, norm)
        out: dict[tuple, Node] = {}
        for leaf, a in moving:
            here = Sym(leaf[1])
            out[leaf] = Arith("-", here, share if a == _ONE else Arith("*", a, share))
        return out

    def _substitute(
        self,
        s: Switch,
        arm: Node,
        values: dict[tuple, Node],
        texts: AbstractSet[str] = frozenset(),
        g: Node | None = None,
        quiet: QuietParts | None = None,
    ) -> Node:
        """``arm`` with each quantity in ``values`` put at its value: in it,
        and in every function it reads that reads one, put in whole. For an
        observable of one species, every observable of that species moves
        with it. An operation written as one of ``texts`` has its argument
        held in its domain (:func:`_in_domain`). Where the arm holds ``g``
        itself, which ``values`` make 0, it reads 0; so does a part of
        ``quiet`` that goes to 0. One that is only bounded stays as written."""
        shifts: dict[str, list[Node]] = {}
        for leaf, value in values.items():
            if leaf[0] != "name" or leaf[1] not in self.observables:
                continue
            entries = self.observables[leaf[1]]
            if len(entries) != 1 or entries[0][1] == 0:
                continue
            sp, w = entries[0]
            shift = Arith("-", value, Sym(leaf[1]))
            for o, es in self.observables.items():
                if ("name", o) in values:
                    continue
                for sp2, w2 in es:
                    if sp2 == sp and w2 != 0:
                        ratio = w2 / w
                        shifts.setdefault(o, []).append(
                            shift if ratio == 1 else Arith("*", _number(ratio), shift)
                        )
        moved: dict[str, Node] = {}
        for o, parts in shifts.items():
            total: Node = Sym(o)
            for part in parts:
                total = Arith("+", total, part)
            moved[o] = total
        reads = self._reading(frozenset(values), frozenset(moved))
        if quiet is not None:
            reads |= quiet.opened
        memo: dict[str, Node] = {}

        def put(tree: Node, opening: frozenset[str]) -> Node:
            def visit(n: Node, _p, kids: list[Node], _a) -> Node:
                if n == g:
                    return _ZERO
                if quiet is not None:
                    _, text = self.written.get(id(n), (n, None))
                    text = to_exprtk(n) if text is None else text
                    if text in quiet.zero:
                        return _ZERO
                    if text in quiet.bounded:
                        return n
                if isinstance(n, Time) and ("time",) in values:
                    return values[("time",)]
                if _is_name(n):
                    if ("name", n.name) in values:
                        return values[("name", n.name)]
                    if n.name in moved:
                        return moved[n.name]
                    if n.name in reads:
                        if n.name in opening:
                            raise HeldCopyError(
                                f"function {n.name!r} reads itself, so switch {s.id}'s branch "
                                "cannot be put on its surface"
                            )
                        if n.name not in memo:
                            memo[n.name] = put(self.final(n.name), opening | {n.name})
                        return memo[n.name]
                if texts and _GUARDED(n) and to_exprtk(n) in texts:
                    return _in_domain(n, kids)
                return _with_children(n, kids)

            return _rebuild(tree, visit)

        return put(arm, frozenset())

    def _reading(self, leaves: frozenset[tuple], moved: frozenset[str]) -> frozenset[str]:
        """The functions whose bodies read one of ``leaves`` or a moved
        observable, in them or through other functions."""
        timed = ("time",) in leaves
        named = {leaf[1] for leaf in leaves if leaf[0] == "name"} | set(moved)
        direct: dict[str, set[str]] = {}
        hit: set[str] = set()
        for name in self.function_text:
            body = self.body(name)
            if body is None:
                continue
            names: set[str] = set()
            stack = [body]
            reads_leaf = False
            while stack:
                n = stack.pop()
                if (
                    isinstance(n, Time)
                    and timed
                    or isinstance(n, TableFunction)
                    and n.index is None
                    and timed
                ):
                    reads_leaf = True
                elif _is_name(n):
                    if n.name in named:
                        reads_leaf = True
                    names.add(n.name)
                    t = self.tables.get(n.name)
                    if t is not None and (
                        (t.index is None and timed) or (t.index is not None and t.index in named)
                    ):
                        reads_leaf = True
                stack.extend(n.children)
            direct[name] = names
            if reads_leaf:
                hit.add(name)
        # Close over the functions that read one that reads it.
        changed = True
        while changed:
            changed = False
            for name, names in direct.items():
                if name not in hit and names & hit:
                    hit.add(name)
                    changed = True
        return frozenset(hit)


def _GUARDED(n: Node) -> bool:
    """An operation finite where its argument is 0 and no number past it,
    which contract D8 may read on a surface put only to rounding."""
    if isinstance(n, Func):
        return n.name in ("sqrt", "root", "acos", "asin", "acosh", "pow")
    return isinstance(n, Arith) and n.op == "^"


def _in_domain(n: Node, kids: list[Node]) -> Node:
    """Operation ``n`` with its argument, ``kids[0]``, held at the edge of its
    domain: 0 for a root or a power that is not whole, [-1, 1] for ``acos``
    and ``asin``, 1 for ``acosh``."""
    w = kids[0]

    def floor_at(edge: Node) -> Node:
        return _iff(Compare("<", w, edge), edge, w)

    if isinstance(n, Func) and n.name in ("acos", "asin"):
        held = _iff(Compare("<", w, Neg(_ONE)), Neg(_ONE), _iff(Compare(">", w, _ONE), _ONE, w))
    elif isinstance(n, Func) and n.name == "acosh":
        held = floor_at(_ONE)
    else:
        held = floor_at(_ZERO)
    return _with_children(n, [held, *kids[1:]])


def _leaf_text(leaf: tuple) -> str:
    return "time" if leaf == ("time",) else repr(leaf[1])


def _affine(tree: Node, leaf: tuple) -> tuple[Node | None, Node | None] | None:
    """``tree`` as ``a*L + c``, with ``a`` and ``c`` free of ``L`` (``None``
    for 0), or ``None`` where it is not affine in ``L``."""

    def is_leaf(n: Node) -> bool:
        if isinstance(n, Time):
            return leaf == ("time",)
        return _is_name(n) and leaf == ("name", n.name)

    def free(n: Node) -> bool:
        stack = [n]
        while stack:
            m = stack.pop()
            if is_leaf(m):
                return False
            stack.extend(m.children)
        return True

    def add(x: Node | None, y: Node | None, op: str) -> Node | None:
        if y is None:
            return x
        if x is None:
            return y if op == "+" else Neg(y)
        return Arith(op, x, y)

    def mul(x: Node | None, y: Node) -> Node | None:
        return None if x is None else (y if x == _ONE else Arith("*", x, y))

    def go(n: Node) -> tuple[Node | None, Node | None] | None:
        if is_leaf(n):
            return _ONE, None
        if free(n):
            return None, n
        if isinstance(n, Neg):
            r = go(n.operand)
            if r is None:
                return None
            return (None if r[0] is None else _neg(r[0])), (None if r[1] is None else _neg(r[1]))
        if isinstance(n, Arith):
            if n.op in ("+", "-"):
                left, right = go(n.left), go(n.right)
                if left is None or right is None:
                    return None
                return add(left[0], right[0], n.op), add(left[1], right[1], n.op)
            if n.op == "*":
                if free(n.left):
                    r = go(n.right)
                    if r is None:
                        return None
                    return mul(r[0], n.left), mul(r[1], n.left)
                if free(n.right):
                    r = go(n.left)
                    if r is None:
                        return None
                    return mul(r[0], n.right), mul(r[1], n.right)
                return None
            if n.op == "/" and free(n.right):
                r = go(n.left)
                if r is None:
                    return None
                return (
                    None if r[0] is None else Arith("/", r[0], n.right),
                    None if r[1] is None else Arith("/", r[1], n.right),
                )
        return None

    return go(tree)


def _read_probe(construct: str, node: Node) -> Node:
    """The ``b`` of an ``equal``, ``not_equal`` or ``%`` with the operands of
    ``node``, as the engine evaluates that construct."""
    if construct != "mod":
        return node
    a, m = node.children
    q = Arith("/", Arith("-", a, Arith("%", a, m)), m)
    return Func("round", (q,))


def _stands_for(s: Switch) -> Node | None:
    """What switch ``s``'s slot stands for in the model as loaded: a comparison
    where it holds 1 or 0, and a value where it holds one. ``None`` for a table's
    piece, which is no value a model writes."""
    node, c = s.node, s.construct
    if c in _VALUED or isinstance(node, Compare):
        return node
    if c == "table":
        return None
    if c == "frac":
        return Func("trunc", (node.children[0],))
    if c == "mod":
        return Func("trunc", (Arith("/", *node.children),))
    if c == "truth":
        return Compare("!=", node, _ZERO)
    if c in ("equal", "not_equal"):
        return Compare("==" if c == "equal" else "!=", *node.children)
    return Compare(s.holds, s.residual, _ZERO)


def _probe(s: Switch, parts: list[Switch], tables: dict[str, TableSpec]) -> str:
    """The text whose value at a state is switch ``s``'s ``b`` there, read on
    the model as loaded."""
    node = s.node
    c = s.construct
    if c == "truth":
        return to_exprtk(If(node, _ONE, _ZERO))
    if c == "compare" or c in _VALUED:
        return to_exprtk(node)
    if c in ("equal", "not_equal", "mod"):
        return to_exprtk(_read_probe(c, node))
    assert isinstance(node, (Func, Arith, Call, TableFunction))
    if c == "frac":
        return to_exprtk(Func("trunc", (node.children[0],)))
    if c in ("max", "min"):
        args = node.children
        k = s.part
        head = args[0] if k == 0 else Func(c, tuple(args[: k + 1]))
        nxt = args[k + 1]
        # std::max(a, b) is b where a < b; std::min(a, b) is b where b < a.
        less = Compare("<", head, nxt) if c == "max" else Compare("<", nxt, head)
        return to_exprtk(If(less, _ZERO, _ONE))
    if c == "abs":
        return to_exprtk(If(Compare("<", node.children[0], _ZERO), _ZERO, _ONE))
    if c in ("clamp", "inrange"):
        lo, v, hi = node.children
        cmp = Compare("<", v, lo) if s.part == 0 else Compare(">", v, hi)
        return to_exprtk(If(cmp, _ZERO, _ONE))
    if c == "iclamp":
        lo, v, hi = node.children
        if s.part == 0:
            return to_exprtk(If(Compare("<=", v, lo), _ZERO, _ONE))
        if s.part == 1:
            return to_exprtk(If(Compare(">=", v, hi), _ZERO, _ONE))
        two_v = Arith("*", Num("2"), v)
        return to_exprtk(If(Compare("<=", two_v, Arith("+", hi, lo)), _ONE, _ZERO))
    if c == "table":
        return to_exprtk(table_piece(node, _table_data(node, tables)[0], tables))
    raise HeldCopyError(f"no probe for a switch on {c}")


def _same_condition(switches: Sequence[Switch]) -> dict[int, int]:
    """By switch, the first of ``switches`` that is the same condition written
    again, itself where there is none before it (issue #2059).

    Models write one selection in many functions: SIR_v4's four parameters
    each pick their year by ``if(t < 365, ..., if(t < 730, ...))``. All the
    copies have one slot, so a law that reads the four functions has a case a
    year, as the model has, and not one a combination of years. Split a
    combination at a time, that law has more cases than
    :func:`bngsim._codegen._slot_cells` will split, and its derivative cannot
    be written. And a run works each crossing out once: BIOMD0000000412 writes
    two conditions 54 times each, and one of them turns every hour.

    A switch the rates read and one that only outputs read are kept apart,
    since a run restarts at the crossings of the first alone. So are a jump and
    a bend: on its threshold a jump keeps the value its condition gives, and a
    bend can be put on the other side."""
    first: dict[tuple, int] = {}
    return {
        s.id: first.setdefault(
            (s.where, s.in_rhs, s.kind, s.construct, s.part, to_exprtk(s.node)), s.id
        )
        for s in switches
    }


def _fresh(base: str, taken: set[str]) -> str:
    name = base
    while name in taken:
        name += "_"
    taken.add(name)
    return name


def _held_triggers(
    text: ModelText, table: SwitchTable, symbols: AbstractSet[str], taken: set[str]
) -> tuple[list[Slot], list[tuple[int, str]]]:
    """The slots of the comparisons of a counter clock in the triggers the
    held engine roots, and those triggers' texts with the slots in their
    place, by event index (issue #2375).

    A trigger that reads the state as well as a clock (``c > 5 && X > 1``) is
    rooted, and read on the integrated state, where the clock sits a rounding
    error off its schedule. Its ``c > 5`` would turn a few doubles away from
    where the schedule has it turn, and from where a trigger on ``c > 5``
    alone fires, so two events the model fires in one batch would fire in
    two. Contract D7: a clock switch, once scheduled, is not read again. The
    slot holds the comparison's side as the schedule has it, and the plan
    sets it where a trigger on the comparison alone turns.

    Held are the inequalities of a trigger that is no comparison itself,
    with a comparison of the state in it, that read a counter clock and
    nothing of a function or derived parameter, with no switch inside them.
    An equality is left to the root finder: it holds at its crossing alone,
    so the side after it is not the other side of the side before. A
    sensitivity run refuses such a trigger, so no column moves these slots."""
    by_owner: dict[str, list[Switch]] = {}
    for s in table:
        if s.where == "event trigger":
            by_owner.setdefault(s.owner, []).append(s)
    labels = [e.id or f"event {k}" for k, e in enumerate(text.events)]
    bodies = frozenset(n for n, _ in text.functions) | frozenset(
        n for n, t in text.parameters if t
    )
    slots: list[Slot] = []
    texts: list[tuple[int, str]] = []
    for k, e in enumerate(text.events):
        sws = by_owner.get(labels[k], [])
        if not e.trigger or labels.count(labels[k]) != 1:
            continue
        if not any(s.reads == "state" for s in sws):
            continue
        tree = parse(e.trigger, symbols=symbols)
        if isinstance(tree, Compare):
            continue
        nodes = _paths(tree)
        held: dict[tuple[int, ...], Slot] = {}
        for s in sws:
            if s.construct != "compare" or s.holds not in (">", ">=") or s.reads != "clock":
                continue
            if any(o is not s and o.path[: len(s.path)] == s.path for o in sws):
                continue
            if any(
                isinstance(n, (Call, TableFunction)) or (isinstance(n, Sym) and n.name in bodies)
                for n, _ in _paths(s.node).values()
            ):
                continue
            node, _ = nodes[s.path]
            if to_exprtk(node) != to_exprtk(s.node):
                raise HeldCopyError(
                    f"switch {s.id} of the trigger of {s.owner!r} is not at its path in "
                    "the text as parsed again"
                )
            held[s.path] = Slot(
                switch=s.id,
                name=_fresh(f"{SLOT_PREFIX}{s.id}", taken),
                construct=s.construct,
                owner=s.owner,
                probe=to_exprtk(s.node),
            )
        if not held:
            continue

        def visit(node: Node, path: tuple[int, ...], kids: list[Node], _anc, held=held) -> Node:
            got = held.get(path)
            return _slot(got.name) if got is not None else _with_children(node, kids)

        slots.extend(held.values())
        texts.append((k, to_exprtk(_rebuild(tree, visit))))
    return slots, texts


# ─── The held model ───────────────────────────────────────────────────────────


class HeldModel:
    """A model whose switches read a branch vector, beside the model it was
    made from. ``model`` is the held copy, a :class:`bngsim.Model`; ``slots``
    are its branch slots, in the order :meth:`set_branches` takes them."""

    def __init__(
        self,
        model,
        held_core,
        table: SwitchTable,
        slots,
        refusals,
        live_core,
        held_residuals: dict[int, Node] | None = None,
        held_probes: dict[int, Node] | None = None,
        event_probes: Sequence[int] = (),
        event_probe_texts: Sequence[str] = (),
        in_rates: AbstractSet[int] = frozenset(),
        first: Mapping[int, int] | None = None,
        edges: Mapping[int, tuple[Edge, ...]] | None = None,
    ):
        from ._model import Model

        self.source = model
        self.table = table
        self.slots: tuple[Slot, ...] = tuple(slots)
        self.refusals: tuple[Refusal, ...] = tuple(refusals)
        self.model = Model(held_core)
        self.model._branch_reads = {
            s.name: reads
            for s in self.slots
            if table[s.switch].where in _HELD_WHERE
            and (reads := _stands_for(table[s.switch])) is not None
        }
        self._live = live_core
        self.held_residuals: dict[int, Node] = dict(held_residuals or {})
        self.held_probes: dict[int, Node] = dict(held_probes or {})
        self.event_probes: tuple[int, ...] = tuple(event_probes)
        self.event_probe_texts: tuple[str, ...] = tuple(event_probe_texts)
        #: The slots the rates of this copy read. Not the inner ``floor`` of
        #: ``floor(floor(time())/24)``: the outer one's slot holds the outer value.
        self.in_rates: frozenset[int] = frozenset(in_rates)
        #: By switch that is a condition written again, the switch that has the slot of both
        #: (:func:`_same_condition`).
        self.copies: dict[int, int] = {s: f for s, f in (first or {}).items() if s != f}
        #: By probe, the switches it reads that can round onto their surfaces (:func:`_edges`).
        self.edges: dict[int, tuple[Edge, ...]] = dict(edges or {})

    def another(self) -> HeldModel:
        """This held model with a copy, and a model its probes read, of its own; what is read off
        the model's texts is shared."""
        new = copy.copy(self)
        new.model = self.model.clone()
        live = self._live
        if len(self.table) or live.n_events or live.n_table_functions:
            new._live = live.clone()
        else:
            # The two hold one text, and no run asks about a switch.
            new._live = new.model._core
        return new

    # ── b ──

    @property
    def branches(self) -> list[float]:
        """The slots' values, in their order."""
        return list(self.model._core._branch_values)

    def set_branches(self, b: Iterable[float]) -> None:
        """Set every slot, in the order of :attr:`slots`."""
        self.model._core._set_branch_values([float(v) for v in b])

    def as_given(self, text: str, core) -> str:
        """``text`` in the words of the model given, whose core is ``core``: each law it quotes
        from the held copy as that model writes it, and any other slot by the comparison it stands
        for. A warning quoted ``k*if(bngsim_branch_0,1,0)*erf(X)``, which no user wrote."""
        if SLOT_PREFIX not in text:
            return text
        own = self.model._core
        given = dict(zip(core.function_names, core.function_expressions, strict=True))
        laws = zip(own.function_names, own.function_expressions, strict=True)
        held = {law: given[n] for n, law in laws if SLOT_PREFIX in law and n in given}
        out = str(text)
        for law in sorted(held, key=len, reverse=True):
            as_written = held[law].replace("\\", r"\\")
            out = re.sub(re.escape(law) + r"(?!\w)", as_written, out)
        probes = {s.name: s.probe for s in self.slots}
        out = re.sub(SLOT_PREFIX + r"\w*", lambda m: probes.get(m[0], m[0]), out)
        return type(text)(out)  # a reason's type says what kind it is

    def live_branches(self, t: float, y: Sequence[float]) -> list[float]:
        """The live ``b`` at a state: each slot's probe read on the model as
        loaded."""
        values = self._live._evaluate_probes(float(t), [float(v) for v in y])
        return list(values[: len(self.slots)])

    def fill(self, t: float, y: Sequence[float]) -> list[float]:
        """Set ``b`` from the live comparisons at a state, and return it."""
        b = self.live_branches(t, y)
        self.set_branches(b)
        return b

    def set_param(self, name: str, value: float) -> None:
        """Set a parameter on the held copy and on the model the probes read."""
        self.model.set_param(name, value)
        self._live.set_param(name, float(value))

    # ── Reading the copy ──

    def check(self, t: float, y: Sequence[float], flows: Sequence[float] | None = None) -> None:
        """Refuse, by name, a branch held where the table marks it not finite
        (contract D8): ``SimulationError`` with code
        ``solver.branch_not_finite``. A branch not finite on its surface is
        refused while the state is past it, and on it where ``flows``, the
        right-hand side, are not all finite. A branch read at its surface
        past it is refused there only where ``flows``, the right-hand side,
        are not all finite.

        When the state sits on a surface and the right-hand side is not finite,
        the refusal names the switch whose branch actually caused the
        non-finite value, not merely the first switch sitting on its surface
        (PR #2302 review, #2055)."""
        if not self.refusals:
            return
        late = flows is not None and not all(math.isfinite(v) for v in flows)
        b = self.branches
        values = None
        late_hits: list[tuple[Refusal, int, float]] = []
        for r in self.refusals:
            if not r.on_surface and not late:
                continue
            side = 0 if b[r.slot] != 0 else 1
            if side != r.side:
                continue
            if values is None:
                values = self._live._evaluate_probes(float(t), [float(v) for v in y])
            g = values[r.probe]
            if r.on_surface:
                past = (side == 0 and g < 0) or (side == 1 and g > 0)
                if past:
                    raise self._refusal(r, side, t, g)
                if g == 0 and late:
                    late_hits.append((r, side, g))
            elif side == 0:
                if g <= 0 if r.holds == ">" else g < 0:
                    late_hits.append((r, side, g))
            else:
                if g > 0 if r.holds == ">" else g >= 0:
                    late_hits.append((r, side, g))
        if not late_hits:
            return
        # Isolate the switch whose held branch actually gave the non-finite RHS.
        y_list = [float(v) for v in y]
        t_f = float(t)
        core = self.model._core
        try:
            # First: does flipping a single candidate make the RHS finite?
            for r, side, g in late_hits:
                trial = list(b)
                trial[r.slot] = 0.0 if b[r.slot] != 0 else 1.0
                core._set_branch_values(trial)
                if all(math.isfinite(v) for v in core._eval_rhs(t_f, y_list)):
                    raise self._refusal(r, side, t, g)
            # Second: if multiple branches are simultaneously non-finite, keep
            # only one candidate on its marked side and flip the others away.
            if len(late_hits) > 1:
                for r, side, g in late_hits:
                    trial = list(b)
                    for other, _, _ in late_hits:
                        if other.slot != r.slot:
                            trial[other.slot] = 0.0 if b[other.slot] != 0 else 1.0
                    core._set_branch_values(trial)
                    if not all(math.isfinite(v) for v in core._eval_rhs(t_f, y_list)):
                        raise self._refusal(r, side, t, g)
        finally:
            core._set_branch_values(b)
        r, side, g = late_hits[0]
        raise self._refusal(r, side, t, g)

    def _refusal(self, r: Refusal, side: int, t: float, g: float) -> SimulationError:
        s = self.table[r.switch]
        branch = (
            f"The branch of {s.owner!r} that switch {s.id} holds ({to_exprtk(s.node)!r}, "
            f"the side where {'it holds' if side == 0 else 'it does not hold'})"
        )
        if r.on_surface:
            why = (
                f"{branch} is not finite on its surface, where {r.text!r} is not a number, "
                f"and the state at t = {t:g} is on or past that surface (residual {g:.6g})."
            )
        else:
            why = (
                f"{branch} is read on its surface while the state is past it, and is not "
                f"finite there either: {r.text!r} is not a number at the surface, so the "
                f"right-hand side at t = {t:g} is not (residual {g:.6g})."
            )
        return SimulationError(
            why,
            code="solver.branch_not_finite",
            details={
                "switch": s.id,
                "side": side,
                "owner": s.owner,
                "operation": r.text,
                "on_surface": r.on_surface,
                "t": float(t),
                "residual": float(g),
            },
        )

    def rhs(self, t: float, y: Sequence[float]) -> list[float]:
        """The held copy's right-hand side at a state, with ``b`` as set,
        refused as :meth:`check` says."""
        self.check(t, y)
        flows = list(self.model._core._eval_rhs(float(t), [float(v) for v in y]))
        self.check(t, y, flows)
        return flows


def _trigger_probe(trigger: str, symbols: frozenset[str]) -> str:
    """1 where an event's ``trigger`` holds, and 0 elsewhere."""
    if not trigger:
        return "0"
    # A trigger holds where it is past 0.5. A value by itself (`at (w)`) at -1 does
    # not, and an `if` would take it for true.
    return to_exprtk(If(Compare(">", parse(trigger, symbols=symbols), _HALF), _ONE, _ZERO))


def _read_by_rates(text: ModelText, bodies: Mapping[str, str]) -> set[str]:
    """Every name the reactions' rates read, through the texts ``bodies`` gives by name."""
    return _read_by({name for r in text.reactions for name in r.rate}, text, bodies)


def _read_by(todo: set[str], text: ModelText, bodies: Mapping[str, str]) -> set[str]:
    """``todo`` and every name those read, through the texts ``bodies`` gives
    by name and the tables' indexes."""
    indexes = {f"tfun_{t.name}": t.index or "" for t in text.tables}
    read: set[str] = set()
    while todo:
        read |= todo
        found = (_NAME_TEXT.findall(bodies.get(n) or indexes.get(n, "")) for n in todo)
        todo = set().union(*found) - read
    return read


#: An operation whose value can come nearer a limit than a double can tell, as its text shows it.
_NEARS_A_LIMIT = re.compile(
    r"\^|\b(?:acot|atan2?|cosh|coth|csch|erfc?|exp|expm1|ncdf|pow|root|sech|sinh|sqrt|tanh)\s*\("
)


def _edges(
    text: ModelText,
    table: SwitchTable,
    slots: Sequence[Slot],
    first_trigger: int,
    bodies: Mapping[str, str],
    probes: list[str],
) -> dict[int, tuple[Edge, ...]]:
    """By probe of a slot or an event's trigger, the switches of the time it reads that can round
    onto their surfaces, where a comparison says nothing: ``exp(-time) > 0`` holds at every time,
    and is false past 745, where the exponential rounds to 0. Appends their residuals to
    ``probes``."""
    near = {n for n, t in bodies.items() if _NEARS_A_LIMIT.search(t)}
    found: dict[int, Edge] = {}
    of_event: dict[str, list[Edge]] = {}
    for s in table:
        if s.reads not in ("time", "clock"):
            continue
        g = to_exprtk(s.residual)
        if not _NEARS_A_LIMIT.search(g):
            names = frozenset(_NAME_TEXT.findall(g)) if near else frozenset()
            if near.isdisjoint(names) and near.isdisjoint(_read_by(set(names), text, bodies)):
                continue
        # Its sides are read each on its own: 1 - (1 + exp(-time)) is compiled to -exp(-time),
        # which is not 0 where the two sides are one double.
        r = s.residual
        apart = s.surfaces == "zero" and isinstance(r, Arith) and r.op == "-"
        texts = [to_exprtk(c) for c in r.children] if apart else [g]
        found[s.id] = Edge(tuple(range(len(probes), len(probes) + len(texts))), s)
        probes.extend(texts)
        if s.where == "event trigger":
            of_event.setdefault(s.owner, []).append(found[s.id])
    out: dict[int, tuple[Edge, ...]] = {}
    out |= {k: (found[s.switch],) for k, s in enumerate(slots) if s.switch in found}
    for k, e in enumerate(text.events):
        if edges := of_event.get(e.id or f"event {k}"):
            out[first_trigger + k] = tuple(edges)
    return out


def _refuse_names(
    text: ModelText, symbols: AbstractSet[str], function_text: Mapping[str, str]
) -> None:
    """Refuses a name that the copy's own text would read as something else,
    and a table that is its own index."""
    if "if" in symbols:
        raise HeldCopyError("it has a symbol named 'if', which the copy writes its branches with")
    for t in text.tables:
        if t.index is None or t.index not in function_text:
            continue
        if f"tfun_{t.name}" in _read_by({t.index}, text, function_text):
            raise HeldCopyError(
                f"the index of table function {t.name!r}, {t.index!r}, reads the table "
                "itself, so no order works them out"
            )


def _refusals(
    table: SwitchTable, build: _Build, index: Mapping[int, int], probes: list[str]
) -> list[Refusal]:
    """The refusals: a branch not finite on its surface, held there; and a
    branch read at its surface past it, or by its limits (``table.quiet``),
    where that is not finite either. ``index`` has each switch's slot, and each
    residual read is added to ``probes``."""
    out: list[Refusal] = []
    residual_probe: dict[int, int] = {}
    seen: set[tuple[int, int, bool]] = set()
    for m in table.marks:
        if m.switch not in index:
            continue
        on_surface = m.on_surface and (m.switch, m.side) not in table.quiet
        if not on_surface and m.side not in build.past_marks.get(m.switch, ()):
            continue
        if (m.switch, m.side, on_surface) in seen:
            continue
        seen.add((m.switch, m.side, on_surface))
        if m.switch not in residual_probe:
            residual_probe[m.switch] = len(probes)
            probes.append(to_exprtk(table[m.switch].residual))
        out.append(
            Refusal(
                m.switch,
                m.side,
                index[m.switch],
                residual_probe[m.switch],
                m.owner,
                m.text,
                on_surface=on_surface,
                holds=table[m.switch].holds,
            )
        )
    return out


def held_model(model, as_written: AbstractSet[int] = frozenset()) -> HeldModel:
    """The held copy of a loaded :class:`bngsim.Model`. Raises
    :class:`HeldCopyError` where a D8 branch cannot be put on its surface.
    The switches numbered in ``as_written`` get no slot: the copy reads them as
    the model does."""
    core = model._core
    text = ModelText.of(model)
    table = read_switches(text)
    parameters = frozenset(n for n, _ in text.parameters)
    function_text = dict(text.functions)
    derived_text = {n: t for n, t in text.parameters if t and n not in function_text}
    observables = dict(text.observables)
    symbols = parameters | frozenset(observables) | frozenset(function_text)
    tables = {f"tfun_{t.name}": t for t in text.tables}
    _refuse_names(text, symbols, function_text)

    taken = set(parameters) | set(observables) | set(function_text) | set(text.species)
    build = _Build(
        text=text,
        table=table,
        symbols=symbols,
        parameters=parameters,
        observables=observables,
        function_text=function_text,
        tables=tables,
    )

    held_switches = [s for s in table if s.where in _HELD_WHERE and s.id not in as_written]
    by_owner: dict[str, list[Switch]] = {}
    for s in held_switches:
        by_owner.setdefault(s.owner, []).append(s)
    first = build.give_slots(held_switches, by_owner, taken)
    slots = list(build.slots.values())
    # A side refused on its surface is never read past it: no clamp.
    refused = {(m.switch, m.side) for m in table.marks if m.on_surface} - set(table.quiet)
    for k, side in table.quiet:
        if k in first:
            build.past_marks.setdefault(k, set()).add(side)
    for m in table.marks:
        if not m.on_surface and m.switch in first and (m.switch, m.side) not in refused:
            build.past_marks.setdefault(m.switch, set()).add(m.side)
            build.past_texts.setdefault((m.switch, m.side), set()).add(m.text)

    for name, switches in by_owner.items():
        where = switches[0].where
        src = function_text[name] if where == "function" else derived_text[name]
        build.owners[name] = _Owner(where, name, src, parse(src, symbols=symbols), switches)
    functions: list[tuple[str, str]] = []
    params: list[tuple[str, str]] = []
    for name, owner in build.owners.items():
        tree = build.final(name)
        (functions if owner.where == "function" else params).append((name, to_exprtk(tree)))

    # The comparisons of a counter clock in a rooted trigger, after the
    # others: their slots mark no branch (issue #2375).
    trigger_slots, triggers = _held_triggers(text, table, symbols, taken)

    probes = [s.probe for s in slots] + [s.probe for s in trigger_slots]
    place = {s.switch: k for k, s in enumerate(slots)}
    refusals = _refusals(table, build, {s: place[f] for s, f in first.items()}, probes)

    # Event trigger probes (issue #2056): appended after slot and refusal
    # probes so scheduled time/clock event triggers can be probed in one batch
    # alongside switch slots on ``live``.
    trigger_probes = [_trigger_probe(ev.trigger, symbols) for ev in text.events]
    first_trigger = len(probes)
    probes.extend(trigger_probes)

    slots.extend(trigger_slots)
    edges = _edges(text, table, slots, first_trigger, {**function_text, **derived_text}, probes)
    held_core = core._held_copy([s.name for s in slots], functions, params, triggers)
    live = core.clone()
    live._set_probes(probes)
    read = _read_by_rates(
        text, {**function_text, **derived_text, **dict(functions), **dict(params)}
    )
    held = HeldModel(
        model,
        held_core,
        table,
        slots,
        refusals,
        live,
        build.held_g,
        build.held_probe,
        range(first_trigger, first_trigger + len(trigger_probes)),
        trigger_probes,
        frozenset(k for k, s in enumerate(slots) if s.name in read),
        first,
        edges,
    )
    # A clone's copy is made anew where its parent has none: one analysis for all of them.
    held.model._output_sens_family = model._output_sens_family
    if functions or params:
        held.model._output_sens_texts = (tuple(functions), tuple(params))
    return held
