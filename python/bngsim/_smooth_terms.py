"""Where a smooth function of the time stands still and then moves (contract G2).

The solver judges a step by the rates it reads at the step's ends. Where the rates stand
still its steps grow, tenfold at a time, and a pulse that is over by the end of one of them
is not seen: a dose of a bell curve at noon each day, ``exp(-((mod(time(), 24) -
12)/0.75)^2)``, was lost on most days of a run, with no error and at every tolerance. A stop
on the pulse's way up puts it at the end of a step, where it is seen.

:mod:`bngsim._crossing_schedule` places the stop of a bell curve, a ``cosh`` or a ``tanh``
of the time itself by a formula. This module places those of every other smooth function of
the time, the clocks and the parameters: one that repeats, by ``mod``, ``floor`` or a sine,
a Hill function or a logistic of the time, a product of two.

A **term** is a part of a rate law that reads the time or a counter clock and no other state
(:func:`terms_in`): an addend, with the factors that move with it. Its values are bounded
over a whole stretch of time at once, by interval arithmetic (``src/smooth_term.cpp``). A
stretch over which it can change by next to nothing holds nothing, and any other is cut up. So
no pulse is too narrow to be found, and nothing is recognized by how it is written. A stop then
goes half way up (or down) each move that follows a stretch the term was slow over, slow next to
the move: a dose on top of a slow rise is found as one on a level is. A term that repeats is read
over one period.

A stop changes nothing but where the solver restarts, so one that was not needed costs a
restart and no more.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, NamedTuple

from bngsim._bngsim_core import _SmoothTerm
from bngsim._expr_tree import (
    CONSTANTS,
    Arith,
    Call,
    Compare,
    Const,
    Delay,
    Func,
    If,
    Logic,
    Neg,
    Node,
    Num,
    Sym,
    TableFunction,
    Time,
)

# ─── A term as a list of operations ───────────────────────────────────────────

_VALUE, _NAME, _T, _DO = "value", "name", "t", "do"
#: The functions and operators a term can hold. ``pow``, ``ln``, ``sum``, ``mul``, ``avg`` and the
#: angles' units are written as others before a term is read (``_normalize_node``), as ``xor``,
#: ``nand``, ``nor`` and ``xnor`` are.
FUNCTIONS = frozenset(_SmoothTerm.functions())
#: What :class:`Time` is called among the names a term reads: the time its plan starts at.
PLANNED_AT = "time()"

#: ``(kind, what, reads)``: each operation after what it reads, and once however often the
#: term reads it.
Op = tuple[str, Any, tuple[int, ...]]


class NoBounds(Exception):
    """A term reads a function the reader has no bounds of."""


def operations(root: Node, t_var: str) -> list[Op]:
    """The operations of a term in ``Sym(t_var)``, the term last."""
    ops: list[Op] = []
    places: dict[Op, int] = {}
    of_node: dict[int, int] = {}
    stack: list[Node] = [root]
    while stack:
        n = stack[-1]
        if id(n) in of_node:
            stack.pop()
            continue
        kids = n.children
        first = [k for k in kids if id(k) not in of_node]
        if first:
            stack += first
            continue
        stack.pop()
        op = _operation(n, tuple(of_node[id(k)] for k in kids), t_var)
        at = places.get(op)
        if at is None:
            at = places[op] = len(ops)
            ops.append(op)
        of_node[id(n)] = at
    # The same operation as an earlier one's can be the term itself only where it is alone.
    return ops[: of_node[id(root)] + 1]


def _operation(n: Node, reads: tuple[int, ...], t_var: str) -> Op:
    if isinstance(n, Num):
        return _VALUE, float(n.value), ()
    if isinstance(n, Const):
        return _VALUE, float(CONSTANTS[n.name]), ()
    if isinstance(n, Time):
        return _NAME, PLANNED_AT, ()
    if isinstance(n, (Sym, Call)) and not reads:
        return (_T, None, ()) if n.name == t_var else (_NAME, n.name, ())
    what = "neg" if isinstance(n, Neg) else "if" if isinstance(n, If) else None
    if isinstance(n, (Arith, Compare, Logic)):
        what = n.op
    elif isinstance(n, Func):
        what = n.name
    if what not in FUNCTIONS:
        raise NoBounds(what or type(n).__name__)
    return _DO, what, reads


def _moving(ops: Sequence[Op]) -> list[bool]:
    """Whether each operation reads the time."""
    out: list[bool] = []
    for kind, _, reads in ops:
        out.append(kind == _T or any(out[k] for k in reads))
    return out


def _alone(ops: Sequence[Op], root: int) -> tuple[Op, ...]:
    """The operations that the one at ``root`` reads, and itself, last."""
    read = {root}
    for k in range(root, -1, -1):
        if k in read:
            read.update(ops[k][2])
    kept = sorted(read)
    place = {k: i for i, k in enumerate(kept)}
    return tuple(
        (kind, what, tuple(place[r] for r in reads))
        for kind, what, reads in (ops[k] for k in kept)
    )


# ─── Which terms can stand still and then move ────────────────────────────────


class _Kind(NamedTuple):
    """What an operation's value is like, but for the steps and kinks, which are switches and
    have stops of their own."""

    #: Its degree in the time. A sine or a decay counts as one.
    degree: int = 0
    #: 2 for a polynomial of the time, 1 for one in pieces, 0 for neither.
    polynomial: int = 2
    #: 1 where it holds a ``cosh`` or ``tanh`` with a stop of its own, 2 where a bell curve.
    bump: int = 0
    #: Whether it can stand still and then move where nothing else places a stop.
    read: bool = False


_STILL_KIND = _Kind()
_CONDITIONS = frozenset(
    ("<", "<=", ">", ">=", "==", "!=", "and", "&", "or", "|")
    + ("equal", "not_equal", "inrange", "mand", "mor", "not")
)
_STEPS = frozenset(("floor", "ceil", "trunc", "round", "rint", "roundn", "sgn", "sign"))
#: A polynomial of the time, a sine or a decay to a power up to this one is never still for long.
_PLAIN_DEGREE = 3


def _kinds(ops: Sequence[Op], *, formulas: bool) -> list[_Kind]:
    """The :class:`_Kind` of each operation. ``formulas``: whether each bell curve, ``cosh`` and
    ``tanh`` of the time itself has a stop by a formula."""
    moves = _moving(ops)
    out: list[_Kind] = []
    for k, (kind, what, reads) in enumerate(ops):
        if kind == _T:
            out.append(_Kind(degree=1))
        elif not moves[k] or what in _CONDITIONS:
            out.append(_STILL_KIND)
        elif what in _STEPS:
            out.append(_Kind(polynomial=1))
        else:
            args = [out[r] for r in reads]
            fixed = [ops[r][1] if ops[r][0] == _VALUE else None for r in reads]
            out.append(_kind_of(what, args, [moves[r] for r in reads], fixed, formulas))
    return out


def _kind_of(
    what: str, args: list[_Kind], moves: list[bool], fixed: list, formulas: bool
) -> _Kind:
    """``fixed``: the number each argument is, ``None`` where it is none."""
    read = any(a.read for a in args)
    if what == "if":
        args = args[1:]
        read = any(a.read for a in args)
    degree, bump = max(a.degree for a in args), max(a.bump for a in args)
    polynomial = min(a.polynomial for a in args)
    a = args[0]
    if what in ("neg", "+", "-"):
        return _Kind(degree, polynomial, bump, read)
    if what in ("if", "abs", "min", "max", "clamp"):
        return _Kind(degree, min(polynomial, 1), bump, read)
    if what in ("mod", "%", "frac"):
        return _Kind(degree, min(polynomial, 1), bump, read or any(moves[1:]))
    if what == "*":
        degree = sum(x.degree for x in args)
        return _Kind(degree, polynomial, bump, read or degree > _PLAIN_DEGREE)
    if what == "/":
        by = args[1]
        if not moves[1]:
            return a._replace(read=read)
        return _Kind(a.degree, 0, bump, read or by.degree > 0 or by.bump != 1)
    if what == "^" and not moves[1]:
        n = fixed[1]
        if n in (1.0, 2.0, 3.0):
            degree = a.degree * int(n)
            return _Kind(degree, a.polynomial, bump, read or degree > _PLAIN_DEGREE)
    if what == "^" and not moves[0]:
        a, what = args[1], "exp"
        formulas = formulas and fixed[0] == math.e  # `_value_bump_calls` takes no other
    if what in ("exp", "sin", "cos") and a.polynomial and a.degree <= 1:
        return _Kind(1, 0, 0, read)
    if formulas and a.polynomial == 2:
        if what == "exp" and a.degree == 2:
            return _Kind(0, 0, 2, read)
        if what in ("cosh", "tanh") and a.degree == 1:
            return _Kind(0, 0, 1, read)
    return _Kind(1, 0, bump, True)


def shapes_of(ops: Sequence[Op], *, formulas: bool) -> list[tuple[tuple[Op, ...], frozenset[str]]]:
    """The addends of a term that can stand still and then move where nothing else places a stop,
    each without the constants it is multiplied by: its operations, and the names among those
    constants. Where one of them is 0, so is the addend."""
    moves, kinds = _moving(ops), _kinds(ops, formulas=formulas)
    root = len(ops) - 1
    no_names: frozenset[str] = frozenset()
    #: The names each operation is multiplied by on its way into the term, for each way.
    by: dict[int, set[frozenset[str]]] = {root: {no_names}}
    out = []
    for k in range(root, -1, -1):
        ways = by.get(k)
        if ways is None or not moves[k] or not kinds[k].read:
            continue
        _, what, reads = ops[k]
        if what in ("neg", "+", "-"):
            inner, names = reads, no_names
        elif what == "*" and not all(moves[r] for r in reads):
            inner = reads
            names = no_names.union(*(_factors(ops, r) for r in reads if not moves[r]))
        elif what == "/" and not moves[reads[1]]:
            inner, names = reads[:1], no_names
        else:
            out.append((_alone(ops, k), _met_by_all(ways)))
            continue
        for r in inner:
            by.setdefault(r, set()).update(way | names for way in ways)
            if len(by[r]) > 8:
                by[r] = {_met_by_all(by[r])}
    return out


def _met_by_all(ways: set[frozenset[str]]) -> frozenset[str]:
    return frozenset.intersection(*ways)


def _factors(ops: Sequence[Op], root: int) -> frozenset[str]:
    """The names a constant is a product of: where one is 0, so is the constant."""
    found, stack, seen = set(), [root], set()
    while stack:
        k = stack.pop()
        if k in seen:
            continue
        seen.add(k)
        kind, what, reads = ops[k]
        if kind == _NAME:
            found.add(what)
        elif what in ("neg", "*"):
            stack += reads
        elif what == "/":
            stack.append(reads[0])
    return frozenset(found)


# ─── The values of a term ─────────────────────────────────────────────────────


class _Values:
    """A term at given values of the names it reads."""

    def __init__(self, ops: Sequence[Op], values: Mapping[str, float]) -> None:
        self.ops, self.values = ops, values
        self.moves = _moving(ops)
        self.read = _SmoothTerm(
            [
                ("t", 0.0, ())
                if kind == _T
                else (what, 0.0, reads)
                if kind == _DO
                else ("value", what if kind == _VALUE else values[what], ())
                for kind, what, reads in ops
            ]
        )
        #: The value of each operation that does not read the time.
        self.still = self.read.constants()


# ─── A term that repeats ──────────────────────────────────────────────────────


class _Course(NamedTuple):
    """How a value goes with the time: along a line but for steps, or not (``line``)."""

    at: float = 0.0
    slope: float = 0.0
    #: The slope that its steps, taken together, add to the line's.
    steps: float = 0.0
    line: bool = False
    #: How often, in a unit of time, each step or turn of what it reads comes.
    often: frozenset[float] = frozenset()
    #: The times it goes on otherwise from: where a comparison turns, or ``mod``'s sign does.
    marks: frozenset[float] = frozenset()

    @property
    def straight(self) -> bool:
        return self.line and not self.often and not self.marks

    @property
    def repeats(self) -> bool:
        return abs(self.slope + self.steps) <= 1e-12 * abs(self.slope)


_ROUNDINGS = frozenset(("floor", "ceil", "rint", "round", "trunc"))
_MODS = frozenset(("mod", "%", "frac"))
_WAVES = frozenset(("sin", "cos", "tan", "sec", "csc", "cot"))
#: What a term that repeats, or a factor of one that does, reads the time by.
_BY_TURNS = _ROUNDINGS | _MODS | _WAVES


def _repeats(term: _Values) -> tuple[float, tuple[float, ...]] | None:
    """The period of a term, and the times it repeats between; None for one that does not."""
    out: list[_Course] = []
    for k, (kind, what, reads) in enumerate(term.ops):
        if not term.moves[k]:
            out.append(_Course(at=term.still[k], line=True))
        elif kind == _T:
            out.append(_Course(slope=1.0, line=True))
        else:
            course = _course_of(what, [out[r] for r in reads])
            if course is None:
                return None
            out.append(course)
    if not out[-1].repeats or not out[-1].often:
        return None
    period = _common_period(out[-1].often)
    return None if period is None else (period, tuple(sorted(out[-1].marks)))


def _course_of(what: str, args: list[_Course]) -> _Course | None:
    often = frozenset().union(*(x.often for x in args))
    marks = frozenset().union(*(x.marks for x in args))
    a, b = args[0], args[-1]
    if what == "neg":
        return a._replace(at=-a.at, slope=-a.slope, steps=-a.steps)
    if what in ("+", "-") and a.line and b.line:
        s = 1.0 if what == "+" else -1.0
        steps = a.steps + s * b.steps
        return _Course(a.at + s * b.at, a.slope + s * b.slope, steps, True, often, marks)
    if what in ("*", "/") and a.line and b.line:
        if what == "*" and a.straight and not a.slope:
            a, b = b, a
        if b.straight and not b.slope and (what == "*" or b.at):
            c = b.at if what == "*" else 1.0 / b.at
            return _Course(a.at * c, a.slope * c, a.steps * c, True, often, marks)
    if (
        what in ("<", "<=", ">", ">=", "==", "!=", "equal", "not_equal")
        and a.straight
        and b.straight
    ):
        a, what = _Course(a.at - b.at, a.slope - b.slope, line=True), "sgn"
    if a.straight and a.slope and all(x.straight and not x.slope for x in args[1:]):
        turns = {-a.at / a.slope}
        if what in ("sgn", "sign"):
            return _Course(marks=frozenset(turns))
        if what in _ROUNDINGS:
            turns = turns if what in ("round", "trunc") else set()
            each = frozenset((abs(a.slope),))
            return _Course(a.at, 0.0, a.slope, True, each, frozenset(turns))
        if what in _MODS:
            by = b.at if len(args) > 1 else 1.0
            each = frozenset((abs(a.slope / by),)) if by else frozenset()
            return _Course(often=each, marks=frozenset(turns)) if by else None
        if what in _WAVES:
            return _Course(often=frozenset((abs(a.slope) / (2.0 * math.pi),)))
    if all(x.repeats for x in args):
        return _Course(often=often, marks=marks)
    return None


def _common_period(often: Iterable[float]) -> float | None:
    """The shortest time in which each of ``often`` comes round a whole number of times."""
    rates = sorted(often)
    parts = 1
    for r in rates[1:]:
        ratio = r / rates[0]
        near = Fraction(ratio).limit_denominator(100)
        if not abs(float(near) - ratio) <= 1e-11 * ratio:
            return None
        parts = math.lcm(parts, near.denominator)
    period = parts / rates[0] if rates[0] else _INF
    return period if math.isfinite(period) and parts * rates[-1] / rates[0] <= 1000 else None


def _apart(term: _Values) -> list[tuple[_Values, tuple[float, tuple[float, ...]] | None]]:
    """The factors of a term, those of one period together and those of none together, each with
    what :func:`_repeats` says of it. A term that repeats whole is one, and so is one of which
    no factor repeats."""
    if not any(what in _BY_TURNS for _, what, _ in term.ops):
        return [(term, None)]
    whole = _repeats(term)
    if whole is not None:
        return [(term, whole)]
    ops, moves = list(term.ops), term.moves
    powers: dict[int, int] = {len(ops) - 1: 1}
    factors: dict[int, int] = {}
    for k in range(len(ops) - 1, -1, -1):
        n = powers.pop(k, 0)
        if not n or not moves[k]:
            continue
        _, what, reads = ops[k]
        if what == "neg" or what in ("*", "/"):
            for r, sign in zip(reads, (1, 1 if what == "*" else -1), strict=False):
                powers[r] = powers.get(r, 0) + sign * n
        else:
            factors[k] = n
    groups: dict[Any, list[int]] = {}
    of: dict[Any, tuple[float, tuple[float, ...]] | None] = {}
    for k in factors:
        repeats = _repeats(_Values(_alone(ops, k), term.values))
        key = None if repeats is None else (repeats[0], repeats[1])
        groups.setdefault(key, []).append(k)
        of[key] = repeats
    if len(groups) < 2:
        return [(term, None)]
    out = []
    for key, ks in groups.items():
        ops.append((_VALUE, 1.0, ()))
        at = len(ops) - 1
        for k in ks:
            ops.append((_VALUE, float(factors[k]), ()))
            ops.append((_DO, "^", (k, len(ops) - 1)))
            ops.append((_DO, "*", (at, len(ops) - 1)))
            at = len(ops) - 1
        out.append((_Values(_alone(ops, at), term.values), of[key]))
    return out


# ─── The stops ────────────────────────────────────────────────────────────────

#: For how many sets of values a term keeps its moves, for the next run at the same ones.
_KEPT = 64
_INF = math.inf


class Move(NamedTuple):
    """A move of a term that was slow before it: when it began, and when it was half way."""

    left: float
    half_way: float


@dataclass(frozen=True)
class SmoothTerm:
    """A term that can stand still and then move, in the time, or where it reads a clock that
    counts (``uses_dt``) in the time since its plan starts, when the clock is as the names it
    reads give it."""

    owner: str
    ops: tuple[Op, ...]
    uses_dt: bool
    #: The names it is multiplied by, for each place it stands in: where one of them is 0 in
    #: each, no rate reads it.
    factors: frozenset[frozenset[str]]
    #: The clocks it reads, and those its factors do: an event that writes one moves its stops.
    clocks: frozenset[int] = frozenset()
    _kept: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(what for kind, what, _ in self.ops if kind == _NAME)

    @property
    def reads(self) -> frozenset[str]:
        """Every name its stops hang on, which the time its plan starts at is not among."""
        return frozenset(self.names).union(*self.factors) - {PLANNED_AT}

    def stops(
        self,
        value: Callable[[str], float],
        t_ref: float,
        since: float,
        t_start: float,
        t_end: float,
        most: int,
    ) -> list[float] | int:
        """The stops in ``(t_start, t_end]`` of a run from ``since``, with the names as ``value``
        gives them at ``t_ref``; or about how many there are, where that is past ``most``."""
        if not any(all(value(n) != 0.0 for n in names) for names in self.factors):
            return []
        values = tuple(value(n) for n in self.names)
        if not all(map(math.isfinite, values)):
            return []
        parts = self._kept.get(values)
        if parts is None:
            if len(self._kept) >= _KEPT:
                self._kept.clear()
            term = _Values(self.ops, dict(zip(self.names, values, strict=True)))
            parts = self._kept[values] = [(*part, {}) for part in _apart(term)]
        origin = t_ref if self.uses_dt else 0.0
        a, b = (t_start if self.uses_dt else since) - origin, t_end - origin
        # A clock set back again and again stands at one value with less and less of the run left:
        # read to a power of two, it is read once and not at every replan.
        until = a + 2.0 ** math.ceil(math.log2(b - a)) if self.uses_dt and t_start != since else b
        found: set[float] = set()
        for term, repeats, kept in parts:
            for lo, hi, period, (moves, unread) in _patterns(term, repeats, kept, a, b, until):
                count = unread + len(moves) * (1.0 if math.isinf(period) else (hi - lo) / period)
                if unread or count > most:
                    return int(min(max(count, most + 1), 1e15))
                for move in moves:
                    found.update(_stops_of(move, lo, hi, period, b, t_start - origin))
        stops = (t + origin for t in found)
        return sorted(t for t in stops if t_start < t <= t_end)


def _patterns(term: _Values, repeats, kept: dict, a: float, b: float, until: float):
    """The term's moves from ``a`` to ``b``: ``(lo, hi, period, (moves, unread))``, where from
    ``lo`` to ``hi`` each of ``moves`` comes every ``period``, and once where that is infinite,
    and ``unread`` counts the stretches past the most that one reading takes. One that does not
    repeat is read to ``until``, at ``b`` or after it."""

    def moves_in(lo: float, hi: float, tiled: bool) -> tuple[list[Move], int]:
        found = kept.get((lo, hi, tiled))
        if found is None:
            if len(kept) >= _KEPT:
                kept.clear()
            moves, _, unread = term.read.read(lo, hi, tiled)
            found = kept[lo, hi, tiled] = [Move(*m) for m in moves], unread
        return found

    if repeats is None:
        yield a, b, _INF, moves_in(a, until, False)
        return
    period, marks = repeats
    edges = [a, *(m for m in marks if a < m < b), b]
    for lo, hi in zip(edges, edges[1:], strict=False):
        if hi - lo <= 2.0 * period:
            yield lo, hi, _INF, moves_in(lo, hi, False)
            continue
        # Read where it does not hang on the run's start, so that each run has the same stops.
        before = [m for m in marks if m <= lo]
        after = [m for m in marks if m >= hi]
        first = before[-1] if before else after[0] - period if after else 0.0
        yield lo, hi, period, moves_in(first, first + period, True)


def _stops_of(
    move: Move, lo: float, hi: float, period: float, end: float, after: float
) -> Iterable[float]:
    """The stops of a move that comes every ``period`` from ``lo`` to ``hi``, those past ``after``
    among them. One that has left where the run ends, and is not half way, has its stop at the
    end: the step that reaches the last output is taken past it and read back, and would be over
    the pulse (#1286)."""
    left, half_way = move
    if math.isinf(period):
        if lo < half_way <= hi:
            yield half_way
        elif hi == end and left < end < half_way:
            yield end
        return
    first = math.floor((max(lo, after) - half_way) / period)
    last = math.ceil((hi - left) / period)
    for n in range(first, last + 1):
        t = half_way + n * period
        if lo < t <= hi:
            yield t
        elif hi == end and left + n * period < end < t:
            yield end


# ─── The terms of a rate law ──────────────────────────────────────────────────


def terms_in(
    body: Node, reads: Callable[[Node], tuple[bool, bool]]
) -> tuple[list[tuple[Node, frozenset[str]]], list[str]]:
    """The terms of one function's text, each with the names it is multiplied by there, and the
    names of the functions that read both a clock and other state, whose terms are in theirs.
    ``reads`` says of a leaf whether it reads such state, and whether it reads a clock that goes
    with the time.

    A term is as large a part of the text as reads a clock and no other state, where it is read
    for its value and not in a condition. The factors of one product are one term, whatever
    stands between them, and one it is divided by is one it is multiplied by the reciprocal of:
    ``k*A/(1 + exp(-(time() - c)/s))`` moves as ``1/(1 + exp(..))`` does."""
    known: dict[int, tuple[bool, bool]] = {}
    stack: list[Node] = [body]
    while stack:
        n = stack[-1]
        kids = n.children
        first = [k for k in kids if id(k) not in known]
        if id(n) not in known and first:
            stack += first
            continue
        stack.pop()
        if not kids:
            known[id(n)] = reads(n)
            continue
        # A call with arguments, a table and a delay have no text to read here.
        opaque = isinstance(n, (Call, Delay, TableFunction))
        of = [known[id(k)] for k in kids]
        known[id(n)] = opaque or any(s for s, _ in of), not opaque and any(c for _, c in of)

    found: list[tuple[Node, frozenset[str]]] = []
    followed: list[str] = []
    todo: list[Node] = [body]
    seen: set[int] = set()
    while todo:
        n = todo.pop()
        state, clock = known[id(n)]
        if not clock or id(n) in seen:
            continue
        seen.add(id(n))
        if isinstance(n, Arith) and n.op in "*/":
            whole: Node | None = None
            names: set[str] = set()
            for part, turned in _factors_of(n):
                s, c = known[id(part)]
                if s:
                    todo.append(part)
                elif c:
                    whole = (
                        (Arith("/", Num("1"), part) if turned else part)
                        if whole is None
                        else Arith("/" if turned else "*", whole, part)
                    )
                elif not turned and isinstance(part, (Sym, Call)):
                    names.add(part.name)
            if whole is not None:
                found.append((whole, frozenset(names)))
        elif not state:
            found.append((n, frozenset()))
        elif isinstance(n, (Compare, Logic)):
            continue
        elif isinstance(n, If):
            todo += (n.then, n.otherwise)
        elif n.children:
            todo += n.children
        else:
            followed.append(n.name)  # type: ignore[attr-defined]
    return found, followed


def names_multiplied(body: Node) -> set[str]:
    """The names a text is a product of: where one is 0, so is it."""
    return {
        part.name
        for part, turned in _factors_of(body)
        if not turned and isinstance(part, (Sym, Call)) and not part.children
    }


def _factors_of(n: Node) -> list[tuple[Node, bool]]:
    """The factors of a product, but for their signs, and whether each is divided by."""
    out: list[tuple[Node, bool]] = []
    stack = [(n, False)]
    while stack:
        m, turned = stack.pop()
        if isinstance(m, Neg):
            stack.append((m.operand, turned))
        elif isinstance(m, Arith) and m.op in "*/":
            stack.append((m.right, turned ^ (m.op == "/")))
            stack.append((m.left, turned))
        else:
            out.append((m, turned))
    return out
