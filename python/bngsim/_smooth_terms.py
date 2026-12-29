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
over a whole stretch of time at once, by interval arithmetic. A stretch over which it can
change by next to nothing holds nothing, and any other is cut up (:func:`_sketch`). So no
pulse is too narrow to be found, and nothing is recognized by how it is written. A stop then
goes half way up (or down) each move that follows a stretch the term stood still over
(:func:`_moves`). A term that repeats is read over one period.

A stop changes nothing but where the solver restarts, so one that was not needed costs a
restart and no more.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np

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

# ─── The bounds of an operation, from the bounds of what it reads ─────────────

Bounds = tuple[Any, Any]
_INF = math.inf


def _tidy(lo, hi) -> Bounds:
    """Where a value has no bounds (a NaN), any at all."""
    bad = np.isnan(lo) | np.isnan(hi)
    if np.any(bad):
        lo, hi = np.where(bad, -_INF, lo), np.where(bad, _INF, hi)
    return lo, hi


def _add(a: Bounds, b: Bounds) -> Bounds:
    return _tidy(a[0] + b[0], a[1] + b[1])


def _neg(a: Bounds) -> Bounds:
    return -a[1], -a[0]


def _sub(a: Bounds, b: Bounds) -> Bounds:
    return _tidy(a[0] - b[1], a[1] - b[0])


def _hull(values: Iterable[Any]) -> Bounds:
    lo, hi = _INF, -_INF
    for v in values:
        v = np.where(np.isnan(v), 0.0, v)  # 0·inf
        lo, hi = np.minimum(lo, v), np.maximum(hi, v)
    return lo, hi


def _mul(a: Bounds, b: Bounds) -> Bounds:
    return _hull((a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]))


def _reciprocal(b: Bounds) -> Bounds:
    lo, hi = b
    over = (lo <= 0.0) & (hi >= 0.0)
    return (
        np.where(over, np.where(lo < 0.0, -_INF, 1.0 / hi), 1.0 / hi),
        np.where(over, np.where(hi > 0.0, _INF, 1.0 / lo), 1.0 / lo),
    )


def _div(a: Bounds, b: Bounds) -> Bounds:
    return _mul(a, _reciprocal(b))


def _rising(f: Callable) -> Callable[[Bounds], Bounds]:
    return lambda a: _tidy(f(a[0]), f(a[1]))


def _on(f: Callable, least: float, most: float = _INF) -> Callable[[Bounds], Bounds]:
    """A rising function of ``[least, most]``, read at the nearest end outside it."""
    return lambda a: _tidy(f(np.clip(a[0], least, most)), f(np.clip(a[1], least, most)))


def _even(f: Callable) -> Callable[[Bounds], Bounds]:
    """A function of the absolute value, which rises with it."""

    def bounds(a: Bounds) -> Bounds:
        x, y = np.abs(a[0]), np.abs(a[1])
        over = (a[0] <= 0.0) & (a[1] >= 0.0)
        return _tidy(f(np.where(over, 0.0, np.minimum(x, y))), f(np.maximum(x, y)))

    return bounds


def _pow(a: Bounds, b: Bounds) -> Bounds:
    if np.ndim(b[0]) == 0 and b[0] == b[1] and float(b[0]).is_integer():
        n = float(b[0])
        if n < 0.0:
            return _reciprocal(_pow(a, (-b[1], -b[0])))
        return _even(lambda x: x**n)(a) if n % 2.0 == 0.0 else _tidy(a[0] ** n, a[1] ** n)
    lo, hi = np.maximum(a[0], 0.0), np.maximum(a[1], 0.0)
    return _hull((lo ** b[0], lo ** b[1], hi ** b[0], hi ** b[1]))


def _cos(a: Bounds, shift: float = 0.0) -> Bounds:
    """``cos(a - shift)``: 1 at each whole turn past ``shift``, and -1 half way."""
    lo, hi = a[0] - shift, a[1] - shift
    turn = 2.0 * math.pi

    def meets(at: float):
        return np.floor((hi - at) / turn) >= np.ceil((lo - at) / turn)

    ends = np.cos(lo), np.cos(hi)
    unknown = ~np.isfinite(lo) | ~np.isfinite(hi)
    return (
        np.where(unknown | meets(math.pi), -1.0, np.minimum(*ends)),
        np.where(unknown | meets(0.0), 1.0, np.maximum(*ends)),
    )


def _sin(a: Bounds) -> Bounds:
    return _cos(a, 0.5 * math.pi)


def _mod(a: Bounds, b: Bounds) -> Bounds:
    lo, hi = a
    most = np.maximum(np.abs(b[0]), np.abs(b[1]))
    least, most = np.where(lo >= 0.0, 0.0, -most), np.where(hi <= 0.0, 0.0, most)
    if np.ndim(b[0]) == 0 and b[0] == b[1] and b[0] != 0.0:
        whole = np.trunc(lo / b[0]) == np.trunc(hi / b[0])
        # Between two multiples of b it is a line, and read as the engine reads it.
        least = np.where(whole, np.fmod(lo, b[0]), least)
        most = np.where(whole, np.fmod(hi, b[0]), most)
        least, most = np.minimum(least, most), np.maximum(least, most)
    return _tidy(least, most)


def _truth(certain, possible) -> Bounds:
    return np.where(certain, 1.0, 0.0), np.where(possible, 1.0, 0.0)


def _is_true(a: Bounds) -> tuple[Any, Any]:
    """Whether ``a`` is certainly not 0, and whether it may be."""
    return (a[0] > 0.0) | (a[1] < 0.0), (a[0] != 0.0) | (a[1] != 0.0)


def _less(a: Bounds, b: Bounds) -> Bounds:
    return _truth(a[1] < b[0], a[0] < b[1])


def _less_or_equal(a: Bounds, b: Bounds) -> Bounds:
    return _truth(a[1] <= b[0], a[0] <= b[1])


def _equal(a: Bounds, b: Bounds) -> Bounds:
    one = (a[0] == a[1]) & (b[0] == b[1]) & (a[0] == b[0])
    return _truth(one, (a[0] <= b[1]) & (b[0] <= a[1]))


def _not(a: Bounds) -> Bounds:
    certain, possible = _is_true(a)
    return _truth(~possible, ~certain)


def _all(*args: Bounds) -> Bounds:
    certain, possible = _is_true(args[0])
    for a in args[1:]:
        c, p = _is_true(a)
        certain, possible = certain & c, possible & p
    return _truth(certain, possible)


def _any(*args: Bounds) -> Bounds:
    return _not(_all(*(_not(a) for a in args)))


def _if(cond: Bounds, then: Bounds, otherwise: Bounds) -> Bounds:
    certain, possible = _is_true(cond)
    lo, hi = np.minimum(then[0], otherwise[0]), np.maximum(then[1], otherwise[1])
    return (
        np.where(certain, then[0], np.where(possible, lo, otherwise[0])),
        np.where(certain, then[1], np.where(possible, hi, otherwise[1])),
    )


def _least(*args: Bounds) -> Bounds:
    lo, hi = args[0]
    for a in args[1:]:
        lo, hi = np.minimum(lo, a[0]), np.minimum(hi, a[1])
    return lo, hi


def _most(*args: Bounds) -> Bounds:
    return _neg(_least(*(_neg(a) for a in args)))


def _round(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _roundn(a: Bounds, n: Bounds) -> Bounds:
    scale = 10.0 ** np.trunc(n[0])
    return _rising(lambda x: _round(x * scale) / scale)(a)


_erf = np.vectorize(math.erf, otypes=[float])
_erfc = np.vectorize(math.erfc, otypes=[float])
_LOG = _on(np.log, 0.0)
_ONE = (np.float64(1.0), np.float64(1.0))

#: Each operation's bounds. ``pow``, ``ln``, ``sum``, ``mul``, ``avg`` and the angles' units
#: are written as others before a term is read (``_normalize_node``), as ``xor``, ``nand``,
#: ``nor`` and ``xnor`` are.
_BOUNDS: Mapping[str, Callable[..., Bounds]] = {
    "neg": _neg,
    "+": _add,
    "-": _sub,
    "*": _mul,
    "/": _div,
    "^": _pow,
    "%": _mod,
    "if": _if,
    "<": _less,
    "<=": _less_or_equal,
    ">": lambda a, b: _less(b, a),
    ">=": lambda a, b: _less_or_equal(b, a),
    "==": _equal,
    "!=": lambda a, b: _not(_equal(a, b)),
    "and": _all,
    "&": _all,
    "or": _any,
    "|": _any,
    "abs": _even(lambda x: x),
    "acos": lambda a: _neg(_on(lambda x: -np.arccos(x), -1.0, 1.0)(a)),
    "acosh": _on(np.arccosh, 1.0),
    "asin": _on(np.arcsin, -1.0, 1.0),
    "asinh": _rising(np.arcsinh),
    "atan": _rising(np.arctan),
    "atanh": _on(np.arctanh, -1.0, 1.0),
    "ceil": _rising(np.ceil),
    "clamp": lambda least, x, most: _least(_most(x, least), most),
    "cos": _cos,
    "cosh": _even(np.cosh),
    "cot": lambda a: _div(_cos(a), _sin(a)),
    "csc": lambda a: _reciprocal(_sin(a)),
    "equal": _equal,
    "erf": _rising(_erf),
    "erfc": lambda a: _neg(_rising(lambda x: -_erfc(x))(a)),
    "exp": _rising(np.exp),
    "expm1": _rising(np.expm1),
    "floor": _rising(np.floor),
    "frac": lambda a: _mod(a, _ONE),
    "hypot": lambda a, b: _on(np.sqrt, 0.0)(_add(_even(np.square)(a), _even(np.square)(b))),
    "inrange": lambda least, x, most: _all(_less_or_equal(least, x), _less_or_equal(x, most)),
    "log": _LOG,
    "log10": _on(np.log10, 0.0),
    "log1p": _on(np.log1p, -1.0),
    "log2": _on(np.log2, 0.0),
    "logn": lambda a, n: _div(_LOG(a), _LOG(n)),
    "mand": _all,
    "max": _most,
    "min": _least,
    "mod": _mod,
    "mor": _any,
    "ncdf": _rising(lambda x: 0.5 * _erfc(-x / math.sqrt(2.0))),
    "not": _not,
    "not_equal": lambda a, b: _not(_equal(a, b)),
    "rint": _rising(np.rint),
    "root": lambda a, n: _pow(a, _reciprocal(n)),
    "round": _rising(_round),
    "roundn": _roundn,
    "sec": lambda a: _reciprocal(_cos(a)),
    "sgn": _rising(np.sign),
    "sign": _rising(np.sign),
    "sin": _sin,
    "sinh": _rising(np.sinh),
    "sqrt": _on(np.sqrt, 0.0),
    "tan": lambda a: _div(_sin(a), _cos(a)),
    "tanh": _rising(np.tanh),
    "trunc": _rising(np.trunc),
}


# ─── The bounds of an operation's slope ───────────────────────────────────────

#: Of what is constant, and of what can jump.
_FLAT, _ANY = (0.0, 0.0), (-_INF, _INF)

#: The bounds of an operation's slope in the time, from its own bounds, and the bounds and the
#: slopes of what it reads.
Slope = Callable[[Bounds, Sequence[Bounds], Sequence[Bounds]], Bounds]


def _chosen(where, a: Bounds, b: Bounds) -> Bounds:
    return np.where(where, a[0], b[0]), np.where(where, a[1], b[1])


def _either(a: Bounds, b: Bounds) -> Bounds:
    return np.minimum(a[0], b[0]), np.maximum(a[1], b[1])


def _by(slope: Callable[[Bounds], Bounds]) -> Slope:
    """Of a function of one argument, whose own slope is ``slope``."""
    return lambda _, args, slopes: _mul(slope(args[0]), slopes[0])


def _slope_of_power(out: Bounds, args: Sequence[Bounds], slopes: Sequence[Bounds]) -> Bounds:
    a, b = args
    by_a = _mul(_mul(b, _pow(a, _sub(b, _ONE))), slopes[0])
    return _add(by_a, _mul(_mul(out, _LOG(a)), slopes[1]))


def _slope_of_if(_: Bounds, args: Sequence[Bounds], slopes: Sequence[Bounds]) -> Bounds:
    certain, possible = _is_true(args[0])
    return _chosen(certain, slopes[1], _chosen(possible, _ANY, slopes[2]))


def _slope_of_abs(_: Bounds, args: Sequence[Bounds], slopes: Sequence[Bounds]) -> Bounds:
    (lo, hi), up, down = args[0], slopes[0], _neg(slopes[0])
    return _chosen(lo >= 0.0, up, _chosen(hi <= 0.0, down, _either(up, down)))


def _slope_of_least(_: Bounds, args: Sequence[Bounds], slopes: Sequence[Bounds]) -> Bounds:
    least, slope = args[0], slopes[0]
    for a, s in zip(args[1:], slopes[1:], strict=True):
        other = _chosen(a[1] < least[0], s, _either(slope, s))
        slope = _chosen(least[1] < a[0], slope, other)
        least = _least(least, a)
    return slope


def _slope_of_most(_: Bounds, args: Sequence[Bounds], slopes: Sequence[Bounds]) -> Bounds:
    return _neg(_slope_of_least(_, [_neg(a) for a in args], [_neg(s) for s in slopes]))


def _slope_of_mod(_: Bounds, args: Sequence[Bounds], slopes: Sequence[Bounds]) -> Bounds:
    a, b = args[0], args[1] if len(args) > 1 else _ONE
    if np.ndim(b[0]) or b[0] != b[1] or b[0] == 0.0:
        return _ANY
    return _chosen(np.trunc(a[0] / b[0]) == np.trunc(a[1] / b[0]), slopes[0], _ANY)


def _slope_of_steps(out: Bounds, args: Sequence[Bounds], slopes: Sequence[Bounds]) -> Bounds:
    return _chosen(out[0] == out[1], _FLAT, _ANY)


_BELL = _even(lambda x: -np.exp(-x * x))

#: The slope of each operation that has one. Any other can jump, for all that is said here: it
#: is read by its bounds alone, in more and shorter stretches.
_SLOPES: Mapping[str, Slope] = {
    "neg": lambda _, a, s: _neg(s[0]),
    "+": lambda _, a, s: _add(*s),
    "-": lambda _, a, s: _sub(*s),
    "*": lambda _, a, s: _add(_mul(a[0], s[1]), _mul(a[1], s[0])),
    "/": lambda out, a, s: _div(_sub(s[0], _mul(out, s[1])), a[1]),
    "^": _slope_of_power,
    "%": _slope_of_mod,
    "mod": _slope_of_mod,
    "frac": _slope_of_mod,
    "if": _slope_of_if,
    "abs": _slope_of_abs,
    "min": _slope_of_least,
    "max": _slope_of_most,
    "atan": _by(lambda a: _reciprocal(_add(_ONE, _even(np.square)(a)))),
    "cos": _by(lambda a: _neg(_sin(a))),
    "cosh": _by(_rising(np.sinh)),
    "erf": _by(lambda a: _mul(_neg(_BELL(a)), (2.0 / math.sqrt(math.pi),) * 2)),
    "erfc": _by(lambda a: _mul(_BELL(a), (2.0 / math.sqrt(math.pi),) * 2)),
    "exp": lambda out, a, s: _mul(out, s[0]),
    "expm1": _by(_rising(np.exp)),
    "log": _by(_reciprocal),
    "log10": _by(lambda a: _reciprocal(_mul(a, (math.log(10.0),) * 2))),
    "log1p": _by(lambda a: _reciprocal(_add(_ONE, a))),
    "log2": _by(lambda a: _reciprocal(_mul(a, (math.log(2.0),) * 2))),
    "sin": _by(_cos),
    "sinh": _by(_even(np.cosh)),
    "sqrt": lambda out, a, s: _mul(_reciprocal(_add(out, out)), s[0]),
    "tanh": _by(lambda a: _reciprocal(_even(lambda x: np.cosh(x) ** 2)(a))),
    **dict.fromkeys(
        ("floor", "ceil", "trunc", "round", "rint", "roundn", "sgn", "sign")
        + ("<", "<=", ">", ">=", "==", "!=", "and", "&", "or", "|")
        + ("equal", "not_equal", "inrange", "mand", "mor", "not"),
        _slope_of_steps,
    ),
}


# ─── A term as a list of operations ───────────────────────────────────────────

_VALUE, _NAME, _T, _DO = "value", "name", "t", "do"
#: What :class:`Time` is called among the names a term reads: the time its plan starts at.
PLANNED_AT = "time()"

#: ``(kind, what, reads)``: each operation after what it reads, and once however often the
#: term reads it.
Op = tuple[str, Any, tuple[int, ...]]


class NoBounds(Exception):
    """A term reads a function this module has no bounds of."""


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
    if what not in _BOUNDS:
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
            exponent = ops[reads[1]] if what == "^" else None
            out.append(_kind_of(what, args, [moves[r] for r in reads], exponent, formulas))
    return out


def _kind_of(what: str, args: list[_Kind], moves: list[bool], exponent, formulas: bool) -> _Kind:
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
        n = exponent[1] if exponent[0] == _VALUE else None
        if n in (1.0, 2.0, 3.0):
            degree = a.degree * int(n)
            return _Kind(degree, a.polynomial, bump, read or degree > _PLAIN_DEGREE)
    if what == "^" and not moves[0]:
        a, what = args[1], "exp"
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
    """The bounds of a term at given values of the names it reads."""

    def __init__(self, ops: Sequence[Op], values: Mapping[str, float]) -> None:
        self.ops = ops
        self.moves = _moving(ops)
        self.still: list[Any] = []
        with np.errstate(all="ignore"):
            for moves, (kind, what, reads) in zip(self.moves, ops, strict=True):
                if moves:
                    self.still.append(None)
                elif kind == _DO:
                    self.still.append(_BOUNDS[what](*(self.still[r] for r in reads)))
                else:
                    v = np.float64(what if kind == _VALUE else values[what])
                    self.still.append((v, v))

    def at(self, t: np.ndarray) -> np.ndarray:
        """The term's value at each time."""
        out = list(self.still)
        with np.errstate(all="ignore"):
            for k, (kind, what, reads) in enumerate(self.ops):
                if self.moves[k]:
                    out[k] = (t, t) if kind == _T else _BOUNDS[what](*(out[r] for r in reads))
        return np.clip(np.broadcast_to(out[-1][0], t.shape), -1e300, 1e300)

    def off(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """How far the term can be, at most, from the line between its values at the ends of each
        stretch ``[lo, hi]``: no further than it can change by, nor than two slopes that far
        apart can take it."""
        out = list(self.still)
        slopes: list[Bounds] = [_FLAT] * len(out)
        with np.errstate(all="ignore"):
            for k, (kind, what, reads) in enumerate(self.ops):
                if not self.moves[k]:
                    continue
                if kind == _T:
                    out[k], slopes[k] = (lo, hi), _ONE
                    continue
                args = [out[r] for r in reads]
                out[k] = _BOUNDS[what](*args)
                slope = _SLOPES.get(what)
                slopes[k] = (
                    _ANY if slope is None else slope(out[k], args, [slopes[r] for r in reads])
                )
            least, most = (np.clip(x, -1e300, 1e300) for x in out[-1])
            slowest, fastest = slopes[-1]
            return np.fmin(
                np.broadcast_to(most - least, lo.shape),
                np.broadcast_to(0.25 * (fastest - slowest) * (hi - lo), lo.shape),
            )


# ─── A term over a span ───────────────────────────────────────────────────────

#: How many stretches a span is first cut into, and one that is not known, after.
_FIRST_CUTS, _CUTS = 64, 4
#: A stretch is known where the term is this near the line between its ends, of all it changes
#: by. One that changes by less than ``_NOTHING`` of its size is a constant and its rounding.
_KNOWN, _NOTHING = 1e-4, 1e-9
#: The shortest stretch, of the times it is among: a jump's, which is a switch.
_SHORTEST = 1e-13
#: The most stretches a span is read in.
_MOST_READ = 100_000


def _sketch(term: _Values, a: float, b: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Times from ``a`` to ``b`` with the term's values at them, and whether it jumps between
    each and the next: between two where it does not, it goes along the line from one to the
    other."""
    edges = np.linspace(a, b, _FIRST_CUTS + 1)
    lo, hi = edges[:-1], edges[1:]
    shortest = _SHORTEST * max(abs(a), abs(b))
    low, high, count = _INF, -_INF, 0
    done: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    off, at = term.off(lo, hi), term.at(lo)
    while lo.size:
        count += lo.size
        low, high = min(low, float(at.min())), max(high, float(at.max()))
        near = max(_KNOWN * (high - low), _NOTHING * max(abs(low), abs(high)))
        unknown = off > near
        jump = unknown & (hi - lo <= shortest)
        shut = ~unknown | jump | (count > _MOST_READ)
        done.append((lo[shut], at[shut], jump[shut]))
        keep = ~shut
        lo, hi, at, off = (x[keep] for x in (lo, hi, at, off))
        if not lo.size:
            break
        # The widest first: until a pulse is found, there is nothing to hold the rest against.
        now = off >= 1e-6 * float(off.max())
        cuts = lo[now] + np.arange(_CUTS + 1)[:, None] / _CUTS * (hi[now] - lo[now])
        cuts[-1] = hi[now]
        new_lo, new_hi = cuts[:-1].ravel(), cuts[1:].ravel()
        off = np.concatenate((off[~now], term.off(new_lo, new_hi)))
        at = np.concatenate((at[~now], term.at(new_lo)))
        lo, hi = np.concatenate((lo[~now], new_lo)), np.concatenate((hi[~now], new_hi))
    done.append((np.array([b]), term.at(np.array([b])), np.array([False])))
    t, v, jumps = (np.concatenate([d[i] for d in done]) for i in range(3))
    order = np.argsort(t, kind="stable")
    return t[order], v[order], jumps[order]


#: A term stands still while it is within this much of a move of where the move starts.
_STILL = 1e-3
#: A move has a stop where the term stood still for this much of the time from there to half
#: way, and for less where it did so from a jump on: the first step from there is chosen by the
#: rates there alone. Below these the solver's own steps see the move, by 6,400 random trains
#: of pulses of eight kinds, at rtol 1e-9 to 1e-3.
_STOOD_FOR, _STOOD_FROM_A_JUMP = 0.1, 0.02
#: The least a term moves by, of all it changes by, to have a stop.
_LEAST_MOVE = 2e-3


class Move(NamedTuple):
    """A move of a term that stood still: when it left, and when it was half way."""

    left: float
    half_way: float


def _moves(t: np.ndarray, v: np.ndarray, jumps: np.ndarray) -> list[Move]:
    """The moves of a term (:func:`_sketch`) that follow a stretch it stood still over."""
    low, high = float(v.min()), float(v.max())
    span = high - low
    if not span > _NOTHING * max(abs(low), abs(high)):
        return []
    out: list[Move] = []
    starts = [0, *(int(i) + 1 for i in np.flatnonzero(jumps))]
    for first, end in zip(starts, [*starts[1:], len(t)], strict=True):
        # From one jump, where the run restarts, to the next.
        here, times = v[first:end], t[first:end]
        if len(here) < 2:
            continue
        turns = _turns(here, _LEAST_MOVE * span)
        for i, j in zip(turns, turns[1:], strict=False):
            height = abs(here[j] - here[i])
            if not height > _LEAST_MOVE * span:
                continue
            still = _STILL * height
            left = _passes(times, here, i, j, still)
            half_way = _passes(times, here, i, j, 0.5 * height)
            since = _stood_since(times, here, i, still)
            least = _STOOD_FROM_A_JUMP if since is None else _STOOD_FOR
            if left - (times[0] if since is None else since) >= least * (half_way - left):
                out.append(Move(left, half_way))
    return out


def _passes(t: np.ndarray, v: np.ndarray, i: int, j: int, by: float) -> float:
    """When, from ``t[i]`` on and by ``t[j]``, ``v`` is first ``by`` away from ``v[i]``."""
    off = np.abs(v[i : j + 1] - v[i])
    k = int(np.argmax(off >= by))
    return float(
        t[i + k - 1] + (t[i + k] - t[i + k - 1]) * (by - off[k - 1]) / (off[k] - off[k - 1])
    )


def _stood_since(t: np.ndarray, v: np.ndarray, i: int, by: float) -> float | None:
    """When ``v`` was last ``by`` away from ``v[i]``, before ``t[i]``: None where it never was."""
    end, reach = i, 64
    while end > 0:
        start = max(0, end - reach)
        away = np.flatnonzero(np.abs(v[start:end] - v[i]) >= by)
        if away.size:
            k = start + int(away[-1])
            off, after = abs(v[k] - v[i]), abs(v[k + 1] - v[i])
            return float(t[k + 1] - (t[k + 1] - t[k]) * (by - after) / (off - after))
        end, reach = start, 4 * reach
    return None


def _turns(v: np.ndarray, least: float) -> list[int]:
    """The places ``v`` turns at, with its first and its last: from each to the next it goes one
    way, but for a change of ``least`` or less."""
    steps = np.diff(v)
    moved = np.flatnonzero(steps)
    up = steps[moved] > 0.0
    places = [int(i) for i in moved[1:][up[1:] != up[:-1]]]
    turns, last = [0], 0  # ``last``: the furthest place since the last turn
    way = 0
    for k in [*places, len(v) - 1]:
        off = v[k] - v[turns[-1]] if way == 0 else (v[k] - v[last]) * way
        if way == 0:
            if abs(off) > least:
                way, last = (1 if off > 0.0 else -1), k
        elif off >= 0.0:
            last = k
        elif -off > least:
            turns.append(last)
            way, last = -way, k
    if way and last != turns[-1]:
        turns.append(last)
    return turns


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


def _repeats(term: _Values) -> tuple[float, tuple[float, ...]] | None:
    """The period of a term, and the times it repeats between; None for one that does not."""
    out: list[_Course] = []
    for k, (kind, what, reads) in enumerate(term.ops):
        if not term.moves[k]:
            out.append(_Course(at=float(term.still[k][0]), line=True))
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
        if what in ("floor", "ceil", "rint", "round", "trunc"):
            turns = turns if what in ("round", "trunc") else set()
            each = frozenset((abs(a.slope),))
            return _Course(a.at, 0.0, a.slope, True, each, frozenset(turns))
        if what in ("mod", "%", "frac"):
            by = b.at if len(args) > 1 else 1.0
            each = frozenset((abs(a.slope / by),)) if by else frozenset()
            return _Course(often=each, marks=frozenset(turns)) if by else None
        if what in ("sin", "cos", "tan", "sec", "csc", "cot"):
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
        repeats = _repeats(_part(term, k))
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
        grown = _Values.__new__(_Values)
        grown.ops, grown.moves = ops, _moving(ops)
        grown.still = [*term.still, *([None] * (len(ops) - len(term.ops)))]
        for k in range(len(term.ops), len(ops)):
            if ops[k][0] == _VALUE:
                grown.still[k] = (np.float64(ops[k][1]),) * 2
        out.append((_part(grown, at), of[key]))
    return out


def _part(term: _Values, root: int) -> _Values:
    """One operation of a term as a term."""
    read = {root}
    for k in range(root, -1, -1):
        if k in read:
            read.update(term.ops[k][2])
    out = _Values.__new__(_Values)
    out.ops = _alone(term.ops, root)
    out.moves = [term.moves[k] for k in sorted(read)]
    out.still = [term.still[k] for k in sorted(read)]
    return out


# ─── The stops ────────────────────────────────────────────────────────────────

#: For how many sets of values a term keeps its moves, for the next run at the same ones.
_KEPT = 64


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
    ) -> np.ndarray | int:
        """The stops in ``(t_start, t_end]`` of a run from ``since``, with the names as ``value``
        gives them at ``t_ref``; or about how many there are, where that is past ``most``."""
        if not any(all(value(n) != 0.0 for n in names) for names in self.factors):
            return np.empty(0)
        values = tuple(value(n) for n in self.names)
        if not all(map(math.isfinite, values)):
            return np.empty(0)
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
        found: list[np.ndarray] = []
        for term, repeats, kept in parts:
            for lo, hi, period, moves in _patterns(term, repeats, kept, a, b, until):
                if len(moves) and (hi - lo) / period * len(moves) > most:
                    return int(min((hi - lo) / period * len(moves), 1e15))
                found += [_stops_of(move, lo, hi, period, b) for move in moves]
        if not found:
            return np.empty(0)
        stops = np.unique(np.concatenate(found) + origin)
        return stops[(stops > t_start) & (stops <= t_end)]


def _patterns(term: _Values, repeats, kept: dict, a: float, b: float, until: float):
    """The term's moves from ``a`` to ``b``: ``(lo, hi, period, moves)``, where from ``lo`` to
    ``hi`` each of ``moves`` comes every ``period``, and once where that is infinite. One that
    does not repeat is read to ``until``, at ``b`` or after it."""

    def moves_in(lo: float, hi: float, tiled: bool) -> list[Move]:
        found = kept.get((lo, hi, tiled))
        if found is None:
            if len(kept) >= _KEPT:
                kept.clear()
            t, v, jumps = _sketch(term, lo, hi)
            if tiled:
                # Three periods, for the moves of the second, which are whole.
                t = np.concatenate([t[:-1] + k * (hi - lo) for k in range(3)])
                v, jumps = np.tile(v[:-1], 3), np.tile(jumps[:-1], 3)
            found = _moves(t, v, jumps)
            if tiled:
                found = [m for m in found if hi <= m.half_way < 2.0 * hi - lo]
            kept[lo, hi, tiled] = found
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


def _stops_of(move: Move, lo: float, hi: float, period: float, end: float) -> np.ndarray:
    """The stops of a move that comes every ``period`` from ``lo`` to ``hi``. One that has left
    where the run ends, and is not half way, has its stop at the end: the step that reaches the
    last output is taken past it and read back, and would be over the pulse (#1286)."""
    if math.isinf(period):
        stops, left = np.array([move.half_way]), np.array([move.left])
    else:
        n = np.arange(
            math.floor((lo - move.half_way) / period), math.ceil((hi - move.left) / period) + 1
        )
        stops, left = move.half_way + n * period, move.left + n * period
    out = stops[(stops > lo) & (stops <= hi)]
    if hi == end and np.any((left < end) & (stops > end)):
        out = np.append(out, end)
    return out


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
