"""The switch table: every comparison and kink in a model, read off the
expression tree (issue #1922, phase 2.5 of #1781).

#1781's engine gives each switch a branch variable, held between crossings and
flipped only where a crossing is located. This module lists the switches those
variables are for. Nothing reads the table yet: phase 3 does (#2050 schedules
the time and clock switches, #2051 makes every evaluation read a branch
vector). ``docs/development/switch-table.md`` has the longer account, and the
integrator contract (``docs/development/integrator-contract.md``) says what
each field is for.

**One entry per comparison or kink**, wherever an expression the engine holds
has one: a function body, a derived parameter, an event's trigger, assignment,
delay or priority, and an algebraic equation (#2032, #2033). Each entry is a
:class:`Switch`, holding:

* where it is: the expression (``where``, ``owner``) and the node's position
  in it (``path``, the child indices from the root);
* its condition as a root function g(x, t, p), the ``residual``, a tree of the
  expression's own names, oriented so that the switch's first side holds where
  g > 0 (``holds`` says whether at g = 0 too). A ``floor`` or ``%`` switch has a
  surface at each integer its residual passes, and a table function one at each
  knot (``surfaces``);
* its two ``sides``: what the switched node is worth on either side, where it
  has two (a comparison's 1 and 0, ``max(a, b)``'s a and b, ``abs(u)``'s u and
  -u);
* its ``kind``: a **jump**, where the value the expression reads jumps across
  the surface, or a **bend**, where only its slope does. A kink is a bend
  unless it can change side at a pole or an edge of its residual, or is a
  clamp whose bounds may cross. A comparison is a bend only where every
  expression it decides is continuous across its surface, read from the
  expression: an ``if`` whose two branches differ by a polynomial shown 0 on
  every part of the surface, its other factors shown finite there, whatever
  the values of the parameters and the start (see :func:`_vanishes_on`).
  Either is a jump where an expression that holds it, read as the ``if`` it
  stands for, is not shown continuous across its surface (``abs(X - c)/(X -
  c)`` is -1 below c and 1 above it, see :func:`_readers_held`), or where the
  right-hand side steps on its surface with no comparison written
  (``tanh(1/(X - c))``, ``atan2``'s cut, see :func:`_steps_held`). A linear
  table is a bend where its index cannot jump and each expression that holds
  it is shown continuous at each knot; a step table is a jump. Otherwise it
  is a jump, the conservative reading: a bend read as a jump restarts the run
  where it need not, while a jump read as a bend would carry the
  sensitivities across it without the jump's correction (contract G5).
  A kind is the form's in general, at every value of the parameters and the
  start but a set of measure zero: a jump steps across its surface, though a
  value of them may hide the step (``if(X > c, a, b)`` where a = b), and a
  bend is continuous across it wherever the model's expressions are finite,
  a bend or a singularity. At a value where one divides by 0, or takes the
  log of 0, near the surface, a step may come that no form of the expression
  shows (``tanh((X - c)/k)`` at k = 0), and the table does not read it: that
  is the model's singularity, not a switch (see "Surfaces", below);
* what its condition ``reads``, functions followed to what they read: only
  parameters (``parameter``), time and parameters (``time``), a counter clock,
  alone or with time (``clock``, contract D7), or any other state (``state``);
* whether a branch is not finite past its own surface, or not finite on the
  surface itself (contract D8: ``not_finite_past``, ``not_finite_on_surface``,
  and the table's :class:`Mark` records, which say which operation it is; its
  ``quiet`` says which of the latter go to 0 or stay bounded as the surface
  nears);
* whether the condition, or anything feeding it, reads a delayed value
  (``delayed``), and whether the system reads the switch: a reaction's rate,
  functions and derived parameters followed, or an algebraic equation
  (``in_rhs``).

**A counter clock** (contract D7) is a species made at a constant rate and
changed otherwise only by events: no reaction consumes it, and every reaction
that makes it has a rate that reads no state, no time and no table, functions
and derived parameters followed. Any constant rate counts, and an event may set
it. An observable whose every entry is a clock reads a clock.

**What the pass does not decide.** Whether a switch is a jump can rest on a
parameter's value (``((u-c)/D)^(a-1)`` vanishes at u = c only for a > 1); such
a switch is listed as a jump. Whether a time condition can be solved in closed
form is #2050's question. The smooth pulses of #1286 flip no branch, and
``atan2``'s cut (a jump of 2 pi where its first argument crosses 0 with its
second below 0) is no comparison or kink of the text, so neither is listed;
a bend on the cut is a jump.

**Depth.** As in :mod:`bngsim._expr_tree`, nothing recurses on a tree or on
a chain of functions: the walks keep explicit stacks. The polynomial reading
of an expression stops at a size cap and keeps what lies past it as one
opaque factor, and reads each node once, so the switches and their residuals
take time linear in a nest's size. A chain of functions each of which reads
the next twice is read once per function too, a polynomial's key made once
and shared (:class:`_Key`): 40 deep in a fraction of a second, where written
out it would hold 2^40 terms. Where switches nest in one another's
conditions or in a bend's branches, each is read against every switch it
holds, and D8's marks pair each ``if`` with each restricted operation in its
branches, so such a nest takes time that grows as the square of its depth:
0.4 s at a depth of 1,000 for ``max(max(…), i)``, and 5.2 s for
``if(X > i, sqrt(X - i), …)``.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import operator
import re
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial, reduce
from types import MappingProxyType
from typing import Any, NamedTuple, TypeGuard, cast

from bngsim._expr_tree import (
    AlgebraicEquation,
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
    fold,
    parse,
    to_exprtk,
    walk_shared,
    with_children,
)
from bngsim._surface_limits import Nearing, QuietParts, quiet_parts

__all__ = [
    "KINDS",
    "READS",
    "SURFACES",
    "Clock",
    "Event",
    "Mark",
    "ModelText",
    "Reaction",
    "Switch",
    "SwitchTable",
    "TableSpec",
    "read_switches",
    "switch_table",
]

#: What a switch's condition reads, from least to most.
READS = ("parameter", "time", "clock", "state")
#: What happens to the value an expression reads at a switch's surface.
KINDS = ("jump", "bend")
#: Where a switch's surfaces lie: at g = 0, at each integer or half-integer g
#: passes, or at each of a table function's knots.
SURFACES = ("zero", "integers", "half-integers", "knots")

# Built-ins whose value steps at each integer (or half-integer) of their
# argument.
_INTEGER_STEPS = frozenset(("floor", "ceil", "trunc", "frac"))
_HALF_INTEGER_STEPS = frozenset(("round", "rint"))
# Built-ins that read their arguments as truth values.
_TRUTH_FUNCS = frozenset(("not", "mand", "mor"))
# Built-ins whose value is already a truth value: as a condition, they are no
# switch beyond their own.
_TRUTH_VALUED = _TRUTH_FUNCS | frozenset(("equal", "not_equal", "inrange"))
# Kinks: their value is continuous across their surfaces.
_KINKS = frozenset(("max", "min", "abs", "clamp"))
# The sites whose residual is a condition's: an ``if``'s, or what reads one as
# truth.
_CONDITIONS = frozenset(("compare", "truth", "inrange", "equal", "not_equal"))
# The prefix of the names the engine reads its rateOf buffer by: state.
_RATE_OF_PREFIX = "rate_of__"

# How far the polynomial reading of an expression goes before it keeps what is
# left as one opaque factor: terms in one polynomial, and the power a sum is
# expanded to.
_MAX_TERMS = 64
_MAX_EXPANDED_POWER = 4


# ─── The model as the pass reads it ───────────────────────────────────────────


class Reaction(NamedTuple):
    """One reaction, as far as a clock is concerned: what it consumes and
    makes (0-based species indices, repeated by stoichiometry), how its rate is
    written (``elementary``, ``functional`` or ``mm``), and the names its rate
    reads (the function of a functional rate, the parameters of an elementary
    or Michaelis-Menten one). ``whole_flux`` is a functional rate that is the
    reaction's whole flux, as an SBML kinetic law is, not a rate constant the
    engine multiplies by the reactants."""

    reactants: tuple[int, ...]
    products: tuple[int, ...]
    rate_law: str
    rate: tuple[str, ...]
    whole_flux: bool = False


@dataclass(frozen=True)
class Event:
    """An event's expressions as the engine holds them, and the species its
    assignments set (0-based)."""

    id: str
    trigger: str
    assignments: tuple[tuple[int, str], ...] = ()
    delay: str = ""
    priority: str = ""


@dataclass(frozen=True)
class TableSpec:
    """A table function: the name expressions call it by (``tfun_<name>()``
    calls the table ``name``), the name it is read at (``None`` for time),
    its interpolation (``linear`` or ``step``), its knots, and its values at
    them (``()`` where not given, which reads them as unknown)."""

    name: str
    index: str | None
    method: str
    xs: tuple[float, ...]
    ys: tuple[float, ...] = ()


#: How far, in ulps of a table's largest value, a table may turn or jump at a
#: knot, or leave the line through two others, and still be straight there.
_TABLE_STRAIGHT_ULPS = 16.0


def breaking_knots(method: str, xs: Sequence[float], ys: Sequence[float]) -> tuple[int, ...]:
    """The knots a table breaks at, by index: where a ``linear`` table bends, or
    a ``step`` table jumps (never its first knot, below which it holds the same
    value). Between two of them the table is one line, or one value; before the
    first and after the last it is its first and its last value.

    The run stops where a table on the time or a clock passes one of these and
    nowhere else (:mod:`._crossing_schedule`), and the held copy numbers the
    table's pieces by them (:mod:`._held`, :mod:`._held_roots`)."""
    n = len(xs)
    step = method.lower() == "step"
    every = range(1 if step else 0, n)
    if not all(map(math.isfinite, (*xs, *ys))):
        return tuple(every)
    eps = _TABLE_STRAIGHT_ULPS * math.ulp(max(map(abs, ys)))
    if step:
        found = [j for j in every if abs(ys[j] - ys[j - 1]) > eps]
    else:
        width = [xs[j + 1] - xs[j] for j in range(n - 1)]
        # Flat outside the table, so that it may bend at its ends too.
        slope = [0.0, *((ys[j + 1] - ys[j]) / width[j] for j in range(n - 1)), 0.0]
        beside = [width[0], *width, width[-1]]
        found = [
            j
            for j in every
            if abs((slope[j + 1] - slope[j]) * min(beside[j], beside[j + 1])) > eps
        ]
    # Turns that are each within rounding add up along a stretch of many knots.
    # Where they do, the stretch breaks at every knot of it.
    out = set(found)
    ends = [0, *found, n - 1]
    for i, (a, b) in enumerate(zip(ends, ends[1:], strict=False)):
        level = step or i in (0, len(found))
        turn = 0.0 if level or a == b else (ys[b] - ys[a]) / (xs[b] - xs[a])
        inside = range(a, b if step and b in out else b + 1)
        if any(abs(ys[a] + turn * (xs[k] - xs[a]) - ys[k]) > eps for k in inside):
            out.update(k for k in range(a, b + 1) if k in every)
    return tuple(sorted(out))


@dataclass(frozen=True)
class ModelText:
    """A model as the pass reads it: its expressions as text, and what a clock
    and a name's meaning need.

    ``functions`` and ``parameters`` are ``(name, text)`` in declaration
    order, a primary parameter's text being ``""``. ``observables`` are
    ``(name, ((species, factor), ...))``. ``fixed`` and ``live_volume`` are
    species that cannot be clocks: held, or in a compartment whose size moves.
    ``algebraic`` holds the residuals of algebraic equations ``0 = g``, as text
    or trees, which no loader makes yet (#2032, #2033)."""

    functions: tuple[tuple[str, str], ...] = ()
    parameters: tuple[tuple[str, str], ...] = ()
    observables: tuple[tuple[str, tuple[tuple[int, float], ...]], ...] = ()
    species: tuple[str, ...] = ()
    fixed: frozenset[int] = frozenset()
    live_volume: frozenset[int] = frozenset()
    reactions: tuple[Reaction, ...] = ()
    events: tuple[Event, ...] = ()
    tables: tuple[TableSpec, ...] = ()
    algebraic: tuple[str | Node | AlgebraicEquation, ...] = ()

    @classmethod
    def of(cls, model) -> ModelText:
        """Read a loaded model: a :class:`bngsim.Model` or its core.

        A function's declared text is read, not the evaluation text the #333
        zero-base logarithm guard puts in its place: the guard adds an equality
        whose two branches agree in the limit, which is no switch of the
        model's."""
        core = getattr(model, "_core", model)
        read = _texts_read.by_core
        if read is not None and id(core) in read:
            return read[id(core)][1]
        data = core.codegen_data()
        params = data["parameters"]
        param_names = [p["name"] for p in params]
        function_names = [f["name"] for f in data["functions"]]
        observable_names = [o["name"] for o in data["observables"]]
        # A network of 50,000 reactions has a few dozen rate constants.
        named: dict[tuple[int, ...], tuple[str, ...]] = {}

        def rate_names(r: dict) -> tuple[str, ...]:
            if r["type"] == "functional":
                return (r["function_name"],)
            at = tuple(r["rate_param_indices"])
            names = named.get(at)
            if names is None:
                names = tuple(param_names[i] for i in at if 0 <= i < len(param_names))
                named[at] = names
            return names

        def index_name(t: dict) -> str | None:
            kind = t["index_kind"]
            if kind == "parameter":
                return param_names[t["index_param_idx"]]
            if kind == "observable":
                return observable_names[t["index_obs_idx"]]
            if kind == "function":
                return function_names[t["index_func_idx"]]
            return None

        species = data["species"]
        text = cls(
            functions=tuple((f["name"], f["expression"]) for f in data["functions"]),
            parameters=tuple(
                (p["name"], "" if p["is_const"] else p["expression"]) for p in params
            ),
            observables=tuple(
                (o["name"], tuple((int(i), float(w)) for i, w in o["entries"]))
                for o in data["observables"]
            ),
            species=tuple(s["name"] for s in species),
            fixed=frozenset(i for i, s in enumerate(species) if s["fixed"]),
            live_volume=frozenset(
                i for i, s in enumerate(species) if s.get("ode_live_volume_idx0", -1) >= 0
            ),
            reactions=tuple(
                Reaction(
                    reactants=tuple(r["reactants"]),
                    products=tuple(r["products"]),
                    rate_law=r["type"],
                    rate=rate_names(r),
                    whole_flux=r["type"] == "functional" and not r["apply_species_factor"],
                )
                for r in data["reactions"]
            ),
            events=tuple(
                Event(
                    id=str(e.get("id") or ""),
                    trigger=e.get("trigger") or "",
                    assignments=tuple((int(i), text) for i, text in e.get("assignments", ())),
                    delay=e.get("delay_expr") or "",
                    priority=e.get("priority_expr") or "",
                )
                for e in core.events_as_written()
            ),
            tables=tuple(
                TableSpec(
                    name=t["name"],
                    index=index_name(t),
                    method=t["method"],
                    xs=tuple(float(x) for x in t["xs"]),
                    ys=tuple(float(y) for y in t["ys"]),
                )
                for t in core.table_function_tables
            ),
        )
        text = in_domain(_clock_called(_tables_called(text)))
        if read is not None:
            read[id(core)] = (core, text)
        return text


class _TextsRead(threading.local):
    """By core, the core and its :class:`ModelText`, while :func:`texts_read_once` holds."""

    by_core: dict[int, tuple[Any, ModelText]] | None = None


_texts_read = _TextsRead()


@contextmanager
def texts_read_once() -> Iterator[None]:
    """Within it, :meth:`ModelText.of` reads a model once on this thread. For a stretch of work
    that asks several times and changes no model it has asked of: on 58,000 reactions a reading
    takes 0.1 s."""
    outer = _texts_read.by_core
    _texts_read.by_core = {} if outer is None else outer
    try:
        yield
    finally:
        _texts_read.by_core = outer


def _tables_called(text: ModelText) -> ModelText:
    """``text`` with each table that is named without brackets called: ``2*tfun_kf`` as
    ``2*tfun_kf()``. ExprTk reads the two as one."""
    if not text.tables:
        return text
    bare = re.compile(
        r"(?<![A-Za-z0-9_.])tfun_(?:"
        + "|".join(re.escape(t.name) for t in text.tables)
        + r")(?![A-Za-z0-9_.])(?!\s*\()"
    )

    return _each_text(text, lambda t: bare.sub(lambda m: m[0] + "()", t))


#: A number, exponent included, or a name with the bracket after it. A number is read first, so
#: the ``time`` of ``2time`` is a name, as ExprTk reads it, and that of ``x2time`` is not.
_NUMBER_OR_NAME = re.compile(r"[0-9][0-9.]*(?:[eE][+-]?[0-9]+)?|[A-Za-z_][A-Za-z0-9_.]*(?:\s*\()?")


def _clock_called(text: ModelText) -> ModelText:
    """``text`` with a bare ``time`` called: ``if(time>=5,k,0)`` as ``if(time()>=5,k,0)``. ExprTk
    reads the two as one, unless the model has a symbol of that name, which the bare word then is
    (#776). Left bare, the clock would be a name the model does not declare, and a switch at a
    time would be looked for as one of the state, whose instant is known only to a rounding."""
    if any(
        name == "time"
        for names in (text.functions, text.parameters, text.observables)
        for name, _ in names
    ):
        return text

    def called(t: str) -> str:
        if "time" not in t:
            return t
        return _NUMBER_OR_NAME.sub(lambda m: "time()" if m[0] == "time" else m[0], t)

    return _each_text(text, called)


def _each_text(text: ModelText, called: Callable[[str], str]) -> ModelText:
    """``text`` with every formula of it, a function's to an event's priority, put through
    ``called``."""
    return replace(
        text,
        functions=tuple((n, called(t)) for n, t in text.functions),
        parameters=tuple((n, called(t)) for n, t in text.parameters),
        events=tuple(
            replace(
                e,
                trigger=called(e.trigger),
                assignments=tuple((i, called(t)) for i, t in e.assignments),
                delay=called(e.delay),
                priority=called(e.priority),
            )
            for e in text.events
        ),
    )


# ─── The table ────────────────────────────────────────────────────────────────


@dataclass(frozen=True, eq=False)
class Switch:
    """One comparison or kink. The module's docstring says what each field
    holds; what it does not:

    ``part`` numbers the surfaces of one node that has several: an n-ary
    ``max`` or ``min`` (read as a left fold, part k comparing the larger, or
    smaller, of the first k+1 arguments with the next), ``clamp``, ``iclamp``
    and ``inrange``. ``construct`` names the node: ``compare``, ``truth`` (a
    value read as true where it is not 0), a built-in's name (``mod`` for
    ``%`` too), or ``table``.

    ``holds`` is where the first side holds: ``>`` or ``>=`` g, ``==`` or
    ``!=`` (a switch that holds only on its surface, or everywhere but on it),
    or ``""`` for one with a surface at each integer, half-integer or knot.

    ``surface`` is the id of the first switch with the same surfaces: the same
    zero set of the same residual, up to a factor (``x > c`` and ``c >= x``
    cross together), or for a switch with many surfaces, the same residual and
    knots. ``clocks`` are the clock species (0-based) the condition reads, and
    ``names`` every parameter, observable and species name it reads, functions
    and derived parameters followed."""

    id: int
    where: str
    owner: str
    path: tuple[int, ...]
    part: int
    construct: str
    holds: str
    node: Node
    residual: Node
    surfaces: str
    knots: tuple[float, ...]
    sides: tuple[Node, Node] | None
    kind: str
    reads: str
    names: frozenset[str]
    clocks: frozenset[int]
    delayed: bool
    in_rhs: bool
    surface: int
    not_finite_past: frozenset[int]
    not_finite_on_surface: bool

    def __repr__(self) -> str:
        return (
            f"Switch({self.id}, {self.where} {self.owner!r}, {self.construct} "
            f"{to_exprtk(self.residual)!r} {self.holds or self.surfaces}, {self.kind}, "
            f"reads {self.reads})"
        )


@dataclass(frozen=True)
class Mark:
    """One branch contract D8 marks: switch ``switch``'s side ``side`` (0, the
    side that holds where g > 0, or 1) feeds ``op`` (``sqrt``, ``^``, ``log``,
    ``/``, ...) an argument that is 0 on the surface. With ``on_surface``
    False, held past its surface the argument may change sign and the operation
    not be finite: read loosely, since a wrong mark costs only a check. With
    ``on_surface`` True, the operation is not finite where its argument is 0,
    on the surface itself, and the argument is shown 0 on some part of it.
    ``owner`` is the expression the operation is in, and ``text`` the
    operation."""

    switch: int
    side: int
    op: str
    owner: str
    text: str
    on_surface: bool


@dataclass(frozen=True)
class Clock:
    """A counter clock: its species (0-based), its name, the observables that
    read it alone, whether a reaction makes it (``made``; one that no reaction
    changes keeps its value between events, a clock at rate 0), and whether an
    event sets it."""

    species: int
    name: str
    observables: tuple[str, ...]
    made: bool
    event_set: bool


@dataclass(frozen=True)
class SwitchTable:
    """Every switch of a model, in the order its expressions were read (its
    functions, derived parameters, events and algebraic equations, each walked
    parents first, left to right); its clocks; its D8 marks; and any name an
    expression reads that the model does not declare, read as state. And, in ``atan2_cut``, the
    first function or derived parameter in the rates with an ``atan2`` that a run may take across
    its cut, a jump that no switch stands for: a run's columns are wrong past it."""

    switches: tuple[Switch, ...]
    clocks: tuple[Clock, ...]
    marks: tuple[Mark, ...]
    unresolved: frozenset[str]
    atan2_cut: str | None = None
    #: By ``(switch, side)``, the parts of the branch that hold what is marked
    #: not finite on its surface, where each goes to 0 there or stays bounded
    #: (:mod:`bngsim._surface_limits`).
    quiet: Mapping[tuple[int, int], QuietParts] = field(default_factory=dict)
    #: The switches on what a guard adds up, where every rate that reads one
    #: goes to 0 with that sum: ``N > 0`` in ``if(N > 0, b*S*I/N, 0)``. By
    #: switch, 1 where its residual is the sum and -1 where it is its negative.
    fading: Mapping[int, int] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.switches)

    def __iter__(self) -> Iterator[Switch]:
        return iter(self.switches)

    def __getitem__(self, i: int) -> Switch:
        return self.switches[i]

    def owned_by(self, owner: str) -> tuple[Switch, ...]:
        """The switches in one expression."""
        return tuple(s for s in self.switches if s.owner == owner)


def switch_table(model) -> SwitchTable:
    """The switch table of a loaded model (a :class:`bngsim.Model` or its
    core)."""
    return read_switches(ModelText.of(model))


# ─── Polynomials ──────────────────────────────────────────────────────────────
#
# Whether an `if` is continuous across a surface, whether an argument vanishes
# on one, and whether two residuals are one surface, are each read by writing
# expressions as polynomials: a sum of terms, each a number times a product of
# factors raised to real powers. A factor is
#
#   ("s", name)          a name no function or derived parameter stands for;
#   ("t",)               time;
#   ("k", site)          a switched node, whose sides can be put in its place;
#   ("p", key, sign)     a power of a sum: the sum, up to a positive number and
#                        with its sign where the power is not whole, keyed by
#                        its own terms;
#   ("a", number)        any other subtree, kept whole: one number for each
#                        kind of node with the same children's polynomials,
#                        so exp(f) is one factor wherever f is written, as a
#                        function's name or as its body.

_Monomial = tuple  # sorted ((factor, exponent), ...)
_Poly = dict  # {monomial: coefficient}
#: What :meth:`_Model.poly` reads a switched node as, by its id: a factor
#: that stands for its value, or a polynomial read in its place.
_Switched = Mapping[int, tuple | _Poly]


def _snap(e: float) -> float:
    """An exponent with the rounding of its arithmetic taken off: within 1e-9
    of a whole number, that number (``0.1 + 0.2 - 0.3`` is 0, three thirds
    are 1); otherwise kept to 12 digits. One past a double's range is kept as
    it is."""
    if not math.isfinite(e):
        return e
    r = round(e)
    if abs(e - r) <= 1e-9:
        return float(r)
    return float(f"{e:.12g}")


def _mono_mul(a: _Monomial, b: _Monomial, sign: float = 1.0) -> _Monomial:
    out = dict(a)
    for f, e in b:
        e2 = _snap(out.get(f, 0.0) + sign * e)
        if e2 == 0:
            out.pop(f, None)
        else:
            out[f] = e2
    return tuple(sorted(out.items()))


def _poly_add(a: _Poly, b: _Poly, scale: float = 1.0) -> _Poly:
    out = dict(a)
    for m, c in b.items():
        old = out.get(m, 0.0)
        v = old + scale * c
        # Two coefficients that cancel up to their rounding sum to 0.
        if abs(v) <= 1e-12 * max(abs(old), abs(scale * c)):
            out.pop(m, None)
        else:
            out[m] = v
    return out


def _poly_mul(a: _Poly, b: _Poly) -> _Poly | None:
    if len(a) * len(b) > _MAX_TERMS * _MAX_TERMS:
        return None
    out: _Poly = {}
    for ma, ca in a.items():
        for mb, cb in b.items():
            out = _poly_add(out, {_mono_mul(ma, mb): ca * cb})
    return out if len(out) <= _MAX_TERMS else None


def _poly_scale(a: _Poly, c: float, m: _Monomial = ()) -> _Poly:
    # A product past a double's range at the small end is 0, and no term.
    out = {_mono_mul(k, m): v * c for k, v in a.items()} if c != 0 else {}
    return {k: v for k, v in out.items() if v != 0}


def _is_constant(f: tuple, constant: frozenset[str]) -> bool:
    """Whether a factor is a primary parameter, which no run changes."""
    return f[0] == "s" and f[1] in constant


def _normal_form(p: _Poly, constant: frozenset[str]) -> tuple[float, _Monomial, _Poly]:
    """``(c, m, q)`` with ``p == c * m * q``: ``c`` a number and ``m`` a
    product of parameters, taken from the term of ``p`` that sorts first by
    what it holds beyond parameters, so that ``q`` is the same for ``p`` and
    for ``p`` times a number and parameters."""

    def free(m: _Monomial) -> _Monomial:
        return tuple(fe for fe in m if not _is_constant(fe[0], constant))

    m0 = min(p, key=lambda m: (free(m), m))
    c0 = p[m0]
    mc = tuple(fe for fe in m0 if _is_constant(fe[0], constant))
    return c0, mc, {_mono_mul(m, mc, -1.0): c / c0 for m, c in p.items()}


class _Key(tuple):
    """A polynomial's key, its hash kept once taken. A power of a sum holds
    its sum's key in its factor, so keys nest as deep as functions read one
    another, and one read twice at each step (``f1/(1 + f1)`` down a chain
    of such functions) holds a tree that doubles with each. A hash taken
    anew, or two equal keys compared term by term, would walk all of it; a
    hash kept, and each key made once while a model is read
    (:data:`_keys`), so that equal keys are one object, walk each key once.

    Two keys that are not one object are told apart, and put in order, by a
    digest of their terms, kept once taken, each key they hold standing in it
    by its own digest. Compared term by term, as tuples are, two keys a chain
    deep would walk the chain to find where they part, and again to order
    them, at each level of it: 40 deep, the whole read took 9 s that way, and
    takes 0.7 s with the digest. Equal keys have one digest, so keys whose
    digests differ are not equal; keys whose digests agree are compared term
    by term, as before. The order is no longer the tuples' order, but it is
    one order, the same in every run, which is all that sorting a monomial's
    factors asks of it."""

    def __hash__(self) -> int:
        h = self.__dict__.get("hash")
        if h is None:
            h = self.__dict__["hash"] = tuple.__hash__(self)
        return h

    def _digest(self) -> bytes:
        d = self.__dict__.get("digest")
        if d is None:
            # The keys within first, innermost first, so that none recurses.
            todo = [self]
            while todo:
                if "digest" in todo[-1].__dict__:
                    todo.pop()
                    continue
                missing: list[_Key] = []
                d = _key_digest(todo[-1], missing)
                if missing:
                    todo.extend(missing)
                else:
                    todo.pop().__dict__["digest"] = d
            d = self.__dict__["digest"]
        return d

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if isinstance(other, _Key) and self._digest() != other._digest():
            return False
        return tuple.__eq__(self, other)

    def __ne__(self, other: object) -> bool:
        same = self.__eq__(other)
        return same if same is NotImplemented else not same

    def __lt__(self, other: tuple) -> bool:
        if isinstance(other, _Key):
            return self is not other and self._digest() < other._digest()
        return tuple.__lt__(self, other)

    def __le__(self, other: tuple) -> bool:
        if isinstance(other, _Key):
            return self is other or self._digest() <= other._digest()
        return tuple.__le__(self, other)

    def __gt__(self, other: tuple) -> bool:
        if isinstance(other, _Key):
            return self is not other and self._digest() > other._digest()
        return tuple.__gt__(self, other)

    def __ge__(self, other: tuple) -> bool:
        if isinstance(other, _Key):
            return self is other or self._digest() >= other._digest()
        return tuple.__ge__(self, other)


def _number_text(x: float) -> bytes:
    """One text for numbers that are equal: ``1`` and ``1.0``, ``0.0`` and
    ``-0.0``. A whole number is written in full, any other exactly."""
    if isinstance(x, float):
        if not math.isfinite(x):
            return repr(x).encode()
        if not x.is_integer():
            return x.hex().encode()
    return str(int(x)).encode()


def _key_digest(key: _Key, missing: list[_Key]) -> bytes:
    """The digest of a key's terms: a key within stands in it by its own
    digest, so each is taken once. A key within whose digest is not yet taken
    is put in ``missing``, and what is returned is then no digest.
    Polynomials hold tuples, names, numbers and keys only."""
    h = hashlib.blake2b(digest_size=16)
    h.update(b"(")
    stack = [iter(key)]
    while stack:
        for x in stack[-1]:
            if isinstance(x, _Key):
                d = x.__dict__.get("digest")
                if d is None:
                    missing.append(x)
                else:
                    h.update(b"K" + d)
            elif isinstance(x, tuple):
                h.update(b"(")
                stack.append(iter(x))
                break
            elif isinstance(x, str):
                b = x.encode()
                h.update(b"s%d:" % len(b) + b)
            elif isinstance(x, (int, float)):
                h.update(b"n" + _number_text(x) + b";")
            elif x is None:
                h.update(b"N")
            else:
                raise TypeError(f"a polynomial's key holds {type(x).__name__}")
        else:
            stack.pop()
            h.update(b")")
    return h.digest()


#: Each :class:`_Key` made while :func:`read_switches` reads a model, by
#: itself: ``None`` outside it.
_keys: dict[_Key, _Key] | None = None


def _made(terms) -> _Key:
    k = _Key(terms)
    return k if _keys is None else _keys.setdefault(k, k)


def _poly_key(p: _Poly, constant: frozenset[str]) -> tuple:
    """A key for ``p`` up to a factor of a number and parameters: the same
    for ``x - c`` and ``2*c - 2*x``, or ``w*x - c`` and ``x - c/w``.
    Coefficients are kept to 12 digits."""
    if not p:
        return ()
    _, _, q = _normal_form(p, constant)
    return _made(sorted((m, float(f"{c:.12g}")) for m, c in q.items()))


def _multiple(p: _Poly, g: _Poly) -> _Monomial | None:
    """The monomial ``m`` with ``p == c * m * g`` for a number ``c``, or
    ``None``."""
    if not p or not g or len(p) != len(g):
        return None
    # A monomial multiple has g's coefficients times one number: a cheap test
    # that turns most candidates away first, a little looser than the exact
    # one below.
    sp = sorted(abs(v) for v in p.values())
    sg = sorted(abs(v) for v in g.values())
    r = sp[-1] / sg[-1]
    if not all(
        math.isclose(a, r * b, rel_tol=1e-8, abs_tol=0.0) for a, b in zip(sp, sg, strict=False)
    ):
        return None
    mp, cp = min(p.items())
    for mg, cg in g.items():
        m = _mono_mul(mp, mg, -1.0)
        q = _poly_scale(g, cp / cg, m)
        if len(q) == len(p) and all(
            k in q and math.isclose(q[k], v, rel_tol=1e-9, abs_tol=0.0) for k, v in p.items()
        ):
            return m
    return None


def _power(base: _Poly, e: float, constant: frozenset[str]) -> _Poly | None:
    """``base ** e`` as a polynomial, where it is one: a single term to any
    power (its number positive, or the power whole), a sum to a whole power up
    to the cap, and otherwise a power of the sum kept as one factor.

    A factor to an even power, raised to a power that is not whole, is no
    power of the factor where that would drop its sign: ``sqrt(X^2)`` is
    ``abs(X)``, not ``X``, so it is kept whole (``None``). So is a product of
    two or more factors to odd powers, a sum among them: ``sqrt(k*d)`` is a
    number where both are below 0, and ``sqrt(k)*sqrt(d)`` is not, so that
    the algebra would hold the one where the other is no number. So is a
    power past a double's range (``X^1e400``)."""
    if not math.isfinite(e):
        return None
    whole = float(e).is_integer()
    if not base:
        return {} if e > 0 else None
    if e == 0:
        return {(): 1.0}
    if len(base) == 1:
        ((m, c),) = base.items()
        if not whole and (
            c < 0
            or any(_is_even(x) and not _is_even(x * e) for _, x in m)
            or sum(1 for _, x in m if _is_odd(x)) > 1
        ):
            return None
        coefficient = _real_power(c, e)
        if coefficient is None or not all(math.isfinite(x * e) for _, x in m):
            return None
        return {tuple((f, _snap(x * e)) for f, x in m): coefficient}
    if whole and 0 <= e <= _MAX_EXPANDED_POWER:
        out: _Poly = {(): 1.0}
        for _ in range(int(e)):
            nxt = _poly_mul(out, base)
            if nxt is None:
                return None
            out = nxt
        return out
    # base = c0 * mc * q, mc a product of parameters: the power of q is one
    # factor, keyed by q, with q's sign where the power is not whole. Not
    # where mc holds a factor to an odd power, beside q, or to an even power
    # that the power leaves not even: sqrt(k^2 + k^2*n^2) is
    # abs(k)*sqrt(1 + n^2), not k*sqrt(1 + n^2).
    c0, mc, _ = _normal_form(base, constant)
    if not whole and any(_is_odd(x) or (_is_even(x) and not _is_even(x * e)) for _, x in mc):
        return None
    sign = 1 if whole or c0 > 0 else -1
    coefficient = _real_power(c0 if whole else abs(c0), e)
    if coefficient is None or not all(math.isfinite(x * e) for _, x in mc):
        return None
    factor = (("p", _poly_key(base, constant), sign), e)
    return {tuple(sorted([*((f, _snap(x * e)) for f, x in mc), factor])): coefficient}


def _real_power(c: float, e: float) -> float | None:
    """``c ** e`` where it is a finite number not 0: ``None`` past a double's
    range at either end (``2^2000``, ``1/1e-320``, ``2^-2000``), which is
    then no polynomial."""
    try:
        out = c**e
    except (OverflowError, ZeroDivisionError):
        return None
    ok = isinstance(out, float | int) and math.isfinite(out) and out != 0
    return out if ok else None


def _is_even(x: float) -> bool:
    return float(x).is_integer() and int(x) % 2 == 0


def _is_odd(x: float) -> bool:
    return float(x).is_integer() and int(x) % 2 == 1


_ARITHMETIC = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "^": operator.pow,
}


def _number(n: Node) -> float | None:
    """The value of a subtree of numbers and arithmetic (``1.0/2.0``), or
    ``None``."""
    values: list[float] = []
    stack: list[tuple[Node, bool]] = [(n, False)]
    while stack:
        node, done = stack.pop()
        if isinstance(node, (Num, Const)):
            values.append(node.value)
        elif isinstance(node, Neg) and done:
            values.append(-values.pop())
        elif isinstance(node, Arith) and done:
            b, a = values.pop(), values.pop()
            try:
                v = _ARITHMETIC[node.op](a, b)
            except (KeyError, ArithmeticError, ValueError):
                return None
            if isinstance(v, complex) or not math.isfinite(v):
                return None
            values.append(float(v))
        elif isinstance(node, (Neg, Arith)):
            stack.append((node, True))
            stack.extend((c, False) for c in reversed(node.children))
        else:
            return None
    return values[0]


# A built-in of a number within this share of its argument of 0 may be 0: its
# argument's rounding moves it as far.
_ROUNDED = 1e-12
# Built-ins of one argument that are not 0 at any number.
_NEVER_ZERO = frozenset(("cosh", "exp", "erfc"))

# Built-ins of one argument whose value at a number the pass works out:
# Python's ``math`` reads the same C library.
_FOLDED_FUNCS: dict[str, Callable[[float], float]] = {
    "abs": abs, "acos": math.acos, "acosh": math.acosh, "asin": math.asin,
    "asinh": math.asinh, "atan": math.atan, "atanh": math.atanh, "ceil": math.ceil,
    "cos": math.cos, "cosh": math.cosh, "erf": math.erf, "erfc": math.erfc,
    "exp": math.exp, "expm1": math.expm1, "floor": math.floor,
    "log": math.log, "log10": math.log10, "log1p": math.log1p, "log2": math.log2,
    "sin": math.sin, "sinh": math.sinh, "sqrt": math.sqrt, "tan": math.tan,
    "tanh": math.tanh, "trunc": math.trunc,
}  # fmt: skip

# Nodes that read a model's function, a delayed value or a table, and the
# functions the engine adds to ExprTk's: each is a function with side effects
# to ExprTk, so never a number to its compiler, whatever its arguments. A
# name, the time and any other node with no arguments are not one either (see
# _fold_one).
_READS = (Call, Delay, TableFunction)
_ENGINE_FUNCS = frozenset(("ln", "rint", "round", "sign", "tgamma", "mratio"))


# What a built-in of one argument is worth at a number, for a polynomial: the
# engine's ``ln`` is ``log``, whatever its compiler folds.
_NUMBER_FUNCS: dict[str, Callable[[float], float]] = {**_FOLDED_FUNCS, "ln": math.log}


def _fold_kids(n: Node) -> tuple[Node, ...]:
    if isinstance(n, _READS) or (isinstance(n, Func) and n.name in _ENGINE_FUNCS):
        return ()
    return n.children


def _worked_out(f: Callable[[], float]) -> float:
    """``f()``, or NaN where it fails or is not a finite real number: a
    number the compiler works out that the pass does not."""
    try:
        v = f()
    except (KeyError, ArithmeticError, ValueError):
        return math.nan
    if isinstance(v, complex) or not math.isfinite(v):
        return math.nan
    return float(v)


_COMPARE: dict[str, Callable[[float, float], bool]] = {
    "<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b, "!=": lambda a, b: a != b,
}  # fmt: skip
_TRUTH: dict[str, Callable[[bool, bool], bool]] = {
    "and": lambda a, b: a and b, "&": lambda a, b: a and b,
    "or": lambda a, b: a or b, "|": lambda a, b: a or b,
    "nand": lambda a, b: not (a and b), "nor": lambda a, b: not (a or b),
    "xor": lambda a, b: a != b, "xnor": lambda a, b: a == b,
}  # fmt: skip


def _fold_one(n: Node, values: list[float | None]) -> float | None:
    if isinstance(n, (Num, Const)):
        return n.value
    if not values:
        return None
    if isinstance(n, If):
        # ExprTk keeps only the branch a condition that is a number picks.
        cond, then, other = values
        if cond is None:
            return None
        if math.isnan(cond):
            return math.nan if then is not None or other is not None else None
        return then if cond != 0 else other
    if isinstance(n, Arith) or (isinstance(n, Func) and n.name == "pow" and len(values) == 2):
        op = n.op if isinstance(n, Arith) else "^"
        x, y = values
        if op == "^" and y == 0.0:
            return 1.0
        if x is not None and y is not None:
            # Two numbers: 0/0 and 0 times what is not finite are NaN.
            if math.isnan(x) or math.isnan(y):
                return math.nan
            return _worked_out(lambda: _ARITHMETIC[op](x, y))
        if (op == "*" and 0.0 in (x, y)) or (op == "/" and x == 0.0):
            return 0.0
        # A number not worked out may be 0, and 0*e, 0/e and e^0 are numbers;
        # so may e/0 be, which ExprTk folds to NaN for some forms of e.
        maybe_0 = {"*": (x, y), "/": (x, y), "^": (y,)}.get(op, ())
        if any(v is not None and (v == 0.0 or math.isnan(v)) for v in maybe_0):
            return math.nan
        return None
    if isinstance(n, Logic) and n.op in ("&", "|"):
        # ExprTk's short-circuit & is 0 where a side is 0, and | is 1 where a
        # side is a number not 0, whatever the other side is.
        x, y = values
        for v in (x, y):
            if v is not None and not math.isnan(v) and (v != 0.0) == (n.op == "|"):
                return float(n.op == "|")
        known = [v for v in (x, y) if v is not None]
        if len(known) < 2:
            return math.nan if any(math.isnan(v) for v in known) else None
    nums = [v for v in values if v is not None]
    if len(nums) < len(values):
        return None
    if any(math.isnan(v) for v in nums):
        return math.nan
    if isinstance(n, Neg):
        return -nums[0]
    if isinstance(n, Compare):
        return float(_COMPARE[n.op](nums[0], nums[1]))
    if isinstance(n, Logic):
        return float(_TRUTH[n.op](nums[0] != 0, nums[1] != 0))
    if isinstance(n, Func) and n.name in ("max", "min"):
        return max(nums) if n.name == "max" else min(nums)
    if isinstance(n, Func) and n.name in _FOLDED_FUNCS and len(nums) == 1:
        return _worked_out(lambda: _FOLDED_FUNCS[n.name](nums[0]))
    return math.nan


def _folded(n: Node, folds: dict) -> float | None:
    """``n``'s value where ExprTk's compiler reads it as a number, or
    ``None``. The compiler works out every node that reads no name (``(0 >
    1)``, ``sgn(0)``), but for a model's functions and tables and the
    functions the engine adds (``ln(1)``, ``round(0.2)``). It reads ``e^0``
    as 1, and ``0 & e`` and ``1 | e`` as 0 and 1, whatever ``e`` is; ``0*e``,
    ``e*0`` and ``0/e`` as 0 where ``e`` is a name, a function, a negation or
    most larger trees, but not an operation on two names or numbers, nor some
    larger trees (``0*(1/X)`` and ``(0*(c*X))/X`` are NaN at X = 0, as is
    ``(0*(sin(Y)*2))/X``); ``X/0`` as NaN (``0/0`` too, which an
    ``if`` reads as true); and it keeps only the branch of an ``if`` that a
    condition that is a number picks. The pass works out arithmetic,
    comparisons, logic, ``max``, ``min`` and built-ins of one argument, and
    gives NaN for any other number, which may be 0: a product, a quotient or
    a power that holds one where it could decide it is read as a number too,
    as is an ``if`` it decides. It reads every ``0*e``, ``e*0`` and ``0/e`` as
    0, so this errs toward a number, and so toward a mark missed. Kept in
    ``folds``, by node id."""
    hit = folds.get(id(n))
    if hit is not None and hit[0] is n:
        return hit[1]
    stack: list[tuple[Node, bool]] = [(n, False)]
    while stack:
        m, done = stack.pop()
        hit = folds.get(id(m))
        if hit is not None and hit[0] is m:
            continue
        kids = _fold_kids(m)
        if kids and not done:
            stack.append((m, True))
            stack.extend((c, False) for c in kids)
            continue
        folds[id(m)] = (m, _fold_one(m, [folds[id(c)][1] for c in kids]))
    return folds[id(n)][1]


def _may_keep(n: Node, folds: dict) -> bool:
    """Whether ExprTk may keep ``n`` as an operation: the pass does not read
    it as a number, or reads it as one only it may be (NaN, see
    :func:`_folded`). ``X/0`` is NaN in a run, but ``(X - c)/0`` is
    infinite, with X - c's sign: so is ``(X - c)/(1 - 1)``. Where a pole may
    be, it is read as one (:func:`_pole_steps`)."""
    v = _folded(n, folds)
    return v is None or math.isnan(v)


# ─── Surfaces: where a polynomial is 0, and where it is finite ───────────────
#
# A residual g's surface g = 0 is the union of its components. g is m * g', m
# the monomial every term of g holds: each factor of m to a positive power is
# a component (the sum a power of a sum stands for is read the same way), and
# so is g' where it is a sum. ``if(X*Y > 0, ...)`` has two, X = 0 and Y = 0.
#
# That a polynomial p is 0 on a component is shown, never assumed. A term that
# holds a positive power of a factor 0 on the component is 0 there, its other
# factors finite; the other terms must cancel where the component is solved
# for a factor it holds (:func:`_solved`). A factor to a negative power must
# be shown not 0 on the component, and a factor that can be infinite (a log, a
# division the polynomial could not take in, a power a parameter sets) shown
# finite there. Names are read as free: each one any value, whatever another
# name holds, where the species they read are linearly independent (two names
# for one species are not) and no factor holds a step, a clamp or a choice,
# which may hold one value over a region. A quantity of parameters alone is
# read as neither 0 nor infinite: so what is shown holds for every value of
# the parameters and the start but a set of measure zero (``K + X`` at
# ``X = c`` is 0 only where ``K = -c``; a clock made at rate 1 from 0 is
# ``time()``, and so 0 where ``time()`` is, only at that start).
#
# That set holds the model's singularities and coincidences, which the table
# does not read: it reads the form in general. At a value of the parameters or
# the start where a quantity the model divides by, or takes the log of, is 0
# near a surface, the model's expressions are not finite there, and the run
# either reports a value that is not finite or takes it in where it is not
# shown: ``tanh((X - c)/k)`` steps from -1 to 1 at X = c where k is 0, and
# ``if(X > c, (X - c)/(K + X - c), 0)`` from 0 to 1 where K is 0. A model
# that means a step writes one. Nor is a coincidence read: the abs in
# ``if(abs(X - c) > d, 1, 0)`` is a jump only where d is 0. What holds for
# every value but such a set is what the table lists, both ways: a bend is
# continuous across its surface wherever the model's expressions are finite,
# and ``if(X > c, a, b)`` is a jump even where a = b, as it steps for every
# other value of them.
#
# A residual can change sign through a pole too (``1 - c/X`` at ``X = 0``),
# which is a surface of its own: see :func:`_poles_held`.

# How deep a proof that a factor is finite, or not 0, may go before it is read
# as not shown.
_MAX_DEPTH = 32
# The most ways of putting sides in for the switched nodes on one surface.
_MAX_SIDE_CHOICES = 16
# The most times a model's steps are read against its bends' surfaces, each
# a step and a part of a surface that read the same: past it, a bend such a
# step may lie on is a jump, unread. Each reading is a proof, and there may be
# as many as bends times steps.
_MAX_STEP_PROOFS = 50_000

# Built-ins finite wherever their arguments are (a value outside an
# operation's range is contract D8's, not a pole).
_POLE_FREE = frozenset(
    (
        "abs", "acos", "acosh", "asin", "asinh", "atan", "atan2", "avg", "ceil",
        "clamp", "cos", "cosh", "deg2grad", "deg2rad", "equal", "erf", "erfc",
        "exp", "expm1", "floor", "frac", "grad2deg", "hypot", "iclamp",
        "inrange", "mand", "max", "min", "mor", "mul", "ncdf", "not",
        "not_equal", "rad2deg", "rint", "round", "roundn", "sgn", "sign", "sin",
        "sinc", "sinh", "sqrt", "sum", "tanh", "trunc",
    )
)  # fmt: skip
# Built-ins finite wherever their arguments are and their first argument is
# not 0 (``root``'s second, too).
_POLE_AT_ZERO = frozenset(("log", "ln", "log10", "log2", "pow", "root"))
# Built-ins that may hold one value over a region of their arguments.
_FLAT = frozenset(
    (
        "ceil", "clamp", "equal", "floor", "frac", "iclamp", "inrange", "mand",
        "max", "min", "mod", "mor", "not", "not_equal", "rint", "round",
        "roundn", "sgn", "sign", "trunc",
    )
)  # fmt: skip
# Built-ins of one argument that are 0 where it is 0, and finite near it.
_ZERO_AT_ZERO = frozenset(
    (
        "asin", "asinh", "atan", "atanh", "erf", "expm1", "log1p", "sin", "sinh",
        "sqrt", "tan", "tanh",
    )
)  # fmt: skip
# Built-ins of one argument that are 1 where it is 0.
_ONE_AT_ZERO = frozenset(("cos", "cosh", "exp"))
# Built-ins of one argument that are 0 where it is 1.
_ZERO_AT_ONE = frozenset(("log", "ln", "log10", "log2"))


@dataclass(frozen=True, eq=False)
class _Component:
    """A component of a surface: the polynomial whose zero set it is, the
    factors that are 0 on it, and what it depends on."""

    poly: _Poly
    zeros: frozenset
    single: bool  # a single factor's zero set, not a sum's
    key: tuple
    support: frozenset


def _base(f: tuple) -> _Poly:
    """The polynomial a factor stands for: a power of a sum's sum, up to a
    number and parameters, or the factor itself."""
    if f[0] == "p":
        return {m: c for m, c in f[1]}
    return {((f, 1.0),): 1.0}


def _components(g: _Poly, model: _Model) -> list[_Component]:
    """The components of the surface ``g = 0`` (see above), each residual's
    once over a model: a residual is one polynomial, held by the model's
    memo, for as long as the model. A residual that is 0 everywhere, as
    ``max(X, X)``'s, has none: its switch never changes side."""
    if not g:
        return []
    hit = model.components_memo.get(id(g))
    if hit is None or hit[0] is not g:
        hit = (g, _find_components(g, model))
        model.components_memo[id(g)] = hit
    return hit[1]


def _find_components(g: _Poly, model: _Model) -> list[_Component]:
    found: dict[tuple, tuple[_Poly, set, bool]] = {}
    top: frozenset = frozenset()
    if len(g) > 1:
        key = _poly_key(g, model.constant)
        top = frozenset((("p", key, 1), ("p", key, -1)))
    todo: list[tuple[_Poly, frozenset]] = [(g, top)]
    while todo:
        p, zeros = todo.pop()
        terms = iter(p)
        common = dict(next(terms))
        for m in terms:
            d = dict(m)
            common = {f: min(e, d[f]) for f, e in common.items() if f in d}
        for f, e in sorted(common.items()):
            if e <= 0 or model.is_constant(f):
                continue
            if f[0] == "p":
                todo.append((_base(f), zeros | {f, ("p", f[1], -f[2])}))
            else:
                found.setdefault(("f", f), (_base(f), set(), True))[1].update(zeros | {f})
        if len(p) > 1:
            rest = {_mono_mul(m, tuple(common.items()), -1.0): c for m, c in p.items()}
            key = _poly_key(rest, model.constant)
            entry = found.setdefault(("p", key), (rest, set(), False))
            entry[1].update(zeros | {("p", key, 1), ("p", key, -1)})
    return [
        _Component(p, frozenset(z), single, (k, _frozen(p)), model.poly_support(p))
        for k, (p, z, single) in found.items()
    ]


def _solved(p: _Poly, g: _Poly, v: tuple, model: _Model) -> _Poly | None:
    """``p`` on the surface ``g = 0``, ``g = a*w + b`` solved for ``w``, a power
    ``v^u`` of a factor ``g`` holds, ``a`` and ``b`` free of it: ``p`` as a
    polynomial in ``w`` (each power of ``v`` it holds a whole multiple of
    ``u``, not below 0), ``w = -b/a`` put in, and the denominators cleared.
    ``{}`` where ``p`` is 0 on the surface. ``None`` where ``g`` or ``p`` is
    not of that form, or where ``a`` could be 0 on the surface, which the
    solved form would miss (``Y*X - c*Y`` is 0 at ``Y = 0`` too): ``a`` must
    be of parameters alone, or one term of parameters and negative powers, or
    ``b`` one term of parameters. Every other factor is read as free."""
    form = _solved_form(g, v, model)
    if form is None:
        return None
    unit, a, b = form

    def times_unit(e: float) -> int | None:
        return _times_unit(e, unit)

    parts: dict[int, _Poly] = {}
    for m, c in p.items():
        d = dict(m)
        k = times_unit(d.pop(v, 0.0))
        if k is None:
            return None
        parts[k] = _poly_add(parts.get(k, {}), {tuple(sorted(d.items())): c})
    degree = max(parts)
    if degree > _MAX_EXPANDED_POWER:
        return None
    minus_b = _poly_scale(b, -1.0)
    total: _Poly = {}
    for k, part in parts.items():
        term: _Poly | None = part
        for factor, times in ((minus_b, k), (a, degree - k)):
            for _ in range(times):
                term = _poly_mul(term, factor) if term is not None else None
        if term is None:
            return None
        total = _poly_add(total, term)
    return total


def _times_unit(e: float, unit: float) -> int | None:
    k = round(e / unit)
    return k if k >= 0 and math.isclose(k * unit, e, rel_tol=1e-9, abs_tol=0.0) else None


def _solved_form(g: _Poly, v: tuple, model: _Model) -> tuple[float, _Poly, _Poly] | None:
    """``g`` as ``a*w + b`` for :func:`_solved`, with ``w`` the power ``v^u``
    it holds: ``(u, a, b)``, or ``None`` where it is not of that form or ``a``
    may be 0 on the surface. Kept by the model, by ``g`` and ``v``: each
    surface is solved for each factor once."""
    key = (id(g), v)
    hit = model.solved_memo.get(key)
    if hit is not None and hit[0] is g:
        return hit[1]
    out = _find_solved_form(g, v, model)
    model.solved_memo[key] = (g, out)
    return out


def _find_solved_form(g: _Poly, v: tuple, model: _Model) -> tuple[float, _Poly, _Poly] | None:
    unit = next((e for m in g for f, e in m if f == v), 0.0)
    if unit == 0:
        return None
    a: _Poly = {}
    b: _Poly = {}
    for m, c in g.items():
        d = dict(m)
        k = _times_unit(d.pop(v, 0.0), unit)
        if k == 1:
            a = _poly_add(a, {tuple(sorted(d.items())): c})
        elif k == 0:
            b = _poly_add(b, {m: c})
        else:
            return None
    if not a:
        return None
    constant = model.is_constant
    held: list[_Poly] = []
    if all(constant(f) for m in a for f, _ in m):
        held.append(a)
    elif len(a) == 1 and all(constant(f) or e < 0 for m in a for f, e in m):
        # A negative power is not 0 where it is finite.
        held.extend({tuple((f, e) for f, e in m if e > 0): c} for m, c in a.items())
    if len(b) == 1 and all(constant(f) for m in b for f, _ in m):
        held.append(b)
    if not any(_drawn_nonzero(h, model) for h in held):
        return None
    return unit, a, b


def _vanishes_on(p: _Poly, g: _Poly, model: _Model, mode: str = "all") -> bool:
    """Whether ``p`` is 0 on the surface ``g = 0``. ``mode`` is ``"all"``: on
    every component, shown (a comparison's kind); ``"any"``: on some
    component shown to be a part of the surface, shown (a branch not finite on
    its surface); or ``"loose"``: on
    some component, every factor read as free and finite and a pole of ``p``
    on it read as a 0 (a branch held past its surface, where a wrong mark
    costs only a check)."""
    if not p:
        return True
    comps = _components(g, model) if g else []
    if not comps:
        return False
    strict = mode != "loose"
    # A multiple of g by a factor finite on a component is 0 there, whatever
    # g's own terms hold.
    m = _multiple(p, g)

    def zero(c: _Component) -> bool:
        # A branch is marked not finite on the surface only on a part shown to
        # be one: g's other factors finite there, so that g is 0 there and
        # not 0/0. V/(exp(V) - 1) holds the factor V, but is not 0 at V = 0.
        if mode == "any" and not all(
            _factor_finite_on(f, e, c, model, 0) for mono in g for f, e in mono
        ):
            return False
        if m is not None and _finite_quotient(m, c, model, strict):
            return True
        return _zero_on(p, c, model, strict)

    results = (zero(c) for c in comps)
    return all(results) if mode == "all" else any(results)


def _finite_quotient(m: _Monomial, comp: _Component, model: _Model, strict: bool) -> bool:
    """Whether the monomial a polynomial is of a residual is finite on a
    component: it holds no negative power of a factor 0 there (``kb`` is
    ``kb/X`` times ``X``, and not 0 at ``X = 0``), and, ``strict``, each
    factor is shown finite."""
    for f, e in m:
        if f in comp.zeros:
            if e < 0:
                return False
        elif strict and not _factor_finite_on(f, e, comp, model, 0):
            return False
    return True


def _zero_on(p: _Poly, comp: _Component, model: _Model, strict: bool, depth: int = 0) -> bool:
    """Whether ``p`` is 0 on one component: see :func:`_vanishes_on`. A
    built-in whose value on the component is known (``sin(u)`` 0 where ``u``
    is, ``exp(u)`` 1) is put in as that value."""
    rest: _Poly = {}
    for m, c in p.items():
        hit = False
        kept: list[tuple[tuple, float]] = []
        for f, e in m:
            if f in comp.zeros:
                value: float | None = 0.0
            elif f[0] == "a":
                value = _atom_value_on(f, comp, model, strict, depth)
            else:
                value = None
            if value == 0.0:
                if e < 0:
                    return not strict
                hit = True
            elif value != 1.0:
                if strict and not _factor_finite_on(f, e, comp, model, depth):
                    return False
                kept.append((f, e))
        if not hit:
            rest = _poly_add(rest, {tuple(kept): c})
    if not rest:
        return True
    m = _multiple(rest, comp.poly)
    if m is not None and _finite_quotient(m, comp, model, strict):
        return True
    candidates = sorted({f for m in comp.poly for f, _ in m if not model.is_constant(f)})
    return any(_solved(rest, comp.poly, v, model) == {} for v in candidates)


def _atom_value_on(
    f: tuple, comp: _Component, model: _Model, strict: bool, depth: int
) -> float | None:
    """A built-in's value on a component, where its argument shows it: 0 for
    ``sin(u)`` and its kin where ``u`` is 0, 1 for ``exp(u)``, ``cos(u)`` and
    ``cosh(u)``, 0 for ``log(u)`` where ``u`` is 1, 0 for ``u^e`` with ``e``
    a number above 0 where ``u`` is 0 (``(0 - X)^1.5``, which is no
    polynomial); else ``None``."""
    if depth > _MAX_DEPTH:
        return None
    key = (f, comp.key, strict)
    memo = model.value_memo
    if key in memo:
        return memo[key]
    memo[key] = None  # while it is open
    node, kids = model.atom_info(f)
    out = None
    if isinstance(node, Func) and len(kids) == 1:
        (u,) = kids
        if node.name in _ZERO_AT_ONE:
            u = _poly_add(u, {(): 1.0}, -1.0)
        known = (
            node.name in _ZERO_AT_ZERO or node.name in _ONE_AT_ZERO or node.name in _ZERO_AT_ONE
        )
        if known and _zero_on(u, comp, model, strict, depth + 1):
            out = 1.0 if node.name in _ONE_AT_ZERO else 0.0
    elif (isinstance(node, Arith) and node.op == "^") or (
        isinstance(node, Func) and node.name == "pow" and len(kids) == 2
    ):
        e = kids[1]
        if (
            len(e) == 1
            and () in e
            and e[()] > 0
            and kids[0]
            and _zero_on(kids[0], comp, model, strict, depth + 1)
        ):
            out = 0.0
    memo[key] = out
    return out


def _free(total: _Poly, comp: _Component, model: _Model) -> bool:
    """Whether the factors of ``total`` and of the component's polynomial take
    their values apart from one another, so that ``total``, not 0 as a
    polynomial, is 0 on the surface only on a set of measure zero: each one
    smooth (:meth:`_Model.smooth`), the names and time among them reading
    linearly independent sums of species and time, and every other factor
    reading nothing another does."""
    factors = sorted(
        {f for p in (total, comp.poly) for m in p for f, _ in m if not model.is_constant(f)}
    )
    forms: list[dict] = []
    for f in factors:
        if not model.smooth(f):
            return False
        form = model.linear_form(f)
        if form is not None:
            forms.append(form)
            continue
        support = model.support(f)
        if any(h != f and _meets(support, model.support(h)) for h in factors):
            return False
    return _independent(forms)


def _independent(forms: list[dict]) -> bool:
    """Whether sums of species, each a dict of weights, are linearly
    independent: Gaussian elimination, a weight within 1e-9 of the largest
    read as 0."""
    basis: list[tuple[tuple, dict]] = []
    for form in forms:
        row = dict(form)
        top = max((abs(v) for v in row.values()), default=0.0)
        for pivot, b in basis:
            c = row.get(pivot, 0.0)
            if c:
                for k, v in b.items():
                    row[k] = row.get(k, 0.0) - c * v
        row = {k: v for k, v in row.items() if abs(v) > 1e-9 * top}
        if not row:
            return False
        pivot = max(sorted(row), key=lambda k: abs(row[k]))
        p = row[pivot]
        basis.append((pivot, {k: v / p for k, v in row.items()}))
    return True


# ─── Worked out at drawn values ───────────────────────────────────────────────
#
# The polynomials read each subtree kept whole, and each power of a sum, as a
# factor of its own, as free as a name. So they cannot see that a quantity not
# 0 as a polynomial is 0 as a function: ``1^k - 1``, ``exp(c)*exp(-c) - 1``,
# ``c*(k + 1)^-1*(k + 1) - c``, ``sqrt(c^2) - c`` where c is above 0, or an
# observable less the species it sums inside a subtree kept whole. A quantity
# is shown not 0 only where it is worked out not 0 too, at each of a few draws
# of what it reads (:func:`_drawn_nonzero`). A draw only ever takes a proof
# away: it shows nothing to be 0.

#: How many draws a quantity is worked out at, and how many more at most
#: while it is a number at none of them (a power of what is below 0 at each).
_DRAWS = 4
_MORE_DRAWS = 12
#: A sum within this share of the sum of its terms' sizes is 0 at a draw: its
#: terms cancel up to their rounding.
_DRAWN_ZERO = 1e-9

# Built-ins worked out at a draw, beyond those of one argument.
_DRAWN_FUNCS: dict[str, Callable[..., float]] = {
    **_NUMBER_FUNCS,
    "pow": operator.pow,
    "hypot": math.hypot,
    "atan2": math.atan2,
    "logn": lambda x, n: math.log(x) / math.log(n),
    "root": lambda x, n: x ** (1.0 / n),
    "sec": lambda x: 1.0 / math.cos(x),
    "csc": lambda x: 1.0 / math.sin(x),
    "cot": lambda x: 1.0 / math.tan(x),
    "sinc": lambda x: math.sin(x) / x if x != 0 else 1.0,
    "sum": lambda *xs: math.fsum(xs),
    "avg": lambda *xs: math.fsum(xs) / len(xs),
    "mul": lambda *xs: math.prod(xs),
}


def _drawn_nonzero(p: _Poly, model: _Model) -> bool:
    """Whether ``p``, not 0 as a polynomial, is worked out not 0 at drawn
    values of all it reads: each parameter, species, time and name the model
    does not define 0.5 to 2 in size, above 0 in the first draw, below 0 in
    the second, either in the rest (:func:`_drawn_base`); a name the sum of
    the species it reads; a subtree kept whole, and a power of a sum, worked
    out from those. It must be a number at one draw at least, and not 0 at
    each draw where it is one: ``1 - 1^k`` is 0 at each, ``log(c)`` no number
    at the second. Where it is a number at none, more are drawn, up to
    :data:`_MORE_DRAWS`: ``(X/(c - d))^k`` is one only where X and c - d
    share a sign. A polynomial whose algebra is exact (:func:`_exact`) needs
    no draw, nor one shown above 0 (:func:`_shown_positive`).

    A draw speaks for every value only where what it works out is analytic,
    so that it is 0 over no region where it is not 0 everywhere. A built-in
    that is not (:data:`_UNDRAWN`), and one whose argument may touch its
    branch point, or pass it on pieces that meet only there
    (:func:`_undrawn`), is not worked out: ``abs(k - 3) - k + 3``
    is 0 for each k above 3, which no draw reaches, and so is
    ``acosh(cosh(k - 3)) - k + 3``. A product is 0 only where a factor is, so
    ``abs(u)`` there is read as ``u`` is (``hypot(u, v)``, as either is, and a
    root, as its base is)."""
    if not p:
        return False
    if _exact(p, model) or _shown_positive(p, model):
        return True
    if len(p) == 1:
        ((m, c),) = p.items()
        kinks = [f for f, _ in m if f[0] == "a" and _zero_where(f, model)]
        if kinks:
            rest = {tuple(fe for fe in m if fe[0] not in kinks): c}
            return all(
                any(_drawn_nonzero(k, model) for k in _zero_where(f, model)) for f in kinks
            ) and (next(iter(rest)) == () or _drawn_nonzero(rest, model))
    worked = False
    for draw in range(_DRAWS + _MORE_DRAWS):
        if worked and draw >= _DRAWS:
            break
        memo = model.drawn_memo[draw]
        for m in p:
            for f, _ in m:
                _drawn_factor(f, model, draw, memo)
        value = _drawn_sum(p, memo, model)
        if value is None:
            continue
        if value == 0.0:
            return False
        worked = True
    return worked


# Built-ins a draw does not work out: each is not analytic where its argument
# passes a point (abs at 0, floor at each whole number, hypot where both its
# arguments are 0, atan2 across its cut), so a sum that holds one may be 0
# over a region of what it reads that no draw reaches.
_UNDRAWN = frozenset(("abs", "atan2", "ceil", "floor", "hypot", "trunc"))

# Built-ins analytic but at a branch point, by the numbers that, added to the
# argument, make it 0 there: the logs at 0 (log1p at -1), acos, asin and atanh
# at 1 and -1, acosh at 1. Where the argument touches that point without
# crossing it, as cosh(k - 3) touches 1, the built-in drops a sign there:
# acosh(cosh(k - 3)) is abs(k - 3), and exp(0.5*log((k - 3)^2)) is too.
_BRANCH_AT: dict[str, tuple[float, ...]] = {
    "log": (0.0,), "ln": (0.0,), "log10": (0.0,), "log2": (0.0,), "logn": (0.0,),
    "log1p": (1.0,), "acos": (1.0, -1.0), "asin": (1.0, -1.0),
    "atanh": (1.0, -1.0), "acosh": (-1.0,),
}  # fmt: skip

# Built-ins with a branch point at infinity: where the argument passes it,
# from one sign to the other, the built-in steps (atan by pi), so that
# atan(1/(k - 3)) + atan(k - 3) is pi/2 for each k above 3 and -pi/2 below.
_BRANCH_AT_INFINITY = frozenset(("asinh", "atan"))


def _zero_where(f: tuple, model: _Model) -> list[_Poly]:
    """For a factor a draw does not work out (:func:`_undrawn`) and that is 0
    only where all of some polynomials are, those: ``abs(u)``'s ``u``,
    ``hypot(u, v)``'s ``u`` and ``v``, a root's base. Else none."""
    node, kids = model.atom_info(f)
    if not _undrawn(node, kids, model):
        return []
    if isinstance(node, Func) and node.name in ("abs", "hypot"):
        return kids
    if _root_exponent(node)[0]:
        return kids[:1]
    return []


def _base_undrawn(base: _Poly, model: _Model) -> bool:
    """Whether a root, a power that is not whole, or a log, of ``base`` is
    not worked out at draws, where ``base`` is not shown above 0. Where
    ``base`` may be 0 without changing sign, the root drops a sign there
    (``sqrt((k - 3)^2)`` is ``abs(k - 3)``, and ``sqrt(k^-2)`` is
    ``1/abs(k)``); and where it may be above 0 on pieces that meet only
    where it is 0, a draw on one piece speaks for none of the others:
    ``sqrt((k - 3)*(n - 3))`` is ``(k - 3)*sqrt((n - 3)/(k - 3))`` where both
    are above 3, and its opposite where both are below. A sum may do either,
    as the algebra does not see that ``1/(k - 1) + k - 3`` is
    ``(k - 2)^2/(k - 1)``. Of one term, a factor may do the first
    (:func:`_factor_square`); and two or more factors of either sign, to odd
    powers, the second: ``k*d`` is above 0 where both are and where neither
    is, pieces the first draw (each value above 0) and the second (each
    below) reach, but ``-k*d`` is where one of them is, and ``k*d`` and
    ``n*c`` share four pieces, which neither draw reaches. One such factor
    is above 0 on one side of 0."""
    if not base or _shown_positive(base, model):
        return False
    if len(base) > 1:
        return True
    ((m, _),) = base.items()
    signed = sum(1 for f, e in m if _is_odd(e) and not _shown_positive(_base(f), model))
    return signed > 1 or any(_factor_square(f, e, model) for f, e in m)


def _factor_square(f: tuple, e: float, model: _Model) -> bool:
    """Whether a factor of a product, to the power ``e``, may be a square:
    to an even power; a power of a sum not shown above 0
    (:func:`_base_undrawn`); or a subtree kept whole not shown above 0, as
    ``log(cosh(u))`` touches 0 as ``u^2/2`` does."""
    if e != 0 and _is_even(e):
        return True
    if f[0] == "p":
        return _base_undrawn(_base(f), model)
    return f[0] == "a" and not _shown_positive({((f, 1.0),): 1.0}, model)


def _may_pass_infinity(arg: _Poly, model: _Model) -> bool:
    """Whether ``arg`` may pass infinity from one sign to the other where it
    is not shown above 0: a factor to a power below 0, or a subtree kept
    whole or a power of a sum, which may have a pole (``tan(k)``)."""
    if not arg or _shown_positive(arg, model):
        return False
    return any(e < 0 or f[0] in ("a", "p") for m in arg for f, e in m)


def _root_exponent(node: Node) -> tuple[bool, float | None]:
    """Whether a node is a root or a power, and if so its exponent, or
    ``None`` where that is no number."""
    if isinstance(node, Func) and node.name == "sqrt":
        return True, 0.5
    if (isinstance(node, Arith) and node.op == "^") or (
        isinstance(node, Func) and node.name == "pow" and len(node.args) == 2
    ):
        return True, _number(node.children[1])
    if isinstance(node, Func) and node.name == "root" and len(node.args) == 2:
        degree = _number(node.args[1])
        return True, None if not degree else 1.0 / degree
    return False, None


def _undrawn(node: Node, kids: list[_Poly], model: _Model) -> bool:
    """Whether a subtree kept whole is not worked out at draws: a built-in of
    :data:`_UNDRAWN`; a power not whole, or no number, of a base the draws do
    not speak for (:func:`_base_undrawn`); a built-in of :data:`_BRANCH_AT`
    whose argument, moved by one of its numbers, is such a base
    (``1 - cos(u)`` for ``acos(cos(u))``); or one of
    :data:`_BRANCH_AT_INFINITY` whose argument may pass infinity
    (:func:`_may_pass_infinity`)."""
    if isinstance(node, Func) and node.name in _UNDRAWN:
        return True
    if isinstance(node, Func) and node.name in _BRANCH_AT:
        args = kids if node.name == "logn" else kids[:1]
        return any(
            _base_undrawn(_poly_add(a, {(): shift}) if shift else a, model)
            for a in args
            for shift in _BRANCH_AT[node.name]
        )
    if isinstance(node, Func) and node.name in _BRANCH_AT_INFINITY:
        return bool(kids) and _may_pass_infinity(kids[0], model)
    root, e = _root_exponent(node)
    if not root:
        return False
    whole = e is not None and math.isfinite(e) and float(e).is_integer()
    return not whole and bool(kids) and _base_undrawn(kids[0], model)


def _exact(p: _Poly, model: _Model) -> bool:
    """Whether ``p`` is 0 as a function only where it is 0 as a polynomial:
    each factor a parameter, time or a name, the names and time reading
    linearly independent sums of species and time."""
    forms: list[dict] = []
    seen: set[tuple] = set()
    for m in p:
        for f, _ in m:
            if f in seen or _is_constant(f, model.constant):
                continue
            seen.add(f)
            form = model.linear_form(f)
            if form is None:
                return False
            forms.append(form)
    return _independent(forms)


def _drawn_base(x: tuple, draw: int) -> float:
    """The value a parameter, species, time or name the model does not define
    takes in a draw: set by it and the draw alone, so the same wherever, and
    in whatever order, it is read."""
    digest = hashlib.blake2b(repr((draw, x)).encode(), digest_size=8).digest()
    h = int.from_bytes(digest, "big")
    size = 0.5 + 1.5 * (h >> 11) / 2.0**53
    above = draw == 0 or (draw > 1 and h & 1)
    return size if above else -size


def _drawn_factor(f: tuple, model: _Model, draw: int, memo: dict) -> float | None:
    """A factor's value in a draw, or ``None`` where it is no finite number:
    worked out after the factors it is made of, without recursing on how
    deep they nest. Kept in ``memo``, by factor."""
    stack = [f]
    while stack:
        g = stack[-1]
        if g in memo:
            stack.pop()
            continue
        if g[0] == "p":
            parts = [h for m, _ in g[1] for h, _ in m]
        elif g[0] == "a":
            parts = [h for k in model.atom_info(g)[1] for m in k for h, _ in m]
        else:
            parts = []
        todo = [h for h in parts if h not in memo]
        if todo:
            stack.extend(todo)
            continue
        memo[g] = _drawn_leaf(g, model, draw, memo)
        stack.pop()
    return memo[f]


def _drawn_leaf(f: tuple, model: _Model, draw: int, memo: dict) -> float | None:
    kind = f[0]
    if kind == "t" or (kind == "s" and f[1] in model.constant):
        return _drawn_base(f, draw)
    if kind == "s":
        form = model.linear_form(f)
        if form is None:
            return None
        return math.fsum(w * _drawn_base(x, draw) for x, w in form.items())
    if kind == "p":
        value = _drawn_sum(_base(f), memo, model)
        return None if value is None else f[2] * value
    if kind == "a":
        node, kids = model.atom_info(f)
        if _undrawn(node, kids, model):
            return None
        values = [_drawn_sum(k, memo, model) for k in kids]
        if any(v is None for v in values):
            return None
        return _drawn_node(node, [v for v in values if v is not None])
    return None  # a switched node's value


def _drawn_sum(p: _Poly, memo: dict, model: _Model) -> float | None:
    """``p`` worked out at its factors' values in ``memo``: 0 where its terms
    cancel to within :data:`_DRAWN_ZERO` of their sizes, ``None`` where a term
    is no finite number."""
    terms: list[float] = []
    for m, c in p.items():
        t = c
        for f, e in m:
            x = memo[f]
            if x is None:
                return None
            # A root of a sum, or of a subtree kept whole, that the draws do
            # not speak for (:func:`_base_undrawn`) is not worked out, as a
            # root of the subtree is not (:func:`_undrawn`):
            # sqrt(log(cosh(k - 3))) is abs(k - 3) times what is analytic.
            if not float(e).is_integer() and _base_undrawn(_base(f), model):
                return None
            power = _worked_out(partial(operator.pow, x, e))
            if math.isnan(power):
                return None
            t *= power
        if not math.isfinite(t):
            return None
        terms.append(t)
    total = math.fsum(terms)
    return 0.0 if abs(total) <= _DRAWN_ZERO * math.fsum(map(abs, terms)) else total


def _drawn_node(node: Node, values: list[float]) -> float | None:
    """A subtree kept whole worked out at its children's values: arithmetic,
    the built-ins of :data:`_DRAWN_FUNCS`, and a delay, at what it reads now,
    as where that has held one value (a quantity not 0 there is not 0 as a
    function either). ``None`` for any other node, and where the value is no
    finite number."""
    v = math.nan
    if isinstance(node, Arith) and node.op in _ARITHMETIC:
        op = _ARITHMETIC[node.op]
        v = _worked_out(lambda: op(*values))
    elif isinstance(node, Func) and node.name in _DRAWN_FUNCS:
        fn = _DRAWN_FUNCS[node.name]
        v = _worked_out(lambda: fn(*values))
    elif isinstance(node, Delay):
        v = values[0]
    return None if math.isnan(v) else v


def _poles_held(p: _Poly, g: _Poly, model: _Model) -> bool:
    """Whether ``p``, the difference of an ``if``'s branches, is shown 0
    where its condition's residual ``g`` can change sign through a pole, not
    a zero (``1 - c/X`` at ``X = 0``, ``(X-c)/sin(X-c)^2`` at ``X = c``): ``g``
    holds no factor that may be infinite, but for a negative power of a factor
    that may be 0, on whose zero set ``p`` is shown 0 as on a component."""
    if not p:
        return True
    for f, e in sorted({(f, e) for m in g for f, e in m}):
        if model.is_constant(f):
            continue
        if e > 0:
            if f[0] in ("a", "p") and not _factor_finite_on(f, e, _EVERYWHERE, model, 0):
                return False
            continue
        if _nonzero_on(_base(f), _EVERYWHERE, model, 0):
            continue
        if f[0] == "p":
            poles = _find_components(_base(f), model)
        else:
            poles = [_Component(_base(f), frozenset((f,)), True, ("pole", f), model.support(f))]
        if not poles or not all(_zero_on(p, c, model, True) for c in poles):
            return False
    return True


def _finite_on(p: _Poly, comp: _Component, model: _Model, depth: int) -> bool:
    return all(_factor_finite_on(f, e, comp, model, depth) for m in p for f, e in m)


def _factor_finite_on(f: tuple, e: float, comp: _Component, model: _Model, depth: int) -> bool:
    """Whether a factor to the power ``e`` is shown finite on a component: to
    a negative power, shown not 0 there too."""
    if model.is_constant(f):
        return _free_finite(f, e, model, depth)
    if f in comp.zeros:
        return e > 0
    if depth > _MAX_DEPTH:
        return False
    key = (f, e < 0, comp.key)
    memo = model.finite_memo
    hit = memo.get(key)
    if hit is not None:
        return hit
    memo[key] = False  # while it is open
    if e < 0:
        out = _nonzero_on(_base(f), comp, model, depth + 1)
    elif f[0] == "p":
        out = _finite_on(_base(f), comp, model, depth + 1)
    elif f[0] == "a":
        out = _atom_finite_on(f, comp, model, depth + 1)
    else:
        out = True  # a name, time, or a switched node (one of its sides)
    memo[key] = out
    return out


def _nonzero_on(q: _Poly, comp: _Component, model: _Model, depth: int) -> bool:
    """Whether ``q`` is shown finite and not 0 on a component, but on a set of
    measure zero: a quantity of parameters alone; a sum of positive terms of
    positive factors (``1 + exp(-t)``); that, with the value of parameters
    alone a factor holds on the component put in (:func:`_put_value`:
    ``X^k + d`` is ``c^k + d`` on ``X = c``); or, the component solved for a
    name or time it holds (any factor, for a single factor's), not 0 as a
    polynomial in factors free of the component (a name read as free; an
    ``exp(X)`` on ``X = c`` is not, as ``exp(X) - exp(c)`` is 0 there). Each
    proof but one of names whose sums are independent (:func:`_exact`) needs
    the quantity worked out not 0 at drawn values too (:func:`_drawn_nonzero`):
    the algebra reads ``(X/c)^k`` as a factor of its own, but on ``X = c`` it
    is ``1^k``, and ``(X/c)^k - 1`` is 0 there."""
    if not q or not _finite_on(q, comp, model, depth):
        return False
    deferred = model.deferred
    if deferred is not None and deferred[0] in model.poly_support(q):
        # The node's value is the same from either side on the surface, so
        # a quantity that holds it is not 0 there where it is not with one
        # side put in.
        v, sides, memos = deferred
        for side, memo in zip(sides, memos, strict=True):
            put = _put_side(q, v, side, model, memo)
            if (
                put is not None
                and v not in model.poly_support(put)
                and _nonzero_on(put, comp, model, depth + 1)
            ):
                return True
        return False
    if all(model.is_constant(f) for m in q for f, _ in m):
        return _drawn_nonzero(q, model)
    if _shown_positive(q, model):
        return True
    rest = {m: c for m, c in q.items() if not any(f in comp.zeros and e > 0 for f, e in m)}
    if not rest:
        return False
    factors = sorted({f for m in comp.poly for f, _ in m if not model.is_constant(f)})
    puts: dict[tuple, _Poly] = {}
    for v in factors:
        # Where the component holds a factor at a value of parameters alone,
        # ``q`` is read with that value in, and so is each smooth subtree
        # that reads it.
        value = _value_of(comp.poly, v, model)
        put = None if value is None else _put_value(rest, v, value, model, {})
        if put is None:
            continue
        if not put:
            return False
        if all(model.is_constant(f) for m in put for f, _ in m):
            return _drawn_nonzero(put, model)
        puts[v] = put
    # The algebra reads each factor as free; what it shows not 0 must be
    # worked out not 0 at drawn values too, where it is not exact.
    candidates = [f for f in factors if comp.single or f[0] in ("s", "t")]
    for v in candidates:
        total = _solved(puts.get(v, rest), comp.poly, v, model)
        if total is None:
            continue
        if not total:
            return False
        if _free(total, comp, model) and _drawn_nonzero(total, model):
            return True
    return False


def _value_of(g: _Poly, v: tuple, model: _Model) -> _Poly | None:
    """The value ``v`` holds on the surface ``g = 0``, where ``g`` is
    ``a*v + b`` with ``a`` and ``b`` of parameters alone: ``-b/a``. Else
    ``None``. Kept by the model, by ``g`` and ``v``."""
    key = (id(g), v)
    hit = model.value_of_memo.get(key)
    if hit is not None and hit[0] is g:
        return hit[1]
    out = _find_value_of(g, v, model)
    model.value_of_memo[key] = (g, out)
    return out


def _find_value_of(g: _Poly, v: tuple, model: _Model) -> _Poly | None:
    a: _Poly = {}
    b: _Poly = {}
    for m, c in g.items():
        d = dict(m)
        e = d.pop(v, 0.0)
        if not all(model.is_constant(f) for f in d):
            return None
        if e == 1.0:
            a = _poly_add(a, {tuple(sorted(d.items())): c})
        elif e == 0.0:
            b = _poly_add(b, {m: c})
        else:
            return None
    if not _drawn_nonzero(a, model):
        return None
    inverse = _power(a, -1.0, model.constant)
    return None if inverse is None else _poly_mul(_poly_scale(b, -1.0), inverse)


def _put_value(q: _Poly, v: tuple, value: _Poly, model: _Model, memo: dict) -> _Poly | None:
    """``q`` with the factor ``v`` put in as ``value``, a quantity of
    parameters alone, and each smooth subtree kept whole that may read it
    read again with that value in (``memo`` holds those, by factor): on
    ``X = c``, ``exp(X - c)`` is 1, ``X^k`` is ``c^k``, the same factor as a
    ``c^k`` the model writes, and ``1 - max(0, X - c)`` is 1, as a ``max`` is
    continuous. A step, clamp or choice is kept as it is, as its value on the
    surface need not be its value beside it. ``None`` where a power of the
    result is no polynomial."""
    reads = model.support(v)
    out: _Poly = {}
    for m, c in q.items():
        term: _Poly = {(): c}
        for f, e in m:
            base = _put_factor(f, v, value, reads, model, memo)
            power = None if base is None else _power(base, e, model.constant)
            product = None if power is None else _poly_mul(term, power)
            if product is None:
                return None
            term = product
        out = _poly_add(out, term)
    return out


def _put_factor(
    f: tuple, v: tuple, value: _Poly, reads: frozenset, model: _Model, memo: dict
) -> _Poly | None:
    if f == v:
        return value
    if f in memo:
        return memo[f]
    out: _Poly | None = {((f, 1.0),): 1.0}
    if f[0] not in ("p", "a") or not _meets(model.support(f), reads) or not model.continuous(f):
        return out
    memo[f] = None  # while it is open
    if f[0] == "p":
        put = _put_value(_base(f), v, value, model, memo)
        out = None if put is None else _poly_scale(put, float(f[2]))
    else:
        node, kids = model.atom_info(f)
        # A function of its arguments' values now; a delay reads them before.
        if isinstance(node, (Arith, Func)):
            new = [_put_value(k, v, value, model, memo) for k in kids]
            put_kids = [k for k in new if k is not None]
            out = _poly_node(model, node, put_kids) if len(put_kids) == len(new) else None
    memo[f] = out
    return out


def _put_side(q: _Poly, v: tuple, side: dict, model: _Model, memo: dict) -> _Poly | None:
    """``q`` with the factor ``v``, a switched node's value as itself, put
    back as the node on one side (``side``, a mapping for :meth:`_Model.poly`):
    in a power of a sum, and in a subtree kept whole, read again with that
    side in (``memo`` holds those, by factor: under a chain of derived
    parameters each of which reads the one before three times, a factor is
    met 3^depth times). ``None`` where a power of the result is no
    polynomial."""
    out: _Poly = {}
    for m, c in q.items():
        term: _Poly = {(): c}
        for f, e in m:
            base: _Poly | None
            if f == v:
                base = side[next(iter(side))]
            elif v not in model.support(f):
                base = {((f, 1.0),): 1.0}
            elif f in memo:
                base = memo[f]
            else:
                if f[0] == "p":
                    put = _put_side(_base(f), v, side, model, memo)
                    base = None if put is None else _poly_scale(put, float(f[2]))
                else:  # a subtree kept whole: what else holds v
                    base = model.poly(model.atom_info(f)[0], side)
                memo[f] = base
            power = None if base is None else _power(base, e, model.constant)
            product = None if power is None else _poly_mul(term, power)
            if product is None:
                return None
            term = product
        out = _poly_add(out, term)
    return out


def _atom_finite_on(f: tuple, comp: _Component, model: _Model, depth: int) -> bool:
    """Whether a subtree kept whole is shown finite on a component: free of
    it and finite where it is read (:func:`_free_finite`), or a node finite
    wherever its children are, they shown finite (and an argument a pole is
    at shown not 0). Free of it means reading nothing it reads, and smooth:
    ``1/max(Y - d, 0)`` is infinite over a region."""
    if not _meets(model.support(f), comp.support) and model.smooth(f):
        return _free_finite(f, 1.0, model, depth)
    node, kids = model.atom_info(f)
    return _node_finite(
        node,
        kids,
        lambda *ps: all(_finite_on(p, comp, model, depth) for p in ps),
        lambda p: _nonzero_on(p, comp, model, depth),
    )


def _free_finite(f: tuple, e: float, model: _Model, depth: int) -> bool:
    """Whether a smooth factor that reads nothing a component reads, to the
    power ``e``, is finite on it: finite wherever it is read, but on a set of
    measure zero. Each argument a pole is at, and the factor itself to a
    negative power, must be worked out not 0 at drawn values
    (:func:`_drawn_nonzero`), which no quantity 0 over a region is: ``1/(abs(k)
    - k)`` is infinite for each k above 0, and ``log(abs(Y) - Y)`` for each Y
    above 0, so ``(X - c)*log(abs(Y) - Y)`` steps on X = c, as ``(X -
    c)/(abs(Y) - Y)`` does."""
    if f[0] not in ("a", "p") and e >= 0:
        return True  # a name, time, or a switched node (one of its sides)
    if depth > _MAX_DEPTH:
        return False
    key = (f, e < 0, "free")
    memo = model.finite_memo
    hit = memo.get(key)
    if hit is not None:
        return hit
    memo[key] = False  # while it is open

    def finite(*ps: _Poly) -> bool:
        return all(_free_finite(g, ge, model, depth + 1) for p in ps for m in p for g, ge in m)

    def nonzero(p: _Poly) -> bool:
        return finite(p) and _drawn_nonzero(p, model)

    if e < 0:
        out = nonzero(_base(f))
    elif f[0] == "p":
        out = finite(_base(f))
    else:
        node, kids = model.atom_info(f)
        if isinstance(node, Func) and len(node.args) == 1 and node.name in _ODD_POLES:
            # Infinite only where a built-in of the argument is 0: cot(k)
            # where sin(k) is.
            w = node.args[0]
            u = Arith("*", Num(repr(math.pi)), w) if node.name == "tgamma" else w
            out = finite(*kids) and nonzero(model.poly(Func(_ODD_POLES[node.name], (u,))))
        elif isinstance(node, Func) and len(node.args) == 1 and node.name == "atanh":
            square = _poly_mul(kids[0], kids[0])
            out = (
                square is not None
                and finite(*kids)
                and nonzero(_poly_add({(): 1.0}, square, -1.0))
            )
        else:
            out = _node_finite(node, kids, finite, nonzero)
    memo[key] = out
    return out


def _node_finite(
    node: Node,
    kids: list[_Poly],
    finite: Callable[..., bool],
    nonzero: Callable[[_Poly], bool],
) -> bool:
    """Whether a node is finite where ``finite`` shows its children finite
    and ``nonzero`` shows an argument a pole is at not 0."""
    if isinstance(node, (Compare, Logic)):
        return True  # 1 or 0
    if isinstance(node, If):
        return finite(kids[1], kids[2])
    if isinstance(node, (TableFunction, Delay)):
        return finite(*kids)
    if isinstance(node, Arith):
        if node.op in ("/", "%"):
            return finite(*kids) and nonzero(kids[1])
        if node.op == "^":
            return finite(*kids) and (_known_power(node.right) or nonzero(kids[0]))
        return finite(*kids)
    if isinstance(node, Func):
        if node.name in _POLE_FREE or (node.name == "pow" and _known_power(node.args[-1])):
            return finite(*kids)
        if node.name == "root":  # root(x, n), x to the power 1/n
            return finite(*kids) and all(nonzero(k) for k in kids)
        if node.name in _POLE_AT_ZERO:
            return finite(*kids) and nonzero(kids[0])
        if node.name == "log1p":
            return finite(*kids) and nonzero(_poly_add({(): 1.0}, kids[0]))
        if node.name == "mod":
            return finite(*kids) and nonzero(kids[1])
        if node.name == "logn":
            one_off = _poly_add(kids[1], {(): 1.0}, -1.0)
            return finite(*kids) and nonzero(kids[0]) and nonzero(one_off)
    return False  # tan, tgamma, a model's function called with arguments, ...


def _known_power(expo: Node) -> bool:
    """Whether a power is a number at or above 0, so finite wherever its base
    is (past a base's 0, a power that is not whole is not a number, which a
    run names and a switch outside it reads as an edge). A power a parameter
    sets may be below 0, and is not finite at its base's 0 then."""
    e = _number(expo)
    return e is not None and e >= 0


def _meets(a: frozenset, b: frozenset) -> bool:
    return bool(a & b) or a >= _ANYTHING or b >= _ANYTHING


def _substitute(p: _Poly, f: tuple, by: _Poly, constant: frozenset[str]) -> _Poly | None:
    """``p`` with the factor ``f``, to whatever power it appears, put back as
    the polynomial ``by``."""
    out: _Poly = {}
    for m, c in p.items():
        d = dict(m)
        e = d.pop(f, 0.0)
        rest = tuple(sorted(d.items()))
        if e == 0:
            out = _poly_add(out, {rest: c})
            continue
        power = _power(by, e, constant)
        term = None if power is None else _poly_mul({rest: c}, power)
        if term is None:
            return None
        out = _poly_add(out, term)
    return out


# ─── The model's names ────────────────────────────────────────────────────────


@dataclass
class _Reads:
    time: bool = False
    clocks: frozenset[int] = frozenset()
    state: bool = False
    delayed: bool = False
    names: frozenset[str] = frozenset()

    def merge(self, other: _Reads) -> None:
        self.time |= other.time
        self.state |= other.state
        self.delayed |= other.delayed
        if other.clocks:
            self.clocks |= other.clocks
        if other.names:
            self.names |= other.names

    def kind(self) -> str:
        if self.state:
            return "state"
        if self.clocks:
            return "clock"
        if self.time:
            return "time"
        return "parameter"


def _walk(tree: Node) -> Iterator[Node]:
    stack = [tree]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(n.children)


def _is_name(n: Node) -> TypeGuard[Sym | Call]:
    """A name read as a value: a symbol, or a call with no arguments."""
    return isinstance(n, Sym) or (isinstance(n, Call) and not n.args)


@dataclass
class _Model:
    """The model's names: what each one is, its parsed text, what it reads,
    and its polynomial."""

    text: ModelText
    function_text: dict[str, str] = field(init=False)
    derived_text: dict[str, str] = field(init=False)
    constant: frozenset[str] = field(init=False)
    parameters: frozenset[str] = field(init=False)
    observables: dict[str, tuple[tuple[int, float], ...]] = field(init=False)
    species_index: dict[str, int] = field(init=False)
    tables: dict[str, TableSpec] = field(init=False)
    symbols: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        text = self.text
        self.function_text = dict(text.functions)
        self.derived_text = {n: t for n, t in text.parameters if t}
        self.parameters = frozenset(n for n, _ in text.parameters)
        # A primary parameter: a name whose value no run changes. A function's
        # name may also be listed as a parameter, which holds its value.
        self.constant = frozenset(
            n
            for n in self.parameters
            if n not in self.derived_text and n not in self.function_text
        )
        self.observables = dict(text.observables)
        self.species_index = {n: i for i, n in enumerate(text.species)}
        self.tables = {f"tfun_{t.name}": t for t in text.tables}
        self.symbols = (
            self.parameters | frozenset(self.observables) | frozenset(self.function_text)
        )
        self.event_set = frozenset(i for e in text.events for i, _ in e.assignments)
        self.unresolved: set[str] = set()
        self.clocks: dict[int, Clock] = {}
        self.clock_names: dict[str, frozenset[int]] = {}
        self._trees: dict[str, Node | None] = {}
        self._names: dict[str, frozenset[str]] = {}
        self._reads: dict[str, _Reads] = {}
        self._reads_by_node: dict[tuple, tuple[Node, _Reads]] = {}
        self._memos: dict[int, tuple[_Switched, dict, dict]] = {}
        self._atoms: dict[tuple, int] = {}
        self._atom_info: list[tuple[Node, list[_Poly]]] = []
        self._support: dict[tuple, frozenset] = {}
        self._smooth: dict[tuple, bool] = {}
        self._continuous: dict[tuple, bool] = {}
        self.finite_memo: dict[tuple, bool] = {}
        # While :func:`_continuous_on` reads a switched node's value as a
        # factor of its own: that factor, the node's value on either side as
        # a mapping for :meth:`poly`, and what :func:`_put_side` keeps of
        # each side.
        self.deferred: tuple[tuple, list[dict], list[dict]] | None = None
        self.value_memo: dict[tuple, float | None] = {}
        self.components_memo: dict[int, tuple[_Poly, list[_Component]]] = {}
        self.solved_memo: dict[tuple, tuple[_Poly, tuple | None]] = {}
        self.value_of_memo: dict[tuple, tuple[_Poly, _Poly | None]] = {}
        self.between_memo: dict[int, bool] = {}
        #: :func:`_choice_sides` by node id, with the node, which holds the id.
        self.sides_memo: dict[int, tuple[Node, list[_Poly] | None]] = {}
        # Each factor's value in each draw (:func:`_drawn_nonzero`).
        self.drawn_memo: list[dict[tuple, float | None]] = [
            {} for _ in range(_DRAWS + _MORE_DRAWS)
        ]

    def forget_reads(self) -> None:
        self._reads.clear()
        self._reads_by_node.clear()
        self.unresolved.clear()
        self._support.clear()
        self._smooth.clear()
        self._continuous.clear()
        self.finite_memo.clear()
        for memo in self.drawn_memo:
            memo.clear()
        self.value_memo.clear()
        self.components_memo.clear()
        self.solved_memo.clear()
        self.value_of_memo.clear()
        self.between_memo.clear()
        self.sides_memo.clear()

    def constant_between(self, w: Node) -> bool:
        """Whether ``w`` reads parameters and numbers alone, an ``if``'s
        condition aside, in it and in the functions and derived parameters it
        reads: a quantity of parameters alone between the surfaces of the
        switches it holds (``if(time() > t1, a1, a2)``). It changes value only
        there, where it jumps, or not at all. Each node is read once."""
        memo = self.between_memo
        opened: set[int] = set()
        stack: list[tuple[Node, bool]] = [(w, False)]
        while stack:
            n, done = stack.pop()
            if id(n) in memo:
                continue
            if isinstance(n, If):
                parts: list[Node] = [n.then, n.otherwise]
            elif _is_name(n) and self.has_body(n.name):
                body = self.body(n.name)
                if body is None:
                    memo[id(n)] = False
                    continue
                parts = [body]
            elif n.children:
                parts = list(n.children)
            else:
                memo[id(n)] = self.reads(n).kind() == "parameter"
                continue
            if done:
                # A node reached again inside itself (a cycle) is not read as one.
                memo[id(n)] = all(memo.get(id(p), False) for p in parts)
                continue
            if id(n) in opened:
                continue
            opened.add(id(n))
            stack.append((n, True))
            stack.extend((p, False) for p in parts if id(p) not in memo)
        return memo.get(id(w), False)

    def has_body(self, name: str) -> bool:
        return name in self.function_text or name in self.derived_text

    def body(self, name: str) -> Node | None:
        """The tree a function or derived parameter stands for, or ``None``
        for a name that is neither. A text the tree cannot read raises
        :class:`~bngsim._expr_tree.ExpressionSyntaxError`: a table that
        skipped it would miss its switches."""
        if name not in self._trees:
            text = self.function_text.get(name, self.derived_text.get(name))
            self._trees[name] = None if text is None else parse(text, symbols=self.symbols)
        return self._trees[name]

    def names_in_body(self, name: str) -> frozenset[str]:
        if name not in self._names:
            body = self.body(name)
            self._names[name] = (
                frozenset(n.name for n in _walk(body) if isinstance(n, (Sym, Call)))
                if body is not None
                else frozenset()
            )
        return self._names[name]

    def parse(self, text: str) -> Node:
        return parse(text, symbols=self.symbols)

    # ── What a name reads ──

    def reads_name(self, name: str) -> _Reads:
        """What reading ``name`` reads, functions and derived parameters
        followed. A name in a cycle reads as state."""
        if name in self._reads:
            return self._reads[name]
        stack: list[tuple[str, bool]] = [(name, False)]
        open_: set[str] = set()
        while stack:
            n, done = stack.pop()
            if n in self._reads:
                continue
            body = self.body(n) if self.has_body(n) else None
            index = self.tables[n].index if body is None and n in self.tables else None
            if body is None and index is None:
                self._reads[n] = self._leaf(n)
                continue
            if not done:
                if n in open_:
                    # Reached again from below itself: a cycle.
                    self._reads[n] = _Reads(state=True, names=frozenset((n,)))
                    continue
                open_.add(n)
                stack.append((n, True))
                below = self.names_in_body(n) if index is None else (index,)
                stack.extend((m, False) for m in below if m not in self._reads)
                continue
            open_.discard(n)
            self._reads[n] = self._leaf(n) if body is None else self._reads_tree(body, own=n)
        return self._reads[name]

    def _leaf(self, name: str) -> _Reads:
        if name in self.tables:
            index = self.tables[name].index
            return _Reads(time=True) if index is None else self.reads_name(index)
        # As the engine binds a name: a parameter, else an observable, else a
        # species (which SBML's loader gives an observable of its own name; a
        # species under an assignment rule keeps a placeholder of that name).
        if name in self.parameters:
            return _Reads(names=frozenset((name,)))
        if name in self.observables:
            clocks = self.clock_names.get(name)
            if clocks:
                return _Reads(clocks=clocks, names=frozenset((name,)))
            return _Reads(state=True, names=frozenset((name,)))
        if name in self.species_index:
            i = self.species_index[name]
            if i in self.clocks:
                return _Reads(clocks=frozenset((i,)), names=frozenset((name,)))
            return _Reads(state=True, names=frozenset((name,)))
        if not name.startswith(_RATE_OF_PREFIX):
            self.unresolved.add(name)
        return _Reads(state=True, names=frozenset((name,)))

    def reads(self, tree: Node) -> _Reads:
        return self._reads_tree(tree)

    def _reads_tree(self, tree: Node, own: str | None = None) -> _Reads:
        """What ``tree`` reads, children first, each node once into a memo by
        node: a nest's residuals, each holding the next, are read in time
        linear in the nest."""
        memo = self._reads_by_node
        stack: list[tuple[Node, bool]] = [(tree, False)]
        while stack:
            n, done = stack.pop()
            hit = memo.get((id(n), own))
            if hit is not None and hit[0] is n:
                continue
            if not done:
                stack.append((n, True))
                stack.extend((c, False) for c in n.children)
                continue
            out = _Reads()
            if isinstance(n, Time):
                out.time = True
            elif isinstance(n, Delay):
                out.delayed = True
            elif isinstance(n, TableFunction):
                if n.index is None:
                    out.time = True
            elif isinstance(n, Call) and n.args:
                # A model's function called with arguments, which no loader
                # writes: read as state, the safe reading.
                out.state = True
                out.names = frozenset((n.name,))
            elif isinstance(n, (Sym, Call)):
                if n.name == own:
                    out.state = True  # a cycle
                else:
                    out.merge(self.reads_name(n.name))
            for c in n.children:
                out.merge(memo[(id(c), own)][1])
            memo[(id(n), own)] = (n, out)
        return memo[(id(tree), own)][1]

    # ── Polynomials, functions followed ──

    def poly(self, tree: Node, switched: _Switched | None = None) -> _Poly:
        """``tree`` as a polynomial. ``switched`` maps a switched node's id
        to its factor, or to a polynomial to read in its place; each
        mapping, and no mapping, has its own memo, kept for as long as the
        model or until :meth:`forget`."""
        return _to_poly(self, tree, switched or _NO_SWITCHES)

    def memo(self, switched: _Switched) -> tuple[dict, dict]:
        """The polynomials read with ``switched`` so far: by node id (with the
        node, which holds the id), and by function or derived parameter."""
        hit = self._memos.get(id(switched))
        if hit is None or hit[0] is not switched:
            hit = (switched, {}, {})
            self._memos[id(switched)] = hit
        return hit[1], hit[2]

    def forget(self, mappings) -> None:
        """Drop the memos of mappings read for a while only."""
        for m in mappings:
            hit = self._memos.get(id(m))
            if hit is not None and hit[0] is m:
                del self._memos[id(m)]

    def atom(self, key: tuple, node: Node, kids: list[_Poly]) -> tuple:
        """The factor of a subtree that is no polynomial: one number for each
        key, with the first node of that key and its children's
        polynomials."""
        number = self._atoms.get(key)
        if number is None:
            number = self._atoms[key] = len(self._atom_info)
            self._atom_info.append((node, kids))
        return ("a", number)

    def atom_info(self, f: tuple) -> tuple[Node, list[_Poly]]:
        return self._atom_info[f[1]]

    # ── What a factor depends on ──

    def support(self, f: tuple) -> frozenset:
        """What a factor depends on: species (``("x", index)``), time
        (``("t",)``), and names the model does not define (``("n", name)``);
        ``*`` for what may be anything (a switched node, a name read as itself
        in a cycle, a model's function called with arguments, a function of
        numbers alone). Empty for a quantity of parameters alone. A name is
        bound as the engine binds it: a parameter, else an observable (its
        species), else a species."""
        memo = self._support
        stack = [f]
        while stack:
            g = stack[-1]
            if g in memo:
                stack.pop()
                continue
            leaf, parts = self._support_parts(g)
            if leaf is None:
                todo = [h for h in parts if h not in memo]
                if todo:
                    stack.extend(todo)
                    continue
                leaf = frozenset().union(*(memo[h] for h in parts))
            memo[g] = leaf
            stack.pop()
        return memo[f]

    def _support_parts(self, f: tuple) -> tuple[frozenset | None, list[tuple]]:
        kind = f[0]
        if kind == "t":
            return frozenset((("t",),)), []
        if kind == "k":
            return _ANYTHING, []
        if kind == "v":
            return frozenset((f,)), []  # a switched node's value, as itself
        if kind == "p":
            return None, [h for m, _ in f[1] for h, _ in m]
        if kind == "a":
            node, kids = self._atom_info[f[1]]
            if isinstance(node, Call):
                return _ANYTHING, []
            parts = [h for p in kids for m in p for h, _ in m]
            if parts:
                return None, parts
            if isinstance(node, TableFunction):
                return frozenset((("t",),)), []  # a table read at time
            return _ANYTHING, []  # a function of numbers alone
        return self._name_support(f[1]), []

    def _name_support(self, name: str) -> frozenset:
        if name in self.constant:
            return frozenset()
        if name in self.parameters or self.has_body(name):
            return _ANYTHING  # read as itself: in a cycle
        if name in self.tables:
            index = self.tables[name].index
            return frozenset((("t",),)) if index is None else self._name_support(index)
        if name in self.observables:
            species = frozenset(("x", i) for i, _ in self.observables[name])
            if species:
                return species
        elif name in self.species_index:
            return frozenset((("x", self.species_index[name]),))
        return frozenset((("n", name),))

    def poly_support(self, p: _Poly) -> frozenset:
        return frozenset().union(*(self.support(f) for m in p for f, _ in m))

    def is_constant(self, f: tuple) -> bool:
        """Whether a factor is a quantity of parameters alone, read as
        neither 0 nor infinite but on a set of measure zero: one that holds a
        step, a clamp or a choice is not (``max(0, d)`` is 0 wherever d is
        below 0), and is read as a name is."""
        return not self.support(f) and self.smooth(f)

    def positive(self, f: tuple) -> bool:
        """Whether a factor is above 0 wherever it is finite: ``exp``,
        ``cosh``, and a ``max`` one of whose arguments is a number above 0."""
        if f[0] != "a":
            return False
        node, kids = self._atom_info[f[1]]
        if not isinstance(node, Func):
            return False
        if node.name in ("exp", "cosh"):
            return True
        if node.name == "max":
            return any(len(p) == 1 and p.get((), 0.0) > 0 for p in kids)
        return False

    def smooth(self, f: tuple) -> bool:
        """Whether a factor takes each of its values only on a set of measure
        zero: it holds no step, clamp or choice (``floor``, ``max``, an ``if``,
        a table), which may hold one value over a whole region, so that a
        polynomial in it may be 0 there."""
        return self._all_parts(f, self._smooth, False)

    def continuous(self, f: tuple) -> bool:
        """Whether a factor is continuous in what it reads, so that its value
        on a surface is its value on either side of it: smooth
        (:meth:`smooth`), or a ``max`` or ``min`` of what is continuous,
        which holds no step."""
        return self._all_parts(f, self._continuous, True)

    def _all_parts(self, f: tuple, memo: dict, kinks: bool) -> bool:
        stack = [f]
        while stack:
            g = stack[-1]
            if g in memo:
                stack.pop()
                continue
            leaf, parts = self._smooth_parts(g, kinks)
            if leaf is None:
                todo = [h for h in parts if h not in memo]
                if todo:
                    stack.extend(todo)
                    continue
                leaf = all(memo[h] for h in parts)
            memo[g] = leaf
            stack.pop()
        return memo[f]

    def _smooth_parts(self, f: tuple, kinks: bool = False) -> tuple[bool | None, list[tuple]]:
        kind = f[0]
        if kind == "t":
            return True, []
        if kind in ("k", "v"):
            return False, []
        if kind == "s":
            return f[1] not in self.tables, []
        if kind == "p":
            return None, [h for m, _ in f[1] for h, _ in m]
        node, kids = self._atom_info[f[1]]
        kink = kinks and isinstance(node, Func) and node.name in ("max", "min")
        if isinstance(node, (If, Compare, Logic, TableFunction, Call)) or (
            isinstance(node, Func) and node.name in _FLAT and not kink
        ):
            return False, []
        if isinstance(node, Arith) and node.op == "%":
            return False, []
        return None, [h for p in kids for m in p for h, _ in m]

    def linear_form(self, f: tuple) -> dict | None:
        """A name, or time, as the sum of species (and time) it reads, with
        its weights; ``None`` for any other factor. Two names that read the
        same species are tied: SBML's loader gives an assignment rule's
        species an observable of its own name beside the species it reads."""
        if f[0] == "t":
            return {("t",): 1.0}
        if f[0] != "s":
            return None
        name = f[1]
        if name in self.parameters or self.has_body(name) or name in self.tables:
            return None
        if name in self.observables:
            form: dict = {}
            for i, w in self.observables[name]:
                form[("x", i)] = form.get(("x", i), 0.0) + float(w)
            return form or {("n", name): 1.0}
        if name in self.species_index:
            return {("x", self.species_index[name]): 1.0}
        return {("n", name): 1.0}


_NO_SWITCHES: _Switched = MappingProxyType({})
# What a factor that may be anything depends on.
_ANYTHING = frozenset(("*",))
# Every state and time, as a component no factor is 0 on: a factor finite or
# not 0 on it is so everywhere.
_EVERYWHERE = _Component({}, frozenset(), False, ("everywhere",), _ANYTHING)

# The states of a node on _to_poly's stack.
_ENTER, _CHILDREN, _BODY = 0, 1, 2


def _to_poly(model: _Model, tree: Node, switched: _Switched) -> _Poly:
    """``tree`` as a polynomial, children first, a function's or derived
    parameter's name read as its body, each node once: without recursing on
    the tree or on a chain of functions. In a cycle of functions, a name
    reached from inside its own body stands for itself."""
    by_node, by_name = model.memo(switched)
    results: list[_Poly] = []
    stack: list[tuple[Node, int]] = [(tree, _ENTER)]
    while stack:
        n, state = stack.pop()
        p: _Poly | None
        if state == _ENTER:
            hit = by_node.get(id(n))
            if hit is not None and hit[0] is n:
                results.append(hit[1])
                continue
            if id(n) in switched:
                v = switched[id(n)]
                p = v if isinstance(v, dict) else {((v, 1.0),): 1.0}
            elif _is_name(n):
                body = model.body(n.name) if model.has_body(n.name) else None
                if body is not None and n.name not in by_name:
                    by_name[n.name] = None  # open
                    stack.append((n, _BODY))
                    stack.append((body, _ENTER))
                    continue
                p = by_name.get(n.name)
                if p is None:
                    p = {((("s", n.name), 1.0),): 1.0}
            elif n.children:
                stack.append((n, _CHILDREN))
                stack.extend((k, _ENTER) for k in reversed(n.children))
                continue
            else:
                p = _poly_node(model, n, [])
        elif state == _CHILDREN:
            k = len(n.children)
            kids = results[-k:]
            del results[-k:]
            p = _poly_node(model, n, kids)
        else:
            assert _is_name(n)
            p = results.pop()
            by_name[n.name] = p
        by_node[id(n)] = (n, p)
        results.append(p)
    return results[0]


def _frozen(p: _Poly) -> tuple:
    return _made(sorted((m, float(f"{c:.12g}")) for m, c in p.items()))


def _atom(model: _Model, n: Node, kids: list[_Poly]) -> _Poly:
    """A subtree that is no polynomial, as one factor, keyed by what the node
    is and by its children's polynomials."""
    key = (type(n).__name__, repr(n._key()), tuple(_frozen(k) for k in kids))
    return {((model.atom(key, n, kids), 1.0),): 1.0}


def _poly_node(model: _Model, n: Node, kids: list[_Poly]) -> _Poly:
    """One node as a polynomial, from its children's: a name, and a switched
    node, are :func:`_to_poly`'s."""
    if isinstance(n, (Num, Const)):
        return {(): n.value} if n.value != 0 else {}
    if isinstance(n, Time):
        return {((("t",), 1.0),): 1.0}
    if isinstance(n, Neg):
        return _poly_scale(kids[0], -1.0)
    p: _Poly | None = None
    if isinstance(n, Func) and len(kids) == 1 and n.name in _NUMBER_FUNCS:
        x = kids[0]
        if all(m == () for m in x):
            # A built-in of a number is that number (``log(10)``), and a
            # quantity of numbers that is 0 is no factor at all. One within
            # the rounding of its argument of 0 is kept whole, as a number
            # that may be 0: the double nearest pi/2 is not pi/2, so its cos
            # is 6e-17, where the cos of what a run moves through pi/2 is 0.
            x0 = x.get((), 0.0)
            v = _worked_out(lambda: _NUMBER_FUNCS[n.name](x0))
            rounded = v != 0 and abs(v) <= _ROUNDED * abs(x0) and n.name not in _NEVER_ZERO
            if not math.isnan(v) and not rounded:
                return {(): v} if v != 0 else {}
    if (
        isinstance(n, Func)
        and n.name in ("max", "min")
        and kids
        and all(m == () for x in kids for m in x)
    ):
        values = [x.get((), 0.0) for x in kids]
        v = max(values) if n.name == "max" else min(values)
        return {(): v} if v != 0 else {}
    if isinstance(n, Func) and n.name == "sqrt":
        p = _power(kids[0], 0.5, model.constant)
    elif isinstance(n, Func) and n.name == "pow" and len(kids) == 2:
        e = _number(n.args[1])
        p = None if e is None else _power(kids[0], e, model.constant)
    elif isinstance(n, Arith):
        a, b = kids
        if n.op == "+":
            p = _poly_add(a, b)
        elif n.op == "-":
            p = _poly_add(a, b, -1.0)
        elif n.op == "*":
            p = _poly_mul(a, b)
        elif n.op == "/":
            inv = _power(b, -1.0, model.constant)
            p = None if inv is None else _poly_mul(a, inv)
        elif n.op == "^":
            e = _number(n.right)
            p = None if e is None else _power(a, e, model.constant)
    if p is None or len(p) > _MAX_TERMS:
        return _atom(model, n, kids)
    return p


# ─── Finding the switches in one expression ───────────────────────────────────


@dataclass
class _Site:
    """A switch as the walk finds it, before the table numbers it."""

    where: str
    owner: str
    path: tuple[int, ...]
    part: int
    construct: str
    holds: str
    node: Node
    residual: Node
    surfaces: str = "zero"
    knots: tuple[float, ...] = ()
    sides: tuple[Node, Node] | None = None
    deciding_if: If | None = None
    polarity: int = 1


_ONE = Num("1")
_ZERO = Num("0")


def _minus(a: Node, b: Node) -> Node:
    if isinstance(b, Num) and b.value == 0:
        return a
    if isinstance(a, Num) and a.value == 0:
        return Neg(b)
    return Arith("-", a, b)


def _read_as_truth(parent: Node, k: int) -> bool:
    """Whether a node is read as a truth value: an ``if``'s condition, an
    operand of a logical operator, an argument of ``not``, ``mand`` or
    ``mor``."""
    return (
        (isinstance(parent, If) and k == 0)
        or isinstance(parent, Logic)
        or (isinstance(parent, Func) and parent.name in _TRUTH_FUNCS)
    )


def _needs_truth_switch(n: Node) -> bool:
    """Whether ``n``, read as a truth value, is a switch of its own: it is
    not a comparison, a logical operator, a truth-valued built-in or a
    number."""
    if isinstance(n, (Compare, Logic, Num, Const)):
        return False
    return not (isinstance(n, Func) and n.name in _TRUTH_VALUED)


def _deciding_if(ancestors: list[Node], path: list[int]) -> tuple[If | None, int]:
    """The ``if`` whose condition a truth value at the bottom of ``ancestors``
    decides, through logical operators and ``not``, ``mand`` and ``mor``; and
    the polarity: 1 where the value being true makes the condition true, -1
    where it makes it false, 0 where it is neither (``xor``)."""
    pol = 1
    for j in range(len(ancestors) - 1, -1, -1):
        parent = ancestors[j]
        if isinstance(parent, Logic):
            if parent.op in ("nand", "nor"):
                pol = -pol
            elif parent.op in ("xor", "xnor"):
                pol = 0
            continue
        if isinstance(parent, Func) and parent.name in _TRUTH_FUNCS:
            if parent.name == "not":
                pol = -pol
            continue
        if isinstance(parent, If) and path[j] == 0:
            return parent, pol
        return None, pol
    return None, pol


def _sites(tree: Node, where: str, owner: str, model: _Model) -> list[_Site]:
    """Every switch in ``tree``, parents first, left to right."""
    out: list[_Site] = []
    ancestors: list[Node] = []
    path: list[int] = []
    stack: list[tuple[bool, Node, int]] = [(True, tree, -1)]
    while stack:
        enter, node, i = stack.pop()
        if not enter:
            ancestors.pop()
            if i >= 0:
                path.pop()
            continue
        if i >= 0:
            path.append(i)
        out.extend(_switches_at(node, ancestors, path, where, owner, model))
        ancestors.append(node)
        stack.append((False, node, i))
        kids = node.children
        stack.extend((True, kids[j], j) for j in range(len(kids) - 1, -1, -1))
    return out


def _switches_at(
    node: Node, ancestors: list[Node], path: list[int], where: str, owner: str, model: _Model
) -> list[_Site]:
    out: list[_Site] = []

    def add(construct: str, holds: str, residual: Node, **kw) -> None:
        part = kw.pop("part", 0)
        out.append(_Site(where, owner, tuple(path), part, construct, holds, node, residual, **kw))

    def add_truth_valued(construct: str, holds: str, residual: Node, **kw) -> None:
        deciding, pol = _deciding_if(ancestors, path)
        add(construct, holds, residual, deciding_if=deciding, polarity=pol, **kw)

    if ancestors and _read_as_truth(ancestors[-1], path[-1]) and _needs_truth_switch(node):
        add_truth_valued("truth", "!=", node)
    if not ancestors and where == "event trigger" and _needs_truth_switch(node):
        # A value by itself (`at (w)`): an event's trigger holds where it is past 0.5.
        add_truth_valued("compare", ">", _minus(node, Num("0.5")))

    if isinstance(node, Compare):
        a, b = node.left, node.right
        if node.op in (">", ">="):
            add_truth_valued("compare", node.op, _minus(a, b), sides=(_ONE, _ZERO))
        elif node.op in ("<", "<="):
            holds = ">" if node.op == "<" else ">="
            add_truth_valued("compare", holds, _minus(b, a), sides=(_ONE, _ZERO))
        else:
            add_truth_valued("compare", node.op, _minus(a, b))
    elif isinstance(node, Arith) and node.op == "%":
        add("mod", "", Arith("/", node.left, node.right), surfaces="integers")
    elif isinstance(node, TableFunction):
        index = Time() if node.index is None else node.index
        knots = tuple(float(x) for x in node.xs)
        add("table", "", index, surfaces="knots", knots=knots)
    elif isinstance(node, Call) and not node.args and node.name in model.tables:
        t = model.tables[node.name]
        index = Time() if t.index is None else Sym(t.index)
        add("table", "", index, surfaces="knots", knots=t.xs)
    elif isinstance(node, Func):
        _builtin_switches(node, add, add_truth_valued)
    return out


def _builtin_switches(node: Func, add, add_truth_valued) -> None:
    name, args = node.name, node.args
    if name in ("max", "min"):
        # ExprTk's max(a, b) is std::max: b where a < b, else a, so a b that
        # is not a number is dropped and an a that is not is kept; min(a, b)
        # is b where b < a. Four or five arguments are taken in pairs,
        # max(max(a, b), max(c, d)), which differs from this order only where
        # one is not a number.
        for k in range(len(args) - 1):
            head = args[0] if k == 0 else Func(name, args[: k + 1])
            nxt = args[k + 1]
            g = _minus(head, nxt) if name == "max" else _minus(nxt, head)
            add(name, ">=", g, part=k, sides=(head, nxt))
    elif name == "abs":
        add("abs", ">=", args[0], sides=(args[0], Neg(args[0])))
    elif name in ("sgn", "sign"):
        add(name, ">", args[0], sides=(_ONE, Neg(_ONE)))
    elif name in _INTEGER_STEPS:
        add(name, "", args[0], surfaces="integers")
    elif name in _HALF_INTEGER_STEPS:
        add(name, "", args[0], surfaces="half-integers")
    elif name == "roundn":
        scaled = Arith("*", args[0], Arith("^", Num("10"), args[1]))
        add(name, "", scaled, surfaces="half-integers")
    elif name == "mod":
        add("mod", "", Arith("/", args[0], args[1]), surfaces="integers")
    elif name == "clamp":
        # v < lo ? lo : (v > hi ? hi : v): near either bound (lo below hi),
        # v on the side the bound holds and the bound on the other.
        lo, v, hi = args
        add("clamp", ">=", _minus(v, lo), part=0, sides=(v, lo))
        add("clamp", ">=", _minus(hi, v), part=1, sides=(v, hi))
    elif name == "iclamp":
        # (v <= lo || v >= hi) ? v : (2v <= hi + lo ? lo : hi): continuous at
        # either bound, a jump from lo to hi at their midpoint.
        lo, v, hi = args
        add("iclamp", ">", _minus(v, lo), part=0)
        add("iclamp", ">", _minus(hi, v), part=1)
        add("iclamp", ">=", _minus(Arith("+", lo, hi), Arith("*", Num("2"), v)), part=2)
    elif name == "inrange":
        # v < lo ? 0 : (v > hi ? 0 : 1)
        lo, v, hi = args
        add_truth_valued("inrange", ">=", _minus(v, lo), part=0, sides=(_ONE, _ZERO))
        add_truth_valued("inrange", ">=", _minus(hi, v), part=1, sides=(_ONE, _ZERO))
    elif name in ("equal", "not_equal"):
        add_truth_valued(name, "==" if name == "equal" else "!=", _minus(args[0], args[1]))


# ─── Contract D8: branches not finite past their surface ─────────────────────

# Operations not finite for part of their argument's range. For each, the
# forms w of the argument that are negative where it is out of range ("arg" is
# the argument as written), and whether the operation is finite where w is 0.
_RESTRICTED: dict[str, tuple[tuple[str, ...], bool]] = {
    "sqrt": (("arg",), True),
    "root": (("arg",), True),
    "log": (("arg",), False),
    "ln": (("arg",), False),
    "log10": (("arg",), False),
    "log2": (("arg",), False),
    "logn": (("arg",), False),
    "log1p": (("1+arg",), False),
    "acos": (("1-arg", "1+arg"), True),
    "asin": (("1-arg", "1+arg"), True),
    "acosh": (("arg-1",), True),
    "atanh": (("1-arg", "1+arg"), False),
}


def _restricted_args(n: Node, folds: dict) -> list[tuple[str, Node, bool, bool]]:
    """``(op, w, past, on)`` for each argument form ``w`` of ``n`` past
    whose 0 (where it is negative) the operation is not finite (``past``), or
    at whose 0 it is not finite (``on``). A division ExprTk reads as a number
    (``0/X``, see :func:`_folded`) is finite at its divisor's 0."""
    out = []
    if isinstance(n, Func) and n.name in _RESTRICTED:
        forms, finite_at_0 = _RESTRICTED[n.name]
        arg = n.args[0]
        for form in forms:
            w = {
                "arg": arg,
                "1+arg": Arith("+", _ONE, arg),
                "1-arg": Arith("-", _ONE, arg),
                "arg-1": Arith("-", arg, _ONE),
            }[form]
            out.append((n.name, w, True, not finite_at_0))
        if n.name == "logn" and len(n.args) == 2:
            # log(x)/log(b): not a number below b = 0, and not finite at b = 1.
            base = n.args[1]
            out.append(("logn", base, True, False))
            out.append(("logn", Arith("-", base, _ONE), False, True))
    elif isinstance(n, Arith) and n.op == "/":
        if _folded(n, folds) is None:
            out.append(("/", n.right, False, True))
    elif (isinstance(n, Arith) and n.op == "^") or (isinstance(n, Func) and n.name == "pow"):
        base, expo = (n.left, n.right) if isinstance(n, Arith) else n.args
        e = _number(expo)
        if e is None:
            # A power a parameter sets: read as one that is not whole.
            out.append(("^", base, True, False))
        elif not float(e).is_integer():
            out.append(("^", base, True, e < 0))
        elif e < 0:
            out.append(("^", base, False, True))
    return out


def domain_edges(tree: Node) -> list[Node]:
    """The expressions of ``tree`` that must not be negative for it to be a number: ``u`` for
    ``sqrt(u)``, ``ln(u)`` and ``u^0.5``."""
    folds: dict = {}
    edges = [w for n in walk_shared(tree) for _, w, past, _ in _restricted_args(n, folds) if past]
    return [w for i, w in enumerate(edges) if w not in edges[:i]]


#: An operation that is no number past an edge, as its text shows it.
_HAS_EDGE = re.compile(
    r"\b(?:" + "|".join(sorted(_RESTRICTED)) + r"|pow)\b|\^\s*(?!\d+(?![\d.eE]))"
)


#: The functions whose value is below 0 only where an argument is.
_KEEPS_POSITIVE = frozenset(
    ("abs", "ceil", "cosh", "exp", "floor", "max", "min", "pow", "root", "round", "sqrt", "trunc")
)


#: The step calls, whose value is no number where their argument is none.
_WHOLE = frozenset(("ceil", "floor", "frac", "rint", "round", "trunc"))


def _edge_conditions(side: Node, model: _Model) -> list[Node]:
    """The conditions under which ``side`` of a comparison is a number (see
    :func:`in_domain`), functions followed. A power whose exponent is a parameter is one for a
    whole exponent too."""
    out: list[Node] = []
    folds: dict = {}
    todo, seen = [side], set()
    while todo:
        n = todo.pop()
        if _is_name(n):
            if n.name not in seen and (body := model.body(n.name)) is not None:
                todo.append(body)
            seen.add(n.name)
            continue
        for op, w, past, _ in _restricted_args(n, folds):
            if past and model.reads(w).kind() != "parameter" and _may_pass_0(w, model):
                edge: Node = Compare(">=", w, _ZERO)
                if op == "^" and _number(expo := n.children[1]) is None:
                    edge = Logic("or", edge, Compare("==", expo, Func("rint", (expo,))))
                if edge not in out:
                    out.append(edge)
        todo.extend(
            c
            for i, c in enumerate(n.children)
            if _passes_nan(n, i, folds) or (isinstance(n, Func) and n.name in _WHOLE)
        )
    return out


def _may_pass_0(w: Node, model: _Model) -> bool:
    """Whether ``w`` is written so that it may be below 0, functions followed. A sum or a product
    of concentrations is not: it is below 0 by the solver's error alone."""
    todo, seen = [w], set()
    while todo:
        n = todo.pop()
        if (
            isinstance(n, Neg)
            or (isinstance(n, Arith) and n.op == "-")
            or (isinstance(n, Func) and n.name not in _KEEPS_POSITIVE)
        ):
            return True
        if _is_name(n) and n.name not in seen and (body := model.body(n.name)) is not None:
            todo.append(body)
        if _is_name(n):
            seen.add(n.name)
        todo.extend(n.children)
    return False


def in_domain(text: ModelText) -> ModelText:
    """``text`` with each comparison that is no number past an edge written with that edge:
    ``sqrt(X - c) < 2`` as ``X - c >= 0 and sqrt(X - c) < 2``.

    The comparison is false below ``c``, where a NaN compares false, and may turn as X passes
    ``c`` with no zero of its own residual. Written so, the edge is a switch of the table, and
    the run stops on it and reads the other switches again."""
    texts = [t for _, t in (*text.functions, *text.parameters)] + [e.trigger for e in text.events]
    if not any(_HAS_EDGE.search(t) for t in texts):
        return text
    model = _Model(text)

    def guarded(n: Node, kids: list[Node]) -> Node:
        new = with_children(n, kids)
        if not isinstance(n, Compare) or n.op == "!=":
            return new
        for edge in [*_edge_conditions(n.left, model), *_edge_conditions(n.right, model)]:
            new = Logic("and", edge, new)
        return new

    def written(t: str) -> str:
        if not any(c in t for c in "<>="):
            return t
        tree = model.parse(t)
        new = cast(Node, fold(tree, guarded))
        return t if new == tree else to_exprtk(new)

    return replace(
        text,
        functions=tuple((n, written(t)) for n, t in text.functions),
        parameters=tuple((n, written(t)) for n, t in text.parameters),
        events=tuple(replace(e, trigger=written(e.trigger)) for e in text.events),
    )


# ─── Clocks and the right-hand side ──────────────────────────────────────────


def _recognize_clocks(model: _Model) -> None:
    """Contract D7's counter clocks, into ``model.clocks``, and the names
    that read only clocks, into ``model.clock_names`` (observables; a
    species is read by its own name only where nothing else has it).

    A species is a clock where no reaction consumes it and every reaction
    that makes it does so at a constant rate. One that no reaction changes,
    or that the engine holds fixed, is a clock at rate 0: it keeps its value
    between events. It is found first, so that a rate reading it (a parameter
    an event sets, as SBML loaders hold one) is constant between events too.
    A species in a compartment whose size moves is no clock."""
    text = model.text
    n = len(text.species)
    changes: list[list[tuple[Reaction, int]]] = [[] for _ in range(n)]
    for r in text.reactions:
        delta: dict[int, int] = {}
        for i in r.reactants:
            delta[i] = delta.get(i, 0) - 1
        for i in r.products:
            delta[i] = delta.get(i, 0) + 1
        for i, d in delta.items():
            if 0 <= i < n and d != 0:
                changes[i].append((r, d))
    movable = [i not in text.live_volume for i in range(n)]
    held = {i: False for i in range(n) if movable[i] and (i in text.fixed or not changes[i])}
    _set_clocks(model, held)
    made = {
        i: True
        for i in range(n)
        if movable[i]
        and i not in held
        and all(d > 0 and _constant_rate(model, r) for r, d in changes[i])
    }
    _set_clocks(model, {**held, **made})


def _set_clocks(model: _Model, made: dict[int, bool]) -> None:
    text = model.text
    clocks = frozenset(made)
    alone: dict[int, list[str]] = {}
    model.clock_names = {}
    for name, entries in text.observables:
        idx = frozenset(j for j, _ in entries)
        if idx and idx <= clocks:
            model.clock_names[name] = idx
            if len(idx) == 1:
                alone.setdefault(next(iter(idx)), []).append(name)
    model.clocks = {
        i: Clock(
            species=i,
            name=text.species[i],
            observables=tuple(alone.get(i, ())),
            made=made[i],
            event_set=i in model.event_set,
        )
        for i in sorted(made)
    }
    # What a name reads, and what a factor depends on, may have changed.
    model.forget_reads()


def _constant_rate(model: _Model, r: Reaction) -> bool:
    """Whether a reaction's flux is constant between events: it reads no
    state, time, table or delay, only parameters and the clocks known so far
    (those at rate 0)."""
    if r.rate_law == "mm":
        return False
    if r.reactants and not r.whole_flux:
        return False
    for name in r.rate:
        if model.has_body(name):
            reads = model.reads_name(name)
            if reads.state or reads.time or reads.delayed:
                return False
        elif name not in model.constant:
            return False
    return True


def _rhs_names(model: _Model) -> frozenset[str]:
    """Every name the reactions' rates read, functions, derived parameters
    and tables followed."""
    seen: set[str] = set()
    todo = [name for r in model.text.reactions for name in r.rate]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        if name in model.tables:
            index = model.tables[name].index
            if index is not None:
                todo.append(index)
        elif model.has_body(name):
            todo.extend(model.names_in_body(name))
    return frozenset(seen)


# ─── Building the table ──────────────────────────────────────────────────────


def _expressions(model: _Model) -> list[tuple[str, str, Node]]:
    """Every expression the pass reads, as ``(where, owner, tree)``."""
    text = model.text
    out: list[tuple[str, str, Node]] = []
    for name, _ in text.functions:
        tree = model.body(name)
        if tree is not None:
            out.append(("function", name, tree))
    for name, expr in text.parameters:
        if expr and name not in model.function_text:
            tree = model.body(name)
            if tree is not None:
                out.append(("parameter", name, tree))
    for k, e in enumerate(text.events):
        label = e.id or f"event {k}"
        for where, src in (
            ("event trigger", e.trigger),
            ("event delay", e.delay),
            ("event priority", e.priority),
        ):
            if src:
                out.append((where, label, model.parse(src)))
        for j, (_, src) in enumerate(e.assignments):
            if src:
                out.append(("event assignment", f"{label}[{j}]", model.parse(src)))
    for k, eq in enumerate(text.algebraic):
        if isinstance(eq, AlgebraicEquation):
            tree = eq.residual
        elif isinstance(eq, Node):
            tree = eq
        else:
            tree = model.parse(eq)
        out.append(("algebraic", f"algebraic {k}", tree))
    return out


def read_switches(text: ModelText) -> SwitchTable:
    """The switch table of a model given as :class:`ModelText`."""
    global _keys
    outer = _keys
    if outer is None:
        _keys = {}
    try:
        return _read_switches(text)
    finally:
        _keys = outer


def _read_switches(text: ModelText) -> SwitchTable:
    model = _Model(text)
    _recognize_clocks(model)
    rhs = _rhs_names(model)
    exprs = _expressions(model)

    sites: list[_Site] = []
    for where, owner, tree in exprs:
        sites.extend(_sites(tree, where, owner, model))

    # The switched nodes: a binary kink (or an n-ary one's last fold step,
    # whose sides are the node's), and each `if` a comparison decides. Each is
    # a factor of its own in a polynomial, so a side can be put in its place.
    switched: dict[int, tuple] = {}
    factor_node: dict[tuple, int] = {}
    kink_sites: dict[int, list[int]] = {}
    if_sites: dict[int, list[int]] = {}
    for k, s in enumerate(sites):
        if s.construct in ("abs", "clamp") or (
            s.construct in ("max", "min") and s.part == len(s.node.children) - 2
        ):
            kink_sites.setdefault(id(s.node), []).append(k)
        elif s.deciding_if is not None:
            if_sites.setdefault(id(s.deciding_if), []).append(k)
    for nid, ks in (*kink_sites.items(), *if_sites.items()):
        switched[nid] = ("k", ks[0])
        factor_node[("k", ks[0])] = nid

    def poly(n: Node, with_switched: bool = False) -> _Poly:
        return model.poly(n, switched if with_switched else None)

    def g_of(k: int) -> _Poly:
        return poly(sites[k].residual)

    reached: dict = {}
    kinds = [_kind(s, g_of(k), poly, model, reached) for k, s in enumerate(sites)]
    _steps_held(kinds, sites, g_of, model, reached)
    _readers_held(kinds, sites, exprs, poly, g_of, model, switched, reached)
    _conditions_held(kinds, sites, poly, g_of, model, switched)
    reads = [model.reads(s.residual) for s in sites]
    # A switch that reads only parameters has no crossing in a run, and no
    # branch of it is held past its surface.
    crossable = frozenset(k for k, r in enumerate(reads) if r.kind() != "parameter")
    marks, quiet = _marks(
        sites, exprs, factor_node, kink_sites, if_sites, poly, g_of, model, crossable, reached
    )

    past: dict[int, set[int]] = {}
    on: set[int] = set()
    for m in marks:
        if m.on_surface:
            on.add(m.switch)
        else:
            past.setdefault(m.switch, set()).add(m.side)

    surface_of: dict[tuple, int] = {}
    switches: list[Switch] = []
    for k, s in enumerate(sites):
        r = reads[k]
        g = g_of(k)
        if s.surfaces == "zero":
            key: tuple = ("zero", _poly_key(g, model.constant))
        else:
            key = (s.surfaces, tuple(sorted(g.items())), s.knots)
        switches.append(
            Switch(
                id=k,
                where=s.where,
                owner=s.owner,
                path=s.path,
                part=s.part,
                construct=s.construct,
                holds=s.holds,
                node=s.node,
                residual=s.residual,
                surfaces=s.surfaces,
                knots=s.knots,
                sides=s.sides,
                kind=kinds[k],
                reads=r.kind(),
                names=r.names,
                clocks=r.clocks,
                delayed=r.delayed,
                in_rhs=s.where == "algebraic"
                or (s.where in ("function", "parameter") and s.owner in rhs),
                surface=surface_of.setdefault(key, k),
                not_finite_past=frozenset(past.get(k, ())),
                not_finite_on_surface=k in on,
            )
        )
    return SwitchTable(
        switches=tuple(switches),
        clocks=tuple(model.clocks[i] for i in sorted(model.clocks)),
        marks=tuple(marks),
        unresolved=frozenset(model.unresolved),
        atan2_cut=_atan2_cut(exprs, rhs, model),
        quiet=quiet,
        fading=_fading(switches, quiet, exprs, model),
    )


def _fading(
    switches: Sequence[Switch],
    quiet: Mapping[tuple[int, int], QuietParts],
    exprs: Sequence[tuple[str, str, Node]],
    model: _Model,
) -> dict[int, int]:
    """:attr:`SwitchTable.fading`: the switches of each surface with a side in
    ``quiet``, or an equality, that is a sum of two species or more, where each
    reaction's flux goes to 0 with that sum in every term that reads one of
    them, and nothing but the reactions reads one."""
    out: dict[int, int] = {}
    guards = {k for k, _ in quiet} | {s.id for s in switches if s.holds in ("==", "!=")}
    for first in sorted({switches[k].surface for k in guards}):
        here = [s for s in switches if s.surface == first]
        ways = {s.id: _way_up(model.poly(s.residual), model) for s in here}
        g = model.poly(switches[first].residual)
        near = Nearing(g if ways[first] > 0 else _poly_scale(g, -1.0), model)
        if len(near.leaves) < 2 or set(near.powers.values()) != {1.0}:
            continue
        if any(s.construct != "compare" for s in here):
            continue
        if _fluxes_fade(near, _Readers(here, model), switches, exprs, model):
            out.update(ways)
    return out


def _way_up(g: _Poly, model: _Model) -> int:
    """1 where ``g`` is a sum of species, and -1 where it is one's negative."""
    return 1 if Nearing(g, model).leaves else -1


def _fluxes_fade(
    near: Nearing,
    reads: _Readers,
    switches: Sequence[Switch],
    exprs: Sequence[tuple[str, str, Node]],
    model: _Model,
) -> bool:
    """Whether every flux that reads a switch fades, and nothing else reads one."""
    for r in model.text.reactions:
        if reads.names.isdisjoint(r.rate):
            continue
        if r.rate_law != "functional" or len(r.rate) != 1:
            return False
        reactants = () if r.whole_flux else r.reactants
        powers = sum(near.powers.get(("x", i), 0.0) for i in reactants)
        if not near.fades(model.poly(Sym(r.rate[0])), powers, reads.in_term):
            return False
    others = [s.residual for s in switches if s.id not in reads.ids]
    others += [tree for where, _, tree in exprs if where not in ("function", "parameter")]
    return not any(reads.in_term(m) for tree in others for m in model.poly(tree))


class _Readers:
    """What reads some comparisons: ``names``, the functions and derived
    parameters that do, themselves or through others, and :meth:`in_term`,
    whether a term of a polynomial does."""

    def __init__(self, switches: Sequence[Switch], model: _Model) -> None:
        self.ids = frozenset(s.id for s in switches)
        self._texts = frozenset(to_exprtk(s.node) for s in switches)
        self._model = model
        self._memo: dict[tuple, bool] = {}
        names = [
            n for n, _ in (*model.text.functions, *model.text.parameters) if model.has_body(n)
        ]
        found = {s.owner for s in switches}
        size = 0
        while len(found) != size:
            size = len(found)
            found.update(n for n in names if not found.isdisjoint(model.names_in_body(n)))
        self.names = frozenset(found)

    def in_term(self, factors: tuple) -> bool:
        return any(self._in_factor(f) for f, _ in factors)

    def _in_factor(self, f: tuple) -> bool:
        hit = self._memo.get(f)
        if hit is None:
            self._memo[f] = False  # while it is open
            hit = self._memo[f] = self._look(f)
        return hit

    def _look(self, f: tuple) -> bool:
        if f[0] == "p":
            return any(self.in_term(m) for m, _ in f[1])
        if f[0] != "a":
            return False
        node, kids = self._model.atom_info(f)
        return (isinstance(node, Compare) and to_exprtk(node) in self._texts) or any(
            self.in_term(m) for kid in kids for m in kid
        )


def _atan2_cut(exprs, rhs: frozenset[str], model: _Model) -> str | None:
    """:attr:`SwitchTable.atan2_cut`."""
    for where, owner, tree in exprs:
        if where != "algebraic" and not (where in ("function", "parameter") and owner in rhs):
            continue
        for n in _walk(tree):
            if isinstance(n, Func) and n.name == "atan2" and _unwritten_steps(n, model, {}):
                return owner
    return None


def _kind(s: _Site, g: _Poly, poly, model: _Model, reached: dict) -> str:
    """A switch's kind, read from the expression: see the module's
    docstring."""
    if s.construct in _KINKS or (s.construct == "iclamp" and s.part < 2):
        # A kink's sides meet on its surface. A max, min or clamp drops an
        # argument that is not a number, after the first (``max(c,
        # sqrt(X - k))`` is c below k), so its sides must meet at the
        # residual's edges too; an iclamp's bound that is not one gives the
        # other bound, so it may not have an edge. abs passes a value that
        # is not a number on. Each changes side where its residual does
        # through a pole, as a comparison does, so its sides must meet
        # there too. A clamp whose bounds cross jumps from its lower bound to
        # its upper one as its value passes the lower (``clamp(c, X, d)``
        # with d below c), so they must be shown in order there; at the
        # upper bound its value is the lower one on both sides.
        if s.sides is not None:
            p = _poly_add(poly(s.sides[0]), poly(s.sides[1]), -1.0)
        else:
            p = {(): 1.0}
        if s.construct == "clamp" and s.part == 0 and isinstance(s.node, Func):
            lo, _, hi = s.node.args
            gap = _poly_add(poly(hi), poly(lo), -1.0)
            if gap and not _shown_positive(gap, model):
                return "jump"
        held = _poles_held(p, g, model) and _edges_held(
            p, s, poly, model, reached, edges=s.construct != "abs"
        )
        return "bend" if held else "jump"
    if s.construct == "table":
        if isinstance(s.node, TableFunction):
            step = s.node.method == "step"
        else:
            assert isinstance(s.node, Call)
            step = model.tables[s.node.name].method == "step"
        if step:
            return "jump"
        # A linear table is continuous in its index, which must not jump: a
        # pole or an edge of the index jumps the table between its ends
        # (``tfun(..., 1/(X - c))`` at X = c).
        one = {(): 1.0}
        held = _poles_held(one, g, model) and _edges_held(one, s, poly, model, reached)
        return "bend" if held else "jump"
    if s.deciding_if is None:
        return "jump"
    branches = _poly_add(poly(s.deciding_if.then), poly(s.deciding_if.otherwise), -1.0)
    if (
        _vanishes_on(branches, g, model, "all")
        and _poles_held(branches, g, model)
        and _edges_held(branches, s, poly, model, reached)
    ):
        return "bend"
    return "jump"


def _steps_held(kinds: list[str], sites, g_of, model: _Model, reached: dict) -> None:
    """Make a jump of each bend on whose surface the right-hand side steps
    with no comparison or kink written there (:func:`_written_steps`):
    ``if(X > c, X - c, 0) + tanh(1/(X - c))`` is a jump, as the ``tanh`` is
    -1 below c and 1 above, and so is the bend beside ``(X - c)/sqrt((X -
    c)^2)`` or ``atan2(X - c, -1)``. The table lists no switch for such a
    step, so the bend on its surface stands for it. The rate that steps need
    not be the one that holds the bend: the right-hand side, all of it,
    steps there. A step on no switch's surface is no switch's kind to show.

    A pole of the parameters alone, as ``tanh((X - c)/k)`` holds where k is
    0, is the model's singularity, not a step (see "Surfaces").

    Past :data:`_MAX_STEP_PROOFS` readings, a bend a step reads the same as
    is a jump: a restart, never a step missed."""
    bends = [
        k
        for k, s in enumerate(sites)
        if kinds[k] == "bend" and model.reads(s.residual).kind() != "parameter"
    ]
    # A step only makes a bend a jump: with no bend to read, none is read,
    # nor a step whose surface reads nothing a bend's surface reads, which
    # is apart from each (:func:`_apart`).
    near = frozenset().union(
        *(model.poly_support(c.poly) for k in bends for c in _components(g_of(k), model))
    )
    steps = _written_steps(model, reached, near) if bends else None
    if not steps:
        return
    budget = [_MAX_STEP_PROOFS]
    for k in bends:
        if _steps_on(steps, sites[k], g_of(k), model, budget):
            kinds[k] = "jump"


#: A surface on which the right-hand side may step, with the nodes whose
#: sign changes there (:func:`_sign_surfaces`).
_Step = tuple[_Poly, list[Node]]


def _written_steps(model: _Model, memo: dict, near: frozenset | None = None) -> list[_Step]:
    """The surfaces on which the right-hand side may step with no comparison
    or kink written: in each reaction's rate and algebraic residual
    (:func:`_rate_roots`), and in the functions, derived parameters and table
    indexes they read, followed by name. At each node, a pole of what a run
    moves that changes sign (:func:`_pole_steps`), and a step written with
    neither (:func:`_unwritten_steps`).

    What is read only as a condition is set aside: it moves the side of the
    comparison that reads it, and the ``if`` it decides is read by its
    branches (``if(atan2(X - c, -1) > d, Y, Y)`` is Y). So is a pole whose
    infinite value reaches the right-hand side, where its numerator is not
    0, nor any factor it is multiplied by on the way (:func:`_beside`): the
    run is not finite beside it, and fails there (``1/(1 + tfun(...))``).
    One taken in on its way is not (``tanh(1/(X - c))``), nor one whose
    numerator, or a factor beside it, may be 0 with it, as its value may
    then be finite on both sides (``sqrt((X - c)^2)/(X - c)`` and
    ``(1/(X - c))*sqrt((X - c)^2)`` are -1 below c and 1 above), nor one a
    run crosses with finite values beside it (:func:`_crossed_pole`,
    ``asinh(1/(X - c))``). A body is
    read once where its value reaches the right-hand side so, and once where
    it is taken in. With ``near``, a step whose surface reads nothing in it
    (:func:`_meets`) is not read."""
    folds = memo.setdefault("folds", {})

    def apart(z: _Poly) -> bool:
        return near is not None and not _meets(model.poly_support(z), near)

    out: dict[tuple, _Step] = {}
    seen: set[tuple[str, bool]] = set()
    todo: list[tuple[Node, bool]] = [(t, True) for t in _rate_roots(model)]
    while todo:
        tree, loud = todo.pop()
        reach, condition = _value_paths(tree, loud, folds)
        for n in _walk(tree):
            if id(n) in condition:
                continue
            if _is_name(n):
                read: list[tuple[str, bool]] = []
                if model.has_body(n.name):
                    # A body reached through what must be shown on a pole's
                    # surface is read as not reaching the right-hand side.
                    read.append((n.name, id(n) in reach and reach[id(n)] is None))
                elif n.name in model.tables:
                    index = model.tables[n.name].index
                    if index is not None and model.has_body(index):
                        read.append((index, False))  # a table holds its ends
                for key in read:
                    body = model.body(key[0])
                    if key not in seen and body is not None:
                        seen.add(key)
                        todo.append((body, key[1]))
                continue
            for z, at, top, soft in _pole_steps(n, model, folds):
                if apart(z) or (
                    not soft and id(n) in reach and _loud_on(z, top, model, reach[id(n)])
                ):
                    continue
                out.setdefault(_poly_key(z, model.constant), (z, []))[1].append(at)
            for z, at in _unwritten_steps(n, model, folds, near):
                if not apart(z):
                    out.setdefault(_poly_key(z, model.constant), (z, []))[1].append(at)
    return list(out.values())


#: What must be shown on a pole's surface for its infinite value to reach the
#: right-hand side beside it: pairs of a node and ``"nonzero"`` or
#: ``"finite"``, chained from the pole's parent up to the root (``None`` at
#: the root).
_Chain = tuple | None


def _value_paths(tree: Node, loud: bool, folds: dict) -> tuple[dict[int, _Chain], set[int]]:
    """The nodes of ``tree`` whose infinite value reaches its root's beside
    the surface where it is, where ``loud`` (:func:`_beside`, and an ``if``'s
    branch on the side its condition takes it), each with what must be shown
    on that surface for it to; and the nodes read only as a condition: below
    a comparison, a logical operation, a function of truth values, or an
    ``if``'s condition."""
    reach: dict[int, _Chain] = {}
    condition: set[int] = set()
    stack: list[tuple[Node, bool, _Chain, bool]] = [(tree, loud, None, False)]
    while stack:
        n, r, chain, c = stack.pop()
        if r:
            reach[id(n)] = chain
        if c:
            condition.add(id(n))
        truth = isinstance(n, (Compare, Logic)) or (
            isinstance(n, Func) and n.name in _TRUTH_VALUED
        )
        for i, child in enumerate(n.children):
            need = () if isinstance(n, If) and i > 0 else _beside(n, i, folds)
            under = c or truth or (isinstance(n, If) and i == 0)
            below = (need, chain) if need else chain
            stack.append((child, r and need is not None, below, under))
    return reach, condition


def _beside(n: Node, i: int, folds: dict) -> tuple | None:
    """What must be shown on a surface where ``n``'s ``i``-th child is
    infinite for ``n`` to be infinite, or no number, beside it too: ``None``
    where it need not be for any (:func:`_keeps_infinite`); else pairs of a
    node and what it must be shown there: a product's other factors not 0
    (``(1/(X - c))*sqrt((X - c)^2)`` is -1 below c and 1 above), a divisor
    finite, a sum's other terms finite (``(1 + hypot(X - c, 0))/(X - c) -
    1/(X - c)`` is -1 below c and 1 above). ``sin``, ``cos`` and ``tan`` of
    a value that grows without bound, and a remainder of it, stay finite
    beside where it is infinite, and ``asinh`` of it grows as its log, which
    a run crosses (``asinh(1/(X - c))`` is -21 a billionth below c and 21
    above)."""
    if not _keeps_infinite(n, i, folds):
        return None
    if isinstance(n, Arith):
        if n.op == "*":
            return ((n.children[1 - i], "nonzero"),)
        if n.op == "/":
            return ((n.children[1], "finite"),)
        if n.op == "%":
            return None
        if n.op in ("+", "-"):
            return ((n.children[1 - i], "finite"),)
    if isinstance(n, Func):
        if n.name == "mul":
            return tuple((k, "nonzero") for j, k in enumerate(n.children) if j != i)
        if n.name in ("sum", "avg"):
            return tuple((k, "finite") for j, k in enumerate(n.children) if j != i)
        if n.name in ("sin", "cos", "tan", "asinh"):
            return None
    return ()


def _loud_on(z: _Poly, top: _Poly | None, model: _Model, chain: _Chain) -> bool:
    """Whether a pole on ``z = 0`` whose value reaches the right-hand side
    through ``chain`` (:func:`_value_paths`) is infinite beside it: ``top``,
    what it is infinite only where it is not 0 (a division's numerator),
    shown not 0 there, and each node of the chain shown as it must be."""
    comps = _components(z, model)
    if top is not None and (not comps or not all(_nonzero_on(top, c, model, 0) for c in comps)):
        return False
    while chain is not None:
        needs, chain = chain
        for node, need in needs:
            q = model.poly(node)
            if not comps or not all(
                _nonzero_on(q, c, model, 0) if need == "nonzero" else _finite_on(q, c, model, 0)
                for c in comps
            ):
                return False
    return True


def _steps_on(steps: list[_Step], s: _Site, g: _Poly, model: _Model, budget: list[int]) -> bool:
    """Whether one of ``steps``, each a surface on which the right-hand side
    may step, may lie on a part of the bend ``s``'s surface ``g = 0``: where
    it reads what that part reads (:func:`_apart`) and is not shown not 0
    there. A node whose sign changes on the step that holds the bend's own
    switched node is read with the node's value as itself, the same from
    either side on ``g = 0`` (:func:`_nonzero_on`): ``1 + max(0, X - c)`` is
    1 on X = c, as is ``exp(max(0, X - c))``. ``budget`` holds how many
    readings are left; with none left, a step that is not apart is on the
    surface."""
    comps = _components(g, model) if g else []
    if not comps:
        return False  # the bend changes side only between runs
    for z, nodes in steps:
        left = []
        for c in comps:
            if _apart(z, c, model):
                continue
            if budget[0] <= 0:
                return True
            budget[0] -= 1
            if not _nonzero_on(z, c, model, 0):
                left.append(c)
        if left and not any(_nonzero_with_value(at, s, left, model) for at in nodes):
            return True
    return False


def _apart(z: _Poly, comp: _Component, model: _Model) -> bool:
    """Whether a step's surface ``z = 0`` meets the component only on a set
    of measure zero, as ``z`` reads no species, and not time, that the
    component reads, and neither may read what is not known (a function the
    model does not define, called with an argument: ``g(X)``).
    ``tanh(1/(Y - d))`` steps where Y is d, and a run crosses X = c, or
    t = c, where Y is d only by chance, however Y is written. A ``z`` 0 over
    a region of what it reads (``floor(Y) - k``) divides by 0 there, or 0 by
    0: the model's singularity (see "Surfaces")."""
    reads = model.poly_support(comp.poly)
    return all(
        not model.support(f) or not _meets(model.support(f), reads) for m in z for f, _ in m
    )


def _nonzero_with_value(tree: Node, s: _Site, comps, model: _Model) -> bool:
    """Whether ``tree``, read with the bend ``s``'s switched node (and each
    copy of it) as the node's value, is shown not 0 on each of ``comps``, a
    side of the node put in (:func:`_nonzero_on`). False where it holds no
    copy of the node."""
    values = _side_values(s)
    if values is None:
        return False
    v = ("v", id(s))
    twins = _twins(_switched_node(s), tree, model)
    as_v = dict.fromkeys(twins, v)
    side_maps = [dict.fromkeys(twins, model.poly(side)) for side in values]
    model.deferred = (v, side_maps, [{} for _ in side_maps])
    try:
        wv = model.poly(tree, as_v)
        if not any(v in model.support(f) for m in wv for f, _ in m):
            return False
        return all(_nonzero_on(wv, c, model, 0) for c in comps)
    finally:
        model.deferred = None
        model.forget([as_v, *side_maps])


def _param_factor(f: tuple, model: _Model) -> bool:
    """Whether a factor is a quantity of parameters alone, which a run holds
    at one value: it depends on nothing that moves (a parameter, a step,
    clamp or choice of them), or it is a built-in of numbers alone
    (``sin(0)``)."""
    support = model.support(f)
    if not support:
        return True
    if support != _ANYTHING or f[0] != "a":
        return False
    node, kids = model.atom_info(f)
    return not isinstance(node, Call) and not any(m for q in kids for m in q)


def _param_like(q: _Poly, model: _Model) -> bool:
    return all(_param_factor(f, model) for m in q for f, _ in m)


# Built-ins infinite with opposite signs on the two sides of each zero of a
# built-in of their argument: tan and sec at each of cos's, cot and csc at
# each of sin's, tgamma at each integer at or below 0 (a zero of sin(pi*w),
# which holds the integers above 0 too). No double sits at most of them
# (``cot(pi)`` is finite), but a run crosses each, and a bend's surface may
# hold one up to rounding (``tan(X - c + 1.5707963267948966)`` at X = c).
_ODD_POLES = {"tan": "cos", "sec": "cos", "cot": "sin", "csc": "sin", "tgamma": "sin"}

# A value that is never below 0: it changes sign nowhere.
_NOT_NEGATIVE = frozenset(("abs", "cosh", "exp", "hypot", "sqrt"))


#: A pole on a surface (:func:`_pole_steps`): the surface, the node whose
#: sign changes there, what the pole is infinite only where it is not 0
#: (``None`` where nothing), and whether a run may cross it with finite values
#: beside it.
_PoleStep = tuple[_Poly, Node, _Poly | None, bool]


def _pole_steps(n: Node, model: _Model, folds: dict) -> list[_PoleStep]:
    """Where ``n`` is infinite with each sign on either side, at a pole of
    what a run moves: the sign surfaces of ``w`` (:func:`_sign_surfaces`),
    where ``n`` is a division by ``w`` that ExprTk keeps, an odd whole power
    below 0 of it, or a root of it of an odd whole degree below 0; where
    ``n`` is ``tan``, ``sec``, ``cot``, ``csc`` or ``tgamma`` of ``w``, each
    of its poles (:data:`_ODD_POLES`); where ``n`` is ``logn(x, b)``, the
    sign surfaces of ``b - 1``, as it is ``log(x)/log(b)``; and where ``n``
    is ``root(x, d)``, ``d``'s, as ``x`` to the power ``1/d`` is infinite on
    one side of where ``d`` is 0 and 0 on the other. ``tanh(1/(X - c))`` is
    -1 below c and 1 above, and ``tanh(root(k, X - c))`` 0 below and 1
    above. A power that is no number may be an odd whole one below 0: a run
    that crosses ``(X - c)^k`` with finite values beside it has a whole k,
    and ``(X - c)^(-cos(0))`` is ``1/(X - c)``. A log's argument, an even
    power below 0 and one that is not whole are infinite with one sign on
    either side, or not a number on one, which a run reports (but see
    :func:`_unwritten_steps`). A ``w`` of parameters alone is not 0 for a
    model whose expressions are finite (see "Surfaces"), and one that is a
    quantity of parameters alone between its own switches' surfaces
    (``if(t < t1, a1, a2)``) changes sign only there, where it jumps, or not
    at all.

    A pole a run may cross with finite values beside it, as its order is
    below 1, is marked so (:func:`_crossed_pole`): ``1/root(X - c, 3)`` is
    infinite only on X = c."""
    w: Node | None = None
    top: _Poly | None = None
    soft = False
    if isinstance(n, Arith) and n.op == "/":
        if _may_keep(n, folds):
            w = n.right
            top = model.poly(n.left)
    elif (isinstance(n, Arith) and n.op == "^") or (
        isinstance(n, Func) and n.name == "pow" and len(n.args) == 2
    ):
        e = _exponent(n.children[1], model)
        if e is None:
            if not _shown_positive(model.poly(n.children[1]), model):
                w = n.children[0]
        elif float(e).is_integer() and e < 0 and int(e) % 2 == 1:
            w = n.children[0]
    elif isinstance(n, Func) and n.name == "root" and len(n.args) == 2:
        out: list[_PoleStep] = []
        x, d = n.args
        q = model.poly(d)
        if q and not _param_like(q, model) and not model.constant_between(d):
            one_off = _poly_add(model.poly(x), {(): 1.0}, -1.0)
            out.extend((z, at, one_off, False) for z, at in _sign_surfaces(d, model))
        e = _exponent(d, model)
        if e is None:
            if not _shown_positive(q, model):
                w, soft = x, True
        elif float(e).is_integer() and e < 0 and int(e) % 2 == 1:
            w, soft = x, e != -1
        if w is not None:
            out.extend(_poles_of(w, None, soft, model))
        return out
    elif isinstance(n, Func) and n.name == "logn" and len(n.args) == 2:
        w = Arith("-", n.args[1], _ONE)
        top = model.poly(Func("log", (n.args[0],)))
    elif isinstance(n, Func) and n.name in _ODD_POLES and len(n.args) == 1:
        w = n.args[0]
    if w is None:
        return []
    if isinstance(n, Func) and n.name in _ODD_POLES:
        q = model.poly(w)
        if not q or _param_like(q, model) or model.constant_between(w):
            return []
        # Each pole, as a zero of the built-in it is a pole of.
        u = Arith("*", Num(repr(math.pi)), w) if n.name == "tgamma" else w
        at = Func(_ODD_POLES[n.name], (u,))
        z = model.poly(at)
        return [(z, at, None, _crossed_pole(w, model))] if z else []
    return _poles_of(w, top, soft, model)


def _poles_of(w: Node, top: _Poly | None, soft: bool, model: _Model) -> list[_PoleStep]:
    """The pole steps of a division by ``w``, or a power of it below 0: its
    sign surfaces, unless it is a quantity of parameters alone."""
    q = model.poly(w)
    if not q or _param_like(q, model) or model.constant_between(w):
        return []
    soft = soft or _crossed_pole(w, model)
    return [(z, at, top, soft) for z, at in _sign_surfaces(w, model)]


def _crossed_pole(w: Node, model: _Model) -> bool:
    """Whether a pole where ``w`` is 0 may be of an order below 1, so that a
    run crosses it with finite values on either side: ``w`` holds a root, or
    a power that is not shown a whole number at or above 1, in it or in the
    functions, derived parameters and tables' indices it reads.
    ``1/root(X - c, 3)`` is -1000
    a billionth below c and 1000 a billionth above, and ``1/(X - c)`` stops
    a run beside c. Read wide: a pole read as crossed is a step, which may
    make a bend a jump, a restart, never a step missed."""
    names: set[str] = set()
    stack = [w]
    while stack:
        n = stack.pop()
        if isinstance(n, Func) and n.name in ("root", "sqrt"):
            return True
        if (isinstance(n, Arith) and n.op == "^") or (
            isinstance(n, Func) and n.name == "pow" and len(n.args) == 2
        ):
            e = _exponent(n.children[1], model)
            if e is None or not float(e).is_integer() or e < 1:
                return True
        if _is_name(n) and n.name not in names:
            names.add(n.name)
            body = model.body(n.name)
            if body is not None:
                stack.append(body)
            elif n.name in model.tables:
                # A table is as near its index's value as its slope allows.
                index = model.tables[n.name].index
                if index is not None:
                    stack.append(Sym(index))
        stack.extend(n.children)
    return False


def _exponent(n: Node, model: _Model) -> float | None:
    """A power's exponent where it is a number, written as one or worked out
    by the algebra (``-cos(0)`` and ``-(k/k)`` are -1), or ``None``."""
    e = _number(n)
    if e is not None:
        return e
    q = model.poly(n)
    if not q:
        return 0.0
    if len(q) == 1 and () in q:
        return q[()]
    return None


def _unwritten_steps(
    n: Node, model: _Model, folds: dict, near: frozenset | None = None
) -> list[_SignSurface]:
    """Surfaces on which ``n`` may step with no comparison written in it, and
    no pole that changes sign: ``atan2(y, x)`` across its cut, ``y``'s sign
    surfaces where x may be below 0 (``atan2(X - c, -1)`` is -pi below c and
    pi above), and at its origin, ``y``'s where x is not shown finite and not
    0 there (``atan2(X - c, exp(-1/(X - c)^2))`` is -pi/2 below c and pi/2
    above) and ``x``'s where y is not shown not 0 there (``atan2(0, X - c)``
    is pi below c and 0 above, and so is ``atan2((X - c)^2, X - c)`` next to
    c); a quotient's numerator's sign
    surfaces where its divisor is not shown not 0 (``(X - c)/sqrt((X - c)^2)``
    is -1 below c and 1 above, and so is ``(X - c)/max(Y - d, 0)`` wherever
    Y is below d); a product's factor's where the others are not shown finite
    (``(X - c)*((X - c)^2)^-0.5``); a power's exponent's, where it is no
    number and its base is not shown finite and not 0 (``max(0, k)^(X - c)``
    is 1 below c and 0 above wherever k is below 0, and 0 to a power below 0
    is infinite); and anywhere, a model's function called
    with arguments, which no loader writes: what it holds is not read. The
    table lists no switch for any of these; a bend on such a surface is a
    jump. With ``near``, a surface that reads nothing in it is not read past
    its finding (:func:`_written_steps`)."""
    if isinstance(n, Func) and n.name == "atan2" and len(n.args) == 2:
        y, x = n.args
        out: list[_SignSurface] = []
        qx = model.poly(x)
        cut = not _shown_positive(qx, model)
        for z, at in _sign_surfaces(y, model):
            # Off the cut, at the origin: an x above 0 wherever it is finite
            # may still tend to 0 there, as exp(-1/(X - c)^2) does.
            if cut or any(not _nonzero_on(qx, c, model, 0) for c in _components(z, model)):
                out.append((z, at))
        qy = model.poly(y)
        for z, at in _sign_surfaces(x, model):
            if not qy or any(not _nonzero_on(qy, c, model, 0) for c in _components(z, model)):
                out.append((z, at))
        return out
    if isinstance(n, Call) and n.args:
        return [(model.poly(n), n)]
    # Each side that may change sign, with the rest: a divisor or a power's
    # base, which must be shown finite and not 0 where the side changes sign
    # (:func:`_nonzero_on` shows both), or a product of factors, shown finite
    # there.
    sides: list[tuple[Node, _Poly | None, str, Node]] = []
    if isinstance(n, Arith) and n.op == "/":
        if not _may_keep(n, folds):
            return []
        sides.append((n.left, model.poly(n.right), "nonzero", n.right))
    elif (isinstance(n, Arith) and n.op == "^") or (
        isinstance(n, Func) and n.name == "pow" and len(n.args) == 2
    ):
        base, expo = n.children
        if _exponent(expo, model) is None:
            sides.append((expo, model.poly(base), "nonzero", base))
    elif (isinstance(n, Arith) and n.op == "*") or (isinstance(n, Func) and n.name == "mul"):
        kids = [model.poly(k) for k in n.children]
        for i, k in enumerate(n.children):
            rest: _Poly | None = {(): 1.0}
            for j, q in enumerate(kids):
                if j != i and rest is not None:
                    rest = _poly_mul(rest, q)
            if rest is not None and _finite_on(rest, _EVERYWHERE, model, 0):
                continue
            others = [c for j, c in enumerate(n.children) if j != i]
            sides.append((k, rest, "finite", reduce(partial(Arith, "*"), others)))
    out = []
    for side, rest, need, rest_tree in sides:

        def held(q: _Poly, c: _Component, need: str = need) -> bool:
            if need == "nonzero":
                return _nonzero_on(q, c, model, 0)
            return _finite_on(q, c, model, 0)

        alternatives: list[_Poly] | None = None
        for z, at in _sign_surfaces(side, model):
            if near is not None and not _meets(model.poly_support(z), near):
                continue
            comps = _components(z, model)
            if rest is not None and all(held(rest, c) for c in comps):
                continue
            # Each choice the rest holds, as each of its sides: one of them
            # is the rest near the surface (``kv/(k - T)`` with T an ``if``
            # that is 0 on either side of where T's numerator changes sign).
            if alternatives is None:
                alternatives = _choice_sides(rest_tree, model) or []
            if not alternatives or not all(held(q, c) for q in alternatives for c in comps):
                out.append((z, at))
    return out


#: A surface on which a node may change sign, with that node.
_SignSurface = tuple[_Poly, Node]


def _sign_surfaces(w: Node, model: _Model) -> list[_SignSurface]:
    """The polynomials where ``w``'s sign may change: a product's or a
    quotient's are its factors', a negation's its argument's, an odd power's
    its base's, a function's or derived parameter's its body's, and each
    other's is its own polynomial, where it reads what a run moves and may be
    below 0 or above it (:func:`_side_polys`).
    ``-abs(X - c)``, ``-(X - c)^2``, ``((X - c)^2)^0.5`` and ``root((X -
    c)^2, 2)`` have none: a power that is even, or not whole, is never below
    0 where it is a number. A power that is no number (``X^k``) has its
    base's."""
    out: list[_SignSurface] = []
    names: set[str] = set()
    stack = [w]
    while stack:
        n = stack.pop()
        if isinstance(n, Neg):
            stack.append(n.children[0])
            continue
        if (isinstance(n, Arith) and n.op in ("*", "/")) or (
            isinstance(n, Func) and n.name == "mul"
        ):
            stack.extend(reversed(n.children))
            continue
        if isinstance(n, Func) and n.name in _NOT_NEGATIVE:
            continue
        e: float | None = None
        if (isinstance(n, Arith) and n.op == "^") or (
            isinstance(n, Func) and n.name == "pow" and len(n.args) == 2
        ):
            e = _number(n.children[1])
        elif isinstance(n, Func) and n.name == "root" and len(n.args) == 2:
            # root(w, d) is w to the power 1/d; an odd whole d keeps w's sign.
            degree = _number(n.args[1])
            if degree is not None and degree != 0:
                odd = float(degree).is_integer() and int(degree) % 2 == 1
                e = 1.0 if odd else 1.0 / degree
        if e is not None and (not float(e).is_integer() or int(e) % 2 == 0):
            continue
        if e is not None and int(e) % 2 == 1:
            stack.append(n.children[0])
            continue
        if e is None and _power_not_a_number(n):
            # Above 0 it is above 0; below 0 it is no number unless the
            # power is whole, and then keeps the base's sign or drops it,
            # which changes only where the power jumps (a switch of its own).
            stack.append(n.children[0])
            continue
        if model.constant_between(n):
            continue
        if _is_name(n) and n.name not in names:
            # A function or derived parameter, as its body: ``T()`` that is
            # ``X*Y/(k + X)`` changes sign where X or Y does, or k + X.
            body = model.body(n.name)
            if body is not None:
                names.add(n.name)
                stack.append(body)
                continue
        for q in _side_polys(n, model):
            if q and not all(model.is_constant(f) for m in q for f, _ in m):
                out.append((q, n))
    return out


def _power_not_a_number(n: Node) -> bool:
    """Whether ``n`` is a power whose exponent is no number (``X^k``,
    ``pow(X, a())``, ``root(X, n)``)."""
    if (isinstance(n, Arith) and n.op == "^") or (
        isinstance(n, Func) and n.name in ("pow", "root") and len(n.args) == 2
    ):
        return _number(n.children[1]) is None
    return False


def _side_polys(n: Node, model: _Model) -> list[_Poly]:
    """Where ``n`` may change sign, as polynomials: none where it is shown
    above 0 or below it; else its polynomial, with each kink and ``if`` it
    holds (in it, and in the functions and derived parameters it reads) put
    as each of its sides, up to :data:`_MAX_SIDE_CHOICES` ways. ``1 + max(0, X
    - c)`` is 1 or 1 + X - c, never 0 on X = c; read as a polynomial in the
    ``max``, it is not shown so. A side that holds another choice is read as
    each of its sides in turn (``if(t < a, 0, if(t < b, t, 1))`` is 0, t or
    1). A side's surface where the choice does not take that side is read
    too, which may make a bend there a jump: a restart, never a step
    missed. A table whose values are given changes sign only at its knots and
    between two (:func:`_table_sign_knots`)."""
    q = model.poly(n)
    if not q or _shown_positive(q, model) or _shown_positive(_poly_scale(q, -1.0), model):
        return []
    knots = _table_sign_knots(n, model)
    if knots is not None:
        return knots
    sides = _choice_sides(n, model)
    return [q] if sides is None else sides


def _choice_sides(n: Node, model: _Model) -> list[_Poly] | None:
    """``n``'s polynomial with each kink and ``if`` it holds (in it, and in
    the functions and derived parameters it reads) put as each of its sides:
    near any surface, ``n`` is one of them. ``None`` where it holds none, or
    more than :data:`_MAX_SIDE_CHOICES` ways."""
    hit = model.sides_memo.get(id(n))
    if hit is not None and hit[0] is n:
        return hit[1]
    out = _choice_sides_of(n, model)
    model.sides_memo[id(n)] = (n, out)
    return out


def _choice_sides_of(n: Node, model: _Model) -> list[_Poly] | None:
    choices: list[tuple[Node, tuple[Node, ...]]] = []
    names: set[str] = set()
    stack = [n]
    while stack:
        m = stack.pop()
        if isinstance(m, If):
            choices.append((m, (m.then, m.otherwise)))
        elif isinstance(m, Func) and m.name == "abs" and len(m.args) == 1:
            choices.append((m, (m.args[0], Neg(m.args[0]))))
        elif isinstance(m, Func) and m.name in ("max", "min", "clamp") and m.args:
            choices.append((m, tuple(m.args)))
        elif _is_name(m) and m.name not in names and model.has_body(m.name):
            names.add(m.name)
            body = model.body(m.name)
            if body is not None:
                stack.append(body)
            continue
        stack.extend(m.children)
    if not choices or math.prod(len(sides) for _, sides in choices) > _MAX_SIDE_CHOICES:
        return None
    out: list[_Poly] = []
    maps: list[dict] = []
    try:
        for pick in itertools.product(*(sides for _, sides in choices)):
            # A side may hold another choice (``if(t < a, 0, if(t < b, t, 1))``),
            # read as its own pick: each pass reads the sides one choice deeper.
            mapping: dict = {}
            for _ in choices:
                nxt = {
                    id(c): model.poly(side, mapping or None)
                    for (c, _), side in zip(choices, pick, strict=True)
                }
                maps.append(nxt)
                if nxt == mapping:
                    break
                mapping = nxt
            out.append(model.poly(n, mapping))
    finally:
        model.forget(maps)
    return out


def _table_sign_knots(n: Node, model: _Model) -> list[_Poly] | None:
    """Where a table whose values are given may change sign or leave 0, as
    its index less a number: each knot where it is 0 or takes a sign its
    neighbour does not, and, between two knots of a linear table, where it
    crosses 0. It holds its end values past its ends. ``None`` for any other
    node, and for a table whose values are not given."""
    if isinstance(n, TableFunction):
        if n.file is not None or not n.xs:
            return None
        index: Node = Time() if n.index is None else n.index
        xs = tuple(float(x) for x in n.xs)
        ys = tuple(float(y) for y in n.ys)
        linear = n.method != "step"
    elif isinstance(n, Call) and not n.args and n.name in model.tables:
        t = model.tables[n.name]
        index = Time() if t.index is None else Sym(t.index)
        xs, ys, linear = t.xs, t.ys, t.method != "step"
    else:
        return None
    if not xs or len(ys) != len(xs):
        return None
    sign = [(y > 0) - (y < 0) for y in ys]
    at: list[float] = []
    for i, x in enumerate(xs):
        near = sign[max(i - 1, 0) : i + 2]
        if sign[i] == 0 or len(set(near)) > 1:
            at.append(x)
        if linear and i + 1 < len(xs) and sign[i] * sign[i + 1] < 0:
            at.append(x - ys[i] * (xs[i + 1] - x) / (ys[i + 1] - ys[i]))
    g = model.poly(index)
    return [_knot_surface(g, x) for x in at]


def _rate_roots(model: _Model) -> list[Node]:
    """The values the right-hand side holds as they are: each reaction's
    rate that is a function or derived parameter, and each algebraic
    residual. (A rate's value times its reactants is its flux.)"""
    out: list[Node] = []
    seen: set[str] = set()
    for r in model.text.reactions:
        for name in r.rate:
            if name in seen:
                continue
            seen.add(name)
            if model.has_body(name):
                body = model.body(name)
                if body is not None:
                    out.append(body)
            elif name in model.tables:
                out.append(Call(name, ()))
    for eq in model.text.algebraic:
        if isinstance(eq, AlgebraicEquation):
            out.append(eq.residual)
        elif isinstance(eq, Node):
            out.append(eq)
        else:
            out.append(model.parse(eq))
    return out


def _readers_held(
    kinds: list[str], sites, exprs, poly, g_of, model: _Model, switched: dict, reached: dict
) -> None:
    """Make a jump of each bend that what holds its value jumps at. A bend's
    value is continuous across its surface, but an expression that holds it
    need not be: ``abs(X - c)/(X - c)`` is -1 below c and 1 above, and
    ``if(X > c, X - c, 0)/(X - c)`` is 0 below and 1 above. Such an
    expression is the ``if`` it stands for, with the node's value on either
    side of the surface put in the node's place (and in the functions and
    derived parameters it reads), and is held to what :func:`_kind` holds an
    ``if``'s branches to: see :func:`_reader_held`. Another switched node
    in it is one factor of a polynomial, read as finite only where each of
    its values is, and each branch of an ``if`` and each argument of a kink
    is read as an expression too: ``if(Y > d, abs(X - c)/(X - c), 0)``
    jumps at X = c where Y > d. A term that does not hold the node is the
    same on both sides, unless it is shown infinite on the surface:
    ``abs(X - c) + 1/(X - c)`` jumps there, as the right-hand side that
    holds it does. What is infinite there inside the node is the node's own
    to read (its marks, :func:`_marks`). A linear table is continuous at
    each knot, and what reads it is read there as it is beside a bend
    whose sides are worth the same: ``tfun([-1, 0, 1], [0, 0, 2], X)/X`` is
    0 below 0 and 2 above (:func:`_table_reader_held`)."""
    bends: dict[int, list[int]] = {}
    for k, s in enumerate(sites):
        if kinds[k] == "bend":
            bends.setdefault(id(_switched_node(s)), []).append(k)
    if not bends:
        return
    readers: dict[int, tuple[Node, str]] = {id(t): (t, owner) for _, owner, t in exprs}
    for s in sites:
        node = _switched_node(s)
        if id(node) in switched:
            kids = (node.then, node.otherwise) if isinstance(node, If) else node.children
            for t in kids:
                readers.setdefault(id(t), (t, s.owner))
    # A condition's residual is read too: ``if(abs(X - c)/(X - c) > 0, 1,
    # 0)`` jumps where its residual does, which no branch shows.
    for s in sites:
        if s.construct in _CONDITIONS:
            readers.setdefault(id(s.residual), (s.residual, s.owner))
    trees = list(readers.values())
    held = _nodes_reached([(None, None, t) for t, _ in trees], frozenset(bends), model)
    holders: dict[int, list[tuple[Node, str]]] = {}
    for reader, nodes in zip(trees, held, strict=True):
        for k in {k for nid in nodes for k in bends[nid]}:
            holders.setdefault(k, []).append(reader)
    for k in sorted(holders):
        s = sites[k]
        if s.construct == "table":
            if not all(
                _table_reader_held(tree, owner, s, g_of(k), poly, model, reached)
                for tree, owner in holders[k]
            ):
                kinds[k] = "jump"
            continue
        values = _side_values(s)
        if values is None:
            kinds[k] = "jump"
            continue
        node = _switched_node(s)
        g = g_of(k)
        comps = _components(g, model) if g else []
        inside = {id(e[5]) for e in _ops_reached(node, s.owner, model, reached)}
        sides = [poly(v) for v in values]
        maps = [{**switched, id(node): q} for q in sides]
        plain = [{id(node): q} for q in sides]
        for tree, owner in holders[k]:
            if not _reader_held(
                tree, owner, s, g, comps, maps, plain, inside, sites, poly, model, reached
            ):
                kinds[k] = "jump"
                break
        model.forget(maps + plain)


def _knot_values(s: _Site, model: _Model) -> list[tuple[float, _Poly]]:
    """A table's knots, each with what the table is worth there: the
    number given at it, or, where the values are not given, the table's
    own value, which is read as nothing but finite."""
    node = s.node
    if isinstance(node, TableFunction):
        ys: tuple = tuple(float(y) for y in node.ys)
    else:
        assert isinstance(node, Call)
        ys = model.tables[node.name].ys
    if len(ys) != len(s.knots):
        own = model.poly(node)
        return [(x, own) for x in s.knots]
    return [(x, {(): y} if y else {}) for x, y in zip(s.knots, ys, strict=True)]


def _knot_surface(g: _Poly, x: float) -> _Poly:
    """The residual of a table's knot at ``x``: its index less ``x``."""
    return _poly_add(g, {(): x}, -1.0) if x else g


def _table_reader_held(tree, owner, s: _Site, g: _Poly, poly, model: _Model, reached) -> bool:
    """Whether ``tree``, which holds a linear table, is shown not to jump at
    any of its knots. The table is continuous there, worth the same from
    either side, so ``tree`` is read as a function of its value
    (:func:`_continuous_on`), as beside a bend: ``tfun([-1, 0, 1], [0, 0,
    2], X)/X`` takes the table's slope at 0, which is 0 below it and 2
    above."""
    node = s.node
    inside = {id(e[5]) for e in _ops_reached(node, s.owner, model, reached)}
    for x, value in _knot_values(s, model):
        gx = _knot_surface(g, x)
        comps = _components(gx, model) if gx else []
        if not comps:
            continue  # a knot of parameters alone, crossed only between runs
        if _infinite_on(tree, owner, inside, gx, poly, model, reached):
            return False
        plain = [{id(node): value}, {id(node): value}]
        if not _continuous_on(tree, owner, s, plain, comps, model, reached):
            return False
    return True


def _conditions_held(kinds: list[str], sites, poly, g_of, model: _Model, switched: dict) -> None:
    """Make a jump of each bend that a jump's residual holds, unless that
    residual is shown not 0 on the bend's surface with either side of the
    bend put in. A bend is held on its side for a while past its surface
    (contract G5), and a jump whose residual reads it would change side, or
    not, by the side held: ``if(max(X - c, 0) > 0, 1, 0)`` is 0 below c and
    1 above, and with the max held at 0 past c it stays 0. A residual not 0
    there keeps its sign near the surface, with either side, where it is
    continuous (:func:`_readers_held`). A jump whose surfaces are integers
    or a table's knots may meet one at the bend's surface (``ceil(max(0, X -
    c))`` at X = c), which is not read: each bend such a residual holds is a
    jump. A bend made a jump here may be held by another's residual, so
    this is read again until nothing changes."""
    nodes: dict[int, list[int]] = {}
    for k, s in enumerate(sites):
        nodes.setdefault(id(_switched_node(s)), []).append(k)
    held = _nodes_reached([(None, None, s.residual) for s in sites], frozenset(nodes), model)
    read: set[tuple[int, int]] = set()
    changed = True
    while changed:
        changed = False
        for j, s in enumerate(sites):
            if kinds[j] != "jump":
                continue
            for k in sorted({k for nid in held[j] for k in nodes[nid]}):
                if kinds[k] != "bend" or (j, k) in read:
                    continue
                read.add((j, k))
                if not _condition_held(s, sites[k], g_of(k), poly, model, switched):
                    kinds[k] = "jump"
                    changed = True


def _condition_held(s: _Site, b: _Site, g: _Poly, poly, model: _Model, switched: dict) -> bool:
    """Whether the residual of ``s``, a jump, is shown not 0 on the surface
    ``g = 0`` of the bend ``b`` it holds, with either side of ``b`` put in."""
    if s.surfaces != "zero":
        return False
    if b.construct == "table":
        # A linear table is worth the same from either side of each knot.
        node = b.node
        for x, value in _knot_values(b, model):
            gx = _knot_surface(g, x)
            comps = _components(gx, model) if gx else []
            if not comps:
                continue
            m = {**switched, id(node): value}
            try:
                q = model.poly(s.residual, m)
                if not all(_nonzero_on(q, c, model, 0) for c in comps):
                    return False
            finally:
                model.forget([m])
        return True
    comps = _components(g, model) if g else []
    if not comps:
        return True  # the bend changes side only between runs
    values = _side_values(b)
    if values is None:
        return False
    node = _switched_node(b)
    maps = [{**switched, id(node): poly(v)} for v in values]
    try:
        for m in maps:
            q = model.poly(s.residual, m)
            if not all(_nonzero_on(q, c, model, 0) for c in comps):
                return False
        return True
    finally:
        model.forget(maps)


def _reader_held(
    tree, owner, s, g, comps, maps, plain, inside, sites, poly, model: _Model, reached
) -> bool:
    """Whether ``tree``, which holds a bend's switched node, is shown not to
    jump where the bend changes side. It must not be shown infinite on the
    surface; the difference of its values with the node on either side
    must be 0 at the residual's poles and edges; and on the surface either
    that difference is shown 0, or the tree is shown continuous there as a
    function of the node's value (:func:`_continuous_on`). A bend's sides
    meet on its surface: an ``if``'s as its kind shows, and a kink's as its
    residual is their difference."""
    if not g:
        return True
    if _infinite_on(tree, owner, inside, g, poly, model, reached):
        return False
    if [*plain[0].values()] == [*plain[1].values()]:
        return True  # the node is worth the same on either side
    p = _poly_add(model.poly(tree, maps[0]), model.poly(tree, maps[1]), -1.0)
    if not p:
        return True
    if not (
        _poles_held(p, g, model)
        and _edges_held(p, s, poly, model, reached, edges=s.construct != "abs")
    ):
        return False
    # A residual with no component is one term of parameters and numbers:
    # its switch changes side only between runs.
    if not comps:
        return True
    if _vanishes_on(p, g, model, "all") and _switches_finite(p, comps, sites, poly, model):
        return True
    return _continuous_on(tree, owner, s, plain, comps, model, reached)


def _continuous_on(tree, owner, s, plain, comps, model: _Model, reached) -> bool:
    """Whether ``tree`` is shown continuous on a surface as a function of a
    switched node's value, the node on either side of it put in (``plain``)
    and the sides shown to meet there. The node's value is read as a factor
    of its own, ``v``, the same from either side on the surface and finite
    there where one side is. Each term that holds ``v`` must be shown finite
    there, and each operation not finite where its argument is 0 (a
    division, a log) whose argument holds ``v`` must have that argument
    shown not 0 there: ``X/X`` is read as 1, but is not a number at X = 0.
    A quantity that holds ``v`` is shown not 0 where it is with one side put
    in, as the sides are equal there: ``log(max(c, X))`` is ``log(c)`` on
    ``X = c``. Reading ``v`` as itself, never as either side, keeps what a
    side would fold away: ``max(0, X - c)/(exp(X - c) - 1)`` is 0 below c
    and 1 above, though its lower side reads as 0. One finite at 0, as
    ``sqrt``, at most stops being a number past it, which a run names and a
    switch outside it reads as an edge. An ``atan2`` that holds the node
    jumps across its cut."""
    nid = next(iter(plain[0]))
    sides = [m[nid] for m in plain]
    if not all(any(_finite_on(q, c, model, 0) for q in sides) for c in comps):
        return False
    v = ("v", id(s))
    twins = _twins(_switched_node(s), tree, model)
    as_v = dict.fromkeys(twins, v)
    side_maps = [dict.fromkeys(twins, q) for q in sides]
    model.deferred = (v, side_maps, [{} for _ in side_maps])
    try:
        r = model.poly(tree, as_v)
        part = {m: c for m, c in r.items() if any(v in model.support(f) for f, _ in m)}
        if not all(_finite_on(part, c, model, 0) for c in comps):
            return False
        for op, w, _, on, *_ in _ops_reached(tree, owner, model, reached):
            if not on and op != "atan2":
                continue
            wv = model.poly(w, as_v)
            if _frozen(wv) == _frozen(model.poly(w)):
                continue  # it does not hold the node
            if op == "atan2":
                return False  # it jumps across its cut
            if not all(_nonzero_on(wv, c, model, 0) for c in comps):
                return False
        return True
    finally:
        model.deferred = None
        model.forget([as_v, *side_maps])


def _twins(node: Node, tree: Node, model: _Model) -> list[int]:
    """The ids of ``node`` and of each copy of it in ``tree`` and in the
    functions and derived parameters ``tree`` reads: the same expression,
    so the same value wherever the model is, which changes side where the
    node does. ``max(0, X - c)^2/(k^2 + max(0, X - c)^2)`` reads one value
    twice. Every name is the model's, bound the same everywhere: no loader
    writes a function that takes arguments."""
    out = {id(node)}
    key = node._key()
    names: set[str] = set()
    stack = [tree]
    while stack:
        n = stack.pop()
        if n is not node and type(n) is type(node) and n._key() == key and n == node:
            out.add(id(n))
            continue
        if _is_name(n) and n.name not in names and model.has_body(n.name):
            names.add(n.name)
            body = model.body(n.name)
            if body is not None:
                stack.append(body)
        stack.extend(n.children)
    return sorted(out)


def _infinite_on(
    tree: Node, owner: str, inside: set[int], g: _Poly, poly, model: _Model, reached: dict
) -> bool:
    """Whether ``tree`` is shown infinite, or 0/0, on part of the surface
    ``g = 0`` by an operation that is not one of ``inside``'s: its argument
    0 there, its value reaching the tree's (and, for a division whose 0/0
    alone reaches it, its numerator 0 there too)."""
    for _, w, _, on, _, node in _ops_reached(tree, owner, model, reached):
        if not on or id(node) in inside:
            continue
        if not _vanishes_on(poly(w), g, model, "any"):
            continue
        if on == _ON_AS_NAN:
            if not (isinstance(node, Arith) and node.op == "/"):
                continue
            if not _vanishes_on(poly(node.left), g, model, "all"):
                continue
        return True
    return False


def _switched_node(s: _Site) -> Node:
    """The node whose value a site switches: the ``if`` a comparison decides,
    or the kink."""
    return s.deciding_if if s.deciding_if is not None else s.node


def _side_values(s: _Site) -> tuple[Node, Node] | None:
    """What a bend's switched node is worth on either side of its surface,
    near it: an ``if``'s branches; a kink's sides; an ``iclamp``'s value and
    the bound it passes. A ``max`` or ``min`` of more than two is worth one
    of the two its part compares, or what follows them, which does not
    change across the surface. A clamp whose bounds cross is worth its
    lower bound on both sides of the upper one, a value no reader can jump
    at."""
    if s.deciding_if is not None:
        return s.deciding_if.then, s.deciding_if.otherwise
    if s.construct in ("abs", "clamp", "max", "min"):
        return s.sides
    node = s.node
    if s.construct == "iclamp" and s.part < 2 and isinstance(node, Func):
        lo, v, hi = node.args
        return (v, lo) if s.part == 0 else (v, hi)
    return None


def _switches_finite(p: _Poly, comps, sites, poly, model: _Model) -> bool:
    """Whether every switched node ``p`` holds, in it or in a subtree it keeps
    whole, is shown finite on each component: each branch of an ``if``, each
    argument of a kink. ``max(0, X - c)*if(Y > d, 1/(X - c), 0)`` is 0 below
    c and 1 above it, where Y > d."""
    seen: set[tuple] = set()
    stack = [f for m in p for f, _ in m]
    while stack:
        f = stack.pop()
        if f in seen:
            continue
        seen.add(f)
        if f[0] == "k":
            node = _switched_node(sites[f[1]])
            values = (node.then, node.otherwise) if isinstance(node, If) else node.children
            for v in values:
                q = poly(v)
                if not all(_finite_on(q, c, model, 0) for c in comps):
                    return False
        elif f[0] == "p":
            stack.extend(h for m in _base(f) for h, _ in m)
        elif f[0] == "a":
            stack.extend(h for q in model.atom_info(f)[1] for m in q for h, _ in m)
    return True


def _nodes_reached(exprs, wanted: frozenset[int], model: _Model) -> list[frozenset[int]]:
    """For each expression, the ids in ``wanted`` of the nodes it holds, in
    it or in the functions and derived parameters it reads: each body read
    once, without recursing. In a cycle of functions, a name reached from
    inside its own body adds nothing."""
    direct: dict[str, tuple[frozenset[int], frozenset[str]]] = {}

    def scan(tree: Node) -> tuple[frozenset[int], frozenset[str]]:
        here, names = set(), set()
        for n in _walk(tree):
            if id(n) in wanted:
                here.add(id(n))
            if _is_name(n) and model.has_body(n.name):
                names.add(n.name)
        return frozenset(here), frozenset(names)

    def body_scan(name: str) -> tuple[frozenset[int], frozenset[str]]:
        if name not in direct:
            body = model.body(name)
            direct[name] = scan(body) if body is not None else (frozenset(), frozenset())
        return direct[name]

    closure: dict[str, frozenset[int]] = {}
    opened: set[str] = set()

    def of_name(name: str) -> frozenset[int]:
        stack = [(name, False)]
        while stack:
            nm, done = stack.pop()
            if nm in closure:
                continue
            here, names = body_scan(nm)
            if done:
                out = set(here)
                for m in names:
                    out |= closure.get(m, frozenset())
                closure[nm] = frozenset(out)
                continue
            if nm in opened:
                continue  # a cycle
            opened.add(nm)
            stack.append((nm, True))
            stack.extend((m, False) for m in sorted(names) if m not in closure)
        return closure.get(name, frozenset())

    out = []
    for _, _, tree in exprs:
        here, names = scan(tree)
        held = set(here)
        for m in names:
            held |= of_name(m)
        out.append(frozenset(held))
    return out


def _shown_positive(q: _Poly, model: _Model) -> bool:
    """Whether ``q`` is shown above 0: a sum of positive numbers times
    factors above 0 (see :meth:`_Model.positive`), even powers, or factors
    never below 0 (:data:`_NOT_NEGATIVE`), one term at least of factors above
    0 alone (``1 + Y^2`` and ``1 + abs(Y)``; ``Y^2`` may be 0)."""

    def even(e: float) -> bool:
        return float(e).is_integer() and int(e) % 2 == 0

    def above(m) -> bool:
        return all(model.positive(f) for f, _ in m)

    def not_negative(f: tuple) -> bool:
        if f[0] != "a":
            return False
        node, _ = model.atom_info(f)
        return isinstance(node, Func) and node.name in _NOT_NEGATIVE

    return (
        bool(q)
        and all(
            c > 0 and all(model.positive(f) or even(e) or not_negative(f) for f, e in m)
            for m, c in q.items()
        )
        and any(above(m) for m in q)
    )


def _edges_held(
    p: _Poly, s: _Site, poly, model: _Model, reached: dict, edges: bool = True
) -> bool:
    """Whether ``p``, the difference of an ``if``'s branches (or of a kink's
    sides), is shown 0 where the residual stops being a number: below 0 for a
    root's, a fractional power's or a log's argument (``sqrt(X - k)`` below
    k), past 1 or -1 for ``acos``'s and ``asin``'s. There the comparison is
    false, so the ``if`` may change branch as across a pole. An argument
    shown not 0 anywhere keeps one sign: a number everywhere, or nowhere.
    ``atan2`` jumps across its cut, which no switch of the table holds, so a
    residual that reads one gives a jump; with ``edges`` false, only that is
    read."""
    if not p:
        return True
    for op, w, past, _, _, _ in _ops_reached(s.residual, s.owner, model, reached):
        if op == "atan2":
            return False
        if not past or not edges:
            continue
        edge = poly(w)
        # An argument of parameters alone is not a number in a whole run, or
        # in none: no run crosses its edge.
        if (
            not edge
            or all(model.is_constant(f) for m in edge for f, _ in m)
            or _nonzero_on(edge, _EVERYWHERE, model, 0)
        ):
            continue
        parts = _find_components(edge, model)
        if not parts or not all(_zero_on(p, c, model, True) for c in parts):
            return False
    return True


def _marks(
    sites, exprs, factor_node, kink_sites, if_sites, poly, g_of, model, crossable, reached
) -> tuple[list[Mark], dict[tuple[int, int], QuietParts]]:
    """Contract D8's marks, and the sides whose marks on the surface are all in
    parts of the branch that go to 0 there or stay bounded
    (:func:`bngsim._surface_limits.quiet_parts`). A branch is marked not finite past its surface
    where, held past it, it feeds a restricted operation an argument that is 0
    on the surface, read loosely (see :func:`_vanishes_on`): past it, the
    argument may be below 0. Where it is not (``sqrt(c - X)`` past ``X > c``),
    the mark costs only a check. A branch is marked not finite on its surface
    where the operation is not finite at 0, its value reaches the branch's (in
    a kink's case, the expression's: ``k/(1 + c/X)`` is 0 at X = 0), and the
    argument is shown 0 on some part of the surface. A division's 0/0 reaches
    further than its infinite value (``exp(-x/abs(x)*x^2)`` is NaN at x = 0),
    so a division whose numerator is shown 0 on every part of the surface is
    marked where its NaN reaches.

    A comparison is read here where it holds on the side g > 0 (``>``,
    ``>=``, and ``<``, ``<=`` turned round): an equality has no side past its
    surface, and a value read as a truth value none whose branch it picks."""
    marks: list[Mark] = []
    seen: set[tuple] = set()
    surfaces: dict[int, tuple | None] = {}

    def mark(k: int, side: int, op: str, owner: str, node: Node, past: bool, on: bool) -> bool:
        if k not in crossable or not (past or on):
            return False
        text = to_exprtk(node)
        for flag, on_surface in ((past, False), (on, True)):
            key = (k, side, op, owner, text, on_surface)
            if flag and key not in seen:
                seen.add(key)
                marks.append(Mark(k, side, op, owner, text, on_surface))
        return on

    def check(
        k: int,
        side: int,
        op: str,
        owner: str,
        node: Node,
        w: _Poly,
        past,
        on,
        num=None,
        with_switched: bool = False,
    ) -> bool:
        """Mark one operation, and whether it was marked on the surface."""
        # An argument 0 everywhere on this side has no surface of its own.
        if not w:
            return False
        g = poly(sites[k].residual, True) if with_switched else g_of(k)
        past = past and _vanishes_on(w, g, model, "loose")
        # A division that reaches the branch only as a 0/0 needs its
        # numerator 0 on every part of the surface, and so on the part its
        # divisor is 0 on.
        as_nan = on == _ON_AS_NAN
        on = bool(on) and _vanishes_on(w, g, model, "any")
        if on and as_nan:
            on = num is not None and _vanishes_on(num, g, model, "all")
        return mark(k, side, op, owner, node, past, on)

    def numerator(node: Node, on, with_switched: bool) -> _Poly | None:
        """A division's numerator, where its mark on the surface rests on a
        0/0; ``None`` where it holds a switched node, whose side is not put
        in."""
        if on != _ON_AS_NAN or not (isinstance(node, Arith) and node.op == "/"):
            return None
        p = poly(node.left, with_switched)
        if any(h[0] == "k" for m in p for h, _ in m):
            return None
        return p

    def surface(k: int) -> tuple | None:
        """A site's surface, and its orientation: the residual's sign and
        parameters, up to which two residuals of one surface agree."""
        if k not in surfaces:
            g = g_of(k)
            if not g:
                surfaces[k] = None
            else:
                c0, mc, _ = _normal_form(g, model.constant)
                surfaces[k] = (_poly_key(g, model.constant), c0 > 0, mc)
        return surfaces[k]

    def if_sides(nid: int) -> list[tuple[int, int, Node]]:
        """``(site, side, branch)`` for the comparisons an ``if`` reads: its
        ``then`` holds on the side its comparison holds (or fails, by
        polarity)."""
        out: list[tuple[int, int, Node]] = []
        for k in if_sites.get(nid, ()):
            s = sites[k]
            if s.holds not in (">", ">="):
                continue
            node = s.deciding_if
            for branch, taken in ((node.then, True), (node.otherwise, False)):
                if s.polarity == 0:
                    out.extend((k, side, branch) for side in (0, 1))
                else:
                    out.append((k, 0 if taken == (s.polarity > 0) else 1, branch))
        return out

    def options(nid: int) -> list[tuple[int, int, Node]]:
        """``(site, side, value)`` for a switched node: what it is worth on
        either side of each surface it switches on."""
        out = [
            (k, side, sites[k].sides[side])
            for k in kink_sites.get(nid, ())
            if sites[k].sides is not None
            for side in (0, 1)
        ]
        out.extend(if_sides(nid))
        return out

    def on_same_side(k: int, side: int, k2: int) -> list[int]:
        """The sides of ``k2`` that are ``k``'s ``side``, where ``k2`` switches
        on ``k``'s surface: both where the parameters that scale the two
        residuals differ, and so may differ in sign."""
        a, b = surface(k), surface(k2)
        if a is None or b is None or a[0] != b[0]:
            return []
        if a[2] != b[2]:
            return [0, 1]
        return [side if a[1] == b[1] else 1 - side]

    def put_sides(wp: _Poly, f: tuple, k: int, side: int, value: Node) -> list[_Poly]:
        """``wp`` with the switched node ``f`` put back as ``value``, its value
        on ``k``'s ``side``; and with every other switched node in ``wp`` on
        the same surface put back as its value on that side."""
        first = _substitute(wp, f, poly(value, True), model.constant)
        if first is None:
            return []
        out = [first]
        for f2 in sorted({h for m in wp for h, _ in m if h[0] == "k" and h != f}):
            values = [
                v
                for k2, side2, v in options(factor_node[f2])
                if side2 in on_same_side(k, side, k2)
            ]
            if not values:
                continue
            nxt = [
                q
                for p in out
                for v in values
                if (q := _substitute(p, f2, poly(v, True), model.constant)) is not None
            ]
            if len(nxt) > _MAX_SIDE_CHOICES:
                break
            out = nxt
        return out

    # (a) A restricted operation whose argument holds a switched node: put the
    # node's value on each side in its place (and that of every other node
    # switched on the same surface), and mark the side whose argument is then
    # 0 on the surface.
    folds = reached.setdefault("folds", {})
    loud: set[tuple[int, int]] = set()  # the sides marked in no quiet part
    for _, owner, tree in exprs:
        reaching: tuple[set[int], set[int]] | None = None
        for n in _walk(tree):
            for op, w, past, at_zero in _restricted_args(n, folds):
                on: bool | str = False
                if at_zero:
                    if reaching is None:
                        reaching = (
                            _reaching(tree, _keeps_infinite, folds),
                            _reaching(tree, _passes_nan, folds),
                        )
                    if id(n) in reaching[0]:
                        on = True
                    elif op == "/" and id(n) in reaching[1]:
                        on = _ON_AS_NAN
                if not (past or on):
                    continue
                wp = poly(w, True)
                num = numerator(n, on, True)
                for f in sorted({h for m in wp for h, _ in m if h[0] == "k"}):
                    for k, side, value in options(factor_node[f]):
                        if surface(k) is None:
                            continue
                        for sub in put_sides(wp, f, k, side, value):
                            if check(
                                k, side, op, owner, n, sub, past, on, num, with_switched=True
                            ):
                                loud.add((k, side))

    # (b) An `if`'s branch that holds a restricted operation, in it or in a
    # function it reads, whose argument is 0 on a surface of the `if`'s
    # condition. An argument free of what the condition reads is not.
    quiet: dict[tuple[int, int], QuietParts] = {}
    for nid in if_sites:
        for k, side, branch in if_sides(nid):
            g = g_of(k)
            if not g:
                continue
            support = model.poly_support(g)
            hit: set[tuple[str, int]] = set()
            for op, w, past, on, owner, node in _ops_reached(
                branch, sites[k].owner, model, reached
            ):
                if not (past or on):
                    continue
                wq = poly(w)
                if _meets(model.poly_support(wq), support) and check(
                    k, side, op, owner, node, wq, past, on, numerator(node, on, False)
                ):
                    hit.add((owner, id(node)))
            if not hit or (k, side) in loud:
                continue
            parts = None
            if sites[k].polarity != 0:
                parts = _quiet_parts(branch, sites[k].owner, hit, g, side, model, reached)
            if parts is None:
                loud.add((k, side))
                quiet.pop((k, side), None)
            else:
                quiet[(k, side)] = parts
    # The operations come from sets, so the order is fixed here.
    marks.sort(key=lambda m: (m.switch, m.side, m.op, m.owner, m.text, m.on_surface))
    return marks, quiet


def _quiet_parts(
    branch: Node, owner: str, hit: set, g: _Poly, side: int, model: _Model, reached: dict
) -> QuietParts | None:
    """The quiet parts of an ``if``'s branch that hold the operations ``hit``,
    by owner and node id, each marked on the surface ``g = 0`` of the branch's
    ``side`` (:func:`bngsim._surface_limits.quiet_parts`)."""
    near = Nearing(g if side == 0 else _poly_scale(g, -1.0), model)
    if not near.leaves:
        return None
    by_node = reached["nodes"]

    def marked(n: Node, own: str) -> bool | None:
        if not any((e[4], id(e[5])) in hit for e in by_node[id(n)][1]):
            return None
        return (own, id(n)) in hit

    def body(n: Node) -> tuple[Node, str] | None:
        if not (_is_name(n) and model.has_body(n.name)):
            return None
        tree = model.body(n.name)
        return None if tree is None else (tree, n.name)

    return quiet_parts(branch, owner, marked, body, near)


def _ops_reached(root: Node, owner: str, model: _Model, memo: dict) -> frozenset:
    """The restricted operations in ``root`` and in the functions and derived
    parameters it reads, as ``(op, w, past, on, owner, node)``: each node and
    each function read once over a model, into ``memo`` (by node id, with the
    node, and by name), without recursing. In a cycle of functions, a name
    reached from inside its own body adds nothing.

    ``on`` is true only where the operation's value, not finite at ``w = 0``,
    reaches ``root``'s (see :func:`_keeps_infinite`). It is
    :data:`_ON_AS_NAN` for a division whose infinite value does not reach
    ``root``'s but whose 0/0 would (see :func:`_passes_nan`): the mark then
    needs its numerator 0 on the surface too. Each ``atan2`` reached
    is listed too, as ``("atan2", node, False, False, owner, node)``: its value
    jumps across its cut, where no switch is."""
    by_node = memo.setdefault("nodes", {})
    by_name = memo.setdefault("names", {})
    folds = memo.setdefault("folds", {})
    stack: list[tuple[Node, str, int]] = [(root, owner, _ENTER)]
    while stack:
        n, own, state = stack.pop()
        if state == _ENTER:
            hit = by_node.get(id(n))
            if hit is not None and hit[0] is n:
                continue
            if _is_name(n) and n.name not in by_name and model.has_body(n.name):
                body = model.body(n.name)
                if body is not None:
                    by_name[n.name] = frozenset()  # open
                    stack.append((n, own, _BODY))
                    stack.append((body, n.name, _ENTER))
                    continue
            stack.append((n, own, _CHILDREN))
            stack.extend((c, own, _ENTER) for c in n.children)
            continue
        if state == _BODY:
            assert _is_name(n)
            by_name[n.name] = by_node[id(model.body(n.name))][1]
        found: set = set()
        for i, c in enumerate(n.children):
            if _keeps_infinite(n, i, folds):
                found |= by_node[id(c)][1]
                continue
            nan = _passes_nan(n, i, folds)
            for e in by_node[id(c)][1]:
                if nan and e[3] and e[0] == "/":
                    found.add(e[:3] + (_ON_AS_NAN,) + e[4:])
                elif e[2] or e[0] == "atan2":
                    found.add(e[:3] + (False,) + e[4:])
        if _is_name(n):
            found |= by_name.get(n.name, frozenset())
        found |= {(op, w, past, on, own, n) for op, w, past, on in _restricted_args(n, folds)}
        if isinstance(n, Func) and n.name == "atan2":
            found.add(("atan2", n, False, False, own, n))
        by_node[id(n)] = (n, frozenset(found))
    return by_node[id(root)][1]


# Built-ins whose value is not a number where an argument is infinite: an
# argument's infinite value keeps theirs from being one (``exp(-1/X)`` is 0
# at X = 0, ``atan(1/X)`` is a number).
_KEEPS_INFINITE = frozenset(
    (
        "abs", "acos", "asin", "asinh", "avg", "cos", "cosh", "hypot", "ln", "log",
        "log10", "log1p", "log2", "mul", "sin", "sinh", "sqrt", "sum", "tan",
    )
)  # fmt: skip


def _keeps_infinite(n: Node, i: int, folds: dict) -> bool:
    """Whether an infinite value of ``n``'s ``i``-th child makes ``n``'s value
    one that is not a number or not finite, for every value of the others: a
    term of a sum, a factor of a product, a numerator, a power's base to a
    positive power, and the arguments of :data:`_KEEPS_INFINITE`. A divisor's
    does not (``k/(1 + c/X)`` is 0 at X = 0), nor does an ``if``'s branch,
    which its own condition may not take, nor anything below a node ExprTk
    reads as a number (``log(X)*0``, see :func:`_folded`)."""
    if _folded(n, folds) is not None:
        return False
    if isinstance(n, Neg):
        return True
    if isinstance(n, Arith):
        if n.op in ("+", "-", "*"):
            return True
        if n.op in ("/", "%"):
            return i == 0
        if n.op == "^":
            e = _number(n.right)
            return i == 0 and e is not None and e > 0
        return False
    if isinstance(n, Func):
        if n.name == "pow" and len(n.args) == 2:
            e = _number(n.args[1])
            return i == 0 and e is not None and e > 0
        return n.name in _KEEPS_INFINITE
    return False


# A division's 0/0 is not a number, and a NaN passes on through more than an
# infinite value does: ``exp(-x/abs(x)*x^2)`` is NaN at x = 0. Built-ins of
# one argument give NaN for NaN; ``sgn``, a choice (``min``, ``max``,
# ``clamp``), a comparison and an ``if``'s branch need not.
_PASSES_NAN = _KEEPS_INFINITE | frozenset(
    ("acosh", "atan", "atanh", "erf", "erfc", "exp", "expm1", "tanh")
)

# ``Mark``'s ``on`` in :func:`_ops_reached` for a division that reaches the
# branch's value only as a 0/0.
_ON_AS_NAN = "nan"


def _passes_nan(n: Node, i: int, folds: dict) -> bool:
    """Whether a NaN as ``n``'s ``i``-th child makes ``n``'s value one that is
    not a finite number, for every value of the others: where an infinite one
    keeps it from being a number (:func:`_keeps_infinite`), and a divisor,
    the base of a power to a number not 0, and the argument of
    :data:`_PASSES_NAN`; never below a node ExprTk reads as a number."""
    if _folded(n, folds) is not None:
        return False
    if _keeps_infinite(n, i, folds):
        return True
    if isinstance(n, Arith):
        if n.op in ("/", "%"):
            return True
        if n.op == "^":
            e = _number(n.right)
            return i == 0 and e is not None and e != 0
        return False
    if isinstance(n, Func):
        if n.name == "pow" and len(n.args) == 2:
            e = _number(n.args[1])
            return i == 0 and e is not None and e != 0
        return n.name in _PASSES_NAN
    return False


def _reaching(tree: Node, passes, folds: dict) -> set[int]:
    """The ids of the nodes of ``tree`` whose infinite value keeps ``tree``'s
    from being a finite number (see :func:`_keeps_infinite`), or, with
    ``passes`` :func:`_passes_nan`, whose NaN makes ``tree``'s NaN."""
    out = {id(tree)}
    stack = [tree]
    while stack:
        n = stack.pop()
        for i, c in enumerate(n.children):
            if id(c) not in out and passes(n, i, folds):
                out.add(id(c))
                stack.append(c)
    return out
