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
  the surface, or a **bend**, where only its slope does. A kink is a bend. A
  comparison is a bend only where every expression it decides is continuous
  across its surface, read from the expression: an ``if`` whose two branches
  differ by a multiple of the residual, or by terms that each hold a positive
  power of it (see :func:`_vanishes_on`), for every value of the parameters.
  Otherwise it is a jump, the conservative reading: a bend read as a jump
  restarts the run where it need not, while a jump read as a bend would carry
  the sensitivities across it without the jump's correction (contract G5);
* what its condition ``reads``, functions followed to what they read: only
  parameters (``parameter``), time and parameters (``time``), a counter clock,
  alone or with time (``clock``, contract D7), or any other state (``state``);
* whether a branch is not finite past its own surface, or not finite on the
  surface itself (contract D8: ``not_finite_past``, ``not_finite_on_surface``,
  and the table's :class:`Mark` records, which say which operation it is);
* whether the condition, or anything feeding it, reads a delayed value
  (``delayed``), and whether a reaction's rate reads the switch (``in_rhs``).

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
second below 0) is no comparison or kink of the text, so neither is listed.

**Depth.** As in :mod:`bngsim._expr_tree`, nothing recurses on a tree or on
a chain of functions: the walks keep explicit stacks. The polynomial reading
of an expression stops at a size cap and keeps what lies past it as one
opaque factor, and reads each node once, so a nest of ``if`` s is read in time
linear in its size.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TypeGuard

from bngsim._expr_tree import (
    AlgebraicEquation,
    Arith,
    Call,
    Compare,
    Const,
    Delay,
    ExpressionSyntaxError,
    Func,
    If,
    Logic,
    Neg,
    Node,
    Num,
    Sym,
    TableFunction,
    Time,
    parse,
    to_exprtk,
)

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
# The prefix of the names the engine reads its rateOf buffer by: state.
_RATE_OF_PREFIX = "rate_of__"

# How far the polynomial reading of an expression goes before it keeps what is
# left as one opaque factor: terms in one polynomial, and the power a sum is
# expanded to.
_MAX_TERMS = 64
_MAX_EXPANDED_POWER = 4


# ─── The model as the pass reads it ───────────────────────────────────────────


@dataclass(frozen=True)
class Reaction:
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
    its interpolation (``linear`` or ``step``), and its knots."""

    name: str
    index: str | None
    method: str
    xs: tuple[float, ...]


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
        data = core.codegen_data()
        params = data["parameters"]
        param_names = [p["name"] for p in params]
        function_names = [f["name"] for f in data["functions"]]
        observable_names = [o["name"] for o in data["observables"]]

        def rate_names(r: dict) -> tuple[str, ...]:
            if r["type"] == "functional":
                return (r["function_name"],)
            return tuple(
                param_names[i] for i in r["rate_param_indices"] if 0 <= i < len(param_names)
            )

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
        return cls(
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
                )
                for t in core.table_function_tables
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
    side that holds where g > 0, or 1), held past its surface, feeds ``op``
    (``sqrt``, ``^``, ``log``, ``/``, ...) an argument that vanishes on the
    surface. With ``on_surface`` False, the argument changes sign there and the
    operation is not finite past it; with ``on_surface`` True, the operation is
    not finite where its argument is 0, on the surface itself. ``owner`` is the
    expression the operation is in, and ``text`` the operation."""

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
    expression reads that the model does not declare, read as state."""

    switches: tuple[Switch, ...]
    clocks: tuple[Clock, ...]
    marks: tuple[Mark, ...]
    unresolved: frozenset[str]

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


def _mono_mul(a: _Monomial, b: _Monomial, sign: float = 1.0) -> _Monomial:
    out = dict(a)
    for f, e in b:
        e2 = out.get(f, 0.0) + sign * e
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
    return {_mono_mul(k, m): v * c for k, v in a.items()} if c != 0 else {}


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


def _poly_key(p: _Poly, constant: frozenset[str]) -> tuple:
    """A key for ``p`` up to a factor of a number and parameters: the same
    for ``x - c`` and ``2*c - 2*x``, or ``w*x - c`` and ``x - c/w``.
    Coefficients are kept to 12 digits."""
    if not p:
        return ()
    _, _, q = _normal_form(p, constant)
    return tuple(sorted((m, float(f"{c:.12g}")) for m, c in q.items()))


def _divide(p: _Poly, g: _Poly, constant: frozenset[str]) -> tuple[float, _Monomial] | None:
    """``(c, m)`` with ``p == c * m * g``, ``m`` a monomial finite on the
    surface: it holds no factor to a negative power that is not a parameter,
    or that is ``g``'s, where ``g`` is one term."""
    if not p or not g or len(p) != len(g):
        return None
    own = {f for m in g for f, _ in m} if len(g) == 1 else set()
    mp, cp = min(p.items())
    for mg, cg in g.items():
        m = _mono_mul(mp, mg, -1.0)
        if any(e < 0 and (f in own or not _is_constant(f, constant)) for f, e in m):
            continue
        c = cp / cg
        q = _poly_scale(g, c, m)
        if len(q) == len(p) and all(
            k in q and math.isclose(q[k], v, rel_tol=1e-9, abs_tol=0.0) for k, v in p.items()
        ):
            return c, m
    return None


def _power(base: _Poly, e: float, constant: frozenset[str]) -> _Poly | None:
    """``base ** e`` as a polynomial, where it is one: a single term to any
    power (its number positive, or the power whole), a sum to a whole power up
    to the cap, and otherwise a power of the sum kept as one factor."""
    whole = float(e).is_integer()
    if not base:
        return {} if e > 0 else None
    if len(base) == 1:
        ((m, c),) = base.items()
        if c < 0 and not whole:
            return None
        return {tuple((f, x * e) for f, x in m): c**e}
    if whole and 0 <= e <= _MAX_EXPANDED_POWER:
        out: _Poly = {(): 1.0}
        for _ in range(int(e)):
            nxt = _poly_mul(out, base)
            if nxt is None:
                return None
            out = nxt
        return out
    # base = c0 * mc * q, mc a product of parameters: the power of q is one
    # factor, keyed by q, with q's sign where the power is not whole.
    c0, mc, _ = _normal_form(base, constant)
    sign = 1 if whole or c0 > 0 else -1
    coefficient = c0**e if whole else abs(c0) ** e
    factor = (("p", _poly_key(base, constant), sign), e)
    return {tuple(sorted([*((f, x * e) for f, x in mc), factor])): coefficient}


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


def _surface_factors(g: _Poly, constant: frozenset[str]) -> frozenset:
    """The factors that are 0 on the surface ``g = 0``: the sum ``g`` as the
    base of a power; and for a ``g`` of one term, its one factor that is not
    a parameter, where it holds it to a positive power."""
    key = _poly_key(g, constant)
    out: set = {("p", key, 1), ("p", key, -1)}
    if len(g) == 1:
        ((m, _),) = g.items()
        free = [(f, e) for f, e in m if not _is_constant(f, constant)]
        if len(free) == 1 and free[0][1] > 0:
            out.add(free[0][0])
    return frozenset(out)


def _zero_where_solved(p: _Poly, g: _Poly, v: tuple) -> bool:
    """Whether ``p`` is 0 where ``g = a*w + b`` is, ``w`` a power ``v^u`` of
    the factor ``v`` and ``a`` and ``b`` free of it: put ``w = -b/a`` in
    ``p``, a polynomial in ``w`` (every power of ``v`` it holds a whole
    multiple of ``u``), and clear the denominators. Every other factor is
    read as free, so the answer holds whatever they stand for."""
    unit = next((e for m in g for f, e in m if f == v), 0.0)
    if unit == 0:
        return False

    def times_unit(e: float) -> int | None:
        k = round(e / unit)
        return k if k >= 0 and math.isclose(k * unit, e, rel_tol=1e-12, abs_tol=0.0) else None

    a: _Poly = {}
    b: _Poly = {}
    for m, c in g.items():
        d = dict(m)
        k = times_unit(d.pop(v, 0.0))
        if k == 1:
            a = _poly_add(a, {tuple(sorted(d.items())): c})
        elif k == 0:
            b = _poly_add(b, {m: c})
        else:
            return False
    if not a:
        return False
    parts: dict[int, _Poly] = {}
    for m, c in p.items():
        d = dict(m)
        k = times_unit(d.pop(v, 0.0))
        if k is None:
            return False
        parts[k] = _poly_add(parts.get(k, {}), {tuple(sorted(d.items())): c})
    degree = max(parts)
    if degree > _MAX_EXPANDED_POWER:
        return False
    minus_b = _poly_scale(b, -1.0)
    total: _Poly = {}
    for k, part in parts.items():
        term: _Poly | None = part
        for factor, times in ((minus_b, k), (a, degree - k)):
            for _ in range(times):
                term = _poly_mul(term, factor) if term is not None else None
        if term is None:
            return False
        total = _poly_add(total, term)
    return not total


def _vanishes_on(p: _Poly, g: _Poly, constant: frozenset[str]) -> bool:
    """Whether ``p`` is 0 wherever ``g`` is, for every value of the
    parameters. A term that holds a positive power of a factor that is 0 on
    the surface vanishes there; a negative power of one is refused; and the
    other terms must vanish where ``g = 0`` is solved for a power of a factor,
    not a parameter, that ``g`` holds (see :func:`_zero_where_solved`)."""
    if not p:
        return True
    if not g:
        return False
    zeros = _surface_factors(g, constant)
    rest: _Poly = {}
    for m, c in p.items():
        powers = [e for f, e in m if f in zeros]
        if any(e < 0 for e in powers):
            return False
        if not powers:
            rest[m] = c
    if not rest:
        return True
    candidates = {f for m in g for f, _ in m if not _is_constant(f, constant)}
    return any(_zero_where_solved(rest, g, v) for v in sorted(candidates))


def _substitute(p: _Poly, f: tuple, by: _Poly) -> _Poly | None:
    """``p`` with the factor ``f``, to the power 1 wherever it appears, put
    back as the polynomial ``by``."""
    out: _Poly = {}
    for m, c in p.items():
        d = dict(m)
        e = d.pop(f, 0.0)
        rest = tuple(sorted(d.items()))
        if e == 0:
            out = _poly_add(out, {rest: c})
            continue
        term = _poly_mul({rest: c}, by)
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
        self._memos: dict[int, tuple[Mapping[int, tuple], dict, dict]] = {}
        self._atoms: dict[tuple, int] = {}

    def forget_reads(self) -> None:
        self._reads.clear()
        self.unresolved.clear()

    def has_body(self, name: str) -> bool:
        return name in self.function_text or name in self.derived_text

    def body(self, name: str) -> Node | None:
        """The tree a function or derived parameter stands for, or ``None``
        (a name that is neither, or a text that does not parse)."""
        if name not in self._trees:
            text = self.function_text.get(name, self.derived_text.get(name))
            tree = None
            if text is not None:
                try:
                    tree = parse(text, symbols=self.symbols)
                except ExpressionSyntaxError:
                    tree = None
            self._trees[name] = tree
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
            if body is None:
                self._reads[n] = self._leaf(n)
                continue
            if not done:
                if n in open_:
                    # Reached again from below itself: a cycle.
                    self._reads[n] = _Reads(state=True, names=frozenset((n,)))
                    continue
                open_.add(n)
                stack.append((n, True))
                stack.extend((m, False) for m in self.names_in_body(n) if m not in self._reads)
                continue
            open_.discard(n)
            self._reads[n] = self._reads_tree(body, own=n)
        return self._reads[name]

    def _leaf(self, name: str) -> _Reads:
        if self.has_body(name):
            # A body that does not parse: read it as state, the safe reading.
            return _Reads(state=True, names=frozenset((name,)))
        if name in self.tables:
            index = self.tables[name].index
            return _Reads(time=True) if index is None else self.reads_name(index)
        if name in self.observables or name in self.species_index:
            clocks = self.clock_names.get(name)
            if clocks:
                return _Reads(clocks=clocks, names=frozenset((name,)))
            return _Reads(state=True, names=frozenset((name,)))
        if name in self.parameters:
            return _Reads(names=frozenset((name,)))
        if not name.startswith(_RATE_OF_PREFIX):
            self.unresolved.add(name)
        return _Reads(state=True, names=frozenset((name,)))

    def reads(self, tree: Node) -> _Reads:
        return self._reads_tree(tree)

    def _reads_tree(self, tree: Node, own: str | None = None) -> _Reads:
        out = _Reads()
        for n in _walk(tree):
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
                out.names |= {n.name}
            elif isinstance(n, (Sym, Call)):
                if n.name == own:
                    out.state = True  # a cycle
                else:
                    out.merge(self.reads_name(n.name))
        return out

    # ── Polynomials, functions followed ──

    def poly(self, tree: Node, switched: Mapping[int, tuple] | None = None) -> _Poly:
        """``tree`` as a polynomial. ``switched`` maps a switched node's id
        to its factor; each mapping, and no mapping, has its own memo, kept
        for as long as the model."""
        return _to_poly(self, tree, switched or _NO_SWITCHES)

    def memo(self, switched: Mapping[int, tuple]) -> tuple[dict, dict]:
        """The polynomials read with ``switched`` so far: by node id (with the
        node, which holds the id), and by function or derived parameter."""
        hit = self._memos.get(id(switched))
        if hit is None or hit[0] is not switched:
            hit = (switched, {}, {})
            self._memos[id(switched)] = hit
        return hit[1], hit[2]

    def atom(self, key: tuple) -> tuple:
        """The factor of a subtree that is no polynomial: one number for each
        key."""
        return ("a", self._atoms.setdefault(key, len(self._atoms)))


_NO_SWITCHES: Mapping[int, tuple] = MappingProxyType({})

# The states of a node on _to_poly's stack.
_ENTER, _CHILDREN, _BODY = 0, 1, 2


def _to_poly(model: _Model, tree: Node, switched: Mapping[int, tuple]) -> _Poly:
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
                p = {((switched[id(n)], 1.0),): 1.0}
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
    return tuple(sorted((m, float(f"{c:.12g}")) for m, c in p.items()))


def _atom(model: _Model, n: Node, kids: list[_Poly]) -> _Poly:
    """A subtree that is no polynomial, as one factor, keyed by what the node
    is and by its children's polynomials."""
    key = (type(n).__name__, repr(n._key()), tuple(_frozen(k) for k in kids))
    return {((model.atom(key), 1.0),): 1.0}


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
    if isinstance(n, Func) and n.name == "sqrt":
        p = _power(kids[0], 0.5, model.constant)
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
        # ExprTk's max(a, b) is a where a >= b, and min(a, b) a where a <= b.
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
        # v < lo ? lo : (v > hi ? hi : v)
        lo, v, hi = args
        add("clamp", ">=", _minus(v, lo), part=0)
        add("clamp", ">=", _minus(hi, v), part=1)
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


def _restricted_args(n: Node) -> list[tuple[str, Node, bool, bool]]:
    """``(op, w, past, on)`` for each argument form ``w`` of ``n`` past
    whose 0 (where it is negative) the operation is not finite (``past``), or
    at whose 0 it is not finite (``on``)."""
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
    elif isinstance(n, Arith) and n.op == "/":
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


# ─── Clocks and the right-hand side ──────────────────────────────────────────


def _recognize_clocks(model: _Model) -> None:
    """Contract D7's counter clocks, into ``model.clocks``, and the names
    that read only clocks, into ``model.clock_names``.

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
    for i in clocks:
        model.clock_names.setdefault(text.species[i], frozenset((i,)))
    # What a name reads may have changed.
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
        if s.construct == "abs" or (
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

    kinds = [_kind(s, g_of(k), poly, model) for k, s in enumerate(sites)]
    reads = [model.reads(s.residual) for s in sites]
    # A switch that reads only parameters has no crossing in a run, and no
    # branch of it is held past its surface.
    crossable = frozenset(k for k, r in enumerate(reads) if r.kind() != "parameter")
    marks = _marks(sites, exprs, factor_node, kink_sites, if_sites, poly, g_of, model, crossable)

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
                in_rhs=s.where in ("function", "parameter") and s.owner in rhs,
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
    )


def _kind(s: _Site, g: _Poly, poly, model: _Model) -> str:
    """A switch's kind, read from the expression: see the module's
    docstring."""
    if s.construct in _KINKS or (s.construct == "iclamp" and s.part < 2):
        return "bend"
    if s.construct == "table":
        if isinstance(s.node, TableFunction):
            step = s.node.method == "step"
        else:
            assert isinstance(s.node, Call)
            step = model.tables[s.node.name].method == "step"
        return "jump" if step else "bend"
    if s.deciding_if is None:
        return "jump"
    branches = _poly_add(poly(s.deciding_if.then), poly(s.deciding_if.otherwise), -1.0)
    return "bend" if _vanishes_on(branches, g, model.constant) else "jump"


def _marks(
    sites, exprs, factor_node, kink_sites, if_sites, poly, g_of, model, crossable
) -> list[Mark]:
    """Contract D8's marks: a branch that, held past its surface, feeds a
    restricted operation an argument that is a multiple of the surface's
    residual."""
    marks: list[Mark] = []
    seen: set[tuple] = set()
    reached: dict = {}

    def mark(k: int, side: int, op: str, owner: str, text: str, past: bool, on: bool) -> None:
        if k not in crossable:
            return
        for flag, on_surface in ((past, False), (on, True)):
            key = (k, side, op, owner, text, on_surface)
            if flag and key not in seen:
                seen.add(key)
                marks.append(Mark(k, side, op, owner, text, on_surface))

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

    # (a) A restricted operation whose argument holds a switched node: put
    # each of the node's sides in its place, and mark the side whose argument
    # is then a multiple of the residual.
    for _, owner, tree in exprs:
        for n in _walk(tree):
            for op, w, past, on in _restricted_args(n):
                wp = poly(w, True)
                factors = {f for m in wp for f, _ in m if f[0] == "k"}
                for f in factors:
                    if any(dict(m).get(f, 1.0) != 1.0 for m in wp):
                        continue
                    nid = factor_node[f]
                    options = [
                        (k, side, sites[k].sides[side])
                        for k in kink_sites.get(nid, ())
                        for side in (0, 1)
                    ]
                    options.extend(if_sides(nid))
                    for k, side, branch in options:
                        sub = _substitute(wp, f, poly(branch, True))
                        if sub is not None and _divide(sub, g_of(k), model.constant):
                            mark(k, side, op, owner, to_exprtk(n), past, on)

    # (b) An `if`'s branch that holds a restricted operation, in it or in a
    # function it reads, whose argument is a multiple of a residual of the
    # `if`'s condition.
    for nid in if_sites:
        for k, side, branch in if_sides(nid):
            for op, w, past, on, owner, text in _ops_reached(
                branch, sites[k].owner, model, reached
            ):
                if _divide(poly(w), g_of(k), model.constant):
                    mark(k, side, op, owner, text, past, on)
    return marks


def _ops_reached(root: Node, owner: str, model: _Model, memo: dict) -> frozenset:
    """The restricted operations in ``root`` and in the functions and derived
    parameters it reads, as ``(op, w, past, on, owner, text)``: each node and
    each function read once over a model, into ``memo`` (by node id, with the
    node, and by name), without recursing. In a cycle of functions, a name
    reached from inside its own body adds nothing."""
    by_node = memo.setdefault("nodes", {})
    by_name = memo.setdefault("names", {})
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
        for c in n.children:
            found |= by_node[id(c)][1]
        if _is_name(n):
            found |= by_name.get(n.name, frozenset())
        found |= {(op, w, past, on, own, to_exprtk(n)) for op, w, past, on in _restricted_args(n)}
        by_node[id(n)] = (n, frozenset(found))
    return by_node[id(root)][1]
