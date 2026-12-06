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
  every part of the surface, its other factors shown finite there, for every
  value of the parameters and of the species a run may hold or tie to what
  the surface reads (see :func:`_vanishes_on` and :func:`_held_factor`): a
  rate constant of 0 holds a species at its start, which may be any value,
  and a reaction that changes two species alone keeps a sum of them fixed.
  Either is a jump where
  an expression that holds it, read as the ``if`` it stands for, is not shown
  continuous across its surface (``abs(X - c)/(X - c)`` is -1 below c and 1
  above it, see :func:`_readers_held`). A linear table is a bend where its
  index cannot jump and each expression that holds it is shown continuous at
  each knot; a step table is a jump. Otherwise it is a jump, the conservative
  reading: a bend read as a jump restarts the run where it need not, while a
  jump read as a bend would carry the sensitivities across it without the
  jump's correction (contract G5);
* what its condition ``reads``, functions followed to what they read: only
  parameters (``parameter``), time and parameters (``time``), a counter clock,
  alone or with time (``clock``, contract D7), or any other state (``state``);
* whether a branch is not finite past its own surface, or not finite on the
  surface itself (contract D8: ``not_finite_past``, ``not_finite_on_surface``,
  and the table's :class:`Mark` records, which say which operation it is);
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
second below 0) is no comparison or kink of the text, so neither is listed.

**Depth.** As in :mod:`bngsim._expr_tree`, nothing recurses on a tree or on
a chain of functions: the walks keep explicit stacks. The polynomial reading
of an expression stops at a size cap and keeps what lies past it as one
opaque factor, and reads each node once, so the switches, their kinds and
readings take time linear in a nest's size. D8's marks pair each ``if`` with
each restricted operation in its branches, so a nest whose every ``if`` holds
one takes time that grows as the square of its depth: 5.6 s at a depth of 1,000.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Iterator, Mapping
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
    its interpolation (``linear`` or ``step``), its knots, and its values at
    them (``()`` where not given, which reads them as unknown)."""

    name: str
    index: str | None
    method: str
    xs: tuple[float, ...]
    ys: tuple[float, ...] = ()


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
                    ys=tuple(float(y) for y in t["ys"]),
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


def _snap(e: float) -> float:
    """An exponent with the rounding of its arithmetic taken off: within 1e-9
    of a whole number, that number (``0.1 + 0.2 - 0.3`` is 0, three thirds
    are 1); otherwise kept to 12 digits."""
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


def _sum_key(p: _Poly) -> tuple:
    """A key for a sum ``p`` up to a number: the same for ``x - c`` and
    ``2*c - 2*x``. No parameter is taken out, as :func:`_poly_key` takes
    one: ``(K + x - c)/K`` is no quantity where K is 0, though
    ``K + x - c`` is, and a power of the sum stands for the sum itself.
    Coefficients are kept to 12 digits."""
    if not p:
        return ()
    m0 = min(p)
    c0 = p[m0]
    return tuple(sorted((m, float(f"{c / c0:.12g}")) for m, c in p.items()))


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


def _power(base: _Poly, e: float) -> _Poly | None:
    """``base ** e`` as a polynomial, where it is one: a single term to any
    power (its number positive, or the power whole), a sum to a whole power up
    to the cap, and otherwise a power of the sum kept as one factor.

    A factor to an even power, raised to a power that is not whole, is no
    power of the factor where that would drop its sign: ``sqrt(X^2)`` is
    ``abs(X)``, not ``X``, so it is kept whole (``None``)."""
    whole = float(e).is_integer()
    if not base:
        return {} if e > 0 else None
    if e == 0:
        return {(): 1.0}
    if len(base) == 1:
        ((m, c),) = base.items()
        if not whole and (c < 0 or any(_is_even(x) and not _is_even(x * e) for _, x in m)):
            return None
        coefficient = _real_power(c, e)
        if coefficient is None:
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
    # base = c0 * q, c0 a number: the power of q is one factor, keyed by q,
    # with q's sign where the power is not whole.
    c0 = base[min(base)]
    sign = 1 if whole or c0 > 0 else -1
    coefficient = _real_power(c0 if whole else abs(c0), e)
    if coefficient is None:
        return None
    return {((("p", _sum_key(base), sign), e),): coefficient}


def _real_power(c: float, e: float) -> float | None:
    """``c ** e`` where it is a finite number: ``None`` past a double's range
    (``2^2000``, ``1/1e-320``), which is then no polynomial."""
    try:
        out = c**e
    except (OverflowError, ZeroDivisionError):
        return None
    return out if isinstance(out, float | int) and math.isfinite(out) else None


def _is_even(x: float) -> bool:
    return float(x).is_integer() and int(x) % 2 == 0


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
    be, it is read as one (:func:`_pole_args`)."""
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
# for one species are not, nor a clock and time) and no factor holds a step,
# a clamp or a choice, which may hold one value over a region. A quantity of
# parameters alone is read as finite, but it may be 0, and two may be equal:
# it is shown not 0 only as a number not 0, or a sum of positive terms
# (``exp(k)``). ``K + X`` at ``X = c`` is ``K + c``, not shown. So what is
# shown holds for every value of the parameters and of the start, and at
# every point of the surface but a set of measure zero (``Y^2 + K`` is 0 on
# ``X = c`` only where ``Y^2`` is ``-K``). Where a parameter of 0 makes such a
# quantity infinite (``1/K``), the run divides by 0 wherever it reads it.
#
# A residual can change sign through a pole too (``1 - c/X`` at ``X = 0``),
# which is a surface of its own: see :func:`_poles_held`.

# How deep a proof that a factor is finite, or not 0, may go before it is read
# as not shown.
_MAX_DEPTH = 32
# The most ways of putting sides in for the switched nodes on one surface.
_MAX_SIDE_CHOICES = 16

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
    memo, for as long as the model."""
    hit = model.components_memo.get(id(g))
    if hit is None or hit[0] is not g:
        hit = (g, _find_components(g, model))
        model.components_memo[id(g)] = hit
    return hit[1]


def _find_components(g: _Poly, model: _Model) -> list[_Component]:
    found: dict[tuple, tuple[_Poly, set, bool]] = {}
    top: frozenset = frozenset()
    if len(g) > 1:
        key = _sum_key(g)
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
            key = _sum_key(rest)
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
    unit = next((e for m in g for f, e in m if f == v), 0.0)
    if unit == 0:
        return None

    def times_unit(e: float) -> int | None:
        k = round(e / unit)
        return k if k >= 0 and math.isclose(k * unit, e, rel_tol=1e-9, abs_tol=0.0) else None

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
            return None
    if not a:
        return None
    constant = model.is_constant
    if not (
        all(constant(f) for m in a for f, _ in m)
        or (len(a) == 1 and all(constant(f) or e < 0 for m in a for f, e in m))
        or (len(b) == 1 and all(constant(f) for m in b for f, _ in m))
    ):
        return None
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
        return True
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
    measure zero: a quantity of parameters alone shown not 0 for every value
    of them (:func:`_params_nonzero`); a sum of positive terms of positive
    factors (``1 + exp(-t)``); or, the component solved for a name or time it
    holds (any factor, for a single factor's), not 0 as a polynomial in
    factors free of the component (a name read as free; an ``exp(X)`` on ``X
    = c`` is not, as ``exp(X) - exp(c)`` is 0 there), with a coefficient
    shown not 0 for every value of the parameters and, where ``q`` reads
    something the component reads or a species a run may tie to it
    (:func:`_shares_moving`), of the species a run may hold
    (:func:`_held_factor`). On ``X = c``, ``Y + k`` has, as it reads nothing
    ``X = c`` reads and meets it only by chance where Y moves; ``k*Y + c``
    has not, as both are 0 where k and c are; and ``Y + X - c`` has not, as
    it is Y on the surface, and a run may hold Y at 0. Nor has ``Y`` where a
    reaction turns X into Y, as Y is then X + Y less c, any value; nor has
    ``time() - d`` on ``Y = c`` where a reaction makes Y with a clock, as Y
    is then its start plus a rate times time, and crosses c at one instant,
    any instant."""
    if not q or not _finite_on(q, comp, model, depth):
        return False
    deferred = model.deferred
    if deferred is not None and deferred[0] in model.poly_support(q):
        # The node's value is the same from either side on the surface, so
        # a quantity that holds it is not 0 there where it is not with one
        # side put in.
        v, sides = deferred
        for side in sides:
            put = _put_side(q, v, side, model)
            if (
                put is not None
                and v not in model.poly_support(put)
                and _nonzero_on(put, comp, model, depth + 1)
            ):
                return True
        return False
    if all(model.is_constant(f) for m in q for f, _ in m):
        return _params_nonzero(q, model)
    if _shown_positive(q, model):
        return True
    rest = {m: c for m, c in q.items() if not any(f in comp.zeros and e > 0 for f, e in m)}
    if not rest:
        return False
    # A quantity that reads what the surface reads is read for every value
    # at which a run may hold its other species (:func:`_held_factor`).
    held = _shares_moving(q, comp.poly, model)
    reads = _what_moves(comp.support, model)
    at_one_time = held and (reads is None or ("t",) in _tied_moves(reads, model))
    candidates = sorted(
        {
            f
            for m in comp.poly
            for f, _ in m
            if not model.is_constant(f) and (comp.single or f[0] in ("s", "t"))
        }
    )
    for v in candidates:
        total = _solved(rest, comp.poly, v, model)
        if total is None:
            continue
        if not total:
            return False
        if _free(total, comp, model) and _some_coefficient_nonzero(
            total, model, held, at_one_time
        ):
            return True
    return False


def _params_nonzero(q: _Poly, model: _Model) -> bool:
    """Whether a quantity of parameters alone is shown not 0 for every value
    of them: a number not 0, or a sum of positive numbers times factors
    above 0 (``exp(k)``), or such a sum negated. A parameter may be 0, and
    two may be equal: ``k`` and ``c - d`` are not shown."""
    return (
        (set(q) == {()} and q[()] != 0)
        or _shown_positive(q, model)
        or _shown_positive(_poly_scale(q, -1.0), model)
    )


def _some_coefficient_nonzero(
    total: _Poly, model: _Model, held: bool = False, at_one_time: bool = False
) -> bool:
    """Whether ``total``, read as a polynomial in what is not a quantity of
    parameters alone, has a coefficient shown not 0 for every value of the
    parameters (:func:`_params_nonzero`): ``X*Y + k`` has (the 1 of
    ``X*Y``), ``k*Y`` and ``c - d`` have not. With ``held``, a factor a run
    may hold (:func:`_held_factor`) is read into the coefficients, so ``Y``
    and ``X*Y`` have none shown not 0, and ``X + Y`` has (the 1 of ``X``).
    With ``at_one_time``, so is time: on a surface a run crosses at one
    instant, any instant, time is a value as a held species is."""

    def coefficient(f: tuple) -> bool:
        return (
            model.is_constant(f)
            or (held and _held_factor(f, model))
            or (at_one_time and f == ("t",))
        )

    groups: dict[_Monomial, _Poly] = {}
    for m, c in total.items():
        rest = tuple(fe for fe in m if not coefficient(fe[0]))
        params = tuple(fe for fe in m if coefficient(fe[0]))
        groups[rest] = _poly_add(groups.get(rest, {}), {params: c})
    return any(g and _params_nonzero(g, model) for g in groups.values())


def _put_side(q: _Poly, v: tuple, side: dict, model: _Model) -> _Poly | None:
    """``q`` with the factor ``v``, a switched node's value as itself, put
    back as the node on one side (``side``, a mapping for :meth:`_Model.poly`):
    in a power of a sum, and in a subtree kept whole, read again with that
    side in. ``None`` where a power of the result is no polynomial."""
    out: _Poly = {}
    for m, c in q.items():
        term: _Poly = {(): c}
        for f, e in m:
            base: _Poly | None
            if f == v:
                base = side[next(iter(side))]
            elif v not in model.support(f):
                base = {((f, 1.0),): 1.0}
            elif f[0] == "p":
                put = _put_side(_base(f), v, side, model)
                base = None if put is None else _poly_scale(put, float(f[2]))
            else:  # a subtree kept whole: what else holds v
                base = model.poly(model.atom_info(f)[0], side)
            power = None if base is None else _power(base, e)
            product = None if power is None else _poly_mul(term, power)
            if product is None:
                return None
            term = product
        out = _poly_add(out, term)
    return out


def _atom_finite_on(f: tuple, comp: _Component, model: _Model, depth: int) -> bool:
    """Whether a subtree kept whole is shown finite on a component: free of
    it, or a node finite wherever its children are, they shown finite (and an
    argument a pole is at shown not 0). Free of it means reading nothing it
    reads, and smooth: ``1/max(Y - d, 0)`` is infinite over a region."""
    if not _meets(model.support(f), comp.support) and model.smooth(f):
        return True
    node, kids = model.atom_info(f)

    def finite(*ps: _Poly) -> bool:
        return all(_finite_on(p, comp, model, depth) for p in ps)

    def nonzero(p: _Poly) -> bool:
        return _nonzero_on(p, comp, model, depth)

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


def _substitute(p: _Poly, f: tuple, by: _Poly) -> _Poly | None:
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
        power = _power(by, e)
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
        # For each species, the species a run may tie to it (see
        # :func:`_recognize_clocks`).
        self.ties: dict[int, frozenset[int]] = {}
        self._trees: dict[str, Node | None] = {}
        self._names: dict[str, frozenset[str]] = {}
        self._reads: dict[str, _Reads] = {}
        self._reads_by_node: dict[tuple, tuple[Node, _Reads]] = {}
        self._memos: dict[int, tuple[Mapping[int, tuple], dict, dict]] = {}
        self._atoms: dict[tuple, int] = {}
        self._atom_info: list[tuple[Node, list[_Poly]]] = []
        self._support: dict[tuple, frozenset] = {}
        self._smooth: dict[tuple, bool] = {}
        self.finite_memo: dict[tuple, bool] = {}
        # While :func:`_continuous_on` reads a switched node's value as a
        # factor of its own: that factor, and the node's value on either
        # side as a mapping for :meth:`poly`.
        self.deferred: tuple[tuple, list[dict]] | None = None
        self.value_memo: dict[tuple, float | None] = {}
        self.components_memo: dict[int, tuple[_Poly, list[_Component]]] = {}
        self.between_memo: dict[int, bool] = {}

    def forget_reads(self) -> None:
        self._reads.clear()
        self._reads_by_node.clear()
        self.unresolved.clear()
        self._support.clear()
        self._smooth.clear()
        self.finite_memo.clear()
        self.value_memo.clear()
        self.components_memo.clear()
        self.between_memo.clear()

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

    def held(self, i: int) -> bool:
        """Whether species ``i`` is a clock at rate 0: no reaction changes it,
        so it holds its start, any value, between events. It is read as a
        species of its own, which no run ties to another or to time: a
        quantity that reads it may be held at any value where a surface that
        does not read it is crossed (:func:`_held_factor`), and a surface that
        reads it is read across, as the form it writes, though a run crosses
        it only at an event (``min(Z*c, Z*d)/Z`` steps at Z = 0)."""
        clock = self.clocks.get(i)
        return clock is not None and not clock.made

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

    def poly(self, tree: Node, switched: Mapping[int, tuple] | None = None) -> _Poly:
        """``tree`` as a polynomial. ``switched`` maps a switched node's id
        to its factor, or to a polynomial to read in its place; each
        mapping, and no mapping, has its own memo, kept for as long as the
        model or until :meth:`forget`."""
        return _to_poly(self, tree, switched or _NO_SWITCHES)

    def memo(self, switched: Mapping[int, tuple]) -> tuple[dict, dict]:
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
        """Whether a factor is a quantity of parameters alone, read as finite
        (see :func:`_params_nonzero` for where it is not 0): one that holds a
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
        memo = self._smooth
        stack = [f]
        while stack:
            g = stack[-1]
            if g in memo:
                stack.pop()
                continue
            leaf, parts = self._smooth_parts(g)
            if leaf is None:
                todo = [h for h in parts if h not in memo]
                if todo:
                    stack.extend(todo)
                    continue
                leaf = all(memo[h] for h in parts)
            memo[g] = leaf
            stack.pop()
        return memo[f]

    def _smooth_parts(self, f: tuple) -> tuple[bool | None, list[tuple]]:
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
        if isinstance(node, (If, Compare, Logic, TableFunction, Call)) or (
            isinstance(node, Func) and node.name in _FLAT
        ):
            return False, []
        if isinstance(node, Arith) and node.op == "%":
            return False, []
        return None, [h for p in kids for m in p for h, _ in m]

    def linear_form(self, f: tuple) -> dict | None:
        """A name, or time, as the sum of species (and time) it reads, with
        its weights; ``None`` for any other factor. Two names that read the
        same species are tied: SBML's loader gives an assignment rule's
        species an observable of its own name beside the species it reads. A
        clock is read as time: it is its start plus its rate times time, so
        a clock and time, or two clocks, are tied too (``C - k*time()`` is
        C's start, which may be 0)."""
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
                key = self._read_as(i)
                form[key] = form.get(key, 0.0) + float(w)
            return form or {("n", name): 1.0}
        if name in self.species_index:
            return {self._read_as(self.species_index[name]): 1.0}
        return {("n", name): 1.0}

    def _read_as(self, i: int) -> tuple:
        return ("t",) if i in self.clocks and not self.held(i) else ("x", i)


_NO_SWITCHES: Mapping[int, tuple] = MappingProxyType({})
# What a factor that may be anything depends on.
_ANYTHING = frozenset(("*",))
# Every state and time, as a component no factor is 0 on: a factor finite or
# not 0 on it is so everywhere.
_EVERYWHERE = _Component({}, frozenset(), False, ("everywhere",), _ANYTHING)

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
    return tuple(sorted((m, float(f"{c:.12g}")) for m, c in p.items()))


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
            # quantity of numbers that is 0 is no factor at all.
            v = _worked_out(lambda: _NUMBER_FUNCS[n.name](x.get((), 0.0)))
            if not math.isnan(v):
                return {(): v} if v != 0 else {}
    if isinstance(n, Func) and n.name == "sqrt":
        p = _power(kids[0], 0.5)
    elif isinstance(n, Func) and n.name == "pow" and len(kids) == 2:
        e = _number(n.args[1])
        p = None if e is None else _power(kids[0], e)
    elif isinstance(n, Arith):
        a, b = kids
        if n.op == "+":
            p = _poly_add(a, b)
        elif n.op == "-":
            p = _poly_add(a, b, -1.0)
        elif n.op == "*":
            p = _poly_mul(a, b)
        elif n.op == "/":
            inv = _power(b, -1.0)
            p = None if inv is None else _poly_mul(a, inv)
        elif n.op == "^":
            e = _number(n.right)
            p = None if e is None else _power(a, e)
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
    A species in a compartment whose size moves is no clock.

    Also the species a run may tie to each (``model.ties``): two that one
    reaction changes, as ``X -> Y`` does, keep a sum fixed where that
    reaction alone runs, so on ``X = c`` Y is that sum less c, which may be
    any value; and two in a compartment whose size moves keep their ratio
    where their amounts are held."""
    text = model.text
    n = len(text.species)
    changes: list[list[tuple[Reaction, int]]] = [[] for _ in range(n)]
    ties: dict[int, set[int]] = {}
    for r in text.reactions:
        delta: dict[int, int] = {}
        for i in r.reactants:
            delta[i] = delta.get(i, 0) - 1
        for i in r.products:
            delta[i] = delta.get(i, 0) + 1
        for i, d in delta.items():
            if 0 <= i < n and d != 0:
                changes[i].append((r, d))
        moved = {i for i, d in delta.items() if 0 <= i < n and d != 0 and i not in text.fixed}
        for i in moved:
            ties.setdefault(i, set()).update(moved)
    live = {i for i in text.live_volume if 0 <= i < n}
    for i in live:
        ties.setdefault(i, set()).update(live)
    model.ties = {i: frozenset(t - {i}) for i, t in ties.items() if t - {i}}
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
    _quiet_poles_held(kinds, sites, g_of, model, reached)
    _readers_held(kinds, sites, exprs, poly, g_of, model, switched, reached)
    _conditions_held(kinds, sites, poly, g_of, model, switched)
    reads = [model.reads(s.residual) for s in sites]
    # A switch that reads only parameters has no crossing in a run, and no
    # branch of it is held past its surface.
    crossable = frozenset(k for k, r in enumerate(reads) if r.kind() != "parameter")
    marks = _marks(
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
    )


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


def _quiet_poles_held(kinds: list[str], sites, g_of, model: _Model, reached: dict) -> None:
    """Make a jump of each bend on whose surface a quiet pole may step.

    A pole of parameters alone (a divisor, a log's argument, the base of a
    negative power) is read as finite elsewhere in the pass, where a
    quantity of parameters alone is not shown not 0 (:func:`_params_nonzero`).
    Where its infinite value reaches the right-hand side, on either side of
    a surface, a run that sets it to 0 fails there, and is not silently
    wrong. A quiet one is taken in on its way on both sides (``tanh(+-inf)``
    is +-1; ``exp(-inf)`` is 0, and ``1/(1 + exp(+inf))`` is 0), and makes
    a step where its infinite value changes sign:
    ``if(X > c, 1 - exp(-(X - c)/k), 0)`` is a bend for each k but 0, and a
    step from 0 to 1 at k = 0. Where a reaction's rate or an algebraic
    residual holds such a pole, each bend is a jump on whose surface one of
    the pole's steps (:func:`_quiet_steps`) is not shown not 0: the
    right-hand side, all of it, steps there, whichever rate holds the bend.
    So does a pole that reads what a run moves, on its own surface:
    ``if(X > c, X - c, 0) + tanh(1/(X - c))`` is a jump. A step on no
    switch's surface (``1/(1 + exp(-X/k))`` at X = 0, where k = 0) is no
    switch's kind to show.

    A bend whose own residual holds such a pole changes side, where the pole
    is infinite, through that value, where the residual's terms that hold it
    change sign (:func:`_pole_terms`): ``(X - c)/k - 1`` at k = 0 changes
    sign at X = c, not at X = c + k. Its branches are read there at the
    pole's infinite value, not where they meet, so it is a jump where a step
    lies on those surfaces too: ``exp(min(1, (X - c)/k))`` steps from 0 to e
    at X = c where k = 0. Branches that hold no such pole meet there still,
    as the surface ``X = c + k`` comes to ``X = c``."""
    steps: list = []
    for root in _rate_roots(model):
        steps.extend(_quiet_steps(root, model, reached))
    if not steps:
        return
    for k, s in enumerate(sites):
        if kinds[k] != "bend" or model.reads(s.residual).kind() == "parameter":
            continue
        g = g_of(k)
        if _steps_on(steps, g, model) or any(
            _steps_on(steps, a, model) for a in _pole_terms(g, model)
        ):
            kinds[k] = "jump"


def _pole_terms(g: _Poly, model: _Model) -> list[_Poly]:
    """For each factor of ``g`` that may be infinite on a region for some
    value of the parameters (:func:`_pole_factor`), the sum of ``g``'s terms
    that hold it to that power, the factor taken out: ``X - c`` for
    ``(X - c)/k - 1`` and for ``(X - c)*cot(k) - 1``. Where the factor is
    infinite, ``g`` is infinite with that sum's sign, wherever the sum is not
    0."""
    out: list[_Poly] = []
    for f, e in sorted({fe for m in g for fe in m}):
        if not _pole_factor(f, e, model):
            continue
        out.append({tuple(fe for fe in m if fe != (f, e)): c for m, c in g.items() if (f, e) in m})
    return out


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


def _held_factor(f: tuple, model: _Model, moving: frozenset = frozenset()) -> bool:
    """Whether a run may hold a factor at one value, any value, for the whole
    run: a quantity of parameters alone (:func:`_param_factor`), or a smooth
    one of species alone, none of them in ``moving`` (read as
    :func:`_what_moves` reads them). A rate constant of 0 holds a species at
    its start, and a start may be any value, 0 among them, so a species is
    read as a parameter may be: ``Y`` and ``Y + k`` may be 0 on a region, as
    ``k`` may."""
    if _param_factor(f, model):
        return True
    support = model.support(f)
    if not support or not all(e[0] == "x" for e in support) or not model.smooth(f):
        return False
    reads = _what_moves(support, model) or frozenset()  # species alone: never None
    return not (moving and reads & moving)


def _param_like(q: _Poly, model: _Model) -> bool:
    return all(_param_factor(f, model) for m in q for f, _ in m)


def _pole_factor(f: tuple, e: float, model: _Model) -> bool:
    """Whether a factor, to the power ``e``, may be infinite on a region for
    some value of the parameters: one of parameters alone not shown finite
    for every value of them (:func:`_constant_finite`), or a negative power of
    one that may be 0 on a region (:func:`_may_vanish`: ``k*Y`` where k is
    0)."""
    if _param_factor(f, model):
        return not _constant_finite(f, e, model)
    return e < 0 and _may_vanish(_base(f), model)


def _constant_finite(f: tuple, e: float, model: _Model, depth: int = 0) -> bool:
    """Whether a factor of parameters alone (:func:`_param_factor`), to the
    power ``e``, is finite for every value of them: to a negative power it is
    shown not 0 (:func:`_params_nonzero`), and a built-in of them is finite
    wherever its arguments are, as :func:`_atom_finite_on` reads one, with an
    argument a pole is at shown not 0 for every value of them. ``cot(k)``,
    ``tgamma(k)``, ``k^n`` and ``root(k, -1)`` are not, each infinite where k
    is 0. A parameter's value is finite."""
    if depth > _MAX_DEPTH:
        return False
    if e < 0 and not _params_nonzero(_base(f), model):
        return False
    if f[0] == "p":
        return all(_constant_finite(h, x, model, depth + 1) for m in _base(f) for h, x in m)
    if f[0] != "a":
        return True
    node, kids = model.atom_info(f)

    def finite(*ps: _Poly) -> bool:
        return all(_constant_finite(h, x, model, depth + 1) for q in ps for m in q for h, x in m)

    def nonzero(q: _Poly) -> bool:
        return _params_nonzero(q, model)

    if isinstance(node, (Compare, Logic)):
        return True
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
        if node.name == "root":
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
    return False  # cot, csc, tgamma, tan, a built-in not read here


def _may_vanish(q: _Poly, model: _Model, depth: int = 0, moving: frozenset = frozenset()) -> bool:
    """Whether ``q`` may be 0 on a region, not on a surface alone, for some
    value of the parameters and of what a run may hold: read as a polynomial
    in what moves, with coefficients of what a run may hold
    (:func:`_held_factor`), no coefficient is shown not 0 for every value of
    them (:func:`_params_nonzero`) beside a part that cannot be 0 on a region
    itself. So is 0 itself. ``k``, ``max(k, 0)``, ``k*Y``, ``(k - n)*Y``,
    ``k + k*Y^2``, ``k^Y``, ``Y`` and ``k + Y`` may be (where k is 0, k = n,
    or a run holds Y at 0 or at -k); ``1 + Y^2`` and ``exp(Y)`` may not.
    What ``moving`` holds a run is taken to move, not to hold: with Y in it,
    ``Y`` and ``k + Y`` may not be 0 on a region, and ``k*Y`` still may."""
    if not q or depth > _MAX_DEPTH:
        return True
    groups: dict[_Monomial, _Poly] = {}
    for m, c in q.items():
        rest = tuple(fe for fe in m if not _held_factor(fe[0], model, moving))
        params = tuple(fe for fe in m if _held_factor(fe[0], model, moving))
        groups[rest] = _poly_add(groups.get(rest, {}), {params: c})
    return not any(
        _never_zero(coefficient, model)
        and not any(e > 0 and _factor_may_vanish(f, model, depth + 1, moving) for f, e in rest)
        for rest, coefficient in groups.items()
    )


def _never_zero(q: _Poly, model: _Model) -> bool:
    """Whether a quantity of parameters alone is 0 for no value of them,
    though it may be infinite: one shown not 0 (:func:`_params_nonzero`), or a
    number not 0 times negative powers of them alone (``1/k`` is infinite where
    k is 0, and never 0)."""
    if not q:
        return False
    if _params_nonzero(q, model):
        return True
    if len(q) != 1:
        return False
    ((m, c),) = q.items()
    return c != 0 and all(e < 0 for _, e in m)


def _factor_may_vanish(
    f: tuple, model: _Model, depth: int, moving: frozenset = frozenset()
) -> bool:
    """Whether a factor that reads what a run moves may be 0 on a region for
    some value of the parameters: a sum that may (:func:`_may_vanish`), a
    power whose base may (``k^Y`` where k is 0), a built-in 0 where its
    argument is 0 or 1 whose argument may be that on a region (``sin(k*Y)``,
    ``log(1 + k*Y)``), and anything not read here; a name, time, ``exp`` and
    ``cos`` may not."""
    if f[0] in ("s", "t"):
        return False
    if f[0] == "p":
        return _may_vanish(_base(f), model, depth, moving)
    if f[0] != "a":
        return True  # a switched node's value, a name read as itself in a cycle
    if model.positive(f):
        return False
    node, kids = model.atom_info(f)
    if (isinstance(node, Arith) and node.op == "^") or (
        isinstance(node, Func) and node.name == "pow" and len(kids) == 2
    ):
        return _may_vanish(kids[0], model, depth, moving)
    if isinstance(node, Func) and len(kids) == 1:
        if node.name in _ZERO_AT_ZERO:
            return _may_vanish(kids[0], model, depth, moving)
        if node.name in _ZERO_AT_ONE:
            return _may_vanish(_poly_add(kids[0], {(): 1.0}, -1.0), model, depth, moving)
        if node.name in _ONE_AT_ZERO:
            return False
    return True


# Built-ins infinite where their argument is 0, with opposite signs on its
# two sides (``cot(0)`` and ``csc(0)``; ``tgamma(-0)`` is -inf). Their other
# poles, at multiples of pi and at the integers below 0, are no double a run
# meets: ``cot(pi)`` is finite, and ``tgamma(-1)`` is not a number.
_ODD_POLE_AT_ZERO = frozenset(("cot", "csc", "tgamma"))


def _pole_args(n: Node, folds: dict) -> list[tuple[Node, Node | None]]:
    """``(w, top)`` for each argument form ``w`` of ``n`` at whose 0 ``n`` may
    be infinite, with ``top`` a division's numerator: a division's divisor
    (one ExprTk reads as a number aside, see :func:`_folded`), a power's base
    where the power may be below 0 (a number below 0, or one a parameter
    sets), a log's argument and its kin's (:func:`_restricted_args`),
    ``cot``'s, ``csc``'s and ``tgamma``'s, and a ``root``'s whose degree may
    be below 0."""
    if isinstance(n, Arith) and n.op == "/":
        return [(n.right, n.left)] if _may_keep(n, folds) else []
    if (isinstance(n, Arith) and n.op == "^") or (
        isinstance(n, Func) and n.name == "pow" and len(n.args) == 2
    ):
        base, expo = n.children
        e = _number(expo)
        return [(base, None)] if e is None or e < 0 else []
    if isinstance(n, Func) and n.name in _ODD_POLE_AT_ZERO and len(n.args) == 1:
        return [(n.args[0], None)]
    if isinstance(n, Func) and n.name == "root" and len(n.args) == 2:
        e = _number(n.args[1])
        return [(n.args[0], None)] if e is None or e < 0 else []
    return [(w, None) for _, w, _, on in _restricted_args(n, folds) if on]


def _zero_surfaces(w: Node, model: _Model) -> list[_Poly]:
    """The polynomials where ``w`` may be 0, whether or not its sign changes
    there: a product's factors', a quotient's numerator's, a negation's
    argument's, the base's of a power a number above 0 sets, and the
    arguments' of ``abs``, ``sqrt`` and ``hypot``; ``exp`` and ``cosh`` are
    never 0, and each other's is its own polynomial, where it reads what a
    run moves."""
    out: list[_Poly] = []
    stack = [w]
    while stack:
        n = stack.pop()
        if isinstance(n, Neg):
            stack.append(n.children[0])
        elif (isinstance(n, Arith) and n.op == "*") or (isinstance(n, Func) and n.name == "mul"):
            stack.extend(n.children)
        elif isinstance(n, Arith) and n.op == "/":
            stack.append(n.left)
        elif isinstance(n, Func) and n.name in ("exp", "cosh"):
            continue
        elif isinstance(n, Func) and n.name in ("abs", "sqrt", "hypot"):
            stack.extend(n.args)
        elif (
            (isinstance(n, Arith) and n.op == "^")
            or (isinstance(n, Func) and n.name == "pow" and len(n.args) == 2)
        ) and (_number(n.children[1]) or 0.0) > 0:
            stack.append(n.children[0])
        else:
            q = model.poly(n)
            if q and not _param_like(q, model) and not model.constant_between(n):
                out.append(q)
    return out


def _unwritten_steps(n: Node, model: _Model, folds: dict) -> list[_Poly]:
    """Surfaces on which ``n`` may step with no comparison written in it, and
    no pole taken in: ``atan2(y, x)`` across its cut, ``y``'s sign surfaces
    where x may be below 0 (``atan2(X - c, -1)`` is -pi below c and pi
    above); and a quotient by what is never below 0 and may be 0 where its
    numerator changes sign (``(X - c)/sqrt((X - c)^2)`` is -1 below c and 1
    above). The table lists no switch for either; a bend on such a surface
    is a jump. A quotient whose divisor changes sign too is a pole's
    (:func:`_state_pole_steps`)."""
    if isinstance(n, Func) and n.name == "atan2" and len(n.args) == 2:
        if _shown_positive(model.poly(n.args[1]), model):
            return []
        return _sign_surfaces(n.args[0], model)
    if not (isinstance(n, Arith) and n.op == "/") or not _may_keep(n, folds):
        return []
    q = model.poly(n.right)
    if not q or _param_like(q, model) or _shown_positive(q, model):
        return []
    if model.constant_between(n.right):
        return []
    if _sign_surfaces(n.right, model):
        return []
    out = []
    for z in _sign_surfaces(n.left, model):
        comps = _components(z, model)
        if any(not _nonzero_on(q, c, model, 0) for c in comps):
            out.append(z)
    return out


def _numerator_rows(top: Node, model: _Model) -> tuple:
    """The rows (see :func:`_pole_sides`) of a pole whose numerator is
    ``top``, where its divisor is 0 on a region: on either side of each of
    the numerator's sign surfaces, the value is infinite with opposite signs
    ("both"); on either side of a surface where it is 0 and keeps its sign,
    with the same sign ("flat"), and on the surface it is 0/0."""
    signs = _sign_surfaces(top, model)
    keys = {_sum_key(z) for z in signs}
    flat = [z for z in _zero_surfaces(top, model) if _sum_key(z) not in keys]
    return tuple((z, "both", None) for z in signs) + tuple((z, "flat", None) for z in flat)


def _steps_on(steps: list, g: _Poly, model: _Model) -> bool:
    """Whether a quiet pole whose sign surfaces are ``steps`` may step on the
    surface ``g = 0``: where a sign surface is not shown not 0 on a part of
    it. Each step is ``None`` for a pole not read, or ``(z, need)``: its
    surface, and the quantity a run must hold at 0 for the pole to be there
    at all, or ``None`` where it is there whatever a run holds."""
    comps = _components(g, model) if g else []
    if not comps:
        return False  # the bend changes side only between runs
    reads = _what_moves(model.poly_support(g), model)
    for step in steps:
        if step is None:
            return True
        z, need = step
        # A surface that reads nothing the bend's does, or that a run may tie
        # to it, meets it only where what it reads happens to be on it, or,
        # held there for a whole run, is 0 on both sides of the bend's
        # surface and makes no step.
        moves = _what_moves(model.poly_support(z), model)
        if not _linked(moves, reads, model):
            continue
        # A pole there only where a run holds what the bend reads is there
        # only where the bend's surface is never crossed: ``(X - c)^(-2)``
        # is infinite on a region only where X is held at c. One thing the
        # bend reads moving is enough to cross it.
        if (
            need is not None
            and reads
            and not any(_may_vanish(need, model, moving=frozenset((r,))) for r in reads)
        ):
            continue
        if not all(_nonzero_on(z, c, model, 0) for c in comps):
            return True
    return False


def _shares_moving(a: _Poly, b: _Poly, model: _Model) -> bool:
    """Whether ``a`` reads something that moves that ``b`` reads too, or that
    a run may tie to it (:func:`_linked`)."""
    ra = _what_moves(model.poly_support(a), model)
    rb = _what_moves(model.poly_support(b), model)
    return _linked(ra, rb, model)


def _linked(a: frozenset | None, b: frozenset | None, model: _Model) -> bool:
    """Whether two supports read as :func:`_what_moves` reads them share
    something that moves, or hold two species a run may tie (``model.ties``,
    a clock's ties read as time's)."""
    if a is None or b is None or a & b:
        return True
    return bool(_tied_moves(a, model) & b)


def _tied_moves(a: frozenset, model: _Model) -> frozenset:
    """What a run may tie to what ``a`` reads, as :func:`_what_moves` reads
    it."""
    out: set = set()
    for e in a:
        if e == ("t",):
            species = [j for i in model.clocks for j in model.ties.get(i, ())]
        else:
            species = list(model.ties.get(e[1], ()))
        out |= _what_moves(frozenset(("x", j) for j in species), model) or frozenset()
    return frozenset(out)


def _what_moves(support: frozenset, model: _Model) -> frozenset | None:
    """A support as what moves apart: each species not a clock by itself,
    and time and the clocks as one, as a clock is its start plus its rate
    times time. A clock at rate 0 is a species by itself (:meth:`_Model.held`).
    ``None`` where it may be anything."""
    out = set()
    for e in support:
        if e == ("t",) or (e[0] == "x" and e[1] in model.clocks and not model.held(e[1])):
            out.add(("t",))
        elif e[0] == "x":
            out.add(e)
        else:
            return None
    return frozenset(out)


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


def _passes_infinite(n: Node, i: int, folds: dict) -> bool:
    """Whether an infinite value of ``n``'s ``i``-th child reaches ``n``'s,
    near a surface, as a value not finite: where :func:`_keeps_infinite`
    says, and an ``if``'s branch on the side its condition takes it
    (``if(X > c, (X - c)/k, 0)`` is not finite past c where k = 0). A ``max``
    or ``min`` passes one sign and drops the other, and is read as passing
    neither: ``min(1, max(0, (X - c)/k))`` is a step at k = 0."""
    return _keeps_infinite(n, i, folds) or (isinstance(n, If) and i > 0)


# How a value infinite on a surface's two sides fares on its way up an
# expression, as each side's value: "both" (infinite on each side, with
# opposite signs), "plus" and "minus" (finite on one side, and infinite with
# that sign on the other), "some" (finite on one side, and on the other
# infinite with either sign, or not a number), "step" (finite on both: the
# right-hand side may step there) and "none" (no step: not finite on either
# side). Two more hold a value the same on both sides: "flat" (infinite with
# one sign on both, as ``(X - c)^2/k`` is where k is 0, and 0/0 on the
# surface) and "same" (finite and the same on both, as ``1/cosh((X - c)/k)``
# is 0 there). Neither makes a step on its own, but an ``if`` whose branch
# holds "same" takes that value next to the surface where the branch's own
# value on it is another (``tanh(0)`` is 0, ``tanh(+inf)`` is 1), so it is a
# step there: ``if(X > c, tanh((X - c)^2/k), 0)`` steps from 0 to 1 at X = c
# where k is 0. A side not finite reaches the right-hand side
# as a value the run reports, not as a step. An ``if`` whose branch holds the
# value may take its other branch on either side: ``("masked", v)`` is "both"
# with one side, or each, possibly the other branch's value v (a number, or
# ``None`` where it is not one), and an ``if`` that takes it on the other
# side makes a step only where its own other branch is not v. A side that is
# finite carries its value where it is a number: ``exp(-inf)`` is 0, so
# ``1 - exp(...)`` is 1 on its finite side, and an ``if`` whose other branch
# is 1 makes no step from it.
_FINAL = frozenset(("step", "none"))
# A value the same on both sides stays so; one infinite with one sign on both
# that an operation may take in is read as taken in ("same").
_SAME = {"flat": "flat", "same": "same"}
_TAKEN_IN = {"flat": "same", "same": "same"}
_SIDES_KEPT = {"both": "both", "plus": "plus", "minus": "minus", "some": "some", **_SAME}
_SIDES_FLIPPED = {"both": "both", "plus": "minus", "minus": "plus", "some": "some", **_SAME}
_SIDES_SIGN_LOST = {"both": "both", "plus": "some", "minus": "some", "some": "some", **_SAME}
# exp(-inf) is 0 and exp(+inf) is not finite; max(c, -inf) is c.
_SIDES_PLUS_KEPT = {"both": "plus", "plus": "plus", "minus": "step", "some": "step", **_TAKEN_IN}
_SIDES_MINUS_KEPT = {
    "both": "minus", "plus": "step", "minus": "minus", "some": "step", **_TAKEN_IN
}  # fmt: skip
# tanh(+-inf) is +-1: finite on both sides.
_SIDES_FINITE = {"both": "step", "plus": "step", "minus": "step", "some": "step", **_TAKEN_IN}
# c/(+-inf) is 0 on both sides: a step only where one side was finite.
_SIDES_ZERO = {"both": "same", "plus": "step", "minus": "step", "some": "step", **_TAKEN_IN}
# A power's base to a power a parameter sets: past it (above 0) or 0 (below).
_SIDES_BASE = {"both": "both", "plus": "step", "minus": "step", "some": "step", **_TAKEN_IN}
# b^(+-inf) is 0 on one side and not finite on the other, as |b| is below or above 1.
_SIDES_EXPONENT = {"both": "plus", "plus": "step", "minus": "step", "some": "step", **_TAKEN_IN}
_SIDES_GONE = {"both": "none", "plus": "none", "minus": "none", "some": "none"}
_SIDES_GONE.update(flat="none", same="none")

# A numerator that is never below 0: its pole's infinite value has one sign.
_NOT_NEGATIVE = frozenset(("abs", "cosh", "exp", "hypot", "sqrt"))

# The mark a pole's key carries where its quantity reads what a run moves.
_STATE = "state"


def _state_pole_steps(n: Node, w: Node, model: _Model) -> list[_Poly]:
    """Where ``n``, infinite where its divisor or negative power's base ``w``
    is 0 and ``w`` reads what a run moves, is infinite with each sign on
    either side: ``w``'s sign surfaces, for a division, an odd negative power
    (or one a parameter sets, which may be odd), ``cot``, ``csc`` and
    ``tgamma``. A log's argument, an even power and one not whole are
    infinite with one sign, or not a number on the other side, which a run
    reports.
    One that is a quantity of parameters alone between its own switches'
    surfaces (``if(t < t1, a1, a2)``) changes sign only there, where it
    jumps, or not at all: on both sides of any other surface it is the same,
    and makes none."""
    if model.constant_between(w):
        return []
    if isinstance(n, Arith) and n.op == "/":
        return _sign_surfaces(w, model)
    if isinstance(n, Func) and n.name in _ODD_POLE_AT_ZERO:
        return _sign_surfaces(w, model)
    if (isinstance(n, Arith) and n.op == "^") or (
        isinstance(n, Func) and n.name in ("pow", "root") and len(n.args) == 2
    ):
        # A power or a degree a parameter sets may be an odd number below 0.
        e = _number(n.children[1])
        if e is None or (float(e).is_integer() and int(e) < 0 and int(e) % 2 == 1):
            return _sign_surfaces(w, model)
    return []


# A name's quiet poles: those taken in inside its body or below (each the
# surfaces it steps on and the nodes that, loud, hold it), the nodes whose
# infinite value reaches its value, and the poles whose infinite value does
# (each its quantity, its surfaces and their sides, whether it is infinite
# away from them, and whether it is not finite for every value of the rest).
_NO_POLES: tuple = ((), frozenset(), ())


def _quiet_steps(root: Node, model: _Model, memo: dict) -> list:
    """The surfaces on which the quiet poles ``root`` holds, in it or in the
    functions, derived parameters and table indexes it reads, may step: each
    a polynomial on whose two sides a pole's infinite value has opposite
    signs and is taken in, finite on both, before it reaches ``root``'s
    value, with the quantity a run must hold at 0 for that pole to be there
    (:func:`_need`), or ``None`` for a pole not read so.

    A pole is quiet where its infinite value is taken in before it reaches
    ``root``'s (:func:`_passes_infinite`), in ``root`` or in a body it
    reads: a body's value that may be infinite is a pole of its own where
    it is read. One whose value goes into a comparison (``X/k > c``) moves
    the comparison's surface, and makes no step of its own: where k is 0 the
    comparison reads X's sign, and an ``if`` whose branches meet on its
    surface for each k meets on it there too. One held beside a pole of the
    same quantity whose infinite value reaches ``root`` where it does
    (``tanh((X - c)/k)*(1 + (X - c)/k)``) is loud with it. Each other pole
    is followed up, each side of each surface on which its infinite value
    changes sign (its numerator's, a factor's beside it, a divisor's below
    it), to where both sides are finite or one reaches ``root``'s value not
    finite (:func:`_pole_sides`).

    A pole that reads what a run moves (``1/(X - c)``) is infinite on its
    own surface alone, and steps there where it changes sign
    (:func:`_state_pole_steps`): ``tanh(1/(X - c))`` is -1 below c and 1
    above. It is read so wherever it is taken in, beside a loud one or
    not: a run that meets a value not finite at one point need not fail."""
    folds = memo.setdefault("folds", {})
    by_name = memo.setdefault("quiet_steps", {})

    def local(tree: Node):
        parent: dict[int, tuple[Node, int]] = {}
        for n in _walk(tree):
            for i, c in enumerate(n.children):
                parent.setdefault(id(c), (n, i))
        # (node, quantity, surfaces and sides, infinite away from them, not
        # finite for every value of the rest)
        found: list[tuple[Node, tuple, tuple, bool, bool]] = []
        taken: list[tuple[list, frozenset[int], _Poly | None]] = []
        for n in _walk(tree):
            if _is_name(n):
                if model.has_body(n.name):
                    for key, rows, away, sure in by_name.get(n.name, _NO_POLES)[2]:
                        found.append((n, key, rows, away, sure))
                elif n.name in model.tables and model.tables[n.name].index is not None:
                    # A table holds its end values past its knots: finite on
                    # each side of a surface its index's infinite value has,
                    # and the same on both where the index is the same.
                    index = model.tables[n.name].index
                    for key, rows, _, _ in by_name.get(index, _NO_POLES)[2]:
                        flat = ("flat", "same")
                        steps = [z for z, side, _ in rows if side not in flat]
                        if steps:
                            taken.append((steps, frozenset(), _need(key)))
                        same = tuple((z, "same", None) for z, side, _ in rows if side in flat)
                        if same:
                            found.append((n, key, same, False, False))
                continue
            for w, top in _pole_args(n, folds):
                q = model.poly(w)
                if _may_vanish(q, model):
                    # 0 on a region for some value of the parameters, and the
                    # node infinite there, with its numerator's sign and,
                    # where the 0 is a product with what moves, its factors'.
                    rows = () if top is None else _numerator_rows(top, model)
                    if not _param_like(q, model):
                        rows += tuple((z, "both", None) for z in _sign_surfaces(w, model))
                    found.append((n, _sum_key(q), rows, True, True))
                if q and not _param_like(q, model):
                    first = _state_pole_steps(n, w, model)
                    if first:
                        rows = tuple((z, "both", None) for z in first)
                        found.append((n, (_STATE, _sum_key(q)), rows, False, False))
            cut = _unwritten_steps(n, model, folds)
            if cut and not any(
                (isinstance(a, If) and i == 0) or isinstance(a, Compare)
                for a, i in _ancestors(n, parent)
            ):
                taken.append((cut, frozenset(), None))
        # What each node's infinite value makes not finite, where one of the
        # poles it holds is not finite for every value of the rest. A node
        # may hold several, so this is by node, not by the last pole found.
        carried = {id(n): _carried(n, parent, folds) for n, _, _, _, sure in found if sure}
        exits: list[tuple[tuple, tuple, bool, bool]] = []
        for k, (n, key, rows, away, held) in enumerate(found):
            above = _ancestors(n, parent)
            if any((isinstance(a, If) and i == 0) or isinstance(a, Compare) for a, i in above):
                continue  # read into a comparison: the switch's own surface moves
            ids = {id(a) for a, _ in above}
            cover: set[int] = set()
            for j, (m, other, _, _, sure) in enumerate(found):
                if j != k and m is not n and other == key and sure:
                    cover |= ids & carried[id(m)]
            steps, rest, away, sure = _pole_sides(
                n, rows, away, key, frozenset(cover), parent, model, folds
            )
            taken.append((steps, frozenset(cover), _need(key)))
            if rest or away:
                # Loud where the pole's infinite value reaches the body's own
                # for every value of the rest. One it may take in is not:
                # ``exp(-(1/k)^2)`` is 0 where k is 0, so a step that
                # ``tanh((X - c)/k)`` beside it makes is no less a step.
                reaches = held and id(tree) in carried[id(n)]
                exits.append((key, rest, away, sure and reaches))
        loud = {id(tree)}
        stack = [tree]
        loud_names: set[str] = set()
        while stack:
            n = stack.pop()
            if _is_name(n) and model.has_body(n.name):
                loud_names.add(n.name)
            for i, c in enumerate(n.children):
                if id(c) not in loud and _passes_infinite(n, i, folds):
                    loud.add(id(c))
                    stack.append(c)
        return taken, loud, set(_names_held(tree, model)), loud_names, exits

    # Each body once, after the bodies it reads, without recursing.
    stack = [(n, False) for n in _names_held(root, model)]
    opened: set[str] = set()
    while stack:
        name, done = stack.pop()
        if name in by_name:
            continue
        body = model.body(name) if model.has_body(name) else None
        if body is None:
            by_name[name] = _NO_POLES
            continue
        if done:
            taken, loud, names, loud_names, exits = local(body)
            for m in names:
                taken.extend(by_name.get(m, _NO_POLES)[0])
            for m in loud_names:
                loud |= by_name.get(m, _NO_POLES)[1]
            by_name[name] = (tuple(taken), frozenset(loud), tuple(exits))
            continue
        if name in opened:
            continue  # a cycle: a name reached from inside its own body adds nothing
        opened.add(name)
        stack.append((name, True))
        stack.extend((m, False) for m in _names_held(body, model) if m not in by_name)
    taken, loud, names, loud_names, _ = local(root)
    for m in names:
        taken.extend(by_name.get(m, _NO_POLES)[0])
    for m in loud_names:
        loud |= by_name.get(m, _NO_POLES)[1]
    out: list = []
    for steps, cover, need in taken:
        if cover & loud:
            continue
        if None in steps:
            return [None]
        out.extend((z, need) for z in steps)
    return out


def _need(key: tuple) -> _Poly | None:
    """The quantity a run must hold at 0 for the pole of ``key`` to be there,
    up to a number (see :func:`_sum_key`): the pole's own, where it is 0 on a
    region, or ``None`` for one that reads what a run moves and is there on
    its own surface whatever a run holds."""
    return None if key and key[0] == _STATE else dict(key)


def _ancestors(n: Node, parent: dict) -> list[tuple[Node, int]]:
    """``n``'s ancestors in its tree, nearest first, each with the index of
    the child it is reached by."""
    out = []
    while id(n) in parent:
        a, i = parent[id(n)]
        out.append((a, i))
        n = a
    return out


def _carried(n: Node, parent: dict, folds: dict) -> set[int]:
    """The nodes an infinite value of ``n`` makes not finite, for every value
    of the rest (:func:`_keeps_infinite`): ``n`` and its ancestors up to the
    first that may take it in."""
    out = {id(n)}
    while id(n) in parent:
        a, i = parent[id(n)]
        if not _keeps_infinite(a, i, folds):
            break
        out.add(id(a))
        n = a
    return out


def _sign_surfaces(w: Node, model: _Model) -> list[_Poly]:
    """The polynomials where ``w``'s sign may change: a product's or a
    quotient's are its factors', a negation's its argument's, and each
    other's is its own polynomial, where it reads what a run moves and may
    be below 0 (``-abs(X - c)`` and ``-(X - c)^2`` have none)."""
    out: list[_Poly] = []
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
        e = _number(n.right) if isinstance(n, Arith) and n.op == "^" else None
        if e is not None and float(e).is_integer() and int(e) % 2 == 0:
            continue
        q = model.poly(n)
        constant = all(model.is_constant(f) for m in q for f, _ in m)
        if q and not constant and not model.constant_between(n):
            out.append(q)
    return out


def _pole_sides(
    n: Node,
    rows: tuple,
    away: bool,
    key: tuple,
    joined: frozenset[int],
    parent: dict,
    model: _Model,
    folds: dict,
) -> tuple[list, tuple, bool, bool]:
    """``(steps, rest, away, sure)`` for a pole at ``n`` whose value is
    infinite on the surfaces ``rows`` (each a polynomial, or ``None`` for one
    not read, with its sides and its finite side's value: see
    :data:`_FINAL`) and, where ``away``, off them too, carried up ``n``'s
    tree to its own value. ``steps`` are the
    surfaces on which the value comes out finite on both sides, or ``[None]``
    where it is taken in other than by its sign; ``rest`` and ``away`` are
    what reaches the tree's value not finite; ``sure`` is whether that is so
    for every value of the rest, not by an ``if``'s branch.

    Where its quantity ``key`` is of parameters alone, the value is infinite
    on a region (where it is 0), and a factor carried with it, a divisor it
    is carried past, and an exponent's base add their own surfaces, on whose
    sides the value has opposite signs; an ``if``'s other branch that is a
    multiple of the quantity is 0 there. Where it reads what a run moves,
    the value is infinite on its own surface alone, and those add none. At
    each node of ``joined``, a pole of the same quantity is not finite for
    every value of the rest, and so is the value, on both sides."""
    grow = key[:1] != (_STATE,)
    live = [[z, side, fin] for z, side, fin in rows]
    steps: list = []
    sure = True

    def apply(sides: dict, fin: _Fin | None = None) -> None:
        # ``fin(side, value)``: the finite side's value after the node, from
        # the side before it and its value there (``None`` where not known).
        for row in live:
            side, value = row[1], row[2]
            if isinstance(side, tuple):
                side, value = "some", side[1]
            row[1] = sides[side]
            row[2] = _finite_or_none(fin(side, value)) if fin is not None else None
        settle()

    def branch(other: float | None, meets: Callable[[float], bool]) -> None:
        for row in live:
            side, value = row[1], row[2]
            if side == "flat":
                row[1] = "none"  # infinite on both sides where the if takes it
            elif side == "same":
                # A step on the if's own surface, where the other branch is
                # not this value there (see _FINAL).
                row[1] = "none" if value is not None and meets(value) else "step"
            elif side == "both":
                row[1] = ("masked", other)
            elif isinstance(side, tuple):
                if other is None or side[1] != other:
                    row[1] = "step"
            elif other is not None and value is not None and value == other:
                row[1] = ("masked", other)  # its finite side is the other branch's value
            else:
                row[1] = "step"
            row[2] = None
        settle()

    def settle() -> None:
        for z, side, _ in live:
            if side == "step":
                steps.append(z)
        live[:] = [row for row in live if row[1] not in _FINAL]

    def add(nodes, side: str, value: float | None) -> None:
        # Only a value still infinite somewhere: one taken in to the same
        # number on both sides ("same") is finite, as a factor beside it is.
        if grow and (away or any(row[1] != "same" for row in live)):
            for c in nodes:
                if side == "both":
                    live.extend([z, s, None] for z, s, _ in _numerator_rows(c, model))
                else:
                    live.extend([z, side, value] for z in _sign_surfaces(c, model))

    while id(n) in parent and (live or away):
        a, i = parent[id(n)]
        n = a
        power = (isinstance(a, Arith) and a.op == "^") or (
            isinstance(a, Func) and a.name == "pow" and len(a.args) == 2
        )
        others = [c for j, c in enumerate(a.children) if j != i]
        numbers = [_number(c) for c in others]
        known = all(v is not None for v in numbers)
        if _passes_infinite(a, i, folds):
            if isinstance(a, If):
                sure = False
                other = a.children[3 - i]
                value = _number(other)
                if value is None and grow:
                    q = model.poly(other)
                    if (
                        q
                        and all(model.is_constant(f) for m in q for f, _ in m)
                        and _sum_key(q) == key
                    ):
                        value = 0.0  # where the pole's quantity is 0
                branch(value, _meets_value(a, other, model))
            elif isinstance(a, Neg):
                apply(_SIDES_FLIPPED, _affine(-1.0, 0.0))
            elif isinstance(a, Arith) and a.op == "-" and i == 1:
                apply(_SIDES_FLIPPED, _affine(-1.0, numbers[0]))
            elif isinstance(a, Arith) and a.op in ("+", "-"):
                b = numbers[0]
                apply(_SIDES_KEPT, _affine(1.0, -b if b is not None and a.op == "-" else b))
            elif (isinstance(a, Arith) and a.op in ("*", "/")) or (
                isinstance(a, Func) and a.name == "mul"
            ):
                if known and all(v != 0 for v in numbers):
                    negative = sum(1 for v in numbers if v is not None and v < 0) % 2
                    scale = math.prod(v for v in numbers if v is not None)
                    if isinstance(a, Arith) and a.op == "/":
                        scale = 1.0 / scale
                    apply(_SIDES_FLIPPED if negative else _SIDES_KEPT, _affine(scale, 0.0))
                else:
                    apply(_SIDES_SIGN_LOST)
                    add(others, "both", None)
            else:
                apply(_SIDES_SIGN_LOST)
        elif not _may_keep(a, folds):
            apply(_SIDES_GONE)
            away = False
        elif isinstance(a, Arith) and a.op in ("/", "%") and i == 1:
            if a.op == "/":
                # c/(+-inf) is 0 and c/0 is not finite: a side finite at 0
                # and one not finite swap.
                for row in live:
                    side, value = row[1], row[2]
                    if isinstance(side, tuple):
                        side, value = "some", side[1]
                    if side in ("both", "flat"):
                        row[1], row[2] = "same", 0.0
                    elif side == "same":
                        # c/(+-0) is infinite with the zero's sign, which may
                        # differ on the two sides (c/(+-inf) is +-0).
                        zero = value is None or value == 0
                        row[1], row[2] = ("both", None) if zero else ("same", None)
                    elif value == 0:
                        row[1], row[2] = "some", 0.0
                    else:
                        row[1], row[2] = _SIDES_ZERO[side], None
                settle()
            else:
                apply(_SIDES_ZERO)
            away = False
        elif isinstance(a, Func) and a.name == "exp":
            apply(_SIDES_PLUS_KEPT, _taken(math.exp, 0.0))  # exp(-inf) is 0
        elif isinstance(a, Func) and a.name == "expm1":
            apply(_SIDES_PLUS_KEPT, _taken(math.expm1, -1.0))
        elif isinstance(a, Func) and a.name == "max":
            apply(_SIDES_PLUS_KEPT, _picked(max, numbers if known else None))
        elif isinstance(a, Func) and a.name == "min":
            apply(_SIDES_MINUS_KEPT, _picked(min, numbers if known else None))
        elif (isinstance(a, Func) and a.name in ("atan", "erf", "erfc", "tanh")) or isinstance(
            a, TableFunction
        ):
            apply(_SIDES_FINITE)  # a table holds its end values past its knots
            away = False
        elif power and i == 0:
            e = _number(a.children[1])
            if e is not None and e <= 0:
                apply(_SIDES_ZERO)  # (+-inf)^-e is 0, and ^0 is 1
                away = False
            else:
                apply(_SIDES_BASE)
        elif power:
            base = a.children[0]
            # b^(+-inf) is 0 on one side and +inf on the other, as |b| is
            # below or above 1, whatever b's sign: so on either side of a
            # surface of the exponent's, and of b - 1 and b + 1 (b's own has
            # the same value on both).
            apply(_SIDES_EXPONENT, _taken(None, 0.0))
            add((base, Arith("-", base, _ONE), Arith("+", base, _ONE)), "plus", 0.0)
        else:
            if grow:
                return [None], (), False, sure
            apply(_SIDES_FINITE)
            away = False
        if id(a) in joined:
            for row in live:
                row[1], row[2] = "both", None
            away = True
    return steps, tuple((z, side, fin) for z, side, fin in live), away, sure


def _meets_value(a: If, other: Node, model: _Model) -> Callable[[float], bool]:
    """Whether the ``if`` ``a``'s branch ``other`` is shown to be ``v`` on
    ``a``'s own surface, where its condition is a comparison: there ``a``
    takes ``other`` on one side, and a branch that is ``v`` on both sides of
    that surface, taken in, on the other. An ``if`` in ``other`` is ``v``
    there where each of its branches is, whichever it takes."""
    cond = a.children[0]
    if not isinstance(cond, Compare):
        return lambda v: False
    g = _poly_add(model.poly(cond.left), model.poly(cond.right), -1.0)
    leaves: list[_Poly] = []
    stack = [other]
    seen: set[str] = set()
    while stack:
        n = stack.pop()
        if isinstance(n, If):
            stack.extend((n.then, n.otherwise))
        elif _is_name(n) and model.has_body(n.name) and isinstance(body := model.body(n.name), If):
            if n.name not in seen:
                seen.add(n.name)
                stack.append(body)
        else:
            leaves.append(model.poly(n))
        if len(leaves) > _MAX_LEAVES:
            return lambda v: False

    def meets(v: float) -> bool:
        return bool(g) and all(_vanishes_on(_poly_add(q, {(): v}, -1.0), g, model) for q in leaves)

    return meets


# The most branches of a nest :func:`_meets_value` reads.
_MAX_LEAVES = 64


def _finite_or_none(v: float | None) -> float | None:
    return v if v is not None and math.isfinite(v) else None


# How an operation carries a pole's finite side's value (``None`` where it is
# not a number): ``fin(side, value)``, from the side before it.
_Fin = Callable[[str, float | None], float | None]


def _affine(scale: float | None, shift: float | None) -> _Fin:
    """``value*scale + shift``, where each is a number."""

    def fin(side: str, v: float | None) -> float | None:
        if v is None or scale is None or shift is None:
            return None
        return v * scale + shift

    return fin


def _taken(f: Callable[[float], float] | None, limit: float) -> _Fin:
    """An operation whose value at -inf is ``limit``, the finite side of
    a value infinite on both sides, and ``f`` of a finite side's value."""

    def fin(side: str, v: float | None) -> float | None:
        if side == "both":
            return limit
        if v is None or f is None:
            return None
        try:
            return f(v)
        except OverflowError:
            return None

    return fin


def _picked(pick: Callable, numbers: list | None) -> _Fin:
    """``max`` or ``min`` of the pole and ``numbers``, the other arguments
    where each is a number: ``max(c, -inf)`` is c."""

    def fin(side: str, v: float | None) -> float | None:
        if numbers is None:
            return None
        if side == "both":
            return pick(numbers)
        return None if v is None else pick([v, *numbers])

    return fin


def _names_held(tree: Node, model: _Model) -> list[str]:
    """The functions, derived parameters and table indexes ``tree`` reads by
    name, directly."""
    out: list[str] = []
    for n in _walk(tree):
        if _is_name(n):
            if model.has_body(n.name):
                out.append(n.name)
            elif n.name in model.tables:
                index = model.tables[n.name].index
                if index is not None:
                    out.append(index)
    return sorted(set(out))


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
    model.deferred = (v, side_maps)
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
    factors above 0 (see :meth:`_Model.positive`) or even powers, one term
    at least of factors above 0 alone (``1 + Y^2``; ``Y^2`` may be 0)."""

    def even(e: float) -> bool:
        return float(e).is_integer() and int(e) % 2 == 0

    def above(m) -> bool:
        return all(model.positive(f) for f, _ in m)

    return (
        bool(q)
        and all(c > 0 and all(model.positive(f) or even(e) for f, e in m) for m, c in q.items())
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
) -> list[Mark]:
    """Contract D8's marks. A branch is marked not finite past its surface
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

    def mark(k: int, side: int, op: str, owner: str, node: Node, past: bool, on: bool) -> None:
        if k not in crossable or not (past or on):
            return
        text = to_exprtk(node)
        for flag, on_surface in ((past, False), (on, True)):
            key = (k, side, op, owner, text, on_surface)
            if flag and key not in seen:
                seen.add(key)
                marks.append(Mark(k, side, op, owner, text, on_surface))

    def check(
        k: int, side: int, op: str, owner: str, node: Node, w: _Poly, past, on, num=None
    ) -> None:
        # An argument 0 everywhere on this side has no surface of its own.
        if not w:
            return
        g = g_of(k)
        past = past and _vanishes_on(w, g, model, "loose")
        # A division that reaches the branch only as a 0/0 needs its
        # numerator 0 on every part of the surface, and so on the part its
        # divisor is 0 on.
        as_nan = on == _ON_AS_NAN
        on = bool(on) and _vanishes_on(w, g, model, "any")
        if on and as_nan:
            on = num is not None and _vanishes_on(num, g, model, "all")
        mark(k, side, op, owner, node, past, on)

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
        first = _substitute(wp, f, poly(value, True))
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
                if (q := _substitute(p, f2, poly(v, True))) is not None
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
                            check(k, side, op, owner, n, sub, past, on, num)

    # (b) An `if`'s branch that holds a restricted operation, in it or in a
    # function it reads, whose argument is 0 on a surface of the `if`'s
    # condition. An argument free of what the condition reads is not.
    for nid in if_sites:
        for k, side, branch in if_sides(nid):
            g = g_of(k)
            if not g:
                continue
            support = model.poly_support(g)
            for op, w, past, on, owner, node in _ops_reached(
                branch, sites[k].owner, model, reached
            ):
                if not (past or on):
                    continue
                wq = poly(w)
                if _meets(model.poly_support(wq), support):
                    check(k, side, op, owner, node, wq, past, on, numerator(node, on, False))
    # The operations come from sets, so the order is fixed here.
    marks.sort(key=lambda m: (m.switch, m.side, m.op, m.owner, m.text, m.on_surface))
    return marks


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
