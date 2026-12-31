"""The crossing schedule of every time and clock switch, worked out once per
model from the switch table (issue #2050, phase 3.3 of #1781).

Contract G2 owes every time switch's crossings as scheduled stops, hit
exactly, with ``tau = dT/dp`` exact and no root search; D7 schedules every
clock switch that :mod:`bngsim._switch_table` recognizes the same way from
``x_i(t) = x_i(t_ref) + r_i * (t - t_ref)``; D11 solves a time or clock
condition with no closed form numerically before each run where the pass can
bracket every crossing, and marks it for a root on ``t`` (#2055) otherwise.
The smooth-pulse stops of #1286 are scheduled here too, flipping no branch.

Everything structural is worked out once per model from :class:`SwitchTable`
and kept as expression trees (:mod:`bngsim._expr_tree`, #1918) that both
emitters (:mod:`bngsim._expr_c` and :mod:`bngsim._expr_engine`) print. Each
run evaluates the trees numerically in C++ (ExprTk on the interpreted path,
compiled C on the compiled path) with zero symbolic work and no SymPy import.

Nothing in the integrator reads this yet; phase 3.5 (#2052), 3.7 (#2054),
3.8 (#2055) and 3.9 (#2056) do.
"""

from __future__ import annotations

import functools
import math
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import combinations, islice
from types import MappingProxyType
from typing import NamedTuple, cast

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
    fold,
    fold_shared,
    parse,
    to_exprtk,
    walk,
    walk_shared,
)
from bngsim._smooth_terms import (
    PLANNED_AT,
    NoBounds,
    SmoothTerm,
    names_multiplied,
    operations,
    shapes_of,
    terms_in,
)
from bngsim._switch_table import (
    Clock,
    ModelText,
    Reaction,
    Switch,
    SwitchTable,
    TableSpec,
    _number,
    breaking_knots,
    domain_edges,
    read_switches,
)

__all__ = [
    "FORMS",
    "ClockTrajectory",
    "CrossingSchedule",
    "CrossingTerm",
    "EvaluatedSchedule",
    "EventMoves",
    "NestedFloorFamily",
    "NumericalBracket",
    "OverBudget",
    "PeriodicFamily",
    "PeriodicTrigIntFamily",
    "ScheduledCrossing",
    "SmoothPulseSchedule",
    "SubPeriodicFamily",
    "SwitchSchedule",
    "build_schedule",
    "crossing_schedule",
]

#: Forms a :class:`SwitchSchedule` takes.
FORMS = ("constant", "closed", "periodic", "numerical", "root_on_t")

# Placeholder symbol standing for the unknown time variable `t` (or `dt = t - t_ref`)
# while solving a residual; never appears in any emitted schedule tree.
_T_VAR = "__bngsim_sched_t__"
# Placeholder symbol for the integer floor index `k` during periodic extraction.
_K_VAR = "__bngsim_sched_k__"
# Placeholder for `t_ref` inside a D11 residual that reads both `time()` and a
# clock; ExprTk binds `bngsim_scan_shift_` to `shift` in `evaluate_over_times`.
_SHIFT_VAR = "bngsim_scan_shift_"

# Stop budget per periodic family on one run (matches `_RUN_STOP_BUDGET`).
_STOP_BUDGET = 1_000_000
# Maximum polynomial degree for exact/recursive-turning-point root isolation.
_MAX_POLY_DEG = 16
# Maximum branch combinations when splitting `if`/`abs`/`max`/`min`/`clamp` in a residual.
_MAX_BRANCHES = 16
# Maximum recursive depth for D11 turning-point bracketing.
_MAX_BRACKET_DEPTH = 16
# Largest derivative, in nodes, whose zeros are worked out for that. Each derivative of a product
# of two exponentials is about twice the last: sixteen of them took minutes, and then gave up.
_MAX_DERIVATIVE_NODES = 2000
_STEP_FUNCTIONS = ("floor", "ceil", "trunc", "frac", "round", "rint", "mod")
# A guard that no time meets, for a crossing that stands only where the whole condition turns.
_NEVER = Compare("<", Sym(_T_VAR), Neg(Num("1e300")))
# Smooth-pulse reach factors (issue #1286): exp(-6^2) ~ 2.3e-16, 4*exp(-2*19) ~ 1.2e-16.
_REACH_EXP = 6.0
_REACH_HYPERBOLIC = 19.0

_ZERO = Num("0")
_ONE = Num("1")
_TWO = Num("2")
_HALF = Num("0.5")
_NEG_ONE = Neg(_ONE)
_PI = Const("_pi")
_TWO_PI = Arith("*", _TWO, _PI)


# ─── Public data structures ───────────────────────────────────────────────────


@dataclass(frozen=True)
class ClockTrajectory:
    """A counter clock's constant-rate law ``x_i(t) = x_i(t_ref) + rate * (t - t_ref)``
    between events (contract D7).

    ``rate`` is the ODE derivative ``dx_i/dt`` in stored species units (``0``
    for a held clock where ``made`` is False). ``rate_clocks`` are any held
    clocks ``rate`` reads (so an event setting one moves this clock's rate).
    ``amount_factor`` is ``V_i`` for an amount-valued SBML species, else ``1``.
    """

    species: int
    name: str
    observables: tuple[str, ...]
    made: bool
    event_set: bool
    rate: Node
    rate_clocks: frozenset[int]
    rate_params: frozenset[str]
    amount_factor: Node = _ONE


@dataclass(frozen=True)
class CrossingTerm:
    """One closed-form crossing ``t* = time(p, x_clock(t_ref), t_ref)`` with
    exact derivative trees ``derivs[p] = dT/dp`` (holding ``x_clock(t_ref)``
    and ``t_ref`` fixed) and ``clock_derivs[i] = dT/dx_i(t_ref)`` (in stored
    species units).

    ``guard``, when not None, is a condition tree evaluated at ``t_ref`` that
    must hold (nonzero) for this crossing to exist (e.g. ``disc >= 0`` for a
    quadratic root, or a branch condition). ``touch`` is True for an even-
    multiplicity tangency or an equality/inequality touch.
    """

    time: Node
    derivs: Mapping[str, Node]
    clock_derivs: Mapping[int, Node]
    guard: Node | None = None
    touch: bool = False
    label: str = ""


@dataclass(frozen=True)
class PeriodicFamily:
    """An infinite arithmetic progression of crossings ``T_k = offset + k * period``
    for integers ``k``, with exact derivatives ``dT_k/dp = d(offset)/dp + k * d(period)/dp``.

    Covers ``floor``/``ceil``/``trunc``/``frac``/``round``/``rint``/``roundn``/``mod``
    of affine functions of time/clocks, periodic remainder comparisons, and
    single-frequency trigonometric schedules ``R*sin(w*t + phi) + c = 0``.

    ``guard`` is evaluated once at ``t_ref`` (parameter/clock guard, e.g.
    ``abs(c) < R`` or ``0 < alpha*duty < 1``). ``time_guard``, when not None,
    is evaluated at each candidate crossing time ``T_k`` (e.g. the branch
    condition of libSBML's ``rem()`` expansion or a piecewise time guard).
    ``wave`` marks a trigonometric schedule.
    """

    offset: Node
    period: Node
    offset_derivs: Mapping[str, Node]
    period_derivs: Mapping[str, Node]
    offset_clock_derivs: Mapping[int, Node]
    period_clock_derivs: Mapping[int, Node]
    guard: Node | None = None
    time_guard: Node | None = None
    touch: bool = False
    label: str = ""
    wave: bool = False


@dataclass(frozen=True)
class PeriodicTrigIntFamily:
    """An integer- or half-integer-step switch on a single-frequency sinusoid
    ``amp * sin(omega * t + phi) + shift`` (e.g. ``ceil(sin(_pi*time()/12)/2)``).

    At run time, every integer ``n`` (or half-integer ``n + 0.5``) in the
    sinusoid's range ``[shift - |amp|, shift + |amp|]`` yields exact trig
    crossings and exact derivatives via the stored parameter/clock derivative
    trees of ``amp``, ``omega``, ``phi`` and ``shift``.
    """

    amp: Node
    omega: Node
    phi: Node
    shift: Node
    amp_derivs: Mapping[str, Node]
    omega_derivs: Mapping[str, Node]
    phi_derivs: Mapping[str, Node]
    shift_derivs: Mapping[str, Node]
    amp_clock_derivs: Mapping[int, Node]
    omega_clock_derivs: Mapping[int, Node]
    phi_clock_derivs: Mapping[int, Node]
    shift_clock_derivs: Mapping[int, Node]
    half_integers: bool = False
    guard: Node | None = None
    time_guard: Node | None = None
    label: str = ""


@dataclass(frozen=True)
class NestedFloorFamily:
    """A nested step ``floor((floor(u) + outer_offset) / outer_period)`` where
    ``u = (t - inner_offset) / inner_period`` (e.g. BIOMD0000000476's
    ``floor(floor(time() + phase) / cyclePeriod)``).

    Steps only at inner integers ``m`` where the outer integer changes, i.e.,
    at ``t = inner_offset + m * inner_period``.
    """

    inner_offset: Node
    inner_period: Node
    outer_offset: Node
    outer_period: Node
    inner_offset_derivs: Mapping[str, Node]
    inner_period_derivs: Mapping[str, Node]
    inner_offset_clock_derivs: Mapping[int, Node]
    inner_period_clock_derivs: Mapping[int, Node]
    outer_ceil: bool = False
    inner_ceil: bool = False
    guard: Node | None = None
    label: str = ""


@dataclass(frozen=True)
class SubPeriodicFamily:
    """A two-level periodic schedule: an inner step or remainder on an outer
    periodic sawtooth ``r(t) = outer_scale * (t - outer_offset - outer_period *
    floor((t - outer_offset) / outer_period)) + outer_shift`` (e.g.
    MODEL1708310001's ``rem_time - floor(rem_time) > Dose_int1`` where
    ``rem_time = time() - cycle_int * floor(time() / cycle_int)``).

    On each outer period ``m`` (``t in [outer_offset + m*outer_period,
    outer_offset + (m+1)*outer_period)``), crossings occur at
    ``t_{m, j} = outer_offset + m * outer_period + inner_offset + j * inner_period``
    for every integer ``j`` whose offset ``inner_offset + j * inner_period``
    lies strictly inside ``(0, outer_period)`` (or ``[0, outer_period)`` when
    ``include_wrap`` is True).
    """

    outer_offset: Node
    outer_period: Node
    inner_offset: Node
    inner_period: Node
    outer_offset_derivs: Mapping[str, Node]
    outer_period_derivs: Mapping[str, Node]
    inner_offset_derivs: Mapping[str, Node]
    inner_period_derivs: Mapping[str, Node]
    outer_offset_clock_derivs: Mapping[int, Node]
    outer_period_clock_derivs: Mapping[int, Node]
    inner_offset_clock_derivs: Mapping[int, Node]
    inner_period_clock_derivs: Mapping[int, Node]
    include_wrap: bool = True
    guard: Node | None = None
    time_guard: Node | None = None
    touch: bool = False
    label: str = ""


@dataclass(frozen=True)
class NumericalBracket:
    """A D11(b) condition with no closed form whose crossings on ``(t_ref, t_end]``
    are all bracketed by ``turning_schedule`` (the zeros of ``dg/dt``) and
    ``poles`` (any finite singularities or domain edges), then solved to the
    double numerically in C++ ExprTk before each run.

    ``residual``, ``dg_dt``, ``dg_dp[p]``, and ``dg_dx[i]`` are trees in
    ``Time()`` (representing ``t`` when ``uses_dt`` is False, or ``dt = t - t_ref``
    when ``uses_dt`` is True; when ``uses_shift`` is True, ``bngsim_scan_shift_``
    holds ``t_ref``). At a solved crossing ``t*``, ``dT/dp = -dg_dp(t*) / dg_dt(t*)``
    and ``dT/dx_i = -dg_dx[i](t*) / dg_dt(t*)``.
    """

    residual: Node
    dg_dt: Node
    dg_dp: Mapping[str, Node]
    dg_dx: Mapping[int, Node]
    uses_dt: bool
    uses_shift: bool
    turning_schedule: SwitchSchedule | None
    poles: tuple[CrossingTerm, ...] = ()
    guard: Node | None = None
    time_guard: Node | None = None
    label: str = ""


@dataclass(frozen=True)
class SwitchSchedule:
    """The crossing schedule of one time or clock switch from :class:`SwitchTable`.

    ``turns``, where the residual has several pieces, is the whole condition at a time:
    a crossing whose own guard fails stands if the condition changes there all the same
    (:func:`_turns_within`). A piece that ends or begins at ``T`` may be shut at ``T``
    itself, as the second of ``max(0, t - T)`` is.
    """

    switch_id: int
    surface_id: int
    where: str
    owner: str
    construct: str
    reads: str
    kind: str
    surfaces: str
    holds: str
    in_rhs: bool
    clocks: frozenset[int]
    names: frozenset[str]
    form: str
    terms: tuple[CrossingTerm, ...] = ()
    periodic: tuple[PeriodicFamily, ...] = ()
    trig_int: tuple[PeriodicTrigIntFamily, ...] = ()
    nested_floor: tuple[NestedFloorFamily, ...] = ()
    sub_periodic: tuple[SubPeriodicFamily, ...] = ()
    numerical: tuple[NumericalBracket, ...] = ()
    root_residual: Node | None = None
    reason: str = ""
    turns: Node | None = None


@dataclass(frozen=True)
class SmoothPulseSchedule:
    """A smooth narrow bump of time or clocks (#1286): ``exp(q)`` with ``q``
    quadratic and negative leading coefficient, or ``cosh(u)``/``tanh(u)`` with
    ``u`` affine. Places a stop at ``centre`` (or ``t_end`` if the bump's rise
    enters ``t_end``), flipping no branch. Every other smooth function of time and
    clocks is a :class:`~bngsim._smooth_terms.SmoothTerm`."""

    owner: str
    kind: str  # "gaussian" or "hyperbolic"
    centre: Node
    width: Node
    reach: Node
    guard: Node
    clocks: frozenset[int]
    names: frozenset[str]


@dataclass(frozen=True)
class EventMoves:
    """Which clocks, switch schedules, and smooth-pulse stops an event moves
    when it fires (for phase 3.9, #2056). ``pulses`` counts the schedule's
    ``pulses``, and after them its ``terms``."""

    event_index: int
    event_id: str
    assigned_species: frozenset[int]
    clocks: tuple[int, ...]
    switches: tuple[int, ...]
    pulses: tuple[int, ...]


@dataclass(frozen=True)
class ScheduledCrossing:
    """One numerically evaluated crossing in ``(t_start, t_end]``."""

    time: float
    switch_id: int
    surface_id: int
    kind: str
    reads: str
    where: str
    touch: bool
    derivs: Mapping[str, float]
    clock_derivs: Mapping[int, float]
    total_derivs: Mapping[str, float]
    clocks: frozenset[int]
    # The parameters asked for whose columns this time has no derivative in:
    # its one-sided derivatives differ there (`_tie_columns`). Worked out
    # only where `sens_params` are given.
    kinks: frozenset[str] = frozenset()
    # Where the crossing's own guard fails and the condition turns all the same,
    # how near it does (`_turns_within`); 0 elsewhere.
    turns_within: float = 0.0
    # Whether arithmetic may have rounded the time: that of a wave, or of a period of 0.1,
    # but not that of a period of 24.
    rounded: bool = False
    # How many parts of the switch cross at this very time (`_dedup_switch_crossings`).
    parts: int = 1


@dataclass(frozen=True)
class OverBudget:
    """A periodic switch whose crossings in ``(t_start, t_end]`` exceed the
    per-run stop budget, or, with no ``switch_id``, a smooth function of the
    time or of clocks whose pulses do."""

    switch_id: int | None
    owner: str
    estimated_count: int
    min_gap: float | None


@dataclass(frozen=True)
class EvaluatedSchedule:
    """Numeric evaluation of a :class:`CrossingSchedule` on ``(t_start, t_end]``."""

    crossings: tuple[ScheduledCrossing, ...]
    pulses: tuple[float, ...]
    root_on_t: tuple[int, ...]
    over_budget: tuple[OverBudget, ...] = ()


@dataclass(frozen=True)
class CrossingSchedule:
    """The complete crossing schedule of a model, worked out once per model."""

    table: SwitchTable
    clocks: Mapping[int, ClockTrajectory]
    switches: tuple[SwitchSchedule, ...]
    by_switch: Mapping[int, SwitchSchedule]
    pulses: tuple[SmoothPulseSchedule, ...]
    terms: tuple[SmoothTerm, ...]
    event_moves: tuple[EventMoves, ...]
    root_on_t: tuple[int, ...]
    derived_params: Mapping[str, Node]
    ic_derivs: Mapping[int, Mapping[str, Node]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    _expr_cache: dict[int, tuple[Node, str]] = field(
        default_factory=dict, repr=False, compare=False
    )

    @property
    def has_pulse_stops(self) -> bool:
        """Whether a run may stop where a smooth function of time or clocks moves."""
        return bool(self.pulses or self.terms)

    def moved_by(self, event_index: int) -> EventMoves:
        return self.event_moves[event_index]

    def all_trees(self) -> Iterator[tuple[str, Node]]:
        """Yield ``(label, node)`` for every expression tree stored in this schedule."""
        for idx, clk in sorted(self.clocks.items()):
            yield (f"clock[{idx}].rate", clk.rate)
        for sw in self.switches:
            yield from _iter_switch_trees(sw, f"switch[{sw.switch_id}]")
        for i, p in enumerate(self.pulses):
            yield (f"pulse[{i}].centre", p.centre)
            yield (f"pulse[{i}].width", p.width)
            yield (f"pulse[{i}].reach", p.reach)
            yield (f"pulse[{i}].guard", p.guard)
        for i, term in enumerate(self.terms):
            for name in sorted(term.reads):
                yield (f"term[{i}].{name}", _leaf(name))
        for sp_i, dmap in sorted(self.ic_derivs.items()):
            for pname, node in sorted(dmap.items()):
                yield (f"ic_deriv[{sp_i}][{pname}]", node)

    def _text(self, node: Node) -> str:
        key = id(node)
        hit = self._expr_cache.get(key)
        if hit is not None and hit[0] is node:
            return hit[1]
        text = to_exprtk(node)
        if len(self._expr_cache) < 65536:
            self._expr_cache[key] = (node, text)
        return text

    def evaluate(
        self,
        model,
        t_start: float,
        t_end: float,
        *,
        t_ref: float | None = None,
        state: Sequence[float] | None = None,
        sens_params: Sequence[str] | None = None,
        include_non_rhs: bool = False,
        include_triggers: bool = True,
        include_touches: bool | None = None,
        stop_budget: int = _STOP_BUDGET,
        switch_ids: frozenset[int] | None = None,
        pulses_since: float | None = None,
        include_pulses: bool = True,
    ) -> EvaluatedSchedule:
        """Evaluate every scheduled crossing and smooth pulse on ``(t_start, t_end]``
        numerically in C++ ExprTk at ``model``'s live parameter values and state.
        ``switch_ids`` limits the crossings and the budget's overruns to those
        switches: each switch is evaluated on its own, so theirs are as they are
        without it. ``pulses_since``: the start of the run this is a part of, where
        that is not ``t_start``, so that each part has the run's own pulse stops.

        Performs zero symbolic work and never imports SymPy.
        """
        return _evaluate_schedule(
            self,
            model,
            float(t_start),
            float(t_end),
            t_ref=float(t_start if t_ref is None else t_ref),
            state=state,
            sens_params=sens_params,
            include_non_rhs=include_non_rhs,
            include_triggers=include_triggers,
            include_touches=include_touches,
            stop_budget=stop_budget,
            switch_ids=switch_ids,
            pulses_since=float(t_start if pulses_since is None else pulses_since),
            include_pulses=include_pulses,
        )

    def clock_rates(
        self, model, t_ref: float, state: Sequence[float] | None = None
    ) -> dict[int, float]:
        """Each made clock's rate ``r_i`` at ``(t_ref, state)``, by species
        index, in stored species units: from there the clock follows
        ``x_i(t) = x_i(t_ref) + r_i · (t − t_ref)`` until an event moves it
        (contract D7). A held clock's rate is 0, and it is left out.

        Evaluated in C++ ExprTk at ``model``'s live parameter values, as
        :meth:`evaluate` is: a rate that reads a held clock reads it at
        ``state`` (the live state where ``state`` is None)."""
        made = [(i, c.rate) for i, c in sorted(self.clocks.items()) if c.made]
        if not made:
            return {}
        core = getattr(model, "_core", model)
        t_ref = float(t_ref)
        before = _read_at(self, core, t_ref, state)
        try:
            ev = _ExprTkEval(self, core, t_ref)
            return {i: ev.scalar(rate) for i, rate in made}
        finally:
            if before is not None:
                core._evaluate_at(*before)


def _iter_switch_trees(sw: SwitchSchedule, prefix: str) -> Iterator[tuple[str, Node]]:
    if sw.turns is not None:
        yield (f"{prefix}.turns", sw.turns)
    for i, term in enumerate(sw.terms):
        yield (f"{prefix}.term[{i}].time", term.time)
        if term.guard is not None:
            yield (f"{prefix}.term[{i}].guard", term.guard)
        for p, d in sorted(term.derivs.items()):
            yield (f"{prefix}.term[{i}].d_{p}", d)
        for c, d in sorted(term.clock_derivs.items()):
            yield (f"{prefix}.term[{i}].dx_{c}", d)
    for i, fam in enumerate(sw.periodic):
        yield (f"{prefix}.periodic[{i}].offset", fam.offset)
        yield (f"{prefix}.periodic[{i}].period", fam.period)
        if fam.guard is not None:
            yield (f"{prefix}.periodic[{i}].guard", fam.guard)
        if fam.time_guard is not None:
            yield (f"{prefix}.periodic[{i}].time_guard", fam.time_guard)
        for p, d in sorted(fam.offset_derivs.items()):
            yield (f"{prefix}.periodic[{i}].doffset_{p}", d)
        for p, d in sorted(fam.period_derivs.items()):
            yield (f"{prefix}.periodic[{i}].dperiod_{p}", d)
        for c, d in sorted(fam.offset_clock_derivs.items()):
            yield (f"{prefix}.periodic[{i}].doffset_x{c}", d)
        for c, d in sorted(fam.period_clock_derivs.items()):
            yield (f"{prefix}.periodic[{i}].dperiod_x{c}", d)
    for i, tf in enumerate(sw.trig_int):
        for fname in ("amp", "omega", "phi", "shift"):
            yield (f"{prefix}.trig_int[{i}].{fname}", getattr(tf, fname))
            for p, d in sorted(getattr(tf, f"{fname}_derivs").items()):
                yield (f"{prefix}.trig_int[{i}].d{fname}_{p}", d)
            for c, d in sorted(getattr(tf, f"{fname}_clock_derivs").items()):
                yield (f"{prefix}.trig_int[{i}].d{fname}_x{c}", d)
        if tf.guard is not None:
            yield (f"{prefix}.trig_int[{i}].guard", tf.guard)
        if tf.time_guard is not None:
            yield (f"{prefix}.trig_int[{i}].time_guard", tf.time_guard)
    for i, nf in enumerate(sw.nested_floor):
        for fname in ("inner_offset", "inner_period", "outer_offset", "outer_period"):
            yield (f"{prefix}.nested_floor[{i}].{fname}", getattr(nf, fname))
        for p, d in sorted(nf.inner_offset_derivs.items()):
            yield (f"{prefix}.nested_floor[{i}].dio_{p}", d)
        for p, d in sorted(nf.inner_period_derivs.items()):
            yield (f"{prefix}.nested_floor[{i}].dip_{p}", d)
        for c, d in sorted(nf.inner_offset_clock_derivs.items()):
            yield (f"{prefix}.nested_floor[{i}].dio_x{c}", d)
        for c, d in sorted(nf.inner_period_clock_derivs.items()):
            yield (f"{prefix}.nested_floor[{i}].dip_x{c}", d)
        if nf.guard is not None:
            yield (f"{prefix}.nested_floor[{i}].guard", nf.guard)
    for i, spf in enumerate(sw.sub_periodic):
        for fname in ("outer_offset", "outer_period", "inner_offset", "inner_period"):
            yield (f"{prefix}.sub_periodic[{i}].{fname}", getattr(spf, fname))
            for p, d in sorted(getattr(spf, f"{fname}_derivs").items()):
                yield (f"{prefix}.sub_periodic[{i}].d{fname}_{p}", d)
            for c, d in sorted(getattr(spf, f"{fname}_clock_derivs").items()):
                yield (f"{prefix}.sub_periodic[{i}].d{fname}_x{c}", d)
        if spf.guard is not None:
            yield (f"{prefix}.sub_periodic[{i}].guard", spf.guard)
        if spf.time_guard is not None:
            yield (f"{prefix}.sub_periodic[{i}].time_guard", spf.time_guard)
    for i, nb in enumerate(sw.numerical):
        yield (f"{prefix}.num[{i}].residual", nb.residual)
        yield (f"{prefix}.num[{i}].dg_dt", nb.dg_dt)
        for p, d in sorted(nb.dg_dp.items()):
            yield (f"{prefix}.num[{i}].dg_d{p}", d)
        for c, d in sorted(nb.dg_dx.items()):
            yield (f"{prefix}.num[{i}].dg_dx{c}", d)
        if nb.guard is not None:
            yield (f"{prefix}.num[{i}].guard", nb.guard)
        if nb.time_guard is not None:
            yield (f"{prefix}.num[{i}].time_guard", nb.time_guard)
        for j, pole in enumerate(nb.poles):
            yield (f"{prefix}.num[{i}].pole[{j}].time", pole.time)
            if pole.guard is not None:
                yield (f"{prefix}.num[{i}].pole[{j}].guard", pole.guard)
        if nb.turning_schedule is not None:
            yield from _iter_switch_trees(nb.turning_schedule, f"{prefix}.num[{i}].turn")
    if sw.root_residual is not None:
        yield (f"{prefix}.root_residual", sw.root_residual)


# ─── Smart Node constructors & algebraic simplification ───────────────────────


def _const_val(n: Node) -> float | None:
    """Numeric value of a literal ``Num`` or negated literal ``Neg(Num)``."""
    if isinstance(n, Num):
        return n.value
    if isinstance(n, Neg) and isinstance(n.operand, Num):
        return -n.operand.value
    return None


def _is_num(n: Node, val: float | None = None) -> bool:
    v = _const_val(n)
    if v is None:
        return False
    return True if val is None else v == val


def _num(val: float) -> Node:
    if val == 0.0:
        return _ZERO
    if val < 0.0:
        return Neg(_num(-val))
    if val == 1.0:
        return _ONE
    if val == 2.0:
        return _TWO
    if val == 0.5:
        return _HALF
    if math.isfinite(val) and val == int(val) and val < 1e15:
        return Num(str(int(val)))
    return Num(repr(float(val)))


def _neg(a: Node) -> Node:
    v = _const_val(a)
    if v is not None:
        return _num(-v)
    if isinstance(a, Neg):
        return a.operand
    if isinstance(a, Arith) and a.op == "-":
        return Arith("-", a.right, a.left)
    return Neg(a)


def _add(a: Node, b: Node) -> Node:
    va, vb = _const_val(a), _const_val(b)
    if va == 0.0:
        return b
    if vb == 0.0:
        return a
    if va is not None and vb is not None:
        res = va + vb
        if math.isfinite(res):
            return _num(res)
    if isinstance(b, Neg):
        return _sub(a, b.operand)
    if isinstance(a, Neg):
        return _sub(b, a.operand)
    if a == _neg(b):
        return _ZERO
    if a == b:
        return _mul(_TWO, a)
    return Arith("+", a, b)


def _sub(a: Node, b: Node) -> Node:
    va, vb = _const_val(a), _const_val(b)
    if vb == 0.0:
        return a
    if va == 0.0:
        return _neg(b)
    if va is not None and vb is not None:
        res = va - vb
        if math.isfinite(res):
            return _num(res)
    if isinstance(b, Neg):
        return _add(a, b.operand)
    if a == b:
        return _ZERO
    return Arith("-", a, b)


def _mul(a: Node, b: Node) -> Node:
    va, vb = _const_val(a), _const_val(b)
    if va == 0.0 or vb == 0.0:
        return _ZERO
    if va == 1.0:
        return b
    if vb == 1.0:
        return a
    if va == -1.0:
        return _neg(b)
    if vb == -1.0:
        return _neg(a)
    if va is not None and vb is not None:
        res = va * vb
        if math.isfinite(res):
            return _num(res)
    if isinstance(a, Neg) and isinstance(b, Neg):
        return _mul(a.operand, b.operand)
    if isinstance(a, Neg):
        return _neg(_mul(a.operand, b))
    if isinstance(b, Neg):
        return _neg(_mul(a, b.operand))
    # Cancel (x / y) * y -> x or y * (x / y) -> x
    if isinstance(a, Arith) and a.op == "/" and a.right == b:
        return a.left
    if isinstance(b, Arith) and b.op == "/" and b.right == a:
        return b.left
    return Arith("*", a, b)


def _mul_cancel(a: Node, factor: Node) -> Node | None:
    """Iteratively multiply ``a`` by ``factor`` distributing over ``+``/``-``/``Neg``/``*``
    if doing so cancels at least one division by ``factor``; else ``None``."""

    def combine(n: Node, kids: list[Node | None]) -> Node | None:
        if isinstance(n, Arith) and n.op == "/" and n.right == factor:
            return n.left
        if isinstance(n, Neg):
            sub = kids[0]
            return None if sub is None else _neg(sub)
        if isinstance(n, Arith) and n.op in ("+", "-"):
            lc, rc = kids[0], kids[1]
            if lc is None and rc is None:
                return None
            left = lc if lc is not None else _mul(n.left, factor)
            right = rc if rc is not None else _mul(n.right, factor)
            return _add(left, right) if n.op == "+" else _sub(left, right)
        if isinstance(n, Arith) and n.op == "*":
            lc, rc = kids[0], kids[1]
            if lc is not None:
                return _mul(lc, n.right)
            if rc is not None:
                return _mul(n.left, rc)
        return None

    return cast(Node | None, fold(a, combine))


def _div(a: Node, b: Node) -> Node:
    va, vb = _const_val(a), _const_val(b)
    if va == 0.0:
        return _ZERO
    if vb == 1.0:
        return a
    if vb == -1.0:
        return _neg(a)
    if isinstance(a, Neg) and isinstance(b, Neg):
        return _div(a.operand, b.operand)
    if isinstance(a, Neg):
        return _neg(_div(a.operand, b))
    if isinstance(b, Neg):
        return _neg(_div(a, b.operand))
    if a == b:
        return _ONE
    if isinstance(a, Arith) and a.op == "*":
        if a.right == b:
            return a.left
        if a.left == b:
            return a.right
    # Clear common denominator: (p + q/d) / (r/d) -> (p*d + q) / r.
    if isinstance(b, Arith) and b.op == "/":
        cancelled = _mul_cancel(a, b.right)
        if cancelled is not None:
            return _div(cancelled, b.left)
        if _is_num(b.left, 1.0):
            return _mul(a, b.right)
    # Cancel common factor in (k * x) / (k * y) -> x / y
    if isinstance(a, Arith) and a.op == "*" and isinstance(b, Arith) and b.op == "*":
        if a.left == b.left:
            return _div(a.right, b.right)
        if a.right == b.right:
            return _div(a.left, b.left)
        if a.left == b.right:
            return _div(a.right, b.left)
        if a.right == b.left:
            return _div(a.left, b.right)
    # Cancel common numeric factor in (c1 * x) / c2 or x / (c2 * y)
    if isinstance(a, Arith) and a.op == "/" and a.left == b:
        return _div(_ONE, a.right)
    return Arith("/", a, b)


def _pow(a: Node, b: Node) -> Node:
    va, vb = _const_val(a), _const_val(b)
    if vb == 0.0:
        return _ONE
    if vb == 1.0:
        return a
    if va == 1.0:
        return _ONE
    if va == 0.0 and vb is not None and vb > 0.0:
        return _ZERO
    return Arith("^", a, b)


def _func(name: str, *args: Node) -> Func:
    return Func(name, args)


def _and(a: Node | None, b: Node | None) -> Node | None:
    if a is None:
        return b
    if b is None:
        return a
    if a == b:
        return a
    return Logic("and", a, b)


def _or(a: Node, b: Node) -> Node:
    if a == b:
        return a
    return Logic("or", a, b)


def _not(a: Node) -> Node:
    if isinstance(a, Func) and a.name == "not" and len(a.args) == 1:
        return a.args[0]
    if isinstance(a, Compare):
        inv = {">": "<=", ">=": "<", "<": ">=", "<=": ">", "==": "!=", "!=": "=="}
        return Compare(inv[a.op], a.left, a.right)
    return Func("not", (a,))


# ─── Iterative tree utilities ─────────────────────────────────────────────────


def _contains_sym(node: Node, target: str) -> bool:
    """Whether ``node`` contains ``Sym(target)`` (iterative)."""
    return any(
        (isinstance(n, Sym) or (isinstance(n, Call) and not n.args)) and n.name == target
        for n in walk_shared(node)
    )


def _contains_time(node: Node) -> bool:
    return any(isinstance(n, Time) for n in walk_shared(node))


def _sym_names(node: Node) -> set[str]:
    """Every ``Sym`` and 0-arg ``Call`` name read by ``node`` (iterative)."""
    return {
        n.name
        for n in walk_shared(node)
        if isinstance(n, Sym) or (isinstance(n, Call) and not n.args)
    }


def _subst(
    node: Node,
    mapping: Mapping[str, Node],
    *,
    time_repl: Node | None = None,
) -> Node:
    """Iterative substitution of ``Sym`` / 0-arg ``Call`` and optionally ``Time``."""
    if not mapping and time_repl is None:
        return node

    def combine(n: Node, kids: list[Node]) -> Node:
        if isinstance(n, Sym):
            return mapping.get(n.name, n)
        if isinstance(n, Call) and not n.args:
            return mapping.get(n.name, n)
        if isinstance(n, Time) and time_repl is not None:
            return time_repl
        if not kids:
            return n
        return _rebuild(n, kids)

    return cast(Node, fold_shared(node, combine))


def _rebuild(n: Node, kids: list[Node]) -> Node:
    """Rebuild ``n`` with transformed children ``kids``."""
    if isinstance(n, Neg):
        return _neg(kids[0])
    if isinstance(n, Arith):
        if n.op == "+":
            return _add(kids[0], kids[1])
        if n.op == "-":
            return _sub(kids[0], kids[1])
        if n.op == "*":
            return _mul(kids[0], kids[1])
        if n.op == "/":
            return _div(kids[0], kids[1])
        if n.op == "^":
            return _pow(kids[0], kids[1])
        return Arith(n.op, kids[0], kids[1])
    if isinstance(n, Compare):
        return Compare(n.op, kids[0], kids[1])
    if isinstance(n, Logic):
        return Logic(n.op, kids[0], kids[1])
    if isinstance(n, If):
        return If(kids[0], kids[1], kids[2])
    if isinstance(n, Func):
        return Func(n.name, tuple(kids))
    if isinstance(n, Call):
        return Call(n.name, tuple(kids))
    if isinstance(n, Delay):
        return Delay(kids[0], kids[1])
    if isinstance(n, TableFunction):
        new_idx = kids[0] if (kids and isinstance(kids[0], (Sym, Call, Time))) else n.index
        return TableFunction(new_idx, n.file, n.xs, n.ys, n.method)
    return n


_RECIPROCAL_OF = {"sec": "cos", "csc": "sin", "cot": "tan"}


def _normalize_node(node: Node) -> Node:
    """Normalize syntactic variants so downstream algebra has one canonical shape:
    - ``pow(a, b)`` -> ``Arith('^', a, b)``
    - ``ln(u)`` -> ``Func('log', (u,))``
    - ``Const('true')`` / ``Const('false')`` -> ``1`` / ``0`` (C-printable!)
    - ``sum``/``mul``/``avg`` -> arithmetic
    - ``sec(u)`` -> ``1/cos(u)``, and ``csc`` and ``cot`` likewise, whose sign
      changes at each pole the division's schedule finds
    - an exponent written as arithmetic, ``u^(1/2)`` -> ``u^0.5``
    - ``equal(a, b)`` / ``not_equal(a, b)`` kept as-is (handled elsewhere)
    """

    def combine(n: Node, kids: list[Node]) -> Node:
        if isinstance(n, Const):
            if n.name == "true":
                return _ONE
            if n.name == "false":
                return _ZERO
            return n
        if isinstance(n, Func):
            if n.name == "pow" and len(kids) == 2:
                return _pow(kids[0], kids[1])
            if n.name == "ln" and len(kids) == 1:
                return Func("log", (kids[0],))
            if n.name in _RECIPROCAL_OF and len(kids) == 1:
                return _div(_ONE, _func(_RECIPROCAL_OF[n.name], kids[0]))
            if n.name == "sum" and kids:
                acc = kids[0]
                for k in kids[1:]:
                    acc = _add(acc, k)
                return acc
            if n.name == "mul" and kids:
                acc = kids[0]
                for k in kids[1:]:
                    acc = _mul(acc, k)
                return acc
            if n.name == "avg" and kids:
                acc = kids[0]
                for k in kids[1:]:
                    acc = _add(acc, k)
                return _div(acc, _num(float(len(kids))))
            if n.name == "deg2rad" and len(kids) == 1:
                return _mul(kids[0], _div(_PI, _num(180.0)))
            if n.name == "rad2deg" and len(kids) == 1:
                return _mul(kids[0], _div(_num(180.0), _PI))
            if n.name == "deg2grad" and len(kids) == 1:
                return _mul(kids[0], _div(_num(10.0), _num(9.0)))
            if n.name == "grad2deg" and len(kids) == 1:
                return _mul(kids[0], _div(_num(9.0), _num(10.0)))
            return Func(n.name, tuple(kids))
        if isinstance(n, Logic):
            a_k, b_k = kids[0], kids[1]
            if n.op == "xor":
                return Logic("or", Logic("and", a_k, _not(b_k)), Logic("and", _not(a_k), b_k))
            if n.op == "nand":
                return _not(Logic("and", a_k, b_k))
            if n.op == "nor":
                return _not(Logic("or", a_k, b_k))
            if n.op == "xnor":
                return Logic("or", Logic("and", a_k, b_k), Logic("and", _not(a_k), _not(b_k)))
            return Logic(n.op, a_k, b_k)
        if not kids:
            return n
        if isinstance(n, Arith) and n.op == "^" and (e := _number(kids[1])) is not None:
            return Arith("^", kids[0], _num(e))
        return _rebuild(n, kids)

    return cast(Node, fold_shared(node, combine))


def _inline_names(
    node: Node,
    bodies: Mapping[str, Node],
    *,
    skip: frozenset[str] = frozenset(),
) -> Node:
    """Iteratively inline every symbol in ``bodies`` (except ``skip``), guarding
    against cycles."""
    if not bodies:
        return node
    # Pre-inline each body in topological order? Safer and simpler: memoized DFS
    # with explicit stack over names reachable from `node`, then one `_subst`!
    needed = _sym_names(node) & bodies.keys() - skip
    if not needed:
        return node

    resolved: dict[str, Node] = {}
    visiting: set[str] = set()
    stack: list[tuple[str, bool]] = [(name, False) for name in sorted(needed)]
    while stack:
        name, ready = stack.pop()
        if name in resolved:
            continue
        if ready:
            visiting.discard(name)
            resolved[name] = _subst(bodies[name], resolved)
            continue
        if name in visiting:
            # Cycle: leave symbol un-inlined.
            resolved[name] = Sym(name)
            continue
        visiting.add(name)
        stack.append((name, True))
        deps = _sym_names(bodies[name]) & bodies.keys() - skip
        for dep in sorted(deps):
            if dep not in resolved:
                stack.append((dep, False))
    return _subst(node, resolved)


# ─── Iterative symbolic differentiation on expression trees ──────────────────


def _diff_pow(a: Node, b: Node, da: Node, db: Node) -> tuple[Node, Node]:
    val = _pow(a, b)
    if _is_num(da, 0.0) and _is_num(db, 0.0):
        return val, _ZERO
    if _is_num(db, 0.0):
        if _is_num(b, 0.0):
            return _ONE, _ZERO
        if _is_num(b, 1.0):
            return a, da
        if _is_num(b, 2.0):
            return val, _mul(_mul(_TWO, a), da)
        if _is_num(b, 0.5):
            return val, _div(da, _mul(_TWO, _func("sqrt", a)))
        if _is_num(b, -1.0):
            return val, _neg(_div(da, _pow(a, _TWO)))
        return val, _mul(_mul(b, _pow(a, _sub(b, _ONE))), da)
    if _is_num(da, 0.0):
        return val, _mul(_mul(val, _func("log", a)), db)
    term1 = _mul(db, _func("log", a))
    term2 = _div(_mul(b, da), a)
    return val, _mul(val, _add(term1, term2))


def _try_diff(node: Node, var: str) -> Node | None:
    """Exact symbolic derivative ``d(node)/d(var)`` as a simplified expression
    tree (iterative; never recurses on deep trees).

    Returns ``None`` if ``node`` depends on ``var`` through an unsupported or
    non-differentiable construct (e.g., ``tgamma``, ``TableFunction``, ``Delay``).
    """
    if not _contains_sym(node, var):
        return _ZERO

    # Bottom-up via `fold`: each node returns `(val, deriv | None)`.
    def combine(n: Node, kids: list[tuple[Node, Node | None]]) -> tuple[Node, Node | None]:
        if isinstance(n, (Num, Const, Time)):
            return n, _ZERO
        if isinstance(n, Sym):
            return n, _ONE if n.name == var else _ZERO
        if isinstance(n, Call) and not n.args:
            return n, _ONE if n.name == var else _ZERO
        if isinstance(n, (TableFunction, Delay, Call)):
            vals = [v for v, _ in kids]
            rebuilt = _rebuild(n, vals) if kids else n
            if any(dv is None or not _is_num(dv, 0.0) for _, dv in kids):
                return rebuilt, None
            return rebuilt, _ZERO
        if isinstance(n, Neg):
            v, dv = kids[0]
            return _neg(v), None if dv is None else _neg(dv)
        if isinstance(n, Arith):
            (a, da), (b, db) = kids[0], kids[1]
            if da is None or db is None:
                return _rebuild(n, [a, b]), None
            if n.op == "+":
                return _add(a, b), _add(da, db)
            if n.op == "-":
                return _sub(a, b), _sub(da, db)
            if n.op == "*":
                return _mul(a, b), _add(_mul(da, b), _mul(a, db))
            if n.op == "/":
                if _is_num(db, 0.0):
                    return _div(a, b), _div(da, b)
                num = _sub(_mul(da, b), _mul(a, db))
                return _div(a, b), _div(num, _pow(b, _TWO))
            if n.op == "^":
                return _diff_pow(a, b, da, db)
            if n.op == "%":
                val = Arith("%", a, b)
                if _is_num(db, 0.0):
                    return val, da
                return val, _sub(da, _mul(_func("trunc", _div(a, b)), db))
            return Arith(n.op, a, b), None
        if isinstance(n, If):
            (c, _), (a, da), (b, db) = kids[0], kids[1], kids[2]
            if_val: Node = If(c, a, b)
            if da is None or db is None:
                return if_val, None
            if da == db:
                return if_val, da
            return if_val, If(c, da, db)
        if isinstance(n, (Compare, Logic)):
            return _rebuild(n, [v for v, _ in kids]), _ZERO
        if isinstance(n, Func):
            vals = [v for v, _ in kids]
            derivs_opt = [dv for _, dv in kids]
            fn_val: Node = Func(n.name, tuple(vals))
            if any(dv is None for dv in derivs_opt):
                return fn_val, None
            derivs = [dv for dv in derivs_opt if dv is not None]
            if all(_is_num(dv, 0.0) for dv in derivs):
                return fn_val, _ZERO
            return fn_val, _diff_func(n.name, vals, derivs)
        return n, None

    _, d = cast(tuple[Node, Node | None], fold(node, combine))
    return d


def _diff(node: Node, var: str) -> Node:
    """Exact symbolic derivative ``d(node)/d(var)`` (returns ``_ZERO`` if
    non-differentiable; use :func:`_try_diff` when exactness is required)."""
    d = _try_diff(node, var)
    return _ZERO if d is None else d


def _diff_func(name: str, vals: list[Node], derivs: list[Node]) -> Node | None:
    """Derivative of built-in ``name(vals)`` given ``derivs``."""
    if len(vals) == 1:
        u, du = vals[0], derivs[0]
        if name == "sin":
            return _mul(_func("cos", u), du)
        if name == "cos":
            return _mul(_neg(_func("sin", u)), du)
        if name == "tan":
            return _div(du, _pow(_func("cos", u), _TWO))
        if name == "cot":
            return _neg(_div(du, _pow(_func("sin", u), _TWO)))
        if name == "sec":
            return _mul(_mul(_func("sec", u), _func("tan", u)), du)
        if name == "csc":
            return _neg(_mul(_mul(_func("csc", u), _func("cot", u)), du))
        if name == "asin":
            return _div(du, _func("sqrt", _sub(_ONE, _pow(u, _TWO))))
        if name == "acos":
            return _neg(_div(du, _func("sqrt", _sub(_ONE, _pow(u, _TWO)))))
        if name == "atan":
            return _div(du, _add(_ONE, _pow(u, _TWO)))
        if name == "sinh":
            return _mul(_func("cosh", u), du)
        if name == "cosh":
            return _mul(_func("sinh", u), du)
        if name == "tanh":
            return _mul(_sub(_ONE, _pow(_func("tanh", u), _TWO)), du)
        if name == "asinh":
            return _div(du, _func("sqrt", _add(_pow(u, _TWO), _ONE)))
        if name == "acosh":
            return _div(du, _func("sqrt", _sub(_pow(u, _TWO), _ONE)))
        if name == "atanh":
            return _div(du, _sub(_ONE, _pow(u, _TWO)))
        if name in ("exp", "expm1"):
            return _mul(_func("exp", u), du)
        if name in ("log", "ln"):
            return _div(du, u)
        if name == "log1p":
            return _div(du, _add(_ONE, u))
        if name == "log10":
            return _div(du, _mul(u, _func("log", _num(10.0))))
        if name == "log2":
            return _div(du, _mul(u, _func("log", _TWO)))
        if name == "sqrt":
            return _div(du, _mul(_TWO, _func("sqrt", u)))
        if name == "abs":
            return _mul(_func("sgn", u), du)
        if name == "erf":
            return _mul(
                _mul(_div(_TWO, _func("sqrt", _PI)), _func("exp", _neg(_pow(u, _TWO)))), du
            )
        if name == "erfc":
            return _neg(
                _mul(_mul(_div(_TWO, _func("sqrt", _PI)), _func("exp", _neg(_pow(u, _TWO)))), du)
            )
        if name == "ncdf":
            return _mul(
                _div(_func("exp", _neg(_div(_pow(u, _TWO), _TWO))), _func("sqrt", _TWO_PI)),
                du,
            )
        if name == "frac":
            return du
        if name in ("floor", "ceil", "trunc", "round", "rint", "sgn", "sign", "not"):
            return _ZERO
        if name == "sinc":
            # sinc(u) = sin(u)/u -> (u*cos(u) - sin(u)) / u^2
            return _mul(
                If(
                    Compare("==", u, _ZERO),
                    _ZERO,
                    _div(_sub(_mul(u, _func("cos", u)), _func("sin", u)), _pow(u, _TWO)),
                ),
                du,
            )
    if len(vals) == 2:
        a, b = vals
        da, db = derivs
        if name == "atan2":
            # d(atan2(a, b)) = (b*da - a*db) / (a^2 + b^2)
            return _div(_sub(_mul(b, da), _mul(a, db)), _add(_pow(a, _TWO), _pow(b, _TWO)))
        if name == "hypot":
            return _div(_add(_mul(a, da), _mul(b, db)), _func("hypot", a, b))
        if name == "root":
            # root(a, b): for constant integer b (e.g. cube root),
            # d/da root(a, n) = 1 / (n * root(a, n)^(n-1)), safe for a < 0 too!
            if _is_num(db, 0.0):
                b_val = _const_val(b)
                if b_val is not None and b_val == int(b_val) and b_val >= 2:
                    n_int = int(b_val)
                    r = _func("root", a, b)
                    return _div(da, _mul(b, _pow(r, _num(float(n_int - 1)))))
                return _div(_mul(_func("root", a, b), da), _mul(b, a))
            # General root(a, b) = a^(1/b)
            r = _func("root", a, b)
            t1 = _div(da, _mul(b, a))
            t2 = _neg(_div(_mul(_func("log", a), db), _pow(b, _TWO)))
            return _mul(r, _add(t1, t2))
        if name == "logn":
            # log(a) / log(b)
            la, lb = _func("log", a), _func("log", b)
            num = _sub(_mul(_div(da, a), lb), _mul(la, _div(db, b)))
            return _div(num, _pow(lb, _TWO))
        if name == "mod":
            if _is_num(db, 0.0):
                return da
            return _sub(da, _mul(_func("trunc", _div(a, b)), db))
        if name == "pow":
            return _diff_pow(a, b, da, db)[1]
        if name in ("equal", "not_equal", "roundn"):
            return _ZERO
    if name in ("max", "min") and vals:
        op = ">=" if name == "max" else "<="
        acc_v, acc_d = vals[0], derivs[0]
        for v, dv in zip(vals[1:], derivs[1:], strict=True):
            cond = Compare(op, acc_v, v)
            acc_d = acc_d if acc_d == dv else If(cond, acc_d, dv)
            acc_v = _func(name, acc_v, v)
        return acc_d
    if name == "clamp" and len(vals) == 3:
        lo, x, hi = vals
        dlo, dx, dhi = derivs
        return If(Compare("<", x, lo), dlo, If(Compare(">", x, hi), dhi, dx))
    if name in ("iclamp", "inrange", "mand", "mor"):
        return _ZERO
    return None


# ─── Polynomial & rational algebra over expression trees ──────────────────────

# A polynomial in _T_VAR is a tuple of coefficient Nodes (c_0, c_1, ..., c_d),
# stripped of trailing _ZERO (the zero polynomial is ()).
_TPoly = tuple[Node, ...]


def _tp_strip(coeffs: list[Node]) -> _TPoly:
    while coeffs and _is_num(coeffs[-1], 0.0):
        coeffs.pop()
    return tuple(coeffs)


def _tp_add(a: _TPoly, b: _TPoly) -> _TPoly:
    n = max(len(a), len(b))
    out = [_add(a[i] if i < len(a) else _ZERO, b[i] if i < len(b) else _ZERO) for i in range(n)]
    return _tp_strip(out)


def _tp_sub(a: _TPoly, b: _TPoly) -> _TPoly:
    n = max(len(a), len(b))
    out = [_sub(a[i] if i < len(a) else _ZERO, b[i] if i < len(b) else _ZERO) for i in range(n)]
    return _tp_strip(out)


def _tp_neg(a: _TPoly) -> _TPoly:
    return tuple(_neg(c) for c in a)


def _tp_mul(a: _TPoly, b: _TPoly, max_deg: int = _MAX_POLY_DEG) -> _TPoly | None:
    if not a or not b:
        return ()
    deg = (len(a) - 1) + (len(b) - 1)
    if deg > max_deg:
        return None
    out: list[Node] = [_ZERO] * (deg + 1)
    for i, ca in enumerate(a):
        if _is_num(ca, 0.0):
            continue
        for j, cb in enumerate(b):
            if _is_num(cb, 0.0):
                continue
            out[i + j] = _add(out[i + j], _mul(ca, cb))
    return _tp_strip(out)


def _tp_pow(base: _TPoly, exp: int, max_deg: int = _MAX_POLY_DEG) -> _TPoly | None:
    if exp == 0:
        return (_ONE,)
    if not base:
        return ()
    if exp == 2 and len(base) == 2:
        c0, c1 = base
        return _tp_strip([_mul(c0, c0), _mul(_TWO, _mul(c0, c1)), _mul(c1, c1)])
    if (len(base) - 1) * exp > max_deg:
        return None
    result: _TPoly = (_ONE,)
    cur = base
    e = exp
    while e > 0:
        if e & 1:
            nxt = _tp_mul(result, cur, max_deg)
            if nxt is None:
                return None
            result = nxt
        e >>= 1
        if e > 0:
            nxt = _tp_mul(cur, cur, max_deg)
            if nxt is None:
                return None
            cur = nxt
    return result


def _as_poly(node: Node, var: str, max_deg: int = _MAX_POLY_DEG) -> _TPoly | None:
    """Write ``node`` as a polynomial in ``var`` of degree at most ``max_deg``,
    or ``None`` if not a polynomial."""

    def combine(n: Node, kids: list[_TPoly | None]) -> _TPoly | None:
        if isinstance(n, (Num, Const, Time)):
            return (n,) if not _is_num(n, 0.0) else ()
        if isinstance(n, Sym):
            if n.name == var:
                return (_ZERO, _ONE)
            return (n,)
        if isinstance(n, Call) and not n.args:
            if n.name == var:
                return (_ZERO, _ONE)
            return (n,)
        if not _contains_sym(n, var):
            return (n,)
        if isinstance(n, Neg):
            return None if kids[0] is None else _tp_neg(kids[0])
        if isinstance(n, Arith):
            a, b = kids[0], kids[1]
            if a is None or b is None:
                return None
            if n.op == "+":
                return _tp_add(a, b)
            if n.op == "-":
                return _tp_sub(a, b)
            if n.op == "*":
                return _tp_mul(a, b, max_deg)
            if n.op == "/":
                if len(b) == 1:
                    return _tp_strip([_div(c, b[0]) for c in a])
                return None
            if n.op == "^":
                if len(b) == 1:
                    v = _const_val(b[0])
                    if (
                        v is not None
                        and math.isfinite(v)
                        and v == int(v)
                        and 0 <= int(v) <= max_deg
                    ):
                        return _tp_pow(a, int(v), max_deg)
                return None
        return None

    return cast(_TPoly | None, fold(node, combine))


def _as_rational(
    node: Node, var: str, max_deg: int = _MAX_POLY_DEG
) -> tuple[_TPoly, _TPoly] | None:
    """Write ``node`` as ``P(var) / Q(var)`` with ``Q`` non-empty, or ``None``."""

    def combine(n: Node, kids: list[tuple[_TPoly, _TPoly] | None]) -> tuple[_TPoly, _TPoly] | None:
        if not _contains_sym(n, var):
            return ((n,) if not _is_num(n, 0.0) else (), (_ONE,))
        if isinstance(n, Sym) and n.name == var:
            return ((_ZERO, _ONE), (_ONE,))
        if isinstance(n, Neg):
            if kids[0] is None:
                return None
            p, q = kids[0]
            return (_tp_neg(p), q)
        if isinstance(n, Arith):
            la, lb = kids[0], kids[1]
            if la is None or lb is None:
                return None
            pa, qa = la
            pb, qb = lb
            if n.op in ("+", "-"):
                if qa == qb:
                    num = _tp_add(pa, pb) if n.op == "+" else _tp_sub(pa, pb)
                    return (num, qa)
                t1 = _tp_mul(pa, qb, max_deg)
                t2 = _tp_mul(pb, qa, max_deg)
                den = _tp_mul(qa, qb, max_deg)
                if t1 is None or t2 is None or den is None:
                    return None
                num = _tp_add(t1, t2) if n.op == "+" else _tp_sub(t1, t2)
                return (num, den)
            if n.op == "*":
                m_num = _tp_mul(pa, pb, max_deg)
                m_den = _tp_mul(qa, qb, max_deg)
                return None if m_num is None or m_den is None else (m_num, m_den)
            if n.op == "/":
                if not pb:
                    return None
                q_num = _tp_mul(pa, qb, max_deg)
                q_den = _tp_mul(qa, pb, max_deg)
                return None if q_num is None or q_den is None else (q_num, q_den)
            if n.op == "^" and len(pb) == 1 and len(qb) == 1:
                vp, vq = _const_val(pb[0]), _const_val(qb[0])
                if vp is not None and vq is not None and vq != 0.0:
                    v = vp / vq
                    if math.isfinite(v) and v == int(v) and abs(int(v)) <= max_deg:
                        e = int(v)
                        if e >= 0:
                            np_ = _tp_pow(pa, e, max_deg)
                            nq = _tp_pow(qa, e, max_deg)
                            return None if np_ is None or nq is None else (np_, nq)
                        np_ = _tp_pow(qa, -e, max_deg)
                        nq = _tp_pow(pa, -e, max_deg)
                        return None if np_ is None or nq is None or not nq else (np_, nq)
        return None

    return cast(tuple[_TPoly, _TPoly] | None, fold(node, combine))


def _poly_to_node(p: _TPoly, var_node: Node) -> Node:
    if not p:
        return _ZERO
    acc: Node = _ZERO
    for deg, c in enumerate(p):
        if _is_num(c, 0.0):
            continue
        if deg == 0:
            term = c
        elif deg == 1:
            term = _mul(c, var_node)
        else:
            term = _mul(c, _pow(var_node, _num(float(deg))))
        acc = _add(acc, term)
    return acc


def _structurally_zero(a: Node, derived_bodies: Mapping[str, Node]) -> bool:
    """Fast algebraic check whether ``a`` is identically 0 (used for periodic
    repeat check ``a + b1*alpha == 0`` and frequency equality ``w1 == w2``)."""
    if _is_num(a, 0.0):
        return True
    # Inline derived params and check as a rational expression in all symbols.
    flat = _inline_names(a, derived_bodies)
    flat = _normalize_node(flat)
    if _is_num(flat, 0.0):
        return True
    # Use a small multivariate polynomial normalizer (ratio of polynomials in
    # atomic subtrees).
    rat = _mv_rational(flat)
    if rat is not None:
        num, _den = rat
        return not num
    return False


_MvMono = tuple[tuple[str, int], ...]
_MvPoly = dict[_MvMono, float]


def _mv_add(a: _MvPoly, b: _MvPoly, scale: float = 1.0) -> _MvPoly:
    out = dict(a)
    for m, c in b.items():
        old = out.get(m, 0.0)
        v = old + scale * c
        if abs(v) <= 1e-12 * max(abs(old), abs(scale * c), 1e-300):
            out.pop(m, None)
        else:
            out[m] = v
    return out


def _mv_mul(a: _MvPoly, b: _MvPoly) -> _MvPoly | None:
    if len(a) * len(b) > 256:
        return None
    out: _MvPoly = {}
    for ma, ca in a.items():
        for mb, cb in b.items():
            d = dict(ma)
            for k, e in mb:
                d[k] = d.get(k, 0) + e
            m = tuple(sorted((k, e) for k, e in d.items() if e))
            out = _mv_add(out, {m: ca * cb})
            if len(out) > 64:
                return None
    return out


def _mv_rational(node: Node) -> tuple[_MvPoly, _MvPoly] | None:
    """Convert ``node`` into a ratio of multivariate polynomials over opaque
    atoms (symbols, constants, function calls) for exact identity checks."""
    one: _MvPoly = {(): 1.0}

    def combine(
        n: Node, kids: list[tuple[_MvPoly, _MvPoly] | None]
    ) -> tuple[_MvPoly, _MvPoly] | None:
        if isinstance(n, Num):
            return ({(): n.value} if n.value != 0.0 else {}, one)
        if isinstance(n, Const):
            v = CONSTANTS.get(n.name)
            if v is not None:
                return ({(): v} if v != 0.0 else {}, one)
            return ({((f"C:{n.name}", 1),): 1.0}, one)
        if isinstance(n, Sym):
            return ({((f"S:{n.name}", 1),): 1.0}, one)
        if isinstance(n, Call) and not n.args:
            return ({((f"S:{n.name}", 1),): 1.0}, one)
        if isinstance(n, Neg):
            if kids[0] is None:
                return None
            p, q = kids[0]
            return ({m: -c for m, c in p.items()}, q)
        if isinstance(n, Arith):
            la, lb = kids[0], kids[1]
            if la is None or lb is None:
                return None
            pa, qa = la
            pb, qb = lb
            if n.op in ("+", "-"):
                sign = 1.0 if n.op == "+" else -1.0
                if qa == qb:
                    return (_mv_add(pa, pb, sign), qa)
                t1 = _mv_mul(pa, qb)
                t2 = _mv_mul(pb, qa)
                den = _mv_mul(qa, qb)
                if t1 is None or t2 is None or den is None:
                    return None
                return (_mv_add(t1, t2, sign), den)
            if n.op == "*":
                num = _mv_mul(pa, pb)
                den = _mv_mul(qa, qb)
                return None if num is None or den is None else (num, den)
            if n.op == "/":
                if not pb:
                    return None
                num = _mv_mul(pa, qb)
                den = _mv_mul(qa, pb)
                return None if num is None or den is None else (num, den)
            if n.op == "^" and len(pb) == 1 and () in pb and len(qb) == 1 and () in qb:
                v = pb[()] / qb[()]
                if math.isfinite(v) and v == int(v) and abs(int(v)) <= 6:
                    e = int(v)
                    num, den = (pa, qa) if e >= 0 else (qa, pa)
                    if not den:
                        return None
                    rn, rd = one, one
                    for _ in range(abs(e)):
                        rn_ = _mv_mul(rn, num)
                        rd_ = _mv_mul(rd, den)
                        if rn_ is None or rd_ is None:
                            return None
                        rn, rd = rn_, rd_
                    return (rn, rd)
        # Treat any other subtree as an opaque atom keyed by its printed form.
        return ({((f"A:{to_exprtk(n)}", 1),): 1.0}, one)

    return cast(tuple[_MvPoly, _MvPoly] | None, fold(node, combine))


# ─── Model context & clock trajectories ───────────────────────────────────────


class _RxnMeta(NamedTuple):
    stat_factor: float = 1.0
    per_species_volume_scaling: bool = False


@dataclass(frozen=True)
class _SpeciesMeta:
    amount_valued: bool = False
    volume_factor: float = 1.0
    volume_param: str | None = None


class _BuildCtx:
    """Model-level context built once from :class:`ModelText` and
    :class:`SwitchTable`."""

    def __init__(
        self,
        text: ModelText,
        table: SwitchTable,
        rxn_meta: Sequence[_RxnMeta] | None = None,
        species_meta: Sequence[_SpeciesMeta] | None = None,
        ic_refs: Sequence[tuple[int, int, float]] = (),
        vol_ic_seeds: Sequence[tuple[int, int]] = (),
    ) -> None:
        self.text = text
        self.table = table
        self.param_names: tuple[str, ...] = tuple(name for name, _ in text.parameters)
        self.param_set: frozenset[str] = frozenset(self.param_names)
        self.func_names: frozenset[str] = frozenset(name for name, _ in text.functions)
        self.obs_map: dict[str, tuple[tuple[int, float], ...]] = dict(text.observables)
        self.species_index: dict[str, int] = {name: i for i, name in enumerate(text.species)}
        self.table_specs: dict[str, TableSpec] = {t.name: t for t in text.tables}

        scalars = (
            self.param_set | self.func_names | self.obs_map.keys() | self.species_index.keys()
        )
        self.scalars = scalars

        # Parse function bodies and derived parameter expressions once.
        self.func_bodies: dict[str, Node] = {}
        for name, body in text.functions:
            if body:
                self.func_bodies[name] = _normalize_node(parse(body, symbols=scalars))
        self.derived_bodies: dict[str, Node] = {}
        for name, expr in text.parameters:
            if expr and name not in self.func_bodies:
                self.derived_bodies[name] = _normalize_node(parse(expr, symbols=scalars))

        # Topological order of derived parameters (dependencies first).
        self.derived_order: tuple[str, ...] = _topo_order(self.derived_bodies)

        # Species metadata (amount_valued / volume factor).
        n_sp = len(text.species)
        if species_meta is not None:
            self.species_meta = tuple(species_meta)
        else:
            self.species_meta = tuple(_SpeciesMeta() for _ in range(n_sp))

        if rxn_meta is not None:
            self.rxn_meta = tuple(rxn_meta)
        else:
            self.rxn_meta = tuple(_RxnMeta() for _ in text.reactions)

        # Build clock trajectories (contract D7).
        self.clock_by_sp: dict[int, Clock] = {c.species: c for c in table.clocks}
        self.clock_trajs: dict[int, ClockTrajectory] = self._build_clocks()

        # Observable -> ((species_idx, effective_weight_node), ...) for clock observables.
        self.obs_clock_entries: dict[str, tuple[tuple[int, Node], ...]] = {}
        self.obs_rate: dict[str, Node] = {}
        for obs_name, entries in text.observables:
            if entries and all(si in self.clock_trajs for si, _ in entries):
                eff: list[tuple[int, Node]] = []
                rate_sum: Node = _ZERO
                for si, w in entries:
                    af = self.clock_trajs[si].amount_factor
                    ew = _mul(_num(w), af)
                    eff.append((si, ew))
                    rate_sum = _add(rate_sum, _mul(ew, self.clock_trajs[si].rate))
                self.obs_clock_entries[obs_name] = tuple(eff)
                self.obs_rate[obs_name] = rate_sum

        # Also map bare clock species names (when not shadowed by a param/obs/func).
        for si, traj in self.clock_trajs.items():
            sname = traj.name
            if (
                sname not in self.obs_clock_entries
                and sname not in self.param_set
                and sname not in self.func_bodies
            ):
                self.obs_clock_entries[sname] = ((si, _ONE),)
                self.obs_rate[sname] = traj.rate

        # Names of derived parameters that depend on time or a clock (rare, must be inlined).
        self.dynamic_derived: frozenset[str] = self._find_dynamic_derived()

        # Precompute chain-rule derivatives of derived parameters:
        # `derived_partials[d][dep]` = direct partial ∂d/∂dep (params AND clock obs).
        self.derived_partials: dict[str, dict[str, Node]] = {}
        self.derived_clock_partials: dict[str, dict[str, Node]] = {}
        for d in self.derived_order:
            d_body = self.derived_bodies[d]
            bnames = _sym_names(d_body)
            deps = bnames & self.param_set
            self.derived_partials[d] = {
                dep: dnode for dep in sorted(deps) if not _is_num(dnode := _diff(d_body, dep), 0.0)
            }
            cdeps = bnames & self.obs_clock_entries.keys()
            self.derived_clock_partials[d] = {
                cdep: dnode
                for cdep in sorted(cdeps)
                if not _is_num(dnode := _diff(d_body, cdep), 0.0)
            }

        # Inline any dynamic derived parameters (e.g. `d = 2 * H` where `H` is a
        # held clock) into clock rates so clock trajectories see direct clock obs.
        if self.dynamic_derived:
            dyn_map = {d: self.derived_bodies[d] for d in self.dynamic_derived}
            for si, traj in list(self.clock_trajs.items()):
                if traj.made and (_sym_names(traj.rate) & self.dynamic_derived):
                    new_rate = _inline_names(traj.rate, dyn_map)
                    new_rate = _inline_names(new_rate, self.func_bodies)
                    all_names = _expand_param_names(_sym_names(new_rate), self.derived_bodies)
                    r_clocks: set[int] = set()
                    for nm in all_names:
                        if nm in self.obs_map:
                            for sj, _ in self.obs_map[nm]:
                                if sj in self.clock_by_sp:
                                    r_clocks.add(sj)
                        elif (
                            nm in self.species_index and self.species_index[nm] in self.clock_by_sp
                        ):
                            r_clocks.add(self.species_index[nm])
                    r_params = frozenset(nm for nm in all_names if nm in self.param_set)
                    self.clock_trajs[si] = ClockTrajectory(
                        species=traj.species,
                        name=traj.name,
                        observables=traj.observables,
                        made=traj.made,
                        event_set=traj.event_set,
                        rate=new_rate,
                        rate_clocks=frozenset(r_clocks),
                        rate_params=r_params,
                        amount_factor=traj.amount_factor,
                    )
            for obs_name, clock_entries in self.obs_clock_entries.items():
                obs_r_sum: Node = _ZERO
                for si, ew in clock_entries:
                    obs_r_sum = _add(obs_r_sum, _mul(ew, self.clock_trajs[si].rate))
                self.obs_rate[obs_name] = obs_r_sum

        # Precompute IC parameter derivatives for clock species (zero SymPy at run time!).
        self.ic_derivs: dict[int, dict[str, Node]] = self._build_ic_derivs(ic_refs, vol_ic_seeds)

    def _volume_node(self, si: int) -> Node:
        sm = self.species_meta[si]
        if sm.volume_param is not None:
            return Sym(sm.volume_param)
        return _num(sm.volume_factor)

    def _build_clocks(self) -> dict[int, ClockTrajectory]:
        text = self.text
        n_sp = len(text.species)
        changes: list[list[tuple[int, Reaction, int]]] = [[] for _ in range(n_sp)]
        for r_idx, r in enumerate(text.reactions):
            delta: dict[int, int] = {}
            for i in r.reactants:
                delta[i] = delta.get(i, 0) - 1
            for i in r.products:
                delta[i] = delta.get(i, 0) + 1
            for i, d in delta.items():
                if 0 <= i < n_sp and d != 0:
                    changes[i].append((r_idx, r, d))

        trajs: dict[int, ClockTrajectory] = {}
        for clk in self.table.clocks:
            si = clk.species
            sm = self.species_meta[si]
            af = self._volume_node(si) if sm.amount_valued else _ONE
            if not clk.made or si in text.fixed or not changes[si]:
                trajs[si] = ClockTrajectory(
                    species=si,
                    name=clk.name,
                    observables=clk.observables,
                    made=False,
                    event_set=clk.event_set,
                    rate=_ZERO,
                    rate_clocks=frozenset(),
                    rate_params=frozenset(),
                    amount_factor=af,
                )
                continue

            rate_expr: Node = _ZERO
            for r_idx, r, delta_i in changes[si]:
                rm = self.rxn_meta[r_idx]
                if r.rate_law == "functional":
                    fname = r.rate[0]
                    # Inline function body so rate is pure parameters + held clocks.
                    flux = _inline_names(self.func_bodies.get(fname, Sym(fname)), self.func_bodies)
                else:
                    flux = Sym(r.rate[0]) if r.rate else _ZERO
                if rm.stat_factor != 1.0:
                    flux = _mul(flux, _num(rm.stat_factor))
                if rm.per_species_volume_scaling:
                    vnode = self._volume_node(si)
                    if not _is_num(vnode, 1.0):
                        flux = _div(flux, vnode)
                term = _mul(_num(float(delta_i)), flux) if delta_i != 1 else flux
                rate_expr = _add(rate_expr, term)

            # Find which held clocks and parameters `rate_expr` reads.
            names_in_rate = _sym_names(rate_expr)
            # Follow derived params to collect all params & any held clocks.
            all_names = _expand_param_names(names_in_rate, self.derived_bodies)
            r_clocks: set[int] = set()
            for n in all_names:
                if n in self.obs_map:
                    for sj, _ in self.obs_map[n]:
                        if sj in self.clock_by_sp:
                            r_clocks.add(sj)
                elif n in self.species_index and self.species_index[n] in self.clock_by_sp:
                    r_clocks.add(self.species_index[n])
            r_params = frozenset(n for n in all_names if n in self.param_set)
            trajs[si] = ClockTrajectory(
                species=si,
                name=clk.name,
                observables=clk.observables,
                made=True,
                event_set=clk.event_set,
                rate=rate_expr,
                rate_clocks=frozenset(r_clocks),
                rate_params=r_params,
                amount_factor=af,
            )
        return trajs

    def _find_dynamic_derived(self) -> frozenset[str]:
        dyn: set[str] = set()
        for d in self.derived_order:
            body = self.derived_bodies[d]
            if _contains_time(body):
                dyn.add(d)
                continue
            names = _sym_names(body)
            if (
                names & dyn
                or names & self.obs_clock_entries.keys()
                or names & self.func_bodies.keys()
            ):
                # Inline functions to see if it truly reads time/clocks.
                inlined = _inline_names(body, self.func_bodies)
                if _contains_time(inlined) or (
                    _sym_names(inlined) & (dyn | self.obs_clock_entries.keys())
                ):
                    dyn.add(d)
        return frozenset(dyn)

    def _build_ic_derivs(
        self,
        ic_refs: Sequence[tuple[int, int, float]],
        vol_ic_seeds: Sequence[tuple[int, int]],
    ) -> dict[int, dict[str, Node]]:
        out: dict[int, dict[str, Node]] = {}
        vol_seed_map: dict[int, int] = {sp_i: vol_p_i for sp_i, vol_p_i in vol_ic_seeds}
        for sp_i, p_i, divisor in ic_refs:
            if sp_i not in self.clock_trajs or not (0 <= p_i < len(self.param_names)):
                continue
            pname = self.param_names[p_i]
            sm = self.species_meta[sp_i]
            vol_p_i = vol_seed_map.get(sp_i)
            if vol_p_i is not None and 0 <= vol_p_i < len(self.param_names):
                ic_expr: Node = _div(Sym(pname), Sym(self.param_names[vol_p_i]))
            elif sm.amount_valued and sm.volume_param is not None:
                ic_expr = _div(Sym(pname), Sym(sm.volume_param))
            elif divisor != 1.0:
                ic_expr = _div(Sym(pname), _num(divisor))
            else:
                ic_expr = Sym(pname)
            p_derivs, _ = self.diff_expr(ic_expr)
            if p_derivs:
                row = out.setdefault(sp_i, {})
                for p, dnode in p_derivs.items():
                    row[p] = _add(row[p], dnode) if p in row else dnode
        # Compartment volume IC sensitivity for amount-declared species with literal IC:
        # stored = amount / V => d(stored)/dV = -stored / V.
        for sp_i, vol_p_i in vol_ic_seeds:
            if sp_i not in self.clock_trajs or sp_i in out:
                continue
            if not (0 <= vol_p_i < len(self.param_names)):
                continue
            vname = self.param_names[vol_p_i]
            sm = self.species_meta[sp_i]
            obs_list = self.clock_trajs[sp_i].observables
            # Find single-species observable and its weight w.
            obs_name: str | None = None
            obs_w = 1.0
            for candidate in obs_list:
                entries = self.obs_map.get(candidate, ())
                if len(entries) == 1 and entries[0][0] == sp_i and entries[0][1] != 0.0:
                    obs_name = candidate
                    obs_w = float(entries[0][1])
                    break
            if obs_name is None:
                continue
            obs_val: Node = _div(Sym(obs_name), _num(obs_w)) if obs_w != 1.0 else Sym(obs_name)
            # If amount_valued=True, obs/w = stored * V => d(stored)/dV = -(obs/w) / V^2.
            # If amount_valued=False, obs/w = stored     => d(stored)/dV = -(obs/w) / V.
            denom = _pow(Sym(vname), _TWO) if sm.amount_valued else Sym(vname)
            d_stored_dv = _neg(_div(obs_val, denom))
            # Chain-rule if vname is itself a derived parameter.
            dv_dp, _ = self.diff_expr(Sym(vname))
            row = out.setdefault(sp_i, {})
            for p, dv in dv_dp.items():
                contrib = _mul(d_stored_dv, dv)
                if not _is_num(contrib, 0.0):
                    row[p] = _add(row[p], contrib) if p in row else contrib
        return out

    def diff_expr(self, expr: Node) -> tuple[dict[str, Node], dict[int, Node]]:
        """Compute exact derivative trees ``(derivs_by_param, derivs_by_clock_species)``
        for ``expr`` (holding ``x_clock(t_ref)`` and ``t_ref`` fixed).

        Propagates through the derived-parameter DAG so every primary parameter,
        every derived parameter (#475), and every clock observable read through a
        derived parameter gets its exact column tree.
        """
        names = _sym_names(expr)
        direct_params: dict[str, Node] = {}
        for p in sorted(names & self.param_set):
            d = _diff(expr, p)
            if not _is_num(d, 0.0):
                direct_params[p] = d

        # Direct clock observable derivatives.
        obs_sens: dict[str, Node] = {}
        for obs_name in sorted(names & self.obs_clock_entries.keys()):
            d_obs = _diff(expr, obs_name)
            if not _is_num(d_obs, 0.0):
                obs_sens[obs_name] = d_obs

        # Reverse-mode propagation through derived_order (topological: deps first).
        total_params: dict[str, Node] = dict(direct_params)
        for d_name in reversed(self.derived_order):
            d_sens = total_params.get(d_name)
            if d_sens is None or _is_num(d_sens, 0.0):
                continue
            for dep, partial in self.derived_partials[d_name].items():
                contrib = _mul(d_sens, partial)
                if not _is_num(contrib, 0.0):
                    total_params[dep] = (
                        _add(total_params[dep], contrib) if dep in total_params else contrib
                    )
            for cdep, cpartial in self.derived_clock_partials[d_name].items():
                contrib = _mul(d_sens, cpartial)
                if not _is_num(contrib, 0.0):
                    obs_sens[cdep] = _add(obs_sens[cdep], contrib) if cdep in obs_sens else contrib

        # For amount-valued SBML species (`hasOnlySubstanceUnits="true"`,
        # `obs_entry = w_i * V * x_i`), holding stored concentration `x_i(t_ref)`
        # fixed means `∂obs_entry/∂V = w_i * x_i = obs_entry / V`. Add this direct
        # volume partial (and chain-rule if V is a derived parameter).
        vol_contribs: dict[str, Node] = {}
        for obs_name, d_obs in obs_sens.items():
            if _is_num(d_obs, 0.0):
                continue
            entries = self.obs_clock_entries[obs_name]
            for si, _eff_w in entries:
                sm = self.species_meta[si]
                if not (sm.amount_valued and sm.volume_param is not None):
                    continue
                vname = sm.volume_param
                obs_over_v: Node | None = None
                if len(entries) == 1:
                    obs_over_v = _div(Sym(obs_name), Sym(vname))
                else:
                    # Find raw weight w_i for si in obs_name and a single-species obs for si.
                    w_i = next((w for sj, w in self.obs_map.get(obs_name, ()) if sj == si), 1.0)
                    for cand in self.clock_trajs[si].observables:
                        ce = self.obs_map.get(cand, ())
                        if len(ce) == 1 and ce[0][0] == si and ce[0][1] != 0.0:
                            scale = float(w_i) / float(ce[0][1])
                            scaled = Sym(cand) if scale == 1.0 else _mul(_num(scale), Sym(cand))
                            obs_over_v = _div(scaled, Sym(vname))
                            break
                if obs_over_v is not None:
                    vc = _mul(d_obs, obs_over_v)
                    if not _is_num(vc, 0.0):
                        vol_contribs[vname] = (
                            _add(vol_contribs[vname], vc) if vname in vol_contribs else vc
                        )
        if vol_contribs:
            for vname, vc in vol_contribs.items():
                total_params[vname] = (
                    _add(total_params[vname], vc) if vname in total_params else vc
                )
            # Propagate any newly added derived volume-param partials.
            if any(v in self.derived_partials for v in vol_contribs):
                v_prop = dict(vol_contribs)
                for d_name in reversed(self.derived_order):
                    d_sens = v_prop.get(d_name)
                    if d_sens is None or _is_num(d_sens, 0.0):
                        continue
                    for dep, partial in self.derived_partials[d_name].items():
                        contrib = _mul(d_sens, partial)
                        if not _is_num(contrib, 0.0):
                            v_prop[dep] = _add(v_prop[dep], contrib) if dep in v_prop else contrib
                            total_params[dep] = (
                                _add(total_params[dep], contrib)
                                if dep in total_params
                                else contrib
                            )

        # Remove any derivative that simplified to 0.
        total_params = {k: v for k, v in total_params.items() if not _is_num(v, 0.0)}

        # Clock observable derivatives -> stored species derivatives via chain rule.
        clock_derivs: dict[int, Node] = {}
        for obs_name, d_obs in obs_sens.items():
            if _is_num(d_obs, 0.0):
                continue
            for si, eff_w in self.obs_clock_entries[obs_name]:
                contrib = _mul(d_obs, eff_w)
                if not _is_num(contrib, 0.0):
                    clock_derivs[si] = (
                        _add(clock_derivs[si], contrib) if si in clock_derivs else contrib
                    )
        clock_derivs = {k: v for k, v in clock_derivs.items() if not _is_num(v, 0.0)}
        return total_params, clock_derivs

    def substitute_clocks(self, node: Node, *, use_dt: bool) -> tuple[Node, bool, bool]:
        """Inline functions and substitute ``time()`` and every clock observable
        with its trajectory in ``Sym(_T_VAR)``.

        When ``use_dt`` is False (pure time switch, no made clocks):
        ``time() -> Sym(_T_VAR)``, rate-0 clocks stay as their ``Sym(obs)``.
        Returns ``(expr_in_T, uses_dt, uses_shift)``.

        When ``use_dt`` is True (reads at least one made clock):
        ``Sym(_T_VAR)`` stands for ``dt = t - t_ref``;
        each clock observable ``O`` becomes ``Sym(O) + obs_rate[O] * Sym(_T_VAR)``;
        ``time()`` becomes ``Time() + Sym(_T_VAR)`` (where ``Time()`` is ``t_ref``!).
        """
        inlined = _inline_names(node, self.func_bodies)
        if self.dynamic_derived:
            inlined = _inline_names(
                inlined, {d: self.derived_bodies[d] for d in self.dynamic_derived}
            )
            # Re-inline any functions exposed by a dynamic derived parameter.
            inlined = _inline_names(inlined, self.func_bodies)
        inlined = _normalize_node(inlined)

        t_sym = Sym(_T_VAR)
        if not use_dt:
            return _subst(inlined, {}, time_repl=t_sym), False, False

        has_time = _contains_time(inlined)
        repl: dict[str, Node] = {}
        for obs_name in _sym_names(inlined) & self.obs_rate.keys():
            rate = self.obs_rate[obs_name]
            if _is_num(rate, 0.0):
                # Rate-0 clock: constant over the leg!
                continue
            repl[obs_name] = _add(Sym(obs_name), _mul(rate, t_sym))
        time_repl = _add(Time(), t_sym) if has_time else None
        out = _subst(inlined, repl, time_repl=time_repl)
        return out, True, has_time


def _topo_order(derived: Mapping[str, Node]) -> tuple[str, ...]:
    """Topological order of derived parameters (dependencies before dependents)."""
    order: list[str] = []
    state: dict[str, int] = {}  # 1 = visiting, 2 = done
    for start in derived:
        if start in state:
            continue
        stack: list[tuple[str, bool]] = [(start, False)]
        while stack:
            name, ready = stack.pop()
            if ready:
                state[name] = 2
                order.append(name)
                continue
            st = state.get(name, 0)
            if st == 2 or st == 1:
                continue
            state[name] = 1
            stack.append((name, True))
            for dep in sorted(_sym_names(derived[name]) & derived.keys()):
                if state.get(dep, 0) == 0:
                    stack.append((dep, False))
    return tuple(order)


def _expand_param_names(names: set[str], derived: Mapping[str, Node]) -> set[str]:
    seen = set(names)
    todo = list(names & derived.keys())
    while todo:
        n = todo.pop()
        for dep in _sym_names(derived[n]):
            if dep not in seen:
                seen.add(dep)
                if dep in derived:
                    todo.append(dep)
    return seen


# ─── Branch splitting (if / abs / max / min / clamp / mod) ────────────────────


def _expand_mod_for_solve(node: Node) -> Node:
    """Rewrite ``mod(a, b)`` and ``a % b`` inside a comparison residual to
    ``if(a/b < 0, a - ceil(a/b)*b, a - floor(a/b)*b)`` so the periodic floor
    solver handles ``mod``/``%`` uniformly across all signs."""

    def combine(n: Node, kids: list[Node]) -> Node:
        if (isinstance(n, Arith) and n.op == "%") or (
            isinstance(n, Func) and n.name == "mod" and len(kids) == 2
        ):
            a, b = kids[0], kids[1]
            q = _div(a, b)
            cond = Compare("<", q, _ZERO)
            neg_br = _sub(a, _mul(_func("ceil", q), b))
            pos_br = _sub(a, _mul(_func("floor", q), b))
            return If(cond, neg_br, pos_br)
        if not kids:
            return n
        return _rebuild(n, kids)

    return cast(Node, fold(node, combine))


def _splits(n: Node, var: str) -> bool:
    """Whether ``n`` is an ``if``, ``abs``, ``max``, ``min`` or ``clamp`` that depends on
    ``var``."""
    return (
        isinstance(n, If) or (isinstance(n, Func) and n.name in ("abs", "max", "min", "clamp"))
    ) and _contains_sym(n, var)


def _find_split_site(node: Node, var: str) -> Node | None:
    """The first node of ``node`` that :func:`_splits` (iterative pre-order)."""
    stack = [node]
    while stack:
        n = stack.pop()
        if _splits(n, var):
            return n
        # Push right-to-left so left-most is visited first.
        if _contains_sym(n, var):
            stack.extend(reversed(n.children))
    return None


def _replace_node(root: Node, target: Node, repl: Node) -> Node:
    """Replace every occurrence equal to ``target`` in ``root`` with ``repl``."""

    def combine(n: Node, kids: list[Node]) -> Node:
        if n == target:
            return repl
        if not kids:
            return n
        return _rebuild(n, kids)

    return cast(Node, fold(root, combine))


def _contains_node(root: Node, target: Node) -> bool:
    """Return True if ``target`` appears anywhere as a subtree of ``root``."""
    stack = [root]
    while stack:
        n = stack.pop()
        if n == target:
            return True
        stack.extend(n.children)
    return False


def _freeze_shift(node: Node, use_dt: bool, uses_shift: bool) -> Node:
    """When embedding an expression into a ``time_guard`` evaluated at candidate
    ``Time() == t_cand``, move any ``Time()`` standing for ``t_ref`` to
    ``Sym(_SHIFT_VAR)``."""
    if use_dt and uses_shift and _contains_time(node):
        return _subst(node, {}, time_repl=Sym(_SHIFT_VAR))
    return node


def _flip_holds(holds: str) -> str:
    return {">": "<", ">=": "<=", "<": ">", "<=": ">="}.get(holds, holds)


def _has_table_or_delay(node: Node, table_names: Mapping[str, TableSpec]) -> bool:
    """Return True if ``node`` contains a ``TableFunction``, ``Delay``, or a
    ``tfun_*`` / table call."""
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, (TableFunction, Delay)):
            return True
        if isinstance(n, Call) and (n.name.startswith("tfun_") or n.name in table_names):
            return True
        if isinstance(n, Sym) and (n.name.startswith("tfun_") or n.name in table_names):
            return True
        stack.extend(n.children)
    return False


def _pieces(site: Node) -> list[tuple[Node, Node]]:
    """The values a split site (:func:`_find_split_site`) takes, each with where it does."""
    pieces: list[tuple[Node, Node]] = []
    if isinstance(site, If):
        pieces = [
            (site.then, site.cond),
            (site.otherwise, _not(site.cond)),
        ]
    elif isinstance(site, Func) and site.name == "abs" and len(site.args) == 1:
        u = site.args[0]
        pieces = [
            (u, Compare(">=", u, _ZERO)),
            (_neg(u), Compare("<", u, _ZERO)),
        ]
    elif isinstance(site, Func) and site.name in ("max", "min") and len(site.args) >= 2:
        op = ">=" if site.name == "max" else "<="
        args = site.args
        for i, a in enumerate(args):
            cond: Node | None = None
            for j, b in enumerate(args):
                if i == j:
                    continue
                cmp_op = op if j > i else (">" if site.name == "max" else "<")
                cond = _and(cond, Compare(cmp_op, a, b))
            assert cond is not None
            pieces.append((a, cond))
    elif isinstance(site, Func) and site.name == "clamp" and len(site.args) == 3:
        lo, x, hi = site.args
        pieces = [
            (lo, Compare("<", x, lo)),
            (hi, Logic("and", Compare(">=", x, lo), Compare(">", x, hi))),
            (x, Logic("and", Compare(">=", x, lo), Compare("<=", x, hi))),
        ]
    return pieces


def _steps(node: Node) -> bool:
    """Whether ``node`` holds a condition or a function that steps, so its value can jump."""
    return any(
        isinstance(n, (If, Compare))
        or (isinstance(n, Arith) and n.op == "%")
        or (isinstance(n, Func) and n.name in _STEP_FUNCTIONS)
        for n in walk(node)
    )


def _step_residuals(cond: Node, var: str) -> list[tuple[Node, str]]:
    """Each part of the condition ``cond`` that ``var`` can turn, as a residual ``g`` and
    the operator of ``g <op> 0``. The operator says where ``g`` turns it, where ``g`` steps
    as well: ``floor(t) - 3 >= 0`` turns at 3, and ``floor(t) - 3 > 0`` at 4."""
    out: list[tuple[Node, str]] = []
    stack = [cond]
    while stack:
        n = stack.pop()
        if isinstance(n, Logic) or (isinstance(n, Func) and n.name in _LOGICAL_FUNCS):
            stack.extend(n.children)
        elif not _contains_sym(n, var):
            continue
        elif isinstance(n, Compare):
            out.append((_sub(n.left, n.right), n.op))
        elif isinstance(n, Func) and n.name in ("equal", "not_equal") and len(n.args) == 2:
            out.append((_sub(*n.args), "=="))
        elif isinstance(n, Func) and n.name == "inrange" and len(n.args) == 3:
            lo, x, hi = n.args
            out += [(_sub(x, lo), ">="), (_sub(hi, x), ">=")]
        else:
            out.append((n, "!="))  # A value read as a truth value.
    return [(g, op) for g, op in out if _contains_sym(g, var)]


def _boundaries(node: Node, var: str) -> list[tuple[Node, str, Node, Node]]:
    """Where ``node`` may jump: ``(residual, op, one, other)`` for each part of a condition
    between two pieces of a split site in it, at any depth (:func:`_step_residuals`), with
    ``node`` as it is with either piece in place of the site. A ``max`` jumps only where a
    value it reads steps."""
    out: list[tuple[Node, str, Node, Node]] = []
    for site in dict.fromkeys(walk(node)):
        if not _splits(site, var) or not _steps(site):
            continue
        between: list[tuple[Node, Node, Node]]
        if isinstance(site, Func) and site.name in ("max", "min"):
            op = ">=" if site.name == "max" else "<="
            between = [(Compare(op, a, b), a, b) for a, b in combinations(site.args, 2)]
        else:
            between = [(c, a, b) for (a, c), (b, _) in combinations(_pieces(site), 2)]
        for cond, a, b in between:
            residuals = _step_residuals(cond, var)
            if residuals:
                one, other = _replace_node(node, site, a), _replace_node(node, site, b)
                out += [(g, op, one, other) for g, op in residuals]
    return out


def _jump_flips(holds: str, then: Node, otherwise: Node) -> Node:
    """Whether a comparison ``g <holds> 0`` differs between two values of ``g``, read at the
    time it goes from one to the other."""
    yes, no = {
        ">": (">", "<="),
        "<=": (">", "<="),
        ">=": (">=", "<"),
        "<": (">=", "<"),
        "==": ("==", "!="),
        "!=": ("==", "!="),
    }[holds]
    return _or(
        Logic("and", Compare(yes, then, _ZERO), Compare(no, otherwise, _ZERO)),
        Logic("and", Compare(no, then, _ZERO), Compare(yes, otherwise, _ZERO)),
    )


_LOGICAL_FUNCS = ("not", "mand", "mor")
_TRUTH_FUNCS = (*_LOGICAL_FUNCS, "equal", "not_equal", "inrange")


def _numbers_of_conditions(root: Node, var: str) -> Node:
    """``root`` with each condition on ``var`` that it reads as a number written as an ``if``
    of 1 and 0, which has pieces to split: ``(t > 2)*(t < 5)`` as ``if(t > 2, 1, 0)*...``."""

    def number(n: Node) -> Node:
        truth = isinstance(n, (Compare, Logic)) or (isinstance(n, Func) and n.name in _TRUTH_FUNCS)
        return If(n, _ONE, _ZERO) if truth and _contains_sym(n, var) else n

    def combine(n: Node, kids: list[Node]) -> Node:
        if not kids or isinstance(n, Logic) or (isinstance(n, Func) and n.name in _LOGICAL_FUNCS):
            return _rebuild(n, kids) if kids else n
        if isinstance(n, If):
            return If(kids[0], number(kids[1]), number(kids[2]))
        return _rebuild(n, [number(k) for k in kids])

    return number(cast(Node, fold(root, combine)))


def _with_condition(root: Node, cond: Node, holds: bool) -> Node:
    """``root`` with every ``if`` on ``cond`` replaced by the value it takes where ``cond``
    ``holds``, or where it does not."""

    def combine(n: Node, kids: list[Node]) -> Node:
        if isinstance(n, If) and n.cond == cond:
            return kids[1] if holds else kids[2]
        return _rebuild(n, kids) if kids else n

    return cast(Node, fold(root, combine))


def _split_branches(
    node: Node, var: str, max_branches: int = _MAX_BRANCHES
) -> list[tuple[Node, Node | None]]:
    """Split ``if``/``abs``/``max``/``min``/``clamp`` that depend on ``var``
    into ``[(branch_expr, branch_guard_in_var), ...]``. Every ``if`` on one condition is
    split together, as two functions that read one schedule of times do.

    If splitting would exceed ``max_branches``, returns ``[(node, None)]``
    unsplit, which still holds a split site: the caller makes such a residual
    a root (``root_on_t``), since solving it as one piece misses its jumps.
    """
    branches: list[tuple[Node, Node | None]] = [(node, None)]
    while True:
        next_branches: list[tuple[Node, Node | None]] = []
        changed = False
        for expr, guard in branches:
            site = _find_split_site(expr, var)
            if site is None:
                next_branches.append((expr, guard))
                continue
            changed = True
            for i, (val, cond) in enumerate(_pieces(site)):
                piece = (
                    _with_condition(expr, site.cond, holds=i == 0)
                    if isinstance(site, If)
                    else _replace_node(expr, site, val)
                )
                next_branches.append((piece, _and(guard, cond)))
            if len(next_branches) > max_branches:
                return [(node, None)]
        branches = next_branches
        if not changed:
            break
    return branches


# ─── Closed-form & periodic solvers ───────────────────────────────────────────


def _to_t_time(val: Node, use_dt: bool) -> Node:
    """Convert a solved value of ``_T_VAR`` (either ``t`` or ``dt = t - t_ref``)
    into absolute crossing time ``T``."""
    return _add(Time(), val) if use_dt else val


def _make_term(
    ctx: _BuildCtx,
    val_in_var: Node,
    use_dt: bool,
    *,
    guard: Node | None = None,
    touch: bool = False,
    label: str = "",
) -> CrossingTerm:
    t_expr = _to_t_time(val_in_var, use_dt)
    # Substitute _T_VAR -> val_in_var inside guard if guard mentions _T_VAR.
    if guard is not None and _contains_sym(guard, _T_VAR):
        guard = _subst(guard, {_T_VAR: val_in_var})
    derivs, cderivs = ctx.diff_expr(t_expr)
    return CrossingTerm(
        time=t_expr,
        derivs=MappingProxyType(derivs),
        clock_derivs=MappingProxyType(cderivs),
        guard=guard,
        touch=touch,
        label=label,
    )


def _make_periodic(
    ctx: _BuildCtx,
    offset_in_var: Node,
    period: Node,
    use_dt: bool,
    *,
    guard: Node | None = None,
    time_guard: Node | None = None,
    touch: bool = False,
    label: str = "",
) -> PeriodicFamily:
    off = _to_t_time(offset_in_var, use_dt)
    od, ocd = ctx.diff_expr(off)
    pd, pcd = ctx.diff_expr(period)
    return PeriodicFamily(
        offset=off,
        period=period,
        offset_derivs=MappingProxyType(od),
        period_derivs=MappingProxyType(pd),
        offset_clock_derivs=MappingProxyType(ocd),
        period_clock_derivs=MappingProxyType(pcd),
        guard=guard,
        time_guard=time_guard,
        touch=touch,
        label=label,
    )


def _solve_affine(
    ctx: _BuildCtx,
    c0: Node,
    c1: Node,
    use_dt: bool,
    guard: Node | None,
    touch: bool,
    label: str,
) -> list[CrossingTerm]:
    """Solve ``c0 + c1 * u = 0`` for ``u = -c0 / c1``."""
    if _is_num(c1, 0.0):
        return []
    # Preserve exact user arithmetic for `u - expr = 0` (`c1 == 1`, `c0 == -expr`):
    # `_neg(c0)` unwraps `Neg(expr)` -> `expr` directly!
    val = _div(_neg(c0), c1)
    g = guard
    if not isinstance(c1, Num):
        g = _and(g, Compare("!=", c1, _ZERO))
    return [_make_term(ctx, val, use_dt, guard=g, touch=touch, label=label)]


def _poly_about(expr: Node, less: Node = _ZERO) -> Callable[[Node], _TPoly | None]:
    """``expr - less`` as a polynomial, with what is asked read for ``_T_VAR``."""

    def about(at: Node) -> _TPoly | None:
        poly = _as_poly(_subst(expr, {_T_VAR: at}), _T_VAR, max_deg=2)
        return None if poly is None else _tp_sub(poly, () if _is_num(less, 0.0) else (less,))

    return about


def _rational_about(expr: Node, part: int) -> Callable[[Node], _TPoly | None]:
    """The numerator (``part`` 0) or the denominator (1) of ``expr``, so read."""

    def about(at: Node) -> _TPoly | None:
        rational = _as_rational(_subst(expr, {_T_VAR: at}), _T_VAR, max_deg=2)
        return None if rational is None else rational[part]

    return about


def _middle(c1: Node, c2: Node) -> Node:
    """Halfway between the two roots of ``c2*u^2 + c1*u + c0``."""
    return _div(_neg(c1), _mul(_TWO, c2))


def _solve_quadratic(
    ctx: _BuildCtx,
    c0: Node,
    c1: Node,
    c2: Node,
    use_dt: bool,
    guard: Node | None,
    touch: bool,
    label: str,
    about: Callable[[Node], _TPoly | None],
) -> list[CrossingTerm]:
    """Solve ``c2*u^2 + c1*u + c0 = 0`` in closed form, as ``u = m ± sqrt(-c/a)`` about its
    middle ``m``. ``about(m + u)`` is the quadratic with ``m + u`` read for ``u``, whose first and
    last coefficients are ``c`` and ``a``. ``((t - 50)/1e-6)^2 < 1`` has its two times 2e-6 apart,
    and multiplied out about 0 it is ``1e12*t^2 - 1e14*t + 2.5e15 - 1``, whose last digits the
    doubles do not hold."""
    if _is_num(c2, 0.0):
        return _solve_affine(ctx, c0, c1, use_dt, guard, touch, label)
    terms: list[CrossingTerm] = []
    # Special clean case: c1 == 0 => c2*u^2 + c0 = 0 => u = ±sqrt(-c0/c2)
    if _is_num(c1, 0.0):
        rhs = _div(_neg(c0), c2)
        nz = None if isinstance(c2, Num) else Compare("!=", c2, _ZERO)
        # Positive & negative roots when rhs > 0
        pos_g = _and(guard, _and(nz, Compare(">", rhs, _ZERO)))
        root = _func("sqrt", rhs)
        terms.append(_make_term(ctx, root, use_dt, guard=pos_g, touch=touch, label=f"{label}+"))
        terms.append(
            _make_term(ctx, _neg(root), use_dt, guard=pos_g, touch=touch, label=f"{label}-")
        )
        # Double root u = 0 when rhs == 0
        zero_g = _and(guard, _and(nz, Compare("==", rhs, _ZERO)))
        terms.append(_make_term(ctx, _ZERO, use_dt, guard=zero_g, touch=True, label=f"{label}0"))
        return terms

    middle = _middle(c1, c2)
    moved = about(_add(middle, Sym(_T_VAR)))
    if moved is None or len(moved) != 3:
        moved = (_add(c0, _mul(middle, _add(c1, _mul(c2, middle)))), _ZERO, c2)
    square = _div(_neg(moved[0]), moved[2])
    nz = None if isinstance(c2, Num) else Compare("!=", c2, _ZERO)
    # Two roots where the square is above 0
    pos_g = _and(guard, _and(nz, Compare(">", square, _ZERO)))
    off = _func("sqrt", square)
    before, after = _sub(middle, off), _add(middle, off)
    terms.append(_make_term(ctx, before, use_dt, guard=pos_g, touch=touch, label=f"{label}-"))
    terms.append(_make_term(ctx, after, use_dt, guard=pos_g, touch=touch, label=f"{label}+"))
    # Double root (touch) where it is 0
    zero_g = _and(guard, _and(nz, Compare("==", square, _ZERO)))
    terms.append(_make_term(ctx, middle, use_dt, guard=zero_g, touch=True, label=f"{label}0"))
    # Degenerate linear root when c2 can vanish (not a nonzero literal).
    if not isinstance(c2, Num):
        deg_g = _and(guard, _and(Compare("==", c2, _ZERO), Compare("!=", c1, _ZERO)))
        terms.append(
            _make_term(
                ctx, _div(_neg(c0), c1), use_dt, guard=deg_g, touch=touch, label=f"{label}lin"
            )
        )
    return terms


def _peel_solve(
    ctx: _BuildCtx,
    expr: Node,
    rhs: Node,
    use_dt: bool,
    guard: Node | None,
    time_guard: Node | None,
    touch: bool,
    label: str,
    full_guard: Node | None = None,
) -> tuple[list[CrossingTerm], list[PeriodicFamily]] | None:
    """Invert ``expr(u) = rhs`` where ``_T_VAR`` appears in one invertible chain
    (e.g. ``Aobs^3 = c``, ``exp(-k*t) = v``, ``1/(1 + exp(-(t-t0)/s)) = 0.5``,
    ``tan(w*t + phi) = c``).

    ``guard`` is the parameter-only guard (safe for ``PeriodicFamily.guard``),
    ``time_guard`` is the time-dependent guard for ``PeriodicFamily``, and
    ``full_guard`` (unsplit, may contain ``_T_VAR``) is passed to
    ``CrossingTerm``s so time-dependent branch guards are never dropped.

    Returns ``(terms, periodic_families)`` or ``None`` if not peelable.
    """
    init_full = guard if full_guard is None else full_guard
    # Iterative worklist of `(lhs, rhs, param_guard, term_guard, touch_flag, pole_flip)`.
    # `pole_flip` is True while outer peeled operations preserve sign flips across ±∞
    # (cleared by even powers, cosh, exp, sqrt, log, sin, cos, tanh, etc.).
    work: list[tuple[Node, Node, Node | None, Node | None, bool, bool]] = [
        (expr, rhs, guard, init_full, touch, not touch)
    ]
    terms: list[CrossingTerm] = []
    periodic: list[PeriodicFamily] = []
    steps = 0

    while work:
        steps += 1
        if steps > 64:
            return None
        lhs, target, g, tg, is_touch, pole_flip = work.pop()
        if not _contains_sym(lhs, _T_VAR):
            return None

        # Base case: affine or quadratic in _T_VAR!
        poly = _as_poly(lhs, _T_VAR, max_deg=2)
        if poly is not None:
            diff_poly = _tp_sub(poly, (target,) if not _is_num(target, 0.0) else ())
            if len(diff_poly) == 2:
                terms.extend(
                    _solve_affine(ctx, diff_poly[0], diff_poly[1], use_dt, tg, is_touch, label)
                )
                continue
            if len(diff_poly) == 3:
                terms.extend(
                    _solve_quadratic(
                        ctx,
                        diff_poly[0],
                        diff_poly[1],
                        diff_poly[2],
                        use_dt,
                        tg,
                        is_touch,
                        label,
                        _poly_about(lhs, target),
                    )
                )
                continue

        if isinstance(lhs, Neg):
            work.append((lhs.operand, _neg(target), g, tg, is_touch, pole_flip))
            continue

        if isinstance(lhs, Arith):
            a, b = lhs.left, lhs.right
            a_has = _contains_sym(a, _T_VAR)
            b_has = _contains_sym(b, _T_VAR)
            if a_has and b_has:
                return None
            if lhs.op == "+":
                if a_has:
                    work.append((a, _sub(target, b), g, tg, is_touch, pole_flip))
                else:
                    work.append((b, _sub(target, a), g, tg, is_touch, pole_flip))
                continue
            if lhs.op == "-":
                if a_has:
                    work.append((a, _add(target, b), g, tg, is_touch, pole_flip))
                else:
                    work.append((b, _sub(a, target), g, tg, is_touch, pole_flip))
                continue
            if lhs.op == "*":
                other, sub = (b, a) if a_has else (a, b)
                extra = None if isinstance(other, Num) else Compare("!=", other, _ZERO)
                work.append(
                    (
                        sub,
                        _div(target, other),
                        _and(g, extra),
                        _and(tg, extra),
                        is_touch,
                        pole_flip,
                    )
                )
                continue
            if lhs.op == "/":
                if a_has:
                    extra = None if isinstance(b, Num) else Compare("!=", b, _ZERO)
                    work.append(
                        (a, _mul(target, b), _and(g, extra), _and(tg, extra), is_touch, pole_flip)
                    )
                else:
                    # a / b(t) = target: also flips sign across pole b(t) = 0 when pole_flip!
                    a_nz = (
                        None
                        if (isinstance(a, Num) and _const_val(a) != 0.0)
                        else Compare("!=", a, _ZERO)
                    )
                    if pole_flip:
                        pole_pf = pole_flip if _is_num(target, 0.0) else False
                        work.append((b, _ZERO, _and(g, a_nz), _and(tg, a_nz), False, pole_pf))
                    if not _is_num(target, 0.0):
                        div_extra = _and(Compare("!=", target, _ZERO), a_nz)
                        work.append(
                            (
                                b,
                                _div(a, target),
                                _and(g, div_extra),
                                _and(tg, div_extra),
                                is_touch,
                                False,
                            )
                        )
                continue
            if lhs.op == "^":
                p_val = _const_val(b)
                if a_has and p_val is not None and math.isfinite(p_val) and p_val != 0.0:
                    p = p_val
                    if p == int(p) and (int(p) >= 2 or int(p) <= -1):
                        n_int = int(p)
                        if n_int > 0 and n_int % 2 == 1:
                            # Odd positive integer power (e.g. cube_switch: Aobs^3 = c)
                            work.append(
                                (
                                    a,
                                    _func("root", target, _num(float(n_int))),
                                    g,
                                    tg,
                                    is_touch,
                                    pole_flip,
                                )
                            )
                            continue
                        if n_int > 0 and n_int % 2 == 0:
                            r = _func("root", target, _num(float(n_int)))
                            gt0 = Compare(">", target, _ZERO)
                            eq0 = Compare("==", target, _ZERO)
                            work.append((a, r, _and(g, gt0), _and(tg, gt0), is_touch, False))
                            work.append((a, _neg(r), _and(g, gt0), _and(tg, gt0), is_touch, False))
                            work.append((a, _ZERO, _and(g, eq0), _and(tg, eq0), True, False))
                            continue
                        if n_int < 0:
                            m_int = -n_int
                            if m_int % 2 == 1 and pole_flip:
                                # Odd negative power flips at a(t)=0 (and ±∞ when target==0).
                                pole_pf = pole_flip if _is_num(target, 0.0) else False
                                work.append((a, _ZERO, g, tg, False, pole_pf))
                            if _is_num(target, 0.0):
                                continue
                            inv_t = _div(_ONE, target)
                            nz_t = Compare("!=", target, _ZERO)
                            ng = _and(g, nz_t)
                            ntg = _and(tg, nz_t)
                            if m_int == 1:
                                work.append((a, inv_t, ng, ntg, is_touch, False))
                            elif m_int % 2 == 1:
                                work.append(
                                    (
                                        a,
                                        _func("root", inv_t, _num(float(m_int))),
                                        ng,
                                        ntg,
                                        is_touch,
                                        False,
                                    )
                                )
                            else:
                                r = _func("root", inv_t, _num(float(m_int)))
                                gt0 = Compare(">", target, _ZERO)
                                work.append((a, r, _and(ng, gt0), _and(ntg, gt0), is_touch, False))
                                work.append(
                                    (a, _neg(r), _and(ng, gt0), _and(ntg, gt0), is_touch, False)
                                )
                            continue
                    else:
                        # Non-integer constant power: defined for a >= 0 (or > 0 if p < 0)
                        c_t = Compare(">" if p < 0 else ">=", target, _ZERO)
                        work.append(
                            (
                                a,
                                _pow(target, _div(_ONE, b)),
                                _and(g, c_t),
                                _and(tg, c_t),
                                is_touch,
                                False,
                            )
                        )
                        continue
                if b_has and not a_has:
                    # a ^ b(t) = target => b(t) = log(target) / log(a)
                    pow_extra = _and(
                        _and(Compare(">", target, _ZERO), Compare(">", a, _ZERO)),
                        Compare("!=", a, _ONE),
                    )
                    work.append(
                        (
                            b,
                            _div(_func("log", target), _func("log", a)),
                            _and(g, pow_extra),
                            _and(tg, pow_extra),
                            is_touch,
                            pole_flip,
                        )
                    )
                    continue
                return None

        if isinstance(lhs, Func) and len(lhs.args) == 1:
            u = lhs.args[0]
            fn = lhs.name
            if fn == "exp":
                gt0 = Compare(">", target, _ZERO)
                work.append(
                    (u, _func("log", target), _and(g, gt0), _and(tg, gt0), is_touch, pole_flip)
                )
                continue
            if fn == "expm1":
                t1 = _add(target, _ONE)
                gt0 = Compare(">", t1, _ZERO)
                work.append(
                    (u, _func("log", t1), _and(g, gt0), _and(tg, gt0), is_touch, pole_flip)
                )
                continue
            if fn in ("log", "ln"):
                work.append((u, _func("exp", target), g, tg, is_touch, False))
                continue
            if fn == "log1p":
                work.append((u, _sub(_func("exp", target), _ONE), g, tg, is_touch, False))
                continue
            if fn == "log10":
                work.append((u, _pow(_num(10.0), target), g, tg, is_touch, False))
                continue
            if fn == "log2":
                work.append((u, _pow(_TWO, target), g, tg, is_touch, False))
                continue
            if fn == "sqrt":
                ge0 = Compare(">=", target, _ZERO)
                work.append((u, _pow(target, _TWO), _and(g, ge0), _and(tg, ge0), is_touch, False))
                continue
            if fn == "sinh":
                work.append((u, _func("asinh", target), g, tg, is_touch, pole_flip))
                continue
            if fn == "cosh":
                ac = _func("acosh", target)
                gt1 = Compare(">", target, _ONE)
                eq1 = Compare("==", target, _ONE)
                work.append((u, ac, _and(g, gt1), _and(tg, gt1), is_touch, False))
                work.append((u, _neg(ac), _and(g, gt1), _and(tg, gt1), is_touch, False))
                work.append((u, _ZERO, _and(g, eq1), _and(tg, eq1), True, False))
                continue
            if fn == "tanh":
                lt1 = Compare("<", _func("abs", target), _ONE)
                work.append(
                    (u, _func("atanh", target), _and(g, lt1), _and(tg, lt1), is_touch, pole_flip)
                )
                continue
            if fn == "asinh":
                work.append((u, _func("sinh", target), g, tg, is_touch, pole_flip))
                continue
            if fn == "acosh":
                ge0 = Compare(">=", target, _ZERO)
                work.append(
                    (u, _func("cosh", target), _and(g, ge0), _and(tg, ge0), is_touch, False)
                )
                continue
            if fn == "atanh":
                work.append((u, _func("tanh", target), g, tg, is_touch, False))
                continue
            if fn == "atan":
                half_pi = _div(_PI, _TWO)
                lt = Compare("<", _func("abs", target), half_pi)
                work.append(
                    (u, _func("tan", target), _and(g, lt), _and(tg, lt), is_touch, pole_flip)
                )
                continue
            if fn == "asin":
                half_pi = _div(_PI, _TWO)
                le = Compare("<=", _func("abs", target), half_pi)
                work.append((u, _func("sin", target), _and(g, le), _and(tg, le), is_touch, False))
                continue
            if fn == "acos":
                rng = _and(Compare(">=", target, _ZERO), Compare("<=", target, _PI))
                work.append(
                    (u, _func("cos", target), _and(g, rng), _and(tg, rng), is_touch, False)
                )
                continue
            if fn == "tan":
                up = _as_poly(u, _T_VAR, max_deg=1)
                if up is not None and len(up) == 2 and not _is_num(up[1], 0.0):
                    # up[1]*t + up[0] = atan(target) + k*_pi
                    off = _div(_sub(_func("atan", target), up[0]), up[1])
                    per = _div(_PI, up[1])
                    ng = g if isinstance(up[1], Num) else _and(g, Compare("!=", up[1], _ZERO))
                    periodic.append(
                        _make_periodic(
                            ctx,
                            off,
                            per,
                            use_dt,
                            guard=ng,
                            time_guard=time_guard,
                            touch=is_touch,
                            label=f"{label}.tan",
                        )
                    )
                    if pole_flip:
                        # tan(u) flips sign across its poles u = pi/2 + k*pi (only when
                        # outer peeled chain preserves ±∞ sign flips, e.g. not tan(u)^2).
                        pole_off = _div(_sub(_div(_PI, _TWO), up[0]), up[1])
                        periodic.append(
                            _make_periodic(
                                ctx,
                                pole_off,
                                per,
                                use_dt,
                                guard=ng,
                                time_guard=time_guard,
                                touch=False,
                                label=f"{label}.tan_pole",
                            )
                        )
                    continue
                return None
            if fn in ("sin", "cos"):
                # Solve sin(u) - target = 0 or cos(u) - target = 0 via trig solver!
                trig = _solve_trig(ctx, _sub(lhs, target), use_dt, g, time_guard, is_touch, label)
                if trig is not None:
                    periodic.extend(replace(fam, wave=True) for fam in trig)
                    continue
                return None
        return None

    return terms, periodic


# ─── Single-frequency trig solver ─────────────────────────────────────────────


def _extract_trig(ctx: _BuildCtx, node: Node) -> tuple[Node, Node, Node, Node, str | None] | None:
    """Detect whether ``node`` is a linear combination of ``sin(w*u + phi_i)``
    and ``cos(w*u + phi_i)`` of one common frequency ``w`` plus a constant:
    ``A*sin(w*u) + B*cos(w*u) + D`` (or a single ``amp*sin(w*u + phi) + D`` /
    ``amp*cos(w*u + phi) + D``).

    Returns ``(A, B, w, D, single_kind)`` where:
    - if ``single_kind`` is ``"sin"`` or ``"cos"``, ``(amp, phi, w, D, single_kind)``
      represents ``amp * sin/cos(w*u + phi) + D`` directly without expanding
      angle addition (cleaner trees, exact arithmetic!).
    - if ``single_kind`` is None, ``A*sin(w*u) + B*cos(w*u) + D``.
    """
    # Collect every sin/cos call depending on _T_VAR.
    trig_calls: list[Func] = []
    stack = [node]
    while stack:
        n = stack.pop()
        if (
            isinstance(n, Func)
            and n.name in ("sin", "cos")
            and len(n.args) == 1
            and _contains_sym(n.args[0], _T_VAR)
        ):
            trig_calls.append(n)
            continue
        stack.extend(n.children)
    if not trig_calls:
        return None

    # Deduplicate structurally equal trig calls and parse each argument as w_i*u + phi_i.
    uniq_calls: list[Func] = []
    seen_calls: set[Node] = set()
    for tc in trig_calls:
        if tc not in seen_calls:
            seen_calls.add(tc)
            uniq_calls.append(tc)

    arg_info: list[tuple[str, Node, Node]] = []  # (fn, w, phi)
    base_w: Node | None = None
    for tc in uniq_calls:
        p = _as_poly(tc.args[0], _T_VAR, max_deg=1)
        if p is None or len(p) != 2 or _is_num(p[1], 0.0):
            return None
        phi_i, w_i = p[0], p[1]
        if base_w is None:
            base_w = w_i
            arg_info.append((tc.name, w_i, phi_i))
        else:
            if _structurally_zero(_sub(w_i, base_w), ctx.derived_bodies):
                arg_info.append((tc.name, base_w, phi_i))
            elif _structurally_zero(_add(w_i, base_w), ctx.derived_bodies):
                # Flip sign of argument: sin(-x) = -sin(x), cos(-x) = cos(x)
                arg_info.append(("-" + tc.name, base_w, _neg(phi_i)))
            else:
                return None

    assert base_w is not None
    # Replace each trig call with a slot symbol and verify the outer expression
    # is free of _T_VAR and affine in the slots!
    slots = [f"__bngsim_trig_{i}__" for i in range(len(uniq_calls))]
    held = node
    for tc, slot in zip(uniq_calls, slots, strict=True):
        held = _replace_node(held, tc, Sym(slot))
    if _contains_sym(held, _T_VAR):
        return None

    # Check affine in slots: verify every second derivative is 0 (or direct affine walk).
    coeffs: list[Node] = []
    rem = held
    for slot in slots:
        p = _as_poly(rem, slot, max_deg=1)
        if p is None:
            return None
        c1 = p[1] if len(p) > 1 else _ZERO
        # c1 must not depend on any other slot!
        if _sym_names(c1) & set(slots):
            return None
        coeffs.append(c1)
        rem = p[0] if len(p) > 0 else _ZERO
    const_d = rem

    # Clean fast path: single sin(w*u + phi) or cos(w*u + phi)!
    if len(uniq_calls) == 1:
        fn, w, phi = arg_info[0]
        amp = coeffs[0]
        if _is_num(amp, 0.0):
            return None
        return (amp, phi, w, const_d, fn)

    # General angle addition:
    # sin(w*u + phi) = cos(phi)*sin(w*u) + sin(phi)*cos(w*u)
    # cos(w*u + phi) = -sin(phi)*sin(w*u) + cos(phi)*cos(w*u)
    a_sin: Node = _ZERO
    b_cos: Node = _ZERO
    for c, (fn, _w, phi) in zip(coeffs, arg_info, strict=True):
        if _is_num(c, 0.0):
            continue
        sign_neg = fn.startswith("-")
        base_fn = fn[1:] if sign_neg else fn
        if base_fn == "sin":
            eff_c = _neg(c) if sign_neg else c
            if _is_num(phi, 0.0):
                a_sin = _add(a_sin, eff_c)
            else:
                a_sin = _add(a_sin, _mul(eff_c, _func("cos", phi)))
                b_cos = _add(b_cos, _mul(eff_c, _func("sin", phi)))
        else:
            # cos(-x) == cos(x), so sign_neg does NOT negate cos!
            if _is_num(phi, 0.0):
                b_cos = _add(b_cos, c)
            else:
                a_sin = _add(a_sin, _neg(_mul(c, _func("sin", phi))))
                b_cos = _add(b_cos, _mul(c, _func("cos", phi)))
    return (a_sin, b_cos, base_w, const_d, None)


def _solve_trig(
    ctx: _BuildCtx,
    node: Node,
    use_dt: bool,
    guard: Node | None,
    time_guard: Node | None,
    touch: bool,
    label: str,
) -> list[PeriodicFamily] | None:
    """Solve ``R*sin(w*u + phi) + D = 0`` (or ``cos``) into closed-form
    :class:`PeriodicFamily` entries."""
    ext = _extract_trig(ctx, node)
    if ext is None:
        return None
    p1, p2, w, const_d, single = ext
    w_nz = None if isinstance(w, Num) else Compare("!=", w, _ZERO)
    period = _div(_TWO_PI, w)

    if single == "sin":
        amp, phi = p1, p2
        s = _div(_neg(const_d), amp)
        amp_nz = None if isinstance(amp, Num) else Compare("!=", amp, _ZERO)
        base_g = _and(guard, _and(w_nz, amp_nz))
        # Crossing families: |s| < 1
        cross_g = _and(base_g, Compare("<", _func("abs", s), _ONE))
        asin_s = _func("asin", s)
        off1 = _div(_sub(asin_s, phi), w)
        off2 = _div(_sub(_sub(_PI, asin_s), phi), w)
        fams = [
            _make_periodic(
                ctx,
                off1,
                period,
                use_dt,
                guard=cross_g,
                time_guard=time_guard,
                touch=touch,
                label=f"{label}.sin1",
            ),
            _make_periodic(
                ctx,
                off2,
                period,
                use_dt,
                guard=cross_g,
                time_guard=time_guard,
                touch=touch,
                label=f"{label}.sin2",
            ),
        ]
        # Touch family: |s| == 1 (e.g. event_touch_tie: sin(2*pi*t/10) >= 1)
        touch_g = _and(base_g, Compare("==", _func("abs", s), _ONE))
        off_t = _div(_sub(_mul(_func("sgn", s), _div(_PI, _TWO)), phi), w)
        fams.append(
            _make_periodic(
                ctx,
                off_t,
                period,
                use_dt,
                guard=touch_g,
                time_guard=time_guard,
                touch=True,
                label=f"{label}.sin_touch",
            )
        )
        return fams

    if single == "cos":
        amp, phi = p1, p2
        s = _div(_neg(const_d), amp)
        amp_nz = None if isinstance(amp, Num) else Compare("!=", amp, _ZERO)
        base_g = _and(guard, _and(w_nz, amp_nz))
        cross_g = _and(base_g, Compare("<", _func("abs", s), _ONE))
        acos_s = _func("acos", s)
        off1 = _div(_sub(acos_s, phi), w)
        off2 = _div(_sub(_neg(acos_s), phi), w)
        fams = [
            _make_periodic(
                ctx,
                off1,
                period,
                use_dt,
                guard=cross_g,
                time_guard=time_guard,
                touch=touch,
                label=f"{label}.cos1",
            ),
            _make_periodic(
                ctx,
                off2,
                period,
                use_dt,
                guard=cross_g,
                time_guard=time_guard,
                touch=touch,
                label=f"{label}.cos2",
            ),
        ]
        # Touch: s == 1 -> u = -phi/w; s == -1 -> u = (_pi - phi)/w
        g_pos = _and(base_g, Compare("==", s, _ONE))
        g_neg = _and(base_g, Compare("==", s, _num(-1.0)))
        fams.append(
            _make_periodic(
                ctx,
                _div(_neg(phi), w),
                period,
                use_dt,
                guard=g_pos,
                time_guard=time_guard,
                touch=True,
                label=f"{label}.cos_t1",
            )
        )
        fams.append(
            _make_periodic(
                ctx,
                _div(_sub(_PI, phi), w),
                period,
                use_dt,
                guard=g_neg,
                time_guard=time_guard,
                touch=True,
                label=f"{label}.cos_t2",
            )
        )
        return fams

    # General A*sin(w*u) + B*cos(w*u) + D = 0 -> R*sin(w*u + phi) + D = 0
    a_sin, b_cos = p1, p2
    if _is_num(a_sin, 0.0) and _is_num(b_cos, 0.0):
        return []
    r = _func("hypot", a_sin, b_cos)
    phi = _func("atan2", b_cos, a_sin)
    s = _div(_neg(const_d), r)
    base_g = _and(guard, _and(w_nz, Compare(">", r, _ZERO)))
    cross_g = _and(base_g, Compare("<", _func("abs", s), _ONE))
    asin_s = _func("asin", s)
    off1 = _div(_sub(asin_s, phi), w)
    off2 = _div(_sub(_sub(_PI, asin_s), phi), w)
    touch_g = _and(base_g, Compare("==", _func("abs", s), _ONE))
    off_t = _div(_sub(_mul(_func("sgn", s), _div(_PI, _TWO)), phi), w)
    return [
        _make_periodic(
            ctx,
            off1,
            period,
            use_dt,
            guard=cross_g,
            time_guard=time_guard,
            touch=touch,
            label=f"{label}.trig1",
        ),
        _make_periodic(
            ctx,
            off2,
            period,
            use_dt,
            guard=cross_g,
            time_guard=time_guard,
            touch=touch,
            label=f"{label}.trig2",
        ),
        _make_periodic(
            ctx,
            off_t,
            period,
            use_dt,
            guard=touch_g,
            time_guard=time_guard,
            touch=True,
            label=f"{label}.trig_touch",
        ),
    ]


# ─── Periodic floor/ceil comparison solver ────────────────────────────────────


def _ceil_to_floor(node: Node) -> Node:
    """Replace every ``ceil(x)`` with ``-floor(-x)`` (exact real identity)."""

    def combine(n: Node, kids: list[Node]) -> Node:
        if isinstance(n, Func) and n.name == "ceil" and len(kids) == 1:
            return _neg(_func("floor", _neg(kids[0])))
        if not kids:
            return n
        return _rebuild(n, kids)

    return cast(Node, fold(node, combine))


def _extract_sawtooth(ctx: _BuildCtx, node: Node) -> tuple[Node, Node, Node, Node] | None:
    """Match an affine periodic sawtooth:
    ``scale * (t - outer_off - outer_per * floor((t - outer_off) / outer_per)) + shift``
    (e.g. MODEL1708310001's ``rem_time``).

    Returns ``(outer_off, outer_per, scale, shift)`` or ``None``.
    """
    rewritten = _ceil_to_floor(node)
    floors: list[Func] = []
    stack = [rewritten]
    while stack:
        n = stack.pop()
        if (
            isinstance(n, Func)
            and n.name == "floor"
            and len(n.args) == 1
            and _contains_sym(n.args[0], _T_VAR)
        ):
            floors.append(n)
            continue
        stack.extend(n.children)
    uniq = list(dict.fromkeys(floors))
    if len(uniq) != 1:
        return None
    step = uniq[0]
    arg = step.args[0]
    if _contains_func(arg, ("floor", "ceil", "trunc", "round", "rint")):
        return None
    ap = _as_poly(arg, _T_VAR, max_deg=1)
    if ap is None or len(ap) != 2 or _is_num(ap[1], 0.0):
        return None
    beta, alpha = ap[0], ap[1]
    flat = _replace_node(rewritten, step, Sym(_K_VAR))
    kp = _as_poly(flat, _K_VAR, max_deg=1)
    if kp is None or len(kp) < 2 or _contains_sym(kp[1], _T_VAR):
        return None
    b1 = kp[1]
    up = _as_poly(kp[0], _T_VAR, max_deg=1)
    if up is None or len(up) != 2 or _is_num(up[1], 0.0):
        return None
    b0, a = up[0], up[1]
    if not _structurally_zero(_add(a, _mul(b1, alpha)), ctx.derived_bodies):
        return None
    outer_per = _div(_ONE, alpha)
    outer_off = _div(_neg(beta), alpha)
    # On period m=0 (t = outer_off + tau), flat = a*tau + (a*outer_off + b0).
    shift = _add(_mul(a, outer_off), b0)
    return (outer_off, outer_per, a, shift)


def _make_sub_periodic(
    ctx: _BuildCtx,
    outer_off_var: Node,
    outer_per: Node,
    inner_off: Node,
    inner_per: Node,
    use_dt: bool,
    *,
    include_wrap: bool = True,
    guard: Node | None = None,
    time_guard: Node | None = None,
    touch: bool = False,
    label: str = "",
) -> SubPeriodicFamily:
    oo = _to_t_time(outer_off_var, use_dt)
    ood, oocd = ctx.diff_expr(oo)
    opd, opcd = ctx.diff_expr(outer_per)
    iod, iocd = ctx.diff_expr(inner_off)
    ipd, ipcd = ctx.diff_expr(inner_per)
    return SubPeriodicFamily(
        outer_offset=oo,
        outer_period=outer_per,
        inner_offset=inner_off,
        inner_period=inner_per,
        outer_offset_derivs=MappingProxyType(ood),
        outer_period_derivs=MappingProxyType(opd),
        inner_offset_derivs=MappingProxyType(iod),
        inner_period_derivs=MappingProxyType(ipd),
        outer_offset_clock_derivs=MappingProxyType(oocd),
        outer_period_clock_derivs=MappingProxyType(opcd),
        inner_offset_clock_derivs=MappingProxyType(iocd),
        inner_period_clock_derivs=MappingProxyType(ipcd),
        include_wrap=include_wrap,
        guard=guard,
        time_guard=time_guard,
        touch=touch,
        label=label,
    )


def _solve_periodic_step_compare(
    ctx: _BuildCtx,
    node: Node,
    use_dt: bool,
    uses_shift: bool,
    holds: str,
    guard: Node | None,
    time_guard: Node | None,
    label: str,
    full_guard: Node | None = None,
) -> tuple[list[CrossingTerm], list[PeriodicFamily], list[SubPeriodicFamily]] | None:
    """Solve a floor/ceil comparison:
    - ``floor(alpha*t + beta) == c`` / ``>= c`` (closed-form threshold(s));
    - periodic remainder ``D - (t - s - P*floor((t - s)/P)) = 0``;
    - drifting floor comparison ``a*t + b1*floor(alpha*t + beta) + b0 = 0``
      (e.g. BIOMD0000000589's ``time() <= 24*i + b + incr*i``);
    - two-level periodic remainder ``r(t) - floor(r(t)) = D`` where ``r(t)`` is
      a periodic sawtooth (e.g. MODEL1708310001).
    """
    rewritten = _ceil_to_floor(node)
    # Find outermost floor(...) calls containing _T_VAR (stop descending once inside a floor).
    floors: list[Func] = []
    stack = [rewritten]
    while stack:
        n = stack.pop()
        if (
            isinstance(n, Func)
            and n.name == "floor"
            and len(n.args) == 1
            and _contains_sym(n.args[0], _T_VAR)
        ):
            floors.append(n)
            continue
        stack.extend(n.children)
    if not floors:
        return None
    uniq_floors = list(dict.fromkeys(floors))
    if len(uniq_floors) == 2:
        # Two-level periodic remainder: e.g. `rem_time - floor(rem_time) - D = 0`
        # where `rem_time` itself holds the inner `floor(...)`!
        f_a, f_b = uniq_floors[0], uniq_floors[1]
        if _contains_func(f_a.args[0], ("floor",)) and not _contains_func(f_b.args[0], ("floor",)):
            outer_f = f_a
        elif _contains_func(f_b.args[0], ("floor",)) and not _contains_func(
            f_a.args[0], ("floor",)
        ):
            outer_f = f_b
        else:
            return None
        saw = _extract_sawtooth(ctx, outer_f.args[0])
        if saw is None:
            return None
        outer_off, outer_per, scale, shift = saw
        # On outer period m, outer_f.args[0] = scale * tau + shift
        # (tau = t - (outer_off + m*outer_per)). Verify inner_f actually sits
        # inside outer_f.args[0] and rewritten depends on _T_VAR only through
        # the periodic sawtooth outer_f.args[0] and outer_f.
        inner_f = f_b if outer_f is f_a else f_a
        if not _contains_node(outer_f.args[0], inner_f):
            return None
        chk_saw = _replace_node(rewritten, outer_f, Sym(_K_VAR))
        chk_saw = _replace_node(chk_saw, outer_f.args[0], Sym("__bngsim_saw__"))
        if _contains_sym(chk_saw, _T_VAR):
            return None
        flat_k = _replace_node(rewritten, outer_f, Sym(_K_VAR))
        flat_k = _replace_node(flat_k, inner_f, _ZERO)
        # In flat_k, _T_VAR is `outer_off + tau`; shift _T_VAR -> outer_off + _T_VAR.
        flat_tau = _subst(flat_k, {_T_VAR: _add(outer_off, Sym(_T_VAR))})
        kp = _as_poly(flat_tau, _K_VAR, max_deg=1)
        if kp is None or len(kp) < 2 or _contains_sym(kp[1], _T_VAR):
            return None
        b1 = kp[1]
        up = _as_poly(kp[0], _T_VAR, max_deg=1)
        if up is None or len(up) != 2 or _is_num(up[1], 0.0):
            return None
        b0, a = up[0], up[1]
        if not _structurally_zero(_add(a, _mul(b1, scale)), ctx.derived_bodies):
            return None
        inner_per = _div(_ONE, scale)
        duty_in_tau = _div(_neg(b0), a)
        wrap_in_tau = _div(_neg(shift), scale)
        frac = _add(_mul(scale, duty_in_tau), shift)
        frac_is_zero = _structurally_zero(frac, ctx.derived_bodies)
        frac_is_one = _structurally_zero(_sub(frac, _ONE), ctx.derived_bodies)
        if frac_is_one:
            return ([], [], [])
        nz: Node | None = None if isinstance(scale, Num) else Compare("!=", scale, _ZERO)
        if not isinstance(outer_per, Num):
            nz = _and(nz, Compare("!=", outer_per, _ZERO))
        base_g = _and(guard, nz)
        sub_fams: list[SubPeriodicFamily] = []
        if holds in ("==", "!="):
            eq_g = (
                base_g
                if frac_is_zero
                else _and(base_g, _and(Compare(">=", frac, _ZERO), Compare("<", frac, _ONE)))
            )
            sub_fams.append(
                _make_sub_periodic(
                    ctx,
                    outer_off,
                    outer_per,
                    duty_in_tau,
                    inner_per,
                    use_dt,
                    include_wrap=True,
                    guard=eq_g,
                    time_guard=time_guard,
                    touch=True,
                    label=f"{label}.subrem_eq",
                )
            )
        elif not frac_is_zero:
            strict_g = _and(base_g, _and(Compare(">", frac, _ZERO), Compare("<", frac, _ONE)))
            sub_fams.append(
                _make_sub_periodic(
                    ctx,
                    outer_off,
                    outer_per,
                    duty_in_tau,
                    inner_per,
                    use_dt,
                    include_wrap=True,
                    guard=strict_g,
                    time_guard=time_guard,
                    touch=False,
                    label=f"{label}.subrem_duty",
                )
            )
            sub_fams.append(
                _make_sub_periodic(
                    ctx,
                    outer_off,
                    outer_per,
                    wrap_in_tau,
                    inner_per,
                    use_dt,
                    include_wrap=True,
                    guard=strict_g,
                    time_guard=time_guard,
                    touch=False,
                    label=f"{label}.subrem_wrap",
                )
            )
        return ([], [], sub_fams)

    if len(uniq_floors) != 1:
        return None
    step = uniq_floors[0]
    arg = step.args[0]
    if _contains_func(arg, ("floor", "ceil", "trunc", "round", "rint")):
        return None
    arg_poly = _as_poly(arg, _T_VAR, max_deg=1)
    if arg_poly is None or len(arg_poly) != 2 or _is_num(arg_poly[1], 0.0):
        return None
    beta, alpha = arg_poly[0], arg_poly[1]

    flat = _replace_node(rewritten, step, Sym(_K_VAR))
    kp = _as_poly(flat, _K_VAR, max_deg=1)
    if kp is None or len(kp) < 2:
        return None
    b1 = kp[1]
    if _contains_sym(b1, _T_VAR):
        return None

    # Case A: pure floor threshold `b1 * floor(alpha*t + beta) + b0 = 0` (no bare t!).
    if not _contains_sym(kp[0], _T_VAR):
        b0 = kp[0]
        eff_b1 = b1
        eff_holds = holds
        if eff_holds in ("<", "<="):
            eff_b1 = _neg(eff_b1)
            b0 = _neg(b0)
            eff_holds = ">" if eff_holds == "<" else ">="
        k0 = _div(_neg(b0), eff_b1)
        nz2: Node | None = None if isinstance(alpha, Num) else Compare("!=", alpha, _ZERO)
        if not isinstance(eff_b1, Num):
            nz2 = _and(nz2, Compare("!=", eff_b1, _ZERO))
        # Use full_guard (may contain _T_VAR) for CrossingTerm so time guards are preserved.
        base_g = _and(guard if full_guard is None else full_guard, nz2)
        terms: list[CrossingTerm] = []
        if eff_holds in ("==", "!="):
            # floor(alpha*t + beta) == k0 holds on [k0, k0 + 1) when k0 is an integer.
            int_g = _and(base_g, Compare("==", k0, _func("floor", k0)))
            t1 = _div(_sub(k0, beta), alpha)
            t2 = _div(_sub(_add(k0, _ONE), beta), alpha)
            terms.append(
                _make_term(ctx, t1, use_dt, guard=int_g, touch=False, label=f"{label}.fl_lo")
            )
            terms.append(
                _make_term(ctx, t2, use_dt, guard=int_g, touch=False, label=f"{label}.fl_hi")
            )
        else:
            # eff_b1 * floor(u) + b0 > 0 or >= 0.
            # If eff_b1 > 0: floor(u) >= ceil(k0) (>=) or floor(u) >= floor(k0) + 1 (>).
            # If eff_b1 < 0: floor(u) <= floor(k0), edge at floor(k0)+1 (>=) or ceil(k0) (>).
            thr_ge = _func("ceil", k0)
            thr_gt = _add(_func("floor", k0), _ONE)
            if eff_holds == ">=":
                thr = If(Compare(">", eff_b1, _ZERO), thr_ge, thr_gt)
            else:
                thr = If(Compare(">", eff_b1, _ZERO), thr_gt, thr_ge)
            terms.append(
                _make_term(
                    ctx,
                    _div(_sub(thr, beta), alpha),
                    use_dt,
                    guard=base_g,
                    touch=False,
                    label=f"{label}.fl_thr",
                )
            )
        return (terms, [], [])

    up = _as_poly(kp[0], _T_VAR, max_deg=1)
    if up is None or len(up) != 2 or _is_num(up[1], 0.0):
        return None
    b0, a = up[0], up[1]

    period = _div(_ONE, alpha)
    wrap_off = _div(_neg(beta), alpha)
    duty_off = _div(_neg(b0), a)
    nz3: Node | None = None if isinstance(alpha, Num) else Compare("!=", alpha, _ZERO)
    if not isinstance(a, Num):
        nz3 = _and(nz3, Compare("!=", a, _ZERO))
    base_g = _and(guard, nz3)

    # Repeating condition: a / alpha + b1 == 0  <=>  a + b1 * alpha == 0.
    if _structurally_zero(_add(a, _mul(b1, alpha)), ctx.derived_bodies):
        frac = _add(_mul(alpha, duty_off), beta)
        frac_is_zero = _structurally_zero(frac, ctx.derived_bodies)
        frac_is_one = _structurally_zero(_sub(frac, _ONE), ctx.derived_bodies)
        if frac_is_one:
            return ([], [], [])
        fams: list[PeriodicFamily] = []
        if holds in ("==", "!="):
            eq_g = (
                base_g
                if frac_is_zero
                else _and(base_g, _and(Compare(">=", frac, _ZERO), Compare("<", frac, _ONE)))
            )
            fams.append(
                _make_periodic(
                    ctx,
                    duty_off,
                    period,
                    use_dt,
                    guard=eq_g,
                    time_guard=time_guard,
                    touch=True,
                    label=f"{label}.rem_eq",
                )
            )
        elif frac_is_zero:
            # Residual touches 0 at wrap edges (e.g. `time - P*floor(time/P) <= 0`).
            fams.append(
                _make_periodic(
                    ctx,
                    wrap_off,
                    period,
                    use_dt,
                    guard=base_g,
                    time_guard=time_guard,
                    touch=True,
                    label=f"{label}.rem_touch",
                )
            )
        else:
            strict_inside = _and(base_g, _and(Compare(">", frac, _ZERO), Compare("<", frac, _ONE)))
            fams.append(
                _make_periodic(
                    ctx,
                    duty_off,
                    period,
                    use_dt,
                    guard=strict_inside,
                    time_guard=time_guard,
                    touch=False,
                    label=f"{label}.rem_duty",
                )
            )
            fams.append(
                _make_periodic(
                    ctx,
                    wrap_off,
                    period,
                    use_dt,
                    guard=strict_inside,
                    time_guard=time_guard,
                    touch=False,
                    label=f"{label}.rem_wrap",
                )
            )
        return ([], fams, [])

    # Case B: drifting floor comparison (`a + b1 * alpha != 0`, e.g. BIOMD0000000589:
    # `time() <= 24*i + b + incr*i` where `i = floor(time()/24)`).
    # For cell k, root is `t_k = (-b0/a) + k * (-b1/a)` and lies in cell k iff
    # `k <= alpha*t_k + beta < k + 1`, where `k = (t_k - duty_off) / drift_per`.
    drift_per = _div(_neg(b1), a)
    drift_nz = _and(base_g, Compare("!=", drift_per, _ZERO))
    t_expr = _sub(Time(), Sym(_SHIFT_VAR)) if use_dt else Time()
    alpha_tg = _freeze_shift(alpha, use_dt, uses_shift)
    beta_tg = _freeze_shift(beta, use_dt, uses_shift)
    a_tg = _freeze_shift(a, use_dt, uses_shift)
    b0_tg = _freeze_shift(b0, use_dt, uses_shift)
    b1_tg = _freeze_shift(b1, use_dt, uses_shift)
    duty_off_tg = _freeze_shift(duty_off, use_dt, uses_shift)
    drift_per_tg = _freeze_shift(drift_per, use_dt, uses_shift)
    u_at_t = _add(_mul(alpha_tg, t_expr), beta_tg)
    k_at_t = _div(_sub(t_expr, duty_off_tg), drift_per_tg)
    frac_at_t = _sub(u_at_t, k_at_t)
    # For inequalities, require strict `0 < frac < 1` so wrap-edge hits (`frac == 0`)
    # are adjudicated solely by `drift_wrap`'s exact side-limit flip check.
    lo_cmp = ">=" if holds in ("==", "!=") else ">"
    cell_tg = _and(
        time_guard,
        _and(Compare(lo_cmp, frac_at_t, _ZERO), Compare("<", frac_at_t, _ONE)),
    )
    fams_drift = [
        _make_periodic(
            ctx,
            duty_off,
            drift_per,
            use_dt,
            guard=drift_nz,
            time_guard=cell_tg,
            touch=(holds in ("==", "!=")),
            label=f"{label}.drift_duty",
        )
    ]
    if holds not in ("==", "!="):
        # At wrap edge `u_at_t = k`, snap `k` to integer via `floor(u_at_t + 0.5)` so
        # ExprTk cannot constant-fold `b1 * alpha` into a rounded float before evaluating.
        k_snap = _func("floor", _add(u_at_t, _HALF))
        g_hi = _add(_add(_mul(a_tg, t_expr), _mul(b1_tg, k_snap)), b0_tg)
        g_lo = _sub(g_hi, b1_tg)
        slope_u = _mul(a_tg, alpha_tg)
        pos_lo = _or(
            Compare(">", g_lo, _ZERO),
            Logic("and", Compare("==", g_lo, _ZERO), Compare("<", slope_u, _ZERO)),
        )
        pos_hi = _or(
            Compare(">", g_hi, _ZERO),
            Logic("and", Compare("==", g_hi, _ZERO), Compare(">", slope_u, _ZERO)),
        )
        flip_g = _or(
            Logic("and", pos_lo, _not(pos_hi)),
            Logic("and", _not(pos_lo), pos_hi),
        )
        wrap_tg = _and(time_guard, flip_g)
        fams_drift.append(
            _make_periodic(
                ctx,
                wrap_off,
                period,
                use_dt,
                guard=base_g,
                time_guard=wrap_tg,
                touch=False,
                label=f"{label}.drift_wrap",
            )
        )
    return ([], fams_drift, [])


def _contains_func(node: Node, names: tuple[str, ...]) -> bool:
    name_set = set(names)
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, Func) and n.name in name_set:
            return True
        stack.extend(n.children)
    return False


# ─── D11 numerical bracketing solver ──────────────────────────────────────────


def _has_unbracketable_singularity(node: Node, var: str) -> bool:
    """Detect Zeno / essential-singularity patterns like ``sin(1/(T - t))``
    where a periodic function wraps a denominator depending on ``var``."""
    stack: list[tuple[Node, bool]] = [(node, False)]
    while stack:
        n, in_trig = stack.pop()
        if not _contains_sym(n, var):
            continue
        if isinstance(n, Func) and n.name in ("sin", "cos", "tan", "cot", "sec", "csc"):
            for c in n.children:
                stack.append((c, True))
            continue
        if in_trig:
            if isinstance(n, Arith) and n.op == "/" and _contains_sym(n.right, var):
                return True
            if isinstance(n, Arith) and n.op == "^":
                if _contains_sym(n.left, var) and isinstance(n.right, Num) and n.right.value < 0:
                    return True
                if _contains_sym(n.right, var):
                    return True
            if isinstance(n, Func) and n.name in ("log", "ln", "log10", "log2", "logn"):
                return True
        for c in n.children:
            stack.append((c, in_trig))
    return False


def _collect_poles_and_edges(
    ctx: _BuildCtx, node: Node, use_dt: bool
) -> list[CrossingTerm] | None:
    """Collect any finite poles (denominators depending on ``_T_VAR``) or domain
    edges (``sqrt``/``log`` arguments depending on ``_T_VAR``) as closed-form
    terms so numerical bracketing never bisects across a singularity.

    Returns ``None`` if a pole or domain edge depends on ``_T_VAR`` in a way
    we cannot schedule in closed form.
    """
    special: list[Node] = []
    stack = [node]
    while stack:
        n = stack.pop()
        if not _contains_sym(n, _T_VAR):
            continue
        if isinstance(n, Arith) and n.op == "/" and _contains_sym(n.right, _T_VAR):
            special.append(n.right)
        elif isinstance(n, Arith) and n.op == "^" and _contains_sym(n.left, _T_VAR):
            exp_val = _const_val(n.right)
            if (
                exp_val is None
                or not math.isfinite(exp_val)
                or exp_val != int(exp_val)
                or int(exp_val) < 0
            ):
                special.append(n.left)
        elif isinstance(n, Func) and n.name in ("sqrt", "log", "ln", "log10", "log2", "log1p"):
            arg = _add(n.args[0], _ONE) if n.name == "log1p" else n.args[0]
            if _contains_sym(arg, _T_VAR):
                special.append(arg)
        elif isinstance(n, Func) and n.name == "root" and len(n.args) == 2:
            if _contains_sym(n.args[1], _T_VAR):
                return None
            if _contains_sym(n.args[0], _T_VAR):
                special.append(n.args[0])
        elif isinstance(n, Func) and n.name == "logn" and len(n.args) == 2:
            if _contains_sym(n.args[0], _T_VAR):
                special.append(n.args[0])
            if _contains_sym(n.args[1], _T_VAR):
                special.append(n.args[1])
                special.append(_sub(n.args[1], _ONE))
        elif (
            isinstance(n, Func)
            and n.name in ("tan", "cot", "sec", "csc", "asin", "acos", "acosh", "atanh", "tgamma")
            or isinstance(n, Func)
            and n.name in _STEP_FUNCTIONS
            or isinstance(n, Arith)
            and n.op == "%"
        ):
            return None
        stack.extend(n.children)

    poles: list[CrossingTerm] = []
    for sp_expr in special:
        poly = _as_poly(sp_expr, _T_VAR, max_deg=2)
        if poly is None:
            return None
        if len(poly) == 2:
            poles.extend(_solve_affine(ctx, poly[0], poly[1], use_dt, None, True, "pole"))
        elif len(poly) == 3:
            poles.extend(
                _solve_quadratic(
                    ctx,
                    poly[0],
                    poly[1],
                    poly[2],
                    use_dt,
                    None,
                    True,
                    "pole",
                    _poly_about(sp_expr),
                )
            )
        else:
            return None
    return poles


def _to_eval_residual(node: Node, use_dt: bool, uses_shift: bool) -> Node:
    """Rewrite a residual in ``_T_VAR`` into an ExprTk/C-evaluable tree where
    ``Time()`` is the sweep variable (``t`` or ``dt``), and ``bngsim_scan_shift_``
    holds ``t_ref`` when ``uses_shift`` is True."""
    if not use_dt:
        return _subst(node, {_T_VAR: Time()})
    # Inside `node`, `Time()` currently stands for `t_ref`, and `_T_VAR` stands
    # for `dt`. Move `Time()` -> `Sym(_SHIFT_VAR)` first, then `_T_VAR` -> `Time()`.
    if uses_shift:
        moved = _subst(node, {}, time_repl=Sym(_SHIFT_VAR))
        return _subst(moved, {_T_VAR: Time()})
    return _subst(node, {_T_VAR: Time()})


def _try_numerical_bracket(
    ctx: _BuildCtx,
    expr_in_var: Node,
    use_dt: bool,
    uses_shift: bool,
    guard: Node | None,
    time_guard: Node | None,
    label: str,
    depth: int,
    switch_meta: Switch,
) -> NumericalBracket | None:
    """Attempt D11(b) bracketing by scheduling the turning points ``dg/dt = 0``."""
    if depth >= _MAX_BRACKET_DEPTH:
        return None
    if _has_unbracketable_singularity(expr_in_var, _T_VAR):
        return None
    poles = _collect_poles_and_edges(ctx, expr_in_var, use_dt)
    if poles is None:
        return None

    dg_dt_var = _try_diff(expr_in_var, _T_VAR)
    if dg_dt_var is None or _is_num(dg_dt_var, 0.0):
        return None
    if next(islice(walk(dg_dt_var), _MAX_DERIVATIVE_NODES, None), None) is not None:
        return None

    # Recursively schedule dg/dt = 0 to find every turning point!
    turn_sched: SwitchSchedule | None = None
    if _contains_sym(dg_dt_var, _T_VAR):
        turn_sched = _schedule_zero_expr(
            ctx,
            dg_dt_var,
            use_dt=use_dt,
            uses_shift=uses_shift,
            holds=">",
            switch_meta=switch_meta,
            depth=depth + 1,
            label=f"{label}.turn",
        )
        if turn_sched.form == "root_on_t":
            return None

    # Build evaluable trees for g, dg/dt, dg/dp, dg/dx.
    eval_g = _to_eval_residual(expr_in_var, use_dt, uses_shift)
    eval_dg_dt = _to_eval_residual(dg_dt_var, use_dt, uses_shift)
    dg_dp_raw, dg_dx_raw = ctx.diff_expr(expr_in_var)
    eval_dg_dp = {p: _to_eval_residual(d, use_dt, uses_shift) for p, d in dg_dp_raw.items()}
    eval_dg_dx = {c: _to_eval_residual(d, use_dt, uses_shift) for c, d in dg_dx_raw.items()}

    return NumericalBracket(
        residual=eval_g,
        dg_dt=eval_dg_dt,
        dg_dp=MappingProxyType(eval_dg_dp),
        dg_dx=MappingProxyType(eval_dg_dx),
        uses_dt=use_dt,
        uses_shift=uses_shift,
        turning_schedule=turn_sched,
        poles=tuple(poles),
        guard=guard,
        time_guard=time_guard,
        label=label,
    )


# ─── Zero-surface scheduling dispatcher ───────────────────────────────────────


def _split_guard_t_vs_param(
    guard: Node | None, use_dt: bool, uses_shift: bool
) -> tuple[Node | None, Node | None]:
    """Split a guard into ``(param_guard_at_tref, time_guard_at_T)``."""
    if guard is None:
        return None, None
    # Collect conjuncts of `Logic("and", ...)`
    parts: list[Node] = []
    stack = [guard]
    while stack:
        n = stack.pop()
        if isinstance(n, Logic) and n.op == "and":
            stack.append(n.right)
            stack.append(n.left)
        else:
            parts.append(n)
    p_g: Node | None = None
    t_g: Node | None = None
    for part in parts:
        if _contains_sym(part, _T_VAR):
            # Rewrite _T_VAR -> Time() (absolute crossing time T!).
            # If use_dt is True, dt = T - t_ref, so _T_VAR -> Time() - shift!
            if use_dt:
                tg_part = _subst(part, {}, time_repl=Sym(_SHIFT_VAR)) if uses_shift else part
                tg_part = _subst(tg_part, {_T_VAR: _sub(Time(), Sym(_SHIFT_VAR))})
            else:
                tg_part = _subst(part, {_T_VAR: Time()})
            t_g = _and(t_g, tg_part)
        else:
            p_g = _and(p_g, part)
    return p_g, t_g


def _solve_single_branch(
    ctx: _BuildCtx,
    expr: Node,
    use_dt: bool,
    uses_shift: bool,
    holds: str,
    guard: Node | None,
    depth: int,
    switch_meta: Switch,
    label: str,
) -> tuple[
    str,
    list[CrossingTerm],
    list[PeriodicFamily],
    list[SubPeriodicFamily],
    list[NumericalBracket],
    str,
]:
    """Solve one branch ``expr(_T_VAR) = 0``.

    Returns ``(status, terms, periodic, sub_periodic, numerical, reason)``.
    """
    if not _contains_sym(expr, _T_VAR):
        return ("constant", [], [], [], [], "")

    # Iteratively peel Neg, non-time multiplicative/divisive factors, products,
    # and denominator poles without Python call-stack recursion on AST depth.
    work: list[tuple[Node, str, Node | None, bool, str]] = [(expr, holds, guard, False, label)]
    all_terms: list[CrossingTerm] = []
    all_per: list[PeriodicFamily] = []
    all_subp: list[SubPeriodicFamily] = []
    all_num: list[NumericalBracket] = []

    while work:
        cur_expr, cur_holds, cur_guard, force_touch, cur_label = work.pop()
        if not _contains_sym(cur_expr, _T_VAR):
            continue

        # Strip Neg / constant factors / quotients iteratively.
        while True:
            if isinstance(cur_expr, Neg):
                cur_expr = cur_expr.operand
                cur_holds = _flip_holds(cur_holds)
                continue
            if isinstance(cur_expr, Func) and cur_expr.name == "abs" and len(cur_expr.args) == 1:
                cur_expr = cur_expr.args[0]
                force_touch = True
                continue
            if isinstance(cur_expr, Arith) and cur_expr.op == "/":
                l_has = _contains_sym(cur_expr.left, _T_VAR)
                r_has = _contains_sym(cur_expr.right, _T_VAR)
                if not r_has:
                    # Non-time denominator: preserve sign if floor/ceil inside numerator.
                    if _contains_func(cur_expr.left, ("floor", "ceil")):
                        rv = _const_val(cur_expr.right)
                        if rv is not None and rv != 0.0:
                            if rv < 0.0:
                                cur_holds = _flip_holds(cur_holds)
                            cur_expr = cur_expr.left
                            continue
                        break
                    if not isinstance(cur_expr.right, Num):
                        cur_guard = _and(cur_guard, Compare("!=", cur_expr.right, _ZERO))
                    cur_expr = cur_expr.left
                    continue
                # Denominator depends on _T_VAR: if either side contains floor/ceil,
                # don't strip denominator (sign/step semantics depend on both sides).
                if (l_has and _contains_func(cur_expr.left, ("floor", "ceil"))) or _contains_func(
                    cur_expr.right, ("floor", "ceil")
                ):
                    break
                # Sign also flips across poles den = 0!
                if cur_holds not in ("==", "!="):
                    pole_g = (
                        cur_guard
                        if isinstance(cur_expr.left, Num) and _const_val(cur_expr.left) != 0.0
                        else _and(cur_guard, Compare("!=", cur_expr.left, _ZERO))
                    )
                    work.append((cur_expr.right, ">", pole_g, force_touch, f"{cur_label}.pole"))
                if not l_has:
                    cur_expr = _ZERO
                    break
                cur_guard = _and(cur_guard, Compare("!=", cur_expr.right, _ZERO))
                cur_expr = cur_expr.left
                continue
            if isinstance(cur_expr, Arith) and cur_expr.op == "*":
                l_has = _contains_sym(cur_expr.left, _T_VAR)
                r_has = _contains_sym(cur_expr.right, _T_VAR)
                if l_has and not r_has:
                    if _contains_func(cur_expr.left, ("floor", "ceil")):
                        rv = _const_val(cur_expr.right)
                        if rv is not None and rv != 0.0:
                            if rv < 0.0:
                                cur_holds = _flip_holds(cur_holds)
                            cur_expr = cur_expr.left
                            continue
                        break
                    if not isinstance(cur_expr.right, Num):
                        cur_guard = _and(cur_guard, Compare("!=", cur_expr.right, _ZERO))
                    cur_expr = cur_expr.left
                    continue
                if r_has and not l_has:
                    if _contains_func(cur_expr.right, ("floor", "ceil")):
                        lv = _const_val(cur_expr.left)
                        if lv is not None and lv != 0.0:
                            if lv < 0.0:
                                cur_holds = _flip_holds(cur_holds)
                            cur_expr = cur_expr.right
                            continue
                        break
                    if not isinstance(cur_expr.left, Num):
                        cur_guard = _and(cur_guard, Compare("!=", cur_expr.left, _ZERO))
                    cur_expr = cur_expr.right
                    continue
            break

        if not _contains_sym(cur_expr, _T_VAR):
            continue

        cur_touch = force_touch or (cur_holds in ("==", "!="))
        p_guard, t_guard = _split_guard_t_vs_param(cur_guard, use_dt, uses_shift)

        # 1. Polynomial of degree 1 or 2 (exact closed form — runs BEFORE product
        #    factoring so `(t - c) * (t - c)` is detected as a double root with touch=True!).
        poly = _as_poly(cur_expr, _T_VAR, max_deg=2)
        if poly is not None:
            if len(poly) == 2:
                all_terms.extend(
                    _solve_affine(ctx, poly[0], poly[1], use_dt, cur_guard, cur_touch, cur_label)
                )
            elif len(poly) == 3:
                all_terms.extend(
                    _solve_quadratic(
                        ctx,
                        poly[0],
                        poly[1],
                        poly[2],
                        use_dt,
                        cur_guard,
                        cur_touch,
                        cur_label,
                        _poly_about(cur_expr),
                    )
                )
            continue

        # Product of two time-dependent factors (degree > 2 or transcendental):
        # skip splitting if either factor contains floor/ceil (sign of the other
        # factor varies with t and changes which floor threshold applies).
        if (
            isinstance(cur_expr, Arith)
            and cur_expr.op == "*"
            and not _contains_func(cur_expr.left, ("floor", "ceil"))
            and not _contains_func(cur_expr.right, ("floor", "ceil"))
        ):
            work.append((cur_expr.right, cur_holds, cur_guard, force_touch, f"{cur_label}.R"))
            work.append((cur_expr.left, cur_holds, cur_guard, force_touch, f"{cur_label}.L"))
            continue

        # 2. Rational function P(t)/Q(t) = 0 with deg(P) <= 2 (and poles Q(t) = 0!).
        rat = _as_rational(cur_expr, _T_VAR, max_deg=2)
        if rat is not None:
            p_num, p_den = rat
            den_node = _poly_to_node(p_den, Sym(_T_VAR))
            num_node = _poly_to_node(p_num, Sym(_T_VAR))
            den_at = den_node
            if len(p_num) == 3 and len(p_den) > 1 and not _is_num(p_num[1], 0.0):
                # About the middle of the numerator's roots, as those are found.
                middle = _middle(p_num[1], p_num[2])
                moved = _rational_about(cur_expr, 1)(_add(middle, Sym(_T_VAR)))
                if moved is not None:
                    den_at = _poly_to_node(moved, _sub(Sym(_T_VAR), middle))
            ng = _and(cur_guard, Compare("!=", den_at, _ZERO)) if len(p_den) > 1 else cur_guard
            if len(p_num) == 2:
                all_terms.extend(
                    _solve_affine(ctx, p_num[0], p_num[1], use_dt, ng, cur_touch, cur_label)
                )
            elif len(p_num) == 3:
                all_terms.extend(
                    _solve_quadratic(
                        ctx,
                        p_num[0],
                        p_num[1],
                        p_num[2],
                        use_dt,
                        ng,
                        cur_touch,
                        cur_label,
                        _rational_about(cur_expr, 0),
                    )
                )
            # Poles of Q(t) where P(t) != 0 also flip sign for inequalities!
            if len(p_den) > 1 and cur_holds not in ("==", "!="):
                pg_pole = (
                    cur_guard
                    if isinstance(num_node, Num) and _const_val(num_node) != 0.0
                    else _and(cur_guard, Compare("!=", num_node, _ZERO))
                )
                if len(p_den) == 2:
                    all_terms.extend(
                        _solve_affine(
                            ctx,
                            p_den[0],
                            p_den[1],
                            use_dt,
                            pg_pole,
                            force_touch,
                            f"{cur_label}.pole",
                        )
                    )
                elif len(p_den) == 3:
                    all_terms.extend(
                        _solve_quadratic(
                            ctx,
                            p_den[0],
                            p_den[1],
                            p_den[2],
                            use_dt,
                            pg_pole,
                            force_touch,
                            f"{cur_label}.pole",
                            _rational_about(cur_expr, 1),
                        )
                    )
            continue

        # 3. Single-frequency trig R*sin(w*t + phi) + D = 0.
        trig = _solve_trig(ctx, cur_expr, use_dt, p_guard, t_guard, cur_touch, cur_label)
        if trig is not None:
            all_per.extend(replace(fam, wave=True) for fam in trig)
            continue

        # 4. Periodic floor / ceil comparison (remainder, threshold, drifting, two-level).
        rem = _solve_periodic_step_compare(
            ctx,
            cur_expr,
            use_dt,
            uses_shift,
            cur_holds,
            p_guard,
            t_guard,
            cur_label,
            full_guard=cur_guard,
        )
        if rem is not None:
            r_terms, r_per, r_sub = rem
            all_terms.extend(r_terms)
            all_per.extend(r_per)
            all_subp.extend(r_sub)
            continue

        # 5. Single-occurrence invertible chain (Aobs^3 = c, exp/log/sqrt/tanh/tan, etc.).
        #    Pass p_guard for PeriodicFamily.guard and full_guard=cur_guard for CrossingTerm!
        peeled = _peel_solve(
            ctx,
            cur_expr,
            _ZERO,
            use_dt,
            p_guard,
            t_guard,
            cur_touch,
            cur_label,
            full_guard=cur_guard,
        )
        if peeled is not None:
            p_terms, p_per = peeled
            all_terms.extend(p_terms)
            all_per.extend(p_per)
            continue

        # 6. D11(b): numerical bracketing via turning points dg/dt = 0.
        bracket = _try_numerical_bracket(
            ctx, cur_expr, use_dt, uses_shift, p_guard, t_guard, cur_label, depth, switch_meta
        )
        if bracket is not None:
            all_num.append(bracket)
            continue

        reason = (
            "essential singularity / Zeno accumulation"
            if _has_unbracketable_singularity(cur_expr, _T_VAR)
            else "cannot bracket all crossings of residual"
        )
        return ("root_on_t", [], [], [], [], reason)

    form = (
        "numerical"
        if all_num
        else ("periodic" if (all_per or all_subp) else ("closed" if all_terms else "constant"))
    )
    return (form, all_terms, all_per, all_subp, all_num, "")


def _schedule_zero_expr(
    ctx: _BuildCtx,
    expr_in_var: Node,
    *,
    use_dt: bool,
    uses_shift: bool,
    holds: str,
    switch_meta: Switch,
    depth: int = 0,
    label: str = "",
) -> SwitchSchedule:
    """Build a :class:`SwitchSchedule` for a zero-surface equation ``expr_in_var = 0``."""
    expanded = _numbers_of_conditions(_expand_mod_for_solve(expr_in_var), _T_VAR)
    # Unwrap trivial `abs(u) - 0` / `-abs(u)` BEFORE branch splitting so `abs(u) > 0`
    # is recognized as a touch (`touch=True`) rather than a sign-changing crossing.
    eff_holds = holds
    unwrapped = expanded
    while True:
        if isinstance(unwrapped, Neg):
            unwrapped = unwrapped.operand
            continue
        if (
            isinstance(unwrapped, Arith)
            and unwrapped.op in ("+", "-")
            and _is_num(unwrapped.right, 0.0)
        ):
            unwrapped = unwrapped.left
            continue
        if (
            isinstance(unwrapped, Arith)
            and unwrapped.op in ("+", "-")
            and _is_num(unwrapped.left, 0.0)
        ):
            unwrapped = unwrapped.right
            continue
        break
    if isinstance(unwrapped, Func) and unwrapped.name == "abs" and len(unwrapped.args) == 1:
        expanded = unwrapped.args[0]
        eff_holds = "=="

    def root_on_t(reason: str) -> SwitchSchedule:
        return SwitchSchedule(
            switch_id=switch_meta.id,
            surface_id=switch_meta.surface,
            where=switch_meta.where,
            owner=switch_meta.owner,
            construct=switch_meta.construct,
            reads=switch_meta.reads,
            kind=switch_meta.kind,
            surfaces=switch_meta.surfaces,
            holds=holds,
            in_rhs=switch_meta.in_rhs,
            clocks=switch_meta.clocks,
            names=switch_meta.names,
            form="root_on_t",
            root_residual=_to_eval_residual(expr_in_var, use_dt, uses_shift),
            reason=reason,
        )

    all_terms: list[CrossingTerm] = []
    all_periodic: list[PeriodicFamily] = []
    all_sub_periodic: list[SubPeriodicFamily] = []
    all_numerical: list[NumericalBracket] = []

    # The edges past which the residual is no number, as `sqrt(t - 100) - 2` is before 100. A
    # comparison is false there, and may turn at the edge with no zero of the residual.
    edges = [] if depth else [e for e in domain_edges(expanded) if _contains_sym(e, _T_VAR)]

    # What the crossings of a residual with several pieces, or with an edge, are checked against.
    turns = None
    if edges or _find_split_site(expanded, _T_VAR) is not None:
        condition = Compare(eff_holds, expanded, _ZERO)
        _, turns = _split_guard_t_vs_param(condition, use_dt, uses_shift)

    # The residual, and then each condition that picks one of its pieces: the residual
    # may jump across zero where one of those turns (e.g. `piecewise(t - 2, t > 5, t - 8) > 0`
    # goes from -3 to +3 at t = 5, and `piecewise(1, t > 5, 0) == 1` turns true there).
    work: list[tuple[Node, str, Node | None, int, str]] = [
        (expanded, eff_holds, None, depth, label),
        *((e, ">", _NEVER, depth + 1, f"{label}e{i}") for i, e in enumerate(edges)),
    ]
    for g, op, flips, at_depth, g_label in work:
        branches = _split_branches(g, _T_VAR)
        # A residual left unsplit still holds a piecewise part that reads the time:
        # solved as one piece, it would give the crossings of a smooth stretch and
        # none where a part jumps, and call the switch placed.
        if len(branches) == 1 and _find_split_site(branches[0][0], _T_VAR) is not None:
            return root_on_t(f"more than {_MAX_BRANCHES} branch combinations to split")
        for i, (b_expr, b_guard) in enumerate(branches):
            status, terms, per, subp, num, reason = _solve_single_branch(
                ctx,
                b_expr,
                use_dt,
                uses_shift,
                op,
                _and(flips, b_guard),
                at_depth,
                switch_meta,
                f"{g_label}b{i}" if len(branches) > 1 else g_label,
            )
            if status == "root_on_t":
                return root_on_t(reason)
            all_terms.extend(terms)
            all_periodic.extend(per)
            all_sub_periodic.extend(subp)
            all_numerical.extend(num)
        if flips is None:
            work += [
                (cond, c_op, _jump_flips(eff_holds, one, other), depth + 1, f"{label}j{j}")
                for j, (cond, c_op, one, other) in enumerate(_boundaries(expanded, _T_VAR))
            ]

    if all_numerical:
        form = "numerical"
    elif all_periodic or all_sub_periodic:
        form = "periodic"
    elif all_terms:
        form = "closed"
    else:
        form = "constant"

    return SwitchSchedule(
        switch_id=switch_meta.id,
        surface_id=switch_meta.surface,
        where=switch_meta.where,
        owner=switch_meta.owner,
        construct=switch_meta.construct,
        reads=switch_meta.reads,
        kind=switch_meta.kind,
        surfaces=switch_meta.surfaces,
        holds=holds,
        in_rhs=switch_meta.in_rhs,
        clocks=switch_meta.clocks,
        names=switch_meta.names,
        form=form,
        terms=tuple(all_terms),
        periodic=tuple(all_periodic),
        sub_periodic=tuple(all_sub_periodic),
        numerical=tuple(all_numerical),
        turns=turns,
    )


# ─── Integer / half-integer / table-knot schedulers ───────────────────────────


def _active_table_knots(
    spec: TableSpec | None, fallback_knots: tuple[float, ...]
) -> tuple[float, ...]:
    """The knots a table breaks at (:func:`breaking_knots`)."""
    if spec is None or not spec.ys or len(spec.xs) != len(spec.ys) or len(spec.xs) < 2:
        return fallback_knots
    return tuple(spec.xs[j] for j in breaking_knots(spec.method, spec.xs, spec.ys))


def _schedule_step_surfaces(
    ctx: _BuildCtx,
    sw: Switch,
    expr_in_var: Node,
    use_dt: bool,
    uses_shift: bool,
) -> SwitchSchedule:
    """Schedule ``surfaces in ("integers", "half-integers")``:
    ``floor``, ``ceil``, ``trunc``, ``frac``, ``round``, ``rint``, ``roundn``, ``mod``."""
    half = sw.surfaces == "half-integers"
    if not _contains_sym(expr_in_var, _T_VAR):
        return SwitchSchedule(
            switch_id=sw.id,
            surface_id=sw.surface,
            where=sw.where,
            owner=sw.owner,
            construct=sw.construct,
            reads=sw.reads,
            kind=sw.kind,
            surfaces=sw.surfaces,
            holds=sw.holds,
            in_rhs=sw.in_rhs,
            clocks=sw.clocks,
            names=sw.names,
            form="constant",
        )

    # 1. Affine u(t) = beta + alpha * t -> crossings at (n [+ 0.5] - beta) / alpha.
    poly = _as_poly(expr_in_var, _T_VAR, max_deg=1)
    if poly is not None and len(poly) == 2 and not _is_num(poly[1], 0.0):
        beta, alpha = poly[0], poly[1]
        offset = _div(_sub(_HALF, beta), alpha) if half else _div(_neg(beta), alpha)
        period = _div(_ONE, alpha)
        nz = None if isinstance(alpha, Num) else Compare("!=", alpha, _ZERO)
        fam = _make_periodic(ctx, offset, period, use_dt, guard=nz, label=sw.construct)
        return SwitchSchedule(
            switch_id=sw.id,
            surface_id=sw.surface,
            where=sw.where,
            owner=sw.owner,
            construct=sw.construct,
            reads=sw.reads,
            kind=sw.kind,
            surfaces=sw.surfaces,
            holds=sw.holds,
            in_rhs=sw.in_rhs,
            clocks=sw.clocks,
            names=sw.names,
            form="periodic",
            periodic=(fam,),
        )

    # 2. Single-frequency sinusoid inside floor/ceil/round (e.g. BIOMD0000000083:
    #    ceil(sin(_pi*time()/12.0 + 0.001)/2.0)).
    trig = _extract_trig(ctx, expr_in_var)
    if trig is not None:
        p1, p2, w, shift, single = trig
        if single == "sin":
            amp, phi = p1, p2
        elif single == "cos":
            amp, phi = p1, _add(p2, _div(_PI, _TWO))
        else:
            amp = _func("hypot", p1, p2)
            phi = _func("atan2", p2, p1)
        ad, acd = ctx.diff_expr(amp)
        wd, wcd = ctx.diff_expr(w)
        # Note: for clock switches, phi depends on t_ref as phi_0 - w * t_ref so that
        # sin(w*(t - t_ref) + phi_dt) == sin(w*t + (phi_dt - w*t_ref))!
        abs_phi = _sub(phi, _mul(w, Time())) if use_dt else phi
        pd, pcd = ctx.diff_expr(abs_phi)
        sd, scd = ctx.diff_expr(shift)
        nz = None if isinstance(w, Num) else Compare("!=", w, _ZERO)
        tf = PeriodicTrigIntFamily(
            amp=amp,
            omega=w,
            phi=abs_phi,
            shift=shift,
            amp_derivs=MappingProxyType(ad),
            omega_derivs=MappingProxyType(wd),
            phi_derivs=MappingProxyType(pd),
            shift_derivs=MappingProxyType(sd),
            amp_clock_derivs=MappingProxyType(acd),
            omega_clock_derivs=MappingProxyType(wcd),
            phi_clock_derivs=MappingProxyType(pcd),
            shift_clock_derivs=MappingProxyType(scd),
            half_integers=half,
            guard=nz,
            label=f"{sw.construct}.trig_int",
        )
        return SwitchSchedule(
            switch_id=sw.id,
            surface_id=sw.surface,
            where=sw.where,
            owner=sw.owner,
            construct=sw.construct,
            reads=sw.reads,
            kind=sw.kind,
            surfaces=sw.surfaces,
            holds=sw.holds,
            in_rhs=sw.in_rhs,
            clocks=sw.clocks,
            names=sw.names,
            form="periodic",
            trig_int=(tf,),
        )

    # 3. Nested floor/ceil: e.g. floor(floor(time() + phase) / cyclePeriod)
    #    (BIOMD0000000476).
    if not half:
        nf = _try_nested_floor(ctx, expr_in_var, use_dt, sw.construct)
        if nf is not None:
            return SwitchSchedule(
                switch_id=sw.id,
                surface_id=sw.surface,
                where=sw.where,
                owner=sw.owner,
                construct=sw.construct,
                reads=sw.reads,
                kind=sw.kind,
                surfaces=sw.surfaces,
                holds=sw.holds,
                in_rhs=sw.in_rhs,
                clocks=sw.clocks,
                names=sw.names,
                form="periodic",
                nested_floor=(nf,),
            )

    # 4. Step on a periodic sawtooth: e.g. floor(rem_time) where
    #    rem_time = time() - cycle_int * floor(time() / cycle_int) (MODEL1708310001).
    saw = _extract_sawtooth(ctx, expr_in_var)
    if saw is not None:
        outer_off, outer_per, scale, shift = saw
        in_off = _div(_sub(_HALF, shift), scale) if half else _div(_neg(shift), scale)
        in_per = _div(_ONE, scale)
        saw_nz: Node | None = None if isinstance(scale, Num) else Compare("!=", scale, _ZERO)
        if not isinstance(outer_per, Num):
            saw_nz = _and(saw_nz, Compare("!=", outer_per, _ZERO))
        spf = _make_sub_periodic(
            ctx,
            outer_off,
            outer_per,
            in_off,
            in_per,
            use_dt,
            include_wrap=True,
            guard=saw_nz,
            label=f"{sw.construct}.saw",
        )
        return SwitchSchedule(
            switch_id=sw.id,
            surface_id=sw.surface,
            where=sw.where,
            owner=sw.owner,
            construct=sw.construct,
            reads=sw.reads,
            kind=sw.kind,
            surfaces=sw.surfaces,
            holds=sw.holds,
            in_rhs=sw.in_rhs,
            clocks=sw.clocks,
            names=sw.names,
            form="periodic",
            sub_periodic=(spf,),
        )

    # 5. Piecewise/abs/max/min/clamp branches (e.g. BIOMD0000000408:
    #    floor(abs(time - t0) / period)): split and solve each branch as affine.
    branches = _split_branches(expr_in_var, _T_VAR)
    if len(branches) > 1:
        br_fams: list[PeriodicFamily] = []
        all_ok = True
        for bi, (b_expr, cond) in enumerate(branches):
            if not _contains_sym(b_expr, _T_VAR):
                continue
            b_poly = _as_poly(b_expr, _T_VAR, max_deg=1)
            if b_poly is None or len(b_poly) != 2 or _is_num(b_poly[1], 0.0):
                all_ok = False
                break
            beta, alpha = b_poly[0], b_poly[1]
            offset = _div(_sub(_HALF, beta), alpha) if half else _div(_neg(beta), alpha)
            period = _div(_ONE, alpha)
            pg, tg = (
                _split_guard_t_vs_param(cond, use_dt, uses_shift)
                if cond is not None
                else (None, None)
            )
            nz = None if isinstance(alpha, Num) else Compare("!=", alpha, _ZERO)
            br_fams.append(
                _make_periodic(
                    ctx,
                    offset,
                    period,
                    use_dt,
                    guard=_and(pg, nz),
                    time_guard=tg,
                    label=f"{sw.construct}.b{bi}",
                )
            )
        if all_ok:
            return SwitchSchedule(
                switch_id=sw.id,
                surface_id=sw.surface,
                where=sw.where,
                owner=sw.owner,
                construct=sw.construct,
                reads=sw.reads,
                kind=sw.kind,
                surfaces=sw.surfaces,
                holds=sw.holds,
                in_rhs=sw.in_rhs,
                clocks=sw.clocks,
                names=sw.names,
                form="periodic" if br_fams else "constant",
                periodic=tuple(br_fams),
            )

    return SwitchSchedule(
        switch_id=sw.id,
        surface_id=sw.surface,
        where=sw.where,
        owner=sw.owner,
        construct=sw.construct,
        reads=sw.reads,
        kind=sw.kind,
        surfaces=sw.surfaces,
        holds=sw.holds,
        in_rhs=sw.in_rhs,
        clocks=sw.clocks,
        names=sw.names,
        form="root_on_t",
        root_residual=_to_eval_residual(expr_in_var, use_dt, uses_shift),
        reason=f"nonlinear argument to {sw.construct}",
    )


def _try_nested_floor(
    ctx: _BuildCtx, expr_in_var: Node, use_dt: bool, construct: str
) -> NestedFloorFamily | None:
    """Match ``(floor(alpha*u + beta) + outer_off) / outer_per`` (or ``ceil``)."""
    # Find single inner floor/ceil depending on _T_VAR.
    inners: list[Func] = []
    stack = [expr_in_var]
    while stack:
        n = stack.pop()
        if (
            isinstance(n, Func)
            and n.name in ("floor", "ceil")
            and len(n.args) == 1
            and _contains_sym(n.args[0], _T_VAR)
        ):
            inners.append(n)
            continue
        stack.extend(n.children)
    uniq = list(dict.fromkeys(inners))
    if len(uniq) != 1:
        return None
    inner = uniq[0]
    ap = _as_poly(inner.args[0], _T_VAR, max_deg=1)
    if ap is None or len(ap) != 2 or _is_num(ap[1], 0.0):
        return None
    beta, alpha = ap[0], ap[1]
    replaced = _replace_node(expr_in_var, inner, Sym(_K_VAR))
    if _contains_sym(replaced, _T_VAR):
        return None
    op = _as_poly(replaced, _K_VAR, max_deg=1)
    if op is None or len(op) != 2 or _is_num(op[1], 0.0):
        return None
    o_beta, o_alpha = op[0], op[1]
    in_off = _to_t_time(_div(_neg(beta), alpha), use_dt)
    in_per = _div(_ONE, alpha)
    out_per = _div(_ONE, o_alpha)
    out_off = _div(_neg(o_beta), o_alpha)
    iod, iocd = ctx.diff_expr(in_off)
    ipd, ipcd = ctx.diff_expr(in_per)
    g = None
    if not isinstance(alpha, Num):
        g = _and(g, Compare("!=", alpha, _ZERO))
    if not isinstance(o_alpha, Num):
        g = _and(g, Compare("!=", o_alpha, _ZERO))
    return NestedFloorFamily(
        inner_offset=in_off,
        inner_period=in_per,
        outer_offset=out_off,
        outer_period=out_per,
        inner_offset_derivs=MappingProxyType(iod),
        inner_period_derivs=MappingProxyType(ipd),
        inner_offset_clock_derivs=MappingProxyType(iocd),
        inner_period_clock_derivs=MappingProxyType(ipcd),
        outer_ceil=(construct == "ceil"),
        inner_ceil=(inner.name == "ceil"),
        guard=g,
        label=f"{construct}.nested",
    )


def _schedule_table_switch(
    ctx: _BuildCtx,
    sw: Switch,
    expr_in_var: Node,
    use_dt: bool,
    uses_shift: bool,
) -> SwitchSchedule:
    """Schedule a table function's breakpoints ``index(t) = x_j``."""
    if not _contains_sym(expr_in_var, _T_VAR):
        return SwitchSchedule(
            switch_id=sw.id,
            surface_id=sw.surface,
            where=sw.where,
            owner=sw.owner,
            construct=sw.construct,
            reads=sw.reads,
            kind=sw.kind,
            surfaces=sw.surfaces,
            holds=sw.holds,
            in_rhs=sw.in_rhs,
            clocks=sw.clocks,
            names=sw.names,
            form="constant",
        )

    # Only the knots the table breaks at.
    spec: TableSpec | None = None
    if isinstance(sw.node, Call) and sw.node.name.startswith("tfun_"):
        spec = ctx.table_specs.get(sw.node.name[5:])
    elif isinstance(sw.node, TableFunction):
        spec = TableSpec(
            name=sw.owner,
            index=None,
            method=sw.node.method or "linear",
            xs=tuple(float(x) for x in sw.node.xs),
            ys=tuple(float(y) for y in sw.node.ys),
        )
    knots = _active_table_knots(spec, sw.knots)

    all_terms: list[CrossingTerm] = []
    all_periodic: list[PeriodicFamily] = []
    all_sub_periodic: list[SubPeriodicFamily] = []
    all_numerical: list[NumericalBracket] = []
    for j, xk in enumerate(knots):
        sub = _schedule_zero_expr(
            ctx,
            _sub(expr_in_var, _num(xk)),
            use_dt=use_dt,
            uses_shift=uses_shift,
            holds=">=",
            switch_meta=sw,
            label=f"knot[{j}]",
        )
        if sub.form == "root_on_t":
            return SwitchSchedule(
                switch_id=sw.id,
                surface_id=sw.surface,
                where=sw.where,
                owner=sw.owner,
                construct=sw.construct,
                reads=sw.reads,
                kind=sw.kind,
                surfaces=sw.surfaces,
                holds=sw.holds,
                in_rhs=sw.in_rhs,
                clocks=sw.clocks,
                names=sw.names,
                form="root_on_t",
                root_residual=_to_eval_residual(expr_in_var, use_dt, uses_shift),
                reason=sub.reason,
            )
        all_terms.extend(sub.terms)
        all_periodic.extend(sub.periodic)
        all_sub_periodic.extend(sub.sub_periodic)
        all_numerical.extend(sub.numerical)

    if all_numerical:
        form = "numerical"
    elif all_periodic or all_sub_periodic:
        form = "periodic"
    elif all_terms:
        form = "closed"
    else:
        form = "constant"

    return SwitchSchedule(
        switch_id=sw.id,
        surface_id=sw.surface,
        where=sw.where,
        owner=sw.owner,
        construct=sw.construct,
        reads=sw.reads,
        kind=sw.kind,
        surfaces=sw.surfaces,
        holds=sw.holds,
        in_rhs=sw.in_rhs,
        clocks=sw.clocks,
        names=sw.names,
        form=form,
        terms=tuple(all_terms),
        periodic=tuple(all_periodic),
        sub_periodic=tuple(all_sub_periodic),
        numerical=tuple(all_numerical),
    )


def _schedule_switch(ctx: _BuildCtx, sw: Switch) -> SwitchSchedule:
    """Build the :class:`SwitchSchedule` for one time or clock switch."""
    # Delayed switches or residuals reading a table function cannot be solved
    # symbolically; mark as root_on_t for #2055 (leaving root_residual None
    # since TableFunction/Delay have no C form in _expr_c).
    if sw.delayed:
        return SwitchSchedule(
            switch_id=sw.id,
            surface_id=sw.surface,
            where=sw.where,
            owner=sw.owner,
            construct=sw.construct,
            reads=sw.reads,
            kind=sw.kind,
            surfaces=sw.surfaces,
            holds=sw.holds,
            in_rhs=sw.in_rhs,
            clocks=sw.clocks,
            names=sw.names,
            form="root_on_t",
            reason="delayed residual",
        )
    # Does this switch read any *made* (nonzero-rate) clock?
    made_clocks = [c for c in sw.clocks if c in ctx.clock_trajs and ctx.clock_trajs[c].made]
    use_dt = bool(made_clocks)
    expr_in_var, use_dt, uses_shift = ctx.substitute_clocks(sw.residual, use_dt=use_dt)

    if _has_table_or_delay(expr_in_var, ctx.table_specs):
        return SwitchSchedule(
            switch_id=sw.id,
            surface_id=sw.surface,
            where=sw.where,
            owner=sw.owner,
            construct=sw.construct,
            reads=sw.reads,
            kind=sw.kind,
            surfaces=sw.surfaces,
            holds=sw.holds,
            in_rhs=sw.in_rhs,
            clocks=sw.clocks,
            names=sw.names,
            form="root_on_t",
            reason="table function or delay in residual",
        )

    if sw.surfaces == "zero":
        return _schedule_zero_expr(
            ctx,
            expr_in_var,
            use_dt=use_dt,
            uses_shift=uses_shift,
            holds=sw.holds,
            switch_meta=sw,
        )
    if sw.surfaces in ("integers", "half-integers"):
        return _schedule_step_surfaces(ctx, sw, expr_in_var, use_dt, uses_shift)
    if sw.surfaces == "knots":
        return _schedule_table_switch(ctx, sw, expr_in_var, use_dt, uses_shift)
    return SwitchSchedule(
        switch_id=sw.id,
        surface_id=sw.surface,
        where=sw.where,
        owner=sw.owner,
        construct=sw.construct,
        reads=sw.reads,
        kind=sw.kind,
        surfaces=sw.surfaces,
        holds=sw.holds,
        in_rhs=sw.in_rhs,
        clocks=sw.clocks,
        names=sw.names,
        form="root_on_t",
        root_residual=_to_eval_residual(expr_in_var, use_dt, uses_shift),
        reason=f"unsupported surface type {sw.surfaces!r}",
    )


# ─── Smooth-pulse detection (#1286) on expression trees ───────────────────────


def _rhs_function_names(ctx: _BuildCtx) -> list[str]:
    """Every function a reaction's rate reads, itself or through another, each
    after those it reads."""
    read: dict[str, Node] = {}
    todo = [r.rate[0] for r in ctx.text.reactions if r.rate_law == "functional" and r.rate]
    while todo:
        name = todo.pop()
        body = ctx.func_bodies.get(name)
        if body is None or name in read:
            continue
        read[name] = body
        todo += _sym_names(body) & ctx.func_bodies.keys()
    return list(_topo_order(read))


def _value_bump_calls(tree: Node) -> list[tuple[str, Node]]:
    """Collect ``('exp', q)`` (including ``_e ^ q``) and ``('cosh'|'tanh', u)``
    in value positions of ``tree`` (skipping conditions of ``If`` and
    ``Compare``/``Logic``, matching ``_smooth_pulses._value_calls``)."""
    out: list[tuple[str, Node]] = []
    stack, seen = [tree], {id(tree)}
    while stack:
        n = stack.pop()
        kids = n.children
        if isinstance(n, Func) and n.name in ("exp", "cosh", "tanh"):
            out.append((n.name, n.args[0]))
        elif (
            isinstance(n, Arith)
            and n.op == "^"
            and (
                (isinstance(n.left, Const) and n.left.name == "_e")
                or (isinstance(n.left, Num) and float(n.left.value) == math.e)
            )
        ):
            out.append(("exp", n.right))
        elif isinstance(n, If):
            # Only value branches, never the condition.
            kids = (n.then, n.otherwise)
        elif isinstance(n, (Compare, Logic)):
            continue
        for k in kids:
            if id(k) not in seen:
                seen.add(id(k))
                stack.append(k)
    return out


#: The most places the parts of an expression have in it, for its bumps to be
#: solved for by a formula, which writes each of them out.
_MOST_PLACES = 10_000


def _places(node: Node) -> int:
    """How many places the parts of ``node`` have in it, one it shares counted
    in each."""
    return cast(int, fold_shared(node, lambda _, kids: 1 + sum(cast(list[int], kids))))


class _ClockReads:
    """What the names in a rate law read: state that is no clock's, and a clock
    that goes with the time."""

    def __init__(self, ctx: _BuildCtx) -> None:
        self.ctx = ctx
        self.functions: dict[str, tuple[bool, bool]] = {}

    def of_name(self, name: str) -> tuple[bool, bool]:
        ctx = self.ctx
        if name in ctx.func_bodies:
            return self.functions.get(name, (True, True))
        if name in ctx.dynamic_derived:
            return self.of(ctx.derived_bodies[name])
        if name in ctx.param_set:
            return False, False
        if name in ctx.obs_clock_entries:
            entries = ctx.obs_clock_entries[name]
            return False, any(ctx.clock_trajs[si].made for si, _ in entries)
        return True, False

    def __call__(self, leaf: Node) -> tuple[bool, bool]:
        if isinstance(leaf, Time):
            return False, True
        if isinstance(leaf, (Sym, Call)):
            return self.of_name(leaf.name)
        return isinstance(leaf, TableFunction), False

    def of(self, body: Node) -> tuple[bool, bool]:
        state = clock = False
        for n in walk_shared(body):
            opaque = isinstance(n, (Delay, TableFunction)) or (isinstance(n, Call) and n.args)
            s, c = (True, False) if opaque else (False, False) if n.children else self(n)
            state, clock = state or s, clock or c
        return state, clock


def _detect_smooth_pulses(
    ctx: _BuildCtx,
) -> tuple[tuple[SmoothPulseSchedule, ...], tuple[SmoothTerm, ...]]:
    """Find every smooth narrow bump of time or clocks in the functions the rate
    laws read (#1286, plus #2007's clock residuals like ``a*time() - b*Tobs``):
    those a formula places, and every other smooth function of them that can
    stand still and then move (``_smooth_terms``)."""
    reads = _ClockReads(ctx)
    order = _rhs_function_names(ctx)
    for fname in order:
        reads.functions[fname] = reads.of(ctx.func_bodies[fname])
    if not any(clock for _, clock in reads.functions.values()):
        return (), ()

    pulses: dict[tuple[str, Node, Node], SmoothPulseSchedule] = {}
    shapes: dict[tuple, tuple[str, set[frozenset[str]]]] = {}
    of_function: dict[str, list] = {}
    # From the rate laws down, through the functions that read a clock beside
    # other state. One that reads clocks alone is written out where it is read.
    todo = [r.rate[0] for r in ctx.text.reactions if r.rate_law == "functional" and r.rate]
    met: set[str] = set()
    while todo:
        fname = todo.pop()
        if fname in met or not reads.functions.get(fname, (False, False))[1]:
            continue
        met.add(fname)
        found, followed = terms_in(ctx.func_bodies[fname], reads)
        todo += followed
        for node, factors in found:
            name = node.name if isinstance(node, (Sym, Call)) else None
            parts = of_function.get(name) if name is not None else None
            if parts is None:
                parts = _shapes_of_term(ctx, name or fname, node, pulses)
                if name is not None:
                    of_function[name] = parts
            for uses_dt, ops, owner, inner in parts:
                shapes.setdefault((uses_dt, ops), (owner, set()))[1].add(
                    inner | _written_out(ctx, factors)
                )
    terms = []
    for (uses_dt, ops), (owner, ways) in shapes.items():
        term = SmoothTerm(owner, ops, uses_dt, frozenset(ways))
        terms.append(replace(term, clocks=_clocks_read(ctx, term.reads)))
    return tuple(pulses.values()), tuple(terms)


def _shapes_of_term(
    ctx: _BuildCtx,
    owner: str,
    node: Node,
    pulses: dict[tuple[str, Node, Node], SmoothPulseSchedule],
) -> list[tuple[bool, tuple, str, frozenset[str]]]:
    """The parts of one term that no formula places the stops of, as
    :func:`~bngsim._smooth_terms.shapes_of` has them. Adds to ``pulses`` the
    bumps in it that one does."""
    whole = _normalize_node(_inline_names(node, ctx.func_bodies))
    formulas = _places(whole) <= _MOST_PLACES
    if formulas:
        for kind_fn, arg in _value_bump_calls(whole):
            pulse = _pulse_by_formula(ctx, owner, kind_fn, arg)
            if pulse is not None:
                pulses.setdefault((pulse.kind, pulse.centre, pulse.width), pulse)
    in_t, uses_dt, _ = ctx.substitute_clocks(whole, use_dt=_reads_a_made_clock(ctx, whole))
    try:
        ops = operations(in_t, _T_VAR)
    except NoBounds:
        return []
    return [(uses_dt, part, owner, factors) for part, factors in shapes_of(ops, formulas=formulas)]


def _written_out(ctx: _BuildCtx, factors: frozenset[str]) -> frozenset[str]:
    """The names a term is multiplied by, with each function among them as the names its own
    text is a product of: a function's value is not known before a run."""
    out: set[str] = set()
    todo, seen = list(factors), set(factors)
    while todo:
        name = todo.pop()
        body = ctx.func_bodies.get(name)
        if body is None:
            out.add(name)
            continue
        more = {n for n in names_multiplied(body) if n not in seen}
        seen |= more
        todo += more
    return frozenset(out)


def _clocks_read(ctx: _BuildCtx, names: Iterable[str]) -> frozenset[int]:
    """The clocks that any of ``names``, which no function is among, reads: one that stands at a
    value until an event writes it too."""
    every = _expand_param_names(set(names), ctx.derived_bodies) - ctx.param_set
    return frozenset(si for name in every for si, _ in ctx.obs_clock_entries.get(name, ()))


def _reads_a_made_clock(ctx: _BuildCtx, node: Node) -> bool:
    """Whether ``node`` reads a clock that counts."""
    return any(ctx.clock_trajs[si].made for si in _clocks_read(ctx, _sym_names(node)))


def _pulse_by_formula(
    ctx: _BuildCtx, owner: str, kind_fn: str, arg: Node
) -> SmoothPulseSchedule | None:
    """The bump of ``exp``, ``cosh`` or ``tanh`` of ``arg``, which reads time,
    clocks and parameters alone, where a formula places it."""
    names = _expand_param_names(_sym_names(arg), ctx.derived_bodies)
    arg_t, use_dt, _ = ctx.substitute_clocks(arg, use_dt=_reads_a_made_clock(ctx, arg))
    if not _contains_sym(arg_t, _T_VAR):
        return None
    if kind_fn == "exp":
        poly = _as_poly(arg_t, _T_VAR, max_deg=2)
        if poly is None or len(poly) != 3 or _is_num(poly[2], 0.0):
            return None
        _, b, a = poly
        # If `a` is a positive numeric literal, never a Gaussian bump.
        a_val = _const_val(a)
        if a_val is not None and a_val >= 0.0:
            return None
        kind = "gaussian"
        centre = _div(_neg(b), _mul(_TWO, a))
        width = _div(_ONE, _func("sqrt", _neg(a)))
        reach = _mul(_num(_REACH_EXP), width)
        guard = Compare("<", a, _ZERO)
    else:
        poly = _as_poly(arg_t, _T_VAR, max_deg=1)
        if poly is None or len(poly) != 2 or _is_num(poly[1], 0.0):
            return None
        b, a = poly
        kind = "hyperbolic"
        centre = _div(_neg(b), a)
        width = _div(_ONE, _func("abs", a))
        reach = _mul(_num(_REACH_HYPERBOLIC), width)
        guard = Compare("!=", a, _ZERO)
    return SmoothPulseSchedule(
        owner=owner,
        kind=kind,
        centre=_to_t_time(centre, use_dt),
        width=width,
        reach=reach,
        guard=guard,
        clocks=_clocks_read(ctx, names),
        names=frozenset(names),
    )


# ─── Event-moved schedule mapping (#2056) ─────────────────────────────────────


def _build_event_moves(
    ctx: _BuildCtx,
    switches: tuple[SwitchSchedule, ...],
    pulses: Sequence[SmoothPulseSchedule | SmoothTerm],
) -> tuple[EventMoves, ...]:
    """For each event, list every clock, switch schedule, and smooth pulse it moves."""
    out: list[EventMoves] = []
    for e_idx, ev in enumerate(ctx.text.events):
        assigned = frozenset(sp for sp, _ in ev.assignments)
        # Which clocks does this event move (directly assigned, or whose rate
        # reads an assigned held clock)?
        moved_clocks: set[int] = set()
        for ci, traj in ctx.clock_trajs.items():
            if ci in assigned or (traj.rate_clocks & assigned):
                moved_clocks.add(ci)

        moved_sw = tuple(sw.switch_id for sw in switches if (sw.clocks & moved_clocks))
        moved_pulses = tuple(i for i, p in enumerate(pulses) if (p.clocks & moved_clocks))
        out.append(
            EventMoves(
                event_index=e_idx,
                event_id=ev.id or f"event {e_idx}",
                assigned_species=assigned,
                clocks=tuple(sorted(moved_clocks)),
                switches=moved_sw,
                pulses=moved_pulses,
            )
        )
    return tuple(out)


# ─── Entry points: build_schedule / crossing_schedule ─────────────────────────


def build_schedule(
    text: ModelText,
    table: SwitchTable | None = None,
    *,
    rxn_meta: Sequence[_RxnMeta] | None = None,
    species_meta: Sequence[_SpeciesMeta] | None = None,
    ic_refs: Sequence[tuple[int, int, float]] = (),
    vol_ic_seeds: Sequence[tuple[int, int]] = (),
) -> CrossingSchedule:
    """Work out the crossing schedule of every time and clock switch from
    :class:`ModelText` (and an optional precomputed :class:`SwitchTable`)."""
    if table is None:
        table = read_switches(text)
    ctx = _BuildCtx(
        text,
        table,
        rxn_meta=rxn_meta,
        species_meta=species_meta,
        ic_refs=ic_refs,
        vol_ic_seeds=vol_ic_seeds,
    )
    schedules: list[SwitchSchedule] = []
    for sw in table.switches:
        if sw.reads in ("time", "clock"):
            schedules.append(_schedule_switch(ctx, sw))
    sched_tuple = tuple(schedules)
    by_sw = MappingProxyType({s.switch_id: s for s in sched_tuple})
    root_on_t = tuple(s.switch_id for s in sched_tuple if s.form == "root_on_t")
    pulses, terms = _detect_smooth_pulses(ctx)
    event_moves = _build_event_moves(ctx, sched_tuple, (*pulses, *terms))
    ic_frozen = MappingProxyType({sp: MappingProxyType(d) for sp, d in ctx.ic_derivs.items()})
    return CrossingSchedule(
        table=table,
        clocks=MappingProxyType(ctx.clock_trajs),
        switches=sched_tuple,
        by_switch=by_sw,
        pulses=pulses,
        terms=terms,
        event_moves=event_moves,
        root_on_t=root_on_t,
        derived_params=MappingProxyType({d: ctx.derived_bodies[d] for d in ctx.derived_order}),
        ic_derivs=ic_frozen,
    )


def crossing_schedule(model, *, table: SwitchTable | None = None) -> CrossingSchedule:
    """Work out the crossing schedule of a loaded model (a :class:`bngsim.Model`
    or its C++ core), once per model."""
    core = getattr(model, "_core", model)
    text = ModelText.of(core)
    data = core.codegen_data()
    param_names = [p["name"] for p in data["parameters"]]

    metas: dict[tuple, _RxnMeta] = {}  # a network's reactions have a few between them

    def meta_of(r: dict) -> _RxnMeta:
        said = (r.get("stat_factor", 1.0), r.get("per_species_volume_scaling", False))
        return metas.get(said) or metas.setdefault(said, _RxnMeta(float(said[0]), bool(said[1])))

    rxn_meta = tuple(map(meta_of, data["reactions"]))
    species_meta = tuple(
        _SpeciesMeta(
            amount_valued=bool(s.get("amount_valued", False)),
            volume_factor=float(s.get("volume_factor", 1.0)),
            volume_param=(
                param_names[int(s["volume_param_idx0"])]
                if int(s.get("volume_param_idx0", -1)) >= 0
                else None
            ),
        )
        for s in data["species"]
    )

    refs = list(getattr(core, "species_ic_param_refs", ()))
    divisors = list(getattr(core, "species_ic_param_ref_divisors", ()))
    ic_refs = tuple(
        (int(sp_i), int(p_i), float(divisors[k]) if k < len(divisors) else 1.0)
        for k, (sp_i, p_i) in enumerate(refs)
    )
    vol_seeds_raw = list(getattr(core, "compartment_ic_sens_seeds", ()))
    vol_ic_seeds = tuple((int(a), int(b)) for a, b, _ in vol_seeds_raw)

    return build_schedule(
        text,
        table=table,
        rxn_meta=rxn_meta,
        species_meta=species_meta,
        ic_refs=ic_refs,
        vol_ic_seeds=vol_ic_seeds,
    )


# ─── Numeric evaluation in C++ ExprTk (zero SymPy!) ──────────────────────────


class _ExprTkEval:
    """Thin numeric evaluator over C++ ``core.evaluate_over_times``, caching
    ExprTk text per :class:`Node` on the :class:`CrossingSchedule`."""

    __slots__ = ("core", "sched", "t_ref")

    def __init__(self, sched: CrossingSchedule, core, t_ref: float) -> None:
        self.sched = sched
        self.core = core
        self.t_ref = t_ref

    def scalar(self, node: Node, t: float | None = None, shift: float = 0.0) -> float:
        at = self.t_ref if t is None else t
        v = _const_val(node)
        if v is not None:
            return v
        if isinstance(node, Const) and node.name in CONSTANTS:
            return CONSTANTS[node.name]
        text = self.sched._text(node)
        return float(self.core.evaluate_over_times(text, [at], shift)[0])

    def vector(self, node: Node, times: Sequence[float], shift: float = 0.0) -> list[float]:
        if not times:
            return []
        v = _const_val(node)
        if v is not None:
            return [v] * len(times)
        text = self.sched._text(node)
        arr = self.core.evaluate_over_times(text, times, shift)
        return [float(x) for x in arr]

    def guard(self, node: Node | None, t: float | None = None, shift: float = 0.0) -> bool:
        if node is None:
            return True
        v = self.scalar(node, t=t, shift=shift)
        return math.isfinite(v) and v != 0.0


def _evaluate_schedule(
    sched: CrossingSchedule,
    model,
    t_start: float,
    t_end: float,
    *,
    t_ref: float,
    state: Sequence[float] | None,
    sens_params: Sequence[str] | None,
    include_non_rhs: bool,
    include_triggers: bool,
    include_touches: bool | None,
    stop_budget: int,
    switch_ids: frozenset[int] | None = None,
    pulses_since: float,
    include_pulses: bool,
) -> EvaluatedSchedule:
    if not (math.isfinite(t_start) and math.isfinite(t_end)) or t_end <= t_start:
        return EvaluatedSchedule(crossings=(), pulses=(), root_on_t=(), over_budget=())

    core = getattr(model, "_core", model)
    before = _read_at(sched, core, t_ref, state)
    try:
        return _evaluate_schedule_inner(
            sched,
            core,
            t_start,
            t_end,
            t_ref=t_ref,
            state=state,
            sens_params=sens_params,
            include_non_rhs=include_non_rhs,
            include_triggers=include_triggers,
            include_touches=include_touches,
            stop_budget=stop_budget,
            switch_ids=switch_ids,
            pulses_since=pulses_since,
            include_pulses=include_pulses,
        )
    finally:
        if before is not None:
            core._evaluate_at(*before)


def _read_at(
    sched: CrossingSchedule, core, t_ref: float, state: Sequence[float] | None
) -> tuple[float, list[float]] | None:
    """Evaluates ``core``'s observables and functions at ``(t_ref, state)``, where the model has
    a clock: a schedule's trees read the clocks' observables as the core holds them. Gives the
    time and the state to evaluate them at again once the trees are read
    (``core._evaluate_at``), where ``state`` is given or ``t_ref`` is not where the core
    stands, and None otherwise."""
    if not sched.clocks:
        return None
    t_now = float(getattr(core, "current_time", 0.0))
    now = list(core.get_state())
    core._evaluate_at(t_ref, now if state is None else [float(x) for x in state])
    return None if state is None and t_ref == t_now else (t_now, now)


def _evaluate_schedule_inner(
    sched: CrossingSchedule,
    core,
    t_start: float,
    t_end: float,
    *,
    t_ref: float,
    state: Sequence[float] | None,
    sens_params: Sequence[str] | None,
    include_non_rhs: bool,
    include_triggers: bool,
    include_touches: bool | None,
    stop_budget: int,
    switch_ids: frozenset[int] | None = None,
    pulses_since: float,
    include_pulses: bool,
) -> EvaluatedSchedule:
    ev = _ExprTkEval(sched, core, t_ref)
    wanted_params: frozenset[str] | None = (
        frozenset(sens_params) if sens_params is not None else None
    )

    # Evaluate IC parameter derivatives at t_start (only when t_ref == t_start, or the
    # double before it, where the crossings asked for are to have those on t_ref as well,
    # and the species has not been moved away from its initial baseline).
    ic_vals: dict[int, dict[str, float]] = {}
    if sched.ic_derivs and math.nextafter(t_ref, -math.inf) <= t_start <= t_ref:
        saved = bool(getattr(core, "ic_baseline_saved", False))
        if not saved:
            live = list(core.get_state()) if state is None else [float(x) for x in state]
            baseline = list(core.get_initial_state())
            superseded = set(getattr(core, "ic_superseded_species", ()))
            for sp_i, dmap in sched.ic_derivs.items():
                if sp_i in superseded:
                    continue
                if sp_i < len(live) and sp_i < len(baseline) and live[sp_i] != baseline[sp_i]:
                    continue
                row: dict[str, float] = {}
                for pname, dnode in dmap.items():
                    if wanted_params is not None and pname not in wanted_params:
                        continue
                    v = ev.scalar(dnode)
                    if math.isfinite(v) and v != 0.0:
                        row[pname] = v
                if row:
                    ic_vals[sp_i] = row

    crossings: list[ScheduledCrossing] = []
    root_on_t: list[int] = []
    over_budget: list[OverBudget] = []

    for sw in sched.switches:
        if switch_ids is not None and sw.switch_id not in switch_ids:
            continue
        is_trigger = sw.where == "event trigger"
        if not sw.in_rhs:
            if is_trigger:
                if not include_triggers:
                    continue
            elif not include_non_rhs:
                continue
        if sw.form == "constant":
            continue
        if sw.form == "root_on_t":
            root_on_t.append(sw.switch_id)
            continue

        sw_touches = is_trigger if include_touches is None else include_touches
        sw_crossings, sw_ob = _eval_switch(
            ev,
            sw,
            t_start,
            t_end,
            t_ref,
            wanted_params=wanted_params,
            ic_vals=ic_vals,
            include_touches=sw_touches,
            stop_budget=stop_budget,
        )
        crossings.extend(sw_crossings)
        if sw_ob is not None:
            over_budget.append(sw_ob)

    crossings.sort(key=lambda c: (c.time, c.switch_id))

    # Smooth-pulse stops (#1286).
    pulse_times: set[float] = set()
    for p in sched.pulses if include_pulses else ():
        if not ev.guard(p.guard):
            continue
        centre = ev.scalar(p.centre)
        reach = ev.scalar(p.reach)
        if not (math.isfinite(centre) and math.isfinite(reach) and reach > 0.0):
            continue
        if t_start < centre <= t_end:
            pulse_times.add(centre)
        elif t_end < centre < t_end + reach:
            pulse_times.add(t_end)
    if include_pulses and sched.terms:
        for term, stops in _stops_of_terms(
            ev, sched.terms, pulses_since, t_start, t_end, stop_budget
        ):
            if isinstance(stops, int):
                over_budget.append(OverBudget(None, term.owner, stops, None))
            else:
                pulse_times.update(stops)

    return EvaluatedSchedule(
        crossings=tuple(crossings),
        pulses=tuple(sorted(pulse_times)),
        root_on_t=tuple(root_on_t),
        over_budget=tuple(over_budget),
    )


@functools.lru_cache(maxsize=4096)
def _leaf(name: str) -> Sym:
    """One node for each name, so that :meth:`CrossingSchedule._text` writes it once."""
    return Sym(name)


def _stops_of_terms(
    ev: _ExprTkEval,
    terms: Sequence[SmoothTerm],
    since: float,
    t_start: float,
    t_end: float,
    most: int,
) -> Iterator[tuple[SmoothTerm, list[float] | int]]:
    """Each term with its stops (:meth:`SmoothTerm.stops`)."""
    values: dict[str, float] = {PLANNED_AT: ev.t_ref}

    def value(name: str) -> float:
        v = values.get(name)
        if v is None:
            v = values[name] = ev.scalar(_leaf(name))
        return v

    for term in terms:
        yield term, term.stops(value, ev.t_ref, since, t_start, t_end, most)


def _merge_total_derivs(
    derivs: Mapping[str, float],
    clock_derivs: Mapping[int, float],
    ic_vals: Mapping[int, Mapping[str, float]],
) -> dict[str, float]:
    if not clock_derivs or not ic_vals:
        return dict(derivs)
    total = dict(derivs)
    for sp_i, d_sp in clock_derivs.items():
        if d_sp == 0.0:
            continue
        for pname, dic in ic_vals.get(sp_i, {}).items():
            val = total.get(pname, 0.0) + d_sp * dic
            if val == 0.0:
                total.pop(pname, None)
            else:
                total[pname] = val
    return total


def _moves_apart(ev: _ExprTkEval, sides: Sequence[Node], name: str) -> bool:
    """Whether a small move of ``name``, up or down, takes two sides that are equal apart.
    It does not where both move alike (`T > T`, the end of one window read at the start of
    the next, or `0.3*(T/0.3) > T` on a clock of rate 0.3), or where neither moves (the
    value 1 that an ``if`` on ``name`` gives, against a 1)."""
    sym = Sym(name)
    for up in (1e-3, -1e-3):
        moved = If(Compare("==", sym, _ZERO), _num(up), _mul(sym, _num(1.0 + up)))
        left, right = (_subst(side, {name: moved}) for side in sides)
        size = _size_of_terms(ev, left) + _size_of_terms(ev, right)
        if not abs(ev.scalar(left) - ev.scalar(right)) <= 1e-14 * size:
            return True
    return False


def _size_of_terms(ev: _ExprTkEval, node: Node) -> float:
    """The sizes of the terms of a sum, added: what the rounding of its value goes by."""
    if isinstance(node, Neg):
        return _size_of_terms(ev, node.children[0])
    if isinstance(node, Arith) and node.op in "+-":
        return sum(_size_of_terms(ev, term) for term in node.children)
    return abs(ev.scalar(node))


def _tie_columns(
    ev: _ExprTkEval,
    nodes: Sequence[Node | None],
    wanted: frozenset[str] | None,
    touch: bool = False,
) -> frozenset[str]:
    """The columns of ``wanted`` that a crossing's time has no derivative in
    because parameters tie there: a comparison of parameters that picks the
    crossing's closed form (its guard) or the branch of its derivative (an
    ``if`` or a ``sgn`` in a dT/dp tree) holds with its two sides equal, as
    evaluated. The time's one-sided derivatives differ there: ``max(c, e)``
    at c = e is c on one side and e on the other, and a double root splits
    into two crossings or none. The columns are those of the parameters the
    comparison reads, followed through the derived parameters that read them
    (contract D12). Two parameters a double apart do not tie (D2 (a)), and
    neither do two sides that move alike (`_moves_apart`), but at a ``touch``,
    whose double root is one of `0 == 0` for a parameter that moves it whole.
    Empty where no column is asked for."""
    if not wanted:
        return frozenset()
    names: set[str] = set()
    for root in nodes:
        if root is None:
            continue
        for n in walk(root):
            sides: tuple[Node, ...]
            if isinstance(n, Compare):
                sides = (n.left, n.right)
            elif isinstance(n, Func) and n.name in ("sgn", "sign") and len(n.args) == 1:
                sides = (n.args[0], _ZERO)
            else:
                continue
            read = _sym_names(n)
            if not read or any(isinstance(x, Time) for x in walk(n)):
                continue
            got = [ev.scalar(side) for side in sides]
            if not all(math.isfinite(v) for v in got):
                continue
            if got[0] == got[1]:
                names |= {name for name in read if touch or _moves_apart(ev, sides, name)}
    if not names:
        return frozenset()
    return frozenset(_expand_param_names(names, ev.sched.derived_params) & wanted)


def _eval_deriv_map(
    ev: _ExprTkEval,
    dmap: Mapping[str, Node],
    wanted: frozenset[str] | None,
    t: float | None = None,
    shift: float = 0.0,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for p, node in dmap.items():
        if wanted is not None and p not in wanted:
            continue
        v = ev.scalar(node, t=t, shift=shift)
        if v != 0.0:
            out[p] = v
    return out


def _eval_clock_deriv_map(
    ev: _ExprTkEval,
    cmap: Mapping[int, Node],
    t: float | None = None,
    shift: float = 0.0,
) -> dict[int, float]:
    out: dict[int, float] = {}
    for sp_i, node in cmap.items():
        v = ev.scalar(node, t=t, shift=shift)
        if v != 0.0:
            out[sp_i] = v
    return out


def _turns_within(
    ev: _ExprTkEval, condition: Node, times: Sequence[float], t_ref: float
) -> list[float]:
    """How near each of ``times`` ``condition`` changes: the least of four distances, from
    one double to a billionth of the time, within which it reads both ways, or infinity. A
    clock is read as its line from ``t_ref``, whose rounding is a few doubles of the larger
    of the two times, or more where the clock's own value is large. Nothing is read before
    ``t_ref``: a turn there is one an earlier leg of the run has taken."""
    nears = [
        (math.ulp(t), 1e-15 * size, 1e-12 * size, 1e-9 * size)
        for t in times
        for size in (max(abs(t), abs(t_ref)),)
    ]
    points = [
        p
        for t, near in zip(times, nears, strict=True)
        for p in (t, *(q for d in near for q in (max(t - d, t_ref), t + d)))
    ]
    holds = [math.isfinite(v) and v != 0.0 for v in ev.vector(condition, points, shift=t_ref)]
    out: list[float] = []
    for i, near in enumerate(nears):
        here, *around = holds[9 * i : 9 * i + 9]
        out.append(
            next(
                (d for j, d in enumerate(near) if around[2 * j : 2 * j + 2] != [here] * 2),
                math.inf,
            )
        )
    return out


def _stands_at(
    ev: _ExprTkEval,
    sw: SwitchSchedule,
    time_guard: Node | None,
    times: Sequence[float],
    t_ref: float,
) -> list[float | None]:
    """For each of ``times``, crossings of one piece of ``sw``'s residual: 0 where that piece
    is there (``time_guard``), how near the whole condition turns where it does all the same,
    and None where neither, and it is no crossing of the switch."""
    if time_guard is None or not times:
        return [0.0] * len(times)
    values = ev.vector(time_guard, times, shift=t_ref)
    out: list[float | None] = [0.0 if math.isfinite(v) and v != 0.0 else None for v in values]
    shut = [i for i, there in enumerate(out) if there is None]
    if shut and sw.turns is not None:
        within = _turns_within(ev, sw.turns, [times[i] for i in shut], t_ref)
        for i, d in zip(shut, within, strict=True):
            out[i] = d if math.isfinite(d) else None
    return out


def _nearest_to_their_turn(
    ev: _ExprTkEval, sw: SwitchSchedule, items: list[ScheduledCrossing], t_ref: float
) -> list[ScheduledCrossing]:
    """``items`` without those that only stand for a turn of the condition that is another's:
    one nearer to it, or as near with its own guard open. ``t > max(c, e)`` turns at ``e``
    alone, with ``e`` a double above ``c``."""
    if sw.turns is None or not any(c.turns_within for c in items):
        return items
    times = sorted({c.time for c in items})
    nearest = dict(zip(times, _turns_within(ev, sw.turns, times, t_ref), strict=True))

    its_own = {c.time for c in items if not c.turns_within}

    def stands(c: ScheduledCrossing) -> bool:
        d = c.turns_within
        around = times[bisect_left(times, c.time - d) : bisect_right(times, c.time + d)]
        return not d or not any(
            nearest[t] < d or (nearest[t] == d and t in its_own) for t in around if t != c.time
        )

    return [c for c in items if stands(c)]


def _eval_switch(
    ev: _ExprTkEval,
    sw: SwitchSchedule,
    t_start: float,
    t_end: float,
    t_ref: float,
    *,
    wanted_params: frozenset[str] | None,
    ic_vals: Mapping[int, Mapping[str, float]],
    include_touches: bool,
    stop_budget: int,
) -> tuple[list[ScheduledCrossing], OverBudget | None]:
    out: list[ScheduledCrossing] = []
    ob: OverBudget | None = None

    # 1. Closed-form terms.
    shut: list[tuple[CrossingTerm, float]] = []
    timed: list[tuple[CrossingTerm, float, float]] = []
    for term in sw.terms:
        if term.touch and not include_touches:
            continue
        is_open = ev.guard(term.guard)
        if not is_open and sw.turns is None:
            continue
        tc = ev.scalar(term.time)
        if not math.isfinite(tc) or not (t_start < tc <= t_end):
            continue
        if is_open:
            timed.append((term, tc, 0.0))
        else:
            shut.append((term, tc))
    if shut and sw.turns is not None:
        within = _turns_within(ev, sw.turns, [tc for _, tc in shut], t_ref)
        timed += [(term, tc, near) for (term, tc), near in zip(shut, within, strict=True)]
    for term, tc, near in timed:
        if near == math.inf:
            continue
        d = _eval_deriv_map(ev, term.derivs, wanted_params)
        cd = _eval_clock_deriv_map(ev, term.clock_derivs)
        tot = _merge_total_derivs(d, cd, ic_vals)
        out.append(
            ScheduledCrossing(
                time=tc,
                switch_id=sw.switch_id,
                surface_id=sw.surface_id,
                kind=sw.kind,
                reads=sw.reads,
                where=sw.where,
                touch=term.touch,
                derivs=MappingProxyType(d),
                clock_derivs=MappingProxyType(cd),
                total_derivs=MappingProxyType(tot),
                clocks=sw.clocks,
                kinks=_tie_columns(
                    ev, (term.guard, *term.derivs.values()), wanted_params, term.touch
                ),
                turns_within=near,
            )
        )

    # 2. Periodic linear/trig families.
    for fam in sw.periodic:
        if fam.touch and not include_touches:
            continue
        if not ev.guard(fam.guard):
            continue
        off = ev.scalar(fam.offset)
        per = ev.scalar(fam.period)
        if not (math.isfinite(off) and math.isfinite(per)) or per == 0.0:
            continue
        kr = _int_range(off, per, t_start, t_end)
        if kr is None:
            ob = OverBudget(sw.switch_id, sw.owner, stop_budget + 1, abs(per))
            continue
        k_lo, k_hi = kr
        count = max(0, k_hi - k_lo + 1)
        if count == 0:
            continue
        if count > stop_budget:
            ob = OverBudget(sw.switch_id, sw.owner, count, abs(per))
            continue

        # Evaluate offset and period derivatives ONCE!
        doff = _eval_deriv_map(ev, fam.offset_derivs, wanted_params)
        dper = _eval_deriv_map(ev, fam.period_derivs, wanted_params)
        ocoff = _eval_clock_deriv_map(ev, fam.offset_clock_derivs)
        ocper = _eval_clock_deriv_map(ev, fam.period_clock_derivs)
        all_p = set(doff) | set(dper)
        all_c = set(ocoff) | set(ocper)
        fam_kinks = _tie_columns(
            ev,
            (fam.guard, *fam.offset_derivs.values(), *fam.period_derivs.values()),
            wanted_params,
            fam.touch,
        )

        fam_rounds = fam.wave or _rounds(off, per)
        ks = list(range(k_lo, k_hi + 1))
        times = [off + k * per for k in ks]
        # Filter strictly inside (t_start, t_end] (guards against rounding at ends).
        filtered = [(k, tc) for k, tc in zip(ks, times, strict=True) if t_start < tc <= t_end]
        if not filtered:
            continue
        stands = _stands_at(ev, sw, fam.time_guard, [tc for _, tc in filtered], t_ref)
        for (k, tc), near_k in zip(filtered, stands, strict=True):
            if near_k is None:
                continue
            d = {p: v for p in all_p if (v := doff.get(p, 0.0) + k * dper.get(p, 0.0)) != 0.0}
            cd = {c: v for c in all_c if (v := ocoff.get(c, 0.0) + k * ocper.get(c, 0.0)) != 0.0}
            tot = _merge_total_derivs(d, cd, ic_vals)
            out.append(
                ScheduledCrossing(
                    time=tc,
                    switch_id=sw.switch_id,
                    surface_id=sw.surface_id,
                    kind=sw.kind,
                    reads=sw.reads,
                    where=sw.where,
                    touch=fam.touch,
                    derivs=MappingProxyType(d),
                    clock_derivs=MappingProxyType(cd),
                    total_derivs=MappingProxyType(tot),
                    clocks=sw.clocks,
                    kinks=fam_kinks,
                    turns_within=near_k,
                    rounded=fam_rounds,
                )
            )

    # 3. Periodic trig integer/half-integer families (e.g. ceil(sin(w*t)/2)).
    for tf in sw.trig_int:
        if not ev.guard(tf.guard):
            continue
        amp = ev.scalar(tf.amp)
        w = ev.scalar(tf.omega)
        phi = ev.scalar(tf.phi)
        shift_v = ev.scalar(tf.shift)
        if not all(math.isfinite(x) for x in (amp, w, phi, shift_v)) or amp == 0.0 or w == 0.0:
            continue
        lo_lvl = shift_v - abs(amp)
        hi_lvl = shift_v + abs(amp)
        if not (math.isfinite(lo_lvl) and math.isfinite(hi_lvl)):
            ob = OverBudget(sw.switch_id, sw.owner, stop_budget + 1, None)
            continue
        if tf.half_integers:
            n_lo = math.ceil(lo_lvl - 0.5)
            n_hi = math.floor(hi_lvl - 0.5)
        else:
            n_lo = math.ceil(lo_lvl)
            n_hi = math.floor(hi_lvl)
        if n_hi < n_lo:
            continue
        per = 2.0 * math.pi / w
        if not math.isfinite(per) or per == 0.0:
            ob = OverBudget(sw.switch_id, sw.owner, stop_budget + 1, None)
            continue
        n_levels = n_hi - n_lo + 1
        ratio = abs(t_end - t_start) / abs(per)
        if not math.isfinite(ratio) or ratio > stop_budget or n_levels > stop_budget:
            ob = OverBudget(sw.switch_id, sw.owner, stop_budget + 1, abs(per))
            continue
        est_per_level = max(1, int(ratio) + 2)
        if n_levels * est_per_level * 2 > stop_budget:
            ob = OverBudget(sw.switch_id, sw.owner, n_levels * est_per_level * 2, None)
            continue

        # Evaluate derivatives of (amp, w, phi, shift) ONCE!
        da = _eval_deriv_map(ev, tf.amp_derivs, wanted_params)
        dw = _eval_deriv_map(ev, tf.omega_derivs, wanted_params)
        dphi = _eval_deriv_map(ev, tf.phi_derivs, wanted_params)
        dsh = _eval_deriv_map(ev, tf.shift_derivs, wanted_params)
        ca = _eval_clock_deriv_map(ev, tf.amp_clock_derivs)
        cw = _eval_clock_deriv_map(ev, tf.omega_clock_derivs)
        cphi = _eval_clock_deriv_map(ev, tf.phi_clock_derivs)
        csh = _eval_clock_deriv_map(ev, tf.shift_clock_derivs)
        all_p = set(da) | set(dw) | set(dphi) | set(dsh)
        all_c = set(ca) | set(cw) | set(cphi) | set(csh)
        tf_kinks = _tie_columns(
            ev,
            (
                tf.guard,
                *tf.amp_derivs.values(),
                *tf.omega_derivs.values(),
                *tf.phi_derivs.values(),
                *tf.shift_derivs.values(),
            ),
            wanted_params,
        )

        for n in range(n_lo, n_hi + 1):
            lvl = (n + 0.5) if tf.half_integers else float(n)
            s = (lvl - shift_v) / amp
            if abs(s) > 1.0:
                continue
            if abs(s) == 1.0:
                if not include_touches:
                    continue
                branches_s = [(math.copysign(0.5 * math.pi, s), 0.0, True)]
            else:
                asin_s = math.asin(s)
                inv_rt = 1.0 / math.sqrt(1.0 - s * s)
                branches_s = [(asin_s, inv_rt, False), (math.pi - asin_s, -inv_rt, False)]
            for theta, dtheta_ds, is_touch in branches_s:
                off = (theta - phi) / w
                kr = _int_range(off, per, t_start, t_end)
                if kr is None:
                    ob = OverBudget(sw.switch_id, sw.owner, stop_budget + 1, abs(per))
                    continue
                k_lo, k_hi = kr
                for k in range(k_lo, k_hi + 1):
                    tc = off + k * per
                    if not (t_start < tc <= t_end):
                        continue
                    if tf.time_guard is not None and not ev.guard(
                        tf.time_guard, t=tc, shift=t_ref
                    ):
                        continue
                    # d(tc)/dp = (dtheta_ds * ds/dp - dphi/dp - tc * dw/dp) / w
                    # where ds/dp = (-dsh/dp - s * da/dp) / amp
                    d = {}
                    for p in all_p:
                        ds = (-dsh.get(p, 0.0) - s * da.get(p, 0.0)) / amp
                        v = (dtheta_ds * ds - dphi.get(p, 0.0) - tc * dw.get(p, 0.0)) / w
                        if v != 0.0:
                            d[p] = v
                    cd = {}
                    for c in all_c:
                        ds = (-csh.get(c, 0.0) - s * ca.get(c, 0.0)) / amp
                        v = (dtheta_ds * ds - cphi.get(c, 0.0) - tc * cw.get(c, 0.0)) / w
                        if v != 0.0:
                            cd[c] = v
                    tot = _merge_total_derivs(d, cd, ic_vals)
                    kinks = tf_kinks
                    if is_touch:
                        # The level touches the wave's crest: a column that
                        # moves the crest across it makes two crossings or
                        # none, and has no derivative here.
                        kinks = kinks | frozenset(
                            p for p in all_p if (-dsh.get(p, 0.0) - s * da.get(p, 0.0)) != 0.0
                        )
                    out.append(
                        ScheduledCrossing(
                            time=tc,
                            switch_id=sw.switch_id,
                            surface_id=sw.surface_id,
                            kind=sw.kind,
                            reads=sw.reads,
                            where=sw.where,
                            touch=is_touch,
                            derivs=MappingProxyType(d),
                            clock_derivs=MappingProxyType(cd),
                            total_derivs=MappingProxyType(tot),
                            clocks=sw.clocks,
                            kinks=kinks,
                            rounded=True,
                        )
                    )

    # 4. Nested floor families (BIOMD0000000476).
    for nf in sw.nested_floor:
        if not ev.guard(nf.guard):
            continue
        io = ev.scalar(nf.inner_offset)
        ip = ev.scalar(nf.inner_period)
        oo = ev.scalar(nf.outer_offset)
        op = ev.scalar(nf.outer_period)
        if not all(math.isfinite(x) for x in (io, ip, oo, op)) or ip == 0.0 or op == 0.0:
            continue
        mr = _int_range(io, ip, t_start, t_end)
        if mr is None:
            ob = OverBudget(sw.switch_id, sw.owner, stop_budget + 1, abs(ip))
            continue
        m_lo, m_hi = mr
        # Inner `ceil(u)` jumps between `m - 1` and `m` at `u = m - 1`; `floor(u)` at `u = m`.
        # Expand [m_lo, m_hi] by 1 to account for the inner_ceil shift.
        m_lo -= 1
        m_hi += 1
        # At most `|t_end - t_start| / |ip|` inner steps exist even when |op| < 1.
        eff_per = max(abs(ip), abs(ip * op))
        est_f = abs(t_end - t_start) / eff_per if eff_per > 0.0 else math.inf
        if not math.isfinite(est_f) or est_f > stop_budget:
            ob = OverBudget(sw.switch_id, sw.owner, stop_budget + 1, eff_per)
            continue
        est = int(est_f) + 2
        if est > stop_budget:
            ob = OverBudget(sw.switch_id, sw.owner, est, eff_per)
            continue
        dio = _eval_deriv_map(ev, nf.inner_offset_derivs, wanted_params)
        dip = _eval_deriv_map(ev, nf.inner_period_derivs, wanted_params)
        cio = _eval_clock_deriv_map(ev, nf.inner_offset_clock_derivs)
        cip = _eval_clock_deriv_map(ev, nf.inner_period_clock_derivs)
        all_p = set(dio) | set(dip)
        all_c = set(cio) | set(cip)
        nf_kinks = _tie_columns(
            ev,
            (nf.guard, *nf.inner_offset_derivs.values(), *nf.inner_period_derivs.values()),
            wanted_params,
        )

        def _outer_val(
            m_int: int, _oo: float = oo, _op: float = op, _oc: bool = nf.outer_ceil
        ) -> int:
            v = (m_int - _oo) / _op
            return math.ceil(v) if _oc else math.floor(v)

        # When |op| < 1, iterating over inner integers `m` is O(|t_end - t_start| / |ip|)
        # <= stop_budget, whereas iterating over outer `k` would take O(1/|op|) steps!
        cand_ms: list[int] = []
        if abs(op) < 1.0:
            for m in range(m_lo, m_hi + 1):
                if _outer_val(m - 1) != _outer_val(m):
                    cand_ms.append(m)
        else:
            k1 = (m_lo - oo) / op
            k2 = (m_hi - oo) / op
            if not (math.isfinite(k1) and math.isfinite(k2)):
                ob = OverBudget(sw.switch_id, sw.owner, stop_budget + 1, eff_per)
                continue
            k_lo = math.floor(min(k1, k2)) - 1
            k_hi = math.ceil(max(k1, k2)) + 1
            seen_m: set[int] = set()
            for k in range(k_lo, k_hi + 1):
                val = oo + k * op
                # Step direction flips when op < 0:
                # op > 0: floor jumps at ceil(val), ceil jumps at floor(val) + 1.
                # op < 0: floor jumps at floor(val) + 1, ceil jumps at ceil(val).
                m = math.floor(val) + 1 if (op > 0.0) == nf.outer_ceil else math.ceil(val)
                if m in seen_m:
                    continue
                if _outer_val(m - 1) == _outer_val(m):
                    continue
                seen_m.add(m)
                cand_ms.append(m)

        for m in cand_ms:
            u_step = (m - 1) if nf.inner_ceil else m
            tc = io + u_step * ip
            if not (t_start < tc <= t_end):
                continue
            d = {p: v for p in all_p if (v := dio.get(p, 0.0) + u_step * dip.get(p, 0.0)) != 0.0}
            cd = {c: v for c in all_c if (v := cio.get(c, 0.0) + u_step * cip.get(c, 0.0)) != 0.0}
            tot = _merge_total_derivs(d, cd, ic_vals)
            out.append(
                ScheduledCrossing(
                    time=tc,
                    switch_id=sw.switch_id,
                    surface_id=sw.surface_id,
                    kind=sw.kind,
                    reads=sw.reads,
                    where=sw.where,
                    touch=False,
                    derivs=MappingProxyType(d),
                    clock_derivs=MappingProxyType(cd),
                    total_derivs=MappingProxyType(tot),
                    clocks=sw.clocks,
                    kinks=nf_kinks,
                    rounded=_rounds(io, ip),
                )
            )

    # 4b. Two-level periodic sawtooth families (MODEL1708310001).
    for spf in sw.sub_periodic:
        if spf.touch and not include_touches:
            continue
        if not ev.guard(spf.guard):
            continue
        oo = ev.scalar(spf.outer_offset)
        op = ev.scalar(spf.outer_period)
        io = ev.scalar(spf.inner_offset)
        ip = ev.scalar(spf.inner_period)
        if not all(math.isfinite(x) for x in (oo, op, io, ip)) or op == 0.0 or ip == 0.0:
            continue
        mr = _int_range(oo, op, t_start, t_end)
        if mr is None:
            ob = OverBudget(sw.switch_id, sw.owner, stop_budget + 1, min(abs(op), abs(ip)))
            continue
        m_lo, m_hi = mr
        # Estimate total crossings (guarding overflow for tiny ip).
        ratio_oi = abs(op / ip)
        n_outer = max(0, m_hi - m_lo + 1)
        if not math.isfinite(ratio_oi) or ratio_oi > stop_budget or n_outer > stop_budget:
            ob = OverBudget(sw.switch_id, sw.owner, stop_budget + 1, min(abs(op), abs(ip)))
            continue
        inner_per_outer = max(1, int(ratio_oi) + 2)
        est = n_outer * inner_per_outer
        if est > stop_budget:
            ob = OverBudget(sw.switch_id, sw.owner, est, min(abs(op), abs(ip)))
            continue
        doo = _eval_deriv_map(ev, spf.outer_offset_derivs, wanted_params)
        dop = _eval_deriv_map(ev, spf.outer_period_derivs, wanted_params)
        dio = _eval_deriv_map(ev, spf.inner_offset_derivs, wanted_params)
        dip = _eval_deriv_map(ev, spf.inner_period_derivs, wanted_params)
        coo = _eval_clock_deriv_map(ev, spf.outer_offset_clock_derivs)
        cop = _eval_clock_deriv_map(ev, spf.outer_period_clock_derivs)
        cio = _eval_clock_deriv_map(ev, spf.inner_offset_clock_derivs)
        cip = _eval_clock_deriv_map(ev, spf.inner_period_clock_derivs)
        all_p = set(doo) | set(dop) | set(dio) | set(dip)
        all_c = set(coo) | set(cop) | set(cio) | set(cip)
        spf_kinks = _tie_columns(
            ev,
            (
                spf.guard,
                *spf.outer_offset_derivs.values(),
                *spf.outer_period_derivs.values(),
                *spf.inner_offset_derivs.values(),
                *spf.inner_period_derivs.values(),
            ),
            wanted_params,
        )

        # Range of j such that tau = io + j*ip lies in [0, op) (or (op, 0] if op < 0).
        tau_lo, tau_hi = (0.0, op) if op > 0.0 else (op, 0.0)
        j1 = (tau_lo - io) / ip
        j2 = (tau_hi - io) / ip
        if not (math.isfinite(j1) and math.isfinite(j2)):
            ob = OverBudget(sw.switch_id, sw.owner, stop_budget + 1, min(abs(op), abs(ip)))
            continue
        j_lo = math.floor(min(j1, j2)) - 1
        j_hi = math.ceil(max(j1, j2)) + 1
        valid_js: list[tuple[int | None, float]] = []
        has_zero_tau = False
        for j in range(j_lo, j_hi + 1):
            tau = io + j * ip
            if op > 0.0:
                if (0.0 <= tau < op) if spf.include_wrap else (0.0 < tau < op):
                    valid_js.append((j, tau))
                    if tau == 0.0:
                        has_zero_tau = True
            else:
                if (op < tau <= 0.0) if spf.include_wrap else (op < tau < 0.0):
                    valid_js.append((j, tau))
                    if tau == 0.0:
                        has_zero_tau = True
        # Always include the outer sawtooth wrap boundary (tau = 0, j = None)
        # when include_wrap is True and the inner grid did not land on tau = 0.
        if spf.include_wrap and not has_zero_tau:
            valid_js.append((None, 0.0))

        cands: list[tuple[int, int | None, float]] = []
        for m in range(m_lo, m_hi + 1):
            base_m = oo + m * op
            for j_opt, tau in valid_js:
                tc = base_m + tau
                if t_start < tc <= t_end:
                    cands.append((m, j_opt, tc))
        stands = _stands_at(ev, sw, spf.time_guard, [tc for _, _, tc in cands], t_ref)
        for (m, j_opt, tc), near_m in zip(cands, stands, strict=True):
            if near_m is None:
                continue
            if j_opt is None:
                d = {
                    p: v
                    for p in set(doo) | set(dop)
                    if (v := doo.get(p, 0.0) + m * dop.get(p, 0.0)) != 0.0
                }
                cd = {
                    c: v
                    for c in set(coo) | set(cop)
                    if (v := coo.get(c, 0.0) + m * cop.get(c, 0.0)) != 0.0
                }
            else:
                d = {
                    p: v
                    for p in all_p
                    if (
                        v := doo.get(p, 0.0)
                        + m * dop.get(p, 0.0)
                        + dio.get(p, 0.0)
                        + j_opt * dip.get(p, 0.0)
                    )
                    != 0.0
                }
                cd = {
                    c: v
                    for c in all_c
                    if (
                        v := coo.get(c, 0.0)
                        + m * cop.get(c, 0.0)
                        + cio.get(c, 0.0)
                        + j_opt * cip.get(c, 0.0)
                    )
                    != 0.0
                }
            tot = _merge_total_derivs(d, cd, ic_vals)
            out.append(
                ScheduledCrossing(
                    time=tc,
                    switch_id=sw.switch_id,
                    surface_id=sw.surface_id,
                    kind=sw.kind,
                    reads=sw.reads,
                    where=sw.where,
                    touch=spf.touch,
                    derivs=MappingProxyType(d),
                    clock_derivs=MappingProxyType(cd),
                    total_derivs=MappingProxyType(tot),
                    clocks=sw.clocks,
                    kinks=spf_kinks,
                    turns_within=near_m,
                    rounded=_rounds(oo, op, io, ip),
                )
            )

    # 5. D11(b) numerical bracketing solves!
    for nb in sw.numerical:
        if not ev.guard(nb.guard):
            continue
        nb_cross, nb_ob = _eval_numerical_bracket(
            ev,
            sw,
            nb,
            t_start,
            t_end,
            t_ref,
            wanted_params=wanted_params,
            ic_vals=ic_vals,
            include_touches=include_touches,
            stop_budget=stop_budget,
        )
        out.extend(nb_cross)
        if nb_ob is not None:
            ob = nb_ob

    return _dedup_switch_crossings(_nearest_to_their_turn(ev, sw, out, t_ref)), ob


def _rounds(*values: float) -> bool:
    """Whether a time worked out from ``values`` and whole multiples of them may be rounded:
    it is exact where each is a whole number of millionths, in twos (24, 0.25; not 0.1)."""
    return not all((v * 2.0**20).is_integer() for v in values)


def _int_range(
    offset: float, period: float, t_start: float, t_end: float
) -> tuple[int, int] | None:
    """Integer range ``[k_lo, k_hi]`` covering all ``k`` with
    ``t_start < offset + k * period <= t_end`` (with ±1 slack for rounding).

    Returns ``None`` if the quotient overflows to non-finite float.
    """
    a = (t_start - offset) / period
    b = (t_end - offset) / period
    if not (math.isfinite(a) and math.isfinite(b)):
        return None
    lo = math.floor(min(a, b)) - 1
    hi = math.ceil(max(a, b)) + 1
    return lo, hi


def _eval_numerical_bracket(
    ev: _ExprTkEval,
    sw: SwitchSchedule,
    nb: NumericalBracket,
    t_start: float,
    t_end: float,
    t_ref: float,
    *,
    wanted_params: frozenset[str] | None,
    ic_vals: Mapping[int, Mapping[str, float]],
    include_touches: bool,
    stop_budget: int,
) -> tuple[list[ScheduledCrossing], OverBudget | None]:
    """Bracket every crossing of ``nb.residual = 0`` on ``(t_start, t_end]``
    using its turning points and poles, solve each bracket to the exact double
    in C++ ExprTk, and compute ``dT/dp = -dg_dp / dg_dt`` numerically."""
    cuts: list[float] = [t_start, t_end]
    if nb.turning_schedule is not None:
        turns, turn_ob = _eval_switch(
            ev,
            nb.turning_schedule,
            t_start,
            t_end,
            t_ref,
            wanted_params=frozenset(),
            ic_vals={},
            include_touches=True,
            stop_budget=stop_budget,
        )
        if turn_ob is not None:
            return [], turn_ob
        cuts.extend(c.time for c in turns)
    pole_by_t: dict[float, CrossingTerm] = {}
    for pole in nb.poles:
        if ev.guard(pole.guard):
            pt = ev.scalar(pole.time)
            if math.isfinite(pt) and t_start < pt < t_end:
                cuts.append(pt)
                pole_by_t.setdefault(pt, pole)
    cuts = sorted(set(cuts))

    shift = t_ref if nb.uses_shift else 0.0

    def g_at(t_abs: float) -> float:
        u = (t_abs - t_ref) if nb.uses_dt else t_abs
        return ev.scalar(nb.residual, t=u, shift=shift)

    # Evaluate residual at all partition points in one vectorized C++ call.
    u_cuts = [(c - t_ref) if nb.uses_dt else c for c in cuts]
    g_cuts = ev.vector(nb.residual, u_cuts, shift=shift)

    eq_holds = sw.holds in ("==", "!=")
    roots: list[tuple[float, bool]] = []  # (t_star, is_touch)
    # Track finite side limits per subinterval for pole sign-flip detection.
    n_iv = len(cuts) - 1
    ga_step: list[float] = [math.nan] * n_iv
    gb_step: list[float] = [math.nan] * n_iv
    for i in range(n_iv):
        a, b = cuts[i], cuts[i + 1]
        ga, gb = g_cuts[i], g_cuts[i + 1]
        # Step endpoints off poles/edges BEFORE checking gb == 0.0 so a pole at `a`
        # adjacent to a turning-point zero at `b` still gets a finite interior `ga_step`.
        if not math.isfinite(ga):
            for step_mult in (1e-15, 1e-13, 1e-11):
                cand = max(math.nextafter(a, b), a + step_mult * max(1.0, abs(a)))
                if cand >= b:
                    break
                gv = g_at(cand)
                if math.isfinite(gv):
                    a, ga = cand, gv
                    break
        if not math.isfinite(gb):
            for step_mult in (1e-15, 1e-13, 1e-11):
                cand = min(math.nextafter(b, a), b - step_mult * max(1.0, abs(b)))
                if cand <= a:
                    break
                gv = g_at(cand)
                if math.isfinite(gv):
                    b, gb = cand, gv
                    break
        ga_step[i], gb_step[i] = ga, gb
        # Exact zero at right endpoint b (b <= t_end and b > t_start).
        if gb == 0.0 and math.isfinite(gb):
            # Check if it's a touch (turning point) or equality, vs a real crossing.
            is_touch = eq_holds or (
                i + 1 < len(cuts) - 1 and _same_sign_nonzero(ga, g_cuts[i + 2])
            )
            if not is_touch or include_touches:
                roots.append((b, is_touch))
            continue
        if not (math.isfinite(ga) and math.isfinite(gb)):
            continue
        if ga == 0.0:
            # Left endpoint zero: already handled at i-1 if i > 0; t_start not in (t_start, t_end].
            continue
        if (ga < 0.0 < gb) or (ga > 0.0 > gb):
            t_star = _bisect_to_double(g_at, a, b, ga, gb)
            if t_start < t_star <= t_end and (not eq_holds or include_touches):
                roots.append((t_star, eq_holds))

    # Also detect sign flips across interior poles (e.g. 1/(t - 5) + log((t - 5)^2) - 10 > 0).
    pole_crossings: list[tuple[float, CrossingTerm]] = []
    if not eq_holds and pole_by_t:
        for j in range(1, len(cuts) - 1):
            pt = cuts[j]
            pole_opt = pole_by_t.get(pt)
            if pole_opt is None:
                continue
            g_left = gb_step[j - 1]
            g_right = ga_step[j]
            if (g_left < 0.0 < g_right) or (g_left > 0.0 > g_right):
                pole_crossings.append((pt, pole_opt))

    if not roots and not pole_crossings:
        return [], None

    out: list[ScheduledCrossing] = []
    nb_kinks = _tie_columns(ev, (nb.guard,), wanted_params)
    for pt, pole in pole_crossings:
        [near] = _stands_at(ev, sw, nb.time_guard, [pt], t_ref)
        if near is None:
            continue
        dp = _eval_deriv_map(ev, pole.derivs, wanted_params)
        cdp = _eval_clock_deriv_map(ev, pole.clock_derivs)
        tot = _merge_total_derivs(dp, cdp, ic_vals)
        out.append(
            ScheduledCrossing(
                time=pt,
                switch_id=sw.switch_id,
                surface_id=sw.surface_id,
                kind=sw.kind,
                reads=sw.reads,
                where=sw.where,
                touch=False,
                derivs=MappingProxyType(dp),
                clock_derivs=MappingProxyType(cdp),
                total_derivs=MappingProxyType(tot),
                clocks=sw.clocks,
                kinks=nb_kinks | _tie_columns(ev, tuple(pole.derivs.values()), wanted_params),
                turns_within=near,
                rounded=True,
            )
        )
    for t_star, is_touch in roots:
        [near] = _stands_at(ev, sw, nb.time_guard, [t_star], t_ref)
        if near is None:
            continue
        u_star = (t_star - t_ref) if nb.uses_dt else t_star
        dg_dt_val = ev.scalar(nb.dg_dt, t=u_star, shift=shift)
        d: dict[str, float] = {}
        cd: dict[int, float] = {}
        kinks = nb_kinks
        if math.isfinite(dg_dt_val) and dg_dt_val != 0.0:
            for p, node in nb.dg_dp.items():
                if wanted_params is not None and p not in wanted_params:
                    continue
                gp = ev.scalar(node, t=u_star, shift=shift)
                if gp != 0.0:
                    d[p] = -gp / dg_dt_val
            for c, node in nb.dg_dx.items():
                gx = ev.scalar(node, t=u_star, shift=shift)
                if gx != 0.0:
                    cd[c] = -gx / dg_dt_val
        elif wanted_params:
            # The residual is flat in time here (a touch): a column that
            # moves it makes two crossings or none, and has no derivative.
            kinks = kinks | frozenset(
                p
                for p, node in nb.dg_dp.items()
                if p in wanted_params and ev.scalar(node, t=u_star, shift=shift) != 0.0
            )
        tot = _merge_total_derivs(d, cd, ic_vals)
        out.append(
            ScheduledCrossing(
                time=t_star,
                switch_id=sw.switch_id,
                surface_id=sw.surface_id,
                kind=sw.kind,
                reads=sw.reads,
                where=sw.where,
                touch=is_touch,
                derivs=MappingProxyType(d),
                clock_derivs=MappingProxyType(cd),
                total_derivs=MappingProxyType(tot),
                clocks=sw.clocks,
                kinks=kinks,
                turns_within=near,
                rounded=True,
            )
        )
    return out, None


def _same_sign_nonzero(a: float, b: float) -> bool:
    return (
        math.isfinite(a) and math.isfinite(b) and ((a > 0.0 and b > 0.0) or (a < 0.0 and b < 0.0))
    )


def _bisect_to_double(fn, lo: float, hi: float, flo: float, fhi: float) -> float:
    """Solve ``fn(t) = 0`` on a strict sign-change bracket ``[lo, hi]`` down to
    adjacent IEEE-754 doubles, using secant/bisection hybrid for fast convergence."""
    a, b, fa, fb = lo, hi, flo, fhi
    for _ in range(120):
        if math.nextafter(a, b) >= b:
            break
        # Try secant step inside the inner 80% of the bracket; fall back to midpoint.
        mid = a + 0.5 * (b - a)
        if fa != fb:
            sec = a - fa * (b - a) / (fb - fa)
            margin = 0.05 * (b - a)
            x = sec if math.isfinite(sec) and a + margin < sec < b - margin else mid
        else:
            x = mid
        if x <= a or x >= b:
            x = mid
        if x <= a or x >= b:
            break
        fx = fn(x)
        if fx == 0.0:
            return x
        if not math.isfinite(fx):
            # Fall back to midpoint
            x = mid
            fx = fn(x)
            if fx == 0.0:
                return x
        if (fa < 0.0 and fx < 0.0) or (fa > 0.0 and fx > 0.0):
            a, fa = x, fx
        else:
            b, fb = x, fx
    return a if abs(fa) <= abs(fb) else b


def _dedup_switch_crossings(items: list[ScheduledCrossing]) -> list[ScheduledCrossing]:
    """Deduplicate identical instants produced by adjacent branches of the same
    switch (e.g. a shared endpoint of two piecewise branches)."""
    if len(items) <= 1:
        return items
    items.sort(key=lambda c: c.time)
    out = [items[0]]
    for item in items[1:]:
        if item.time == out[-1].time and item.switch_id == out[-1].switch_id:
            prev = out[-1]
            # Prefer a non-touch crossing over a touch if both land on the same bit.
            keep = item if prev.touch and not item.touch else prev
            # Where the two move the instant apart, which of them it follows
            # depends on the side a column moves it to: it has no derivative
            # in those columns.
            apart = {
                p
                for p in prev.total_derivs.keys() | item.total_derivs.keys()
                if prev.total_derivs.get(p, 0.0) != item.total_derivs.get(p, 0.0)
            }
            out[-1] = replace(
                keep,
                kinks=frozenset(prev.kinks | item.kinks | apart),
                rounded=prev.rounded or item.rounded,
                parts=prev.parts + item.parts,
            )
            continue
        out.append(item)
    return out
