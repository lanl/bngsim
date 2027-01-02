"""A held run's plan, worked out (issue #2052).

A :class:`Planner` works out one plan: a run's, at its start, or that of the rest of a run
once an event has moved the schedule. It evaluates the crossing schedule over the span and
files the crossings by what they turn: a branch slot, or a *line*, which is a scheduled
event's trigger or a trigger slot (:class:`Lines`). It reads each slot and each line off its
probe between two crossings, and lists by time what the run has to do (:class:`Entries`).

``_held_engine`` holds what a model's plans share, and asks for them. ``_held_replan`` keeps a
run's plan between its events. ``docs/development/held-engine.md`` describes both.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Iterable, Mapping, Sequence, Set
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from . import _bngsim_core as _core
from ._crossing_schedule import _STOP_BUDGET
from ._exceptions import NotSupportedError, SensitivityRefusedForParametersError

if TYPE_CHECKING:
    from ._held import Edge

#: How many pieces of a slot's run the plan works out between two looks at the
#: run's clock (``timeout=``): a look costs a clock read, a piece about 5 µs.
_CHECK_EVERY = 4096

#: Where in a piece the plan reads a slot's value: two points at fractions of
#: the piece no switch singles out (2 - phi and phi - 1). A switch can differ at
#: a single time the schedule places no crossing on, and such times are round
#: (a whole day, a half): a piece's middle or end can be one, these two are not.
#: Two reads that differ say the schedule missed a crossing inside the piece.
_READ_AT = (0.3819660112501051, 0.6180339887498949)

#: How far beside its value a clock that stands still is moved, to find the switches that stand on
#: a threshold of it: a few roundings of the value, and next to nothing where that is 0.
_BESIDE = 2.0**-50
_BESIDE_ZERO = 1e-290

#: How many doubles to either side of where the two sides of an equality meet it is looked for on:
#: more than the few roundings each side is worked out in.
_DOUBLES_BESIDE = 8


#: What a refusal tells a user whose model the default does not take (issue #2060): the
#: engine that was the default before, until it is removed (issue #2064).
WAY_BACK = "Pass switches='live' to run it on the engine that was the default before."


def _refuse(code: str, message: str, **details: Any) -> NotSupportedError:
    return NotSupportedError(message, code=code, details=details or None)


class Stops(NamedTuple):
    """How many crossings of one switch a plan has, and what to ask for where there are more."""

    most: int
    shorter: str


#: Of a run.
OF_A_RUN = Stops(_STOP_BUDGET, "Run a shorter span")
#: Of a march of steady_state(), which plans each one to twice ``max_time`` though it ends where
#: the state comes to rest: this many take under a second. A march takes no crossing of a switch
#: of the time that only an output reads (``HeldEngine._outputs_of_time``).
OF_A_MARCH = Stops(100_000, "Give steady_state() a smaller max_time")


def _refuse_over_budget(ev, t_start: float, t_end: float, stops: Stops) -> None:
    """Refuses a plan whose schedule ``ev`` on ``(t_start, t_end]`` has too many stops."""
    if not ev.over_budget:
        return
    ob = ev.over_budget[0]
    if ob.switch_id is None:
        raise _refuse(
            "held.not_supported",
            f"The held engine cannot stop at every smooth pulse of {ob.owner!r} over "
            f"({t_start!r}, {t_end!r}]: it has too many for one run, or does not repeat and is "
            f"too long to search. {stops.shorter}, or pass switches='live'.",
            owner=ob.owner,
        )
    raise _refuse(
        "held.not_supported",
        f"The held engine would stop at about {ob.estimated_count} crossings of switch "
        f"{ob.switch_id} (in {ob.owner!r}) over ({t_start!r}, {t_end!r}], past the "
        f"run's budget of stops. {stops.shorter}, or pass switches='live'.",
        switch=ob.switch_id,
        owner=ob.owner,
    )


# ── Values, clocks and probes ─────────────────────────────────────────────────


@functools.cache
def _instant_at_one() -> float:
    """How far one instant reaches about 1. Read once: a replan asks for it many times, and
    the import alone costs more than what it is asked for."""
    from ._switch_sensitivity import _EPS, _INSTANT_ULPS

    return (_INSTANT_ULPS + 4.0) * _EPS


def _reach(v: float) -> float:
    """How far one instant reaches about ``v``
    (``_switch_sensitivity._same_instant``)."""
    return _instant_at_one() * max(abs(v), 1.0)


def _same_instant(a: float, b: float) -> bool:
    """Whether two times, or two values of one counter clock, are one instant, as
    ``_switch_sensitivity._same_instant`` has it."""
    return abs(a - b) <= _instant_at_one() * max(abs(a), abs(b), 1.0)


def _same(a: float, b: float) -> bool:
    """Whether two slot values are one value, NaN included."""
    return a == b or (math.isnan(a) and math.isnan(b))


def _inside(a: float, b: float) -> list[float]:
    """The times a piece ``(a, b)`` is read at (:data:`_READ_AT`): none where it is too narrow
    to have a double inside."""
    return [t for t in (a + (b - a) * f for f in _READ_AT) if a < t < b]


def read_points(
    a: float,
    b: float,
    edges: Sequence[Edge],
    probe: Callable[[float, int], float],
    pulses: Callable[[], Iterable[float]],
) -> list[float]:
    """The times what holds on a piece ``(a, b)`` is read at: those of :func:`_inside`, or, where
    one of ``edges`` (the switches read there that can round onto their surfaces) is on its
    surface at one of these, a time at which none is, if there is any.

    ``max(0, exp(-time))`` crosses nowhere. Read in the middle of a run to 2,000, where the
    exponential is 0 to the last digit, it held 0 for the whole run (#2060). So the piece is
    searched: near its ends, down to a billionth of it, then evenly, then at the ``pulses``, the
    times of the narrow peaks the schedule has found."""
    inside = _inside(a, b)

    def on_an_edge(t: float) -> bool:
        return any(e.on_it(functools.partial(probe, t)) for e in edges)

    if not edges or not any(map(on_an_edge, inside)):
        return inside
    width, near = b - a, 8 * max(_reach(a), _reach(b))
    ends = [d for i in range(1, 10) if (d := width * _READ_AT[0] * 10.0**-i) > near]
    for t in (
        *inside,
        *(t for d in ends for t in (a + d, b - d)),
        *(a + width * (i + _READ_AT[0]) / 16 for i in range(16)),
        *pulses(),
    ):
        if a < t < b and not on_an_edge(t):
            return [t]
    return inside


def moving_clocks(schedule, live, t_start: float, y: list[float]) -> list[tuple[int, float]]:
    """Each counter clock that moves from the run's start ``y``, with its
    rate there: ``(species, r_i)``."""
    rates = schedule.clock_rates(live, t_start, y) if schedule.clocks else {}
    return [(i, r) for i, r in rates.items() if r != 0.0]


def _clock_at(start: float, rate: float, t: float, t_start: float) -> float:
    """Where a counter clock that stands at ``start`` at ``t_start`` and moves
    at ``rate`` stands at ``t``: ``x_i(t_start) + r_i·(t - t_start)``
    (contract D7)."""
    return start + rate * (t - t_start)


def state_at(
    t_start: float, y: list[float], moving: list[tuple[int, float]]
) -> Callable[[float], list[float]]:
    """The state a scheduled slot's probe reads at ``t``: the run's start ``y``, with each
    counter clock of ``moving`` where it stands at ``t`` (:func:`_clock_at`)."""
    if not moving:
        return lambda t: y

    def at(t: float) -> list[float]:
        z = list(y)
        for i, r in moving:
            z[i] = _clock_at(y[i], r, t, t_start)
        return z

    return at


def _probe_reader(live, at: Callable[[float], list[float]]) -> Callable[[float, int], float]:
    """Slot ``k``'s probe at ``t``, read on ``live`` at the state ``at(t)``;
    all the probes at one time are read once."""
    probes: dict[float, list[float]] = {}

    def probe(t: float, k: int) -> float:
        got = probes.get(t)
        if got is None:
            got = list(live._evaluate_probes(t, at(t)))
            probes[t] = got
        return float(got[k])

    return probe


def _within_clock_rounding(x: list[float], z: list[float]) -> bool:
    """Whether the state the probes read moves between ``x`` and ``z``, and
    no further than rounding: some counter clock moves, and each stays within
    one instant of where it was, as ``_switch_sensitivity._same_instant`` reads
    two values of one counter clock (#737). Nothing else in the state moves.

    The probe reads each clock at x_i(t_start) + r_i·(t - t_start), rounded
    once more than the schedule's crossing time is, so in the last few ulps
    after a crossing the reads of a piece can sit on either side of the
    clock's threshold, or both on the side before it."""
    moved = False
    for u, v in zip(x, z, strict=True):
        if u != v:
            if not _same_instant(u, v):
                return False
            moved = True
    return moved


# ── How a crossing moves with the run's columns ───────────────────────────────


def _crossing_tau(c, columns: Sequence[str], n_ic: int, start) -> tuple[float, ...]:
    """A crossing's τ = ∂t*/∂θ in each column: its dT/dp in each parameter
    column, NaN in one the crossing time has no derivative in
    (``ScheduledCrossing.kinks``), and 0 in each initial-value column, which
    moves no crossing of the time; plus, for a crossing on a counter clock,
    each dT/dx_i times the clock's row of the columns where the run starts
    (``start``, by species), since the schedule's dT/dp holds the clock's
    starting value fixed. A clock that starts at a parameter moves its
    crossing with that parameter's column, and a clock's own initial-value
    column moves it too (contract D7)."""
    tau = [math.nan if p in c.kinks else float(c.derivs.get(p, 0.0)) for p in columns]
    tau += [0.0] * n_ic
    for i, d in c.clock_derivs.items():
        row = start.get(i)
        if row is not None:
            for j, s in enumerate(row):
                tau[j] += d * s
    return tuple(tau)


def _move_alike(a: float, b: float) -> bool:
    """Whether two crossings move alike in a column, to the rounding of their τ: that of
    `floor(P) >= 6` at 6 and that of `P >= 6` are one number, worked out in two ways."""
    return _same(a, b) or math.isclose(a, b, rel_tol=1e-12)


def _tau(found: Sequence[tuple[float, ...]] | None) -> list[float]:
    """A flip's τ from the τ of the jumps found at its instant, one tuple a
    crossing (:func:`_crossing_tau`): empty where no column moves it.

    Two of a switch's surfaces can cross at one instant, its value changing
    once there. A column that moves them alike moves the instant by that τ.
    One that moves them apart sets the instant at whichever crosses first, a
    minimum or a maximum of the two, which has no derivative there: its τ is
    NaN, and the run refuses the column there (contract D12)."""
    if not found:
        return []
    first, rest = found[0], found[1:]
    tau = [
        a if all(_move_alike(a, other[j]) for other in rest) else math.nan
        for j, a in enumerate(first)
    ]
    if all(v == 0.0 for v in tau):
        return []
    return tau


def _no_tau(found: Sequence[tuple[float, ...]] | None) -> bool:
    """Whether a column has no τ at the crossings found: NaN in one of their
    tuples, or moving two of them apart (:func:`_tau`)."""
    return any(math.isnan(v) for v in _tau(found))


# ── Crossings and entries ─────────────────────────────────────────────────────


class Lines(NamedTuple):
    """The *lines* of a model's triggers: each event's, by the event's index, and after them
    each trigger slot's the plan sets (issue #2375).

    A trigger slot holds a comparison of a counter clock in a trigger the
    engine roots (:func:`bngsim._held._held_triggers`). It takes the side
    a scheduled trigger on the comparison alone takes, at the instants it
    takes it, so a rooted ``c > 5 && X > 1`` turns where ``c > 5`` fires;
    its own crossings are its slot's, and no longer the event's."""

    #: The trigger slots that have a line, in the order of their lines.
    slots: tuple[int, ...]
    #: By switch, the lines its crossings are on.
    of_switch: Mapping[int, tuple[int, ...]]
    #: By line, whether the schedule places every crossing of it, and the probe it is read off.
    scheduled: tuple[bool, ...]
    probes: tuple[int, ...]
    #: By switch, whether its line's trigger holds at a crossing of it that turns the trigger, for
    #: a comparison whose clocks run through its threshold (``RootTables.holds_at_crossing``).
    at_crossing: Mapping[int, bool]
    #: The events whose whole trigger is an equality (`time == 2`).
    equalities: frozenset[int] = frozenset()


class SlotCrossings:
    """The crossings that can change one slot. It holds one value between two of them."""

    __slots__ = ("times", "touch", "taus", "moves", "own")

    def __init__(self) -> None:
        self.times: list[float] = []
        #: Whether what crosses there only touches.
        self.touch: dict[float, bool] = {}
        #: The τ of each jump there, and of each crossing.
        self.taus: dict[float, list[tuple[float, ...]]] = {}
        self.moves: dict[float, list[tuple[float, ...]]] = {}
        #: The times the slot's own switch crosses at, and not one its expression holds.
        self.own: set[float] = set()

    def add(self, t: float, touch: bool, rate, jumps: bool, own: bool) -> None:
        if rate is not None:
            self.moves.setdefault(t, []).append(rate)
            if jumps:
                self.taus.setdefault(t, []).append(rate)
        if own:
            self.own.add(t)
        if not self.times or self.times[-1] != t:
            self.times.append(t)
            self.touch[t] = touch
        else:
            self.touch[t] = self.touch[t] and touch

    def part(self, first: int, last: int) -> SlotCrossings:
        """The same, with the times from the index ``first`` to before ``last`` alone."""
        out = SlotCrossings()
        out.times = self.times[first:last]
        out.touch, out.taus, out.moves, out.own = self.touch, self.taus, self.moves, self.own
        return out


class LineCrossings:
    """The crossings of one line."""

    __slots__ = ("times", "touch", "strict", "time_only", "taus", "holds")

    def __init__(self) -> None:
        self.times: list[float] = []
        self.touch: dict[float, bool] = {}
        #: Whether a strict comparison crosses there.
        self.strict: dict[float, bool] = {}
        #: Whether every crossing there is of a comparison of the time alone.
        self.time_only: dict[float, bool] = {}
        self.taus: dict[float, list[tuple[float, ...]]] = {}
        #: Whether the trigger holds at a crossing itself that turns it, where that is known.
        self.holds: dict[float, bool] = {}

    def add(
        self, t: float, touch: bool, strict: bool, time_only: bool, rate, holds: bool | None
    ) -> None:
        if rate is not None:
            self.taus.setdefault(t, []).append(rate)
        if not self.times or self.times[-1] != t:
            self.times.append(t)
            self.touch[t], self.strict[t], self.time_only[t] = touch, strict, time_only
            if holds is not None:
                self.holds[t] = holds
        else:
            self.holds.pop(t, None)
            self.touch[t] = self.touch[t] and touch
            self.strict[t] = self.strict[t] or strict
            self.time_only[t] = self.time_only[t] and time_only

    def part(self, first: int, last: int) -> LineCrossings:
        """The same, with the times from the index ``first`` to before ``last`` alone."""
        out = LineCrossings()
        out.times = self.times[first:last]
        out.touch, out.strict = self.touch, self.strict
        out.time_only, out.taus, out.holds = self.time_only, self.taus, self.holds
        return out


#: The crossings of a slot, or a line, that has none. Nothing is added to these.
NO_SLOT_CROSSINGS = SlotCrossings()
NO_LINE_CROSSINGS = LineCrossings()


class Entries:
    """What a run has to do, by time, before the plan makes its instants of it."""

    __slots__ = ("flips", "row_reads", "stops", "held", "moved")

    def __init__(self) -> None:
        #: Each slot that flips there, with the value it takes.
        self.flips: dict[float, list[tuple[int, float]]] = {}
        #: Each slot a row there reads otherwise than the run takes it from there on.
        self.row_reads: dict[float, list[tuple[int, float]]] = {}
        #: The stops of each line.
        self.stops: dict[float, list[_core.HeldEventStop]] = {}
        #: Stops that hold a trigger at its crossing (:meth:`Planner._hold_at_crossings`).
        self.held: list[tuple[float, _core.HeldEventStop]] = []
        #: Fires moved a double past their crossing, with the crossing
        #: (:meth:`Planner._order_moved_fires`).
        self.moved: list[tuple[float, _core.HeldEventStop]] = []


# ── The plan ──────────────────────────────────────────────────────────────────


class Planner:
    """One plan of the model of ``eng`` (``HeldEngine``), over ``(t_start, t_end]`` from the
    state ``y``. ``check``, ``columns``, ``n_ic`` and ``start`` are ``HeldEngine.plan``'s.

    ``at_run_start``: the run starts here, and does not go through. ``start_jumps``: whether it
    lists what crosses on the start (:meth:`_add_start_jumps`). ``from_replan``: an event
    has just moved the schedule. ``held_now``: the
    value each trigger slot holds where a replan or a continued leg starts,
    and ``unwritten`` the trigger slots nothing has written a value of
    since (:meth:`_keeps_its_side`). ``standing``: the events whose
    triggers stand true where a replan starts, as the crossing they have
    just taken left them (``HeldEngine._standing_after``, ``_standing_at``).

    ``focus``: a replan of a plan the run keeps (``_held_replan``, issue
    #2409), which works out only the slots and lines it names, joins them
    with the kept ones at the instants they change, and hands the run's
    changed instants back in ``focus.result`` rather than in the plan. ``moving``:
    :func:`moving_clocks` at the start, where the caller has it. ``turned``: the slots the
    last run turned at a crossing this one has again, and the time that is over by.
    ``passed``: the crossings a kept plan passed over (:meth:`_passed_over`), for the full plan
    it is checked against: that one can start between two of them, and see the second alone.
    ``pulses``: whether it has the stops at smooth pulses, which a replan after events that move
    none of them leaves as they are. ``moved``: the switches those events move, of a replan."""

    def __init__(
        self,
        eng,
        t_start: float,
        t_end: float,
        y: list[float],
        check: Callable[[], None],
        columns: Sequence[str] = (),
        n_ic: int = 0,
        start: Mapping[int, Sequence[float]] | None = None,
        at_run_start: bool = True,
        start_jumps: bool = True,
        from_replan: bool = False,
        held_now: Mapping[int, float] | None = None,
        unwritten: frozenset[int] = frozenset(),
        standing: frozenset[int] = frozenset(),
        focus=None,
        moving: list[tuple[int, float]] | None = None,
        turned: Mapping[int, float] | None = None,
        passed: frozenset[tuple[int, float]] = frozenset(),
        pulses: bool = True,
        moved: frozenset[int] | None = None,
    ) -> None:
        self.eng = eng
        self.t_start, self.t_end, self.y, self.check = t_start, t_end, y, check
        self.columns, self.n_ic, self.start = columns, n_ic, start or {}
        self.n_cols = len(columns) + n_ic
        self.at_run_start, self.from_replan = at_run_start, from_replan
        self.start_jumps = start_jumps
        self.held_now, self.unwritten = held_now, unwritten
        self.standing, self.focus, self.turned = standing, focus, turned
        self.passed, self.pulses, self.moved = passed, pulses, moved
        self.n_events: int = eng._n_events
        live = eng.held._live
        if moving is None:
            moving = moving_clocks(eng.schedule, live, t_start, y)
        self.moving = moving
        self.clocks = bool(eng.schedule.clocks)
        self.at = state_at(t_start, y, moving)
        self.probe = _probe_reader(live, self.at)
        self.slots: list[SlotCrossings] = []
        self.lines: list[LineCrossings] = []
        self.entries = Entries()
        #: The crossings it was told no row is on (``HeldEngine._plan_from``).
        self.no_rows: list[np.ndarray] = []
        #: The rows a slot is read at; ``None`` for every time. An event at a crossing
        #: reads the switch as a row there reads it (#2388), so where an event may
        #: fire at any crossing each one is read.
        self.rows = None if eng._fires_anywhere else eng._rows
        self._line_times: np.ndarray | None = None
        #: The τ of a slot's crossing on the start itself.
        self.start_taus: dict[int, list[float]] = {}
        #: The crossings on the start itself that the one pass found, and of which switches it
        #: looked for them (:meth:`_crossings_at_start`).
        self.on_start: list = []
        self.on_start_of: Set[int] = frozenset()
        self._pulse_times: list[float] | None = None
        #: The slots it takes no crossing of.
        self.left_out = eng._outputs_of_time if eng._stops is OF_A_MARCH else frozenset()

    def plan(self):
        """The plan: a :class:`bngsim._bngsim_core.HeldPlan`."""
        eng, focus = self.eng, self.focus
        out = self.out = _core.HeldPlan()
        out.t_end = self.t_end
        if not self.from_replan:
            # What holds for the whole run, which has it already at a replan.
            if self.start:
                out.start_species = sorted(self.start)
                out.start_rows = [v for i in sorted(self.start) for v in self.start[i]]
            # A march for a steady state has no row to read a slot at.
            plain = not self.n_cols and eng._stops is not OF_A_MARCH
            eng._tables.fill(out, self.columns, plain=plain)
        turns = eng.has_turns
        if not turns and not eng.schedule.has_pulse_stops:
            return out
        # Those `_add_start_jumps` asks of: all, but of a replan the ones its events moved.
        t, asked = self.t_start, self.moved if self.from_replan else eng.schedule.by_switch.keys()
        start_jumps = bool(self.n_cols and (asked if self.from_replan else self.start_jumps))
        # One pass finds them on the start as well. One that starts elsewhere can find another
        # last digit where it brackets a crossing, and other stops at a pulse.
        pulses = self.pulses and eng.schedule.has_pulse_stops
        with_start = start_jumps and not pulses and eng._numerical.isdisjoint(asked)
        ev = self._evaluate(
            math.nextafter(t, -math.inf) if with_start else t,
            self.t_end,
            focus.switch_ids if focus else None,
            pulses=pulses,
        )
        self.check()
        _refuse_over_budget(ev, t, self.t_end, eng._stops)
        out.stops = [float(p) for p in ev.pulses]
        if not turns:
            return out
        crossings = ev.crossings
        if with_start:
            self.on_start = [c for c in crossings if c.time == t]
            self.on_start_of = asked
            crossings = [c for c in crossings if c.time != t]
        self._collect(crossings)
        self._plan_slots()
        self._plan_lines()
        if focus is not None:
            # A kept plan's replan: what it worked out, in place of the kept;
            # from here on, the instants that changed (``_held_replan``).
            self.entries = focus.seam(self.t_start, self.entries)
        self._set_trigger_slots()
        out.branches = self.branches
        self._order_moved_fires()
        self._hold_at_crossings()
        self.check()
        self._make_instants()
        out.goes_on = not (self.at_run_start or self.from_replan)
        if start_jumps:
            self._add_start_jumps()
        return out

    # ── The schedule ──────────────────────────────────────────────────────────

    def _evaluate(
        self, t_from, t_to, switch_ids=None, *, columns=None, triggers=True, pulses=False
    ):
        """The crossings on ``(t_from, t_to]``, with their derivatives in ``columns``, by default
        the run's, and with ``pulses`` the stops at its smooth pulses."""
        copies = self.eng.held.copies
        if switch_ids is None and (self.left_out or copies):
            out = copies.keys() | {self.eng.slots[k].switch for k in self.left_out}
            switch_ids = frozenset(s.id for s in self.eng.held.table if s.id not in out)
        return self.eng.schedule.evaluate(
            self.eng.held._live,
            t_from,
            t_to,
            t_ref=self.t_start,
            state=self.y,
            sens_params=self.columns if columns is None else columns,
            include_non_rhs=True,
            include_triggers=triggers and self.n_events > 0,
            include_touches=True,
            stop_budget=self.eng._stops.most,
            switch_ids=switch_ids,
            pulses_since=self.eng._ran_from if self.from_replan else None,
            include_pulses=pulses,
        )

    def _look_ahead(self, t: float, span: float, switch_ids, triggers: bool) -> tuple[Any, float]:
        """The crossings of ``switch_ids`` after ``t``, and the time they are looked for to: over
        ``span``, halved while a switch crosses past the schedule's budget there."""
        last = math.nextafter(t, math.inf)
        while True:
            far = t + span
            if not math.isfinite(far) or not far > t:
                far = last
            ev = self._evaluate(t, far, switch_ids, columns=(), triggers=triggers)
            self.check()
            if not ev.over_budget:
                return ev.crossings, far
            if far == last:
                _refuse_over_budget(ev, t, far, self.eng._stops)
            span /= 2

    def _after_end(self, tracks: Sequence[int], *, lines: bool) -> dict[int, float]:
        """For each slot of ``tracks``, or each line, its next crossing after the run's end, or a
        time after the end with none in between. Any such time reads the side after the end,
        which is the row's there (contract D1 (a))."""
        if not tracks:
            return {}
        of = self.eng._lines.of_switch if lines else self.eng._slots_of
        wanted = frozenset(tracks)
        span = self.t_end - self.t_start
        crossings, far = self._look_ahead(
            self.t_end,
            max(span, 1.0) if lines else span,
            frozenset(sid for sid, on in of.items() if not wanted.isdisjoint(on)),
            lines,
        )
        out: dict[int, float] = {}
        for c in crossings:
            for k in of.get(c.switch_id, ()):
                if k in wanted and k not in out:
                    out[k] = float(c.time)
        return {k: out.get(k, far) for k in tracks}

    def _crossings_at_start(self, switch_ids=None) -> list:
        """The crossings on the start itself, which a plan does not list."""
        wanted = self.eng.schedule.by_switch.keys() if switch_ids is None else switch_ids
        if wanted <= self.on_start_of:
            return [c for c in self.on_start if c.switch_id in wanted]
        before = math.nextafter(self.t_start, -math.inf)
        ev = self._evaluate(before, self.t_start, switch_ids)
        return [c for c in ev.crossings if float(c.time) == self.t_start]

    def _add_start_jumps(self) -> None:
        """What crosses on the start itself, where some column moves it: a run with that parameter
        a little larger can start there, or go on from the event there, and cross later (contract
        D20). Of the right-hand side's slots, each with the value it has before it crosses; and in
        a replan, the τ of each that turns an event's trigger, which at the run's start is refused
        (:meth:`_refuse_start_crossings`)."""
        in_rhs, rooted = self.eng._in_rhs, self.eng._tables.rooted_slots
        found: dict[int, SlotCrossings] = {}
        triggers = []
        for c in self._crossings_at_start(self.moved):
            tau = self._rate(c)
            if self.from_replan and any(tau) and self._turned_by(c):
                triggers.append(list(tau))
            for k in self.eng._slots_of.get(c.switch_id, ()):
                if in_rhs[k] and k not in rooted:
                    slot = found.setdefault(k, SlotCrossings())
                    slot.add(self.t_start, bool(c.touch), tau, c.kind == "jump", True)
        self.out.start_triggers = triggers
        taus = {k: _tau(slot.taus.get(self.t_start)) for k, slot in found.items()}
        if not any(taus.values()):
            return
        before = self._before_start(found)
        self.out.start_jumps = [
            _core.HeldFlip(k, before[k], True, tau)
            for k, tau in taus.items()
            if not _same(before[k], self.branches[k]) or any(math.isnan(v) for v in tau)
        ]

    def _turned_by(self, c) -> list[int]:
        """The events whose trigger is another just before the start than on it or just after it,
        of those that read the switch of ``c``, a crossing on the start. The state a trigger reads
        as well is the start's."""
        lines, t = self.eng._lines, self.t_start
        about = (math.nextafter(t, -math.inf), t, math.nextafter(t, math.inf))
        return [
            ei
            for ei in self.eng._tables.switch_to_events.get(c.switch_id, ())
            if len({self.probe(u, lines.probes[ei]) > 0.5 for u in about}) > 1
        ]

    def _before_start(self, slots: Iterable[int]) -> dict[int, float]:
        """What each of ``slots`` holds just before the start: its value after its last crossing
        before it."""
        t, wanted = self.t_start, frozenset(slots)
        switch_ids = frozenset(
            sid for sid, on in self.eng._slots_of.items() if not wanted.isdisjoint(on)
        )
        # Any time after that crossing will do: a short stretch has few to find.
        span = (self.t_end - t) / 1000 or 1.0
        while True:
            ev = self._evaluate(t - span, math.nextafter(t, -math.inf), switch_ids, columns=())
            self.check()
            if not ev.over_budget or not t - span / 2 < t:
                break
            span /= 2
        last = dict.fromkeys(wanted, t - span)
        for c in ev.crossings:
            for k in self.eng._slots_of.get(c.switch_id, ()):
                if k in wanted:
                    last[k] = float(c.time)
        return {k: self.probe(a + (t - a) / 2, k) for k, a in last.items()}

    def _rate(self, c) -> tuple[float, ...]:
        return _crossing_tau(c, self.columns, self.n_ic, self.start)

    def _collect(self, crossings) -> None:
        """Files the crossings by slot and by line."""
        eng = self.eng
        rooted, table = eng._tables.rooted_slots, eng.held.table
        slots = self.slots = [NO_SLOT_CROSSINGS] * len(eng.slots)
        lines = self.lines = [NO_LINE_CROSSINGS] * len(eng._lines.probes)
        passed = self._passed_over(crossings) | self.passed if lines else ()
        at_crossing, moving = eng._lines.at_crossing, frozenset(i for i, _ in self.moving)
        if not all(eng._lines.scheduled):
            self._note_rounding(crossings)
        for c in crossings:
            t, touch = float(c.time), bool(c.touch)
            rate = self._rate(c) if self.n_cols else None
            sw = table[c.switch_id]
            if c.where == "event trigger":
                strict = sw.holds in (">", "<") and not touch
                holds = at_crossing.get(c.switch_id)
                if holds is not None and (touch or c.parts > 1 or moving.isdisjoint(c.clocks)):
                    holds = None
                for ei in eng._lines.of_switch.get(c.switch_id, ()):
                    if (ei, t) in passed:
                        continue
                    if lines[ei] is NO_LINE_CROSSINGS:
                        lines[ei] = LineCrossings()
                    lines[ei].add(t, touch, strict, sw.reads == "time", rate, holds)
                continue
            for k in eng._slots_of.get(c.switch_id, ()):
                if k in rooted:
                    continue
                if slots[k] is NO_SLOT_CROSSINGS:
                    slots[k] = SlotCrossings()
                own = eng.slots[k].switch == c.switch_id
                slots[k].add(t, touch, rate, c.kind == "jump", own)
        if self.turned:
            self._drop_turned(self.turned)
        if self.focus is not None:
            if self.focus.kept.checking:
                self.focus.passed_over(passed)
            self.focus.collected(slots, lines)

    def _drop_turned(self, turned: Mapping[int, float]) -> None:
        """Takes out the crossings that turned the slots of ``turned`` in the last run
        (``HeldEngine._as_left``), up to the time each is over by, and keeps their τ. The plan
        says when the last of them is over."""
        for k, over in turned.items():
            slot = self.slots[k]
            again = [t for t in slot.times if t <= over]
            self.start_taus[k] = _tau([rate for t in again for rate in slot.moves.get(t, ())])
            del slot.times[: len(again)]
            self.out.start_over = max(self.out.start_over, over)

    def _near(self, a: float, b: float) -> bool:
        """Whether a time and a later one are one instant, as far as the rounding of either, or of
        a counter clock there, can tell."""
        return _same_instant(a, b) or (
            self.clocks
            and b - a <= 1e-9 * max(abs(b), 1.0)
            and _within_clock_rounding(self.at(a), self.at(b))
        )

    def _passed_over(self, crossings) -> set[tuple[int, float]]:
        """The crossings that leave a scheduled trigger as it was, by ``(line, time)``: two or more
        parts of it turn at one instant (:meth:`_near`), and it holds just before it what it holds
        just after. What it reads there in between is the rounding of their times:
        `sin(2*pi*time/24) > 0` and `time % 24 < 12` differ for a few doubles at 12. Times that
        are exact keep what they read (`time >= 12 && time % 24 <= 12` holds at 12), and so does a
        part that holds at one time alone (`time % 12 == 0`)."""
        lines = self.eng._lines
        by_line: dict[int, list] = {}
        for c in crossings:
            if c.where == "event trigger":
                for ei in lines.of_switch.get(c.switch_id, ()):
                    if lines.scheduled[ei]:
                        by_line.setdefault(ei, []).append(c)
        passed: set[tuple[int, float]] = set()
        for ei, found in by_line.items():
            if len(found) == 1 and found[0].parts < 2 and found[0].time != self.t_end:
                continue  # one part of it alone, as nearly every one is
            near = self._near
            cuts = [i for i in range(1, len(found)) if not near(found[i - 1].time, found[i].time)]
            for i, j in zip([0, *cuts], [*cuts, len(found)], strict=True):
                if self._turns_nothing(ei, found, i, j):
                    passed.update((ei, c.time) for c in found[i:j])
        return passed

    def _turns_nothing(self, ei: int, found: list, i: int, j: int) -> bool:
        """Whether the crossings ``i`` to before ``j`` of ``found``, line ``ei``'s, are two parts
        of it or more at one instant, and leave it as it was."""
        group = found[i:j]
        first, last = group[0].time, group[-1].time
        before = found[i - 1].time if i else self.t_start
        after = found[j].time if j < len(found) else math.inf
        # Its next crossing after the run's end can be the other part of one on the end.
        split = first != last or (
            last == self.t_end and self._near(last, self._after_end([ei], lines=True)[ei])
        )
        if (
            any(c.touch for c in group)
            or not (split or sum(c.parts for c in group) > 1)
            or not any(c.rounded or (split and c.clocks) for c in group)
            or self._near(before, first)
        ):
            return False
        d = min(1e-9 * max(abs(last), 1.0), (first - before) / 2, (after - last) / 2)
        k = self.eng._lines.probes[ei]
        return (self.probe(first - d, k) > 0.5) == (self.probe(last + d, k) > 0.5)

    def _note_rounding(self, crossings) -> None:
        """Notes how far the times each slot turns at can be trusted, for the events that read
        the state: they are not read between two switches whose order is their rounding's."""
        eng, ne = self.eng, self.n_events
        noted = eng._rounding
        for sid, rounded, clocks in {(c.switch_id, c.rounded, bool(c.clocks)) for c in crossings}:
            how = 2 if rounded else 1 if clocks else 0
            if how:
                lines = eng._lines.of_switch.get(sid, ())
                on_lines = [eng._lines.slots[ei - ne] for ei in lines if ei >= ne]
                for k in (*eng._slots_of.get(sid, ()), *on_lines):
                    noted[k] = max(noted.get(k, 0), how)

    # ── The slots ─────────────────────────────────────────────────────────────

    def _plan_slots(self) -> None:
        """The value each slot starts on, and its flips and row reads."""
        eng, focus, t_start = self.eng, self.focus, self.t_start
        n = len(eng.slots)
        self.branches = [math.nan] * n
        whole = focus is None or focus.slots is None
        placed: list[int] = []
        for k in range(n) if whole else sorted(focus.slots):
            if k in eng._tables.rooted_slots or k in eng._trigger_slots or k in self.left_out:
                # Rooted and dependent slots start at the live comparison at
                # (t_start, y); C++ settle_roots classifies exact-surface starts
                # by G9 / D13 / D16 before the first step. A trigger slot holds its
                # comparison's side at the start, and its line sets it from there.
                # Nothing reads one left out.
                self.branches[k] = self.probe(t_start, k)
            else:
                placed.append(k)
        end = self.t_end
        on_end = [k for k in placed if self.slots[k].times and self.slots[k].times[-1] == end]
        beyond = self._after_end(on_end, lines=False)
        row_at_start = bool(placed) and (self.rows is None or self.rows(t_start))
        start_reads: list[tuple[int, float]] = []
        for k in placed:
            values = self._values(k, beyond.get(k))
            self.branches[k] = values[0]
            if row_at_start and not _same(at_start := self.probe(t_start, k), values[0]):
                # The first row reads the value at the start, where the run
                # starts on the side after it (`time > 0` at 0).
                start_reads.append((k, at_start))
            if self.slots[k].times:
                self._add_row_reads(k, values)
                self._add_flips(k, values)
        self._add_start_reads(start_reads)
        self._put_bends_together([k for k in placed if not self.slots[k].times], self.branches)

    def _put_bends_together(self, uncrossed: Sequence[int], values) -> None:
        """Puts the bends that stand on one threshold of a clock on one side of it, in ``values``.
        ``uncrossed``: the slots placed that have no crossing.

        The rates on both sides of a bend are the same on its threshold, and only their slopes
        differ. A fixed species that starts on the threshold stays there. As written,
        ``max(L - b, 0)`` and ``max(b - L, 0)`` are then both on, which is no side of ``L = b``,
        and gives the columns the slope of both (#2059). The C++ core does the same for a
        threshold of the state. A jump on the threshold keeps its value, and the bends take its
        side."""
        on_clocks, table = self.eng._on_clocks, self.eng.held.table
        if not on_clocks:
            return
        moving = {i for i, _ in self.moving}
        still = [k for k in uncrossed if k in on_clocks and moving.isdisjoint(on_clocks[k])]
        if len(still) < 2:
            return
        live = self.eng.held._live
        for i in sorted(frozenset().union(*(on_clocks[k] for k in still))):
            sides = []
            for way in (1.0, -1.0):
                z = list(self.y)
                z[i] = z[i] * (1.0 + way * _BESIDE) if z[i] else way * _BESIDE_ZERO
                sides.append(live._evaluate_probes(self.t_start, z))
            above, below = sides
            on_it = [k for k in still if not _same(above[k], below[k])]
            jumps = {k: table[self.eng.slots[k].switch].kind == "jump" for k in on_it}
            first = next((k for k in on_it if jumps[k]), on_it[0] if on_it else None)
            for k in on_it:
                if not jumps[k]:
                    side = above if _same(values[first], above[first]) else below
                    values[k] = float(side[k])

    def _values(self, k: int, beyond: float | None) -> list[float]:
        """Slot ``k``'s value on each piece of its run: before its first crossing, and after
        each. ``beyond``: its next crossing after the run's end, where it has one on the end."""
        slot = self.slots[k]
        bounds = [self.t_start, *slot.times]
        values: list[float] = []
        for j, a in enumerate(bounds):
            if j % _CHECK_EVERY == 0:
                self.check()
            if j + 1 < len(bounds):
                b, crossing = bounds[j + 1], True
            else:
                b, crossing = self._last_bound(k, beyond)
            values.append(self._value_on(k, slot, j, values, a, b, crossing, beyond))
        return values

    def _last_bound(self, k: int, beyond: float | None) -> tuple[float, bool]:
        """Where the last piece of slot ``k``'s run ends, and whether the slot has a crossing, or
        a run of doubles without one, up to there.

        On a model with a counter clock the piece can be narrower than the probes can read a
        side in: from a crossing within one instant of the run's end, or with
        each clock within one instant of where it ends. The probe reads the clock rounded once
        more than the schedule's crossing time is, so its reads of such a piece can sit on
        either side of the crossing (ATG_model_v14's table on a counter clock
        from 30 + 3 ulps, crossing 40 a few ulps before t = 10), or both on the
        side before it (from 30 + 1 ulp, where both read 40). The slot holds
        one value until its next crossing after the end, and is read over that
        span instead. A narrow piece elsewhere, as from an event's fire on the
        crossing to that crossing worked out again from the clock just after it,
        is one with no double inside where the two reads differ."""
        times = self.slots[k].times
        bound = self.focus.bound.get(k) if self.focus is not None else None
        if bound is not None:
            return bound, True
        if beyond is not None:
            return beyond, True
        if times and self._ends_soon(times[-1]):
            return self._after_end([k], lines=False)[k], True
        return self.t_end, False

    def _ends_soon(self, t: float) -> bool:
        """Whether the run's end is within the rounding of a counter clock of ``t``."""
        return self.clocks and (
            _same_instant(t, self.t_end) or _within_clock_rounding(self.at(t), self.at(self.t_end))
        )

    def _just_taken(self, t: float) -> bool:
        """Whether a crossing at ``t`` is within a clock's rounding of the start: the crossing the
        run has just taken, seen again from the integrated clock. One of the time alone is not:
        the time has no rounding, and it is still to come."""
        return self.clocks and _within_clock_rounding(self.at(t), self.at(self.t_start))

    def _points(self, probe: int, a: float, b: float) -> list[float]:
        """The times ``probe`` is read at to tell what holds on ``(a, b)``."""
        return read_points(a, b, self.eng.held.edges.get(probe, ()), self.probe, self._pulses)

    def _pulses(self) -> list[float]:
        """The times of the smooth pulses over the run."""
        if self._pulse_times is None:
            self._pulse_times = []
            if self.eng.schedule.has_pulse_stops:
                ev = self._evaluate(
                    self.t_start, self.t_end, frozenset(), columns=(), triggers=False, pulses=True
                )
                self._pulse_times += map(float, ev.pulses)
        return self._pulse_times

    def _value_on(
        self,
        k: int,
        slot: SlotCrossings,
        j: int,
        values: Sequence[float],
        a: float,
        b: float,
        crossing: bool,
        beyond: float | None = None,
    ) -> float:
        """Slot ``k``'s value on ``(a, b)``, the ``j``-th piece of its run: the
        side that holds just after ``a`` (contract G7 step 2), read off the
        slot's probe inside the piece, never on a crossing nor on the run's end. ``values``:
        those of the pieces before it. ``crossing``: whether the slot crosses at ``b``.
        ``beyond``: :meth:`_values`'s.

        It is read at the two points of ``_READ_AT``, not at the piece's middle
        or its end: MODEL1708310001's `0 < r - floor(r)` is false at each whole
        r and nowhere else, the schedule places no crossing for it, and a run
        over (0, 10] read at 10 or at 5 held it false throughout."""
        inside = self._points(k, a, b)
        if inside:
            first, last = self.probe(inside[0], k), self.probe(inside[-1], k)
            if _same(first, last):
                return first
            if not _within_clock_rounding(self.at(inside[0]), self.at(inside[-1])):
                raise self._crossing_missed(k, inside, first, last)
        if not crossing:
            # No double inside (a, b], and b is the run's end, not one of the
            # slot's crossings: the slot holds its value there.
            return self.probe(b, k)
        # No double between two instants a double apart (contract D2 (a)).
        if j == 0:
            # The run's start and the slot's first crossing: the start is all
            # there is of the piece, and the slot is read there.
            return self.probe(a, k)
        before = values[j - 1]
        own = a in slot.own
        if own and slot.touch.get(a, False):
            return before
        if self.eng._two_state[k]:
            # A switch its expression holds can cross at a, and where that turns
            # this one is a crossing of its own too: else it keeps its side.
            if not own:
                return before
            # Its own crossing need not turn it: the phase of a beat jumps from T to 0 there,
            # and `phase >= 0` holds on both sides.
            after = self._value_past(k, slot, j, beyond)
            if after is not None:
                return after
            return 1.0 - before if before in (0.0, 1.0) else before
        raise self._untold(k, a, b, own)

    def _value_past(self, k: int, slot: SlotCrossings, j: int, beyond: float | None):
        """The value of slot ``k``, a switch of two values, on a ``j``-th piece with no double
        inside, read past the crossings at its end: those of switches its expression holds,
        which do not turn it. ``None`` where the slot's own switch crosses before there is a
        time to read it at."""
        times = slot.times
        for i in range(j, len(times)):
            at = times[i]
            if at in slot.own:
                return None
            last = i + 1 == len(times)
            end, crossing = self._last_bound(k, beyond) if last else (times[i + 1], True)
            inside = self._points(k, at, end)
            if inside:
                past, again = self.probe(inside[0], k), self.probe(inside[-1], k)
                # Two that differ are a counter clock's rounding, or a crossing the schedule
                # missed, which the piece they are in is refused for.
                return past if _same(past, again) else None
            if not crossing and end > at:
                return self.probe(end, k)
        return None

    def _crossing_missed(self, k, inside, first, last) -> NotSupportedError:
        sw = self.eng.held.table[self.eng.slots[k].switch]
        return _refuse(
            "held.not_supported",
            f"The held engine cannot place every crossing of switch {sw.id} "
            f"({sw.construct} in {sw.where} {sw.owner!r}): it is {first!r} at "
            f"t = {inside[0]!r} and {last!r} at t = {inside[-1]!r}, with no crossing "
            f"between them in the schedule. {WAY_BACK}",
            switch=sw.id,
            owner=sw.owner,
        )

    def _untold(self, k, a, b, own: bool) -> NotSupportedError:
        sw = self.eng.held.table[self.eng.slots[k].switch]
        why = (
            "the switch takes more than two values"
            if own
            else f"a switch its expression holds crosses at t = {a!r}, which need not change it"
        )
        return _refuse(
            "held.not_supported",
            f"The held engine cannot tell the value switch {sw.id} ({sw.construct} in "
            f"{sw.where} {sw.owner!r}) takes between its crossings at t = {a!r} and "
            f"t = {b!r}: they are a double apart, and {why}.",
            switch=sw.id,
        )

    def _add_row_reads(self, k: int, values: Sequence[float]) -> None:
        """Slot ``k``'s row reads. The switch can hold another value at a crossing
        itself than past it: the value before it (`time <= 2`, `time > 2` at 2), or one of its
        own (`time == 2`). A row there reads it, as in the previous engine, and the run takes the
        value past it there. The probe reads a counter clock a rounding error to either side of
        its threshold, so what a comparison of one is there is told by whether it is strict."""
        slot, probe = self.slots[k], self.probe
        timed = k in self.eng._sides_left
        on_it = self.eng._tables.true_on_threshold.get(self.eng.slots[k].switch)
        for j in self._read_there(slot.times):
            t = slot.times[j]
            if not slot.touch[t] and _same(values[j + 1], values[j]):
                continue
            if timed and self._just_taken(t):
                continue
            at_t = probe(t, k) if on_it is None else float(on_it)
            if not _same(at_t, values[j + 1]):
                self.entries.row_reads.setdefault(t, []).append((k, at_t))

    def _read_there(self, times: list[float]) -> Iterable[int]:
        """The indices of a slot's crossings a row is on, or a line's crossing, where an event
        reads the slot as a row does (#2388). Found for all at once."""
        if self.rows is None:
            return range(len(times))
        ts = np.asarray(times, dtype=np.float64)
        on = self.rows.at(ts)
        if self.n_events:
            on |= self._on_lines(ts)
        self.no_rows.append(ts[~on])
        return np.flatnonzero(on).tolist()

    def _on_lines(self, ts: np.ndarray) -> np.ndarray:
        """Whether some line has a crossing at each of ``ts``."""
        if self.focus is not None and not self.focus.full:
            return self.focus.on_lines(ts)
        if self._line_times is None:
            at = sorted({t for line in self.lines for t in line.times})
            self._line_times = np.asarray(at, dtype=np.float64)
        return np.isin(ts, self._line_times)

    def _add_flips(self, k: int, values: Sequence[float]) -> None:
        """Slot ``k``'s flips. A touch keeps the slot's value, and so can two crossings
        at one instant (`floor(time() + if(time() > q, 0, 1))` at
        1, q = 1), but a column that moves it, or moves the two
        apart, opens or shuts the window between two crossings
        (G5): the slot is set again there, to the value it has,
        with that column's τ NaN, which the run refuses."""
        slot, flips = self.slots[k], self.entries.flips
        in_rhs = self.eng._in_rhs[k]
        for j, t in enumerate(slot.times):
            if not _same(values[j + 1], values[j]) or (in_rhs and _no_tau(slot.taus.get(t))):
                flips.setdefault(t, []).append((k, values[j + 1]))

    def _add_start_reads(self, reads: list[tuple[int, float]]) -> None:
        """What a row at the start reads of the slots, with the τ of each one's crossing on the
        start itself, for an event that reads the slot and so fires just past it."""
        taus = self.start_taus
        if reads and self.eng._tables.event_roots and self.n_cols and not self.from_replan:
            found: dict[int, list[tuple[float, ...]]] = {}
            for c in self._crossings_at_start():
                for k in self.eng._slots_of.get(c.switch_id, ()):
                    found.setdefault(k, []).append(self._rate(c))
            taus = {k: _tau(rates) for k, rates in found.items()} | taus
        in_rhs = self.eng._in_rhs
        self.out.start_row_flips = [
            _core.HeldFlip(k, v, bool(in_rhs[k]), taus.get(k, [])) for k, v in reads
        ]

    # ── The lines ─────────────────────────────────────────────────────────────

    def _plan_lines(self) -> None:
        """The stops of each line (issue #2056). A trigger slot's line is a scheduled trigger's on
        its comparison alone, read off the slot's probe: the slot takes the value that
        trigger takes at each of its stops, at the instant it takes it."""
        if not self.n_events:
            return
        focus, end = self.focus, self.t_end
        scheduled = self.eng._lines.scheduled
        whole = focus is None or focus.lines is None
        worked = range(len(self.lines)) if whole else sorted(focus.lines)
        times = [line.times for line in self.lines]
        on_end = [ei for ei in worked if scheduled[ei] and times[ei] and times[ei][-1] == end]
        self.line_beyond = self._after_end(on_end, lines=True)
        if self.n_cols and self.at_run_start:
            self._refuse_start_crossings()
        for ei in worked:
            side = False
            if scheduled[ei] and end > self.t_start:
                side = self._line_at_start(ei)
            for j in range(len(times[ei])):
                if j % _CHECK_EVERY == 0:
                    self.check()
                if scheduled[ei]:
                    side = self._line_crossing(ei, j, side)
                else:
                    self._found_line_crossing(ei, j)

    def _stop(self, t: float, stop) -> None:
        self.entries.stops.setdefault(t, []).append(stop)

    def _stop_after(self, line: LineCrossings, j: int, stop) -> None:
        """Puts ``stop`` a double after the ``j``-th crossing of ``line``, where the run and the
        next crossing leave room for it."""
        times = line.times
        after = math.nextafter(times[j], math.inf)
        if after <= self.t_end and (j + 1 >= len(times) or after < times[j + 1]):
            self._stop(after, stop)
            if stop.moved_from_crossing and self.n_cols:
                self.entries.moved.append((times[j], stop))

    def _line_at_start(self, ei: int) -> bool:
        """The side line ``ei`` stands on just after the start.

        A strict trigger that turns true there (`time > T` in a run from T) fires a double
        after it. At the run's start a column that moves its crossing
        at T is refused (:meth:`_refuse_start_crossings`);
        a replan from T, where another event fired, has the
        run pass through the crossing, and refuses such a
        column at the fire, where the two events' order is
        not read here."""
        t_start, t_end, times = self.t_start, self.t_end, self.lines[ei].times
        k = self.eng._lines.probes[ei]
        at_start = self.probe(t_start, k) > 0.5
        inside = self._points(k, t_start, times[0] if times else t_end)
        if inside:
            side = self._holds_on(ei, inside)
        elif times:
            side = at_start
        else:
            side = self.probe(t_end, k) > 0.5
        t_plus = math.nextafter(t_start, math.inf)
        if any(line == ei and self._near(t, t_start) for line, t in self.passed):
            return side  # the plan it is checked against reads nothing here
        if side != at_start and t_plus <= t_end and (not times or t_plus < times[0]):
            tau: list[float] = []
            if self.n_cols and not self.at_run_start and ei < self.n_events:
                tau = self._replan_start_tau(ei)
            moved = bool(side and self.from_replan)
            stop = _core.HeldEventStop(
                ei, False, side, False, side, tau, moved_from_crossing=moved
            )
            stop.past_timer = True
            self._stop(t_plus, stop)
        return side

    def _line_crossing(self, ei: int, j: int, before: bool) -> bool:
        """Adds the stops of the ``j``-th crossing of the scheduled line ``ei``, which stands on
        the side ``before`` up to it, and gives the side after it."""
        line = self.lines[ei]
        t = line.times[j]
        strict = line.strict[t]
        tau = _tau(line.taus.get(t)) if self.n_cols else []
        after = self._side_after(ei, j, before)
        # A counter clock is worked out to a rounding, which can put it on either side of its
        # threshold at the crossing: `>=` holds there, and `>` does not.
        at_t = line.holds.get(t) if after != before else None
        timer = at_t is not None
        if at_t is None:
            at_t = self.probe(t, self.eng._lines.probes[ei]) > 0.5
        make = _core.HeldEventStop
        # An equality's crossing is no touch where the trigger stays as it
        # turns there: `min(time, 3) == 3` holds from 3 on.
        if line.touch[t] and after == before:
            if not at_t and not before:
                met = self._double_beside(ei, t)
                if met is not None:
                    t, at_t = met, True
            touch = make(ei, True, strict, False, at_t, tau)
            touch.never_holds = not (at_t or before) and ei in self.eng._lines.equalities
            self._stop(t, touch)
            if after and not at_t:
                # The trigger rises just after the touch only where it
                # is true there (`time != 2`), not where another factor
                # holds it false (`time == 5 && k > 2`, k = 1).
                rise = make(ei, False, False, False, True, tau, moved_from_crossing=True)
                self._stop_after(line, j, rise)
        elif at_t == after or (self._just_taken(t) and not line.time_only[t]):
            # A crossing the run has just taken, seen again, keeps its one stop.
            stop = make(ei, False, strict, False, after, tau)
            stop.on_timer, stop.past_timer = timer and at_t == after, timer and at_t != after
            self._stop(t, stop)
        else:
            # The trigger at the crossing itself differs from
            # the open interval after it: `time > 5` is false at
            # 5 and fires just after it, so the row at 5 is
            # before the event, as in the previous engine;
            # `(time % 12) == 0` is true at 12 alone and fires
            # there. The run takes the value at the crossing
            # there, where it changes, and the value after it a
            # double later.
            at_stop = make(ei, False, strict, False, at_t, tau)
            if at_t != before:
                self._stop(t, at_stop)
            elif ei < self.n_events and not at_t and not (j == 0 and ei in self.standing):
                # Not on the first crossing of a
                # trigger that stands true where a replan starts (`standing`): that
                # crossing is the one it has just taken, seen again from a clock a
                # rounding short of it, where the run keeps it true; held false there,
                # it would rise again a double later and fire twice.
                at_stop.stays = True
                self.entries.held.append((t, at_stop))
            later = make(ei, False, False, False, after, tau, moved_from_crossing=after)
            later.past_timer = timer
            self._stop_after(line, j, later)
        return after

    def _double_beside(self, ei: int, t: float) -> float | None:
        """The double nearest ``t``, a crossing the trigger of line ``ei`` only touches at and does
        not hold on, at which it does hold: `time*0.3 + time*0.1 == 0.9` turns true within a
        few roundings of the time its sides meet at (#2060)."""
        k, below, above = self.eng._lines.probes[ei], t, t
        for _ in range(_DOUBLES_BESIDE):
            below, above = math.nextafter(below, -math.inf), math.nextafter(above, math.inf)
            for at in (below, above):
                if self.t_start < at <= self.t_end and self.probe(at, k) > 0.5:
                    return at
        return None

    def _side_after(self, ei: int, j: int, before: bool) -> bool:
        """The side line ``ei`` takes after its ``j``-th crossing."""
        line, k = self.lines[ei], self.eng._lines.probes[ei]
        times, t = line.times, line.times[j]
        b: float | None = None
        if j + 1 < len(times):
            b = times[j + 1]
        elif self.focus is not None and ei in self.focus.bound_ev:
            b = self.focus.bound_ev[ei]
        elif t == self.t_end:
            b = self.line_beyond[ei]
        elif self._ends_soon(t):
            b = self._after_end([ei], lines=True)[ei]
        if b is not None and ei in self.standing and self._just_taken(t) and self._just_taken(b):
            # Two parts of the trigger turn at the crossing just taken, a rounding apart (`floor(P)
            # >= 6` turns with `P >= 6`). Read between them it can be false, and it would rise
            # again at the second and fire twice.
            return True
        inside = self._points(k, t, self.t_end if b is None else b)
        if inside:
            return self._holds_on(ei, inside)
        if b is None:
            return self.probe(self.t_end, k) > 0.5
        if line.touch[t]:
            return before
        if line.strict[t]:
            return not before
        return self.probe(t, k) > 0.5

    def _holds_on(self, ei: int, inside: list[float]) -> bool:
        """Whether line ``ei``'s trigger holds between two of its crossings, read at the
        points ``inside`` as :meth:`_value_on` reads a slot: they disagree where the
        schedule missed a crossing, and the event would fire at the wrong time. Points a
        counter clock's rounding apart can sit on either side of the crossing just taken."""
        k = self.eng._lines.probes[ei]
        first, last = (self.probe(t, k) > 0.5 for t in (inside[0], inside[-1]))
        if first == last or (
            self.clocks and _within_clock_rounding(self.at(inside[0]), self.at(inside[-1]))
        ):
            return first
        whose = (
            f"event {self.eng._event_label(ei)!r}'s trigger"
            if ei < self.n_events
            else "an event trigger a rate law reads"
        )
        raise _refuse(
            "held.not_supported",
            f"The held engine cannot place every crossing of {whose}: it is "
            f"{'true' if first else 'false'} at t = {inside[0]!r} and "
            f"{'true' if last else 'false'} at t = {inside[-1]!r}, with no crossing between them "
            f"in the schedule. {WAY_BACK}",
        )

    def _found_line_crossing(self, ei: int, j: int) -> None:
        """The stop of the ``j``-th crossing of a trigger that reads the state as well, which the
        run reads there. On a strict comparison of the time (`time > 5 && X > 1`) it is a double
        later: as on a trigger on the time alone, the comparison turns just after the
        crossing, with any event on the time alone that turns there."""
        line = self.lines[ei]
        t = line.times[j]
        touch, strict = line.touch[t], line.strict[t]
        tau = _tau(line.taus.get(t)) if self.n_cols else []
        make = _core.HeldEventStop
        if strict and not touch and line.time_only[t]:
            later = make(ei, False, True, True, False, tau, moved_from_crossing=True)
            self._stop_after(line, j, later)
        else:
            self._stop(t, make(ei, touch, strict, True, False, tau))

    def _replan_start_tau(self, ei: int) -> list[float]:
        """The τ of a fire just after a replan's start, of scheduled event
        ``ei`` whose crossing is the start itself, where an event that fired
        there moved the schedule: its crossing's τ, NaN in each column that
        moves another crossing there apart from it (the fire comes after
        them, and such a column swaps them), which the run refuses."""
        of_event = self.eng._tables.switch_to_events
        own_ids = frozenset(sid for sid, eis in of_event.items() if ei in eis)
        if not own_ids:
            return []
        own: list[tuple[float, ...]] = []
        others: list[tuple[float, ...]] = []
        met: list[tuple[float, ...]] = []
        for c in self._crossings_at_start():
            rate = self._rate(c)
            met.append(rate)
            if c.switch_id in own_ids:
                own.append(rate)
            elif not self.from_replan or c.switch_id in of_event:
                # On an in-run replan (`from_replan=True`), the loop's `last_flips`
                # holds the switch flips at `t_start`, so only other event
                # triggers force a NaN tie here while switches are checked for
                # commutation at run time (issue #2376). On a carried leg
                # starting a fresh run, `last_flips` is empty so switches
                # at `t_start` must stay in `others`.
                others.append(rate)
        if not own:
            # It turned with no crossing of its own, as `max(0, time - P) > 0`
            # does at P: with the switches that cross there.
            return _tau(met) if met else [math.nan] * self.n_cols
        full = _tau(own) or [0.0] * self.n_cols
        for j in range(self.n_cols):
            if any(not _same(o[j], full[j]) for o in others):
                full[j] = math.nan
        return full if any(v != 0.0 for v in full) else []

    def _refuse_start_crossings(self) -> None:
        """Refuse each column that moves a crossing at the run's start itself, where an event's
        trigger turns there (`time > tau`, `time >= tau`, `S*(time >= tau) > 0.1`, tau = t_start).
        Moved later, the event fires later; moved earlier, the trigger starts on the far side of
        its threshold, where the event fires at the start or not at all, as the trigger's
        initial value says. The time it fires has no derivative there."""
        wanted = frozenset(self.eng._tables.switch_to_events)
        if not wanted:
            return
        names = [*self.columns, *(f"initial value {i}" for i in range(self.n_ic))]
        refused: dict[str, set[str]] = {}
        for c in self._crossings_at_start(wanted):
            moving = [names[j] for j, v in enumerate(self._rate(c)) if v != 0.0]
            for ei in self._turned_by(c) if moving else ():
                refused.setdefault(self.eng._event_label(ei), set()).update(moving)
        if refused:
            raise _turns_at_start(refused, self.t_start)

    # ── The entries, joined ───────────────────────────────────────────────────

    def _set_trigger_slots(self) -> None:
        """Gives each trigger slot what its line takes at each of its stops, and at the start the
        side it holds. A replan sets at its start only the slots the events
        that fired moved (G7 step 7): a slot whose side is read
        otherwise here, a strict comparison's crossing a double
        ahead of its turn, turns a double later, as its line
        would have turned it."""
        slots, ne = self.eng._lines.slots, self.n_events
        if not slots:
            return
        flips, stops = self.entries.flips, self.entries.stops
        for t in list(stops):
            here = stops[t]
            of_events = [st for st in here if st.event_idx < ne]
            if len(of_events) == len(here):
                continue
            for st in here:
                if st.event_idx >= ne:
                    flip = (slots[st.event_idx - ne], 1.0 if st.fires_after else 0.0)
                    flips.setdefault(t, []).append(flip)
            if of_events:
                stops[t] = of_events
            else:
                del stops[t]
        if not self.held_now:
            return
        sides = {k: self.branches[k] for k in slots}
        self._keep_sides(sides, self.held_now)
        t_plus = math.nextafter(self.t_start, math.inf)
        for k, v in sides.items():
            self.branches[k] = v
            if v != self.held_now.get(k, v) and t_plus <= self.t_end:
                flips.setdefault(t_plus, []).append((k, v))

    def _keep_sides(self, sides: dict[int, float], held_now: Mapping[int, float]) -> None:
        """Keep in ``sides``, each trigger slot's side read at the start,
        the side the slot holds (``held_now``) where its comparison is back on
        that side at once: the crossing the run has just taken, seen again
        from the integrated clock (:meth:`_keeps_its_side`).

        The comparison's first crossing and the side before it are looked for
        past the run's end, over as long as the run and at least one unit of
        time: a replan at the run's end, or a run that goes on from
        one, has no span of its own to read them in (issue #2375)."""
        doubt = [k for k in sides if k in held_now and sides[k] != held_now[k]]
        if not doubt:
            return
        switch_of = {k: self.eng.slots[k].switch for k in doubt}
        crossings, far = self._look_ahead(
            self.t_start,
            max(self.t_end - self.t_start, 1.0),
            frozenset(switch_of.values()),
            True,
        )
        first: dict[int, Any] = {}
        for c in crossings:
            first.setdefault(c.switch_id, c)
        for k in doubt:
            if self._keeps_its_side(k, held_now[k], first.get(switch_of[k]), far):
                sides[k] = held_now[k]

    def _keeps_its_side(self, k: int, held: float, crossing, far: float) -> bool:
        """Whether a trigger slot that holds ``held`` keeps it where its
        comparison, read off the integrated clock at the start, gives
        another side (issue #2375). The plan turns the slot where the schedule has
        its clock cross, and the integrated clock can stand on the threshold, or
        a rounding short of it, after that crossing: read there, the slot would
        drop back to the side before the crossing and rise again a double later,
        and the trigger it is in would fire a second time. So it keeps ``held``
        where the comparison is back on that side at once: its first crossing
        after the start (``crossing``; ``None`` with none up to ``far``) is within its clocks'
        rounding of it and not a touch, or it takes ``held`` on the first piece after the start,
        as a strict comparison of a clock that stands on its threshold does.

        Where nothing has written a value the comparison reads since the slot
        took ``held`` (``unwritten``), its clocks have only been integrated, and
        the side read is the rounding of that alone, however many doubles the
        solver's steps have put it off: beside a fast species they are hundreds
        to thousands, not one instant's. The slot keeps ``held`` where the
        clocks move back toward it (a crossing to come), or stand still
        (an event stopped them, and the comparison reads no time, so
        it stands still too). Only a comparison that moves away from it leaves
        it."""
        eng, unwritten = self.eng, k in self.unwritten
        if crossing is None:
            moves = any(i in eng._slot_species[k] for i, _ in self.moving)
            if unwritten and not moves and k not in eng._slot_reads_time:
                return True
        elif not crossing.touch and (unwritten or self._just_taken(crossing.time)):
            return True
        inside = self._points(k, self.t_start, far if crossing is None else crossing.time)
        return bool(inside) and self.probe(inside[0], k) == held

    def _order_moved_fires(self) -> None:
        """A fire moved a double past its crossing comes after another event that
        fires at the crossing; a column that moves them apart swaps their order,
        so its τ is NaN there, which the run refuses. Switch flips at the
        crossing are checked for commutation at run time via
        `moved_from_crossing` (issue #2376), so commuting pairs and unread
        output switches are not falsely refused."""
        n = self.n_cols
        for t, stop in self.entries.moved:
            others = [
                list(o.tau) or [0.0] * n
                for o in self.entries.stops.get(t, ())
                if o.event_idx != stop.event_idx and (o.reads_state or o.fires_after)
            ]
            if not others:
                continue
            own = list(stop.tau) or [0.0] * n
            for c in range(n):
                if any(not _same(o[c], own[c]) for o in others):
                    own[c] = math.nan
            if any(math.isnan(v) for v in own):
                stop.tau = own

    def _hold_at_crossings(self) -> None:
        """A strict trigger that turns true a double after its crossing holds
        the value it has at the crossing itself (`c > 5` is false where c is
        5) where the run stops there for something else: a switch that
        flips there, a row, or another event. Without a stop of its own
        there, the runtime reads it off the integrated clock, which can
        stand a rounding past the threshold, and it would fire a double
        early, in a batch of its own (issue #2386). No stop is added where
        the run does not stop already, nor where the run may work its plan
        out again there (:meth:`_may_replan_at`): the new plan starts from
        the integrated clock, which can stand past the crossing, and the
        trigger held false there would have no crossing left to fire at."""
        entries = self.entries
        if not entries.held:
            return
        stopped = set(entries.flips) | set(entries.stops) | set(entries.row_reads)
        replans = self._may_replan_at()
        for t, at_stop in entries.held:
            if t in stopped and not replans(t):
                self._stop(t, at_stop)

    def _may_replan_at(self) -> Callable[[float], bool]:
        """Whether a batch at a time of the plan's event stops may move the schedule, so that the
        run works its plan out again there (issue #2386): where a stop there is an
        event's that moves it; where an event may fire there and one the
        engine roots moves it, as it can fire in that batch's cascade; and
        anywhere where a delayed event moves it, or where one the engine
        roots does and any event is delayed, as a delayed assignment is
        applied at a time the plan does not list."""
        meta = self.eng._tables.event_meta
        movers = frozenset(ei for ei in range(self.n_events) if meta[ei].moves_schedule)
        if not movers:
            return lambda t: False
        delayed = self.eng._delayed
        found = any(not meta[ei].is_scheduled for ei in movers)
        if movers & delayed or (found and delayed):
            return lambda t: True
        at = {
            t
            for t, stops in self.entries.stops.items()
            if any(
                st.event_idx in movers
                or (found and (st.fires_after or st.touch or st.reads_state))
                for st in stops
            )
        }
        return at.__contains__

    def _make_instants(self) -> None:
        """The plan's instants, from its entries by time. A touch a row is on (`time == 2`)
        changes no value, but is an instant for the row to read it at."""
        entries, in_rhs, rounding = self.entries, self.eng._in_rhs, self.eng._rounding
        tables, bends_rhs = self.eng._tables, self.eng._bends_rhs
        # Where every flip is planned here, one that only the condition of another switch reads
        # changes nothing the integration sees, the columns included: the run need not start the
        # solver again there. An event or a surface may still go by that condition. So does a
        # column at an instant where a switch the rates read turns with this one, or is found to
        # turn only during the run (`tables.dependents`): its τ may be this one's alone.
        all_planned = not (self.n_events or tables.roots)
        if self.n_cols and tables.dependents:
            all_planned = False
        flips, stops, row_reads = entries.flips, entries.stops, entries.row_reads
        times = sorted(set(flips) | set(stops) | set(row_reads))
        instants = []
        for t in times:
            here = []
            read = False
            at_t = flips.get(t, ())
            moves_a_column = self.n_cols > 0 and any(
                bends_rhs[k] or _no_tau(self.slots[k].taus.get(t)) for k, _ in at_t
            )
            bends = bends_rhs if all_planned and not moves_a_column else in_rhs
            for k, v in at_t:
                slot, reads = self.slots[k], bool(bends[k])
                read = read or reads
                need_tau = reads or self.n_events > 0
                tau = _tau(slot.taus.get(t)) if need_tau else []
                rate = _tau(slot.moves.get(t)) if need_tau else []
                here.append(_core.HeldFlip(k, v, reads, tau, rate, rounding.get(k, 0)))
            row_flips = [_core.HeldFlip(k, v, bool(bends[k])) for k, v in row_reads.get(t, ())]
            instants.append(_core.HeldInstant(t, here, read, stops.get(t, []), row_flips))
        # Where the run has each clock at any of them.
        ids = [i for i, _ in self.moving]
        self.out.clocks = _core.HeldClocks(
            self.t_start, ids, [self.y[i] for i in ids], [r for _, r in self.moving]
        )
        if self.focus is not None:
            self.focus.done(times, instants)
        else:
            self.out.instants = instants

    # ── The slots just after a fire ───────────────────────────────────────────

    def first_values(self, moved: Sequence[int]) -> tuple[dict[int, float], dict[int, float]]:
        """The value each scheduled slot of ``moved`` takes just after the start: the first piece
        of its run, read as :meth:`plan` reads it. And, of those whose condition at the start
        itself gives another value, that value: what a row there reads (HeldInstant.row_flips).

        Only the switches those slots hold are evaluated, each on its own
        (:meth:`CrossingSchedule.evaluate`), so their crossings are those the
        whole plan places. An event that moves the schedule needs no more at
        the instant it fires (contract G7 step 4); the rest of the run is
        planned once, after the batch (step 7), and not twice (#2378).

        A trigger slot takes its comparison's side at the start itself, as
        its line starts (:class:`Lines`): the trigger it is in is
        read at the instant, where the line's first stop after it is planned
        at step 7. It keeps the side it holds where that read is the
        crossing just taken, seen again (:meth:`_keep_sides`)."""
        eng, t_start = self.eng, self.t_start
        placed = [k for k in moved if k not in eng._trigger_slots]
        first: dict[int, float] = {}
        if placed:
            pieces = frozenset(placed)
            switches = frozenset(
                sid for sid, ks in eng._slots_of.items() if not pieces.isdisjoint(ks)
            )
            ev = self._evaluate(t_start, self.t_end, switches, columns=())
            self.check()
            _refuse_over_budget(ev, t_start, self.t_end, eng._stops)
            for c in ev.crossings:
                if c.where != "event trigger":
                    for k in eng._slots_of[c.switch_id]:
                        first.setdefault(k, float(c.time))
        out = {k: self.probe(t_start, k) for k in moved if k in eng._trigger_slots}
        self._keep_sides(out, eng._trigger_values())
        row_reads: dict[int, float] = {}
        for k in placed:
            b = first.get(k)
            end = self.t_end if b is None else b
            out[k] = self._value_on(k, NO_SLOT_CROSSINGS, 0, (), t_start, end, b is not None)
            at_start = self.probe(t_start, k)
            if not _same(at_start, out[k]):
                row_reads[k] = at_start
        self._put_bends_together([k for k in placed if k not in first], out)
        return out, row_reads


def _turns_at_start(refused: Mapping[str, set[str]], t: float) -> Exception:
    """The refusal of the columns that move the crossing of an event's trigger at the run's start
    ``t``: ``refused`` has them by event."""
    params = sorted({p for ps in refused.values() for p in ps})
    events = ", ".join(f"'{e}'" for e in sorted(refused))
    return SensitivityRefusedForParametersError(
        f"Forward sensitivity is refused for {', '.join(params)}: the trigger of event "
        f"{events} crosses its threshold at the run's start, t={t!r}, and "
        f"{'these parameters move' if len(params) > 1 else 'this parameter moves'} "
        "that crossing. Moved later, the event fires later; moved earlier, the "
        "trigger starts past its threshold, where the event fires at the start or "
        "not at all. The time it fires has no derivative there. Start the run "
        "before or after the crossing, or drop these parameters.",
        code="sens.refused_for_parameters",
        details={"parameters": params, "t": t},
    )
