"""The held engine: a run on the held copy of a model (issue #2052).

Phase 3.5 of the integrator refactor (#1781). ``Simulator(model,
switches="held")`` runs the held copy of the model (``bngsim._held``, issue
#2051), whose switches read one branch slot each, on its own run loop
(``src/held_engine.cpp``). Before each run this module works out the run's
plan from the crossing schedule (``bngsim._crossing_schedule``, issue #2050):
the value of every slot just after the start, and the instants in the run
where a slot changes, each with the value it takes just after the instant
(contract G7 step 2). The loop stops on each instant exactly, sets the slots
and restarts there. In a run with forward-sensitivity columns each flip the
right-hand side reads carries its τ, how its crossing time moves with each
column, from the schedule's exact derivative trees, and the loop jumps the
columns there (contract G5). A clock crossing's τ reads the clock's start
too, through the rows the run's columns start with (issue #2054). A column
that moves the edge of a power singular there is carried across it in a frame
that moves with the edge, as today's engine carries it (issue #545).

What it takes is switches on the time, on parameters, on a counter clock
(contract D7), on the state, unbracketable ``root_on_t`` time switches
(contract D11(a)), and SBML/Antimony events (contract G7, issue #2056), in
plain runs and with forward-sensitivity columns alike. Everything else is
refused by name, each with a code of its own: sliding modes (``held.slide``,
#2057) and what the engine does not take yet (``held.not_supported``). The
engine never steps over a switch and never hands a run to today's engine.

The plan reads no SymPy: the schedule is evaluated in ExprTk, its τ included,
and each slot's value is its probe read on the model as loaded. See
``docs/development/held-engine.md``.
"""

from __future__ import annotations

import copy
import functools
import math
import re
import struct
import time
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from . import _held_replan
from ._exceptions import NotSupportedError, SimulationError, SimulationTimeout

if TYPE_CHECKING:
    from ._model import Model

#: The values ``Simulator(switches=...)`` takes.
SWITCHES = ("live", "held")

#: How many of the branches a run starts on its refusal of a right-hand side
#: that is not finite there names: a message, not a decision.
_NAMED = 8

#: How many pieces of a slot's run the plan works out between two looks at the
#: run's clock (``timeout=``): a look costs a clock read, a piece about 5 µs.
_CHECK_EVERY = 4096

#: Where in a piece the plan reads a slot's value: two points at fractions of
#: the piece no switch singles out (2 - phi and phi - 1). A switch can differ at
#: a single time the schedule places no crossing on, and such times are round
#: (a whole day, a half): a piece's middle or end can be one, these two are not.
#: Two reads that differ say the schedule missed a crossing inside the piece.
_READ_AT = (0.3819660112501051, 0.6180339887498949)

#: The constructs whose slot holds 1 or 0, by side (bngsim._held).
_TWO_STATE = frozenset(("compare", "truth", "equal", "not_equal"))

#: Where a slot holds a switch (bngsim._held._HELD_WHERE).
_HELD_WHERE = ("function", "parameter")

#: How many plans an engine keeps for reuse: a fit that runs one Simulator
#: over several protocols (each its own span or start) alternates between as
#: many.
_PLANS_KEPT = 8
#: How many legs' ends the trigger slots' values are kept for (issue #2375).
_LEG_ENDS_KEPT = 8
#: How far a counter clock may stand from where the schedule has it, as a part of its size: a
#: rounding error a step, up to billions of steps.
_CLOCK_REACHES = (1e-14, 1e-12, 1e-10, 1e-8, 1e-6)

#: The Python-side state of a Model that describes how its rows are reported
#: and where it stands, carried from the model given to its held copy: the
#: same as Model.clone carries, less what was made from the model's texts (the
#: compiled right-hand side, the Jacobian, the output sensitivities, the
#: crossing caches), which the held copy's texts replace.
_CARRIED_COPIED = (
    "_loaded_params",
    "_ar_report_map",
    "_varvol_conc_map",
    "_varvol_amount_map",
    "_varvol_ar_conc_map",
    "_varvol_ar_amount_map",
    "_varvol_target_amount_map",
    "_varvol_event_resize_map",
    "_frozen_params",
)
_CARRIED_SHARED = (
    "_loaded_state",
    "_loaded_attachment",
    "_maybe_pinned",
    "_last_run_end",
    "_last_run_reached",
    "_source_text",
    "_edits",
    "_sbml_record",
    "_ssa_issues",
)


def _refuse(code: str, message: str, **details: Any) -> NotSupportedError:
    return NotSupportedError(message, code=code, details=details or None)


class _Rows:
    """Which of some times a run reports a row at, as ``TimeSpec::output_times``
    makes its rows, without making them: a run of ``n_points`` rows has its
    row at the index nearest each time, worked out as the C++ works it out,
    and a run's sample times are read once times are asked about and searched
    (:func:`numpy.searchsorted`). A run with no crossing to ask about pays
    nothing."""

    __slots__ = ("_times", "_sample", "_t0", "_t1", "_n", "_dt")

    def __init__(self, times: Any):
        self._times = times
        self._sample: np.ndarray | None = None

    def at(self, ts: np.ndarray) -> np.ndarray:
        """Whether the run has a row at each of ``ts``, as booleans."""
        if self._sample is None:
            times = self._times
            self._sample = np.asarray(times.sample_times, dtype=np.float64)
            self._t0, self._t1 = float(times.t_start), float(times.t_end)
            self._n = int(times.n_points)
            self._dt = (self._t1 - self._t0) / (self._n - 1) if self._n > 1 else 0.0
        ts = np.asarray(ts, dtype=np.float64)
        sample = self._sample
        if len(sample):
            i = np.minimum(np.searchsorted(sample, ts), len(sample) - 1)
            return sample[i] == ts
        n, t0, dt = self._n, self._t0, self._dt
        if not (dt > 0.0 and math.isfinite(dt)):
            return ts == t0
        with np.errstate(invalid="ignore", over="ignore"):
            near = np.rint((ts - t0) / dt)
            on = ts == self._t1
            for d in (-1.0, 0.0, 1.0):
                k = near + d
                on |= (k >= 0) & (k <= n - 2) & (t0 + k * dt == ts)
        return on

    def __call__(self, t: float) -> bool:
        return bool(self.at(np.array([t]))[0])


def _same(a: float, b: float) -> bool:
    """Whether two slot values are one value, NaN included."""
    return a == b or (math.isnan(a) and math.isnan(b))


def _drop_turned(out, turned, times, moves) -> dict[int, list[float]]:
    """Takes out of ``times`` the crossings that turned the slots of ``turned`` (:meth:`HeldEngine.
    _as_left`), up to the time each is over by, and gives their τ. The plan ``out`` says when the
    last of them is over."""
    taus: dict[int, list[float]] = {}
    for k, over in turned.items():
        again = [t for t in times[k] if t <= over]
        taus[k] = _tau([rate for t in again for rate in moves[k].get(t, ())])
        times[k] = times[k][len(again) :]
        out.start_over = max(out.start_over, over)
    return taus


def _clock_at(start: float, rate: float, t: float, t_start: float) -> float:
    """Where a counter clock that stands at ``start`` at ``t_start`` and moves
    at ``rate`` stands at ``t``: ``x_i(t_start) + r_i·(t - t_start)``
    (contract D7)."""
    return start + rate * (t - t_start)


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
    from ._switch_sensitivity import _same_instant

    moved = False
    for u, v in zip(x, z, strict=True):
        if u != v:
            if not _same_instant(u, v):
                return False
            moved = True
    return moved


def _nearness(at, clocks: bool) -> Callable[[float, float], bool]:
    """Whether a time and a later one are one instant, as far as the rounding of either, or of
    a counter clock there, can tell."""
    from ._switch_sensitivity import _same_instant

    def near(a: float, b: float) -> bool:
        return _same_instant(a, b) or (
            clocks and b - a <= 1e-9 * max(abs(b), 1.0) and _within_clock_rounding(at(a), at(b))
        )

    return near


def _passed_over(
    crossings, line_of, probes, t_start, t_end, near, probe, next_of
) -> set[tuple[int, float]]:
    """The crossings that leave a scheduled trigger as it was, by ``(line, time)``: two or more
    parts of it turn at one instant (``near``), and it holds just before it what it holds just
    after. What it reads there in between is the rounding of their times: `sin(2*pi*time/24) >
    0` and `time % 24 < 12` differ for a few doubles at 12. Times that are exact keep what they
    read (`time >= 12 && time % 24 <= 12` holds at 12), and so does a part that holds at one
    time alone (`time % 12 == 0`).

    ``probes``: each scheduled line's probe. ``next_of``: a line's next crossing after
    ``t_end``, which can be the other part of one on it."""
    lines: dict[int, list] = {}
    for c in crossings:
        if c.where == "event trigger":
            for ei in line_of.get(c.switch_id, ()):
                if ei in probes:
                    lines.setdefault(ei, []).append(c)
    passed: set[tuple[int, float]] = set()
    for ei, found in lines.items():
        cuts = [i for i in range(1, len(found)) if not near(found[i - 1].time, found[i].time)]
        for i, j in zip([0, *cuts], [*cuts, len(found)], strict=True):
            group = found[i:j]
            first, last = group[0].time, group[-1].time
            before = found[i - 1].time if i else t_start
            after = found[j].time if j < len(found) else math.inf
            split = first != last or (last == t_end and near(t_end, next_of(ei)))
            if (
                any(c.touch for c in group)
                or not (split or sum(c.parts for c in group) > 1)
                or not any(c.rounded or (split and c.clocks) for c in group)
                or near(before, first)
            ):
                continue
            d = min(1e-9 * max(abs(last), 1.0), (first - before) / 2, (after - last) / 2)
            if (probe(first - d, probes[ei]) > 0.5) == (probe(last + d, probes[ei]) > 0.5):
                passed.update((ei, c.time) for c in group)
    return passed


class _LegEnd(NamedTuple):
    """Where a run ended (:meth:`HeldEngine._note_leg_end`)."""

    t: float
    #: The species of ``HeldEngine._left_reads`` there.
    read: np.ndarray
    #: The side each slot held, and the parameters its comparison read.
    sides: dict[int, float]
    params: dict[int, tuple[float, ...]]


def _keeps_its_side(
    value, held, crossing, touch, after, t_start, at, unwritten=False, still=False
) -> bool:
    """Whether a trigger slot that holds ``held`` keeps it where its
    comparison, read off the integrated clock at ``t_start``, gives
    ``value`` (issue #2375). The plan turns the slot where the schedule has
    its clock cross, and the integrated clock can stand on the threshold, or
    a rounding short of it, after that crossing: read there, the slot would
    drop back to the side before the crossing and rise again a double later,
    and the trigger it is in would fire a second time. So it keeps ``held``
    where the comparison is back on that side at once: its first crossing
    after ``t_start`` (``crossing``) is within its clocks' rounding of it and
    not a touch, or it takes ``held`` on the first piece after ``t_start``
    (``after``), as a strict comparison of a clock that stands on its
    threshold does.

    Where nothing has written a value the comparison reads since the slot
    took ``held`` (``unwritten``), its clocks have only been integrated, and
    the side read is the rounding of that alone, however many doubles the
    solver's steps have put it off: beside a fast species they are hundreds
    to thousands, not one instant's. The slot keeps ``held`` where the
    clocks move back toward it (a crossing to come), or stand still
    (``still``: an event stopped them, and the comparison reads no time, so
    it stands still too). Only a comparison that moves away from it leaves
    it."""
    if held is None or value == held:
        return False
    if unwritten and not touch and (crossing is not None or still):
        return True
    if (
        crossing is not None
        and not touch
        and (crossing == t_start or _within_clock_rounding(at(crossing), at(t_start)))
    ):
        return True
    return after == held


def _side_after(probe, k: int, t_start: float, b: float) -> float | None:
    """Slot ``k``'s comparison on the piece from ``t_start`` to ``b``, read
    inside it; ``None`` where the piece is too narrow to read inside."""
    for f in _READ_AT:
        pt = t_start + (b - t_start) * f
        if t_start < pt < b:
            return probe(pt, k)
    return None


class HeldEngine:
    """The held copy of a model, its crossing schedule, and the plans of its
    runs. Raises :class:`NotSupportedError` for a model the engine does not
    take, by name and with the code of the reason."""

    def __init__(
        self,
        model: Model,
        method: str,
        *,
        jacobian: str = "auto",
    ) -> None:
        from ._held import HeldCopyError, held_model

        if method != "ode":
            raise _refuse(
                "held.not_supported",
                f"switches='held' runs the ODE engine only, and this Simulator's method is "
                f"{method!r}. Leave switches out, or pass method='ode'.",
                method=method,
            )
        if jacobian == "jax":
            raise _refuse(
                "held.not_supported",
                "switches='held' does not take jacobian='jax'. Pass another jacobian.",
            )
        core = model._core
        if core.n_species == 0:
            raise _refuse(
                "held.not_supported",
                "switches='held' does not run a model with no species yet: this model's "
                "outputs are its rules alone. Leave switches out.",
            )
        with warnings.catch_warnings():
            # The table's own notes (an unread name, say) are today's engine's
            # to give, and the run gives them.
            warnings.simplefilter("ignore")
            try:
                held = held_model(model)
            except HeldCopyError as e:
                raise _refuse(
                    "held.not_supported",
                    f"switches='held' cannot make the held copy of this model: {e}",
                ) from e
        table = held.table
        for s in table:
            self_desc = f"switch {s.id} ({s.construct} in {s.where} {s.owner!r})"
            if (s.where not in _HELD_WHERE and not s.where.startswith("event")) or s.delayed:
                raise _refuse(
                    "held.not_supported",
                    f"switches='held' does not take {self_desc}"
                    + (", which reads a delayed value" if s.delayed else "")
                    + ". Leave switches out.",
                    switch=s.id,
                    owner=s.owner,
                )
        self.source = model
        self.held = held
        self._n_events = int(core.n_events)
        self._event_ids: list[str] | None = None
        self._delayed: frozenset[int] | None = None
        self.schedule = _schedule_of(model, table)
        # Which derived parameters follow their expressions on the model the
        # schedule was worked out from: its dT/dp trees chain through those.
        self._schedule_for = _attachment(model._core)
        self.slots = held.slots
        self._slots_of = _slots_crossed(table, held.slots, model._core)
        (
            self._roots,
            self._dependents,
            self._refusals,
            self._flow_scales,
            self._rooted_slots,
            self._root_gp_for,
            self._event_roots,
            self._event_meta,
            self._switch_to_events,
            self._has_scheduled_events,
            self._any_event_moves_schedule,
            self._event_root_gp_for,
        ) = _build_roots(model._core, held, self.schedule, self._slots_of)
        self._fires_anywhere = _fires_anywhere(self._event_meta, core.events_as_written())
        self._has_roots = bool(self._roots or self._dependents)
        # Only a crossing of a switch that reads a counter clock moves with
        # where the clock starts, so only then do a run's columns need the
        # clocks' start rows (:meth:`_start_columns`).
        self._reads_a_clock = any(s.reads == "clock" or s.clocks for s in table)
        self._in_rhs = [table[s.switch].in_rhs for s in held.slots]
        self._index_slot_reads(core)
        self._two_state = [s.construct in _TWO_STATE for s in held.slots]
        self.model = held.model
        _carry(model, self.model)
        # The held copy and the model its probes read are copies of the model
        # given: its parameters in its order, the held copy's slots after them.
        src = model._core
        self._param_names = tuple(src.param_names)
        n = len(self._param_names)
        for core in (self.model._core, held._live):
            if tuple(core.param_names[:n]) != self._param_names:
                raise RuntimeError("the held copy's parameters are not the model's, in its order")
        self._carried = ~np.asarray(src.param_is_internal, dtype=bool)
        self._passes = int(self._carried.sum()) + 2
        #: The carried parameters a carry writes, for the flags they were
        #: found for (:meth:`_written`).
        self._writes: tuple[list[bool], np.ndarray] | None = None
        self._plan_reads = _plan_reads(src, table, self.schedule)
        self._plans: dict[tuple, Any] = {}
        #: Whether the run being planned has a row at a time (:class:`_Rows`),
        #: or ``None`` for every time: a row on a crossing reads the slot as
        #: its condition gives it there, which the plan works out only for a
        #: crossing a row is on (HeldInstant.row_flips).
        self._rows: _Rows | None = None
        #: The crossings the last plan worked out was told no row is on: a
        #: plan kept is given to a run that has no row at any of them
        #: (:meth:`plan`).
        self._no_rows: list[np.ndarray] = []
        self._leg_ends: list[_LegEnd] = []

    def _index_slot_reads(self, core) -> None:
        """What the slots' comparisons and the events' triggers read, for a plan that takes over
        the sides they stand on: a replan's, or a run's that goes on from another."""
        from ._crossing_schedule import _contains_time

        switches = [self.held.table[s.switch] for s in self.slots]
        self._trigger_slots = frozenset(
            k for k, sw in enumerate(switches) if sw.where == "event trigger"
        )
        # A run that goes on from another takes over the side it left them on, and that of each
        # other slot a counter clock turns (:meth:`_as_left`).
        self._sides_left = self._trigger_slots | frozenset(
            k for k, sw in enumerate(switches) if sw.clocks
        )
        # What the comparison of each reads: its clocks (species, and
        # parameters events set) and its parameters (#2375).
        sp_index = {n: i for i, n in enumerate(core.species_names)}
        param_set = frozenset(core.param_names)
        self._slot_species = {
            k: frozenset(switches[k].clocks)
            | frozenset(sp_index[n] for n in switches[k].names if n in sp_index)
            for k in self._sides_left
        }
        self._slot_params = {
            k: tuple(sorted(n for n in switches[k].names if n in param_set))
            for k in self._sides_left
        }
        self._left_reads = np.array(
            sorted(frozenset(self.schedule.clocks).union(*self._slot_species.values())),
            dtype=np.intp,
        )
        # The trigger slots each event writes a value of: those whose
        # comparisons read a species it assigns (an event that rescales a
        # compartment's species assigns them all).
        self._slots_written = {
            ei: frozenset(
                k for k in self._trigger_slots if self._slot_species[k] & moves.assigned_species
            )
            for ei, moves in enumerate(self.schedule.event_moves)
        }
        # The trigger slots whose comparisons read time, which moves when
        # every clock stands still.
        self._slot_reads_time = frozenset(
            k for k in self._trigger_slots if _contains_time(switches[k].node)
        )
        # Each event whose trigger reads a counter clock, in a flag of its own too, with its probe
        # and those clocks.
        self._clock_events = {
            ei: (self.held.event_probes[ei], meta.clocks)
            for ei, meta in enumerate(self._event_meta)
            if meta.clocks and self.held.event_probes[ei] >= 0
        }

    # ── The plan ──────────────────────────────────────────────────────────────

    def plan(
        self,
        t_start: float,
        t_end: float,
        state: Iterable[float],
        check: Callable[[], None] = lambda: None,
        *,
        columns: Sequence[str] = (),
        n_ic: int = 0,
        start: Mapping[int, Sequence[float]] | None = None,
        carried: bool = False,
    ):
        """The plan of a run over ``(t_start, t_end]`` from ``state``: a
        :class:`bngsim._bngsim_core.HeldPlan`. ``check`` is called as the plan
        is worked out, so the run's ``timeout=`` covers it: it raises
        :class:`SimulationTimeout` once the run's budget is spent.

        A sensitivity run names its parameter columns in ``columns``, and has
        ``n_ic`` initial-value columns after them. Each flip of a switch the
        right-hand side reads then carries its crossing's τ = ∂t*/∂p per
        column, from the schedule's exact derivative trees (contract G5): the
        jump of the columns there is ``(f⁻ - f⁺)·τ``. A crossing on a counter
        clock also moves with where the clock starts, by its dT/dx_i times the
        clock's row of the columns at the start, ``start`` (by species, rows
        of zeros left out: :meth:`_start_columns`).

        A run that carries its columns on from the last (``carried``) goes on
        through its start: a trigger crossing there is no run's start, and is
        not refused (:meth:`_refuse_start_crossings`).

        A run that goes on where the last left off, its events carried on
        (``event_carry``), starts its trigger slots where that run left them
        (:meth:`_leg_end`), and its triggers where that run left them true
        stand true (:meth:`_standing_at`).

        A plan is worked out once for what it reads (:meth:`_plan_key`) and
        kept: a run that reads the same is given the plan kept."""
        self._refresh_schedule()
        y = [float(v) for v in state]
        columns = list(columns)
        start = {int(i): tuple(float(v) for v in row) for i, row in (start or {}).items()}
        carried = bool(carried) and bool(columns or n_ic)
        leg_end = self._leg_end(float(t_start), y)
        left, unwritten, written = leg_end or ({}, frozenset(), frozenset())
        held_now = {k: v for k, v in left.items() if k in self._trigger_slots}
        standing = self._standing_at(float(t_start)) if self._n_events else frozenset()

        def plan_from(z: list[float], turned: dict[int, float]):
            return self._plan_from(
                t_start,
                t_end,
                z,
                check,
                columns,
                n_ic,
                start,
                carried,
                held_now,
                unwritten,
                standing,
                turned,
            )

        out = plan_from(y, {})
        if leg_end is None:
            return out
        z, turned = self._as_left(out, float(t_start), y, left, unwritten, written, standing)
        return plan_from(z, turned) if turned or z != y else out

    def _plan_from(
        self,
        t_start,
        t_end,
        y,
        check,
        columns,
        n_ic,
        start,
        carried,
        held_now,
        unwritten,
        standing,
        turned,
    ):
        """:meth:`plan` from the state ``y``, with the slots of ``turned`` as :meth:`_as_left`
        gives them."""
        key = self._plan_key(float(t_start), float(t_end), y, columns, n_ic, start)
        if key is not None:
            key = (key, carried)
            if held_now:
                key += (tuple(sorted(held_now.items())), tuple(sorted(unwritten)))
            if standing:
                key += (tuple(sorted(standing)),)
            if turned:
                key += (tuple(sorted(turned.items())),)
        kept = self._plans.get(key) if key is not None else None
        # A plan kept reads what a row reads at each crossing it was told a
        # row is on (HeldInstant.row_flips); it is given to a run that has no
        # row at a crossing it was told none is on. A read where the run has
        # no row is never taken.
        rows = self._rows
        if kept is not None:
            no_rows = kept[1]
            if not len(no_rows) or (rows is not None and not rows.at(no_rows).any()):
                return kept[0]
        how: dict[str, Any] = {}
        if carried:
            how["at_run_start"] = False
        if held_now:
            how["held_now"] = held_now
            how["unwritten"] = unwritten
        if standing:
            how["standing"] = standing
        if turned:
            how["turned"] = turned
        # The slots whose switch turns at times arithmetic may round (2), or at a clock's (1), as
        # far as the run's plans have found (:meth:`_note_rounding`).
        self._rounding: dict[int, int] = {}
        out = self._work_out(t_start, t_end, y, check, columns, n_ic, start, **how)
        if key is not None:
            self._plans.pop(key, None)
            if len(self._plans) >= _PLANS_KEPT:
                del self._plans[next(iter(self._plans))]
            no_rows = np.concatenate(self._no_rows) if self._no_rows else np.empty(0)
            self._plans[key] = (out, no_rows)
        return out

    def _plan_key(self, t_start, t_end, y, columns, n_ic, start) -> tuple | None:
        """What a plan reads, as bytes where it is numbers: the run's span, its
        columns, and the values of the parameters the plan reads
        (:func:`_plan_reads`) on the model its schedule and probes are read
        on; the state where it reads that, and the clocks' rows of the
        columns at the start. ``None`` where the plan reads what
        it cannot name, and is worked out every run. The same bytes are the
        same doubles, -0.0 and each NaN apart, so two runs with one key are
        given one plan. Which derived parameters follow their expressions is
        not in it: where that changes, the schedule is worked out again and
        the plans kept are dropped (:meth:`_refresh_schedule`)."""
        reads = self._plan_reads
        if reads is None:
            return None
        positions, reads_state = reads
        live = self.held._live
        param_bytes = (
            live.get_param_values().tobytes()
            if live.uses_rateof
            else live.get_param_values()[positions].tobytes()
        )
        key: tuple = (
            struct.pack("dd", t_start, t_end),
            param_bytes,
            tuple(columns),
            int(n_ic),
        )
        if reads_state or self.schedule.clocks or self._has_roots or self._event_roots:
            key += (np.asarray(y, dtype=float).tobytes(),)
        if start:
            key += (
                tuple(
                    (i, np.asarray(row, dtype=float).tobytes()) for i, row in sorted(start.items())
                ),
            )
        return key

    def _work_out(
        self,
        t_start,
        t_end,
        y,
        check,
        columns,
        n_ic,
        start,
        at_run_start=True,
        from_replan=False,
        held_now=None,
        unwritten=frozenset(),
        standing=frozenset(),
        focus=None,
        moving=None,
        turned=None,
    ):
        """The plan of a run, worked out (:meth:`plan`). ``held_now``: the
        value each trigger slot holds where a replan or a continued leg starts,
        and ``unwritten`` the trigger slots nothing has written a value of
        since (:func:`_keeps_its_side`). ``standing``: the events whose
        triggers stand true where a replan starts, as the crossing they have
        just taken left them (:meth:`_standing_after`, :meth:`_standing_at`).

        ``focus``: a replan of a plan the run keeps (``_held_replan``, issue
        #2409), which works out only the slots and lines it names, joins them
        with the kept ones at the instants they change, and hands the run's
        instants back in ``focus.result`` rather than in the plan. ``moving``:
        :meth:`_moving_clocks` at the start, where the caller has it. ``turned``: the slots the
        last run turned at a crossing this one has again, and the time that is over by."""
        from ._bngsim_core import HeldEventStop, HeldFlip, HeldPlan
        from ._switch_sensitivity import _same_instant

        out = HeldPlan()
        if start:
            out.start_species = sorted(start)
            out.start_rows = [v for i in sorted(start) for v in start[i]]
        if self._has_roots:
            if columns and self._roots:
                out.roots = self._roots_for_columns(columns)
            else:
                out.roots = list(self._roots)
            out.dependents = list(self._dependents)
            out.flow_scales = list(self._flow_scales)
        if self._event_roots:
            if columns:
                out.event_roots = self._event_roots_for_columns(columns)
            else:
                out.event_roots = list(self._event_roots)
        if self._event_meta:
            out.event_meta = list(self._event_meta)
        if self._refusals:
            out.refusals = list(self._refusals)
        n = len(self.slots)
        if n == 0 and not self.schedule.pulses and not self._has_scheduled_events:
            return out
        live = self.held._live
        only = focus.switch_ids if focus is not None else None
        ev = self._evaluate(live, y, t_start, t_end, t_start, columns, only)
        check()
        self._refuse_over_budget(ev, t_start, t_end)
        out.stops = [float(t) for t in ev.pulses]
        if n == 0 and not self._has_scheduled_events:
            return out

        rooted = self._rooted_slots
        table = self.held.table
        # Each slot's own crossings: it holds one value between two of them.
        times: list[list[float]] = [[] for _ in range(n)]
        touch: list[dict[float, bool]] = [{} for _ in range(n)]
        taus: list[dict[float, list[tuple[float, ...]]]] = [{} for _ in range(n)]
        moves: list[dict[float, list[tuple[float, ...]]]] = [{} for _ in range(n)]
        own: list[set[float]] = [set() for _ in range(n)]

        # Scheduled event trigger crossings (issue #2056), by line: each
        # event's, then each trigger slot's (:meth:`_trigger_lines`).
        ne = self._n_events
        trig, line_of = self._trigger_lines()
        n_lines = ne + len(trig)
        ev_times: list[list[float]] = [[] for _ in range(n_lines)]
        ev_touch: list[dict[float, bool]] = [{} for _ in range(n_lines)]
        ev_strict: list[dict[float, bool]] = [{} for _ in range(n_lines)]
        ev_taus: list[dict[float, list[tuple[float, ...]]]] = [{} for _ in range(n_lines)]
        # Whether every crossing of the trigger at a time is of a comparison
        # of the time alone.
        ev_time_only: list[dict[float, bool]] = [{} for _ in range(n_lines)]
        moving = self._moving_clocks(live, t_start, y) if moving is None else moving
        at = self._state_at(t_start, y, moving)
        probe = _probe_reader(live, at)
        clocks = bool(self.schedule.clocks)
        sched = [self._event_meta[ei].is_scheduled for ei in range(ne)] + [True] * len(trig)
        ev_probes = [*self.held.event_probes[:ne], *trig]
        near = _nearness(at, clocks)
        probes = {ei: k for ei, k in enumerate(ev_probes) if sched[ei] and k >= 0}

        def next_of(ei: int) -> float:
            return self._after_end_events(live, y, t_start, t_end, [ei], line_of)[ei]

        passed = _passed_over(ev.crossings, line_of, probes, t_start, t_end, near, probe, next_of)
        self._note_rounding(ev.crossings, trig, line_of)

        for c in ev.crossings:
            t = float(c.time)
            if c.where == "event trigger":
                is_strict = table[c.switch_id].holds in (">", "<") and not bool(c.touch)
                for ei in line_of.get(c.switch_id, ()):
                    if (ei, t) in passed:
                        continue
                    if columns or n_ic:
                        rate = _crossing_tau(c, columns, n_ic, start)
                        ev_taus[ei].setdefault(t, []).append(rate)
                    on_time = table[c.switch_id].reads == "time"
                    if not ev_times[ei] or ev_times[ei][-1] != t:
                        ev_times[ei].append(t)
                        ev_touch[ei][t] = bool(c.touch)
                        ev_strict[ei][t] = is_strict
                        ev_time_only[ei][t] = on_time
                    else:
                        ev_touch[ei][t] = ev_touch[ei][t] and bool(c.touch)
                        ev_strict[ei][t] = ev_strict[ei][t] or is_strict
                        ev_time_only[ei][t] = ev_time_only[ei][t] and on_time
                continue
            for k in self._slots_of.get(c.switch_id, ()):
                if k in rooted:
                    continue
                if columns or n_ic:
                    rate = _crossing_tau(c, columns, n_ic, start)
                    moves[k].setdefault(t, []).append(rate)
                    if c.kind == "jump":
                        taus[k].setdefault(t, []).append(rate)
                if self.slots[k].switch == c.switch_id:
                    own[k].add(t)
                if not times[k] or times[k][-1] != t:
                    times[k].append(t)
                    touch[k][t] = bool(c.touch)
                else:
                    touch[k][t] = touch[k][t] and bool(c.touch)
        start_taus = _drop_turned(out, turned or {}, times, moves)
        if focus is not None:
            focus.collected(
                times,
                touch,
                taus,
                moves,
                own,
                ev_times,
                ev_touch,
                ev_strict,
                ev_taus,
                ev_time_only,
            )
        beyond = self._next_after_end(live, y, t_start, t_end, times) if n > 0 else []

        after: dict[int, float] = {}

        def past(k: int, a: float) -> float | None:
            """Where slot ``k``'s last piece, from its crossing at ``a`` to the
            run's end, ends past the end, where the piece is narrower than the
            probes can read a side in: within one instant of the end, or with
            each clock within one instant of where it ends. ``None`` where it
            is wider."""
            if not (_same_instant(a, t_end) or _within_clock_rounding(at(a), at(t_end))):
                return None
            if k not in after:
                after.update(self._after_end(live, y, t_start, t_end, [k]))
            return after[k]

        start_branches: list[float] = []
        changes: dict[float, list[tuple[int, float]]] = {}
        # An event at a crossing reads the switch as a row there reads it
        # (#2388), so the read is worked out at each crossing a trigger is
        # on too, and at every crossing where an event may fire on any.
        rows = None if self._fires_anywhere else self._rows
        no_rows = self._no_rows = []
        on_lines: Callable[[np.ndarray], np.ndarray] | None = None
        if ne and rows is not None:
            if focus is None or focus.full:
                at_triggers = np.asarray(
                    sorted({t for ts in ev_times for t in ts}), dtype=np.float64
                )

                def on_lines(ts_k: np.ndarray) -> np.ndarray:
                    return np.isin(ts_k, at_triggers)

            else:
                on_lines = focus.on_lines
        # What a row at a crossing reads, where it is the value before it.
        row_reads: dict[float, list[tuple[int, float]]] = {}
        start_reads: list[tuple[int, float]] = []
        for k in range(n):
            if focus is not None and focus.slots is not None and k not in focus.slots:
                start_branches.append(math.nan)
                continue
            if k in rooted:
                # Rooted and dependent slots start at today's comparison at
                # (t_start, y); C++ settle_roots classifies exact-surface starts
                # by G9 / D13 / D16 before the first step.
                start_branches.append(probe(t_start, k))
                continue
            if k in trig:
                # A trigger slot holds its comparison's side at the start, and
                # its line sets it from there, below.
                start_branches.append(probe(t_start, k))
                continue
            ts = times[k]
            # (a, b, b_is_crossing) for each piece the slot is constant on.
            bounds = [t_start, *ts]
            bound = focus.bound.get(k) if focus is not None else None
            values: list[float] = []
            for j, a in enumerate(bounds):
                if j % _CHECK_EVERY == 0:
                    check()
                if j + 1 < len(bounds):
                    b, crossing = bounds[j + 1], True
                elif bound is not None:
                    b, crossing = bound, True
                elif ts and ts[-1] == t_end:
                    b, crossing = beyond[k], beyond[k] > t_end
                else:
                    b, crossing = t_end, False
                last = (lambda k=k, a=a: past(k, a)) if clocks and j > 0 and not crossing else None
                values.append(
                    self._value_on(k, a, b, crossing, j, values, touch[k], own[k], probe, at, last)
                )
            start_branches.append(values[0])
            at_start = probe(t_start, k) if rows is None or rows(t_start) else values[0]
            if not _same(at_start, values[0]):
                # The first row reads the value at the start, where the run
                # starts on the side after it (`time > 0` at 0).
                start_reads.append((k, at_start))
            # The crossings a row is on, found for all at once.
            if rows is None:
                on_rows = range(len(ts))
            else:
                ts_k = np.asarray(ts, dtype=np.float64)
                on = rows.at(ts_k)
                if on_lines is not None:
                    on |= on_lines(ts_k)
                no_rows.append(ts_k[~on])
                on_rows = np.flatnonzero(on).tolist()
            for j in on_rows:
                t = ts[j]
                if (touch[k][t] or not _same(values[j + 1], values[j])) and not (
                    clocks and _within_clock_rounding(at(t), at(t_start))
                ):
                    at_t = probe(t, k)
                    if not _same(at_t, values[j + 1]):
                        # The switch holds another value at the crossing
                        # itself than past it: the value before it (`time <=
                        # 2`, `time > 2` at 2), or one of its own (`time ==
                        # 2`). A row there reads it, as in today's engine, and
                        # the run takes the value past it there.
                        row_reads.setdefault(t, []).append((k, at_t))
            for j, t in enumerate(ts):
                if not _same(values[j + 1], values[j]) or (
                    self._in_rhs[k] and _no_tau(taus[k].get(t))
                ):
                    # A touch keeps the slot's value, and so can two crossings
                    # at one instant (`floor(time() + if(time() > q, 0, 1))` at
                    # 1, q = 1), but a column that moves it, or moves the two
                    # apart, opens or shuts the window between two crossings
                    # (G5): the slot is set again there, to the value it has,
                    # with that column's τ NaN, which the run refuses.
                    changes.setdefault(t, []).append((k, values[j + 1]))
        out.branches = start_branches
        if start_reads and self._event_roots and (columns or n_ic) and not from_replan:
            start_taus = self._start_taus(live, y, t_start, columns, n_ic, start) | start_taus
        out.start_row_flips = [
            HeldFlip(k, v, bool(self._in_rhs[k]), start_taus.get(k, [])) for k, v in start_reads
        ]

        # Build scheduled event stops (issue #2056).
        event_changes: dict[float, list[HeldEventStop]] = {}
        # Fires a strict trigger moved to a double after its crossing, with
        # the crossing: their order against what else happens at the crossing.
        moved_fires: list[tuple[float, HeldEventStop]] = []
        # Stops that hold such a trigger at its crossing, where the run stops
        # there for something else (below). Not on the first crossing of a
        # trigger that stands true where a replan starts (`standing`): that
        # crossing is the one it has just taken, seen again from a clock a
        # rounding short of it, where the run keeps it true; held false there,
        # it would rise again a double later and fire twice.
        held_at_crossing: list[tuple[float, HeldEventStop]] = []
        if ne > 0:
            # A trigger slot's line is a scheduled trigger's on its comparison
            # alone, read off the slot's probe: the slot takes the value that
            # trigger takes at each of its stops, at the instant it takes it.
            ev_on_end = [
                ei
                for ei in range(n_lines)
                if sched[ei] and ev_times[ei] and ev_times[ei][-1] == t_end
            ]
            beyond_ev = self._after_end_events(live, y, t_start, t_end, ev_on_end, line_of)
            if (columns or n_ic) and at_run_start:
                self._refuse_start_crossings(live, y, t_start, columns, n_ic, start, probe)
            for ei in range(n_lines):
                if focus is not None and focus.lines is not None and ei not in focus.lines:
                    continue
                ts = ev_times[ei]
                bound = focus.bound_ev.get(ei) if focus is not None else None
                is_sched = sched[ei]
                p_idx = ev_probes[ei] if ei < len(ev_probes) else -1
                if is_sched and p_idx >= 0 and t_end > t_start:
                    val_start = probe(t_start, p_idx) > 0.5
                    b0 = ts[0] if ts else t_end
                    inside0 = [t_start + (b0 - t_start) * f for f in _READ_AT]
                    inside0 = [pt for pt in inside0 if t_start < pt < b0]
                    if inside0:
                        first_val = self._holds_on(ei, inside0, p_idx, probe, at, clocks)
                    elif not ts:
                        first_val = probe(t_end, p_idx) > 0.5
                    else:
                        first_val = val_start
                    if first_val != val_start:
                        t_plus = math.nextafter(t_start, math.inf)
                        if t_plus <= t_end and (not ts or t_plus < ts[0]):
                            # A strict trigger that turns true just after the
                            # start (`time > T` in a run from T) fires there. At
                            # the run's start a column that moves its crossing
                            # at T is refused (:meth:`_refuse_start_crossings`);
                            # a replan from T, where another event fired, has the
                            # run pass through the crossing, and refuses such a
                            # column at the fire, where the two events' order is
                            # not read here.
                            start_tau = (
                                self._replan_start_tau(
                                    live,
                                    y,
                                    t_start,
                                    ei,
                                    columns,
                                    n_ic,
                                    start,
                                    from_replan=from_replan,
                                )
                                if (columns or n_ic) and not at_run_start and ei < ne
                                else []
                            )
                            event_changes.setdefault(t_plus, []).append(
                                HeldEventStop(
                                    ei,
                                    False,
                                    first_val,
                                    False,
                                    first_val,
                                    start_tau,
                                    moved_from_crossing=bool(first_val and from_replan),
                                )
                            )
                    prev_val = first_val
                else:
                    prev_val = False
                if not ts:
                    continue
                for j, t in enumerate(ts):
                    if j % _CHECK_EVERY == 0:
                        check()
                    is_touch = ev_touch[ei][t]
                    is_strict = ev_strict[ei][t]
                    tau = _tau(ev_taus[ei].get(t)) if (columns or n_ic) else []
                    fires_after = False
                    if is_sched and p_idx >= 0:
                        b, b_cross = t_end, False
                        if j + 1 < len(ts) or bound is not None:
                            b, b_cross = (ts[j + 1] if j + 1 < len(ts) else bound), True
                        elif t == t_end:
                            b = beyond_ev.get(ei, math.nextafter(t_end, math.inf))
                            b_cross = b > t_end
                        if (
                            clocks
                            and not b_cross
                            and (
                                _same_instant(t, t_end) or _within_clock_rounding(at(t), at(t_end))
                            )
                        ):
                            b = self._after_end_events(live, y, t_start, t_end, [ei], line_of).get(
                                ei, math.nextafter(t_end, math.inf)
                            )
                            b_cross = True
                        before = prev_val
                        inside = [t + (b - t) * f for f in _READ_AT]
                        inside = [pt for pt in inside if t < pt < b]
                        if inside:
                            fires_after = self._holds_on(ei, inside, p_idx, probe, at, clocks)
                        elif not b_cross:
                            fires_after = probe(b, p_idx) > 0.5
                        elif is_touch:
                            fires_after = before
                        elif not is_strict:
                            fires_after = probe(t, p_idx) > 0.5
                        else:
                            fires_after = not before
                        prev_val = fires_after
                        at_val = probe(t, p_idx) > 0.5
                        # An equality's crossing is no touch where the trigger stays as it
                        # turns there: `min(time, 3) == 3` holds from 3 on.
                        is_touch = is_touch and fires_after == before
                        if is_touch:
                            fires_after = at_val
                        else:
                            # The trigger at the crossing itself can differ from
                            # the open interval after it: `time > 5` is false at
                            # 5 and fires just after it, so the row at 5 is
                            # before the event, as in today's engine;
                            # `(time % 12) == 0` is true at 12 alone and fires
                            # there. The run takes the value at the crossing
                            # there, where it changes, and the value after it a
                            # double later. A crossing a clock's rounding from
                            # where a replan starts is the crossing the run has
                            # just taken, seen again from the integrated clock:
                            # it keeps its one stop.
                            echo = clocks and _within_clock_rounding(at(t), at(t_start))
                            if at_val != fires_after and not echo:
                                at_stop = HeldEventStop(ei, False, is_strict, False, at_val, tau)
                                if at_val != before:
                                    event_changes.setdefault(t, []).append(at_stop)
                                elif ei < ne and not at_val and not (j == 0 and ei in standing):
                                    held_at_crossing.append((t, at_stop))
                                t_after = math.nextafter(t, math.inf)
                                if t_after <= t_end and (j + 1 >= len(ts) or t_after < ts[j + 1]):
                                    after_stop = HeldEventStop(
                                        ei,
                                        False,
                                        False,
                                        False,
                                        fires_after,
                                        tau,
                                        moved_from_crossing=bool(fires_after),
                                    )
                                    event_changes.setdefault(t_after, []).append(after_stop)
                                    if fires_after and (columns or n_ic):
                                        moved_fires.append((t, after_stop))
                                continue
                    if not is_sched and is_strict and not is_touch and ev_time_only[ei].get(t):
                        # A trigger that reads state as well, on a strict
                        # comparison of the time (`time > 5 && X > 1`): as on a
                        # trigger on the time alone, the comparison turns just
                        # after the crossing, a double later, with any event
                        # on the time alone that turns there.
                        t_after = math.nextafter(t, math.inf)
                        if t_after <= t_end and (j + 1 >= len(ts) or t_after < ts[j + 1]):
                            after_stop = HeldEventStop(
                                ei, False, True, True, False, tau, moved_from_crossing=True
                            )
                            event_changes.setdefault(t_after, []).append(after_stop)
                            if columns or n_ic:
                                moved_fires.append((t, after_stop))
                        continue
                    event_changes.setdefault(t, []).append(
                        HeldEventStop(
                            ei,
                            is_touch,
                            is_strict,
                            not is_sched,
                            fires_after,
                            tau,
                        )
                    )
                    if is_sched and is_touch and not fires_after:
                        # The trigger rises just after the touch only where it
                        # is true there (`time != 2`), not where another factor
                        # holds it false (`time == 5 && k > 2`, k = 1).
                        t_after = math.nextafter(t, math.inf)
                        if (
                            t_after <= t_end
                            and (j + 1 >= len(ts) or t_after < ts[j + 1])
                            and prev_val
                        ):
                            after_stop = HeldEventStop(
                                ei,
                                False,
                                False,
                                False,
                                True,
                                tau,
                                moved_from_crossing=True,
                            )
                            event_changes.setdefault(t_after, []).append(after_stop)
                            if columns or n_ic:
                                moved_fires.append((t, after_stop))

        if focus is not None:
            # A kept plan's replan: what it worked out, in place of the kept;
            # from here on, the instants that changed (``_held_replan``).
            changes, event_changes, row_reads, held_at_crossing, moved_fires = focus.seam(
                t_start,
                changes,
                event_changes,
                row_reads,
                held_at_crossing,
                moved_fires,
                taus,
                moves,
                moving,
            )
        for t in list(event_changes):
            stops = event_changes[t]
            for st in stops:
                if st.event_idx >= ne:
                    changes.setdefault(t, []).append(
                        (trig[st.event_idx - ne], 1.0 if st.fires_after else 0.0)
                    )
            kept = [st for st in stops if st.event_idx < ne]
            if len(kept) != len(stops):
                if kept:
                    event_changes[t] = kept
                else:
                    del event_changes[t]
        if held_now:
            sides = {k: start_branches[k] for k in trig}
            self._keep_sides(
                live, y, t_start, t_end, check, sides, held_now, probe, at, moving, unwritten
            )
            t_plus = math.nextafter(t_start, math.inf)
            for k, v in sides.items():
                start_branches[k] = v
                if v != held_now.get(k, v) and t_plus <= t_end:
                    # A replan sets at its start only the slots the events
                    # that fired moved (G7 step 7): a slot whose side is read
                    # otherwise here, a strict comparison's crossing a double
                    # ahead of its turn, turns a double later, as its line
                    # would have turned it.
                    changes.setdefault(t_plus, []).append((k, v))
            out.branches = start_branches

        # A fire moved a double past its crossing comes after another event that
        # fires at the crossing; a column that moves them apart swaps their order,
        # so its τ is NaN there, which the run refuses. Switch flips at the
        # crossing are checked for commutation at run time via
        # `moved_from_crossing` (issue #2376), so commuting pairs and unread
        # output switches are not falsely refused.
        n_cols = len(columns) + n_ic
        for t, stop in moved_fires:
            own = list(stop.tau) or [0.0] * n_cols
            others: list[list[float]] = [
                list(o.tau) or [0.0] * n_cols
                for o in event_changes.get(t, ())
                if o.event_idx != stop.event_idx and (o.reads_state or o.fires_after)
            ]
            if not others:
                continue
            for c in range(n_cols):
                if any(len(o) != n_cols or not _same(o[c], own[c]) for o in others):
                    own[c] = math.nan
            if any(math.isnan(v) for v in own):
                stop.tau = own

        # A strict trigger that turns true a double after its crossing holds
        # the value it has at the crossing itself (`c > 5` is false where c is
        # 5) where the run stops there for something else: a switch that
        # flips there, a row, or another event. Without a stop of its own
        # there, the runtime reads it off the integrated clock, which can
        # stand a rounding past the threshold, and it would fire a double
        # early, in a batch of its own (issue #2386). No stop is added where
        # the run does not stop already, nor where the run may work its plan
        # out again there (:meth:`_may_replan_at`): the new plan starts from
        # the integrated clock, which can stand past the crossing, and the
        # trigger held false there would have no crossing left to fire at.
        if held_at_crossing:
            stopped = set(changes) | set(event_changes) | set(row_reads)
            replans = self._may_replan_at(event_changes)
            for t, at_stop in held_at_crossing:
                if t in stopped and not replans(t):
                    event_changes.setdefault(t, []).append(at_stop)

        check()
        # A touch a row is on (`time == 2`) changes no value, but is an
        # instant for the row to read it at.
        all_times = sorted(set(changes) | set(event_changes) | set(row_reads))
        instants = self._instants(
            all_times, changes, event_changes, row_reads, taus, moves, moving, t_start, y
        )
        if focus is not None:
            focus.done(all_times, instants)
        else:
            out.instants = instants
        return out

    def _instants(
        self, all_times, changes, event_changes, row_reads, taus, moves, moving, t_start, y
    ) -> list:
        """The plan's instants at ``all_times``, from its entries by time."""
        from ._bngsim_core import HeldFlip, HeldInstant

        instants = []
        # At an instant the system reads, each moving clock where it stands
        # there, where the run lands a clock it integrated a rounding error
        # off, if the new branches are undefined at it (HeldInstant.clocks).
        clock_ids = [i for i, _ in moving]
        for t in all_times:
            row_flips = [HeldFlip(k, v, bool(self._in_rhs[k])) for k, v in row_reads.get(t, ())]
            flips = []
            for k, v in changes.get(t, ()):
                in_rhs = bool(self._in_rhs[k])
                need_tau = in_rhs or self._n_events > 0
                tau = _tau(taus[k].get(t)) if need_tau else []
                rate = _tau(moves[k].get(t)) if need_tau else []
                flips.append(HeldFlip(k, v, in_rhs, tau, rate, self._rounding.get(k, 0)))
            ev_stops = event_changes.get(t, [])
            ids, values = [], []
            if clock_ids and any(fl.in_rhs for fl in flips):
                ids, values = clock_ids, [_clock_at(y[i], r, t, t_start) for i, r in moving]
            instants.append(HeldInstant(t, flips, ids, values, ev_stops, row_flips))
        return instants

    def _note_rounding(self, crossings, trig, line_of) -> None:
        """Notes how far the times each slot turns at can be trusted, for the events that read
        the state: they are not read between two switches whose order is their rounding's."""
        ne = self._n_events
        if all(meta.is_scheduled for meta in self._event_meta):
            return
        for sid, rounded, clocks in {(c.switch_id, c.rounded, bool(c.clocks)) for c in crossings}:
            how = 2 if rounded else 1 if clocks else 0
            if how:
                lines = [trig[ei - ne] for ei in line_of.get(sid, ()) if ei >= ne]
                for k in (*self._slots_of.get(sid, ()), *lines):
                    self._rounding[k] = max(self._rounding.get(k, 0), how)

    def _first_values(
        self,
        t_start: float,
        t_end: float,
        y: list[float],
        check: Callable[[], None],
        slots: Sequence[int],
        row_reads: dict[int, float] | None = None,
        unwritten: frozenset[int] = frozenset(),
    ) -> dict[int, float]:
        """Each scheduled slot of ``slots``, with the value it takes just after
        ``t_start``: the first piece of its run over ``(t_start, t_end]``, read
        as :meth:`_work_out` reads it. ``row_reads``, where given, gets each
        such slot whose condition at ``t_start`` itself gives another value,
        with that value: what a row there reads (HeldInstant.row_flips).

        Only the switches those slots hold are evaluated, each on its own
        (:meth:`CrossingSchedule.evaluate`), so their crossings are those the
        whole plan places. An event that moves the schedule needs no more at
        the instant it fires (contract G7 step 4); the rest of the run is
        planned once, after the batch (step 7), and not twice (#2378).

        A trigger slot takes its comparison's side at ``t_start`` itself, as
        its line starts (:meth:`_trigger_lines`): the trigger it is in is
        read at the instant, where the line's first stop after it is planned
        at step 7. It keeps the side it holds where that read is the
        crossing just taken, seen again (:meth:`_keep_sides`)."""
        rooted = self._rooted_slots
        want = frozenset(k for k in slots if k not in rooted)
        if not want:
            return {}
        live = self.held._live
        pieces = want - self._trigger_slots
        switch_ids = frozenset(
            sid for sid, ks in self._slots_of.items() if not pieces.isdisjoint(ks)
        )
        first: dict[int, float] = {}
        if switch_ids:
            ev = self.schedule.evaluate(
                live,
                t_start,
                t_end,
                t_ref=t_start,
                state=y,
                sens_params=(),
                include_non_rhs=True,
                include_triggers=bool(self._n_events),
                include_touches=True,
                switch_ids=switch_ids,
            )
            check()
            self._refuse_over_budget(ev, t_start, t_end)
            for c in ev.crossings:
                if c.where == "event trigger":
                    continue
                t = float(c.time)
                for k in self._slots_of.get(c.switch_id, ()):
                    if k in want and (k not in first or t < first[k]):
                        first[k] = t
        moving = self._moving_clocks(live, t_start, y)
        at = self._state_at(t_start, y, moving)
        probe = _probe_reader(live, at)
        out: dict[int, float] = {}
        trig = [k for k in slots if k in want and k in self._trigger_slots]
        if trig:
            out.update({k: probe(t_start, k) for k in trig})
            self._keep_sides(
                live,
                y,
                t_start,
                t_end,
                check,
                out,
                self._trigger_values(),
                probe,
                at,
                moving,
                unwritten,
            )
        for k in slots:
            if k not in want or k in out:
                continue
            b = first.get(k)
            out[k] = self._value_on(
                k, t_start, t_end if b is None else b, b is not None, 0, [], {}, set(), probe, at
            )
            if row_reads is not None and (
                self._n_events or self._rows is None or self._rows(t_start)
            ):
                at_start = probe(t_start, k)
                if not _same(at_start, out[k]):
                    row_reads[k] = at_start
        return out

    def _note_leg_end(self) -> None:
        """Keep where a run ended and the side each slot of ``_sides_left`` holds there, for a
        run that goes on from it (:meth:`_leg_end`). Between runs the slots are set again from
        today's comparisons (:meth:`_fill_slots`), which is not the side a slot holds
        on a clock the run has just taken across its threshold."""
        core = self.model._core
        t = float(core.current_time)
        read = np.asarray(core.get_state(), dtype=float)[self._left_reads]
        others = [e for e in self._leg_ends if e.t != t or not np.array_equal(e.read, read)]
        sides = {k: float(core.get_param(self.slots[k].name)) for k in self._sides_left}
        end = _LegEnd(t, read, sides, self._slot_param_values())
        self._leg_ends = [*others[1 - _LEG_ENDS_KEPT :], end]

    def _leg_end(
        self, t_start: float, y
    ) -> tuple[dict[int, float], frozenset[int], frozenset[int]] | None:
        """The sides the slots had where the run this one goes on from ended
        (:meth:`_note_leg_end`), of the slots whose comparisons read no species set since; those
        of them that read no parameter set since either (:func:`_keeps_its_side`); and the
        species set since, as a dose given between two legs sets one. ``None`` where this run
        does not go on from one, its events not carried on from ``t_start`` (issue #2375)."""
        ends = [e for e in self._leg_ends if e.t == t_start]
        if not ends:
            return None
        carry = self.model._core.event_carry()
        if self._n_events and (carry is None or float(carry[0]) != t_start):
            return None
        # Of several, the one the most species still stand as they did in, and the last of those.
        read = np.asarray(y, dtype=float)[self._left_reads]
        end = max(reversed(ends), key=lambda e: int(np.count_nonzero(e.read == read)))
        written = frozenset(self._left_reads[end.read != read].tolist())
        sides = {k: v for k, v in end.sides.items() if not self._slot_species[k] & written}
        now = self._slot_param_values()
        return sides, frozenset(k for k in sides if end.params.get(k) == now.get(k)), written

    def _as_left(
        self, plan, t_start, y, left, unwritten, written, standing
    ) -> tuple[list[float], dict[int, float]]:
        """Where a run that goes on from another starts, by the sides that run left its slots on
        (``left``), the species ``written`` since (:meth:`_leg_end`) and the events it left true
        (``standing``): the state, and the slots that run
        turned at a crossing ``plan``, worked out from ``y``, has again, each with a time that
        crossing is over by.

        Each step the last run took rounded a counter clock, which so stands off the time its plan
        had it cross a threshold. Where that run ended about there, the clock can be short of a
        crossing the run took. Taken again, its event fires twice, and the columns jump twice.
        Or it can be past a crossing the run did not come to. No run takes that one, so the event
        fires as at a start, and the columns never jump: such a clock is moved back, to a rounding
        error before the crossing."""
        from ._switch_sensitivity import _EPS

        live = self.held._live
        now = plan.branches
        moving = self._moving_clocks(live, t_start, y)
        rates = dict(moving)
        if not rates:
            return y, {}
        # A rounding error in the time a clock of the model gives.
        ulp = _EPS * max([abs(t_start), 1.0, *(abs(y[i] / rate) for i, rate in moving)])
        slots = [k for k in left if k in unwritten and k not in self._rooted_slots]
        turned: dict[int, float] = {}
        back: dict[int, float] = {}

        def moved_back(clocks, by: float) -> None:
            for i in clocks:
                back[i] = min(back.get(i, 0.0), by - 8.0 * ulp)

        for k in slots:
            if _same(now[k], left[k]):
                continue
            clocks = [i for i in self.held.table[self.slots[k].switch].clocks if i in rates]
            by = self._clock_off_by(t_start, y, k, left[k], clocks, rates, (1.0, -1.0))
            if by is not None and by < 0.0:
                moved_back(clocks, by)
            elif by is not None and k not in self._trigger_slots:
                turned[k] = t_start + by + 16.0 * ulp
        # An event is to come where its trigger holds at the start, or just past it.
        soon = t_start + 16.0 * _EPS * max(abs(t_start), 1.0)
        read = live._evaluate_probes(t_start, y)
        read_soon = live._evaluate_probes(soon, self._state_at(t_start, y, moving)(soon))
        for ei, (probe, its_clocks) in self._clock_events.items():
            if (
                ei in standing
                or not written.isdisjoint(its_clocks)
                or max(read[probe], read_soon[probe]) <= 0.5
            ):
                continue
            clocks = [i for i in its_clocks if i in rates]
            by = self._clock_off_by(t_start, y, probe, 0.0, clocks, rates, (-1.0,))
            if by is not None:
                moved_back(clocks, by)
        if not back:
            return y, turned
        z = list(y)
        for i, by in back.items():
            z[i] += rates[i] * by
        # A slot that was turned there with the clock past it has the crossing again too.
        read = live._evaluate_probes(t_start, z)
        for k in slots:
            if k in self._trigger_slots or not _same(now[k], left[k]):
                continue
            if not _same(read[k], left[k]):
                turned[k] = t_start + 64.0 * ulp
        return z, turned

    def _clock_off_by(self, t_start, y, probe, side, clocks, rates, ways) -> float | None:
        """How far off their time ``clocks`` stand where a rounding of them alone keeps ``probe``
        from reading ``side`` at ``t_start``: the time to move them by that has it read so, ahead
        or back as ``ways`` has it. ``None`` where it is more than a rounding, so that something
        has set the probe since."""
        from ._switch_sensitivity import _EPS

        if not clocks:
            return None

        def reads_side(by: float) -> bool:
            x = list(y)
            for i in clocks:
                x[i] += rates[i] * by
            return _same(float(self.held._live._evaluate_probes(t_start, x)[probe]), side)

        size = max([abs(t_start), 1.0, *(abs(y[i] / rates[i]) for i in clocks)])
        for reach in _CLOCK_REACHES:
            for way in ways:
                far = way * reach * size
                if not reads_side(far):
                    continue
                near = 0.0
                while abs(far - near) > _EPS * size:
                    half = (near + far) / 2
                    near, far = (near, half) if reads_side(half) else (half, far)
                return far
        return None

    def _trigger_values(self) -> dict[int, float]:
        """The value each trigger slot holds now, on the held copy."""
        core = self.model._core
        return {k: float(core.get_param(self.slots[k].name)) for k in self._trigger_slots}

    def _unwritten_by(self, fired_events: Sequence[int]) -> frozenset[int]:
        """The trigger slots whose comparisons read no species the events of
        ``fired_events`` assign (:func:`_keeps_its_side`); none where one of
        them is not the model's."""
        out = self._trigger_slots
        for ei in fired_events:
            written = self._slots_written.get(ei)
            if written is None:
                return frozenset()
            if written:
                out = out - written
        return out

    def _slot_param_values(self) -> dict[int, tuple[float, ...]]:
        """The parameters each trigger slot's comparison reads, by value."""
        live = self.held._live
        return {
            k: tuple(float(live.get_param(n)) for n in names)
            for k, names in self._slot_params.items()
        }

    def _keep_sides(
        self, live, y, t_start, t_end, check, sides, held_now, probe, at, moving, unwritten
    ) -> None:
        """Keep in ``sides``, each trigger slot's side read at ``t_start``,
        the side the slot holds (``held_now``) where its comparison is back on
        that side at once: the crossing the run has just taken, seen again
        from the integrated clock (:func:`_keeps_its_side`). ``moving``: the
        clocks that move, with their rates; ``unwritten``: the slots nothing
        has written a value of since they took the side they hold.

        The comparison's first crossing and the side before it are looked for
        past the run's end, over as long as the run and at least one unit of
        time, halved while the slot's switch crosses past the schedule's
        budget there: a replan at the run's end, or a run that goes on from
        one, has no span of its own to read them in (issue #2375)."""
        doubt = [k for k in sides if k in held_now and sides[k] != held_now[k]]
        if not doubt:
            return
        moving_ids = frozenset(i for i, _ in moving)
        switch_ids = frozenset(self.slots[k].switch for k in doubt)
        span = max(t_end - t_start, 1.0)
        while True:
            far = t_start + span
            if not math.isfinite(far) or not far > t_start:
                far = math.nextafter(t_start, math.inf)
            ev = self.schedule.evaluate(
                live,
                t_start,
                far,
                t_ref=t_start,
                state=y,
                sens_params=(),
                include_non_rhs=True,
                include_triggers=True,
                include_touches=True,
                switch_ids=switch_ids,
            )
            check()
            if not {ob.switch_id for ob in ev.over_budget} & switch_ids:
                break
            if far == math.nextafter(t_start, math.inf):
                self._refuse_over_budget(ev, t_start, far)
            span /= 2
        first: dict[int, tuple[float, bool]] = {}
        for c in ev.crossings:
            if c.where != "event trigger" or c.switch_id not in switch_ids:
                continue
            t = float(c.time)
            if t_start <= t and (c.switch_id not in first or t < first[c.switch_id][0]):
                first[c.switch_id] = (t, bool(c.touch))
        for k in doubt:
            t0, touch0 = first.get(self.slots[k].switch, (None, False))
            after0 = _side_after(probe, k, t_start, far if t0 is None else t0)
            still = k not in self._slot_reads_time and not self._slot_species[k] & moving_ids
            if _keeps_its_side(
                sides[k], held_now[k], t0, touch0, after0, t_start, at, k in unwritten, still
            ):
                sides[k] = held_now[k]

    def _trigger_lines(self) -> tuple[list[int], dict[int, tuple[int, ...]]]:
        """The trigger slots the plan sets (issue #2375), and the lines of
        trigger crossings by switch: each event's own, by its index, and each
        such slot's, by the number of events plus its place in the first.

        A trigger slot holds a comparison of a counter clock in a trigger the
        engine roots (:func:`bngsim._held._held_triggers`). It takes the side
        a scheduled trigger on the comparison alone takes, at the instants it
        takes it, so a rooted ``c > 5 && X > 1`` turns where ``c > 5`` fires;
        its own crossings are its slot's, and no longer the event's."""
        rooted = self._rooted_slots
        trig = sorted(k for k in self._trigger_slots if k not in rooted)
        if not trig:
            return trig, self._switch_to_events
        line_of = dict(self._switch_to_events)
        for i, k in enumerate(trig):
            line_of[self.slots[k].switch] = (self._n_events + i,)
        return trig, line_of

    def _moving_clocks(self, live, t_start: float, y: list[float]) -> list[tuple[int, float]]:
        """Each counter clock that moves from the run's start ``y``, with its
        rate there: ``(species, r_i)``."""
        rates = self.schedule.clock_rates(live, t_start, y) if self.schedule.clocks else {}
        return [(i, r) for i, r in rates.items() if r != 0.0]

    def _state_at(
        self, t_start: float, y: list[float], moving: list[tuple[int, float]]
    ) -> Callable[[float], list[float]]:
        """The state a scheduled slot's probe reads at ``t``: the run's start
        ``y``, with each counter clock of ``moving`` where it stands at ``t``
        (:func:`_clock_at`)."""
        if not moving:
            return lambda t: y

        def at(t: float) -> list[float]:
            z = list(y)
            for i, r in moving:
                z[i] = _clock_at(y[i], r, t, t_start)
            return z

        return at

    def _refresh_schedule(self) -> None:
        """Work the schedule out again where a derived parameter has been set
        on the model given, or derived again, since it was (issue #188): its
        dT/dp trees chain through the derived parameters that follow their
        expressions, and none through one a ``set_param`` has pinned, as the
        sensitivity code does (issue #708)."""
        now = _attachment(self.source._core)
        if now != self._schedule_for:
            self.schedule = _schedule_of(self.source, self.held.table)
            self._schedule_for = now
            (
                self._roots,
                self._dependents,
                self._refusals,
                self._flow_scales,
                self._rooted_slots,
                self._root_gp_for,
                self._event_roots,
                self._event_meta,
                self._switch_to_events,
                self._has_scheduled_events,
                self._any_event_moves_schedule,
                self._event_root_gp_for,
            ) = _build_roots(self.source._core, self.held, self.schedule, self._slots_of)
            self._has_roots = bool(self._roots or self._dependents)
            self._plan_reads = _plan_reads(self.source._core, self.held.table, self.schedule)
            self._plans.clear()

    def _roots_for_columns(self, columns: Sequence[str]):
        """Clone ``self._roots`` with per-column ``gp`` partials populated for
        ``columns`` (zero SymPy; cached per ``(surface, param)``)."""
        from ._bngsim_core import HeldParamPartial, HeldRoot

        out = []
        for idx, base in enumerate(self._roots):
            r = HeldRoot()
            r.residual_expr = base.residual_expr
            r.gt_expr = base.gt_expr
            r.gx = list(base.gx)
            r.surface_kind = base.surface_kind
            r.knots = list(base.knots)
            r.slots = list(base.slots)
            r.reads_slots = list(base.reads_slots)
            r.reads_state = base.reads_state
            r.has_jump = base.has_jump
            r.reads_functions = base.reads_functions
            r.grad_complete = base.grad_complete
            gp_list = []
            gp_ok = True
            for col_idx, pname in enumerate(columns):
                expr_str, col_ok, uses_fn = self._root_gp_for(idx, pname)
                if not col_ok:
                    gp_ok = False
                    break
                if expr_str is not None:
                    gp_list.append(HeldParamPartial(col_idx, expr_str))
                    if uses_fn:
                        r.reads_functions = True
            r.gp = gp_list if gp_ok else []
            r.gp_complete = gp_ok
            out.append(r)
        return out

    def _event_roots_for_columns(self, columns: Sequence[str]):
        """Clone ``self._event_roots`` with per-column ``gp`` partials populated
        for ``columns`` (zero SymPy; cached per ``(event_root, param)``)."""
        from ._bngsim_core import HeldEventRoot, HeldParamPartial

        out = []
        for idx, base in enumerate(self._event_roots):
            er = HeldEventRoot()
            er.event_idx = base.event_idx
            er.residual_expr = base.residual_expr
            er.gt_expr = base.gt_expr
            er.gx = list(base.gx)
            er.has_residual = base.has_residual
            er.reads_state = base.reads_state
            er.reads_functions = base.reads_functions
            er.grad_complete = base.grad_complete
            er.is_equality = base.is_equality
            if not base.has_residual or self._event_root_gp_for is None:
                er.gp = []
                er.gp_complete = False
                out.append(er)
                continue
            gp_list = []
            gp_ok = True
            for col_idx, pname in enumerate(columns):
                expr_str, col_ok, uses_fn = self._event_root_gp_for(idx, pname)
                if not col_ok:
                    gp_ok = False
                    break
                if expr_str is not None:
                    gp_list.append(HeldParamPartial(col_idx, expr_str))
                    if uses_fn:
                        er.reads_functions = True
            er.gp = gp_list if gp_ok else []
            er.gp_complete = gp_ok
            out.append(er)
        return out

    def _refuse_start_crossings(self, live, y, t_start, columns, n_ic, start, probe) -> None:
        """Refuse each column that moves a scheduled trigger's crossing at the
        run's start itself, where the trigger turns there (`time > tau`,
        `time >= tau`, tau = t_start). Moved later, the event fires later;
        moved earlier, the trigger starts on the far side of its threshold,
        where the event fires at the start or not at all, as the trigger's
        initial value says. The time it fires has no derivative there."""
        ev_probes = self.held.event_probes
        wanted = frozenset(
            sid
            for sid, eis in self._switch_to_events.items()
            if any(self._event_meta[ei].is_scheduled for ei in eis)
        )
        if not wanted:
            return
        before = math.nextafter(t_start, -math.inf)
        ev = self.schedule.evaluate(
            live,
            before,
            t_start,
            t_ref=t_start,
            state=y,
            sens_params=columns,
            include_non_rhs=True,
            include_triggers=True,
            include_touches=True,
            switch_ids=wanted,
        )
        names = [*columns, *(f"initial value {i}" for i in range(n_ic))]
        refused: dict[str, set[str]] = {}
        for c in ev.crossings:
            if c.where != "event trigger" or float(c.time) != t_start:
                continue
            tau = _crossing_tau(c, columns, n_ic, start)
            moving = [names[j] for j, v in enumerate(tau) if v != 0.0]
            if not moving:
                continue
            for ei in self._switch_to_events.get(c.switch_id, ()):
                p_idx = ev_probes[ei] if ei < len(ev_probes) else -1
                if not self._event_meta[ei].is_scheduled or p_idx < 0:
                    continue
                seen = {
                    probe(t, p_idx) > 0.5
                    for t in (before, t_start, math.nextafter(t_start, math.inf))
                }
                if len(seen) > 1:
                    refused.setdefault(self._event_label(ei), set()).update(moving)
        if refused:
            from ._exceptions import SensitivityRefusedForParametersError

            params = sorted({p for ps in refused.values() for p in ps})
            events = ", ".join(f"'{e}'" for e in sorted(refused))
            raise SensitivityRefusedForParametersError(
                f"Forward sensitivity is refused for {', '.join(params)}: the trigger of event "
                f"{events} crosses its threshold at the run's start, t={t_start!r}, and "
                f"{'these parameters move' if len(params) > 1 else 'this parameter moves'} "
                "that crossing. Moved later, the event fires later; moved earlier, the "
                "trigger starts past its threshold, where the event fires at the start or "
                "not at all. The time it fires has no derivative there. Start the run "
                "before or after the crossing, or drop these parameters.",
                code="sens.refused_for_parameters",
                details={"parameters": params, "t": t_start},
            )

    def _evaluate(self, live, y, t_from, t_to, t_ref, columns, switch_ids=None):
        """The crossings on ``(t_from, t_to]`` from the state ``y`` at ``t_ref``,
        with their derivatives in ``columns``."""
        return self.schedule.evaluate(
            live,
            t_from,
            t_to,
            t_ref=t_ref,
            state=y,
            sens_params=columns,
            include_non_rhs=True,
            include_triggers=bool(self._n_events),
            include_touches=True,
            switch_ids=switch_ids,
        )

    def _crossings_at_start(self, live, y, t_start, columns) -> list:
        """The crossings on the start itself, which a plan does not list."""
        before = math.nextafter(t_start, -math.inf)
        ev = self._evaluate(live, y, before, t_start, t_start, columns)
        return [c for c in ev.crossings if float(c.time) == t_start]

    def _start_taus(self, live, y, t_start, columns, n_ic, start) -> dict[int, list[float]]:
        """The τ of each slot's crossing on the start itself, for an event that
        reads the slot and so fires just past it."""
        found: dict[int, list[tuple[float, ...]]] = {}
        for c in self._crossings_at_start(live, y, t_start, columns):
            for k in self._slots_of.get(c.switch_id, ()):
                found.setdefault(k, []).append(_crossing_tau(c, columns, n_ic, start))
        return {k: _tau(rates) for k, rates in found.items()}

    def _replan_start_tau(
        self, live, y, t_start, ei, columns, n_ic, start, *, from_replan=False
    ) -> list[float]:
        """The τ of a fire just after a replan's start, of scheduled event
        ``ei`` whose crossing is the start itself, where an event that fired
        there moved the schedule: its crossing's τ, NaN in each column that
        moves another crossing there apart from it (the fire comes after
        them, and such a column swaps them), which the run refuses."""
        own_ids = frozenset(sid for sid, eis in self._switch_to_events.items() if ei in eis)
        if not own_ids:
            return []
        own: list[tuple[float, ...]] = []
        others: list[tuple[float, ...]] = []
        met: list[tuple[float, ...]] = []
        for c in self._crossings_at_start(live, y, t_start, columns):
            rate = _crossing_tau(c, columns, n_ic, start)
            met.append(rate)
            if c.switch_id in own_ids:
                own.append(rate)
            elif not from_replan or c.switch_id in self._switch_to_events:
                # On an in-run replan (`from_replan=True`), the loop's `last_flips`
                # holds the switch flips at `t_start`, so only other event
                # triggers force a NaN tie here while switches are checked for
                # commutation at run time (issue #2376). On a carried leg
                # starting a fresh run, `last_flips` is empty so switches
                # at `t_start` must stay in `others`.
                others.append(rate)
        n_cols = len(columns) + n_ic
        if not own:
            # It turned with no crossing of its own, as `max(0, time - P) > 0`
            # does at P: with the switches that cross there.
            return _tau(met) if met else [math.nan] * n_cols
        full = list(_tau(own)) or [0.0] * n_cols
        for j in range(n_cols):
            if any(not _same(o[j], full[j]) for o in others):
                full[j] = math.nan
        return full if any(v != 0.0 for v in full) else []

    def _standing_at(self, t_start: float) -> frozenset[int]:
        """The events whose triggers the run this one goes on from left true
        (``event_carry``), as a replan's are after their batch
        (:meth:`_standing_after`): where that run ended just past a crossing,
        this one starts from a clock that can stand a rounding short of it.
        None where this run does not go on from one."""
        carry = self.model._core.event_carry()
        if carry is None or float(carry[0]) != t_start:
            return frozenset()
        return frozenset(i for i, v in enumerate(carry[1]) if v and i < self._n_events)

    def _standing_after(self, fired_events: Sequence[int]) -> frozenset[int]:
        """The events of ``fired_events`` whose triggers stand true after
        their batch: those whose trigger switches no event of the batch
        moves (an event that sets the clock a trigger reads back moves it)."""
        moves = self.schedule.event_moves
        moved = {sid for f in fired_events if 0 <= f < len(moves) for sid in moves[f].switches}
        lines = self._switch_to_events
        return frozenset(
            f
            for f in fired_events
            if 0 <= f < self._n_events and not any(f in lines.get(sid, ()) for sid in moved)
        )

    def _may_replan_at(self, event_changes) -> Callable[[float], bool]:
        """Whether a batch at an instant of ``event_changes`` (the plan's
        event stops, by time) may move the schedule, so that the run works
        its plan out again there (issue #2386): where a stop there is an
        event's that moves it; where an event may fire there and one the
        engine roots moves it, as it can fire in that batch's cascade; and
        anywhere where a delayed event moves it, or where one the engine
        roots does and any event is delayed, as a delayed assignment is
        applied at a time the plan does not list."""
        meta = self._event_meta
        movers = frozenset(ei for ei in range(self._n_events) if meta[ei].moves_schedule)
        if not movers:
            return lambda t: False
        if self._delayed is None:
            events = self.source._core.events_as_written()
            self._delayed = frozenset(
                i for i, e in enumerate(events) if e.get("delay") or e.get("delay_expr")
            )
        rooted = any(not meta[ei].is_scheduled for ei in movers)
        if movers & self._delayed or (rooted and self._delayed):
            return lambda t: True
        at = {
            t
            for t, stops in event_changes.items()
            if any(
                st.event_idx in movers
                or (rooted and (st.fires_after or st.touch or st.reads_state))
                for st in stops
            )
        }
        return at.__contains__

    def _event_label(self, ei: int) -> str:
        if self._event_ids is None:
            from ._switch_table import ModelText

            self._event_ids = [ev.id for ev in ModelText.of(self.source._core).events]
        ids = self._event_ids
        return (ids[ei] if ei < len(ids) else "") or f"event {ei}"

    def _after_end_events(
        self, live, y, t_start, t_end, ev_indices, line_of=None
    ) -> dict[int, float]:
        """For each scheduled event in ``ev_indices``, its next trigger crossing
        after ``t_end``, or a time after ``t_end`` with none in between. With
        ``line_of``, each index is a line of :meth:`_trigger_lines`."""
        if not ev_indices:
            return {}
        if line_of is None:
            line_of = self._switch_to_events
        ev_set = frozenset(ev_indices)
        wanted = frozenset(sid for sid, eis in line_of.items() if not ev_set.isdisjoint(eis))
        if not wanted:
            far = t_end + max(t_end - t_start, 1.0)
            return {ei: far for ei in ev_indices}
        span = max(t_end - t_start, 1.0)

        def evaluate(far: float, switch_ids: frozenset[int] | None):
            return self.schedule.evaluate(
                live,
                t_end,
                far,
                t_ref=t_start,
                state=y,
                include_non_rhs=True,
                include_triggers=True,
                include_touches=True,
                switch_ids=switch_ids,
            )

        while True:
            far = t_end + span
            if not math.isfinite(far) or not far > t_end:
                far = math.nextafter(t_end, math.inf)
            ev = evaluate(far, wanted)
            over = {ob.switch_id for ob in ev.over_budget} & wanted
            if not over:
                break
            if far == math.nextafter(t_end, math.inf):
                self._refuse_over_budget(evaluate(far, None), t_end, far)
            span /= 2
        nxt: dict[int, float] = {}
        for c in ev.crossings:
            if c.where != "event trigger":
                continue
            for ei in line_of.get(c.switch_id, ()):
                if ei in ev_set and ei not in nxt and c.time > t_end:
                    nxt[ei] = float(c.time)
        return {ei: nxt.get(ei, far) for ei in ev_indices}

    def _reschedule(
        self,
        t_now: float,
        t_end: float,
        state: Sequence[float],
        sens_flat: Sequence[float],
        fired_events: Sequence[int],
        with_future: bool,
        check: Callable[[], None],
        columns: Sequence[str],
        n_ic: int,
        keep: _held_replan.KeptPlan | None = None,
    ):
        """Re-evaluate the crossing schedule on ``(t_now, t_end]`` after events
        in ``fired_events`` moved clocks, switches, or smooth pulses (#2056).
        ``keep``: the run's plan, kept from its last replan (issue #2409)."""
        from ._bngsim_core import HeldFlip, HeldRescheduleResult

        res = HeldRescheduleResult()
        y = [float(v) for v in state]
        moved_slots = sorted(
            {
                k
                for ei in fired_events
                if 0 <= ei < len(self._event_meta)
                for k in self._event_meta[ei].moved_slots
            }
        )
        unwritten = self._unwritten_by(fired_events)
        if not with_future:
            # G7 step 4: only the moved slots' sides just after t_now, and
            # what a row at t_now reads of them.
            row_reads: dict[int, float] = {}
            first = self._first_values(t_now, t_end, y, check, moved_slots, row_reads, unwritten)
            res.immediate_flips = [
                HeldFlip(k, float(v), bool(self._in_rhs[k])) for k, v in first.items()
            ]
            res.row_flips = [
                HeldFlip(k, float(v), bool(self._in_rhs[k])) for k, v in row_reads.items()
            ]
            return res
        n_sp = len(y)
        n_cols = len(columns) + n_ic
        start_clocks: dict[int, tuple[float, ...]] = {}
        if sens_flat and n_cols > 0 and n_sp > 0:
            for ci in self.schedule.clocks:
                if 0 <= ci < n_sp:
                    start_clocks[ci] = tuple(
                        float(sens_flat[j * n_sp + ci]) for j in range(n_cols)
                    )
        how: dict[str, Any] = {
            "at_run_start": False,
            "from_replan": True,
            "held_now": self._trigger_values() if self._trigger_slots else None,
            "unwritten": unwritten,
            "standing": self._standing_after(fired_events),
        }
        # A run keeps its plan between fires and works out again only what
        # they change (issue #2409).
        focus = None
        if keep is not None:
            how["moving"] = moving = self._moving_clocks(self.held._live, t_now, y)
            focus = keep.focus(
                self, t_now, t_end, y, fired_events, columns, n_ic, moving, how["standing"]
            )
        plan_new = self._work_out(
            t_now, t_end, y, check, columns, n_ic, start_clocks, focus=focus, **how
        )
        self._replanned(
            res, plan_new, moved_slots, focus.result if focus is not None else plan_new.instants
        )
        if focus is not None and not focus.full and keep is not None and keep.checking:
            # BNGSIM_HELD_CHECK_REPLANS: the plan the whole rest of the run
            # worked out again gives, field by field.
            want = HeldRescheduleResult()
            full = _WORK_OUT(self, t_now, t_end, y, check, columns, n_ic, start_clocks, **how)
            self._replanned(want, full, moved_slots, full.instants)
            _held_replan.compare(t_now, res, want)
            # And what the run keeps of its plan, as that full replan keeps it.
            fresh = _held_replan.KeptPlan()
            again = fresh.capture(self, t_now, t_end, columns, n_ic)
            _WORK_OUT(
                self, t_now, t_end, y, check, columns, n_ic, start_clocks, focus=again, **how
            )
            _held_replan.compare_kept(t_now, keep, fresh)
            keep.checked += 1
        return res

    def _replanned(self, res, plan_new, moved_slots, instants) -> None:
        """``res``, the run's replan, from ``plan_new`` and its instants: the
        moved slots' sides at the start, what a row there reads of them, and
        what follows."""
        from ._bngsim_core import HeldFlip

        branches = plan_new.branches
        if branches:
            res.immediate_flips = [
                HeldFlip(k, float(branches[k]), bool(self._in_rhs[k]))
                for k in moved_slots
                if 0 <= k < len(branches)
            ]
            moved = set(moved_slots)
            res.row_flips = [fl for fl in plan_new.start_row_flips if fl.slot in moved]
        res.instants = list(instants)
        res.stops = list(plan_new.stops)

    def _value_on(self, k, a, b, crossing, j, values, touches, own, probe, at, past=None) -> float:
        """Slot ``k``'s value on ``(a, b)``, the ``j``-th piece of its run: the
        side that holds just after ``a`` (contract G7 step 2), read off the
        slot's probe inside the piece, never on a crossing nor on the run's end.
        ``own`` holds the times that are the slot's own switch's crossings.

        It is read at the two points of ``_READ_AT``, not at the piece's middle
        or its end: MODEL1708310001's `0 < r - floor(r)` is false at each whole
        r and nowhere else, the schedule places no crossing for it, and a run
        over (0, 10] read at 10 or at 5 held it false throughout.

        ``past``, given on a model with a counter clock for the run's last
        piece where it starts on a crossing, says where the piece ends past
        the run's end, where the piece is narrower than the probes can read a
        side in. The probe reads the clock rounded once more than the
        schedule's crossing time is, so its reads of such a piece can sit on
        either side of the crossing (ATG_model_v14's table on a counter clock
        from 30 + 3 ulps, crossing 40 a few ulps before t = 10), or both on the
        side before it (from 30 + 1 ulp, where both read 40). The slot holds
        one value until its next crossing after the end, and is read over that
        span instead. A narrow piece elsewhere, as from an event's fire on the
        crossing to that crossing worked out again from the clock just after it,
        is one with no double inside where the two reads differ."""
        if past is not None:
            far = past()
            if far is not None:
                return self._value_on(k, a, far, True, j, values, touches, own, probe, at)
        inside = [a + (b - a) * f for f in _READ_AT]
        inside = [t for t in inside if a < t < b]
        if inside:
            got = [probe(t, k) for t in inside]
            if _same(got[0], got[-1]):
                return got[0]
            if not _within_clock_rounding(at(inside[0]), at(inside[-1])):
                sw = self.held.table[self.slots[k].switch]
                raise _refuse(
                    "held.not_supported",
                    f"switches='held' cannot place every crossing of switch {sw.id} "
                    f"({sw.construct} in {sw.where} {sw.owner!r}): it is {got[0]!r} at "
                    f"t = {inside[0]!r} and {got[-1]!r} at t = {inside[-1]!r}, with no crossing "
                    f"between them in the schedule. Leave switches out.",
                    switch=sw.id,
                    owner=sw.owner,
                )
        if not crossing:
            # No double inside (a, b], and b is the run's end, not one of the
            # slot's crossings: the slot holds its value there.
            return probe(b, k)
        # No double between two instants a double apart (contract D2 (a)).
        if j == 0:
            # The run's start and the slot's first crossing: the start is all
            # there is of the piece, and the slot is read there.
            return probe(a, k)
        if a in own:
            if touches.get(a, False):
                return values[j - 1]
            if self._two_state[k]:
                return 1.0 - values[j - 1] if values[j - 1] in (0.0, 1.0) else values[j - 1]
        elif self._two_state[k]:
            # A switch its expression holds crosses here, and where that turns
            # this one is a crossing of its own too: it keeps its side.
            return values[j - 1]
        sw = self.held.table[self.slots[k].switch]
        why = (
            "the switch takes more than two values"
            if a in own
            else f"a switch its expression holds crosses at t = {a!r}, which need not change it"
        )
        raise _refuse(
            "held.not_supported",
            f"switches='held' cannot tell the value switch {sw.id} ({sw.construct} in "
            f"{sw.where} {sw.owner!r}) takes between its crossings at t = {a!r} and "
            f"t = {b!r}: they are a double apart, and {why}.",
            switch=sw.id,
        )

    def _holds_on(self, ei, inside, p_idx, probe, at, clocks) -> bool:
        """Whether line ``ei``'s trigger holds between two of its crossings, read at the
        points ``inside`` as :meth:`_value_on` reads a slot: they disagree where the
        schedule missed a crossing, and the event would fire at the wrong time. Points a
        counter clock's rounding apart can sit on either side of the crossing just taken."""
        first, last = (probe(t, p_idx) > 0.5 for t in (inside[0], inside[-1]))
        if first == last or (clocks and _within_clock_rounding(at(inside[0]), at(inside[-1]))):
            return first
        whose = (
            f"event {self._event_label(ei)!r}'s trigger"
            if ei < self._n_events
            else "an event trigger a rate law reads"
        )
        raise _refuse(
            "held.not_supported",
            f"switches='held' cannot place every crossing of {whose}: it is "
            f"{'true' if first else 'false'} at t = {inside[0]!r} and "
            f"{'true' if last else 'false'} at t = {inside[-1]!r}, with no crossing between them "
            f"in the schedule. Leave switches out.",
        )

    def _next_after_end(self, live, y, t_start, t_end, times) -> list[float]:
        """For each slot with a crossing on the run's end, its next crossing
        after it (or a time after it with none in between): the side after the
        end is the row's there (contract D1 (a))."""
        n = len(times)
        out = [t_end] * n
        on_end = [k for k in range(n) if times[k] and times[k][-1] == t_end]
        for k, t in self._after_end(live, y, t_start, t_end, on_end).items():
            out[k] = t
        return out

    def _after_end(self, live, y, t_start, t_end, slots) -> dict[int, float]:
        """For each slot of ``slots``, its next crossing after the run's end,
        or a time after the end with none in between."""
        if not slots:
            return {}
        ends = frozenset(slots)
        wanted = frozenset(
            sid for sid, slots in self._slots_of.items() if not ends.isdisjoint(slots)
        )
        # Looked for over a span as long as the run's, halved while a slot's
        # switch crosses past the schedule's budget there: any time after the
        # end and before the next crossing reads the side after the end.
        # Only those slots' switches are evaluated.
        span = t_end - t_start

        def evaluate(far: float, switch_ids: frozenset[int] | None):
            return self.schedule.evaluate(
                live,
                t_end,
                far,
                t_ref=t_start,
                state=y,
                include_non_rhs=True,
                include_triggers=False,
                include_touches=True,
                switch_ids=switch_ids,
            )

        while True:
            far = t_end + span
            if not math.isfinite(far) or not far > t_end:
                far = math.nextafter(t_end, math.inf)
            ev = evaluate(far, wanted)
            over = {ob.switch_id for ob in ev.over_budget} & wanted
            if not over:
                break
            if far == math.nextafter(t_end, math.inf):
                # Refused by the first switch over the budget there, of all.
                self._refuse_over_budget(evaluate(far, None), t_end, far)
            span /= 2
        nxt: dict[int, float] = {}
        for c in ev.crossings:
            for k in self._slots_of.get(c.switch_id, ()):
                if k not in nxt and c.time > t_end:
                    nxt[k] = float(c.time)
        return {k: nxt.get(k, far) for k in slots}

    def _refuse_over_budget(self, ev, t_start: float, t_end: float) -> None:
        if not ev.over_budget:
            return
        ob = ev.over_budget[0]
        raise _refuse(
            "held.not_supported",
            f"switches='held' would stop at about {ob.estimated_count} crossings of switch "
            f"{ob.switch_id} (in {ob.owner!r}) over ({t_start!r}, {t_end!r}], past the "
            f"run's budget of stops. Run a shorter span, or leave switches out.",
            switch=ob.switch_id,
            owner=ob.owner,
        )

    # ── Keeping the model given and the held copy in step ─────────────────────

    def sync_in(self) -> None:
        """Carry what was set on the model given since the last run into the
        held copy: its parameters (:meth:`_carry_params`), and where it stands
        (its state, its clock, the initial conditions a
        ``save_concentrations`` set, and the flags and dx/dθ seeds that go
        with them)."""
        src, dst = self.source._core, self.model._core
        self._carry_params()
        dst.copy_run_state_from(src)
        self.model._last_run_end = self.source._last_run_end
        self.model._last_run_reached = self.source._last_run_reached
        self.model._conc_set = _copied(self.source._conc_set)
        self.model._baseline_conc_set = _copied(self.source._baseline_conc_set)
        # Where the event stream of a model that draws goes on from (issue
        # #2351): unset by the model given's reset(), so the copy starts it again.
        self.model._event_seed_next = self.source._event_seed_next

    def _carry_params(self) -> None:
        """The model given's parameter values, and which of its derived
        parameters follow their expressions, on the held copy and on the
        model its probes read.

        A derived parameter written a value other than its expression's is
        pinned: it no longer follows its expression, until written back to
        it. A write decides by the expression's value at the time, and the
        model given decided each of its pins at a time of its own, so a write
        here can decide one otherwise: ``kd = 2*k1`` pinned at 5 there, then
        ``k1`` moved to 2.5, stays pinned there, but written 5 here once
        ``k1`` is, it would follow ``k1``, and its column for ``k1`` would
        read a chain rule the model given's does not. So each pin is copied,
        not decided by a write: after the writes, over any pin a write of the
        value its expression also gives decided, and so that a parameter made
        to follow its expression again is derived from the values carried,
        with what that moves (a compartment's size moves its storage). A
        derived parameter that follows its expression on the model given is
        never written: it follows it on both models too.

        On the held copy such a parameter's expression can read a branch
        slot, where it holds a switch on parameters alone (``kd = if(on >
        0.5, 3*k, k)``), and the slot's side reads the parameters being
        written. So the slots are set to the sides the model given takes,
        which derives it again, and what still differs is written again,
        until both models hold what the model given holds or a pass changes
        nothing.

        The three models hold one list of parameters in one order (the held
        copy's slots after it), so each is read whole and compared by
        position, and only the parameters that differ are written."""
        src = self.source._core
        values = src.get_param_values()
        n = len(values)
        at_nan = np.isnan(values)
        nan = at_nan if at_nan.any() else None
        written = self._written(src.param_is_expression)
        cores = (self.model._core, self.held._live)
        pinned = False
        before = None
        for _ in range(self._passes):
            self._fill_slots()
            now = [c.get_param_values()[:n] for c in cores]
            stale = np.zeros(n, dtype=bool)
            for v in now:
                differs = v != values
                if nan is not None:
                    differs &= ~(nan & np.isnan(v))
                stale |= differs
            stale &= self._carried
            if pinned and (
                not stale.any()
                or before is not None
                and all(
                    np.array_equal(v, bv, equal_nan=True)
                    for v, bv in zip(now, before, strict=True)
                )
            ):
                return
            write = written[stale[written]]
            for i in write:
                self.held.set_param(self._param_names[i], float(values[i]))
            if len(write) or not pinned:
                moved = [core._copy_param_pins_from(src) for core in cores]
                if not pinned and not stale.any() and not any(moved):
                    return
                pinned = True
            before = now

    def _written(self, flags: list[bool]) -> np.ndarray:
        """The positions of the parameters carried that a carry writes,
        those the model given's ``flags`` do not derive, in their order.
        Kept for the model given's ``flags``."""
        if self._writes is None or self._writes[0] != flags:
            derived = np.asarray(flags, dtype=bool)
            self._writes = (list(flags), np.flatnonzero(self._carried & ~derived))
        return self._writes[1]

    def _fill_slots(self) -> None:
        """Set every slot to the side today's comparison gives where the
        model given stands. A run sets its own at its start (the plan's
        branches); these are for the derived parameters that read a slot."""
        if self.slots:
            src = self.source._core
            self.held.fill(float(src.current_time), [float(v) for v in src.get_state()])

    def sync_out(self) -> None:
        """Leave the model given where the run left the held copy."""
        self.source._core.copy_run_state_from(self.model._core)
        self.source._last_run_end = self.model._last_run_end
        self.source._last_run_reached = self.model._last_run_reached
        self.source._conc_set = _copied(self.model._conc_set)
        self.source._baseline_conc_set = _copied(self.model._baseline_conc_set)
        self.source._event_seed_next = self.model._event_seed_next

    # ── The run ───────────────────────────────────────────────────────────────

    def run_core(self, sim, times, opts, *, columns: Sequence[str] = (), ic: Sequence[str] = ()):
        """``sim.run_held`` over ``times`` by this run's plan, in place of
        ``sim.run``. A sensitivity run names its parameter columns in
        ``columns`` and the species of its initial-value columns in ``ic``,
        in the run's order."""
        if opts.steady_state:
            raise _refuse(
                "held.not_supported",
                "switches='held' does not take steady_state=True yet. Leave switches out.",
            )
        self._refresh_schedule()
        columns, ic = list(columns), list(ic)
        start = (
            self._start_columns(columns, ic, bool(opts.carry_sensitivities))
            if columns or ic
            else {}
        )
        # The run's timeout= covers its plan too: the plan's time is spent
        # from the budget the loop is given, and a timeout either side names
        # the whole run's.
        limit = float(opts.timeout_seconds)
        began = time.monotonic()

        def check() -> None:
            spent = time.monotonic() - began
            if limit > 0.0 and spent > limit:
                raise _timed_out(limit, spent)

        state = self.model._core.get_state()
        # The plan, and a replan in the run, work out what a row on a crossing
        # reads only at the run's rows.
        self._rows = _Rows(times)
        try:
            plan = self.plan(
                float(times.t_start),
                float(times.t_end),
                state,
                check,
                columns=columns,
                n_ic=len(ic),
                start=start,
                carried=bool(opts.carry_sensitivities),
            )
            check()
        except BaseException:
            self._rows = None
            raise
        planned = time.monotonic() - began
        if limit > 0.0:
            opts.timeout_seconds = limit - planned
        reschedule_cb = None
        if self._any_event_moves_schedule:
            n_ic_len = len(ic)
            # The run's plan, kept between the fires that move it (#2409).
            keep = _held_replan.KeptPlan() if _held_replan.KEEP else None

            def reschedule_cb(t_now, t_end, st, sens_flat, fired_events, with_future):
                return self._reschedule(
                    t_now,
                    t_end,
                    st,
                    sens_flat,
                    fired_events,
                    with_future,
                    check,
                    columns,
                    n_ic_len,
                    keep=keep,
                )

        try:
            result = sim.run_held(times, opts, plan, reschedule_cb)
        except SimulationTimeout as e:
            raise _timed_out(limit, planned + e.elapsed) from e
        except SimulationError as e:
            if e.code == "held.slide":
                raise NotSupportedError(
                    self._named(str(e), list(plan.branches)),
                    code="held.slide",
                    details=e.details,
                    remedies=e.remedies,
                ) from e
            if e.code not in ("solver.branch_not_finite", "solver.branch_not_unique"):
                raise
            raise SimulationError(
                self._named(str(e), list(plan.branches)),
                code=e.code,
                details=e.details,
                remedies=e.remedies,
            ) from e
        finally:
            opts.timeout_seconds = limit
            self._rows = None
        if self.schedule.clocks or self._trigger_slots:
            self._note_leg_end()
        return result

    def _start_columns(
        self, columns: list[str], ic: list[str], carry: bool
    ) -> dict[int, tuple[float, ...]]:
        """Each counter clock's row of the columns where the run starts, by
        species, as the run seeds them (``CvodeSimulator::run``'s seeding,
        which the held run shares): with ``carry_sensitivities=True`` the
        parameter columns from the last run's dx/dθ, and otherwise from the
        seeds of the parameters a clock's initial value reads
        (:meth:`Model._ic_sensitivity_triples`, which the run was seeded
        from), summed in their order; and 1 in a clock's own initial-value
        column. A clock's crossing moves with where the clock starts (contract
        D7), so its τ reads these.

        The plan hands them to the run (``HeldPlan.start_rows``), which checks
        them against the columns it seeds before it takes a step. On a model
        where no switch reads a clock no crossing moves with one, and there
        are none: working out the seeds again would cost every run."""
        clocks = list(self.schedule.clocks) if self._reads_a_clock else []
        if not clocks:
            return {}
        n_p = len(columns)
        rows = {i: [0.0] * (n_p + len(ic)) for i in clocks}
        if n_p and carry:
            core = self.model._core
            if list(core.pending_sensitivity_seed_param_names) == columns:
                seed = np.asarray(core.pending_sensitivity_seed(), dtype=float)
                for i, row in rows.items():
                    row[:n_p] = [float(v) for v in seed[i]]
        elif n_p:
            triples, injected = self.source._ic_sensitivity_triples()
            if injected:
                names = self._param_names
                for sp, pidx, coeff in triples:
                    seeded = rows.get(sp)
                    if seeded is None or not 0 <= pidx < len(names):
                        continue
                    for j, p in enumerate(columns):
                        if p == names[pidx]:
                            seeded[j] += coeff
        species = list(self.model._core.species_names)
        for k, name in enumerate(ic):
            own = rows.get(species.index(name)) if name in species else None
            if own is not None:
                own[n_p + k] = 1.0
        return {i: tuple(row) for i, row in rows.items()}

    def _named(self, message: str, start: Sequence[float]) -> str:
        """``message`` with each branch slot named by its switch, and the
        branches the run starts on (``start``) listed where it names them."""

        def switch(k: int) -> str:
            s = self.held.table[self.slots[k].switch]
            return f"switch {s.id}, {s.construct} in {s.where} {s.owner!r},"

        def name(m: re.Match) -> str:
            k = int(m.group(1))
            return switch(k) if 0 <= k < len(self.slots) else m.group(0)

        out = re.sub(r"branch slot (\d+)", name, message)
        if start:
            listed = ", ".join(f"{switch(k)} = {v:.17g}" for k, v in enumerate(start[:_NAMED]))
            if len(start) > _NAMED:
                listed += f", and {len(start) - _NAMED} more"
            out = out.replace("the run starts on", f"the run starts on ({listed})", 1)
        return out


#: The plan worked out in full, which ``BNGSIM_HELD_CHECK_REPLANS`` checks a
#: kept plan's replan against: the method itself, past any wrapper on it.
_WORK_OUT = HeldEngine._work_out


def _slots_crossed(table, slots, core) -> dict[int, tuple[int, ...]]:
    """By switch, the slots its crossings can change: its own, each slot
    whose switch's expression holds it, and each slot whose switch's
    expression reads the function or derived parameter that holds it, those
    it reads followed. A truth read off an ``if`` (SBML's nested
    ``piecewise``), or off a function that holds one (``if(g(), k1, 0)``
    with ``g() = if(time() > c, 1, 0)``), holds its value until a switch
    inside it crosses, where nothing of its own crosses: the schedule places
    no crossing of its own for it. ``core`` is the model the table was read
    off."""
    from ._expr_tree import Call, Sym
    from ._switch_table import ModelText, _Model

    model = _Model(ModelText.of(core))

    def bodies_read(tree) -> set[str]:
        """The functions and derived parameters ``tree`` reads, those they
        read followed."""
        seen: set[str] = set()
        todo = [n.name for n in _walk_once(tree) if isinstance(n, (Sym, Call))]
        while todo:
            name = todo.pop()
            if name in seen or not model.has_body(name):
                continue
            seen.add(name)
            todo.extend(model.names_in_body(name))
        return seen

    out: dict[int, list[int]] = {}
    for k, slot in enumerate(slots):
        outer = table[slot.switch]
        depth = len(outer.path)
        read = bodies_read(outer.node)
        for s in table:
            if (
                s.id == outer.id
                or (
                    s.where == outer.where
                    and s.owner == outer.owner
                    and len(s.path) > depth
                    and s.path[:depth] == outer.path
                )
                or s.owner in read
            ):
                out.setdefault(s.id, []).append(k)
    return {sid: tuple(ks) for sid, ks in out.items()}


def _schedule_of(model: Model, table):
    """The crossing schedule of ``model``, whose switch table is ``table``.
    Unbracketable time/clock switches (``form == 'root_on_t'``) are routed to
    the rootfinder by :func:`_build_roots` (contract D11 (a))."""
    from ._crossing_schedule import crossing_schedule

    return crossing_schedule(model, table=table)


def _fires_anywhere(metas, events) -> bool:
    """Whether an event may fire at any crossing: one with a delay, or one the
    run locates, whose trigger may read the switch that crosses."""
    return any(not meta.is_scheduled for meta in metas) or any(
        e["delay"] != 0.0 or e["delay_expr"] for e in events
    )


def _build_roots(core, held, schedule, slots_of):
    """Build the rooted surfaces, dependent slots, D8 refusals, and per-species
    additive flow-scale expressions for a held run (issue #2055, zero SymPy).

    Returns ``(roots, dependents, refusals, flow_scales, rooted_slots, root_gp_for)``."""
    from ._bngsim_core import (
        HeldDependent,
        HeldEventMeta,
        HeldEventRoot,
        HeldHolds,
        HeldPartial,
        HeldRefusal,
        HeldRoot,
        HeldRootSlot,
        HeldSurfaceKind,
    )
    from ._crossing_schedule import (
        _ONE,
        _ZERO,
        _add,
        _contains_time,
        _div,
        _is_num,
        _mul,
        _normalize_node,
        _num,
        _sub,
        _subst,
        _try_diff,
    )
    from ._expr_tree import (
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
    from ._switch_table import _RATE_OF_PREFIX, ModelText

    table = held.table
    slots = held.slots

    # D8 refusal metadata on the held copy (needed for both rooted and
    # scheduled on_surface branches such as `log_surface`).
    refusals = []
    for ref in held.refusals:
        s = table[ref.switch]
        g_node = held.held_residuals.get(s.id, s.residual)
        hr = HeldRefusal()
        hr.switch_id = ref.switch
        hr.slot = ref.slot
        hr.side = ref.side
        hr.on_surface = ref.on_surface
        hr.holds = HeldHolds.Ge if ref.holds == ">=" else HeldHolds.Gt
        hr.residual_expr = to_exprtk(g_node)
        hr.owner = ref.owner
        hr.op_text = ref.text
        refusals.append(hr)

    time_root_ids = {sw.switch_id for sw in schedule.switches if sw.form == "root_on_t"}
    state_ids = {s.id for s in table if s.reads == "state"}
    primary_ids = state_ids | time_root_ids
    rooted_slots: set[int] = set()
    for sid in primary_ids:
        rooted_slots.update(slots_of.get(sid, ()))
    if not rooted_slots and not core.n_events:
        return (), (), tuple(refusals), (), frozenset(), None, (), (), {}, False, False, None

    held_core = held.model._core
    held_text = ModelText.of(held_core)
    param_names = [n for n, _ in held_text.parameters]
    param_set = frozenset(param_names)
    obs_names = frozenset(n for n, _ in held_text.observables)
    func_names = frozenset(n for n, _ in held_text.functions)
    symbols = param_set | obs_names | func_names
    src_text = ModelText.of(core)
    tables = {
        **{f"tfun_{t.name}": t for t in src_text.tables},
        **{t.name: t for t in src_text.tables},
        **{f"tfun_{t.name}": t for t in held_text.tables},
        **{t.name: t for t in held_text.tables},
    }

    held_func_bodies: dict[str, Node] = {}
    for name, body in held_text.functions:
        if body:
            held_func_bodies[name] = parse(body, symbols=symbols)
    held_derived_bodies: dict[str, Node] = {}
    for name, expr in held_text.parameters:
        if expr and name not in held_func_bodies:
            held_derived_bodies[name] = parse(expr, symbols=symbols)

    # Species metadata (amount_valued / compartment volume) for observables.
    data = core.codegen_data()
    src_param_names = [p["name"] for p in data["parameters"]]
    species_vol: list[Node | None] = []
    species_ode_vol: list[Node | None] = []
    for sp in data["species"]:
        v_idx = int(sp.get("volume_param_idx0", -1))
        vf = float(sp.get("volume_factor", 1.0))
        vol_node: Node | None = (
            Sym(src_param_names[v_idx]) if v_idx >= 0 else (_num(vf) if vf != 1.0 else None)
        )
        species_ode_vol.append(vol_node)
        if bool(sp.get("amount_valued", False)):
            species_vol.append(vol_node if vol_node is not None else _num(1.0))
        else:
            species_vol.append(None)

    obs_entries: dict[str, list[tuple[int, Node]]] = {}
    single_sp_obs: dict[int, tuple[str, Node]] = {}
    for name, entries in held_text.observables:
        weighted: list[tuple[int, Node]] = []
        for sp_i, mult in entries:
            w = _num(float(mult))
            vol = species_vol[sp_i] if sp_i < len(species_vol) else None
            if vol is not None:
                w = _mul(w, vol)
            weighted.append((sp_i, w))
        obs_entries[name] = weighted
        if len(weighted) == 1 and name not in param_set:
            sp_i, w = weighted[0]
            if sp_i not in single_sp_obs:
                single_sp_obs[sp_i] = (name, w)

    sp_by_name = {
        name: i
        for i, name in enumerate(held_text.species)
        if name not in param_set and name not in obs_names and name not in func_names
    }

    def _names_in(node: Node) -> set[str]:
        out: set[str] = set()
        for n in _walk_once(node):
            if isinstance(n, Sym) or (isinstance(n, Call) and not n.args):
                out.add(n.name)
        return out

    # Transitive name & time-dependency closure through held functions and
    # derived parameters (so e.g. `v := rateOf(X)` or `h() = tgamma(Xobs)` or
    # chained dependent functions `f3 -> f2 -> f1` are seen through calls).
    trans_names_cache: dict[str, set[str]] = {}
    trans_names_visiting: set[str] = set()
    trans_time_cache: dict[str, bool] = {}
    trans_time_visiting: set[str] = set()

    def _body_of(nm: str) -> Node | None:
        return held_func_bodies.get(nm) or held_derived_bodies.get(nm)

    def _trans_names_of_sym(nm: str) -> set[str]:
        if nm in trans_names_cache:
            return trans_names_cache[nm]
        if nm in trans_names_visiting:
            return set()
        trans_names_visiting.add(nm)
        out: set[str] = {nm}
        body = _body_of(nm)
        if body is not None:
            for sub in _names_in(body):
                out.update(_trans_names_of_sym(sub))
        trans_names_visiting.discard(nm)
        trans_names_cache[nm] = out
        return out

    def _all_names_in(node: Node) -> set[str]:
        out: set[str] = set()
        for nm in _names_in(node):
            out.update(_trans_names_of_sym(nm))
        return out

    def _trans_time_of_sym(nm: str) -> bool:
        if nm in trans_time_cache:
            return trans_time_cache[nm]
        if nm in trans_time_visiting:
            return False
        trans_time_visiting.add(nm)
        body = _body_of(nm)
        res = False
        if body is not None:
            res = _contains_time(body) or any(_trans_time_of_sym(sub) for sub in _names_in(body))
        trans_time_visiting.discard(nm)
        trans_time_cache[nm] = res
        return res

    def _contains_time_transitive(node: Node) -> bool:
        if _contains_time(node):
            return True
        return any(_trans_time_of_sym(nm) for nm in _names_in(node))

    def _diff_time(node: Node) -> Node | None:
        if not _contains_time(node):
            return _ZERO
        sentinel = "__bngsim_held_time__"
        while sentinel in symbols:
            sentinel += "_"
        d = _try_diff(_subst(node, {}, time_repl=Sym(sentinel)), sentinel)
        return None if d is None else _subst(d, {sentinel: Time()})

    # Memoized exact gradients (gx_map, gt_node, complete) of held functions.
    # If any state/time-bearing subexpression cannot be differentiated (e.g.
    # SBML rateOf(S) or tgamma(X)), `complete` is False and the caller leaves
    # gx/gt empty so C++ cleanly uses the directional-derivative fallback
    # instead of a corrupted partial gradient.
    func_grad_cache: dict[str, tuple[dict[int, Node], Node, bool]] = {}
    func_grad_visiting: set[str] = set()

    def _expr_grad(raw_node: Node) -> tuple[dict[int, Node], Node, bool]:
        node = _normalize_node(raw_node)
        gx: dict[int, Node] = {}
        gt_opt = _diff_time(node)
        if gt_opt is None:
            return {}, _ZERO, False
        gt: Node = gt_opt
        for nm in sorted(_names_in(node)):
            if nm in held_func_bodies:
                f_gx, f_gt, f_ok = _func_grad(nm)
                if not f_ok:
                    return {}, _ZERO, False
                if not f_gx and _is_num(f_gt, 0.0):
                    continue
                d_nm = _try_diff(node, nm)
                if d_nm is None:
                    return {}, _ZERO, False
                if _is_num(d_nm, 0.0):
                    continue
                for sp_i, f_dx in f_gx.items():
                    term = _mul(d_nm, f_dx)
                    if not _is_num(term, 0.0):
                        gx[sp_i] = _add(gx[sp_i], term) if sp_i in gx else term
                if not _is_num(f_gt, 0.0):
                    gt = _add(gt, _mul(d_nm, f_gt))
            elif nm in obs_entries:
                entries = obs_entries[nm]
                if not entries:
                    continue
                d_nm = _try_diff(node, nm)
                if d_nm is None:
                    return {}, _ZERO, False
                if _is_num(d_nm, 0.0):
                    continue
                for sp_i, w in entries:
                    term = _mul(d_nm, w)
                    if not _is_num(term, 0.0):
                        gx[sp_i] = _add(gx[sp_i], term) if sp_i in gx else term
            elif nm in sp_by_name:
                d_nm = _try_diff(node, nm)
                if d_nm is None:
                    return {}, _ZERO, False
                if _is_num(d_nm, 0.0):
                    continue
                sp_i = sp_by_name[nm]
                gx[sp_i] = _add(gx[sp_i], d_nm) if sp_i in gx else d_nm
            elif nm not in param_set and nm not in func_names:
                # External state symbol (e.g. SBML `rate_of__X`): no symbolic
                # partial derivative, so fall back to directional derivative.
                return {}, _ZERO, False
        gx = {sp_i: expr for sp_i, expr in gx.items() if not _is_num(expr, 0.0)}
        return gx, gt, True

    def _func_grad(fname: str) -> tuple[dict[int, Node], Node, bool]:
        if fname in func_grad_cache:
            return func_grad_cache[fname]
        if fname in func_grad_visiting:
            return {}, _ZERO, False
        func_grad_visiting.add(fname)
        try:
            res = _expr_grad(held_func_bodies[fname])
        finally:
            func_grad_visiting.discard(fname)
        func_grad_cache[fname] = res
        return res

    def _surface_meta(s, g_node: Node):
        c = s.construct
        if c == "compare":
            holds = {
                ">": HeldHolds.Gt,
                ">=": HeldHolds.Ge,
                "==": HeldHolds.Eq,
                "!=": HeldHolds.Ne,
            }[s.holds]
            return HeldSurfaceKind.Zero, holds, False, "", []
        if c == "equal":
            return HeldSurfaceKind.Zero, HeldHolds.Eq, False, "", []
        if c in ("not_equal", "truth"):
            return HeldSurfaceKind.Zero, HeldHolds.Ne, False, "", []
        if c in ("max", "min", "abs", "clamp", "inrange", "iclamp"):
            holds = HeldHolds.Ge if s.holds == ">=" else HeldHolds.Gt
            return HeldSurfaceKind.Zero, holds, False, "", []
        if c in ("sgn", "sign"):
            return HeldSurfaceKind.Zero, HeldHolds.Sgn, False, "", []
        if c == "floor":
            return HeldSurfaceKind.Floor, HeldHolds.Gt, False, "", []
        if c == "ceil":
            return HeldSurfaceKind.Ceil, HeldHolds.Gt, False, "", []
        if c in ("trunc", "frac", "mod"):
            return HeldSurfaceKind.Trunc, HeldHolds.Gt, False, "", []
        if c in ("round", "rint"):
            return HeldSurfaceKind.HalfIntegers, HeldHolds.Gt, (c == "rint"), "", []
        if c == "roundn":
            scale_expr = to_exprtk(g_node.right) if isinstance(g_node, Arith) else "1"
            return HeldSurfaceKind.HalfIntegers, HeldHolds.Gt, False, scale_expr, []
        if c == "table":
            if isinstance(s.node, TableFunction):
                knots = [float(x) for x in s.node.xs]
            else:
                knots = [float(x) for x in tables[s.node.name].xs]
            return HeldSurfaceKind.Knots, HeldHolds.Gt, False, "", knots
        return HeldSurfaceKind.Zero, HeldHolds.Gt, False, "", []

    def _dependent_probe(s, g_node: Node) -> Node:
        c = s.construct
        if s.id in held.held_probes:
            return held.held_probes[s.id]
        if c in ("compare", "max", "min", "abs", "clamp", "inrange", "iclamp"):
            return If(Compare(s.holds, g_node, _ZERO), _ONE, _ZERO)
        if c == "truth":
            return If(Compare("!=", g_node, _ZERO), _ONE, _ZERO)
        if c in ("floor", "ceil", "trunc", "round", "rint", "sgn", "sign"):
            return Func(c, (g_node,))
        if c == "frac":
            return Func("trunc", (g_node,))
        if c == "roundn":
            scale = g_node.right if isinstance(g_node, Arith) else _ONE
            return Arith("/", Func("round", (g_node,)), scale)
        if c == "table":
            xs: list[Node]
            if isinstance(s.node, TableFunction):
                xs = [Num(t) if not t.startswith("-") else Neg(Num(t[1:])) for t in s.node.xs]
            else:
                xs = [_num(float(v)) for v in tables[s.node.name].xs]
            count: Node = Compare(">", g_node, xs[0])
            for knot in xs[1:]:
                count = Arith("+", count, Compare(">=", g_node, knot))
            return If(Compare("==", g_node, g_node), count, g_node)
        return If(Compare(">", g_node, _ZERO), _ONE, _ZERO)

    def _canonical_zero(g_node: Node) -> tuple[Node, int]:
        sign = 1
        cur = g_node
        while isinstance(cur, Neg):
            cur = cur.operand
            sign = -sign
        if isinstance(cur, Arith) and cur.op == "-":
            lt, rt = to_exprtk(cur.left), to_exprtk(cur.right)
            if lt < rt:
                cur = Arith("-", cur.right, cur.left)
                sign = -sign
        return cur, sign

    # Partition rooted slots into HeldRoot surfaces vs HeldDependent slots.
    dep_entries: dict[int, tuple[bool, Node]] = {}
    root_groups: dict[tuple, dict[str, Any]] = {}
    root_order: list[tuple] = []

    for k in sorted(rooted_slots):
        sl = slots[k]
        s = table[sl.switch]
        g_node = held.held_residuals.get(s.id, s.residual)
        gx_map, gt_node, grad_ok = _expr_grad(g_node)
        has_time = not _is_num(gt_node, 0.0) or _contains_time_transitive(g_node)
        # Only classify as a pure HeldDependent if g_node (transitively through
        # helper functions and derived parameters) reads no state, time, or
        # rateOf(...) symbols (e.g. SBML `v := rateOf(X)` or `tgamma(Xobs)` has
        # empty gx_map yet still varies continuously with state and must be
        # rooted).
        all_g_names = _all_names_in(g_node)
        reads_external_state = any(
            nm not in param_set and nm not in func_names for nm in all_g_names
        )
        if not gx_map and not has_time and not reads_external_state:
            dep_entries[k] = (bool(s.in_rhs), _dependent_probe(s, g_node))
            continue

        surf_kind, holds_enum, is_rint, roundn_scale, knots = _surface_meta(s, g_node)
        if surf_kind == HeldSurfaceKind.Zero:
            canon_node, sign = _canonical_zero(g_node)
        else:
            canon_node, sign = g_node, 1
        canon_text = to_exprtk(canon_node)
        group_key = (surf_kind, tuple(knots), canon_text)

        if group_key not in root_groups:
            if not grad_ok:
                c_gx, c_gt, c_grad_ok = {}, _ZERO, False
            elif sign == -1:
                c_gx, c_gt, c_ok = _expr_grad(canon_node)
                if not c_ok:
                    c_gx, c_gt, c_grad_ok = {}, _ZERO, False
                else:
                    c_grad_ok = True
            else:
                c_gx, c_gt, c_grad_ok = gx_map, gt_node, True
            reads_fn = reads_external_state or bool(
                _names_in(canon_node) & held_func_bodies.keys()
            )
            if not reads_fn and not _is_num(c_gt, 0.0):
                reads_fn = bool(_names_in(c_gt) & held_func_bodies.keys())
            if not reads_fn:
                for dx_node in c_gx.values():
                    if _names_in(dx_node) & held_func_bodies.keys():
                        reads_fn = True
                        break
            root_groups[group_key] = {
                "canon_node": canon_node,
                "residual_expr": canon_text,
                "gt_expr": "0" if _is_num(c_gt, 0.0) else to_exprtk(c_gt),
                "gx": [HeldPartial(sp_i, to_exprtk(dx)) for sp_i, dx in sorted(c_gx.items())],
                "surface_kind": surf_kind,
                "knots": list(knots),
                "slots": [],
                "reads_state": bool(c_gx) or reads_external_state,
                "has_jump": False,
                "reads_functions": reads_fn,
                "grad_complete": c_grad_ok,
            }
            root_order.append(group_key)

        grp = root_groups[group_key]
        if roundn_scale:
            scale_names = _names_in(g_node.right) if isinstance(g_node, Arith) else set()
            if scale_names & held_func_bodies.keys():
                grp["reads_functions"] = True
        if s.kind == "jump":
            grp["has_jump"] = True
        rs = HeldRootSlot()
        rs.slot = k
        rs.switch_id = s.id
        rs.in_rhs = bool(s.in_rhs)
        rs.is_jump = s.kind == "jump"
        rs.sign = sign
        rs.holds = holds_enum
        rs.surface_kind = surf_kind
        rs.is_rint = is_rint
        rs.roundn_scale_expr = roundn_scale
        rs.knots = list(knots)
        grp["slots"].append(rs)

    # Topologically order dependents by slot-name dependencies.
    slot_name_to_idx = {sl.name: k for k, sl in enumerate(slots)}
    dep_order: list[int] = []
    dep_visited: set[int] = set()
    dep_visiting: set[int] = set()

    def _visit_dep(k: int) -> None:
        if k in dep_visited or k in dep_visiting:
            return
        dep_visiting.add(k)
        _, pnode = dep_entries[k]
        for nm in sorted(_all_names_in(pnode)):
            other = slot_name_to_idx.get(nm)
            if other is not None and other != k and other in dep_entries:
                _visit_dep(other)
        dep_visiting.discard(k)
        dep_visited.add(k)
        dep_order.append(k)

    for k in sorted(dep_entries):
        _visit_dep(k)

    dependents = []
    for k in dep_order:
        in_rhs, pnode = dep_entries[k]
        d = HeldDependent()
        d.slot = k
        d.in_rhs = in_rhs
        d.probe_expr = to_exprtk(pnode)
        dependents.append(d)

    # Compute slot -> affected species (for G9 / D16 connected components).
    all_bodies: dict[str, Node] = {**held_func_bodies, **held_derived_bodies}
    for k, (_, pnode) in dep_entries.items():
        all_bodies[slots[k].name] = pnode

    slots_in_name_cache: dict[str, set[int]] = {}
    slots_in_visiting: set[str] = set()

    def _slots_read_by(name: str) -> set[int]:
        if name in slots_in_name_cache:
            return slots_in_name_cache[name]
        if name in slots_in_visiting:
            return set()
        slots_in_visiting.add(name)
        found: set[int] = set()
        if name in slot_name_to_idx:
            found.add(slot_name_to_idx[name])
        body = all_bodies.get(name)
        if body is not None:
            for nm in _names_in(body):
                if nm in slot_name_to_idx:
                    found.add(slot_name_to_idx[nm])
                if nm in all_bodies:
                    found.update(_slots_read_by(nm))
        slots_in_visiting.discard(name)
        slots_in_name_cache[name] = found
        return found

    slot_affects: dict[int, set[int]] = {}
    for rxn in held_text.reactions:
        stoich: dict[int, int] = {}
        for sp_i in rxn.products:
            stoich[sp_i] = stoich.get(sp_i, 0) + 1
        for sp_i in rxn.reactants:
            stoich[sp_i] = stoich.get(sp_i, 0) - 1
        changed = {sp_i for sp_i, net in stoich.items() if net != 0}
        if not changed:
            continue
        rxn_slots: set[int] = set()
        for nm in rxn.rate:
            rxn_slots.update(_slots_read_by(nm))
        for k in rxn_slots:
            slot_affects.setdefault(k, set()).update(changed)

    # By surface, the slots of other switches its residual reads: directly, or
    # through a slot that is itself read off a residual. A rate of change
    # (SBML's `rateOf`) reads every slot a rate law does.
    reads_of_slot: dict[int, set[int]] = {}
    for grp in root_groups.values():
        node = grp["canon_node"]
        direct: set[int] = set()
        for nm in _names_in(node):
            direct |= _slots_read_by(nm)
        if any(nm.startswith(_RATE_OF_PREFIX) for nm in _all_names_in(node)):
            direct.update(slot_affects)
        grp["direct_reads"] = direct
        for rs in grp["slots"]:
            reads_of_slot[rs.slot] = direct

    def _slots_followed(direct: set[int]) -> set[int]:
        found: set[int] = set()
        todo = list(direct)
        while todo:
            k = todo.pop()
            if k not in found:
                found.add(k)
                todo.extend(reads_of_slot.get(k, ()))
        return found

    roots = []
    root_canon_nodes: list[Node] = []
    watched_species: set[int] = set()
    for key in root_order:
        grp = root_groups[key]
        r = HeldRoot()
        r.residual_expr = grp["residual_expr"]
        r.gt_expr = grp["gt_expr"]
        r.gx = grp["gx"]
        r.surface_kind = grp["surface_kind"]
        r.knots = grp["knots"]
        r.reads_state = grp["reads_state"]
        r.has_jump = grp["has_jump"]
        r.reads_functions = grp["reads_functions"]
        r.grad_complete = grp["grad_complete"]
        for rs in grp["slots"]:
            rs.affects = sorted(slot_affects.get(rs.slot, ()))
        r.slots = grp["slots"]
        r.reads_slots = sorted(
            _slots_followed(grp["direct_reads"]) - {rs.slot for rs in grp["slots"]}
        )
        roots.append(r)
        root_canon_nodes.append(grp["canon_node"])
        for gp in r.gx:
            watched_species.add(gp.species)

    # Per-species additive flow term scale for functional rate laws whose body
    # is a sum/difference (e.g. `k1 - k2*X`, #2055 comment 2 item 2).
    def _abs_sum(node: Node, seen: frozenset[str]) -> tuple[Node, bool]:
        if isinstance(node, Neg):
            return _abs_sum(node.operand, seen)
        if isinstance(node, (Sym, Call)) and (isinstance(node, Sym) or not node.args):
            nm = node.name
            if nm in held_func_bodies and nm not in seen:
                return _abs_sum(held_func_bodies[nm], seen | {nm})
            return Func("abs", (node,)), False
        if isinstance(node, Arith) and node.op in ("+", "-"):
            terms: list[Node] = []
            stack: list[Node] = [node]
            while stack:
                cur = stack.pop()
                if isinstance(cur, Neg):
                    stack.append(cur.operand)
                elif isinstance(cur, Arith) and cur.op in ("+", "-"):
                    stack.append(cur.right)
                    stack.append(cur.left)
                else:
                    terms.append(cur)
            acc: Node | None = None
            for t_node in terms:
                t_abs, _ = _abs_sum(t_node, seen)
                acc = t_abs if acc is None else Arith("+", acc, t_abs)
            return (acc if acc is not None else _ZERO), (len(terms) >= 2)
        if isinstance(node, If):
            a_abs, a_multi = _abs_sum(node.then, seen)
            b_abs, b_multi = _abs_sum(node.otherwise, seen)
            if a_multi or b_multi:
                return If(node.cond, a_abs, b_abs), True
            return Func("abs", (node,)), False
        if isinstance(node, Arith) and node.op == "*":
            a_abs, a_multi = _abs_sum(node.left, seen)
            b_abs, b_multi = _abs_sum(node.right, seen)
            if a_multi or b_multi:
                return Arith("*", a_abs, b_abs), True
            return Func("abs", (node,)), False
        if isinstance(node, Arith) and node.op == "/":
            a_abs, a_multi = _abs_sum(node.left, seen)
            if a_multi:
                return Arith("/", a_abs, Func("abs", (node.right,))), True
            return Func("abs", (node,)), False
        return Func("abs", (node,)), False

    flow_scale_nodes: dict[int, Node] = {}
    if watched_species:
        rxn_data = data["reactions"]
        for r_idx, rxn in enumerate(held_text.reactions):
            if rxn.rate_law != "functional" or not rxn.rate:
                continue
            stoich: dict[int, int] = {}
            for sp_i in rxn.products:
                stoich[sp_i] = stoich.get(sp_i, 0) + 1
            for sp_i in rxn.reactants:
                stoich[sp_i] = stoich.get(sp_i, 0) - 1
            hit_sp = [sp_i for sp_i, net in stoich.items() if net != 0 and sp_i in watched_species]
            if not hit_sp:
                continue
            body = held_func_bodies.get(rxn.rate[0])
            if body is None:
                continue
            scale_expr, has_sum = _abs_sum(body, frozenset({rxn.rate[0]}))
            if not has_sum:
                continue
            # Multiply by reactant concentrations if not a whole-flux law.
            if not rxn.whole_flux and rxn.reactants:
                ok = True
                for rsp in rxn.reactants:
                    obs_info = single_sp_obs.get(rsp)
                    if obs_info is None:
                        ok = False
                        break
                    oname, ow = obs_info
                    factor: Node = Func("abs", (Sym(oname),))
                    if not _is_num(ow, 1.0):
                        factor = Arith("/", factor, Func("abs", (ow,)))
                    scale_expr = Arith("*", scale_expr, factor)
                if not ok:
                    continue
                sf = (
                    float(rxn_data[r_idx].get("stat_factor", 1.0))
                    if r_idx < len(rxn_data)
                    else 1.0
                )
                if sf != 1.0:
                    scale_expr = Arith("*", _num(abs(sf)), scale_expr)
            per_sp_vol = bool(
                r_idx < len(rxn_data) and rxn_data[r_idx].get("per_species_volume_scaling", False)
            )
            for sp_i in hit_sp:
                net = abs(stoich[sp_i])
                contrib = scale_expr if net == 1 else Arith("*", _num(float(net)), scale_expr)
                if (
                    per_sp_vol
                    and sp_i < len(species_ode_vol)
                    and species_ode_vol[sp_i] is not None
                ):
                    contrib = Arith("/", contrib, Func("abs", (species_ode_vol[sp_i],)))
                flow_scale_nodes[sp_i] = (
                    Arith("+", flow_scale_nodes[sp_i], contrib)
                    if sp_i in flow_scale_nodes
                    else contrib
                )

    flow_scales = [
        HeldPartial(sp_i, to_exprtk(node)) for sp_i, node in sorted(flow_scale_nodes.items())
    ]

    # Lazy, memoized exact ∂g/∂p_c builder (zero SymPy; chains through attached
    # derived parameters and held functions, falling back to C++ central FD via
    # `gp_complete = False` on external symbols like `rateOf(S)` or `tgamma`).
    attached_flags = list(core.param_is_expression)
    attached_derived: dict[str, Node] = {
        nm: held_derived_bodies[nm]
        for idx, nm in enumerate(src_param_names)
        if idx < len(attached_flags) and attached_flags[idx] and nm in held_derived_bodies
    }
    gp_body_cache: dict[tuple[str, str], tuple[Node, bool]] = {}
    gp_visiting: set[tuple[str, str]] = set()
    gp_root_cache: dict[tuple[int, str], tuple[str | None, bool, bool]] = {}

    def _diff_p(raw_node: Node, target_p: str) -> tuple[Node, bool]:
        node = _normalize_node(raw_node)
        acc: Node = _ZERO
        for nm in sorted(_names_in(node)):
            if nm == target_p:
                d_nm = _try_diff(node, nm)
                if d_nm is None:
                    return _ZERO, False
                if not _is_num(d_nm, 0.0):
                    acc = _add(acc, d_nm)
            elif nm in held_func_bodies:
                f_dp, f_ok = _sym_diff_p(nm, target_p, held_func_bodies[nm])
                if not f_ok:
                    return _ZERO, False
                if not _is_num(f_dp, 0.0):
                    d_nm = _try_diff(node, nm)
                    if d_nm is None:
                        return _ZERO, False
                    if not _is_num(d_nm, 0.0):
                        acc = _add(acc, _mul(d_nm, f_dp))
            elif nm in attached_derived:
                d_dp, d_ok = _sym_diff_p(nm, target_p, attached_derived[nm])
                if not d_ok:
                    return _ZERO, False
                if not _is_num(d_dp, 0.0):
                    d_nm = _try_diff(node, nm)
                    if d_nm is None:
                        return _ZERO, False
                    if not _is_num(d_nm, 0.0):
                        acc = _add(acc, _mul(d_nm, d_dp))
            elif nm in obs_entries:
                entries = obs_entries[nm]
                vols = [
                    species_vol[sp_i] if sp_i < len(species_vol) else None for sp_i, _ in entries
                ]
                if any(v is not None for v in vols):
                    if len(entries) == 1 and vols[0] is not None:
                        v_dp, v_ok = _diff_p(vols[0], target_p)
                        if not v_ok:
                            return _ZERO, False
                        if not _is_num(v_dp, 0.0):
                            d_nm = _try_diff(node, nm)
                            if d_nm is None:
                                return _ZERO, False
                            if not _is_num(d_nm, 0.0):
                                acc = _add(acc, _mul(d_nm, _mul(_div(Sym(nm), vols[0]), v_dp)))
                    else:
                        for v in vols:
                            if v is not None:
                                v_dp, v_ok = _diff_p(v, target_p)
                                if not v_ok or not _is_num(v_dp, 0.0):
                                    return _ZERO, False
            elif nm not in param_set and nm not in func_names and nm not in sp_by_name:
                # External symbol such as `rate_of__X`: may depend on target_p
                # through the ODE RHS; fall back to C++ central FD.
                return _ZERO, False
        return _normalize_node(acc), True

    def _sym_diff_p(name: str, target_p: str, body: Node) -> tuple[Node, bool]:
        key = (name, target_p)
        if key in gp_body_cache:
            return gp_body_cache[key]
        if key in gp_visiting:
            return _ZERO, False
        gp_visiting.add(key)
        try:
            res = _diff_p(body, target_p)
        finally:
            gp_visiting.discard(key)
        gp_body_cache[key] = res
        return res

    def _root_gp_for(surface_idx: int, param_name: str) -> tuple[str | None, bool, bool]:
        key = (surface_idx, param_name)
        cached = gp_root_cache.get(key)
        if cached is not None:
            return cached
        dnode, ok = _diff_p(root_canon_nodes[surface_idx], param_name)
        if not ok:
            res: tuple[str | None, bool, bool] = (None, False, False)
        elif _is_num(dnode, 0.0):
            res = (None, True, False)
        else:
            uses_fn = bool(_names_in(dnode) & held_func_bodies.keys())
            res = (to_exprtk(dnode), True, uses_fn)
        gp_root_cache[key] = res
        return res

    # Build event trigger roots, per-event schedule-movement metadata, and
    # switch_id -> event_idx mapping (issue #2056).
    event_roots: list[Any] = []
    event_root_nodes: list[Node | None] = []
    event_meta: list[Any] = []
    switch_to_events: dict[int, tuple[int, ...]] = {}
    has_scheduled_events = False
    any_event_moves = False

    if core.n_events:
        clock_set = frozenset(schedule.clocks.keys())
        label_to_eidxs: dict[str, list[int]] = {}
        for ei, ev in enumerate(src_text.events):
            label = ev.id or f"event {ei}"
            label_to_eidxs.setdefault(label, []).append(ei)

        ev_switches: list[list[Any]] = [[] for _ in range(len(src_text.events))]
        for s in table:
            if s.where == "event trigger":
                eis = tuple(label_to_eidxs.get(s.owner, ()))
                if eis:
                    switch_to_events[s.id] = eis
                    for ei in eis:
                        ev_switches[ei].append(s)
                    sw_sched = schedule.by_switch.get(s.id)
                    if sw_sched is not None and sw_sched.form not in ("constant", "root_on_t"):
                        has_scheduled_events = True

        def _extract_event_residual(tree: Node) -> tuple[Node | None, bool]:
            # A bare comparison only. A negated one (`not(x < 5)`, a Func in
            # the tree) or any logical form falls back to the trigger's own
            # +-0.5 root, as today's engine does (model.cpp declines a residual
            # for a logical word too).
            if isinstance(tree, Compare):
                if tree.op in (">", ">="):
                    return _sub(tree.left, tree.right), False
                if tree.op in ("<", "<="):
                    return _sub(tree.right, tree.left), False
                if tree.op == "==":
                    return _sub(tree.left, tree.right), True
            return None, False

        def _trig_reads_non_clock_state(tree: Node) -> bool:
            names = _all_names_in(tree)
            for nm in names:
                if nm in slot_name_to_idx and slot_name_to_idx[nm] in rooted_slots:
                    return True
                if nm in obs_entries:
                    if any(sp_i not in clock_set for sp_i, _ in obs_entries[nm]):
                        return True
                elif nm in sp_by_name:
                    if sp_by_name[nm] not in clock_set:
                        return True
                elif nm in tables:
                    idx_nm = tables[nm].index
                    if idx_nm is not None:
                        if idx_nm in obs_entries and any(
                            sp_i not in clock_set for sp_i, _ in obs_entries[idx_nm]
                        ):
                            return True
                        if idx_nm in sp_by_name and sp_by_name[idx_nm] not in clock_set:
                            return True
                elif nm not in param_set and nm not in func_names:
                    return True
            return False

        for ei, ev in enumerate(src_text.events):
            sws = ev_switches[ei]
            trig_tree = parse(ev.trigger, symbols=symbols) if ev.trigger else None
            has_state_sw = any(s.reads == "state" for s in sws)
            has_time_root_sw = any(s.id in time_root_ids for s in sws)
            reads_non_clock = (
                _trig_reads_non_clock_state(trig_tree) if trig_tree is not None else False
            )
            # If the trigger reads time transitively without any switch in table
            # (e.g. a bare time expression as truth), root it as a safe fallback.
            bare_time = (
                trig_tree is not None
                and not sws
                and _contains_time_transitive(trig_tree)
                and not any(nm in slot_name_to_idx for nm in _all_names_in(trig_tree))
            )
            needs_root = has_state_sw or has_time_root_sw or reads_non_clock or bare_time
            if needs_root and trig_tree is not None:
                g_node, is_eq = _extract_event_residual(trig_tree)
                if is_eq:
                    # An equality of integrated state (`x == 2`) almost never
                    # holds at a double: today's engine reads it where the run
                    # stops and does not fire it where x passes 2, and the
                    # events guide says so. Read the trigger itself, not a
                    # residual whose crossing is taken for the equality.
                    g_node, is_eq = None, False
                er = HeldEventRoot()
                er.event_idx = ei
                er.reads_state = has_state_sw or reads_non_clock
                er.is_equality = is_eq
                if g_node is not None:
                    gx_map, gt_node, grad_ok = _expr_grad(g_node)
                    er.has_residual = True
                    er.residual_expr = to_exprtk(g_node)
                    er.gt_expr = (
                        "0" if (not grad_ok or _is_num(gt_node, 0.0)) else to_exprtk(gt_node)
                    )
                    er.gx = (
                        [HeldPartial(sp_i, to_exprtk(dx)) for sp_i, dx in sorted(gx_map.items())]
                        if grad_ok
                        else []
                    )
                    er.grad_complete = grad_ok
                    all_g_names = _all_names_in(g_node)
                    er.reads_functions = bool(all_g_names & held_func_bodies.keys()) or any(
                        nm not in param_set
                        and nm not in func_names
                        and nm not in obs_entries
                        and nm not in sp_by_name
                        for nm in all_g_names
                    )
                    if grad_ok and not er.reads_functions:
                        if not _is_num(gt_node, 0.0) and (
                            _names_in(gt_node) & held_func_bodies.keys()
                        ):
                            er.reads_functions = True
                        else:
                            for dx_node in gx_map.values():
                                if _names_in(dx_node) & held_func_bodies.keys():
                                    er.reads_functions = True
                                    break
                    event_root_nodes.append(g_node)
                else:
                    er.has_residual = False
                    er.grad_complete = False
                    er.gp_complete = False
                    er.reads_functions = True
                    event_root_nodes.append(None)
                event_roots.append(er)

            em = schedule.event_moves[ei] if ei < len(schedule.event_moves) else None
            moved = em.switches if em is not None else ()
            moves_sched = bool(em is not None and (em.clocks or em.switches or em.pulses))
            any_event_moves = any_event_moves or moves_sched
            meta = HeldEventMeta()
            meta.moves_schedule = moves_sched
            meta.is_scheduled = not needs_root
            meta.moved_slots = [k for k in _reads_any(moved, slots_of) if k not in rooted_slots]
            meta.moved_triggers = _reads_any(moved, switch_to_events)
            meta.clocks = sorted(frozenset().union(*(s.clocks for s in sws)))
            event_meta.append(meta)

    gp_ev_cache: dict[tuple[int, str], tuple[str | None, bool, bool]] = {}

    def _event_root_gp_for(ev_root_idx: int, param_name: str) -> tuple[str | None, bool, bool]:
        key = (ev_root_idx, param_name)
        cached = gp_ev_cache.get(key)
        if cached is not None:
            return cached
        g_node = event_root_nodes[ev_root_idx]
        if g_node is None:
            res: tuple[str | None, bool, bool] = (None, False, False)
        else:
            dnode, ok = _diff_p(g_node, param_name)
            if not ok:
                res = (None, False, False)
            elif _is_num(dnode, 0.0):
                res = (None, True, False)
            else:
                uses_fn = bool(_names_in(dnode) & held_func_bodies.keys())
                res = (to_exprtk(dnode), True, uses_fn)
        gp_ev_cache[key] = res
        return res

    return (
        tuple(roots),
        tuple(dependents),
        tuple(refusals),
        tuple(flow_scales),
        frozenset(rooted_slots),
        _root_gp_for,
        tuple(event_roots),
        tuple(event_meta),
        switch_to_events,
        has_scheduled_events,
        any_event_moves,
        _event_root_gp_for if event_roots else None,
    )


def _reads_any(switches, readers) -> list[int]:
    """Each of ``readers``, which gives what reads each switch by its id, that
    reads one of ``switches``, in order."""
    return sorted({r for sid in switches for r in readers.get(sid, ())})


def _plan_reads(core, table, schedule) -> tuple[np.ndarray, bool] | None:
    """What a plan of a run on ``core``'s model reads: the positions of the
    parameters whose values its schedule and its probes read, and whether
    they read the state. ``None`` where the schedule reads a value no
    parameter gives and that the plan does not set first: a function's, an
    observable's or a species' as it stands, or a delay. A counter clock's,
    and an observable of clocks alone, are read at the run's start, which a
    plan's key holds (:meth:`HeldEngine._plan_key`).

    The probes are each switch's condition, read with the functions and
    observables evaluated at the time and state they are read at, and the
    schedule's trees are read at the parameters' values. So what they read
    is followed through every function and table index to the parameters
    and the state. A derived parameter is read as the value it holds, which
    the model the plan is read on derives again as what it reads is set
    (:meth:`HeldEngine._carry_params`)."""
    from ._expr_tree import Call, Delay, ExpressionSyntaxError, Sym, parse
    from ._switch_table import ModelText

    text = ModelText.of(core)
    names = list(core.param_names)
    position = {n: i for i, n in enumerate(names)}
    functions = dict(text.functions)
    observables = frozenset(n for n, _ in text.observables)
    bodies = {n: e for n, e in functions.items() if e}
    tables = {f"tfun_{t.name}": t for t in text.tables}
    symbols = frozenset(names) | observables | frozenset(functions)
    # A counter clock, and an observable of clocks alone, are read at the
    # run's start, which the plan's key holds wherever the model has a clock
    # (HeldEngine._plan_key); the schedule follows them from there.
    clocks = schedule.clocks
    clock_names = (
        frozenset(c.name for c in clocks.values())
        | frozenset(o for c in clocks.values() for o in c.observables)
        | frozenset(
            n
            for n, entries in text.observables
            if entries and all(i in clocks for i, _ in entries)
        )
    ) - frozenset(position)

    def read(tree) -> tuple[set[str], bool]:
        """The names a tree reads, and whether it holds what reads as state."""
        found: set[str] = set()
        other = False
        for node in _walk_once(tree):
            if isinstance(node, Delay) or isinstance(node, Call) and node.args:
                other = True
            elif isinstance(node, (Sym, Call)):
                found.add(node.name)
        return found, other

    def stands(name: str) -> bool:
        """Whether a name's value is read as it stands: a function's, an
        observable's or a species', which the schedule does not set first,
        other than a clock's."""
        if name in clock_names:
            return False
        return name in functions or name not in position and name not in tables

    todo: list[str] = []
    reads_state = False
    for _, tree in schedule.all_trees():
        found, other = read(tree)
        if other or any(stands(n) for n in found):
            return None
        todo.extend(n for n in found if n not in clock_names)
    for c in clocks.values():
        # An amount-valued clock's observable reads its compartment's volume.
        # The SBML reader writes that volume into each expression that reads
        # the species too, so this is a guard: no model is known to read it
        # here alone.
        found, _ = read(c.amount_factor)
        todo.extend(found)
    for s in table:
        for tree in (s.node, s.residual):
            found, other = read(tree)
            reads_state |= other
            todo.extend(found)
    seen_names: set[str] = set()
    while todo:
        name = todo.pop()
        if name in seen_names:
            continue
        seen_names.add(name)
        body = bodies.get(name)
        if body:
            try:
                tree = parse(body, symbols=symbols)
            except ExpressionSyntaxError:
                return None
            found, other = read(tree)
            reads_state |= other
            todo.extend(found)
        if name in tables:
            index = tables[name].index
            if index is not None:
                todo.append(index)
        elif name not in position and name not in functions:
            # An observable, a species, or a name the model does not declare.
            reads_state = True
    positions = sorted(position[n] for n in seen_names if n in position and n not in functions)
    return np.asarray(positions, dtype=np.intp), reads_state


def _walk_once(tree):
    """Every node of ``tree``, a subtree it holds more than once read once:
    an inlined tree shares its subtrees, and is walked in time linear in its
    nodes."""
    seen: set[int] = set()
    stack = [tree]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        yield node
        stack.extend(node.children)


def _attachment(core) -> list[bool]:
    """Which of ``core``'s parameters follow their expressions, as it is now."""
    return list(core.param_is_expression)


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
        a if all(_same(a, other[j]) for other in rest) else math.nan for j, a in enumerate(first)
    ]
    if all(v == 0.0 for v in tau):
        return []
    return tau


def _no_tau(found: Sequence[tuple[float, ...]] | None) -> bool:
    """Whether a column has no τ at the crossings found: NaN in one of their
    tuples, or moving two of them apart (:func:`_tau`)."""
    return any(math.isnan(v) for v in _tau(found))


def _timed_out(limit: float, spent: float) -> SimulationTimeout:
    """The timeout of a held run that spent ``spent`` seconds of ``limit``,
    in the words today's engine gives it."""
    return SimulationTimeout(
        f"Simulation exceeded wall-clock timeout: elapsed {spent:g}s > limit {limit:g}s",
        timeout=limit,
        elapsed=spent,
    )


def _copied(value):
    return None if value is None else copy.copy(value)


def _carry(source: Model, held: Model) -> None:
    """The Python-side state of ``source`` that the held copy reports by."""
    for name in _CARRIED_COPIED:
        setattr(held, name, copy.copy(getattr(source, name)))
    for name in _CARRIED_SHARED:
        setattr(held, name, getattr(source, name))
    held._source = copy.deepcopy(source._source)
    held._conc_set = _copied(source._conc_set)
    held._baseline_conc_set = _copied(source._baseline_conc_set)


def synced(run):
    """``Simulator.run`` on the held engine: the model given carried into the
    held copy before it, and the held copy's end left on the model after it,
    raised or returned."""

    @functools.wraps(run)
    def wrapper(self, *args, **kwargs):
        engine = self._held
        engine.sync_in()
        try:
            return run(self, *args, **kwargs)
        finally:
            engine.sync_out()

    return wrapper
