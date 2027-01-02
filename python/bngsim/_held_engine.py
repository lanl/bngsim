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
that moves with the edge, as the previous engine carries it (issue #545).

What it takes is switches on the time, on parameters, on a counter clock
(contract D7), on the state, unbracketable ``root_on_t`` time switches
(contract D11(a)), and SBML/Antimony events (contract G7, issue #2056), in
plain runs and with forward-sensitivity columns alike. A plain run follows a
slide along a switch's surface (contract G8, issue #2057); one with columns is
refused once it slides. Everything else is refused by name, each with a code of
its own: a slide the run cannot follow (``held.slide``,
``solver.slide_not_unique``), crossings that never end (``solver.chattering``)
and what the engine does not take yet (``held.not_supported``). The engine never
steps over a switch and never hands a run to the previous engine. A model with no species
has nothing to integrate, so both engines read its rules at each row (:class:`RulesAlone`).

The plan reads no SymPy: the schedule is evaluated in ExprTk, its τ included,
and each slot's value is its probe read on the model as loaded. See
``docs/development/held-engine.md``.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import math
import re
import struct
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from . import _bngsim_core as _core
from . import _held_replan, _held_timers, _notices
from ._exceptions import (
    BngsimError,
    NotSupportedError,
    SensitivityUnsupportedError,
    SimulationError,
    SimulationTimeout,
    StopConditionMet,
    UsageError,
)
from ._held_plan import (
    OF_A_MARCH,
    OF_A_RUN,
    WAY_BACK,
    Lines,
    Planner,
    _refuse,
    _same,
    _same_instant,
    moving_clocks,
    state_at,
)
from ._record import model_info, tables_sha256

if TYPE_CHECKING:
    from ._held_roots import RootTables
    from ._model import Model

#: The values ``Simulator(switches=...)`` takes.
SWITCHES = ("held", "live")

#: How many of the branches a run starts on its refusal of a right-hand side
#: that is not finite there names: a message, not a decision.
_NAMED = 8

#: The constructs whose slot holds 1 or 0, by side (bngsim._held).
_TWO_STATE = frozenset(("compare", "truth", "equal", "not_equal"))

#: Where a slot holds a switch (bngsim._held._HELD_WHERE).
_HELD_WHERE = ("function", "parameter")

#: How many plans an engine keeps for reuse: a fit that runs one Simulator
#: over several protocols (each its own span or start) alternates between as
#: many.
_PLANS_KEPT = 8
#: How many legs' ends the trigger slots' values are kept for (issue #2375): as many as a model
#: keeps its events' carried state for, which ``Simulator.set_time`` can go back to.
_LEG_ENDS_KEPT = 64
#: How far a counter clock may stand from where the schedule has it, as a part of its size: a
#: rounding error a step, up to billions of steps.
_CLOCK_REACHES = (1e-14, 1e-12, 1e-10, 1e-8, 1e-6)
#: How far past the run's end a plan goes where an event reads a timer, as a part of that time and
#: of 1 (:meth:`HeldEngine._past_the_end`): as far as the run looks past a row
#: (``kHeldTimerNearRow``).
_PAST_THE_END = 1e-9
#: Where a run is too far out for its switches and events (contract D2 (a)): from this time on,
#: with 100 doubles this part of the run or more. CVODES takes a stop that near as reached, and
#: two instants within 64 are one. Nearer 0 a run of a few doubles is the last of a run in legs.
_TOO_FAR_OUT = (1e12, 1e-3)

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
#: What a Simulator makes of the held copy when it is built, and a clone of the copy has too.
_MADE_ONCE = (
    "_jac_attempted",
    "_pole_guards_set",
    "_codegen_so_path",
    "_codegen_c_source",
    "_codegen_attachment",
    "_codegen_for_sens",
)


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


class _LegEnd(NamedTuple):
    """Where a run ended (:meth:`HeldEngine._note_leg_end`)."""

    t: float
    #: The species of ``HeldEngine._left_reads`` there.
    read: np.ndarray
    #: The side each slot held, and the parameters its comparison read.
    sides: dict[int, float]
    params: dict[int, tuple[float, ...]]


#: The ends of the legs run, and the data of the tables that the slots they speak of are of.
_LegEnds = tuple[str | None, tuple[_LegEnd, ...]]


def _require_ode(method: str, jacobian: str) -> None:
    """Refuse a method or a Jacobian the held engine does not take."""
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
            "switches='held' does not take jacobian='jax'. Leave switches out, or pass another "
            "jacobian.",
        )


class RulesAlone:
    """In place of a :class:`HeldEngine` for a model with no species. Nothing is
    integrated: each output row is the model's rules read at the row's time, so
    there is no branch to hold and no crossing to stop at. The model runs as it
    is given, and gives the previous engine's result to the bit."""

    slots: tuple = ()

    def __init__(self, model: Model, method: str, *, jacobian: str = "auto") -> None:
        _require_ode(method, jacobian)
        self.source = self.model = model

    def sync_in(self) -> None:
        """The model given is the one that runs, so there is nothing to carry."""

    sync_out = leave_the_functions = keep = sync_in

    def another(self) -> RulesAlone:
        """One for another thread to :meth:`bind`."""
        return copy.copy(self)

    def bind(self, model: Model, ends: Any = None) -> None:
        """Run ``model`` from here on."""
        self.source = self.model = model

    def outdated(self) -> bool:
        """No copy of the model's tables is kept."""
        return False

    def leg_ends(self) -> None:
        """No switch has a side to keep."""

    def set_leg_ends(self, ends: Any) -> None:
        """And none to put back."""

    def support_as_written(self, support: dict[str, str | None]) -> dict[str, str | None]:
        """The code is the model's own, and so are its reasons."""
        return support

    def as_given(self, text: str) -> str:
        """And every text."""
        return text

    def run_core(self, sim, times, opts, *, columns: Sequence[str] = (), ic: Sequence[str] = ()):
        return sim.run(times, opts)

    def steady_state_core(self, sim, opts):
        from bngsim._bngsim_core import find_steady_state

        return find_steady_state(self.model._core, opts)  # refused: it has no state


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

        _require_ode(method, jacobian)
        core = model._core
        try:
            held = held_model(model)
        except HeldCopyError as e:
            raise _refuse(
                "held.not_supported",
                "The held engine, the default for ODE runs, cannot run this model: "
                f"{e}. {WAY_BACK}",
            ) from e
        table = held.table
        for s in table:
            self_desc = f"switch {s.id} ({s.construct} in {s.where} {s.owner!r})"
            if (s.where not in _HELD_WHERE and not s.where.startswith("event")) or s.delayed:
                raise _refuse(
                    "held.not_supported",
                    f"The held engine, the default for ODE runs, does not take {self_desc}"
                    + (", which reads a delayed value" if s.delayed else "")
                    + f". {WAY_BACK}",
                    switch=s.id,
                    owner=s.owner,
                )
        self.source = model
        self.held = held
        #: The last map :meth:`support_as_written` was given, and what it gave.
        self._support_said: tuple[dict[str, str | None], dict[str, str | None]] | None = None
        self._n_events = int(core.n_events)
        self._event_ids: list[str] | None = None
        self.slots = held.slots
        self._slots_of = _slots_crossed(table, held.slots, core, held.copies)
        #: The slots of comparisons of a counter clock in a trigger (:class:`Lines`).
        self._trigger_slots = frozenset(
            k for k, s in enumerate(held.slots) if table[s.switch].where == "event trigger"
        )
        #: The events with a delay.
        self._delayed = frozenset(
            i for i, e in enumerate(core.events_as_written()) if e["delay"] or e["delay_expr"]
        )
        self._read_schedule()
        self._refuse_equalities_not_placed()
        #: Whether an event may fire at any crossing: one with a delay, or one the run locates,
        #: whose trigger may read the switch that crosses.
        self._fires_anywhere = bool(self._delayed) or not all(self._lines.scheduled)
        # Only a crossing of a switch that reads a counter clock moves with
        # where the clock starts, so only then do a run's columns need the
        # clocks' start rows (:meth:`_start_columns`).
        self._reads_a_clock = any(s.reads == "clock" or s.clocks for s in table)
        self._in_rhs = [table[s.switch].in_rhs for s in held.slots]
        #: The slots that only outputs read, and that turn on the time. steady_state() has no
        #: value for such an output, and reports it as NaN.
        self._outputs_of_time = frozenset(
            k
            for k, s in enumerate(held.slots)
            if not self._in_rhs[k] and table[s.switch].reads == "time"
        )
        #: Of those, the slots the held copy's rates read themselves, not only in the condition
        #: of another switch.
        self._bends_rhs = [r and k in held.in_rates for k, r in enumerate(self._in_rhs)]
        self._index_slot_reads(core)
        self._two_state = [s.construct in _TWO_STATE for s in held.slots]
        self.model: Model = held.model
        _carry(model, self.model)
        # The held copy has the tables' data written into its laws, and no table: a result's
        # record hashes the model given's.
        self._table_data = model._tables_given
        if (tables := tables_sha256(model)) is not None:
            self.model._record_info = model_info(self.model)._replace(tables_sha256=tables)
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
        #: The slots whose switch turns at times arithmetic may round (2), or at a clock's (1), as
        #: far as the run's plans have found (``Planner._note_rounding``).
        self._rounding: dict[int, int] = {}
        #: Whether the run being planned has a row at a time (:class:`_Rows`),
        #: or ``None`` for every time: a row on a crossing reads the slot as
        #: its condition gives it there, which the plan works out only for a
        #: crossing a row is on (HeldInstant.row_flips).
        self._rows: _Rows | None = None
        self._stops = OF_A_RUN
        #: Where the run starts that the last plan is of.
        self._ran_from = 0.0
        #: The crossings the last plan worked out was told no row is on: a
        #: plan kept is given to a run that has no row at any of them
        #: (:meth:`plan`).
        self._no_rows: list[np.ndarray] = []
        #: By where each leg ended, the last to end last.
        self._leg_ends: dict[tuple[float, bytes], _LegEnd] = {}

    @classmethod
    def of(cls, model: Model, method: str, *, jacobian: str = "auto") -> HeldEngine:
        """The engine of a new Simulator of ``model``: from the one kept on the model, which its
        clones have too (:meth:`keep`), or else made here."""
        kept = model._held_kept
        if kept is None or kept._table_data != model._tables_given:
            from ._switch_table import texts_read_once

            with texts_read_once():
                return cls(model, method, jacobian=jacobian)
        _require_ode(method, jacobian)
        new = kept.another()
        new.bind(model)
        # Which derived parameters a set_param has pinned decides whether the kept code will do.
        new.sync_in()
        return new

    def keep(self) -> None:
        """Keep an engine as this one is now, with the Jacobian and the compiled code that its
        Simulator has put on the held copy, for the Simulators to come of the model given and of
        its clones (:meth:`of`). No run uses the one kept, which holds no model given."""
        kept = self.source._held_kept
        if (
            kept is not None
            and kept._table_data == self._table_data
            and all(getattr(kept.model, n) == getattr(self.model, n) for n in _MADE_ONCE)
        ):
            return
        kept = self.another()
        kept.source = kept.held.source = None  # type: ignore[assignment]
        self.source._held_kept = kept

    def another(self) -> HeldEngine:
        """An engine of the same model with a held copy of its own, for another thread to
        :meth:`bind`. What was worked out from the model's texts, its switches, their tables and
        the crossing schedule, reads no parameter value and is shared; what a run writes is not."""
        new = copy.copy(self)
        new.held = self.held.another()
        new.model = new.held.model
        new._plans, new._rounding, new._no_rows, new._leg_ends = {}, {}, [], {}
        new._rows, new._stops = None, OF_A_RUN
        return new

    def bind(self, model: Model, ends: _LegEnds | None = None) -> None:
        """Take ``model``, a clone of the model given, in its place: the next :meth:`sync_in`
        carries it into the held copy. ``ends``: the legs' ends a run from where it stands may go
        on from (:meth:`leg_ends`)."""
        self.source = self.held.source = model
        self._leg_ends = {}
        self.set_leg_ends(ends)

    def _index_slot_reads(self, core) -> None:
        """What the slots' comparisons and the events' triggers read, for a plan that takes over
        the sides they stand on: a replan's, or a run's that goes on from another."""
        from ._crossing_schedule import _contains_time

        switches = [self.held.table[s.switch] for s in self.slots]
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
        # The slots of the switches on counter clocks, and not on time, with those clocks.
        # Two of them can stand on one threshold throughout (``Planner._put_bends_together``).
        on_clocks = {
            k: frozenset(sw.clocks)
            for k, sw in enumerate(switches)
            if sw.reads == "clock"
            and k not in self._trigger_slots
            and k not in self._tables.rooted_slots
            and not _contains_time(sw.node)
        }
        self._on_clocks = on_clocks if len(on_clocks) > 1 else {}
        # Each event whose trigger reads a counter clock, in a flag of its own too, with its probe
        # and those clocks.
        self._clock_events = {
            ei: (self.held.event_probes[ei], meta.clocks)
            for ei, meta in enumerate(self._tables.event_meta)
            if meta.clocks
        }
        # Whether where a run ends can tell one that goes on from it anything (:meth:`_as_left`):
        # a side a slot was left on, or a clock that stands off an event's crossing.
        self._legs_matter = bool(self._sides_left or self._clock_events)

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
        knows_jump: bool = False,
        left_at: float | None = None,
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

        A run that goes on from the last with its columns (``carried``) goes
        through its start: a trigger crossing there is no run's start, and is
        not refused (``Planner._refuse_start_crossings``), and the last run's
        columns have jumped at a switch's. Where it is known from what
        (``knows_jump``), the plan lists it again (``HeldPlan.start_jumps``), as a dose
        since then can have changed the jump.

        A run that goes on where the last left off, its events carried on
        (``event_carry``), starts its trigger slots where that run left them
        (:meth:`_leg_end`), and its triggers where that run left them true
        stand true (:meth:`_standing_at`). ``left_at`` is the time that run
        ended at, where this one's times are on its own clock (``run_core``).

        A plan is worked out once for what it reads (:meth:`_plan_key`) and
        kept: a run that reads the same is given the plan kept."""
        self._refresh_schedule()
        self._ran_from = float(t_start)
        y = [float(v) for v in state]
        columns = list(columns)
        start = {int(i): tuple(float(v) for v in row) for i, row in (start or {}).items()}
        carried = bool(carried) and bool(columns or n_ic)
        start_jumps = not carried or knows_jump
        leg_end = self._leg_end(float(t_start) if left_at is None else left_at, y)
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
                start_jumps,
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
        start_jumps,
        held_now,
        unwritten,
        standing,
        turned,
    ):
        """:meth:`plan` from the state ``y``, with the slots of ``turned`` as :meth:`_as_left`
        gives them."""
        key = self._plan_key(float(t_start), float(t_end), y, columns, n_ic, start)
        if key is not None:
            key = (key, carried, start_jumps)
            if held_now:
                key += (tuple(sorted(held_now.items())), tuple(sorted(unwritten)))
            if standing:
                key += (tuple(sorted(standing)),)
            if turned:
                key += (tuple(sorted(turned.items())),)
            if self._stops is OF_A_MARCH:  # which has no crossing of `_outputs_of_time`
                key += (OF_A_MARCH,)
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
            how["start_jumps"] = start_jumps
        if held_now:
            how["held_now"] = held_now
            how["unwritten"] = unwritten
        if standing:
            how["standing"] = standing
        if turned:
            how["turned"] = turned
        self._rounding = {}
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
        if (
            reads_state
            or self.schedule.clocks
            or self._tables.finds_surfaces
            or self._tables.event_roots
        ):
            key += (np.asarray(y, dtype=float).tobytes(),)
        if start:
            key += (
                tuple(
                    (i, np.asarray(row, dtype=float).tobytes()) for i, row in sorted(start.items())
                ),
            )
        return key

    def _work_out(self, t_start, t_end, y, check, columns, n_ic, start, **how):
        """The plan of a run, worked out (:class:`bngsim._held_plan.Planner`, which says what
        ``how`` can be)."""
        planner = Planner(self, t_start, t_end, y, check, columns, n_ic, start, **how)
        out = planner.plan()
        self._no_rows = planner.no_rows
        return out

    def _note_leg_end(self) -> None:
        """Keep where a run ended and the side each slot of ``_sides_left`` holds there, for a
        run that goes on from it (:meth:`_leg_end`). Between runs the slots are set again from
        the live comparisons (:meth:`_fill_slots`), which is not the side a slot holds
        on a clock the run has just taken across its threshold."""
        core = self.model._core
        t = float(core.current_time)
        read = np.asarray(core.get_state(), dtype=float)[self._left_reads]
        sides = {k: float(core.get_param(self.slots[k].name)) for k in self._sides_left}
        ends = self._leg_ends
        ends.pop((t, read.tobytes()), None)
        ends[t, read.tobytes()] = _LegEnd(t, read, sides, self._slot_param_values())
        if len(ends) > _LEG_ENDS_KEPT:
            del ends[next(iter(ends))]

    def outdated(self) -> bool:
        """Whether a table of the model given has been given new data since the held copy was made
        with the old written into it."""
        return self.source._tables_given != self._table_data

    def leg_ends(self) -> _LegEnds:
        """The legs' ends kept, for a snapshot, or a scan whose points all start where the model
        stood at the call: put back with :meth:`set_leg_ends`, however many legs ran since."""
        return self._table_data, tuple(self._leg_ends.values())

    def set_leg_ends(self, ends: _LegEnds | None) -> None:
        """Keep the legs' ends :meth:`leg_ends` gave, in place of those kept since. ``None``,
        from a snapshot of the previous engine, keeps them as they are. Ends of a copy made
        with other data in a table are of other slots, and none is kept."""
        if ends is not None:
            data, kept = ends
            kept = kept if data == self._table_data else ()
            self._leg_ends = {(e.t, e.read.tobytes()): e for e in kept}

    def _leg_end(
        self, t_start: float, y
    ) -> tuple[dict[int, float], frozenset[int], frozenset[int]] | None:
        """The sides the slots had where the run this one goes on from ended
        (:meth:`_note_leg_end`), of the slots whose comparisons read no species set since; those
        of them that read no parameter set since either (``Planner._keeps_its_side``); and the
        species set since, as a dose given between two legs sets one. ``None`` where this run
        does not go on from one, its events not carried on from ``t_start`` (issue #2375)."""
        ends = [e for e in self._leg_ends.values() if e.t == t_start]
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
        moving = moving_clocks(self.schedule, live, t_start, y)
        rates = dict(moving)
        if not rates:
            return y, {}
        # A rounding error in the time a clock of the model gives.
        ulp = _EPS * max([abs(t_start), 1.0, *(abs(y[i] / rate) for i, rate in moving)])
        slots = [k for k in left if k in unwritten and k not in self._tables.rooted_slots]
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
        read_soon = live._evaluate_probes(soon, state_at(t_start, y, moving)(soon))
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
        ``fired_events`` assign (``Planner._keeps_its_side``); none where one of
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

    def _read_schedule(self) -> None:
        """Works out the crossing schedule, and what follows from it."""
        core, table = self.source._core, self.held.table
        self.schedule = _schedule_of(self.source, table)
        # Which derived parameters follow their expressions on the model the
        # schedule was worked out from: its dT/dp trees chain through those.
        self._schedule_for = _attachment(core)
        self._tables = _root_tables(core, self.held, self.schedule, self._slots_of)
        self._lines = self._trigger_lines()
        self._timers = _held_timers.timers(self)
        self._plan_reads = _plan_reads(core, table, self.schedule)
        self._numerical = frozenset(
            s.switch_id for s in self.schedule.switches if s.numerical
        )  # whose crossings are found by bracketing
        self._plans: dict[tuple, Any] = {}

    @property
    def has_turns(self) -> bool:
        """Whether a plan has anything to turn at a time: a slot, or a trigger the schedule
        places. Without either it lists pulse stops alone."""
        return bool(self.slots) or self._tables.has_scheduled_events

    def _trigger_lines(self) -> Lines:
        tables, ne = self._tables, self._n_events
        slots = tuple(sorted(self._trigger_slots - tables.rooted_slots))
        of_switch, at_crossing = dict(tables.switch_to_events), dict(tables.holds_at_crossing)
        for i, k in enumerate(slots):
            sid = self.slots[k].switch
            of_switch[sid] = (ne + i,)
            if sid in at_crossing:  # the comparison alone, whatever it is under
                at_crossing[sid] = self.held.table[sid].holds == ">="
        return Lines(
            slots,
            of_switch,
            tuple(meta.is_scheduled for meta in tables.event_meta) + (True,) * len(slots),
            (*self.held.event_probes, *slots),
            at_crossing,
            frozenset(
                ei
                for s in self._equalities_of_time()
                if not s.path
                for ei in tables.switch_to_events.get(s.id, ())
            ),
        )

    def _equalities_of_time(self):
        """The equalities of the time, or of a counter clock, in the triggers."""
        for s in self.held.table:
            if s.where == "event trigger" and s.reads in ("time", "clock") and s.holds == "==":
                yield s

    def _refuse_equalities_not_placed(self) -> None:
        """Refuses an equality of the time whose instants the schedule has no formula for, as
        `sqrt(time) == 10`. The run would find a crossing, and an equality has none: it holds at
        one double, or at none (#2060)."""
        for ei, s in self._tables.equalities_not_placed:
            raise _refuse(
                "held.not_supported",
                "The held engine cannot place the instants at which an equality in the trigger of "
                f"event {self._event_label(ei)!r} holds. Write the instant itself on one side "
                "(time == 100 rather than sqrt(time) == 10), or use an ordering (>=).",
                switch=s.id,
                owner=s.owner,
            )

    def _refresh_schedule(self) -> None:
        """Work the schedule out again where a derived parameter has been set
        on the model given, or derived again, since it was (issue #188): its
        dT/dp trees chain through the derived parameters that follow their
        expressions, and none through one a ``set_param`` has pinned, as the
        sensitivity code does (issue #708)."""
        if _attachment(self.source._core) != self._schedule_for:
            self._read_schedule()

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
        lines = self._tables.switch_to_events
        return frozenset(
            f
            for f in fired_events
            if 0 <= f < self._n_events and not any(f in lines.get(sid, ()) for sid in moved)
        )

    def _event_label(self, ei: int) -> str:
        if self._event_ids is None:
            from ._switch_table import ModelText

            self._event_ids = [ev.id for ev in ModelText.of(self.source._core).events]
        ids = self._event_ids
        return (ids[ei] if ei < len(ids) else "") or f"event {ei}"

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
        placed: Sequence[int] = (),
    ):
        """Re-evaluate the crossing schedule on ``(t_now, t_end]`` after events
        in ``fired_events`` moved clocks, switches, or smooth pulses (#2056).
        ``keep``: the run's plan, kept from its last replan (issue #2409).
        ``placed``: the events that have moved triggers since that replan, which
        the run placed itself (issue #2477)."""
        res = _core.HeldRescheduleResult()
        y = [float(v) for v in state]
        moved_slots = sorted(
            {
                k
                for ei in fired_events
                if 0 <= ei < len(self._tables.event_meta)
                for k in self._tables.event_meta[ei].moved_slots
            }
        )
        unwritten = self._unwritten_by(fired_events)
        if not with_future:
            # G7 step 4: only the moved slots' sides just after t_now, and
            # what a row at t_now reads of them.
            placed = [k for k in moved_slots if k not in self._tables.rooted_slots]
            if not placed:
                return res
            planner = Planner(self, t_now, t_end, y, check, unwritten=unwritten)
            first, row_reads = planner.first_values(placed)
            res.immediate_flips = [
                _core.HeldFlip(k, float(v), bool(self._in_rhs[k])) for k, v in first.items()
            ]
            res.row_flips = [
                _core.HeldFlip(k, float(v), bool(self._in_rhs[k])) for k, v in row_reads.items()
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
        moves = self.schedule.event_moves
        res.same_stops = not any(moves[ei].pulses for ei in (*fired_events, *placed))
        how: dict[str, Any] = {
            "pulses": not res.same_stops,
            "at_run_start": False,
            "from_replan": True,
            "held_now": self._trigger_values() if self._trigger_slots else None,
            "unwritten": unwritten,
            "standing": self._standing_after(fired_events),
            "moved": frozenset(sid for ei in fired_events for sid in moves[ei].switches),
        }
        # A run keeps its plan between fires and works out again only what
        # they change (issue #2409).
        focus = None
        if keep is not None:
            how["moving"] = moving = moving_clocks(self.schedule, self.held._live, t_now, y)
            moved_by = [*fired_events, *placed]
            focus = keep.focus(
                self, t_now, t_end, y, moved_by, columns, n_ic, moving, how["standing"]
            )
        plan_new = self._work_out(
            t_now, t_end, y, check, columns, n_ic, start_clocks, focus=focus, **how
        )
        self._replanned(res, plan_new, moved_slots, focus)
        if keep is not None and not n_cols:
            res.may_place_timers = _held_timers.may_place(
                self, t_now, how["standing"], keep, focus is not None
            )
        if focus is not None and not focus.full and keep is not None and keep.checking:
            # BNGSIM_HELD_CHECK_REPLANS: the plan the whole rest of the run
            # worked out again gives, field by field.
            want = _core.HeldRescheduleResult()
            how["passed"], how["pulses"] = keep.passed, True
            full = _WORK_OUT(self, t_now, t_end, y, check, columns, n_ic, start_clocks, **how)
            self._replanned(want, full, moved_slots, None)
            has = [keep.instants[t] for t in sorted(keep.instants)]
            _held_replan.compare(t_now, res, has, want)
            by_clock = any(p.clocks for p in (*self.schedule.pulses, *self.schedule.terms))
            _held_replan.compare_stops(t_now, keep, res, want, exact=not by_clock)
            # And what the run keeps of its plan, as that full replan keeps it.
            fresh = _held_replan.KeptPlan()
            again = fresh.capture(self, t_now, t_end, columns, n_ic)
            _WORK_OUT(
                self, t_now, t_end, y, check, columns, n_ic, start_clocks, focus=again, **how
            )
            _held_replan.compare_kept(t_now, keep, fresh)
            keep.checked += 1
        return res

    def _replanned(self, res, plan_new, moved_slots, focus) -> None:
        """``res``, the run's replan, from ``plan_new``: the moved slots' sides
        at the start, what a row there reads of them, and what follows: all of
        it, or of a kept plan (``focus``) what changed (issue #2435)."""
        branches = plan_new.branches
        if branches:
            res.immediate_flips = [
                _core.HeldFlip(k, float(branches[k]), bool(self._in_rhs[k]))
                for k in moved_slots
                if 0 <= k < len(branches)
            ]
            moved = set(moved_slots)
            res.row_flips = [fl for fl in plan_new.start_row_flips if fl.slot in moved]
        if focus is None:
            res.instants = plan_new.instants
        else:
            res.whole, res.gone, res.instants = focus.full, focus.gone, focus.result
        res.clocks = plan_new.clocks
        res.stops = plan_new.stops
        res.start_jumps = plan_new.start_jumps
        res.start_triggers = plan_new.start_triggers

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
        # One record of the rows of dx0/dθ the caller declared, for both models.
        self.model._declared_ic_sens = self.source._declared_ic_sens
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
        position, and only the parameters that differ are written. Most runs
        move none since the last, and the core says so first."""
        src = self.source._core
        cores = (self.model._core, self.held._live)
        self._fill_slots()
        if all(core._holds_the_params_of(src) for core in cores):
            return
        values = src.get_param_values()
        n = len(values)
        at_nan = np.isnan(values)
        nan = at_nan if at_nan.any() else None
        written = self._written(src.param_is_expression)
        pinned = False
        before = None
        for again in range(self._passes):
            if again:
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
        """Set every slot to the side the live comparison gives where the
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

    def leave_the_functions(self) -> None:
        """Leave each function of the model given, a rule's target among them, worth what it is
        at the run's end, for a ``get_param`` of it. The run evaluated the held copy's."""
        core = self.source._core
        if core.n_functions:
            core._eval_functions(core.current_time, core.get_state().tolist())

    # ── The run ───────────────────────────────────────────────────────────────

    def run_core(self, sim, times, opts, *, columns: Sequence[str] = (), ic: Sequence[str] = ()):
        """``sim.run_held`` over ``times`` by this run's plan, in place of
        ``sim.run``. A sensitivity run names its parameter columns in
        ``columns`` and the species of its initial-value columns in ``ic``,
        in the run's order."""
        if opts.steady_state and self.source._core.state_reads_clock:
            # No row of such a run shows a rest, as in CvodeSimulator::run. The held copy reads
            # the clock through its slots, and does not say so.
            opts.steady_state = False
        columns, ic = list(columns), list(ic)
        if (columns or ic) and self.held.table.atan2_cut is not None:
            raise SensitivityUnsupportedError(
                f"Forward sensitivity is not supported for this model: its function "
                f"{self.held.table.atan2_cut!r} calls atan2(y, x), which jumps by 2*pi where y "
                "crosses 0 with x below 0, and bngsim cannot tell when the run crosses that jump. "
                "Past it the columns would be wrong. Write the angle without atan2, or difference "
                "plain runs."
            )
        self._refresh_schedule()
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
        # reads only at the run's rows. Its last row is wherever a stop
        # condition ends it, so with one that is every crossing.
        own, origin = self._own_clock(times)
        self._rows = None if opts.has_stop_check else _Rows(own)
        try:
            plan = self.plan(
                float(own.t_start),
                self._past_the_end(float(own.t_start), float(own.t_end)),
                state,
                check,
                columns=columns,
                n_ic=len(ic),
                start=start,
                carried=self._carries_on(float(times.t_start), opts, columns, ic),
                knows_jump=self.model._core.pending_sensitivity_seed_end.knows_jump,
                left_at=float(times.t_start),
            )
            check()
        except BaseException as e:
            self._rows = None
            _note_the_runs_clock(e, origin)
            raise
        plan.elapsed = origin != 0.0
        planned = time.monotonic() - began
        if limit > 0.0:
            opts.timeout_seconds = limit - planned
        reschedule_cb = None
        if self._tables.any_event_moves_schedule:
            n_ic_len = len(ic)
            # The run's plan, kept between the fires that move it (#2409).
            keep = _held_replan.KeptPlan() if _held_replan.KEEP else None
            if keep is not None and _held_replan.checking():
                keep.pulses = list(plan.stops)
            places = keep is not None and _held_timers.PLACE and not (columns or ic)
            plan.timers = self._timers if places else []
            plan.check_timers = _held_timers.COMPARE and _held_replan.checking()

            def reschedule_cb(t_now, t_end, st, sens_flat, fired_events, with_future, placed):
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
                    placed=placed,
                )

        try:
            result = sim.run_held(times, opts, plan, reschedule_cb)
        except SimulationTimeout as e:
            raise _timed_out(limit, planned + e.elapsed) from e
        except SimulationError as e:
            said = self._as_the_model_says(e, list(plan.branches))
            _note_the_runs_clock(said, origin)
            if said is e:
                raise
            raise said from e
        except BngsimError as e:
            _note_the_runs_clock(e, origin)
            raise
        finally:
            opts.timeout_seconds = limit
            self._rows = None
        if self._legs_matter and (self.schedule.clocks or self._trigger_slots):
            self._note_leg_end()
        return result

    def steady_state_core(self, sim, opts):
        """The core's solve for the steady state of the held copy at ``opts``: on
        the held engine where the model has a switch or a pulse on a clock, by a
        plan for each of its marches, and as the model is where it has neither, which is
        then the same solve."""
        from bngsim._bngsim_core import find_steady_state

        if not self.slots and not self.schedule.has_pulse_stops:
            return find_steady_state(self.model._core, opts)
        starts: list[float] = []

        def plan_from(state, t_end):
            # No row to read at: a march has none.
            self._rows, self._stops = _NO_ROWS, OF_A_MARCH
            try:
                plan = self._plan_from(
                    0.0,
                    t_end,
                    [float(v) for v in state],
                    lambda: None,
                    [],
                    0,
                    {},
                    False,
                    True,
                    {},
                    frozenset(),
                    frozenset(),
                    {},
                )
            finally:
                self._rows, self._stops = None, OF_A_RUN
            starts[:] = plan.branches
            return plan

        try:
            return sim.steady_state_held(opts, self.source._core, plan_from)
        except SimulationError as e:
            said = self._as_the_model_says(e, starts)
            if said is e:
                raise
            raise said from e

    def _own_clock(self, times) -> tuple[Any, float]:
        """The times a run is planned on, and where their clock starts. A run far from t = 0 of a
        model that reads no time is integrated on its own clock, and so planned on it: at 1e17
        the doubles are 16 apart, and a counter clock's crossing would round to one of them. One
        that reads the time keeps the clock it is given, and is refused where that is too coarse
        for the instants of its switches and events."""
        core = self.source._core
        if not (core.functions_use_time or core.n_events):
            return _core._on_own_clock(times) or (times, 0.0)
        if self.has_turns or core.n_events:
            _refuse_so_far_out(float(times.t_start), float(times.t_end))
        return times, 0.0

    def _past_the_end(self, t_start: float, t_end: float) -> float:
        """The time a run's plan is worked out to. An event's timer that comes to its threshold at
        the run's end can do so a rounding past it, and the run takes that crossing on its last
        row (``Loop::take_timers_at_the_row``): the plan has to have it."""
        timed = any(meta.is_scheduled and meta.clocks for meta in self._tables.event_meta)
        return t_end + _PAST_THE_END * max(abs(t_end), 1.0) if timed and t_end > t_start else t_end

    def _carries_on(self, t_start: float, opts: Any, columns: list[str], ic: list[str]) -> bool:
        """Whether the run is planned as one that goes on from the last with its columns: it
        carries them, or it asks for columns on a state a run left without carrying them. The
        run refuses that one before its first step, and says to pass ``carry_sensitivities=True``.
        A refusal of a crossing at its start, which the plan of a first run gives, would come
        before that one and send the caller away from it."""
        if opts.carry_sensitivities:
            return self._goes_on_from_the_last_run(t_start)
        core = self.model._core
        return bool(columns and core.ic_state_dirty) or bool(ic and core.advanced_since_baseline)

    def _goes_on_from_the_last_run(self, t_start: float) -> bool:
        """Whether a run that carries its columns on starts at the time the run that left them
        ended at, and so has taken what crosses there. One that starts at another time, as a
        measurement from 0 after an equilibration to 400, begins its own clock."""
        ended = self.model._core.pending_sensitivity_seed_end.time
        return math.isnan(ended) or _same_instant(ended, t_start)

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

    def _as_the_model_says(self, e: SimulationError, start: Sequence[float]) -> BngsimError:
        """``e`` again in the given model's terms: a branch slot, in its message
        and its details, by the switch that sets it, and a rate law it quotes
        as the model writes it, not as the held copy does."""
        said = self.as_given(str(e))
        if e.code not in _NAMES_SWITCHES:
            if said == str(e):
                return e
            return type(e)(said, code=e.code, details=dict(e.details), remedies=e.remedies)
        details = dict(e.details)
        if "slot" in details:
            s = self.held.table[self.slots[details.pop("slot")].switch]
            details = {"switch": s.id, "owner": s.owner, **details}
        kind = NotSupportedError if e.code == "held.slide" else type(e)
        return kind(self._named(said, start), code=e.code, details=details, remedies=e.remedies)

    def support_as_written(self, support: dict[str, str | None]) -> dict[str, str | None]:
        """Why each function has no output sensitivity (``support``, by name, as
        the held copy's code gives it), naming the construct the given model's
        text holds where the copy writes an ``if()`` for it."""
        from ._jacobian import unsupported_expr_construct

        kept = self._support_said
        if kept is not None and kept[0] is support:
            return kept[1]
        in_the_copy = "uses unsupported construct: if() conditional"
        if in_the_copy not in support.values():
            return support
        core = self.source._core
        given = dict(zip(core.function_names, core.function_expressions, strict=True))
        out = dict(support)
        self._support_said = (support, out)
        for name, why in support.items():
            text = given.get(name, "")
            if why != in_the_copy:
                continue
            if re.search(r"\btfun_", text):
                out[name] = (
                    "table-function output sensitivities are not supported "
                    "(table functions are not differentiated)"
                )
            elif construct := unsupported_expr_construct(text):
                out[name] = f"uses unsupported construct: {construct}"
        return out

    def as_given(self, text: str) -> str:
        """``text`` in the given model's words (:meth:`bngsim._held.HeldModel.as_given`)."""
        return self.held.as_given(text, self.source._core)

    def _named(self, message: str, start: Sequence[float]) -> str:
        """``message`` with each branch slot named by its switch, and the
        branches the run starts on (``start``) listed where it names them."""

        def switch(k: int) -> str:
            s = self.held.table[self.slots[k].switch]
            return f"switch {s.id}, {s.construct} in {s.where} {s.owner!r},"

        def name(m: re.Match) -> str:
            k = int(m.group(1))
            if not 0 <= k < len(self.slots):
                return m.group(0)
            return switch(k)[: -1 if m.group(2) else None] + m.group(2)

        out = re.sub(r"branch slot (\d+)([,.;:)]?)", name, message)
        if start:
            listed = ", ".join(f"{switch(k)} = {v:.17g}" for k, v in enumerate(start[:_NAMED]))
            if len(start) > _NAMED:
                listed += f", and {len(start) - _NAMED} more"
            out = out.replace("the run starts on", f"the run starts on ({listed})", 1)
        return out


#: The refusals of a run whose messages name branch slots.
_NAMES_SWITCHES = frozenset(
    {
        "held.slide",
        "sens.refused_during_run",
        "sens.refused_for_parameters",
        "solver.branch_not_finite",
        "solver.branch_not_unique",
        "solver.branches_not_settled",
        "solver.chattering",
        "solver.slide_not_unique",
    }
)

#: A march's rows, for its plans: it has none.
_NO_ROWS = _Rows(SimpleNamespace(t_start=0.0, t_end=0.0, n_points=0, sample_times=[math.nan]))


def refuses_by_name(e: BngsimError) -> bool:
    """Whether ``e``, which a steady-state solve raised, refuses the model or
    what was asked of it, and is no failure of the solver's."""
    return e.code in _NAMES_SWITCHES or e.code.startswith(("held.", "sens."))


#: The plan worked out in full, which ``BNGSIM_HELD_CHECK_REPLANS`` checks a
#: kept plan's replan against: the method itself, past any wrapper on it.
_WORK_OUT = HeldEngine._work_out


def _slots_crossed(table, slots, core, copies) -> dict[int, tuple[int, ...]]:
    """By switch, the slots its crossings can change: its own, each slot
    whose switch's expression holds it, and each slot whose switch's
    expression reads the function or derived parameter that holds it, those
    it reads followed. A truth read off an ``if`` (SBML's nested
    ``piecewise``), or off a function that holds one (``if(g(), k1, 0)``
    with ``g() = if(time() > c, 1, 0)``), holds its value until a switch
    inside it crosses, where nothing of its own crosses: the schedule places
    no crossing of its own for it. ``core`` is the model the table was read
    off. ``copies``: by switch that is another's condition written again, that
    other one, which has the crossings of both here."""
    from ._expr_tree import Call, Sym
    from ._held_roots import walk_once
    from ._switch_table import ModelText, _Model

    model = _Model(ModelText.of(core))

    def bodies_read(tree) -> set[str]:
        """The functions and derived parameters ``tree`` reads, those they
        read followed."""
        seen: set[str] = set()
        todo = [n.name for n in walk_once(tree) if isinstance(n, (Sym, Call))]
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
                on = out.setdefault(copies.get(s.id, s.id), [])
                if k not in on:
                    on.append(k)
    return {sid: tuple(ks) for sid, ks in out.items()}


def _schedule_of(model: Model, table):
    """The crossing schedule of ``model``, whose switch table is ``table``.
    Unbracketable time/clock switches (``form == 'root_on_t'``) are routed to
    the rootfinder by :func:`bngsim._held_roots.root_tables` (contract D11 (a))."""
    from ._crossing_schedule import crossing_schedule

    return crossing_schedule(model, table=table)


def _root_tables(core, held, schedule, slots_of) -> RootTables:
    """:func:`bngsim._held_roots.root_tables`, which only a held run needs: ``import bngsim``
    reads this module, and need not read that one."""
    from ._held_roots import root_tables

    return root_tables(core, held, schedule, slots_of)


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
    from ._held_roots import walk_once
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
        for node in walk_once(tree):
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


def _attachment(core) -> list[bool]:
    """Which of ``core``'s parameters follow their expressions, as it is now."""
    return list(core.param_is_expression)


def _note_the_runs_clock(e: BaseException, origin: float) -> None:
    """Adds a note to ``e``, of a run on its own clock that starts at ``origin``
    (``HeldEngine._own_clock``), where its message names a time: what to add to it."""
    if origin and isinstance(e, BngsimError) and e.args:
        e.args = (_core._on_the_runs_clock(str(e.args[0]), origin), *e.args[1:])


def _refuse_so_far_out(t0: float, t1: float) -> None:
    """Refuses a run of a model with a switch or an event on the clock it is given where that is
    too coarse to place one (:data:`_TOO_FAR_OUT`). From 1e15, where the doubles are 0.125 apart,
    a switch 5 after the start was one on the start, and a decay it was to end at 5 never began."""
    span, far = t1 - t0, max(abs(t0), abs(t1))
    near = 100.0 * math.ulp(1.0) * far
    if far >= _TOO_FAR_OUT[0] and span > 0.0 and near > _TOO_FAR_OUT[1] * span:
        raise UsageError(
            f"This run starts at t = {t0!r} and lasts {span:g}. The doubles there are "
            f"{math.ulp(far):.3g} apart, and the solver takes two times within {near:.2g} of each "
            "other as one. That is too coarse to place a switch or an event of this model in so "
            "short a run. Start the run nearer t = 0, with the offset written into the model.",
            code="usage.span_out_of_reach",
        )


def _timed_out(limit: float, spent: float) -> SimulationTimeout:
    """The timeout of a held run that spent ``spent`` seconds of ``limit``,
    in the words the previous engine gives it."""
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


def up_to_date(sim: Any) -> HeldEngine | RulesAlone:
    """The engine of *sim*, made again where :meth:`Model.add_table_function` has given one of the
    model's tables new data: a Simulator made before the call reads it from then on."""
    if sim._held.outdated():
        sim._make_the_copy_again()
    return sim._held


@contextlib.contextmanager
def on_the_copy(sim: Any, *, carry: bool = True) -> Iterator[None]:
    """*sim* reading the held copy for as long as this holds, and the model given again after it,
    raised or not. Between runs ``sim._model`` is the model given, so what sets, reads or saves
    where the simulation stands acts on it, as on any Simulator. ``carry`` first carries the
    model given into the copy; where *sim* is on the copy already, as within a run, nothing is
    done."""
    engine = sim._held
    given = sim._model
    if given is engine.model:
        yield
        return
    if carry:
        engine = up_to_date(sim)
        engine.sync_in()
    sim._model = engine.model
    try:
        with in_the_models_words(engine):
            yield
    finally:
        sim._model = given


@contextlib.contextmanager
def in_the_models_words(engine: Any) -> Iterator[None]:
    """What bngsim logs or raises while this holds, about the held copy of *engine*, in the words
    of the model given (:meth:`HeldEngine.as_given`)."""
    with _notices.said_with(engine.as_given):
        try:
            yield
        except BngsimError as e:
            e.args = tuple(engine.as_given(a) if isinstance(a, str) else a for a in e.args)
            raise


def of_the_copy(method: Any, *, carry: bool = True) -> Any:
    """A method or a property of ``Simulator``, done on the held copy (:func:`on_the_copy`)."""
    if isinstance(method, property):
        name = method.fget.__name__  # type: ignore[union-attr]

        def value(self):
            with on_the_copy(self, carry=carry):
                return _as_it_is_now(self, name)

        _notices.WRAPPER_CODES.add(value.__code__)
        return property(value, doc=method.__doc__)

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with on_the_copy(self, carry=carry):
            return _as_it_is_now(self, method.__name__)(*args, **kwargs)

    _notices.WRAPPER_CODES.add(wrapper.__code__)  # type: ignore[attr-defined]
    return wrapper


def _as_it_is_now(self, name: str):
    """``Simulator``'s own ``name``, for the Simulator ``self``. It is looked up at each call, so
    that a test which puts its own ``run`` on ``bngsim.Simulator`` has it called on either
    engine."""
    from ._simulator import HeldSimulator

    return getattr(super(HeldSimulator, self), name)


def synced(run):
    """``Simulator.run`` on the held engine: the model given carried into the
    held copy before it, and the held copy's end left on the model after it,
    raised or returned."""

    @functools.wraps(run)
    def wrapper(self, *args, **kwargs):
        with on_the_copy(self):
            try:
                result = _as_it_is_now(self, run.__name__)(*args, **kwargs)
            except StopConditionMet:
                self._held.sync_out()
                self._held.leave_the_functions()
                raise
            except BaseException:
                self._held.sync_out()
                raise
            self._held.sync_out()
            self._held.leave_the_functions()
        return result

    _notices.WRAPPER_CODES.add(wrapper.__code__)
    return wrapper


def on_runners(call):
    """A call of ``Simulator`` that runs rows on Simulators of their own threads
    (``HeldSimulator._row_runner``)."""

    @functools.wraps(call)
    def wrapper(self, *args, **kwargs):
        up_to_date(self)
        return _as_it_is_now(self, call.__name__)(*args, **kwargs)

    _notices.WRAPPER_CODES.add(wrapper.__code__)
    return wrapper
