"""A held run's plan, kept between the fires that move it (issue #2409).

A fire that moves the crossing schedule has the run work its plan out again
(contract G7 step 7). Worked out over the whole rest of the run each time, a
run whose events fire F times did work that grew as F², and BIOMD0000000408
ran 50 times slower held than on the previous engine. The run keeps its plan
instead (:class:`KeptPlan`) and works out again only what a fire changes. A
track here is the crossings of one slot, or of one event line (an event's
trigger, or a trigger slot's line):

- from the fire to the run's end, each track one of whose switches the fire
  moves (``CrossingSchedule.event_moves``), and each that reads a counter
  clock with a rate other than 0, which a full replan starts again from where
  the run has integrated it, so its crossings move by a rounding (#2383);
- near the fire, each track with a crossing or a stop within one instant of
  it (the start of the plan reads them): from the fire to the first crossing
  whose next piece has a double inside it. Past that crossing a track's sides
  and stops read nothing of where the plan started: a piece's side is read
  inside it, and only a piece a double wide reads the one before. (An event
  that stands true after it fires has no stop held at its first crossing
  after the fire, #2386; that crossing can only be the one it fired at, seen
  again from a clock the integrator moved, and its line reads that clock, so
  it is worked out in full, above.)
- each slot with a crossing on an instant an event line moved to or from,
  where a row reads the slot as the event does (#2388);
- the parts of the plan that join tracks at an instant: an event held at its
  crossing (#2386), the NaN τ of a fire moved past its crossing, a trigger
  slot's line, and the trigger slots' sides at the start. These are worked out
  by the plan's own code (``_held_plan.Planner``), over the instants anything
  above changed.

The run has the rest of the plan already, and is handed only those instants,
and the times it has one at and is to have none (issue #2435).

Where the fires move every track, keeping the plan saves nothing, and on a
small plan costs more than working it out again: that replan works out all of
it and keeps nothing, and the next one keeps it anew.

The plan the run then has is the one a full replan gives, the same doubles. With
``BNGSIM_HELD_CHECK_REPLANS=1`` each replan is worked out both ways and the
two compared, field by field (:func:`compare`), and what the run keeps of its
plan after the fire with what a full replan would keep (:func:`compare_kept`).
"""

from __future__ import annotations

import math
import os
import struct
from bisect import bisect_left, bisect_right, insort
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._held_plan import (
    _READ_AT,
    NO_LINE_CROSSINGS,
    NO_SLOT_CROSSINGS,
    Entries,
    LineCrossings,
    SlotCrossings,
    _reach,
    _same_instant,
)

#: Whether a run keeps its plan between fires. Off, each fire that moves the
#: schedule works out the rest of the run again, as before issue #2409.
KEEP = True

#: The environment variable that has each replan worked out both ways and
#: compared (``1``).
CHECK_ENV = "BNGSIM_HELD_CHECK_REPLANS"

_INF = math.inf


def checking() -> bool:
    """Whether ``BNGSIM_HELD_CHECK_REPLANS`` asks for each replan to be
    checked against a full one."""
    return os.environ.get(CHECK_ENV, "") not in ("", "0")


def _window(t_now: float, moving, y) -> float:
    """How far a crossing can lie from ``t_now`` and still be within one
    instant of it, by the time or by each counter clock of ``moving``: where a
    replan that starts at ``t_now`` reads the crossing as on its start."""
    delta = 2.0 * _reach(t_now)
    if moving:
        delta = max(delta, 2.0 * min(_reach(y[i]) / abs(r) for i, r in moving))
    return delta


def _wide(a: float, b: float) -> bool:
    """Whether the piece ``(a, b)`` has a point the plan reads a side at
    inside it (:data:`_READ_AT`): its side is read there, and not
    carried from the piece before."""
    return any(a < a + (b - a) * f < b for f in _READ_AT)


def _line(ei: int) -> int:
    """An event line's key in :attr:`KeptPlan.ix`; a slot's is its index."""
    return -1 - ei


class KeptPlan:
    """A held run's plan between fires, by track, as the plan works it out
    before it joins the tracks at their instants (``_held_plan.Planner``):
    each track's crossings, each slot's flips and row reads, each line's stops,
    by time and in the order a full plan lists them. One run keeps one, from its
    first replan to its end."""

    # Each slot's crossings and each line's, and the times each has entries at.
    slots: list[SlotCrossings]
    lines: list[LineCrossings]
    slot_at: list[list[float]]
    line_at: list[list[float]]
    # The entries by time, as the plan works them out before it joins them.
    flips: dict[float, list]
    row_reads: dict[float, list]
    stops: dict[float, list]
    held: dict[float, list]
    moved: dict[float, list]
    # Which tracks have a crossing or an entry at each time, and those times
    # in order; the slots that cross at each time; how many lines cross there.
    ix: dict[float, dict[int, int]]
    ix_keys: list[float]
    slot_cross: dict[float, set[int]]
    line_count: dict[float, int]
    # What the model gives: its events, trigger slots' lines, which switches
    # each slot, line and clock is read by, and which lines are scheduled.
    line_of: Mapping[int, Sequence[int]]
    slots_of: Mapping[int, Sequence[int]]
    scheduled: Sequence[bool]
    slot_switches: dict[int, set[int]]
    line_switches: dict[int, set[int]]
    clock_switches: dict[int, set[int]]
    # Where one instant of the last replan's start reaches to (:func:`_window`):
    # a kept crossing up to there read that start, so the next replan works it
    # out again from its own. (That replan worked out again each crossing
    # within one instant of the start before, so no earlier start matters.)
    reach_end: float
    # The events that stood true after the last replan's batch (``standing``):
    # the first crossing of each one's line after the start keeps no stop held
    # at it, so the next replan works it out again.
    standing: frozenset[int]
    crossing_slots: frozenset[int]
    n_lines: int
    # No slot crosses after this and keeps its value there (:mod:`bngsim._held_timers`).
    keeps_value_at: float

    def __init__(self) -> None:
        self.key: tuple | None = None
        self.checking = checking()
        #: How many replans were checked against a full one.
        self.checked = 0
        #: The instants the run has after the last replan, by time: kept only to check them.
        self.instants: dict[float, Any] = {}
        #: The run's stops at smooth pulses, from its plan or the last replan: kept only to check
        #: them.
        self.pulses: list[float] | None = None
        #: The crossings it passes over, by line and time: kept only to check it.
        self.passed: frozenset[tuple[int, float]] = frozenset()
        self.learned = False

    def focus(self, eng, t_now, t_end, y, fired_events, columns, n_ic, moving, standing):
        """What the replan at ``t_now`` after ``fired_events`` works out: what
        those fires change, or all of it, kept, where nothing is kept yet.
        ``None`` where they change every track: the replan works out all of
        it, as without a kept plan, and keeps nothing, for a small plan pays
        more to keep than to work out again; the next replan keeps it anew.
        (Checking, it keeps the plan all the same, so each replan after the
        run's first is one checked.)"""
        self._learn(eng)
        moved = _Moved(self, eng, fired_events, moving)
        if moved.everything and not self.checking:
            self.key = None
            return None
        key = (float(t_end), tuple(columns), int(n_ic))
        t_now = float(t_now)
        delta = _window(t_now, moving, y)
        if self.key != key:
            plan: _Focus = _Capture(self, eng, key, t_now)
        else:
            plan = _Update(self, eng, t_now, moved, delta, standing)
        self.reach_end = t_now + delta
        self.standing = standing
        return plan

    def capture(self, eng, t_now, t_end, columns, n_ic):
        """A replan at ``t_now`` worked out in full, and kept."""
        self._learn(eng)
        return _Capture(self, eng, (float(t_end), tuple(columns), int(n_ic)), t_now)

    def _learn(self, eng) -> None:
        """What the model gives, once per run: its lines, which switches each
        slot, line and clock is read by, and which lines are scheduled."""
        if self.learned:
            return
        self.line_of = eng._lines.of_switch
        self.slots_of = eng._slots_of
        self.scheduled = eng._lines.scheduled
        self.slot_switches = {}
        for sid, ks in eng._slots_of.items():
            for k in ks:
                self.slot_switches.setdefault(k, set()).add(sid)
        self.line_switches = {}
        for sid, eis in self.line_of.items():
            for ei in eis:
                self.line_switches.setdefault(ei, set()).add(sid)
        self.clock_switches = {}
        for sid, sw in enumerate(eng.held.table):
            for c in sw.clocks if sid not in eng.held.copies else ():
                self.clock_switches.setdefault(int(c), set()).add(sid)
        #: The slots a replan works out crossings of, less those it always
        #: works out (the trigger slots); and how many lines it has.
        self.crossing_slots = (
            frozenset(range(len(eng.slots))) - eng._tables.rooted_slots - eng._trigger_slots
        )
        self.n_lines = len(self.scheduled)
        self.learned = True

    # ── The index of the times each track has a crossing or an entry at ───

    def _ix_add(self, t: float, track: int) -> None:
        d = self.ix.get(t)
        if d is None:
            self.ix[t] = {track: 1}
            insort(self.ix_keys, t)
        else:
            d[track] = d.get(track, 0) + 1

    def _ix_del(self, t: float, track: int) -> None:
        d = self.ix[t]
        c = d[track] - 1
        if c:
            d[track] = c
            return
        del d[track]
        if not d:
            del self.ix[t]
            del self.ix_keys[bisect_left(self.ix_keys, t)]

    def _near(self, lo: float, hi: float) -> set[int]:
        keys = self.ix_keys
        out: set[int] = set()
        i = bisect_left(keys, lo)
        while i < len(keys) and keys[i] <= hi:
            out.update(self.ix[keys[i]])
            i += 1
        return out

    # ── Entries ─────────────────────────────────────────────────────────────

    def _drop_slot(self, k: int, cut: float, touched: set[float]) -> None:
        """Slot ``k``'s flips and row reads at times up to ``cut``."""
        at = self.slot_at[k]
        i = bisect_right(at, cut)
        for t in at[:i]:
            for d in (self.flips, self.row_reads):
                lst = d.get(t)
                if lst is not None:
                    kept = [e for e in lst if e[0] != k]
                    if kept:
                        d[t] = kept
                    else:
                        del d[t]
            touched.add(t)
            self._ix_del(t, k)
        del at[:i]

    def _drop_line(self, ei: int, cut: float, touched: set[float]) -> None:
        """Line ``ei``'s stops at times up to ``cut``."""
        at = self.line_at[ei]
        i = bisect_right(at, cut)
        for t in at[:i]:
            for d in (self.stops, self.held):
                lst = d.get(t)
                if lst is not None:
                    kept = [s for s in lst if s.event_idx != ei]
                    if kept:
                        d[t] = kept
                    else:
                        del d[t]
            lst = self.moved.get(t)
            if lst is not None:
                kept_m = [e for e in lst if e[0].event_idx != ei]
                if kept_m:
                    self.moved[t] = kept_m
                else:
                    del self.moved[t]
            touched.add(t)
            self._ix_del(t, _line(ei))
        del at[:i]

    def _add_entries(self, new: Entries) -> set[float]:
        """The entries a plan worked out, into the kept ones, each in its
        place at its time; the times they are at."""
        s_new: dict[int, set[float]] = {}
        e_new: dict[int, set[float]] = {}
        by_k = lambda e: e[0]  # noqa: E731
        by_ei = lambda s: s.event_idx  # noqa: E731
        for d_from, d_to in ((new.flips, self.flips), (new.row_reads, self.row_reads)):
            for t, lst in d_from.items():
                for e in lst:
                    insort(d_to.setdefault(t, []), e, key=by_k)
                    s_new.setdefault(e[0], set()).add(t)
        for t, stops in new.stops.items():
            for st in stops:
                insort(self.stops.setdefault(t, []), st, key=by_ei)
                e_new.setdefault(st.event_idx, set()).add(t)
        for t, st in new.held:
            insort(self.held.setdefault(t, []), st, key=by_ei)
            e_new.setdefault(st.event_idx, set()).add(t)
        for t, st in new.moved:
            insort(self.moved.setdefault(t, []), (st, list(st.tau)), key=lambda e: e[0].event_idx)
            e_new.setdefault(st.event_idx, set()).add(t)
        out: set[float] = set()
        for k, ts in s_new.items():
            fresh = sorted(ts)
            self.slot_at[k][:0] = fresh
            for t in fresh:
                self._ix_add(t, k)
            out.update(fresh)
        for ei, ts in e_new.items():
            fresh = sorted(ts)
            self.line_at[ei][:0] = fresh
            for t in fresh:
                self._ix_add(t, _line(ei))
            out.update(fresh)
        return out

    # ── Crossings ───────────────────────────────────────────────────────────

    def _set_slot_crossings(self, k: int, new: SlotCrossings) -> None:
        for t in self.slots[k].times:
            self._ix_del(t, k)
            c = self.slot_cross[t]
            c.discard(k)
            if not c:
                del self.slot_cross[t]
        self.slots[k] = new
        for t in new.times:
            self._ix_add(t, k)
            self.slot_cross.setdefault(t, set()).add(k)

    def _set_line_crossings(self, ei: int, new: LineCrossings, changed: set[float]) -> None:
        """Line ``ei``'s crossings, and in ``changed`` each time some line crosses at now and none
        did, or the other way round."""
        count = self.line_count
        for t in self.lines[ei].times:
            self._ix_del(t, _line(ei))
            c = count[t] - 1
            if c:
                count[t] = c
            else:
                del count[t]
                changed.symmetric_difference_update((t,))
        self.lines[ei] = new
        for t in new.times:
            self._ix_add(t, _line(ei))
            c = count.get(t, 0)
            count[t] = c + 1
            if not c:
                changed.symmetric_difference_update((t,))

    def note_kept_values(self, times) -> None:
        """Has :attr:`keeps_value_at` take in the crossings at ``times``, just worked out."""
        still = [t for t in times if t in self.slot_cross and t not in self.flips]
        self.keeps_value_at = max(self.keeps_value_at, *still, -_INF)

    # ── The run's instants ──────────────────────────────────────────────────

    def handed(self, t_now: float, plan: _Focus) -> None:
        """Has :attr:`instants` follow what the replan at ``t_now`` hands the run, as the run's
        own do (``HeldRescheduleResult``)."""
        now = {} if plan.full else {t: x for t, x in self.instants.items() if t > t_now}
        for t in plan.gone:
            now.pop(t, None)
        now.update((x.t, x) for x in plan.result)
        self.instants = now


class _Moved:
    """The tracks the fires at ``t_now`` move, which a replan works out again
    in full: each one of whose switches a fire moves
    (``CrossingSchedule.event_moves``), and each that reads a counter clock
    with a rate other than 0 (``moving``, :func:`bngsim._held_plan.moving_clocks`)."""

    def __init__(self, kp: KeptPlan, eng, fired_events, moving) -> None:
        moved_sw: set[int] = set()
        moves = eng.schedule.event_moves
        for f in fired_events:
            if 0 <= f < len(moves):
                moved_sw.update(moves[f].switches)
        for i, _ in moving:
            moved_sw.update(kp.clock_switches.get(i, ()))
        self.slots: set[int] = set()
        self.lines: set[int] = set()
        for sid in moved_sw:
            self.slots.update(kp.slots_of.get(sid, ()))
            self.lines.update(kp.line_of.get(sid, ()))
        #: Whether they are all of the tracks.
        self.everything = len(self.lines) == kp.n_lines and kp.crossing_slots <= self.slots


class _Focus:
    """What a replan works out (``Planner``'s ``focus``)."""

    #: Whether the replan works out everything, as without a kept plan.
    full = False
    #: The switches the schedule is evaluated for; ``None`` for all.
    switch_ids: frozenset[int] | None = None
    #: The slots and lines worked out; ``None`` for all.
    slots: set[int] | None = None
    lines: set[int] | None = None
    #: The lines a fire moved.
    r_lines: set[int]

    def __init__(self, kept: KeptPlan, eng, t_now: float) -> None:
        self.kept = kept
        self.eng = eng
        self.t_now = float(t_now)
        #: Where the last piece of a slot or line worked out near the fire
        #: ends: at the kept crossing after it.
        self.bound: dict[int, float] = {}
        self.bound_ev: dict[int, float] = {}
        #: The instants after the fire it worked out, for the run; and the times that may have had
        #: one, and have none now.
        self.result: list = []
        self.gone: list[float] = []

    def passed_over(self, passed) -> None:
        """Takes the crossings of the lines worked out in full that the plan passes over."""
        lines = None if self.full else self.r_lines
        kept = (e for e in self.kept.passed if lines is not None and e[0] not in lines)
        self.kept.passed = frozenset([*kept, *passed])

    def done(self, all_times, instants) -> None:
        """Takes the instants the plan has worked out, at ``all_times``."""
        self.result = instants
        if self.kept.checking:
            self.kept.handed(self.t_now, self)


class _Capture(_Focus):
    """The run's first replan: worked out in full, and kept."""

    full = True

    def __init__(self, kept: KeptPlan, eng, key, t_now) -> None:
        super().__init__(kept, eng, t_now)
        self.key = key

    def collected(self, slots: list[SlotCrossings], lines: list[LineCrossings]) -> None:
        kp = self.kept
        kp.slots = [NO_SLOT_CROSSINGS] * len(slots)
        kp.lines = [NO_LINE_CROSSINGS] * len(lines)
        kp.ix, kp.ix_keys = {}, []
        kp.slot_cross, kp.line_count = {}, {}
        for k, slot in enumerate(slots):
            kp._set_slot_crossings(k, slot)
        for ei, line in enumerate(lines):
            kp._set_line_crossings(ei, line, set())

    def seam(self, t_start: float, new: Entries) -> Entries:
        kp = self.kept
        kp.flips, kp.row_reads, kp.stops, kp.held, kp.moved = {}, {}, {}, {}, {}
        kp.slot_at = [[] for _ in kp.slots]
        kp.line_at = [[] for _ in kp.lines]
        kp._add_entries(new)
        return new

    def done(self, all_times, instants) -> None:
        super().done(all_times, instants)
        self.kept.key = self.key
        self.kept.keeps_value_at = -_INF
        self.kept.note_kept_values(self.kept.slot_cross)


class _Update(_Focus):
    """A replan of the kept plan: what the fires at ``t_now`` change."""

    def __init__(
        self, kept: KeptPlan, eng, t_now, moved: _Moved, delta: float, standing: frozenset[int]
    ) -> None:
        super().__init__(kept, eng, t_now)
        kp = kept
        t_now = self.t_now
        r_slots, r_lines = moved.slots, moved.lines
        # Within one instant of the fire (``delta``, :func:`_window`), and of
        # the last replan's start: a clock that moved slowly there may move
        # fast here, or not at all.
        hi = max(t_now + delta, kp.reach_end)
        near = kp._near(t_now - delta, hi)
        p_slots = {k for k in near if k >= 0} - r_slots
        p_lines = {-1 - k for k in near if k < 0} - r_lines
        # The first crossing after the start of the line of an event that
        # stands true after the batch, here or at the last replan: it keeps no
        # stop held at it from one and may from the other. (A delayed event's
        # is not near the fire it stands after.)
        p_lines |= (standing | kp.standing) - r_lines
        #: Each track's crossings worked out near the fire: a slice of the
        #: kept ones, and the last entry time it replaces.
        self.pre: dict[int, tuple[int, int, float]] = {}
        for k in p_slots:
            self._prefix(k, kp.slots[k].times, None, hi)
        for ei in p_lines:
            touch = kp.lines[ei].touch if kp.scheduled[ei] else None
            self._prefix(_line(ei), kp.lines[ei].times, touch, hi)
        sids: set[int] = set()
        for k in r_slots:
            sids.update(kp.slot_switches.get(k, ()))
        for ei in r_lines:
            sids.update(kp.line_switches.get(ei, ()))
        self.switch_ids = frozenset(sids)
        self.r_slots, self.r_lines = r_slots, r_lines
        self.p_slots, self.p_lines = p_slots, p_lines
        self.worked = r_slots | p_slots | set(eng._trigger_slots)
        self.slots = self.worked
        self.lines = r_lines | p_lines

    def _prefix(self, track: int, ts: Sequence[float], touch, hi: float) -> None:
        """The track's crossings from the fire to the first whose next piece
        is wide (:func:`_wide`), not a touch on a scheduled line (a touch
        carries the side before it), and past ``hi``."""
        t_now = self.t_now
        i0 = bisect_right(ts, t_now)
        m = max(i0, bisect_right(ts, hi) - 1)
        while m + 1 < len(ts) and not (
            _wide(ts[m], ts[m + 1]) and (touch is None or not touch[ts[m]])
        ):
            m += 1
        if i0 >= len(ts) or m + 1 >= len(ts):
            self.pre[track] = (i0, len(ts), _INF)
            return
        b = ts[m + 1]
        if track >= 0:
            self.pre[track] = (i0, m + 1, ts[m])
            self.bound[track] = b
        else:
            self.pre[track] = (i0, m + 1, math.nextafter(ts[m], _INF))
            self.bound_ev[-1 - track] = b

    def collected(self, slots: list[SlotCrossings], lines: list[LineCrossings]) -> None:
        """The crossings each track has: fresh, for one the fire moved, and those kept for each
        other; for one worked out near the fire, from the fire on to where that ends."""
        kp, eng, t_now = self.kept, self.eng, self.t_now
        changed: set[float] = set()
        for ei in self.r_lines:
            kp._set_line_crossings(ei, lines[ei], changed)
        # A row on a crossing an event line has moved to or from reads the
        # slot there as the event does (#2388): such a slot is worked out
        # again from the kept crossings.
        if eng._n_events and not eng._fires_anywhere and eng._rows is not None:
            for t in changed:
                if t > t_now:
                    for k in kp.slot_cross.get(t, ()):
                        if k not in self.r_slots:
                            self.p_slots.add(k)
                            self.worked.add(k)
                            ts = kp.slots[k].times
                            self.pre[k] = (bisect_right(ts, t_now), len(ts), _INF)
                            self.bound.pop(k, None)
        for k in self.r_slots:
            kp._set_slot_crossings(k, slots[k])
        slots[:] = kp.slots
        lines[:] = kp.lines
        for k in self.p_slots:
            slots[k] = kp.slots[k].part(*self.pre[k][:2])
        for ei in self.p_lines:
            lines[ei] = kp.lines[ei].part(*self.pre[_line(ei)][:2])

    def on_lines(self, ts_k: np.ndarray) -> np.ndarray:
        """Whether an event line has a crossing at each of ``ts_k``."""
        count = self.kept.line_count
        return np.fromiter((t in count for t in ts_k.tolist()), dtype=bool, count=len(ts_k))

    def seam(self, t_start: float, new: Entries) -> Entries:
        """The kept entries of the tracks worked out, replaced by theirs; the
        entries at each instant that changed, in the order a full plan lists
        them, for the plan to join and build its instants from."""
        kp = self.kept
        t_now = self.t_now
        touched: set[float] = set()
        for k in self.r_slots:
            kp._drop_slot(k, _INF, touched)
        for k in self.p_slots:
            kp._drop_slot(k, self.pre[k][2], touched)
        for ei in self.r_lines:
            kp._drop_line(ei, _INF, touched)
        for ei in self.p_lines:
            kp._drop_line(ei, self.pre[_line(ei)][2], touched)
        touched |= kp._add_entries(new)
        # The trigger slots' sides at the start are set a double after it.
        touched.add(math.nextafter(t_start, _INF))
        # A fire moved a double past its crossing reads the stops at the
        # crossing: the two instants are worked out together.
        todo = [t for t in touched if t > t_now]
        tset = set(todo)
        while todo:
            t = todo.pop()
            after, before = math.nextafter(t, _INF), math.nextafter(t, -_INF)
            for u, crossing in ((after, t), (before, before)):
                if crossing in kp.moved and u > t_now and u not in tset:
                    tset.add(u)
                    todo.append(u)
        self.touched = tset
        out = Entries()
        out.flips = {t: list(kp.flips[t]) for t in tset if t in kp.flips}
        out.stops = {t: list(kp.stops[t]) for t in tset if t in kp.stops}
        out.row_reads = {t: list(kp.row_reads[t]) for t in tset if t in kp.row_reads}
        # Each instant's held and moved stops, in the order of their events.
        out.held = [(t, st) for t in tset for st in kp.held.get(t, ())]
        for t in tset:
            for st, raw in kp.moved.get(t, ()):
                st.tau = raw
                out.moved.append((t, st))
        return out

    def done(self, all_times, instants) -> None:
        self.gone = sorted(self.touched.difference(all_times))
        super().done(all_times, instants)
        kp = self.kept
        kp.note_kept_values(self.touched)
        for k in self.r_slots:
            kp.note_kept_values(kp.slots[k].times)


# ── Check mode ──────────────────────────────────────────────────────────────


def _bits(x: float) -> Any:
    x = float(x)
    return "nan" if math.isnan(x) else struct.pack("<d", x)


def _flip(f) -> tuple:
    return (
        int(f.slot),
        _bits(f.value),
        bool(f.in_rhs),
        tuple(map(_bits, f.tau)),
        tuple(map(_bits, f.moves)),
        int(f.rounding),
    )


def _stop(s) -> tuple:
    return (
        int(s.event_idx),
        bool(s.touch),
        bool(s.strict),
        bool(s.reads_state),
        bool(s.fires_after),
        tuple(map(_bits, s.tau)),
        bool(s.moved_from_crossing),
        bool(s.stays),
    )


def _instant(x) -> tuple:
    return (
        _bits(x.t),
        tuple(map(_flip, x.flips)),
        bool(x.lands_clocks),
        tuple(map(_stop, x.event_stops)),
        tuple(map(_flip, x.row_flips)),
    )


def _clocks(c) -> tuple:
    return (
        _bits(c.t_start),
        tuple(int(i) for i in c.species),
        tuple(map(_bits, c.start)),
        tuple(map(_bits, c.rates)),
    )


def compare_stops(t_now: float, keep: KeptPlan, kept, full, exact: bool) -> None:
    """Raise where the stops at smooth pulses the run has after the replan ``kept`` are not those
    of a full one: their number alone, where they go by a clock and are not ``exact``. A full
    plan may then list again the stop the run is at, a rounding later."""
    had, keep.pulses = keep.pulses, list(full.stops)
    if kept.same_stops and had is not None:
        has = [t for t in had if t > t_now]
    else:
        has = list(kept.stops) if not kept.same_stops else keep.pulses
    ahead = [sum(not _same_instant(t, t_now) for t in at) for at in (has, keep.pulses)]
    if ahead[0] != ahead[1] or (exact and has != keep.pulses):
        raise RuntimeError(
            f"held replan at t = {t_now!r}: the run's stops at smooth pulses differ from a full "
            f"replan's: {has!r}, full {keep.pulses!r}"
        )


def compare(t_now: float, kept, instants, full) -> None:
    """Raise where the replan the kept plan gives differs from a full one in
    any field, naming the first difference. ``instants``: those the run has
    after it (:attr:`KeptPlan.instants`), of which it hands over a part."""
    parts = (
        ("immediate flips", lambda r: tuple(map(_flip, r.immediate_flips))),
        ("row flips", lambda r: tuple(map(_flip, r.row_flips))),
        ("clocks", lambda r: _clocks(r.clocks)),
        ("jumps at its start", lambda r: tuple(map(_flip, r.start_jumps))),
        ("triggers at its start", lambda r: r.start_triggers),
    )
    for name, read in parts:
        a, b = read(kept), read(full)
        if a != b:
            raise RuntimeError(
                f"held replan at t = {t_now!r}: the kept plan's {name} differ from a full "
                f"replan's: kept {a!r}, full {b!r}"
            )
    of_full = full.instants
    ia = [_instant(x) for x in instants]
    ib = [_instant(x) for x in of_full]
    if ia == ib:
        return
    for i, (u, v) in enumerate(zip(ia, ib, strict=False)):
        if u != v:
            raise RuntimeError(
                f"held replan at t = {t_now!r}: instant {i} of the kept plan differs from a "
                f"full replan's: kept {instants[i].t!r} {u!r}, full "
                f"{of_full[i].t!r} {v!r}"
            )
    raise RuntimeError(
        f"held replan at t = {t_now!r}: the kept plan has {len(ia)} instants, a full replan "
        f"{len(ib)}; first extra at t = "
        f"{(instants if len(ia) > len(ib) else of_full)[min(len(ia), len(ib))].t!r}"
    )


def compare_kept(t_now: float, kept: KeptPlan, fresh: KeptPlan) -> None:
    """Raise where what the run keeps of its plan after ``t_now`` differs from
    what a plan worked out in full there keeps (``fresh``): each track's
    crossings, each entry by time, and the index of both. A stale entry here
    has not changed the run yet, but would at a later fire."""

    def after(d: dict, read) -> dict:
        return {_bits(t): tuple(map(read, v)) for t, v in d.items() if t > t_now}

    def crossings(tracks: Sequence[SlotCrossings] | Sequence[LineCrossings]) -> list:
        return [tuple(_bits(t) for t in track.times if t > t_now) for track in tracks]

    def pair(e) -> tuple:
        return (int(e[0]), _bits(e[1]))

    def moved(e) -> tuple:
        return (_stop(e[0]), tuple(map(_bits, e[1])))

    parts = (
        ("slot crossings", lambda p: crossings(p.slots)),
        ("line crossings", lambda p: crossings(p.lines)),
        ("flips", lambda p: after(p.flips, pair)),
        ("row reads", lambda p: after(p.row_reads, pair)),
        ("event stops", lambda p: after(p.stops, _stop)),
        ("stops held at their crossings", lambda p: after(p.held, _stop)),
        ("fires moved past their crossings", lambda p: after(p.moved, moved)),
        ("index", lambda p: {_bits(t): d for t, d in p.ix.items() if t > t_now}),
        ("slots crossing", lambda p: {_bits(t): c for t, c in p.slot_cross.items() if t > t_now}),
        ("lines crossing", lambda p: {_bits(t): c for t, c in p.line_count.items() if t > t_now}),
    )
    for name, read in parts:
        a, b = read(kept), read(fresh)
        if a != b:
            raise RuntimeError(
                f"held replan at t = {t_now!r}: the kept plan's {name} after it differ from "
                f"those of a plan worked out in full there: kept {a!r}, full {b!r}"
            )
