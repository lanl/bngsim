"""The event triggers whose stops a held run places itself after a fire (issue #2477).

A fire that moves a trigger's crossings has the run ask for its plan again
(contract G7 step 7; :mod:`bngsim._held_replan`). BIOMD0000000408 has two events
that set the very time their triggers count from, ``last = time``, a thousand
times in each unit of time, and asking for the plan was 80% of its run.

There the plan has little to work out: ``time - last > period`` crosses once, at
``last + period``. So the run has each such trigger from the start, with the
formula of the time each of its comparisons crosses at
(``HeldTimer``), and puts its stops where the plan would
(``CvodeSimulator::Impl::HeldTimers``). It asks for the plan as before
wherever a crossing is too close to anything else in the plan for that:
``StopSchedule::place_timers`` lists the cases.

With ``BNGSIM_HELD_CHECK_REPLANS=1`` the run asks each time, and compares the
stops it would have placed with the plan's, field by field.
"""

from __future__ import annotations

from . import _bngsim_core as _core
from ._expr_tree import Arith, If, Node, Num, to_exprtk

#: Whether a run places such triggers itself. Off, it asks for its plan at every fire that moves
#: one.
PLACE = True

#: Whether a run whose replans are checked (``BNGSIM_HELD_CHECK_REPLANS``) asks for each one. Off,
#: it places what it can, and the replans after that are checked.
COMPARE = True


def timers(eng) -> list:
    """The triggers of the model of ``eng`` (``HeldEngine``) that a run can place itself."""
    schedule, meta, lines = eng.schedule, eng._tables.event_meta, eng._lines
    movers = [m for m in meta if m.moves_schedule]
    moved = {ei for m in movers for ei in m.moved_triggers}
    if not moved:
        return []
    # Where nothing is on the schedule, as with triggers that read only what events write, a plan
    # works out nothing, and the run keeps none (Planner.plan).
    if not eng.has_turns:
        return []
    # A clock that counts has every plan start again from where the run has integrated it, which
    # moves each crossing it has by a rounding.
    counts = any(clock.made for clock in schedule.clocks.values())
    # What a trigger is held at on its crossing hangs on where the run may ask for its plan again,
    # which is anywhere with these (Planner._may_replan_at).
    anywhere = any(not m.is_scheduled for m in movers) or any(
        meta[ei].moves_schedule for ei in eng._delayed
    )
    if counts or anywhere or schedule.has_pulse_stops or eng._trigger_slots:
        return []
    switches = {sw.switch_id: sw for sw in schedule.switches}
    found = []
    for ei in sorted(moved):
        if not lines.scheduled[ei]:
            continue
        read = [
            switches[sid] for sid, on in lines.of_switch.items() if ei in on and sid in switches
        ]
        if all(_crosses_by_formula(sw) for sw in read):
            terms = [(term, sw.holds in (">", "<")) for sw in read for term in sw.terms]
            found.append(
                _core.HeldTimer(
                    ei,
                    eng.held.event_probe_texts[ei],
                    [_crosses_at(term) for term, _ in terms],
                    [strict for _, strict in terms],
                )
            )
    return found


def _crosses_at(term) -> str:
    """The time of ``term`` where its guard holds, and no time where it does not."""
    never: Node = Arith("/", Num("1"), Num("0"))
    return to_exprtk(term.time if term.guard is None else If(term.guard, term.time, never))


def _crosses_by_formula(sw) -> bool:
    """Whether each crossing of the switch ``sw`` of the schedule is at a time a formula gives."""
    if sw.form == "constant":
        return True
    others = sw.periodic or sw.trig_int or sw.nested_floor or sw.sub_periodic or sw.numerical
    return (
        sw.form == "closed"
        and not others
        and sw.turns is None
        and not any(term.touch for term in sw.terms)
    )


def may_place(eng, t_now: float, standing, keep, kept_all: bool) -> bool:
    """Whether the run may place its timers itself at the fires after the replan at ``t_now``,
    which left the events of ``standing`` true. ``keep``: the run's plan between fires
    (:class:`bngsim._held_replan.KeptPlan`); ``kept_all``: whether it has this replan's."""
    if not PLACE or not eng._timers:
        return False
    if not kept_all:
        return not (standing or keep.crossing_slots)
    # The first crossing of an event that stands true has no stop held at it after this fire, and
    # may have one after the next. A slot can cross at a time and keep its value: the run has no
    # stop there, and does not know the time.
    crosses = any(
        times and times[-1] > t_now for times in (keep.lines[ei].times for ei in standing)
    )
    return not crosses and keep.keeps_value_at <= t_now
