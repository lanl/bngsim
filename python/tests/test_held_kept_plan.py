"""The held engine keeps its plan between fires (#2409).

A fire that moves the crossing schedule has the run plan the rest of itself
again (contract G7 step 7). Planned over the whole rest of the run at each
fire, a run whose events fire F times did work that grew as F²:
BIOMD0000000408 ran 50 times slower held than on the previous engine. The run now
keeps its plan and works out again only what a fire changes
(``bngsim._held_replan``).

Two things are checked here:

- the kept plan is the plan a full replan gives, the same doubles. With
  ``BNGSIM_HELD_CHECK_REPLANS=1`` each replan is worked out both ways and the
  two compared field by field, and what the run keeps of its plan with what a
  full replan would keep; each model below runs that way, and its rows must
  match a run that plans in full at each fire, bit for bit;
- where a fire moves every track, the run works its plan out in full and
  keeps nothing, and keeps it anew at the next fire that moves only some; run
  as shipped, it gives the rows a full replan at each fire gives;
- the planning work grows with the fires, not with their square. It is
  counted (the crossings the schedule works out, and the times the plan reads
  the probes at), not timed.

A replan hands the run only the instants it changed, and where the moving
clocks stand once rather than at each of them; and a fire that changes nothing
the plan reads has the run plan nothing (#2435). That work is counted too.
"""

from __future__ import annotations

import math
from pathlib import Path

import bngsim
import numpy as np
import pytest

_EVENTS_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "sbml_events"

#: Small models whose events move the schedule, each with its end time. Each
#: covers a part of what a replan works out again.
_MODELS = {
    # A fire moves the clock its own trigger and a rate law read (the shape
    # of BIOMD0000000408's pulses), beside time switches it does not move.
    "moved_clock": (
        "species X, Y, Z; X = 5; Y = 0; Z = 0; var last = 0; step = 0.7\n"
        "J0: X -> ; 0.3*X\n"
        "J1: -> Y; piecewise(1, time - last > 0.3, 0)\n"
        "J2: -> Z; piecewise(1, time >= 2.5, 0) + piecewise(2, time >= 6.1, 0)\n"
        "E1: at (time - last >= step): X = X + 2, last = time\n",
        10.0,
    ),
    # A periodic trigger whose fires write a parameter only a rate law's
    # switch reads (the shape of MODEL1108260014), beside a second event that
    # moves nothing the plan reads.
    "periodic_trigger": (
        "species X, Y; X = 1; Y = 0; var p = 0; var u = 0\n"
        "J0: -> X; 1 - 0.2*X\n"
        "J1: -> Y; piecewise(1, p > 3, 0)\n"
        "E1: at (sin(time*20) > 0): p = piecewise(X, p < X, p)\n"
        "E2: at (time >= 2.2): u = u + 1\n",
        6.0,
    ),
    # A counter clock that moves at a rate other than 0, reset by its own
    # event, read by a rate law: each replan starts it again from where the
    # run has integrated it.
    "moving_clock": (
        "species c, Y, Z; c = 0; Y = 0; Z = 0; k = 1.3\n"
        "J0: -> c; k\n"
        "J1: -> Y; piecewise(1, c >= 0.5, 0)\n"
        "J2: -> Z; piecewise(1, time >= 0.25, 0) + piecewise(1, time >= 2.75, 0)\n"
        "E1: at (c >= 1): c = 0\n",
        8.0,
    ),
    # Time switches that cross where the events fire, and an event that moves
    # one of them onto the next fire.
    "crossing_at_fire": (
        "species Y, Z; Y = 0; Z = 0; var tn = 1; var te = 2\n"
        "J0: -> Y; piecewise(1, time >= 3, 0) + piecewise(1, time >= te, 0)\n"
        "J1: -> Z; piecewise(1, time >= 2, 0)\n"
        "E1: at (time >= tn): tn = tn + 1, te = tn + 1\n",
        8.0,
    ),
    # An event that stands true after it fires, beside a periodic one that
    # moves the schedule.
    "standing": (
        "species X, N, Y; X = 0; N = 0; Y = 0; var last = 0\n"
        "J0: -> X; 1\n"
        "J1: -> Y; piecewise(1, time - last > 0.2, 0)\n"
        "E1: at (X > 1.5): N = N + 1\n"
        "E2: at (time - last >= 0.5): last = time\n",
        5.0,
    ),
    # A trigger slot (a trigger joining a clock to the state) and its twin on
    # the clock alone, the clock reset by the first.
    "trigger_slot": (
        "species X, A, B, c; X = 20; A = 3; B = 0; c = 0\n"
        "J0: X -> ; 0.1*X\n"
        "J1: -> c; 1\n"
        "E1: at (c > 2 && X > 1), priority=2: A = A*2, c = 0\n"
        "E2: at (c > 2), priority=1: B = B + 1\n",
        12.0,
    ),
    # A strict time trigger that moves its own time.
    "strict_time": (
        "species X, Y; X = 0; Y = 0; var tn = 0.25\n"
        "J0: -> X; 1 - X\n"
        "J1: -> Y; piecewise(1, time > tn, 0)\n"
        "E1: at (time > tn): tn = tn + 0.25, X = X + 0.1\n",
        3.0,
    ),
    # A delayed event beside the one that moves its clock.
    "delayed": (
        "species X, Y; X = 0; Y = 0; var last = 0\n"
        "J0: -> X; 1 - X\n"
        "J1: -> Y; piecewise(1, time - last > 0.1, 0)\n"
        "E1: at 0.2 after (time - last >= 0.5): X = X + 1\n"
        "E2: at (time - last >= 0.5): last = time\n",
        4.0,
    ),
}


def _run(model, t_end, *, n_points=81, sample_times=None, **sim_kwargs):
    sim = bngsim.Simulator(model, method="ode", switches="held", **sim_kwargs)
    if sample_times is not None:
        return sim.run(sample_times=sample_times, rtol=1e-10, atol=1e-12)
    return sim.run(t_span=(0.0, t_end), n_points=n_points, rtol=1e-10, atol=1e-12)


def _bits(a) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64)).view(np.uint64)


def _same(a, b) -> bool:
    a, b = _bits(a), _bits(b)
    return a.shape == b.shape and np.array_equal(a, b)


def _checked_both_ways(monkeypatch, make, t_end, **kwargs):
    """Run ``make()`` held with check mode on, the kept plan against a full
    replan at each fire; then without the kept plan. The number of replans
    checked, and the two results."""
    from bngsim import _held_replan

    checked = {"n": 0}
    compare = _held_replan.compare

    def counted(*args):
        checked["n"] += 1
        return compare(*args)

    monkeypatch.setattr(_held_replan, "compare", counted)
    monkeypatch.setenv(_held_replan.CHECK_ENV, "1")
    kept = _run(make(), t_end, **kwargs)
    monkeypatch.delenv(_held_replan.CHECK_ENV)
    monkeypatch.setattr(_held_replan, "KEEP", False)
    full = _run(make(), t_end, **kwargs)
    return checked["n"], kept, full


@pytest.mark.parametrize("name", list(_MODELS))
def test_kept_plan_equals_a_full_replan_at_each_fire(monkeypatch, name):
    text, t_end = _MODELS[name]
    n, kept, full = _checked_both_ways(
        monkeypatch, lambda: bngsim.Model.from_antimony_string(text), t_end
    )
    assert n >= 3, f"{name}: only {n} replans were checked"
    assert _same(kept.time, full.time)
    assert _same(kept.species, full.species)


def test_kept_plan_equals_a_full_replan_on_rows_at_the_fires(monkeypatch):
    """Rows on the instants the events fire at, and a double either side, read
    the slots there as the events do (#2388)."""
    text, t_end = _MODELS["crossing_at_fire"]
    times = sorted(
        {0.0}
        | {
            u
            for t in (1.0, 2.0, 3.0, 4.0, 5.0)
            for u in (math.nextafter(t, -math.inf), t, math.nextafter(t, math.inf))
        }
        | {t_end}
    )
    n, kept, full = _checked_both_ways(
        monkeypatch, lambda: bngsim.Model.from_antimony_string(text), t_end, sample_times=times
    )
    assert n >= 3
    assert _same(kept.species, full.species)


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("moved_clock", {"sensitivity_params": ["step"]}),
        ("moving_clock", {"sensitivity_params": ["k"]}),
        ("strict_time", {"sensitivity_ic": ["X"]}),
    ],
)
def test_kept_plan_equals_a_full_replan_with_sensitivities(monkeypatch, name, kwargs):
    text, t_end = _MODELS[name]
    n, kept, full = _checked_both_ways(
        monkeypatch, lambda: bngsim.Model.from_antimony_string(text), t_end, **kwargs
    )
    assert n >= 3
    assert _same(kept.species, full.species)
    assert _same(kept.sensitivities, full.sensitivities)


def test_kept_plan_equals_a_full_replan_on_the_issue_model(monkeypatch):
    path = _EVENTS_DIR / "BIOMD0000000408.xml"
    n, kept, full = _checked_both_ways(
        monkeypatch, lambda: bngsim.Model.from_sbml(str(path)), 2.0, n_points=101
    )
    assert n >= 10
    assert _same(kept.species, full.species)


# ── What a fire changes near it ───────────────────────────────────────────────


def _ulps(t: float, k: int) -> float:
    """``t`` moved ``k`` doubles up."""
    for _ in range(k):
        t = math.nextafter(t, math.inf)
    return t


def _model(text: str, **params: float):
    """A model from ``text``, its parameters set to the doubles given (the
    Antimony reader rounds a literal a few doubles off 2 to 2)."""

    def make():
        model = bngsim.Model.from_antimony_string(text)
        for name, value in params.items():
            model.set_param(name, value)
        return model

    return make


#: A time event that fires at each whole time and moves a rate law's switch.
_EACH_WHOLE_TIME = (
    "species X, W; X = 0; W = 0; var tn = 1; var u = 0\n"
    "J0: -> X; piecewise(1, u > 0.5, 0)\n"
    "E1: at (time >= tn): tn = tn + 1, u = 1 - u\n"
)


@pytest.mark.parametrize("k", [0, 1])
@pytest.mark.parametrize("op", [">", ">="])
def test_event_crossing_at_the_fire(monkeypatch, op, k):
    """An event that crosses where, or a double after, another fires: its
    crossing is near the fire, where the plan's start reads it."""
    text = _EACH_WHOLE_TIME + f"a = 2\nE2: at (time {op} a): W = W + 1\n"
    n, kept, full = _checked_both_ways(monkeypatch, _model(text, a=_ulps(2.0, k)), 5.0)
    assert n >= 3
    assert _same(kept.species, full.species)


@pytest.mark.parametrize("k", [0, 1])
def test_strict_event_by_the_fire_with_columns(monkeypatch, k):
    """A strict event that crosses where, or a double after, another fires,
    in a run with columns: its fire a double past its crossing, kept with the
    crossing, is worked out again with it and kept once."""
    text = (
        _EACH_WHOLE_TIME
        + "a = 2; p = 1\nJ1: -> W; p*piecewise(1, time > a, 0)\nE2: at (time > a): W = W + p\n"
    )
    n, kept, full = _checked_both_ways(
        monkeypatch, _model(text, a=_ulps(2.0, k)), 5.0, sensitivity_params=["p"]
    )
    assert n >= 3
    assert _same(kept.species, full.species)
    assert _same(kept.sensitivities, full.sensitivities)


def test_slot_read_by_rows_where_a_line_moved(monkeypatch):
    """A fire moves an event line off an instant a slot crosses at, so a row
    there reads the slot as no event does any more (#2388)."""
    text = (
        "species X, Y; X = 0; Y = 0; var tn = 0.5; var u = 0\n"
        "J0: -> X; piecewise(1, u > 0.5, 0)\n"
        "J1: -> Y; piecewise(1, time > 3, 0) + piecewise(2, time <= 3.5, 0)\n"
        "E1: at (time >= tn): tn = tn + 0.5, u = 1 - u\n"
    )
    n, kept, full = _checked_both_ways(
        monkeypatch, _model(text), 5.0, sample_times=list(np.linspace(0.0, 5.0, 37))
    )
    assert n >= 3
    assert _same(kept.species, full.species)


@pytest.mark.parametrize("off", [1e-13, 1e-12])
def test_crossings_within_a_slow_clock_rounding_of_the_fire(monkeypatch, off):
    """A clock that moves slowly reaches its rounding far from the fire in
    time: each crossing in that reach reads the plan's start, the second of
    a line's two too."""
    a1, a2 = 2.0 + off, 2.0 + 3 * off
    text = (
        "species c, Y, W; c = 0; Y = 0; W = 0; k = 0.01; a1 = 2; a2 = 2\n"
        "J0: -> c; k\n"
        "J1: -> Y; piecewise(1, time > a1, 0)\n"
        "E1: at (c >= 0.01): c = 0\n"
        "E2: at (time > a1): W = W + 1\n"
        "E3: at (time > a1 && time < a2): W = W + 10\n"
        "E4: at (time >= a1 && time <= a2): W = W + 100\n"
    )
    n, kept, full = _checked_both_ways(
        monkeypatch,
        _model(text, a1=a1, a2=a2),
        4.0,
        sample_times=sorted({0.0, 1.0, 2.0, a1, a2, 3.0, 4.0}),
    )
    assert n >= 3
    assert _same(kept.species, full.species)


#: A strict event a little after a fire, with a counter clock so slow, or
#: standing so far from 0, that its rounding reaches past the event at that
#: fire; and a second fire before the event, at which the clocks move so that
#: one instant reaches no further than that second fire.
_CLOCK_WINDOW_SHRINKS = {
    # A second clock starts at the second fire.
    "a clock starts": (
        "species c1, c2, X, Y, Z; c1 = 0; c2 = 0; X = 0; Y = 0; Z = 0\n"
        "var k2 = 0; var q = 3; a = 1; b = 1\n"
        "Jc1: -> c1; 1e-12\n"
        "Jc2: -> c2; k2\n"
        "J1: -> Y; piecewise(1, c1 >= 5, 0) + piecewise(1, time >= q, 0)\n"
        "J2: -> Z; piecewise(1, c2 >= 2, 0)\n"
        "E1: at (time >= 1): q = 5\n"
        "E2: at (time >= a): k2 = 1\n"
        "E3: at (time > b): X = X + 1\n",
        1.005,
        1.01,
    ),
    # The clock speeds up at the second fire.
    "the clock speeds up": (
        "species c1, X, Y; c1 = 0; X = 0; Y = 0; var k = 1e-12; var q = 3; a = 1; b = 1\n"
        "Jc1: -> c1; k\n"
        "J1: -> Y; piecewise(1, c1 >= 5, 0) + piecewise(1, time >= q, 0)\n"
        "E1: at (time >= 1): q = 5\n"
        "E2: at (time >= a): k = 1\n"
        "E3: at (time > b): X = X + 1\n",
        1.005,
        1.01,
    ),
    # A clock that stands at 1000 stops at the second fire.
    "a far clock stops": (
        "species c1, X, Y; c1 = 1000; X = 0; Y = 0; var k = 1; var q = 3; a = 1; b = 1\n"
        "Jc1: -> c1; k\n"
        "J1: -> Y; piecewise(1, c1 >= 5000, 0) + piecewise(1, time >= q, 0)\n"
        "E1: at (time >= 1): q = 5\n"
        "E2: at (time >= a): k = 0\n"
        "E3: at (time > b): X = X + 1\n",
        1.0 + 5e-12,
        1.00000000001,
    ),
}


@pytest.mark.parametrize("name", list(_CLOCK_WINDOW_SHRINKS))
def test_crossing_kept_within_an_earlier_fires_clock_rounding(monkeypatch, name):
    """The plan worked out at the first fire reads the strict event's
    crossing as on its start, and fires it there. From the second, a full
    replan reads it as past its start, and fires it a double after: the
    crossing is worked out again there, though one instant of the second fire
    does not reach it."""
    text, a, b = _CLOCK_WINDOW_SHRINKS[name]
    times = [0.0, 0.5, 1.0, a, b, 1.5, 4.0]
    n, kept, full = _checked_both_ways(
        monkeypatch, _model(text, a=a, b=b), 4.0, sample_times=times
    )
    assert n >= 1
    assert kept.species["X"][4] == 0.0  # the row at b is before the fire
    assert _same(kept.species, full.species)


#: A delayed event stands true after the batch its assignment fires in, and
#: its trigger's next crossing is not near that fire.
_DELAYED_STANDS = {
    "alone": (
        "species X, Y, Z; X = 1; Y = 0; Z = 0; var a = 0.25; var b = 4; kd = 0.3\n"
        "J0: X -> ; kd*X\n"
        "J1: -> Y; piecewise(2, time >= a && time < b, 0) + piecewise(2, time <= a, 0)"
        " + piecewise(2, a > 5.0, 0)\n"
        "J2: -> Z; piecewise(2, time == a, 0)\n"
        "E1: at 0.5 after (sin(time*7) > 0): a = time + 0\n",
        3.0,
        13,
    ),
    # A fire between the delayed event's and its trigger's next crossing,
    # where the delayed event does not stand.
    "a fire between": (
        "species X, Y, Z, W; X = 1; Y = 0; Z = 0; W = 0; var a = 0.25; var b = 4; var tn = 0.7\n"
        "kd = 0.3\n"
        "J0: X -> ; kd*X\n"
        "J1: -> Y; piecewise(2, time >= a && time < b, 0) + piecewise(2, time <= a, 0)"
        " + piecewise(2, a > 5.0, 0)\n"
        "J2: -> Z; piecewise(2, time == a, 0)\n"
        "J3: -> W; piecewise(1, time >= tn, 0)\n"
        "E1: at 0.5 after (sin(time*7) > 0): a = time + 0\n"
        "E2: at (time >= tn): tn = tn + 0.9\n",
        3.0,
        13,
    ),
    "with an event on the same trigger": (
        "species X, Y, Z; X = 1; Y = 0; Z = 0; var a = 2; var b = 2; var tn = 0.75\n"
        "var q = 0.25; kd = 0.3\n"
        "J0: X -> ; kd*X\n"
        "J1: -> Y; piecewise(2, time >= a && time < b, 0) + piecewise(1, time > b, 0)"
        " + piecewise(2, time <= tn, 0)\n"
        "J2: -> Z; piecewise(1, time == tn, 0)\n"
        "E1: at 0.5 after (sin(time*7) > 0): tn = tn + 0.25\n"
        "E2: at (sin(time*7) > 0): q = time + 1\n",
        4.0,
        9,
    ),
}


@pytest.mark.parametrize("name", list(_DELAYED_STANDS))
def test_delayed_event_that_stands_after_its_fire(monkeypatch, name):
    """A replan keeps no stop held at the first crossing after its start of
    the line of an event that stands true after the batch: the first crossing
    is worked out again where the event stands, and where it stood at the
    replan before."""
    text, t_end, n_points = _DELAYED_STANDS[name]
    n, kept, full = _checked_both_ways(monkeypatch, _model(text), t_end, n_points=n_points)
    assert n >= 2
    assert _same(kept.species, full.species)


def test_clock_that_an_event_stops(monkeypatch):
    """A clock moves where one replan starts and stands still at the next:
    the instants after it are rebuilt there without its value."""
    text = (
        "species c, Y, Z; c = 0; Y = 0; Z = 0; var k = 1; var v = 0\n"
        "J0: -> c; k\n"
        "J1: -> Y; piecewise(1, time >= 3, 0) + piecewise(1, time >= 4, 0)\n"
        "J2: -> Z; piecewise(1, v > 0.5, 0)\n"
        "E0: at (time >= 0.5): v = 1\n"
        "E1: at (time >= 2): k = 0\n"
    )
    n, kept, full = _checked_both_ways(monkeypatch, _model(text), 5.0)
    assert n >= 1
    assert _same(kept.species, full.species)


def test_strict_twin_moved_off_its_crossing_with_columns(monkeypatch):
    """A fire moves an event off the crossing a strict trigger fires a double
    after: the two instants are worked out together, and the strict fire's τ
    starts again from its own."""
    text = (
        "species W, V; W = 0; V = 0; var f = 1; th = 3; var u = 0\n"
        "J0: -> W; piecewise(1, u > 0.5, 0)\n"
        "E1: at (time >= 1): u = 1\n"
        "E2: at (time >= 2): f = 1.2, u = 0\n"
        "E3: at (time >= th*f): V = V + 1\n"
        "E4: at (time > 3): W = W + 1\n"
    )
    n, kept, full = _checked_both_ways(monkeypatch, _model(text), 5.0, sensitivity_params=["th"])
    assert n >= 1
    assert _same(kept.species, full.species)
    assert _same(kept.sensitivities, full.sensitivities)


def test_slot_crossing_often_beside_a_trigger_that_does(monkeypatch):
    """A slot that crosses between the fires is worked out near each up to
    the kept crossing after it, and read there as the kept plan reads it."""
    text = (
        "species X, Y, Z; X = 1; Y = 0; Z = 0; var p = 0\n"
        "J0: -> X; 1 - 0.2*X\n"
        "J1: -> Y; piecewise(1, p > 3, 0)\n"
        "J2: -> Z; piecewise(1, sin(time*20) > 0, 0) + piecewise(1, sin(time*7) > 0.5, 0)\n"
        "E1: at (sin(time*20) > 0): p = piecewise(X, p < X, p)\n"
    )
    n, kept, full = _checked_both_ways(monkeypatch, _model(text), 4.0)
    assert n >= 3
    assert _same(kept.species, full.species)


def test_fire_that_moves_every_track_has_the_plan_worked_out_in_full(monkeypatch):
    """E1 moves both tracks (it assigns ``tn`` too, unchanged), so after it
    the run works out its whole plan and keeps nothing; E2 moves only its own
    line, so after it the run keeps the plan anew, or updates the one it
    keeps. Run as shipped (no check mode), each way is taken, and the rows are
    those of a full replan at each fire, bit for bit."""
    from bngsim import _held_replan

    text = (
        "species X; X = 0; var last = 0; var tn = 0.2; var u = 0\n"
        "J0: -> X; piecewise(1, time - last > 0.25, 0) + piecewise(2, time > tn - 0.1, 0) - X\n"
        "E1: at (time - last >= 0.5): last = time, tn = tn\n"
        "E2: at (time >= tn): tn = tn + 0.2, u = 1 - u\n"
    )
    monkeypatch.delenv(_held_replan.CHECK_ENV, raising=False)
    ways = {"in full": 0, "kept anew": 0, "updated": 0}
    focus = _held_replan.KeptPlan.focus

    def counted(self, *args):
        f = focus(self, *args)
        ways["in full" if f is None else "kept anew" if f.full else "updated"] += 1
        return f

    monkeypatch.setattr(_held_replan.KeptPlan, "focus", counted)
    kept = _run(_model(text)(), 3.0, n_points=61)
    monkeypatch.setattr(_held_replan, "KEEP", False)
    full = _run(_model(text)(), 3.0, n_points=61)
    assert ways["in full"] >= 3 and ways["kept anew"] >= 3 and ways["updated"] >= 3, ways
    assert _same(kept.species, full.species)


# ── The planning work grows with the fires ────────────────────────────────────


def test_the_planner_has_one_instant_as_the_sensitivities_have_it():
    """The planner keeps its own copy of the rule, which it reads at each fire
    (``_switch_sensitivity._same_instant``)."""
    from bngsim import _held_plan, _switch_sensitivity

    for a in (0.0, 1e-300, 0.3, 1.0, 5.0, 1e6, -40.0):
        for ulps in (0, 1, 60, 67, 68, 69, 70, 136, 200):
            b = a + ulps * 2.0**-52 * max(abs(a), 1.0)
            want = _switch_sensitivity._same_instant(a, b)
            assert _held_plan._same_instant(a, b) == want, (a, ulps)
            assert _held_plan._same_instant(b, a) == want, (a, ulps)


def _planning_work(monkeypatch, periods: int) -> int:
    """The crossings the schedule works out, and the times the plan reads the
    probes at, over a held run whose event fires once each period. A time
    switch per period is crossed on the way, and no fire moves one, nor the
    trigger slot of a second event that crosses more often still (a
    comparison of a clock that stands still, in a trigger that reads the
    state)."""
    from bngsim import _held_plan
    from bngsim._crossing_schedule import CrossingSchedule

    w = 20.0
    period = 2.0 * math.pi / w
    t_end = periods * period
    switches = " + ".join(
        f"piecewise(1, time >= {(i + 0.37) * period!r}, 0)" for i in range(periods)
    )
    text = (
        "species X, Y, Z; X = 1; Y = 0; Z = 0; var p = 0; var q = 0; var r = 0\n"
        "J0: -> X; 1 - 0.2*X\n"
        "J1: -> Y; piecewise(1, p > 3, 0)\n"
        f"J2: -> Z; {switches}\n"
        f"E1: at (sin(time*{w!r}) > 0): p = piecewise(X, p < X, p)\n"
        "E2: at (sin(time*13) - q > 0.5 && X > 0): r = r + 1\n"
        "E3: at (time > 1e6): q = 1\n"
    )
    work = {"n": 0}
    monkeypatch.delenv("BNGSIM_HELD_CHECK_REPLANS", raising=False)
    evaluate = CrossingSchedule.evaluate
    probe_reader = _held_plan._probe_reader

    def counted_evaluate(self, *args, **kwargs):
        ev = evaluate(self, *args, **kwargs)
        work["n"] += len(ev.crossings)
        return ev

    def counted_probe_reader(live, at):
        def counted_at(t):
            work["n"] += 1
            return at(t)

        return probe_reader(live, counted_at)

    monkeypatch.setattr(CrossingSchedule, "evaluate", counted_evaluate)
    monkeypatch.setattr(_held_plan, "_probe_reader", counted_probe_reader)
    res = _run(bngsim.Model.from_antimony_string(text), t_end, n_points=11)
    assert res.species["Z"][-1] > periods - 1  # each switch was crossed
    return work["n"]


def test_planning_work_grows_with_the_fires_not_their_square(monkeypatch):
    """Twice the fires (and twice the switches) take about twice the planning
    work. Planned in full at each fire, they took four times as much: each of
    the F fires planned the O(F) crossings left after it."""
    small = _planning_work(monkeypatch, 30)
    large = _planning_work(monkeypatch, 60)
    assert large < 2.5 * small, f"planning work {small} → {large} for twice the fires"


# ── What a replan hands the run (#2435) ───────────────────────────────────────

#: The model of issue #2435. A counter clock that its event sets back crosses its
#: thresholds 65 times a time unit, beside a switch of the time that turns 95
#: times a unit; each fire starts the clock again, and changes three instants.
_SET_BACK = (
    "species c, Y, Z; c = 0; Y = 0; Z = 0; var u = 0\n"
    "J0: -> c; 1.3\n"
    "J1: -> Y; piecewise(1, c >= 0.01, 0)\n"
    "J2: -> Z; piecewise(1, sin(time*300) > 0, 0)\n"
    "E1: at (c >= 0.02): c = 0\n"
    "E2: at (time >= 0.5): u = 1\n"
)
#: An event that sets a parameter only a rate law reads, 48 times a unit.
_SETS_A_RATE = (
    "species X, Y; X = 1; Y = 0; var k = 1\n"
    "J0: -> X; k - 0.2*X\n"
    "J1: -> Y; piecewise(1, sin(time*300) > 0, 0)\n"
    "E1: at (sin(time*300) > 0): k = 1.5 - 0.1*k\n"
)


def _handed_over(monkeypatch, model, t_end, **kwargs) -> dict[str, int]:
    """What the replans of a held run hand it, as shipped: how many replans there were, how many
    instants they gave and took away, and how many values of a clock the plan worked out."""
    from bngsim import _held_plan, _held_timers
    from bngsim._held_engine import HeldEngine

    work = {"replans": 0, "instants": 0, "clock values": 0}
    reschedule, clock_at = HeldEngine._reschedule, _held_plan._clock_at

    def counted(self, *args, **kw):
        res = reschedule(self, *args, **kw)
        if args[5]:  # with_future: the plan of the rest of the run
            work["replans"] += 1
            work["instants"] += len(res.instants) + len(getattr(res, "gone", ()))
        return res

    def counted_clock_at(*args):
        work["clock values"] += 1
        return clock_at(*args)

    with monkeypatch.context() as patch:
        patch.delenv("BNGSIM_HELD_CHECK_REPLANS", raising=False)
        # A run asks for the plan at each fire that moves it (test_held_timers.py: where it need
        # not).
        patch.setattr(_held_timers, "PLACE", False)
        patch.setattr(HeldEngine, "_reschedule", counted)
        patch.setattr(_held_plan, "_clock_at", counted_clock_at)
        _run(model, t_end, n_points=11, **kwargs)
    return work


@pytest.mark.parametrize(
    ("make", "t_end", "kwargs"),
    [
        (_model(_SET_BACK), 1.0, {}),
        (_model(_SET_BACK), 1.0, {"sensitivity_ic": ["Y"]}),
        (lambda: bngsim.Model.from_sbml(str(_EVENTS_DIR / "BIOMD0000000408.xml")), 0.25, {}),
    ],
    ids=["clock_set_back", "clock_set_back-columns", "BIOMD0000000408"],
)
def test_a_replan_hands_the_run_what_the_fire_changed(monkeypatch, make, t_end, kwargs):
    """Over a run twice as long, with twice the fires, the replans hand over about twice the
    instants and work out about twice the values of the clocks. Handed the rest of the plan at
    each fire, a run took in four times the instants; and with where the clocks stand written in
    each of them, four times the values were worked out."""
    small = _handed_over(monkeypatch, make(), t_end, **kwargs)
    large = _handed_over(monkeypatch, make(), 2 * t_end, **kwargs)
    assert small["replans"] >= 50, small
    for what, n in small.items():
        assert large[what] < 2.5 * max(n, 1), (what, small, large)
    # The first replan hands over all that is left, and each one after it a few instants.
    first = 2 * 200 * t_end
    assert large["instants"] - first < 8 * large["replans"], large


def test_a_fire_the_plan_does_not_read_has_the_run_plan_nothing(monkeypatch):
    """An event that sets a parameter no switch, no pulse and no clock's rate reads leaves the
    plan as it was. The run gives the rows it gives where each fire plans the rest again."""
    from bngsim._held_engine import HeldEngine

    model = _model(_SETS_A_RATE)
    assert _handed_over(monkeypatch, model(), 2.0) == {
        "replans": 0,
        "instants": 0,
        "clock values": 0,
    }
    path = str(_EVENTS_DIR / "MODEL1108260014.xml")
    assert _handed_over(monkeypatch, bngsim.Model.from_sbml(path), 1.0)["replans"] == 0

    run = _run(model(), 2.0)
    tables = HeldEngine._read_schedule

    def replanning(self):
        tables(self)
        object.__setattr__(self._tables, "any_event_moves_schedule", True)
        for meta in self._tables.event_meta:
            meta.moves_schedule = True

    monkeypatch.setattr(HeldEngine, "_read_schedule", replanning)
    assert _handed_over(monkeypatch, model(), 2.0)["replans"] > 90
    assert _same(_run(model(), 2.0).species, run.species)


@pytest.mark.parametrize(
    "event",
    [
        "thr = thr + 0.5",  # a threshold on the time
        "c = 0",  # a counter clock
        "k = 1.5",  # the rate it counts at
        "u = 1",  # nothing the plan reads, beside a clock that counts
    ],
)
def test_a_fire_that_moves_the_schedule_has_the_run_plan_again(monkeypatch, event):
    """An event that moves a switch, by its threshold, by the clock it reads or by that clock's
    rate, moves its later crossings: the run is the previous engine's. Where a clock counts, the
    plan goes on from where the run has integrated it, whatever parameter the event sets."""
    model = _model(
        "species X, c, Y; X = 0; c = 0; Y = 0; var thr = 1.2; var k = 1; var u = 0\n"
        "J0: -> X; piecewise(1, time > thr, 0) + piecewise(2, c > 1.4, 0)\n"
        "J1: -> c; k\n"
        f"E1: at (time >= 0.9): {event}\n"
    )
    assert _handed_over(monkeypatch, model(), 4.0)["replans"] == 1
    held = _run(model(), 4.0)
    live = bngsim.Simulator(model(), method="ode", switches="live").run(
        t_span=(0.0, 4.0), n_points=81, rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(held.species, live.species, rtol=1e-8, atol=1e-10)
