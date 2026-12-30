"""Held engine (``switches='held'``) plain-run tests for SBML/Antimony events (#2056).

Covers contract G7 (7-step single-instant batching), D2(a) (1-ulp apart fixed
instants), D6 (chatter & Zeno guards), D14 (interior trigger screening), dynamic
rescheduling on moved clocks/parameters, G9 surface landings, and run-state
round trips (set_param, reset, save/set concentrations, start='initial',
continued legs with EventCarry, rerun, ode-compiled).
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest
from bngsim._exceptions import SimulationError


def _held(model: bngsim.Model, **kwargs) -> bngsim.Simulator:
    return bngsim.Simulator(model, method="ode", switches="held", **kwargs)


# ── G7 basics: scheduled, state-triggered, priorities, UVFTT, cascades ──────


def test_scheduled_time_event_matches_closed_form_and_right_continuity():
    """D1(a): row at the event instant reports the post-event state."""
    text = "species X; X = 10; k = 0.5; te = 2\nJ0: X -> ; k*X\nE1: at (time >= te): X = X + 5\n"
    m = bngsim.Model.from_antimony_string(text)
    res = _held(m).run(sample_times=[0.0, 1.0, 2.0, 4.0], rtol=1e-10, atol=1e-12)
    x_pre = 10.0 * math.exp(-1.0)
    x_post = x_pre + 5.0
    assert res.species["X"][2] == pytest.approx(x_post, rel=1e-8)
    assert res.species["X"][3] == pytest.approx(x_post * math.exp(-1.0), rel=1e-8)


def test_strict_time_event_at_start_fires_at_zero_plus():
    """``time > 0`` is false at t = 0 (row 0 stays pre-event) and fires at 0+."""
    text = "species X; X = 1\nJ0: -> X; 0\nE1: at (time > 0): X = 5\n"
    m = bngsim.Model.from_antimony_string(text)
    res = _held(m).run(sample_times=[0.0, 0.5, 1.0], rtol=1e-10, atol=1e-12)
    assert res.species["X"][0] == pytest.approx(1.0, rel=1e-12)
    assert res.species["X"][1] == pytest.approx(5.0, rel=1e-12)
    assert res.species["X"][2] == pytest.approx(5.0, rel=1e-12)


def test_event_with_initial_value_false_fires_at_t0():
    """SBML ``initialValue='false'`` on a trigger true at t0 fires at t = 0."""
    sbml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="t0_fire">
    <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="X" compartment="c" initialConcentration="2" hasOnlySubstanceUnits="false"
               boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfEvents>
      <event id="E0" useValuesFromTriggerTime="true">
        <trigger initialValue="false" persistent="true">
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><gt/><ci>X</ci><cn>1</cn></apply>
          </math>
        </trigger>
        <listOfEventAssignments>
          <eventAssignment variable="X">
            <math xmlns="http://www.w3.org/1998/Math/MathML"><cn>10</cn></math>
          </eventAssignment>
        </listOfEventAssignments>
      </event>
    </listOfEvents>
  </model>
</sbml>"""
    m = bngsim.Model.from_sbml_string(sbml)
    res = _held(m).run(sample_times=[0.0, 1.0], rtol=1e-10, atol=1e-12)
    assert res.species["X"][0] == pytest.approx(10.0, rel=1e-12)
    assert res.species["X"][1] == pytest.approx(10.0, rel=1e-12)


def test_state_triggered_event_matches_closed_form():
    """State-rooted trigger ``X <= 2`` fires at t* = ln(5)/0.5."""
    text = (
        "species X, N; X = 10; N = 0; k = 0.5\nJ0: X -> ; k*X\nE1: at (X <= 2): X = 8, N = N + 1\n"
    )
    m = bngsim.Model.from_antimony_string(text)
    t_star = math.log(5.0) / 0.5
    res = _held(m).run(sample_times=[0.0, 3.0, 5.0], rtol=1e-10, atol=1e-12)
    assert res.species["N"][1] == pytest.approx(0.0, abs=1e-12)
    assert res.species["N"][2] == pytest.approx(1.0, abs=1e-12)
    want_x5 = 8.0 * math.exp(-0.5 * (5.0 - t_star))
    assert res.species["X"][2] == pytest.approx(want_x5, rel=1e-8)


def test_priority_uvftt_and_seeded_tie_breaking():
    """Priority orders same-instant events; UVFTT snapshots vs live reads; seed is reproducible."""
    text = (
        "species A, B; A = 1; B = 0\n"
        "E_hi: at (time >= 1), priority = 10: A = 5\n"
        "E_lo_uvftt: at (time >= 1), priority = 1, fromTrigger = true: B = A + 100\n"
    )
    m = bngsim.Model.from_antimony_string(text)
    res = _held(m).run(sample_times=[0.0, 1.0, 2.0], rtol=1e-10, atol=1e-12)
    assert res.species["A"][1] == pytest.approx(5.0, rel=1e-12)
    assert res.species["B"][1] == pytest.approx(101.0, rel=1e-12)

    text_live_read = (
        "species A, B; A = 1; B = 0\n"
        "E_hi: at (time >= 1), priority = 10: A = 5\n"
        "E_lo_exec: at (time >= 1), priority = 1, fromTrigger = false: B = A + 100\n"
    )
    m2 = bngsim.Model.from_antimony_string(text_live_read)
    res2 = _held(m2).run(sample_times=[0.0, 1.0, 2.0], rtol=1e-10, atol=1e-12)
    assert res2.species["B"][1] == pytest.approx(105.0, rel=1e-12)

    # Tied priorities: deterministic under seed.
    text_tie = (
        "species X; X = 2\n"
        "E1: at (time >= 1), fromTrigger = false: X = X + 1\n"
        "E2: at (time >= 1), fromTrigger = false: X = 2*X\n"
    )
    m3 = bngsim.Model.from_antimony_string(text_tie)
    r_a = _held(m3).run(sample_times=[0.0, 2.0], start="initial", seed=42)
    r_b = _held(m3).run(sample_times=[0.0, 2.0], start="initial", seed=42)
    assert r_a.species["X"][-1] == r_b.species["X"][-1]
    assert r_a.species["X"][-1] in (pytest.approx(5.0), pytest.approx(6.0))


# ── #2375: a trigger that gates a counter clock with state ──────────────────
#
# E1's trigger compares the clock c and reads the state X; E2's compares c
# alone. Both turn true at the same instant, so both fire in one batch, and
# with values from the trigger time the later of the two sets A: E2 first
# (priority 2) leaves 2*3 = 6, E1 first leaves 3 + 1 = 4. Firing apart, as
# the held engine did, compounds the two assignments instead.

_GATED = (
    "species X, A, B, c, d; X = 20; A = 3; B = 0; c = {c0}; d = 0\n"
    "J0: X -> ; 0.1*X\nJ1: -> c; {rate}\nJ2: -> d; 0.5\n"
)


def _gated(events: str, sample_times, *, c0=0.0, rate=1.0) -> dict:
    text = _GATED.format(c0=c0, rate=rate) + events
    res = _held(bngsim.Model.from_antimony_string(text)).run(
        sample_times=sample_times, rtol=1e-10, atol=1e-12
    )
    return {name: res.species[name].tolist() for name in ("A", "B")}


@pytest.mark.parametrize(
    ("e1_priority", "e2_priority", "want"),
    [(1, 2, 6.0), (2, 1, 4.0)],
    ids=["E2_first", "E1_first"],
)
def test_state_gated_clock_trigger_fires_with_its_clock_twin_2375(e1_priority, e2_priority, want):
    events = (
        f"E1: at (c > 5 && X > 1), priority={e1_priority}: A = A*2\n"
        f"E2: at (c > 5), priority={e2_priority}: A = A + 1\n"
    )
    assert _gated(events, [0.0, 6.0])["A"] == [3.0, want]


@pytest.mark.parametrize(
    ("threshold", "rate", "c0"),
    [(5.0, 1.0, 0.0), (2.2, 1.3, 0.3), (0.7, 0.5, 0.0), (9.1, 4.1, 0.3), (5.0, 3.0, 0.0)],
)
def test_state_gated_clock_trigger_sweep_2375(threshold, rate, c0):
    """The crossing lands at assorted roundings of (threshold - c0)/rate."""
    events = (
        f"E1: at (c > {threshold} && X > 1), priority=1: A = A*2\n"
        f"E2: at (c > {threshold}), priority=2: A = A + 1\n"
    )
    t_after = (threshold - c0) / rate + 1.0
    assert _gated(events, [0.0, t_after], c0=c0, rate=rate)["A"] == [3.0, 6.0]


@pytest.mark.parametrize(
    ("e1", "e2", "rate"),
    [
        ("c >= 5 && X > 1", "c >= 5", 1.0),
        ("c < -5 && X > 1", "c < -5", -1.0),
        ("c > 5 || X < 1", "c > 5", 1.0),
        ("c > 5 && time > 2 && X > 1", "c > 5", 1.0),
        ("c > 5 && d > 2 && X > 1", "c > 5", 1.0),
        ("c > 5 && X < 15", "c > 5", 1.0),
    ],
    ids=["non_strict", "falling", "or", "time_too", "two_clocks", "gate_opened_earlier"],
)
def test_state_gated_clock_trigger_shapes_2375(e1, e2, rate):
    events = f"E1: at ({e1}), priority=1: A = A*2\nE2: at ({e2}), priority=2: A = A + 1\n"
    assert _gated(events, [0.0, 6.0], rate=rate)["A"] == [3.0, 6.0]


def test_state_gated_clock_trigger_non_persistent_and_at_start_2375():
    events = (
        "E1: at (c > 5 && X > 1), priority=1, persistent=false: A = A*2\n"
        "E2: at (c > 5), priority=2: A = A + 1\n"
    )
    assert _gated(events, [0.0, 6.0])["A"] == [3.0, 6.0]
    # c starts on the threshold: both turn true at 0+.
    events = (
        "E1: at (c > 5 && X > 1), priority=1: A = A*2\nE2: at (c > 5), priority=2: A = A + 1\n"
    )
    assert _gated(events, [0.0, 1.0], c0=5.0)["A"] == [3.0, 6.0]
    # c starts past it, and each trigger counts as false before the start:
    # both fire at 0, so the slot must start on the comparison's true side.
    events = (
        "E1: at (c > 5 && X > 1), priority=1, t0=false: A = A*2\n"
        "E2: at (c > 5), priority=2, t0=false: A = A + 1\n"
    )
    assert _gated(events, [0.0, 1.0], c0=6.0)["A"] == [6.0, 6.0]


def test_state_gated_clock_trigger_rearms_after_its_clock_is_reset_2375():
    """E3 writes the clock back to 0 at c = 7; each pass fires E1 and E2 together."""
    events = (
        "E1: at (c > 5 && X > 1), priority=1: A = A*2\n"
        "E2: at (c > 5), priority=2: A = A + 1\n"
        "E3: at (c > 7): c = 0\n"
    )
    got = _gated(events, [0.0, 6.0, 13.0, 20.0, 27.0])
    assert got["A"] == [3.0, 6.0, 12.0, 24.0, 48.0]


@pytest.mark.parametrize(
    "e3",
    [
        "E3: at (time >= 4): r = 2",
        "E3: at (time >= 5), priority=3: r = 2",
        "E3: at (time >= 3): c = 4",
    ],
    ids=["rate_before", "rate_at_crossing", "clock_written"],
)
def test_state_gated_clock_trigger_after_its_clock_moves_2375(e3):
    """Another event moves the clock: the slot's crossing is planned again."""
    text = (
        "species X, A, c; X = 20; A = 3; c = 0; r = 1\nJ0: X -> ; 0.1*X\nJ1: -> c; r\n"
        "E1: at (c > 5 && X > 1), priority=1: A = A*2\n"
        f"E2: at (c > 5), priority=2: A = A + 1\n{e3}\n"
    )
    res = _held(bngsim.Model.from_antimony_string(text)).run(
        sample_times=[0.0, 6.0], rtol=1e-10, atol=1e-12
    )
    assert res.species["A"].tolist() == [3.0, 6.0]


def test_state_gated_clock_trigger_across_legs_2375():
    """A leg that ends on the crossing leaves both fires to the next leg, at 5+."""
    events = (
        "E1: at (c > 5 && X > 1), priority=1: A = A*2\nE2: at (c > 5), priority=2: A = A + 1\n"
    )
    sim = _held(bngsim.Model.from_antimony_string(_GATED.format(c0=0, rate=1) + events))
    leg1 = sim.run(sample_times=[0.0, 5.0], rtol=1e-10, atol=1e-12)
    leg2 = sim.run(sample_times=[5.0, 6.0], start="live", rtol=1e-10, atol=1e-12)
    assert leg1.species["A"].tolist() == [3.0, 3.0]
    assert leg2.species["A"].tolist() == [3.0, 6.0]


_AT_CROSSING = "species X, A, c; X = 20; A = 3; c = 1.3; k = 1\nJ0: X -> ; 0.1*X\nJ1: -> c; k\n"


@pytest.mark.parametrize("op", [">", ">="])
@pytest.mark.parametrize(
    "events",
    [
        "E1: at (c {op} 5 && X > 1): A = A*2\nE2: at (c {op} 5): k = 2",
        "E1: at (c {op} 5 && X > 1): A = A*2, k = 2*k",
        "E1: at (c {op} 5 && X > 1): A = A*2\nE3: at (time > 3.7): k = 0.5",
    ],
    ids=["twin_sets_rate", "itself_sets_rate", "time_event_just_after"],
)
def test_state_gated_clock_trigger_fires_once_where_its_clock_is_moved_at_the_crossing_2375(
    events, op
):
    """An event at the crossing, or a double after it, sets the clock's rate,
    and the plan is worked out again from where the integrated clock stands
    on the threshold or a rounding short of it: the slot keeps the side the
    crossing gave it, and E1 does not fire a second time."""
    text = _AT_CROSSING + events.format(op=op) + "\n"
    res = _held(bngsim.Model.from_antimony_string(text)).run(
        sample_times=[0.0, 6.0], rtol=1e-10, atol=1e-12
    )
    assert res.species["A"].tolist() == [3.0, 6.0]


@pytest.mark.parametrize("op", [">", ">="])
@pytest.mark.parametrize(
    "split",
    [2.0, math.nextafter(2.0, math.inf), 2.0 + 1e-13],
    ids=["at", "a_double_after", "after"],
)
def test_state_gated_clock_trigger_fires_once_across_legs_split_at_its_crossing_2375(op, split):
    """A leg ends on the crossing or just past it, where the integrated clock
    can stand a rounding short of it: the next leg starts the slot where the
    last left it, and E1 fires once."""
    text = (
        "species X, A, c; X = 20; A = 3; c = 1\nJ0: X -> ; 0.1*X\nJ1: -> c; 1\n"
        f"E1: at (c {op} 3 && X > 1): A = A*2\n"
    )
    sim = _held(bngsim.Model.from_antimony_string(text))
    sim.run(sample_times=[0.0, split], rtol=1e-10, atol=1e-12)
    leg2 = sim.run(sample_times=[split, 4.0], start="live", rtol=1e-10, atol=1e-12)
    assert leg2.species["A"].tolist()[-1] == 6.0


_NX = math.nextafter(2.0, math.inf)


@pytest.mark.parametrize(
    ("events", "splits"),
    [
        ("E1: at (c >= 3 && X > 1): A = A*2\nE2: at (c >= 3): k = 2", [0.0, 2.0, 4.0]),
        ("E1: at (c > 3 && X > 1): A = A*2\nE2: at (c > 3): k = 2", [0.0, _NX, 4.0]),
        ("E1: at (c >= 3 && X > 1): A = A*2, k = 2*k", [0.0, 2.0, 4.0]),
        ("E1: at (c >= 3 && X > 1): A = A*2\nE2: at (time >= 2): k = 3", [0.0, 2.0, 4.0]),
        ("E1: at (c >= 3 && X > 1): A = A*2", [0.0, 2.0, _NX, 5.0]),
        ("E1: at (c >= 3 && X > 1 && time > 0.5): A = A*2\nE2: at (c >= 3): k = 3", [0.0, _NX]),
        (
            "E1: at (c > 3 && X > 1 && time > 0.5): A = A*2\nE2: at (c > 3): k = 3",
            [0.0, math.nextafter(_NX, math.inf)],
        ),
    ],
    ids=[
        "twin_sets_rate",
        "strict",
        "itself",
        "time_event",
        "three_legs",
        "run_ends",
        "run_ends_strict",
    ],
)
def test_state_gated_clock_trigger_fires_once_where_a_run_ends_at_its_fire_2375(events, splits):
    """A leg, or the run, ends where E1 fires, or a double after: the replan
    there, or the next leg, has no span of its own in which to see the
    crossing again, and looks past the end for it."""
    text = (
        f"species X, A, c; X = 20; A = 3; c = 1; k = 1\nJ0: X -> ; 0.1*X\nJ1: -> c; k\n{events}\n"
    )
    sim = _held(bngsim.Model.from_antimony_string(text))
    for i, (a, b) in enumerate(zip(splits[:-1], splits[1:], strict=True)):
        how = {"start": "live"} if i else {}
        res = sim.run(sample_times=[a, b], rtol=1e-10, atol=1e-12, **how)
    assert res.species["A"].tolist()[-1] == 6.0


# (start, rate, threshold, what E1 also writes, E5's trigger, what E5 writes):
# cases that missed E1's fire before the fix, over several roundings of the
# crossing and several kinds of write (a rate, the threshold, the clock, a
# species, a parameter nothing reads).
_EVENT_AT_CROSSING = [
    (1.3, 1.0, 5.0, "q = 2", "c >= p", "B = B + 1"),
    (1.3, 1.0, 5.0, "k = 2*k", "c >= p && X > 1", "B = B + 1"),
    (1.3, 1.0, 5.0, "p = p + 100", "time >= t*", "q = 5"),
    (1.0, 1.0, 3.0, "c = c + 1", "c >= p", "B = B + 1"),
    (1.0, 1.0, 3.0, "X = X + 1", "time >= t*", "B = B + 1"),
    (0.5, 0.25, 2.0, "k = k/2", "c >= p && X > 1", "q = 5"),
    (0.0, 0.7, 2.1, "c = c + 1", "time >= t*", "B = B + 1"),
    (0.1, 0.3, 0.7, "X = X + 1", "c >= p", "B = B + 1"),
    (1.3, 0.001, 1.31, "c = c + 1", "time >= t*", "B = B + 1"),
]


@pytest.mark.parametrize(
    ("c0", "rate", "threshold", "e1_writes", "e5", "e5_writes"), _EVENT_AT_CROSSING
)
def test_state_gated_strict_trigger_fires_after_an_event_at_its_crossing_2375(
    c0, rate, threshold, e1_writes, e5, e5_writes
):
    """E5 fires at the crossing t*, a double before E1's strict slot turns,
    and the plan is worked out again there, with the integrated clock already
    a rounding past the threshold: the slot must still turn, a double later,
    and E1 fire once, as it does on the previous engine."""
    t_cross = (threshold - c0) / rate
    text = (
        f"species X, A, B, c; X = 20; A = 3; B = 0; c = {c0}; k = {rate}; p = {threshold}\n"
        "q = 1\nJ0: X -> ; 0.01*X\nJ1: -> c; k\n"
        f"E1: at (c > p && X > 1): A = A*2, {e1_writes}\n"
        f"E5: at ({e5.replace('t*', repr(t_cross))}): {e5_writes}\n"
    )
    res = _held(bngsim.Model.from_antimony_string(text)).run(
        sample_times=[0.0, 2 * t_cross + 1], rtol=1e-10, atol=1e-12
    )
    assert res.species["A"].tolist()[-1] == 6.0
    assert res.species["B"].tolist()[-1] == (1.0 if e5_writes == "B = B + 1" else 0.0)


@pytest.mark.parametrize("gate", ["A > 4", "A == 5"])
def test_state_gated_trigger_on_an_event_written_value_fires_inside_the_batch_2375(gate):
    """A, which only events write, is a clock at rate 0: ``A > 4`` is a slot,
    and ``A == 5`` is left to the root finder. E2 sets A and E3 clears it in
    one batch; E1, between them by priority, must see it set."""
    events = (
        "E2: at (c > 5), priority=3: A = 5\n"
        f"E1: at ({gate} && X > 1), priority=2: B = B + 1\n"
        "E3: at (c > 5), priority=1: A = 0\n"
    )
    assert _gated(events, [0.0, 6.0]) == {"A": [3.0, 0.0], "B": [0.0, 1.0]}


def test_state_gated_clock_trigger_still_waits_for_its_state_2375():
    """The clock side is held; the state side still roots where X crosses."""
    # X(5) = 20 exp(-0.5) is above 10: E1 waits for X < 10 at t = 10 ln 2.
    events = (
        "E1: at (c > 5 && X < 10), priority=1: A = A*2\nE2: at (c > 5), priority=2: A = A + 1\n"
    )
    assert _gated(events, [0.0, 6.0, 6.9, 7.0])["A"] == [3.0, 4.0, 4.0, 8.0]
    # X never climbs back over 15: E1 never fires.
    events = (
        "E1: at (c > 5 && X > 15), priority=1: A = A*2\nE2: at (c > 5), priority=2: A = A + 1\n"
    )
    assert _gated(events, [0.0, 6.0, 20.0])["A"] == [3.0, 4.0, 4.0]


def test_state_gated_periodic_clock_trigger_2375():
    """A sawtooth of the clock, at rate 2, gated by state: counts as on the clock alone."""
    events = (
        "E1: at (c - floor(c/0.4)*0.4 < 0.2 && X > 1): A = A + 1\n"
        "E2: at (c - floor(c/0.4)*0.4 < 0.2): B = B + 1\n"
    )
    got = _gated(events, [0.0, 3.9], rate=2.0)
    assert got == {"A": [3.0, 22.0], "B": [0.0, 19.0]}


# A replan after the slot's crossing, or a leg that starts after it, works
# the plan out again from the integrated clock, which beside a fast species
# can stand hundreds of roundings short of the threshold. While no event has
# written what the comparison reads, the slot keeps the side its crossing
# gave it, and E1 fires once (A = 6). An event that moves the clock back, or
# writes the threshold, still turns the slot over, and E1 fires again.

_BESIDE = (
    "species X, Y, G, A, c; G = 2; A = 3; c = 1; k = 1; p = {th}\n{osc}"
    "J1: -> c; k\nJ2: G -> ; 0.01*G\nE1: at (c >= p && G > 1): A = A*2\n"
)


def _beside(events: str, cuts, *, th: float, w: float | None = None, between=None) -> float:
    osc = f"X = 1; Y = 0; w = {w}\nX' = w*Y; Y' = -w*X\n" if w else "X = 1; Y = 0\n"
    m = bngsim.Model.from_antimony_string(_BESIDE.format(th=th, osc=osc) + events)
    sim = _held(m)
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
        if i and between is not None:
            between(m)
        how = {"start": "live"} if i else {}
        res = sim.run(sample_times=[a, b], rtol=1e-10, atol=1e-12, **how)
    return res.species["A"].tolist()[-1]


@pytest.mark.parametrize(
    ("shape", "w", "th"),
    [
        ("rate_set_after", 20, 3.0),
        ("rate_set_after", 200, 21.0),
        ("rate_set_after", 1000, 6.0),
        ("gate_written_at", 20, 11.0),
        ("gate_written_at", 200, 6.0),
        ("gate_written_at", 1000, 21.0),
        ("legs", 20, 11.0),
        ("legs", 200, 6.0),
        ("legs", 1000, 21.0),
    ],
)
def test_state_gated_clock_trigger_fires_once_beside_a_fast_species_2375(shape, w, th):
    """X and Y oscillate at frequency w. E2 sets the clock's rate just past
    the crossing, or writes G (which only E1's state side reads) at it, or a
    leg ends at it: the plan is worked out again there, and the slot keeps
    its side."""
    tc = th - 1.0
    events, cuts = {
        "rate_set_after": (f"E2: at (time > {tc!r}): k = 3\n", [0.0, tc + 1.0]),
        "gate_written_at": (f"E2: at (time >= {tc!r}): G = G*1.0000001\n", [0.0, tc + 1.0]),
        "legs": ("", [0.0, tc, tc + 1.0]),
    }[shape]
    assert _beside(events, cuts, th=th, w=w) == 6.0


@pytest.mark.parametrize("th", [3.0, 11.0])
@pytest.mark.parametrize("legs", [False, True], ids=["one_leg", "legs"])
def test_state_gated_clock_trigger_fires_once_where_its_clock_stops_past_the_crossing_2375(
    th, legs
):
    """E2 stops the clock just past its crossing and E3 starts it again; a
    leg may end while it stands still. The slot keeps its side throughout."""
    tc = th - 1.0
    events = f"E2: at (time > {tc!r}): k = 0\nE3: at (time > {tc + 0.5!r}): k = 1\n"
    cuts = [0.0, tc + 0.25, tc + 1.0] if legs else [0.0, tc + 1.0]
    assert _beside(events, cuts, th=th) == 6.0


@pytest.mark.parametrize("th", [3.0, 11.0])
@pytest.mark.parametrize(
    ("events", "past"),
    [
        ("E2: at (time > {a}): k = -1\nE3: at (time > {b}): k = 1\n", 3.0),
        ("E2: at (time > {a}): p = {th5}\n", 7.0),
        ("E2: at (time > {tc}): k = 0\nE3: at (time > {a}): c = 0, k = 1\n", None),
    ],
    ids=["clock_reversed", "threshold_written", "clock_reset_while_stopped"],
)
def test_state_gated_clock_trigger_fires_again_where_its_clock_comes_back_2375(th, events, past):
    """The clock turns back below the threshold, or an event raises the
    threshold, or resets the stopped clock: the slot turns over, and E1 fires
    again when the clock climbs back across (A = 12)."""
    tc = th - 1.0
    text = events.format(tc=repr(tc), a=repr(tc + 0.5), b=repr(tc + 1.5), th5=repr(th + 5.0))
    end = tc + (past if past is not None else th + 2.0)
    assert _beside(text, [0.0, end], th=th) == 12.0


@pytest.mark.parametrize("e2", ["time > 2", "time >= 2"])
def test_state_gated_clock_trigger_on_time_fires_again_after_its_clock_stops_2375(e2):
    """E1 compares the clock with a threshold that grows with time. E2 stops
    the clock at the crossing: the comparison still moves, and turns false at
    once. E3 starts the clock again, faster than the threshold, and E1 fires
    again at t = 14/3."""
    text = (
        "species X, Y, G, A, c; X = 1; Y = 0; G = 2; A = 3; c = 1; k = 1\n"
        "J1: -> c; k\nJ2: G -> ; 0.01*G\nE1: at (c >= 0.5*time + 2 && G > 1): A = A*2\n"
        f"E2: at ({e2}): k = 0\nE3: at (time > 4): k = 2\n"
    )
    res = _held(bngsim.Model.from_antimony_string(text)).run(
        sample_times=[0.0, 3.0, 4.5, 6.0], rtol=1e-10, atol=1e-12
    )
    assert res.species["A"].tolist() == [3.0, 6.0, 6.0, 12.0]


@pytest.mark.parametrize("th", [3.0, 11.0])
def test_state_gated_clock_trigger_rereads_a_threshold_set_between_legs_2375(th):
    """set_param raises the threshold between legs: the next leg reads the
    slot as the new threshold sets it, and E1 fires again at th + 5."""
    tc = th - 1.0
    between = lambda m: m.set_param("p", th + 5.0)  # noqa: E731
    assert _beside("", [0.0, tc + 0.5, tc + 7.0], th=th, between=between) == 12.0


# ── A trigger on a counter clock alone, where another event fires or a leg
#    starts a rounding after its crossing (#2383) ─────────────────────────────
#
# The integrated clock stands short of where the schedule has it cross, by
# the rounding of the solver's steps: a few doubles, or, beside a fast part
# of the model that keeps the steps short, thousands. Read there, at another
# event's fire or the start of the next leg, the trigger fell back, rose
# again where a replan from the integrated clock has it cross a little later,
# and fired twice, or without end. A clock a rounding past a crossing still
# to come still has its trigger fire once, where it is read.

_PLAIN = (
    "species X, A, B, c; X = 20; A = 3; B = 0; c = {c0!r}; k = {rate!r}; p = {th!r}\n"
    "J0: X -> ; 0.1*X\nJ1: -> c; k\n"
)
_RATE_AT_CROSSING = "E1: at (c >= p): A = A*2\nE2: at (time > {tc!r}): k = 3*k\n"
_WRITE_AT_CROSSING = "E1: at (c >= p): A = A*2\nE2: at (time >= {tc!r}): B = B + 1\n"


def _plain(events: str, c0: float, rate: float, th: float):
    tc = (th - c0) / rate
    text = _PLAIN.format(c0=c0, rate=rate, th=th) + events.format(tc=tc)
    return bngsim.Model.from_antimony_string(text), tc


@pytest.mark.parametrize(
    ("events", "c0", "rate", "th", "want"),
    [
        # Twice on main: E1 fell where E2 fired, a double after its crossing.
        (_RATE_AT_CROSSING, 1.3, 1.0, 5.0, (6.0, 0.0)),
        (_RATE_AT_CROSSING, 1.0, 0.01, 3.0, (6.0, 0.0)),
        (_RATE_AT_CROSSING, 0.0, 7.3, 0.7, (6.0, 0.0)),
        (_WRITE_AT_CROSSING, 0.0, 0.001, 0.7, (6.0, 1.0)),
        (
            "E1: at (c >= p || time > 1e6): A = A*2\nE2: at (time > {tc!r}): k = 3*k\n",
            1.0,
            0.01,
            3.0,
            (6.0, 0.0),
        ),
        (
            "E1: at (c >= p && time > 0.001): A = A*2\nE2: at (time > {tc!r}): k = 3*k\n",
            1.3,
            0.01,
            5.0,
            (6.0, 0.0),
        ),
        # Fired on main: a trigger that falls at its crossing rose again on
        # its echo.
        ("E1: at (c < p): A = A*2\nE2: at (time > {tc!r}): k = 3*k\n", 1.3, 0.1, 5.0, (3.0, 0.0)),
        # Refused on main (A overflowed), or fired without end.
        ("E1: at (c > p): A = A*2\nE5: at (c >= p): B = B + 1\n", 1.3, 1.0, 5.0, (6.0, 1.0)),
        ("E1: at (c >= p): A = A*2\nE5: at (c > p): B = B + 1\n", 1.3, 1.0, 5.0, (6.0, 1.0)),
        (
            "E1: at (c >= p && X > 1): A = A*2\nE5: at (c > p): B = B + 1\n",
            1.3,
            1.0,
            5.0,
            (6.0, 1.0),
        ),
        (
            "E1: at 0.5 after (c >= p), persistent=false: A = A*2\nE5: at (c > p): B = B + 1\n",
            1.3,
            1.0,
            5.0,
            (6.0, 1.0),
        ),
        # A delayed execution that does not persist kept, where main dropped it
        # at its apply time, its trigger read a rounding short of its crossing.
        (
            "E1: at 1e-12 after (c >= p), persistent=false: A = A*2\nE5: at (c > p): B = B + 1\n",
            1.0,
            0.01,
            3.0,
            (6.0, 1.0),
        ),
        (
            "E1: at 0 after (c >= p), persistent=false: A = A*2\nE5: at (c > p): B = B + 1\n",
            1.3,
            1.0,
            5.0,
            (6.0, 1.0),
        ),
        # The integrated clock a rounding past a crossing still to come: the
        # trigger fires where it is read, once.
        (_RATE_AT_CROSSING, 2.0, 0.1, 2.1, (6.0, 0.0)),
        (_WRITE_AT_CROSSING, 2.0, 1.0, 2.1, (6.0, 1.0)),
        ("E1: at (c > p): A = A*2\nE5: at (c >= p): B = B + 1\n", 1.0, 0.1, 3.0, (6.0, 1.0)),
    ],
)
def test_clock_trigger_fires_once_where_another_event_fires_after_its_crossing_2383(
    events, c0, rate, th, want
):
    model, tc = _plain(events, c0, rate, th)
    res = _held(model).run(sample_times=[0.0, 2 * tc + 1], rtol=1e-10, atol=1e-12)
    assert (res.species["A"][-1], res.species["B"][-1]) == want


@pytest.mark.parametrize(
    ("c0", "rate", "th"),
    [(-130.0, 1.0, 1.0), (-1000.0, 1.0, 0.1), (-1000.0, 0.3, 1.0), (-1e4, 30.0, 1.0)],
)
def test_clock_counting_up_from_far_below_fires_once_2383(c0, rate, th):
    """A clock counting up to its threshold from far below has passed
    through values of 1000, and stands off the schedule by their doubles,
    not those of 1; the time it took is as large. E1 fires once. Twice on
    main."""
    model, tc = _plain(_RATE_AT_CROSSING, c0, rate, th)
    res = _held(model).run(sample_times=[0.0, 2 * tc + 1], rtol=1e-10, atol=1e-12)
    assert (res.species["A"][-1], res.species["B"][-1]) == (6.0, 0.0)


@pytest.mark.parametrize(
    ("c0", "th", "w", "t0"),
    [
        (1e4, 1e4 + 1, None, 0.0),
        (1e6, 1e6 + 0.5, None, 0.0),
        (100.0, 101.0, 200.0, 0.0),
        (-1e4, -1e4 + 1, 1000.0, 0.0),
        # The clock keeps the time, in a run that starts at -100 or -1e4.
        (-100.0, 0.3, None, -100.0),
        (-1e4, 1.0, None, -1e4),
    ],
)
def test_clock_trigger_far_from_zero_fires_once_2383(c0, th, w, t0):
    """A clock far from zero, or a run far from time zero, stands off the
    schedule by doubles of that size. E1 fires once. Twice on main."""
    tc = th if c0 == t0 else th - c0
    head = (
        _OSCILLATOR.replace("c = 1;", f"c = {c0!r};").format(w=w, th=th)
        if w is not None
        else _PLAIN.format(c0=c0, rate=1.0, th=th)
    )
    model = bngsim.Model.from_antimony_string(head + _RATE_AT_CROSSING.format(tc=tc))
    res = _held(model).run(sample_times=[t0, tc + 3], rtol=1e-10, atol=1e-12)
    assert res.species["A"][-1] == 6.0


@pytest.mark.parametrize(
    ("events", "c0", "rate", "th", "want"),
    [
        ("E1: at (c >= p): A = A*2\n", 1.0, 1.0, 3.0, [6.0, 6.0, 6.0]),
        ("E1: at (c >= p): A = A*2\n", 2.0, 0.1, 2.1, [6.0, 6.0, 6.0]),
        ("E1: at (c >= p): A = A*2\n", 0.0, 7.3, 0.7, [6.0, 6.0, 6.0]),
        ("E1: at (c >= p): A = A*2\n", 0.0, 0.001, 0.7, [6.0, 6.0, 6.0]),
        # Main lost the delayed execution where the next leg started.
        ("E1: at 0.5 after (c >= p), persistent=false: A = A*2\n", 1.3, 1.0, 5.0, [3.0, 3.0, 6.0]),
    ],
)
def test_clock_trigger_fires_once_across_legs_split_at_its_crossing_2383(
    events, c0, rate, th, want
):
    """The run is split at the crossing, the middle leg a double long: each
    leg starts the trigger where the last left it."""
    model, tc = _plain(events, c0, rate, th)
    sim = _held(model)
    nx = math.nextafter(tc, math.inf)
    got = []
    for i, (a, b) in enumerate([(0.0, tc), (tc, nx), (nx, tc + 2)]):
        kw = {"start": "live"} if i else {}
        got.append(sim.run(sample_times=[a, b], rtol=1e-10, atol=1e-12, **kw).species["A"][-1])
    assert got == want


@pytest.mark.parametrize(
    ("split", "p_next", "want"),
    # 1e-12 is past the clock's rounding over the first leg's steps (two
    # doubles a step, some 40 steps: about 6e-14) and short of 64 times it: a
    # threshold raised by it is read as set.
    [(2.0, 4.0, [6.0, 12.0]), (2.0, 3.0 + 1e-12, [6.0, 12.0]), (1.0, 1.5, [3.0, 6.0])],
    ids=["raised", "raised_a_little", "lowered"],
)
def test_clock_trigger_reads_a_threshold_set_between_legs_2383(split, p_next, want):
    """A threshold set between legs is no rounding: the next leg reads the
    trigger as it stands, and it fires again where the clock reaches the new
    threshold, or at the start where it already has."""
    model, _ = _plain("E1: at (c >= p): A = A*2\n", 1.0, 1.0, 3.0)
    sim = _held(model)
    got = [sim.run(sample_times=[0.0, split], rtol=1e-10, atol=1e-12).species["A"][-1]]
    model.set_param("p", p_next)
    got.append(
        sim.run(sample_times=[split, 6.0], start="live", rtol=1e-10, atol=1e-12).species["A"][-1]
    )
    assert got == want


@pytest.mark.parametrize(
    ("op", "c0", "rate", "th", "d", "want"),
    [
        # Main dropped the execution: it read the write as a fall, and the
        # rise a few doubles on as the same instant (SBML 01798), not a rise.
        (">", 2.0, 1.0, 2.1, 1e-15, 6.0),
        (">", 1.0, 0.1, 3.0, 1e-14, 6.0),
        (">", 0.5, 0.25, 7.0, 1e-15, 6.0),
        (">=", 1.3, 1.0, 5.0, 1e-15, 6.0),
        (">=", 1.0, 1.0, 3.0, 1e-14, 6.0),
        # Set well short, the clock is read as set: the execution is dropped,
        # and the clock does not reach the threshold again before the end.
        (">=", 2.0, 0.1, 2.1, 0.5, 3.0),
    ],
)
def test_clock_set_a_rounding_short_of_its_crossing_keeps_a_delayed_execution_2383(
    op, c0, rate, th, d, want
):
    """Another event at or just after the crossing sets the clock a rounding
    short of the threshold: the trigger holds, and its delayed execution is
    applied."""
    events = (
        "E1: at 0.5 after (c >= p), persistent=false: A = A*2\n"
        f"E2: at (time {op} {{tc!r}}): c = p - {d!r}\n"
    )
    model, tc = _plain(events, c0, rate, th)
    res = _held(model).run(sample_times=[0.0, 2 * tc + 1], rtol=1e-10, atol=1e-12)
    assert res.species["A"][-1] == want


@pytest.mark.parametrize(
    ("c0", "rate", "th", "d", "want"),
    [
        # Twice on main. The trigger holds: set a rounding short of the
        # threshold, the clock is at it (SBML 01798).
        (1.0, 0.01, 3.0, 1e-15, 6.0),
        # Set well short, the trigger falls, and fires again where the clock
        # reaches the threshold.
        (1.3, 1.0, 5.0, 0.5, 12.0),
    ],
)
def test_clock_set_by_another_event_after_its_crossing_2383(c0, rate, th, d, want):
    events = f"E1: at (c >= p): A = A*2\nE2: at (time > {{tc!r}}): c = p - {d!r}\n"
    model, tc = _plain(events, c0, rate, th)
    res = _held(model).run(sample_times=[0.0, 2 * tc + 1], rtol=1e-10, atol=1e-12)
    assert res.species["A"][-1] == want


@pytest.mark.parametrize(
    ("e1", "want"),
    [
        ("E1: at (c >= p): A = A*2\n", [6.0, 6.0]),
        # Main dropped the execution where E2 fired at the leg's start.
        ("E1: at 0.5 after (c >= p), persistent=false: A = A*2\n", [3.0, 6.0]),
    ],
    ids=["immediate", "delayed"],
)
@pytest.mark.parametrize(("c0", "rate", "th"), [(1.3, 1.0, 5.0), (1.0, 0.01, 3.0)])
def test_clock_trigger_holds_where_another_event_fires_at_a_legs_start_2383(
    e1, want, c0, rate, th
):
    """The run is split at the crossing, and E2 fires where the second leg
    starts, on a switch set between legs: E1's trigger holds there."""
    model, tc = _plain("q = 0\n" + e1 + "E2: at (q > 0.5): B = B + 1\n", c0, rate, th)
    sim = _held(model)
    got = [sim.run(sample_times=[0.0, tc], rtol=1e-10, atol=1e-12).species["A"][-1]]
    model.set_param("q", 1.0)
    res = sim.run(sample_times=[tc, tc + 2], start="live", rtol=1e-10, atol=1e-12)
    got.append(res.species["A"][-1])
    assert (got, res.species["B"][-1]) == (want, 1.0)


@pytest.mark.parametrize(("c0", "rate"), [(1.0, 1.0), (1.0, 0.5)])
def test_clock_set_a_rounding_short_where_a_delayed_execution_is_applied_2383(c0, rate):
    """E2 fires first at the instant E1's delayed execution is applied, and
    sets the clock a rounding short of the threshold: the trigger holds, and
    the execution is applied."""
    t_apply = (3.0 - c0) / rate + 0.5
    events = (
        "E1: at 0.5 after (c >= p), priority=0, persistent=false: A = A*2\n"
        f"E2: at (time >= {t_apply!r}), priority=10: c = p - 1e-15\n"
    )
    model, tc = _plain(events, c0, rate, 3.0)
    res = _held(model).run(sample_times=[0.0, 2 * tc + 1], rtol=1e-10, atol=1e-12)
    assert res.species["A"][-1] == 6.0


def test_clock_trigger_on_two_clocks_reads_a_threshold_set_between_legs_2383():
    """A trigger that reads a fast clock and a slow one: the probe carries
    each by no more than its own rounding, so a threshold raised by 1e-12 is
    read as set, not as the slow clock's rounding."""
    events = "species d; d = 1; kd = 1e-6\nJ2: -> d; kd\nE1: at (c >= p && d >= 0): A = A*2\n"
    model, _ = _plain(events, 1.0, 1.0, 3.0)
    sim = _held(model)
    got = [sim.run(sample_times=[0.0, 2.0], rtol=1e-10, atol=1e-12).species["A"][-1]]
    model.set_param("p", 3.0 + 1e-12)
    got.append(
        sim.run(sample_times=[2.0, 6.0], start="live", rtol=1e-10, atol=1e-12).species["A"][-1]
    )
    assert got == [6.0, 12.0]


_OSCILLATOR = (
    "species X, Y, A, c; X = 1; Y = 0; A = 3; c = 1; k = 1; w = {w!r}; p = {th!r}\n"
    "X' = w*Y; Y' = -w*X\nJ1: -> c; k\n"
)


def _beside_oscillator(events: str, w: float, th: float, rtol: float, atol: float):
    """Run E1 on clock c, crossing p at tc, beside a fast oscillator, which
    holds the solver's steps short: over its many steps the integrated clock
    stands hundreds to thousands of doubles short of its crossing."""
    tc = th - 1.0
    text = _OSCILLATOR.format(w=w, th=th) + events.format(tc=tc, tr=tc + 1)
    res = _held(bngsim.Model.from_antimony_string(text)).run(
        sample_times=[0.0, tc + 3], rtol=rtol, atol=atol
    )
    return res.species["A"][-1]


_OSCILLATOR_RUNS = [
    (20.0, 3.0, 1e-10, 1e-12),
    (200.0, 11.0, 1e-10, 1e-12),
    (1000.0, 21.0, 1e-10, 1e-12),
    (20.0, 6.0, 1e-6, 1e-9),
    (1000.0, 6.0, 1e-6, 1e-9),
    # Tight tolerances, more steps: some 800 and 7000 doubles short here.
    (50.0, 6.0, 1e-13, 1e-15),
    (200.0, 11.0, 1e-13, 1e-15),
]


@pytest.mark.parametrize(("w", "th", "rtol", "atol"), _OSCILLATOR_RUNS)
def test_clock_trigger_fires_once_beside_a_fast_oscillator_2383(w, th, rtol, atol):
    """E2 fires just after E1's crossing: E1 fires once. Twice on main."""
    events = "E1: at (c >= p): A = A*2\nE2: at (time > {tc!r}): k = 3\n"
    assert _beside_oscillator(events, w, th, rtol, atol) == 6.0


@pytest.mark.parametrize(
    ("w", "th", "rtol", "atol"),
    [(200.0, 11.0, 1e-10, 1e-12), (1000.0, 21.0, 1e-6, 1e-9), (200.0, 11.0, 1e-13, 1e-15)],
)
def test_clock_trigger_fires_once_beside_a_fast_oscillator_across_legs_2383(w, th, rtol, atol):
    """The run is split at the crossing, the middle leg a double long: the
    clock stands short of the crossing by the rounding of the first leg's
    steps, which the next legs count on. Twice on main."""
    tc = th - 1.0
    text = _OSCILLATOR.format(w=w, th=th) + "E1: at (c >= p): A = A*2\n"
    sim = _held(bngsim.Model.from_antimony_string(text))
    nx = math.nextafter(tc, math.inf)
    got = []
    for i, (a, b) in enumerate([(0.0, tc), (tc, nx), (nx, tc + 2)]):
        kw = {"start": "live"} if i else {}
        got.append(sim.run(sample_times=[a, b], rtol=rtol, atol=atol, **kw).species["A"][-1])
    assert got == [6.0, 6.0, 6.0]


_RESTART = "E3: at (time > {tr!r}): k = 1\n"


@pytest.mark.parametrize(
    "events",
    [
        "E1: at (c >= p): A = A*2\nE2: at (time > {tc!r}): k = 0\n" + _RESTART,
        "E1: at (c >= p): A = A*2\nE2: at (time >= {tc!r}): k = 0\n" + _RESTART,
        "E1: at (c >= p): A = A*2\nE2: at (c >= p): k = 0\n" + _RESTART,
        # Main dropped the execution where it was applied.
        "E1: at 1 after (c >= p), persistent=false: A = A*2\nE2: at (time > {tc!r}): k = 0\n",
    ],
    ids=["after", "at", "on_the_clock", "delayed"],
)
@pytest.mark.parametrize(("w", "th", "rtol", "atol"), [_OSCILLATOR_RUNS[0], _OSCILLATOR_RUNS[4]])
def test_clock_trigger_holds_where_its_clock_stops_at_its_crossing_2383(events, w, th, rtol, atol):
    """E2 stops the clock at or just after its crossing, short of the
    threshold, and E3 starts it again: with no rate to carry the clock along,
    the trigger holds within the clock's error either side, and E1 fires
    once. Twice on main, where the restarted clock crossed again."""
    assert _beside_oscillator(events, w, th, rtol, atol) == 6.0


@pytest.mark.parametrize(
    "after_stop", [0.5, 1.0, None], ids=["between", "at_restart", "a_double_after"]
)
@pytest.mark.parametrize(("w", "th", "rtol", "atol"), [_OSCILLATOR_RUNS[0], _OSCILLATOR_RUNS[4]])
def test_clock_trigger_holds_where_its_clock_stops_across_legs_2383(after_stop, w, th, rtol, atol):
    """E2 stops the clock just after its crossing, short of the threshold,
    and E3 starts it again; the run is split into legs between the stop and
    the restart. The next leg takes the clock's rate at the crossing from the
    last one, and E1 fires once. Twice on main."""
    tc = th - 1.0
    events = "E1: at (c >= p): A = A*2\nE2: at (time > {tc!r}): k = 0\n" + _RESTART
    text = _OSCILLATOR.format(w=w, th=th) + events.format(tc=tc, tr=tc + 1)
    sim = _held(bngsim.Model.from_antimony_string(text))
    split = math.nextafter(tc, math.inf) if after_stop is None else tc + after_stop
    got = []
    for i, (a, b) in enumerate([(0.0, split), (split, tc + 3)]):
        kw = {"start": "live"} if i else {}
        got.append(sim.run(sample_times=[a, b], rtol=rtol, atol=atol, **kw).species["A"][-1])
    assert got == [6.0, 6.0]


@pytest.mark.parametrize(("w", "th", "rtol", "atol"), [_OSCILLATOR_RUNS[0], _OSCILLATOR_RUNS[4]])
def test_clock_trigger_falls_where_its_clock_turns_back_after_its_crossing_2383(w, th, rtol, atol):
    """E2 turns the clock back just after its crossing and E3 forward again:
    the trigger falls on the way back, and E1 fires again where the clock
    crosses once more."""
    events = (
        "E1: at (c >= p): A = A*2\nE2: at (time > {tc!r}): k = -1\nE3: at (time > {tr!r}): k = 1\n"
    )
    assert _beside_oscillator(events, w, th, rtol, atol) == 12.0


@pytest.mark.parametrize(
    "text",
    [
        "species n, A; n = 0; A = 0\nE1: at (time > 1): n = 3\nE2: at (n >= 3): A = A + 1\n",
        "species n, A; n = 0; A = 0\nE1: at (time > 1): n = n + 1\n"
        "E3: at (time > 2): n = n + 1\nE4: at (time > 3): n = n + 1\n"
        "E2: at (n >= 3): A = A + 1\n",
        "n = 0; species A; A = 0\nE1: at (time > 1): n = 3\nE2: at (n >= 3): A = A + 1\n",
        "species n, A; n = 0; A = 0\nE1: at (time > 1): n = 3\nE2: at (n == 3): A = A + 1\n",
        "species n, A; n = 5; A = 0\nE1: at (time > 1): n = 3\nE2: at (n <= 3): A = A + 1\n",
    ],
    ids=["set", "counted_up", "parameter", "equality", "falling"],
)
def test_counter_set_onto_its_threshold_fires_2383(text):
    """A counter nothing moves, set by events exactly onto a threshold, stands
    where it was set: it is not short of any crossing, and E2 fires."""
    res = _held(bngsim.Model.from_antimony_string(text)).run(
        sample_times=[0.0, 5.0], rtol=1e-8, atol=1e-10
    )
    assert res.species["A"][-1] == 1.0


@pytest.mark.parametrize(("c0", "rate", "th"), [(1.0, 0.01, 3.0), (0.0, 7.3, 0.7)])
def test_assignment_reads_the_clock_where_its_trigger_was_probed_2383(c0, rate, th):
    """E2's assignment reads the clock at the instant where E1's trigger was
    probed a rounding on: it reads the clock as integrated, as the row does."""
    model, tc = _plain("E1: at (c >= p): A = A*2\nE2: at (time > {tc!r}): B = c\n", c0, rate, th)
    nx = math.nextafter(tc, math.inf)
    res = _held(model).run(sample_times=[0.0, nx, 2 * tc + 1], rtol=1e-10, atol=1e-12)
    assert res.species["B"][1] == res.species["c"][1]
    assert res.species["A"][-1] == 6.0


def test_clock_trigger_fires_once_where_another_event_fires_after_it_with_columns_2383():
    """The same in a run with sensitivity columns."""
    model, tc = _plain(_RATE_AT_CROSSING, 1.3, 1.0, 5.0)
    sim = bngsim.Simulator(model, method="ode", switches="held", sensitivity_params=["p"])
    res = sim.run(sample_times=[0.0, 2 * tc + 1], rtol=1e-10, atol=1e-12)
    assert res.species["A"][-1] == 6.0


# ── A gated clock trigger and its clock twin beside a switch on their
#    comparison (#2386) ─────────────────────────────────────────────────────
#
# A strict trigger on a clock (`c > 5`) is false where the clock reaches the
# threshold, and fires a double later with its gated twin (`c > 5 && X > 1`,
# #2375), whose slot turns there. A switch on the same comparison flips at the
# crossing itself, so the run stops there, where the integrated clock can
# stand a rounding past the threshold. The clock trigger, read off it, fired
# there, a double early, and its twin a double later in a batch of its own,
# each assignment compounding the other: A = 8 for both orders, not 6 or 4.
# N1 and N2 count the fires.

_TWIN = (
    "species X, A, N1, N2, c, Y; X = 20; A = 3; N1 = 0; N2 = 0; c = {c0!r}; Y = 0\n"
    "k = {rate!r}\n"
    "J0: X -> ; 0.1*X\nJ1: -> c; k\n{reader}"
    "E1: at ({cmp} && X > 1), priority={p1}: A = A*2, N1 = N1 + 1\n"
    "E2: at ({cmp}), priority={p2}: A = A + 1, N2 = N2 + 1\n"
)
# What reads a switch on the triggers' clock at their crossing: a rate law or
# an output alone, on their comparison, on the comparison of the other
# strictness (`c >= 5`), or on the clock touching the threshold (`c == 5`);
# or nothing, where there is no switch.
_TWIN_READERS = {
    "rate_law": "f := piecewise(2, {cmp}, 1)\nJ2: -> Y; f\n",
    "output": "f := piecewise(2, {cmp}, 1)\nZ := f\nJ2: -> Y; 1\n",
    "other_strictness": "f := piecewise(2, {loose}, 1)\nJ2: -> Y; f\n",
    "touch_rate_law": "f := piecewise(2, c == {th}, 1)\nJ2: -> Y; f\n",
    "touch_output": "f := piecewise(2, c == {th}, 1)\nZ := f\nJ2: -> Y; 1\n",
    "nothing": "J2: -> Y; 1\n",
}
_TWIN_ORDERS = pytest.mark.parametrize(
    ("p1", "p2", "want"), [(1, 2, 6.0), (2, 1, 4.0)], ids=["E2_first", "E1_first"]
)


def _threshold(cmp):
    return cmp.replace("c", "").strip("<>= ")


def _twin(cmp, reader, c0, rate, p1, p2, extra=""):
    loose = cmp if "=" in cmp else cmp.replace(">", ">=").replace("<", "<=")
    reads = _TWIN_READERS[reader].format(cmp=cmp, loose=loose, th=_threshold(cmp))
    text = _TWIN.format(c0=c0, rate=rate, reader=reads, cmp=cmp, p1=p1, p2=p2) + extra
    return bngsim.Model.from_antimony_string(text)


def _twin_times(tc):
    return [0.0, tc, math.nextafter(tc, math.inf), tc + 1.0]


def _fires(res):
    return (res.species["N1"][-1], res.species["N2"][-1])


@pytest.mark.parametrize("reader", list(_TWIN_READERS))
@_TWIN_ORDERS
def test_gated_clock_trigger_fires_with_its_twin_beside_a_switch_2386(reader, p1, p2, want):
    """The issue's model: c reaches 5 at t = 4, and both fire in one batch a
    double later. The row at 4 is before them, as in libRoadRunner."""
    res = _held(_twin("c > 5", reader, 1.0, 1.0, p1, p2)).run(
        sample_times=_twin_times(4.0), rtol=1e-10, atol=1e-12
    )
    assert res.species["A"].tolist() == [3.0, 3.0, want, want]
    assert _fires(res) == (1.0, 1.0)


@pytest.mark.parametrize(
    ("cmp", "c0", "rate", "rtol"),
    [
        ("c > 1.7", 1.0, 0.1, 1e-10),
        ("c > 1.7", 1.0, 0.1, 1e-6),
        ("5 < c", 1.0, 1.0, 1e-10),
        ("c < 5", 10.0, -1.0, 1e-10),
        ("c < 2.5", 6.0, -3.0, 1e-6),
        ("c >= 5", 1.0, 1.0, 1e-10),
    ],
    ids=["slow", "slow_loose_tol", "reversed", "falling", "falling_loose_tol", "non_strict"],
)
@pytest.mark.parametrize("reader", ["rate_law", "output", "other_strictness"])
@_TWIN_ORDERS
def test_gated_clock_trigger_fires_with_its_twin_beside_a_switch_sweep_2386(
    cmp, c0, rate, rtol, reader, p1, p2, want
):
    tc = (float(_threshold(cmp)) - c0) / rate
    res = _held(_twin(cmp, reader, c0, rate, p1, p2)).run(
        sample_times=_twin_times(tc), rtol=rtol, atol=1e-12
    )
    assert (res.species["A"][-1], *_fires(res)) == (want, 1.0, 1.0)


@pytest.mark.parametrize(
    "extra",
    [
        "E3: at (time >= 4), priority=3: k = 2*k\n",
        "E3: at 1 after (time >= 3), priority=3: k = 2*k\n",
        "E3: at (time >= 4), priority=3: Z1 = 1\nE4: at (Z1 > 0.5), priority=4: k = 2*k\n",
        "E3: at 1 after (time >= 3), priority=3: Z1 = 1\nE4: at (Z1 > 0.5), priority=4: k = 2*k\n",
        "E3: at 1 after (time >= 3), priority=3: X = 100\nE4: at (X > 50), priority=4: k = 2*k\n",
    ],
    ids=["at_the_crossing", "delayed", "cascade", "delayed_cascade", "delayed_rooted_cascade"],
)
@_TWIN_ORDERS
def test_gated_clock_trigger_and_its_twin_where_an_event_moves_their_clock_2386(
    extra, p1, p2, want
):
    """An event that doubles the clock's rate fires at the crossing: the run
    works its plan out again there, from the integrated clock. Each trigger
    still fires once, and both in one batch."""
    model = _twin("c > 5", "rate_law", 1.0, 1.0, p1, p2, "species Z1; Z1 = 0\n" + extra)
    res = _held(model).run(sample_times=_twin_times(4.0), rtol=1e-10, atol=1e-12)
    assert (res.species["A"][-1], *_fires(res)) == (want, 1.0, 1.0)


@pytest.mark.parametrize(
    ("cmp", "c0", "rate", "rtol"), [("c > 5", 1.0, 1.0, 1e-10), ("c > 10.0", 1.0, 3.0, 1e-8)]
)
@pytest.mark.parametrize("reader", ["rate_law", "output"])
@_TWIN_ORDERS
def test_gated_clock_trigger_and_its_twin_where_a_rooted_event_moves_their_clock_2386(
    cmp, c0, rate, rtol, reader, p1, p2, want
):
    """Another event at the crossing sets X, and an event the engine roots on
    X doubles the clock's rate in that batch's cascade."""
    tc = (float(_threshold(cmp)) - c0) / rate
    extra = f"E3: at (time >= {tc!r}), priority=3: X = 100\nE4: at (X > 50), priority=4: k = 2*k\n"
    res = _held(_twin(cmp, reader, c0, rate, p1, p2, extra)).run(
        sample_times=_twin_times(tc), rtol=rtol, atol=1e-12
    )
    assert (res.species["A"][-1], *_fires(res)) == (want, 1.0, 1.0)


@pytest.mark.parametrize(("p1", "p2", "e2_first"), [(1, 2, True), (2, 1, False)])
def test_gated_clock_trigger_fires_with_its_twin_where_another_event_fires_there_2386(
    p1, p2, e2_first
):
    """No switch, but another event at the crossing stops the run there. W
    decays, so it is no clock, and no event moves the schedule: both fire in
    one batch a double after the crossing, from W at 4."""
    text = (
        "species X, W, c, Y; X = 20; W = 3; c = 1; Y = 0\nk = 1\n"
        "J0: X -> ; 0.1*X\nJ1: -> c; k\nJ2: -> Y; 1\nJ3: W -> ; 0.01*W\n"
        "E3: at (time >= 4), priority=3: X = X/2\n"
        f"E1: at (c > 5 && X > 1), priority={p1}: W = W*2\n"
        f"E2: at (c > 5), priority={p2}: W = W + 1\n"
    )
    res = _held(bngsim.Model.from_antimony_string(text)).run(
        sample_times=_twin_times(4.0), rtol=1e-6, atol=1e-12
    )
    w4 = 3.0 * math.exp(-0.04)
    want = (2.0 * w4 if e2_first else w4 + 1.0) * math.exp(-0.01)
    assert res.species["W"][-1] == pytest.approx(want, rel=1e-5)


@pytest.mark.parametrize("reader", ["rate_law", "output"])
@pytest.mark.parametrize(("p1", "p2", "e2_first"), [(1, 2, True), (2, 1, False)])
def test_gated_clock_trigger_fires_with_its_twin_where_an_event_there_moves_their_clock_2386(
    reader, p1, p2, e2_first
):
    """As above, with a switch on the triggers' comparison, but the event at
    the crossing doubles the clock's rate, so the run works its plan out
    again there, from an integrated clock past the threshold. The clock
    trigger is not held at the crossing there: held, it would have no
    crossing left to fire at."""
    reads = _TWIN_READERS[reader].format(cmp="c > 5")
    text = (
        "species X, W, c, Y; X = 20; W = 3; c = 1; Y = 0\nk = 1\n"
        f"J0: X -> ; 0.1*X\nJ1: -> c; k\n{reads}J3: W -> ; 0.01*W\n"
        "E3: at (time >= 4), priority=3: k = 2*k\n"
        f"E1: at (c > 5 && X > 1), priority={p1}: W = W*2\n"
        f"E2: at (c > 5), priority={p2}: W = W + 1\n"
    )
    res = _held(bngsim.Model.from_antimony_string(text)).run(
        sample_times=[0.0, 4.0, 5.0], rtol=1e-10, atol=1e-12
    )
    w4 = 3.0 * math.exp(-0.04)
    want = (2.0 * w4 if e2_first else w4 + 1.0) * math.exp(-0.01)
    assert res.species["W"][-1] == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize("split", ["at", "after"])
@_TWIN_ORDERS
def test_gated_clock_trigger_fires_with_its_twin_across_legs_2386(split, p1, p2, want):
    """A first leg that ends at the crossing, or a double after it."""
    t1 = 4.0 if split == "at" else math.nextafter(4.0, math.inf)
    sim = _held(_twin("c > 5", "rate_law", 1.0, 1.0, p1, p2))
    sim.run(sample_times=[0.0, t1], rtol=1e-10, atol=1e-12)
    res = sim.run(sample_times=[t1, 5.0], rtol=1e-10, atol=1e-12, start="live")
    assert (res.species["A"][-1], *_fires(res)) == (want, 1.0, 1.0)


@pytest.mark.parametrize("reader", ["rate_law", "output"])
@pytest.mark.parametrize(
    ("p1", "p2", "want"), [(1, 2, 12.0), (2, 1, 5.0)], ids=["E2_first", "E1_first"]
)
def test_gated_clock_trigger_fires_with_its_twin_each_period_of_a_reset_clock_2386(
    reader, p1, p2, want
):
    """E2 sets the clock back to 0, so the triggers cross again 5 later. Both
    fire together each period: read off the clock a double early, E2 fired
    alone and set c back before E1 could fire."""
    extra = _TWIN_READERS[reader].format(cmp="c > 5")
    text = (
        "species X, A, N1, N2, c, Y; X = 20; A = 3; N1 = 0; N2 = 0; c = 1; Y = 0\nk = 1\n"
        f"J0: X -> ; 0.1*X\nJ1: -> c; k\n{extra}"
        f"E1: at (c > 5 && X > 1), priority={p1}: A = A*2, N1 = N1 + 1\n"
        f"E2: at (c > 5), priority={p2}: A = A + 1, N2 = N2 + 1, c = 0\n"
    )
    res = _held(bngsim.Model.from_antimony_string(text)).run(
        sample_times=[0.0, 9.0, 10.0], rtol=1e-10, atol=1e-12
    )
    assert (res.species["A"][-1], *_fires(res)) == (want, 2.0, 2.0)


# A counter event at a clock's crossing, beside a switch on its clock, with
# a species beside the clock that has the solver put it a few hundred doubles
# off its schedule: the clock stands short of the threshold just after the
# crossing. (Model text, crossing time, rtol.)
_ECHO_MODELS = pytest.mark.parametrize(
    ("text", "tc", "rtol"),
    [
        (
            "species X, N, c, d, Y; X = 20; N = 0; c = 0.3; d = 4.3; Y = 0\nk = 0.7\n"
            "J0: X -> ; 0.1*X\nJ1: -> c; k\nJ1b: -> d; k\n"
            "f := piecewise(2, c > 5, 1)\nJ2: -> Y; f\n"
            "E: at (c < 2 || c > 5): N = N + 1\n",
            4.7 / 0.7,
            1e-9,
        ),
        (
            "species X, N, c, d, Y; X = 20; N = 0; c = 2.569; d = 6.569; Y = 0\nk = 2.811\n"
            "J0: X -> ; 1000.0*X\nJ0b: -> X; 1000.0\nJ1: -> c; k\n"
            "f := piecewise(2, c > 6.28, 1)\nZ := f\nJ2: -> Y; 1\n"
            "E: at (6.28 < c): N = N + 1\n",
            1.3201707577374602,
            1e-8,
        ),
    ],
    ids=["rate_law", "output"],
)


@_ECHO_MODELS
def test_clock_trigger_fires_once_where_its_replan_sees_the_crossing_again_2386(text, tc, rtol):
    """The event sets a counter, so the run works its plan out again after it
    fires, from the integrated clock a rounding short of the crossing. The
    new plan has the crossing still to come, beside the switch's flip; the
    trigger, true since it fired, stays true there and does not fire again.
    Live and libRoadRunner fire it once."""
    res = _held(bngsim.Model.from_antimony_string(text)).run(
        sample_times=[0.0, tc + 4.0], rtol=rtol, atol=1e-12
    )
    assert res.species["N"][-1] == 1.0


@pytest.mark.parametrize("after", [None, 1e-14], ids=["a_double", "1e-14"])
@_ECHO_MODELS
def test_clock_trigger_fires_once_where_a_leg_goes_on_from_just_past_the_crossing_2386(
    text, tc, rtol, after
):
    """As above, with a first leg that ends just past the crossing, where the
    event has fired. The second leg starts from the clock a rounding short of
    it, and its trigger, carried on true, does not fire again."""
    t1 = math.nextafter(tc, math.inf) if after is None else tc + after
    sim = _held(bngsim.Model.from_antimony_string(text))
    sim.run(sample_times=[0.0, t1], rtol=rtol, atol=1e-12)
    res = sim.run(sample_times=[t1, tc + 1.0], rtol=rtol, atol=1e-12, start="live")
    assert res.species["N"][-1] == 1.0


def test_same_instant_cascade_and_step4_switch_reread():
    """G7 steps 3 & 4: E1 triggers E2 at the same instant and flips a state switch."""
    text = (
        "species X, Y, Z; X = 0; Y = 0; Z = 0\n"
        "J0: -> Z; piecewise(3, X >= 5, 0)\n"
        "E1: at (time >= 1): X = 10\n"
        "E2: at (X >= 5): Y = 7\n"
    )
    m = bngsim.Model.from_antimony_string(text)
    res = _held(m).run(sample_times=[0.0, 1.0, 3.0], rtol=1e-10, atol=1e-12)
    assert res.species["X"][1] == pytest.approx(10.0, rel=1e-12)
    assert res.species["Y"][1] == pytest.approx(7.0, rel=1e-12)
    assert res.species["Z"][2] == pytest.approx(6.0, rel=1e-9)


def test_delayed_event_persistent_vs_non_persistent():
    """Delayed persistent event fires after trigger lapses; non-persistent cancels."""
    text = (
        "species X, P, NP; X = 0; P = 0; NP = 0\n"
        "E_on: at (time >= 1): X = 10\n"
        "E_off: at (time >= 1.5): X = 0\n"
        "E_p: at 1.0 after (X > 5), persistent = true: P = 1\n"
        "E_np: at 1.0 after (X > 5), persistent = false: NP = 1\n"
    )
    m = bngsim.Model.from_antimony_string(text)
    res = _held(m).run(sample_times=[0.0, 1.5, 2.0, 3.0], rtol=1e-10, atol=1e-12)
    assert res.species["P"][1] == pytest.approx(0.0, abs=1e-12)
    assert res.species["P"][2] == pytest.approx(1.0, rel=1e-12)
    assert res.species["NP"][-1] == pytest.approx(0.0, abs=1e-12)


def test_compartment_resize_event_rescales_concentrations():
    """Compartment resize event rescales species concentration cleanly."""
    text = "compartment C = 1\nspecies X in C; X = 4\nE1: at (time >= 1): C = 2\n"
    m = bngsim.Model.from_antimony_string(text)
    res = _held(m).run(sample_times=[0.0, 0.5, 1.0, 2.0], rtol=1e-10, atol=1e-12)
    assert res.species["X"][1] == pytest.approx(4.0, rel=1e-12)
    assert res.species["X"][2] == pytest.approx(2.0, rel=1e-12)
    assert res.species["X"][3] == pytest.approx(2.0, rel=1e-12)


def test_scheduled_equality_touch_and_inequality_touch():
    """Scheduled equality touch re-arms across instants; ``time != 2`` falls and re-rises."""
    text_eq = "species N; N = 0\nE1: at (time == 2 || time == 3): N = N + 1\n"
    m_eq = bngsim.Model.from_antimony_string(text_eq)
    r_eq = _held(m_eq).run(sample_times=[0.0, 1.0, 2.0, 3.0, 4.0], rtol=1e-10, atol=1e-12)
    assert list(r_eq.species["N"]) == pytest.approx([0.0, 0.0, 1.0, 2.0, 2.0], abs=1e-12)

    text_ne = "species N; N = 0\nE1: at (time != 2): N = N + 1\n"
    m_ne = bngsim.Model.from_antimony_string(text_ne)
    r_ne = _held(m_ne).run(sample_times=[0.0, 1.0, 2.0, 2.5, 4.0], rtol=1e-10, atol=1e-12)
    assert r_ne.species["N"][2] == pytest.approx(0.0, abs=1e-12)
    assert r_ne.species["N"][3] == pytest.approx(1.0, abs=1e-12)


def test_strict_beside_non_strict_twins_947():
    """GH #947: strict and non-strict triggers sharing one threshold both fire cleanly."""
    text = (
        "species X, A, B; X = 0; A = 0; B = 0\n"
        "J0: -> X; 1\n"
        "E_ge: at (X >= 2): A = 1\n"
        "E_gt: at (X > 2): B = 1\n"
    )
    m = bngsim.Model.from_antimony_string(text)
    res = _held(m).run(sample_times=[0.0, 1.0, 3.0], rtol=1e-10, atol=1e-12)
    assert res.species["A"][-1] == pytest.approx(1.0, abs=1e-12)
    assert res.species["B"][-1] == pytest.approx(1.0, abs=1e-12)


# ── D2(a): two fixed instants 1 ulp apart ───────────────────────────────────


def test_d2a_two_events_one_ulp_apart():
    """#1627 / D2(a): 0.3 vs 0.1*3 = 0.30000000000000004 execute as two distinct instants."""
    text = "species X; X = 1\nE1: at (time >= 0.3): X = X + 1\nE2: at (time >= 0.1*3): X = 2*X\n"
    m = bngsim.Model.from_antimony_string(text)
    res = _held(m).run(sample_times=[0.0, 0.2, 0.5], rtol=1e-10, atol=1e-12)
    # 0.3 < 0.1*3, so E1 runs first (1 -> 2), then E2 (2 -> 4).
    assert res.species["X"][-1] == pytest.approx(4.0, rel=1e-12)


def test_d2a_switch_and_event_one_ulp_apart():
    """D2(a): switch at 0.3 and event 1 ulp away (and swapped) run without CV_TOO_CLOSE."""
    t_lo = 0.3
    t_hi = math.nextafter(t_lo, math.inf)
    for c_val, te_val in [(t_lo, t_hi), (t_hi, t_lo)]:
        text = (
            f"species X, Y; X = 0; Y = 0; c = {c_val!r}; te = {te_val!r}\n"
            "J0: -> X; 2\n"
            "J1: -> Y; piecewise(X, time >= c, 0)\n"
            "E1: at (time >= te): X = 10\n"
        )
        m = bngsim.Model.from_antimony_string(text)
        res = _held(m).run(sample_times=[0.0, 0.2, 1.0], rtol=1e-10, atol=1e-12)
        # X jumps to 10 at te (~0.3) and grows at rate 2 -> X(1) = 10 + 2*0.7 = 11.4.
        assert res.species["X"][-1] == pytest.approx(10.0 + 2.0 * (1.0 - te_val), rel=1e-9)
        assert np.all(np.isfinite(res.species["Y"]))


# ── D6: chatter & Zeno guards ───────────────────────────────────────────────


def test_d6_zeno_cascade_is_refused():
    """D6: infinite same-instant cascade hits CASCADE_LIMIT and raises SimulationError."""
    text = (
        "species A; A = 0\n"
        "E1: at (time >= 1 && A == 0): A = 1\n"
        "E2: at (time >= 1 && A == 1): A = 0\n"
    )
    m = bngsim.Model.from_antimony_string(text)
    with pytest.raises(SimulationError):
        _held(m).run(sample_times=[0.0, 2.0], rtol=1e-8, atol=1e-10)


def test_d6_clamp_event_chatter_goes_dormant_and_runs_to_completion():
    """D6 / GH #95: a clamp event driven into chatter goes dormant instead of hanging."""
    text = "species X; X = 1\nJ0: X -> ; 10*X + 1e-11\nE_clamp: at (X < 0): X = 0\n"
    m = bngsim.Model.from_antimony_string(text)
    res = _held(m).run(sample_times=[0.0, 2.0, 5.0], rtol=1e-8, atol=1e-10)
    # It would go to -1e-12, far below the tolerances.
    np.testing.assert_allclose(res.species["X"], [1.0, math.exp(-20), 0.0], rtol=1e-3, atol=1e-10)


# ── D14: interior trigger screening ─────────────────────────────────────────


def test_d14_narrow_band_window_event_fires_on_coarse_grid():
    """D14: an event whose trigger opens and closes inside one CVODE step still fires."""
    text = "species X, N; X = 0; N = 0\nJ0: -> X; 1\nE1: at (X > 2.0 && X < 2.02): N = N + 1\n"
    m = bngsim.Model.from_antimony_string(text)
    res = _held(m).run(sample_times=[0.0, 5.0, 10.0], rtol=1e-6, atol=1e-8)
    assert res.species["N"][-1] == pytest.approx(1.0, abs=1e-12)


# ── Dynamic rescheduling (G7 steps 4 & 7) ───────────────────────────────────


def test_dynamic_reschedule_after_clock_reset():
    """G7 step 7: resetting a counter clock moves a downstream clock switch cleanly."""
    text = (
        "species C, Y; C = 0; Y = 0; te = 2; c = 4\n"
        "J0: -> C; 1\n"
        "J1: -> Y; piecewise(5, C >= c, 0)\n"
        "E1: at (time >= te): C = 0\n"
    )
    m = bngsim.Model.from_antimony_string(text)
    res = _held(m).run(sample_times=[0.0, 2.0, 4.0, 6.0, 8.0], rtol=1e-10, atol=1e-12)
    # Without reset C reaches 4 at t = 4; with reset at t = 2, C reaches 4 at t = 6.
    assert res.species["Y"][2] == pytest.approx(0.0, abs=1e-12)
    assert res.species["Y"][3] == pytest.approx(0.0, abs=1e-12)
    assert res.species["Y"][4] == pytest.approx(10.0, rel=1e-9)


def test_dynamic_reschedule_after_parameter_assignment():
    """G7 step 7: an event changing a non-constant parameter moves a scheduled time switch."""
    text = (
        "species Y; Y = 0; var c = 2\n"
        "J0: -> Y; piecewise(3, time >= c, 0)\n"
        "E1: at (time >= 1): c = 4\n"
    )
    m = bngsim.Model.from_antimony_string(text)
    res = _held(m).run(sample_times=[0.0, 2.0, 3.0, 4.0, 6.0], rtol=1e-10, atol=1e-12)
    assert res.species["Y"][2] == pytest.approx(0.0, abs=1e-12)
    assert res.species["Y"][3] == pytest.approx(0.0, abs=1e-12)
    assert res.species["Y"][4] == pytest.approx(6.0, rel=1e-9)


def test_reschedule_plans_the_rest_of_the_run_once_per_fire(monkeypatch):
    """G7 steps 4 & 7 (#2378): an event that moves the schedule gets its moved
    slots' sides at the fire (step 4) without planning the rest of the run;
    the rest is planned once, at step 7. Each reset of C flips ``C >= 0.5``
    off at the fire, and the time switches on Z are not moved by it."""
    from bngsim._held_engine import HeldEngine

    text = (
        "species C, Y, Z; C = 0; Y = 0; Z = 0\n"
        "J0: -> C; 1\n"
        "J1: -> Y; piecewise(1, C >= 0.5, 0)\n"
        "J2: -> Z; piecewise(1, time >= 0.25, 0) + piecewise(1, time >= 2.75, 0)\n"
        "E1: at (C >= 1): C = 0\n"
    )
    calls = {"step4": 0, "step7": 0, "replan": 0}
    reschedule, work_out = HeldEngine._reschedule, HeldEngine._work_out

    def counted_reschedule(self, *args, **kwargs):
        calls["step7" if args[5] else "step4"] += 1
        return reschedule(self, *args, **kwargs)

    def counted_work_out(self, *args, **kwargs):
        if kwargs.get("from_replan"):
            calls["replan"] += 1
        return work_out(self, *args, **kwargs)

    monkeypatch.setattr(HeldEngine, "_reschedule", counted_reschedule)
    monkeypatch.setattr(HeldEngine, "_work_out", counted_work_out)
    m = bngsim.Model.from_antimony_string(text)
    res = _held(m).run(sample_times=[0.0, 0.75, 1.75, 3.5], rtol=1e-10, atol=1e-12)
    # C resets at t = 1, 2, 3; Y grows over the second half of each unit.
    np.testing.assert_allclose(res.species["Y"], [0.0, 0.25, 0.75, 1.5], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(res.species["Z"], [0.0, 0.5, 1.5, 4.0], rtol=1e-9, atol=1e-12)
    assert calls["step4"] == 3
    assert calls["replan"] == calls["step7"] == 3


def test_moved_slots_are_read_at_the_fire_not_planned_between_fires():
    """#2378: E1 sets the clock's rate to 1e9 and E2, in the same batch, sets it
    back. Step 4 after E1 reads only the slots E1 moves; it no longer plans the
    whole run at the rate between the fires, which E3's periodic trigger on the
    clock had refused for about 2e9 crossings. E3 fires as C passes 0.05 (with
    time), 0.4, 0.8 and 1.2; Y also grows at 1 once C >= 0.5."""
    text = (
        "species C, Y; C = 0; Y = 0\n"
        "species R; R = 1\n"
        "J0: -> C; R\n"
        "J1: -> Y; piecewise(1, C >= 0.5, 0)\n"
        "E3: at (C - floor(C/0.4)*0.4 < 0.2) && (time > 0.05): Y = Y + 1\n"
        "E1: at (time >= 0.7), priority = 2: R = 1e9\n"
        "E2: at (time >= 0.7), priority = 1: R = 1\n"
    )
    m = bngsim.Model.from_antimony_string(text)
    res = _held(m).run(sample_times=[0.0, 0.5, 1.0, 1.5], rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(res.species["Y"], [0.0, 2.0, 3.5, 5.0], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(res.species["C"], [0.0, 0.5, 1.0, 1.5], rtol=1e-8, atol=1e-10)


# ── G9 surface landing & sliding-mode refusal ───────────────────────────────


def test_event_landing_on_equality_surface_parked_and_exits():
    """parked_event_onto: event sets B = 0 onto B == 0 without #1548 rest refusal."""
    text = (
        "species A, B, Y; A = 10; B = 1; Y = 0\n"
        "a = 0.5; q = 2; kb = 1; kp = 1; te = 1\n"
        "J1: A -> ; a*A\n"
        "J2: -> B; kp*piecewise(q - A, q - A > 0, 0)\n"
        "J3: -> Y; piecewise(kb, B == 0, 0)\n"
        "E1: at (time >= te): B = 0\n"
    )
    m = bngsim.Model.from_antimony_string(text)
    t_star = math.log(10.0 / 2.0) / 0.5
    res = _held(m).run(sample_times=[0.0, 1.0, 5.0], rtol=1e-10, atol=1e-12)
    assert res.species["Y"][-1] == pytest.approx(t_star - 1.0, rel=1e-8)


def test_event_landing_on_a_surface_starts_a_slide():
    """G8, G9: X comes to th at te, where the event sets it to th as well. The flows there are 1
    from below and -3 from above, so X stays, a quarter of the time above (issue #2057)."""
    text = (
        "species X, Y; X = 0; Y = 0; th = 1; te = 1; a = -3; b = 1\n"
        "J0: -> X; piecewise(a, X > th, b)\n"
        "J1: -> Y; piecewise(2, X > th, 0)\n"
        "E1: at (time >= te): X = th\n"
    )
    m = bngsim.Model.from_antimony_string(text)
    r = _held(m).run(sample_times=[0.0, 2.0], rtol=1e-8, atol=1e-10)
    assert r.species["X"][-1] == pytest.approx(1.0, rel=1e-12)
    assert r.species["Y"][-1] == pytest.approx(0.5, rel=1e-7)


# ── Run-state round trips & codegen parity ──────────────────────────────────


def test_round_trips_set_param_reset_save_concentrations_rerun_and_carry():
    """Full run-state round trips: set_param + revert, reset, save/set_concentration,
    start='initial', continued legs with EventCarry (baseline + pending delay), rerun."""
    text = (
        "species X, D; X = 1; D = 0; te = 2; gain = 5\n"
        "J0: -> X; 1\n"
        "E1: at (time >= te): X = X + gain\n"
        "E2: at 1.5 after (time >= te): D = 1\n"
    )
    m = bngsim.Model.from_antimony_string(text)
    sim = _held(m)

    # 1. Baseline run.
    r0 = sim.run(sample_times=[0.0, 2.0, 3.0, 4.0], rtol=1e-10, atol=1e-12)
    assert r0.species["X"][-1] == pytest.approx(10.0, rel=1e-9)
    assert r0.species["D"][2] == pytest.approx(0.0, abs=1e-12)
    assert r0.species["D"][3] == pytest.approx(1.0, abs=1e-12)

    # 2. set_param + revert.
    m.set_param("gain", 20.0)
    r_hi = sim.run(sample_times=[0.0, 2.0, 4.0], start="initial", rtol=1e-10, atol=1e-12)
    assert r_hi.species["X"][-1] == pytest.approx(25.0, rel=1e-9)
    m.set_param("gain", 5.0)
    r_rev = sim.run(sample_times=[0.0, 2.0, 4.0], start="initial", rtol=1e-10, atol=1e-12)
    assert r_rev.species["X"][-1] == pytest.approx(10.0, rel=1e-9)

    # 3. reset + save_concentrations + set_concentration.
    m.reset()
    m.save_concentrations()
    m.set_concentration("X", 10.0)
    r_conc = sim.run(sample_times=[0.0, 4.0], start="live", rtol=1e-10, atol=1e-12)
    assert r_conc.species["X"][-1] == pytest.approx(19.0, rel=1e-9)
    m.reset()

    # 4. Continued legs carry both trigger_was_true (E1 does not refire!) and pending E2 delay!
    leg1 = sim.run(sample_times=[0.0, 2.0, 3.0], start="initial", rtol=1e-10, atol=1e-12)
    assert leg1.species["X"][-1] == pytest.approx(9.0, rel=1e-9)
    assert leg1.species["D"][-1] == pytest.approx(0.0, abs=1e-12)
    leg2 = sim.run(sample_times=[3.0, 3.5, 4.0], start="live", rtol=1e-10, atol=1e-12)
    assert leg2.species["X"][-1] == pytest.approx(10.0, rel=1e-9)
    assert leg2.species["D"][1] == pytest.approx(1.0, abs=1e-12)
    assert leg2.species["D"][2] == pytest.approx(1.0, abs=1e-12)

    # 5. rerun() reproduces r0 on the held engine.
    r_re = r0.rerun()
    np.testing.assert_allclose(r_re.species["X"], r0.species["X"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r_re.species["D"], r0.species["D"], rtol=1e-12, atol=1e-12)


def test_codegen_compiled_matches_interpreted_on_events():
    """``codegen=True`` matches interpreted ``codegen=False`` on events."""
    text = (
        "species X, Y; X = 10; Y = 0; k = 0.4; te = 1.5\n"
        "J0: X -> ; k*X\n"
        "J1: -> Y; piecewise(X, X >= 4, 0)\n"
        "E1: at (time >= te): X = X + 3\n"
    )
    m = bngsim.Model.from_antimony_string(text)
    r_interp = bngsim.Simulator(m, method="ode", switches="held", codegen=False).run(
        sample_times=[0.0, 1.5, 3.0, 5.0], start="initial", rtol=1e-10, atol=1e-12
    )
    r_comp = bngsim.Simulator(m, method="ode", switches="held", codegen=True).run(
        sample_times=[0.0, 1.5, 3.0, 5.0], start="initial", rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(r_comp.species["X"], r_interp.species["X"], rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(r_comp.species["Y"], r_interp.species["Y"], rtol=1e-9, atol=1e-11)
