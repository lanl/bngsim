"""An event that reads a switch whose threshold the state has come to rest on is refused by name.

``A' = k*(2 - A)`` takes A to 2 and never past it: from 10 it stays above, from 0 below. A run is
within its tolerance of 2 by t ~ 20, and from there on rounding decides which side of ``A < 2`` it
is on. Where a rate law jumps there the run is refused (`test_state_switch_rest_refusal.py`). Where
only an event reads the switch, in a function or in its own text, the run gave the answer of
whichever side it was on, from both starts, with nothing said.

An event is now read with A a rounding error to each side of 2, and the run is refused where what
the event sets, when it fires, how long it waits or what it goes before is not the same on both.
Everything else runs, and each expected value here is a closed form.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest

REFUSED = "come to rest on the surface.*set by rounding, not by the model"

# W(60) is 180 with no event, and seen is 1 from A = 0 and 0 from A = 10.
_RELAX = """
species A, W; A = {a0}; W = 0; k = 1; rest = 2; thr = {thr}; kb = 3
A' = k*(rest - A); W' = kb
seen := piecewise(1, A < thr, 0)
"""


def _run(text, n_points=61, tol=1e-8, t_end=60.0, **kw):
    sim = bngsim.Simulator(bngsim.Model.from_antimony_string(text), method="ode", **kw)
    return sim.run(t_span=(0.0, t_end), n_points=n_points, rtol=tol, atol=tol)


def _last(result, name="W"):
    return float(np.asarray(result.species)[-1, list(result.species_names).index(name)])


#: By what reads the switch: the events, and what the message says of the two sides.
READS = {
    "assignment": (
        "E1: at (time > 30): W = W + 100*seen",
        "it sets W to 90 where that residual is below 0 and to 190 where it is above",
    ),
    "assignment, in its own text": (
        "E1: at (time > 30): W = W + 100*piecewise(1, A < thr, 0)",
        "it sets W to 90 where that residual is below 0 and to 190 where it is above",
    ),
    "assignment, as a delay ends": (
        "E1: at 5 after (time > 30), fromTrigger = false: W = W + 100*seen",
        "it sets W to 105 where that residual is below 0 and to 205 where it is above",
    ),
    "trigger, with the time": (
        "E1: at (time > 30 && seen > 0.5): W = W + 100",
        "whether its trigger turns true here",
    ),
    "trigger, on the other side": (
        "E1: at (time > 30 && seen < 0.5): W = W + 100",
        "whether its trigger turns true here",
    ),
    "trigger, in its own text": (
        "E1: at (time > 30 && A < thr): W = W + 100",
        "whether its trigger turns true here",
    ),
    "trigger, alone": (
        "E1: at (seen > 0.5): W = W + 100",
        "whether its trigger turns true here",
    ),
    "trigger, alone in its own text": (
        "E1: at (A < thr): W = W + 100",
        "whether its trigger turns true here",
    ),
    "trigger, with another state": (
        "E1: at (seen > 0.5 && W > 90): W = W + 100",
        "whether its trigger turns true here",
    ),
    "trigger that has to hold for the delay": (
        "E1: at 5 after (time > 30 && seen > 0.5), persistent = false: W = W + 100",
        "whether its trigger turns true here",
    ),
    "delay": (
        "E1: at (1 + 9*seen) after (time > 30): W = 0",
        "its delay is 1 where that residual is below 0 and 10 where it is above",
    ),
    "priority": (
        "E1: at (time > 30), priority = 10*seen: W = 2*W\n"
        "E2: at (time > 30), priority = 5: W = W + 100",
        "its priority, and so which event goes first here",
    ),
}


@pytest.mark.parametrize("tol, n_points", [(1e-6, 2), (1e-8, 61), (1e-10, 2)])
@pytest.mark.parametrize("a0", [10, 0], ids=["from above", "from below"])
@pytest.mark.parametrize("reads", READS)
def test_an_event_that_reads_a_switch_at_rest_is_refused(reads, a0, tol, n_points):
    events, says = READS[reads]
    with pytest.raises(bngsim.SimulationError, match=REFUSED) as refused:
        _run(_RELAX.format(a0=a0, thr=2) + events, n_points, tol)
    assert "that event 'E1' reads" in str(refused.value)
    assert says in str(refused.value)


#: W(60) where seen is 1, and where it is 0.
EXACT = {
    "assignment": (280, 180),
    "assignment, in its own text": (280, 180),
    "assignment, as a delay ends": (280, 180),
    "trigger, with the time": (280, 180),
    "trigger, on the other side": (180, 280),
    "trigger, in its own text": (280, 180),
    "trigger, with another state": (280, 180),
    "trigger that has to hold for the delay": (265, 180),  # W as the trigger turned, and 100
    "delay": (60, 87),
    "priority": (280, 270),
}


@pytest.mark.parametrize("apart", [1e-3, 1.0])
@pytest.mark.parametrize("a0", [10, 0], ids=["from above", "from below"])
@pytest.mark.parametrize("reads", EXACT)
def test_a_state_that_rests_beside_the_threshold_runs(reads, a0, apart):
    for seen, thr in ((0, 2 - apart), (1, 2 + apart)):
        got = _last(_run(_RELAX.format(a0=a0, thr=thr) + READS[reads][0]))
        assert got == pytest.approx(EXACT[reads][1 - seen], rel=1e-7)


@pytest.mark.parametrize("tol", [1e-6, 1e-8, 1e-10])
def test_a_delay_that_the_trigger_has_to_outlast_is_refused(tol):
    """It turns true with A well below 2, and has to hold until A has come to rest there."""
    event = "E1: at 40 after (time > 1 && seen > 0.5), persistent = false: W = W + 100"
    with pytest.raises(bngsim.SimulationError, match=REFUSED):
        _run(_RELAX.format(a0=0, thr=2) + event, tol=tol)


@pytest.mark.parametrize("rate", ["3", "3 - B/100"], ids=["steadily", "ever slower"])
@pytest.mark.parametrize("text", ["seen > 0.5", "A < thr"])
@pytest.mark.parametrize("a0", [10, 0], ids=["from above", "from below"])
def test_a_trigger_that_waits_for_another_species_is_refused(a0, text, rate):
    """It turns as B comes to 100, at 33 or 41, with A at rest since 20."""
    event = f"species B; B = 0; B' = {rate}\nE1: at (B > 100 && {text}): W = W + 100"
    with pytest.raises(bngsim.SimulationError, match=REFUSED) as refused:
        _run(_RELAX.format(a0=a0, thr=2) + event)
    assert "residual 'A-thr'" in str(refused.value) or "residual 'thr-A'" in str(refused.value)


@pytest.mark.parametrize("rate", [1, 3])
@pytest.mark.parametrize("a0", [10, 0], ids=["from above", "from below"])
@pytest.mark.parametrize("opens", ["B > 45 && A < 2", "B > 45 && B < 53 && seen > 0.5"])
def test_a_trigger_whose_other_half_stops_the_run_is_refused(opens, a0, rate):
    """Where the run has A below 2 it stops as B crosses 45, with that switch on its far side by
    the time the event is read."""
    model = f"""
    species A, B, W; A = {a0}; B = 0; W = 0
    A' = {rate}*(2 - A); B' = 1; W' = 0
    seen := piecewise(1, A < 2, 0)
    E1: at ({opens}): W = W + 100
    """
    for tol in (1e-5, 1e-6, 1e-8):
        for n_points in (2, 61):
            with pytest.raises(bngsim.SimulationError, match=REFUSED):
                _run(model, n_points, tol, t_end=70.0)


def test_a_state_that_goes_back_to_where_it_came_from_was_not_past_the_threshold():
    """A comes to 2 from above, and a pulse at 45 takes it up again. It is never below 2, and the
    run that has it there by rounding has it on its way back."""
    model = """
    species A, B, W; A = 10; B = 0; W = 1
    A' = 0.7*(2 + 0.5*exp(-((time - 45)/2)^2) - A); B' = 0.5 + 0.02*B; W' = 0
    E1: at (B > 25 && A < 2): W = 2*W
    """
    for tol in (1e-5, 1e-6, 1e-7, 1e-8, 1e-9):
        for n_points in (2, 61):
            try:
                got = _last(_run(model, n_points, tol, t_end=70.0))
            except bngsim.SimulationError as refused:
                assert "set by rounding, not by the model" in str(refused)
            else:
                assert got == 1


@pytest.mark.parametrize("sets", ["A = 0.8", "A = 0.8, B = 1"])
def test_a_trigger_that_fell_by_rounding_does_not_rise_as_an_event_sets_the_state(sets):
    """A is below 2 throughout, and E1's trigger true."""
    model = f"""
    species A, B, W; A = 0; B = 0; W = 0
    A' = 0.7*(2 - A); B' = 0; W' = 0
    E1: at (A < 2): W = W + 100
    E2: at (time > 24): {sets}
    """
    for tol in (1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10):
        for n_points in (2, 61):
            try:
                got = _last(_run(model, n_points, tol, t_end=40.0))
            except bngsim.SimulationError as refused:
                assert "set by rounding, not by the model" in str(refused)
            else:
                assert got == 0


@pytest.mark.parametrize("tol", [1e-3, 1e-5, 1e-7])
@pytest.mark.parametrize("rate", [1e8, 1e9, 1e10])
@pytest.mark.parametrize("speed", [0.4, -0.3])
def test_a_state_that_follows_another_over_the_threshold_at_once_runs(speed, rate, tol):
    """A is where S has it, and its own flow there is mostly the solver's error."""
    over = ">" if speed > 0 else "<"
    for driver in (
        f"S := 1 + {speed}*(time - 7)",
        f"species S; S = {1 - 7 * speed}; S' = {speed}",
    ):
        model = f"""
        {driver}
        species A, W; A = {1 - 7 * speed}; W = 0
        A' = {rate}*(S - A); W' = 0
        E1: at (A {over} 1): W = W + 1
        """
        assert _last(_run(model, 16, tol, t_end=15.0)) == 1


@pytest.mark.parametrize("opens", [36.0, 44.0, 52.0])
@pytest.mark.parametrize("a0, tol", [(0.5, 1e-8), (10, 1e-8), (0.5, 1e-6)])
def test_it_is_refused_on_either_side_of_the_switch(a0, tol, opens):
    """B is a curve, so the run has no stop where it passes its threshold; and where rounding has
    left A above 2 the trigger does not turn. There is nothing between the start and the last row
    to ask at but the solver's own steps."""
    model = f"""
    model e
    species A, B, W; A = {a0}; B = 0; W = 0;
    A' = 0.7*(2 - A); B' = 1 - B/100;
    E1: at (B > {100 * (1 - math.exp(-opens / 100))!r} && A < 2): W = W + 100;
    end
    """
    with pytest.raises(bngsim.SimulationError, match=REFUSED):
        _run(model, n_points=2, tol=tol)


@pytest.mark.parametrize("n_points", [2, 7])
def test_a_step_that_ends_past_the_threshold_is_no_crossing(n_points):
    """One step of the solver brings A from further off than the run's tolerance to just below 2,
    by its own error. A never gets there, so W is 180 at the end; with the event it was 280."""
    model = """
    model e
    species A, W, B; A = 3.5; W = 0; B = 0;
    A' = 1.9*(2 - A); W' = 3; B' = 1 - 0.01*B;
    E1: at (B > 3.246144041096799 && A < 2): W = W + 100;
    end
    """
    with pytest.raises(bngsim.SimulationError, match=REFUSED):
        _run(model, n_points=n_points, tol=1e-6)


def test_a_state_that_comes_back_to_the_threshold_it_started_on_is_refused():
    """A starts on 2, where the model has it. A pulse takes it off, and it comes back from above,
    with no row or event to see it in between."""
    model = """
    model e
    species A, B, W; A = 2; B = 0; W = 0;
    A' = 2 + exp(-(time - 8)^2) - A; B' = 1 - B/100;
    E1: at (B > 35.6 && A < 2): W = W + 100;
    end
    """
    with pytest.raises(bngsim.SimulationError, match=REFUSED):
        _run(model, n_points=2)


@pytest.mark.parametrize("rate", [1e2, 1e4, 1e6])
def test_a_stiff_state_that_does_cross_is_not_refused(rate):
    """A follows a slow B over the threshold, and its flow at the end of a step is mostly error."""
    model = f"""
    model e
    species A, B, W; A = 1; B = 1; W = 0;
    A' = {rate}*(B - A); B' = 0.05*(4 - B);
    E1: at (A > 2): W = W + 100;
    end
    """
    assert _last(_run(model, tol=1e-6)) == pytest.approx(100)


@pytest.mark.parametrize("a0", [10, 0], ids=["from above", "from below"])
@pytest.mark.parametrize("opens", [30.0, 41.3])
def test_what_would_happen_after_the_end_refuses_no_run(opens, a0):
    """The solver's last step goes past the end of the run, and the trigger may open there."""
    model = f"""
    model e
    species A, B, W; A = {a0}; B = 0; W = 0;
    A' = 2 - A; B' = 1 - B/100;
    E1: at (B > {100 * (1 - math.exp(-opens / 100))!r} && A < 2): W = W + 100;
    end
    """
    for tol in (1e-6, 1e-8):
        for before in (0.5, 1.0, 3.0, 8.0):
            assert _last(_run(model, 2, tol, opens - before)) == 0
        with pytest.raises(bngsim.SimulationError, match=REFUSED):
            _run(model, 2, tol, opens + 0.3)


#: Events that read two switches, each with a state at rest on it.
TOGETHER = {
    "both, in a function": "E1: at (time > 30): W = W + 100*piecewise(1, A < 2 && C < 2, 0)",
    "either, in a function": "E1: at (time > 30): W = W + 100*piecewise(1, A < 2 || C < 2, 0)",
    "a product": "E1: at (time > 30): W = W + 100*piecewise(1, A < 2, 0)*piecewise(1, C < 2, 0)",
    "both, in a trigger": "E1: at (time > 30 && A < 2 && C < 2): W = W + 100",
    "either, in a trigger": "E1: at (time > 30 && (A < 2 || C < 2)): W = W + 100",
    "either, past a species": "E1: at (B > 30 && (A < 2 || C < 2)): W = W + 100",
    "a delay": "E1: at (1 + 9*piecewise(1, A < 2 || C < 2, 0)) after (time > 30): W = W + 100",
    "a trigger that has to hold": (
        "E1: at 20 after (time > 20 && (A < 2 || C < 2)), persistent = false: W = W + 100"
    ),
}


@pytest.mark.parametrize("a0, c0, kc", [(10, 10, 1), (0, 0, 1), (10, 5, 1.3), (0, 1, 1.3)])
@pytest.mark.parametrize("reads", TOGETHER)
def test_two_switches_at_rest_are_read_together(reads, a0, c0, kc):
    """With both on one side by rounding, neither alone changes what the event reads."""
    model = (
        f"species A, B, C, W; A = {a0}; B = 0; C = {c0}; W = 0\n"
        f"A' = 2 - A; B' = 1; C' = {kc}*(2 - C)\n{TOGETHER[reads]}"
    )
    for tol in (1e-6, 1e-8, 1e-9):
        for n_points in (2, 61):
            with pytest.raises(bngsim.SimulationError, match=REFUSED):
                _run(model, n_points, tol)


@pytest.mark.parametrize("tol", [1e-6, 1e-8, 1e-9, 1e-10])
@pytest.mark.parametrize("first", ["", "E1: at (B > 25 && A < 2): Z = Z + 1"])
def test_a_threshold_that_is_crossed_does_not_hide_one_at_rest(first, tol):
    """As B crosses 25, the trigger of E2 is near that threshold and near the one C rests on."""
    with pytest.raises(bngsim.SimulationError, match=REFUSED):
        _run(
            f"""
            species A, B, C, W, Z; A = 0; B = 0; C = 0.5; W = 0; Z = 0
            A' = 1.5 - A; B' = 0.5 + 0.02*B; C' = 2 - C; W' = 0; Z' = 0
            seen := piecewise(1, A < 2, 0); cseen := piecewise(1, C < 2, 0)
            {first}
            E2: at (B > 25 && seen + cseen > 1.5), t0 = false: W = W + 100
            """,
            n_points=2,
            tol=tol,
        )


def test_many_switches_at_rest_are_read_together():
    some = range(8)
    any_below = " || ".join(f"A{i} < 2" for i in some)
    model = "\n".join(
        [f"species W; W = 0\nspecies A{i}; A{i} = {3 + i}; A{i}' = 2 - A{i}" for i in some]
        + [f"E1: at (time > 30): W = W + piecewise(1, {any_below}, 0)"]
    )
    with pytest.raises(bngsim.SimulationError, match=REFUSED):
        _run(model)


@pytest.mark.parametrize("tol", [1e-6, 1e-8, 1e-10])
@pytest.mark.parametrize("a0", [10, 0], ids=["from above", "from below"])
@pytest.mark.parametrize(
    "thr, events",
    [
        (7, "E0: at (time > 30): thr = 2\nE1: at (time > 45): W = W + 100*seen"),
        (
            7,
            "E0: at (time > 30), priority = 2: thr = 2\n"
            "E1: at (time > 30), priority = 1, fromTrigger = false: W = W + 100*seen",
        ),
        (0, "E0: at (time > 30): thr = 2\nE1: at (seen > 0.5): W = W + 100"),
    ],
    ids=["read later", "read at the same instant", "a trigger"],
)
def test_a_threshold_set_to_where_the_state_rests_is_refused(thr, events, a0, tol):
    with pytest.raises(bngsim.SimulationError, match=REFUSED):
        _run(_RELAX.format(a0=a0, thr=thr) + events, tol=tol)


@pytest.mark.parametrize("off", [1e-8, -1e-8, 3e-8, -3e-8])
def test_a_start_a_little_beside_the_threshold(off):
    """It is the model's side for as long as A has not moved, and A comes to rest on 2."""
    event = "E1: at (time > 30): W = W + 100*seen"
    with pytest.raises(bngsim.SimulationError, match=REFUSED):
        _run(_RELAX.format(a0=2 + off, thr=2) + event)
    still = _RELAX.format(a0=2 + off, thr=2).replace("k = 1", "k = 0")
    assert _last(_run(still + event)) == pytest.approx(180 if off > 0 else 280, rel=1e-7)


@pytest.mark.parametrize("tol", [1e-6, 1e-8, 1e-10])
@pytest.mark.parametrize("n_points", [2, 61])
def test_a_gate_that_opens_while_the_state_is_away_is_refused(n_points, tol):
    """A leaves 2 about t = 40 and comes back. What the trigger held before is of no use then: with
    it, E1 fired two or three times."""
    model = """
    species A, B, W, Z; A = 0; B = 0; W = 0; Z = 0
    A' = 2 - exp(-((time - 40)/2)^2) - A; B' = 1; Z' = 0; W' = 0
    E0: at (time > 30): Z = 1
    E1: at (B > 41 && A < 2): W = W + 100
    """
    with pytest.raises(bngsim.SimulationError, match=REFUSED):
        _run(model, n_points, tol, 80.0)


@pytest.mark.parametrize("tol", [1e-6, 1e-8, 1e-10])
def test_what_is_assigned_may_read_another_switch_at_rest(tol):
    """Whether E1 does anything depends on C, which its trigger does not read."""
    model = """
    species A, C, W; A = 0; C = 0.5; W = 0
    A' = 1.9*(2 - A); C' = 1.3*(2 - C); W' = 0
    E1: at (time > 30 && A < 2): W = W + 100*piecewise(1, C < 2, 0)
    """
    with pytest.raises(bngsim.SimulationError, match=REFUSED):
        _run(model, tol=tol)


@pytest.mark.parametrize("cut", [None, 30.0])
@pytest.mark.parametrize("tol", [1e-6, 1e-8, 1e-10])
def test_a_trigger_that_fell_by_rounding_does_not_rise_again(tol, cut):
    """A is below 2 throughout, so E1 never fires. Rounding takes A over 2, and a pulse back."""
    model = bngsim.Model.from_antimony_string("""
    species A, W; A = 0; W = 0
    A' = 0.7*(2 - 0.5*exp(-((time - 40)/2)^2) - A); W' = 0
    E1: at (A < 2): W = W + 100
    """)
    sim = bngsim.Simulator(model, method="ode")
    try:
        if cut is not None:
            sim.run(t_span=(0.0, cut), n_points=2, rtol=tol, atol=tol)
        last = sim.run(t_span=(cut or 0.0, 50.0), n_points=2, rtol=tol, atol=tol)
    except bngsim.SimulationError as refused:
        assert "set by rounding, not by the model" in str(refused)
    else:
        assert _last(last) == 0


@pytest.mark.parametrize("tol", [1e-6, 1e-8])
def test_a_run_that_a_stop_condition_ends_is_asked_there(tol):
    model = """
    species A, B, W; A = 0; B = 0; W = 0
    A' = 1.9*(2 - A); B' = 1 - B/100; W' = 0
    E1: at (B > 33.5 && A < 2): W = W + 100
    """
    for stop, refused in ((34.5, True), (33.51, True), (33.4, False)):
        sim = bngsim.Simulator(bngsim.Model.from_antimony_string(model), method="ode")
        sim.add_stop_condition(f"B > {stop}")
        ends = bngsim.SimulationError if refused else bngsim.StopConditionMet
        with pytest.raises(ends, match=REFUSED if refused else None):
            sim.run(t_span=(0.0, 200.0), n_points=2, rtol=tol, atol=tol)


def test_a_slow_crossing_is_one_in_a_short_run_that_goes_on_too():
    """A is over 2 from t = 29.3, and moves by less than the tolerance in the second run."""
    model = bngsim.Model.from_antimony_string("""
    species A, W; A = 1.999999121; W = 0
    A' = 3e-8*(1 + 1e-9*A); W' = 0
    E1: at (time > 30.5): W = W + 100*piecewise(1, A < 2, 0)
    """)
    sim = bngsim.Simulator(model, method="ode")
    sim.run(t_span=(0.0, 30.45), n_points=2, rtol=1e-8, atol=1e-8)
    last = sim.run(t_span=(30.45, 30.55), n_points=2, rtol=1e-8, atol=1e-8)
    assert _last(last) == 0


@pytest.mark.parametrize("cut", [None, 5.5, 20.0])
@pytest.mark.parametrize("tol", [1e-4, 1e-6, 1e-8])
def test_a_dose_far_below_the_tolerance_is_still_one(tol, cut):
    """X starts to grow as L is dosed, and stays far below its tolerance."""
    model = bngsim.Model.from_antimony_string("""
    species L, R, X, W; L = 0; R = 1; X = 0; W = 0
    L' = 0; R' = -1e-3*L*R; X' = 1e-3*L*R; W' = 0
    E0: at (time > 5): L = 1e-6
    E1: at (time > 30): W = W + 100*piecewise(1, X > 0, 0)
    """)
    sim = bngsim.Simulator(model, method="ode")
    if cut is not None:
        sim.run(t_span=(0.0, cut), n_points=2, rtol=tol, atol=tol)
    last = sim.run(t_span=(cut or 0.0, 60.0), n_points=2, rtol=tol, atol=tol)
    assert _last(last) == 100


def test_a_trigger_that_opens_and_shuts_between_two_rows_is_refused():
    """B is above 1 from 29.9 to 34.1 alone."""
    model = """
    model e
    species A, B, W; A = 0.5; B = 0; W = 0;
    A' = 0.7*(2 - A); B' = 1.2*(-2)*((time - 32)/5)/5*exp(-((time - 32)/5)^2);
    E1: at (B > 1 && A < 2): W = W + 100;
    end
    """
    with pytest.raises(bngsim.SimulationError, match=REFUSED):
        _run(model, n_points=2, tol=1e-8)


@pytest.mark.parametrize("cut", [5.0, 25.0, 30.0])
@pytest.mark.parametrize("a0", [10, 0], ids=["from above", "from below"])
def test_a_run_cut_in_two_is_refused_as_one_is(a0, cut):
    model = bngsim.Model.from_antimony_string(_RELAX.format(a0=a0, thr=2) + READS["assignment"][0])
    sim = bngsim.Simulator(model, method="ode")
    sim.run(t_span=(0.0, cut), n_points=2, rtol=1e-8, atol=1e-8)
    with pytest.raises(bngsim.SimulationError, match=REFUSED):
        sim.run(t_span=(cut, 60.0), n_points=2, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("cut", [None, 20.0, 40.0])
@pytest.mark.parametrize("tol, later", [(1e-4, 1e-3), (1e-5, 1e-4), (1e-6, 1e-5)])
def test_the_side_a_state_came_from_outlasts_a_cut(tol, later, cut):
    """A comes to 2 from above and is taken up again from 45 on. As the gate opens, soon after,
    it is still within the tolerance of 2, and is below it only by rounding."""
    model = bngsim.Model.from_antimony_string(f"""
    species A, B, W; A = 10; B = 0; W = 1
    A' = 2 - A + piecewise(0.5, time >= 45, 0); B' = 1; W' = 0
    E1: at (B > {45 + later!r} && A < 2): W = 2*W
    """)
    sim = bngsim.Simulator(model, method="ode")
    with pytest.raises(bngsim.SimulationError, match=REFUSED):
        for start, end in [(0.0, 60.0)] if cut is None else [(0.0, cut), (cut, 60.0)]:
            sim.run(t_span=(start, end), n_points=2, rtol=tol, atol=tol)


@pytest.mark.parametrize("tol", [1e-4, 1e-6, 1e-7, 1e-9])
@pytest.mark.parametrize("a0", [10, 0], ids=["from above", "from below"])
def test_a_threshold_that_is_on_the_resting_state_for_a_moment_is_refused(a0, tol):
    with pytest.raises(bngsim.SimulationError, match=REFUSED):
        _run(
            f"""
            species A, B, W; A = {a0}; B = 0; W = 0; A' = 2 - A; B' = 1; W' = 0
            thr := piecewise(2, B > 30 && B < 30.001, 50)
            E1: at (A > thr): W = W + 100
            """,
            n_points=2,
            tol=tol,
        )


@pytest.mark.parametrize("trigger", ["A*C > {thr}", "load > {thr}", "A*C > {thr} && B > 10"])
def test_a_trigger_on_a_product_is_read_like_one_on_a_sum(trigger):
    """A*C comes to 6 from below: refused with the threshold there, run with it a little off."""
    model = """
    species A, B, C, W; A = 0; B = 0; C = 3; W = 0; A' = 2 - A; B' = 1; C' = 0; W' = 0
    load := A*C
    E1: at ({trigger}): W = W + 1
    """
    with pytest.raises(bngsim.SimulationError, match=REFUSED):
        _run(model.format(trigger=trigger.format(thr=6)))
    assert _last(_run(model.format(trigger=trigger.format(thr=5.99)))) == 1
    assert _last(_run(model.format(trigger=trigger.format(thr=6.01)))) == 0


def test_a_state_set_between_two_runs_settles_its_side():
    """Set onto the threshold, A is not below it."""
    model = bngsim.Model.from_antimony_string(_RELAX.format(a0=0, thr=2) + READS["assignment"][0])
    sim = bngsim.Simulator(model, method="ode")
    sim.run(t_span=(0.0, 25.0), n_points=2, rtol=1e-8, atol=1e-8)
    model.set_concentration("A", 2.0)
    assert _last(sim.run(t_span=(25.0, 60.0), n_points=2, rtol=1e-8, atol=1e-8)) == (
        pytest.approx(180, rel=1e-7)
    )


@pytest.mark.parametrize("a0, right", [(10, 180), (0, 280)])
def test_an_event_before_the_state_comes_to_rest_runs(a0, right):
    got = _last(_run(_RELAX.format(a0=a0, thr=2) + "E1: at (time > 3): W = W + 100*seen"))
    assert got == pytest.approx(right, rel=1e-7)


def test_a_sensitivity_run_is_refused_too():
    text = _RELAX.format(a0=10, thr=2) + READS["assignment"][0]
    with pytest.raises(bngsim.SimulationError, match=REFUSED):
        _run(text, sensitivity_params=["kb"])


@pytest.mark.parametrize(
    "events, right",
    [
        ("E0: at (time > 20): A = 5\nE1: at (time > 21): W = W + 100*seen", 180),
        ("E0: at (time > 20): A = 1\nE1: at (time > 21): W = W + 100*seen", 280),
        (
            "E0: at (time > 30), priority = 2: A = 5\n"
            "E1: at (time > 30), priority = 1, fromTrigger = false: W = W + 100*seen",
            180,
        ),
        ("E0: at (time > 20): A = 2\nE1: at (time > 30): W = W + 100*seen", 180),
    ],
    ids=["above", "below", "at the same instant", "onto the threshold"],
)
@pytest.mark.parametrize("a0", [10, 0], ids=["from above", "from below"])
def test_an_event_that_sets_the_state_settles_its_side(events, right, a0):
    got = _last(_run(_RELAX.format(a0=a0, thr=2) + events))
    assert got == pytest.approx(right, rel=1e-7)


#: States that come to a threshold and are not at rest there by rounding alone, and W at the end.
RUNS = {
    "a cap, which the flow goes over": (
        "species A, W; A = 0; W = 0; cap = 2.1; A' = piecewise(1, A < cap, 0); W' = 0\n"
        "seen := piecewise(1, A < cap, 0)\nE1: at (time > 30): W = W + 100*seen",
        0,
    ),
    "a cap the event reads": (
        "species A, W; A = 0; W = 0; cap = 2.1; A' = piecewise(0, A >= cap, 1); W' = 0\n"
        "E1: at (time > 30): W = W + 100*piecewise(1, A >= cap, 0)",
        100,
    ),
    "a crossing": (
        "species A, W; A = 0; W = 0; A' = 3 - A; W' = 0\n"
        "seen := piecewise(1, A > 2, 0)\nE1: at (seen > 0.5): W = W + 100",
        100,
    ),
    "a stiff state that crosses": (
        "species A, B, W; A = 0; B = 0; W = 0; B' = 0.05; A' = 1e5*(B - A); W' = 0\n"
        "seen := piecewise(1, A > 2, 0)\nE1: at (seen > 0.5): W = W + 100",
        100,
    ),
    "a clamp on what dies out": (
        "species V, W; V = 5; W = 0; V' = -V; W' = 0\nE1: at (V < 0): V = 0",
        0,
    ),
    "a clamp through a function": (
        "species V, W; V = 5; W = 0; V' = -V; W' = 0\n"
        "neg := piecewise(1, V < 0, 0)\nE1: at (neg > 0.5): V = 0",
        0,
    ),
    "a start on the threshold": (
        "species A, W; A = 2; W = 0; A' = 2 - A; W' = 0\n"
        "seen := piecewise(1, A < 2, 0)\nE1: at (time > 30): W = W + 100*seen",
        0,
    ),
    "what grows from nearly nothing": (
        "species V, W; V = 1e-12; W = 0; V' = 0.05*V; W' = 0\n"
        "E1: at (time > 30): W = W + 100*piecewise(1, V > 0, 0)",
        100,
    ),
    "what starts at 0 and grows": (
        "species A, B, C, W; A = 1; B = 0; C = 0; W = 0; W' = 0\n"
        "A' = -A/10; B' = (A - B)/10; C' = B/10\nE1: at (C > 0): W = W + 100",
        100,
    ),
    "what is set back to 0 and grows": (
        "species A, B, C, W; A = 0; B = 1; C = 1; W = 0; W' = 0\n"
        "A' = -A/10; B' = (A - B)/10; C' = B/10 - C/10\n"
        "E0: at (time > 20): A = 1, B = 0, C = 0\nE1: at (C > 0): W = W + 100",
        100,
    ),
    "what is set back to 0 and grows slowly": (
        "species A, B, C, D, W; A = 0; B = 0; C = 0; D = 0; W = 0; W' = 0\n"
        "A' = -A/10; B' = (A - B)/10; C' = B/1000 - C/10; D' = C/1e6\n"
        "E0: at (time > 5): A = 1, B = 0, C = 0, D = 0\n"
        "E1: at (D > 0 && A < 0.9): W = W + 100",
        100,
    ),
    "the end of a slow cascade": (
        "species A, B, C, D, W; A = 1; B = 0; C = 0; D = 0; W = 0; W' = 0\n"
        "A' = -A/10; B' = (A - B)/10; C' = B/1000 - C/10; D' = C/1000\n"
        "E1: at (D > 0 && A < 0.9): W = W + 100",
        100,
    ),
    "a switch that does not jump": (
        "species A, W; A = 10; W = 0; A' = 2 - A; W' = 0\n"
        "over := piecewise(A - 2, A > 2, 0)\nE1: at (time > 30): W = W + 100 + over",
        100,
    ),
}


@pytest.mark.parametrize("tol", [1e-6, 1e-8, 1e-10])
@pytest.mark.parametrize("case", RUNS)
def test_a_state_that_is_not_at_rest_by_rounding_runs(case, tol):
    text, right = RUNS[case]
    for n_points in (2, 61):
        assert _last(_run(text, n_points, tol)) == pytest.approx(right, abs=100 * tol)


@pytest.mark.parametrize("reads", ["C > 0", "C > 0 && A < 0.99"])
@pytest.mark.parametrize("t_start", [0.0, 5.0])
def test_what_starts_at_0_and_grows_is_not_at_rest(t_start, reads):
    """C is far below the tolerance as its event fires. A run from 5 reads it some steps on."""
    model = bngsim.Model.from_antimony_string(
        "species A, B, C, W; A = 1; B = 0; C = 0; W = 0\n"
        "A' = -A/10; B' = (A - B)/10; C' = B/1000; W' = 0\n"
        f"E1: at ({reads}): W = W + 100"
    )
    sim = bngsim.Simulator(model, method="ode")
    for tol in (1e-6, 1e-8, 1e-10):
        model.reset()
        assert _last(sim.run(t_span=(t_start, 60.0), n_points=2, rtol=tol, atol=tol)) == 100


@pytest.mark.parametrize("a0", [10, 0], ids=["from above", "from below"])
def test_a_switch_that_no_event_reads_refuses_no_run(a0):
    event = "E1: at (time > 30): W = W + 100"
    for tol in (1e-6, 1e-8, 1e-10):
        got = _last(_run(_RELAX.format(a0=a0, thr=2) + event, tol=tol))
        assert got == pytest.approx(280, rel=10 * tol)


# X falls to q = a/b and stays there. The two events keep `up` at whether X > q, and as up
# multiplies a rate that is 0 there, Z is the same however often rounding sets it. The column of
# `up` itself is not determined.
_FLAG = """
species X, Z, N, up; X = 2; Z = 1; N = 0; up = {first}; a = 1.5; b = 1; k = 3; q := a/b
-> X; a
X -> ; b*X
-> Z; {rate}
E1: at (X > q): up = {on}
E2: at (X <= q): up = 0{also}
"""


@pytest.mark.parametrize("tol", [1e-6, 1e-8, 1e-10])
def test_a_flag_no_rate_heeds_where_the_state_rests_runs(tol):
    text = _FLAG.format(first=1, on=1, rate="k*up*(X - q)", also="")
    assert _last(_run(text, tol=tol), "Z") == pytest.approx(1 + 3 * 0.5, abs=100 * tol)


@pytest.mark.parametrize(
    "first, on, rate, also",
    [
        (1, 1, "k*up", ""),
        (1, 1, "k*up*(X - q)", ", N = N + 1"),
        (1, 1, "k*up*(X - q)", "\nE3: at (time > 50): Z = Z + 5*up"),
        (1, 1, "k*up*piecewise(1, time > 50, 0)", ""),
        # up is 5 for as long as X has not been on the other side.
        (5, 1, "k*up*(X - q)", "\nE3: at (time > 50): X = 5"),
        # up says when rounding last took X over q.
        (1, "1 + time", "k*up*(X - q)", "\nE3: at (time > 50): X = 5"),
    ],
    ids=[
        "the flag multiplies a rate that is not 0",
        "a count",
        "a later event reads the flag",
        "what the flag multiplies is switched on later",
        "the flag starts at a value no event sets",
        "the flag is set to the time",
    ],
)
def test_a_flag_that_goes_on_to_matter_is_refused(first, on, rate, also):
    with pytest.raises(bngsim.SimulationError, match=REFUSED):
        _run(_FLAG.format(first=first, on=on, rate=rate, also=also))
