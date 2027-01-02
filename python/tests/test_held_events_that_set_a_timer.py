"""Held engine (``switches='held'``): events that set a timer onto another event's threshold.

A countdown that runs from 2 to 0 and is set back to 2 makes ``T >= 2`` true for that instant
alone: it runs down again at once. The engine took the value read there for the rounding of the
timer, kept the trigger false, and the event never fired. The reference here is what the text of
the model says: counts worked out by hand, and a simulator that keeps each timer as an exact
fraction.

The last part is an event that guards a state coming to rest on its threshold, ``at (V < 0): V =
0`` for a V that decays to 0. The solver's error alone takes V across, at a time with no
derivative, and the sensitivities were refused, though the event changes nothing.
"""

from __future__ import annotations

import math
import random
from fractions import Fraction

import bngsim
import numpy as np
import pytest


def _run(text, cuts, between=None, rtol=1e-8, engine="held", **options):
    """The runs between the times ``cuts``, each from where the last ended, with the species in
    ``between[i]`` set before the i-th. The last one's result."""
    model = bngsim.Model.from_antimony_string(text)
    if engine == "held":
        options["switches"] = "held"
    sim = bngsim.Simulator(model, method="ode", **options)
    result = None
    for i, span in enumerate(zip(cuts, cuts[1:], strict=False)):
        for name, value in (between or {}).get(i, {}).items():
            model.set_concentration(name, value)
        live = {"start": "live"} if i else {}
        result = sim.run(t_span=span, n_points=5, rtol=rtol, atol=rtol * 1e-2, **live)
    return result


def _timer(start, rate, *events, more=""):
    species = "species T, N; N = 0;" + more
    return "\n".join([species, f"T = {start}; w = {rate};", "T' = w;", *events]) + "\n"


SET = "S: at (time >= 1): T = 5;"
COUNT = "E: at ({}): N = N + 1;".format
BACK = "R: at (T <= 0): T = 2;"

#: By name: a model, its cuts, what is set between runs, and how often E fires.
TIMERS = {
    "countdown set to its full time": (_timer(2, -1, BACK, COUNT("T >= 2")), (0, 9), {}, 4),
    "with a comparison of each kind": (
        _timer(2, -1, BACK, COUNT("T > 1.9 && T <= 2 && T >= 2")),
        (0, 9),
        {},
        4,
    ),
    "the same, beside a fast exchange": (
        _timer(
            2, -1, BACK, COUNT("T >= 2"), "A -> B; 2000*A - 1000*B;", more="species A = 1, B = 0;"
        ),
        (0, 9),
        {},
        4,
    ),
    "a third of a unit long": (
        _timer("1/3", -1, "R: at (T <= 0): T = 1/3;", COUNT("T >= 1/3")),
        (0, 10.1),
        {},
        30,
    ),
    "runs down through it": (_timer(0, -1, SET, COUNT("T >= 5")), (0, 3), {}, 1),
    "runs down, strict": (_timer(0, -1, SET, COUNT("T > 5")), (0, 3), {}, 0),
    "runs up through it": (_timer(9, 1, SET, COUNT("T <= 5")), (0, 3), {}, 1),
    "runs up, strict": (_timer(9, 1, SET, COUNT("T < 5")), (0, 3), {}, 0),
    "runs on past it, strict": (_timer(0, 1, SET, COUNT("T > 5")), (0, 3), {}, 1),
    "on it already": (_timer(6, -1, SET, COUNT("T >= 5")), (0, 3), {}, 0),
    "put back by its own event, after another took it off": (
        _timer(
            0,
            -1,
            "S: at (time >= 1): T = 35;",
            "A: at (T > 21), priority = 2: T = 7;",
            "E: at (T >= 14), priority = 1: T = 14, N = N + 1;",
        ),
        (0, 3),
        {},
        2,
    ),
    "set back as it leaves its threshold at the start": (
        _timer(
            0,
            1,
            "E: at (T > 0): N = N + 1, U = 1;",
            "B: at (U >= 1): T = 0, U = 2;",
            more="U = 0;",
        ),
        (0, 3),
        {},
        2,
    ),
    "a floor under the timer": (
        _timer(6, -1, "S: at (T <= 5): T = 5;", COUNT("T >= 5")),
        (0, 3),
        {},
        0,
    ),
    "the threshold set to the timer": (
        _timer(5, -1, "S: at (time >= 1): L = T;", COUNT("T >= L"), more="species L = 9;"),
        (0, 3),
        {},
        1,
    ),
    "the threshold set to the time": (
        _timer(5, -1, "S: at (time >= 1): L = time;", COUNT("time <= L"), more="species L = -1;"),
        (0, 3),
        {},
        1,
    ),
    "set by a delayed event": (
        _timer(0, -1, "S: at 1 after (time >= 1): T = 5;", COUNT("T >= 5")),
        (0, 3),
        {},
        1,
    ),
    "a delayed event of its own": (
        _timer(0, -1, SET, "E: at 1 after (T >= 5): N = N + 1;"),
        (0, 3),
        {},
        1,
    ),
    "a delayed one that needs it to last": (
        _timer(0, -1, SET, "E: at 1 after (T >= 5), persistent=false: N = N + 1;"),
        (0, 3),
        {},
        0,
    ),
    "set between two runs, down": (_timer(3, -1, COUNT("T >= 5")), (0, 1, 3), {1: {"T": 5}}, 1),
    "set between two runs, up": (_timer(8, 1, COUNT("T <= 5")), (0, 1, 3), {1: {"T": 5}}, 1),
    "strict, set between two runs": (
        _timer(3, -1, COUNT("T < 5")),
        (0, 1, 3),
        {1: {"T": 5}},
        1,
    ),
    "strict, set after the runs' start": (
        # The trigger falls as T is set to 5, and again to 4 by the event that fires there.
        _timer(3, -1, "S: at (T >= 5): T = 4;", COUNT("T < 4")),
        (0, 1, 3),
        {1: {"T": 5}},
        1,
    ),
    "runs cut where it is set back": (
        _timer(2, -1, BACK, COUNT("T >= 2")),
        (0, 2, 4, 7),
        {},
        3,
    ),
    # A write that turns the trigger off, and one that turns it on where it has just fallen.
    "set onto it from above, strict": (
        # At 0, 1/3, 2/3 and so on to 2, as each round takes T from 1/3 to 1.
        _timer(
            1,
            2,
            "S: at (T > 1), priority=9: T = 0;",
            "U: at (T <= 1), priority=7: T = 1;",
            "E: at (T > 0), priority=8: N = N + 1, T = 1/3;",
        ),
        (0, 2.25),
        {},
        7,
    ),
    "set back onto it as it falls": (
        _timer(
            2,
            -1,
            "S: at (T < 1), priority=9: T = 0;",
            "U: at (T <= 0), priority=8: T = 1;",
            "E: at (T >= 1), priority=7: N = N + 1, T = 2;",
        ),
        (0, 5.5),
        {},
        5,
    ),
    # What holds on the threshold of a timer the run has integrated, a rounding error off it.
    "holds as it is set back": (_timer(2, -0.3, BACK, COUNT("T >= 0")), (0, 40), {}, 0),
    "holds as it is set up": (
        _timer(0, 0.3, "R: at (T >= 2): T = 0;", COUNT("T <= 2")),
        (0, 40),
        {},
        0,
    ),
    "a delayed cap, strict": (
        _timer(1.95, 0.1, "E: at 1 after (T > 2): N = N + 1, T = 2;"),
        (0, 4),
        {},
        3,
    ),
    "a delayed cap": (
        _timer(1.95, 0.1, "E: at 1 after (T >= 2): N = N + 1, T = 2;"),
        (0, 4),
        {},
        1,
    ),
    "a cap, and one that sets it under": (
        _timer(
            1.95,
            0.1,
            "E: at (T > 2), priority=2: N = N + 1, T = 2;",
            "S: at (T <= 2), priority=1: T = 1.9;",
        ),
        (0, 4),
        {},
        4,
    ),
}


@pytest.mark.parametrize("name", TIMERS)
def test_an_event_that_sets_a_timer_turns_the_triggers_that_read_it(name):
    text, cuts, between, fires = TIMERS[name]
    for rtol in (1e-5, 1e-8, 1e-11):
        assert _run(text, cuts, between, rtol).species["N"][-1] == fires


@pytest.mark.parametrize("rate", [1, 0.5, 1 / 3, 0.3, 0.7])
@pytest.mark.parametrize("at", [0.3, 0.7, 1.1, 5])
def test_a_trigger_that_falls_as_the_timers_rate_is_set_rises_again(rate, at):
    """T runs from 0 to 1.6*at and is set back, four times, and S sets its rate as it passes at."""
    text = f"""species T, N, w; T = 0; N = 0; w = {rate!r}; T' = w;
    R: at (T >= {1.6 * at!r}), priority=3: T = 0;
    S: at (T >= {at!r}), priority=2: w = {rate!r};
    E: at (T <= {at!r}), priority=1: N = N + 1;
    """
    assert _run(text, (0, 4.9 * 1.6 * at / rate)).species["N"][-1] == 4


#: By name: an event that gives T back what T held, and how often E, on another trigger, fires.
#: T runs up from 0, and passes c at {t}.
GIVEN_BACK = {
    "at once": ("at (time >= {t})", "T >= {c}", 1),
    "at once, strict": ("at (time > {t})", "T > {c}", 1),
    "after a delay": ("at 2 after (T >= {c}), fromTrigger=true", "T >= {c}", 1),
    "after a delay, `>` reads it": ("at 2 after (T >= {c}), fromTrigger=true", "T > {c}", 2),
    "after a delay, from below": ("at 2 after (T >= {c}), fromTrigger=true", "T < {c}", 0),
    "strict, after a delay": ("at 2 after (T > {c}), fromTrigger=true", "T > {c}", 1),
    "strict, `>=` reads it": ("at 2 after (T > {c}), fromTrigger=true", "T >= {c}", 1),
    "strict, from below": ("at 2 after (T > {c}), fromTrigger=true", "T <= {c}", 0),
}


@pytest.mark.parametrize("value", ["T", "piecewise(0, N > 50, T)"])
@pytest.mark.parametrize("name", GIVEN_BACK)
def test_an_event_that_gives_a_timer_back_what_it_held_turns_nothing(name, value):
    """``T = T`` sets nothing at once, and after a delay gives T back what it held at the event's
    trigger: its threshold (``>=``), or a hair past it (``>``)."""
    event, trigger, fires = GIVEN_BACK[name]
    for rate in (1, 0.1, 0.3, 1 / 3, 0.7, 2.2, 3):
        for c in (0.3, 1.1, 1.5, 7.7):
            text = _timer(
                0,
                rate,
                f"G: {event}: T = {value};".format(t=repr(c / rate), c=c),
                COUNT(trigger.format(c=c)),
            )
            assert _run(text, (0, c / rate + 2.5)).species["N"][-1] == fires, text


@pytest.mark.parametrize("stop", ["", "O: at (time >= {!r}): T = 5.5;"], ids=["", "an event"])
@pytest.mark.parametrize("trigger", ["T >= 5 && U >= {}", "T >= 5 && U > {}", "T > 9 || U >= {}"])
def test_a_timer_set_between_runs_leaves_another_on_its_crossing(trigger, stop):
    """The first run ends where U crosses and E fires. T is set from 6 to 7 before the second."""
    for rate in (1, 0.1, 0.3, 1 / 3, 0.7, 2.2, 3.3):
        for c in (0.7, 1.1, 3, 33.3):
            text = f"species T, U, N; T = 6; U = 0; N = 0; T' = 0.001; U' = {rate!r};\n"
            text += COUNT(trigger.format(c)) + stop.format(c / rate / 2)
            out = _run(text, (0, c / rate, c / rate + 1), {1: {"T": 7}})
            assert out.species["N"][-1] == 1, text


#: A trigger on T, which runs up to its threshold at a row, and whether the row is after its event.
ON_A_ROW = {
    "T >= {}": 1,
    "T > {}": 0,
    "!(T < {})": 1,
    "!(T <= {})": 0,
    "T >= {} && T < 1000": 1,
    "T > {} || T < -1": 0,
}


@pytest.mark.parametrize("trigger", ON_A_ROW)
def test_a_row_on_a_timers_threshold_shows_what_its_event_did(trigger):
    tried = 0
    for rate in (0.1, 0.2, 0.3, 0.6, 0.7, 1.1):
        for t in (1, 2, 3, 5, 6, 7, 10):
            at = float(f"{rate * t:.12g}")
            if not at / rate == at * (1 / rate) == t:
                continue  # the crossing is a rounding error before the row, or after it
            tried += 1
            text = _timer(0, rate, COUNT(trigger.format(repr(at))))
            sim = bngsim.Simulator(
                bngsim.Model.from_antimony_string(text), method="ode", switches="held"
            )
            out = sim.run(sample_times=[0, t, t + 1], rtol=1e-8, atol=1e-10)
            assert list(out.species["N"]) == [0, ON_A_ROW[trigger], 1], text
    assert tried > 20


#: By trigger: another that reads the same comparison, and never fires, and what a row at the
#: crossing shows. Under `xor`, and in a `piecewise`, the comparison can turn the trigger either
#: way.
READ_TWO_WAYS = {
    "!(T < {})": ("T < {} && N > 50", 1),
    "!(T <= {})": ("T <= {} && N > 50", 0),
    "xor(T < {}, T < 1000)": ("N > 50", 1),
    "xor(T <= {}, T < 1000)": ("N > 50", 0),
    "piecewise(0, T < {}, 1) > 0.5": ("N > 50", 1),
}


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("trigger", READ_TWO_WAYS)
def test_a_trigger_keeps_its_own_side_of_a_comparison_it_shares(trigger, first):
    other, on_the_row = READ_TWO_WAYS[trigger]
    for rate, t in ((1.0, 3.3), (2.0, 7.0), (1.0, 24.0)):
        events = [COUNT(trigger.format(rate * t)), f"O: at ({other.format(rate * t)}): w = 0;"]
        text = _timer(0, rate, *(reversed(events) if first else events))
        model = bngsim.Model.from_antimony_string(text)
        sim = bngsim.Simulator(model, method="ode", switches="held")
        out = sim.run(sample_times=[0, t, 2 * t])
        assert list(out.species["N"]) == [0, on_the_row, 1], text


#: The rates and the times at which a timer gets to its threshold in what follows. The timer is a
#: rounding off it there for about half of them.
RATES_OF_A_TIMER = (0.1, 0.3, 0.7, 1.0, 2.0, 1 / 3, 1.7, 3.0)
ARRIVALS = (0.3, 0.7, 1.1, 2.0, 2.7, 3.3, 7.0, 12.0, 24.0)
#: What the run stops for before that: nothing, another event, one on the same timer.
STOPS_BEFORE = {
    "nothing": "",
    "an event": "O: at (time >= {early!r}): Z = 1;",
    "one on the timer": "O: at (T {op} {before!r}): Z = 1;",
}


def _arrivals(down, stops):
    """For each rate and time: the time, and a simulator of the timer that gets to E's threshold
    there, up from 0 or down to it."""
    op = "<=" if down else ">="
    for rate in RATES_OF_A_TIMER:
        for t in ARRIVALS:
            full = rate * t
            start, end = (full, 0.0) if down else (0.0, full)
            before = STOPS_BEFORE[stops].format(early=t / 4, op=op, before=(start + 3 * end) / 4)
            text = _timer(
                repr(start),
                repr(-rate if down else rate),
                f"E: at (T {op} {end!r}): N = N + 1;",
                before,
                more="Z = 0;",
            )
            model = bngsim.Model.from_antimony_string(text)
            yield t, start, model, bngsim.Simulator(model, method="ode", switches="held")


@pytest.mark.parametrize("stops", STOPS_BEFORE)
@pytest.mark.parametrize("down", [False, True], ids=["up", "down"])
def test_a_row_shows_the_event_of_a_timer_that_gets_there(down, stops):
    """A row at the time the timer gets to its threshold, wherever the run stopped before."""
    for t, _start, _model, sim in _arrivals(down, stops):
        rows = sim.run(sample_times=[0, t, 2 * t]).species["N"]
        assert list(rows) == [0, 1, 1], t


@pytest.mark.parametrize("stops", STOPS_BEFORE)
@pytest.mark.parametrize("down", [False, True], ids=["up", "down"])
def test_a_run_that_ends_as_a_timer_gets_there_has_its_event(down, stops):
    """Its last row shows the event. The run that goes on from it does not fire it again; and where
    the timer is set back between the two, the event was lost: it fires once in each."""
    for set_back in (False, True):
        for t, start, model, sim in _arrivals(down, stops):
            assert sim.run(sample_times=[0, t]).species["N"][-1] == 1, t
            if set_back:
                model.set_concentration("T", start)
            out = sim.run(sample_times=[t, 2.5 * t], start="live")
            assert out.species["N"][-1] == 1 + set_back, (t, set_back)


@pytest.mark.parametrize("op", [">", ">="])
def test_a_row_clear_of_a_timers_threshold_is_on_its_own_side(op):
    """Rows just before the timer gets there and just after, further off than any rounding."""
    for rate in RATES_OF_A_TIMER:
        for t in ARRIVALS:
            model = bngsim.Model.from_antimony_string(
                _timer(0, rate, COUNT(f"T {op} {rate * t!r}"))
            )
            for off in (1e-10, 1e-12):
                rows = [0, t * (1 - off), t * (1 + off)]
                sim = bngsim.Simulator(model.clone(), method="ode", switches="held")
                assert list(sim.run(sample_times=rows).species["N"]) == [0, 0, 1], (rate, t, off)


def test_a_strict_trigger_follows_one_row_and_no_more():
    """The event of `T > 2` follows the row at the crossing. A row on the next double shows it."""
    for t in ARRIVALS:
        for rate in (1.0, 2.0):
            text = _timer(0, rate, COUNT(f"T > {rate * t!r}"))
            sim = bngsim.Simulator(
                bngsim.Model.from_antimony_string(text), method="ode", switches="held"
            )
            after = math.nextafter(t, 99)
            rows = [0, t, after, math.nextafter(after, 99), 2 * t]
            assert list(sim.run(sample_times=rows).species["N"]) == [0, 0, 1, 1, 1], (rate, t)


def test_two_events_on_one_threshold_part_at_the_row():
    """`T >= c` fires on the row, and `T > c` just after it, though the plan made at the first has
    the crossing a rounding from the row again."""
    for rate in RATES_OF_A_TIMER:
        for t in ARRIVALS:
            both = COUNT(f"T > {rate * t!r}"), f"O: at (T >= {rate * t!r}): Z = Z + 1;"
            model = bngsim.Model.from_antimony_string(
                _timer(0, rate, *both, more="species Z; Z = 0;")
            )
            sim = bngsim.Simulator(model, method="ode", switches="held")
            out = sim.run(sample_times=[0, t, 2 * t]).species
            assert (list(out["N"]), list(out["Z"])) == ([0, 0, 1], [0, 1, 1]), (rate, t)


@pytest.mark.parametrize("op", [">", ">="])
def test_two_events_of_one_crossing_are_on_the_same_side_of_a_row(op):
    """One of them reads the state too. They fire together, before the row or after it."""
    for rate in RATES_OF_A_TIMER:
        for t in ARRIVALS:
            there = f"T {op} {rate * t!r}"
            both = COUNT(there), f"O: at ({there} && A > 0.5), priority=2: Z = Z + 1;"
            text = _timer(0, rate, *both, "A' = -0.01*A;", more="species A, Z; A = 1; Z = 0;")
            model = bngsim.Model.from_antimony_string(text)
            sim = bngsim.Simulator(model, method="ode", switches="held")
            out = sim.run(sample_times=[0, t, 2 * t]).species
            assert list(out["N"]) == list(out["Z"]), (rate, t)
            assert out["N"][-1] == 1, (rate, t)


def test_an_output_of_the_time_stays_on_the_row_a_strict_trigger_follows():
    """The event of `T > c` is moved off the row. What `b` reads there is not."""
    for rate in RATES_OF_A_TIMER:
        for t in ARRIVALS:
            text = _timer(
                0, rate, COUNT(f"T > {rate * t!r}"), f"b := piecewise(1, time == {t}, 0);"
            )
            model = bngsim.Model.from_antimony_string(text)
            out = bngsim.Simulator(model, method="ode", switches="held").run(
                sample_times=[0, t, 2 * t]
            )
            assert list(out.species["N"]) == [0, 0, 1], (rate, t)
            assert list(out.expressions["b"]) == [0, 1, 0], (rate, t)


def test_an_output_of_a_time_whose_event_was_called_off():
    """E would fire at 5, and R puts it off to 8. What `b` reads at 5 is left."""
    text = """species last, N, A; last = 0; N = 0; A = 0; A' = 0.1;
    b := piecewise(1, time == 5, 0);
    E: at (time - last >= 5): last = time, N = N + 1;
    R: at (time >= 3): last = 3;
    """
    model = bngsim.Model.from_antimony_string(text)
    out = bngsim.Simulator(model, method="ode", switches="held").run(sample_times=[0, 3, 5, 8, 10])
    assert list(out.expressions["b"]) == [0, 0, 1, 0, 0]
    assert list(out.species["N"]) == [0, 0, 0, 1, 1]


def _event_near_the_start(start, doubles, k, clocked=""):
    """Z takes A = exp(-k*t) at an event `doubles` doubles after the start, beside a timer."""
    thr = start + doubles * np.spacing(start)
    text = _timer(
        0,
        1,
        COUNT("T >= 100"),
        "O: at (time >= thr): Z = A;",
        f"A = 1; thr = 5; A' = -{k}*A;",
        more="species A, Z; Z = 0;" + clocked,
    )
    model = bngsim.Model.from_antimony_string(text)
    model.set_param("thr", thr)
    sim = bngsim.Simulator(model, method="ode", switches="held")
    return sim.run(sample_times=[start, start + 1], rtol=1e-8, atol=1e-10), thr - start


@pytest.mark.parametrize("doubles", [1, 2, 3, 50])
def test_an_event_on_the_time_near_the_start_fires_where_it_is(doubles):
    """What a run passes over at its start is a timer's crossing, which its rounding put there. An
    event two doubles after the start, beside a state that moves in them, is no such thing. The
    run was refused while CVODE had no step that short; its time now starts at 0 (#1929)."""
    res, after = _event_near_the_start(1.0, doubles, 1e15)
    assert res.species["Z"][-1] == pytest.approx(np.exp(-1e15 * after), rel=1e-6, abs=1e-8)
    assert res.solver_stats["n_roundoff_steps"] == 0


def test_an_event_too_near_the_start_is_refused_where_the_rates_read_a_coarse_time():
    """Such a run keeps its own time, in which CVODE has no step that short."""
    with pytest.raises(bngsim.UsageError, match="after the time the run stands at"):
        _event_near_the_start(1e10, 2, 1, clocked="species B; B = 0; B' = time/1e10;")


@pytest.mark.parametrize("more", ["", "species A = 1, B = 0; A -> B; 2000*A - 1000*B;"])
@pytest.mark.parametrize("op", [">", ">="])
def test_the_rows_of_a_repeating_dose_agree(op, more):
    """Rows on the times the timer is set back, and between them. With `>=` each shows the dose
    given there. With `>` the dose follows the row. The timer's rounding decided it, so that some
    rows of a run showed the dose, and others did not."""
    for rate, full in ((1, 24), (1, 0.1), (0.1, 1), (1 / 24, 1), (1 / 7, 1), (0.3, 1)):
        for between in (1, 4, 24):
            text = _timer(0, repr(rate), f"E: at (T {op} {full}): T = 0, N = N + 1;", more)
            model = bngsim.Model.from_antimony_string(text)
            rows = range(8 * between + 1)
            out = bngsim.Simulator(model, method="ode", switches="held").run(
                sample_times=[full / rate * k / between for k in rows], rtol=1e-8, atol=1e-10
            )
            given = [k // between if op == ">=" else max(k - 1, 0) // between for k in rows]
            assert list(out.species["N"]) == given, (rate, full, between)


@pytest.mark.parametrize("op", [">", ">=", "<", "<="])
@pytest.mark.parametrize("way", [-1, 1])
def test_a_run_goes_on_from_a_timer_on_zero(way, op):
    """A timer is on its threshold, 0, where one run ends and the next goes on from it. What the
    trigger does just after it has a stop a few doubles past the start, too close for the solver
    to step to, and the run was refused."""
    for rate in (1 / 3, 0.3, 0.1, 0.7, 1, 2):
        for t in (1, 3, 3.3, 0.1, 100):
            text = _timer(-way * rate * t, repr(way * rate), f"E: at (T {op} 0): N = N + 1;")
            model = bngsim.Model.from_antimony_string(text)
            sim = bngsim.Simulator(model, method="ode", switches="held")
            first = sim.run(sample_times=[0, t], rtol=1e-8, atol=1e-10)
            then = sim.run(sample_times=[t, 2 * t], rtol=1e-8, atol=1e-10, start="live")
            turns_on = op[0] == (">" if way > 0 else "<")
            want = [int(turns_on and "=" in op), int(turns_on)]
            got = [first.species["N"][-1], then.species["N"][-1]]
            assert got == want, (rate, t)


@pytest.mark.parametrize("op", [">", ">="])
def test_a_timer_set_just_short_of_its_threshold_between_runs_gets_there(op):
    """The next run has the crossing a few doubles past its start, and it is not one that the run
    before it has taken."""
    for rate in RATES_OF_A_TIMER:
        for t in ARRIVALS:
            text = _timer(0, rate, COUNT(f"T {op} {rate * t!r}"))
            just_short = {1: {"T": math.nextafter(rate * t, 0)}}
            assert _run(text, (0, t / 2, t), just_short).species["N"][-1] == 1, (rate, t)


@pytest.mark.parametrize("does", ["U = 0", "U = 3", "T = T, U = 1"])
def test_an_event_at_the_start_of_a_run_leaves_a_timer_on_its_crossing(does):
    """S fires at once in the second run, and sets the other timer E reads. E has fired."""
    for rate in RATES_OF_A_TIMER:
        for t in ARRIVALS:
            events = COUNT(f"T >= {rate * t!r} && U > -1"), f"S: at (X > 5): {does};"
            text = _timer(0, rate, *events, "U' = 1;", more="species U, X; U = 0; X = 0;")
            assert _run(text, (0, t, 2 * t), {1: {"X": 10}}).species["N"][-1] == 1, (rate, t)


@pytest.mark.parametrize("on_time", ["==", ">", ">="])
@pytest.mark.parametrize("op", [">", ">="])
def test_a_condition_on_the_time_is_exact_beside_a_timer(op, on_time):
    """A row on the time a timer gets to its threshold, where an output and an event turn with the
    time too. The time has no rounding, and each is as it is without the timer: the event of the
    timer, a rounding before the row, had them taken for the crossing it had just gone through."""
    wrong = []
    for rate in (0.1, 0.3, 0.7, 1 / 24, 1 / 7, 1):
        for t in (0.25, 0.75, 1.5, 1.75, 2.5, 5.75):
            text = _timer(
                0,
                repr(rate),
                f"E: at (T {op} {rate * t!r}): N = N + 1;",
                f"F: at (time {on_time} {t!r}): M = M + 1;",
                more=f"species M = 0; y := piecewise(1, time {on_time} {t!r}, 0);",
            )
            model = bngsim.Model.from_antimony_string(text)
            out = bngsim.Simulator(model, method="ode", switches="held").run(
                sample_times=[0, t, 1.5 * t], rtol=1e-8, atol=1e-10
            )
            got = [list(out.species["N"]), list(out.species["M"]), list(out.expressions["y"])]
            n, m = ([0, 0, 1] if o == ">" else [0, 1, 1] for o in (op, on_time))
            if got != [n, m, [0, 1, 0] if on_time == "==" else m]:
                wrong.append((rate, t, got))
    assert not wrong


#: Events that write T at time t, as it gets to c there by itself. They move it by no more than the
#: rounding it has.
WRITTEN_AS_IT_GETS_THERE = {
    "set": "G: at (time >= {t!r}): T = {c!r};",
    "to itself": "G: at (time >= {t!r}): T = T + 0;",
    "set after a delay": "G: at {half!r} after (time >= {half!r}): T = {c!r};",
}


@pytest.mark.parametrize("trigger", ["T > {c!r}", "T >= {c!r}", "T < {c!r}", "T <= {c!r}"])
@pytest.mark.parametrize("write", WRITTEN_AS_IT_GETS_THERE)
def test_a_timer_written_as_it_gets_there_turns_the_trigger_once(write, trigger):
    want = 1 if ">" in trigger else 0
    for rate in RATES_OF_A_TIMER:
        for t in ARRIVALS:
            c = rate * t
            text = _timer(
                0,
                repr(rate),
                WRITTEN_AS_IT_GETS_THERE[write].format(t=t, c=c, half=t / 2),
                COUNT(trigger.format(c=c)),
                "A -> B; 2000*A - 1000*B;",
                more="species A = 1, B = 0;",
            )
            assert _run(text, (0, 1.3 * t), rtol=1e-6).species["N"][-1] == want, (rate, t)


@pytest.mark.parametrize("value", ["T", "tau"])
def test_a_timer_put_back_by_the_value_it_had_at_the_trigger(value):
    """Up raises T past tau, and Es fires. Back then assigns T what T was at Back's own trigger,
    which is tau: Es's trigger is false there and true a moment later, so it fires again. The
    rounding of that value decided it where Back is written `T = T`."""
    for tau in ARRIVALS:
        text = f"""species T, N, U, B; T = 0; N = 0; U = 0; B = 0; tau = {tau!r}; T' = 1;
        Up: at (T >= tau), priority = 10: T = T + 1, U = U + 1;
        Es: at (T > tau), priority = 5: N = N + 1;
        Back: at (T >= tau), priority = 1: T = {value}, B = B + 1;
        """
        out = _run(text, (0, 1.5 * tau))
        assert [out.species[name][-1] for name in "UNB"] == [1, 2, 1], tau


def test_timers_that_set_each_other_back_without_end_are_refused():
    """Each event puts the other's timer on its threshold, which that one leaves at once."""
    text = """species S, T, N; S = 0; T = 1; N = 0; S' = 1; T' = 1;
    P: at (S > 0): T = 0, N = N + 1;
    Q: at (T > 0): S = 0, N = N + 1;
    """
    with pytest.raises(bngsim.SimulationError, match="Zeno behaviour"):
        _run(text, (0, 2))


# ── Random timers, beside exact fractions ───────────────────────────────────

OPS = {
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
}


class _NoAnswer(Exception):
    """A model whose events fire without end, or whose cuts or crossings meet."""


def _timer_model(seed):
    """A timer that two to four events watch and set, and that is set between runs."""
    pick = random.Random(seed)
    scale = Fraction(pick.choice(["1", "1/10", "1/3", "7"]))
    values = [scale * n for n in (0, 1, 2, 3, 5)]
    events = [
        (pick.choice(list(OPS)), pick.choice(values), pick.choice([None, *values]))
        for _ in range(pick.choice([2, 3, 3, 4]))
    ]
    legs = pick.choice([1, 1, 2, 3])
    cuts = [Fraction(0)]
    for _ in range(legs):
        cuts.append(cuts[-1] + Fraction(pick.randint(5, 40), 13))
    return {
        "start": pick.choice(values),
        "rate": Fraction(pick.choice(["1", "-1", "2", "-2", "1/3", "-1/3", "3/10", "-3/10"])),
        "events": events,
        "alarm": (Fraction(pick.randint(3, 40), 7), pick.choice(values)),
        "cuts": cuts,
        "between": {i: {"T": pick.choice(values)} for i in range(1, legs) if pick.random() < 0.7},
    }


def _well_posed(m):
    """Not so with an event that sets the timer onto its own strict threshold, and fires again just
    past it without end."""
    return all(op in ("<=", ">=") or to != at for op, at, to in m["events"])


def _exact_counts(m):
    """How often each event fires, the last of them the alarm's."""
    alarm, alarm_to = m["alarm"]
    events = [*m["events"], (">=", None, alarm_to)]
    t, timer, rate = Fraction(0), m["start"], m["rate"]
    fires = [0] * len(events)

    def holds(i, past, wrote):
        op, at, _ = events[i]
        if at is None:
            return t >= alarm
        return OPS[op](rate, 0) if past and not wrote and timer == at else OPS[op](timer, at)

    def settle(held):
        """Fires what turns true at t, and then what does just past it."""
        nonlocal timer
        for past in (False, True):
            wrote = False
            queue = []
            while True:
                now = [holds(i, past, wrote) for i in range(len(events))]
                queue += [i for i, yes in enumerate(now) if yes and not held[i]]
                held = now
                if not queue:
                    if not (past and wrote):
                        break
                    wrote = False
                    continue
                queue.sort()  # the events' priorities fall in their order
                i = queue.pop(0)
                fires[i] += 1
                if sum(fires) > 120:
                    raise _NoAnswer
                if events[i][2] is not None:
                    timer, wrote = events[i][2], True
        return held

    held = [True] * len(events)
    for leg, end in enumerate(m["cuts"][1:]):
        timer = m["between"].get(leg, {}).get("T", timer)
        held = settle(held)
        while True:
            ahead = [(at - timer) / rate for _, at, _ in m["events"]]
            ahead = sorted({d for d in [*ahead, alarm - t] if d > 0})
            if any(0 < abs(d - (end - t)) < Fraction(1, 10**6) or d == end - t for d in ahead):
                raise _NoAnswer
            if not ahead or ahead[0] > end - t:
                break
            t, timer = t + ahead[0], timer + rate * ahead[0]
            held = settle(held)
        t, timer = end, timer + rate * (end - t)
    return fires


def _timer_text(m):
    n = len(m["events"])
    counts = [f"N{i}" for i in range(n + 1)]
    lines = [f"species T, {', '.join(counts)};", f"T = {m['start']};", f"T' = {m['rate']};"]
    lines += [f"{name} = 0;" for name in counts]
    triggers = [(f"T {op} {at}", to) for op, at, to in m["events"]]
    triggers.append((f"time >= {m['alarm'][0]}", m["alarm"][1]))
    for i, (trigger, to) in enumerate(triggers):
        sets = "" if to is None else f", T = {to}"
        # The counts are read as the event is carried out: one that turns true twice counts twice.
        lines.append(
            f"E{i}: at ({trigger}), priority={n - i}, fromTrigger=false: N{i} = N{i} + 1{sets};"
        )
    return "\n".join(lines) + "\n"


def _with_answers(wanted):
    seed, found = 0, []
    while len(found) < wanted:
        m = _timer_model(seed)
        try:
            if _well_posed(m) and sum(_exact_counts(m)) > 2:
                found.append(seed)
        except _NoAnswer:
            pass
        seed += 1
    return found


@pytest.mark.parametrize("seed", _with_answers(60))
def test_random_timers_fire_as_often_as_in_exact_fractions(seed):
    m = _timer_model(seed)
    cuts = [float(t) for t in m["cuts"]]
    between = {i: {"T": float(v["T"])} for i, v in m["between"].items()}
    out = _run(_timer_text(m), cuts, between)
    counted = [out.species[f"N{i}"][-1] for i in range(len(m["events"]) + 1)]
    assert counted == _exact_counts(m), _timer_text(m)


# ── With sensitivities ──────────────────────────────────────────────────────


def test_a_dose_given_as_the_timer_is_set_back_has_its_sensitivities():
    """Doses at 2, 4, 6 and 8, as T is set back to ``full``, washed out at the rate d: X(9) is the
    sum of exp(-d*(9 - j*full))."""
    text = """species T, X; full = 2; d = 0.3; dose = 1.5; T = full; X = 0;
    T' = -1; X' = -d*X;
    R: at (T <= 0): T = full;
    E: at (T >= full): X = X + dose;
    """
    out = _run(text, (0, 9), rtol=1e-10, sensitivity_params=["full", "d", "dose"])
    j = np.arange(1, 5)
    left = np.exp(-0.3 * (9 - 2.0 * j))
    want = [1.5 * (0.3 * j * left).sum(), -1.5 * ((9 - 2.0 * j) * left).sum(), left.sum()]
    x = list(out.species_names).index("X")
    assert out.species["X"][-1] == pytest.approx(1.5 * left.sum(), rel=1e-7)
    np.testing.assert_allclose(np.asarray(out.sensitivities)[-1, x], want, rtol=1e-6)


@pytest.mark.parametrize("ends", [False, True], ids=["a row", "the last row"])
def test_a_dose_on_a_row_has_its_sensitivities(ends):
    """T gets to ``full`` at the time t of a row. The row stands after the dose: X = dose, which a
    later crossing leaves less time to wash out, so dX/dfull = d*dose/w and dX/dw = -d*dose*t/w."""
    d, dose = 0.3, 1.5
    for w in RATES_OF_A_TIMER:
        for t in ARRIVALS:
            text = f"""species T, X; T = 0; X = 0; w = {w!r}; full = {w * t!r};
            d = {d}; dose = {dose}; T' = w; X' = -d*X;
            E: at (T >= full): X = X + dose;
            """
            model = bngsim.Model.from_antimony_string(text)
            sim = bngsim.Simulator(
                model, method="ode", switches="held", sensitivity_params=["full", "w", "dose"]
            )
            rows = [0, t] if ends else [0, t, 2 * t]
            out = sim.run(sample_times=rows, rtol=1e-9, atol=1e-11)
            x = list(out.species_names).index("X")
            assert out.species["X"][1] == pytest.approx(dose, rel=1e-9)
            want = [d * dose / w, -d * dose * t / w, 1.0]
            np.testing.assert_allclose(np.asarray(out.sensitivities)[1, x], want, rtol=1e-6)


# ── A guard on a state that comes to rest ───────────────────────────────────

GUARDED = """species V, U, W, X; V = 1; U = 2; W = 0; X = 1; T = {timer}; k = {k!r}; q = 0.4;
U' = -q*U; V' = {rate}; W' = V - 0.3*W; X' = -0.1*X;
"""
RATES = {"decay": "-k*V", "saturating": "-k*V/(0.1 + V)", "driven": "-k*V*(1 + U)"}
RESTS = 25  # how many rates k each guard is tried at: whether it fires is up to the steps


def _guarded(guard, rate, k, rtol, timer=0):
    text = GUARDED.format(rate=RATES[rate], k=k, timer=timer) + guard + "\n"
    return _run(text, (0, 30), rtol=rtol, sensitivity_params=["k", "q"])


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("guard", ["G: at (V < 0): V = 0;", "G: at (V <= 0): V = 0;"])
def test_a_guard_that_changes_nothing_leaves_the_sensitivities(rate, guard):
    """V decays to 0 and the solver's error takes it below. The guard sets it back: every
    quantity and every sensitivity is that of the model with no guard."""
    for i in range(RESTS):
        k = 1.3 * (1 + i / 40)
        rtol = (1e-5, 1e-7, 1e-9)[i % 3]
        out, bare = _guarded(guard, rate, k, rtol), _guarded("", rate, k, rtol)
        for got, want in (
            (np.asarray(out.species), np.asarray(bare.species)),
            (np.asarray(out.sensitivities), np.asarray(bare.sensitivities)),
        ):
            assert np.isfinite(got).all()
            np.testing.assert_allclose(got, want, rtol=300 * rtol, atol=100 * rtol)


@pytest.mark.parametrize(
    "guard",
    [
        "G: at (V < 0): V = 0; E: at (V < 0): X = 5;",
        "G: at (V < 0): V = 0; E: at (V >= 0): X = 5;",
        "G: at (V < 0): V = 0, X = X*1.001;",
        "N = 0; G: at (V < 0): V = 0, N = N + 1;",
        "G: at (V < 0): V = 0, T = 0; E: at (time - T > 25): X = 5;",
    ],
    ids=["a dose", "a dose as it is set back", "a small dose", "a count", "a timer"],
)
def test_a_guard_whose_fire_is_in_the_result_is_refused(guard):
    """Whether V crosses 0 is up to the solver's steps, and here the result depends on it: where
    the event fires, the run is refused, and not answered as if V had crossed 0 by itself. Where
    it is not, k's column is, and not answered as if it did not depend on k."""
    refused = 0
    for i in range(RESTS):
        k = 1.3 * (1 + i / 40)
        try:
            out = _guarded(guard, "saturating", k, 1e-6, timer=3)
        except bngsim.SensitivityRefusedForParametersError as refusal:
            assert "k" in str(refusal)
            refused += 1
        except bngsim.SimulationError as refusal:
            assert "set by rounding, not by the model" in str(refusal)
            refused += 1
        else:
            if "T = 0" not in guard:
                assert out.species["X"][-1] == pytest.approx(np.exp(-3.0), rel=1e-4)
    assert refused >= RESTS // 2
