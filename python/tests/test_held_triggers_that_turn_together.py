"""Held engine (``switches='held'``): an event on two flags that turn at one instant (#2428).

``w := sin(2*pi*time/24) > 0`` and ``v := time % 24 < 12`` are one flag written two ways: both
turn at 12, 24, 36, ... Arithmetic puts their turns a double or two apart, or reads the sine as
1.2e-16 at 12, where it is 0. An event on one flag without the other (``w != v``) fired there, in
between, up to once at every turn. Where the times are exact, what a trigger reads at one of them
is what it says, and it fires: ``time >= 12 && time % 24 <= 12`` holds at 12.

Every expected value is a count of the trigger's turns, or a central finite difference.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest

RTOL, ATOL = 1e-10, 1e-12

# One flag written two ways, over ten of its periods. S counts the time.
_SAME_FLAG = {
    "a sine and a remainder": ("sin(2*pi*time/24) > 0", "time % 24 < 12", 24.0),
    "a cosine and a remainder": ("cos(2*pi*time/24) > 0", "(time + 6) % 24 < 12", 24.0),
    "a sine of period 0.2": ("sin(2*pi*time/0.2) > 0", "time % 0.2 < 0.1", 0.2),
    "a remainder and a count": ("time % 0.2 < 0.1", "floor(time/0.1) % 2 == 0", 0.2),
    "two remainders of 0.7": ("time % 0.7 < 0.35", "time/0.7 - floor(time/0.7) < 0.5", 0.7),
    "a clock and the time": ("S % 0.6 < 0.3", "time % 0.6 < 0.3", 0.6),
    "a clock and a sine": ("S % 24 < 12", "sin(2*pi*time/24) > 0", 24.0),
}
_ONE_WITHOUT_THE_OTHER = ["w != v", "w > 0.5 && v < 0.5", "w < 0.5 && v > 0.5"]


def _model(w, v, trigger, start=0.0, more=""):
    """X decays, S counts the time, and C counts the event's fires after the start."""
    return bngsim.Model.from_antimony_string(
        f"species X, S, C; X = 1; S = {start!r}; C = 0; k = 0.3; dose = 0.5\n"
        "J: X -> ; k*X\n"
        "R: -> S; 1\n"
        f"w := piecewise(1, {w}, 0); v := piecewise(1, {v}, 0)\n"
        f"E: at ({trigger}): C = C + 1, X = X + dose\n{more}"
    )


def _run(model, sample_times, params=None, **how):
    sim = bngsim.Simulator(model, method="ode", switches="held", sensitivity_params=params)
    return sim.run(sample_times=sample_times, rtol=RTOL, atol=ATOL, **how)


_flags = pytest.mark.parametrize("flags", _SAME_FLAG.values(), ids=_SAME_FLAG)
_reads = pytest.mark.parametrize("reads", ["", " && X > -1"], ids=["flags", "flags and a state"])


@_reads
@pytest.mark.parametrize("trigger", ["w != v", "w > 0.5 && v < 0.5", "w < 0.5 && v > 0.5"])
@_flags
def test_an_event_on_one_flag_without_its_twin_never_fires(flags, trigger, reads):
    w, v, period = flags
    for times in ([0.0, 10 * period], [i * period / 2 for i in range(21)]):
        res = _run(_model(w, v, f"({trigger}){reads}"), times)
        assert res.species["C"][-1] == 0.0, times


@_reads
@_flags
def test_an_event_on_both_flags_fires_once_a_period(flags, reads):
    """The two turn on together once a period, and off together half way through it."""
    w, v, period = flags
    start = period / 8
    first = 1.0 if "cos" in w else 1.25
    times = [start, *((first + i) * period for i in range(9))]
    for trigger in ("w > 0.5 && v > 0.5", "w < 0.5 && v < 0.5", "w + v > 1.5", "w + v < 0.5"):
        fires = _run(_model(w, v, f"({trigger}){reads}", start), times).species["C"]
        assert fires.tolist() == list(range(10)), trigger


@_flags
def test_legs_cut_between_the_turns_fire_nothing(flags):
    """Each leg's plan is its own, and starts from what the last one held."""
    w, v, period = flags
    for trigger in ("w != v", "w != v && X > -1"):
        sim = bngsim.Simulator(_model(w, v, trigger), method="ode", switches="held")
        cuts = [0.0, *((i + 0.25) * period / 2 for i in range(6))]
        for i in range(6):
            start = "live" if i else "initial"
            res = sim.run(sample_times=cuts[i : i + 2], start=start, rtol=RTOL, atol=ATOL)
        assert res.species["C"][-1] == 0.0, trigger


@_reads
def test_an_event_that_fires_where_the_flags_turn_does_not_set_the_other_off(reads):
    """`D` fires at 12 and writes what `E` reads, so `E` is read again there, after it."""
    for tick in ("time >= 12", "time > 12"):
        more = f"D: at ({tick}): X = X + 1\n"
        model = _model("sin(2*pi*time/24) > 0", "time % 24 < 12", f"(w != v){reads}", 0.0, more)
        res = _run(model, [0.0, 11.0, 13.0, 30.0])
        assert res.species["C"].tolist() == [0.0] * 4, tick


@_reads
def test_a_replan_where_the_flags_turn_fires_nothing_there(reads):
    """`D` moves the threshold of another trigger, so the run is planned again there."""
    more = "species P; P = 40\nD: at (time >= 12): P = P + 1\nF: at (time > P): X = X + 1\n"
    model = _model("sin(2*pi*time/24) > 0", "time % 24 < 12", f"(w != v){reads}", 0.0, more)
    assert _run(model, [0.0, 24.0, 100.0]).species["C"].tolist() == [0.0] * 3


@pytest.mark.parametrize(
    "trigger, times",
    [
        ("time >= 12 && time % 24 <= 12", [12.0, 24.0, 48.0]),
        ("time == 24", [24.0]),
        ("(time % 24) == 0", [24.0, 48.0]),
        ("time > 24", [24.0]),
        ("time >= 24 && w < 0.5", [36.0]),
    ],
)
@_reads
def test_a_trigger_that_holds_at_one_exact_time_fires_there(trigger, times, reads):
    """A flag on a sine that turns there too, which another event reads, changes nothing."""
    more = "species N; N = 0\nD: at (w > 0.5 && v > 0.5 && X > -1): N = N + 1\n"
    model = _model("sin(2*pi*time/24) > 0", "time % 24 < 12", f"({trigger}){reads}", 3.0, more)
    rows = [3.0, *(t + d for t in times for d in (-1.0, 1.0)), 60.0]
    res = _run(model, rows)
    want = [sum(t < row for t in times) for row in rows]
    assert res.species["C"].tolist() == want
    assert res.species["N"][-1] == 2.0


@pytest.mark.parametrize("params", [["k"], ["k", "dose"]])
def test_the_sensitivities_of_an_event_on_both_flags(params):
    w, v, _ = _SAME_FLAG["a sine and a remainder"]
    rows = [3.0, 20.0, 30.0, 40.0, 60.0]
    trigger = "w + v + min(X, 0) > 1.5"
    held = _run(_model(w, v, trigger, 3.0), rows, params)
    assert held.species["C"].tolist() == [0.0, 0.0, 1.0, 1.0, 2.0]
    for j, name in enumerate(params):
        sides = []
        for step in (1e-5, -1e-5):
            model = _model(w, v, trigger, 3.0)
            model.set_param(name, model.get_param(name) + step)
            sides.append(_run(model, rows).species["X"])
        slope = (sides[0] - sides[1]) / 2e-5
        np.testing.assert_allclose(held.sensitivities[:, 0, j], slope, rtol=1e-5, atol=1e-8)
    never = _run(_model(w, v, "abs(w - v) + min(X, 0) > 0.5", 3.0), rows, params)
    assert never.species["C"][-1] == 0.0
