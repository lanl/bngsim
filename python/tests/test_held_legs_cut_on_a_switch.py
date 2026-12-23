"""Held engine (``switches='held'``): a run cut into legs where a switch turns (#2428).

``w := cos(2*pi*time/12) > -0.5`` turns off at 4, 16, 28, ... and on at 8, 20, 32, ... Arithmetic
has it on from 7.999999999999999 and reads it off at 8 itself, where the cosine comes out as
-0.5000000000000004. A leg that ends at 8 takes the turn, and the next one read the switch off
again at its start: an event on ``w < 0.5`` fired there once more, a dose too many. A counter
clock does the same where the run's steps have rounded it: it stands short of the crossing the last
leg took, or past one that leg did not come to.

Every expected value is a count of the trigger's turns, or the trajectory they give in closed form.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest

RTOL, ATOL = 1e-10, 1e-12
K, DOSE = 0.3, 0.5

# Per case: the flag, the trigger, the period, where in it the trigger rises (as a share of it),
# and where in it the runs are cut. Where the trigger holds at 0, it fires there too.
_CASES = {
    "a flag falls": ("cos(2*pi*time/12) > -0.5", "w < 0.5", 12.0, 1 / 3, (1 / 3, 2 / 3)),
    "a flag rises": ("cos(2*pi*time/12) > -0.5", "w > 0.5", 12.0, 2 / 3, (1 / 3, 2 / 3)),
    "no flag": ("time > -1", "cos(2*pi*time/12) <= -0.5", 12.0, 1 / 3, (1 / 3, 2 / 3)),
    "a cosine of period 0.7": ("cos(2*pi*time/0.7) > 0", "w < 0.5", 0.7, 0.25, (0.25, 0.75)),
    "a sine of period 0.3": ("sin(2*pi*time/0.3) >= 0", "w < 0.5", 0.3, 0.5, (0.5, 1.0)),
    "a remainder": ("time % 0.6 < 0.3", "w < 0.5", 0.6, 0.5, (0.5, 1.0)),
}
_cases = pytest.mark.parametrize("case", _CASES.values(), ids=_CASES)
_reads = pytest.mark.parametrize("reads", ["", " && X > -1"], ids=["the switch", "and a state"])


def _model(w, trigger, v="time > -1"):
    """X decays, and C counts the event's fires, each of which adds DOSE to X."""
    return bngsim.Model.from_antimony_string(
        f"species X, C; X = 1; C = 0; k = {K}; dose = {DOSE}\n"
        "J: X -> ; k*X\n"
        f"w := piecewise(1, {w}, 0); v := piecewise(1, {v}, 0)\n"
        f"E: at ({trigger}), t0=false: C = C + 1, X = X + dose\n"
    )


def _legs(model, cuts, **how):
    """The run through `cuts`, a leg between each two; the last leg's result."""
    sim = bngsim.Simulator(model, method="ode", switches="held", **how)
    for i, (a, b) in enumerate(zip(cuts, cuts[1:], strict=False)):
        carry = {"start": "live"} if i else {}
        if i and how:
            carry["carry_sensitivities"] = True
        res = sim.run(sample_times=[a, b], rtol=RTOL, atol=ATOL, **carry)
    return res


def _exact(rises, t):
    return math.exp(-K * t) + sum(DOSE * math.exp(-K * (t - r)) for r in rises if r < t)


@_reads
@_cases
def test_an_event_fires_once_at_each_turn_wherever_the_run_is_cut(case, reads):
    w, trigger, period, rise, cuts = case
    end = 4.1 * period
    at_0 = [0.0] if trigger == "w > 0.5" else []
    rises = at_0 + [(i + rise) * period for i in range(5) if (i + rise) * period < end]
    turns = [(i + c) * period for i in range(4) for c in cuts if (i + c) * period < end]
    for places in ([], turns[:1], turns[1:2], turns[2:3], turns):
        res = _legs(_model(w, f"({trigger}){reads}"), [0.0, *places, end])
        assert res.species["C"][-1] == len(rises), places
        assert res.species["X"][-1] == pytest.approx(_exact(rises, end), rel=1e-8), places


def test_the_columns_follow_the_same_events():
    w, trigger, *_ = _CASES["a flag falls"]
    end, rises = 30.0, [4.0, 16.0, 28.0]
    res = _legs(_model(w, trigger), [0.0, 8.0, 20.0, end], sensitivity_params=["k"])
    exact = -end * math.exp(-K * end) - sum(
        DOSE * (end - r) * math.exp(-K * (end - r)) for r in rises
    )
    assert np.asarray(res.sensitivities)[-1, 0, 0] == pytest.approx(exact, rel=1e-6)


@_reads
@pytest.mark.parametrize("trigger", ["w > 0.5 && v > 0.5", "w == v"])
def test_two_flags_that_turn_together_fire_nothing_where_a_leg_starts(trigger, reads):
    """One is on where the other is off. Arithmetic has both on at 24 itself."""
    for cuts in ([12.0], [24.0], [12.0, 24.0, 36.0, 48.0]):
        model = _model("time % 24 < 12", f"({trigger}){reads}", "sin(2*pi*time/24) < 0")
        assert _legs(model, [0.0, *cuts, 60.0]).species["C"][-1] == 0.0, cuts


@_reads
def test_two_flags_on_together_at_one_time_fire_there_once(reads):
    """Both are on at 24, and 24 is exact: the event fires, in the leg that ends there."""
    for cuts in ([], [24.0]):
        model = _model("time <= 24", f"(w > 0.5 && v > 0.5){reads}", "time >= 24")
        assert _legs(model, [0.0, *cuts, 60.0]).species["C"][-1] == 1.0, cuts


@_reads
def test_what_is_set_between_two_legs_is_read_as_set(reads):
    """The last leg left the trigger false at 8. A threshold moved there has it hold from 8 on,
    past the start too, so the event fires."""
    model = bngsim.Model.from_antimony_string(
        f"species X, C; X = 1; C = 0; p = -0.5\nJ: X -> ; {K}*X\n"
        "w := piecewise(1, cos(2*pi*time/12) > p, 0)\n"
        f"E: at ((w < 0.5){reads}), t0=false: C = C + 1\n"
    )
    sim = bngsim.Simulator(model, method="ode", switches="held")
    assert sim.run(sample_times=[0.0, 8.0], rtol=RTOL, atol=ATOL).species["C"][-1] == 1.0
    model.set_param("p", 0.5)
    res = sim.run(sample_times=[8.0, 9.0], start="live", rtol=RTOL, atol=ATOL)
    assert res.species["C"][-1] == 2.0


# A counter clock S = RATE*t, beside a species that turns fast enough for some thousand steps, each
# of which rounds S: by the time S is to cross AT, it can stand hundreds of doubles off that time.
AT = 12.0
RATES = [0.1, 1 / 3, 0.7, 1.0, 3.3]
_rates = pytest.mark.parametrize("rate", RATES, ids=lambda rate: f"{rate:.2g}")
_cut = pytest.mark.parametrize("cut", [False, True], ids=["whole", "cut on the crossing"])


def _counter(rate, law, event=""):
    return bngsim.Model.from_antimony_string(
        f"species S, X, C, U, V; S = 0; X = 1; C = 0; U = 1; V = 0; r = {rate!r}; k = {K}\n"
        f"w := piecewise(1, S >= {AT}, 0)\n"
        f"R: -> S; r\nJ: X -> ; {law}\nA: -> U; -5*V\nB: -> V; 5*U\n{event}\n"
    )


def _counter_legs(rate, cut, model, **how):
    """X and C at twice the time S takes to AT, in one run or in two, and X's derivatives."""
    t = AT / rate
    res = _legs(model, [0.0, *([t] if cut else []), 2 * t], **how)
    dx = np.asarray(res.sensitivities)[-1, 1] if how else None
    return res.species["X"][-1], res.species["C"][-1], dx


@_cut
@_rates
@pytest.mark.parametrize(
    "trigger", [f"S >= {AT}", f"S > {AT}", f"S >= {AT} && X > -1", "w > 0.5", "w > 0.5 && X > -1"]
)
def test_an_event_on_a_counter_fires_once_however_far_its_steps_have_rounded_it(
    trigger, rate, cut
):
    model = _counter(rate, "k*X", f"E: at ({trigger}), t0=false: C = C + 1, X = X + {DOSE}")
    x, fires, _ = _counter_legs(rate, cut, model)
    assert fires == 1.0
    assert x == pytest.approx(_exact([AT / rate], 2 * AT / rate), rel=1e-6)


@pytest.mark.parametrize(
    "trigger, start, rate, rtol",
    [("w > 0.5", 0, 0.7, 1e-8), ("w > 0.5 && X > -1", -100, 3.3, 1e-6)],
    ids=["a flag", "a flag and a state"],
)
def test_a_run_that_plans_again_does_not_take_a_crossing_twice(trigger, start, rate, rtol):
    """The event is on a flag, so the run plans the rest again where it fires, from a counter that
    its steps have left short of the crossing it took."""
    model = bngsim.Model.from_antimony_string(
        f"species S, X, C, U, V; S = {start}; X = 1; C = 0; U = 1; V = 0; r = {rate}\n"
        f"w := piecewise(1, S > {AT}, 0)\n"
        "R: -> S; r\nJ: X -> ; 0.0125*X\nA: -> U; -5*V\nB: -> V; 5*U\n"
        f"E: at ({trigger}), t0=false: C = C + 1\n"
    )
    sim = bngsim.Simulator(model, method="ode", switches="held")
    end = (30 - start) / rate
    res = sim.run(sample_times=[0.0, end], rtol=rtol, atol=rtol * 1e-3)
    assert res.species["C"][-1] == 1.0


@_cut
@_rates
@pytest.mark.parametrize("trigger", [f"S >= {AT}", f"S > {AT}", "w > 0.5"])
def test_the_columns_jump_once_where_an_event_on_a_counter_fires(trigger, rate, cut):
    """A higher rate brings the dose forward, by AT/rate**2."""
    model = _counter(rate, "k*X", f"E: at ({trigger}), t0=false: X = X + {DOSE}")
    t = AT / rate
    _, _, dx = _counter_legs(rate, cut, model, sensitivity_params=["r"])
    assert dx[0] == pytest.approx(-K * DOSE * math.exp(-K * t) * t / rate, rel=1e-5)


@_rates
@pytest.mark.parametrize("dosed", ["L", "X"])
@pytest.mark.parametrize("trigger", [f"S >= {AT}", f"S > {AT}", "w > 0.5"])
def test_a_dose_between_two_legs_does_not_have_the_event_fire_again(trigger, dosed, rate):
    """The dose is given at the crossing, of a species that the trigger does not read: X, or a
    ligand that nothing else changes."""
    event = f"species L; L = 1\nE: at ({trigger}), t0=false: C = C + 1, X = X + {DOSE}"
    model, t = _counter(rate, "k*X", event), AT / rate
    sim = bngsim.Simulator(model, method="ode", switches="held", sensitivity_params=["r"])
    how = {"rtol": RTOL, "atol": ATOL}
    sim.run(sample_times=[0.0, t], **how)
    model.add_concentration(dosed, DOSE)
    res = sim.run(sample_times=[t, 2 * t], start="live", carry_sensitivities=True, **how)
    assert res.species["C"][-1] == 1.0
    assert res.species["X"][-1] == pytest.approx(
        _exact([t, t] if dosed == "X" else [t], 2 * t), rel=1e-6
    )
    dx = np.asarray(res.sensitivities)[-1, 1, 0]
    assert dx == pytest.approx(-K * DOSE * math.exp(-K * t) * t / rate, rel=1e-5)


@_cut
@_rates
@pytest.mark.parametrize("event", ["", "E: at (X < 0.5): C = C + 1"], ids=["alone", "an event"])
def test_the_columns_jump_once_where_a_rate_law_turns_on_a_counter(event, rate, cut):
    """X decays until S is AT, so a higher rate ends the decay sooner."""
    t, k = AT / rate, 0.1
    model = _counter(rate, f"{k}*X*piecewise(1, S < {AT}, 0)", event)
    x, _, dx = _counter_legs(rate, cut, model, sensitivity_params=["r"])
    assert x == pytest.approx(math.exp(-k * t), rel=1e-6)
    assert dx[0] == pytest.approx(k * t / rate * math.exp(-k * t), rel=1e-5)
