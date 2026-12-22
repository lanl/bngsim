"""Held engine (``switches='held'``): a run cut into legs where a switch turns (#2428).

``w := cos(2*pi*time/12) > -0.5`` turns off at 4, 16, 28, ... and on at 8, 20, 32, ... Arithmetic
has it on from 7.999999999999999 and reads it off at 8 itself, where the cosine comes out as
-0.5000000000000004. A leg that ends at 8 takes the turn, and the next one read the switch off
again at its start: an event on ``w < 0.5`` fired there once more, a dose too many.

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
