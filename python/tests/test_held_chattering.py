"""Crossings that never end, in the held engine (issue #2057, contract D6 and G10).

A slide is followed as one, so what is left to refuse are crossings that pile up
on an instant: no run gets past it by taking them one by one. The refusal has a
code of its own, and names the switch, the instant and the count. A run with many
crossings that are spread out must never meet it.
"""

from __future__ import annotations

import math
import warnings

import bngsim
import numpy as np
import pytest
from bngsim import SimulationError

TIGHT = {"rtol": 1e-8, "atol": 1e-10, "timeout": 60.0}
CODE = "solver.chattering"


def _sim(text: str, **kw) -> bngsim.Simulator:
    model = bngsim.Model.from_antimony_string(text)
    return bngsim.Simulator(model, method="ode", switches="held", **kw)


def _refusal(sim: bngsim.Simulator, t_end: float, **kw) -> SimulationError:
    with pytest.raises(SimulationError) as err:
        sim.run(t_span=(0.0, t_end), n_points=4, **{**TIGHT, **kw})
    assert err.value.code == CODE, err.value
    return err.value


#: The clock crosses at T - 1/(n·pi) for every n.
ON_TIME = """
species Y; Y = 0; T = 5; k = 1
J0: -> Y; piecewise(k, sin(1/(T - time)) > 0, 0)
"""


def _spiral(q: float) -> str:
    """A ball on a surface it is always pushed back to, and loses speed at: each arc on the state
    takes q times as long as the one before, so the crossings close in on an instant."""
    a = (1 + q * q) / (1 - q * q)
    return f"""
species P, Q; P = 10.5; Q = 11; a = {a!r}; b = 1; cP = 10; cQ = 10
J0: -> P; Q - cQ
J1: -> Q; piecewise(-a, P > cP, a) + piecewise(-b, Q > cQ, b)
"""


# ── Refused ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("rtol", [1e-6, 1e-8, 1e-10])
@pytest.mark.parametrize("columns", [[], ["k"]], ids=["plain", "columns"])
def test_crossings_on_the_time_that_pile_up_are_refused(rtol, columns):
    sim = _sim(ON_TIME, sensitivity_params=columns) if columns else _sim(ON_TIME)
    refusal = _refusal(sim, 6.0, rtol=rtol, atol=rtol / 100)
    assert refusal.details["switch"] == 0
    assert refusal.details["t"] == pytest.approx(5.0, abs=1e-3)
    # Crossing n lies at 5 - 1/(n·pi).
    n = round(1.0 / (math.pi * (5.0 - refusal.details["t"])))
    assert refusal.details["crossings"] == pytest.approx(n, abs=2)
    message = str(refusal)
    assert "J0" in message
    assert f"{refusal.details['crossings']} times" in message
    assert "t = 4.99" in message


@pytest.mark.parametrize("rtol", [1e-6, 1e-8, 1e-10])
@pytest.mark.parametrize(
    ("q", "columns"),
    [(0.5, []), (0.9, []), (0.99, []), (0.5, ["a", "b"]), (0.9, ["a", "b"])],
    ids=["0.5", "0.9", "0.99", "0.5-columns", "0.9-columns"],
)
def test_crossings_on_the_state_that_pile_up_are_refused(q, columns, rtol):
    text = _spiral(q)
    sim = _sim(text, sensitivity_params=columns) if columns else _sim(text)
    refusal = _refusal(sim, 400.0, rtol=rtol, atol=rtol / 100)
    assert refusal.details["crossings"] > 3
    # Both surfaces are crossed on the way in, and either may be the one named.
    assert refusal.details["owner"] == "J1"


def test_a_gene_that_rests_on_its_own_threshold_is_refused():
    """P turns M's making off at 0.5 and settles there, and P's rate reads M, not the switch: the
    slide is of second order, which no share of the two flows can hold."""
    text = """
species M, P; M = 0; P = 0
J0: -> M; piecewise(2, P < 0.5, 0)
J1: M -> ; M
J2: -> P; M
J3: P -> ; P
"""
    refusal = _refusal(_sim(text), 100.0)
    assert refusal.details["owner"] == "J0"


def test_the_refusal_comes_soon():
    """The previous engine takes the run's whole time over it, or millions of steps."""
    # 1,000 crossings too close to tell apart, after the 25,000 that are not.
    assert _refusal(_sim(ON_TIME), 6.0).details["crossings"] < 27_000


def test_a_simulator_that_refused_a_run_runs_the_next():
    sim = _sim(ON_TIME)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _refusal(sim, 6.0)
        r = sim.run(t_span=(0.0, 4.0), n_points=3, start="initial", **TIGHT)
        again = _sim(ON_TIME).run(t_span=(0.0, 4.0), n_points=3, **TIGHT)
    np.testing.assert_array_equal(np.asarray(r.species), np.asarray(again.species))


# ── Not refused ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("columns", [[], ["k"]], ids=["plain", "columns"])
@pytest.mark.parametrize("on", ["time", "X"])
def test_many_crossings_that_are_spread_out_are_no_matter(on, columns):
    """9,549 crossings, each 1/955 of a time unit after the one before, on a condition on the time
    and on one on a state that counts the time."""
    text = f"""
species X, Y; X = 0; Y = 0; k = 1; w = 3000
J0: -> X; 1
J1: -> Y; piecewise(k, sin(w*{on}) > 0, 0)
"""
    sim = _sim(text, sensitivity_params=columns) if columns else _sim(text)
    r = sim.run(t_span=(0.0, 10.0), n_points=3, **TIGHT)
    whole, part = divmod(3000 * 10.0, 2 * math.pi)
    exact = (whole * math.pi + min(part, math.pi)) / 3000
    assert r.species["Y"][-1] == pytest.approx(exact, rel=1e-7)


def test_crossings_that_come_closer_and_part_again_are_no_matter():
    """The gaps shrink to 0.001 at t = 5 and grow again: 624 crossings, half of them each closer to
    the one before than that one was."""
    text = """
species Y; Y = 0
J1: -> Y; piecewise(1, sin(640*atan((time - 5)*5)) > 0, 0)
"""
    r = _sim(text).run(t_span=(0.0, 10.0), n_points=3, **TIGHT)
    s = np.linspace(0.0, 10.0, 4_000_001)
    mid = 0.5 * (s[1:] + s[:-1])
    exact = 10.0 * np.mean(np.sin(640 * np.arctan((mid - 5) * 5)) > 0)
    assert r.species["Y"][-1] == pytest.approx(exact, abs=2e-5)


# ── Where the guard's two constants sit ─────────────────────────────────────


def _chirp_end(n: float) -> float:
    return 5.0 - 1.0 / (n * math.pi)


def test_a_thousand_crossings_too_close_and_a_gap_of_1e_10_of_the_run():
    """The gap between crossings n and n + 1 is 1/(pi·n²), which is less than 1e-10 of the run
    from n = 25,231 on. A run that ends with 969 crossings too close is given, and one that would
    have 1,069 is refused at the 1,000th."""
    given = _sim(ON_TIME).run(t_span=(0.0, _chirp_end(26_200.5)), n_points=3, **TIGHT)
    # The time the sine is positive, by the crossings themselves.
    n = np.arange(26_200, 0, -1)
    at = 5.0 - 1.0 / (n * math.pi)
    exact = np.sum((at[:-1] - at[1:])[n[1:] % 2 == 0]) + at[-1]
    if 26_200 % 2 == 0:
        exact += _chirp_end(26_200.5) - at[0]
    assert given.species["Y"][-1] == pytest.approx(exact, rel=1e-7)
    refusal = _refusal(_sim(ON_TIME), _chirp_end(26_300.5))
    assert refusal.details["crossings"] == 26_231
