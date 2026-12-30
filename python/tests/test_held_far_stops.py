"""Runs too far from 0 for their switches and events (issue #2060).

A model that reads the clock runs on the clock it is given. From t = 1e15 the doubles are 0.125
apart, and CVODES takes a stop within 100 of them, 12.5 time units, as reached: it gives the state
at the end of its last step for it. A run that short returned rows up to 400 times off, with no
error. The held engine refuses one before it starts.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest

LAWS = {
    "switch": "A -> ; k*A*piecewise(1, time < {at!r}, 0);",
    "event": "A -> ; k*A; at (time > {at!r}): C = 1;",
    "event on the state": "A -> ; k*A; at (A < 0.5): C = 1;",
    "state switch beside the time": "A -> ; k*A*piecewise(1, A > -1, 0)*exp(0*time);",
}
TOO_FAR = "too coarse to place a switch or an event"


def _run(law: str, k: float, after: float, start: float, **kw):
    text = f"A = 1; C = 0; k = {k}; {LAWS[law].format(at=start + after)}"
    model = bngsim.Model.from_antimony_string(text)
    grid = [start] + [start + after * f for f in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)]
    out = bngsim.Simulator(model, **kw).run(sample_times=grid)
    t = np.array(grid) - start
    exact = np.exp(-k * (np.minimum(t, after) if law == "switch" else t))
    return np.asarray(out.species)[:, 0], exact


@pytest.mark.parametrize("law", list(LAWS))
@pytest.mark.parametrize("start", [1e13, 1e15, -1e15])
@pytest.mark.parametrize("k, after", [(1.0, 5.0), (1.0, 10.0), (0.01, 60.0), (0.02, 100.0)])
def test_a_run_too_short_for_its_start_is_refused(law, start, k, after):
    with pytest.raises(bngsim.UsageError, match=TOO_FAR) as info:
        _run(law, k, after, start)
    assert info.value.code == "usage.span_out_of_reach"


@pytest.mark.parametrize("law", list(LAWS))
@pytest.mark.parametrize(
    "start, after", [(0.0, 5.0), (1e6, 5.0), (1.7e9, 5.0), (1.7e12, 1e6), (1e13, 1e6)]
)
def test_a_run_the_doubles_are_fine_enough_for_is_right(law, start, after):
    """1.7e9 is a time of today in seconds since 1970, and 1.7e12 in milliseconds."""
    got, exact = _run(law, 1.0 / after, after, start)
    np.testing.assert_allclose(got, exact, rtol=2e-5)


def test_the_last_of_a_run_in_legs_is_run():
    """A leg a few doubles long, as one that ends a sum of steps of 0.1, with a dose at its end."""
    model = bngsim.Model.from_antimony_string(
        "A = 1; k = 1; A -> ; k*A; at (time >= 10): A = A + 1;"
    )
    sim = bngsim.Simulator(model)
    short = 9.99999999999998
    before = sim.run(sample_times=[0.0, short])
    after = sim.run(sample_times=[short, 10.0], start="live")
    assert before.species["A"][-1] == pytest.approx(np.exp(-10.0), abs=1e-7)
    assert after.species["A"][-1] == pytest.approx(1.0 + np.exp(-10.0), abs=1e-7)


def test_a_stop_condition_does_not_change_that():
    model = bngsim.Model.from_antimony_string(
        f"A = 1; k = 1; A -> ; k*A*piecewise(1, time < {1e15 + 10.0!r}, 0);"
    )
    sim = bngsim.Simulator(model)
    sim.add_stop_condition("A < 1e-30")
    with pytest.raises(bngsim.UsageError, match=TOO_FAR):
        sim.run((1e15, 1e15 + 20.0), n_points=3)


@pytest.mark.parametrize("law", ["A -> ; k*A*piecewise(1, A > -1, 0);", "A -> ; k*A;"])
def test_a_model_that_reads_no_time_runs_from_anywhere(law):
    model = bngsim.Model.from_antimony_string(f"A = 1; k = 1; {law}")
    far = bngsim.Simulator(model).run((1e15, 1e15 + 10.0), n_points=11)
    np.testing.assert_allclose(np.asarray(far.species)[:, 0], np.exp(-np.arange(11.0)), atol=1e-7)
