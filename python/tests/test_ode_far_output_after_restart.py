"""An ODE run whose next output after a CVODE restart is far past its model's time scale.

CVODE sizes the first step after a restart (an event, or a switch on the clock)
from the target it is handed next, no shorter than about 2e-14 of it, as it does
at the start (issue #1943). #1943 holds the run's first output to 1e26 of the
model's time scales; an output point on the model's scale first was the way
round, but not past a restart: A -> B at k = 1 with ``E1: at time > 2: A = 1``
over ``sample_times=[0, 1, far/4, far/2, far]`` came back A + B = 0 from
``far/4`` at far = 1e60 and 1e200, where the total is 2 - e^-2, with no error;
a switch on the clock at t = 2 did the same at 1e60. A model at rest at the
start, which has no time scale for #1943 to read, came back 0 over (0, 1e100)
where an event or a switch wakes it at t = 10.

Such a run is now refused where CVODE restarts, with the time scale read at the
state it restarts from. Inside the gate the run is CVODE's, as before: past
about 1e18 time scales CVODE fails there loudly, and nearer it is right.
"""

from __future__ import annotations

import math
import warnings

import bngsim
import numpy as np
import pytest

EVENT = "species A = 1, B = 0; k = 1; J1: A -> B; k*A; E1: at time > 2: A = 1;"
SWITCH = "species A = 1, B = 0; k = 1; J1: A -> B; k*A*piecewise(1, time < 2, 2);"
WOKEN_BY_AN_EVENT = "species A = 0, B = 0; k = 1; J1: A -> B; k*A; E1: at time > 10: A = 1;"
WOKEN_BY_A_SWITCH = "species A = 1, B = 0; k = 1; J1: A -> B; piecewise(0, time < 10, k*A);"
TOTAL_AFTER_THE_EVENT = 2.0 - math.exp(-2.0)


def _sim(text: str, **kw) -> bngsim.Simulator:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Simulator(bngsim.Model.from_antimony_string(text), "ode", **kw)


def _far(far: float) -> dict:
    return {"sample_times": [0.0, 1.0, far / 4, far / 2, far]}


@pytest.mark.parametrize(
    ("text", "times", "sim_kw"),
    [
        # A + B = 0 from far/4 on main, with no error.
        (EVENT, _far(1e60), {}),
        (EVENT, _far(1e200), {}),
        (SWITCH, _far(1e60), {}),
        (EVENT, _far(1e60), {"sensitivity_params": ["k"]}),
        # Failed in CVODE on main; now refused by name.
        (EVENT, _far(1e100), {}),
        (EVENT, _far(1e30), {}),
        (SWITCH, _far(1e30), {}),
        # No time scale at the start, so #1943 left these to the run: 0 on main.
        (WOKEN_BY_AN_EVENT, {"t_span": (0.0, 1e100), "n_points": 5}, {}),
        (WOKEN_BY_A_SWITCH, {"t_span": (0.0, 1e100), "n_points": 5}, {}),
        (WOKEN_BY_AN_EVENT, _far(1e60), {}),
    ],
    ids=[
        "an event, 1e60",
        "an event, 1e200",
        "a switch on the clock, 1e60",
        "with sensitivities",
        "an event, 1e100",
        "an event, 1e30",
        "a switch on the clock, 1e30",
        "a model at rest woken by an event",
        "a model at rest woken by a switch",
        "woken by an event, with an early output",
    ],
)
def test_a_far_output_after_a_restart_is_refused(text, times, sim_kw):
    sim = _sim(text, **sim_kw)
    with pytest.raises(bngsim.UsageError, match="restarts CVODE at t = ") as info:
        sim.run(**times, start="initial")
    assert info.value.code == "usage.span_out_of_reach"
    assert "time scale of about" in str(info.value)
    # It moved nothing: the same Simulator then runs a span inside reach as a
    # fresh one does.
    near = {"t_span": (0.0, 20.0), "n_points": 11, "start": "initial"}
    np.testing.assert_array_equal(
        np.asarray(sim.run(**near).species), np.asarray(_sim(text, **sim_kw).run(**near).species)
    )


def test_run_batch_refuses_it_too():
    with pytest.raises(bngsim.UsageError, match="restarts CVODE at t = ") as info:
        _sim(WOKEN_BY_AN_EVENT).run_batch(t_span=(0.0, 1e100), n_points=5, params=[{"k": 2.0}])
    assert info.value.code == "usage.span_out_of_reach"


def test_an_output_on_the_model_scale_after_the_restart_keeps_the_long_run():
    # CVODE's first step after the restart is sized from t = 3, and its steps
    # grow from there: every row is right.
    r = _sim(EVENT).run(sample_times=[0.0, 1.0, 3.0, 2.5e99, 5e99, 1e100], start="initial")
    s = np.asarray(r.species)
    np.testing.assert_allclose(s[1], [math.exp(-1.0), 1.0 - math.exp(-1.0)], rtol=1e-6)
    np.testing.assert_allclose(s[3:].sum(axis=1), TOTAL_AFTER_THE_EVENT, rtol=1e-6)
    np.testing.assert_allclose(s[3:, 0], 0.0, atol=1e-8)


@pytest.mark.parametrize("text", [EVENT, SWITCH], ids=["an event", "a switch on the clock"])
def test_a_restart_inside_the_gate_is_left_to_the_run(text):
    # 2.5e14 time scales after the restart: CVODE's own run, right as on main.
    r = _sim(text).run(**_far(1e15), start="initial")
    s = np.asarray(r.species)
    total = TOTAL_AFTER_THE_EVENT if text is EVENT else 1.0
    np.testing.assert_allclose(s[2:].sum(axis=1), total, rtol=1e-6)
    np.testing.assert_allclose(s[2:, 0], 0.0, atol=1e-8)


def test_a_model_at_rest_after_its_restart_is_left_to_the_run():
    # An event that leaves the model at rest: no time scale at the restart, as
    # at the start, and the rows are right.
    text = "species A = 0, B = 1; k = 1; J1: A -> B; k*A; E1: at time > 2: B = 2;"
    r = _sim(text).run(**_far(1e100), start="initial")
    np.testing.assert_array_equal(np.asarray(r.species)[2:], [[0.0, 2.0]] * 3)
