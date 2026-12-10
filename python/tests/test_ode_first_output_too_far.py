"""Issue #1943: an ODE run whose first output is far past its model's time scale.

CVODE sizes its first step from the first output time: no shorter than
100·uround·|tout| (cvHin's lower bound). From a first output at 2.5e99 that is a
step of about 5.5e85 where ``A -> B`` at ``k = 1`` changes on a scale of 1, and
over such a step B's change is lost to rounding: over ``(0, 1e100)`` at 5 points
the rows after the first came back B = 0 and A + B = 0, where B = 1 and
A + B = 1, with no error and no warning. Nearer, from a first output at 2.5e27
time scales, the run failed in CVODE; at 2.5e25 it is exact.

Such a run is now refused before it steps, as #1978 refuses a start too far
from t = 0: past 1e26 of the model's time scales (max|f| / max|J·f| at the
start). The closed form is the oracle: B = 1 - e^-kt.
"""

from __future__ import annotations

import math
import warnings

import bngsim
import numpy as np
import pytest

DECAY = "species A = 1, B = 0; k = 1; J1: A -> B; k*A;"
CLOCK = "species A = 1, B = 0; k = 1; J1: A -> B; k*(1 + 0*time)*A;"  # reads the clock
EVENT = CLOCK + " E1: at time > 1e300: A = 1;"  # takes the run down the cold loop
# A <-> B <-> C, whose total is 1: on main it failed in CVODE past the gate.
REVERSIBLE = (
    "species A = 1, B = 0, C = 0; J1: A -> B; 1*A; J2: B -> A; 0.3*B; "
    "J3: B -> C; 0.1*B; J4: C -> B; 0.2*C;"
)


def _sim(text: str = DECAY, **kw) -> bngsim.Simulator:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Simulator(bngsim.Model.from_antimony_string(text), "ode", **kw)


def _refused(call):
    with pytest.raises(bngsim.UsageError, match="first output point") as info:
        call()
    assert info.value.code == "usage.span_out_of_reach"
    return info.value


@pytest.mark.parametrize(
    ("text", "times", "sim_kw"),
    [
        # The issue's case: B = 0 and A + B = 0 on main, with no error.
        (DECAY, {"t_span": (0.0, 1e100), "n_points": 5}, {}),
        (DECAY, {"sample_times": [0.0, 2.5e99, 5e99, 1e100]}, {}),
        # A first sample the loops take as reached, inside CVODE's band of the
        # start: the first step is still sized from the far one.
        (DECAY, {"sample_times": [0.0, 1e-200, 2.5e99, 5e99, 1e100]}, {}),
        (CLOCK, {"t_span": (0.0, 1e100), "n_points": 5}, {}),
        (EVENT, {"t_span": (0.0, 1e100), "n_points": 5}, {}),
        (DECAY, {"t_span": (0.0, 1e100), "n_points": 5}, {"sensitivity_params": ["k"]}),
        # Failed in CVODE on main; now refused by name.
        (DECAY, {"t_span": (0.0, 1e28), "n_points": 5}, {}),
        (DECAY.replace("k = 1;", "k = 1000;"), {"t_span": (0.0, 1e25), "n_points": 5}, {}),
        (REVERSIBLE, {"t_span": (0.0, 1e40), "n_points": 5}, {}),
    ],
    ids=[
        "grid",
        "sample times",
        "a first sample inside the band",
        "a model that reads the clock",
        "the event loop",
        "with sensitivities",
        "just past the gate",
        "a thousand times faster",
        "a reversible network",
    ],
)
def test_a_first_output_too_far_past_the_model_is_refused(text, times, sim_kw):
    sim = _sim(text, **sim_kw)
    err = _refused(lambda: sim.run(**times, start="initial"))
    assert "time scale of about" in str(err)
    assert sim.current_time == 0.0
    # It moved nothing: the same Simulator then runs a span inside reach as a
    # fresh one does.
    near = {"t_span": (0.0, 5.0), "n_points": 6, "start": "initial"}
    np.testing.assert_array_equal(
        np.asarray(sim.run(**near).species), np.asarray(_sim(text, **sim_kw).run(**near).species)
    )


def test_run_batch_and_parameter_scan_refuse_it_too():
    span = {"t_span": (0.0, 1e100), "n_points": 5}
    _refused(lambda: _sim().run_batch(**span, params=[{"k": 2.0}]))
    _refused(lambda: _sim().parameter_scan("k", [2.0], **span))


@pytest.mark.parametrize("t_end", [1e20, 1e26])
def test_a_first_output_inside_the_gate_is_exact(t_end):
    # A first output at 2.5e25 time scales: B = 1 and A + B = 1 at every row.
    r = _sim().run(t_span=(0.0, t_end), n_points=5, start="initial")
    s = np.asarray(r.species)
    np.testing.assert_allclose(s[1:, 1], 1.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(s.sum(axis=1), 1.0, rtol=0, atol=1e-12)


def test_an_output_on_the_model_scale_first_keeps_the_long_run():
    # The way round the refusal: CVODE's first step is sized from t = 1.
    times = [0.0, 1.0, 2.5e99, 5e99, 1e100]
    s = np.asarray(_sim().run(sample_times=times, start="initial").species)
    np.testing.assert_allclose(s[1, 1], 1.0 - math.exp(-1.0), rtol=1e-5)
    np.testing.assert_allclose(s[2:, 1], 1.0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(s.sum(axis=1), 1.0, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    ("text", "column", "expected"),
    [
        # At rest at the start: no time scale, and every row is the start.
        ("species A = 0, B = 1; k = 1; J1: A -> B; k*A;", 1, lambda t: np.ones_like(t)),
        # A rate that does not change along the path, which BDF integrates
        # exactly at any step: no time scale either.
        ("species A = 0; J1: -> A; 1;", 0, lambda t: t),
    ],
    ids=["at rest", "a constant rate"],
)
def test_a_model_with_no_time_scale_is_left_to_the_run(text, column, expected):
    r = _sim(text).run(t_span=(0.0, 1e100), n_points=5, start="initial")
    t = np.asarray(r.time)
    np.testing.assert_allclose(np.asarray(r.species)[:, column], expected(t), rtol=1e-12)
