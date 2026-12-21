"""A sensitivity run that starts on an event trigger's crossing (issue #2374).

``A' = k·A`` from ``A = 1`` with ``at (time > tau): A = A/2 + g·tau``, run from
``t = 10`` with ``tau = 10``. Raised a little, ``tau`` makes the event fire a
little later: ``A(15) = (e^{k(tau-10)}/2 + g·tau)·e^{k(15-tau)}``, whose
derivative there is ``g·e^{5k}·(1 - k·tau) - ...`` = -8.155. Lowered, the
trigger is already true where the run starts, the event does not fire, and
``A(15)`` falls from 82.9 to ``e^{5k}`` = 2.72. ``dA(15)/dtau`` has no value at
``tau = 10``.

The run returned +8.155: the detector read a rising edge on the start as an
event that had fired before the run, and its column came back without the
shift of the fire. With ``time >= tau`` it returned 0, one side of the jump.
The column is refused by name; one that does not move the crossing runs.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest
from bngsim._exceptions import SensitivityRefusedForParametersError

TOL = {"rtol": 1e-10, "atol": 1e-12}
K, G, TAU = 0.2, 3.0, 10.0


def _model(trigger: str = "time > tau", tau: float = TAU) -> bngsim.Model:
    model = bngsim.Model.from_antimony_string(
        f"species A; A = 1; tau = {TAU}; k = {K}; g = {G}\n"
        "J0: -> A; k*A\n"
        f"E1: at ({trigger}): A = A/2 + g*tau\n"
    )
    # Set, not written: Antimony reads a number to fewer digits than a double.
    model.set_param("tau", tau)
    assert model.get_param("tau") == tau
    return model


def _run(model, params, t0=10.0, **kw):
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=list(params))
    return sim.run(sample_times=[t0, 15.0], **TOL, **kw)


def _end(trigger: str, tau: float) -> float:
    r = bngsim.Simulator(_model(trigger, tau), method="ode").run(sample_times=[10.0, 15.0], **TOL)
    return float(r.species[-1, 0])


TRIGGERS = [pytest.param("time > tau", id="strict"), pytest.param("time >= tau", id="or-equal")]


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_there_is_no_derivative_to_report(trigger):
    # Either side of tau = 10 by 1e-6: one side is a jump of about 80.
    h = 1e-6
    later, at, earlier = _end(trigger, TAU + h), _end(trigger, TAU), _end(trigger, TAU - h)
    assert later == pytest.approx((0.5 + G * TAU) * math.e, rel=1e-5)
    assert earlier == pytest.approx(math.e, rel=1e-7)
    assert abs(later - earlier) > 80.0
    assert at in (pytest.approx(later, rel=1e-5), pytest.approx(earlier, rel=1e-7))


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_the_column_that_moves_the_crossing_is_refused_by_name(trigger):
    with pytest.raises(SensitivityRefusedForParametersError) as info:
        _run(_model(trigger), ["tau"])
    err = info.value
    assert err.code == "sens.refused_for_parameters"
    assert err.details == {"parameters": ["tau"], "t": 10.0}
    text = str(err)
    assert "refused for tau" in text and "'E1'" in text and "t=10.0" in text
    assert "this parameter moves" in text


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_it_is_refused_among_others_and_only_it_is_named(trigger):
    with pytest.raises(SensitivityRefusedForParametersError) as info:
        _run(_model(trigger), ["k", "tau", "g"])
    assert info.value.details["parameters"] == ["tau"]


def test_columns_that_do_not_move_the_crossing_run():
    # time > tau fires just after the start: A(15) = (1/2 + g·tau)·e^{5k}.
    r = _run(_model("time > tau"), ["g", "k"])
    assert r.species[-1, 0] == pytest.approx((0.5 + G * TAU) * math.e, rel=1e-8)
    assert r.sensitivities[-1, 0, 0] == pytest.approx(TAU * math.e, rel=1e-7)
    assert r.sensitivities[-1, 0, 1] == pytest.approx(5.0 * (0.5 + G * TAU) * math.e, rel=1e-7)
    # time >= tau is true where the run starts and does not fire: A(15) = e^{5k}.
    r = _run(_model("time >= tau"), ["g", "k"])
    assert r.species[-1, 0] == pytest.approx(math.e, rel=1e-8)
    assert r.sensitivities[-1, 0, 0] == 0.0
    assert r.sensitivities[-1, 0, 1] == pytest.approx(5.0 * math.e, rel=1e-7)


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_a_run_that_starts_before_the_crossing_is_not_refused(trigger):
    # From t = 9: A(15) = e^{6k}/2 + g·tau·e^{k(15-tau)}, and its derivative
    # in tau is g·e^{k(15-tau)}·(1 - k·tau).
    r = _run(_model(trigger), ["tau"], t0=9.0)
    assert r.sensitivities[-1, 0, 0] == pytest.approx(G * math.e * (1.0 - K * TAU), rel=1e-7)


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_a_crossing_just_after_the_start_is_not_refused(trigger):
    # 1e-12 after it. (One double after it the run fails in CVODE, with
    # CV_TOO_CLOSE, as it did before this refusal: a stop an ulp from the
    # start.)
    tau = TAU + 1e-12
    r = _run(_model(trigger, tau), ["tau"])
    assert r.sensitivities[-1, 0, 0] == pytest.approx(G * math.e * (1.0 - K * TAU), rel=1e-6)


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_a_crossing_before_the_start_is_not_refused(trigger):
    # The trigger is true from the start: no fire, and tau moves nothing.
    r = _run(_model(trigger, math.nextafter(TAU, -math.inf)), ["tau"])
    assert r.species[-1, 0] == pytest.approx(math.e, rel=1e-8)
    assert r.sensitivities[-1, 0, 0] == 0.0


@pytest.mark.parametrize(
    "text, param",
    [
        pytest.param(
            "species A; A = 1; h = 5; k = 0.2; g = 3\nJ0: -> A; k*A\n"
            "E1: at (time > 2*h): A = A/2 + g*h\n",
            "h",
            id="a-threshold-computed-from-the-parameter",
        ),
        pytest.param(
            "species A; A = 1; tau = 10; k = 0.2; g = 3\nJ0: -> A; k*A\n"
            "E1: at (time > tau && time < 12): A = A/2 + g*tau\n",
            "tau",
            id="a-conjunction",
        ),
        pytest.param(
            "species A; species T; A = 1; T = 10; tau = 10; k = 0.2; g = 3\n"
            "J0: -> A; k*A\nJ1: -> T; 1\nE1: at (T > tau): A = A/2 + g*tau\n",
            "tau",
            id="a-counter-clock-that-starts-on-its-threshold",
        ),
    ],
)
def test_other_ways_of_writing_a_crossing_on_the_start(text, param):
    with pytest.raises(SensitivityRefusedForParametersError) as info:
        _run(bngsim.Model.from_antimony_string(text), [param])
    assert info.value.details["parameters"] == [param]


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_a_run_carried_onto_the_crossing_has_the_derivative(trigger):
    # 0 -> 10, then 10 -> 15 with the columns carried: the edge is inside the
    # two runs together. A(15) = e^{15k}/2 + g·tau·e^{k(15-tau)}, the same
    # derivative in tau as a run from 9. With `time >= tau` the event fires at
    # the end of the first run; with `time > tau` just after the second
    # starts, where the column came back +8.155 without the fire's shift.
    sim = bngsim.Simulator(_model(trigger), method="ode", sensitivity_params=["tau"])
    sim.run(t_span=(0.0, 10.0), n_points=2, **TOL)
    r = sim.run(t_span=(10.0, 15.0), n_points=2, carry_sensitivities=True, **TOL)
    assert r.species[-1, 0] == pytest.approx(0.5 * math.exp(3.0) + G * TAU * math.e, rel=1e-8)
    assert r.sensitivities[-1, 0, 0] == pytest.approx(G * math.e * (1.0 - K * TAU), rel=1e-7)


def test_a_batch_row_that_starts_on_the_crossing_is_refused():
    sim = bngsim.Simulator(_model(), method="ode", sensitivity_params=["tau"])
    with pytest.raises(SensitivityRefusedForParametersError, match="run_batch row 1"):
        sim.run_batch(
            t_span=(10.0, 15.0), n_points=2, params=[{"tau": 11.0}, {"tau": 10.0}], **TOL
        )
    # A batch whose rows cross after the start runs.
    rows = sim.run_batch(
        t_span=(10.0, 15.0), n_points=2, params=[{"tau": 11.0}, {"tau": 12.0}], **TOL
    )
    for row, tau in zip(rows, (11.0, 12.0), strict=True):
        expected = G * math.exp(K * (15.0 - tau)) * (1.0 - K * tau)
        assert row.sensitivities[-1, 0, 0] == pytest.approx(expected, rel=1e-6)


def test_the_chunked_route_names_the_column_and_runs_the_others():
    sim = bngsim.Simulator(_model(), method="ode")
    with pytest.raises(SensitivityRefusedForParametersError) as info:
        sim.compute_all_sensitivities(params=["tau", "g", "k"], sample_times=[10.0, 15.0], **TOL)
    assert "refused for tau" in str(info.value)
    out = sim.compute_all_sensitivities(params=["g", "k"], sample_times=[10.0, 15.0], **TOL)
    assert np.asarray(out.sensitivities)[-1, 0, 0] == pytest.approx(TAU * math.e, rel=1e-7)


def test_an_event_at_a_fixed_time_on_the_start_is_untouched():
    # Nothing asked for moves `time > 10`: the columns are the ones the run
    # had, to the bit, with the detector's refusal list empty.
    from bngsim._switch_sensitivity import compute_event_time_sens

    text = "species A; A = 1; k = 0.2; g = 3\nJ0: -> A; k*A\nE1: at (time > 10): A = A/2 + g\n"
    model = bngsim.Model.from_antimony_string(text)
    res = compute_event_time_sens(model._core, ["k", "g"], 10.0, 15.0)
    assert res.at_start == {} and res.records == []
    r = _run(model, ["k", "g"])
    assert r.sensitivities[-1, 0, 1] == pytest.approx(math.e, rel=1e-7)
