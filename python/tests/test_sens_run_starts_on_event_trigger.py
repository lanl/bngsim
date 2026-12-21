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
    assert "this column moves" in text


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


CLOCK = (
    "species A; species T; A = 1; T0 = 10; T = T0; tau = 10; k = 0.2; g = 3\n"
    "J0: -> A; k*A\nJ1: -> T; 1\nE1: at (T > tau): A = A/2 + g*tau\n"
)


def _clock_end(t0_value: float) -> float:
    model = bngsim.Model.from_antimony_string(CLOCK)
    model.set_param("T0", t0_value)
    model.reset()
    r = bngsim.Simulator(model, method="ode").run(sample_times=[10.0, 15.0], **TOL)
    return float(r.species[-1, 0])


def test_what_sets_a_counter_clocks_start_moves_the_crossing_too():
    # T starts at T0 = tau, on the threshold. T0 raised by 1e-6 starts the
    # trigger true, and the event does not fire: a jump in T0 as in tau. The
    # column for T0 came back 16.3.
    assert _clock_end(10.0) == pytest.approx((0.5 + G * TAU) * math.e, rel=1e-7)
    assert _clock_end(10.0 + 1e-6) == pytest.approx(math.e, rel=1e-7)
    with pytest.raises(SensitivityRefusedForParametersError) as info:
        _run(bngsim.Model.from_antimony_string(CLOCK), ["T0"])
    assert info.value.details == {"parameters": ["T0"], "t": 10.0}
    with pytest.raises(SensitivityRefusedForParametersError) as info:
        _run(bngsim.Model.from_antimony_string(CLOCK), ["g", "tau", "T0"])
    assert info.value.details["parameters"] == ["T0", "tau"]
    assert "these columns move" in str(info.value)
    # g moves nothing of it.
    r = _run(bngsim.Model.from_antimony_string(CLOCK), ["g"])
    assert r.sensitivities[-1, 0, 0] == pytest.approx(TAU * math.e, rel=1e-7)


def test_a_counter_clocks_own_initial_value_column_is_refused():
    def run(ic):
        sim = bngsim.Simulator(
            bngsim.Model.from_antimony_string(CLOCK), method="ode", sensitivity_ic=[ic]
        )
        return sim.run(sample_times=[10.0, 15.0], **TOL)

    with pytest.raises(SensitivityRefusedForParametersError) as info:
        run("T")
    assert info.value.details == {"parameters": [], "t": 10.0, "initial_values": ["T"]}
    assert "the initial value of T" in str(info.value)
    # A's initial value moves no crossing: A(15) = (A0/2 + g·tau)·e^{5k}.
    assert run("A").sensitivities_ic[-1, 0, 0] == pytest.approx(0.5 * math.e, rel=1e-7)


@pytest.mark.parametrize("upper", ["time < 10", "time <= 10"])
def test_an_edge_its_upper_bound_closes_is_not_refused(upper):
    # time > tau && time < 10 at tau = 10 is true at no time, on either side
    # of tau: the event never fires, and the column is 0.
    text = (
        "species A; A = 1; tau = 10; k = 0.2; g = 3\nJ0: -> A; k*A\n"
        f"E1: at (time > tau && {upper}): A = A/2 + g*tau\n"
    )
    for tau in (10.0 - 1e-6, 10.0, 10.0 + 1e-6):
        model = bngsim.Model.from_antimony_string(text)
        model.set_param("tau", tau)
        plain = bngsim.Simulator(model, method="ode").run(sample_times=[10.0, 15.0], **TOL)
        assert plain.species[-1, 0] == pytest.approx(math.e, rel=1e-7)
    r = _run(bngsim.Model.from_antimony_string(text), ["tau"])
    assert r.sensitivities[-1, 0, 0] == 0.0


def test_a_carried_run_that_starts_elsewhere_than_the_last_ended_is_refused():
    # 0 -> 50, then 10 -> 15 with the columns carried: the second run is on
    # the crossing as a first run is, with the jump beside it.
    sim = bngsim.Simulator(_model(), method="ode", sensitivity_params=["tau"])
    sim.run(t_span=(0.0, 50.0), n_points=2, **TOL)
    with pytest.raises(SensitivityRefusedForParametersError) as info:
        sim.run(t_span=(10.0, 15.0), n_points=2, carry_sensitivities=True, **TOL)
    assert info.value.details == {"parameters": ["tau"], "t": 10.0}


def test_an_equilibration_then_a_measurement_from_the_crossing_is_refused():
    # A' = k0 - k·A, at (time > tau) with tau = 0: equilibrated over (5, 400),
    # then measured from 0, where the trigger turns.
    model = bngsim.Model.from_antimony_string(
        "species A; A = 1; tau = 0; k0 = 2; k = 0.2; g = 3\n"
        "J0: -> A; k0\nJ1: A -> ; k*A\nE1: at (time > tau): A = A/2 + g\n"
    )
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=["tau"])
    sim.run(t_span=(5.0, 400.0), n_points=2, **TOL)
    with pytest.raises(SensitivityRefusedForParametersError):
        sim.run(t_span=(0.0, 5.0), n_points=2, carry_sensitivities=True, **TOL)


def test_a_continued_run_without_the_carry_keeps_the_engines_refusal():
    # Its remedy, carry_sensitivities=True, is the one that gives this run
    # its columns; the refusal of the crossing would send the caller away.
    sim = bngsim.Simulator(_model(), method="ode", sensitivity_params=["tau"])
    sim.run(t_span=(0.0, 10.0), n_points=2, **TOL)
    with pytest.raises(bngsim.SimulationError, match="carry_sensitivities=True") as info:
        sim.run(t_span=(10.0, 15.0), n_points=2, **TOL)
    assert not isinstance(info.value, SensitivityRefusedForParametersError)


def test_set_time_does_not_make_a_run_a_continuation():
    # 0 -> 50, the clock set to 10, then 10 -> 15 with the columns carried:
    # set_time says where the state is from here on, not that the run reached
    # the crossing. It returned -12163 beside the jump.
    sim = bngsim.Simulator(_model(), method="ode", sensitivity_params=["tau"])
    sim.run(t_span=(0.0, 50.0), n_points=2, **TOL)
    sim.set_time(10.0)
    with pytest.raises(SensitivityRefusedForParametersError):
        sim.run(t_span=(10.0, 15.0), n_points=2, carry_sensitivities=True, **TOL)


def test_another_simulator_of_the_model_continues_the_run():
    model = _model()
    first = bngsim.Simulator(model, method="ode", sensitivity_params=["tau"])
    first.run(t_span=(0.0, 10.0), n_points=2, **TOL)
    second = bngsim.Simulator(model, method="ode", sensitivity_params=["tau"])
    r = second.run(t_span=(10.0, 15.0), n_points=2, carry_sensitivities=True, **TOL)
    assert r.sensitivities[-1, 0, 0] == pytest.approx(G * math.e * (1.0 - K * TAU), rel=1e-7)


def test_a_batch_row_refuses_a_counter_clocks_initial_value_column():
    sim = bngsim.Simulator(
        bngsim.Model.from_antimony_string(CLOCK), method="ode", sensitivity_ic=["T"]
    )
    with pytest.raises(SensitivityRefusedForParametersError, match="the initial value of T"):
        sim.run_batch(t_span=(10.0, 15.0), n_points=2, params=[{"g": 3.0}], **TOL)


def _clock_model(trigger: str) -> bngsim.Model:
    return bngsim.Model.from_antimony_string(CLOCK.replace("T > tau", trigger))


def test_a_counter_clock_true_at_one_instant_is_moved_by_its_start():
    # T >= tau && T <= 10 with T0 = tau = 10 is true where the run starts and
    # at no other time. T0 lowered by 1e-6 puts that instant just after the
    # start, and the event fires; raised, T is past it. tau's column is a
    # right 0: lowered, the trigger starts true; raised, it is never true.
    trigger = "T >= tau && T <= 10"

    def end(t0_value):
        model = _clock_model(trigger)
        model.set_param("T0", t0_value)
        model.reset()
        r = bngsim.Simulator(model, method="ode").run(sample_times=[10.0, 15.0], **TOL)
        return float(r.species[-1, 0])

    assert end(10.0 - 1e-6) == pytest.approx((0.5 + G * TAU) * math.e, rel=1e-5)
    assert end(10.0 + 1e-6) == pytest.approx(math.e, rel=1e-7)
    with pytest.raises(SensitivityRefusedForParametersError) as info:
        _run(_clock_model(trigger), ["T0"])
    assert info.value.details["parameters"] == ["T0"]
    assert _run(_clock_model(trigger), ["tau"]).sensitivities[-1, 0, 0] == 0.0
    # With a strict bound it is true at no time on either side of either.
    for param in ("T0", "tau"):
        r = _run(_clock_model("T > tau && T < 10"), [param])
        assert r.species[-1, 0] == pytest.approx(math.e, rel=1e-7)
        assert r.sensitivities[-1, 0, 0] == 0.0


def test_a_counter_set_since_no_longer_follows_its_parameter():
    # T written as T0, then set to 10 with T0 = 5: T0 moves nothing now, and
    # its column is the 0 the run seeds it with.
    model = bngsim.Model.from_antimony_string(CLOCK)
    model.set_param("T0", 5.0)
    model.reset()
    model.set_concentration("T", 10.0)
    r = _run(model, ["T0", "g"])
    assert r.sensitivities[-1, 0, 0] == 0.0
    assert r.sensitivities[-1, 0, 1] == pytest.approx(TAU * math.e, rel=1e-7)


def test_a_declared_row_for_the_counter_is_refused():
    model = bngsim.Model.from_antimony_string(
        "species A; species T; A = 1; T = 10; p = 1; tau = 10; k = 0.2; g = 3\n"
        "J0: -> A; k*A\nJ1: -> T; 1\nE1: at (T > tau): A = A/2 + g*tau\n"
    )
    model.declare_ic_sensitivity({"T": {"p": 1.0}})
    with pytest.raises(SensitivityRefusedForParametersError) as info:
        _run(model, ["p"])
    assert info.value.details["parameters"] == ["p"]


def test_a_parameter_that_moves_the_threshold_and_the_start_alike_moves_nothing():
    # T = tau under at (T > tau): the crossing stays on the start whatever tau
    # is. A(15) = (1/2 + g·tau)·e^{5k}, and its derivative in tau is g·e^{5k}.
    text = (
        "species A; species T; A = 1; tau = 10; T = tau; k = 0.2; g = 3\n"
        "J0: -> A; k*A\nJ1: -> T; 1\nE1: at (T > tau): A = A/2 + g*tau\n"
    )
    r = _run(bngsim.Model.from_antimony_string(text), ["tau"])
    assert r.sensitivities[-1, 0, 0] == pytest.approx(G * math.e, rel=1e-7)


def test_a_chunk_is_not_refused_for_an_initial_value_column_it_does_not_have():
    sim = bngsim.Simulator(
        bngsim.Model.from_antimony_string(CLOCK), method="ode", sensitivity_ic=["T"]
    )
    out = sim.compute_all_sensitivities(params=["g"], sample_times=[10.0, 15.0], **TOL)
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
