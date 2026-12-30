"""A pole of a rate law whose quotient reads the time is watched (issue #2395).

``X' = 1/(2 - t·X)`` from X(0) = 1: as ``t·X`` grows the denominator falls to
0 in finite time and ``X'`` grows without bound. As a function of ``X`` the
solution is regular, ``dt/dX = 2 - X·t`` with ``t(1) = 0``; its largest ``t``
is where the denominator is 0, t* = 0.960055 at X* = 2.083210, and the
solution does not go on past it. The watch listed only quotients over the
state, the observables and the parameters, so the run stepped across the pole
with no error (X(3) = -1.0e17 by default, 8.2e11 on the difference-quotient
Jacobian), where the same law over a clock species ``T`` with ``T' = 1`` was
refused.

The time is now one more operand of the watch's programs, read where the state
is, and so are ``sin`` and ``cos``, which a time course is most often written
with.
"""

from __future__ import annotations

import re

import bngsim
import numpy as np
import pytest
from bngsim._pole_guards import pole_guards
from scipy.integrate import solve_ivp

OVER_TIME = """
species X = 1
R1: -> X; 1/(2 - time*X)
"""
OVER_CLOCK = """
species X = 1; species T = 0
R1: -> X; 1/(2 - T*X)
R2: -> T; 1
"""

TOL = {"rtol": 1e-6, "atol": 1e-9}

_needs_klu = pytest.mark.skipif(not bngsim.HAS_KLU, reason="KLU not compiled")

PATHS = [
    pytest.param({"jacobian": "fd", "codegen": False}, id="fd-interpreted"),
    pytest.param({"jacobian": "analytical", "codegen": False}, id="analytical-interpreted"),
    pytest.param({"jacobian": "fd"}, id="fd"),
    pytest.param({}, id="auto"),
    pytest.param({"force_sparse_linear_solver": True}, id="klu-auto", marks=_needs_klu),
]


def _model(text: str) -> bngsim.Model:
    return bngsim.Model.from_antimony_string(text)


def _refusal_time(err: BaseException) -> float:
    m = re.search(r"refused at t=([-+0-9.eE]+)", str(err))
    assert m, str(err)
    return float(m.group(1))


def _t_star(t0: float = 0.0, x0: float = 1.0) -> float:
    """Where the solution of X' = 1/(2 - t·X) from (t0, x0) ends: t as a
    function of X, dt/dX = 2 - X·t, integrated to where that is 0."""

    def ends(x, t):
        return 2.0 - x * t[0]

    ends.terminal = True
    sol = solve_ivp(
        lambda x, t: [2.0 - x * t[0]], (x0, x0 + 50.0), [t0], events=ends, rtol=1e-12, atol=1e-14
    )
    assert sol.t_events[0].size == 1
    return float(sol.y_events[0][0, 0])


def _unwatched(model: bngsim.Model) -> bngsim.Model:
    model.prepare_pole_guards()
    model._core.set_pole_guards([])
    return model


def test_the_closed_form_end_of_the_solution():
    assert _t_star() == pytest.approx(0.960055, abs=2e-6)


@pytest.mark.parametrize("kw", PATHS)
def test_the_issue_model_is_refused_at_the_pole_on_every_path(kw):
    sim = bngsim.Simulator(_model(OVER_TIME), "ode", **kw)
    with pytest.raises(bngsim.SimulationError) as info:
        sim.run(t_span=(0.0, 3.0), n_points=31, **TOL)
    err = info.value
    assert err.code == "solver.pole_crossed"
    assert "'R1'" in str(err) and "time()" in str(err), str(err)
    # The run reaches the pole a little early or late by its own error.
    assert _refusal_time(err) == pytest.approx(_t_star(), abs=1e-3)


def test_it_is_refused_where_its_clock_species_form_is():
    times = []
    for text in (OVER_TIME, OVER_CLOCK):
        with pytest.raises(bngsim.SimulationError) as info:
            bngsim.Simulator(_model(text), "ode").run(t_span=(0.0, 3.0), n_points=31, **TOL)
        assert info.value.code == "solver.pole_crossed"
        times.append(_refusal_time(info.value))
    assert times[0] == pytest.approx(times[1], abs=1e-4)


@pytest.mark.previous_engine
def test_without_the_watch_the_run_steps_across():
    # The control: the same model with no guard is not refused for a pole. It
    # returns rows past t* on a branch that differs by path and platform, or
    # fails in the solver.
    try:
        r = bngsim.Simulator(_unwatched(_model(OVER_TIME)), "ode").run(
            t_span=(0.0, 3.0), n_points=31, **TOL
        )
    except bngsim.SimulationError as err:
        assert err.code != "solver.pole_crossed"
    else:
        assert float(np.asarray(r.time)[-1]) == 3.0 > _t_star()


def test_a_run_that_starts_later_reads_its_own_time():
    # From t = 0.5 with X = 1 the solution ends at another time: the watch
    # reads the run's time, not the time since the run began.
    t_star = _t_star(t0=0.5)
    assert abs(t_star - _t_star()) > 0.05
    with pytest.raises(bngsim.SimulationError) as info:
        bngsim.Simulator(_model(OVER_TIME), "ode").run(t_span=(0.5, 3.0), n_points=26, **TOL)
    assert info.value.code == "solver.pole_crossed"
    assert _refusal_time(info.value) == pytest.approx(t_star, abs=1e-3)


def test_an_event_before_the_pole_starts_the_watch_again_at_its_time():
    # X is put back to 0.5 at t = 0.5; from there the solution ends later.
    text = OVER_TIME + "E1: at (time > 0.5): X = 0.5\n"
    t_star = _t_star(t0=0.5, x0=0.5)
    assert t_star > _t_star() + 0.05
    with pytest.raises(bngsim.SimulationError) as info:
        bngsim.Simulator(_model(text), "ode").run(t_span=(0.0, 4.0), n_points=41, **TOL)
    assert info.value.code == "solver.pole_crossed"
    assert _refusal_time(info.value) == pytest.approx(t_star, abs=1e-3)


def test_a_denominator_over_the_time_that_keeps_its_sign_changes_no_step():
    # 2 + t·X is never 0: the watched run is the unwatched one, to the bit.
    text = OVER_TIME.replace("2 - time*X", "2 + time*X")
    model = _model(text)
    assert model.prepare_pole_guards() == 1
    watched = bngsim.Simulator(model, "ode").run(t_span=(0.0, 3.0), n_points=31, **TOL)
    plain = bngsim.Simulator(_unwatched(_model(text)), "ode").run(
        t_span=(0.0, 3.0), n_points=31, **TOL
    )
    assert np.asarray(watched.species).tobytes() == np.asarray(plain.species).tobytes()


# The #1339 model, X' = 10·X/(1 + X) - 1e-6 from 0 (pole at X = -1, t* =
# 1.5118), with a time course in its rate law.
TIME_COURSES = [
    pytest.param("(1 + 0.1*sin(time))*k*X/(1 + X) - s", id="numerator-reads-sin-time"),
    pytest.param("k*X/(1 + X + 0.01*sin(time)) - s", id="denominator-reads-sin-time"),
    pytest.param("k*X/(1 + X + 0.01*cos(time)) - s", id="denominator-reads-cos-time"),
    pytest.param("k*X/(1 + X + 0.001*time) - s", id="denominator-reads-time"),
]


@pytest.mark.parametrize("rate", TIME_COURSES)
def test_a_time_course_in_the_quotient_is_watched(rate):
    model = _model(f"species X = 0\nk = 10; s = 1e-6\nR1: -> X; {rate}\n")
    assert model.prepare_pole_guards() == 1
    with pytest.raises(bngsim.SimulationError) as info:
        bngsim.Simulator(model, "ode").run(t_span=(0.0, 3.0), n_points=31, **TOL)
    assert info.value.code == "solver.pole_crossed"
    # Near the unmodulated t* = 1.5118; the time course moves it a little.
    assert 1.3 < _refusal_time(info.value) < 1.7


def test_a_zero_of_a_denominator_over_the_time_that_is_no_pole_is_not_refused():
    # 1/(1 + (K/(X·(1.5 - t)))^2): X·(1.5 - t) is 0 at t = 1.5, where the law
    # tends to 0. The run goes on, as 1/(1 + (K/S)^2) does where S is 0.
    text = "species X = 1\nK = 1\nR1: -> X; 1/(1 + (K/(X*(1.5 - time)))^2)\n"
    model = _model(text)
    assert model.prepare_pole_guards() >= 1
    r = bngsim.Simulator(model, "ode").run(t_span=(0.0, 3.0), n_points=31, **TOL)
    x = np.asarray(r.species)[:, 0]
    assert np.all(np.isfinite(x)) and np.all(np.diff(x) >= 0.0)
    assert 1.0 < x[-1] < 4.0


def test_a_zero_where_only_the_time_moves_is_read_on_the_rate_law():
    # As above with E, which nothing changes, in the denominator: across the
    # step the time is the only slot of E·(1.5 - t) that moves. Weighed at no
    # tolerance, the time gave the rate law no rung to be read on, and the
    # numerator, which is not 0 there, refused the run.
    for species in ("species E = 1", "const species E = 1"):
        text = f"species X = 1; {species}\nK = 1\nR1: -> X; 1/(1 + (K/(E*(1.5 - time)))^2)\n"
        r = bngsim.Simulator(_model(text), "ode").run(t_span=(0.0, 3.0), n_points=31, **TOL)
        x = np.asarray(r.species)[:, list(r.species_names).index("X")]
        assert np.all(np.isfinite(x)) and 1.0 < x[-1] < 4.0


@pytest.mark.parametrize("tz", [0.7, 1.1, 1.3, 1.5, 1.7, 2.3])
@pytest.mark.parametrize(
    "law, rate",
    [
        # (tz - t)·X/(E·(tz - t)) is X/E wherever it is defined.
        pytest.param("0.1*(tz - time)*X/(E*(tz - time))", lambda x, e: 0.1 * x / e, id="x-over-e"),
        pytest.param("tanh(1/(3 + X)) + (tz - time)*X/(X*(tz - time))", None, id="beside-a-tanh"),
    ],
)
def test_a_numerator_that_is_0_with_the_denominator_runs_at_every_time(tz, law, rate):
    # The numerator is 0 at t = tz, where the denominator is: no pole. Read at
    # the zero as a point, it was 0 or one unit in the last place off 0 by
    # tz's last bit, and the run was refused at tz = 1.3 and 1.7 and not at
    # the others.
    text = f"species X = 1; species E = 2\ntz = {tz}\nR1: -> X; {law}\n"
    r = bngsim.Simulator(_model(text), "ode").run(t_span=(0.0, 3.0), n_points=31, **TOL)
    x = np.asarray(r.species)[:, list(r.species_names).index("X")]
    assert np.all(np.isfinite(x))
    if rate is not None:
        # X' = 0.1·X/E with E = 2: X(3) = exp(0.15).
        assert x[-1] == pytest.approx(np.exp(0.15), rel=1e-4)


def test_a_quotient_over_the_time_in_a_branch_leaves_the_rest_of_the_law_read():
    # piecewise(1/(30 + t·P), t < 5, 1) + 1/(1 + (0.5/S)^2), with S falling
    # through 0 at t = 10, where the second term tends to 0. Counted as a
    # quotient the engine watches, the one in the branch kept the law from
    # being read as a program, and the run was refused at S = 0.
    text = (
        "species S = 1, P = 1, Y = 0\n"
        "R1: S -> ; 0.1\n"
        "R2: -> Y; piecewise(1/(30 + time*P), time < 5, 1) + 1/(1 + (0.5/S)^2)\n"
    )
    r = bngsim.Simulator(_model(text), "ode").run(t_span=(0.0, 14.0), n_points=15, **TOL)
    s = np.asarray(r.species)[:, list(r.species_names).index("S")]
    assert s[-1] < -0.3  # it crossed
    assert np.all(np.isfinite(np.asarray(r.species)))


@pytest.mark.parametrize(
    "factor",
    [
        pytest.param("piecewise(2, time < 0.2, 1)", id="a-stimulus"),
        pytest.param("(1 + 0.5*tanh(time))", id="a-tanh-time-course"),
    ],
)
def test_a_factor_that_is_no_program_leaves_a_quotient_over_the_time_in_the_rate(factor):
    # The factor makes the rate law no program; the quotient over the time is
    # read unconditionally and stays in what the engine reads of the law.
    # Left out of it, the zero that is no pole was judged on the numerator
    # and refused...
    hill = (
        f"species X = 1; species E = 1\nK = 1\nR1: -> X; {factor}*1/(1 + (K/(E*(1.5 - time)))^2)\n"
    )
    r = bngsim.Simulator(_model(hill), "ode").run(t_span=(0.0, 3.0), n_points=31, **TOL)
    assert np.all(np.isfinite(np.asarray(r.species)))
    # ...and a pole was judged on the other term's rate, which is finite
    # there, and stepped across.
    pole = f"species X = 1\nR1: -> X; {factor}*(1/(2 - time*X)) + X/(3 + X)\n"
    with pytest.raises(bngsim.SimulationError) as info:
        bngsim.Simulator(_model(pole), "ode").run(t_span=(0.0, 3.0), n_points=31, **TOL)
    assert info.value.code == "solver.pole_crossed"
    assert "grows without bound" in str(info.value)
    assert 0.5 < _refusal_time(info.value) < 0.96


def test_a_sign_change_in_the_time_late_in_a_long_run_at_a_loose_rtol():
    # 1.3 + sin(t) - t/5000 is first 0 near t = 1500. With the time weighed at
    # rtol of itself (1.5 there, at 1e-3) sin(t) had no sign the run resolved,
    # and the run went through pole after pole to t = 3000.
    text = "species X = 1; species E = 1\nR1: -> X; 1/(E*(1.3 + sin(time) - time/5000))\n"
    with pytest.raises(bngsim.SimulationError) as info:
        bngsim.Simulator(_model(text), "ode").run(
            t_span=(0.0, 3000.0), n_points=301, rtol=1e-3, atol=1e-9
        )
    # Refused at the pole, or stalled on it: not carried across.
    assert info.value.code in ("solver.pole_crossed", "solver.stalled")
    assert 1400.0 < float(re.search(r"t=([-+0-9.eE]+)", str(info.value)).group(1)) < 1600.0


def test_a_rate_rule_with_an_odd_power_over_the_time():
    # The shape of BioModels MODEL1112110002's rule for GL:
    # 1/(1 + (GL·(t - D)/tau)^n) with n = 5. At t = 0 the power is -13.9 and
    # the denominator -12.9; as t nears D the power nears 0 and the denominator
    # 1, so it is 0 on the way.
    text = "species GL = 20\nD = 7.2; tau = 85; n = 5\nGL' = 1/(1 + (GL*(time - D)/tau)^n)\n"
    model = _model(text)
    assert model.prepare_pole_guards() == 1
    with pytest.raises(bngsim.SimulationError) as info:
        bngsim.Simulator(model, "ode").run(t_span=(0.0, 10.0), n_points=101, **TOL)
    assert info.value.code == "solver.pole_crossed"
    assert "the rate rule for 'GL'" in str(info.value)
    assert 0.0 < _refusal_time(info.value) < 7.2


def test_a_pole_in_the_time_alone_is_still_not_listed():
    # The denominator must read the state: 1/(time - 5) is not this watch's.
    assert _model("species X = 1\nR1: -> X; 1/(time - 5)\n").prepare_pole_guards() == 0


def test_the_programs_read_the_time_and_the_functions():
    kinds = {
        op[0]
        for g in pole_guards(
            _model("species X = 0\nR1: -> X; X/(1 + X + sin(time) + cos(time))\n")._core
        )
        for op in g.denominator
    }
    assert {16, 17, 18} <= kinds  # PoleGuardOp::Time, Sin, Cos


def test_the_engine_refuses_a_program_it_cannot_read():
    model = _model(OVER_TIME)
    with pytest.raises(ValueError, match="not a program over this model"):
        # sin with nothing under it
        model._core.set_pole_guards([([(17, 0, 0.0)], [(16, 0, 0.0)], "'R1'", "a", "b", [])])
    with pytest.raises(ValueError, match="not a program over this model"):
        model._core.set_pole_guards([([(0, 0, 1.0)], [(22, 0, 0.0)], "'R1'", "a", "b", [])])
