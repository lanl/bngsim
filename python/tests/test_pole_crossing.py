"""A run carried across a pole of a rate law is refused (issue #1339).

``X' = 10·X/(1 + X) - 1e-6`` from X = 0 leaves its unstable equilibrium at 0
and reaches the pole at X = -1, where the solution ends (by quadrature of
dt = dX/X', at t* = 1.5118). CVODE stepped across the pole instead of landing
on it, and every path returned a trajectory past t* with no error: X(3) =
-6.5e16 on the difference-quotient Jacobian, +2.0e26 on the closed-form one.
"""

from __future__ import annotations

import logging
import math
import re

import bngsim
import numpy as np
import pytest
from bngsim._pole_guards import pole_guards
from scipy.integrate import quad

POLE = """
species X = 0
k = 10; s = 1e-6
R1: -> X; k*X/(1 + X)
R2: X -> ; s
"""

TOL = {"rtol": 1e-6, "atol": 1e-9}

_needs_klu = pytest.mark.skipif(not bngsim.HAS_KLU, reason="KLU not compiled")

# Every path the issue lists, on the interpreted right-hand side and on the
# default one (compiled wherever a toolchain builds).
PATHS = [
    pytest.param({"jacobian": "fd", "codegen": False}, id="fd-interpreted"),
    pytest.param({"jacobian": "analytical", "codegen": False}, id="analytical-interpreted"),
    pytest.param({"jacobian": "fd"}, id="fd"),
    pytest.param({"jacobian": "analytical"}, id="analytical"),
    pytest.param({}, id="auto"),
    pytest.param(
        {"force_sparse_linear_solver": True, "jacobian": "fd"}, id="klu-fd", marks=_needs_klu
    ),
    pytest.param({"force_sparse_linear_solver": True}, id="klu-auto", marks=_needs_klu),
]


def _model(text: str = POLE) -> bngsim.Model:
    return bngsim.Model.from_antimony_string(text)


def _refusal_time(err: BaseException) -> float:
    m = re.search(r"refused at t=([-+0-9.eE]+)", str(err))
    assert m, str(err)
    return float(m.group(1))


@pytest.mark.parametrize("kw", PATHS)
def test_the_issue_model_is_refused_at_the_pole_on_every_path(kw):
    sim = bngsim.Simulator(_model(), "ode", **kw)
    with pytest.raises(bngsim.SimulationError) as info:
        sim.run(t_span=(0.0, 3.0), n_points=31, **TOL)
    err = info.value
    assert err.code == "solver.pole_crossed"
    text = str(err)
    assert "'R1'" in text and "1+X" in text, text
    # Where X reaches -1: the quadrature's t* = 1.5118, which the run reaches
    # a little early, its error amplified from the unstable equilibrium.
    assert 1.45 < _refusal_time(err) < 1.55


def _quadrature_t_star() -> float:
    """t* by quadrature of dt = dX/X' from X = 0 to the pole at -1. X' is -s
    at 0 and grows like 10·X, so the integrand falls from 1/s over a width of
    s/10: integrated on u = ln(s - 10·X), where it is smooth."""
    k, s = 10.0, 1e-6

    def dt_du(u: float) -> float:
        x = (s - math.exp(u)) / k  # u = ln(s - k·x)
        dx_du = -math.exp(u) / k
        return dx_du / (k * x / (1.0 + x) - s)

    return quad(dt_du, math.log(s), math.log(s + k), limit=200)[0]


def test_the_quadrature_says_the_solution_ends_where_the_refusal_is():
    t_star = _quadrature_t_star()
    assert t_star == pytest.approx(1.5118, abs=5e-4)
    sim = bngsim.Simulator(_model(), "ode", jacobian="fd")
    with pytest.raises(bngsim.SimulationError) as info:
        sim.run(t_span=(0.0, 3.0), n_points=31, rtol=1e-10, atol=1e-14)
    # At a tight tolerance the run's own error is smaller, and it is refused
    # nearer t*.
    assert _refusal_time(info.value) == pytest.approx(t_star, abs=5e-3)


def test_auto_does_not_retry_the_refusal_on_the_difference_quotient(caplog):
    sim = bngsim.Simulator(_model(), "ode")
    with (
        caplog.at_level(logging.INFO, logger="bngsim"),
        pytest.raises(bngsim.SimulationError) as info,
    ):
        sim.run(t_span=(0.0, 3.0), n_points=31, **TOL)
    assert info.value.code == "solver.pole_crossed"
    assert "retrying with the finite-difference Jacobian" not in caplog.text


def _unwatched(model: bngsim.Model) -> bngsim.Model:
    model.prepare_pole_guards()
    model._core.set_pole_guards([])
    return model


@pytest.mark.parametrize("kw", PATHS)
def test_a_run_short_of_the_pole_takes_the_steps_it_took_unwatched(kw):
    # The watch sets the error weights as CVODE's own rule does: up to t = 1.4
    # the run returns what it returned before, bit for bit.
    rows = {}
    for name, model in (("watched", _model()), ("unwatched", _unwatched(_model()))):
        r = bngsim.Simulator(model, "ode", **kw).run(t_span=(0.0, 1.4), n_points=15, **TOL)
        rows[name] = (np.asarray(r.species), r.solver_stats["n_steps"])
    assert rows["watched"][1] == rows["unwatched"][1]
    np.testing.assert_array_equal(rows["watched"][0], rows["unwatched"][0])


@pytest.mark.previous_engine
def test_unwatched_the_run_steps_across_the_pole_with_no_error():
    # The bug the watch is for: without it the run returns a trajectory past t*.
    r = bngsim.Simulator(_unwatched(_model()), "ode", jacobian="fd").run(
        t_span=(0.0, 3.0), n_points=31, **TOL
    )
    # Which values it lands on past the pole at X = -1 means nothing.
    assert abs(float(np.asarray(r.species)[-1, 0])) > 1.0


@pytest.mark.parametrize(
    "law",
    [
        pytest.param("5*S/(Km + S)", id="alone"),
        # A rate law with a function the programs do not have is no program:
        # it is read without its time course, which is finite at the pole.
        pytest.param("(1 + 0.5*tanh(time))*(5*S/(Km + S))", id="times-a-time-course"),
    ],
)
def test_a_michaelis_menten_law_carried_to_its_pole_is_refused(law):
    # With Km far below the run's tolerance, S overshoots 0 as it depletes,
    # and S' = -5·S/(Km + S) carries it on to -Km, the pole. S changes sign
    # with Km + S there, and unwatched the run went on with S falling at 5 per
    # unit time, to S(10) = -41.
    text = f"""
    species S = 10
    Km = 1e-9
    R1: S -> ; {law}
    """
    with pytest.raises(bngsim.SimulationError) as info:
        bngsim.Simulator(_model(text), "ode").run(t_span=(0.0, 10.0), n_points=101, **TOL)
    assert info.value.code == "solver.pole_crossed"
    assert "grows without bound" in str(info.value)
    # S reaches 0 on the step the refusal names: at t = 2 at the steady rate.
    m = re.search(r"between t=([-+0-9.eE]+) and t=([-+0-9.eE]+)", str(info.value))
    assert m, str(info.value)
    if "time" not in law:
        assert float(m.group(1)) < 2.0 < float(m.group(2))


def test_the_refusal_gives_an_amount_valued_species_as_an_amount():
    # X is an amount in a compartment of volume 2, and its law's pole is where
    # the amount is -1.
    text = """
    compartment C = 2
    substanceOnly species X in C
    X = 0
    k = 10; s = 1e-6
    R1: -> X; k*X/(1 + X)
    R2: X -> ; s
    """
    with pytest.raises(bngsim.SimulationError) as info:
        bngsim.Simulator(_model(text), "ode").run(t_span=(0.0, 3.0), n_points=31, **TOL)
    m = re.search(r"where 'X' = ([-+0-9.eE]+)", str(info.value))
    assert m, str(info.value)
    assert float(m.group(1)) == pytest.approx(-1.0, abs=1e-3)


def test_a_cold_path_run_with_an_event_is_refused_too():
    # An event puts the run on the cold path, which installs the watch on its
    # own.
    text = POLE + "\nflag = 0\nE1: at (time > 0.5): flag = 1\n"
    sim = bngsim.Simulator(_model(text), "ode", jacobian="fd")
    with pytest.raises(bngsim.SimulationError) as info:
        sim.run(t_span=(0.0, 3.0), n_points=31, **TOL)
    assert info.value.code == "solver.pole_crossed"
    assert 1.45 < _refusal_time(info.value) < 1.55


def test_a_run_far_from_zero_is_refused_on_its_own_clock():
    # The model reads no clock, so a run far from t = 0 is integrated on the
    # time elapsed since its start (#1753); the refusal names that time.
    sim = bngsim.Simulator(_model(), "ode", jacobian="fd")
    with pytest.raises(bngsim.SimulationError) as info:
        sim.run(t_span=(1e7, 1e7 + 3.0), n_points=31, **TOL)
    assert info.value.code == "solver.pole_crossed"
    assert "elapsed since t = 10000000" in str(info.value)


def test_a_clone_carries_the_guards():
    parent = _model()
    assert parent.prepare_pole_guards() == 1
    child = parent.clone()
    assert child._core.pole_guards == parent._core.pole_guards
    with pytest.raises(bngsim.SimulationError) as info:
        bngsim.Simulator(child, "ode", jacobian="fd").run(t_span=(0.0, 3.0), n_points=31, **TOL)
    assert info.value.code == "solver.pole_crossed"


@pytest.mark.previous_engine
def test_a_simulator_reads_the_guards_its_model_has_at_each_run():
    # The engine keeps what it reads of a model's guards from one run to the
    # next; guards set between runs are what the next one reads. Watched only
    # for a pole of 1/(1e300 + X), which X never comes to, the run is not refused, and
    # set back the guards refuse it again.
    model = _model()
    assert model.prepare_pole_guards() == 1
    listed = [g.as_spec() for g in pole_guards(model._core)]
    far = [(0, 0, 1e300), (1, 0, 0.0), (4, 0, 0.0)]
    on_x = [([(0, 0, 1.0)], far, "'R1'", "1/(1e300 + X)", "1e300 + X", [])]
    sim = bngsim.Simulator(model, "ode", jacobian="fd")

    def run():
        model.reset()
        return sim.run(t_span=(0.0, 3.0), n_points=31, **TOL)

    with pytest.raises(bngsim.SimulationError):
        run()
    model._core.set_pole_guards(on_x)
    assert abs(float(np.asarray(run().species)[-1, 0])) > 1.0
    model._core.set_pole_guards(listed)
    with pytest.raises(bngsim.SimulationError) as info:
        run()
    assert info.value.code == "solver.pole_crossed"


# ─── Zeros of a denominator that are no pole ──────────────────────────────────


def test_a_removable_zero_is_crossed_and_integrated():
    # (X^2 - 1)/(X - 1) is X + 1 everywhere but X = 1: the numerator changes
    # sign with the denominator, and the run goes on. Y' = X + 1 with
    # X = 0.05 + t, so Y(2) = 2.1 + 2.
    text = """
    species X = 0.05, Y = 0
    R1: -> X; 1
    R2: -> Y; (X^2 - 1)/(X - 1)
    """
    model = _model(text)
    assert model.prepare_pole_guards() == 1
    r = bngsim.Simulator(model, "ode").run(t_span=(0.0, 2.0), n_points=21, rtol=1e-10, atol=1e-12)
    y = np.asarray(r.species)[:, list(r.species_names).index("Y")]
    assert y[-1] == pytest.approx(4.1, rel=1e-8)


@pytest.mark.parametrize(
    "law",
    [
        pytest.param("V/(1 - exp(-V))", id="numerator-in-the-quotient"),
        # The quotient's numerator is 1 here, and its zero is the factor's.
        pytest.param("1/(1 - exp(-V))*V", id="numerator-outside-the-quotient"),
    ],
)
def test_a_gating_rate_through_its_removable_zero_is_integrated(law):
    # The Hodgkin-Huxley form v/(1 - exp(-v)), finite at v = 0 (it is 1 there),
    # with v carried across 0. Y(2) is the integral of the rate over v.
    text = f"""
    species V = -1.05, Y = 0
    R1: -> V; 1
    R2: -> Y; {law}
    """
    model = _model(text)
    assert model.prepare_pole_guards() == 1
    r = bngsim.Simulator(model, "ode").run(t_span=(0.0, 2.0), n_points=21, rtol=1e-10, atol=1e-12)
    y = np.asarray(r.species)[:, list(r.species_names).index("Y")]
    exact = quad(lambda v: v / -math.expm1(-v), -1.05, 0.95, points=[0.0])[0]
    assert y[-1] == pytest.approx(exact, rel=1e-7)


def test_a_depleted_michaelis_menten_substrate_is_not_refused():
    # Km + S keeps its sign wherever S is at or above 0: it is read only where
    # rounding takes S below 0, and S never reaches -Km. Steps and values as
    # without the watch.
    text = """
    species S = 1, P = 0
    Vmax = 2; Km = 1e-3
    R1: S -> P; Vmax*S/(Km + S)
    """
    runs = {}
    for name, model in (("watched", _model(text)), ("unwatched", _unwatched(_model(text)))):
        r = bngsim.Simulator(model, "ode").run(t_span=(0.0, 50.0), n_points=51, **TOL)
        runs[name] = (np.asarray(r.species), r.solver_stats["n_steps"])
    assert runs["watched"][1] == runs["unwatched"][1]
    np.testing.assert_array_equal(runs["watched"][0], runs["unwatched"][0])


# S, drained at a constant rate, crosses 0 at t = 10, and with it a denominator
# of each law; each stays finite as S nears 0. 1 + 0.5/S changes sign through
# infinity, not 0, and reaches 0 only at S = -0.5, past the end of the run.
THROUGH = """
species S = 1, P = 1, Y = 0
k = 1; Keq = 2
R1: S -> ; 0.1
R2: -> Y; {law}
"""


@pytest.mark.parametrize(
    "law",
    [
        pytest.param("k*S*(1 - P/(S*Keq))", id="a-factor-outside-the-quotient"),
        pytest.param("1/(1 + (0.5/S)^2)", id="a-quotient-inside-a-denominator"),
        pytest.param("P/(1 + 0.5/S)", id="a-denominator-through-infinity"),
        # A rate law with a function the programs do not have, or a
        # piecewise, is no program, and is read without the terms and factors
        # that read no quotient: a time course, a stimulus. Read whole, in the
        # numerator's place, the first two were refused.
        pytest.param(
            "(1 + 0.5*tanh(time))*k*S*(1 - P/(S*Keq))", id="a-factor-outside-times-a-time-course"
        ),
        pytest.param(
            "piecewise(2, time < 5, 1) + 1/(1 + (0.5/S)^2)", id="a-nested-quotient-and-a-stimulus"
        ),
        pytest.param("k*S*(1 - P/(S*Keq))/(2 + tanh(time))", id="divided-by-a-time-course"),
        # And one the programs read whole, its time course with it.
        pytest.param("k*S*(1 - P/(S*Keq))/(2 + cos(time))", id="divided-by-a-cosine"),
    ],
)
def test_a_zero_that_is_no_pole_of_the_rate_law_is_crossed(law):
    text = THROUGH.format(law=law)
    assert _model(text).prepare_pole_guards() >= 1
    runs = {}
    for name, model in (("watched", _model(text)), ("unwatched", _unwatched(_model(text)))):
        r = bngsim.Simulator(model, "ode").run(t_span=(0.0, 14.0), n_points=15, **TOL)
        runs[name] = (np.asarray(r.species), r.solver_stats["n_steps"])
        assert runs[name][0][-1, list(r.species_names).index("S")] < -0.3  # it crossed
    assert runs["watched"][1] == runs["unwatched"][1]
    np.testing.assert_array_equal(runs["watched"][0], runs["unwatched"][0])


@pytest.mark.parametrize("tol", [TOL, {"rtol": 1e-4, "atol": 1e-6}], ids=["default", "loose"])
@pytest.mark.parametrize(
    "form",
    [
        pytest.param("{ghk}", id="alone"),
        # Beside a stimulus the rate is no program, and the current is read
        # without it (the stimulus is finite where exp(a·S) - 1 is 0). With S
        # outside the quotient, its numerator is not 0 there, so the current
        # must be read; it is about 10.9 at S = 0.
        pytest.param(
            "piecewise(8, time < 0.5, 5) - 0.01*{outside}", id="outside-beside-a-stimulus"
        ),
    ],
)
def test_a_ghk_current_through_its_removable_zero_is_not_refused(tol, form):
    # A GHK current S·(1.2·exp(a·S) - 0.341)/(exp(a·S) - 1) less its value at
    # S = 0, so 0 there, with S carried across 0. The arithmetic's
    # exp(a·S) - 1 is 0 not at S = 0 alone but wherever exp rounds to 1, and
    # read within a few of those the law is its rounding, which grows as the
    # point nears the zero: MODEL0406553884's i_Cas was refused so.
    a = 0.0787
    ghk = f"S*(1.2*exp({a}*S) - 0.341)/(exp({a}*S) - 1) - {(1.2 - 0.341) / a!r}"
    outside = f"S*((1.2*exp({a}*S) - 0.341)/(exp({a}*S) - 1))"
    text = f"""
    species S = 1, Y = 0
    R1: S -> ; 1
    R2: -> Y; {form.format(ghk=ghk, outside=outside)}
    """
    runs = {}
    for name, model in (("watched", _model(text)), ("unwatched", _unwatched(_model(text)))):
        r = bngsim.Simulator(model, "ode").run(t_span=(0.0, 1.4), n_points=15, **tol)
        runs[name] = (np.asarray(r.species), r.solver_stats["n_steps"])
    assert runs["watched"][0][-1, 0] < -0.3  # it crossed
    assert runs["watched"][1] == runs["unwatched"][1]
    np.testing.assert_array_equal(runs["watched"][0], runs["unwatched"][0])


# ─── Signs the run does not resolve ───────────────────────────────────────────

# A, consumed at a constant rate, drifts through 0 at t = 10.3 under A·(N/A),
# a law that is N wherever A is not 0. Scaled to 1e-15 the drift is rounding
# noise at atol 1e-9, as a depleted species' is: an aldolase law, Keq·FBP
# below DHAP·GAP, changed sign where FBP was -7e-17 (MODEL2112290001), and
# that run's trajectory was right. So is a numerator at rounding noise.
DRIFT = """
species A = {a0}, B = 1, P = 1e-15, Y = 0
R1: A -> ; {rate}
R2: -> Y; A*({numerator}/A)
"""


@pytest.mark.parametrize(
    ("scale", "numerator", "rate_of_y"),
    [
        pytest.param(1e-12, "B", 1.0, id="denominator-inside-the-tolerance"),
        pytest.param(1.0, "P", 1e-15, id="numerator-inside-the-tolerance"),
    ],
)
def test_a_sign_inside_the_runs_tolerance_is_held(scale, numerator, rate_of_y):
    text = DRIFT.format(a0=1.03e-3 * scale, rate=1e-4 * scale, numerator=numerator)
    model = _model(text)
    assert model.prepare_pole_guards() == 1
    r = bngsim.Simulator(model, "ode").run(t_span=(0.0, 20.0), n_points=21, **TOL)
    names = list(r.species_names)
    y = np.asarray(r.species)
    assert y[-1, names.index("A")] < 0.0  # it crossed
    assert y[-1, names.index("Y")] == pytest.approx(20.0 * rate_of_y, rel=1e-6, abs=1e-12)


# ─── What is listed ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("law", "denominators"),
    [
        pytest.param("k*X/(1 + X)", ["1+X"], id="quotient"),
        pytest.param("k*X^-1", ["X"], id="odd-negative-power"),
        pytest.param("k*pow(X, -3)", ["X"], id="pow-odd-negative"),
        pytest.param("k*X^-2", [], id="even-negative-power-keeps-its-sign"),
        pytest.param("k*X^-0.5", [], id="fractional-power-has-no-value-below-0"),
        pytest.param("k/(k + 2)*X", [], id="denominator-reads-no-state"),
        pytest.param("k*X/(1 + time)", [], id="denominator-reads-the-clock"),
        pytest.param("piecewise(k/(1 + X), X > 0, 0)", ["1+X"], id="inside-a-branch"),
        pytest.param("piecewise(k/(1 + X), X, 0)", [], id="inside-a-branch-on-a-value"),
        # A function definition is inlined where it is called, and an
        # assignment rule is followed from the rate that reads it.
        pytest.param("k*f(X)", ["2+X"], id="through-a-function-definition"),
        pytest.param("k*g", ["3+X"], id="through-an-assignment-rule"),
    ],
)
def test_the_quotients_listed(law, denominators):
    text = f"""
    function f(a)
        a/(2 + a)
    end
    species X = 1
    k = 1; g := X/(3 + X)
    R1: -> X; {law}
    """
    got = pole_guards(_model(text)._core)
    assert [g.denominator_text for g in got] == denominators
    # The message names the rule a quotient is in, not the rate that reads it.
    owner = "'g'" if law == "k*g" else "'R1'"
    assert all(g.owner == owner for g in got)


def test_a_rate_rule_is_watched_and_named_as_one():
    text = """
    X = 0
    k = 10; s = 1e-6
    X' = k*X/(1 + X) - s
    """
    with pytest.raises(bngsim.SimulationError) as info:
        bngsim.Simulator(_model(text), "ode").run(t_span=(0.0, 3.0), n_points=31, **TOL)
    assert info.value.code == "solver.pole_crossed"
    assert "in the rate rule for 'X'" in str(info.value)
