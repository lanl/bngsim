"""A pole of a quotient inside an ``if`` on the held engine (issue #2060).

``X' = 10*X/(1 + X) - 1e-6`` from X = 0 reaches the pole at X = -1 by t* = 1.5118 and
ends there. The held engine reads ``if(time < 100, 10*X/(1 + X), 0)`` as
``if(bngsim_branch_0, ...)``, and the watch took that name for no condition: the run
stepped across the pole and returned X = 1e8 with no error. The pole times here are
worked by hand, or are the quadrature of ``test_pole_crossing.py``.
"""

from __future__ import annotations

import math
import re

import bngsim
import numpy as np
import pytest
from bngsim._held import held_model
from bngsim._pole_guards import pole_guards

LAW = "k*X/(1 + X)"
T_STAR = 1.5118
TOL = {"rtol": 1e-8, "atol": 1e-10}


def model(rate: str, more: str = "", x0: float = 0.0) -> bngsim.Model:
    return bngsim.Model.from_antimony_string(
        f"species X = {x0}; species Y = 0; k = 10; s = 1e-6; e = 0.01\n{more}\nR1: -> X; {rate}\n"
    )


def simulator(m: bngsim.Model, **kw) -> bngsim.Simulator:
    return bngsim.Simulator(m, "ode", switches="held", **kw)


def refusal(
    m: bngsim.Model, t_end: float = 3.0, max_step: float | None = None, **kw
) -> tuple[float, str]:
    with pytest.raises(bngsim.SimulationError) as info:
        simulator(m, **kw).run(t_span=(0.0, t_end), n_points=31, max_step=max_step, **TOL)
    text = str(info.value)
    assert info.value.code == "solver.pole_crossed", text
    assert "bngsim_branch" not in text
    at = re.search(r"refused at t=([-+0-9.eE]+)", text)
    assert at, text
    return float(at.group(1)), text


@pytest.mark.parametrize(
    "rate",
    [
        f"piecewise({LAW}, time < 100, 0)",
        f"piecewise({LAW}, X > -5, 0)",
        f"piecewise({LAW}, X < 50, 0)",
        f"piecewise({LAW}, time < 100 && X > -5, 0)",
        f"piecewise({LAW}, time > 100 || X > -5, 0)",
        f"piecewise(0, !(time < 100), {LAW})",
        f"piecewise(piecewise({LAW}, X > -5, 0), time < 100, 0)",
        f"piecewise({LAW}, k == 10, 0)",
        f"piecewise({LAW}, k, 0)",
        f"piecewise({LAW}, floor(time) < 9, 0)",
        f"{LAW}*abs(X - 3)/(3 - X)",
        "piecewise(k*X, time < 100, 0)/(1 + X)",
    ],
)
@pytest.mark.parametrize("codegen", [False, None])
def test_the_branch_a_run_is_on_is_refused_at_its_pole(rate, codegen):
    at, text = refusal(model(f"{rate} - s"), codegen=codegen)
    assert at == pytest.approx(T_STAR, abs=2e-3)
    assert "1+X" in text and "'R1'" in text


@pytest.mark.parametrize("tol", [1e-6, 1e-8, 1e-10])
@pytest.mark.parametrize("cap", ["1e2", "1e4", "1e9", "1e12"])
@pytest.mark.parametrize("rest", ["", "*piecewise(1, time < 50, 2)"])
def test_a_capped_law_does_not_carry_the_run_past_its_pole(cap, rest, tol):
    """The cap's own condition has the pole too, so either check may be the one that stops the run:
    the one of the rate law, or the one of a state that rests at a pole of a condition (#2540).
    Where X lands on -1 itself the rate there is not finite, and the refusal says so (#1836).
    With a cap of 1e2 the run went on, and X(3) read 30.67."""
    s = simulator(model(f"max({LAW}, -{cap}){rest} - s"))
    with pytest.raises(bngsim.SimulationError) as info:
        s.run(t_span=(0.0, 3.0), n_points=2, rtol=tol, atol=tol / 100)
    text = str(info.value)
    if info.value.code == "solver.pole_crossed" or "at a pole or a jump" in text:
        assert "/(1+X)" in text
        assert float(re.search(r"t=([-+0-9.eE]+)", text).group(1)) == pytest.approx(
            T_STAR, abs=0.02
        )
    elif info.value.code == "solver.branch_not_finite":
        at, x = re.search(r"at t = (\S+) on .* at X = (\S+) ", text).groups()
        assert float(at) == pytest.approx(T_STAR, abs=0.02)
        assert float(x) == -1.0
    else:
        assert info.value.code in ("solver.convergence_failure", "solver.chattering"), text


def test_a_run_with_sensitivities_stops_there_too():
    """The column grows without bound as X nears the pole, and the steps end before the
    state crosses it, as they do for the law with no ``if``."""
    s = simulator(model(f"piecewise({LAW}, time < 100, 0) - s"), sensitivity_params=["k"])
    with pytest.raises(bngsim.SimulationError) as info:
        s.run(t_span=(0.0, 3.0), n_points=31, **TOL)
    assert info.value.code in ("solver.pole_crossed", "solver.stalled")


def test_a_clone_and_a_second_run_are_refused_there_too():
    m = model(f"piecewise({LAW}, X > -5, 0) - s")
    first, _ = refusal(m)
    m.reset()
    assert refusal(m)[0] == first
    m.reset()
    assert refusal(m.clone())[0] == first


# X' = -1 - e/X from X = 1 reaches 0 at t* = 1 - e*ln((1 + e)/e) = 0.95385.
T_FALL = 1 - 0.01 * math.log(1.01 / 0.01)


@pytest.mark.parametrize(
    "denominator",
    ["max(X, -9)", "piecewise(X, time < 5, 1)", "piecewise(X, X > -9, 1)", "(X - floor(Y/2))"],
)
def test_a_denominator_with_a_switch_in_it_is_watched(denominator):
    """Between two crossings it is the quantity of the branch it is on. The previous engine
    watches a ``max`` here, and no ``if``."""
    at, _ = refusal(model(f"-1 - e/{denominator}", x0=1.0))
    assert at == pytest.approx(T_FALL, abs=1e-4)


def test_the_refusal_says_the_condition_the_model_has():
    _, text = refusal(model("-1 - e/piecewise(X, time < 5, 1)", x0=1.0))
    assert "e/if(time()<5,X,1)" in text


# --- a branch the run is not on ----------------------------------------------


def test_a_branch_not_taken_is_no_pole():
    """X' = -1, past X = -1 at t = 1 with the quotient in the other branch."""
    r = simulator(model(f"piecewise({LAW}, time > 100, 0) - 1")).run(
        t_span=(0.0, 4.0), n_points=5, **TOL
    )
    np.testing.assert_allclose(r.species[:, 0], [0, -1, -2, -3, -4], atol=1e-7)


def test_the_watch_reads_the_branch_again_at_the_crossing():
    """X falls at rate 1 to -5 by t = 5, past -1 with the quotient unread. From there
    X' = 10*X/(1 + X) - 1 climbs to the pole from below, after
    4/9 + (10/81)*ln(10/46) = 0.25605."""
    at, _ = refusal(model(f"piecewise({LAW}, time > 5, 0) - 1"), t_end=8.0)
    assert at == pytest.approx(5 + 4 / 9 + 10 / 81 * math.log(10 / 46), abs=1e-3)


def test_a_branch_left_before_the_pole_is_no_pole():
    """The quotient is read up to t = 1 alone, where X is still above -0.01, and X falls at
    rate 1 from there, past -1."""
    r = simulator(model(f"piecewise({LAW}, time < 1, 0) - piecewise(s, time < 1, 1)")).run(
        t_span=(0.0, 4.0), n_points=5, **TOL
    )
    x = r.species[:, 0]
    assert -0.01 < x[1] < 0
    np.testing.assert_allclose(x[2:], x[1] - np.array([1.0, 2.0, 3.0]), atol=1e-7)


@pytest.mark.parametrize("on_the_pole", [False, True], ids=["branch left", "branch taken"])
def test_the_watch_reads_a_branch_again_where_the_run_does_not_start_again(on_the_pole):
    """X = 2 - t. The rate of Y is 0 at X = 1, where its branch changes, and never much more, so
    the solver goes on from there with the step it was in the middle of. Its pole is at X = 1/2,
    and the steps are kept short enough that none spans both."""
    small = "1e-14*(X - 1)/(X - 0.5)"
    rate = f"piecewise(0, X > 1, {small})" if on_the_pole else f"piecewise({small}, X > 1, 0)"
    m = model("-1", more=f"R2: -> Y; {rate}", x0=2.0)
    if on_the_pole:
        at, _ = refusal(m, max_step=0.3)
        assert 1.5 <= at <= 1.8
        return
    r = simulator(m).run(t_span=(0.0, 3.0), n_points=4, **TOL)
    np.testing.assert_allclose(r.species[:, 0], [2, 1, 0, -1], atol=1e-9)
    assert r.solver_stats["n_steps"] < 100


@pytest.mark.parametrize(
    ("factor", "more"),
    [
        ("piecewise(2, time < 9, 1)*", ""),
        ("max(2, time)*", ""),
        ("", " + 0.001*tanh(k/(2 + X*X*piecewise(1, time < 1, 2)))"),
    ],
)
def test_a_zero_that_is_no_pole_still_runs(factor, more):
    """X*(1 - 1/(X*2)) is X - 1/2, finite where X is 0: X' is near -1 all the way."""
    r = simulator(model(f"-1 + 0.001*{factor}X*(1 - 1/(X*2)){more}", x0=1.0)).run(
        t_span=(0.0, 3.0), n_points=31, **TOL
    )
    assert r.species[-1, 0] == pytest.approx(-2.0, abs=0.02)


# --- the listing -------------------------------------------------------------


def test_without_what_the_slots_stand_for_the_quotient_is_not_listed():
    """The control: what the held engine watched before."""
    copy = held_model(model(f"piecewise({LAW}, time < 100, 0) - s")).model
    assert pole_guards(copy._core) == []
    assert len(pole_guards(copy._core, copy._branch_reads)) == 1


def test_a_choice_between_parameters_is_watched_on_the_previous_engine_too():
    """``if(k > 5, X, 1)`` jumps nowhere in a run."""
    m = model("-1 - e/piecewise(X, k > 5, 1)", x0=1.0)
    with pytest.raises(bngsim.SimulationError) as info:
        bngsim.Simulator(m, "ode", switches="live").run(t_span=(0.0, 3.0), n_points=31, **TOL)
    assert info.value.code == "solver.pole_crossed"
