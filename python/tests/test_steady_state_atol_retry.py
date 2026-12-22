"""steady_state() at the default tolerances does not converge where a species
decays to 0 under the rounding of its own rate (issue #2441).

The default reads a scalar ``atol`` as a ceiling: a species that starts at 0
is held to ``rtol`` of machine epsilon of the largest species. In the model
here X is bound by B, at 1e5, and released again at a rate written as
``-a/(4*k3) + sqrt(a^2 + ...)/(4*k3)``, a difference of two numbers near 50
whose rounding is about 1e-14. X is held to 2.2e-18, which that rounding
moves it past at every step: the march takes its whole budget and stops
short. BIOMD0000000696 is this model with nine species.

The solve is then made once more, with no species held finer than machine
epsilon of the largest, 2.2e-11 here.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest

EPS = float(np.finfo(float).eps)

STALLS = """species B = 10000; species S = 100; species X = 0; species T = 1e-15
a = 20; kf = 0.1; k3 = 0.1
M := -a/(4*k3) + sqrt(a^2 + 8*k3*kf*B*X)/(4*k3)
RB: -> B; 100000 - B
RS: S -> X; S
R5: B + X -> ; kf*B*X
R19: -> B + X; a*M
RX: X -> ; 0.01*X
RT: T -> ; T
"""

# The same species with no rounding to chase: the first solve converges.
ARRIVES = """species B = 10000; species S = 100; species X = 0; species T = 1e-15
RB: -> B; 100000 - B
RS: S -> X; S
RX: X -> ; 0.01*X
RT: T -> ; T
"""

# X grows without bound: no solve converges.
NO_REST = """species B = 10000; species X = 0; species T = 1e-15
RB: -> B; 100000 - B
RX: -> X; 1
RT: T -> ; T
"""

KW = {"rtol": 1e-6, "max_time": 1e6}
METHODS = ["integration", "newton"]


def _sim(text: str) -> bngsim.Simulator:
    return bngsim.Simulator(bngsim.Model.from_antimony_string(text), method="ode")


def _first_atol(text: str) -> list[float]:
    sim = _sim(text)
    return list(sim._steady_state_atol(None, "scaled", sim.model.get_state(), 1e-6).vector)


@pytest.mark.parametrize("method", METHODS)
def test_the_default_converges_where_its_first_solve_stalls(method):
    ss = _sim(STALLS).steady_state(method=method, **KW)
    assert ss.converged and ss.atol_retried
    b, s, x, t = ss.concentrations
    assert b == pytest.approx(1e5, rel=1e-6)
    # X and S rest at 0, each within the floor the second solve holds them to.
    assert abs(x) <= 10 * EPS * 1e5 and abs(s) <= 1e-8 and abs(t) <= 10 * EPS * 1e5


@pytest.mark.parametrize("method", METHODS)
def test_the_first_solve_alone_does_not_converge(method):
    """The control: the default's own vector, given, which is not retried."""
    first = _first_atol(STALLS)
    assert first[2] == pytest.approx(1e-6 * EPS * 1e4)  # X, at rtol of eps of B's start
    ss = _sim(STALLS).steady_state(method=method, atol=first, **KW)
    assert not ss.converged and not ss.atol_retried


@pytest.mark.parametrize("method", METHODS)
def test_a_scalar_given_is_retried_as_the_default_is(method):
    ss = _sim(STALLS).steady_state(method=method, atol=1e-8, **KW)
    assert ss.converged and ss.atol_retried


@pytest.mark.parametrize("method", METHODS)
def test_a_solve_that_converges_is_not_made_twice(method):
    """The first solve's answer, to the bit, and its step count."""
    ss = _sim(ARRIVES).steady_state(method=method, **KW)
    given = _sim(ARRIVES).steady_state(method=method, atol=_first_atol(ARRIVES), **KW)
    assert ss.converged and not ss.atol_retried
    np.testing.assert_array_equal(ss.concentrations, given.concentrations)
    assert ss.n_steps == given.n_steps and ss.n_rhs_evals == given.n_rhs_evals


@pytest.mark.parametrize("method", METHODS)
def test_where_neither_converges_the_first_solves_result_is_returned(method):
    ss = _sim(NO_REST).steady_state(method=method, rtol=1e-6, max_time=1e3)
    given = _sim(NO_REST).steady_state(
        method=method, atol=_first_atol(NO_REST), rtol=1e-6, max_time=1e3
    )
    assert not ss.converged and not ss.atol_retried
    np.testing.assert_array_equal(ss.concentrations, given.concentrations)
    assert ss.n_steps == given.n_steps


@pytest.mark.parametrize(
    "atol",
    [
        pytest.param("auto", id="auto"),
        pytest.param(bngsim.ExactAtol(1e-20), id="exact"),
        pytest.param(bngsim.TrackingAtol(decades=3), id="tracking"),
    ],
)
def test_a_tolerance_that_is_the_callers_own_is_solved_once(atol):
    sim = _sim(STALLS)
    assert (
        sim._steady_state_retry_atol(
            sim._steady_state_atol(atol, "scaled", sim.model.get_state(), 1e-6),
            sim.model.get_state(),
        )
        is None
    )
    assert not sim.steady_state(atol=atol, rtol=1e-6, max_time=10.0).atol_retried


def test_the_residual_criterion_is_solved_once():
    sim = _sim(STALLS)
    assert sim._steady_state_atol(None, "residual", sim.model.get_state(), 1e-6) is None
    assert not sim.steady_state(criterion="residual", **KW).atol_retried


def test_the_second_solves_floor():
    """Machine epsilon of the largest species not $-fixed, under the scalar;
    an entry above it is kept."""
    sim = _sim(STALLS)
    state = sim.model.get_state()
    first = sim._steady_state_atol(None, "scaled", state, 1e-6)
    again = sim._steady_state_retry_atol(first, state)
    assert again.scalar == first.scalar == 1e-8
    assert again.vector == [1e-8, 1e-8, EPS * 1e4, EPS * 1e4]
    # A coarser floor than the scalar is the scalar.
    big = bngsim.Model.from_antimony_string(STALLS.replace("B = 10000", "B = 1e12"))
    sim = bngsim.Simulator(big, method="ode")
    first = sim._steady_state_atol(None, "scaled", big.get_state(), 1e-6)
    assert sim._steady_state_retry_atol(first, big.get_state()).vector == [1e-8] * 4


def test_a_fixed_species_sets_no_floor():
    text = STALLS.replace("species B = 10000", "species $B = 10000").replace(
        "RB: -> B; 100000 - B\n", ""
    )
    sim = _sim(text)
    state = sim.model.get_state()
    first = sim._steady_state_atol(None, "scaled", state, 1e-6)
    again = sim._steady_state_retry_atol(first, state)
    # The largest species that is integrated is S, at 100.
    assert again is not None and min(again.vector) == pytest.approx(EPS * 100)


def test_a_model_in_small_units_keeps_a_floor_of_its_own_scale():
    """Every species under 1e-12: the second solve holds them to eps of that,
    not to a number in some other model's units."""
    text = "species A = 1e-12; species C = 0; species T = 1e-27\nR1: A -> C; A\nRT: T -> ; T\n"
    sim = _sim(text)
    state = sim.model.get_state()
    first = sim._steady_state_atol(None, "scaled", state, 1e-6)
    again = sim._steady_state_retry_atol(first, state)
    assert again is None or max(again.vector) <= 1e-6 * 1e-12


def test_no_second_solve_where_no_entry_is_under_the_floor():
    sim = _sim("species A = 1; species C = 0.5\nR1: A -> C; A\nR2: C -> A; C\n")
    state = sim.model.get_state()
    first = sim._steady_state_atol(None, "scaled", state, 1e-6)
    assert sim._steady_state_retry_atol(first, state) is None
    assert sim._steady_state_retry_atol(None, state) is None


@pytest.mark.parametrize("method", METHODS)
def test_a_batch_entry_is_retried_as_a_single_solve_is(method):
    sim = _sim(STALLS)
    single = _sim(STALLS).steady_state(method=method, **KW)
    for ss in sim.steady_state_batch([{"a": 20.0}, {"a": 20.0}], method=method, **KW):
        assert ss.converged and ss.atol_retried
        np.testing.assert_array_equal(ss.concentrations, single.concentrations)


def test_the_models_state_is_where_the_solve_found_it():
    sim = _sim(STALLS)
    before = np.array(sim.model.get_state())
    assert sim.steady_state(**KW).atol_retried
    np.testing.assert_array_equal(before, sim.model.get_state())
