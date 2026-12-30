"""steady_state() at the default tolerances gives up where a species that
decays to 0 is held under the rounding of its own rate (issue #2441).

The default reads a scalar ``atol`` as a ceiling: a species that starts at 0
is held to ``rtol`` of machine epsilon of the largest species. STALLS is
BIOMD0000000696 (Boada 2016, an incoherent feed-forward loop) written out.
Its x3 is bound by x2, at 6.6e5, and released again at a rate written as
``-b/(4*k) + sqrt(b^2 + ...)/(4*k)``, a difference of two numbers near 50
whose rounding is about 1e-14; and it carries the write-only total of
``|x8'|`` the model's authors report from, which starts at 1e-15. Six species
are held to 6.3e-18, CVODE spends 30,000 to 45,000 steps on them and fails.

The solve is then made once more, with a species that starts at 0 held no
finer than machine epsilon of the largest, 6.3e-12 here.
"""

from __future__ import annotations

import bngsim
import bngsim._bngsim_core as core
import numpy as np
import pytest

EPS = float(np.finfo(float).eps)

STALLS = """species x1 = 12.397351; species x2 = 28336.802; species x3 = 0; species x4 = 0
species x5 = 0; species x6 = 0; species x7 = 0; species x8 = 0; species x9 = 9000
species T = 1e-15
M := -(d_AI + k_2r)/(4*k_3f) + sqrt((d_AI + k_2r)^2 + 8*k_3f*(k_2f*x2*x3 + 2*k_3r*x4))/(4*k_3f)
K := 1e-15*2.4e8/180
r01: -> x1; 104
r02: -> x2; 80*x1
r03: x1 -> ; 0.3624*x1
r04: x2 -> ; 0.035*x2
r05: x2 + x3 -> ; k_2f*x2*x3
r06: x3 -> ; 0.06*x3
r07: x3 -> ; 0.0164*x3
r08: x9 -> ; 0.0164*x9
r09: x4 -> ; 0.035*x4
r10: -> x5; x4/(107.4 + x4)
r11: -> x6; x5
r12: x6 -> ; 0.016*x6
r13: x5 -> ; 0.3624*x5
r14: -> x7; (x4 + 0.05*1.15*x6 + 0.05*8.56*x4*x6)/(0.2 + 0.01*x4 + 1.15*x6 + 8.56*x4*x6)
r15: -> x8; 11.42*x7
r16: x8 -> ; 0.2784*x8
r17: x7 -> ; 0.3624*x7
r18: x4 -> ; k_3r*x4
r19: -> x2 + x3; k_2r*M
r20: -> x4; k_3f*M*M
r21: -> x3; 0.06*x9
r22: x9 -> ; K*0.06*x9
r23: -> x9; K*0.06*x3
rT: -> T; abs(11.42*x7 - 0.2784*x8)
k_2f = 0.1; k_3f = 0.1; k_2r = 20; k_3r = 1; d_AI = 0.035
"""
X2_START, X2_REST = 28336.802, 104 * 80 / (0.3624 * 0.035)

# X is held under its rate's rounding here too, and CVODE keeps stepping: the
# march runs to max_time and has not settled. No failure of the integrator.
RUNS_OUT = """species B = 10000; species S = 100; species X = 0; species T = 1e-15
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

# B at rest at 1e5 beside a cubic at a scale of 1e-12, so slow that Y stays
# at half its scale: every run ends at Y = s, and Y = 0.3 s is its unstable
# root. Under machine epsilon of B, 2.2e-11, Y would pass any test anywhere.
SLOW = """species B = 100000; species Y = 5e-13; species Z = 0
k = 1e-9; s = 1e-12
RB: -> B; 100000 - B
RY: -> Y; -k*Y*(Y/s - 0.3)*(Y/s - 1)
RZ: Z -> ; Z
"""

KW = {"rtol": 1e-6, "max_time": 1e6}
METHODS = ["integration", "newton"]


def _sim(text: str, **kw) -> bngsim.Simulator:
    return bngsim.Simulator(bngsim.Model.from_antimony_string(text), method="ode", **kw)


def _mask(sim: bngsim.Simulator):
    sink = np.asarray(sim.model.is_pure_sink(), dtype=bool)
    return ~sink if sink.any() else None


def _solve(text: str, **kw):
    sim = _sim(text)
    return sim.steady_state(mask=_mask(sim), **{**KW, **kw})


def _first_atol(text: str) -> list[float]:
    sim = _sim(text)
    return list(sim._steady_state_atol(None, "scaled", sim.model.get_state(), 1e-6).vector)


@pytest.fixture
def solves(monkeypatch):
    """Each core solve a call makes: (converged, integrator_failed, n_steps,
    n_rhs_evals, concentrations)."""
    made: list[tuple] = []
    find = core.find_steady_state

    def counted(model, opts):
        result = find(model, opts)
        made.append(
            (
                result.converged,
                result.integrator_failed,
                result.n_steps,
                result.n_rhs_evals,
                list(result.concentrations),
            )
        )
        return result

    monkeypatch.setattr(core, "find_steady_state", counted)
    return made


def _at_rest(sim: bngsim.Simulator, ss) -> None:
    x = dict(zip(sim.model.species_names, ss.concentrations, strict=True))
    assert x["x1"] == pytest.approx(104 / 0.3624, rel=1e-5)
    assert x["x2"] == pytest.approx(X2_REST, rel=1e-5)
    # The rest decay to 0: each within the floor the second solve holds it to.
    for name in ("x3", "x4", "x5", "x6", "x7", "x8"):
        assert abs(x[name]) <= EPS * X2_START, name
    assert abs(x["x9"]) <= 1e-8


@pytest.mark.previous_engine
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("sim_kw", [{}, {"codegen": False}], ids=["compiled", "interpreted"])
def test_the_default_converges_where_its_first_solve_fails(method, sim_kw, solves):
    sim = _sim(STALLS, **sim_kw)
    ss = sim.steady_state(method=method, mask=_mask(sim), **KW)
    assert ss.converged and ss.atol_retried
    (first, second) = solves
    assert first[:2] == (False, True) and second[0]
    # The work of both solves.
    assert ss.n_steps == first[2] + second[2] and first[2] > 1_000
    assert ss.n_rhs_evals == first[3] + second[3]
    # By a wide margin: the run from the state moves no species a thousandth
    # of its tolerance.
    assert ss.continued_run_distance < 1e-2
    _at_rest(sim, ss)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("sim_kw", [{}, {"codegen": False}], ids=["compiled", "interpreted"])
def test_the_held_engine_makes_the_second_solve_too(method, sim_kw):
    """``solves`` counts the calls of the engine before it, so this asks the result alone."""
    sim = _sim(STALLS, **sim_kw)
    ss = sim.steady_state(method=method, mask=_mask(sim), **KW)
    assert ss.converged and ss.atol_retried and ss.continued_run_distance < 1e-2
    _at_rest(sim, ss)
    given = _solve(STALLS, method=method, atol=_first_atol(STALLS))
    assert not given.converged and not given.atol_retried


@pytest.mark.previous_engine
@pytest.mark.parametrize("method", METHODS)
def test_the_first_solve_alone_does_not_converge(method, solves):
    """The control: the default's own vector, given, which is not retried."""
    first = _first_atol(STALLS)
    assert first[2] == pytest.approx(1e-6 * EPS * X2_START, abs=0)  # x3: rtol of eps of x2
    ss = _solve(STALLS, method=method, atol=first)
    assert not ss.converged and not ss.atol_retried
    assert [s[:3] for s in solves] == [(False, True, ss.n_steps)]


@pytest.mark.previous_engine
def test_a_scalar_given_is_retried_as_the_default_is(solves):
    ss = _solve(STALLS, atol=1e-9)
    assert ss.converged and ss.atol_retried and len(solves) == 2


@pytest.mark.parametrize("method", METHODS)
def test_a_solve_that_converges_is_not_made_twice(method, solves):
    """The first solve's answer, to the bit, and its step count."""
    ss = _solve(ARRIVES, method=method)
    given = _solve(ARRIVES, method=method, atol=_first_atol(ARRIVES))
    assert ss.converged and not ss.atol_retried and len(solves) == 2
    np.testing.assert_array_equal(ss.concentrations, given.concentrations)
    assert ss.n_steps == given.n_steps and ss.n_rhs_evals == given.n_rhs_evals


@pytest.mark.parametrize("method", METHODS)
def test_a_solve_that_runs_out_of_time_is_not_made_again(method, solves):
    """It has a second tolerance to try, and no failure of the integrator."""
    sim = _sim(RUNS_OUT)
    state = sim.model.get_state()
    first = sim._steady_state_atol(None, "scaled", state, 1e-6)
    assert sim._steady_state_retry_atol(first, state) is not None
    ss = sim.steady_state(method=method, **KW)
    assert not ss.converged and not ss.atol_retried
    assert [s[:3] for s in solves] == [(False, False, ss.n_steps)]


@pytest.mark.parametrize("method", METHODS)
def test_a_slow_species_under_the_floor_is_not_called_at_rest(method, solves):
    """Made again with Y held to eps of B, 44 times Y, the solve came back
    converged at Y = 0.3 s, the unstable root, or where it started."""
    ss = _sim(SLOW).steady_state(method=method)
    assert not ss.converged and not ss.atol_retried and len(solves) == 1
    assert ss.concentrations[1] == pytest.approx(5e-13, rel=1e-3, abs=0)


@pytest.mark.parametrize(
    "atol",
    [
        pytest.param("auto", id="auto"),
        pytest.param(bngsim.ExactAtol(1e-20), id="exact"),
        pytest.param(bngsim.TrackingAtol(decades=3), id="tracking"),
    ],
)
def test_a_tolerance_that_is_the_callers_own_has_no_second_solve(atol):
    sim = _sim(STALLS)
    state = sim.model.get_state()
    own = sim._steady_state_atol(atol, "scaled", state, 1e-6)
    assert sim._steady_state_retry_atol(own, state) is None


@pytest.mark.previous_engine
def test_a_vector_given_is_solved_once(solves):
    """One that fails as the default's first solve does."""
    assert not _solve(STALLS, atol=_first_atol(STALLS)).atol_retried
    assert len(solves) == 1 and solves[0][1]


@pytest.mark.previous_engine
def test_the_residual_criterion_has_no_second_solve(solves):
    sim = _sim(STALLS)
    state = sim.model.get_state()
    own = sim._steady_state_atol(None, "residual", state, 1e-6)
    assert own is None and sim._steady_state_retry_atol(own, state) is None
    assert not sim.steady_state(criterion="residual", mask=_mask(sim), **KW).atol_retried
    assert len(solves) == 1


def test_the_second_solves_floor():
    """Machine epsilon of the largest species, for a species that starts at
    0; one that starts above 0 keeps its entry, and so does one at the
    scalar."""
    sim = _sim(STALLS)
    state = np.asarray(sim.model.get_state())
    first = sim._steady_state_atol(None, "scaled", state, 1e-6)
    again = sim._steady_state_retry_atol(first, state)
    assert again.scalar == first.scalar == 1e-8
    names = sim.model.species_names
    for name, start, before, after in zip(names, state, first.vector, again.vector, strict=True):
        if start == 0.0:
            assert before == pytest.approx(1e-6 * EPS * X2_START, abs=0), name
            assert after == EPS * X2_START, name
        else:
            assert after == before, name
    # T starts at 1e-15.
    assert again.vector[names.index("T")] == pytest.approx(1e-6 * EPS * X2_START, abs=0)
    assert again.vector[names.index("x2")] == 1e-8


def test_a_floor_above_the_scalar_is_the_scalar():
    big = STALLS.replace("x2 = 28336.802", "x2 = 1e12")
    sim = _sim(big)
    state = np.asarray(sim.model.get_state())
    first = sim._steady_state_atol(None, "scaled", state, 1e-6)
    again = sim._steady_state_retry_atol(first, state)
    assert max(again.vector) == 1e-8 and again.vector[2] == 1e-8


def test_a_fixed_species_sets_no_floor():
    text = RUNS_OUT.replace("species B = 10000", "species $B = 10000").replace(
        "RB: -> B; 100000 - B\n", ""
    )
    sim = _sim(text)
    state = sim.model.get_state()
    first = sim._steady_state_atol(None, "scaled", state, 1e-6)
    again = sim._steady_state_retry_atol(first, state)
    # The largest species that is integrated is S, at 100; X starts at 0.
    assert again.vector[2] == EPS * 100


def test_a_model_in_small_units_keeps_a_floor_of_its_own_scale():
    """Every species under 1e-12: the second solve holds the one at 0 to eps
    of that, not to a number in some other model's units."""
    text = "species A = 1e-12; species C = 0; species T = 1e-27\nR1: A -> C; A\nRT: T -> ; T\n"
    sim = _sim(text)
    state = sim.model.get_state()
    first = sim._steady_state_atol(None, "scaled", state, 1e-6)
    again = sim._steady_state_retry_atol(first, state)
    assert again.vector == [first.vector[0], EPS * 1e-12, first.vector[2]]


def test_no_second_solve_where_no_entry_is_under_the_floor():
    sim = _sim("species A = 1; species C = 0.5\nR1: A -> C; A\nR2: C -> A; C\n")
    state = sim.model.get_state()
    first = sim._steady_state_atol(None, "scaled", state, 1e-6)
    assert sim._steady_state_retry_atol(first, state) is None
    assert sim._steady_state_retry_atol(None, state) is None
    assert sim._steady_state_retry_atol(1e-8, state) is None


@pytest.mark.parametrize("n_workers", [None, 2])
def test_a_batch_entry_is_retried_as_a_single_solve_is(n_workers):
    sim = _sim(STALLS)
    single = _solve(STALLS)
    entries = sim.steady_state_batch(
        [{"k_2r": 20.0}, {"k_2r": 20.0}], mask=_mask(sim), n_workers=n_workers, **KW
    )
    for ss in entries:
        assert ss.converged and ss.atol_retried
        np.testing.assert_array_equal(ss.concentrations, single.concentrations)
        assert ss.n_steps == single.n_steps


@pytest.mark.previous_engine
def test_a_second_solve_that_raises_leaves_the_first_ones_result(monkeypatch):
    alone = _solve(STALLS, atol=_first_atol(STALLS))
    find = core.find_steady_state
    calls = []

    def second_raises(model, opts):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("the looser march threw")
        return find(model, opts)

    monkeypatch.setattr(core, "find_steady_state", second_raises)
    ss = _solve(STALLS)
    assert len(calls) == 2 and not ss.converged and not ss.atol_retried
    np.testing.assert_array_equal(ss.concentrations, alone.concentrations)


@pytest.mark.previous_engine
def test_a_second_solve_that_does_not_converge_returns_the_first_and_counts_both(solves):
    """With difference quotients asked for, BIOMD0000000696's second solve
    does not converge either."""
    sim = _sim(STALLS, jacobian="fd")
    ss = sim.steady_state(mask=_mask(sim), **KW)
    assert not ss.converged and not ss.atol_retried
    (first, second) = solves
    assert first[:2] == (False, True) and not second[0]
    assert ss.n_steps == first[2] + second[2]
    assert ss.n_rhs_evals == first[3] + second[3]
    assert first[4] != second[4]
    np.testing.assert_array_equal(ss.concentrations, first[4])


def _with_w(s: float, k: float, more: str = "") -> str:
    """STALLS beside W, from 0, that grows to rest at s; W = -s/1000 is the
    root it leaves, at rate k."""
    return STALLS + f"species W = 0\nRW: -> W; {k}*(W + {1e-3 * s})*(1 - W/{s})\n" + more


@pytest.mark.previous_engine
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(("s", "k"), [(5e-12, 1e-6), (1e-9, 1e-7)])
def test_a_second_answer_the_system_leaves_is_not_returned(method, s, k, solves):
    """Under the second solve's floor W passes the run test at the root it
    grows away from; its eigenvalue there, k, times max_time, is 1 or 0.1.
    That is slow enough that both methods end on that root, whatever the
    rounding."""
    sim = _sim(_with_w(s, k))
    ss = sim.steady_state(method=method, mask=_mask(sim), **KW)
    (first, second) = solves
    assert first[:2] == (False, True) and second[0]
    assert second[4][-1] == pytest.approx(-1e-3 * s, rel=1e-3, abs=0)
    assert not ss.converged and not ss.atol_retried
    np.testing.assert_array_equal(ss.concentrations, first[4])
    assert ss.n_steps == first[2] + second[2]


@pytest.mark.previous_engine
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(("s", "k"), [(5e-12, 1e-4), (1e-9, 1e-5)])
def test_a_second_answer_is_returned_only_where_w_rests(method, s, k, solves):
    """A faster W: k times max_time is 100 or 10, and rounding decides whether
    the second solve ends at the root W leaves, at s, or unconverged. That
    differs between machines (issue #2474). An answer is returned where W is
    drawn to s, which is above s/2, and nowhere else."""
    sim = _sim(_with_w(s, k))
    ss = sim.steady_state(method=method, mask=_mask(sim), **KW)
    (first, second) = solves
    assert first[:2] == (False, True)
    at_rest = second[0] and second[4][-1] > s / 2
    assert ss.converged == ss.atol_retried == at_rest
    if at_rest:  # within the floor the second solve holds W to
        assert abs(second[4][-1] - s) <= EPS * X2_START
    np.testing.assert_array_equal(ss.concentrations, (second if at_rest else first)[4])
    assert ss.n_steps == first[2] + second[2]


@pytest.mark.previous_engine
def test_a_species_switched_on_by_one_under_the_floor_is_not_returned_off(solves):
    """V rests at 1000 once W passes s/2; the second solve had it at 0. W is
    slow, as above, so that the second solve converges whatever the rounding."""
    s = 5e-12
    more = f"species V = 0\nRV1: -> V; piecewise(1000, W > {s / 2}, 0)\nRV2: V -> ; V\n"
    sim = _sim(_with_w(s, 1e-6, more))
    ss = sim.steady_state(method="newton", mask=_mask(sim), **KW)
    assert len(solves) == 2 and solves[1][0] and solves[1][4][-1] == 0.0
    assert not ss.converged and not ss.atol_retried


@pytest.mark.parametrize("method", METHODS)
def test_a_second_answer_the_system_rests_at_is_returned_beside_w(method):
    """The same W, fast: the second solve finds it at s."""
    sim = _sim(_with_w(5e-12, 1.0))
    ss = sim.steady_state(method=method, mask=_mask(sim), **KW)
    assert ss.converged and ss.atol_retried
    assert ss.concentrations[-1] == pytest.approx(5e-12, rel=1e-3, abs=0)


def test_rests_asks_the_eigenvalues_over_max_time():
    sim = _sim("species A = 1; species C = 0\nR1: A -> C; A\nR2: -> C; 1e-4*C\n")
    assert sim._steady_state_rests(sim.model, [0.0, 0.0], 99.0)  # 1e-4 * 99 < 0.01
    assert not sim._steady_state_rests(sim.model, [0.0, 0.0], 101.0)
    monkey = type(sim)._SS_RETRY_RESTS_MAX_SPECIES
    try:
        type(sim)._SS_RETRY_RESTS_MAX_SPECIES = 1
        assert not sim._steady_state_rests(sim.model, [0.0, 0.0], 1.0)
    finally:
        type(sim)._SS_RETRY_RESTS_MAX_SPECIES = monkey


def test_rests_is_no_where_the_jacobian_has_no_value(monkeypatch):
    sim = _sim(STALLS)

    def refuses(self, y, t=0.0, *, sparse=False):
        raise bngsim.SimulationError("the Jacobian has no value there")

    monkeypatch.setattr(bngsim.Model, "jacobian", refuses)
    ss = sim.steady_state(mask=_mask(sim), **KW)
    assert not ss.converged and not ss.atol_retried


def test_the_models_state_is_where_the_solve_found_it():
    sim = _sim(STALLS)
    before = np.array(sim.model.get_state())
    assert sim.steady_state(mask=_mask(sim), **KW).atol_retried
    np.testing.assert_array_equal(before, sim.model.get_state())


def test_the_cli_form_says_which_solve_answered():
    from bngsim import _steady_form

    assert _steady_form.steady_state(_solve(STALLS))["atol_retried"] is True
    assert _steady_form.steady_state(_solve(ARRIVES))["atol_retried"] is False


def test_no_second_solve_where_no_species_starts_at_zero():
    """A ceiling with entries under the floor, each of a species above 0."""
    sim = _sim("species A = 1e6; species C = 1e-12\nR1: A -> C; A\nR2: C -> A; C\n")
    state = sim.model.get_state()
    first = sim._steady_state_atol(None, "scaled", state, 1e-6)
    assert min(first.vector) < EPS * 1e6
    assert sim._steady_state_retry_atol(first, state) is None


@pytest.mark.previous_engine
def test_a_solve_that_converged_through_a_failure_is_not_made_again(monkeypatch):
    """A march can fail and its polish still converge: that is an answer."""
    from types import SimpleNamespace

    sim = _sim(STALLS)
    state = sim.model.get_state()
    first = sim._steady_state_atol(None, "scaled", state, 1e-6)
    answer = SimpleNamespace(converged=True, integrator_failed=True, n_steps=7, n_rhs_evals=9)
    calls = []
    monkeypatch.setattr(core, "find_steady_state", lambda m, o: calls.append(1) or answer)
    opts = core.SteadyStateOptions()
    assert sim._find_steady_state(sim.model, opts, first, state, "x") == (answer, False, 0, 0)
    assert calls == [1]
