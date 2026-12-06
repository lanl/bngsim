"""The steady-state polish solves for the species that move, accepts a root to
the rounding of its rates, and keeps the totals the solve started with
(issue #2198).

- A ``$``-fixed species has no equation: its row of the Newton matrix is 0.
  Unmasked, the polish kept it among its unknowns, beside a conservation law
  as the law's independent species and in a model with no law as one of the
  full system's, and KINSOL failed its first linear setup on every such model.
  ``method="newton"`` then fell back to integration, with no stability
  verdict, and ``method="integration"`` returned its march unpolished.
- The polish was kept only where ``||f||_2/n < tol``. Where the rounding of f
  at the root is above ``tol``, no state passes, and the solve came back
  unconverged at the root.
- The polish took the conserved totals from the state the march ended at. A
  march keeps them only to its tolerance, so the polish went to the root of
  the drifted totals, which the Newton step and the run test, which keep a
  state's own totals, cannot tell from the steady state.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest

# A + $S -> B + $S at k1, B -> A at k2: dB/dt = k1·S·(1 - B) - k2·B, so
# B* = k1·S/(k1·S + k2) = 0.4, A* = 0.6, and the one eigenvalue is
# -(k1·S + k2) = -5.
FIXED_BESIDE_A_LAW = """begin parameters
    1 k1 1
    2 k2 3
end parameters
begin species
    1 A() 1
    2 B() 0
    3 $S() 2
end species
begin reactions
    1 1,3 2,3 k1
    2 2 1 k2
end reactions
"""

# The same with S free: its rate is 0, so it is a law of its own.
FREE_BESIDE_A_LAW = FIXED_BESIDE_A_LAW.replace("$S()", "S()")

# $S -> $S + A at k1, A -> 0 at k2, and no law: A* = k1·S/k2 = 2/3, and the
# one eigenvalue is -k2 = -3.
FIXED_NO_LAW = """begin parameters
    1 k1 1
    2 k2 3
end parameters
begin species
    1 A() 1
    2 $S() 2
end species
begin reactions
    1 2 1,2 k1
    2 1 0 k2
end reactions
"""

# A + B <-> C, C -> D, D -> A + B: two laws, A + C + D and B + C + D. At a
# scale of 1 the rounding of f at the root is about 1e-16.
CYCLE = """begin parameters
    1 kf 1.3
    2 kr 0.7
    3 k3 0.37
    4 k4 0.11
end parameters
begin species
    1 A() 1.7
    2 B() 2.9
    3 C() 0
    4 D() 0
end species
begin reactions
    1 1,2 3 kf
    2 3 1,2 kr
    3 3 4 k3
    4 4 1,2 k4
end reactions
"""


# Nothing to solve for: every species fixed, or the one free species pinned by
# a law of its own (S + A -> S + A leaves A where it is) beside a fixed one.
ALL_FIXED = """begin parameters
    1 k 1
end parameters
begin species
    1 $A() 1
    2 $B() 2
end species
begin reactions
    1 1 2 k
end reactions
"""

PINNED = """begin parameters
    1 k 1
end parameters
begin species
    1 A() 1
    2 $S() 2
end species
begin reactions
    1 1,2 1,2 k
end reactions
"""


def _model(tmp_path, text: str, name: str = "m.net") -> bngsim.Model:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return bngsim.Model.from_net(str(path))


@pytest.mark.parametrize(
    ("text", "a_star", "eigenvalue"),
    [(FIXED_BESIDE_A_LAW, 0.6, -5.0), (FIXED_NO_LAW, 2.0 / 3.0, -3.0)],
    ids=["beside-a-law", "no-law"],
)
def test_newton_solves_a_model_with_a_fixed_species(tmp_path, text, a_star, eigenvalue):
    """method="newton" polishes by Newton and certifies the root, as it does
    the same model with S free; the fixed species is no unknown of the
    certificate, whose spectrum is the one moving species'."""
    ss = bngsim.Simulator(_model(tmp_path, text), method="ode").steady_state(method="newton")
    assert ss.converged
    assert ss.method_used == "newton"
    assert ss.root_stability == "stable"
    assert ss.concentrations[0] == pytest.approx(a_star, rel=1e-13)
    np.testing.assert_allclose(np.asarray(ss.eigenvalues), [eigenvalue], rtol=1e-10)


def test_a_fixed_species_and_a_free_one_with_no_rate_solve_alike(tmp_path):
    """The issue's pair: S fixed and S free (a law of its own) give the same
    method, verdict, spectrum and state."""
    fixed = bngsim.Simulator(_model(tmp_path, FIXED_BESIDE_A_LAW, "fixed.net"), method="ode")
    free = bngsim.Simulator(_model(tmp_path, FREE_BESIDE_A_LAW, "free.net"), method="ode")
    a = fixed.steady_state(method="newton")
    b = free.steady_state(method="newton")
    assert (a.method_used, a.root_stability) == (b.method_used, b.root_stability)
    assert (a.method_used, a.root_stability) == ("newton", "stable")
    np.testing.assert_allclose(np.asarray(a.eigenvalues), np.asarray(b.eigenvalues), rtol=1e-12)
    np.testing.assert_allclose(a.concentrations, b.concentrations, rtol=1e-13)


def _off_the_start(model: bngsim.Model, x, rtol: float, atol: float) -> float:
    """The largest move of a conserved total from the start's, in the
    tolerances of its members, sum_i |L_ki| (rtol |x_i| + atol), the fixed
    ones left out."""
    laws = np.asarray(model.conservation_laws["coefficients"], dtype=float)
    x0 = np.asarray(model.get_state(), dtype=float)
    x = np.asarray(x, dtype=float)
    fixed = np.asarray(model._core.species_is_fixed, dtype=bool)
    allowed = np.abs(np.where(fixed, 0.0, laws)) @ (rtol * np.abs(x) + atol)
    return float(np.max(np.abs(laws @ x - laws @ x0) / allowed))


_LINEAR_SOLVERS = [
    "dense",
    pytest.param("klu", marks=pytest.mark.skipif(not bngsim.HAS_KLU, reason="KLU not compiled")),
]


def _suite_solve(path, method, linear_solver):
    """The differential suite's call: rtol 1e-6, atol 1e-9, max_time 1e6."""
    model = bngsim.Model.from_sbml(str(path))
    kwargs = {"force_sparse_linear_solver": True} if linear_solver == "klu" else {}
    sim = bngsim.Simulator(model, method="ode", codegen=False, **kwargs)
    return model, sim.steady_state(method=method, rtol=1e-6, atol=1e-9, max_time=1e6)


@pytest.mark.parametrize("linear_solver", _LINEAR_SOLVERS)
def test_a_model_with_boundary_species_and_laws_is_polished(data_dir, linear_solver):
    """BIOMD0000000038 (17 species, 4 of them boundary species, 4 laws).
    method="newton" solves by Newton and certifies the root, where it came
    back by integration with no verdict; method="integration" is polished
    onto the start's totals, where its march, 0.1 to 0.4 of its members'
    tolerances off them, came back unpolished."""
    path = data_dir / "BIOMD0000000038.xml"
    model, ss = _suite_solve(path, "newton", linear_solver)
    assert ss.converged
    assert ss.method_used == "newton"
    assert ss.root_stability == "stable"
    model, ss = _suite_solve(path, "integration", linear_solver)
    assert ss.converged
    assert _off_the_start(model, ss.concentrations, 1e-6, 1e-9) < 1e-6


@pytest.mark.parametrize("method", ["integration", "newton"])
def test_a_tol_below_the_rounding_of_f_is_met_at_the_root(tmp_path, method):
    """With tol = 1e-20 no state of CYCLE passes the residual test: its rates
    at the root are rounding, about 1e-17. The polished state is at the root
    to rounding, with its Newton step within tolerance, and is converged;
    before, the solve came back unconverged from a march to max_time."""
    sim = bngsim.Simulator(_model(tmp_path, CYCLE), method="ode")
    ss = sim.steady_state(method=method, tol=1e-20, max_time=1e4)
    assert ss.converged
    assert ss.newton_distance <= 1.0
    assert ss.continued_run_distance <= 1.0
    # The root, by the laws: A + C + D = 1.7, B + C + D = 2.9, and
    # kf·A·B = (kr + k3)·C, k3·C = k4·D.
    a, b, c, d = ss.concentrations
    assert a + c + d == pytest.approx(1.7, rel=1e-14)
    assert b + c + d == pytest.approx(2.9, rel=1e-14)
    assert 1.3 * a * b == pytest.approx((0.7 + 0.37) * c, rel=1e-12)
    assert 0.37 * c == pytest.approx(0.11 * d, rel=1e-12)


def test_the_residual_test_alone_is_not_met_at_rounding(tmp_path):
    """criterion="residual" is BNG2.pl's test and nothing else: below the
    rounding of f, it is not met."""
    sim = bngsim.Simulator(_model(tmp_path, CYCLE), method="ode")
    ss = sim.steady_state(tol=1e-20, max_time=1e4, criterion="residual")
    assert not ss.converged


@pytest.mark.parametrize("linear_solver", _LINEAR_SOLVERS)
@pytest.mark.parametrize("method", ["integration", "newton"])
def test_the_polish_keeps_the_totals_the_solve_started_with(data_dir, method, linear_solver):
    """Rantasalo2016 (MODEL1510230003, four laws, no fixed species) as the
    differential suite asks it. Interpreted with the dense LU, its march of
    1e6 ended 3.3 times its members' tolerances off one of the start's
    totals, and the solve was refused there. The polish is on the start's
    totals: the solve converges within its tolerance of them, and to
    rounding where the polish is kept."""
    model, ss = _suite_solve(data_dir / "MODEL1510230003.xml", method, linear_solver)
    assert ss.converged
    assert _off_the_start(model, ss.concentrations, 1e-6, 1e-9) <= 1.0
    if method == "integration":
        assert _off_the_start(model, ss.concentrations, 1e-6, 1e-9) < 1e-6


@pytest.mark.parametrize("text", [ALL_FIXED, PINNED], ids=["all-fixed", "pinned"])
def test_a_model_with_nothing_to_solve_for_is_judged_at_its_start(tmp_path, text):
    """With every species fixed or pinned by a law, the Newton system has no
    unknown, and the start is its root: a burst-free solve converges there, as
    the two-tier one does. The pinned model was refused burst-free before."""
    model = _model(tmp_path, text)
    sim = bngsim.Simulator(model, method="ode")
    ss = sim.steady_state(method="newton")
    assert ss.converged
    assert ss.method_used == "newton"
    (entry,) = sim.steady_state_batch(
        states=[np.asarray(model.get_state())], method="newton", newton_burst=False
    )
    assert entry.converged
    np.testing.assert_array_equal(entry.concentrations, np.asarray(model.get_state()))


@pytest.mark.parametrize("linear_solver", _LINEAR_SOLVERS)
@pytest.mark.parametrize("method", ["integration", "newton"])
def test_a_polish_does_not_put_the_state_on_a_saddle(data_dir, method, linear_solver):
    """BIOMD0000000457 (Firczuk2013, 166 species, 3 boundary species, 23 laws;
    the BioModels file with its annotations and notes removed). Its march can
    stop within a step of a saddle with an eigenvalue of 2.1e5, which a run
    taken on from the saddle itself does not leave. Polished onto it once the
    fixed species were out of the polish's unknowns, the solve came back
    converged there, 1,800 tolerances from where the dynamics come to rest
    (interpreted, KLU, integration; and dense, "newton", at the saddle its own
    ladder had turned down). A state reported converged is not one the
    certificate calls unstable."""
    model, ss = _suite_solve(data_dir / "BIOMD0000000457.xml", method, linear_solver)
    if not ss.converged:
        return
    moves = ~np.asarray(model._core.species_is_fixed, dtype=bool)
    jacobian = np.asarray(model.jacobian(np.asarray(ss.concentrations)))[np.ix_(moves, moves)]
    spectrum = np.linalg.eigvals(jacobian)
    # The certificate's own test: a real part above 1e-6 of the spectral radius.
    assert spectrum.real.max() <= 1e-6 * np.abs(spectrum).max()
