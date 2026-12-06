"""KLU orders the Newton matrix with AMD, and BNGSIM_KLU_ORDERING picks another (issue #2176).

``SUNLinSol_KLU`` leaves KLU on SUNDIALS' default ordering, COLAMD, and on
rule-derived networks COLAMD's factor of ``I - gamma*J`` holds several times the
entries of AMD's: a run of a 1,612-species network spent 92% of its time in
``klu_l_refactor`` and took 15 times as long as with AMD. bngsim now sets AMD on
every KLU solver it makes (``include/bngsim/klu_ordering.hpp``), and
``BNGSIM_KLU_ORDERING`` takes ``colamd`` or ``natural`` instead.

The ordering changes the factor, so the roundoff of every Newton solve, and so
the trajectory's last bits; it does not change the answer. These tests read it
that way: the default run is AMD's bit for bit, the COLAMD run is not and agrees
with it to the solver's tolerance, and the same for ``steady_state()``. Only a
KLU solver reads the variable, so a run on the dense LU does not see it, on any
build.
"""

from __future__ import annotations

from pathlib import Path

import bngsim
import numpy as np
import pytest

_NETS_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "models" / "net" / "ode"

# LinearSolverKind codes — mirror include/bngsim/result.hpp.
LS_DENSE, LS_KLU = 0, 1

# 149 species at 7.2% density, under the LU-fill rule's size window: KLU on every
# build, by the routing's own rule.
_MODEL = "SHP2_base_model.net"
# 356 species, the fill-heavy network of test_lu_fill_routing.py: on a build with
# a BLAS dense factor the routing sends it there, so it is held on KLU here.
_FILL_MODEL = "egfr_net.net"

requires_klu = pytest.mark.skipif(not bngsim.HAS_KLU, reason="KLU not compiled")


@pytest.fixture(autouse=True)
def _default_solver_env(monkeypatch):
    for var in ("BNGSIM_KLU_ORDERING", "BNGSIM_NO_WARM_CVODE"):
        monkeypatch.delenv(var, raising=False)


def _net(name: str) -> str:
    path = _NETS_DIR / name
    if not _NETS_DIR.is_dir():
        pytest.skip(f"benchmark net corpus not available: {_NETS_DIR}")
    assert path.is_file(), f"vendored net missing from tracked corpus: {path}"
    return str(path)


def _ordering(monkeypatch, ordering: str | None) -> None:
    if ordering is None:
        monkeypatch.delenv("BNGSIM_KLU_ORDERING", raising=False)
    else:
        monkeypatch.setenv("BNGSIM_KLU_ORDERING", ordering)


def _run(
    monkeypatch, ordering: str | None, name: str = _MODEL, *, linear_solver: int = LS_KLU
) -> np.ndarray:
    _ordering(monkeypatch, ordering)
    force = (
        {"force_sparse_linear_solver": True}
        if linear_solver == LS_KLU
        else {"force_dense_linear_solver": True}
    )
    sim = bngsim.Simulator(bngsim.Model.from_net(_net(name)), method="ode", **force)
    r = sim.run(t_span=(0, 100), n_points=21, rtol=1e-8, atol=1e-10)
    assert r.solver_stats["linear_solver"] == linear_solver
    return np.asarray(r.species, dtype=float)


def _steady(monkeypatch, ordering: str | None, method: str) -> np.ndarray:
    _ordering(monkeypatch, ordering)
    sim = bngsim.Simulator(bngsim.Model.from_net(_net(_MODEL)), method="ode")
    ss = sim.steady_state(method=method, tol=1e-9, max_time=1e6)
    assert ss.converged
    assert ss.linear_solver == "klu"
    return np.asarray(ss.concentrations, dtype=float)


def _assert_same_answer(a: np.ndarray, b: np.ndarray) -> None:
    """Two orderings are two factorizations of the same matrix: compare on the
    state's own scale, as test_lu_fill_routing.py compares KLU with a dense LU."""
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1e-300)
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7 * scale)


@requires_klu
class TestRun:
    @pytest.mark.parametrize("name", [_MODEL, _FILL_MODEL])
    def test_the_default_ordering_is_amd(self, monkeypatch, name):
        assert np.array_equal(_run(monkeypatch, None, name), _run(monkeypatch, "amd", name))

    @pytest.mark.parametrize("name", [_MODEL, _FILL_MODEL])
    def test_colamd_is_another_factor_of_the_same_answer(self, monkeypatch, name):
        amd = _run(monkeypatch, "amd", name)
        colamd = _run(monkeypatch, "colamd", name)
        # Not the same bits: the variable reached the solver.
        assert not np.array_equal(amd, colamd)
        _assert_same_answer(amd, colamd)

    def test_natural_order_gives_the_same_answer(self, monkeypatch):
        _assert_same_answer(_run(monkeypatch, "amd"), _run(monkeypatch, "natural"))

    def test_the_name_is_read_in_any_case(self, monkeypatch):
        assert np.array_equal(_run(monkeypatch, "COLAMD"), _run(monkeypatch, "colamd"))
        assert np.array_equal(_run(monkeypatch, "Amd"), _run(monkeypatch, None))

    def test_an_empty_value_is_the_default(self, monkeypatch):
        assert np.array_equal(_run(monkeypatch, ""), _run(monkeypatch, "amd"))

    def test_an_unknown_ordering_is_an_error(self, monkeypatch):
        with pytest.raises(ValueError, match="BNGSIM_KLU_ORDERING=metis"):
            _run(monkeypatch, "metis")


@requires_klu
class TestSteadyState:
    @pytest.mark.parametrize("method", ["integration", "newton"])
    def test_the_march_orders_with_amd_too(self, monkeypatch, method):
        default = _steady(monkeypatch, None, method)
        assert np.array_equal(default, _steady(monkeypatch, "amd", method))
        colamd = _steady(monkeypatch, "colamd", method)
        if method == "integration":
            # The march alone: its many steps leave the ordering's roundoff in
            # the root. Newton's polish can take both to the same bits.
            assert not np.array_equal(default, colamd)
        _assert_same_answer(default, colamd)

    def test_an_unknown_ordering_is_an_error(self, monkeypatch):
        with pytest.raises(ValueError, match="BNGSIM_KLU_ORDERING=metis"):
            _steady(monkeypatch, "metis", "integration")


def test_a_dense_run_does_not_read_it(monkeypatch):
    """The variable is read where a KLU solver is made, and nowhere else: a run
    on the dense LU takes even a value KLU would refuse, and is the same run."""
    unset = _run(monkeypatch, None, linear_solver=LS_DENSE)
    assert np.array_equal(_run(monkeypatch, "metis", linear_solver=LS_DENSE), unset)
