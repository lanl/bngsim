"""Issue #2167: KLU for a model whose LU factor is small, at any size.

The size and density rule (bngsim/sparse_jacobian.hpp) sent every model under 50
species, and every one whose Jacobian is 10% dense or more, to the dense LU. What
KLU costs is the fill of its factor, though, and on the benchmark models whose
factor KLU estimates at no more than a quarter of n² it factors faster: 0.42x to
0.87x of the dense time with a compiled right-hand side. So such a model goes to
KLU now, when the analytical Jacobian is in use, unless the LU-fill test sends it
to the BLAS dense factor. Rukhlenko 2022 TrkA (82 species, density 0.153, fill
0.28, 1.37x slower on KLU) sets the bound at 0.25, and Barua 2007 SHP2 (149
species, density 0.072, fill 0.26) stays on KLU by the density test.

The rule is tested on its inputs through ``_route_to_sparse_linear_solver`` (the
rule's three readings of a pattern, set on either side of each threshold), and
on vendored models through the time course, the steady-state march and the
codegen emitter, which must all route alike.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import sys
from pathlib import Path

import bngsim
import bngsim._bngsim_core as core
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _codegen_backend import selected_codegen_backend  # noqa: E402

requires_klu = pytest.mark.skipif(not bngsim.HAS_KLU, reason="KLU not compiled")

_NETS_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "models" / "net" / "ode"
# 22 species, Jacobian 13.4% dense (the size test alone says dense), LU fill 0.21.
_MOVES = "nfkb.net"
# 8 species, Jacobian 18.8% dense, LU fill 0.28: over the bound, stays dense.
_STAYS = "monoBE_plusInh.net"

# LinearSolverKind codes — mirror include/bngsim/result.hpp.
LS_DENSE, LS_KLU = 0, 1

_CC = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
needs_cc = pytest.mark.skipif(_CC is None, reason="no C compiler on PATH")


@pytest.fixture(autouse=True)
def _default_routing(monkeypatch):
    for var in ("BNGSIM_SPARSE_LU_FILL_MAX", "BNGSIM_LAPACK_DENSE", "BNGSIM_NO_WARM_CVODE"):
        monkeypatch.delenv(var, raising=False)


def _route(n, nnz, density, lu_fill, jacobian="auto", **kw) -> bool:
    return core._route_to_sparse_linear_solver(
        n, nnz, density, jacobian=jacobian, lu_fill=lu_fill, **kw
    )


# The issue's cases: (n, nnz, density, fill estimate) of a corpus model.
YURASZECK_2010 = (45, 230, 0.114, 0.19)  # moves to KLU
TRKA_2022 = (82, 1031, 0.153, 0.28)  # over the bound: dense
BARUA_2007 = (149, 1609, 0.072, 0.26)  # KLU by the density test
TINY = (7, 20, 0.408, 0.63)  # dense


def test_a_build_without_klu_routes_nothing_to_it():
    """The rule's clauses all lead to KLU, so without it every pattern is dense."""
    assert _route(*YURASZECK_2010) is bngsim.HAS_KLU
    assert _route(*BARUA_2007) is bngsim.HAS_KLU
    assert not _route(*TINY)


@requires_klu
class TestTheRule:
    def test_a_small_factor_goes_to_klu(self):
        assert _route(*YURASZECK_2010)

    def test_a_factor_over_the_bound_stays_dense(self):
        assert not _route(*TRKA_2022)

    def test_the_density_test_still_sends_its_models_to_klu(self):
        assert _route(*BARUA_2007)

    def test_a_tiny_model_stays_dense(self):
        assert not _route(*TINY)

    def test_the_bound_is_a_quarter_of_n_squared(self):
        n, nnz, density, _ = YURASZECK_2010
        assert _route(n, nnz, density, 0.25)
        assert not _route(n, nnz, density, 0.2501)

    def test_no_estimate_stays_dense(self):
        n, nnz, density, _ = YURASZECK_2010
        assert not _route(n, nnz, density, -1.0)

    def test_an_empty_jacobian_stays_dense(self):
        assert not _route(45, 0, 0.0, 1.0 / 45)

    @pytest.mark.parametrize("jacobian", ["fd", "jax"])
    def test_only_with_the_analytical_jacobian(self, jacobian):
        assert not _route(*YURASZECK_2010, jacobian=jacobian)

    def test_analytical_is_the_same_as_auto(self):
        assert _route(*YURASZECK_2010, jacobian="analytical")

    def test_the_force_flags_are_unchanged(self):
        assert not _route(*YURASZECK_2010, force_dense=True)
        assert _route(*TINY, force_sparse=True)
        assert not _route(*BARUA_2007, force_dense=True)

    def test_the_blas_dense_window_keeps_its_models(self):
        """From 256 to 5,000 species, on a build with a BLAS dense factor, a fill
        of 10% or more is faster on that factor (the LU-fill test), so this does
        not move such a model to KLU. Without one, it does."""
        dense_jacobian_small_factor = (300, 13500, 0.15, 0.2)
        assert _route(*dense_jacobian_small_factor) is (not bngsim.HAS_LAPACK_DENSE)

    @pytest.mark.parametrize(
        ("value", "moves", "trka"),
        [
            ("0", False, False),  # off: the route before #2167
            ("0.3", True, True),
            ("0.1", False, False),
            ("1", True, True),
            (" 0 ", False, False),  # blanks around the number are allowed
            ("abc", True, False),  # not a number: the default
            ("2", True, False),  # out of range: the default
            ("", True, False),
        ],
    )
    def test_the_bound_can_be_set_for_the_process(self, monkeypatch, value, moves, trka):
        monkeypatch.setenv("BNGSIM_SPARSE_LU_FILL_MAX", value)
        assert _route(*YURASZECK_2010) is moves
        assert _route(*TRKA_2022) is trka
        # The density test does not read it.
        assert _route(*BARUA_2007)


def _model(name: str) -> bngsim.Model:
    path = _NETS_DIR / name
    if not _NETS_DIR.is_dir():
        pytest.skip(f"benchmark net corpus not available: {_NETS_DIR}")
    assert path.is_file(), f"vendored net missing from tracked corpus: {path}"
    return bngsim.Model.from_net(str(path))


def _run(sim: bngsim.Simulator):
    return sim.run(t_span=(0, 50), n_points=26, rtol=1e-8, atol=1e-10)


def _assert_same(a, b) -> None:
    """KLU and a dense LU are two factorizations of one matrix, so the two runs
    take slightly different steps; compare on the state's own scale."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1e-300)
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6 * scale)


@requires_klu
class TestFixturesStraddleTheRule:
    def test_the_moving_model_is_dense_by_size_and_density_and_small_by_fill(self):
        sp = _model(_MOVES)._core.jacobian_sparsity
        assert not (sp["n"] >= 50 and sp["density"] < 0.10)
        assert 0.0 <= sp["lu_fill_estimate"] <= 0.25

    def test_the_staying_model_fills_past_the_bound(self):
        sp = _model(_STAYS)._core.jacobian_sparsity
        assert sp["n"] < 50
        assert sp["lu_fill_estimate"] > 0.25


@requires_klu
class TestRunRouting:
    @pytest.mark.parametrize("codegen", [False, None])
    def test_a_small_factor_runs_on_klu(self, codegen):
        r = _run(bngsim.Simulator(_model(_MOVES), method="ode", codegen=codegen))
        assert r.solver_stats["linear_solver"] == LS_KLU

    def test_a_factor_over_the_bound_runs_dense(self):
        r = _run(bngsim.Simulator(_model(_STAYS), method="ode"))
        assert r.solver_stats["linear_solver"] == LS_DENSE

    def test_the_route_changes_the_cost_not_the_answer(self):
        klu = _run(bngsim.Simulator(_model(_MOVES), method="ode", codegen=False))
        dense = _run(
            bngsim.Simulator(
                _model(_MOVES), method="ode", codegen=False, force_dense_linear_solver=True
            )
        )
        assert klu.solver_stats["linear_solver"] == LS_KLU
        assert dense.solver_stats["linear_solver"] == LS_DENSE
        _assert_same(klu.species, dense.species)

    def test_the_opt_outs_run_dense(self, monkeypatch):
        forced = _run(
            bngsim.Simulator(_model(_MOVES), method="ode", force_dense_linear_solver=True)
        )
        assert forced.solver_stats["linear_solver"] == LS_DENSE
        fd = _run(bngsim.Simulator(_model(_MOVES), method="ode", jacobian="fd"))
        assert fd.solver_stats["linear_solver"] == LS_DENSE
        monkeypatch.setenv("BNGSIM_SPARSE_LU_FILL_MAX", "0")
        off = _run(bngsim.Simulator(_model(_MOVES), method="ode"))
        assert off.solver_stats["linear_solver"] == LS_DENSE

    def test_a_warm_rerun_keeps_the_route(self):
        model = _model(_MOVES)
        sim = bngsim.Simulator(model, method="ode", codegen=False)
        first = _run(sim)
        model.reset()
        second = _run(sim)
        assert second.solver_stats["linear_solver"] == LS_KLU
        np.testing.assert_array_equal(first.species, second.species)

    def test_forward_sensitivities_on_klu_agree_with_dense(self):
        model = _model(_MOVES)
        params = ["k_a", "k_i"]  # IKK's activation and inactivation: both move the state
        klu = _run(bngsim.Simulator(model, method="ode", sensitivity_params=params))
        model_d = _model(_MOVES)
        dense = _run(
            bngsim.Simulator(
                model_d, method="ode", sensitivity_params=params, force_dense_linear_solver=True
            )
        )
        assert klu.solver_stats["linear_solver"] == LS_KLU
        assert dense.solver_stats["linear_solver"] == LS_DENSE
        assert np.all(np.abs(np.asarray(dense.sensitivities)).max(axis=(0, 1)) > 0)
        _assert_same(klu.sensitivities, dense.sensitivities)


@requires_klu
class TestSteadyStateRouting:
    """The march routes by the same rule, so it reports the same solver."""

    def _solve(self, name, **kwargs):
        sim = bngsim.Simulator(_model(name), method="ode", **kwargs)
        return sim.steady_state(method="integration", tol=1e-9, max_time=1e6)

    def test_the_march_takes_klu_and_the_same_root(self):
        auto = self._solve(_MOVES)
        dense = self._solve(_MOVES, force_dense_linear_solver=True)
        assert auto.converged and dense.converged
        assert auto.linear_solver == "klu"
        assert dense.linear_solver == "dense"
        _assert_same(auto.concentrations, dense.concentrations)

    def test_the_march_on_a_factor_over_the_bound_is_dense(self):
        assert self._solve(_STAYS).linear_solver == "dense"

    def test_the_march_reads_the_process_bound(self, monkeypatch):
        monkeypatch.setenv("BNGSIM_SPARSE_LU_FILL_MAX", "0")
        assert self._solve(_MOVES).linear_solver == "dense"


@requires_klu
class TestCodegenAgreesWithTheSolver:
    """The emitter builds one Jacobian layout per model from
    ``codegen_jacobian_plan()["routes_sparse"]``; a compiled dense Jacobian on a
    model the solver factors with KLU would never be called."""

    @pytest.mark.previous_engine("nfkb.net-True")
    @pytest.mark.parametrize(("name", "sparse"), [(_MOVES, True), (_STAYS, False)])
    def test_the_plan_reports_the_route(self, name, sparse):
        sim = bngsim.Simulator(_model(name), method="ode", codegen=False)
        assert sim.model._core.codegen_jacobian_plan()["routes_sparse"] is sparse

    @needs_cc
    def test_a_small_factor_compiles_a_sparse_jacobian(self):
        sim = bngsim.Simulator(_model(_MOVES), method="ode", codegen=True)
        assert sim.codegen_backend == selected_codegen_backend()
        if sim._codegen_c_source:
            src = sim._codegen_c_source
            assert "bngsim_codegen_jac_sparse(" in src
        else:
            lib = ctypes.CDLL(sim._codegen_so_path)
            assert hasattr(lib, "bngsim_codegen_jac_sparse")
            assert not hasattr(lib, "bngsim_codegen_jac")
        r = _run(sim)
        assert r.solver_stats["linear_solver"] == LS_KLU
        _assert_same(
            r.species, _run(bngsim.Simulator(_model(_MOVES), method="ode", codegen=False)).species
        )

    @needs_cc
    def test_the_process_bound_is_in_the_library_key(self, monkeypatch, tmp_path):
        """The route decides the library's Jacobian layout, and the plan the key
        is made from carries it, so turning the test off builds a dense layout
        rather than reusing the sparse one."""
        import bngsim._codegen as cg

        monkeypatch.setattr(cg, "CACHE_DIR", tmp_path / "cache")
        sparse = bngsim.Simulator(_model(_MOVES), method="ode", codegen=True)
        monkeypatch.setenv("BNGSIM_SPARSE_LU_FILL_MAX", "0")
        dense = bngsim.Simulator(_model(_MOVES), method="ode", codegen=True)
        if sparse._codegen_so_path:
            assert sparse._codegen_so_path != dense._codegen_so_path
            assert hasattr(ctypes.CDLL(dense._codegen_so_path), "bngsim_codegen_jac")
        r = _run(dense)
        assert r.solver_stats["linear_solver"] == LS_DENSE
