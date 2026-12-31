"""KLU orders the Newton matrix with AMD, and BNGSIM_KLU_ORDERING picks another (issue #2176).

``SUNLinSol_KLU`` leaves KLU on SUNDIALS' default ordering, COLAMD, and on
rule-derived networks COLAMD's factor of ``I - gamma*J`` holds several times the
entries of AMD's: a run of a 1,612-species network spent 92% of its time in
``klu_l_refactor`` and took 15 times as long as with AMD. bngsim now sets AMD on
every KLU solver it makes (``include/bngsim/klu_ordering.hpp``), and
``BNGSIM_KLU_ORDERING`` takes ``colamd`` or ``natural`` instead.

``Simulator(klu_ordering=...)`` picks it for one Simulator (issue #2306): a
timing that interleaves two orderings on one model in one process cannot set a
variable the whole process reads. The name given is used whatever the variable
says, and the ordering that ran is in the record's backend and in
``SteadyStateResult.klu_ordering`` by name, and in ``solver_stats`` by
SUNDIALS' code for it.

The ordering changes the factor, so the roundoff of every Newton solve, and so
the trajectory's last bits; it does not change the answer. These tests read it
that way: the default run is AMD's bit for bit, the COLAMD run is not and agrees
with it to the solver's tolerance, and the same for ``steady_state()``. Only a
KLU solver reads the variable, so a run on the dense LU does not see it, on any
build.
"""

from __future__ import annotations

import inspect
import warnings
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import _steady_form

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


# ─── Simulator(klu_ordering=...) (issue #2306) ──────────────────────────────


def _sim(ordering: str | None, name: str = _MODEL, **kwargs) -> bngsim.Simulator:
    kwargs.setdefault("force_sparse_linear_solver", True)
    return bngsim.Simulator(
        bngsim.Model.from_net(_net(name)), method="ode", klu_ordering=ordering, **kwargs
    )


def _species(sim: bngsim.Simulator) -> tuple[np.ndarray, str]:
    """A run's species and the ordering its solver says it factored in."""
    r = sim.run(t_span=(0, 100), n_points=21, rtol=1e-8, atol=1e-10)
    return np.asarray(r.species, dtype=float), _ran(r)


# SUNDIALS' codes, which solver_stats holds; -1 where the solver was not KLU.
_CODES = {"amd": 0, "colamd": 1, "natural": 2}


def _ran(result) -> str | None:
    """The ordering a result's record names, which its stats hold the code of."""
    name = result.record["backend"]["klu_ordering"]
    assert result.solver_stats["klu_ordering"] == _CODES.get(name, -1)
    return name


@requires_klu
class TestTheKeyword:
    @pytest.mark.parametrize("ordering", ["amd", "colamd", "natural"])
    def test_it_is_the_run_the_variable_gives(self, monkeypatch, ordering):
        by_variable = _run(monkeypatch, ordering)
        monkeypatch.delenv("BNGSIM_KLU_ORDERING")
        species, ran = _species(_sim(ordering))
        assert ran == ordering
        assert np.array_equal(species, by_variable)

    def test_none_leaves_it_to_the_variable(self, monkeypatch):
        amd, ran = _species(_sim(None))
        assert ran == "amd"
        monkeypatch.setenv("BNGSIM_KLU_ORDERING", "colamd")
        colamd, ran = _species(_sim(None))
        assert ran == "colamd"
        # Not the same bits: the variable was read.
        assert not np.array_equal(amd, colamd)

    def test_a_name_given_is_used_whatever_the_variable_says(self, monkeypatch):
        amd, _ = _species(_sim("amd"))
        colamd, _ = _species(_sim("colamd"))
        assert not np.array_equal(amd, colamd)
        monkeypatch.setenv("BNGSIM_KLU_ORDERING", "colamd")
        species, ran = _species(_sim("amd"))
        assert ran == "amd"
        assert np.array_equal(species, amd)
        # The variable is not read at all then, so a value it would refuse is
        # no error.
        monkeypatch.setenv("BNGSIM_KLU_ORDERING", "metis")
        species, ran = _species(_sim("colamd"))
        assert ran == "colamd"
        assert np.array_equal(species, colamd)

    def test_two_simulators_in_one_process_each_keep_their_own(self):
        """The sweep the keyword is for: both built first, then run in turn."""
        alone = {name: _species(_sim(name))[0] for name in ("amd", "colamd")}
        assert not np.array_equal(alone["amd"], alone["colamd"])
        sims = {name: _sim(name) for name in ("amd", "colamd")}
        for _ in range(2):
            for name, sim in sims.items():
                sim._model.reset()
                species, ran = _species(sim)
                assert ran == name
                assert np.array_equal(species, alone[name])

    def test_the_name_is_read_in_any_case(self):
        species, ran = _species(_sim("COLAMD"))
        assert ran == "colamd"
        assert np.array_equal(species, _species(_sim("colamd"))[0])

    @pytest.mark.parametrize("bad", ["metis", "", " amd", 0, b"amd", True])
    def test_any_other_value_is_refused_when_the_simulator_is_made(self, bad):
        with pytest.raises(ValueError, match="klu_ordering=.*'amd', 'colamd' or 'natural'"):
            _sim(bad)

    def test_the_record_says_what_ran_and_what_was_asked(self, monkeypatch):
        asked = _sim("colamd").run(t_span=(0, 100), n_points=21).record["backend"]
        assert (asked["klu_ordering"], asked["klu_ordering_requested"]) == ("colamd", "colamd")
        monkeypatch.setenv("BNGSIM_KLU_ORDERING", "natural")
        left = _sim(None).run(t_span=(0, 100), n_points=21).record["backend"]
        assert (left["klu_ordering"], left["klu_ordering_requested"]) == ("natural", None)

    def test_a_rerun_factors_in_the_ordering_the_run_did(self, monkeypatch):
        """Also where the variable gave it and says otherwise by the rerun."""
        monkeypatch.setenv("BNGSIM_KLU_ORDERING", "colamd")
        first = _sim(None).run(t_span=(0, 100), n_points=21, rtol=1e-8, atol=1e-10)
        monkeypatch.delenv("BNGSIM_KLU_ORDERING")
        again = first.rerun()
        assert _ran(again) == "colamd"
        assert np.array_equal(np.asarray(again.species), np.asarray(first.species))
        amd = _species(_sim(None))[0]
        assert not np.array_equal(np.asarray(first.species), amd)

    def test_a_batch_row_factors_in_it(self):
        rows = {
            name: _sim(name).run_batch(
                t_span=(0, 100), n_points=21, params=[{}, {}], rtol=1e-8, atol=1e-10
            )
            for name in ("amd", "colamd")
        }
        for name, results in rows.items():
            assert [_ran(r) for r in results] == [name, name]
        assert not np.array_equal(
            np.asarray(rows["amd"][0].species), np.asarray(rows["colamd"][0].species)
        )
        assert np.array_equal(np.asarray(rows["colamd"][0].species), _species(_sim("colamd"))[0])

    def test_chunked_sensitivities_factor_in_it(self):
        """compute_all_sensitivities builds each chunk's options itself."""
        out = {}
        for name in ("amd", "colamd"):
            sim = _sim(name, force_sparse_linear_solver=False)
            params = list(sim._model.param_names)[:2]
            r = sim.compute_all_sensitivities(
                t_span=(0, 100), n_points=21, params=params, n_workers=1, rtol=1e-8, atol=1e-10
            )
            assert r.solver_stats["linear_solver"] == LS_KLU
            # A stitched result has no record; its stats are a chunk's.
            assert r.solver_stats["klu_ordering"] == _CODES[name]
            out[name] = np.asarray(r.species, dtype=float)
        assert not np.array_equal(out["amd"], out["colamd"])
        _assert_same_answer(out["amd"], out["colamd"])

    @pytest.mark.parametrize("method", ["integration", "newton"])
    def test_the_steady_state_march_factors_in_it(self, monkeypatch, method):
        by_variable = _steady(monkeypatch, "colamd", method)
        monkeypatch.delenv("BNGSIM_KLU_ORDERING")
        found = {}
        for name in ("amd", "colamd"):
            sim = _sim(name, force_sparse_linear_solver=False)
            ss = sim.steady_state(method=method, tol=1e-9, max_time=1e6)
            assert ss.converged
            assert (ss.linear_solver, ss.klu_ordering) == ("klu", name)
            assert _steady_form.steady_state(ss)["klu_ordering"] == name
            found[name] = np.asarray(ss.concentrations, dtype=float)
        assert np.array_equal(found["colamd"], by_variable)
        # The march alone leaves the ordering's roundoff in the root, and is the
        # case that fails where the keyword does not reach it; Newton's polish
        # can take both to the same bits, and shows the two calls agree.
        if method == "integration":
            assert not np.array_equal(found["amd"], found["colamd"])

    def test_a_batch_of_steady_states_factors_in_it(self):
        found = {}
        for name in ("amd", "colamd"):
            sim = _sim(name, force_sparse_linear_solver=False)
            (ss,) = sim.steady_state_batch([{}], tol=1e-9, max_time=1e6, n_workers=1)
            assert ss.converged
            assert (ss.linear_solver, ss.klu_ordering) == ("klu", name)
            found[name] = np.asarray(ss.concentrations, dtype=float)
        assert not np.array_equal(found["amd"], found["colamd"])
        _assert_same_answer(found["amd"], found["colamd"])

    @pytest.mark.parametrize("switches", ["held", "live"])
    def test_each_engine_factors_in_it(self, switches):
        out = {}
        for name in ("amd", "colamd"):
            species, ran = _species(_sim(name, switches=switches))
            assert ran == name
            out[name] = species
        assert not np.array_equal(out["amd"], out["colamd"])
        _assert_same_answer(out["amd"], out["colamd"])

    def test_a_run_on_a_kept_solver_reports_that_solvers_ordering(self, monkeypatch):
        """The variable is read when a solver is made. Changed after, with a run
        between that makes a solver of its own, the next run on the kept one is
        still AMD's and says so. The engine that reads each switch live is the
        one with a run that makes a solver of its own (BNGSIM_NO_WARM_CVODE)."""
        amd = _species(_sim("amd", switches="live"))[0]
        colamd = _species(_sim("colamd", switches="live"))[0]
        sim = _sim(None, switches="live")
        first, ran = _species(sim)
        assert ran == "amd" and np.array_equal(first, amd)
        monkeypatch.setenv("BNGSIM_KLU_ORDERING", "colamd")
        monkeypatch.setenv("BNGSIM_NO_WARM_CVODE", "1")
        sim._model.reset()
        cold, ran = _species(sim)
        assert ran == "colamd" and np.array_equal(cold, colamd)
        monkeypatch.delenv("BNGSIM_NO_WARM_CVODE")
        sim._model.reset()
        kept, ran = _species(sim)
        assert np.array_equal(kept, amd)
        assert ran == "amd"

    def test_the_default_engine_keeps_its_solver_and_reports_its_ordering(self, monkeypatch):
        """The default engine keeps one solver for every run of a Simulator, so
        the variable changed after the first run changes neither the factor nor
        what the next run reports."""
        amd = _species(_sim("amd"))[0]
        sim = _sim(None)
        first, ran = _species(sim)
        assert ran == "amd" and np.array_equal(first, amd)
        monkeypatch.setenv("BNGSIM_KLU_ORDERING", "colamd")
        sim._model.reset()
        kept, ran = _species(sim)
        assert ran == "amd" and np.array_equal(kept, amd)
        fresh, ran = _species(_sim(None))
        assert ran == "colamd" and not np.array_equal(fresh, amd)

    def test_a_solve_that_makes_no_march_is_not_failed_for_its_report(self, monkeypatch):
        """A burst-free Newton solve makes no KLU solver and never read the
        variable: a value a march would refuse does not fail it."""

        def solve():
            sim = _sim(None, force_sparse_linear_solver=False)
            (ss,) = sim.steady_state_batch(
                [{}], tol=1e-6, n_workers=1, method="newton", newton_burst=False, certify=False
            )
            return ss

        unset = solve()
        assert unset.converged and (unset.linear_solver, unset.klu_ordering) == ("klu", "amd")
        monkeypatch.setenv("BNGSIM_KLU_ORDERING", "metis")
        refused = solve()
        assert refused.converged and refused.klu_ordering == ""
        assert _steady_form.steady_state(refused)["klu_ordering"] is None
        assert np.array_equal(np.asarray(refused.concentrations), np.asarray(unset.concentrations))

    def test_a_rerun_in_the_same_ordering_has_nothing_to_say(self, monkeypatch):
        """The rerun's notice of other code compares the ordering too; a rerun
        that factors as the run did, against the variable, says nothing."""
        r = _sim("colamd").run(t_span=(0, 100), n_points=21, rtol=1e-8, atol=1e-10)
        monkeypatch.setenv("BNGSIM_KLU_ORDERING", "natural")
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="This rerun ran other code")
            again = r.rerun()
        assert _ran(again) == "colamd"
        assert not [n for n in again.notices if n["code"] == "rerun.different_backend"]

    @pytest.mark.parametrize("switches", ["held", "live"])
    def test_each_engines_steady_state_factors_in_it(self, switches):
        found = {}
        for name in ("amd", "colamd"):
            sim = _sim(name, force_sparse_linear_solver=False, switches=switches)
            ss = sim.steady_state(method="integration", tol=1e-9, max_time=1e6)
            assert ss.converged
            assert (ss.linear_solver, ss.klu_ordering) == ("klu", name)
            found[name] = np.asarray(ss.concentrations, dtype=float)
        assert not np.array_equal(found["amd"], found["colamd"])
        _assert_same_answer(found["amd"], found["colamd"])

    def test_a_held_march_across_a_switch_factors_in_it(self, tmp_path):
        """A model with a switch is marched by the held engine's own stepper,
        which copies the solve's options field by field."""
        n = 60
        blocks = {
            "parameters": ["kf 1.0", "kr 0.7", "ks 3.0", "kd 0.5", "thr 0.2", "kx 0.3"],
            "functions": ["sw() if(A60o>thr,ks,0)"],
            "species": [f"A{i}() {5.0 if i == 1 else 0.0}" for i in range(1, n + 1)] + ["X() 0"],
            "reactions": [
                *(row for i in range(1, n) for row in (f"{i} {i + 1} kf", f"{i + 1} {i} kr")),
                # Links off the chain, so the pattern is no band.
                *(
                    row
                    for i in range(1, n - 7, 5)
                    for row in (f"{i} {i + 7} kx", f"{i + 7} {i} kx")
                ),
                f"0 {n + 1} sw",
                f"{n + 1} 0 kd",
            ],
            "groups": [f"A{i}o {i}" for i in range(1, n + 1)] + [f"Xo {n + 1}"],
        }
        path = tmp_path / "switch.net"
        path.write_text(
            "".join(
                f"begin {name}\n"
                + "".join(f"    {i} {row}\n" for i, row in enumerate(rows, 1))
                + f"end {name}\n"
                for name, rows in blocks.items()
            )
        )
        found = {}
        for name in ("amd", "colamd"):
            sim = bngsim.Simulator(
                bngsim.Model.from_net(str(path)),
                method="ode",
                switches="held",
                force_sparse_linear_solver=True,
                klu_ordering=name,
            )
            ss = sim.steady_state(method="integration", tol=1e-9, max_time=1e6)
            assert ss.converged
            assert (ss.linear_solver, ss.klu_ordering) == ("klu", name)
            found[name] = np.asarray(ss.concentrations, dtype=float)
            assert found[name][-1] == pytest.approx(6.0, rel=1e-6)  # ks / kd, the switch on
        assert not np.array_equal(found["amd"], found["colamd"])
        _assert_same_answer(found["amd"], found["colamd"])

    def test_rows_stacked_keep_the_ordering_they_agree_on(self):
        """A code, not a count: two rows in COLAMD are not one in natural."""
        stacked = _sim("colamd").run_batch(
            t_span=(0, 10), n_points=3, params=[{}, {}], squeeze=True
        )
        assert stacked.solver_stats["klu_ordering"] == _CODES["colamd"]

    def test_a_kept_solver_is_not_reused_for_another_ordering(self):
        """The core keeps a run's solver, and its symbolic analysis, for the next
        run with the same options: the ordering is one of them."""
        from bngsim._bngsim_core import CvodeSimulator, SolverOptions, TimeSpec

        def trajectory(sim, model, ordering):
            model.reset()
            opts = SolverOptions()
            opts.rtol, opts.atol = 1e-8, 1e-10
            opts.force_sparse_linear_solver = True
            opts.klu_ordering = ordering
            ts = TimeSpec()
            ts.t_start, ts.t_end, ts.n_points = 0.0, 100.0, 21
            r = sim.run(ts, opts)
            return np.array(r.species_data), r.solver_stats.klu_ordering

        model = bngsim.Model.from_net(_net(_MODEL))._core
        fresh = {
            name: trajectory(CvodeSimulator(model), model, name) for name in ("amd", "colamd")
        }
        assert not np.array_equal(fresh["amd"][0], fresh["colamd"][0])
        sim = CvodeSimulator(model)
        for name in ("amd", "colamd", "colamd", "amd", ""):
            species, ran = trajectory(sim, model, name)
            assert ran == _CODES[name or "amd"]
            assert np.array_equal(species, fresh[name or "amd"][0])
        # And a dense run on the same simulator names none.
        model.reset()
        opts = SolverOptions()
        opts.force_dense_linear_solver = True
        opts.klu_ordering = "colamd"
        ts = TimeSpec()
        ts.t_start, ts.t_end, ts.n_points = 0.0, 100.0, 21
        stats = sim.run(ts, opts).solver_stats
        assert (stats.linear_solver, stats.klu_ordering) == (LS_DENSE, -1)


@requires_klu
def test_a_dense_run_does_not_read_the_keyword():
    dense = {"force_sparse_linear_solver": False, "force_dense_linear_solver": True}
    unset = _sim(None, **dense).run(t_span=(0, 100), n_points=21, rtol=1e-8, atol=1e-10)
    given = _sim("colamd", **dense).run(t_span=(0, 100), n_points=21, rtol=1e-8, atol=1e-10)
    assert given.solver_stats["linear_solver"] == LS_DENSE
    assert given.solver_stats["klu_ordering"] == -1
    backend = given.record["backend"]
    assert (backend["klu_ordering"], backend["klu_ordering_requested"]) == (None, "colamd")
    assert np.array_equal(np.asarray(given.species), np.asarray(unset.species))


def test_the_keyword_is_checked_on_a_build_without_klu_too():
    """A harness reads the signature and the capability to tell whether a build
    takes the variants; the name is checked wherever the keyword exists."""
    assert "klu_ordering" in inspect.signature(bngsim.Simulator).parameters
    assert bngsim.capabilities()["features"]["klu_ordering"] is bngsim.HAS_KLU
    with pytest.raises(ValueError, match="klu_ordering='metis'"):
        _sim("metis")
    sim = _sim("colamd", force_sparse_linear_solver=False, force_dense_linear_solver=True)
    assert sim.run(t_span=(0, 10), n_points=3).solver_stats["klu_ordering"] == -1


@pytest.mark.filterwarnings("ignore::bngsim.SsaRoundingWarning")
def test_another_method_takes_the_keyword_and_does_not_read_it():
    model = bngsim.Model.from_net(_net(_MODEL))
    r = bngsim.Simulator(model, method="ssa", klu_ordering="colamd").run(
        t_span=(0, 1), n_points=3, seed=1
    )
    assert r.record["backend"]["klu_ordering_requested"] is None
