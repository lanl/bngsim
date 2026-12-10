"""Issue #2225: a Simulator keeps its compiled library loaded between
steady-state solves.

On the cc backend ``steady_state()`` loaded the model's ``.so`` at the start of
every call and closed it at the end (dlopen, relocation, munmap), where the
core simulator has kept its own loaded for ``run()`` since GH #77. On a
two-species model that was most of a warm solve. The Simulator now loads it once
for its steady-state solves and holds it as long as the Simulator lives, as
``run()`` does, and loads again when its library's path changes.

``_LoadedLibrary.loads()`` counts the libraries loaded this way, by the
Simulator or by a solve on its own; the counts are read as differences.
"""

from __future__ import annotations

import gc
import os
import shutil
import sys
import threading

import bngsim
import bngsim._codegen as cg
import bngsim._codegen_toolchain as tc
import bngsim._simulator as simmod
import numpy as np
import pytest
from bngsim import _bngsim_core as core
from bngsim._bngsim_core import ModelBuilder

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _codegen_backend import under_jit_no_cc_artifact  # noqa: E402


def _compiler_present() -> bool:
    try:
        return shutil.which(cg._find_c_compiler()[0]) is not None
    except Exception:
        return False


pytestmark = [
    pytest.mark.skipif(not _compiler_present(), reason="no C compiler available"),
    under_jit_no_cc_artifact,
]

# On Windows nothing is held (a loaded DLL cannot be deleted or replaced).
holds = pytest.mark.skipif(
    os.name == "nt", reason="POSIX-specific: on Windows a solve loads and closes its library"
)


@pytest.fixture
def cc(monkeypatch, tmp_path):
    """A fresh codegen cache and the cc backend."""
    monkeypatch.setattr(tc, "_verdicts", {})
    monkeypatch.setattr(tc, "_warned", set())
    monkeypatch.setattr(cg, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(simmod, "_AUTO_CODEGEN_FAILURES", {})
    monkeypatch.setattr(simmod, "_AUTO_CODEGEN_SKIP_LOGGED", set())
    monkeypatch.setattr(tc, "_is_macos", lambda: False)
    for var in ("BNGSIM_CODEGEN_JIT", "BNGSIM_NO_CODEGEN", "BNGSIM_CODEGEN_THRESHOLD"):
        monkeypatch.delenv(var, raising=False)
    return tmp_path


def _chain(n: int, kr: float = 0.1) -> bngsim.Model:
    """X1 <-> X2 <-> ... <-> Xn at kf and kr, from X1(0) = 100. Its steady state
    is geometric: X(i+1)/X(i) = kf/kr."""
    b = ModelBuilder()
    b.add_parameter("kf", 0.3, "", False)
    b.add_parameter("kr", kr, "", False)
    for i in range(n):
        b.add_species(f"X{i + 1}", 100.0 if i == 0 else 0.0, False, 1.0)
    for i in range(n - 1):
        b.add_reaction([i], [i + 1], "elementary", "kf", 1.0, True)
        b.add_reaction([i + 1], [i], "elementary", "kr", 1.0, True)
    return bngsim.Model(_core=b.build())


def _expected(n: int, kf: float = 0.3, kr: float = 0.1) -> np.ndarray:
    ratios = (kf / kr) ** np.arange(n)
    return 100.0 * ratios / ratios.sum()


def _solve(sim: bngsim.Simulator, model: bngsim.Model):
    model.reset()
    return sim.steady_state(method="newton", max_time=1e6, rtol=1e-10, atol=1e-12)


_LOADED = core._LoadedLibrary  # as built, before any test replaces it


def _loads() -> int:
    return _LOADED.loads()


def _releases() -> int:
    # Garbage first. A library an earlier test on this worker left in a
    # reference cycle goes at the next collection, and when that came inside
    # the span a test counts, it counted as one more release.
    gc.collect()
    return _LOADED.releases()


@holds
def test_repeated_solves_load_the_library_once(cc):
    model = _chain(3)
    sim = bngsim.Simulator(model, method="ode")
    assert sim.codegen_backend == "cc"
    before = _loads()
    results = [_solve(sim, model) for _ in range(5)]
    assert _loads() - before == 1
    assert sim._ss_codegen_library.path == sim._codegen_so_path
    for r in results:
        np.testing.assert_allclose(r.concentrations, _expected(3), rtol=1e-8)
        assert r.concentrations.tolist() == results[0].concentrations.tolist()


def test_a_kept_library_gives_what_the_interpreter_gives(cc):
    model = _chain(4)
    sim = bngsim.Simulator(model, method="ode")
    _solve(sim, model)
    kept = _solve(sim, model)
    plain_model = _chain(4)
    plain = _solve(bngsim.Simulator(plain_model, method="ode", codegen=False), plain_model)
    np.testing.assert_allclose(kept.concentrations, plain.concentrations, rtol=1e-9)


@holds
def test_a_parameter_set_between_solves_reaches_the_kept_library(cc):
    model = _chain(3)
    sim = bngsim.Simulator(model, method="ode")
    _solve(sim, model)
    before = _loads()
    model.set_param("kr", 0.6)
    moved = _solve(sim, model)
    assert _loads() == before
    np.testing.assert_allclose(moved.concentrations, _expected(3, kr=0.6), rtol=1e-8)


@holds
def test_each_simulator_holds_its_own_and_lets_go_with_it(cc):
    first, second = _chain(5), _chain(5)
    sim1 = bngsim.Simulator(first, method="ode")
    sim2 = bngsim.Simulator(second, method="ode")
    assert sim1._codegen_so_path == sim2._codegen_so_path
    before = _loads()
    for _ in range(3):
        _solve(sim1, first)
        _solve(sim2, second)
    assert _loads() - before == 2
    assert sim1._ss_codegen_library is not sim2._ss_codegen_library
    # Nothing else holds it: it goes with the Simulator, as run()'s library does.
    before = _releases()
    del sim1
    gc.collect()
    assert _releases() - before == 1


@holds
def test_a_new_path_is_loaded_and_the_old_library_let_go(cc, tmp_path):
    model = _chain(6)
    sim = bngsim.Simulator(model, method="ode")
    _solve(sim, model)
    copy = tmp_path / ("copy" + os.path.splitext(sim._codegen_so_path)[1])
    shutil.copy(sim._codegen_so_path, copy)
    sim._codegen_so_path = str(copy)
    before, released = _loads(), _releases()
    for _ in range(3):
        np.testing.assert_allclose(_solve(sim, model).concentrations, _expected(6), rtol=1e-8)
    assert _loads() - before == 1
    assert sim._ss_codegen_library.path == str(copy)
    assert _releases() - released == 1  # the old one, as soon as the new path is asked for


def test_the_solve_loads_its_own_when_handed_another_paths_library(cc, tmp_path, monkeypatch):
    """The core uses the library it is handed only when its path is the solve's."""
    model = _chain(7)
    sim = bngsim.Simulator(model, method="ode")
    other = tmp_path / ("other" + os.path.splitext(sim._codegen_so_path)[1])
    shutil.copy(sim._codegen_so_path, other)
    wrong = core._LoadedLibrary(str(other))
    monkeypatch.setattr(simmod.Simulator, "_steady_state_library", lambda self: wrong)
    before = _loads()
    for _ in range(3):
        np.testing.assert_allclose(_solve(sim, model).concentrations, _expected(7), rtol=1e-8)
    assert _loads() - before == 3


@holds
def test_a_library_that_does_not_load_still_raises_and_is_tried_once_a_call(
    cc, tmp_path, monkeypatch
):
    model = _chain(8)
    sim = bngsim.Simulator(model, method="ode")
    bad = tmp_path / "not_a_library.so"
    bad.write_bytes(b"not a shared object")
    sim._codegen_so_path = str(bad)
    tried = []
    real = core._LoadedLibrary
    monkeypatch.setattr(core, "_LoadedLibrary", lambda p: tried.append(p) or real(p))
    for _ in range(3):
        before = _loads()
        with pytest.raises(Exception, match="dlopen|LoadLibrary"):
            _solve(sim, model)
        assert _loads() == before
    assert tried == [str(bad)]  # by the Simulator once; the solve says why each time
    assert sim._ss_codegen_library == str(bad)


def test_on_windows_each_solve_loads_and_closes_its_own(cc, monkeypatch):
    """A loaded DLL cannot be deleted or replaced, so nothing is held there."""
    model = _chain(15)
    sim = bngsim.Simulator(model, method="ode")
    _solve(sim, model)  # held, wherever this runs but on Windows
    monkeypatch.setattr(simmod, "_holds_loaded_libraries", lambda: False)
    before, released = _loads(), _releases()
    for _ in range(3):
        np.testing.assert_allclose(_solve(sim, model).concentrations, _expected(15), rtol=1e-8)
    assert sim._ss_codegen_library is None
    assert _loads() - before == 3
    assert _releases() - released == 3 + (os.name != "nt")  # and the one it held
    states = np.tile(model.get_state(), (4, 1))
    before = _loads()
    sim.steady_state_batch(states=states, method="newton", max_time=1e6, n_workers=2)
    assert _loads() - before == 4
    assert sim._ss_codegen_library is None


def test_no_library_is_held_without_a_compiled_one(cc):
    model = _chain(9)
    sim = bngsim.Simulator(model, method="ode", codegen=False)
    before = _loads()
    _solve(sim, model)
    assert _loads() == before
    assert sim._ss_codegen_library is None


@holds
def test_a_batch_loads_once(cc):
    model = _chain(10)
    sim = bngsim.Simulator(model, method="ode")
    _solve(sim, model)
    before = _loads()
    states = np.tile(model.get_state(), (6, 1))
    states[:, 0] = np.linspace(50.0, 150.0, 6)
    out = sim.steady_state_batch(states=states, method="newton", max_time=1e6)
    assert _loads() == before
    for row, total in zip(out, states.sum(axis=1), strict=True):
        np.testing.assert_allclose(row.concentrations, _expected(10) * total / 100, rtol=1e-6)


@holds
def test_a_parallel_batch_loads_once(cc):
    model = _chain(12)
    sim = bngsim.Simulator(model, method="ode")
    states = np.tile(model.get_state(), (16, 1))
    states[:, 0] = np.linspace(50.0, 150.0, 16)
    for expected_loads in (1, 0):  # the first batch loads, the second finds it
        before = _loads()
        out = sim.steady_state_batch(states=states, method="newton", max_time=1e6, n_workers=8)
        assert _loads() - before == expected_loads
    for row, total in zip(out, states.sum(axis=1), strict=True):
        np.testing.assert_allclose(row.concentrations, _expected(12) * total / 100, rtol=1e-6)


def test_a_parallel_batch_asks_for_the_library_once(cc, monkeypatch):
    """Asked by each worker, the slot is read and written from several threads,
    which free-threaded Python does not serialise."""
    model = _chain(14)
    sim = bngsim.Simulator(model, method="ode")
    asked = []
    real = simmod.Simulator._steady_state_library
    monkeypatch.setattr(
        simmod.Simulator, "_steady_state_library", lambda self: asked.append(1) or real(self)
    )
    states = np.tile(model.get_state(), (8, 1))
    sim.steady_state_batch(states=states, method="newton", max_time=1e6, n_workers=4)
    assert len(asked) == 1


@holds
def test_a_new_artifact_lets_go_of_the_old_library(cc):
    model = _chain(13)
    sim = bngsim.Simulator(model, method="ode")
    _solve(sim, model)
    before = _releases()
    sim._codegen_artifact_changed()
    assert sim._ss_codegen_library is None
    assert _releases() - before == 1


@holds
def test_solves_on_many_threads_load_once_a_simulator(cc):
    models = [_chain(11) for _ in range(8)]
    sims = [bngsim.Simulator(m, method="ode") for m in models]
    assert len({s._codegen_so_path for s in sims}) == 1
    out: list = [None] * len(sims)
    errors: list = []

    def work(i):
        try:
            for _ in range(5):
                out[i] = _solve(sims[i], models[i]).concentrations.copy()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    before = _loads()
    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(sims))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert _loads() - before == len(sims)
    for got in out:
        np.testing.assert_allclose(got, _expected(11), rtol=1e-8)
