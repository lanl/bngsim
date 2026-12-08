"""Issue #2225: a steady-state solve keeps the model's compiled library loaded.

On the cc backend ``steady_state()`` opened the model's ``.so`` at the start of
every call and closed it at the end (dlopen, relocation, munmap), where
``run()`` has kept its library loaded since GH #77. On a two-species model that
was a third of the call. The core now keeps the libraries it last loaded for a
solve, keyed by the path and the file's size and last write time, and every
later solve of the same file uses the one already loaded.

``_loaded_library_cache_info()`` counts the loads and the lookups answered
without one; the counts are read as differences, since other tests in the
process load libraries too.
"""

from __future__ import annotations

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


@pytest.fixture
def cc(monkeypatch, tmp_path):
    """A fresh codegen cache, the cc backend, and no library kept from before."""
    monkeypatch.setattr(tc, "_verdicts", {})
    monkeypatch.setattr(tc, "_warned", set())
    monkeypatch.setattr(cg, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(simmod, "_AUTO_CODEGEN_FAILURES", {})
    monkeypatch.setattr(simmod, "_AUTO_CODEGEN_SKIP_LOGGED", set())
    monkeypatch.setattr(tc, "_is_macos", lambda: False)
    for var in ("BNGSIM_CODEGEN_JIT", "BNGSIM_NO_CODEGEN", "BNGSIM_CODEGEN_THRESHOLD"):
        monkeypatch.delenv(var, raising=False)
    core._loaded_library_cache_clear()
    yield tmp_path
    core._loaded_library_cache_clear()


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


def _info() -> dict:
    return dict(core._loaded_library_cache_info())


def _delta(before: dict) -> dict:
    after = _info()
    return {k: after[k] - before[k] for k in ("hits", "loads")}


def test_repeated_solves_load_the_library_once(cc):
    model = _chain(3)
    sim = bngsim.Simulator(model, method="ode")
    assert sim.codegen_backend == "cc"
    before = _info()
    results = [_solve(sim, model) for _ in range(5)]
    assert _delta(before) == {"hits": 4, "loads": 1}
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


def test_a_parameter_set_between_solves_reaches_the_kept_library(cc):
    model = _chain(3)
    sim = bngsim.Simulator(model, method="ode")
    _solve(sim, model)
    before = _info()
    model.set_param("kr", 0.6)
    moved = _solve(sim, model)
    assert _delta(before) == {"hits": 1, "loads": 0}
    np.testing.assert_allclose(moved.concentrations, _expected(3, kr=0.6), rtol=1e-8)


def test_two_simulators_of_one_model_share_the_library(cc):
    first, second = _chain(5), _chain(5)
    sim1 = bngsim.Simulator(first, method="ode")
    sim2 = bngsim.Simulator(second, method="ode")
    assert sim1._codegen_so_path == sim2._codegen_so_path
    before = _info()
    _solve(sim1, first)
    _solve(sim2, second)
    assert _delta(before) == {"hits": 1, "loads": 1}


def test_a_library_rewritten_in_place_is_loaded_again(cc):
    """The key holds the file's size and last write time, so a file rebuilt at
    the same path is not answered with the copy loaded before it."""
    model = _chain(6)
    sim = bngsim.Simulator(model, method="ode")
    path = sim._codegen_so_path
    _solve(sim, model)
    stat = os.stat(path)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    before = _info()
    again = _solve(sim, model)
    assert _delta(before) == {"hits": 0, "loads": 1}
    np.testing.assert_allclose(again.concentrations, _expected(6), rtol=1e-8)
    before = _info()
    _solve(sim, model)
    assert _delta(before) == {"hits": 1, "loads": 0}


def test_a_library_that_does_not_load_still_raises_and_is_not_kept(cc, tmp_path):
    model = _chain(7)
    sim = bngsim.Simulator(model, method="ode")
    bad = tmp_path / "not_a_library.so"
    bad.write_bytes(b"not a shared object")
    sim._codegen_so_path = str(bad)
    for _ in range(2):
        before = _info()
        with pytest.raises(Exception, match="dlopen|LoadLibrary"):
            _solve(sim, model)
        assert _delta(before) == {"hits": 0, "loads": 0}


def test_the_libraries_kept_are_bounded(cc):
    """Eight libraries stay loaded besides the ones in use; the ninth pushes out
    the one used longest ago, which is loaded again when next asked for."""
    sims = []
    for n in range(8, 17, 1):  # nine models, nine libraries
        model = _chain(n)
        sim = bngsim.Simulator(model, method="ode")
        sims.append((sim, model))
        _solve(sim, model)
    assert len({s._codegen_so_path for s, _ in sims}) == 9
    assert _info()["kept"] == 8
    before = _info()
    _solve(*sims[-1])  # the newest is kept
    assert _delta(before) == {"hits": 1, "loads": 0}
    before = _info()
    _solve(*sims[0])  # the oldest was let go
    assert _delta(before) == {"hits": 0, "loads": 1}
    assert _info()["kept"] == 8


def test_clear_lets_go_and_the_next_solve_loads_again(cc):
    model = _chain(17)
    sim = bngsim.Simulator(model, method="ode")
    _solve(sim, model)
    assert _info()["kept"] >= 1
    assert core._loaded_library_cache_clear() >= 1
    assert _info()["kept"] == 0
    before = _info()
    np.testing.assert_allclose(_solve(sim, model).concentrations, _expected(17), rtol=1e-8)
    assert _delta(before) == {"hits": 0, "loads": 1}


def test_solves_on_many_threads_share_one_load(cc):
    models = [_chain(18) for _ in range(8)]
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

    before = _info()
    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(sims))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert _delta(before) == {"hits": 39, "loads": 1}
    for got in out:
        np.testing.assert_allclose(got, _expected(18), rtol=1e-8)
