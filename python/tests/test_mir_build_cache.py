"""Issue #2190: one MIR build of a source serves every simulator in the process.

A ``cc`` build is cached on disk, so a later simulator of a model loads the
library the first one built. A MIR build was kept by the solver that made it
and no longer: each ``CvodeSimulator``, steady-state solve and SSA run compiled
its own, so ``run_batch``, ``parameter_scan`` and repeated ``steady_state()``
calls compiled the same source again for every row, point and call (on
nfkb.net, 40 batch rows took 1.9 s on MIR against 0.2 s on ``cc``). The core now
keeps compiled modules in one process-wide cache, keyed by the source and
shared by the ODE solver, the steady-state solver and the SSA propensity JIT.

``_mir_jit_cache_info()["compiles"]`` counts every MIR compile the process
starts, through the cache or not, which is what these tests count; on main each
of the counted calls below compiled once per row, point or run.
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import textwrap
import threading

import bngsim
import bngsim._codegen as cg
import bngsim._codegen_toolchain as tc
import bngsim._simulator as simmod
import numpy as np
import pytest
from bngsim import _bngsim_core as core
from bngsim._bngsim_core import ModelBuilder, SsaSimulator, TimeSpec
from bngsim._codegen import prepare_model_codegen_source

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_MIR", False),
    reason="bngsim built without the MIR backend (configure with -DBNGSIM_ENABLE_MIR=ON)",
)

T_SPAN = (0.0, 10.0)
N_POINTS = 11


def _chain(n: int) -> bngsim.Model:
    """X1 <-> X2 <-> ... <-> Xn at kf and kr, from X1(0) = 100.

    The generated source depends on the structure only, so each test takes a
    length no other test here uses, and so a source of its own."""
    b = ModelBuilder()
    b.add_parameter("kf", 0.3, "", False)
    b.add_parameter("kr", 0.1, "", False)
    for i in range(n):
        b.add_species(f"X{i + 1}", 100.0 if i == 0 else 0.0, False, 1.0)
    for i in range(n - 1):
        b.add_reaction([i], [i + 1], "elementary", "kf", 1.0, True)
        b.add_reaction([i + 1], [i], "elementary", "kr", 1.0, True)
    return bngsim.Model(_core=b.build())


def _compiles() -> int:
    return core._mir_jit_cache_info()["compiles"]


def _held() -> int:
    """Modules some live object holds. Another test's (a session fixture's) may
    be among them, so the tests below count theirs from where they start."""
    info = core._mir_jit_cache_info()
    return info["modules"] - info["unused"]


def _points(n: int) -> list[dict[str, float]]:
    return [{"kf": 0.3 * (1.0 + 0.05 * i)} for i in range(n)]


@pytest.fixture
def mir(monkeypatch):
    """The MIR JIT asked for, the cache at its default budget and empty of every
    module no live object holds."""
    monkeypatch.setenv("BNGSIM_CODEGEN_JIT", "mir")
    for var in (
        "BNGSIM_MIR_CACHE_MB",
        "BNGSIM_NO_CODEGEN",
        "BNGSIM_CODEGEN_THRESHOLD",
        "BNGSIM_SSA_NO_CODEGEN",
        "BNGSIM_SSA_PROP_CC",
        "BNGSIM_SSA_PROP_JIT",
    ):
        monkeypatch.delenv(var, raising=False)
    gc.collect()
    core._mir_jit_cache_clear()
    yield
    gc.collect()
    core._mir_jit_cache_clear()


@pytest.mark.parametrize("num_processors", [1, 4])
def test_a_batch_compiles_once(mir, num_processors):
    """Every row runs on a solver of its own. With 4 threads the rows' first
    compiles start together, and the others wait for the one."""
    sim = bngsim.Simulator(_chain(21 + num_processors), method="ode", codegen=True)
    before = _compiles()
    rows = sim.run_batch(T_SPAN, N_POINTS, params=_points(12), num_processors=num_processors)
    assert _compiles() - before == 1
    assert len(rows) == 12
    assert sim.codegen_backend == "mir"


def test_a_scan_compiles_once(mir):
    model = _chain(26)
    sim = bngsim.Simulator(model, method="ode", codegen=True)
    before = _compiles()
    sim.parameter_scan(
        "kf", [0.3 * (1.0 + 0.05 * i) for i in range(10)], t_span=T_SPAN, n_points=N_POINTS
    )
    assert _compiles() - before == 1


def test_steady_states_and_runs_share_one_compile(mir):
    """The steady-state solver and the ODE solver JIT the same source."""
    sim = bngsim.Simulator(_chain(27), method="ode", codegen=True)
    before = _compiles()
    for _ in range(4):
        sim.model.reset()
        ss = sim.steady_state()
        assert ss.converged
    sim.run(T_SPAN, N_POINTS, start="initial")
    sim.run(T_SPAN, N_POINTS, start="initial")
    assert _compiles() - before == 1


def test_a_new_simulator_of_a_model_compiles_nothing(mir):
    model = _chain(28)
    bngsim.Simulator(model, method="ode", codegen=True).run(T_SPAN, N_POINTS, start="initial")
    before = _compiles()
    for _ in range(3):
        bngsim.Simulator(model, method="ode", codegen=True).run(T_SPAN, N_POINTS, start="initial")
    assert _compiles() - before == 0


def test_ssa_propensities_compile_once(mir, monkeypatch):
    """The SSA propensity JIT (here asked for, and also the default where no C
    compiler builds) compiled for every run, and for every replicate thread."""
    model = _chain(29)
    engine = SsaSimulator(model._core)
    engine.set_codegen(True)
    times = TimeSpec()
    times.t_start, times.t_end, times.n_points = 0.0, 1.0, 3
    before = _compiles()
    for seed in range(4):
        assert engine.run(times, seed).ssa_diagnostics.propensity_backend == "mir"
    monkeypatch.setenv("BNGSIM_SSA_PROP_JIT", "1")
    sim = bngsim.Simulator(model, method="ssa")
    runs = sim.run_replicates(6, num_processors=3, t_span=(0.0, 1.0), n_points=3, seed=1)
    assert {r.ssa_diagnostics["propensity_backend"] for r in runs} == {"mir"}
    assert _compiles() - before == 1


@pytest.mark.parametrize("num_processors", [1, 4])
def test_shared_builds_give_the_same_numbers_as_own_ones(mir, monkeypatch, num_processors):
    """BNGSIM_MIR_CACHE_MB=0 turns the cache off, so each worker compiles its own
    module, which it keeps for its rows. The rows' numbers are the same to the bit."""
    model = _chain(31)
    shared = bngsim.Simulator(model, method="ode", codegen=True).run_batch(
        T_SPAN, N_POINTS, params=_points(8), num_processors=num_processors
    )
    monkeypatch.setenv("BNGSIM_MIR_CACHE_MB", "0")
    before = _compiles()
    own = bngsim.Simulator(model, method="ode", codegen=True).run_batch(
        T_SPAN, N_POINTS, params=_points(8), num_processors=num_processors
    )
    assert 1 <= _compiles() - before <= num_processors
    for a, b in zip(shared, own, strict=True):
        assert np.array_equal(a.species, b.species)
        assert np.array_equal(a.observables, b.observables)


def _unused_mb() -> float:
    return core._mir_jit_cache_info()["unused_bytes"] / 2**20


def test_the_cache_keeps_the_most_recently_used_unused_modules(mir, monkeypatch):
    """Unused modules are kept, newest first, while their heap fits the budget."""
    sources = [prepare_model_codegen_source(_chain(n)) for n in (32, 32, 33, 34)]
    sources[1] += "\n/* the same code as the first, another source */\n"
    held = _held()
    core._mir_jit_cached(sources[0])
    one = _unused_mb()
    assert one > 0.0
    monkeypatch.setenv("BNGSIM_MIR_CACHE_MB", repr(2.5 * one))
    before = _compiles()
    for src in sources[1:]:
        core._mir_jit_cached(src)
    info = core._mir_jit_cache_info()
    assert info["unused"] == 2 and _held() == held
    assert info["unused_bytes"] <= info["budget_bytes"]
    assert _compiles() - before == 3
    hits = info["hits"]
    core._mir_jit_cached(sources[3])  # kept
    core._mir_jit_cached(sources[2])  # kept
    assert _compiles() - before == 3
    assert core._mir_jit_cache_info()["hits"] - hits == 2
    core._mir_jit_cached(sources[0])  # freed when the third came
    assert _compiles() - before == 4
    assert core._mir_jit_cache_info()["unused"] == 2


def test_the_newest_unused_module_is_kept_whatever_its_size(mir, monkeypatch):
    """So that a model bigger than the budget, run again after its simulator is
    gone, still compiles once."""
    monkeypatch.setenv("BNGSIM_MIR_CACHE_MB", "0.000001")
    sim = bngsim.Simulator(_chain(30), method="ode", codegen=True)
    before = _compiles()
    sim.run_batch(T_SPAN, N_POINTS, params=_points(5))
    assert _compiles() - before == 1
    model = sim._model
    del sim
    gc.collect()
    info = core._mir_jit_cache_info()
    assert info["unused"] == 1 and info["unused_bytes"] > info["budget_bytes"]
    bngsim.Simulator(model, method="ode", codegen=True).run(T_SPAN, N_POINTS, start="initial")
    assert _compiles() - before == 1


def test_a_module_in_use_stays_and_stays_shared(mir, monkeypatch):
    """Only modules no simulator holds count against the budget, or are freed."""
    monkeypatch.setenv("BNGSIM_MIR_CACHE_MB", "0.000001")
    model = _chain(36)
    held = _held()
    holder = bngsim.Simulator(model, method="ode", codegen=True)
    first = holder.run(T_SPAN, N_POINTS, start="initial")
    for n in (37, 38):
        core._mir_jit_cached(prepare_model_codegen_source(_chain(n)))
    assert (_held() - held, core._mir_jit_cache_info()["unused"]) == (1, 1)  # it, the newest
    assert core._mir_jit_cache_clear() == 1
    before = _compiles()
    again = bngsim.Simulator(model, method="ode", codegen=True).run(
        T_SPAN, N_POINTS, start="initial"
    )
    assert _compiles() - before == 0
    assert np.array_equal(first.species, again.species)
    np.testing.assert_array_equal(
        holder.run(T_SPAN, N_POINTS, start="initial").species, first.species
    )
    del holder
    gc.collect()
    assert (_held(), core._mir_jit_cache_info()["unused"]) == (held, 1)


def test_a_budget_of_zero_turns_the_cache_off(mir, monkeypatch):
    monkeypatch.setenv("BNGSIM_MIR_CACHE_MB", "0")
    model = _chain(39)
    sims = [bngsim.Simulator(model, method="ode", codegen=True) for _ in range(3)]
    before, modules = _compiles(), core._mir_jit_cache_info()["modules"]
    for sim in sims:
        sim.run(T_SPAN, N_POINTS, start="initial")
    assert _compiles() - before == 3
    assert core._mir_jit_cache_info()["modules"] == modules
    assert core._mir_jit_cache_info()["budget_bytes"] == 0


@pytest.mark.parametrize(
    ("raw", "mb"),
    [("", 256.0), ("  3 ", 3.0), ("0.5", 0.5), ("1e3", 1000.0), ("lots", 256.0), ("-1", 256.0)],
)
def test_the_budget_is_read_from_the_environment(mir, monkeypatch, raw, mb):
    monkeypatch.setenv("BNGSIM_MIR_CACHE_MB", raw)
    assert core._mir_jit_cache_info()["budget_bytes"] == int(mb * 2**20)


def test_a_compile_that_runs_out_frees_the_unused_modules_and_tries_again(mir):
    """Issue #1215's cap on the address space counts every module the cache
    keeps, so a compile that runs out frees those no simulator holds and is
    tried once more. Failing an allocation early in the first try stands in
    for running out: the second try counts on past it."""
    unused = prepare_model_codegen_source(_chain(41))
    wanted = prepare_model_codegen_source(_chain(42))
    core._mir_jit_cached(unused)
    before = _compiles()
    core._mir_jit_cached(wanted, fail_allocation=50)
    assert _compiles() - before == 2
    assert core._mir_jit_cache_info()["unused"] == 1
    core._mir_jit_cached(wanted)
    core._mir_jit_cached(unused)
    assert _compiles() - before == 3  # the unused one was freed


def test_a_compile_that_runs_out_with_nothing_to_free_raises(mir):
    source = prepare_model_codegen_source(_chain(43))
    before = _compiles()
    with pytest.raises(RuntimeError, match=r"ran out of memory or address space"):
        core._mir_jit_cached(source, fail_allocation=50)
    assert _compiles() - before == 1
    assert core._mir_jit_cache_info()["unused"] == 0
    core._mir_jit_cached(source)  # a failure is not kept
    assert _compiles() - before == 2


def test_a_compile_that_fails_fails_every_waiter_at_once(mir):
    """A source MIR refuses is refused for the threads waiting on its compile
    with that compile's error, not compiled again by each in turn. Here 8
    threads start on one source with a syntax error at its end; on the first
    version of the cache they compiled it one after another, 8 times."""
    bad = prepare_model_codegen_source(_chain(400)) + "\nint bngsim_broken = ;\n"
    start = threading.Barrier(8)
    errors: list[str] = []

    def one() -> None:
        start.wait()
        try:
            core._mir_jit_cached(bad)
        except RuntimeError as e:
            errors.append(str(e))

    before = _compiles()
    threads = [threading.Thread(target=one) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(errors) == 8 and len(set(errors)) == 1, errors[:2]
    assert "c2mir failed" in errors[0]
    # The 8 start together and the compile takes a while, so all of them wait
    # on the first; one that a loaded machine starts after it failed compiles
    # again.
    assert _compiles() - before <= 2
    assert core._mir_jit_cache_info()["unused"] == 0


def test_the_newest_unused_build_goes_before_another_compiles(mir, monkeypatch):
    """The newest build no solver holds is kept past the budget for the next
    user of its own source, not through another source's compile, which would
    have both in memory at once."""
    monkeypatch.setenv("BNGSIM_MIR_CACHE_MB", "0.000001")
    core._mir_jit_cached(prepare_model_codegen_source(_chain(49)))
    assert core._mir_jit_cache_info()["unused"] == 1
    sim = bngsim.Simulator(_chain(50), method="ode", codegen=True)
    sim.run(T_SPAN, N_POINTS, start="initial")
    assert core._mir_jit_cache_info()["unused"] == 0
    del sim
    gc.collect()
    assert core._mir_jit_cache_info()["unused"] == 1


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="POSIX-specific: reads Linux's /proc/self/status"
)
def test_a_kept_build_counts_the_address_space_of_its_code(mir):
    """A build holds MIR's reservation for its code (32 MB by default) besides
    its heap, and a cap on the address space counts both, so the budget does."""

    def vsize() -> int:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmSize:"):
                    return int(line.split()[1]) * 1024
        raise AssertionError("no VmSize")

    source = prepare_model_codegen_source(_chain(51))
    counted, size = core._mir_jit_cache_info()["unused_bytes"], vsize()
    core._mir_jit_cached(source)
    grew = vsize() - size
    counted = core._mir_jit_cache_info()["unused_bytes"] - counted
    assert counted >= 0.8 * grew, (counted, grew)


def test_many_threads_on_a_few_sources(mir, monkeypatch):
    """Lookups, compiles, waits, releases and evictions racing: each call
    releases what it found at once, and the cache keeps one unused module."""
    monkeypatch.setenv("BNGSIM_MIR_CACHE_MB", "0.000001")
    sources = [prepare_model_codegen_source(_chain(n)) for n in (44, 45, 46)]
    held = _held()
    errors: list[BaseException] = []

    def work(k: int) -> None:
        try:
            for i in range(25):
                core._mir_jit_cached(sources[(k + i) % len(sources)])
                if i % 7 == k % 7:
                    core._mir_jit_cache_clear()
        except BaseException as e:  # noqa: BLE001 -- reported below
            errors.append(e)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert core._mir_jit_cache_info()["unused"] <= 1 and _held() == held


_FORK_PROBE = textwrap.dedent(
    """
    import os, signal, sys, threading, warnings
    import numpy as np
    import bngsim
    from bngsim import _bngsim_core as core
    from bngsim._bngsim_core import ModelBuilder
    from bngsim._codegen import prepare_model_codegen_source

    warnings.simplefilter("ignore", DeprecationWarning)  # fork() with threads running

    def chain(n):
        b = ModelBuilder()
        b.add_parameter("kf", 0.3, "", False)
        b.add_parameter("kr", 0.1, "", False)
        for i in range(n):
            b.add_species(f"X{i + 1}", 100.0 if i == 0 else 0.0, False, 1.0)
        for i in range(n - 1):
            b.add_reaction([i], [i + 1], "elementary", "kf", 1.0, True)
            b.add_reaction([i + 1], [i], "elementary", "kr", 1.0, True)
        return bngsim.Model(_core=b.build())

    def compiles():
        return core._mir_jit_cache_info()["compiles"]

    model = chain(47)
    held = bngsim.Simulator(model, method="ode", codegen=True)
    want = held.run((0.0, 10.0), 11, start="initial").species
    other = prepare_model_codegen_source(chain(160))
    stop = threading.Event()

    def churn():
        # Another thread compiling, or waiting, while the process forks.
        while not stop.is_set():
            core._mir_jit_cache_clear()
            core._mir_jit_cached(other)

    threads = [threading.Thread(target=churn) for _ in range(2)]
    for t in threads:
        t.start()
    children = []
    for _ in range(12):
        pid = os.fork()
        if pid == 0:
            signal.alarm(60)  # a child that waits forever ends, and fails
            code = 9
            try:
                c0 = compiles()
                sim = bngsim.Simulator(model, method="ode", codegen=True)
                got = sim.run((0.0, 10.0), 11, start="initial")
                core._mir_jit_cached(other)  # a compile the parent may have had under way
                same = np.array_equal(got.species, want)
                code = 3 if compiles() - c0 > 1 else 0 if same else 4
            finally:
                os._exit(code)
        children.append(pid)
    stop.set()
    for t in threads:
        t.join()
    print([os.waitpid(pid, 0)[1] for pid in children])
    """
)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX-specific: needs fork()")
def test_a_forked_child_keeps_the_modules_and_forgets_compiles_under_way(tmp_path):
    """A child of a process whose threads were compiling: the compiled module
    it inherited serves it, and a compile that was under way in the parent,
    which no thread of the child will finish, is the child's own to make.
    Before the child dropped those, it waited for them forever (here, until
    its alarm ended it)."""
    env = {k: v for k, v in os.environ.items() if k != "BNGSIM_MIR_CACHE_MB"}
    env["BNGSIM_CODEGEN_JIT"] = "mir"
    done = subprocess.run(
        [sys.executable, "-c", _FORK_PROBE],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == str([0] * 12), done.stdout


_NEIGHBOR_FORK_PROBE = textwrap.dedent(
    """
    import os, signal, sys, threading, time, warnings
    from bngsim import _bngsim_core as core

    warnings.simplefilter("ignore", DeprecationWarning)  # fork() with a thread running
    source = "double probe(double x) { return 2.0 * x; }"
    core._mir_jit_compile(source)
    # They read until the probe ends, past the last fork however slow the forks.
    for _ in range(2):
        threading.Thread(target=getattr(core, sys.argv[1]), args=(600.0,), daemon=True).start()
    time.sleep(0.1)  # in their loops, without Python's lock
    children = []
    for _ in range(32):
        pid = os.fork()
        if pid == 0:
            signal.alarm(20)  # a child that waits forever ends, and fails
            code = 9
            try:
                core._mir_jit_compile(source)
                code = 0
            finally:
                os._exit(code)
        children.append(pid)
    print([os.waitpid(pid, 0)[1] for pid in children])
    sys.stdout.flush()
    os._exit(0)  # the readers are still reading
    """
)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX-specific: needs fork()")
@pytest.mark.parametrize("reader", ["_read_local_time", "_read_numbers"])
def test_a_child_forked_while_a_thread_reads_compiles(reader):
    """A child forked while another thread of its parent read the local time,
    or read a number in bngsim's "C" locale, compiles. On macOS that thread
    held a lock the child never gets back: the time zone's, which c2mir took
    in every compile (for __DATE__ and __TIME__), so the child waited for it
    forever (here, until its alarm ended it); or the locale's, which c2mir
    takes for each number it reads, so the child's first number ended it
    (SIGILL). A thread starting a compile reads both, which is how the test
    above hung now and then (issue #2319)."""
    done = subprocess.run(
        [sys.executable, "-c", _NEIGHBOR_FORK_PROBE, reader],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == str([0] * 32), done.stdout


# ── The default route without a C compiler (issue #2167) ─────────────────────


@pytest.fixture
def no_compiler(monkeypatch, tmp_path, mir):
    """No compiler on PATH, a fresh codegen cache and no toolchain verdict: the
    route #2167 takes where no C toolchain builds."""
    monkeypatch.setattr(tc, "_verdicts", {})
    monkeypatch.setattr(tc, "_warned", set())
    monkeypatch.setattr(cg, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(simmod, "_AUTO_CODEGEN_FAILURES", {})
    monkeypatch.setattr(simmod, "_AUTO_CODEGEN_SKIP_LOGGED", set())
    monkeypatch.setattr(tc, "_is_macos", lambda: False)
    for var in ("BNGSIM_CODEGEN_JIT", "BNGSIM_CODEGEN_STRICT", "CC", "SDKROOT"):
        monkeypatch.delenv(var, raising=False)
    empty = tmp_path / "empty_path"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-specific: an empty PATH as no compiler")
def test_without_a_compiler_the_check_compile_is_the_only_one(no_compiler):
    """The fallback compiles a fresh model's source once as a check, so that a
    build that fails runs interpreted. That compile now goes into the cache,
    and the runs after it, the batch's rows included, compile nothing."""
    before = _compiles()
    sim = bngsim.Simulator(_chain(48), method="ode")
    assert sim.codegen_backend == "mir"
    assert _compiles() - before == 1
    sim.run(T_SPAN, N_POINTS, start="initial")
    sim.model.reset()
    sim.run_batch(T_SPAN, N_POINTS, params=_points(6))
    sim.steady_state()
    assert _compiles() - before == 1


def test_the_public_calls_report_and_free_what_the_core_does(mir):
    """``bngsim.cache.mir_cache_info`` and ``clear_mir_cache`` over the core's
    count: a build a simulator holds is in use and stays; once the simulator is
    gone it is unused, and the clear frees it."""
    from bngsim.cache import clear_mir_cache, mir_cache_info

    start = mir_cache_info()
    sim = bngsim.Simulator(_chain(71), method="ode", codegen=True)
    sim.run(T_SPAN, N_POINTS, start="initial")
    held = mir_cache_info()
    assert (held.builds - start.builds, held.in_use - start.in_use) == (1, 1)
    assert held.compiles - start.compiles == 1
    assert held.budget_bytes == 256 * 2**20
    assert clear_mir_cache() == 0
    del sim
    gc.collect()
    freed = mir_cache_info()
    assert (freed.in_use, freed.unused) == (start.in_use, 1)
    assert freed.unused_bytes > 0
    assert clear_mir_cache() == 1
    assert mir_cache_info().to_dict() == {
        **freed.to_dict(),
        "builds": freed.builds - 1,
        "unused": 0,
        "unused_bytes": 0,
    }
