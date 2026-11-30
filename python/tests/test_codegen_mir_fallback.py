"""Issue #1852: codegen falls back to the MIR JIT where no C toolchain can build.

Forward sensitivities compile generated C. A wheel install on a machine with no
C compiler (a container, a cluster compute node, stock Windows, a Mac without the
Command Line Tools) raised ``CodegenToolchainError`` (issue #1690), though every
wheel now carries the MIR JIT, which compiles the same C in-process. Now a build
tries ``cc`` first, since it makes faster code and a library already in the cache
needs no compiler, and goes to MIR where the toolchain cannot build: none there,
or one that builds nothing. ``BNGSIM_CODEGEN_JIT=mir`` still forces MIR, and
``BNGSIM_CODEGEN_JIT=cc`` asks for the compiler and nothing else.

The selection is tested on every build, with ``mir_fallback_available`` stood in
for where it needs MIR, since only the C source is built then. The runs, which
need MIR to compile that source, skip on a build without it; mir.yml runs them.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys

import bngsim
import bngsim._bngsim_core as core
import bngsim._codegen as cg
import bngsim._codegen_toolchain as tc
import bngsim._simulator as simmod
import numpy as np
import pytest
from bngsim._bngsim_core import ModelBuilder

needs_mir = pytest.mark.skipif(
    not bngsim.HAS_MIR, reason="runs MIR: skipped without the MIR backend"
)
posix_only = pytest.mark.skipif(os.name == "nt", reason="POSIX-specific: `false` as CC")


def _compiler_present() -> bool:
    try:
        return shutil.which(cg._find_c_compiler()[0]) is not None
    except Exception:
        return False


needs_cc = pytest.mark.skipif(not _compiler_present(), reason="no C compiler available")


@pytest.fixture
def clean(monkeypatch, tmp_path):
    """A fresh codegen cache, no toolchain verdicts, no failure memo, and no
    setting that picks a backend."""
    monkeypatch.setattr(tc, "_verdicts", {})
    monkeypatch.setattr(tc, "_warned", set())
    monkeypatch.setattr(cg, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(simmod, "_AUTO_CODEGEN_FAILURES", {})
    monkeypatch.setattr(simmod, "_AUTO_CODEGEN_SKIP_LOGGED", set())
    monkeypatch.setattr(tc, "_is_macos", lambda: False)
    for var in (
        "BNGSIM_CODEGEN_JIT",
        "BNGSIM_NO_CODEGEN",
        "BNGSIM_CODEGEN_THRESHOLD",
        "BNGSIM_CODEGEN_STRICT",
        "CC",
        "SDKROOT",
    ):
        monkeypatch.delenv(var, raising=False)
    return tmp_path


@pytest.fixture
def no_compiler(clean, monkeypatch):
    """No compiler on PATH: an empty directory is all of it."""
    empty = clean / "empty_path"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    return clean


def _decay() -> bngsim.Model:
    """A -> 0 at rate k from A(0) = 100: dA/dk = -t * 100 * exp(-k t)."""
    b = ModelBuilder()
    b.add_parameter("k", 0.1, "", False)
    b.add_species("A", 100.0, False, 1.0)
    b.add_reaction([0], [], "elementary", "k", 1.0, True)
    return bngsim.Model(_core=b.build())


def _sens_error(sim: bngsim.Simulator) -> float:
    res = sim.run(t_span=(0, 10), n_points=11, rtol=1e-10, atol=1e-10)
    t = np.asarray(res.time)
    got = np.asarray(res.sensitivities)[:, 0, 0]
    return float(np.max(np.abs(got - (-t * 100.0 * np.exp(-0.1 * t)))))


# ─── The setting ─────────────────────────────────────────────────────────────


def test_the_setting_reads_cc_as_the_compiler_and_nothing_else(clean, monkeypatch, caplog):
    monkeypatch.setattr(core, "HAS_MIR", True)
    assert cg._codegen_jit_backend() == ""
    assert cg.mir_fallback_available()
    monkeypatch.setenv("BNGSIM_CODEGEN_JIT", "cc")
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        assert cg._codegen_jit_backend() == ""
        assert not cg.mir_fallback_available()
    assert not caplog.records, "cc is a known setting, not one to warn about"
    monkeypatch.setenv("BNGSIM_CODEGEN_JIT", "mir")
    assert cg._codegen_jit_backend() == "mir"
    # An unknown value is read as unset, so the fallback stands.
    monkeypatch.setenv("BNGSIM_CODEGEN_JIT", "gcc")
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        assert cg._codegen_jit_backend() == ""
        assert cg.mir_fallback_available()
    assert any("Ignoring unknown BNGSIM_CODEGEN_JIT" in r.getMessage() for r in caplog.records)


def test_no_fallback_on_a_build_without_mir(clean, monkeypatch):
    monkeypatch.setattr(core, "HAS_MIR", False)
    assert not cg.mir_fallback_available()


# ─── Which backend builds ────────────────────────────────────────────────────


def test_no_compiler_builds_the_source_for_mir(no_compiler, monkeypatch):
    monkeypatch.setattr(cg, "mir_fallback_available", lambda: True)
    model = _decay()
    backend, artifact = cg.prepare_model_codegen_artifact(model, "")
    assert backend == "mir"
    assert isinstance(artifact, str) and "bngsim_codegen_rhs" in artifact


def test_no_compiler_generates_the_source_once(no_compiler, monkeypatch):
    """A compiler that is not there is found before the cc build generates its
    source, so the source the fallback builds is the only one generated: a large
    model's generation can take minutes."""
    monkeypatch.setattr(cg, "mir_fallback_available", lambda: True)
    generated: list[int] = []
    real_generate = cg.generate_combined_from_model

    def counting(model, **kwargs):
        generated.append(model.n_species)
        return real_generate(model, **kwargs)

    monkeypatch.setattr(cg, "generate_combined_from_model", counting)
    assert cg.prepare_model_codegen_artifact(_decay(), "")[0] == "mir"
    assert generated == [1]


def test_a_fallback_build_that_fails_is_remembered(no_compiler, monkeypatch):
    """An automatic build that fails is not tried again for the same model, as
    before; the failure is kept under the backend looked up, cc, though MIR was
    the one that failed."""
    monkeypatch.setattr(cg, "mir_fallback_available", lambda: True)
    monkeypatch.setenv("BNGSIM_CODEGEN_THRESHOLD", "1")
    calls: list[int] = []

    def fails(model, **kwargs):
        calls.append(1)
        raise ValueError("source generation failed")

    monkeypatch.setattr(cg, "generate_combined_from_model", fails)
    model = _decay()
    for _ in range(3):
        assert bngsim.Simulator(model, method="ode").codegen_backend == "exprtk"
    assert calls == [1]


def test_no_compiler_and_no_fallback_fails_as_before(no_compiler, monkeypatch):
    monkeypatch.setattr(cg, "mir_fallback_available", lambda: False)
    backend, artifact = cg.prepare_model_codegen_artifact(_decay(), "")
    assert (backend, artifact) == ("", None)
    assert isinstance(cg.last_codegen_error(), bngsim.CodegenToolchainError)


def test_a_model_that_fails_to_build_does_not_go_to_mir(clean, monkeypatch):
    """Only the toolchain's failure falls back: a model's own failed build (a
    timeout, a frame too large) says nothing about MIR doing better, and is
    reported as it was."""
    monkeypatch.setattr(cg, "mir_fallback_available", lambda: True)

    def fails(c_source, model_hash):
        raise bngsim.CodegenBuildError("this model's build failed")

    monkeypatch.setattr(cg, "compile_rhs", fails)
    backend, artifact = cg.prepare_model_codegen_artifact(_decay(), "")
    assert (backend, artifact) == ("", None)
    assert isinstance(cg.last_codegen_error(), bngsim.CodegenBuildError)


@needs_cc
def test_a_cached_library_is_used_with_no_compiler(clean, monkeypatch):
    """A library a compiler built earlier (a cluster's login node, for its
    compute nodes) is still used where there is no compiler, not rebuilt for
    MIR: it is faster code, and costs no build."""
    monkeypatch.setattr(cg, "mir_fallback_available", lambda: True)
    backend, built = cg.prepare_model_codegen_artifact(_decay(), "")
    assert backend == "" and built is not None
    empty = clean / "empty_path"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    assert cg.prepare_model_codegen_artifact(_decay(), "") == ("", built)


def test_describe_says_mir_builds_where_no_compiler_can(no_compiler, monkeypatch):
    monkeypatch.setattr(cg, "mir_fallback_available", lambda: True)
    sens = _decay().describe()["methods"]["forward_sensitivities"]
    assert sens["status"] == "undecided"
    assert sens["backend"] == "mir"
    monkeypatch.setattr(cg, "mir_fallback_available", lambda: False)
    sens = _decay().describe()["methods"]["forward_sensitivities"]
    assert sens["status"] == "unavailable"
    assert sens["reasons"][0]["code"] == "no_compiler"


def test_doctor_says_mir_builds_where_no_compiler_can(no_compiler, monkeypatch):
    from bngsim import _cli

    monkeypatch.setattr(cg, "mir_fallback_available", lambda: True)
    report = _cli._compiler_report(tc)
    assert report["problem"] is not None
    assert report["fallback"] == "mir"
    monkeypatch.setattr(cg, "mir_fallback_available", lambda: False)
    assert _cli._compiler_report(tc)["fallback"] is None


def test_an_automatic_fallback_that_mir_cannot_compile_runs_interpreted(no_compiler, monkeypatch):
    """Automatic codegen is an optimisation: when its build fails the run goes
    interpreted. MirJit compiles in run(), where a failure (address space run
    out under a cap) raised instead, so the automatic path compiles the
    fallback's source once at construction. codegen=True does not: its failure
    is the caller's to see."""
    monkeypatch.setattr(cg, "mir_fallback_available", lambda: True)
    monkeypatch.setenv("BNGSIM_CODEGEN_THRESHOLD", "1")
    compiled: list[int] = []

    def fails(source, *args, **kwargs):
        compiled.append(1)
        raise RuntimeError("MirJit: out of address space")

    monkeypatch.setattr(core, "_mir_jit_compile", fails)
    sim = bngsim.Simulator(_decay(), method="ode")
    assert sim.codegen_backend == "exprtk"
    assert compiled == [1]
    res = sim.run(t_span=(0, 10), n_points=3)
    np.testing.assert_allclose(res.species[-1, 0], 100 * np.exp(-1.0), rtol=1e-5)


def test_the_verdict_says_what_happens_whatever_the_setting_later(no_compiler, monkeypatch):
    """A verdict is kept, so its text must hold when BNGSIM_CODEGEN_JIT changes
    after it is reached: it names both outcomes on a MIR build."""
    monkeypatch.setattr(core, "HAS_MIR", True)
    _, verdict = tc.check()
    assert "MIR JIT instead, unless BNGSIM_CODEGEN_JIT=cc" in verdict
    assert "raise CodegenToolchainError" in verdict
    monkeypatch.setattr(tc, "_verdicts", {})
    monkeypatch.setattr(core, "HAS_MIR", False)
    _, verdict = tc.check()
    assert "MIR" not in verdict


def test_a_missing_cc_path_is_left_to_the_build_on_windows(clean, monkeypatch):
    """On Python 3.10 and 3.11 for Windows, shutil.which does not add .exe to a
    CC path with a folder in it, which CreateProcess runs; so Windows does not
    judge CC missing before the build runs it."""
    monkeypatch.setenv("CC", str(clean / "bin" / "gcc"))
    monkeypatch.setattr(tc, "_on_windows", lambda: True)
    assert tc.check()[1] is None
    monkeypatch.setattr(tc, "_on_windows", lambda: False)
    assert "not an executable on PATH" in tc.check()[1]


def test_describe_under_the_cc_setting_on_a_mir_build(no_compiler, monkeypatch):
    monkeypatch.setattr(core, "HAS_MIR", True)
    monkeypatch.setenv("BNGSIM_CODEGEN_JIT", "cc")
    sens = _decay().describe()["methods"]["forward_sensitivities"]
    assert sens["status"] == "unavailable"
    assert "BNGSIM_CODEGEN_JIT=cc turns off" in sens["reasons"][0]["message"]
    assert "built without" not in sens["reasons"][0]["message"]


def test_doctor_claims_no_fallback_from_a_probe_that_proved_nothing(clean, monkeypatch):
    from bngsim import _cli

    monkeypatch.setattr(cg, "mir_fallback_available", lambda: True)
    monkeypatch.setattr(tc, "peek", lambda: (["cc"], None))
    monkeypatch.setattr(tc, "_probe", lambda compiler: (None, "the probe build ran past 60 s"))
    report = _cli._compiler_report(tc)
    assert report["builds"] is None and report["problem"] is not None
    assert report["fallback"] is None


# ─── Runs (MIR compiles the source) ──────────────────────────────────────────


@needs_mir
def test_sensitivities_run_with_no_compiler(no_compiler, caplog):
    """#1690's repro: no compiler on PATH and an empty cache. It raised
    CodegenToolchainError; it runs on MIR, with the closed form's answer, and
    says so at INFO, not as a warning, since nothing failed."""
    with caplog.at_level(logging.INFO, logger="bngsim"):
        sim = bngsim.Simulator(_decay(), method="ode", sensitivity_params=["k"])
        err = _sens_error(sim)
    assert sim.codegen_backend == "mir"
    assert err < 1e-5
    # The verdict's reason differs by platform ("not an executable on PATH", or
    # on Windows "No C compiler found"); what it says happens instead does not.
    toolchain = [r for r in caplog.records if "MIR JIT instead" in r.getMessage()]
    assert toolchain and all(r.levelno == logging.INFO for r in toolchain)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@needs_mir
@posix_only
def test_sensitivities_run_with_a_compiler_that_builds_nothing(clean, monkeypatch):
    """/usr/bin/cc on a Mac without the Command Line Tools is there and fails.
    The first build finds the toolchain broken and the same construction goes
    on with MIR; the next goes to MIR without running the compiler."""
    monkeypatch.setenv("CC", shutil.which("false") or "/usr/bin/false")
    calls: list[list[str]] = []
    real_run = cg._run_compile

    def counting(cmd, **kwargs):
        calls.append(cmd)
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(cg, "_run_compile", counting)
    first = bngsim.Simulator(_decay(), method="ode", sensitivity_params=["k"])
    assert first.codegen_backend == "mir"
    assert _sens_error(first) < 1e-5
    n = len(calls)
    assert n >= 1
    second = bngsim.Simulator(_decay(), method="ode", sensitivity_params=["k"])
    assert second.codegen_backend == "mir"
    assert len(calls) == n


@needs_mir
def test_codegen_true_and_auto_codegen_use_mir_with_no_compiler(no_compiler, monkeypatch):
    sim = bngsim.Simulator(_decay(), method="ode", codegen=True)
    assert sim.codegen_backend == "mir"
    monkeypatch.setenv("BNGSIM_CODEGEN_THRESHOLD", "1")
    assert bngsim.Simulator(_decay(), method="ode").codegen_backend == "mir"


@needs_mir
def test_a_later_simulator_takes_the_mir_source_the_model_carries(no_compiler):
    """The artifact a fallback left on the model is the one a later Simulator
    takes, as it takes a cc library; it ran on the interpreter instead, since
    with no JIT asked for only a library was looked for."""
    model = _decay()
    assert bngsim.Simulator(model, method="ode", codegen=True).codegen_backend == "mir"
    assert bngsim.Simulator(model, method="ode").codegen_backend == "mir"


@needs_mir
def test_the_cc_setting_does_not_take_a_mir_source_the_model_carries(no_compiler, monkeypatch):
    model = _decay()
    assert bngsim.Simulator(model, method="ode", codegen=True).codegen_backend == "mir"
    monkeypatch.setenv("BNGSIM_CODEGEN_JIT", "cc")
    assert bngsim.Simulator(model, method="ode").codegen_backend == "exprtk"


@needs_mir
def test_cc_setting_raises_with_no_compiler(no_compiler, monkeypatch):
    monkeypatch.setenv("BNGSIM_CODEGEN_JIT", "cc")
    with pytest.raises(bngsim.CodegenToolchainError):
        bngsim.Simulator(_decay(), method="ode", sensitivity_params=["k"])


@needs_mir
@needs_cc
def test_cc_is_still_used_where_it_builds(clean):
    sim = bngsim.Simulator(_decay(), method="ode", sensitivity_params=["k"])
    assert sim.codegen_backend == "cc"
    assert _sens_error(sim) < 1e-5


# ─── The wheel smoke test ────────────────────────────────────────────────────

SMOKE = os.path.join(os.path.dirname(__file__), "..", "..", "ci", "wheel_smoke_no_compiler.py")


def test_the_wheels_run_the_no_compiler_smoke_test():
    tomllib = pytest.importorskip("tomllib", reason="tomllib is 3.11+")
    pyproject = os.path.join(os.path.dirname(SMOKE), "..", "pyproject.toml")
    with open(pyproject, "rb") as f:
        config = tomllib.load(f)["tool"]["cibuildwheel"]
    assert "python {project}/ci/wheel_smoke_no_compiler.py" in config["test-command"]
    # MIR is built into every wheel: each platform's environment replaces the
    # global one, so each must ask for it.
    for env in [config["environment"]] + [
        config[p]["environment"] for p in ("macos", "windows") if "environment" in config[p]
    ]:
        assert env.get("SKBUILD_CMAKE_DEFINE") == "BNGSIM_ENABLE_MIR=ON", env


def _smoke() -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "BNGSIM_CODEGEN_JIT"}
    return subprocess.run(
        [sys.executable, os.path.abspath(SMOKE)],
        capture_output=True,
        text=True,
        cwd=os.path.dirname(__file__),
        env=env,
        timeout=600,
    )


@needs_mir
def test_the_smoke_test_passes_on_a_mir_build():
    proc = _smoke()
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "[no compiler] backend mir" in proc.stdout


@pytest.mark.skipif(bngsim.HAS_MIR, reason="the smoke test passes on a build with the MIR backend")
def test_the_smoke_test_fails_on_a_build_without_mir():
    proc = _smoke()
    assert proc.returncode == 1
    assert "built without the MIR JIT" in proc.stdout
