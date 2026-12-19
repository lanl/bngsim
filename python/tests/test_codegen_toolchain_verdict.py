"""Issue #1544: a C toolchain that cannot build any codegen library.

On macOS with the version 27 SDK, conda-forge's ld64-956.6 cannot read the
SDK's ``libSystem.tbd`` (it lists an ``arm64e.x1`` target), so every codegen link
failed on ``_bzero``, whatever the model. Auto-codegen fell back to the
interpreter with a warning per model, and every ``codegen=True`` construction
and every SSA propensity build compiled again to fail again: a 23-hour benchmark
pass built no library, and one fit failed 7,676 compiles in 43 minutes.

Now a failed compile is followed by a probe: the same command on a trivial
source. When that fails too, the toolchain is broken, the verdict is logged
once, and later builds fail at once on it. ``BNGSIM_CODEGEN_STRICT`` turns the
automatic fallback into an error.

The broken toolchain here is a ``/bin/sh`` compiler that fails the way #1544's
did, so these run on any POSIX machine. Where it must build something, it hands
the command to the machine's own compiler.
"""

from __future__ import annotations

import logging
import os
import platform
import re
import shlex
import shutil
import stat
from pathlib import Path

import bngsim
import bngsim._codegen as cg
import bngsim._codegen_toolchain as tc
import bngsim._simulator as simmod
import pytest
from bngsim._bngsim_core import ModelBuilder

N_AUTO = 300  # above the default 256-species auto-codegen threshold

posix_only = pytest.mark.skipif(
    os.name == "nt", reason="POSIX-specific: the /bin/sh fake compiler has no Windows equivalent"
)


def _real_cc() -> str | None:
    """The machine's own gcc/clang, for the fake compiler to hand a call to."""
    cc = os.environ.get("CC")
    if cc and shutil.which(cc):
        return shutil.which(cc)
    return shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


def _compiler_present() -> bool:
    """Whether the compiler codegen would use is there (MSVC's cl on Windows)."""
    try:
        return shutil.which(cg._find_c_compiler()[0]) is not None
    except Exception:
        return False


REAL_CC = _real_cc()
requires_cc = pytest.mark.skipif(not _compiler_present(), reason="no C compiler available")
# The fake compiler hands calls to gcc/clang, so it needs one; on Windows the
# POSIX-only mark beside it is the reason these do not run.
requires_posix_cc = pytest.mark.skipif(
    os.name != "nt" and REAL_CC is None, reason="no C compiler available"
)

_FAKE_CC = r"""#!/bin/sh
# A compiler for issue #1544's tests: logs each call, then fails as #1544's
# links did, unless FAKECC_MODE says to hand the call to the real compiler.
kind=model
for a in "$@"; do
  case "$a" in
    -print-prog-name=*) echo "query" >> "$FAKECC_LOG"; echo "fakecc: no linker" >&2; exit 1 ;;
    -c) kind=object ;;
    # The probe by its path, which spawns nothing: under load a grep can
    # outlast a short probe timeout before the call is logged.
    */bngsim_toolchain_probe_*/probe.c) kind=probe ;;
    *.c) if grep -q bngsim_toolchain_probe "$a" 2>/dev/null; then kind=probe; fi ;;
  esac
done
echo "$kind ${SDKROOT:-}" >> "$FAKECC_LOG"
delegate() { unset SDKROOT; exec "$REAL_CC" "$@"; }
case "$FAKECC_MODE" in
  model) if [ "$kind" = probe ]; then delegate "$@"; fi ;;
  sdk) case "${SDKROOT:-}" in *Good.sdk) delegate "$@" ;; esac ;;
  slowprobe) if [ "$kind" = probe ]; then exec sleep 60; fi ;;
  link) if [ "$kind" = object ]; then delegate "$@"; fi ;;
  flag) if [ ! -e "$FAKECC_FLAG" ]; then delegate "$@"; fi ;;
esac
echo "ld: warning: ignoring file ${SDKROOT:-}/usr/lib/libSystem.tbd, malformed file" >&2
echo "Undefined symbols for architecture arm64:" >&2
echo '  "_bzero", referenced from:' >&2
echo "ld: symbol(s) not found for architecture arm64" >&2
exit 1
"""


class FakeCC:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str):
        self.path = tmp_path / "fakecc"
        self.path.write_text(_FAKE_CC)
        self.path.chmod(self.path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        self.log = tmp_path / "fakecc.log"
        self.log.write_text("")
        monkeypatch.setenv("CC", str(self.path))
        monkeypatch.setenv("FAKECC_LOG", str(self.log))
        monkeypatch.setenv("FAKECC_MODE", mode)
        monkeypatch.setenv("REAL_CC", REAL_CC or "/nonexistent/cc")

    def calls(self, kind: str | None = None) -> list[str]:
        lines = [ln.split(" ", 1)[0] for ln in self.log.read_text().splitlines() if ln]
        lines = [k for k in lines if k != "query"]
        return [k for k in lines if kind is None or k == kind]


@pytest.fixture
def clean(monkeypatch, tmp_path):
    """A fresh cache, no verdicts, no failure memo, and the cc backend chosen,
    with no fallback to MIR."""
    monkeypatch.setattr(tc, "_verdicts", {})
    monkeypatch.setattr(tc, "_warned", set())
    monkeypatch.setattr(cg, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(simmod, "_AUTO_CODEGEN_FAILURES", {})
    monkeypatch.setattr(simmod, "_AUTO_CODEGEN_SKIP_LOGGED", set())
    # Off unless a test turns it on: the SDK suggestion probes every installed
    # SDK on a real Mac, which would add calls to the fake compiler's log.
    monkeypatch.setattr(tc, "_is_macos", lambda: False)
    # The cc path and nothing else: on a build with MIR, as every wheel is, a
    # toolchain that cannot build would otherwise fall back to the MIR JIT
    # (issue #1852), which test_codegen_mir_fallback.py tests.
    monkeypatch.setenv("BNGSIM_CODEGEN_JIT", "cc")
    for var in (
        "BNGSIM_NO_CODEGEN",
        "BNGSIM_CODEGEN_THRESHOLD",
        "BNGSIM_CODEGEN_STRICT",
        "BNGSIM_CODEGEN_JOBS",
        "BNGSIM_CODEGEN_CHUNK",
        "BNGSIM_SSA_NO_CODEGEN",
        "BNGSIM_SSA_PROP_CC",
        "BNGSIM_SSA_PROP_JIT",
        "SDKROOT",
    ):
        monkeypatch.delenv(var, raising=False)
    return tmp_path


def _chain(n: int) -> bngsim.Model:
    b = ModelBuilder()
    for i in range(n):
        b.add_parameter(f"k{i}", 0.1 + 0.001 * i, "", False)
        b.add_species(f"S{i}", 1.0, False, 1.0)
    for i in range(n - 1):
        b.add_reaction([i], [i + 1], "elementary", f"k{i}", 1.0, True)
    return bngsim.Model(_core=b.build())


def _count_generation(monkeypatch) -> list[int]:
    """The species count of every model whose C source is generated."""
    generated: list[int] = []
    real_generate = cg.generate_combined_from_model

    def counting_generate(model, **kwargs):
        generated.append(model.n_species)
        return real_generate(model, **kwargs)

    monkeypatch.setattr(cg, "generate_combined_from_model", counting_generate)
    return generated


def _verdict_warnings(caplog) -> list[logging.LogRecord]:
    return [
        r
        for r in caplog.records
        if r.levelno >= logging.WARNING and "cannot build a codegen library" in r.getMessage()
    ]


def _other_codegen_warnings(caplog) -> list[str]:
    needles = ("Model codegen failed", "Skipping automatic codegen", "SSA propensity codegen")
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno >= logging.WARNING and any(n in r.getMessage() for n in needles)
    ]


@posix_only
def test_codegen_true_names_the_toolchain_and_does_not_compile_again(clean, monkeypatch, caplog):
    """Three models with codegen=True: the first compiles once and probes once,
    and is told the toolchain is to blame; the other two fail without generating
    a source or compiling one."""
    cc = FakeCC(clean, monkeypatch, "broken")
    generated = _count_generation(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        for i, n in enumerate((5, 6, 7)):
            with pytest.raises(bngsim.CodegenToolchainError) as err:
                bngsim.Simulator(_chain(n), method="ode", codegen=True)
            assert "codegen=True requested" in str(err.value)
            assert "not the model's" in str(err.value)
            assert str(cc.path) in str(err.value)
            assert "_bzero" in str(err.value)
            if i == 0:
                assert cc.calls() == ["model", "probe"]
    assert cc.calls() == ["model", "probe"]
    assert generated == [5]
    assert len(_verdict_warnings(caplog)) == 1
    assert _other_codegen_warnings(caplog) == []


@posix_only
def test_a_sensitivity_run_raises_the_toolchain_error(clean, monkeypatch):
    """A forward-sensitivity run, which needs codegen, raises the toolchain's
    error by type, the first time and on the verdict alone."""
    cc = FakeCC(clean, monkeypatch, "broken")
    for n in (5, 6):
        with pytest.raises(
            bngsim.CodegenToolchainError, match="compiled right-hand side forward sensitivity"
        ):
            bngsim.Simulator(_chain(n), method="ode", sensitivity_params=["k0"])
    assert cc.calls() == ["model", "probe"]


@posix_only
def test_auto_codegen_falls_back_with_one_warning_and_one_compile(clean, monkeypatch, caplog):
    """Two large models, each constructed twice: one compile and one probe in
    all, one warning, and every run on the interpreter. Once the verdict is in,
    no model's source is even generated."""
    cc = FakeCC(clean, monkeypatch, "broken")
    generated = _count_generation(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        for n in (N_AUTO, N_AUTO + 1):
            for _ in range(2):
                sim = bngsim.Simulator(_chain(n), method="ode")
                assert sim.codegen_backend == "exprtk"
    assert cc.calls() == ["model", "probe"]
    assert generated == [N_AUTO]
    assert len(_verdict_warnings(caplog)) == 1
    assert _other_codegen_warnings(caplog) == []


@posix_only
@requires_posix_cc
def test_auto_codegen_tries_again_once_the_environment_is_fixed(clean, monkeypatch):
    """The verdict is the toolchain's, not the model's: once SDKROOT names an
    SDK that links, the same model compiles on its next construction."""
    cc = FakeCC(clean, monkeypatch, "sdk")
    monkeypatch.setenv("SDKROOT", str(clean / "Bad.sdk"))
    m = _chain(N_AUTO)
    assert bngsim.Simulator(m, method="ode").codegen_backend == "exprtk"
    assert cc.calls() == ["model", "probe"]
    monkeypatch.setenv("SDKROOT", str(clean / "Good.sdk"))
    assert bngsim.Simulator(m, method="ode").codegen_backend == "cc"


@posix_only
@requires_posix_cc
def test_auto_codegen_uses_a_cached_library_under_a_verdict(clean, monkeypatch):
    """A large model compiled before the toolchain broke keeps its library on
    the automatic path, strict or not; only the uncached model falls back."""
    assert bngsim.Simulator(_chain(N_AUTO), method="ode").codegen_backend == "cc"
    cc = FakeCC(clean, monkeypatch, "broken")
    assert bngsim.Simulator(_chain(N_AUTO + 1), method="ode").codegen_backend == "exprtk"
    assert cc.calls() == ["model", "probe"]
    assert bngsim.Simulator(_chain(N_AUTO), method="ode").codegen_backend == "cc"
    monkeypatch.setenv("BNGSIM_CODEGEN_STRICT", "1")
    assert bngsim.Simulator(_chain(N_AUTO), method="ode").codegen_backend == "cc"
    assert cc.calls() == ["model", "probe"]


@posix_only
def test_strict_makes_the_automatic_fallback_an_error(clean, monkeypatch):
    """BNGSIM_CODEGEN_STRICT: the build that reaches the verdict raises, and so
    does the next model, refused on the verdict alone."""
    cc = FakeCC(clean, monkeypatch, "broken")
    monkeypatch.setenv("BNGSIM_CODEGEN_STRICT", "1")
    for n in (N_AUTO, N_AUTO + 1):
        with pytest.raises(bngsim.CodegenToolchainError, match="BNGSIM_CODEGEN_STRICT"):
            bngsim.Simulator(_chain(n), method="ode")
    assert cc.calls() == ["model", "probe"]


@posix_only
def test_strict_off_values_leave_the_fallback(clean, monkeypatch):
    """Control. Empty, ``0``, ``false``, ``no`` and ``off`` are off."""
    FakeCC(clean, monkeypatch, "broken")
    for value in ("0", "", "false", "No", "OFF"):
        monkeypatch.setenv("BNGSIM_CODEGEN_STRICT", value)
        assert bngsim.Simulator(_chain(N_AUTO), method="ode").codegen_backend == "exprtk"


def _failing_prepare(monkeypatch, calls):
    def fail(model):
        calls.append(model)
        cg._record_codegen_error(RuntimeError("Codegen compilation timed out after 600 s"))
        return None

    monkeypatch.setattr(cg, "prepare_model_codegen", fail)
    monkeypatch.setattr(cg, "prepare_model_codegen_source", fail)


def test_strict_raises_on_a_model_failure_and_on_its_memo(clean, monkeypatch):
    """A failure of the model's own build (not the toolchain's) raises under
    strict, both when it happens and when the failure memo would skip it."""
    calls: list = []
    _failing_prepare(monkeypatch, calls)
    m = _chain(N_AUTO)
    monkeypatch.setenv("BNGSIM_CODEGEN_STRICT", "1")
    with pytest.raises(RuntimeError, match="BNGSIM_CODEGEN_STRICT.*timed out") as err:
        bngsim.Simulator(m, method="ode")
    assert not isinstance(err.value, bngsim.CodegenToolchainError)
    monkeypatch.delenv("BNGSIM_CODEGEN_STRICT")
    assert bngsim.Simulator(m, method="ode").codegen_backend == "exprtk"  # remembered
    monkeypatch.setenv("BNGSIM_CODEGEN_STRICT", "1")
    with pytest.raises(RuntimeError, match="BNGSIM_CODEGEN_STRICT.*its build failed at"):
        bngsim.Simulator(m, method="ode")
    assert len(calls) == 2  # the memo's skip still built nothing


def test_strict_leaves_a_decline_alone(clean, monkeypatch):
    """Control. A decline is a statement about the model, not a failed build:
    the model runs on the interpreter under strict too."""

    def decline(model):
        cg._record_codegen_error(None)
        cg._record_codegen_decline("declined for the test")
        return None

    monkeypatch.setattr(cg, "prepare_model_codegen", decline)
    monkeypatch.setattr(cg, "prepare_model_codegen_source", decline)
    monkeypatch.setenv("BNGSIM_CODEGEN_STRICT", "1")
    assert bngsim.Simulator(_chain(N_AUTO), method="ode").codegen_backend == "exprtk"


@posix_only
def test_ssa_propensity_library_is_not_rebuilt_on_a_broken_toolchain(clean, monkeypatch, caplog):
    """The SSA propensity library compiled again on every construction of the
    same model; after the verdict it is not compiled at all."""
    cc = FakeCC(clean, monkeypatch, "broken")
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        sim = bngsim.Simulator(_chain(8), method="ssa")
        assert sim._ssa_propensity_lib == ""
        assert cc.calls() == ["model", "probe"]
        for _ in range(2):
            bngsim.Simulator(_chain(8), method="ssa")
    assert cc.calls() == ["model", "probe"]
    assert len(_verdict_warnings(caplog)) == 1
    assert _other_codegen_warnings(caplog) == []


@posix_only
def test_strict_ssa_propensity_failure_raises(clean, monkeypatch):
    FakeCC(clean, monkeypatch, "broken")
    monkeypatch.setenv("BNGSIM_CODEGEN_STRICT", "1")
    for _ in range(2):  # the build that reaches the verdict, then one refused on it
        with pytest.raises(bngsim.CodegenToolchainError, match="SSA propensity library"):
            bngsim.Simulator(_chain(8), method="ssa")


def test_strict_ssa_propensity_emit_failure_raises(clean, monkeypatch):
    """The emit step's failure, which falls back to the interpreted propensities
    unasked, raises under strict too."""
    import bngsim._bngsim_core as core

    def boom(_core):
        raise RuntimeError("emit failed for the test")

    monkeypatch.setattr(core, "emit_ssa_propensity_source_structure", boom)
    assert bngsim.Simulator(_chain(8), method="ssa")._ssa_propensity_lib == ""
    monkeypatch.setenv("BNGSIM_CODEGEN_STRICT", "1")
    with pytest.raises(RuntimeError, match="BNGSIM_CODEGEN_STRICT.*emit failed for the test"):
        bngsim.Simulator(_chain(8), method="ssa")


@posix_only
@requires_posix_cc
def test_a_model_failure_is_not_blamed_on_the_toolchain(clean, monkeypatch, caplog):
    """The probe builds, so the model's own source is what failed: the error is
    the compiler's, every model is still compiled, and the probe runs once."""
    cc = FakeCC(clean, monkeypatch, "model")
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        for n in (5, 6):
            with pytest.raises(RuntimeError, match="Codegen compilation failed") as err:
                bngsim.Simulator(_chain(n), method="ode", codegen=True)
            assert not isinstance(err.value, bngsim.CodegenToolchainError)
            assert "(CodegenBuildError: Codegen compilation failed" in str(err.value)
    assert cc.calls() == ["model", "probe", "model"]
    assert _verdict_warnings(caplog) == []
    # A working verdict expires too: the next failure is probed again.
    monkeypatch.setattr(tc, "_VERDICT_TTL", 0.0)
    with pytest.raises(RuntimeError, match="Codegen compilation failed"):
        bngsim.Simulator(_chain(7), method="ode", codegen=True)
    assert cc.calls() == ["model", "probe", "model", "model", "probe"]


@posix_only
@requires_posix_cc
def test_an_expired_verdict_is_probed_again(clean, monkeypatch, caplog):
    """A toolchain that was broken for a while (a full disk) is used again once
    it builds: an expired verdict is probed, not trusted, before it refuses."""
    cc = FakeCC(clean, monkeypatch, "flag")
    flag = clean / "broken.flag"
    flag.write_text("")
    monkeypatch.setenv("FAKECC_FLAG", str(flag))
    for n in (5, 6):  # reached, then refused on the verdict
        with pytest.raises(bngsim.CodegenToolchainError):
            bngsim.Simulator(_chain(n), method="ode", codegen=True)
    assert cc.calls() == ["model", "probe"]
    monkeypatch.setattr(tc, "_VERDICT_TTL", 0.0)
    with pytest.raises(bngsim.CodegenToolchainError):  # expired, probed, still broken
        bngsim.Simulator(_chain(6), method="ode", codegen=True)
    assert cc.calls() == ["model", "probe", "probe"]
    flag.unlink()
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        assert bngsim.Simulator(_chain(6), method="ode", codegen=True).codegen_backend == "cc"
    assert cc.calls() == ["model", "probe", "probe", "probe", "model"]
    assert any("builds a codegen library again" in r.getMessage() for r in caplog.records)
    # Broken again: a new verdict, and a warning for it beside the first one.
    flag.write_text("")
    monkeypatch.setattr(tc, "_VERDICT_TTL", 300.0)
    with pytest.raises(bngsim.CodegenToolchainError):
        bngsim.Simulator(_chain(7), method="ode", codegen=True)
    assert len(_verdict_warnings(caplog)) == 2


@posix_only
def test_a_probe_that_proves_nothing_keeps_no_verdict(clean, monkeypatch):
    """A probe that runs out of time says nothing about the toolchain: the
    model's error stands, and the next build is attempted and probed."""
    cc = FakeCC(clean, monkeypatch, "slowprobe")
    # Well past the fake compiler's start-up on a loaded machine, and well
    # short of its sleep, which it execs so that the timeout's kill ends it.
    monkeypatch.setattr(tc, "_PROBE_TIMEOUT", 3.0)
    for n in (5, 6):
        with pytest.raises(RuntimeError, match="Codegen compilation failed") as err:
            bngsim.Simulator(_chain(n), method="ode", codegen=True)
        assert not isinstance(err.value, bngsim.CodegenToolchainError)
    assert cc.calls() == ["model", "probe", "model", "probe"]


@posix_only
@requires_posix_cc
def test_a_cached_library_is_still_used(clean, monkeypatch):
    """A library built before the toolchain broke is served from the cache to
    codegen=True, verdict or not, and nothing is compiled."""
    warm = bngsim.Simulator(_chain(5), method="ode", codegen=True)
    assert warm.codegen_backend == "cc"
    cc = FakeCC(clean, monkeypatch, "broken")
    with pytest.raises(bngsim.CodegenToolchainError):
        bngsim.Simulator(_chain(6), method="ode", codegen=True)
    assert cc.calls() == ["model", "probe"]
    sim = bngsim.Simulator(_chain(5), method="ode", codegen=True)
    assert sim.codegen_backend == "cc"
    assert cc.calls() == ["model", "probe"]


@posix_only
@requires_posix_cc
def test_the_verdict_names_the_sdk_and_an_sdk_that_links(clean, monkeypatch):
    """On macOS the verdict names the SDK and tries the other installed ones;
    setting the one it names gets a fresh attempt, which builds."""
    cc = FakeCC(clean, monkeypatch, "sdk")
    bad = clean / "SDKs" / "MacOSX99.0.sdk"
    other = clean / "SDKs" / "MacOSX98.sdk"
    good = clean / "SDKs" / "Good.sdk"
    for d in (bad, other, good):
        d.mkdir(parents=True)
    monkeypatch.setenv("SDKROOT", str(bad))
    monkeypatch.setattr(tc, "_is_macos", lambda: True)
    monkeypatch.setattr(tc, "_macos_sdk_candidates", lambda current: [str(other), str(good)])
    with pytest.raises(bngsim.CodegenToolchainError) as err:
        bngsim.Simulator(_chain(5), method="ode", codegen=True)
    text = str(err.value)
    assert f"SDK:      {bad} (SDKROOT)" in text
    assert f"SDKROOT={good} builds it" in text
    assert "linker:" not in text  # the fake answers no linker, and none is made up
    # The model, the probe, then one probe per candidate until one builds.
    assert [ln.split(" ", 1) for ln in cc.log.read_text().splitlines() if ln != "query"] == [
        ["model", str(bad)],
        ["probe", str(bad)],
        ["probe", str(other)],
        ["probe", str(good)],
    ]
    monkeypatch.setenv("SDKROOT", str(good))
    assert bngsim.Simulator(_chain(5), method="ode", codegen=True).codegen_backend == "cc"


@posix_only
def test_the_sdk_scan_stops_at_its_budget(clean, monkeypatch):
    """The SDK scan runs with the verdict's lock held, so it is bounded: past
    its budget it tries no more SDKs and suggests nothing."""
    cc = FakeCC(clean, monkeypatch, "broken")
    monkeypatch.setenv("SDKROOT", str(clean / "Bad.sdk"))
    monkeypatch.setattr(tc, "_is_macos", lambda: True)
    monkeypatch.setattr(tc, "_macos_sdk_candidates", lambda current: [str(clean / "A.sdk")])
    monkeypatch.setattr(tc, "_SDK_SCAN_BUDGET", 0.0)
    with pytest.raises(bngsim.CodegenToolchainError) as err:
        bngsim.Simulator(_chain(5), method="ode", codegen=True)
    assert "SDKROOT=" not in str(err.value).split("error:")[-1]
    assert "None of the other" not in str(err.value)
    assert cc.calls() == ["model", "probe"]


@pytest.mark.skipif(
    os.name == "nt", reason="POSIX-specific: the SDK links are symlinks, which Windows restricts"
)
def test_sdk_candidates_newest_first_one_name_each(tmp_path):
    """The candidates leave out the SDK in use and the unversioned link, give
    each SDK once under its shortest name, and put the newest first, whether the
    version is in the link's name (Xcode's ``MacOSX27.sdk`` points at an
    unversioned ``MacOSX.sdk``) or in its target's (the CLT's ``MacOSX26.sdk``
    at ``MacOSX26.5.sdk``)."""
    clt = tmp_path / "CLT"
    clt.mkdir()
    for name in ("MacOSX27.0.sdk", "MacOSX26.5.sdk", "MacOSX14.4.sdk"):
        (clt / name).mkdir()
    (clt / "MacOSX.sdk").symlink_to("MacOSX27.0.sdk")
    (clt / "MacOSX27.sdk").symlink_to("MacOSX27.0.sdk")
    (clt / "MacOSX26.sdk").symlink_to("MacOSX26.5.sdk")
    (clt / "MacOSX13.sdk").symlink_to("MacOSX13.3.sdk")  # dangling
    xcode = tmp_path / "Xcode"
    xcode.mkdir()
    (xcode / "MacOSX.sdk").mkdir()
    (xcode / "MacOSX27.sdk").symlink_to("MacOSX.sdk")
    (xcode / "MacOSX27.2.sdk").symlink_to("MacOSX.sdk")
    got = tc._macos_sdk_candidates(str(clt / "MacOSX.sdk"), roots=[str(clt), str(xcode)])
    assert got == [
        str(xcode / "MacOSX27.sdk"),
        str(clt / "MacOSX26.sdk"),
        str(clt / "MacOSX14.4.sdk"),
    ]


@posix_only
def test_a_missing_compiler_is_a_verdict_said_once(clean, monkeypatch, caplog):
    monkeypatch.setenv("CC", str(clean / "no-such-cc"))
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        for n in (5, 6):
            with pytest.raises(bngsim.CodegenToolchainError, match="C compiler not found"):
                bngsim.Simulator(_chain(n), method="ode", codegen=True)
        assert bngsim.Simulator(_chain(N_AUTO), method="ode").codegen_backend == "exprtk"
    found = [r for r in caplog.records if "C compiler not found" in r.getMessage()]
    assert len(found) == 1
    assert _other_codegen_warnings(caplog) == []


@posix_only
@pytest.mark.parametrize("named", ["by-path", "on-path"])
def test_a_compiler_that_cannot_start_is_a_verdict_said_once(clean, monkeypatch, caplog, named):
    """A compiler that the system cannot start (here a script whose interpreter
    is gone), named by its path or found on PATH, fails every build, as a
    missing one does. Since #1702 typed its error, the fallbacks took it as
    already said and logged it at DEBUG alone, so auto-codegen and the SSA
    propensities fell back in silence and every model tried the compiler again."""
    cc = clean / "bngsim-cc-without-interpreter"
    cc.write_text("#!/nonexistent/interpreter\nexit 0\n")
    cc.chmod(cc.stat().st_mode | stat.S_IXUSR)
    if named == "on-path":
        monkeypatch.setenv("PATH", str(clean) + os.pathsep + os.environ.get("PATH", ""))
        monkeypatch.setenv("CC", cc.name)
    else:
        monkeypatch.setenv("CC", str(cc))
    generated = _count_generation(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        assert bngsim.Simulator(_chain(N_AUTO), method="ode").codegen_backend == "exprtk"
        assert len(_verdict_warnings(caplog)) == 1  # the fallback says why
        assert bngsim.Simulator(_chain(8), method="ssa")._ssa_propensity_lib == ""
        with pytest.raises(bngsim.CodegenToolchainError, match="cannot start the compiler") as err:
            bngsim.Simulator(_chain(5), method="ode", codegen=True)
    assert err.value.code == "env.broken_toolchain"
    assert str(cc) in str(err.value)
    assert generated == [N_AUTO]  # later builds are refused on the verdict
    assert len(_verdict_warnings(caplog)) == 1
    assert _other_codegen_warnings(caplog) == []


@posix_only
def test_a_build_file_gone_missing_is_not_blamed_on_the_compiler(clean, monkeypatch, caplog):
    """A FileNotFoundError about a file of the build's own (its cache directory
    removed under it) is that build's failure: reported, and no verdict kept
    that would refuse every later model."""
    FakeCC(clean, monkeypatch, "broken")  # on PATH; never started here

    def lost_file(cmd, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", str(clean / "gone.c"))

    monkeypatch.setattr(cg, "_run_compile", lost_file)
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        assert bngsim.Simulator(_chain(N_AUTO), method="ode").codegen_backend == "exprtk"
    assert tc._verdicts == {}
    assert _verdict_warnings(caplog) == []
    assert any("gone.c" in w for w in _other_codegen_warnings(caplog))


@posix_only
@requires_posix_cc
@pytest.mark.parametrize(
    ("cc_env", "path_entry"),
    [("./bin/cc", None), ("bngsim-test-cc", "bin")],
    ids=["relative-cc", "relative-path-entry"],
)
def test_a_relative_cc_a_sharded_build_cannot_find_refuses_no_other_model(
    clean, monkeypatch, cc_env, path_entry
):
    """A compiler found relative to the working directory (``CC=./bin/cc``, or a
    name PATH finds through a relative entry) is found where a serial build
    runs, and not from a sharded build's scratch directory. That build fails,
    but the compiler starts fine, so no verdict is kept and the next model
    still compiles."""
    (clean / "bin").mkdir()
    cc = clean / "bin" / Path(cc_env).name
    cc.write_text(f'#!/bin/sh\nexec "{REAL_CC}" "$@"\n')
    cc.chmod(cc.stat().st_mode | stat.S_IXUSR)
    monkeypatch.chdir(clean)
    if path_entry is not None:
        monkeypatch.setenv("PATH", path_entry + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setenv("CC", cc_env)
    monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK", "on")
    monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK_SIZE", "4")
    monkeypatch.setattr(cg, "_resolve_codegen_jobs", lambda n_units: 2)
    src, _ = cg.generate_combined_from_model(_chain(40))
    assert cg._split_sharded_source(src) is not None
    with pytest.raises(RuntimeError) as err:
        cg.compile_rhs(src, "relativehash")
    assert not isinstance(err.value, bngsim.CodegenToolchainError)
    assert tc._verdicts == {}
    monkeypatch.delenv("BNGSIM_CODEGEN_CHUNK")
    assert bngsim.Simulator(_chain(6), method="ode", codegen=True).codegen_backend == "cc"


def test_no_compiler_to_name_is_a_verdict_said_once(clean, monkeypatch, caplog):
    """Where no compiler can be named at all (Windows with neither cl nor gcc),
    the refusal is said once, and later models generate no source for it."""

    def none_found():
        raise RuntimeError("No C compiler found. Install Visual Studio Build Tools.")

    monkeypatch.setattr(cg, "_find_c_compiler", none_found)
    generated = _count_generation(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        for n in (5, 6):
            with pytest.raises(bngsim.CodegenToolchainError, match="No C compiler found"):
                bngsim.Simulator(_chain(n), method="ode", codegen=True)
    assert generated == []
    assert len([r for r in caplog.records if "No C compiler found" in r.getMessage()]) == 1
    assert _other_codegen_warnings(caplog) == []


@posix_only
def test_a_sharded_build_reaches_the_verdict(clean, monkeypatch):
    """The parallel path's object-compile failures are put to the probe too."""
    cc = FakeCC(clean, monkeypatch, "broken")
    monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK", "on")
    monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK_SIZE", "4")
    monkeypatch.setattr(cg, "_resolve_codegen_jobs", lambda n_units: 2)
    src, _ = cg.generate_combined_from_model(_chain(40))
    assert cg._split_sharded_source(src) is not None
    with pytest.raises(bngsim.CodegenToolchainError):
        cg.compile_rhs(src, "shardedhash")
    assert cc.calls()[0] == "object"  # the sharded path, not the serial one
    assert cc.calls("probe") == ["probe"]
    n_before = len(cc.calls())
    with pytest.raises(bngsim.CodegenToolchainError):
        cg.compile_rhs(src, "shardedhash2")
    assert len(cc.calls()) == n_before


@posix_only
@requires_posix_cc
def test_a_sharded_build_whose_link_fails_reaches_the_verdict(clean, monkeypatch):
    """#1544's toolchain compiles every object and fails the link."""
    cc = FakeCC(clean, monkeypatch, "link")
    monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK", "on")
    monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK_SIZE", "4")
    monkeypatch.setattr(cg, "_resolve_codegen_jobs", lambda n_units: 2)
    src, _ = cg.generate_combined_from_model(_chain(40))
    split = cg._split_sharded_source(src)
    assert split is not None
    with pytest.raises(bngsim.CodegenToolchainError) as err:
        cg.compile_rhs(src, "linkhash")
    assert type(err.value.__cause__) is RuntimeError
    assert "Codegen shard link failed" in str(err.value.__cause__)
    assert cc.calls() == ["object"] * (len(split[1]) + 1) + ["model", "probe"]


def test_the_probe_includes_every_header_generated_code_does():
    """A sysroot that has lost its headers fails every model on ``<math.h>``
    (an Xcode update that removed the SDK a build was configured with did that
    here); the probe has to fail on it too, or that failure is blamed on the
    model and compiled again for every one."""
    emitted = set(
        re.findall(r'_emit\("#include <([^>]+)>"\)', Path(cg.__file__).read_text("utf-8"))
    )
    assert emitted, "no emitted #include found; the pattern above has gone stale"
    probed = set(re.findall(r"#include <([^>]+)>", tc._PROBE_SOURCE))
    assert emitted <= probed


@requires_cc
def test_the_probe_builds_with_this_machines_compiler(clean):
    """The probe source has to build wherever a model does, MSVC included."""
    assert tc._probe(cg._find_c_compiler()) == (True, "")


def test_the_sdk_comes_from_sdkroot_or_xcrun(monkeypatch):
    """The SDK line reads SDKROOT when it is set, and xcrun otherwise."""
    monkeypatch.setenv("SDKROOT", "/some/MacOSX1.sdk")
    assert tc._current_sdk() == ("/some/MacOSX1.sdk", "SDKROOT")
    monkeypatch.delenv("SDKROOT")
    monkeypatch.setattr(
        tc, "_run", lambda cmd, **kw: "/x/MacOSX2.sdk\n" if cmd[0] == "xcrun" else ""
    )
    assert tc._current_sdk() == ("/x/MacOSX2.sdk", "xcrun --show-sdk-path")


# ── Issue #1759: CC is a command line, and a library for another machine ─────


@pytest.mark.parametrize("system", ["Linux", "Darwin"])
@pytest.mark.parametrize(
    "cc_env, command",
    [
        ("cc -arch x86_64", ["cc", "-arch", "x86_64"]),
        ("ccache cc", ["ccache", "cc"]),
        ("  gcc-15   -O1 ", ["gcc-15", "-O1"]),
        ("'/opt/my tools/cc' -DX='a b'", ["/opt/my tools/cc", "-DX=a b"]),
        ("/usr/bin/cc", ["/usr/bin/cc"]),
    ],
)
def test_cc_is_split_as_the_shell_splits_it(system, cc_env, command, monkeypatch):
    """The issue's second fix: make and CMake read CC as a command line, so
    ``CC="cc -arch x86_64"`` is ``cc`` and two arguments, not a file named that."""
    monkeypatch.setattr(cg.platform, "system", lambda: system)
    monkeypatch.setenv("CC", cc_env)
    assert cg._find_c_compiler() == command


@pytest.mark.parametrize(
    "cc_env", [r"C:\Program Files\LLVM\bin\clang.exe", r"C:\msys64\mingw64\bin\gcc.exe"]
)
def test_cc_on_windows_stays_one_path(cc_env, monkeypatch):
    """A Windows path has spaces in it and backslashes, which the shell's rules
    would split on and take as escapes; there CC is the compiler's path, as before."""
    monkeypatch.setattr(cg.platform, "system", lambda: "Windows")
    monkeypatch.setenv("CC", cc_env)
    assert cg._find_c_compiler() == [cc_env]


@pytest.mark.parametrize("system", ["Linux", "Darwin", "Windows"])
@pytest.mark.parametrize("cc_env", ["", "   ", "\t"])
def test_a_blank_cc_is_not_set(system, cc_env, monkeypatch):
    monkeypatch.setattr(cg.platform, "system", lambda: system)
    monkeypatch.setattr(shutil, "which", lambda name: f"/found/{name}")
    monkeypatch.setenv("CC", cc_env)
    assert cg._find_c_compiler() == (["cl"] if system == "Windows" else ["cc"])
    assert tc.cc_is_set() is False


def test_a_cc_that_cannot_be_split_says_so(clean, monkeypatch):
    """An unclosed quote: no compiler can be named, as on a Windows machine with
    none, and the message quotes CC and why."""
    monkeypatch.setattr(cg.platform, "system", lambda: "Linux")
    monkeypatch.setenv("CC", 'cc -DNAME="unclosed')
    with pytest.raises(RuntimeError, match="cannot be read as a command line"):
        cg._find_c_compiler()
    compiler, verdict = tc.check()
    assert compiler is None
    assert "No closing quotation" in verdict and "CC='cc -DNAME=\"unclosed'" in verdict
    # What follows the reason depends on whether the build has MIR (issue #1852).
    assert tc.peek() == (None, str(verdict).split(" " + tc._fallback())[0])


@posix_only
def test_an_unreadable_cc_is_set_wrong_not_a_missing_compiler(clean, monkeypatch):
    """Through a run, on this platform as it is: no compiler to install would fix
    it, so the code is the broken toolchain's and no install remedy is offered."""
    monkeypatch.setenv("CC", 'cc -DNAME="unclosed')
    with pytest.raises(bngsim.CodegenToolchainError, match="cannot be read") as err:
        bngsim.Simulator(_chain(5), method="ode", codegen=True)
    assert err.value.code == "env.broken_toolchain"
    assert all(r.get("kind") != "install_compiler" for r in err.value.remedies)


@posix_only
@requires_posix_cc
def test_a_cc_with_arguments_is_found_on_path(clean, monkeypatch):
    """The refusal the issue quotes: ``'/usr/bin/cc -arch x86_64' is not an
    executable on PATH (from CC)``. The compiler is the first word."""
    monkeypatch.setenv("CC", f"{shlex.quote(REAL_CC)} -O1")
    assert tc.peek() == ([REAL_CC, "-O1"], None)
    assert tc.record_missing([REAL_CC, "-O1"]) is None


@posix_only
def test_a_missing_first_word_of_cc_is_named(clean, monkeypatch):
    monkeypatch.setenv("CC", "no-such-ccache-1759 cc")
    compiler, problem = tc.peek()
    assert compiler == ["no-such-ccache-1759", "cc"]
    assert "'no-such-ccache-1759' is not an executable on PATH (from CC, which is " in problem
    assert "quote a path that has a space in it" in problem
    assert "quote a path" in tc.record_missing(compiler)


@posix_only
def test_a_cc_of_one_word_that_is_missing_says_from_cc_alone(clean, monkeypatch):
    monkeypatch.setenv("CC", str(clean / "no-such-cc"))
    assert tc.peek()[1].endswith("is not an executable on PATH (from CC).")


@posix_only
@requires_posix_cc
def test_a_cc_that_names_a_path_with_a_space_is_that_path(clean, monkeypatch):
    """As before CC was split: a value that as a whole names an executable is
    that executable. One that does not is split, and a quoted one is the path."""
    tools = clean / "my tools"
    tools.mkdir()
    cc = tools / "cc"
    cc.write_text(f'#!/bin/sh\nexec "{REAL_CC}" "$@"\n')
    cc.chmod(cc.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("CC", str(cc))
    assert cg._find_c_compiler() == [str(cc)]
    assert tc.peek() == ([str(cc)], None)
    assert cg.compile_rhs(tc._PROBE_SOURCE, "1759space0000000").exists()
    monkeypatch.setenv("CC", f"{shlex.quote(str(cc))} -O1")
    assert cg._find_c_compiler() == [str(cc), "-O1"]
    monkeypatch.setenv("CC", f"{cc} -O1")  # not one file: a command line, split on blanks
    assert cg._find_c_compiler() == [*str(cc).split(), "-O1"]


@posix_only
@requires_posix_cc
@pytest.mark.parametrize("directory", ["o'brien", "back\\slash", 'say "cc"'])
def test_a_cc_path_the_shell_would_rewrite_is_that_path(directory, clean, monkeypatch):
    """A quote or a backslash in a path that CC names whole: split, it would be
    an unclosed quote or lose the backslash; it is the path, as it was."""
    (clean / directory).mkdir()
    cc = clean / directory / "cc"
    cc.write_text(f'#!/bin/sh\nexec "{REAL_CC}" "$@"\n')
    cc.chmod(cc.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("CC", str(cc))
    assert cg._find_c_compiler() == [str(cc)]
    assert tc.peek() == ([str(cc)], None)


@posix_only
@requires_posix_cc
def test_the_arguments_in_cc_reach_the_compiler(clean, monkeypatch):
    """A source that builds only when CC's arguments are on the command line:
    before the fix, CC was looked for as one file, which is not there."""
    monkeypatch.setenv("CC", f"{shlex.quote(REAL_CC)} -DBNGSIM_CC_ARGUMENT=1759")
    source = (
        "#if BNGSIM_CC_ARGUMENT != 1759\n#error CC's arguments did not reach the compiler\n"
        "#endif\n" + tc._PROBE_SOURCE
    )
    built = cg.compile_rhs(source, "1759cc0000arg000")
    assert built.exists() and built.parent == cg.CACHE_DIR
    assert tc._verdicts == {}


_ARCHLESS_CC = r"""#!/bin/sh
# A compiler that builds for its own machine whatever -arch says, as GCC on a
# Mac does with a warning: drop every -arch and its value, then hand the rest on.
echo call >> "$ARCHLESS_LOG"
skip=0
for a do
  shift
  if [ "$skip" = 1 ]; then skip=0; continue; fi
  if [ "$a" = -arch ]; then skip=1; echo "archless-cc: warning: -arch ignored" >&2; continue; fi
  set -- "$@" "$a"
done
exec "$REAL_CC" "$@"
"""

macos_only = pytest.mark.skipif(
    platform.system() != "Darwin",
    reason="macOS only: a Mach-O library and -arch (issue #1759); the reader is "
    "tested on Linux too, in test_codegen_cache_architecture.py",
)


@pytest.fixture
def archless_cc(clean, monkeypatch):
    """CC set to :data:`_ARCHLESS_CC`, this process passed off as the machine the
    Mac is not: that machine, the compiler's path, and a count of its calls."""
    cc = clean / "archless-cc"
    cc.write_text(_ARCHLESS_CC)
    cc.chmod(cc.stat().st_mode | stat.S_IXUSR)
    log = clean / "archless.log"
    log.write_text("")
    monkeypatch.setenv("CC", shlex.quote(str(cc)))
    monkeypatch.setenv("ARCHLESS_LOG", str(log))
    monkeypatch.setenv("REAL_CC", REAL_CC or "/nonexistent/cc")
    other = "x86_64" if platform.machine() == "arm64" else "arm64"
    monkeypatch.setattr(cg, "_CODEGEN_MACHINE", other, raising=False)
    return other, cc, lambda: len(log.read_text().splitlines())


@posix_only
@macos_only
@requires_posix_cc
def test_a_library_for_another_machine_is_refused_named_and_not_cached(
    archless_cc, monkeypatch, caplog
):
    """The issue asked, failing the fix, for "an error that names the cause".
    A compiler that ignores ``-arch`` builds the Mac's own machine for a process
    that is the other one: the library is not installed under this machine's
    name (every later run would load it and fail), the message names both
    machines and quotes the compiler, and the next build is refused at once."""
    machine, cc, n_calls = archless_cc
    native = platform.machine()
    generated = _count_generation(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        with pytest.raises(bngsim.CodegenToolchainError) as err:
            bngsim.Simulator(_chain(5), method="ode", sensitivity_params=["k0"])
        message = str(err.value)
        assert err.value.code == "env.broken_toolchain"
        assert "cannot build a codegen library this Python can load" in message
        assert f"holds {native} code" in message
        assert f"Asked for {machine} code with -arch {machine}, the compiler built {native}" in (
            message
        )
        assert f"Set CC to a compiler that builds {machine} code" in message
        assert "archless-cc: warning: -arch ignored" in message
        assert f"compiler: {cc} (CC)" in message
        assert not [p for p in cg.CACHE_DIR.iterdir() if p.suffix == cg._shared_lib_suffix()]

        calls = n_calls()
        assert calls == 3  # the model's compile, the probe, and the message's linker query
        with pytest.raises(bngsim.CodegenToolchainError, match="this Python can load"):
            bngsim.Simulator(_chain(6), method="ode", codegen=True)
        assert n_calls() == calls
    assert generated == [5]
    assert len(_verdict_warnings(caplog)) == 1


@posix_only
@macos_only
@requires_posix_cc
def test_a_sharded_library_for_another_machine_is_refused(archless_cc, monkeypatch):
    monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK", "on")
    monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK_SIZE", "4")
    monkeypatch.setattr(cg, "_resolve_codegen_jobs", lambda n_units: 2)
    src, _ = cg.generate_combined_from_model(_chain(40))
    assert cg._split_sharded_source(src) is not None
    with pytest.raises(bngsim.CodegenToolchainError, match="this Python can load"):
        cg.compile_rhs(src, "1759shardforeign")
    assert not [p for p in cg.CACHE_DIR.iterdir() if p.suffix == cg._shared_lib_suffix()]


@posix_only
@macos_only
@requires_posix_cc
def test_the_probe_does_not_pass_a_library_for_another_machine(archless_cc):
    """What ``bngsim doctor`` and a verdict's re-probe ask: the trivial file
    builds, and that is not enough."""
    machine, _, _ = archless_cc
    ok, output = tc._probe(cg._find_c_compiler())
    assert ok is False
    assert output.held == frozenset({platform.machine()})
    assert "archless-cc: warning: -arch ignored" in output
    message = tc._broken_message(cg._find_c_compiler(), output)
    assert f"-arch {machine}" in message and "holds" in message


@posix_only
@macos_only
@requires_posix_cc
def test_a_model_failure_under_a_foreign_probe_is_the_toolchains(archless_cc, monkeypatch):
    """A model that fails to compile, with a toolchain whose probe builds for
    the other machine: the toolchain is what cannot build this process a library."""
    with pytest.raises(bngsim.CodegenToolchainError, match="this Python can load"):
        cg.compile_rhs("#error this model fails\n", "1759modelfails00")


@pytest.mark.parametrize(
    "stderr",
    [
        "gcc: error: unrecognized command-line option '-arch'",
        "clang: error: unsupported option '-arch' for target 'x86_64-unknown-linux-gnu'",
    ],
)
def test_a_compiler_that_refuses_arch_is_told_so(stderr, monkeypatch):
    """A macOS compiler that errors on -arch, where GCC only warns: the verdict
    says why the flag is there and what to set CC to, and tries no other SDK."""
    monkeypatch.setattr(cg.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(cg, "_CODEGEN_MACHINE", "arm64")
    monkeypatch.setattr(tc, "_is_macos", lambda: True)
    monkeypatch.setattr(tc, "_current_sdk", lambda: ("/x/MacOSX26.sdk", "SDKROOT"))
    monkeypatch.setattr(tc, "_linker", lambda compiler: "")

    def no_scan(compiler, sdk):
        raise AssertionError("an SDK scan for a compiler that refuses -arch")

    monkeypatch.setattr(tc, "_sdk_suggestion", no_scan)
    message = tc._broken_message(["othercc"], stderr)
    assert "fails to build" in message and stderr in message
    assert "every codegen build passes -arch arm64" in message
    assert "Set CC to one that does" in message


@pytest.mark.parametrize(
    "compiler, stderr",
    [
        (["cc"], "ld: symbol(s) not found for architecture arm64"),
        (["cc", "-arch", "ppc"], "clang: error: invalid arch name '-arch ppc'"),
    ],
    ids=["link-error", "cc-names-its-own-arch"],
)
def test_a_failure_not_about_bngsims_arch_says_nothing_of_it(compiler, stderr, monkeypatch):
    """An ordinary link error, or an error about an -arch CC carries itself: the
    line about bngsim's -arch would send the user to the compiler they have."""
    monkeypatch.setattr(cg.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(cg, "_CODEGEN_MACHINE", "arm64")
    monkeypatch.setattr(tc, "_is_macos", lambda: False)
    monkeypatch.setattr(tc, "_linker", lambda compiler: "")
    message = tc._broken_message(compiler, stderr)
    assert stderr in message and "passes -arch" not in message


def test_a_foreign_probe_tries_no_other_sdk(monkeypatch):
    """Another SDK builds the same machine, so none is probed for one that would
    link; the SDK is still named."""
    monkeypatch.setattr(tc, "_is_macos", lambda: True)
    monkeypatch.setattr(tc, "_current_sdk", lambda: ("/x/MacOSX26.sdk", "SDKROOT"))
    monkeypatch.setattr(tc, "_linker", lambda compiler: "")
    monkeypatch.setattr(cg, "_CODEGEN_MACHINE", "x86_64")
    monkeypatch.setattr(tc, "_translated", lambda: True)

    def no_scan(compiler, sdk):
        raise AssertionError("an SDK scan for a library of another machine")

    monkeypatch.setattr(tc, "_sdk_suggestion", no_scan)
    message = tc._broken_message(["cc"], tc._ForeignLibrary("", frozenset({"arm64"})))
    assert "SDK:      /x/MacOSX26.sdk (SDKROOT)" in message
    assert "holds arm64 code" in message and "(the compiler printed nothing)" in message
    assert "under Rosetta 2" in message and "native arm64 Python" in message
