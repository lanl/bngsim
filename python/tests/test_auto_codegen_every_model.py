"""Issue #2167: ``Simulator(codegen=None)`` compiles every ODE model.

It compiled only models of ``BNGSIM_CODEGEN_THRESHOLD`` (256) species or more,
on the reading that the interpreter is faster below that. On 41 benchmark models
of 4 to 149 species a compiled run re-runs in 0.64x the interpreted one's time
(geometric mean), and faster on 40 of them, so the threshold is 0 by default now.
A model of any size compiles with ``cc`` where a C toolchain builds (or its
library is cached). Without one, the fallback of #1852 to the MIR JIT stays at
256 species or more, since MIR compiles again for every solver it makes; smaller
models run on the interpreter there. ``BNGSIM_CODEGEN_THRESHOLD`` sets both
sizes, ``BNGSIM_CODEGEN_THRESHOLD=256`` restores the old default, and
``codegen=False`` and ``BNGSIM_NO_CODEGEN`` still run the interpreter.

The models here are a few species, far below the old threshold, and nothing here
sets the threshold except where a test says so.
"""

from __future__ import annotations

import logging
import shutil

import bngsim
import bngsim._codegen as cg
import bngsim._codegen_toolchain as tc
import bngsim._simulator as simmod
import numpy as np
import pytest
from bngsim._bngsim_core import ModelBuilder

needs_mir = pytest.mark.skipif(
    not bngsim.HAS_MIR, reason="runs MIR: skipped without the MIR backend"
)


def _compiler_present() -> bool:
    try:
        return shutil.which(cg._find_c_compiler()[0]) is not None
    except Exception:
        return False


needs_cc = pytest.mark.skipif(not _compiler_present(), reason="no C compiler available")


@pytest.fixture
def clean(monkeypatch, tmp_path):
    """A fresh codegen cache, no toolchain verdicts, no failure memo, and no
    setting that picks a backend or a threshold."""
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


def _chain(n: int) -> bngsim.Model:
    """X1 -> X2 -> ... -> Xn at rate k, from X1(0) = 100."""
    b = ModelBuilder()
    b.add_parameter("k", 0.3, "", False)
    for i in range(n):
        b.add_species(f"X{i + 1}", 100.0 if i == 0 else 0.0, False, 1.0)
    for i in range(n - 1):
        b.add_reaction([i], [i + 1], "elementary", "k", 1.0, True)
    return bngsim.Model(_core=b.build())


def _run(sim: bngsim.Simulator):
    return sim.run(t_span=(0, 10), n_points=11, rtol=1e-10, atol=1e-10)


def test_the_default_threshold_is_zero(clean, monkeypatch):
    assert simmod._CODEGEN_THRESHOLD_DEFAULT == 0
    assert simmod._auto_codegen_threshold() == 0
    monkeypatch.setenv("BNGSIM_CODEGEN_THRESHOLD", "256")
    assert simmod._auto_codegen_threshold() == 256


@needs_cc
def test_a_small_model_compiles_with_cc_by_default(clean):
    model = _chain(2)
    sim = bngsim.Simulator(model, method="ode")
    assert sim.codegen_backend == "cc"
    assert sim.last_codegen_sec > 0.0
    compiled = _run(sim)
    interpreted = _run(bngsim.Simulator(_chain(2), method="ode", codegen=False))
    np.testing.assert_allclose(compiled.species, interpreted.species, rtol=1e-7, atol=1e-9)
    # The library is the model's own and cached, so a second load builds nothing.
    again = bngsim.Simulator(_chain(2), method="ode")
    assert again.codegen_backend == "cc"
    assert again.codegen_cache_hit is True


@needs_cc
def test_the_old_threshold_restores_the_interpreter(clean, monkeypatch):
    monkeypatch.setenv("BNGSIM_CODEGEN_THRESHOLD", "256")
    sim = bngsim.Simulator(_chain(2), method="ode")
    assert sim.codegen_backend == "exprtk"
    assert sim.last_codegen_sec == 0.0


@needs_cc
@pytest.mark.parametrize(("threshold", "backend"), [("3", "cc"), ("4", "exprtk")])
def test_the_threshold_counts_species_at_or_above(clean, monkeypatch, threshold, backend):
    monkeypatch.setenv("BNGSIM_CODEGEN_THRESHOLD", threshold)
    assert bngsim.Simulator(_chain(3), method="ode").codegen_backend == backend


@needs_cc
def test_codegen_false_and_no_codegen_still_interpret(clean, monkeypatch):
    assert bngsim.Simulator(_chain(2), method="ode", codegen=False).codegen_backend == "exprtk"
    monkeypatch.setenv("BNGSIM_NO_CODEGEN", "1")
    assert bngsim.Simulator(_chain(2), method="ode").codegen_backend == "exprtk"


@needs_mir
@pytest.mark.parametrize("strict", ["", "1"])
def test_no_compiler_falls_back_to_mir_at_256_species(no_compiler, monkeypatch, strict):
    """Without a C toolchain the fallback to MIR stays at 256 species or more: MIR
    keeps no compiled code past the solver that made it, so on a small model every
    batch row, scan point and steady state would compile again. A smaller model
    runs on the interpreter, as before. A toolchain that cannot build is not a
    failed build where MIR could, so strict mode lets either stand."""
    if strict:
        monkeypatch.setenv("BNGSIM_CODEGEN_STRICT", strict)
    small = bngsim.Simulator(_chain(2), method="ode")
    assert small.codegen_backend == "exprtk"
    np.testing.assert_allclose(_run(small).species[-1, 0], 100.0 * np.exp(-3.0), rtol=1e-7)
    large = bngsim.Simulator(_chain(256), method="ode")
    assert large.codegen_backend == "mir"


@needs_mir
def test_the_threshold_set_also_sets_the_mir_fallback(no_compiler, monkeypatch):
    monkeypatch.setenv("BNGSIM_CODEGEN_THRESHOLD", "0")
    sim = bngsim.Simulator(_chain(2), method="ode")
    assert sim.codegen_backend == "mir"
    res = _run(sim)
    np.testing.assert_allclose(res.species[-1, 0], 100.0 * np.exp(-3.0), rtol=1e-7)


@needs_mir
def test_an_explicit_mir_is_held_to_the_same_size(clean, monkeypatch):
    """``BNGSIM_CODEGEN_JIT=mir`` compiles at 256 species or more, as it did under
    0.19.0's threshold, since it compiles again for every solver it makes; a
    threshold that is set lowers it."""
    monkeypatch.setenv("BNGSIM_CODEGEN_JIT", "mir")
    assert bngsim.Simulator(_chain(2), method="ode").codegen_backend == "exprtk"
    assert bngsim.Simulator(_chain(256), method="ode").codegen_backend == "mir"
    monkeypatch.setenv("BNGSIM_CODEGEN_THRESHOLD", "1")
    assert bngsim.Simulator(_chain(2), method="ode").codegen_backend == "mir"


@pytest.mark.parametrize(
    ("value", "said"), [("0.1", False), (" 0 ", False), ("off", True), ("2", True)]
)
def test_an_unreadable_lu_fill_setting_is_said_once(clean, monkeypatch, caplog, value, said):
    import bngsim._simulator as sm

    monkeypatch.setattr(sm, "_LU_FILL_SETTINGS_WARNED", set())
    monkeypatch.setenv("BNGSIM_SPARSE_LU_FILL_MAX", value)
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        for _ in range(2):
            bngsim.Simulator(_chain(2), method="ode", codegen=False)
    notes = [r for r in caplog.records if "BNGSIM_SPARSE_LU_FILL_MAX" in r.getMessage()]
    assert len(notes) == (1 if said else 0)


def test_the_mir_fallback_threshold_is_256(clean, monkeypatch):
    assert simmod._MIR_FALLBACK_THRESHOLD_DEFAULT == 256
    assert simmod._mir_fallback_threshold() == 256
    monkeypatch.setenv("BNGSIM_CODEGEN_THRESHOLD", "10")
    assert simmod._mir_fallback_threshold() == 10


def test_no_compiler_and_no_mir_runs_interpreted_and_says_so_once(
    no_compiler, monkeypatch, caplog
):
    """With neither (``BNGSIM_CODEGEN_JIT=cc`` rules MIR out), every model runs
    on the interpreter, and the toolchain's verdict is logged once, not once a
    model."""
    monkeypatch.setenv("BNGSIM_CODEGEN_JIT", "cc")
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        for n in (2, 3, 4):
            sim = bngsim.Simulator(_chain(n), method="ode")
            assert sim.codegen_backend == "exprtk"
            _run(sim)
    said = [
        r for r in caplog.records if r.levelno >= logging.WARNING and "compiler" in r.getMessage()
    ]
    assert len(said) == 1, [r.getMessage() for r in said]


def test_a_model_whose_own_build_fails_runs_interpreted(clean, monkeypatch):
    """A model's own failed build (here its source generation) falls back to the
    interpreter and is remembered, as at 256 species and more before."""
    calls: list[int] = []

    def fails(model, **kwargs):
        calls.append(1)
        raise ValueError("source generation failed")

    monkeypatch.setattr(cg, "generate_combined_from_model", fails)
    model = _chain(2)
    for _ in range(3):
        assert bngsim.Simulator(model, method="ode").codegen_backend == "exprtk"
    assert calls == [1]


def test_a_model_whose_own_build_fails_raises_under_strict(clean, monkeypatch):
    monkeypatch.setenv("BNGSIM_CODEGEN_STRICT", "1")

    def fails(model, **kwargs):
        raise ValueError("source generation failed")

    monkeypatch.setattr(cg, "generate_combined_from_model", fails)
    with pytest.raises(bngsim.CodegenBuildError, match="source generation failed"):
        bngsim.Simulator(_chain(2), method="ode")
