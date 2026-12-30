"""Tests for code-generated ODE RHS (Session 21).

Tests the full pipeline: .net loading → C code generation from the built
model (every codegen build since #803) → compilation → dlopen → CVODE
integration → correctness vs ExprTk baseline.
"""

import contextlib
import os
import re
import shutil
import subprocess
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
from bngsim._codegen import (
    _c_names,
    _rate_law_c,
    compute_model_codegen_hash,
    generate_rhs_from_model,
    prepare_codegen,
    prepare_model_codegen,
)

# Honor BNGSIM_TEST_DATA so this module works under run_tests.sh, which copies
# tests to a temp dir (breaking __file__-relative resolution).
DATA = os.environ.get("BNGSIM_TEST_DATA") or os.path.join(
    os.path.dirname(__file__), "..", "..", "tests", "data"
)


def _model(path):
    import bngsim

    return bngsim.Model.from_net(str(path))


def _rhs_c(path) -> str:
    """The RHS C the .net at *path* compiles to: generated from the built model,
    the one codegen path since #803."""
    return generate_rhs_from_model(_model(path))


@contextlib.contextmanager
def _no_warning():
    """Fail on any warning inside the block (the ``pytest.warns`` negative)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def _so(path) -> str:
    """Compile the .net at *path* the way ``Simulator(codegen=True)`` does."""
    so = prepare_model_codegen(_model(path))
    assert so is not None, f"codegen declined {path}"
    return str(so)


def _c(expr: str, names=("a", "b", "c", "d", "e", "h", "k", "x", "y")) -> str:
    """The generated C for ``expr``, each name in ``names`` read as itself, so
    the expected text reads as the expression does."""
    return _rate_law_c(expr, _c_names({n: n for n in names}, {}, {}, {}))


class TestPowerSpacing:
    """`^` → pow() must not depend on white space (GH #152).

    Spaced operators (``x ^ 2``) are natural in hand-authored functional rate
    laws. The ExprTk interpreter tolerates the spacing, but codegen used to drop
    the base operand when whitespace preceded ``^`` — emitting invalid C of the
    form ``pow(, exponent)`` that failed to compile.
    """

    @pytest.mark.parametrize(
        "tight,spaced",
        [
            ("x^2", "x ^ 2"),
            ("(a+b)^c", "(a+b) ^ c"),
            ("(a/b)^h", "(a/b) ^ h"),
            ("k^h", "k ^ h"),
            ("a^(b^c)", "a ^ (b ^ c)"),
        ],
    )
    def test_spaced_matches_tight(self, tight, spaced):
        out = _c(spaced)
        # The base must survive — no `pow(,` artifact.
        assert "pow(," not in out
        # Spacing around `^` must not change the translation.
        assert out == _c(tight)

    def test_simple_spaced(self):
        assert _c("x ^ 2") == "bngsim_ipow(x, 2)"

    def test_parenthesized_spaced(self):
        assert _c("(a+b) ^ c") == "pow(a+b, c)"

    def test_no_caret_no_pow(self):
        assert _c("k * x / 10") == "k*x/10.0"


class TestPowerChain:
    """An unparenthesised chain ``a^b^c`` is right-associative (GH #555).

    The rewrite used to treat the second ``^`` as applying to the ``pow(...)``
    it had just emitted, found no base there and wrote ``pow(a, b)pow(, c)`` —
    invalid C, so any model with such a chain lost codegen and forward
    sensitivities while the ExprTk interpreter ran it fine as ``a^(b^c)``.
    """

    @pytest.mark.parametrize(
        "expr,want",
        [
            ("a^b^c", "pow(a, pow(b, c))"),
            ("a ^ b ^ c", "pow(a, pow(b, c))"),
            ("a^b^c^d", "pow(a, pow(b, pow(c, d)))"),
            ("(a+b)^c^2", "pow(a+b, bngsim_ipow(c, 2))"),
            ("a^(b)^c", "pow(a, pow(b, c))"),
            ("(a^b)^c", "pow(pow(a, b), c)"),
            ("2e-3^1e-3^2", "pow(2e-3, pow(1e-3, 2.0))"),
            ("exp(a^b^c)", "exp(pow(a, pow(b, c)))"),
            ("a^b^c+d^e", "pow(a, pow(b, c))+pow(d, e)"),
            # ExprTk's unary minus heads the power, a^-b^c == a^(-(b^c)) ...
            ("a^-b^c", "pow(a, -pow(b, c))"),
            # ... and a trailing signed exponent is just a negative operand.
            ("a^b^-c", "pow(a, pow(b, -c))"),
        ],
    )
    def test_chain_is_right_associative(self, expr, want):
        assert _c(expr) == want

    def test_expr_to_c_chain(self):
        from bngsim._codegen import _expr_to_c

        out = _expr_to_c("a^b^c", ["a", "b", "c"], [], [], [])
        assert out == "pow(p[0], pow(p[1], p[2]))"


class TestPowerScientificNotation:
    """A signed exponent must not split the literal (GH #240).

    The string translator's operand scans walked the character class ``alnum .
    _``, which the ``+`` or ``-`` of a scientific-notation exponent is not in —
    so the scan stopped inside the number and took only the digits after the
    sign: ``2.4279e-09^1.6123`` became ``2.4279e-pow(09, 1.6123)``. That is not
    valid C (``exponent has no digits``, and ``09`` is an invalid octal
    constant), so the model lost codegen entirely. The expression tree reads the
    literal as one token, as ExprTk's lexer does.
    """

    @pytest.mark.parametrize(
        "expr,want",
        [
            # base side — the MODEL1108260014 literal that surfaced this
            ("2.4279e-09^1.6123", "pow(2.4279e-09, 1.6123)"),
            ("2.0e-3^2", "pow(2.0e-3, 2.0)"),
            ("2.0E+3^2", "pow(2.0E+3, 2.0)"),
            ("2e+3^2", "pow(2e+3, 2.0)"),
            (".5e-3^2", "pow(.5e-3, 2.0)"),
            # exponent side — the mirror-image scan
            ("x^1e-3", "pow(x, 1e-3)"),
            ("x^1E+3", "pow(x, 1E+3)"),
            ("x^-1e-3", "pow(x, -1e-3)"),
            # both operands at once
            ("1e-2^1e-3", "pow(1e-2, 1e-3)"),
            ("x^1.6123", "pow(x, 1.6123)"),
        ],
    )
    def test_signed_exponent_stays_one_literal(self, expr, want):
        assert _c(expr) == want

    @pytest.mark.parametrize(
        "expr,want",
        [
            # An identifier that merely ends in `e` is not a mantissa: these are
            # a subtraction whose right operand is the base.
            ("k_2e-3^2", "k_2e-pow(3.0, 2.0)"),
            ("a2e-3^2", "a2e-pow(3.0, 2.0)"),
            ("e-3^2", "e-pow(3.0, 2.0)"),
            # Ordinary arithmetic must not be swallowed either.
            ("x+3^2", "x+pow(3.0, 2.0)"),
            ("k-2^2", "k-pow(2.0, 2.0)"),
            ("x^y-3", "pow(x, y)-3.0"),
            # Unsigned exponents were always right; keep them that way.
            ("1.5e3^2", "pow(1.5e3, 2.0)"),
        ],
    )
    def test_does_not_over_reach(self, expr, want):
        assert _c(expr, names=("e", "k", "x", "y", "k_2e", "a2e")) == want

    def test_no_split_literal_artifact_in_output(self):
        """The signature of the bug, as a property of the emitted text."""
        rendered = _c("((x^1.6123)/((x^1.6123)+(2.4279000000000003e-09^1.6123)))")
        # `...e-pow(` on the base side, `1e)` / `1e,` on the exponent side.
        assert "e-pow(" not in rendered and "e+pow(" not in rendered
        assert not re.search(r"[0-9][eE][,)]", rendered)
        assert rendered.count("pow(") == 3

    def test_emitted_c_compiles(self, tmp_path):
        """End to end: the rewrite's output must be a C expression a compiler
        accepts. Pre-fix this was two hard errors, not a wrong number."""
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if cc is None:
            pytest.skip("no C compiler on PATH")
        expr = _c("2.4279e-09^1.6123 + x^1e-3 + x^-1e-3")
        src = tmp_path / "p.c"
        src.write_text(f"#include <math.h>\ndouble f(double x) {{ return {expr}; }}\n")
        proc = subprocess.run(
            [cc, "-c", "-o", str(tmp_path / "p.o"), str(src)],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr


class TestCodeGeneration:
    """Test C code generation for .net models."""

    def test_generates_valid_c(self):
        c_code = _rhs_c(os.path.join(DATA, "simple_decay.net"))
        assert "bngsim_codegen_rhs" in c_code
        assert "#include <math.h>" in c_code
        assert "N_SPECIES 2" in c_code
        assert "p[0]" in c_code  # parameter reference

    def test_null_product_handled(self):
        """Degradation reactions (product index 0) should not
        generate ydot[-1] references."""
        # LV.net has reaction "3 2 0 k3" (W → null)
        lv_path = os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "benchmarks",
            "models",
            "net",
            "ode",
            "LV.net",
        )
        if not os.path.exists(lv_path):
            pytest.skip("LV.net not found")
        c_code = _rhs_c(lv_path)
        # Should NOT contain ydot[-1]
        assert "ydot[-1]" not in c_code

    def test_michaelis_menten_net_emits_tqssa_rate(self):
        """BNG's whitespace MM rate law must not become an unknown zero rate."""
        c_code = _rhs_c(os.path.join(DATA, "mm_tqssa.net"))
        assert "UNKNOWN_PARAM MM" not in c_code
        assert "sqrt(" in c_code
        assert "p[0]" in c_code  # kcat
        assert "p[1]" in c_code  # Km

    def test_model_hash_deterministic(self):
        path = os.path.join(DATA, "simple_decay.net")
        h1 = compute_model_codegen_hash(_model(path))
        h2 = compute_model_codegen_hash(_model(path))
        assert h1 == h2
        assert len(h1) == 16


class TestCompilation:
    """Test compilation of generated C code."""

    def test_compile_simple_decay(self):
        path = os.path.join(DATA, "simple_decay.net")
        so_path = Path(_so(path))
        assert so_path.exists()
        assert so_path.suffix in (".dylib", ".so", ".dll")

    def test_prepare_codegen_rejects_sbml_xml(self, tmp_path):
        xml = tmp_path / "model.xml"
        xml.write_text(
            """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="not_a_net"/>
</sbml>
"""
        )

        with (
            pytest.warns(DeprecationWarning),
            pytest.raises(ValueError, match=r"BioNetGen \.net file"),
        ):
            prepare_codegen(str(xml))

    def test_prepare_codegen_names_why_a_net_file_did_not_load(self, tmp_path):
        """#1498 review: a .net the loader refuses reaches the same ValueError as an
        SBML file. The message had told the caller to pass a .net file; it now says
        the file did not load, and gives the loader's reason."""
        net = Path(DATA, "simple_decay.net").read_text()
        assert net.count("1 1 2 k1") == 1
        bad = tmp_path / "bad.net"
        bad.write_text(net.replace("1 1 2 k1", "1 1 2 k_missing"))
        with (
            pytest.warns(DeprecationWarning),
            pytest.raises(ValueError) as caught,
        ):
            prepare_codegen(str(bad))
        assert "could not load net_path as a BioNetGen .net file" in str(caught.value)
        assert "k_missing" in str(caught.value)
        assert "must point to" not in str(caught.value)

    def test_prepare_codegen_leaves_a_callers_model_as_it_found_it(self):
        """#825 review: with ``model=`` the wrapper compiled the caller's model and
        also derived its analytical Jacobian, which the old path never did. A
        model loaded here still gets one derived (``emit_jac``), so the compiled
        Jacobian rides along; a caller's model is compiled as it stands."""
        import ctypes

        import bngsim

        path = os.path.join(DATA, "saturation.net")  # Functional: derived lazily (GH #145)
        m = bngsim.Model.from_net(path)
        assert not m._core.analytical_jacobian_complete
        with pytest.warns(DeprecationWarning):
            theirs = prepare_codegen(path, model=m)
        assert not m._core.analytical_jacobian_complete
        assert not hasattr(ctypes.CDLL(str(theirs)), "bngsim_codegen_jac")

        with pytest.warns(DeprecationWarning):
            ours = prepare_codegen(path)
        assert hasattr(ctypes.CDLL(str(ours)), "bngsim_codegen_jac")

    def test_prepare_codegen_is_a_deprecated_wrapper_over_the_model_path(self):
        """#803: the public ``prepare_codegen(net_path)`` keeps its signature, warns,
        and compiles the same artifact ``Simulator(codegen=True)`` does -- the built
        model's, not a second reading of the file."""
        path = os.path.join(DATA, "simple_decay.net")
        with pytest.warns(
            DeprecationWarning, match="is deprecated: codegen compiles the built model"
        ):
            wrapped = prepare_codegen(path)
        assert wrapped == Path(_so(path))


class TestSimulatorCodegenRouting:
    """Every model compiles from the built model (#803), whatever ``net_path`` the
    caller passes and whatever file the model came from. GH #101's case -- an
    SBML file passed as ``net_path`` -- is the first row; a model that remembers
    its ``.net`` (``Model.from_net``) and an explicit ``.net`` ``net_path`` are the
    two that used to take the ``.net`` codegen path instead."""

    @pytest.mark.previous_engine
    @pytest.mark.parametrize(
        ("model_net_path", "net_path"),
        [("", "model.xml"), ("model.net", ""), ("model.net", "model.net")],
        ids=["xml-net_path", "from_net-model", "explicit-net_path"],
    )
    def test_every_model_uses_model_codegen(self, monkeypatch, tmp_path, model_net_path, net_path):
        import bngsim
        import bngsim._codegen as codegen_mod

        # This verifies the cc-path routing mechanics by mocking the cc codegen
        # entry points; pin to the default backend so an ambient
        # BNGSIM_CODEGEN_JIT=mir (which routes through the *_source functions)
        # does not bypass the mocks. The MIR routing is covered separately.
        monkeypatch.delenv("BNGSIM_CODEGEN_JIT", raising=False)

        class DummyModel:
            def __init__(self):
                self._core = object()
                self._net_path = str(tmp_path / model_net_path) if model_net_path else ""
                self._codegen_so_path = ""

            def prepare_analytical_jacobian(self):
                # GH #145: the ODE-solve setup warms the analytical Jacobian; this
                # double exercises codegen routing only, so it is a no-op here.
                return False

            def prepare_pole_guards(self):
                # Issue #1339: the ODE-solve setup lists the quotients it watches
                # for a pole; a no-op here for the same reason.
                return 0

        class DummyCvodeSimulator:
            def __init__(self, core):
                self.core = core

        model = DummyModel()
        (tmp_path / "model.xml").write_text("<sbml/>")
        (tmp_path / "model.net").write_text("")
        calls = []

        def fake_prepare_model_codegen(arg):
            calls.append(("model", arg))
            return tmp_path / "model_codegen.so"

        def fake_prepare_codegen(arg):
            calls.append(("net", arg))
            raise AssertionError("no model re-reads its file for codegen (#803)")

        fake_core = types.ModuleType("bngsim._bngsim_core")
        fake_core.CvodeSimulator = DummyCvodeSimulator
        monkeypatch.setitem(sys.modules, "bngsim._bngsim_core", fake_core)
        monkeypatch.setattr(codegen_mod, "prepare_model_codegen", fake_prepare_model_codegen)
        monkeypatch.setattr(codegen_mod, "prepare_codegen", fake_prepare_codegen)

        # A net_path is deprecated and ignored since #803 step 4; passing one
        # still must not route anywhere else.
        expect = pytest.warns(DeprecationWarning, match="net_path") if net_path else _no_warning()
        with expect:
            sim = bngsim.Simulator(
                model,
                method="ode",
                codegen=True,
                net_path=str(tmp_path / net_path) if net_path else "",
            )

        assert calls == [("model", model)]
        assert sim._codegen_so_path == str(tmp_path / "model_codegen.so")
        assert model._codegen_so_path == sim._codegen_so_path


class TestCompileConfig:
    """Timeout/opt-level configuration for compile_rhs (Issue #37)."""

    def test_timeout_default_and_env(self, monkeypatch):
        from bngsim import _codegen as c

        monkeypatch.delenv("BNGSIM_CODEGEN_TIMEOUT", raising=False)
        assert c._resolve_codegen_timeout() == float(c._DEFAULT_CODEGEN_TIMEOUT)

        monkeypatch.setenv("BNGSIM_CODEGEN_TIMEOUT", "120")
        assert c._resolve_codegen_timeout() == 120.0

        # 0 (or negative) disables the timeout.
        monkeypatch.setenv("BNGSIM_CODEGEN_TIMEOUT", "0")
        assert c._resolve_codegen_timeout() is None

        # Garbage falls back to the default rather than raising.
        monkeypatch.setenv("BNGSIM_CODEGEN_TIMEOUT", "soon")
        assert c._resolve_codegen_timeout() == float(c._DEFAULT_CODEGEN_TIMEOUT)

    def test_opt_flag_size_threshold(self, monkeypatch):
        from bngsim import _codegen as c

        monkeypatch.delenv("BNGSIM_CODEGEN_OPT", raising=False)
        small = c._CODEGEN_BIG_SOURCE_BYTES - 1
        big = c._CODEGEN_BIG_SOURCE_BYTES + 1
        huge = c._CODEGEN_HUGE_SOURCE_BYTES + 1
        assert c._resolve_opt_flag("cc", small) == "-O3"
        assert c._resolve_opt_flag("cc", big) == "-O1"
        assert c._resolve_opt_flag("cl", small) == "/O2"
        assert c._resolve_opt_flag("cl", big) == "/O1"
        # GH #111 follow-up: huge sources drop to -O0 so -O1's superlinear
        # compile time can't blow the timeout and fall back to ExprTk.
        assert c._CODEGEN_HUGE_SOURCE_BYTES > c._CODEGEN_BIG_SOURCE_BYTES
        assert c._resolve_opt_flag("cc", huge) == "-O0"
        assert c._resolve_opt_flag("cl", huge) == "/Od"

    def test_opt_flag_env_override(self, monkeypatch):
        from bngsim import _codegen as c

        big = c._CODEGEN_BIG_SOURCE_BYTES + 1
        huge = c._CODEGEN_HUGE_SOURCE_BYTES + 1
        monkeypatch.setenv("BNGSIM_CODEGEN_OPT", "high")
        assert c._resolve_opt_flag("cc", big) == "-O3"
        # "high"/"none" words override the size tier in both directions.
        assert c._resolve_opt_flag("cc", huge) == "-O3"
        monkeypatch.setenv("BNGSIM_CODEGEN_OPT", "none")
        assert c._resolve_opt_flag("cc", 0) == "-O0"
        assert c._resolve_opt_flag("cl", 0) == "/Od"
        monkeypatch.setenv("BNGSIM_CODEGEN_OPT", "low")
        assert c._resolve_opt_flag("cc", 0) == "-O1"
        monkeypatch.setenv("BNGSIM_CODEGEN_OPT", "2")
        assert c._resolve_opt_flag("cc", 0) == "-O2"
        # MSVC has no /O0 or /O3.
        monkeypatch.setenv("BNGSIM_CODEGEN_OPT", "0")
        assert c._resolve_opt_flag("cl", 0) == "/Od"
        monkeypatch.setenv("BNGSIM_CODEGEN_OPT", "3")
        assert c._resolve_opt_flag("cl", 0) == "/O2"
        # Invalid override falls back to size-based default.
        monkeypatch.setenv("BNGSIM_CODEGEN_OPT", "turbo")
        assert c._resolve_opt_flag("cc", big) == "-O1"

    def test_timeout_raises_named_error(self, monkeypatch):
        """A compile timeout surfaces as a RuntimeError naming the env var,
        not a bare TimeoutExpired, and leaves no temp artifacts behind."""
        import subprocess

        from bngsim import _codegen as c

        # The compile runs through _run_compile (GH #166: process-group launch
        # so a timeout reaps the backend grandchildren). It still re-raises
        # TimeoutExpired, which compile_rhs translates to the named RuntimeError.
        def fake_run(cmd, **kwargs):
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout"))

        monkeypatch.setattr(c, "_run_compile", fake_run)
        with pytest.raises(RuntimeError, match="BNGSIM_CODEGEN_TIMEOUT"):
            c.compile_rhs("int main(){return 0;}", "deadbeefcafe0001")

        leftovers = list(c.CACHE_DIR.glob(f"{c._artifact_stem('deadbeefcafe0001')}.*"))
        assert leftovers == [], f"temp artifacts not cleaned up: {leftovers}"

    def test_atomic_install_replaces_into_cache(self, monkeypatch, tmp_path):
        """compile_rhs builds to a process-unique temp then os.replace()s it
        into the cache path; the final .so is the cached name.

        That name is ``rhs_<key>_<hash>`` since issue #363 — the codegen key beside
        the hash, so a sweep can tell a live artifact from an orphaned one — which is
        asserted here through ``_artifact_stem`` *and* spelled out, since this is the
        test that pins the installed name."""
        from bngsim import _codegen as c

        monkeypatch.setattr(c, "CACHE_DIR", tmp_path)
        path = os.path.join(DATA, "simple_decay.net")
        c_source = _rhs_c(path)
        so_path = c.compile_rhs(c_source, "feedfacefeedface")

        stem = c._artifact_stem("feedfacefeedface")
        assert stem == f"rhs_{c._CODEGEN_CACHE_KEY}_feedfacefeedface"
        assert so_path == tmp_path / f"{stem}{so_path.suffix}"
        assert so_path.exists()
        # No temp .c or temp .so left behind.
        assert list(tmp_path.glob(f"{stem}.*.c")) == []

    def test_msvc_sidecars_are_cleaned_up_after_a_successful_compile(self, monkeypatch, tmp_path):
        """lanl/bngsim#362 — ``cl /LD /Fe:<out>`` writes an import library and an
        export file beside the DLL, and the cleanup named only the DLL.

        Unlike the shard/stray-``.c`` leaks of #205 this does not need an interrupted
        compile: on the success path the DLL has already been ``os.replace``d away, so
        its ``unlink`` is a no-op and the pair stays — one per *successful* Windows
        compile, forever, under a name nothing will look at again.

        Driven by a stub that creates the sidecars rather than gated on Windows, so
        the contract is asserted on every platform. A Windows-only test would run on
        one leg of CI and prove nothing about the code path on the others.

        The stub reads the output path out of the command in **both** shapes, which
        is not incidental tidiness: the first draft assumed gcc's ``-o <path>`` and
        died with ``ValueError: '-o' is not in list`` on windows-latest — a test
        about an MSVC leak, failing on MSVC, for hard-coding the other compiler's
        argv. On Windows this now runs against real ``cl``, so the assertion covers
        the sidecars ``cl`` itself writes and not only the stub's.
        """
        from bngsim import _codegen as c

        monkeypatch.setattr(c, "CACHE_DIR", tmp_path)
        real_run = c._run_compile

        def compile_output(cmd):
            """The ``-o``/``/Fe:`` output path, whichever this platform's cc uses."""
            if "-o" in cmd:
                return Path(cmd[cmd.index("-o") + 1])
            fe = next(tok for tok in cmd if tok.startswith("/Fe:"))
            return Path(fe[len("/Fe:") :])

        def run_and_litter(cmd, **kwargs):
            result = real_run(cmd, **kwargs)
            out = compile_output(cmd)
            for suffix in (".lib", ".exp"):
                out.with_suffix(suffix).write_bytes(b"MSVC leftovers")
            return result

        monkeypatch.setattr(c, "_run_compile", run_and_litter)
        so_path = c.compile_rhs(_rhs_c(os.path.join(DATA, "simple_decay.net")), "5111dea0")

        assert so_path.exists(), "the compile itself still has to succeed"
        assert sorted(p.name for p in tmp_path.iterdir()) == [so_path.name]


class TestCorrectness:
    """Test codegen vs ExprTk correctness through CVODE."""

    def _run_comparison(self, net_path, t_end, n_points):
        """Run ExprTk and codegen, return max abs diff."""
        from bngsim._bngsim_core import (
            CvodeSimulator,
            NetworkModel,
            SolverOptions,
            TimeSpec,
        )

        so_path = _so(net_path)

        # ExprTk baseline
        m1 = NetworkModel.from_net(net_path)
        s1 = CvodeSimulator(m1)
        ts = TimeSpec()
        ts.t_start = 0.0
        ts.t_end = t_end
        ts.n_points = n_points
        r1 = s1.run(ts, SolverOptions())

        # Codegen
        m2 = NetworkModel.from_net(net_path)
        s2 = CvodeSimulator(m2)
        opts = SolverOptions()
        opts.codegen_so_path = so_path
        r2 = s2.run(ts, opts)

        sp1 = np.array(r1.species_data)
        sp2 = np.array(r2.species_data)
        return np.max(np.abs(sp1 - sp2)), r1, r2

    def test_simple_decay(self):
        path = os.path.join(DATA, "simple_decay.net")
        max_diff, r1, r2 = self._run_comparison(path, 50.0, 51)
        assert max_diff < 1e-6
        assert r1.solver_stats.n_steps == r2.solver_stats.n_steps

    def test_reversible_binding(self):
        path = os.path.join(DATA, "two_species_reversible.net")
        max_diff, r1, r2 = self._run_comparison(path, 1000.0, 101)
        assert max_diff < 1e-6

    def test_michaelis_menten_tqssa(self):
        path = os.path.join(DATA, "mm_tqssa.net")
        max_diff, r1, r2 = self._run_comparison(path, 20.0, 41)
        assert max_diff < 1e-6

    def test_analytical_solution(self):
        """Codegen matches analytical solution for simple decay."""
        path = os.path.join(DATA, "simple_decay.net")
        so_path = _so(path)

        from bngsim._bngsim_core import (
            CvodeSimulator,
            NetworkModel,
            SolverOptions,
            TimeSpec,
        )

        m = NetworkModel.from_net(path)
        s = CvodeSimulator(m)
        ts = TimeSpec()
        ts.t_start = 0.0
        ts.t_end = 50.0
        ts.n_points = 51
        opts = SolverOptions()
        opts.codegen_so_path = so_path
        r = s.run(ts, opts)

        sp = np.array(r.species_data)
        t = np.array(r.time)
        A_exact = 100 * np.exp(-0.1 * t)
        max_err = np.max(np.abs(sp[:, 0] - A_exact))
        assert max_err < 1e-5, f"max error vs analytical: {max_err}"


class TestExprTkConstructs:
    """Codegen ↔ ExprTk parity for BNGL function-expression constructs that
    used to be mistranslated by ``_translate_expr``.

    Each case writes a tiny .net file with one function-rate reaction whose
    rate constant exercises one ExprTk construct, then asserts that the
    codegen and interpreted ODE paths agree at all output points.

    Most relevant case: ``(int^int)`` (e.g. ``(10^-6)``, ``(2^3)``) — these
    used to silently miscompile to bitwise XOR because both operands are
    int-typed and ``^`` is a valid int operator in C. They were the only
    silent-divergence trigger; every other broken construct caused a noisy
    compile failure that PyBNF's BngsimModel adapter swallowed via its
    try/except fallback to interpreted RHS.
    """

    NET_TEMPLATE = (
        "begin parameters\n"
        "    1 k0 0.1   # Constant\n"
        "    2 K  3.0   # Constant\n"
        "    3 n  2.0   # Constant\n"
        "end parameters\n"
        "begin species\n"
        "    1 A() 10\n"
        "end species\n"
        "begin functions\n"
        "    1 myrate() {expr}\n"
        "end functions\n"
        "begin reactions\n"
        "    1 1 0 myrate #_R1\n"
        "end reactions\n"
        "begin groups\n"
        "    1 A_obs 1\n"
        "end groups\n"
    )

    def _write_net(self, expr, tmp_path):
        net = tmp_path / "probe.net"
        net.write_text(self.NET_TEMPLATE.format(expr=expr))
        return str(net)

    def _compare(self, expr, tmp_path, t_end=5.0, n_points=11):
        from bngsim._bngsim_core import (
            CvodeSimulator,
            NetworkModel,
            SolverOptions,
            TimeSpec,
        )

        net = self._write_net(expr, tmp_path)
        so_path = _so(net)

        ts = TimeSpec()
        ts.t_start = 0.0
        ts.t_end = t_end
        ts.n_points = n_points

        m1 = NetworkModel.from_net(net)
        s1 = CvodeSimulator(m1)
        r1 = s1.run(ts, SolverOptions())

        m2 = NetworkModel.from_net(net)
        s2 = CvodeSimulator(m2)
        opts = SolverOptions()
        opts.codegen_so_path = so_path
        r2 = s2.run(ts, opts)

        sp1 = np.array(r1.species_data)
        sp2 = np.array(r2.species_data)
        return float(np.max(np.abs(sp1 - sp2)))

    @pytest.mark.parametrize(
        "label,expr",
        [
            # The silent miscompile: integer-int caret (10^-6 = -16 as XOR,
            # 1e-6 as ExprTk power) is what caused flagellar_motor.net to
            # diverge by 99.82% on the Motor(state~CW) species.
            ("caret_int_neg", "k0 * A_obs * (10^-6) * 1e6"),
            ("caret_int_pos", "k0 * A_obs * (2^3) / 8.0"),
            # Caret on doubles — used to be a noisy compile failure;
            # should now translate via pow().
            ("caret_obs_int", "k0 * A_obs^2 / 10"),
            ("caret_param_int", "k0 * A_obs * (K^n) / 9.0"),
            # Nested caret inside an exponent (the nfkb.net pattern):
            # ``a^((10^c)+1)``. The outer ^ used to be replaced but the
            # inner one survived untouched.
            ("caret_nested", "k0 * A_obs * (2.0^((1^1)+1)) / 4.0"),
            # Unparenthesised chain (GH #555): used to emit
            # ``pow(2, 3)pow(, 2)``. Right-associative, so 2^3^2 = 2^9 = 512,
            # not (2^3)^2 = 64.
            ("caret_chain", "k0 * A_obs * (2^3^2) / 512.0"),
            ("caret_chain_neg", "k0 * A_obs * (2^-1^2) * 2.0"),
            # if(cond, a, b) — must become C ternary, not the C ``if`` keyword.
            ("if_branch", "k0 * if(A_obs>0, 1.0, 0.0)"),
            # abs(x) — must not become the int-typed C abs(), which truncates
            # a double; it is ExprTk's abs, bngsim_abs (fabs until #1919).
            ("abs_double", "k0 * abs(A_obs - 5.5) / 4.5"),
            # Word-form logical operators must become && / ||.
            ("and_or", "if(A_obs>0 and (k0>0 or K>0), k0, 0)"),
            # ExprTk constants.
            ("pi_const", "k0 * (_pi/3.141592653589793)"),
            ("e_const", "k0 * (_e/2.718281828459045)"),
            # Existing translations that should keep working.
            ("ln_arg", "k0 * ln(A_obs+1) / ln(11)"),
            ("rint_arg", "k0 * rint(A_obs+0.4) / 10"),
        ],
    )
    def test_construct_parity(self, label, expr, tmp_path):
        max_diff = self._compare(expr, tmp_path)
        assert max_diff < 1e-9, (
            f"{label}: codegen ↔ interpreted disagree by {max_diff:.3e} on expr {expr!r}"
        )

    def test_null_reactant_synthesis(self, tmp_path):
        """`0 → product` reactions must not emit y[-1] in the rate term.

        Previously _rate_elementary / _rate_functional iterated all reactant
        indices including 0 (the null reactant marker), producing
        ``rate = k * y[-1]`` — out-of-bounds memory read whose value
        happened to be near 1.0 sometimes but was effectively unbounded.
        """
        from bngsim._bngsim_core import (
            CvodeSimulator,
            NetworkModel,
            SolverOptions,
            TimeSpec,
        )

        net_src = (
            "begin parameters\n"
            "    1 ksyn 1.0   # Constant\n"
            "    2 kdeg 0.1   # Constant\n"
            "end parameters\n"
            "begin species\n"
            "    1 A() 0\n"
            "end species\n"
            "begin functions\n"
            "    1 fsyn() ksyn\n"
            "end functions\n"
            "begin reactions\n"
            "    1 0 1 ksyn #_R1\n"  # elementary synthesis null → A
            "    2 0 1 fsyn #_R2\n"  # functional synthesis null → A
            "    3 1 0 kdeg #_R3\n"  # decay
            "end reactions\n"
            "begin groups\n"
            "    1 A_obs 1\n"
            "end groups\n"
        )
        net = tmp_path / "null_reactant.net"
        net.write_text(net_src)
        so_path = _so(net)

        # Generated C must not contain y[-1].
        assert "y[-1]" not in _rhs_c(net), (
            "codegen emitted y[-1] for a null reactant — out-of-bounds read"
        )

        ts = TimeSpec()
        ts.t_start = 0.0
        ts.t_end = 20.0
        ts.n_points = 21

        m1 = NetworkModel.from_net(str(net))
        r1 = CvodeSimulator(m1).run(ts, SolverOptions())
        m2 = NetworkModel.from_net(str(net))
        opts = SolverOptions()
        opts.codegen_so_path = so_path
        r2 = CvodeSimulator(m2).run(ts, opts)
        sp1 = np.array(r1.species_data)
        sp2 = np.array(r2.species_data)
        assert np.max(np.abs(sp1 - sp2)) < 1e-9


class TestTfunModelCodegen:
    """Codegen ↔ interpreted parity for whole-function ``tfun(...)`` bodies,
    across the three index kinds (implicit time, parameter, explicit time + step
    interpolation), using the canned fixtures under ``bngsim/tests/data``.

    Codegen consumes a built NetworkModel via
    ``codegen_data()`` rather than re-parsing the .net file. Function
    expressions there have already been rewritten to ``tfun_<name>()`` by
    ModelBuilder. Before this work the codegen leaked that rewritten
    identifier into C and the build failed; the fix is to dispatch
    tfun-backed functions through the runtime callback exposed via
    ``data["table_functions"]``.
    """

    @staticmethod
    def _run_parity(net_path, t_end, n_points):
        from bngsim._bngsim_core import (
            CvodeSimulator,
            NetworkModel,
            SolverOptions,
            TimeSpec,
        )
        from bngsim._codegen import prepare_model_codegen

        m_for_codegen = NetworkModel.from_net(net_path)
        so_path = prepare_model_codegen(m_for_codegen)
        assert so_path is not None, "prepare_model_codegen returned None"

        ts = TimeSpec()
        ts.t_start = 0.0
        ts.t_end = t_end
        ts.n_points = n_points

        m1 = NetworkModel.from_net(net_path)
        r1 = CvodeSimulator(m1).run(ts, SolverOptions())
        m2 = NetworkModel.from_net(net_path)
        opts = SolverOptions()
        opts.codegen_so_path = str(so_path)
        r2 = CvodeSimulator(m2).run(ts, opts)

        sp1 = np.array(r1.species_data)
        sp2 = np.array(r2.species_data)
        return float(np.max(np.abs(sp1 - sp2))), str(so_path)

    def test_tfun_time_indexed(self):
        path = os.path.join(DATA, "tfun_time_indexed.net")
        max_diff, so_path = self._run_parity(path, t_end=7.0, n_points=15)
        assert max_diff < 1e-9, f"max diff {max_diff:.3e}"
        # Make sure the rewritten tfun_<name>() identifier didn't leak
        # through into the generated C.
        text = _rhs_c(path)
        assert "tfun_eval" in text
        assert "tfun_cumNcases" not in text
        assert "tfun(" not in text  # raw BNGL tfun must not survive

    def test_tfun_param_indexed(self):
        path = os.path.join(DATA, "tfun_param_indexed.net")
        max_diff, _ = self._run_parity(path, t_end=200.0, n_points=21)
        assert max_diff < 1e-9, f"max diff {max_diff:.3e}"

    def test_tfun_step(self):
        path = os.path.join(DATA, "tfun_step_time_indexed.net")
        max_diff, _ = self._run_parity(path, t_end=3.0, n_points=31)
        assert max_diff < 1e-9, f"max diff {max_diff:.3e}"

    def test_edited_tfun_data_reaches_the_compiled_rhs(self, tmp_path):
        """Editing a referenced .tfun file must reach the next codegen run.

        The compiled RHS calls back into the loaded table (``tfun_eval``) rather
        than baking the data in, so the ``.so`` a cached structural key resolves
        cannot carry stale interpolation data. (The retired ``.net`` path hashed
        the data into its file key to the same end.) Asserted on the numbers:
        ``B' = g(t)*A`` with ``A`` a catalyst at 1, so ``B(2)`` is the integral of
        the table's linear interpolant -- 2 for ``g(t) = t``, 2.5 + 7 = 9.5 once
        the data is edited -- and the interpreter must agree both times.
        """
        import bngsim

        net = tmp_path / "g.net"
        net.write_text(
            "begin parameters\n"
            "    1 k0 0.0\n"
            "end parameters\n"
            "begin functions\n"
            "    1 g()  tfun('g.tfun')\n"
            "end functions\n"
            "begin species\n"
            "    1 A() 1\n"
            "    2 B() 0\n"
            "end species\n"
            "begin reactions\n"
            "    1 1 1,2 g #_R1\n"
            "end reactions\n"
            "begin groups\n"
            "    1 A_tot 1\n"
            "    2 B_tot 2\n"
            "end groups\n"
        )
        tfun_path = tmp_path / "g.tfun"

        def b_at_2(codegen):
            sim = bngsim.Simulator(_model(net), method="ode", codegen=codegen)
            if codegen:
                assert sim._codegen_so_path or sim._codegen_c_source
            r = sim.run(t_span=(0, 2), n_points=3)
            return float(np.asarray(r.species)[-1, list(r.species_names).index("B()")])

        for data, want in (("0 0\n1 1\n2 2\n", 2.0), ("0 0\n1 5\n2 9\n", 9.5)):
            tfun_path.write_text("# time g\n" + data)
            assert b_at_2(True) == pytest.approx(want, rel=1e-5)
            assert b_at_2(False) == pytest.approx(want, rel=1e-5)

    def test_embedded_tfun_every_index_kind_matches_interpreted(self, tmp_path):
        """A tfun nested inside arithmetic reaches codegen as a synthetic
        ``tfun_<table>()`` reference, one table per call. #803 found the model
        path emitting it verbatim — an undeclared C function, so any .net model
        with one failed to compile once .net models were routed here. Every index
        kind, two tables in one function, and a function reading such a function,
        against the interpreter."""
        import bngsim

        def table(name, header, rows):
            (tmp_path / name).write_text(f"# {header}\n" + "".join(f"{x} {y}\n" for x, y in rows))

        table("t_time.tfun", "time f_time", [(0, 0), (1, 1), (2, 4), (3, 9)])
        table("t_param.tfun", "dose f_param", [(0, 1), (10, 2), (20, 3)])
        table("t_obs.tfun", "Xtot f_obs", [(0, 1), (1, 3), (2, 2)])
        table("t_two_a.tfun", "time f_two", [(0, 1), (1, 2), (2, 2), (3, 1)])
        table("t_two_b.tfun", "dose f_two", [(0, 1), (10, 3)])
        net = tmp_path / "embedded.net"
        net.write_text(
            "begin parameters\n"
            "    1 k_scale 10.0\n"
            "    2 dose 5.0\n"
            "end parameters\n"
            "begin functions\n"
            "    1 f_time() (tfun('t_time.tfun',time)+5)/k_scale\n"
            "    2 f_param() 2*tfun('t_param.tfun', dose) - 1\n"
            "    3 f_obs() 1 + tfun('t_obs.tfun', Xtot)\n"
            "    4 f_two() tfun('t_two_a.tfun',time)*tfun('t_two_b.tfun', dose)\n"
            "    5 f_ref() f_time()*2\n"
            "end functions\n"
            "begin species\n"
            "    1 X() 1\n"
            "    2 Y() 0\n"
            "end species\n"
            "begin reactions\n"
            "    1 0 1 f_time #_R1\n"
            "    2 1 2 f_param #_R2\n"
            "    3 2 0 f_obs #_R3\n"
            "    4 0 2 f_two #_R4\n"
            "    5 0 2 f_ref #_R5\n"
            "end reactions\n"
            "begin groups\n"
            "    1 Xtot 1\n"
            "end groups\n"
        )
        src = _rhs_c(net)
        assert src.count("data->tfun_eval(") == 5
        assert not re.search(r"\btfun_\w+\(", src.replace("data->tfun_eval(", "")), src

        def run(codegen):
            sim = bngsim.Simulator(_model(net), method="ode", codegen=codegen)
            r = sim.run(t_span=(0.0, 3.0), n_points=31, rtol=1e-11, atol=1e-13)
            return np.asarray(r.species), np.asarray(r.expressions)

        y_cg, e_cg = run(True)
        y_it, e_it = run(False)
        assert np.abs(y_it).max() > 1.0  # the tables actually moved something
        np.testing.assert_allclose(y_cg, y_it, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(e_cg, e_it, rtol=1e-9, atol=1e-12)

    def test_codegen_data_exposes_table_functions(self):
        """codegen_data() must return a table_functions list aligned with
        the runtime dispatch order."""
        from bngsim._bngsim_core import NetworkModel

        m = NetworkModel.from_net(os.path.join(DATA, "tfun_param_indexed.net"))
        d = m.codegen_data()
        tfs = d["table_functions"]
        assert len(tfs) == 1
        assert tfs[0]["name"] == "response"
        assert tfs[0]["index_kind"] == "parameter"
        # drug_conc is the second parameter (0-based idx 1) in the fixture.
        assert tfs[0]["index_param_idx"] == 1
        assert tfs[0]["index_obs_idx"] == -1


class TestRealisticModels:
    """End-to-end parity check on benchmark .net files that exercise the
    full ExprTk surface (Hill kinetics, BooleanFunction, exp/log, nested
    powers, conditional rate laws).
    """

    # Codegen consumes any .net regardless of how a model would be simulated,
    # so look in both the ode and ssa corpora before the legacy tests/data
    # fallback.
    _BENCH_ROOT = os.path.join(
        os.path.dirname(__file__), "..", "..", "benchmarks", "models", "net"
    )
    BENCH = os.path.join(_BENCH_ROOT, "ode")
    BENCH_ALT_SSA = os.path.join(_BENCH_ROOT, "ssa")

    @pytest.mark.parametrize(
        "name",
        [
            "flagellar_motor.net",  # (10^-6) used to silently XOR
            "Kholodenko_2000.net",  # MAPK_PP^n in denominator
            "oscillatory_system.net",  # if() + Kd^n + NucProt^n
            "gene_expression.net",  # if() + null-reactant synthesis
            "gene_expression_hill.net",  # NP^n / (K^n + NP^n)
            "nfkb.net",  # nested caret: a^((10^b)+1)
            "func_composition.net",  # f-of-f + if(cond&&cond, …)
        ],
    )
    def test_codegen_matches_interpreted(self, name):
        from bngsim._bngsim_core import (
            CvodeSimulator,
            NetworkModel,
            SolverOptions,
            TimeSpec,
        )

        path = os.path.join(self.BENCH, name)
        if not os.path.exists(path):
            ssa_alt = os.path.join(self.BENCH_ALT_SSA, name)
            data_alt = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "data", name)
            if os.path.exists(ssa_alt):
                path = ssa_alt
            elif os.path.exists(data_alt):
                path = data_alt
            else:
                pytest.skip(f"{name} not in benchmarks/models/net/{{ode,ssa}} or tests/data")

        so_path = _so(path)

        ts = TimeSpec()
        ts.t_start = 0.0
        ts.t_end = 10.0
        ts.n_points = 21

        m1 = NetworkModel.from_net(path)
        r1 = CvodeSimulator(m1).run(ts, SolverOptions())
        m2 = NetworkModel.from_net(path)
        opts = SolverOptions()
        opts.codegen_so_path = so_path
        r2 = CvodeSimulator(m2).run(ts, opts)

        sp1 = np.array(r1.species_data)
        sp2 = np.array(r2.species_data)
        # Per-species relative diff; tolerate roundoff at the 1e-7 level
        # but reject the >1% gaps the silent-XOR bug used to produce.
        scale = np.maximum(np.abs(sp1), 1e-30)
        rel = float(np.max(np.abs(sp1 - sp2) / scale))
        assert rel < 1e-6, f"{name}: max rel diff {rel:.3e}"


class TestCodegenRationalLiterals:
    """Integer-literal float-ification in the C translator (codegen v9).

    ExprTk evaluates all arithmetic in ``double`` (``1/2`` == 0.5); C does
    integer division on two integer literals (``1/2`` == 0). The codegen path
    passed ExprTk strings to C verbatim, so any rate law carrying a rational
    constant silently zeroed under codegen. Surfaced by MODEL1112100000
    (1012-species WUSCHEL model): every ``Wus_*`` synthesis used a ``Sigma``
    sigmoid whose leading ``(1/2)`` codegen'd to ``0``, freezing all ``Wus``
    species at their initial value while RoadRunner and the ExprTk RHS grew
    them. The SBML loader auto-enables codegen at >=256 species, so this only
    bit large models.
    """

    def test_integer_literals_are_doubles(self):
        # rational constant → float division (the bug)
        assert _c("(1/2)*x") == "1.0/2.0*x"
        assert _c("3/4") == "3.0/4.0"
        # a constant integer power is ExprTk's repeated multiplication, whose
        # count is a C int (#1802); any other power is pow(), which takes doubles
        assert _c("x^2 + 1") == "bngsim_ipow(x, 2)+1.0"
        assert _c("x^61 + 2^x") == "pow(x, 61.0)+pow(2.0, x)"
        # names and float mantissas are untouched
        assert _c("A_1 + p2 + 1.5", names=("A_1", "p2")) == "A_1+p2+1.5"
        # scientific notation must survive verbatim — float-ifying an exponent
        # digit would produce invalid C like ``2.5E-3.0``
        assert _c("1e9 + 2.5E-3 + 6.022e23") == "1e9+2.5E-3+6.022e23"
        assert _c("a*1E+5 - 7") == "a*1E+5-7.0"

    def test_translate_to_c_rational(self):
        # ((S^2+1)^(1/2)) sigmoid fragment: the (1/2) must become 1.0/2.0,
        # and the species' subscript stays an integer.
        c = _rate_law_c("(1/2)*(S^2+1)^(1/2)", _c_names({}, {"S": "y[5]"}, {}, {}))
        assert "1.0/2.0" in c
        assert "y[5]" in c  # subscript untouched
        assert "(1/2)" not in c

    @staticmethod
    def _sbml_rational_functional(half_literal):
        # ∅ → P with a Functional rate ``half * kprod * (S + 1)``; the ``+1``
        # makes it a sum (not pure mass-action) so it routes Functional, and
        # ``half`` is a rational literal ``1/2``. S is a boundary constant = 4,
        # so the rate is the constant ``half*kprod*5``; with the integer-divide
        # bug ``half`` collapses to 0 and P never moves.
        return f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="rat">
    <listOfCompartments>
      <compartment id="c" size="1" constant="true" spatialDimensions="3"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="P" compartment="c" initialConcentration="0"
               hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="S" compartment="c" initialConcentration="4"
               hasOnlySubstanceUnits="false" boundaryCondition="true" constant="true"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="kprod" value="2" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="syn" reversible="false">
        <listOfProducts>
          <speciesReference species="P" stoichiometry="1" constant="true"/>
        </listOfProducts>
        <listOfModifiers>
          <modifierSpeciesReference species="S"/>
        </listOfModifiers>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><times/>
              {half_literal}
              <ci>kprod</ci>
              <apply><plus/><ci>S</ci><cn type="integer">1</cn></apply>
            </apply>
          </math>
        </kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""

    def test_codegen_rational_rate_matches_interpreted(self):
        """A Functional rate with a ``1/2`` rational gives identical P under the
        codegen and ExprTk RHS, and P actually grows (the bug froze it at 0)."""
        import bngsim
        from bngsim._codegen import prepare_model_codegen

        half = '<cn type="rational"> 1 <sep/> 2 </cn>'
        sbml = self._sbml_rational_functional(half)

        # ExprTk reference
        m_ref = bngsim.Model.from_sbml_string(sbml)
        r_ref = bngsim.Simulator(m_ref, method="ode").run(t_span=(0, 4), n_points=9)
        names = list(r_ref.species_names)
        P_ref = np.asarray(r_ref.species)[:, names.index("P")]

        # Oracle: rate = (1/2)*kprod*(S+1) = 0.5*2*5 = 5 ⇒ P(t) = 5t
        t = np.asarray(r_ref.time)
        np.testing.assert_allclose(P_ref, 5.0 * t, rtol=1e-7, atol=1e-9)
        assert P_ref[-1] > 1.0, "P should grow; rational must not zero the rate"

        # Codegen path forced via prepare_model_codegen
        m_cg = bngsim.Model.from_sbml_string(sbml)
        so = prepare_model_codegen(m_cg)
        assert so is not None
        m_cg._codegen_so_path = str(so)
        r_cg = bngsim.Simulator(m_cg, method="ode").run(t_span=(0, 4), n_points=9)
        P_cg = np.asarray(r_cg.species)[:, list(r_cg.species_names).index("P")]
        np.testing.assert_allclose(P_cg, P_ref, rtol=1e-7, atol=1e-9)

    def test_sbml_codegen_true_with_xml_net_path_uses_model_codegen(self, tmp_path):
        """Regression for GH #101: an SBML XML path passed as ``net_path`` must
        not be parsed as an empty .net model when ``codegen=True`` is requested.
        (Since #803 step 4 nothing reads ``net_path``; it warns and is ignored.)"""
        import bngsim

        half = '<cn type="rational"> 1 <sep/> 2 </cn>'
        sbml = self._sbml_rational_functional(half)
        xml_path = tmp_path / "rat.xml"
        xml_path.write_text(sbml)

        m_ref = bngsim.Model.from_sbml(str(xml_path))
        r_ref = bngsim.Simulator(m_ref, method="ode", codegen=False).run(t_span=(0, 4), n_points=9)

        m_cg = bngsim.Model.from_sbml(str(xml_path))
        with pytest.warns(DeprecationWarning, match="net_path"):
            sim = bngsim.Simulator(
                m_cg,
                method="ode",
                codegen=True,
                net_path=str(xml_path),
            )
        # Codegen wired (the MIR JIT backend stashes the C source instead of a
        # .so; either proves model-based codegen, not empty-.net parsing, ran).
        assert sim._codegen_so_path or sim._codegen_c_source

        r_cg = sim.run(t_span=(0, 4), n_points=9)
        np.testing.assert_allclose(r_cg.species, r_ref.species, rtol=1e-7, atol=1e-9)
