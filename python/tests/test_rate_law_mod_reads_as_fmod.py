"""A ``%`` in a rate law is the engine's ``fmod`` in the sensitivity parse too
(issue #1815).

ExprTk's ``%`` on doubles is ``std::fmod``, whose sign follows its first
argument. The parse that builds the sensitivity right-hand side handed the law
to sympy with ``%`` as written, and Python's parser read it as sympy's floored
``Mod``, which folds two numbers at once: ``k*((-2.5 % 2)+1)`` was read as
``2.5*k`` for the engine's ``0.5*k``. The run was right and dA(1)/dk came back
-151.63 for -30.33, with no error.

``python/tests/test_codegen_sens_fd_oracle.py`` holds the same laws against a
central difference (``rate-law-mod-*``).
"""

from __future__ import annotations

import math
import warnings

import bngsim
import pytest
import sympy as sp
from bngsim._jacobian import _exprtk_to_sympy

# (what the law multiplies k by, its value under fmod, its value floored)
CONSTANTS = [
    ("(-2.5 % 2)+1", 0.5, 2.5),
    ("(-7 % 3)+2", 1.0, 4.0),
    ("(7.5 % -2)+1", 2.5, 0.5),
    ("(-2.5 % 2.0)*-1", 0.5, -1.5),
    ("2 - -5 % 3", 4.0, 1.0),
    ("(7 % 3)", 1.0, 1.0),  # both signs positive: the two readings agree
]


def _net(law: str, k: float = 1.0, more: str = "") -> str:
    return (
        f"begin parameters\n    1 k {k!r}\n{more}end parameters\n"
        "begin species\n    1 A() 100\nend species\n"
        f"begin functions\n    1 f() {law}\nend functions\n"
        "begin reactions\n    1 1 0 f #_R1\nend reactions\n"
    )


def _model(tmp_path, law: str, k: float = 1.0, more: str = "") -> bngsim.Model:
    path = tmp_path / "m.net"
    path.write_text(_net(law, k, more), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Model.from_net(path)


@pytest.mark.parametrize(("c", "fmod", "floored"), CONSTANTS)
def test_the_parse_does_not_fold_two_numbers_as_a_floored_mod(c, fmod, floored):
    """The law keeps the call, which the emitters write as ``fmod``: with the
    call replaced by ``math.fmod`` it is the engine's constant times k."""
    k = sp.Symbol("k")
    parsed = _exprtk_to_sympy(f"k*({c})")
    assert parsed is not None
    assert not parsed.has(sp.Mod)
    calls = [f for f in parsed.atoms(sp.Function) if f.func.__name__ == "mod"]
    assert len(calls) == 1
    value = parsed.subs(calls[0], math.fmod(*(float(a) for a in calls[0].args)))
    assert float(value.subs(k, 1.0)) == pytest.approx(fmod, rel=1e-14, abs=0.0)


@pytest.mark.parametrize("method", ["staggered", "simultaneous"])
@pytest.mark.parametrize(("c", "fmod", "floored"), CONSTANTS)
def test_the_column_is_the_closed_form(tmp_path, c, fmod, floored, method):
    """A' = -k*c*A from 100: dA(t)/dk = -c*t*100*exp(-c*k*t), with c the engine's."""
    model = _model(tmp_path, f"k*({c})")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = bngsim.Simulator(
            model, method="ode", sensitivity_params=["k"], sensitivity_method=method
        ).run(sample_times=[0.0, 1.0], rtol=1e-10, atol=1e-12)
    assert float(result.species[-1, 0]) == pytest.approx(100 * math.exp(-fmod), rel=1e-7)
    column = float(result.sensitivities[-1, 0, 0])
    assert column == pytest.approx(-fmod * 100 * math.exp(-fmod), rel=1e-6)


def test_a_symbolic_operand_is_not_simplified_as_a_floored_mod():
    """sympy rewrites ``Mod(p + 2, 2)`` to ``Mod(p, 2)``, which fmod is not for
    a negative p: fmod(-0.5 + 2, 2) = 1.5 and fmod(-0.5, 2) = -0.5."""
    parsed = _exprtk_to_sympy("k*((p + 2) % 2)")
    assert parsed is not None
    assert not parsed.has(sp.Mod)
    calls = [f for f in parsed.atoms(sp.Function) if f.func.__name__ == "mod"]
    assert len(calls) == 1
    assert calls[0].args == (sp.Symbol("p") + 2, 2)


@pytest.mark.parametrize("law", ["k*((p + 2) % 2)", "k*(mod(p + 2, 2))"])
def test_the_operator_and_the_call_give_one_column(tmp_path, law):
    """p = -0.5: the factor is fmod(1.5, 2) = 1.5 either way."""
    model = _model(tmp_path, law, more="    2 p -0.5\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = bngsim.Simulator(model, method="ode", sensitivity_params=["k"]).run(
            sample_times=[0.0, 1.0], rtol=1e-10, atol=1e-12
        )
    column = float(result.sensitivities[-1, 0, 0])
    assert column == pytest.approx(-1.5 * 100 * math.exp(-1.5), rel=1e-6)


def test_the_operator_binds_as_exprtk_binds_it():
    """``%`` binds like ``*``, from the left, and tighter than ``+``."""
    parsed = _exprtk_to_sympy("k + -7 % 3 * 2")
    assert parsed is not None
    calls = [f for f in parsed.atoms(sp.Function) if f.func.__name__ == "mod"]
    assert [c.args for c in calls] == [(-7, 3)]
    assert parsed == sp.Symbol("k") + 2 * calls[0]


def test_a_law_that_reads_a_scalar_named_mod_keeps_the_operator():
    """Spelled as a call, ``%`` would call the model's own ``mod``."""
    parsed = _exprtk_to_sympy("k*mod + (A % 2)")
    assert parsed is not None
    assert sp.Symbol("mod") in parsed.free_symbols


def test_a_law_without_the_operator_is_parsed_as_before():
    assert _exprtk_to_sympy("k*A/(Km + A)") == sp.Symbol("k") * sp.Symbol("A") / (
        sp.Symbol("Km") + sp.Symbol("A")
    )
