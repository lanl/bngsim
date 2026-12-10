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
from bngsim._expr_sympy import parse_to_sympy as _exprtk_to_sympy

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
def test_the_parse_folds_two_numbers_as_fmod(c, fmod, floored):
    k = sp.Symbol("k")
    parsed = _exprtk_to_sympy(f"k*({c})")
    assert parsed is not None
    assert not parsed.atoms(sp.Function) and not parsed.has(sp.Mod)
    assert float(parsed.subs(k, 1.0)) == pytest.approx(fmod, rel=1e-14, abs=0.0)


@pytest.mark.parametrize("law", ["k*(mod(-2.5, 2)+1)", "k*((-2.5 % 2)+1)"])
def test_the_call_and_the_operator_fold_alike(law):
    assert _exprtk_to_sympy(law) == 0.5 * sp.Symbol("k")


def test_a_zero_divisor_is_left_as_the_call():
    """C's fmod(5, 0) is NaN: folded, it would absorb the law around it."""
    parsed = _exprtk_to_sympy("k*(5 % 0)")
    assert parsed is not None
    assert [f.func.__name__ for f in parsed.atoms(sp.Function)] == ["mod"]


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
    k = sp.Symbol("k")
    parsed = _exprtk_to_sympy("k + -7 % 3 * 2")
    assert parsed is not None
    assert float(parsed.subs(k, 0.0)) == -2.0  # (fmod(-7, 3)) * 2
    assert _exprtk_to_sympy("k*2^3 % 5") == _exprtk_to_sympy("mod(k*2^3, 5)")


def test_a_scalar_named_mod_is_not_called(tmp_path):
    """The operator is spelled with a private name, so a model's own ``mod``
    stays its scalar: ``k*mod*((-2.5 % 2)+1)`` is ``0.5*k*mod``."""
    parsed = _exprtk_to_sympy("k*mod*((-2.5 % 2)+1)")
    assert parsed == 0.5 * sp.Symbol("k") * sp.Symbol("mod")
    model = _model(tmp_path, "k*mod*((-2.5 % 2)+1)", more="    2 mod 1.0\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = bngsim.Simulator(model, method="ode", sensitivity_params=["k"]).run(
            sample_times=[0.0, 1.13], rtol=1e-10, atol=1e-12
        )
    column = float(result.sensitivities[-1, 0, 0])
    assert column == pytest.approx(-0.5 * 1.13 * 100 * math.exp(-0.5 * 1.13), rel=1e-6)


def test_a_law_without_the_operator_is_parsed_as_before():
    assert _exprtk_to_sympy("k*A/(Km + A)") == sp.Symbol("k") * sp.Symbol("A") / (
        sp.Symbol("Km") + sp.Symbol("A")
    )


def test_a_law_of_two_numbers_keeps_the_analytic_right_hand_side(tmp_path, caplog):
    """Left an unevaluated call, ``7 % 3`` took the model to CVODES' difference
    quotient: "the derivative w.r.t. k carries the function mod"."""
    import logging

    model = _model(tmp_path, "k*(7 % 3)")
    with caplog.at_level(logging.WARNING, logger="bngsim"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = bngsim.Simulator(model, method="ode", sensitivity_params=["k"]).run(
            sample_times=[0.0, 1.0], rtol=1e-10, atol=1e-12
        )
    assert "difference quotient" not in caplog.text
    assert float(result.sensitivities[-1, 0, 0]) == pytest.approx(-100 * math.exp(-1), rel=1e-6)


# A pulse 0.0005 wide at t = 4, into A from 0: A(10) = 1000*w*sqrt(pi). A run
# that does not stop at its centre steps over it and returns 0.
_PULSE_AREA = 1000 * 0.0005 * math.sqrt(math.pi)
_PULSES = [
    # the centre is a derived parameter: read through sympy's Mod it had a
    # centre, and left an unevaluated call it had none
    ("    1 t0 28\n    2 period 24\n    3 c t0 % period\n", "c"),
    ("    1 b -7\n    2 c (b % 3) + 5\n", "c"),  # fmod(-7, 3) = -1: floored, the stop was at 7
    ("    1 c 4\n", "((7 % 3) + 3)"),
    ("    1 c 4\n", "(mod(7, 3) + 3)"),
    ("    1 c 4\n", "(1 + 3)"),  # the control
]


@pytest.mark.parametrize(("parameters", "centre"), _PULSES)
def test_a_pulse_centred_on_a_mod_is_not_stepped_over(tmp_path, parameters, centre):
    path = tmp_path / "pulse.net"
    path.write_text(
        f"begin parameters\n{parameters}end parameters\n"
        "begin species\n    1 A() 0\nend species\n"
        f"begin functions\n    1 f() 1000*exp(-((time() - {centre})/0.0005)^2)\nend functions\n"
        "begin reactions\n    1 0 1 f #_R1\nend reactions\n",
        encoding="utf-8",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = bngsim.Model.from_net(path)
        result = bngsim.Simulator(model, method="ode").run(sample_times=[0.0, 10.0])
    assert float(result.species[-1, 0]) == pytest.approx(_PULSE_AREA, rel=1e-4)
