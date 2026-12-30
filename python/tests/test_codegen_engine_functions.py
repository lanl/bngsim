"""Issue #448 — the engine's own functions must reach the generated C as C.

``sign``, ``sgn``, ``clamp``, ``avg`` and ``sum`` are in the engine's reserved
function list (``reserved_names()`` in src/expression.cpp), so a model is
allowed to call them and the interpreter evaluates them. C has none of them.
Before the fix the name went into the generated source unchanged and the
compile failed with "call to undeclared function", which took down an explicit
``codegen=True`` run and every forward sensitivity run of the same model. The
plain interpreted run was fine throughout, so the failure only showed up once a
user asked for speed or for gradients.

Two claims are checked here, and the second is the one that is easy to lose.
The first is that these models now build. The second is that what they compute
is what the interpreter computes, down to the last bit, which is why the
crossed-bounds clamp has a test of its own: it is the one case where the
obvious ``fmin``/``fmax`` spelling gives a different answer, so without it a
later simplification could pass everything else here and still be wrong.
"""

from __future__ import annotations

import contextlib
import io

import bngsim
import numpy as np
import pytest
from bngsim._codegen import CodegenDeclined, _c_names, _rate_law_c

NET = """begin parameters
    1 k       0.1  # Constant
end parameters
begin functions
    1 law() {body}
end functions
begin species
    1 A() {a0}
end species
begin reactions
    1 1 0 law #_R1
end reactions
begin groups
    1 A                    1
end groups
"""


def _model(tmp_path, body: str, a0: float = 5.0):
    p = tmp_path / "m.net"
    p.write_text(NET.format(body=body, a0=a0))
    with contextlib.redirect_stderr(io.StringIO()):
        return bngsim.Model.from_net(str(p))


def _run(tmp_path, body: str, a0: float = 5.0, codegen: bool = False, t_end: float = 2.0):
    m = _model(tmp_path, body, a0)
    with contextlib.redirect_stderr(io.StringIO()):
        return bngsim.Simulator(m, method="ode", codegen=codegen).run(
            t_span=(0.0, t_end), n_points=11
        )


# ── The C printer ────────────────────────────────────────────────────────────


def _c(expr: str, names=("A", "B", "C", "k", "signal", "law")) -> str:
    """The C for ``expr``, each of the model's ``names`` read as itself."""
    return _rate_law_c(expr, _c_names({n: n for n in names}, {}, {}, {}))


@pytest.mark.parametrize(
    "expr, expect",
    [
        ("k*sign(A)", "k*(((A) > 0.0) ? 1.0 : (((A) < 0.0) ? -1.0 : 0.0))"),
        ("sgn(A-3)", "(((A-3.0) > 0.0) ? 1.0 : (((A-3.0) < 0.0) ? -1.0 : 0.0))"),
        ("clamp(1,A,4)", "(((A) < (1.0)) ? (1.0) : (((A) > (4.0)) ? (4.0) : (A)))"),
        ("sum(A,2,3)", "((A) + (2.0) + (3.0))"),
        ("avg(A,2,3)", "(((A) + (2.0) + (3.0)) / 3.0)"),
        ("mod(A-7,3)", "fmod((A-7.0), (3.0))"),
    ],
)
def test_each_engine_call_becomes_c(expr, expect):
    assert _c(expr) == expect


@pytest.mark.parametrize(
    "expr, expect",
    [
        ("law()", "law"),  # a .net calls a model function with empty parens
        ("mod()", "mod"),  # ...one named mod among them, which the engine allows
        ("k*signal", "k*signal"),  # a bare name, no call at all
    ],
)
def test_a_name_of_the_model_s_is_the_model_s(expr, expect):
    assert _c(expr, names=("k", "signal", "law", "mod")) == expect


@pytest.mark.parametrize(
    "expr",
    [
        "mysum(A,2)",  # a call to a function codegen has no C for
        "assign(B)",
        "sign(A,2)",  # an argument count the engine would have rejected
        "clamp(1,A)",
        "mod(A)",
    ],
)
def test_a_call_with_no_c_declines(expr):
    with pytest.raises(CodegenDeclined):
        _c(expr)


def test_a_model_s_symbol_called_as_a_function_declines():
    with pytest.raises(CodegenDeclined, match="called as a function"):
        _c("mod(A)", names=("A", "mod"))


def test_nested_calls_are_written_inside_out():
    """An engine call inside another one, and inside an if(), must be reached."""
    out = _c("sum(sgn(A), avg(B,C))")
    assert "sgn(" not in out
    assert "avg(" not in out
    assert "sum(" not in out
    assert "? 1.0 :" in out and "/ 2.0" in out


# ── The models build, and compute what the interpreter computes ──────────────

# body, initial A, and whether A should grow over the window. The direction is
# asserted so that a case cannot pass by both paths standing still: for sign
# and sgn it is the branch under test that decides it.
CASES = [
    ("k*sign(A-3)", 5.0, False),
    ("k*sign(A-3)", 1.0, True),
    ("k*sgn(A-3)", 5.0, False),
    ("k*sgn(A-3)", 1.0, True),
    ("k*clamp(1,A,4)", 5.0, False),
    ("k*clamp(4,A,1)", 5.0, False),
    ("k*clamp(4,A,1)", 2.0, False),
    ("k*avg(A,2)", 5.0, False),
    ("k*avg(A,2,3,4,5,6)", 5.0, False),
    ("k*sum(A,2)", 5.0, False),
    ("k*sum(A,2,3,4)", 5.0, False),
    ("k*sgn(clamp(1,A,4)-2)*avg(A,sum(A,1))", 5.0, False),
    ("k*if(sum(A,2)>4, sgn(A-3), avg(A,1))", 5.0, False),
    # Issue #869: C has no `mod`, so these failed to compile. ExprTk's is fmod,
    # which keeps the first argument's sign: fmod(-2, 3) is -2 and A grows,
    # where a floored mod's 1 would shrink it.
    ("k*mod(A,3)", 5.0, False),
    ("k*mod(A-7,3)", 5.0, True),
]


@pytest.mark.parametrize("body, a0, grows", CASES, ids=[c[0] for c in CASES])
def test_the_compiled_path_matches_the_interpreter(tmp_path, body, a0, grows):
    interpreted = np.asarray(_run(tmp_path, body, a0, codegen=False).species)[:, 0]
    compiled = np.asarray(_run(tmp_path, body, a0, codegen=True).species)[:, 0]
    # Same arithmetic in the same order, so this is an equality, not a tolerance.
    assert compiled == pytest.approx(interpreted, rel=0, abs=0)
    # …and the model went somewhere, so the equality above is not two flat lines.
    moved = interpreted[-1] - interpreted[0]
    assert (moved > 0) if grows else (moved < 0)


@pytest.mark.parametrize("a0, expect", [(2.0, 4.0), (6.0, 1.0)])
def test_the_crossed_bounds_clamp_follows_the_engine(tmp_path, a0, expect):
    """``clamp(lo, x, hi)`` with lo above hi, which pins the exact spelling.

    The engine returns ``lo`` when ``x < lo`` and ``hi`` when ``x > hi``, tested
    in that order, so with the bounds crossed a low ``x`` gives ``lo`` and a
    high one gives ``hi``. Neither of the two obvious two-call spellings
    reproduces both halves. ``fmax(lo, fmin(x, hi))`` gets the low ``x`` right
    and answers 4 instead of 1 for the high one; ``fmin(hi, fmax(x, lo))`` gets
    the high one right and answers 1 instead of 4 for the low one. So both rows
    below are needed, and both are read off the compiled model rather than off
    the interpreter, because the emitted C is what is under test.

    Crossed bounds are a nonsense model, but ``lo`` and ``hi`` can be fitted
    parameters, and a fit that walks them past each other should not change
    which of the two paths a user is on.
    """
    m = _model(tmp_path, "k*clamp(4,A,1)", a0)
    core = m._core if hasattr(m, "_core") else m
    assert core._eval_functions(0.0, [a0])["law"] / 0.1 == pytest.approx(expect)

    # dA/dt = -law * A at t = 0, so the opening slope reads the clamp back out.
    result = _run(tmp_path, "k*clamp(4,A,1)", a0, codegen=True, t_end=1e-3)
    species = np.asarray(result.species)[:, 0]
    times = np.asarray(result.time)
    slope = (species[1] - species[0]) / (times[1] - times[0])
    assert slope == pytest.approx(-0.1 * expect * a0, rel=1e-3)


# ── The sensitivity run, which is where the issue was reported ───────────────


def test_a_sensitivity_run_beside_a_sign_on_the_state(tmp_path):
    """``sign`` steps where its argument crosses zero, which a run roots on
    (issue #1068), and is flat elsewhere, so its derivative is 0 (issue #1128)
    and the analytic right-hand side is not declined. A + 1 does not reach zero
    here: A = 5 exp(-k t), and dA/dk = -5 t exp(-k t)."""
    m = _model(tmp_path, "k*sign(A+1)")
    run = bngsim.Simulator(m, method="ode", sensitivity_params=["k"]).run(
        t_span=(0.0, 4.0), n_points=9, rtol=1e-10, atol=1e-12
    )
    t = np.asarray(run.time)
    expected = -5.0 * t * np.exp(-0.1 * t)
    np.testing.assert_allclose(np.asarray(run.sensitivities)[:, 0, 0], expected, rtol=1e-6)


@pytest.mark.previous_engine
@pytest.mark.parametrize("body", ["k*sgn(A+1)"])
def test_a_sensitivity_run_beside_a_step_on_the_state_is_refused(tmp_path, body):
    """``sgn`` is ``sign`` to the engine, and its derivative in the state is 0
    as ``sign``'s is (issue #1128), but its derivative in ``k`` is ``sgn(A+1)``
    itself, which no emitter spells. The analytic right-hand side is declined,
    and the run on the difference quotient is refused by name (issue #938),
    where it used to be let through: A + 1 does not reach zero in this model,
    and that is not known before the run."""
    m = _model(tmp_path, body)
    sim = bngsim.Simulator(m, method="ode", sensitivity_params=["k"])
    with pytest.raises(
        bngsim.SensitivityUnsupportedError, match="moves the run across, or may"
    ) as caught:
        sim.run(t_span=(0.0, 4.0), n_points=9)
    assert "(A+1)" in str(caught.value)
    assert m._codegen_sens_decline is not None


# clamp(1,A,4) was here; it is a bend with an analytic sensitivity RHS since
# issue #1227 (test_clamp_bend_sensitivity.py), so it no longer falls back.
@pytest.mark.parametrize("body, c", [("k*avg(A,2)", 0.5), ("k*sum(A,2)", 1.0)])
def test_a_sensitivity_run_builds_and_takes_the_analytic_rhs(tmp_path, body, c):
    """The issue's own case: the rate law failed to compile, so the run never
    got as far as the difference quotient it was meant to fall back to. Since
    issue #1803 it does not fall back at all: ``avg`` and ``sum`` are read as
    the sums they are, and the analytic right-hand side is taken.

    dA/dt = -c k A (A + 2), so A/(A + 2) = R0 e^(-2ckt), A = 2R/(1 - R), and
    dA/dk = -4ct R/(1 - R)^2.
    """
    m = _model(tmp_path, body)
    with contextlib.redirect_stderr(io.StringIO()):
        result = bngsim.Simulator(m, method="ode", sensitivity_params=["k"]).run(
            t_span=(0.0, 4.0), n_points=9, rtol=1e-10, atol=1e-12
        )
    t = np.asarray(result.time)
    r = 5.0 / 7.0 * np.exp(-2 * c * 0.1 * t)
    expected = -4 * c * t * r / (1 - r) ** 2
    np.testing.assert_allclose(np.asarray(result.sensitivities)[:, 0, 0], expected, rtol=1e-6)
    assert m._codegen_sens_decline is None
