"""A pole of a quotient inside an ``if`` branch is watched (issue #2248).

``X' = 10·X/(1 + X) - 1e-6`` from X = 0 reaches the pole at X = -1 by
t* = 1.5118 and ends there (issue #1339). Written inside a branch,
``piecewise(10*X/(1 + X), time < 100, 0) - 1e-6``, the quotient was not
listed, since whether it feeds the rate turns on a condition the watch did not
read, and the run stepped across the pole and returned X(3) = -1.4e7 with no
error.

The watch's programs now say an ordering of two values (``< <= > >=``), an
``and``, ``or`` or ``not`` of those, and an ``if`` on one. A rate law is read
with its ``if`` as written, so it grows without bound at a denominator's zero
only where the branch that holds the quotient is the one taken; and a quotient
in a branch is listed with a numerator that is 0 wherever the branch is not
taken, for the engine's reading of the numerator where a rate tells it
nothing.

Oracles: the refusal of the same law written with no ``if``; the quadrature's
t*; and, for a branch that is not taken where the denominator is 0, the run
with no watch at all, to the bit.
"""

from __future__ import annotations

import re

import bngsim
import numpy as np
import pytest
from bngsim._pole_guards import pole_guards

LAW = "k*X/(1 + X)"
T_STAR = 1.5118  # test_pole_crossing.py's quadrature
TOL = {"rtol": 1e-6, "atol": 1e-9}
GT, GE, GATE = 19, 20, 21  # PoleGuardOp::Gt, Ge, Gate

_needs_klu = pytest.mark.skipif(not bngsim.HAS_KLU, reason="KLU not compiled")

PATHS = [
    pytest.param({"jacobian": "fd", "codegen": False}, id="fd-interpreted"),
    pytest.param({"jacobian": "analytical", "codegen": False}, id="analytical-interpreted"),
    pytest.param({"jacobian": "fd"}, id="fd"),
    pytest.param({}, id="auto"),
    pytest.param({"force_sparse_linear_solver": True}, id="klu-auto", marks=_needs_klu),
]

# The issue's law in a branch that is the one taken all the way to the pole.
TAKEN = [
    pytest.param(f"piecewise({LAW}, time < 100, 0)", id="the-issue"),
    pytest.param(f"piecewise(0, time > 100, {LAW})", id="the-other-branch"),
    pytest.param(f"piecewise({LAW}, time <= 100, 0)", id="at-or-below"),
    pytest.param(f"piecewise({LAW}, 100 >= time, 0)", id="at-or-above"),
    pytest.param(f"piecewise({LAW}, X > -5, 0)", id="on-the-state"),
    pytest.param(f"piecewise({LAW}, (time < 100) && (X > -5), 0)", id="and"),
    pytest.param(f"piecewise({LAW}, (time > 100) || (X > -5), 0)", id="or"),
    pytest.param(f"piecewise(0, !(time < 100), {LAW})", id="not"),
    pytest.param(f"piecewise(piecewise({LAW}, X > -5, 0), time < 100, 0)", id="nested"),
    # The loader writes xor out as and, or and not.
    pytest.param(f"piecewise({LAW}, xor(time < 100, X > 0), 0)", id="xor"),
    pytest.param("piecewise(k/(1 + X), time < 100, 0)*X", id="a-factor-outside"),
    pytest.param(f"piecewise({LAW}, time < 100, 0)*(1 + 0.5*tanh(X))", id="beside-no-program"),
]


def _model(rate: str, extra: str = "") -> bngsim.Model:
    return bngsim.Model.from_antimony_string(
        f"species X = 0\nk = 10; s = 1e-6\n{extra}R1: -> X; {rate}\n"
    )


def _refusal_time(err: BaseException) -> float:
    m = re.search(r"refused at t=([-+0-9.eE]+)", str(err))
    assert m, str(err)
    return float(m.group(1))


def _refused(model: bngsim.Model, t_end: float = 3.0, **kw) -> float:
    with pytest.raises(bngsim.SimulationError) as info:
        bngsim.Simulator(model, "ode", **kw).run(t_span=(0.0, t_end), n_points=31, **TOL)
    assert info.value.code == "solver.pole_crossed", str(info.value)
    assert "'R1'" in str(info.value) and "1+X" in str(info.value), str(info.value)
    return _refusal_time(info.value)


def _unwatched(model: bngsim.Model) -> bngsim.Model:
    model.prepare_pole_guards()
    model._core.set_pole_guards([])
    return model


def _species(model: bngsim.Model, t_end: float = 3.0) -> np.ndarray:
    r = bngsim.Simulator(model, "ode").run(t_span=(0.0, t_end), n_points=31, **TOL)
    return np.asarray(r.species)


# --- the issue ---------------------------------------------------------------


@pytest.mark.parametrize("kw", PATHS)
def test_the_issue_model_is_refused_at_the_pole_on_every_path(kw):
    at = _refused(_model(f"piecewise({LAW}, time < 100, 0) - s"), **kw)
    assert at == pytest.approx(T_STAR, abs=5e-3)


@pytest.mark.parametrize("rate", TAKEN)
def test_a_branch_that_is_taken_is_refused_where_the_bare_law_is(rate):
    bare = _refused(_model(f"{LAW} - s"))
    assert _refused(_model(f"{rate} - s")) == pytest.approx(bare, abs=0.4)
    if "tanh" not in rate:
        assert _refused(_model(f"{rate} - s")) == pytest.approx(bare, abs=1e-6)


def test_without_the_watch_the_run_steps_across():
    # The control: with no guard the run returns rows past t*, far below -1.
    x = _species(_unwatched(_model(f"piecewise({LAW}, time < 100, 0) - s")))
    assert x[-1, 0] < -1e3


def test_through_a_function_and_an_assignment_rule():
    """The branch may be in the rate and the quotient in what it calls, or
    the branch in a rule the rate reads."""
    called = _model("piecewise(f(X), time < 100, 0) - s", "function f(x)\n  10*x/(1 + x)\nend\n")
    ruled = _model("g - s", f"g := piecewise({LAW}, time < 100, 0)\n")
    bare = _refused(_model(f"{LAW} - s"))
    assert _refused(called) == pytest.approx(bare, abs=1e-6)
    with pytest.raises(bngsim.SimulationError) as info:
        bngsim.Simulator(ruled, "ode").run(t_span=(0.0, 3.0), n_points=31, **TOL)
    assert info.value.code == "solver.pole_crossed"
    assert _refusal_time(info.value) == pytest.approx(bare, abs=1e-6)


# --- a branch that is not taken ----------------------------------------------


@pytest.mark.parametrize(
    "rate",
    [
        # Switched off before the pole: X stops at -0.0023.
        f"piecewise({LAW}, time < 1, 0) - s",
        # X falls through -1 at t = 1 with the branch not taken.
        f"piecewise({LAW}, time > 5, 0) - 1",
        f"piecewise(0, time <= 5, {LAW}) - 1",
        f"piecewise({LAW}, (time > 5) && (X > -9), 0) - 1",
        f"piecewise(piecewise({LAW}, time > 5, 0), X < 7, 0) - 1",
    ],
)
def test_a_zero_of_the_denominator_in_a_branch_not_taken_is_no_pole(rate):
    model = _model(rate)
    assert model.prepare_pole_guards() == 1
    watched = _species(model)
    np.testing.assert_array_equal(watched, _species(_unwatched(_model(rate))))
    if "- 1" in rate:
        assert watched[-1, 0] == pytest.approx(-3.0, abs=1e-5)  # X' = -1


def test_the_same_branch_is_refused_once_it_is_taken():
    """X' = -1 to t = 5, where X = -5 and the branch comes on: X then rises
    to the pole at -1 from below, and the run ends there."""
    at = _refused(_model(f"piecewise({LAW}, time > 5, 0) - 1"), t_end=8.0)
    assert 5.0 < at < 6.0


# --- what is listed ----------------------------------------------------------


@pytest.mark.parametrize(
    ("rate", "listed"),
    [
        (f"piecewise({LAW}, time < 100, 0)", 1),
        (f"piecewise({LAW}, X > 0, k/(2 + X))", 2),
        # ExprTk holds two values equal within a tolerance of its own.
        (f"piecewise({LAW}, time == 100, 0)", 0),
        (f"piecewise({LAW}, time != 100, 0)", 0),
        # A value read as a truth.
        (f"piecewise({LAW}, X, 0)", 0),
        # A quotient in the condition itself.
        ("piecewise(1, 1/(1 + X) > 0, 0)", 0),
        # A denominator or a numerator that jumps has no zero to find.
        ("k/(1 + X*piecewise(1, time < 1, 2))", 0),
        ("piecewise(1, time < 1, 2)/(1 + X)", 0),
    ],
)
def test_the_quotients_listed(rate, listed):
    assert _model(f"{rate} - s").prepare_pole_guards() == listed


def test_a_branch_quotients_numerator_is_gated_by_its_conditions():
    (guard,) = pole_guards(_model(f"piecewise(piecewise({LAW}, X > -5, 0), time < 100, 0)")._core)
    kinds = [op[0] for op in guard.numerator]
    assert kinds[-1] == GATE and kinds.count(GT) == 2
    assert not {GT, GE, GATE} & {op[0] for op in guard.denominator}
    (rate,) = guard.rates
    assert [op[0] for op in rate].count(GATE) == 4  # two ifs, two branches each
    (bare,) = pole_guards(_model(LAW)._core)
    assert not {GT, GE, GATE} & {op[0] for op in bare.numerator + bare.rates[0]}


# --- the engine's reading of a gated numerator -------------------------------

# X' = -1 from 0: the denominator 1 + X is 0 at t = 1. With no rate to read,
# the engine reads the numerator there.
_ONE, _TIME, _X = (0, 0, 1.0), (16, 0, 0.0), (2, 0, 0.0)
_DEN = [_ONE, _X, (4, 0, 0.0)]


def _gated_run(truth: list) -> np.ndarray:
    model = bngsim.Model.from_antimony_string("species X = 0\nR1: -> X; -1\n")
    model.prepare_pole_guards()
    numerator = [*truth, _ONE, (GATE, 0, 0.0)]
    model._core.set_pole_guards([(numerator, _DEN, "'R1'", "1/(1+X)", "1+X", [])])
    return _species(model)


@pytest.mark.parametrize(
    ("truth", "holds"),
    [
        ([_TIME, (0, 0, 5.0), (GT, 0, 0.0)], False),  # time > 5
        ([(0, 0, 5.0), _TIME, (GT, 0, 0.0)], True),  # 5 > time
        ([_TIME, (0, 0, 1.0), (GE, 0, 0.0)], None),  # time >= 1: turns at the zero
        ([_X, (0, 0, -1.0), (GT, 0, 0.0)], None),  # X > -1: turns at the zero
        ([(0, 0, -1.0), _X, (GE, 0, 0.0)], None),
        ([_X, (0, 0, -2.0), (GE, 0, 0.0)], True),
        ([_X, (0, 0, -0.5), (GE, 0, 0.0)], False),
    ],
)
def test_the_numerator_counts_where_its_truth_holds_over_the_tolerances(truth, holds):
    """Refused where the truth holds at the zero, not where it fails, and not
    where it turns there: the numerator has then no sign the run resolves."""
    if holds:
        with pytest.raises(bngsim.SimulationError) as info:
            _gated_run(truth)
        assert info.value.code == "solver.pole_crossed"
        # The law itself is -1: nothing shortens the step that crosses t = 1.
        assert 1.0 <= _refusal_time(info.value) <= 3.0
    else:
        assert _gated_run(truth)[-1, 0] == pytest.approx(-3.0, abs=1e-5)


def test_a_gate_leaves_the_branch_not_taken_unread():
    """The value under a gate that is shut may be a NaN: sqrt(X) below 0."""
    shut = [_TIME, (0, 0, 5.0), (GT, 0, 0.0)]
    model = bngsim.Model.from_antimony_string("species X = 0\nR1: -> X; -1\n")
    model.prepare_pole_guards()
    numerator = [*shut, _X, (12, 0, 0.0), (GATE, 0, 0.0)]
    model._core.set_pole_guards([(numerator, _DEN, "'R1'", "a", "1+X", [])])
    assert _species(model)[-1, 0] == pytest.approx(-3.0, abs=1e-5)


def test_the_engine_refuses_a_program_it_cannot_read():
    model = bngsim.Model.from_antimony_string("species X = 0\nR1: -> X; -1\n")
    for bad in ([_ONE, (GT, 0, 0.0)], [_ONE, (GATE, 0, 0.0)], [_ONE, _ONE, (22, 0, 0.0)]):
        with pytest.raises(ValueError, match="not a program over this model"):
            model._core.set_pole_guards([(bad, _DEN, "'R1'", "a", "b", [])])
