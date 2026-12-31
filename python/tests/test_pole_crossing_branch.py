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
    # The condition's two sides are equal, and exactly: a species at 0, a
    # parameter at its bound. The truth is then known, not in doubt.
    pytest.param(f"piecewise({LAW}, Y <= 0, 0)", id="a-tie-on-a-species"),
    pytest.param(f"piecewise({LAW}, Y >= 0, 0)", id="a-tie-at-or-above"),
    pytest.param(f"piecewise(0, Y > 0, {LAW})", id="a-tie-in-the-other-branch"),
    pytest.param(f"piecewise({LAW}, k >= 10, 0)", id="a-tie-on-a-parameter"),
    pytest.param(f"piecewise({LAW}, k == 10, 0)", id="equal"),
    pytest.param(f"piecewise(0, k != 10, {LAW})", id="not-equal"),
    # An if or a comparison in the numerator, as a stimulus times the law parses.
    pytest.param(f"piecewise(2, time < 100, 2)*{LAW}/2", id="a-stimulus-in-the-numerator"),
    pytest.param(f"(time < 100)*{LAW}", id="a-comparison-in-the-numerator"),
    pytest.param("piecewise(k*X, time < 100, 0)/(1 + X)", id="an-if-as-the-numerator"),
    pytest.param(f"piecewise({LAW}, time < 100, 0)*(1 + 0.5*tanh(X))", id="beside-no-program"),
    # A term that is 0 there shuts nothing: only a factor gates the rate.
    pytest.param(f"{LAW} + piecewise(0, time < 100, 5)", id="beside-a-term-that-is-0"),
]


def _model(rate: str, extra: str = "") -> bngsim.Model:
    return bngsim.Model.from_antimony_string(
        f"species X = 0; species Y = 0\nk = 10; s = 1e-6\n{extra}R1: -> X; {rate}\n"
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
        # The steps differ with the switch's own roots, and the time with them.
        assert _refused(_model(f"{rate} - s")) == pytest.approx(bare, abs=1e-4)


@pytest.mark.previous_engine
def test_without_the_watch_the_run_steps_across():
    # The control: with no guard the run returns rows past t*, where there is no solution. Which
    # values it lands on past the pole at X = -1 means nothing.
    x = _species(_unwatched(_model(f"piecewise({LAW}, time < 100, 0) - s")))
    assert abs(x[-1, 0]) > 1.0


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
        f"piecewise({LAW}, k == 5, 0) - 1",  # k is 10: above is not equal
    ],
)
def test_a_zero_of_the_denominator_in_a_branch_not_taken_is_no_pole(rate):
    model = _model(rate)
    assert model.prepare_pole_guards() == 1
    watched = _species(model)
    np.testing.assert_array_equal(watched, _species(_unwatched(_model(rate))))
    if "- 1" in rate:
        assert watched[-1, 0] == pytest.approx(-3.0, abs=1e-5)  # X' = -1


# X' = <law> - s - 5*max(time - 0.5, 0): the law is off from t = 0.5, and the
# second reaction takes X through -1 near t = 1.13, to X(3) = -15.625.
_OFF_AT_HALF = [
    "(time < 0.5)*k*X/(1 + X)",
    "k*X*(time < 0.5)/(1 + X)",
    "k*X/(1 + X)*(time < 0.5)",
    "(1 - (time >= 0.5))*k*X/(1 + X)",
    "max(time < 0.5, 0)*k*X/(1 + X)",
    "piecewise(1, time < 0.5, 0)*k*X/(1 + X)",
    "piecewise(k*X, time < 0.5, 0)/(1 + X)",
    "(time < 0.5)*piecewise(k*X/(1 + X), X > -5, 0)",
    "piecewise(k*X/(1 + X), X > -5, 0)*(time < 0.5)",
    "piecewise(1, time < 0.5, 0)*piecewise(k*X/(1 + X), time < 100, 0)",
    "g*k*X/(1 + X)",
    "h/(1 + X)",
]


@pytest.mark.parametrize("law", _OFF_AT_HALF)
def test_a_factor_that_is_0_where_the_denominator_is_keeps_the_run(law):
    """An if or a comparison beside the quotient, not around it: a factor
    that is 0 there, and the rate with it. The first form is how a stimulus
    times the law parses, ((time < 0.5)*k*X)/(1 + X)."""
    extra = "g := piecewise(1, time < 0.5, 0)\nh := (time < 0.5)*k*X\n"
    text = f"species X = 0\nk = 10; s = 1e-6\n{extra}R1: -> X; {law} - s\n"
    text += "R2: -> X; -5*max(time - 0.5, 0)\n"
    model = bngsim.Model.from_antimony_string(text)
    assert model.prepare_pole_guards() >= 1
    r = bngsim.Simulator(model, "ode").run(t_span=(0.0, 3.0), n_points=31, **TOL)
    assert np.asarray(r.species)[-1, 0] == pytest.approx(-15.625, abs=1e-3)


@pytest.mark.parametrize(
    "law",
    [
        "k*piecewise(X, X > 0, 0)/(Km + X)",
        "piecewise(X, X > 0, 0)/(Km + X)",
        "k*(X > 0)*X/(Km + X)",
    ],
)
def test_a_clamped_numerator_keeps_the_run(law):
    """A saturating law whose numerator is held at 0 below 0, where its
    denominator's zero, X = -Km, lies."""
    text = f"species X = 0\nk = 10; s = 1e-6; Km = 0.5\nR1: -> X; {law} - s\n"
    text += "R2: -> X; -5*max(time - 0.5, 0)\n"
    model = bngsim.Model.from_antimony_string(text)
    r = bngsim.Simulator(model, "ode").run(t_span=(0.0, 3.0), n_points=31, **TOL)
    assert np.asarray(r.species)[-1, 0] == pytest.approx(-15.625, abs=1e-3)


def test_a_tie_through_arithmetic_on_parameters_is_known():
    """`flag*1.5 >= 1.5` with flag = 1: neither side moves in a run, so the
    truth is what it is at every point, and the law under it is read. The
    zero of S in S*(1 - P/(S*Keq)) is removable: S(3) = -2.00."""
    text = _REMOVABLE.format(f="", more="", extra="").replace(
        "S*(1 - P/(S*Keq))", "piecewise(S*(1 - P/(S*Keq)), flag*1.5 >= 1.5, 0)"
    )
    r = bngsim.Simulator(bngsim.Model.from_antimony_string(text), "ode").run(
        t_span=(0.0, 3.0), n_points=31, **TOL
    )
    assert np.asarray(r.species)[-1, 0] == pytest.approx(-2.0, abs=0.02)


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
        (f"piecewise({LAW}, time == 100, 0)", 1),
        (f"piecewise({LAW}, time != 100, 0)", 1),
        # A value read as a truth.
        (f"piecewise({LAW}, X, 0)", 0),
        # A quotient in the condition itself.
        ("piecewise(1, 1/(1 + X) > 0, 0)", 0),
        # A denominator that jumps has no zero to find by its sign.
        ("k/(1 + X*piecewise(1, time < 1, 2))", 0),
        ("k/(1 + X*(time < 1))", 0),
        ("piecewise(1, time < 1, 2)/(1 + X)", 1),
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


def test_the_cap_counts_no_function_read_outside_a_branch():
    """A rate that reads 100 rules, each with a quotient of its own, lists all
    100 (three corpus models read more than 64 and lost a third of theirs)."""
    rules = "".join(f"g{i} := k/({i + 2} + X)\n" for i in range(100))
    rate = " + ".join(f"g{i}" for i in range(100))
    assert _model(f"{rate} - s", rules).prepare_pole_guards() == 100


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


@pytest.mark.previous_engine("truth1-True", "truth5-True")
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


@pytest.mark.previous_engine
def test_a_gate_leaves_the_branch_not_taken_unread():
    """A rate law whose branch not taken is a NaN there, sqrt(X) below 0: read
    under a gate that is shut it is 0 on every rung, which is finite, and the
    run goes on. Read bare it is no value at all, and the numerator, 1,
    decides: refused."""
    shut = [_TIME, (0, 0, 5.0), (GT, 0, 0.0)]
    nan = [_X, (12, 0, 0.0)]  # sqrt(X)

    def run(rate: list) -> np.ndarray:
        model = bngsim.Model.from_antimony_string("species X = 0\nR1: -> X; -1\n")
        model.prepare_pole_guards()
        model._core.set_pole_guards([([_ONE], _DEN, "'R1'", "1/(1+X)", "1+X", [rate])])
        return _species(model)

    assert run([*shut, *nan, (GATE, 0, 0.0)])[-1, 0] == pytest.approx(-3.0, abs=1e-5)
    with pytest.raises(bngsim.SimulationError) as info:
        run(nan)
    assert info.value.code == "solver.pole_crossed"


def test_a_truth_of_two_exact_values_that_tie_is_known():
    """The engine's bound on a truth's rounding: `1 >= 1` is 1, not in doubt.
    A rate that is -1 under it is finite at the zero, and the run goes on;
    held in doubt, the rate was not read and the numerator refused the run."""
    model = bngsim.Model.from_antimony_string("species X = 0\nR1: -> X; -1\n")
    model.prepare_pole_guards()
    rate = [_ONE, _ONE, (GE, 0, 0.0), (0, 0, -1.0), (GATE, 0, 0.0)]
    model._core.set_pole_guards([([_ONE], _DEN, "'R1'", "1/(1+X)", "1+X", [rate])])
    assert _species(model)[-1, 0] == pytest.approx(-3.0, abs=1e-5)


@pytest.mark.previous_engine
def test_a_truth_of_two_moving_values_within_their_rounding_is_in_doubt():
    """`X + 1 >= 1 + X`: equal, and each side with a rounding of its own. The
    rate under it, -1, is then not read, and the numerator, 1, refuses the
    run; trusted, it was finite and the run went on."""
    model = bngsim.Model.from_antimony_string("species X = 0\nR1: -> X; -1\n")
    model.prepare_pole_guards()
    add = (4, 0, 0.0)
    rate = [_X, _ONE, add, _ONE, _X, add, (GE, 0, 0.0), (0, 0, -1.0), (GATE, 0, 0.0)]
    model._core.set_pole_guards([([_ONE], _DEN, "'R1'", "1/(1+X)", "1+X", [rate])])
    with pytest.raises(bngsim.SimulationError) as info:
        _species(model)
    assert info.value.code == "solver.pole_crossed"


@pytest.mark.previous_engine
def test_a_gate_shut_over_the_tolerances_is_0_and_not_a_range():
    """The numerator of piecewise(-5, time > 5, 0) + 1 with no rate to read:
    the gate is shut, so it is 1 and the run is refused. Read as anything
    from -5 to 0, the sum had no sign and the run went on."""
    model = bngsim.Model.from_antimony_string("species X = 0\nR1: -> X; -1\n")
    model.prepare_pole_guards()
    shut = [_TIME, (0, 0, 5.0), (GT, 0, 0.0)]
    numerator = [*shut, (0, 0, -5.0), (GATE, 0, 0.0), _ONE, (4, 0, 0.0)]
    model._core.set_pole_guards([(numerator, _DEN, "'R1'", "n/(1+X)", "1+X", [])])
    with pytest.raises(bngsim.SimulationError) as info:
        _species(model)
    assert info.value.code == "solver.pole_crossed"


# --- rate laws main read without their ifs, and ran --------------------------

# S' = -1 + 0.001*f*S*(1 - P/(S*Keq)): the quotient's S is 0 at t = 1, where
# the law is finite (S*(1 - P/(S*Keq)) = S - P/Keq). No pole; S(3) = -2.00.
_REMOVABLE = (
    "species S = 1\nflag = 1; P = 1; Keq = 2; k = 10\n"
    "{extra}R1: -> S; -1 + 0.001*{f}S*(1 - P/(S*Keq)){more}\n"
)


def _table(n: int) -> str:
    """A stimulus of ``n`` pieces in the time."""
    pieces = ", ".join(f"{1 + i % 3}, time < {0.01 * (i + 1)}" for i in range(n))
    return f"piecewise({pieces}, 1)"


@pytest.mark.parametrize(
    ("f", "more", "extra"),
    [
        pytest.param("piecewise(2, flag >= 1, 1)*", "", "", id="a-tie-in-a-factor"),
        pytest.param("piecewise(2, L <= 0, 1)*", "", "species L = 0\n", id="a-species-at-0"),
        pytest.param(f"({_table(200)})*({_table(200)})*", "", "", id="two-long-tables"),
        pytest.param(
            "",
            " + 0.001*tanh(k/(2 + S*S*piecewise(1, time < 1, 2)))",
            "",
            id="a-jumping-denominator-beside-it",
        ),
    ],
)
def test_a_zero_that_is_no_pole_still_runs_beside_an_if(f, more, extra):
    model = bngsim.Model.from_antimony_string(_REMOVABLE.format(f=f, more=more, extra=extra))
    assert model.prepare_pole_guards() >= 1
    r = bngsim.Simulator(model, "ode").run(t_span=(0.0, 3.0), n_points=31, **TOL)
    assert np.asarray(r.species)[-1, 0] == pytest.approx(-2.0, abs=0.02)


def test_two_tables_too_long_to_write_out_are_left_out_of_the_rate():
    text = _REMOVABLE.format(f=f"({_table(200)})*({_table(200)})*", more="", extra="")
    (guard,) = pole_guards(bngsim.Model.from_antimony_string(text)._core)
    (rate,) = guard.rates
    kinds = [op[0] for op in rate]
    assert 0 < len(rate) < 100 and GATE not in kinds
    assert kinds.count(1) == 2  # S twice (an observable): a plain factor is kept


def test_a_divisor_with_an_if_is_left_out_and_gates_nothing():
    text = _REMOVABLE.format(f="", more="/piecewise(2, time < 1, 3)", extra="")
    (guard,) = pole_guards(bngsim.Model.from_antimony_string(text)._core)
    (rate,) = guard.rates
    assert rate and GATE not in {op[0] for op in rate}


def test_a_stimulus_beside_the_quotient_gates_the_rate_and_does_not_scale_it():
    text = _REMOVABLE.format(f=f"({_table(20)})*", more="", extra="")
    (guard,) = pole_guards(bngsim.Model.from_antimony_string(text)._core)
    (rate,) = guard.rates
    assert [op[0] for op in rate].count(GATE) == 41  # the table's 40 and the gate on it


# --- conditions carried through a rule ---------------------------------------


def test_a_rule_read_inside_a_branch_carries_the_branchs_condition():
    """The quotient is in a rule g, and the branch in the rate that reads g,
    under a tanh the engine has no operation for: the rate is no program and
    the numerator decides, gated by the condition g is read under."""
    rule = f"g := {LAW}\n"
    off = _model("tanh(piecewise(g, time > 5, 0)) - 1", rule)
    assert [op[0] for op in pole_guards(off._core)[0].numerator][-1] == GATE
    watched = _species(off)
    np.testing.assert_array_equal(
        watched, _species(_unwatched(_model("tanh(piecewise(g, time > 5, 0)) - 1", rule)))
    )
    assert watched[-1, 0] == pytest.approx(-3.0, abs=1e-5)
    # Read under a condition that holds there, the numerator counts.
    with pytest.raises(bngsim.SimulationError) as info:
        _species(_model("tanh(piecewise(g, time < 5, 0)) - 1", rule))
    assert info.value.code == "solver.pole_crossed"
    with pytest.raises(bngsim.SimulationError) as info:
        _species(_model("piecewise(g, time < 100, 0) - s", rule))
    assert info.value.code == "solver.pole_crossed" and "'g'" in str(info.value)
    assert _refusal_time(info.value) == pytest.approx(T_STAR, abs=5e-3)
    # And through a second rule, read by the first under no condition of its own.
    two = _model("tanh(piecewise(f, time > 5, 0)) - 1", rule + "f := 2*g\n")
    assert [op[0] for op in pole_guards(two._core)[0].numerator][-1] == GATE
    assert _species(two)[-1, 0] == pytest.approx(-3.0, abs=1e-5)


def test_a_chain_of_rules_each_read_in_both_branches_is_listed_up_to_a_cap():
    """Each rule doubles the ways the quotient is reached; 2^12 guards, each
    carrying the rate, are not written out."""
    rules = "".join(f"g{d} := piecewise(g{d + 1}, time < {d}, 2*g{d + 1})\n" for d in range(1, 13))
    model = _model("g1 - s", rules + "g13 := k/(3 + X)\n")
    assert 1 <= model.prepare_pole_guards() <= 64


def test_the_engine_refuses_a_program_it_cannot_read():
    model = bngsim.Model.from_antimony_string("species X = 0\nR1: -> X; -1\n")
    for bad in ([_ONE, (GT, 0, 0.0)], [_ONE, (GATE, 0, 0.0)], [_ONE, _ONE, (22, 0, 0.0)]):
        with pytest.raises(ValueError, match="not a program over this model"):
            model._core.set_pole_guards([(bad, _DEN, "'R1'", "a", "b", [])])
