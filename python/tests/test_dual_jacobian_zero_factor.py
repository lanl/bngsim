"""The dual-number Jacobian where a reaction's species factor is 0 (issue #2242).

A Functional reaction's rate is its function times the product of its
reactants, and the dual-number evaluation (``src/model_dual.cpp``, issue #1330)
takes the rate's derivative by the product rule, ``f'*P + f*P'``. A Hill law is
``f = Vmax*S^(h-1)/(Kh^h + S^h)`` times ``P = S``. At S = 0 with 1 < h < 2 the
function's slope holds ``(h-1)*S^(h-2)``, which is infinite, so ``f'*P`` read
``inf*0`` = NaN where the law's slope is finite:

    H(S) = Vmax*S^h/(Kh^h + S^h),
    H'(S) = Vmax*h*Kh^h*S^(h-1)/(Kh^h + S^h)^2  ->  Vmax/Kh at h = 1, 0 above.

#2238 gave the closed-form Jacobian the rule that ``f'*P`` is 0 where P is 0
(issue #1825). The dual-number path serves ``Model.jacobian`` and the
steady-state sensitivities where the closed form is not used, with
``jacobian="fd"`` or on a model whose closed form is declined, and it read NaN:
``Model.jacobian`` raised for the ``.net`` ``Hill`` law (NaN from each side of
its guard) and returned NaN for the same law written as a function, and
``steady_state(sensitivity_params=...)`` refused the model as singular.

It now takes the rule, with one exception. The term kept, ``f*P'``, reads the
function's value for its limit as the species rises from 0, so the rule is
wrong for a function that jumps there: ``k*z^S`` with z = 0 is k at S = 0 and 0
above it, and on ``S -> P`` the rate is 0 at every S. A power of a base held at
0 whose exponent moves through 0 is now given no derivative (NaN, where it read
-inf like a vertical tangent), and where the function's derivative is NaN and
the factor moves, the NaN stays.

Oracles, named at each test: the closed forms above, and at the steady state
S* = 0, P* = kin/kp the implicit function theorem written out by hand.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest

# The loader says it rewrote a legacy Hill token, on every load of that law.
pytestmark = pytest.mark.filterwarnings("ignore:Legacy/deprecated BioNetGen .net rate law token")

VMAX, KH, KDEG, KIN, KP = 1.0, 2.0, 1.0, 2.0, 0.5
KS = 3.0  # MADE's ks
P0 = KIN / KP  # 4: P's steady state, which the models start at

# S turned into P by {law} and drained at kdeg; P made at kin and drained at
# kp. Nothing makes S, so S = 0 is held exactly and (0, kin/kp) is a steady
# state whose Jacobian, [[-H'(0) - kdeg, 0], [H'(0), -kp]], is not singular.
NET = """begin parameters
    1 Vmax 1
    2 Kh 2
    3 h {h}
    4 kdeg 1
    5 kin 2
    6 kp 0.5
    7 z 0
end parameters
begin species
    1 S() 0
    2 P() 4
end species
begin functions
    1 f() {function}
end functions
begin reactions
    1 1 2 {law}
    2 1 0 kdeg
    3 0 2 kin
    4 2 0 kp
end reactions
begin groups
    1 Sobs 1
end groups
"""
HILL_FUNCTION = "Vmax*Sobs^(h-1)/(Kh^h + Sobs^h)"
# The loader's own rewrite of the Hill token (under its zero guard, #1497), and
# the same law written out as a function, which has no guard.
LAWS = {"net Hill": "Hill Vmax Kh h", "function": "f"}

# X + Y -> Q at f = k*Zobs^(a-1), with Zobs the reactant {z} (1 for X, 2 for
# Y): the rate is k*Z^a*W, W the other reactant.
TWO = """begin parameters
    1 k 3
    2 a {a}
end parameters
begin species
    1 X() {x0}
    2 Y() {y0}
    3 Q() 0
end species
begin functions
    1 f() k*Zobs^(a-1)
end functions
begin reactions
    1 1,2 3 f
end reactions
begin groups
    1 Zobs {z}
end groups
"""

# S + S -> Q at f = k*Sobs^(a-2). The .net convention for a repeated reactant
# has the rate f*S*S, so the rate is k*S^a and S loses 2 of it.
DIMER = """begin parameters
    1 k 3
    2 a {a}
end parameters
begin species
    1 S() 0
    2 Q() 0
end species
begin functions
    1 f() k*Sobs^(a-2)
end functions
begin reactions
    1 1,1 2 f
end reactions
begin groups
    1 Sobs 1
end groups
"""


def _load(tmp_path, text):
    path = tmp_path / "m.net"
    path.write_text(text)
    return bngsim.Model.from_net(str(path))


def _hill_model(tmp_path, h, law, function=HILL_FUNCTION):
    return _load(tmp_path, NET.format(h=h, law=LAWS.get(law, law), function=function))


def _dual_jacobian(model, state, monkeypatch):
    """``Model.jacobian`` with the closed form declined, as a dense array.

    ``BNGSIM_ANALYTICAL_FUNCTIONAL_JAC=0`` stands in for any declined closed
    form. The derivation runs at the first ``jacobian()`` call, not at load, so
    the switch is held through that call.
    """
    with monkeypatch.context() as mp:
        mp.setenv("BNGSIM_ANALYTICAL_FUNCTIONAL_JAC", "0")
        jac = model.jacobian(state)
    assert jac.source == "automatic-differentiation"
    return np.asarray(jac, dtype=float)


def _hill_slope(h, s):
    """H'(s), the closed form of the module docstring, with its limits at 0."""
    if s == 0.0:
        return VMAX / KH if h == 1.0 else 0.0
    return VMAX * h * KH**h * s ** (h - 1.0) / (KH**h + s**h) ** 2


def _hill_jacobian(h, s):
    slope = _hill_slope(h, s)
    return np.array([[-slope - KDEG, 0.0], [slope, -KP]])


@pytest.mark.parametrize("law", sorted(LAWS))
@pytest.mark.parametrize("h", [1.0, 1.001, 1.5, 1.999, 2.0, 3.0])
def test_dual_jacobian_of_hill_law_at_zero_substrate(tmp_path, monkeypatch, law, h):
    """At S = 0 the dual-number Jacobian is the closed form's, for every h >= 1.

    Oracle: J = [[-H'(0) - kdeg, 0], [H'(0), -kp]] with H'(0) = Vmax/Kh = 0.5 at
    h = 1 and 0 above, from the closed form of H. Before the fix the entries of
    the S column were NaN for 1 < h < 2 (``Model.jacobian`` raised for the
    ``.net`` law and returned them for the function); h = 1 and h >= 2 were
    right and stay so.

    Tolerance: every entry is a sum of at most two of 0, 0.5 and 1, each exact
    in binary, so 1e-15 is a few roundings of the largest and nothing more.
    """
    model = _hill_model(tmp_path, h, law)
    got = _dual_jacobian(model, [0.0, P0], monkeypatch)
    np.testing.assert_allclose(got, _hill_jacobian(h, 0.0), rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("law", sorted(LAWS))
@pytest.mark.parametrize("h", [1.0, 1.5, 2.0, 3.0])
@pytest.mark.parametrize("s", [1e-6, 0.3, 2.0, 40.0])
def test_dual_jacobian_of_hill_law_above_zero_is_unchanged(tmp_path, monkeypatch, law, h, s):
    """Where S > 0 the factor is not 0 and the product rule reads as before.

    Oracle: the same closed-form J at S = s. This passed before the fix; it
    holds the rule to the state where the factor is 0.

    Tolerance: the entries are a handful of multiplies, a divide and two pow
    calls on values of order 1e-6 to 1e3, each good to about 1e-16 relative;
    1e-12 leaves room for the cancellation in the product rule at S = 40, where
    f'*S and f nearly cancel for h = 1 (to 1 part in 400).
    """
    model = _hill_model(tmp_path, h, law)
    got = _dual_jacobian(model, [s, P0], monkeypatch)
    np.testing.assert_allclose(got, _hill_jacobian(h, s), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("law", sorted(LAWS))
@pytest.mark.parametrize("h", [1.0, 1.001, 1.5, 1.999, 2.0, 3.0])
def test_dual_jacobian_agrees_with_the_models_closed_form(tmp_path, monkeypatch, law, h):
    """At S = 0 the dual numbers and the model's own closed form agree.

    Oracle: ``Model.jacobian`` by the closed form (#2238), which takes the same
    rule, on a second load of the same model. Both are exact here.

    Tolerance: as the closed-form test above, the entries are exact in binary.
    """
    closed = _hill_model(tmp_path, h, law).jacobian([0.0, P0])
    assert closed.source == "analytical"
    got = _dual_jacobian(_hill_model(tmp_path, h, law), [0.0, P0], monkeypatch)
    np.testing.assert_allclose(got, np.asarray(closed, dtype=float), rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("law", sorted(LAWS))
@pytest.mark.parametrize("h", [1.0, 1.001, 1.5, 1.999, 2.0, 3.0])
def test_steady_state_sensitivities_on_fd_jacobian_at_zero_substrate(tmp_path, law, h):
    """``steady_state(sensitivity_params=...)`` under ``jacobian="fd"`` at S* = 0.

    Oracle: the steady state is S* = 0, P* = kin/kp, since nothing makes S and
    P is made at kin and drained at kp (the Hill flux into P is 0 at S = 0). So
    dP*/dkin = 1/kp = 2, dP*/dkp = -kin/kp^2 = -8, and S* and P* do not move
    with kdeg, Vmax, Kh or h. Before the fix the model was refused as singular
    for 1 < h < 2, its Jacobian by dual numbers holding NaN.

    Tolerance: the model starts on the steady state, and S stays exactly 0, so
    the solve is -J^-1*(df/dp) on [[-H'(0) - 1, 0], [H'(0), -0.5]] with entries
    exact in binary; 1e-9 relative (and absolute, for the zeros) is far above
    its rounding and far below any wrong entry, the smallest of which would be
    of order 1.
    """
    names = ["kin", "kp", "kdeg", "Vmax", "Kh", "h"]
    sim = bngsim.Simulator(_hill_model(tmp_path, h, law), method="ode", jacobian="fd")
    result = sim.steady_state(sensitivity_params=names)
    assert result.sens_jacobian_source == "automatic-differentiation"
    expected = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # S* = 0 for every parameter
            [1.0 / KP, -KIN / KP**2, 0.0, 0.0, 0.0, 0.0],  # P* = kin/kp
        ]
    )
    np.testing.assert_allclose(np.asarray(result.sensitivity), expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("law", sorted(LAWS))
@pytest.mark.parametrize("h", [1.0, 1.5, 2.0])
def test_steady_state_sensitivities_with_the_closed_form_declined(tmp_path, monkeypatch, law, h):
    """The same under the default ``jacobian="auto"``, the closed form declined.

    A declined closed form (here by ``BNGSIM_ANALYTICAL_FUNCTIONAL_JAC=0``, held
    through the solve, where the derivation runs) leaves the steady state's
    Jacobian to the dual numbers without ``jacobian="fd"``.

    Oracle and tolerance: as the test above.
    """
    names = ["kin", "kp", "kdeg", "Vmax", "Kh", "h"]
    with monkeypatch.context() as mp:
        mp.setenv("BNGSIM_ANALYTICAL_FUNCTIONAL_JAC", "0")
        sim = bngsim.Simulator(_hill_model(tmp_path, h, law), method="ode")
        result = sim.steady_state(sensitivity_params=names)
    assert result.sens_jacobian_source == "automatic-differentiation"
    expected = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0 / KP, -KIN / KP**2, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    np.testing.assert_allclose(np.asarray(result.sensitivity), expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("law", sorted(LAWS))
@pytest.mark.parametrize("h", [1.0, 1.5, 2.0])
def test_steady_state_sensitivities_with_dual_dfdp_at_zero_substrate(
    tmp_path, monkeypatch, law, h
):
    """The same with df/dp by dual numbers too: a parameter's direction.

    ``BNGSIM_NO_FUNCTIONAL_SENS_RHS=1`` leaves the model without its compiled
    df/dp, so each column is the dual-number derivative along the parameter.
    Along h at h = 1 the function holds ``S^(h-1)``, a power of a base at 0
    whose exponent moves through 0, times the factor S = 0; the rate is 0 at
    every h, and the factor does not move with a parameter, so the column is 0.

    Oracle and tolerance: as the test above (the implicit function theorem at
    S* = 0, P* = kin/kp; the model starts on the steady state).
    """
    names = ["kin", "kp", "kdeg", "Vmax", "Kh", "h"]
    monkeypatch.setenv("BNGSIM_NO_FUNCTIONAL_SENS_RHS", "1")
    sim = bngsim.Simulator(_hill_model(tmp_path, h, law), method="ode", jacobian="fd")
    result = sim.steady_state(sensitivity_params=names)
    assert result.sens_jacobian_source == "automatic-differentiation"
    assert result.sens_dfdp_source == "automatic-differentiation"
    expected = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0 / KP, -KIN / KP**2, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    np.testing.assert_allclose(np.asarray(result.sensitivity), expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("zero", ["X", "Y"])
@pytest.mark.parametrize("a", [1.0, 1.5])
def test_dual_jacobian_of_two_reactant_law_with_either_at_zero(tmp_path, monkeypatch, zero, a):
    """The rule is on the product: X + Y -> Q with the zero in either reactant.

    The function is k*Z^(a-1) over the reactant Z that is 0; the other, W, is
    2. Oracle: the rate is R = k*Z^a*W, so dR/dZ at Z = 0 is k*W = 6 at a = 1
    and 0 at a = 1.5, and dR/dW = k*Z^a = 0. X and Y each lose R and Q gains
    it. Before the fix dR/dZ was NaN at a = 1.5.

    Tolerance: the entries are 0 or k*W = 6, exact in binary.
    """
    k, w = 3.0, 2.0
    z = {"X": 1, "Y": 2}[zero]
    x0, y0 = (0.0, w) if zero == "X" else (w, 0.0)
    model = _load(tmp_path, TWO.format(a=a, x0=x0, y0=y0, z=z))
    got = _dual_jacobian(model, [x0, y0, 0.0], monkeypatch)
    slope = k * w if a == 1.0 else 0.0
    expected = np.zeros((3, 3))
    expected[:, z - 1] = [-slope, -slope, slope]  # d(X', Y', Q')/dZ
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("a", [2.0, 2.5, 3.0])
def test_dual_jacobian_of_dimer_law_at_zero(tmp_path, monkeypatch, a):
    """S + S -> Q at f = k*S^(a-2): the factor S*S is 0 and does not move at 0.

    Oracle: the rate is R = k*S^a with a >= 2, so dR/dS = k*a*S^(a-1) = 0 at
    S = 0 and the Jacobian is all zeros. Before the fix it held NaN at a = 2.5,
    where f' = (a-2)*S^(a-3) is infinite.

    Tolerance: the entries are exactly 0.
    """
    model = _load(tmp_path, DIMER.format(a=a))
    got = _dual_jacobian(model, [0.0, 0.0], monkeypatch)
    np.testing.assert_allclose(got, np.zeros((2, 2)), rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("declined", [False, True])
def test_function_that_jumps_at_zero_is_not_given_the_rule(tmp_path, monkeypatch, declined):
    """``k*z^S`` with z = 0 on ``S -> P``: no slope read from the jump.

    The function is k at S = 0 (0^0 = 1) and 0 above it, so the rate f*S is 0
    at every S >= 0. Oracle: its slope is 0, and the Jacobian at S = 0 is
    [[-kdeg, 0], [0, -kp]] = [[-1, 0], [0, -0.5]]. The zero rule alone would
    read the kept term f*S' = k for the slope, [[-2, .], [1, .]], with no
    error. The entries of the S column are held to the oracle or NaN: a number
    that is not the slope is the failure. (Today they are NaN, as before the
    fix; the closed form declines this law, so both calls are by dual numbers.)
    The P column has no part in the law and is the oracle's.

    Tolerance: the entries are 0, -0.5 and -1, exact in binary.
    """
    model = _hill_model(tmp_path, 1.5, "f", function="Vmax*z^Sobs")
    if declined:
        got = _dual_jacobian(model, [0.0, P0], monkeypatch)
    else:
        jac = model.jacobian([0.0, P0])
        assert jac.source == "automatic-differentiation"
        got = np.asarray(jac, dtype=float)
    oracle = np.array([[-KDEG, 0.0], [0.0, -KP]])
    for i in range(2):
        assert np.isnan(got[i, 0]) or abs(got[i, 0] - oracle[i, 0]) <= 1e-15, got
    np.testing.assert_allclose(got[:, 1], oracle[:, 1], rtol=0.0, atol=1e-15)


def test_function_that_jumps_takes_the_rule_where_the_factor_does_not_move(tmp_path, monkeypatch):
    """``k*0^Y`` on ``X + Y -> Q`` at X = Y = 0: the rule holds along Y.

    The function jumps along Y, but the factor X*Y is 0 by X as well, so it
    does not move along Y and the rate is 0 whatever the function does there.
    Oracle: R = k*0^Y*X*Y = 0 at X = 0 for every Y >= 0, so the Y column is 0;
    along X the function does not move and dR/dX = f*Y = 0 at Y = 0. The
    Jacobian is all zeros. Before the fix the Y column was NaN.

    Tolerance: the entries are exactly 0.
    """
    text = TWO.format(a=1.0, x0=0.0, y0=0.0, z=2).replace("k*Zobs^(a-1)", "k*0^Zobs")
    model = _load(tmp_path, text)
    got = _dual_jacobian(model, [0.0, 0.0, 0.0], monkeypatch)
    np.testing.assert_allclose(got, np.zeros((3, 3)), rtol=0.0, atol=1e-15)


def test_function_that_is_not_finite_at_zero_is_left_as_before(tmp_path, monkeypatch):
    """A Hill function at h = 0.5 and S = 0 is infinite: the rule does not apply.

    Written as a function, with no guard, f = Vmax*S^(h-1)/(Kh^h + S^h) is
    1/0 = inf at S = 0 for h < 1, and the rate f*S is inf*0: the right-hand
    side has no value at this state, so it has no slope there either. Oracle:
    the S column is NaN, as the rate is. This is a characterization of the
    behavior before the fix, which the rule's test for a finite function keeps:
    without that test the column would read -inf and +inf, the limits of the
    law's slope, beside a rate that is not a number. The P column has no part
    in the law and is [0, -kp].

    Tolerance: 0 and -0.5 are exact in binary.
    """
    model = _hill_model(tmp_path, 0.5, "function")
    got = _dual_jacobian(model, [0.0, P0], monkeypatch)
    assert np.isnan(got[:, 0]).all(), got
    np.testing.assert_allclose(got[:, 1], [0.0, -KP], rtol=0.0, atol=1e-15)


# S made at src = ks*z0 with z0 = 0, drained at kdeg and turned into P by
# {law}; P drained at kp. S* = P* = 0, and the S column of the Jacobian decides
# the columns: dS*/dz0 = ks/(kdeg + H'(0)), dP*/dz0 = H'(0)*dS*/dz0/kp.
MADE = """begin parameters
    1 Vmax 1
    2 Kh 2
    3 h {h}
    4 kdeg 1
    5 kp 0.5
    6 z0 0
    7 ks 3
    8 src ks*z0
end parameters
begin species
    1 S() 0
    2 P() 0
end species
begin functions
    1 f() {function}
end functions
begin reactions
    1 1 2 {law}
    2 1 0 kdeg
    3 0 1 src
    4 2 0 kp
end reactions
begin groups
    1 Sobs 1
end groups
"""


@pytest.mark.parametrize("dual_dfdp", [False, True], ids=["fd", "fd-dual-dfdp"])
@pytest.mark.parametrize("law", sorted(LAWS))
@pytest.mark.parametrize("h", [1.0, 1.5, 2.0])
def test_steady_state_sensitivities_that_read_the_s_column(
    tmp_path, monkeypatch, law, h, dual_dfdp
):
    """A steady state at S* = 0 whose sensitivities read the law's slope there.

    With S made at ``ks*z0`` (z0 = 0), the implicit function theorem gives
    dS*/dz0 = ks/(kdeg + H'(0)) and dP*/dz0 = H'(0)*dS*/dz0/kp. Oracle: H'(0)
    from the closed form of the module docstring: at h = 1, 3/1.5 = 2 and
    0.5*2/0.5 = 2; above it, 3 and 0. In the tests above nothing makes S, so
    any finite, nonzero slope there gives the expected columns; here a wrong
    one does not.

    Tolerance: the solve is a 2 x 2 one on entries exact in binary, so 1e-9 is
    far above its rounding and far below any wrong entry (of order 1).
    """
    if dual_dfdp:
        monkeypatch.setenv("BNGSIM_NO_FUNCTIONAL_SENS_RHS", "1")
    text = MADE.format(h=h, law=LAWS[law], function=HILL_FUNCTION)
    sim = bngsim.Simulator(_load(tmp_path, text), method="ode", jacobian="fd")
    result = sim.steady_state(sensitivity_params=["z0"])
    assert result.sens_jacobian_source == "automatic-differentiation"
    if dual_dfdp:
        assert result.sens_dfdp_source == "automatic-differentiation"
    # The model starts on its steady state and nothing moves S or P from 0, so
    # the state is 0 to well below the solver's tolerance.
    np.testing.assert_allclose(np.asarray(result.concentrations), [0.0, 0.0], atol=1e-12)
    slope = _hill_slope(h, 0.0)
    ds = KS / (KDEG + slope)
    expected = [[ds], [slope * ds / KP]]
    np.testing.assert_allclose(np.asarray(result.sensitivity), expected, rtol=1e-9, atol=1e-9)


def test_dual_jacobian_of_a_vertical_tangent_with_a_value_at_zero(tmp_path, monkeypatch):
    """``Vmax*(1 + sqrt(Sobs))`` on ``S -> P``: an infinite slope beside a nonzero value.

    The function's slope at S = 0 is +inf, but the rate S*f(S) = Vmax*(S +
    S^1.5) has slope Vmax*(1 + 1.5*sqrt(S)) = Vmax at S = 0. Oracle: J =
    [[-Vmax - kdeg, 0], [Vmax, -kp]] = [[-2, 0], [1, -0.5]]. Before the fix the S
    column was NaN (inf*0). The tests above have f(0) = 0 wherever f' is
    infinite; here the kept term f*P' is what the entry reads.

    Tolerance: the entries are 1, 2 and 0.5, exact in binary.
    """
    model = _hill_model(tmp_path, 1.5, "f", function="Vmax*(1 + sqrt(Sobs))")
    got = _dual_jacobian(model, [0.0, P0], monkeypatch)
    expected = np.array([[-VMAX - KDEG, 0.0], [VMAX, -KP]])
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-15)
