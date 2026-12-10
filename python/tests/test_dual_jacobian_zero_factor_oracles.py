"""The dual-number Jacobian at a zero species factor, held to hand oracles (issue #2242).

A Functional reaction's rate is its function times the product of its
reactants. Where that product is 0 and the function's slope is infinite (a
fractional power of a species at 0), the dual-number evaluation
(``src/model_dual.cpp``) read ``inf*0`` = NaN for a rate whose slope is finite.

The laws here keep a nonzero function value beside the infinite slope, so the
entry is the kept term, function times the factor's derivative, and with a
second reactant that derivative is the other reactant's amount, not 1:

    v(S, Y) = k*(1 + S^a + Y^b)*S*Y,    0 < a, b < 1,
    dv/dS at S = 0 is k*(1 + Y^b)*Y,    dv/dY at Y = 0 is k*(1 + S^a)*S.

Oracles: these closed forms, one-sided difference quotients of ``Model.rhs``
(which does not run on dual numbers), and for the steady state the implicit
function theorem, checked against the steady state solved by bisection in
plain Python.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest

K, A, B = 3.0, 0.5, 0.75

# S + Y -> P at f = k*(1 + Sobs^a + Yobs^b): the rate is v(S, Y) above.
PAIR = """begin parameters
    1 k 3
    2 a 0.5
    3 b 0.75
end parameters
begin species
    1 S() 0
    2 Y() 0
    3 P() 0
end species
begin functions
    1 f() k*(1 + Sobs^a + Yobs^b)
end functions
begin reactions
    1 1,2 3 f
end reactions
begin groups
    1 Sobs 1
    2 Yobs 2
end groups
"""

VMAX, KDEG, KS, KP = 2.0, 0.5, 3.0, 0.25

# S made at ks*z0 (z0 = 0), turned into P at f = Vmax*(1 + Sobs^q) and drained
# at kdeg; P drained at kp. The steady state is S* = P* = 0.
MADE = """begin parameters
    1 Vmax 2
    2 q {q}
    3 kdeg 0.5
    4 kp 0.25
    5 z0 0
    6 ks 3
    7 src ks*z0
end parameters
begin species
    1 S() 0
    2 P() 0
end species
begin functions
    1 f() Vmax*(1 + Sobs^q)
end functions
begin reactions
    1 1 2 f
    2 1 0 kdeg
    3 0 1 src
    4 2 0 kp
end reactions
begin groups
    1 Sobs 1
end groups
"""


def _load(tmp_path, text):
    path = tmp_path / "m.net"
    path.write_text(text)
    return bngsim.Model.from_net(str(path))


def _dual_jacobian(model, state, monkeypatch):
    """``Model.jacobian`` with the closed form declined, so by dual numbers."""
    with monkeypatch.context() as mp:
        mp.setenv("BNGSIM_ANALYTICAL_FUNCTIONAL_JAC", "0")
        jac = model.jacobian(state)
    assert jac.source == "automatic-differentiation"
    return np.asarray(jac, dtype=float)


def _pair_jacobian(s, y):
    """The Jacobian of (S, Y, P) under v, with v's partials taken as limits at 0."""
    dv_ds = K * (1.0 + y**B) * y if s == 0.0 else K * ((1.0 + A) * s**A + 1.0 + y**B) * y
    dv_dy = K * (1.0 + s**A) * s if y == 0.0 else K * ((1.0 + B) * y**B + 1.0 + s**A) * s
    return np.array([[-dv_ds, -dv_dy, 0.0], [-dv_ds, -dv_dy, 0.0], [dv_ds, dv_dy, 0.0]])


PAIR_STATES = [(0.0, 2.0, 0.0), (2.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 1e-3, 0.0)]


@pytest.mark.parametrize("state", PAIR_STATES)
def test_dual_jacobian_reads_the_other_reactant_beside_an_infinite_slope(
    tmp_path, monkeypatch, state
):
    """``Model.jacobian`` of S + Y -> P where one reactant, or both, is 0.

    Oracle: the closed form of the module docstring. At (S, Y) = (0, 2) the S
    column is -+k*(1 + 2^b)*2 (about 16.09) and the Y column is 0; at (2, 0)
    the Y column is -+k*(1 + 2^a)*2; at (0, 0) every entry is 0. The function's
    slope along the species at 0 is infinite at each, and before the fix the
    column of that species was NaN.

    Tolerance: each entry is a product of three or four doubles, with a power
    from the same libm the model calls, so 1e-12 relative is some thousands of
    roundings and far below a wrong entry (a dropped term is of order 1 to 16).
    """
    got = _dual_jacobian(_load(tmp_path, PAIR), list(state), monkeypatch)
    s, y, _ = state
    np.testing.assert_allclose(got, _pair_jacobian(s, y), rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("state", PAIR_STATES)
def test_dual_jacobian_agrees_with_one_sided_quotients_of_rhs(tmp_path, monkeypatch, state):
    """The same matrix against difference quotients of ``Model.rhs`` from above.

    Oracle: (rhs(x + e*u_j) - rhs(x))/e at e = 1e-12, each species stepped up
    from the state. ``Model.rhs`` is the interpreter's right-hand side and does
    not run on dual numbers. A species at 0 is stepped exactly (0 + e = e), and
    a column whose species is not at 0 is exactly 0 in these states, since the
    rate is 0 for every value of it while the other reactant is 0; at
    (0, 1e-3) the Y column is 0 for the same reason.

    Tolerance: the quotient along a species at 0 is k*(1 + e^a + w^b)*w, off
    the limit by k*w*e^a <= 3*2*1e-6 = 6e-6 at a = 0.5 (less at b = 0.75), so
    1e-5 absolute holds it, and a wrong entry is off by order 1e-3 to 16 (the
    smallest, at Y = 1e-3, is the whole entry k*(1 + Y^b)*Y = 3.02e-3).
    """
    model = _load(tmp_path, PAIR)
    got = _dual_jacobian(model, list(state), monkeypatch)
    x0 = np.array(state, dtype=float)
    f0 = np.asarray(model.rhs(x0), dtype=float)
    step = 1e-12
    quotient = np.zeros((3, 3))
    for j in range(3):
        x = x0.copy()
        x[j] += step
        if x0[j] != 0.0:
            # The rate does not depend on this species here (see above); the
            # step is not exact beside a nonzero value, and it need not be.
            assert np.array_equal(np.asarray(model.rhs(x), dtype=float), f0)
            continue
        quotient[:, j] = (np.asarray(model.rhs(x), dtype=float) - f0) / step
    np.testing.assert_allclose(got, quotient, rtol=0.0, atol=1e-5)


def _steady_state_by_hand(q, z0):
    """(S*, P*) of MADE at a z0 > 0, by bisection on S and substitution for P.

    S* solves ks*z0 = kdeg*S + Vmax*S*(1 + S^q), whose right side rises with S
    from 0, and P* = Vmax*S*(1 + S^q)/kp.
    """
    target = KS * z0
    lo, hi = 0.0, target / KDEG
    for _ in range(400):
        mid = 0.5 * (lo + hi)
        if KDEG * mid + VMAX * mid * (1.0 + mid**q) < target:
            lo = mid
        else:
            hi = mid
    s = 0.5 * (lo + hi)
    return s, VMAX * s * (1.0 + s**q) / KP


@pytest.mark.parametrize("declined", [False, True], ids=["fd", "auto-declined"])
@pytest.mark.parametrize("q", [0.25, 0.5, 0.9])
def test_steady_state_sensitivity_at_zero_substrate_by_the_implicit_function_theorem(
    tmp_path, monkeypatch, q, declined
):
    """``steady_state(sensitivity_params=["z0"])`` at S* = 0 with f(0) = Vmax and f'(0) = inf.

    The flux S*f(S) = Vmax*(S + S^(1+q)) has slope Vmax at S = 0, so by the
    implicit function theorem (z0 rising from 0)
        dS*/dz0 = ks/(kdeg + Vmax) = 3/2.5 = 1.2,
        dP*/dz0 = Vmax*dS*/dz0/kp = 2*1.2/0.25 = 9.6.
    A slope read as 0 would give 6 and 0; before the fix the Jacobian by dual
    numbers held NaN and the model was refused.

    Oracle: those two numbers, which are themselves checked here against
    the steady state solved by bisection in plain Python at z0 = 1e-100, where
    S*/z0 and P*/z0 differ from the limits by a share S*^q <= 1e-25.

    Tolerance: 1e-9 for the model's columns, a 2 x 2 solve on entries exact in
    binary (-2.5, 0, 2, -0.25) with df/dz0 = (3, 0); 1e-12 for the bisection,
    which ends at neighbouring doubles and takes four operations after it.
    """
    expected = [KS / (KDEG + VMAX), VMAX * (KS / (KDEG + VMAX)) / KP]
    assert expected == pytest.approx([1.2, 9.6], rel=1e-15)
    z0 = 1e-100
    s_hand, p_hand = _steady_state_by_hand(q, z0)
    np.testing.assert_allclose([s_hand / z0, p_hand / z0], expected, rtol=1e-12)

    with monkeypatch.context() as mp:
        if declined:
            mp.setenv("BNGSIM_ANALYTICAL_FUNCTIONAL_JAC", "0")
            sim = bngsim.Simulator(_load(tmp_path, MADE.format(q=q)), method="ode")
        else:
            sim = bngsim.Simulator(_load(tmp_path, MADE.format(q=q)), method="ode", jacobian="fd")
        result = sim.steady_state(sensitivity_params=["z0"])
    assert result.sens_jacobian_source == "automatic-differentiation"
    # The model starts on its steady state and nothing moves it.
    np.testing.assert_allclose(np.asarray(result.concentrations), [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(result.sensitivity), [[expected[0]], [expected[1]]], rtol=1e-9, atol=0.0
    )
