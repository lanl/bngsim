"""The dual-number Jacobian where a law is formed from a pole or a zero (issue #2279).

A dual number carries a value and a derivative. Where part of a law is
infinite or 0 at the state, the two do not say how that part behaves beside
it, and the rules for a derivative read ``inf/inf`` or ``0*inf``. Two of those
readings were taken for 0 at a species at 0:

* ``Vmax/(1 + K/Sobs)``: a quotient over an infinite divisor. The branch of
  ``operator/`` that reads 0 there was written for a divisor that overflowed
  (``1 + x^n`` past the largest double); this divisor is infinite at a pole,
  and the law is ``Vmax*S/(K + S)`` with slope ``Vmax/K``.
* ``Vmax*(Sobs^h)^(1/h)``: the outer power's derivative is infinite at a base
  of 0 and the base's derivative is 0, and the product was not formed. The law
  is ``Vmax*S`` with slope ``Vmax``.

So ``Model.jacobian`` read a slope of 0 for both, and
``steady_state(method="newton")`` labelled the root at S = 0 ``"stable"`` where
its largest eigenvalue is 3 or 1.

A dual whose value is 0 or infinite now holds its leading term along the
direction (``include/bngsim/dual.hpp``, "A leading term"): ``K/S`` is a pole of
order -1 with coefficient K, ``S^h`` a zero of order h, and the derivative of
what is formed from them is read off the leading term of the result.

The model: Y makes S at ``f(Sobs)*Y``, S is lost at kdeg = 1, Y is made at
ky = 2 and lost at kdy = 1, and T is a species nothing makes or reads but the
laws that name it. With f(0) = 0 the state S = 0, Y = 2 is a steady state, and
the right-hand side is

    S' = f(S)*Y - kdeg*S,   Y' = ky - kdy*Y,

so that J = [[Y*f'(S) - kdeg, f(S)], [0, -kdy]]. At (0, 2) it is triangular,
with eigenvalues 2*f'(0) - 1 and -1.

Oracles, named at each test: f'(0) by hand from the law's closed form, and a
one-sided difference quotient of ``Model.rhs``, which does not go through the
dual numbers.
"""

from __future__ import annotations

import threading

import bngsim
import numpy as np
import pytest
from bngsim import SimulationError

VMAX, K, KDEG, KY, KDY, H = 1.0, 0.5, 1.0, 2.0, 1.0, 1.5
Y0 = KY / KDY  # 2: Y's steady state, which the models start at

NET = """begin parameters
    1 Vmax 1
    2 K 0.5
    3 kdeg 1
    4 ky 2
    5 kdy 1
    6 h 1.5
    7 a 0.5
    8 big 1e200
end parameters
begin species
    1 S() {s0}
    2 Y() 2
    3 T() 0
end species
begin functions
    1 f() {law}
end functions
begin reactions
    1 2 1,2 f
    2 1 0 kdeg
    3 0 2 ky
    4 2 0 kdy
end reactions
begin groups
    1 Sobs 1
    2 Tobs 3
end groups
"""

# The issue's repro model: the same without T, so that the steady state's
# spectrum is the two eigenvalues above and nothing else.
REPRO = """begin parameters
    1 Vmax 1
    2 K 0.5
    3 kdeg 1
    4 ky 2
    5 kdy 1
    6 h 1.5
    7 a 0.5
end parameters
begin species
    1 S() 0
    2 Y() 2
end species
begin functions
    1 f() {law}
end functions
begin reactions
    1 2 1,2 f
    2 1 0 kdeg
    3 0 2 ky
    4 2 0 kdy
end reactions
begin groups
    1 Sobs 1
end groups
"""

# -> S at ks*z0 (ks = 3), S -> at kdeg, -> Y at ky, Y -> at kdy, Y -> P at
# f(Sobs)*Y, P -> at kp = 0.5. At z0 = 0 the steady state is S = 0, Y = 2,
# P = 0.
MADE = """begin parameters
    1 Vmax 1
    2 K 0.5
    3 h 1.5
    4 kdeg 1
    5 ks 3
    6 z0 0
    7 src ks*z0
    8 ky 2
    9 kdy 1
    10 kp 0.5
end parameters
begin species
    1 S() 0
    2 Y() 2
    3 P() 0
end species
begin functions
    1 f() {law}
end functions
begin reactions
    1 2 3 f
    2 1 0 kdeg
    3 0 1 src
    4 0 2 ky
    5 2 0 kdy
    6 3 0 kp
end reactions
begin groups
    1 Sobs 1
end groups
"""

# law -> f'(0), by hand.
FINITE_SLOPES = {
    # Vmax*S/(K + S): f' = Vmax*K/(K + S)^2 -> Vmax/K = 2.
    "Vmax/(1 + K/Sobs)": VMAX / K,
    # Vmax*S: f' = Vmax = 1.
    "Vmax*(Sobs^h)^(1/h)": VMAX,
    # The Hill form of the first at Hill coefficients 1 and 2:
    # Vmax*S^n/(K^n + S^n) has f'(0) = Vmax/K at n = 1 and 0 at n = 2.
    "Vmax/(1 + (K/Sobs)^1)": VMAX / K,
    "Vmax/(1 + (K/Sobs)^2)": 0.0,
    # Two poles in the divisor: Vmax*S/(S + 2K), f'(0) = Vmax/(2K) = 1.
    "Vmax/(1 + K/Sobs + K/Sobs)": VMAX / (2.0 * K),
    # A species at 0 beside the pole: at T = 0 the law is the first one.
    "Vmax/(1 + K/Sobs + Tobs)": VMAX / K,
    # The reciprocal of a pole: Vmax*S/K, f' = Vmax/K = 2.
    "Vmax*(K/Sobs)^(-1)": VMAX / K,
    # sqrt(S)^2 = S: f' = Vmax = 1 (inf*0 + 0*inf by the product rule).
    "Vmax*sqrt(Sobs)*sqrt(Sobs)": VMAX,
    # The h-norm of (S, T), which at T = 0 is S for S >= 0: f' = Vmax = 1.
    "Vmax*(Sobs^h + Tobs^h)^(1/h)": VMAX,
}
REPRO_LAWS = ["Vmax/(1 + K/Sobs)", "Vmax*(Sobs^h)^(1/h)"]

# |S| with a term beside S*S that is 0 at every S, as T is at 0 and nothing
# makes it: T*S and T^4/(1 + S) (whose slope in T is 0 at T = 0, where that
# of T/(1 + S) under the root is not). Before such a term was kept a zero
# that does not move, the sum read it as one that may, held no leading term,
# and sqrt read the slope 0 from both sides.
KINK_BESIDE_A_ZERO = ["Vmax*(Sobs^2 + Tobs*Sobs)^0.5", "Vmax*sqrt(Sobs*Sobs + Tobs^4/(1 + Sobs))"]


def _load(tmp_path, text):
    path = tmp_path / "m.net"
    path.write_text(text)
    return bngsim.Model.from_net(str(path))


def _model(tmp_path, law, s0=0):
    return _load(tmp_path, NET.format(law=law, s0=s0))


def _dual_jacobian(model, state, monkeypatch):
    """``Model.jacobian`` with the closed form declined, as a dense array.

    ``BNGSIM_ANALYTICAL_FUNCTIONAL_JAC=0`` stands in for any declined closed
    form, so that a law a later closed form takes is still read by dual numbers
    here. The derivation runs at the first ``jacobian()`` call.
    """
    with monkeypatch.context() as mp:
        mp.setenv("BNGSIM_ANALYTICAL_FUNCTIONAL_JAC", "0")
        jac = model.jacobian(state)
    assert jac.source == "automatic-differentiation"
    return np.asarray(jac, dtype=float)


def _rhs_quotient(model, state, step):
    """(rhs(state + step*e_S) - rhs(state))/step: the S column from one side."""
    state = np.asarray(state, dtype=float)
    moved = state.copy()
    moved[0] += step
    return (np.asarray(model.rhs(moved)) - np.asarray(model.rhs(state))) / step


@pytest.mark.parametrize("law", sorted(FINITE_SLOPES))
def test_slope_at_a_zero_species_is_the_laws(tmp_path, monkeypatch, law):
    """At S = 0 the S column of the dual-number Jacobian holds the law's slope.

    Oracle: J[:, S] = [Y*f'(0) - kdeg, 0, 0] with f'(0) by hand (FINITE_SLOPES)
    and Y = 2. Before the fix the first entry read -1 (a slope of 0) for every
    law here whose slope is not 0, and NaN for sqrt(S)*sqrt(S); the law whose
    slope is 0, Vmax/(1 + (K/S)^2), read -1 and still does: it holds the pole's
    order to its part (a pole of order -2 under Vmax is a zero of order 2).

    Tolerance: the entry is 2*f'(0) - 1 with f'(0) a quotient or product of
    Vmax = 1, K = 0.5 and 2, each exact in binary, so every expected value is
    exact and 1e-15 is a rounding of the largest (3).
    """
    model = _model(tmp_path, law)
    got = _dual_jacobian(model, [0.0, Y0, 0.0], monkeypatch)
    expected = [Y0 * FINITE_SLOPES[law] - KDEG, 0.0, 0.0]
    np.testing.assert_allclose(got[:, 0], expected, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("law", sorted(FINITE_SLOPES))
def test_slope_at_a_zero_species_agrees_with_the_right_hand_side(tmp_path, monkeypatch, law):
    """The same column against a one-sided difference quotient of ``Model.rhs``.

    Oracle: (rhs(S = e) - rhs(S = 0))/e at e = 1e-7, which runs the
    interpreter's right-hand side and no dual number. This is the comparison
    the issue's claim names: the Jacobian does not read a slope of 0 where the
    quotient is away from 0.

    Tolerance: the quotient is the slope plus f''*e/2 and the rounding of the
    difference. The largest |f''(0)| here is 2*Vmax/K^2 = 8 (Vmax*S/(K + S)),
    times Y = 2: a truncation of 8e-7. The rounding is 1e-16/1e-7 = 1e-9.
    1e-5 is ten times their sum, and 1e5 times below the smallest slope that
    was read as 0 (1).
    """
    model = _model(tmp_path, law)
    state = [0.0, Y0, 0.0]
    got = _dual_jacobian(model, state, monkeypatch)
    np.testing.assert_allclose(got[:, 0], _rhs_quotient(model, state, 1e-7), rtol=0.0, atol=1e-5)


@pytest.mark.parametrize("law", sorted(FINITE_SLOPES))
def test_slope_at_a_zero_species_beside_a_large_one(tmp_path, monkeypatch, law):
    """The slope is the law's whatever else the state holds: here T = 1e8.

    Oracle: the same column by hand, [Y*f'(0) - kdeg, 0, 0]. No law here reads
    T but two: 1/(1 + K/S + T) is S/(K + S*(1 + T)), whose slope at S = 0 is
    1/K at any T, and the h-norm of (S, T) is T*(1 + (S/T)^h)^(1/h), whose
    slope in S at S = 0 is 0 for T > 0 (it was 1 at T = 0).

    A difference quotient cannot stand in for the dual numbers at this state:
    its step in S is 1.5e-8 of the state's largest concentration, 1.5, and it
    reads a secant across the law (issue #1002). With the dual numbers switched
    off ``Model.jacobian`` refuses the first law here for that reason.

    Tolerance: exact expected values, 1e-15 as above.
    """
    model = _model(tmp_path, law)
    got = _dual_jacobian(model, [0.0, Y0, 1e8], monkeypatch)
    slope = 0.0 if "Tobs^h" in law else FINITE_SLOPES[law]
    np.testing.assert_allclose(got[:, 0], [Y0 * slope - KDEG, 0.0, 0.0], rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("law", REPRO_LAWS + ["Vmax*Sobs/(K + Sobs)"])
def test_newton_does_not_label_the_unstable_root_stable(tmp_path, law):
    """``steady_state(method="newton")`` reports the root at S = 0 unstable.

    Oracle: at (S, Y) = (0, 2) the Jacobian is [[2*f'(0) - 1, 0], [0, -1]], so
    its eigenvalues are its diagonal: 3 and -1 for the two forms of
    Vmax*S/(K + S) (f'(0) = 2), 1 and -1 for Vmax*(S^h)^(1/h) (f'(0) = 1). A
    positive eigenvalue is an unstable root. Before the fix the two laws read
    by dual numbers gave eigenvalues [-1, -1] and ``"stable"``; the third, the
    Michaelis-Menten form the closed form takes, was right and is the control.

    Tolerance: a 2x2 triangular matrix of exactly representable entries; 1e-12
    allows the eigensolver's rounding and nothing more.
    """
    model = _load(tmp_path, REPRO.format(law=law))
    ss = bngsim.Simulator(model, method="ode").steady_state(method="newton")
    slope = VMAX if "^h" in law else VMAX / K
    assert ss.converged
    np.testing.assert_allclose(ss.concentrations, [0.0, Y0], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        sorted(np.real(ss.eigenvalues)), [-KDY, Y0 * slope - KDEG], rtol=0.0, atol=1e-12
    )
    assert ss.root_stability == "unstable"


@pytest.mark.parametrize("law", ["Vmax*sqrt(Sobs*Sobs)", "Vmax*abs(Sobs)"])
def test_newton_does_not_certify_a_root_on_a_kink(tmp_path, monkeypatch, law):
    """A root where a law changes branch is read from the side S can step to.

    Oracle: both laws are Vmax*|S|, with slope +1 above 0 and -1 below, so at
    (S, Y) = (0, 2) the Jacobian is [[1, 0], [0, -1]] from above (an
    eigenvalue of 1: S grows from any S > 0) and [[-3, 0], [0, -1]] from
    below. S cannot step below 0, so the matrix from above is the root's:
    ``"unstable"``, eigenvalues 1 and -1. The matrix at the tie takes
    abs'(0) = 0 (issue #507) and is [[-1, 0], [0, -1]], whose eigenvalues
    called the root ``"stable"`` before the fix. The closed form, which reads
    ``abs`` with no side, is declined here so that both laws go through the
    dual numbers. Tolerance: the model starts on the root, which is exact in
    doubles, so 1e-12 leaves room only for the rounding of a polishing step
    and of the eigensolver on a triangular matrix of exact entries.
    """
    monkeypatch.setenv("BNGSIM_ANALYTICAL_FUNCTIONAL_JAC", "0")
    ss = bngsim.Simulator(_load(tmp_path, REPRO.format(law=law)), method="ode").steady_state(
        method="newton"
    )
    assert ss.converged
    np.testing.assert_allclose(ss.concentrations, [0.0, Y0], rtol=0.0, atol=1e-12)
    assert ss.root_stability == "unstable"
    np.testing.assert_allclose(
        sorted(np.real(ss.eigenvalues)), [-KDY, Y0 * VMAX - KDEG], rtol=0.0, atol=1e-12
    )


@pytest.mark.parametrize("law", KINK_BESIDE_A_ZERO)
def test_newton_does_not_certify_a_kink_beside_a_term_at_zero(tmp_path, monkeypatch, law):
    """|S| beside a term that is 0 all along S is read from above, as |S| is.

    Oracle: at T = 0 both laws are Vmax*|S|, so at (S, Y, T) = (0, 2, 0) the S
    entry is Y*1 - kdeg = 1 from above (S grows from any S > 0) and
    Y*(-1) - kdeg = -3 from below, the one-sided quotients of ``Model.rhs``
    (test_kink_written_as_a_root_of_a_square_is_a_tie). S and T are at 0 and
    cannot step below it, so the matrix from above is the root's, as for
    ``Vmax*sqrt(Sobs*Sobs)``: ``"unstable"``, with an eigenvalue of 1. Before,
    the S entry read -1 from both sides and newton called the root
    ``"stable"``. The closed form is declined so that the law goes through the
    dual numbers. Tolerance: as in
    test_newton_does_not_certify_a_root_on_a_kink, the model starts on the
    root.
    """
    monkeypatch.setenv("BNGSIM_ANALYTICAL_FUNCTIONAL_JAC", "0")
    ss = bngsim.Simulator(_model(tmp_path, law), method="ode").steady_state(method="newton")
    assert ss.converged
    np.testing.assert_allclose(ss.concentrations, [0.0, Y0, 0.0], rtol=0.0, atol=1e-12)
    assert ss.root_stability == "unstable"
    assert np.real(ss.eigenvalues[0]) == pytest.approx(Y0 * VMAX - KDEG, abs=1e-12)


def test_newton_certifies_a_root_on_a_tie_whose_sides_agree(tmp_path, monkeypatch):
    """A tie whose two sides give one Jacobian leaves the verdict to that matrix.

    Oracle: f = Vmax*S^2*|Y - 2| meets abs's tie at Y = 2 along Y, but its
    slope in Y there is +-S^2 = 0 from either side, and its slope in S is
    2*Vmax*S*|Y - 2| = 0. So at (0, 2) the Jacobian is [[-1, 0], [0, -1]]
    from both sides and at the tie, eigenvalues -1 and -1: ``"stable"``, as
    the system is (S' is about -S and Y' = 2 - Y beside the root).

    Tolerance: a diagonal matrix of exact entries; 1e-12 allows the
    eigensolver's rounding.
    """
    monkeypatch.setenv("BNGSIM_ANALYTICAL_FUNCTIONAL_JAC", "0")
    text = REPRO.format(law="Vmax*Sobs*Sobs*abs(Yobs - 2)").replace(
        "end groups", "    2 Yobs 2\nend groups"
    )
    model = _load(tmp_path, text)
    _, tied, _ = model._core.fill_dense_dual_jacobian(0.0, np.array([0.0, Y0]), 0)
    assert tied  # the tie is met, so the sides are what decides
    ss = bngsim.Simulator(model, method="ode").steady_state(method="newton")
    assert ss.converged
    np.testing.assert_allclose(np.real(ss.eigenvalues), [-KDY, -KDEG], rtol=0.0, atol=1e-12)
    assert ss.root_stability == "stable"


# The Gardner 2000 toggle (benchmarks/models/net/ode/genetic_switch.net) at the
# dose of issue #78, where it has a saddle and two attractors, with a species I
# that nothing makes, lost at a guarded rate: if(Obs_I > 0, k_deg, 0). I stays
# at 0, where the guard changes branch, so every root of the toggle is a root
# on a tie whose two sides differ in dI'/dI (-k_deg above, 0 below).
TOGGLE = """begin parameters
    1 alpha_1     156.25
    2 alpha_2     53.526315789473685
    3 beta        2.5
    4 gamma       1.0
    5 k_deg       1.0
end parameters
begin functions
    1 syn_R1() alpha_1/(1+(Obs_Tot_R2^beta))
    2 syn_R2() alpha_2/(1+(Obs_Tot_R1^gamma))
    3 loss_I() if(Obs_I > 0, k_deg, 0)
end functions
begin species
    1 R1() {r1}
    2 R2() {r2}
    3 I() 0
end species
begin reactions
    1 0 1 syn_R1
    2 0 2 syn_R2
    3 1 0 k_deg
    4 2 0 k_deg
    5 3 0 loss_I
end reactions
begin groups
    1 Obs_Tot_R1           1
    2 Obs_Tot_R2           2
    3 Obs_I                3
end groups
"""
# python/tests/test_steady_state_gh78.py's roots, with I = 0.
SADDLE = (28.245215769071677, 1.8302588776274484)
ATTRACTOR = (0.0075962079094201856, 53.122784076898327)


def _one_sided_jacobian(model, state, sign, step=1e-7):
    """Columns (rhs(x + sign*step*e_j) - rhs(x))/(sign*step): no dual numbers."""
    state = np.asarray(state, dtype=float)
    base = np.asarray(model.rhs(state), dtype=float)
    jac = np.empty((state.size, state.size))
    for j in range(state.size):
        moved = state.copy()
        moved[j] += sign * step
        jac[:, j] = (np.asarray(model.rhs(moved), dtype=float) - base) / (sign * step)
    return jac


@pytest.mark.previous_engine("saddle")
@pytest.mark.parametrize(
    ("root", "verdict"), [(SADDLE, "unstable"), (ATTRACTOR, "stable")], ids=["saddle", "attractor"]
)
def test_newton_reads_both_sides_of_a_tie_where_they_agree(tmp_path, root, verdict):
    """A root beside a guard has the verdict both sides give it.

    Oracle, independent of the dual numbers: one-sided difference quotients of
    ``Model.rhs`` at the root. From either side the Jacobian is
    block-triangular, the toggle's 2x2 block, which the guard does not touch,
    and I's entry, -k_deg from above and 0 from below. At the saddle the block
    has an eigenvalue of about +0.41 (issue #78), so the root is unstable from
    both sides; at the attractor every eigenvalue of the block is below -0.1,
    and I's is -1 or 0, so it is stable from both. Started on the root, newton
    reports that verdict (an unstable start is reported, not discarded). Before
    this check read each side, the two sides' matrices differing declined the
    certificate, "undetermined", at both roots.

    Tolerance: the quotient's step is 1e-7 beside entries of order 1 to 50,
    so its eigenvalues are good to about 1e-5; they are compared with 0.1.
    """
    model = _load(tmp_path, TOGGLE.format(r1=root[0], r2=root[1]))
    state = [root[0], root[1], 0.0]
    for sign in (1.0, -1.0):
        top = np.linalg.eigvals(_one_sided_jacobian(model, state, sign)[:2, :2]).real.max()
        assert top > 0.1 if verdict == "unstable" else top < -0.1
    ss = bngsim.Simulator(model, method="ode", jacobian="fd").steady_state(method="newton")
    np.testing.assert_allclose(ss.concentrations, state, rtol=1e-6, atol=1e-9)
    assert ss.root_stability == verdict


def test_newton_still_rejects_a_saddle_beside_a_guard(tmp_path):
    """A polish that lands on the saddle is discarded, as on main.

    Oracle: the run from (0, 0, 0) ends on the attractor
    (``method="integration"``), and so did newton's before this fix, which
    rejected the saddle its polish found as unstable (``n_unstable_roots_rejected``
    1). A certificate that declines at the saddle would keep it.

    Tolerance: the attractor to 1e-5, as the #78 tests compare it.
    """
    text = TOGGLE.format(r1=0, r2=0)
    integrated = bngsim.Simulator(_load(tmp_path, text), method="ode").steady_state(
        method="integration"
    )
    attractor = [ATTRACTOR[0], ATTRACTOR[1], 0.0]
    np.testing.assert_allclose(integrated.concentrations, attractor, rtol=1e-5, atol=1e-9)
    ss = bngsim.Simulator(_load(tmp_path, text), method="ode", jacobian="fd").steady_state(
        method="newton"
    )
    assert ss.converged
    np.testing.assert_allclose(ss.concentrations, attractor, rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize(
    "law",
    [
        # f = sqrt(S)/(1 + sqrt(S)).
        "Vmax/(1 + Sobs^(a-1))",
        # f = sqrt(S)/(sqrt(K) + sqrt(S)): the Hill form at a coefficient of 0.5.
        "Vmax/(1 + (K/Sobs)^a)",
    ],
)
def test_vertical_tangent_under_a_pole_reads_infinite_not_zero(tmp_path, monkeypatch, law):
    """A law that leaves 0 like sqrt(S) has an infinite slope, as sqrt(S) reads.

    Oracle: both laws are c*sqrt(S)*(1 + O(sqrt(S))) at 0, so f(e)/e grows as
    1/sqrt(e) and f'(0) is +inf. ``Vmax*sqrt(Sobs)`` itself has always read
    +inf in this entry (the control); these two read 0 before the fix. The
    quotients of ``Model.rhs`` say the same without a dual number: from
    e = 1e-6 to e = 1e-12 the quotient of S' grows by sqrt(1e6) = 1000.

    Tolerance on the growth: f(e)/e is c/(sqrt(e)*(1 + sqrt(e)/c')) with
    c' of order 1, so the ratio is 1000*(1 + O(1e-3)); 1% covers the
    correction ten times over and is far from the ratio of a finite slope (1).
    """
    model = _model(tmp_path, law)
    state = [0.0, Y0, 0.0]
    got = _dual_jacobian(model, state, monkeypatch)
    control = _dual_jacobian(_model(tmp_path, "Vmax*sqrt(Sobs)"), state, monkeypatch)
    assert control[0, 0] == np.inf
    assert got[0, 0] == np.inf
    wide = _rhs_quotient(model, state, 1e-6)[0] + KDEG
    narrow = _rhs_quotient(model, state, 1e-12)[0] + KDEG
    assert narrow / wide == pytest.approx(1000.0, rel=1e-2)


def test_newton_does_not_label_a_root_with_a_vertical_tangent_stable(tmp_path):
    """Where the slope at the root is infinite the root is not called stable.

    Oracle: f = sqrt(S)/(1 + sqrt(S)) makes S at 2*f(S) beside a loss of S, so
    S' is about 2*sqrt(S) > 0 just above 0: the root is left, at a rate no
    eigenvalue states. ``"undetermined"`` is what the certificate gives
    ``Vmax*sqrt(Sobs)``, whose entry was always infinite; before the fix this
    law's entry read 0 and the verdict was ``"stable"``.
    """
    ss = bngsim.Simulator(
        _load(tmp_path, REPRO.format(law="Vmax/(1 + Sobs^(a-1))")), method="ode"
    ).steady_state(method="newton")
    assert ss.root_stability != "stable"


@pytest.mark.parametrize(
    ("law", "s0", "slope"),
    [
        # The divisor 1 + (1e200*S)^2 is past the largest double at S = 1, and
        # f = S/(1 + 1e400*S^2) has f' = -1/(1e400*S^2) there: 0 in a double.
        ("Vmax*Sobs/(1 + (Sobs*big)^2)", 1.0, 0.0),
        # The same with a power the evaluator does not expand into products.
        ("Vmax*Sobs/(1 + (Sobs*big)^2.5)", 1.0, 0.0),
        # exp(1e200) is past the largest double; f' = -1e200/exp(1e200) = 0.
        ("Vmax/(1 + exp(Sobs*big))", 1.0, 0.0),
        # An essential singularity, which holds no leading term:
        # f = 1/(1 + exp(K/S)) is below exp(-K/S), flat to every order at 0.
        ("Vmax/(1 + exp(K/Sobs))", 0.0, 0.0),
        # K/S^2 is a pole of order -2: f = S^2/(S^2 + K), f'(0) = 0.
        ("Vmax/(1 + K/(Sobs*Sobs))", 0.0, 0.0),
        # A Hill coefficient just above 1: f = Vmax*S^1.01/(S^1.01 + K^1.01),
        # f'(0) = 0, though f' goes as S^0.01 and is still about 1.6 at
        # S = 3e-11 (1.01*0.785/0.497): only the order at the point reads 0.
        ("Vmax/(1 + (K/Sobs)^1.01)", 0.0, 0.0),
        # sqrt of a species at 0 that the direction does not move, times and
        # beside one that it does: at T = 0 the laws are 0 and Vmax*S.
        ("Vmax*sqrt(Tobs)*Sobs", 0.0, 0.0),
        ("Vmax*sqrt(Tobs) + Vmax*Sobs", 0.0, VMAX),
        # A power above 1 of a species at 0: 1.5*S^0.5 -> 0.
        ("Vmax*Sobs^h", 0.0, 0.0),
    ],
)
def test_cases_the_two_branches_were_written_for_stay_right(tmp_path, monkeypatch, law, s0, slope):
    """The overflowed divisor and the root read along another species read as before.

    Oracle: the slope by hand, beside each law above. Every case passed before
    the fix: they hold the leading term to the laws that have one, and the
    branch for an overflowed divisor and the skipped chain factor to theirs.

    Tolerance: every expected entry of the S column is -1 or 0 or 1 exactly;
    1e-15 is a rounding of it.
    """
    model = _model(tmp_path, law, s0=s0)
    got = _dual_jacobian(model, [s0, Y0, 0.0], monkeypatch)
    np.testing.assert_allclose(got[:, 0], [Y0 * slope - KDEG, 0.0, 0.0], rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("law", ["Vmax/(1 + K/Sobs)", "Vmax*(Sobs^h)^(1/h)"])
@pytest.mark.parametrize("s", [1e-6, 0.3, 40.0])
def test_slope_above_zero_is_unchanged(tmp_path, monkeypatch, law, s):
    """Off the zero no leading term is held and the Jacobian is the closed form's.

    Oracle: J = [[Y*f'(s) - kdeg, f(s), 0], [0, -kdy, 0], [0, 0, 0]] with
    f = Vmax*s/(K + s), f' = Vmax*K/(K + s)^2 for the first law and f = Vmax*s,
    f' = Vmax for the second. This passed before the fix.

    Tolerance: a handful of multiplies, divides and two pow calls, each good to
    about 1e-16 relative, on values from 1e-6 to 40; 1e-12 leaves room for the
    rounding of (s^1.5)^(1/1.5), whose exponent 1/1.5 is not exact.
    """
    if "^h" in law:
        f, slope = VMAX * s, VMAX
    else:
        f, slope = VMAX * s / (K + s), VMAX * K / (K + s) ** 2
    model = _model(tmp_path, law, s0=s)
    got = _dual_jacobian(model, [s, Y0, 0.0], monkeypatch)
    expected = [[Y0 * slope - KDEG, f, 0.0], [0.0, -KDY, 0.0], [0.0, 0.0, 0.0]]
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-15)


def test_pole_of_the_divisor_inside_the_domain(tmp_path, monkeypatch):
    """A divisor's pole at a state that is not 0 is read the same way.

    Oracle: Vmax/(1 + K/(S - 1)) is Vmax*(S - 1)/(S - 1 + K), with slope
    Vmax/K = 2 at S = 1 from both sides, so dS'/dS = 2*2 - 1 = 3 and the
    Jacobian has a value there. Before the fix the entry read -1. The quotients
    of ``Model.rhs`` from above and below agree with 3.

    Tolerance: 3 is exact (1e-15); the quotients at e = 1e-7 carry a truncation
    of Y*|f''|*e/2 = 8e-7 and a rounding of 1e-9, held to 1e-5 as above.
    """
    model = _model(tmp_path, "Vmax/(1 + K/(Sobs - 1))", s0=1)
    state = [1.0, Y0, 0.0]
    got = _dual_jacobian(model, state, monkeypatch)
    np.testing.assert_allclose(got[0, 0], 3.0, rtol=0.0, atol=1e-15)
    for step in (1e-7, -1e-7):
        np.testing.assert_allclose(_rhs_quotient(model, state, step)[0], 3.0, rtol=0.0, atol=1e-5)


@pytest.mark.parametrize(
    "law", ["Vmax*sqrt(Sobs*Sobs)", "Vmax*(Sobs^2)^(1/2)", *KINK_BESIDE_A_ZERO]
)
def test_kink_written_as_a_root_of_a_square_is_a_tie(tmp_path, monkeypatch, law):
    """sqrt(S*S) is |S|: its two one-sided slopes at 0 differ, as abs(S)'s do.

    Oracle: |S| has slope +1 above 0 and -1 below, so dS'/dS = Y*(+-1) - kdeg
    is 1 from above and -3 from below, which the quotients of ``Model.rhs``
    give from each side. The Jacobian has no value at the kink, and
    ``Model.jacobian`` refuses it with the message it gives ``Vmax*abs(Sobs)``
    by dual numbers (the control). Before the fix the law read 0 from both
    sides, and -1 was returned.

    Tolerance: the side entries are exact (1e-15); |S| is linear on each side,
    so the quotients at 1e-7 carry only the rounding 1e-16/1e-7 = 1e-9, held
    to 1e-6.
    """
    model = _model(tmp_path, law)
    state = np.array([0.0, Y0, 0.0])
    above, tied_above, _ = model._core.fill_dense_dual_jacobian(0.0, state, 1)
    below, tied_below, _ = model._core.fill_dense_dual_jacobian(0.0, state, -1)
    assert tied_above and tied_below
    np.testing.assert_allclose(np.asarray(above)[0, 0], 1.0, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(np.asarray(below)[0, 0], -3.0, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(_rhs_quotient(model, state, 1e-7)[0], 1.0, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(_rhs_quotient(model, state, -1e-7)[0], -3.0, rtol=0.0, atol=1e-6)
    for kinked in (law, "Vmax*abs(Sobs)"):
        with monkeypatch.context() as mp:
            mp.setenv("BNGSIM_ANALYTICAL_FUNCTIONAL_JAC", "0")
            with pytest.raises(SimulationError, match="is 1 from one side and -3 from the other"):
                _model(tmp_path, kinked).jacobian(state)


@pytest.mark.parametrize(
    ("law", "slope"), [("Vmax/(1 + K/Sobs)", VMAX / K), ("Vmax*(Sobs^h)^(1/h)", VMAX)]
)
@pytest.mark.parametrize("jacobian", ["auto", "fd"])
def test_steady_state_sensitivity_through_the_slope_at_zero(
    tmp_path, monkeypatch, law, slope, jacobian
):
    """dY_ss/dz0 at z0 = 0, where the steady state has S = 0, by dual numbers.

    Oracle, the implicit function theorem by hand on the MADE model, with
    f(0) = 0 and f'(0) = slope:

        S' = ks*z0 - kdeg*S              ->  dS*/dz0 = ks/kdeg = 3
        Y' = ky - kdy*Y - f(S)*Y         ->  dY*/dz0 = -Y*f'(0)*3/kdy = -6*slope
        P' = f(S)*Y - kp*P               ->  dP*/dz0 = Y*f'(0)*3/kp = 12*slope

    The model has no closed-form Jacobian, so J is by dual numbers on the
    default path and with ``jacobian="fd"``. ``BNGSIM_NO_FUNCTIONAL_SENS_RHS=1``
    leaves df/dp to dual numbers too: the compiled sensitivity right-hand side
    is NaN for these laws at S = 0 on its own account (it is the symbolic
    derivative, not this path), and the solve is refused with it. Before the
    fix the S column read a slope of 0 and this returned [3, 0, 0].

    Tolerance: a 3x3 triangular solve on entries of order 1 to 24; 1e-9
    relative is well above its rounding and far below the 100% error of a
    slope read as 0.
    """
    monkeypatch.setenv("BNGSIM_NO_FUNCTIONAL_SENS_RHS", "1")
    model = _load(tmp_path, MADE.format(law=law))
    ss = bngsim.Simulator(model, method="ode", jacobian=jacobian).steady_state(
        sensitivity_params=["z0"]
    )
    assert ss.sens_jacobian_source == "automatic-differentiation"
    assert ss.sens_dfdp_source == "automatic-differentiation"
    np.testing.assert_allclose(
        np.asarray(ss.sensitivity).ravel(), [3.0, -6.0 * slope, 12.0 * slope], rtol=1e-9
    )


# ─── Two speeds ──────────────────────────────────────────────────────────────
#
# A leading term is carried only by an evaluation at which one begins
# (``include/bngsim/dual.hpp``, "Two speeds"): every column is evaluated on
# duals that hold a value and a derivative, and a column that met a zero that
# moves under a division, a constant power, a root or a product with another is
# evaluated again on duals that hold leading terms. ``BNGSIM_DUAL_LEADING_TERMS
# =always``, read when a model's dual evaluation is built, puts every column on
# the second kind, which is what every column was on before there were two.

# Laws with no zero and no pole at the states below, beside the file's own.
REGULAR_LAWS = [
    "Vmax*Sobs/(K + Sobs)",
    "Vmax*Sobs^2/(K^2 + Sobs^2)",
    "Vmax*Sobs*exp(-Sobs/K)",
    "Vmax*Sobs/(K + Sobs + Tobs)",
    "Vmax*ln(1 + Sobs)",
    "if(Sobs > a, Vmax, Vmax*Sobs)",
    "Vmax*max(Sobs - a, 0)",
]
ZERO_AND_POLE_LAWS = sorted(FINITE_SLOPES) + [
    "Vmax/(1 + Sobs^(a-1))",
    "Vmax/(1 + (K/Sobs)^a)",
    "Vmax*sqrt(Sobs*Sobs)",
    "Vmax*(Sobs^2)^(1/2)",
    "Vmax*abs(Sobs)",
    "Vmax*sqrt(Sobs)",
    "Vmax*Sobs/(1 + (Sobs*big)^2.5)",
    "Vmax/(1 + exp(K/Sobs))",
    "Vmax/(1 + K/(Sobs*Sobs))",
    "Vmax/(1 + (K/Sobs)^1.01)",
    "Vmax*sqrt(Tobs)*Sobs",
    "Vmax*sqrt(Tobs) + Vmax*Sobs",
    "Vmax*Sobs^h",
    "Vmax*Sobs/Tobs",
    "Vmax*Sobs/(Sobs + Tobs)",
    "Vmax*hypot(Sobs, Tobs)",
    # T held at 0 times or over a value whose slope in S is infinite or no
    # number: 0 all along S (operator* and operator/ in dual.hpp). acosh at 1
    # and asin at 1 begin no leading term; their product's derivative is
    # noted for being no number.
    "Tobs*(Vmax/(1 + (K/Sobs)^a))",
    "Tobs/(1 + Vmax/(1 + (K/Sobs)^a))",
    "(Sobs^(-a))^(-1)/(Tobs^(-1))",
    "Tobs*asin(Sobs)",
    "Tobs/(2 + acosh(Sobs + 1))",
]


def _always_lead_model(tmp_path, monkeypatch, text):
    """The model with every column on duals that hold leading terms.

    The lever is read when the dual evaluation is built, at the first fill, so
    that fill runs here, under it.
    """
    with monkeypatch.context() as mp:
        mp.setenv("BNGSIM_DUAL_LEADING_TERMS", "always")
        model = _load(tmp_path, text)
        model._core.fill_dense_dual_jacobian(0.0, np.asarray(model._core.get_state(), float), 0)
    return model


def _bits(array):
    return np.ascontiguousarray(np.asarray(array, dtype=float)).view(np.uint64)


@pytest.mark.parametrize("s0", [0, 0.3, 1.0])
@pytest.mark.parametrize("law", REGULAR_LAWS + ZERO_AND_POLE_LAWS)
def test_two_speeds_give_the_columns_leading_terms_give(tmp_path, monkeypatch, law, s0):
    """The Jacobian at two speeds is the one with a leading term on every dual.

    Oracle: the same fill with ``BNGSIM_DUAL_LEADING_TERMS=always``, which
    evaluates every column on duals that hold leading terms and none on the
    others. The two must agree to the bit, entry for entry (a NaN and the sign
    of a zero included), with the same ``tied`` and ``jumped``, at the state
    and from each side: a column that begins no leading term is the same
    arithmetic on both kinds of dual, and one that begins one is taken from the
    second kind. No tolerance: any difference is a column evaluated on the
    wrong kind.

    That the lever acts is read off the count of evaluations on leading-term
    duals: all three columns of each fill under it.
    """
    text = NET.format(law=law, s0=s0)
    two_speed = _load(tmp_path, text)
    always = _always_lead_model(tmp_path, monkeypatch, text)
    state = np.asarray(two_speed._core.get_state(), float)
    for side in (0, 1, -1):
        before = always._core.dual_lead_evaluations()
        expected = always._core.fill_dense_dual_jacobian(0.0, state, side)
        assert always._core.dual_lead_evaluations() - before == 3
        got = two_speed._core.fill_dense_dual_jacobian(0.0, state, side)
        assert (got is None) == (expected is None)
        if got is None:
            continue
        assert np.array_equal(_bits(got[0]), _bits(expected[0])), (side, got[0], expected[0])
        assert got[1:] == expected[1:], side


@pytest.mark.parametrize(
    ("law", "s0", "again"),
    [
        # No zero and no pole: nothing is evaluated again, at S = 0 or off it.
        ("Vmax*Sobs/(K + Sobs)", 0, 0),
        ("Vmax*Sobs/(K + Sobs)", 0.3, 0),
        ("Vmax*Sobs^2/(K^2 + Sobs^2)", 0.3, 0),
        # A pole and a fold at S = 0: the S column, and no other. Off S = 0
        # there is neither.
        ("Vmax/(1 + K/Sobs)", 0, 1),
        ("Vmax/(1 + K/Sobs)", 0.3, 0),
        ("Vmax*(Sobs^h)^(1/h)", 0, 1),
        ("Vmax*(Sobs^h)^(1/h)", 0.3, 0),
        ("Vmax*sqrt(Sobs*Sobs)", 0, 1),
        # sqrt(T) at T = 0 begins a leading term along T, which moves it, and
        # none along S or Y, which read it as a constant: one column, not all.
        ("Vmax*sqrt(Tobs)*Sobs", 0.3, 1),
        # S and T both at 0: K/S along S, sqrt(T) along T.
        ("Vmax/(1 + K/Sobs) + Vmax*sqrt(Tobs)", 0, 2),
    ],
)
def test_only_a_column_where_a_leading_term_begins_is_evaluated_again(tmp_path, law, s0, again):
    """A fill evaluates on leading-term duals the columns that begin one only.

    Oracle: the count by hand, from the law. A leading term begins where a
    zero that the column's species moves is divided by, raised to a constant
    power, rooted or multiplied by another such zero; Y is 2 and T is 0 in
    every model here, and T's column moves Tobs alone. So the count of a fill
    is the number of species at 0 that the law reads through one of those,
    which the cost of a law with none rests on: 0 for it.
    """
    model = _model(tmp_path, law, s0)
    state = np.asarray(model._core.get_state(), float)
    assert model._core.fill_dense_dual_jacobian(0.0, state, 0) is not None
    before = model._core.dual_lead_evaluations()
    assert model._core.fill_dense_dual_jacobian(0.0, state, 0) is not None
    assert model._core.dual_lead_evaluations() - before == again


@pytest.mark.previous_engine
@pytest.mark.parametrize(
    "law", ["Vmax/(1 + K/Sobs)", "Vmax*(Sobs^h)^(1/h)", "Vmax*Sobs/(K + Sobs)"]
)
def test_two_speeds_give_the_sensitivity_leading_terms_give(tmp_path, monkeypatch, law):
    """df/dp and the functions' derivatives at two speeds, through a solve.

    Oracle: the steady-state sensitivity of the MADE model with
    ``BNGSIM_DUAL_LEADING_TERMS=always``. The Jacobian, df/dp for each
    parameter and the functions' derivatives are all by dual numbers here (see
    the test above for why), and the same arithmetic follows them, so the two
    agree to the bit.
    """
    monkeypatch.setenv("BNGSIM_NO_FUNCTIONAL_SENS_RHS", "1")
    text = MADE.format(law=law)
    params = ["z0", "K", "Vmax", "ks"]

    def solve(model):
        return bngsim.Simulator(model, method="ode").steady_state(sensitivity_params=params)

    got = solve(_load(tmp_path, text))
    with monkeypatch.context() as mp:
        mp.setenv("BNGSIM_DUAL_LEADING_TERMS", "always")
        always = _load(tmp_path, text)
        expected = solve(always)
    assert always._core.dual_lead_evaluations() > 0
    assert got.sens_dfdp_source == expected.sens_dfdp_source == "automatic-differentiation"
    assert np.array_equal(_bits(got.sensitivity), _bits(expected.sensitivity))


def test_a_note_in_one_thread_runs_nothing_again_in_another(tmp_path):
    """A fill is not run again for a leading term begun in another thread.

    Oracle: the count by hand. Vmax*S/(K + S) at S = 0 begins no leading term,
    so a fill of its model runs no evaluation again
    (test_only_a_column_where_a_leading_term_begins_is_evaluated_again). A
    second thread fills Vmax/(1 + K/S) at S = 0 meanwhile, which begins one in
    its S column at every fill. The fills release the GIL, so the two run at
    once. A note is the thread's own, so the first model's count stays 0
    however the two interleave; a count shared by the threads had the first
    model's columns run again whenever the other thread noted during them.
    """
    quiet = _model(tmp_path, "Vmax*Sobs/(K + Sobs)")
    noting = _model(tmp_path, "Vmax/(1 + K/Sobs)")
    x_quiet = np.asarray(quiet._core.get_state(), float)
    x_noting = np.asarray(noting._core.get_state(), float)
    noting._core.fill_dense_dual_jacobian(0.0, x_noting, 0)
    assert noting._core.dual_lead_evaluations() == 1  # one per fill
    stop = threading.Event()

    def fill_noting():
        while not stop.is_set():
            noting._core.fill_dense_dual_jacobian(0.0, x_noting, 0)

    other = threading.Thread(target=fill_noting)
    other.start()
    try:
        for _ in range(60000):
            quiet._core.fill_dense_dual_jacobian(0.0, x_quiet, 0)
    finally:
        stop.set()
        other.join()
    assert noting._core.dual_lead_evaluations() > 1  # it ran alongside
    assert quiet._core.dual_lead_evaluations() == 0


# ─── Slopes formed from leading terms, and kinks met on a side ───────────────

STATE = np.array([0.0, Y0, 0.0])  # (S, Y, T) of NET at s0 = 0


def _side_slope(model, side):
    """f'(0) from one side by dual numbers: (dS'/dS + kdeg)/Y."""
    got = model._core.fill_dense_dual_jacobian(0.0, STATE, side)
    assert got is not None
    return (np.asarray(got[0], dtype=float)[0, 0] + KDEG) / Y0


def _rhs_slope(model, sign, step=1e-7):
    """f'(0) from one side by a quotient of ``Model.rhs``: no dual numbers."""
    moved = STATE.copy()
    moved[0] += sign * step
    quotient = (np.asarray(model.rhs(moved)) - np.asarray(model.rhs(STATE)))[0] / (sign * step)
    return (quotient + KDEG) / Y0


# law -> f'(0), the same from both sides, by hand.
FORMED_SLOPES = {
    # Vmax*S/(K + S) - Vmax*S/K = -Vmax*S^2/(K*(K + S)): the two leading terms,
    # each (Vmax/K)*S, cancel, and what is left is of order 2. f'(0) = 0.
    "Vmax/(1 + K/Sobs) - Vmax*Sobs/K": 0.0,
    # exp(S/(K + S)) - 1, a zero that holds a leading term read by exp as a
    # plain derivative: f'(0) = 1/K = 2.
    "Vmax*(exp(1/(1 + K/Sobs)) - 1)": 1.0 / K,
    # Vmax*(1 - S)*S/(S^2 + K), a divisor that is a zero plus a pole:
    # f'(0) = Vmax/K = 2.
    "Vmax*(1 - Sobs)/(Sobs + K/Sobs)": VMAX / K,
    # sin(1/K)*S/(1 + S^2): f'(0) = sin(1/K) = sin(2).
    "Vmax*sin(1/K)/(1/Sobs + Sobs)": float(np.sin(1.0 / K)),
    # The negative of the issue's first law: f'(0) = -Vmax/K = -2.
    "-(Vmax/(1 + K/Sobs))": -VMAX / K,
}

# law -> (f'(0+), f'(0-)), by hand. At the state abs and if() give a zero that
# does not move under the pole or the fold (abs'(0) = 0, if() takes its else).
KINKS_MET_ON_A_SIDE = {
    # Vmax*|S|/(K + |S|): +-Vmax/K.
    "Vmax/(1 + K/abs(Sobs))": (VMAX / K, -VMAX / K),
    # Vmax*S/(K + S) above 0, and 0 below.
    "if(Sobs > 0, Vmax/(1 + K/Sobs), 0)": (VMAX / K, 0.0),
    # The same through max: K/max(S, 0) is K/0 = inf below 0, and Vmax over it 0.
    "Vmax/(1 + K/max(Sobs, 0))": (VMAX / K, 0.0),
    # Vmax*((2^h*|S|)^h)^(1/h) = Vmax*2^h*|S|: +-2^1.5.
    "Vmax*((2^h*abs(Sobs))^h)^(1/h)": (2.0**1.5, -(2.0**1.5)),
}


@pytest.mark.parametrize("law", sorted(FORMED_SLOPES))
def test_slope_at_zero_of_a_law_formed_from_leading_terms(tmp_path, law):
    """The dual-number slope at S = 0 is the law's, from both sides and at the state.

    Oracle: f'(0) by hand (FORMED_SLOPES, from each law's closed form), and
    the quotient of ``Model.rhs`` from above, which uses no dual number.

    Tolerance: the hand value to 1e-12, a few roundings of entries of order 1.
    The quotient's step is 1e-7 beside second derivatives of order 1 to 10, so
    it is good to about 1e-6; it is compared at 1e-5.
    """
    model = _model(tmp_path, law)
    want = FORMED_SLOPES[law]
    assert _rhs_slope(model, 1.0) == pytest.approx(want, abs=1e-5)
    for side in (0, 1, -1):
        assert _side_slope(model, side) == pytest.approx(want, abs=1e-12), side
    jac = model.jacobian(STATE)
    assert (np.asarray(jac, dtype=float)[0, 0] + KDEG) / Y0 == pytest.approx(want, abs=1e-12)


@pytest.mark.parametrize("law", sorted(KINKS_MET_ON_A_SIDE))
def test_kink_whose_leading_term_begins_only_on_a_side(tmp_path, monkeypatch, law):
    """Each side's slope is the law's on that side, though the state notes nothing.

    Oracle: the one-sided slopes by hand (KINKS_MET_ON_A_SIDE), and the
    one-sided quotients of ``Model.rhs``. At the state the zero under the pole
    or the fold does not move for abs and if(), so the evaluation at the state
    begins no leading term; from a side it moves, and that evaluation must be
    run again on leading-term duals. Read off the count: the fill from above
    runs the S column again, and that column alone. A fill that kept the plain
    duals' answer on a side would read 0 there. ``Model.jacobian`` by dual
    numbers (the closed form declined, which takes the branch at the state for
    if()) refuses the state.

    Tolerance: as in the test above.
    """
    monkeypatch.setenv("BNGSIM_ANALYTICAL_FUNCTIONAL_JAC", "0")
    model = _model(tmp_path, law)
    above, below = KINKS_MET_ON_A_SIDE[law]
    assert _rhs_slope(model, 1.0) == pytest.approx(above, abs=1e-5)
    assert _rhs_slope(model, -1.0) == pytest.approx(below, abs=1e-5)
    core = model._core
    value = core.fill_dense_dual_jacobian(0.0, STATE, 0)
    assert value is not None and value[1]  # the tie is met at the state
    assert _side_slope(model, 1) == pytest.approx(above, abs=1e-12)
    assert _side_slope(model, -1) == pytest.approx(below, abs=1e-12)
    before = core.dual_lead_evaluations()
    if "max(" not in law:  # max(S, 0) at the tie is S, which moves
        core.fill_dense_dual_jacobian(0.0, STATE, 0)
        assert core.dual_lead_evaluations() == before  # nothing begins at the state
    before = core.dual_lead_evaluations()
    core.fill_dense_dual_jacobian(0.0, STATE, 1)
    assert core.dual_lead_evaluations() - before == 1  # S's column, from above
    with pytest.raises(SimulationError, match="from one side"):
        model.jacobian(STATE)


@pytest.mark.parametrize("law", ["Vmax/(1 + K/abs(Sobs))", "if(Sobs > 0, Vmax/(1 + K/Sobs), 0)"])
def test_newton_calls_a_root_unstable_from_above_unstable(tmp_path, law):
    """A root unstable from S > 0 beside a kink formed from a pole is "unstable".

    Oracle: by hand, dS'/dS = Y*f'(0+) - kdeg = 2*2 - 1 = 3 from above, so S
    grows from any S > 0, and S cannot step below 0: the matrix from above is
    the root's, [[3, 0], [0, -1]] on (S, Y) (T is held by its own law). Before
    the fix both laws read a slope of 0 at the state and from each side, and
    newton labelled the root ``"stable"``.

    Tolerance: the model starts on the root, exact in doubles; 1e-12 allows
    the rounding of the eigensolver on exact entries.
    """
    ss = bngsim.Simulator(_model(tmp_path, law), method="ode", jacobian="fd").steady_state(
        method="newton"
    )
    np.testing.assert_allclose(ss.concentrations, STATE, rtol=0.0, atol=1e-12)
    assert ss.root_stability == "unstable"
    assert np.real(ss.eigenvalues[0]) == pytest.approx(Y0 * VMAX / K - KDEG, abs=1e-12)


# S grows at r*(1 - S/Kc)*S where the guard lets it (S >= 0) and is lost at
# kdeg; S is also made at c*(Y - 2)^2, which is 0 at the root and not at the
# start. Y is made at ky = 2 and lost at kdy = 1.
GUARDED = """begin parameters
    1 r 3
    2 Kc 2
    3 kdeg 1
    4 ky 2
    5 kdy 1
    6 c 1e-9
end parameters
begin species
    1 S() 0
    2 Y() 2.5
end species
begin functions
    1 f() {law}
    2 g() c*(Yobs - 2)^2
end functions
begin reactions
    1 {growth} f
    2 1 0 kdeg
    3 0 2 ky
    4 2 0 kdy
    5 0 1 g
end reactions
begin groups
    1 Sobs 1
    2 Yobs 2
end groups
"""


@pytest.mark.parametrize(
    ("law", "growth"),
    [("if(Sobs < 0, 0, r*(1 - Sobs/Kc))", "1 1,1"), ("r*max(Sobs, 0)*(1 - Sobs/Kc)", "0 1")],
    ids=["if", "max"],
)
def test_newton_discards_a_root_unstable_from_above_beside_a_guard(tmp_path, law, growth):
    """Newton does not return the root at S = 0 that the run leaves.

    Oracle: ``method="integration"`` from the same start ends on S = 4/3,
    Y = 2 (by hand: 3*(1 - S/2) = 1). (0, 2) is a root too, and from S > 0 it
    is unstable: dS'/dS = r - kdeg = 2 (the quotient of ``Model.rhs`` from
    above), and -kdeg = -1 from below, where the guard holds growth at 0. S
    cannot step below 0, so the root is read from above and discarded, and
    newton goes on to the attractor. Read as two sides with different
    verdicts, it was ``"undetermined"``, which newton does not discard, and
    newton returned (0, 2).

    Tolerance: the attractor to 1e-6, the solver's own.
    """
    path = tmp_path / "m.net"
    path.write_text(GUARDED.format(law=law, growth=growth))
    model = bngsim.Model.from_net(str(path))
    root = np.array([0.0, 2.0])
    np.testing.assert_array_equal(np.asarray(model.rhs(root)), [0.0, 0.0])
    step = 1e-7
    above = (np.asarray(model.rhs(root + [step, 0.0])) - np.asarray(model.rhs(root)))[0] / step
    assert above == pytest.approx(2.0, abs=1e-5)
    integrated = bngsim.Simulator(bngsim.Model.from_net(str(path)), method="ode").steady_state(
        method="integration"
    )
    np.testing.assert_allclose(integrated.concentrations, [4.0 / 3.0, 2.0], rtol=1e-6)
    ss = bngsim.Simulator(
        bngsim.Model.from_net(str(path)), method="ode", jacobian="fd"
    ).steady_state(method="newton")
    np.testing.assert_allclose(ss.concentrations, [4.0 / 3.0, 2.0], rtol=1e-6)


def test_newton_keeps_a_root_stable_from_the_side_a_state_is_on(tmp_path, monkeypatch):
    """A root that S > 0 returns to is "stable", whatever the law does below 0.

    Oracle: f = -Vmax*|S|, so S' = -Vmax*|S|*Y - kdeg*S. By hand, at (0, 2)
    dS'/dS is -Y - kdeg = -3 from above and Y - kdeg = 1 from below, the
    one-sided quotients of ``Model.rhs``. S cannot step below 0, and from any
    S > 0 it returns: the matrix from above, [[-3, 0], [0, -1]], is the
    root's, ``"stable"``. A rule that calls a root unstable from either side
    would discard this one for a side no state is on.

    Tolerance: as in test_newton_does_not_certify_a_root_on_a_kink.
    """
    monkeypatch.setenv("BNGSIM_ANALYTICAL_FUNCTIONAL_JAC", "0")
    model = _load(tmp_path, REPRO.format(law="-Vmax*abs(Sobs)"))
    root = np.array([0.0, Y0])
    for sign, slope in ((1.0, -Y0 * VMAX - KDEG), (-1.0, Y0 * VMAX - KDEG)):
        moved = root + [sign * 1e-7, 0.0]
        quotient = (np.asarray(model.rhs(moved)) - np.asarray(model.rhs(root)))[0] / (sign * 1e-7)
        assert quotient == pytest.approx(slope, abs=1e-6)
    ss = bngsim.Simulator(model, method="ode").steady_state(method="newton")
    assert ss.converged
    np.testing.assert_allclose(ss.concentrations, root, rtol=0.0, atol=1e-12)
    assert ss.root_stability == "stable"
    np.testing.assert_allclose(
        sorted(np.real(ss.eigenvalues)), [-Y0 * VMAX - KDEG, -KDY], rtol=0.0, atol=1e-12
    )


def test_newton_reads_both_sides_of_a_kink_away_from_zero(tmp_path, monkeypatch):
    """A kink at S = 1 has two sides a state can be on, and one runs away.

    Oracle: f = 0.5*S - 0.25*|S - 1|, so at Y = 2 S' = -0.5*|S - 1|, by hand,
    with a root at S = 1: S above 1 returns (dS'/dS = -0.5) and S below 1 runs
    away (+0.5), the one-sided quotients of ``Model.rhs``. The root is not an
    attractor, so it is ``"unstable"``, with the spectrum from below: dS'/dY =
    f(1) = 0.5 makes the matrix [[0.5, 0.5], [0, -1]] on (S, Y), with
    eigenvalues 0.5 and -1. A rule that read a kink from above alone would
    call it ``"stable"``.

    Tolerance: as in test_newton_does_not_certify_a_root_on_a_kink.
    """
    monkeypatch.setenv("BNGSIM_ANALYTICAL_FUNCTIONAL_JAC", "0")
    model = _model(tmp_path, "0.5*Sobs - 0.25*abs(Sobs - 1)", s0=1)
    root = np.array([1.0, Y0, 0.0])
    np.testing.assert_array_equal(np.asarray(model.rhs(root)), [0.0, 0.0, 0.0])
    for sign, slope in ((1.0, -0.5), (-1.0, 0.5)):
        moved = root + [sign * 1e-7, 0.0, 0.0]
        quotient = (np.asarray(model.rhs(moved)) - np.asarray(model.rhs(root)))[0] / (sign * 1e-7)
        assert quotient == pytest.approx(slope, abs=1e-6)
    ss = bngsim.Simulator(model, method="ode").steady_state(method="newton")
    assert ss.converged
    np.testing.assert_allclose(ss.concentrations, root, rtol=0.0, atol=1e-12)
    assert ss.root_stability == "unstable"
    assert np.real(ss.eigenvalues[0]) == pytest.approx(0.5, abs=1e-12)


@pytest.mark.parametrize(
    "law",
    [
        "Vmax/(1 + (K/Sobs)^a)*Tobs",
        "Tobs*(Vmax/(1 + (K/Sobs)^a))",
        "Tobs*(Sobs^h)^(1/3)",
        "Tobs*(1 + Vmax/(1 + (K/Sobs)^a))",
        "Tobs/(1 + Vmax/(1 + (K/Sobs)^a))",
        "(Sobs^(-a))^(-1)/(Tobs^(-1))",
        "Tobs*sqrt(Sobs)",
    ],
)
def test_a_factor_held_at_zero_times_a_vertical_tangent_has_slope_zero(tmp_path, law):
    """With T held at 0 the law is 0 at every S, and its slope in S is 0.

    Oracle: by hand, the law is T*g(S), T/g(S) or g(S)/T^(-1) with T = 0, which
    is 0 at every S >= 0 where g is finite, so dS'/dS = -kdeg = -1 from every
    side; the quotient of ``Model.rhs`` from above reads the same. g has an
    infinite slope at S = 0 (a Hill law of coefficient 1/2 in pole form,
    S^(h/3), sqrt(S)), which the product rule multiplied by T = 0 for NaN.
    ``Model.jacobian`` by dual numbers gives the same entry.

    Tolerance: 1e-12 on an exact entry; the quotient's step of 1e-7 is exact
    here too (the law is 0 at both points), compared at 1e-6.
    """
    model = _model(tmp_path, law)
    moved = STATE + [1e-7, 0.0, 0.0]
    quotient = (np.asarray(model.rhs(moved)) - np.asarray(model.rhs(STATE)))[0] / 1e-7
    assert quotient == pytest.approx(-KDEG, abs=1e-6)
    for side in (0, 1, -1):
        got = model._core.fill_dense_dual_jacobian(0.0, STATE, side)
        assert got is not None
        assert np.asarray(got[0], dtype=float)[0, 0] == pytest.approx(-KDEG, abs=1e-12), side


# ─── A column evaluated again for the functions that move along it ──────────

# Four functions over S1, S2 at 0, Y at 2 and T at 0: g begins a pole along
# S1; u = T*T is a constant zero along every column but T's, where it begins
# a leading term of order 2; w = sqrt(S1*S1 + u) reads u and is |S1| at T = 0,
# which only a constant u leaves; v reads g and w and begins a pole along S2.
MULTI = """begin parameters
    1 Vmax 1
    2 K 0.5
    3 kdeg 1
    4 ky 2
    5 kdy 1
end parameters
begin species
    1 S1() 0
    2 S2() 0
    3 Y() 2
    4 T() 0
end species
begin functions
    1 g() Vmax/(1 + K/S1obs)
    2 u() Tobs*Tobs
    3 w() sqrt(S1obs*S1obs + u())
    4 v() g()*S2obs + w() + Vmax/(1 + K/S2obs)
end functions
begin reactions
    1 3 1,3 g
    2 3 2,3 v
    3 3 3,4 w
    4 1 0 kdeg
    5 2 0 kdeg
    6 4 0 kdeg
    7 0 3 ky
    8 3 0 kdy
end reactions
begin groups
    1 S1obs 1
    2 S2obs 2
    3 Tobs 4
end groups
"""


@pytest.mark.parametrize(
    ("state", "again"),
    [
        # S1's column (g's pole, w's S1*S1), S2's (v's pole) and T's (u = T*T).
        ([0.0, 0.0, 2.0, 0.0], 3),
        # S1 off 0: S2's and T's.
        ([0.3, 0.0, 2.0, 0.0], 2),
        # S2 and T off 0: S1's.
        ([0.0, 0.3, 2.0, 0.2], 1),
    ],
)
@pytest.mark.parametrize("replaced", [False, True], ids=["reads", "replaced"])
def test_a_column_evaluated_again_is_the_one_on_leading_terms(
    tmp_path, monkeypatch, state, again, replaced
):
    """Evaluating only the moving functions again gives the leading-term column.

    Oracle: the fill with ``BNGSIM_DUAL_LEADING_TERMS=always`` (see
    test_two_speeds_give_the_columns_leading_terms_give), to the bit, with the
    same ``tied`` and ``jumped``, at the state and from each side. A column
    that begins a leading term evaluates again, on leading-term duals, only
    the functions that read its species; the others hold what they hold with
    no direction. In S1's column at T = 0 that is w reading u, a zero that is
    constant only where u's leading-term dual says so: read without it, w's
    sum holds no leading term and |S1| reads a slope of 0. The count is that of
    the columns that begin one, by hand from the laws. With w's body replaced
    through ``set_function_eval_expression`` by one that reads S2 where it read
    S1, the reads found at load are not w's, and every function is evaluated
    in every column: the same answers, where holding w in S2's column to its
    value with no direction would read |S2|'s slope as 0. The counts are the
    same by hand: S2's column begins a leading term in v and in w.
    """
    two_speed = _load(tmp_path, MULTI)
    always = _always_lead_model(tmp_path, monkeypatch, MULTI)
    x = np.asarray(state, dtype=float)
    if replaced:
        assert two_speed._core.set_function_eval_expression("w", "sqrt(S2obs*S2obs + u())")
        # A new body builds the dual evaluation anew, and the lever is read then.
        with monkeypatch.context() as mp:
            mp.setenv("BNGSIM_DUAL_LEADING_TERMS", "always")
            assert always._core.set_function_eval_expression("w", "sqrt(S2obs*S2obs + u())")
            always._core.fill_dense_dual_jacobian(0.0, x, 0)
    # The lever is on: every column of the fill is evaluated on leading terms.
    before = always._core.dual_lead_evaluations()
    always._core.fill_dense_dual_jacobian(0.0, x, 0)
    assert always._core.dual_lead_evaluations() - before == len(state)
    for side in (0, 1, -1):
        expected = always._core.fill_dense_dual_jacobian(0.0, x, side)
        before = two_speed._core.dual_lead_evaluations()
        got = two_speed._core.fill_dense_dual_jacobian(0.0, x, side)
        assert two_speed._core.dual_lead_evaluations() - before == again, side
        assert (got is None) == (expected is None)
        if got is None:
            continue
        assert np.array_equal(_bits(got[0]), _bits(expected[0])), (side, got[0], expected[0])
        assert got[1:] == expected[1:], side


# A kink that two species cross: A' = a0 + p*min(A, B) - A, and B' the same
# with A and B swapped.
TWO_CROSS = """begin parameters
    1 a0 0.2
    2 p 0.8
    3 kd 1
end parameters
begin species
    1 A() {a}
    2 B() {b}
end species
begin functions
    1 fA() a0 + p*{kink}
    2 fB() a0 + p*{kink}
end functions
begin reactions
    1 0 1 fA
    2 1 0 kd
    3 0 2 fB
    4 2 0 kd
end reactions
begin groups
    1 Aobs 1
    2 Bobs 2
end groups
"""


@pytest.mark.parametrize("start", [(1.0, 1.0), (0.9, 1.2)], ids=["on", "beside"])
@pytest.mark.parametrize(
    ("kink", "jacobian"),
    [
        ("min(Aobs, Bobs)", "fd"),
        ("if(Aobs < Bobs, Aobs, Bobs)", "fd"),
        ("(Aobs + Bobs - abs(Aobs - Bobs))/2", "fd"),
        # rint(1.2) = 1: a law the closed form declines, on the default path.
        ("min(Aobs, Bobs)*rint(1.2)", "auto"),
    ],
)
def test_newton_keeps_a_stable_root_on_a_kink_two_species_cross(tmp_path, kink, jacobian, start):
    """The root A = B = 1 on min(A, B) is stable, and newton does not discard it.

    Oracle, by hand: with a0 = 0.2 and p = 0.8 the root is A = B = 1 (0.2 +
    0.8 is 1.0 in doubles, so ``Model.rhs`` is [0, 0] there). On A < B the
    Jacobian is [[p - 1, 0], [p, -1]], on B < A [[-1, p], [0, p - 1]]: both
    have eigenvalues -0.2 and -1, and every state near the root returns to it.
    ``method="integration"`` from (0.9, 1.2) is the second oracle (1e-6, its
    tolerance). The matrices from above and from below take both columns from
    one side each, slopes of min 0 and 0, or 1 and 1, and are no side's: the
    one from below has the eigenvalue 0.6. Read as a side's, it had newton
    discard the root and fall back to integration. Each side's own matrix is
    not filled, so the root may be "undetermined"; it may not be "unstable".
    """
    text = TWO_CROSS.format(kink=kink, a=start[0], b=start[1])
    model = _load(tmp_path, text)
    assert np.asarray(model.rhs(np.array([1.0, 1.0]))).tolist() == [0.0, 0.0]
    integrated = bngsim.Simulator(model, method="ode").steady_state(method="integration")
    np.testing.assert_allclose(integrated.concentrations, [1.0, 1.0], atol=1e-6)
    ss = bngsim.Simulator(_load(tmp_path, text), method="ode", jacobian=jacobian).steady_state(
        method="newton"
    )
    np.testing.assert_allclose(ss.concentrations, [1.0, 1.0], atol=1e-6)
    assert ss.n_unstable_roots_rejected == 0
    assert ss.method_used == "newton"
    assert ss.root_stability in ("stable", "undetermined")
    if ss.root_stability == "stable":
        np.testing.assert_allclose(np.real(ss.eigenvalues), [-0.2, -1.0], atol=1e-9)


@pytest.mark.parametrize(
    "law",
    [
        "-sqrt(Sobs)/ln(Sobs)",
        "-Sobs^a/ln(Sobs)",
        "Sobs^a/(-ln(Sobs))",
        "-Sobs^a/log10(Sobs)",
        # ln of a zero of order 2: its derivative reads 0, and it moves.
        "-Sobs^a/ln(Sobs*Sobs)",
        "-sqrt(Sobs)/ln(Sobs^2)",
    ],
)
def test_a_root_over_a_logarithm_is_not_read_with_slope_zero(tmp_path, monkeypatch, law):
    """f = -sqrt(S)/ln(S) at S = 0 is 0, with the slope +inf from above.

    Oracle: f'(S) = -1/(2*sqrt(S)*ln(S)) + 1/(sqrt(S)*ln(S)^2) grows without
    bound as S -> 0+, and so do the quotients of ``Model.rhs`` from above as
    the step shrinks: about 144 at 1e-6, 3051 at 1e-9 and 72380 at 1e-12
    over ln(S), and half that over ln(S*S) = 2*ln(S). The bounds below are
    below both: more than 50 at 1e-6, and ten times as much at each step a
    thousand times shorter, where the growth is about 21 times. S' > 0 for
    small S > 0, so the root is no attractor. A zero of order below 1 over a
    divisor that moves and is infinite has a slope that turns on how fast the
    divisor grows (0 over exp(1/S), infinite over ln(S)), and the entry may be
    +inf or NaN; it may not be the -1 that a slope of 0 gives, and newton may
    not certify the root "stable". ln(S) moves, and so does ln(S*S), whose derivative reads
    0 at S = 0, so neither is the divisor held infinite (S^a/T^(-1) at
    T = 0) under which the slope is 0.
    """
    text = REPRO.format(law=law)
    model = _load(tmp_path, text)
    state = np.array([0.0, Y0])
    assert np.asarray(model.rhs(state)).tolist() == [0.0, 0.0]
    quotients = [_rhs_quotient(model, state, h)[0] for h in (1e-6, 1e-9, 1e-12)]
    assert quotients[0] > 50 and quotients[1] > 10 * quotients[0], quotients
    assert quotients[2] > 10 * quotients[1], quotients
    with monkeypatch.context() as mp:
        mp.setenv("BNGSIM_ANALYTICAL_FUNCTIONAL_JAC", "0")
        for side in (0, 1):
            got = model._core.fill_dense_dual_jacobian(0.0, state, side)
            slope = np.asarray(got[0], float).ravel()[0]
            assert not np.isfinite(slope), (side, slope)
    ss = bngsim.Simulator(_load(tmp_path, text), method="ode").steady_state(method="newton")
    assert ss.root_stability != "stable"
