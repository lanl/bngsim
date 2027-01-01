"""A pool that runs out under an outflow steep at 0 (issue #1630).

S is fed at `kin` and leaves at ``Vmax*E*S^h/(Kh^h + S^h)`` with a small h. It falls until the two
balance, at ``Kh*(x/(1 - x))^(1/h)`` with ``x = kin/(Vmax*E)``: 2.5e-70 for h = 0.01, and 1.9e-301
for the issue's h = 0.001. On its way the law's derivative goes from 1 to 1e68. CVODES kept a
Jacobian from there, whose Newton corrections are almost nothing, and took its own predictor for
the solution: a run came back with S = 1e60 and only a notice. Where it did not, the predictor
landed below 0, where the power is not a number, and the run stopped, stalled or never returned.

The oracle is the balance above, the mass balance ``S + P = S(0) + kin*t``, and, for the
sensitivity columns, the derivative of the balance.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest

_LAW = "Vmax*(S_obs^(h-1))/((Kh^h)+(S_obs^h))"
_SPELLINGS = {
    "no condition": _LAW,
    "S == 0": f"if(S_obs == 0, 0, {_LAW})",
    "0 != S": f"if(0 != S_obs, {_LAW}, 0)",
    "S > 0": f"if(S_obs > 0, {_LAW}, 0)",
}
_NET = """begin parameters
    1 Vmax {vmax}
    2 Kh {kh}
    3 h {h}
    4 kin {kin}
end parameters
begin species
    1 S() {s0}
    2 P() 0
    3 E() 3
end species
begin functions
    1 f() {law}
end functions
begin reactions
    1 1,3 2,3 f
    2 0 1 kin
end reactions
begin groups
    1 S_obs 1
end groups
"""
_TOLERANCES = [(1e-4, 1e-6), (1e-6, 1e-8), (1e-8, 1e-8), (1e-10, 1e-12)]


def _model(tmp_path, law=_LAW, h=0.01, kin=0.5, s0=0.1, vmax=1.0, kh=2.0):
    path = tmp_path / "pool.net"
    path.write_text(_NET.format(law=law, h=h, kin=kin, s0=s0, vmax=vmax, kh=kh))
    return bngsim.Model.from_net(str(path))


def _balance(h, kin, vmax=1.0, kh=2.0):
    x = kin / (3 * vmax)
    return kh * math.exp(math.log(x / (1 - x)) / h)


def _run(model, rtol, atol, **kwargs):
    kwargs.setdefault("codegen", False)
    kwargs.setdefault("switches", "held")
    return bngsim.Simulator(model, method="ode", **kwargs).run(
        t_span=(0.0, 5.0), n_points=6, rtol=rtol, atol=atol, timeout=60
    )


@pytest.mark.parametrize("tolerances", _TOLERANCES, ids=lambda t: f"rtol={t[0]:g}")
@pytest.mark.parametrize("spelling", _SPELLINGS)
@pytest.mark.parametrize(
    "h, kin", [(0.001, 1.0), (0.01, 0.1), (0.01, 0.5), (0.05, 0.1), (0.1, 0.1)]
)
def test_the_pool_settles_at_its_balance(tmp_path, h, kin, spelling, tolerances):
    rtol, atol = tolerances
    result = _run(_model(tmp_path, _SPELLINGS[spelling], h=h, kin=kin), rtol, atol)
    s, p = np.asarray(result.species)[:, :2].T
    allowed = 100 * rtol + 100 * atol
    assert abs(s[1:] - _balance(h, kin)).max() < allowed
    assert abs(s + p - (0.1 + kin * np.asarray(result.time))).max() < allowed


@pytest.mark.parametrize("codegen", [False, True])
@pytest.mark.parametrize("spelling", _SPELLINGS)
def test_the_issue_as_reported(tmp_path, spelling, codegen):
    model = _model(tmp_path, _SPELLINGS[spelling], h=0.001, kin=1.0, s0=1e-6)
    result = bngsim.Simulator(model, method="ode", codegen=codegen).run(
        t_span=(0.0, 5.0), n_points=2, rtol=1e-10, atol=1e-12, max_steps=500, timeout=60
    )
    assert np.asarray(result.species)[-1][:2] == pytest.approx([0.0, 5.000001], abs=1e-9)
    assert result.solver_stats["n_steps"] < 500


@pytest.mark.parametrize("rtol", [1e-6, 1e-8])
@pytest.mark.parametrize("numerator", ["S^h", "S*S^(h-1)"])
@pytest.mark.parametrize("h, guard", [(0.01, "S != 0"), (0.1, "S != 0"), (0.1, "S > 0")])
def test_the_same_law_in_sbml(h, guard, numerator, rtol):
    """bngsim reads S^h at 0 where S is below it. A step was then solved below 0, and the pool
    hopped about 0: S(5) was -0.09, 4e9 and 0.0295 for these three."""
    model = bngsim.Model.from_antimony_string(
        f"""model pool
          compartment C = 1; species S in C, P in C; S = 0.1; P = 0
          E = 3; h = {h}; Kh = 2; kin = 0.1
          J1: S -> P; piecewise(E*{numerator}/((Kh^h)+(S^h)), {guard}, 0)
          J2: -> S; kin
        end"""
    )
    s, p = np.asarray(_run(model, rtol, rtol * 1e-2).species)[-1][:2]
    assert (s, p) == pytest.approx((0.0, 0.6), abs=100 * rtol)


@pytest.mark.parametrize("t_end", [20.0, 50.0, 100.0, 300.0])
def test_a_pool_does_not_come_back_to_the_same_state_for_ever(t_end):
    """It rests at 3.5e-11, and goes above and below 0 on its way there. With the same first step
    after each crossing it came back to the same states without end: to 50 and to 100 it did not
    return, and to 300 it was refused after 1,000 crossings."""
    model = bngsim.Model.from_antimony_string(
        "species S = 1; R1: -> S; 0.1 - piecewise(S^0.12/(0.5 + S^0.12), S > 0, 0);"
    )
    result = bngsim.Simulator(model, "ode", codegen=False).run(
        t_span=(0.0, t_end), n_points=11, rtol=1e-5, atol=1e-9, timeout=30
    )
    assert np.asarray(result.species)[-1, 0] == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize("spelling", _SPELLINGS)
def test_a_balance_below_the_smallest_double_is_refused(tmp_path, spelling):
    """The balance is 1e-1463 here, so no S can stand for it. The run used not to return."""
    assert _balance(0.001, 0.1) == 0.0
    with pytest.raises(bngsim.SimulationError, match=r"S\(\) runs out there"):
        _run(_model(tmp_path, _SPELLINGS[spelling], h=0.001, kin=0.1), 1e-6, 1e-8)


@pytest.mark.parametrize("rtol", [1e-6, 1e-8])
@pytest.mark.parametrize("h, kin", [(0.05, 0.5), (0.1, 0.1), (0.2, 0.1)])
def test_the_columns_of_a_settled_pool(tmp_path, h, kin, rtol):
    """At the balance P gains all that is fed, so dP/dkin = 5 - dS/dkin, and S's own column is the
    balance's derivative."""
    model = _model(tmp_path, h=h, kin=kin)
    result = _run(model, rtol, rtol * 1e-2, codegen=None, sensitivity_params=["kin", "Kh"])
    s_kin, p_kin = np.asarray(result.sensitivities)[-1, :2, 0]
    x = kin / 3
    balance_by_kin = _balance(h, kin) / h / (x * (1 - x)) / 3
    assert s_kin == pytest.approx(balance_by_kin, rel=1e-3, abs=1e-5)
    assert s_kin + p_kin == pytest.approx(5.0, abs=1e-4)
    s_kh, p_kh = np.asarray(result.sensitivities)[-1, :2, 1]
    assert s_kh == pytest.approx(_balance(h, kin) / 2, rel=1e-3, abs=1e-5)
    assert s_kh + p_kh == pytest.approx(0.0, abs=1e-4)


@pytest.mark.parametrize("tolerances", _TOLERANCES, ids=lambda t: f"rtol={t[0]:g}")
@pytest.mark.parametrize("spelling", ["S == 0", "0 != S", "S > 0"])
@pytest.mark.parametrize("h", [0.1, 0.2, 0.5])
def test_a_pool_that_nothing_feeds_empties(tmp_path, h, spelling, tolerances):
    """Its root goes below every double, and there is no balance to refuse."""
    rtol, atol = tolerances
    model = _model(tmp_path, _SPELLINGS[spelling], h=h, kin=0.0)
    s, p = np.asarray(_run(model, rtol, atol).species)[-1, :2]
    assert abs(s) <= 10 * atol
    assert p == pytest.approx(0.1, abs=10 * atol)


@pytest.mark.parametrize("guard", ["S > 0", "S != 0"])
@pytest.mark.parametrize("h", [0.3, 0.5, 0.9])
def test_an_emptied_pool_with_steps_downstream(h, guard):
    model = bngsim.Model.from_antimony_string(
        "model m\n compartment C = 1; species S in C, P in C, Q in C; S = 1; P = 0; Q = 0\n"
        f" J1: S -> P; piecewise(S*S^(h-1)/(1 + S^h), {guard}, 0)\n J2: P -> Q; 0.05*P\n"
        f" h = {h}\nend"
    )
    result = bngsim.Simulator(model, method="ode").run(
        t_span=(0.0, 100.0), n_points=11, timeout=60
    )
    s, p, q = np.asarray(result.species)[-1, :3]
    assert abs(s) < 1e-7
    assert p + q == pytest.approx(1.0, abs=1e-6)
    # P decays from the moment the pool is empty, 1/(1 - h) + 1.
    (p_mid,) = np.asarray(result.species)[5, 1:2]
    assert p == pytest.approx(p_mid * math.exp(-0.05 * 50), rel=1e-4)


@pytest.mark.parametrize("law", ["k*sqrt(S)", "k*S^0.5", "k*S^0.3/(1 + S^0.3)"])
def test_an_emptied_pool_under_a_plain_law(law):
    """At 0 its slope is infinite, and the closed-form Jacobian gives way to the difference
    quotient. For k*sqrt(S) at its defaults a run came back with S = -9e-4 for 0."""
    for s0, k, kq in [(1.0, 1.0, 0.05), (7.83, 0.962, 0.0), (1.49, 1.5, 0.0)]:
        model = bngsim.Model.from_antimony_string(
            "model m\n compartment C = 1; species S in C, P in C, Q in C; P = 0; Q = 0\n"
            f" S = {s0}\n J1: S -> P; {law}\n J2: P -> Q; {kq}*P\n k = {k}\nend"
        )
        result = bngsim.Simulator(model, method="ode", codegen=False).run(
            t_span=(0.0, 200.0), n_points=11, timeout=60
        )
        s, p, q = np.asarray(result.species)[-1, :3]
        assert abs(s) < 1e-6
        assert p + q == pytest.approx(s0, abs=1e-6)


def test_a_balance_near_the_tolerance_does_not_hop(tmp_path):
    """2e-14 with atol 1e-14: a run went below 0 and back in steps of 3e-12 without end."""
    model = _model(tmp_path, _SPELLINGS["S == 0"], h=0.05, kin=0.5, s0=1.0)
    result = _run(model, 1e-12, 1e-14)
    assert np.asarray(result.species)[-1, 0] == pytest.approx(_balance(0.05, 0.5), abs=1e-13)
    assert result.solver_stats["n_steps"] < 3000


def test_an_emptied_pool_does_not_come_back():
    """Emptied in a step of order 2, it went from 0 to 1e-11 and back without end."""
    model = bngsim.Model.from_antimony_string(
        "model m\n compartment C = 1; species S in C, P in C, Q in C; S = 0.00249; P = 0; Q = 0\n"
        " J1: S -> P; 0.8632*S^0.219\n J2: P -> Q; P\nend"
    )
    result = bngsim.Simulator(model, method="ode", codegen=False).run(
        t_span=(0.0, 100.0), n_points=11, rtol=1e-8, atol=1e-10, timeout=60
    )
    assert np.asarray(result.species)[-1] == pytest.approx([0.0, 0.0, 0.00249], abs=1e-8)
    assert result.solver_stats["n_steps"] < 2000


def test_emptying_a_pool_costs_few_jacobians():
    """It is found empty from its rate at the smallest double. Walked down there step by step, it
    took 850."""
    chain = [f"X{i}" for i in range(40)]
    model = bngsim.Model.from_antimony_string(
        f"model m\n compartment C = 1; species S in C, {', '.join(x + ' in C' for x in chain)}\n"
        f" S = 0.5; {'; '.join(x + ' = 0' for x in chain)}\n"
        " J1: S -> X0; piecewise(S*S^(-0.075), S != 0, 0)\n"
        + "\n".join(f" R{i}: X{i} -> X{i + 1}; 0.3*X{i}" for i in range(39))
        + "\nend"
    )
    result = bngsim.Simulator(model, method="ode", codegen=False).run(
        t_span=(0.0, 50.0), n_points=11
    )
    assert abs(np.asarray(result.species)[-1, 0]) < 1e-7
    assert result.solver_stats["n_jac_evals"] < 200


def test_a_power_that_is_harmless_at_zero_costs_no_jacobians():
    """A fades to 0 and below by rounding, where A^2.5 is not a number. Nothing turns on that, and
    a rescue at each such step took five times as many Jacobians."""
    chain = [f"X{i}" for i in range(40)]
    model = bngsim.Model.from_antimony_string(
        f"model m\n compartment C = 1; species A in C, {', '.join(x + ' in C' for x in chain)}\n"
        f" A = 1; {'; '.join(x + ' = 0' for x in chain)}\n"
        " J1: A -> ; A\n J2: -> X0; A^2.5/(0.5^2.5 + A^2.5)\n"
        + "\n".join(f" R{i}: X{i} -> X{i + 1}; 0.3*X{i}" for i in range(39))
        + "\nend"
    )
    result = bngsim.Simulator(model, method="ode", codegen=False).run(
        t_span=(0.0, 200.0), n_points=101
    )
    assert result.solver_stats["n_jac_evals"] < 80


def test_a_law_that_ends_is_still_refused():
    """X falls at 1 whatever X is, and ln(X) has no value past 0: there is no positive state to go
    on from, and none is made up."""
    model = bngsim.Model.from_antimony_string(
        "model ends\n X = 1; Y = 0\n X' = -1 + 0*Y\n Y' = ln(X)\nend"
    )
    with pytest.raises(bngsim.SimulationError):
        bngsim.Simulator(model, method="ode", codegen=False).run(
            t_span=(0.0, 3.0), n_points=4, rtol=1e-6, atol=1e-8, timeout=60
        )


@pytest.mark.parametrize(
    "h, k, s0, kin, kq, t_end, rtol, atol",
    [
        (0.097, 6.8399, 2.83088, 2.0741e-4, 1.0, 100.0, 1e-6, 1e-9),
        (0.268, 9.4415, 1.36e-3, 4.73e-6, 0.05, 1000.0, 1e-8, 1e-8),
        (0.134, 3.375, 0.02409, 1.1029e-4, 1.0, 1000.0, 1e-6, 1e-9),
        (0.106, 0.1019, 0.49531, 2.23e-6, 0.05, 100.0, 1e-8, 1e-10),
    ],
)
def test_a_pool_fed_slowly_is_rescued_above_zero(h, k, s0, kin, kq, t_end, rtol, atol):
    """S' = kin - k S^h, balanced at (kin/k)^(1/h). The solve that fails there has every component
    above 0. With the rescue kept to one that runs out, CVODES gave up on each of these."""
    model = bngsim.Model.from_antimony_string(
        f"model m\n species S = {s0}, P = 0, Q = 0; J0: -> S; {kin};"
        f" J1: S -> P; {k}*S^{h}; J2: P -> Q; {kq}*P;\nend"
    )
    result = bngsim.Simulator(model, "ode", codegen=False).run(
        (0.0, t_end), 11, rtol=rtol, atol=atol, timeout=30
    )
    s, p, q = np.asarray(result.species)[-1]
    allowed = 100 * (rtol + atol)
    assert s == pytest.approx((kin / k) ** (1 / h), abs=allowed)
    assert s + p + q == pytest.approx(s0 + kin * t_end, abs=allowed)


# --- beside other species -----------------------------------------------------
# What random models of two and three species found: each of these returned a number that was
# wrong, with no error, on an earlier form of the guard.


def _run_beside(body: str, t_end: float, codegen: bool, jacobian: str = "auto"):
    model = bngsim.Model.from_antimony_string(f"model m\n {body}\nend")
    sim = bngsim.Simulator(model, "ode", codegen=codegen, jacobian=jacobian)
    return np.asarray(sim.run((0.0, t_end), 5).species)[-1]


@pytest.mark.parametrize("codegen", [False, True])
@pytest.mark.parametrize("x0, k", [(0.01, 0.151), (1.0, 6.632), (2.0, 1.01), (2.0, 7.44)])
def test_a_pool_nothing_feeds_does_not_come_back(x0, k, codegen):
    """X' = -k sqrt(X). A correction of exactly 0 passed for a solved step."""
    x = _run_beside(f"species X = {x0}; J1: X -> ; {k}*X^0.5;", 10.0, codegen)
    assert abs(x[0]) < 1e-6


@pytest.mark.parametrize("codegen", [False, True])
def test_a_species_drained_below_zero_keeps_its_other_rates(codegen):
    """X' = -0.292 sqrt(X) - 0.541 Y^3 goes on below 0 by the second term, with X' = -0.541 Y^3
    exactly there. Against the Jacobian of X = 0 it stopped at -5.67."""
    body = "species X = 0.1, Y = 1; J1: X -> ; 0.292*sqrt(X); J2: X -> ; 0.541*Y; J3: -> Y; 0.3;"
    # On X > 0 to t1, then X' = -0.541 (1 + 0.3 t).
    from scipy.integrate import solve_ivp

    def empties(t, x):
        return x[0]

    empties.terminal = True
    first = solve_ivp(
        lambda t, x: [-0.292 * max(x[0], 0.0) ** 0.5 - 0.541 * (1 + 0.3 * t)],
        (0, 5),
        [0.1],
        events=empties,
        rtol=1e-11,
        atol=1e-13,
    )
    t1 = first.t_events[0][0]
    exact = -0.541 * ((10 - t1) + 0.15 * (100 - t1**2))
    x = _run_beside(body, 10.0, codegen)
    assert x[0] == pytest.approx(exact, rel=1e-5)
    assert x[1] == pytest.approx(4.0, rel=1e-7)


@pytest.mark.parametrize("codegen", [False, True])
@pytest.mark.parametrize("jacobian", ["auto", "fd"])
@pytest.mark.parametrize("y0, k, a", [(0.1, 3.32, 0.75), (2.0, 6.67, 2.57)])
def test_a_blowup_beside_an_emptied_pool_is_refused(y0, k, a, jacobian, codegen):
    """Z' = -a (1 + Z^2) - 0.1 sqrt(Y) has no solution past its blow-up. The NaN of sqrt(Y) hid the
    infinity of Z^2, Z was read at 0, and the run returned Z = -1.3e154."""
    body = (
        f"species Y = {y0}, Z = 0.1; J1: Y -> ; {k}*Y^0.5; J2: Z -> ; {a}*(1 + Z*Z);"
        " J3: Z -> ; 0.1*Y^0.5;"
    )
    with pytest.raises(bngsim.SimulationError):
        _run_beside(body, 12.0, codegen, jacobian)


@pytest.mark.parametrize("codegen", [False, True])
def test_a_species_read_beside_an_emptied_pool_keeps_its_value_below_zero(codegen):
    """Y and Z circle through 0 and read nothing of X, whose law reads Z too. Below 0 by less than
    1e6 atols, Z was read at 0 in every law wherever X's could not be read: 2.7e-4 off."""
    circle = "J3: -> Y; 4.568*ln(1+Z); J4: Z -> ; 2.894*ln(1+Y);"
    beside = " J1: X -> ; 2.387*X^0.3; J2: X -> ; 1.058*ln(1+Z);"
    alone = _run_beside(f"species Y = 0.1, Z = 1; {circle}", 10.0, codegen)
    both = _run_beside(f"species X = 1, Y = 0.1, Z = 1; {circle}{beside}", 10.0, codegen)
    assert both[1:] == pytest.approx(alone, abs=2e-5)
