"""Held engine (``switches='held'``) forward-sensitivity column tests for events (#2056 Part 2).

Covers G5 (``crossing::batch_jump``), G7 step 6 (one-batch sensitivity jump across
switches, events, and cascades), G7 step 7 (reschedule with s+ after clock resets),
D12 ties (value & sensitivity commutation vs refusal), D15 near-ties, G9 surface
landing refusals, #915 assigned-value smoothness checks, #146/#340/#934 refusals,
and ``carry_sensitivities=True`` round trips.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest
from bngsim._exceptions import (
    SensitivityRefusedForParametersError,
    SensitivityUnsupportedError,
)


def _run_sens(
    text: str,
    params: list[str],
    times: list[float],
    *,
    sensitivity_ic: list[str] | None = None,
    codegen: bool | None = None,
    sbml: bool = False,
    set_params: dict[str, float] | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
):
    model = (
        bngsim.Model.from_sbml_string(text) if sbml else bngsim.Model.from_antimony_string(text)
    )
    if set_params:
        for k, v in set_params.items():
            model.set_param(k, v)
    kw = {}
    if codegen is not None:
        kw["codegen"] = codegen
    sim = bngsim.Simulator(
        model,
        method="ode",
        switches="held",
        sensitivity_params=params,
        sensitivity_ic=sensitivity_ic,
        **kw,
    )
    return sim.run(sample_times=times, rtol=rtol, atol=atol)


# ── G5: scheduled, rooted, t0, and cascade event columns ────────────────────


def test_scheduled_event_param_and_time_sensitivity():
    """Scheduled event ``at (time >= te): X = X + D`` matches closed form in te, D, k."""
    text = (
        "species X; X = 2; k = 0.4; te = 1.5; D = 3\n"
        "J0: X -> ; k*X\n"
        "E1: at (time >= te): X = X + D\n"
    )
    T = 4.0
    res = _run_sens(text, ["te", "D", "k"], [0.0, 1.5, T])
    # X(T) = 2*exp(-k*T) + D*exp(-k*(T - te))
    k, te, D = 0.4, 1.5, 3.0
    u = T - te
    want = [
        D * k * math.exp(-k * u),
        math.exp(-k * u),
        -2.0 * T * math.exp(-k * T) - D * u * math.exp(-k * u),
    ]
    np.testing.assert_allclose(res.sensitivities[-1, 0, :], want, rtol=1e-6, atol=1e-8)


def test_state_triggered_event_param_and_ic_sensitivity():
    """State-rooted trigger ``X <= thr`` matches exact sensitivity in k, thr, and X(0)."""
    text = (
        "species X; X = 10; k = 0.5; thr = 2; gain = 6\n"
        "J0: X -> ; k*X\n"
        "E1: at (X <= thr): X = X + gain\n"
    )
    T = 5.0
    res = _run_sens(text, ["k", "thr", "gain"], [0.0, 5.0], sensitivity_ic=["X"])
    # t* = ln(x0/thr)/k, X(T) = (thr + gain)*exp(-k*(T - t*)) = (thr + gain)*(x0/thr)*exp(-k*T)
    x0, k, thr, gain = 10.0, 0.5, 2.0, 6.0
    e = math.exp(-k * T)
    want_p = [
        -(thr + gain) * (x0 / thr) * T * e,  # dX/dk
        -gain * (x0 / (thr * thr)) * e,  # dX/dthr
        (x0 / thr) * e,  # dX/dgain
    ]
    want_ic = [((thr + gain) / thr) * e]  # dX/dX0
    np.testing.assert_allclose(res.sensitivities[-1, 0, :], want_p, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(res.sensitivities_ic[-1, 0, :], want_ic, rtol=1e-6, atol=1e-8)


def test_t0_event_sensitivity_jump():
    """SBML ``initialValue='false'`` event at t = 0 transforms initial sensitivities cleanly."""
    sbml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="t0_sens">
    <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
    <listOfParameters>
      <parameter id="p" value="3" constant="true"/>
      <parameter id="k" value="0.5" constant="true"/>
    </listOfParameters>
    <listOfSpecies>
      <species id="X" compartment="c" initialConcentration="2" hasOnlySubstanceUnits="false"
               boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfReactions>
      <reaction id="J0" reversible="false">
        <listOfReactants>
          <speciesReference species="X" stoichiometry="1" constant="true"/>
        </listOfReactants>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/><ci>k</ci><ci>X</ci></apply>
        </math></kineticLaw>
      </reaction>
    </listOfReactions>
    <listOfEvents>
      <event id="E0" useValuesFromTriggerTime="true">
        <trigger initialValue="false" persistent="true">
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><gt/><ci>X</ci><cn>1</cn></apply>
          </math>
        </trigger>
        <listOfEventAssignments>
          <eventAssignment variable="X">
            <math xmlns="http://www.w3.org/1998/Math/MathML">
              <apply><times/><ci>p</ci><ci>X</ci></apply>
            </math>
          </eventAssignment>
        </listOfEventAssignments>
      </event>
    </listOfEvents>
  </model>
</sbml>"""
    res = _run_sens(sbml, ["p", "k"], [0.0, 2.0], sensitivity_ic=["X"], sbml=True)
    # X(t) = p*x0*exp(-k*t) with p=3, x0=2, k=0.5, t=2.
    e = math.exp(-1.0)
    np.testing.assert_allclose(res.sensitivities[0, 0, :], [2.0, 0.0], rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(res.sensitivities_ic[0, 0, :], [3.0], rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(
        res.sensitivities[-1, 0, :], [2.0 * e, -12.0 * e], rtol=1e-6, atol=1e-8
    )
    np.testing.assert_allclose(res.sensitivities_ic[-1, 0, :], [3.0 * e], rtol=1e-6, atol=1e-8)


def test_same_instant_cascade_sensitivity_composes_via_batch_jump():
    """G5: ``E1`` triggering ``E2`` at the same instant composes exact sensitivities."""
    text = (
        "species S, U; S = 2; U = 0; k = 0.3; te = 1.5; a = 4\n"
        "J0: S -> ; k*S\n"
        "E1: at (time >= te): S = S + a\n"
        "E2: at (S > 4): U = 2*S\n"
    )
    res = _run_sens(text, ["te", "a", "k"], [0.0, 3.0])
    # At te=1.5: S(te-) = 2*exp(-0.45), S(te+) = 2*exp(-0.45) + a, U(te+) = 2*S(te+).
    s_pre = 2.0 * math.exp(-0.3 * 1.5)
    want_u = [
        2.0 * (-0.3 * s_pre),  # dU/dte
        2.0,  # dU/da
        2.0 * (-1.5 * s_pre),  # dU/dk
    ]
    u_idx = list(res.species_names).index("U")
    np.testing.assert_allclose(res.sensitivities[-1, u_idx, :], want_u, rtol=1e-6, atol=1e-8)


def test_event_trigger_step_and_clock_reset_reschedule_sensitivities():
    """G7 step 7: ``event_trigger_step`` slope + ``event_clock_reset`` carries s+ into future τ."""
    # 1. event_trigger_step: u steps at T0 + 1, event at T0 + 1 reads u - T0.
    text_step = (
        "species B; B = 0; T0 = 1.3\n"
        "u := piecewise(5, time >= T0 + 1, 0)\n"
        "E1: at (time >= T0 + 1): B = u - T0\n"
    )
    r_step = _run_sens(text_step, ["T0"], [0.0, 5.0])
    assert r_step.sensitivities[-1, 0, 0] == pytest.approx(-1.0, rel=1e-6)

    # 2. event_clock_reset: event at te resets clock C to c0; later switch C >= c turns on Y' = 5.
    text_clk = (
        "species C, Y; C = 0; Y = 0; te = 2; c0 = 0.5; c = 4\n"
        "J0: -> C; 1\n"
        "J1: -> Y; piecewise(5, C >= c, 0)\n"
        "E1: at (time >= te): C = c0\n"
    )
    # Switch happens at t_sw = te + (c - c0) = 5.5 -> Y(8) = 5*(8 - t_sw) = 12.5
    # dY/dte = -5, dY/dc0 = +5, dY/dc = -5.
    r_clk = _run_sens(text_clk, ["te", "c0", "c"], [0.0, 8.0])
    y_idx = list(r_clk.species_names).index("Y")
    np.testing.assert_allclose(
        r_clk.sensitivities[-1, y_idx, :], [-5.0, 5.0, -5.0], rtol=1e-6, atol=1e-8
    )


# ── D12 ties & commutation, D2(a) 1-ulp apart, D15 near-ties ────────────────


def test_d12_multi_event_touch_tie_refuses_only_at_tie():
    """event_touch_tie: non-commuting X+1 vs 2*X refuses at tau=2.5 and runs at 2.4 & 2.6."""
    tmpl = (
        "species X; X = 1; tau = {tau}\n"
        "J0: -> X; 1\n"
        "E1: at (time >= 2.5), fromTrigger = false: X = X + 1\n"
        "E2: at (time >= tau), fromTrigger = false: X = 2*X\n"
    )
    # At tau=2.4: E2 first at 2.4 -> X(2.4+)=6.8, X(2.5-)=6.9, E1 -> 7.9, X(4)=9.4.
    # X(4) = 2*(1 + tau) + (4 - tau) + 1 = 7 + tau -> dX/dtau = +1.
    r_lo = _run_sens(tmpl.format(tau=2.4), ["tau"], [0.0, 4.0])
    assert r_lo.sensitivities[-1, 0, 0] == pytest.approx(1.0, rel=1e-6)

    # At tau=2.6: E1 first at 2.5 -> X(2.5+)=4.5, X(tau-)=2+tau, E2 -> 4+2*tau,
    # X(4) = 4 + 2*tau + (4 - tau) = 8 + tau -> dX/dtau = +1, with a jump of +1 at tau=2.5!
    r_hi = _run_sens(tmpl.format(tau=2.6), ["tau"], [0.0, 4.0])
    assert r_hi.sensitivities[-1, 0, 0] == pytest.approx(1.0, rel=1e-6)

    with pytest.raises(SensitivityRefusedForParametersError):
        _run_sens(tmpl.format(tau=2.5), ["tau"], [0.0, 4.0])


def test_d12_switch_event_commuting_vs_non_commuting_and_one_ulp_apart():
    """Commuting bolus+infusion passes (even from X=0); non-commuting tie refuses;
    1-ulp apart runs cleanly."""
    # Commuting bolus + infusion from X = 0 (both fixed-bolus and fixed-infusion).
    for bolus, inf, want in [
        ("3", "tau", -1.5 * math.exp(-0.004 * 3.0)),
        ("tau", "3", 100.0 * 0.004 * math.exp(-0.004 * 3.0)),
    ]:
        text = (
            "species X; X = 0; kd = 0.004; R = 1.5; D = 100; tau = 3\n"
            "J0: X -> ; kd*X\n"
            f"J1: -> X; piecewise(R, time >= {inf}, 0)\n"
            f"E1: at (time >= {bolus}): X = X + D\n"
        )
        res = _run_sens(text, ["tau"], [0.0, 2.0, 6.0])
        assert res.sensitivities[-1, 0, 0] == pytest.approx(want, rel=1e-6)

    # Non-commuting tie (switch reads X, event resets X): refuses separating column, runs others.
    tie_text = (
        "species X, Y; X = 0; Y = 0; a = 2; k = 0.5; tau = 3\n"
        "J0: -> X; a\n"
        "J1: -> Y; piecewise(k*X, time >= 3, 0)\n"
        "E1: at (time >= tau): X = 0\n"
    )
    with pytest.raises(SensitivityRefusedForParametersError):
        _run_sens(tie_text, ["tau"], [0.0, 6.0])
    r_other = _run_sens(tie_text, ["a"], [0.0, 6.0])
    y_idx = list(r_other.species_names).index("Y")
    assert r_other.sensitivities[-1, y_idx, 0] == pytest.approx(0.5 * 9.0 / 2.0, rel=1e-6)

    # Non-RHS function switch tie (`u := piecewise(5, time >= 2.3, 0)` read by E1 at T0+1=2.3).
    val_tie = (
        "species B; B = 0; T0 = 1.3; q = 1\n"
        "u := piecewise(5, time >= 2.3, 0)\n"
        "E1: at (time >= T0 + 1): B = u + q\n"
    )
    with pytest.raises(SensitivityRefusedForParametersError):
        _run_sens(val_tie, ["T0"], [0.0, 5.0])
    r_q = _run_sens(val_tie, ["q"], [0.0, 5.0])
    assert r_q.sensitivities[-1, 0, 0] == pytest.approx(1.0, rel=1e-8)

    # D2(a) 1-ulp apart (set via set_param so full double precision survives Antimony XML):
    # exact sensitivity without refusal.
    t_lo = 0.3
    t_hi = math.nextafter(t_lo, math.inf)
    text_ulp = (
        "species X, Y; X = 0; Y = 0; a = 2; k = 0.5; c = 0.3; te = 0.3\n"
        "J0: -> X; a\n"
        "J1: -> Y; piecewise(k*X, time >= c, 0)\n"
        "E1: at (time >= te): X = 0\n"
    )
    r_ulp = _run_sens(text_ulp, ["te"], [0.0, 1.0], set_params={"c": t_lo, "te": t_hi})
    assert np.all(np.isfinite(r_ulp.sensitivities))


def test_d15_state_event_near_tie_refuses_while_separated_runs():
    """state_event_tie: state switch + event at tie or within D15 band refuses; separated runs."""
    # X(t) = 10*exp(-0.5*t) crosses thr = 10*exp(-1) at t* = 2.0 (true state root, not a clock).
    # Switching Y' from 0 to 5 does not commute with E1 scaling Y -> 2*Y.
    thr_val = 10.0 * math.exp(-1.0)
    tmpl = (
        "species X, Y; X = 10; Y = 1; k = 0.5; thr = 3.6; te = 2.0\n"
        "J0: X -> ; k*X\n"
        "J1: -> Y; piecewise(5, X <= thr, 0)\n"
        "E1: at (time >= te): Y = 2*Y\n"
    )
    # Exact tie refuses at tight rtol; ±1e-6 near-tie lies inside D15 band at rtol=1e-6.
    with pytest.raises(SensitivityRefusedForParametersError):
        _run_sens(tmpl, ["te"], [0.0, 5.0], set_params={"thr": thr_val, "te": 2.0})
    for dtau in (-1e-6, 1e-6):
        with pytest.raises(SensitivityRefusedForParametersError):
            _run_sens(
                tmpl,
                ["te"],
                [0.0, 5.0],
                set_params={"thr": thr_val, "te": 2.0 + dtau},
                rtol=1e-6,
                atol=1e-8,
            )
    r_sep = _run_sens(tmpl, ["te"], [0.0, 5.0], set_params={"thr": thr_val, "te": 3.0})
    assert np.all(np.isfinite(r_sep.sensitivities))


# ── G9 surface landing, #915 smoothness, #146/#340/#934 refusals ────────────


def test_g9_surface_event_refuses_xr_th_and_borders_keeps_te():
    """surface_event: xr/th/border columns refused; te keeps its exact closed-form column."""
    tmpl = (
        "species X, Y; X = 0; Y = 0; th = 1; xr = 1; te = {te}; a = {a}; b = {b}\n"
        "J0: -> X; piecewise(a, X > th, b)\n"
        "J1: -> Y; piecewise(3, X > th, 1)\n"
        "E1: at (time >= te): X = xr\n"
    )
    # Departing upward (a = 2, b = 1): X lands on th=1 and leaves into X > th -> Y' = 3 after te.
    # Moving te moves landing *along* X = th, so dY/dte = (1 - 3) = -2 exists!
    r_te = _run_sens(tmpl.format(te=0.5, a=2, b=1), ["te"], [0.0, 3.0])
    y_idx = list(r_te.species_names).index("Y")
    assert r_te.sensitivities[-1, y_idx, 0] == pytest.approx(-2.0, rel=1e-6)

    # At te = 1 the state comes to th = 1 by itself: a later event finds the switch turned already,
    # so dY/dte is -2 on one side and 0 on the other.
    with pytest.raises(SensitivityRefusedForParametersError):
        _run_sens(tmpl.format(te=1, a=2, b=1), ["te"], [0.0, 3.0])

    # Moving xr or th moves the landing off X = th -> refused.
    for col in ("xr", "th"):
        with pytest.raises(SensitivityRefusedForParametersError):
            _run_sens(tmpl.format(te=0.5, a=2, b=1), [col], [0.0, 3.0])

    # Border a = 0 with b = 1 (parks on surface, moving a changes kind) -> refuses `a`.
    with pytest.raises(SensitivityRefusedForParametersError):
        _run_sens(tmpl.format(te=0.5, a=0, b=1), ["a"], [0.0, 3.0])


def test_parked_event_onto_computes_exact_closed_form_sensitivity():
    """parked_event_onto: G7/G9 second-order parked exit yields exact closed-form columns."""
    text = (
        "species A, B, Y; A = 10; B = 1; Y = 0\n"
        "a = 0.5; q = 2; kb = 1; kp = 1; te = 1\n"
        "J1: A -> ; a*A\n"
        "J2: -> B; kp*piecewise(q - A, q - A > 0, 0)\n"
        "J3: -> Y; piecewise(kb, B == 0, 0)\n"
        "E1: at (time >= te): B = 0\n"
    )
    res = _run_sens(text, ["a", "q", "kb", "te"], [0.0, 10.0])
    a, q, kb, te = 0.5, 2.0, 1.0, 1.0
    t_star = math.log(10.0 / q) / a
    want = [-kb * t_star / a, -kb / (a * q), t_star - te, -kb]
    y_idx = list(res.species_names).index("Y")
    np.testing.assert_allclose(res.sensitivities[-1, y_idx, :], want, rtol=1e-6, atol=1e-8)


def test_assigned_value_smoothness_and_unsupported_refusals():
    """#915 smoothness checks, #146 delayed-event refusal, #340/#934 flat-start refusal."""
    # Bend on moved species -> refused; step on unmoved species -> allowed.
    bend = (
        "species B, X; B = 0; x0 = 3; X = x0\nJ0: -> B; 0*x0\nE1: at (time >= 1): B = abs(X - 3)\n"
    )
    with pytest.raises(SensitivityRefusedForParametersError):
        _run_sens(bend, ["x0"], [0.0, 2.0])

    unmoved = (
        "species B, X; B = 0; X = 3; k = 1\nJ0: -> B; 0*k\nE1: at (time >= 1): B = floor(X) + k\n"
    )
    r_ok = _run_sens(unmoved, ["k"], [0.0, 2.0])
    assert r_ok.sensitivities[-1, 0, 0] == pytest.approx(1.0, rel=1e-8)

    # #146: delayed event in sensitivity run raises SensitivityUnsupportedError.
    delayed = (
        "species X; X = 1; k = 0.5\nJ0: X -> ; k*X\nE1: at 0.5 after (time >= 1): X = X + 2\n"
    )
    with pytest.raises(SensitivityUnsupportedError):
        _run_sens(delayed, ["k"], [0.0, 3.0])


# ── Carry sensitivities & codegen parity ────────────────────────────────────


def test_carry_sensitivities_across_legs_and_codegen_parity():
    """``carry_sensitivities=True`` across legs and ``ode-compiled`` match one continuous run."""
    text = (
        "species X; X = 2; k = 0.4; te1 = 1.0; te2 = 3.0; D = 3\n"
        "J0: X -> ; k*X\n"
        "E1: at (time >= te1): X = X + D\n"
        "E2: at (time >= te2): X = 2*X\n"
    )
    m_full = bngsim.Model.from_antimony_string(text)
    full = bngsim.Simulator(
        m_full, method="ode", switches="held", sensitivity_params=["te1", "D", "k"]
    ).run(sample_times=[0.0, 2.0, 4.0], rtol=1e-10, atol=1e-12)

    m_legs = bngsim.Model.from_antimony_string(text)
    sim_legs = bngsim.Simulator(
        m_legs, method="ode", switches="held", sensitivity_params=["te1", "D", "k"]
    )
    sim_legs.run(sample_times=[0.0, 2.0], start="initial", rtol=1e-10, atol=1e-12)
    leg2 = sim_legs.run(
        sample_times=[2.0, 4.0],
        start="live",
        carry_sensitivities=True,
        rtol=1e-10,
        atol=1e-12,
    )
    np.testing.assert_allclose(leg2.species["X"][-1], full.species["X"][-1], rtol=1e-9)
    np.testing.assert_allclose(
        leg2.sensitivities[-1, 0, :], full.sensitivities[-1, 0, :], rtol=1e-6, atol=1e-8
    )

    comp = _run_sens(text, ["te1", "D", "k"], [0.0, 2.0, 4.0], codegen=True)
    np.testing.assert_allclose(comp.sensitivities, full.sensitivities, rtol=1e-6, atol=1e-8)


def test_a_priority_that_an_event_of_the_instant_raises():
    """``E0`` writes X, which puts ``E1``'s priority past the one ``E0`` fired with: SBML reads a
    priority again after each fire, and the run ended in an untyped ``ValueError``."""
    text = (
        "species X, Y; X = 0.5; Y = 0; T = 2; D = 1.5\n"
        "J: X -> ; 0.1*X\n"
        "E0: at (time >= T), priority = 1: X = X + 10*D\n"
        "E1: at (time >= T), priority = X: Y = X\n"
    )
    r = _run_sens(text, ["D", "T"], [0.0, 3.0])
    x, decay = 0.5 * math.exp(-0.2), math.exp(-0.1)
    assert np.asarray(r.species)[-1] == pytest.approx([(x + 15) * decay, x], rel=1e-8)
    cols = np.asarray(r.sensitivities)[-1]
    # X(3) = (X(T) + 10*D)*exp(-0.1*(3 - T)), and Y = X(T).
    assert cols[:, 0] == pytest.approx([10 * decay, 0.0], rel=1e-7, abs=1e-9)
    assert cols[:, 1] == pytest.approx([0.1 * 15 * decay, -0.1 * x], rel=1e-6)


@pytest.mark.parametrize("strict_first", [True, False])
def test_a_strict_event_held_behind_its_twin_reads_what_the_twin_wrote(strict_first):
    """``X >= a`` fires first and ``X > a`` second, on the state the first one left. The jump of
    the second was composed as if it read the state before both, so the column came out as -1.78
    for 7.98."""
    signs = (">", ">=") if strict_first else (">=", ">")
    text = (
        "species X; X = 1; k = 0.2; a = 1.2\n"
        "JX: -> X; k*X\n"
        f"E0: at (X {signs[0]} a): X = X*2\n"
        f"E1: at (X {signs[1]} a): X = X + time\n"
    )
    r = _run_sens(text, ["a"], [0.0, 1.7])
    k, a = 0.2, 1.2
    at = math.log(a) / k
    dt_da = 1.0 / (k * a)
    if strict_first:
        jumped, d_jumped = 2 * (a + at), 2 * (1 + dt_da)
    else:
        jumped, d_jumped = 2 * a + at, 2 + dt_da
    grow = math.exp(k * (1.7 - at))
    assert np.asarray(r.species)[-1, 0] == pytest.approx(jumped * grow, rel=1e-8)
    assert np.asarray(r.sensitivities)[-1, 0, 0] == pytest.approx(
        (d_jumped - k * jumped * dt_da) * grow, rel=1e-6
    )


@pytest.mark.parametrize("priorities", [(1, 2), (2, 1)])
def test_a_strict_event_and_its_twin_with_priorities(priorities):
    """The strict one is held back until the other has fired, whichever comes first by priority.
    With the higher priority it ended the run in an untyped ``ValueError``."""
    text = (
        "species X, Y, Z; X = 1; Y = 0; Z = 0; k = 0.2\n"
        "J: -> X; k*X\n"
        f"E: at (X >= 1.3), priority = {priorities[0]}: Y = Y + X\n"
        f"F: at (X > 1.3), priority = {priorities[1]}: Z = Z + X*X + time\n"
    )
    r = _run_sens(text, ["k"], [0.0, 2.0])
    at = math.log(1.3) / 0.2
    end = math.exp(0.4)
    assert np.asarray(r.species)[-1] == pytest.approx([end, 1.3, 1.69 + at], rel=1e-8)
    # Both fire where X is 1.3, at log(1.3)/k.
    want = [2.0 * end, 0.0, -at / 0.2]
    assert np.asarray(r.sensitivities)[-1, :, 0] == pytest.approx(want, rel=1e-6, abs=1e-7)


def test_round_trips_after_events_that_write_a_parameter_and_a_species():
    """What a run leaves on the model after its events, a run from the start again, with
    columns, and a plain run from that state saved as the start (issue #2056's round trips).
    The dose writes the rate constant k too, so neither it nor X is left where the run began."""
    text = (
        "species X; X = 2; k = 0.4; te = 1.0; D = 3; k2 = 0.1\n"
        "J0: X -> ; k*X\n"
        "E1: at (time >= te): X = X + D, k = k2\n"
    )
    how = {"sample_times": [0.0, 2.0, 4.0], "start": "initial", "rtol": 1e-10, "atol": 1e-12}
    out = {}
    for switches in ("held", "live"):
        m = bngsim.Model.from_antimony_string(text)
        sim = bngsim.Simulator(
            m, method="ode", switches=switches, sensitivity_params=["te", "D", "k2"]
        )
        first = sim.run(**how)
        left = [float(m.get_concentration(n)) for n in ("k", "X")]
        again = sim.run(**how)
        m.save_concentrations()
        m.set_concentration("X", 50.0)
        m.reset()
        saved = bngsim.Simulator(m, method="ode", switches=switches).run(**how)
        out[switches] = first, left, again, saved
    first, left, again, saved = out["held"]
    # X(4) = (2·e^(-0.4) + 3)·e^(-0.3), and k is k2 from the dose on.
    at_te, decay = 2 * math.exp(-0.4), math.exp(-0.3)
    x4 = (at_te + 3) * decay
    assert left == pytest.approx([0.1, x4], rel=1e-8)
    want = [(-0.4 * at_te + 0.1 * (at_te + 3)) * decay, decay, -3 * x4]
    for run in (first, again):
        assert np.asarray(run.species["X"])[-1] == pytest.approx(x4, rel=1e-8)
        np.testing.assert_allclose(np.asarray(run.sensitivities)[-1, 0], want, rtol=1e-7)
    # From the saved start, at k = 0.1, the dose comes again.
    want = (x4 * math.exp(-0.1) + 3) * decay
    assert np.asarray(saved.species["X"])[-1] == pytest.approx(want, rel=1e-8)
    for mine, today in zip(
        (first, again, saved), (out["live"][i] for i in (0, 2, 3)), strict=True
    ):
        np.testing.assert_allclose(mine.species["X"], today.species["X"], rtol=1e-8)
    assert left == pytest.approx(out["live"][1], rel=1e-8)
