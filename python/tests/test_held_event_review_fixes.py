"""Held engine (``switches='held'``) with events: what its event batch must keep
of the switch batch it stands in for (#2056 review).

In a model with an event, ``apply_event_columns_batch`` takes every stop that
``apply_rooted_columns_batch`` and ``apply_stop`` took before. Each case here
was right on the held engine without the event, or on the live engine, and not
on the held engine with one:

- an event that fires at the last output time left that row with the columns
  from before its jump: dX/dD came back 0 for 1 and dX/dte 0 for 1.2;
- a column that moves the edge of a singular power was carried plain past it,
  since a model with an event has no frames: dX/dD came back 2.7e-4 off at
  rtol 1e-6 and still 6.5e-7 off at 1e-12 (1.6e-9 without the event), where
  the live engine refuses it (issue #958);
- a column with no case for such an edge, at a crossing found as a root, ended
  in a generic "not finite" solver error, where the run without the event
  refuses it by name (issue #1003);
- a time switch a column moves, landing within a state crossing's D15 band with
  an event stop between them, ran (dV/dthr = -2) where the run without the
  event refuses the tie.

Two cases of the event planning were wrong in plain runs too: ``at (time >
5)`` fired twice across legs that met at 5, and ``at (time == 5 && k > 2)``
fired with k = 1, where it is never true.

Expected values are closed forms, the live engine's refusals, and quadratures
from ``test_power_edge_without_a_frame``.
"""

from __future__ import annotations

import math
import os
import sys

import bngsim
import numpy as np
import pytest
from bngsim._exceptions import SensitivityRefusedForParametersError

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_power_edge_without_a_frame as edge  # noqa: E402

# ── An event at the last output time ────────────────────────────────────────

K, D, X0 = 0.4, 3.0, 2.0
EVENT_AT_END = (
    f"species X; X = {X0}; k = {K}; te = 4.0; D = {D}\n"
    "J0: X -> ; k*X\n"
    "E1: at (time >= te): X = X + D\n"
)


def _closed_form(T, te):
    u = T - te
    return [
        math.exp(-K * u),
        D * K * math.exp(-K * u),
        -X0 * T * math.exp(-K * T) - D * u * math.exp(-K * u),
    ]


@pytest.mark.parametrize("switches", ["held", "live"])
def test_an_event_at_the_last_output_time_jumps_that_rows_columns(switches):
    """The event fires on the run's last sample. Its row reports the state
    after the jump, and the columns after it too: dX/dD = 1 and
    dX/dte = D·k, not the 0 and 0 of the columns before it."""
    sim = bngsim.Simulator(
        bngsim.Model.from_antimony_string(EVENT_AT_END),
        method="ode",
        switches=switches,
        sensitivity_params=["D", "te", "k"],
    )
    out = sim.run(sample_times=[0.0, 2.0, 4.0], rtol=1e-10, atol=1e-12)
    assert out.species[-1, 0] == pytest.approx(X0 * math.exp(-K * 4.0) + D, rel=1e-8)
    np.testing.assert_allclose(
        np.asarray(out.sensitivities)[-1, 0, :], _closed_form(4.0, 4.0), rtol=1e-6, atol=1e-8
    )


def test_an_event_at_the_last_output_time_matches_an_interior_one():
    """Control. Past the event, the columns go on from the jumped ones."""
    sim = bngsim.Simulator(
        bngsim.Model.from_antimony_string(EVENT_AT_END),
        method="ode",
        switches="held",
        sensitivity_params=["D", "te", "k"],
    )
    out = sim.run(sample_times=[0.0, 2.0, 4.0, 5.5], rtol=1e-10, atol=1e-12)
    s = np.asarray(out.sensitivities)
    np.testing.assert_allclose(s[2, 0, :], _closed_form(4.0, 4.0), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(s[3, 0, :], _closed_form(5.5, 4.0), rtol=1e-6, atol=1e-8)


def test_a_plain_run_with_an_event_at_the_last_output_time():
    """Control. Without columns the row already held the state after the jump."""
    out = bngsim.Simulator(
        bngsim.Model.from_antimony_string(EVENT_AT_END), method="ode", switches="held"
    ).run(sample_times=[0.0, 2.0, 4.0], rtol=1e-10, atol=1e-12)
    assert out.species[-1, 0] == pytest.approx(X0 * math.exp(-K * 4.0) + D, rel=1e-8)


# ── A singular edge beside an event (issues #958, #1003) ────────────────────


@pytest.mark.parametrize(
    "shape, params",
    [("closing", ["D"]), ("closing", ["on"]), ("opening", ["on"])],
)
def test_a_singular_edge_beside_an_event_is_refused_on_the_held_engine(shape, params):
    """As the live engine refuses it. dX/dD came back with a relative error of
    6.5e-7 at rtol 1e-12 (1.6e-9 without the event), and an opening edge ended
    in a generic error that named neither the edge nor the event."""
    edge._refused(edge._with_event(shape, 1.1), params, 958, switches="held")


@pytest.mark.parametrize("shape, param", [("closing", "D"), ("opening", "on")])
def test_a_power_that_is_not_singular_runs_beside_an_event_on_the_held_engine(shape, param):
    """Control. At a = 3 nothing is unbounded, and the held engine computes it."""
    got = edge._run(edge._with_event(shape, 3.0), [param], switches="held")[:, 0]
    np.testing.assert_allclose(got, edge._expected(shape, 3.0, param), rtol=2e-5, atol=2e-7)


def test_a_singular_edge_on_a_state_crossing_beside_an_event_is_refused_on_the_held_engine():
    """The crossing is a root of the state, so the refusal is asked at the
    root, in the event batch that takes it."""
    sim = bngsim.Simulator(
        edge._on_a_state_crossing(10.0, False, True),
        method="ode",
        switches="held",
        sensitivity_params=["on"],
    )
    with pytest.raises(bngsim.SimulationError, match=edge.NO_FRAME[958]):
        sim.run(sample_times=edge.STATE_T, rtol=1e-8, atol=1e-10, timeout=120)


def _rooted_edge(event):
    """A power that opens where ``time + 1e-30·Z`` reaches ``on/(wb - wa)``:
    a crossing of the state, whose time ``wb`` moves through the denominator,
    so the wb column has no case for it."""
    return bngsim.Model.from_antimony_string(
        "species X, Z; X = 1; Z = 1; k0 = 0.1; k1 = 1; a = 1.9; on = 10; D = 20; "
        "wb = 2.0; wa = 1; q = 0\n"
        "J0: -> X; (k0 + k1*piecewise(((time - on/(wb - wa))/D)^(a - 1), "
        "time + 1e-30*Z >= on/(wb - wa), 0))*X\n"
        "J1: Z -> ; 0.5*Z\n" + ("E1: at (time > 1): q = 1\n" if event else "")
    )


@pytest.mark.parametrize("event", [False, True])
def test_a_rooted_edge_without_a_case_is_refused_by_name_beside_an_event(event):
    """Issue #1003's refusal, at a crossing the held engine finds as a root,
    with the event and without it. With it, the run ended in "the RHS of the
    sensitivity column for wb is not finite at t = 10"."""
    sim = bngsim.Simulator(
        _rooted_edge(event), method="ode", switches="held", sensitivity_params=["wb"]
    )
    with pytest.raises(
        SensitivityRefusedForParametersError,
        match=r"parameter 'wb' moves the crossing at t=10.*singular",
    ):
        sim.run(sample_times=[0.0, 5.0, 12.0, 18.0], rtol=1e-8, atol=1e-10, timeout=120)


# ── A D15 near-tie with an event stop between (G7 step 6d) ──────────────────

T_STAR = math.log(10.0) / 0.5


def _near_tie(event):
    """X crosses th at t* (a state crossing); the thr switch, which thr moves,
    comes 1e-6 later; with the event, its stop sits between them."""
    return bngsim.Model.from_antimony_string(
        f"species X, V; X = 10; V = 0; k = 0.5; th = 1; thr = {T_STAR + 1e-6!r}; k3 = 2; "
        f"q = 0; tq = {T_STAR + 6.5e-7!r}\n"
        "J1: X -> ; k*X\n"
        "J3: -> V; piecewise(1, time > thr, 0) * piecewise(k3, X < th, 0)\n"
        + ("E1: at (time > tq): q = 1\n" if event else "")
    )


@pytest.mark.parametrize("event", [False, True])
def test_a_switch_time_in_a_state_crossings_band_is_refused_past_an_event_stop(event):
    """With the event between them the time switch's batch is the event's, and
    it ran: dV/dthr came back -2.0, as though the crossing and the switch were
    apart."""
    sim = bngsim.Simulator(
        _near_tie(event), method="ode", switches="held", sensitivity_params=["thr"]
    )
    with pytest.raises(
        SensitivityRefusedForParametersError, match="switches cross together there"
    ):
        sim.run(sample_times=[0.0, 8.0], rtol=1e-8, atol=1e-10)


# ── Event planning on the held engine (plain runs too) ──────────────────────


@pytest.mark.parametrize("op", [">", ">="])
def test_a_leg_that_ends_on_a_time_trigger_fires_it_once(op):
    """``at (time > 5)``, one leg to 5 and the next from 5. The plan fired the
    strict trigger at 5, on the first leg's last instant, where it is false;
    the second leg found it false at 5 and fired it again just after: A(10)
    came back 1.2131 for e^-0.5 = 0.6065. It fires once, just after 5, in the
    second leg (``>=`` at 5, in the first), as on today's engine."""
    text = f"species A; A = 0; dose = 1\nJ0: A -> ; 0.1*A\nE1: at (time {op} 5): A = A + dose\n"
    for switches in ("held", "live"):
        sim = bngsim.Simulator(
            bngsim.Model.from_antimony_string(text), method="ode", switches=switches
        )
        first = sim.run(sample_times=[0.0, 5.0], rtol=1e-10, atol=1e-12)
        out = sim.run(sample_times=[5.0, 10.0], start="live", rtol=1e-10, atol=1e-12)
        assert first.species[-1, 0] == (0.0 if op == ">" else 1.0), switches
        assert out.species[-1, 0] == pytest.approx(math.exp(-0.5), rel=1e-8), switches


def test_a_leg_that_ends_on_a_time_trigger_whose_threshold_moved_fires_it_later():
    """Control. The threshold moved to 7 between the legs: the first leg did
    not fire ``time > 5`` (false at 5), and the trigger fires at 7 alone."""
    text = (
        "species A; A = 0; dose = 1; te = 5\nJ0: A -> ; 0.1*A\nE1: at (time > te): A = A + dose\n"
    )
    for switches in ("held", "live"):
        model = bngsim.Model.from_antimony_string(text)
        sim = bngsim.Simulator(model, method="ode", switches=switches)
        sim.run(sample_times=[0.0, 5.0], rtol=1e-10, atol=1e-12)
        model.set_param("te", 7.0)
        out = sim.run(sample_times=[5.0, 10.0], start="live", rtol=1e-10, atol=1e-12)
        assert out.species[-1, 0] == pytest.approx(math.exp(-0.3), rel=1e-8), switches


@pytest.mark.parametrize(
    "trigger, x_end",
    [("time == 5 && k > 2", 0.0), ("time == 5", 1.0), ("time != 5 && time > 4", 2.0)],
)
def test_a_time_equality_trigger_held_false_by_another_factor_does_not_fire(trigger, x_end):
    """``at (time == 5 && k > 2)`` with k = 1 is never true. The plan set a
    stop 1 ulp after the touch that took the trigger for true there, and the
    event fired. ``time != 5`` does rise again just after 5, on both engines."""
    text = f"species X; X = 0; k = 1\nE1: at ({trigger}): X = X + 1\n"
    for switches in ("held", "live"):
        out = bngsim.Simulator(
            bngsim.Model.from_antimony_string(text), method="ode", switches=switches
        ).run(sample_times=[0.0, 4.5, 6.0], rtol=1e-10, atol=1e-12)
        assert out.species[-1, 0] == x_end, switches
