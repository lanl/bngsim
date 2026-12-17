"""Held engine (``switches='held'``): the instant an event's trigger turns, as
the live engine and libRoadRunner take it (#2056, the 185 BioModels the nightly
baseline records as UNSUPPORTED on the held engine).

The held engine plans a trigger on the time from its crossings, and took the
trigger's value just after a crossing for its value at the crossing itself.
Run against the live engine over those 185 models, 16 parted from it, all on
three kinds of trigger:

- ``at (time > T)`` is false at T and fires just after it. The held engine
  fired it at T, so an output row at T showed the state after the event, where
  both other engines show it before (BIOMD 77, 104, 125, 340, 563, 820, 860,
  862, 918, 1006, 1029), and a run that ended at T fired it there;
- ``at ((time % 12) == 0)`` is true at 12 alone. Its value just after 12 is
  false, so the held engine never fired it: every dose of BIOMD 234, 814, 828
  and 829 was dropped, and 828 and 829 ran their glucose negative;
- ``at (E == P)`` on a species no clock drives almost never holds at a double,
  and the live engine never fires it as E passes P (the events guide says as
  much). The held engine found the crossing as a root and fired there
  (BIOMD 718).

The SBML test suite's event cases on the held engine found one more,
01798: ``at 2 after (P1 >= 1.5), fromTrigger=true: P1 = P1`` with P1' = 1. The
event fires where the schedule puts P1 at 1.5, but the integrated P1 there is
a rounding error short of it, so the delayed assignment set P1 below the
threshold, the trigger fell, rose again 1e-15 later, and fired every 2 time
units, where it fires once.

Expected values are the live engine's, closed forms, and central finite
differences on the live engine.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest
from bngsim._exceptions import SensitivityRefusedForParametersError

RTOL, ATOL = 1e-10, 1e-12


def _run(text, switches, sample_times, params=None, set_params=None):
    model = bngsim.Model.from_antimony_string(text)
    for name, value in (set_params or {}).items():
        model.set_param(name, value)
    sim = bngsim.Simulator(model, method="ode", switches=switches, sensitivity_params=params)
    return sim.run(sample_times=sample_times, rtol=RTOL, atol=ATOL)


def _both(text, sample_times, params=None):
    return {sw: _run(text, sw, sample_times, params) for sw in ("held", "live")}


# ── A strict trigger fires just after its crossing ──────────────────────────


@pytest.mark.parametrize("op, at_5", [(">", 0.0), (">=", 1.0)])
def test_an_output_row_on_a_time_trigger_shows_the_state_the_trigger_reads_there(op, at_5):
    """``at (time > 5)`` with a row at 5: the row shows A before the dose,
    since 5 > 5 is false, and ``>=`` after it, on both engines."""
    text = f"species A; A = 0; dose = 1\nJ0: A -> ; 0.1*A\nE1: at (time {op} 5): A = A + dose\n"
    out = _both(text, [0.0, 4.0, 5.0, 6.0])
    for switches, res in out.items():
        assert res.species[2, 0] == at_5, switches
        assert res.species[3, 0] == pytest.approx(math.exp(-0.1), rel=1e-8), switches
    np.testing.assert_allclose(out["held"].species, out["live"].species, rtol=1e-12, atol=0)


def test_a_run_that_ends_on_a_strict_time_trigger_does_not_fire_it():
    """A run to 5 of ``at (time > 5)`` ends before the event, as on the live
    engine: the held engine fired it on the run's last instant."""
    text = "species A; A = 0\nE1: at (time > 5): A = A + 1\n"
    for switches in ("held", "live"):
        assert _run(text, switches, [0.0, 5.0]).species[-1, 0] == 0.0, switches


def test_a_delay_from_a_strict_time_trigger_lands_after_the_row_at_its_due_time():
    """``at 2 after (time > 10)`` (BIOMD 1006's shape): the trigger turns just
    after 10, so the assignment is due just after 12, and the row at 12 shows
    the state before it, as on the live engine."""
    text = "species X; X = 1; s = 0\nJ0: -> X; s\nE1: at 2 after (time > 10): s = 1\n"
    out = _both(text, [0.0, 10.0, 12.0, 13.0])
    for switches, res in out.items():
        assert res.species[2, 0] == pytest.approx(1.0, abs=1e-12), switches
        assert res.species[3, 0] == pytest.approx(2.0, rel=1e-8), switches


def test_the_sensitivity_row_on_a_strict_trigger_is_the_one_before_it_fires():
    """``at (time > tau)`` with a row at tau (BIOMD 820's shape): dA/dtau on
    that row is the live engine's, before the fire; the held engine's had the
    fire's jump in it. Past it, both match finite differences."""
    text = (
        "species A; A = 1; tau = 10; k = 0.2; g = 3\n"
        "J0: -> A; k*A\n"
        "E1: at (time > tau): A = A/2 + g\n"
    )
    st = [0.0, 5.0, 10.0, 15.0]
    out = _both(text, st, ["tau", "k"])
    np.testing.assert_allclose(
        out["held"].sensitivities, out["live"].sensitivities, rtol=1e-7, atol=1e-9
    )
    # A = e^{kt}/2 + g e^{k(t - tau)} after tau: dA/dtau = -k g e^{k(t - tau)}.
    assert out["held"].sensitivities[3, 0, 0] == pytest.approx(
        -0.2 * 3.0 * math.exp(1.0), rel=1e-6
    )


@pytest.mark.parametrize("params, refused", [(["c"], True), (["te"], True), (["k"], False)])
def test_a_strict_fire_beside_a_switch_at_its_crossing_refuses_a_column_that_parts_them(
    params, refused
):
    """``at (time > te)`` beside ``piecewise(k*X, time >= c, 0)``, c = te = 5:
    the switch flips at 5 and the event fires just after. A column that moves
    one and not the other swaps them, and is refused, as on the live engine; a
    column that moves neither runs, and matches it."""
    text = (
        "species X, Y; X = 0; Y = 0; a = 2; k = 0.5; c = 5; te = 5\n"
        "J0: -> X; a\n"
        "J1: -> Y; piecewise(k*X, time >= c, 0)\n"
        "E1: at (time > te): X = 0\n"
    )
    st = [0.0, 4.0, 5.0, 8.0]
    if refused:
        for switches in ("held", "live"):
            with pytest.raises(SensitivityRefusedForParametersError):
                _run(text, switches, st, params)
        return
    out = _both(text, st, params)
    np.testing.assert_allclose(
        out["held"].sensitivities, out["live"].sensitivities, rtol=1e-8, atol=1e-10
    )
    assert out["held"].sensitivities[-1, 1, 0] == pytest.approx(9.0, rel=1e-8)


def test_a_strict_fire_beside_a_switch_both_moved_alike_runs():
    """The same with one T for both: the column moves them together, and the
    run matches the live engine and the closed form dY/dT = -k a (t - T)."""
    text = (
        "species X, Y; X = 0; Y = 0; a = 2; k = 0.5; T = 5\n"
        "J0: -> X; a\n"
        "J1: -> Y; piecewise(k*X, time >= T, 0)\n"
        "E1: at (time > T): X = 0\n"
    )
    out = _both(text, [0.0, 4.0, 5.0, 8.0], ["T"])
    np.testing.assert_allclose(
        out["held"].sensitivities, out["live"].sensitivities, rtol=1e-8, atol=1e-10
    )
    assert out["held"].sensitivities[-1, 1, 0] == pytest.approx(-0.5 * 2.0 * 3.0, rel=1e-8)


@pytest.mark.parametrize("trigger", ["time > tau", "time >= tau", "time > tau, t0=false"])
def test_a_run_that_starts_on_a_trigger_crossing_refuses_the_column_that_moves_it(trigger):
    """A run from 10 of ``at (time > tau)``, tau = 10: moved later, the event
    fires later; moved earlier, the trigger starts true, and the event fires at
    the start or not at all. dA/dtau has no value there, and the held engine
    refuses it by name. It gave -8.15 (and 0 and 8.15 for ``>=``, as the live
    engine still does). A column that does not move the crossing runs, and
    matches the live engine."""
    expr, _, init = trigger.partition(", ")
    text = (
        "species A; A = 1; tau = 10; k = 0.2; g = 3\n"
        "J0: -> A; k*A\n"
        f"E1: at ({expr}){', ' + init if init else ''}: A = A/2 + g*tau\n"
    )
    st = [10.0, 15.0]
    with pytest.raises(SensitivityRefusedForParametersError, match=r"tau.*run's start, t=10\.0"):
        _run(text, "held", st, ["tau"])
    out = _both(text, st, ["g", "k"])
    np.testing.assert_allclose(
        out["held"].sensitivities, out["live"].sensitivities, rtol=1e-8, atol=1e-10
    )


def test_an_event_that_replans_from_its_own_crossing_keeps_the_column_that_moves_it():
    """``at (time >= ts): th = ts + 3`` moves a switch, so the run replans from
    ts, its own crossing. That is no run starting on a crossing: BIOMD 301's
    ``pulse1_start`` column runs, as on the live engine. Y = t - (ts + 3)."""
    text = (
        "species Y; Y = 0; ts = 2; th = 100\n"
        "J1: -> Y; piecewise(1, time > th, 0)\n"
        "E1: at (time >= ts): th = ts + 3\n"
    )
    out = _both(text, [0.0, 3.0, 10.0], ["ts"])
    np.testing.assert_allclose(
        out["held"].sensitivities, out["live"].sensitivities, rtol=1e-8, atol=1e-10
    )
    assert out["held"].sensitivities[-1, 0, 0] == pytest.approx(-1.0, rel=1e-8)


@pytest.mark.parametrize("params, refused", [(["T"], True), (["T2"], True), (["k"], False)])
def test_a_strict_fire_after_an_event_that_replans_at_its_crossing_keeps_their_order(
    params, refused
):
    """E1 ``at (time >= T)`` moves a switch and the run replans from 5, where
    E2 ``at (time > T2)``, T2 = T, fires a double later. The replan's stop for
    E2 had no τ: a column that moves one event and not the other ran, where it
    swaps them. Refused, as on the live engine; a column that moves neither
    runs, and matches it."""
    text = (
        "species X, Y; X = 1; Y = 0; T = 5; T2 = 5; th = 100; k = 0.3\n"
        "J0: -> X; k\n"
        "J1: -> Y; piecewise(1, time > th, 0)\n"
        "E1: at (time >= T): th = 7, X = 0\n"
        "E2: at (time > T2): X = X + 1\n"
    )
    st = [0.0, 4.0, 5.0, 6.0, 10.0]
    if refused:
        for switches in ("held", "live"):
            with pytest.raises(SensitivityRefusedForParametersError):
                _run(text, switches, st, params)
        return
    out = _both(text, st, params)
    np.testing.assert_allclose(out["held"].species, out["live"].species, rtol=1e-10)
    np.testing.assert_allclose(
        out["held"].sensitivities, out["live"].sensitivities, rtol=1e-8, atol=1e-10
    )


# ── A modulo of the time is true at its instant alone ───────────────────────


@pytest.mark.parametrize(
    "trigger, fires",
    [
        ("(time % 12) == 0", [12, 24, 36, 48]),
        ("((time - D1) % Cyc) == 0 && time < N*Cyc", [1, 25]),
        ("(time % 28) == 0 && time > 20 && time < 50", [28]),
    ],
)
def test_a_modulo_time_trigger_fires_at_each_instant_it_holds(trigger, fires):
    """``at ((time % 12) == 0)`` (BIOMD 828's dose) is true at 12, 24, ...
    alone. The held engine read it just after each, where it is false, and
    never fired; BIOMD 234's and 814's shapes the same."""
    text = (
        "species C; C = 0; k = 0.1; D1 = 1; Cyc = 24; N = 2\n"
        "J0: C -> ; k*C\n"
        f"E1: at ({trigger}): C = C + 10\n"
    )
    st = list(np.arange(0.0, 51.0, 1.0))
    out = _both(text, st)
    np.testing.assert_allclose(out["held"].species, out["live"].species, rtol=1e-8, atol=1e-10)
    want = sum(10.0 * math.exp(-0.1 * (50.0 - t)) for t in fires)
    assert out["held"].species[-1, 0] == pytest.approx(want, rel=1e-8)


def test_a_modulo_time_trigger_columns_match_finite_differences():
    text = "species C; C = 0; k = 0.1\nJ0: C -> ; k*C\nE1: at ((time % 12) == 0): C = C + 10\n"
    st = [0.0, 12.0, 20.0, 30.0]
    out = _both(text, st, ["k"])
    np.testing.assert_allclose(
        out["held"].sensitivities, out["live"].sensitivities, rtol=1e-7, atol=1e-9
    )
    # C(30) = 10 e^{-18k} + 10 e^{-6k}: dC/dk = -180 e^{-1.8} - 60 e^{-0.6}.
    want = -180.0 * math.exp(-1.8) - 60.0 * math.exp(-0.6)
    assert out["held"].sensitivities[-1, 0, 0] == pytest.approx(want, rel=1e-6)


# ── An equality of integrated state ─────────────────────────────────────────


@pytest.mark.parametrize(
    "text, c_end, engines",
    [
        # E passes 0.5 between two doubles: no fire (BIOMD 718's shape).
        (
            "species E, C; E = 0; C = 0\nJ0: -> E; 0.1*(1-E)\nE1: at (E == 0.5): C = C + 10\n",
            0.0,
            ("held", "live"),
        ),
        (
            "species E, C; E = 0; C = 0; P = 0.5\nJ0: -> E; 0.1*(1-E)\n"
            "E1: at (E == P): C = C + 10\n",
            0.0,
            ("held", "live"),
        ),
        # E a clock: the held engine plans its crossing at 5 and fires there.
        # The live engine fires it where a step lands on 5, which this grid's
        # do not.
        (
            "species E, C; E = 0; C = 0\nJ0: -> E; 0.1\nE1: at (E == 0.5): C = C + 10\n",
            10.0,
            ("held",),
        ),
        # An event sets E onto 0.5: the equality holds there, and fires.
        (
            "species E, C; E = 0; C = 0\nJ0: -> E; 0.1*(1-E)\n"
            "E0: at (time >= 2): E = 0.5\nE1: at (E == 0.5): C = C + 10\n",
            10.0,
            ("held", "live"),
        ),
    ],
)
def test_an_equality_trigger_on_integrated_state_fires_where_it_holds_at_a_double(
    text, c_end, engines
):
    for switches in engines:
        res = _run(text, switches, [0.0, 10.0, 20.0])
        assert res.species[-1, list(res.species_names).index("C")] == c_end, switches


# ── A row after an event stop where nothing fires ───────────────────────────


def test_a_sensitivity_run_reads_the_row_after_a_quiet_event_stop_at_the_row():
    """``at ((time % 28) == 27) && (time > 54)`` stops at 27 and 28, where it
    is false, without a restart. CVODES then reported the step it cut to land
    on 28 as its next, the sensitivity run took that step alone to reach the
    row at 30.66, CVODES took a longer one, to 32.49, and the row kept its end:
    P came back 149.15 for 148.92 (BIOMD 814, 151.22 for 150.74)."""
    text = (
        "species P; P = 145; r = 0.002; K = 260\n"
        "J0: -> P; r*P*(1 - P/K)\n"
        "E1: at ((time % 28) == 27) && (time > 54): P = P + 1\n"
    )
    runs = {}
    for switches, params in (("held", ["r"]), ("held", None), ("live", None)):
        sim = bngsim.Simulator(
            bngsim.Model.from_antimony_string(text),
            method="ode",
            switches=switches,
            sensitivity_params=params,
        )
        runs[(switches, bool(params))] = sim.run(
            t_span=(0.0, 1022.0), n_points=101, rtol=1e-6, atol=1e-9
        ).species[:, 0]
    ref = runs[("live", False)]
    for key, x in runs.items():
        np.testing.assert_allclose(x[:8], ref[:8], rtol=2e-5, err_msg=str(key))


# ── An event that sets its trigger's clock back to the trigger ──────────────


@pytest.mark.parametrize(
    "clock, trigger",
    [
        ("P1 = 0; P1' = 1", "P1 >= 1.5"),
        ("species P1; P1 = 0; J0: -> P1; 1", "P1 >= 1.5"),
        ("species P1; P1 = 0; J0: -> P1; 1", "P1 > 1.5"),
    ],
    ids=["parameter >=", "species >=", "species >"],
)
def test_sbml_01798_a_delayed_event_that_restores_its_clock_fires_once(clock, trigger):
    """``at 2 after (P1 >= 1.5), fromTrigger=true: P1 = P1``: P1 is 1.5 at the
    trigger and 3.5 when the event runs at 3.5, which sets it back to 1.5,
    where the trigger holds: P1 = t - 2 after 3.5, the event having fired
    once. The held engine fired it again 1e-15 after each assignment."""
    text = f"{clock}\nE1: at 2 after ({trigger}), fromTrigger=true: P1 = P1\n"
    st = [float(t) for t in range(11)]
    out = _both(text, st)
    expected = [0, 1, 2, 3, 2, 3, 4, 5, 6, 7, 8]
    for switches, res in out.items():
        names = list(res.species_names)
        got = res.species[:, names.index("P1")] if "P1" in names else res.dataframe["P1"]
        np.testing.assert_allclose(
            np.asarray(got), expected, rtol=1e-9, atol=1e-9, err_msg=switches
        )


def test_a_delayed_event_that_sets_its_clock_below_the_threshold_fires_again():
    """The control: ``S = S - 1`` sets S to 2.5 at 3.5, below the threshold,
    and S passes it again 1 later: 3 fires on [0, 10], on both engines."""
    text = (
        "species S, N; S = 0; N = 0\n"
        "J0: -> S; 1\n"
        "E1: at 2 after (S >= 1.5), fromTrigger=true: S = S - 1, N = N + 1\n"
    )
    out = _both(text, [float(t) for t in range(11)])
    for res in out.values():
        assert res.species[-1, 1] == 3.0
    np.testing.assert_allclose(out["held"].species, out["live"].species, rtol=1e-9, atol=1e-12)
