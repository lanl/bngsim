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
from bngsim._exceptions import (
    SensitivityRefusedDuringRunError,
    SensitivityRefusedForParametersError,
    SensitivityUnsupportedError,
)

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


@pytest.mark.parametrize("params", [None, ["dose"]], ids=["plain", "columns"])
@pytest.mark.parametrize("trigger", ["{} >= 2", "{} > 1", "{} == 2"])
def test_a_time_trigger_found_by_a_root_search_fires_at_its_own_double(trigger, params):
    """Contract D11, issue #2428. The planner cannot list the crossings of a floor of a
    remainder, so they are found while the run steps. The first is at 12, and it was
    placed up to 1e-13 late: a run that ended at 12 never fired it."""
    text = (
        "species A, S; A = 0; S = 0; dose = 2\nJ0: A -> ; 0.1*A\n"
        f"E1: at ({trigger.format('floor((time % 24)/6)')}): A = A + dose, S = time\n"
    )
    for times in ([0.0, 12.0], [0.0, 7.0, 12.0, 30.0], [0.0, 30.0]):
        # The live engine's runs with columns step over the event with no row at 12.
        for switches in ("held", "live") if 12.0 in times else ("held",):
            got = _run(text, switches, times, params)
            names = list(got.species_names)
            assert got.species[-1, names.index("S")] == 12.0, (switches, times)
            if 12.0 in times:
                row = times.index(12.0)
                assert got.species[row, names.index("A")] == 2.0, (switches, times)
                if params is not None:
                    slope = got.sensitivities[row, names.index("A"), 0]
                    assert slope == pytest.approx(1.0, rel=1e-8), (switches, times)


_STAIRCASES = {
    # A flight of four steps a day; the first time it is at 2 or more is 12.
    "floor((time % 24)/6) >= 2": 12.0,
    "ceil((time % 24)/6) >= 3": 12.0,
    "min(floor((time % 24)/6), 2) >= 2": 12.0,
    # No period; it turns at 8.8993, which the test works out to the double.
    "floor(time*sqrt(time + 1)) >= 28": None,
}


@pytest.mark.parametrize("params", [None, ["k"]], ids=["plain", "columns"])
@pytest.mark.parametrize("trigger", _STAIRCASES)
def test_a_staircase_event_fires_at_its_own_time_wherever_the_steps_end(trigger, params):
    """Contract D11, issue #2428. ``floor(..) - 2`` is exactly 0 from the instant the
    trigger turns true, and CVODES takes a zero at the end of its step for a root there.
    An event whose condition turned true in the last stretch of a step so fired up to
    0.07 late, and not at all where the run ended first. Where the steps end depends on
    the rate and the tolerance, so there are several of each."""
    want = _STAIRCASES[trigger]
    if want is None:
        lo, hi = 0.0, 20.0
        while math.nextafter(lo, hi) < hi:
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if math.floor(mid * math.sqrt(mid + 1)) >= 28 else (mid, hi)
        want = hi
    text = (
        "species X, S; X = 10; S = 0; k = 0.05\nJ0: X -> ; k*X\n"
        f"E1: at ({trigger}): X = X + 1, S = time\n"
    )
    late = {}
    for k in (0.05, 0.1, 0.2, 0.5, 1.0):
        for rtol in (1e-6, 1e-8, 1e-10):
            for end in (want + 1e-3, want + 1.0):
                model = bngsim.Model.from_antimony_string(text)
                model.set_param("k", k)
                sim = bngsim.Simulator(
                    model, method="ode", switches="held", sensitivity_params=params
                )
                got = sim.run(sample_times=[0.0, end], rtol=rtol, atol=1e-12)
                fired = got.species[-1, list(got.species_names).index("S")]
                if abs(fired - want) > 1e-12:
                    late[k, rtol, end] = fired
    assert not late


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


# ── An event that sets another's clock onto its strict threshold ────────────


@pytest.mark.parametrize(
    "text, fires",
    [
        # S goes from 0 to 1.2 and back, over and over: E2 fires just after each 0.
        (
            "species S, N; S = 0; N = 0; J0: -> S; 1\n"
            "E1: at (S >= 1.2): S = 0\nE2: at (S > 0): N = N + 1\n",
            [0, 1.2, 2.4, 3.6, 4.8],
        ),
        # From 1 to 1.7 and back.
        (
            "species S, N; S = 0; N = 0; J0: -> S; 1\n"
            "E1: at (S >= 1.7): S = 1\nE2: at (S > 1): N = N + 1\n",
            [1, 1.7, 2.4, 3.1, 3.8, 4.5],
        ),
        # The time itself, against a threshold E1 sets to it.
        (
            "species N; N = 0; var from = 9; var next = 0.5\n"
            "E1: at (time >= next): next = next + 0.7, from = time\n"
            "E2: at (time > from): N = N + 1\n",
            [0.5, 1.2, 1.9, 2.6, 3.3, 4, 4.7],
        ),
        # `>=` holds at 0, where S is set: E2 has fired at the start, and does not again.
        (
            "species S, N; S = -0.1; N = 0; J0: -> S; 1\n"
            "E1: at (S >= 1.2): S = 0\nE2: at (S >= 0): N = N + 1\n",
            [0.1],
        ),
        # E1 writes S back as it is, on the double E2 fires at.
        (
            "species S, N; S = 0; N = 0; J0: -> S; 1\n"
            "E1: at (time > 1.5): S = S\nE2: at (S > 1.5): N = N + 1\n",
            [1.5],
        ),
        # The same where a double of time does not move S: `S > 1001.5` is not true yet.
        (
            "species S, N; S = 1000; N = 0; J0: -> S; 1\n"
            "E1: at (time > 1.5): S = S\nE2: at (S > 1001.5): N = N + 1\n",
            [1.5],
        ),
    ],
    ids=["clock, 0", "clock, 1", "time", "clock, >=", "no change", "no change yet"],
)
def test_an_event_fires_again_where_another_resets_its_strict_trigger(text, fires):
    """``at (S > 0)`` is false where another event sets S to 0, and true just after: E2 fires at
    each reset. The held engine took the rise for the rounding of S, as in SBML 01798 above, and
    fired it the first time alone (#2477)."""
    st = [0.0] + [float(t) for t in np.arange(0.05, 5.0, 0.1)]
    want = [sum(at < t for at in fires) for t in st]
    for switches, res in _both(text, st).items():
        got = res.species[:, list(res.species_names).index("N")]
        assert list(got) == want, switches


@pytest.mark.parametrize(
    "text, fires",
    [
        ("S = 0; J0: -> S; 1\nE1: at (S > 1): S = 1, N = N + 1\n", [1]),
        ("S = 0; var from = 1\nE1: at (time > from): from = time, N = N + 1\n", [1]),
        (
            "S = 0; J0: -> S; 1\nE1: at (S >= 1.2): S = 0\nE2: at (S > 0): S = 0, N = N + 1\n",
            [0, 1.2, 2.4, 3.6, 4.8],
        ),
    ],
    ids=["clock", "time", "clock, after another"],
)
def test_an_event_that_resets_its_own_strict_trigger_fires_once_there(text, fires):
    """An event that sets S back onto its own threshold, where ``S > 1`` turns true a double later,
    without end. The held engine fires it once; today's engine reports an error."""
    st = [0.0, 0.4, 0.6, 1.1, 1.3, 1.8, 2.5, 3.3, 4.0, 5.0]
    got = _run("species S, N; N = 0; " + text, "held", st).species[:, 1]
    assert list(got) == [sum(at < t for at in fires) for t in st]


def test_a_column_through_a_fire_that_another_events_reset_brings_on():
    """E2 fires where E1 has reset its clock, at S = p, so its jump of X moves with p."""
    text = (
        "species S, X; S = 0; X = 1; p = 1.2\nJ0: -> S; 1\nJ1: X -> ; 0.3*X\n"
        "E1: at (S >= p): S = 0, X = X + 1\nE2: at (S > 0): X = X*0.5\n"
    )

    def run(p, **kwargs):
        model = bngsim.Model.from_antimony_string(text)
        model.set_param("p", p)
        sim = bngsim.Simulator(model, method="ode", switches="held", **kwargs)
        return sim.run(sample_times=[0.0, 1.0, 2.0, 3.0], rtol=1e-11, atol=1e-13)

    h = 1e-5
    fd = (run(1.2 + h).species["X"] - run(1.2 - h).species["X"]) / (2 * h)
    res = run(1.2, sensitivity_params=["p"])
    column = res.sensitivities[:, list(res.species_names).index("X"), 0]
    np.testing.assert_allclose(column, fd, rtol=1e-7, atol=1e-9)
    # E2 fires at 0 too: X(2) = (exp(-0.3 p)/2 + 1)/2 * exp(-0.3 (2 - p)).
    assert column[2] == pytest.approx(0.15 * math.exp(-0.24), rel=1e-9)


# ── Second look at the fixes ────────────────────────────────────────────────


def _legs(text, switches, cut, t_end, params=None, carry=False):
    model = bngsim.Model.from_antimony_string(text)
    sim = bngsim.Simulator(model, method="ode", switches=switches, sensitivity_params=params)
    sim.run(sample_times=[0.0, cut], start="initial", rtol=RTOL, atol=ATOL)
    return sim.run(
        sample_times=[cut, t_end],
        start="live",
        carry_sensitivities=carry,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("trigger", ["time > 5 && X > 1", "time > 5 || X < 1"])
def test_a_strict_time_trigger_that_reads_state_fires_just_after_its_instant(trigger):
    """``at (time > 5 && X > 1)`` is false at 5, as ``at (time > 5)`` is: the
    row at 5 is before the event, a run that ends at 5 does not fire it, and
    legs cut at 5 fire it once. The held engine took the time comparison at 5
    itself for a trigger that also reads state: it fired at 5, and again at the
    start of the next leg, where the trigger read false at 5."""
    text = (
        "species X, A; X = 20; A = 0\n"
        "J0: X -> ; 0.1*X\n"
        "J1: A -> ; 0.1*A\n"
        f"E1: at ({trigger}): A = A + 1\n"
    )
    after = math.exp(-0.5)
    for switches in ("held", "live"):
        rows = _run(text, switches, [0.0, 4.0, 5.0, 6.0, 10.0])
        assert rows.species[2, 1] == 0.0, switches
        np.testing.assert_allclose(rows.species[-1, 1], after, rtol=1e-8, err_msg=switches)
        assert _run(text, switches, [0.0, 5.0]).species[-1, 1] == 0.0, switches
        legs = _legs(text, switches, 5.0, 10.0)
        np.testing.assert_allclose(legs.species[-1, 1], after, rtol=1e-8, err_msg=switches)


@pytest.mark.parametrize("p_gated, p_pure, expected", [(1, 2, 6.0), (2, 1, 4.0)])
def test_a_strict_time_trigger_that_reads_state_fires_with_one_on_the_time_alone(
    p_gated, p_pure, expected
):
    """``at (time > 5 && X > 1): A = A*2`` and ``at (time > 5): A = A + 1``
    turn true together, so they fire in one batch by priority, each from the
    values at the trigger, and the one that runs last sets A: 6 or 4. The held
    engine fired the gated one at 5 and the other a double later, so the
    second read what the first wrote: 7 either way."""
    text = (
        "species X, A; X = 20; A = 3\n"
        "J0: X -> ; 0.1*X\n"
        f"E1: at (time > 5 && X > 1), priority={p_gated}: A = A*2\n"
        f"E2: at (time > 5), priority={p_pure}: A = A + 1\n"
    )
    for switches, res in _both(text, [0.0, 5.0, 6.0]).items():
        np.testing.assert_array_equal(res.species[:, 1], [3.0, 3.0, expected], err_msg=switches)


@pytest.mark.parametrize(
    "clock, threshold, cut",
    [
        ("species c; c = 0; J1: -> c; 1", "c >= 5", 5.0),
        ("species c; c = 0; J1: -> c; 1", "c >= 7", 7.0),
        ("species c; c = 0; J1: -> c; 0.3", "c >= 3", 10.0),
        ("species c; c = 0; J1: -> c; 0.8", "c >= 2.4", 3.0),
        ("c = 0; c' = 1", "c >= 1.5", 1.5),
    ],
    ids=["rate 1 to 5", "rate 1 to 7", "rate 0.3 to 3", "rate 0.8 to 2.4", "rate rule to 1.5"],
)
def test_a_clock_trigger_fires_once_across_a_leg_cut_on_its_crossing(clock, threshold, cut):
    """``at (c >= 5)`` on a clock c' = 1, run as legs cut at 5: the event fires
    at the end of the first leg, once. The integrated c there is a rounding
    error short of 5, so the second leg read the trigger false where the first
    had left it true, and the held engine fired it again a double later, as SBML
    01798 did within a run."""
    text = f"species N; N = 0\n{clock}\nE1: at ({threshold}): N = N + 1\n"
    for switches in ("held", "live"):
        legs = _legs(text, switches, cut, 2 * cut + 1)
        assert legs.species[0, 0] == 1.0, switches
        assert legs.species[-1, 0] == 1.0, switches


@pytest.mark.parametrize("op", [">=", ">"])
@pytest.mark.parametrize("params", [["tau"], ["tau", "k"]])
def test_a_carried_leg_that_starts_on_an_event_time_keeps_the_column_that_moves_it(op, params):
    """Legs [0, 10] and [10, 15] that carry their columns across a cut at the
    event time ``tau`` = 10 are one run: dA/dtau(15) = -k*g*e^(k*5) by the
    closed form. The held engine refused the column that moves the event, as if
    the second leg started a run on the crossing, and before that gave 0."""
    text = (
        "species A; A = 1; tau = 10; k = 0.2; g = 3\n"
        "J0: -> A; k*A\n"
        f"E1: at (time {op} tau): A = A/2 + g\n"
    )
    expected = -0.2 * 3.0 * math.exp(1.0)
    one = _run(text, "held", [0.0, 10.0, 15.0], params)
    legs = _legs(text, "held", 10.0, 15.0, params, carry=True)
    np.testing.assert_allclose(legs.sensitivities[-1, 0, 0], expected, rtol=1e-6)
    np.testing.assert_allclose(legs.sensitivities[-1], one.sensitivities[-1], rtol=1e-6)
    np.testing.assert_allclose(legs.species[-1], one.species[-1], rtol=1e-8)


def test_a_carried_window_cut_at_its_end_keeps_the_column_that_moves_it():
    """An infusion window ``time >= a && time < b`` cut at b, its columns
    carried: the legs give what one run gives, on both engines."""
    text = (
        "species A; A = 0; d = 0; k = 0.2; D = 2; a = 4; b = 9\n"
        "J0: -> A; d\n"
        "J1: A -> ; k*A\n"
        "E1: at (time >= a && time < b): d = D\n"
        "E2: at (time >= b): d = 0\n"
    )
    params = ["a", "b", "k"]
    for switches in ("held", "live"):
        one = _run(text, switches, [0.0, 9.0, 15.0], params)
        legs = _legs(text, switches, 9.0, 15.0, params, carry=True)
        np.testing.assert_allclose(
            legs.sensitivities[-1], one.sensitivities[-1], rtol=1e-6, err_msg=switches
        )


# An event with `time > T` fires at the double after T, one with `time >= T` at T. A switch at T
# flips before both, so the same check decides which columns have a derivative (#2376, #2428).
_ON_OR_JUST_PAST = pytest.mark.parametrize("op", [">", ">="], ids=["just_past", "on"])


def _with(op, text):
    return text.replace("at (time > ", f"at (time {op} ")


@_ON_OR_JUST_PAST
def test_a_moved_strict_fire_beside_a_switch_that_reads_what_it_writes_is_refused(op):
    """The control: the switch's branch reads A, which the event writes, so
    which of the two comes first changes B, and T and T2 have no derivative
    there: refused on both engines."""
    text = (
        "species A, B; A = 1; B = 0; T = 5; T2 = 5; k = 0.2\n"
        "J0: A -> ; k*A\n"
        "J1: -> B; piecewise(A, time >= T2, 0)\n"
        "E1: at (time > T): A = A + 3\n"
    )
    for switches in ("held", "live"):
        with pytest.raises(SensitivityRefusedForParametersError):
            _run(_with(op, text), switches, [0.0, 4.0, 10.0], ["T", "T2", "k"])
        # Non-separating column still succeeds.
        res_k = _run(_with(op, text), switches, [0.0, 4.0, 10.0], ["k"])
        assert np.all(np.isfinite(res_k.sensitivities))


@_ON_OR_JUST_PAST
def test_a_moved_strict_fire_commuting_with_a_switch_gives_its_columns(op):
    """Issue #2376: ``at (time > T): A = A + 3`` moved a double past T=5 beside
    ``J1: -> B; piecewise(1, time >= T2, 0)`` at T2=5. The two commute, so
    both engines give dA(10)/dT = 0.6/e and dB(10)/dT2 = -1."""
    text = (
        "species A, B; A = 1; B = 0; T = 5; T2 = 5; k = 0.2\n"
        "J0: A -> ; k*A\n"
        "J1: -> B; piecewise(1, time >= T2, 0)\n"
        "E1: at (time > T): A = A + 3\n"
    )
    out = _both(_with(op, text), [0.0, 4.0, 10.0], ["T", "T2", "k"])
    np.testing.assert_allclose(
        out["held"].sensitivities[-1], out["live"].sensitivities[-1], rtol=1e-6, atol=1e-9
    )
    np.testing.assert_allclose(
        out["held"].sensitivities[-1, 0, 0], 0.6 * math.exp(-1.0), rtol=1e-6
    )
    np.testing.assert_allclose(out["held"].sensitivities[-1, 1, 1], -1.0, rtol=1e-6)


@_ON_OR_JUST_PAST
def test_a_moved_strict_fire_beside_an_output_only_switch_gives_its_columns(op):
    """Issue #2376: an output-only switch ``y := piecewise(1, time >= T2, 0)``
    that nothing in the RHS or event reads does not block a moved strict fire
    at T = T2."""
    text = (
        "species A; A = 1; T = 5; T2 = 5; k = 0.2\n"
        "J0: A -> ; k*A\n"
        "y := piecewise(1, time >= T2, 0)\n"
        "E1: at (time > T): A = A + 3\n"
    )
    out = _both(_with(op, text), [0.0, 4.0, 10.0], ["T", "T2", "k"])
    np.testing.assert_allclose(
        out["held"].sensitivities[-1], out["live"].sensitivities[-1], rtol=1e-6, atol=1e-9
    )
    np.testing.assert_allclose(
        out["held"].sensitivities[-1, 0, 0], 0.6 * math.exp(-1.0), rtol=1e-6
    )


@_ON_OR_JUST_PAST
def test_a_moved_strict_fire_on_the_same_species_distinguishes_commuting_bolus_from_scaling(op):
    """Issue #2376: on the same species X, a constant bolus ``X = X + D``
    commutes with a constant infusion switch ``piecewise(R, time >= T2, 0)``
    and keeps its columns, while a scaling ``X = 2*X`` does not commute and
    refuses the separating columns."""
    bolus = (
        "species X; X = 1; kd = 0.2; R = 2; D = 3; tau = 5; T2 = 5\n"
        "J0: X -> ; kd*X\n"
        "J1: -> X; piecewise(R, time >= T2, 0)\n"
        "E1: at (time > tau): X = X + D\n"
    )
    out = _both(_with(op, bolus), [0.0, 4.0, 10.0], ["tau", "T2", "kd"])
    np.testing.assert_allclose(
        out["held"].sensitivities[-1], out["live"].sensitivities[-1], rtol=1e-6, atol=1e-9
    )

    scaling = (
        "species X; X = 1; kd = 0.2; R = 2; tau = 5; T2 = 5\n"
        "J0: X -> ; kd*X\n"
        "J1: -> X; piecewise(R, time >= T2, 0)\n"
        "E1: at (time > tau): X = 2*X\n"
    )
    for col in ("tau", "T2"):
        for switches in ("held", "live"):
            with pytest.raises(SensitivityRefusedForParametersError):
                _run(_with(op, scaling), switches, [0.0, 4.0, 10.0], [col])
    res_kd = _both(_with(op, scaling), [0.0, 4.0, 10.0], ["kd"])
    np.testing.assert_allclose(
        res_kd["held"].sensitivities[-1], res_kd["live"].sensitivities[-1], rtol=1e-6, atol=1e-9
    )


@_ON_OR_JUST_PAST
def test_a_moved_strict_fire_reading_a_non_rhs_switch_refuses_separating_columns(op):
    """Issue #2376: a non-RHS switch ``w := piecewise(1, time >= c, 0)`` read
    by ``E1: at (time > T): X = X/2 + w`` at c = T = 5 leaves no derivative in
    T or c, so both are refused, while k succeeds; when both share one
    parameter T, their order is invariant and held computes the closed form."""
    split = (
        "species X; X = 1; T = 5; c = 5; k = 0.2\n"
        "w := piecewise(1, time >= c, 0)\n"
        "J0: X -> ; k*X\n"
        "E1: at (time > T): X = X/2 + w\n"
    )
    for col in ("T", "c"):
        for switches in ("held", "live"):
            with pytest.raises(SensitivityRefusedForParametersError):
                _run(_with(op, split), switches, [0.0, 4.0, 10.0], [col])
    res_k = _both(_with(op, split), [0.0, 4.0, 10.0], ["k"])
    np.testing.assert_allclose(
        res_k["held"].sensitivities[-1], res_k["live"].sensitivities[-1], rtol=1e-6, atol=1e-9
    )

    shared = (
        "species X; X = 1; T = 5; k = 0.2\n"
        "w := piecewise(1, time >= T, 0)\n"
        "J0: X -> ; k*X\n"
        "E1: at (time > T): X = X/2 + w\n"
    )
    res_shared = _run(_with(op, shared), "held", [0.0, 4.0, 10.0], ["T", "k"])
    np.testing.assert_allclose(res_shared.sensitivities[-1, 0, 0], 0.2 * math.exp(-1.0), rtol=1e-6)


@_ON_OR_JUST_PAST
def test_a_moved_strict_fire_refuses_only_the_non_commuting_switch_columns(op):
    """Issue #2376: with two switches at T = 5, one commuting (T2) and one
    non-commuting (T3), the held engine refuses T and T3 while computing T2
    and k."""
    text = (
        "species A, B, C; A = 1; B = 0; C = 0; T = 5; T2 = 5; T3 = 5; k = 0.2\n"
        "J0: A -> ; k*A\n"
        "J1: -> B; piecewise(1, time >= T2, 0)\n"
        "J2: -> C; piecewise(A, time >= T3, 0)\n"
        "E1: at (time > T): A = A + 3\n"
    )
    for col in ("T", "T3"):
        with pytest.raises(SensitivityRefusedForParametersError):
            _run(_with(op, text), "held", [0.0, 4.0, 10.0], [col])
    res_t2 = _run(_with(op, text), "held", [0.0, 4.0, 10.0], ["T2"])
    np.testing.assert_allclose(
        res_t2.sensitivities[-1, :, 0], [0.0, -1.0, 0.0], rtol=1e-6, atol=1e-9
    )
    res_k = _run(_with(op, text), "held", [0.0, 4.0, 10.0], ["k"])
    assert np.all(np.isfinite(res_k.sensitivities))


def test_separate_instants_one_double_apart_are_not_taken_for_a_moved_tie():
    """Issue #2376: D2(a) — a non-strict event genuinely placed one double
    past a non-commuting switch (not moved from the crossing) is a separate
    instant and computes exact sensitivities rather than being treated as a
    tie."""
    text = (
        "species A, B; A = 1; B = 0; T = 5; T2 = 5; k = 0.2\n"
        "J0: A -> ; k*A\n"
        "J1: -> B; piecewise(A, time >= T2, 0)\n"
        "E1: at (time >= T): A = A + 3\n"
    )
    res = _run(
        text,
        "held",
        [0.0, 4.0, 10.0],
        ["T", "T2", "k"],
        set_params={"T": math.nextafter(5.0, math.inf)},
    )
    e_inv = math.exp(-1.0)
    np.testing.assert_allclose(res.sensitivities[-1, 0, 0], 0.6 * e_inv, rtol=1e-6)
    np.testing.assert_allclose(res.sensitivities[-1, 1, 0], -3.0 * e_inv, rtol=1e-6)
    np.testing.assert_allclose(res.sensitivities[-1, 1, 1], -e_inv, rtol=1e-6)


@_ON_OR_JUST_PAST
def test_a_moved_strict_fire_flipping_an_interacting_or_moved_switch_is_refused(op):
    """Issue #2376 review (1a, 1b): a moved strict event that flips a second
    switch interacting with the crossing switch, or moves the crossing switch
    itself (threshold or clock reset), does not commute and refuses separating
    columns."""
    # 1a: event flips a state switch interacting with time >= T2.
    state_sw = (
        "species Z, B; Z = 0; B = 0; T = 5; T2 = 5\n"
        "J1: -> B; piecewise(1, time >= T2, 0) * piecewise(1, Z > 5, 0)\n"
        "E1: at (time > T): Z = 10\n"
    )
    for col in ("T", "T2"):
        for switches in ("held", "live"):
            with pytest.raises(SensitivityRefusedForParametersError):
                _run(_with(op, state_sw), switches, [0.0, 4.0, 10.0], [col])

    # 1a (parameter switch flipped by event).
    param_sw = (
        "species B; p = 0; B = 0; T = 5; T2 = 5\n"
        "J1: -> B; piecewise(1, time >= T2, 0) * piecewise(1, p > 5, 0)\n"
        "E1: at (time > T): p = 10\n"
    )
    for col in ("T", "T2"):
        with pytest.raises(SensitivityRefusedForParametersError):
            _run(_with(op, param_sw), "held", [0.0, 4.0, 10.0], [col])

    # 1b: event moves the switch's own threshold (both flipping and non-flipping).
    for new_p in (10, 4):
        moved_param = (
            f"species B; B = 0; p = 5; T = 5\n"
            "J1: -> B; piecewise(1, time >= p, 0)\n"
            f"E1: at (time > T): p = {new_p}\n"
        )
        with pytest.raises(SensitivityRefusedForParametersError):
            _run(_with(op, moved_param), "held", [0.0, 4.0, 10.0], ["T"])

    # 1b: event resets the clock driving the switch.
    clock_reset = (
        "species clk, B; clk = 0; B = 0; T = 5\n"
        "Jclk: -> clk; 1\n"
        "J1: -> B; piecewise(1, clk >= 5, 0)\n"
        "E1: at (time > T): clk = 0\n"
    )
    with pytest.raises(SensitivityRefusedForParametersError):
        _run(_with(op, clock_reset), "held", [0.0, 4.0, 8.0], ["T"])
    with pytest.raises(SensitivityRefusedDuringRunError):
        _run(_with(op, clock_reset), "live", [0.0, 4.0, 8.0], ["T"])


@pytest.mark.parametrize(
    "expr",
    [
        "piecewise(time - c, time >= c, 0)",
        "piecewise(time - c, time > c, 0)",
        "max(0, time - c)",
        "max(time - c, 0)",
    ],
    ids=["piecewise-bend", "strict-piecewise-bend", "max-bend", "max-bend-swapped"],
)
@_ON_OR_JUST_PAST
def test_a_moved_strict_fire_reading_a_continuous_bend_switch_is_refused(op, expr):
    """Issue #2376 review (2): a continuous bend switch whose value matches on
    both sides of c = T = 5 still has a derivative kink in h_t / h_p and must
    refuse T and c, while k succeeds."""
    text = (
        f"species X; X = 1; T = 5; c = 5; k = 0.2\n"
        f"w := {expr}\n"
        "J0: X -> ; k*X\n"
        "E1: at (time > T): X = X + w\n"
    )
    for col in ("T", "c"):
        for switches in ("held", "live"):
            with pytest.raises(SensitivityRefusedForParametersError):
                _run(_with(op, text), switches, [0.0, 4.0, 10.0], [col])
    res_k = _both(_with(op, text), [0.0, 4.0, 10.0], ["k"])
    np.testing.assert_allclose(
        res_k["held"].sensitivities[-1], res_k["live"].sensitivities[-1], rtol=1e-6, atol=1e-9
    )


@_ON_OR_JUST_PAST
def test_a_moved_strict_fire_checks_separating_switches_by_crossing_speed_group(op):
    """Issue #2376 review (3): two switches at t = 5 with opposite signs and
    distinct crossing speeds in p cannot cancel out in a pooled probe."""
    rhs_cancel = (
        "species A, B; A = 1; B = 0; p = 1; k = 0.2\n"
        "J0: A -> ; k*A\n"
        "J1: -> B; piecewise(A, time >= 5 + 2*(p-1), 0)\n"
        "J2: B -> ; piecewise(A, time >= 5 + 3*(p-1), 0)\n"
        "E1: at (time > 5 + 1*(p-1)): A = A + 3\n"
    )
    nonrhs_cancel = (
        "species X; X = 1; p = 1; k = 0.2\n"
        "w1 := piecewise(1, time >= 5 + 2*(p-1), 0)\n"
        "w2 := piecewise(-1, time >= 5 + 3*(p-1), 0)\n"
        "J0: X -> ; k*X\n"
        "E1: at (time > 5 + 2.5*(p-1)): X = X + w1 + w2\n"
    )
    for text in (rhs_cancel, nonrhs_cancel):
        with pytest.raises(SensitivityRefusedForParametersError):
            _run(_with(op, text), "held", [0.0, 4.0, 10.0], ["p"])
        with pytest.raises((SensitivityRefusedForParametersError, SensitivityUnsupportedError)):
            _run(_with(op, text), "live", [0.0, 4.0, 10.0], ["p"])


@_ON_OR_JUST_PAST
def test_multiple_moved_primary_events_with_from_trigger_false_are_checked_together(op):
    """Issue #2376 review (4): when two moved primary events fire at the same
    instant with ``fromTrigger=false``, the second reads what the first wrote,
    so both RHS and non-RHS non-commutation through the pair are refused."""
    rhs_pair = (
        "species A, B, C; A = 1; B = 1; C = 0; T = 5; T2 = 5\n"
        "J1: -> C; piecewise(B, time >= T2, 0)\n"
        "E1: at (time > T), priority = 2: A = 5\n"
        "E2: at (time > T), priority = 1, fromTrigger=false: B = A\n"
    )
    for col in ("T", "T2"):
        for switches in ("held", "live"):
            with pytest.raises(SensitivityRefusedForParametersError):
                _run(_with(op, rhs_pair), switches, [0.0, 4.0, 10.0], [col])

    nonrhs_pair = (
        "species A, B; A = 1; B = 1; T = 5; c = 5\n"
        "w := piecewise(1, time >= c, 0)\n"
        "E1: at (time > T), priority = 2: A = 0\n"
        "E2: at (time > T), priority = 1, fromTrigger=false: B = B + (A - 1)*w\n"
    )
    for col in ("T", "c"):
        for switches in ("held", "live"):
            with pytest.raises(SensitivityRefusedForParametersError):
                _run(_with(op, nonrhs_pair), switches, [0.0, 4.0, 10.0], [col])


@_ON_OR_JUST_PAST
def test_a_moved_strict_fire_refuses_switches_read_by_cascade_triggers_or_priorities(op):
    """Issue #2376 review (5): switches read by a cascade event's trigger
    (suppressed or enabled at nextafter) or by a fired event's priority are
    refused."""
    cascade_suppressed = (
        "species A, B; A = 0.5; B = 0; T = 5; c = 5\n"
        "w := piecewise(1, time >= c, 0)\n"
        "J0: A -> ; 0.01*A\n"
        "E1: at (time > T): A = A + 1\n"
        "E2: at (A > 1 + w): B = B + 1\n"
    )
    cascade_enabled = (
        "species A, B; A = 0.5; B = 0; T = 5; c = 5\n"
        "w := piecewise(1, time >= c, 0)\n"
        "J0: A -> ; 0.01*A\n"
        "J1: B -> ; 0.5*B\n"
        "E1: at (time > T): A = A + 1\n"
        "E2: at (A > 2 - w): B = B + 1\n"
    )
    priority_sw = (
        "species X; X = 0; T = 5; c = 5\n"
        "w := piecewise(10, time >= c, 0)\n"
        "E1: at (time > T), priority = w: X = 1\n"
        "E2: at (time > T), priority = 5: X = 2\n"
    )
    for text in (cascade_suppressed, cascade_enabled, priority_sw):
        for col in ("T", "c"):
            with pytest.raises(SensitivityRefusedForParametersError):
                _run(_with(op, text), "held", [0.0, 4.0, 10.0], [col])


def test_a_rising_touch_event_beside_a_non_commuting_switch_is_refused():
    """Issue #2376 review (6): ``at (time != 5)`` rises at ``nextafter(5, inf)``
    and is tagged ``moved_from_crossing`` so a non-commuting switch at T2 = 5
    refuses T2."""
    text = (
        "species A, B; A = 1; B = 0; T2 = 5; k = 0.2\n"
        "J0: A -> ; k*A\n"
        "J1: -> B; piecewise(A, time >= T2, 0)\n"
        "E1: at (time != 5): A = A + 3\n"
    )
    for switches in ("held", "live"):
        with pytest.raises(SensitivityRefusedForParametersError):
            _run(text, switches, [0.0, 4.0, 10.0], ["T2"])


def test_replan_at_crossing_with_commuting_and_non_commuting_switches():
    """Issue #2376 review (8): a replan at T = 5 beside a commuting switch at
    T2 = 5 keeps all columns (matching live), while a non-commuting switch at
    T2 = 5 still refuses T and T2."""
    commuting = (
        "species A, B; A = 1; B = 0; T = 5; T2 = 5; k = 0.2; th = 3\n"
        "J0: A -> ; k*A\n"
        "J1: -> B; piecewise(1, time >= T2, 0)\n"
        "E0: at (time >= T): th = 8\n"
        "E2: at (time > T): A = A + 3\n"
    )
    out = _both(commuting, [0.0, 4.0, 10.0], ["T", "T2", "k"])
    np.testing.assert_allclose(
        out["held"].sensitivities[-1], out["live"].sensitivities[-1], rtol=1e-6, atol=1e-9
    )

    non_commuting = (
        "species A, B; A = 1; B = 0; T = 5; T2 = 5; k = 0.2; th = 3\n"
        "J0: A -> ; k*A\n"
        "J1: -> B; piecewise(A, time >= T2, 0)\n"
        "E0: at (time >= T): th = 8\n"
        "E2: at (time > T): A = A + 3\n"
    )
    for col in ("T", "T2"):
        with pytest.raises(SensitivityRefusedForParametersError):
            _run(non_commuting, "held", [0.0, 4.0, 10.0], [col])
    res_k = _both(non_commuting, [0.0, 4.0, 10.0], ["k"])
    np.testing.assert_allclose(
        res_k["held"].sensitivities[-1], res_k["live"].sensitivities[-1], rtol=1e-6, atol=1e-9
    )


def test_carried_leg_cut_at_non_commuting_crossing_still_refuses():
    """Issue #2376 v2 review (1): a carried leg starting at a crossing starts
    a fresh run with no prior ``last_flips``, so non-commuting RHS and
    non-RHS switches at the leg cut remain refused."""
    rhs_tie = (
        "species A, B; A = 1; B = 0; T = 5; T2 = 5; k = 0.2\n"
        "J0: A -> ; k*A\n"
        "J1: -> B; piecewise(A, time >= T2, 0)\n"
        "E1: at (time > T): A = A + 3\n"
    )
    with pytest.raises(SensitivityRefusedForParametersError):
        _legs(rhs_tie, "held", 5.0, 10.0, ["T", "T2", "k"], carry=True)

    nonrhs_tie = (
        "species X; X = 1; T = 5; c = 5; k = 0.2\n"
        "w := piecewise(1, time >= c, 0)\n"
        "J0: X -> ; k*X\n"
        "E1: at (time > T): X = X/2 + w\n"
    )
    with pytest.raises(SensitivityRefusedForParametersError):
        _legs(nonrhs_tie, "held", 5.0, 10.0, ["T", "c", "k"], carry=True)


def test_cascade_with_from_trigger_true_reads_post_arming_state_for_commutation():
    """Issue #2376 v2 review (2): a cascade event with ``fromTrigger=true``
    (SBML default) reads the state immediately after its ``armed_by`` event
    ran, not ``x_before``. Both RHS and non-RHS non-commutation through such a
    cascade are refused, while a genuinely zero-effect cascade keeps its
    columns."""
    rhs_cascade = (
        "species X, Y; X = 0; Y = 0; T = 5; T2 = 5\n"
        "J1: -> X; piecewise(1, time >= T2, 0)\n"
        "E1: at (time > T): X = 0, Y = 1\n"
        "E2: at (Y > 0.5): X = X + 1\n"
    )
    for col in ("T", "T2"):
        with pytest.raises(SensitivityRefusedForParametersError):
            _run(rhs_cascade, "held", [0.0, 4.0, 10.0], [col])

    nonrhs_cascade = (
        "species A, B; A = 0; B = 0; T = 5; c = 5\n"
        "w := piecewise(1, time >= c, 0)\n"
        "E1: at (time > T): A = 5\n"
        "E2: at (A > 1): B = B + (1 - (A - 5)^2 / 25) * w\n"
    )
    for col in ("T", "c"):
        with pytest.raises(SensitivityRefusedForParametersError):
            _run(nonrhs_cascade, "held", [0.0, 4.0, 10.0], [col])

    commuting_cascade = (
        "species A, B; A = 1; B = 0; T = 5; c = 5\n"
        "w := piecewise(1, time >= c, 0)\n"
        "E1: at (time > T): A = 0\n"
        "E2: at (A < 0.5): B = B + A * w\n"
    )
    res = _run(commuting_cascade, "held", [0.0, 4.0, 10.0], ["T", "c"])
    np.testing.assert_allclose(res.sensitivities[-1], 0.0, atol=1e-12)


@pytest.mark.parametrize("from_trigger", [True, False])
def test_two_doses_of_one_instant_that_each_build_on_what_they_read(from_trigger):
    """Read as they trigger, both events set X to 4 where they fire together, and to 4 and then 7
    however little they are apart: no derivative with respect to a time of either."""
    read = "true" if from_trigger else "false"
    text = (
        "species X; X = 1; T1 = 5; T2 = 5; D = 3\n"
        f"E1: at (time >= T1), fromTrigger = {read}: X = X + D\n"
        f"E2: at (time >= T2), fromTrigger = {read}: X = X + D\n"
    )

    def run(name):
        model = bngsim.Model.from_antimony_string(text)
        sim = bngsim.Simulator(model, switches="held", sensitivity_params=[name])
        r = sim.run(sample_times=[0.0, 6.0])
        return np.asarray(r.species)[-1, 0], np.asarray(r.sensitivities)[-1, 0, 0]

    doses = 1 if from_trigger else 2
    assert run("D") == pytest.approx((1 + 3 * doses, doses))
    if from_trigger:
        with pytest.raises(SensitivityRefusedForParametersError, match="cross together there"):
            run("T1")
    else:
        assert run("T1") == pytest.approx((7, 0))


# ── An event a rounding error away from another ─────────────────────────────

# `sin(...)` reads 1 from about 2e-8 before its top at 2.5 to as long after it.
_WAVE_TOP = (
    "species X, N; X = 1; N = 0; k = 0.1; tau = 2.5\n"
    "J: X -> ; k*X\n"
    "E1: at (time > tau): X = X + 1\n"
    "E2: at (sin(2*3.141592653589793*time/10) >= 1): X = 2*X, N = N + 1\n"
)


def test_a_wave_that_tops_at_another_events_time_refuses_the_column_that_parts_them():
    """The schedule puts the top six doubles past 2.5, where `E1` fires a double past it. They are
    one instant: which comes first changes X, so it has no derivative in tau (D12)."""
    with pytest.raises(SensitivityRefusedForParametersError, match="column of tau"):
        _run(_WAVE_TOP, "held", [0.0, 2.0, 4.0], ["tau"])
    _run(_WAVE_TOP, "held", [0.0, 2.0, 4.0], ["k"])


@pytest.mark.parametrize("off", [-1e-8, -1e-10, 1e-10, 1e-8])
def test_an_event_close_to_the_top_of_a_wave_leaves_the_waves_own_event_there(off):
    """`E1` fires where the wave reads 1 already, or still. `E2` fires at the top all the same,
    once each period. It fired with `E1`, so that one of the two changes of X was lost, or once
    more after it."""
    tau = 2.5 + off
    res = _run(_WAVE_TOP, "held", [0.0, 6.0, 14.0], set_params={"tau": tau})
    dose, first = math.exp(-0.1 * (6 - tau)), math.exp(-0.6)
    want = 2 * (first + dose) if off < 0 else 2 * first + dose
    np.testing.assert_allclose(res.species["X"][1], want, rtol=1e-8)
    assert res.species["N"].tolist() == [0.0, 1.0, 2.0]
    slopes = _run(_WAVE_TOP, "held", [0.0, 6.0], ["tau"], {"tau": tau}).sensitivities
    np.testing.assert_allclose(slopes[-1, 0, 0], (2 if off < 0 else 1) * 0.1 * dose, rtol=1e-6)


def test_a_replan_just_after_a_crossing_does_not_find_it_again():
    """The trigger steps up at the instant `C` brings it to its threshold. Planned again from
    there, with `C` a rounding error short, it has no crossing left: the run stopped once more for
    one it had taken."""
    from bngsim._crossing_schedule import crossing_schedule

    model = bngsim.Model.from_antimony_string(
        "species B, C; B = 0; C = 0; T0 = 0.5\n"
        "J0: -> B; 1\n"
        "J1: -> C; 1\n"
        "E1: at (C + piecewise(0, time < T0 + 1, 5) >= T0 + 1): B = 0\n"
    )
    schedule = crossing_schedule(model)
    assert {c.time for c in schedule.evaluate(model, 0.0, 4.0).crossings} == {1.5}
    state = [0.0] * len(model.species_names)
    state[model.species_names.index("C")] = 1.5 - 7e-16
    assert schedule.evaluate(model, 1.5, 4.0, t_ref=1.5, state=state).crossings == ()
