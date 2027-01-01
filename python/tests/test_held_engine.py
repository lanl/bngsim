"""The held engine: ``Simulator(model, switches="held")`` (issue #2052).

Phase 3.5 of #1781. The held engine runs the held copy of a model (#2051) on a
run loop of its own (``src/held_engine.cpp``), stopping on each instant the
crossing schedule (#2050) places and setting the branch slots there. What is
checked here, by the contract's numbers
(``docs/development/integrator-contract.md``):

* a model with no switch runs as the previous engine runs it, to the bit;
* G2, G4: a time switch is a stop hit exactly, and the run restarts there on
  the branch after it, so a law that is constant between its switches is
  integrated exactly;
* G6, D1: a row asked at t is reported at t, and a row exactly on a crossing
  reads the switch as its condition gives it there, the run's last row
  included (D1 as revised for #2056);
* D2 (a): two instants a double apart are two instants, with no error from
  the solver, and a row within the solver's roundoff of the start or of a
  restart is owed (#1646);
* the comment from PR #2302 on #2052: a right-hand side that is not finite on
  the branches just set is refused by name;
* what the engine does not take yet is refused by name, each with its code:
  state switches (#2055) and events (#2056);
* a run reads no SymPy;
* what is set on the model given reaches the held run, and the run's end is
  left on the model given, its saved initial conditions and its carried
  dx/dθ included.

And its forward-sensitivity columns, each against a closed form:

* G5: at each instant the columns jump by ``(f⁻ - f⁺)·τ``, τ from the crossing
  schedule's exact dT/dp trees (Kepler's equation's crossing included, solved
  before the run: D11), and none at a bend; the initial-value columns too;
* G7, D12: two switches crossing at one instant are one batch, whose columns
  are owed where the order does not matter and refused by their code where it
  does, a switch time on a table's step included;
* G6, D1 (a), D2 (a) and #1646 hold for the columns as for the state;
* with no switch, the previous engine's columns to the bit;
* a column whose right-hand side is not finite on the branch just set is
  refused by name;
* a derived parameter pinned by ``set_param`` moves no crossing through its
  expression (issue #188).
"""

from __future__ import annotations

import math
import re
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import bngsim
import numpy as np
import pytest
from bngsim import (
    NotSupportedError,
    SensitivityRefusedForParametersError,
    SensitivityUnsupportedError,
    SimulationError,
    SimulationTimeout,
    UsageError,
)
from bngsim._exceptions import OneSidedSensitivityWarning
from bngsim._simulator import HeldSimulator


def _net(function: str, *, params: str = "", reactions: str = "", functions: str = "") -> str:
    return f"""begin parameters
    1 c 1.5
    2 k1 2
    3 k2 0.25
{params}end parameters
begin functions
    1 f() {function}
{functions}end functions
begin species
    1 X() 1
    2 Z() 0
    3 T() 0
end species
begin reactions
    1 0 2 f
    2 1 0 k2
{reactions}end reactions
begin groups
    1 Xobs 1
    2 Zobs 2
    3 Tobs 3
end groups
"""


def _load(tmp_path: Path, text: str, name: str = "held") -> bngsim.Model:
    path = tmp_path / f"{name}.net"
    path.write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Model.from_net(str(path))


def _held(model: bngsim.Model, **kwargs) -> bngsim.Simulator:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Simulator(model, method="ode", switches="held", **kwargs)


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.tobytes() == b.tobytes()


TIGHT = {"rtol": 1e-10, "atol": 1e-12}


# ── The option ──────────────────────────────────────────────────────────────


def test_switches_takes_live_or_held(tmp_path):
    model = _load(tmp_path, _net("k1*Xobs"))
    assert type(bngsim.Simulator(model, method="ode")) is HeldSimulator
    assert type(bngsim.Simulator(model, method="ode", switches="live")) is bngsim.Simulator
    held = _held(model)
    assert isinstance(held, HeldSimulator)
    assert held.model is model
    with pytest.raises(UsageError) as e:
        bngsim.Simulator(model, method="ode", switches="frozen")
    assert e.value.code == "usage.invalid_argument"


# ── No switch: the previous engine, to the bit ───────────────────────────────────


@pytest.mark.parametrize("codegen", [False, True], ids=["interpreted", "codegen"])
@pytest.mark.parametrize("law", ["k1*Xobs", "k1"], ids=["function", "constant"])
def test_a_model_with_no_switch_runs_as_today_to_the_bit(tmp_path, codegen, law):
    """The held engine's loop with no instant and no stop is the previous engine's warm
    run, step for step: every row, every output and the solver's counts. So is a run that
    continues it, to rounding: the held engine counts that one's time from its start (#1929)."""
    runs = []
    for switches in ("live", "held"):
        model = _load(tmp_path, _net(law), name=switches)
        sim = bngsim.Simulator(model, method="ode", codegen=codegen, switches=switches)
        first = sim.run(t_span=(0.0, 3.0), n_points=31)
        # A run that continues the last, from where it left the model.
        second = sim.run(t_span=(3.0, 5.0), sample_times=[3.0, 3.25, 4.0, 5.0])
        runs.append((first, second))
    (live, live_next), (held, held_next) = runs
    assert _same(live.time, held.time)
    assert _same(live.species, held.species)
    assert _same(live.observables[:], held.observables[:])
    assert _same(live.expressions[:], held.expressions[:])
    assert live.solver_stats == held.solver_stats
    assert _same(live_next.time, held_next.time)
    for name in ("species", "observables", "expressions"):
        was, now = (np.asarray(getattr(r, name)[:]) for r in (live_next, held_next))
        np.testing.assert_allclose(now, was, rtol=1e-12, atol=1e-14, err_msg=name)
    assert live_next.solver_stats == held_next.solver_stats


# ── Time switches: stops hit exactly ────────────────────────────────────────


def test_a_time_step_is_stopped_on_exactly(tmp_path):
    """Z' = k1 after c and 0 before: BDF integrates a constant exactly, so a
    run that stops on c and restarts there on the new branch has Z = k1·(t − c)
    to rounding (G2, G4)."""
    model = _load(tmp_path, _net("if(time()>c,k1,0)"))
    res = _held(model).run(t_span=(0.0, 3.0), n_points=13, **TIGHT)
    t = np.asarray(res.time)
    z = np.asarray(res.species)[:, 1]
    np.testing.assert_allclose(z, 2.0 * np.maximum(t - 1.5, 0.0), rtol=0, atol=1e-13)
    # The row asked at each t is reported at t (G6).
    assert _same(t, np.linspace(0.0, 3.0, 13))


def test_a_switch_with_many_values_takes_each_between_its_crossings(tmp_path):
    """floor(time()) holds each integer between two crossings: Z(3.5) is
    k1·(0 + 1 + 2 + 3·0.5)."""
    model = _load(tmp_path, _net("k1*floor(time())"))
    res = _held(model).run(t_span=(0.0, 3.5), n_points=8, **TIGHT)
    z = np.asarray(res.species)[:, 1]
    exact = [0.0, 0.0, 0.0, 1.0, 2.0, 4.0, 6.0, 9.0]
    np.testing.assert_allclose(z, exact, rtol=0, atol=1e-12)


def test_a_switch_false_only_on_whole_times_holds_true_between_them(tmp_path):
    """MODEL1708310001's dose window: `0 < r - floor(r)`, with r the time
    modulo 21, is false at each whole t and nowhere else, and the schedule
    places no crossing for it. Its value is read inside the run, not on the
    run's end (4) nor at its middle (2), both whole times: Z' = k1 throughout."""
    text = _net(
        "if(0<rem()-floor(rem()),k1,0)", functions="    2 rem() time()-floor(time()/21)*21\n"
    )
    res = _held(_load(tmp_path, text)).run(t_span=(0.0, 4.0), n_points=9, **TIGHT)
    z = np.asarray(res.species)[:, 1]
    np.testing.assert_allclose(z, 2.0 * np.asarray(res.time), rtol=0, atol=1e-12)


def test_a_switch_that_moves_where_the_schedule_has_no_crossing_is_refused(tmp_path):
    """The plan reads a slot at two points inside each piece. Two reads that
    differ mean the schedule missed a crossing between them, and the run is
    refused by name rather than held on one of the two values. The schedule is
    made to drop every crossing of `time() > 2`, which then reads 0 at 1.53
    and 1 at 2.47."""
    model = _load(tmp_path, _net("if(time()>c2,k1,0)", params="    4 c2 2\n"))
    sim = _held(model)

    class Blind:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def evaluate(self, *args, **kwargs):
            ev = self._inner.evaluate(*args, **kwargs)
            return SimpleNamespace(
                crossings=[], pulses=ev.pulses, over_budget=ev.over_budget, root_on_t=ev.root_on_t
            )

    sim._held.schedule = Blind(sim._held.schedule)
    with pytest.raises(NotSupportedError) as e:
        sim.run(t_span=(0.0, 4.0), n_points=5)
    assert e.value.code == "held.not_supported"
    assert "cannot place every crossing of switch 0" in str(e.value)


def test_a_time_switch_in_sbml_is_held(tmp_path):
    """An SBML piecewise on the time, whose loader marks a trigger for the previous
    engine to find by a root: the held engine stops on it instead."""
    text = "model m\n Z = 0; c = 1.5; k1 = 2\n J1: -> Z; piecewise(k1, time > c, 0)\nend"
    model = bngsim.Model.from_antimony_string(text)
    res = _held(model).run(t_span=(0.0, 3.0), n_points=7, **TIGHT)
    z = np.asarray(res.species)[:, 0]
    np.testing.assert_allclose(z, [0, 0, 0, 0, 1, 2, 3], rtol=0, atol=1e-13)


_THROUGH_A_FUNCTION = {
    "truth": "if(g(),k1,0)",
    "not_equal": "if(g()!=0,k1,0)",
    "equal": "if(g()==1,k1,0)",
    "not": "if(not(g()),0,k1)",
    "two_functions_deep": "if(h(),k1,0)",
}
_G_AND_H = "    2 g() if(time()>c,1,0)\n    3 h() g()\n"


@pytest.mark.parametrize("law", sorted(_THROUGH_A_FUNCTION))
def test_a_value_read_off_a_function_that_switches_takes_each_side(tmp_path, law):
    """`if(g(), k1, 0)` with g() = if(time() > c, 1, 0): the truth of g() has
    no crossing of its own, and changes only where g's switch crosses, in
    another function. It was held true over the whole run, read at two
    points both past c, and Z rose from t = 0."""
    text = _net(_THROUGH_A_FUNCTION[law], functions=_G_AND_H)
    res = _held(_load(tmp_path, text)).run(t_span=(0.0, 6.0), n_points=13, **TIGHT)
    t = np.asarray(res.time)
    z = np.asarray(res.species)[:, 1]
    np.testing.assert_allclose(z, 2.0 * np.maximum(t - 1.5, 0.0), rtol=0, atol=1e-12)


def test_a_narrow_pulse_is_stopped_on(tmp_path):
    """A Gaussian pulse narrower than a step the solver would take from 0 to
    50 is stopped on at its centre, as the previous engine stops on it (#1286):
    Y takes the pulse's whole area."""
    text = _net(
        "0.5*kx/((w/4)*sqrt(_pi))*exp(-((time()-c25)/(w/4))^2)",
        params="    4 kx 1\n    5 w 0.003\n    6 c25 25\n",
    )
    model = _load(tmp_path, text)
    res = _held(model).run(t_span=(0.0, 50.0), n_points=3, **TIGHT)
    assert np.asarray(res.species)[-1, 1] == pytest.approx(0.5, rel=1e-8)


def test_a_pulse_stop_restarts_the_run_as_today(tmp_path):
    """A smooth pulse's stop restarts the run, as the previous engine restarts it
    (#1286): the fall after the peak is taken from a first step, not from the
    step that reached the peak. With no switch beside the pulse, the held run
    takes the previous engine's steps; carried on from the peak instead, it took 19 fewer.
    From the restart on the solver counts its time from the peak, so the values are those
    of the previous engine to rounding, 2e-12 here (#1836)."""
    text = _net(
        "kx*exp(-((time()-c25)/w)^2)",
        params="    4 kx 2\n    5 w 0.1\n    6 c25 25.37\n",
    )
    runs = []
    for switches in ("live", "held"):
        model = _load(tmp_path, text, name=switches)
        sim = bngsim.Simulator(model, method="ode", switches=switches)
        runs.append(sim.run(t_span=(0.0, 30.0), n_points=31, rtol=1e-8, atol=1e-11))
    live, held = runs
    assert held.solver_stats == live.solver_stats
    np.testing.assert_allclose(held.species, live.species, rtol=1e-10, atol=1e-13)


def test_a_pulse_stop_on_an_instant_still_restarts_the_run(tmp_path):
    """A pulse's stop and an instant on one double are one stop, and it
    restarts the run as the pulse's stop alone does, even when the instant's
    flips are read only by an output (g, which no reaction reads): the held run
    takes the previous engine's steps."""
    text = _net(
        "kx*exp(-((time()-c25)/w)^2)",
        params="    4 kx 2\n    5 w 0.1\n    6 c25 25.37\n",
        functions="    2 g() if(time()>c25,1,0)\n",
    )
    runs = []
    for switches in ("live", "held"):
        model = _load(tmp_path, text, name=switches)
        sim = bngsim.Simulator(model, method="ode", switches=switches)
        runs.append(sim.run(t_span=(0.0, 30.0), n_points=31, rtol=1e-8, atol=1e-11))
    live, held = runs
    assert len(_held(_load(tmp_path, text, name="slots"))._held.slots) == 1
    assert held.solver_stats == live.solver_stats
    np.testing.assert_allclose(held.species, live.species, rtol=1e-10, atol=1e-13)
    assert list(np.asarray(held.expressions["g"])[25:27]) == [0.0, 1.0]


@pytest.mark.parametrize("columns", [[], ["c", "k2"]], ids=["plain", "sensitivities"])
@pytest.mark.parametrize(
    "hours, once, restarts",
    [
        # The hour is read only inside the other floor, or inside the comparison.
        ("floor(floor(time())/24)", "floor(time()/24)", False),
        (
            "if(floor(time())-24*floor(time()/24)>=12,1,0)",
            "if(time()-24*floor(time()/24)>=12,1,0)",
            False,
        ),
        # A function the condition reads, which no rate reads itself.
        ("if(hour()>=12,1,0)", "if(time()-24*floor(time()/24)>=12,1,0)", False),
        # Here the rate reads the hour too.
        ("floor(floor(time())/24)+0*floor(time())", "floor(time()/24)", True),
        ("floor(floor(time())/24)+0*hour()", "floor(time()/24)", True),
    ],
)
def test_a_flip_the_rates_do_not_read_starts_no_solver(tmp_path, hours, once, restarts, columns):
    """``floor(floor(time())/24)``, the day in many circadian models, turns once a day. The run
    started its solver again at every hour, for the inner ``floor``: 4813 steps in place of 2777
    in MODEL1005050000 (issue #2477). With sensitivities it did so until #2502: 6.7 s in place of
    3.6 s in BIOMD0000000412, to t = 10,000. A comparison of the hour is found to turn only as
    the run goes, and the hour's own flip has the timing its column needs, so there it still
    does. The hour is still right in what else reads it."""
    runs = []
    for name, law in (("nested", hours), ("once", once)):
        text = _net(
            f"c*({law})",
            functions="    2 hour() floor(time())-24*floor(time()/24)\n",
        )
        sim = _held(_load(tmp_path, text, name=name), sensitivity_params=columns or None)
        runs.append(sim.run(t_span=(0.0, 60.0), n_points=121, rtol=1e-8, atol=1e-11))
    nested, plain = runs
    if columns:
        assert np.max(np.abs(plain.sensitivities)) > 10
        np.testing.assert_allclose(nested.sensitivities, plain.sensitivities, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(nested.species, plain.species, rtol=1e-6, atol=1e-9)
    t = np.asarray(nested.time)
    np.testing.assert_array_equal(np.asarray(nested.expressions["hour"]), np.floor(t) % 24)
    more = nested.solver_stats["n_steps"] - plain.solver_stats["n_steps"]
    restarts = restarts or (bool(columns) and ">=" in hours)
    assert (more > 300) if restarts else (more < 20), more


def test_a_day_moves_with_the_phase_its_hours_turn_at(tmp_path):
    """The run goes on over each hour, and at the end of a day, where the inner and the outer
    ``floor`` turn together, the column of the phase takes the jump: Z = c·((t - 24 + p) +
    (t - 48 + p)) after two days."""
    text = _net("c*floor(floor(time()+p)/24)", params="    4 p 0.3\n")
    got, plain = (
        _held(_load(tmp_path, text), sensitivity_params=columns).run(
            sample_times=[0.0, 20.0, 40.0, 60.0], rtol=1e-8, atol=1e-11
        )
        for columns in (["p", "c"], None)
    )
    np.testing.assert_allclose(np.asarray(got.species)[:, 1], [0, 0, 24.45, 72.9], rtol=1e-8)
    s = np.asarray(got.sensitivities)[:, 1]
    np.testing.assert_allclose(s[:, 0], [0, 0, 1.5, 3.0], rtol=1e-8)
    np.testing.assert_allclose(s[:, 1], [0, 0, 16.3, 48.6], rtol=1e-8)
    assert got.solver_stats["n_steps"] < plain.solver_stats["n_steps"] + 50


def test_a_phase_with_no_derivative_is_refused_where_only_a_condition_reads_it(tmp_path):
    """At t = 24 both parts of the inner ``floor`` turn, and q moves the one of them alone."""
    law = "c*floor(floor(time()+if(time()>q,0,1))/24)"
    text = _net(law, params="    4 q 24\n")
    sim = _held(_load(tmp_path, text), sensitivity_params=["q"])
    with pytest.raises(bngsim.SensitivityUnsupportedError):
        sim.run(sample_times=[0.0, 60.0], rtol=1e-8, atol=1e-11)


@pytest.mark.parametrize("columns", [[], ["w"]], ids=["plain", "sensitivities"])
def test_a_state_switch_beside_a_pulse_leaves_its_restart(tmp_path, columns):
    """A pulse's stop restarts the run beside a switch of the state too (contract
    G4), with sensitivities as without: the steps are those of the run with no such
    switch, and the values agree within the run's tolerance. With sensitivities it
    went on unrestarted (#2428)."""
    runs = []
    for name, beside in (("none", ""), ("switch", " + if(Xobs>1e6,1,0)")):
        text = _net(
            "kx*exp(-((time()-c25)/w)^2)" + beside,
            params="    4 kx 2\n    5 w 0.1\n    6 c25 25.37\n",
        )
        sim = _held(_load(tmp_path, text, name=name), sensitivity_params=columns or None)
        runs.append(sim.run(t_span=(0.0, 30.0), n_points=4, rtol=1e-8, atol=1e-11))
    without, beside = runs
    assert beside.solver_stats["n_steps"] == without.solver_stats["n_steps"]
    np.testing.assert_allclose(beside.species, without.species, rtol=1e-8, atol=1e-13)


@pytest.mark.parametrize(
    "law, exact",
    [
        ("100*if(time()>0.5,frac(ln(time())),0)", 397.97616),
        ("100*if(time()>0.5,mod(ln(time()),5),0)", 1387.2425),
    ],
    ids=["frac", "mod"],
)
def test_a_sawtooth_of_a_logarithm_starts_at_a_stop(tmp_path, law, exact):
    """The sawtooth's switches are read again at the stop where its guard lets it in,
    before its flow there has to be finite. These two runs were refused (#2428)."""
    result = _held(_load(tmp_path, _net(law))).run(t_span=(0.0, 10.0), n_points=2)
    assert float(np.asarray(result.species)[-1, 1]) == pytest.approx(exact, rel=2e-6)


# ── Rows on and near instants ───────────────────────────────────────────────


def test_a_row_on_a_crossing_reads_the_branch_its_condition_gives_there(tmp_path):
    """D1: the row at t = c reads f on the branch ``time() > c`` gives at c,
    the one before c, and so does the run's last row when it ends on a
    crossing; the run takes the branch after c there (#2056, SBML 00936)."""
    model = _load(tmp_path, _net("if(time()>c,k1,0)"))
    sim = _held(model)
    res = sim.run(t_span=(0.0, 3.0), sample_times=[0.0, 1.0, 1.5, 2.0, 3.0], **TIGHT)
    assert list(np.asarray(res.expressions["f"])) == [0.0, 0.0, 0.0, 2.0, 2.0]
    z = np.asarray(res.species)[:, 1]
    np.testing.assert_allclose(z, [0, 0, 0, 1, 3], rtol=0, atol=1e-12)
    model.reset()
    res = sim.run(t_span=(0.0, 1.5), sample_times=[0.0, 1.5], **TIGHT)
    assert list(np.asarray(res.expressions["f"])) == [0.0, 0.0]


def test_two_instants_a_double_apart_are_two_instants(tmp_path):
    """D2 (a): switches at c and the next double after it, with a row on
    each. The second is applied with no step, and the row on each reads each
    switch as its condition gives it there (D1): neither on at c, the first
    on the next double."""
    c2 = math.nextafter(1.5, 3.0)
    model = _load(
        tmp_path, _net("if(time()>c,k1,0)+if(time()>c2,k1,0)", params=f"    4 c2 {c2!r}\n")
    )
    times = [0.0, 1.0, 1.5, c2, 2.0, 3.0]
    res = _held(model).run(t_span=(0.0, 3.0), sample_times=times, **TIGHT)
    assert list(np.asarray(res.time)) == times
    assert list(np.asarray(res.expressions["f"])) == [0.0, 0.0, 0.0, 2.0, 4.0, 4.0]
    z = np.asarray(res.species)[:, 1]
    np.testing.assert_allclose(z, [0, 0, 0, 0, 2, 6], rtol=0, atol=1e-12)


@pytest.mark.parametrize("where", ["restart", "start"])
def test_a_row_a_double_after_a_restart_or_the_start_is_owed(tmp_path, where):
    """#1646: a row a double after the restart at c, or after the run's start,
    is reported at the time asked, with the state where the run stands."""
    model = _load(tmp_path, _net("if(time()>c,k1,0)"))
    t0 = 0.0 if where == "restart" else 1.5
    near = math.nextafter(1.5, 3.0)
    times = [t0, 1.5, near, 3.0] if where == "restart" else [t0, near, 3.0]
    res = _held(model).run(t_span=(t0, 3.0), sample_times=times, **TIGHT)
    assert list(np.asarray(res.time)) == times
    f = np.asarray(res.expressions["f"])
    assert f[times.index(near)] == 2.0
    assert np.asarray(res.species)[times.index(near), 1] == 0.0


# ── A right-hand side not finite on its branch ──────────────────────────────


def test_a_right_hand_side_not_finite_on_the_branch_just_set_is_refused_by_name(tmp_path):
    """The comment from PR #2302 on #2052: 1/(time() − c) is infinite on the
    branch set at c, and so is its integral. The run is refused there, naming
    the switch, and never handed to the integrator."""
    model = _load(tmp_path, _net("if(time()>c,1/(time()-c),0)"))
    with pytest.raises(SimulationError) as e:
        _held(model).run(t_span=(0.0, 3.0), n_points=4)
    assert e.value.code == "solver.branch_not_finite"
    text = str(e.value)
    assert "at t = 1.5 on the branches set there" in text
    assert "switch 0, compare in function 'f', = 1" in text
    assert "d[Z()]/dt = inf" in text


def test_a_model_written_only_up_to_the_run_end_runs_to_it():
    """BIOMD0000000527: an SBML piecewise with no otherwise is NaN past its
    last piece. A run that ends where the pieces end integrates nothing on the
    side after it, so the flows there are not checked: the run reaches its end,
    as on the previous engine. A run that goes past it is refused by name."""
    text = "model m\n Z = 0; k1 = 2\n J1: -> Z; piecewise(k1, time <= 1.5)\nend"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = bngsim.Model.from_antimony_string(text)
        past = bngsim.Model.from_antimony_string(text)
    res = _held(model).run(t_span=(0.0, 1.5), n_points=4, **TIGHT)
    np.testing.assert_allclose(np.asarray(res.species)[:, 0], [0, 1, 2, 3], rtol=0, atol=1e-12)
    with pytest.raises(SimulationError) as e:
        _held(past).run(t_span=(0.0, 3.0), n_points=4)
    assert e.value.code == "solver.branch_not_finite"
    assert "at t = 1.5 on the branches set there" in str(e.value)


def test_a_right_hand_side_not_finite_at_the_start_is_refused_by_name(tmp_path):
    """The same at the start, naming the branches the run starts on: the
    first eight of them, and how many more."""
    laws = [f"if(time()>=c{i},1/time(),0)" for i in range(9)]
    params = "".join(f"    {4 + i} c{i} 0\n" for i in range(9))
    model = _load(tmp_path, _net("+".join(laws), params=params))
    with pytest.raises(SimulationError) as e:
        _held(model).run(t_span=(0.0, 3.0), n_points=4)
    assert e.value.code == "solver.branch_not_finite"
    text = str(e.value)
    assert "at t = 0 on the branches the run starts on (switch 0, compare in function" in text
    assert "= 1, and 1 more)" in text


# ── Refusals by name ────────────────────────────────────────────────────────


def _event_model() -> bngsim.Model:
    return bngsim.Model.from_antimony_string(
        "model m\n X = 1; k = 1\n J1: X -> ; k*X\n E1: at (time > 1): X = 1\nend"
    )


def test_events_run_plain_and_with_sensitivities():
    """Models with events run on the held engine plain and with forward sensitivities (#2056)."""
    model = _event_model()
    plain = _held(model).run(t_span=(0.0, 2.0), n_points=5, rtol=1e-9, atol=1e-11)
    assert np.all(np.isfinite(plain.species))
    held_res = _held(model, sensitivity_params=["k"]).run(
        t_span=(0.0, 2.0), n_points=5, start="initial", rtol=1e-9, atol=1e-11
    )
    live_res = bngsim.Simulator(model, sensitivity_params=["k"], switches="live").run(
        t_span=(0.0, 2.0), n_points=5, start="initial", rtol=1e-9, atol=1e-11
    )
    np.testing.assert_allclose(
        held_res.sensitivities[-1], live_res.sensitivities[-1], rtol=1e-6, atol=1e-8
    )


_ROOTED_SENS = {
    "state": lambda p: _load(p, _net("if(Xobs>0.5,k1,0)")),
    "time_root": lambda p: _load(
        p, _net("if(sin(time())+sin(1.4142135623730951*time())>0.8,k1,0)")
    ),
}


@pytest.mark.parametrize("kind", sorted(_ROOTED_SENS))
def test_sensitivities_on_rooted_switches_match_reference(tmp_path, kind):
    """Plain and forward-sensitivity runs on state switches and D11 (a) time
    roots both succeed on the held engine (#2055)."""
    model = _ROOTED_SENS[kind](tmp_path)
    res_plain = _held(model).run(t_span=(0.0, 2.0), n_points=5, rtol=1e-9, atol=1e-11)
    assert np.all(np.isfinite(res_plain.species))

    held_res = _held(model, sensitivity_params=["k1"]).run(
        t_span=(0.0, 2.0), n_points=5, start="initial", rtol=1e-9, atol=1e-11
    )
    if kind == "state":
        live_res = bngsim.Simulator(model, sensitivity_params=["k1"], switches="live").run(
            t_span=(0.0, 2.0), n_points=5, start="initial", rtol=1e-9, atol=1e-11
        )
        np.testing.assert_allclose(
            np.asarray(held_res.species), np.asarray(live_res.species), rtol=1e-6, atol=1e-8
        )
        np.testing.assert_allclose(
            np.asarray(held_res.sensitivities),
            np.asarray(live_res.sensitivities),
            rtol=1e-6,
            atol=1e-8,
        )
    else:
        # The previous engine refuses k1 on an unbracketable time condition (#2082);
        # verify held's column against central FD of plain trajectories.
        h = 1e-6
        m_hi = _ROOTED_SENS[kind](tmp_path)
        m_hi.set_param("k1", model.get_param("k1") + h)
        m_lo = _ROOTED_SENS[kind](tmp_path)
        m_lo.set_param("k1", model.get_param("k1") - h)
        y_hi = np.asarray(
            _held(m_hi).run(t_span=(0.0, 2.0), n_points=5, rtol=1e-10, atol=1e-12).species
        )
        y_lo = np.asarray(
            _held(m_lo).run(t_span=(0.0, 2.0), n_points=5, rtol=1e-10, atol=1e-12).species
        )
        fd = (y_hi - y_lo) / (2.0 * h)
        np.testing.assert_allclose(
            np.asarray(held_res.sensitivities)[:, :, 0], fd, rtol=1e-5, atol=1e-6
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "ssa"},
        {"jacobian": "jax"},
    ],
    ids=["ssa", "jax"],
)
def test_a_simulator_the_engine_does_not_take_is_refused(tmp_path, kwargs):
    model = _load(tmp_path, _net("if(time()>c,k1,0)"))
    kwargs = {"method": "ode", **kwargs}
    with pytest.raises(NotSupportedError) as e:
        bngsim.Simulator(model, switches="held", **kwargs)
    assert e.value.code == "held.not_supported"


RULES_ALONE = "model m\n p = 1; q := piecewise(2, time > 1, 1)*p*time\nend"


def test_a_model_with_no_species_runs_as_on_todays_engine():
    """Its outputs are its rules alone: each row is the rules read at the row's
    time, so there is nothing to hold (issue #2059). By hand, q is t up to
    t = 1 and 2t after it, and three times that at p = 3."""
    model = bngsim.Model.from_antimony_string(RULES_ALONE)
    assert model.n_species == 0
    sim = _held(model)
    first = sim.run(t_span=(0, 2), n_points=5)
    np.testing.assert_array_equal(first.expressions["q"], [0.0, 0.5, 1.0, 3.0, 4.0])
    model.set_param("p", 3.0)
    second = sim.run(t_span=(2, 4), n_points=3)
    np.testing.assert_array_equal(second.expressions["q"], [12.0, 18.0, 24.0])
    today = bngsim.Simulator(bngsim.Model.from_antimony_string(RULES_ALONE), switches="live")
    assert _same(first.expressions[:], today.run(t_span=(0, 2), n_points=5).expressions[:])


@pytest.mark.parametrize("switches", ["live", "held"])
def test_a_column_of_a_rule_that_steps_is_refused_on_both_engines(switches):
    """floor(time*p) steps at times that move with p. A model with no species has no
    plan to refuse its column, so the held engine asks the previous engine's check."""
    model = bngsim.Model.from_antimony_string("model m\n p = 1; q := floor(time*p)\nend")
    sim = bngsim.Simulator(model, switches=switches, sensitivity_params=["p"])
    with pytest.raises(bngsim.SensitivityUnsupportedError):
        sim.run(t_span=(0, 2), n_points=5)


@pytest.mark.parametrize("kwargs", [{"method": "ssa"}, {"jacobian": "jax"}], ids=["ssa", "jax"])
def test_a_model_with_no_species_keeps_the_engines_refusals(kwargs):
    model = bngsim.Model.from_antimony_string(RULES_ALONE)
    with pytest.raises(NotSupportedError) as e:
        bngsim.Simulator(model, switches="held", **kwargs)
    assert e.value.code == "held.not_supported"


def test_a_value_set_on_a_derived_parameter_reaches_the_held_run(tmp_path):
    """kd = 2*k1 given the value 7 on the model given is no longer derived
    there (issue #188). The held run holds it at 7 as the previous engine does:
    with k1 moved to 3.5 before the run, where the held copy would derive 7
    itself, and after k1 moves on. Written back to its expression's value it
    is derived again, and follows k1."""
    text = _net("if(time()>c,kd,0)", params="    4 kd 2*k1\n")
    steps = [
        ((("kd", 7.0), ("k1", 3.5)), 7.0),
        ((("k1", 1.0),), 7.0),
        ((("kd", 2.0),), 2.0),
        ((("k1", 4.0),), 8.0),
    ]
    runs: dict[str, list] = {}
    for switches in ("live", "held"):
        model = _load(tmp_path, text, name=switches)
        sim = bngsim.Simulator(model, method="ode", switches=switches)
        out = runs.setdefault(switches, [])
        for settings, _ in steps:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for name, value in settings:
                    model.set_param(name, value)
            res = sim.run(t_span=(0.0, 3.0), n_points=7, start="initial", **TIGHT)
            out.append(np.asarray(res.species)[:, 1])
    after = np.maximum(np.linspace(0.0, 3.0, 7) - 1.5, 0.0)
    for (_, kd), live, held in zip(steps, runs["live"], runs["held"], strict=True):
        np.testing.assert_allclose(held, kd * after, rtol=0, atol=1e-12)
        # The previous engine steps over c, to its tolerance.
        np.testing.assert_allclose(live, held, rtol=0, atol=1e-9)


def test_the_timeout_covers_the_plan(tmp_path):
    """timeout= is the whole run's: a switch that flips 100,000 times takes
    the plan over a second to work out, and the run is stopped there as the previous engine's
    would be, not after the plan and a loop that each fit the budget alone."""
    model = _load(tmp_path, _net("if(time()-1e-6*floor(time()/1e-6)<5e-7,k1,0)"))
    with pytest.raises(SimulationTimeout) as e:
        _held(model).run(t_span=(0.0, 0.05), n_points=3, timeout=0.1)
    assert e.value.code == "run.timeout"
    assert e.value.timeout == 0.1
    assert e.value.elapsed > 0.1


# ── No SymPy in a run ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"codegen": False, "jacobian": "fd"}],
    ids=["default", "interpreted"],
)
def test_a_held_run_reads_no_sympy(tmp_path, kwargs):
    """No function of SymPy is called while a held run plans and runs: its
    schedule is evaluated in ExprTk and its slots read by their probes."""
    model = _load(tmp_path, _net("if(time()>c,k1,0)+k1*floor(time())"))
    sim = _held(model, **kwargs)
    called: list[str] = []

    def profile(frame, event, arg):
        if event == "call" and "/sympy/" in frame.f_code.co_filename.replace("\\", "/"):
            called.append(frame.f_code.co_name)

    for _ in range(2):
        sys.setprofile(profile)
        try:
            sim.run(t_span=(0.0, 3.0), n_points=7, start="initial")
        finally:
            sys.setprofile(None)
    assert called == []


# ── The model given and the held copy ───────────────────────────────────────


def test_a_parameter_set_on_the_model_reaches_the_held_run(tmp_path):
    model = _load(tmp_path, _net("if(time()>c,k1,0)"))
    sim = _held(model)
    model.set_param("c", 2.0)
    res = sim.run(t_span=(0.0, 3.0), n_points=7, **TIGHT)
    z = np.asarray(res.species)[:, 1]
    np.testing.assert_allclose(z, [0, 0, 0, 0, 0, 1, 2], rtol=0, atol=1e-12)


def test_a_reset_or_a_concentration_set_on_the_model_reaches_the_held_run(tmp_path):
    """The held run starts where the model given stands: a reset between runs
    puts it back at its start, and a concentration set on it is read."""
    model = _load(tmp_path, _net("if(time()>c,k1,0)"))
    sim = _held(model)
    first = sim.run(t_span=(0.0, 3.0), n_points=7, **TIGHT)
    model.reset()
    again = sim.run(t_span=(0.0, 3.0), n_points=7, **TIGHT)
    assert _same(again.species, first.species)
    model.reset()
    model.set_concentration("Z()", 5.0)
    res = sim.run(t_span=(0.0, 3.0), n_points=7, **TIGHT)
    z = np.asarray(res.species)[:, 1]
    exact = 5.0 + 2.0 * np.maximum(np.linspace(0.0, 3.0, 7) - 1.5, 0.0)
    np.testing.assert_allclose(z, exact, rtol=0, atol=1e-12)


def test_a_held_result_is_made_again_on_the_held_engine(tmp_path, monkeypatch):
    """The run's record names its engine, so Result.rerun() and Result.check()
    make a held run again on the held engine, never on the previous one, which steps
    over the crossing and leaves Z(1.5) at 1.6e-11 where it is 0."""
    model = _load(tmp_path, _net("if(time()>c,k1,0)"))
    first = _held(model).run(t_span=(0.0, 3.0), n_points=7, **TIGHT)
    assert first.record["run"]["switches"] == "held"
    live = bngsim.Simulator(
        _load(tmp_path, _net("k1"), name="live"), method="ode", switches="live"
    )
    assert live.run(t_span=(0.0, 1.0), n_points=2).record["run"]["switches"] == "live"

    todays = []
    run_on_today = bngsim.Simulator._core_run

    def counted(self, *args, **kwargs):
        todays.append(type(self).__name__)
        return run_on_today(self, *args, **kwargs)

    monkeypatch.setattr(bngsim.Simulator, "_core_run", counted)
    again = first.rerun()
    assert _same(again.species, first.species)
    first.check()
    assert todays == []


def test_the_run_leaves_its_end_on_the_model_and_the_next_run_continues_it(tmp_path):
    """A run over (0, 1.5) left on the model given, then one over (1.5, 3)
    from where it stands, give the run over (0, 3): the first ends on the
    crossing and the second starts on the branch after it."""
    one = _held(_load(tmp_path, _net("if(time()>c,k1,0)"), name="one"))
    whole = one.run(t_span=(0.0, 3.0), sample_times=[0.0, 1.5, 3.0], **TIGHT)

    model = _load(tmp_path, _net("if(time()>c,k1,0)"), name="split")
    sim = _held(model)
    first = sim.run(t_span=(0.0, 1.5), sample_times=[0.0, 1.5], **TIGHT)
    assert model._core.current_time == 1.5
    assert list(model._core.get_state()) == list(np.asarray(first.species)[-1])
    second = sim.run(t_span=(1.5, 3.0), sample_times=[1.5, 3.0], **TIGHT)
    assert _same(np.asarray(first.species)[-1], np.asarray(whole.species)[1])
    np.testing.assert_allclose(
        np.asarray(second.species)[-1], np.asarray(whole.species)[-1], rtol=1e-9, atol=1e-12
    )
    assert np.asarray(second.species)[-1, 1] == pytest.approx(3.0, abs=1e-12)


def test_a_baseline_saved_after_the_simulator_is_built_is_where_a_reset_starts(tmp_path):
    """save_concentrations() on the model given, after the held Simulator is
    built, makes its state the initial conditions a reset returns to: a run
    with start='initial' starts there, as on the previous engine, not at the held
    copy's own."""
    starts = {}
    for switches in ("live", "held"):
        model = _load(tmp_path, _net("if(time()>c,k1,0)"), name=switches)
        sim = bngsim.Simulator(model, method="ode", switches=switches)
        model.set_concentration("X()", 5.0)
        model.save_concentrations()
        model.set_concentration("X()", 7.0)
        res = sim.run(t_span=(0.0, 3.0), n_points=7, start="initial", **TIGHT)
        starts[switches] = np.asarray(res.species)[0]
        assert model._core.ic_baseline_saved
    assert list(starts["held"]) == [5.0, 0.0, 0.0]
    assert _same(starts["live"], starts["held"])


# ── Forward-sensitivity columns ─────────────────────────────────────────────


def _columns(model: bngsim.Model, params=(), ic=(), **kwargs) -> bngsim.Simulator:
    return _held(model, sensitivity_params=list(params), sensitivity_ic=list(ic), **kwargs)


EXACT = {"rtol": 1e-12, "atol": 1e-14}
ROWS = {"t_span": (0.0, 4.0), "n_points": 9}  # rows on t = 1.5 and 3, on crossings


def _after(t, at):
    """1 from ``at`` on, the side after it included (D1 (a))."""
    return (np.asarray(t) >= at).astype(float)


def _step(t, p):
    c, k1 = p["c"], p["k1"]
    on = _after(t, c)
    return k1 * np.maximum(t - c, 0.0), {"c": -k1 * on, "k1": np.maximum(t - c, 0.0)}


def _pulse(t, p):
    c, d, k1 = p["c"], p["d"], p["k1"]
    width = np.clip(np.minimum(t, d) - c, 0.0, None)
    return k1 * width, {"c": -k1 * _after(t, c), "d": k1 * _after(t, d), "k1": width}


def _sawtooth(t, p):
    c, k1 = p["c"], p["k1"]
    n = np.floor(t / c)
    z = k1 * (n * c**2 / 2 + (t - n * c) ** 2 / 2)
    return z, {"c": k1 * n * ((n + 1) * c - t), "k1": z / k1}


_SHAPES = {
    "step": ("if(time()>c,k1,0)", "", _step, ("c", "k1")),
    "pulse": ("if(time()>c&&time()<d,k1,0)", "    4 d 2.5\n", _pulse, ("c", "d", "k1")),
    "sawtooth": ("k1*(time()-c*floor(time()/c))", "", _sawtooth, ("c", "k1")),
}


@pytest.mark.parametrize("shape", sorted(_SHAPES))
def test_columns_jump_at_each_instant_by_the_schedules_tau(tmp_path, shape):
    """G5 and D1 (a): Z' is a step, a pulse or a sawtooth in time, and each
    column of Z is its closed form at every row, a row on a crossing reporting
    the side after it. The sawtooth's onset moves by n with its period at the
    n-th crossing, and the previous engine refuses its columns: floor() is not
    differentiated."""
    law, params, exact, names = _SHAPES[shape]
    model = _load(tmp_path, _net(law, params=params))
    res = _columns(model, names).run(**ROWS, **EXACT)
    t = np.asarray(res.time)
    values = {name: float(model._core.get_param(name)) for name in names}
    z, cols = exact(t, values)
    np.testing.assert_allclose(np.asarray(res.species)[:, 1], z, rtol=1e-10, atol=1e-12)
    S = np.asarray(res.sensitivities)
    for j, name in enumerate(names):
        np.testing.assert_allclose(S[:, 1, j], cols[name], rtol=1e-10, atol=1e-12, err_msg=name)


@pytest.mark.parametrize("law", sorted(_THROUGH_A_FUNCTION))
def test_columns_jump_where_the_function_a_value_is_read_off_switches(tmp_path, law):
    """The step of test_a_value_read_off_a_function_that_switches_takes_each_side
    has the step's columns: dZ/dc jumps to -k1 at c, where g's switch
    crosses."""
    model = _load(tmp_path, _net(_THROUGH_A_FUNCTION[law], functions=_G_AND_H))
    res = _columns(model, ("c", "k1")).run(t_span=(0.0, 6.0), n_points=13, **EXACT)
    t = np.asarray(res.time)
    z, cols = _step(t, {"c": 1.5, "k1": 2.0})
    np.testing.assert_allclose(np.asarray(res.species)[:, 1], z, rtol=1e-10, atol=1e-12)
    S = np.asarray(res.sensitivities)
    for j, name in enumerate(("c", "k1")):
        np.testing.assert_allclose(S[:, 1, j], cols[name], rtol=1e-10, atol=1e-12, err_msg=name)


def test_kepler_crossing_columns_come_from_its_solve(tmp_path):
    """D11 (b): time() - e*sin(time()) > M crosses once, at Kepler's
    equation's root t*, solved before the run. Its columns move it by
    dt*/de = sin t*/(1 - e cos t*) and dt*/dM = 1/(1 - e cos t*), and
    Z = k0·min(t, t*) + k1·(t - t*)+. The previous engine refuses every column."""
    model = _load(
        tmp_path,
        _net(
            "if(time()-e*sin(time())>M,k1,k0)", params="    4 e 0.5\n    5 M 1.2\n    6 k0 0.1\n"
        ),
    )
    e, M, k0, k1 = 0.5, 1.2, 0.1, 2.0
    ts = M
    for _ in range(50):
        ts -= (ts - e * math.sin(ts) - M) / (1 - e * math.cos(ts))
    slope = 1 - e * math.cos(ts)
    res = _columns(model, ("e", "M", "k0", "k1")).run(**ROWS, **EXACT)
    t = np.asarray(res.time)
    on = _after(t, ts)
    S = np.asarray(res.sensitivities)[:, 1, :]
    exact = np.column_stack(
        [
            (k0 - k1) * math.sin(ts) / slope * on,
            (k0 - k1) / slope * on,
            np.minimum(t, ts),
            np.maximum(t - ts, 0.0),
        ]
    )
    np.testing.assert_allclose(S, exact, rtol=0, atol=1e-12)


def test_initial_value_columns_carry_through_an_instant(tmp_path):
    """X' = -(k2 + g)·X with g = if(time() > c, k1, k2): dX/dX(0) = X at every
    row, and dX/dc = (k1 - k2)·X from c on."""
    model = _load(
        tmp_path, _net("0", functions="    2 g() if(time()>c,k1,k2)\n", reactions="    3 1 0 g\n")
    )
    res = _columns(model, ("c",), ("X()",)).run(**ROWS, **EXACT)
    t, x = np.asarray(res.time), np.asarray(res.species)[:, 0]
    np.testing.assert_allclose(np.asarray(res.sensitivities_ic)[:, 0, 0], x, rtol=1e-11, atol=0)
    np.testing.assert_allclose(
        np.asarray(res.sensitivities)[:, 0, 0],
        (2.0 - 0.25) * x * _after(t, 1.5),
        rtol=1e-11,
        atol=0,
    )


@pytest.mark.parametrize("k1, k2", [(2.0, 0.25), (0.1, 0.2)], ids=["exact", "rounded"])
def test_two_switches_at_one_instant_whose_order_does_not_matter_have_columns(tmp_path, k1, k2):
    """G7: if(t > c, k1, 0) + if(t > e, k2, 0) with c = e, one batch at 1.5.
    Which crosses first does not change the sum, and both columns are owed:
    -k1 and -k2 from 1.5 on (coincident_sum), with Z = (k1 + k2)·(t - 1.5).
    With k1 = 0.1 and k2 = 0.2 the two orders agree only to within their
    rounding (0.2 - (0.1 + 0.2) is not -0.1 in doubles), which is agreement."""
    model = _load(tmp_path, _net("if(time()>c,k1,0)+if(time()>e,k2,0)", params="    4 e 1.5\n"))
    model.set_param("k1", k1)
    model.set_param("k2", k2)
    res = _columns(model, ("c", "e")).run(**ROWS, **EXACT)
    t = np.asarray(res.time)
    on = _after(t, 1.5)
    S = np.asarray(res.sensitivities)[:, 1, :]
    np.testing.assert_allclose(S, np.column_stack([-k1 * on, -k2 * on]), rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(res.species)[:, 1], (k1 + k2) * np.maximum(t - 1.5, 0.0), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize(
    "law",
    ["if(time()>c,1,0)*if(time()>e,k1,0)", "if(time()>c||time()>e,k1,0)"],
    ids=["product", "or"],
)
def test_two_switches_at_one_instant_whose_order_matters_have_one_sided_columns(tmp_path, law):
    """D12: at c = e the onset is max(c, e) or min(c, e), whose slope in c or e
    has two sides there (coincident_and). Their columns are those for c or e
    increasing, and are named; k1's, which moves neither, is owed
    (test_held_one_sided_columns.py has more of them)."""
    model = _load(tmp_path, _net(law, params="    4 e 1.5\n"))
    with pytest.warns(OneSidedSensitivityWarning, match="'c' increasing, 'e' increasing"):
        res = _columns(model, ("c", "e", "k1")).run(**ROWS, **EXACT)
    assert res.one_sided_sensitivities == [(1.5, {"c": "increasing", "e": "increasing"})]
    t = np.asarray(res.time)
    later = -2.0 * _after(t, 1.5) if "*" in law else 0.0 * t
    np.testing.assert_allclose(
        np.asarray(res.sensitivities)[:, 1],
        np.column_stack([later, later, np.maximum(t - 1.5, 0.0)]),
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "law, params",
    [
        ("if(time()>max(c,e),k1,0)", ""),
        ("if(time()>=max(c,e),k1,0)", ""),
        ("if(min(time()-c,time()-e)>0,k1,0)", ""),
        ("if(time()>max(d,e),k1,0)", "    5 d c*1\n"),
    ],
    ids=["max", "max reached", "min", "derived"],
)
def test_a_switch_time_at_a_tie_of_its_parameters_has_no_column_there(tmp_path, law, params):
    """D12: the onset max(c, e) is c on one side of c = e and e on the other,
    so at c = e it has no derivative in either, nor in c through a derived
    d = c. The previous engine refuses these models' columns outright. Here those
    two are refused at the instant, by code, and k1's is owed. With e a
    double above c the onset is e, and its columns are one-sided and exact
    (D2 (a)): dZ/dc = 0, dZ/de = -k1 from e on."""
    model = _load(tmp_path, _net(law, params="    4 e 1.5\n" + params))
    with pytest.raises(SensitivityRefusedForParametersError) as err:
        _columns(model, ("c", "e", "k1")).run(**ROWS, **EXACT)
    assert err.value.code == "sens.refused_for_parameters"
    assert (
        "at t = 1.5 for the columns of c and e: the time a switch crosses there has no "
        "derivative with respect to them" in str(err.value)
    )
    model.reset()
    res = _columns(model, ("k1",)).run(**ROWS, **EXACT)
    t = np.asarray(res.time)
    np.testing.assert_allclose(
        np.asarray(res.sensitivities)[:, 1, 0], np.maximum(t - 1.5, 0.0), rtol=0, atol=1e-12
    )
    model.reset()
    later = math.nextafter(1.5, 2.0)
    model.set_param("e", later)
    res = _columns(model, ("c", "e")).run(**ROWS, **EXACT)
    on = _after(np.asarray(res.time), later)
    S = np.asarray(res.sensitivities)[:, 1, :]
    np.testing.assert_allclose(S, np.column_stack([0.0 * on, -2.0 * on]), rtol=0, atol=1e-12)


def test_a_double_root_has_no_column_in_the_parameters_that_split_it(tmp_path):
    """(t - c)(t - e) > 0 is off between c and e, so Z = k1·(t - |e - c|)
    past both, which has no derivative in c or e at c = e. There the roots
    meet in a touch the switch keeps its value through, and those columns
    are refused at it. At c = 1 and e = 2, dZ/dc = k1 from 1 on and dZ/de =
    -k1 from 2 on."""
    model = _load(tmp_path, _net("if((time()-c)*(time()-e)>0,k1,0)", params="    4 e 1.5\n"))
    with pytest.raises(SensitivityRefusedForParametersError) as err:
        _columns(model, ("c", "e", "k1")).run(**ROWS, **EXACT)
    assert (
        "at t = 1.5 for the columns of c and e: the time a switch crosses there has no "
        "derivative with respect to them" in str(err.value)
    )
    model.reset()
    model.set_param("c", 1.0)
    model.set_param("e", 2.0)
    res = _columns(model, ("c", "e")).run(**ROWS, **EXACT)
    t = np.asarray(res.time)
    S = np.asarray(res.sensitivities)[:, 1, :]
    np.testing.assert_allclose(
        S, np.column_stack([2.0 * _after(t, 1.0), -2.0 * _after(t, 2.0)]), rtol=0, atol=1e-11
    )
    np.testing.assert_allclose(
        np.asarray(res.species)[:, 1],
        2.0 * (np.minimum(t, 1.0) + np.maximum(t - 2.0, 0.0)),
        rtol=0,
        atol=1e-11,
    )


def test_a_switch_time_with_a_kink_at_a_tie_has_no_column_there(tmp_path):
    """time() > 1 + |c - e| crosses at 1 at c = e, where dT/dc = sgn(c - e)
    is 1 on one side and -1 on the other: c's and e's columns are refused
    there. At c = 1.5 and e = 1, dZ/dc = -k1 and dZ/de = k1 from 1.5 on."""
    model = _load(tmp_path, _net("if(time()>1+abs(c-e),k1,0)", params="    4 e 1.5\n"))
    with pytest.raises(SensitivityRefusedForParametersError) as err:
        _columns(model, ("c", "e")).run(**ROWS, **EXACT)
    assert "at t = 1 for the columns of c and e: the time a switch crosses there" in str(err.value)
    model.reset()
    model.set_param("e", 1.0)
    res = _columns(model, ("c", "e")).run(**ROWS, **EXACT)
    on = _after(np.asarray(res.time), 1.5)
    S = np.asarray(res.sensitivities)[:, 1, :]
    np.testing.assert_allclose(S, np.column_stack([-2.0 * on, 2.0 * on]), rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "law", ["if(sin(time())>a,k1,0)", "ceil(a*sin(time()))*k1"], ids=["crest", "ceil"]
)
def test_a_touch_a_column_moves_is_refused_there(tmp_path, law):
    """At a = 1 the level meets sin's crest at pi/2: the switch keeps its
    value through the touch, but a moved by any amount opens a window there,
    or none, so a's column has no derivative there and is refused at the
    touch. k1's is owed."""
    model = _load(tmp_path, _net(law, params="    4 a 1\n"))
    with pytest.raises(SensitivityRefusedForParametersError) as err:
        _columns(model, ("a", "k1")).run(**ROWS, **EXACT)
    # The touch's time as the message prints it, which is the crest to the
    # ulp, whatever the platform's asin and number printing.
    found = re.search(
        r"at t = (\S+) for the column of a: the time a switch crosses there", str(err.value)
    )
    assert found is not None, str(err.value)
    assert abs(float(found.group(1)) - math.pi / 2) <= 4 * math.ulp(math.pi / 2)
    model.reset()
    res = _columns(model, ("k1",)).run(**ROWS, **EXACT)
    assert np.all(np.isfinite(np.asarray(res.sensitivities)))


def test_columns_at_two_instants_a_double_apart_are_two_jumps(tmp_path):
    """D2 (a): the product of switches at c and at the next double after it
    turns on at c2 alone: dZ/dc = 0 and dZ/dc2 = -k1 from c2 on, with a row on
    each instant reporting the side after it."""
    c2 = math.nextafter(1.5, 3.0)
    model = _load(
        tmp_path, _net("if(time()>c,1,0)*if(time()>c2,k1,0)", params=f"    4 c2 {c2!r}\n")
    )
    times = [0.0, 1.0, 1.5, c2, 2.0, 3.0]
    res = _columns(model, ("c", "c2")).run(t_span=(0.0, 3.0), sample_times=times, **EXACT)
    assert list(np.asarray(res.time)) == times
    S = np.asarray(res.sensitivities)[:, 1, :]
    assert list(S[:, 0]) == [0.0] * 6
    assert list(S[:, 1]) == [0.0, 0.0, 0.0, -2.0, -2.0, -2.0]


@pytest.mark.parametrize("where", ["restart", "start"])
def test_a_column_row_a_double_after_a_restart_or_the_start_is_owed(tmp_path, where):
    """#1646 for the columns: a row a double after the instant at c, or after
    a start on it, reports the columns there, jumped at c."""
    model = _load(tmp_path, _net("if(time()>c,k1,0)"))
    t0 = 0.0 if where == "restart" else 1.5
    near = math.nextafter(1.5, 3.0)
    times = [t0, 1.5, near, 3.0] if where == "restart" else [t0, near, 3.0]
    # From a start on c, the column is one-sided (test_held_one_sided_columns.py).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OneSidedSensitivityWarning)
        res = _columns(model, ("c", "k1")).run(t_span=(t0, 3.0), sample_times=times, **EXACT)
    assert list(np.asarray(res.time)) == times
    row = np.asarray(res.sensitivities)[times.index(near), 1]
    assert row[0] == -2.0
    assert row[1] == pytest.approx(near - 1.5, abs=1e-15)


def test_the_last_row_on_a_crossing_reports_the_columns_after_it(tmp_path):
    """D1 (a) on the run's last row: a run ending on c reports dZ/dc = -k1."""
    model = _load(tmp_path, _net("if(time()>c,k1,0)"))
    res = _columns(model, ("c",)).run(t_span=(0.0, 1.5), sample_times=[0.0, 1.5], **EXACT)
    assert list(np.asarray(res.sensitivities)[:, 1, 0]) == [0.0, -2.0]


_TABLE = """begin parameters
    1 r 1
    2 tau {tau!r}
end parameters
begin functions
    1 g() tfun([0,3],[0.5,1],time(),method=>"step")
    2 fY() r*if(time()>=tau,1,0.25)*g()
    3 fW() r*g()
end functions
begin species
    1 Y() 0
    2 W() 0
end species
begin reactions
    1 0 1 fY
    2 0 2 fW
end reactions
"""


@pytest.mark.parametrize("tau", [2.0, 3.0, 3.5])
def test_a_switch_time_on_a_table_step(tmp_path, tau):
    """Y' = r·gate·g, the gate 0.25 before tau and 1 from it, the step table g
    0.5 before 3 and 1 from 3 (table_kink_switch_time, #1797). dY/dtau is
    -0.75·r·g(tau) from tau on: -0.375 below 3 and -0.75 above it. At tau = 3
    the two differ, and the column is the one for tau increasing (D12), where
    the previous engine returns -0.875. W' = r·g reads no tau: its column is 0
    throughout, on the step too (table_step_switch_time), and r's columns are
    owed."""
    model = _load(tmp_path, _TABLE.format(tau=tau))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = _columns(model, ("tau", "r")).run(**ROWS, **EXACT)
    sided = [(3.0, {"tau": "increasing"})] if tau == 3.0 else []
    assert res.one_sided_sensitivities == sided
    assert [w.category for w in caught] == [OneSidedSensitivityWarning] * len(sided)
    t = np.asarray(res.time)
    S = np.asarray(res.sensitivities)
    g_tau = 1.0 if tau >= 3.0 else 0.5
    np.testing.assert_allclose(S[:, 0, 0], -0.75 * g_tau * _after(t, tau), rtol=0, atol=1e-12)
    assert list(S[:, 1, 0]) == [0.0] * len(t)


@pytest.mark.parametrize("ic", [False, True], ids=["params", "params_and_ic"])
@pytest.mark.parametrize("law", ["k1*Xobs", "k1"], ids=["function", "constant"])
def test_a_model_with_no_switch_gives_todays_columns_to_the_bit(tmp_path, law, ic):
    """With no instant and no stop the held engine's sensitivity run is
    the previous engine's, step for step: every row, every column and the solver's counts,
    a second run that carries the first's columns included."""
    runs = []
    for switches in ("live", "held"):
        model = _load(tmp_path, _net(law), name=switches)
        sim = bngsim.Simulator(
            model,
            method="ode",
            switches=switches,
            sensitivity_params=["k1", "k2"],
            sensitivity_ic=["X()"] if ic else [],
        )
        first = sim.run(t_span=(0.0, 3.0), n_points=31)
        seed = np.asarray(model._core.pending_sensitivity_seed())
        second = (
            None
            if ic
            else sim.run(
                t_span=(3.0, 5.0), sample_times=[3.0, 3.25, 4.0, 5.0], carry_sensitivities=True
            )
        )
        runs.append((first, seed, second))
    (live, live_seed, live_next), (held, held_seed, held_next) = runs
    assert _same(live_seed, held_seed) and live_seed.size
    assert _same(live.time, held.time)
    assert _same(live.species, held.species)
    assert _same(live.sensitivities, held.sensitivities)
    assert _same(live.sensitivities_observables, held.sensitivities_observables)
    if ic:
        assert _same(live.sensitivities_ic, held.sensitivities_ic)
    assert live.solver_stats == held.solver_stats
    if not ic:  # To rounding: the held engine counts this one's time from its start (#1929).
        assert _same(live_next.time, held_next.time)
        for name in ("species", "sensitivities", "sensitivities_observables"):
            was, now = (np.asarray(getattr(r, name)) for r in (live_next, held_next))
            np.testing.assert_allclose(now, was, rtol=1e-12, atol=1e-14, err_msg=name)
        assert live_next.solver_stats == held_next.solver_stats


def test_columns_carried_into_a_second_run_continue_the_first(tmp_path):
    """A run over (0, 2) left on the model, then one over (2, 4) with
    carry_sensitivities=True, give the columns of the run over (0, 4): the
    first leaves its columns on the model as its dx/dθ, as the previous engine
    does, and the second starts from them."""
    model = _load(tmp_path, _net("if(time()>c,k1,0)"))
    sim = _columns(model, ("c", "k1"))
    sim.run(t_span=(0.0, 2.0), n_points=3, **EXACT)
    assert list(model._core.pending_sensitivity_seed_param_names) == ["c", "k1"]
    res = sim.run(t_span=(2.0, 4.0), n_points=3, carry_sensitivities=True, **EXACT)
    S = np.asarray(res.sensitivities)[:, 1, :]
    np.testing.assert_allclose(S, [[-2.0, 0.5], [-2.0, 1.5], [-2.0, 2.5]], rtol=0, atol=1e-12)


def test_a_pinned_derived_parameter_moves_no_crossing(tmp_path):
    """d = 2*c times the switch: dZ/dc = -2·k1 from d on. Pinned by
    set_param, d no longer follows c (issue #188), and dZ/dc is 0; written
    back to its expression's value, it follows c again."""
    model = _load(
        tmp_path, _net("if(time()>d,k1,0)", params="    4 d 2*c\n").replace("1 c 1.5", "1 c 0.75")
    )
    sim = _columns(model, ("c",))
    expected = []
    for d, follows in [(None, True), (1.6, False), (1.5, True)]:
        if d is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.set_param("d", d)
        res = sim.run(**ROWS, start="initial", **EXACT)
        onset = 1.5 if follows else 1.6
        expected.append(-4.0 * _after(np.asarray(res.time), onset) if follows else 0.0)
        np.testing.assert_allclose(
            np.asarray(res.sensitivities)[:, 1, 0], expected[-1], rtol=0, atol=1e-12
        )


_SWITCHED_RATE = """begin parameters
    1 k 0.1
    2 on 1
    3 kd {kd}
end parameters
begin species
    1 X() 1
end species
begin reactions
    1 1 0 kd
end reactions
begin groups
    1 Xobs 1
end groups
"""


@pytest.mark.parametrize(
    "kd", ["if(on>0.5,3*k,k)", "if(1>0,3*k,k)"], ids=["on_a_parameter", "local_function"]
)
def test_a_switch_on_parameters_in_a_derived_parameter_keeps_its_column(tmp_path, kd):
    """kd = 3k by a switch on parameters alone (the second is the form
    BioNetGen writes for a local function): X = exp(-3k·t), and the k column
    is dX/dk = -3t·exp(-3k·t), to the bit of the previous engine's. The held copy reads the
    switch through a branch slot, which must not leave kd pinned at its value,
    with no chain rule through k."""
    text = _SWITCHED_RATE.format(kd=kd)
    runs = {}
    for switches in ("live", "held"):
        model = _load(tmp_path, text, name=switches)
        sim = bngsim.Simulator(model, method="ode", switches=switches, sensitivity_params=["k"])
        runs[switches] = sim.run(**ROWS, **EXACT)
    held = runs["held"]
    t = np.asarray(held.time)
    np.testing.assert_allclose(
        np.asarray(held.sensitivities)[:, 0, 0],
        -3.0 * t * np.exp(-0.3 * t),
        rtol=1e-9,
        atol=1e-13,
    )
    assert np.array_equal(np.asarray(held.species), np.asarray(runs["live"].species))
    assert np.array_equal(np.asarray(held.sensitivities), np.asarray(runs["live"].sensitivities))


def test_a_derived_parameter_set_to_the_value_its_other_branch_gives_stays_set(tmp_path):
    """kd = if(on > 0.5, 3k, k) = 0.3, set to 0.1: an override, since its
    expression gives 0.3 (issue #188), though 0.1 is what the branch not taken
    gives. X = exp(-0.1·t), as on the previous engine, and the k column is 0."""
    text = _SWITCHED_RATE.format(kd="if(on>0.5,3*k,k)")
    runs = {}
    for switches in ("live", "held"):
        model = _load(tmp_path, text, name=switches)
        sim = bngsim.Simulator(model, method="ode", switches=switches, sensitivity_params=["k"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.set_param("kd", 0.1)
        runs[switches] = sim.run(**ROWS, **EXACT)
    held = runs["held"]
    t = np.asarray(held.time)
    np.testing.assert_allclose(
        np.asarray(held.species)[:, 0], np.exp(-0.1 * t), rtol=1e-10, atol=0
    )
    assert list(np.asarray(held.sensitivities)[:, 0, 0]) == [0.0] * len(t)
    assert np.array_equal(np.asarray(held.species), np.asarray(runs["live"].species))


def test_a_switch_on_a_parameter_set_since_reads_its_new_value(tmp_path):
    """on = on0 = 1, set to 0: an override (issue #188), and kd's switch on it
    takes kd = k: X = exp(-k·t) and dX/dk = -t·exp(-k·t). Written back to 1,
    on is derived again, and so is kd = 3k: dX/dk = -3t·exp(-3k·t). Each run
    gives the previous engine's columns: the slot is read again once the parameters are
    carried, or kd is pinned at the value carried over it and its column is
    0."""
    text = _SWITCHED_RATE.format(kd="if(on>0.5,3*k,k)").replace(
        "    2 on 1\n", "    2 on0 1\n    4 on on0\n"
    )
    runs = {}
    for switches in ("live", "held"):
        model = _load(tmp_path, text, name=switches)
        sim = bngsim.Simulator(model, method="ode", switches=switches, sensitivity_params=["k"])
        runs[switches] = []
        for on in (0.0, 1.0):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.set_param("on", on)
            runs[switches].append(sim.run(**ROWS, start="initial", **EXACT))
    t = np.asarray(runs["held"][0].time)
    for held, live, rate in zip(runs["held"], runs["live"], (0.1, 0.3), strict=True):
        np.testing.assert_allclose(
            np.asarray(held.sensitivities)[:, 0, 0],
            -(rate / 0.1) * t * np.exp(-rate * t),
            rtol=1e-9,
            atol=1e-13,
        )
        assert np.array_equal(np.asarray(held.sensitivities), np.asarray(live.sensitivities))


def test_a_column_not_finite_on_the_branch_just_set_is_refused_by_name(tmp_path):
    """k1·sqrt(p) at p = 0 is finite, and its p column's right-hand side is
    not: it is refused where the branch is set, naming the column and the
    switch, before the integrator is handed it."""
    model = _load(tmp_path, _net("if(time()>c,k1*sqrt(p),0)", params="    4 p 0\n"))
    with pytest.raises(SimulationError) as e:
        _columns(model, ("p",)).run(**ROWS)
    assert e.value.code == "solver.branch_not_finite"
    text = str(e.value)
    assert "The right-hand side of the sensitivity column for p is not finite at t = 1.5" in text
    assert "on the branches set there (switch 0, compare in function 'f', = 1)" in text
    assert "its row for Z() is inf" in text


def test_a_flip_whose_tau_does_not_fit_the_columns_is_refused(tmp_path, monkeypatch):
    """A plan whose flip names τ for a number of columns other than the run's
    is refused, not read past its end."""
    from bngsim._held_engine import HeldEngine

    plan = HeldEngine.plan

    def short(self, *args, **kwargs):
        out = plan(self, *args, **kwargs)
        for instant in out.instants:
            flips = instant.flips
            for flip in flips:
                flip.tau = [1.0]
            instant.flips = flips
        return out

    monkeypatch.setattr(HeldEngine, "plan", short)
    model = _load(tmp_path, _net("if(time()>c,k1,0)"))
    with pytest.raises(ValueError, match="has 1 tau entries for 2 columns"):
        _columns(model, ("c", "k1")).run(**ROWS)


def test_a_flip_whose_tau_is_not_finite_refuses_that_column(tmp_path, monkeypatch):
    """A crossing time with no derivative in a column (τ NaN in the plan) has
    no jump to give: that column is refused by code, naming it, and the
    others are not."""
    from bngsim._held_engine import HeldEngine

    plan = HeldEngine.plan

    def nan_for_c(self, *args, **kwargs):
        out = plan(self, *args, **kwargs)
        for instant in out.instants:
            flips = instant.flips
            for flip in flips:
                flip.tau = [float("nan"), *list(flip.tau)[1:]]
            instant.flips = flips
        return out

    monkeypatch.setattr(HeldEngine, "plan", nan_for_c)
    model = _load(tmp_path, _net("if(time()>c,k1,0)"))
    with pytest.raises(SensitivityRefusedForParametersError) as err:
        _columns(model, ("c", "k1")).run(**ROWS)
    assert err.value.code == "sens.refused_for_parameters"
    assert (
        "at t = 1.5 for the column of c: the time a switch crosses there has no derivative "
        "with respect to it. Crossing there: switch 0, compare in function 'f'. The other "
        "columns may be run without this one."
    ) in str(err.value)


def test_the_kink_refusal_is_asked_of_the_model_given(tmp_path):
    """#1332: 10*abs(q) at q = 0 has no derivative in q. The held copy reads
    the abs through a branch slot, so the model given is asked, and the
    column is refused as on the previous engine."""
    model = _load(tmp_path, _net("10*abs(q)+if(time()>c,k1,0)", params="    4 q 0\n"))
    with pytest.raises(SensitivityUnsupportedError, match="sits on a kink"):
        _columns(model, ("q",)).run(**ROWS)


def test_a_held_sensitivity_plan_reads_no_sympy(tmp_path, monkeypatch):
    """The plan, its τ included, and the loop read no SymPy: τ comes from the
    schedule's derivative trees, evaluated in ExprTk. (The kink check before
    a sensitivity run reads the model given's rate laws with SymPy, as on
    the previous engine.)"""
    import bngsim._simulator as simulator_module

    model = _load(tmp_path, _net("if(time()>c,k1,0)+k1*floor(time())"))
    sim = _columns(model, ("c", "k1"), ("X()",))
    core_run = simulator_module.HeldSimulator._core_run
    called: list[str] = []

    def profile(frame, event, arg):
        if event == "call" and "/sympy/" in frame.f_code.co_filename.replace("\\", "/"):
            called.append(frame.f_code.co_name)

    def watched(self, *args, **kwargs):
        sys.setprofile(profile)
        try:
            return core_run(self, *args, **kwargs)
        finally:
            sys.setprofile(None)

    monkeypatch.setattr(simulator_module.HeldSimulator, "_core_run", watched)
    res = sim.run(**ROWS, **EXACT)
    assert called == []
    t = np.asarray(res.time)
    np.testing.assert_allclose(
        np.asarray(res.sensitivities)[:, 1, 0], -2.0 * _after(t, 1.5), rtol=0, atol=1e-12
    )


def test_a_parameter_that_sets_an_initial_value_seeds_its_column_as_today(tmp_path):
    """X(0) = A0: the A0 column starts at dX/dA0 = 1 and decays with X,
    exp(-k2·t). Once save_concentrations() has made X = 5 the initial
    condition, after a reset, X(0) no longer follows A0, and a run from it starts the column
    at 0, as on the previous engine: the seed is read on the model given, where
    the baseline was saved."""
    text = _net("if(time()>c,k1,0)", params="    4 A0 2\n").replace("1 X() 1", "1 X() A0")
    runs = {}
    for switches in ("live", "held"):
        model = _load(tmp_path, text, name=switches)
        sim = bngsim.Simulator(model, method="ode", switches=switches, sensitivity_params=["A0"])
        first = sim.run(**ROWS, **EXACT)
        model.reset()
        model.set_concentration("X()", 5.0)
        model.save_concentrations()
        second = sim.run(**ROWS, start="initial", **EXACT)
        runs[switches] = (first, second)
    t = np.asarray(runs["held"][0].time)
    np.testing.assert_allclose(
        np.asarray(runs["held"][0].sensitivities)[:, 0, 0], np.exp(-0.25 * t), rtol=1e-10, atol=0
    )
    for live, held in zip(runs["live"], runs["held"], strict=False):
        np.testing.assert_allclose(held.species, live.species, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(held.sensitivities, live.sensitivities, rtol=1e-9, atol=1e-12)
    assert list(np.asarray(runs["held"][1].sensitivities)[:, 0, 0]) == [0.0] * len(t)


@pytest.mark.parametrize("moved", ["run", "set_concentration"])
def test_a_run_from_initial_seeds_the_initial_value_columns_wherever_the_model_stood(
    tmp_path, moved
):
    """X(0) = A0: a run with start="initial" starts the A0 column at 1 and it
    decays with X, exp(-k2·t), after a run has moved X on, or a
    set_concentration has moved it off its initial value, as on the previous
    engine. start="initial" resets the held copy, and the seed must be read
    where the copy stands."""
    text = _net("if(time()>c,k1,0)", params="    4 A0 2\n").replace("1 X() 1", "1 X() A0")
    runs = {}
    for switches in ("live", "held"):
        model = _load(tmp_path, text, name=switches)
        sim = bngsim.Simulator(model, method="ode", switches=switches, sensitivity_params=["A0"])
        if moved == "run":
            sim.run(t_span=(0.0, 0.5), n_points=3, **EXACT)
        else:
            model.set_concentration("X()", 5.0)
        runs[switches] = sim.run(**ROWS, start="initial", **EXACT)
    held = runs["held"]
    t = np.asarray(held.time)
    np.testing.assert_allclose(
        np.asarray(held.sensitivities)[:, 0, 0], np.exp(-0.25 * t), rtol=1e-10, atol=0
    )
    np.testing.assert_allclose(held.species, runs["live"].species, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(
        held.sensitivities, runs["live"].sensitivities, rtol=1e-9, atol=1e-12
    )


def test_a_baseline_saved_mid_trajectory_keeps_its_columns_as_today(tmp_path):
    """A run over (0, 2) with columns, its end saved as the baseline, a run on
    to 3, a reset, and a run with carry_sensitivities=True: the last starts
    from the columns saved at 2, as on the previous engine, so its columns are
    those of a run over (0, 4). A run from that baseline without carrying its
    columns is refused, as on the previous engine: the state is carried over."""
    runs = {}
    refused = {}
    for switches in ("live", "held"):
        model = _load(tmp_path, _net("if(time()>c,k1,0)"), name=switches)
        sim = bngsim.Simulator(
            model, method="ode", switches=switches, sensitivity_params=["c", "k1"]
        )
        sim.run(t_span=(0.0, 2.0), n_points=3, **EXACT)
        model.save_concentrations()
        sim.run(t_span=(2.0, 3.0), n_points=2, carry_sensitivities=True, **EXACT)
        model.reset()
        runs[switches] = sim.run(t_span=(2.0, 4.0), n_points=3, carry_sensitivities=True, **EXACT)
        with pytest.raises(SimulationError) as e:
            sim.run(t_span=(2.0, 4.0), n_points=3, start="initial", **EXACT)
        refused[switches] = str(e.value)
    S = np.asarray(runs["held"].sensitivities)[:, 1, :]
    np.testing.assert_allclose(S, [[-2.0, 0.5], [-2.0, 1.5], [-2.0, 2.5]], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        runs["held"].sensitivities, runs["live"].sensitivities, rtol=1e-9, atol=1e-12
    )
    assert "carried-over species state" in refused["held"]
    assert refused["held"] == refused["live"]


def test_a_baseline_saved_from_a_run_without_columns_is_refused_from_initial_as_today(tmp_path):
    """#1528: a state a run advanced without columns, saved as the baseline,
    has an unknown dx/dθ. A run with columns from it (start="initial", which
    resets the held copy to that baseline) is refused as on the previous engine,
    not started from a zero seed. The Simulator is built before the save, so
    the save reaches its held copy only as each run carries it in."""
    refused = {}
    for switches in ("live", "held"):
        model = _load(tmp_path, _net("if(time()>c,k1,0)"), name=switches)
        sim = bngsim.Simulator(
            model, method="ode", switches=switches, sensitivity_params=["c", "k1"]
        )
        bngsim.Simulator(model, method="ode", switches=switches).run(**ROWS, **EXACT)
        model.save_concentrations()
        with pytest.raises(SimulationError) as e:
            sim.run(**ROWS, start="initial", **EXACT)
        refused[switches] = str(e.value)
    assert "carried-over species state" in refused["held"]
    assert refused["held"] == refused["live"]


def test_a_species_set_off_its_initial_value_has_no_column_when_the_value_moves_onto_it(
    tmp_path,
):
    """#2120: X(0) = A0, X set to 3, then A0 set to 3. X keeps the value set,
    which A0 no longer reaches: dX/dA0 = 0 and X = 3·exp(-k2·t), as on the previous
    engine, though X now equals its initial value. The Simulator is built
    first, so the mark reaches its held copy only as the run carries it in."""
    text = _net("if(time()>c,k1,0)", params="    4 A0 2\n").replace("1 X() 1", "1 X() A0")
    runs = {}
    for switches in ("live", "held"):
        model = _load(tmp_path, text, name=switches)
        sim = bngsim.Simulator(model, method="ode", switches=switches, sensitivity_params=["A0"])
        model.set_concentration("X()", 3.0)
        model.set_param("A0", 3.0)
        runs[switches] = sim.run(**ROWS, **EXACT)
    held = runs["held"]
    t = np.asarray(held.time)
    np.testing.assert_allclose(
        np.asarray(held.species)[:, 0], 3.0 * np.exp(-0.25 * t), rtol=1e-10, atol=0
    )
    assert list(np.asarray(held.sensitivities)[:, 0, 0]) == [0.0] * len(t)
    np.testing.assert_allclose(held.sensitivities, runs["live"].sensitivities, rtol=0, atol=0)


def _yearly_window(deep: bool, op: str = "<") -> str:
    """Z is made at 1 while ``time() <= t_start() + duration()``, the end of a
    window SIR_v5 opens once a year, its start and its length each a
    piecewise of the time: five pieces each (four-deep), or two each. The start's
    conditions are written with ``op``, the length's with ``<``."""
    if deep:
        dur = "if(time()<t1,D1,if(time()<t2,D2,if(time()<t3,D3,if(time()<t4,D4,D4))))"
        start = (
            f"if(time(){op}t1,t0+dt1,if(time(){op}t2,t1+dt2,if(time(){op}t3,t2+dt3,"
            f"if(time(){op}t4,t3+dt4,dt4))))"
        )
    else:
        dur = "if(time()<t1,D1,D2)"
        start = f"if(time(){op}t1,t0+dt1,t1+dt2)"
    return f"""begin parameters
    1 t0 0
    2 t1 365
    3 t2 730
    4 t3 1096
    5 t4 1461
    6 dt1 118
    7 dt2 101
    8 dt3 132
    9 dt4 140
    10 D1 222.3
    11 D2 237.6
    12 D3 210.6
    13 D4 202.5
end parameters
begin functions
    1 duration() {dur}
    2 t_start() {start}
    3 w() if(time()<=(t_start()+duration()),1,0)
end functions
begin species
    1 Z() 0
end species
begin reactions
    1 0 1 w
end reactions
"""


@pytest.mark.parametrize("op", ["<", "<="])
def test_a_window_whose_bounds_split_past_the_cap_runs_via_time_root(tmp_path, op):
    """SIR_v5's yearly window, its start and its length each four-deep
    piecewise functions of the time. Where the two are on conditions of their
    own (``<=`` and ``<``), its end's residual has 25 branch combinations, past
    the schedule's cap of 16, so the schedule classifies it as ``root_on_t``
    (contract D11 (a)). With #2055 both plain and forward-sensitivity runs route
    it to the rootfinder and match the closed form (Z grows until 340.3, and
    again from 365; dZ/dD1 jumps from 0 to 1 at 340.3). On the same conditions
    they have the five combinations that can hold, and every crossing is
    scheduled (#2058), as it is with two-deep bounds."""
    deep = _load(tmp_path, _yearly_window(deep=True, op=op))
    assert bool(_held(deep)._held.schedule.root_on_t) == (op == "<=")
    res_deep = _held(deep).run(t_span=(0.0, 500.0), n_points=11, rtol=1e-10, atol=1e-12)
    t_deep = np.asarray(res_deep.time)
    exact_deep = np.minimum(t_deep, 340.3) + np.maximum(t_deep - 365.0, 0.0)
    np.testing.assert_allclose(np.asarray(res_deep.species)[:, 0], exact_deep, rtol=0, atol=1e-7)

    sens_deep = _held(deep, sensitivity_params=["D1"]).run(
        t_span=(0.0, 500.0), n_points=11, start="initial", rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(np.asarray(sens_deep.species)[:, 0], exact_deep, rtol=0, atol=1e-7)
    exact_dz_dd1 = np.where(t_deep > 340.3, 1.0, 0.0)
    np.testing.assert_allclose(
        np.asarray(sens_deep.sensitivities)[:, 0, 0], exact_dz_dd1, rtol=0, atol=1e-7
    )

    res = _held(_load(tmp_path, _yearly_window(deep=False, op=op), "two")).run(
        t_span=(0.0, 500.0), n_points=11, rtol=1e-10, atol=1e-12
    )
    t = np.asarray(res.time)
    exact = np.minimum(t, 340.3) + np.maximum(t - 365.0, 0.0)
    np.testing.assert_allclose(np.asarray(res.species)[:, 0], exact, rtol=0, atol=1e-9)
