"""The held engine: ``Simulator(model, switches="held")`` (issue #2052).

Phase 3.5 of #1781. The held engine runs the held copy of a model (#2051) on a
run loop of its own (``src/held_engine.cpp``), stopping on each instant the
crossing schedule (#2050) places and setting the branch slots there. What is
checked here, by the contract's numbers
(``docs/development/integrator-contract.md``):

* a model with no switch runs as today's engine runs it, to the bit;
* G2, G4: a time switch is a stop hit exactly, and the run restarts there on
  the branch after it, so a law that is constant between its switches is
  integrated exactly;
* G6, D1 (a): a row asked at t is reported at t, and a row exactly on a
  crossing reports the side after it, the run's last row included;
* D2 (a): two instants a double apart are two instants, with no error from
  the solver, and a row within the solver's roundoff of the start or of a
  restart is owed (#1646);
* the comment from PR #2302 on #2052: a right-hand side that is not finite on
  the branches just set is refused by name;
* what the engine does not take yet is refused by name, each with its code:
  clock switches (#2054), state switches (#2055), events (#2056);
* a run reads no SymPy;
* what is set on the model given reaches the held run, and the run's end is
  left on the model given.
"""

from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import bngsim
import numpy as np
import pytest
from bngsim import NotSupportedError, SimulationError, SimulationTimeout, UsageError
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
    assert type(bngsim.Simulator(model, method="ode")) is bngsim.Simulator
    assert type(bngsim.Simulator(model, method="ode", switches="live")) is bngsim.Simulator
    held = _held(model)
    assert isinstance(held, HeldSimulator)
    assert held.model is model
    with pytest.raises(UsageError) as e:
        bngsim.Simulator(model, method="ode", switches="frozen")
    assert e.value.code == "usage.invalid_argument"


# ── No switch: today's engine, to the bit ───────────────────────────────────


@pytest.mark.parametrize("codegen", [False, True], ids=["interpreted", "codegen"])
@pytest.mark.parametrize("law", ["k1*Xobs", "k1"], ids=["function", "constant"])
def test_a_model_with_no_switch_runs_as_today_to_the_bit(tmp_path, codegen, law):
    """The held engine's loop with no instant and no stop is today's warm
    run, step for step: every row, every output and the solver's counts."""
    runs = []
    for switches in ("live", "held"):
        model = _load(tmp_path, _net(law), name=switches)
        sim = bngsim.Simulator(model, method="ode", codegen=codegen, switches=switches)
        first = sim.run(t_span=(0.0, 3.0), n_points=31)
        # A run that continues the last, from where it left the model.
        second = sim.run(t_span=(3.0, 5.0), sample_times=[3.0, 3.25, 4.0, 5.0])
        runs.append((first, second))
    for live, held in zip(runs[0], runs[1], strict=True):
        assert _same(live.time, held.time)
        assert _same(live.species, held.species)
        assert _same(live.observables[:], held.observables[:])
        assert _same(live.expressions[:], held.expressions[:])
        assert live.solver_stats == held.solver_stats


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
    """An SBML piecewise on the time, whose loader marks a trigger for today's
    engine to find by a root: the held engine stops on it instead."""
    text = "model m\n Z = 0; c = 1.5; k1 = 2\n J1: -> Z; piecewise(k1, time > c, 0)\nend"
    model = bngsim.Model.from_antimony_string(text)
    res = _held(model).run(t_span=(0.0, 3.0), n_points=7, **TIGHT)
    z = np.asarray(res.species)[:, 0]
    np.testing.assert_allclose(z, [0, 0, 0, 0, 1, 2, 3], rtol=0, atol=1e-13)


def test_a_narrow_pulse_is_stopped_on(tmp_path):
    """A Gaussian pulse narrower than a step the solver would take from 0 to
    50 is stopped on at its centre, as today's engine stops on it (#1286):
    Y takes the pulse's whole area."""
    text = _net(
        "0.5*kx/((w/4)*sqrt(_pi))*exp(-((time()-c25)/(w/4))^2)",
        params="    4 kx 1\n    5 w 0.003\n    6 c25 25\n",
    )
    model = _load(tmp_path, text)
    res = _held(model).run(t_span=(0.0, 50.0), n_points=3, **TIGHT)
    assert np.asarray(res.species)[-1, 1] == pytest.approx(0.5, rel=1e-8)


def test_a_pulse_stop_restarts_the_run_as_today(tmp_path):
    """A smooth pulse's stop restarts the run, as today's engine restarts it
    (#1286): the fall after the peak is taken from a first step, not from the
    step that reached the peak. With no switch beside the pulse, the held run
    takes today's steps; carried on from the peak instead, it took 19 fewer."""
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
    np.testing.assert_allclose(held.species, live.species, rtol=1e-12, atol=1e-13)


def test_a_pulse_stop_on_an_instant_still_restarts_the_run(tmp_path):
    """A pulse's stop and an instant on one double are one stop, and it
    restarts the run as the pulse's stop alone does, even when the instant's
    flips are read only by an output (g, which no reaction reads): the held run
    takes today's steps."""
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
    np.testing.assert_allclose(held.species, live.species, rtol=1e-12, atol=1e-13)
    assert list(np.asarray(held.expressions["g"])[25:27]) == [0.0, 1.0]


# ── Rows on and near instants ───────────────────────────────────────────────


def test_a_row_on_a_crossing_reports_the_side_after_it(tmp_path):
    """D1 (a): the row at t = c reads f on the branch after c, and so does
    the run's last row when it ends on a crossing."""
    model = _load(tmp_path, _net("if(time()>c,k1,0)"))
    sim = _held(model)
    res = sim.run(t_span=(0.0, 3.0), sample_times=[0.0, 1.0, 1.5, 2.0, 3.0], **TIGHT)
    assert list(np.asarray(res.expressions["f"])) == [0.0, 0.0, 2.0, 2.0, 2.0]
    model.reset()
    res = sim.run(t_span=(0.0, 1.5), sample_times=[0.0, 1.5], **TIGHT)
    assert list(np.asarray(res.expressions["f"])) == [0.0, 2.0]


def test_two_instants_a_double_apart_are_two_instants(tmp_path):
    """D2 (a): switches at c and the next double after it, with a row on
    each. The second is applied with no step, and the row on each reports the
    side after it."""
    c2 = math.nextafter(1.5, 3.0)
    model = _load(
        tmp_path, _net("if(time()>c,k1,0)+if(time()>c2,k1,0)", params=f"    4 c2 {c2!r}\n")
    )
    times = [0.0, 1.0, 1.5, c2, 2.0, 3.0]
    res = _held(model).run(t_span=(0.0, 3.0), sample_times=times, **TIGHT)
    assert list(np.asarray(res.time)) == times
    assert list(np.asarray(res.expressions["f"])) == [0.0, 0.0, 2.0, 4.0, 4.0, 4.0]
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
    """The comment from PR #2302 on #2052: log(time() − c) is −inf on the
    branch set at c. The run is refused there, naming the switch, and never
    handed to the integrator."""
    model = _load(tmp_path, _net("if(time()>c,log(time()-c),0)"))
    with pytest.raises(SimulationError) as e:
        _held(model).run(t_span=(0.0, 3.0), n_points=4)
    assert e.value.code == "solver.branch_not_finite"
    text = str(e.value)
    assert "at t = 1.5 on the branches set there" in text
    assert "switch 0, compare in function 'f', = 1" in text
    assert "d[Z()]/dt = -inf" in text


def test_a_model_written_only_up_to_the_run_end_runs_to_it():
    """BIOMD0000000527: an SBML piecewise with no otherwise is NaN past its
    last piece. A run that ends where the pieces end integrates nothing on the
    side after it, so the flows there are not checked: the run reaches its end,
    as on today's engine. A run that goes past it is refused by name."""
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
    laws = [f"if(time()>=c{i},log(time()),0)" for i in range(9)]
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
        "model m\n X = 1\n J1: X -> ; X\n E1: at (time > 1): X = 1\nend"
    )


_REFUSED = {
    "clock": (
        lambda p: _load(p, _net("if(Tobs>c,k1,0)", reactions="    3 0 3 k1\n")),
        "held.clock_switch",
        "a switch on a counter clock",
    ),
    "state": (
        lambda p: _load(p, _net("if(Xobs>0.5,k1,0)")),
        "held.state_switch",
        "a switch on the state",
    ),
    "time_root": (
        lambda p: _load(p, _net("if(sin(time())+sin(1.4142135623730951*time())>0.8,k1,0)")),
        "held.time_root",
        "a root would have to find them",
    ),
    "event": (lambda p: _event_model(), "held.event", "a model with events"),
}


@pytest.mark.parametrize("kind", sorted(_REFUSED))
def test_what_the_engine_does_not_take_is_refused_by_name(tmp_path, kind):
    make, code, what = _REFUSED[kind]
    with pytest.raises(NotSupportedError) as e:
        _held(make(tmp_path))
    assert e.value.code == code
    assert what in str(e.value)
    assert "Leave switches out" in str(e.value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "ssa"},
        {"sensitivity_params": ["k1"]},
        {"jacobian": "jax"},
    ],
    ids=["ssa", "sensitivities", "jax"],
)
def test_a_simulator_the_engine_does_not_take_is_refused(tmp_path, kwargs):
    model = _load(tmp_path, _net("if(time()>c,k1,0)"))
    kwargs = {"method": "ode", **kwargs}
    with pytest.raises(NotSupportedError) as e:
        bngsim.Simulator(model, switches="held", **kwargs)
    assert e.value.code == "held.not_supported"


def test_a_model_with_no_species_is_refused(tmp_path):
    """A model whose outputs are its rules alone is not run on the held
    engine yet, and is refused by name before the run."""
    model = bngsim.Model.from_antimony_string(
        "model m\n p = 1; q := piecewise(2, time > 1, 1)*p\nend"
    )
    with pytest.raises(NotSupportedError) as e:
        _held(model)
    assert e.value.code == "held.not_supported"


@pytest.mark.parametrize(
    "call",
    [
        lambda s: s.steady_state(),
        lambda s: s.run_batch([{"k1": 1.0}], t_span=(0, 1), n_points=2),
        lambda s: s.run_replicates(2, t_span=(0, 1), n_points=2),
        lambda s: s.parameter_scan("k1", [1.0, 2.0], t_span=(0, 1), n_points=2),
        lambda s: s.save_concentrations(),
        lambda s: s.set_time(1.0),
        lambda s: s.run(t_span=(0, 1), n_points=2, steady_state=True),
    ],
    ids=[
        "steady_state",
        "run_batch",
        "run_replicates",
        "parameter_scan",
        "save_concentrations",
        "set_time",
        "run_to_steady_state",
    ],
)
def test_a_call_the_engine_does_not_take_is_refused(tmp_path, call):
    sim = _held(_load(tmp_path, _net("if(time()>c,k1,0)")))
    with pytest.raises(NotSupportedError) as e:
        call(sim)
    assert e.value.code == "held.not_supported"


def test_a_value_set_on_a_derived_parameter_reaches_the_held_run(tmp_path):
    """kd = 2*k1 given the value 7 on the model given is no longer derived
    there (issue #188). The held run holds it at 7 as today's engine does:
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
        # Today's engine steps over c, to its tolerance.
        np.testing.assert_allclose(live, held, rtol=0, atol=1e-9)


def test_the_timeout_covers_the_plan(tmp_path):
    """timeout= is the whole run's: a switch that flips 100,000 times takes
    the plan over a second to work out, and the run is stopped there as today's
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
    make a held run again on the held engine, never on today's, which steps
    over the crossing and leaves Z(1.5) at 1.6e-11 where it is 0."""
    model = _load(tmp_path, _net("if(time()>c,k1,0)"))
    first = _held(model).run(t_span=(0.0, 3.0), n_points=7, **TIGHT)
    assert first.record["run"]["switches"] == "held"
    live = bngsim.Simulator(_load(tmp_path, _net("k1"), name="live"), method="ode")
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
