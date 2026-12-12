---
summary: "For contributors: the held engine, Simulator(model, switches=\"held\"), which holds each time switch's branch between crossings and stops on each one; its plan, its run loop, the integrator interface under it, and what it refuses by name (#2052)."
---

# The held engine

`Simulator(model, switches="held")` runs a model on the held engine (#2052,
phase 3.5 of [#1781](https://github.com/lanl/bngsim/issues/1781)). The engine
runs the model's [held copy](held-branches.md), whose switches read a branch
vector `b`, on a run loop of its own. It holds each branch between the crossings
the [crossing schedule](crossing-schedule.md) places, stops on each crossing
exactly, flips the branch there and restarts the solver. The default,
`switches="live"`, is today's engine, which compares the live state at every
evaluation and finds crossings by root finding.

This first part takes plain ODE runs of models whose switches read the time and
the parameters. Sensitivities, switches on a clock or on the state, and events
come in later parts. What the engine does not take yet is refused by name, never
run on today's engine in its place.

```python
from pathlib import Path

import bngsim
import numpy as np

# Z is made at rate k1 = 2 after t = c = 1.5, and not before.
Path("model.net").write_text(
    """\
begin parameters
    1 c 1.5
    2 k1 2
end parameters
begin functions
    1 f() if(time()>c,k1,0)
end functions
begin species
    1 Z() 0
end species
begin reactions
    1 0 1 f
end reactions
begin groups
    1 Zobs 1
end groups
"""
)
model = bngsim.Model.from_net("model.net")
sim = bngsim.Simulator(model, method="ode", switches="held")
result = sim.run(t_span=(0.0, 3.0), n_points=13, rtol=1e-10, atol=1e-12)
exact = 2.0 * np.maximum(result.time - 1.5, 0.0)
print(np.max(np.abs(result.observables["Zobs"] - exact)) < 1e-12)  # True
```

The run stops on t = 1.5 and restarts there on the branch after it. BDF
integrates a constant exactly, so each row is the exact `2(t − 1.5)` to
rounding. The row at t = 1.5 itself reports the side after the crossing.

## What it takes and what it refuses

The held engine takes a model whose switches, in functions and derived
parameters, read the time and the parameters only. A model with no switch at
all runs on it as on today's engine, to the bit: the same rows and the same
solver counts.

Everything else is refused before the run, by name, with a `NotSupportedError`
whose code says why:

| code | what | where it will be taken |
|---|---|---|
| `held.clock_switch` | a switch on a counter clock | #2054 |
| `held.state_switch` | a switch on the state | #2055 |
| `held.time_root` | a time switch whose crossings the schedule cannot place ahead of the run (its `root_on_t` form: `zeno_time`, `quasi_time`) | #2055, which brings roots |
| `held.event` | a model with events, or a switch in an event | #2056 |
| `held.not_supported` | the rest: a method other than `ode`, sensitivities, `jacobian="jax"`, a model with no species, a switch in an algebraic equation or one that reads a delayed value, more crossings in the run than the schedule's budget of stops, `steady_state=True`, and the simulator's other calls (below) | |

A right-hand side that is not finite on the branches the run starts on, or on
the branches just set at a crossing the run goes on from, is refused with
`solver.branch_not_finite` (contract D8), naming the switches and the values
they hold. It is never handed to CVODES, whose account of it names neither. A
crossing on the run's last row sets that row's branches, and nothing is
integrated after it, so its flows are not checked: a model written only up to
the run's end (an SBML piecewise with no otherwise, as in BIOMD0000000527)
runs to that end. Its species there are today's. An output that reads the
switch reports the side after the end on that row (D1 (a)), which is NaN where
no piece holds, as the loader's warning about a piecewise with no otherwise
says; today's engine reports the side the condition gives at the end.

## The plan

Before each run, `bngsim._held_engine.HeldEngine.plan` works out the run's plan
(`bngsim._bngsim_core.HeldPlan`) from the schedule, over the run's
(t_start, t_end] and from its starting state:

- **branches**: the value of every slot on the run's first stretch, the side
  that holds just after the start (contract D1 (a));
- **instants**: each time a slot's value changes, with the values the slots take
  just after it (G7 step 2); the flips of one instant are one batch;
- **stops**: the smooth pulses' stops (#1286, #2007), where nothing flips but
  the solver must not step over a pulse narrower than its step. The run
  restarts at each, as today's engine does, so the fall after the peak is taken
  from a first step.

A slot's crossings split the run into stretches it is constant on. Its value on
a stretch is read off its probe (`bngsim._held`) inside the stretch, never on a
crossing nor on the run's end, and not at its middle either: a switch can differ
at a single time where the schedule places no crossing, and such times are
round. MODEL1708310001's `0 < r - floor(r)` is false at each whole r alone, so a
run over (0, 10] read at 10 or at 5 held it false throughout. The value is read
at two points, 0.382 and 0.618 of the way along the stretch (`_READ_AT`), and
two reads that differ mean the schedule missed a crossing there: the run is
refused with `held.not_supported`. Where two crossings are a double apart there is no middle
(contract D2 (a)), and the value is read from its neighbours: the run's first
stretch is read at the start; a crossing that only touches its surface keeps
the value; a switch with two sides takes the other one. A switch with more than
two values and no double between its crossings is refused.

A crossing on the run's last row is followed past the end, over a span as long
as the run's, so the row reads the side after it (D1 (a)). The span is halved
while a switch crosses past the schedule's budget there.

The plan reads no SymPy. The schedule is evaluated in ExprTk, and the probes
are the live model's own evaluations. `test_held_engine.py` runs held runs with
SymPy's every call counted, and there are none.

## The run loop

`held::run` (`src/held_engine.cpp`) runs the plan on an integrator. In the
contract's terms:

- **G1**: a branch holds between instants. The loop sets a slot only at an
  instant of its plan.
- **G2**: a crossing is a stop hit exactly. The integrator never steps past the
  next stop and returns on the double the plan gives.
- **G4**: at an instant whose flips the right-hand side reads, the run restarts
  exactly at (t\*, x(t\*)) on the new branches, and the restart takes a first
  step. A flip only the outputs read sets the slot with no restart.
- **G6, D1 (a)**: a row asked at t is reported at t. The instants at or before
  a row are applied before the row is recorded, so a row exactly on a crossing
  reports the side after it.
- **D2 (a)**: two instants a double apart are two instants. The second is
  applied where the run stands, with no step, so CVODES' `CV_TOO_CLOSE` never
  reaches the caller. A row within the solver's roundoff of the start or of a
  restart is owed the same way (#1646), unless the model moves over that gap by
  more than its tolerance, which today's engine refuses too.

The loop stops on every instant and pulse stop it reaches. The run's
`timeout=` covers the whole run, the plan included: the plan reads the clock as
it is worked out, and the loop at each row and each stop. It never hands a run
to today's engine, and today's `CvodeSimulator::run()` has no mode for it: both
engines call the same setup, row and teardown helpers, which were moved out of
the warm run for this.

## The integrator interface

The loop reaches the solver through `bngsim::Integrator` (`src/integrator.hpp`)
and nothing else, so that CVODES and IDAS can both sit under it. Today
`CvodesIntegrator`, in `src/cvode_simulator.cpp`, puts CVODES there.

| call | what it does |
|---|---|
| `size()` | the number of state variables |
| `time()`, `state()` | where the integrator stands: the last time `advance` reached or `restart` put it at, and the state there |
| `advance(tout, stop)` | steps toward `tout`, never past `stop`, and returns with `time()` at `min(tout, stop)` exactly (G2); CVODES does this with `CVodeSetStopTime` |
| `restart(t, x)` | restarts at (t, x), dropping the history, so the next step is a first step (G4); CVODES does this with `CVodeReInit` |
| `too_close(t)` | whether `t` is within the solver's roundoff of where it last restarted, with no step since, so it cannot step there (D2 (a)); CVODES' band is `near_output`, the one today's warm run reads (#1501) |
| `flows(t, x, f)` | the right-hand side on the branches the model holds now |
| `parameters_changed()` | a branch slot was set: the integrator reads the parameters again |

The tolerances, step limits, linear solver and Jacobian are the integrator's
own. They are given when it is built and fixed for the run; the loop sets none
of them. The integrator keeps its counts across restarts, and whoever built it
records them in the result.

What later parts add to the interface:

- **Columns** (#2052's second part). The forward-sensitivity columns restart
  with the state, and jump at each instant by the jump of #2049
  (`crossing::batch_jump`). `restart` takes the columns with the state, and
  `flows` gains their right-hand side.
- **Roots** (#2055). A switch on the state needs a root function over the state:
  `advance` returns at a root as it returns at a stop, and says which root.
  Clock switches (#2054) are stops the schedule places, as time switches are.
- **Events** (#2056). An event's assignment is an instant whose flips are the
  state's own values. It restarts as a flip does, and may move the schedule
  (`event_moves`).
- **IDAS** (#2032, #2033). An integrator over the residual form, with its
  algebraic variables made consistent at each `restart`.

## The simulator

`Simulator(model, switches="held")` returns a `HeldSimulator`. Its `model` is
the model given, not the held copy. Before each run, what was set on the model
given since the last run is carried into the held copy: its parameters, its
state, its clock and its flags. After the run, raised or returned, the run's
end is left on the model given, so a second run continues the first as it does
on today's engine.

A held run's record names its engine (`record["run"]["switches"]`), so
`Result.rerun()` and `Result.check()` make it again on the held engine.

A value set on a derived parameter overrides it (#188), on the held copy as on
the model given, so it stays put when what it was derived from moves. Writing
the expression's value back derives it again.

The simulator's other calls are refused with `held.not_supported` for now:
`auto_atol`, `run_batch`, `run_replicates`, `parameter_scan`, `bifurcate`,
`compute_all_sensitivities`, `steady_state`, `steady_state_batch`,
`steady_states`, `add_stop_condition`, `run_until`, `intervene`,
`save_concentrations`, `restore_concentrations`, `snapshot`, `restore`,
`get_state`, `set_state` and `set_time`.

## Numbers

The engine adds no number of its own to the [tolerance table](tolerance-table.md).
Its roundoff band is `near_output`, which reads `kSwitchInstantUlps` and
`kPlainInstantFloor`, as today's warm run does. `_held_engine._NAMED` is how many
of the run's starting branches a refusal names, and `_CHECK_EVERY` how many
pieces of a slot's run the plan works out between two looks at the clock: a
message's length and a clock's cadence, not decisions about a result.
`_READ_AT` is where in a stretch the plan reads a slot: fractions no switch
singles out, not a tolerance.

## Checks

`python/tests/test_held_engine.py` holds each guarantee above on small models
whose exact solution is known, and holds the no-switch identity on each code
path (interpreted and generated, a continued run included).
`parity_checks/held_engine/corpus.py` runs every model of the corpora on both
engines ([its README](https://github.com/lanl/bngsim/tree/main/parity_checks/held_engine)
has the results). The discontinuity suite's draws judge the held engine on the
time-switch cases against today's.
