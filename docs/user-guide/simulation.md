---
summary: "Parameter sweeps with run_batch, parameter scans from a saved state, bifurcate for continuation, runs in steps, saved states, and stop conditions."
---

# Running simulations

This page covers the calls beyond a single `run()`: sweeps, scans, runs in
steps, saved states and stop conditions.

The examples share one model, a radioligand competition assay: a labeled
(hot) and an unlabeled (cold) form of a ligand `L` bind the same receptor `R`.
Amounts are molecules per cell, and the doses are molar concentrations in the
medium, converted with `NA` and the medium's volume per cell, `Vecf`:

```python
from pathlib import Path

import numpy as np

import bngsim

Path("model.net").write_text(
    """\
begin parameters
    1 NA        6.022e23      # molecules per mole
    2 Vecf      1e-9          # medium volume per cell, L
    3 kf        1e7           # binding, /M/s
    4 kr        1e-3          # unbinding, /s
    5 R0        5e4           # receptors per cell
    6 hot_conc  1e-9          # hot ligand, M
    7 cold_conc 0             # cold ligand, M
    8 kon       kf/(NA*Vecf)  # binding, per molecule per second
end parameters
begin species
    1 L(r,label~hot)           hot_conc*NA*Vecf
    2 L(r,label~cold)          cold_conc*NA*Vecf
    3 R(l)                     R0
    4 L(r!1,label~hot).R(l!1)  0
    5 L(r!1,label~cold).R(l!1) 0
end species
begin reactions
    1 1,3 4 kon
    2 4 1,3 kr
    3 2,3 5 kon
    4 5 2,3 kr
end reactions
begin groups
    1 Bound_hot  4
    2 Bound_cold 5
    3 R_free     3
end groups
""",
    encoding="utf-8",
)
model = bngsim.Model.load("model.net")
sim = bngsim.Simulator(model, method="ode")
```

## Batch parameter sweeps

`run_batch` runs one point per parameter set, in parallel threads:

```python
param_sets = [{"kf": v} for v in np.linspace(1e6, 1e8, 100)]
results = sim.run_batch(
    t_span=(0, 100),
    n_points=101,
    params=param_sets,
    num_processors=4,       # parallel threads
)
# results is a list of 100 Result objects

# Or one Result with 3D arrays
batch = sim.run_batch(
    t_span=(0, 100), n_points=101,
    params=param_sets, squeeze=True,
)
print(batch.species.shape)  # (100, 101, 5): points, time points, species
```

Watch out:

- `run_batch` clones the model and starts every point from the model's initial
  conditions. That is right for a dose-response from a fresh start. If the
  model is not at its initial conditions (after a `set_concentration`, or a
  run), it warns that the points do not start where the model is.
- `run_replicates` starts every replicate where the model is, as `run` does.

## Parameter scans from a saved state

Use `parameter_scan` when every point should start from a state you prepared:
equilibrate, intervene (a wash or a bolus), then scan. Like BNG2.pl's
`reset_conc`, each point resets to the state at the call, or to a named saved
state:

```python
# Phase 1: pre-incubate, wash, and save the state.
sim.run_until(t=7200)                    # load receptors
sim.model.set_concentration("L(r,label~hot)", 0.0)   # wash out free hot ligand
sim.save_concentrations("start_competition")

# Phase 2: a dose-response that starts each point from the saved state.
NA, Vecf = model.get_param("NA"), model.get_param("Vecf")
results = sim.parameter_scan(
    "cold_conc",
    par_scan_vals=[2.3e-10, 6.6e-9, 3.9e-8, 4.9e-7],
    t_span=(0, 1200), n_points=13,
    reset_conc=True,                     # BNG reset_conc=>1
    reset_to="start_competition",        # start each point from this state
    # Set a dose that follows the scanned value:
    on_point=lambda model, v: model.set_concentration(
        "L(r,label~cold)", v * NA * Vecf
    ),
)
# The hook does the dosing. A scan from a saved state cannot move a species
# through the parameter that sets its starting amount, and warns if you try.
# For a dose scan from the initial conditions, call model.reset() first.
# Each Result has custom_attrs["scan_value"].

# bifurcate() is the continuation scan (reset_conc=>0): each point starts
# from the previous point's end state. Sweep up, then down, to trace
# hysteresis: on the bundled Schlogl model, bistable for k3 in about 870-1130,
# the two sweeps sit on different branches there.
switch = bngsim.Simulator(bngsim.examples.load("schlogl"))
up = switch.bifurcate("k3", par_min=700, par_max=1300, n_scan_pts=50,
                      t_span=(0, 500), n_points=2)
down = switch.bifurcate("k3", par_min=1300, par_max=700, n_scan_pts=50,
                        t_span=(0, 500), n_points=2)
```

## Running in steps

```python
# Start over: the model at its initial conditions, a new Simulator at t = 0.
# (A run_until target must lie past the Simulator's clock.)
model.reset()
sim = bngsim.Simulator(model, method="ode")

# Run to a time, inspect or change the model, continue
sim.run_until(t=50)

# Knock out a reaction mid-run
sim.intervene({"kf": 0.0})

# Continue from the current state
result = sim.run_until(t=100)

# Save and restore snapshots
snap = sim.snapshot()
sim.run_until(t=200)
sim.restore(snap)  # back to t=100, where the snapshot was taken
```

Each step continues the species, the clock and the events. An event whose
trigger is still true at a step boundary does not fire again there. A delayed
event pending across a boundary fires in the next step. A change between steps
that makes a trigger true fires it at the start of the next step.

`snapshot()` and `restore()` save and rewind the events with the state.
`set_state(x, time=t)` and `set_time(t)` also rewind the events, if `t` is
where one of the last 64 steps ended. Rolling back further warns and starts the
events afresh; take a `snapshot()` there instead. A run from any other start
time, or after `model.reset()`, starts each trigger from its `initialValue`.

A `run_until` step runs from the Simulator's own clock. If that clock is behind
the time of the model's state, as for a second `Simulator`'s first step after
another one's run, the step warns with `bngsim.LiveStartWarning`. Call
`set_time(t)` to put the clock at the state's time first.

### Rolling a step back

`restore` rebuilds the solver. That is fine for an occasional checkpoint, but
slow inside a loop. A predictor-corrector coupling loop redoes every step:
advance, correct the coupling input, then advance the same interval again.
`set_state(state, time=t)` moves the state and the clock together and keeps the
ODE solver warm:

```python
dt = 10.0                                # the coupling step
idx = model.species_names.index("R(l)")  # the species the coupling sets
coupling_value = 4.0e3                   # its corrected value

saved, t0 = sim.get_state().copy(), sim.current_time
sim.run_until(t0 + dt)                   # predictor
corrected = saved.copy()
corrected[idx] = coupling_value          # e.g. from the other half of the split
sim.set_state(corrected, time=t0)        # back to t0, with the correction
sim.run_until(t0 + dt)                   # corrector, over the same interval
```

Set the clock too whenever the model reads time: a time-indexed table function,
or `time()` in a rate law or function. Rolling back the state alone leaves
`current_time` a step ahead, and the redone step sees its inputs at the wrong
times. `sim.set_time(t)` sets the clock alone. Both calls check their input
first: a non-finite time raises `ValueError`, and a refused call changes
neither the state nor the clock.

`ReactionKernel.set_state(state, time=t)` does the same for a kernel.

A `run_until` step keeps the ODE solver's linear-solver state from the step
before (see [Linear solver](solvers.md#linear-solver)). A `run()` sets the
solver up afresh. Its species still start where the last run left them, unless
it passes `start="initial"`.

## Setting and saving species

```python
# Save the current concentrations as the new initial state
model.save_concentrations()

# Change one species (a bolus, say)
model.set_concentration("L(r,label~hot)", 500.0)

# Read one
print(model.get_concentration("L(r,label~hot)"))  # 500.0

# reset() goes back to the state save_concentrations() saved
model.reset()

# Named states, as BNG's saveConcentrations("name"): save two, restore either
model.save_concentrations("t=0")
# ... run, change the model ...
model.save_concentrations("start_competition")
model.restore_concentrations("t=0")
model.restore_concentrations("start_competition")
```

## Stop conditions

```python
# The model is where the steps above left it: binding knocked out (kf = 0),
# so the hot ligand comes off the receptor.

# An expression: stop when an observable drops below a threshold
sim.add_stop_condition("Bound_hot < 10000", label="low_hot")

# A callable: any Python logic (column 3 is the hot ligand-receptor complex)
sim.add_stop_condition(
    lambda r: r.species[-1, 3] < 5000.0,
    label="very_low_hot",
)

try:
    result = sim.run(t_span=(0, 1000), n_points=1001)
except bngsim.StopConditionMet as e:
    print(f"Stopped at t={e.result.time[-1]}: {e.condition}")
    e.condition         # 'low_hot', the label of the condition met first
    partial = e.result  # the result cut at the stop
```

A condition is met at the first sample where it is true. An ODE, SSA or PSA
run asks an expression condition at each sample as it goes and ends at the
first one it holds at, so a long interval met early costs only the run to the
stop, and a model that would fail later stops before it fails. An ODE run also
finds where a comparison (`lhs < rhs`, `<=`, `>`, `>=`) or a number starts to
hold between two samples, and ends at that time: here `e.result.time[-1]` is
where `Bound_hot` falls through 10000, not the sample after it. A strict
comparison that sits on its threshold at the start and leaves it at once
(`Ctot > 0` with C made from 0) ends the run just after the start, within the
solver's root tolerance of it. An expression of another form, such as two
comparisons joined by `and`, is asked at the samples alone.

An ODE run also asks at the time of each event, dose and switch, of the state
after it. A dose at 2.5 that makes the condition hold ends the run at 2.5.

`e.result` ends at the stop, the model is left at its state, and
`sim.current_time` is its time, so a following `run_until` continues from the
stop.

A comparison that only rounding decides, such as a conserved total compared
with its own value or a decaying species compared with 0, is met wherever
rounding puts it past the value. An ODE run asks it between samples too, so
where it is met depends on the solver's steps as well as on the samples.
Compare with a margin (`Tot < 10 - 1e-6`) instead.

A callable is called with the result after the run, and is met at its last
sample. A run with one goes to the end of the interval and leaves the model
there, unless an expression condition ends it first; the callable is then
asked of the result up to that stop. These are also asked only after the run,
which goes to the end: a condition that reads a species whose reported value
is set after the run (an assignment rule's target, or a species in a
compartment whose size changes), and any condition on a network-free run.
Where several conditions hold at the same sample, the one added first names the
stop; one added later that holds earlier ends the run first.

To continue from where a step started instead, take a snapshot first:

```python
snap = sim.snapshot()
try:
    sim.run_until(t=2000)
except bngsim.StopConditionMet as e:
    e.condition         # 'low_hot'
    sim.restore(snap)   # back to where the step started
```

### What an expression can read

An expression reads observables by name, species by name with `(` and `)`
written as `_` (`A()` is `A__`), and the time as `t` or `time`. Nothing else,
not even Python builtins. A network-free run has no species; it reads the
observables its XML declares. A number is met where it is > 0.

`add_stop_condition` raises `ValueError` for a name it cannot read (a
misspelled observable, a parameter, a model function, `abs`), for `^` (Python's
bitwise XOR; write `**` for a power), and for a tuple.

During a run:

- An expression that raises at a sample raises `ValueError` from the run.
- Arithmetic numpy warns about (0/0, division by zero, overflow) takes numpy's
  value: a NaN is not met, and `+inf` is met where the condition reads `> 0`.
  Each run issues one `RuntimeWarning` naming the condition and the error.
  Your `np.errstate` settings are kept, so an error set to raise makes the
  expression raise.
- On Python 3.13 and later, any other warning raised inside a condition (such
  as numpy's `ComplexWarning`) cannot be shown from there, so the run raises a
  `ValueError` that says so.

A callable is met where it returns a true value. An exception it raises
propagates.

### Stop conditions in batch calls

`run_batch`, `run_replicates`, `parameter_scan` and `bifurcate` check every
row and raise nothing when a condition is met. A row that meets one comes back
cut there, next to the rows that ran to the end. `Result.stop_condition` names
the condition it met, or is `None`. Each row ends as a `run` does, at the first
sample any condition holds at, named by the first one added that holds there. An expression that raises at a
sample still raises `ValueError` from these calls.

`squeeze=True` is refused while a condition is registered, since a cut row is
shorter than the rest. `Result.squeeze(rows)` stacks the list when no row was
cut.

```python
# Each row starts from the state reset() returns to, the one save_concentrations()
# set above, with hot ligand bound. Binding is still knocked out (kf = 0), so the
# complex only comes apart: fast at kr = 0.1, hardly at all at kr = 1e-4.
model.reset()
rows = sim.run_batch(params=[{"kr": 0.1}, {"kr": 1e-4}], t_span=(0, 100))
[r.stop_condition for r in rows]   # ['low_hot', None]
```

### A cap on a stochastic run's firings

`run(max_sim_steps=N)` ends an SSA or PSA run once it has fired N reactions,
counted from the start of the run, as BNG2.pl's `simulate({max_sim_steps=>N})`
does (`run_network -M`). In PSA a firing is a scaled firing. The run returns
its result without raising, and `Result.ended_by` reads `"max_sim_steps"`. The
rows at the grid's times before the last firing are followed by one last row at
that firing's time, and the model is left at that row's state and time. With
the same seed, the rows at the grid's times are those of the run without the
cap. A run that ends before it has fired N times is unchanged, and its
`ended_by` is `None`. Where the last firing's time is a grid time, as it can be
far from time 0, where firing times round onto the grid, the last two rows
share that time: the grid row before the firing and the row after it.
`Result.rerun(max_sim_steps=M)` reruns with another cap, and
`max_sim_steps=None` with none.

`None`, the default, sets no cap. A cap must be a whole number of 1 or more:
`run_network` reads 0 as "fire nothing" and floors a fraction, and BNGsim takes
neither reading. An event or a rate rule is not a firing. The cap is refused
while a stop condition is registered, and `run_batch`, `run_replicates` and
`parameter_scan` do not take it yet.

### A condition a stochastic run ends at

`run(stop_if="A_tot >= 100")` ends an SSA or PSA run where a condition holds,
as BNG2.pl's `simulate({stop_if=>"A_tot >= 100"})` does (`run_network
--stop_cond`). The condition is a BNGL expression, written as a function's
body is, over the model's observables, parameters, functions and `time()`. It
holds where its value is not zero.

The condition is asked once before the first firing and then after each
firing (in PSA, each scaled firing), once the events that firing triggers at
its time have run. Where it holds, the run returns its result without raising
and `Result.ended_by` reads `"stop_if"`. A condition that holds before the
first firing ends the run at its start: the result is its first row. One that
holds after a firing ends the run there: the rows at the grid's times before
the firing are followed by one last row at the firing's time, and the model is
left at that row's state and time. With the same seed, the rows before the end
are those of the run without the condition.

Between firings the condition is not asked. One that becomes true while
nothing fires, because the clock passed a time or an event or a rate rule
changed a value, ends the run at the next firing, and not at all if nothing
fires again, as in `run_network`.

`None`, the default, sets no condition. With `max_sim_steps` too, the run ends
at whichever comes first. `stop_if` is refused while a stop condition is
registered (`add_stop_condition`, which is asked at the rows of the grid and
raises `StopConditionMet`), and on a model with a concentration species in a
compartment whose size moves during the run, where the condition would read
the species' stored count. `run_batch`, `run_replicates` and
`parameter_scan` do not take it yet. `Result.rerun(stop_if=...)` reruns with
another condition, and `stop_if=None` with none.

### Rows at a stochastic run's firings

`run(output_step_interval=N)` has an SSA or PSA run write a row every N
firings, counted from the start of the run, as BNG2.pl's
`simulate({output_step_interval=>N})` does (`run_network -I`). In PSA a firing
is a scaled firing. Each such row is at its firing's time and holds the state
after it, and they lie between the rows at the grid's times, in time order.
`Result.ssa_diagnostics["n_output_step_rows"]` counts them, and
`np.isin(result.time, grid)` picks out the rows at the times of `grid`.

With the same seed, the rows at the grid's times are those of the run without
the argument. The number of rows is not known before the run, so every array
of the result has `result.n_times` rows and not `n_points`; each row costs 8
bytes a column, and a small N on a long run is a large result. `timeout` and
`max_sim_steps` bound it. An event or a rate rule is not a firing. Far from
time 0, where firing times round onto the grid, a firing's row can share its
time with a grid row.

`None`, the default, writes the grid's rows alone. N must be a whole number of
1 or more: `run_network` floors a fraction, and BNGsim does not. With
`max_sim_steps` or `stop_if`, the firing the run ends at has its one last row.
With `sample_times` inside a `t_span`, the firings are counted from the span's
start and all their rows are in the result, before the first sample time and
after the last too, as in BNG2.pl.
The argument is refused while a stop condition is registered
(`add_stop_condition`, which is asked at the rows of the grid), and
`run_batch`, `run_replicates` and `parameter_scan` do not take it yet.
`Result.rerun(output_step_interval=M)` reruns with another interval, and
`output_step_interval=None` with none.
