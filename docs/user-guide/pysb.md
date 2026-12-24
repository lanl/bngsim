---
summary: "Running a PySB model on BNGsim with BngsimSimulator: ODE, exact stochastic and network-free runs through PySB's own simulator interface, scans, seeds, and what is refused."
---

# Use with PySB

[PySB](https://pysb.org) writes rule-based models as Python programs.
`bngsim.pysb.BngsimSimulator` is a PySB simulator that runs them on BNGsim. It
is used as PySB's own `ScipyOdeSimulator` and `BngSimulator` are, and `run()`
returns PySB's `SimulationResult`.

## Install

```bash
pip install bngsim pysb python-dateutil
```

`python-dateutil` is named because PySB 1.17.0 needs it and does not declare
it. PySB hands its models to BioNetGen, so BioNetGen and Perl are needed too:
set `BNGPATH` to the BioNetGen folder.

This says whether PySB was found, and what to install where it was not:

```python
import bngsim

report = bngsim.capabilities()
print(report["features"]["pysb"], report["missing"].get("pysb"))
```

## Run a model

```python
import numpy as np
from bngsim.pysb import BngsimSimulator
from pysb.examples.michment import model

sim = BngsimSimulator(model, tspan=np.linspace(0, 50, 101))
result = sim.run()
result.observables   # PySB's record array: one row per time, one field per observable
result.dataframe     # the same with the species and expressions, as a pandas DataFrame
```

BioNetGen generates the network once, at the first run. BNGsim then loads and
compiles it once, and every run after that starts no other program.

`tspan`, `initials` and `param_values` are PySB's, given to the class or to
`run()`. The times need not be evenly spaced. A run starts at the first one. In
a dict, give the values of a scan as lists:

```python
scan = sim.run(param_values={"kf": [0.05, 0.1, 0.2]}, num_processors=3)
len(scan.observables)  # 3
```

`num_processors` is the number of threads, and does not change the results. The
solver options are BNGsim's: `rtol`, `atol`, `max_steps`, `max_step` and
`timeout`.

## Stochastic runs

```python
ssa = sim.run(method="ssa", n_runs=100, seed=1, param_values={"kf": [0.05, 0.2]})
len(ssa.observables)  # 200
```

The runs are in order of parameter set, then repeat. Each has a random stream of
its own drawn from `seed`, so the same call gives the same trajectories. Without
a seed one is drawn, and `result.run_kwargs["seed"]` holds it.

A stochastic run counts whole molecules. An initial amount that is not a whole
number is rounded to the nearest one, as BioNetGen does, with a
`bngsim.SsaRoundingWarning`.

## Network-free runs

Some models have too many species to write out, or no last one. A network-free
run works from the rules and never generates the network:

```python
nf = sim.run(method="nf", n_runs=100, seed=1)
nf.observables[0]["Product"]
```

`method="nf"` runs NFsim, as `BngSimulator` does. `method="rm"` runs RuleMonkey,
another exact network-free simulator. Scans, seeds, repeats and output times work
as for `method="ssa"`: the times need not be evenly spaced or start at 0.

- **The result has observables and expressions, and no species.** A model
  without either is refused. `result.initials` is a dict of species to amounts.
- **Give `initials` as a dict.** A species the model does not start with may be
  in it. An array is in the order of `model.species`, which is empty until an ODE
  or SSA run, or another simulator, has generated the network.
- **Each engine refuses the models it is known to run wrong,** naming the rule or
  function: RuleMonkey a model with compartments, for one, and NFsim a rate that
  reads the time. [Network-free simulation](network-free.md#what-each-engine-refuses)
  has the list. What one refuses the other often runs.
- **`total_rate=True` on a rule counts here only.** Where the rule's rate is an
  `Expression`, BioNetGen leaves `total_rate` out of the network, so an ODE or SSA
  run has other rates. Where it is a `Parameter`, PySB cannot read the network,
  and such a run raises a `ValueError`.
- **`num_processors` helps `"rm"` and not `"nf"`.** NFsim runs one simulation at a
  time in a process.
- **`timeout` stops an `"nf"` run only at one of the output times.** Give `tspan`
  more of them for it to act sooner. The other methods stop within a step.
- **`population_maps` makes a hybrid model,** as for `BngSimulator`: the species
  it lists are held as counts. For `method="nf"` only.

BioNetGen writes the model for the engine at the first call, which takes about a
second, and again only when the model or the species in `initials` change. A model
with compartments is written for every parameter set.

## What is different from PySB's other simulators

- **`run()` is an ODE run unless you name another method.** `BngSimulator` runs
  SSA by default, so name the method when you replace it.
- **A run that fails raises.** `ScipyOdeSimulator` fills the rest of the
  trajectory with NaN. BNGsim raises, and the error says which simulation it was.
- **`method="pla"` is refused.** BNGsim has no partitioned-leaping method, and its
  own approximate one, PSA, is not used in its place. PySB's `BngSimulator` runs
  it.
- **An ODE or SSA run cannot scan a compartment's size.** BioNetGen writes volumes
  into the rate constants as numbers. Set the size on the PySB model and make a
  new `BngsimSimulator`.
- **An ODE or SSA run refuses an amount for a species that is not in the
  network**, and a model whose `model.species` came from another network than the
  one BioNetGen generates now.

A simulator keeps the network its first ODE or SSA run generated. A new value of
one of the model's parameters is used by the next run. After any other change to
the model, call `model.reset_equations()` and make a new `BngsimSimulator`. A
network-free run always runs the model as it is.
