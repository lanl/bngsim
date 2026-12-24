---
summary: "Running a PySB model on BNGsim with BngsimSimulator: ODE and exact stochastic runs through PySB's own simulator interface, scans, seeds, and what is refused."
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
it. PySB generates the reaction network with BioNetGen, so BioNetGen and Perl
are needed too: set `BNGPATH` to the BioNetGen folder.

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

BioNetGen runs once, when the simulator is made. BNGsim then loads and compiles
the network once, and every run after that starts no other program.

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

An SSA run counts whole molecules. An initial amount that is not a whole number
is rounded to the nearest one, as BioNetGen does, with a
`bngsim.SsaRoundingWarning`.

## What is different from PySB's other simulators

- **`run()` is an ODE run unless you say `method="ssa"`.** `BngSimulator` runs
  SSA by default, so name the method when you replace it.
- **A run that fails raises.** `ScipyOdeSimulator` fills the rest of the
  trajectory with NaN. BNGsim raises, and the error says which simulation it was.
- **`method="nf"` and `method="pla"` are refused.** Network-free runs are not
  supported here yet. BNGsim has no partitioned-leaping method, and its own
  approximate one, PSA, is not used in its place. PySB's `BngSimulator` runs both.
- **A compartment's size cannot be scanned.** BioNetGen writes volumes into the
  rate constants as numbers. Set the size on the PySB model and make a new
  `BngsimSimulator`.
- **An amount for a species that is not in the network is refused**, and so is a
  model whose `model.species` came from another network than the one BioNetGen
  generates now.

A simulator keeps the network it was made with. A new value of one of the
model's parameters is used by the next run. After any other change to the model,
call `model.reset_equations()` and make a new `BngsimSimulator`.
