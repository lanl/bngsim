---
summary: "ODE solver settings: tolerances and their defaults, per-species and tracking atol, the Jacobian, dense and sparse (KLU) linear solvers, rate laws that switch, runs far from t = 0, failed solves, and logging."
---

# Solver configuration

This page covers the settings of the ODE solver (CVODE): tolerances, step
limits, the Jacobian, the linear solver, and what to expect from rate laws that
switch, runs that start far from 0, and solves that fail.

The examples share one small model whose species span ten decades, as they do
in a signaling model in molar units (see
[Per-species absolute tolerance](#per-species-absolute-tolerance)):

```python
from pathlib import Path

import bngsim

Path("model.net").write_text(
    """\
begin parameters
    1 k1    1e-8      # IRSiP -> IRp, /s
    2 k2    1.0       # IRp -> IRSiP, /s
    3 kx    0.1       # X -> 0, /s
    4 IRp0  1.763e-9  # initial amounts
    5 IRS0  0.133
    6 X0    10
end parameters
begin species
    1 IRp    IRp0
    2 IRSiP  IRS0
    3 X      X0
end species
begin reactions
    1 2 1 k1
    2 1 2 k2
    3 3 0 kx
end reactions
begin groups
    1 IRp    1
    2 IRSiP  2
    3 X      3
end groups
""",
    encoding="utf-8",
)
model = bngsim.Model.load("model.net")
sim = bngsim.Simulator(model, method="ode")
```

## Set tolerances and step limits

```python
sim.set_tolerances(rtol=1e-10, atol=1e-10)
sim.set_max_steps(50000)

# Or for one run only
result = sim.run(
    t_span=(0, 100), n_points=101,
    rtol=1e-12, atol=1e-12, max_steps=100000,
)

print(result.solver_stats)
# e.g. {'n_steps': 690, 'n_rhs_evals': 722, 'n_jac_evals': 55, ...}
```

Things to know:

- The defaults are `rtol=1e-8` and `atol=1e-8`.
- A scalar `atol` is a **ceiling**, not a fixed value. A species much smaller
  than `atol` is held to a tighter tolerance of its own. See below.
- `atol` also takes one value per species, `"auto"`, `"tracking"`, or
  `bngsim.ExactAtol(value)` to hold every species to exactly that number.
- `max_step=` bounds the size of a single step. Use it for a narrow pulse the
  solver could step over.
- `timeout=` bounds a run's wall-clock time, in seconds, and raises
  `bngsim.SimulationTimeout` past it. An ODE run reads it at each output point
  and, inside the solver, every 256 right-hand-side evaluations, so a run that
  spends it between two output points stops too.

### Solver statistics

`result.solver_stats` covers the whole run, across every restart of the
integrator (events, rate-law switches).

- `n_rhs_evals` counts the integration's own right-hand-side evaluations.
- `n_jac_rhs_evals` counts the evaluations spent forming a Jacobian by
  difference quotients. It is 0 when every Jacobian is closed-form.
- `n_jac_evals` counts the linear solver's setups, which can reuse the last
  Jacobian. `n_jac_formations` counts the Jacobians the solver asked for.
- `linear_solver` is `0` for the built-in dense LU, `1` for sparse KLU and `2`
  for the BLAS dense factor.
- `n_roundoff_steps` counts the steps too small to move the clock; see
  [Steps too small to move the clock](#steps-too-small-to-move-the-clock).

## The default tolerances, and models in small units

A scalar `atol`, the default or one you pass, is used as is where it is small
next to a species. A species smaller than that is held to `rtol` of its own
start instead:

```
atol_i = min(atol, rtol * |x_i(0)|)
```

`x(0)` is the state the run starts from. A species that starts at 0, or too
small for `rtol` of it to be resolved beside the largest species, has no scale
of its own. It uses the floor in place of `|x_i(0)|`:

```
floor = max(smallest start of a species the solver integrates, 1e-6 * the largest)
```

This matters for models in molar or other small units, common in SBML. Held to
`1e-8`, a species near `1e-9` M has no error control: its trajectory can be off
by its own size or go negative, and the solver reports nothing.

- **It is never looser than the scalar.** A species the scalar already resolves
  keeps it.
- **A model of counts is unchanged.** Its species start at 0 or at least 1, so
  every one gets the scalar.
- **The floor** is the scale given to a species that starts at 0. It is never
  below 1e-6 of the largest species. Where every integrated species starts at
  0, the floor is the smallest start of any species, a `$`-fixed one included,
  but not above 1. Where every species starts at 0, the floor is 1.
- **Sensitivities on CVODES' difference quotient keep the scalar.** When
  BNGsim cannot derive `∂f/∂p` for a model (`has_analytic_sens_rhs` is
  `False`), a tighter tolerance makes the difference quotient worse, not
  better, so such a run uses the scalar as is. `bngsim.jax.differentiable_solve`
  is the exception: the run its gradient takes reads the scalar as its plain
  call does, so `jax.value_and_grad` returns the plain call's value and the
  gradient of that trajectory. Below `rtol` 1e-8, finer than the difference
  quotient resolves, that run integrates at rtol 1e-8, so its value is the
  plain call's at rtol 1e-8.
- **It reads the state each call starts from.** A batch, a scan or a chunked
  sensitivity job derives it once for all its runs. A `run_until` step (and so
  `ReactionKernel.advance`) keeps the one its trajectory started with. For a
  fit that moves initial conditions, pass a fixed vector from
  `bngsim.derive_atol` (below).

The default cannot scale a species that starts at 0 in a model where no species
starts small. When you pass no `atol` and an integrated species stays below its
tolerance while reaching at least 1e-6 of the run's largest species, `run()`,
`run_until()`, `run_batch()`, `parameter_scan()`, `compute_all_sensitivities()`
and `bngsim.jax.differentiable_solve()` warn with `bngsim.AtolScaleWarning`,
once per call, naming the species. `$`-fixed species and assignment-rule
targets are not integrated and are not warned about. The fix is
`atol="tracking"` (below), or an `atol` well below those species.

### A scalar `atol` you pass, and holding it exactly

A scalar `atol` you pass is read the same way, as a ceiling. That includes one
given to `set_tolerances`, and a SED-ML absolute tolerance (`KISAO:0000211`)
that `bngsim.convert.read_sedml` reads.

To hold every species to exactly the number you give, say so:

```python
result = sim.run(t_span=(0, 100), rtol=1e-6, atol=bngsim.ExactAtol(1e-9), start="initial")
sim.set_tolerances(rtol=1e-8, atol=bngsim.ExactAtol(1e-8))

# A SED-ML file, here one BNGsim writes, read back with its atol held exactly
bngsim.convert.write_sedml(bngsim.EvaluationSpec("model.net", atol=1e-9), "simulation.sedml")
spec = bngsim.convert.read_sedml("simulation.sedml", exact_atol=True)
```

- `ExactAtol` works wherever `atol` does: `run`, `run_until`, `run_batch`,
  `parameter_scan`, `compute_all_sensitivities`, `set_tolerances` and
  `steady_state`.
- An `EvaluationSpec` stores it in JSON as `{"exact": value}`.
- SED-ML cannot say "exactly", so `write_sedml` writes the number, and
  `read_sedml(..., exact_atol=True)` reads it back as exact.
- A vector of `n_species` values is always used exactly as given.
- One exception, for an `ExactAtol` and a vector alike: the run that
  `steady_state()`'s convergence test takes holds no species coarser than
  `run()` would hold it, given a scalar, from the solve's start.
- `steady_state(atol=...)` reads a scalar as a ceiling too, under its default
  `criterion="scaled"`, where it is also the convergence test's tolerance. Its
  floor is finer than `run()`'s (double precision's resolution beside the
  largest species, not a millionth of it), so it matches the default `atol`:
  `atol=1e-8` is the same solve as none. Under `criterion="residual"`,
  BNG2.pl's test, a scalar is used as given. The run the convergence test
  takes holds each species no coarser than `run()` would from the solve's
  start (and, for a species the state holds below zero, from the state).

Use `ExactAtol` to compare with a tool that holds one absolute tolerance for
every species.

## Per-species absolute tolerance

`atol` takes one value **per species**, in `model.species_names` order. Use it
when species span many decades and no single number is a tolerance for all of
them:

| species | `y(0)` | the atol it needs (`rtol·y`) |
|---|---:|---:|
| `IRp` | 1.763e-09 | **1.8e-17** |
| `IRSiP` | 1.33e-01 | 1.3e-09 |
| `X` | 1.0e+01 | **1.0e-07** |

```python
# Three ways to give the vector. start="initial" runs each one from the
# initial conditions, not from where the previous run ended.

# Explicit: one value per species, in species_names order.
result = sim.run(t_span=(0, 100), atol=[1e-17, 1e-9, 1e-7], start="initial")

# Derived from the model's state: rtol * max(|y_i|, floor).
result = sim.run(t_span=(0, 100), atol="auto", start="initial")

# Or derive, adjust and pass it back.
model.reset()
atol = sim.auto_atol()
atol[model.species_names.index("IRp")] *= 10
result = sim.run(t_span=(0, 100), atol=atol, start="initial")
```

- **The length is checked.** A vector of the wrong length raises `ValueError`.
  It is never broadcast or cut.
- **Where it is accepted:** `run`, `set_tolerances`, `run_batch`,
  `parameter_scan`, `bifurcate`, `run_until`, `compute_all_sensitivities`,
  `steady_state`, `steady_state_batch` and `EvaluationSpec` all take a vector,
  `"auto"` or a tracking `atol`.
- **One tolerance for many points.** A batch, a scan or a chunked sensitivity
  job resolves the tolerance once, so every point is held to the same one. In
  `run_batch`, `parameter_scan` and `steady_state_batch`, `"auto"` takes each
  species' smallest scale over the points' starts. With a scalar, each
  `run_batch` row and `parameter_scan` point reads the scale both from the
  model and from its own start, and takes the tighter of the two. A row that
  doses a species far below the model's value is held to that species' scale.
- **`"auto"`'s floor.** `"auto"` gives a species at 0 the smallest strictly
  positive species value in the model, but not more than 1. Pass `floor=` to
  `auto_atol` to choose another.
- **It does not help species of similar size.** If every species starts at
  about the same magnitude, the vector equals the scalar it replaces.
- **Sensitivity tolerances follow it.** The tolerance for ∂x_i/∂θ is built from
  species *i*'s own absolute tolerance.
- **`steady_state_tol` still reads the scalar.** The early-stop test in `run()`
  is one norm over all species, so it uses the `Simulator`'s scalar `atol` even
  when you pass a vector. **Pass `steady_state_tol` whenever you pass a
  vector.** Otherwise, on a model whose states are near `1e-8`, the test passes
  at *t* = 0 and the run returns the initial state as the steady state.

## Tracking absolute tolerance

A vector is fixed for the whole run. A species that starts at order one and
decays to something tiny falls below its own `atol` partway through and loses
error control from there on. `atol="tracking"` re-reads the tolerance from the
current state as the run goes:

```
atol_i(y) = clamp(rtol * |y_i|, ceiling_i * 10**-decades, ceiling_i)
```

```python
# Alternatives, each from the initial conditions.
result = sim.run(t_span=(0, 30), atol="tracking", start="initial")  # decades=12
result = sim.run(t_span=(0, 30), atol=bngsim.TrackingAtol(decades=6), start="initial")
result = sim.run(t_span=(0, 30), atol=bngsim.TrackingAtol(ceiling=atol), start="initial")  # the vector above
```

`ceiling` defaults to `"auto"`. Tracking is never looser than its ceiling, and
at `decades=0` it is the ceiling.

`tests/data/deep_decay.net` is a worked example: two species start at 1.0, and
one decays sixteen decades. Against the exact `exp(-t)`, its worst relative
error is 1.8e+04 with the scalar or `"auto"`, 9.5e-02 with `decades=6` and
2.6e-06 with the default 12.

What to know:

- **It costs more steps.** That is why it is not the default.
- **It cannot add digits that are not there.** A species that is a difference
  of large fluxes carries roundoff of order `eps × flux`. Asking for more
  shrinks the step instead of improving the answer. `decades` bounds how far it
  tries.
- **Some models that integrate at the default tolerance fail at the default
  depth.** The error names the depth. **Lower `decades` first.**
- **Sensitivity tolerances do not track.** They are built from the ceiling, as
  for the vector.

### Which state the tolerance comes from

`atol="auto"` and `sim.auto_atol()` read the model's **live** state, the one
the next `run()` starts from. In a parameter fit that moves initial conditions,
that makes `atol` change with each fit point, and the objective jumps where the
tolerance changes. Derive the vector once with `bngsim.derive_atol` and pass it
every time:

```python
import bngsim

model = bngsim.Model.load("model.net")
sim = bngsim.Simulator(model, method="ode")

RTOL = 1e-8
nominal = model.get_state()                          # before anything is fitted
atol = bngsim.derive_atol(nominal, RTOL)             # fixed for the whole fit

search = [{"X0": x0, "k2": k2} for x0 in (5.0, 20.0) for k2 in (0.5, 2.0)]
for theta in search:
    model.set_params(theta)                          # may move initial conditions
    result = sim.run(t_span=(0, 100), rtol=RTOL, atol=atol,
                     start="initial")                # each point from its own start
```

The rule and the `floor` default are the same as `auto_atol`'s. If you build
the vector yourself,
`bngsim.normalize_atol_vector(vec, model.n_species, model.species_names)` runs
the same length check `run()` would, so a mistake shows up where the vector
was built.

## Jacobian strategy

Choose how the Jacobian ∂f/∂y is computed with `jacobian=`:

```python
sim = bngsim.Simulator(model, method="ode")                         # jacobian="auto"
sim = bngsim.Simulator(model, method="ode", jacobian="analytical")  # exact
sim = bngsim.Simulator(model, method="ode", jacobian="fd")          # finite differences
```

| Strategy | What it does |
|---|---|
| `"auto"` (default) | Analytical where available, else finite differences. If the analytical run fails to integrate, it retries once with finite differences. |
| `"analytical"` | Exact derivatives. A failure is raised, not retried. A model with no complete analytical Jacobian (its derivation ran out of budget, a derivative is infinite where the model starts, or `BNGSIM_ANALYTICAL_FUNCTIONAL_JAC=0` is set) is refused, with an error that says so; `"auto"` runs it on finite differences. |
| `"fd"` | Finite differences: SUNDIALS' difference quotient for dense models, graph-colored differences for sparse (KLU) ones. |
| `"jax"` | The Jacobian by JAX autodiff, for research: much slower than `"auto"`, and it warns so. Needs `jax` and `jaxlib`; ODE only, on [the previous engine](#the-previous-engine). |

After a run, `sim.jacobian_strategy` reports what was used: `"analytical"`,
`"fd"` or `"jax"`. It reports `"fd"` whenever finite differences were used,
including an `"auto"` run that fell back. It speaks of the Simulator's own
last run; each result's `record["backend"]["jacobian"]` says what that run
used, a `run_batch` row's included.

Under `"auto"` every run places the bet itself: a run, a batch row, a scan
point or a steady-state solve tries the analytical Jacobian and retries only
where its own attempt fails, so what it returns does not depend on what ran
before it on the Simulator. Only a `run_until` step that continues a run that
fell back, from where it ended and at the same parameter values, goes straight
to finite differences; a `run()` from the live state places its own bet, so
step with `run_until`. A `run_until` loop that changes a parameter before each
step places a bet at every step too. The retry is logged once per Simulator, so
on a model where the attempt always fails, such a loop pays for it at each step
with one warning: pass `"fd"` to skip it.

The retry under `"auto"` exists because a rate law can have an exact derivative
that CVODE's corrector cannot use, such as the infinite one of `sqrt(S)` at `S = 0`.
Use `"fd"` to compare against the analytical Jacobian, or if you suspect it. For a system SUNDIALS of
another release, see [Installation](../installation.md#from-source).

### Derivation budgets

For a model with Functional or Michaelis-Menten rate laws, the analytical terms
are derived when the model loads. That derivation has a time budget so a
pathological model cannot hang the load:

- **`BNGSIM_JAC_DERIV_BUDGET_S`** bounds the Jacobian derivation. When it runs
  out, the model uses the finite-difference Jacobian. The budget grows with the
  number of species, and has no limit at 20,000 species or more, where a
  finite-difference Jacobian is not practical. Set it in seconds, or to `inf`,
  `none` or `0` for no limit. The length of the terms is bounded too, because
  compiling very long ones takes gigabytes of memory. A model uses the
  finite-difference Jacobian if one of its rate laws is longer than 20,000
  characters with its functions written in, or if the derivatives of its rate
  laws are longer than 5 million characters together. A table function of the
  time with 100 points or more counts only toward the second limit. A larger
  budget raises the second limit, and `inf` lifts both.
  `Model.analytical_jacobian_status` says which one a model met.
- **`BNGSIM_SENS_DERIV_BUDGET_S`** bounds the sensitivity derivation, which
  only a sensitivity run does. It scales the same way and takes the same
  values, but it is independent. Unlike the Jacobian budget, it stays bounded at
  any model size.
  When it runs out, the run falls back to CVODES' difference quotient, which is
  much slower per sensitivity column and, on a stiff model at a tight `rtol`,
  can exhaust `max_steps`. The fallback is logged as a warning that names this
  variable. If it hits a model you care about, raise the budget:

  ```bash
  BNGSIM_SENS_DERIV_BUDGET_S=inf python fit.py
  ```

  The length of the terms is bounded too. A model uses the difference quotient if
  the parameter derivatives of one of its rate laws are longer than 1 million
  characters of C together, which takes gigabytes of memory to compile. The warning
  says so. This limit is the same at any budget, `inf` included.

- **Expression output sensitivities** (`Result.output_sensitivities("expression:…")`)
  are derived under the same variable, with a deadline of their own and a budget that
  grows with the number of expressions and derivatives to take. When it runs
  out, the expressions already derived still work. Selecting one that was not
  raises an error naming the budget. Species and observable sensitivities are
  not affected.

The derived terms are kept in the [codegen cache](codegen.md#the-cache), under
a hash of the rate laws, functions, observables and species storage they were
derived from and of the code that derived them. A model loaded again, in a new
process too, reads them from there instead of deriving them, and they go through
the same finite-difference check as freshly derived terms. They are kept whether or
not the run compiles code. An install without its `.py` sources (zipped, or
bytecode only) keeps none, since the hash could not tell its code from another
release's. Set `BNGSIM_JAC_TERMS_CACHE=0` to derive them every time.

The budgets are wall-clock time, so a model close to one can run out on a busy
or slower machine and not on another. Jacobian terms that a budget cut short are
not kept; once one process finishes the derivation under a finite budget, later
ones under any finite budget read its terms. The codegen cache does not keep a build
that ran out under the model's entry. The next process derives again, and only a
completed build is served to the builds after it. A model that always runs out
pays for the derivation in every new process. It reuses the compiled code where
the budget runs out at the same point each time, as it does where the
sensitivity derivation is declined; an expression output-sensitivity analysis
cut at different functions compiles again. Loading sympy is not counted against
any budget.

## Linear solver

Each Newton iteration solves a linear system. How that system is factored is
chosen per model, separately from how the Jacobian is computed.
`result.solver_stats["linear_solver"]` reports the choice.

| Route | When (default options) |
|---|---|
| KLU (sparse) | at least 50 species, a Jacobian under 10% dense with a structural nonzero to factor, and an LU factor that stays sparse (below); or, at any size, an LU factor estimated to fill at most 25% of n² (the small-fill test, below) |
| BLAS dense factor | a model KLU would take whose LU factor fills in, on a build with BLAS |
| built-in dense LU | everything else |

**The LU-fill test.** A sparse Jacobian can still have a dense LU factor. In
rule-derived networks, a few hub species (a free enzyme, an adaptor) couple to
most complexes, and the factor fills in. KLU then spends much of the run
refactoring. So a model of 256 to 5,000 species whose estimated fill is at
least 27% (10% on macOS) takes the BLAS dense factor instead, when:

- the build has a BLAS dense factor (`bngsim.HAS_LAPACK_DENSE`: the macOS
  wheels, and source builds that find LAPACK); and
- the analytical Jacobian is in use (`sim.jacobian_strategy == "analytical"`).
  With `"fd"`, KLU stays, because it colors its differences.

`sim.model._core.jacobian_sparsity["lu_fill_estimate"]` reports the estimate,
from KLU's own symbolic analysis.

The 27% bound was measured with KLU ordering its matrix with AMD, against a
single-threaded OpenBLAS dense factor. On the benchmark networks in the size
window, KLU took 0.58x to 0.98x the dense factor's CPU cycles where the
estimated fill was 0.21 to 0.24, and 1.06x to 2.03x where it was 0.30 to 0.35.
macOS keeps the 10% bound, which was set against KLU's earlier ordering:
Accelerate's dense factor was not measured again. `force_sparse_linear_solver=True`
keeps a model on KLU where the bound misjudges it.

**The small-fill test.** What KLU costs is the fill of its factor, not the size
of the model or the density of its Jacobian. So a model the size and density
test sends to the dense LU, for having fewer than 50 species or a Jacobian 10%
dense or more, takes KLU instead when its estimated LU fill is at most 25% of
n² and the analytical Jacobian is in use. On the benchmark models
it moved (14 to 109 species) a compiled run took 0.42x to 0.87x of its dense
time, and an interpreted one 0.62x to 0.96x. The bound is set by a model of 82
species with a fill of 0.28, which is 1.37x slower on KLU. On a build with a
BLAS dense factor, a model of 256 to 5,000 species with a fill of 10% or more
keeps its route: that is the LU-fill test's range. The fill of n species is at
least 1/n, so nothing under 4 species moves.

Overrides:

- `force_sparse_linear_solver=True` keeps a model on KLU.
- `force_dense_linear_solver=True` takes the built-in dense LU, or with
  `BNGSIM_LAPACK_DENSE=1` on a model of 256 species or more, the adaptive BLAS
  solver.
- `BNGSIM_SPARSE_LU_FILL_MAX`, a number from 0 to 1, replaces the small-fill
  test's bound for the process, and `0` turns the test off, which is the route
  through 0.19. Set it before the `Simulator` is built: a compiled model picks
  the shape of its Jacobian there.

The route changes the cost, not the answer: trajectories agree to the solver
tolerance. `steady_state()` picks its route by the same rule and reports the
BLAS route as `"lapack-dense"`.

**KLU's ordering.** KLU reorders the matrix before it factors it, to keep the
factor sparse. BNGsim asks it for AMD, KLU's own default. SUNDIALS' default,
COLAMD, which BNGsim used before, fills in several times as much on
rule-derived networks, and refactoring that fill took most of a run: AMD made a
network of 1,612 species 15 times as fast and one of 2,709 species 65 times,
in about as many steps. `BNGSIM_KLU_ORDERING` picks another ordering: `colamd`,
`natural` (none) or `amd`. It is read when the solver is made, so set it before
making the `Simulator`. It applies to `run()` and `steady_state()` alike, and it
changes the cost, not the answer.

`Simulator(model, method="ode", klu_ordering="colamd")` picks the ordering for
that Simulator alone, whatever the variable says, so two Simulators in one
process can factor one model in two orderings and be timed in turn. It takes
the same three names; `None`, the default, leaves the choice to the variable.
`result.record["backend"]["klu_ordering"]` and `ss.klu_ordering` name the
ordering that ran (`None` and `""` where the solver was not KLU), and
`result.solver_stats["klu_ordering"]` has it as a number: 0 AMD, 1 COLAMD,
2 natural, -1 where the solver was not KLU.
`"klu_ordering" in inspect.signature(bngsim.Simulator).parameters` and
`bngsim.capabilities()["features"]["klu_ordering"]` say whether a build takes
it.

**`BNGSIM_LAPACK_DENSE=1`** turns on the BLAS solver for other dense models of
256 species or more. It starts on the built-in factor and switches to BLAS after
five factorizations, so a short run pays nothing extra. The count runs per
integration: the steps of `run_until` and `ReactionKernel.advance` continue it,
and a new `run()` starts it over. `solver_stats["n_dense_blas_factorizations"]`
counts the BLAS factorizations. A smaller model keeps the built-in LU, and
`solver_stats["linear_solver"]` reports it (0). `BNGSIM_LAPACK_DENSE_MIN_N` sets
the 256 and `BNGSIM_LAPACK_DENSE_K` the five.

## Rate laws that switch

A rate law that is flat on both sides of a short window, such as
`if(time() >= 100 && time() <= 100.5, k, 0)`, shows an adaptive solver no
error, so a step can jump over the window entirely. BNGsim holds every
condition of a model on the side it is on, finds the time at which it changes,
stops the integration exactly there, and restarts on the other side. The
solver never sees a jump inside a step. This needs no setting, and it holds for
conditions on the time, on a counter species fed at a constant rate, and on the
model's state.

### Conditions on the time

These are solved exactly, before the run:

- comparisons of the clock with constants or parameters, in an `if()` or as a
  number (`k*((time()>=100)*(time()<=140))`);
- `floor`, `ceil`, `trunc`, `round`, `rint`, `frac`, `sign` and `mod` of the
  clock, and repeating schedules written with them or with `%`;
- windows written with `abs`, `min`, `max`, squares, powers, exponentials,
  logarithms or sinusoids, at any width, and pulses that only bend
  (`max(0, 1 - abs(time()-t0)/w)`);
- the breakpoints of a table function over time;
- the same conditions on a counter species fed at a constant rate.

A condition of any other shape is searched ahead of the run, on finer and finer
places, and its changes are found to the last digit.

The run also stops on each smooth pulse of the time or of a counter: `exp` of a
quadratic, `1/cosh(u)^2`, or any other shape, one that repeats
(`exp(-((mod(time(), 24) - 12)/0.75)^2)`) or one that an event moves included.

**Many stops cost accuracy.** Each restart spends about one unit of the local
error tolerance. With tens of thousands of stops, a quantity of order
`n_stops × atol` is lost: `mod(time(), 0.0003)` over 10 time units (33,000
stops) integrates to 1.5e-3, and is 4e-4 off at `atol=1e-8` and 4e-7 off at
`atol=1e-14`. Tighten `atol` for runs with many stops and small quantities.

### Conditions on the state

A condition such as `if(S > 5, ...)` changes at a time that is not known before
the run. The run watches it, and stops where it changes. Three things can happen
there:

- **The state crosses.** The run restarts on the other side.
- **The state slides.** Where both sides push the state back to the threshold, as
  `if(X < 1, 2, -1)` does, it can only stay on it. The run follows it along the
  threshold, and a rate that reads the condition gets the mean that keeps it
  there.
- **The crossings never end.** A model whose crossings come ever closer together,
  such as `sin(1/(time()-t0)) > 0.5`, is refused as `solver.chattering`. The
  error names the condition and the time. Run it up to that time.

A window on the state that is narrower than a step can resolve may be missed.
Pass `max_step` no larger than the time the state takes to cross it.

### What it does not cover

- **A window of an unusual shape that is very short.** A window that none of the
  shapes above covers, such as
  `u/(1 + u^4) > 0.3` with `u = (time() - t0)/w`, can be missed where it is
  shorter than about a 2,000th of the run. Pass `max_step` no larger than the
  window.
- **One smooth dose on a steep drift.** A smooth pulse gets no stop where the rest
  of the same rate term is more than a sixteenth as steep as the pulse itself.
  Pass `max_step` no larger than the pulse.
- **More than 1,000,000 switches in one run.** The run is refused with an error
  that names the condition. Run it in shorter legs with `run_until`.
- **A step call on a clock far from 0.** The doubles there are coarse, so
  `floor((1e10 + time())/0.01)` steps where its argument rounds. The run uses it as
  the model reads it.

### With sensitivities

The same stops are placed in a run with sensitivity columns, and each column gets
the jump that belongs to the crossing. See
[Rate laws that switch at a time](sensitivities.md#rate-laws-that-switch-at-a-time).

### The previous engine

Release 0.22 replaced the part of the ODE solver that handles switches. Results move
at the rounding level for most models. They move by more where the previous engine
was wrong at a switch. `Simulator(model, switches="live")` runs the previous engine,
which also takes `jacobian="jax"`. A class of your own that derives from `Simulator`
runs on it too, for now. It will be removed in a later release. Its limits
are in the documentation of release 0.21, but for one: the sensitivity to a fitted
delay that stands at 0 can come back as 0 there, with no warning.

## A run that starts far from t = 0

The doubles are coarse far from 0: 1.2e-4 apart at `t = 1e12`, 0.125 apart at
`1e15`. A step shorter than that spacing is rounded, and the trajectory goes
wrong. This is about where a run starts. A switch or an event late in a long run
is as accurate as an early one; see [A switch late in a long
run](#a-switch-late-in-a-long-run).

**A model that reads no clock** is moved. An ODE run (`method="ode"`) whose end
nearer 0 is at 2^20 (1,048,576) or beyond is integrated on the time since its
start, and reports the times you asked for. The start is first rounded toward 0
to the spacing of the doubles at the run's far end. Where the start is already
on that spacing, the run from the far start is the run from 0, to the bit:

```python
far = sim.run(t_span=(1e15, 1e15 + 10), n_points=11, start="initial")
near = sim.run(t_span=(0, 10), n_points=11, start="initial")
# far.species equals near.species
```

Otherwise it is the run from a start less than that spacing, as accurate but
not identical in every bit.

Exceptions:

- A run below 0 that starts more than twice as far from 0 as it ends is counted
  from its end, so its first rows are only as fine as the doubles there. Start
  such a run at 0 or above, with the offset written into the model.
- A run whose end nearer 0 is within 2^20 of 0, or that crosses 0, keeps its
  clock. One that starts far below 0 has coarse first rows.
- `run_diffrax` keeps the clock it is given. From `1e15` it ends at its step
  limit with an error.
- If a far run fails with a message naming a time, that time is on the run's
  own clock, and the message says which time to add to it.

**A model that reads the clock** keeps it, far or not: a function of `time()`,
a table function over time, a discontinuity trigger, or any event. Its steps are only as fine as the
doubles there, with no error. A decay whose rate reads `time()` is 1.8e-3 off
at `t = 1e12` and off by a factor of 11 at `1e15`. Both runs warn
`RoundoffStepWarning` (below). Run such a model from near 0, with the offset
written into the model. With a switch or an event in it, such a run raises
`UsageError` before it starts if a time in it is `1e12` or more from 0 and the
run is shorter than about 2e-11 of that time: 22 at `1e12`, and 22,000 at
`1e15`. The clock is then too coarse to place the switch. SSA and PSA count
their own clock from a far start for every model.

**A switch on a counter clock** (an `if()` on a species with `C' = 1`) reads no
clock of the run, so a model that has no other switch or event runs from a far
start as it does from 0.

**A run CVODE cannot step through ends with an error.** CVODE is given no
largest step unless `max_step=` asks for one, and grows its step up to tenfold
a step, ten thousandfold after its first. In a run long enough, or far enough
from 0, the step, or the clock (t + h), can pass the largest double (about
1.8e308) before the run ends. Such a run raises `bngsim.UsageError` (a
`ValueError`, with the code `usage.span_out_of_reach`) where CVODE's step is no
longer finite, or where it keeps a step to a time past the largest double,
instead of hanging past `timeout=` or returning NaN rows. A step CVODE tries
past it and throws away is no error: `A' = 1/(1 + t/1e308)` over
`(0, 1.79e308)` returns its rows to 3e-8. Where it happens turns on the model
as much as on the span: `A' = 1` returns `A = t` over `(0, 1e306)`, and a
species that does not change, whose steps CVODE grows the fastest, fails
there. A `run_batch` row or a scan point that fails so is named in the error.
A grid of three or more output points over a span longer than the largest
double, such as `(-1e308, 1e308)`, is refused before it starts: its output
times are not finite. Measure time in a larger unit instead.

**A run that starts too far from t = 0** for its model is refused before it
steps, with the same `usage.span_out_of_reach`. The doubles near a time `t0`
are about `t0·2.2e-16` apart, and CVODE's smallest step there outruns a model
that changes on a time scale far shorter: a clock-reading `A -> B` at `k = 1`
is right from `t0 = 1e26` down, fails in CVODE from about 1.05e26, and from
about 1e55 loses B with only a `RoundoffStepWarning`. A run starting more than
1e26 of its model's time scales from 0 is refused. The time scale is read at
the start, as how fast the rates change along the model's path
(`max|f| / max|J·f|`), over the species whose change on that scale is past
their tolerance, so a species far under its `atol` does not set it, and a rate
that does not change, such as `A' = 1`, which CVODE integrates exactly at any
step, has none and is not refused. A model that does not read the clock is
usually moved onto its own and starts at 0; one whose origin stays far from 0
is refused as one that reads it. Start the run nearer 0, or measure time in a
larger unit.

**A first output point too far out** for the model is refused the same way.
CVODE sizes its first step from the first output time, no shorter than about
`2.2e-14` of it, so a run from 0 whose first output is far past the model's
time scale takes the same first step as a far start: `A -> B` at `k = 1` over
`(0, T)` at 5 points is exact while its first output, `T/4`, is `2.5e25` out,
fails in CVODE from `2.5e27`, and over `(0, 1e100)` returned `B = 0` and
`A + B = 0` with no error. A run whose first output past its start lies more
than 1e26 of its model's time scales out is refused before it steps. An output
point on the model's own scale first is the way round: with `sample_times=[0,
1, 2.5e99, 5e99, 1e100]` CVODE's first step is sized from `t = 1`, and every row
is right. An event or a switch on the clock restarts CVODE, which sizes its
first step from the next output again, so the same gate is applied where it
restarts, with the time scale read at the state it restarts from: `A -> B` with
`E1: at time > 2: A = 1` over `[0, 1, far/4, far/2, far]` returned `A + B = 0`
from `far/4` at `far = 1e60` and `1e200`, with no error, and is now refused.
An output point on the model's scale after the restart, such as `t = 3`, is the
way round there. A model at rest at the start, which has no time scale to read,
is checked where an event or a switch wakes it. A network that keeps a flux
cycling at equilibrium is not caught: it can lose its total to rounding over a
span that long whatever its first output.

**An output point too close to where the run stands.** CVODE does not
integrate over less than about twice the spacing of the doubles at the time it
stands at, and an output point inside that distance is taken as reached, its
row the state where the run stands: repeated samples at `t = 0`, such as
`[0, 0, 0, 5]`, read so. Far from 0 that distance is wide: the doubles near
`t = 1e17` are 16 apart, and an output 16 or 32 after a run's start there was
given the start state. Such an output is refused, with the same
`usage.span_out_of_reach`, where a species would move past its tolerance over
the distance and the distance is more than `rtol` of the model's time scale
(or `1e-8` of it, at a tighter `rtol`);
otherwise the row is kept. The second test keeps a row that is right for the
model's scale: a dose on a sample time with the next sample a double later,
as `np.union1d` of a grid and measured times gives (`0.3` and
`0.30000000000000004`), moves a species dosed from 0 by a few parts in 1e10
of the scale it reaches. A grid finer than the doubles, such as 11 points over
`(1e17, 1e17 + 10)`, rounds its times onto `t0` and `t0 + 16`: its rows at
`t0` are right, and the first at `t0 + 16` is refused.

After an event or a switch, the output is not refused: the solver steps to it, on a
clock of its own (below).

### A switch late in a long run

After a switch or an event the solver starts again, with very short steps. Late in a
long run those steps are shorter than the doubles near `t` are apart. So BNGsim has the
solver count its time from the last switch or event, and not from `t = 0`. The values
and the sensitivities after a late switch are then as accurate as after an early one.
With a switch 2.5 before the end of a run over `2^46` (7e13) time units, both are good
to about `rtol`.

It counts from the start of the run in the same way, where a run does not start at 0. A
stiff model's first steps can be 1e-17 long, and from `t = 42` the doubles are 7e-15
apart. A run whose rate laws read `time()` is left out where the doubles are coarse for
it: farther apart than a hundredth of `rtol` times the length of the run. Its rate laws
then see the time in steps, and it warns as below.

Two limits remain, and neither comes from the solver:

- A switch time is a double. Near `t = 1e15` the doubles are 0.125 apart, so a switch
  there can only be at a multiple of 0.125. An event on `time > on` fires at the first
  double after `on`, so there `time >= on` is the better trigger.
- A rate law that reads `time()` gets a double too, so late in a run it goes up in
  steps. Such a run takes longer, and its values are off by about what half the spacing
  of the doubles changes them by. Nothing warns of it.

To get past them, count the time from nearer the switch. With `switches="live"` late
switches are less accurate, and their sensitivities can be badly wrong with no error.

### Steps too small to move the clock

Before each step CVODE checks whether `t + h == t` in double precision. Where
it is, it takes the step anyway: the state moves by `h` and the clock does not,
so the rows after it can be wrong, with no solver error. An ODE run that takes
such a step warns `bngsim.RoundoffStepWarning`, naming how many it took, the
first row after one, and the spacing of the doubles there:

```
CVODE took 83 steps too small to move its clock (t + h == t in double
precision), the first after t = 1000000000000000.0 and by t =
1000000000000005.0, where the doubles are 0.125 apart, so that such a step is
at most 0.0625. ...
```

`result.solver_stats["n_roundoff_steps"]` holds the count, and
`result.notices` the warning, under the code `solver.roundoff_steps`. A run
that fails keeps it on its error's `notices`.

Few runs take such a step, since the solver counts its time from the start of the run
and from each switch or event (above). Those that can are:

- a run whose rate laws read `time()` and that starts where the doubles are coarse for
  it, as a decay whose rate reads `time()` from `1e15` does;
- a run that turns stiff late, with no switch or event there to count from;
- a run with `switches="live"`.

Such a run can still be right at its rows, where the short steps are over before the
next row. `result.check()` runs the model again at a tenth of the tolerance and says
whether the answer moved. Tighter tolerances take smaller steps and make it worse.

A build against a system SUNDIALS cannot count these steps: its
`n_roundoff_steps` is always 0, and `bngsim.capabilities()["features"]["roundoff_steps"]`
is `False`. `steady_state()` does not count them either. It looks for a state at rest,
and where that is does not depend on the time it is reached at.

## When a solve fails on a rate law's domain

BNGsim evaluates a rate law literally. A logarithm, `sqrt` or fractional power
of a negative concentration is `nan`, and BNGsim keeps it. The solver then
fails, and the error says why:

```
CVODE integration failed at t=1.000000 with flag=-4 (CV_CONV_FAILURE). The
compiled RHS returned a non-finite value at t=1. Non-finite there:
logterm() = ln(1 - Atot) -> nan. Species below zero there: C() = -1. bngsim
evaluates a rate law literally, so a state outside its domain ...
```

The first sentence names the callback (`The RHS`, `The compiled RHS`,
`The Jacobian`, `The compiled sensitivity RHS`) and the time. Then come the
rate laws that are not finite there and any species below zero. A run that
succeeds pays nothing for this. A failed run replays the state through the
interpreted evaluator, so a model's own warnings (`bngsim: warning:
'ln(-1e-09)' returned nan`) can appear on stderr even for a compiled run.

A species whose own law drives it to minus infinity in finite time also fails
this way. `X' = -(1 + X^2)` from `X = 1` fails at `t = 3*pi/4`, naming the law.
So do species that drive each other there: `X' = -(1 + Y^2)`,
`Y' = -(1 + X^2)` from `X = Y = 1` fails at the same time, and with
`Y' = -(1 + X^4)` it fails at `t = 2.03`. Some such failures
can name only the state.

Fix it in the model: constrain the species, or write the law so it is defined
where the solver looks. `ln(max(S, 1e-12))` equals `ln(S)` for every `S` above
1e-12 and is the cheapest fix. A guard such as `if(S > 0, sqrt(S), 0)` works where
the law tends to a number as `S` goes to 0. So does `if(S > 0, S*ln(K/S), 0)`, which
goes to 0, and `if(N > 0, b*S*I/N, 0)` where `N` is a sum that `S` or `I` is part of.
That last guard turns off when `N` is still a few times `atol` above 0: what is left of a
population there is the solver's error, and `I/N` would be anything.
A law that grows without end there has no such number: `if(S > 0, ln(S), 0)`,
`if(S > 0, k/S, 0)` and `ln(abs(S))` are refused with the code
`solver.branch_not_finite` when `S` reaches 0.

Before it gives up, a run whose right-hand side or Jacobian is not finite tries
once more with concentrations below 0 read as 0. The solver's own error often
puts an emptied species a hair below 0, where a `sqrt` of it is `nan`. Only
the species the failing laws read are moved, and only ones that are
concentrations: a species declared with a negative initial value, a fixed
species and a rate-rule target keep their values. A species further below 0
than any rounding of 0 (10^6 of its atol) keeps its value where the law stays
finite without the change, and once it has gone that far, it keeps its value at
any depth for the rest of the run, and for the `run_until` steps that continue
it, across `intervene()` and back to a `snapshot()` with `restore()`. So a voltage at -61 keeps its value beside a `sqrt` of another species. At a
loose atol this threshold can reach a species' own range: at `ExactAtol(1e-4)`
it is 100, so a voltage that crosses 0 on its own is read as 0 until it first
passes -100.

A species read as 0 this way has no slope in the right-hand side the run then
integrates, so in a plain run the closed-form Jacobian has none in it either, as
the finite-difference Jacobian has none. A run with forward sensitivities on
the compiled sensitivity right-hand side keeps the Jacobian's slope there, as
its sensitivity equations do.

## Logging

```python
import logging
bngsim.configure_logging(logging.DEBUG)
```

### SUNDIALS' own lines

SUNDIALS writes its own lines straight to the process's streams. They do not
pass through `sys.stdout`, `sys.stderr`, `warnings` or the `bngsim` logger, so
`contextlib.redirect_stdout`, a warnings filter and a logging level do not
catch them.

```
[WARNING][rank 0][...cvodes.c:3482][CVode] Internal t = 1e+06 and h = 1.49012e-13
are such that t + h = t on the next step. The solver will continue anyway.
```

Both `[ERROR]` and `[WARNING]` lines go to **standard error**. A warning can
come from a run that is right; the one above is. The "t + h = t" lines, which
SUNDIALS stops printing after ten, are counted and warned of as
`RoundoffStepWarning` whether or not they are printed (see
[Steps too small to move the clock](#steps-too-small-to-move-the-clock)). Two SUNDIALS environment
variables redirect them, and BNGsim respects them when set:

```bash
SUNLOGGER_WARNING_FILENAME=/dev/null python script.py   # drop the warnings (NUL on Windows)
SUNLOGGER_WARNING_FILENAME=stdout    python script.py   # send them to standard output
SUNLOGGER_ERROR_FILENAME=/dev/null   python script.py   # drop the error lines
python script.py 2> sundials.log                        # both, with the rest of stderr, to a file
```

- **Set them before the `Simulator` first runs.** They are read when a solver
  context is made. A `Simulator` makes one on its first run without
  sensitivities, and reuses it for the next such runs. Sensitivity runs, each
  `run_batch` row and each steady-state solve make their own, and read the
  variables again.
- **A file name is overwritten, not appended.** Each solver context empties
  the file, and `run_batch` rows on several threads write over each other. Use
  `stdout`, `stderr` or the null device, and redirect the stream to keep a log.
- **A name SUNDIALS cannot open** (a file in a missing directory) stops every
  run and steady-state solve, with an error that names the variable.

BNGsim drops the warnings itself for models with switches or events, whose runs
restart at each one, and for KINSOL solves, unless `SUNLOGGER_WARNING_FILENAME` is
set. The `[ERROR]` lines of a solve BNGsim
expects to fail and recovers from are always dropped, and so is the one of a
solver call that `timeout=` ends, or that BNGsim ends because CVODE's step
passed the largest double: the run raises its own error.
