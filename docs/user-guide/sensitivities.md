---
summary: "Forward sensitivities of an ODE run to parameters and initial conditions, all parameters at once, Fisher information, gradients for fitting, the JAX bridge, and how BNGsim handles rate laws that switch."
---

# Sensitivity analysis & gradients

BNGsim computes forward sensitivities with CVODES: how each species changes
with each parameter, `∂x_i(t)/∂p_k`, along an ODE run. This page covers how to
ask for them, how to use them for Fisher information and fitting, and what
BNGsim does when a rate law switches during the run.

## The main path

Name the parameters when you build the Simulator, then run:

```python
import numpy as np
import bngsim

model = bngsim.examples.load("binding")  # A + B <-> C, at rates kf and kr

sim = bngsim.Simulator(model, method="ode", sensitivity_params=["kf", "kr"])
result = sim.run(t_span=(0, 10), n_points=11)

print(result.sensitivities.shape)  # (11, 3, 2): (n_times, n_species, n_params)
print(result.sensitivity_params)   # ['kf', 'kr']
print(result.has_sensitivities)    # True

# dA/dkf at the last time point
print(result.sensitivities[-1, 0, 0])
```

`result.sensitivities_observables` holds the same derivatives for the
observables.

From a shell, `bngsim run model.xml --t-end 10 --n-points 11 --sensitivity-params kf,kr`
makes the same run and prints a digest that ranks the parameters by how much
they move each column, and `bngsim check` with the same options checks the
sensitivities too. See [The `bngsim` command](../reference/command-line.md).

What to watch out for:

- **ODE only.** Sensitivities need `method="ode"`.
- **Compiled code.** BNGsim compiles the model's derivatives: with a C
  compiler where there is one, and otherwise with the MIR JIT every wheel
  carries, which gives the same results from somewhat slower code
  ([compiled RHS](codegen.md)). A source build without MIR and without a
  compiler raises `bngsim.CodegenToolchainError` when the Simulator is built
  with `sensitivity_params`. With `codegen=False`, or with `BNGSIM_NO_CODEGEN`
  set, it raises `ValueError`.
- **Differentiate the primary parameters.** `model.primary_param_names` lists
  the parameters you can move on their own. A parameter that a function owns
  (a BNGL `functions` entry, or an SBML parameter set by an
  `<assignmentRule>`) is rewritten from its expression before every step, so
  its column could only be zero. Naming one raises `ValueError`, which names
  the expression to differentiate instead.
- **A refusal is an answer.** Where BNGsim cannot compute a column correctly,
  it raises `bngsim.SensitivityUnsupportedError` rather than return a wrong
  number. The error names the construct.
- **Tolerances.** A column is held to the run's `rtol`, and to an absolute
  tolerance of `atol / max(|p|, 1)`, with the species' own `atol` where each has
  one. Where a parameter hardly moves a species, `p·∂y/∂p` is held no finer than a
  hundredth of the species' own `rtol·|y|`: a response smaller than `rtol·|y|` is
  not resolved. For one that small, pass a smaller `rtol`. (For a parameter at 0,
  read `|p|` as 1.)
- **Troughs.** A species that falls far below its `atol` and grows back, as in the
  troughs of an oscillation, is not controlled at the bottom, and its
  sensitivities are less so than its values: pass a smaller `atol`, and see
  whether `result.check(["sensitivity"])` passes.
- **Check the path.** `sim.has_analytic_sens_rhs` says whether the run uses
  the compiled analytic derivatives, and `sim.sens_rhs_decline_reason` says why
  not, in words. See [The fallback](#the-fallback-difference-quotient).

## Initial-condition sensitivities

To differentiate with respect to a species' starting value, name the species:

```python
model.reset()  # sensitivities need a fresh start, and the run above moved the state
sim = bngsim.Simulator(model, sensitivity_ic=["A(b)"])
result = sim.run(t_span=(0, 10), n_points=11)
result.sensitivities_ic  # (n_times, n_species, n_ic): ∂x_i(t)/∂x_k(0)
```

This helps when you fit a starting value through your own
reparameterization, such as `model.set_concentration("Epo", 10**theta)`.

### Parameters that set an initial condition

When a species' initial condition names a parameter (`R() R0` in a `.net`
file, or `R() Rtot` with `Rtot = R0`), that parameter's column includes its
effect through the initial condition. BNGsim differentiates the
initial-condition expression, through any derived parameters, for you.

That holds for the initial condition the model declares, which is what
`reset()` returns to. If you assign the species instead, with
`set_concentration`, `set_state` or a state from elsewhere, the parameter no
longer sets it, and that part of the column is 0.

If the value you assign does depend on a fitted parameter, say so:

```python
model.reset()                       # a fresh start again
dose = 2.5                          # a dose of A, in units of A0
v = dose * model.get_param("A0")
model.set_concentration("A(b)", v)
model.declare_ic_sensitivity({"A(b)": {"A0": dose}})   # dv/dA0, since v = dose * A0
```

A declaration wins over both the derived row and the zero. Declaring `{}` sets
a row to zero on purpose. Inside a `parameter_scan` `on_point` hook, BNGsim
measures the derivative through the hook, so a dose set there needs no
declaration. See
[Steady state](steady-state.md#the-dose-an-on_point-hook-applies).

## All parameters at once

`compute_all_sensitivities()` splits the parameters into chunks and runs them
in parallel threads. Each chunk runs on its own clone of the model.

```python
model.reset()  # a fresh start, from the initial conditions
sim = bngsim.Simulator(model, method="ode")
result = sim.compute_all_sensitivities(
    t_span=(0, 100),
    n_points=101,
    chunk_size=2,  # parameters per CVODES run (the default)
    n_workers=8,   # threads
)
print(result.sensitivity_params)  # == model.primary_param_names
```

For output times that no uniform grid holds, such as half decades from 1e-2 to
1e8, pass `sample_times=` as you would to `run()`. Every chunk reports at those
times, and a `t_span` given beside them is the interval integrated:

```python
model.reset()
times = [0.0, *np.logspace(-2, 8, 21)]
result = sim.compute_all_sensitivities(sample_times=times, n_workers=8)
print(result.time[:3].tolist())  # [0.0, 0.01, 0.0316...]
```

### Which columns you get by default

With no `params=` list, the columns are `model.primary_param_names`, not
`model.param_names`. `result.sensitivity_params` always says what the columns
are, and a warning names anything left out. Two kinds are left out:

- **Derived parameters**, such as `_rateLaw1 = chi*kon` from a compound BNGL
  rate law. Their effect is already in the columns of the primaries they are
  built from, so a column for both would count it twice. Writing one with
  `set_param` pins it to that value and cuts it off from its inputs (see
  [below](#a-derived-parameter-set-after-the-simulator-is-built)).
- **Internal slots** (`model.param_is_internal`), which BNGsim creates for its
  own use. `set_param` refuses to change them, so they are not coordinates you
  can move. `_V0_<comp>` records a compartment's size at load; differentiate
  the compartment size itself instead. A function's slot is always zero;
  differentiate the parameters its expression reads.

This matters most for SBML models driven by assignment rules, where the rules'
targets, which are function slots, can outnumber the real parameters several
to one.

You can still name a derived parameter, or `_V0_<comp>`, in `params=[...]`.
You then get its column, treating it as a free axis. A function's slot is the
exception: naming it in `sensitivity_params=`, `params=` or
`steady_state(sensitivity_params=...)` raises `ValueError`.

The chain rule through an `<assignmentRule>` still works: a parameter that
reaches the model only through a rule differentiates normally. It is the
rule's target that is not a column, not the parameters it reads.

A constant written as arithmetic, such as `gamma 1/7` or `c6 ln(2)/120`, is
not derived from anything. It is an ordinary parameter and keeps its column.

## Fisher information

```python
fim = result.fisher_information(sigma=0.1)   # one noise level
sigma_per_species = np.array([0.1, 0.1, 0.5])
fim = result.fisher_information(sigma=sigma_per_species)
print(fim.shape)  # (n_params, n_params)

print(np.linalg.cond(fim))
print(np.linalg.eigvalsh(fim)[:3])  # smallest: least identifiable directions
```

The inverse of the Fisher information is the Cramér–Rao lower bound on the
parameter covariance. Large diagonal entries mean identifiable parameters.
Near-zero eigenvalues mean practical non-identifiability, but only if the
columns are independent. The default column set makes sure of that. A list
that names both a derived parameter and a primary it is built from gives a
singular matrix that says nothing about the model or the data.

## Gradients for fitting

The built-in objectives return `(loss, gradient)`, which is what
`scipy.optimize.minimize(..., jac=True)` expects:

```python
result = sim.compute_all_sensitivities(t_span=(0, 100), n_points=101)

# Data to fit, one row per time point. Here it is the run itself with noise
# added; yours would be measured.
rng = np.random.default_rng(1)
data = result.species + rng.normal(0, 0.1, result.species.shape)
data_subset = data[:, [0, 2]]          # species 0 and 2 only
obs_data = result.observables + rng.normal(0, 0.1, result.observables.shape)

loss, grad = result.sse_gradient(data)                       # sum of squares
loss, grad = result.chi2_gradient(data, sigma=0.1)           # weighted by noise
nll, grad = result.neg_log_likelihood_gradient(data, sigma=0.1)

# Fit only some species
loss, grad = result.sse_gradient(data_subset, species_indices=[0, 2])

# Data measured on observables
loss, grad = result.sse_gradient(obs_data, target="observables")
loss, grad = result.chi2_gradient(
    obs_data[:, [1]], sigma=0.1, target="observables", observable_indices=[1]
)
```

`target` says what the data is compared with: `"species"` (the default) or
`"observables"`. The shape of the data does not decide it. On a model with as
many observables as species, observable data passed without
`target="observables"` is scored against the species, with no error.

For any other loss, pass `dL/dY` to `result.gradient()`:

```python
from scipy.optimize import minimize

names = model.primary_param_names  # the default columns, so grad lines up

def objective(p_vec):
    model.set_params(dict(zip(names, p_vec)))
    model.reset()
    result = sim.compute_all_sensitivities(t_span=(0, 100), n_points=101)
    loss = np.sum((result.species - data) ** 2)
    grad = result.gradient(lambda species, time: 2 * (species - data))
    return loss, grad

opt = minimize(objective, x0=[model.get_param(n) for n in names],
               method="L-BFGS-B", jac=True,
               bounds=[(0, None)] * len(names))  # rate constants and amounts stay >= 0
```

`gradient()` sums over time and species, not over parameters. An optimizer
steps along every coordinate of the vector at once, so the coordinates must be
independent. Don't fit a vector from a list that names both `_rateLaw1` and
the `kon` it is built from.

A gradient ignores rows that your `dL/dY` weights by exactly zero. So a `NaN`
row (see [below](#species-set-by-an-assignmentrule)) does not spoil a fit
that never scores that species. Weight it, and the gradient is `NaN`.

## Differentiable solving with JAX

`bngsim.jax.differentiable_solve` makes a CVODE solve a JAX primitive. Its
derivative rule runs CVODES forward sensitivities, so `jax.grad`,
`jax.value_and_grad` and `jax.jacfwd` work through it. It needs
`pip install "bngsim[jax]"`.

```python
import jax
import jax.numpy as jnp
from bngsim.jax import differentiable_solve

model = bngsim.examples.load("binding")  # a fresh copy, at its initial conditions

# The vector is ordered as model.primary_param_names. Derived parameters
# follow their primaries, so the gradient includes the chain rule through them.
p0 = jnp.array([model.get_param(n) for n in model.primary_param_names])

Y = differentiable_solve(model, p0, (0, 100), 101)  # (n_times, n_species)

data = jnp.asarray(data)  # the data fitted above, (n_times, n_species)

def loss(p):
    Y = differentiable_solve(model, p, (0, 100), 101)
    return jnp.sum((Y - data) ** 2)

grad = jax.grad(loss)(p0)
val, grad = jax.value_and_grad(loss)(p0)

def solve_flat(p):
    return differentiable_solve(model, p, (0, 100), 101).ravel()

J = jax.jacfwd(solve_flat)(p0)  # (n_times*n_species, n_primary_params)

# flat=True treats every parameter, derived ones included, as its own axis.
# The vector is param_names without the internal slots set_param refuses.
internal = [n for n, f in zip(model.param_names, model.param_is_internal) if f]
p_flat = jnp.array(
    [model.get_param(n) for n in model.param_names if n not in internal]
)
Y_flat = differentiable_solve(model, p_flat, (0, 100), 101, flat=True)
```

Things to know:

- **Each call starts from the model's initial conditions**, after the
  parameters are written, not from its current state. It warns where the two
  differ. To start from the current state, call `model.save_concentrations()`
  first.
- A state you set on a fresh model, or after `reset()`, is then a constant: an
  initial-condition parameter no longer moves it, and its derivative is 0.
- A state that a `run()` advanced depends on the parameters in a way nothing
  tracked, so a solve from it is refused. Call `model.reset()` first.
- `rtol`, `atol` and `max_steps` pass through as keywords. Each call clones the
  model, so calls are thread-safe.
- The run a gradient takes integrates at the plain call's tolerance, also on a
  model whose sensitivities come from CVODES' difference quotient. So the value
  `jax.value_and_grad` returns is the plain call's. Below `rtol` 1e-8 on such
  a model, finer than the difference quotient resolves, the gradient's run
  integrates at rtol 1e-8, so the value is the plain call's at rtol 1e-8, not
  at the `rtol` given. A `Simulator` sensitivity run of such a model keeps a
  scalar `atol` as given (see
  [the default tolerances](solvers.md#the-default-tolerances-and-models-in-small-units)),
  so its trajectory can differ from a plain run's.
- Outside JAX, `Result.gradient()` and the built-in objectives do the same job
  with less overhead.

## SBML models

### Species set by an `<assignmentRule>`

A species that an assignment rule defines has no ODE of its own. Its
sensitivity row is the chain rule through the rule, so
`result.sensitivities[:, i, :]` lines up with `result.species[:, i]` like
every other row. `output_sensitivities("species:<name>")` returns the same
numbers.

Where the chain rule is not available, the row is `NaN`, never `0.0`: a zero
would look like a real answer. The run warns naming the species, and
`result.ar_sensitivity_refused` lists them:

```python
from pathlib import Path

# pulse.xml: the species stimulus is set by an assignment rule that holds a
# piecewise, a step from 0 to 1 at t_on, and X is made at rate k*stimulus.
Path("pulse.xml").write_text(
    """\
<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
<model id="pulse">
  <listOfCompartments>
    <compartment id="cell" size="1" constant="true"/>
  </listOfCompartments>
  <listOfSpecies>
    <species id="stimulus" compartment="cell" initialConcentration="0"
             hasOnlySubstanceUnits="false" boundaryCondition="true" constant="false"/>
    <species id="X" compartment="cell" initialConcentration="0"
             hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfParameters>
    <parameter id="k" value="1" constant="true"/>
    <parameter id="t_on" value="5" constant="true"/>
  </listOfParameters>
  <listOfRules>
    <assignmentRule variable="stimulus">
      <math xmlns="http://www.w3.org/1998/Math/MathML">
        <piecewise>
          <piece>
            <cn> 1 </cn>
            <apply> <geq/>
              <csymbol definitionURL="http://www.sbml.org/sbml/symbols/time"> t </csymbol>
              <ci> t_on </ci>
            </apply>
          </piece>
          <otherwise> <cn> 0 </cn> </otherwise>
        </piecewise>
      </math>
    </assignmentRule>
  </listOfRules>
  <listOfReactions>
    <reaction id="make_X" reversible="false">
      <listOfProducts>
        <speciesReference species="X" stoichiometry="1" constant="true"/>
      </listOfProducts>
      <listOfModifiers>
        <modifierSpeciesReference species="stimulus"/>
      </listOfModifiers>
      <kineticLaw>
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply> <times/> <ci> k </ci> <ci> stimulus </ci> </apply>
        </math>
      </kineticLaw>
    </reaction>
  </listOfReactions>
</model>
</sbml>
""",
    encoding="utf-8",
)
m = bngsim.Model.from_sbml("pulse.xml")
result = bngsim.Simulator(m, sensitivity_params=["k"]).run(t_span=(0, 10), n_points=11)

result.ar_sensitivity_refused          # frozenset({'stimulus'})
try:
    result.output_sensitivities("species:stimulus")
except ValueError as e:
    print(e)  # ... has no output sensitivity — uses unsupported construct: if() conditional.
```

Two things cause this. The rule holds a `piecewise` (which becomes an `if()`,
and BNGsim does not differentiate through it). Or the species is an amount in
a compartment that changes size, and the size's own rule has such a
construct.

### Amounts in a compartment that changes size

A species with `hasOnlySubstanceUnits` in a compartment that a rate rule, an
assignment rule or an event resizes is held as an amount. `run()` reports it
as `amount / V(t)`, using the live size. Its sensitivity row is the derivative
of that reported value, by the quotient rule, so a parameter that only moves
the volume still has a column. A species that is set by an assignment rule and
sits in such a compartment gets the same treatment, through the rule's row.
Where the size's rule has a `piecewise`, the row is `NaN` and the species is
in `result.ar_sensitivity_refused`.

A function that reads `rateOf` has no expression output sensitivity, and
neither do the functions that depend on it. The rest of the model keeps its
own.

Where the starting amount was converted at load using the size the rule had
then, the parameters the rule reads are
[folded in at load](#parameters-folded-in-at-load), and their columns are
refused. `steady_state()` reports the stored amount, and its rows are that
amount's.

With `sensitivity_ic=["V"]` on a compartment a rate rule moves, the column is
the derivative of a run after `set_concentration("V", ...)`: the live size
moves and the stored amount does not.

### Compartment sizes

On an SBML model, `model.param_names` includes the compartments, and a
compartment size is an ordinary writable, differentiable parameter.
`set_param("Liver", v)` updates everything the volume decides, and gives the
same model as loading it at that size. `sensitivity_params=["Liver"]` works,
and the column includes the initial-condition term (`-amount/V²` for an
amount-declared species).

`_V0_Liver` is not the volume. It is BNGsim's record of the size at load,
`set_param` refuses to move it, and the default column set leaves it out.

A few compartments cannot be written. `model.unwritable_compartment_size_params`
lists them, and the error gives the reason for each.
`compute_all_sensitivities()` skips their columns with a warning, and naming
one in `sensitivity_params` raises. Reload at the size instead:

```python
# pbpk.xml: blood and liver, both of size 1, and uptake from one to the
# other at a mass-action rate. A reaction between two compartments of the
# same size is one of the cases where a size cannot be written.
Path("pbpk.xml").write_text(
    """\
<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
<model id="pbpk">
  <listOfCompartments>
    <compartment id="Blood" size="1" constant="true"/>
    <compartment id="Liver" size="1" constant="true"/>
  </listOfCompartments>
  <listOfSpecies>
    <species id="D_blood" compartment="Blood" initialConcentration="10"
             hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    <species id="D_liver" compartment="Liver" initialConcentration="0"
             hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfParameters>
    <parameter id="k_in" value="0.3" constant="true"/>
  </listOfParameters>
  <listOfReactions>
    <reaction id="uptake" reversible="false">
      <listOfReactants>
        <speciesReference species="D_blood" stoichiometry="1" constant="true"/>
      </listOfReactants>
      <listOfProducts>
        <speciesReference species="D_liver" stoichiometry="1" constant="true"/>
      </listOfProducts>
      <kineticLaw>
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply> <times/> <ci> Blood </ci> <ci> k_in </ci> <ci> D_blood </ci> </apply>
        </math>
      </kineticLaw>
    </reaction>
  </listOfReactions>
</model>
</sbml>
""",
    encoding="utf-8",
)
bngsim.Model.from_sbml("pbpk.xml").unwritable_compartment_size_params  # ['Blood', 'Liver']

v = 0.5
m = bngsim.Model.from_sbml("pbpk.xml", compartment_sizes={"Liver": v})
```

or take a central difference over reloads, which is exact:

```python
def dloss_dV(v, h):  # loss is your objective, a function of a Model
    up = bngsim.Model.from_sbml("pbpk.xml", compartment_sizes={"Liver": v + h})
    dn = bngsim.Model.from_sbml("pbpk.xml", compartment_sizes={"Liver": v - h})
    return (loss(up) - loss(dn)) / (2 * h)
```

### Parameters folded in at load

Some values an SBML model computes from its parameters are worked out once,
at load, and kept as numbers:

- the size of a compartment that an `initialAssignment` sets (`c = 2*p`), or
  that an assignment rule sets from parameters alone (`c := 2*p`), when the
  compartment holds a species. A rate law that names such a compartment reads
  the rule itself;
- the starting value of a species declared in the unit it is not held in, in a
  compartment that a rate rule or an event resizes and an `initialAssignment`
  sizes, or that an assignment rule sizes from time or the state
  (`c := v0 + g*time`);
- a stoichiometry: an L2 `<stoichiometryMath>`, an `initialAssignment` to a
  `speciesReference` id, or the id itself;
- a `conversionFactor`;
- a starting value whose `initialAssignment` reads something that is not a
  parameter, such as a reaction rate or the time.

BNGsim follows what each value reads all the way down: through other
`initialAssignment`s and rules, from a reaction id to its kinetic law, and from
a species to its starting value and compartment size. `c = J0`, `c = q` with
`q := 3*p`, and `c = S0` with `S0 = 2*p` each fold in `p`.

Changing such a parameter would not change what it was folded into, so BNGsim
refuses, by name:

```python
# model.xml: compartment c holds a species, and an initialAssignment sets
# its size to 2*p.
Path("model.xml").write_text(
    """\
<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
<model id="folded">
  <listOfCompartments>
    <compartment id="c" size="2" constant="true"/>
  </listOfCompartments>
  <listOfSpecies>
    <species id="S" compartment="c" initialConcentration="5"
             hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfParameters>
    <parameter id="p" value="1" constant="true"/>
  </listOfParameters>
  <listOfInitialAssignments>
    <initialAssignment symbol="c">
      <math xmlns="http://www.w3.org/1998/Math/MathML">
        <apply> <times/> <cn> 2 </cn> <ci> p </ci> </apply>
      </math>
    </initialAssignment>
  </listOfInitialAssignments>
</model>
</sbml>
""",
    encoding="utf-8",
)
m = bngsim.Model.from_sbml("model.xml")
m.frozen_params                     # ['p']
try:
    m.set_param("p", 2.0)
except bngsim.ParameterError as e:
    print(e)                        # ... for the size of compartment 'c', which an initialAssignment sets ...
try:
    bngsim.Simulator(m, sensitivity_params=["p"])
except bngsim.SensitivityUnsupportedError as e:
    print(e)                        # Forward sensitivity is not supported for 'p', ...
```

Writing exactly the value it already holds is allowed, so a whole parameter
vector read off the model can be written back. A value that differs in the
last digit is a change, and is refused. `compute_all_sensitivities()` leaves
these columns out and says so. `differentiable_solve` solves at the values the
model holds and refuses another value for one of them, and `jax.grad` through
it is refused for such a model. To move such a parameter, change the SBML file
and load it again. The compartment size itself (`c` above) stays writable.

**Compartmental BNGL models have these too.** BNG2.pl writes each reaction's
volume factor into its rate constant as a number (`0.1*kb` for `1/Ve` at
`Ve = 10`) and keeps the expression only in a comment. So every parameter such
a comment names is in `frozen_params`, along with what a derived parameter or
function among them reads. This holds for `Model.from_bngl`, for a `.net` file
BNG2.pl wrote with its expressions kept (the default), and for
`build_model_from_parsed(parse_net_file(path))`. To move a volume, change the
BNGL file and generate the network again.

Two cases are covered less fully. A network written with
`writeNetwork({evaluate_expressions=>1})` still has the comments, so the
parameters they name are in `frozen_params`, but its derived parameters are
numbers, so what a derived volume reads (`r` in `vol = 4*r^3`) is not known.
A model written by BNGsim's converters (`write_net`, `net_to_sbml`) and loaded
again has none of these comments, so its volume is an ordinary parameter that
nothing reads.

## A derived parameter set after the Simulator is built

A derived parameter, `k2 = 2*k1`, follows its expression until
`set_param("k2", 5.0)` pins it, and then `k1` does not reach it. Writing back
the value its expression gives attaches it again. The compiled sensitivity
code differs between the two, so a Simulator checks when a sensitivity run
starts and rebuilds the code if needed. You can keep the Simulator, the model
and its clones across such a write.

`has_analytic_sens_rhs` describes the code in hand, so it changes only at the
next run.

In `run_batch`, a row that pins or re-attaches a derived parameter a requested
column runs through gets its own code, built before any row starts.

## Rate laws that switch at a time

Some parameters set *when* the dynamics change, not how fast: the start of a
dose, the onset of an intervention. BNGL writes this as an `if()` over a clock:

```
begin functions
    1 rate_X()  if((t>=sigma), k, 0)
end functions
```

where `t` is an observable on a counter species with `dT/dt = 1`.

`sigma` appears only in the condition, so inside each branch the rate does not
depend on it. Its whole effect is a jump in the sensitivity at the crossing
time `t*`:

```
s(t*⁺) = s(t*⁻) + (f⁻ − f⁺) · ∂t*/∂p
```

BNGsim finds the crossings, computes `∂t*/∂p`, stops the integration exactly
at `t*`, and applies the jump. You don't need to declare anything.

```python
# The rate law above in a .net file: a clock T made at rate 1, so that
# dT/dt = 1, read as the observable t, and X made at rate rate_X().
Path("switch.net").write_text(
    """\
begin parameters
    1 sigma  4
    2 k      2
    3 one    1
end parameters
begin functions
    1 rate_X() if((t>=sigma),k,0)
end functions
begin species
    1 T() 0
    2 X() 0
end species
begin reactions
    1 0 1 one
    2 0 2 rate_X
end reactions
begin groups
    1 t 1
end groups
""",
    encoding="utf-8",
)
model = bngsim.Model.from_net("switch.net")
x_idx = model.species_names.index("X()")

sim = bngsim.Simulator(model, sensitivity_params=["sigma", "k"])
res = sim.run(t_span=(0, 10), n_points=101)
res.sensitivities[:, x_idx, 0]   # ∂X/∂sigma: 0 before t* = 4, −k = −2 after
```

### Conditions with a slope

Every condition that a run can follow ([Rate laws that
switch](solvers.md#rate-laws-that-switch)) can be differentiated too, wherever its
crossing time has a derivative. It may be on `time` or on a counter species, and it
may be the condition of an `if()` or a comparison used as a number, such as
`k*(t > sigma)`.

| Condition | Example |
|---|---|
| Linear in the clock | `t >= sigma` |
| A power or a polynomial of the clock | `t^3 >= thresh`, `a*t^2 + b*t >= c` |
| A repeating schedule | `t % P < d`, `rem(t - t0, P) < d`, `floor(t/P)` |
| A window | `abs(t - t0) < w`, `exp(-((t - t0)/w)^2) > h` |
| A threshold that another condition chooses | `t > if(t<365, d_2021, 365+d_2022)` |
| One with no closed form | `t - e*sin(t) > M` |

Where a crossing time has no derivative in a parameter, the column of that parameter
is refused, and the others can be run without it. `t >= sqrt(E)` at `E = 0` is an
example.

A condition on parameters alone, such as `if(n > 1, kb, 0)`, is read at the values you
give. At `n = 1` the result jumps as `n` changes, and the column of `n` does not show
that.

### Derived switch times

A threshold built from other parameters is chain-ruled to the primaries. With
`sigma = t0 + t_delta` and `tau1 = sigma + t_delta2`, `t0` gets a jump at both
crossings and `t_delta2` only at `tau1`. A threshold the run never reaches
gives a zero column.

### A delay of zero, and other switch times that fall together

Two switches can fall on the same instant. Each is charged only its own jump, and where
their order makes no difference, each column is an ordinary derivative.
`if(t >= c, k1, 0) + if(t >= e, k2, 0)` at `c = e` is an example.

Where the order matters, the solution has a kink: its slope for a longer delay is one
number, and its slope for a shorter one is another. The usual case is a delay that is a
fitted parameter with a lower bound of 0. At 0, the switch it moves falls on the switch,
the event or the start of the run that it is counted from.

BNGsim returns the slope for the parameter *increasing*. It raises
`bngsim.OneSidedSensitivityWarning` and lists the column in
`result.one_sided_sensitivities`. That is the side a fit can use where a delay is on
its lower bound of 0. Where a parameter is on its *upper* bound, a step can only go
the other way, and the slope returned is not the one for that step. A column whose
two sides are equal is an ordinary derivative, and is not listed.

It does this where:

- two or more switch times fall together, on `time`, on a counter species that runs
  at a constant rate, or on the steps of a table over either one. Each may have
  parameters of its own;
- a switch time falls on the start of the run, as with `time >= lag` at `lag = 0` in
  a run from 0;
- a switch time falls on the event that sets it, as with `time >= T_dose + lag` at
  `lag = 0`, where the event writes `T_dose = time`;
- a switch time falls where two runs meet, with `carry_sensitivities=True`, and you
  gave a dose or changed a parameter between the two.

Four things to know when you read the result:

- Each run lists what it met itself. If you run a protocol in parts, with
  `carry_sensitivities=True`, look at the list of every part.
- A row exactly on a switch time reports the values just after the switch, and their
  slopes.
- Two times that are equal on paper can differ in the last digit, as `0.1 + 0.2` and
  `0.3` do. They then count as two times, one after the other, and no column is listed.
  Write the two times in the same way where you can. A switch on `time` beside one on a
  counter species that runs at a rate other than 1 can differ like this too.
- Where two runs meet on a switch time, and what you change between them moves the switch
  away from that time, no column is listed, and the slope is the one for a shorter delay.
  An infusion that is on while a counter is below `dur` is an example, if each run is
  exactly `dur` long and you set the counter back to 0 between runs. Keep `dur` a little
  away from the length of the run there.

These are refused by name:

- a switch time that falls on a crossing of the state, or on another event, where the
  parameter parts the two and the order matters;
- a parameter that moves an event off the start of the run, or off the event that
  sets its time;
- a time that one comparison works out from two, such as `time > max(c, e)` at
  `c = e`;
- where two runs meet with a dose between them, a parameter that moves one switch
  later and another one earlier.

### Crossings that nearly fall together

A crossing of the state, such as `X > threshold`, is found only as closely as the run
follows X. Where it falls very close to a switch time, an event or another crossing of
the state, the run's own error can put the two in the wrong order. The species are not
affected by more than that error. The sensitivities can be, where the order matters:
the slope is then the one for the wrong order.

BNGsim refuses such a column where it can tell that the order is in doubt, but it
cannot always tell. In our tests, at `rtol` of 5e-7 or looser, some crossings less than
about 2e-5 time units apart were taken in the wrong order with no message.

The remedy is a tighter tolerance. The cases we know of all come out in the right
order at `rtol=1e-8`. If two crossings in your model may fall this close together,
compare the sensitivities at your tolerance with those at `rtol=1e-9`. A slope that
changes by much more than the tolerance is a sign of a wrong order.

### An event at the same time as a switch

An event can fall at the same fitted time as a switch, such as a dose at `tau` beside
`if(time >= tau, k*X, 0)`. The two jumps combine, and the columns are right.

If a requested parameter moves one and not the other, their order can matter. BNGsim
checks whether it does:

- A dose beside an infusion that starts at the same time gives the same result in
  either order, and runs.
- A reset of `X` at `tau = 3` beside `if(time >= 3, k*X, 0)` does not. The solution has
  no derivative in `tau` there, and the column of `tau` is refused. The other columns
  can be run without it.

### A rate that rises from zero at the crossing

A switch need not jump. A pulse such as `k0 + k1*s^(a-1)*(1-s)`, over a window
`s = (t - on)/D`, rises continuously from its onset for any `a > 1`. But its
derivative with respect to `on` goes as `s^(a-2)`, which is unbounded at the
onset for `1 < a < 2`. The sensitivity stays finite, but the plain column
cannot be integrated accurately there.

So past such a crossing BNGsim integrates a shifted column, `V = S + c·f`,
where `c = ∂t*/∂on`. The singular terms cancel in `V`, which is as smooth as
the state. Outputs always report `S = V − c·f`. For a crossing approached
through such a power, the closing edge of a window `s*(1-s)^(a-1)`, the
column switches to `V` at a stop shortly before it.

A power counts as singular when its base can reach 0 and its exponent is
between 0 and 1, or is not a number (such as `a-1`). This is judged at the
run's parameter values: with `a = 3` nothing is singular and every column
runs plainly. An exponent that reads a species, the time or a value an event
assigns cannot be judged and is taken to be singular. An exponent chosen by a
condition is checked value by value, up to 64 values. A logistic onset,
`1/(1+exp(-k*(t-on)))`, never reaches 0 and is not affected.

Some columns of the parameters that move such an edge are refused:

- in a model with an event, every column that needs `V`;
- a column that moves the counter clock itself (its starting value, its rate
  constant or its initial-condition axis) in a model with a singular power of
  that counter and a condition in some rate law. It includes the counter's rate
  constant, which `compute_all_sensitivities()` asks for by default, so leave it
  out;
- a column whose parameter moves the edge at a rate that is not constant,
  such as `wb` in an onset `on/(wb - wa)`, `r` in `s = (t - on)*r`, or the
  width under a power whose base is not linear in time, `(1 - s^2)^(a-1)`.
  A parameter in the base that does not move its zero, `kk` in
  `(kk*(1 - s))^(a-1)`, keeps its column;
- where two such edges fall on one instant, a column that moves one of them and
  not the other;
- where a run restarts within about 7e-10 before such an edge, a column that moves
  the edge.

A rate that is *infinite* at its onset, such as a drug release
`(t - on)^(b-1)` with `b < 1`, runs, and so do the columns of its other
parameters. The column of `on` is refused. A release with `b` under about 0.1, or
under 0.2 to 0.3 with sensitivities, is too steep to follow and is refused.

## Rate laws that switch on the state

A condition whose crossing time depends on the state is found while the run goes, and
the jump `(f⁻ − f⁺)·dt*/dθ` is applied where it crosses. It can be written in any
way: `if(X < 1, …)`, a window `(X > lo) && (X < hi)` or `abs(X - c) < w`, a
comparison used as a number, `k*(X > 1)`, or a step, `floor(X)`. A crossing where the
rate law is continuous, such as `max(X - 1, 0)`, needs no jump.

These are refused:

- a state that slides along the threshold, such as `if(S < 1, amp, -amp)`, where
  both branches point to `S = 1`. A run without sensitivities follows it;
- a state that comes to rest on a threshold at which the rate law jumps, or that an
  event reads, so that rounding decides which branch it reads. A run without
  sensitivities is refused too;
- two thresholds crossed at the same instant, where the order matters: the columns
  that move them apart;
- a peak that only touches its threshold: the columns that would open or close a
  window there. Where the peak falls short of the threshold by the run's own error,
  BNGsim cannot see this, and returns the columns of a run that does not cross;
- a state that rests where both arguments of `hypot(X, Y)` are 0, where hypot has a
  corner: the columns that move either argument. A run without sensitivities is not
  affected. A steady state is refused too, now and then for a parameter that moves
  neither, where rounding in the solve makes it look as if it did.

### Events that assign a value that is not smooth

An event whose assigned value is not smooth where the event reads it is
refused. The jump needs that value's derivatives, which BNGsim takes by
central differences, and across a step or a bend they are not derivatives.
An event at `time >= T0 + 1` that assigns `X + piecewise(5, time >= T0 + 1, 0)`
is an example. The error names the event, the species and what the value
is not smooth in. Move the step away from the event, or leave the parameters
that reach it out of `sensitivity_params`. A step that moves exactly with the
event, as this one does, has a derivative, but is refused all the same. A bend
that changes the slope by less than about 0.8% is not detected.

### Checking a column

Some conditions are too short to be found, or are written with no comparison that
BNGsim can read (below). Then the columns can be wrong with no error. To check a
column, compare it with a difference of two runs without sensitivities, at a
parameter a little above and a little below, or repeat the run at a tighter `rtol`. A
column that moves by much more than the tolerance is suspect.

- A window on the state that is narrower than a step can resolve may be missed. Pass
  `max_step` no larger than the time the state takes to cross it.
- A jump written with no condition is not seen: `sqrt(X*X)/X` or
  `(thr - X)/(abs(thr - X) + 1e-9)`. Write it as an `if()`.
- A rate law that reads `time` far from 0 carries the clock's rounding error, and its
  columns enlarge it. See [A run that starts far from t =
  0](solvers.md#a-run-that-starts-far-from-t--0).

## The fallback difference quotient

BNGsim differentiates the rate laws and compiles the result. Where a rate law calls a
function it has no derivative for, such as `tgamma()` or `root()`, it uses CVODES'
own difference quotient for the whole model. That is slower, and its columns are a
little less accurate. Switches are handled as above on either path. `atan2()` of what a
column moves is refused, since it jumps where the angle passes 180 degrees. Ask the
Simulator which path it took:

```python
sim.has_analytic_sens_rhs      # False when the run falls back
sim.sens_rhs_decline_reason    # why, in words, or None
```

Each result of a run on the fallback says so too: `result.notices` holds the
reason under the code `sens.rhs_difference_quotient`.

See the [PyBNF guide](pybnf.md#ask-each-model-whether-its-gradient-is-analytic)
for using this to sort models before a fit.

## Adding a built-in objective

To add a method like `sse_gradient` to `Result` (`python/bngsim/_result.py`),
derive `dL/dY` as an `(n_times, n_species)` array and contract it with the
sensitivity tensor: `grad += sens[t].T @ dL_dY[t]` for each time. That loop is
the same for every objective. Raise `ValueError` when `has_sensitivities` is
false, support `species_indices`, and return `(loss, gradient)`. Test it in
`test_objective_gradients.py`: the shape, a zero gradient at zero residual,
agreement with `Result.gradient()` given the same `dL/dY`, and the errors.
