---
summary: "Check a result before relying on it: what Result.check() runs, how to read pass, diff, skip, unsupported, no_base, timeout, exception and info, species the run does not resolve, when a result has been checked against another engine, what a check of a stochastic run does not judge, and the means and standard errors the check of a stack of replicates gives."
---

# Check a result before you rely on it

`result.check()` makes the run again with one setting changed and says whether
the answer moved. Each rerun starts from the state the run started from, on a
fresh copy of the model, so a check leaves your model alone. A disagreement is
reported, not raised.

This page shows a check that passes, one that fails, checks that cannot run,
and what each part of the report means. The examples use a small model that
ships with BNGsim: A and B bind to make C.

```python
import bngsim

model = bngsim.examples.load("binding")  # A + B <-> C, at rates kf and kr
sim = bngsim.Simulator(model)
result = sim.run(t_span=(0, 10), n_points=11)

report = result.check()
print(report["ok"])  # True
print([(c["name"], c["status"]) for c in report["checks"]])  # [('tolerance', 'pass'), ('grid', 'pass')]
print(report)  # the same report as plain text
```

An ODE run gets two checks by default:

- **`tolerance`** runs the model again at a tenth of the run's `rtol` and
  `atol`. It fails where any species moves by more than 0.1% of its peak. A
  run that moves is not converged at its own tolerance.
- **`grid`** runs it again at 8 times the output points. The output values
  are read off the solver's own steps by interpolation, so a run should not
  change when the output points move.

Each check compares the species one at a time, each on its own scale. A
species at 1e-3 beside one at 1e3 is judged as carefully as the large one.

## Species the output points miss

A species whose output points miss part of its trajectory has a small peak
there: an oscillation sampled at its zero crossings, or the first point after a
fast transient between two points. Its move at a tighter tolerance is then a
large share of that small peak even when the run is right. So a species that
moves by more than 0.1% of its peak at the points is judged again, each point
against the largest value the species reaches beside it, read from the `grid`
check's run at 8 times the points. The report's `n_between` counts the species
judged this way, and `next` suggests more output points to see those values.
A spike between two points excuses only those two. A spike in every interval,
with the points in its quiet phase, excuses them all, and a species that is
zero at every one of the 8 times as many points is not seen.

`report["next"]` says what to do next, in a sentence. The report is a plain
dict, ready for `json.dumps`. Keep it with `result.record` when you report the
numbers.

## What each status means

| status | meaning |
|---|---|
| `pass` | The answer did not move past the check's bound. |
| `diff` | It did. Read the check's `note`, and `report["next"]`. |
| `skip` | The check could not run on this result. Its `note` says why. |
| `unsupported` | The check does not apply to this kind of run or model. |
| `no_base` | No species is converged at the run's tolerance, or the run at a tighter tolerance raised, so there is nothing to judge a rerun against. |
| `timeout` | The `budget=` you gave ran out before the check finished. A check the record shows does not apply is `skip` or `unsupported` however little budget is left. |
| `exception` | The changed run raised. Its `note` has the error. |
| `info` | The check reports numbers and judges nothing: it neither passes nor fails. Only `replicates`, a stochastic run's check, gives it. |

`report["ok"]` is True when at least one check passed, none is `diff`,
`timeout` or `exception`, the run is converged, and every check `require=`
named passed. **A `skip` or an `unsupported` check does not make a report not
ok.** So `ok` says that nothing that ran moved the answer. It does not say that
every check ran. An `info` check is no pass either, so a report whose only
check is `info`, as a stochastic run's is, is not ok.

An ok report with a check that did not run says so in `next`, names the check
and its reason, and says whether another simulator was involved:

```python
all_checks = result.check("all")
print(all_checks["ok"])  # True
print(all_checks["independent"])  # False
print(all_checks["next"])  # ... Every check that ran compared bngsim with itself: ... second_engine did not run ...
```

`report["independent"]` is True only where `second_engine` or
`sensitivity_second_engine` passed: they are the only checks that compare
BNGsim with another simulator. Every other check compares BNGsim with itself.
To make a report that is not ok unless a check ran and passed, say so with
`require=`, below.

## A check that fails

A run at a loose tolerance moves when the tolerance is tightened:

```python
loose = sim.run(t_span=(0, 10), n_points=11, rtol=1e-2, start="initial")
report = loose.check()
print(report["ok"])  # False
print([(c["name"], c["status"]) for c in report["checks"]])  # [('tolerance', 'diff'), ('grid', 'no_base')]
print(report["next"])  # rerun at a tighter rtol and atol until it does not move

better = loose.rerun(rtol=1e-6)
print(better.check()["ok"])  # True
```

The `grid` check here is `no_base`: no species is converged at `rtol=1e-2`, so
a rerun on another grid has nothing to be compared with. Fix the tolerance
first, then read the other checks.

A `diff` between two BNGsim paths, such as `jacobian` or `backend` below, is a
bug. Report it with `json.dumps(report)`, `result.record` and the model file.

## Species the run does not resolve

The solver holds a species near zero to its `atol`, not to `rtol`. A species
that stays within 100 times its `atol` of zero, at the output points and on the
`grid` check's run at 8 times the points between them, is not resolved by the
run: its value is mostly solver noise. The report names it and judges it only
against the run's largest species, so its noise is not counted as a failure. A
species near zero only at the output points, such as an oscillation sampled at
its zero crossings, but more than 100 times its `atol` between them, is
resolved, and judged on the values beside each point. At each point its values
are within the band the run does not resolve, so a difference there counts only
past 100 times its `atol`, measured against the larger of that band and what
the species reaches beside the point: noise of a few `atol` beside a short
transient is no failure, and a transient excuses no point but its two
neighbours. Telling the two apart needs the `grid` check's run, so where the
budget runs out before it, `tolerance` is a `timeout`, not a pass, and names
such species as not judged. A call that asks for `tolerance` or `sensitivity`
without `grid` makes that run too where a species is near zero at the points.
The same holds for a sensitivity series near its floor.

```python
model.set_param("kf", 1e-12)  # so little binding that C stays near zero
tiny = sim.run(t_span=(0, 10), n_points=11, start="initial")
report = tiny.check()
print(report["ok"])  # True
print(report["not_resolved"])  # ['A(b!1).B(a!1)']
model.set_param("kf", 0.01)
```

The check passed, but it says nothing about C's value. To report C, rerun with
an `atol` well below C's size, for example `tiny.rerun(atol=1e-15)`, and check
that run. `report["next"]` says so too.

## More checks

`result.check("all")` adds four checks to the default two. A list of names,
such as `result.check(["tolerance", "jacobian"])`, runs only those.

- **`jacobian`**: the run again with a difference-quotient Jacobian.
- **`linear_solver`**: the run again on the other linear solver, dense for a
  run on KLU and KLU for a dense one.
- **`backend`**: compiled code against the interpreted right-hand side.
- **`second_engine`**: the run again in libRoadRunner.

```python
report = result.check("all")
statuses = {c["name"]: c["status"] for c in report["checks"]}
print(statuses["second_engine"])  # unsupported
```

The first three compare two BNGsim paths. The fourth is the only one that
uses another simulator. It applies only where, among other things:

- the model was loaded from an SBML or Antimony file (this one is a `.net`
  file, so the check is `unsupported`), and no edit to it is recorded;
- libRoadRunner is installed (`pip install bngsim[roadrunner]`) and can run
  the model;
- the run started from the model's initial state, or from it with species set
  by `set_concentration`, not from where another run ended, a `set_state` or
  a restored named snapshot;
- each species set by `set_concentration` is one the file does not declare
  constant and no rule sets, in a compartment whose size the file gives as a
  constant (no rule, initial assignment or event sets it), and the file has no
  events, whose triggers libRoadRunner reads at the file's start;
- each parameter the run changed is a global parameter of the file that no
  rule and no initial assignment sets, so that libRoadRunner can be given it
  (a compartment's size or a reaction's local parameter is not);
- the run is over a time span, at `n_points` or `sample_times=`, not one
  stopped at a steady state;
- the file has not changed since it was loaded.

Otherwise the check is `skip` or `unsupported`, and its note says why. A
parameter changed after loading is given to libRoadRunner, which reads the
file and then computes what the file derives from that parameter, as
`set_param` has BNGsim do:

```python
sbml_model = bngsim.examples.load("binding", format="sbml")
sbml_model.set_param("kf", 0.02)
changed = bngsim.Simulator(sbml_model).run(t_span=(0, 10), n_points=11)
report = changed.check(["second_engine"])
print([(c["name"], c["status"]) for c in report["checks"]])  # [('second_engine', 'pass')]
print(report["checks"][0]["applied"])  # {'parameters': {'kf': 0.02}, 'concentrations': {}, 'sample_times': None}
print(report["ok"])  # True
```

So is a species' start set by `set_concentration`: libRoadRunner reads the
file, and then takes the species' start, a concentration, as a concentration
or, for a species the file declares in amounts, as that concentration times
its compartment's size. Nothing the file computes from that species' own start
follows it, as in BNGsim, where `set_concentration` sets the one species:

```python
dosed = bngsim.examples.load("binding", format="sbml")
dosed.set_concentration("A", 2.5)
from_a_dose = bngsim.Simulator(dosed).run(t_span=(0, 10), n_points=11)
print(from_a_dose.record["run"]["concentrations_set"])  # {'A': 2.5}
report = from_a_dose.check(["second_engine"])
print(report["checks"][0]["status"])  # pass
print(report["checks"][0]["applied"]["concentrations"])  # {'A': 2.5}
```

The record's `concentrations_set` holds the species the caller set and their
values, and is `None` for a start of any other history, which libRoadRunner
is not given: it is given what the file and the caller gave, never a state
BNGsim computed. A species set to the value its initial condition gives is not
listed: it still follows that condition, as one not set does, until
`save_concentrations()` makes it a number of the saved baseline.

The verdict's `applied` names what libRoadRunner ran at beyond the file, and
its note ends by saying so; a verdict that judged nothing (a `skip` or a
`no_base`) has neither. Where libRoadRunner is not installed, the
check is a `skip` that says that instead, and a report whose only check could
not run is not ok, since no check passed.

## Require the checks you will report

`require=` names the checks the report must have passed to be ok. They are run
whether or not `checks` names them, and a required check that did not pass
makes the report not ok. A `diff` is a finding, which `next` gives as it does
any; one that is `skip`, `unsupported`, `timeout`, `exception` or `no_base`
gets its reason and what would make it run in `next`:

```python
asked = result.check("all", require=["second_engine"])
print(asked["ok"])  # False
print(asked["required_not_passed"])  # ['second_engine']
print(asked["next"])  # second_engine was required and did not pass ...
```

This is how to ask that another simulator agreed, which `ok` alone never says.
Use it for whatever you are about to report: `require=["sensitivity_fd"]`
before reporting a sensitivity, `require=["second_engine"]` before writing
"checked against libRoadRunner". `require="all"` is refused — it would require
checks a given run cannot have — and so is `require=["replicates"]`, which
judges nothing and so never passes.

## Sensitivities

A run that computed forward sensitivities gets two more checks by default:
`sensitivity`, its sensitivities at a tenth and a hundredth of the tolerance,
and `sensitivity_fd`, a central difference quotient.

```python
sens = bngsim.Simulator(model, sensitivity_params=["kf", "kr"])
s = sens.run(t_span=(0, 10), n_points=11, start="initial")
report = s.check()
print([(c["name"], c["status"]) for c in report["checks"]])  # [('tolerance', 'pass'), ('grid', 'pass'), ('sensitivity', 'pass'), ('sensitivity_fd', 'pass')]
```

`sensitivity` reruns the same sensitivity code at a tighter tolerance, so a
column that is wrong the same way at every tolerance passes it.
`sensitivity_fd` differentiates the trajectories instead — it moves each
parameter by 0.1% and 0.2% of itself, both ways, and runs the model with the
sensitivities off — so it is the one default check that reads nothing of the
sensitivity code. It costs four runs per column and one more, which `budget=`
bounds; the columns a budget does not reach are named in the verdict's
`timed_out` and in `next`, and the verdict is then a `timeout`, which is never
ok (or a `diff`, where a column it reached disagrees). A column it cannot step
— a value at 0, or a derived parameter once the quotient reaches it — is not
judged: the verdict names it in `not_judged` (and counts them all in
`n_columns_not_judged`), and an ok report's `next` names it too. Run the
quotient before you report a sensitivity, with `require=["sensitivity_fd"]`, so
that a report whose quotient judged no column, or did not run, is not ok.

`s.check("all")` adds one more:

- **`sensitivity_second_engine`**: the sensitivities against AMICI's, where
  AMICI is installed. It applies to a model `second_engine` could run that has
  no event and no switch in its math. AMICI at a tenth of the run's tolerance
  is the reference. A series that AMICI itself does not converge there is
  judged against AMICI at a hundredth instead (counted in `n_judged_deeper`).
  A series AMICI does not converge at a hundredth either is not judged, and is
  named in `no_reference`. A `pass` covers only the series it judged.

## Stochastic runs

An SSA or PSA run gets one check, `replicates`. It runs the model again at 10
other seeds and reports, for each observable at the last time, the mean over
them (`mean_last`), their standard deviation (`sd_last`), the mean's standard
error (`se_last`), and `z`, how far this run is from that mean. A network-free
run (`method="nf"` or `"rm"`) gets none: there `replicates` is `unsupported`.
Either way the report is not ok.

```python
model.reset()
ssa = bngsim.Simulator(model, method="ssa")
one = ssa.run(t_span=(0, 10), n_points=11, seed=1)
report = one.check()
print([(c["name"], c["status"]) for c in report["checks"]])  # [('replicates', 'info')]
print(report["ok"])  # False
print(report["next"])  # The replicates check judges nothing, so this run is not checked ...
```

**`replicates` judges nothing.** Its status is `info`, neither a pass nor a
failure, so `ok` is False and `bngsim check` exits 6: the run is not checked.
`z` is in standard deviations of one draw about the mean of the others,
`sd_last·sqrt(1 + 1/10)`, since this run is a draw like each rerun. A correct
run's `z` is then about a t-statistic on 9 degrees of freedom, past 2.3 in
about one run in twenty, so a large `z` among several observables is expected
now and then, and is no finding either. One trajectory is one draw. Report a
mean over many replicates, with its standard error, the number of replicates
and the seed. To check a stochastic answer, compare that mean with a closed
form or with another simulator, allowing for the standard errors.

### A stack of replicates

Run the replicates as one stack, `run_replicates(n, ..., squeeze=True)`, and
check the stack. Its `replicates` check makes no rerun. At each output time
it gives each observable's mean over the replicates (`mean`), the standard
error of that mean (`se`, the standard deviation over the square root of the
number of replicates) and `n`, the number of replicates whose value there is
finite. At the last time it also gives `mean_last`, `sd_last`, `se_last`,
`n_last` and `relative_se_last`, the standard error as a share of the mean.
Its status is `info` here too, so the report is not ok. Its `next` says how
many replicates would bring the largest relative standard error at the last
time under 1%. The stack's digest gives the same standard error at the last
time, as `last_sem`.

```python
model.reset()
reps = ssa.run_replicates(20, t_span=(0, 10), n_points=11, seed=1, squeeze=True)
report = reps.check()
(c,) = report["checks"]
a = c["columns"][0]
print((c["name"], c["status"], c["n_replicates"], a["name"]))  # ('replicates', 'info', 20, 'A')
print((round(a["mean_last"], 2), round(a["se_last"], 2)))  # (35.85, 0.83)
print((c["worst_column"], round(c["value"], 4)))  # ('B', 0.0524)
```

Here B's standard error is 5.2% of its mean, and `next` says how many
replicates would bring it under 1%: a standard error falls as one over the
square root of the number of replicates. It also says how uncertain the
standard error itself is: from 20 replicates, by about 16% of itself.

Only a stack whose rows are replicates of one run is checked this way: rows
whose seeds all differ, and that differ in nothing else that changes a draw. A
stack of a parameter scan's rows, of rows that started from different states,
or of rows that repeat a seed (one draw counted twice) is refused, and the
error says why. The mean of a scan's rows estimates nothing about one run, and
a repeated draw would make a standard error too small.
Check each row instead.

## From the command line

`bngsim check` makes the run and then the checks, and prints the same report.
With `--replicates N` it makes N replicates of a stochastic run and checks
their stack. It exits 6 when the report is not ok, `--require` included:

```bash
bngsim check model.xml --t-end 100 --checks all --json
bngsim check model.xml --t-end 100 --require second_engine --json
```

## Before you call a result checked

Whether you are a person or an agent reporting a result:

1. **Read every status, not only `ok`.** A `skip` or `unsupported` check did
   not run. Say which checks ran, or name them in `require=` and let the
   report fail.
2. **A `diff` is a finding.** Follow `report["next"]`. Do not report the number
   as resolved.
3. **Species in `not_resolved` have no checked value.** Rerun with a smaller
   `atol` before you report them.
4. **Say "checked against libRoadRunner" only when `second_engine` is `pass`**,
   and "checked against AMICI" only when `sensitivity_second_engine` is `pass`.
   Even then, AMICI's pass covers only the series it judged: name the ones in
   its `no_reference`. The other checks compare BNGsim with itself.
5. **A stochastic run's check is no check of its answer.** Its report is never
   ok. Report means over replicates, each with its standard error and the
   number of replicates, as the check of their stack gives them.
6. **Keep the evidence.** Save `json.dumps(report)` beside `result.record`.

```python
checked = result.check("all", require=["second_engine"])
print(checked["ok"])  # False
print(checked["independent"])  # False
```

The answer here is False because the model is a `.net` file, which
libRoadRunner does not read: `second_engine` is `unsupported`, so the report
is not ok and `next` says what would make it run.
