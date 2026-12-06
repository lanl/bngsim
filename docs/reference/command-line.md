---
summary: "The bngsim command (also python -m bngsim): doctor, guide, examples, inspect, run, check, run-until, run-batch, parameter-scan, the steady-state calls, run-bngl, convert and cache; one JSON object on standard output with --json, errors as JSON on standard error, and an exit code for each outcome."
---

# The `bngsim` command

`bngsim` inspects and runs a model, and this install of BNGsim, from a shell. It is also
`python -m bngsim`, which works wherever BNGsim is installed, even where the
console script is not on `PATH`.

Each command is a thin layer over a Python call. The command adds no behavior
of its own, so what it prints is what the call returns.

| command | what it does | Python call behind it |
|---|---|---|
| `bngsim doctor` | what this install can do, what is missing, and the fix for each; with the Python, the platform, and the C compiler codegen would use and whether it builds a test library | `bngsim.capabilities()` |
| `bngsim guide [--out FILE]` | prints the agent guide of this version, or writes it to `FILE` | `bngsim.agent_guide()` |
| `bngsim skill [--out FILE]` | prints the guide as a `SKILL.md` file, or writes it to `FILE` (see [The skill](#the-skill)) | `bngsim.agent_guide(skill=True)` |
| `bngsim examples [NAME]` | lists the example models that ship with BNGsim, with their formats and files | `bngsim.examples` |
| `bngsim inspect MODEL [--limit N\|all]` | what the model is, and which methods it admits and why not. Runs nothing. | `bngsim.Model.load(MODEL).describe()` |
| `bngsim run MODEL --t-end T [...]` | one run from the model's initial state: its record and a digest of its values, the arrays to `--out` | `bngsim.Simulator(bngsim.Model.load(MODEL), ...).run(...)`, `Result.record`, `Result.digest()` |
| `bngsim check MODEL --t-end T [...]` | the run, then the run made again with one setting changed; exits 6 when the check is not ok, or when a check `--require` names did not pass | the same, then `Result.check()` |
| `bngsim run-until MODEL --t-end T --stop-when EXPR` | a run to `T`, cut at the first output point where a condition holds: a condition met exits 0 with the run it cut | `Simulator.add_stop_condition(EXPR)`, `Simulator.run_until(T)` |
| `bngsim run-batch MODEL --params ROWS --t-end T` | a run per parameter set, digested as a stack | `Simulator.run_batch(params=ROWS)` |
| `bngsim parameter-scan MODEL --parameter NAME ...` | a run per value of one parameter, digested as a stack | `Simulator.parameter_scan(NAME, ...)` |
| `bngsim steady-state MODEL` | the steady state the model reaches: the solver's verdict and the values there; exits 7 when the solve did not converge | `Simulator.steady_state()` |
| `bngsim steady-state-batch MODEL --params ROWS` | a steady state per parameter set: how many converged, statistics of the rest; exits 7 when a row did not converge | `Simulator.steady_state_batch(ROWS)` |
| `bngsim steady-states MODEL` | the model's distinct steady states from many starts, with each one's stability; exits 7 when it finds none | `Simulator.steady_states()` |
| `bngsim run-bngl FILE.bngl` | the file's own actions, as BNG2.pl runs them: a digest of each run | `bngsim.run_bngl(FILE)` |
| `bngsim convert TOOL ...` | the converters: `sbml2net`, `net2sbml`, `sbml2bngl`, `validate`, `omex` | `bngsim-sbml2net`, `bngsim-net2sbml`, `bngsim-sbml2bngl`, `bngsim-validate-conversion`, `bngsim-omex` |
| `bngsim cache ...` | the codegen artifact cache | `bngsim-cache` |

Run `bngsim doctor` first in a new environment, and paste its output into a bug
report.

`bngsim inspect` on a `.bngl` file runs BNG2.pl to generate the network, as
`Model.load` does, and describes that network.

## A model from BioModels

Every command that takes MODEL also takes a BioModels id, such as
`BIOMD0000000010`, and loads the entry as `Model.from_biomodels` does: fetched
once, checked against the sha256 BioModels publishes, then read from the cache
(`~/.cache/bngsim/biomodels`, or `$BNGSIM_BIOMODELS_CACHE_DIR`) with no network.

```bash
bngsim inspect BIOMD0000000010
bngsim run BIOMD0000000010 --t-end 100 --json
bngsim check BIOMD0000000010 --t-end 100 --biomodels-version 4
```

- **The id is MODEL as given.** A file, folder or link of that name in the
  working folder wins, as in `Model.load`, and a path that ends in an id (`models/BIOMD0000000010`)
  is never fetched.
- **The version:** `--biomodels-version N` pins one; left out, the latest, or
  the latest already cached. `--biomodels-refresh` fetches again and updates
  the cache. Either one beside a file is a usage error (exit 2).
- **What the JSON says:** `model` is the id, not a path, and the record's
  `model` (for `steady-state` and its kin, `source`) gives the id, the
  version, the file name and its sha256, so the run can be made again exactly.
- **A fetch that fails** exits 1 with the code `model.fetch_failed`: no
  network, a host BioModels refuses (it refuses some cloud hosts), an error
  on its side, or a file whose sha256 is not the one it publishes. Its details give the `id`, `version`,
  `host`, `reason`, `cache_dir` and `cached_versions` (the versions whose
  cached copy is intact), and where one is cached its remedy is `--biomodels-version` with that version. An entry or
  version BioModels does not have is `model.biomodels_not_found`, and an
  entry whose main file is not SBML is `model.biomodels_not_sbml`, with the
  file in its details' `file`.
- **Time.** Fetching is part of loading the model, which `--timeout` does not
  count and `--deadline` does; each request to BioModels has a limit of 60
  seconds.

### An entry's experiments

`bngsim inspect ID` lists the entry's SED-ML files, each with BioModels'
description of it, and labels the templates the descriptions name; a file
fetched is labeled by its content too. `--experiment FILE` runs one with `run`
or `check`, as `Model.from_biomodels(ID, experiment=FILE)` and
`bngsim.run_protocol` do:

```bash
bngsim inspect BIOMD0000000700
bngsim run BIOMD0000000700 --experiment figure1.sedml --json
bngsim check BIOMD0000000700 --experiment figure1.sedml --require tolerance,grid
```

- **The file sets the run.** Its time course, method, tolerances and the values
  its runs start from are its own, so `--experiment` takes none of `--t-start`,
  `--t-end`, `--n-points`, `--sample-times`, `--method`, `--xml`, `--poplevel`,
  `--set`, `--sensitivity-params`, `--sensitivity-ic`, `--steady-state`,
  `--replicates`, `--rtol`, `--atol`, `--network` and `--out-kind` (exit 2,
  before anything is fetched). `--seed` seeds its stochastic runs that name no
  seed of their own. `--allow-lossy` runs a step BNGsim holds only
  approximately, and its runs are then not recorded as the experiment.
- **What it prints.** The file, its sha256 and BioModels' description, then
  for each run of the file a digest, and for `check` its check. With `--json`:
  `model`, `experiment` (`file`, `sha256`, `description`, `template`),
  `recorded_as_experiment` (whether every run's record names the experiment:
  false after a lossy step or an algorithm BNGsim does not have, with a line
  that says so), and `runs`, each with its `index`, `kind`, `label`, `method`, `record` and
  `digest`, a scan's `values`, and for `check` its `check` (a scan's
  `checks`, one per point). `--out` is a directory, as for `run-bngl`.
- **Exit codes.** `check` exits 6 where any run's check is not ok. A name the
  entry does not list exits 1 with the code `model.biomodels_no_experiment`, and
  each listed file as a remedy; a file that needs files the fetch does not
  supply is `model.biomodels_experiment_files`, and an answer from BioModels
  in a shape BNGsim does not read, or a file with no published sha256,
  `model.biomodels_unexpected`. A file BNGsim cannot read as a protocol (one
  with no time course) or cannot run as written exits 3, as for `run-bngl`.

## The skill

`bngsim skill` prints the agent guide as a `SKILL.md` file, for agent tools
that load skills. Claude Code reads a skill from `~/.claude/skills/NAME/SKILL.md`,
in every project, or from `.claude/skills/NAME/SKILL.md` in one project, which
you can commit to share it:

```bash
bngsim skill --out ~/.claude/skills/bngsim/SKILL.md
```

`--out FILE` writes the file itself, as the UTF-8 bytes the command prints,
making its folder and replacing any such file (through a link, the file the
link names), and prints the path it wrote. A
leading `~` is your home folder even where the shell does not expand it, as in
PowerShell. Use `--out` rather than a redirect: PowerShell before 7.4 reads the
output of `>` in the console's code page, and Windows PowerShell 5.1 writes it
again as UTF-16. A `FILE` it cannot write is a usage error (exit 2): a folder or a path ending in a separator, an empty path,
`-` (leave out `--out` to print), a `~` that names no home folder, a read-only
file, something that is not a regular file, or a file the system will not let it
make, such as one another program holds open on Windows. A failure while writing, such as
a full disk, exits 1 and leaves the file as it was. `bngsim guide --out FILE` writes the guide the
same way. The guide is the installed version's, so write the skill again after an
upgrade.

With `--json`, both commands print `{"version", "format", "text", "out"}`:
`format` is `"markdown"` for the guide and `"skill"` for the skill, `text` is
the text, or `null` with `--out`, and `out` is the absolute path `--out` wrote,
or `null`.

## Running a model

`bngsim run` makes one run and prints what it did, never the arrays:

```bash
bngsim run model.xml --t-end 100 --n-points 101 --json
bngsim run model.xml --sample-times 0,1,5,10 --set kf=2 --set A=50 --out run.npz
bngsim run model.net --method ssa --t-end 10 --replicates 20 --seed 1
bngsim check model.xml --t-end 100 --checks all --json
bngsim check model.xml --t-end 100 --require second_engine --json
bngsim check model.xml --t-end 100 --sensitivity-params kf,kr --json
```

- **What it prints:** with `--json`, `{"model", "record", "digest", "out", "set"}`, and `"seeds"` after `--replicates`. `record` is `Result.record` without the start vector, `digest` is `Result.digest()` (`--species` and `--max-columns` pass through; for a run with sensitivities, `Result.digest(sensitivities=True)`), `out` is the absolute path `--out` wrote, or `null`, `set` is what `--set` set, and `seeds` each replicate's seed. `check` adds `"check"`, the `Result.check()` report. Without `--json`, the digest's text form, and for `check` the report's.
- **The run:** `--method` (`ode`, `ssa`, `psa` with `--poplevel N`, `nf` or `rm` with `--xml FILE`), `--t-start`, `--t-end` and `--n-points`, or `--sample-times` (increasing; in place of `--n-points`). With `--sample-times`, `--t-start` and `--t-end` are the interval the run integrates, and the sample times what it reports, as `run(t_span=..., sample_times=...)` takes them: `--t-start 0 --sample-times 5,10` reports the run from 0 at 5 and 10. An end left out is the sample times' own, so `--sample-times 5,10` alone runs from 5. `--seed`; `--rtol` and `--atol` (a number, `auto` or `tracking`) for an ODE run. `--steady-state` stops at a steady state.
- **Sensitivities:** `--sensitivity-params NAME,...` and `--sensitivity-ic SPECIES,...` make an ODE run compute forward sensitivities: they are `Simulator`'s `sensitivity_params` and `sensitivity_ic`. Each is repeatable, and the names add up; a comma inside parentheses is part of a name, so `--sensitivity-ic "R(l,d)"` names one species. The digest then ranks, for each column it lists, the parameters and initial amounts that move it most at the last time, five of each, and the record lists them as `sensitivity_params` and `sensitivity_ic`. A name the model does not have is a usage error, with its close matches. A species given as a parameter, a parameter as a species, and an observable of one species are pointed at the option that takes them, by the model's own spelling (`'X' is the species 'X()'`). As in Python, a sensitivity run needs a C compiler. `run` and `check` take these options; the other run commands do not.
- **The model:** `--set NAME=VALUE` sets a parameter (`Model.set_param`) or a species' starting concentration (`Model.set_concentration`: the amount over the compartment's size, which for a species declared in amounts in a compartment of size 2 is half its amount). It is repeatable, the value must be a finite number, and a name the model does not have, or a parameter defined by an expression, is a usage error. In `run` and `check`, a species set this way is the run's start as `Model.set_concentration` leaves it: the record names the species and its value in `concentrations_set` (set to the value its initial condition gives at that point, a species changes nothing, is not listed, and its start still follows the parameters that condition reads), and the starts the file computes from a parameter still follow it, in the run's sensitivities too (with `D = 2*k0`, `--set B=5 --sensitivity-params k0` gives D's sensitivity 2 at the start; it used to be 0, the start saved as a list of numbers). The values are applied in the order given: with `B = 2*k0` (3 at the file's `k0` = 1.5), `--set B=4 --set k0=2` sets B off its condition, and it stays 4 with a sensitivity of 0 to `k0`, where `--set k0=2 --set B=4` sets B to the 4 its condition already gives, and B follows `k0`. `parameter-scan` starts each value from it as well; the other commands make it the model's initial state (`Model.save_concentrations`), which a `run-batch` row starts from.
- **The SBML Test Suite's conventions:** `--sbml-test-suite`, before or after the command, loads an SBML or Antimony model (a BioModels id too) as `BNGSIM_SBML_TEST_SUITE=1` does: the `avogadro` csymbol is the SBML specification's 6.02214179e23 in place of the SI 6.02214076e23, for results to compare with the SBML Test Suite's or submit to its database. The record's `model` then has `"sbml_test_suite": true`. `inspect` and the commands that run a MODEL take it; a `.net` or `.bngl` MODEL, `run-bngl`, and a command that loads no model refuse it, with exit 2.
- **An option the run would not use is refused, not dropped:** `--rtol` or `--atol` with a stochastic method, `--seed` with `ode`, `--xml` with a method other than `nf` or `rm`, `--poplevel` with one other than `psa`, `--network` with a file that is not `.bngl`, `--out-kind` with an `--out` that is not `.csv` or `.tsv`, `--sample-times` beside `--n-points`, or with a `--t-start` after its first time or a `--t-end` before its last, `--sensitivity-params` or `--sensitivity-ic` with a stochastic method, a name given twice to them, and a `.csv` or `.tsv` `--out` beside either (it holds no sensitivities; `.npz` and `.h5` do) are usage errors (exit 2).
- **The checks:** `bngsim check --checks` takes `all` or names separated by commas: `tolerance`, `grid`, `jacobian`, `linear_solver`, `backend` and `second_engine` for an ODE run, `replicates` for a stochastic one, and `sensitivity`, `sensitivity_fd` and `sensitivity_second_engine` for a run with sensitivities (`bngsim check --help` lists them). Left out, it runs `tolerance` and `grid` for an ODE run, `replicates` for a stochastic one, and `sensitivity` and `sensitivity_fd` too for a run with sensitivities, as `Result.check()` does. `all` adds `sensitivity_second_engine` as well. `sensitivity_second_engine` compares with AMICI, building the model in it: it runs only for an SBML or Antimony model where `import amici` works, and elsewhere is a `skip` or `unsupported` that says why. `replicates` judges nothing (its status is `info`), so `bngsim check` of a stochastic run, or of its replicates (`--replicates N`), exits 6.
- **What the report must have passed:** `--require` takes check names (repeat the option, or separate them with commas). Those checks are run whether `--checks` names them or not, and the report is ok only where every one of them is `pass`, and the command exits 6 otherwise: a `diff` is a finding, which `next` gives as it does any, and one that is `skip`, `unsupported`, `timeout`, `exception` or `no_base` gets its reason and what would make it run in the report's `next` line. `--require second_engine` is how to ask that another simulator agreed, which `ok` alone never says — a report is ok with `second_engine` unsupported, and then says so in `next`, where `independent` in the JSON says the same for a program. Neither `all` nor `replicates` is a value: the one would require checks a given run cannot have, and the other judges nothing, so it never passes.
- **Replicates:** `bngsim run --replicates N` makes N stochastic runs (`run_replicates`) and digests them as a stack: statistics across runs at the last time, with the mean's standard error (`last_sem`). `bngsim check --replicates N` checks that stack as `Result.check()` does: each observable's mean and its standard error at each output time, judging nothing, so it exits 6 (issue #2017). `--replicates 1` is one run. It takes no `--sample-times` or `--steady-state`, as `run_replicates` takes none.
- **The arrays:** `--out FILE` writes them, replacing any file of that name: `.npz` with NumPy alone, `.h5` or `.hdf5` with h5py (which `Result.load` reads back), or `.csv`/`.tsv` (one kind of column, `--out-kind observables` or `species`; one run only). Any other name, a directory, a missing directory, or `.h5` without h5py is refused before the run.
- **A time limit, always:** every run has a wall-clock limit, `--timeout` seconds, 600 by default; past it, exit 5. `--replicates N` shares it: each of the N runs may take `--timeout`/N, and the record's `timeout` says so. Loading the model is not counted, and neither is compiling its code where the codegen cache does not hold it yet, which takes longer for a sensitivity run (a `.bngl` file's BNG2.pl has its own limit). `check`'s reruns share `--budget` seconds (600 by default), on top of the run's; a check that does not fit is reported as `timeout`, and the check is not ok. A check that the record and the build show does not apply is `skip` or `unsupported` however little of the budget is left, and one whose reruns another check already made gives its verdict from them.
- **A limit for the whole command:** `--deadline SECONDS`, on `inspect`, `run`, `check`, `run-until`, `run-batch`, `parameter-scan`, the steady-state commands and `run-bngl` (not `convert` or `cache`), counts from when the command starts its work, once Python has started and read the command line (the listing of the processes it was handed, which it leaves alone, is counted): loading the model (a BioModels fetch included), BNG2.pl generating a `.bngl` file's network, compiling the model's code, the run, and `check`'s reruns. `--timeout` keeps its meaning inside it, as do BNG2.pl's and the compiler's own limits. `check`'s `--budget` becomes the time the deadline leaves where that is shorter, less a reserve for the report (5 s, or a tenth of the deadline below 50 s) and for a rerun that overruns its own timeout (one and a half times the run's own time; for `--experiment`, one result's share of its runs' time), and each of an experiment's results is checked within an even share of what is left when its check starts: the reruns that do not fit are `timeout` in the report, and the command prints the run and the report and exits 6, rather than the deadline ending it with neither; the JSON's `budget` (`given`, `limit`, `cut_by`: what `--budget` asked, the limit the checks were given, and `"--deadline"`) says so, and the report's `next` points at `--deadline`. The budget bounds the reruns only, and a rerun tests its own timeout only between its output points: a check's own compile (`backend`), another engine's build (`second_engine`, AMICI's), or a rerun much slower than the run (`jacobian`'s) can still meet the deadline, which then ends the command with exit 5; the error's `details.finished` then holds the finished run's output, as `bngsim run` prints it (without `--json`, the error prints the run's text). Past the deadline the command stops BNG2.pl or the compiler if one is running (a half-built library is removed, so the next command compiles again), and, where `ps` can list processes (Linux, macOS), any other process it started that is still running (an AMICI build's compiler), each paused and then killed, so none can start another in between, and from the moment it begins to stop, no process starts from the command itself, but none it was handed by whatever started it; then it exits 5 with a `run.timeout` error whose details add `limit: "--deadline"`, `phase`, the phase it was in (`load`, `generate`, `compile`, which includes generating the code and the MIR fallback's check compile (a MIR JIT compile made as a run starts counts as `run`), `run`, `check`, or `describe` for `inspect`), and `phases`, the seconds spent in each. The process ends there, as for `run-until`'s limit below. Under `--deadline`, a file `--out` names (each run's file, where `--out` is a folder: `run-bngl` and `--experiment`) is written whole or not at all: one the deadline cuts off, or that a run finishing after the deadline would write, leaves the file that was there. The arrays go to a temporary file first, in a folder of its own beside the file `--out` names (in the temporary folder where that folder cannot take one). They are then written into the file `--out` names in place, as without `--deadline`: a new file gets the mode and ACL its folder gives it, and one that is there keeps its link, every hard link, its mode, owner and attributes, and is refused where it is not writable. Where no folder can be made for the temporary file, or it runs out of room beside the one that is there, the file is written directly, as without `--deadline`; any other failure to write it is the command's error. A copy that runs out of room is tried again only where removing the temporary file frees room for it (the same file system). The deadline waits for that step to end, and a large file delays its report by as long; the error's `written` lists the files the command wrote whole. A command killed some other way (a signal) while it writes the temporary file leaves its folder, named `.bngsim-out-*`, beside the file `--out` names, which keeps what it held; killed while it puts the arrays in place, it leaves the file `--out` names cut short, as writing it directly would. A FIFO is written directly. The report comes when the deadline passes, except inside compiled work that holds Python's lock, such as setting up a run of a very large model or describing one, which delays it by that work's length. Where a stalled file system holds up the making of a folder or a process, the report waits for it at most a second, and the command waits at most 10 s for its children to be stopped and its scratch removed before it ends (the listing of processes it started takes at most 3 s of that, and what it paused is killed whatever cut it short). Without `--deadline` there is no limit beyond each phase's own. Give an agent's command one that is shorter than its shell tool's limit, so it gets the error and not a killed process:

  ```bash
  bngsim check model.bngl --network --t-end 100 --timeout 60 --deadline 240 --json
  ```
- **A `.bngl` file** can mean the network BNG2.pl generates, or the file's own actions. `bngsim run` and every other command that runs a model read the first, and ask for `--network` to say so; `bngsim run-bngl` runs the second.

## The other run calls

Each is named for its Python call, with `-` for `_` (`bngsim run_batch` is answered with the right name), and takes the options of `bngsim run` that its call can use, spelled as the call's keywords are: any other option is refused, and named, with exit 2. `--set`, `--json`, `--max-columns` and the exit codes are `run`'s.

```bash
bngsim run-until model.xml --t-end 1000 --stop-when "A_tot < 10" --json
bngsim run-batch model.xml --t-end 100 --params '[{"kf": 1}, {"kf": 2}]' --out rows.npz
bngsim parameter-scan model.xml --t-end 100 --parameter kf --par-min 0.1 --par-max 10 --n-scan-pts 9 --log-scale
bngsim steady-state model.xml --method newton --species --json
bngsim steady-state-batch model.xml --params rows.csv --json
bngsim steady-states model.xml --n-starts 200 --seed 1 --json
bngsim run-bngl model.bngl --out runs/ --json
```

- **`run-until`** registers each `--stop-when EXPR` (repeatable, checked in order; the expression reads the observables, a species as its name with `(` and `)` written `_`, and `t`) and runs from the model's initial state to `--t-end`. The run ends at the first output point where a condition holds, where the first one added names it if several do; an ODE run ends where a comparison (`lhs < rhs`, `<=`, `>`, `>=`) starts to hold between two output points, at that time, and any other condition at the output point, so there `--n-points` sets how finely the stop falls. What runs counts against `--timeout` (issue #2018). A condition met is the answer asked for, not an error: the command exits 0 and prints the cut run, as the `StopConditionMet` carries it, with `"stop_condition"` naming it (`null` when none held). It takes `--n-points` (default one per unit of time), `--seed`, `--rtol` and `--atol`, as `run_until` does, and no `--t-start`, `--sample-times` or `--steady-state`. Its `--method` is `ode`, `ssa` or `psa`, as for `run-batch` and `parameter-scan`: those calls run no network-free engine.
- **`run-batch`** runs once per row of `--params`, each from the initial state, and **`parameter-scan`** once per value of `--parameter` (`--par-scan-vals 1,2,5`, or all of `--par-min`, `--par-max` and `--n-scan-pts`, with `--log-scale` to space them geometrically; not both; `--no-reset-conc` starts each value where the last ended). Both print what `run --replicates` prints: the record and digest of the rows stacked (`Result.squeeze`), with `"seeds"` for a stochastic method, and for a scan `"parameter"` and `"values"`. `--out` takes `.npz` or `.h5`, one file for every row. They take no `--sample-times` or `--steady-state`: rows a steady state cuts at their own times do not stack, and `steady-state-batch` is the steady state per parameter set. A species `--set` before a scan is the state each value starts from, so a parameter that seeds another species still doses it; a scan of a parameter that seeds a species the `--set` holds is refused, since no value would move it.
- **`--params ROWS`** is JSON, a list of `{name: value}` objects, or a `.json`, `.csv` or `.tsv` file: a header of names, then a row of numbers per set. A name the model does not have is a usage error, as in `--set`, and so is a name given twice in one row. A species `--set` becomes the initial state every row starts from, so it is refused beside a row whose parameters set a species' starting value: that row's dose would be dropped.
- **`steady-state`** prints `{"model", "source", "call", "parameters", "result", "out", "set"}`: `source` is where the model came from (`Model.describe()["source"]`), `call` is the call's name and the keywords given, `parameters` the model's at the call, and `result` the solver's verdict (`converged`, `criterion`, `method_used`, `residual`, `newton_distance`, `continued_run_distance`, `root_stability`, the largest real part of the eigenvalues, the steps) and the values at the state returned: the observables, and with `--species` the species, the largest `--max-columns` of each (default 20), listed in the model's order. It takes `--method integration` or `newton` (the call's `method`, not the simulation method: a steady state is of the ODEs), `--criterion`, `--tol`, `--max-time`, `--max-steps`, `--rtol` and `--atol`. **It exits 7 when the solve did not converge**, with the same output on standard output: `converged` is `false`, and the values are where the solve stopped, which are not the steady state.
- **`steady-state-batch`** solves once per row of `--params` (`--n-workers` threads), and `result` gives how many rows converged, the first unconverged rows, and per column statistics across the rows that converged; it exits 7 when any row did not converge. **`steady-states`** searches from `--n-starts` starts (`--seed`, `--upper`, `--decades`, `--dedupe-rtol`, `--tol`, `--n-workers`), and `result` gives each root's stability, multiplicity and residual, and the value at every root of the species that differ most between them; it exits 7 when the search finds no steady state.
- **`--out`** of the steady-state commands is a `.npz` file: `species_names`, `concentrations` (a row per parameter set for a batch, with the sets as `param_names` and `params`) or `states` (a row per root), `observable_names` and `observables`, and the rest of each result's arrays.
- **`run-bngl FILE.bngl`** runs the file's actions as `bngsim.run_bngl` does (`--seed`, `--rtol`, `--atol` a number, `--allow-lossy`; `--seed` is refused for a file with no stochastic run, and `--rtol` and `--atol` for one with no ODE run; an action it cannot run as BNG2.pl would is refused before anything runs, exit 3, and an error an action meets while it runs, such as a species the model lacks, exits 1), and prints `{"model", "runs", "out"}`: each run's `index`, `kind`, `label` (its suffix, or `null`), `method` and `digest`, a scan's `"values"` with a digest of its stack, and a bifurcation's sweep back as `"backward"`. `--out DIR` writes each run's arrays to `DIR/N.npz`, or `N-SUFFIX.npz` for a run with a suffix.
- **A time limit, always:** `run-batch` and `parameter-scan` share `--timeout` among their rows, as `--replicates` does: each row may take `--timeout` over the number of rows, and the record's `timeout` says so. `run-until`, the steady-state commands and `run-bngl`'s actions take no limit of their own in Python, so the command keeps it: past `--timeout` (600 s by default) it reports a `run.timeout` error, exit 5, and the process ends there, with the call stopped where it was. That holds for a program that calls `bngsim._cli.main()` itself, too: the process ends, and no `atexit` handler runs. Loading the model is not counted, and BNG2.pl, for `run-bngl`, has its own limit: `--deadline` counts both.

## Output a program can read

- With `--json`, a command prints exactly one JSON object on standard output,
  and nothing else goes there. Anything else written to standard output while
  the command works, by Python or by compiled code, goes to standard error. A
  number JSON cannot hold (NaN, an infinity) is written as the string `"nan"`,
  `"inf"` or `"-inf"`; a value JSON has no form for (a path) is written as its
  text. On Windows, compiled code that writes through a C runtime other than
  Python's is not redirected; that is not tested there.
- `--json` can come before or after the command: `bngsim --json doctor` and
  `bngsim doctor --json` are the same.
- [Compatibility between releases](compatibility.md) says which keys and exit
  codes stay the same from one release to the next.
- An error prints nothing on standard output. With `--json`, it is one JSON
  object on standard error, the same as `BngsimError.to_dict()`:

  ```json
  {
    "type": "MissingFileError",
    "code": "file.not_found",
    "message": "SBML file not found: /data/model.xml",
    "details": {"path": "/data/model.xml"},
    "remedies": [],
    "docs_url": "https://bngsim.readthedocs.io/en/latest/reference/error-codes.html#code-file-not-found",
    "notices": []
  }
  ```

  `notices` holds what a run that failed had noted before it raised. With
  `--json`, whatever else was written to standard error while the command
  worked (Python's warnings and log, the solver's own lines) is held, and
  written to standard error after a success, or put in the error object as
  `log` after a failure, so the error is the only thing there. An interrupt
  or an exit writes it out before the process stops; a process killed from
  outside, or one that crashes in compiled code, loses it. The codes
  are listed in [Error and notice codes](error-codes.md). A command line the
  command cannot take is a `UsageError` with the code `usage.invalid_argument`,
  and its `details["usage"]` is the usage line. Without `--json`, an error is a
  line of text on standard error, after the traceback when the error is not one
  BNGsim raises on purpose.

`bngsim convert` and `bngsim cache` hand their arguments to the existing
commands, which keep their own output and exit codes; their help and usage
name them as `bngsim convert TOOL` and `bngsim cache`. Give their options after
`convert TOOL` or `cache`. A wrong tool name, or an option
before `convert` or `cache`, is a usage error like any other (JSON with
`--json`); an error the tool itself reports is its own text.

## Exit codes

The exit code says what happened, so a caller can tell a refusal from a crash
without reading any text.

| code | meaning |
|---|---|
| 0 | success |
| 1 | error: the command was well formed and failed (a file that does not exist, a model that cannot be read, a package that is missing) |
| 2 | usage error: the command line is wrong (an unknown command or option, a missing or invalid argument) |
| 3 | refusal: the model holds a construct BNGsim cannot simulate faithfully. The model, not the command, has to change. |
| 4 | failed run: a run started and the solver gave up |
| 5 | timeout: a run took longer than its wall-clock limit, or the command than its `--deadline` |
| 6 | check not ok: `bngsim check` finished, and the run's answer moved when a setting changed, a changed run raised or ran out of time, the run is not converged at its own tolerance, no check asked for applies to the run, a check `--require` named did not pass, or the only check that ran judges nothing (a stochastic run's `replicates`, whose status is `info`). The report is on standard output, as for success. |
| 7 | not converged: `steady-state` finished and the solve did not converge, `steady-state-batch` finished and a row did not, or `steady-states` found no steady state. The output is on standard output, as for success, with `converged: false` (or `n_roots: 0`): the values printed are where the solve stopped, which are not the steady state. In 0.18.0, where they first shipped, they exited 0. |
