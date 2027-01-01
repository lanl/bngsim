---
summary: "Every public class, method and exception, summarized, then the full reference generated from the docstrings."
---

# API reference



## `bngsim.Model`

Factory methods:
- **`Model.load(path)`** — Load any supported file, dispatching on its suffix
  (`.ant`, `.xml`/`.sbml`, `.net`, `.bngl`); raises `ModelError` for anything else
- **`Model.from_net(path, *, table_dir=None)`** — Load from BNG `.net` file. A relative `tfun('file.tfun')` is read from `table_dir` where it is given, else from the `.net`'s own directory; `from_bngl` passes the model's directory, since the network it loads is kept in BNGsim's cache, and a network it wrote to `net_out=` loads on its own with the model's directory as `table_dir`; the run record keeps `table_dir` for `rerun()` (issue #1674)
- **`Model.from_bngl(path, *, protocol=False, bng2_pl=None, net_out=None, timeout=600, cache=True)`** — Load from BNGL `.bngl` by running `BNG2.pl generate_network` (requires `bngsim[bngl]`, or `$BNGPATH`/`$BNG2_PL`, plus `perl`). The file's experiment is **not** run: its actions before the first `generate_network` (or, without one, its first run) are applied, except file writes, and `generate_network` carries that call's own `max_iter`/`max_agg`/`max_stoich`, or BNG2.pl's defaults when a run with a network method (ode, ssa, pla, psa), or another action that generates the network, comes before it. `protocol=True` returns `(model, ProtocolSpec)` so the actions are recovered rather than discarded, and `bngsim.run_protocol` runs them. Generated networks are cached under `~/.cache/bngsim/networks` (`$BNGSIM_BNGL_CACHE_DIR`), keyed on the flattened model text and the BNG2.pl that produced it; a relative `tfun('file.tfun')` in the model is read from the model's own directory, where BNG2.pl runs, and `tfun()` in a BNGL file needs BioNetGen 2.9.5 or later; a network into which BioNetGen 2.9.5 or 2.9.6 writes a table wrongly is refused (`model.unsupported_construct`, issue #1674): two rules' functions that differ only inside `tfun()` run as one, a table put where the expression's own `0.0` was, two tables in one expression, or a table in the parameters block
- **`Model.from_antimony(path)`** — Load from Antimony `.ant` file (requires `antimony`, `python-libsbml`)
- **`Model.from_antimony_string(text)`** — Load from Antimony string
- **`Model.from_sbml(path)`** — Load from SBML `.xml` file (requires `python-libsbml`)
- **`Model.from_sbml_string(text)`** — Load from SBML XML string
- **`Model.from_biomodels(model_id, *, version=None, cache=True, refresh=False)`** — Load a BioModels entry by id, such as `"BIOMD0000000010"`. The file is checked against BioModels' published sha256 and cached in `~/.cache/bngsim/biomodels` (or `$BNGSIM_BIOMODELS_CACHE_DIR`). `refresh=True` fetches again.

Properties:
- `n_species`, `n_reactions`, `n_observables`, `n_parameters`, `n_functions`, `n_events`
- `species_names`, `param_names`, `observable_names`, `function_names`
- `analytical_jacobian_status` — `"complete"`, `"pending"` (functional rate laws not derived yet), or `"declined: <reason>"` when the model runs on the finite-difference Jacobian: the rate law and what stopped its derivation, the derivation budget, the C++ attach gate's verdict, or the environment switch. The gate's verdict names the entry it refused, with the probe state and both values — `∂f[B()]/∂[A()] is non-finite (inf) at probe 0 (the seed state) while the RHS is finite`, or `the finite-difference self-check found a trustworthy mismatch at probe 0 (the seed state) in ∂f[LX()]/∂[LX()]: analytical 0, finite-difference -10` (issue #534). The same reason is logged at INFO on the `bngsim` logger when it happens (issue #506)
- `analytical_jacobian_decline` — the same decline as a dict a census can group by: `None` while the status is `"complete"` or `"pending"`, otherwise `kind` (a stable category from `bngsim._jacobian.DECLINE_KINDS`, such as `budget`, `derivatives_too_long`, `unresolved_symbol` or the C++ gate's `fd_mismatch`) and `reason` (the status text after `declined: `). The gate's kinds also carry the fields their verdict sets (of `rxn_idx`, `per_observable`, `target_idx`, `row`, `col`, `probe`, `analytical`, `finite_difference`, `n_nonfinite` and `detail`; a field a kind does not set is absent) and the species `row` and `col` name as `row_species` / `col_species`. Group by `kind`, not by the text, whose wording changes (issue #538)
- `primary_param_names` — the model's independent **knobs**, and the list to hand an optimizer or sampler, less `frozen_params` where a model has any. `param_names` minus two classes, one per flag: `param_is_expression` (a derived `ConstantExpression`, recomputed from the primaries underneath it) and `param_is_internal` (a slot BNGsim synthesized — an SBML `_V0_<comp>`, or a function's backing slot — which `set_param` refuses to write). A constant written as arithmetic (`gamma 1/7`) is **not** in either class and is an ordinary knob (issue #227)
- `frozen_params` — the parameters that a number the model was built with was read from. For SBML (compartment sizes, `speciesReference` ids and a kinetic law's own parameters among them): a compartment size set by an `initialAssignment` or a constant assignment rule, the initial value of a species converted by the size of a compartment that is a state, a stoichiometry, a `conversionFactor`, an initial value that could not be kept symbolic, each followed down through what it reads. For a compartmental BNGL model: the volumes BNG2.pl wrote into the rate constants (each parameter a `unit_conversion=` comment names, and what a derived parameter or a function among them reads). For a `.net` or `.bngl` that `sbml_to_net` or `sbml_to_bngl` wrote: each parameter a `folded_at_load=` comment names, which is one of the SBML model's that the written network or its actions still read (issue #1792). `set_param` refuses to change one and a sensitivity column for one is refused (issues #695, #696, #711). Empty for most models

Methods:
- **`set_param(name, value)`** — Set a parameter value
- **`get_param(name)`** — Get a parameter value
- **`set_params(dict)`** — Set multiple parameters (atomic)
- **`reset()`** — Reset species to initial concentrations (= `restore_concentrations()` with no label)
- **`describe(*, limit=50)`** → `dict` — What the model is, in one call, as a JSON-serializable dict whose `str()` is a plain-text report: `source` (format, path, sha256), `counts`, `parameters`, `compartments` and each species' `compartment` and `quantity` (SBML and Antimony only; absent for `.net` and BNGL), `other_states` (a size or parameter a rule or event moves), `species_values`, `observables`, `functions`, `reactions` (for SBML, the file's, with ids, stoichiometry and kinetic laws), `events`, `time_dependence`, `jacobian`, `next_run_starts_from`, and `methods`: for `ode`, `ssa`, `psa`, `nf`, `rm` and `steady_state`, a `status` (`"ok"`, `"refused"`, `"needs_input"`, `"unavailable"`) with `reasons`, each a `code` and the message the run would raise; `forward_sensitivities` is `"refused"`, `"unavailable"` or `"undecided"`, never `"ok"`. Lists past `limit` entries are cut and `omitted` counts what each lost, and an expression keeps 200 characters; `limit=None` keeps all. For SBML and Antimony, an entry whose file gives it a display name other than its id (SBML's `name`) has it as `display_name` beside the id, which `name` stays (issue #1970); a lookup by a display name that is one element's, and no element's id, reads that element (see [Display names](../user-guide/loading-models.md#display-names)). A species or parameter whose SBML id is a word of the expression evaluator (`null`, `time`, `sin`) is held as `_ant_<id>`: its entry has the file's `id` beside that `name`, the load logs a warning naming it, and a lookup by name takes either (issue #2157; see [Ids the model renames](../user-guide/loading-models.md#ids-the-model-renames)). Runs nothing, compiles nothing, changes nothing (issue #1705). See [What a loaded model is](../user-guide/loading-models.md)
- **`clone()`** — Deep copy for parallel workers, and the only way to get an independent `Model`. All of a model's state lives behind one handle into the compiled extension, so `copy.copy(model)` would share it — a write through the "copy" would change the original, which would then simulate differently with nothing raised. Both `copy.copy` and `copy.deepcopy` therefore refuse and name this method (issue #643). Same for a `Simulator`: build a second one over `model.clone()`. A `Result` does still shallow-copy, having no setter to write through
- **`save_concentrations(label=None)`** — Snapshot current concentrations. No label rebases the default slot (`reset()` returns here); a `label` stores a named snapshot (BNG `saveConcentrations("name")`), and multiple named states coexist.
- **`restore_concentrations(label=None)`** — Restore a snapshot; no label restores the default slot, a `label` restores that named state (BNG `resetConcentrations("name")`)
- **`has_saved_concentrations(label=None)`** — Whether a named snapshot (or, with no label, any) exists
- `saved_concentration_labels` — Sorted names of saved named snapshots
- **`set_concentration(name, value)`** — Set a single species concentration. A fixed species can be named with its `$` or without it (`"$X(a)"` or `"X(a)"`, `"@c::$X()"` or `"@c::X()"`), as BNG2.pl's `setConcentration` takes either: the model's `species_names` drop the `$` the `.net` writes. A name that writes a species another way than `species_names` does finds it, as BNG2.pl's `setConcentration` does: components or molecules in another order (`"B(a!1).A(y,x!1)"` for `A(x!1,y).B(a!1)`), other bond labels, a compartment as `"@c:A()"` or `"A()@c"`, and a bare `"C"` for a molecule with no components (in a model with compartments, with its compartment: `"@c:C"`). It has to be the whole species: with a component or a state left out, or a wildcard, it names none. On a state a sensitivity run advanced, it keeps the `dx/dθ` that run left for `run(carry_sensitivities=True)` and replaces only this species' row, with the row `declare_ic_sensitivity` gives after it (issue #1950). Where no row is declared, the carried run raises: a number may be a dose, whose row is 0, a value computed from a parameter, or an increment of the carried state, whose row is the carried one (issue #2194). A new value for a species an assignment rule defines raises `ModelError` (`species.rule_defined`): the run computes it from the rule and would discard the write. The value it holds is accepted, and `set_state` puts a whole state back. One shape is written: in a hand-written network, a fixed species that shares its name with a function or a group and is a reactant, whose slot the reaction's rate is taken times; the write lasts one run, which ends with the rule's value in the slot
- **`add_concentration(name, amount)`** — Add `amount` to a species' concentration (BNG `addConcentration`), named as for `set_concentration`. The species keeps its forward-sensitivity row: its carried `dx/dθ` row on a state a sensitivity run advanced, or the row its initial condition gives on a model no run has moved (issue #2194). A non-zero amount for a species an assignment rule defines raises as `set_concentration` does
- **`get_concentration(name)`** — Get a single species concentration, named the same way
- **`pure_sink_species()`** → `list[str]` — write-only accumulator species: a product of ≥1 reaction, a reactant of none, read by no other species' derivative, and not `$`-fixed. These put a structural floor under `||f(y)||_2/n` (issue #74)
- **`is_pure_sink()`** → `ndarray (n_species,) of bool` — the array form, so `mask=~model.is_pure_sink()`
- **`declare_ic_sensitivity({species: {param: d_ic_d_param}})`** — Declare `∂x_k(0)/∂θ` for an initial condition your own code assigns (issue #111). A declared species' row is taken as **fully specified**: parameters not named get `0.0`, so it *replaces* the model's parameter-graph row rather than adding to it
- **`effective_ic_sensitivity(params=None)`** → `dict[str, dict[str, float]]` — the reader paired with the writer above: `{species: {param: ∂x(0)/∂θ}}`, the initial-condition seeding a run from this state would use, after the #113 retirement and the #111 overlay. Answers from model structure alone — **no integration, no simulation** — so a fitting frontend can build its gradient routing once at setup. Keys are the ids `sensitivity_params=` accepts (a #147-lowered compound `<initialAssignment>` reports the original symbols, never the synthetic `_ic_<species>` carrier). A **present** entry valued `0.0` means *seeded, coefficient zero at this state*; an **absent** entry means *no seeding path* — the two are different answers. Needed because `output_sensitivities(axis="parameter")` is a total derivative that already contains this matrix times the `ic` axis (GH #155)
- **`add_table_function(name, *, file, times, values, index, method)`** — Give a table function the model declares new data, in place, over the same index and keeping its method unless `method` is given; every engine reads it from then on. A plain function's name raises `ModelError`; a new name adds a table nothing reads, with a warning (issue #772)
- `n_table_functions`, `table_function_names` — TFUN introspection

Evaluators (issue #523; see [Model evaluators](../user-guide/evaluators.md)). Each takes a state `y` of length `n_species` in `species_names` order, reads the live parameters, and leaves the stored concentrations alone:
- **`rhs(y, t=0.0)`** → `ndarray (n_species,)` — `dy/dt` at `(t, y)`: the interpreted RHS the CVODE callback evaluates, with its observable/function refresh run at `y`
- **`jacobian(y, t=0.0, *, sparse=False)`** → `JacobianMatrix` or `scipy.sparse.csc_array` — `∂f/∂y`, `J[i, j] = ∂f_i/∂x_j`; closed form when it covers every reaction, else the steady-state solver's difference quotient, and `.source` says which (`"analytical"` / `"finite-difference"`). A difference quotient whose step decides an entry (it moves by more than 1e-4 of itself, 1e-10 of its column's largest at least, when the column is taken again at the species' own step or at half the first) raises `SimulationError` (issue #1002). `sparse=True` uses the model's structural pattern
- **`propensities(y, t=0.0)`** → `ndarray (n_reactions,)` — every reaction's SSA propensity in the SSA volume convention (falling factorial for a repeated reactant, times the compartment volume), after the SSA loop's own observable refresh at `y`
- **`stoichiometry_matrix(*, sparse=False)`** → `ndarray (n_species, n_reactions)` or `csc_array` — net coefficients, 0-based; a `$`-fixed species has a zero row. The matrix `conservation_laws` was row-reduced from, so `L @ S == 0` (except in an SBML model with a reaction between compartments of different size, whose laws carry the sizes: `L @ rhs(y) == 0`)

## `bngsim.JacobianMatrix`

The dense return of `Model.jacobian`: a float64 `ndarray` subclass with one extra attribute, **`source`** — `"analytical"` or `"finite-difference"`. Behaves as an ordinary array otherwise.

## `bngsim.Simulator`

Constructor:
- **`Simulator(model, method="ode", *, jacobian, codegen, net_path, sensitivity_params, poplevel, xml_path, gml)`**

  `method`: `"ode"`, `"ssa"`, `"psa"`, `"nf"`, `"nf_reject"`, `"nfsim"`,
  `"nf_exact"`, `"rulemonkey"`, `"rm"` (and aliases)

  ODE-specific kwargs: `jacobian` (`"auto"`, `"analytical"`, `"fd"`,
  `"jax"`), `codegen` (bool or `None`), `sensitivity_params` (list[str])

  `codegen=True` compiles the model as built, whatever it was loaded from;
  `None` (the default) compiles every model, or those of at least
  `BNGSIM_CODEGEN_THRESHOLD` species where that is set (`256` was the default
  through 0.19). `jacobian="jax"` differentiates a JAX RHS built from the model; a
  model it does not implement (a compartment size that is a parameter, as in
  every SBML model, amount-valued species, rate rules, `rateOf`, table
  functions) is refused with the construct named. `net_path` is deprecated and
  ignored.

  PSA: `poplevel` (float, required). Accepts `.net`, SBML, and Antimony
  models (same dispatch as SSA, sharing the `validate_for_ssa` gate).
  NFsim/RuleMonkey: `xml_path` (str, required), `gml` (int).

Simulation:
- **`run(t_span, n_points, *, seed, rtol, atol, max_steps, timeout, steady_state, steady_state_tol, carry_sensitivities, start, record, max_sim_steps, stop_if, output_step_interval)`** → `Result` — starts from the model's live state, where the last run ended. `start="initial"` resets the model first; `start="live"` continues with no warning; the default warns (`LiveStartWarning`) where the run starts before the time the last run ended at, from exactly the state it left (issue #1701). `record="species"` (ODE only) keeps the time and the species, with `observables` and `expressions` empty, and skips evaluating them at each row of a run the solver takes through no switch (no events, sensitivities, switch in the functions or rules it stops at, crossing stop or JAX Jacobian), unless the run reads them itself (an assignment rule's species, a compartment whose size changes, a stop condition); the default, `"all"`, records them (issue #2164). `max_sim_steps=N` (SSA and PSA only) caps the reactions the run fires, as BNG2.pl's `max_sim_steps` does: the run that reaches it returns without raising, `Result.ended_by` reads `"max_sim_steps"`, the last row is at the last firing's time, the model is left there, and with the same seed the rows at the grid's times are those of the run without the cap. `None` sets no cap; a value must be a whole number of 1 or more; refused with a stop condition registered, and not taken by `run_batch`, `run_replicates` or `parameter_scan` (issue #2352). `stop_if="A_tot >= 100"` (SSA and PSA only) ends the run where a BNGL expression over the observables, parameters, functions and `time()` holds, as BNG2.pl's `stop_if` does: it is asked once before the first firing and then after each firing, not between firings; the run returns without raising, `Result.ended_by` reads `"stop_if"`, the last row is at that firing's time (the first row alone where it held at the start), the model is left there, and with the same seed the rows before it are those of the run without it. `None` sets no condition; refused with a stop condition registered or on a model with a concentration species in a compartment whose size moves during the run (issue #1464), and not taken by the batch calls (issue #2352). `output_step_interval=N` (SSA and PSA) writes a row every N firings, counted from the start of the run (a scaled firing in PSA), as BNG2.pl's `output_step_interval` does (`run_network -I`): each at its firing's time, holding the state after it, between the rows at the grid's times, so the result has `Result.n_times` rows and not `n_points` (`Result.ssa_diagnostics["n_output_step_rows"]` of them at firings); with the same seed the rows at the grid's times are those of the run without it. The firing a cap or a `stop_if` ends the run at has its one last row; with `sample_times` inside a `t_span` all the firings' rows are in the result, before the first sample time and after the last too. `None` writes the grid's rows alone; a whole number of 1 or more; refused with a stop condition registered, and not taken by the batch calls (issue #2352)
- **`run_batch(t_span, n_points, *, params, seed, num_processors, squeeze, timeout, steady_state, steady_state_tol)`** → `list[Result]` or `Result` — clones + resets each point to the `.net` seed
- **`parameter_scan(parameter, par_scan_vals=None, *, par_min, par_max, n_scan_pts, log_scale, t_span, n_points, reset_conc=True, reset_to=None, on_point=None, seed, squeeze, …)`** → `list[Result]` or `Result` — BNG `parameter_scan`. With `reset_conc=True`, each point resets to the state *at scan invocation* (or to the named snapshot `reset_to`), not the seed — so a pre-equilibrate → intervene → scan protocol carries its post-intervention state. `on_point(model, value)` applies coupled `setConcentration` overrides that track the scanned value.
- **`bifurcate(parameter, par_scan_vals=None, *, …)`** → `list[Result]` or `Result` — continuation scan (`reset_conc=0`): each point continues from the previous point's end-state
- **`compute_all_sensitivities(t_span, n_points, *, sample_times, params, chunk_size, n_workers, rtol, atol, max_steps)`** → `Result` with full sensitivity tensor; `sample_times` as in `run()`

`timeout` is a wall-clock budget in seconds (or `None` to disable, the default).
When the budget is exceeded, `run` / `run_batch` raise
`bngsim.SimulationTimeout` (a typed `BngsimError`) carrying `timeout`
(the configured limit) and `elapsed` (actual wall-clock time at the trip).
Supported on every backend (ODE, SSA, PSA, NFsim, RuleMonkey). ODE reads
the budget at each output point and, inside the solver, every 256
right-hand-side evaluations. NFsim and RuleMonkey poll it at a coarser
granularity than ODE/SSA/PSA (between `stepTo()` output points for NFsim;
every ~1024 SSA events for RuleMonkey, via its upstream cancellation hook),
so the surfaced elapsed time may overshoot the budget by one such interval.

Interactive:
- **`run_until(t, *, n_points, seed)`** → `Result`
- **`intervene(params)`** — Change parameters mid-simulation
- **`save_concentrations(label=None)`** / **`restore_concentrations(label=None)`** — Snapshot / restore the model's concentrations by name (delegates to `Model`); pair with `parameter_scan(reset_to=label)` for a preincubate → save → scan protocol
- **`snapshot()`** → `dict` — Save state
- **`restore(snapshot)`** — Restore state
- **`get_state()`** → `ndarray` / **`set_state(state, *, time=None)`** — Bulk species vector; `time=` also sets `current_time`, so a step can be redone from a saved state and time without `restore`'s backend rebuild ([rolling a step back](../user-guide/simulation.md#rolling-a-step-back))
- **`set_time(t)`** — Set `current_time` (finite, else `ValueError`); the next `run_until` integrates from there

Stop conditions:
- **`add_stop_condition(condition, *, label)`** — `str` expression or `callable`. An ODE, SSA or PSA run asks an expression at each sample and ends at the first it holds at, the model left at that sample's state and time; an ODE run ends where a comparison (`lhs < rhs`, `<=`, `>`, `>=`) or a number starts to hold, at the crossing; a callable, an expression reading a species reported after the run (an assignment-rule target, a species in a compartment that resizes) and a network-free run are asked of the whole result, which is then cut (issue #2018). An ODE run is also asked at the time of each event, dose and switch between two samples, of the state after it (issue #2489). Where several hold at a sample, the one added first names it. `run` raises `StopConditionMet` with the result cut at the first sample a condition holds at; `run_batch`, `run_replicates` and `parameter_scan` return each row that meets one cut there, with `Result.stop_condition` set, and refuse `squeeze=True` while one is registered (issue #1369). An expression reads the observables, a species by its name with `(` and `)` written as `_`, and `t`/`time`; a name it cannot read, `^` or a tuple is refused with `ValueError` where it is added (issue #1509)
- **`clear_stop_conditions()`**

Steady-state (`method` ∈ `"integration"` (default), `"newton"`, `"kinsol"` alias):
- **`steady_state(*, tol, max_time, method, rtol, atol, max_steps, sensitivity_params, mask)`** → `SteadyStateResult`. Under the default `criterion="scaled"` a scalar `atol` (the call's, `set_tolerances`', or the default 1e-8) is a ceiling per species, as in `run`, with a floor at double precision's resolution beside the largest species, so `atol=1e-8` is the same solve as none; `ExactAtol` holds every species to the number, and under `criterion="residual"` a scalar is used as given
- **`steady_state_batch(params=None, *, states, tol, max_time, method, rtol, atol, max_steps, n_workers, mask, newton_burst)`** → `list[SteadyStateResult]`. Without `states`, every entry starts from the model's initial conditions (`Model.reset`), as `run_batch`'s points do, and the batch warns where the current state differs from them (issue #1521). `states` starts each entry from a state of its own, paired row by row with `params`; `newton_burst=False` with `method="newton"` solves from that state with no integration burst and reports an unstable root instead of rejecting it (issue #524)
- **`steady_states(*, n_starts, seed, upper, decades, dedupe_rtol, tol, n_workers, mask)`** → `SteadyStates`: every steady state multistart Newton finds from starts sampled on the conservation manifold, each with its stability (issue #524). See the user guide's steady-state page
- Both raise `SimulationError` for a model with an event, or one that reads the time (issue #710): the solvers read the right-hand side at `t = 0` and fire no event. `run(steady_state=True)` integrates such a model to the end of its span and does not stop early.

  `mask` (issue #74): which species enter the convergence norm — a boolean array of length `n_species`, or the species names to keep. Default `None` tests every species (BNG2.pl parity). It also restricts the KINSOL unknown set and the `dY_ss/dp` system to the same subspace; excluded species get a NaN `dY_ss/dp` row. See `Model.is_pure_sink()`.

Configuration:
- **`set_tolerances(rtol, atol)`** — ODE solver tolerances
- **`set_max_steps(max_steps)`** — Max internal solver steps
- **`auto_atol(*, rtol=None, floor=None)`** → `ndarray` — derive a per-species absolute tolerance from the model's **current** state, `rtol * max(|y_i|, floor)` (issue #196). For a tolerance that is a constant of the model rather than of the point being integrated, use `bngsim.derive_atol` below.

Every `atol` above takes a float, `bngsim.ExactAtol(value)` (exact,
`CVodeSStolerances`), a sequence of
`n_species` values ordered like `model.species_names` (per-species,
`CVodeSVtolerances`), or `"auto"` (derive one — see `auto_atol`). `run`,
`run_batch`, `parameter_scan` and `compute_all_sensitivities` read a float as a
per-species ceiling, `min(atol, rtol * max(|x_i(0)|, floor))` (issue #1420; the
[solver guide](../user-guide/solvers.md#the-default-tolerances-and-models-in-small-units)
defines the floor), except where sensitivities run on CVODES' difference quotient,
which keeps the scalar; `steady_state` holds a float you pass exactly. A wrong-length
vector raises `ValueError` rather than broadcasting. Multi-point calls resolve it
once, so every point of a batch or scan shares one tolerance. See the
[solver guide](../user-guide/solvers.md#per-species-absolute-tolerance).

Properties:
- `method`, `model`, `current_time`
- `has_analytic_sens_rhs` (bool) and `sens_rhs_decline_reason` (`str | None`,
  issue #438) — whether a forward-sensitivity run on this Simulator uses BNGsim's
  analytic `∂f/∂p` or CVODES' internal difference quotient, and why not when it
  does not. A property of the (build, model) pair rather than of the build, so no
  `capabilities()` key can answer it. Ask a Simulator built for a sensitivity run:
  a plain one carries no analytic `∂f/∂p` because nobody asked for one, which is
  not a decline. See the
  [PyBNF guide](../user-guide/pybnf.md#ask-each-model-whether-its-gradient-is-analytic).

## `bngsim.NfsimSession`

Stateful NFsim session API for multi-action workflows where parameters or live
particle counts are changed between simulation segments.

Constructor:
- **`NfsimSession(xml_path, *, molecule_limit)`** — Create an NFsim session from
  a BNGL-generated NFsim XML file

Session control:
- **`initialize(seed)`** — Initialize the live NFsim system
- **`simulate(t_start, t_end, *, n_points, timeout)`** → `Result` —
  `timeout` is a wall-clock budget in seconds (`None` disables, the
  default). Checked between `stepTo()` output points; on overrun raises
  `bngsim.SimulationTimeout` and the session must be destroyed before
  reuse.
- **`destroy()`** — Release the live NFsim session

Parameters:
- **`set_param(name, value)`** — Set a parameter before initialization
- **`get_parameter(name)`** — Evaluate a parameter in the live session

Live counts:
- **`get_molecule_count(mol_type)`** — Count all live molecules of a type
- **`add_molecules(mol_type, count)`** — Add default unbound molecules
- **`get_species_count(pattern)`** — Count an exact single-molecule BNGL species
- **`add_species(pattern, count)`** — Add exact single-molecule species instances
- **`remove_species(pattern, count)`** — Remove exact single-molecule species instances
- **`set_species_count(pattern, count)`** — Set the exact species count by adding
  or removing instances

Species count mutation currently supports exact, unbound, single-molecule BNGL
patterns such as `"X(p~0,y)"`, `"L(r)"`, and `"TNF()"`. Patterns must list every
component and specify every stateful component state. Multi-molecule complex
patterns fail with a clear `SimulationError`.

Saved states (in-process):
- **`save_concentrations(label=None)`** — Snapshot the live molecular state
  (counts, component states, bonds). An optional `label` names it (BNG
  `saveConcentrations("name")`).
- **`restore_concentrations(label=None)`** — Rewind to the snapshot; a `label`
  must match the currently-held one.
- **`has_saved_concentrations(label=None)`** — Whether a (named) snapshot is held.

  The NFsim backend keeps a **single** in-session snapshot, so each save
  overwrites the previous one; the label lets a mismatched restore fail loudly.
  The network-based `Model` supports true multi-slot named states.

## `bngsim.RuleMonkeySession`

Stateful RuleMonkey session API for exact network-free workflows where
parameters or live particle counts are changed between simulation segments.

Constructor:
- **`RuleMonkeySession(xml_path, *, molecule_limit, block_same_complex_binding)`** —
  Create a RuleMonkey session from a BNGL-generated NFsim XML file.
  `block_same_complex_binding` is `True` and can be left out; `False` raises a
  `UsageError`

Session control:
- **`initialize(seed, t_start=None)`** — Initialize the live RuleMonkey system
  with the seed state at `t_start` on the model's clock (`current_time` reads
  it). Left `None`, the clock starts at 0, and for a model that reads the clock
  the first `simulate` moves the seed state to its own start if nothing has
  moved the session first (issue #1022)
- **`simulate(t_start, t_end, *, n_points, timeout)`** → `Result` —
  `timeout` is a wall-clock budget in seconds (`None` disables, the
  default). Polled by upstream every ~1024 SSA events; on overrun raises
  `bngsim.SimulationTimeout` and the session must be destroyed before
  reuse. A segment that starts at `current_time` runs on the session clock,
  which is model time. One that starts elsewhere continues from
  `current_time` and is labeled with the times asked for; for a model that
  reads the clock (`time()` or a table function indexed by time) that raises
  `SimulationError`. `solver_stats["n_steps"]` counts the events since
  `initialize`, as an `NfsimSession`'s does.
- **`step_to(time, *, timeout)`** — Advance to `time` on the model's clock
  without recording output; honors the same `timeout` semantics as
  `simulate(...)`.
- **`destroy()`** — Release the live RuleMonkey session

Every time a session takes or reports (`current_time`, the clock read through
`evaluate`, a `save_state` snapshot) is model time. A model that reads the
clock in its functions has its events placed on time elapsed since the
session's start, which keeps a late start's waiting times (issue #1063).

Parameters and counts:
- **`set_param(name, value)`** — Set a parameter, before or after initialization.
  After it, the live pool is kept and the value holds from `current_time` on: the
  session saves its state, takes the value and loads the state back, since
  RuleMonkey takes a parameter only while no session is live (issue #1482). The
  seed amounts are kept too, until the next `initialize()`: a
  fixed (`$`) species stays at the count it has (issue #2193).
  Refused, with nothing set, if the value is NaN, makes a parameter NaN, or
  reaches a derived parameter RuleMonkey cannot evaluate, or whose expression
  does not give it the XML's own number
- **`set_params(values)`** — Set several parameters from a mapping of names to
  values as one change, before or after initialization, in the same way. The
  parameters derived from them are checked once, on the result, so a valid
  point is not refused on the way there, as one `set_param` at a time can be
  where `d = sqrt(b - a)` and a moves before b (issue #1788). Refused, with
  nothing set, if a name is unknown, or the values make a parameter NaN or
  reach one RuleMonkey cannot evaluate or work out. A parameter set in the same
  call is what you set it to, and is not refused, though one worked out from it can
  be: set that one as well
- **`clear_param_overrides()`** — Clear parameter overrides, before or after
  initialization, in the same way
- **`get_parameter(name)`** — Evaluate a parameter from XML plus overrides
- **`get_molecule_count(mol_type)`** — Count all live molecules of a type
- **`add_molecules(mol_type, count)`** — Add default unbound molecules. This
  and the other edits (`add_species`, `remove_species`, `set_species_count`)
  raise a `SimulationError` if a rate becomes negative or not finite, and the
  session then has to be initialized again
- **`get_observable_names()`** — Return observable names from the XML
- **`get_observable_values()`** — Return current observable values

## `bngsim.Result`

Properties:
- **`time`** — `ndarray (n_times,)`
- **`species`** — `ndarray (n_times, n_species)` with named access (e.g. `result.species["A()"]`, `result.species[-1, "A()"]`; an array numpy derives from it carries no names)
- **`state`** — `ndarray (n_times, n_state)`: the full integrator state, unprojected and unremapped, in `Model.species_names` order — the rows `Model.rhs` / `Model.jacobian` take. Wider than `species` on an SBML model whose event assigns a parameter or compartment; the stored rather than the reported value where a species column is remapped after the solve. Solve results only (issue #508)
- **`state_names`** — `list[str]` column names of `state` (= the producing model's `species_names`)
- **`observables`** — `ndarray (n_times, n_obs)` with named access (e.g. `result.observables["A_tot"]`)
- **`expressions`** — `ndarray (n_times, n_expr)` with named access
- **`sensitivities`** — `ndarray (n_times, n_species, n_params)` forward sensitivity tensor
- **`has_sensitivities`** — `bool`
- **`sensitivity_params`** — `list[str]` parameter names for sensitivity
- **`one_sided_sensitivities`** — `list[tuple[float, dict[str, str]]]` — one `(t, {parameter: "increasing" | "decreasing"})` entry for each instant at which the run sits on a kink, with the direction each listed column is the derivative for, always `"increasing"` but on `switches="live"`; a column of `sensitivities_ic` is listed by its species; empty for nearly every run (GH #1822)
- **`ic_sensitivity_seed`** — `dict[str, dict[str, float]] | None` — the per-run record of the same matrix `Model.effective_ic_sensitivity()` reports: what CVODES was actually seeded with *for this run*. Use the `Model` accessor to build routing at setup; use this to see what a particular run used, which is the only correct answer for a batch/scan over a nonlinear derived IC (`Rtot = R0*scale`), where the coefficients move per point. `{}` = nothing seeds; `None` = not recorded (no parameter sensitivities, non-ODE, an older HDF5 file, a squeezed batch whose rows disagreed, or a `carry_sensitivities=True` phase, where the engine seeds from the prior phase's `dx/dθ` and discards these rows — GH #210/#81)
- **`dataframe`** — `pandas.DataFrame` (requires pandas)
- **`xr`** — AMICI-style xarray accessor; `result.xr.species`, `.observables`, `.expressions`, `.sensitivities`, `.sensitivities_ic` return labeled `xarray.DataArray`s with `time`/`state`/`observable`/`expression`/`parameter`/`ic_state` coords (requires xarray)
- **`solver_stats`** — `dict` with solver diagnostics
- **`stop_condition`** — `str | None`: the label (else the expression) of the stop condition the result was cut at, `None` where none was met (issue #1369)
- **`ended_by`** — `str | None`: `"max_sim_steps"` where an SSA or PSA run reached the cap on its firings (`run(max_sim_steps=)`) and ended at its last firing, whose time the last row is at; `"stop_if"` where the run's `stop_if` held, after a firing (the last row at its time) or before the first (the first row alone); `None` for a run that went to the end of its span (issue #2352)
- **`started_from`** — `"initial" | "live" | None`: whether the run started from the model's initial conditions (the state `Model.reset()` restores) or from another state, such as the end of an earlier run; `None` where nothing recorded it (an older HDF5 file, a stack whose rows disagree) (issue #1701)
- **`start_state_sha256`** — `str | None`: the SHA-256 of the state vector the run started from, as little-endian float64 bytes in `Model.species_names` order, with `-0.0` read as `0.0` and every NaN as one NaN; two runs with the same digest started from the same values (issue #1701)
- **`record`** — `dict`, JSON-serializable: what the numbers are and how the run went (issue #1703). `columns`: each species and observable column's `quantity` (`"concentration"`, an amount over its compartment's size; `"amount"`; `"count"`, molecules; `None` where the model does not say, as for a `.net` model under ODE) and `compartment`, and each compartment's `size` for the run and SBML `units`; `time`: the time unit; `run`: method, the times asked for, `start`, `started_from` and the `start_state` vector, `concentrations_set` (the species the caller set in that start with `set_concentration` to a value of their own, with their values: `{}` for none, `None` for a start of another history, such as the end of an earlier run or a `set_state`, issue #2014; a species set to the value its initial condition gives still follows it and is not listed, until `save_concentrations()` makes it a number of the baseline, issue #2120), the `parameters` at the start, `seed`, `rtol`, `atol` as given and as the solver was given it (`scalar`, `per_species`, `tracking_decades`), `max_steps`, PSA's `poplevel`, a network-free run's `xml` file and hash, the stop conditions, `wall_time_s`; `backend`: `rhs` (`"interpreted"`, `"cc"`, `"mir"`), `jacobian` as used and whether the analytical attempt was retried on a difference quotient, `linear_solver` by name and as requested, `klu_ordering`, the ordering KLU used (`None` where the solver was not KLU), and `klu_ordering_requested`, the Simulator's `klu_ordering=` (issue #2306), `sensitivity_rhs`, SSA `propensities`; `run` also holds `parameters_pinned` (derived parameters a `set_param` pinned to a number), `start_carry`, the event state the run started from (pending delayed executions, trigger truth, the switches' thresholds the run was sliding along or had just left, whether the state is SSA counts), `declared_ic_sensitivity`, `strict_ssa`, `reaction_stats`, `record` (the run's `record=`, issue #2164), `switches` (the Simulator's `switches=`, whose engine a rerun uses again) and a rerun's `rerun_of`; `backend.rhs_requested` is the Simulator's `codegen=`; `model`: the source file's format, path and sha256, `edits`, the calls that changed the model after its load (`add_table_function`), `tables_sha256`, a hash of its table data, and `table_dir`, where `from_net` was given one (issue #1674); `software`: version and build commit; `rows_differ`: a stack's paths whose `None` means its rows differ; `row_seeds`: a stack's seed of each row, which tells replicates from a draw counted twice (issue #2017); `notices`. Recorded by `run` and the calls made of it (`run_until`, `parameter_scan`, `bifurcate`, a protocol's simulate actions), `run_batch` and `run_replicates`; `None` parts elsewhere (`compute_all_sensitivities`, which has notices, a network-free session, an older HDF5 file). `summary()` carries it without the start vector, `to_xarray()` as a JSON attribute, `save` keeps it all
- **`notices`** — `list[dict]`: each warning, fallback and solver complaint of the call that made the result, `{category, code, message}`, recorded whatever a warnings filter or logging level let through; `code` is stable across releases (`"jacobian.difference_quotient_retry"`, `"atol.below_scale"`, ...); {ref}`notice-codes` lists each with what to do about it. A batch's notice about every row is on each row; one about some rows, on those. What the `Simulator` said when built is on each result of its runs, and a result with sensitivities computed by CVODES' difference quotient says why the analytic right-hand side was declined (issue #2410); SUNDIALS' own lines on standard error are not (issue #1703)
- **`custom_attrs`** — `dict` for user metadata
- `n_times`, `n_species`, `n_observables`, `n_expressions`
- `species_names`, `observable_names`, `expression_names`

Methods:
- **`rerun(**changes)`** → `Result` — make the run this result records again (issue #1703): the model built from its recorded source (the file, whose sha256 must still match, the text a string load kept, or the calls a `ModelBuilder` took, issue #2013), the parameters, start state and event state the run started from, the method, seed, sample times, tolerances as applied and the code that ran, on a fresh model; the model the run used is neither read nor changed. An ODE run comes back bit for bit, a stochastic one too on the same build. `changes` are `run()`/`Simulator()` keywords (`t_span`, `n_points`, `sample_times`, `seed`, `rtol`, `atol`, `max_steps`, `max_step`, `timeout`, `steady_state`, `steady_state_tol`, `method`, `poplevel`, `jacobian`, `codegen`, `max_sim_steps` (an SSA or PSA run's cap, `None` for none, issue #2352), `output_step_interval` (such a run's rows at its firings, `None` for none, issue #2352), and `linear_solver`: `"dense"`, `"klu"` or `"auto"`, an ODE run's, set through the Simulator's force flags: `"klu"` runs dense on a build without KLU or with a JAX Jacobian, with a `rerun.different_backend` notice, and raises `SparseJacobianUnavailableError` for a model with no sparse Jacobian for KLU), each changing that setting and keeping the rest (new `sample_times` are reported from a run from the recorded start to the last of them, and one before the run's start is refused unless `t_span` is given too: issue #2012); the new record's `run.rerun_of` names the record repeated (`record_sha256`) and what `changed`. Refuses with a code where the record cannot promise the same run: `rerun.not_recorded`, `rerun.unsupported` (a stack, a network-free run, stop conditions, carried or declared sensitivities, a model changed after its load), `rerun.model_changed` (the file's hash, or the rebuilt model's table data, parameters or species), `rerun.model_missing`; a model loaded from a string keeps its text for this, and `save` writes it into the file; another build or other code runs, with a `rerun.different_build` or `rerun.different_backend` notice
- **`check(checks=None, *, require=None, budget=None, replicates=None)`** → `dict` — make the run again with one setting changed and say whether the answer moved (issue #1707); each check is a `rerun()` from the run's own start on a fresh model, and a disagreement is reported, not raised. `checks=None` runs `tolerance` and `grid` for an ODE run (`replicates` for a stochastic one); `"all"` adds `jacobian` (difference quotient), `linear_solver` (dense for a run on KLU, KLU for a dense one; `skip` with the reason where KLU cannot run the model), `backend` (compiled against interpreted) and `second_engine` (libRoadRunner, where installed: `bngsim[roadrunner]`, for an SBML or Antimony model run from its initial state, or from it with species set by `set_concentration`, over a time span, from a file unchanged since the load; a parameter the run changed is given to libRoadRunner where it is a global parameter of the file that no rule and no initial assignment sets, and so are its sample times and each set species' start, where the file does not declare it constant, no rule sets it, its compartment's size is a constant of the file and the file has no events, which the verdict's `applied` names; a start written any other way, as the end of another run, is a skip, issue #2014). A run that computed forward sensitivities also gets `sensitivity` and `sensitivity_fd` (central difference quotients of the trajectories, the one default check that does not rerun the sensitivity code, issue #2010) by default, and under `"all"` `sensitivity_second_engine` (the sensitivities against AMICI's, where AMICI is installed, for a model `second_engine` could run with no event and no switch in its math: AMICI at a tenth of the run's tolerance is the reference, and its move from the run's tolerance is each series' drift where it is the larger; a series it moves past 1e-3 of its peak on is judged against AMICI at a hundredth instead (`n_judged_deeper`), and not judged where AMICI moves past that there too (`no_reference`); a diff is the reading's only where it holds as large a decade tighter with both engines converged; issue #1923). Every comparison is species by species on each species' own scale, past the atol the run applied to it: `tolerance` fails when a species moves by more than 1e-3 of its peak at `rtol/10`, `atol/10` (a species past that on its peak at the run's points is judged again, each point on the larger of that peak and the largest value the species reaches beside it on the grid check's run at 8x the points, so one whose points fall on its zeros, or the first point after a fast transient the points miss, is judged on the scale it moves on, and a spike between two points excuses only those two; the report's `n_between` counts such columns and `next` says to rerun with more points; a spike in every interval excuses every point, and a column zero at every one of the 8x points is not seen; issue #1926); a path fails when a converged species differs by more than `max(min(1e3·(atol_j + rtol·peak_j), max(0.01·peak_j, atol_j)), 100·atol_j, 10·d_j)`, `d_j` its own move at the tighter tolerance, or half its move at twice the tolerance where that run is finite and converged; a species not converged at the run's tolerance, or within 100 times its atol of zero where that atol exceeds `rtol·peak_j`, at the run's points and between them on the grid check's run (not resolved by the run, and named in `not_resolved`; one near zero only at its points, and past 100 atol between them, is resolved, and at each point a difference counts only past 100 atol, over the larger of 100 atol and what it reaches beside that point, issue #1974; where the budget runs out before that run, `tolerance` is a `timeout` that names such columns as not judged), is judged on the run's whole scale alone (the allowance of a species at the largest peak and atol: noise near zero passes, a departure as large as the run's species does not; issue #1887), and a run not converged at its own tolerance (`converged: false`) is never `ok` (the differential harness's factors, issue #1257). A steady-state run compares the state it stopped at. `replicates` reports, for each observable at the last time, the reruns' mean, standard deviation and standard error, and `z`, the run's distance from the mean in one draw's standard deviations (`sd·sqrt(1 + 1/n)`), and judges nothing: its status is `info`, neither a pass nor a failure, so a stochastic run's report is never `ok`. `replicates=` is the number of reruns (default 10). A stack of replicates of one stochastic run (`run_replicates(..., squeeze=True)`: rows whose seeds all differ, and that differ in nothing else that changes a draw) is checked as one, with no rerun and no `replicates=` (issue #2017): its `replicates` check gives, at each output time (`time`), each observable's `mean` over the rows, the mean's standard error `se` (the sample standard deviation over `sqrt(n)`) and `n`, the rows finite there, and at the last time `mean_last`, `sd_last`, `se_last`, `n_last` and `relative_se_last`; its `value` is the largest `relative_se_last`, and `next` says how many replicates would bring that under 1%. JSON-ready; `str()` is a plain-text form. Keys: `check_version`, `ok`, `independent` (whether `second_engine` or `sensitivity_second_engine` passed: the only checks that compare bngsim with another simulator, the one of the trajectory and the other of the sensitivities), `required` and `required_not_passed`, `method`, `stochastic`, `n_runs` (a stack's number of replicates, else `None`), `rtol`, `atol`, `drift`, `bound`, `converged`, `n_not_resolved`, `not_resolved`, `n_between`, `checks` (each `name`, `status` of `pass`/`diff`/`skip`/`unsupported`/`exception`/`no_base`/`timeout`/`info`, `value`, `worst_column`, `changed`, `note`, and for the two engine checks, where they pass or find a diff, `applied`: the run's `parameters` that are not the file's, the `concentrations` the caller set in its start and its `sample_times`, which the other engine ran at), `n_pass`, `n_diff`, `n_info` (checks that judged nothing), `next`. `ok` says that nothing which ran moved the answer, not that every check ran: a `skip` or `unsupported` check leaves it True, and an `ok` report with one names it, its reason and whether another simulator checked the run in `next` (issue #2009). `require=` names the checks the report must have passed to be `ok`: they are run whether `checks` names them or not, a required check that did not pass makes it not `ok` — a `diff` is a finding, which `next` gives as it does any, and one that is `skip`, `unsupported`, `timeout`, `exception` or `no_base` gets its reason and what would make it run in `next`; `"all"` is refused, and so is `"replicates"`, which judges nothing. `budget=` bounds the reruns' wall time; a check that does not fit is `timeout` and the report is not `ok`, and one that the record and the build show does not apply is `skip` or `unsupported` however little budget is left (a check is held to the budget at its first rerun, or for the engine checks before the model file is loaded again, so one whose reruns another check made gives its verdict from them). Refuses any other stack (a scan's rows, rows from different starts, rows that repeat a seed), saying why
- **`resolve_outputs(selectors)`** → `list[dict]` — resolve typed output selectors (`species:`/`observable:`/`expression:`, aliases `state:`→`species:`, `function:`→`expression:`, with `expression:foo()`→`expression:foo`) to per-output metadata `{"selector","kind","name","index","column_label"}`. Bare names resolve only if unique across all three kinds; ambiguous/unresolved selectors raise with the candidates listed.
- **`outputs(selectors)`** → `ndarray (n_times, n_outputs)` — value columns for the named selectors (one column per selector, in order)
- **`fisher_information(sigma)`** → `ndarray (n_params, n_params)` — Fisher Information Matrix from sensitivity data
- **`gradient(loss_fn)`** → `ndarray (n_params,)` — parameter gradient ∇_p L from sensitivity tensor and loss function
- **`to_gdat(path)`** — Export observables as BNG `.gdat`
- **`to_cdat(path)`** — Export species as BNG `.cdat`
- **`to_csv(path, *, kind="observables"|"species", sep=",", include_time=True, header=True)`** — Plain delimited-text export (CSV / TSV); no `#` prefix; SBML/RoadRunner-friendly
- **`to_xarray()`** → `xarray.Dataset` bundling species/observables/expressions/sensitivities/sensitivities_ic with shared `time` coord (requires xarray); `custom_attrs` + `seed` propagate to `ds.attrs`
- **`digest(*, species=False, max_columns=20, sensitivities=False, max_parameters=5)`** → `dict` — a small, deterministic description of the values, for a caller that cannot look at a plot (issue #1704); JSON-ready (every number finite or `None`), and `str()` of it is a plain-text form, one line per column. The run: `digest_version`, `method`, `stochastic`, `n_runs`, `replicates`, `t_start`, `t_end`, `n_points` (of the rows reported: a run given `t_span` beside `sample_times` integrated from the record's `t_start`, issue #2012), the sensitivity counts, `n_notices` and the first 20 `notices`, `kinds`, and the run's `rtol` (at least 1e-10) and `atol` ceiling (its scalar, or the largest per-species value where the caller gave a vector, `"auto"` or a tracking atol). Per kind (`observables`, `species` on request, or species alone where there are no observables) `n_columns`, `n_left_out` and `columns`, at most `max_columns` of them: past the bound, those with a non-finite value, then the largest ranges, in column order. A column of one deterministic run: `first`, `last`, `min`/`t_min`, `max`/`t_max`, `monotone`, `n_interior_extrema`, `tail_from` (the last sample at or before the start of the last tenth of the window), `tail_change` (the largest distance from the last value from `tail_from` on, over the range) and `settled`; of one stochastic run (or a method or tolerances not recorded) `first`, `last`, `min`, `max` alone; of a stack, statistics across runs at the last time (`last_mean`, `last_sem`, `last_std`, `last_min`, `last_q05` … `last_q95`, `last_max`, `last_n_finite`) with `min`, `max`, where `last_sem`, the mean's standard error (`last_std/sqrt(last_n_finite)`), is given only where the run block's `replicates` is True (the rows are replicates of one stochastic run, whose seeds all differ and which differ in nothing else that changes a draw; `False` for any other stack, `None` for one run or a stack whose record does not say, issue #2017); always `non_finite`, `t_non_finite`, `negative`, `constant`. Turns, `settled`, `negative` and `constant` are judged by the steady-state `criterion="scaled"` tolerance, `rtol·|y| + min(atol, rtol·largest)`, at the run's own `rtol` (at least 1e-10) and `atol` (a species' own as applied; an observable what the run's rule gives a species of its size, `min(atol, rtol·max(its largest, 1e-6·largest))`); a turn is an extreme reached and left by more than it. Numbers and counts only: no word such as "oscillates". With `sensitivities=True` (issue #1883) each listed column of one run gains `sensitivity`: its last value `y`, `resolved` (whether `|y|` exceeds the column's absolute tolerance, so the run told it from 0), and up to `max_parameters` `parameters` and `initial_amounts`, ranked by `|dy_dlnp| = |p·dY/dp|` (within one column the order of the scaled sensitivity), each with `name`, `dy_dp`, `dy_dlnp` (`p` the parameter's value as the run started, or the amount the run started from, before any event at the first time), `dlny_dlnp` (`(p/y)·dY/dp`, `None` unless `resolved`) and `one_sided` (the side at the last time, `"mixed"` where two kinks took opposite sides), with counts of those left out and of those not finite (an assignment-rule row refused); the run block gains `sensitivity` with the last time `t`, a `reason` where none is read (no sensitivities, a stack), the parameters and initial amounts not ranked because their value is 0 or not recorded (a hidden parameter, or a result with no record of its parameters), and `one_sided`, each list at most 20 with its count.
- **`save(path)`** — Save to HDF5 (requires h5py); a path ending `.npz` is written with NumPy alone (issue #1704), for `numpy.load(path, allow_pickle=False)`: `time`, `species`, `observables`, `expressions`, the name arrays, each sensitivity block held with `sensitivity_params`/`sensitivity_ic_species`, and `record` as a JSON string. A `.csv`/`.tsv` path is refused with `to_csv` as the remedy
- **`Result.load(path)`** — Load from HDF5 (class method); refuses a `.npz` path, naming `numpy.load`
- **`Result.squeeze(results)`** — Stack list into 3D batch result; refuses a list holding a row that met a stop condition, or a row whose time points, species/observable/expression names, sensitivity parameters or IC species, reaction labels or present blocks differ from the first row's (issue #1513)

## `bngsim.SteadyStateResult`

Returned by `Simulator.steady_state()`.

Properties:
- **`concentrations`** — `ndarray (n_species,)` species values at steady state
- **`species_names`** — `list[str]`
- **`residual`**, **`method_used`**, **`converged`**, **`n_steps`**, **`n_rhs_evals`** — solve diagnostics
- **`n_residual_species`**, **`excluded_species`** — how many species entered `||f||_2/n`, and the 0-based indices `mask=` excluded (issue #74)
- **`unconverged_pure_sinks`** — `list[str]`; on a *failed* solve, the write-only accumulators that were in the test and are carrying flux — i.e. the residual has a structural floor, not a slow tail. Empty otherwise
- **`sensitivity`** — `ndarray (n_species, n_params)` species `dY_ss/dp` (or `None` if no `sensitivity_params`)
- **`sensitivity_params`** — `list[str]`
- **`observable_names`**, **`expression_names`** — `list[str]` labeling the output-sensitivity rows (set on every solve, the rows filled on a sensitivity run; both leave out bngsim's internal `__bngsim_` observables and functions, and `expression_names` filters the auto-generated `_rateLawN` functions, matching `Result`)
- **`sensitivities_observables`** — `ndarray (n_observables, n_params)` exact `d(observable)/dp`
- **`sensitivities_expressions`** — `ndarray (n_expressions, n_params)` `d(function)/dp` total derivative (state chain + explicit `∂func/∂p`)
- **`rhs_backend`**, **`sens_jacobian_source`**, **`sens_dfdp_source`**, **`sens_output_source`** — which numerical path each piece took. `sens_output_source` (issues #75, #1002) is `"codegen"` / `"partial"` / `"none"` for the `d(function)/dp` block: the compiled `bngsim_codegen_output_sens` chain rule answered every function, some of them, or none. A function it does not answer is a NaN row, refused by name by `output_sensitivities`; it is not differenced
- **`sens_jacobian_rcond`** — `min|U_jj|/max|U_jj|` from the LU of the (reduced) Jacobian that was inverted. It depends on the units of the species and decides nothing; the measures below do
- **`sens_root_determinant_ratio`**, **`sens_root_pivot_share`**, **`sens_root_condition`**, **`sens_root_column_shift`**, **`sens_root_state_shift`**, **`sens_root_hold_shift`**, **`sens_root_growth_rate`**, **`sens_root_relaxation`** — whether the steady state is an isolated root of the system `dY_ss/dp` was solved on, one the system rests at, and the returned state on it (issue #995): what the determinant keeps of itself when the state is corrected by one Newton step, the least a pivot is of the terms it was computed from, the componentwise condition number (the Perron root of `|A⁻¹|·|A|`), the largest move of a column solved again a Newton step on, against the larger of itself and `1e-3/|p|`, and of a species under that step (where a column moves by more than 0.01 of itself, or the state does, the state is stepped on, up to ten times, and **`sens_root_newton_steps`** counts the steps: `concentrations`, `residual` and the sensitivities are then those of the stepped state; where a column moves and the state does not, the columns are refined where they are, and no step is counted), the same where a run ends that is taken on for `max_time` from a millionth beside the returned state, the largest real part among the eigenvalues (up to 512 unknowns; above that, among those of the species the state has at a zero), and the most of a column that a run of `max_time` would leave unestablished. `steady_state` raises `SimulationError` outside 0.6 to 1.67, below 1e-13, above 1e13 (1e-6 and 1e6 where `sens_jacobian_source` is `"finite-difference"`), above 0.01 (either, after the steps), above 0.01, where the real part times `max_time` is above 0.01 (**`sens_root_spectral_radius`** is the largest eigenvalue in size), and above 0.01; and where the run that is taken on fails or uses its `max_steps` steps short of `max_time`. **`sens_root_hold_drift`**, **`sens_root_hold_steps`** and **`sens_root_hold_time`** describe that run, and **`sens_species_scale`** is what an entry for each species is small against: its own concentration, or for a species at a zero where it has been and what it is coupled to. The **`sens_root_*_species`** and **`sens_root_*_param`** attributes name the species and the parameter each is read at (`None` where none)
- **`sens_mask_held_species`**, **`sens_mask_reader_species`** — a species `mask=` left out that the solve held, and a kept species whose rate reads it; `steady_state` raises where there is one
- **`root_stability`**, **`n_unstable_roots_rejected`** — the issue #78 linear-stability verdict on a Newton root (`"stable"` / `"undetermined"` / `"unstable"`, `""` for integration), and how many candidate roots the certificate discarded
- **`eigenvalues`** — `ndarray (n_unknowns,) complex128`; the spectrum the verdict was read off (issue #523): the Jacobian restricted to the species the polish solved for, sorted by descending real part, a conjugate pair adjacent with `+imag` first. Empty when no spectrum was computed — an integration result, or a root the certificate declined on (more than 512 unknowns). At a root where a rate law changes branch and the Jacobians from its two sides differ, each side a state can step to is read (a species at 0 cannot step below it). Where one species crosses the change, the root is `"unstable"` where either side is, with that side's spectrum; where more than one does (`min(A, B)` at A = B), only where both are. It is `"stable"` where both sides are, and `"undetermined"`, with no spectrum, otherwise (issue #2279)

Methods:
- **`resolve_outputs(selectors)`** → `list[dict]` — same selector grammar as `Result.resolve_outputs`
- **`output_sensitivities(selectors, *, axis="parameter")`** → `ndarray (n_selectors, n_params)` — steady-state `∂(named output)/∂p` for `species:`/`observable:`/`expression:` selectors, mirroring `Result.output_sensitivities` (no time axis). `axis="ic"` raises: the initial-condition axis is not computed (a parameter that sets an initial amount carries its share of a conserved total in its own column, issue #704)
- **`__getitem__(name)`** → `float` — steady-state concentration by species name
- **`to_dict()`** → `dict[str, float]`

## Running a BNGL protocol (issue #1366)

- **`bngsim.run_bngl(path, *, seed=None, rtol=None, atol=None, allow_lossy=False, bng2_pl=None, net_out=None, timeout=600, cache=True)`** → `ProtocolResult` — load a `.bngl` with `Model.from_bngl`, parse its actions, and run them, as BNG2.pl runs the file
- **`bngsim.run_protocol(model, protocol, *, seed=None, rtol=None, atol=None, allow_lossy=False)`** → `ProtocolResult` — run a `ProtocolSpec`'s steps on a clone of `model`, from the spec's `generation_step`. ODE, SSA and PSA runs, with `max_sim_steps`, `stop_if` and `output_step_interval` on an SSA or PSA `simulate` (issue #2352; a `stop_if` false in Perl is not given, and `print_on_stop` changes no row); NFsim and PLA runs, a `stop_if` that an ODE run or a scan gives, a `max_sim_steps` or an `output_step_interval` that is not a number, is below 1 once floored, or that an ODE run or a scan gives, and an action the protocol cannot hold are refused before anything runs (`ConversionError`)
- **`ProtocolResult`** — a sequence of `ProtocolRun`, one per experiment, indexed by position or by `suffix`; `.labels`, `.model` (the model as the protocol left it), `.protocol`
- **`ProtocolRun`** — `.experiment`, `.kind` (`"simulate"`, `"scan"` or `"bifurcate"`), `.label`, `.method`; `.result` for a `simulate`; `.scan_values`/`.scan_results` for a scan or a bifurcation's upward sweep, and `.backward_values`/`.backward_results` for its sweep back down

## Exceptions

All inherit from `bngsim.BngsimError` (which inherits `RuntimeError`). Each carries a stable `code`, `details`, `remedies`, `docs_url`, the `notices` the failed run had collected, and `to_dict()`; {doc}`error-codes` lists the codes:

- **`ModelError`** — `.net` parse failures, invalid model state
- **`SimulationError`** — Solver failures (convergence, NaN)
  - **`SparseJacobianUnavailableError`** — `force_sparse_linear_solver=True` on a model that cannot supply a sparse Jacobian for KLU: its analytical Jacobian is unavailable (or suppressed by `jacobian="fd"`) and its sparsity pattern has no structural nonzero to color. A refusal by name, not a solver failure: drop the flag to use the dense solver. A `SimulationError`, as it was raised before it had a type, from `run()` and `run_batch()` alike.
- **`SimulationTimeout`** — Wall-clock budget exceeded; `.timeout` and `.elapsed` attributes
- **`ParameterError`** — Unknown parameter name, invalid value
- **`SensitivityUnsupportedError`** — Forward sensitivity declined for this model: an event whose crossing time moves in a way `dt*/dp` cannot be computed for, or a rate law that does not differentiate to closed form. A declared capability gap, not a failure — catch it to fall back on a derivative-free optimizer. Also inherits `ValueError` (what both sites raised before the class existed), so `except ValueError` still catches it. A missing compiler/JIT is *not* this exception; that is a `CodegenToolchainError` or a `CodegenBuildError`.
  - **`SensitivityRefusedDuringRunError`** — the solver's refusal partway through a sensitivity run, of a construct whose derivative it cannot produce, by a condition no choice of requested parameters changes: an event that fires as its trigger leaves its threshold with no first-order motion, a compartment that jumps twice at one instant, a delay a `run_batch` row made positive. Also a `SimulationError`, as those were raised before they had a type. A refusal whose condition can turn on a requested column (a crossing or fire it moves) is its subclass below; the one exception is #1279's refusal of a held equality the state leaves, which had this type first and turns on a column where a restart lands on the stop.
    - **`SensitivityRefusedForParametersError`** — a refusal partway through a run whose condition can turn on the parameters requested: a crossing or a fire one moves, two times one moves apart, an edge one moves the run onto. The message names it and, where it can, the parameters to drop. `compute_all_sensitivities` retries a chunk refused this way one column at a time and raises this type, naming the columns refused alone and the ones that ran, when some are refused alone too. Before it had a type it was a plain `SimulationError`, as a solver failure is; it still is one.
- **`CodegenDeclinedError`** — `codegen=True` on a model codegen declines, such as one whose functions read each other: a statement about the model, which runs on the interpreted RHS with `codegen=None` or `codegen=False`. A codegen *build* failure (a compiler error, a timeout) says nothing about the model and is a `CodegenBuildError`, still a `RuntimeError`. The deprecated `bngsim.prepare_codegen` raises it for a decline too.
- **`CodegenToolchainError`** — the C toolchain cannot build a codegen library for any model: a compile failed and the same command fails on a trivial C file too, or the compiler is not there. The message names the compiler, the linker and, on macOS, the SDK, and suggests an installed SDK that links when one does. While the compiler and its environment are unchanged the verdict holds, re-probed every 5 minutes, and `codegen=True` and forward sensitivities raise it without compiling, and past the cache lookup without generating the model's source, so a model codegen would have declined gets this error too; a library already in the cache is still used. Under `BNGSIM_CODEGEN_STRICT=1` an automatic build raises it too (issue #1544).
- **`StopConditionMet`** — Stop condition triggered; `.result` has partial data
- **`UsageError`** — an argument a call cannot take. Also a `ValueError`
- **`ArgumentTypeError`** — an argument of a type a call does not take. Also a `TypeError`
- **`NotFoundError`** — a name or key a lookup does not find, such as a result column. Also a `KeyError`, and prints as one
- **`NotSupportedError`** — a call or option an object does not offer as written. Also a `NotImplementedError`
- **`InvalidModelError`** — a model, or a part given to a `ModelBuilder`, that is not well formed. A `ModelError`, and also a `ValueError`
- **`CodegenBuildError`** — this model's compiled right-hand side failed to build or timed out; it still runs on the interpreted one (`codegen=False`)
- **`DependencyError`** — an optional package missing or broken; its remedy gives the `pip install` command. Also an `ImportError`
- **`MissingFileError`** — the file a call names does not exist. Also a `FileNotFoundError`

Each of these was raised as the built-in it extends before it had a type, so an `except` written for the built-in still catches it.

Warnings (`UserWarning` subclasses; filter or escalate them with `warnings`):

- **`LiveStartWarning`** — a call is about to start from exactly the state the
  last run left, which is not the model's initial conditions, before the time
  that run ended at: a second `run(t_span=(0, 5))`, which continues the first.
  Raised before anything integrates, by `run()` (pass `start="initial"` or
  `start="live"` to say which start is meant), by `run_until` from a clock
  behind that time (`set_time` moves it), and once per call by
  `run_replicates`, `parameter_scan` (unless `reset_to` names the start or the scan carries an equilibration's `dx/dθ`),
  `bifurcate` and `run_protocol`'s first run, where `Model.reset()` or
  `Model.save_concentrations()` says it (issue #1701). A scan that also raises
  `ScanDoseWarning` names only `Model.reset()`: a saved state does not dose.

- **`ScanDoseWarning`** — `parameter_scan` over a parameter that seeds a
  species' initial condition cannot move that species: each point starts from
  the state at the call (or `reset_to`), and after a run, in a sensitivity scan
  or from a baseline `save_concentrations()` made, a parameter write leaves it
  where it is. Names the species, once per call, before the first point;
  `Model.reset()` first, or an `on_point` hook that sets them, doses them. A
  scan with a hook is not warned about (refs #1643).

- **`OneSidedSensitivityWarning`** — a sensitivity column is a one-sided
  derivative: two rate-law switches share an instant and a rate law composes
  them (`sigma = t0 + t_delta` at `t_delta = 0`), or a switch time falls on the
  start of the run or on the event that sets it. Names each parameter and the
  direction its column is for, which is always increasing but on
  `switches="live"`; `Result.one_sided_sensitivities` lists the same (GH #1822).

- **`RoundoffStepWarning`** — an ODE run's solver took steps too small to move
  its clock (`t + h == t` in double precision), which move the state and not
  the time, so the rows after them can be wrong with no solver error. Names how
  many, the first row after one and the spacing of the doubles there;
  `solver_stats["n_roundoff_steps"]` holds the count. A run can take them and
  be right: `Result.check()` says whether the answer moves at a tighter
  tolerance (issue #1837).

- **`RuleMonkeyWarning`** — `method="rm"` or a `RuleMonkeySession` loaded a model
  for which RuleMonkey reports a warning-level diagnostic: how it reads a rule
  or rate law, such as a rule whose products can never be what it writes, which
  it never fires as BioNetGen generates no reaction for it (issue #1022)

## `bngsim.ModelBuilder`

Builds a model in Python. Each species also gets an observable of the same name.

- **`add_parameter(name, value)`**
- **`add_species(name, initial=0.0, *, fixed=False)`**: a `fixed` species keeps its amount.
- **`add_observable(name, species)`**: a list of species names, or a dict of name to weight.
- **`add_function(name, expression)`**: reads parameters, species, observables, other functions, and `time()`.
- **`add_reaction(reactants, products, *, rate=None, law=None)`**: `rate` is a mass-action rate constant (a parameter, a function, or an expression), multiplied by the reactants. `law` is the whole rate. Give one.
- **`add_event(trigger, assignments, *, delay=0.0, name=None)`**: when `trigger` becomes true, set species to new values, such as `{"A": "A + 100"}`.
- **`build()`** → `Model`. The builder's calls are the model's source (issue #2013): the record's `model.format` is `"builder"`, with the sha256 of the calls, so a `Result` of it reruns and is checked as a loaded model's is, a saved one included. `second_engine` is `unsupported`: there is no file for libRoadRunner to read. A call that raised after it had changed the model leaves it with no source.

## `bngsim.examples`

Small models that ship with BNGsim, each with its exact solution.

- **`names()`**, **`describe(name)`**, **`formats(name)`**
- **`path(name, format="net")`** → the model's file. Formats: `net`, `bngl`, `bng-xml`, `sbml`, `antimony`, `python`.
- **`load(name, format=None)`** → `Model`.
- **`exact(name, t, **params)`** → each observable at times `t`, as an array.
- **`steady_states(name, **params)`** → each steady state, with `"stable"`.

## `.net` files as a dict

- **`bngsim.parse_net_file(path)`** → `dict` — The components of a `.net` file as a plain Python dict with keys `parameters`, `species`, `species_ic_params`, `observables`, `functions`, `reactions` and `net_file_dir`. It is the C++ loader's own reading of the file, the one `Model.from_net` builds, with the values the built model holds, so it needs the compiled extension, raises `ValueError` where `Model.from_net` refuses the file (`FileNotFoundError` or `IsADirectoryError` for a path that is not a file), and reports the numbers `Model.from_net` puts in the same slots. Deprecated `Sat`/`Hill` rate laws come back rewritten as explicit functions, with the loader's warning.
- **`bngsim.build_model_from_parsed(parsed)`** → `Model` — Build a BNGsim `Model` from the dict returned by `parse_net_file()`, or one of the same shape. It makes the `ModelBuilder` calls the loader makes, so an unmodified dict builds the model `Model.from_net` loads.

## Absolute tolerance (issues #196, #212, #213, #1420)

- **`bngsim.AUTO`** → `"auto"` — the token every `atol=` accepts. Also the capability probe for the whole per-species feature: `hasattr(bngsim, "AUTO")`. The version string is not one — the checkout that first carried #196 still declared `0.12.2`.
- **`bngsim.derive_atol(state, rtol, *, floor=None)`** → `ndarray` — `rtol * max(|y_i|, floor)` over **a state you supply**, ordered like `model.species_names`. `floor` defaults to the smallest strictly positive entry of `state`, but not above `1.0` (also the floor if every entry is zero).
- **`bngsim.normalize_atol_vector(atol, n_species, species_names=None, *, where="atol")`** → `list[float]` — the length/position/finiteness check `run()` applies, callable at the point a vector is built rather than at the first run.

- **`bngsim.TRACKING`** → `"tracking"` — the token for the over-time mode of issue #213; sugar for `TrackingAtol()`.
- **`bngsim.TrackingAtol(decades=12.0, ceiling="auto")`** — an `atol=` value that re-evaluates the vector against the state being integrated (`CVodeWFtolerances`): `atol_i(y) = clamp(rtol*|y_i|, ceiling_i * 10**-decades, ceiling_i)`. A vector fixes the tolerance per species; this fixes it per instant, which is what a species that starts at order one and **decays** to something tiny needs. At `decades=0` it is the ceiling vector exactly, and it is never looser than that vector. `hasattr(bngsim, "TrackingAtol")` is the probe. Costs steps and can make a stiff model unintegrable — see the [solver guide](../user-guide/solvers.md#tracking-absolute-tolerance) for the corpus numbers.
- **`bngsim.ExactAtol(value)`** — an `atol=` value that holds every species to `value` exactly (`CVodeSStolerances`). A float `atol`, the default `1e-8` or one you pass, is read as a ceiling, `min(atol, rtol * max(|x_i|, floor))` per species; this is the opt-out, and how a scalar was read before. Accepted by `set_tolerances` and `steady_state` too (where, under the default criterion, a scalar is likewise a ceiling), and carried by an `EvaluationSpec` as `{"exact": value}`; `bngsim.convert.read_sedml(..., exact_atol=True)` reads a SED-ML file's absolute tolerance this way. See the [solver guide](../user-guide/solvers.md#a-scalar-atol-you-pass-and-holding-it-exactly).

`derive_atol` and `Simulator.auto_atol` run the same rule; they differ only in
which state they read. `auto_atol` (and `atol="auto"`) reads the model's **live**
state, which is right for a one-off run and wrong for a fit that moves initial
conditions — there the tolerance would become a function of the fit point and
put a step in the objective. `derive_atol` reads whatever state you hand it, so
the vector can be derived once from the nominal state and held constant. See the
[solver guide](../user-guide/solvers.md#which-state-the-tolerance-comes-from).

## Codegen artifact cache (issue #205)

The compiled-artifact cache is content-addressed and **nothing prunes it
automatically**, so these are the supported way to see how large it has grown and
to bound it. Each mirrors one `bngsim-cache` verb and takes `dry_run=True`; all four
accept a `cache_dir` positional to operate on a directory other than the configured
one. See the [codegen guide](../user-guide/codegen.md#managing-the-artifact-cache).

- **`bngsim.codegen_cache_info(cache_dir=None)`** → `CacheInfo` — path, entry count, `total_bytes`, `by_kind`, `by_key`, `live` / `orphaned` (artifacts under this install's codegen key and under any other, issue #363), `other_arch` (this install's source built for another architecture, which is neither, issue #1486), `built_span` / `used_span`, and `atime_is_live` (whether this filesystem records access times, i.e. whether prune's LRU order is real recency or build order). Reads directory metadata only — the key comes off the artifact's *name*. `.to_dict()` is the JSON form.
- **`bngsim.clean_codegen_cache(cache_dir=None, *, min_age=3600.0, dry_run=False)`** → `CacheSweep` — remove leaked compile partials only (`bngsim_shard_*` directories, stray `.c`, temp libraries). No compiled artifact is touched, so no cache hit is lost.
- **`bngsim.prune_codegen_cache(cache_dir=None, *, orphaned=False, keep_keys=(), older_than=None, max_size=None, min_age=3600.0, dry_run=False)`** → `CacheSweep` — bound the cache by orphan status (`orphaned=True` drops every artifact built under another codegen key, the targeted sweep after an emitter edit, but leaves `other_arch` to the install that can load it), age (`older_than="30d"`) and/or total size (`max_size="2G"`), evicting least-recently-used artifacts. At least one bound is required; the partial sweep runs first, so the size cap covers the whole directory. `keep_keys` spares other installs sharing the directory (`None` in it spares the pre-#363 names) and is only accepted with `orphaned=True`.
- **`bngsim.clear_codegen_cache(cache_dir=None, *, min_age=0.0, dry_run=False)`** → `CacheSweep` — remove every artifact and partial BNGsim owns.

The in-memory cache of MIR builds, which lives inside one process and so has no
`bngsim-cache` verb (see the [codegen guide](../user-guide/codegen.md#the-cache)):

- **`bngsim.cache.mir_cache_info()`** → `MirCacheInfo` — `builds`, `in_use` (held by a live solver), `unused`, `unused_bytes` (what the unused builds hold, which `BNGSIM_MIR_CACHE_MB` bounds), `budget_bytes` (0 when the cache is off), `hits` and `compiles`. `.to_dict()` is the JSON form. Empty on a build without MIR.
- **`bngsim.cache.clear_mir_cache()`** → `int` — free every build no solver holds, and return how many. A build in use stays until its solver is gone.

Beside an artifact whose analytic `∂f/∂p` was declined, BNGsim writes a small
decline note (`rhs_<key>_<hash>.sens.json`, issue #438) so the reason survives a
warm cache. Beside an artifact built with the output-sensitivity code it writes a
second note (`rhs_<key>_<hash>.outputs.json`, issue #1004): which functions the
artifact holds a derivative for, and why not for the others. A process that is
handed the artifact from the cache reads it, so `output_sensitivities([...])`
raises the reason the build recorded, and the map is not worked out again. (The
note answers for a model whose tables are the builder's: one given a table
function after it ran keeps its artifact and is analyzed for itself, beside
what the note says the build has no derivative for.) Both
are BNGsim's own files: counted under one kind, removed by `clear`, and removed by
`prune` exactly when the artifact they describe is removed.

Entries BNGsim did not write are classified `foreign`, reported, and **never**
removed — by `clear` as much as by `clean` — because `BNGSIM_CODEGEN_CACHE_DIR` is a
user-supplied path. Nothing modified within `min_age` is removed either, so a sweep
cannot delete the scratch files of a compile that is still running.

`bngsim.cache` carries the rest: the `CacheEntry` / `CacheInfo` / `CacheSweep` types,
the `KIND_*` taxonomy, `classify()` and `artifact_key()` (the kind and the codegen key
an entry's name identifies it by), and the `parse_duration` / `parse_size` value
parsers the CLI uses.

## Utility functions

- **`bngsim.reserved_names()`** → `dict` with `"constants"` and `"functions"` lists
- **`bngsim.configure_logging(level)`** — Enable log output

## Generated API (autodoc)

The curated summaries above cover the common surface. The full, always-in-sync
reference below is generated directly from the package docstrings.

```{eval-rst}
.. automodule:: bngsim
   :members:
   :undoc-members:
   :show-inheritance:
```
