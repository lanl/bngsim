---
summary: "The code every BNGsim error and run notice carries, what each means and what to do about it, and the remedies a program can act on."
# Generated from python/bngsim/_error_codes.py by scripts/error_codes_page.py;
# edit that module and run the script.
---

# Error and notice codes

Every BNGsim error carries a `code`, a string that stays the same across releases where the message may change. A program should branch on the code, not on the message.

```python
import bngsim

model = bngsim.examples.load("binding")  # parameters kf, kr, A0 and B0

try:
    model.set_param("kff", 1.0)
except bngsim.BngsimError as e:
    e.code       # 'param.not_found'
    e.details    # {'name': 'kff', 'close_matches': ['kf'], 'is_a': None}
    e.remedies   # [{'kind': 'use_name', 'name': 'kf'}]
    e.to_dict()  # type, code, message, details, remedies, docs_url, notices
```

- `details` says what the error is about: the name, the path, the constructs.
- `remedies` lists fixes a program can act on, each a dict with a `kind`. It is empty where BNGsim can name no fix, as for a model it cannot simulate as written.
- `docs_url` points at the code's entry below.
- `notices` lists what the failed run had noted before it raised, such as a start from the last run's end state, each as on a Result; see {ref}`Notice codes <notice-codes>`.

An error with no code of its own carries its class's generic code, such as `model.error` or `run.failed`. An error of a generic class raised from a BNGsim error with a specific code, as a loader wraps its parser's, carries that error's code, details and remedies.

An error of use is a BNGsim class that is also the built-in it replaces, so an `except` written for the built-in still catches it: `UsageError` is a `ValueError`, `DependencyError` an `ImportError`, and `MissingFileError` a `FileNotFoundError`.

## Codes

(code-error)=
### `error`

Raised as `BngsimError`. An error with no more specific code.

Read the message.

(code-model-error)=
### `model.error`

Raised as `ModelError`. A model could not be loaded or used, and the error has no more specific code.

Read the message: it names the file, the construct or the call.

(code-run-failed)=
### `run.failed`

Raised as `SimulationError`. A run failed, and the error has no more specific code.

Read the message: it names what failed and where.

(code-param-error)=
### `param.error`

Raised as `ParameterError`. A parameter could not be read or set, and the error has no more specific code.

Read the message.

(code-conversion-error)=
### `conversion.error`

Raised as `ConversionError`. A conversion between formats cannot be done without changing the model.

Read the message: it names what the target format cannot hold.

(code-coupling-conservation)=
### `coupling.conservation`

Raised as `ConservationError`. A conserved total drifted past its tolerance across a coupling boundary.

Shorten the exchange interval or tighten the tolerances.

(code-usage-invalid-argument)=
### `usage.invalid_argument`

Raised as `UsageError`. An argument to a call is not one it can take.

Read the message: it names the argument and what it takes.

(code-file-not-found)=
### `file.not_found`

Raised as `MissingFileError`. The file named does not exist.

Check the path. ``details['path']`` is the one BNGsim looked for.

(code-model-unknown-format)=
### `model.unknown_format`

Raised as `ModelError`. ``Model.load`` cannot tell a file's format from its suffix.

Rename the file to a suffix in ``details['expected']``, or call the loader for its format, such as ``Model.from_sbml``.

(code-model-biomodels-id)=
### `model.biomodels_id`

Raised as `ModelError`. ``Model.load`` was given a BioModels id, such as ``BIOMD0000000010``, and no file of that name exists.

Call ``Model.from_biomodels(details['id'])``. The ``bngsim`` command takes the id as MODEL and fetches it.

(code-model-biomodels-not-found)=
### `model.biomodels_not_found`

Raised as `ModelError`. BioModels has no such entry, or no such released version of it.

Check the id, and ``details['version']`` when one was asked for.

(code-model-biomodels-no-experiment)=
### `model.biomodels_no_experiment`

Raised as `ModelError`. ``Model.from_biomodels(id, experiment=...)`` names a file the BioModels entry does not list as SED-ML. An entry may have none.

``details['experiments']`` lists the entry's SED-ML files, and ``Model.from_biomodels(id).describe()`` gives BioModels' description of each. Choose one by reading them; a template is BioModels' generic time course, not the paper's experiment.

(code-model-biomodels-experiment-files)=
### `model.biomodels_experiment_files`

Raised as `ModelError`. A BioModels SED-ML file needs files the fetch does not supply: a data file, a second model, a model file the entry does not list, or a model in a language other than SBML. The fetch supplies one SBML file the entry lists.

``details['files']`` names the files it reads. Download them yourself and read the SED-ML with ``bngsim.convert.read_sedml_protocol(path, sbml=...)``.

(code-model-biomodels-unexpected)=
### `model.biomodels_unexpected`

Raised as `ModelError`. BioModels' answer is not shaped as BNGsim reads it: its list of an entry's files is missing or in another form, or it publishes no sha256 for a file the fetch needs, so the file cannot be checked. BNGsim refuses rather than guess.

The message says what was missing. BioModels may have changed its answers: download the files yourself and read the SED-ML with ``bngsim.convert.read_sedml_protocol(path, sbml=...)``, and report it to BNGsim.

(code-model-biomodels-not-sbml)=
### `model.biomodels_not_sbml`

Raised as `ModelError`. A BioModels entry's main file is not SBML (MATLAB, Python, an archive), or is XML that does not decode as its byte-order mark, first bytes or declaration say, so BNGsim cannot load it.

``details['file']`` names the file, and the message why. Use another entry, or convert the model to SBML yourself.

(code-model-fetch-failed)=
### `model.fetch_failed`

Raised as `ModelError`. A BioModels entry could not be fetched and no cached copy was used: no network, a host BioModels refuses, an error on its side, or a download whose sha256 is not the one BioModels publishes.

``details['reason']`` says why and ``details['cache_dir']`` where copies are kept. Follow ``remedies`` where there is one (a cached version, or no refresh), try again later, or download the SBML file yourself and load it by its path.

(code-model-unsupported-construct)=
### `model.unsupported_construct`

Raised as `ModelError`. The model holds a construct BNGsim cannot simulate correctly, such as an algebraic rule or a delay.

The model cannot be simulated as written. ``details['constructs']`` lists each construct and where it is. Change the model, or report the refusal.

(code-model-unset-symbol)=
### `model.unset_symbol`

Raised as `UnderSpecifiedModelError`. The model reads a symbol it never gives a value.

Give the symbol a value in the model, or report the refusal.

(code-model-invalid)=
### `model.invalid`

Raised as `InvalidModelError`. A model, or a part of one given to a builder, is not well formed: a name defined twice, a reaction with no rate, a reference to something not defined.

Fix the model as the message says.

(code-model-unreadable-file)=
### `model.unreadable_file`

Raised as `ModelError`. A model file is not what its format says, or its reader stops on a fatal error.

Check the file is the format its name says; the message quotes the reader.

(code-param-not-found)=
### `param.not_found`

Raised as `ParameterError` or `UsageError`. The model has no parameter by that name.

Use a name from ``Model.param_names``. ``details['close_matches']`` lists near ones, and ``details['is_a']`` says what the name is when it names a species, an observable or a function instead.

(code-species-not-found)=
### `species.not_found`

Raised as `ModelError`, `NotFoundError` or `UsageError`. The model has no species by that name.

Use a name from ``Model.species_names``. ``details['close_matches']`` lists near ones.

(code-species-search-limit)=
### `species.search_limit`

Raised as `ModelError`. A species name that is not one of the model's as written, and that could not be told from another spelling of one within the work a lookup is given: many of its molecules, sites and bonds look alike, in a large complex closed in rings or against many species of the same parts.

Give the species as ``Model.species_names`` writes it, which is found without a search.

(code-species-rule-defined)=
### `species.rule_defined`

Raised as `ModelError`. ``Model.set_concentration`` or ``add_concentration`` was given a new value for a species an assignment rule defines. The rule gives the species its value wherever a rate reads it and at every output row, so the write would be discarded when the run starts. ``details['species']`` names it.

Set what the rule reads instead: its parameters with ``Model.set_param``, or its species. To set the species by hand, take the rule out of the model. To put a whole state back, use ``Model.set_state``, which leaves the species to its rule.

(code-output-not-found)=
### `output.not_found`

Raised as `NotFoundError` or `UsageError`. A name that is none of the result's species, observables or functions.

Use a name `details["close_matches"]` gives, or one of the result's `species_names` or `observable_names`.

(code-name-not-found)=
### `name.not_found`

Raised as `NotFoundError` or `UsageError`. A name or key a lookup does not find, of a kind with no code of its own.

Read the message: it lists the names there are.

(code-name-ambiguous)=
### `name.ambiguous`

Raised as `NotFoundError`. A name matches more than one entry, so a lookup by it cannot choose.

Index by position, as the message says.

(code-usage-missing-argument)=
### `usage.missing_argument`

Raised as `UsageError`. A call needs an argument it was not given.

Pass the argument ``details['argument']`` names.

(code-usage-conflicting-arguments)=
### `usage.conflicting_arguments`

Raised as `UsageError`. Two arguments a call takes one or the other of, or that cannot go together, were both given.

Read the message for the pair, and drop one.

(code-usage-wrong-type)=
### `usage.wrong_type`

Raised as `ArgumentTypeError`. An argument is of a type the call does not take.

Read the message: it names the type the call takes.

(code-usage-unknown-method)=
### `usage.unknown_method`

Raised as `UsageError`. A `method=` that BNGsim does not know.

Pass one the message lists.

(code-usage-method-unsupported)=
### `usage.method_unsupported`

Raised as `UsageError`. A call or option the simulator's method does not offer, such as sensitivities on a stochastic method.

Build the Simulator with the method the remedy names, or leave the option out.

(code-usage-not-supported)=
### `usage.not_supported`

Raised as `NotSupportedError` or `UsageError`. A call or option this object does not offer, as written.

Read the message for what does.

(code-held-slide)=
### `held.slide`

Raised as `NotSupportedError`. The held engine reached a slide (the flows on both sides of a switch's surface point into it) that it cannot follow: a rate has no value on the surface itself, or the surface moves with the switch, as that of ``if(X < 1, 0, 1) + Y > 1.5`` does.

Read the message: it names the switches and the instant. Replace the switch by a smooth function, or pass ``switches='live'``.

(code-held-not-supported)=
### `held.not_supported`

Raised as `NotSupportedError`. The held engine, the default for ODE runs, does not take the model or an option: a switch in an algebraic equation, or more crossings than one run can stop at, among others. ``switches='held'`` asked for beside another method than ODE or ``jacobian='jax'`` is refused too.

Read the message, or pass ``switches='live'``.

(code-usage-span-out-of-reach)=
### `usage.span_out_of_reach`

Raised as `UsageError`. An ODE run CVODE cannot step through: a grid of three or more output points spans more than the largest double, or CVODE's step, or its clock (t + h), passed it before the run ended, or the run starts so far from t = 0 that the doubles there are too far apart for CVODE to follow its model, or its first output point, or the next one after an event or a switch on the clock restarts CVODE, is so far out that CVODE's first step, sized from it, is too long for its model, or an output point lies nearer the time the run stands at than CVODE integrates over, where the model moves. Whether a run gets there can turn on the model and its values.

Measure time in a larger unit, so that the run's times are smaller.

(code-env-feature-not-built)=
### `env.feature_not_built`

Raised as `BngsimError` or `UsageError`. A method needs a part of BNGsim this install was built without, such as NFsim or RuleMonkey.

Install a build that has it; `bngsim.capabilities()` lists what this one has.

(code-ssa-unsupported-construct)=
### `ssa.unsupported_construct`

Raised as `SsaValidationError`. The model holds a construct a stochastic method cannot simulate.

Run it with ``method='ode'``. ``details['issues']`` lists each construct.

(code-codegen-declined)=
### `codegen.declined`

Raised as `CodegenDeclinedError`. ``codegen=True`` on a model codegen declines.

Pass ``codegen=None`` to run it on the interpreter.

(code-codegen-build-failed)=
### `codegen.build_failed`

Raised as `CodegenBuildError`. Building this model's compiled right-hand side failed or ran out of time; the toolchain builds other code.

Pass `codegen=False` to run on the interpreted right-hand side, or give the build more time or cores as the message says.

(code-solver-sparse-jacobian-unavailable)=
### `solver.sparse_jacobian_unavailable`

Raised as `SparseJacobianUnavailableError`. ``force_sparse_linear_solver=True`` on a model with no sparse Jacobian.

Leave out ``force_sparse_linear_solver`` to use the dense solver.

(code-sens-unsupported)=
### `sens.unsupported`

Raised as `SensitivityUnsupportedError`. BNGsim cannot compute a requested sensitivity correctly for this model.

Drop the sensitivity, change the model, or use a derivative-free method.

(code-sens-not-computed)=
### `sens.not_computed`

Raised as `UsageError`. A call reads sensitivities, and the result has none: its run was not asked for them.

Run again with `sensitivity_params=` on the Simulator, or with `compute_all_sensitivities()`.

(code-sens-refused-during-run)=
### `sens.refused_during_run`

Raised as `SensitivityRefusedDuringRunError`. The solver reached, partway through a run, a construct whose derivative BNGsim cannot compute.

Read the message: it names the construct and what to change.

(code-sens-refused-for-parameters)=
### `sens.refused_for_parameters`

Raised as `SensitivityRefusedForParametersError`. The solver refused a sensitivity partway through a run, for the parameters requested.

Drop the parameters the message names; a smaller set may run.

(code-env-missing-dependency)=
### `env.missing_dependency`

Raised as `DependencyError`. A call needs an optional package that is not installed.

Install it. The remedy gives the ``pip install`` command.

(code-env-broken-dependency)=
### `env.broken_dependency`

Raised as `DependencyError`. A package a call needs is installed but cannot be imported.

Reinstall it for this Python. The message gives the import error.

(code-env-no-compiler)=
### `env.no_compiler`

Raised as `CodegenToolchainError`. A call needs a C compiler, and there is none, nor the MIR JIT that builds instead in every wheel.

Install a C compiler, or set ``CC`` to one. Or install a wheel, or build with ``-DBNGSIM_ENABLE_MIR=ON``.

(code-env-broken-toolchain)=
### `env.broken_toolchain`

Raised as `CodegenToolchainError`. The C compiler is there, but it cannot build a library for any model, and there is no MIR JIT to build instead.

Fix the toolchain. The message names the compiler, the linker and the SDK.

(code-solver-too-much-work)=
### `solver.too_much_work`

Raised as `SimulationError`. The ODE solver took ``max_steps`` steps without reaching the next output time.

Read the message. Steps that still advance are retried, so this one did not.

(code-solver-too-much-accuracy)=
### `solver.too_much_accuracy`

Raised as `SimulationError`. The tolerances asked for more accuracy than double precision holds.

Loosen ``rtol`` or ``atol``.

(code-solver-stalled)=
### `solver.stalled`

Raised as `SimulationError`. The ODE solver's step size collapsed, so a whole batch of steps advanced nothing, typically at a jump in a rate law.

Loosen ``rtol`` or ``atol``, or move the jump onto an event. A larger ``max_steps`` does not help.

(code-solver-pole-crossed)=
### `solver.pole_crossed`

Raised as `SimulationError`. The ODE run stepped across a pole of a rate law, where a denominator over the state is 0 and the solution ends, so it was refused there.

Read the message: it names the rate law, its denominator and the time. Keep the species it reads nonnegative, or write the law so it is defined where its denominator is 0. A long step can also jump a pole that the solution never reaches. Where a run is refused at one tolerance and runs at a tighter one, trust the tighter run.

(code-solver-branch-not-finite)=
### `solver.branch_not_finite`

Raised as `SimulationError`. A rate law's branch was held past the surface where its switch flips, and that branch is not finite on the surface (a log or a negative power of what reaches 0 there), so it was refused by name; or the held engine set a branch at an instant where the right-hand side is not finite on it (the held engine, the default).

Read the message: it names the switch, the side held and the operation that is not finite. Write the rate law so the branch is finite on its surface, or keep the state off that surface.

(code-solver-branch-not-unique)=
### `solver.branch_not_unique`

Raised as `SimulationError`. Two or more switches reached their surfaces at one instant and their joint classification has more than one valid leaving branch, with the condition as written holding on none of them (contract D16).

Read the message: it names the switches and the instant. Separate the thresholds or rewrite the rate laws so a single leaving branch is defined.

(code-solver-branches-not-settled)=
### `solver.branches_not_settled`

Raised as `SimulationError`. ``steady_state(method='newton')`` of a model whose state comes to rest on the surface of a switch, held there by the rates on its two sides. The root of the rates on each side lies on the other, so Newton's method, which solves on one side at a time, settles on neither (the held engine, the default).

Pass ``method='integration'``, which follows the state along the surface to its rest. The message names the switch.

(code-solver-slide-not-unique)=
### `solver.slide_not_unique`

Raised as `SimulationError`. The state slides along two or more switches' surfaces at once, and a rate law or a function reads two of the conditions together, as ``if(A < 1 && B < 2, k, 0)`` does. The slide fixes how much of the time each condition holds, not how much of it both do, so the value has no single answer (the held engine, the default).

Read the message: it names the switches, the instant and what reads them. Write the rate as a sum of terms that read one condition each, or replace the switches by smooth functions.

(code-solver-chattering)=
### `solver.chattering`

Raised as `SimulationError`. One switch's crossings go on without end: they come closer together than the run can tell apart, a thousand or more in a row, or close in on an instant that no run can reach by taking them one by one. ``sin(1/(5 - time())) > 0`` does so at ``t = 5``, and so does a state that a switch turns back towards its threshold again and again (the held engine, the default).

``details`` gives the switch, the time and the number of crossings. End the run before that time, or replace the switch by a smooth function.

(code-solver-error-test-failure)=
### `solver.error_test_failure`

Raised as `SimulationError`. The ODE solver failed its error test repeatedly at one time, often at a jump or a singularity.

Read the message: it names the time and, where it can, the species and the rate law. Check the model there.

(code-solver-convergence-failure)=
### `solver.convergence_failure`

Raised as `SimulationError`. The ODE solver's Newton iteration failed to converge repeatedly at one time.

Read the message: it names the time and, where it can, the species and the rate law. Check the model there.

(code-solver-failed)=
### `solver.failed`

Raised as `SimulationError`. The ODE solver failed in another way. ``details['flag']`` is SUNDIALS' name for it.

Read the message.

(code-run-timeout)=
### `run.timeout`

Raised as `SimulationTimeout`. A run took longer than its wall-clock budget, or a ``bngsim`` command than its ``--deadline``.

Pass a larger ``timeout`` (``--timeout``), or a later ``--deadline``. ``details`` has the budget and the time taken; for ``--deadline``, ``details['limit']`` is ``'--deadline'``, ``phase`` and ``phases`` say where the time went, and ``written`` lists the ``--out`` files written whole.

(code-run-stop-condition)=
### `run.stop_condition`

Raised as `StopConditionMet`. A stop condition was met. The error carries the result up to that point.

Read ``e.result``. This is how a stop condition reports, not a failure.

(code-rerun-not-recorded)=
### `rerun.not_recorded`

Raised as `UsageError`. The result's record lacks a part a rerun needs (``details['missing']``): it was made by a call that records no run, or loaded from a file an earlier bngsim wrote.

Run the model again with ``Simulator.run``.

(code-rerun-unsupported)=
### `rerun.unsupported`

Raised as `UsageError`. The record cannot promise the same run (``details['reason']``): a stack of runs, a network-free run, stop conditions, carried or declared sensitivities, sensitivities seeded otherwise on the rebuilt model, a model changed after its load, or one built in Python with no source (through the core's builder, or by a `ModelBuilder` call that raised partway; a `ModelBuilder` model's calls are otherwise its source).

Rerun one row of a stack; run the others again with ``Simulator.run``.

(code-rerun-unknown-setting)=
### `rerun.unknown_setting`

Raised as `UsageError`. ``Result.rerun()`` was given a setting it does not change.

Use one of ``details['accepted']``.

(code-rerun-model-changed)=
### `rerun.model_changed`

Raised as `ModelError`. The model file's sha256 differs from the record's, or the model built from the recorded source is not the one the run used: its table data, parameters or species differ (``details``).

Load the file as it is now and run it with ``Simulator.run``, or put back the file the run used.

(code-rerun-model-missing)=
### `rerun.model_missing`

Raised as `ModelError`. The model file the run used cannot be read.

Put the file back at ``details['path']``.

(notice-codes)=
## Notice codes

A run's warnings and fallbacks are kept on `result.notices`, and on the error of a run that fails, each a dict with a `category`, a `code` and a `message`. A notice's code is stable across releases as an error's is, and no code is both. An error's code names the decision a caller makes; a notice's names the part of the run that noted it, so a compiler a run could not use is the notice `codegen.toolchain`, and the error `env.no_compiler` or `env.broken_toolchain` where a call cannot go on without one.

| code | meaning | what to do |
|---|---|---|
| `atol.below_scale` | Species stayed below their absolute tolerance throughout while reaching a share of the largest; their error was not controlled. | Pass a smaller `atol`, or one per species, for the species the message names, and run again. |
| `biomodels.template` | The run is of BioModels' generic template, a time course from 0 to 10 that the CRBM generated for most entries, not of an experiment of the reference publication. | Do not report it as the paper's experiment. `Model.from_biomodels(id).describe()` lists the entry's other SED-ML files, each with BioModels' description of it; an entry may have none but the template. |
| `codegen.cache_key_unavailable` | The structural codegen cache key could not be made; the generated source was hashed instead. | Nothing to fix: the cache still works, keyed on the generated source. |
| `codegen.failed` | Building the compiled right-hand side failed; the run used the interpreted one. | The numbers stand; only speed is lost. The message gives the compiler's error. |
| `codegen.skipped` | The compiled right-hand side was not built, because an earlier build of this model failed; the run used the interpreted one. | The numbers stand; only speed is lost. The message gives when and why the build failed; pass `codegen=True`, or raise `BNGSIM_CODEGEN_TIMEOUT` or `BNGSIM_CODEGEN_JOBS`, to try it again. |
| `codegen.ssa_propensities_interpreted` | The compiled SSA propensities could not be built; the run evaluated them interpreted. | The numbers stand; only speed is lost. The message says why. |
| `codegen.toolchain` | The C toolchain could not build a codegen library, or builds one again. | Where the message says the toolchain cannot build, install or repair the C compiler it names, as for the errors `env.no_compiler` and `env.broken_toolchain`; until then a run that can go on without a compiled library does. Where it says codegen resumes, nothing is left to fix. |
| `config.ignored_setting` | An environment setting had a value bngsim cannot read; a default was used. | Fix or unset the environment variable the message names. |
| `equality.detection_failed` | Finding the rate-law equalities a state can leave failed; the run watches fewer of them. | Check the result where the model's rate laws switch, at a tighter `rtol`. |
| `jacobian.difference_quotient` | The analytical Jacobian is not available for this model; the run used a difference quotient. | Nothing to fix: the numbers stand, and a large model runs slower. The message says why the analytical Jacobian was not made. |
| `jacobian.difference_quotient_kept` | The run this run_until step continues failed with the analytical Jacobian and was retried; this step used the difference quotient from the start. | Nothing to fix: the numbers stand. A run that does not continue that one tries the analytical Jacobian again. |
| `jacobian.difference_quotient_retry` | The run failed with the analytical Jacobian and was run again from its start with a difference quotient, whose result it returned. | Nothing to fix: the result is the retry's and stands. Pass `jacobian='fd'` to skip the analytical attempt. |
| `jax.zero_gradients` | Model functions may give JAX zero gradients at discontinuities. | Nothing to fix: the JAX Jacobian may read zero across a discontinuity, and the solver adapts its step there. |
| `linear_solver.dense_without_klu` | A large model ran on the dense linear solver because this install has no KLU. | The numbers stand. An install with KLU, which `bngsim.capabilities()` reports, runs a large model faster. |
| `network_free.rounded_seeds` | Seed amounts that were not whole numbers were rounded half up, where NFsim and RuleMonkey run on their own truncate them. | Give whole-number seed amounts where the run is compared with NFsim or RuleMonkey run on their own. |
| `protocol.steady_state_not_reached` | A protocol's run asked to stop at a steady state reached none by its end. | Lengthen that run's time window, or do not read its end state as steady. |
| `rerun.different_backend` | A Result.rerun() ran other code (right-hand side, Jacobian, linear solver or propensities) than the run it repeats: an ODE run's numbers may differ in their last digits, and a stochastic run can take another path. | Nothing to fix where last digits do not matter; to match the run exactly, run it where the code its record's `backend` names is available (a C compiler, the same `BNGSIM_CODEGEN_JIT`). |
| `rerun.different_build` | A Result.rerun() ran on another bngsim version or build than the run it repeats. | Nothing to fix for an ODE run; for a stochastic run, compare the two as realizations, not as one run. |
| `rulemonkey.deprecated_option` | block_same_complex_binding=False with method="rm" is deprecated: RuleMonkey 4.0 removes the mode. | Leave `block_same_complex_binding` at its default, `True`, for `method="rm"`. Once bngsim takes RuleMonkey 4.0, `False` is refused there with an error. `method="nf"` keeps the option. |
| `rulemonkey.unsupported` | RuleMonkey reported a construct it does not support as written. | Read the message for the construct; the model may need another method to run as written. |
| `scan.dose_dropped` | A parameter scan cannot move the species the scanned parameter seeds: each point starts them at the state the scan started from, not at their dose. | Set each seeded species in `on_point`, as the message shows. For a scan that is not a sensitivity scan, `model.reset()` before it doses from the initial conditions instead. |
| `sens.chain_rule_dropped` | A derived parameter's expression could not be differentiated; sensitivities through it read zero along that path. | Read sensitivities through that parameter as missing, not zero; check them by finite differences. |
| `sens.chunk_split` | A group of sensitivity columns failed together and each was solved on its own. | Nothing to fix: the columns stand, at more cost. |
| `sens.crossing_jump_dropped` | The analytic sensitivity right-hand side was declined in a model with a condition whose crossing time moves; CVODES' difference quotient, which carried the columns, drops the jump at that crossing, so the columns can be wrong from it on (``switches='live'`` only). | Check the columns against a finite difference of the trajectory before relying on them. The message names what declined the analytic right-hand side; where it says that removing the decline restores the jump, remove it. |
| `sens.detection_failed` | Finding the switch, event or state crossings a sensitivity depends on failed; a gradient may miss the jump at one. | Check gradients across the model's switches and events by finite differences. |
| `sens.nan_rows` | Rows of the sensitivity tensor are NaN or infinite where the chain rule they need is not available. | Leave those rows out: they mark derivatives BNGsim cannot give. |
| `sens.one_sided` | Sensitivity columns are one-sided derivatives at a switch time that shares its instant with another or with the event that sets it, or that the run starts on. | Read those columns as one-sided derivatives at that instant. |
| `sens.output_budget` | Deriving expression output sensitivities ran past its time budget; the functions not reached refuse when selected. | Raise or disable the budget with `BNGSIM_SENS_DERIV_BUDGET_S`, as the message says, or select only the expression outputs derived in time. |
| `sens.parameters_skipped` | Parameters were left out of a sensitivity request because their columns could not mean what they say. | The message names the parameters left out and why; the result has no sensitivities for them. |
| `sens.rhs_difference_quotient` | The analytic sensitivity right-hand side was declined; CVODES' difference quotient carried the sensitivity columns. | Nothing to fix: the sensitivities stand, computed more slowly. |
| `smooth_pulse.event_reset` | A smooth bump on a variable an event assigns is placed from the variable's start and rate (``switches='live'`` only). | Check the pulse's placement where the event assigns the variable. |
| `solver.roundoff_steps` | The ODE solver took steps too small to move its clock (t + h == t); the rows after them can be wrong. | Call `result.check()`, which runs again at a tenth of the tolerance and says whether the answer moved, and read the rows from the time the message names on as suspect until it passes. Where the model allows it, run nearer t = 0, where the doubles are finer; tighter tolerances take smaller steps and make it worse. |
| `ssa.negative_count` | A species count went negative in a stochastic run. | Fix the rate laws that let a count go negative; the trajectory past it is not a stochastic process. |
| `ssa.reverse_fire` | A reaction fired in reverse because its rate law evaluated negative. | Nothing to fix if the negative rate is meant: the reaction runs in reverse so the mean tracks the ODE. Otherwise fix the rate law so it cannot go negative. |
| `ssa.rounded_counts` | Molecule counts that were not whole numbers were rounded at the start. | Give whole-number initial counts where the rounding matters. |
| `start.continues_last_run` | The run started from the state the last run left, with the clock set back. | Call `model.reset()` before the run to start from the initial conditions. |
| `start.rows_from_initial` | The rows started from the initial conditions, not the model's current state, which differs from them. | Call `model.reset()` first where the initial conditions are the start you want; the message says how to start from the current state instead. |
| `stop_condition.non_finite` | A stop condition read NaN or infinity at a sample. | Check the condition's expression for a division by zero or an overflow. |
| `stops.detection_failed` | Finding where a rate law switches on the clock, a crossing or the state failed; the integrator approaches it without a stop or a root. | Check the result where the model's rate laws switch, at a tighter `rtol`. |
| `switch.noisy_trigger` | An event trigger crosses its threshold within the rounding of its own evaluation. | Move the threshold off the extremum, or write the trigger so it does not cancel there. |
| `switch.over_budget` | A condition crosses more often than the stops one run places. | Shorten the window; past the stops placed, the integrator approaches each crossing without one. |
| `switch.scan_failed` | The scan of a time condition failed; no stop is placed for it. | Bound the step with `max_step` so the switch is not stepped over, and report the failure: it is a defect in BNGsim. |
| `switch.unread` | A condition on the clock could not be read where the scan asked. | Check the result where that condition switches, at a tighter `rtol`. |

## Remedies

| kind | keys | meaning |
|---|---|---|
| `install_package` | `package`, `command` | Install a package. ``command`` is the command to run. |
| `install_compiler` | none | Install a C compiler, or set ``CC`` to one. |
| `pass_argument` | `argument` | Call again with this argument. ``value`` is present where one value is the fix. |
| `use_name` | `name` | Use this name instead. |
| `use_call` | `call`, `name` | Use this call instead, as for a species named where a parameter was asked for. |
| `use_method` | `method` | Run with this method instead. |
| `loosen_tolerance` | none | Loosen ``rtol`` or ``atol``. |
