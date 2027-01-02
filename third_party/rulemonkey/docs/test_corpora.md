# Test corpora

RuleMonkey's correctness story rests on four independent test suites
totalling 204 BNGL models. Every check compares the RM trajectory
against a gold-standard reference:

- an NFsim ensemble, a BNG2 SSA ensemble, BNG2 ODE or a hand-rolled
  Gillespie SSA for the first three suites;
- BioNetGen's own reaction network, integrated by its ODE or SSA solver, for
  `bng_oracle`.

Every verdict is a z-score threshold. A deterministic BNG2 ODE reference is
scored on RuleMonkey's own ensemble spread, and only where it is the exact
mean; elsewhere in `feature_coverage` it is a coarse second check (25%
relative error) behind a BNG2 SSA ensemble.

| Suite | Models | Reference | Driver | Wall time |
|---|---:|---|---|---|
| `feature_coverage` | 90 | NFsim 20-rep; BNG2 SSA 10000-rep or ODE where NFsim is wrong | `harness/benchmark_feature_coverage.py` | ~3 min |
| `corpus` | 71 | NFsim 100-rep ensemble (with 2 SSA exceptions) | `harness/benchmark_full.py` | smoke 2 min / guard 15 min / full 3 h |
| `nfsim_basicmodels` | 29 | NFsim 100-rep ensemble | `harness/basicmodels.py` | ~5 min |
| `bng_oracle` | 14 | BNG2 network: ODE, or an SSA ensemble | `tests/bng_oracle/check.py` (ctest `bng_oracle`) | ~40 s |

Last full sweep of the three NFsim suites (2026-08-06): **182 / 182
PASS** at the canonical verdict thresholds. CI runs `feature_coverage`
on every pull request into `main` and every push to it. `bng_oracle`
runs as part of `ctest` in the release builds on Ubuntu, macOS and
Windows and in the ASan builds; it is registered only when CMake finds
`python3`.

## `feature_coverage` — the BNGL feature matrix

90 small, fast models (`tests/models/feature_coverage/*.bngl`),
designed to exercise every BNGL feature and every feature
interaction RM has historically been wrong about.  Each model is
≤ 600 molecules and runs in seconds.  Reference data is vendored
in-tree at `tests/models/feature_coverage/reference/`.

Models break down by family:

| Prefix | Count | Purpose |
|---|---:|---|
| `ft_*` | 53 | One feature per model — the breadth coverage |
| `edg_*` | 20 | "Edge cases designed to break RM" — stress probes added in 3.1.0 |
| `combo_*` | 8 | Feature combinations that have caused past regressions |
| `ss_*` | 5 | Steady-state / longer-time-scale variants |
| `nf_*` | 4 | Network-free-only constructs (NFsim ref only) |

Each model carries its own NFsim reference. The 14 models NFsim gets
wrong or refuses (`NFSIM_UNRELIABLE` in the harness) are scored on BioNetGen's
own network instead: the same time-integrated z against a 10000-rep BNG2 SSA
ensemble, with the BNG2 ODE as a 25% relative-error second check, or against
the ODE alone for the two models BNG2's SSA cannot run (`time()` and `tfun()`
rates). The `--full` mode of the harness cross-checks every model against
ODE and SSA references.  Per-model rationale lives in `EDG_RATIONALE.md`
inside the model directory.

```bash
python3 harness/benchmark_feature_coverage.py            # all 90, ~3 min
python3 harness/benchmark_feature_coverage.py --tier base   # 53 base ft_* models only
python3 harness/benchmark_feature_coverage.py ft_bond_wildcards combo_strict_product_plus
```

This is the suite to run when iterating on a fix.  CI runs it on
every pull request into `main` and every push to it.

## `corpus` — real-world rule-based models

71 models from the literature and from research lab benchmarks
(`tests/models/corpus/*.bngl`) — TLBR, BLBR, EGFR, T-cell receptor
signalling, Posner-Goldstein cooperativity, etc.  These are the
"would my real model run on RM?" canary; sizes range from
~100 molecules to ~10⁵.

Reference is a 100-replicate NFsim ensemble (`tests/reference/nfsim/`),
with two per-model exceptions:

| Model | Reference | Why |
|---|---|---|
| `toy_jim` | hand-rolled Gillespie SSA | NFsim over-counts `K(Y~P)` by ~12% on the disjoint transphosphorylation pattern. SSA confirmed RM is correct (`harness/ssa/toy_jim_ssa.py`). |
| `rm_tlbr_rings` | hand-rolled Gillespie SSA | The NFsim of 2026-04 under-counted on disjoint + symmetric ring-closure patterns (RuleWorld/nfsim#62). SSA confirmed RM is correct (`harness/ssa/rm_tlbr_rings_ssa.py`). NFsim 2.0.1 has the fix and agrees with the SSA without `-utl`; with `-utl 5` it is far off (PROVENANCE.md). |

See [`tests/reference/nfsim/PROVENANCE.md`](https://github.com/richardposner/RuleMonkey/blob/main/tests/reference/nfsim/PROVENANCE.md)
for the full provenance.

The driver supports three tiers, chosen by wall budget:

| Tier | Models | Reps | Wall | When to run |
|---|---:|---:|---|---|
| smoke | 8 | 2 | ~2 min | Tight-loop iteration on a fix; catastrophic-regression catch only |
| guard | 29 | 3 | ~15 min | Pre-commit gate; must stay green |
| full | 71 | 10 | ~3 h | Pre-release; declares a fix done |

```bash
python3 harness/benchmark_full.py --tier smoke             # 2 min
python3 harness/benchmark_full.py --tier guard             # 15 min
python3 harness/benchmark_full.py --tier full              # 3 h, 10 reps
python3 harness/benchmark_full.py --tier full --adaptive   # inflates reps for noisy models
python3 harness/benchmark_full.py tcr ensemble             # specific models
```

Tier membership is defined inline in the `SMOKE_MODELS` /
`GUARD_MODELS` Python lists at the top of `benchmark_full.py`.

The verdict metric is a per-model time-integrated z-score
(`tz_max`) compared against an adaptive threshold derived from a
self-split noise floor (`tests/reference/nfsim/noise_floor.tsv`).
When the calibration file is absent the harness falls back to a
flat `T = 5` threshold with a warning.

## `nfsim_basicmodels` — the inherited NFsim regression suite

29 models (`tests/models/nfsim_basicmodels/*.bngl`) derived from
NFsim's own `validate/basicModels/` regression suite — small,
purpose-built tests that NFsim used to verify specific behaviours of
its rule engine. The suite was inherited when RuleMonkey was forked
from NFsim and is preserved here as one of four test corpora.

The 29 models cover: simple binding / unbinding / phosphorylation,
multiple identical sites and dimerisation, ring closure, explicit
and implicit cross-phosphorylation, species deletion / synthesis,
mRNA monomer connectivity, function and parameter handling, and
several intramolecular and edge-case feature checks.  Per-model
names, simulation times, and flags are in
`tests/reference/basicmodels/sim_params.tsv`.

Seven upstream NFsim tests are deliberately excluded (r27 / r28 /
r31 / r33 / r34 / r35 / r36) — see
[`tests/reference/basicmodels/PROVENANCE.md`](https://github.com/richardposner/RuleMonkey/blob/main/tests/reference/basicmodels/PROVENANCE.md)
for the per-test rationale.

```bash
python3 harness/basicmodels.py                # all 29 models
python3 harness/basicmodels.py --batch 1..20  # contiguous slice
python3 harness/basicmodels.py r07 r25        # specific ids
python3 harness/basicmodels.py --reps 10      # more RM reps
```

`basicmodels.py` is a thin wrapper around `benchmark_full.py` that
points the same verdict logic at the basicmodels reference
directory.

## `bng_oracle` — BioNetGen's own answer

14 models (`tests/bng_oracle/models/*.bngl`) whose expected behaviour comes
from BNG2.pl's `generate_network()` expansion rather than from an NFsim
ensemble. A model belongs here when NFsim is wrong about it. An NFsim
reference would then be permanently red for the wrong reason, and would pull
RuleMonkey back onto the defect a fix just removed. A model that merely agrees
with NFsim belongs in the other suites.

Each model records one of two reference kinds:

- **`ode`**: the network integrated by BioNetGen's ODE solver. This is the
  default, and valid when populations are large enough for the ODE to be the
  mean of the SSA.
- **`ssa`**: a committed mean and SEM from an ensemble of BioNetGen network
  SSA runs. Used for models that run at a handful of complexes, where the ODE
  answers a different question, or where fluctuations feed back into the rate.

The models pin:

- per-complex counting of context patterns (#33, #42, #52), including the
  propensity following that count in the same event when a bond forms or
  breaks out of the event's own reach;
- whole-species deletes, and partial deletes without `DeleteMolecules`;
- the `+` and `.` between product patterns (#102, #104), including on rings
  a rule cannot part, and rules whose products can never form (#105);
- the Arrhenius rate law as BNG2's network builds it (#107, #109).

The per-model table, with what each column pins, is in the suite's
[README](https://github.com/richardposner/RuleMonkey/blob/main/tests/bng_oracle/README.md).

```bash
ctest --preset release -R bng_oracle                        # as CI runs it
python3 tests/bng_oracle/check.py --driver build/release/rm_driver
BNG2=~/Simulations/BioNetGen-2.9.7/BNG2.pl \
BNG2_SSA=~/Simulations/BioNetGen-2.9.3/BNG2.pl \
    python3 tests/bng_oracle/generate_references.py          # regenerate
```

Scoring is a z on the difference of two means: RuleMonkey's ensemble SEM is
combined with the reference's own in quadrature, so an SSA reference is not
treated as exact. Each model failed by more than ten standard errors
against the engine before its fix.

## C++ smoke tests

A ctest suite runs as part of every build.  The ones covering the
model-configuration surface:

| Test | What it checks |
|---|---|
| `smoke_test` | Engine loads `A_plus_A.xml` and steps a short simulation without crashing |
| `set_param_test` | Parameter overrides reach the engine for Ele / MM / initial-conc / eBNGL-energy paths; derived-parameter cascades work in declaration and reverse-dependency order; BNG2 `expr=` derivations re-derive seed amounts; clearing an override un-bakes a prior run; unknown names throw; mid-session add_molecules conserves mass |
| `short_span_test` | A run of 1e-15 time units or less records its course and not the seed state at every sample (issue #225): with k and 1/t_end scaled together by 2^40 to 2^200, the counts are exactly those at k = 1, on the grid and at `sample_times` |
| `local_rate_drift_test` | A local-rate rule keeps firing at its small per-molecule terms once a term 1e17 times larger has gone (issue #226): one pool each for the first reactant's sum, a large term that comes and goes, the second reactant's sum and the per-complex sum, against closed forms |
| `sampler_growth_test` | The tree a rule draws its molecules from keeps every count when it grows in an event that also deletes a molecule (issue #244), for rules of one and of three reactants; checked by the recount audit, so in debug and ASan builds only |
| `param_expr_gate_test` | Corpus-wide: a no-op `set_param` switches the cascade onto `<Parameter expr=>`, and no model's parameters may drift off their loaded `<Parameter value=>` when it does (issue #23); then each parameter in turn is overridden by a tenth, and no override may be refused (issue #258) |
| `param_operators_test` | A derived parameter written with an operator only BNG2 has (`**`, `!`, `~`, `~=`) follows `set_param`, `set_params` and `parameter_scan` to BNG2.pl 2.9.6's values, and so do the rates and seed amounts behind it; `clear_param_overrides` restores the loaded ones; an override that reaches an expression with no value is refused, naming the parameter and its text, and sets nothing |
| `param_disagreement_test` | An override that reaches a parameter whose `expr=` did not give its own `value=` at load is refused by `set_param`, `set_params`, `parameter_scan` and `bifurcate`, naming the parameter and both numbers, and leaves the overrides as they were (issue #258): texts the test edits by hand. Any other override gives BNG2 2.9.7's values, also in a condition on a zero written `0.0`, which BNG2 counts as true, there or passed on by another parameter, until an override sets it to 0 (issue #275), and for `(a>1)&&d` as 2.9.5 writes it (issue #270), and where the eight digits of `value=` would give others: a condition on `third*3==1`, remaining fractions, a difference that the override magnifies, and what derives from a parameter that is refused, once that one is set |
| `function_parameters_test` | Functions, energy patterns and Arrhenius rates read the full values of the parameters, not the eight digits in the XML (issue #269). A function of parameters only, one that reads an observable, one that reads another function, a condition on `third*3==1` and a table read at 1/3 give what BNG2.pl 2.9.7 prints; a run is the same, digit for digit, as one with the energies' values written out, for a rule expanded at load and for one on the exact path; and both hold after `set_param` and after the overrides are cleared |
| `bng2_number_test` | A number whose exponent only BNG2 reads (`1D3`, `2F-1`) is refused by name in a function, an energy pattern, a parameter's `value=` and `evaluate_expression`, in a model that has parameters `D3` and `F` for it to be mistaken for; written with an E it is that number |
| `negative_base_test` | A negative number raised to a power is read as BNG2.pl means it in XML from 2.9.3, which writes `(-2)^k` as `-2^k` (issue #261): two functions give BNG2 2.9.6's values at the loaded `k` and after `set_param`, and a run with such a text in a global function, a local one and an energy pattern is the run of the same model with the brackets put back, which it would not be with any one of the three misread |
| `nan_refusal_test` | A table function at a NaN index reads NaN for both step and linear methods, and the run is refused on it as a NaN rate (issue #146); a NaN parameter is refused at load and from `set_param`, which leaves the overrides as they were; `set_params` takes overrides that feed one derived parameter as one change, and a refusal from it sets nothing (issue #159); BNG2's `value="NaN"` is refused and `"Inf"` loads as infinity; a NaN, negative or past-INT_MAX seed amount is refused |
| `tfun_expression_test` | A table function's expression is computed whole or refused (issue #263): two `tfun()` calls in one expression, as BNG2 2.9.7 and 2.9.3 spell them, are refused at load by the function's name, and one that does not compile (`**`, `!`, `~=`, an unknown name) stops the run; up to 3.15.0 each ran as the bare table value. A table inside an expression, and two tables in functions of their own, give BNG2 2.9.7's values |
| `param_resolution_test` | A `<Parameter value=>` that cannot be resolved is refused at load, naming the parameter, its value and the reason: a `distrib_*` draw, an undefined symbol, a syntax error, and dependency cycles (one that settles, one that does not, a self-reference, and one reached from outside it); a chain declared in reverse dependency order and BNG2's `Inf` literal still load. `rm_driver` exits non-zero with the message |
| `negative_rate_test` | A negative, NaN or infinite rate is refused, naming the rule (issue #147): a function rate law that goes negative mid-run, in `run()`, `run_ensemble()` and a session, which it ends; a rate constant; a local rate law; a FunctionProduct rule's second factor; and a local rate's running sum that rounds just below zero is not |
| `refused_edit_test` | `add_molecules`, `add_species`, `remove_species` and `set_species_count` end the session when the change makes a rate negative (issue #256), and a new session given the same changes in an order no rate refuses decays as its closed form says; a call refused for its arguments changes nothing, and the run goes on as if it had not been made |
| `fixed_species_cost_test` | A Fixed species costs an event nothing for its count (issue #217): the same run takes as long with `$L(r)` at 100,000 as at 1,000, where the clamp used to scan all of them after each event (59x). `L(r)` is back at its count after every change a session can make to the pool. Skips the timing in Debug, ASan and TSan builds |
| `initial_amount_test` | Seed-species introspection and pin/release; pins outrank parameter derivations, reach the engine, cover literal `concentration=` and `Fixed="1"` clamp targets, and un-bake on clear |
| `save_load_test` | A save/load continuation matches the same session continued in process, sample for sample; XML mismatch is refused via the schema fingerprint; pre-V2 state files are refused |

```bash
ctest --preset release       # whole suite, ~80 s; bng_oracle is half of it
ctest --preset asan          # same tests under AddressSanitizer + UBSan
```

Both presets are wired into CI (`.github/workflows/ci.yml`).

## When to run what

- **Editing engine code or fixing a bug**: `feature_coverage`
  (always) plus `--tier smoke` for fast catastrophic-regression
  detection.
- **Before pushing a fix**: `--tier guard` (15 min) is the
  pre-commit gate.
- **Before declaring a release**: `--tier full` (3 h) plus
  `feature_coverage` plus `nfsim_basicmodels`.  This is the
  182/182 verification that backs the release notes.
- **Adding a new feature**: write a `feature_coverage/ft_*` model
  for it and a `combo_*` or `edg_*` if it interacts with an
  existing feature in a non-obvious way.
- **Fixing behaviour where NFsim is wrong**: add a `bng_oracle`
  model, with BioNetGen's network as the reference.

## Which BioNetGen

CI and the scripts run BioNetGen 2.9.7, the current release. The BNG2
references, and the XML BNG2 writes for `feature_coverage` and `bng_oracle`,
come from 2.9.5, except `local_two_tags`, which is 2.9.6's (issue #186: 2.9.6
binds a called local function's arguments by position, where 2.9.5 kept a
binding made further out, RuleWorld/bionetgen#376). 2.9.6 writes the
`feature_coverage` XML differently for 58 of the 90 models: 57 gain
`direction="-1"` on the reverse half of a reversible rule, which RuleMonkey
does not read, and `edg_deep_param_chain` writes `a3` and `a4` as constant
Parameters where 2.9.5 wrote Functions (RuleWorld/bionetgen#344). It adds
`direction="-1"` to 4 of the `bng_oracle` models. RuleMonkey's trajectories
are byte-identical on the two releases' XML for all of them. The rest differ
only in the version line and in the order of a Function's Arguments, which
BNG2 writes in Perl's hash order and which changes from one run to the next.
On `local_two_tags`, 2.9.6's ODE output for the columns the binding does not
change differs from 2.9.5's by less than 3 parts in a billion.

2.9.7 writes the XML of all 90 `feature_coverage` models and all 31
`bng_oracle` models as 2.9.6 does, but for that order and for `ft_tfun`, whose
table function gains a `<Reference>` to the observable that indexes the table.
RuleMonkey's trajectories are byte-identical on the two releases' XML for all
121. 2.9.7 also gives the 25 committed `ode` references of `bng_oracle` byte
for byte.

There are three further exceptions to 2.9.5, two of them for defects in it:

- **No SSA reference comes from 2.9.5.** `bng_oracle`'s `ssa` references, and
  those under `feature_coverage/reference/ssa/`, are BioNetGen 2.9.3's. In
  2.9.5's network SSA (`run_network -p ssa`), runs started from different seeds
  are not independent, so the mean of an ensemble over seeds is wrong. For
  `0 -> A()` at rate 1 on a 0.01 output grid, seeds 2, 3, 4, 5, 7, 8, 9, 10, 14
  and 16 all put the first event at t = 0.89; 2.9.3 gives 20 different times
  for seeds 1-20. At rate 50, sampled once at t = 2.5, seeds 1-100 average
  116.05 against an exact 125 (2.9.3: 123.27). At rate 0.5, sampled every
  2.5, none of seeds 1-200 has fired by the first sample, where 71% should
  have. The cause, reported as
  [RuleWorld/bionetgen#367](https://github.com/RuleWorld/bionetgen/issues/367),
  is that 2.9.4 and 2.9.5 seed with `rand()` instead of `random()`. On macOS
  the first `rand()` after `srand(seed)` is 16807·seed for small seeds, so the
  first waiting time is set by the seed rather than drawn, and the seeds 1..N
  our generators use are exactly the case that goes wrong. Linux is untested.
  `tests/bng_oracle/generate_references.py` and
  `harness/benchmark_feature_coverage.py` therefore take the SSA install
  separately, as `BNG2_SSA`, and refuse 2.9.4 and 2.9.5 for it. 2.9.6 draws
  from a portable generator (RuleWorld/bionetgen#371): at rate 0.5, seeds
  1-100 give 25 zeros at t = 2.5 and a mean of 1.23, against an exact 28.7%
  and 1.25, where 2.9.5 gives 100 zeros. The scripts accept it and 2.9.7,
  and the existing SSA references stay 2.9.3's. 2.9.7's ensembles for the six
  `ssa` models of `bng_oracle` agree with them (largest z 2.54 over 106
  values).
- **`ft_mm_ratelaw_sym`'s ODE reference is 2.9.3's.** 2.9.5's `run_network`
  refuses a Michaelis-Menten reaction with other than two products ("Incorrect
  number of reactants or products for reaction type"), and this model's has
  four. BNG2.pl 2.9.5 writes the same network as 2.9.3, byte for byte.
- **The XML under `tests/cpp/`, `tests/reference/` and `Testing/` is as 2.9.3
  wrote it.** For each of the 163 BNGL models behind it, 2.9.5 writes the same
  XML but for two attributes RuleMonkey does not read (`output` on
  `<Observable>`, `automorphisms` on an observable's `<Pattern>`), a `>` in an
  attribute escaped as `&gt;` (4 models), and a leading unary minus
  parenthesized, `(-1)` for `-1` (2 models). On those six, RuleMonkey's
  trajectories are byte-identical on the two. The order of parameters and
  functions is unchanged: 2.9.5's `writeXML` is no more dependency-ordered than
  2.9.3's.

Where both versions run a model, 2.9.5's ODE output is byte-identical to
2.9.3's. That holds for every ODE reference in `feature_coverage` and
`bng_oracle`, and for `edg_time_dependent_rate`, whose time() rate both refresh
only at output steps.

BNG2.pl loads its Perl modules and `run_network` from `$BNGPATH` when that is
set, and from its own directory only otherwise. With `BNGPATH` pointing at
another install, a BNG2.pl runs that install's BioNetGen: 2.9.5's BNG2.pl with
`BNGPATH` at a 2.9.3 tree prints "BioNetGen version 2.9.3". The scripts that
run BNG2 set `BNGPATH` to the directory of the BNG2.pl they run.

## Reference data layout

```
tests/
  models/
    feature_coverage/{ft,edg,combo,ss,nf}_*.bngl    # 90 BNGL sources
    corpus/*.bngl                                    # 71 BNGL sources
    nfsim_basicmodels/v*.bngl                        # 29 BNGL sources
  reference/
    nfsim/
      xml/*.xml                                      # XML for all 71 corpus models
      ensemble/{model}.{mean,std,tint}.tsv           # NFsim 100-rep aggregates
      noise_floor.tsv                                # adaptive threshold calibration
      sim_params.tsv                                 # per-model t_end, n_steps, flags
      summary.tsv                                    # per-model NFsim wall times
      PROVENANCE.md                                  # generation history + SSA exceptions
      MANIFEST.tsv                                   # SHA-256 of each vendored file above
      replicates/                                    # per-rep trajectories (gitignored, 1.9 GB)
    basicmodels/
      xml/r*.xml
      ensemble/r*.{mean,std,tint}.tsv
      sim_params.tsv
      MANIFEST.tsv
      replicates/                                    # gitignored
      PROVENANCE.md
    rm/
      summary.tsv                                    # RM wall times for the timing comparison
  bng_oracle/
    models/*.bngl                                    # 14 BNGL sources
    xml/*.xml                                        # BNG2-written XML
    reference/{model}.{mean,sem}.tsv                 # BNG2 network ODE or SSA reference
    check.py                                         # scorer (ctest bng_oracle)
    generate_references.py                           # regenerates xml/ and reference/
```

The `.tsv` aggregates are the canonical artifacts; the `replicates/`
directories are disposable scratch held locally only when actively
regenerating references.

Each NFsim reference root (`nfsim`, `basicmodels`, and
`feature_coverage/reference`) carries a `MANIFEST.tsv` of SHA-256
hashes, and the harness
verifies the tree against it before running anything — a hand-edited
reference would otherwise shift a parity verdict with nothing to say it
had.  The manifest covers the vendored files only: `replicates/` is
absent on a clean clone and several gigabytes on a machine that just
regenerated an ensemble, so hashing it would fail the gate in both
directions over files no verdict reads.  The trees are
marked `-text` in `.gitattributes` so that a checkout cannot rewrite the
bytes the hashes were taken over — without that, Git for Windows' CRLF
conversion faults every text file in every tree.  `ctest`'s
`ref_manifest_test` checks each committed manifest against its tree, and
the eol attribute alongside it, which is where a manifest that reached
outside that coverage now surfaces (issue #63).
To rewrite one after an intentional reference change, re-run its harness
with the manifest-writing flags — `--generate-refs` / `--force-refs` for
`feature_coverage`, `--no-verify-manifest --write-manifest` for
`benchmark_full` / `basicmodels`.
