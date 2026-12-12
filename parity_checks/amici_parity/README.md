# `amici_parity` — bngsim vs AMICI (SBML ODE + forward-sensitivity parity)

Cross-engine correctness + efficiency of bngsim's ODE path against
[AMICI](https://github.com/AMICI-dev/AMICI), the SBML/CVODES reference. The AMICI
sibling of `rr_parity` (bngsim vs RoadRunner): same bngsim adapter, same
`_core.differ` oracle, same SBML corpus and HTML matrix format — only the
*reference* engine changes. The AMICI reference build is
pinned to `AMICI-dev/AMICI@7fb8c571a` (`v1.2.0-22-g7fb8c571a`, AMICI main; not the 1.2.0 release, which has an event regression) — see `AMICI_PIN.json`.

The suite runs **two independent jobs** over the same corpus:

| Job | Compares | Runner | Report | Page |
|---|---|---|---|---|
| ODE | state trajectories `x(t)` | `amici_run.py` | `runs/report_ode.json` | `runs/amici_matrix.html` |
| forward sensitivity | the tensor `dx_i(t)/dp_j` | `amici_sens_run.py` | `runs/report_sens.json` | `runs/amici_sens_matrix.html` |

They share the corpus, the oracle, the verdict taxonomy and the cold/warm timing
taxonomy; they differ in the quantity under test. See
[Forward-sensitivity job](#forward-sensitivity-job-amici_sens_runpy) below. The
older, `.net`/BNGL-driven sensitivity **benchmark** (a 4-model timing table for
the paper, not a corpus sweep) still lives separately at
`benchmarks/suites/forward_sens`.

## Why AMICI is a useful second reference

rr_parity proves bngsim against one oracle (RoadRunner). AMICI is an *independent*
SBML ODE engine with a different internal design, so it adjudicates models RR
can't disambiguate. Where bngsim ≡ RoadRunner but AMICI diverges (or vice versa),
the suite localizes a real cross-engine difference that a single reference would
hide. AMICI's design also contrasts sharply with RR on the axes the matrix shows:

| | bngsim | RoadRunner | AMICI |
|---|---|---|---|
| RHS backend | ExprTk / cc / MIR | LLVM JIT | **per-model C++ (gcc/clang)** |
| Jacobian | analytical | finite-difference | **analytical (symbolic)** |
| Linear solver | Dense / KLU / LAPACK | dense (built-in LU) | **KLU (sparse)** |
| model build | ~ms–s | ~tens of ms (JIT) | **~20 s (C++ compile, cached)** |

## How it works

Each job runs **both** engines in one disposable subprocess and compares them
directly with the shared `_core.differ` protocol (combined abs+rel per-cell
tolerance + fail-fraction budget + hard ceilings), both forced to a tight shared
integration tolerance (`rtol=1e-9`, `atol=1e-12`). The verdict is derived from
per-engine status — AMICI is the existence proof:

```
both ran, within tolerance ................. PASS
both ran, metric over tolerance / non-finite DIFF
both ran, species/time grids disjoint ...... DIFF (loud, value=inf)
bngsim raised, AMICI ran ................... EXCEPTION (actionable bngsim bug)
bngsim ran, AMICI raised ................... REFERENCE_FAILED (no oracle; non-scoring)
both raised ................................ BAD_TEST (no signal; non-scoring)
wall-clock cap exceeded .................... TIMEOUT
```

The trajectory compared is AMICI's state vector `rdata.x` (named by
`rdata.state_ids`), aligned to bngsim by SBML id over the intersection species —
the same partial-overlap contract rr_parity uses for RoadRunner's floating-species
emission. Two build flags are pinned for parity:

- `compute_conservation_laws=False` — keep every species an independent state, so
  the AMICI state set matches what bngsim/RR emit (CL elimination would drop the
  eliminated species from `rdata.x` and shrink the compared set).
- `observation_model=[]` — no observable / likelihood model. We compare *state
  trajectories*, which AMICI computes identically with or without observables;
  AMICI's default would also build its parameter-estimation likelihood layer
  (`y`/`sigmay`/`Jy`/`dJydy`, the NLL and its derivatives) which forward
  simulation never uses and for which bngsim/RR build nothing comparable. Skipping
  it makes the build a true pure-ODE cost (≈halves compile on small models) and
  keeps the comparison apples-to-apples. The analytical Jacobian and state
  dynamics are unaffected.

### No AMICI source patch needed — its build self-times

Unlike RoadRunner — whose `RoadRunner(xml)` fuses parse+interpret+JIT, forcing a
C++-instrumented build to split them — AMICI **self-times every build phase** via
its `@log_execution_time` decorator. We lower AMICI's build loggers to DEBUG and
capture those records to decompose the otherwise-opaque `sbml2amici()` into a full
per-phase breakdown — no AMICI source patch, since the only C++ step (the compile)
is itself a single timed phase:

```
parse     = "loading/validating SBML"          # libSBML parse
interpret = "processing SBML *"                 # SBML → symbolic model
jac       = "computing dwdx/dxdotdw/…"          # analytic-Jacobian symbolic chain
codegen   = "generating cpp code" − jac         # C++ source emission only
compile   = "compiling cpp code"                # cmake + ninja + swig + link  ← dominant
load      = import_model_module(...)            # load the compiled .so
integrate = cold + warm model.simulate() reps   # shared cold/warm taxonomy
```

Empirically the **compile dominates** (~95% of build on small models — a ~20-30 s
floor that is the per-model C++ build, not the symbolic work), while the analytic-
Jacobian derivation is milliseconds (and grows with model size). `rdata.cpu_time`
(pure CVODES, ms) cross-checks the Python-wall integrate numbers. Headline
efficiency is the **warm** (per-integration) cost.

The report retains this full split, but the **matrix display folds `codegen` +
`compile` + `load` into a single "RHS build" row** — compilation is a *sub-step*
of building the callable RHS/Jacobian evaluator, not a peer phase, so showing them
as separate rows is misleading (and bngsim can't be split that way: it reports one
inseparable `codegen` number, and ExprTk has no compile at all). "RHS build" thus
means the same thing for every engine: generate the evaluator code and compile it
(bngsim: ~ms ExprTk / ~s native-C; AMICI: ~20 s C++). The Jacobian *derivation* is
its own row; parse and interpret stay separate too.

### Compiled-model cache

AMICI generates and compiles a bespoke C++ extension per model. These are cached
on disk in `amici_cache/` keyed by SBML-content hash (gitignored), so the first
sweep pays the cold compile and every re-run is load-only.

### Both engines start at the SED-ML initial time (issue #1564)

On 19 corpus jobs the SED-ML outputStartTime, the manifest's `t_start`, is later
than its initialTime, `initial_time`: BIOMD0000000042 is on [120, 300], 569 on
[1e-5, 1e-2], 878 on [25000, 33000]. Each engine takes the start it is handed as
the time the model's initial state holds at. Handed `t_start`, both solved the
initial state placed at the output start: nothing before it happened, and
BIOMD0000000834's `H := 1.8` at `t >= 200` (window [400, 700]) never fired. The two
agreed, so the rows passed, but about a different problem from the SED-ML's.

Both jobs now integrate from `initial_time` (`_amici_common.initial_time`) and
compare `n_points` over `[initial_time, t_end]`, as rr_run has since GH #19 and
copasi_run since #1550. A job file predating the field integrates from `t_start`.
On the 19 jobs:

| | ODE job | sensitivity job (both methods) |
|---|---|---|
| `REFERENCE_FAILED` → `PASS` | 943 (AMICI's integrator had failed from the output start) | — |
| `PASS` → `REFERENCE_FAILED`, `AMICI_TOO_MUCH_WORK` | 042, 691 | 691, 878 |
| unchanged | the other 16: 12 `PASS`, 4 `REFERENCE_FAILED` (878's on `AMICI_TOO_MUCH_WORK`, as before) | the other 17 |

834 still passes, now with its event: `AMICI through 1 event instants`. The new
refusals are AMICI running out of steps over the longer horizon, not a bngsim
difference: rr_parity, which has integrated these jobs from `initial_time` all
along, passes bngsim on 042, 691 and 878, where bngsim takes 11,940, 173,344 and
154,852 steps in all. For AMICI, `max_steps` (10,000 at its default in the ODE job,
100,000 in the sensitivity job, #339) is CVODES' hard step limit, and it hits it:
`AMICI_TOO_MUCH_WORK`. For bngsim it is a batch the core resumes from while the run
advances, not a ceiling, so it cannot refuse this way. They join Class 1's
integrator bailouts in [AMICI_KNOWN_ISSUES](AMICI_KNOWN_ISSUES.md).

### AMICI runs through the event instants (issue #1542)

AMICI rewrites a `time == c` trigger as `(time >= c) && (time <= c)`. That trigger
function, `min(t − c, c − t)`, touches 0 at `c` without changing sign. CVODES
reports it only when a step ends exactly on `c`, and AMICI stops a step there only
at an output time (or at another event's fixed trigger time). bngsim fires it wherever `c` falls (#1015). So on a job grid
with no sample at `c`, AMICI skipped the dose or dilution and the row scored as a
bngsim `DIFF`. BIOMD0000000816, 817, 928 and 1059 went PASS → DIFF that way between
0.15.1 and 0.17.0.

`amici_run.py` therefore passes `through_event_instants=True`, as `rr_run.py` does
for RoadRunner's identical miss (#1024). `amici_ode` adds the instants
`_rr_common.event_instants` finds to AMICI's output times and returns only the
job-grid rows, so the compared grid is unchanged. The instants are computed with
AMICI's own values: parameters and compartments as AMICI integrates them
(`amici_value_of`), and numbers written in a trigger as AMICI reads them, at most
15 significant digits (`amici_literal_of`). A row's comment says
`AMICI through N event instants`, N being the output times added. A model with no
time comparison in a trigger runs exactly as before.

`amici_sens_run.py` runs AMICI's sensitivity run through the same instants (issue
#1571). Until then it missed the same events there: BIOMD0000000816, 817 and 928
read `DIFF` in the sensitivity job, `state DIFF` included, while the ODE job
passed them, and now read `PASS` on both corrector methods (1059 is a declared
bngsim refusal there, `UNSUPPORTED`). Both runs take their output times from one
helper, `_amici_common.output_times`, so they cannot drift apart.

Three limits, each leaving the row as it was on the grid alone:

- An instant within 1e-12·max(1, |t|) of another output time is left out. AMICI
  can fail a run (status −99) whose output times sit a few ulps apart once an
  event fires at the first: a parameter 6 ulps below a grid time does it. Not
  always (`time == 0.3` beside a grid time one ulp on runs and fires), so the
  guard is conservative.
- `time != c` is not helped. AMICI's `|t − c|` leaves 0 without a sign change, so
  no output time makes it fire.
- An equality whose residual AMICI does not compute as exactly 0 at the instant,
  such as `time − 0.1 == 0.2`, is not helped either.

### The sample on a strict trigger's onset is not judged (issue #1557)

At t = c a trigger `time > c` is false. The event has not fired yet, so bngsim and
RoadRunner report the state before it at a sample on c. AMICI's importer turns `>`
and `>=` into the same root function, `time − c`, so it fires at c and reports the
state after it. All three fire the event at c, and they agree from the next sample
on. A closed `time >= c` is true at c, and all three report the state after the
event there.

So at that one sample the engines disagree about which side of a jump to report,
not about the solution. BIOMD0000000104, 125, 563, 860 and 862 each read `DIFF`
on that one cell and no other. 563's onset is its last sample, `t_end = 10`.

`_rr_common.strict_onsets` finds the onsets in the SBML: the boundaries where a
strict comparison of the clock is false and turns true just after. That is
`time > c`, `c < time`, the same for an affine form of time (`(10 − time) < 5`), and
the level a `rem` of one rises through. A closed comparison is not an onset, and
neither is a strict one that turns false (`time < c`). The reader is the one
`event_instants` uses, so the two cannot disagree about what a trigger compares.
Each comparison is read alone. Under an `and`, a boundary is named even where the
rest of the trigger holds the trigger false, which costs a judged sample and
never misses an onset. Under a `not` an onset can be missed, but AMICI imports no
trigger with `not` in it, nor one with `rem` or `floor`.

`amici_ode` records the job-grid samples on an onset as `strict_onset_samples`. It
values the boundary the way AMICI does, and a sample within
1e-12·max(1, |c|) of c counts as on it. `amici_run.py` leaves those rows out of the
verdict. Its tallies, the ranges the movement gate uses and `NO SIGNAL` are over the
other rows. The row comment says what leaving them out changed:

```
5 sp; fail 0/5000 (hard 0, soft 0, forgiven 0); err/movement 6.2e-09; AMICI through 1 event instants | strict onset not judged at t = 1 (rescued 1 DECISIVE; GH #1557)
```

`rescued` counts the failing cells on those rows, read off the whole grid with the
rows forgiven through `differ`'s `forgive_mask`. `DECISIVE` means the whole grid is
a `DIFF` and the judged rows are not. A row with a cell that disagrees on a
non-finite value (finite on one side only, or a different blow-up on each) is judged
anyway, since no reading of a jump puts a NaN or an inf on one engine, or a different
one on each. The
matrix says the same in plain English, and keeps quiet about an onset that cleared
nothing on a `PASS`.

Over the corpus, 22 jobs have a sample on an onset. Five go `DIFF` → `PASS`. On
four of them the event's effect is judged from the next sample on. BIOMD0000000563's
onset is its last sample, and its jump there is all that moves on the grid, so it
reads `PASS` with `NO SIGNAL`, as rr_parity's row for it does. BIOMD0000000318
stays a `DIFF`: AMICI is off on nearly every cell there (Class 2). The other 16 keep
their verdicts.

The rule is scoped. It turns off one sample per onset. A per-row
`COMPARISON_ARTIFACT` would turn off the whole row, and at `max_rel` 1.0 that
leaves the AMICI check on the model blind. RoadRunner still judges the onset
sample, because rr_parity is unchanged: bngsim's reading there is checked against
an engine that reads `>` strictly.

The forward-sensitivity job applies the same rule, to the state and to the
sensitivities (issue #1571): see
[its section](#the-sample-on-a-strict-onset-is-not-judged-there-either-issue-1571).

## Overrides — departure from rr_parity

Only the engine-agnostic **`tol`** overrides (ill-conditioned IVPs, applied to
both engines) are honored. rr_parity's `known_artifact` / `invalid_reference` /
`no_oracle_adjudicated` overrides are calibrated against *RoadRunner*; applying
them here could mask a genuine bngsim-vs-AMICI difference, so they are **not**
applied. AMICI adjudicates every model independently.

### AMICI-calibrated dispositions (`amici_dispositions.py`)

That reasoning is sound and unchanged — but for a long time there was no
**amici-calibrated** path either, so when *AMICI* was the wrong engine the row had
nowhere to go and scored as a bngsim `DIFF` (issue #380). `amici_dispositions.py`
is that path. It is read by the runners directly and deliberately **not** baked
into the job manifest the way rr_parity's `overrides.py` is: the SBML manifest is
shared with rr_parity, and an AMICI-calibrated entry written into it would leak
into that suite.

Three dispositions. The difference is which engine (if either) is at fault, and
whether there is an answer to be at fault about:

| entry | what it means | the row becomes |
|---|---|---|
| `INVALID_REFERENCE` | AMICI ran and returned finite numbers, but a defect in its own handling of the model makes them unusable as an oracle | a `DIFF` becomes `REFERENCE_FAILED` + `reference_refusal=invalid_result` |
| `COMPARISON_ARTIFACT` | neither engine is wrong; the residual is a cell no oracle can resolve | a `DIFF` becomes `PASS`, reason recorded |
| `NO_GROUND_TRUTH` | over the job's horizon the model has no solution a double-precision integrator can follow, so neither engine's answer is an oracle | a `DIFF` *or* a `PASS` becomes `BAD_TEST`, reason recorded; the matrix draws it `NO TRUTH` |

`REFERENCE_FAILED` and **not** `PASS`, because `PASS` would assert the engines
agreed and they did not — this is the mirror of what #319/#323 did for bngsim's
own declared refusals (`UNSUPPORTED` rather than a silent `EXCEPTION`): name the
gap, do not claim the win. `REFERENCE_FAILED` and **not** `BAD_TEST`, because
`BAD_TEST` means the *model or test* is the problem, and here it is the reference
engine: AMICI returns finite numbers that a defect of its own makes wrong.
(rr_parity's `invalid_reference` lands on `BAD_TEST` because what it covers is
the other case — a reference that answers `NaN` on a model whose own SBML is
what put the `NaN` there. It no longer requires bngsim to have failed too, since
GH #485; the guard against burying a bngsim defect is now that every surviving
failing cell must sit in a column the reference left non-finite.) `COMPARISON_ARTIFACT` is
correspondingly **narrower** than rr_parity's `KNOWN_ARTIFACT`, which also covers
"the reference engine has the bug" — that case is `INVALID_REFERENCE` here,
precisely so a reference defect is never dressed up as agreement.

`NO_GROUND_TRUTH` lands on `BAD_TEST` for the reason the paragraph above gives:
there, the model is the problem. A `PASS` is disposed of too, because on such a
model it is two non-solutions that rounded alike, and it is never `STALE`, because
what the entry asserts is a property of the model that no engine's verdict can
falsify. Its evidence must come from neither engine, nor from SUNDIALS, which both
run: a closed form, or an integrator such as scipy's driven where it tracks the
solution. The one entry, `MODEL1112050001` (issue #1542), is
[Class 6 of AMICI_KNOWN_ISSUES](AMICI_KNOWN_ISSUES.md#class-6--a-model-with-no-solution-to-compare-against-model1112050001-issue-1542).

**The bar is rr_parity's, and it is high.** An entry that turned a real bngsim
defect non-scoring would hide a regression, so every entry must cite evidence
naming which engine is wrong and how we know, from an oracle that is **not
bngsim** — otherwise bngsim adjudicates its own case. In practice that means
RoadRunner as an independent third engine, with the perturbation applied to the
SBML *text* so no engine can discard the write.

Three ways it stays honest:

- it applies **only to a `DIFF`** (`NO_GROUND_TRUTH` to a `PASS` as well). A row
  that agrees on its own is flagged `STALE` (prune it); a row that raised, timed
  out or had no oracle is reported *inapplicable* rather than stale — a timeout
  falsifies nothing. So is a `DIFF` whose `max_rel` is not finite (issue #1565):
  `inf` is what the comparison returns for a time-grid mismatch or disjoint
  species sets, and a NaN or inf in the output gives one too. That is what a
  loader regression on a disposed row would look like, so the row keeps its
  scoring `DIFF`, with a note to re-triage.
- the reason lands in the row's `comment`, so the report says why in the row and
  not only in the module.
- an entry records the `max_rel` it was authored against. A later sweep that
  disagrees by more than 2× still disposes of the row but marks it `DRIFTED`:
  the disagreement changed character, so the recorded attribution is no longer
  known to cover it. That is the guard against an entry silently absorbing a
  *different*, real defect on the same model.

Keys are `"<model_id>:<regime>"` with regime `ode` or `sens` — regime-scoped like
rr_parity's, but **not** scoped to the CVODES corrector method, because #325
measured these models producing a near-identical `max_rel` under both `staggered`
and `simultaneous`. Of the three sensitivity rows triaged out of #325, one is
authored: a confirmed AMICI defect (no switch-time term). See
`AMICI_KNOWN_ISSUES.md` Class 4. The other two are retired to a NOTE in the module,
because the row PASSes on its own and an entry would be dead weight the runner
could only flag STALE. `MODEL1607210000` PASSes at `max_rel=0` since #383 seeded
the initialAssignment initial-condition term bngsim was missing.
`BIOMD0000000117`, a `COMPARISON_ARTIFACT` for its 1 failing cell until #1571,
PASSes since that cell, the sample on its strict onset, is no longer judged. The ODE regime has the mechanism wired but no entries; the 44
Class-2 ODE divergences are a separate triage.

The sensitivity matrix renders a disposed row as **`REF INVALID`** rather than the
plain gray `REFERENCE_FAILED` badge, because "AMICI answered, wrongly" and "AMICI
could not answer" are materially different facts for anyone deciding what to
re-triage.

## Files

| File | Role |
|---|---|
| `amici_run.py` | the sweep runner (fork of `rr_parity/rr_run.py`); writes `runs/report_ode.json` |
| `_amici_common.py` | the AMICI reference adapter (`amici_ode`) + warmup; reuses rr_parity's `bn_ode` and engine-agnostic helpers |
| `build_amici_jobs.py` | builds the curated subset `amici_ode_jobs.json` (stratified by species count + feature coverage) |
| `generate_amici_matrix.py` | renders `runs/report_ode.json` → `runs/amici_matrix.html` (fork of rr_parity's generator) |
| `amici_ode_jobs.json` | the curated job manifest (model paths resolve under `rr_parity/`) |
| `amici_dispositions.py` | the AMICI-calibrated per-row dispositions (#380) both runners read |
| `amici_sens_run.py` | the **forward-sensitivity** sweep runner; writes `runs/report_sens.json` |
| `_amici_sens.py` | the sensitivity adapters (`bn_sens`, `amici_sens`) + the cross-engine parameter alignment |
| `generate_amici_sens_matrix.py` | renders `runs/report_sens.json` → `runs/amici_sens_matrix.html` |

The SBML corpus and the full ODE manifest are **reused from `rr_parity/`** (no
duplication); model paths resolve under `../rr_parity/`.

## Usage

All commands run from `bngsim/` (the dir with `.venv`, AMICI built into it).

**Prereq (once):** install AMICI. It is a PEP 735 dependency group, so it is not
in the venv by default and `uv sync` without it will *remove* it:

```bash
uv sync --extra dev --group amici    # builds the AMICI_PIN.json commit, ~1-4 min
```

Needs swig, a C++ toolchain and a BLAS (macOS: Accelerate, nothing to install).
See CONTRIBUTING.md for the `git-lfs: command not found` case, which is a stale
`~/.gitconfig` rather than anything to do with AMICI.

**Prereq (once):** the SBML corpus is gitignored — materialize it if
`parity_checks/rr_parity/models/` is empty:

```bash
.venv/bin/python parity_checks/rr_parity/materialize.py
```

**Run + render:**

```bash
# sweep the curated 50-model subset (default manifest, committed)
.venv/bin/python parity_checks/amici_parity/amici_run.py --workers 4

# render → runs/amici_matrix.html
.venv/bin/python parity_checks/amici_parity/generate_amici_matrix.py
open parity_checks/amici_parity/runs/amici_matrix.html
```

**Full corpus** (the big job — ~1300 models, ~3–3.5 h):

```bash
.venv/bin/python parity_checks/amici_parity/amici_run.py \
    --manifest parity_checks/rr_parity/ode_jobs.json --workers 4 --timeout 600
```

**Other flags:** `--models BIOMD0000000012,BIOMD0000000010` (subset by id) ·
`--limit N` · `--out report.json`. Re-generate the curated subset with
`build_amici_jobs.py` (rarely needed; it's committed). Render is decoupled from
the run: `generate_amici_matrix.py --report <path>` points at any report.

**Know before running:**

- First run **cold-compiles each model (~20 s, C++)**; results cache to
  `amici_cache/` (gitignored) → **resumable**: kill/rerun skips what's built.
- On the full corpus, **~16 giant models (>500 species) TIMEOUT** at the
  `--timeout` cap — expected and bounded (AMICI can't compile them in reasonable
  time); everything else gets a verdict. Raise `--timeout` / drop `--workers` to 2
  to push the giants (RAM-heavy).
- **Exit code 1 when DIFFs exist** — normal, not a crash.
- Output `runs/report_ode.json` + `runs/amici_matrix.html` are gitignored
  (regenerable). Versions stamped via `_core.versions.amici_version()` (the live
  package version); the exact AMICI reference build is pinned in `AMICI_PIN.json`.

## Forward-sensitivity job (`amici_sens_run.py`)

The second job. Where the ODE job asks *do the two engines agree on the
trajectory*, this one asks *do they agree on its derivatives with respect to the
model parameters* — the forward-sensitivity tensor `dx_i(t)/dp_j` that both
engines obtain from a coupled CVODES extended-ODE solve — and what the **warm**
per-solve cost of producing it is on each side.

It shares the corpus, the `_core.differ` oracle, the verdict taxonomy and the
cold/warm timing taxonomy with the ODE job — plus one outcome the ODE job never
emits, `UNSUPPORTED` (see [Declared refusals](#declared-refusals-are-unsupported-not-exception)).
What is genuinely new is the parameter alignment, the parameter cap, and the
method pinning.

### Parameter alignment — the one hard part

Species ids match across engines (same SBML), so `align_common` handles them with
one adjustment: AMICI 1.0.1 renamed any id that collides with a symbol in its own
generated C++ namespace — `x` *is* the state vector there — so `<species id="x">`
came back as `amici_x` (the pinned commit keeps the file's ids).
`_amici_common.align_common` undoes that leading prefix wherever an AMICI adds it
before intersecting (issue #321); without it, `BIOMD0000000114`/`115`/`346`/`919`
were reported as fully disjoint species sets at `value=inf` despite the engines
agreeing to `max_rel_err=0`. The strip is positional, and an ambiguous one (a
model declaring both `x` and `amici_x`) is dropped rather than guessed at.

Parameter ids do **not** match, because each engine flattens SBML *local*
(per-`kineticLaw`) parameters under its own scheme:

| | SBML reaction `J0`, local parameter `V1` |
|---|---|
| bngsim | `_lp_J0_V1` |
| AMICI | `J0_V1` |

Global parameters keep their SBML id on both sides, so the mapping is a `_lp_`
prefix strip and the shared list is the intersection, minus two exclusions:
bngsim's **compartment-size parameters** (it refuses them as sensitivity targets)
and anything AMICI reports as **fixed** rather than free (no `sx` column exists
for it). A model whose intersection is empty is `BAD_TEST` — no oracle exists —
never a vacuous pass.

Both engines then receive the identical list in the identical order, so the
parameter axis needs no alignment at comparison time. AMICI's parameter scale is
pinned to **linear**, because AMICI can report `dx/d ln(p)` and comparing that
against bngsim's `dx/dp` would differ by a factor of `p` on every cell — a
whole-tensor DIFF that looks like an engine bug.

### The parameter cap (`--param-cap`, default 20)

Forward sensitivity integrates a coupled system of size `n_species*(Np+1)`, so
cost is linear in `Np` and a 100-parameter model is 100× a 1-parameter one.
Uncapped, the big models dominate the wall clock and no two rows' timings are
comparable. The cap picks its parameters by sorting the shared ids and taking an
**evenly spaced** subset — deterministic across re-runs and across machines, and
not clustered on whichever reaction sorts first (a sorted SBML id list groups by
reaction prefix). Every row records the `Np` used *and* the pre-cap candidate
count, so the matrix shows "20 of 43" rather than silently truncating.

### Methods

One job per (model, CVODES corrector method), with **both engines pinned to the
same method** within a job so a timing pair is strictly apples-to-apples:

- `staggered` (CV_STAGGERED) — state advanced first, then the sensitivities as a
  separate linear-in-the-sensitivities solve. CVODES' and bngsim's default.
- `simultaneous` (CV_SIMULTANEOUS) — state and all sensitivity variables advanced
  as one coupled nonlinear system per step. AMICI's compiled-in default.

Running both separates the engine effect from the method effect. The AMICI
compile is shared between them (the corrector method is a solver setting, not a
codegen one), so jobs are scheduled **method-major**, and each model's second
method starts only once its first has finished (`schedule(..., depends_on=)`):
the second pass is load-only. Order alone was not enough: BIOMD0000000457's
compile (150-220 s) outlasted the short jobs dispatched after it, so its second
method compiled the same code alongside, and the two compiles slowed each other
past the wall alert (#1386).

### The step budget is raised, and raised symmetrically

Both engines default to 10,000 integrator steps per solve. That was calibrated for
a coupled system of `n_species*(20+1)`; #331's coupled-state budget spends it on up
to `n_species*(306+1)`, and on the first sweep carrying that, 8 models lost their
oracle to `AMICI_TOO_MUCH_WORK` alone.

`--max-steps` (default 100,000) is applied to **both** engines from one read of the
job spec — bngsim's `Simulator.run(max_steps=)` and AMICI's `Solver.set_max_steps`.
Symmetry is the requirement, not the value: a budget raised for the reference alone
would hand the oracle room the engine under test does not get, and would turn an
engine-capability difference into a harness artifact. Each row records the
`max_steps` it was solved under, since a timing number is uninterpretable without
it and a `REFERENCE_FAILED` row needs to say what budget it failed at.

The number is measured rather than scaled to the coupled system. 6 of the 8 models
recover at 100,000; the other 2 fail at 1,000,000 too, because a `NaN` in AMICI's
sensitivity RHS is the real cause (see `AMICI_KNOWN_ISSUES.md`, Class 3). Coupled
size does not predict step need — the smallest system of the eight is the one no
budget rescues. A higher ceiling is paid for by the models it cannot help, so
1,000,000 buys nothing and costs a hopeless model 30 s instead of 3 s. `--timeout`
remains the real bound on a runaway.

### State parity is checked too, and reported separately

A sensitivity comparison means nothing if the engines are not on the same
trajectory. Each row carries its own state verdict, kept out of the headline
metric so a sensitivity DIFF on a model whose states already disagree is never
mistaken for a sensitivity-specific bug.

### The sample on a strict onset is not judged there either (issue #1571)

At a sample on the c of a `time > c` trigger AMICI reports the state and its
sensitivities after the event, and bngsim before it, as in the ODE job
([above](#the-sample-on-a-strict-triggers-onset-is-not-judged-issue-1557)).
`amici_sens` records those samples as `strict_onset_samples`, placed by the same
`_amici_common.grid_onset_samples` `amici_ode` uses, and `_compare` leaves their
rows out of the state verdict and of every sensitivity verdict, by the same
`_amici_common.onset_rows`. The comment says what that changed, for each:

```
5 sp x 2 par; 2/2 columns judged: fail 0/10000 (hard 0, soft 0, forgiven 0, noise-rescued 0); state ok | strict onset not judged at t = 1 (state rescued 1 DECISIVE; sensitivities rescued 0; GH #1571)
```

`rescued` counts the cells on those rows that only their forgiveness clears,
read off every sample with the rows forgiven through `differ`'s `forgive_mask`:
for the state, and for the judged sensitivity columns. A cell that `differ`'s own
gates (the near-zero backstop, the dynamic-range gate) or the solver-resolution
floor already forgive is not counted, so a row can lose failing cells from its
tally with `rescued 0` (BIOMD0000000077: `fail 6/56056` before, `0/56000` after).
`DECISIVE` means that verdict is a `DIFF` on every sample and not on the judged
ones. A row with a cell finite
on one side only, in the state or a sensitivity, is judged anyway.

On the 22 jobs with a sample on an onset: BIOMD0000000104, 125, 860 and 862 go
from `state DIFF` to `state ok`, each on its one cell. BIOMD0000000820 goes `DIFF`
→ `PASS`: its one failing cell was d/d`tau` at t = `tau`, the onset itself.
BIOMD0000000117's `COMPARISON_ARTIFACT` entry read `STALE` and is retired: its
one cell was the sample at t = `tstim` = 4. 563 stays `BAD_TEST` (no column
judged), now with `state ok`; 318 stays a `DIFF` (Class 2). The rest keep their
verdicts.

### Reading what the solver-resolution noise floor did

A zero derivative that one engine returns as exact `0.0` and the other as its own
integration noise gives `|a−b|/max(|a|,|b|) == 1.0` however tiny both numbers
are, so the shared differ cannot forgive it on scale. The sensitivity job passes
a per-column floor (`atol/|p_j|`) through `differ`'s `forgive_mask` hook for
exactly that case.

Three fields say what the floor is doing, and they answer three different
questions (issue #316):

| field | question | about |
|---|---|---|
| `n_below_noise_floor` | how much of the tensor is under solver resolution? | the **data** |
| `n_noise_rescued` | how many failing cells did the floor, and nothing else, clear? | the **verdict** |
| `noise_decisive` | would this row have been a `DIFF` without the floor? | the **decision** |

Group on the second and third. The first is dominated by cells the engines
already agreed on — every cell where both return exactly `0.0` is inside the
floor — so a run with *no disagreement anywhere* has 100% of its cells there.
That is what shipped as `n_noise_forgiven` under a name that read as the second
column; the old name is retired rather than redefined, so a report written under
either definition is unambiguous.

```bash
python3 -c "
import json
rows = json.load(open('runs/report_sens_full.json'))['results']
print(sum(1 for r in rows if (r.get('extra') or {}).get('noise_decisive')),
      'rows where the floor decided the verdict')
"
```

### Declared refusals are `UNSUPPORTED`, not `EXCEPTION`

Forward sensitivity has constructs bngsim *declares* it cannot differentiate, and
raises on rather than answer wrongly:

- an **event** whose crossing time moves with a requested parameter in a way
  `dt*/dp` cannot be computed for, which would leave every post-jump sensitivity
  silently stale (GH #205; `BIOMD0000000342`); and
- a **rate law** codegen cannot differentiate to closed form — a non-smooth
  `min`/`max`/`abs`/`floor`, `rateOf()` inside a rate law, an unparseable
  expression — where the alternative is unreliable finite differences (GH #214).

Both are `bngsim.SensitivityUnsupportedError`, and the runner buckets them
`UNSUPPORTED` (non-scoring), not `EXCEPTION`. So are the refusals the solver
reaches partway through a run: `SensitivityRefusedDuringRunError` (#1577), and
its `SensitivityRefusedForParametersError` where the refusal turns on the
parameters asked (#1435). Before they had a type they were a plain
`SimulationError` and scored `EXCEPTION`, as BIOMD0000000285's row did. This is the same treatment
rr_parity gives `SsaValidationError`, for the same reason: `EXCEPTION` means
*AMICI ran and bngsim broke*, an actionable bug, and mixing documented capability
gaps into it dilutes exactly the signal the bucket exists to carry.

The match is on exception **type**, never on message prefix. These refusals carry
long prose citing GH issue numbers; a prefix match would silently demote every
one of them back to `EXCEPTION` the first time someone rewords a sentence — a
regression with no test that could catch it and no symptom but a quietly worse
number.

**What is NOT a declared refusal.** A codegen *build* failure — a compile
timeout, a `cc` error, no backend at all — stays `EXCEPTION`. The model-path
codegen entry points return the same `None` for "declined" and "failed", so the
second used to be reported as the first: `BIOMD0000000608` generated 66.6 MB of
correctly-differentiated C, blew its 600 s compile budget, and was told its rate
laws were not differentiable. Routing that into a non-scoring bucket would hide a
resource limit instead of merely mislabelling it, so the refusal now consults
`bngsim._codegen.last_codegen_error()` and only refuses as *declared* when
nothing actually failed.

### Reading a failure out of the report

A row's `exception` is capped at 400 characters, because the report is the
durable artifact and 2,646 unbounded tracebacks are not readable. The cap drops
the **middle**, not the tail, and says how much it dropped:

```
bngsim-params: UnderSpecifiedModelError: Parameters 'Ca_SR_DS_Calcium_Concentrations',
'Ca_SR_LCC_and_RyR_fluxes', ... ...[518 chars elided]... ame model). Set the parameter
value or add an initialAssignment. To restore the legacy lenient default-to-0
behavior, set BNGSIM_ALLOW_UNSET_PARAMS=1.
```

That shape is deliberate (issue #324). Several bngsim refusals enumerate model
symbols *before* naming the fault, so a head cut spent the whole budget on names
— `MODEL0848342500`, `MODEL7980735163` and `MODEL9808533471` could not be
classified from the report at all and had to be read against their source.

**Group on `exception_class`, not on `exception`.** Every row carries
`"<phase>:<ExceptionType>"` — `bngsim-params:UnderSpecifiedModelError`,
`amici-build:SBMLException`, `compare:ValueError` — which is stable across models
however long their symbol lists are, and is joined with ` || ` when both engines
raised. The phase is where in the job the raise came from: `amici-build`,
`bngsim-params`, `bngsim`, `amici`, `compare`. A bad_test row with no raise
behind it (no differentiable parameter shared with AMICI) is keyed
`shared-params:none`.

```bash
python3 -c "
import json, collections
rows = json.load(open('runs/report_sens_full.json'))['results']
print(collections.Counter(r['exception_class'] for r in rows if r.get('exception_class')))
"
```

`reference_refusal` (`feature_gap` / `compile` / `integrator` / `other`) is
decided in the worker against the **full** AMICI message, not against the capped
text, so it does not depend on where the cap happened to fall.

### Run + render

```bash
# curated 50-model subset, both methods (the fast default)
.venv/bin/python parity_checks/amici_parity/amici_sens_run.py --workers 4

# render → runs/amici_sens_matrix.html
.venv/bin/python parity_checks/amici_parity/generate_amici_sens_matrix.py
open parity_checks/amici_parity/runs/amici_sens_matrix.html
```

**Full corpus** — the reportable run, all 1323 vendored BioModels SBML:

```bash
.venv/bin/python parity_checks/amici_parity/amici_sens_run.py \
    --manifest parity_checks/rr_parity/ode_jobs.json --workers 4 --timeout 900
```

**Other flags:** `--methods staggered` (one method only) · `--param-cap N`
(`0` = uncapped) · `--models` / `--include` / `--exclude` / `--limit` ·
`--checkpoint runs/sens_ck.jsonl` (JSONL sidecar so a killed run is
reconstructable) · `--out`.

**Know before running:**

- Cold compiles are **heavier than the ODE job's** — the sensitivity build emits
  the `dxdotdp` / sensitivity-RHS C++ on top of the pure-ODE body. The cache is
  `amici_sens_cache/` (gitignored), **separate from `amici_cache/`**: the two
  extensions are not interchangeable and must never collide.
- The cache commits by **atomic rename**, so it is safe under concurrency (both
  methods of a model share a key) and kill-safe: a directory that exists is a
  complete build, so kill/rerun is resumable.
- Needs the `amici` dependency group (`uv sync --extra dev --group amici`). The
  runner puts the venv's `bin/` at the front of `PATH` itself, so cmake finds
  AMICI's pinned `swig` even when the venv was never activated — without that,
  every model fails to compile and the sweep reports a wall of
  `REFERENCE_FAILED/compile` that looks like an AMICI feature gap.
- **Exit code 1 when DIFFs exist** — normal, not a crash.

### Replaying AMICI's side from a reference archive (issue #805)

AMICI's side of a sensitivity job is the expensive part: a cold compile per
model, and an AMICI install to compile with. A live run can record it once and
later runs can compare bngsim against the record with no AMICI at all:

```bash
# record: a normal live run that also writes one .npz per (model, method) job
.venv/bin/python parity_checks/amici_parity/amici_sens_run.py \
    --write-reference-archive runs/amici_sens_archive

# replay: same jobs, AMICI never imported (not by the runner, not by a worker)
.venv/bin/python parity_checks/amici_parity/amici_sens_run.py \
    --reference-archive runs/amici_sens_archive
```

An entry holds AMICI's free parameter ids (so the replay negotiates the same
shared parameter list without building the model), the shared list it ran
with, its state and sensitivity tensors, its timing, or the build or run
failure it hit. Its timing carries the samples on a strict onset (issue #1571),
so a replay leaves out the same ones a live run does. The replay re-runs bngsim and scores it exactly as a live run
would; on the smoke subset the two give the same outcome, value and comment on
every job, and the row's `timing.amici.replayed_from_archive` is `true`.

An entry is used only when it still describes the job: the model file's
sha256, the grid (`t_int`, the initial time both runs start at; `t_end`;
`n_points`), whether AMICI ran through its event instants, `rtol`, `atol`, the method,
`--max-steps`, `--param-cap` and `--param-budget` must all match, and so must
the shared parameter list the replay negotiates. Otherwise, or with no entry,
the row is `REFERENCE_FAILED` with `reference_refusal: archive_stale` and the
message names what changed (`the job's rtol changed`). An entry that cannot be
read at all is the same row with `archive_unreadable`. Neither is compared, and
both are refused before bngsim's sensitivity run; re-record them. An entry also
records the AMICI version that made it, and a replayed row's `versions.amici`
is that version rather than whatever AMICI is installed where the replay ran.
The two flags are mutually exclusive, and the report's `_meta.reference_source`
says which side the AMICI numbers came from.

A change to how AMICI's side is run makes every recorded entry stale, and the
replay then refuses each row as `archive_stale` until the archive is re-recorded.
Issues #1564 and #1571 did that (`ARCHIVE_FORMAT` 3: `t_int` in the identity, the
event instants, the onset samples in the timing).

In CI the nightly replays this archive Monday to Saturday and runs the engine live on Sundays; recording and publishing it, and what may go in it, are in [`nightly/README.md`](../nightly/README.md#the-reference-archive-issue-805).
