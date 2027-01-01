# `discontinuity`: rate-law switches against exact references

Phase 0 of [#1781](https://github.com/lanl/bngsim/issues/1781) (this skeleton:
[#1912](https://github.com/lanl/bngsim/issues/1912)). Each case is a model whose
rate laws switch (`if()`, `max`, `min`, `abs`, pulses, clocks, state thresholds).
The suite sweeps each one over its parameters, tolerances, output grids and
sensitivity columns, and judges every run against a reference that does not use
bngsim's switch machinery. #1781 rebuilt the integrator's crossing handling; this
suite was the safety net for that work, and it shows the effect of each change.

The suite runs the previous engine, which since
[#2060](https://github.com/lanl/bngsim/issues/2060) is the held one
(`switches="held"`). `--switches live` runs the engine before it, whose failures
"What the cases found" lists by issue.

## Running it

The PR slice, a few points per case, runs on every pull request as part of
`python/tests`:

```bash
uv run --no-sync python -m pytest -p no:cacheprovider python/tests/test_discontinuity_slice.py -q
```

The full sweep is the nightly's `discontinuity` leg. Run it by hand like this:

```bash
uv run --no-sync python parity_checks/discontinuity/discontinuity_run.py --workers 4 --out runs/discontinuity.json
```

Add `--cases a,b` to run some cases only. The report is a `_core` report, and the
nightly diffs it against `parity_checks/nightly/baselines/discontinuity.json` as it
diffs every other leg (`parity_checks/nightly/README.md`). The suite's own tests
are `parity_checks/tests/test_discontinuity_*.py`.

`discontinuity_draws.py` runs the suite's points under many atol draws, records
each point's outcome distribution, and compares two records. It is on demand,
like the corpus A/B, and in no CI leg. "Judging a change by distributions" says
when to read it instead of the nightly's rows.

`discontinuity_amici.py` runs the suite's points through AMICI as well, under
the same draws, and gives each point a verdict: a bug of bngsim's switch
design, a limit both engines share, or AMICI's own failure. AMICI is in no
dependency and no CI leg; "AMICI on the suite" below has the run and what it
found.

## A case

A case is a `Case` in `_cases/<family>.py` (`_case.py` documents each field):

* **the model text**, as a `.net`, SBML or Antimony file. Every swept value is
  a model parameter, so one compile serves the whole case;
* **its switches**, each declared by what its condition reads (`time` or
  `state`) and whether the rate law `jump`s or `bend`s there. #1922's classifier
  will be checked against these declarations;
* **its axes**: rows of parameter values, the tolerances (1e-6 to 1e-12 by
  default), the output grids, the sensitivity column sets, and the engines. The
  grids are:
  * `Uniform`, `n_points`. Only its row count and ends are checked;
  * `Sampled`, the same times as `sample_times`, each checked to the bit;
  * `Aligned`, with a sample exactly at each crossing;
  * `Offset`, with samples a hair either side of each crossing;
  * `SteadyState(method)`, which runs `steady_state()` instead of a time course.

  The engines are `ode` (the default), `ode-compiled` and `ode-interpreted`
  (codegen forced on or off), and `diffrax` (`run_diffrax`: plain runs on
  `Uniform` grids). A key names its engine only when it is not `ode`.
  `ode` leaves codegen to bngsim, but for its plain runs below 256 species,
  which take the interpreter, where bngsim's own choice put them when the suite
  was built (`_sweep.codegen_of`; since #2167 bngsim compiles every model by
  default, which is the `ode-compiled` twin's run). So on the suite's models its
  plain runs are the interpreter's and its column runs the compiled code's (the
  interpreter takes no columns). bngsim keeps the code a
  column run compiles on the model, and runs it in a later plain run on that
  model, so each run type (an engine, plain or with columns) has a model of
  its own in each process (`_sweep.slot`): until #2046 one model per case put
  `ode`'s plain points on the code `warm()` had compiled for its columns.
  `plain_engines` runs a
  case's plain points on another engine as well, each a twin of its `ode`
  point: every case with a state switch is twinned on `ode-compiled` (#2046,
  G12), but for the few `_cases/gap3.py` leaves out and says why;
* **its reference** (below), and **a spec**: the model written out by hand in
  sympy, with an explicit 0/1 branch variable for each switch. The slice checks
  the spec against the model text through bngsim's own right-hand side, at states
  away from every surface (on the rows `spec_rows` names, all of them by
  default). A wrongly written case then fails as a case written wrongly, not as
  an engine bug. A model with events has no spec, since the spec holds no
  resets; its passing points stand in;
* **its slice**: at most 8 points, which between them take every tolerance, grid
  and column set the case sweeps;
* **which crossings are exact** (`exact`): those whose instant a run knows to the
  bit, so that a row there owes the value just after it (the contract's D1). By
  default they are every crossing of a case whose switches all read time;
* **points left out** (`exclude`), each with its reason: only a point whose
  outcome rides on the step sequence. That is a point that passes on some runs
  and fails on others as atol moves in its last digits (by 1 part in 1e12 to 2.5
  in 1e11), or one that passed every such run but came within 2 times of its
  allowance on one, from a median well below it. No mark can hold such a point,
  and it would flap from night to night. Every case takes its own from
  `_cases/_flips.py`, which `discontinuity_draws.py flips` writes from draw
  records (below);
* **its known failures**: a point that fails on main for a filed bug names the
  issue (`Known`), and the narrowest type it fails with, as a class or as the
  name of one of bngsim's (`"SimulationError"`, `"SimulationTimeout"` for a
  stall that the case's `timeout` cuts off). In the slice that point is a strict
  expected failure, and in the nightly baseline it must be a failing row. When
  the bug is fixed, both turn red until the mark is removed.

Every key is `<case>[<row>]|rtol=…,grid=…,sens=…`, the key the nightly's verdict
files use. For each row, grid and column set there is also a
`<case>[<row>]|converge,grid=…,sens=…` row.

## References

No reference module imports bngsim; a test checks this in a clean interpreter.
bngsim must never import one either. In particular, #1781's new engine must not
reuse `_branchwise.saltation`, or the reference would no longer be a second
opinion.

| kind | module | what it is |
|---|---|---|
| closed form | `_closed_forms.py` | formulas written by hand. `clock_exposure` is lifted from `python/tests/test_clock_carried_crossing.py`'s `_exact` and extended to every time and column; a test holds the two together. `pulse_exposure` generalizes it to a condition on `time()`, on a clock started at `T0`, or on #1776's residual, to more shapes (a window, a Gaussian) and to the width's column, and a test holds it to `clock_exposure` on every row they share. An event is written in as a jump of the species it resets, read through `past()`, so both limits at its time are there. An indicator on time alone is read exactly (`past(..., ulps=0)`), so instants a double apart are two instants; one on the state reads `past()`'s blur of a few ulps, since a run locates such a crossing only to its own accuracy. Each column is checked against a central difference of its own closed form's species, and each family case's closed form against its spec integrated branch by branch |
| limit | `_reference.py` | a steady state written by hand (`Limit`), for `SteadyState` grids. The run must also report `converged=True` |
| branch by branch | `_branchwise.py` | the spec integrated one smooth branch at a time by mpmath's Taylor method at 30 digits, with sensitivity columns. Each crossing is located on its branch's own solution, and the columns jump by the saltation formula. An event (`Reset`) sets the state at its trigger's root; every branch is then read afresh, and the columns jump by the reset's own formula (`reset_saltation`, #1915). With `slides=True` it follows a slide along one surface by Filippov's rule: the sliding field and its weight come from the spec, the columns enter the slide by the saltation formula with that field as the flow past it, and the slide ends with no jump where the weight leaves (0, 1) (#1915). It refuses rather than guesses at a start on a surface or on a true trigger, a grazing crossing, a slide without `slides=True` or on two surfaces at once, a reset that lands on a surface, fires another event at once or leaves its own state trigger true, or a crossing count other than the case declares |
| frozen | `_frozen.py` | enclosures recorded offline by validated integrators. Ariadne certifies the crossing structure, CAPD encloses the columns, and both enclose the species, whose bands must overlap. Both are GPL-3.0, so they are never a dependency: their output is committed as data, tied to its case by a fingerprint. No case needs them yet: every one has a closed form or a branch-by-branch reference, apart from `slide_pair_joint`, to which a validated integrator could not give one answer either. The recorders come with the first case that does (#2006) |
| none | `_reference.py` | no reference exists (`slide_pair_joint`: two slides whose joint branch Filippov's rule leaves open). The case checks only invariants or an expected refusal, and says why: `expect_refusal` names the refusal owed, `refusal_code` its code, and `columns_refusal` the one a point with columns owes in its place |

**A refusal owed.** Where a column has no derivative (the answer jumps as a
parameter crosses a value, or has a kink there), no number is right. The
reference then says the point owes a refusal (`Owed`, naming bngsim's class by
its name, and, where that class is a plain `SimulationError`, the stable code it
must carry: `Owed.code`, #2046). Such a point passes when the run raises it, and
is DIFF when the run returns; a refusal of the class with another code fails,
and says which code it carried.

**A refusal permitted.** Where a column has a value but the run may decline it,
the reference says so (`Permitted`, #1915). Part 1's is an instant an ulp from
a tie at which the column has none: whether two instants a double apart are kept
apart is the contract's to say (#1916). Such a point passes when the run raises
that refusal, and its row's subclass then reads `refused:<class>`, so the
nightly sees a run that stops refusing, or starts. An answer is judged like any
other, and a wrong one fails. Neither kind of point is in a convergence group.
A permit may also name words its refusal's message must hold (`match`), where
the class alone is too broad: #1548's rest is a plain `SimulationError`.

**A one-sided value.** At a tie of two switch times whose order matters, a
column has one value for its parameter increasing and another for it decreasing.
The reference gives the first (the contract's D20), and its permit says
`one_sided`. A run that returns the column must return that value and raise
`OneSidedSensitivityWarning`.

At a sample taken exactly at a crossing time the columns jump, so a reference
gives both limits there. Where the crossing's instant is known to the bit
(`Case.exact`), a run owes the value just after it (the contract's D1). At any
other crossing the run knows the instant only to its own accuracy, and the judge
accepts either side. Each row records which one bngsim gave. A run of another
engine (AMICI) may take either side everywhere.

## The judge

`_judge.py`. For each species and each sensitivity column it takes the largest
distance between the run and the reference over the window, in units of
`atol + rtol·peak` (for a column, `atol/|p|`), and compares that with the case's
`k_state` and `k_sens` (default 1e3, `bngsim._check.PATH_RTOL_FACTOR`). The
peak is the largest over the samples. A case may ask for the largest over the
whole window instead (`Judge(peak="window")`): both limits at every crossing,
and a dense scan. A closed form may also name stretches where a column peaks away from
every crossing (`ClosedForm.peaks`, a smooth pulse's middle), which the scan
covers densely: a Gaussian 1e-3 wide lies between two of its 2001 uniform times. A narrow pulse's column runs 1e4 to 1e5 times its end value
inside the pulse, and CVODES holds it to rtol of that running size there, so a
grid with no sample inside the pulse would judge it against its end value. A column
that neither the run nor the reference resolves is named but not judged; the
rule is `_check.resolved`. The convergence row fails when, for any two
tolerances, the tighter run's ratio is past 100 and past the looser one's ratio
times the square root of their ratio: an error that stops falling, as #1227's
did. Below 100 a ratio is an ordinary run's, at rtol 1e-12 too (the contract's
G11), whatever the looser run's was.
A group holding a marked point has no convergence row, since its marks already
say it is broken, and the fix that clears them moves the row too. A case whose
judge is not the default (another `k`, the window peak, the convergence rows
off) says why in `Judge.why`.

## Judging a change by distributions (#2002)

**Read the nightly row by row** when the change cannot move a step sequence: a
change to the suite itself (a case, a reference, a judge), or to code no run of
the suite reaches. The same build on the same runner is deterministic: a
record's draw at d = 0 is the nightly's own run, and on macOS arm64 it gives
back every one of the nightly's rows (11,775 when #2002 checked it), each
point's outcome, subclass, note and ratios and each convergence row's outcome.

**Read distributions** when the change can: the integrator, CVODES's options,
the compiler or platform, a new solver option.
One run's rows then mix real changes with the flips the draws found:
points whose outcome changes on some step sequences only, some of them on one
run in 480. The flip table is what those runs found, not a bound.

`discontinuity_draws.py` runs points at `atol_ratio*(1 + d)` for each d of a
named draw set, with |d| up to 2.5e-11. Moving atol in its last digits changes
the step sequence and nothing else, and atol is computed as the suite computes
it, `rtol*(atol_ratio*(1 + d))`; another rounding moves the step sequence
(#2027 reproduces only with the suite's form). Excluded points run too.

```bash
.venv/bin/python parity_checks/discontinuity/discontinuity_draws.py record /tmp/draws/main --set runs1915 --workers 12
.venv/bin/python parity_checks/discontinuity/discontinuity_draws.py status /tmp/draws/main
.venv/bin/python parity_checks/discontinuity/discontinuity_draws.py summary /tmp/draws/main
.venv/bin/python parity_checks/discontinuity/discontinuity_draws.py compare /tmp/draws/main /tmp/draws/new --md cmp.md
```

`record` takes `--cases`, `--families`, `--points` (`all`, `kept`, `marked`,
`flips`, `slice`), `--keys GLOB` and `--draws A:B` to run part of the suite or
of a set, and `--sim-option` / `--run-option NAME=VALUE` to pass a solver option
to `Simulator(...)` or `run(...)` (`_sweep.Options`; with none, every call is
the nightly's). Run the whole command under a watchdog that kills its process
group past a memory cap, as well as the tool's own caps on each job's memory and
time: a run that loops and grows can take a machine down within a minute.

**What a record costs** (an M4 Max, 12 workers, one per performance core):

| record | points | draws | time |
|---|---|---|---|
| #1914's 14 cases (`runs1914_1915`) | 3,920 | 545 | 9.1 min |
| the other 88 cases (`runs1915`) | 17,681 | 480, and 24 of `many_switches_3000` | 1.3 h |
| the whole suite (`d0`) | 21,601 | 1 | 3 min |

Use 12 workers, not 16: an efficiency core runs slower, and a run near its budget
could time out there.

**The draw sets** (`_draws.SETS`), each pinned by a digest in a test:

| set | draws | what it is |
|---|---|---|
| `d0` | 1 | the nightly's own run |
| `runs1914` | 263 | #1914's runs: d = 0, `sym24` (24 over \|d\| <= 1e-12), `up23` (1e-12 to 2.3e-11), `m192` (+-(m·0.2603e-12 + 0.0137e-12)) and `review23_1914`, its review's 23. d = 1e-12 runs twice |
| `runs1915` | 480 | #1915's runs: `grid1915` (240, d = 0 first) and `random4242` (240) |
| `runs1914_1915` | 545 | #2037's, for #1914's cases: `runs1914`, then the 282 of `runs1915` whose `1 + d` it does not hold. 136 of `grid1915`'s 192 differ from `m192` in d's last bits but not in `1 + d`, and do not run again. A case's atol rounds once more, so at rtol 1e-10 draws 11 and 484 give one atol: a point there has 543 distinct runs |
| `random:SEED:N` | N | fresh draws by #1915's random rule, for a new round |

**A record** is a directory: a header (the set, the build, the suite's digest,
the options, the judges), each case row's keys, and one JSONL line per case row
and draw, written as each draw finishes. Rerunning `record` resumes it. A record
holds one build, one set of options and one version of the suite, and refuses
another. Every line carries the digests its job saw, and `summary`, `compare`
and `flips` refuse a record whose lines mix builds or versions of the suite: it
was changed while its draws ran (`status` counts such lines). A job is one case
row over a chunk of draws in a fresh process; one that dies, stalls past its cap
or passes its memory cap has that draw recorded as lost, as the nightly reports
a lost job. A resumed record keeps a lost draw; `record --retry-lost` runs it
again, and a reader takes the new run in its place.

**Each point's distribution** (`_draws_stats.py`, keyed as the nightly's
verdicts): its runs, how many passed, its outcomes and failure types, the
signatures of its failing runs, and its ratio's min, median, 99th percentile and
max, raw and as a fraction of the allowance. A changed k re-judges a record
without new draws; a changed `peak` needs them. Convergence rows are recomputed
draw by draw from the stored ratios, over the points the sweep keeps.

**Comparing two records.** Per point and per convergence row in both:

* **the failure rate changed beyond the draws**: Fisher's exact test, with
  Benjamini–Hochberg's false discovery rate at q = 0.01 over every point
  compared. At 480 draws a side, a point that never failed must fail on at
  least 8 runs of the other for p < 0.01 alone, and on 15 to 21 for p of 1e-4 to
  1e-6;
* points that **now always pass** or **now always fail**, and **failure types**
  new or gone, whatever their count (each row gives its q, so one rare flip
  reads as within the draws);
* **the pooled rate of rare failures**, per family and for the suite, over the
  points failing on under 5% of runs in both: a change of the rare-flip rate no
  single point can show. The points of one case row run on the same draws, so
  their rare failures are not quite independent, and the test is a little
  liberal: over 4,000 random halvings of #1914's record its p fell under 0.01 on
  1.35% of them and under 0.05 on 6.2%. Read a pooled p near the threshold as
  weak evidence;
* **ratio shifts** (Mann–Whitney on log ratios at the same rate, and a 2-fold
  move of the median or 99th percentile), and tails that now reach half the
  allowance.

Two halves of one record of the same build (#1914's cases, draws 0:132 against
132:263) show no rate change and no ratio shift beyond the draws, and a pooled
p of 0.09; their unconditional lists hold 15 points that "now always pass" and
12 new failure types, each a single rare flip.

**How a change of the engine is judged.** Record main and the change on the same
machine and draw set, and compare them. #2059 judged the held engine so, by
`--sim-option switches=held` against main:

* a point whose failure rate rose beyond the draws is a regression to explain;
* a point that now always passes is a fix, whose mark comes out;
* a failure type new to a point is a new kind of failure, even on one run:
  each is filed or explained, never read as noise;
* the pooled rate says whether the engine is more or less stable as a whole;
* the ratio shifts and tails say where its accuracy moved.

What counts as passing is the contract's to state
(`docs/development/integrator-contract.md`); the record and the comparison are
the evidence.

**The flip table is regenerated from records.**

```bash
D=parity_checks/discontinuity/discontinuity_draws.py
.venv/bin/python $D record /tmp/draws/r1914 --set runs1914_1915 --cases table --workers 12
.venv/bin/python $D record /tmp/draws/r1915 --set runs1915 --cases table --workers 12
.venv/bin/python $D flips --record runs1914_1915=/tmp/draws/r1914 --record runs1915=/tmp/draws/r1915 --check
```

#1914's 14 cases are measured on `runs1914_1915` and every other on `runs1915`
(`_flips_input.CASES_1914`, `RUNS`), which `--cases table` selects. It runs
`many_switches_3000` on the first 24 draws only (`FEW_RUNS`): a run takes over two
minutes, and every one gives the same error to four digits. `--check` compares
the table the records give with the committed one, count by count, and `--write`
writes `_cases/_flips.py`; edit `_cases/_flips_input.py`, not the table.

From the records, `_flipgen.py` takes every point that passed on some runs and
failed on others, every point that failed all of them in more than one way, and
every near miss: a point that passed every run but came within 1.5 times of its
allowance on one, or within 2 times from a median at most two thirds of that.
Each entry holds its counts and why its runs fail, one of the kinds in
`_flips_input.KINDS`. A kind names the points it can happen at and the failures
its text describes, so a flip that no kind covers is a finding to file and not
an entry to write. The generator refuses a record made with solver options, one
with lost runs or of two builds, one that lacks a point of the sweep, an unmarked
point that fails every run in one way, a mark that passes on a run, and a
convergence row of the kept points that fails on a draw.

The table has 44 entries, of the 885 it had on the engine before #2060:

- **`log_surface`, 19** (`log_code`). Every run is refused where `log(X)` ends, as
  D8 asks. On up to 28% of the runs at rtol 1e-12, and a few at 1e-10, CVODES gives
  out just before it, so the error names the solver's stop and not the logarithm.
- **`gauss_clock`, 3** (`gauss_floor`). The narrow pulse's width column at rtol 1e-12
  is past its allowance on 43% of the runs, at up to 3 times it. The previous
  engine and AMICI miss it as well (G11).
- **`triangle_clock`, 5** (`width_floor`). The narrow pulse's width column at rtol 1e-12
  is past its allowance on 2 to 4% of the runs, at up to 1.4 times it, where the counter
  runs at 8 and the pulse is at 200.
- **Near misses, 17.** They pass every run, and come near their allowance on one: the
  width columns of the same pulse, of `sawtooth_clock`'s and of `coupling_triangle`'s at
  rtol 1e-12, and one point of `abs_pow`.

The width columns were up to 5 times closer before #1836, and by luck. Each counter here
runs at a power of two, so its value and the time were rounded alike, and the two
roundings cancelled in where the pulse starts and ends. Since #1836 the solver counts
its time from the last switch, and they do not. At rates of 3, 5, 6.3, 7 and 2.7 the
columns are as good as they were.

## AMICI on the suite (#2036)

AMICI already integrates a rate-law switch the way #1781 proposes bngsim
should: each switch has a branch variable, flipped only at a located root, and
the run restarts at the crossing. Both engines run on CVODES. So the suite's
points run through AMICI, judged against the same references under the same
atol draws, split what phase 0 found in two. A point bngsim gets wrong and
AMICI right is a bug of bngsim's switch design, and phase 3's target. A point
both get wrong in the same way is a limit of CVODES, which the contract (#1916)
should state as owed. AMICI is in no dependency and no CI leg: the records are
made on demand, and what they show is committed as data under `amici-verdicts/`.
Those records are of the engine before #2060, and so is what this section says
bngsim gets wrong: it is what phase 3 set out to fix.

```bash
D=parity_checks/discontinuity
.venv/bin/python $D/discontinuity_amici.py build
.venv/bin/python $D/discontinuity_amici.py plan --fast fast.keys --slow slow.keys
.venv/bin/python $D/discontinuity_draws.py record /tmp/draws/bn --set runs1915 --keys-from fast.keys --workers 12 --chunk 48
.venv/bin/python $D/discontinuity_draws.py record /tmp/draws/bn --set runs1915 --keys-from slow.keys --draws 0:24 --workers 12
.venv/bin/python $D/discontinuity_draws.py record /tmp/draws/am --engine amici --set runs1915 --keys-from fast.keys --workers 12 --chunk 48
.venv/bin/python $D/discontinuity_draws.py record /tmp/draws/am --engine amici --set runs1915 --keys-from slow.keys --draws 0:24 --workers 12
.venv/bin/python $D/discontinuity_amici.py attribute /tmp/draws/bn /tmp/draws/am --write
```

`build` builds every case in AMICI, four at a time, and names those it cannot
be given. `plan` runs each point once on each engine, failing runs included,
and sets apart the points either takes 50 ms or more on: AMICI's runs on the
triangles struggle for seconds before they fail, and a record keeps no time
for a run that fails. Those points run on the first 24 draws of `runs1915`,
the rest on all 480, one engine at a time so that no run is starved into a
time-out. `attribute` gives each point its verdict and writes the data.
`probe KEY --draw I` shows both engines' runs of one point at one draw, and
AMICI's a decade tighter, for the hand reads. `compare` reads the two records
as any two, with bngsim as A.

**How a point reaches AMICI** (`_amici.py`, whose docstring has the details):

- **The model.** A `.net` case is written as SBML by `net_to_sbml`, an
  Antimony case converted as `Model.from_antimony_string` converts it. Every
  id takes the prefix `bs_`: AMICI renames only the ids it reserves, and
  `x0`, the name of a function it generates, broke `slide_species`'s build.
- **The values.** Each row's values are set with no parameter scaling, so
  each is the suite's double, and they stay so through the run: AMICI
  recomputes a log-scaled parameter as `exp(log(v))` when it runs, which is
  not `v` for 45% of the swept values (25.0 among them) and would move a
  crossing by an ulp. The values AMICI holds are read back, before the run
  and after it, to the bit.
- **The tolerances.** The state's atol is the suite's at the draw. AMICI takes
  one absolute tolerance for all the columns of a run, where the judge holds
  each column to its own, `atol/|p|` (atol at p = 0). So each parameter a case
  takes a column of is written, in every formula that reads it, as
  `q__s * q__u + q__z`: the run sets `q__s` to the value, `q__u` to 1 and
  `q__z` to 0, so the formula is the value to the bit, and takes the column of
  `q__u`, `v·dx/dq`, which atol holds to exactly `atol/|v|` (at v = 0 the
  column of `q__z`, `dx/dq`, at atol). One run carries every column, as
  bngsim's does. The relative tolerance is the run's, the corrector
  staggered, the columns in the error test, as in bngsim.
- **The output times** are the grid's, from the window's start; AMICI reports
  at exactly the times asked, so it cannot move a row as #1799 does.
- **A failure** names its CVODES flag as bngsim's notes do, so one kind of
  failure reads the same in both records (`CV_TOO_CLOSE` is AMICI's -27). A
  run past the case's budget is a TIMEOUT, as bngsim's is, and AMICI's own
  check that a restart could not take its first step is the kind
  `amici:restart`.

**What AMICI is not given**, listed with why in
`amici-verdicts/coverage.json` (208 points, and the 7 convergence rows of their
groups): the three cases with a table function, which SBML has no form for
(`table_*`); an event with an execution delay, which AMICI refuses
(`event_unlisted_value`); the steady states; the diffrax points; the points that
owe a refusal, since AMICI has none to give; and the points with one-sided
columns, since AMICI does not say which side it gives. Any other permitted
refusal is judged like any answer: AMICI answers.

**The verdict** of a point comes from the two distributions
(`_attribute.py`):

| verdict | when |
|---|---|
| `pass` | neither engine fails on any run |
| `design` | bngsim fails more often than AMICI, beyond what the draws allow, and AMICI on at most 5% of its runs: phase 3's target |
| `integrator` | both fail, in the same way, at rates the draws do not separate, and AMICI is right on the point's controls: a limit #1916 should state as owed |
| `both` | both fail, and AMICI is right on the controls, but not as one limit: in different ways, or at rates the draws separate; each engine's own failure, to read by hand |
| `amici` | AMICI fails more often than bngsim, beyond the draws, and bngsim on at most 5% of its runs: AMICI's own failure |
| `no_oracle` | both fail, and AMICI fails the point's controls too: no second opinion here |
| `no_control` | both fail, and bngsim passes no other point of the row on every run: nothing vouches for AMICI there |
| `rare` | one engine fails, too seldom or on too few runs for the draws to say it fails more |

"Beyond the draws" is Fisher's exact test under Benjamini–Hochberg at
q = 0.01, as `compare` uses it, on the first draws of the set both records ran
the point on: a point one ran on all 480 and the other on the first 24 is read
on those 24 in both. **Both fail** is every point where each engine fails on
some run and neither one-sided verdict holds: a point bngsim fails on every
run and AMICI on 412 of 480 is no bug of bngsim's alone. The **controls** of a
point are the other points of its case row that bngsim passes on every run:
those of its grid and tolerance (another set of columns), else of its grid,
else of the row. AMICI is right on them when it fails on at most 1% of their
runs. Most points have one: of the 747 points both engines fail on some run,
534 have one control, usually the same grid and tolerance's plain run, and 124
none. A `design` verdict needs no controls, since AMICI's runs then pass the
point's own exact reference.

**The same way** is a failure kind both engines show: a wrong answer in the
same column, with median ratios (over all the point's judged runs) within 10
times of each other; the same CVODES flag; a row recorded at another time. A
restart that cannot take its first step is two kinds: bngsim's is CVODES making
no progress (`stall`), AMICI's its own check that CVODES found the root again
at once (`amici:restart`). A run past its budget is no shared kind: the two
budgets differ (bngsim's is wall time, AMICI's `max_time` CPU time), and a
time-out on both says the case is slow for both, not that CVODES cannot
integrate it.

The committed data, `amici-verdicts/`: `records.json` (the two records, the
rule, the pooled rare failures), `coverage.json`, one `verdicts/<family>.jsonl`
per family (each point's counts, failure kinds, median ratios, controls and
q), and `REPORT.md`, rendered from them. The hyphen is on purpose: the tests
put this directory on the path, and a directory named `amici` there imports as
a namespace package in place of AMICI wherever AMICI is not installed. A test
recomputes every verdict, every point's controls and every q from the lines,
and renders the report again. The data is a snapshot of the commit the records
were made at, which `records.json` names: a change to the suite or to the arm
is judged by making the records again, not by this file.

**What it found.** The records: bngsim at df117083, AMICI 1.0.1 (667b17b6b,
not the commit `amici_parity` pins; SUNDIALS 7.1.1) at ce5a81f1's arm, both on
`runs1915`, each point read on all 480 draws but the 541 points and
convergence rows either engine takes 50 ms or more on, read on the first 24.
`amici-verdicts/REPORT.md` has every table. AMICI is given 1,113 of the
suite's 1,142 marks (1,111 of its 1,140 point marks, and both convergence-row
marks):

- **636 are bngsim's switch design, phase 3's target.** bngsim fails them
  beyond the draws, and AMICI fails 9 of them on 1 run of 480 and the rest on
  none. On one failing run of each issue's marks, probed by hand, AMICI is
  right at that run's atol and a decade tighter too. They are every mark of
  #1995 (65: the restart that cannot take its first step), #1989 and #1802
  (27), #2008 (11), #1804 (4), #1991 (2) and #1984 (1); most of #1779's (235
  of 278), #1997's (119 of 144), #2007's (72 of 120), #1996's (23 of 36) and
  #1985's (13 of 16); 18 of #1998's 45, every one on a step or a sawtooth; and
  46 of #1799's 120. Those last hold by construction: AMICI reports every row
  at the time asked, so it cannot move one as #1799 does. They show that a
  design reporting at the asked time is free of #1799, not that CVODES is.
- **None is a limit both engines share, by this rule.** The 3 points it calls
  one are flips of `gauss_clock` at rtol 1e-12: both engines miss dX/dw at the
  pulse by about 4e3 times its tolerance (medians 4,480 and 4,220) on 211 and
  202 of their 480 runs, the narrow pulse's floor #1781's comment of
  2026-11-28 named. That is the contract's (#1916) to state as owed.
- **80 fail on both engines, but not as one limit,** AMICI right on their
  controls:
  - 26 are #1779's and #1996's at rtol 1e-12 on `coupling_window` and
    `coupling_sawtooth`. bngsim makes no progress past the crossing (`stall`)
    or fails just past it (`CV_ERR_FAILURE`), and AMICI's restart there cannot
    take its first step, a decade tighter as well. Neither engine gets past
    the crossing, but each gives out by its own check.
  - 26 are #1799's rows moved on `triangle_time` and `coupling_triangle`, where
    AMICI fails at the corner (`CV_ERR_FAILURE`, `CV_TOO_MUCH_WORK`).
  - 12 are #1998's at the triangles' corners at rtol 1e-12: bngsim's dX/dw is
    wrong, and AMICI runs out of steps or of time.
  - 9 are #1997's on `coupling_window` at rtol 1e-12: bngsim's dX/dw is wrong
    or a row moved, and AMICI's restart gives out.
  - 3 are #1985's on `clock_step` at rtol 1e-12 on the u4 grid with columns.
    bngsim misses a column at the end of the window on every run, by a median
    80 to 110 times its tolerance. AMICI misses one on 123 of 480 runs, by a
    median 38 times, and probed a decade tighter it is no closer. CVODES's
    columns have a floor there that AMICI reaches a quarter of the time and
    bngsim always.
  - 4 are #1779's on `coupling_triangle`, where AMICI runs past the 2 s budget
    on all 24 runs and bngsim does too, or stalls.
- **397 have no second opinion.** On 273, AMICI fails the rows' own passing
  points as well. They are the instants a double apart (#1646, #2003, #2004,
  and 32 of #1799's on `coincident_and` and `coincident_sum`), where AMICI
  fails every run, plain ones too, with the flag #1646 names, `CV_TOO_CLOSE`:
  what two instants an ulp apart are owed is the contract's to say (#2003).
  The rest are the slides (#2021, #2023); the triangles' corners (14 of
  #1779's, 15 of #1998's, 16 of #1799's); restarts at rtol 1e-12 that AMICI
  cannot take on the plain runs either (11 of #1779's, 16 of #1997's, 1 of
  #1996's); the parked states (#1798, #2020); and #1805 and #1807. On 124,
  bngsim passes no other point of the rows on every run: #1634's slides (64),
  #2007's narrow pulses on coarse grids (48), #1836's late switch (8) and
  #1627's events a double apart (4).

**Where AMICI fails** (3,003 points and convergence rows it fails beyond the
draws more often than bngsim, while bngsim fails on at most 5% of their runs:
2,777 points, 2,711 of them points bngsim passes on every run, and 226
convergence rows; most of them in whole rows): every slide (it has no sliding
mode, and its restart gives out); every tie a double apart; the triangles'
corners (`CV_ERR_FAILURE`); narrow pulses on coarse grids, stepped over whole;
a crossing that lands on an output time, where its restart gives out (as
AMICI_KNOWN_ISSUES describes); states parked on a surface, and equalities read
as true after the state leaves; the equality and touch events
(`event_double_apart`, `event_touch_tie`), missed as AMICI_KNOWN_ISSUES's
class 5 says; `periodic_window`, never taken; and `counter_onset_sbml`, whose
right-hand side fails at t = 0.

**The rare failures are mostly bngsim's.** Over the points that fail on under
5% of their runs, bngsim's failing runs outnumber AMICI's on the clocks (314
against 3, of 1.04 million runs each), the events (181 against 13), the steps
(140 against 4), the sawtooths (101 against 9) and the pulses (22 against 0):
the flips #1914 and #1915 found there come from bngsim's design, not from
CVODES. On the bends (10 against 89), residuals (3 against 99) and parked
states (0 against 21) it is the other way round, and on the ties the two are
even (30 against 39).

**How the arm got here.** Three earlier AMICI records were each wrong in a way
found by checking them, not by their verdicts: a log scale on the columns (AMICI
ran on `exp(log(v))`, 25 - 3.6e-15 for 25), one tolerance for every column at
the tightest's (AMICI gave up on 64 points it answers at their own), and one run
per column (a row on a crossing got its species and a column from runs that
located the crossing a hair apart). Under the rule above, all four give the
same verdict on 11,434 of the 12,138 points and convergence rows; the earlier
three differ from the last on 212, 285 and 404 (44, 80 and 17 marks). The
last's control: on all 5,681 points with no column, the verdict is the same as
the second record's, which ran the same values with no parameter rewritten,
apart from 9 whose controls moved; AMICI's failure counts move on 49 of them
(the ties a double apart and the parked states), where writing a column's
parameter as an expression reorders AMICI's arithmetic in its last bit. The arm
has changed since only where no run reads it (a special case libSBML already
covered, and bngsim's own AMICI cache restored after a build): it writes the
same SBML on all 60 cases it converts.

**What the bngsim record found besides.** 36 points the nightly keeps fail on
some of their 480 runs, 24 of them in #1912's and #1913's cases, which no draw
set had covered before:

- `clock_step` (11, at rtol 1e-10): #1799's short row, or dX/dc or
  dX/dk_clock off, on 9 to 94 of 480 runs;
- `clock_step_weak` (6) and `clock_sawtooth_weak` (1): the k_clock column
  wrong on most runs, though the nightly's own run passes. `clock_step_weak`'s
  dX/dk_clock is wrong on 149 to 413 of 480 runs, at twice its value on the run
  probed (#1779's kind), and `clock_sawtooth_weak[a=3.0,b=0.05]`'s comes back
  at 2035 for -0.042 on 455;
- `clock_sawtooth_weak` (4 more, plain runs at rtol 1e-9: 1.0 to 1.1 times the
  allowance on 3 to 8 runs) and `clock_triangle_weak` (2, time-outs on 57 of
  480 runs and 9 of 24).

The other 12 are in the family cases, each on 1 or 2 runs: `abs_state` (5,
#1999's column at the corner), `pulse_clock` and `step_clock` (3 each, #1799's
short row) and `triangle_time` (1, dX/dc). 20 marks passed on some runs, and 2
convergence rows of `step_state` failed on some.

**Speed, in passing.** On these small models a run takes about the same time
in either engine without columns. With columns bngsim is slower at the same
number of steps: in every `run()` its Python layer derives each switch
condition's crossing again in SymPy (#1781's comment of 2026-11-28). The held
engine derives it once per model.

## What the cases found

The cases below were written before the held engine, and each names the bugs it
showed on the engine of the time (`switches="live"`). The points that failed were
marked against their issues: 1,142 of the first 65 cases' at #2036, and more from
#2046's and #2071's. **On the held engine every mark has come out**, the last of
them `late_switch`'s 12 (#1836): over 2^46 and 2^50 time units the doubles near the
switch are coarse, and a column's error grew as rtol tightened. `--switches live`
still shows them.

| issue | what the engine before #2060 did | where |
|---|---|---|
| #1618 | returned a column for a touch event on the instant of an event whose time moves, where it has no value | `event_touch_tie` |
| #1626 | stepped over a window on a species an event sets to a value not listed before the run | `event_unlisted_value` |
| #1627, #1646, #2003, #2004 | merged two instants a double apart, gave a row on one the other's column jump, refused an event there, or gave out with `CV_TOO_CLOSE` | `event_double_apart`, `coincident_sum`, `switch_event` |
| #1634, #2021, #2023, #2030 | chattered instead of sliding: two slides that act on each other, a curved surface, an SBML threshold over the state, a long slide | `slide_pair`, `slide_pair_joint`, `slide_curved`, `slide_species_sbml`, `slide_species` |
| #1657 | gave a table function indexed by a function of time no stops | `table_index_function` |
| #1779 | stalled, timed out or returned wrong columns where a clock carries a crossing far faster than its species | `clock_*_weak`, `clock_sawtooth_literal`, `coupling_*` |
| #1794, #1796 | stepped over a window in `steady_state()`, or stalled an ulp short of a slowly approached threshold | `steady_counter_window`, `steady_slow_threshold` |
| #1795 (fixed first) | stepped over a narrow Gaussian in `run_diffrax` | `diffrax_gaussian` |
| #1797 | took a table's jump into a switch time's column, or returned neither side of its kink | `table_step_switch_time`, `table_kink_switch_time` |
| #1798, #2020 | lost the exit's columns of a state parked at 0, or ended a park early | `parked_zero_window`, `parked_event_onto` |
| #1799 | recorded a row up to 1e-12 from the time asked for | most cases with a row on a crossing |
| #1804 (fixed first) | gave the wrong column where a trigger steps at its own fire instant | `event_trigger_step` |
| #1805, #2052, #2055, #2082 | refused every column of a condition on time with no closed form, of `floor` and `mod` of a state, or for a parameter not asked for | `periodic_window`, `kepler_time`, `quasi_time`, `floor_state`, `mod_state`, `zeno_time` |
| #1807 | rooted a counter-clock pulse's onset twice, and broke its column | `counter_onset_sbml` |
| #1984, #1985, #2000 | lost a column's jump at a clock-carried crossing, or let a clock-rate column stop converging at rtol 1e-12 | `clock_step`, `pulse_clock`, `coupling_step` |
| #1989, #1991, #1802 | took a slowly crossed switch late, or refused the approach as come to rest | `cube_switch`, `slow_threshold_run` |
| #1995, #1996 | made no progress past a stop where a rate jumps, or failed just past a narrow pulse's edge | `step_time`, `pulse_*`, `sawtooth_*`, `coupling_window`, `coupling_sawtooth` |
| #1997, #1998, #1999 | left a residue in a width's column, moved the state along the flow at a clock-carried crossing, or misplaced a corner | `pulse_clock`, `triangle_clock`, `sawtooth_clock`, `step_clock`, `abs_state` |
| #2005 | located a state crossing off in time by about 1e-8 on some step sequences | `event_clock_reset`, `coincident_state`, `band_window` |
| #2007, #2027 | stepped over a Gaussian on a coupled clock, or came back short past a pulse | `coupling_gauss`, `coupling_triangle` |
| #2008, #2098 | took a crossing time's derivative from finite differences, so a column stopped converging | `residual_sum`, `periodic_clock` |
| #2022, #2025, #2026, #2028 | gave out inside a slide, or left it a little off its surface | `slide_time`, `slide_exit`, `slide_species` |
| #2055, #2056 | returned one-sided columns, or none, where a state sits on its surface at the start or after an event | `surface_start`, `surface_event`, `joint_pair`, `joint_corner` |
| #2055, #2057 | returned a value past a surface whose branch is not finite, or named accumulating crossings a failure to solve | `log_surface`, `zeno_time`, `zeno_state` |
| #2071 | lost a window that opens and closes inside one step | `band_window`, `band_window_sbml`, `band_window_event` |
| #2079, #2080 | refused a graze as come to rest, or read a clock's switch as a tie with itself | `graze_exact`, `many_crossings` |
| #2081 | could not meet rtol 1e-12 on CVODES's difference quotient | `clamp_pow`, `abs_pow` |
| #2091 | lost whole windows of a periodic condition on a counter clock | `periodic_clock` |
| #2092, #2093 | refused columns at a joint crossing that move neither, or returned those of one order at a tie | `joint_pair`, `state_event_tie`, `state_time_and` |

Two things the cases show are not failures by the contract, and stay:

* At `log(X)`'s own surface a run with columns refuses, as it owes, but on some
  step sequences CVODES gives out just before the surface, and the refusal names
  the solver's stop (`log_surface`, in the flip table).
* The columns of a slide are refused by name, as D4 permits.

## #1914's families: pulses, steps, sawtooths and bends

Each family is one shape of rate law on each spelling of its condition, built by
`_cases/_families.py`: on `time()` itself, on a counter clock `Tobs` (from `T0`
at `k_clock`), and, for the sawtooth, on #1776's residual `a*time() - b*Tobs`.
Every model keeps the clock T, read or not: its exact value, `T0 + k_clock*t`,
says which time the state a run reports belongs to. Each pulse's crossing sits at
t = 25, a point of `Uniform(31)`, and a row at c for t = 25.37 puts it between
every uniform point. Each case sweeps rtol 1e-6 to 1e-12, the grids `u4`, `u31`,
`aligned2`, `aligned31` and `offset31`, and a plain run beside one with the
columns of its law's own parameters (for #1776's residual, kx, k_clock, c and w:
a and b, which its rows move, have none). Its rows move the width (0.003, 0.1 and
4), the clock rate (0.5, 2 and 8), where the counter stands across the pulse (50,
or 0.05), and whether the crossing sits on a grid point. The Gaussians, the
triangles' controls, take three of the triangles' rows each; having no crossing,
their `aligned31` and `offset31` grids ask for the same rows.

| family | cases | law |
|---|---|---|
| pulse | `pulse_time`, `pulse_clock` | a rectangle of area kx, `if(u>c&&u<c+w, kx/w, 0)` |
| pulse | `gauss_time`, `gauss_clock` | a Gaussian of the triangle's area and s = w/4: no corner, no switch, the triangles' control |
| step | `step_time`, `step_clock` | `if(u>c, k1, k0)`, up and down |
| step | `step_state` | `X -> Y` at `if(Xobs>th, k1, k2)`: a species that switches its own rate |
| sawtooth | `sawtooth_time`, `sawtooth_clock`, `sawtooth_coupled` | a jump up at c and a line back to 0 by c + w; `sawtooth_coupled` is #1776's own model and its healthy couplings |
| bend | `triangle_time`, `triangle_clock` | `kx*(1/w)*max(0,1-abs(u-c)/(w/2))`: corners of max and abs (#1285, #1456, #1777) |
| bend | `min_state`, `abs_state` | `min(vmax, k*Xobs)` and `kx*abs(Xobs-th)` on a decaying X |

**The judges.** The narrow pulses take the window peak, and k = 5e3 with their
convergence rows off, for the floor at rtol 1e-12 (the contract's G11); the
rectangles' take the default k. `step_state` takes the window peak, and an
`Offset` hair of 1e-4 of t*: a state switch's crossing is located only to the
run's own accuracy. Each says why, with its numbers, in its `Judge.why`.

## #1915's coincident surfaces and events

Each case sweeps rtol 1e-6 to 1e-12, the grids `u4`, `u31`, `aligned2`,
`aligned31` and `offset31` (a hair of 1e-4 of t* for the cases whose crossings
are on a species: `coincident_state`, `event_state_reset`,
`event_cross_switch`), and a plain run beside one with the columns of its law's
parameters (for the ties, the rate columns alone as well). Every model keeps a witness clock.
The Antimony cases' rows reach the model through `set_param`, which keeps a
double's last bit: Antimony's text keeps 15 digits, so a literal
25.000000000000004 reads back as 25.0.

| case | law | rows |
|---|---|---|
| `coincident_sum` | `k0 + d1*[t>c1] + d2*[t>c2]`: each switch adds its own term, so every column has its value at the tie | c2 = c1, a double after and before, 1e-9 and 0.5 apart, the tie between grid points, #1627's 0.3 and 0.1*3 |
| `coincident_and` | `k0 + d1*[t>c1 && t>c2]`: at the tie the c columns are one-sided; there and an ulp from it a refusal is permitted | as `coincident_sum` |
| `coincident_state` | `k0 + d1*[X>th1] + d2*[X>th2]` on a decaying X: at the tie the th columns owe a refusal | th2 = th1, a double either way, 1e-4 and well apart, the tie early |
| `switch_event` | `piecewise(k1, time > c, k0)`, and an event at te that sets X = a*X + d: at te = c the c and te columns owe a refusal | te = c, a double after and before, 0.5 either way, a = 0 (set) and 0.5, #1627's doubles either way |
| `event_state_reset` | an event that sets X = a*X + d each time X falls through th | 1, 3, 5, 6 and 16 firings |
| `event_cross_switch` | `piecewise(k1, X > th, k2)`, and an event at tau that sets X = xr across the switch's surface, with no root | set above, below, before the natural crossing, late |
| `event_clock_reset` | a counter T, a window on it, and an event that sets T back to 0 | the pulse moved, cut short, before the reset, both, wide, on a faster clock |

Every closed form is checked against central differences of its own species,
and against its spec integrated branch by branch, resets included, on 16 rows
whose instants differ (a double apart is two instants at 30 digits).

**The judges.** The state cases and `event_clock_reset`, whose pulse is 0.05
wide, take the window peak. The convergence rows are off in `event_state_reset`
and `switch_event`, whose own error at rtol 1e-12 is tens of times rtol. k is the
default everywhere. Each case says why in its `Judge.why`.

## #1915's clock couplings and multi-species residuals

**The couplings.** A pulse or step on #1776's residual `u = a*time() - b*Tobs`,
the counter clock `Tobs` at `k_clock`. u runs at `r = a - b*k_clock`, and the clock
carries a share `phi = -b*k_clock/r` of that rate: 1 for a condition on the clock
alone, 0 for one on `time()` alone, negative where the clock pulls u back against
time. Every row holds r at 1, so the crossing sits at t = 25 whatever the
coupling, and moves only the share (`coupling.share(phi)`: a = 1 - phi,
b = -phi/k_clock). #1776's fix covers a clock that carries its crossing against
the state down to a share of about 0.067 (#1779). The rows run from -1 through
that edge to -0.01, and from 0.01 to 2 on the other side; #1913's
`clock_*_weak` cases take the weaker couplings at #1779's own rows.

| case | law | rows |
|---|---|---|
| `coupling_window` | a window w wide on u | shares -1, -0.3, -0.1, -0.03, -0.01, 0.01, 0.03, 0.1, 0.3 and 2; six of them 0.1 wide; k_clock 0.5 and 8 at shares of -0.1 and 0.1 |
| `coupling_triangle` | #1779's triangle | as `coupling_window` |
| `coupling_sawtooth` | #1779's sawtooth | as `coupling_window` |
| `coupling_gauss` | the corner-free control, a Gaussian | shares -1, -0.01 and 2 |
| `coupling_step` | a step from k0 to k1 | the ten shares; k1 = 30 at four; k_clock 0.5 and 8 |

**The residuals.** A switch whose surface reads several species, each decaying
at its own rate, so the crossing time is a formula, or for the sum a root taken
at 30 digits. The grids' hair is 1e-4 of t*, as `step_state`'s.

| case | surface | rows |
|---|---|---|
| `residual_diff` | `A - w*B`, X -> Y switching on it | t* = 11.5, 23 and 2.56; w moving B's scale a million either way; k2 = 2 |
| `residual_product` | `A*B` | t* = 23, 12 and 9.6; B and th a millionth of A's scale; k2 = 2 |
| `residual_sum` | the sum of five species | t* = 14.1, early and late; kd1 = 0.04; k2 = 2 |
| `residual_feedback` | `A - w*B`, switching A's own rate | t* = 11.5 and 2.56; w either way; k2 = 0.15 |

Every closed form is checked against central differences of its own species, and
against its spec integrated branch by branch on rows 4 wide (a Taylor method at
30 digits through a pulse 0.003 wide costs gigabytes, and the closed form's width
is a parameter like any other).

**The judges.** `coupling_triangle`, `coupling_sawtooth` and `coupling_gauss` take
#1914's narrow pulses' judge, k = 5e3, and `coupling_window` the default k beside
it. `coupling_step` takes the default. The residuals take the window peak, and
`residual_product` has its convergence rows off. Each case says why, with its
numbers, in `Judge.why`.

## #1915's slides and parked states

Where the flows on both sides of a surface point into it, the state slides along
it on Filippov's blend of the two flows, which keeps it on the surface; a
quantity that reads the switch's branch there reads Filippov's weight. Each
slide case's closed form is that sliding solution written by hand (#926, #1331's
families, #1634's pair), and each slide on one surface is also checked against
its spec integrated branch by branch with Filippov's rule
(`Branchwise(slides=True)`): the sliding field, its weight, the columns'
saltation into the slide and the exit where the weight leaves (0, 1), all
derived from the spec. A slide that meets a second surface is refused there:
Filippov's rule leaves a slide on two surfaces at once open.

The parked cases hold a state exactly on its surface, where its own branch's
flow is 0 (the #1279 and #1451 line).

| case | law | rows |
|---|---|---|
| `slide_constant` | #926: S' = if(S < lv, amp, -dn) from 0, and Y' = [S < lv] | the slide from 0.5, 2 and 6.25, from a grid point (25) and between (25.38); weights 1/3 and 3/5 |
| `slide_species` | #1331: X' = if(X > Y, -k*X, b) under a species line Y = y0 + c*t | rising and falling lines, a slide that ends at 25 and one past the window, caught at 0.53 and 0.067 |
| `slide_species_sbml` | the same in Antimony, `piecewise(-k*X, X > Y, b)` | as `slide_species` |
| `slide_time` | the line on time, X > a + c*time() | as `slide_species` |
| `slide_exit` | the lower flow p1 - p2*t runs out, and X leaves Y downward | exits at 10, 16 and 25 |
| `slide_curved` | the curve X = Y^2/q, whose gradient reads Y | exits at 16, 26, 26.25 and 28 |
| `slide_pair` | #1634: S1 slides at 1, its switch moves S2's rate, and S2 slides at 2; Y2 reads S2's branch | #1634's own, k12 = 0.25, dn1 = 2, up2 = 2 with dn2 = 1.5 |
| `slide_pair_joint` | the pair, with Y2 reading the joint branch S1 < 1 && S2 < 2 | as `slide_pair` |
| `parked_on_surface` | X starts on its surface, where its own branch's flow is 0; a time switch at tp lifts it off | tp = 5, 25, 25.37 and 40 (past the run), kb, kp |
| `parked_event_onto` | #1279's first row: an event at te sets B = 0 onto the equality B == 0 that Y's rate reads | te = 1 and 2.5, a, q, kb |
| `parked_asymptote` | #1451's mechanism without its model: X approaches th - dl from below and never reaches the step | dl = 1e-3, 0 and 1e-12 (a park like GH #176's, which sits 1e-11 under 50) |

**What the frame gains.** `Branchwise(slides=True)`, above. `Permitted.match`,
the words a permitted refusal's message must hold where its class alone is too
broad (#1548's rest is a plain `SimulationError`). `NoReference.columns_refusal`,
a refusal owed by the points with columns, whose species may still be checked.
`slide_pair_joint` is the suite's first case with no reference: once both slide,
Y2 reads their joint branch, whose Filippov weight only the two marginals bound,
so Y2 and its columns have no single value, and every run returns Y2. So every
run of it owes a refusal by name (contract D5): a plain one a `SimulationError`
with the code `solver.slide_not_unique` (#2057, which added
`NoReference.refusal_code` for it), one with columns
`SensitivityRefusedDuringRunError`. The case also keeps what a run that comes
back must hold, once D5's rule is in (#2063): S1, S2 and Y1 exactly, and Y2
inside the band Filippov's set allows. A validated integrator (#2006) would not
give it one answer either.

**The refusals.** A sensitivity run of a slide may refuse its columns by name,
which #1781 lets an engine do: each slide case with columns permits
`SensitivityRefusedDuringRunError`, its message saying the state is held on the
surface, once its slide begins (`slide_pair` has no columns, and
`slide_pair_joint` owes its refusals), and bngsim refuses every one. A stretch parked on a surface may be refused where its exit
lies inside the run (#1279's rule), and must be answered where it outlasts it.
A state at rest within the run's tolerance of a step may be refused as come to
rest (#1548), and must not take the far branch.

**The judges.** The single slides take the window peak: their entry and exit are
crossings on the state, located only to the run's own accuracy. The pairs and the
parked states take the default.

## #2046's gaps in the contract, part 1: grazing, Zeno, many crossings and D8

The contract (`docs/development/integrator-contract.md`) listed guarantees no
case checked. Part 1 adds a case for three of them (`_cases/gap.py`), each
against a closed form or a refusal the contract owes:

| case | law | rows |
|---|---|---|
| `graze_near` | X' = a(T - t) rises to a peak of aT²/2 = 6.25 and falls; Y grows at k while X > c | c = 6.1 (two crossings, \|X'\| = 0.077 at each) and 6.3 (the peak missed) |
| `graze_close` | the same at c = 6.24: crossings 2 apart where \|X'\| = 0.02 | one |
| `graze_exact` | the same with c = aT²/2, a tangent at t = T: every column of a, T or c owes `SensitivityRefusedForParametersError` (G5, D12) | T = 25 and 12.5 |
| `zeno_time` | Y grows while sin(1/(T - t)) > 0, whose crossings accumulate at T: every point owes D6's `solver.chattering`. Their gaps go as 1/(πn²), under D6 (b)'s floor; gaps that shrink geometrically, D6 (b)'s other clause, have no case yet | T = 25 and 12.5 |
| `many_crossings` | Y grows while cos(w·X) > c, X a counter clock: 300 crossings over the window (30 at w = π), which G10's guard must not take for Zeno behaviour | w = 10π and π, c = 0 and 0.5 |
| `guard_sqrt`, `clamp_sqrt`, `abs_sqrt` | X drains through 0 at t* = x0/kd, and Y grows at `if(X>0,X^0.5,0)`, `sqrt(max(X,0))` or `sqrt(abs(X))` (BIOMD0000000373's form): branches not finite past their surface (D8). Plain runs only | t* = 10, 25 and 50 (past the window) |
| `guard_pow`, `clamp_pow`, `abs_pow` | the same at X^1.5, with the columns | as above |
| `log_surface` | Y grows at `if(X>0,log(X),0)`, not finite on its own surface: a run whose window reaches t* owes D8's `solver.branch_not_finite` | as above |

**What the frame gains.** `Owed.code`: an owed refusal can name its stable code
(`BngsimError.code`) where the class alone is too broad, as D6's and D8's plain
`SimulationError` are; a refusal of the right class with another code fails,
and says which code it carried.

**Why the √ drains have no columns.** X^0.5's slope is infinite at 0, so a
column's integrand goes as (t* - t)^(-1/2) there: a crossing located a time d
short of t* moves dY/dkd by t*·sqrt(d/kd). d is wherever the root lands in
CVODES's bracket, up to 100·uround·(|t| + |h|), so the error is set by the
root's last bits, as their square root, and not by rtol. The X^1.5 drains are no
more finite past the surface, and their slope there is finite.

## #2046's gaps in the contract, part 2: states on a surface, switches classified together, D11, ties, periodic and integer conditions

Part 2 adds a case for six more of the contract's gaps (`_cases/gap2.py`), each
against a closed form or a refusal the contract owes:

| case | law | rows |
|---|---|---|
| `surface_start` | X' = if(X > th, a, b) and Y' = if(X > th, k1, k0), X starting on th: G9's six kinds, by the two flows (W, b's branch, is the one the condition as written gives on the surface) | one row per kind, D13's twice (both flows leave; W's holds while O's leaves), and a start below th that crosses at t = 1.3 |
| `surface_event` | the same flows, X rising from 1, and an event at te = 1.37 that sets X = xr: at xr = th the event leaves the state on its surface (gap 7 is the `cross` row; gap 3's D13 the `d13` rows) | as above, and a landing below th that crosses at 2.67 |
| `joint_pair` | X' = if(Z > c2, p, 1), Z' = if(X > c1, q, 1) from 0: at c1 = c2 both switches are located at t = c1, and their flows read each other's branch, so they are classified together (G9) | the tie with (p, q) = (-2, 0.5) (W, O), (2, -0.5) (O, W) and (2, 3) (both cross), and c1 or c2 at 2.05 |
| `kepler_time` | X -> Y at k1 once time() - e·sin(time()) > M: Kepler's equation, no closed form, monotone, so a pass can bracket it (D11 (b)) | (e, M) = (0.5, 10), (0.9, 20), (0, 15.37) |
| `quasi_time` | X -> Y at k1 while sin(time()) + sin(√2·time()) > c: quasi-periodic, which a pass cannot bracket, so a root on t (D11 (a)) | c = 0.8 and 1 |
| `state_event_tie` | #945's shape on a decaying X, which is no clock: W grows at q·Z while X < th, and an event at tau halves Z | tau on X's crossing t*, and 1 either side |
| `state_time_sum`, `state_time_and` | #946's shape on the same X: U grows at k2 once time() > thr, and V at k3 once X < th, in a rate law of its own or as a product with the time switch | thr on t*, and 1 either side |
| `periodic_clock` | `periodic_window` on a counter clock: X made at c while sin(w·T) > thr, T = T0 + kc·t | the base (0.0142 wide every 0.314), kc = 0.5, T0 = 0.05, thr = 0.5 |
| `floor_state`, `mod_state` | Y' = ky·floor(X) and Y' = ky·[X % 1 < 1/2], X decaying: a surface per integer (or half integer) | k = 0.1 and 0.2; x0 = 10.3 and 10.7 |

**What the cases owe.** Every value and column has a closed form, and the
branch-by-branch reference agrees with each one it can follow (it refuses a
start on a surface and two crossings at one instant) to 2e-13. Owed refusals,
all `SensitivityRefusedForParametersError` (D12):

* a column that moves a state on its surface off it (x0's or xr's, and th's)
  wherever it has no derivative: at D13's surface the answer jumps as it moves,
  and at the cross, park and leave kinds the two one-sided derivatives differ.
  On the slide both sides draw the state in, the columns have values, and an
  engine may refuse them by name (D4). a's and b's owe it on a kind's border
  (a = 0 at `park_o`, b = 0 at `park_w` and D13's second row), where the flow that
  moves sorts the state into a neighbour; k0's and k1's never do, and say which
  branch held;
* c1's and c2's columns at `joint_pair`'s tie, which move one crossing past the
  other;
* tau's, k's and th's at `state_event_tie`'s tie, and thr's, k's and th's at
  `state_time_and`'s, where the order decides the answer. `state_time_sum`'s
  are owed at its tie: additive, the order does not matter (G7).

(p, q) = (-1, -1) in `joint_pair`, where reading each switch with the other on
its branch has two solutions, is not swept: the contract decides neither, and
the reference refuses it. Nor are rows a state crossing's own error from an
event or a time switch, which no decision covers either.

## #2046's gaps in the contract, part 3: the compiled code, the JAX path, steady states, many switches, Zeno on a state switch, near ties and a joint corner

Part 3 adds a case for each of the contract's last gaps (`_cases/gap3.py`), and
rows to part 2's tie cases, each against a closed form, a limit or a refusal the
contract owes. With it the contract's "What no case checks yet" is empty. Two of
its lines waited on decisions the contract had not taken, and the maintainer took
both on 2026-11-30: D15 (a state crossing within the run's accuracy of an
instant: the columns the order decides may be refused by name, never returned
in the wrong order) and D16 (two switches whose joint classification has two
solutions: refused by name, `solver.branch_not_unique`).

| gap | case | what | owed |
|---|---|---|---|
| 8 | every state-switch case | its plain points on the compiled code too (`plain_engines`), beside `ode`'s, which are the interpreter's | what the `ode` point owes |
| 9 | `diffrax_window` | `time_window`'s pulse on the JAX path, which splits its run at the two times | values |
| 9 | `diffrax_state` | `step_state`'s switch on the state, on the JAX path | `run_diffrax`'s refusal by name, `UsageError` with `usage.method_unsupported` (D9) |
| 9 | `steady_switch` | X' = if(X < th, s_hi, s_lo) - kd·X from 0, by `steady_state()` by integration and by Newton: a rest on the start's branch, and one past a crossing | values, `converged=True` |
| 9 | `steady_slide`, `steady_slide_newton` | the same with s_lo/kd < th < s_hi/kd: a slide's rest at th | by integration, th; by Newton, a refusal by name, since the branches its signs give never settle (D9) |
| 9 | `steady_clock_window` | `steady_counter_window`'s march on clocks at rates 2 and 0.5, and a wide window, by integration only: the rest depends on the path, which Newton's root does not see | values |
| 12 | `many_switches_30`, `_300`, `_3000` | N independent copies of one step switch, crossed one at a time (`s = 4`) and all at one instant (`s = 0`); `_3000` plain runs at rtol 1e-8 only | values; their run times are recorded |
| Zeno | `zeno_state` | the twisting oscillator x'' = -a·sign(x) - b·sign(x'), a > b > 0, as two species: crossings of both surfaces whose gaps shrink by q = sqrt((a - b)/(a + b)), accumulating at t_inf | D6's `solver.chattering` on every point: every window reaches t_inf |
| D15 | `state_event_tie`, `state_time_sum`, `state_time_and` | rows with the event or the time switch a millionth either side of t* | plain runs, values; the columns the order decides may be refused by name, never returned in the wrong order |
| D16 | `joint_corner` | `joint_pair`'s model with p and q both negative: two joint classifications leave the corner | `solver.branch_not_unique` on every point |

**What the frame gains.** `Axes.plain_engines` twins each plain point on
another engine. `Limit` may owe a refusal (`Limit.owes`), as Newton's on a
slide's rest does. And each run type has a model of its own (`_sweep.slot`), so
`ode`'s plain points are the interpreter's, as on a freshly loaded model.

**The interpreter and the compiled code agree.** Every `ode` plain point and its
compiled twin give the same outcomes under the draws.

**Many switches** (gap 12): a copy's error grows with the crossings before its
own, so `many_switches_300` takes k = 5e3 with its convergence rows off.

## #2071's pair of crossings inside one step (D14)

`_cases/pair.py` adds the cases for the contract's D14, which the maintainer
took on 2026-12-04: what the engine owes where a residual crosses its surface
and crosses back inside one CVODES step, on the same side at both of the step's
ends, so that the root finder never sees the pair. It owes a screen of every
step, on every root: each window found, and its crossings located as any
other's (G3). The contract has the options not taken and their costs.

X' = w·(V - m) and V' = -w·(X - m), a harmonic oscillator about m = 2 from
(X0, V0), runs X through the band (c1, c2) = (1.985, 2.015) twice a period,
where X is fastest: a window of 0.03 each time, 10 over the run to t = 30, and
Y grows at k inside the band. The band sits where X is fastest so that each
window is well conditioned, its edges located to the run's error in X over
|X'| as any crossing's are; at a peak, a window hidden in one step is a near
graze (`graze_close`). The reference is a closed form (`band_oscillator` in
`_closed_forms.py`): the windows' edges by the arcsine, and their derivatives
in every parameter by the dual numbers (`_D`).

| case | what | owed |
|---|---|---|
| `band_window` | the band in a `.net` rate law; rows of another amplitude and phase (X0 = 2.5, V0 = 2.6: 9 windows, 0.038 wide) and of a band 0.2 wide | values: Y is k times the time X spends in the band |
| `band_window_sbml` | the same band as an SBML piecewise | values |
| `band_window_event` | an SBML event the band triggers, which adds 1 to N as each window opens | values: N = 10, and X's and V's columns in w, X0 and V0 |

The cases take k = 5e3, G11's floor judge: Y is read off 20 crossing
times, each located only to the run's error in X over |X'|, so Y's error runs to
some 130 times its tolerance for each rtol of X's own.
