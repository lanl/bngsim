# `discontinuity`: rate-law switches against exact references

Phase 0 of [#1781](https://github.com/lanl/bngsim/issues/1781) (this skeleton:
[#1912](https://github.com/lanl/bngsim/issues/1912)). Each case is a model whose
rate laws switch (`if()`, `max`, `min`, `abs`, pulses, clocks, state thresholds).
The suite sweeps each one over its parameters, tolerances, output grids and
sensitivity columns, and judges every run against a reference that does not use
bngsim's switch machinery. #1781 rebuilds the integrator's crossing handling; this
suite is the safety net for that work, and it shows the effect of each change.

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
* **points left out** (`exclude`), each with its reason: only a point whose
  outcome rides on the step sequence. That is a point that passes on some runs
  and fails on others as atol moves in its last digits (by 1 part in 1e12 to 2.5
  in 1e11), or one that passed every such run but came within 2 times of its
  allowance on one, from a median well below it. No mark can hold such a point,
  and it would flap from night to night. Every case takes its own from
  `_cases/_flips.py`, which `discontinuity_draws.py flips` writes from draw
  records (below; #1912's and #1913's cases since #2037);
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
`OneSidedSensitivityWarning`. Today's engine refuses such a column, which stays
permitted.

At a sample taken exactly at a crossing time the columns jump, so a reference
gives both limits there. Until the contract fixes which side a run owes (#1916),
the judge accepts either side, and each row records which one bngsim gave.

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
tolerances, the tighter run's ratio is past 30 and past the looser one's ratio
times the square root of their ratio: an error that stops falling, as #1227's
did. In the seed cases every healthy row sits at under half of that allowance.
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
the compiler or platform, a new solver option, and #1781's phase 3 above all.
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
| #1914's 14 cases (`runs1914`) | 3,000 | 263 | 4.6 min |
| #1915's 27 cases (`runs1915`) | 8,100 | 480 | 3.0 h |
| the whole suite (`d0`) | 11,798 | 1 | 78 s |
| the whole suite (`runs1915`, estimated) | 11,798 | 480 | about 5 h |

About 84% of a draw's time is runs cut by their case's budget, nearly all of
them marks that time out on every run (#1779's weak couplings at 2 and 10 s,
the chattering slides at 1 s). Draw those with fewer draws (`--points marked
--draws 0:24`) where their outcome is all that is asked. Use 12 workers, not 16:
an efficiency core runs slower, and a run near its budget could time out there.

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

**How phase 3's engine is to be judged.** Record main and the new engine on
the same machine and draw set, the new engine by its solver option
(`--sim-option` or `--run-option`), and compare them:

* a point whose failure rate rose beyond the draws is a regression to explain;
* a point that now always passes is a fix, whose mark comes out once the
  nightly agrees;
* a failure type new to a point is a new kind of failure, even on one run:
  each is filed or explained, never read as noise;
* the pooled rate says whether the engine is more or less stable as a whole;
* the ratio shifts and tails say where its accuracy moved.

Then the nightly is re-baselined once, deliberately, as #1781's plan says,
with the comparison as its reason. What counts as passing is the contract's to
state (#1916); the record and the comparison are the evidence.

**The flip table is regenerated from records.**

```bash
.venv/bin/python parity_checks/discontinuity/discontinuity_draws.py flips \
    --record runs1914_1915=/tmp/draws/u --record runs1915=/tmp/draws/r1915 --check
```

`--check` compares the table it would write with the committed one by what it
means (every count, kind, text and `for_case`), and `--write` writes
`_cases/_flips.py`; edit `_cases/_flips_input.py`, not the table.

Regenerated from fresh records of both sets (main at 541ac0be, macOS arm64),
every one of the table's 568 keys and counts came back. Six kinds the records'
failing runs contradicted were corrected: a residue that is #2005's located
crossing, a slide exit's lone CV_CONV_FAILURE that had been read as #2025's
offset, and four `slide_time` points whose failing runs also come off the
slide's end low (below). Five texts were made to say what all their runs show:
`located`, `short_edge` and `weak_type` widened, `onto_type`'s CVODE flag
corrected, and a near mark's runs judged by its ratio counted. And 25 of part
2's points whose failing runs failed in two ways, named before by the way most
failed, are now named for both (`short+moved`: #1799's short row on most of
them, #1998's moved state on the others), each such kind's text joining its
parts'. Eight flips whose kind no rule tells from its runs' signatures were
carried with what their runs showed (`KIND_OVERRIDES`; 11 since #2037). From the
records, `_flipgen.py` measures each entry's count, its kind (from its failing
runs' signatures, by each section's rules), the type flips, and the near misses
by #1915's rules. It carries what a record of these sets cannot give: 38 points
a review's own draws found, which kept one outcome on all of this set's runs
here, and 5 carriers (3 then, 2 from #2037), left out so their group's
convergence row holds; each is
checked against the record. It refuses to write a table from records of two
builds, from a record made with solver options, or from one with lost runs, and
a table with a mark that passed or failed as two types, an unmarked point that
fails every run, a convergence row of the kept points that fails on a draw, or
a flip whose failure no rule names: each rule names a kind only for the failure
its text describes, so a new kind of failure is a finding to file.

**#2037: the whole suite under draws.** Until #2037 the table covered #1914's
and #1915's cases only. Now every point of all 65 cases, exclusions included,
has run under draws: #1912's and #1913's 24 cases on `runs1915`'s 480, as
#1915's were, and #1914's 14 on `runs1914_1915`'s 545, every atol either set
ever ran them at (main at 43cfa329, macOS arm64). Its records were made at
suite a445969f. After them the branch changed only what decides no draw's
outcome or signature: marks (which prefix a failing note with "known #N:",
which `signature` reads past), slices, notes and judges' texts, the table, and
the generator. All 68 of main's `FLIPS` counts come back on the union record's
first 263 draws. The suite's digest has moved, so `record` would not resume
those records, and `flips` does not ask it to. The table went from 568 entries to
629, and 51 nightly rows left the sweep: 30 points it kept that changed
outcome on some runs, and 21 marks that passed on some. Three convergence
rows are new: a group that holds a mark has none, and `step_clock[k1=30.0]`'s
column groups on aligned2, aligned31 and u31 lost theirs, #1998's at rtol
1e-12, to the table. Each passed all 545 runs. Five convergence rows keep
their key and judge fewer points, their group having lost a flip or a carrier
(`step_clock[c=12.5,k_clock=0.5]` on aligned2, `[c=200.0,k_clock=8.0]` and
`[c=50.74]` on aligned31, and `step_state`'s two); each holds on every draw.
No other row's outcome or subclass changed, and one row's mark names another
issue: `clock_step[a=2.5,b=0.5]` at rtol 1e-12 on offset31, #1799's before and
#1985's now (below). The sweep had 11,727 rows; #2046's part 1 (below) adds
1,185, for 12,912, and 56 table entries (`FLIPS_2046`), for 685; its part 2
adds 2,128 rows, for 15,040, and 79 entries (`FLIPS_2046_2`), for 764; its part
3 adds 6,644 rows, for 21,684, and 199 entries (`FLIPS_2046_3`), 93 of them
moved from earlier sections, for 870; and #2071 (below) adds 223 rows, for
21,907, and 15 entries (`FLIPS_2071`), for 885.

- **#1912's and #1913's cases** (`FLIPS_1912`, 41 entries): 20 of the 24 kept
  one outcome on every run, none near its allowance. The four clock cases did
  not.
  - `clock_step` (22): at rtol 1e-10 its row on the crossing comes back short
    on some step sequences (#1799), and on others the c column's jump is lost,
    dX/dc exactly 0 from the crossing on, with no error (#1984). On the
    uniform grid the short row is too few ulps short for the grid's check
    and holds the column past the crossing instead (dX/dc = 6.67 for 0). At
    rtol 1e-12 #1985's floor fails most runs, the k_clock column at 75 to 364
    times its tolerance and the c column beside it at 69 to 191, but on 13 to
    41% of them a row at or past the crossing holds the columns at 14 to 36,
    under k_sens = 50: 10 of its 15 marks there passed on some, and with
    #1984's 11 came out. On the uniform grid 31 of those runs are #1799's
    instead, a row a few ulps short holding dX/dk_clock at 250 for 0. On that
    grid a column's signature cannot tell #1984's lost jump (0 for 2.45) from
    #1799's held column (6.67 for 0); the two points whose runs all show one
    are read by hand (`KIND_OVERRIDES`). #1984 has no mark
    left: its point passed 423 of 480 runs, and whether a run loses the jump
    rides on where the step sequence puts the crossing beside the row, so no
    point of it fails on every run. The table names it on 8 points. #1985
    keeps the 5 marks that failed all 480: u4 on each row, where their closest
    run was 1.50 times k_sens, and offset31 at a = 1, b = -1 and at a = 2.5,
    b = 0.5. The last was #1799's mark, but #1985's columns fail it on 292 of
    those runs and its short row on 188, so it is #1985's now.
  - `clock_step_weak` (6, the 10 hand-written exclusions' 6): the k_clock
    columns come back at exactly twice their value at t = 30 on 149 to 413 of
    the 480 runs, with no error (#1779), the nightly's own run at rtol 1e-9
    among them on macOS.
  - `clock_sawtooth_weak` (9): with columns at rtol 1e-6 its k_clock columns
    come back of the other sign and about 5e4 times their size on 421 to 455
    runs, with no error (#1779): dX/dk_clock = 2035 for -0.042 at b = 0.05.
    Three marks among them passed on 26 to 59 runs. Four plain runs at 1e-9
    come back with Y about 3.1e-6 high on 3 to 8 runs, 1.0e3 to 1.1e3 times
    their tolerance where their other runs hold a median of 6; one more
    passed all 480 but rose to 668.
  - `clock_triangle_weak` (4): stalls on some step sequences, cut off at
    10 s on 57 and 89 runs at b = 0.03 and 0.05 where the runs that passed
    took 0.6 s or less; b = 0.01's marks passed 2 runs at rtol 1e-9 and at
    1e-11 failed as a stall on some runs and a time-out on others.
- **#1914's cases** (`FLIPS`, 68 entries to 88): 66 of the 68 kept their kinds
  over the 282 new runs, and every count is now of 545. 12 points it kept changed
  outcome on 1 or 2 runs: `abs_state` (5, #1999's kd column at the corner,
  2e-9 to 2e-7 of itself off), `pulse_clock` and `step_clock` (3 each,
  #1799's short row) and `triangle_time` (1, a roundoff step: CVODE's
  t + h == t at the pulse's leading edge, which bngsim warns of, #1837, and
  the c column off from there). 5 marks passed on 1 run: `step_clock[k1=30.0]`
  at rtol 1e-12 (#1998, offset31 keeps its mark) and `sawtooth_coupled[a=1.0,
  b=-1.0]` at 1e-6 (#1799). The other two: `pulse_clock[T0=-49.95,
  c=0.04999999999999716]` at rtol 1e-10 on aligned31 failed as #1799's short
  row on 9 runs (8 distinct atols: draws 11 and 484 share one) and as #2000's
  lost w column on 1, so #1914's rule now reads
  runs one by one, as #1915's do (no point failed two ways on #1914's own
  runs); and at 1e-12 on aligned31, a near miss before, it failed once as a
  short row. One kept point passed all 545 but rose to 0.76 of its allowance
  (#1997's residue, `NEAR_TEXT`), and two convergence rows of
  `step_state` failed on one draw each: on one its rtol 1e-10 point rose to 129
  times its tolerance, a crossing located off in time (#2005's kind); on the
  other its rtol 1e-8 point came in at 9.8 against its median of 37, so that
  1e-10's usual 102 reads as a rise. Each such point is carried out (`CARRIED`,
  `carrier_located` and `carrier_low`) so its row holds on every draw.
- **#1915's cases** (`FLIPS_1915`, 500 entries) came back as they were.

The near rules now read each run against its own allowance (`Point.fracs`):
`clock_step` holds its columns to k_sens = 50 beside a k_state of 1e3, and
read against the larger k its #1985 marks looked within 1.5 times of it, while
a column near 50 would have gone unseen. `clock_step` and `cube_switch` are the
only cases whose two k differ, both new to the table, so no other entry moved.
Four slices took a point the table now leaves out; each takes a neighbour that
kept its outcome on every run (`abs_state`, `clock_step`, `sawtooth_coupled`,
`step_clock`).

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
convergence rows of `step_state` failed on some. #2037 measured them all again
on fresh records and left them out ("Judging a change by distributions").

**Speed, in passing.** On these small models a run takes about the same time
in either engine without columns. With columns bngsim is slower at the same
number of steps: in every `run()` its Python layer derives each switch
condition's crossing again in SymPy (#1781's comment of 2026-11-28), which
#1781's later phases remove.

## What the seed found

Three bugs, each marked against its issue when the seed was written. They show
on macOS arm64 and on the nightly's Linux x86_64 alike, at the same ratios. Under
#2037's draws, on a grid with a row at or past the crossing, each passed on
some step sequences: those points are in the flip table. #1985 keeps five
marks, the points that failed every run (u4 on each row, and two on offset31
where #1985's columns fail most runs and #1799's short row the rest). #1984 and
#1799 have no mark left in `clock_step` ("Judging a change by distributions"):

* **#1984**: `clock_step[a=1.0,b=-1.0]` at rtol 1e-10 on `Aligned(2)`, with rows
  at t = 0, 25 (the crossing) and 30 only. From the crossing on, `dX/dk_clock`
  and `dX/dc` come back exactly 0: the step's jump is lost, and nothing warns.
* **#1985**: every `clock_step` column point at rtol 1e-12 is 93 to 286 times
  its tolerance on the nightly's run (75 to 364 over #2037's draws, which
  pass 13 to 41% of the time on a grid with a row at or past the crossing),
  where rtol 1e-6 to 1e-10 hold every column within 31 times. An
  output row at or before the crossing does it. The case states `k_sens = 50`
  to catch it, and turns its convergence rows off: from rtol 1e-10 to 1e-12 the
  error grows 4 to 46 times across the groups, which no convergence rule could
  split without flapping.
* **#1799**: `clock_step[a=2.5,b=0.5]` at rtol 1e-12. The row asked for at
  t = 25, the crossing, comes back at t = 24.999999999999996. A sensitivity run
  records a row up to 1e-12 short of the time asked for. Under #2037's draws it
  does so on some step sequences only, beside #1985's columns on most: its
  aligned points are in the flip table, and offset31's is marked #1985.

## #1913's cases: the open bugs in #1781's area

Each bug that reproduced on main (f73ed887, 2026-11-27) is a case of its own,
whose failing points are marked against it. The cases keep points that pass,
off the bug's row or grid, unless the note says why none can.

| case | bug | what fails |
|---|---|---|
| `event_touch_tie` | #1618 | a touch event on the instant of an event whose time moves: dX/dtau has no value there, and the run returns one |
| `event_unlisted_value` | #1626 | a window on a species an event sets to a value not listed before the run is stepped over on 2 rows |
| `event_double_apart` | #1627 | two event stops a double apart are merged: an equality never fires, an instant runs before a switch |
| `table_index_function` | #1657 | a step tfun indexed by `h() = time()` gets no stops; A(50) = 0 for 10 on every grid |
| `clock_triangle_weak`, `clock_step_weak`, `clock_sawtooth_weak`, `clock_sawtooth_literal` | #1779 | a crossing the clock carries far faster than its species: stalls, time-outs and wrong columns |
| `steady_counter_window` | #1794 | `steady_state()` steps over a window on a unit-rate counter clock |
| `diffrax_gaussian` | #1795, fixed | `run_diffrax` stepped over a narrow Gaussian pulse: X(100) = 0 for 100. Its points now pass |
| `steady_slow_threshold` | #1796 | `steady_state()` stalls one ulp short of a slowly approached threshold |
| `table_step_switch_time`, `table_kink_switch_time` | #1797 | a switch time on a step tfun's breakpoint takes the table's jump into its column, or returns neither side of a kink |
| `parked_zero_window` | #1798 | `if(Bobs<=0&&Bobs>=0, kb, 0)` on a state parked at 0 loses the exit time's columns |
| `event_row_short` | #1799 | on #765's model, a sensitivity run records the row at 3e-11 from 2.95e-11 |
| `cube_switch` | #1989 | both engines take `Aobs^3 > c` 7e-13 of A late (compiled, it was never taken at 5 of its 13 thresholds until #1802 was fixed) |
| `event_trigger_step` | #1804, fixed | a trigger that steps at its own fire instant: dB/dT0 was -(T0+1)/T0 for -1. Its points now pass |
| `periodic_window` | #1805 | refused for every parameter, though no parameter moves the window |
| `counter_onset_sbml` | #1807 | the SBML loader's extra root breaks a counter-clock pulse's onset column |
| `late_switch` | #1836 | a switch late in a long run, where the doubles are coarse |
| `slow_threshold_run` | #1991, #1989 | a slow approach refused as at rest when a row falls in its band; the switch taken late |

Two bugs found while writing these were filed: #1989 (a slowly crossed state
switch is taken about 7e-13 of its species past the threshold, at any rtol)
and #1991 (that slow approach refused as come to rest). Two of the 18 have no
case:
* #1496 no longer reproduces (e137346d, #1495, casts the JAX translator's
  comparisons to doubles);
* #1777's residue cannot be told apart from how a narrow pulse's column is
  conditioned: a corner-free Gaussian of the same width comes out 5 to 10 times
  further off.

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
convergence rows off. At rtol 1e-12 their passing points reach 2.15e3 times their
tolerance over 263 runs (below), and 2.33e3 on another set of draws, and the
corner-free Gaussian on the clock, which has no switch, 2.13e3; k is 2.1 times
the worst, and the marks judged by it lie 1.5 times above it at their lowest
(once in 263 runs) and 2.2 times otherwise.
The two clock-carried sawtooths take k = 1e4: #1998 puts their rows on the jump
at a fixed 3.0e3 to 7.2e3, and the highest passing point, past the jump at
k_clock = 8, varies from 6.2e3 to 7.8e3. `step_state` takes the window peak, and
an `Offset` hair of 1e-4 of t*: a state switch's crossing is located only to the
run's own accuracy. `min_state` and `abs_state` turn their convergence rows off.
Each says why in its `Judge.why`.

**What the sweep found.** Every point that fails on every run is marked. Every
point of these cases was run 263 times, at the committed atol and at
`atol_ratio*(1 + d)` for 262 values of d up to 2.5e-11 in size, each of which
moves the step sequence by an ulp or so (`_cases/_flips.py` lists them). The 64
points whose outcome changed were left out with their counts, and so were four
that passed every run but came within 2 times of the allowance on one. #2037
ran them 545 times and the table holds 88 now ("Judging a change by
distributions"); the counts below are #1914's. Most are
#1799's short row, which shows on some step sequences only. That list is what
those runs found, not a bound. A point outside it can still change outcome on
another step sequence, at about 1 run in 250 or rarer for these kinds, so after a
change that moves the step sequence a single new row of these kinds in the
nightly's diff is that and not a regression.

* **#1995**: a sensitivity run makes no progress at a time switch's stop once
  the rate jumps by 30 there at rtol 1e-12 (`step_time`), and sooner on narrow
  pulses: 0.003 wide from rtol 1e-10 (`pulse_time`, `sawtooth_time`).
* **#1996**: a plain run of a narrow jump pulse on a counter clock fails at rtol
  1e-11 and 1e-12 just past its leading edge (`pulse_clock`, `sawtooth_clock`,
  `sawtooth_coupled`), where the same pulse on `time()` is right.
* **#1997**: the w column of a narrow rectangle on a counter clock ends 1.1e-3
  off where it is 0, the same from rtol 1e-8 to 1e-12 (`pulse_clock`).
* **#1998**: a sensitivity run moves the whole state along the flow at each
  crossing a counter clock carries, and keeps the time. A row on the crossing
  holds the moved state (`triangle_clock`'s rows on its crossings at 7.7e3 to
  2.5e5 times their tolerance, 1.2e4 to 6.2e4 with the counter at 0.05: #1777's
  lead; `step_clock`'s row on a step to 30), and past a jump the species stay off
  (`sawtooth_clock`).
* **#1799**: a sensitivity run records a row on a stop up to 1e-12 from the time
  asked, short or, at the triangle's foot on `time()`, an ulp late
  (`triangle_time`, both Gaussians, `step_state`, `sawtooth_coupled`).
* **#1999 (new)**: on some step sequences `abs_state`'s kd column at its corner
  comes back about 1e-7 of itself off at rtol 1e-10, up to 2.9e3 times its
  tolerance (2e-9 to 2e-7 of itself at rtol 1e-10 and 1e-12 over #2037's 545
  runs). Those points are left out, and its convergence rows are off.
* **#2000 (new)**: on one run of 263 (and two more of #2037's 545),
  `pulse_clock`'s w column loses its jump at the trailing edge, -1010.9 for 0
  from there to t = 30; it may be #1984's kind. That point is left out.

`min_state` fails nowhere.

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

**The judges.** The state cases take the window peak, as `step_state` does. The
convergence rows are off in all but `coincident_sum` and `coincident_and`. At
rtol 1e-12 a healthy run's own global error is tens of times rtol in these
models (`event_state_reset`'s X(5) is 1.3e-10 off before any event fires), so
their rows sat on the rule's threshold and changed outcome from run to run.
`event_clock_reset` takes the window peak too: its pulse is 0.05 wide. k is the
default everywhere: outside the marks and the flips, no point exceeds 404 times
its tolerance on any of those 480 runs, and no mark falls under 2.7e3. A
review's further draws found more points within 2 times of the allowance, which
are left out too.
Each case says why in its `Judge.why`.

**What the sweep found.** Every point, exclusions included, was run 480 times:
at the committed atol and at `atol_ratio*(1 + d)` for 239 values of d on a grid
and 240 at random, |d| up to 2.5e-11. The 161 marks fail on all 480, and every
other point passes on all 480, apart from the 74 left out in `_cases/_flips.py`
with their counts. 45 of those are #1799's short row, 10 #2005's misplaced
crossing and 8 #1997's residue; 11 passed every run but came within 2 times of
the allowance on one, 6 of them only on a review's draws. As for #1914, that
list is what the runs found, not a bound: the random set found 13 points the
grid had not, and a review's 540 more draws 10 more. Across a whole sweep of
these cases, between 1 run in 25 and 1 in 440 shows one such point.

* **#2003 (new, silent wrong)**: two rate-law switches on `time()` a double
  apart. In a sensitivity run, the row on one instant carries the other's
  column jump (`coincident_sum`: dX/dc2 = 0.2463 for 0 at t = 25). That reads
  the two instants as two, as #1627 does; if the contract (#1916) makes
  instants an ulp apart one, the row is right and the marks come out.
* **#2004 (new)**: an event a double after a row or a stop is refused with
  #950's refusal, though the columns it refuses have values (`switch_event`).
* **#2005 (new, silent wrong)**: on some step sequences a run locates a
  crossing on the state off in time, about 1e-8 at rtol 1e-12 and up to 1.7e-7
  in a sensitivity run at rtol 1e-10, and the species near it come back off: a counter's pulse loses that much of its exposure, more
  often after an event resets the counter (`event_clock_reset`), and two
  thresholds' species come back 6e-9 off (`coincident_state`). Those points are
  left out as flips, with their counts.
* **#1646**: with a row on each of two instants a double apart, the sensitivity
  run fails with `CV_TOO_CLOSE` (`coincident_sum`, `switch_event`).
* **#1799**: rows an ulp off the time asked, on a stop or on a crossing the
  clock carries (`coincident_and`, `coincident_sum`, `event_clock_reset`).
* **#1997**: past the clock pulse, dX/dw keeps a residue of 1.3e-7 to 2.2e-7
  where it is 0 at rtol 1e-12, in the Antimony spelling as in the `.net` one
  (`event_clock_reset`).

The ties behave as the contract would want: every tie that owes a refusal gets
one, by name, and so does `coincident_and`'s, which may be refused. The additive pair, the rate columns at every tie, and an event
that moves the state across a surface come back right on every run.
`event_state_reset` and `event_cross_switch` fail nowhere, and
`coincident_state` only on its flips.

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

**The judges.** Each case says why, with its numbers, in `Judge.why`.
- `coupling_triangle` and `coupling_gauss` take `PULSE_JUDGE`, as #1914's pulses.
- `coupling_sawtooth` takes `sawtooth_coupled`'s judge, k = 1e4: #1998 puts its
  rows on the jump 3.7e3 times their tolerance at rtol 1e-12, at every share.
- `coupling_window` takes `PULSE_JUDGE`'s rules at k = 3e3, between its passing
  points (1.05e3 at most) and #1997's residue past the 0.1-wide pulse (5.89e3 at
  least).
- `coupling_step` takes the default k with its convergence rows off, since #1985
  makes the k_clock column grow 2 to 200 times from rtol 1e-10 to 1e-12.
- The residuals take the window peak with their convergence rows off: at rtol
  1e-12 those rows sat on the rule's threshold.

**What the sweep found.** Every point, exclusions included, was run 480 times,
as part 1's were. 495 marks fail on all 480. Every other point passes on all 480,
apart from 370 left out in `_cases/_flips.py` with their counts. Of those, 208
are #1799's short row and 122 #1779's weak coupling, 24 of them failing every
run, as a stall on some and a time-out on others. The others are #1998's moved
state, #1985's column, #1996's plain run, and points whose runs came within 1.5
times of the allowance, or 2 times from a low median. A point that fails on
every run for two reasons, its row moved on some (#1799) and another bug on the
rest, is marked against the other bug wherever that showed on any run. As for
part 1, the list is what those runs found, not a bound: a review's four rounds of
45 to 120 further draws found 17 more, 6 of them marks that passed once, and the
triangle's weak stalls at a share of -0.03, three of which passed once, are left
out as a group. Across a whole sweep of these cases, about 1 run in 10 to 1 in
20 shows one such point.

* **#2007 (new, silent wrong)**: a Gaussian on the coupled residual is stepped
  over whole at every rtol and share, Y(30) = 0 for 3.93 (`coupling_gauss`),
  where `gauss_time` and `gauss_clock` stop at its middle.
* **#2027 (new, silent wrong)**: on some step sequences a plain run of the
  0.1-wide triangle at a share of 2 comes back 1.73e-6 short past the pulse at
  rtol 1e-10, 4.4e-7 of Y (`coupling_triangle`, left out as a flip: it failed on
  1 of a review's 45 draws).
* **#2008 (new)**: a state switch on a sum of five species: a column's jump at
  the crossing stops converging. dX/dkd5 stays 4e-8 to 1.6e-7 of itself off from
  rtol 1e-8 to 1e-12 (`residual_sum`), 3.6e-10 at most in absolute terms at 1e-12,
  where a two-species twin crossing at about the same time is 9.7e-12 off.
* **#1779**: at shares of 0.03 or less the runs stall, time out or return wrong
  columns, plain runs as well as sensitivity runs, on every pulse and the step;
  at shares of -0.01 and -0.03 the step's dX/dc and dX/dk_clock come back at
  twice their value from rtol 1e-6 to 1e-10, and its runs time out at 1e-12.
* **#1996**: at rtol 1e-12 the plain runs of the 0.003-wide window and sawtooth
  fail with `CV_ERR_FAILURE` just past the leading edge, on 4 rows (and 31 for
  the window): at 8 of the 10 shares for the window, and 7 for the sawtooth,
  whose eighth (a share of 2) fails on all but 11 of 480 runs and is left out.
  The 0.1-wide rows pass, outside #1779's shares.
* **#1997**: past the window, dX/dw keeps a residue of about 1e-4 (0.003 wide)
  and 2.2e-7 (0.1 wide) where it is 0, over the allowance at rtol 1e-12.
* **#1998**: at rtol 1e-12 the triangle's apex and edge rows read a state moved
  along the flow, 5e3 to 5e4 times their tolerance, more as the share grows; the
  step's rows at k1 = 30 read it at 3.5e3.
* **#1985**: the step's k_clock column stops converging at rtol 1e-12 as the
  share falls, to 2.4e3 times its tolerance at 0.01.
* **#1799**: rows on the trailing edge and on the state crossings come back short.

The residuals behave: their crossings on several species are located and their
columns' jumps applied on every run, at every scale w puts between the species,
apart from #2008's sum and the short rows. `residual_diff` fails nowhere.
Shares of 0.1 and more are right on every pulse and the step, outside the
kinds above.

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
`slide_pair_joint` owes its refusals), and bngsim refuses every one today. A stretch parked on a surface may be refused where its exit
lies inside the run (#1279's rule), and must be answered where it outlasts it.
A state at rest within the run's tolerance of a step may be refused as come to
rest (#1548), and must not take the far branch.

**The judges and budgets.** The single slides take the window peak: their
entry and exit are crossings on the state, located only to the run's own
accuracy. The pairs and the parked states take the default. The four cases
none of whose plain runs slides today (`slide_species_sbml`, `slide_curved` and
the two pairs) cut a run at 1 s and sweep two grids: their runs chatter for
millions of steps, and the other grids add only refusals. At rtol 1e-6 a few of
those runs reach a right answer in 3 to 5 s on an M4 Max; the rest take longer
or never finish. The other cases keep 20 s, since a run whose analytical-Jacobian
attempt fails first takes 3 to 6 s (#2026), and a species slide that chatters on
some step sequences up to 1.8 s (#2030). Otherwise a slide bngsim takes runs in
under 0.01 s.

**What the sweep found.** Every point, exclusions included, was run 480 times,
as parts 1 and 2's were. The 132 marks fail on all 480. Every other point passes
on all 480, apart from 56 left out in `_cases/_flips.py` with their counts. Most
are bugs that show on some step sequences only, below; `slide_time`'s plain runs
at rtol 1e-12 are left out as a class, since a review's 2,000 draws failed even
the six that passed all 480 here (#2022); 8 are the curved slide's
plain runs at rtol 1e-12, which fail every run but as a time-out on some and
`CV_CONV_FAILURE` on others; 3 passed every run but carried their group's
convergence row across the rule. The convergence rows were judged over the
points the sweep keeps.

* **#2020 (new, silent wrong)**: #1279's model, a plain run: Y, made while B sits
  on B == 0, comes back short, 0.0145 at rtol 1e-8 on 4 rows, as if B left 0
  before A reached q (`parked_event_onto`). On some rows and tolerances it is a
  coin flip.
* **#2021 (new)**: a slide along a curved surface chatters instead of sliding:
  17 million steps at rtol 1e-6, a time-out from 1e-8 (`slide_curved`).
* **#2022 (new)**: a slide along a line in time gives out with `CV_CONV_FAILURE`
  at rtol 1e-12 on some step sequences, where the same slide on a species line
  runs in 50 steps (`slide_time`, left out as flips). On a few of them the
  analytical Jacobian gives out, the finite-difference retry runs to the end,
  and X comes off the slide's end up to 1.4e-7 low and keeps it, with no error
  (#2002's records: 2 to 4 of 480 runs of `slide_time[c=-0.1,k=0.04]`'s plain
  points at rtol 1e-12).
* **#2023 (new)**: an SBML threshold over state never slides in a plain run:
  #1331's species slide in Antimony chatters, where `.net` slides in 40 steps
  (`slide_species_sbml`).
* **#2024**: a plain run's failure message says it integrates forward
  sensitivities once an earlier run of the same `Model` asked for them, as
  #1996 noted; #2024 gives the cause. The outcome is a failure either way.
* **#2025 (new, silent wrong)**: a slide whose lower flow runs out comes off its
  surface about 1e-8 high at rtol 1e-12 on some step sequences, and keeps it
  (`slide_exit`, left out as flips).
* **#2026 (new)**: a slide that ends inside the run spends 3 to 6 s and fails
  under the analytical Jacobian on some step sequences, where differences take
  160 steps (`slide_species`); the default retry recovers it on most, and gives
  out too on some (left out as a flip).
* **#2030 (new)**: a slide along a species line that outlasts the run chatters
  for 1.6 million steps at rtol 1e-12 on some step sequences, where the others
  take 50, and comes back right (`slide_species`; inside the case's budget).
* **#2028 (new)**: a sensitivity run of a slide gives out with `CV_CONV_FAILURE`
  on some step sequences instead of refusing its columns by name (`slide_exit`,
  left out as flips).
* **#1634**: two slides that act on each other chatter (`slide_pair`,
  `slide_pair_joint`).

What behaves: a single slide on a line of species or of time, entered, held and
left, comes back right on every run outside the kinds above, and a sensitivity
run of a slide refuses its columns by name on all but a few step sequences
(#2028). The parked states on
their surfaces, at rest beside one and set onto one by an event, are right, or
refused as #1279's and #1548's rules permit, outside #2020's short Y.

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
root's last bits, as their square root, and not by rtol. On main, as the suite
judges them, the guard's columns reach 2.1e3 (t* = 10) and 2.8e3 (t* = 25) times
their tolerance at rtol 1e-10 and 9.5e4 to 3.2e5 at 1e-12, while the row whose X
never reaches 0 passes; the clamp's and the abs's columns are refused
(`sens.unsupported`). The X^1.5 drains are no more finite past the
surface, and their slope there is finite.

**The judges and budgets.** `graze_close` takes k = 5e3: near a graze each
crossing is located only to the run's error in X over |X'|, about 312 rtol here,
which Y and every column read twice, so its error is the problem's own
conditioning. Over the 480 draws its worst is 2,450 times its tolerance (a plain
run at rtol 1e-12), 2.04 times under k. `clamp_pow` and `abs_pow` cut a run at
2 s: their columns run on CVODES's difference quotient, which at rtol 1e-12
takes 59 to 101 million steps (40 to 70 s) with kd's and x0's columns (#2081, which measured
19 to 44 million with kd's alone); the slowest run of theirs that passes took
0.093 s.

**What the sweep found.** Every point was run 480 times, on `runs1915`, as
#1915's were (main at 97485c0a, macOS arm64; records at suite 23e82565, and
`many_crossings` again at 28fbb8ab once k's column joined it, after which only
marks, texts and the table changed, none of which a draw reads). The 279 marks fail on
all 480. Every other point passes on all 480, apart from 56 left out in
`_cases/_flips.py` (`FLIPS_2046`): 27 of `log_surface`'s column points, which
fail every run but as `run.failed` on some and with a solver code on the others
(all 9,265 of `log_surface`'s `run.failed` notes in the record are CVODES
returning an output time from a step that does not span it). Both are `SimulationError`s, but the
table holds a point that fails as two (outcome, subclass) types as a type flip,
as it does #1915's;
#1799's short row on a stop, on the drains' aligned and offset grids at rtol
1e-10 (the clamp's and abs's) and 1e-12 (the guard's); six of the clamp's and
abs's column points at rtol 1e-10 that came within 2 times of their allowance;
one where X's own column came back past it on one run on the difference quotient
(and a second beside #1799's short rows, counted with them); and five
carriers, `guard_pow`'s rtol 1e-12 columns on the row whose X never reaches 0,
left out so their convergence rows hold (13 to 19 times their tolerance at the
median, past their convergence row's allowance of 33.8 at rtol 1e-12 on 14 to
98 of a point's runs, each failing that row), and a sixth, `many_crossings`'
k column at rtol 1e-12 on offset31, at 30.1 times its tolerance a hair over
the rule's floor of 30. The sweep adds 1,185 rows.

* **#2079 (new)**: a state that touches its threshold and leaves it is
  refused as come to rest on the surface whenever a row falls at or near the
  touch, plain runs included (`graze_exact`'s column runs on a grid with a row
  at T, or at T = 25 ± 2.5e-3 on offset31, where the T = 12.5 row's ±1.25e-3
  returns; marked against #2055, which owes their refusal).
* **#2080 (new)**: a switch on a counter clock's state is read both as a state
  switch and as a clock condition, and every column that moves its crossings
  is refused as a tie with itself (`many_crossings`, all 60 of kx's, w's and
  c's column points). k's column, which moves no crossing and #2080 leaves,
  passes on every uniform and offset grid; with a row on each crossing
  (aligned2, aligned31) it comes back with those rows moved off their times,
  about 95% of them late, by a median of 12 to 14 ulps (up to about 4,800 ulps,
  and up to 9.9e-13 in time), on all 480 runs (marked against #1799, which as filed describes
  short rows only; 24 points).
* **#2081 (new)**: a sensitivity run on CVODES's difference quotient cannot meet
  rtol 1e-12: on every row of `clamp_pow` and `abs_pow`, the row whose X stays
  above 0 among them, the column runs take 59 to 101 million steps (40 to 70 s,
  cut at 2 s); with kd's column alone, #2081 measured 19 to 44 million and
  Y off by 1.1e4 times its tolerance on the smooth row and 3.1e4 and 6.0e4 with
  X crossing 0.
* **#2082 (new)**: a column is refused because a parameter not asked for sits
  in a time condition (`zeno_time`'s k column).
* **#2055 and #2057** (phase 3, owed refusals the engine does not give yet):
  `graze_exact`'s columns are returned, or refused as come to rest; `zeno_time`
  is refused as `run.failed` in plain runs and its k column as unsupported
  (#2082), where D6 owes `solver.chattering`; and
  `log_surface`'s plain runs return a value where D8 owes
  `solver.branch_not_finite` (#2051 puts that refusal in the emitted code; the
  marks name #2055, whose engine first runs it, where #2055 says these cases
  pass). That value is right, to 72 to 84 times its
  tolerance at rtol 1e-6 and 859 to 927 at 1e-12:
  today's live comparison flips the branch inside the step that crosses, which
  G1 forbids.

What behaves: two crossings near a graze, and a peak just missed, at every
tolerance; 300 crossings of one switch in plain runs, which no guard takes for
Zeno behaviour; and every drain whose branch is not finite past its surface,
the corpus's `sqrt(abs(x))` among them, in plain runs and, at q = 3/2, with
the guard's columns.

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

**The budget.** `surface_event` cuts a run at 2 s: its slide row's plain runs
chatter on main (#2023: an SBML threshold over the state never slides) and
would hold a worker for minutes, where every other run of the case takes under
0.1 s.

**What the sweep found.** Every point was run 480 times, on `runs1915`, as
#1915's were, on main 97485c0a's core (macOS arm64), in three records of the
same build: five cases at suite 5f64eed5; the three tie cases at 115f0925, once
their reference read a tie's time switch on its right-hand side; and
`surface_start`, `surface_event` and `quasi_time` at add1955a, after review
round 1 changed their rows, columns and reference (the slide's weight 1/4, te's
column apart, the slide's refusal named by its text, the scan's margin). The
588 marks fail on all 480. Every other point passes on all 480, apart from 79
entries in `_cases/_flips.py` (`FLIPS_2046_2`): 72 that changed outcome, and 7
carriers left out so their groups' convergence rows hold. The sweep adds 2,128
rows (15,040 in all).

* **#2091 (new)**: `periodic_clock`'s windows on a counter clock, sin(w·T) >
  thr, are lost whole in plain runs, with no warning, where the same window on
  `time()` is right: the narrow ones (0.0142 wide every 0.314) at every rtol,
  X(10) 0.14 to 0.27 for 0.284 to 0.285, and the wide ones (thr = 0.5, a third of the
  period) at rtol 1e-6 and 1e-10. A lost window adds nothing from its opening
  edge to its closing edge, with a row asked for on each edge (aligned2) or on
  neither (66 marks; 16 entries, on which some step sequences get every window).
  On aligned2 the column runs come back with those rows short as well (#1799, 32
  marks).
* **#2098 (new)**: a state switch's column jump takes dt*/dθ from finite
  differences, so over the 64 crossings of `periodic_clock[thr=0.5]` its thr
  column stops converging near 3e-9 of itself at rtol 1e-12, 2.76e3 times its
  tolerance, where X is right (2 marks).
* **#2092 (new)**: at `joint_pair`'s tie, p's and q's columns, which move
  neither crossing, are refused on some step sequences at rtol 1e-8 and on many
  at 1e-10 and 1e-12: their crossing times' derivatives, both 0 to rounding, read
  as differing, or the two roots as two instants 4e-14 apart (29 entries, 5 of
  them at 1e-8; and on 8 of c1's and c2's points some runs refuse those the
  second way, as during the run).
* **#2093 (new)**: at `state_event_tie`'s and `state_time_and`'s tie, the
  refusal #945's and #946's fixes give misses on 4 of 480 step sequences at rtol
  1e-12, and the columns of one order come back with no warning (4 entries).
* **#2096 (new)**: an event assignment's columns come from a central difference
  of its value, so `X = xr` gives dX/dxr 4.4e-11 off at every rtol: 43.7 times
  its tolerance at 1e-12 on `surface_event`'s landing below th (3 carriers).
* **#2055** (phase 3.8, G9's rule at every surface): `surface_start`'s columns
  that move the state off the surface come back one-sided (48), as do a's and
  b's on a border of the kinds (24); `joint_pair`'s c1 and c2 columns come back
  at the tie (31; at rtol 1e-10 and 1e-12 some step sequences refuse them as
  owed, 17 entries); `quasi_time`'s c and w columns (32) and `floor_state`'s and
  `mod_state`'s columns (64) are refused as unsupported.
* **#2056** (phase 3.9, events and one instant): `surface_event`'s columns that
  move the state off the surface come back one-sided (60; at `park_o` they are
  refused as owed, read as a crossing near the event), as do a's and b's on
  a border of the kinds (36); where W's flow carries the state to O's side, te's
  column, which has a value, is refused (24); on the slide, te's, xr's and th's
  columns are refused as by parameters, not as a slide (24); `state_time_sum`'s
  thr, k and th columns are refused at its tie at rtol 1e-8 (4).
* **#2052** (phase 3.5, D11's solve before the run): `kepler_time`'s e and M
  columns are refused as unsupported (48).
* **#2082**: `kepler_time`'s and `quasi_time`'s k0 and k1 columns, which move no
  crossing, are refused because the condition's parameters sit in a time
  condition (80).
* **#2023**: `surface_event`'s slide row chatters in plain runs (12).
* **#1799**: `joint_pair`'s aligned rows come back short on some step
  sequences (6 entries, and 6 more beside #2092's refusals; 1 mark).

The carriers: `surface_event`'s landing below th, whose xr column comes back
4.4e-11 off at every rtol (#2096), 43.7 times its tolerance at rtol 1e-12 (3);
`state_event_tie`'s row a time unit before t*, whose dX/dk on the smooth decay
reads up to 70 times its tolerance at rtol 1e-12, the floor (G11) (1); the
product and sum ties' rows there, at rtol 1e-10, between 1e-8 and that floor
(2); and `floor_state[k=0.2]`'s plain run at rtol 1e-10, which steps through
floor's jumps with no root today (1).

What behaves: G9's six kinds in plain runs, at the start and after an event,
with k0's and k1's columns saying which branch held, but for the slide, whose
columns are refused by name (as D4 permits) and whose plain run after an event
chatters (#2023); two switches located together and classified together in plain runs;
the time conditions with no closed form in plain runs; #945's and #946's ties,
refused where owed and answered where not, but for the rare misses above and
`state_time_sum`'s refusal at rtol 1e-8; and
`floor` and `%` of a state in plain runs.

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
slide's rest does. A flip-table section may claim points of other sections'
cases (`Section.claims`): part 3's section holds the twins, the near ties'
rows and `ode`'s plain points of every case that sweeps columns, measured on
#1915's runs whatever their case's section's set. And each run type has a
model of its own (`_sweep.slot`), so `ode`'s plain points are the
interpreter's, as on a freshly loaded model: on one model per case they ran on
the code compiled for its columns, 6,211 of main's 6,447 plain rows that
returned.

**Findings.**

- **`ode`'s plain runs were the compiled code's.** bngsim keeps the code a
  column run compiles on the model and runs it in a later plain run on that
  model, and the suite ran every point of a case on one model, compiled first
  for its columns by `warm()`: 6,211 of main's 6,447 `ode` plain rows that
  returned ran on the compiled code, and the interpreter only where a case
  sweeps no columns. Each run type now has a model of its own, and part 3's
  section measures `ode`'s 6,707 plain points of the 77 cases that sweep plain
  runs and columns below codegen's 256 species again, on the interpreter, and
  the 22 of its own four steady cases, which shared a model with their twins.
- **The interpreter and the compiled code agree.** Of the 5,685 compiled twins,
  the 5,315 whose interpreter point was run 480 times beside them give the same
  outcomes, and the 5,081 judged on every run the same errors, but for one point
  that fails every run on both in another mix of time-outs and `CV_CONV_FAILURE`
  (`slide_curved[b=3.0]` at rtol 1e-12 on u31); the base row at rtol 1e-8 comes
  back the same bit for bit in each of the 60 twinned cases where both return;
  the 126 that time out on the interpreter fail every run on the compiled code
  too; and the interpreter's points have the 93 table entries the compiled
  code's had, and the twins the 12 that earlier reviews' own draws found. The
  other 244 twins are of older cases that sweep no columns, whose `ode` points
  ran on the interpreter all along.
- **`joint_corner`** (D16): on main the run chatters at the corner until its
  1 s runs out at p = q = -1, its c1 and c2 columns refused by parameters at
  some rtols, and at p = -2, q = -0.5 returns one of the two answers (Z on, X
  back) with no warning: 56 marks on #2055 (16 of them on the compiled twins),
  and 8 table entries that mix those failures.
- **`zeno_state`** (D6): every run of all 72 points is refused where
  `solver.chattering` is owed (#2057): as come to rest on the surface
  (`run.failed`), but at rtol 1e-12, where a's and b's columns are refused by
  parameters first (6 points).
- **`steady_slide`** and **`steady_slide_newton`** (D9): the slide's rest comes
  back right with `converged=False` by integration, and by Newton where a
  refusal is owed. `steady_switch` and `steady_clock_window` are right. The held
  engine gives all of them as owed (#2058, `--switches held`).
- **The JAX path** (D9): `diffrax_window` is right, and `diffrax_state` is
  refused by name as owed.
- **The near ties** (D15): the columns the order decides are refused at rtol
  1e-6 on both sides, as permitted, and come back the true order's from 1e-8;
  `state_time_sum`'s, which the order does not decide, are refused at rtol 1e-6
  a millionth before t* (4 marks on #2056).
- **Many switches** (gap 12): every point is right, but a copy's error grows
  with the crossings before its own: at N = 300 and rtol 1e-8, Y of the last
  tenth of the copies at a median of 369 times its tolerance, the first tenth's
  at 6; at rtol 1e-6 it grows least, so the spread row's convergence rows lean
  on carriers, and a copy's k column goes past the judge's 1,000 on 3 or 4 of 480
  runs at rtol 1e-10 and 1e-12 (#2059 reads it). A plain run at rtol 1e-8
  takes 0.008 s at N = 30 on the interpreter, and 0.45 s at N = 300 and 91 s
  at N = 3,000 on the compiled code `ode` takes past 256 species, spread
  (0.002, 0.22 and 26 s at once), medians of 480 runs twelve at a time.
- **Fewer runs where they buy nothing.** A point that timed out on its first
  run on the interpreter was run 24 times, not 480 (`SHORT`), each run waiting
  out its time limit; each failed every run. `many_switches_3000`, a run time
  more than a flip, should not be drawn 480 times again.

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
| `band_window` | the band in a `.net` rate law, which today's engine roots as a state switch's signed residual; rows of another amplitude and phase (X0 = 2.5, V0 = 2.6: 9 windows, 0.038 wide) and of a band 0.2 wide | values: Y is k times the time X spends in the band |
| `band_window_sbml` | the same band as an SBML piecewise, which today's engine roots as a boolean condition (GH #72) | values |
| `band_window_event` | an SBML event the band triggers, which adds 1 to N as each window opens | values: N = 10, and X's and V's columns in w, X0 and V0 |

**Findings.**

- **Today's engine loses whole windows, with no warning** (#2055). At rtol 1e-6
  and 1e-8 CVODES's steps here often outrun a window, which opens and closes
  inside one step: `band_window` loses 7 of the 10 windows at rtol 1e-6 and 6
  at 1e-8, its SBML piecewise keeps only 0 to 3 of the 10, and its event fires
  5 times of 10 at rtol 1e-6 (#2056). Today's look and window screen read a
  step only where it takes a large enough share of what is left to the next
  stop, and read only a state switch's signed residual, never a boolean
  condition or an event's trigger. 54 marks, the twins' included: 30 on #2055
  and 3 on #1799 in `band_window`, 12 on #2055 in `band_window_sbml`, and 8 on
  #2056 and 1 on #1799 in `band_window_event`.
- **At rtol 1e-10 the loss is a flip.** `band_window`'s plain points on u4 and
  u31 come back two windows short on about two thirds of 480 draws, and pass on
  the rest (`pair`, 4 entries).
- **The compiled twins agree.** Each of the 60 passes on as many of the 480
  draws as its interpreter point.
- **Today's screen run on every step finds every window.** On a build of main
  that runs it so, `band_window` keeps all 10 windows at every rtol, within 517
  times its tolerance, as D14 owes.
- **The rest are other issues' failures.** At rtol 1e-12, on 1 to 5 of 480
  draws, a crossing is located off in time by about 1e-8 (#2005's kind,
  `located`, 7 entries). A sensitivity run in w, X0 and V0 on aligned2 records
  the row on a stop up to 1e-12 from the time asked: on every draw at rtol
  1e-12 (#1799's 4 marks), and on 4 of 480 at rtol 1e-10 (a `short` entry).
  Two points, and one's twin, that came within 2 times of their judge from
  lower medians are left out as near misses (3 entries). The judges are 5e3,
  G11's floor judge: Y is read off 20 crossing times, each located only to the
  run's error in X over |X'|, so Y's error runs to some 130 times its tolerance
  for each rtol of X's own.
- **The FD-Jacobian retry is not a failure.** Ten of the draws' runs met
  CVODE's `CV_ERR_FAILURE` at a band edge with no root yet, retried with the
  difference-quotient Jacobian (GH #176), and passed, as designed.
