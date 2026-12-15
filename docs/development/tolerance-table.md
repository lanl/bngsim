---
summary: "For contributors: every named constant and BNGSIM_ environment variable in the ODE integrator, what each guards, where it came from, and the test that pins it (#1917)."
---

# The integrator's tolerance table

This page lists every named constant in `src/cvode_simulator.cpp` and every
`BNGSIM_` environment variable the file reads (#1917, phase 1.2 of
[#1781](https://github.com/lanl/bngsim/issues/1781)). It sits beside
[the integrator's contract](integrator-contract.md). The contract says what the
integrator owes at a switch crossing. This page says which numbers today's
engine uses to keep it, how each was set, and what holds it in place, so that
phase 3's engine knows which ones it must make unnecessary and which it keeps.

It describes the code; it changes none of it. No constant changes value.

**Made from** main at 1627a15c (2026-11-29). At that commit the file has 107
declarations of the form `constexpr … k…` (72 of them doubles, under 101
distinct names: `kMaxNamed` is declared five times, `kPoint` and `kGolden`
twice), and reads 19 `BNGSIM_` environment variables with `std::getenv`. The
same count gives #1917's 104 at 5e777148 and 101 at e0a362ba. The three added
since are `kFarStartScales` and `kFarStartFloor` (PR #1978), and
`kRhsCallsPerBudgetRead` (PR #1945). #1981 adds `kInBandScales`. #1339 adds eight: the pole watch's seven `kPole…` and a sixth `kMaxNamed`, for its refusal. Three more named constants have no `k`
prefix (`CHATTER_LIMIT`, `REARM_TOL_FACTOR`, `CASCADE_LIMIT`); they are listed
too, apart from the count. "Keeping it current", at the end, has the commands.
The "pinned by" cells say what moving each constant showed (#2072), on main at
49c19797 and, for the tests added since, at 14cb4a8a; "Run, not only read",
below, says how.

## What the table shows

- **Most constants are pinned, but half of those only by a far move.**
  Moving each constant and running the tests that read it (#2072) pins 91 of
  the 107: a value tried fails a test that passes at the shipped value, both
  ways for 45 of them. 44 fail within a factor of 10 of the shipped value: 40
  numbers, and the four lists (`kLooksInsideAt`, `kStateSwitchLandingSteps` and
  both `kPoint`), which fail when one place or the order changes. The other 47
  fail only further out, as a code or a cap fails at 0, so a change inside that
  range goes unseen. 16 are reached only: tests read them, and every one passes
  at every value tried. No constant goes unread.
  `scripts/tolerance_moves/cells.py --summary` gives these counts.
- **More than a third have no reason written down.** 33 are derived, 13
  measured, 20 set to make one case pass, and 41 have no reason stated in the
  code, the commits or the issues. Eight rows have neither a reason nor a pin:
  `kHeldProbeDoublings`, `kComovingStateSwitchRelTol`,
  `kStateSwitchResolveHalvings`, `kStateSwitchResolveRefinements`,
  `kSlidesApart`, and three of #908's hold (`kStateSwitchHoldAfter`,
  `kStateSwitchHoldStepGap`, `kStateSwitchHoldMaxSpecies`).
- **More than half go with the switch handling phase 3 replaces.** 62 belong
  to a mechanism the contract retires, such as the restart past the surface, the
  stall carry, the zero hold, the landing ladder, the numerical judgment of
  jump against bend, the restart test, the holds, the held slides and the look
  inside a step. 16 come back as a number of the same kind that the new engine
  needs; the next section lists those the contract asks for. 29 stay. 18 of them
  are not about switches: the far start, the clamp's codes, message caps, the
  wall-clock budget, the sensitivity error floor and an event assignment's
  derivative. The other 11 stay only while what they serve does: the window
  screen's golden ratio (D14 keeps a screen), #1025's four record caps and
  `kReadsTime`, and the five constants of the comoving frames, which the
  contract does not say phase 3 keeps. Of the 45 that phase 3 keeps, as they
  are or re-derived, all are pinned but `kSensUnresolvableRelease` and
  `kComovingStateSwitchRelTol`, which are reached only (#2168).
- **Of the 19 variables,** 6 should become typed solver options (3 public, 3
  internal for tests), 10 should go, and 3 stay as log settings. Only
  `BNGSIM_STATE_SWITCH_HOLD` belongs to the switch handling phase 3 replaces.

Found along the way, and left for the maintainer to decide:

- **#908's hold does begin, in 8 tests.** Reading had found no test that begins
  it, since #1623 takes a slide at its first declined crossing. A run that
  counts them, at 49c19797, finds the hold begun 1,461 times in 8 tests: 644
  and 810 times in the two cases of
  `test_net_state_switch_stepping.py::test_a_residual_on_an_unstable_surface_steps_on`,
  twice in `::test_a_residual_parked_at_zero_is_not_a_second_root`, once in
  each of the four cases of
  `test_state_switch_rest_refusal.py::test_a_continuous_switch_resting_on_its_surface_runs`,
  and once in one `test_discontinuity_slice.py` point
  (`slide_pair[dn2=1.5,up2=2.0]`, at rtol 1e-12). The hold's five constants
  are read; their rows say what moving them did.
- **The tread search nearly always uses all 16 of its tries.** A side of a
  switch that reads the same a little further out is followed out, four times
  further each try, to see whether it is one tread of a staircase. The search
  runs in 425 tests and uses every try in 413 of them, 17,921 of its 17,955
  times: a side that stays constant that far out. It finds a tread in 20 tests:
  slice points, three cases of
  `test_state_switch_jump_under_a_fast_threshold.py` (two ramps, a jump beside a
  staircase, two jumps a few ulps apart) and two of
  `test_state_switch_on_a_clock_instant.py` (a fixed gate, a threshold that is a
  condition).
- **A run is asked whether it slides mostly because it crawls.** Every
  `kHeldSlideCheckSteps` steps, a run that failed a quarter of its Newton
  iterations (`kHeldSlideFailShare`) or moved the time by less than
  `kHeldSlideCrawl` of what was left is asked whether its state slides along a
  surface. The check runs in 1,110 tests. The time fires it in 374 and the
  failures in 64: both in 28, the time alone in 346, the failures alone in 36.
- **Four readings did not hold.** The rows of `kComovingStateSwitchRelTol`,
  `kStateSwitchResolveHalvings`, `kStateSwitchResolveRefineShare` and
  `kStateSwitchResolveRefinements` named a test that pins them; every test that
  reads them passes at every value tried, so they join `NOT_YET_PINNED`, and so
  does `kSlidesApart`, which reading had found deciding nothing: the one test
  that fails when it moves is a slice point marked to fail. Some
  margins read from a test's numbers moved too: `kStateSwitchSmoothShare`'s row
  had a test fail at 0.5, and every test passes up to 1. Reading had found 57
  constants pinned, 33 reached only and 17 deciding nothing in any test.
- **Moving a constant mends 17 points of the slice marked to fail.** They are
  #1779's stalls and wrong columns (4 points), #1799's rows recorded up to 1e-12
  from their time (3), #2091's lost windows (3), #1991's slow approach refused
  as at rest (2), #1998's moved clock-carried state (2), #1618's touch event on
  a moving instant (2) and #2056's tie (1). Some pass at many values of one
  constant: `kStateSwitchNudgeStart` mends one or more of six of them at 11 of
  its 12 values, while it fails other tests at each. Two moves fail nothing
  else that reads their constant. With `kScreenSpan` at 0, so that every step is
  screened, as D14 asks, three of #2091's points pass at 49c19797, and so do the
  other 2,345 tests that read it; its cost was not measured.
  `kSensFloorTauFraction` at 1 mends one of #1799's points the same way. A cell
  names such a move after its pin: it is no pin, since the test did not pass at
  the shipped value.
- **`kAssignedDifferenceStep` did not set the step it names; since #2073 it
  does.** The three difference steps of an event's assigned value, in a species
  it reads, a parameter and the time, were written `1e-6`, and the constant was
  read only by the rounding cap worked out from them, so the two could drift
  apart. They read it now. The value did not change: with the build's flags,
  `cvode_simulator.cpp` compiles to the same object file as before, byte for
  byte (Apple clang, x86-64). Moving it, which #2073 did to measure its pin,
  fails tests both ways within a factor of two.
- **A window inside one step is D14's.** A state switch's residual can open
  and close a window within one step, on the same side at both ends, where
  CVODES's root finder never sees it. Today's look inside a step and its window
  screen catch some (`kSpansAStretch`, `kScreenSpan`, `kEven` and their
  neighbors), but only on a step that takes a large enough share of what is
  left, and on a state switch's signed residual only. Since #2071, D14 owes a
  screen of every step, on every root: the look and `kScreenSpan` go, and the
  readings' spacing is a number the contract leaves to this table.
- **Two constants have copies in Python:** `kSwitchInstantUlps` and
  `_switch_sensitivity._INSTANT_ULPS`, and `kPlainInstantFloor` and
  `_PLAIN_INSTANT_FLOOR`. No test checks that a pair agrees, and #2072's runs
  moved each pair together, so what a change to one alone does is not known.
- **`kSensFloorTauFraction`'s measurement is not in the repository.** Its
  comment points to a table in `dev/issue177`, which is in neither the tree nor
  #177's thread.
- **`kEventRootSlack` covers CVODES's root tolerance** only while the step is at
  most 1.56 times `max(abs(t), 1)`; its comment does not say so.

## The numbers the contract leaves to this table

The contract leaves four numbers to this table: when `ġ` is zero to within its
rounding, D6's guard against chattering and Zeno behavior, when two state
crossings are one instant, and where D14's screen reads inside a step. Two more
follow from it. The first has its value since #2049: `kTermEps`, under "The new
engine's constants" below. The others have none yet; each needs one, with its
derivation and its test, before phase 3 relies on it. Today's nearest constants
are where to start, not the answer.

It also leaves this table's tests one question: where the columns after a
crossing at the edge of a slide have a value, which the run may refuse until
then. No test checks that today, and it stays open.

| the number | where the contract asks for it | today's nearest |
|---|---|---|
| when `ġ⁻` or `ġ⁺` is zero to within its rounding: a grazing crossing, the edge of a slide, a flow that holds a state on its surface (set: `kTermEps`, #2049) | the crossing record; G5, G8, G9 | `kTransversalityRelFloor` (1e-8 of the terms, for events and the stall carry), `kStateSwitchSlideRelTol` (1e-6, for slides), the reach of the δt ladder (`kStateSwitchNudgeGrowth`, `kStateSwitchNudgeTries`), and `kStartHoldUlps` for a trigger on its threshold at the start |
| K and the floor: when one switch's crossings accumulate | G10, D6 | no count of a rate-law switch's crossings; the nearest is the hold's `kStateSwitchHoldAfter` (4 declined crossings in a row). For events, `CHATTER_LIMIT` (50) and `CASCADE_LIMIT` (100,000 batches within CVODES's root tolerance), which D6 keeps |
| when two state crossings are one instant | G7, D2 ("within the root finder's tolerance") | CVODES's own bracket, 100 unit roundoffs of `abs(t) + abs(h)`; `kEventRootSlack` (256 ulps of the time, which misses the step's share); `kStateSwitchTauAgreeTol` (1e-4) for whether they share one τ |
| where D14's screen reads inside a step: how many places, how they are spaced, and the bar a reading must clear to count as on the other side. A window narrower than the spacing, or shallower than the bar, is conceded | G3, D14 | today's window screen: `kEven`'s 15 even places, then `kGolden`'s 24 golden-section steps about the deepest reading, against `kStateSwitchResolveMargin`'s bar (`kExactSpeciesUlps` for a species BDF integrates exactly). The look's `kLooksInsideAt` read three places. DifferentialEquations.jl's `ContinuousCallback` reads 10 (`interp_points`). `band_window`'s windows are 0.03 wide among steps of about 0.05 at rtol 1e-6, and today's screen, run on every step, finds all 10 at every rtol (#2071) |
| when two crossings are too close for their order to be known: D15's band, inside which the columns the order decides may be refused by name, and a column returned must be the true order's | G3 (a state crossing is known only to the run's own accuracy), G7, D15 | #1025's window and check against a tighter run: `kOrderWindowTolerances`, `kOrderTighten`, `kOrderConfirmMargin`. The suite permits the refusal within 1e-4 of the instant, relatively, at every rtol (`TIE_BAND`, #2046) |
| the band of #1548's rest test, which G9 keeps | G9 | `kStateSwitchResolveMargin`'s 4·√N bands, and `kExactSpeciesUlps` for a species BDF integrates exactly |

## How to read a row

- **Value and scale**: the literal, and what it is a multiple of: ulps of the
  time or of a residual, ε·max(abs(t), 1), a band of the run's tolerance, a share
  of a step or of what is left of a stretch, a count.
- **What it guards**: the decision it sets, and what went wrong without it.
- **How it was set**: **derived** (an argument gives the value, or the limits it
  must sit between: a rounding bound, CVODES's own constant, a mathematical
  constant), **measured** (a sweep or measured runs, whose numbers are given),
  **set by a case** (chosen to make one case pass, with no argument beyond it)
  or **none stated** (no reason in the code, the commits or the issues).
- **First needed by**: the issue or PR that added it, and the case it was added
  for. "Before the public history" means it is in the first public commit
  (2026-07-04).
- **Pinned by**: what moving the constant showed ("Run, not only read",
  below). **pinned** means a test that passes at the shipped value failed at a
  value tried, and again when it was run a second time. The cell names those
  tests, says which way the move went ("against a fall", "against a rise",
  "both ways"), and gives the nearest value tried at which every test still
  passes; a pin that holds only at a far value, such as 0, is held only that
  far. **reached only** means tests read the constant, and every one passes at
  every value tried; the cell gives how many, two of those that read it most,
  and the values. **none** means no test reads it. A cell that says a constant
  cannot be moved alone, or cannot take a value, says why. A case marked to fail
  (a strict xfail) that passes at a value is named after the pin: it is no pin,
  since it did not pass at the shipped value, and one that fails another way at
  a value is no failure, for the same reason. "(3 cases)" counts
  one test's parametrized cases that fail, and "and 12 more" the failing cases
  not named. A test that only counts names in the C++ source does not count.
  Test files are under `python/tests/`, and a `::name` with no file is in the
  file named before it in the cell, at the file's top level: a test inside a
  class is `::Class::name`. A C++ test is `tests/file.cpp::name`. A **pinned**
  or **reached only** cell names its test itself, not as the test of the row
  above.
- **Phase 3**: **goes** (the guarantee of the
  [contract](integrator-contract.md) that makes it unnecessary), **re-derived**
  (the new engine needs a number of this kind, set again from its own design) or
  **stays** (it is not about switch handling, or it is kept only while what it
  serves is; the cell says which).
- **Removed**: a constant that is removed keeps its row, with `removed` and the
  PR that removed it in place of its line, `` `kName` (removed in PR #N) ``, so
  the table keeps its history.

**Run, not only read (#2072).** Each row was first found by reading the
constant's code, its comment, the commit that added it, its issue and the
tests. Then each constant was moved and the tests that read it were run, on
macOS (arm64, Apple clang): the whole suite on main at 49c19797, and the 21
test files added or changed since then on main at 14cb4a8a. The 17 slice
points #2154 added there (`band_window` and its twins) were not run. A build
made by
`scripts/tolerance_moves/knobs.py` reads each constant from an environment
variable at its first use, so one build serves every move, and counts, test by
test, which constants each test reads; a read made while a test module is
imported, or while a fixture its tests share is set up, counts for each test
that uses it. A read inside a helper whose result a module caches for its tests
still counts for the first test to call it alone: in
`test_differential_shapes.py`, `functools.cache` runs a shape's 20 checks in
whichever case asks first. Its 314 cases, run at every value of the 77
constants they read, fail only at seven ends at 0, each on a side pinned nearer
the shipped value, so no cell changes. `kSwitchInstantUlps` and
`kPlainInstantFloor` move together with their Python copies, which count their
reads too. At the shipped values that build passes and fails the same tests as
a plain build of the same commit, on each of three runs, but for the ratchet's
own tests, which read the rewritten sources, and two timing tests that read no
constant. A test that never reads a constant cannot change when only that
constant moves, so:

- Each constant was moved to the two ends of its list of values, its row's far
  limits (0, 1 or a large value) among them, and every test that reads it was
  run there, `test_discontinuity_slice.py` included, to the 30th failure.
- Where an end stopped there, the tests that fail at it are not all known, so
  that side was walked from the shipped value out: every test that reads the
  constant was run at each value in turn, until one failed again.
- Each other value between the ends was run on the tests that failed at either
  end and on the tests its row named.
- Every failure was run again at its value, and every test that failed
  anywhere was run once more at the shipped values. A failure counts only if
  it failed again and its test passed there; a case marked to fail that fails
  another way is no failure.

A test whose process dies counts as failed ("crashes"). A test still running
at its own time limit, eight times its time at the shipped values and a minute,
and at least 90 seconds, was stopped ("hangs"), and so was a move's whole run
still going at its cap. So a pin cell says what a run showed. It
covers only the values tried: a test that fails only between two values that
pass, or only at a value between the ends and nowhere else, would be missed.
The values are `VALUES` in `scripts/tolerance_moves/moves.py`, and the
confirmed failures at each are in `scripts/tolerance_moves/results-49c19797.json`
and `results-14cb4a8a.json`. A first count gave a shared fixture's reads to
the test that set it up alone, so seven test files were measured again on
their own at 49c19797, with the count above, in
`results-49c19797-fixtures.json`; it takes the first file's place for them.
Pins that ride on the last bits of a step sequence
(`kStateSwitchLandingSteps`, both `kPoint`) are this platform's; Linux may
differ. #2073 measured `kAssignedDifferenceStep` by rebuilding at each value,
with the same result, and #2150 measured #1002's three jump-mend constants,
which this build does not move, the same way. #1339's eight were measured by
rebuilding too, on macOS (x86-64, Apple clang): each at the two or three
values its cell names, on `test_pole_crossing.py` and
`test_clamp_far_below_zero.py`, each value run once.

Line numbers are at 1627a15c. Where a later commit moved a constant, its name
finds it.

## The constants

### Lines 1 to 2,500: the far start, the clamp's codes, message caps and the budget

The far start refuses a run that begins too far from t = 0 for its model
(#1838). The clamp's codes mark a species the step carried far below 0 (GH #135,
#1679). The pole watch refuses a run that steps across a pole of a rate law
(#1339). None of them is about switches.

| constant (line) | value and scale | what it guards | how it was set | first needed by | pinned by | phase 3 |
|---|---|---|---|---|---|---|
| `kFarStartScales` (229) | 1e26 of the model's own time scales at the start, `max abs(f)` over `max abs(J·f)` | Refuses an ODE run, before it steps, that starts so far from t = 0 that the doubles there are far coarser than the model's time scale, or whose first output point lies so far out that CVODE's first step, sized from it, is (#1943: A → B at k = 1 over (0, T) is exact while its first output is 2.5e25 time scales out and fails from 2.5e27), and the same where an event or a switch on the clock restarts CVODE, with the time scale at the restart (`refuse_a_restart_too_far`: after an event at t = 2, A → B lost its total from about 1e46 time scales out, and failed in CVODE from about 1e18) (`usage.span_out_of_reach`) | **measured**: a clock-reading A → B at k = 1 over (t0, 1.5·t0) is right from 1e26 down, fails in CVODE from 1.05e26, and loses B from about 1e55 | #1838, PR #1978: the nightly forced-JIT suite's run over (1e308, 1.7e308) returned A = B = 0 | **pinned** both ways: passes down to 1e25; at 5e24, 1 fails: `test_ode_step_overflow.py::test_a_far_start_inside_reach_still_returns`; passes up to 1.5e26; at 2e26, 1 fails: `test_ode_step_overflow.py::test_a_run_too_far_from_zero_for_its_model_is_refused`. | stays |
| `kFarStartFloor` (230) | 1e6, a time in the model's own units | No run whose start and first output point both lie nearer 0 is checked, nor a restart whose time and next target both do, so ordinary runs skip the check's two extra right-hand-side calls | **none stated** | PR #1978 | **pinned** against a rise: every test passes at each value tried down to 0; passes up to 1e25; at 1e300, 4 fail: `test_ode_step_overflow.py::test_a_run_too_far_from_zero_for_its_model_is_refused` (3 cases), `::test_a_large_species_at_rest_does_not_stretch_the_time_scale`. | stays |
| `kInBandScales` (5903) | 1e-8 of the model's own time scale at the time the run stands at (`model_time_scale`) | An ODE output point inside CVODE's "tout too close" band, where a species would move past its error weight over the distance, is refused only where the distance is more than `rtol` of the model's time scale, or this at a tighter `rtol` (`usage.span_out_of_reach`) | **measured**: at rtol 1e-12 a dose a double before its sample on `np.linspace(0, 48, 481)` is 2.6e-10 of its time scale, with main's row right to that; a slow `A -> B` (k = 1e-7) with an output 16 after t = 1e17 is 1.6e-6 of its time scale, its row off by 160 times atol | #1981's review: held to `rtol` alone, a dose on an ordinary 0.1-step grid was refused at rtol 1e-12 | **pinned** both ways: passes down to 3e-10; at 1e-10, 1 fails: `test_ode_output_inside_roundoff.py::test_a_dose_a_double_before_its_grid_sample_keeps_its_row_at_a_tight_tolerance`; passes up to 1e-6; at 2e-6, 1 fails: `test_ode_output_inside_roundoff.py::test_a_slow_model_far_out_is_refused_where_its_row_is_past_tolerance`. | stays |
| `kFarAtStepStart` (696) | 1, a code | Marks a slot the step started more than `kClampNoiseAtols` atols below 0, for GH #135's clamp to look at | **derived**: a code; only "not 0" matters | #1679, PR #1751; the mark is PR #1354's: BIOMD0000000338's XIIa carried to its pole at −1 | **pinned** against a fall: at 0, 13 fail: `test_clamp_far_below_zero.py::test_a_species_run_to_minus_infinity_is_refused_at_its_blowup` (4 cases), `::test_338_carried_to_its_pole_raises_rather_than_returning_it` (3 cases) and 6 more; every test passes at each value tried up to 5. | stays |
| `kAtPole` (697) | 2, a code | Marks a slot whose reading is infinite at its own value and finite either side, a pole: it is spared the clamp and the run is refused, naming it | **derived**: a code | #1679: BIOMD0000000338 returned XIIa = −1 with no error | **pinned** against a fall: passes down to 1; at 0, 3 fail: `test_clamp_far_below_zero.py::test_338_carried_to_its_pole_raises_rather_than_returning_it` (3 cases); every test passes at each value tried up to 5. | stays |
| `kCarriedToOverflow` (698) | 3, a code | Marks a slot the run carried to an overflow, so the run ends naming its law instead of returning it | **derived**: a code | #1679: X′ = −(1 + X²) returned X(3) = −3.5e286 with no error | **pinned** against a fall: passes down to 1; at 0, 10 fail: `test_clamp_far_below_zero.py::test_a_species_run_to_minus_infinity_is_refused_at_its_blowup` (4 cases), `::test_a_batch_row_run_to_minus_infinity_is_refused` and 5 more; every test passes at each value tried up to 5. | stays |
| `kPoleBoxWorth` (1480) | 8 checks, accepted steps | How soon after a pole guard's box is shown a step may leave it before the watch waits to show the next one (a wait that doubles, up to 63 checks): showing a box costs an interval bound, and one left at once was not worth it | **none stated** | #1339 | **reached only**: every test of `test_pole_crossing.py` and `test_clamp_far_below_zero.py`, 93, passes at 0 and at 1e6, among them `test_pole_crossing.py::test_a_run_short_of_the_pole_takes_the_steps_it_took_unwatched` and `::test_a_depleted_michaelis_menten_substrate_is_not_refused`. It sets only when the watch reads a denominator, never what a run returns: a watched run takes an unwatched run's steps, bit for bit. | stays |
| `kPoleHalvings` (1584) | 128 halvings of a step | How finely the pole watch places a denominator's zero on a step it changed sign on, halving the denominator's own slots; the loop ends sooner where they can be halved no further | **derived**: 2^-128 of a step is finer than the doubles of any slot near the zero; halving along the step's length instead placed S's zero on a step from S = 8 to −1 no nearer than 1e-15, where S/(Km + S) with Km = 1e-12 looked bounded | #1339: `5*S/(Km + S)` with a small Km, carried on to its pole at S = −Km | **pinned** against a fall: at 0, 15 fail: `test_pole_crossing.py::test_a_michaelis_menten_law_carried_to_its_pole_is_refused` (2 cases), `::test_a_zero_that_is_no_pole_of_the_rate_law_is_crossed` (5 cases) and 8 more; every test passes at 1e6, the one value tried above. | stays |
| `kPoleRungs` (1585) | 24 rungs | How many points either side of a denominator's zero the watch reads each rate law that reads the quotient at, each `kPoleRungShrink` times nearer the zero than the last, from one tolerance of the denominator's fastest slot | **derived**: 24 rungs reach 16^24, about 8e28, below one tolerance, past where rounding stops the ladder first (it stops where the denominator no longer shrinks as it should); 3 are the fewest that show a growth or a hold twice | #1339 | **pinned** against a fall: at 2 and at 0, 11 fail: `test_pole_crossing.py::test_a_michaelis_menten_law_carried_to_its_pole_is_refused` (2 cases), `::test_a_zero_that_is_no_pole_of_the_rate_law_is_crossed` (5 cases) and 4 more; every test passes at 1000, the one value tried above. | stays |
| `kPoleRungShrink` (1586) | 16, a ratio of distances to the zero | How much nearer a denominator's zero each rung of the ladder is than the one before, so a rate law with a simple pole there grows 16 times a rung | **derived** with `kPoleRungGrowth`: a simple pole's 16 a rung is clear of the 8 that counts as growth, and a finite rate holds within `kPoleRungFlat` | #1339 | **pinned** both ways: at 1, 11 fail: `test_pole_crossing.py::test_a_michaelis_menten_law_carried_to_its_pole_is_refused` (2 cases), `::test_a_zero_that_is_no_pole_of_the_rate_law_is_crossed` (5 cases) and 4 more; at 1e6, 3 fail: `test_pole_crossing.py::test_a_ghk_current_through_its_removable_zero_is_not_refused` (2 cases), `::test_a_gating_rate_through_its_removable_zero_is_integrated`. | stays |
| `kPoleRungGrowth` (1587) | 8, a ratio of a rate on two rungs | How much a rate law must grow from one rung to the next, on each of the last two it is read on, to grow without bound at the zero, so the run is refused; and how much a denominator growing instead on the second rung shows it changes sign through infinity (`1 + K/S` at S = 0), at no pole of its quotient | **derived**: half the 16 a simple pole grows by a rung (`kPoleRungShrink`) | #1339 | **pinned** both ways: at 1, 2 fail: `test_pole_crossing.py::test_a_gating_rate_through_its_removable_zero_is_integrated` (2 cases); at 1e6, 11 fail: `test_pole_crossing.py::test_a_michaelis_menten_law_carried_to_its_pole_is_refused` (2 cases), `::test_a_zero_that_is_no_pole_of_the_rate_law_is_crossed` (5 cases) and 4 more. | stays |
| `kPoleRungFlat` (1590) | 2, a ratio of a rate on two rungs | How little a rate law may grow from one rung to the next, on each of the last two, to be finite at the zero, so the run goes on without the quotient's numerator deciding | **none stated**: well below a pole's 16 | #1339: `1/(1 + (0.5/S)^2)` with S depleted below 0 was refused | **pinned** against a fall: at 0, 9 fail: `test_pole_crossing.py::test_a_zero_that_is_no_pole_of_the_rate_law_is_crossed` (5 cases), `::test_a_ghk_current_through_its_removable_zero_is_not_refused` (2 cases) and 2 more; every test passes at 1e6, the one value tried above (a growth is read before a hold). | stays |
| `kPoleTrust` (1591) | 16, a ratio of a rate's value to a first-order bound on its rounding | A rate law is read on a rung only where its rounding is bounded at 1/16 of its value or less; nearer the zero its rounding, not the law, would say what it grows to | **set by a case** | #1339: the GHK currents of MODEL0406553884 and MODEL0406793751 read 0.19, then 10.7 and 140 a rung or two nearer the zero of exp(a·V) − 1, where exp rounds to 1, and both runs were refused | **pinned** both ways: at 0, 3 fail: `test_pole_crossing.py::test_a_ghk_current_through_its_removable_zero_is_not_refused` (2 cases), `test_clamp_far_below_zero.py::test_one_species_overflow_does_not_get_another_refused`; at 1e6, 2 fail: `test_pole_crossing.py::test_a_ghk_current_through_its_removable_zero_is_not_refused`, `::test_a_gating_rate_through_its_removable_zero_is_integrated`. | stays |
| `kMaxNamed` (1800) | 3 names | How many species below 0 the refusal of a step across a pole names | **none stated** | #1339 | **pinned** against a fall: at 0, 1 fails: `test_pole_crossing.py::test_the_refusal_gives_an_amount_valued_species_as_an_amount`; every test passes at 1e6. | stays |
| `kMaxNamed` (1617) | 3 names | How many spared slots the clamp's refusal names | **none stated** | PR #1354 | **pinned** against a fall: passes down to 1; at 0, 3 fail: `test_clamp_far_below_zero.py::test_338_carried_to_its_pole_raises_rather_than_returning_it` (3 cases); every test passes at each value tried up to 1e6. | stays |
| `kMaxNamed` (1704) | 3 names | How many slots the refusal of a slot drained through its band names | **none stated** | #1340 | **pinned** against a fall: passes down to 1; at 0, 3 fail: `test_rate_rule_numerically_zero.py::test_a_slot_drained_through_its_band_is_refused_where_it_leaves_it` (3 cases); every test passes at each value tried up to 1e6. | stays |
| `kMaxNamed` (1882) | 3 rows | How many rows of a non-finite sensitivity column a message names | **none stated** | #545 | **pinned** against a fall: passes down to 1; at 0, 1 fails: `test_sens_onset_power_message.py::test_the_onset_derivative_names_its_column_not_a_species`; every test passes at each value tried up to 1e6. | stays |
| `kMaxNamed` (1940) | 3 laws | How many non-finite rate laws, and species, a failure names, so a model whose whole graph is NaN does not paste thousands into one message | **none stated** for 3; the cap's reason is given | #336 | **pinned** against a fall: passes down to 1; at 0, 19 fail: `test_clamp_far_below_zero.py::test_a_species_run_to_minus_infinity_is_refused_at_its_blowup` (5 cases), `test_sbml_piecewise_without_otherwise.py::test_a_rate_law_past_its_pieces_fails_there_and_says_what_it_reads` (4 cases) and 10 more; every test passes at each value tried up to 1e6. | stays |
| `kRhsCallsPerBudgetRead` (2493) | 256 right-hand-side calls | How often a run reads its wall-clock budget inside one CVODE call | **derived**: a clock read is about 40 ns, so under 0.2 ns a call, and a run overshoots by at most 256 calls | #1838, PR #1945: ten million steps in one call ran 10 s past a budget of 0.5 s | **pinned** against a rise: every test passes at each value tried down to 1; passes up to 1e7; at 1e8, 4 fail: `test_ode_step_overflow.py::test_a_timeout_stops_a_run_inside_one_cvode_call` (3 cases), `::test_a_failure_after_a_timeout_is_still_logged`. 1 is the least it can be. | stays |

### Lines 4,000 to 4,260: time stops, near crossings' order, the look inside a step, comoving frames, events

The constants declared together above the sensitivity jumps: how a time or clock
crossing is read, how near crossings are ordered (#1025), the look inside a
stretch before one step takes it (#998, #1192), the comoving frames' codes
(#760) and the readings at an event on a switch (#767, #915).

| constant (line) | value and scale | what it guards | how it was set | first needed by | pinned by | phase 3 |
|---|---|---|---|---|---|---|
| `kSwitchInstantUlps` (4023) | 64 ulps of the time, ε·max(abs(t), 1) | How far the clock is nudged either side of a time or clock crossing to read its two flows (#48), and how close two times must be to be one instant (#737). Python keeps its own copy, `_INSTANT_ULPS` | **none stated**: #48 asks only that the nudges be distinct doubles and the smooth part unchanged, which a few ulps to about 1e3 meet | #48, then #737: a row 2e-9 before τ = 5 was taken for the crossing, dX/dτ = 0 | **pinned** both ways: at 48, 4 fail: `test_switch_remainder_on_bound.py::test_the_left_over_rule_reaches_half_the_nudge_and_no_further` (2 cases), `test_event_on_clock_switch_sensitivity.py::test_a_fixed_switch_a_few_ulp_before_a_fitted_one_under_the_event` and 1 more; at 80, 3 fail: `test_event_on_clock_switch_sensitivity.py::test_a_fixed_switch_a_few_ulp_before_a_fitted_one_under_the_event`, `test_switch_remainder_on_bound.py::test_the_left_over_rule_reaches_half_the_nudge_and_no_further` and 1 more. Moved together with its Python copy, `_switch_sensitivity._INSTANT_ULPS`. | goes: G5 reads no nudged probes, and D2 (a) makes times a double apart two instants; G7's one-instant rule for state crossings comes from the root finder's own tolerance; The held engine (#2052) still reads it, in `near_output`'s floor of 64 ulps of 1e-125 on the band where CVODES will not step, as the warm run does (#1501), and in how far it moves a counter clock at an instant whose new branches are undefined at the clock as integrated (#2054, `Host::one_instant`) |
| `kHeldProbeDoublings` (4026) | 20 doublings of the step back | When a strict trigger and its non-strict twin turn true at one reading, the step back along the solution that decides crossing or jump (#947); this caps it | **none stated** | #947: `lhs > tau` beside `lhs >= tau` | **reached only**: 26 tests read it, among them `test_strict_trigger_after_its_non_strict_twin.py::test_a_held_trigger_the_first_event_turns_false_never_fires`, `::test_a_sensitivity_run_through_a_moved_comparison`; every one passes at each value tried, 0 to 1,000. | goes: G7 knows how the instant was reached; #947's order of the pair stays |
| `kOrderWindowTolerances` (4035) | 100 times the run's tolerance on the residual | In a sensitivity run, how near a state crossing and an event or clock switch must be for their order to be checked after the run against a tighter one (#1025) | **measured**: V = sin(t) is 2.2e-5 off at π where rtol·max abs(V) is 3e-6, so more than 7 is needed; 100 is 14 times that | #1025: V = sin(t) crossing just after π beside an event at π returned 0 for −2.199 | **pinned** against a fall: passes down to 30; at 10, 3 fail: `test_state_switch_on_a_clock_instant.py::test_a_switch_near_0_is_refused_however_sparse_the_outputs`, `::test_a_switch_near_0_whose_error_was_made_elsewhere_is_refused` and 1 more; every test passes at each value tried up to 1e6. | re-derived: G3 and G7 still owe a rule for when two crossings are too close for their order to be known |
| `kOrderTighten` (4036) | 100, the factor the checking run tightens rtol and atol by | How much tighter the plain run is that checks a kept order | **none stated** | #1025: a switch 1.99e-5 after a fitted gate; main returned −2.1 for 0 at rtol 2e-6 to 1e-7 | **pinned** against a fall: passes down to 2; at 1, 21 fail: `test_state_switch_on_a_clock_instant.py::test_a_switch_near_0_whose_error_was_made_elsewhere_is_refused` (4 cases), `::test_a_switch_whose_error_has_added_up_is_refused_around_that_tolerance` (4 cases) and 13 more; every test passes at each value tried up to 10,000. | re-derived, as `kOrderWindowTolerances` |
| `kOrderConfirmMargin` (4037) | 2, the residual in the checking run over how far it moved between the two runs | An order stands only where both runs agree on the side and the residual is more than twice the move | **measured**: the long runs come out at 2.5 to 1e6, the near cases at 0.006 to 0.8; 2 sits between | #1025 | **pinned** both ways: passes down to 1; at 0.5, 1 fails: `test_state_switch_on_a_clock_instant.py::test_a_crossing_found_after_a_fire_it_came_before_is_refused`; passes up to 4; at 5, 1 fails: `test_state_switch_on_a_clock_instant.py::test_a_switch_the_event_turns_back_after_it_crosses_runs`. | re-derived, as `kOrderWindowTolerances` |
| `kStopLossShare` (4049) | 0.1 of the error test's tolerance | In a plain run, a stop where that much of the rate's jump would be lost in CVODE's stop tolerance is taken from the double before it | **set by a case**: between a late dose schedule, which needs it, and a pulse in a law that jumps on every stop, which must not get it | #891: `if(mod(time(), 0.3) < 0.1, 1, 0)` from t0 = 1e6 lost 2e-8 at each switch-off | **pinned** both ways: passes down to 0.001; at 0, 1 fails: `test_a_flat_restart_looks_inside_its_stretch.py::test_a_late_pulse_at_a_tight_absolute_tolerance`; passes up to 2; at 2.5, 1 fails: `test_stops_on_the_evaluators_flip.py::test_a_dose_schedule_started_late_is_integrated_at_a_tight_tolerance`. | goes: G1 (a step that ends on the stop reads the branch in force), G2 |
| `kFirstStepGrowth` (4136) | 10,000, CVODE's growth limit for its second step | The look's prediction of how far CVODE's next step may reach | **derived**: CVODES's `ETA_MAX_FS` in the SUNDIALS bngsim fetches | #998: a pulse train gave 0.72 of its integral; the step after the first took a stretch whole | **reached only**: 900 tests read it, among them `test_stop_condition_during_the_run.py::test_a_row_a_re_take_records_again_is_not_asked_before_it`, `::test_a_stop_where_an_event_fires_is_asked_at_the_next_row`; every one passes at each value tried, 1 to 1e8. | goes with the look: G1 and G2 retire its reading on time, and D14's screen of every step its reading of the state switches |
| `kStepGrowth` (4137) | 10, CVODE's growth limit for later steps | As `kFirstStepGrowth`, and the ceiling `kLookWindow` is set from | **derived**: CVODES's `ETA_MAX_ES` and `ETA_MAX_GS` | #998 | **pinned** against a fall: passes down to 5; at 2, 1 fails: `test_a_stretch_is_looked_inside_past_rows_events_and_stops.py::test_the_stretch_after_a_stop_that_restarts_nothing`; every test passes at each value tried up to 10,000. | goes with the look: G1 and G2 retire its reading on time, and D14's screen of every step its reading of the state switches |
| `kSpansAStretch` (4144) | 0.25 of what is left to the next stop or the run's end | Before a step that would take this share or more, the look reads the right-hand side at its end, and at three places inside | **measured**: on 2,000 random pulse trains a quarter put 46 more right than a half; a tenth 20 more again, for twice the time | #998 at 0.5, #1192 at 0.25: a pulse early in each period | **pinned** both ways: passes down to 0.1; at 0.01, 1 fails: `test_net_state_switch_stepping.py::test_a_released_hold_logs_what_main_logs`; passes up to 0.3; at 0.4, 1 fails: `test_a_stretch_is_looked_inside_past_rows_events_and_stops.py::test_a_step_of_a_quarter_of_what_is_left_is_read`. | goes: G1 and G2 retire the look on time, and D14 screens every step for a window on a state switch, whatever share of what is left it takes |
| `kLookWindow` (4151) | 0.02 of what is left | Until a stretch has been looked at, CVODE may take unwatched steps only while its step is under this share | **derived**: a step starting inside it is at most 10 times one ending inside it, so under 0.25 | #998 at 0.04, #1192 at 0.02 | **pinned** against a rise: every test passes at each value tried down to 0; passes up to 0.04; at 0.1, 18 fail: `test_a_flat_restart_looks_inside_its_stretch.py::test_a_dose_train_that_begins_each_period_flat_adds_every_period` (3 cases), `::test_a_late_pulse_at_a_tight_absolute_tolerance` (3 cases) and 12 more. | goes, as `kSpansAStretch` |
| `kLookFails` (4174) | 10 times what CVODE's error test lets pass | A step whose end already reads past it is left for CVODE to fail; a place inside a step past it becomes a stop | **measured**: CVODE's orders 2 to 5 give 3.4 to 15.6 times its own estimate; at 5, 3 or 2, one to four of 2,000 trains lost a period | #998, #1192 | **pinned** both ways: passes down to 2; at 1, 1 fails: `test_a_flat_restart_looks_inside_its_stretch.py::test_a_pulse_beyond_a_small_change_is_not_stepped_over`; at 20, 2 fail: `test_a_flat_restart_looks_inside_its_stretch.py::test_a_pulse_beyond_a_small_change_is_not_stepped_over` (2 cases). | goes, as `kSpansAStretch` |
| `kFirstStepRoom` (4178) | 2,000 doubles of the time | The first step after a restart is taken alone, so the look can read it, only where the target is further than this | **derived**: CVODES's first step stays within a tenth of the distance only past 1,000 doubles; 2,000 is twice that | #998 | **reached only**: 4,257 tests read it, among them `test_codegen_sens_fd_oracle.py::test_column_matches_central_difference`, `test_result_rerun.py::test_a_run_made_without_the_models_own_step_bound_is_made_without_it`; every one passes at each value tried, 0 to 1e10. | goes, as `kSpansAStretch` |
| `kLooksInsideAt` (4179) | {0.25, 0.5, 0.75} of the step | Where inside a step the look reads the right-hand side and each switch's residual | **none stated** | #998 | **pinned**: at {} (none), at least 46 fail: `test_a_flat_restart_looks_inside_its_stretch.py::test_a_dose_train_that_begins_each_period_flat_adds_every_period` (9 cases), `::test_a_leg_that_begins_late_adds_every_period` (8 cases) and 29 more; at {0.5}, 29 fail: `test_a_flat_restart_looks_inside_its_stretch.py::test_a_pulse_beyond_a_small_change_is_not_stepped_over` (4 cases), `::test_a_dose_train_that_begins_each_period_flat_adds_every_period` (3 cases) and 22 more; at {0.25}, at least 27 fail: `test_a_flat_restart_looks_inside_its_stretch.py::test_a_dose_small_against_the_tolerance_is_added_too` (4 cases), `::test_a_dose_train_that_begins_each_period_flat_adds_every_period` (4 cases) and 19 more; at {0.75}, at least 10 fail: `test_a_stretch_is_looked_inside_past_rows_events_and_stops.py::test_a_daily_pulse_with_rows_through_the_day` (2 cases), `::test_a_step_of_a_quarter_of_what_is_left_is_read` (2 cases) and 6 more; at {0.1, 0.5, 0.9}, at least 6 fail: `test_a_stretch_is_looked_inside_past_rows_events_and_stops.py::test_a_daily_pulse_with_rows_through_the_day` (2 cases), `::test_rows_where_roots_are_searched` (2 cases) and 2 more; every test passes at {1/8, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875}. | goes, as `kSpansAStretch` |
| `kLookWatchMost` (4186) | 2,000 watched CVODE calls | After this many, a stretch is left to CVODE, whose spent batch carries a run pinned on a state surface across it (#928) | **set by a case**: #928's crawl | #998 | **pinned** both ways: passes down to 1,000; at 100, 1 fails: `test_net_state_switch_stepping.py::test_a_parked_twin_is_refused_or_right_at_every_tolerance`; passes up to 4,000; at 1e6, 7 fail: `test_stalled_state_switch_surface.py::test_an_event_on_a_threshold_the_run_is_put_across_fires` (3 cases), `::test_one_switch_under_a_slow_approach` (3 cases) and 1 more. | goes: G1 retires the stall carry it waits for |
| `kPlainInstantFloor` (4190) | 1e-125, the least time a plain run's instants are measured on | Near 0, times within 64 ulps of 1e-125 are one instant, so events a few subnormals apart fire together. Python keeps its own copy, `_PLAIN_INSTANT_FLOOR` | **set by a case**: any floor from about 5e-308 to 1e-96 meets the tests | #950, #752: events at 0 and 7.4e-322 were two instants, and the second never fired | **pinned** both ways: at 1e-200, 1 fails: `test_event_on_a_stop.py::test_a_stop_nearer_zero_than_the_integrator_steps_is_taken_where_the_run_stands`; at 1e-100, 1 fails: `test_event_on_a_stop.py::test_a_row_behind_a_root_is_no_rise_of_what_fell_there`. Moved together with its Python copy, `_switch_sensitivity._PLAIN_INSTANT_FLOOR`. | goes: D2 (a) applies the second instant without a CVODES step; The held engine (#2052) still reads it, in `near_output`'s floor of 64 ulps of 1e-125 on the band where CVODES will not step, as the warm run does (#1501) |
| `kComovingEntryFraction` (4207) | 1/16 of the stretch from the last restart to the next crossing | Where a comoving column (`V = S + c·f`, #545) enters its frame: a sixteenth short of the crossing it moves | **none stated**: it was a half before | #760: `k1·s·(1-s)^(a-1)` closing at on + D; dX/dD 0.37% low at a = 1.1 | **pinned** both ways: passes down to 0.001; at 0, at least 54 fail: `test_comoving_closing_edge.py::test_the_column_that_moves_the_closing_edge` (16 cases), `::test_the_closing_edge_through_sbml` (8 cases) and 30 more; passes up to 0.25; at 0.5, 3 fail: `test_comoving_closing_edge.py::test_a_crossing_after_the_onset_late_in_time` (3 cases). | stays: the frames handle a singular power inside one branch, which G1–G12 do not name |
| `kComovingApproached` (4209) | 1, a bit the generated code returns | Marks a crossing approached through a singular closing power, so its column enters the frame ahead of it | **derived**: a bit shared with `_codegen.py` | #760's fourth review | **pinned** both ways: at 0, at least 62 fail: `test_comoving_closing_edge.py::test_the_column_that_moves_the_closing_edge` (16 cases), `::test_the_closing_edge_through_sbml` (8 cases) and 38 more; at 2, at least 62 fail: `test_comoving_closing_edge.py::test_the_column_that_moves_the_closing_edge` (16 cases), `::test_the_closing_edge_through_sbml` (8 cases) and 38 more. | stays, with the frames |
| `kComovingIdle` (4210) | 2, a bit | Marks a case whose powers all close with an exponent of 1 or more, so the frame does nothing | **derived**: a bit | #760's fourth review: a close that is not a round number failed at a = 2.5 | **pinned** both ways: at 1, 4 fail: `test_comoving_closing_edge.py::test_a_close_that_does_not_round_onto_its_own_edge` (2 cases), `::test_a_split_power_is_evaluated_far_above_the_singular_range` and 1 more; at 8, 2 fail: `test_comoving_closing_edge.py::test_a_split_power_is_evaluated_far_above_the_singular_range`, `test_power_edge_without_a_case.py::test_an_onset_chosen_by_a_condition_where_nothing_is_singular`. | stays, with the frames |
| `kComovingPlainFails` (4211) | 4, a bit | Marks a power with an exponent under 1, so a column that needs a frame and cannot have one is refused | **derived**: a bit | #958, #948: dX/dD 0.4% off beside an event | **pinned** both ways: at 1, 9 fail: `test_power_edge_without_a_frame.py::test_a_singular_edge_on_a_state_crossing_beside_an_event_is_refused` (3 cases), `::test_a_singular_edge_that_is_only_a_root_beside_an_event_is_refused` (2 cases) and 4 more; at 8, 18 fail: `test_power_edge_without_a_frame.py::test_a_singular_edge_beside_an_event_is_refused` (4 cases), `::test_a_closing_edge_beside_an_event_is_refused_before_the_run` (3 cases) and 11 more. | stays, with the frames |
| `kComovingMinStretch` (4218) | 8,192 × 400 ulps of the time, about 3.3e6·ε·max(abs(t), 1) | The least time between a frame's crossing and the next restart; nearer, the column is refused, since a plain column there is 1e-4 to 1e-2 off | **measured**: errors of 1e-4 to 1e-2 out to 500 read-backs at t = 3, 5,000 at t = 1e6; 8,192 is the next power of two | #760, #949: a crossing 5e-4 after an onset at t = 1e6 | **pinned** both ways: passes down to 2.4e6; at 2e6, 3 fail: `test_comoving_closing_edge.py::test_a_crossing_too_soon_after_the_onset_is_refused` (3 cases); passes up to 3.6e6; at 4.5e6, 3 fail: `test_comoving_closing_edge.py::test_a_crossing_after_the_onset_late_in_time` (3 cases). | stays: a refusal the contract's refusal table does not list yet |
| `kEventJumpRelTol` (4229) | 1e-8 of the jumps themselves | Whether an event and a switch at one instant commute, row by row; where not, the run is refused. Also whether a one-sided reading extrapolates to a jump (#1822, #949) | **set by a case**: 1e-6 of the flows missed a jump of 1 beside a flux of 1e8 | #767's second review | **pinned** both ways: passes down to 1e-9; at 1e-10, 11 fail: `test_switch_times_on_one_instant.py::test_a_curved_vanishing_law_in_one_rate_law_with_a_gate` (7 cases), `test_nested_if_chain_depth.py::test_a_gated_ramp_is_proved_a_bend_for_the_difference_quotient` (2 cases) and 2 more; passes up to 0.01; at 1, at least 70 fail: `test_event_on_clock_switch_sensitivity.py::test_a_fixed_switch_the_event_does_not_commute_with_is_refused` (8 cases), `::test_a_fixed_switch_a_few_ulp_before_a_fitted_one_under_the_event` (6 cases) and 56 more. | re-derived: G7 still asks whether two orders agree, on flows read on fixed branches |
| `kEventJumpUlps` (4230) | 1,000 ulps of the largest flow in the row | The rounding part of the same test | **set by a case**, as above | #767's second review | **pinned** both ways: passes down to 100; at 1, 1 fails: `test_comoving_closing_edge.py::test_a_crossing_within_an_instant_of_the_onset_is_refused`; passes up to 1.35e8; at 1e9, 1 fails: `test_event_on_clock_switch_sensitivity.py::test_a_fixed_switch_the_event_does_not_commute_with_is_refused`. | re-derived, as `kEventJumpRelTol` |
| `kEventLimitRatio` (4234) | 0.9, the ratio of successive differences of three nudged readings | When a side's flow is carried to the switch (Aitken's rule) rather than read at the nearest nudge: any onset of order 0.152 or more | **derived**: 0.9 = 2^−0.152 | #767's review: `k·X·sqrt(time − c)` was refused | **pinned** against a fall: passes down to 0.72; at 0.7, 3 fail: `test_event_on_clock_switch_sensitivity.py::test_an_onset_as_a_square_root` (3 cases); every test passes at each value tried up to 2. | goes: G5 reads no nudged probes; D8 covers a branch not finite at its surface |
| `kAssignedDerivativeRelTol` (4238) | 1e-9 of the difference itself | When an event's assigned value's derivative keeps too few digits and is taken again over wider steps | **none stated** | #767: `X + D` at X = 1e-9, D = 100, gave ∂c/∂X 0 for 1 | **pinned** against a rise: every test passes at each value tried down to 0; passes up to 1e-5; at 2e-5, 1 fails: `test_event_assignment_derivative_step.py::test_a_parameter_whose_term_is_a_small_part_of_the_value`. | stays: an assignment's derivative, not a switch |
| `kAssignedSmoothRelTol` (4243) | 1e-3 of what the value moves across the step | Whether an assigned value is smooth across its difference; where it steps or turns inside it, the run is refused (#915) | **set by a case**: 1e-4 refused 20% to 65% of conservation laws | #915: `u := piecewise(5, time >= T0 + 1, 0)` at its own fire instant | **pinned** both ways: passes down to 0.0001; at 1e-6, 4 fail: `test_event_value_time_step_sensitivity.py::test_rounding_of_what_the_value_reads_under_a_weak_dependence` (4 cases); passes up to 0.01; at 0.1, 4 fail: `test_event_value_time_step_sensitivity.py::test_a_difference_that_rounds_by_more_than_it_resolves_is_refused` (3 cases), `::test_a_value_that_turns_inside_the_difference_is_refused`. Marked to fail, `test_discontinuity_slice.py::test_a_slice_point_matches_its_reference` (2 cases) pass at 0: no pin, a known failure mended. | stays |
| `kAssignedFlatSlope` (4247) | 1e-6 of the value's scale, per relative change of what is moved | When a value that leaves the point as a power of order 1.75 or more is taken as flat, not refused | **set by a case**: an earlier relative test did not bind beside a large offset | #915: a ramp squared in a parameter of 1e9 | **pinned** both ways: passes down to 1e-8; at 1e-10, 1 fails: `test_event_value_time_step_sensitivity.py::test_a_value_that_is_flat_where_it_is_read`; passes up to 0.0001; at 0.01, 1 fails: `test_event_value_time_step_sensitivity.py::test_a_power_from_the_point_that_is_a_slope_across_the_step_is_not_flat`. | stays |
| `kAssignedDifferenceStep` (4249) | 1e-6 of what is moved, each way: the species, the parameter or the fire time (that step floored at 1e-12) | The central difference of an event's assigned value: its step in each species the value reads, in each parameter and in the time, and the rounding cap of the smooth test, which is worked out from that step. Until #2073 the three steps were written `1e-6` and only the cap read the constant, so a change to it moved the cap and not the steps | **none stated** for 1e-6. The cap is derived from it | the species and parameter steps before the public history; the time's, 1e-6 of the fire time, #735's review (a floor of one time unit cost a microsecond-scale model 0.17%); the cap #915: `(X + Y) − Y` with Y = 1e9 up to 5% off | **pinned** both ways: at 5e-7, 7 fail: `test_event_value_time_step_sensitivity.py::test_a_difference_that_rounds_by_more_than_it_resolves_is_refused` (3 cases), `::test_a_step_or_a_turn_past_half_the_difference_is_not_taken_for_flat` (2 cases) and 2 more; at 2e-6, 2 fail: `test_event_value_time_step_sensitivity.py::test_a_difference_that_rounds_by_more_than_it_resolves_is_refused` (2 cases). | stays: an assignment's derivative, not a switch |
| `kEventShiftRelTol` (4254) | 1e-6, relative, of two `∂t*/∂p` | When two crossings' shifts are one; shifts that differ mean the order flips with the parameter, and the run is refused | **set by a case**: 1e-9 refused a trigger differenced beside values near 1,000 | #767's second review | **pinned** both ways: passes down to 1e-7; at 1e-8, 1 fails: `test_event_on_clock_switch_sensitivity.py::test_a_trigger_time_differenced_beside_values_near_a_thousand`; passes up to 0.01; at 1, 9 fail: `test_event_batch_order_sensitivity.py::test_two_fires_that_move_apart_in_two_batches_are_refused` (3 cases), `test_event_on_clock_switch_sensitivity.py::test_one_column_with_a_large_shift_does_not_hide_another` (2 cases) and 4 more. | re-derived: G7; a time crossing's τ is exact (G2) |
| `kEventShiftFloor` (4255) | 1e-9 of the event's own time | When a shift is no shift: 1e-17 beside an exact 0 | **set by a case** | #767's second review: an event at t = 1e-9 | **pinned** both ways: passes down to 1e-12; at 1e-15, 2 fail: `test_event_on_clock_switch_sensitivity.py::test_a_shift_that_is_rounding_is_not_a_disagreement`, `::test_a_trigger_time_no_requested_parameter_moves`; passes up to 0.001; at 1, at least 31 fail: `test_event_on_clock_switch_sensitivity.py::test_a_fixed_switch_the_event_does_not_commute_with_is_refused` (8 cases), `::test_a_fitted_switch_near_the_event_does_not_hide_a_fixed_one` (5 cases) and 18 more. | re-derived, as `kEventShiftRelTol` |
| `kEventRootSlack` (4258) | 4 instants of `kSwitchInstantUlps`: 256·ε·max(abs(t), 1) | How long after a switch stop an event's root still counts as on it | **derived**: CVODES's root tolerance, 100·ε·(abs(t) + abs(h)); covered only while abs(h) is at most 1.56·max(abs(t), 1), which the comment does not note | #767 | **pinned** against a fall: at 2, 1 fails: `test_event_on_clock_switch_sensitivity.py::test_a_fixed_switch_a_few_ulp_before_a_fitted_one_under_the_event`; every test passes at each value tried up to 10,000. It counts instants of `kSwitchInstantUlps` ulps, so it moves with that constant too. | re-derived: G7 gathers every root at a stop's instant; the number should come from CVODES's tolerance, h included |

### Lines 5,190 to 8,950: records of fires and crossings, the sensitivity error floor, τ

Caps on what a run keeps to ask about later (#945, #946, #1025), the floor on
the sensitivity tolerances (#177, #183), and the test of a crossing that is
nearly tangent (#144).

| constant (line) | value and scale | what it guards | how it was set | first needed by | pinned by | phase 3 |
|---|---|---|---|---|---|---|
| `kFiresKept` (5199) | 64 records | How many event fires are kept whole, with their state, for later crossings to ask about (#1025) | **none stated** | #1025 | **pinned** against a fall: passes down to 2; at 1, 8 fail: `test_state_switch_on_a_clock_instant.py::test_a_run_that_starts_off_0_counts_its_error_from_its_start` (2 cases), `::test_an_event_on_the_switch_runs_where_no_column_moves_either` (2 cases) and 4 more; every test passes at each value tried up to 1e6. | stays while #1025's order test does, which G7 re-derives |
| `kCrossingsKept` (5200) | 4,096 records | Past it the oldest crossing is dropped, and a fire that would need it is refused | **none stated**: it went 256, 64, 4,096 | #1025: 4,216 crossings of one switch before an event | **pinned** both ways: passes down to 3,900; at 1,000, 1 fails: `test_state_switch_on_a_clock_instant.py::test_a_switch_whose_only_crossing_is_kept_runs`; at 4,200, 1 fails: `test_state_switch_on_a_clock_instant.py::test_a_switch_whose_only_crossing_was_dropped_is_refused`. | stays while #1025's order test does, which G7 re-derives |
| `kMarksKept` (5201) | 4,096 records | Past it the oldest fire mark is dropped, and a crossing that would need it is refused | **none stated** | #1025 | **pinned** both ways: passes down to 3,900; at 1,000, 1 fails: `test_state_switch_on_a_clock_instant.py::test_a_crossing_whose_event_s_only_fire_is_kept_runs`; passes up to 4,200; at 8,192, 1 fails: `test_state_switch_on_a_clock_instant.py::test_a_crossing_whose_event_s_only_fire_was_dropped_is_refused`. | stays while #1025's order test does, which G7 re-derives |
| `kOrdersKept` (5258) | 16,384 pairs | Past it a new pair to check against the tighter run is refused | **set by a case**: at 4,096 the periodic run was refused by t = 1334 | #1025 | **pinned** against a fall: passes down to 4,096; at 256, 3 fail: `test_state_switch_on_a_clock_instant.py::test_a_fire_past_thousands_of_one_switch_s_crossings_runs`, `::test_a_long_run_of_many_crossings_and_fires_runs` and 1 more; every test passes at each value tried up to 1e7. | stays while #1025's order test does, which G7 re-derives |
| `kHiddenJumpRelTol` (5389) | 1e-8 of the flux of the reactions that read the switch | Whether a change across a state surface is a jump, where an event or another switch finds the state on that surface | **set by a case**: between nine-digit branches (1e-9 apart) and a real jump | #945, #946: `piecewise(0.333333333*X, X < 1.5, 0.5)` | **pinned** both ways: passes down to 3e-9; at 1e-9, 1 fails: `test_state_switch_on_a_clock_instant.py::test_branches_that_meet_to_the_digits_their_constants_are_written_to_are_no_jump`; passes up to 1e-7; at 1e-6, 1 fails: `test_state_switch_on_a_clock_instant.py::test_a_jump_in_a_species_that_has_another_source_is_seen`. | goes: G5 reads bend or jump off the expression; G1 |
| `kReadsTime` (5417) | −1, a code among species indices | Marks a crossing or fire whose condition reads the time | **derived**: a code; any negative value works | #945, #946 | **pinned** against a rise: every test passes at each value tried down to -100; at 0, 1 fails: `test_discontinuity_slice.py::test_a_slice_point_matches_its_reference`. | stays while #1025's order test does, which G7 re-derives; #1922's table records what a condition reads |
| `kMaxNamed` (6918) | 3 cells | How many non-finite cells of the sensitivity seed a refusal names | **none stated** | #395 | **pinned** against a fall: passes down to 1; at 0, 2 fail: `test_sens_nonfinite_column_index.py::TestASeedThatIsNonFinite::test_it_is_refused_by_name_wherever_it_sits` (2 cases); every test passes at each value tried up to 1e6. | stays |
| `kSensFloorEps` (7280) | ε, the unit roundoff | Floors each sensitivity tolerance at the rounding of the sum that forms the column's derivative and of the column itself (#177) | **derived**: one ε, the smallest defensible | #177: `tests/data/sens_scale_cancellation.net`, 183,219 steps where the plain run takes 210 | **pinned** both ways: at ε/2, 1 fails: `test_sens_rhs_at_the_clamped_state.py::test_with_the_reading_off_the_run_fails_as_it_did`; at 2ε, 2 fail: `test_sens_rhs_at_the_clamped_state.py::test_a_carried_second_leg_reads_as_one_run_does`, `::test_with_the_reading_off_the_run_fails_as_it_did`. Marked to fail, `test_discontinuity_slice.py::test_a_slice_point_matches_its_reference` (3 cases) pass at 1e-12, 1e-8: no pin, a known failure mended. | stays |
| `kSensFloorTauFraction` (7286) | 1e-3 of the horizon | The time scale that turns the rounding of the column's derivative into a tolerance | **measured**, by its comment, in a table in `dev/issue177`, which is not in the repository and not in #177's thread | #177 | **pinned** both ways: passes down to 1e-5; at 1e-6, 1 fails: `test_sensitivity_error_floor.py::test_sensitivity_solve_does_not_micro_step`; at 0.002, 1 fails: `test_sens_rhs_at_the_clamped_state.py::test_with_the_reading_off_the_run_fails_as_it_did` (but every test passes again at 1). Marked to fail, `test_discontinuity_slice.py::test_a_slice_point_matches_its_reference` passes at 1: no pin, a known failure mended. | stays; `BNGSIM_SENS_ERROR_FLOOR_TAU` overrides it |
| `kSensUnresolvableRelease` (7305) | 1e6 | A row #183 relaxed goes back under error control only once its tolerance clears the column's rounding by this | **set by a case**: one case on each side, 1e6 picked in the ten orders between them. The comment and the commit disagree on which case set which side | #183: Smith2013 (BIOMD0000000474) | **reached only**: 3,972 tests read it, among them `test_result_rerun.py::test_a_baseline_saved_before_a_sensitivity_run_is_refused`, `::test_a_batch_row_that_pins_a_derived_parameter`; every one passes at each value tried, 0 to 1e15. | stays |
| `kTransversalityRelFloor` (8941) | 1e-8 of the terms `ġ` is summed from | Refuses a state-triggered event's columns where `ġ` cancels to within it, and skips a stalled carry's jump there (#144, #322) | **derived**: each factor is a difference quotient good to about 1e-10, so a sum canceled to 1e-8 leaves about 1% noise in τ | #144: two productions at 5e7 and 5e7 + 0.5, trigger on A − B | **pinned** against a fall: passes down to 6e-9; at 4e-9, 1 fails: `test_event_sensitivity.py::TestStateDependentTrigger::test_unresolvable_crossing_rate_refuses_rather_than_dividing`; every test passes at each value tried up to 0.01. | re-derived: the contract's "`ġ` zero to within its rounding" (G5, G9); with `g_x` read off the tree, the rounding is a few ulps of the sum. Set as `kTermEps` (#2049) |

### Lines 12,080 to 12,220: a state switch's restart, jump or bend, and the restart test

The restart past the surface (#150), the numerical judgment of jump against
bend (#763, #917), the landing ladder and the zero hold (#897, #1064), which the
contract's G1 retires by name, and the plain run's restart test (#907), which G3
replaces.

| constant (line) | value and scale | what it guards | how it was set | first needed by | pinned by | phase 3 |
|---|---|---|---|---|---|---|
| `kRestartMoveReach` (12084) | 16 times what `x + δt·f` already moves each species | Caps #1776's moved restart, which moves the species a clock-carried residual reads; the stall carry reuses it as a cap on how much faster time carries the residual than its species do | **set by a case**: `3*time() - Tobs` needs 1.5, a coupling ten times weaker 15; a scan of b from 1 to 1e-6, both signs, matched main wherever main was right | #1776's review: `time() + 1e-10*Tobs` put T(30) 1.3e-2 off | **pinned** both ways: passes down to 15.5; at 15, 2 fail: `test_clock_carried_crossing.py::test_a_weakly_coupled_sawtooth_is_carried_over_its_far_corner` (2 cases); passes up to 10,000; at 16,000, 1 fails: `test_clock_carried_crossing.py::test_a_stall_carry_never_pushes_a_weakly_coupled_species_far`. Marked to fail, `test_discontinuity_slice.py::test_a_slice_point_matches_its_reference` (4 cases) pass at 100, 1,000, 1,400, 1,600, 10,000, 16,000, 1e6: no pin, a known failure mended. | goes: G3 restarts at `(t*, x(t*))` with nothing moved; D7 schedules the clock |
| `kStateSwitchNudgeStart` (12085) | 256 × ε·max(abs(t*), 1): the first δt | The restart's offset past the surface in a sensitivity run, and the first probe `x ± δt·f` that reads the two branches' flows | **derived**: CVODES locates a root only to about 100·ε·(abs(t) + abs(h)), so the ladder starts just past that | #150: `piecewise(0, Virus < 1, Virus*rho_V)` | **pinned** both ways: at 128, 10 fail: `test_discontinuity_slice.py::test_a_slice_point_matches_its_reference` (7 cases), `test_state_switch_sensitivity.py::TestABystanderDoesNotHideAJump::test_a_steep_clamp_crossing_with_a_jump_takes_none_of_it` (2 cases) and 1 more; at 512, 22 fail: `test_narrow_pulse_clock_column.py::test_the_clocks_share_is_not_read_across_a_clock_switch` (6 cases), `test_state_switch_jump_under_a_fast_threshold.py::test_a_jump_beside_a_term_that_rounds_as_a_staircase` (3 cases) and 13 more. Marked to fail, `test_discontinuity_slice.py::test_a_slice_point_matches_its_reference` (6 cases) pass at 1, 8, 16, 32, 48, 64, 128, 512, 1,024, 4,096, 1e5: no pin, a known failure mended. | goes: G3 (no δt past the surface), G5 (the flows come from the record) |
| `kStateSwitchNudgeGrowth` (12086) | 8 times per rung | How fast the δt ladder widens until every residual of the batch changes sign across `±δt`; with the tries, a reach of about 1.9e-9·max(abs(t*), 1), past which the crossing is taken as riding its surface | **none stated**; only the reach as a whole is argued (the restart's error is of order δt²) | #150 | **pinned** both ways: passes down to 6; at 4, 4 fail: `test_pinned_state_switch_sensitivity.py::test_a_surface_the_steps_cross_in_small_batches_is_jumped` (3 cases), `::test_a_surface_the_steps_cross_is_jumped`; at 10, 1 fails: `test_state_switch_sensitivity.py::TestABystanderDoesNotHideAJump::test_a_tangent_crossing_beside_a_second_threshold_is_refused`. | goes: G3, G5; the split it makes between crossing and riding comes back as "`ġ` zero to within its rounding" |
| `kStateSwitchNudgeTries` (12087) | 6 rungs | When the ladder gives up: one switch then takes the tangent path, and a batch is refused as crossings meeting by chance (#153) | **none stated**, but for the reach it gives | #150 | **pinned** both ways: passes down to 5; at 3, 5 fail: `test_pinned_state_switch_sensitivity.py::test_a_surface_the_steps_cross_in_small_batches_is_jumped` (3 cases), `::test_a_surface_the_steps_cross_is_jumped` (2 cases); at 7, 1 fails: `test_state_switch_sensitivity.py::TestABystanderDoesNotHideAJump::test_a_tangent_crossing_beside_a_second_threshold_is_refused`. | goes: G3, G5; as `kStateSwitchNudgeGrowth` |
| `kStateSwitchContinuousRelTol` (12088) | 1e-6 of the drive, the largest flow of the species the residuals read | Whether a crossing is continuous (no jump in the columns) or a jump: too large drops real jumps, too small refuses clamps whose gap is a few ulps | **none stated**: the comments say what it is measured against (#763), not why 1e-6 | #150: BIOMD0000000161's basal clamp, which a refusal had stopped running | **pinned** both ways: at 1e-7, 1 fails: `test_state_switch_jump_under_a_fast_threshold.py::test_two_ramps_through_a_species_offset_cross_together`; at 1e-5, 7 fail: `test_state_switch_jump_under_a_fast_threshold.py::test_two_jumps_of_one_rate_law_a_few_ulp_apart_are_still_refused` (5 cases), `::test_a_jump_just_past_the_tolerance_beside_a_staircase_that_reads_the_threshold` and 1 more. | goes: G5 reads bend or jump off the expression (#1922); G1 retires the numerical judgment |
| `kStateSwitchExtendedRoundoff` (12107) | 16 ε of the largest flux read, capped at the drive tolerance | Below it, a flux's change once both branches are extended to the root is no step; between it and the drive tolerance, the branches are read at one state | **measured**: each side is three readings of a flux that rounds by an ulp or two, and a saturating bystander at 1e11 leaves 1.9 to 4.2 (it was 8 at first) | #917: SIR_v5's season boundaries, where one ulp of a 3e-7 flux read as a jump | **pinned** against a rise: every test passes at each value tried down to 0; passes up to 1,000; at 1e6, 4 fail: `test_state_switch_jump_under_a_fast_threshold.py::test_a_jump_beside_a_large_term_that_moves` (2 cases), `::test_a_jump_beside_a_term_that_rounds_as_a_staircase` and 1 more. | goes: G1, G5 |
| `kStateSwitchBend` (12108) | 8 times what the flux moves on its own between the one-state reading and three times as far | The allowance for a flux that bends or rounds as a staircase near the surface, read at one state | **set by a case**: a quadratic needs at least 1/8, a ramp 1/2, a tread 1; 8 is not argued | #917: a law meeting zero with no slope, and `kbig*(P - Q)` rounding by P | **pinned** against a fall: passes down to 1; at 0.5, 6 fail: `test_state_switch_jump_under_a_fast_threshold.py::test_two_ramps_through_an_offset_that_turn_on_cross_together` (2 cases), `::test_two_ramps_written_through_an_offset_cross_together` (2 cases) and 2 more; every test passes at each value tried up to 10,000. | goes: G1, G5 |
| `kStateSwitchApartUlps` (12110) | 16 ulps of the residual, past what it already reads | How far past the surface the one-state reading moves the residual's species, so that each branch is live and no second switch of the same law is reached | **none stated** | #917: a review found a real jump excused, and two ramps refused | **pinned** both ways: passes down to 1; at 0, at least 31 fail: `test_state_switch_jump_under_a_fast_threshold.py::test_a_jump_beside_a_term_that_rounds_as_a_staircase` (9 cases), `::test_a_jump_under_a_fast_threshold_species` (6 cases) and 16 more; passes up to 1,000; at 1e6, 1 fails: `test_state_switch_sensitivity.py::TestABystanderDoesNotHideAJump::test_a_switch_only_the_wider_probe_crosses_does_not_hide_the_jump`. | goes: G5 reads no probes nudged either side |
| `kStateSwitchTreadDoublings` (12113) | 16 steps out, 4 times each (despite the name) | The search for the next tread of a flux that rounds as a staircase; a cap on the loop's cost | **none stated** | #917: two ramps written through an offset of up to two million pools | **pinned** against a fall: passes down to 1; at 0, 7 fail: `test_state_switch_jump_under_a_fast_threshold.py::test_two_ramps_through_an_offset_that_turn_on_cross_together` (4 cases), `::test_two_ramps_through_a_species_offset_cross_together` (2 cases) and 1 more; every test passes at each value tried up to 32. | goes: G1, G5 |
| `kStateSwitchSumRoundoff` (12123) | 2 ε of the switched reactions' gross flux | On the tangent path only, a gap under it is the two sums' rounding, not a jump | **derived**: one rounding per side; from above, 1024, 64 and 4 each hid a real jump on fluxes of 1e14 to 1e15 | #763's fourth and fifth reviews: `ksyn + if(…)` with ksyn = 1e14 | **reached only**: 15 tests read it, among them `test_discontinuity_slice.py::test_a_slice_point_matches_its_reference`, `test_equality_held_over_state.py::test_the_same_switch_written_as_an_inequality_is_refused_at_its_tangency`; every one passes at each value tried, 0 to 1e6. | goes: G1, G5 |
| `kStateSwitchAgreeRoundoff` (12136) | 16 ε of the gross flux | Which co-crossing switches must agree on one `∂t*/∂p`; also the rounding floor of the stall carry, the kept-time columns and the surface refusal | **derived**: four extrapolated readings whose weights add to 6, each rounding to about 2 ulps, so about 12, made 16 | #763's seventh review: a clamp on a balanced 1e14 exchange; with no floor 51 of 88 runs were refused | **pinned** both ways: passes down to 7; at 6, 5 fail: `test_state_switch_sensitivity.py::TestABystanderDoesNotHideAJump::test_a_jump_under_the_agreement_floor_moves_with_its_own_switch` (3 cases), `::TestABystanderDoesNotHideAJump::test_a_switch_under_its_floor_whose_crossing_the_jump_moves_has_to_agree` (2 cases); passes up to 1,024; at 1e6, 1 fails: `test_narrow_pulse_clock_column.py::test_a_condition_that_reads_the_time_near_t0`. | goes: G5, G7 (one batch, a τ for each crossing) |
| `kStateSwitchLandingSteps` (12139) | {0.8, 0.64, 1.25, 1.5625} times δt | Where a probe lands exactly on another switch's surface, the probe is retried at these steps, shorter first, then refused | **set by a case**: Linux CI failed two cases macOS passed when the probe was stretched first | #763's eleventh review: two jumps 412 and 824 ulps apart | **pinned**: at {} (none), 5 fail: `test_state_switch_sensitivity.py::TestABystanderDoesNotHideAJump::test_a_landing_on_a_switch_that_cannot_jump_is_not_refused` (2 cases), `::TestABystanderDoesNotHideAJump::test_no_probe_point_lands_on_another_surface` (2 cases) and 1 more; at {1.25, 1.5625, 0.8, 0.64}, 1 fails: `test_state_switch_sensitivity.py::TestABystanderDoesNotHideAJump::test_a_threshold_only_an_output_reads_does_not_take_the_wider_probe`; every test passes at {0.8}, {0.9, 0.81, 1.1, 1.21}, {0.5, 0.25, 2, 4}. {1.25, 1.5625, 0.8, 0.64} is the shipped ladder in another order: the order is pinned, the steps less so. This pin rides on the last bits of a step sequence: measured on macOS arm64, it may differ on another platform. | goes: G1 retires the landing ladders; G9 |
| `kStateSwitchRememberSteps` (12142) | 64 times δt, a window in time | How long a jump applied at one stop is remembered, so a stop a probe step later does not apply it again | **none stated** ("generous on purpose") | #763's eleventh review: clamp, jump, clamp a few hundred ulps apart gave dY/dthr 14 for 7 | **pinned** against a fall: passes down to 1; at 0, 3 fail: `test_state_switch_sensitivity.py::TestABystanderDoesNotHideAJump::test_a_jump_is_applied_once` (3 cases); every test passes at each value tried up to 1e6. | goes: G3 (no stop runs behind the state), G7 |
| `kStateSwitchRootSlack` (12154) | 4 root steps (what one ulp of the species moves the root) times the change of slope | A change within it is a kink, not a jump: the two branch lines meet inside the rounding of the switch | **derived**: four readings carry the same rounding; measured on MODEL1006230090 | #763: a clamp of slope 1e14 beside a jump was refused | **pinned** both ways: passes down to 0.5; at 0, 1 fails: `test_state_switch_sensitivity.py::TestABystanderDoesNotHideAJump::test_a_steep_clamp_crossing_with_a_jump_takes_none_of_it`; passes up to 64; at 10,000, 4 fail: `test_state_switch_jump_under_a_fast_threshold.py::test_a_jump_beside_a_term_that_rounds_as_a_staircase` (3 cases), `::test_a_jump_just_past_the_tolerance_beside_a_staircase_that_reads_the_threshold`. | goes: G1, G5 |
| `kComovingStateSwitchRelTol` (12158) | 1e-5, relative, on `∂t*/∂p` (the clock path uses 1e-9) | Whether a state switch's difference-quotient `∂t*/∂p` matches an onset's comoving shift, so its column enters `V = S + c·f` (#545) | **none stated**; looser than the clock path's because the state switch's value is a finite difference | #545: a pulse opening on `t - Z >= on` | **reached only**: 14 tests read it, among them `test_comoving_closing_edge.py::test_a_state_switch_inside_the_window`, `test_power_edge_without_a_case.py::test_an_onset_chosen_by_a_condition_where_nothing_is_singular`; every one passes at each value tried, 0 to 1. | re-derived: the record's τ is computed, not differenced, so the match can be to rounding |
| `kStateSwitchGapRatio` (12162) | 0.7, the near gap over the far one | On the tangent path, a gap that grows with the probe (0.5) is a smooth flow and one that does not (1) a jump | **derived**: the two limits are worked out; 0.7 sits between | #150: the clamp and signed-rate idioms | **pinned** both ways: passes down to 0.55; at 0.5, 12 fail: `test_slide_along_state_switch_surface.py::test_a_state_that_comes_to_rest_on_a_continuous_switch_is_not_a_slide` (12 cases); passes up to 1; at 1.5, 1 fails: `test_equality_held_over_state.py::test_the_same_switch_written_as_an_inequality_is_refused_at_its_tangency`. | goes: G1, G5 |
| `kStateSwitchTauAgreeTol` (12168) | 1e-4, relative, of the largest τ | Whether residuals crossing together are one crossing time and share one `∂t*/∂p`, or are refused as crossings that move apart | **none stated**: what it bounds is said (the merged jump's error), not why 1e-4 | #153: `sp_fourier_synthesizer`, `ml_hopfield` | **pinned** both ways: passes down to 1e-5; at 1e-7, 1 fails: `test_state_switch_sensitivity.py::TestABystanderDoesNotHideAJump::test_a_small_jump_on_a_second_switch_of_the_surface_is_kept`; passes up to 0.01; at 0.5, 9 fail: `test_state_switch_sensitivity.py::TestABystanderDoesNotHideAJump::test_a_steep_ramp_crossed_first_does_not_give_two_jumps_to_one_switch` (2 cases), `::TestABystanderDoesNotHideAJump::test_a_steep_term_in_the_co_crossing_switch_is_refused_not_mixed` (2 cases) and 5 more. | re-derived: G7 needs a number for when two state crossings have one τ |
| `kStateSwitchZeroHold` (12182) | 2⁻⁴⁹, an absolute residual | A residual exactly 0.0 while the run steps on past its root is reported as ±2⁻⁴⁹, toward the side held, so it is not a second root | **derived**: against any finite residual it keeps cvRootfind's ratio above twice the smallest subnormal (the smallest normal double underflowed) | #897's hold; the value is #1064's: `if(Sobs*H<H,…)` at H = 5.18e21 | **pinned** both ways: passes down to 2⁻²⁰⁰; at the smallest normal double, 1 fails: `test_net_state_switch_stepping.py::test_a_residual_scaled_by_a_constant_steps_alike`; passes up to 1e-6; at 1, 2 hang: `test_net_state_switch_stepping.py::test_a_residual_on_an_unstable_surface_steps_on` (2 cases). | goes: G1 retires the zero holds; G9 |
| `kStateSwitchResolveMargin` (12198) | 4 times √N tolerance bands of the residual | A plain run restarts at a state root only if the step's interpolant passes the surface by more than this. The same bar sizes the retake's test, the held slide, the crawl watch, the window screen, the hold's box and #1548's rest refusal | **measured**: slides overshoot by 6 to 7 bands; GH #176's twins cross by at most 0.35; 10 lost windows of 10 and 250 bands; 4 keeps twice the slides' overshoot | PR #903 (10·√N), then #907 (4): Y = 0 on six runs of ten | **pinned** both ways: passes down to 3.5; at 3, 1 fails: `test_state_switch_rest_refusal.py::test_a_plain_sbml_run_resting_on_its_gate_is_refused`; passes up to 4.5; at 5, 12 fail: `test_net_state_switch_stepping.py::test_a_window_a_few_bands_wide_is_integrated` (6 cases), `::test_a_window_beside_idle_species_is_integrated` (6 cases). Marked to fail, `test_discontinuity_slice.py::test_a_slice_point_matches_its_reference` (2 cases) pass at 0, 0.5, 1, 16, 100: no pin, a known failure mended. | re-derived: the restart test goes (G3), but G9 keeps #1548's rest refusal, which reads the same band |
| `kStateSwitchResolveSamples` (12205) | 16 even readings of the step after the root | How finely the restart test reads the step for an excursion past its bar | **none stated**: carried from PR #903 | PR #903: a curved residual `3u − u³` whose step ended back on the near side | **pinned** against a fall: passes down to 1; at 0, 25 fail: `test_net_state_switch_stepping.py::test_a_window_a_few_bands_wide_is_integrated` (12 cases), `::test_a_window_beside_idle_species_is_integrated` (12 cases) and 1 more; every test passes at each value tried up to 64. Its halvings start past 1/16 of the span, which a `static_assert` ties to 16; the measurement build takes the assert out. | goes: G3, G9 |
| `kStateSwitchResolveHalvings` (12206) | 40 halvings toward the root, at most | Catches a hump that opens at the root, narrower than the readings' spacing; the loop stops sooner once no species can move a band | **none stated** for 40; the real stop is derived from the interpolant | #907's review: a window caught over (0, 5) and lost over (0, 4) | **reached only**: 700 tests read it, among them `test_codegen_sens_fd_oracle.py::test_column_matches_central_difference`, `test_stop_condition_during_the_run.py::test_a_row_a_re_take_records_again_is_not_asked_before_it`; every one passes at each value tried, 4 to 1,000. | goes: G3, G9 |
| `kStateSwitchResolveRefineShare` (12209) | 0.25 of the reading's own bar | The best reading is refined only where its excursion reaches this share of its bar | **set by a case**: the cubic's hump at the tolerance's edge | #907's review: 25 of 242 runs lost without refining, none with | **reached only**: 450 tests read it, among them `test_codegen_sens_fd_oracle.py::test_column_matches_central_difference`, `test_stop_condition_during_the_run.py::test_a_row_a_re_take_records_again_is_not_asked_before_it`; every one passes at each value tried, 0 to 2. | goes: G3, G9 |
| `kStateSwitchResolveRefinements` (12210) | 24 golden-section steps, a bracket of about 1e-5 | How far the best reading's neighborhood is refined before the crossing is declined | **none stated** | #907's review | **reached only**: 96 tests read it, among them `test_net_state_switch_stepping.py::test_a_slide_beside_idle_species_is_still_stepped_on`, `::test_holding_takes_the_steps_main_takes`; every one passes at each value tried, 0 to 100. | goes: G3, G9 |
| `kStateSwitchSmoothShare` (12215) | 0.25, a relative change of `∂g/∂x` between steps h and 2h | Whether the residual is smooth at the root, so each reading's bar uses its own gradient, or jumps there (a jump gives exactly 0.5) | **derived**: smooth gives about 0, a jump 0.5, and 0.25 sits between | #897's and #907's restart test, and #908's clock sweep, where Y gained 0 of 0.0068 | **pinned** against a fall: passes down to 0.0001; at 1e-6, 5 fail: `test_net_state_switch_stepping.py::test_a_crossing_in_the_steep_of_a_sweep_is_restarted_at` (4 cases), `test_a_flat_restart_looks_inside_its_stretch.py::test_a_window_a_switch_opens_and_closes_inside_the_step_is_seen`; every test passes at each value tried up to 1. | goes: G3, G9 |

### Lines 12,220 to 12,850: retakes, the window screen, the hold and the held slides

A step over a crossing taken again (PR #1602), the screen for a window inside
one step (PR #1604, #1623), #908's hold, the slides stepped along their surfaces
(PR #1608, #1623) and the slide refusal of a sensitivity run (#926).

| constant (line) | value and scale | what it guards | how it was set | first needed by | pinned by | phase 3 |
|---|---|---|---|---|---|---|
| `kCrossingStepShare` (12223) | 1.0, in units of the error weight CVODE holds each species to | Whether a step over a state crossing is taken again up to it (`retake_crossing_step`), and how far short of the crossing the retake stops | **derived**: more than one unit carried is an error the run's tolerance does not allow; a value under 1 is not argued | PR #1602 (after #1601): a closing pulse lost Y's 0.0127, 400 to 400,000 units off | **pinned** both ways: at 0.5, 1 fails: `test_a_flat_restart_looks_inside_its_stretch.py::test_a_species_that_only_grows_is_not_recorded_falling` (but every test passes again at 0.1, 0.01); at 2, 3 fail: `test_a_flat_restart_looks_inside_its_stretch.py::test_a_window_in_a_step_whose_ends_hardly_differ_is_seen` (2 cases), `::test_a_species_that_only_grows_is_not_recorded_falling`. | goes: G1, G3 |
| `kCrossingRetakesMost` (12226) | 3 retakes in a row | Caps the retakes, so a slow crossing is not retaken forever (a sensitivity run crept on by 1e-12, 412,890 times) | **none stated** | PRs #1602 and #1609; the two tests that crept are not named | **pinned** against a fall: passes down to 1; at 0, 14 fail: `test_net_state_switch_stepping.py::test_a_step_over_a_crossing_is_taken_again_up_to_it` (8 cases), `test_a_flat_restart_looks_inside_its_stretch.py::test_a_window_in_a_step_whose_ends_hardly_differ_is_seen` (4 cases) and 2 more; every test passes at each value tried up to 1e6. | goes: G1, G3; a restart that makes no progress is G4's bug |
| `kScreenSpan` (12234) | 1/64 of what is left to the next stop or the last row | Which steps are read inside for a window a switch opened and closed within one step | **measured**: screening every step cost `sp_fourier_synthesizer` 68%; at 1/64 it was within noise, `ml_kmeans` 4% | PR #1604: a window 0.047 wide inside one step; Y gained 0 of 0.4676 | **pinned** against a rise: every test passes at each value tried down to 0; passes up to 1/16; at 0.25, 1 fails: `test_a_flat_restart_looks_inside_its_stretch.py::test_a_window_on_a_counter_clock_clears_the_bar_at_a_loose_tolerance`. Marked to fail, `test_discontinuity_slice.py::test_a_slice_point_matches_its_reference` (3 cases) pass at 0, 0.0001, 1/256: no pin, a known failure mended. | goes: D14 screens every step, whatever share of what is left it takes, and D7 schedules a clock's windows (G2) |
| `kExactSpeciesUlps` (12239) | 64 ulps of the species, weighted by the size of `∂g/∂xⱼ` | The band for a species BDF integrates exactly (a counter clock, a constant-rate species), read at its rounding, not its tolerance; used by the retake, the window screen and the rest refusal | **none stated**: the unit is argued (such a species carries only rounding), the 64 is not | a literal in PR #1605, named in #1623: the closing pulse on a counter clock at rtol 1e-3 | **pinned** both ways: passes down to 1; at 0, 1 fails: `test_state_switch_on_a_clock_instant.py::test_a_state_that_comes_to_its_surface_as_a_fitted_gate_turns_it_is_refused`; passes up to 1e6; at 1e9, 3 fail: `test_a_flat_restart_looks_inside_its_stretch.py::test_a_window_in_a_step_whose_ends_hardly_differ_is_seen` (3 cases). | re-derived: goes with the retake (G1, G3) and with scheduled clocks (D7); G9's one rest test needs a band like it for a species held exactly that #1922 does not take as a clock |
| `kStateSwitchHoldAfter` (12243) | 4 steps in a row with a declined crossing | When a residual whose crossings keep being declined is held off the root search (`StateSwitchHold`) | **none stated** | #908: `if(Sobs<1,amp,-amp)`, 28 s and a timeout | **reached only**: 436 tests read it, among them `test_codegen_sens_fd_oracle.py::test_column_matches_central_difference`, `test_discontinuity_slice.py::test_a_slice_point_matches_its_reference`; every one passes at each value tried, 0 to 1e6. | goes: G1 names it; G8, G10 (D6) |
| `kStateSwitchHoldStepGap` (12244) | 2 steps | How many steps may separate two declines that still count as in a row | **none stated** | #908 | **reached only**: 305 tests read it, among them `test_codegen_sens_fd_oracle.py::test_column_matches_central_difference`, `test_net_state_switch_stepping.py::test_holding_takes_the_steps_main_takes`; every one passes at each value tried, 0 to 100. | goes: G1, G10 |
| `kStateSwitchHoldShare` (12248) | 0.5 of the restart test's band, and of each species' tolerance | The held residual's band, and the box its species may drift in, kept under the restart test's band | **derived**: with `kStateSwitchHoldGradKept`, at most 2/3 of the test's band anywhere in the box; the half is a choice | #908 | **reached only**: 8 tests read it, among them `test_net_state_switch_stepping.py::test_a_residual_on_an_unstable_surface_steps_on`, `::test_a_residual_parked_at_zero_is_not_a_second_root`; every one passes at each value tried, 0 to 10. | goes: G1, G10 |
| `kStateSwitchHoldGradKept` (12252) | 0.75 of each component of `∂g/∂x` at the hold | Refuses a hold where `∂g/∂x` falls across the box | **derived**: with the share above, the 2/3 bound | #908's third review round: `h(C)·(S − thr(C))` with h falling a thousandfold inside the box | **reached only**: 8 tests read it, among them `test_net_state_switch_stepping.py::test_a_residual_on_an_unstable_surface_steps_on`, `::test_a_residual_parked_at_zero_is_not_a_second_root`; every one passes at each value tried, 0 to 2. | goes: G1, G10 |
| `kStateSwitchHoldMaxSpecies` (12255) | 16 species | A cost cap: a residual over more species is not held, since the box check costs (4n+2)·2n evaluations (2,112 at 16) | **none stated**: the cost is worked out, not where it starts to matter | #908's third review round | **reached only**: 8 tests read it, among them `test_net_state_switch_stepping.py::test_a_residual_on_an_unstable_surface_steps_on`, `::test_a_residual_parked_at_zero_is_not_a_second_root`; every one passes at each value tried, 0 to 1e6. | goes: G1, G10 |
| `kHeldSlideOffset` (12258) | 0.25 of the band the tolerance leaves the residual | How far past the surface each side's flow is read, for the Filippov blend and the slide test | **none stated** | PR #1608: #908's clock sweep, 34 million steps at rtol 1e-6 | **pinned** against a fall: passes down to 0.01; at 0, 39 fail: `test_net_state_switch_stepping.py::test_a_slide_moves_as_its_chatter_averages` (9 cases), `test_discontinuity_slice.py::test_a_slice_point_matches_its_reference` (8 cases) and 22 more; every test passes at each value tried up to 10. | goes: G8 reads `f⁻` and `f⁺` at one state, on each branch |
| `kHeldSlideFlowKept` (12262) | 0.25, a relative change of a side's `ġ` between the offset and twice it | Whether a declined crossing is a slide: each side's flow must be finite at the surface | **none stated**: it reuses the restart test's quarter, with no argument of its own | PR #1608 | **pinned** against a fall: passes down to 0.01; at 0, 7 fail: `test_discontinuity_slice.py::test_a_slice_point_matches_its_reference` (6 cases), `test_net_hill_below_one_at_zero.py::test_s_held_at_zero_by_a_saturated_flux`; every test passes at each value tried up to 10. | goes: G8, G9 read `ġ⁻` and `ġ⁺` from the record |
| `kHeldSlideCheckSteps` (12267) | 64 steps | How often a run is asked whether it crawls along a slide the restart test never sees | **measured**: 16 fixed the slide at rtol 1e-4 but put 4 of 600 random slides 11 to 66 units off (PR #1624), so 64 stayed | PR #1608: a slide that crept to its surface for 116,000 steps at rtol 1e-6 | **pinned** both ways: passes down to 32; at 16, 1 fails: `test_net_state_switch_stepping.py::test_two_slides_in_one_run_are_both_stepped_along`; passes up to 256; at 1,000, 3 fail: `test_net_state_switch_stepping.py::test_two_slides_in_one_run_are_both_stepped_along` (3 cases). | goes: G1, G8, G10 |
| `kHeldSlideFailShare` (12268) | 0.25 of the counted steps | One crawl trigger: a run that failed this share of its Newton iterations is asked whether it slides | **measured**, loosely: a chattering slide failed three steps in four | PR #1608 | **pinned** both ways: at 0.1, 1 fails: `test_net_state_switch_stepping.py::test_a_threshold_on_a_clock_species`; passes up to 1.01; at 10, 1 fails: `test_net_state_switch_stepping.py::test_two_slides_in_one_run_are_both_stepped_along`. | goes: G1, G8, G10 |
| `kHeldSlideCrawl` (12269) | 1e-3 of what is left to the next stop | The other crawl trigger: how far time moved over the counted steps | **set by a case**: #908's creeping slide | PR #1608 | **pinned** against a rise: every test passes at each value tried down to 0; passes up to 0.1; at 1, 1 fails: `test_net_state_switch_stepping.py::test_a_threshold_on_a_clock_species`. | goes: G1, G8, G10 |
| `kMostSlides` (12274) | 4 slides at once | Caps the slides followed at once; one beyond it chatters | **none stated** | #1623: two slides took 500,716 steps at rtol 1e-4 | **pinned** against a fall: passes down to 2; at 1, 4 fail: `test_net_state_switch_stepping.py::test_two_slides_in_one_run_are_both_stepped_along` (3 cases), `::test_two_slides_on_one_counter_clock_are_both_stepped_along`; every test passes at each value tried up to 100. | goes: G8 names no count, and D5 refuses a joint slide |
| `kSlidesApart` (12275) | 1e-6 of `ġ` on both sides of a slide | Whether two slides are apart, so that each is blended on its own | **none stated**: the same 1e-6 as `kStateSwitchSlideRelTol` | #1623 | **reached only**: 11 tests read it, among them `test_discontinuity_slice.py::test_a_slice_point_matches_its_reference`, `test_net_state_switch_stepping.py::test_two_slides_in_one_run_are_both_stepped_along`; every one passes at each value tried, 0 to 1e6. | goes: G8 and D5 decide it from the expression |
| `kGolden` (12599) | (√5 − 1)/2 | The golden-section refinement of the restart test's best reading, 24 steps (`flow_carries_state_switch`) | **derived**: a mathematical constant | #907's review: a hump near the tolerance's edge, lost on 25 of 242 runs | **reached only**: 96 tests read it, among them `test_net_state_switch_stepping.py::test_a_slide_beside_idle_species_is_still_stepped_on`, `::test_holding_takes_the_steps_main_takes`; every one passes at each value tried, 0 to 1. | goes: G3 has no restart test |
| `kStateSwitchSlideRelTol` (12837) | 1e-6 of the sum of the terms `ġ` is summed from | A flow under it is zero within cancellation, a graze or a rest, not a slide (the slide refusal in a sensitivity run; a plain run's held slide) | **none stated**: about 4.5e9 ulps, far above rounding | #926: `if(Sobs<1,amp,-amp)`, dS/damp 1.5 for 0 | **pinned** against a rise: every test passes at each value tried down to 0; passes up to 0.01; at 0.5, 23 fail: `test_discontinuity_slice.py::test_a_slice_point_matches_its_reference` (10 cases), `test_net_state_switch_stepping.py::test_a_slide_moves_as_its_chatter_averages` (6 cases) and 7 more. | re-derived: the contract's "`ġ` zero to within its rounding" (G5, G8, G9), set as `kTermEps` (#2049) |
| `kStateSwitchSlideUlps` (12840) | 64 ulps of the residual: of each species it reads, weighted by the size of `∂g/∂xⱼ` | How far either side of the surface the slide refusal reads each side's flow | **none stated** | #926, #952: a state at rest short of a threshold read as a slide | **pinned** against a fall: passes down to 1; at 0, 49 fail: `test_discontinuity_slice.py::test_a_slice_point_matches_its_reference` (25 cases), `test_slide_along_state_switch_surface.py::test_a_slide_is_refused` (6 cases) and 18 more; every test passes at each value tried up to 1e6. | goes: G5 reads no probes nudged either side; G8, G9 |
| `kStateSwitchSlideWidenings` (12843) | 12 widenings of that hair, 8 times each: up to about 5.5e11 ulps, a part in 1e4 | When the slide refusal gives up reading the two sides of a residual that rounds far more coarsely than its species | **derived** in part: the ceiling is worked out; why a part in 1e4 is enough is not stated (it replaced 4) | #926: `if(exp(Sobs)<lvl,amp,-amp)` from S = −1 | **pinned** against a fall: passes down to 6; at 5, 1 fails: `test_slide_along_state_switch_surface.py::test_a_slide_along_a_surface_that_is_not_a_level_is_refused`; every test passes at each value tried up to 30. | goes: G5, G8, G9 |
| `kStateSwitchHeld` (12846) | 0.25: how fast the residual closed on its surface, over how fast its flow closes | Whether a state beside a surface with a slide's flows is held there (and refused) or still on its way | **derived**, loosely: an arriving state's ratio is about 1, a held one's about 0, and 0.25 sits between | #926: 64 runs refused short of the surface and 42 slides wrong | **pinned** against a rise: every test passes at each value tried down to 0; passes up to 0.5; at 0.75, 1 fails: `test_slide_along_state_switch_surface.py::test_a_state_in_the_band_whose_flow_changes_on_the_way_is_not_a_slide`. | goes: G8, where a slide is the record's `ġ⁺ < 0` |

### Lines 13,180 to 21,830: rest, stalls, the columns inside a step, and inside `run`

#1548's rest refusal, the stall carry (#928, #952), the columns over a root step
(#1456), the probes of the sensitivity jump, and three constants local to
`CvodeSimulator::run`.

| constant (line) | value and scale | what it guards | how it was set | first needed by | pinned by | phase 3 |
|---|---|---|---|---|---|---|
| `kRestReadShare` (13184) | 1e-3 of the rest test's bar, 4·√N bands of the residual | How far off the surface #1548's rest refusal reads each side's flow, at d and 2d, to read the rate law's jump | **none stated** | #1548: `l-type-calcium-channel-dynamics.bngl`, where Voltage() relaxes onto `v_rec()`'s threshold | **pinned** both ways: passes down to 0.0001; at 4e-5, 1 fails: `test_net_state_switch_stepping.py::test_a_state_resting_on_its_surface_is_refused`; passes up to 0.01; at 0.1, 1 fails: `test_net_state_switch_stepping.py::test_a_residual_parked_at_zero_is_not_a_second_root`. Marked to fail, `test_discontinuity_slice.py::test_a_slice_point_matches_its_reference` (2 cases) pass at 0: no pin, a known failure mended. | goes: the rest test stays (G9), but its jump is read at one state with the branch flipped (G5) |
| `kRestReadFiner` (13185) | 16, the divisor of a second, finer reading | Tells a rate law's own jump, the same at both distances, from another switch's kink the probe straddles, which shrinks with the distance | **set by a case**: any divisor above about 1.5 would do | #1548: `nn_xor`'s `if(r>0,r,0)` read as a jump of 1.9e-9 | **pinned** against a rise: every test passes at each value tried down to 1; passes up to 64; at 1,000, 3 fail: `test_state_switch_rest_refusal.py::test_a_state_relaxing_onto_the_threshold_of_a_jump_is_refused` (2 cases), `test_net_state_switch_stepping.py::test_a_state_resting_on_its_surface_is_refused`. Marked to fail, `test_discontinuity_slice.py::test_a_slice_point_matches_its_reference` (2 cases) pass at 1e6: no pin, a known failure mended. | goes: with every other branch held, a reading at one state straddles no kink (G1) |
| `kStalledSwitchUlps` (13614) | 16 ulps of the residual (and of time, where time carries it), then 64, then 256 | Which residuals count as pinned on their surface, and how far past it the stall carry moves the state | **set by a case**: "within a few ulps", for #928's state one ulp short | #928: one surface written twice, B one ulp short of its threshold, a timeout at t ≈ 19.2 | **pinned** both ways: passes down to 4; at 2, 2 fail: `test_discontinuity_slice.py::test_a_slice_point_matches_its_reference`, `test_stalled_state_switch_surface.py::test_a_window_closing_slowly_in_sbml`; passes up to 64; at 256, 1 fails: `test_state_switch_sensitivity.py::TestABystanderDoesNotHideAJump::test_a_clamp_crossed_just_before_a_jump_leaves_the_jump_its_own_dtstar`. Marked to fail, `test_discontinuity_slice.py::test_a_slice_point_matches_its_reference` passes at 256, 10,000: no pin, a known failure mended. | goes: G1 retires the stall carries and their ulp reaches |
| `kStalledRefuseSteps` (13617) | 200 steps since the residual was first seen pinned | How long a sensitivity run stays pinned before it is refused (#952), and how long a carry that would turn another root waits (#1229) | **set by a case**: a crossing looks pinned for a step or two, so 200 is a hundredfold margin | #926, #952: `if(Aobs > thr, kb, 0)` crossed in batches of 1, 2 and 20 steps | **pinned** both ways: passes down to 5; at 3, 1 fails: `test_pinned_state_switch_sensitivity.py::test_a_surface_the_steps_cross_in_small_batches_is_jumped`; passes up to 10,000; at 1e8, 10 fail: `test_pinned_state_switch_sensitivity.py::test_a_slow_approach_reported_on_a_grid_is_refused` (3 cases), `test_bend_carried_in_sensitivity_run.py::test_an_event_on_the_same_surface_is_refused_not_carried` (2 cases) and 5 more. | goes: G1, G3 |
| `kWatchSteps` (13625) | 8 steps per batch | How often a run is asked about its switches between outputs: slides and pins in a sensitivity run, rests in a plain one (#1589) | **measured**, bracketed: asking every step cost 2.8 times main on 300 switches; 50 steps spanned two time units at rtol 1e-3. 8 was not swept | #926: a slide reported on a 101-point grid, dS/damp 1.5 for 0 | **pinned** both ways: at 4, 1 fails: `test_net_state_switch_stepping.py::test_a_parked_twin_is_refused_or_right_at_every_tolerance`; passes up to 16; at 64, 1 fails: `test_ode_far_start.py::test_a_far_sensitivity_refusal_names_its_own_clock_and_keeps_its_type`. | goes: G8 reads a slide from the record; a rest test kept between crossings needs a cadence of its own |
| `kRootStepGrid` (14513) | 8 even pieces of the step to its root | The grid on which the columns are integrated again, by Runge–Kutta on 2 and on 4 substeps, over the step that found a bend's root (#1456) | **derived**: the smallest grid that holds the stage times of both; the substep counts were measured (2 and 4 cost 2.5% to 3.5% on 2,000 crossings) | #1456: a step ending 1.1e-13 past a narrow triangle's peak, dY/dc 3.8e-4 off | **pinned** against a fall: passes down to 4; at 1, 11 fail: `test_narrow_pulse_clock_column.py::test_the_triangle_at_a_loose_tolerance` (2 cases), `test_step_bend_pulse_roots.py::test_a_sensitivity_run_does_not_step_over_a_bend_pulse` (2 cases) and 7 more; every test passes at each value tried up to 64. Runge–Kutta's stages ask for a multiple of 8: at 4 the four substeps' midpoint stages fall on their starts, and no test sees it; at 1 the substeps have no width. | goes: G1 (one branch through the step), G5 (at a bend `s⁺ = s⁻`) |
| `kPoint` (15052, in `apply_state_switch_sensitivity_jump`) | {−2, −1, 1, 2} times δt | Which probe points are checked for landing exactly on another switch's surface | **derived**: the probe's own geometry | #763's eleventh and twelfth reviews: jumps 412 and 824 ulps apart | **pinned**: at {} (none), 2 fail: `test_state_switch_sensitivity.py::TestABystanderDoesNotHideAJump::test_no_probe_point_lands_on_another_surface` (2 cases); at {-1, 1}, 1 fails: `test_state_switch_sensitivity.py::TestABystanderDoesNotHideAJump::test_no_probe_point_lands_on_another_surface`; at {-2, 2}, 1 fails: `test_state_switch_sensitivity.py::TestABystanderDoesNotHideAJump::test_no_probe_point_lands_on_another_surface`; every test passes at {-4, -2, -1, 1, 2, 4}. This pin rides on the last bits of the probe's arithmetic: measured on macOS arm64, it may differ on another platform. | goes: G1 retires the landing ladders; G5 |
| `kPoint` (16044, in `apply_state_switch_sensitivity_jump`) | {−2, −1, 1, 2} times δt | The four points at which the rest of the right-hand side is read and carried to the root, so a bend is not taken for an unlisted jump | **derived**: the extension's geometry | #1285: a triangle pulse on a counter clock, w = 0.003 | **pinned**: at {-4, -2, 2, 4}, 8 fail: `test_clock_carried_crossing.py::test_a_triangle_column_converges` (5 cases), `test_narrow_pulse_clock_column.py::test_a_condition_that_reads_the_time` (3 cases); at {-1, -0.5, 0.5, 1}, 5 fail: `test_narrow_pulse_clock_column.py::test_a_condition_that_reads_the_time` (3 cases), `test_clock_carried_crossing.py::test_a_triangle_column_converges` (2 cases); at {-8, -4, 4, 8}, 8 fail: `test_clock_carried_crossing.py::test_a_triangle_column_converges` (5 cases), `test_narrow_pulse_clock_column.py::test_a_condition_that_reads_the_time` (3 cases); at {-3, -1, 1, 3}, 10 fail: `test_clock_carried_crossing.py::test_a_triangle_column_converges` (5 cases), `test_narrow_pulse_clock_column.py::test_a_condition_that_reads_the_time` (3 cases) and 2 more. Its four places are read as a near pair and a far pair, the far pair's slopes carried to the root, so only four places were tried: the pairs halved, doubled, quadrupled, and the far pair moved out to 3. This pin rides on the last bits of the probe's arithmetic: measured on macOS arm64, it may differ on another platform. | goes: G5 reads a bend off the expression; G1 |
| `kStartHoldUlps` (19329, in `run`) | 1e4 × ε·abs(t_start); no hold for a run that starts at 0 | How long after a start away from 0 a trigger that starts exactly on its threshold is held false | **none stated**: the unit is argued, the rounding of time near t_start, but not 1e4. A review's 400-case scans checked the rule, not the value | #934: `X = ∓2(t−t0)^k/k!` beside events and rows a few ulps on | **pinned** against a rise: every test passes at each value tried down to 0; passes up to 5e5; at 7e5, 2 fail: `test_event_trigger_on_threshold_at_start.py::test_a_departure_into_the_true_side_beside_reads_a_few_ulps_on_fires_once` (2 cases). | re-derived: G9 parks the trigger on its branch, but still needs to say when g is off zero by more than the rounding of the time elapsed |
| `kEven` (21786, in `run`) | 16 even pieces of the screened step | The window screen's first pass, before a golden-section search at the deepest reading | **none stated** | PR #1604, #1623: a window 0.047 wide in a run of three steps | **pinned** against a fall: passes down to 2; at 1, 18 fail: `test_a_flat_restart_looks_inside_its_stretch.py::test_a_window_in_a_step_whose_ends_hardly_differ_is_seen` (8 cases), `::test_a_window_before_the_looks_first_place_is_seen` (4 cases) and 6 more; every test passes at each value tried up to 64. | re-derived: D14 reads every step at places inside it, whose spacing is one of the numbers the contract leaves to this table |
| `kGolden` (21823, in `run`) | (√5 − 1)/2 | The golden-section search of the window screen, 24 steps | **derived**: a mathematical constant | PR #1604 | **pinned** against a fall: at 0.55, 1 fails: `test_a_flat_restart_looks_inside_its_stretch.py::test_a_window_in_a_step_whose_ends_hardly_differ_is_seen` (but every test passes again at 0.5, 0.25, 0); every test passes at each value tried up to 1. | stays with D14's screen |

## Named constants outside the count

Not among the 107, which are `constexpr … k…` declarations of this file, but
tuning numbers the same: the event guards in `run`, three defaults the environment variables below
override, one `const`, `kClampNoiseAtols`, from a header the file reads, and
#1002's three jump-mend constants, from a header its Jacobians read.

The file's two difference-quotient Jacobians, the dense one of `dq_jacobian.hpp`
and the colored one of `sparse_jacobian.hpp`, also read three `constexpr`
doubles of `include/bngsim/fd_jacobian.hpp`: `kFdJumpRatio`, `kFdJumpNoise`
and `kFdJumpParked`, which set #1002's mend of a column whose step crosses a
jump, a mend that goes in phase 3 (G1). Their rows are the last three below
(#2150). Their pins were measured, by moving each constant, rebuilding and
running the mend's tests (`test_difference_quotient_jump.py`,
`test_differenced_jacobian_agreement.py`, `test_colored_fd_jacobian_steps.py`,
`test_differential_shapes.py`, `test_jacobian_discontinuous_fallback.py`,
`test_net_state_switch_stepping.py` and `test_steady_state_stagnation_escape.py`,
1,277 tests): every test passes at each value tried from a tenth of each
constant to more than 9,000 times it, and the rows give the values. That file's other seven, above the mend's banner, are the step
rule of the steady-state solver and of `Model.jacobian()`, which the integrator
does not read.

| constant (line) | value and scale | what it guards | how it was set | first needed by | pinned by | phase 3 |
|---|---|---|---|---|---|---|
| `CHATTER_LIMIT` (18343, in `run`) | 50 fires in a row | When an event that keeps firing, each fire moving time and the state by less than the tolerance, goes dormant: a non-negativity clamp firing on noise | **none stated** | GH #95, before the public history: BIOMD0000000711's clamp, over 300 s where RoadRunner takes 0.1 s | **pinned** against a rise: every test passes at each value tried down to 0; passes up to 1e5; at 2e5, 5 fail: `test_deep_expression_support.py::test_sensitivity_matches_closed_form` (3 cases), `::test_sensitivity_matches_finite_difference` and 1 more. | stays: D6 keeps the events' guards as they are |
| `REARM_TOL_FACTOR` (18344, in `run`) | 1024 times atol | When a dormant event is armed again: once a species it assigns climbs past this | **none stated** | GH #95 | **reached only**: 2,288 tests read it, among them `test_codegen_sens_fd_oracle.py::test_column_matches_central_difference`, `test_event_on_a_stop.py::test_an_event_inside_a_leg_four_doubles_long_at_a_large_time`; every one passes at each value tried, 0 to 1e12. | stays, with `CHATTER_LIMIT` (D6) |
| `CASCADE_LIMIT` (19220, in `run`) | 100,000 batches | Refuses an instant whose root batches never end, each within CVODES's root tolerance of the last (Zeno behavior, or a ring of events re-arming each other); also ends an algebraic loop inside one batch | **measured**, loosely: far above any real cascade (SBML test cases 00978 fire about 11 times, 01533 about 106) | before the public history; the streak count is #1158's: `at (B > 0): B = 0` with B' = 1 | **pinned** both ways: at 50,000, 5 fail: `test_event_zeno_refusal.py::test_an_event_that_rearms_itself_as_it_fires_is_refused_by_name` (5 cases); at 2e5, 5 fail: `test_event_zeno_refusal.py::test_an_event_that_rearms_itself_as_it_fires_is_refused_by_name` (5 cases). | stays: D6 keeps it |
| `floor_unresolvable_cap` (3844, a field's default) | 1e3 ulps of the column's largest entry | How far #183's relaxation may floor a row's sensitivity tolerance | **measured**: uncapped, #55's SIR model took 1,436 steps against the under 1,000 its step test asks; below about 1e2 it no longer covers Smith2013's `kminus8` | #183: Smith2013 (BIOMD0000000474), 16 columns | **pinned** against a fall: passes down to 200; at 100, 1 fails: `test_sens_rhs_at_the_clamped_state.py::test_with_the_reading_off_the_run_fails_as_it_did` (but every test passes again at 50); every test passes at each value tried up to 1e10. | stays: not switch handling; `BNGSIM_SENS_FLOOR_UNRESOLVABLE_CAP` overrides it |
| `ladder_first` (21077, in `run`) | 1e-6 of the output span | The first rung of the floor's refresh ladder, single steps taken toward the first output | **none stated** | #183 | **pinned** both ways: at 1e-7, 1 fails: `test_sens_rhs_at_the_clamped_state.py::test_with_the_reading_off_the_run_fails_as_it_did` (but every test passes again at 1e-8, 1e-9, 1e-12); passes up to 1e-5; at 0.0001, 1 fails: `test_sens_rhs_at_the_clamped_state.py::test_with_the_reading_off_the_run_fails_as_it_did`. `BNGSIM_SENS_FLOOR_LADDER_FIRST` ignores a value outside (0, 1), and at 0 the ladder never ends, so the values tried stay inside. | stays; `BNGSIM_SENS_FLOOR_LADDER_FIRST` overrides it |
| `ladder_ratio` (21093, in `run`) | 2.0 | The spacing of the ladder's rungs | **measured**: 14 of Smith2013's 16 columns finish at 10, all 16 at 3.16, 2 and 1.5 | #183 | **pinned** both ways: at 1.5, 1 fails: `test_sens_rhs_at_the_clamped_state.py::test_with_the_reading_off_the_run_fails_as_it_did` (but every test passes again at 1.05); passes up to 3; at 3.16, 1 fails: `test_sens_rhs_at_the_clamped_state.py::test_with_the_reading_off_the_run_fails_as_it_did`. `BNGSIM_SENS_FLOOR_LADDER_RATIO` ignores a ratio of 1 or less, and at 1 the ladder never ends, so the values tried stay above it. | stays; `BNGSIM_SENS_FLOOR_LADDER_RATIO` overrides it |
| `kMinAtolS` (7079, `const`, not `constexpr`) | the smallest normal double | Floors each sensitivity tolerance that is not above 0, since CVODES rejects a zero error weight | **derived**: nothing in a sensitivity lives at 1e-308 | #326: MODEL1703150000's infinite flux bounds | **pinned** against a fall: passes down to 5e-324; at 0, 1 fails: `test_sensitivity_nonfinite_scale.py::test_a_tolerance_that_underflows_to_zero_is_floored`; every test passes at each value tried up to 1e-20. | stays |
| `kClampNoiseAtols` (`include/bngsim/nonneg_clamp.hpp`) | 1e6 of a slot's own atol | How far below 0 a step must have started for GH #135's retry to stop reading the slot at 0 (the mark behind `kAtPole` and `kCarriedToOverflow`) | **measured**: the RoadRunner corpus's rescued states sit 80 to 1.3e4 atols below 0, BIOMD0000000338's pole 1e9 | PR #1354 | **pinned** both ways: at 1e5, 1 fails: `test_nonneg_clamp_scope.py::test_a_second_run_starts_with_nothing_put_back`; at 1e7, 1 fails: `test_nonneg_clamp_scope.py::test_a_slot_put_back_once_is_not_held_at_the_threshold`. | stays |
| `kFdJumpRatio` (`include/bngsim/fd_jacobian.hpp`) | 16 times the larger change of the row over the outer steps, f(y + 2h) − f(y + h) and f(y − h) − f(y − 2h) | A difference-quotient column reads a jump in a row, not a slope, where the row's change over the quotient's own step is more than this many times its change over each outer step, plus the floor below; the backward quotient that takes the entry's place is used only where it passes the same test. Without the test, beside X = 5 `if(X > 5, 0.04, 0.02)·X` read −1.3e6 for −0.02, and the run followed its predictor, 166% off at t = 60 | **none stated** for 16: the comment's argument (a slope, kink, extremum or inflection moves the row over one step by no more than a small factor of what it moves over the steps beside it; a jump moves it by the jump) puts it above a small factor and below any jump's size, which the measured range bears out | #1002, PR #1302 | **pinned** both ways, loosely, to (1, 1e8), measured in #2150: every test passes from 1.5 to 1e7. At 1 three tests fail, `test_difference_quotient_jump.py::test_a_sum_parked_on_its_threshold_is_not_mended` (two cases) and `test_net_state_switch_stepping.py::test_a_residual_on_an_unstable_surface_steps_on`; at 1e8, 13 tests fail, the mend's own tests of a jump read, among them `test_difference_quotient_jump.py::test_a_run_that_starts_on_a_threshold` and `::test_a_stiff_run_that_starts_on_a_threshold` | **goes**, with the mend (G1: the Jacobian is the branch in force's, so no column steps across a jump) |
| `kFdJumpNoise` (`include/bngsim/fd_jacobian.hpp`) | 1024 ε of the sum of the row's terms' sizes, the terms being the row's value and each entry times its species, from the matrix the solver formed | The floor under the jump test (`fd_jump_floor`): a row whose terms cancel answers a short step in counts of their last bit, which is a jump at that grain and none in the model | **none stated** for 1024. The floor's scale, the row's terms rather than its value, was **set by a case**: against a floor of the row's value BIOMD0000000091, mass action alone, had two entries taken for jumps | #1002, PR #1302 (ea1bcbca) | **pinned** against a rise past 1e7, measured in #2150: at 1e8 the floor hides the jumps and 14 tests fail, among them `test_difference_quotient_jump.py::test_a_run_that_starts_on_a_threshold` and `::test_a_run_that_starts_on_a_step_of_ceil`. Nothing holds it from below: at 0 every test passes. The case of a floor of the row's value is in `test_difference_quotient_jump.py::test_a_model_with_no_jump_has_nothing_mended`, on MODEL1812040006 (two false mends; b7a5d311 put it in BIOMD0000000091's place), and PR #1302 found that the own-row rule now also undoes those mends | **goes**, with the mend (G1) |
| `kFdJumpParked` (`include/bngsim/fd_jacobian.hpp`) | 1e-6 of the terms of the species' own row in the mended matrix | Whether a tested column's species moves away, and keeps its mends where its own row is among them and the run came from across the jump, or is parked at its own balance, where its rate is the solver's noise and its mends are undone (`fd_jump_unparked`) | **set by a case**: with V's asymptote 9e-11 under the #176 step and tolerances of 1e-8, the steady-state march read V moving away at t = 27.7 and, mended, never converged (residual 18 where main reaches 5e-10) | #1002, PR #1302 (7a6e7062) | **pinned** against a rise past 0.1, measured in #2150: at 0.5 three moving species are read as parked and their mends undone, and `test_difference_quotient_jump.py::test_a_run_that_leaves_the_threshold_it_starts_on`, `::test_a_run_that_starts_on_a_threshold_between_basins` and `::test_a_stiff_run_that_starts_on_a_threshold` fail; at 1, 14 tests. 0.5 is the share of a decaying fixture's own rate in its row's terms (0.1 of 0.2), so which tests fail there rides on rounding and may differ by platform; the 14 at 1 do not. Nothing holds it from below: at 0, the parked rule off, every test passes, as PR #1302 found, since the own-row rule now also excludes the #176 marches that set it | **goes**, with the mend (G1) |

## The new engine's constants

Phase 3 builds its engine in new files (#1781), and each number that engine
needs is a row here, with its derivation and its test. They are not among the
107, which count `src/cvode_simulator.cpp` alone, and today's engine reads none
of them.

| constant (file) | value and scale | what it guards | how it was set | first needed by | pinned by | phase 3 |
|---|---|---|---|---|---|---|
| `kTermEps` (`src/crossing_record.hpp`) | 16·ε of each term's size: a sum of k nonzero terms whose sizes add to S is zero to within its rounding where its size is at most (k + 16)·ε·S | The contract's "zero to within its rounding" of a normal speed `ġ = g_x·f + g_t`: a grazing crossing (`ġ⁻`), the edge of a slide (`ġ⁺`), and a flow that holds a state on its surface (G9). A column's numerator `g_p + g_x·s⁻` is not judged by it: it is taken as computed, and at a graze every column whose numerator has a nonzero term is refused | **derived**: forming k terms and summing them in order rounds by at most γ_k = k·u/(1 − k·u) of S, with u = ε/2 (Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., §3.1), which k·ε covers about twice over. Each term is a product of two factors, each taken to be within 8·ε of its exact value, as a value computed in at most 16 rounded operations with no cancellation is; so each term is within 16·ε of its own size | #2049 (phase 3.2); no case yet ("What no case checks yet" in the contract lists a grazing crossing) | **pinned** both ways, to [13.98, 18): `tests/test_crossing_record.cpp::test_an_exact_zero_with_each_factor_eight_ulps_off_reads_as_zero` (a product difference that is exactly 0, each factor just above 1 and moved 8·ε the way that grows it, must read as 0) and `::test_a_speed_past_what_rounding_allows_reads_as_a_crossing` (a speed of 40·ε over two terms of 1 must read as a crossing) | new; it takes the place of `kTransversalityRelFloor` and `kStateSwitchSlideRelTol` |

`kTransversalityRelFloor` and `kStateSwitchSlideRelTol` sit at 1e-8 and 1e-6 of
the same terms, about 4.5e7 and 4.5e9 ulps, set for factors that were
difference quotients good to about 1e-10. With `g_x` read off the tree (#1922)
and the flows the engine's own, the factors are good to a few ulps, and the
bound is a million times tighter and more. So the rule refuses far fewer
crossings as grazing than today's engine does, and where it does not refuse,
it does not say how many digits τ keeps (the second item below).

What the rule does not catch:

- **A flow computed with a cancellation in it**, such as the difference of two
  nearly equal rates, can be off by far more than 8·ε of its own size, and the
  rule then reads its error as a speed. The record holds each flow, not the
  terms it was summed from. On the commonest surface, one species against a
  threshold (`X − c`), ġ has one term, which is never within its own rounding:
  such a crossing grazes, sits at the edge of a slide, or has a flow that holds
  it (G9's cases 3 and 5), only where that flow is exactly 0. A balanced flow,
  `k1 − k2·X` at `X = k1/k2`, reads as a small speed off the surface. Catching
  it would need each flow's own terms in the record, which the contract's
  record does not hold.
- **A speed just past the bound keeps few of τ's digits.** τ divides by ġ⁻, so
  its relative error is about the bound over |ġ⁻|. Two terms of about 1 whose
  true speed is 14·ε, each factor 8·ε off, compute as 38·ε: the crossing reads
  as transversal, and with a numerator of 1, τ comes back −1/(38·ε) ≈ −1.19e14
  for −1/(14·ε) ≈ −3.22e14, unrefused. The rule
  decides the crossing's kind, not whether τ is resolved; how near grazing a
  column may come before it is refused is left open, as is the run's own error
  in ġ⁻, which is of the order of its tolerance, not of ε.
- **A speed that is small without canceling.** Where `ġ` itself passes through
  0 at the surface, as at a cubic touch (g ∝ (t − t*)³ along the run) or a flow
  that vanishes as it crosses, a crossing located a hair past the surface has a
  `ġ⁻` the size of its one term, so it reads as transversal, with a large τ
  where the crossing time has no derivative:
  `test_a_cubic_touch_located_past_it_is_read_as_transversal`, 64 ulps past it.
  The record has no measure of how far `ġ` moves across the root finder's
  bracket. Catching this would need `ġ` at the bracket's near end too, which the
  contract's record does not hold.
- **How far the state is from the surface.** The rule reads speeds only; g's
  own value at a located crossing is G3's and G9's to judge.

## The environment variables

`src/cvode_simulator.cpp` reads 19 `BNGSIM_` variables. No code in
`python/bngsim/` or `parity_checks/` sets any of them, and no workflow does. A
value the code cannot read is ignored without a word: none reaches the
`config.ignored_setting` notice.

The proposals follow one rule. A variable that turns off a fix that has settled,
set only by its fix's own test, should **go** (its test can compare against the
commit before the fix instead). One a live test, a benchmark or a message to
users needs should become a **typed option** under #1781's step 4: public where
users are offered it, internal where only tests need it. One that changes what is
printed and no number stays as a **log setting**, perhaps one log setting for
all three.

| variable (line) | what it does; unset | how it is read | tests that set it | proposal |
|---|---|---|---|---|
| `BNGSIM_LOG_SPENT_BATCHES` (132) | Keeps CVODE's "mxstep steps taken" line, which bngsim drops because it resumes from it (#1124), and the `[ERROR]` line of an attempt `jacobian="auto"` may retry (#2276). Also read in `steady_state.cpp`. Moves no number | on when set to anything but `""` or `"0"`, so `false` turns it on | `test_cvode_spent_batch_quiet.py::test_the_message_can_be_kept`, `::test_the_variable_is_honoured_on_a_reused_simulator`; `test_net_state_switch_stepping.py::test_a_released_hold_logs_what_main_logs` reads the log as its measure | keep, as a log setting |
| `BNGSIM_JAC_DEBUG` (5757, 5774, 5815, 5827) | Prints which Jacobian a run uses, and each difference-quotient column that steps across a jump (#1002's mend). Also read in `model.cpp`, `steady_state.cpp` and `_bngsim_core.cpp`. Moves no number | presence only, so `0` turns it on | `test_difference_quotient_jump.py::test_a_model_with_no_jump_has_nothing_mended`, `::test_a_parked_sum_keeps_the_slope_that_holds_it`, `::test_a_sum_parked_on_its_threshold_is_not_mended` read the print; two benchmark probes classify the path from it | keep, as a log setting. The mend it prints goes in phase 3 (G1: a column cannot flip a branch) |
| `BNGSIM_SENS_PBAR` (6696) | `unit` sets every column's parameter scale to 1, as AMICI does; unset, the scale is the size of p (#326) | the exact word `unit`; anything else is ignored | `test_sensitivity_tolerance_hatches.py::test_pbar_unit_loosens_a_large_parameter`, `::test_pbar_unit_tightens_a_small_parameter`, `::test_pbar_unit_degrades_the_difference_quotient_for_a_large_parameter`, `::test_pbar_unit_is_inert_on_the_difference_quotient_at_unit_scale` and `::test_only_the_documented_token_turns_a_hatch_on` | go: #354's corpus comparison settled it. `Result.check()` does not read it, so it judges such a run at the wrong tolerance |
| `BNGSIM_SENS_NONFINITE_RECOVER` (6967) | `0` passes a non-finite sensitivity right-hand side straight to CVODES, as before #395, and skips the two retries nested in it | off only at `0` | `test_sens_nonfinite_column_index.py::TestARhsThatIsNonFiniteOnEveryCall::test_the_position_used_to_decide_the_answer`; `test_nonfinite_sensitivity_refusal.py::TestTheRealModels::test_a_divergent_derivative_would_reach_the_tensor_as_nan` uses it to reach a message | typed option, internal: a test needs it to reach the arithmetic the fix now catches |
| `BNGSIM_SENS_AT_VALUE_STATE` (6973) | `0` stops the retry of a non-finite column at the state the value right-hand side read (#1298). The marks that retry reads, of the species an assignment put below 0, are kept either way, since GH #392's snap reads them too (#1470) | off only at `0` | `test_sens_rhs_at_the_clamped_state.py::test_with_the_reading_off_the_run_fails_as_it_did`; `test_sens_numerically_zero_assigned.py::test_turning_the_value_state_reading_off_does_not_bring_it_back`, which checks that the marks are still kept with it off; every test in `test_sens_staggered_corrector_restore.py`, whose model reaches #1301's defect only with it off | typed option, internal, while #1301's tests need it; go once they have a model that reaches the defect without it |
| `BNGSIM_SENS_CLAMP_NUMERIC_ZERO` (6998) | `0` stops the retry that snaps a state in (−atol, 0) to 0 (#392) | off only at `0` | `test_sens_numerically_zero_base.py::TestABaseThatIsNumericallyZero::test_the_hatch_restores_the_failure` | go: a settled fix's switch, set only by its own test |
| `BNGSIM_SENS_ATOLS` (7111) | `flat` sets every sensitivity tolerance to the species' atol, as AMICI does; unset, atol times the larger of 1 and the size of y(0), over the parameter scale (#326) | the exact word `flat` | `test_sensitivity_tolerance_hatches.py::test_atols_flat_drops_the_state_scale_too`, `::test_only_the_documented_token_turns_a_hatch_on` | go, as `BNGSIM_SENS_PBAR` |
| `BNGSIM_SENS_ERROR_FLOOR` (7317) | `0` turns off #177's floor on the sensitivity tolerances, #183's relaxation and the refresh ladder. The non-finite-sensitivity refusal (`src/result.cpp`) offers it to users | off only at `0` | `test_nonfinite_sensitivity_refusal.py::TestTheRealModels::test_the_remedy_the_message_advertises_works_on_the_knife_edge`, `::TestTheRealModels::test_the_floor_does_not_clear_a_structural_failure`, `::TestTheSensitivityCounters::test_the_state_counter_does_not_see_the_sensitivity_rejections` | typed option, public: a remedy a message offers users should not be an environment variable |
| `BNGSIM_SENS_ERROR_FLOOR_TAU` (7322) | The floor's time scale as a share of the horizon; unset, `kSensFloorTauFraction` | a number, kept if above 0; anything else is ignored | none | go: a knob from #177's sweep that nobody sets |
| `BNGSIM_SENS_FLOOR_PARTS` (7341) | Which parts of the floor to use, `terms` and `colnorm`; unset, both | a search for the two words; a value with neither, a typo included, turns the whole floor off | none | go: #177 settled it, and its failure is silent |
| `BNGSIM_SENS_FLOOR_UNRESOLVABLE` (7366) | `0` turns off #183's relaxation of rows the column cannot resolve | off only at `0` | none (the test module's docstring names it) | go: a settled fix's switch |
| `BNGSIM_SENS_FLOOR_UNRESOLVABLE_CAP` (7369) | The relaxation's cap; unset, `floor_unresolvable_cap`, 1e3 | a number, kept if above 0 | none | go: its default has a row of its own above |
| `BNGSIM_SENS_FLOOR_DEBUG` (7545) | Prints the floor's range and relaxation at each refresh. Moves no number | presence only, read at every refresh | none | keep, as a log setting |
| `BNGSIM_SENS_COMOVING` (7960) | `0` turns off the comoving frames, `V = S + c·f` past a moving onset (#545), so every column is plain. The user guide offers it, for comparison | off only at `0` | `test_sens_comoving_onset.py::test_the_same_run_with_every_column_plain_still_fails`, `::test_a_window_opening_on_a_state_switch_enters_the_frame_at_its_root`; `test_power_edge_without_a_case.py::test_refused_with_the_frames_switched_off`; two tests in `test_sens_onset_power_message.py` reach their messages through it | typed option, public, while the frames last. Whether phase 3 keeps them at all the contract does not say |
| `BNGSIM_NO_WARM_CVODE` (18045) | Forces the cold path: a run that could reuse CVODE's memory (GH #102) builds it anew | presence only, so `0` turns it on | every test of `test_warm_cvode.py::TestWarmColdParity`; `test_coupling_loop_solver.py::test_warm_klu_loop_matches_a_cold_rebuild_per_step`; `test_rateof_cold_path_initial_row.py::test_the_cold_path_initial_row_is_right_without_warm_cvode`; and others | typed option, public: the warm path's parity tests and its benchmark need the cold path on demand |
| `BNGSIM_STATE_SWITCH_HOLD` (18587) | `0` turns off #908's hold and the slides stepped along their surfaces (#1608, #1623), so every crossing is rooted and tested | off only at `0` | `test_net_state_switch_stepping.py::test_holding_takes_the_steps_main_takes`, `::test_a_released_hold_logs_what_main_logs`, `::test_a_residual_scaled_by_a_constant_steps_alike` use it as the reference | go, with the old engine: G8 and G10 replace what it turns off. Until then its tests need it; after, the solver option that picks the engine is the comparison |
| `BNGSIM_SENS_FLOOR_LADDER` (21074) | `off` turns off the floor's refresh ladder | off only at `off`, where its siblings use `0` | `test_sensitivity_unresolvable_rows.py::test_ladder_does_not_move_a_model_it_does_not_help`, `::test_event_at_a_sample_time_is_not_applied_early` | typed option, internal: the first test is a standing check that needs the ladder off |
| `BNGSIM_SENS_FLOOR_LADDER_FIRST` (21078) | The ladder's first rung; unset, `ladder_first`, 1e-6 of the span | a number, kept if between 0 and 1 | none | go: its default has a row above |
| `BNGSIM_SENS_FLOOR_LADDER_RATIO` (21094) | The ladder's spacing; unset, `ladder_ratio`, 2 | a number, kept if above 1 | none | go: its default has a row above |

### Read elsewhere

This table covers one file. On the ODE path, others read more:

- `BNGSIM_SUNDIALS_STAGGERED_RESTORE`: read at run time by #1301's patch to the
  fetched CVODES (`third_party/sundials/carry_cvodes_staggered_restore.cmake`).
  `0` takes CVODES's own path, for comparison only;
  `test_sens_staggered_corrector_restore.py::test_the_model_still_reaches_the_upstream_defect`
  sets it. By the rule above it goes, unless that test keeps it.
- `BNGSIM_LAPACK_DENSE`: read in `src/lapack_dense_linsol.cpp`, beside its own
  tuning variables and constants, and set by the parity runners' `lapack`
  combination. It is also a CMake option.
- `BNGSIM_KLU_ORDERING`: read in `include/bngsim/klu_ordering.hpp` whenever a
  KLU solver is made, in the run, the look inside a step and the steady-state
  march. Unset, AMD; `colamd` takes SUNDIALS' default, the one bngsim used before
  #2176. `test_klu_ordering.py` sets it. A user picks an ordering with it, so by
  the rule above it becomes a typed option, public.
- `src/model.cpp` and `src/model_dual.cpp` read `BNGSIM_JAC_DEBUG`,
  `BNGSIM_JAC_NO_SELFCHECK`, `BNGSIM_NO_DUAL_NUMBERS` and the test-only
  `BNGSIM_DUAL_LEADING_TERMS` (issue #2279, set by
  `test_dual_jacobian_leading_term.py`), and `python/bngsim/`
  reads about twenty more, the code generator's among them. Step 4's typed
  configuration will need those counted too.
- `SUNLOGGER_ERROR_FILENAME` is SUNDIALS's own. The file reads it only to put
  CVODE's error log back after #908's hold muted it, and it goes with the hold.

Three `BNGSIM_` names in the file are not environment variables:
`BNGSIM_HAS_KLU` and `BNGSIM_SUNDIALS_CARRIES_1301` are compile definitions set
by `CMakeLists.txt` (the build has KLU; the fetched CVODES carries #1301's
patch), and `BNGSIM_EXPRTK_COMPILE_OPTIONS` is a CMake variable named in a
comment.

## Numbers written inline

The table lists named constants. The file also writes tolerances as bare
numbers, which no name carries and this table does not list: at least 24
relative steps and widths of the form `1e-N·max(abs(x), 1)` (15 difference steps
of 1e-7, 7 widths of 1e-6 and 2 slacks of 1e-9), 28 multiples of ε, and the
golden ratio once more, at line 10646. Phase 3 needs them counted too, since a
bare number is a constant with no name to find it by.

## Keeping it current

#1781's rules ask that no new tuning constant land without its entry here and a
test. A constant of the new engine's files goes under "The new engine's
constants".

`python/tests/test_tolerance_table_ratchet.py` (#2045) holds the table to that
in every PR's suite. It reads every `constexpr` named `k…`, of any type, as
the counts above do, in the integrator's sources, `INTEGRATOR_SOURCES` there: this file, the new engine's
files and `nonneg_clamp.hpp`; and in `fd_jacobian.hpp` from the mend's banner
on, `INTEGRATOR_PARTS` there. It fails on such a constant with no row, or with
a number of rows other than its declarations; on a row that names a test that
does not exist, or that says **pinned** or **reached only** and names none; on
a row whose constant is gone and that is not marked removed; and on a constant
whose row does not say **pinned**, unless it is one of `NOT_YET_PINNED`, those
no run pins. That list shrinks as tests come to pin its constants, and grows
only where a run shows a row's pin is not one, as #2072's did. A
file under `src/` or `include/` that declares such a constant is either one of
the integrator's sources or listed, with why, in `OUTSIDE_THE_INTEGRATOR`. A row
it cannot read fails too.

The pins are measured again with `scripts/tolerance_moves/` (#2072), after a
change to a constant, to the code that reads it or to its tests.
`python/tests/test_tolerance_moves_tool.py` holds the tool to the ratchet's
count of this file, so a new constant fails there until `knobs.py` makes it a
knob and `moves.py` has its values. From the repository's root, with the
measurement build in its own worktree (`knobs.py` rewrites the sources it is
given) and its records in a directory of their own:

```bash
git worktree add ../tune HEAD && python scripts/tolerance_moves/knobs.py ../tune ../tune-state --probes && (cd ../tune && uv sync --extra test)
```

```bash
for n in 1 2 3; do python scripts/tolerance_moves/moves.py baseline ../tune-state ../tune $n; done; python scripts/tolerance_moves/moves.py baseline ../tune-state . plain
```

```bash
for p in A B; do python scripts/tolerance_moves/moves.py run ../tune-state ../tune --phase $p; done; python scripts/tolerance_moves/moves.py confirm ../tune-state ../tune
```

```bash
python scripts/tolerance_moves/moves.py export ../tune-state results.json --commit "$(git rev-parse --short HEAD)" --platform "$(uname -sm)" && python scripts/tolerance_moves/cells.py results.json
```

The last prints each row's verdict and a draft of its cell, and with
`--summary` the counts that "What the table shows" gives. On ten cores a
baseline takes about a quarter of an hour, phase A about six hours, and phase
B, with its walks and the reruns, about two more. To measure only some test files
again, run them through the same steps with a state directory of their own,
give them to `baseline` and to `export --files`, and give that results file to
`cells.py` after the earlier one: it takes their place for those files.

The counts above, of `src/cvode_simulator.cpp`, come from these
commands, run at the repository's root:

```bash
grep -cE 'constexpr[^=;(]*\bk[A-Z][A-Za-z0-9_]*' src/cvode_simulator.cpp
```

```bash
grep -oE 'getenv\("BNGSIM_[A-Z0-9_]+' src/cvode_simulator.cpp | sort -u | wc -l
```

The first counts declarations, so a name declared twice counts twice. The commit
that first declared a constant is the earliest commit, over the file's full
history, whose diff adds a `constexpr` line with its name (add the ` =` that
follows it where a name begins a longer one):

```bash
git log --full-history --no-merges --reverse -G'constexpr.*kName' --format='%h %ad %s' --date=short -- src/cvode_simulator.cpp | head -1
```
