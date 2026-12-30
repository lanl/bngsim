# `held_engine`: the held engine against the previous engine on the corpora

Phase 3.5 of [#1781](https://github.com/lanl/bngsim/issues/1781)
([#2052](https://github.com/lanl/bngsim/issues/2052)).
`Simulator(model, switches="held")` runs a model on the held engine
([held engine](../../docs/development/held-engine.md)): a run loop that holds each
switch's branch between the crossings the schedule gives and stops on each one.
`corpus.py` runs every model we have on both engines. A model with no switch must
give the previous engine's run to the bit, rows and solver counts alike. A model with time
switches is compared to tolerance. A model the held engine refuses is counted by
its code. The check is in no CI leg: `python/tests/test_held_engine.py` holds
the same bit identity on a model per code path on every pull request.

[`bit_identity.py`](#did-a-change-move-a-run) is for a change to the held engine
itself: it says whether the change moved any held run, by a single bit.

[`d10-judgement/REPORT.md`](d10-judgement/REPORT.md) is the verdict on the finished
engine ([#2059](https://github.com/lanl/bngsim/issues/2059)): how it does against the
previous engine on each point the integrator contract asks about. See
[below](#is-the-held-engine-good-enough).

## Running it

```bash
uv run --no-sync python parity_checks/held_engine/corpus.py --net ~/.cache/bngsim/networks --net tests/data --net parity_checks/bng_parity/.sources_cache --net parity_checks/fd_sens/models --sbml benchmarks/suites/biomodels/data/sbml_downloads --sbml tests/data --workers 6 --out runs/held_engine_corpus.jsonl
```

Each model is run from its start over (0, 10) at 21 points, with the default
tolerances and a 60 s limit, on a freshly loaded model for each engine. Each
model runs in a process of its own, so one that fails to load or crashes is a
row, not the end of the run. `--summary FILE` reads a saved report again.

`--live-only` runs the previous engine alone, so it can run on a build without the
held engine. Run it on `main`, then summarize this branch's report with
`--against` that report: a model whose run on the previous engine moved is a failure.

`--sens 4` makes each run a forward-sensitivity run, with columns for the
model's first four parameters it does not make itself and its first two
species' initial values. The digests then hold the columns, and a row whose
engines differ keeps the largest relative gap between their columns. Give it to
the `--live-only` run on `main` too.

## Results: plain runs

Run on 2026-12-11 at `97c4208d` (PR #2308), with `--against` a
`--live-only` report of `main` at `b0baa205`, on an Apple M4 Max:

```
4813 files; 211 did not load or crashed (1 crashed or timed out)
727 refused by the held engine: held.state_switch 307, held.clock_switch 228, held.event 192
3447 models with no switch ran on both: 3445 to the bit, 2 differ
403 models with time switches ran on both: 322 to the bit; the rest differ by at most 1 relatively
failed on the held engine alone: 0; on the previous engine's alone: 0
steps over the switched models: the previous engine's 166457, held 156333
the previous engine against the other report: 4813 in both, 0 moved
crashed or timed out: 1
```

**The previous engine did not move.** On all 4,813 files, the previous engine on this
branch gives `main`'s run to the bit, its rows, outputs and solver counts
alike, or fails as `main` does. The setup, rows and teardown the two engines
share were moved out of the warm run, and the move changed nothing.

**Models with no switch.** 3,445 of 3,447 give the previous engine's run to the bit. The two
that differ have no switch, but have Gaussian pulses in their assignment rules:
one in BIOMD0000000381, five in MODEL1006230045. The crossing schedule (#2050)
finds them in the inlined right-hand side, and the held engine stops on each
pulse's centre and restarts there (#1286). The previous engine's pulse pass reads the rate
laws' own text and finds none, so the previous engine steps through them. Both
engines come within the same distance of a reference run at rtol 1e-11, atol
1e-14: 8.4e-7 and 3.5e-8 of each species' largest value, and the two engines'
reference runs agree to 3e-11.

**Models with time switches.** 322 of 403 give the previous engine's run to the bit. The
largest relative gap above, 1, is between two values near zero (1.7e-6 apart
in BIOMD0000000664). Each of the other 81 was run again on both engines at
rtol 1e-11, atol 1e-14:

- 79 agree with the previous engine to 4.3e-9 of each species' largest value (median
  2e-11): the gap at the default tolerances is the tolerance's. Against the
  reference at the default tolerances, the held engine is closer on 47 of them,
  farther on 18 (by at most 2.3 times, 1.8e-7 against 7.6e-8 in
  BIOMD0000000476), and the same on 14.
- 2, BIOMD0000000268 and BIOMD0000000674, differ on their last row alone. Their
  switch `daytime <= 10` crosses on the run's end, t = 10. That row reported the
  side after the crossing on the held engine (contract D1 (a)), and the side
  the condition gives at 10 on the previous engine. Since D1's revision for #2056
  both read the condition's side.

**Models that did not run.** 210 fail to load, on both engines. One,
`e7_e6d90967….net` (188,000 lines), took longer than the 600 s limit; the previous
engine alone on `main` takes longer than 1,200 s. 25 more fail on both engines.
In one of them, `m_d4c35c33….net`, the previous engine fails with a CVODES flag, and
the held engine refuses the run by name with `solver.branch_not_finite`
(contract D8).

**What the corpus found.** Earlier runs of this check found three held runs that
were wrong or refused, each fixed in PR #2308 with a test:
- MODEL1708310001's dose window was read on a whole day, where it is off, and
  held off for the whole run.
- BIOMD0000000527's run to the end of its rate's last piece was refused.
- The held engine did not restart at a smooth pulse's stop, which the previous engine
  does.

## Results: runs with columns

Run on 2026-12-12 at `3884fd8e` (#2052's columns) with `--sens 4`, with
`--against` a `--live-only --sens 4` report of `main` at `06264528`, on an
Apple M4 Max:

```
4820 files; 217 did not load or crashed (1 crashed or timed out)
727 refused by the held engine: held.state_switch 307, held.clock_switch 228, held.event 192
3281 models with no switch ran on both: 3279 to the bit, 2 differ
248 models with time switches ran on both: 188 to the bit; the rest differ by at most 1.16 relatively
failed on the held engine alone: 4; on the previous engine's alone: 129
steps over the switched models: the previous engine's 148702, held 147768
the previous engine against the other report: 4820 in both, 2 moved
crashed or timed out: 1
```

**The previous engine did not move.** The two models counted as moved,
`e6_1_318fc512….net` and `e6_da670753….net`, ran past the 60 s run limit on
`main` while the machine was loaded; run alone on `main`, each gives this
branch's digest. On the other 4,818 files the previous engine gives `main`'s run, its
columns included, to the bit, or fails as `main` does. MODEL1112110002 is past
the 600 s limit on both.

**Models with no switch.** 3,279 of 3,281 give the previous engine's columns to the bit. The
two that differ are the two above with Gaussian pulses, BIOMD0000000381 and
MODEL1006230045.

**Models with time switches.** 188 of 248 give the previous engine's columns to the bit. The
largest relative gap above is between values near zero (2e-7 apart in
BIOMD0000000859). Each of the other 60 was run again on both engines at rtol
1e-10, atol 1e-14, and each column was compared with central differences of
the previous engine's plain runs. A gap below is in the column scaled by its parameter's
value, as a share of the species' largest value.

- 45 agree with the previous engine's columns to 1e-6 (43 to 1e-8), BIOMD0000000578 to
  1.2e-6, and BIOMD0000000165 to 1.1e-12 in every entry (its scaled gap is
  2e-15 on a species that stays at 0).
- 8 hold NaN in the same entries on both engines, every row of one to three
  species' columns (BIOMD0000000678's `stimulus`, for one), and agree to 2.2e-8
  elsewhere. Two of them, BIOMD0000000268 and BIOMD0000000674, also differ on
  their last row by D1 (a), as in the plain runs (since #2056, no longer).
- 2, BIOMD0000000162 and BIOMD0000001025, fail on the previous engine at the tight
  tolerances (an error test failure, and a stall at t = 9.3); the held engine
  runs them, within 1.6e-5 and 1.2e-5 of the central differences.
- MODEL7908934508 is near a pole of its rate law. The engines agree as the
  tolerance tightens, and the held engine sooner: at rtol 1e-8 its columns are
  within 5.7e-6 of its own run at 1e-12, and the previous engine's within 4.7e-4.
- 2, `close_time_dd4e5340….net` and `v_1.1_time_lt_0_d77caf9c….net`, are wrong
  on the held engine. Their pulse ends as `s·(1−s)^0.1`, so the right-hand side
  of the columns of `on` and `D` is infinite at the pulse's end, though the
  columns are finite. The previous engine gives them within its tolerance: at rtol
  1e-10 they are within 2e-8 of its own run at 1e-12, and they agree with
  central differences on every row after the pulse's end. The held engine's are
  about 0.09 off from the pulse's end on, 13% of the column of `on` there, at
  rtol 1e-6 and, in `close_time`, at 1e-8; in `v_1.1_time_lt_0` with the columns
  of `on` and `D` alone it stops with `solver.stalled` at 1e-8, and in both at
  1e-10. Central differences are no reference on the row at the pulse's end
  itself, where they miss by half the column. Since #2054 the held engine
  carries these columns across the pulse's end in a frame that moves with it,
  as the previous engine does: `close_time`'s columns are the previous engine's to the bit, and
  `v_1.1_time_lt_0`'s are within 1.4e-6 of the previous engine's relatively.

**Columns the previous engine refuses.** The previous engine refuses the initial-value
columns of 129 models: codegen declines their analytic sensitivity right-hand
side for a switch in a rate law, and CVODES' difference quotient has no
parameter to move for an initial value. On the held engine each switch is a
branch slot, the analytic right-hand side is built, and the columns run. At rtol 1e-10 they agree with central differences to a
median of 1.7e-6, and 125 of them to 1e-4. Of the other four, three are the
differences' error: with a relative step of 1e-2, MODEL1708310001's
differences agree with its columns to 3e-6, and smaller steps, which put a
crossing of its dose window between the two runs, scatter around them;
BIOMD0000000083's agree to 3e-6 at a step of 1e-3; MODEL1005050000's column is
0, and the differences are noise around 0 that does not settle as the step
shrinks. In the fourth, `rint_47686fbc….net`, each parameter sits on a rounding tie (`rint(-2.5)`): the column there has no
derivative, and the held engine gives 0, as both engines do for an `if` of
parameters on its threshold.

**Models the held engine alone fails on.** All four are refused by name:
- `m_sw_6e5bf297….net`, for the column of `hh` alone: its switch time is
  `t0 + d·x^hh` with x = 0, whose derivative in `hh` is the NaN
  `0^hh·ln 0`. The previous engine gives that column, 0, and the columns of `t0`
  and `x` agree with the previous engine's to 3e-11.
- `var_A_literal_distinct_b2cf6033….net`, `var_A_literal_shared_3e8084ad….net`
  and `var_B_periodic_tau_79b43e2e….net`, with `solver.branch_not_finite`.
  Their pulse starts at its switch as `((t − on)/D)^0.1`, so the right-hand side
  of the switch time's column is infinite there, though the column is finite.
  The previous engine gives those columns within its tolerance: at the default
  tolerances `var_A_literal_distinct`'s are within 7e-6 of its own run at rtol
  1e-12, and they agree with central differences away from the rows on a
  pulse's start or end, where the differences miss by as much as half the
  column. Since #2054 the held engine runs all three, with the same frame:
  `var_B_periodic_tau`'s columns are the previous engine's to the bit, and the two
  `var_A_literal` models' are within 8.3e-7 of the previous engine's relatively.

**What the corpus found.** A run of this check before review, at `45e47e69`,
gave 16 more models whose columns differed from the previous engine's: a derived parameter
whose expression switches on parameters alone (`T0 = if(p > 0, …)`,
`max(kf*CR2tot, …)`, or BioNetGen's `if(1 > 0, …)` for a local function) was
pinned to the value carried over it. Fixed in this pull request with tests; all 16 now give the previous engine's columns to the bit.

## Is the held engine good enough?

The integrator contract says what the held engine has to do before it can replace the
previous engine (its decision D10, "How phase 3 is judged against this record"). The
report in [`d10-judgement/`](d10-judgement/REPORT.md) takes those items one by one. It
is written by `d10_judgement.py` from the data files beside it, and
`parity_checks/tests/test_held_d10_judgement.py` checks that the two agree.

`points.jsonl` and `records.json` come from two records of the
[discontinuity suite](../discontinuity/README.md), one per engine, on one machine and
one set of draws. Each was made in two parts: the points in
[`slow.keys`](d10-judgement/slow.keys) on the first 24 draws, and the others on all
480. That took 75 to 110 minutes per engine on 12 workers. This is the first part for
the held engine:

```bash
uv run --no-sync python parity_checks/discontinuity/discontinuity_draws.py record --set runs1915 --draws 0:24 --keys-from parity_checks/held_engine/d10-judgement/slow.keys --workers 12 --sim-option switches=held runs/held
```

The second part takes `--draws 0:480` and a file with the other keys. Without
`--sim-option` the same commands record the previous engine. The docstring of
`d10_judgement.py` has the steps from the records to the report. The other data files
were written by hand from the checks that the report describes, but for `timing.jsonl`,
the times of repeated runs, which `repeated_runs.py` writes:

```bash
uv run --no-sync python parity_checks/held_engine/repeated_runs.py ~/.cache/bngsim/networks benchmarks/suites/biomodels/data/sbml_downloads --models parity_checks/held_engine/d10-judgement/timing.jsonl --out runs/timing.jsonl
```

It takes the models that the record had before, one at a time. Run it with nothing else
going on.

## Did a change move a run?

`bit_identity.py` ([#2428](https://github.com/lanl/bngsim/issues/2428)) writes down what
every held run gives, to the last bit, and compares two such records. It is for a change
that moves code and may not move a number. Make one record in a checkout of `main` and
one in the checkout with the change, each with its own build of bngsim, on the same
machine and with the same options:

```bash
uv run --no-sync python parity_checks/held_engine/bit_identity.py record runs/before --tests --suite
```

```bash
uv run --no-sync python parity_checks/held_engine/bit_identity.py compare ../main/runs/before runs/after
```

`--tests` runs the tests of the held engine and `--suite` the discontinuity suite. The
two give about 23,000 runs and take under a minute with `--workers 6` once their code is
compiled. `--others` runs the other test files that have an event or a switch, about 390 of
them, in five or six minutes. They reach parts of the engine that its own tests do not,
among them much of the code that fires events.

`--net DIR` and `--sbml DIR` add the models under a directory, plain and with columns.
With the directories above that is 9,000 more runs in six or seven minutes. The first
time it compiles every model, so do not start two at once. A directory with no model in
it is an error. The few runs that a test starts in another process are not recorded.

Each run is matched by the test, case or model it belongs to. What is compared: every
array, name and solver counter of the result, or the error with its message; what the
model carries to its next run, waiting events and sensitivities included; what the caller
gets, the `Result` with its notices or the error, and the caller's own model; each part
of the plan; and, for each replan, what the engine asked and what it was told. A
simulator that the held engine refuses to build is recorded with its message. A run that
is gone or extra counts as a difference. A test or model that only the second checkout
has does not, and neither does a run that hit its time limit in both.

Two records of different sets of runs are refused, and so is one whose recording did
not end. A recording ends without a record where a test file could not be read, a test
took its process with it, or the recorder met something it cannot read. A test of
`--tests` or `--others` that failed in one of the two is reported as a problem, since its later runs
may be missing.

A change that adds a field to the plan, or renames one, shows up as a difference in that
field alone. `--ignore plan.roots.reads_slots` leaves it out, and the report says so. For
a change that is meant to move some runs, give `--arrays` to both `record` commands:
`compare` then lists the runs that moved, the largest gap first.

The recorder (`held_recorder.py`) hooks `HeldSimulator`, `HeldEngine.run_core` and the
call it makes into C++, `run_held`. If one of them changes its name or its arguments,
change it there too. `python/tests/test_held_bit_identity.py` checks that a difference of
one bit in each part of a run is seen.
