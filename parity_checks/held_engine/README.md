# `held_engine`: the held engine against today's engine on the corpora

Phase 3.5 of [#1781](https://github.com/lanl/bngsim/issues/1781)
([#2052](https://github.com/lanl/bngsim/issues/2052)).
`Simulator(model, switches="held")` runs a model on the held engine
([held engine](../../docs/development/held-engine.md)): a run loop that holds each
switch's branch between the crossings the schedule gives and stops on each one.
`corpus.py` runs every model we have on both engines. A model with no switch must
give today's run to the bit, rows and solver counts alike. A model with time
switches is compared to tolerance. A model the held engine refuses is counted by
its code. The check is in no CI leg: `python/tests/test_held_engine.py` holds
the same bit identity on a model per code path on every pull request.

## Running it

```bash
uv run --no-sync python parity_checks/held_engine/corpus.py --net ~/.cache/bngsim/networks --net tests/data --net parity_checks/bng_parity/.sources_cache --net parity_checks/fd_sens/models --sbml benchmarks/suites/biomodels/data/sbml_downloads --sbml tests/data --workers 6 --out runs/held_engine_corpus.jsonl
```

Each model is run from its start over (0, 10) at 21 points, with the default
tolerances and a 60 s limit, on a freshly loaded model for each engine. Each
model runs in a process of its own, so one that fails to load or crashes is a
row, not the end of the run. `--summary FILE` reads a saved report again.

`--live-only` runs today's engine alone, so it can run on a build without the
held engine. Run it on `main`, then summarize this branch's report with
`--against` that report: a model whose run on today's engine moved is a failure.

## Results

Run on 2026-12-11 on this branch at `97c4208d`, with `--against` a
`--live-only` report of `main` at `b0baa205`, on an Apple M4 Max:

```
4813 files; 211 did not load or crashed (1 crashed or timed out)
727 refused by the held engine: held.state_switch 307, held.clock_switch 228, held.event 192
3447 models with no switch ran on both: 3445 to the bit, 2 differ
403 models with time switches ran on both: 322 to the bit; the rest differ by at most 1 relatively
failed on the held engine alone: 0; on today's alone: 0
steps over the switched models: today's 166457, held 156333
today's engine against the other report: 4813 in both, 0 moved
crashed or timed out: 1
```

**Today's engine did not move.** On all 4,813 files, today's engine on this
branch gives `main`'s run to the bit, its rows, outputs and solver counts
alike, or fails as `main` does. The setup, rows and teardown the two engines
share were moved out of the warm run, and the move changed nothing.

**Models with no switch.** 3,445 of 3,447 give today's run to the bit. The two
that differ have no switch, but have Gaussian pulses in their assignment rules:
one in BIOMD0000000381, five in MODEL1006230045. The crossing schedule (#2050)
finds them in the inlined right-hand side, and the held engine stops on each
pulse's centre and restarts there (#1286). Today's pulse pass reads the rate
laws' own text and finds none, so today's engine steps through them. Both
engines come within the same distance of a reference run at rtol 1e-11, atol
1e-14: 8.4e-7 and 3.5e-8 of each species' largest value, and the two engines'
reference runs agree to 3e-11.

**Models with time switches.** 322 of 403 give today's run to the bit. The
largest relative gap above, 1, is between two values near zero (1.7e-6 apart
in BIOMD0000000664). Each of the other 81 was run again on both engines at
rtol 1e-11, atol 1e-14:

- 79 agree with today's engine to 4.3e-9 of each species' largest value (median
  2e-11): the gap at the default tolerances is the tolerance's. Against the
  reference at the default tolerances, the held engine is closer on 47 of them,
  farther on 18 (by at most 2.3 times, 1.8e-7 against 7.6e-8 in
  BIOMD0000000476), and the same on 14.
- 2, BIOMD0000000268 and BIOMD0000000674, differ on their last row alone. Their
  switch `daytime <= 10` crosses on the run's end, t = 10. That row reports the
  side after the crossing on the held engine (contract D1 (a)), and the side
  the condition gives at 10 on today's engine.

**Models that did not run.** 210 fail to load, on both engines. One,
`e7_e6d90967….net` (188,000 lines), took longer than the 600 s limit; today's
engine alone on `main` takes longer than 1,200 s. 25 more fail on both engines.
In one of them, `m_d4c35c33….net`, today's engine fails with a CVODES flag, and
the held engine refuses the run by name with `solver.branch_not_finite`
(contract D8).

**What the corpus found.** Earlier runs of this check found three held runs that
were wrong or refused, each fixed in this pull request with a test:
- MODEL1708310001's dose window was read on a whole day, where it is off, and
  held off for the whole run.
- BIOMD0000000527's run to the end of its rate's last piece was refused.
- The held engine did not restart at a smooth pulse's stop, which today's engine
  does.
