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
