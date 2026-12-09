# `codegen_jax` — the JAX RHS from the expression tree, against the interpreter

The check behind #1920's oracle (phase 2.3 of
[#1781](https://github.com/lanl/bngsim/issues/1781)). Since #1920 the JAX
right-hand side prints every model function body from the expression tree
(`bngsim._expr_jax.to_jax`), and the string translator (`_translate_expr_jax`)
is deleted.

[`oracle.py`](oracle.py) runs each unique corpus file in its own process with a
time limit, loads it, calls `generate_jax_rhs(model)`, and for every model the
JAX path accepts, checks both `check_rhs_against_engine(model, rhs)` and
`jax.jit(rhs)` at sampled states against `model.rhs(y, t)`.

## Running it

```bash
.venv/bin/python parity_checks/codegen_jax/oracle.py --out runs/codegen_jax.jsonl --workers 6 \
    --net ~/.cache/bngsim/networks --net tests/data --net benchmarks/models --net parity_checks \
    --sbml parity_checks/rr_parity/models --sbml tests/data
.venv/bin/python parity_checks/codegen_jax/oracle.py --summary runs/codegen_jax.jsonl
```

## The last run

2026-12-09, #1920's branch across the tracked and local corpora (`~/.cache/bngsim/networks`, `tests/data`, `benchmarks/models`, `parity_checks`, `parity_checks/rr_parity/models`):

- **Files:** 3,475 unique by SHA-256 (2,004 `.net`, 1,471 SBML).
- **Pass:** 1,884 accepted by `generate_jax_rhs` and matching `Model.rhs` at all sampled states (eager and `jax.jit` up to 200 reactions).
- **Declined:** 1,407 refused by name (`UsageError` — SBML species-by-name/compartments, `%`, unmapped functions).
- **Load error:** 180 refused by the loader before JAX saw them.
- **Timeout:** 4 large models exceeded the 30 s per-model limit.
- **Mismatches / errors:** 0.
