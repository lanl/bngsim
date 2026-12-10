# `codegen_sympy` — analytic Jacobian and sensitivity RHS from the expression tree, against the string translators they replaced

The check behind #2047's oracle (phase 2.6 of
[#1781](https://github.com/lanl/bngsim/issues/1781)). Since #2047 SymPy
translation goes both ways through the shared expression tree
(`bngsim._expr_sympy`, backed by `bngsim._expr_tree` and `bngsim._expr_c`),
`_saturable_jacobian` parses and emits through the same tree without importing
SymPy, and the legacy string preprocessors and SymPy printers
(`_preprocess_exprtk`, `_exprtk_to_sympy`, `sympy_to_exprtk`, `sympy_to_c`,
`_rewrite_logicals`, `_translate_bngl_if_to_piecewise`,
`_coerce_booleans_used_as_numbers`, `_preprocess_derived_expr`) are deleted.
[The expression tree](../../docs/development/expression-tree.md#sympy)
describes both directions.

[`oracle.py`](oracle.py) runs in three phases.

1. **Sweep (`--out`).** For every `.net` and SBML `.xml` model on hand
   (deduplicated by content SHA-256), runs both this checkout and an isolated
   `git archive` export of `--old-ref` (`3c81861a`, `origin/main` before #2047)
   in separate subprocesses. Each side builds the combined C source
   (`generate_combined_from_model(model, emit_output_sens=True)`) and prepares
   the interpreted analytic Jacobian (`model.prepare_analytical_jacobian()`),
   recording every emitted C derivative, every emitted ExprTk derivative,
   whether the combined C source is byte-identical, and whether any differing
   source line is unexplained by the recorded C derivative pairs.
2. **Compile (`--compile`).** Compiles every distinct `(old_c, new_c)`
   derivative pair side by side with `-O2 -ffp-contract=off` and the generated
   C prelude, and evaluates each pair at 32 sampled states (16 moderate, 16
   with IEEE 754 edge values `±0`, `±inf`, `NaN`, subnormals, `±1e300`),
   comparing IEEE 754 doubles bit-for-bit (any `NaN` matching any `NaN`). Runs
   twice: once with `bngsim_max`/`bngsim_min` aliased to `fmax`/`fmin` (the
   refactor alone), and once as printed (isolating #660's intentional NaN /
   signed-zero parity change for `min`/`max`). Also converts changed ExprTk
   derivative pairs to C through `_expr_tree` + `_expr_c` and checks them the
   same way.
3. **Central-difference check (`--fd`).** Compiles each differentiated model's
   generated combined C source with an appended C driver that calls
   `bngsim_codegen_rhs`, `bngsim_codegen_jac` (or extracts `J[:, j]` from
   `bngsim_codegen_sens_rhs(yS = e_j) - bngsim_codegen_sens_rhs(yS = 0)`), and
   `bngsim_codegen_sens_rhs(yS = 0)` at a positive probe state, checking every
   analytic `J[i, j]` and `df/dp[i, k]` entry against central finite
   differences of `bngsim_codegen_rhs`.

A positive control (`BNGSIM_CODEGEN_SYMPY_ORACLE_CONTROL=1`, which drops unary
`-` / flips binary `-` to `+` in `_expr_sympy.from_sympy`) on the first 40
`rr_parity` models produces **5,061** value differences in `--compile` and
**89** `df/dp` mismatches in `--fd` (against 0 on the real code).

## Running it

```bash
.venv/bin/python parity_checks/codegen_sympy/oracle.py --out runs/codegen_sympy.jsonl --workers 12 \
    --net tests/data --net benchmarks/models --net benchmarks/suites --net parity_checks \
    --sbml parity_checks/rr_parity/models --sbml tests/data
.venv/bin/python parity_checks/codegen_sympy/oracle.py --compile runs/codegen_sympy.jsonl --workers 12
.venv/bin/python parity_checks/codegen_sympy/oracle.py --fd runs/codegen_sympy.jsonl --workers 12
.venv/bin/python parity_checks/codegen_sympy/oracle.py --summary runs/codegen_sympy.jsonl
```

## The last run

2026-12-09, #2047's branch (`refactor/2047-sympy-from-tree`) against
`origin/main` at `3c81861a`, on macOS arm64 (Apple clang), over the directories
under [Running it](#running-it) (fresh `_bngsim_core` built at `3c81861a2687`).

- **Files:** 2,516 unique models (1,189 `.net`, 1,327 SBML `.xml`). 2,483
  loaded and built both ways; the loader refused 32 before differentiation; 1
  huge SBML model (`MODEL1112110002`) timed out at 180 s under 12-worker load.
- **Alignment and outcomes:** 2,475 of 2,483 models aligned one-to-one on every
  C and ExprTk derivative call. Of the 8 non-aligned models, 7 hit the 60 s
  derivation time budget under 12-worker contention (on 6 of the 7, the new
  tree path completed *more* derivatives before the budget expired, including
  `BIOMD0000000496` and `BIOMD0000000497` succeeding on `has_sens` where old
  timed out; the one reverse case, `BIOMD0000000628`, returns `has_sens = True`
  when run solo), and 1 (`SIR_v4.bngl.net`) aligned 32/32 on C derivatives and
  emitted 8 extra diagnostic condition strings in `_nonfinite_value_note`.
- **Declines:** 0 new declines anywhere in the corpus (`old_only = 0`,
  `new_only = 0`, `both = 8` C / `2` ExprTk).
- **Sources:** 2,482 compared; **568 byte-identical** combined C sources.
  Across all 2,475 aligned models, 294,356 lines differed and **0 lines were
  unexplained** by the recorded C derivative pairs.
- **Derivatives:** 477,747 aligned C derivatives (211,192 identical, 158,227
  distinct differing pairs) and 69,640 aligned ExprTk derivatives (6,279
  identical).
- **Compile & bit-identity:** all 173,063 distinct pairs across 433 batches
  compiled cleanly (**0 compile failures**, **0 batch errors**). Across the
  158,227 aligned differing pairs (5,063,264 sampled evaluations), **157,706
  pairs (99.67%) were bit-identical at all 32 states** (including edge states).
  The remaining 521 pairs (1,575 evaluations) differed only where the old C
  printers dropped brackets around a division/product factor on the right of
  `*` (`a*b/c` vs `a*(b/c)` and `a*b*c` vs `a*(b*c)`), producing 1-ULP
  rounding differences or edge-state `0 * inf` ordering differences; **0
  aligned pairs had any tame-state difference with `rel > 1e-9` and
  `abs > 1e-12`**.
- **Central-difference check:** 1,754 differentiated models verified (241
  skipped for `>80` species, `tfun`/`rateOf`, or no dense C Jacobian/sens RHS;
  **0 errors**): **678,861** Jacobian entries and **352,241** `df/dp` entries
  checked (1,031,102 total). 1,731 of 1,754 models (98.7%) had 0 mismatches;
  every remaining mismatch was finite-difference cancellation/underflow on
  steep scales (`10^9`, `exp(37 - T)`, `exp(-1000)`) or discrete `floor`
  steps, all verified identical to `origin/main`.
- **Positive control:** 40 `rr_parity` models with
  `BNGSIM_CODEGEN_SYMPY_ORACLE_CONTROL=1`: 5,061 compile value differences and
  89 `df/dp` central-difference mismatches.
