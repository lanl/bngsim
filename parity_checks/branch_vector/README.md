# `branch_vector`: the held copy against the suite's specs and the corpora

Phase 3.4 of [#1781](https://github.com/lanl/bngsim/issues/1781)
([#2051](https://github.com/lanl/bngsim/issues/2051)). `bngsim._held` builds a
copy of a model whose switches read a branch vector `b` instead of comparing the
live state ([held branches](../../docs/development/held-branches.md)). These two
checks ask whether that copy is right: `oracle.py` against the discontinuity
suite's specs, and `corpus.py` against the previous engine's right-hand side on every model we
have. Neither is in a CI leg; `python/tests/test_held_branches.py` runs the
oracle on five cases on every pull request.

## Running them

```bash
uv run --no-sync python parity_checks/branch_vector/oracle.py --json runs/branch_vector_oracle.jsonl
```

Add `--case NAME` (repeatable) to run some cases only. It takes about five
minutes on a Mac and 0.3 GB.

```bash
uv run --no-sync python parity_checks/branch_vector/corpus.py --net ~/.cache/bngsim/networks --net tests/data --net parity_checks/bng_parity/.sources_cache --net parity_checks/fd_sens/models --sbml benchmarks/suites/biomodels/data/sbml_downloads --sbml tests/data --workers 6 --out runs/branch_vector_corpus.jsonl
```

`--summary FILE` reads a saved report again. Each model runs in a process of its
own, so one that fails to load or crashes is a row, not the end of the run.
`--suite` adds the discontinuity suite's cases, spec or not.

## `oracle.py`: the held copy against the suite's specs

Each case of `parity_checks/discontinuity` with a spec carries its model written
by hand, with its branch variables explicit: the flows on each side of each
surface, and the surfaces as residuals (`_case.Spec`). For every row the suite's
spec check reads, at the row's values and again at values moved as that check
moves them (`_sweep.spec_settings`), the oracle reads the held copy at the states
a plain run passes through (`_sweep.spec_states`: a state either side of every
crossing the reference gives, and one between each pair).

A run that stops at a surface, a drain, never puts a state past it. So each
surface that reads one of the spec's states is also read from states reflected
across it: the three nearest the surface and five spread over the rest
("mirrored").

At each state on its own side of every surface, `b` is filled from the previous engine's
comparisons there, and the oracle checks:

- **the previous engine** (`today` in the report): the held copy's flows are the previous engine's, bit for bit;
- **spec**: they are the spec's on the branches the state's own signs give
  (relative 1e-9, `_sweep.SPEC_RTOL_MATCH`);
- **c**: generated C, built with `-ffp-contract=off` as `bngsim._codegen` builds
  it, gives the interpreter's flows bit for bit. Where it does not, the previous engine's
  model, its own C and its own interpreter, are read at the same state; a
  difference they show too, value for value, is counted as **c_as_today**. The
  13 such states are the Gaussian pulse cases, where ExprTk evaluates
  `0.5*kx/(w*sqrt(pi))`, which reads no switch, one ulp from C;
- **jacobian**, **sensitivity**: the generated analytic Jacobian, and the
  generated sensitivity right-hand side (its state part and its column for each
  spec parameter), against central differences of the generated right-hand
  side. **interpreter_jacobian** does the same for the interpreter's analytic
  Jacobian where it is complete. These are read only where every residual is at
  least 1e-4 of the largest state from 0, so no difference straddles a surface.

A central difference agrees at one of four steps (1e-9, 1e-7, 1e-5, 1e-3) or not
at all: rounding falls as 1/h and truncation grows as h². The rounding of each
entry is measured, not assumed: the right-hand side is read at perturbations of
16 to 65,536 ulps, and what is left after the derivative's share is that entry's
noise. An entry agrees where its error is within 1e-6 of the derivative plus
eight times its noise over the step. With every derivative scaled by 1 + 1e-4,
all 71 cases fail: the sensitivity check passes at 1,156 of the 83,604 states it
passes unscaled, and the Jacobian check at 47,062, of which 46,840 are states
whose Jacobian is 0 (flows constant between surfaces, as in `joint_pair`), which
no scaling moves.

**Past a surface.** For each pair of states either side of a crossing (each pair
of consecutive states, and each state and its reflection), the branches of each
are read at the other. Where the slot holds a side the switch table marks as not
finite past its surface (contract D8), the oracle puts the spec's state on the
surface by moving the one species its residual reads, and reads the spec there:
the held copy must give that ("clamped"), or, where the spec is not finite there
either, refuse by name with `solver.branch_not_finite` ("refused"). Elsewhere
the held branch is read where the state is ("past"). C and the derivatives are
checked there as at the states above.

Generated C reads a table through a callback the engine passes in, so the
oracle passes one that reads a table as `TableFunction::evaluate_at` does.

What it does not read: a spec surface on more than one species past it (none of
the suite's marked surfaces is; `test_held_branches.py` checks the projection);
cases with no spec (`floor_state`, `mod_state`, `graze_exact`, `zeno_time`,
`state_event_tie`, `surface_event`, `joint_corner`, `many_switches_*`,
`steady_slide`, `steady_slide_newton`, `zeno_state`), which `corpus.py --suite`
reads against the previous engine's right-hand side; and nothing that moves `b`, which no
engine does yet (#2052).

## `corpus.py`: the held copy against the previous engine's right-hand side

For every `.net` and SBML file under the directories given, the check builds the
model's held copy and reads it at ten states: the model's start and nine drawn
about it (a species at 0, at a small value, or at its start times a lognormal
factor; time at 0, near or far), seeded by the file's name. At each it fills `b`
from the previous engine's comparisons and compares the held copy's right-hand side with
the previous engine's, bit for bit, NaN matching NaN and the sign of 0 counted.

With `--suite`, each of the discontinuity suite's cases is read the same way at
its first six parameter rows, at the 401 states a plain run passes through
(rtol 1e-8, 20 s), or at its start alone where that run fails.

## Results

Oracle, 2026-12-11: 71 cases, 0 problems.

| count | states |
|---|---:|
| states read (plain run) | 55,480 |
| states read (reflected) | 7,830 |
| flows equal the previous engine's | 63,310 |
| flows equal the spec's | 88,036 |
| past a surface, held branch read | 24,726 |
| of which read at the surface (D8) | 801 |
| refused by name (D8) | 104 |
| generated C equal to the interpreter | 88,023 |
| generated C one ulp off, as the previous engine's own (`c_as_today`) | 13 |
| generated Jacobian equal to its central difference | 83,604 |
| generated sensitivity right-hand side equal to its central difference | 83,604 |
| interpreter's Jacobian equal to its central difference | 23,037 |

#2046's cases with a spec run here, the drains among them: `guard_sqrt`,
`clamp_sqrt`, `abs_sqrt`, `guard_pow`, `clamp_pow` and `abs_pow` read their held
branch at the surface, and `log_surface` is refused there. So is
`counter_onset_sbml` where its exponent is below 0: its `((Tc - on)/D)^(a - 1)`
is read at the surface for `a` = 1.2 and refused for `a` moved to 0.996.

Corpus, 2026-12-11: 4,813 files. 210 do not load, on main as on this branch (SBML
files that are BioNetGen's XML, parameters with no value). 967 models hold
switches, 17,117 slots in all, and every one's held copy was built. At 9,670
states no model's held right-hand side differs from the previous engine's. 208 models hold a
branch D8 reads at the surface or refuses. By construct: comparisons in 724
models, `max` in 113, tables in 109, `min` 61, `abs` 42, `floor` 38, `rint` 32,
`ceil` 13, a value read as a truth value 5, `clamp` 4. The slowest copy took
2.0 s to build (MODEL1006230090).

Suite (`--suite`), 2026-12-11: 102 cases, 92 of which hold switches (3,472 slots),
and every held copy was built. At 129,954 states no case's held right-hand side
differs from the previous engine's, `floor_state` and `mod_state` among them. 30 rows' runs
failed (slides that stall, the Zeno cases, `many_switches_3000` past 20 s) and
were read at their start alone.
