# `crossing_schedule` — the crossing schedule against the previous engine's code and the discontinuity suite

The check behind #2050 (phase 3.3 of
[#1781](https://github.com/lanl/bngsim/issues/1781)).
`bngsim._crossing_schedule` works out once per model from `bngsim._switch_table`
the crossing times `T(p)` and sensitivities `∂T/∂p` and `∂T/∂x_i` of every time
and counter-clock switch as `#1918` expression trees, plus smooth-pulse stops
(#1286, #2007), contract D11 bracketed numerical solves and `root_on_t`
fallbacks, and per-event schedule invalidation maps (`event_moves`) for phase
3.9 (#2056). See [the crossing schedule](../../docs/development/crossing-schedule.md)
for the design.

## What `oracle.py` checks

For every model file (or discontinuity-suite case), [`oracle.py`](oracle.py)
prints the compiled core's provenance (`bngsim._build_provenance.print_identity`),
builds `crossing_schedule(model)` once, evaluates it on `(t_start, t_end]`, and
checks five properties:

1. **Zero SymPy.** Neither building nor evaluating the schedule may import
   `sympy` (`"sympy" not in sys.modules` before and after).
2. **Both emitters.** Every tree in `schedule.all_trees()` must print cleanly
   through `bngsim._expr_c.to_c` (compiled C path) and compile/evaluate through
   `bngsim._expr_engine.to_engine` and `bngsim._expr_tree.to_exprtk` in C++
   ExprTk (interpreted path). A table function that feeds a clock is given a
   stand-in in the C check of that clock's rate: the schedule evaluates the
   rate in ExprTk only and leaves a switch on the clock to a root. A table in
   any other tree is an error.
3. **Stop times against the previous engine's code.** Compares the schedule's evaluated
   crossing and smooth-pulse times against the previous engine's `crossings_with_periodic`,
   `table_function_stops`, and `smooth_pulse_stops`, counting exact IEEE-754
   bit-matches, ulp-level rounding differences, and classifying every extra or
   absent stop by cause.
4. **Sensitivities `∂T/∂p`.** Compares `total_derivs` against the previous engine's
   `compute_switch_time_sens` on every crossing the previous engine computes (reconstructing
   the previous engine's full `dT/dp = ∂threshold/∂p − s_clock(t*)` on unit-rate clocks where
   the previous engine leaves `−s_clock(t*)` to the C++ engine), and on `--suite` also runs an
   independent central finite-difference check of `schedule.evaluate` on every
   case's crossings (including D7 clocks, D11 numerical solves, and periodic
   switches that the previous engine refuses or leaves to state roots).
5. **Against the discontinuity suite's `Switch.reads` (`--suite`).** Lists every
   clock switch that the suite declares `state` and the schedule takes under
   contract D7 as an expected difference rather than a wrong declaration.

## Running

```bash
# Discontinuity suite (102 cases)
uv run --no-sync python parity_checks/crossing_schedule/oracle.py --suite

# Full workspace corpus (.net and SBML .xml)
uv run --no-sync python parity_checks/crossing_schedule/oracle.py \
    --net . --sbml . --out runs/crossing_schedule.jsonl --workers 6

# Re-summarize a saved JSONL report
uv run --no-sync python parity_checks/crossing_schedule/oracle.py \
    --summary runs/crossing_schedule.jsonl
```

`python/tests/test_crossing_schedule.py` runs `--suite` and the tracked-model
corpus (`tests/data`, `benchmarks/models`) in pytest.

## Results

Measured on fresh `_bngsim_core` built from `b0429ee1739a`.

### Discontinuity suite (`--suite`, 102 cases)

- **Problems:** **0**
- **SymPy loaded during build or evaluation:** **0**
- **Emitter errors (`to_c` / ExprTk):** **0**
- **Stop times:** **166** exact bit-matches, **204** within 1–2 ulps, **8**
  missing (all 8 on `quasi_time`, intentionally marked `root_on_t` under D11(a)
  because `sin(t) + sin(sqrt(2)*t)` is quasi-periodic and unbracketable).
  - On `triangle_time` (`24.9985`), `gauss_time` (`25.0`), and `gauss_clock`
    (`25.0`), the schedule produces the exact IEEE-754 value where the previous engine's code
    is 1 ulp off.
  - On `periodic_window` (#1805), `many_crossings`, and `kepler_time`, times
    agree within 1–2 ulps (different operation order in trig / bisection).
- **Extra scheduled stops (by cause):**
  - `d7_clock_schedule`: **104** stops across the 30 suite cases whose counter
    clocks are scheduled directly under contract D7 (listed below).
  - `table_index_function_or_clock`: **2** stops on `table_index_function`
    (#1657, where the previous engine misses table functions indexed by a function).
  - `event_trigger_stop`: **1** stop (event trigger scheduled on time).
- **Sensitivities vs `compute_switch_time_sens`:** **26** checked, **0**
  mismatches; independent central-FD cross-check: **0** mismatches across all
  102 cases.
- **D11 classification:**
  - `numerical` (D11(b) bracketed solve to the double): `kepler_time`.
  - `root_on_t` (D11(a) fallback for #2055): `zeno_time` (switch 0:
    `sin(1/(T - t))`), `quasi_time` (switch 0: incommensurate sinusoids).
- **D7 clock switches declared `state` in the suite (30 cases):**
  `pulse_clock` (2), `clock_step` (1), `cube_switch` (1), `late_switch` (1),
  `step_clock` (1), `sawtooth_clock` (2), `sawtooth_coupled` (2),
  `triangle_clock` (2), `event_trigger_step` (1), `event_clock_reset` (2),
  `clock_triangle_weak` (2), `clock_step_weak` (1), `clock_sawtooth_weak` (2),
  `clock_sawtooth_literal` (2), `steady_counter_window` (2),
  `counter_onset_sbml` (2), `coupling_window` (2), `coupling_triangle` (2),
  `coupling_sawtooth` (2), `coupling_step` (1), `many_crossings` (1),
  `guard_sqrt` (1), `clamp_sqrt` (1), `abs_sqrt` (1), `guard_pow` (1),
  `clamp_pow` (1), `abs_pow` (1), `log_surface` (1), `periodic_clock` (1),
  `steady_clock_window` (2).

### Full workspace corpus (5,961 unique files, 49.3 s)

- **Files scanned:** 5,961 unique `.net` and `.xml` files (**4,461 ok**, 1,451
  skipped non-SBML/NFsim XML, 49 malformed/unsupported load errors).
- **SymPy loaded during build or evaluation:** **0**
- **Emitter errors (`to_c` / ExprTk):** **0**
- **Switch schedule forms across all 4,461 models:**
  `closed`: **8,287**, `periodic`: **883**, `constant`: **665**,
  `numerical`: **3** (`SIR_v5.bngl.net`, `SIR_v5.bngl.xml`,
  `Westerhoff2020.xml`), **`root_on_t`: 0**.
- **The previous engine's legacy code timed out (>15 s):** **1** (`BIOMD0000000988/Westerhoff2020.xml`,
  filed as [#2281](https://github.com/lanl/bngsim/issues/2281): SymPy's
  `piecewise_fold` explodes exponentially as 2⁵² on its 52-term `n_lockdowns`
  sum; `crossing_schedule` builds it in 37 ms and evaluates in 4 ms with zero
  SymPy).
- **Stop times:**
  - **5,695** exact bit-matches (RHS and event triggers).
  - **976** exact matches on non-RHS helper functions.
  - **2,985** within 1–14 ulps across 29 models (e.g., `BIOMD0000000577` where
    our schedule produces exact `4.0` vs the previous engine's `3.9999999999999964`;
    `BIOMD0000000695` exact `7/3 = 2.3333333333333335` vs the previous engine's
    `2.33333333333333`; `BIOMD0000000171` exact `12.0` vs the previous engine's
    `12.000000000000002`; and 1–2 ulp trig differences on `BIOMD0000000055`/
    `0078`/`0083`).
  - **714** nudged duplicates (the previous engine's code emits adjacent shifted copies
    around a periodic step where our schedule emits the single exact crossing).
  - **368** event-moved later-leg stops (`BIOMD0000000613`, `BIOMD0000000620`,
    `BIOMD0000000621`: events reassign held parameters/clocks on later legs,
    captured in `event_moves` for phase 3.9 #2056).
  - **0** missing stops.
- **Extra scheduled stops (by cause):**
  - `d7_clock_schedule`: **39** stops (counter clocks scheduled under D7).
  - `table_index_function_or_clock`: **2** stops (`table_index_function`, #1657).
  - `extra_time_switch`: **677** stops across 6 unique models:
    - `BIOMD0000000412`, `BIOMD0000000445`, `BIOMD0000000476`, `MODEL1005050000`:
      inner `floor(time() + phase)` inside `floor(floor(time() + phase)/cyclePeriod)`
      is its own switch in `#1922`'s table and scheduled accordingly.
    - `MODEL1006230027` (3 stops): `floor(time()/t_cycle_1)` switch in `#1922`'s
      table continues stepping past `duration_1` on the unguarded switch entry.
    - `BIOMD0000000312` (1 stop): `floor(time()/tau)` crossing right at
      `t = 100.0 = t_end` (`(t_start, t_end]` inclusive of `t_end`).
- **Smooth pulses:** **0** missing, **9** extra (genuine Gaussian/exp-quadratic
  bumps in `BIOMD0000000381`, `MODEL1006230045`, `MODEL2105110001` that the previous engine's
  detector missed).
- **Sensitivities vs `compute_switch_time_sens`:** **1,723** checked, **0**
  mismatches.

## Positive controls

- `test_oracle_positive_control_catches_doctored_schedule` in
  `python/tests/test_crossing_schedule.py` mutates an evaluated crossing time by
  `1e-6` and a derivative in `total_derivs` by `1e-4`, verifying that
  `_compare_times` flags the missing stop and `_compare_sens` flags the
  sensitivity mismatch.
- `test_no_sympy_imported_during_build_or_evaluation` runs schedule building and
  evaluation in a clean subprocess with `"sympy" not in sys.modules` asserted
  before and after (failing immediately if any path reaches SymPy).
