---
summary: "For contributors: the crossing schedule pass, which derives closed-form, periodic, and bracketed numerical crossing schedules and their parameter and clock-state sensitivities once per model from the switch table, with zero symbolic work at run time (#2050)."
---

# The crossing schedule

`bngsim._crossing_schedule` works out once per model the crossing schedule of
every time and counter-clock switch in `bngsim._switch_table` (#2050, phase 3.3
of [#1781](https://github.com/lanl/bngsim/issues/1781)). For every crossing, it
builds `#1918` expression trees (`bngsim._expr_tree.Node`) for the crossing time
`T(p)` and its sensitivities `∂T/∂p` and `∂T/∂x_i`, so a run's own work at every
crossing is purely numeric — with zero symbolic work and zero SymPy imports at
build or run time. **No engine reads it yet.** Phase 3.5 (#2052) wires it into
the new integrator.

```python
from pathlib import Path

import bngsim
from bngsim._crossing_schedule import crossing_schedule

Path("model.net").write_text(
    """\
begin parameters
    1 k_clk  2.5
    2 T0     1.0
    3 c      10.0
    4 w      0.2
end parameters
begin species
    1 T()  T0
    2 X()  0
end species
begin functions
    1 gate()   if(Tobs > c, 1, 0)
    2 pulse()  exp(-((time() - 5.0)/w)^2)
end functions
begin reactions
    1 0 1 k_clk
    2 0 2 gate
    3 0 2 pulse
end reactions
begin groups
    1 Tobs 1
end groups
""",
    encoding="utf-8",
)
model = bngsim.Model.from_net("model.net")

sched = crossing_schedule(model)        # once per model (no SymPy)
ev = sched.evaluate(model, 0.0, 10.0)   # numeric evaluation in C++ ExprTk
for c in ev.crossings:
    print(c.switch_id, c.time, dict(c.total_derivs))
# 0 3.6 {'c': 0.4, 'T0': -0.4, 'k_clk': -1.44}
ev.pulses                               # (5.0,)
```

`build_schedule(ModelText(...))` builds the same schedule directly from model
text without loading a compiled core; `crossing_schedule(model)` reads a loaded
`bngsim.Model` (or its `_core`) and reuses its `#1922` `SwitchTable`.

## What the pass produces

A `CrossingSchedule` holds five model-level products built once per model:

1. **Counter-clock trajectories (`clocks`) — contract D7.** Every species
   recognized by `#1922` as a counter clock (`table.clocks`) gets a
   `ClockTrajectory` with its constant rate tree `r_i(p, x_held)` (zero for
   held clocks with no producing or consuming reactions), accounting for
   reaction stoichiometric coefficients, statistical factors, and per-species
   compartment volume scaling (`src/model.cpp`'s `compute_derivs_core`). On any
   leg starting at `(t_ref, x(t_ref))`, clock `i` follows the exact affine
   trajectory

   ```text
   x_i(t) = x_i(t_ref) + r_i · (t − t_ref).
   ```

   Observables reading clocks inherit the corresponding affine combination
   (including `amount_valued` compartment volume factors). Initial-condition
   sensitivities `∂x_i(t_start)/∂p` are stored as expression trees in
   `ic_derivs` so `t_ref = t_start` evaluation folds IC parameter dependence
   into `total_derivs` without touching SymPy.

2. **Per-switch schedules (`switches`).** Every `time` and `clock` switch in
   the `#1922` table gets a `SwitchSchedule` whose `form` is one of:

   | `form` | Meaning | Runtime work |
   |---|---|---|
   | `"closed"` | Finite list of `CrossingTerm`s (affine, quadratic, rational, invertible peel-off, pure floor thresholds, active table knots). | Evaluate `T(p)`, guard, and `∂T/∂p` trees in ExprTk. |
   | `"periodic"` | One or more periodic families (`PeriodicFamily`, `PeriodicTrigIntFamily`, `NestedFloorFamily`, `SubPeriodicFamily`). | Evaluate offset/period trees and step integer index `k` across `(t_start, t_end]` (capped by `stop_budget`, emitting `OverBudget` if exceeded). |
   | `"numerical"` | Contract **D11(b)**: `NumericalBracket` whose turning points `∂g/∂t = 0` (and finite poles/domain edges) are themselves schedulable recursively. | Bracket monotone subintervals, refine sign changes to adjacent IEEE-754 doubles in ExprTk, and compute `∂T/∂p = −(∂g/∂p)/(∂g/∂t)` via the implicit function theorem. |
   | `"constant"` | Residual has no remaining time/clock dependence (or algebraically impossible duty fraction such as `frac == 1`). | None. |
   | `"root_on_t"` | Contract **D11(a)** fallback: unbracketable residual (e.g., Zeno singularities like `sin(1/(T − t))`, quasi-periodic sums of incommensurate frequencies, or non-polynomial/non-bracketable expressions). | The run finds its crossings, as a root function on `t` (#2055), which it searches ahead of its steps (#2057). |

   Every closed-form, periodic, and numerical schedule carries both:

   - `derivs`: `∂T/∂p` holding `x(t_ref)` and `t_ref` fixed;
   - `clock_derivs`: `∂T/∂x_i(t_ref)` for each clock `i` read by the switch.

   At the start of a run (`t_ref = t_start`), `total_derivs` combines `derivs`
   with `clock_derivs` times `ic_derivs`. After an event fires at `t_event(p)`
   and resets or moves a clock, the phase 3.9 (#2056) engine evaluates the
   schedule at `t_ref = t_event` and computes the exact post-event crossing
   sensitivity

   ```text
   dT/dp = (∂T/∂p)|_{x(t_ref), t_ref} + Σ_i (∂T/∂x_i(t_ref)) · s_i⁺(t_event),
   ```

   which is an exact identity even when `t_event(p)` depends on `p` because
   contract G5's event saltation already encodes `−r_i · τ_event` inside
   `s_i⁺(t_event)`.

3. **Smooth pulses (`pulses`) — #1286 and #2007.** Value-position bumps in
   RHS-reachable functions and reaction rates (`exp(q)`, `_e^q`, `pow(_e, q)`
   with quadratic `q(t)` and leading coefficient `a < 0`, plus `cosh(u)` and
   `tanh(u)` with affine `u(t)`) over time, clocks, and coupled clock residuals
   (such as `a*time() - b*Tobs`). Each `SmoothPulseSchedule` carries center and
   half-width trees. Smooth pulses flip no branch and need no sensitivity jump
   (their integrand is smooth); they place an integration stop at the pulse
   center (or at `t_end` when the center lies past `t_end` but within its tail
   reach `6 · width`).

   **Every other smooth function (`terms`).** A dose of a bell curve at noon each
   day, `exp(-((mod(time(), 24) - 12)/0.75)^2)`, has no such formula, nor has a
   Hill function or a logistic of the time, a high power of a cosine or a product
   of two of them. Each part of a rate law that reads the time or a counter clock
   and no other state is a `SmoothTerm` (`bngsim._smooth_terms`), unless its form
   says that it never stands still (a line, a sine, a decay). At a run's parameter
   values its value and its slope are bounded over whole stretches of time, by
   interval arithmetic, in C++ (`src/smooth_term.cpp`). A stretch the term is a
   straight line over, to within 2.5e-4 of all it changes by, is known, and any other
   is cut in from two to eight parts, more the farther it is from known, and read
   again. So a pulse is found however narrow it is and however it is written. A
   stop goes half way up (or down) each move that follows a stretch the term was
   slow over, rounded to about a thousandth of that move, so that two rate laws
   that read one dose have one stop at it. A move is as long as the term goes one
   way at more than a sixteenth of its steepest rate there, and what is below that
   is slow. So a dose on top of a slow rise is found as one on a level is, and a
   sine has no such move. A term that repeats is read over one period. An
   evaluation with more such stops than `stop_budget`, or with a term in which
   three million stretches leave room for a move not found, returns an `OverBudget`
   whose `switch_id` is `None`. The stops depend on the parameter values and the
   span alone, never on what an earlier run read.

   Two kinds of dose get no stop, and only the solver's own steps can find them. The
   first is one dose on a drift inside the same term, such as `G/(100 + G)` with `G`
   a dose on a line, where the drift goes at more than a sixteenth of the dose's
   steepest rate: the drift and the dose are then one move. The second is a dose
   smaller than about a five-hundredth of all its term changes by, such as one branch
   of an `if` whose other branch has a dose a thousand times as large. A sum at the top
   of a rate law is no such case, since each part of it is a term of its own.

   How slow, and for how long (`kSlow`, `kQuiet`, `kQuietFromAJump`), was set by
   runs of 20,000 random trains of pulses of eight kinds, on a level and on a
   drift, against their exact areas: a move that follows a shorter stretch is seen
   by the solver's own steps. On the 1,291 BioModels models that load, 18 have
   these stops, most of them daily light or doses. A move that is steepest where it
   starts or ends has a corner there, such as where a window closes, and that is a
   switch with a stop of its own.

4. **What moves a schedule (`event_moves`) — for phase 3.9 (#2056).** For every
   event in the model, `EventMoves` lists:

   - `clocks`: clock species whose values are directly assigned by the event;
   - `switches`: switch IDs that read a moved clock, a clock whose rate reads a
     moved held clock, or a held parameter/species changed by the event;
   - `pulses`: smooth pulse indices moved by the event, those of `pulses` and
     after them those of `terms`.

5. **Emitter compatibility (`all_trees()`).** Every tree stored anywhere in a
   `CrossingSchedule` is a `bngsim._expr_tree.Node` that prints through both
   `bngsim._expr_c.to_c` (for compiled C backends) and
   `bngsim._expr_engine.to_engine` / `bngsim._expr_tree.to_exprtk` (for C++
   ExprTk). The exception is a table function that feeds a clock, as in
   `0 -> B f()` with `f` a table read at a count no reaction changes. The
   clock's rate then calls the table, for which the schedule supplies no C. The
   rate is evaluated in ExprTk only, and a switch on that clock is left to a
   root (`root_on_t`).

## Solvers and expression algebra

All expression rewriting, branch splitting, polynomial/rational extraction, and
symbolic differentiation (`_diff`) are implemented iteratively directly on
`bngsim._expr_tree.Node` with no SymPy dependency and no Python call-stack
recursion on expression depth.

- **Exact cancellation for bit-level parity.** Polynomial extraction and
  division (`_mul_cancel`, `_div`) cancel shared denominators (such as `w/2` or
  `s` in `abs((time() - c)/(w/2)) - 1`) before emitting crossing-time trees,
  matching the exact user arithmetic and avoiding rounding drift in both `T(p)`
  and `∂T/∂p`.
- **Quadratics about their middle.** The two roots of a quadratic are
  `m ± sqrt(-c/a)`, with `m` halfway between them and the quadratic multiplied out
  about `m`. Multiplied out about 0, `((t - 50)/1e-6)^2 < 1` is
  `1e12*t^2 - 1e14*t + 2.5e15 - 1`, whose last digits a double does not hold, and its
  window came out with the wrong width (#2060).
- **Edges of a domain.** A comparison is false where a side is not a number, as
  `sqrt(t - 100) > 2` is before 100. The edge is a candidate crossing beside the
  residual's zeros, kept where the condition turns there (#2060).
- **Branch splitting.** `If`, `abs`, `max`, `min`, and `clamp` nodes depending
  on time or clocks are split (up to 16 branches) into guarded residuals, with
  guards split into parameter-only guards (`guard`) evaluated once per leg and
  time-dependent guards (`time_guard`) evaluated at each candidate crossing
  time. Every `if` on one condition is split together. A condition read as a
  number, as in `(time()>2)*(time()<5) > 0`, is split as an `if` of 1 and 0.
- **Step surfaces and periodic comparisons.** Handles affine `floor`/`ceil`/
  `trunc`/`frac`/`round`/`rint`/`roundn`/`mod`/`%`, piecewise-affine step
  arguments (`floor(abs(t - t0)/P)`), single-frequency sinusoids inside steps
  (`ceil(sin(w*t + phi)/2)`), nested floors (`floor(floor(t + phi)/P)`),
  two-level periodic sawtooth remainders, libSBML `rem()` expansions, pure
  floor thresholds (`floor(u) == c` / `>= c`), and drifting floor comparisons
  (`a*t + b1*floor(alpha*t + beta) + b0 = 0`).
- **Table functions.** The knots a table breaks at, where it bends or steps
  (`_switch_table.breaking_knots`), are solved through `index(t) = x_j` for time, function-indexed tables
  (#1657), and arbitrary-rate counter clocks.
- **Contract D11 numerical bracketing.** When closed-form and periodic solvers
  do not match, `_try_numerical_bracket` rejects unbracketable singularities
  (e.g., Zeno `1/(T - t)` inside periodic functions, or sums of incommensurate
  oscillators), recursively schedules `∂g/∂t = 0` (plus finite poles and domain
  edges) up to depth 16, and refines each sign-change bracket by
  secant-accelerated bisection to adjacent IEEE-754 doubles in C++ ExprTk. If
  `∂g/∂t = 0` itself cannot be bracketed, the switch is marked
  `form="root_on_t"`, and the run finds its crossings (#2055, #2057).

## Verification

See [`parity_checks/crossing_schedule/README.md`](https://github.com/lanl/bngsim/blob/main/parity_checks/crossing_schedule/README.md)
for the oracle against the previous engine's `find_discontinuities`, `compute_switch_time_sens`,
and the discontinuity suite, and `python/tests/test_crossing_schedule.py` for
the unit, finite-difference, zero-SymPy, and emitter-equivalence tests.
