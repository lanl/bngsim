---
summary: "For contributors: what bngsim's ODE integrator owes at a rate-law switch crossing, what it refuses, and which phase-0 cases check each guarantee. A draft for sign-off (#1916)."
---

# The integrator's contract at a switch crossing

**Status: decided, signed off when it merges** (#1916, phase 1.1 of
[#1781](https://github.com/lanl/bngsim/issues/1781)). Phase 3's engine is built
against this record, and phase 3's children are filed once it merges. Its
decisions were taken by the maintainer, each as proposed: D1 to D13 on
2026-11-29, D8 after a count of the corpora, D15 and D16 on 2026-11-30, as
#2046 built the cases for the last gaps, D14 on 2026-12-04, as #2071 built
its cases, D17 on 2026-12-21, as #2428 cleaned up the held engine, D18 on
2026-12-27, before #2489 gave it stop conditions, and D19 and D20 on 2026-12-29,
before #2060 made it the default. They are listed at the end
with the options not taken. A guarantee that rests on one names it.

This page states what the integrator owes. It was written while every run used
the engine that came before #2060, which `Simulator(model, switches="live")`
still runs. "Today" and "today's engine" on this page mean that engine, and
[Forward-sensitivity terms](sensitivity-terms.md) describes it, term by term.
[The held engine](held-engine.md) describes the one that every run uses since
#2060. Each guarantee below says where today's engine falls short, and which
phase-0 cases check it. The evidence is phase 0's suite,
`parity_checks/discontinuity/` (65 cases, 11,775 nightly rows, 1,142 marks when
this page was signed off; since #2046 part 1, 77, 12,912 and 1,400; since its
part 2, 88, 15,040 and 1,988; since its part 3, 99, 21,684 and 2,459; since
#2071, 102, 21,907 and 2,513; its `README.md` has every case and finding), and
the run of the same points through AMICI,
`parity_checks/discontinuity/amici-verdicts/REPORT.md` (#2036). Cases are named
as in `parity_checks/discontinuity/_cases/`.

**Scope.** The ODE integrator, by every path that runs it: plain runs and
forward-sensitivity runs, the compiled and interpreted right-hand sides, the JAX
path and the steady-state solver. SSA and the network-free engines take no ODE
steps, and are outside it.

## The design it serves

Today a rate law that switches on the state re-reads its condition from the live
state at every right-hand-side evaluation, inside CVODES's step. Which branch a
step uses then depends on which side of the surface a floating-point state sits.
#1781 replaces that with the design Modelica tools and AMICI use:

1. each switch has a branch variable, which records the branch in force;
2. the right-hand side reads the branch variable, never a live comparison;
3. the branch variable changes only at a located crossing, and the run restarts
   exactly there;
4. the sensitivity columns jump by one formula, a pure function of a record of
   the crossing;
5. a slide is followed explicitly, or refused by name.

#1922's pass reads every switch off the expression tree (#1918) and classifies
it two ways. By what its condition reads:

- a **time switch** reads only time and parameters: a pulse, a dosing window,
  `floor` or `%` of time. Its crossing times can be worked out before the run;
- a **clock switch** reads a counter clock, a species made at a constant rate and
  changed otherwise only by events, alone or with time (#1776's residual
  `a*time() - b*Tobs`). Where #1922 recognizes the clock, its crossings are
  scheduled like a time switch's (D7);
- a **state switch** reads any other species. Only it needs a root function.

And by what happens at its surface: a **jump**, where the right-hand side jumps,
or a **bend**, where only its derivative does (`max`, `min`, `abs`).

The suite declares each of its switches `time` or `state` (`Switch.reads` in
`_case.py`), and #1922's pass is checked against those declarations. Every
clock switch in it is declared `state`, so a clock switch the pass schedules
under D7 is a difference the pass must account for, not a wrong declaration.
Ten cases differ, each for a reason
[`parity_checks/switch_table`](https://github.com/lanl/bngsim/blob/main/parity_checks/switch_table/README.md#the-discontinuity-suite)
lists.

## Words used here

- **Switch**: one comparison or kink in a rate law, a function or an event
  trigger: `if`, `piecewise`, `max`, `min`, `abs`, `floor`, `%`, and the
  comparisons inside functions.
- **Surface**: the switch's root function, `g(x, t, p) = 0`. Its condition is a
  sign of g. A `floor` or `%` switch has one surface per integer its argument
  passes.
- **Branch**: which side of the surface is in force. The right-hand side is
  `f(t, x, p; b)` for the vector b of every switch's branch. A `floor` switch's
  branch is an integer, `floor(u)`, and a `u % m` switch's is `trunc(u/m)`, the
  quotient ExprTk's `%` (C's `fmod`) leaves; each steps by one at each crossing.
  `u % m` is continuous at `u = 0`, so it has no surface there: `trunc(u/m)` is
  0 on both sides. (Until #2051 this read `floor(u/m)`, which steps at 0.)
  `f⁻` and `f⁺` are the flows just before and just after a crossing.
- **Crossing**: an instant at which a branch changes. It is **located** when a
  scheduled stop or the root finder has found it.
- **Instant**: one value of t, a double. A **batch** is everything applied at one
  instant.
- **Event**: an SBML or Antimony event, which sets the state at its trigger. (A
  BNGL action runs between runs, never inside one.)
- **Column**: a forward-sensitivity column, `s = ∂x/∂p` for one parameter p.
- **Saltation**: the jump of the columns at a crossing, from the theory of
  non-smooth systems.
- **Slide**: the flows on both sides of a surface point into it, so the state
  stays on it.
- **Parked**: the state sits exactly on its surface, where the flow of the branch
  it is on moves it neither way.
- **Row**: one output time the caller asked for. The suite's grids of rows are
  `u4` and `u31` (4 and 31 uniform times), `aligned2` and `aligned31` (the
  window's ends, or 31 uniform times, plus one row on each crossing), `offset31`
  (31 uniform times, plus a row a hair either side of each crossing) and
  `sampled` (times the case gives).
- **Mark**: a point the suite holds as a strict expected failure, naming the
  issue that fails it. It comes out when the bug is fixed.
- **On every draw**: on every run of a point at `atol·(1 + d)` for each d of a
  draw set, |d| up to 2.5e-11. Moving atol in its last digits changes only the
  steps CVODES takes, so a guarantee kept on every draw does not ride on the step
  sequence (#2002).
- **Bngsim's design, a limit**: #2036's verdicts. A point is *bngsim's design*
  when bngsim fails it more often than AMICI beyond what the draws allow (Fisher's
  exact test at a false discovery rate of 1%), and AMICI on at most 5% of its
  runs. It is *a limit* when both fail it in the same way at rates the draws do
  not separate, and AMICI is right on the point's controls.

Three words say what a run gives at a point:

- **owed**: the run returns the right answer, within the allowance of G11, on
  every draw;
- **refused**: the run raises a named error instead. A refusal is *owed* where no
  answer exists, as for a column with no derivative, and *permitted* where this
  record lets the engine decline one that does (the suite's `Owed` and
  `Permitted`);
- **a limit**: as above, a failure CVODES itself shows. A limit is stated so that
  phase 3 does not count it against itself.

## The crossing record

At each crossing the engine builds one record, and the column jump of G5 reads
nothing else. The record is a plain value, built and tested on its own.

| field | what it holds |
|---|---|
| switch, kind | which switch, and #1922's classes for it: time, clock or state; jump or bend |
| `t*` | the instant, a double |
| `x` | the state at `t*`, the same on both sides of a switch. For an event, `x⁻` and `x⁺ = h(x⁻, p, t*)` |
| `b⁻`, `b⁺` | the branch vector before and after |
| `f⁻`, `f⁺` | the flows `f(t*, x, p; b⁻)` and `f(t*, x, p; b⁺)`, both at the same state |
| `g_x`, `g_t`, `g_p` | the surface's partials at `(t*, x)` |
| `ġ⁻`, `ġ⁺` | `g_x·f⁻ + g_t` and `g_x·f⁺ + g_t`: how fast each side's flow moves across the surface |
| `s⁻` | the columns at `t*`, from before |
| `τ` | `∂t*/∂p`, one per column (for an event's trigger, as [Forward-sensitivity terms](sensitivity-terms.md) §3 gives it) |
| for an event | its assignment `h` and the partials `h_x`, `h_p`, `h_t`, its priority and its place in the batch ([Forward-sensitivity terms](sensitivity-terms.md) §3 and §4) |

`τ` comes from the switch's class:

```
time switch (and clock switch, D7)   t* = T(p), worked out from the expression   τ = ∂T/∂p, exact
state switch                         g(x(t*), t*, p) = 0                         τ = −(g_p + g_x·s⁻) / ġ⁻
```

An event whose trigger reads a switch, as `X > 1 + 0.8*w` reads `w`, can turn
true because the switch flips and not because the state reaches a surface. Its
`t*` and `τ` are then the switch's. It fires at the switch's crossing where the
switch, as written, has flipped there (`time >= 5` at 5), and at the next double
where it has not (`time > 5`). Where several switches flip at one instant and a
column moves them apart, `τ` is that of the switch whose flip turns the trigger
true; the column is refused where that switch differs with the direction the
column moves them, or where the state reaches the trigger's surface at the same
instant.

With g oriented so that the state approaches from `g < 0`, `ġ⁻ > 0`, and the
record says what kind of crossing it is:

- **transversal**: `ġ⁺ > 0` too, so the state crosses (G3, G5);
- **a slide**: `ġ⁺ < 0`, so both flows point into the surface (G8);
- **grazing**: `ġ⁻` is zero to within its rounding, so `τ` is unbounded, and
  the columns of a jump that such a crossing's parameters move have no
  derivative (G5);
- **at the edge of a slide**: `ġ⁺` is zero to within its rounding. `τ` is
  finite and the entry jump is the same whether the state crosses or slides, but
  the columns after it turn on how long a slide would last. The run may refuse
  the columns of a jump that such a crossing's parameters move, a conservative
  rule, until #1917's tests show where they have a value.

In both, the plain run goes on as a crossing, and G10's guard catches a
re-crossing at once.

Where "zero to within its rounding" lies is a number for [#1917's tolerance
table](tolerance-table.md#the-numbers-the-contract-leaves-to-this-table), with
the test that pins it.

## The guarantees

### G1. A branch holds between crossings

**Owed (D8).** Every evaluation inside a step reads one branch vector: the
right-hand side, its Jacobian and the sensitivity right-hand side. The vector
changes only at a located crossing. The step that brackets a crossing is cut
there, and the next step starts on the new branch. So CVODES always integrates a
smooth function, no error test sees a branch change, and the Jacobian is the
Jacobian of the branch in force. Which branch a step uses never depends on which
side of the surface a floating-point state sits. The branch in force is
evaluated a little past its own surface (G3). Where it is not finite there, it
is evaluated at the surface while the state is past it (D8). Where it is not
finite on the surface a run leaves, it is read a little later along the run's
own path (D8).

What G1 retires (from #1781): the restart placed δt past the surface (#82,
#187), the kept time and its column terms (#1455, #1776), the stall carries and
their ulp reaches (#928, #1229), the zero holds and the landing ladders (the
retries of a restart at other distances from the surface; #1279, #763),
the numerical judgment of jump against bend (#763), and the slide detector's
band (#926, #1331, #1452, #1634).

**Today.** Every evaluation of the right-hand side compares each condition
against the live state, in the compiled and the interpreted right-hand side
alike, so a step can change branch inside itself. A state switch is a CVODES
root on its signed residual (`Model.state_switch_root_conditions`,
`register_roots`), and these keep the runs right (all in
`src/cvode_simulator.cpp`):

- the restart past the surface (`restart_past_surface`, sensitivity runs): the
  time is kept at `t*` and the state moved to `x + δt·f`, with δt from
  `256·ε·max(|t*|, 1)`, grown 8 times over for up to 6 tries;
- the kept time's column terms (`columns_for_kept_time`, #1455) and the moved
  restart (`restart_state`, #1776, each move capped at 16 times `|δt·f|`);
- the stall carry (`carry_across_stalled_state_switch`, #928, #1229), which moves
  the species a residual reads by 16 ulp, then 64, then 256;
- the zero hold, which reports a residual that is exactly 0.0 as 2⁻⁴⁹ on the old
  side (#897), and the hold after 4 declined crossings (`StateSwitchHold`, #908);
- the judgment of jump against bend, for each reaction that reads the switch,
  against a set of roundoff and slack constants (`kStateSwitch*`, #763);
- the slide band (`refuse_slide_along_state_switch`, #926, #1452).

`BNGSIM_STATE_SWITCH_HOLD=0` turns the holds and slides off.

**Checked by.** The cases where the live re-read shows: `cube_switch` (#1802,
fixed: a compiled run never took `Aobs^3 > c` while its C's `pow()` and the
re-read's ExprTk disagreed about the side), `abs_state` (#1999: the corner's column
off on some step sequences) and `coupling_triangle` (#2027, on one step sequence
of 45). A branch not finite past its own surface (D8): `guard_sqrt`, `clamp_sqrt`
and `abs_sqrt` (BIOMD0000000373's form) in plain runs, and `guard_pow`,
`clamp_pow` and `abs_pow` with their columns (#2081: the clamp's and the abs's
columns run on the difference quotient, which takes millions of steps at rtol
1e-12); and one not finite on its surface, which owes D8's refusal:
`log_surface`, whose plain runs return a value today. The suite's draw records
measure G1 as a whole: a point whose outcome changes from draw to draw rides on
the step sequence (`_cases/_flips.py` holds
764). Over the points that fail on under 5% of their runs, bngsim's failing runs
outnumber AMICI's on the clocks (314 against 3, of 1.04 million runs each), the
events (181 against 13), the steps (140 against 4), the sawtooths (101 against 9)
and the pulses (22 against 0). On the bends (10 against 89), the residuals (3
against 99) and the parked states (0 against 21) it is the other way round. So
the target design is not better everywhere, and phase 3 is judged against main,
not against AMICI (see "How phase 3 is judged").

### G2. A time crossing is a scheduled stop, hit exactly

**Owed (D11).** A time switch is never a root where the pass can solve its
condition; where it cannot, its crossings are solved numerically before the run
if the pass can bracket them all, and found by a root on t otherwise (D11). Its
crossing times are worked out
from its expression before the run (#1922), every period of a periodic condition
included, and the run stops at each one exactly, whatever the output grid, the
tolerance or the step it would otherwise take. The instant is the double the
crossing time `T(p)` evaluates to, and the branch flips there to the side its
condition holds on just after it, whatever the condition as written gives at
that double. For `time() > c` the instant is c itself; for `3*time() > c` it is
the double c/3 rounds to. `τ` is the exact derivative of `T(p)`: no root search,
and no root tolerance. A narrow pulse on time is never stepped over. A `floor`
or `%` of time steps its branch at each integer its argument passes. An event
whose trigger is strict, as `time > 5` is, fires at the next double after its
crossing, not on it (D17).

A smooth function of the time or of a counter clock that stands still, or goes
slowly, and then moves fast, such as a dose written as a bell curve at noon each
day, has a scheduled stop on the way up or down each such move, though no branch
flips there, however the function is written. [The crossing
schedule](crossing-schedule.md) says how slow, and how large a move. Where that is
more stops than a run may make, the run is refused by name. Today's engine places
them at the middle of a bell curve, a `cosh` or a `tanh` of the time itself
(#1286), and steps over the others.

A crossing time that an event moves is scheduled again at the event: an event
that resets a clock, or sets a value a switch reads. So stops can be added and
moved during a run, which delays will need as well (below). A clock switch
#1922 recognizes is scheduled the same way (D7).

**Today.** Time switches, clock thresholds, periodic schedules, table knots and
smooth pulses are worked out in Python before each run (`_apply_crossing_stops`
in `_simulator.py`; for the columns, `_apply_switch_time_sens` in
`_simulator.py` and `compute_switch_time_sens` in `_switch_sensitivity.py`, in
SymPy, again on every run) and handed to the engine, which arms
`CVodeSetStopTime` on the next. Two switch times within 64 ulp are one instant
(`kSwitchInstantUlps`). At a clock's threshold the counter is landed on
`nextafter(thr)` (`land_clock_on_threshold`), and each branch is read by nudging
the clock 64 ulp either side. The recognizer that lets a switch on a counter be
read as time plus an offset (`_unit_rate_clock_indices`) keeps only a species
whose rate is 1 for the whole run by construction: a constant rate, and no event
that assigns it (`_structurally_unit_rate`, #733).

**Checked by.**
- On time: `time_window`, `pulse_time`, `step_time`, `sawtooth_time`,
  `triangle_time`, `coincident_sum`, `coincident_and` and `switch_event`;
  `table_index_function` (#1657: a table function indexed by `h() = time()` gets
  no stops, and A(50) is 0 for 10), `periodic_window` (#1805: refused for every
  parameter, though none moves the window), `table_step_switch_time` and
  `table_kink_switch_time` (#1797: a switch time on a table's breakpoint).
- A time condition with no closed form (D11): `kepler_time` (Kepler's equation,
  monotone, which the pass can bracket and solve before the run) and
  `quasi_time` (sin t + sin √2·t, quasi-periodic, which it cannot: a root on t).
  Their plain runs are right; every column is refused as unsupported, those that
  move the crossings where D11 owes them (#2052, #2055), and k0's and k1's, which
  move none, because the condition's parameters sit in a time condition (#2082).
- On a clock (D7): `pulse_clock`, `step_clock`, `sawtooth_clock`,
  `sawtooth_coupled`, `triangle_clock`, `clock_step`, `clock_triangle_weak`,
  `clock_step_weak`, `clock_sawtooth_weak` and `clock_sawtooth_literal` (#1779),
  `coupling_window`, `coupling_triangle`, `coupling_sawtooth` and `coupling_step`
  (#1779, #1996, #1997, #1998), `counter_onset_sbml` (#1807) and
  `event_clock_reset` (a reset moves the schedule); `periodic_clock`, a periodic
  window on a clock (#2091: a plain run loses some of its windows whole, narrow
  or a third of the period wide, the source off from a window's opening edge to
  its closing edge, with a row on each edge or none, and returns X short with no
  warning, where the same window on `time()` is right; where the wide windows
  all come back, at rtol 1e-12, thr's column stops converging near 3e-9 of
  itself over 64 crossings, as the column jump takes dt*/dθ from finite
  differences, #2098).
- A value an event sets that a switch reads: `event_unlisted_value` (#1626: a
  window on a species an event sets to a value not known before the run is
  stepped over).
- Smooth-pulse stops: `gauss_time` and `gauss_clock` (right today),
  `coupling_gauss` (#2007: on #1776's residual the pulse is stepped over whole,
  Y(30) = 0 for 3.93) and `diffrax_gaussian` (#1795, the JAX path, fixed).
- The steady-state path: `steady_counter_window` (#1794).

AMICI puts most of these marks on bngsim's design: 235 of #1779's 278, 119 of
#1997's 144, 72 of #2007's 120 and 23 of #1996's 36.

### G3. A state crossing is located, and the run restarts exactly there

**Owed (D8).** The root finder locates a state switch's crossing. CVODES returns
it as the far end of a bracket no wider than 100 unit roundoffs of `|t| + |h|`
(`cv_ttol` and `cvRootfind` in CVODES's `cvodes.c`), so the located `t*` lies at
or just past the crossing of the run's own solution, and the step that found it
was taken on the old branch. That solution is off by the run's own error, so
`t*` is known only to about `rtol·|x|/|ẋ|` of the true crossing. The run
restarts at exactly `(t*, x(t*))`, the state CVODES's interpolant gives at that
time, on the branch G9's rule gives: no restart δt past the surface, no kept
time, and no state moved along the flow. Across a switch the state is
continuous, `x⁺ = x⁻` to the bit.

A crossing is located where the run's solution crosses, not a fixed amount late
(#1989), and not off in time on some step sequences beyond the run's own error
(#2005).

**Owed (D14).** A pair of crossings inside one step is found. After every step,
every root of #1922's table, a state switch's residual, a boolean condition and
an event's trigger alike, is read at places inside the step on CVODES's
interpolant, and a crossing found there is located and restarted at as any
other. A window narrower than the readings' spacing, or one that passes its
surface by less than the bar a reading must clear, may be missed.

**One crossing needs no restart (D19).** Where the new branch changes every flow by
less than 1e-10 of the species' tolerance over the whole of the step the
crossing is in, the run goes on past `t*` on that branch, with its step history.

**Today.** A plain run restarts on the located root, unmoved, but only where a
test says the flow carries the state across (`flow_carries_state_switch`) or
another root or stop shares the instant. Before that it may integrate the
crossing step again, up to 3 times (`retake_crossing_step`). A sensitivity run
restarts at the kept time `t*` from `x + δt·f`, moved further where a residual
the clock carries is still on the near side (G1's list). That moved state, with
the time kept, is #1998.

Inside a step CVODES reads no root, and two devices read some (both in
`src/cvode_simulator.cpp`). The look (#998) reads three places inside a step
that takes a quarter or more of what is left to the next stop, and leaves a
stretch to CVODES after 2,000 watched calls (`kSpansAStretch`,
`kLooksInsideAt`, `kLookWatchMost`). The window screen (PR #1604, #1623) reads
15 even places inside the last step of each batch CVODES returns, where that
step takes 1/64 or more of what is left, and reads a residual there only where
its two ends suggest a window: it changed over the step by more than it is from
its surface at the nearer end, or, for one that reads a clock, it is off its
chord at the middle or the step spans a stretch (`screen_for_a_window`,
`kScreenSpan`, `kEven`). Of the roots, both read only a state switch's signed
residual: a boolean condition, which the SBML loader roots as `cond − 0.5`
(GH #72), and an event's trigger are read at a step's ends only. So `band_window` loses 7 of its 10 windows at
rtol 1e-6 and 6 at 1e-8, with no warning (#2055), its SBML piecewise keeps
only 0 to 3 of the 10 at those rtols, and its SBML event fires 5 times of 10 at
rtol 1e-6 (#2056).

**Checked by.** `step_state`, `min_state`, `abs_state`, `decay_bend`,
`triangle_clock` (the corners on the clock, which AMICI fails too),
`residual_diff`, `residual_product`, `residual_sum` (#2008 on the sum of five
species) and `residual_feedback`, `coincident_state` (#2005, flips), `cube_switch`
and `slow_threshold_run` (#1989), `late_switch` (#1836: late in a long run, where
the doubles are coarse), `event_state_reset`, `event_trigger_step` and
`event_cross_switch`; `floor_state` and `mod_state`, a `floor` and a `%` of a
decaying state, a surface per integer (their plain runs are right; their columns
are refused as unsupported, #2055); `band_window`, `band_window_sbml` and
`band_window_event`, a pair of crossings inside one step (D14) written as a
`.net` rate law, an SBML piecewise and an SBML event's trigger (#2055, #2056).
Every family model keeps a witness clock, `T = T0 + k·t` exactly, so a state
moved off its time shows directly (#1998: at each crossing a counter clock
carries, a sensitivity run moves the whole state about 256·ε·t along the flow
and keeps the time). #1998's 45 marks are on `step_clock`,
`sawtooth_clock`, `triangle_clock`, `coupling_triangle` and `coupling_step`, and
AMICI puts 18 of them on bngsim's design.

### G4. A restart makes progress

**Owed.** After a restart the run takes its first step. A restart that cannot
take one, or makes no progress, is a bug of the engine, not a refusal it may
give, apart from the limits G11 states.

**Today.** #1995: a sensitivity run makes no progress at a time switch's stop
once the rate jumps by 30 there at rtol 1e-12, and sooner on narrow pulses.
#1996: a plain run of a narrow jump pulse on a counter clock fails with
`CV_ERR_FAILURE` just past its leading edge at rtol 1e-11 and 1e-12, where the
same pulse on `time()` is right. #1779's weak couplings stall past their
crossings or time out.

**Checked by.** `step_time`, `pulse_time` and `sawtooth_time` (#1995: AMICI puts
all 65 marks on bngsim's design); `pulse_clock`, `sawtooth_clock`,
`sawtooth_coupled`, `coupling_window` and `coupling_sawtooth` (#1996: 23 of 36
design); `clock_triangle_weak`, `clock_step_weak`, `clock_sawtooth_weak` and
`clock_sawtooth_literal` (#1779's stalls and time-outs). At rtol 1e-12 on
`coupling_window` and `coupling_sawtooth`, 26 of #1779's and #1996's marks fail
on both engines: neither gets past the crossing, each by its own check. Those
are not one limit by #2036's rule, so they stay phase 3's to explain.

### G5. The columns jump by the saltation formula

**Owed.** At each crossing the sensitivity columns jump by a pure function of the
record:

```
a jump    s⁺ = s⁻ + (f⁻ − f⁺)·τ
a bend    s⁺ = s⁻                       #1922 reads it off the expression: no numerical test
an event  assigned row k:    s⁺_k = h_x·(s⁻ + f⁻·τ) + h_p + h_t·τ − f⁺_k·τ
          unassigned row k:  s⁺_k = s⁻_k + (f⁻_k − f⁺_k)·τ
```

`f⁻` and `f⁺` are read at the same state for a switch, and at `x⁻` and `x⁺` for
an event, as [Forward-sensitivity terms](sensitivity-terms.md) §3 to §5 write
them. The function reads only the record: no solver state, and no probes of the
right-hand side nudged a few ulp either side. It is tested on its own, against
records written by hand. It must not reuse the suite's `_branchwise.saltation`,
or the suite's reference stops being a second opinion.

No crossing loses its jump (#1984, #2000), carries another instant's jump
(#2003), or leaves a residue past a pulse (#1997). A crossing no column moves
(`τ = 0`) needs no jump. A grazing jump that a column moves has no derivative
there, and the run owes the refusal of that column (D12). At the edge of a slide
the run may refuse it (the crossing record says when). At a bend the column
exists, grazing or not.

Which crossings bend is read off the expression, and an expression can bend
without showing it: `if(v > 0, k*v, 0)`. That matters only where a jump would be
refused, for want of a `τ`. There, and nowhere else, the flows of the two sides
are compared on the surface, at two of its points (#2059). Where they are the
same it is a bend. One case is refused still: a state that comes to rest on the
surface to within rounding stays with the branches set there, and in
`if(v > 0, k*v, 0) - if(v < 0, -k*v, 0)` both are off at `v = 0`, so that a
column that goes on moving on either side would stop.

Whether a bend or another switch is crossed first changes no column, so a column
that moves the two apart is not refused (D15).

A condition that is flat once it has turned (`floor(X) >= 3`, `max(X, 3) <= 3`),
or that jumps over its threshold (`piecewise(X, Y > 1, 0) >= 2`), has a `τ` like
any other, that of the step or corner that turned it, though its own gradient at
the crossing does not show it. For such an event trigger both
engines find a column's `τ` by moving the state and the parameter along that
column, both ways, and looking for the turn again (`src/held_turn_search.cpp`). Where the two
one-sided changes differ, the time has no derivative in that column, and the
column is refused (D12). In the held engine a crossing at the same instant whose
`τ` comes from its gradient, and agrees to `kTurnSpeedTol`, gives its own `τ` to
both.

**Today.** At a state switch, `τ` comes from central differences of the
residual, each a step of 1e-6 of what it moves (`residual_flow`,
`residual_shift`, `residual_dtstar`), and a crossing is refused as tangent where
`|ġ|` is under 1e-8 of its terms (`kTransversalityRelFloor`). `f⁻` and `f⁺` are
read at `x ± δt·f` and carried back to the surface from ±2δt, and whether the
crossing jumps is judged for each reaction that reads it (#763, #917;
[Forward-sensitivity terms](sensitivity-terms.md) §5). A crossing read as
continuous gets no jump, and the same δt restart. At a time or clock switch,
`apply_switch_sensitivity_jump` reads `f⁻` and `f⁺` by nudging the clock 64 ulp,
with `τ` from SymPy before the run. An event's jump is
`apply_event_sensitivity_jump`, and its trigger's `τ` comes from the same
differences where the trigger goes smoothly through its surface, and from the
search above where it steps there or is flat (`state_trigger_dtstar`, #1804).

**Checked by.** Every column point at a jump: `time_window`, `pulse_time`,
`pulse_clock` (#1997, #2000), `step_time`, `step_clock`, `step_state`,
`sawtooth_time`, `sawtooth_clock`, `sawtooth_coupled`, `clock_step` (#1984: a
row on the crossing loses the jump, silently), `coupling_window`,
`coupling_sawtooth`, `coupling_step`, `residual_diff`, `residual_product`,
`residual_sum`, `residual_feedback`, `coincident_sum` (#2003),
`table_step_switch_time`, `clock_step_weak`, `clock_sawtooth_weak` and
`clock_sawtooth_literal`, whose columns come back wrong (#1779), and the events' own jumps: `event_state_reset`,
`event_cross_switch`, `event_clock_reset` and `event_trigger_step` (#1804,
fixed: `dB/dT0` was `-(T0+1)/T0` for -1). At a bend, no jump: `triangle_time`,
`triangle_clock`, `coupling_triangle`, `clock_triangle_weak` (#1779),
`min_state`, `abs_state` (#1999), `decay_bend` and `counter_onset_sbml`
(#1807). Near a graze: `graze_near` (two crossings where |ġ| is 0.077, and the
peak just missed) and `graze_close` (|ġ| = 0.02, its error the problem's own
conditioning). Where a column has no value, a refusal owed:
`table_kink_switch_time` (a switch time on a table's kink) and `graze_exact` (a
grazing jump's moving columns, returned today, or refused as come to rest:
#2079). The
suite's branch-by-branch reference applies the same formulas at 30 digits, by
its own code (`_branchwise.py`).

### G6. A row is reported at the time asked

**Owed (D1).** A row asked for at t reports the solution at t: the double asked
for, never the time of a stop near it (#1799). Rows do not move crossings or
stops, and a row within roundoff of the start or of a restart is owed like any
other (#1646: a sensitivity run refuses one today, or fails with `CV_TOO_CLOSE`
at the next). At a row exactly on a crossing the two sides differ (the columns
jump there, and the species too at an event), and the row reports the side D1
decides. A row a double from a crossing is on its own side of it (D2).

**Today.** Today's side depends on the kind of crossing. A probe of one plain
and one sensitivity point per case (rtol 1e-8, the `aligned31` grid, the first
row, main at 43cfa329) gave the right-hand limit at every time switch
(`time_window`, `pulse_time`, `step_time`, `switch_event`, …) and at the clock
crossings of `pulse_clock`, `step_clock`, `coupling_window` and `coupling_step`;
the left-hand limit at every state crossing (`step_state`, the four `residual_*`
cases, `coincident_state`) and at `clock_step`'s crossing on #1776's residual;
and both within one run at a state event (`event_state_reset`'s plain run: one
row left, five right). A run locates a state crossing at or just past its own
crossing (G3), which puts a row at the true time before it. #1799: a
sensitivity run records a row up to 1e-12 short of the time asked, on a stop or
a crossing the clock carries: it takes the row at the time the run stands
(`t_row` in `CvodeSimulator::run`).

**Checked by.** Every `sampled` grid, whose times are each checked to the bit:
`table_step_switch_time`, `table_kink_switch_time`, `late_switch`,
`event_touch_tie`, `event_row_short` and `event_trigger_step`. Every `aligned`
and `offset` grid, with a row on each crossing and a hair either side: #1799's
120 marks lie on `gauss_time`, `gauss_clock`, `triangle_time`, `step_state`,
`sawtooth_coupled`, `clock_step`, `coincident_and`, `coincident_sum`,
`event_clock_reset`, `event_row_short`, `coupling_window` and
`coupling_triangle`, and `clock_step`'s `aligned2` grid holds #1984. #1646's
marks are on `coincident_sum` and `switch_event`, where two rows sit a double
apart. AMICI reports every row at the time asked, so it cannot move one: that
shows a design reporting at the asked time is free of #1799, not that CVODES is.

**One exception, past CVODE's reach.** The held engine sizes CVODES's first step
after a restart for its next scheduled stop or the end of the run, never for a
row, so in a run with state switches to find, the rows asked for do not move its
steps. Where that is more than 1e26 of the model's time scales away, CVODES would
lose the run on that step (#1943): there the first step is sized for the next
row, as today's engine sizes every one, and the run is refused where the row is
that far away too (#2428).

### G7. One instant, one batch

**Owed.** Everything that happens at one instant is applied as one batch:

1. **Gather** every scheduled stop at the instant and every root CVODES reports
   there. State crossings within the root finder's tolerance of each other are
   one instant.
2. **Flip the located crossings.** Each takes its new branch from the crossing,
   not by reading its condition again at `t*` (where `time() > c` still reads
   false): a time switch the side that holds just after `t*`, a state switch the
   side G9's rule gives from its record, which also says whether it crosses,
   slides or parks.
3. **Fire the events**, highest priority first, ties broken at random by the
   run's seeded generator, each assignment reading the state its
   `useValuesFromTriggerTime` names ([Forward-sensitivity
   terms](sensitivity-terms.md) §4).
4. **Read again every state switch whose inputs the events or another switch's
   flip changed**, as `floor((time() % 24)/6)`'s argument falls to 0 where
   `time() % 24` starts again, the ones flipped in step 2 included, at the state
   the events left: a switch whose state is off its surface takes the branch its
   condition gives, and one on its surface the branch G9's rule gives. An event
   can move the state across a surface with no root (`event_cross_switch`), or
   back across one just crossed. A time switch, and a clock switch under D7, is
   not read again: its branch follows its schedule (G2). Where an event changed
   a value it reads, the schedule is worked out again and the branch set to what
   it gives just after this instant: an event that lowers c below the time in
   `time() > c` flips it now.
5. **Repeat 3 and 4** while the batch makes another trigger true (a cascade),
   within the events' own guards (G10).
6. **Jump the columns once**, by the composition of the batch's events and flips
   ([Forward-sensitivity terms](sensitivity-terms.md) §4, then §5's
   coincident-event form): the flows before the batch on the old branches at
   `x⁻`, and the flows after it on the new branches at `x⁺`, a slide's flow
   being its sliding field `f_s` (G8).
7. **Schedule again** every stop the batch moved (G2), and restart once, at this
   instant, each slide in its sliding mode.
8. **Ask the stop conditions** of the state the batch leaves (D18). Where one
   holds, the run ends at this instant, on a row that reports that state.

Where the result depends on the order of two crossings at one instant, a column
that moves one of them has no derivative there. Where both instants are known
from the time alone, the run owes the one-sided derivative for the parameter
increasing, and a warning (D20). Elsewhere it owes the column's refusal (D12).
Where the order does not matter, as in the additive pair of `coincident_sum`, it
owes the answer. Two instants a double apart are D2's.
Where step 3 draws the order of events tied in priority, a run's columns are the
derivatives of the result that its draw gives.

**Today.** State-switch roots returned together are one batch (#153), refused
where their `τ` differ by more than 1e-4 (`kStateSwitchTauAgreeTol`). Time and
clock crossings within 64 ulp are one instant, applied in turn and summed
(`same_instant`; `_same_instant` and `_instant_groups` in Python), and stops are
merged (`merge_crossing_stops`). Events fire first (`process_firing_batch`, then
`cascade_triggered_events`), then the state-switch batch. An event and a state
switch on one instant, an event rising inside the restart step, and two events
whose `τ` differ are refused. No code handles two instants a double apart:
#1627 and #2003 appear only as the suite's marks.

**Checked by.** `coincident_sum` (#2003, #1646, #1799), `coincident_and` (a
one-sided value at the tie, D20, and a refusal permitted there and a double from
it), `coincident_state`
(a refusal owed at `th1 = th2`), `switch_event` (#2004, #1646; a refusal owed at
`te = c`), `event_touch_tie` (#1618: a refusal owed at `tau = 2.5`, and the run
returns a value), `event_double_apart` (#1627: two events a double apart share
one stop, and an equality never fires), `event_cross_switch`, `event_clock_reset`
and `parked_event_onto` (an event lands the state on an equality). #945's and
#946's shapes on a state that is no clock: `state_event_tie` (a state crossing on
an event's instant) and `state_time_and` (on a time switch's, in one product),
whose columns owe a refusal at the tie and get it on all but 4 of 480 step
sequences at rtol 1e-12, on the 4-row and aligned grids (none on the others),
where the tie goes unseen and one order's columns come back (#2093); and `state_time_sum` (the same in separate rate laws), whose
columns are owed and come back right, except at rtol 1e-8, where thr's, k's and
th's are refused, the crossing read as within 5e-8 of the time switch or the
state as on its surface at the switch time (#2056). `joint_pair`:
two state switches located together, whose thresholds' columns owe a refusal at
the tie (returned today, #2055), and whose other columns, which move neither
crossing, are refused on some step sequences at rtol 1e-8 and on many at 1e-10
and 1e-12 (#2092). The near ties (D15): `state_event_tie`, `state_time_sum`
and `state_time_and` with the event or the time switch a millionth either side
of t*, within the run's accuracy at loose rtol: the columns the order decides
(`state_event_tie`'s and `state_time_and`'s) are refused at rtol 1e-6 on both
sides, as D15 permits, and come back the true order's at 1e-8 to 1e-12;
`state_time_sum`'s, which the order does not decide, are refused at rtol 1e-6 a
millionth before t*, where no band permits it (#2056), and are right
elsewhere. One batch of many: `many_switches_30`, `many_switches_300` and
`many_switches_3000`, N independent copies of one step switch whose `s = 0`
rows cross all at one instant, a batch of N, and whose `s = 4` rows cross one
at a time (#1781's "many switches" risk, #1727). Their answers are right, but a
copy's error grows with the crossings before its own: at N = 300 and rtol 1e-8,
Y of the last tenth of the copies comes back at a median of 369 times its
tolerance, the first tenth's at 6, and a copy's k column goes past the judge's
1,000 on 3 or 4 of 480 runs at rtol 1e-10 and 1e-12. Their run times are the
record #2059 compares the new engine's with: on main a plain run at rtol 1e-8
takes 0.008 s at N = 30 on the interpreter, and 0.45 s at N = 300 and 91 s at
N = 3,000 on the compiled code, which `ode` takes past 256 species, with the
copies spread; 0.002, 0.22 and 26 s with them crossing at once (medians of 480
runs, twelve at a time on a laptop).
In #1915's
coincident cases every tie that owes a refusal gets one today, by name; #1618's
touch event is the exception. AMICI gives no second opinion on the instants a
double apart: it fails every run of them, plain ones too, with `CV_TOO_CLOSE`.

### G8. A slide is followed by Filippov's rule, or refused by name

**Owed (D4, D5).** A crossing whose record is a slide is not crossed. The run
enters a sliding mode at `t*`, on Filippov's blend of the two flows:

```
f_s = (1 − λ)·f⁻ + λ·f⁺,    λ = ġ⁻ / (ġ⁻ − ġ⁺),    so that g_x·f_s + g_t = 0
```

The state follows `f_s` and stays on the surface. A quantity that reads the
switch's branch reads its weight: λ for the after branch, `1 − λ` for the before
branch (`slide_constant`'s `Y' = [S < lv]` reads the before branch, and grows at
`dn/(amp + dn)`). The slide ends where λ leaves (0, 1), where one side's flow
turns tangent, and the state leaves on that side's branch. The columns:

```
entering        s⁺ = s⁻ + (f⁻ − f_s)·τ
on the slide    s' = (∂f_s/∂x)·s + ∂f_s/∂p,   f_s and λ differentiated as functions of (x, t, p)
leaving         s⁺ = s⁻
```

On the slide the columns stay tangent to the surface, `g_x·s + g_p = 0`, which
an engine can check as it goes. That is the rule the suite's branch-by-branch
reference applies (`Branchwise(slides=True)`). Until the engine computes it, a
sensitivity run may refuse the columns by name once a slide begins
(`SensitivityRefusedDuringRunError`, its message saying the state is held on the
surface), as the suite permits today. A plain run of a slide on one surface is
owed, and never chatters (G10).

A slide on two surfaces at once is owed where the flows read the two branches
apart, so that each surface's own weight fixes the motion: in `slide_pair`, S2's
rate is `if(S2 < 2, up2, -dn2) + k12·if(S1 < 1, 1, -1)`. Where a flow reads the
joint branch (`slide_pair_joint`'s `S1 < 1 && S2 < 2`), Filippov's rule leaves
its weight open between `max(0, w1 + w2 − 1)` and `min(w1, w2)`, and the run is
refused by name, plain runs and columns alike, until #1634's rule lands (D5).

**Today.** A plain run finds a slide from a band of 10√N tolerances about the
surface (`refuse_slide_along_state_switch`, #926, #1452), read 64 ulp out and
widened up to 12 times, and follows it on the blend `w = a_lo/(a_lo − a_hi)`
(`held_slide_rhs`), up to 4 slides at once if they are apart. An SBML model's
threshold never takes that path (#2023). A sensitivity run refuses a slide
(`SensitivityRefusedDuringRunError`: it "slides along the switching surface, on
neither branch").

**Checked by.** `slide_constant`, `slide_species`, `slide_species_sbml` (#2023:
an SBML threshold over the state never slides), `slide_time` (#2022:
`CV_CONV_FAILURE` at rtol 1e-12 on some step sequences), `slide_exit` (#2025: off
the surface 1.25e-8 high; #2028: `CV_CONV_FAILURE` in place of the refusal),
`slide_curved` (#2021: chatters for 17 million steps), `slide_pair` and
`slide_pair_joint` (#1634: two slides that act on each other chatter; the joint
case has no reference, and its columns owe a refusal); `surface_start`'s slide (a
state that starts on the surface, followed today) and `surface_event`'s (one an
event leaves there, in Antimony, which chatters: #2023; its te's, xr's and th's
columns are refused as by parameters, not as a slide, #2056). AMICI has no sliding mode
and fails every slide, so the references are the closed forms and the
branch-by-branch Filippov reference alone.

### G9. A state on its surface is on the side its branch says

**Owed.** A state exactly on a surface is not ambiguous: the branch variable says
which side the run is on. Wherever a switch's state is on its surface at an
instant (at the start, where an event leaves it, or at its own located
crossing), its branch is chosen from the two flows, as the record classifies
them. Start from the branch the condition as written gives, W, and call the
other O. Each flow either carries the state off the surface to one side, or
holds it on the surface (a normal speed `ġ` zero to within its rounding, a
number for [#1917's
table](tolerance-table.md#the-numbers-the-contract-leaves-to-this-table)):

1. W's flow carries it to O's side, and O's flow carries it on into O's side:
   O's branch, and the state crosses;
2. W's flow carries it to O's side, and O's flow points back into the surface:
   a slide (G8);
3. W's flow carries it to O's side, and O's flow holds it: parked on O's
   branch;
4. W's flow carries it into W's own side, and O's flow points into the surface
   or holds it: W's branch, and the state leaves on W's side;
5. W's flow holds it, and O's flow points into the surface or holds it: parked
   on W's branch;
6. W's flow carries it into W's side or holds it, while O's flow carries it
   into O's side: more than one solution leaves the surface, and the condition
   as written decides (D13).

Switches located together are classified together: each one's flows are read
with the others on the branches this rule gives them, and where that leaves a
slide on two surfaces at once, G8 and D5 apply.

On its surface means g is 0 to the bit at the start or after an event, and at a
located crossing within the root finder's bracket. A parked state stays on its
branch, and no band, zero hold or landing ladder decides which. It leaves when
something takes it off (a time switch, an event, its own flow turning), and its
leaving is a crossing like any other (G3). An equality, `B == 0`, holds exactly
while the state sits on it, and flips where the state leaves. A state that comes
to an equality's value from off it, where the rates there would hold it but those
on both sides take it on the same way, passes: `if(I == 4, 0, b·I)` is 0 for one
instant (*added 2026-12-29, #2060*). It stays only where going on would take an
empty species below 0, as in `if(X == 0, 0, k)`, written for X to stop at 0. What a
rate rule moves can be below 0, and passes there too. A state that comes near a
threshold and never reaches it never takes the far branch (#1451), and a slow approach
is not a rest (#1991).

Refusals permitted, as the suite permits them today: a stretch parked on a
surface whose exit lies inside the run may refuse the columns that move its exit
(#1279's rule), and must be answered where it outlasts the run. One test of rest
stays, for #1548's refusal: a state at rest within the run's tolerance of a
surface, closer than G11's accuracy can tell apart from it, may be refused as
come to rest, and must never take the far branch silently. That holds for what an
event reads too, of a switch that no rate reads: where its trigger, what it
assigns, its delay or its priority would differ between the two sides of a
surface that the state rests on, the run is refused, and only if that event then
does something (*added 2027-01-02*). A threshold that only an output reads
refuses no run.

**Today.** Beside G1's zero hold and hold, an equality is rooted only while its
residual is exactly 0.0, and an exit no stop covers is refused
(`judge_held_equality_exit`, #1279). #1548's rest refusal
(`refuse_rest_on_state_switch`) refuses a state within 4√N tolerances of a
surface that no side's flow carries off, where the rate law jumps. #1451 has no
code of its own.

**Checked by.** `parked_on_surface`, `parked_event_onto` (#2020: Y comes back
0.0145 short, as if B left 0 early), `parked_zero_window` (#1798: a zero-width
window the state sits on loses its exit's columns), `parked_asymptote` (#1451's
mechanism, and #1548's permitted refusal at a gap of 1e-12), `slow_threshold_run`
(#1991, #1989) and `steady_slow_threshold` (#1796). G9's six kinds, each a row:
`surface_start` (a state that starts on its surface) and `surface_event` (one
that an event leaves there; its `cross` row is an event that lands a state on a
surface its flows carry it across). Their plain runs are right, and k0's and
k1's columns say which branch held, on every kind but the slide: there the
columns are refused by name (as D4 permits), and after an event, in Antimony,
the plain run chatters (#2023). A column that moves the state off the
surface comes back one-sided, where it has no derivative and its refusal is
owed (#2055 at the start, #2056 after an event), except on the slide, which owes
none, and after an event at `park_o`, where they are refused as owed, read as a
crossing within about 5 times rtol of the event; and so
does a flow's column (a's or b's) on a border of the kinds, which sorts the state
into a neighboring kind; where W's flow carries the state to O's side, te's
column, which has a value, is refused (#2056). `joint_pair`: two switches
located together, classified together; `joint_corner`, the same pair where that
classification has two solutions, which owes a refusal by name (D16): on main
the run chatters at the corner until its budget runs out at p = q = -1 (c1's and
c2's columns refused by parameters at some rtols), and at p = -2, q = -0.5
returns one of the two answers, Z on and X back, with no warning (#2055).
AMICI fails the parked
states, reading equalities as true after the state leaves, so it gives no second
opinion here.

### G10. Chattering and Zeno behavior end in a named refusal

**Owed (D6).** A run never spends its budget flipping one switch back and forth.
That happens two ways:

- **chattering**: a slide that is not followed, so the branch flips at every
  step. Under G8 that is a slide the record misread: a curved surface, or a flow
  nearly tangent on one side;
- **Zeno behavior**: one switch's crossings accumulate toward an instant, each
  gap a fraction of the last, so that infinitely many fall before it.

The engine counts each switch's crossings. When they accumulate by D6's rule,
the run is refused by name, with the switch, the instant and the count (K, the
floor and what else the guard asks are in [the tolerance
table](tolerance-table.md#the-new-engines-constants), #2057). The
guard must never trip on crossings that are many but spread out:
`event_state_reset`'s 16 firings and `periodic_window`'s periods. Events keep
their own guards (D6).

An event that sets what its own trigger reads back onto the threshold, where the
flow makes the trigger true again at once, fires without end at one instant, and the
run is refused (*added 2026-12-29, #2060*): `at (N > 3): N = 3` where N grows. A
species that has decayed to 0 is below 0 by the solver's error alone, and a run
goes on with `at (V < 0): V = 0`, as long as V stays within the errors of the run.

**Today.** A rate-law switch has no count of its crossings: G1's holds and the
slide band are the only defence, and a slide they miss chatters until the run's
budget runs out, as a `SimulationTimeout` or too much work. Events have two
guards. An event that fires 50 times as a clamp goes dormant (`CHATTER_LIMIT`,
GH #95), and 100,000 batches in a row, each within CVODES's root tolerance of the
last, raise a `SimulationError` that names Zeno behavior (`CASCADE_LIMIT`,
#1158). The steady-state solver drops its roots after 1,000 restarts
(`MAX_ROOT_RESTARTS`).

**Checked by.** The chattering slides: `slide_curved` (#2021),
`slide_species_sbml` (#2023: 45.6 million steps at rtol 1e-6), `slide_species`
(#2030: 1.6 million steps on some step sequences, where others take 50),
`slide_pair` and `slide_pair_joint` (#1634). Zeno behavior: `zeno_time`, whose
`sin(1/(T - t))` crossings accumulate at T (refused today as `run.failed` in
plain runs and its k column as unsupported, #2082, where D6 owes
`solver.chattering`). It is a time switch, and its gaps go as 1/(πn²), so their
ratio tends to 1: they fall under D6 (b)'s floor, not under "each gap a fraction
of the last" above. That clause, on a state switch, is `zeno_state`'s: the
twisting oscillator x'' = -a·sign(x) - b·sign(x'), a > b > 0, as two species,
whose crossings of both its surfaces come each q = sqrt((a - b)/(a + b)) times
the gap before the last, and accumulate at a time worked out in closed form.
Every window reaches it, so every point owes D6's refusal whatever K and the
floor come to be; today every run of its 72 points is refused as come to rest
on the surface, `run.failed` (#2057), but at rtol 1e-12, where a's and b's
columns are refused by parameters first, the state held within a few ulp of
the surface (6 points). Not to trip: `event_state_reset`,
`periodic_window` and `many_crossings`, one switch on a clock's state crossed 300
times (#2080: kx's, w's and c's columns are refused as a tie with themselves;
k's, with a row on each crossing, comes back with those rows moved off their
times, late or short: #1799's kind).

### G11. The accuracy owed, and the floor

**Owed (D3).** Each species and each column within the case's allowance: the
largest distance from the reference over the window, in units of
`atol + rtol·peak` (for a column, `atol/|p|`), within k, which is 1e3 unless the
case states another with its reason (`Judge.why`); and the convergence rows,
where the case keeps them: the error falls as rtol does. A judge above the
default is owed only where it measures a floor, and every one is reviewed once
phase 3 lands (D3).

**The floor, a limit.** Measured on the suite:

- At rtol 1e-12, the narrow pulses' passing points reach 2.15e3 to 2.33e3 times
  their tolerance, and the Gaussian on the clock, which has no switch at all,
  2.13e3. So the narrow pulses take k = 5e3 at every rtol, and a switch's error
  smaller than that is out of the suite's reach at rtol 1e-12.
- The one limit AMICI shares, by #2036's rule: `gauss_clock`'s dX/dw at rtol
  1e-12 on its `u31`, `aligned31` and `offset31` grids. Over all their runs, the
  two engines' medians are 4,480 and 4,220 times its tolerance, just under the
  case's k = 5e3, and they go past it on 211 and 202 of 480 runs.
- `clock_step`'s columns at rtol 1e-12 on the `u4` grid (#1985): CVODES's columns
  have a floor there that AMICI reaches on 123 of 480 runs and bngsim on all. The
  floor is a limit; reaching it on every run is bngsim's.

A state crossing is located only to the run's own accuracy (G3), so a row a hair
from one may read either side. The suite's `offset31` grids take a hair of 1e-4
of `t*` on state crossings for that reason.

**Checked by.** Every case's judge and convergence rows; `gauss_time` and
`gauss_clock` for the floor; `clock_step` and `coupling_step` (#1985) and
`late_switch` (#1836) for columns that stop converging.

### G12. Every path keeps the same branch rules

**Owed (D9).** The compiled right-hand side (generated C), the interpreter
(ExprTk), the JAX path (`run_diffrax`, `differentiable_solve`) and the
steady-state solver (`steady_state()`, by integration and by Newton) all read
#1922's one switch table, keep the same branch rules (`>` against `>=`, `==`,
G9's rule on a surface), and stop at the same crossings. So do the loaders: a
model read from `.net`, SBML or Antimony gives the same table. A path that
cannot follow a switch refuses it by name, and never steps over it.

- **Compiled and interpreted** are one engine with two emitters of the same tree
  (#1919, #1921), so every evaluation uses the same branch.
- **Steady state by integration** runs the time-course engine, so a crossing on
  the way to rest is a crossing.
- **Steady state by Newton** solves on a fixed branch vector. Its root is a
  steady state only if every surface's sign there agrees with the branch it was
  solved on. Where one does not, it is solved again on the branches the signs
  give, and refused by name when they do not settle (D9).
- **JAX** splits a run at the schedule's crossings and smooth pulses (#1795,
  #2058), the stops the ODE path takes, and refuses state switches and events by
  name (`_diffrax_solver.py`), until a later child gives it located crossings
  (D9).

**Today.** The compiled and interpreted paths differ only in the right-hand
side. Both compare live, and the generated C matches ExprTk to the bit
(`-ffp-contract=off`); the roots, stops, restart tests and probes use the ExprTk
evaluator on both. `run_diffrax` splits the run at the crossing schedule's
crossings and pulses and holds each branch over a piece, on either engine's
setting (#2058); it refuses events and state switches, and reads an equality on
the state, such as a guard against a zero, as it goes. `differentiable_solve`
runs the CVODES path, on the engine its `switches` names. `steady_state()` on
today's engine by integration roots the state switches and restarts unmoved,
with no time stops; by Newton it compares live, with no roots. On the held engine
it owes and gives all of the above ([the held engine's
page](held-engine.md#the-steady-state-2058)).

**Checked by.** The compiled code and the interpreter: `ode` leaves codegen to
bngsim, which starts it at 256 species, so on the suite's models `ode`'s plain
runs are the interpreter's and its column runs the compiled code's (the
interpreter takes no columns). That holds on a freshly loaded model: bngsim
keeps the code a column run compiles on the model, and a later plain run on it
runs that code. Until #2046 the suite ran every point of a case on one model,
compiled first for its column sets, so `ode`'s plain points ran on the compiled
code (6,211 of main's 6,447 plain rows that returned), and the interpreter only
where a case sweeps no columns; each run type now has a model of its own. Since
#2046 every case with a state switch also runs each plain point on the compiled
code (`Axes.plain_engines`), beside its `ode` point: 5,685 points in 70
cases at #2046, and 5,745 in 73 since #2071, all but four that
`_cases/gap3.py` names with its reason:
`cube_switch`, which runs both already (#1989 on both; the compiled run never
took the switch until #1802 was fixed), a case whose plain run is not swept, and the two copies
of many switches past 256 species. The two agree. At #2046, the 5,315 twins
whose interpreter point was run 480 times beside them give the same outcomes on
its runs, and the 5,081 judged on every run the same errors, but for one point that
fails every run on both, timed out or CVODE's `CV_CONV_FAILURE` in another mix
(`slide_curved[b=3.0]` at rtol 1e-12 on u31); the base row at rtol 1e-8 comes
back the same bit for bit in each of the 60 twinned cases where both return; the
126 points that time out on the interpreter (run 24 times) fail every run on the
compiled code too; and the interpreter's plain points have the flip table's
entries the compiled code's had, and the twins the 12 that earlier reviews' own
draws found. The other 244 twins are of older cases that sweep no columns, whose
`ode` points ran on the interpreter all along. #2071's 60 twins, of the band
cases, pass on as many of its 480 runs as their interpreter points do, each of
them. The JAX path:
`diffrax_gaussian` (#1795, a smooth pulse with no switch, stepped over until
#2058), `diffrax_window`
(the time-window case's pulse, which it splits its run at) and
`diffrax_state` (the step-state case's switch, which it refuses by name, a
`UsageError` with the code `usage.method_unsupported`, as D9 owes). The
steady-state solver, all of whose cases the held engine passes (#2058):
`steady_counter_window` (#1794: today's `steady_state()` steps over
a window on a clock, A = 1.0 for 0.368, `converged=True`) and
`steady_clock_window` (the same window on clocks at rates 2 and 0.5, which it
gets right, by integration only: the rest depends on the path through the
window, which a root on a fixed branch vector does not see);
`steady_slow_threshold` (#1796: today's stalls one ulp short of a slowly approached
threshold); `steady_switch` (a rest on the branch it starts on, and
one past a crossing, by both methods: right on both engines); `steady_slide` (a
slide's rest, by integration: today's comes back right but with
`converged=False`) and
`steady_slide_newton` (the same by Newton, whose branches do not settle there,
so D9 owes a refusal by name: today's returns the rest with
`converged=False`, and the held engine refuses it as
`solver.branches_not_settled`). `counter_onset_sbml` (#1807: the SBML loader's extra
root breaks a clock pulse's onset column), `slide_species_sbml` (#2023), and
`band_window_sbml` and `band_window_event` (D14: G3's pair of crossings in one
step written as SBML, whose conditions today's screen does not read) for the
loaders.

## Refusals

A refusal is told apart by its type, or, where its class is a plain
`SimulationError`, by its stable code or its message (#1548's rest, D6's guard).
The classes are in `python/bngsim/_exceptions.py` and the codes in
`docs/reference/error-codes.md`. The suite held an owed refusal only to
`SensitivityUnsupportedError` or a subclass; since #2046 it also holds one to a
plain `SimulationError` by its code (`Owed.code`: D6's, D8's, D16's), and to
another path's refusal (the JAX path's `UsageError`). This record owes
the narrower classes below (D12).

| where | owed or permitted | class (code) | guarantee | cases |
|---|---|---|---|---|
| a column at a tie whose order decides the result, where one of the crossings is of the state or an event's (*narrowed 2026-12-29, #2060*) | owed | `SensitivityRefusedForParametersError` (`sens.refused_for_parameters`), D12 | G5, G7 | `coincident_state`, `switch_event`, `event_touch_tie` (#1618: it returns a value), `joint_pair` (returned, #2055), `state_event_tie` and `state_time_and` (returned on 4 of 480 step sequences at rtol 1e-12, on the 4-row and aligned grids, #2093) |
| a column at a tie of switch times whose order decides the result, or of a switch time on a table's kink, which has a one-sided value (D20) (*added 2026-12-29, #2060*) | permitted, on today's engine | `SensitivityRefusedForParametersError` | G5, G7 | `coincident_and`, `table_kink_switch_time` (#1797: today's engine returns -0.875, which is neither side) |
| a column of a parameter at a kink of a crossing time, where the comparison that picks the time's closed form holds with its two sides equal: `time() > max(c, e)` at c = e, or `(time() - c)·(time() - e) > 0` at c = e, a double root with two crossings on one side and none on the other | owed | `SensitivityRefusedForParametersError` (`sens.refused_for_parameters`), D12 | G5 | none yet in the suite; the held engine's tests hold both (#2052). Today's engine refuses every column of the run (`SensitivityUnsupportedError`) |
| a column of a grazing jump that it moves (`ġ⁻` zero) | owed | `SensitivityRefusedForParametersError`, D12 | G5 | `graze_exact` (its columns are returned today, or refused as come to rest: #2079) |
| a column of a jump at the edge of a slide that it moves (`ġ⁺` zero) | permitted | `SensitivityRefusedForParametersError` | G5 | none yet |
| a column of a parameter that moves a state across a surface more than one solution leaves | owed | `SensitivityRefusedForParametersError`, D12 | G9, D13 | `surface_start` and `surface_event`, D13's rows (returned one-sided: #2055, #2056) |
| a column that moves a state on its surface (at the start, or where an event leaves it) off it, at G9's other kinds, whose one-sided derivatives differ: a kink, which the suite owes a refusal at as at any other (#2046); and a flow's column on a border of the kinds, which sorts the state into a neighboring kind | owed | `SensitivityRefusedForParametersError`, D12 | G9 | `surface_start` and `surface_event` (returned one-sided: #2055, #2056; refused as owed after an event at `park_o`); on the slide the columns have values, and their refusal is permitted (D4). The corner of `hypot(u, v)`, where u and v are both 0, is one with no switch: `test_hypot_corner.py` (#2538) |
| a column an ulp from such a tie, where it has a value | permitted (D2) | `SensitivityRefusedForParametersError` | G7 | `coincident_and`, `coincident_state`, `switch_event` |
| a column whose value two crossings' order decides, where a state crossing falls within the run's own accuracy of an event's or a time switch's instant but not on it; a column returned must be the true order's | permitted (D15) | `SensitivityRefusedForParametersError` | G7 | `state_event_tie` and `state_time_and`, their rows a millionth either side of t* (refused at rtol 1e-6, the true order's from 1e-8) |
| the columns of a slide, until the engine computes them | permitted (D4) | `SensitivityRefusedDuringRunError` (`sens.refused_during_run`) | G8 | `slide_constant`, `slide_species`, `slide_species_sbml`, `slide_time`, `slide_exit`, `slide_curved` |
| a flow that reads two slides' joint branch | owed (D5) | a plain run: a `SimulationError` with the code `solver.slide_not_unique`, naming the switches, the instant and what reads them; the columns: `SensitivityRefusedDuringRunError` | G8 | `slide_pair_joint` (its columns are refused today; its plain runs chatter: #1634) |
| the columns of a parked stretch whose exit lies inside the run | permitted | `SensitivityRefusedForParametersError` (`parked_on_surface`), or `SensitivityRefusedDuringRunError` naming the branch it holds (`parked_event_onto`) | G9 | `parked_on_surface`, `parked_event_onto` |
| a state at rest within the tolerance of a step | permitted | `SimulationError`, its message saying it came to rest on the surface (#1548) | G9 | `parked_asymptote` (refusing a slow approach that is not at rest is #1991's bug: `slow_threshold_run`) |
| an event that reads a switch with the state at rest on it, and does another thing on the other side (*added 2027-01-02*) | owed | `SimulationError`, its message naming the event and what would differ | G9 | none yet in the suite; `python/tests/test_held_event_reads_at_rest.py` |
| an event whose whole trigger is an equality of the time that no double near its instant satisfies: `at (time - 1 == 1.3)`, since 2.3 - 1 is 1.2999999999999998 (*added 2026-12-29, #2060*) | owed | `SimulationError` (`run.failed`) at the instant, naming the event and what to write instead, as on today's engine | G7 | none; `python/tests/test_held_equality_of_time.py` |
| chattering or Zeno behavior | owed (D6) | `SimulationError` with the code `solver.chattering`, naming the switch, the instant and the count | G10 | the chattering slides, `zeno_time` (today `run.failed` in plain runs, and its k column refused as unsupported: #2082), `zeno_state` (today `run.failed`, come to rest on the surface, or at rtol 1e-12 a's and b's columns refused by parameters: #2057) |
| two switches located together whose joint classification has more than one solution | owed (D16) | `SimulationError` with the code `solver.branch_not_unique`, naming the switches and the instant | G9 | `joint_corner` (today it chatters to its budget, or returns one answer with no warning: #2055) |
| a branch that is not finite on its own surface and has no limit there, where a run arrives at it (`ln(X)`, or `1/X`; `X·ln(X)` goes to 0), or that has no finite integral from it, where a run leaves it (`1/X`) | owed (D8) | a `SimulationError` with the code `solver.branch_not_finite`, naming the switch | G1 | `log_surface` (its plain runs return a value today) |
| a column that is not finite, because a crossing sets a branch whose derivative in the parameter is infinite: `if(time() > c, k1·sqrt(p), 0)` at p = 0, whose column of p is infinite from c on | owed | a `SimulationError` with the code `solver.branch_not_finite`, naming the column, the switch and the species | G1 | none yet in the suite; the held engine's tests hold it (#2052). Today's engine fails with `solver.failed` |
| a column whose crossing time's derivative evaluates to a value that is not finite, though the derivative exists: `t0 + d·x^hh` at x = 0, whose derivative in hh, `x^hh·ln(x)`, evaluates to NaN where the true one is 0 | permitted | `SensitivityRefusedForParametersError` (`sens.refused_for_parameters`) | G5 | none; one network in the local corpus (#2052). Today's engine returns the right 0 |
| a switch a path cannot follow | owed | that path's refusal (D9) | G12 | `diffrax_state` (the JAX path's `UsageError`, `usage.method_unsupported`, which it gives today) |
| a steady state Newton's branches do not settle on: its root on each branch vector lies where the signs give another | owed (D9) | a `SimulationError` with the code `solver.branches_not_settled` (#2058), naming the switches | G12 | `steady_slide_newton` (on today's engine the rest comes back with `converged=False`) |

A refusal is never a way out of a point the engine owes. A plain run of a
transversal crossing, the columns of a tie whose order does not matter, and a
slide's plain run are all owed. So are the columns of a pulse whose column's
right-hand side is infinite where it starts or ends, as `((t - on)/D)^0.1` and
`(1 - (t - on)/D)^0.1` are: the columns are finite, and today's engine gives them.

## Beyond phase 3: delays and algebraic constraints

Both are out of #1781's scope. The contract names what they will ask of the
crossing handling and of the integrator's interface, so that phase 3 does not
shut them out.

**Delays** (#525 for SBML's `delay()`, #505 for BNGL; the SBML loader refuses
`delay()` today, in `_check_unsupported_constructs`). A jump at `t*` in a delayed
input comes back at `t* + τ_d`, `t* + 2τ_d` and so on: a delay solver's breaking
points. They are scheduled stops added during the run, which G2's scheduler must
take, as it takes a stop an event moves. #1922 marks a switch that reads a
delayed value.

A delayed read also needs the solution at earlier times, which the interface
does not give today: `restart` drops the solver's own step history (G4), and
CVODES' dense output (`CVodeGetDky`) reaches back only over its last step. So a
delay solver needs a record of past states:

- each step the solver takes adds its interpolant, at the step's own order, so
  that `x(t − τ_d)` is read to the run's accuracy. The record reaches back as
  far as the largest delay, and older steps can be dropped;
- a restart keeps the record. A crossing ends the solver's step history, not
  the run's past;
- where an instant jumps the state (an event's assignment), the record holds
  both sides, `x⁻` and `x⁺`, at `t*`. A read at exactly `t*` takes the side of
  the stretch it is made in: the stretch that ends at `t* + τ_d` reads `x⁻`,
  and the one that starts there reads `x⁺`. So the jump comes back as a jump,
  and that breaking point is a crossing in its own right, whose time moves with
  `∂t*/∂p + ∂τ_d/∂p`;
- the record holds the columns too, with both sides of each jump G5 gives them.
  A column's equation gains a term in `s(t − τ_d)`, and where `τ_d` is itself a
  column's parameter, one in `−ẋ(t − τ_d)·∂τ_d/∂p` (#525's second stage);
- before the run's start, the record gives the model's value there (the initial
  value, as the SBML test suite's references take it). A run that continues
  another reads the earlier run's record, or is refused by name; it never reads
  the initial value in its place.

Only the integrator sees each step, so the record is the integrator's to keep,
and the right-hand side reads it. This is a sketch for #525 and #505 to derive
and test, not a guarantee. What phase 3 owes now is to leave room for it: the
interface can gain the call that reads the record, and nothing in the run loop
may take a restart to forget the past.

**Algebraic constraints** (#2032 for SBML's algebraic rules and fast reactions on
IDAS, #2033 for BNGL; lanl/ssys's GMA and S-system recasts need them too; bngsim
builds no IDAS today). A restart in a semi-explicit index-1 system
`x' = f(x, z, t, p; b)`, `0 = c(x, z, t, p; b)`, with a surface
`g(x, z, t, p) = 0`, owes more than in an ODE:

- x is continuous, and z is solved again on the new branch for consistency
  (IDAS's `IDACalcIC`), so z may jump;
- the record holds `z⁻` and `z⁺`. The surface may read z, so its rate takes z's
  along the constraint: `ġ⁻ = g_x·f⁻ + g_z·ż⁻ + g_t`, with
  `ż⁻ = −c_z⁻¹·(c_x·f⁻ + c_t)` on the old branch, and
  `τ = −(g_p + g_x·s_x⁻ + g_z·s_z⁻) / ġ⁻`;
- the x columns jump by G5's formula, with `f⁻` and `f⁺` read at `(x, z⁻)` and
  `(x, z⁺)`, and the z columns are solved from the new branch's constraint,
  `c_x·s_x⁺ + c_z·s_z⁺ + c_p = 0`;
- a flip after which the constraint has no solution (`c_z` singular) is refused
  by name.

This is a sketch for #2032 to derive and test, not a guarantee. What phase 3
owes now is the interface: it writes the crossing handling against one that
CVODES and IDAS can both sit under (#1781's comment "Decisions for after this
plan").

## What phase 3 keeps besides

- **The switch analysis is done once per model.** A run's own work at a
  crossing is numeric. Today every sensitivity run on a model with a time switch
  solves each crossing again in SymPy (`compute_switch_time_sens`), about 80% of
  a `coupling_window` run (#1781's comment "Measured while running AMICI on the
  suite").
- **A solver option selects the new engine**, not an environment variable, and
  the old engine stays the default until the new one is at parity or better.
- **Every number the engine needs to decide a crossing** (when `ġ` is zero, D6's
  rule, when two state crossings are one instant) is an entry in
  [#1917's tolerance
  table](tolerance-table.md#the-numbers-the-contract-leaves-to-this-table),
  with its derivation and the test that pins it.
- **One deliberate re-baseline** of the nightly, with the comparison below as its
  reason.

## How phase 3 is judged against this record

The suite's README, "How phase 3's engine is to be judged", sets out the method:
record main and the new engine on the same machine and draw set, the new engine
by its solver option, and compare the two records. What counts as passing
(D10):

- every point AMICI puts on bngsim's design (636 marks, 165 flips and 17 other
  points) passes on every draw, or what is left of its failure is filed;
- no point's failure rate rises beyond the draws, unless a decision here moves it
  (D1's side, D2's instants), and each such point is listed;
- every failure type new to a point is filed or explained, even on one run;
- the pooled rate of rare failures is no higher than main's in any family;
- the limits of G11 are not counted;
- the corpora's parity with BNG, RoadRunner and AMICI holds or improves;
- runs are no slower, and sensitivity runs on switch models are compared with
  #2036's AMICI runs.

The verdict (#2059) is in
[`parity_checks/held_engine/d10-judgement/REPORT.md`](https://github.com/lanl/bngsim/blob/main/parity_checks/held_engine/d10-judgement/REPORT.md).

The bar is main, not AMICI. Where AMICI does worse than bngsim, the new engine
must not inherit its failures: on the bends, the residuals and the parked states
AMICI's rare failures outnumber bngsim's, and it fails every slide, every tie a
double apart, the triangles' corners and a crossing that lands on an output time
(the README's "Where AMICI fails").

## Decisions

The maintainer took D1 to D13 on 2026-11-29, D15 and D16 on 2026-11-30, D14 on
2026-12-04, D17 on 2026-12-21, D18 on 2026-12-27 and D19 and D20 on 2026-12-29,
each as proposed, and D8 as (b) once the corpora were counted.
The options not taken stay listed with each, and why.

**D1. What a row exactly on a crossing reports** (G6). At a row on a jump whose
time a column moves, the column has no derivative at all: moving the parameter
moves the crossing to one side of the row or the other, so the two limits are
the two one-sided derivatives. By the suite's own rule a refusal would be owed.
At a bend the two limits agree, and there is nothing to decide.

*On a crossing whose instant is known to the bit* (a time crossing, a clock
crossing under D7, a fixed-time event). Options:
- (a) the right-hand limit: the state and columns after everything the instant
  applies. It is what bngsim gives today at time switches and at most clock
  crossings (G6), and what a run restarted at `t*` holds;
- (b) the left-hand limit, before anything the instant applies;
- (c) the side the condition gives at that instant as written: `time() > c` is
  false at c, so the left; `time() >= c` the right;
- (d) refuse the columns that move the crossing, at that row only.

*Decided: (a).* (d) is the strict reading, but a fit with data at a dose time
would be refused, and a gradient-based fit can use a one-sided derivative. With
(a), the suite's judge accepts only the right-hand side at such crossings.

*Revised on 2026-12-18 (#2056):* what a row reads of a switch follows (c), the
side its condition as written gives at that instant, as SBML defines a
piecewise there and today's engine reads it: `time() <= c` and `time() > c` at c
give the side before the crossing, `time() >= c` and `time() < c` the side after
it, and the same on a clock under D7, on the run's first row and on its last;
`time() == c` gives its own value at c. A state switch whose state is on its
own surface at the row, at the run's start or at an instant (`floor(15*X)` at
X = 1, X falling; `X > 1` where an event sets X = 1), reads its condition
there too, not the side G9 starts the run on. An output that reads the switch (a function, an assignment's species) is read
on that side, its columns with it, and so is a switch that reads it:
`max(dose, X)` beside `dose := piecewise(5, time <= 2, 0.5)` reads 5 at 2. What the run integrates is unchanged: it
takes the side after the instant, and the species the integrator carries and
their columns are the right-hand limit (a), after everything the instant
applies. A row after an event reads its switches with what the event wrote:
`at (time >= 2): T = time` puts `time() > T`'s crossing on the row at 2, which
reads the side before it. Under (a) alone, the SBML test suite's 00936,
`S1 := piecewise(sin(10 t), time <= 2, 1)`, gave S1 = 1 at t = 2, where sin(20)
is owed, and a model written only up to the run's end (no otherwise) gave NaN
on its last row.

*On a state crossing or a state-triggered event*, located only to the run's own
accuracy (G3), the run's located `t*` may fall on either side of the time asked.
Options:
- (a) either limit is right, the species included at an event, as the suite's
  judge accepts today;
- (b) the side the run's own located crossing puts the row on, with that
  crossing's time reported beside the row;
- (c) the right-hand limit, by moving the row's reading to the far side when it
  falls within the location's accuracy.

*Decided: (a).* (c) would read the right-hand side for a row the true solution
has not reached.

**D2. Two instants a double apart** (G6, G7). Options:
- (a) two instants, applied in time order, the second without a CVODES step, so
  that CVODES's `CV_TOO_CLOSE` (its refusal of a step too short to take) never
  reaches the caller: a row on each reports its own side;
- (b) one instant: crossings within a few ulps are merged;
- (c) two instants, with the columns that move one across the other refused
  there.

*Decided: (a)* for time crossings and fixed-time events, whose doubles are
exact, with the refusal an ulp from a tie still permitted where the column has two
sides at the tie (`coincident_and`). State crossings within the root finder's
tolerance stay one instant. Under (a), #1627 (two events a double apart share one
stop) and #2003 (the row on one carries the other's jump) stay bugs. Under (b),
#2003's row is right and its marks come out, and #1627's case is the one that is
wrong.

**D3. The accuracy owed above the default** (G11). The judges above k = 1e3
today, each with its reason in its case's `Judge.why`:
- the narrow pulses' k = 5e3 with the window peak, at every rtol, set from
  passing points that reach 2.15e3 to 2.33e3 at rtol 1e-12;
- the clock sawtooths' k = 1e4, where #1998's rows on the jump sit at 3.0e3 to
  7.2e3 and the highest passing point at 6.2e3 to 7.8e3;
- `coupling_window`'s 3e3, between its passing points (1.05e3 at most) and
  #1997's residue (5.89e3 at least);
- `cube_switch`'s k_state = 1e5, since one ulp of A moves its crossing by 2.2e-8;
- `graze_close`'s 5e3 (#2046), two crossings near a graze where |ġ| = 0.02, each
  located only to rtol·X/|ġ|, its worst at 2,450 over 480 draws;
- the convergence rows turned off in many cases, each for its stated reason.

Options:
- (a) owe k = 1e3, except where a case states more from measured runs or a limit
  both engines share; once phase 3 lands, review every judge above the default
  against the new engine's records, keep it where it is the floor, and tighten
  it where it sat above a bngsim bug;
- (b) the judges as they stand are the contract, for good;
- (c) at rtol 1e-12, a narrow feature is owed only that it returns or refuses,
  with no accuracy judged.

*Decided: (a).* The review is a later child of phase 3.

**D4. What phase 3 does on one surface's slide** (G8). Options:
- (a) the sliding mode in plain runs; the columns refused by name once a slide
  begins, their rule a later child;
- (b) both in phase 3;
- (c) every slide refused by name, plain runs too, as AMICI in effect does.

*Decided: (a).* bngsim follows some slides today, and (c) would refuse runs it
answers.

**D5. A flow that reads the joint branch of two slides** (G8, #1634). Options:
- (a) refused by name, plain runs and columns alike, until #1634's rule lands as a
  later child;
- (b) the bilinear rule #1634 proposes now: solve both weights together, so the
  joint branch's weight is `w1·w2`. bngsim's chatter lands there already: a review
  of #1915 found `slide_pair_joint`'s Y2 growing at exactly `w1·w2` at rtol 1e-4.
  The case then gets a closed form;
- (c) refuse every slide on two surfaces, `slide_pair` included.

*Decided: (a), with (b) as the later child.* Piecewise-linear gene-network
models, built from steep switches on several thresholds, slide along the
intersections of their thresholds: a real modeling style, if rare in rule-based
models.

**D6. The chattering and Zeno guard** (G10). The rule's shape:
- (a) a crossing of the same switch again within the root finder's tolerance of
  its last one is first taken as a slide the record misread, and the run enters
  the sliding mode; the run is refused only if the slide cannot hold either.
  This needs D4's sliding mode; under D4 (c), such a re-crossing is refused;
- (b) K crossings of one switch whose gaps shrink geometrically, or fall under a
  floor scaled to the run's time resolution, are Zeno behavior, and refused.

The refusal's type:
- (i) a `SimulationError` with a code of its own (`solver.chattering`), and the
  switch, the instant and the count in its details;
- (ii) a new class under `SimulationError`.

And the events' own guards, apart from it: an event that fires 50 times as a
clamp goes dormant (GH #95), and 100,000 batches at one instant are refused as
Zeno behavior (#1158).

*Decided: (a) and (b), with (i), and the events' guards kept as they are.*
bngsim's codes already tell failures apart without a class for each; the
sensitivity refusals are classes because `compute_all_sensitivities` retries by
type. K and the floor are #1917's (set in #2057). (a) asks for nothing beside the
classification: every crossing is classified afresh, on the flows at its own state,
so a slide the record misread at one crossing is entered at the next, and what is
left to refuse is (b)'s. #95's dormant event is a silent rule that
keeps decay-to-zero clamps from firing forever, and changing it would move
models that run today.

**D7. Whether a clock switch is scheduled** (G2). Options:
- (a) yes, where #1922 recognizes the clock from the tree, at any constant rate
  (as `_structurally_unit_rate` does today for a rate of 1): its crossings are
  worked out from `T0 + k·t` before the run, and again after any event that sets
  the clock or its rate. Anything else is a state switch;
- (b) no: every clock switch is a state switch, with a root.

*Decided: (a).* #1781's comment "Two additions to the plan" lists clocks with
the switches that need no root. It makes #1776's residual a scheduled stop with
an exact `t*`, whatever its coupling, which is #1779's case, and #1998's moved
state cannot arise. The witness clocks still check that the state keeps its
time.

**D8. A branch that is not finite past its own surface** (G1, G3). Under G1 the
old branch is integrated up to its surface, and CVODES evaluates it a little past
(the located root is the bracket's far end, and the step that finds it was taken
on the old branch). `if(X > 0, X^0.5, 0)` is then evaluated at a negative X.
Today the live comparison never takes that branch there. Options:
- (a) a value that is not finite is CVODES's recoverable error, and the engine
  locates the crossing from the last good state; a run that cannot is refused,
  naming the switch;
- (b) #1922 marks such a branch, and the engine evaluates it only on its own
  side, as Modelica's `noEvent` does;
- (c) such switches are refused by the new engine.

*Decided: (b), counted first.* A text scan of the corpora (2026-11-29; it read
the expressions and ran nothing) counted the switches the integration reads whose
condition reads the state, and among them the branches not finite past their
surfaces:

- BioModels: of 1,323 models, 207 have such switches, and one has such a
  branch: BIOMD0000000373's `sqrt(abs(x))`, twice. Under G1, `abs` holds its
  branch past its kink, so the root sees a negative number;
- BNGL (the 282 distinct models with functions that bng_parity runs): 52 have
  such switches, and none has such a branch. Eight of RuleHub's examples divide
  by `max(X, 0.01)` or `max(X, 0.001)`, which stays finite past the kink unless
  one step carries X to 0;
- singular on the surface itself, as under today's engine: two
  (MODEL0478740924, whose pole sits inside an `exp` that IEEE arithmetic keeps
  finite, and BNGL's `poly`, `1/npoly^2`).

The scan matched patterns (a guard such as `if(X > 0, X^0.5, 0)`, and a clamp
such as `sqrt(max(X, 0))`); it did not follow a clamp into a user function's
body, and it left out 38 SBML and 6 BNGL expressions it could not read.
#1922's pass finds more: it follows functions, reads a power a parameter sets
(`X^(a-1)`) as one that may not be whole, and marks a log or a division not
finite on the surface. Its marks, 210 in 111 models when each model, operation
and switch is counted once, are listed in
[`parity_checks/switch_table`](https://github.com/lanl/bngsim/blob/main/parity_checks/switch_table/README.md#every-d8-mark).
Branches not finite on the surface itself are in 27 models, but only three hold
one in a switch the integration reads: BNGL's `poly`, MODEL1006230121's sign
written as `x/abs(x)` (0/0 at x = 0, inside an `exp`), and a test network's
`Pool/(Pool+0.0)`. The other 24 hold it in a function no rate law reads, such
as an output. One more network's rate, `kd*abs(Atot)/Atot`, is 0/0 at Atot = 0
with no mark: the kink is in the numerator, not the divisor, and is listed as
a jump, as `sgn` would be. The pass does not mark MODEL0478740924, whose branch holds its
pole inside an `exp`: it tends to a number from its own side of the surface,
though on the surface itself the engine gives −inf. Missing that mark is the
safe direction: a run that reaches the value names it as not finite.

(b) is done so that G1 still holds. #1922 marks a branch that is not finite past
its own surface, a guard or a clamp alike. While the state is past the surface,
the engine evaluates that branch at the surface: a clamp of the species for a
surface on one species (`X^0.5` read at X = 0), a projection onto the surface
otherwise. The branch never flips inside a step, and the crossing is located and
restarted exactly. The cost is a corner in the held branch's extension, which may
cost the step that brackets the crossing a rejection or two. A branch not finite
on the surface itself (a log, or a division by what vanishes there) cannot be
helped this way, and is refused by name, a `SimulationError` with the code
`solver.branch_not_finite`. A mark the pass misses fails as a
non-finite value, which the engine reports by name, never as a silent wrong.

*Added 2026-12-29 (#2060):* where a run leaves such a surface, on the branch it
takes there, the branch is finite a moment later, and today's engine, which
starts again a little past the surface, runs. `if(A + B > 0, A/(A + B), 0)` is
0/0 where two empty pools begin to fill, and `if(time > on, (time - on)^(b-1), 0)`
with b < 1, the usual law of drug release, is infinite at `on` with a finite
integral. There the engine reads the branch a little later along the run's own
path, closer and closer. It takes the number the branch tends to; where the
branch grows and its integral is finite, the engine makes the first tiny step
itself and the solver goes on from there. The columns are read so too. A branch
with no finite integral, and one a run arrives at, is refused by name as above. So is
one that is too steep for what it adds up to to be worked out closely: for that law of
drug release, a shape b under about 0.1, or under 0.2 to 0.3 in a run with columns.

*Also added 2026-12-29 (#2060):* a branch can be 0/0 on its own surface as it is written
and have a limit there. In `if(N > 0, b*S*I/N, 0)`, the usual guard of an epidemic model,
N is a sum that S and I are part of, so the rate goes to 0 with N. `S*ln(K/S)` goes to 0
with S in the same way. The engine finds the parts of the branch that go to 0 at the
surface from the expression alone. It reads each of them as 0 on the surface and past it.
A part that only stays bounded is left as it is written: `b*I/N`, in a function that a
rate multiplies by S. The species that the guard adds up are taken not to be below 0, and
the parameters that weigh them to be above 0. A branch that has no limit at its surface
(`1/N`, `ln(N)`) is refused by name as above.

A population that dies out by a constant share is never 0. Once N is under the absolute
tolerances, its sign, and `I/N`, are the solver's error. So where a guard compares a sum of
two species or more with 0, and every rate that reads the guard goes to 0 with the sum at
least as fast as the sum itself, the guard changes sides at a few times the absolute
tolerances, once the sum has been well above that. The rates it turns off there are
smaller than the tolerances. `N == 0` is then read as `N <= 0`, and `N != 0` as `N > 0`. A
guard that something else reads as well, such as an event, the threshold of another
switch, or a rate that jumps where the sum is 0, changes sides at 0. So does one of a
model whose sum starts smaller than that and stays so, as a count in moles may. A
tolerance that tracks each species (`atol="tracking"`) is read at its floor here.

Phase 3.4 (#2051) builds this in the held copy, `bngsim._held`
([held branches](held-branches.md)). A projection moves each quantity the
residual reads by its share of the residual's gradient, and needs the residual
affine in them; one that is not is refused when the copy is built. The surface
is reached only to rounding, so an operation the pass marks on the side held has
its argument held at the edge of its domain there (`sqrt` of a residual an ulp
below 0 reads `sqrt(0)`). A branch the pass marks past its surface only, but
which is not finite at the surface either (`(X - c)^p` with a parameter `p < 0`),
is refused by name too, once it is read there.

Phase 3.5 (#2052) checks the columns' right-hand side the same way, where the
integrator can evaluate it: on the branches the run starts on and on those a
crossing sets. A column not finite there is refused with the same code, naming
the column. That refusal is owed where the column itself is not finite
(`k1·sqrt(p)` at p = 0). Where only its right-hand side is, as at a pulse that
rises as `((t - on)/D)^0.1`, the column is finite and owed, and the refusal is a
gap the held engine is to close (#2054).

(a) needs new machinery to locate a crossing no step can reach, the kind #1781
removes; `noEvent`'s form of (b) gives up G1 for those switches; (c) refuses
models that run today.

**D9. How far each path comes under the contract in phase 3** (G12). Options:
- (a) the compiled and interpreted paths in full (they are one engine);
  steady state by integration through the engine; Newton's root accepted only on
  a branch vector its own signs agree with, else solved again on the branches
  they give, and refused by name when they do not settle; JAX keeps its splits at
  time and clock crossings, gains the smooth-pulse stops (#1795), and refuses
  state switches by name, its located crossings a later child;
- (b) every path in full in phase 3, JAX's state switches included.

*Decided: (a).*

**D10. What counts as passing for phase 3** (above). *Decided:* the list in "How
phase 3 is judged against this record".

**D11. A time condition the pass cannot solve** (G2). A time condition with no
crossing time in closed form, or one whose crossings the pass cannot all
bracket. Options:
- (a) a root on t, owed what a state crossing is owed (G3): a pair of crossings
  inside one step can be missed;
- (b) a numerical solve before the run, to the double, where the pass can
  bracket every crossing (a periodic condition, a monotone piece), and (a)
  elsewhere;
- (c) refused by name.

*Decided: (b).* `periodic_window`'s `sin(10*time()) > 0.99` has a closed form,
and is refused today for no reason a parameter gives (#1805). `kepler_time` is
(b)'s case and `quasi_time` (a)'s (#2046). Since D14, (a)'s roots on t are
screened after every step as every root is, so the pair of crossings (a) can
miss is only one D14 concedes. A root on t is not left at the root finder's
tolerance: the bracket is narrowed until its two ends are neighbouring doubles,
and the crossing is the later one, the first at which the condition has changed
(decided in #2428). `floor((time() % 24)/6) >= 2` turns true at 12, not up to
1e-13 after it, so a row or the end of a run at 12 sees it. This holds too
where the function of the condition is flat: `floor(..) - 2` is exactly 0 from
12 on, and CVODES, which looks for a change of sign, then reports a root at the
end of its step instead. The crossing owed is where the function first reached
0.

A root on t is not left to D14's looks either (#2057). Nothing bounds a step by how
fast a condition on the time turns, so `sin(time()^2) > 0` can cross many times in
one. Its function needs no state, so it is searched ahead of the run, as finely as
it is seen to bend. A trigger that reads a counter clock reads a species, so it is a
state crossing (G3), and D14's looks are what it has. Conceded is a pulse shorter than a 2,000th of the run, on a
function that gives no other sign of it.

**D12. The refusal classes** (Refusals). The suite held an owed refusal only to
`SensitivityUnsupportedError` or a subclass (since #2046 it also holds one to a
plain `SimulationError` by its code). Options:
- (a) the narrowest class that names the cause, as the table lists:
  `SensitivityRefusedForParametersError` wherever a smaller set of columns may
  run, since `compute_all_sensitivities` retries one column at a time by that
  type;
- (b) only the base class owed; the subclass left to the engine.

*Decided: (a).* *Changed 2026-12-29 (#2060):* a column at a tie of switch times is
no longer refused; see D20.

**D13. A state on a surface that more than one solution leaves** (G9's sixth
case), at the start or where an event leaves it: both flows carry it away, or one
holds it while the other carries it away. Options:
- (a) the condition as written decides: the state leaves on its side, or stays
  parked, as today's live comparison reads it;
- (b) refused by name, since the model's answer is not unique.

*Decided: (a).* A column of a parameter that moves the state across the
surface there has no derivative, and its refusal is owed as at a tie (D12).
Its cases are `surface_start`'s and `surface_event`'s D13 rows (#2046).

**D14. A pair of crossings inside one step** (G3). A residual can cross its
surface and cross back within one CVODES step, on the same side at both of the
step's ends: a window that opens and closes inside the step. CVODES's root
finder reads only the ends, so it never sees the pair, and a run that loses it
returns a wrong value with no warning. Options:
- (a) a screen of every step after it is taken: every root of #1922's table
  (a state switch's residual, a boolean condition, an event's trigger) read at
  places inside the step on CVODES's interpolant, and a crossing found there
  located and restarted at as any other (G3). It concedes a window narrower
  than the readings' spacing, or one that passes its surface by less than the
  bar a reading must clear;
- (b) a bound on the step near a surface, small enough that no window fits
  inside one step;
- (c) the loss conceded, as D11 (a) concedes it for a root on t;
- (d) a refusal by name where a window may have been lost.

*Decided: (a).* It is today's window screen (PR #1604), run on every step
rather than on the last of a batch that takes 1/64 or more of what is left, and
on every root rather than on a state switch's signed residual only. Measured
on a build of main that runs today's screen on every step and every residual,
and reads every boolean condition and event trigger at the same 15 places
(#2071; the build is kept out of the tree):

- the 75 cases with a state switch that the suite had before #2071 take 1.13
  times as long (167.5 s of run time against 148.8 s); 81 of `periodic_clock`'s rows that fail today pass,
  and no row does worse. With the look also reading no switch, the outcomes are
  the same, in 167.0 s. With neither the look nor the screen reading a switch,
  88 rows that pass today fail (`graze_near`, `graze_close` and
  `periodic_clock`), so the screen of every step does the look's work on the
  switches;
- of bng_parity's BNGL models, the 26 with state switches that run take a
  median 1.48 times as long, and the slowest 2.56 times
  (`mt_music_sequencer`). Two values move, by about 1e-6
  (`mt_music_sequencer` and `sp_fourier_synthesizer`), and both were already
  2.05e4 and 1.78e3 times their tolerance off a run at rtol 1e-12;
- of the BioModels, the 16 with state switches take a median 1.10 times as
  long, and the slowest 3.89 times (BIOMD0000001072). Every boolean condition
  and event trigger, read at 15 places inside the steps of a run with 10,001
  rows, showed no pair hidden in one step in any of the 1,266 BioModels that
  run, 342 of them with a boolean condition or an event;
- `band_window`'s `.net` form keeps all 10 windows at every rtol, within 517
  times its tolerance.

The cost is the engine's, judged with the rest of phase 3 under D10's "runs are
no slower"; phase 3 also retires the look and the retakes that today's runs pay
for. The readings' number and spacing, and the bar, are numbers for [#1917's
table](tolerance-table.md#the-numbers-the-contract-leaves-to-this-table).

What (a) concedes is a window both narrow and shallow, such as a near graze, and
such a window is ill conditioned whatever the engine does: its width is known
only to the run's error over its small depth (`graze_close`'s conditioning, and
worse). (b) needs to know how near a state comes to a surface it does not
cross. On an oscillator whose peak passes a threshold 1% to 0.05% under it, a
bound that keeps any window deeper than 1e-8 to 1e-12 out of a single step
takes 464 to 2,841 steps a period, where CVODES takes 140 to 490. (c) is
today's loss, a silent wrong value. (d) needs the same readings as (a) to know
that a window may have been lost, and with them the window can be located
instead.

*How often a step is read* (D19). A run that restarts at every crossing takes short
steps after each, and 15 readings find the next one. A run that goes on over its
crossings does not: its steps grow until one of them has many. So a root is looked
for as often as it is crossed: 8 readings for each crossing to be expected on the
step, by the shorter of the two times between the root's last three, 15 at the least
and 1,000 at the most. Once the root has not been crossed for longer than the longer
of the two, fewer are expected, in proportion. Until a root has been crossed twice, the
start of the run counts as a crossing. One that only takes the state back over the same place, with the state
within its tolerance of the surface in between, does not count: it is the run's
error, and not the model's. The option (a) then concedes a window that is much
shorter than the ones just before it.

D14 also covers D11 (a)'s roots on t, so that option misses only a pair D14
concedes. Its cases are `band_window`, `band_window_sbml` and
`band_window_event` (#2071): a harmonic oscillator whose state runs through a
band 0.03 wide at its fastest, 10 windows over the run, written as a `.net` rate
law, an SBML piecewise and an SBML event the band triggers. The band sits where
the state is fastest, so each window is well conditioned: its edges are located
to the run's error in X over |X'|, as any crossing's are. The marks name #2055
and, for the event, #2056.

**D15. A state crossing within the run's accuracy of an instant** (G3, G7). A
state crossing is located only to the run's own accuracy (G3). Where it falls
that near an event's time or a time switch's, but not on it, the true order of
the two is known, and the run may not know it. A plain run is owed either way:
the two orders differ by about the location's own error. A column whose value
the order decides is not: `state_event_tie`'s dW/dtau is q·(1 - r) with the
event after the crossing and 0 with it before. Options:
- (a) inside a band of the run's tolerance, those columns may be refused by
  name (`SensitivityRefusedForParametersError`), and a column returned must be
  the true order's;
- (b) inside the band, either order's columns pass, as D1 (a) accepts either
  side of a row on a state crossing, or a refusal;
- (c) inside the band, the refusal is owed; outside it, values.

*Decided: (a).* It is what today's engine does: within 100 times the run's
tolerance on the residual it checks the order against a tighter run, and
refuses where that check does not confirm it (`kOrderWindowTolerances`, #1025).
(b) would let a column of the wrong order through, and (c) would refuse columns
the engine answers today. The band's size is [#1917's
table's](tolerance-table.md#the-numbers-the-contract-leaves-to-this-table). The
suite permits the refusal within 1e-4 of the instant, relatively, at every rtol,
and holds every column returned to the true order's: `state_event_tie`'s and
`state_time_and`'s rows a millionth of a time unit either side of t* (#2046).
In `state_time_sum`, where the order decides nothing, the columns are owed.

An event that near a state crossing may move the state off the surface before
the run finds the crossing, or bring it to the surface at another speed. The
crossing is then as near as one the run found, and the held engine judges it the
same way: `X` reaches c at t*, and an event at t* sets it to c/2 (#2428).

**D16. Two switches located together whose joint classification has more than
one solution** (G9). G9 classifies switches located together jointly, each
one's flows read with the others on the branches the rule gives them. With
`X' = if(Z > c, p, 1)` and `Z' = if(X > c, q, 1)`, p and q both negative, X and
Z reach c at one instant, and that reading has two solutions, X on and Z back or
Z on and X back; a third leaves the corner not at all, a slide on both surfaces.
The condition as written (D13 (a)) reads both below, whose flows carry both
across, so it picks none. Options:
- (a) refused by name, plain runs and columns alike: a `SimulationError` with
  the code `solver.branch_not_unique`, naming the switches and the instant, as
  D5 refuses two slides' joint branch;
- (b) the switches classified one at a time in a fixed order, the first's
  condition as written and each next one's given the ones before, so the run
  takes one solution, with the columns that move either crossing refused (D12).

*Decided: (a).* The model's answer is not unique, and (b)'s answer would turn on
the order in which the switches were declared. Its case is `joint_corner`
(#2046).

**D17. When an event with a strict trigger on time fires** (G2, G7). `time > 5`
is false at 5 and true at every later time, so no first instant makes it true.
Doubles have one, 5.000000000000001, the next after 5. The same holds of a
trigger on a counter clock (D7). Options:
- (a) the event fires at the next double after its crossing. Where the threshold
  is itself a double, as 5 is, that is the first at which the trigger as written
  is true. `3*time > 1` fires at 0.33333333333333337, where `3*time` still rounds
  to 1;
- (b) it fires on its crossing, at 5, as `time >= 5` does.

*Decided: (a).* An event then acts from the first double past its crossing, as a
switch reads at a row (D1). So:
- a row at 5 reads the state before the event, and a run that ends at 5 ends
  without it; with `time >= 5` both have it;
- `>=` and `>` at one threshold are two events in that order, whatever their
  priorities;
- `T0 = time` in the event's assignments sets T0 to 5.000000000000001;
- a delay counts from there: `at 2 after (time > 10)` executes at
  12.000000000000002, after a row at 12, while `at 3 after (time > 5)`'s sum
  rounds to 8, and a row at 8 has it.

Today's engine reads the same at a row at 5. It stops some tens of doubles past a
crossing on `time`, though, at 5.000000000000056 for this one, and its `T0` and
its delays count from there, so its row at 8 is without the delayed event.

(b) was built and measured (#2428). It moved 149 of the 1,437 runs in the held
engine's tests, about 117 of them by 1e-11 or less, and three of the
discontinuity suite's 21,514, by 2e-15 at most. The larger moves are the ones
listed above, a dose that appears a row earlier among them. BIOMD0000000408
moved by up to 1.4%, and seven tests failed. Nor would (b) have made the engine
simpler. Under (a) the event and a switch that turns on the same crossing are two
instants (D2), and the engine checks whether a column can part them
(#2376). Under (b) they are one, and the same check decides whether that column
has a derivative there (D12).

`test_held_event_trigger_instants.py` holds (a), on both engines.

**D18. Where a run ends on a stop condition** (G3, G6, G7). A stop condition is
an expression over the observables, the species and the time, as `X >= 10`. A
callable, and a condition on a species whose column is set after the run (an
assignment rule's target), are asked of the finished result; nothing here is
about those.

A condition is asked:
- of a row at that instant, so of the state after everything the instant applies
  (D1 (a));
- at the run's first row, and at every row after it;
- where a comparison (`<`, `<=`, `>`, `>=`), or a number, starts to hold between
  two rows. The run finds the first instant at which it holds on the solver's own
  steps, looking at each step's ends and middle. One that starts and stops
  holding within a step, between those, can be missed.

The run ends at the first instant at which a condition holds when asked, and its
last row is at that instant. Where several hold there, the one added first names
the stop. Asking changes nothing else: every row before the stop is, to the bit,
the row of the same run with no stop condition, and a condition that is never met
changes no row at all. The columns on the last row are those at that time, held
fixed, as on any row: how the stop itself would move with a parameter is not in
them.

At the same instant as an event, a dose or a switch, the whole batch of G7 is
applied first, cascades included, and the condition is asked once, of the state
it leaves (G7, step 8). So:
- an event that resets X when it reaches 10 leaves `X >= 10` false, and the run
  goes on;
- where one event lifts X over the threshold and another at the same instant sets
  it back, the run goes on;
- a switch does not move the state, so a condition that starts to hold at a
  switch's instant ends the run there;
- a condition that starts to hold within the root finder's tolerance of a batch's
  instant starts to hold at that same instant (G7, step 1);
- `t > 5` first holds at the next double after 5, as a trigger does (D17), so the
  run ends at 5.000000000000001, after an event at 5. `t >= 5` ends it at 5;
- where the batch is refused, the refusal is raised: there is no state to ask of.

A batch can itself make a condition hold between two rows, as a dose at 2.5 lifts
X over the threshold with rows at 2 and 3. Options:
- (a) the run ends at the batch's instant, 2.5, on a row that holds the state
  after it;
- (b) the condition is asked again at the next row, as today's engine does. The
  run ends at 3 where the condition still holds there, and does not end where it
  no longer does.

*Decided: (a).* The run then ends at the first instant the condition holds,
whatever made it hold. Under (b) the stop moves with the rows asked for, and a
dose that clears before the next row is never seen.

The two engines then differ, with a row at every whole time:

| the run | today's engine | the held engine |
|---|---|---|
| a dose at 2.5 lifts X over the threshold, and X stays there | ends at 3 | ends at 2.5 |
| the same dose, cleared before 3 | does not end | ends at 2.5 |
| `t >= 4.5`, with a switch on the time at 4.5 | ends at 5 | ends at 4.5 |
| `X >= 4.5`, with a rate that switches at X = 4.5 | ends at 5 | ends where X is 4.5 |
| `t > 5` | ends at 5.00000000000012 | ends at 5.000000000000001 |
| an event resets X at 10, and the condition is `X >= 10` | does not end | does not end |

On today's engine a `.net` model whose rate switches on its state runs to its
end, and its result is cut afterwards. On the held engine it ends where the
condition holds, like any other.

`test_held_stop_conditions.py` holds (a), and this table on both engines.

**D19. A crossing that changes next to nothing** (G3, D14). A restart drops the
solver's history, and the steps after it are short. A model can cross a surface
again and again where that changes nothing that could be told. BIOMD0000000696 adds
up `abs(rateOf(x8))`. Once x8 is at rest its rate goes round zero for ever, by its
rounding, and each time the run restarted: a run to t = 1e6 took 0.40 s where
today's engine takes 0.009 s, and `steady_state()` said that it had not converged.
Options:
- (a) the run goes on where the crossing changes the flows by too little to tell;
- (b) it restarts at every crossing, as G3 has it.

*Decided: (a).* The flows are read at the middle and at the end of what is left of
the step, on the branches before the crossing and on those after it. The run goes on
where no flow differs, at either place, by more than 1e-10 of its species' tolerance
over the length of the step. The middle is read because a state that turns back to
the surface by the end of the step has no difference there.
*Added 2026-12-29 (#2060):* the flows are read at the crossing as well, since a burst
that begins there can be over by the middle. They are also read a ten-millionth of the
way to the end of the step, since a burst that `max(0, ...)` lets through is 0 at the
crossing itself.

The bar is far below the tolerance because the solver's history keeps the bend. Where
the steps grow in the few steps after it, they enlarge what the bend put in, until the
solver's own error test stops them. Steps grow so at the start of a run, and once a
state has passed 0 and its tolerance opens up again. By how much depends on how fast
they grow, so the bar is no bound on what going on costs. That was measured, on random
models that cross a surface again and again, where an amount grows a little on one side
of it:

| bar | the most that an answer was off |
|---|---|
| 0.01 | 13 tolerances |
| 1e-7 | 0.6 of a tolerance |
| 1e-10 | about 0.001 of a tolerance, in 16,600 models |

At any of the three an amount that only grows can come out below 0, by as much as the
answer is off. BIOMD0000000696 needs no higher bar, as what its crossings change is a
rounding error. It takes the same steps at any bar from 0.01 down to 1e-10, or 5% more
in a run at rtol 1e-12. At a bar of 1e-12 that run takes 15 times as many.

The run restarts all the same:
- where an event fires, a scheduled stop falls on the crossing, a slide begins or
  ends, or the flow at the surface is a one-sided limit (D8);
- in a run with sensitivity columns, which take a jump of their own at every crossing;
- at the next crossing of a root that was crossed more than 5 times on one step.
  Where the rates read a switch by next to nothing, nothing else would keep the steps
  from growing past any number of crossings.

A switch that only the outputs read leaves the run as it is (G1): the species come
out the same to the bit as with a threshold that is never reached. A plain run of a model
with no event, and no rate that jumps at a state switch, does not look for its crossings
at all, and each row reads it by its condition at the row's state (D17, #2551). In any other run that holds unless one step
has more than 5 of its crossings.

`test_held_crossings_without_a_restart.py` holds (a). Its jumps, from 1e-15 to 1e-3
of a flow, are each compared with the exact answer.

**D20. A column at a tie of switch times** (G5, G7). A delay is often a fitted
parameter whose lower bound is 0: a phase that begins `d` after the one before it,
or a rate that turns on `lag` after a dose. At `d = 0` two switch times are one
instant. Raising d parts them, and lowering d puts them in the other order. Where
the order matters, the solution has a kink in d there: its slope for d increasing is
one number, and its slope for d decreasing is another. D12 refuses such a column, so
a gradient-based fit whose delay starts on its bound, or reaches it, stops with an
error. Options:
- (a) the refusal, as at any tie (D12);
- (b) a one-sided derivative and a warning, in the direction that delays the
  parameter's own crossing past the other, as today's engine gives (#1822). With
  `t0 - d` in place of `t0 + d` that is d decreasing, which the bound rules out;
- (c) a one-sided derivative and a warning, always for the parameter increasing.

*Decided: (c)* (2026-12-29, #2060), wherever the instants are known from the time
alone. The run returns the derivative for the parameter increasing, warns
(`OneSidedSensitivityWarning`, code `sens.one_sided`), and lists the column in
`Result.one_sided_sensitivities`. A column whose two sides are equal is an ordinary
derivative and is not listed. This covers:
- switch times that fall together, whether they are read on `time`, on a clock that
  runs at a constant rate, or as the steps of a table over either one;
- a switch time on the run's start, as with `time >= lag` at lag = 0 in a run from 0.
  A larger lag puts the crossing inside the run. A smaller one puts it before the
  start, where it changes nothing;
- a switch time where two runs meet, as in a protocol that runs to T, gives a dose, and
  runs on from T with `carry_sensitivities=True`, with the switch at T + lag. The first
  run made the jump, on its last row. A larger lag puts the crossing in the second run,
  with the dose, so the second run makes the jump in its place, and lists the column if
  the two jumps differ. Where nothing changed between the runs they are the same, and
  the column is an ordinary derivative;
- a switch time on the event that sets it, as with `time >= P + lag` at lag = 0 where
  the event writes `P = time`. A parameter that moves the event moves the switch with
  it, and its column is an ordinary derivative.

These stay refused (D12):
- a tie with a crossing of the state, whose instant is known only to the run's own
  accuracy (D15);
- a tie of an event with a switch, or with another event, that the column parts, and
  an event on the run's start that the column moves off it;
- a time that one comparison works out from two, such as `time > max(c, e)` at c = e;
- where two runs meet with a change between them, a parameter that moves one switch
  later there and another earlier, as one that opens and closes a window does.

Three limits:
- A row on a switch time holds the values just after the switch (D1), and its columns
  are the derivatives of those.
- Two times that are equal on paper but a rounding apart are two instants (D2), and no
  column is listed there. `0.1 + 0.2` beside `0.3` is an example. So is a switch on
  `time` beside one on a counter that runs at a rate other than 1, at some times.
- Where two runs meet on a switch time, the second run keeps the first run's jump, and
  does not list the column, in two cases. One is where an event or a crossing of the state
  falls on that last row of the first run too, and a dose is given between the runs. The
  other is where the change between the runs takes the switch away from that time, as
  setting a counter back to 0 does. The slope is then the one for a shorter delay.

Today's engine keeps (b) for the ties it can read and refuses the rest. At a switch time
on the run's start, or on the event that sets it, it returns 0 for the column. Where two
runs meet it returns the first run's jump. It gives no warning in these three cases.

`test_held_one_sided_columns.py` holds (c), against exact slopes.

## What no case checks yet

#2046 added a case for each line this list held, and #2071 the cases D14
asked for:

- Zeno behavior whose gaps shrink geometrically, each a fraction of the last
  (D6 (b)'s first clause), and Zeno behavior on a state switch (G10):
  `zeno_state`, the twisting oscillator;
- the compiled and interpreted paths side by side, beyond `cube_switch` (G12):
  every case with a state switch runs its plain points on the compiled code
  too, beside `ode`'s, which are the interpreter's;
- the JAX path on any switch, and the steady-state solver beyond two cases
  (G12): `diffrax_window`, `diffrax_state`, `steady_switch`, `steady_slide`,
  `steady_slide_newton` and `steady_clock_window`;
- a model with thousands of switches, for the cost of the root function and the
  batch (#1781's "many switches" risk, #1727): `many_switches_30`,
  `many_switches_300` and `many_switches_3000`;
- a state switch within the run's tolerance of an event's time, or of a time
  switch's, but not on it (#945): `state_event_tie`'s, `state_time_sum`'s and
  `state_time_and`'s rows a millionth either side of t*, under D15;
- two switches located together whose joint classification has two solutions:
  `joint_corner`, under D16;
- a pair of crossings inside one step, on a state switch's residual, a boolean
  condition and an event's trigger (G3): `band_window`, `band_window_sbml` and
  `band_window_event`, under D14.

Phase 3.5 (#2052) found three more with no case in the suite:

- a crossing time at a kink in its parameters (`time() > max(c, e)` at c = e,
  and the double root of `(time() - c)·(time() - e) > 0`), whose columns of c
  and e owe a refusal. The held engine's own tests hold both;
- a column that is not finite (`if(time() > c, k1·sqrt(p), 0)` at p = 0), which
  owes a refusal. The held engine's own tests hold it;
- a pulse whose column's right-hand side is infinite where it starts,
  `((t - on)/D)^0.1`, or where it ends, `(1 - (t - on)/D)^0.1`. The columns are
  finite and owed. Today's engine gives them to within its tolerance, through a
  change of variables (`V = S + c·f`). The held engine refuses them where the
  pulse starts, and from where it ends returns them wrong, by about 13% of the
  column of on at rtol 1e-6 and 1e-8 (#2054). Central differences are no
  reference on a row at the start or the end: there they miss by as much as half
  the column.

## The cases, and the guarantees each checks

Generated from the "Checked by" paragraphs above: each case lists the guarantees
whose paragraph names it. "Marks before #2060" counts the marks that today's engine
had when this page was written, by the issue each names.

| case | family | guarantees | marks before #2060 |
|---|---|---|---|
| `time_window` | pulse | G2, G5 | none |
| `table_index_function` | pulse | G2 | #1657 (6) |
| `periodic_window` | pulse | G2, G10 | #1805 (4) |
| `diffrax_gaussian` | pulse | G2, G12 | none (#1795's 6 until it was fixed) |
| `pulse_time` | pulse | G2, G4, G5 | #1995 (25) |
| `pulse_clock` | pulse | G2, G4, G5 | #1996 (10), #1997 (40) |
| `gauss_time` | pulse | G2, G6, G11 | #1799 (8) |
| `gauss_clock` | pulse | G2, G6, G11 | #1799 (8) |
| `clock_step` | step | G2, G5, G6, G11 | #1985 (5) |
| `table_step_switch_time` | step | G2, G5, G6 | #1797 (2) |
| `table_kink_switch_time` | step | G2, G5, G6 | #1797 (2) |
| `cube_switch` | step | G1, G3, G12 | #1989 (26) |
| `late_switch` | step | G3, G6, G11 | #1836 (12) |
| `step_time` | step | G2, G4, G5 | #1995 (5) |
| `step_clock` | step | G2, G3, G5 | #1998 (1) |
| `step_state` | step | G3, G5, G6 | #1799 (2) |
| `sawtooth_time` | sawtooth | G2, G4, G5 | #1995 (35) |
| `sawtooth_clock` | sawtooth | G2, G3, G4, G5 | #1996 (4), #1998 (4) |
| `sawtooth_coupled` | sawtooth | G2, G4, G5, G6 | #1996 (2) |
| `decay_bend` | bend | G3, G5 | none |
| `triangle_time` | bend | G2, G5, G6 | #1799 (40) |
| `triangle_clock` | bend | G2, G3, G5 | #1998 (16) |
| `min_state` | bend | G3, G5 | none |
| `abs_state` | bend | G1, G3, G5 | none |
| `event_touch_tie` | event | G6, G7 | #1618 (2) |
| `event_unlisted_value` | event | G2 | #1626 (3) |
| `event_double_apart` | event | G7 | #1627 (4) |
| `event_row_short` | event | G6 | #1799 (2) |
| `event_trigger_step` | event | G3, G5, G6 | none (#1804's 4 until it was fixed) |
| `event_state_reset` | event | G3, G5, G10 | none |
| `event_cross_switch` | event | G3, G5, G7 | none |
| `event_clock_reset` | event | G2, G5, G6, G7 | #1799 (16), #1997 (21) |
| `clock_triangle_weak` | clock | G2, G4, G5 | #1779 (4) |
| `clock_step_weak` | clock | G2, G4, G5 | #1779 (5) |
| `clock_sawtooth_weak` | clock | G2, G4, G5 | #1779 (52) |
| `clock_sawtooth_literal` | clock | G2, G4, G5 | #1779 (7) |
| `steady_counter_window` | clock | G2, G12 | #1794 (8) |
| `counter_onset_sbml` | clock | G2, G5, G12 | #1807 (2) |
| `steady_slow_threshold` | parked | G9, G12 | #1796 (8) |
| `slow_threshold_run` | parked | G3, G9 | #1989 (2), #1991 (4) |
| `parked_zero_window` | parked | G9 | #1798 (2) |
| `parked_on_surface` | parked | G9 | none |
| `parked_event_onto` | parked | G7, G9 | #2020 (8) |
| `parked_asymptote` | parked | G9 | none |
| `coincident_sum` | coincident | G2, G5, G6, G7 | #1646 (24), #1799 (4), #2003 (12) |
| `coincident_and` | coincident | G2, G6, G7 | #1799 (28) |
| `coincident_state` | coincident | G3, G7 | none |
| `switch_event` | coincident | G2, G6, G7 | #1646 (32), #2004 (24) |
| `coupling_window` | clock | G2, G4, G5, G6 | #1779 (126), #1799 (4), #1996 (38), #1997 (83) |
| `coupling_triangle` | clock | G1, G2, G3, G5, G6 | #1779 (12), #1799 (3), #1998 (11) |
| `coupling_sawtooth` | clock | G2, G4, G5 | #1779 (97), #1996 (18) |
| `coupling_gauss` | clock | G2 | #2007 (120) |
| `coupling_step` | clock | G2, G3, G5, G11 | #1779 (38), #1985 (4), #1998 (10) |
| `residual_diff` | residual | G3, G5 | none |
| `residual_product` | residual | G3, G5 | none |
| `residual_sum` | residual | G3, G5 | #2008 (11) |
| `residual_feedback` | residual | G3, G5 | none |
| `slide_constant` | slide | G8 | none |
| `slide_species` | slide | G8, G10 | none |
| `slide_species_sbml` | slide | G8, G10, G12 | #2023 (80) |
| `slide_time` | slide | G8 | none |
| `slide_exit` | slide | G8 | none |
| `slide_curved` | slide | G8, G10 | #2021 (48) |
| `slide_pair` | slide | G8, G10 | #1634 (64) |
| `slide_pair_joint` | slide | G8, G10 | #1634 (64) |
| `graze_near` | step | G5 | none |
| `graze_close` | step | G5 | none |
| `graze_exact` | step | G5 | #2055 (80) |
| `zeno_time` | step | G10 | #2057 (32) |
| `many_crossings` | step | G10 | #1799 (24), #2080 (60) |
| `guard_sqrt` | bend | G1 | none |
| `clamp_sqrt` | bend | G1 | none |
| `abs_sqrt` | bend | G1 | none |
| `guard_pow` | bend | G1 | none |
| `clamp_pow` | bend | G1 | #2081 (15) |
| `abs_pow` | bend | G1 | #2081 (15) |
| `log_surface` | step | G1 | #2055 (93) |
| `surface_start` | parked | G8, G9 | #2055 (72) |
| `surface_event` | event | G8, G9 | #2023 (24), #2056 (144) |
| `joint_pair` | coincident | G7, G9 | #1799 (1), #2055 (31) |
| `kepler_time` | step | G2 | #2052 (48), #2082 (48) |
| `quasi_time` | step | G2 | #2055 (32), #2082 (32) |
| `state_event_tie` | coincident | G7 | none |
| `state_time_sum` | coincident | G7 | #2056 (8) |
| `state_time_and` | coincident | G7 | none |
| `periodic_clock` | clock | G2 | #1799 (32), #2091 (86), #2098 (2) |
| `floor_state` | step | G3 | #2055 (32) |
| `mod_state` | step | G3 | #2055 (32) |
| `diffrax_window` | pulse | G12 | none |
| `diffrax_state` | step | G12 | none |
| `steady_switch` | step | G12 | none |
| `steady_slide` | slide | G12 | #2058 (8) |
| `steady_slide_newton` | slide | G12 | #2058 (8) |
| `steady_clock_window` | clock | G12 | none |
| `many_switches_30` | step | G7 | none |
| `many_switches_300` | step | G7 | none |
| `many_switches_3000` | step | G7 | none |
| `zeno_state` | step | G10 | #2057 (72) |
| `joint_corner` | coincident | G9 | #2055 (56) |
| `band_window` | step | G3 | #1799 (3), #2055 (30) |
| `band_window_sbml` | step | G3, G12 | #2055 (12) |
| `band_window_event` | event | G3, G12 | #1799 (1), #2056 (8) |
