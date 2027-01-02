---
summary: "For contributors: the held engine, which runs every ODE model since #2060 and holds each switch's branch between crossings and stops on each one; its plan, its run loop, state and unbracketable time roots (#2055), slides and the guard against endless crossings (#2057), the steady state (#2058), events (#2056), forward-sensitivity columns, the integrator interface under it, and what it refuses by name (#2052)."
---

# The held engine

Every ODE run uses the held engine (#2052, phase 3.5 of
[#1781](https://github.com/lanl/bngsim/issues/1781); the default since #2060). The
engine runs the model's [held copy](held-branches.md), whose switches read a branch
vector `b`, on a run loop of its own. It holds each branch between the crossings
the [crossing schedule](crossing-schedule.md) places, stops on each crossing
exactly, flips the branch there and restarts the solver.
`Simulator(model, switches="live")` runs the previous engine, which compares the
live state at every evaluation and finds crossings by root finding. It stays until
#2064 removes it.

It takes plain ODE runs and forward-sensitivity columns (`sensitivity_params`,
`sensitivity_ic`, `carry_sensitivities=True`) of models with time switches
(#2052), counter-clock switches (#2054), state switches, unbracketable time
switches (`root_on_t`, #2055), and SBML/Antimony events (#2056). A plain run
follows a state that slides along a switch's surface, and a run whose crossings
never end is refused by name (#2057). `steady_state()` finds the state such a run
comes to rest in, by integration and by Newton's method (#2058). What the engine
does not take is refused by name too, never run on the previous engine in its place.
The one exception is `jacobian="jax"`, which the constructor gives to the previous
engine where `switches` is not passed.

```python
from pathlib import Path

import bngsim
import numpy as np

# Z is made at rate k1 = 2 after t = c = 1.5, and not before.
Path("model.net").write_text(
    """\
begin parameters
    1 c 1.5
    2 k1 2
end parameters
begin functions
    1 f() if(time()>c,k1,0)
end functions
begin species
    1 Z() 0
end species
begin reactions
    1 0 1 f
end reactions
begin groups
    1 Zobs 1
end groups
"""
)
model = bngsim.Model.from_net("model.net")
sim = bngsim.Simulator(model, method="ode")
result = sim.run(t_span=(0.0, 3.0), n_points=13, rtol=1e-10, atol=1e-12)
exact = 2.0 * np.maximum(result.time - 1.5, 0.0)
print(np.max(np.abs(result.observables["Zobs"] - exact)) < 1e-12)  # True
```

The run stops on t = 1.5 and restarts there on the branch after it. BDF
integrates a constant exactly, so each row is the exact `2(t − 1.5)` to
rounding. The row at t = 1.5 itself reports the side after the crossing.

## What it takes and what it refuses

The held engine takes plain runs (both `codegen=False` and `codegen=True`) and
forward-sensitivity columns (`sensitivity_params`, `sensitivity_ic`) of models
with time switches, counter-clock switches, state switches, unbracketable
`root_on_t` time switches (D11 (a)), and SBML/Antimony events (G7, #2056). It
takes `steady_state()` of these models too, by integration and by Newton's method,
with `sensitivity_params` ([below](#the-steady-state-2058)); as on the previous engine,
a steady state of a model with events or with a rate that reads the time is
refused. A model with no switch at all, and no smooth pulse in a rate that reads the time
(**stops**, below), runs on it as on the previous engine, to the bit:
the same rows, the same columns and the same solver counts, and the same steady
state. A model with no species runs as on the previous engine too, whatever switches its rules
hold: nothing is integrated, and each output row is the rules read at the row's time.

Everything else is refused by name, with a `NotSupportedError` whose code says
why:

| code | what | where it will be taken |
|---|---|---|
| `held.slide` | a slide that a plain run cannot follow: a rate has no value on the surface itself, or the surface moves with the switch, as that of `if(X < 1, 0, 1) + Y > 1.5` does | |
| `held.not_supported` | the rest: a method other than `ode`, `jacobian="jax"`, a switch in an algebraic equation or one that reads a delayed value, and more crossings in the run than the schedule's budget of stops | |

A right-hand side that is not finite on the branches the run starts on, or on
the branches just set at a crossing the run goes on from, is refused with
`solver.branch_not_finite` (contract D8), naming the switches and the values
they hold. It is never handed to CVODES, whose account of it names neither. A
crossing on the run's last row sets that row's branches, and nothing is
integrated after it, so its flows are not checked (a counter clock short of
it is still moved, see D7 below): a model written only up to
the run's end (an SBML piecewise with no otherwise, as in BIOMD0000000527)
runs to that end. Its species there are those of the previous engine. An output that reads the
switch reads on that row the side its condition gives at the end (D1, as
revised for #2056), the last piece, as the previous engine does; past the end no
piece holds, and the value is NaN, as the loader's warning about a piecewise
with no otherwise says.

An amount that the solver's error left a little below 0 is not refused for this.
A power that is not a whole number (`P^2.002`) or a logarithm has no value there,
and CVODES' own callbacks then read the right-hand side with the amount taken as 0
(#135, #1340, #1661). The engine reads it the same way wherever it asks for it
between two calls of CVODES: to choose the side of a surface, to follow one, to order
the events of an instant, and before a restart (`Integrator::flows`,
`derivs_as_stepped`). As there, this holds however far below 0 the amount is, but where
the rate is infinite and not NaN. A rate that is not finite at 0 either is still refused,
and so is one with a pole below 0 (#2059).

A sensitivity run is refused where the previous engine refuses it before the run:
a column whose parameter sits on a kink of a rate law (#1332) is refused as
there, and the model given is asked, since the held copy reads the kink
through a branch slot. So is every column of a rate that may cross the cut of
`atan2`, a jump that no switch stands for (#2489). Columns with no derivative at an instant are
refused by the run, below.

Two refusals are about where a run goes, and not about the model, so they are
`SimulationError`s, each with a code of its own (#2057): `solver.slide_not_unique`,
where a rate reads two slides' switches together, and `solver.chattering`, where
one switch's crossings never end. "Slides" and "Crossings that never end" below
say when. `solver.branches_not_settled` is a steady state that rests on a slide,
which Newton's method cannot find (#2058). A run with columns that starts to slide is refused as
`sens.refused_during_run` (contract D4), until the columns' rule is in (#2062).

## The plan

Before each run, `bngsim._held_engine.HeldEngine.plan` gives the run's plan
(`bngsim._bngsim_core.HeldPlan`). `bngsim._held_plan.Planner` works it out from
the schedule, over the run's (t_start, t_end] and from its starting state:

- **branches**: the value of every slot on the run's first stretch, the side
  that holds just after the start (contract D1 (a)); a slot whose condition
  at the start itself gives another value is listed in **start_row_flips**
  with that value, which the run's first row and the events at the start
  alone read (D1, as revised for #2056: `time > 0` at 0; #2388);
- **instants**: each time a slot's value changes, with the values the slots take
  just after it (G7 step 2); the flips of one instant are one batch. Each
  instant's **row_flips** list the slots whose condition at the instant itself
  gives another value than past it (`time <= c`, `time > c` at c), or a value
  of its own (`time == c`, an instant of its own), with that value: a row on
  the instant reads them, and so do the events that fire there (#2388), and
  nothing else does (D1). They are worked out only at crossings the run has a
  row on (`HeldEngine._rows`, which finds a row without making the run's grid)
  or an event's trigger is on, and at every crossing in a model with a delayed
  event, whose fire can land on any crossing; so a crossing neither is on costs
  the plan nothing more. A plan kept records the crossings it asked about and
  is given to a later run that adds no row at one it was told had none. In a
  run with columns, each flip the right-hand side reads carries its τ, below;
- **stops**: the smooth pulses' stops (#1286, #2007), where nothing flips but
  the solver must not step over a pulse narrower than its step. The run
  restarts at each, as the previous engine does, so the fall after the peak is taken
  from a first step. A bell curve, a `cosh` or a `tanh` of the time itself has
  its stop from a formula, and every other smooth function of the time and the
  clocks has its stops from `bngsim._smooth_terms`
  ([crossing schedule](crossing-schedule.md), product 3). Only the plan of a run
  or of what is left of one asks for them. They read the start of the whole run,
  so a replan has the stops still ahead of it. A replan after events that move
  none of them does not ask, and the run keeps those it has
  (`HeldRescheduleResult::same_stops`);

A slot's crossings split the run into stretches it is constant on. Its value on
a stretch is read off its probe (`bngsim._held`) inside the stretch, never on a
crossing nor on the run's end, and not at its middle either: a switch can differ
at a single time where the schedule places no crossing, and such times are
round. MODEL1708310001's `0 < r - floor(r)` is false at each whole r alone, so a
run over (0, 10] read at 10 or at 5 held it false throughout. The value is read
at two points, 0.382 and 0.618 of the way along the stretch (`_READ_AT`), and
two reads that differ mean the schedule missed a crossing there: the run is
refused with `held.not_supported`. Where two crossings are a double apart there is no middle
(contract D2 (a)), and the value is read from its neighbours: the run's first
stretch is read at the start; a crossing that only touches its surface keeps
the value; a switch with two sides takes the other one, unless the later
crossing is not its own (below). A switch with more than two values and no
double between its crossings is refused.

A condition can also stand on its threshold by rounding alone. `exp(-time) > 0` holds
at every time, and is false past 745, where the exponential rounds to 0: read there,
`max(0, exp(-time))` held 0 for the whole of a run to 2,000 (#2060). So for each switch
whose residual holds an operation that nears a limit (`exp`, a power, `tanh` and the
like), the held copy has probes of the residual's two sides (`HeldModel.edges`). Where
the two are one double at a point the stretch would be read at, the plan looks for a
point where they are not: near the stretch's ends, then evenly over it, then at the
pulses the schedule has found (`_held_plan.read_points`). Where there is none, the
switch is read as before.

A switch on a counter clock is placed as a time switch is (contract D7): the
schedule follows each clock from where the run starts, `x_i(t) = x_i(t_start)
+ r_i·(t − t_start)`, with its rate `r_i` read at the start
(`CrossingSchedule.clock_rates`), and a probe reads each clock there at the
time it is read. The branch flips on the stop whatever value the integrated
clock holds there. The run then puts the clock on the value the plan has for it
at that time, which is a rounding error away (below, under the run loop).

An event trigger that compares the state as well as a counter clock, such as
`c > 5 && X > 1`, is rooted, and its clock comparison reads a slot
([held branches](held-branches.md)). The plan sets that slot where a
scheduled trigger on `c > 5` alone turns, at the same instants, so the
trigger never reads the integrated clock a rounding short of its threshold
where `c > 5` alone has already fired (issue #2375).

Where the plan is worked out again at or just after such a crossing (an event
there moves the clock, G7 steps 4 and 7), or a run goes on from a leg that
ended there, the integrated clock can stand on the threshold or a rounding
short of it, and the comparison read there gives the side before the
crossing. The slot keeps the side it holds where its comparison is back on
that side at once: its first crossing is within its clocks' rounding of the
instant, or it takes that side on the first stretch after it. Both are looked
for over at least one time unit past the instant, so a leg that ends at the
crossing still sees the side after it. Where nothing has written what the
comparison reads since the slot took its side (no event that fired at the
instant assigns a species it reads, a compartment's rescaled species among
them, and at a leg's start no parameter it reads has been set since the last
leg ended), the side read off the integrated clock differs from the slot's by
the clock's rounding alone, and beside a species the solver steps through fast
that is hundreds or thousands of doubles, not one instant's. There the slot
keeps its side while its comparison moves back toward it, or stands still (its
clocks stopped, and it reads no time); only a comparison that moves away from
it is read as above. Where the integrated clock is instead a
rounding past a strict threshold at a replan (another event fired at the
crossing, a double before the slot's own turn) the new plan's slot line
starts on the far side and plans no turn, and the replan sets at its start
only the slots the events that fired moved; so the slot keeps its side at the
start and turns a double later, as its line would have. A run that goes
on where the last left off starts its trigger slots where that run left them.
Only inequalities get such slots: an equality holds at its crossing alone, so
the side after it is not the other side of the side before, and it is left to
the root finder, as before.

A leg does not fire an event again for the turn that the last leg ended on.
The switch `cos(2*pi*time/12) > -0.5` turns on at 8, and still reads false at
8 itself, by rounding, so a trigger read as written at the start of a leg from
8 is on the side before the turn. A trigger that reads just past the start as
the last leg left it keeps that value (`hold_as_past_the_start`). So does one
whose crossing the schedule has within one instant of the start
(`turns_at_once`).

A leg that starts on a counter clock's crossing takes that crossing exactly
once. The last leg placed it at a planned time, but the clock it hands on is
the integrated one, short of the threshold or past it by the rounding of every
step, up to about 1e-7 of its size after a long leg. So the engine keeps, where
a leg ends, the side every slot with a clock stands on (`_note_leg_end`), and
the next leg's plan compares the sides it would start on with those
(`_as_left`):

- The clock is short of a crossing the last leg took. The new plan has the
  crossing again. The slot starts on the side it was left on, and that crossing
  is taken out (`_drop_turned`): otherwise its event fired again, and the
  columns jumped twice.
- The clock is past a crossing the last leg had not come to. No leg would take
  it, so the event fired as one that holds from the start does, and the columns
  never jumped. The plan starts from the clock moved back to just before the
  crossing, which then is an ordinary one, with its τ.

A side that moving the clock by up to 1e-6 of its size does not explain was
changed by something else, such as a threshold set between the legs, and is
read as it is.

A species set between the two legs, as a dose is given, counts only for the
slots and triggers that read it (`_leg_end`). They are read as they stand, and
the others go on from the sides they were left on.

Within a run, a plan worked out again after an event has the same choice to
make. It starts from the integrated clock, so it can have a crossing again that
the run has taken. The stop schedule keeps when each slot and each trigger was
last taken (`StopSchedule::took`) and takes out of the new plan the crossing
nearer to that time than to the next one the old plan had (`drop_taken`). A
switch or a trigger that the event itself moves starts afresh.

An event whose trigger reads only clocks, time and parameters
(`HeldEventMeta.is_scheduled`) has every crossing on the schedule. At an
instant that is not one of its trigger's stops (another event's fire, the
start of a leg that goes on where the last ended, or the time a delayed
assignment is applied) the integrated clock can stand short of a crossing the
schedule has already taken: a rounding short (2.9999999999999982 for 3), or,
beside a fast part of the model that keeps the solver's steps short, hundreds
to tens of thousands of doubles short, the rounding of its many steps. Read
there as integrated, the trigger fell back, and the plan worked out again
from that clock put a second crossing a little later, where the event fired
again, or again and again until the run was refused (issue #2383). The
runtime (`Triggers::read_scheduled`) reads such a trigger as
integrated and, where that differs from the value it holds, carries the
trigger's species forward along their rates, as far as the first of them
reaches its rounding (`clock_reach`): two doubles for each step taken since
the run, or the chain of runs it goes on from, began, and no less than one
instant (`kSwitchInstantUlps`). A counter clock's rate is constant between
stops, so the solver integrates it exactly but for each step's rounding,
measured at a quarter of a double a step at most. Each step rounds the clock
by doubles of its value and the time by doubles of the time, so the reach
counts both: a clock at 1e4 stands off the schedule by doubles of 1e4, not of
1. A clock counting up to 0 from -1000 has passed through values of 1000, but
has taken as long to do so at its rate, so the time's doubles cover those. If
the trigger reads the held value again there, the difference is the clock's
rounding and the held value stands; otherwise the value read is taken. So a
clock past a crossing still to come, for which a replan has no stop, still
fires there, as on the previous engine, and a threshold set between legs further
than the clock's rounding is read as set. A clock an event stopped after the
crossing (a rate set to 0) stands as short of it as where it stopped, and is
carried along the rate it had where the schedule took the trigger's last
crossing, in this run or one it goes on from; one with no rate and none
recorded, such as a counter events set, is read as it stands, so a counter
set onto its threshold fires. The rule covers the trigger read before an
instant's batch and in its cascade, at a run's start and where a leg goes on,
and the check that a delayed, non-persistent event's trigger still holds when
its assignment is applied. An assignment fired at the instant that sets a
clock within its rounding short of a threshold it has crossed sets it at the
threshold, as the run loop already takes it where such a trigger rises again
within one instant (SBML 01798): the trigger holds, and a delayed,
non-persistent execution it armed is kept, where the engine had dropped it. A
clock set further off, such as a reset to 0, is read as set.

An event can also set a clock exactly onto the threshold, and the clock can run
back from it at once: a countdown set back to its full time makes `T >= full`
true at that instant alone. That is no rounding, and the rule above must not
take it for one. So a trigger that an event's write moved is read by a rule of
its own (`Triggers::read_after_write`). A clock no event of the batch wrote
keeps the crossing it has just taken: the trigger read otherwise than it held
before the write (`note_those_off_their_value`), and still does by that clock's
rounding alone. A clock one of them wrote stands where it was set. On the
threshold, the trigger holds what its comparisons hold there
(`holds_on_threshold`, below), whatever the rounding of the value written: `S >
0` turns false where an event sets S to 0, and true a double later, so its
event fires again there (#2477). An event that assigns a clock what the clock
holds (`HeldEventMeta::gives_back`: `S = S`, or `S = piecewise(0, X > 5, S)`)
sets nothing. After a delay it gives S back the value S had at the event's
trigger, unless the event reads its values as it executes. Where that one is strict, S is a hair past the threshold, and a
trigger with the same threshold holds on: the event of `at 2 after (S > 1.5): S
= S` fires once, as with `>=`. An event that fires as its own trigger
turns true, and sets the clock back onto the threshold, fires without end: `at (T
> 2): T = 2`. After a delay it has no such trouble, and counts as any other event
does. Two events that each set the other's clock back onto a strict threshold fire
without end too. Both runs are refused, the second once 100,000 batches have fired
at one instant, and the first by the rule below.

An event of any trigger can do this: `at (N > 3): N = 3`, where N grows. Its trigger
is false at 3, the state leaves the surface on the side where it is true, and no
crossing is found for the event to fire at. So `Firing::execute` asks, where
the trigger turned true, whether what an event sets turns that false.
`RepeatGuard` then looks at the end of each step and at each row whether the trigger
is true again with the event not fired for it, and what it set more than
`kLeftBehind` tolerances from where it was put, or from what the event would set it
to now (`at (N > K): N = K`, where K falls). The run is refused there. The
tolerance is that of the largest size the species had had till then, as a virus load
that has decayed from 1e5 is below 0 by an error of that size. An event that sleeps
(GH #95) is watched the same way, so a cap a hair below its threshold is refused as well.

A timer that an event stops at its limit is another matter: `at (T > 1): T = 1, on = 0`,
where T runs at the rate `on`. It stands on the threshold, with the trigger false, until
another event sets `on = 1`, and then T is past its limit at once and the event fires
again. So `read_after_write` takes the trigger to be true still only where the clock would
turn it back at once at the rate it has now (`Triggers::turns_back_at_once`).

A write can also land where the clock already is: `at (time >= 12): T = 1.2`,
where T comes to 1.2 at 12 by itself. The clock stood a rounding short of 1.2,
its trigger has fired, and the write moves it by that rounding. So a write that
moves a clock by no more than `clock_reach` counts as none (`moved_by`, the
largest move of any one write of the batch: an event that sets T away and
another that sets it back have both set it). A strict trigger fires a double
past its threshold, so the write that puts its clock back moves it by no more
than that, and has set it all the same (`Execution::hair_past`).

Between two runs the question is the same, and so is the answer: a trigger one
of whose clocks was set since the last run ended (`note_what_was_set`) is read
by the same rule.

The plan has the same question at every crossing of a counter clock: whether
the trigger holds at the crossing itself, or a double later. The clock worked
out there is a rounding off its threshold, on either side. So the plan takes
the answer from the comparison (`RootTables.holds_at_crossing`): `T >= 2` holds
at its crossing and `T > 2` does not, and each `not` over one turns that about.
Where that is not known, it reads the trigger there as before: for a comparison
that can jump over its threshold (`floor(T) > 2.5`), for one under `xor`, where
two comparisons of the trigger cross at once, and for a counter that only
events set, which has no rounding of the solver's. `holds_on_threshold` is the
same for an event's trigger as a whole, where all its comparisons of a clock
hold on their thresholds.

A trigger can turn false a double after a crossing at which another event fires
and moves the schedule: `T <= 2` for a rising T. The plan worked out again
there starts from a clock that can stand past the crossing, and has no stop for
it. So a trigger whose own stop is still to come is read after such an event
too (`Firing::reads_after`).

A probe reads a clock rounded once more than the schedule's crossing time is,
so a crossing a few ulps before the run's end can leave the last stretch with
its two reads on either side of the threshold, or both on the side before it.
Where that stretch starts within one instant of the run's end, or the clocks
move across it and each stays within one instant of its value at the end
(both measured as `_switch_sensitivity._same_instant` measures two values of
one counter clock, #737), the plan reads the stretch over the span to the
slot's next crossing after the end, which is how it reads a crossing on the
last row. On a model with no counter clock the probes read the time exactly,
and the stretch is read where it is. Two reads that differ anywhere else are
a crossing the schedule missed, and the run is refused.

A switch can hold another in its expression: SBML's nested piecewise reads
`piecewise(true, x >= 0.49, false)` as a truth, which holds its value until
`x >= 0.49` crosses and has no crossing of its own, so the schedule calls it
constant. A slot's stretches are split by its own switch's crossings and by
those of every switch its expression holds; at a crossing that changes nothing,
nothing flips. The same goes on the time alone: `floor(if(time()>p,1.5,0.5))`
changes where its `if` crosses, at `t = p`, and nowhere else. A flip at an inner
switch's crossing carries that crossing's τ, so `max(if(time()>1,1,0),
if(time()>p,2,0))` gives its column in `p` there. Where two such crossings are a
double apart and one of them is not the slot's own, that one does not turn a
switch of two values: the switch keeps its side if it is the earlier, and if it
is the later the value is read past it. So `phase >= 0`, which holds on both
sides of a beat's start, holds there too where another beat's start falls a
double later (MODEL1006230027). For a switch of more values the plan cannot
tell the value between them, and the run is refused.

A crossing on the run's last row is followed past the end, over a span as long
as the run's, to read the side after it, which the row reads where the
condition at the end gives it (D1). The span is halved
while a switch crosses past the schedule's budget there. Only the switches
crossing on the end are evaluated there.

The plan reads no SymPy. The schedule is evaluated in ExprTk, its τ included,
and the probes are the live model's own evaluations. `test_held_engine.py` runs
held runs, plain and with columns, with SymPy's every call counted, and there
are none. (The kink check that refuses a sensitivity run before it, above,
reads the model given's rate laws with SymPy, as on the previous engine.)

A run's plan is kept, and a later run that reads the same is given the plan
kept instead of working one out (#2059). A fit or a sampler runs one Simulator
again and again, at new parameter values each run. What a plan reads is
`HeldEngine._plan_key`:

- the run's span and its columns, of parameters and of initial values;
- the values of the parameters the schedule's trees and the switches' probes
  read, followed through functions and table indexes, on the model the probes
  read. A derived parameter is read as the value it holds;
- the start, where the schedule follows a clock or a probe reads the state
  (the clocks, read where the run starts);
- in a run with columns, each clock's row of the columns where the run starts
  (below), so a run whose clock is seeded otherwise (set, saved, or carried
  from another run) is not given that plan, though it starts from the same
  state.

A run that moves only parameters the plan does not read, as a fit moves its
rate constants, is given the plan kept. Where the schedule reads a value no
parameter gives as it stands (a function's, an observable's or a species',
other than a counter clock's, which it reads at the run's start), or a delay,
the plan is worked out every run. Eight plans are kept, the oldest
dropped first. All of them are dropped where which derived parameters follow
their expressions changes, since the schedule is then made again.
`test_held_warm_runs.py` checks each warm run to the bit against the same run
on a Simulator built for it alone.

Within a run, an event that moves the schedule has the plan worked out again
where it fires (G7 step 7): one that moves a switch or a smooth pulse the
schedule places, and, in a model with a counter clock that a reaction moves,
even at a rate of 0, one that writes any parameter or counter, since the plan
goes on from where the run has integrated that clock
(`HeldEventMeta.moves_schedule`). In a model without one,
an event that writes only what nothing scheduled reads, such as
a rate constant, leaves the plan as it is (#2435). The run keeps its plan
between such fires, and a fire works out again only what it changes
(`bngsim._held_replan`, #2409).
Worked out over the whole rest of the run at each fire, a run whose events
fire F times did planning work that grew as F², and BIOMD0000000408 ran 50
times slower held than on the previous engine. A fire works out again:

- from the fire to the run's end, the crossings of each switch it moves
  (`CrossingSchedule.event_moves`), and of each switch on a counter clock with
  a rate other than 0, which the replan starts again from where the run has
  integrated it (#2383);
- near the fire, the crossings of each slot and event line with a crossing
  within one instant of it, or of the last replan's start (a slow counter
  clock makes that instant long, and the clocks moving at this fire can make
  this one short): from the fire up to the first crossing whose next stretch
  has a point `_READ_AT` reads inside it. Past that crossing, nothing a
  stretch reads depends on where the plan started;
- the first crossing after the fire of the line of each event that stands
  true after this batch or the last one's: a stop held at it depends on which
  events stand, and a delayed event's next crossing is not near the fire;
- each slot with a crossing where an event line's crossing moved to or from,
  where a row reads the slot as the event does (#2388);
- at each instant any of these changed, what joins slots and lines there: an
  event held at its crossing (#2386) and the τ of a fire moved past its
  crossing.

The rest of the plan is kept as it was. Where a fire moves every slot and
line, keeping the plan saves nothing, and on a small plan it costs more than
working the plan out again: that replan works out all of it, as without a kept
plan, and keeps nothing, and the next fire that moves only some keeps it anew.

The result is the plan a full replan gives, to the double. With
`BNGSIM_HELD_CHECK_REPLANS=1` set, each replan is worked out both ways and the
two compared field by field, as is what the run keeps of its plan after the
fire with what a full replan would keep; a difference is raised as an error.
Checking, the run keeps its plan even where a fire moves every track, so each
replan after its first is one checked. `test_held_kept_plan.py` runs models
that cover each rule that way, the issue's two models included, and a model
whose fires take each way as shipped; and it counts the planning work, which
grows with the fires and not with their square.

The run is handed what a fire changed, and no more of the plan (#2435).
`HeldRescheduleResult` has the instants worked out again and the times of
those taken away (`gone`), and the stop schedule puts them in the plan it
holds (`StopSchedule::replace_after`). An instant says that it lands the
moving clocks, not where: the result gives each one's value and rate at the
fire once (`HeldClocks`), and the run works out where a clock stands at an
instant, `x_i(t_start) + r_i·(t − t_start)`, as the plan rounds it, only
where it lands one.

A trigger that counts from a time a fire sets has the least to work out:
`time - last > period` crosses once, at `last + period`. The two events of
BIOMD0000000408 set `last = time` a thousand times in each unit of time, and
asking for the plan was 80% of its run. So the run has each such trigger from
the start (`HeldPlan.timers`, `bngsim._held_timers`), with the formula of the
time each of its comparisons crosses at, and puts its stops where the plan
would (`HeldTimers`, `src/held_timers.cpp`). It asks for its plan as before in
a model where the plan has more to say of them: one with a clock that counts, a
smooth pulse, an event on the state that moves the schedule, or a delayed one
that does. In the others it asks at any fire where a crossing is within
`kHeldTimerApart` of the fire, of the run's end or of another stop, or where an
event stands true after its fire, since what turns first there is the plan's to
tell (`StopSchedule::place_timers`). With `BNGSIM_HELD_CHECK_REPLANS=1` it asks
every time, and the stops it would have placed are compared with the plan's.
`test_held_timers.py` runs models of each case both ways, to the bit, and
counts the plans asked for.

So a fire costs what it changes. That is still much where it moves many
crossings: those of a switch that turns often and that the event moves, and,
at every fire that has the plan worked out again, those of a switch that turns
often on a counter clock no event sets back, such as `sin(c*300) > 0`. The
planning of such a run still grows with the square of its length.

## The run loop

`held::run` (`src/held_engine.cpp`) runs the plan on an integrator. In the
contract's terms:

- **G1**: a branch holds between instants. The loop sets a slot only at an
  instant of its plan.
- **G2**: a crossing is a stop hit exactly. The integrator never steps past the
  next stop and returns on the double the plan gives.
- **G4**: at an instant whose flips the right-hand side reads, the run restarts
  exactly at (t\*, x(t\*)) on the new branches, and the restart takes a first
  step. A flip only the outputs read sets the slot with no restart. Nor does one
  read only in the condition of another switch, as the inner `floor` of
  `floor(floor(time())/24)` (`HeldModel.in_rates`, #2477), in a run with no
  event and no state switch: the other switch's own flips are in the plan. With
  either of those, what reads the condition may go by it, and the run restarts
  there. So does a run with columns where a switch the rates read turns at the
  same instant, or could turn there and is only found to as the run goes (a
  comparison of `floor(time())`, one of the plan's `dependents`): that switch
  may move with a parameter only through this flip, which has the τ.
- **G6, D1**: a row asked at t is reported at t. The instants at or before
  a row are applied before the row is recorded, so a row exactly on a crossing
  reports the state and columns after it (D1 (a)). It reads each switch that
  crosses there as the condition gives it at that instant, from the instant's
  `row_flips`: the slots are set for the row and set back after it, with no
  flip of the run's, and an event's replan there replaces the slots it moves
  (`HeldRescheduleResult.row_flips`). The dependent slots and the rooted slots
  are read again with them, each rooted slot by its condition at the row's
  state, as the previous engine reads a row (`max(dose, X)` beside
  `dose := piecewise(5, time <= 2, 0.5)` reads 5 at 2), and set back too. A
  row at the start or at an instant with no `row_flips` reads the rooted slots
  so as well: one on its own surface there holds the side G9 or the instant
  gave it (`floor(15*X)` at X = 1 falling), where the row reads its
  condition. The roots are evaluated together (`Host::eval_roots`), with the
  model's functions once.

  A counter clock can come to an event's threshold on the row but for its
  rounding (`Host::trigger_turns_on`), and the plan then has the crossing a
  little to one side of the row. A row as near as that to the crossing, a few
  parts in 1e14 of the time, is on it: which side it is on cannot be told. What
  the row shows is what the trigger holds on its threshold. Where that is true (`HeldEventStop::on_timer`: `T >= 2`),
  an instant a little after the row is taken at the row
  (`Loop::take_timers_at_the_row`), as the previous engine does. Where it is false
  (`HeldEventStop::past_timer`: `T > 2`), the event follows the row, as D17 has
  it for `time > 2`, and an instant a little before the row, or on it, is taken
  a double after it (`Loop::leave_timers_past_the_row`): the event alone, and
  not a switch that turns there. It stays with the switch where an event the
  engine roots could read it: the two fire as one batch.

  A condition on the time alone has no such rounding. A replan passes over a
  timer's crossing a rounding past the instant it is made at, as the one just
  taken (`Planner._just_taken`), but not a crossing of `time > 24`, which is
  still to come.

  An event that belongs on the run's last row can have its instant a little
  past the run's end. It was left to a run that goes on from there, and was
  lost where the timer was set back between the two. So where an event reads a
  timer the plan is worked out a little past the run's end
  (`HeldEngine._past_the_end`). A run that goes on from there has the crossing
  in its plan again, too close to its start for the solver to step to, and
  passes it over (`Loop::pass_timers_already_taken`).
- **G7 step 2 with events**: the rooted slots are settled after every flip of
  an instant, as at an instant with no event, not only after one the
  right-hand side reads: `X > thr` beside `thr := piecewise(0.5, time >= 2, 5)`
  read only by outputs turns at 2 in a model with events too.
- **G7 step 3**: the events of an instant read each switch as a row there
  reads it (#2388). SBML reads an event at the time it fires, where `time > 2`
  at 2 is false though the run has taken the side past it (step 2). The
  instant's `row_flips` are set, with the dependent and rooted slots read
  again as for a row, before the batch fires and again after each fire's
  re-reads (step 4), and set back after the batch: what an event assigns,
  its priority, its delay and the column jump read the switch at the crossing,
  and the run goes on from the slots as it holds them. An event at the start
  reads `start_row_flips` so. The state at a crossing is known to a rounding
  error, so where a trigger that has turned true does not read true as written
  there (`q >= c` with q a double short of c), what its event assigns, its priority
  and its delay are read a rounding error further along the flow, at the first
  place tried where it does (`Firing::where_it_turned`, #2060), and a value that
  steps between the two is taken from there. For a comparison of a counter clock,
  what a row reads at its crossing is told by whether it is strict
  (`RootTables.true_on_threshold`), and not by the clock's rounding.
- **G5**: at an instant, the columns jump (below).
- **D2 (a)**: two instants a double apart are two instants. The second is
  applied where the run stands, with no step, so CVODES' `CV_TOO_CLOSE` never
  reaches the caller. A row within the solver's roundoff of the start or of a
  restart is owed the same way (#1646). Where the model moves over that gap by
  more than its tolerance, a run that has restarted steps over it on the
  solver's own clock (below, #1836). One that stands at its start refuses the
  row, as the previous engine does.
- **D7, D8**: at each instant of the plan, the loop first moves each counter
  clock that stands within one instant of where the plan has it
  (`HeldPlan.clocks`, or those of the last replan: `x_i(t_start) + r_i·(t −
  t_start)`) to that value (`Loop::land_clocks`). The integrated clock stands a
  rounding error to one side of the crossing or the other, 496.99999999999994
  for 497 in SIR_v4's shape, at some tolerances and row counts and not at
  others, and on Linux at others than on macOS. The side inside a pulse that
  opens there as a power of the clock's distance past it, `((t − t*)/D)^0.2`,
  is NaN a double before t\*. A few doubles past it the power is already far
  from its value on the edge, the more so the later in a run it is (#1836). A
  row on the instant, the last row of a run included, reads the clock as it was
  moved. A clock is left where the run integrated it where the move would take a
  rooted switch or trigger over its surface, or onto it: `floor((c - 1e6)^2/9)`
  steps at c = 1000003, and the run looks for that crossing itself. One instant is that engine's `one_switch_instant`, 64 ulps
  (`kSwitchInstantUlps`), read through the host (`Host::one_instant`), as the
  plan reads a clock's rounding (`_within_clock_rounding`, #737). A clock
  further off than that is left where it is: an event or a rate has moved it
  since the plan was made. In a run with columns the flows before the instant
  are read at the clock as moved too, unless they are not finite there. The
  previous engine moves every clock that stands short of its threshold onto
  the threshold, within 1e-9 of it (#82).

  Where the flows on the branches just set are not finite, they are read a
  little later along the run's own path (below). Where that does not help
  either, the run is refused with `solver.branch_not_finite`. Flows that are
  not finite on the run's last row are not refused.

### The solver's own clock (#1836)

CVODES adds each step to its time. Late in a long run the doubles are far apart: at
t = 1e14 a 64th. A step shorter than half of that leaves the time where it was, and any
other is rounded, so the run takes one step and CVODES counts another. After a switch
the first steps are as short as the tolerance asks, whatever the time. So a switch late
in a run gave wrong columns with no error, or ended the run, and a tighter tolerance
made it worse.

So each restart of a held run starts CVODES' time at 0 again. `SolverClock`
(`src/solver_clock.hpp`) says which time of the run a time of the solver's stands for.
The code calls the run's times `t` and the solver's `u`. A run that starts at another
time than 0 counts from 0 at its start too (`count_from_the_start`, #1929). The two are
the same until the first restart only in a run from 0, and in one that is left out there.

- The run's time at `u` is the last double at or before it, and `own(T)` is the first
  `u` that is not before T. Both are worked out from the exact sum. So a condition on
  the time turns at `own(T)` on the solver's clock and nowhere else, whoever looks for it.
- Everything the model reads is read at the run's time: the callbacks turn `u` into it
  (`run_time` in `src/cvode_simulator.cpp`). An instant, a row, and the time an event
  reads are doubles of the run's time, as they were.
- A state can cross its surface between two doubles of the run. The run stands at the
  one before, and the clock keeps the rest (`past_`), so that the time to the next
  instant is right. Two crossings can then come at one double of the run, one after the
  other. The checks of what comes close together (`check_order_nearby`, the events
  beside an instant, `CrossingGuard`) count the second as coming after the first.
- A rate that reads `time()` still has steps in it, one for each double of the run.
- CVODES guesses its first step from how far it is told to go, and the steps after it
  follow that guess. On the run's own time the distance hardly counts. From 0 it does, to
  its last bit, so moving a switch time a little gave other steps, and the difference
  of two runs was the difference of their errors: 1e-4 to 1e-2 off at the default
  tolerances, for 1e-6. So for the first step after a restart CVODES is given the distance
  to the next stop, or to the run's end, rounded down to a power of two
  (`CvodesIntegrator::goal_to_the_horizon`), and never that to a row (G6). With the same
  first step each time, a switch that chatters at a state near 0 can come back to the
  same state for ever. So where a restart came soon after the last, which is where
  `kHeldChatterCrossings` stretches as short fit in what is left, the distance is up to
  2^7 less, by shares that do not repeat. Most such runs then get on. Those that do not
  are refused by `CrossingGuard`, or go on until they time out, as they could before.
- Near 0 the solver's clock tells the shortest step from none, but the state may not:
  0.5 + 5e-17 is 0.5. Where a rate is as steep as `(X - 0.5)^(-0.5)` is a few doubles
  past 0.5, the solver takes such steps for ever, with X where it was and the rate as
  high as at first. On the run's clock they did not move the time, and the run was
  refused as stalled. So a step is counted as one of those
  (`CvodesIntegrator::too_short_for_long`) where it would not have moved the run's time
  either, and 2^40 like it would not reach the run's end. After 10,000 in a row the run
  is refused.

A run whose rates read the time takes its first steps on the run's time where the doubles
there are farther apart than `kTimeIsFine` (= 0.01) of `rtol` times the run's length. From
0 those steps would be right, and the rates still wrong: a rate that follows the time gets
it in steps, which at `t = 1e12` is 5,000 times the tolerance of a run of 5 at
`rtol=1e-8`. On the run's time it takes steps that do not move the clock, and warns of
them (`RoundoffStepWarning`). The checks on a start far from 0 are as they were
(`_refuse_so_far_out`, `refuse_a_start_too_far`).

The loop stops on every instant and pulse stop it reaches. The run's
`timeout=` covers the whole run, the plan included: the plan reads the clock as
it is worked out (a plan kept is not worked out again), and the loop at each row
and each stop. It never hands a run
to the previous engine, and its `CvodeSimulator::run()` has no mode for it: both
engines call the same setup, row and teardown helpers, which were moved out of
the warm run for this.

## The columns

A run with `sensitivity_params` or `sensitivity_ic` integrates the
forward-sensitivity columns with the state, under CVODES, as the previous engine
does. Between instants nothing differs. At an instant the columns jump by
#2049's `crossing::batch_jump` (contract G5),

    s⁺ = s⁻ + (f⁻ − f⁺)·τ,

where f⁻ and f⁺ are the right-hand side on the branches before and after the
instant, at the state there, and τ = ∂t\*/∂θ is how the crossing time moves with
column θ. The jump reads the flows on either side and the plan's τ alone, never
the state the switch reads (G5). A row on the instant reports the jumped
columns (D1 (a)), the run's last row included, and the integrator restarts with
them.

**τ** comes from the crossing schedule's exact derivative trees, `dT/dp`,
evaluated in ExprTk when the plan is made, never from moving the clock by a
nudge and never from SymPy in the run. For a parameter that sets a crossing in
closed form (`time() > c`), τ is the closed form's derivative; for a periodic
switch (`floor(time()/c)`), the n-th crossing's τ is n; for a crossing the
schedule solves (`time() − e·sin(time()) > M`, Kepler's equation), τ is the
implicit derivative of the solved root (D11 (b)). A derived parameter is
followed through its expression as it is attached when the plan is made: one
pinned by `set_param` (#188) moves no crossing, and the schedule is rebuilt
when what is attached changes. A column of an initial value moves no time
switch, and its τ is 0. A flip that only bends the right-hand side (a switch
whose sides meet) has no jump (G5), and a flip only an output reads moves no
column.

A bend on the edge of a singular power is the one exception, where the
integrator carries a column across it in a frame (below). The run stops on
the double t\* the schedule gives, and that double can fall short of the edge
by part of an ulp: a pulse that closes as `(1 − (t − on)/D)^0.2` at `on + D`
reads `1 − (t* − on)/D` as 2.2e-16, not 0, at `on = 0.3, D = 0.6`. Its column
rises over that sliver as `(t_edge − t*)^0.2`, by about 1e-3 here, so the
column after the bend misses it unless the run takes it. The loop jumps such
a column at the bend as at a jump, by the flows of the bend's own flips, with
the frame's c as its τ (`Jump::jump_tau`): the term is 0 in exact arithmetic,
and that rise in floating point. Without it the columns of `on` and `D` are
about 1e-3 off at every row after this edge, with no warning; the previous engine
gives them right. The bend is a bend in the plan only where the power is
written as a number: where it is a parameter, `(1 − s)^(a − 1)`, the plan
cannot tell that the law goes to 0 at the edge, takes the close for a jump,
and its τ takes the rise already.

**τ on a clock** (#2054). A clock crossing is at `t* = t_start + (c −
x_i(t_start))/r_i` (D7), so it moves with each column that moves its threshold,
the clock's rate, or where the clock starts. The schedule's `dT/dp` holds the
clock's start fixed (`ScheduledCrossing.derivs`), and gives `dT/dx_i` at the
start apart (`clock_derivs`). The plan adds the two:

    τ = dT/dp + Σ_i dT/dx_i · s_i(t_start),

where `s_i(t_start)` is clock i's row of the columns the run starts with
(`HeldEngine._start_columns`): the seeds of the parameters its initial value
reads (`T0` in `T() T0`), 1 in the clock's own initial-value column, and, with
`carry_sensitivities=True`, the columns the last run left. A clock set by
`set_concentration` or saved by `save_concentrations` reads no parameter, and
its row is 0. The plan hands these rows to the run (`HeldPlan.start_species`,
`HeldPlan.start_rows`), and the run checks them against the columns it seeds
before it takes a step: a plan that disagrees is a bug, and the run says so.

**Frames** (#545, #760, #2054). A pulse that opens as `((t − on)/D)^(a−1)` or
closes as `(1 − (t − on)/D)^(a−1)`, with 1 < a < 2, has a right-hand side
that is infinite at that edge in the column of each parameter that moves the
edge: the column is finite and owed, but its forcing is not integrable by a
step. The previous engine carries such a column across the edge in a frame that
moves with it, `V = S + c·f`, with `c = ∂t*/∂p` the rate the edge moves at
(`ComovingFrames`), and the held engine's integrator does the same, with the
same cases the generator writes (`bngsim_codegen_comoving_case`). A column
enters its frame at the crossing whose `moves` (the plan's ∂t*/∂p of every
crossing, bends included) match its case's `c`, or a sixteenth of the stretch
ahead of a closing edge; it leaves at the next restart. The integrator never
steps past a frame's stop, and its right-hand side for a column in a frame is
the comoving one. Where a column moves an edge it has no case for, or
restarts too close before such an edge to enter, the run is refused as on
the previous engine. A frame takes out of its column only the powers whose edge
moves at its own `c`. Where another switch on the same instant is the edge of
a singular power on the side of it the frame runs on, and the column moves
that edge at another rate (two windows that close together, each with
parameters of its own), the frame would keep that power's unbounded forcing,
and a column that would be in such a frame is refused, ahead of the run. A
frame entered ahead of the instant runs before it, and one entered at it
after it; a closing power is on before the instant and an opening power after
it, which the generator says for each slot, with whether the crossing is the
power's edge (`bngsim_codegen_slot_power`). So the column of a window that
opens at the instant another window closes, each with parameters of its own,
is given. Where a power's base reads a counter clock, the generator cannot ask
it at the crossing, and the power is taken to be at its edge at every
crossing of its slots, on both sides. The previous engine refuses every column in a
frame at a closing edge that shares its instant with another switch. A switch on a parameter in the held copy (`if(t < tsw, on,
on2)`) is a branch slot there, fixed between its crossings; the generator
splits a law over its slots' sides, so each side is a plain window with a case
of its own, where the previous engine reads the condition and has none.

**An instant with several flips** is one batch (G7). Where every flip the
right-hand side reads has the same τ in a column, the column jumps once, from
the flows before the batch to those after it. Where a column's τ differ, the
column moves the crossings apart: they do not cross together under it. The
engine then jumps the column one group at a time, through the flows between
the groups, in both orders a column can move them in (τ ascending, the
parameter raised, and descending, lowered). Where the two agree to within
their rounding, the order does not matter and the column takes the result:
`if(time()>c,k1,0) + if(time()>e,k2,0)` at c = e jumps c's column by −k1 and
e's by −k2. Where they differ, the order decides the result, and the column has
one slope for its parameter increasing and another for it decreasing:
`if(time()>c,1,0)*if(time()>e,k1,0)` at c = e turns on at max(c, e). Where every
flip is a scheduled crossing, the column takes the first of the two, that of the
ascending order, and the run notes it (`ColumnsHost::note_one_sided`), warns
(`OneSidedSensitivityWarning`) and lists it in `Result.one_sided_sensitivities`
(D20). A switch time on a table's step (`table_kink_switch_time`) is the same case:
the gate and the table's step cross together at tau = 3, and tau's column is the
slope for tau increasing. Where a state crossing or an event is among them, the
column is refused (D12) with `SensitivityRefusedForParametersError`
(`sens.refused_for_parameters`), naming the instant and the columns; the others may
be run without them.

**A switch time on the run's start** (D20). `if(time() >= lag, k, 0)` at lag = 0 is
on from the first instant of a run from 0. A larger lag turns it on later, inside
the run, and a smaller one turns it on before the start, where it changes nothing.
So the plan lists each slot that crosses on the start and that some column moves
(`HeldPlan::start_jumps`), with the value it has before the crossing. Once the first
row is taken, the run jumps the columns there (`Loop::jump_at_start`): the two orders
are composed as at any instant, but a τ below 0 counts as 0 where the parameter
increases, and one above 0 where it decreases (`FlipsAt::kStart`). A run that carries
its columns on from the last one, but starts at another time than that run ended at, as
a measurement from 0 after an equilibration to 400 does, begins a clock of its own, and
makes the jump too.

A run that starts where the last one ended (`HeldPlan::goes_on`) finds the jump made,
on that run's last row. But a dose or a new parameter value between the two can change
what the switch does. So the seed keeps the columns from just before that jump
(`NetworkModel::SensSeedEnd`, noted by `Loop::note_jump`), and the run makes the jump
again from those (`Loop::jump_again`). If it comes out as the seed has it, the run goes
on from the seed. If not, a column whose crossing comes later as its parameter increases
takes the new jump, one whose crossing comes earlier keeps the seed, and both are listed.
A column that has crossings of both kinds there is refused: each run would make a part of
its jump. A row of the seed that was written between the runs, as
`declare_ic_sensitivity` does, is left as written.

**A switch time on the event that sets it** (D20). After `at (D > 1): P = time`, a
condition `time >= P + lag` at lag = 0 crosses at the event's own instant. The replan
there finds the crossing on its own start, for the switches the event moves
(`Planner._add_start_jumps`), and the columns jump at it after the event's own jump
(`Loop::jump_late`). There a τ is counted from the event's: a column that moves the
event moves the switch with it, by the same τ, and has nothing to jump, while lag's
moves the switch alone and is one-sided.

A plan with columns looks for its crossings from a double before its start, so that one
pass finds those on the start as well. It makes a second pass for them where a switch it
asks of is found by bracketing, or where the model has smooth pulses: a pass that starts
elsewhere can find another last digit of the one, and other stops for the other.

A column that moves an *event* off either place is refused: a trigger that turns on the
run's start (`Planner._refuse_start_crossings`), or on the event that sets its time
(`HeldPlan::start_triggers`). Whether a trigger turns there is asked of the trigger
itself, just before the start, on it and just after it, at the state there. So
`S*(time >= lag) > 0.01` at lag = 0 is refused where S is 1, and is not where S is 0
and the condition does not hold on either side.

A crossing time with no derivative in a column is refused the same way, with
τ NaN in the plan. The schedule says where (`ScheduledCrossing.kinks`): where
a comparison of parameters that picks the crossing's closed form, or the branch
of its dT/dp, holds with its two sides equal. `time() > max(c, e)` at c = e
turns on at c on one side and at e on the other, and `(time() − c)·(time() −
e) > 0` at c = e has a double root, two crossings on one side and none on the
other. The columns of the parameters the comparison reads, followed through the
derived parameters that read them, are refused there; a double apart, there is
no tie, and the columns are the side's (D2 (a)). A touch that a column moves
(a crest that meets its level, a residual flat in time where it reaches 0) is
the same: the switch keeps its value through it, but the column opens or shuts
a window there, so the slot is set again at the touch, to the value it has,
with that column's τ NaN. Two crossings of one switch at one instant whose τ
differ are folded into one by the schedule, with those columns NaN. At a tie,
the previous engine refuses every column of the run (`SensitivityUnsupportedError`);
off it, it runs them, declining its analytic sensitivity right-hand side for
`max` and `min` with a warning. These columns stay refused here too (D20): one
crossing with two forms has no order to compose.

A state that comes to rest on an event's threshold crosses it by the solver's
error, at a time with no derivative either: V decays to 0, and `at (V < 0): V =
0` guards it. Most such guards change nothing. Where no switch turns at that
instant, and the events there change neither the state nor the column by more
than the solver's error (`kHeldRestBand · √N` of its tolerances, for N
species), the column is the same whenever they fire, and whether or not they
do: it is carried across with a crossing time that does not move
(`ColumnsBatch::fix_the_time_of_empty_fires`). The same is done where the
events only set flags (`EventJump::sets_only_flags`). Such an event waits for
one species to cross a level that does not move, and writes constants that
another event takes back where the species crosses the same level the other
way. No event reads them. A
rate that reads one reads no other species and not the time: with the species at
rest on the level, what the rate is there it is for the rest of the run. The
rates of the state and of the column after the events have to be those before,
but for what the solver's error in the two makes of them. A model with switches
is not tried. In BIOMD0000000148 a flag
set at `x1 > x1_bar` multiplies `(x1 - x1_bar)`, and x1 comes to rest at
x1_bar. What the flag is then follows the plain run, whose value for it is up
to the solver as well. Where an event gives a dose, resets a timer or counts,
the result depends on when the state crossed, or on whether it did, and the
column is refused. Most such runs do not get that far, with columns or without: the
[run itself is refused](#an-event-that-reads-such-a-surface).

**A guard on what dies out (D8).** `HeldRoot::fades` marks a surface that is a sum of
species, `N > 0`, where every rate that reads it goes to 0 with N. `Host::lift_surfaces`
is asked at the start and at each row, and from when N has been well above its absolute
tolerances the run reads that surface a little above 0
([held branches](held-branches.md#contract-d8)).

**Flows with no value at an instant (D8).** `if(A + B > 0, A/(A + B), 0)` is 0/0
where two empty pools begin to fill, and `if(time > on, (time - on)^(b - 1), 0)`
with b < 1 is infinite at `on`. `read_first_flows` (`src/held_first_flows.cpp`)
reads such flows later on the run's own path: at 2^-12 of what is left of the run
or less, and then at a sixteenth of that, seven times, and closer still while a flow
does not tend to a number yet. Each look is one step of the three-stage Radau IIA
method from the instant, whose stages it takes again from the flows they lead to until
they stay the same (`StepAhead`), so that a pool that fills through another that is
filling has its own amount there. An entry whose last limits, each worked out from
three looks, agree takes the last of them. One that grows by less than 1 over the time
past the instant is taken as 0 there, and what it adds up to is worked out as below.
Any other refuses the run. The columns' right-hand sides are read the same way, and one
whose species has no value at the instant is read even where it is a number itself: the
generated derivative of a power is written to give 0 where the power has none.

CVODES cannot step from there either: its first guess leaves an empty pool that
fills through another where it is, and it would read the rate at the instant
again. So the restart is given the state at the end of one of those looks
(`Integrator::set_first_steps`), and goes on from there.

How close a look can be depends on what the flow reads. One that grows as the time does
can be read no closer than the doubles of the time allow, which are the further apart the
later it is. One of the state, such as `log(X - Xth)` where X comes to Xth, has nothing
to do with how late it is. So the looks are a share of what is left of the run alone, and
the first that gives no value ends them (#1836).

- Where every entry tends to a number, that is the longest look of at most 2^-18 of
  what is left of the run, since close by a flow that is the difference of two is lost
  in their rounding. Its state and its columns must agree with the same stretch taken
  in two steps to 1e-10, or a closer look is taken.
- Where an entry grows, six looks of their own are read, the first at 2^-40 of what is
  left of the run. The last of them can be too close to tell from the instant, and then
  the first is moved out sixteenfold until all six have a value and agree, up to 2^-28
  of the time. Such a rate is a sum of powers of the time since the instant, `u^(b-1)`,
  `u^(2b-1)` and so on for a drug whose shape is b, and each falls from look to look by a
  factor of its own. So the looks alone say what it has added up to (`added_up`), and how
  closely. Where that is not close enough the run is refused by name: the amounts at a
  shape under about 0.1, and the columns at one under 0.2 to 0.3.

No root is looked for within that step. So of the looks there are, the longest is taken
that has every root on the side the closest has it on, and the closest itself where the
run has a stop condition. Where the next stop or row comes sooner than all of them, the
solver starts at the instant.

An event of `at (time > on)` fires a double past `on`, and the solver is started again
there, where the rate of a drug release is a number, and too steep to go on from. So where
the first batch of the instant was at another double (`Loop::began_at`), the flows are
read there as well, and are taken from there if one has no value (`Loop::check_flows`).

**D8 for the columns.** Where the integrator can evaluate the columns' right-hand
side outside a step (a generated sensitivity right-hand side), it is checked on
the branches the run starts on and on those just set, and a column not finite
there is refused with `solver.branch_not_finite`, naming the column, the
switches and the species. With CVODES' difference quotient there is none to
check, and CVODES reports what it meets.
The refusal is right where the column itself is not finite (`k1·sqrt(p)` at
p = 0). Where only its right-hand side is, the column is finite and owed
(the contract's Refusals table), and is carried in its frame (above), whose
right-hand side is the one checked: a pulse that starts as `((t − on)/D)^0.1`
or ends as `(1 − (t − on)/D)^0.1` gives its columns, at the rows on its edges
too, as the previous engine does. A right-hand side in no frame can be infinite on
the surface with a finite integral too, as d/dXth of `(X − Xth)^p` with
0 < p < 1 is where X crosses Xth, or a counter whose rate is not 1 does. CVODES
cannot take that integral: over a double of the time such a power moves by most
of itself. So the loop works the columns out apart from the solver over a short
window past the surface (`columns_opening` in `src/held_column_jump.cpp`,
#2059), twice, with the power read at two distances from the surface, and gives
the integrator the result (`Integrator::set_columns_opening`). It goes along a
straight line with the window's integral, so columns read inside the window (at a
row, an event, another crossing or the run's end) are moved from the line to the
power (`HeldRestartLimit::read_column`). A column in a frame needs no window and
gets none. The window has to be short beside the time the state takes to move, and not
so short that the power is lost in the rounding of the state. That time is the fastest
species' own, or a longer one where the fastest has all but decayed. So windows are
tried from 2^-16 of the fastest species' time scale up, 256 times longer each, and the
first whose two results agree is taken (`longest_windows`, #1836). One 256 times longer
still is tried where the power grows and none of those will do, or where the state moves
by next to nothing over them. A read that rounds the state back onto the surface can
have the value of the other side, so it is left out with those closer
(`drop_those_on_the_surface`). The crossing is
located a rounding error past the surface. Where the columns jump, the jump is read there
and has that stretch of the integral in it, so the window leaves it out. Where the flows
only bend there is no jump, and the window takes it in (`bend`). Where no window's two
results agree, the run is refused by name, as on
the surface; so is one where two powers of different exponents open at one
crossing. At p of about 0.2 and less the columns can stay 1e-6 to 2e-5 of
themselves off, however tight `rtol` is. Where the state's own right-hand side is
infinite at an edge the run comes to (a < 1), the run is refused (D8). So is a jump of the columns whose
flows before the instant are not finite, as where the stop rounds a double past
the edge of a power's domain and the branch it leaves reads
`(1 − s)^0.2` at 1 − s = −2.2e-16: the refusal names the switches and the
values they leave. The previous engine fails there too.

**What is left on the model.** After the run the columns at its end are left on
the model given as its dx/dθ, as the previous engine leaves them, so a second run
with `carry_sensitivities=True` continues the first.

**Where the two engines differ.** A model with no switch, and no smooth pulse on the time,
gives the previous engine's columns to the bit. A model with time switches gives columns within the
run's tolerance of its: the two engines step differently around each
crossing. The previous engine refuses the columns of some models the held engine
runs: a sawtooth's (`floor`), a crossing the schedule solves (Kepler), and
initial-value columns of models whose tables or `wrap` it has no analytic
sensitivity right-hand side for. At a tie of the parameters that set a crossing
time (`max(c, e)` at c = e), the previous engine refuses every column of the run,
and the held engine the tied parameters' columns alone. The held engine's columns there agree with
central differences of plain runs, or with the closed forms the tests hold
them to.

On a clock switch the held engine's columns are within the run's tolerance of
the previous engine's off the crossings. On a row exactly on a clock crossing, the previous
engine reports the columns of the side before it and the held engine those of
the side after it (D1 (a)), as both do on a time crossing. Where the held copy
reads a switch on a parameter as a branch slot (Frames, above), the held
engine gives columns the previous engine refuses: an onset chosen by a condition on
a parameter (`if(t < tsw, on, on2)`), alone or beside a window whose onset no
condition chooses, and a power's base that a parameter's time switches on
(`(Ca/S)^m` with `Ca = piecewise(0, time < t0, …)`). A step on a pulse's
closing edge, which the previous engine refuses since its nudged probes read the
closing power a hair from its zero (#949), is placed from the schedule (G5),
and its columns are given; so are those of a window whose closing edge
another window opens on, on the time, with a power regular there. Where the
opening power is singular, each window with parameters of its own, the
opening window's columns are given and the closing window's are refused (the
integrator enters their frame after the instant too). On a counter clock the
closing window's columns are refused in both, as on the previous engine. Where a
switch on the time picks the onset of a pulse whose closing power is singular
(`onset = if(t < tsw, on, on2)` beside `(1 − (t − onset)/D)^0.1`), the held
engine gives the columns, and refuses by name those of two such pulses that
close at one time; the previous engine runs neither (#2059). A crossing within an instant after an edge a
column's frame moves is refused on both engines, by another message: on the
held engine, as a restart too soon after a switch time.

## State switches and `root_on_t` roots (#2055)

A model with state switches or unbracketable `root_on_t` time switches (D11 (a))
augments `HeldPlan` with four root tables built without SymPy (using the
symbolic expression differentiator from `_crossing_schedule`):

- **roots** (`HeldPlan.roots`): deduplicated root residuals `g(t, x; b)` (zero
  surfaces for `compare`, `equal`, `not_equal`, `truth`, `min`, `max`, `abs`,
  `clamp`, `inrange`, `iclamp`, `sgn`; active-cell bounds `[lo, hi]` for
  `floor`, `ceil`, `trunc`, `frac`, `mod`, `round`, `rint`, `roundn`, and
  `table` knots), along with exact partial-derivative trees `∂g/∂x_i` and
  `∂g/∂t` for G9 classification;
- **dependents** (`HeldPlan.dependents`): outer switches whose expression reads
  another switch's branch slot (such as nested `if` / SBML `piecewise` or
  boolean combinations), updated in topological order whenever a root flips;
- **slots read at the rows** (`HeldPlan.at_rows`): in a plain run of a model with no
  event, the slots that would be roots, or dependents, and that only outputs read.
  Nothing the run integrates reads them, so they have no root and no step is searched
  for them: each row sets them by their conditions at its state
  (`held_read_at_row`), each after those it reads (#2551). Left as roots are a surface
  that a rate reads too, and a sum of amounts that fades (D8), which a run does not read
  as written. A run with columns, a march for a steady state, a model with an event and
  one whose rates jump at a state switch have none: the last can slide along its surface,
  where an output reads its switch by the share of each side (G8), also as the same
  surface written another way;
- **refusals** (`HeldPlan.refusals`) and **flow scales** (`HeldPlan.flow_scales`):
  D8 marks for branches that are non-finite on or past their surface (checked
  both on arrival and on departure from a surface, and isolating the offending
  switch when several sit on their surfaces), plus per-species additive flow
  term scales so `dot_plus_scaled` in `src/crossing_record.hpp` reads balanced
  one-species flows (`k1 − k2·X` at `X = k1/k2`) as zero to within rounding.

On a rooted run, `CvodesIntegrator` installs `CVodeRootInit` (with
`CVodeSetRootDirection` aimed at the leaving direction so stale 1-ulp bounces
do not re-trigger) and steps in `CV_ONE_STEP` mode using the next scheduled
stop or the run horizon `t_end` (never an intermediate output row, preserving
G6). After each internal step `[t_a, t_b]`, `HeldStepScreen::screen`
(`src/held_screen.cpp`) screens every root on the CVODES interpolant at
`kHeldScreenPoints` (= 15) evenly spaced interior points, refines local minima
of `|g|` with `kHeldScreenGolden` (= 24) golden-section iterations (D14), and
bisects any interior crossing or parked root exit to `kHeldRootTolUlps` (= 100)
unit roundoffs of `|t| + |h|`, with `t` on the solver's clock, or, for a root on t, to
the first double of the run past it (D11). Roots that fall after the current output row are queued and delivered
after that row is recorded. The roots that read the time alone are looked for in
another way as well ("Conditions on the time", below).

A step is searched at 15 times, so what the search reads there is most of its
cost. It evaluates only the functions and observables its conditions read
(`NetworkModel::kept_read_plan`), and interpolates only the species those read,
each on its own polynomial over the step, which it takes from CVODES once
(#2477). A model with 40 rate laws and one condition on one species had all 40
evaluated at each time. A condition that reads the rate of a species (`rateOf`)
has only the reactions that change that species evaluated, with what their rates
read (`ReadPlan::rates`). The whole right-hand side is evaluated for it only where
that rate reads another species' `rateOf`, or where the model has a table function.
The partials of the surfaces, which the check for a state at rest takes for each
surface at every output row, are read the same way. A partial can overflow where its
surface does not: the slope of `1/(1 + exp(u))` is no number from u = 710 on. The speed
of that surface is then a difference along the flow (`Classifier::speed_of`, #2060).

**How many times.** A run that restarts at each crossing takes short steps after
it. One that goes on over its crossings ("No needless restart", below) lets its
steps grow, and so does one that watches a switch only the outputs read. So
`CvodesIntegrator` keeps when each root was last crossed and the two times between
its last three crossings (`count_a_crossing`), the start of the run counting as one.
The shorter of the two is when the next is expected. It is made longer in proportion
once the root has not been crossed for longer than the longer of the two. So a
window that is short beside the wait for the next one stays in mind over that wait.
A step is searched at `kHeldPointsPerCrossing` (8) times for each crossing expected
on it (`HeldStepScreen::expect`): `kHeldScreenPoints` at the least and
`kHeldMostScreenPoints` (1,000) at the most. A crossing that only brings the state
back over the same part of the surface, and within its tolerance of it all the
while, is the run's own error and is left out (`came_back`). Searched for as often
as those come, a state that rests on its threshold was followed through a thousand
of them.

**A known limit.** A window is found only where a look falls into it. Nothing is known
of a root before its first crossing, so the 15 looks of a long step can miss the first
windows of a condition that turns many times in one step. `sin(20*X) > 0.9` is one,
where a rate reads it by next to nothing and X grows at a rate that hardly changes. A window much
shorter than the ones just before it can be missed too. The run says nothing then
(contract D14 concedes a window narrower than the looks). The same condition written on
the time is searched as below. Where only the outputs read it, a plain run that has `HeldPlan.at_rows`
works it out from the state at each row (`HeldPlan.at_rows`), as the previous engine
does, and has it right.

At each start or located crossing (grouped within `kHeldRootTolUlps` per G7):

1. **Tarjan SCC surface classification (G9, D13, D16)**: rooted surfaces on
   their boundary are decomposed into directed strongly connected components
   (ordered dependencies first) by which flows read which branch slots. Each
   SCC evaluates `ġ = g_x·f + g_t` (using `dot_plus_scaled`, or a directional
   derivative along the flow when a switch reads `rateOf(S)`). A unique
   consistent leaving assignment is chosen; where both flows point into a
   surface the run slides along it (below);
   multiple valid leaving branches where the written condition holds on none
   refuse with `SimulationError` (`solver.branch_not_unique`, D16).
   A state that comes to an equality's value (`if(I == 4, 0, b*I)`) goes through where
   the flows on both sides take it one way (`way_through`), and stays where that would
   take an empty species below 0 (`if(X == 0, 0, -k)`). The species is then set to 0
   (`SettledRoots::emptied`): a rounding off it, `X == 0` would read false at the next
   event, and it would go on below 0. So is one that stops under `if(X > 0, k, 0)`. Of
   `X*Y == 0` it is the one that is as close to 0 as the crossing was found in time
   (`emptied_on`); the other goes on, unless its own law stops it. The surfaces that come
   after it are read with that species at 0, and `RootSettler::put_at_0` reads all of them
   again. What a rate rule moves can be below 0, so it goes through there as well
   (`HeldHost::stays_at_0`).
2. **One-sided surface limit (D8)**: when a branch leaves a surface where its
   exact value has a removable singularity (`atan(1/X)` at `X = 0` leaving into
   `X < 0`), `flows_on_side` evaluates the one-sided limit by stepping a few
   ulps along the leaving flow and attaches it via `HeldRestartLimit` for the
   restart evaluation at `(t*, x*)`.
3. **Rest refusal (#1548)**: a state that comes to rest within `kHeldRestBand`
   (= 4) tolerance bands of a jumping surface is refused, since rounding could put
   it on either side. Two flows settle its side, and such a run is answered:
   - the far side pushes the state back onto the surface, so a state that rounding
     puts across comes back. A far side that carries it further away settles
     nothing (#1451);
   - its own side still carries the state towards the surface, by more than one
     tolerance over the rest of the run. That is a slow crossing, not a rest
     (#1991). This counts only where the surface does not depend on time: one that
     moves may be on its way back. A threshold that is itself a species counts as
     standing still, so one that swings by less than the tolerance can still mislead
     this. The step's error control sees such a threshold move, which makes that
     rare: 2 of 2,853 random models.

   A crossing can also be located where the state's own side carries it away from
   the surface. Rounding put the state there, so it is judged as a rest.

   At a crossing of a surface that depends on time, or that reads `rateOf` and so
   may, the speed there says nothing (#1451): a threshold that swings by less than
   the tolerance goes past the state fast, and comes back.
   `settles_on_a_moving_surface` follows the state and the surface instead, on the
   branches held, until the state is outside the band (`way_out`). The state goes
   on at its present speed, for as long as its flow there still points the same
   way.
   - It comes out on the far side: the model crosses, and the run goes on.
   - It comes back out on its own side: the surface only touched it. The run goes
     on, unless the far side carries the state further across. Then the touch
     decides the rest of the run, and the solver's error decides the touch.
   - It does not come out in the time left, counted from the output row before: a
     rest, unless the far side pushes the state back.

   Only the surface that is crossed is judged so. At the crossing of another, a
   state that has just gone over this one would be doubted again.

   A touch that the solver steps over is not seen, and not refused. How deep it
   goes is known only to the run's error (contract D14).
4. **No needless restart**: when a grazing touch or 1-ulp bounce changes no
   branch slot, the integrator does not restart CVODES and steps smoothly past
   the touch. Nor does it where the crossing changes the flows by next to nothing
   (contract D19): `flows_ahead` reads them at the crossing, a ten-millionth of the way
   along what is left of the step, at its middle and at its end, before the branches
   change, and `goes_on_over` reads them again after and compares. (Without the first two
   readings, a burst that begins at the crossing and is over by the middle was lost whole,
   #2060. The second is for a burst inside a `max(0, ...)`, which is 0 at the crossing
   itself.) The run goes on where the difference over the length of the
   step is within `kHeldNoRestart` (1e-10) of every species' tolerance. The bar is that
   low because CVODES keeps the bend in its history, and enlarges it where its steps
   grow in the few steps after. It restarts anyway where an event fired, where there
   is a scheduled stop, a slide or a one-sided limit, in a run with columns, and where
   one root was crossed more than `kHeldCrossingsPassed` (5) times on the last step.
   CVODES, which stopped at such a root, cannot go on from it where another function
   is zero beside it, so it is taken to the end of its step first, with the functions
   given to it as they are there (`pass_the_root`).
   The exception to a touch is a step that then goes on across the surface with
   no later crossing back (`goes_on_across`): the flow at the crossing leads
   back, so the step went over by its own error. It is dropped and taken again
   from the crossing. Kept, it left the run on the wrong side, where the screen
   looks for no crossing, for the rest of the run.
   A new step that starts just across a surface and only goes further across is
   judged again at the first point of the screen that shows it.
5. **Forward-sensitivity columns (#2055 Part 2)**:
   - **Exact `∂g/∂p` without SymPy**: for each requested sensitivity parameter,
     `_held_roots` (`RootTables.root_partial`) symbolically differentiates the root residual
     through held functions, attached derived parameters (respecting
     `param_is_expression` pinning), and single-species `amount_valued`
     compartment volumes; ops outside the symbolic table (`rateOf(S)`,
     `tgamma`, etc.) mark `grad_complete` / `gp_complete = false` and fall back
     to central finite differences at the crossing.
   - **Unified G7 batch saltation jump**: `CvodesIntegrator::step_to_rooted`
     interpolates both state (`CVodeGetDky`) and columns (`CVodeGetSensDky`) at
     every root and applies scheduled stops, rooted crossings, and cascaded
     flips (including second-order parked exits such as `parked_zero_window`
     and `mod_state` inner switches) in one batch with `τ = −(g_p + g_x·s⁻)/ġ⁻`.
     Continuous bends keep `s⁺ = s⁻`; grazing and cubic-touch jumps refuse only
     moving columns (`sens.refused_for_parameters`), unless the flows of the two
     sides turn out to be the same there (`ColumnsBatch::flows_meet_on`, G5); starts on a jumping
     surface (G9/D13) refuse off-surface and kind-border columns.
   - **Coupled SCC ties & D15 near-ties**: two coupled surfaces in one SCC
     whose `τ` values differ in column `j` refuse column `j` (`at_a_tie`); a
     state crossing within `kHeldOrderBand·σ_t` (= `50 · tol_g / |ġ⁻|`) of a
     scheduled stop or another state crossing runs a 4-corner commutativity and
     surface-coupling check so commuting ties (`state_time_sum`) return values
     while order-dependent ties (`state_time_and`) refuse only the columns
     whose order is undecided. **Known limit** (#2059): σ_t is the crossing
     time's uncertainty from one step's tolerance, and the error a run has
     gathered can be several hundred of them at a loose tolerance. Two
     crossings less than about 2e-5 apart, at `rtol` of 5e-7 and looser, can
     then come in the wrong order outside the band, with the columns of that
     order and no refusal. A tighter tolerance gives the right ones. The previous
     engine confirms the order there with a second run at `rtol/100`.

## An event at its threshold

An event fires with the state on its threshold, or beside it by a rounding error,
on either side. A state that crosses slowly stays there for many steps, and a run
that ends at the crossing leaves it there for the next one. Read off that state,
the trigger would turn back and forth and the event would fire each time.

So each comparison of the trigger keeps the side that the flow takes the state to
(`CrossingSides`, `src/held_crossing_sides.hpp`), and the rest of the trigger is
read as ever:

- it keeps the side while the state is off the threshold by no more than rounding
  can put it there: `kHeldRootTolUlps` doubles of the comparison's terms;
- the solver's error is larger than that. A state that crosses more slowly than the
  tolerance can come back over the threshold by that error, against the flow. The
  side is remembered for `kHeldRestBand` tolerances, and such a crossing back is
  none. One along the flow is read at once, however soon it comes;
- it lets go of the side where an event moves the state or the threshold, or writes
  something that turns the flow round.

The sides kept at the end of a run go with the model's event state into a run that
goes on from it (`event_carry()`), each with its comparison's residual there. That
run puts the comparison on the side the flow takes the state to at its start, since
a parameter set between the two can turn the flow round. A state or a threshold set
between them gives another residual, and the trigger is then read as it stands:
setting X to 1 makes `X >= 1` true, whatever X does next.

A comparison whose derivatives the plan does not know, such as one of `rateOf(X)`,
keeps no side: once the run has gone on from its crossing it is read as it stands.

**An equality of the time (#2060).** `at (time == 2)` holds at one double, and the schedule
gives the time at which its two sides meet by their formulas. Each side is worked out with
its own roundings, so the double the trigger holds at can be a few away: it is looked for
among the 8 on either side (`_double_beside`), and the stop is put on it. Where there is none,
as for `time - 1 == 1.3`, and the equality is the whole trigger, the stop is marked
(`HeldEventStop::never_holds`), and the run is refused when it comes there. It is not refused
before, since another event may move the instant first. An equality with no formula
(`sqrt(time) == 2`) is refused when the engine is made: the root finder finds crossings, and
at an equality the trigger does not cross.

## A pole inside a branch (#2060)

A run that steps across a zero of a rate law's denominator is refused
(`solver.pole_crossed`, #1339). Python lists the quotients to watch
(`bngsim._pole_guards`), each under the conditions of the `if`s it is in, and reads the held
copy's texts, where a condition is a branch slot's name. `HeldModel` says what each slot
stands for (`_stands_for`), so a slot that holds 1 or 0 is a condition there, and a refusal
names the model's own condition in its place. Every flip of a slot that a rate reads starts
the solver again, and the watch reads the parameters again with it. A denominator that has an
`if` or a `max` in it does not jump between two crossings, so it is watched too.

## A condition that changes sign at a pole (#2540)

`tan(Y) > 0` and `1/(Y - 7) > thr` change sign where what they compare goes through
infinity, and `atan(1/Y) > 0` where it jumps. There is no zero to stand on, and the
residual's gradient does not say which way the state goes: `tan` rises on both
sides of the pole it falls across. So the screen reads the residual twice more on the
way to each crossing it finds (`HeldStepScreen::mark_leaps`). At a zero it gets smaller
on the way. At a pole or a jump it does not, and the crossing is a *leap*: its slots
take the side the residual is read on just past it, and are not classified from the
flows (G9). Where the flow there leads back, the run crosses again, and
the guard against crossings that never end refuses it. A run with sensitivity
columns is refused at a leap that a rate law reads. So is any run whose state only
settles at the pole, as Y at `m` in `1/(Y - m) < 0`: rounding takes it over, and the
flow, which is what is asked, does not (`RestOnSurface::rests_at_a_leap`).
Within rounding of the pole the way there is all noise, and the residual is read with
the state moved off the surface instead (`HeldStepScreen::leaps_beside`).
Where another crossing, or an event, came just before, there is no way there to read. The
crossing is then read off the surface too, but only if the residual's slope along the flow
goes against its change of sign: two ordinary thresholds may be as close together.

A residual that is infinite reads as 1e150 with the same sign, so a step or a row that
ends on the pole itself does not stop the search.

## Conditions on the time (#2057)

A condition such as `sin(time()^2) > 0` reads no state, and the planner cannot
list its crossings, so the run meets them as roots (contract D11 (a)). Nothing
bounds a step by how fast such a condition turns: where the rates are constant the
steps grow long, and 15 looks inside one that holds many crossings can miss the
first.

`HeldClock` (`src/held_clock.hpp`) therefore searches each such function ahead of
the run, on its own, since nothing about the state moves it. It reads the function
at places no farther apart than the run's length over `kHeldClockRunCells`,
scattered so that no ripple keeps in step with them. From the readings about each
part it takes how much the function bends there. Where that is enough to take the
function to zero and back between two places, with `kHeldClockMargin` to spare,
the part is read at `kHeldClockParts` places more, and so on
(`src/held_clock_search.hpp`). What it finds, or that there is nothing to find,
stands until the run gets there. It stands across restarts too, and is thrown away
only where a parameter the function reads has changed, or the bounds of its cell.

A pulse narrower than about two of the first cells can still be missed: one
shorter than a 2,000th of the run, that stands on a function which gives no hint
of it.

A counter clock is a species, and its value at a time ahead is not known here. So a
trigger that reads one, such as `sqrt(T) >= 3`, is a root on the state (#2489): it is
looked for within each step, as the root of any state is (contract D14).

## Slides (#2057)

Where the flows on the two sides of a switch's surface both point into it, the
state has nowhere to go but along the surface (contract G8). A plain run follows
it there by Filippov's rule: the state moves on the blend of the two flows that
keeps it on the surface,

```
f_s = (1 - w)·f⁻ + w·f⁺,    w = ġ⁻ / (ġ⁻ - ġ⁺)
```

A rate, or a function, that reads the switch gets the same blend of its two
values. In `J0: -> X; piecewise(2, X < 1, -1)` X stops at 1, and a rate that reads
`X < 1` is on a third of the time.

`HeldSlides` (`src/held_slides.hpp`) keeps the slides a run is on, one or several:

- **The flow** is read on each side of each surface, with the other slides'
  switches as they are, and blended. The weights are those with which no residual
  leaves its surface. For several surfaces that is a small linear system.
- **CVODES** is given the Jacobian of the blend. The weights move with the state,
  which adds a term of one rank for each surface, and the linear solve takes it in
  beside the solver's own matrix (Woodbury's formula), so a sparse matrix stays as
  sparse as it was.
- **A curved surface** is left a little by each step's own error. Where that is
  more than `kHeldSlideBand` of the tolerance, the state is put back along the
  jump of the flow, so no total that both flows conserve moves.
- **The end** of a slide is a root of its own: where one side's flow stops
  pointing into the surface. The state leaves on that side. An event, or another
  switch, can end one too, and the classification at that instant decides.

**Events.** While the run slides, the state is on the surface but for the last
digits, and those must not decide an event. So a comparison of an event's trigger
that has the slide's surface is read as on it: `X >= 1` holds and `X > 1` does not
(`SlidTriggers`, `src/held_slid_triggers.hpp`). The rest of the trigger is read as
ever, so `X >= 1 && time > 5` turns true at 5. A comparison with another surface
counts too, as long as the state is on that one as well: `T > 20`, where T is held
at a set point that stands at 20, until an event moves the set point.

A slide ends where one side's flow turns along the surface, so the state leaves it
slowly. The comparison is therefore read as on the side the state leaves for until
the state is off the surface by more than its tolerance, or crosses to the other
side. A step whose error takes the state back over the surface, against the flow,
is no such crossing. Where a schedule ends the slide by making the two flows the
same, the state is put on that side along the flow, as there is no jump to put it
back along. What is read so goes with the model's event state into a run that goes
on from this one (`event_carry()`), so a run cut in two fires as the whole does.

Two conditions with one surface, such as `X > 1` and `2*X < 2`, are one slide, and
each takes its own side of it. Two slides on two surfaces are followed together,
where each rate is a sum of terms that read one of the switches each.

Slides whose switches move each other's species are found together, up to eight at
one instant. If all of them hold the state at once, no other choice of sides can
(their matrix is a P-matrix), so that is tried first. Any number of slides that
keep to themselves can go on beside them.

A rate that reads them together, as `if(X1 < 1 && X2 < 1, k, 0)` does, has no
single value: the slides fix how much of the time each condition holds, and not
how much of it both do. Such a run is refused as `solver.slide_not_unique`, which
names the switches and what reads them, once both slides are on (contract D5). So
is one where only a function of the model reads them together, since a row would
have to report it. The rule that will take them is #2063.

## Crossings that never end (#2057)

A run goes from crossing to crossing, so it needs their number to be finite. Two
kinds of model break that (contract G10, D6). The crossings of
`sin(1/(5 - time())) > 0` pile up at t = 5. And a state can swing across a
threshold in ever shorter swings, as a mass does that a constant force pushes back
and dry friction slows. No run gets past
such an instant by taking the crossings one by one.

`CrossingGuard` (`src/held_guard.hpp`) counts each switch's crossings, and refuses
the run as `solver.chattering`, naming the switch, the time and the count:

- after `kHeldChatterCrossings` of them in a row, each too close to the one before.
  Two are too close where they are less than `kHeldChatterSpan` of the run apart.
  Two on the state are too close as well where the state went no further from the
  surface between them than its tolerance: which side it is on is then set by the
  run's error;
- where the run is about to be refused for a state that comes to rest on a surface,
  or for a column that two crossings tie over, and the last `kHeldClosingGaps` gaps
  between one switch's crossings were each at most `kHeldClosingRatio` of the one
  before. The refusal then gives the cause, and not what it led to.

Crossings that are spread out never count, however many there are.

Contract D6 (a) has a crossing that comes again at once taken for a slide that was
misread, before the run is refused. Nothing special is needed for it: each crossing
is classified afresh, on the flows at its own state, so a slide that was misread at
one is entered at the next.

## The steady state (#2058)

`steady_state()` is the solver it is on the previous engine (`src/steady_state.cpp`): the
same march towards rest, the same ladder of Newton attempts, the same criteria and
the same tests of what they find. On the held engine it asks another object two
things, through the interfaces in `src/steady_march.hpp`: to take the next step of
the march, and which branches the right-hand side is to be read on. A model with no
switch, and no pulse on a clock, has neither, and is solved as on the previous engine, to the bit.

**By integration.** The march is a held run with no rows and no columns
(`HeldMarch`), taken through the same loop one step at a time. A crossing on the way
to rest is a crossing, a state that slides along a surface is followed along it to
its rest there, and what a run is refused for refuses the solve by the same name.
Three things are particular to a march:

- It ends where the state comes to rest, long before the time its plan goes to, which
  is twice `max_time`. So its plan may hold no more than 100,000 crossings of one switch
  (`_held_plan.OF_A_MARCH`), which are worked out in under a second: a tenth of what a
  run's may. A switch on the time that only an output reads is not in it, since such an
  output has no value at a steady state, and is `NaN` there.
- A state is not at rest while a clock has yet to turn a switch. `A` is still where
  it began, with no rate, until `if(clock > 7, 1, 0)` starts to make it. So a state
  that meets the criterion on the branches the march is on is asked again on each set
  of branches the plan has still to put it on, with the switches on the state left
  on the side they have there. Beyond `kMostAhead` (1,000) different sets, the solve
  comes back unconverged instead. A turn past the plan's end is not waited for.
- The solver ends a march whose residual has not improved for a long time, or that it
  has restarted several times. A clock's switch sets the rates anew, so both counts
  start again at it, at the first 1,000 of them.

**By Newton's method.** KINSOL solves on one set of branches, the one its start is
on. Its root is a steady state only if the sign of each surface there gives the
branch it was solved on (contract G12). Where one does not, it is solved again from
the root, on the branches the signs give, until they agree or a set of branches comes
round again (`ss_newton_from`). The second is the case of a slide, whose surface has
the root of each side on the other side. The ladder then goes on to the march, as it
does after any attempt that fails; and where the march comes to rest on the slide, the
solve is refused with `solver.branches_not_settled`, naming the switch. A root on a
surface to within the root finder's tolerance agrees with either side.

**What it returns.** The outputs are read with every switch as its condition gives it
at the rest, as a run's row reads them, and along a slide they are the blend the slide
holds. An output that reads the time has no value at a steady state, and is NaN, as on
the previous engine. The derivatives (`sensitivity_params`) are those of the branches the
state rests on. Where it rests on a surface, a parameter that moves it along the
surface has that derivative too. One that takes it off the surface has a derivative
only where both sides give the same, and is refused with
`sens.refused_for_parameters` where they do not (contract G5, G9). On a slide, they
are refused with `sens.refused_during_run` (D4).

**Whether it is stable (#2060).** `root_stability` is read off the Jacobian, which on a
surface is one side's. An empty pool under `if(S > 0, 2*S/(1 + S), 0) - S` is at rest on
the branch on which `S` does not grow, and any `S` at all grows. So where a root is on
the surface of a switch that the right-hand side reads, the Jacobian of each side a
state can be on is read (`ss_certify_on_surfaces`), and the root is unstable where
either is, with that side's eigenvalues. A species at 0 can only be above it, and what a
rate rule moves can be on either side of 0. A side whose rates are not 0 at the root
does one of three things. It takes the state away, and the root is unstable. It brings
the state back, and then says nothing. Or it takes the state along the surface, as
`B' = if(S > 0, 1, 0) - B` does for as long as any S is left, and there is no verdict.
Where a state can be on either side of two or three surfaces, there is a verdict only if
all their corners agree, and of more surfaces none is asked for.

## A state at rest on a surface

A state can come to rest on the surface of a switch with no slide: `if(r > 0, r, 0)`
at `r = 0`, where both sides give the same rate. The last digits of the state then go
from one side of the surface to the other for as long as the run lasts, and each time
is no crossing. So a change of sign is not taken for one where the residual has been
within `kHeldOnToRounding` of zero, a few roundings of the terms it is the difference
of, over the whole step (`HeldStepScreen::stood_on`). This holds for plain runs as for
a march.

Whether both sides give the same rate is read with the state moved onto the surface
(`RestOnSurface::largest_jump`). It is moved until the residual stops shrinking: a
gradient taken by differences leaves a thousandth of the way after one step, and there a
large `v` still makes `v*(p - 1/2)` look like a jump. A state that settles beside the
surface keeps the branch of its own side, and so do its columns (#2059).

Where the state stands on the surface of a **bend**, a switch whose two sides give the
same rate there, the side is of no matter to the flow, but the slopes differ, and the
columns take theirs from the side it is given. As written, `if(a > b, a - b, 0)` and
`if(a < b, b - a, 0)` are both off at `a = b`, and `max(a - b, 0)` and `max(b - a, 0)`
are both on, though the state is never on such a pair of sides on either side of the
surface. So all the bends of one surface are put on one side: that of its jumps, which
are on the side their conditions give (G9), or else the side they are written on where
that is one, or else above (`put_bends_together`). It is the same where the
surface is written in two ways, as `k*(a - b)` and `k*(b - a)`
(`put_bends_of_one_surface_together`), and in a march to a steady state
(`stand_beside`). A fixed species, which is planned as a clock that stands still, can
stand on such a threshold for a whole run: there the plan puts the bends on one side
(`Planner._put_bends_together`). And as a bend changes no flow, it is grouped with no other surface:
however many the state stands on at once, they are not solved together. An event reads
each switch as its condition gives it, so there it reads both of such a pair as on, or
both as off. What it writes is right, and its derivative is taken on the side the run
is on (`Host::hold_bends`) (#2059).

Where the state settles exactly on the threshold of a rate that is 0 on one side, as in
`max(X - th, 0)`, a column that moves X or `th` but not both has no single value: an
increase changes the result and a decrease does not, or the other way round. The engine
does not refuse such a column, and does not warn. It returns a value between the two,
set by the moment at which the solver's error first takes X across, so that it changes
with the starting values and the tolerance. It is near the one for the side on which the
rate is switched on. With `X' = 2 - X` rising to `th = 2` and `Y' = max(X - th, 0) - Y/2`,
dY/dth at t = 40 is 0 upwards and -2 downwards. From X(0) = 1 the engine returns -2.00 at
rtol 1e-6 and -1.99 at 1e-12, and from X(0) = 0 between -2.00 and -1.87. The previous engine
returns 0. Where the threshold is written as the resting state (`X - a/b`), a column moves
both together and has one value, and that is the one returned (#2059).

### An event that reads such a surface

Where a rate jumps on the surface that the state rests on, the run is refused
(`RestOnSurface`). An event can read a switch that no rate does: in a function that is
otherwise only an output, or in its own text, as `at (time > 30): W = W + 100*seen` does
with `seen := piecewise(1, A < 2, 0)` and `A' = 2 - A`. Which side of 2 the run has A on
is rounding, and so was W. `RestingReads` (`src/held_resting_reads.cpp`) refuses it by
name (G9).

The plan lists the surfaces of the jumps that events read, and which events read each
(`HeldPlan::event_reads`). Where an event is about to act, it is read twice more, with the
state a few roundings to each side of the surface and each switch as its condition has it
there. The run is refused where the two differ: in whether the trigger turns, in what is
assigned or in the delay by more than the tolerance, in which event goes first, or in
whether a trigger still holds as its delay ends. An event that reads several such surfaces
is read with their sides combined, for with A and B both below 2, one side of one of them
changes nothing in `A < 2 || B < 2`. An event that would change nothing is let be, such as
the clamp `at (V < 0): V = 0` on a V that has died out, and so is one that only sets a flag
that no rate heeds where the state rests (`find_flags`, which [the columns](#the-columns)
ask too).

The state is at rest on a surface where

- it is within the band of G9's test of rest, 4√N tolerances, and has come there from off it
  (`Surface::arrived`). Where the start or an event put it onto the surface, the model has it
  there, and a V that starts at 0 and only grows is above 0 however small it is;
- no slide holds it there;
- its flow does not take it past the surface (`at_rest`). That is read again with the state a
  band further on, where it has to go the same way still, and one that goes back to the side it
  came from was never past the surface but by rounding. Of a state that stands still, a flow
  that dies away towards the surface has left it at rest, and one that stops there, as
  `A' = if(A < cap, 1, 0)` does, has taken it onto its cap. In `A' = 1e10*(B - A)` A is where
  B has it and its own flow is mostly the solver's error, so there it is the flow about a step
  later that counts (`is_carried_over`).

A trigger can turn on one side alone where the run does not stop: in `at (B > 50 && A < 2)`,
with A above 2 in the run, the trigger is false however B moves, and there is no root to find.
So the triggers are also looked at at the end of each step of CVODES that the run goes on from,
and at each row (`RestingReads::look`). What they read there is compared with what they read
when last asked, on the same side, with the slots the run had then (`slots_last_`): at a
crossing it has them on the far side by the time the events hear of it.

A model can have a clamp on every species, `at (V < 0): V = 0`, and most of them die out, so
the sides are not read at each step. While the state rests on a surface, what a trigger is on a
side of it changes only with the trigger's other comparisons, its *gates*
(`HeldEventRead::gates`, which `_gates` in `_held_roots.py` finds). The sides are read as the
state comes near, and again only where the residual of a gate has changed sign. Where the plan
cannot tell the gates, they are read each time (`is_read_again`). And where a residual is a sum
of species with constant factors, how near the state is can be told without the model
(`measure`).

A trigger that the run has fall where one side of the surface would not have it is noted
(`fell_`), and if it rises again as the state leaves, the run is refused there. A run that goes
on from the last one of its `Simulator` takes over what that one knew.

Between two instants, what the model holds is not all of one state: the root functions bring only
what they read themselves up to date. So these reads put the model back as they found it
(`AsFound`), and a run that is not refused is the same to the bit as one that never asked.

Some runs still take the side that rounding left, with nothing said:

- what feeds the state has died out, as in `A' = B`, `B' = -B`, where an event sets A back to 0
  late in the run. A's flow is then the solver's error in B, which has a sign of its own;
- an event sets the state onto the threshold, and from there it follows another that is at rest;
- a push far smaller than the tolerance takes the state off the surface, and rounding says
  which way it went;
- the comparison has a `floor`, `ceil` or `round` in it, or its partials are not known.

And some are refused that have one answer: `at (time > 50 && X > 0)` with an X that has died
out is above 0 for ever in the model, and in the run is as often below.

## A state at rest on the corner of `hypot`

`hypot(u, v)` has a corner where u and v are both 0, and no switch there: the engine has
no branch to hold and no root to find. Moved by ε along a direction that moves u or v, it is
|ε| times a length, so the slope for an increase is the opposite of that for a decrease.
The partials bngsim writes for it read 0 there (`_guarded_hypot`), so that a run can start
on the corner and leave. That is of no matter to a run that is on it for an instant. In one
that stays, a column that moves u or v was 0 for the whole rest, with no warning: at
X = Y = 0, where P is made at the rate `hypot(X, Y)`, dP/dks came back 0, and 4 and -4
are its two sides (#2538).

Such a column is refused by name (G9, D12), and the others are returned
(`src/held_hypot_corner.cpp`). The state is asked at each row, and at each instant before anything
there changes it (`Loop::refuse_columns_off_corners`). That is enough, for between two of them
nothing takes a state that rests off the corner. It is on the corner where the partials read
0, and that is also where u and v are too small for their squares: a species that runs out gets
to 1e-170 in a long run. A column is refused where all of these hold:

- the flow moves neither u nor v, so that the state is not just passing;
- the column moves one of them, by more than its own error (`kColumnStill`): in
  `hypot(X - ks/kd, Y)` with X at rest, ks moves both terms of u alike;
- the rates' slopes on the two sides differ, from each other or from what the partials give,
  by what adds up to more than the column's tolerance over the run. They do not differ in
  `hypot(X, Y)^2`, nor where the call is multiplied by 0. All the calls that the column moves
  take a side at once, and one that reads another, as in `hypot(hypot(X, Y), Z)`, is seen to
  move once the other has its side (`HypotCorners::moved`).

The calls are found with dual numbers, which give u, v and their slopes at each one
(`DualHypots`). For a model that has none the run cannot tell, and a run with sensitivities is
refused where a function calls hypot.

A state that settles a rounding beside the corner is on one side of it, and keeps its side's
columns, which are right. A steady state is asked the same (`ss_refuse_off_a_corner`), and is on
the corner where u and v are 0 to rounding, as it is on a switch's surface. The rates of species
that `mask=` leaves out are not compared. A steady state's columns come from a linear solve, which
can leave 1e-17 where a parameter does not move X, as where X is made at A - B and the parameter
moves both alike. No size tells that from a true slope in X's units, so the steady state is
refused, though 0 is right. The previous engine does not ask in a run, and still returns 0.

## The integrator interface

The loop reaches the solver through `bngsim::Integrator` (`src/integrator.hpp`)
and nothing else, so that CVODES and IDAS can both sit under it.
`CvodesIntegrator`, in `src/held_integrator.cpp`, puts CVODES there, in a plain run
and in one with sensitivity columns.

| call | what it does |
|---|---|
| `size()` | the number of state variables |
| `columns()` | the number of forward-sensitivity columns, 0 in a plain run |
| `time()`, `state()` | where the integrator stands: the last time `advance` reached or `restart` put it at, and the state there |
| `sensitivities()` | the columns there, column-major, as the crossing record holds them; null in a plain run |
| `advance(tout, stop)` | steps toward `tout`, never past `stop`, and returns either at `min(tout, stop)` or at an earlier located root (`AdvanceOutcome::Root`, #2055); an integrator told to take one step at a time, as a march to a steady state has it, returns after each (`AdvanceOutcome::Step`, #2058). One told what may end the run (`watch`) returns where that starts to hold (`AdvanceOutcome::Stopped`, #2489) |
| `restart(t, x, s)` | restarts at (t, x) with the columns `s`, dropping the history, so the next step is a first step (G4); CVODES does this with `CVodeReInit` at 0 on its own clock (#1836), and `CVodeSensReInit` for the columns |
| `flows_ahead(f)` | the right-hand side on what is left of the step it is inside of, on the branches held now; false where there is none, or where it has to restart anyway (D19) |
| `goes_on_over(before)` | asked at the same time with the branches changed and `before` from `flows_ahead`: whether the integrator goes on past the crossing with its history, and no restart (D19) |
| `too_close(t)` | whether `t` is within the solver's roundoff of where it last restarted, with no step since, and the model does not move by its tolerance before it, or it cannot be stepped there (D2 (a)); CVODES' band is `near_output`, the one the previous engine's warm run reads (#1501) |
| `flows(t, x, f, s, fs)` | the right-hand side on the branches the model holds now, and the columns' into `fs` where the integrator can evaluate it outside a step (it says whether it did) |
| `flows_with_scale(t, x, f, f_scale, f_terms)` | evaluates the right-hand side together with per-species additive flow term scales and counts for `dot_plus_scaled` (G9, #2055) |
| `parameters_changed()` | a branch slot was set: the integrator reads the parameters again |
| `set_restart_limit(t, x, f)` | attaches a one-sided surface limit `f` for the restart RHS evaluation at `(t, x)` when leaving a removable singularity such as `atan(1/X)` at `X = 0` (#2055) |
| `frame_owns(column, rate)` | whether the integrator carries the column, as it stands, in a frame of its own whose edge moves at `rate`; the loop jumps it at such a bend (above). One with no frames carries none |

The tolerances, step limits, linear solver and Jacobian are the integrator's
own, the columns' included. They are given when it is built and fixed for the
run; the loop sets none of them. The integrator keeps its counts across restarts, and whoever built it
records them in the result.

A column's frame (above) is the integrator's own, and the loop sees only
whether one carries a column across a bend (`frame_owns`):
`advance` takes each frame's stop on its way and never steps past one,
`restart` leaves every frame and enters those the crossing there starts, and
the columns it is given and returns are S, never V. `flows` gives a column in
a frame its comoving right-hand side.

What later parts add to the interface:

- **Events** (#2056). An event's assignment is an instant whose flips are the
  state's own values. It restarts as a flip does, and may move the schedule
  (`event_moves`).
- **IDAS** (#2032, #2033). An integrator over the residual form, with its
  algebraic variables made consistent at each `restart`.
- **Delays** (#525, #505). A record of past states that the integrator fills at
  each step and keeps across `restart`, and that the right-hand side reads at
  `t − τ_d` (the contract's "Beyond phase 3").

## The simulator

`Simulator(model)` with an ODE method returns a `HeldSimulator`. Its `model` is
the model given, not the held copy. Before each run, what was set on the model
given since the last run is carried into the held copy: its parameters, its
state, its clock, the baseline `save_concentrations()` saved, and the flags and
dx/dθ seeds that go with them (`NetworkModel.copy_run_state_from`). After the
run, raised or returned, the run's end is left on the model given the same way,
so a second run continues the first as it does on the previous engine, and a reset
returns where that engine's would.

The data of the model's tables is written into the laws of the held copy, which has no
table of its own. So where `Model.add_table_function` has given a table new data since
the held copy was made, the next call makes the copy and its code again
(`_held_engine.up_to_date`), and a result's record hashes the tables of the model given
(#2489).

A held run's record names its engine (`record["run"]["switches"]`), so
`Result.rerun()` and `Result.check()` make it again on the held engine.

A value set on a derived parameter overrides it (#188), on the held copy as on
the model given, so it stays put when what it was derived from moves. Writing
the expression's value back derives it again. A derived parameter can read a
branch slot, where its expression holds a switch on parameters alone (`kd =
if(on > 0.5, 3*k, k)`, or BioNetGen's `if(1 > 0, 3*k, k)` for a local
function). A write pins or derives by the expression's value at the time, so
the slots are set to the sides the model given takes and what still differs is
written again, until the held copy and the model its probes read hold the
model given's values and overrides: a slot left on the other side would pin the
parameter at the value carried over it, and drop its column's chain rule.
Only what differs is written: the three models hold one list of parameters in
one order, so each is read whole and compared by position. A derived parameter
that differs only until what it reads is written, and is then derived again to
the model given's value, is not written. The
initial-value seeds are read on the model given once it stands where the held
copy does, since `start="initial"` resets the copy.

## The simulator's other calls (#2489)

Between runs the Simulator reads and writes the model given, not the held copy.
So `set_state`, `get_state`, `set_time`, `save_concentrations`,
`restore_concentrations`, `snapshot`, `restore`, `intervene` and `auto_atol` are
the calls of the previous engine, unchanged, and so are the calls that make runs one
after another: `run_until`, `parameter_scan` and `bifurcate`. Only while a run or
a steady-state solve is made does the Simulator read the copy
(`_held_engine.on_the_copy`): the model given is carried into the copy first, and
the Simulator goes back to the model given afterwards, whether or not the run
raised. A write on the copy between runs would be lost at the next carry, with no
error.

A run that goes on from another takes over the side the last one left each switch
on a counter clock on (`_leg_ends`): the clock can stand a rounding short of a
crossing that run has already taken. `snapshot` keeps those sides with the state,
and a scan puts them back before each of its points, so a point that starts where
an event has just fired does not fire it again. The engine keeps the sides of the
last 64 runs, as many as the model keeps its events' carried state for, which
`set_time` can go back to.

The rows of `run_batch`, the chunks of `compute_all_sensitivities` and the entries
of `steady_state_batch` (and so of `steady_states`) can run on several threads at
once, and a held copy can be in one run at a time. So each thread takes a
Simulator of its own (`HeldSimulator._row_runner`), with a held copy of its own
(`HeldEngine.another`). What was read off the model's texts is shared: the switch
table, the crossing schedule and the compiled code read no parameter value. Making
one costs two clones of the model, not a schedule. A thread uses one for row after
row, and they are kept after the call for the next call, so a fit that makes many
small batches makes none after the first. A row does not turn on the rows its
thread ran before it: each starts with the sparse solver's pivots chosen afresh
(`CvodeSimulator.forget_pivot_order`), where a second `run()` of one Simulator, on
either engine, goes on from the first's. So a row gives the numbers that the first
`run()` of a Simulator of its own gives, but for the last digits where a clone
rounds a concentration in a compartment once more, as a row on the previous engine does.

`run_replicates` is for the stochastic methods, and says so as on the previous engine.

A fit clones one prepared model for every simulation, and makes a Simulator of each
clone. So a new Simulator leaves an engine of its own kind on the model given
(`Model._held_kept`, `HeldEngine.keep`): the held copy as made, with its Jacobian and
its compiled code, and all that was read off the model's texts. `Model.clone` hands it
on, and the next Simulator of either model takes a copy of it (`HeldEngine.of`), at the
cost of two clones, or of one for a model with no switch, event or table. No run uses
the one kept. It is not used for a model whose tables were given new data since, which
the held copy has written into its laws, and it is replaced when a later Simulator has
made something it lacks, such as the code of the sensitivities. As on the previous engine, a
clone also has the first model's answer to whether the analytical Jacobian can be used.
It was asked at the state that model stood at, so a model loaded afresh at another state
can take the other Jacobian, and differ within the tolerances.

## Where a run ends early (#2489)

A stop condition, and `run(steady_state=True)`, can end a run before its last row.
The loop asks `held::Ends` (`src/held_engine.hpp`) at each row, once the row is
recorded, and at each instant between two rows, once everything there is applied.
`HeldEnds` (`src/held_ends.cpp`) answers it.

- **A stop condition** (contract D18) is asked at both. One that is a comparison
  or a number is also looked for along the solver's steps: `CvodesIntegrator`
  asks it at the middle and the end of each step (`stops_by`), and where it holds
  at one of them, halves the time between that and the last place it did not hold
  until no double is left. A place within the root finder's tolerance of the
  instant ahead is left to that instant. `advance` then returns
  `AdvanceOutcome::Stopped` where the condition first holds, and the loop records
  the run's last row there. A condition of any other form, two comparisons joined
  by `and` for one, has no such place to find and is asked at the rows and the
  instants alone.
- **The steady state** is asked at each row after the first, by the test and the
  tolerances of the previous engine: the size of the right-hand side, and with columns
  the size of each column's rate too (#1516). A model that a clock or an event can
  still move is never asked, as on the previous engine. The held copy reads a clock
  through its slots and does not say so, so `HeldEngine.run_core` asks the model
  given.

Asking changes no step. A run with no condition to look for goes from row to row
in one call of CVODES (`CV_NORMAL`). With one it takes the steps one at a time
(`step_to_watched`), given the same targets, which are then the same steps to the
bit. The rows before the stop are the rows of the same run without the condition.

A condition can start to hold on the threshold of one of the model's own switches
(`X <= 0.5` beside a rate law that reads `X > 0.5`). The switch is an instant, so it
goes first, and the last row has its jump in the columns. A run that then goes on with
`carry_sensitivities=True` can start with `X` at 0.5 to the last digit. It cannot tell
that the switch is behind it, and refuses the columns that move `X` there, by name
(`SensitivityRefusedForParametersError`). Whether `X` is 0.5 or a rounding below it
differs between machines. A run without columns goes on either way.

What a row on a crossing reads is worked out by the plan for the run's rows alone
(`HeldEngine._rows`). A run with a stop condition can have its last row at any
crossing, so there the plan works it out for each.

A condition that reads a species whose column is set after the run, and a
callable, are asked of the finished result, on both engines.

## Numbers

The held engine's constants live in `src/held_engine.hpp` and are
pinned under "The new engine's constants" in the
[tolerance table](tolerance-table.md): `kHeldScreenPoints` (15),
`kHeldPointsPerCrossing` (8), `kHeldMostScreenPoints` (1000), `kHeldScreenGolden` (24),
`kHeldNoRestart` (1e-10), `kHeldCrossingsPassed` (5), `kHeldRootTolUlps` (100.0),
`kHeldRestBand` (4.0), `kHeldOrderBand` (50.0) and `kHeldTimerApart` (1e-12). Its roundoff band is `near_output`, which reads `kSwitchInstantUlps` and
`kPlainInstantFloor`, as the previous engine's warm run does. How far it moves a counter clock
at an instant is one instant of `kSwitchInstantUlps` too (the run loop, above). `_held_engine._NAMED` is how many
of the run's starting branches a refusal names, and `_CHECK_EVERY` how many
pieces of a slot's run the plan works out between two looks at the clock: a
message's length and a clock's cadence, not decisions about a result.
`_READ_AT` is where in a stretch the plan reads a slot: fractions no switch
singles out, not a tolerance.

## Changing it

The plan is worked out in Python, and the run is C++:

| file | what it holds |
|---|---|
| `python/bngsim/_held.py` | the held copy of a model |
| `python/bngsim/_held_engine.py` | what a model's plans share, which plan a run is given, and the run |
| `python/bngsim/_held_plan.py` | one plan, worked out, and its refusals |
| `python/bngsim/_held_replan.py` | the plan a run keeps between the events that move the schedule |
| `python/bngsim/_held_timers.py` | the triggers whose stops the run places itself after a fire |
| `python/bngsim/_held_roots.py` | the surfaces and triggers the run finds as it goes, with their partials |
| `src/held_engine.cpp`, `held_engine.hpp` | `held::run`, from one row to the next, its types, and the interface it asks the model through |
| `src/held_loop.hpp` | what `held::run` keeps during a run, and the list of its steps |
| `src/held_start.cpp` | the start of the run: the side each switch is on, and the events there |
| `src/held_batch.cpp` | all that changes at one instant of a run without sensitivity columns |
| `src/held_columns_batch.hpp`, `held_columns_batch.cpp` | the same for a run with them: its switches, and the columns' jump over them |
| `src/held_event_columns.cpp` | what the events of an instant add to that |
| `src/held_event_jump.hpp`, `held_event_jump.cpp` | the columns' jump over the events and switches of an instant |
| `src/held_tied_fires.hpp`, `held_tied_fires.cpp` | the check on events fired where switches flip |
| `src/held_replay.hpp`, `held_replay.cpp` | the events of an instant, fired again for the two checks above |
| `src/held_order.hpp`, `held_order.cpp` | whether the order of two crossings close together matters to a column |
| `src/held_schedule.hpp`, `held_schedule.cpp` | the stops of the plan, in order |
| `src/held_timers.hpp`, `held_timers.cpp` | the stops the run places itself after a fire, of the triggers that count from a time it set |
| `src/held_turn_search.hpp`, `held_turn_search.cpp` | how the time a trigger turns moves, where the trigger's gradient does not show it; the previous engine looks here too |
| `src/held_turns.hpp`, `held_turns.cpp` | the switches that turn at one instant, whose times can be a rounding error apart |
| `src/held_as_written.hpp`, `held_as_written.cpp` | the switches as a row, or the events of an instant, read them |
| `src/held_first_flows.hpp`, `held_first_flows.cpp` | the flows a run leaves an instant with, and its first step, where the branches set there have no value at the instant |
| `src/held_settle.hpp`, `held_settle.cpp` | which side of its surface each state switch is on (G9) |
| `src/held_column_jump.hpp`, `held_column_jump.cpp` | how fast a crossing moves in each column, and the columns' jump where no event fires |
| `src/held_followers.hpp`, `held_followers.cpp` | an event, or a switch, that turns because another switch flipped, and how fast the columns move it |
| `src/integrator.hpp` | the interface it steps the solver through |
| `src/held_integrator.hpp`, `held_integrator.cpp` | CVODES behind that interface: the steps, the restarts and the output rows |
| `src/solver_clock.hpp` | the time CVODES keeps, which starts at 0 at each restart, and the run's time there |
| `src/held_screen.hpp`, `held_screen.cpp` | the search of each step for crossings |
| `src/held_clock.hpp`, `held_clock.cpp` | the search ahead of the run for the crossings of the conditions that read the time alone |
| `src/held_clock_search.hpp`, `held_clock_search.cpp` | how one function of the time is searched |
| `src/held_slides.hpp`, `held_slides.cpp` | the surfaces a plain run slides along, and what CVODES needs for it |
| `src/held_normal.hpp`, `held_normal.cpp` | the gradient of a surface, and whether two residuals have one surface |
| `src/held_comparisons.hpp`, `held_comparisons.cpp` | the comparisons of the events' triggers, and a trigger with some of them given |
| `src/held_slid_triggers.hpp`, `held_slid_triggers.cpp` | the events' triggers while a run slides, and just after |
| `src/held_crossing_sides.hpp`, `held_crossing_sides.cpp` | the events' triggers at an ordinary crossing, until the state is off their threshold |
| `src/held_ends.hpp`, `held_ends.cpp` | the stop conditions and the steady state that end a run before its last row |
| `src/held_guard.hpp`, `held_guard.cpp` | the refusal of a run whose crossings never end |
| `src/held_columns.hpp`, `held_columns.cpp` | what a run with sensitivity columns adds: reading them, their frames, and the watch on a start they cannot leave |
| `src/held_roots.hpp`, `held_roots.cpp` | the compiled root functions, and the checks made on a surface |
| `src/held_events.hpp` | the event runtime: triggers, delays, priorities and firing |
| `src/held_resting_reads.hpp`, `held_resting_reads.cpp` | the switches that events read with the state at rest on them, and the refusal where rounding would decide |
| `src/held_flags.hpp`, `held_flags.cpp` | which events only set flags that no rate heeds where the state rests |
| `src/held_host.hpp`, `held_host.cpp` | the model behind `held::run`'s questions, and how a row is recorded |
| `src/held_columns_host.hpp`, `held_columns_host.cpp` | the questions only a run with sensitivity columns is asked |
| `src/held_hypot_corner.hpp`, `held_hypot_corner.cpp` | which columns take a state that rests on the corner of `hypot` off it; the steady-state solver asks too |
| `src/value_difference.hpp`, `value_difference.cpp` | the checks on the differenced derivative of what an event assigns, which the previous engine makes too |
| `src/smooth_term.hpp`, `smooth_term.cpp` | where a smooth function of the time stands still and then moves, for the stops at smooth pulses |
| `src/held_run_parts.hpp`, `held_run.cpp` | what `held::run` is given for a run, put together, and a run over it |
| `src/steady_march.hpp` | what the steady-state solver in `src/steady_state.cpp` asks of the engine under it |
| `src/held_march.hpp`, `held_march.cpp` | the held engine's answers: a run taken a step at a time, and the branches the solver's own evaluations are read on |
| `src/cvode_impl.hpp` | what these files share with the previous engine in `src/cvode_simulator.cpp` |

No function of the held engine may be longer than 100 lines of code, not counting
blank lines and comments (#2428). `python scripts/held_function_sizes.py` lists the
ones over the limit, and `python/tests/test_held_function_sizes.py` fails on a new one.
Those that were longer when the limit came in are on a list in the script with their
sizes: none may grow, and a function that gets shorter has its number lowered, or
comes off the list. The check also fails on a new file that has code of the held
engine, whatever the file is called, until the file is on the script's list.

A change that is not meant to move a result is checked to the last bit with
[`parity_checks/held_engine/bit_identity.py`](https://github.com/lanl/bngsim/tree/main/parity_checks/held_engine#did-a-change-move-a-run),
which records the held runs of the tests, the discontinuity suite and a directory of
models in two checkouts and compares them. The few runs that a test starts in another
process are not recorded; those tests' own checks have to catch a change there. The speed is checked with
`python benchmarks/perf_ab.py --workloads held,held_sens`.

## Checks

`python/tests/test_held_engine.py`, `python/tests/test_held_state_switches.py`,
and `python/tests/test_held_state_columns.py` hold each guarantee above on small
models whose exact solution is known, the columns' included (a step, a pulse, a
sawtooth, Kepler's crossing, a tie with and without a derivative, a table's
step, state and `root_on_t` crossings and saltation jumps, G9/D13/D16 surface
classification and start refusals, D14 step screens, D15 order-tie bands,
grazing and cubic-touch refusals, and D8 refusals), and hold the no-switch
identity on each code path (interpreted and generated, with
columns, a continued run included).

`tests/test_held_parts.cpp` holds the parts that need no model: the search for
when a trigger turns (`held_turn_search`), whether the order of two crossings
matters (`held_order`), a run's stops (`held_schedule`, `held_turns`), and the
search of a function of the time (`held_clock_search`). It runs with the other C++
tests under `ctest`.
`python/tests/test_held_slides.py`, `python/tests/test_held_chattering.py` and
`python/tests/test_held_clock.py` hold the slides, the guard and the conditions on
the time to closed forms (#2057).
`python/tests/test_held_events_fire_once_a_crossing.py` holds the events to one fire a
crossing, however slow it is and wherever a run is cut.
`python/tests/test_held_event_reads_at_rest.py` holds the refusal of an event that reads a
switch with the state at rest on it, and the runs that must go on beside it.
`python/tests/test_held_steady_state.py` holds the steady states, and the refusals, to
rests worked out by hand (#2058).
`parity_checks/held_engine/corpus.py` runs every model of the corpora on both
engines ([its README](https://github.com/lanl/bngsim/tree/main/parity_checks/held_engine)
has the results). The discontinuity suite's draws judge the held engine on the
time-switch cases against the previous engine's:

```bash
python parity_checks/discontinuity/discontinuity_draws.py record DIR --set runs1915 --cases time_window,table_index_function,periodic_window,pulse_time,gauss_time,table_step_switch_time,table_kink_switch_time,step_time,sawtooth_time,triangle_time,coincident_sum,coincident_and,kepler_time
```

Recorded on 2026-12-12 at `a988c495`, 480 draws of each of the 13 cases' 2,308
points and convergence rows: the held engine fails no point on any draw.
Compared with a record of `main` at `06264528`, 291 points pass on the held
engine that fail on the previous one, beyond what the draws can tell apart, and none
fails more often. They are every mark on these cases: #1995's 65 stalls,
#1799's 80 short rows (on `gauss_time`, `triangle_time` and the coincident
cases), #1646's 24 and #2003's 12 instants a double apart, #1805's 4, #1657's
6, #1797's 4, and `kepler_time`'s 48 e and M columns and 48 k0 and k1 columns
(#2082). The marks came out when the held engine became the default
(#2060). The first 24 draws recorded again at `3884fd8e`, after the fixes from
review, give that record's outcome and error ratio on every point.
