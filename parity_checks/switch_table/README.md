# `switch_table` — the switch table against today's code and the engine

The check behind #1922 (phase 2.5 of
[#1781](https://github.com/lanl/bngsim/issues/1781)). `bngsim._switch_table`
lists every comparison and kink of a model off the expression tree; [the switch
table](../../docs/development/switch-table.md) says what each entry holds. This
suite checks that list three ways:

1. **Against today's code**, over every model on hand. For each model,
   [`oracle.py`](oracle.py) builds the table and reads back every surface
   today's engine stops or roots at: the time stops a run places
   (`time_discontinuity_conditions`, the SBML loader's registered conditions
   among them), the state roots a plain run gives CVODE
   (`state_switch_root_conditions`), and the knots of a table read at time or
   at a unit-rate counter (`table_function_breaks`). Today's lists hold
   rewritten texts (a `floor(u)` as `sin(pi*(u))<0`, a `min` as each pair of
   its arguments, an `abs(u)` inside a comparison as `u` and `-u`), so each is
   read back to the surfaces it stands for. A surface is keyed by its residual
   up to a factor of a number and parameters, functions followed. Every one of
   today's surfaces must match a switch of the table, and every switch of the
   table that today has no surface for must have a reason. A switch found only
   in an event's trigger is counted apart: today roots on the trigger as a
   whole, and the pass's own walk finds the switches in it. The keys are the
   pass's own polynomials, so this check shows that no surface of today's is
   missing, not that a residual is right.
2. **Against the engine**, over the same models. The engine binds each name and
   refreshes each observable and function at a state as a run does, so it can
   say what the pass decides without the pass's reading of the names. At three
   random states and times:
   - no switch's residual may move where its reading says it cannot: one that
     reads parameters only, when the species or the time move; one that reads
     time, when the species move; one that reads clocks, when the other species
     move;
   - each clock's rate, with the other species, the clocks a reaction makes
     and the time moved, must be one number, and 0 for a clock no reaction
     makes; the rates the table reports (`clock_classes`) are read at the
     model's own state, as a run starts;
   - no comparison listed as a bend may decide an `if` that jumps: a
     comparison, a value read as a truth value, an `inrange`, or an equality.
     The probe walks lines through state and time (the time, each clock, all
     species together, up to six species alone) until the residual changes
     sign, bisects to rounding, and reads the `if`'s two branches at the same
     points on either side. Their difference shrinks with the bracket where the
     `if` is continuous. Reading the branches, not the `if`, sees a jump that
     another part of the condition hides at the probe's point
     (`if(X > c && Y > d, …)` with Y below d). A sign change through a zero of
     the residual or through a pole is read; one where the residual itself
     jumps, at another switch's surface, is that switch's to read. A point
     where the residual is not a number, or not finite, is stepped over, and a
     bisection that lands on one tries the next point of the bracket. A bend
     is read at every sign change the walks find, and a jump at the first.
     At the same points it reads each expression that holds the bend, in it
     or through the model's functions and derived parameters, and that holds
     no switch listed as a jump (`abs(Xo - c)/(Xo - c)` holds the `abs`): such
     an expression must not jump there either. One not finite beside the
     surface is not read.

   And every one of today's unit-rate counters must be a clock of the table.
   These checks share nothing with the pass but its parser and its residuals.
   They are one-sided. A surface the walk does not reach (a narrow band the
   half-decade grid steps over), and a jump that shows only at states the
   walks do not pass through, are unchecked, not passed. A jump less than
   1e-9 of the branches' size reads as continuous. The walks move species off
   0 and parameters not at all, so a jump that comes only where a parameter or
   a start takes one value (the pass reads them as free, and does not claim
   those either) is not tested. The walk reads a change of branch only where
   the residual changes sign: not at a domain edge, where it stops being a
   number (`sqrt(X - k)` below k), nor across `atan2`'s cut, where it jumps.
   And a kink's kind (`max`, `min`, `abs`, `clamp`, `iclamp`) is not probed.
   Only the tests stand behind the pass's rules for these.
3. **Against the discontinuity suite** (`--suite`): for each of
   `parity_checks/discontinuity`'s cases, one entry per surface that a rate law
   or an event trigger reads, its kind, and what it reads (a clock counted as
   the suite's `state`, as the suite declares every clock switch), against the
   case's declared switches. The cases that differ are listed in
   `_SUITE_KNOWN` with why, and the check holds each to exactly that. The
   engine checks run over the suite too.

`python/tests/test_switch_table.py` runs the first two over every model git
tracks, and the third over the whole suite.

## Positive controls

- **A construct dropped.** With `floor`, `ceil`, `trunc` and `frac` taken out of
  the pass (`_INTEGER_STEPS`'s branch made unreachable), the oracle finds a
  surface of today's that the table does not hold in 34 of the 49 files in
  `rr_parity/models` that hold a `floor` or a `ceiling` and load, such as
  BIOMD0000000214's `floor(time()/24)`. In 8 of the other 15 every `floor` sits
  inside a comparison, which today roots on through it, or in an expression no
  rate law reads; in 7 another switch of the table has the same surface.
- **The engine checks.** A network written for the test, its table doctored
  wrong, is caught by each check. A jump is listed as a bend where the
  residual changes sign through a zero, through a pole, on one part of a
  surface of two, at a line's second sign change past a first where the `if`
  is continuous, where another part of the condition hides the jump at the
  probe's point, where the residual has a pole at 0 (`1 - c/Xo`), and where
  it has one at a parameter (`1/(Xo - k)`), and where a function that reads
  it jumps, itself (`if(Xo > c, Xo - c, 0)/(Xo - c)`) or through another
  function; an equality is listed as a bend.
  A switch on a species is listed as reading parameters only, time or a
  clock, and one on time as reading parameters only. A species whose rate
  reads the state, and one whose rate grows, are listed as clocks; a clock a
  reaction makes is listed as one at rate 0; and one of today's unit-rate
  counters is left out of the clocks.
  The table as the pass builds it is caught by none: its bends are continuous
  through a zero and a pole of the residual (`1 - c/Xo` deciding
  `Xo*(Xo - c)`, 0 at both), and one is a bend whose residual only jumps, at
  a `floor`'s surface, which is the `floor`'s
  (`test_the_engine_checks_catch_a_table_doctored_wrong`). Run before the
  first review's fixes, the checks flagged what that review found: the state
  switches read as clocks in BIOMD0000000825, BIOMD0000000675 and
  MODEL1603270000, and the jumps read as bends in a model written with the
  review's forms.
- **Mutants.** Each change is made in a copy and run against the tests.
  - The first version of the pass, 23 changes: a bend never or always found, a
    surface solved only for a name to the power 1, either kind of clock left
    out, a reactant's rate taken as constant, either kind of D8 mark left out, a
    parameter-only switch marked, `<` read as `>`, `not` or `xor` ignored, the
    reads of a name not taken again once the clocks are known, function bodies
    not followed for marks, every switch taken as read by a rate law, a table's
    `step` and `linear` swapped, `delay` not read, `floor` and its kin dropped,
    an `abs` residual negated, every switch given a surface of its own, and a
    body that does not parse skipped. Rerun against the current pass, with the
    seven whose code moved put where it now is.
  - The kind and the marks as the first review had them rewritten, 23 changes:
    a kind shown on one part of the surface only; a pole of a factor 0 on the
    part read as a 0; a factor not shown finite, or a divisor not shown not 0; a
    sum of terms of either sign read as positive; a solved form that is 0 read
    as not 0; a factor shown finite though it reads what the part reads; a
    solved form whose divisor may be 0; a negative power of the factor solved
    for; the surface's sum, or its factors, not taken as parts; the residual's
    own power not 0 on its parts; a pole at 0 of a division, a log or `pow`, or
    of a function the pass does not know, ignored; no multiple of the residual
    found; an on-surface mark read loosely, a past mark strictly; proofs cut to
    depth 0; and a fractional power of a negative number.
  - The rules added since the second review, 17 changes: two names that read
    one species read as free of each other, or an observable read as a name of
    its own; a factor that steps read as smooth; opaque factors allowed to read
    the same names; the part's own factors left out of that check; a factor
    that reads nothing the part reads read as finite though it steps; `root`'s
    index not shown not 0; the residual's poles not held, a factor of it that
    may be infinite allowed, or a sum's or a name's poles skipped; a built-in's
    value of 0 or of 1 where its argument is 0 not known; a log's argument not
    taken less 1; a 0 to a negative power read as 0; a 1 read as a 0; and a
    mark on the surface put on a part not shown to be one.
  - The engine checks as they now stand, 16 changes: each check weakened (never
    a jump, each reading allowed to move, a clock's rate or its rate 0 not
    checked, today's counters not checked, the species lines not walked, a
    bend's jump not counted); one branch read for both; a bend read at its
    first sign change, or each line at its first; a pole set aside, or a jump
    of the residual read; the clocks a reaction makes held still; and the
    equalities not probed.
  - The third review's fixes, 16 changes. In the pass, 12: a mark on the
    surface kept whatever the nodes above the operation do, or with a
    divisor, every built-in, a negative power or a negative power through
    `pow` read as keeping an infinite value; a kink's expression not read for
    reach; a mark past the surface dropped where the infinite value is not
    kept; the residual's edges never read; `atan2` ignored; an argument
    shown not 0 read as an edge all the same; branches that are equal
    everywhere still held at an edge; and the branches not required to meet
    at an edge. In the oracle, 4: a point where the residual is not a number
    taken as the walk's last; a bisection that lands on a pole given up; a
    clock's rate read at a moved state; and a runs directory skipped in the
    path given as well as below it.
  - The rule for a division's 0/0, 9 changes: `exp` and `atan`, or a divisor,
    read as passing no NaN on; every node, a comparison and an `if` among
    them, read as passing one; the numerator not required to be 0, or
    required on only some part of the surface; a kink's expression, or an
    `if`'s branch, not read for a 0/0; the 0/0 not carried up an `if`'s
    branch; and a numerator that holds a switched node read all the same.
  - The fourth review's fixes, 15 changes: a kink's edges never read, its
    sides' difference not read, an `iclamp`'s edges not read, `abs`'s edges
    read, `atan2` read only with the edges, or the flag that keeps `abs` from
    its edges ignored; a node ExprTk reads as a number still passing an
    infinite value or a NaN on, or a division it reads as one still marked;
    and the fold blind to a 0 times anything, a 0 over anything, arithmetic of
    numbers, built-ins, their arguments, or a negation.
  - The fifth review's fixes, 36 changes: a kink's poles not read; a clamp's
    bound order not read, read at both its switches, or bounds that are the
    same read as crossing; a sum shown positive whatever its terms' signs or
    factors, or with no terms; `logn`'s base read with no edge or no pole; in
    the fold, an `if` a number decides not taken, its other branch taken, or
    one whose condition the pass does not work out read as a name; a power of
    0 not read as 1, or `pow` not read as a power; a number that may be 0 not
    read as one, or not in a product's second factor, a divisor or an
    exponent; `e/0` not read as a number; two numbers folded by the rules for
    a 0 beside a name; the short-circuit `&` and `|` not read, `&` decided by a
    side not 0, or one that a number may decide read as a name; NaN not passed
    up; comparisons, logic, `max` and `min` not worked out, or worked out
    wrong; any other node that reads no name read as reading one; a 0 over a
    name not read as 0; a model's function, or one the engine adds, read as a
    number; a complex result kept; and the marks not sorted.

  The tests fail under each but three. One is the rule that a `%`'s divisor be
  shown not 0 for the `%` to be finite: dropping it changes only forms such
  as `(X - c)*fmod(Y, X - c)`, which do tend to 0 across the surface.
  Another is the last of the 0/0 set: a switched node is never shown 0, so a
  numerator that holds one is never shown 0 with or without the change. In the
  third and fourth sets, two changes survived at first: a factor that steps
  read as finite where it reads nothing the part reads, and each line read at
  its first sign change. In the fifth, two did: a negative power read as
  keeping an infinite value, and branches equal everywhere held at an edge. In
  the seventh, one did, the fold blind to arithmetic of numbers; three more
  would have, but for tests added before the run: `abs`'s edges read, either
  way, and a folded node passing a NaN on. A test for each was added. In the
  eighth, six survived at some point and are now caught: `logn`'s base read
  with no edge; a number that may be 0 not read in an exponent; a model's
  function read as a number; a power of 0, or a 0 over a name, read only as a
  number; and a number that may be 0 read in a divisor, which led to finding
  that ExprTk folds `X/0` to NaN, so the pass now reads it so. The third
  change the tests do not catch is in this set, and changes nothing: a sum
  with no terms read as positive, which no caller asks of, since `_nonzero_on`
  refuses one first and the clamp rule takes bounds that are the same as in
  order.

## Running it

```bash
.venv/bin/python parity_checks/switch_table/oracle.py --out runs/switch_table.jsonl --workers 6 \
    --net ~/.cache/bngsim/networks --net tests/data --net benchmarks/models --net parity_checks \
    --sbml parity_checks/rr_parity/models --sbml benchmarks/suites/biomodels/data/sbml_downloads \
    --sbml tests/data
.venv/bin/python parity_checks/switch_table/oracle.py --summary runs/switch_table.jsonl
.venv/bin/python parity_checks/switch_table/oracle.py --suite
.venv/bin/python parity_checks/switch_table/oracle.py --one path/to/model.net
```

Each model runs in its own process with a time limit (`--timeout`, 300 s), so a
slow or crashing load costs one row; `--resume` skips the files a run already
has. Files are taken once each by content: rr_parity's models and the BioModels
downloads overlap. A `runs` directory below a directory given, a suite's own
output, is skipped: bng_parity writes a copy of each network it runs there.
`~/.cache/bngsim/networks` holds the `.net` files BNG2.pl wrote for every BNGL
model `Model.from_bngl` has loaded on this machine; the SBML directories are
materialized locally (`rr_parity/materialize.py`,
`benchmarks/suites/biomodels/fetch.py`). It runs in no CI leg. A run over all
of them takes about six and a half minutes on six workers (381 s at
804ee592). The slowest table takes 0.9 s, and the slowest engine checks 1.1 s.

## The last run

At 804ee592, 2026-12-05; the commits after it change docs only.
3,870 files, each once by content. 3,832 loaded; the engine refused the other
38, 34 SBML models and four networks, as in the expression tree's run.

| | |
|---|---|
| tables that failed to build | 0 |
| models with switches | 1,009 |
| switches | 8,685 |
| surfaces they cross on | 4,325 |
| ... jumps / bends | 7,877 / 808 |
| ... reading parameters only / time / a clock / the state | 1,063 / 2,951 / 3,439 / 1,232 |
| counter clocks (contract D7) | 18,608, 3,251 of them made by a reaction |
| switches reading a delayed value | 0 |
| surfaces of today's code | 4,257 |
| ... that the table does not hold | 0 |
| ... that could not be read back | 0 |
| switches of the table that today has no surface for, without a reason | 0 |

Most counter clocks are species that no reaction changes, or that the engine
holds fixed, which are clocks at rate 0. No model on hand reads a delayed value
in a condition: no loader makes one yet (#525, #505).

111 kinks were bends in the run before, at de9c5004, and are jumps here: a
kink now needs its sides to meet at its residual's poles, as a comparison does.
Most are an `abs` or a `max` over a sum that holds a log or a Michaelis-Menten
divisor (the lin-log models BIOMD0000000469 to 473, and the `abs` of a
difference of two rates in BIOMD0000000383 to 387), where the pass cannot show the divisor or the log's
argument away from 0. They are the safe reading. No mark changed.

### What the engine found

| | |
|---|---|
| switches whose reading was checked (parameters only, time or a clock) | 6,553 |
| ... that moved where their reading says they cannot | 0 |
| ... unchecked: the residual not finite at the probe's states | 5 |
| switches on the state that moved at the probe's points | 1,129 of 1,228 |
| clocks checked | 18,608 |
| ... whose rate was not one number, or not 0 at rate 0 | 0 |
| today's unit-rate counters that are no clock of the table | 0 |
| comparisons listed as bends, probed | 475: 473 continuous, 2 unchecked |
| ... whose `if` jumps | 0 |
| comparisons listed as jumps, probed (at most 40 a model) | 2,740: 2,115 jump, 387 continuous, 81 unclear, 157 unchecked |

That most state switches move shows the probe moves what a run moves. A jump
found continuous at the model's own parameters is the safe reading: the pass
lists a jump wherever it cannot show the `if` continuous for every value. An
`unclear` change shrinks with the bracket, but slower than a continuous one
with a slope does; `unchecked` means the walk found no sign change that is a
zero or a pole of the residual.

### What each switch reads, by the list of today's that holds it

| reads | today's list | switches |
|---|---|---|
| a clock | time stops | 3,178 |
| time | registered | 1,917 |
| time | time stops | 750 |
| the state | state roots | 636 |
| the state | registered | 431 |
| time | registered and time stops | 180 |
| a clock | state roots | 141 |
| a clock | registered | 98 |
| parameters only | registered | 40 |
| time | a table's knots | 4 |
| the state | registered and state roots | 2 |
| a clock | registered and state roots | 2 |

A switch on "registered" is one the SBML loader registers as a condition to stop
at. 32 more are found only in an event's trigger and are not counted here. The
3,178 clock switches today stops at as time are its unit-rate counters
(`_structurally_unit_rate`). The 141 + 2 it roots on as state read clocks at
rate 0 (119), such as an input no reaction changes, or at another constant rate
(24), such as `tics` made at `tics_per_second`; contract D7 schedules those
instead. Of the 98 on registered conditions, 85 read clocks at rate 0, most of
them species that events set; nine read clocks at another rate; and four read
counters at rate 1 that events set (MODEL1508170000). The 40 that read
parameters only are comparisons of parameters in SBML event triggers, such as
GemcitabineCorrected's `Cycle_Int < 0`, which the loader registers. The engine
checks every one of these readings.

### The table's switches that today has no surface for

| reason | switches |
|---|---|
| it reads parameters only, so no run crosses it | 1,021 |
| no rate law reads it (an observable's function, or one nothing reads) | 151 |
| it is inside another switch's condition, as `floor(time()/24)` in `floor(time()/24) > 3`, which today writes the outer comparison through | 71 |
| it is in an event's assignment, read only when the event fires | 19 |
| it is an equality, which a run crosses only by landing on it | 11 |
| a value read as a truth value, as `if(Aobs, …)` | 1 |

## The discontinuity suite

102 cases; 92 match their declarations and 10 differ, each as `_SUITE_KNOWN`
says:

| case | declared | the table | why |
|---|---|---|---|
| `table_index_function` | 2 time jumps | 1 time jump | one table is one switch: its knots are its surfaces, two of which change its value |
| `triangle_time` | 3 time bends | 2 time bends | `max(0, 1 - abs(u))`: the `abs` is one surface, and the `max`'s residual has two zeros |
| `triangle_clock`, `clock_triangle_weak`, `coupling_triangle` | 3 bends | 2 bends | as `triangle_time`, at a clock |
| `event_unlisted_value` | 1 time jump | 2 state and 2 time jumps | `y` is a clock at rate 0 that an event sets, which the table reads as a clock and this check counts as state; the `floor` inside the comparison is a switch of its own; the two triggers are switches too |
| `event_double_apart` | 4 time jumps | 3 time jumps | `time()==0.3` and `time()>=0.3` share one surface |
| `event_trigger_step` | 1 state jump | 1 state and 1 time jump | the trigger holds an `if` over time, a switch of its own |
| `counter_onset_sbml` | 2 bends | 1 jump and 1 bend | the onset is continuous only where a parameter is above 1, so the table lists it as a jump, the reading that is safe for sensitivities |
| `mod_state` | 1 state jump | 2 state jumps | the `mod`'s jumps at integers are inside the comparison, a switch of their own |

The suite's clock sawtooth declared its shutting surface a jump, though its
rate falls to 0 there continuously; this branch declares it a bend. Over the
suite, the engine finds no reading, clock or kind wrong; of the 232 comparisons
it probed, 11 bends are continuous, 218 jumps jump, and 3 are unchecked or
unclear.

## Every D8 mark

A mark is a branch not finite past its own surface (`past`), or on it (`on`),
which contract D8 has the engine evaluate only on its own side, or refuse. The
2026-11-29 text scan behind D8 found one model with such a branch,
BIOMD0000000373. The run holds 275 marks in 116 files, 72 of them on the
surface. Counted once per model, an operation and a switch, they are 210 marks
in 111 models: 7 BioModels, 103 BNGL networks and one in the repository. A model
is a file's name less a BioModel's `_url` and a network's hash, so a BioModel's
two copies, and the networks BNG2.pl wrote for BNGL files of one name, are one
model; a switch is the switch less its number. Marks that differ only in the
model share a row below, so the table has 94 rows. The pass finds more than the
scan because it follows functions, reads a power that a parameter sets
(`X^(a-1)`) as one that may not be whole, and marks a log or a division that is
not finite on the surface too. Most rows are of two kinds, in many variants of a
few models: a power onset such as `s^(a-1)` past `t >= on`, and a guard such as
`if(N > 0, D/N, 0)` or `if(B > 0, ln(B), …)`, whose division or log is not
finite at N = 0.

68 marks in 27 models are not finite on the surface itself, which D8 refuses
rather than helps. Only three models hold one in a switch the integration
reads: BNGL's `poly`, one of the scan's two; MODEL1006230121, which writes the
sign of x as `x/abs(x)`, 0/0 at x = 0, inside an `exp`; and the test network
`edg_dynamic_rate_zero_obs`, whose rate is `k_consume*Pool/(Pool+0.0)`. The
other 24 hold it in a function no rate law reads, such as an output. One more
network holds such a value in a rate with no mark: `d1`, whose `rf()` is
`kd*abs(Atot)/Atot`, 0/0 at Atot = 0. D8 marks a division whose divisor
holds a kink, and here the kink is in the numerator: the divisor is 0 on the
surface whichever side is taken. The kink is listed as a jump, as `sgn` would
be, since `rf()` is -kd below 0 and kd above. The reaction's rate, `rf()`
times A, is `kd*abs(A)` and continuous, so here the jump costs speed, not
safety. The scan's other,
MODEL0478740924, holds its pole inside an `exp`: its branch
`1 - exp(S0*y0^2/((a00*y0+a02*y2)*(epsilon-y0)^2))` is 1 on `y0 = epsilon`,
and tends to 1 from its own side of `a00*y0 + a02*y2 = 0`, though on that
surface itself the engine gives −inf. The pass does not mark it, as an `exp`
may take an infinite value to a number. Missing that mark is the safe
direction: a run that reaches the value names it as not finite.

Side 0 is where the residual is positive.

| corpus | models | function: operation | condition | reads | sides | not finite |
|---|---|---|---|---|---|---|
| BioModels | BIOMD0000000238 | `gNfTf1`: `X1^(Nf-1.0)` | compare `X1` > | time | 0 | past |
| BioModels | BIOMD0000000238 | `gNfTf2`: `X2^(Nf-1.0)` | compare `X2` > | time | 0 | past |
| BioModels | BIOMD0000000238 | `gNfTf3`: `X3^(Nf-1.0)` | compare `X3` > | time | 0 | past |
| BioModels | BIOMD0000000238 | `gNsTs1`: `X1^(Ns-1.0)` | compare `X1` > | time | 0 | past |
| BioModels | BIOMD0000000238 | `gNsTs2`: `X2^(Ns-1.0)` | compare `X2` > | time | 0 | past |
| BioModels | BIOMD0000000238 | `gNsTs3`: `X3^(Ns-1.0)` | compare `X3` > | time | 0 | past |
| BioModels | BIOMD0000000373 | `rad`: `abs((adp-atot)^2.0-4.0*adp^2.0)^(1.0/2.0)` | abs `(adp-atot)^2.0-4.0*adp^2.0` >= | state | 0, 1 | past |
| BioModels | BIOMD0000000373 | `rgpdh`: `abs(fbp*1.0/1.0^2.0)^(1.0/2.0)` | abs `fbp*1.0/1.0^2.0` >= | state | 0, 1 | past |
| BioModels | BIOMD0000000429 | `parameter_62`: `parameter_21^parameter_61` | compare `compartment_3-parameter_15` > | state | 0 | past |
| BioModels | BIOMD0000000429 | `parameter_63`: `parameter_21^parameter_61` | compare `compartment_3-parameter_15` > | state | 0 | past |
| BioModels | MODEL1006230121 | `hbmd`: `(xXBpostr-x_0)/abs(xXBpostr-x_0)` | abs `xXBpostr-x_0` >= | state | 0, 1 | on |
| BioModels | MODEL1006230121 | `hfmd`: `-xXBprer/abs(xXBprer)` | abs `xXBprer` >= | state | 0, 1 | on |
| BioModels | MODEL1006230121 | `ppforce_t`: `(SL-SLrest)/abs(SL-SLrest)` | abs `SL-SLrest` >= | clock | 0, 1 | on |
| BioModels | MODEL2403070001 | `G_meal`: `(k01*(time()-Tmeal))^sigma` | compare `Tmeal-time()` > | time | 1 | past |
| BioModels | MODEL2403070001 | `G_meal`: `(time()-Tmeal)^(sigma-1.0)` | compare `Tmeal-time()` > | time | 1 | past |
| BioModels | MODEL2405200001, MODEL2411290001 | `S`: `SAp/SAs` | compare `SAs` > | state | 0 | on |
| BNGL | FDC_aCD21_v1, immob_compart_v1, immob_unavailR_v2, immob_unavailR_v4, immob_unavailR_v6 | `lnFDCdens`: `ln(B/a)` | compare `B` > | state | 0 | past and on |
| BNGL | FDC_aCD21_v1, actCells_v11b, all_data_v3_scatter_search, immob_compart_v1, immob_unavailR_v2, immob_unavailR_v4, immob_unavailR_v6, junk_2, model_with_ActivatedCells_PyBNF_v8, primary_infection_v4 | `lnVconc`: `ln(2*V/(nu*1000))` | compare `V` > | state | 0 | past and on |
| BNGL | Hill, hill1 | `__bngsim_net_rewrite_Hill_1`: `__bngsim_net_rewrite_obs_r1_1^(h-1)` | compare `__bngsim_net_rewrite_obs_r1_1` > | state | 0 | past |
| BNGL | Hill, hill1 | `__bngsim_net_rewrite_Hill_1`: `__bngsim_net_rewrite_obs_r1_1^h` | compare `__bngsim_net_rewrite_obs_r1_1` > | state | 0 | past |
| BNGL | IgE_v3_it_works | `exact_func`: `n_dimers_with_b0g0_ULyn/n_denom` | compare `n_denom` > | state | 0 | on |
| BNGL | MI_2nd_demo_v1, MI_2nd_demo_v2b | `pmi_l0r0`: `log2(NR*l0r0/(l0*r0))` | compare `l0r0` > | state | 0 | past |
| BNGL | MI_2nd_demo_v1, MI_2nd_demo_v2b | `pmi_l0r1`: `log2(NR*l0r1/(l0*r1))` | compare `l0r1` > | state | 0 | past and on |
| BNGL | MI_2nd_demo_v1, MI_2nd_demo_v2b | `pmi_l1r0`: `log2(NR*l1r0/(l1*r0))` | compare `l1r0` > | state | 0 | past and on |
| BNGL | MI_2nd_demo_v1, MI_2nd_demo_v2b | `pmi_l1r1`: `log2(NR*l1r1/(l1*r1))` | compare `l1r1` > | state | 0 | past |
| BNGL | MI_2nd_demo_v1, MI_2nd_demo_v2b | `pmi_x0y0`: `log2(NR*x0y0/(x0*y0))` | compare `x0y0` > | state | 0 | past and on |
| BNGL | MI_2nd_demo_v1, MI_2nd_demo_v2b | `pmi_x0y1`: `log2(NR*x0y1/(x0*y1))` | compare `x0y1` > | state | 0 | past and on |
| BNGL | MI_2nd_demo_v1, MI_2nd_demo_v2b | `pmi_x1y0`: `log2(NR*x1y0/(x1*y0))` | compare `x1y0` > | state | 0 | past and on |
| BNGL | MI_2nd_demo_v1, MI_2nd_demo_v2b | `pmi_x1y1`: `log2(NR*x1y1/(x1*y1))` | compare `x1y1` > | state | 0 | past and on |
| BNGL | MI_2nd_demo_v2b | `pmi_l0x0`: `log2(NR*l0x0/(l0*x0))` | compare `l0x0` > | state | 0 | past and on |
| BNGL | MI_2nd_demo_v2b | `pmi_l0x1`: `log2(NR*l0x1/(l0*x1))` | compare `l0x1` > | state | 0 | past and on |
| BNGL | MI_2nd_demo_v2b | `pmi_l0y0`: `log2(NR*l0y0/(l0*y0))` | compare `l0y0` > | state | 0 | past and on |
| BNGL | MI_2nd_demo_v2b | `pmi_l0y1`: `log2(NR*l0y1/(l0*y1))` | compare `l0y1` > | state | 0 | past and on |
| BNGL | MI_2nd_demo_v2b | `pmi_l1x0`: `log2(NR*l1x0/(l1*x0))` | compare `l1x0` > | state | 0 | past and on |
| BNGL | MI_2nd_demo_v2b | `pmi_l1x1`: `log2(NR*l1x1/(l1*x1))` | compare `l1x1` > | state | 0 | past and on |
| BNGL | MI_2nd_demo_v2b | `pmi_l1y0`: `log2(NR*l1y0/(l1*y0))` | compare `l1y0` > | state | 0 | past and on |
| BNGL | MI_2nd_demo_v2b | `pmi_l1y1`: `log2(NR*l1y1/(l1*y1))` | compare `l1y1` > | state | 0 | past and on |
| BNGL | MI_2nd_demo_v2b | `pmi_r0x0`: `log2(NR*r0x0/(r0*x0))` | compare `r0x0` > | state | 0 | past and on |
| BNGL | MI_2nd_demo_v2b | `pmi_r0x1`: `log2(NR*r0x1/(r0*x1))` | compare `r0x1` > | state | 0 | past and on |
| BNGL | MI_2nd_demo_v2b | `pmi_r0y0`: `log2(NR*r0y0/(r0*y0))` | compare `r0y0` > | state | 0 | past and on |
| BNGL | MI_2nd_demo_v2b | `pmi_r0y1`: `log2(NR*r0y1/(r0*y1))` | compare `r0y1` > | state | 0 | past and on |
| BNGL | MI_2nd_demo_v2b | `pmi_r1x0`: `log2(NR*r1x0/(r1*x0))` | compare `r1x0` > | state | 0 | past and on |
| BNGL | MI_2nd_demo_v2b | `pmi_r1x1`: `log2(NR*r1x1/(r1*x1))` | compare `r1x1` > | state | 0 | past and on |
| BNGL | MI_2nd_demo_v2b | `pmi_r1y0`: `log2(NR*r1y0/(r1*y0))` | compare `r1y0` > | state | 0 | past and on |
| BNGL | MI_2nd_demo_v2b | `pmi_r1y1`: `log2(NR*r1y1/(r1*y1))` | compare `r1y1` > | state | 0 | past and on |
| BNGL | MI_demo_v2 | `PMI00`: `log2(N*N00/(X0*Y0))` | compare `N00` > | state | 0 | past |
| BNGL | MI_demo_v2 | `PMI01`: `log2(N*N01/(X0*Y1))` | compare `N01` > | state | 0 | past |
| BNGL | MI_demo_v2 | `PMI10`: `log2(N*N10/(X1*Y0))` | compare `N10` > | state | 0 | past |
| BNGL | MI_demo_v2 | `PMI11`: `log2(N*N11/(X1*Y1))` | compare `N11` > | state | 0 | past |
| BNGL | ODE_model | `avg_poly_length_ODE`: `(M0-Monomer_ODE)/npolymers_ODE` | compare `npolymers_ODE` > | state | 0 | on |
| BNGL | PBPK_v1 | `ratio_Clymph_vs_Cplasma`: `NL/VL/(NP/VP)` | compare `NP` > | state | 0 | on |
| BNGL | PBPK_v2 | `ratio_ClymphTotal_vs_Cplasma`: `NL_total/VL/(NP/VP)` | compare `NP` > | state | 0 | on |
| BNGL | RBM_covid_v3 | `fA_cumulative`: `(Ninfections-Ncases)/Ninfections` | compare `Ninfections` > | state | 0 | on |
| BNGL | RBM_covid_v3 | `fH_cumulative`: `Nhospitalizations/Ncases` | compare `Ncases` > | state | 0 | on |
| BNGL | RBM_covid_v3 | `fR_cumulative`: `(Nhospitalizations-D)/Nhospitalizations` | compare `Nhospitalizations` > | state | 0 | on |
| BNGL | RBM_covid_v3 | `uniform_IFR`: `D/Ninfections` | compare `Ninfections` > | state | 0 | on |
| BNGL | cf_1.2_1983, cf_1.2_8486, cf_1.2_8501, cf_1.8_1983, cf_1.8_8486, cf_1.8_8501, cf_3.0_1983, cf_3.0_8486, cf_3.0_8501, clk_func, clk_sf, comov_ic, comov_out, dcol_a1.2, dcol_a1.5, dcol_a1.8, m15_lambda_a1.2, m15_lambda_a1.5, m15_lambda_a1.8, m8, prim_onset, v2_1373_1.2, v2_1373_3.0, v2_8689_1.2, v2_8689_3.0, v4 | `prod`: `s^(a-1)` | compare `t-on` >= | clock | 0 | past |
| BNGL | close1, close_a1.1, close_a1.5, close_counter, close_sw, repro_close_ksw0, repro_close_ksw0.05, v_1.1_counter_le_1, v_1.2_counter_le_0, v_1.5_counter_le_0, v_1.5_counter_le_1 | `prod`: `(1-s)^(a-1)` | compare `on+D-t` >= | clock | 0 | past |
| BNGL | close_time | `prod`: `(1-s)^(a-1)` | compare `on+D-time()` >= | time | 0 | past |
| BNGL | detailed_balance | `equil_relation_K1`: `K1*cyt_CaM_calcium*free_KRAS/KRAS_CaM_calcium` | compare `KRAS_CaM_calcium` > | state | 0 | on |
| BNGL | detailed_balance | `equil_relation_K2`: `K2*cyt_CaM_no_calcium*free_KRAS/KRAS_CaM_no_calcium` | compare `KRAS_CaM_no_calcium` > | state | 0 | on |
| BNGL | detailed_balance | `equil_relation_K4`: `K4*KRAS_CaM_no_calcium/KRAS_CaM_calcium` | compare `KRAS_CaM_calcium` > | state | 0 | on |
| BNGL | edg_dynamic_rate_zero_obs | `consumeRate`: `k_consume*Pool/(Pool+0.0)` | compare `Pool` > | state | 0 | on |
| BNGL | m | `S`: `SAp/SAs` | compare `SAs` > | state | 0 | on |
| BNGL | m | `parameter_62`: `parameter_21^parameter_61` | compare `compartment_3-parameter_15` > | state | 0 | past |
| BNGL | m | `parameter_63`: `parameter_21^parameter_61` | compare `compartment_3-parameter_15` > | state | 0 | past |
| BNGL | m18, m18_a1.1, m18_a1.2, m18_a1.3, m18_a1.7, m18_a1.9, m18b, m18b_A1.1, m18b_A1.2, repro_shared_exp_a, sw2_1.2_0, sw_1.2_0_a, sw_1.3_0_a, sw_1.3_0_b, sw_1.5_0_a, sw_1.7_0_a, sw_1.7_0_b, sw_1.9_0_a, sw_1.9_0_b | `prod`: `s1^(a-1)` | compare `t-on` >= | clock | 0 | past |
| BNGL | m18, m18_a1.1, m18_a1.2, m18_a1.3, m18_a1.7, m18_a1.9, repro_shared_exp_a, sw2_1.2_0, sw_1.2_0_a, sw_1.3_0_a, sw_1.5_0_a, sw_1.7_0_a, sw_1.9_0_a | `prod`: `s2^(a-1)` | compare `t-2*on` >= | clock | 0 | past |
| BNGL | m18b, m18b_A1.1, m18b_A1.2, sw_1.3_0_b, sw_1.7_0_b, sw_1.9_0_b | `prod`: `s2^(b-1)` | compare `t-2*on` >= | clock | 0 | past |
| BNGL | m_vs_p_v1 | `lnBmono`: `ln(Bmono)` | compare `Bmono` > | state | 0 | past |
| BNGL | m_vs_p_v1 | `lnBpoly`: `ln(Bpoly)` | compare `Bpoly` > | state | 0 | past |
| BNGL | model_for_phase2_v12 | `totFDC`: `log10(B)` | compare `B` > | state | 0 | past and on |
| BNGL | model_for_phase2_v2 | `lnFDCdens`: `ln(V_bnd_R/a)` | compare `V_bnd_R` > | state | 0 | past and on |
| BNGL | model_for_phase2_v2 | `lnVconc`: `ln(2*freeV/(nu*1000))` | compare `freeV` > | state | 0 | past and on |
| BNGL | model_step2_v1 | `log_B`: `log10(B)` | compare `B` > | state | 0 | past and on |
| BNGL | poly | `AvgLen`: `nA_in_Polymers/npoly` | compare `npoly` > | state | 0 | on |
| BNGL | poly | `RateFactor`: `1/npoly` | compare `npoly` > | state | 0 | on |
| BNGL | poly | `RateFactor`: `k/npoly^2` | compare `npoly` > | state | 0 | on |
| BNGL | sw2_1.1_1, sw2_1.2_1, sw_1.2_1_a, sw_1.2_1_b, sw_1.3_1_a, sw_1.3_1_b, sw_1.5_1_a, sw_1.5_1_b, sw_1.7_1_a, sw_1.7_1_b, sw_1.9_1_a, sw_1.9_1_b | `prod`: `s1^(a-1)` | compare `t-on` > | clock | 0 | past |
| BNGL | sw2_1.1_1, sw2_1.2_1, sw_1.2_1_a, sw_1.3_1_a, sw_1.5_1_a, sw_1.7_1_a, sw_1.9_1_a | `prod`: `s2^(a-1)` | compare `t-2*on` > | clock | 0 | past |
| BNGL | sw_1.2_1_b, sw_1.3_1_b, sw_1.5_1_b, sw_1.7_1_b, sw_1.9_1_b | `prod`: `s2^(b-1)` | compare `t-2*on` > | clock | 0 | past |
| BNGL | v_1.1_counter_lt_0 | `prod`: `(1-s)^(a-1)` | compare `on+D-t` > | clock | 0 | past |
| BNGL | v_1.1_time_lt_0 | `prod`: `(1-s)^(a-1)` | compare `on+D-time()` > | time | 0 | past |
| BNGL | var_A_literal_distinct, var_A_literal_shared | `prod`: `s1^0.1` | compare `time()-on` >= | time | 0 | past |
| BNGL | var_A_literal_distinct | `prod`: `s2^0.1000001` | compare `time()-2*on` >= | time | 0 | past |
| BNGL | var_A_literal_shared | `prod`: `s2^0.1` | compare `time()-2*on` >= | time | 0 | past |
| BNGL | var_B_counter | `prod`: `((t-t0-0*tau)/D)^(a-1)` | compare `t-(t0+0*tau)` >= | clock | 0 | past |
| BNGL | var_B_counter | `prod`: `((t-t0-1*tau)/D)^(a-1)` | compare `t-(t0+1*tau)` >= | clock | 0 | past |
| BNGL | var_B_counter | `prod`: `((t-t0-2*tau)/D)^(a-1)` | compare `t-(t0+2*tau)` >= | clock | 0 | past |
| BNGL | var_B_periodic_tau | `prod`: `((time()-t0-0*tau)/D)^(a-1)` | compare `time()-(t0+0*tau)` >= | time | 0 | past |
| BNGL | var_B_periodic_tau | `prod`: `((time()-t0-1*tau)/D)^(a-1)` | compare `time()-(t0+1*tau)` >= | time | 0 | past |
| BNGL | var_B_periodic_tau | `prod`: `((time()-t0-2*tau)/D)^(a-1)` | compare `time()-(t0+2*tau)` >= | time | 0 | past |
| repository | hill_rewrite | `__bngsim_net_rewrite_Hill_1`: `__bngsim_net_rewrite_obs_r1_1^(n-1)` | compare `__bngsim_net_rewrite_obs_r1_1` > | state | 0 | past |
| repository | hill_rewrite | `__bngsim_net_rewrite_Hill_1`: `__bngsim_net_rewrite_obs_r1_1^n` | compare `__bngsim_net_rewrite_obs_r1_1` > | state | 0 | past |
