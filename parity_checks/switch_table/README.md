# `switch_table` — the switch table against the previous engine's code and the engine

The check behind #1922 (phase 2.5 of
[#1781](https://github.com/lanl/bngsim/issues/1781)). `bngsim._switch_table`
lists every comparison and kink of a model off the expression tree; [the switch
table](../../docs/development/switch-table.md) says what each entry holds. This
suite checks that list three ways:

1. **Against the previous engine's code**, over every model on hand. For each model,
   [`oracle.py`](oracle.py) builds the table and reads back every surface
   the previous engine stops or roots at: the time stops a run places
   (`time_discontinuity_conditions`, the SBML loader's registered conditions
   among them), the state roots a plain run gives CVODE
   (`state_switch_root_conditions`), and the knots of a table read at time or
   at a unit-rate counter (`table_function_breaks`). The previous engine's lists hold
   rewritten texts (a `floor(u)` as `sin(pi*(u))<0`, a `min` as each pair of
   its arguments, an `abs(u)` inside a comparison as `u` and `-u`), so each is
   read back to the surfaces it stands for. A surface is keyed by its residual
   up to a factor of a number and parameters, functions followed. Every one of
   the previous engine's surfaces must match a switch of the table, and every switch of the
   table that the previous engine has no surface for must have a reason. A switch found only
   in an event's trigger is counted apart: the previous engine roots on the trigger as a
   whole, and the pass's own walk finds the switches in it. The keys are the
   pass's own polynomials, so this check shows that no surface of the previous engine's is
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
   - no switch listed as a bend may have a right-hand side that jumps across
     its surface. This is the contract's own reading of a jump ("where the
     right-hand side jumps"), read with no help from the pass. For each bend
     that the system reads, that a run can cross, and whose surface is a zero
     of its residual, the same walks go to each sign change of the residual,
     bisect it to rounding, and read every species' derivative
     (`compute_derivs`) on either side: each one's change must shrink with
     the bracket. It is read at the model's parameters and, in a clone, at
     two draws of them, each parameter that is not derived moved by a random
     factor (`exp(N(0, 0.5))`; one at 0 is set between 0.05 and 0.25). A
     kind is the form's in general, and the draws see what the model's own
     values hide: `if(Xo > d, Xo - d + a, b)` with a = b is continuous at
     the model's values and jumps at the draws. A step that comes only where
     a parameter takes one value, as `if(Xo > c, (Xo - c)/(Xo + c), 0)`
     steps only where c is 0, is the model's singularity, which the table
     does not read, and no draw looks for one. A crossing
     where a switch listed as a jump changes side too (a surface the two
     share, or a `floor` in the residual), or where a jump's residual is read
     on one side only, is that jump's, and is not read; the run counts them.

   And every one of the previous engine's unit-rate counters must be a clock of the table.
   These checks share nothing with the pass but its parser and its residuals.
   They are one-sided. A surface the walk does not reach (a narrow band the
   half-decade grid steps over), and a jump that shows only at states the
   walks do not pass through, are unchecked, not passed. A jump less than
   1e-9 of the branches' size reads as continuous. The kind probe's walks
   move species off 0 and parameters not at all. The rate check draws the
   parameters; a jump that comes only where they take one value (c = 2d),
   or where a start takes one value, is a singularity or a coincidence,
   which the table does not read. The walk reads a change of
   branch only where the residual changes sign: not at a domain edge, where
   it stops being a
   number (`sqrt(X - k)` below k), nor across `atan2`'s cut, where it jumps.
   A kink (`max`, `min`, `abs`, `clamp`, `iclamp`) has no branches for the
   kind probe to read; the rate check alone reads one listed as a bend. The
   rate check reads only what the right-hand side reads, so a bend that only
   an observable or an event trigger reads, one on parameters only, and one
   whose surfaces are integers or a table's knots are not read by it. Two
   draws of the parameters are a sample, not every value. Only the tests
   stand behind the pass's rules where the walks do not reach.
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
  surface of the previous engine's that the table does not hold in 34 of the 49 files in
  `rr_parity/models` that hold a `floor` or a `ceiling` and load, such as
  BIOMD0000000214's `floor(time()/24)`. In 8 of the other 15 every `floor` sits
  inside a comparison, which the previous engine roots on through it, or in an expression no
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
  reaction makes is listed as one at rate 0; and one of the previous engine's unit-rate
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
- **The rate check.** A network written for the test holds, each in a rate
  law, a bend (`max(0, Xo - c)*Yo`), `abs(Xo - k)/(Xo - k)`, and
  `if(Xo > d, Xo - d + a, b)` with a = b = 1. As the pass lists them, nothing
  is caught, at the model's parameters or at the draws. With
  `abs(Xo - k)/(Xo - k)` listed as a bend, the check finds the rates jumping
  at both; with the `if` listed as a bend, at the draws only, and the kind
  probe, which reads at the model's parameters, does not catch it. A bend
  read at a continuous crossing and then at one that jumps is caught. In the
  engine checks' network, as the pass builds its table, crossings a bend
  shares with a listed jump are set aside, and none is blamed
  (`test_the_rate_check_catches_a_bend_whose_right_hand_side_jumps`,
  `test_the_rate_check_keeps_a_bend_s_worst_crossing`). Run before the
  seventh review's fixes, the check found no bend in the corpus whose
  rates jump; the bends that review found (`abs(Xo - k)/(Xo - k)` and its
  kin) are in no model on hand. Run at d0aa3e5a, with two more draws, one
  of 0s and one of -1, 0 and 1, that the check has since dropped, it found
  three. The q-learning model's `max_q` steps on its surface where temp is
  0, as its choice of action is a logistic in `(Q1 - Q2)/temp`: the model's
  singularity, which the table now reads as a bend (e56d786d). The other
  two, BIOMD0000000474's `R16f` and `R17f` at the draw of -1, 0 and 1,
  were read wrong: each is `V*k*A*V*max(P*V - b, 0)/V`, continuous for
  every value of V, k and b. The surface lay a hair from the walk's base,
  and the wide bracket ended there, where many species are 0 and a rate
  that is 1.7e27 at the bracket's other end is 0. The oracle now reads the
  far change at a centered bracket too (c6cdae87).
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
    checked, the previous engine's counters not checked, the species lines not walked, a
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
  - The seventh review's fixes and the rate check, 41 changes. In the pass,
    32: what reads a bend never read, or always read as continuous; its sides
    not required to be finite; its value read as one side or the other, not
    as itself; the terms that hold it not read, or every term read; the
    operations with a pole at 0 that read it not read, read on one part of
    the surface only, or `atan2` not refused; the value never set aside, or
    not cleared after; its copies not found, found by their key alone, not
    followed into the model's functions, or given a side at the node only; a
    divisor that holds it not shown not 0 with a side put in, shown with one
    side only, or the rest of the proof run all the same; a power of a sum, a
    power's sign, or a subtree kept whole when a side is put in; the value
    read as reading anything, or as smooth; built-ins of numbers not worked
    out, a 0 kept as a term, or `ln` not worked out; and a power read as
    finite where its base is for any exponent, for none, for those above 0
    only, or not for `^` or not for `pow`. In the oracle, 9: the rate check
    not run; no draws, or draws not moved; a crossing beside a jump read, or
    one where the right-hand side is not read counted beside a jump; no
    jumps listed; a bend's verdict kept from its first crossing; a jump not
    reported; and the ends near the surface read as the wide ones.
  - The eighth review's fixes, 29 changes. In the pass, 24: any quantity of
    parameters read as not 0, or a number not 0 read as one that may be; a
    quantity of parameters alone read as not 0 in a proof; a part solved for
    a name whose coefficient may be 0; a coefficient's parameters kept in
    its key, or every group of it required not 0; a quantity of parameters
    alone read as an edge; two surfaces that differ by a factor read as two,
    or keyed with their parameters left out; a clock read apart from time; a
    jump's condition not read for the bends it holds, its integers read as
    zeros, read with one side of the bend only, on any one part of the
    surface, once and not again, with a surface of parameters alone read as
    a jump, with a bend's condition read too, or a bend with no side values
    read as held; a condition's residual not read as what holds a bend; a
    bend's sides read as apart where they are the same, or always the same;
    and a linear table always a bend, or its index's poles or edges not
    read. In the oracle, 5: no draws at special values; the draw of 0s with
    no 0; the draw of -1, 0 and 1 moved by a factor instead; the draws not
    moved; and only the draws by a random factor.
  - The pole rule, 116 changes. In the pass, 113: the rule not run, or run
    on bends of parameters alone; the poles in a switch's own residual not
    read, read where shown not 0, for positive powers or species too, or
    with every term; one root's bends only; a step read on any part of the
    surface, or a pole read nowhere skipped; a comparison's or a condition's
    pole not excused; no cover, a cover by any key or by a pole not sure, or
    what a pole carries read past what takes it in; the numerator, a body's
    exits, what a body takes in, a root's bodies, the loud bodies or the
    tables not read; a covered pole read all the same; exits kept only where
    a row is left or the pole is infinite away from its surfaces, or read as
    sure though not held; a pole of parameters read as not infinite away
    from its surfaces; a state pole not read, read as sure or as infinite
    away from its surface, keyed as a parameter's, read for odd powers only
    or every power, or for divisions not or every pole; what reads parameters
    alone not read, read into conditions, read at any leaf, or not followed
    into functions; a sign not read through a negation, a product not split,
    none read as never negative, an even power or a parameter read as
    signed; each operation's table of sides changed (a flipped side or a
    lost sign keeping plus, `exp` taking both to minus or keeping minus or
    some, `min` taking both to plus, a finite or 0 operation's sides read as
    none or as a step, a base's or an exponent's sides dropped or kept, a
    side made finite read as a step); the walk always or never grown; a
    masked side read as both, its value dropped, or a value not finite
    kept; an `if`'s branches always stepping, a masked side always or never
    stepping or matching where it has no value, a finite side matched at
    any value or none, or its value kept; the steps not kept; an `if` read
    as sure, or its other branch never, always or for species read as 0; a
    negation or a subtraction kept, or its value not negated; a sum's
    subtrahend added, or its shift dropped; a 0 factor read, a factor's sign
    ignored, a divisor multiplied, a value not scaled, or the factors not
    added; a folded node read as finite; a divisor's swap on any finite
    value, never, or from both sides, or its value kept away; `exp`'s and
    `expm1`'s limits wrong, or the value not carried; `max` and `min`
    swapped; a table read as not finite; a base of 0 to an exponent read as
    positive; an exponent's limit wrong, its added value dropped, or added
    as some, or nothing added; an unknown node read as finite; a pole joined
    to another not set off, or set off without away; both sides taken in
    read as one finite value; a pick read as unknown, or the pole's value
    not read; and a value of any kind read as finite. In the oracle, 3: the
    far change read at the wide bracket only, at the centered one only, or
    at the centered one whatever the residual's signs there.
  - What reads a linear table, 15 changes: a table's readers never read,
    or a table always made a jump; the values at its knots not read, or
    not given by a loaded model; a 0 at a knot kept as a term; a knot's
    surface read at 0, or with its sign flipped; a knot of parameters alone
    read as a jump by the readers, or by a condition; a term infinite on a
    knot not read; the readers' continuity not read, or read at the first
    knot only; and a jump's condition that reads a table not read, always
    held, or never held.
  - The ninth review's fixes and the three commits after them, 68 changes:
    a power past a double's range raising, or one not finite kept; a node
    ExprTk folds to NaN read as folded away; a built-in of numbers alone not
    read as a parameter; a factor of parameters, or a negative power of
    what may be 0, never a pole; a negative power, a division, a power a
    parameter sets, `root`'s degree, or `cot` and its kin read as finite for
    every value of the parameters, or a comparison read as not; only
    parameters read as held where a quantity may be 0, a quantity never 0
    read as shown not 0, or no factor read as one that may be; an inverse
    power not read as never 0; a power's base, a built-in 0 at 0 or at 1, a
    switched value, or a power of a sum never 0; a pole's argument not read
    for a power a parameter sets, for `cot` and its kin, or for `root`'s
    degree; a numerator's flat surfaces not read; a branch that takes a
    pole in to one value always stepping, a flat one stepping, the other
    branch matched at any of its leaves, or an `if` in it read as a leaf; a
    value taken in still growing the walk; a body read as loud wherever its
    pole is held, or never; a finite operation keeping a flat side, a value
    made 0 on both sides read as a step, or a value the same on both sides
    stepping where an ancestor folds it away; a quantity never or always
    read as held, a held factor or time at one time not read as a
    coefficient, or time read at one time never, wherever held, always, or
    not where what a surface reads is unknown; a species never held, held
    though it moves, or held though it steps; a step's need not read, read
    with all that moves at once, or dropped; no step exempt for reading
    nothing the bend reads, or one exempt though a run may tie what it
    reads to what the bend reads; ties not read, a clock's not read, a
    species the engine holds fixed tied, a live volume not read, or none; a
    clock at rate 0 read as a constant, as time where read, or as moving
    with time; an even power not read as not below 0, or a sum read as
    positive with no term above 0; a negated quantity not read as not 0;
    `atan2` never or always a step with no comparison, a quotient never
    one, or a comparison not excused from one; and poles not sure carried.
  - The reading in general (e56d786d) and the fixes of the tenth and
    eleventh reviews, 59 changes. In the pass, 58, over the rules for a step
    that lies on a bend's surface and one read apart from every bend; a
    value put in on a part of a surface; a choice's sides; the signs of
    constants; powers past a double's range; keys; functions read as loud;
    what passes an infinite value on; drawn values and exact forms; calls to
    a function the model does not define; the poles of `tan`, `sec` and
    `tgamma`; kinks; folds; a table's knots; and the bound on step readings.
    In the oracle, 1: no drawn parameters.
  - The rules for what drawn values cannot speak for (fe72ec8f, 23a721a8,
    bbb8db19), 46 changes, with the 16 of the fourteenth set that survived
    it: `abs`, `hypot`, `floor` or `atan2` drawn; a factor to an even power,
    a power of a sum, or a subtree kept whole not read as one that may be a
    square; a log, `logn`'s base, `log1p`, `acos`, `asin`, `acosh` or
    `atanh` drawn at its branch point, read at one of two, or with no shift
    to the point; `atan` or `asinh` drawn where its argument may pass
    infinity, a negative power or a subtree kept whole not read as one that
    may, or a sum shown above 0 not excused; no root read for its zeros, or
    a leaf that is not drawn read as drawn; any kink drawn, or the rest of a
    product not read; no more draws; a call's side held, or its first other
    factor only read; a step read beside the first bend only, beside none,
    or beside every one; no bend read; a root's base never left undrawn, a
    sum drawn, factors of either sign not counted, counted from three, or
    counted with those above 0, or its factors not read; a root of a subtree
    kept whole drawn, or no root read; a power spread over a product of
    factors of either sign, kept whole only for three, or spread over a sum
    beside a factor to an odd power or to an even one, or kept whole beside
    an even one always; and a negative odd power read as not odd.
  - The twelfth review's fixes (332a32d2), 24 changes, with two more for
    the check that replaced two of them (0404f6fc): a pole a run crosses
    never read as one, a root, a power that is not whole or one below 1, or
    a function's body not read for one, or the mark not used where a pole
    is set aside; `asinh` keeping a pole's value; a power whose exponent is
    no number never or always a pole; an exponent read only where written
    as a number, or one worked out as 0 read as no number; `root`'s step
    where its degree changes sign dropped, read with no numerator, or read
    as one a run crosses; a degree that is no number never a pole, or not
    read as crossed; an odd degree not read as crossed; `logn`'s pole
    dropped, read with no numerator, or read where its base is 0; a base to
    a power that is no number not read, read as finite or as not 0 only, or
    read where the exponent is a number too; and a divisor's or a base's
    proof read for finite only.
  - The thirteenth review's fixes (296b5867), 18 changes: a factor free of
    a surface read as finite as before, a constant one always, a name to a
    negative power always, one to a negative power or each argument a pole
    is at not drawn, or the arguments of one not read for finite; a power
    of a sum always finite; cot and its kin never or always finite, or
    tgamma read where tan is infinite; atanh never or always finite; a pole
    of cot and its kin never read as one a run crosses; a table's index not
    followed for one; a sum's other term not read, or read as not 0 where
    it need only be finite, or `sum`'s other terms not read; and a residual
    of 0 read for its components.
  - The fourteenth review's fix (fd7adeaf), 4 changes: `atan2`'s first
    argument read across the cut only, at the origin only, or everywhere;
    and the second argument read for finite only, not for not 0.
  - Keys ordered by a digest (9bd7263e), 7 changes: numbers written as
    they are, so that `1` and `1.0` part; every number that is not a whole
    one written in hexadecimal, so that whole ones part too; `<` true for
    keys with one digest; a key's digest blind to the keys it holds; the
    digests of keys within taken by recursing; keys with one digest taken
    as equal; and `!=` left to the tuples.

  In the first eight sets, the tests fail under each but three. One is the
  rule that a `%`'s divisor be shown not 0 for the `%` to be finite:
  dropping it changes only forms such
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

  In the ninth set, two survived at first and are now caught: `ln` not worked
  out, and a bend's verdict kept from its first crossing. Seven survive, and
  none changes a verdict the tests or the corpus can reach. The value not
  cleared after use: each use sets its own, so a stale one is never read. A
  divisor shown not 0 with one side put in, not either: the two sides are
  equal on the surface, and no form was found where one can be shown and the
  other cannot. The rest of the proof run after the sides fail: the value is
  never smooth, so the rest is never shown free of it. A power's sign dropped
  when a side is put in: it changes only where the side's value is not a
  number. `atan2` not refused: its own argument is asked to be not 0 right
  after, which refuses the same forms. A pole shown away on one part of the
  surface only: in every form tried, the rule for an infinite value, or for
  a power of a sum, refuses first. And in the oracle, a crossing where the
  right-hand side is not read counted beside a jump, which moves a count,
  not a verdict.

  In the tenth set, ten survived at first. Seven are now caught, by tests
  added since: a coefficient's parameters kept in its key, a quantity of
  parameters alone read as an edge, the two ways of keying surfaces, a
  condition read on any one part, or with a surface of parameters alone
  read as a jump, and the condition read once, which
  `max(max(X - c, 0), (X - c)*Y)` read by `if(1 + (X - c)*f0 > 0, 1, 0)`
  catches: the outer `max` is made a jump, and only reading it again finds
  that its residual is 0 on all of the inner one's surface. Three survive.
  A condition read with one side of the bend only: a bend's sides are
  equal on its surface, so the residual with one put in is the residual
  with the other. A bend with no side values read as held: none comes, as
  a comparison is a bend only where it decides an `if`, whose branches are
  its sides, and no form in the tests reaches that line. And a condition's
  residual not read as what holds a bend: where a comparison is a jump,
  the expression that holds it reads the same values, and where it is a
  bend, holding the bend holds the `if`, which is continuous there. The
  one form found where it changes a kind is `if(abs(X - c)/(X - c) > 0, 1,
  1)`: with the change the `abs` is a bend, which it is, and the pass keeps
  the cautious reading, a jump.

  In the eleventh, the pole rule's, 44 survived at first. Tests added since
  catch 29 of them, and the gap they showed is fixed: a bend whose own residual
  holds a pole of parameters alone changes side where the terms that hold
  it do (ba8d3ccf). Fifteen survive, and none changes a kind the tests or
  the corpus can reach. Nine change nothing. The cover reads what a pole
  carries only for poles that are sure, so carrying it for the others too
  is never read. An `if` branch's value kept is a store no reader reads. A
  state pole's key never equals a parameter's, so an `if`'s other branch
  read as 0 for species is never matched. `x^0` is folded to 1 before the
  table for a base of 0 is reached. A state pole read as infinite off its
  surface is carried further up but makes no step, as a step comes only
  from its surface's rows. A pole joined to another carries the same path
  with or without the mark. A value not finite kept, and a value of any
  kind read as finite, matter only where a model writes a number that is
  not finite. And reading a species' poles in a switch's own residual adds
  nothing, as a species pole's surface is already one of the residual's.
  Three give the same kinds by another rule (`_readers_held`): a cover by
  a pole not sure, exits read as sure though not held, and a state pole
  read as sure. And three are sound but less cautious, and the cautious
  code is kept: a masked side matching where it has no value, an `if`'s
  other branch read as 0 for any quantity, and a 0 factor read as making
  the product 0, where 0 times an infinite value is NaN.

  In the twelfth, a linear table's readers', two survived at first. A test
  added since catches a knot of parameters alone read as a jump by a
  condition. The other changes nothing: a 0 at a knot kept as the number 0
  rather than as no term, which every rule reads as 0.

  In the thirteenth, the ninth review's, fourteen survived at first. A test
  added since catches a branch's value the same on both sides dropped where
  the branch is flat, and the mutant that read every exit as loud led to
  the fix for a function that takes its pole in (c1dddd14); the two that
  replace it are caught. Twelve survive, and none changes a kind on the
  1,692 forms built from the tests, each read with its species free and
  held, or over the corpus. One changes nothing, as in the eleventh: what a
  pole carries worked out for poles that are not sure, which is never read.
  One matters only where a model writes a number that is not finite: a power
  of numbers is past a double's range only where one of them is. For the
  other ten, no form on hand reads differently, and the code is kept as the
  reading the contract asks for.

  In the fourteenth, nineteen survived at first. Tests added since catch
  six: a multiplication passing an infinite value on, a constant or a draw
  that is no number passing, every draw above 0, and a table's crossing not
  read or its knots read at 0 only. Thirteen survive. Three only make the
  pass more cautious: two read a constant's sign as one that may change,
  which adds sides to read, and one draws an exact quantity too, which can
  only take a proof away. Two matter only where a model writes a number
  that is not finite, as in the thirteenth. One reads a value put into a
  `delay`, and one a call to a function the model does not define, neither
  of which a loader writes yet. For the other six, no form on hand reads differently, and the
  code is kept as the reading the contract asks for.

  In the fifteenth, of the 46 new changes, eight survived at first. Tests
  added since catch two: a factor to an even power not read as one that
  may be a square (`sqrt(c^2*d) + c*sqrt(d)` is 0 wherever c is below 0
  and d above, which none of the first four draws reaches), and a negative
  odd power read as not odd. Two only make the pass more cautious: steps
  kept where no bend is near, and a root of a sum kept whole beside every
  factor to an even power. One changes nothing: a quantity that holds a
  `floor` holds a step, so it is never shown not 0 and never drawn. For
  three, no form tried reads differently: `acos` read at one of its branch
  points only, and `atanh` and `asinh` drawn. The ten of the fourteenth
  that the set carries survive as they did there.

  In the sixteenth, ten survived at first. Tests added since catch six: a
  root in a function's body not read, an exponent shown above 0 read as a
  pole all the same, one worked out as 0 read as no number, `root`'s and
  `logn`'s steps read with no numerator, and a degree that is no number
  not read as one a run may cross. Each new case was worked out by hand:
  `root(1 + abs(X - c), X - c)` is 1/e below c and e above, and
  `logn(1 + abs(X - c), X/c)` is -c below c and c above. One more was a
  base's second check for finite, which never decided anything, as being
  shown not 0 already needs it shown finite. It is gone (0404f6fc), and
  the two changes made to what replaced it are caught. Three survive. A
  base read with a number exponent too changes nothing, as a number has no
  sign surfaces. And a power that is not whole, or one below 1, not read as
  a pole a run may cross: these read wide on purpose, and no form found
  reads differently. ExprTk gives no number for such a power of a value
  below 0, so a pole of order below 1 written with one needs `abs` or an
  even power under it, beside a factor or a divisor that is 0 there, and
  the reader of steps with no comparison already sees that.

  In the seventeenth, five survived at first. Tests added since catch two:
  a power of a sum read as finite without its sum read
  (`sqrt(1 + 1/(abs(k) - k))` is infinite for each k above 0), and `atanh`
  read as finite wherever its argument is (`atanh(1 - abs(k) + k)` is too).
  Three survive. A name to a negative power read as finite changes nothing,
  as a name that stands for no function or derived parameter is 0 at single
  values only. The arguments of a factor not read for finite change nothing
  either: each built-in whose pole is read asks its arguments finite again,
  and the reciprocal of a sum that is infinite is 0. And `tgamma` read where
  tan is infinite: the two readings differ only where the argument is the
  same whole number over a region of values. The draws refuse such an
  argument where it holds `abs` or the like, and one written as a number
  below 0 makes no number, not a step.

  In the eighteenth, the tests fail under each change but one: `atan2`'s
  second argument read for finite only. It changes nothing, as a quantity
  shown above 0 wherever it is finite is not 0 where it is shown finite.

  In the nineteenth, two survived at first. A test added since catches keys
  with one digest taken as equal: two NaNs give one digest but are not equal
  unless they are one object, and keys holding them are now held to the
  tuples' answer. `!=` left to the tuples survives and changes nothing: a
  tuple's `!=` asks its items `==`, and a key within answers with its own,
  so it gives the same answer, walking only the key's own terms.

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
of them takes four to seven minutes on six workers (245 s at 362f7268, on
a machine with little else running). The slowest table takes 1.5 s, and the
slowest engine checks 1.1 s.

## The last run

At fd7adeaf, 2026-12-06.
3,870 files, each once by content. 3,832 loaded; the engine refused the other
38, 34 SBML models and four networks, as in the expression tree's run.

| | |
|---|---|
| tables that failed to build | 0 |
| models with switches | 1,009 |
| switches | 8,685 |
| surfaces they cross on | 4,325 |
| ... jumps / bends | 8,001 / 684 |
| ... reading parameters only / time / a clock / the state | 1,063 / 2,951 / 3,439 / 1,232 |
| counter clocks (contract D7) | 18,608, 3,251 of them made by a reaction |
| switches reading a delayed value | 0 |
| surfaces of the previous engine's code | 4,257 |
| ... that the table does not hold | 0 |
| ... that could not be read back | 0 |
| switches of the table that the previous engine has no surface for, without a reason | 0 |

Most counter clocks are species that no reaction changes, or that the engine
holds fixed, which are clocks at rate 0. No model on hand reads a delayed value
in a condition: no loader makes one yet (#525, #505).

Against the run at 362f7268, counted per file, 67 switches in 31 files are
bends here that were jumps there, and 28 in 18 files the other way; no mark
changed. Most of the first come from reading each kind for the form in
general (e56d786d): a step that comes only where a parameter takes one value
is the model's singularity, not a switch. So the q-learning network's 9 in
each of its two copies, whose choice of action steps only where temp is 0,
are bends, as are 16 in cs_hash_function and 2 in each copy of
BIOMD0000000075 and BIOMD0000000161. Most of the second come from the
ninth review's fixes (cc37328e), as MODEL0478740924's 5 and
MODEL1006230121's 3; from showing a quantity not 0 only where drawn values
agree (6116b23b), as the SIR networks' clock switches; from branch points
that drawn values cannot speak for (23a721a8), as Tessi's; and from the
rule that a root of a product of factors of either sign is not drawn
(bbb8db19), which costs 9 Hill-type ratios in m_39ec0edc, BIOMD0000000429,
BIOMD0000000613 and BIOMD0000000636, counting both copies of each BioModel.
For each, the pass cannot show the right-hand side continuous in general,
and lists the safe reading. The twelfth to fourteenth reviews' fixes
(332a32d2, 0404f6fc, 296b5867, fd7adeaf) change no table, and neither does
ordering polynomials' keys by a digest (9bd7263e): a run at that commit lists
the same table for every file.

### What the engine found

| | |
|---|---|
| switches whose reading was checked (parameters only, time or a clock) | 6,553 |
| ... that moved where their reading says they cannot | 0 |
| ... unchecked: the residual not finite at the probe's states | 5 |
| switches on the state that moved at the probe's points | 1,129 of 1,228 |
| clocks checked | 18,608 |
| ... whose rate was not one number, or not 0 at rate 0 | 0 |
| the previous engine's unit-rate counters that are no clock of the table | 0 |
| comparisons listed as bends, probed | 427: 427 continuous |
| ... whose `if` jumps | 0 |
| comparisons listed as jumps, probed (at most 40 a model) | 2,788: 2,114 jump, 433 continuous, 82 unclear, 159 unchecked |
| bends the rate check reads, at the model's parameters | 510: 481 continuous, 29 unchecked |
| ... at two draws of the parameters | 1,020: 954 continuous, 66 unchecked |
| ... whose right-hand side jumps | 0 |
| crossings beside a listed jump, not read | 438 |

That most state switches move shows the probe moves what a run moves. A jump
found continuous at the model's own parameters is the safe reading: the pass
lists a jump wherever it cannot show the `if` continuous in general. An
`unclear` change shrinks with the bracket, but slower than a continuous one
with a slope does; `unchecked` means the walk found no sign change that is a
zero or a pole of the residual, or, for the rate check, none where the
rates are finite.

### What each switch reads, by the list of the previous engine's that holds it

| reads | the previous engine's list | switches |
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
3,178 clock switches the previous engine stops at as time are its unit-rate counters
(`_structurally_unit_rate`). The 141 + 2 it roots on as state read clocks at
rate 0 (119), such as an input no reaction changes, or at another constant rate
(24), such as `tics` made at `tics_per_second`; contract D7 schedules those
instead. Of the 98 on registered conditions, 85 read clocks at rate 0, most of
them species that events set; nine read clocks at another rate; and four read
counters at rate 1 that events set (MODEL1508170000). The 40 that read
parameters only are comparisons of parameters in SBML event triggers, such as
GemcitabineCorrected's `Cycle_Int < 0`, which the loader registers. The engine
checks every one of these readings.

### The table's switches that the previous engine has no surface for

| reason | switches |
|---|---|
| it reads parameters only, so no run crosses it | 1,021 |
| no rate law reads it (an observable's function, or one nothing reads) | 151 |
| it is inside another switch's condition, as `floor(time()/24)` in `floor(time()/24) > 3`, which the previous engine writes the outer comparison through | 71 |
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
