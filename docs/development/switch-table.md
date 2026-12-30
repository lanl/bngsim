---
summary: "For contributors: the switch table, a pass over the expression tree that lists every comparison and kink of a model, with its root function, its sides, whether it jumps or bends, what it reads, and contract D8's marks; what it decides and leaves, and how it is checked against the previous engine's code and the discontinuity suite (#1922)."
---

# The switch table

`bngsim._switch_table` lists every switch of a model, read off the expression
tree (#1922, phase 2.5 of [#1781](https://github.com/lanl/bngsim/issues/1781)).
#1781's engine gives each switch a branch variable, held between crossings and
flipped only where a crossing is located; this is the list those variables are
for. **Nothing reads it yet.** Phase 3 does: #2050 schedules the time and clock
switches, and #2051 makes every evaluation read a branch vector.

```python
from pathlib import Path

import bngsim
from bngsim._switch_table import switch_table

# X is made at rate k once it is above c (a step), and at a rate that rises
# from 0 there (a bend).
Path("model.net").write_text(
    """\
begin parameters
    1 c  1.0
    2 k  0.5
end parameters
begin species
    1 X()  0
end species
begin functions
    1 on()     if(Xo > c, k, 0)
    2 above()  max(0, Xo - c)
end functions
begin reactions
    1 0 1 on
    2 0 1 above
end reactions
begin groups
    1 Xo 1
end groups
""",
    encoding="utf-8",
)
model = bngsim.Model.from_net("model.net")

table = switch_table(model)      # a bngsim.Model, or its core
for s in table:                  # one Switch per comparison or kink
    print(s)
# Switch(0, function 'on', compare 'Xo-c' >, jump, reads state)
# Switch(1, function 'above', max '-(Xo-c)' >=, bend, reads state)
[s.kind for s in table]          # ['jump', 'bend']
table.clocks                     # (): contract D7's counter clocks, none here
table.marks                      # (): contract D8's marks, none here
table.unresolved                 # names read that the model does not declare
```

`read_switches(ModelText(...))` reads a model given as text, which is how the
tests write theirs; `ModelText.of(model)` reads a loaded one.

## What it lists

One entry per comparison or kink, wherever an expression the engine holds has
one: a function body, a derived parameter, an event's trigger, assignment, delay
or priority, and an algebraic equation (which no loader makes yet: #2032,
#2033). `where` and `owner` say which expression, and `path` the node's place in
it, as child indices from the root.

Each switch's condition is a root function g, its `residual`, a tree of the
expression's own names, oriented so that its first side holds where g > 0;
`holds` says whether at g = 0 too.

| written | switches | residual g | first side holds | surfaces | kind |
|---|---|---|---|---|---|
| `a > b`, `a >= b` | 1 | a − b | `>`, `>=` | g = 0 | a jump, or a bend where the `if` it decides is continuous |
| `a < b`, `a <= b` | 1 | b − a | `>`, `>=` | g = 0 | as above |
| `a == b`, `a != b`, `equal`, `not_equal` | 1 | a − b | `==`, `!=` | g = 0 | as above |
| a value read as a truth value, as in `if(x, 1, 2)` | 1 | x | `!=` | g = 0 | as above |
| an event's trigger that is a value by itself, as in `at (w)` | 1 | w - 0.5 | `>` | g > 0 | as above |
| `max(a₁, …, aₙ)`, `min(…)` | n − 1, a left fold | max: the larger of the first k against the next; min: the next against the smaller | `>=` | g = 0 | a bend, but see below |
| `abs(u)` | 1 | u | `>=` | g = 0 | a bend, but see below |
| `sgn(u)`, `sign(u)` | 1 | u | `>` | g = 0 | a jump |
| `floor`, `ceil`, `trunc`, `frac` | 1 | u | | each integer of g | a jump |
| `round`, `rint` | 1 | u | | each half-integer | a jump |
| `roundn(a, b)` | 1 | a·10^b | | each half-integer | a jump |
| `mod(a, b)`, `a % b` | 1 | a/b | | each integer | a jump |
| `clamp(lo, v, hi)` | 2 | v − lo, hi − v | `>=` | g = 0 | bends, but see below |
| `iclamp(lo, v, hi)` | 3 | v − lo, hi − v, lo + hi − 2v | `>`, `>`, `>=` | g = 0 | a bend at either bound, but see below; a jump from lo to hi at their midpoint |
| `inrange(lo, v, hi)` | 2 | v − lo, hi − v | `>=` | g = 0 | as a comparison |
| a table function, `tfun(…)` or `tfun_<name>()` | 1 | its index | | each knot | a jump (`step`); a bend (`linear`), but see below |

`==` and `!=` compare exactly. `equal` and `not_equal` compare within ExprTk's
tolerance, 10⁻¹⁰ times the larger of 1 and the two values: a thin band about
g = 0, which the table lists as that surface.

A comparison inside a logical condition is a switch of its own, and so is each
comparison or kink inside another switch's condition: `floor(X) > 2` is two.
`sides` holds what the switched node is worth on either side, where it has two
(a comparison's 1 and 0, `max(a, b)`'s a and b, `abs(u)`'s u and −u).

A comparison can also turn where one of its sides stops being a number: `sqrt(X - c) < 2`
is false below c, where a NaN compares false, and turns at c with no zero of its residual.
`in_domain` writes such a comparison with its edge, `X - c >= 0 and sqrt(X - c) < 2`,
before the pass reads the model, so that the edge is a switch of its own (#2060). It does
this for `sqrt`, the logarithms and powers whose argument is written so that it may be
negative. A sum or a product of concentrations is not.

Not listed: the smooth pulses of #1286, which flip no branch, and `atan2`'s cut
(a jump of 2π where its first argument crosses 0 with its second below 0), which
is no comparison or kink of the text. The table names in `atan2_cut` a function of the
rates that may cross it, and the held engine refuses that model's sensitivity runs (#2489). A
comparison or a kink that reads `atan2` is listed, and read as a jump: its residual jumps at the cut.

## Jump or bend

A jump steps across its surface. A bend is continuous across it wherever the
model's expressions are finite: a bend or a singularity, read for the form in
general (see "In general" below). A kink is a bend, unless it can change side at a pole or an edge (below), or
is a clamp whose bounds may cross. `clamp(lo, v, hi)` with hi below lo is lo
for v below lo and hi above it; at v = hi it is lo on both sides. So its first
switch is a bend only where hi − lo is 0 or is shown above 0, as a sum is
(below): `clamp(0, X, 1)` and `clamp(c, X, c + 1)` are bends, `clamp(c, X, d)`
is a jump then a bend. A comparison is a bend only where every expression it decides is continuous across its surface: the `if` it decides has two branches whose
difference is 0 on all of g = 0. The pass shows that from the expression,
writing both as polynomials over the model's names, functions and derived
parameters followed. Anything it cannot show is a jump.

- **The surface's parts.** g is m·g′, m the product every term of g holds. Each
  factor of m, and g′ where it is a sum, is a part of the surface: `X*Y > 0` has
  two, X = 0 and Y = 0, and the difference must be 0 on both.
- **Poles.** g can change sign through a pole as well as a zero, and the `if`
  switches there too: `1 - c/X` at X = 0, where `if(1 - c/X > 0, X - c, 0)`
  jumps by c. So where g holds a factor to a negative power that may be 0, the
  difference must be 0 on that factor's zero set as on a part, and g may hold
  no factor that may be infinite (a log, a `tan`, a power a parameter sets).
  A kink changes side there too, and its value jumps: `max(-c, tanh(1/(X - k)))`
  is −c below k and 1 above, and `tanh(max(0, 1/(X - k)))` is 0 below k and 1
  above. Its sides differ by g, which is not 0 at a pole, so a kink whose
  residual may have one is a jump, as the `if` it stands for would be:
  `max(0, k*X/(c + X) - d)` at X = −c, but not `max(0, k*X/(1 + exp(X)) - d)`.
- **Edges.** g can also stop being a number. Past the 0 of a root's argument,
  a power's base where the power may not be whole, a log's (and `logn(x, b)`'s
  base b, as it is log(x)/log(b)), or the bounds of `acos`, `asin`, `acosh` and
  `atanh`, g is not a number, a comparison of it
  is false (`!=` true), and the `if` can switch there as at a surface.
  `X^0.5 > c` with c < 0 holds at every X ≥ 0 and fails below, so
  `if(X^0.5 > c, X^0.5 - c, 0)` jumps by −c at X = 0.
  So where g reads such an operation, the difference must be 0 on its
  argument's zero set as on a part, unless that argument is shown not 0:
  `sqrt(1 + exp(X))` has no edge. A sum is shown not 0 where each term is a
  positive number times `exp`, `cosh`, a `max` above a positive number or an
  even power, and one term at least holds no even power. A name is not taken
  to be positive, so `sqrt(X^2 + 25)` has no edge, but a power of a sum is
  not read as a square, and `sqrt((X - d)^2 + 25)` has an edge all the same.
  A kink can change side there too. ExprTk's `max(a, b)` is `std::max`, which
  drops a b that is not a number, so `max(-c, sqrt(X - k))` is −c below k and
  0 at it; `min` and `clamp` drop one the same way. Their sides must meet at
  the edge, as an `if`'s branches must: `max(0, sqrt(X - k))` is a bend.
  `max(1, sqrt(X - k))` keeps 1 on both sides of the edge, but the pass does
  not read which side holds there, and lists a jump. Four or five arguments
  are taken in pairs, `max(max(a, b), max(c, d))`, which drops d with c; c's
  edge is in the residual of d's part too, so that part's sides must meet
  there as well. An `iclamp` reads a bound that is not a number as the far
  side of it (`iclamp(sqrt(X - k), X, d)` is d below k, for X below d), so one
  whose residual has an edge is a jump. `abs` passes a value that is not a
  number on, so it changes side at no edge.
- **What reads it.** A switch whose own value is continuous is still a jump
  where what reads it is not: `abs(X - c)/(X - c)` is −1 below c and 1 above,
  and `if(X > c, X - c, 0)/(X - c)` is 0 below and 1 above. So every
  expression that holds the switched node, in it or in a function or derived
  parameter it reads, is read as the `if` it stands for, the node's value on
  either side put in its place. Its two values must meet at the residual's
  poles and edges as an `if`'s branches must, and on the surface either their
  difference is shown 0 there, or the expression is shown continuous there as
  a function of the node's value, which is the same from either side. For
  that, the node's value is read as a factor of its own, never as either
  side, so a side that would fold a term away keeps it:
  `max(0, X - c)/(exp(X - c) - 1)` is 0 below c and near 1 just above it,
  though its lower side reads as 0. A copy of the node in the expression,
  the same text, is the same value: `max(0, X - c)^2/(k^2 + max(0, X - c)^2)`
  reads one value twice. Each term that holds the value must be shown
  finite on the surface, where the value is finite if a side is, and each
  division or log whose argument holds it must have that argument shown not
  0, as `X/X` is read as 1 but is not a number at X = 0 (a root is finite at
  0, and at most stops being a number past it). A quantity that holds the
  value is shown not 0 where it is with either side put in, as the sides are
  equal there. So `log(max(c, X))`, `Y/max(c, X)` and `1/(1 - max(0, X - c))`
  are bends, and so are `max(0, X - c)/X` and `max(0, X - c)*Y/(k + X)`, as
  X is c there, and c and k + c are read as not 0 (see "In general" below).
  Another switch in the expression is one factor, read as finite only where
  each of its values (an `if`'s branches, a kink's arguments) is shown
  finite, and each branch of an `if` and argument of a kink is read as an
  expression of its own: `if(Y > d, abs(X - c)/(X - c), 0)` makes the `abs` a
  jump. A term that does not hold the node is the same on both sides and is
  not read, unless it is shown infinite, or 0/0, on the surface:
  `abs(X - c) + 1/(X - c)` is a jump, as the rate that holds it jumps there.
  One that is infinite there inside the node is the node's own, read as its
  marks (below): `if(X > c, X - c + 1/(X - c), 1/(X - c))` is a bend marked on
  both sides. `tan(max(c, X))` is a jump, as a pole of tan is not shown away.
  A built-in of a number is that number: `max(0, X - c)/log(10)` is a bend,
  and `max(0, X - c)/sin(0)` is a jump. A rate that multiplies such an
  expression by what cancels its pole, as a BNGL rate law `kd*abs(A)/A` times
  A does, is still listed as a jump: the pass reads each expression on its
  own. A condition is read as such an expression too:
  `if(abs(X - c)/(X - c) > 0, 1, 0)` makes the `abs` a jump.
- **What a jump's condition reads.** A bend is held on its side for a while
  past its surface (G5), and so is what a condition that reads it says.
  `if(max(X - c, 0) > 0, 1, 0)` is 0 below c and 1 above, but with the `max`
  held at 0 past c it stays 0, and its jump is late. So a bend that the
  residual of a jump holds is a jump, unless that residual is shown not 0 on
  the bend's surface with either side put in: then it keeps its sign near the
  surface, whichever side is held. `if(abs(X - c) + 1 + exp(Y) > 0, 1, 0)`
  and `if(abs(X - c) > d, 1, 0)` keep their `abs` a bend, as d is read as not
  0 (see "In general" below); `if(abs(X - c) > 0, 1, 0)` does not.
  A jump at each integer or knot is not read so: `ceil(max(0, X - c))` is 0,
  an integer, on the surface, so its `max` is a jump. A bend made a jump here
  is read so in turn. A bend's own condition is not: its branches meet where
  it changes side, whatever value the bend inside it is held at.
- **A linear table.** A linear table is continuous in its index, which must
  not jump: its index may hold no pole, edge or factor that may be infinite,
  as a residual (above). `tfun([-1, 1], [0, 2], f0)` with f0 = `1/(X - c)`
  jumps from 2 to 0 as X passes c, and is a jump. What reads a linear table
  is read at each knot as what reads a bend is (above): the table's value is
  continuous there, but a quotient that takes its slope at a knot jumps.
  `tfun([-1, 0, 1], [0, 0, 2], X)/X` is 0 below 0 and 2 above, and is a
  jump. The table's value at the knot is put in where a quantity that holds
  it must be shown not 0, so `1/(1 + tfun([-1, 0, 1], [0, 0, 2], X))` is a
  bend; where the values are not given, it is not. A jump's condition that
  reads a linear table is read at each knot too, as one that reads a bend
  is: `if(tfun([-1, 0, 1], [0, 0, 2], X) > 0, 1, 0)` makes the table a
  jump.
- **A step no switch writes.** The right-hand side may step where no
  comparison or kink is written. `tanh(1/(X - c))` is -1 below c and 1
  above, as is `(X - c)/sqrt((X - c)^2)`, and `atan2(X - c, -1)` is -π below
  c and π above, across its cut; at its origin, `atan2(0, X - c)` is π below
  c and 0 above, and `atan2(X - c, exp(-1/(X - c)^2))` is -π/2 below c and
  π/2 above, as its second argument, above 0 wherever it is finite, tends to
  0 there. The table lists no switch for such a step, so a bend on
  whose surface one may lie stands for it, and is a jump:
  `if(X > c, X - c, 0) + tanh(1/(X - c))` is one, whichever rate holds the
  `tanh`, as the right-hand side, all of it, steps there. A step on no
  switch's surface (`tanh(1/(time() - d))` beside `if(X > c, X - c, 0)`) is
  no switch's kind to show. Nor is one whose surface reads no species, and
  not time, that the bend's surface reads, however it is written
  (`tanh(1/(Y + sqrt(Y^2 + d)))` beside `if(X > c, X - c, 0)`): a run
  crosses X = c where Y is at the step only by chance. That needs what
  each reads to be known: a function the model calls but does not define,
  called with an argument, may read anything, so `tanh(1/g(X))` beside
  `if(X > c, X - c, 0)` is a jump. Where the bend's
  surface holds a species, or time, at a value of parameters alone, each
  smooth function of it is read at that value: on X = c,
  `tanh(1/(X^k + d))` steps only where c^k + d is 0, a quantity of
  parameters alone, and `tanh(1/(exp(X - c) - 1))` steps on X = c, as
  exp(0) - 1 is 0. A delay reads a run's past, and is not read so. A pole
  steps so where what it divides by reads what a run moves and changes
  sign: a division, an odd power below 0, however its exponent is written
  (`-cos(0)` is -1), `cot` and `csc` where sin is 0, `tan` and `sec` where
  cos is 0, `tgamma` at each whole number not above 0, and `logn(x, b)`,
  which is `log(x)/log(b)`, where b is 1. A power whose exponent is no number
  may be an odd whole one below 0, as a run that crosses `(X - c)^k` with
  finite values beside it has a whole k, so it is read as one. So is
  `root(x, d)`, x to the power 1/d, which is infinite on one side of where
  d is 0 and 0 on the other: `tanh(root(k, X - c))` is 0 below c and 1
  above. A divisor that holds a choice is read as each of its sides, and
  a side that holds another choice as each of that one's:
  `Y/(1 + max(0, X - c))` may change sign only where 1 + X - c does, off
  X = c, so its `max` is a bend. A table whose values are given changes sign
  only at a knot where it is 0 or takes a sign its neighbour does not, and
  where it crosses 0 between two. A pole whose value reaches the right-hand
  side, its numerator shown not 0, and each factor it is multiplied by on
  the way shown not 0 too, is not finite beside its surface, and the run
  fails there: a rate `1/(X - c)` leaves `if(X > c, X - c, 0)` in another
  rate a bend, a bend or a singularity, as the right-hand side is not finite
  at X = c (in the same expression, it makes it a jump, by what reads it,
  above). One whose numerator, or a factor beside it, may be 0 with it may
  be finite on both sides, and is read as a step:
  `(1/(X - c))*sqrt((X - c)^2)` is -1 below c and 1 above. So is a pole a
  run crosses with finite values beside it, as it grows more slowly than
  1/(X - c): one whose divisor holds a root, or a power not shown a whole
  number at or above 1, and one `asinh` takes in, as it grows as a log.
  `1/root(X - c, 3)` is -1,000 a billionth below c and 1,000 a billionth
  above, and `asinh(1/(X - c))` -21 and 21.

  The pass reads a rate law as written, though a run multiplies a
  network's functional rate by its reactants. A rate law `k/sqrt(X^2)` on a reaction
  that consumes X gives a flux of k·X/abs(X), which steps on X = 0, and a
  run that consumes X at that rate takes X through 0. The pass reads the
  rate law, infinite on X = 0, so a bend on X = 0 beside it stays a bend.
  Such a rate law is the model's own singularity. Written with its kink,
  as `k/abs(X)`, it lists a jump on X = 0 of its own.

  A quotient steps where its numerator changes sign and its divisor is not
  shown not 0, as `(X - c)/sqrt((X - c)^2)` does; so does
  `tanh((X - c)/max(Y - d, 0))`, wherever Y is below d, as the divisor is
  0 there and (X - c)/0 takes X - c's sign. A product steps where a factor
  changes sign and the other factors are not shown finite:
  `(X - c)*((X - c)^2)^(-0.5)` is the same sign as the quotient. A factor
  changes sign where what it is does: a power whose exponent is no number
  where its base does, so `max(X, Y)^k/(1 - Y)` makes no step on X = Y, and
  a function or a derived parameter where its body does. A power steps
  where its exponent changes sign and its base is not shown finite and not
  0: `max(0, k)^(X - c)` is 1 below c and 0 above wherever k is below 0, as
  0 to a power below 0 is infinite. The divisor, or the
  other factors, are read with each choice they hold as each of its sides
  before a step is read: with f0 = `if(X > c, (c - X)*Y, 0)`, `d - f0` in
  `k*(0 - f0)/(d - f0)` is d on X = c from either side. A function
  the model calls with arguments but does not define is read as a step
  anywhere. The steps are read against the bends' surfaces in turn, a
  reading for each step and part of a surface that read the same; past
  50,000 readings in a model, a bend such a step may lie on is a jump,
  unread, so that a model's table is made in a time its size bounds. A log's
  argument and an even power below 0 are infinite with one sign on both
  sides, or not a number on one, so `if(X > c, X - c, 0) + exp(-1/(X -
  c)^2)` is a bend. What is read only as a condition makes no step of its
  own: it moves only where the comparison that reads it changes side. A
  quantity of parameters alone is read as not 0 (see "In general" below), so
  `tanh((X - c)/k)` makes no step, nor does one between its own switches'
  surfaces (`if(time() > d, k, n)`), which changes sign only where they jump.

  These readers see the spellings above, not every spelling. A step hidden
  by an identity the algebra does not see is not read, and a bend on its
  surface stays a bend. `(X/c)^(1/sqrt((X - c)^2))` is e^(-1/c) below c and
  e^(1/c) above, as its base passes 1 where its exponent is infinite.
  `logn(X/c, 1 + max(0, k))` divides by log(1) for each k below 0.
  `min(Y, (-2)^max(0, X - c))` drops the power where it is no number.
  `tanh(X/(X - c)^2 - c/(X - c)^2)` is `tanh(1/(X - c))`, and
  `exp(log(2*sqrt((X - c)^2) + X - c))/exp(0.5*log((X - c)^2))` is 1 below
  c and 3 above. Each holds a function that is infinite, or no number, on
  its surface or over a region of values, which a well-formed model's
  functions are not. No
  set of rules reads every spelling: whether an expression built from
  `exp`, `log` and `abs` is 0 everywhere cannot be decided in general. A
  step the pass misses is no worse off than one on no switch's surface:
  the table lists neither, and a run crosses it as the previous engine does. A
  bend is continuous as far as the pass can show, not more.
- **0 on a part.** A term holding a positive power of a factor that is 0 on the
  part is 0 there. The other terms must cancel where the part is solved for a
  factor it holds, every power of that factor in them a whole multiple of the
  one the part holds: `X^0.5 > c` is solved for X^0.5, and `1/p < 100` for 1/p.
  A part is not solved where that could divide by 0: `Y*X > c*Y` is 0 at Y = 0
  too.
- **Finite on a part.** Every other factor must be shown finite there, and a
  factor to a negative power shown not 0: a quantity of parameters alone (see
  "In general" below); a sum of positive terms, such as `1 + exp(-X)`; or a
  sum that, with the part solved, is not 0 as a polynomial in names free of
  the part (`X + Y` at X = c is `c + Y`, and `X*Y + 1` is `c*Y + 1`). A log,
  a division the polynomial could not take in, and a power a
  parameter sets are finite where their arguments are shown finite and not 0
  (a power a parameter sets may be below 0); `root(x, n)` where n is not 0
  either. A power that is a number at or above 0 is finite where its base is.
- **A built-in's value on a part.** Where a built-in's argument is shown 0 on
  the part, it is put in at its value there: `sin(u)`, `tan(u)`, `sqrt(u)`, a
  power of u above 0 and their kin are 0, `exp(u)`, `cos(u)` and `cosh(u)` are
  1, and `log(u)` is 0 where u is 1. So `if(X > c, sin(X - c)*Y, 0)` and
  `if(X > c, exp(X - c) - 1, 0)` are bends. `exp(X) - exp(c)` is not shown 0 at
  X = c, nor is `abs(X) - abs(c)`.
- **In general.** A kind is the form's in general: it holds at every value of
  the parameters and the start but a set of measure zero, and at every point
  of the surface but such a set. A jump steps across its surface, though a
  value of them may hide the step: `if(X > c, d, k)` is a jump even where
  d = k, as it steps for every other value of them. A bend is a bend or a
  singularity: it is continuous across its surface wherever the model's
  expressions are finite. At a value where the model divides by 0, or takes
  the log of 0, near a surface, a step may come that no form of the
  expression shows: `if(X > c, X - c, 0) + tanh((X - c)/k)` steps from -1 to
  1 at X = c where k is 0, and `if(X > c, (X - c)/(X + c), 0)` is 0 below c
  and 1 above where c is 0. Such a value is the model's singularity, not a
  switch, and the table does not read it: a model that means a step writes
  one. Nor does it read a coincidence, a value at which a form that is
  continuous for every other value meets its own surface: the `abs` in
  `if(abs(X - c) > d, 1, 0)` is a jump only where d is 0, and
  `if(X > c, (X - c)/(X - d), 0)` only where d is c.

  So names are read as free: each can take any value, whatever another
  holds. A quantity of parameters alone is read as neither 0 nor infinite,
  unless it holds a step, a clamp or a choice, which may hold one value over
  a region: `max(0, d)` is 0 wherever d is below 0, so
  `if(X > c, (X - c)/max(0, d), 0)` is a jump, while `max(1, d)` is shown
  above 0. What is shown holds at every point of the surface but a set of
  measure zero: `if(X > c, (X - c)/Y, 0)` is a bend, though at Y = 0 its
  branch is 0/0.
  Names are free only where they are: the names in a proof must read linearly
  independent sums of species (SBML's loader gives a species under an
  assignment rule an observable of its own name beside the species it reads),
  and every other factor must read nothing another does. A factor that holds a
  step, a clamp or a choice (`floor`, `max`, an `if`) may hold one value over
  a whole region, so it is not free either: `if(X > c, (X - c)/max(Y - d, 0), 0)`
  is a jump. A species' start is free too, so a clock made at rate 1 from 0
  is read apart from `time()`, though it equals it.

  The algebra reads each subtree it does not expand as a factor of its own,
  free of the others, and so cannot see an identity among them: on X = c,
  `(X/c)^k - 1` is 1^k - 1 and `exp(X)*exp(-c) - 1` is exp(c)*exp(-c) - 1,
  both 0, and `sqrt(X^2) - c` is |c| - c, 0 wherever c is above 0. So a
  quantity the algebra shows not 0 must also be worked out not 0 at drawn
  values of what it reads: each parameter, species, time and undefined name
  0.5 to 2 in size, above 0 in one draw, below in another, either in two more.
  Where none of the four is a number, as `((Y - X)/(c - d))^n` may not be, up
  to 12 more are drawn until one is. A draw only takes a proof away: a
  quantity that is 0 in a draw that is a number is not shown not 0. A draw
  shows a quantity not 0 over a region only where it is analytic, and a kink
  of parameters is not: `abs(k - 3) - k + 3` is 0 wherever k is above 3, as
  are `sqrt((k - 3)^2) - k + 3` and `hypot(k - 3, 0) - k + 3`, though not at
  the values drawn. So `abs`, `hypot`, `floor`, `ceil`, `trunc` and `atan2`
  (across its cut) are not drawn. Nor is a built-in at a branch point where
  its argument may touch the point without crossing it, for there it drops a
  sign, or may pass it on pieces that meet only there, for a draw on one
  piece speaks for none of the others: a root or a power that is not whole,
  and a log, at 0; `acos`, `asin` and `atanh` at 1 and -1; `acosh` at 1. So
  `acosh(cosh(k - 3))` is `abs(k - 3)`, and `sqrt((k - 3)*(n - 3))` is
  `(k - 3)*sqrt((n - 3)/(k - 3))` where both are above 3 and its opposite
  where both are below. An argument, moved to put the point at 0, may do
  either where it is a sum not shown above 0, as the algebra cannot see that
  `1/(k - 1) + k - 3` is `(k - 2)^2/(k - 1)` or that `2 - 2*cos(u)` is
  `4*sin(u/2)^2`; where it holds a factor to an even power, or a subtree kept
  whole or a power of a sum not shown above 0; and where it holds two or
  more factors of either sign to odd powers: the first draw and the second
  reach both pieces of `k*d`, but neither reaches those of `-k*d`, nor all
  four that `k*d` and `n*c` share. The algebra keeps such a root whole, as
  `sqrt(k*d)` is a number where both are below 0 and `sqrt(k)*sqrt(d)` is
  not, and so it keeps `sqrt(k^2 + k^2*n^2)`, which is
  `abs(k)*sqrt(1 + n^2)`. Nor are `atan` and
  `asinh` drawn where their argument may pass infinity from one sign to the
  other: `atan(1/(k - 3)) + atan(k - 3)` is -π/2 below 3 and π/2 above. A
  factor of these alone is not 0 where what it is 0 with is shown not 0
  (`abs(k)`, `sqrt(k^2)` and `hypot(k, d)` where k is not). The proofs
  that need no draw are of a polynomial in parameters, time and names whose
  sums of species are independent, whose algebra is exact, and of a sum of
  positive terms, each of factors above 0, even powers and the likes of
  `abs` and `exp`, one of factors above 0 alone (`1 + abs(k - 3)`). So `if(X > c, (X - c)/((X/c)^k - 1),
  0)` is a jump, as its branch is c/k just above c, and `if(X > c, (X -
  c)/((X/c)^k + 1), 0)` is a bend. A function of a number within its rounding
  of 0 is read as a number that may be 0: the double nearest π/2 is not π/2,
  so its cosine is 6e-17, where the cosine of what a run moves through π/2 is
  0.
- **Real numbers.** Values are read as real numbers, not as the computer's:
  a value past what a double holds, or too small for one, is not read. `exp`
  past about 709.78 is infinite, so `exp(X)/(1 + exp(X))` is inf/inf, not a
  number, past X = 709.78. `max(c, exp(X)/(1 + exp(X)))` drops it there and
  falls from 1 to c, yet is a bend. Likewise `exp(0 - X)` is 0 past about
  X = 745, so `exp(0 - X)/exp(0 - X)` is 0/0 there. Without the kink or the
  `if` around it, such a value is not a number past that point, and a run
  that reaches it names it. Rounding is not read either: `erf(k)` is exactly
  1 in a double for every k above about 5.9, so `tanh(1/(X - (c + 1 -
  erf(k))))` then steps on X = c, yet a bend on X = c beside it stays a bend,
  as for real numbers `1 - erf(k)` is never 0.

So `if(X > c, X - c, 0)`, `if(X > c, X, c)`, `if(X > c, (X - c)^1.5, 0)`,
`if(2*X > c, X - c/2, 0)`, `if(X^0.5 > c, X^0.5*(X^0.5 - c), 0)` and
`if(X > c, (X - c)/(X + c), 0)` and `if(X > c, (X - c)/(1 + exp(-X)), 0)`
are bends. `if(X > c, X, d)`, `if(X > c, 1/(X - c), 0)`, `if(X^0.5 > c, X - c, 0)`,
`if(X^0.5 > c, X^0.5 - c, 0)`, `if(X > 0, X/(X + X^2), 0)`,
`if(X*Y > 0, X, 0)` and `if(X/Y > c, X - c*Y, 0)` are jumps.

An equality, a truth value and `inrange` are read the same way: `if(X == c, X, c)`
is a bend.

Reading a bend as a jump restarts the run where it need not; reading a jump as
a bend would carry the sensitivities across it without the jump's correction
(contract G5). So a switch whose continuity rests on where a parameter lies,
as `((u - c)/D)^(a - 1)` vanishes at u = c only for a > 1, is listed as a
jump: a > 1 is no set of measure zero, nor is a ≤ 1.

## What a switch reads

`reads` is the least of these that covers what the condition reads, functions,
derived parameters and observables followed:

- `parameter`: only parameters, so it has no crossing in a run;
- `time`: time and parameters, the contract's time switch;
- `clock`: a counter clock, alone or with time (contract D7);
- `state`: any other species, or a name the model does not declare
  (`table.unresolved` lists those).

Time is `time()`. A bare `time` is read as `time()` too, as the engine reads it,
unless the model declares a symbol of that name, which the bare word then is.

**A counter clock** is a species made at a constant rate and changed otherwise
only by events: no reaction consumes it, and every reaction that makes it has a
rate that reads no state, no time and no table. Any constant rate counts. A
species that no reaction changes, or that the engine holds fixed, is a clock at
rate 0 (`made` false): it keeps its value between events, so a rate that reads
it is constant too, as an SBML parameter an event sets is. Its kind is read as
a species' is: a surface that reads it is read across by the form it writes,
though a run crosses it only at an event, so `min(Z*c, Z*d)/Z` is a jump, as
it steps where Z is 0. A species in a
compartment whose size moves is no clock. An observable whose every entry is a
clock reads a clock.

`delayed` marks a condition that reads a delayed value, `delay(x, τ)`, itself or
through what it reads, for the delay solver's breaking points (#525, #505).
`in_rhs` says whether the system reads the switch: a reaction's rate, functions
and derived parameters followed, or an algebraic equation.

`surface` is the id of the first switch with the same surfaces: the same zero
set of the same residual, up to a factor of a number and parameters, so `x > c`,
`c >= x` and `k*x > k*c` cross together.

## Contract D8's marks

D8 decided that a branch not finite past its own surface is marked, and that the
engine evaluates it only on its own side. A `Mark` says which switch and side,
which operation (`sqrt`, `^`, `log`, `/`, …) and where. The pass marks a branch
where a restricted operation, in it or in a function it reads, has an argument
that is 0 on the surface. It looks in two places:

- **A kink inside a restricted operation.** Each side of the kink is put in its
  place, and so is the same side of every other kink on the same surface:
  `sqrt(abs(X) + abs(X))` is `sqrt(X + X)` on one side. The side whose argument
  is then 0 on the surface is marked. `sqrt(abs(x))` marks both sides of the
  `abs`; `sqrt(max(X, c) - c)` and `sqrt(clamp(c, X, d) - c)` mark the side `X`.
- **A branch of an `if`** that holds a restricted operation whose argument is
  0 on a surface of the condition deciding it. `if(X > c, sqrt(X - c), 0)`,
  `if(X > c, sqrt((X - c)/Y), 0)` and `if(X > c, sqrt(X^2 - c^2), 0)` each mark
  their first side.

An operation in neither place is not marked. `(X - c)/abs(X - c)` is marked
on both sides of the `abs`, whose sides are 0 on X = c and are the divisor;
`abs(X - c)/(X - c)`, `max(0, X - c)/(X - c)` and `abs(X - c) + 1/(X - c)`
are not, though none is finite on X = c: the divisor is 0 there whichever
side is taken. Each is a jump (see "What reads it" above), as `sgn(X - c)`
is, so a run stops at the surface and starts again past it, and does not
evaluate it there.

The marks do not say whether the branch has a limit on its surface. `table.quiet`
does: by switch and side, it lists the parts of the branch that go to 0 there or stay
bounded, where every mark of the side on the surface is in one
([held branches](held-branches.md#contract-d8)). `if(X > 0, X*log(X), 0)` is marked, and
quiet. `table.fading` lists the switches on a sum of species, in guards of this kind, where
every rate that reads one goes to 0 with that sum, and nothing else reads one. A held run
changes the sides of those a little above 0.

**Past the surface** (`on_surface` false), the reading is loose, since a wrong
mark costs only a check. The argument need be 0 on only one part of the
surface, every factor is read as finite, and a pole is read as a 0. So a branch
is marked even where its argument may keep its sign past the surface: past
`X > c`, `sqrt(c - X)` is marked, though it is already not finite on its own
side.

**On the surface** (`on_surface` true), the operation is one that is not finite
where its argument is 0 (a log, a division), which D8 refuses rather than
helps. A wrong mark there refuses a run that would have been fine, so the mark
must be shown as a bend is: the argument 0 on some part of the surface, its
other factors finite there. The part must be shown to be one too: the
residual's other factors finite on it, so that the residual is 0 there, not
0/0. MODEL0847999575's `ICamax` holds `V/(exp(2*V/RT) - 1)`, whose factor V
does not make V = 0 a part of its surface: it tends to a number there. And the
operation's infinite value must reach the branch's value (for a kink, the
expression's): each node above it must give no number for an infinite
argument, as a sum, a product, a numerator, a power to a positive number,
`sqrt`, a log or `sin` does. A divisor, `exp`, `atan`, a negative power, an `if` and a
comparison do not, so `k/(1 + c/X)` and `1 - exp(c/X)` are not marked on
X = 0: the first tends to 0 there, and the second to 1 from one side. A
division's 0/0 goes further: it is not a number, and a NaN passes on through a
divisor, `exp` and `atan` too, though not through a comparison, an `if`'s
branch or `sgn`. So a division whose numerator is shown 0 on every part of the
surface is marked wherever its NaN reaches: MODEL1006230121's
`exp(-x/abs(x)*c*(x/x0)^2)` is marked on x = 0. Nothing reaches through a node
ExprTk's compiler reads as a number. It works out every node that reads no name
(`sgn(0)`, `(0 > 1)`, `max(0, 1)`); folds `e^0` to 1, and its short-circuit
`0 & e` and `1 | e` to 0 and 1, whatever e is; folds `0*e`, `e*0` and `0/e`
to 0 where e is a name, a function, a negation or most larger trees, but
not where it is an operation on two names or numbers, nor in some larger
trees (`0*(c*X)`, `0*(Y + 1)` and `0*(sin(Y)*2)` are kept); folds `X/0` to NaN (`0/0` too, which an `if` reads as true); and
keeps only the branch of an `if` that a number decides. So `0/X`, `k + log(X)*0`, `(X^0 - 1)/X` and `if(1 > 0, 0, X)/X` are
not marked on X = 0. It never works out a model's function, nor one the engine
adds (`ln`, `round`, `rint`, `sign`, `tgamma`, `mratio`), each a function with
side effects to it: `ln(1)/X` is 0/0 at X = 0, and marked. The pass works out
arithmetic, comparisons, logic, `max`, `min` and built-ins of one argument, and
reads any other number as one that may be 0, so `hypot(3, 4)/X` is not marked,
though it is infinite at X = 0. And it reads every `0*e`, `e*0` and `0/e`
as 0, so `0*(1/X)` and `(0*(c*X))/X`, NaN at X = 0 in the engine, are not
marked. Both are marks missed, not wrong ones.

Either way, an argument is marked only where the pass shows it 0 on the
surface, a built-in's value there put in as for a bend: `sqrt(sin(X - c))`,
`sqrt(log(X/c))` and `log(exp(X - c) - 1)` are marked past `X > c`. An argument
0 there only by a function's value at the threshold, as `exp(X) - exp(c)`,
`sqrt(X) - sqrt(c)` or `abs(X) - abs(c)`, or by a second name for what the
surface reads, is not. Nor is a guard written with `abs`:
`if(abs(X) < c, sqrt(c^2 - X^2), 0)` is not marked, though
`if(X^2 < c^2, sqrt(c^2 - X^2), 0)` is. A branch left unmarked fails as a named
non-finite value where it is not finite, not as a wrong result.

A power a parameter sets (`X^n`) is read as one that may not be whole. A switch
that reads only parameters has no crossing, and none of its branches is marked.
Nor are the branches an equality or a truth value picks: an equality has no side
past its surface, and `if(X, 1/X, 0)` holds `1/X` only where X is not 0.

## Depth

As in the expression tree, nothing recurses on a tree or on a chain of
functions: the walks keep explicit stacks. The polynomial reading stops at a
size cap (64 terms, a sum expanded to the fourth power) and keeps what lies past
it as one opaque factor, numbered by the model, so `exp(f)` is one factor
wherever `f` is written, as a name or as its body.

Each node is read once in finding the switches and their residuals, so a nest
whose switches hold no other switch in a condition or in a bend's branches takes
time linear in its size: `if(X > c, 0, …)` 3,000 deep in 0.2 s, and
`if(X > i, (X - i)/(Y + i), …)` 1,000 deep in 0.6 s and 4,000 deep in 2.7 s.

Where switches nest in one another's conditions or in a bend's branches, each is
read against every switch it holds, and D8's marks pair each `if` with each
restricted operation (a root, a log, a division, a power that may not be whole)
in its branches and in the functions they read. Such a nest, or a chain of
functions written that way, takes time that grows as the square of its depth:

| nest | 500 deep | 1,000 deep | 2,000 deep | 4,000 deep |
|---|---|---|---|---|
| `if(if(…) > i, 1, 0)` | 0.1 s | 0.4 s | 1.7 s | 6.6 s |
| `max(max(…), i)` | 0.1 s | 0.4 s | 1.5 s | 5.6 s |
| `if(X > i, sqrt(X - i), …)` | 1.4 s | 5.2 s | 20 s | |

A chain of functions that each divide by a bend, `f_i = f_(i-1)/max(1, Y + i)`
read by a rate, takes time that grows as the cube of its length: each bend is
read against every function that reads it, through the functions between them.
A chain 60 long takes 1.5 s, 120 long 14 s, and 240 long 146 s. So does a chain
in which each function adds a bend, `f_i = f_(i-1) + max(0, X - i)`: 1.9 s at
100 long and 19 s at 200. A nest of powers
whose base is a bend, `max(0, k)^(max(0, k)^(…))`, takes 0.5 s at 120 deep and
3.3 s at 240.

No model on hand comes near. The slowest table in the corpus takes 1.5 s, for
MODEL1006230090, most of it in reading the steps beside its bends.

## How it is checked

- **Construct by construct**, in `python/tests/test_switch_table.py`: each
  construct's switches, residuals, sides and kinds; which comparisons are bends;
  what a condition reads, clocks included; the marks, and where there are none;
  switches in events and algebraic equations; nests deeper than Python's
  recursion limit and cycles of functions.
- **Against the previous engine's code.** `parity_checks/switch_table/oracle.py` reads back
  every condition that engine's code roots on or stops at, and matches each to a
  switch of the table. Those conditions are the time and state root lists, the
  SBML-registered conditions, and the knots of a table read at time or at a
  unit-rate counter. Each switch of the table that the previous engine has no surface for
  must have a reason: it reads parameters only, no rate law reads it, it is in
  an event expression read only when the event fires, it is an equality or a
  value read as a truth value, or it sits inside another switch's residual,
  where that code writes the outer condition through it. The read-back keys each
  surface with the pass's own polynomials, so it shows that no surface of
  the previous engine's is missing, not that a residual is right.
- **Against the engine.** The same oracle asks the engine, which binds each
  name and refreshes each observable and function at a state as a run does,
  what the pass decides. It checks three things at random states and times:
  - no switch's residual moves where its reading says it cannot (time, a
    species other than the clocks, any species);
  - each clock's rate, the other species, the clocks a reaction makes and the
    time moved, is one number, and 0 for a clock no reaction makes;
  - no comparison listed as a bend decides an `if` whose two branches differ
    where the walk finds its surface, through a zero of the residual or a
    pole, at every crossing the walk finds; nor is read, through the model's
    functions and derived parameters, by an expression whose value jumps
    there, if that expression holds no switch listed as a jump. Where one
    does, each branch of an `if` and argument of a kink in it that holds the
    comparison, and no such jump, is read in its place.

  These share nothing with the pass but its parser and its residuals. They are
  one-sided: a part of a surface no walk crosses is not read.
- **Over the corpus.** The tests run both checks over every model git tracks.
  The oracle's
  [README](https://github.com/lanl/bngsim/blob/main/parity_checks/switch_table/README.md)
  has the last run over the BNGL networks and BioModels on hand, and lists every
  mark.
- **Against the discontinuity suite's declarations**
  (`parity_checks/discontinuity`): per case, one entry per surface, its kind,
  and what it reads, a clock counted as the suite's `state`. The cases that
  differ are listed in the oracle with why, and the test holds each to that.
  The engine checks run over the suite too.
