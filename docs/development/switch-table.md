---
summary: "For contributors: the switch table, a pass over the expression tree that lists every comparison and kink of a model, with its root function, its sides, whether it jumps or bends, what it reads, and contract D8's marks; what it decides and leaves, and how it is checked against today's code and the discontinuity suite (#1922)."
---

# The switch table

`bngsim._switch_table` lists every switch of a model, read off the expression
tree (#1922, phase 2.5 of [#1781](https://github.com/lanl/bngsim/issues/1781)).
#1781's engine gives each switch a branch variable, held between crossings and
flipped only where a crossing is located; this is the list those variables are
for. **Nothing reads it yet.** Phase 3 does: #2050 schedules the time and clock
switches, and #2051 makes every evaluation read a branch vector.

```python
from bngsim._switch_table import switch_table

table = switch_table(model)      # a bngsim.Model, or its core
for s in table:                  # one Switch per comparison or kink
    print(s)                     # Switch(0, function 'f', compare 'X-c' >, jump, reads state)
table.clocks                     # contract D7's counter clocks
table.marks                      # contract D8's marks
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
| `a == b`, `a != b`, `equal`, `not_equal` | 1 | a − b | `==`, `!=` | g = 0 | a jump |
| a value read as a truth value, as in `if(x, 1, 2)` | 1 | x | `!=` | g = 0 | a jump |
| `max(a₁, …, aₙ)`, `min(…)` | n − 1, a left fold | max: the larger of the first k against the next; min: the next against the smaller | `>=` | g = 0 | a bend |
| `abs(u)` | 1 | u | `>=` | g = 0 | a bend |
| `sgn(u)`, `sign(u)` | 1 | u | `>` | g = 0 | a jump |
| `floor`, `ceil`, `trunc`, `frac` | 1 | u | | each integer of g | a jump |
| `round`, `rint` | 1 | u | | each half-integer | a jump |
| `roundn(a, b)` | 1 | a·10^b | | each half-integer | a jump |
| `mod(a, b)`, `a % b` | 1 | a/b | | each integer | a jump |
| `clamp(lo, v, hi)` | 2 | v − lo, hi − v | `>=` | g = 0 | bends |
| `iclamp(lo, v, hi)` | 3 | v − lo, hi − v, lo + hi − 2v | `>`, `>`, `>=` | g = 0 | a bend at either bound, a jump from lo to hi at their midpoint |
| `inrange(lo, v, hi)` | 2 | v − lo, hi − v | `>=` | g = 0 | jumps |
| a table function, `tfun(…)` or `tfun_<name>()` | 1 | its index | | each knot | a jump (`step`) or a bend (`linear`) |

A comparison inside a logical condition is a switch of its own, and so is each
comparison or kink inside another switch's condition: `floor(X) > 2` is two.
`sides` holds what the switched node is worth on either side, where it has two
(a comparison's 1 and 0, `max(a, b)`'s a and b, `abs(u)`'s u and −u).

Not listed: the smooth pulses of #1286, which flip no branch, and `atan2`'s cut
(a jump of 2π where its first argument crosses 0 with its second below 0), which
is no comparison or kink of the text.

## Jump or bend

A kink is a bend. A comparison is a bend only where every expression it decides
is continuous across its surface: the `if` it decides has two branches whose
difference vanishes on g = 0, for every value of the parameters. The pass reads
that off the expression by writing both as polynomials over the model's names,
functions and derived parameters followed:

- a term holding a positive power of a factor that is 0 on the surface (the
  residual itself as the base of a power, or the one name a one-term residual
  holds) vanishes there; a negative power of one is a jump;
- the other terms must vanish where g = 0 is solved for a power w = vᵘ of a
  name v that g holds, every power of v in g and in those terms being a whole
  multiple of u: `X^0.5 > c` is solved for X^0.5, and `1/p < 100` for 1/p.

So `if(X > c, X - c, 0)`, `if(X > c, X, c)`, `if(X > c, (X - c)^1.5, 0)`,
`if(2*X > c, X - c/2, 0)` and `if(X^0.5 > c, X^0.5 - c, 0)` are bends, and
`if(X > c, X, d)`, `if(X > c, 1/(X - c), 0)` and `if(X^0.5 > c, X - c, 0)` are
jumps. Anything the reading cannot show continuous
is a jump, the conservative reading. A bend read as a jump restarts the run where
it need not; a jump read as a bend would carry the sensitivities across it
without the jump's correction (contract G5). So a switch whose continuity rests
on a parameter's value, as `((u - c)/D)^(a - 1)` vanishes at u = c only for
a > 1, is listed as a jump.

## What a switch reads

`reads` is the least of these that covers what the condition reads, functions,
derived parameters and observables followed:

- `parameter`: only parameters, so it has no crossing in a run;
- `time`: time and parameters, the contract's time switch;
- `clock`: a counter clock, alone or with time (contract D7);
- `state`: any other species, or a name the model does not declare
  (`table.unresolved` lists those).

**A counter clock** is a species made at a constant rate and changed otherwise
only by events: no reaction consumes it, and every reaction that makes it has a
rate that reads no state, no time and no table. Any constant rate counts. A
species that no reaction changes, or that the engine holds fixed, is a clock at
rate 0 (`made` false): it keeps its value between events, so a rate that reads
it is constant too, as an SBML parameter an event sets is. A species in a
compartment whose size moves is no clock. An observable whose every entry is a
clock reads a clock.

`delayed` marks a condition that reads a delayed value, `delay(x, τ)`, itself or
through what it reads, for the delay solver's breaking points (#525, #505).
`in_rhs` says whether a reaction's rate reads the switch.

`surface` is the id of the first switch with the same surfaces: the same zero
set of the same residual, up to a factor of a number and parameters, so `x > c`,
`c >= x` and `k*x > k*c` cross together.

## Contract D8's marks

D8 decided that a branch not finite past its own surface is marked, and that the
engine evaluates it only on its own side. A `Mark` says which switch and side,
which operation (`sqrt`, `^`, `log`, `/`, …) and where. The pass marks a branch
in two ways:

- **a kink inside a restricted operation**: each side of the kink is put in its
  place, and the side whose argument is then a multiple of the residual is
  marked. `sqrt(abs(x))` marks both sides of the `abs`; `sqrt(max(X, c) - c)`
  marks the side `X`.
- **a branch of an `if`** that holds a restricted operation, in it or in a
  function it reads, whose argument is a multiple of the residual of the
  condition deciding it: `if(X > c, sqrt(X - c), 0)` marks its first side.

`on_surface` marks an operation not finite where its argument is 0 (a log, a
division), which D8 refuses rather than helps. A power a parameter sets
(`X^n`) is read as one that is not whole. A switch that reads only parameters
has no crossing, and none of its branches is marked.

## Depth

As in the expression tree, nothing recurses on a tree or on a chain of
functions: the walks keep explicit stacks. The polynomial reading stops at a
size cap (64 terms, a sum expanded to the fourth power) and keeps what lies past
it as one opaque factor, numbered by the model, so `exp(f)` is one factor
wherever `f` is written, as a name or as its body. Each node is read once, so a
nest of 3,000 `if`s is read in a fraction of a second.

## How it is checked

- **Construct by construct**, in `python/tests/test_switch_table.py`: each
  construct's switches, residuals, sides and kinds; which comparisons are bends;
  what a condition reads, clocks included; the marks, and where there are none;
  switches in events and algebraic equations; nests deeper than Python's
  recursion limit and cycles of functions.
- **Against today's code.** `parity_checks/switch_table/oracle.py` reads back
  every condition today's code roots on or stops at (the time and state root
  lists, the SBML-registered conditions, each event's trigger, and the knots of a
  table read at time or at a unit-rate counter) and matches each to a switch of
  the table. Each switch of the table that today has no surface for must have a
  reason: it reads parameters only, no rate law reads it, it is in an event
  expression read only when the event fires, it is an equality or a value read as
  a truth value, or it sits inside another switch's condition, where today
  writes the outer comparison through it. The tests run it over every model git
  tracks; its [README](https://github.com/lanl/bngsim/blob/main/parity_checks/switch_table/README.md)
  has the last run over the BNGL networks and BioModels on hand, and lists every
  mark.
- **Against the discontinuity suite's declarations**
  (`parity_checks/discontinuity`): per case, one entry per surface, its kind,
  and what it reads, a clock counted as the suite's `state`. The cases that
  differ are listed in the oracle with why, and the test holds each to that.
