---
summary: "For contributors: the held copy, a model whose switches read a branch vector b in place of live comparisons, in the interpreter and in generated C alike, with contract D8's clamp and refusal (#2051)."
---

# Held branches

`bngsim._held` builds, beside a loaded model, a copy whose switches read a
branch vector `b` instead of comparing the live state (#2051, phase 3.4 of
[#1781](https://github.com/lanl/bngsim/issues/1781)). The
[integrator contract](integrator-contract.md)'s G1 holds each switch's branch
between crossings; this is the model that guarantee integrates. The
interpreter and generated C read the copy's texts, and so do its analytic
Jacobian and its sensitivity right-hand side, so every evaluation reads `b`.

The previous engine keeps its own model, its own texts and its own generated C.
The [held engine](held-engine.md) (#2052), which every ODE run uses since #2060,
runs the held copy and moves `b` at the crossings the schedule places.

```python
from pathlib import Path

import bngsim
from bngsim._held import held_model

Path("model.net").write_text(
    """\
begin parameters
    1 c 1.5
    2 k1 2
    3 k2 0.25
end parameters
begin functions
    1 f() if(Xobs > c, k1*sqrt(Xobs - c), k2)
end functions
begin species
    1 X() 3
    2 Z() 0
end species
begin reactions
    1 0 2 f
end reactions
begin groups
    1 Xobs 1
end groups
"""
)
model = bngsim.Model.from_net("model.net")
held = held_model(model)
print([(s.name, s.construct) for s in held.slots])
held.fill(0.0, [3.0, 0.0])  # b from the live comparison at X = 3: the first branch
print(held.rhs(0.0, [1.0, 0.0]))  # read past its surface, at X = c: k1*sqrt(0)
```

```text
[('bngsim_branch_0', 'compare')]
[0.0, 0.0]
```

## What a slot holds

Each switch #1922's [switch table](switch-table.md) lists in a function or a
derived parameter gets one slot, an internal parameter appended after the
model's own, so no index the model has moves. A rate law reads functions and
parameters, so these are every switch the right-hand side reads; an event's
switches are its trigger's, which the engine locates as the previous engine does. The
exception is an inequality of a counter clock in a trigger that also compares
the state, such as `c > 5` in `c > 5 && X > 1`: it gets a slot too, set where
a trigger on `c > 5` alone turns, so the two events fire at the same instant
(issue #2375). Such a slot is in no function or derived parameter and marks
no branch of the right-hand side.

Where a model writes one condition again in other functions, as SIR_v4's four
parameters each pick their year by `if(t < 365, …)`, the first copy has the only
slot and the held texts read it for all of them (`_same_condition`, #2059;
`HeldModel.copies` names the copies). A law that reads the four functions then
has one case a year, not one for each combination of years, which would be too
many for its derivative to be written. The crossings are worked out once, too:
BIOMD0000000412 writes `floor(time + phase)` 54 times, and planning each copy took
most of a run whose clock's parameters had moved.

| construct | the slot | the copy reads |
|---|---|---|
| a comparison, a value read as a truth value, `equal`, `not_equal` | 1 where the first side holds, else 0 | the slot |
| `inrange`, `max`, `min`, `abs`, `clamp`, `iclamp` | one slot per part, as a comparison | the side each part picks |
| `floor`, `ceil`, `trunc`, `round`, `rint`, `roundn`, `sgn`, `sign` | the call's value | the slot |
| `frac(u)` | `trunc(u)` | `u - b` |
| `a % m` | `trunc(a/m)`, the quotient ExprTk's `%` (C's `fmod`) leaves | `a - b*m` |
| a table read | how many of the knots the table breaks at (`_switch_table.breaking_knots`: where it bends, or steps) are at or below the index | the table's piece there, a line between two of those knots |

`HeldModel.fill(t, y)` sets `b` from the live comparisons at a state, through
probes read on a clone of the loaded model. With `b` so filled, the copy's
right-hand side is the live model's, bit for bit, except for `a % m`, where `a - b*m`
may round where `fmod` does not.

A table that is a function's whole body (`g() = tfun(...)`) is left out of
the held copy: generated C calls such a table by the function's name, which
would bypass the held text. The function is its held text in the interpreter
and in C alike.

A table of 100 pieces or more on the time is not given to SymPy
(`_jacobian.TimeTables`): it is a constant in the derivatives. Generated C reads it
from `func[]`, and the interpreter's terms have its text written in. A model with a
power that is singular at some time, as `(time() - on)^0.5` is, has the text read for
the columns in shifted time, since the table moves with the clock.

## Contract D8

A branch the switch table marks as not finite past its surface (`Mark` with
`on_surface` false: `if(X > 0, X^0.5, 0)`, `sqrt(abs(x))`) is read at the
surface while the state is past it:

- `abs`, whose sides are `u` and `-u`, reads 0;
- a residual that reads one quantity the state moves (an observable, a
  function; time where it reads nothing else), affine in it with a coefficient
  of parameters, puts that quantity where the residual is 0: the species is
  clamped;
- a residual that reads several projects the state on the surface: each
  quantity moves by `a_i*g/sum(a_j^2)`, its share of the residual's gradient.

The quantity is put in the branch and in every function the branch reads that
reads it, and for an observable of one species every observable of that
species moves with it. The surface is reached only to rounding: with
coefficients that are not powers of 2, the residual there is an ulp or so
either side of 0. So an operation the table marks on that side (`sqrt`, a
power that is not whole, `acos`, `asin`, `acosh`) has its argument held at the
edge of its domain there, which is its limit from the branch's own side. In a
check of 4,000 states past the surface `a*X - b*Y = 0`, a third were refused
without that guard and none with it.

A branch marked not finite *on* its surface may still have a limit there.
`bngsim._surface_limits` looks for it in the expression. In `if(N > 0, b*S*I/N, 0)`
with N = S + I + R it bounds each quantity by powers of N: S and I are at most N,
so the product is at most a constant times N, and goes to 0. The table's `quiet`
lists, for each such side, the largest parts of the branch that go to 0 and, where
one only stays bounded (`I/N`), the smallest part that does. The copy reads a part that
goes to 0 as 0 on the surface and past it, and leaves a bounded one as written. Every
marked operation of the side has to be in such a part. The species of the residual are
read as amounts, not below 0, and the parameters that weigh them as above 0.

Where all that a guard reads has died out, the state stays on the surface, and what is
left of S and I is the solver's error, of either sign. `I/N` is then as large as
rounding makes it. So the check that refuses a run at rest on a surface where a rate
jumps (`RestOnSurface`, `src/held_roots.cpp`) reads the rates of either side with those
species a millionth as large, and with the signs that put them on that side.
`b*S*I/N` has no jump there, and `A/(A + B)` has one.

A guard whose rates all go to 0 with its sum is not left to that error. The table's
`fading` lists the switches of such a surface (`_fading`, `bngsim._switch_table`): a sum
of two species or more, compared with 0 in functions and rate laws alone, where every
flux goes to 0 at least as fast as the sum in each term that reads one of them. Once the
sum has been more than twice a band above 0, `held_lift_surfaces` (`src/held_roots.cpp`)
takes that band from the residual wherever the run reads it, and the guard turns off
there. The band is the one a run is taken to be at rest within, 4n absolute tolerances
for n species of weight 1, and with `atol="tracking"` 4n times the floor. So `if(N > 0, b*S*I/N, 0)` is 0 from N of about 1e-11 on at the
default tolerances, before `I/N` is noise, and the state goes on through 0 with
nothing to cross. What jumps there is below the tolerances, so no sensitivity column
jumps. An `==` or a `!=` on such a surface becomes one-sided, `N <= 0` or `N > 0`: read
as written, an equality that rounding misses leaves the division taken at an N of either
sign. A function that is only reported (`share := if(N > 0, I/N, 0)`) reads its other
branch from there too.

Refused by name, a `SimulationError` with the code `solver.branch_not_finite`
whose details name the switch, the side held, the expression and the
operation:

- a branch marked not finite on its surface with no such limit (`log(X)` at X = 0,
  `x/abs(x)` at x = 0), once the state is past the surface with that branch held, or on it
  where the right-hand side is not finite (on the surface, an arm no other
  switch reads there is not refused);
- a branch read at its surface whose value is not finite there either: the
  table reads a power a parameter sets as one that may not be whole and marks
  it past its surface only, so `(X - c)^p` is clamped to 0 for `p > 0` and
  refused for `p < 0`.

A marked residual that is not affine in what it reads (`Xobs*Yobs > c` over
`sqrt(Xobs*Yobs - c)`) has no projection here, and `held_model` raises
`HeldCopyError` saying so.

## How it is checked

[`parity_checks/branch_vector`](https://github.com/lanl/bngsim/blob/main/parity_checks/branch_vector/README.md)
holds two checks: `oracle.py` runs the held copy against every discontinuity
suite case with a spec (the model written by hand, its branch variables
explicit), and `corpus.py` against the live model's right-hand side on every model of
the corpora. `python/tests/test_held_branches.py` covers each construct at
ties and NaN, the clamp, the projection and the refusals, and runs the oracle
on five cases. `python/tests/test_held_quiet_branches.py` covers the limits, against
exact answers.
