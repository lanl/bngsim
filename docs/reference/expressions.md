---
summary: "The expression language of rate laws and functions: constants, built-in functions, mratio, logical operators, and adding functions from Python."
---

# Expression language reference

BNGsim uses [ExprTk](https://github.com/ArashPartow/exprtk) as its expression
evaluation engine, replacing the older muParser used by BioNetGen's `run_network`.
ExprTk compiles expressions to bytecode for fast repeated evaluation during simulation.

## Built-in Constants

All constants use an underscore prefix to avoid collision with user parameter names.
They use SI units (matching BNG conventions).

| Constant | Value | Description |
|----------|-------|-------------|
| `_pi` | 3.14159265358979 | Pi (π) |
| `_e` | 2.71828182845905 | Euler's number |
| `_NA` | 6.02214076 × 10²³ | Avogadro's number (mol⁻¹); the same in the SBML Test Suite's conventions |
| `_kB` | 1.380649 × 10⁻²³ | Boltzmann constant (J/K) |
| `_R` | 8.314462618 | Gas constant (J/(mol·K)) |
| `_h` | 6.62607015 × 10⁻³⁴ | Planck constant (J·s) |
| `_F` | 96485.33212 | Faraday constant (C/mol) |

Example usage in a `.net` file function:
```
begin functions
    1 kT()  _kB * Temperature    # thermal energy
end functions
```

## Built-in Functions

BNGsim provides all standard ExprTk functions plus BNG-specific extensions:

**Trigonometric**: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`,
`sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`

**Exponential/logarithmic**:
- `exp(x)` — e^x
- `log(x)` — **natural logarithm** (this matches BNG/C++ convention; NOT base-10)
- `ln(x)` — alias for `log(x)` (natural log)
- `log2(x)` — base-2 logarithm
- `log10(x)` — base-10 logarithm
- `sqrt(x)` — square root

**Rounding**: `floor`, `ceil`, `round`, `trunc`
- `rint(x)` — BNG's `rint()`: `floor(x + 0.5)`, so a half always rounds
  **up** (toward +∞), as BNG2.pl's `run_network` computes it. `rint(2.5)` is 3,
  `rint(-2.5)` is -2 and `rint(-0.5)` is 0. It is not the same as `round(x)`,
  which is C's `round` and rounds a half away from zero: `round(-2.5)` is -3.
  Below zero the two differ at every half. At and above zero they agree except
  where `x + 0.5` itself rounds, which `rint` keeps from BNG:
  `rint(0.49999999999999994)` is 1, `round` of it 0. (NFsim's function
  columns still use ExprTk's own `round`, which differs from C's only at such
  edges: `round(0.49999999999999994)` is 1 there.)

**Other math**: `abs`, `min`, `max`, `clamp`, `avg`, `sum`, `erf`, `erfc`
- `sign(x)` — returns -1, 0, or 1 (alias: `sgn`)

**Control flow**:
- `if(condition, true_value, false_value)` — ternary conditional. Condition is
  true when it is **nonzero** (`condition != 0`), in every BNGsim backend: the
  ODE interpreter, compiled (`codegen=True`) models, SSA, PSA, NFsim and
  RuleMonkey. Example: `if(A_tot > 100, k_fast, k_slow)`

  A relational or logical condition (`>`, `<=`, `==`, `&&`, `||`, ...) always
  evaluates to exactly 0 or 1, so this is the same answer BNG2.pl gives. The
  rule matters only for a *bare* number used as the condition: BNG2.pl's
  `run_network` tests `condition > 0.5`, so a condition in `(0, 0.5]` or a
  negative one takes the true branch in BNGsim and the false branch in
  `run_network`. For example, `if(c, 10, 20)` with `c = 0.3` gives 10 here and
  20 there. To get the same result in both, write the comparison you mean,
  e.g. `if(c > 0.5, 10, 20)` or `if(c != 0, 10, 20)`.

**Time**:
- `time()` — current simulation time (updated by CVODE/SSA at each step)

Write `time()` to read the clock. BNGsim also reads a bare `time` as the clock in a
model that has no parameter or observable of that name, but BNG2.pl refuses such a
model. `t` is **not** an alias for the clock: it is left free as an ordinary
identifier, so that a model may name a parameter or observable `t` (the BNGL counter
idiom `Molecules t counter()` is why), matching BNG2.pl. A bare `t` in an expression
is that model symbol, and `t()` is the same symbol written as a zero-argument call —
the form BNG2.pl emits and which BNGsim accepts for any scalar. In a model that
defines no `t`, both spellings fail to compile rather than falling back to the clock.

A model may also declare a scalar named `time` itself: BNG2.pl rejects a
parameter named `time` but accepts an observable named `time`, and a
hand-written `.net` can declare either. The call form `time()` still reads the
clock (interpreted and compiled ODE, SSA, and the sensitivity layer); the bare
word `time` is the model's scalar. So
`k*time()*time` is the rate constant, times the clock, times the observable.
NFsim does not yet accept such a model: it refuses to load it with an error
naming `time` rather than guessing.

One place does treat `t` as the clock, and it is a different grammar: the
*index name* of a table function, where `time`, `T`, `Time()` and `t()` all
select simulation time. See [Table functions](../user-guide/table-functions.md).

**Special functions**:
- `mratio(a, b, z)` — confluent hypergeometric ratio M(a+1,b+1,z)/M(a,b,z)

**Random draws** (in an event assignment only): the twelve `distrib_*`
functions; see [Random draws in event assignments](#random-draws-in-event-assignments).

## The `mratio` Function

`mratio(a, b, z)` computes the ratio of confluent hypergeometric (Kummer)
functions:

```
mratio(a, b, z) = M(a+1, b+1, z) / M(a, b, z)
```

where M(a, b, z) = ₁F₁(a; b; z) is Kummer's confluent hypergeometric function.
This ratio arises in stochastic gene expression models (e.g., the steady-state
distribution of mRNA in a two-state promoter model).

Ported from BNG's `Util::Mratio` (W. S. Hlavacek, 2018). Evaluated by Gauss's
continued fraction with the modified Lentz method, and by an asymptotic expansion
for arguments the fraction cannot be trusted with. `a = 0` with `b > 0` and
`z > 0` is summed directly instead, as M(1, b+1, z), since M(0, b, z) = 1
(issue #768). Inside `|z| <= 20`, for `b > 0` and `|alpha| < 1` with
`alpha = a` when `z > 0` and `alpha = b - a` when `z < 0`, both Kummer functions
are summed as power series, because there the fraction loses digits when `a` or
`b` is tiny (issue #1080). The same goes on past `z = -20` where `0 < b - a < 1`
and `b < 1`, a positive `a` below `b` as well as a non-positive one
(issue #1793): the series out to `z = -700`, the asymptotic expansion beyond.
Where `b < 1` and `alpha` or `alpha*z` is subnormal, below 2.2e-308, the
series sums its denominator scaled by 2^54, which keeps it off the subnormal
grid. The fraction is not trusted where `b` and `|alpha*z|` are both subnormal
and nonzero, unless `a` is a negative integer; inside `|z| <= 20` the series
takes every one of those with `|alpha| < 1`.
Arguments none of these can vouch for are refused
rather than answered, because the fraction is silently wrong there. That
includes every `b <= 0` the asymptotic expansion cannot answer. See
`expr_compat::mratio` in `src/expression.cpp` for the region and the reasoning
behind it.

`mratio` is differentiable in its third argument, so a rate law that reaches a
fitted rate constant through `z` (BNG writes `z = -1/Keq`) gets an analytic
forward-sensitivity gradient rather than CVODES' difference quotient. The first
two arguments have no closed-form derivative, so a model differentiating through
one of them falls back to the difference quotient.

Example in a `.net` file:
```
begin functions
    1 mean_mRNA()  mratio(k_on/gamma, (k_on + k_off)/gamma, rho/gamma)
end functions
```

## Random draws in event assignments

The value an event assigns may draw a random number with the functions of the
SBML Level 3 Distributions (`distrib`) package, which take that package's
arguments in its order:

| Function | Arguments |
|---|---|
| `distrib_normal` | `mean, stdev` |
| `distrib_uniform` | `min, max` |
| `distrib_bernoulli` | `prob` |
| `distrib_binomial` | `nTrials, probabilityOfSuccess` |
| `distrib_cauchy` | `location, scale`, or `scale` alone (location 0) |
| `distrib_chisquare` | `degreesOfFreedom` |
| `distrib_exponential` | `rate` |
| `distrib_gamma` | `shape, scale` |
| `distrib_laplace` | `location, scale`, or `scale` alone (location 0) |
| `distrib_lognormal` | `mean, stdev`, of the logarithm |
| `distrib_poisson` | `rate` |
| `distrib_rayleigh` | `scale` |

Every function but `distrib_uniform` and `distrib_bernoulli` also takes two more
arguments, `min` and `max`, and then draws from the distribution truncated to
them: `min` is inclusive; `max` is exclusive for a continuous distribution and
inclusive for `binomial` and `poisson`. A truncated draw is drawn again until it
falls inside; bounds that hold too little of the distribution stop the run.

```python
import bngsim

b = bngsim.ModelBuilder()
b.add_species("X", 100.0)
# At t = 10, X jumps to a normal draw around itself, truncated to X >= 0.
b.add_event("time() >= 10", {"X": "distrib_normal(X, 0.1*X, 0, 1e308)"})
model = b.build()
result = bngsim.Simulator(model, method="ode").run(t_span=(0, 20), n_points=3, seed=1)
```

Each call is its own draw, taken when the event executes from the stream the
run keeps for its events: SSA and PSA seed it from the run's `seed`, ODE from
`seed` too, or from a fixed default without one. Equal seeds give equal draws
on the same build. The stream that picks reactions is not touched, so a model
without a draw runs as it did before. An ODE run with no `seed` of a model that
draws, continuing the model's state (a `run_until` or `ReactionKernel.advance` step, or a later
`run()`), takes a seed derived from the last ODE run's, so each step draws
anew; the steps do not draw the numbers one run over the whole span draws.
`Model.reset()` or `start="initial"` starts again from the default. A run given
a `seed` starts the stream from that seed, so two legs given the same seed draw
the same numbers. `Model.clone()`, `Simulator.snapshot()` and `restore()` keep
the stream's place, and a `parameter_scan` leaves it where it was. In
`run_batch` and `parameter_scan` of a model that draws, each point's stream is
seeded from `seed` as for SSA; with none, every point uses the default. An ODE
batch or scan of a model without a draw breaks its event ties with the default
seed whatever its `seed`, as before.

A draw anywhere else (a rate law, a function, an initial value, a rule, or an
event's trigger, delay or priority) is refused when the model is built, with
an error naming it: those are evaluated as often as a solver needs, so they
have no one value to draw. Sensitivities of a model with a draw are refused.
Arguments outside a distribution's domain, such as a negative `stdev`, stop the
run with an error naming the call, as do binomial trials, a gamma shape or
chi-square degrees of freedom above 2^48, a Poisson rate above 2^53, and a draw
that overflows to an infinity. (The caps are where the samplers of the
macOS build were measured to keep their spread.) The SBML loader does not yet read
`distrib` annotations.

## Logical Operators

BNG2.pl emits C-style logical operators (`&&`, `||`) in function expressions.
BNGsim automatically converts these to ExprTk's keyword syntax:
- `&&` → `and`
- `||` → `or`

Example (these are equivalent):
```
if(A_tot >= 0 && A_tot <= 200, k_active, 0)    # BNG2.pl output
if(A_tot >= 0 and A_tot <= 200, k_active, 0)    # ExprTk native
```

A model may declare a parameter or observable named `and` or `or` (BNG2.pl
accepts both). `&&` and `||` are always the operators in such a model; the
conversion runs after model symbols are resolved, so it cannot pick up the
symbol. The bare words `and` and `or` then mean the model's symbol, so in that
model write the operators as `&&` and `||`, the form BNG2.pl emits.

Forward sensitivity is refused for a model with a symbol named `and`, `or`,
`nand`, `nor` or `xor`, with a `SensitivityUnsupportedError` that names the
symbol: the sensitivity code reads those words as operators. Plain runs are not
affected. Rename the symbol to compute sensitivities.

### `**`, `!`, `~` and `~=`

BNG2.pl also takes these four, and writes them into the `.net` and the XML as
they are. BNGsim reads them there with BNG2.pl's meaning:

| BNG2.pl | Read as | Meaning |
|---|---|---|
| `a**b` | `a^b` | power |
| `!a`, `~a` | `not(a)` | 1 if `a` is 0, else 0 |
| `a~=b` | `a!=b` | not equal |

They are rewritten as the file is loaded, so `parse_net_file` and anything
BNGsim writes show the second column. BNG2.pl's own `run_network` refuses all
four, so a model that uses one has no ODE or SSA run there to compare with.

BNG2.pl groups some expressions differently from BNGsim:

- **A sign, `!` or `~` binds more tightly than a power.** `-a**b` is `(-a)**b`,
  and `!a**b` is `(!a)**b`.
- **Powers group from the left.** `a**b**c` is `(a**b)**c`.
- **`&&` and `||` are on one level.** `a || b && c` is `(a || b) && c`.

BNG2.pl 2.9.5 and later write the brackets, so this matters only for a file from
an older version, such as 2.9.3, or one edited by hand. `**` gets BNG2.pl's
grouping. `-a^b`, `a^b^c` and `a || b && c` keep BNGsim's grouping, which is
`-(a^b)`, `a^(b^c)` and `a || (b && c)`, in an expression with none of the four
operators. In an expression with one of the four, they are refused with an error
that shows both readings. Write the brackets you mean.

BNG2.pl 2.9.3 writes `(-2)^k`, a negative number raised to a power, as `-2^k`,
which `run_network` and NFsim read as `-(2^k)`. BNGsim refuses such a power in a
`.net`, and in an XML with `method="nf"` or `NfsimSession`, and names the parameter
or function that has it. Write the file again with BNG2.pl 2.9.5 or later. If
something else wrote the `.net`, put in the brackets you mean: `write_net` in an
earlier BNGsim wrote `-(2^k)` as `-2^k`. For `method="rm"` and `RuleMonkeySession`,
BNGsim puts the brackets back, and refuses the power only in an expression BNG2.pl
could not have written, such as one with a `%`. An odd
whole number as the exponent is fine, since `(-2)^3` and `-(2^3)` are the same
number, and so is `-2**k`, which only BNG2.pl writes and is always `(-2)^k`. So is
a negative number straight after a `^`: BNG2.pl always writes brackets there, so
`a^-2^k` is a chain like `a^b^c` and is read as `a^(-(2^k))`.

A parameter in an XML starts at BNG2.pl's own number, so there NFsim's refusal waits
until you change something the parameter reads: `NfsimSession.set_param` then refuses
the change.

A `.net` model that has a parameter, function or observable named `not`, and
uses `!` or `~`, is refused by name. Rename the symbol.

Watch for a zero that is not written `0`, such as `0.0`, `0e0` or `-0`. BNG2.pl,
a Perl program, counts it as true, so it computes `!x` as 0 for a parameter
written `x 0.0`, and that number is the `value=` in the XML. BNGsim computes 1.
The same goes for `x && y`, `x || y` and `if(x, a, b)`. Write the zero as `0`. A
`method="nf"` or `method="rm"` run is refused where the XML's number and the model's
differ.

BNG2.pl 2.9.4 and 2.9.5 also give `x && y` the value of `y`, not 1, when `x` is
true. In 2.9.3, and in 2.9.6 and later, as in BNGsim, it is 1.

A network-free run starts from the XML's `value=`, so a parameter written either
way has BNG2.pl's number there. What a `set_param` then does to it depends on the
session:

- `NfsimSession` keeps the number until you set a parameter that the expression
  reads, directly or through others. Then it has BNGsim's.
- `RuleMonkeySession` works the parameter out again as BNG2.pl does. With `x 0.0`
  and `c 5`, `if(x,c,7)` starts at 5, and `set_param("c", 4)` makes it 4. For
  `x && y` it goes by the BNG2.pl version that the XML names in its first lines.
  Setting `x` itself to 0 makes it count as false, as BNG2.pl's
  `setParameter("x",0)` does, so the parameter is then 7.
  `clear_param_overrides` brings back the `0.0`, which counts as true, and the 5.
- A `method="rm"` run after `model.set_param("c", 4)` is refused with a
  `SimulationError` that names the parameter and both numbers, 4 and 7. The model
  read the `.net`, where BNGsim's reading makes the parameter 7 whatever `c` is, and
  `method="ode"` and `"ssa"` run on that. Write the zero as `0`, or say what the
  parameter is with `model.set_param`. To keep the model's own number, add
  `force_override=True`. Where the change moves the model's value too, the run uses
  the model's value, as `"ode"` and `"ssa"` do.

With nothing changed, `method="rm"` and `"nf"` refuse the model too, with an error
that gives BNG2.pl's 5 and the model's 7. The two sessions read only the XML, so they
run on 5, and `"ode"` and `"ssa"` run on 7, with no error. To avoid all of this, write
the zero as `0`, and `if(a>1, c, 0)` for `(a>1) && c`: every version reads those the
same way.

`RuleMonkeySession` still refuses a change, with a `ParameterError`, if you edited a
`value=` in the XML by hand and it no longer agrees with its `expr=`. Set that
parameter in the same `set_params` call to say what it is.

### Rounding in the XML

BNG2.pl writes `third 1/3` into the XML as 0.33333333, eight digits.

- **RuleMonkey** works from 1/3, as BNG2.pl's own simulators do. That holds for
  functions, energy patterns, Arrhenius rates and derived parameters. So
  `third*3 == 1` is true, and `1-3*third` is 0. `get_parameter("third")` still
  gives 0.33333333, and setting a session's `third` to that number changes nothing.
- **NFsim** is loaded with 1/3 too: bngsim works each parameter out from its
  `expr=` and writes the full value into the copy of the XML that NFsim reads.
  `get_parameter("third")` gives 1/3 there, and a session's `third` set to
  0.33333333 runs on that number, as the generated network does with the model's
  `third` set to it.

Under NFsim these stay on the XML's number:

- A parameter with no `expr=` (an XML written by hand or by another tool).
- Every parameter of a model that has one whose `expr=` does not give its `value=`
  back to eight digits, such as the `if(x,c,7)` above. That `value=` is BNG2.pl's
  reading of it, and bngsim cannot work out its full value. With `a 1/3` and
  `b if(x,1/3,7)`, both are 0.33333333 in the file and `a == b` there; a full `a`
  beside that `b` would make it false. So NFsim reads the whole file as written,
  when it is loaded with no parameter set. That is what an `NfsimSession` does. A
  `Simulator` holds a model beside the XML and refuses the run where the two
  disagree on a parameter (see [Network-free simulation](../user-guide/network-free.md)).
- Every parameter of an XML with an expression bngsim cannot compile.

A compartment's size is a number of its own in the XML, and NFsim reads it as
written there.

This applies to a `.net` file, a BNG XML file, and the BNG expression you give
`NfsimSession.evaluate` or `RuleMonkeySession.evaluate`. `ModelBuilder` and SBML
formulas refuse all four: write `^`, `not(x)` and `!=`.

## Case Sensitivity

BNGsim treats all identifiers as **case-sensitive**. Parameters `k3` and `K3`
are distinct variables with independent values. This matches BNG conventions
and prevents silent name collisions during expression evaluation.

## Adding Functions from Python

There is no Python hook for registering a callable as an expression function.
The evaluator is a C++ object, and the right-hand side runs with the GIL
released, so a Python callback would have to reacquire it on every evaluation —
serializing the thread-parallel batch sweeps that releasing it buys. Two
supported routes cover what such a callback would be used for.

**Declare the function in the model.** A `begin functions` block in the `.net`
file (or the equivalent in the BNGL, SBML or Antimony source) is where a
closed-form function belongs; it is compiled with the rest of the rate laws and
differentiated symbolically for sensitivities:

```
begin functions
    1 hill()  A_tot^2 / (Kh^2 + A_tot^2)
end functions
```

**Give a table function new data from Python.** A `tfun` the model declares
is an external signal supplied as data and interpolated at each step: a forcing
term, a dosing schedule, or a measured time course. After load it can take
other data, over the same index, without editing the model:

```python
from pathlib import Path

import bngsim

# A model whose functions block declares signal() and drive() as tfuns, and a
# .tfun file of new data for signal().
Path("model.net").write_text(
    """\
begin parameters
    1 k  1.0
end parameters
begin species
    1 A()  0
end species
begin functions
    1 signal()  tfun([0, 10], [0, 1], time)
    2 drive()   tfun([0, 10], [1, 1], time)
    3 rate()    k*signal()*drive()
end functions
begin reactions
    1 0 1 rate
end reactions
begin groups
    1 A 1
end groups
""",
    encoding="utf-8",
)
Path("signal_2021.tfun").write_text("# time  signal\n0  0\n5  2\n10  1\n", encoding="utf-8")

model = bngsim.Model.from_net("model.net")
model.add_table_function("signal", file="signal_2021.tfun")
model.add_table_function("drive", times=[0, 1, 2, 5, 10], values=[0, 0, 1, 5, 5])
```

Nothing in a loaded model can call a table under a name its source does not
declare: `add_table_function` adds one, warns, and the table changes no run.

See the [table function guide](../user-guide/table-functions.md) for the `.tfun`
format, non-time index variables, and the interpolation and extrapolation rules.

## Full ExprTk Documentation

For the complete ExprTk expression syntax (operator precedence, string operations,
vector operations, etc.), see the upstream documentation:
https://github.com/ArashPartow/exprtk

BNGsim uses a subset of ExprTk focused on numerical expressions. String and
vector operations are disabled for compilation performance.
