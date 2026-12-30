---
summary: "Network-free simulation of rule-based models with NFsim and RuleMonkey: the methods, what each refuses, sessions, and how a rule's rate is counted."
---

# Network-free simulation (NFsim and RuleMonkey)

A rule-based model can have too many species to write out as a network.
BNGsim runs it network-free, with NFsim or RuleMonkey, in your Python process.
Both are in the wheels; a build from source can leave RuleMonkey out, and
`bngsim.HAS_RULEMONKEY` says whether it is there.

## Running a model network-free

Pass a network-free method and `xml_path`, the model's BioNetGen XML. BNG2.pl's
`writeXML()` action writes it from the `.bngl`.

```python
import bngsim

# The bundled binding model, A(b) + B(a) <-> A(b!1).B(a!1): the .net and the
# BioNetGen XML that BNG2.pl wrote from its .bngl.
xml_path = bngsim.examples.path("binding", "bng-xml")
model = bngsim.Model.from_net(bngsim.examples.path("binding", "net"))

# NFsim: rejection (null-event) sampling.
nf = bngsim.Simulator(model, method="nf", xml_path=xml_path)

# RuleMonkey: exact network-free simulation.
rm = bngsim.Simulator(model, method="rm", xml_path=xml_path)

result = rm.run(t_span=(0, 100), n_points=101, seed=42)
```

What to watch out for:

- **The run uses the model's parameters.** Every parameter you set with
  `Model.set_param` since loading is passed to the engine, whether you set it
  before or after building the `Simulator`. Parameters that depend on it follow,
  and so do seed amounts that read it. A derived parameter you wrote directly
  keeps the value you wrote. A model with all its parameters at their loaded
  values runs as the XML has it.
- **The run starts from the model's species amounts.** Every amount changed
  since loading, by `Model.set_concentration` or by an SSA or ODE run on the
  model, is passed to the engine. So a network-free run after an SSA run on
  the same model starts where the SSA run ended. Call `model.reset()` first, or
  give the SSA run `model.clone()`, to start both from the initial amounts. A
  network-free run leaves the model's state as it was.
- **Amounts are rounded to counts,** half up, as every seed is. A changed amount
  takes precedence over the parameter its seed amount reads. Where a run passes
  any parameter, it passes every seed species' amount too.
- **NFsim and RuleMonkey, run on their own, truncate the same XML.** So a
  comparison with either engine's own program starts one molecule apart wherever
  a seed amount has a fraction of a half or more: a seed of 19.703 starts at 20
  here and in `run_network`, and at 19 in NFsim and `rm_driver`. A run or a
  session that rounds a seed amount gives a `SsaRoundingWarning` naming the
  first one; whole-number seed amounts start alike everywhere.
- **The species must be a seed species in the XML,** under the name the `.net`
  gives it. If it isn't, a nonzero amount is refused, because the engine would
  start that species at 0.
- **`run_batch` does not run a network-free method.** Scan point by point with
  `Model.set_param` and `Simulator.run`.

## The method names

| Method | Same as | Engine | Algorithm |
|---|---|---|---|
| `"nf"` | `"nf_reject"`, `"nfsim"` | NFsim | rejection (null-event) |
| `"rm"` | `"nf_exact"`, `"rulemonkey"` | RuleMonkey | exact, non-local |

Retired names such as `"nf_fixed"`, `"dynstoc"` and `"ds"` raise an error.
`normalize_method` shows how a name resolves:

```python
from bngsim import normalize_method

canonical, dispatch = normalize_method("nf")  # ("nf_reject", "nfsim")
canonical, dispatch = normalize_method("rm")  # ("nf_exact", "rulemonkey")
```

PyBNF uses the same engines in process: `method=>"nf"` or `"nfsim"` runs
NFsim, and `method=>"rm"`, `"rulemonkey"` or `"nf_exact"` runs RuleMonkey.

### NFsim's connectivity option

NFsim's `connectivity` option defaults to `False`, the conservative full
membership update. `connectivity=True` turns on NFsim's inferred dependency
graph. It gives correct results on our test models but is not reliably faster,
so use it only after checking it on your own model.

```python
sim = bngsim.Simulator(model, method="nf", xml_path=xml_path, connectivity=True)
```

## What each engine refuses

Each engine refuses a model it would run wrong, when the simulator or session
is built, with an error that names the rule, function or compartment. The way
out is to use the other engine, where the table shows it runs, or to simulate
the generated network with `method="ode"` or `method="ssa"`.

| Model feature | NFsim (`nf`) | RuleMonkey (`rm`) |
|---|---|---|
| Compartments | runs, except the shapes listed below, which are refused when the simulator or session is built; a parameter write and a session species edit are refused | refused |
| A function that reads `time()` | refused | runs |
| A table function indexed by time | runs, except inside a function with an argument, which NFsim refuses when the run starts | runs |
| Two `tfun()` calls in one function | refused when the simulator or session is built: give each a function of its own | refused when the XML is read |
| A `tfun()` beside a `0.0` in its function (BNG2.pl writes a second call in another branch of an `if()` as `0.0`), or a `tfun()` written as a rule's rate with no function around it | refused when the simulator or session is built | refused when the simulator or session is built |
| `-2^k` for `(-2)^k` in a function or an energy pattern, as BioNetGen 2.9.3 writes it | refused | runs, as BioNetGen means it |
| `Arrhenius` (energy) rate law | runs, with limits (below) | runs, with limits (below) |
| A function with an argument that reads an observable outside it | runs (below) | runs, except one that reads the same observable through its tag too (below) |
| A Michaelis-Menten law, or a local function read on one molecule (`A%x()`), on a whole-complex deletion that may match twice in a complex | refused (below) | runs |
| `MatchOnce` on a reactant the rule acts on that may match twice in a complex | runs | refused (below) |
| An `include_reactants`, `exclude_reactants`, `include_products` or `exclude_products` filter | runs, except on a Michaelis-Menten rule, or on the products of a `TotalRate` or energy rule (below) | runs, except on a Michaelis-Menten, `TotalRate` or energy rule (below) |
| A rule of three or more reactants, one of them a pattern whose molecules are joined only by a dot (`F().G()`) | runs | refused when the XML is read (below) |
| A local function tagged on a molecule the rule does not change, where a complex may hold two such molecules for one place the rule acts | refused (below) | refused (below) |
| A rate law of two local-function arguments: `f(x,y)`, `fA(x)*fB(y)`, or a `FunctionProduct` | fails when the run starts, except the forms below | runs where it can split the law into a factor for each place a tag sits; refused otherwise (below) |
| A component with two bonds (`A(b!1!2)`) in a species, observable or rule; a rule that binds a component written `A(b!?)`, or one bound to a molecule the rule deletes | refused (below) | refused when the XML is read; a rule that binds `A(b!?)` stops the run where the component is bound already; the deletion runs (below) |
| A fixed (`$`) species of more than one molecule, of one molecule bonded to itself, or of a `population` molecule type | refused when the run starts | refused when the XML is read |
| Two fixed (`$`) species of one molecule type | runs | refused when the XML is read |

NFsim runs a model that declares compartments as BioNetGen's network does:
compartments on patterns and species, volume factors, molecules a rule creates,
seed complexes, molecule transport, zero-order synthesis, and bonds, which join
only molecules whose compartments are the same or touch (a volume and a surface
that bounds it). It runs some shapes otherwise than the network, and refuses
them when the simulator or session is built, naming the rule:

- XML that BioNetGen older than 2.9.4 wrote. Those versions leave
  `NumberPerQuantityUnit` out of the XML, so where the model sets it NFsim
  would run every reaction of two or more reactants that many times too fast.
  Generate the XML again with BioNetGen 2.9.4 or later.
- XML that declares compartments but that Python's XML parser rejects, such as
  a comment holding `--`. NFsim's reader takes some text Python's does not, and
  such a model cannot be checked for the shapes below. Generate the XML again
  with BNG2.pl.
- A rule that moves a whole species (`@PM:R.R -> @EM:R.R`). NFsim moves the
  species once for each way the pattern matches it, BioNetGen once.
- `MoveConnected`. NFsim moves every molecule of the complex that sits in the
  compartment, BioNetGen only those joined to the moved molecule through it.
- An `Arrhenius` rule. NFsim leaves out the volume factor of some, such as one
  whose reactants write no compartment.
- A rule that creates a molecule with no compartment written, bound to a
  molecule that has a compartment written or that the rule did not create.
  BioNetGen rejects the rule; NFsim runs it.
- A rule of two or more reactants with a reactant that writes no compartment,
  such as `R(d) + R(d) <-> R(d!1).R(d!1)`, unless every compartment has size 1
  and `NumberPerQuantityUnit` is unset or 1; or with a reactant that writes only
  volumes, such as `L(r)@EC`, where `L` can sit in a complex on a surface.
  Such a reactant runs where every compartment has the same size, and beside
  reactants that write only volumes where it is listed first or the volumes the
  rule writes have one size. NFsim takes a reactant's volume factor from the
  compartments its pattern writes, BioNetGen from the species, which can be on
  the surface. Write the species compartment (`@PM:L(r)`), put a molecule on
  the surface into the pattern, or, beside reactants in volumes, list it
  first.

Simulate a refused model's network with `method="ode"` or `method="ssa"`.
Three more limits apply:

- A parameter write is refused, by `NfsimSession.set_param` before or after
  `initialize()`, and by a `Simulator(method="nf")` run whose model has a
  changed parameter. BioNetGen writes each compartment's size into the XML as a
  number, so NFsim cannot tell which parameter a size was given by, and a new
  value of that parameter would leave the size, and the volume factors NFsim
  takes from it, where they were. Write the value into the BNGL and generate the
  XML again.
- `NfsimSession.add_molecules`, `add_species`, `remove_species`,
  `set_species_count` and `get_species_count` are refused. They read a species
  pattern without its compartment, so a molecule they add sits in no
  compartment and reacts with nothing, and a count or removal by a pattern that
  names a compartment takes every compartment. `get_molecule_count`,
  `save_concentrations` and `restore_concentrations` work. To start from other
  counts, write them into the BNGL, or set them on the `Model` with
  `set_concentration` and run `Simulator(method="nf")`.
- A component with two bonds is refused, as in any model (below).

Both engines run most `Arrhenius` (energy) rules at BioNetGen's rates; see
[Arrhenius (energy) rules](#arrhenius-energy-rules) below for what each refuses.

NFsim also refuses any rate-law type it does not implement, such as `Hill` or
`Sat`: it implements `Ele`, `MM` and function rate laws only. Energy patterns
with no `Arrhenius` rule change no rate and run on both engines.

RuleMonkey also warns, with a `bngsim.RuleMonkeyWarning` when the simulator or
session is built, about constructs that are easy to misread: a rule whose
products can never be what it writes (BioNetGen makes no reaction for it, and
RuleMonkey never fires it), a Michaelis-Menten law over a pattern that matches
several species, `TotalRate`, and the like.

RuleMonkey refuses a rate law that evaluates to NaN, infinity or a negative
number when the run reaches it: `sqrt(k)` at k < 0 from the start, or
`k*(Obs - setpoint)` once `Obs` falls below the setpoint. The run raises
`bngsim.SimulationError`, naming the rule, its rate function, the value and the
time. A session that a refusal stops partway is no longer initialized: call
`initialize()` to run again. The same goes for a session edit (`add_molecules`,
`add_species`, `remove_species`, `set_species_count`) that makes a rate negative
or not finite. An edit refused for its arguments, such as an unknown molecule
type, changes nothing, and the session goes on. NFsim refuses these rate laws
too, but it checks a function like the second one as it sets up the run, and can
refuse it there while the rate is still positive. (`method="ssa"` on the
generated network runs a negative rate in reverse, with an `ssa.reverse_fire`
notice.)

RuleMonkey also refuses a parameter that evaluates to NaN, such as `sqrt(k)` at
k < 0. A run hands RuleMonkey every parameter you have changed as one change,
and RuleMonkey checks the parameters derived from them once, on the result. So
a valid point runs even where the way there passes through a NaN: from a = 1,
b = 2, with `d = sqrt(b - a)`, the point a = 5, b = 10 runs, though a = 5 alone
would make d NaN. In a `RuleMonkeySession`, set such parameters together with
`set_params`: one `set_param` at a time is checked after each call, and can be
refused on the way.

A changed parameter also reaches the parameters derived from it that use the
BNGL operators `**`, `!`, `~` and `~=`, which RuleMonkey reads as BNG2.pl does.
A change that reaches a derived parameter RuleMonkey cannot evaluate, such as
`1D3*k`, is refused, naming that parameter, and nothing is set. Write `1e3*k`, or
`1*k` to keep BNG2.pl's number: BNG2.pl reads `1D3` as 1.

In a function, an energy pattern or a `value=`, `1D3` is refused when the XML is
read, with a `ModelError`.

A network-free run starts from the numbers in the XML, and `method="ode"` and
`method="ssa"` from the model's. Where the two hold a parameter at different values, to
the eight digits of the XML, a `method="nf"` or `method="rm"` run is refused with a
`SimulationError` that names the parameter and both numbers. The usual causes:

- **BNG2.pl counts a zero written `0.0` as true in a parameter, and a model read from
  the `.net` does not.** With `x 0.0` and `c 5`, `if(x,c,7)` is 5 in the XML and 7 in the
  model. Write the zero as `0`. See
  [where BNG2.pl and BNGsim differ](../reference/expressions.md#logical-operators).
- **The two files were not written from one model**, or one was edited since. Write both
  again.
- **A parameter cancels to 0, up to rounding.** `a^3-b*b*b` with `a` and `b` equal can be
  1e-14 in one program and 0 in the other. Say what it is, as below.

Or say what the parameter is: `model.set_param("p", 5)` takes the XML's number, and
`model.set_param("p", 7, force_override=True)` keeps the model's. Every method then runs
on it. The second works for a parameter whose expression reads another, as `if(x,c,7)`
does. NFsim takes neither for a compartment model. Sessions have no model beside the
XML, so nothing is compared. A `RuleMonkeySession` works each parameter out as BNG2.pl
does. An `NfsimSession` works each out in full from its expression, or reads the whole
file as written where one of them is not what its expression gives (see
[Rounding in the XML](../reference/expressions.md)).

After `model.set_param("c", 4)` RuleMonkey, which works parameters out as BNG2.pl does,
has 4 for `if(x,c,7)`, so the `"rm"` run is refused still. NFsim takes the model's 7.

Both engines run on the parameters in full, as the network does, where the XML has
eight digits. See
[rounding in the XML](../reference/expressions.md#rounding-in-the-xml).

Both engines hold a fixed (`$`) species at the count it was seeded with, as
BioNetGen's network does: a rule that consumes it, binds it or changes its state
takes nothing from it, and a rule that makes more of it adds nothing. In a
session, an edit sets the count held from then on, as `set_concentration` does
on the network: after `set_species_count`, `add_species`, `remove_species` or
`add_molecules` changes a fixed species, it is held at the count the edit
leaves, and after a restore of a saved state (`restore_concentrations`,
`load_state`), at the count the state holds. The next `initialize()` seeds it
at its seeded count again. The
species is held in its own states: a free molecule of the same type in another
state is a species of its own and is not held. On NFsim a type may have two
fixed species in different states; RuleMonkey refuses that. Both hold only a
species of one particle molecule with no bonds, and refuse any other fixed
species.
Both tell which molecules are copies of a fixed species as BioNetGen does: for
`$C(s~0,s~1)` on equivalent components, a molecule that holds the states as
`(s~1, s~0)` is a copy and is held with the rest.

### Functions that read an observable outside their argument

In `fA(x) = k*(1+AC(x))*(1+0.01*MAB)`, `AC(x)` is read through the argument and
follows the molecule, but `MAB` is read outside it. NFsim keeps the value of such
a function on each molecule that holds it, and evaluates the function again on
all of them whenever a count it reads outside the argument has changed, so the
`MAB` term stays current. The same goes for `fB(x)*g()` where `g()` reads
`MAB`, and for a table function counted by an observable inside such a rate
law. Session edits (`add_molecules`, `add_species`, `remove_species`,
`set_species_count`) run on such a model too.

That costs time in proportion to the molecules that hold the function, at each
event that changes such a count. With 10,000 A and B, where `MAB` changes at
every binding, a run to t = 10 took about two minutes, on NFsim and on
RuleMonkey alike. A count that no rule changes, such as a total, costs next to
nothing.

A table function indexed by time inside a function with an argument is refused
by NFsim when the run starts, with a `bngsim.SimulationError`: NFsim would keep
each molecule's value until that molecule reacts.

A function with an argument that gives one of a rule's reactants a negative
rate, such as `k*(1+AC(x))*(20-MAB)` once `MAB` passes 20, is refused by NFsim
when it does: by the run, with a `bngsim.SimulationError`, or by the
`set_param` (a `bngsim.ParameterError`) or session edit that made it negative.
The error names the rule, the value and the time. NFsim refuses a negative rate
law without an argument the same way.

### Arrhenius (energy) rules

Both engines give an energy rule BioNetGen's rate, `exp(-(Ea0 + phi*dG))`, where
`dG` is the free-energy change of the reaction the rule writes, and `1-phi` for
the reverse half of a reversible rule. Energies are in units of RT. There is no
RT in the formula, and a parameter named `RT` is an ordinary parameter. A model
in kJ/mol divides by its own `RT` where it uses it.

**NFsim** expands each energy rule into conventional rules when it reads the
XML, one for each combination of the energy patterns around the bond or state
the rule changes. It runs a rule that makes or breaks one bond, or changes one
state. That includes a rule that binds two molecules of one type at a site the
type has once, when no energy pattern gives the binding a context, and a ring
closure written with only the
new bond, such as `A(y).B(y) <-> A(y!1).B(y!1)`. A `set_param` of `phi`, `Ea0`
or an energy changes the rates, after `initialize()` too.
In a model that declares compartments NFsim refuses every energy rule, when the
simulator or session is built (see [What each engine refuses](#what-each-engine-refuses)).

It refuses, when the run starts, naming the rule or the energy pattern and the
reason, an energy rule that:

- adds or deletes a molecule;
- makes or breaks more than one bond, makes or breaks a bond and changes a
  state, or changes two states;
- closes a ring whose other bonds it writes;
- has a filter on its products (`include_products`, `exclude_products`), or is
  reversible and has any filter, as the reverse half then needs it on its
  products (refused when the simulator or session is built);
- has a reactant molecule that no bond joins to what it changes, such as `E()`
  in `E() + A(s~0) <-> E() + A(s~1)`, or a context more than one bond from what
  it changes;
- joins or separates two molecules of one type at the same site, such as
  `A(a) + A(a)`, when an energy pattern gives the binding a context, or when
  the type has that site more than once, such as `A(a,a) + A(a,a)`, or
  `A(a) + A(a)` with molecule type `A(a,a)`, even if the copies differ in
  state or the rule only unbinds;
- writes a state, free, or a bond on a site its molecule type has more than
  once where NFsim cannot tell which copy it names, such as the free `t` in
  `A(h,t,t) + A(h,t,t) -> A(h!1,t,t).A(h,t!1,t)` (the message says
  "ambiguous symmetric context");
- writes a site free, with or without a state, or bound to anything, on a
  molecule next to what it changes, such as `y~P` in
  `A(b,c!1).C(a!1,y~P) + B(a)` where another rule binds `C.y`. A site written
  with a state that the model never binds runs (below).

It refuses, in the same way, an energy pattern that an energy rule sees and
that:

- has a molecule more than one bond from the bond or state the rule changes,
  or a ring;
- writes a site free, with or without a state, or bound to anything, on a
  molecule next to what the rule changes, at a site the model can bind;
- writes the site the rule binds or unbinds twice, once with the rule's bond
  and once free or bound to anything, such as `B(a!1,a)` for a rule that binds
  `B.a`.

It refuses an energy rule or an energy pattern that writes a state on a site
its molecule type has more than once, on a molecule next to what the rule
changes, such as `B(a!1,s~1!?)` or `C(a!1,y~P,y~P)` where the type has two
sites of that name (the message says the context cannot be put on the
reactant templates).

And it refuses an energy pattern whose molecules are joined only by `.`, such
as `B().C()`, in a model with any energy rule that makes or breaks a bond,
whatever molecules the pattern names.

In BioNetGen, `C(y~P)` asks for `y` in state `P` and free. To ask for the state
alone, write `C(y~P!?)`; NFsim runs that form next to the reaction center. On
a site the model never binds, such as a phosphorylation site that no rule
binds and that no seed species, observable or energy pattern writes bound,
"free" always holds, so NFsim drops it and runs `y~P` as written. The
message names an energy pattern by its id in the XML: `EP1` is the first in the
energy patterns block.

**RuleMonkey** runs an energy rule that makes one bond between two reactant
patterns, or breaks one within one, between molecules of two types, and does
nothing else. Where it can, it expands the rule at load. Elsewhere it computes
`dG` at each firing, as BioNetGen's network does per reaction, which costs more
per event the larger the complexes an event touches.

It refuses, naming the rule and the reason, an energy rule that:

- changes a state, or adds or deletes a molecule;
- makes or breaks more than one bond, or closes a ring;
- binds two molecules of one type;
- has more than two reactants, or include or exclude constraints;
- can't be expanded and has a bond that can reach an energy pattern joined only
  by `.`.

BioNetGen writes the reverse half of a reversible rule `X` as `_reverse_X`. So
two one-way rules named `X` and `_reverse_X`, mirror images with the same `phi`
and `Ea0`, read as one reversible rule, and RuleMonkey and NFsim give the second
`1-phi` where BioNetGen gives it `phi`. The XML BioNetGen writes is the same for
both, so neither engine can tell them apart: do not name a rule `_reverse_X`.

## Rate laws that read `time()`

**RuleMonkey** runs a function that reads the clock, and a table function
indexed by time, on absolute model time, as `method="ode"` and `method="ssa"` do.
`run(t_span=(5, 7))` starts from the initial state at t = 5, and `time()` reads 5
there. RuleMonkey integrates a clock-dependent rate between events, so a rate
like `if(time()>=6, k, 0)` turns on at t = 6.

RuleMonkey reads the clock as `time()`, a bare `time`, or `t` (or `t()`). A bare
`time` or `t` that names a parameter, observable or function means that symbol
instead. BNG2.pl accepts an observable named `time`, so `k*time` then reads its
count, while `time()` is still the clock. BNGsim reads a model the same way when
it decides whether the model reads the clock.

Only a function follows the clock. RuleMonkey works out a parameter, a seed
amount, an energy and a rate constant once, when it reads the XML, so it refuses
one that reads `time()`. BNG2.pl refuses `time()` in a parameter or a rate law
too, so only hand-edited XML has one. Write the rate as a function instead.

**NFsim** refuses a function that reads `time()`. It runs a table function
indexed by time on the time elapsed since `t_start`, as BNG2.pl's `simulate_nf`
does. It reads the table again at each of the table's x values, so a step table
(`method=>"step"`) is exact. For a linear table that ramps, NFsim places each
firing where the propensity integrated since the last firing reaches an
exponential draw, as `rm` and `ssa` do. While a table ramps, each firing costs a
few readings of every propensity instead of one.

**Large start times.** A model that reads neither `time()` nor a time-indexed
table runs on elapsed time on both engines, so event times stay small at a
large `t_start`. RuleMonkey does the same for a model whose functions read the
clock: it places events on elapsed time and reads the clock as `time()` plus the
start, while every time it takes or reports is model time. On RuleMonkey, a
model with a table indexed by time runs on model time, and RuleMonkey still places its events on
the time elapsed since each call, so its waiting times keep their precision.
`method="ssa"` has a rounding limit on a rate that reads `time()` at very large
times.

## How a rule's rate is counted

Both engines must count how many distinct reactions a rule stands for right
now. Getting it wrong changes a rate by a whole-number factor. NFsim and
RuleMonkey count the same way, so `nf` and `rm` agree.

**Symmetry factor.** A reactant pattern with a symmetry matches the same
reaction more than once: `A(b) + A(b) -> A(b!1).A(b!1)` matches each pair of
molecules in both orders. BNG2.pl writes the correction into the XML as
`symmetry_factor` for every rate-law type, and BNGsim applies it to elementary
rate constants, global and local functions, function products and
Michaelis-Menten laws. For Michaelis-Menten the factor goes on the substrate
count inside the law, not on the finished rate, since the law is not linear.
An enzyme-side symmetry needs no factor: BNG2.pl writes 1 there.

**Context patterns.** A reactant pattern the rule never modifies, such as a
multi-subunit scaffold, is counted once per complex, not once per way it
matches inside that complex.

NFsim before v2.0.2 lost that count for one shape of rule: a rate that is a
local function read on one reactant, beside a second reactant the rule does not
modify. It counted the second reactant once per match, so `%x:A(s~0) +
E(d!1).E(d!1) -> A(s~1) + E(d!1).E(d!1) f(x)` ran at 2k on homodimers and at 3k
on a ring of three, with no error, and `nf` refused such a rule. v2.0.2 counts
it once per complex in the rule's rate, but the picks NFsim made when the rule
fired still worked once per match, which v2.0.3 fixes. Where the function
differs between molecules, v2.0.2 fired the rule on the wrong ones. Where a
firing can be turned down, on the first reactant's own complex or by an
`include_reactants` or `exclude_reactants` filter, it turned down a complex that
holds more matches more often than its count allows, so the rule ran too slowly,
under an elementary rate as well: 30 substrates on a homodimer catalyst beside
one free catalyst turned over at 2/3 of their rate. `nf` now runs these rules as
the network does on the shapes measured: homodimers, rings of three and four,
`E(d!+)`, a catalyst written as part of a larger complex, a filter on rings of
two and three, and a product of two local functions beside a third, unmodified
reactant. `rm` runs the two-reactant rules the same way; it refuses a function
rate on three reactants.

**A local function tagged on a molecule the rule does not change.** BioNetGen's
network makes one reaction for each place a rule acts, meaning each set of
molecules the rule changes, however many ways the rest of the pattern matches
there. It takes the function's value at the first match it finds. Both engines
count that place once for each molecule the tag can land on. Where the
molecules the rule changes leave the tag more than one molecule to land on, the
two disagree, as for
`A(b!1,s~0).B%x(a!1) -> A(b!1,s~1).B%x(a!1) f(x)` on
`A(b!1,b!2,s~0).B(a!1).B(a!2)`, where each A carries two B's: both engines act
on such an A twice as often as the network does (630 against 393.5 in 1,000
complexes at t = 0.5, with f = k). Both engines refuse such a rule.

The tagged molecule is fixed when a chain of the pattern's bonds reaches it from
a changed molecule, and each bond leaves a component its molecule type declares
once, a component the rule changes, or one whose other copies the pattern lists
free (`A(b!1,b,s~0).B%x(a!1)`) or fixed in the same way
(`R%x(s!1).L(s!1,s!2).T(s!2)`, where the rule breaks the bond on L's other s).
A tagged molecule joined to the pattern only by `.`, or reached through any
other component declared twice, is refused. The test reads only the patterns
and the molecule types, so it refuses some rules that no species in the model
could match twice. A tag on a molecule the rule changes runs on both engines.
So does a tag in a reactant the rule does not change at all, such as a
catalyst: both engines count it once per complex. Where that reactant can match
molecules whose function values differ, the network prices the reaction at the
match BNG2.pl finds first, which follows the order molecules are written in the
seed species, and the engines may price it at another.

A tag on the whole pattern (`%x:A(...)`) runs on RuleMonkey. NFsim keeps only a
pattern's first molecule as its template and reads such a tag there, so on
NFsim that first molecule must be fixed in the same way: `%x:B(a!1).A(b!1,s~0)`
on the A above, with its two B's, ran at 633 on NFsim and 393 on RuleMonkey,
and NFsim refuses it. NFsim also enumerates a pattern from its first molecule
that carries a tag or a change. Where that molecule is one the rule does not
change, it must fix every changed molecule in the same way. In
`A%x(c!1).D(a!1,b!2).B(a!2,s~0) -> A%x(c!1).D(a!1,b!2).B(a!2,s~1) f(x)`, on a D
that holds two B's on its doubled b, NFsim changed 246 B's where the network
changes 393.5, and NFsim refuses it. Writing a changed molecule first,
`%x:A(b!1,s~0).B(a!1)` or `B(a!2,s~0).D(a!1,b!2).A%x(c!1)`, runs on both
engines at the network's rate.

**Rate laws of two local-function arguments.** BNG2.pl writes a rate law such as
`fA(x)*fB(y)`, like `f(x,y)`, as one function of two tags, and its network reads
each tag at the molecule it sits on. BioNetGen 2.9.5 and earlier make one
exception: a function the law calls whose own argument has the name of one of
the law's tags reads that tag whatever is passed to it, so `k*f1(x)*f1(y)` with
`f1(x)` declared runs as `k*f1(x)^2`. BioNetGen 2.9.6 reads `f1(y)` at `y`, and
so does RuleMonkey since 3.14.3. Where `f1` is 2 at an A and 4 at a B, `A%x(b) +
B%y(a) -> A%x(b!1).B%y(a!1) k*f1(x)*f1(y)` binds each pair at `8k` on a 2.9.6
network: from 1,000 of each at `k = 1e-4`, 615.4 bound at t = 2, where
RuleMonkey binds 616.1. A 2.9.5 network binds at `4k`, 444.4. To get one rate
from every BioNetGen version, give the called function an argument name the law
does not use as a tag. RuleMonkey takes such a law apart into a factor for each
place a tag sits, splitting at `*` and `/` and through the functions it calls,
and runs it at the network's rate: `A%x(b) + B%y(a) -> A%x(b!1).B%y(a!1)
fA(x)*fB(y)` binds 441.3 of 1,000 pairs at t = 2 where the network binds 444.4.
So does a `FunctionProduct` with a factor of two tags, or two factors that read
the same tag. RuleMonkey refuses, when it reads the XML, a law it cannot take
apart this way: a sum or a built-in function of tags in two reactants
(`k*(SA(x)+SB(y))`, `exp(SA(x)-SB(y))`), and two tags in one reactant
(`FunctionProduct("fA(x)","fC(y)")` on `A%x(c!1).C%y(a!1)`). RuleMonkey 3.14.0
ran all of these at the wrong rate, about half the network's, or never fired
them, and bngsim refused them then. Since 3.14.3 the refusal also takes one
function called at two tags of one reactant: with `g(x) = 1+SA(x)+3*SC(x)`,
`A%x(c!1,s~0).C%z(a!1) -> A%x(c!1,s~1).C%z(a!1) k*g(x)*g(z)` runs at `8k` on a
2.9.6 network, and RuleMonkey 3.14.2 ran it at `4k`, as a 2.9.5 network does.
RuleMonkey 3.14.3 also refuses a law that reads an observable through an
argument that names no tag, such as `nA(1)` or `nA(k)` with `nA(x) = 1+SA(x)`.
BioNetGen reads `SA(1)` in species 1 of its network: on the pairs above,
`k*nA(1)*fB(y)` with `fB(y) = 1+SB(y)` binds 444.4 of 1,000. RuleMonkey 3.14.2
read `SA` at the law's other tag, `y`, and bound 282.5.

NFsim fails when the run starts on a function declared with two arguments, on a
product of tags in two reactants not written as a `FunctionProduct`, and on a
`FunctionProduct` with both tags in one reactant, a factor of two tags, or a
factor of none. It runs `fA(x)*fB(y)` with both tags in one reactant at the
network's rate.

**An observable read through a tag and bare in one function.** In
`f(x) = k*(Aon + Aon(x))`, BioNetGen's network reads the bare `Aon` as the
system-wide count. RuleMonkey reads both at the tagged molecule: on
`A%x(s~0) -> A%x(s~1) f(x)` that is 0, so the rule never fired (500 A's on at
t = 1, where the network gives 1037.2), with only a warning. bngsim refuses the
model on RuleMonkey wherever RuleMonkey reports such a read, even in a function
no rule uses. NFsim runs it as the network does.

**A component with two bonds.** BioNetGen allows a component more than one
bond (`A(b!1!2)`), and a rule whose reactant does not write a component free,
such as `A(b!?) + C(a) -> A(b!1).C(a!1)`, gives it a second bond where it is
bound already. Neither engine holds more than one bond per component.
RuleMonkey refuses a species, observable or rule pattern that writes two bonds
on one component when it reads the XML, and stops the run at the firing that
would make one, naming the rule. NFsim cannot run any of them: on such a
species it ended the Python process, with exit code 1 and no error; it fails to
load a model with such an observable; it dropped such a rule with a message only
its log held; and it never made the bond of a rule that binds a component where
it is bound already (0 bound where the network binds 99.9). NFsim also makes no
bond where a rule binds a component and deletes the molecule bound there:
`A(b!1).B(a!1) + C(a) -> A(b!2).C(a!2) k DeleteMolecules` deletes the B and
binds no C, where the network binds 50.0 of 100 at t = 10 (RuleMonkey 3.14.1
runs it right). bngsim refuses each of these on NFsim. Give the molecule one
component for each bond (`A(b1,b2)` or `A(b,b)`), or write the component a rule
binds free on its reactant (`A(b)`) to bind only a free one.

**A reactant joined only by a dot.** In `F().G()` the dot says the two
molecules are in one complex and names no bond between them. Both engines run
`A(s~0) + F().G() -> A(s~1) + F().G() k` once per complex that holds the
pattern, as BioNetGen's network does. (Before RuleMonkey 3.15.0 `rm` never fired
such a rule, and bngsim refused it.) With three or more reactants RuleMonkey
refuses a pattern in pieces, whether the rule modifies it or not; run such a
model on `nf`.

**`TotalRate`.** The rate law gives the rule's whole rate, so no symmetry factor
is applied. Two cautions: BioNetGen does not implement `TotalRate` for networks,
so `generate_network` writes the law into the `.net` as an ordinary rate
constant, and there is no network result to check a network-free run against.
BNG2.pl also rejects `TotalRate` on saturable, Michaelis-Menten, Hill and
Arrhenius laws, and on local functions.

**Filters.** `include_reactants`, `exclude_reactants`, `include_products` and
`exclude_products` are tested when a rule fires: the engine picks reactants,
works out the products, and drops the firing if a filter excludes either. That
gives the network's rate wherever the rate is proportional to the reactant
counts, which holds for a rate constant, a function and a local function. The
rate laws below would run at the wrong rate, so they are refused:

- *Michaelis-Menten*, on both engines. The substrate a filter excludes still
  counts in the law, so it saturates the enzyme. With half the substrate
  excluded, a rule at S = 200 and Km = 50 ran at 60% of its rate. Write the
  condition in the pattern instead: `S(e,q~0)` for `S(e)` with
  `exclude_reactants(2,S(q~1))`.
- *`TotalRate`*, with a filter on the products on `nf` and with any filter on
  `rm`. The law states the whole rate, and each dropped firing is lost from it.
  `nf` picks reactants that pass the reactant filters, so those keep the rate.
- *`Arrhenius`* (energy rules), with a filter on the products on `nf`, which
  NFsim would leave off the rule, and with any filter on `rm`.

**Michaelis-Menten rules that match several species.** Both engines apply one
law to all the matches of a rule's patterns. BioNetGen's network writes one
reaction for each species, each with a law of its own. With two substrate
species at 100 each and Km = 50, the network runs 1.7 times as fast as either
engine. `rm` warns about such a rule; `nf` does not. To get the network's
reading, write a rule for each species. To have the species compete for the
enzyme, write the mechanism: `S + E <-> SE -> P + E`.

**Deleting a whole complex, and `MatchOnce`.** A rule that deletes a whole
species without `DeleteMolecules` (`A(d!1).A(d!1) -> 0`, or `M() -> 0` on a
complex holding two `M`) removes the complex once, at the rule's rate, however
many matches it holds. That is what BioNetGen's network does, and what
`{MatchOnce}` asks for. NFsim gets it by firing such a pick with probability
1/m, where m is the number of matches in the picked complex. A `TotalRate` rule
is not thinned. RuleMonkey counts a whole-complex deletion once per complex.

On `nf`, a complex may hold two matches when the pattern has two or more
molecules, or is one molecule that does not list free every component some bond
in the model touches. There, `nf` refuses a Michaelis-Menten law, which is not
linear so the thinning can't correct it, and a local function read on one
molecule (`A%x()`), whose value can differ between the matches. A local function
read on the whole species (`%x:A()`) runs.

One case is not handled on `nf`: a `MatchOnce` pattern that matches one molecule
twice through a component the type declares twice.
`{MatchOnce}S(b~0) -> S(b~1) k` on `S(b~0~1,b~0~1)` runs at 2k on `nf`, where
BioNetGen's network runs it at k. `rm` refuses it.

On `rm`, RuleMonkey decides for itself whether a complex may hold two matches of
a `MatchOnce` reactant the rule changes, and refuses the rule if it may. It
runs the rule when the rule changes no component the molecule type declares
twice, and no chain of the kinds of bond the seed species and rules make leads
from the pattern to a second molecule of a type the rule changes. So
`{MatchOnce}L(r!1).R(l!1,Y~0) -> L(r!1).R(l!1,Y~P)` runs when `L` and `R` each
have one bond site, while a pattern of two subunits of a homodimer is refused. The test errs
toward refusing: it looks at molecule types and bonds, not at the species
themselves. For example, `{MatchOnce}S(b~0,b~1) -> S(b~1,b~1)` is refused,
though no `S` can match it twice. A `MatchOnce` reactant the rule only reads, or
deletes whole, runs. A session refuses `add_species`, `set_species_count` or
`load_state` when the species would let a complex hold two matches of a
`MatchOnce` reactant it runs, and changes nothing.

## Sessions

For work that changes parameters or molecule counts between segments, use a
session:

```python
from bngsim import NfsimSession, RuleMonkeySession

with NfsimSession(xml_path) as nf:
    nf.set_param("kf", 0.02)
    nf.initialize(seed=42)
    result = nf.simulate(0, 100, n_points=101)

with RuleMonkeySession(xml_path) as rm:
    rm.set_param("kf", 0.02)
    rm.initialize(seed=42)
    result = rm.simulate(0, 100, n_points=101)
```

- **NFsim's session clock is elapsed time.** A `set_param` reaches every rate
  constant, Michaelis-Menten `kcat` and `Km`, and function, before or after
  `initialize()`.
- **RuleMonkey's session clock is model time.** `current_time`, `step_to`, the
  clock read through `evaluate`, and the time in a `save_state` snapshot are all
  model time. `initialize(seed, t_start=5)` puts the seed state at t = 5. Left
  unset, the first `simulate` sets it from its own start, for a model that reads
  the clock, if nothing has moved the session first. A segment that starts at
  `current_time` runs on the clock. One that starts elsewhere continues from
  `current_time` and is labeled with the times you asked for. A model that reads
  the clock refuses that, since its rows would not match the times it read.
- **On both, a `set_param` after `initialize()` keeps the live pool** and holds
  from `current_time` on. A protocol that equilibrates, then switches a stimulus
  on with a parameter, runs on either. RuleMonkey takes a parameter only while no
  session is live, so a `RuleMonkeySession` saves its state, takes the value and
  loads the state back; the pool, the clock, the event count and the random
  stream go across unchanged. `clear_param_overrides()` works the same way.
  A seed amount the parameter reaches moves only the next `initialize()`: a
  fixed (`$`) species stays at the count it has, as in BNG2.pl's
  network SSA, and a first `simulate` that moves an unset start keeps the seed
  state `initialize()` made.
- On both, `solver_stats["n_steps"]` counts the events since `initialize`, not
  the segment's alone.

## What an NFsim run changes in your process

NFsim runs inside your Python process, so a few of its effects are process-wide:

- **The working directory is not changed.** BNGsim makes each relative TFUN
  `file=` path absolute against the XML's directory, so a table beside the XML
  loads wherever you run from. A failed load names the file.
- **C++ `std::cout` and `std::cerr` are redirected during an NFsim call,** so
  BNGsim can use NFsim's output in its error messages. Both are restored when
  the call ends, however it ends. C++ output from another thread during the call
  is captured too. C `printf` and Python's `print` are not affected.

Random numbers are not shared. Every draw of a run, including the choice of
which molecule a rule fires on, comes from that session's own generator. A
seeded session reproduces its trajectory even if other sessions are prepared or
run between its `simulate()` calls. In bngsim 0.19.0 and earlier, the choice of
molecule came from one generator for the whole process, which every
`initialize()` and `run()` reseeded. Interleaved sessions then moved one
another's trajectories in aggregation models such as BLBR and TLBR. That
generator also ran in step with the session's own, which biased which reactant a
bimolecular rule picked.
