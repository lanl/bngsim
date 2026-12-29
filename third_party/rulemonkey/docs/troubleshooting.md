# Troubleshooting / FAQ

The questions below come up often enough that they're worth pulling
into one place rather than scattering them across the changelog,
header comments, and the model-semantics doc.

## Loading the model

### "ERROR: Unsupported BNGL feature: …"

`rm_driver` refuses by default if the model uses a BNGL construct RM
cannot honor (compartments, Sat / Hill rate laws, Arrhenius energy rules
that change a state, make two bonds, close a ring, join a homodimer, carry
include/exclude constraints or meet an energy pattern joined only by `.`,
`population` molecule types,
multi-molecule Fixed species,
n-ary rules outside the implemented shape, …).  Each refusal names the
offending element and gives per-feature guidance.  (`FunctionProduct` rate laws, and
`Arrhenius` energy rules that make or break one bond, with connected energy
patterns and reactant context of any shape, are implemented — see
[`model_semantics.md`](model_semantics.md).)

Two ways forward:

- **Fix the model.**  Most refusals come with a concrete suggestion
  (e.g. "rewrite Sat() as MM(kcat, Km)").  See
  [`model_semantics.md`](model_semantics.md) for the full table.
- **Run anyway.**  Pass `--ignore-unsupported` to the CLI; the
  features are demoted to warnings.  The trajectory will run but
  may diverge from BNGL semantics — each warning explains exactly
  how.

### "Rule '…' has N reactant patterns, …"

Rules with three or more `+`-separated reactants — `A + A + A -> P`,
`A(s,d!1).D(d!1) + A(s) + A(s) -> P` — are simulated when the rate law is
elementary, there are at most 6 patterns, and each pattern is one connected
piece: a single molecule or a `.`-joined complex whose molecules are bonded
to each other.  See [`model_semantics.md`](model_semantics.md) for the
propensity and sampler.

This error means the rule falls *outside* that.  The message says which of
the three it hit:

- **"past the engine's n-ary limit of 6"** — split the rule.
- **"one of them a disconnected complex"** — a `.`-joined reactant whose
  molecules share no bond, such as `A(s).D(d!+)`, which means "these two
  molecules, anywhere in the same complex".  The n-ary path reaches a
  pattern's non-seed molecules by following its bonds, so it cannot place
  them.  Write the bond explicitly (`A(s,d!1).D(d!1)`) if that is what you
  meant.
- **"under a '…' rate law"** — in practice `Function`, i.e. a global or
  local rate function on a rule of 3+ reactants.  The n-ary path
  implements elementary (mass-action) rates only.  (`MM` cannot reach RM
  at all: BNG2 refuses to write XML for it, with "Michaelis-Menton type
  ratelaw require exactly 2 reactants".)

In every case, rewrite as a sequence of at most bimolecular steps:

```
# instead of:  r: A(s) + A(s) + A(s) -> P()  k
r1: A(s) + A(s) <-> A2(a)      kf, kr
r2: A2(a) + A(s) -> P()        k2
```

Before issue #24 was fixed, *any* rule of three or more reactants was
silently skipped: it scored zero embeddings, held zero propensity, and never
fired, while every other rule behaved normally.  Mass stayed conserved, so
nothing in the trajectory looked wrong; the only way to notice was to run
the same XML through NFsim, which does fire the rule.  That is why the
remaining unsupported shapes are a hard refusal rather than a warning.

`--ignore-unsupported` runs the model anyway, with the rule still inert —
useful only to confirm the rest of the model is unaffected.

### "Rule '…' marks its reactant … MatchOnce, where RM may count two reactions on one complex"

BioNetGen makes one reaction per species from a `{MatchOnce}` reactant, at
the first match it finds, and RM counts one per placement of the rule's
reaction center (issue #153). They agree only where no complex holds two
placements, so RM refuses the rule anywhere else. The message gives the
reason:

- **"the pattern does not list A(b) free, and a complex may hold a second
  A through the bond A(b)-A(b)"** — the pattern may match a molecule inside
  a complex that holds another of its type, and the message gives the bonds
  that could link them (`U(a)-V(b), V(c)-U(a)` for a chain through a `V`).
  If the rule was only ever meant for a molecule not bound there, the
  pattern should say so, `{MatchOnce}A(b,s~0) -> A(b,s~1)`, and RM runs
  it. That is a different rule, not a way round the refusal. A pattern of
  two or more molecules gets the same reason, for whichever of its
  molecules the rule changes:
  `{MatchOnce}J(d!1,s~0).J(d!1,s~0) -> J(d!1,s~1).J(d!1,s~0)` on a `J`
  homodimer can change either subunit.
- **"the rate law tags X per molecule, the pattern does not list X(y)
  free, …"** — the rule's local function is tagged on a molecule of the
  pattern the rule does not change. RM counts one reaction per tagged
  molecule a placement reaches, so a complex holding a second `X` holds a
  second reaction even when the rule changes one `Y`. BioNetGen makes one
  reaction there with or without `{MatchOnce}`, so dropping the attribute
  does not bring the two into line; see "A per-molecule tag on any
  molecule of a pattern" in [`model_semantics.md`](model_semantics.md).
- **"the rule changes S(b), which S declares 2 times"** — one molecule
  holds a match on each copy of `b`. RM refuses this even where the
  pattern's states single out one copy (`S(b~0,b~1)`), which is
  conservative.

`--ignore-unsupported` runs the model counting each placement, which is the
rate BioNetGen gives without `{MatchOnce}` for every reason above but the
rate law's tag. To get BioNetGen's first-match rate, generate the network
and run it with `method=>"ode"` or `"ssa"`.

The same reasons come back from `add_species`, `set_species_count` and
`load_state` as an exception, when the species or saved state holds a kind
of bond the session could not make before and so lets a complex hold two
matches of a MatchOnce reactant RM was running. `--ignore-unsupported`
does not reach these.

### "WARN: … Rule '…' writes molecules … RM never fires it"

The rule's right-hand side can never be true, so it does nothing, in RM as
in BioNetGen, which generates no reaction for it (issue #105). Two shapes:

- **"writes molecules into one product pattern that nothing in the rule
  brings into one complex"** — `A(s~0) + B(a) -> A(s~1).B(a)`. The `.`
  says A and B end up in one complex, but they start in different ones and
  the rule adds no bond between them. The same holds when the rule creates
  one of them unbonded: `A(s~0) -> A(s~1).B(a)`. You almost certainly meant
  a bond (`A(s~1,b!1).B(a!1)`) or a `+`.
- **"writes molecules that start in one complex into different product
  patterns"** — `A(s~0).B(t~0) -> A(s~1) + B(t~1)` on an A bonded to a B.
  The `+` says they come apart, but the rule deletes nothing that could
  part them. Write the bond and delete it (`A(s~0,b!1).B(t~0,a!1) ->
  A(s~1,b) + B(t~1,a)`), or a `.`. With the deprecated `-no-bscb` the `+`
  between product patterns is not tested, and this rule fires.

This is a warning, unlike the n-ary refusal above. There RM would silently
do something BioNetGen does not; here it does exactly what BioNetGen does,
and the model runs as BioNetGen runs it. The warning is there because the
rule is almost surely a mistake.

### "Cannot resolve value '...'"

The XML referenced a parameter or expression the loader couldn't
resolve.  Most common causes:

- Typo in the BNGL parameter name.
- Forward reference that the parser's iteration cap can't resolve
  (the cap is `parameter_count + 4` passes; cycles never resolve).
- A rate-law expression using a function the expression evaluator
  doesn't know.  Standard math built-ins (`exp`, `ln`, `sqrt`, `if`,
  `min` / `max`, `pow`, …) are provided by ExprTk; user-defined global
  functions need a matching `<Function>` block in the XML.

### `… reads time(), but RuleMonkey fixes this value when it loads the model, as if time() were 0`

A value that RuleMonkey works out once, when it loads the model, calls
`time()`. Such values are a parameter's `value` or `expr`, a seed species'
amount, an energy pattern's energy, and the rate constants of an
elementary, Michaelis-Menten or Arrhenius rate law:

```
parameter 'k' (1e-4*time()) reads time(), but RuleMonkey fixes this value when it loads the model, as if time() were 0: to make a rate change with time, write it as a function, such as f() = k*(1+time())
XML: rule 'RR1' (R1): rate constant (1e-4*(1+time())) reads time(), but RuleMonkey fixes this value when it loads the model, …
```

RM has no clock when it loads the model, so it used to read `time()` as 0
there and keep that number for the whole run, without a word: a parameter
`1e-4*time()` was 0, so its rule never fired (issue #204). BNG2.pl refuses
`time()` in a parameter and written into a rate law, so the XML was most
likely written or edited by something else. To make a rate change with time, write it as a
function and use the function as the rate law, as BNG2.pl requires:

```
begin functions
  f() = k*(1+time())
end functions
begin reaction rules
  R1: A(b) + B(a) -> A(b!1).B(a!1) f()
end reaction rules
```

### `XML: rule '…': <StateChange site="…"> names no component of the rule's reactant patterns`

An operation in a rule's `<ListOfOperations>` names an id that no pattern
of that rule holds, or a state its component does not declare, or is not
an operation at all. BNG2 writes each operation against its own rule's
ids:
- a `StateChange` names a reactant component and a state its type
  declares; a `PLUS` or `MINUS` steps through the states a component
  declares;
- a `DeleteBond` names two reactant components the pattern bonds to each
  other;
- an `Add` names a product molecule the rule does not map from a reactant,
  once, with components and states its type declares;
- an `AddBond` names two components, each a reactant component or one of
  a molecule an earlier `Add` of the rule makes;
- a `Delete` names a reactant molecule or a whole reactant pattern.

The message quotes the operation's attributes, so you can find it in the
XML. It comes from XML written or edited by something other than BNG2;
regenerate the XML with `writeXML()`. RM refuses it rather than run the
rule doing other than the XML says, which it used to do.

Two forms do come from BNG2.pl 2.9.5, and their messages say so:

- `... finalState="?"> sets A(s) to no declared state`. BNG2 writes it for
  a product component written `~?` where the reactant does not write `~?`,
  as in `A(s~0) -> A(s~?)` or `A(s) -> A(s~?)`. Its network then holds
  species whose component is in the state `?`, which the molecule type
  does not declare (RuleWorld/bionetgen#368). NFsim exits on such XML
  too. Write the product component as the reactant writes it, or give it
  a state its type declares.
- `<AddBond site1="RR1_PP1_M1_C2"> names A(y), which the product lists and
  its labeled reactant does not (or lists fewer of)`. BNG2 writes it for a
  rule whose labeled reactant omits a component its product bonds, as in
  `A%1(x) + B(a) -> A%1(x,y!1).B(a!1)`, and its network then binds `A(x)`
  instead (RuleWorld/bionetgen#369); for `P(b,b)`,
  `P%1(b) + B(a) -> P%1(b,b!1).B(a!1)` gets the same message. NFsim exits
  on such XML too. List the component on the reactant as well:
  `A%1(x,y) + B(a) -> A%1(x,y!1).B(a!1)`.

### `XML: …: molecule '…' is of type '…', which the model does not declare`

A molecule of a seed species or of a pattern (of an observable, a rule's
reactant, product or constraint pattern, or an energy pattern) is of a
molecule type that the XML's `<ListOfMoleculeTypes>` does not declare:

```
XML: species 'S1' (A(b)): molecule 'S1_M1' is of type 'Zed', which the model does not declare
XML: observable 'O1' (AB): molecule 'O1_P1_M1' is of type 'Zed', which the model does not declare
```

BNG2.pl refuses a model that uses a molecule type it does not declare, and
where a model has no `molecule types` block, BNG2.pl declares every type it
uses, so the XML it writes always declares every type. The message names
the species, observable, rule or energy pattern, and the molecule's id, so
you can find it in the XML. It comes from XML written or edited by
something other than BNG2; regenerate the XML with `writeXML()`. For a seed
species, RM used to load such a model and then crash when the run started
(issue #205).

### `XML: …: <Bond id="…" site2="…"> names no component of its pattern` (or `of its species`, or `bonds a component to itself`)

A `<Bond>` of a pattern (of an observable, a rule's reactant, product or
constraint pattern, or an energy pattern) or of a seed species names a
site that is not one of that pattern's or species' own components, or
bonds a component to itself:

```
XML: observable 'O1' (AB): <Bond id="O1_P1_B1" site2="O1_P1_M2_C9"> names no component of its pattern
XML: species 'S2' (A(b!1,s~0).B(a!1)): <Bond id="S2_B1" site2="S2_M2"> names no component of its species
XML: rule 'RR1' (flip): <Bond id="RR1_RP1_B1" site1="RR1_RP1_M1_C1" site2="RR1_RP1_M1_C1"> bonds a component to itself
```

BNG2 names a bond's two sites by the ids of two distinct components of the
bond's own pattern or species. The message names the observable, rule,
energy pattern or species, and quotes the bond, so you can find it in the
XML. It comes from XML written or edited by something other than BNG2;
regenerate the XML with `writeXML()`. RM refuses it rather than drop the
bond and match the pattern, or make the species, without it, which it used
to do.

### `XML: …: <Bond id="…" site1="…"> bonds A(b), which an earlier <Bond> of the pattern already bonds` (or `of the species`)

A seed species or a pattern (of an observable, a rule, a constraint or an
energy pattern) has a component with more than one bond, as `A(b!1!2)`.
BNGL allows it, and BNG2 writes it as two `<Bond>` elements that name the
same site:

```
XML: species 'S1' (A(b!1!2).B(a!1).B(a!2)): <Bond id="S1_B2" site1="S1_M1_C1"> bonds A(b), which an earlier <Bond> of the species already bonds: a component with more than one bond (A(b!1!2) in BNGL) is not supported
```

RuleMonkey gives a component at most one bond, so it cannot run such a
model. It used to load it without a word, and the second bond replaced the
first: a seed `A(b!1!2).B(a!1).B(a!2)` made no such complex. NFsim 2.0.1
exits on this XML too. To run the model here, give the molecule one
component per bond, `A(b1,b2)` or `A(b,b)`, so that each bond has its own
site.

### `XML: species '…': molecule '…' has a component '…', which molecule type '…' does not declare` (or `gives component '…' the state '…'`)

A molecule of a seed species names a component that its molecule type does
not declare, names a component more times than the type declares it, or
gives a component a state that the type does not declare for it:

```
XML: species 'S2' (A(b!1,s~0).B(a!1)): molecule 'S2_M1' has a component 'q', which molecule type 'A' does not declare
XML: species 'S2' (A(b!1,s~0).B(a!1)): molecule 'S2_M2' has 2 components named 'a', but molecule type 'B' declares 1
XML: species 'S2' (A(b!1,s~0).B(a!1)): molecule 'S2_M1' gives component 's' the state '9', but molecule type 'A' declares only s~0~1
XML: species 'S2' (A(b!1,s~0).B(a!1)): molecule 'S2_M2' gives component 'a' the state '1', but molecule type 'B' declares no states for it
```

BNG2.pl writes no such species, so the XML was written or edited by
something else; regenerate it with `writeXML()`, or correct the species in
the XML against the `<MoleculeType>` the message names. RM used to load
such a model without a word and make the molecule with that component in
its first declared state, so the run started from initial conditions other
than the ones the XML gives (issue #209).

### `XML: observable '…': unknown quantity relation '…'`

A pattern of a Species observable carries a `relation` other than the five
BNG2.pl writes to XML: `==` (BNGL's `=` or `==`), `<`, `<=`, `>` and `>=`.

```
XML: observable 'O3' (eq0): unknown quantity relation '!='
```

BNG2.pl writes no other relation (its BNGL parser rejects `R()!=1`), so the
XML was written or edited by something else; regenerate it with
`writeXML()`. RM used to load such a pattern and count no species on it
(issue #218).

### `rule '…': makes a bond on A(b), which is bound already, at t=…`

The same limit, met during a run. A rule's reactant does not write the
component free, as `A(b!?) + C(a) -> A(b!1).C(a!1)` does, so it can match
an `A` whose `b` is already bound, and BNG2 then gives `b` a second bond
(its network holds `A(b!1!2).B(a!1).C(a!2)`). No pattern of the XML shows
it, so RuleMonkey refuses at the first firing that would do it, and the
run, ensemble or session stops there. If the rule should bind only a free
`b`, write it free on the reactant: `A(b) + C(a) -> A(b!1).C(a!1)`. A rule
that moves a bond is not affected: one that breaks the old bond, as
`A(b!1).B(a!1) + C(a) -> A(b!2).C(a!2) + B(a)` does, or one that deletes
the old partner, as `A(b!1).B(a!1) + C(a) -> A(b!2).C(a!2) DeleteMolecules`
does.

### "ExprTk compilation failed for expression: '...'"

A rate-law / function / parameter expression could not be compiled by
the ExprTk evaluator.  Common causes:

- A built-in math function called with the wrong arity (e.g. `pow(x)`
  with one arg instead of `pow(x, y)`).
- A reference to a name that is neither a parameter, an observable, nor
  a declared global function.
- A genuine syntax error in the BNGL expression.

The ExprTk parser message after the `—` pinpoints the offending token.

### "… is not part of a BNGL expression" or "… is more than one statement to ExprTk"

The expression uses something from ExprTk's own language that BNGL does not
have, such as an assignment (`k := 5`), a `;`, a `var` declaration or two
expressions with no operator between them.  BNG2.pl refuses nearly all of
these, so they usually come from hand-edited XML.

The exception is `~`.  BNG2.pl accepts `~(x)` as logical NOT and writes it
into the XML as it stands, but in a function its own simulators and NFsim
refuse the model, and so does RuleMonkey.  Write `if(x, 0, 1)` there.  In a
derived parameter `~(x)` works (see `model_semantics.md` § "Parameter
overrides").

### "… has 2 tfun() calls in one expression"

BNG2.pl accepts a function such as `f() = tfun('a.tfun', A) + tfun('b.tfun', B)`
and its own simulators run it, but it writes only the first table into the
XML.  Give each `tfun()` a function of its own, `g() = tfun('a.tfun', A)` and
`h() = tfun('b.tfun', B)`, and write `f() = g() + h()`.

RuleMonkey 3.15.0 and earlier ran such a function as the first table's value
alone, without the rest of the expression and without an error (issue #263).
NFsim puts the first table's value in place of both.

### Differs from NFsim by a small but reproducible amount

RuleMonkey applies **strict BNGL semantics**: the `+` holds on both sides
of a rule, as in BioNetGen's network (`block_same_complex_binding =
true`).  NFsim differs on each side.

- **Reactant side.** NFsim blocks same-complex binding only when run with
  `-cb` or `-bscb`.  BioNetGen's `simulate_nf` passes `-cb` by default
  (`complex=>1`), so an NFsim run made through BNG2.pl blocks it too.  Run
  directly with neither flag, or through `simulate_nf` with `complex=>0`,
  NFsim keeps no complex bookkeeping and bimolecular rules fire inside a
  complex.  BNGL does not define that mode, and trajectories made in it
  diverge from RM's on any model with same-complex binding shapes.
- **Product side.** Even with `-cb` or `-bscb`, NFsim 1.14.3 does not
  always test the `+` between product patterns: a unimolecular `+` rule
  that breaks a ring bond fires although the products stay connected,
  where BioNetGen generates no reaction (RuleWorld/nfsim#61).  RM does what
  BioNetGen does, so a model that breaks ring bonds can differ from NFsim
  whatever its flags.  The BNG2-oracle suite (`tests/bng_oracle`) checks RM
  against BioNetGen on such rules.

To reproduce an NFsim run made with neither flag, run NFsim itself.
RuleMonkey's `-no-bscb`
(`set_block_same_complex_binding(false)` on the in-process API) copies
the mode, but it is deprecated, prints a warning saying so, and will be
removed in 4.0 (issue #139).

See `model_semantics.md` § "Strict BNGL semantics" for the precise
LHS-`+` and RHS-`+` rules RM enforces.

A function can also differ, where it depends on more than eight digits of a
parameter.  BNG2 writes `third 1/3` into the XML as 0.33333333.  NFsim takes
`if(third*3==1,100,10)` for 10, and RuleMonkey takes it for 100, as BNG2's
own simulators do (issue #269; up to 3.15.1 RuleMonkey gave 10 too).

### Function rate law goes negative

If a function rate law in your BNGL can evaluate to a negative number
during simulation, every stochastic simulator in the BioNetGen portfolio
refuses the run when it does:

- **NFsim 2.0.1** prints `The function you provided for functional rxn …
  evaluates to a value less than zero!  You cannot have a negative
  propensity (here <value>)!` and exits 1.
- **`run_network`'s SSA** (BioNetGen 2.9.5) prints `Negative rate detected
  in rxn_rate()` and exits 1.
- **RuleMonkey** throws, and `rm_driver` exits 1, with:
  ```
  ERROR: rule '<rule-id>' (<rule-name>): rate function '<fn-name>' evaluated
  to <value> at t=<time>; a rate must be a finite, non-negative number
  ```
  RuleMonkey refuses a NaN or infinite rate the same way.  Before issue
  #147 it clamped the propensity to zero, warned once per rule, and ran
  on, so a mis-authored model ran to completion and looked valid.

The refusal comes when the negative branch is reached, which may be at
`t=0` or partway through the trajectory.  `run_network`'s ODE stops on a
negative function rate too (exit 1).  In a paused session it also comes from
`add_molecules`, `add_species`, `remove_species` or `set_species_count`, if
the change makes the rate negative.  That ends the session, as a refusal in
the middle of a run does.

This shows up when a continuous-ODE rate term has been folded into a
single BNGL rule.  For example:

```
prod_X() = p_3 * scale * (Obs_I - I_b)   # ODE term: dX/dt += this
0 -> X()  prod_X()                       # SSA: rate can be negative
```

In the ODE this term provides decay when `Obs_I < I_b`; in SSA the
"production" reaction has no decay channel and the negative value is
not physically meaningful.

To make the model run identically on both engines, **split into two
sign-guarded reactions**:

```
prod_X_pos() = if(Obs_I > I_b, p_3 * scale * (Obs_I - I_b), 0)
prod_X_neg() = if(Obs_I < I_b, p_3 * scale * (I_b - Obs_I), 0)
0 -> X()  prod_X_pos()
X() -> 0  prod_X_neg() / Obs_X   # or whatever turns the rate into a per-mol rate
```

(The per-molecule conversion for the decay branch is model-specific —
ODE→SSA conversion isn't mechanical when the underlying term mixes
production and decay.)

See also `model_semantics.md` § "Rate laws / Function" for the
engine-side rule.

## Parameter overrides

### `set_param` had no effect on my run

Five things to verify:

1. **Did you call it before `run()` / `initialize()`?**  Mutators
   throw if a session is active — call `destroy_session()` first.
2. **Is the parameter name spelled exactly as it appears in the
   BNGL?**  `set_param` rejects names not declared in the loaded
   XML; if it didn't throw, the name matched.
3. **Are you on a build older than 3.7.0?**  Before 3.7.0 the override
   cascade re-resolved `<Parameter value=>`, which BNG2 emits as an
   already-evaluated number — so an override on a base parameter could
   not reach anything derived from it, and a seed species reading
   `concentration="<derived>"` silently kept its XML-time amount.  A
   dose scan looped over `set_param` ran the same dose at every point
   with no error.  Fixed in 3.7.0 (issue #23): the cascade now follows
   the `expr=` derivations.  Upgrade rather than working around it.

4. **Is a parameter in between written with `**`, `!`, `~` or `~=`?**  Up
   to 3.14.3 such a parameter kept its loaded value, with no error.  The
   cascade now reads those operators as BNG2 does, and refuses an override
   that reaches an expression it cannot evaluate.

5. **Does BNG2.pl read a parameter in between differently?**  Up to 3.15.0
   a parameter such as `if(x,c,7)` with `x 0.0`, which BNG2 2.9.6 counts as
   true and RuleMonkey as false, kept its loaded value when `c` was
   overridden, with no error (issue #258).  The override is now refused;
   see the next entry.

`set_param` cascades through derived parameter expressions, iterated to
fixed point (see `model_semantics.md` § "Parameter overrides"), so
`set_param("A_base", x)` propagates to `A_tot = A_base * A_factor`
automatically — and on through any `<Species concentration="A_tot">` to
the seeded population.

### `set_param` says a parameter "cannot be worked out"

```
parameter 'p' (c+2) depends on an overridden parameter and cannot be worked out: at the loaded parameters its expression gives 7 in RuleMonkey, and the XML has value="5" (override it as well to say what it is)
```

The XML gives `p` a number that its own expression does not, so RuleMonkey
cannot tell what `p` becomes.  The usual causes:

- A `value=` or `expr=` edited by hand, with the `value=` of the parameter or
  of what derives from it left as it was.  Regenerate the XML, or load the
  original and use `set_param`.
- An `==` that hangs on the last digit of a double, such as `x/6*6 == x`.
  Compare against a range instead.

Or pass the value you want for it in the same call:
`set_params({{"c", 4}, {"p", 4}})`.

Up to 3.15.1 some parameters were refused that RuleMonkey can work out, such
as `1-3*third` with `third 1/3` (issue #267) and `if(x,c,7)` with `x 0.0`
(issue #270).

### "the exponent of the number '1D3' is not marked by e or E"

BNG2.pl accepts `1D3`, `2F5` and `1G-2` as numbers.  RuleMonkey's evaluator
would read the first as 1 times a parameter `D3`, so it is refused by name in
a function, an energy pattern, a parameter and `evaluate_expression`.  Write
`1E3` in the BNGL and regenerate the XML.

### My seed-species count won't change

If the amount is parameter-driven, `set_param` on the driving parameter
is the right lever — it re-runs the model's own derivation. Check
`get_initial_amount("<pattern>")` between runs to see what the next run
will actually seed.

If the XML declares a bare literal (`<Species concentration="1000">`)
there is no parameter to override, so use `set_initial_amount(key,
amount)` instead. Note amounts truncate toward zero: pinning 12.9 seeds
12 molecules.

`initial_species()` dumps every seed species with its `concentration`
attribute, its resolved amount, and whether a pin is in force — start
there when a scan point isn't landing where you expect.

### `get_parameter` returned the parsed default after I called `set_param`

Fixed in 3.1.1.  If you're seeing this, you're on an older build.

## Save / load

### "State file schema fingerprint mismatch"

The XML the simulator was constructed from is structurally different
from the one used at `save_state` time (different molecule types,
different component names, or different allowed states).  The pool
serialization is keyed by integer indices into the schema, so a
mismatched XML would silently produce corrupt trajectories — RM
refuses loudly instead.

Fix: load with the same XML that was used to save.  Parameter
values, rate constants, and seed concentrations may legally differ
between save and load (e.g. resuming a checkpoint with new
`set_param` overrides) — only the schema needs to match.

### "State file is RM_STATE_V1 (pre-fingerprint format)"

V1 state files do not embed a schema fingerprint, so loading them
risked the silent-corruption mode above.  3.1.1 refuses V1 files
explicitly.  Re-save with the current build to get a V2 file.

### `State file '…': the file ends before …` (or `… is N, outside [lo, hi]`, `… whose bond partner is …`, …)

RuleMonkey checks the whole state file before it takes any of it.  A
file that ends early, holds text where a number belongs, or describes a
pool that cannot exist is refused with the file's path and the first
thing wrong.  "Cannot exist" means, for example, an id outside its
table, a bond only one side records, a component claimed by two
molecules, or a complex whose molecules its bonds do not connect.  The
run does not start, and the simulator holds no session until the next
`initialize` or a load that succeeds.  Before issue #224 such a file
could fail with a bare `vector` error, crash, or hang.

Fix: the file was cut short (a full disk, an interrupted copy) or
edited by hand.  Load an earlier checkpoint, or re-save from the run
that wrote it.  A file written by `save_state` loads with the XML it
was saved from, whatever the host's locale.  It does not move between
C++ standard libraries: libc++ (macOS) and libstdc++ (Linux) write the
random-number generator's state differently, and the other one refuses
it.

## Output

### Trajectory only has 6 significant figures

The CLI's `.gdat` output uses `std::cout`'s default float
precision.  See [`gdat_format.md`](gdat_format.md) § "Numeric
precision" for the rationale and the patch site if you need more
digits.

The in-process C++ API (`rulemonkey::Result`) returns full
double-precision values; the precision loss is purely a property of
the text output path.

## Building and testing

### `RULEMONKEY_INSTALL=ON` plus `RULEMONKEY_ENABLE_ASAN=ON` is refused

Intentional.  An asan-instrumented installed library would propagate
`-fsanitize=address,undefined` to every downstream
`find_package(RuleMonkey)` consumer's final link line, breaking
their builds.  Use `cmake --preset asan` (which auto-disables
install) for sanitiser runs, and the `release` preset for installed
artifacts.

### `pytest` from the repo root collects nothing

That's correct.  RM has no Python tests; the repo's `tests/` is
C++-only (driven by ctest) and `harness/` is benchmark/research
scripts.  See [`test_corpora.md`](test_corpora.md) for what to run.

### NFsim regen requires `NFSIM_BIN`

Reference data (`tests/reference/nfsim/ensemble/*.tsv`) is
checked in; you don't need NFsim to run RM or its parity benchmarks.
Only **regenerating** references requires a local NFsim build, set
via the `NFSIM_BIN` env var.  See
[`tests/reference/nfsim/PROVENANCE.md`](https://github.com/richardposner/RuleMonkey/blob/main/tests/reference/nfsim/PROVENANCE.md)
for what a regeneration would entail (the regen scripts are not
currently in this repo's tree).

## Performance

### My model runs slower than NFsim

[`timing_comparison.md`](timing_comparison.md) compares RM and NFsim
wall time on 169 models, measured on 2026-05-02 on the code that became
3.1.2; see the note at its top.  In that run RM won on count-relation
Species observables (`Species X R()=N` shapes) and short total-wall
runs, and NFsim on heavy enzyme-kinetics models (`e1`–`e9`) and
very-long stochastic runs.  The numbers will be regenerated after the
efficiency work tracked in
[#124](https://github.com/richardposner/RuleMonkey/issues/124).
