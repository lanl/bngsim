# RuleMonkey BNGL Coverage

A reference for "will my BNGL model run on RuleMonkey?" RM consumes the
XML emitted by `BNG2.pl writeXML`; this document is keyed off that XML.

The full programmatic inventory lives in
`scan_unsupported()` in `cpp/rulemonkey/simulator.cpp` — every refusal and
warning below is emitted from that function and surfaced to embedders via
`RuleMonkeySimulator::unsupported_features()` (and to the CLI via
`rm_driver`'s startup banner).

The runtime severity model is two-level:

- **Error** — RM cannot honor BNGL semantics for the construct. The
  `rm_driver` CLI refuses to run such models with exit code 2 unless
  `--ignore-unsupported` is passed; embedders should inspect each
  feature's `Severity` themselves before deciding to call `run()`.
- **Warn** — best-effort run. The construct is parsed but partially
  honored (or ignored where ignoring is benign). Trajectories may differ
  from a fully-conformant simulator on edge cases.

## Supported

### Molecule and rule structure

- Multi-component molecule types with named components and enumerated
  per-component states (`A(s~U~P, b)`).
- Pattern matching with all four bond constraints: `Free` (`x`),
  `Bound` (`x!+` or `x!?`), `BoundTo` (`x!1` shared label),
  `Wildcard` (component omitted).
- Multi-molecule reactant patterns (`A(b!1).B(a!1)`), including
  multi-bond rings. A pattern counts one reaction per distinct placement
  of its reaction center, whichever molecule it lists first; the sampler
  draws among those, and rejects a draw in which two patterns (or two
  molecules of one pattern) land on the same molecule — see
  "Multi-molecule reactant patterns" below.
- One bond per component. A component with more than one bond
  (`A(b!1!2)`) is refused: at load in a seed species or a pattern, and
  during a run at the firing where a rule would bond a component that is
  bound already, which a reactant that does not write it free
  (`A(b!?)`) can do (issue #171). Give the molecule one component per
  bond, `A(b1,b2)` or `A(b,b)`. A rule that moves a bond runs: one that
  breaks the old bond (`A(b!1).B(a!1) + C(a) -> A(b!2).C(a!2) + B(a)`),
  and one that deletes the old partner
  (`A(b!1).B(a!1) + C(a) -> A(b!2).C(a!2) DeleteMolecules`), for which
  BNG2 writes no DeleteBond.
- Three or more reactant patterns (`A + A + A -> P`,
  `A(s,d!1).D(d!1) + A(s) + A(s) -> P`) under an elementary rate law —
  see "N-ary reactant rules" below.
- Symmetric components (`P(s,s)`) with the correct combinatorial
  weighting (the engine carries a "same components" flag and a
  symmetry factor).
- `{MatchOnce}` on a reactant pattern wherever it cannot change the count:
  on a reactant the rule leaves unchanged or deletes whole, and on one
  where the rule changes no component a type declares twice and no chain
  of the bonds the model can make leads from a component the pattern does
  not list free to a second molecule of the type of any pattern molecule
  the rule changes or its rate law tags. Elsewhere it is refused — see
  "MatchOnce" below.
- Reactant constraints: `ListOfExcludeReactants`, `ListOfIncludeReactants`,
  `ListOfExcludeProducts`, `ListOfIncludeProducts`, tested as BNG2 tests
  them. A reactant constraint is tested on the reactant species, the whole
  complex the reactant pattern matched (issue #149); a product constraint
  on the species each product pattern ends up in once the event's
  operations apply. Each constraint pattern is one embedding, its bonds
  and its `.` included, and the patterns of one list are OR'd: an include
  list passes if any of its patterns is there, an exclude list rejects if
  any is. The check is made on the event the engine has already drawn,
  and a failing one is a null event, so the rule's rate stays exact.

### Reaction operations

- `AddBond` (including ring-closing bonds and bonds to molecules added
  in the same rule).
- `DeleteBond`, with `ensureConnected="1"` honored as a
  product-molecularity check at fire time.
- `StateChange`, including state-increment / state-decrement (the BNGL
  `s~U~P~PP+` shorthand).
- `AddMolecule` (synthesis from nothing or from existing reactants).
- `DeleteMolecule`. What goes depends on what the rule drops, as in BNG2:
  - **Every molecule of a reactant pattern, no `DeleteMolecules`**
    (`A() -> 0`): the whole species the pattern matched. BNG2 makes that
    species the rule's reaction center, so the rule fires **once per
    matching species**, at `k`, however many of its molecules match and
    however the pattern names it: `A() -> 0` on an `A.A` dimer is one
    reaction, not two, and `A().B() -> 0` and `B().A() -> 0` agree on an
    `A.B.A`. RM counts such a pattern once per matching complex, as it does
    an untransformed one. NFsim attaches the delete to the pattern's first
    molecule and counts one instance per match of it, which RM also did
    until this was fixed; it makes the rate depend on the order the pattern
    lists its molecules in, and NFsim's `-cb` / `-bscb` do not change it.
  - **Some molecules of a pattern, no `DeleteMolecules`**
    (`C(x!1).D(x!1) -> D(x)`): only those molecules. The reaction happens
    only if what is left forms exactly the rule's product patterns: each
    one a species of its own, and no other species. So this rule does not
    fire on a C that also holds an E (deleting it would leave the D and the
    E apart). RM used to delete the whole species here, taking the kept D
    with it. NFsim refuses such a rule at load.
  - **`DeleteMolecules`**: only the named molecules, and the remainder may
    split into more species than the rule has product patterns, the extra
    ones holding none of the molecules the rule names. The `+` and `.`
    between the molecules it does name still hold (issue #104):
    `A(b!1).B(a!1,c!2).C(b!2) -> A(b) + C(b) DeleteMolecules` does not fire
    where A and C are also bonded to each other, and the same rule written
    `-> A(b).C(b)` fires only there. RM used to skip the product check
    altogether under the keyword.

### Rate laws

- **`Ele`** — elementary mass-action. Rate constants resolve from the
  parameter map at run time (`set_param` overrides take effect, including
  through derived-parameter chains — see "Parameter overrides" below).
- **`Function`** — arbitrary expression evaluated against a live
  variable map. Supports parameters, observables, the clock as `time()`
  or a bare `t` (or a bare `time`, in an XML BNG2 did not write: BNG2
  refuses it, and ExprTk calls its zero-argument built-in without
  parentheses), and references to other functions. A model symbol
  named `time` or `t` is that symbol: BNG2 accepts an observable named
  `time`, and a bare `time` then reads it while `time()` still reads the
  clock; a parameter, observable or function named `t` takes `t` from
  the clock (issue #87). Local functions
  (per-molecule or per-pattern arguments) are supported in both
  per-molecule and complex-wide scopes, on unimolecular and bimolecular
  rules alike.
  - **One tagged reactant on a bimolecular rule (NFsim's DOR1).** A rule
    like `S(s~0) + E()%x -> S(s~1) + E()%x  lf(x)` applies the
    per-instance factor to the tagged reactant only; the untagged one
    contributes its plain embedding count. The propensity is therefore
    `(Σ_t w_t·f(t)) · (Σ_u w_u)` over the tagged and untagged matches —
    a `FunctionProduct` (below) whose untagged factor is the constant 1,
    which is how RM loads it. The tag may sit on either reactant and on
    a single- or multi-molecule pattern.
    When both reactant patterns are structurally identical
    (`A(b)%x + A(b) -> ...`), BNG2 emits `symmetry_factor="0.5"` and RM
    applies it, like it does on every other rate law. The propensity the
    local paths build from `Σ w·f(mol)` is the *ordered* distinct-pair
    sum, and the 0.5 converts it to unordered.
    Note that the **pinned NFsim release disagrees here, and is wrong**:
    it constructs every rate law except the `setBaseRate()` ones with
    `baseRate = 1` and never recovers the symmetry factor, so a symmetric
    rule runs 2x fast. That is fixed upstream in bngsim's vendored NFsim
    (lanl/bngsim#195, fixed in #278), whose patch names "global function,
    local function (DOR), function product, MM" as the affected set.
    `ft_local_fcn_bimol_sym` is verdicted against BNG2's ODE for that
    reason.
  - **A per-molecule tag on any molecule of a pattern.** The factor is
    evaluated at the tagged molecule, so `R(l!1,s~0).L(r!1)%x` reads its
    local observable on the L. Before issue #88 RM evaluated it at the
    pattern's first molecule, the R here, where an observable of L reads
    0 and the rule never fired. When the tag sits on untransformed
    context, each tagged molecule prices its own instances: a center
    reached through two tagged molecules counts once for each, which is
    NFsim's reading too. BNG2.pl 2.9.5's network does not: it makes one
    reaction there, priced at the tagged molecule of the first match it
    finds, so the two differ wherever one complex holds two tagged
    molecules a placement reaches. `Y(p~0,x!1).X(y!1)%t ->
    Y(p~1,x!1).X(y!1)%t` with `f(t) = k1*Xs(t)` on a `Y` bound to two `X`
    is one reaction at rate `k1` in BNG2's network, and RM counts two, at
    `k1` each.
  - **A per-molecule tag on a reactant pattern the rule does not
    transform.** Such a pattern is *context*: every embedding of it yields
    the identical reaction, so BNG2's network expansion emits one instance
    per matching **complex** however many molecules inside that complex
    match, and RM counts it the same way. Where several molecules of one
    complex do match, the collapse then has to decide which of them the
    surviving instance is priced at — and with a per-molecule tag they
    price differently. RM
    prices at the **canonically-first** matching molecule of the complex,
    which is what BNG2's network expansion does: it evaluates the tagged
    observable once and emits the result as a constant, at the first
    matching molecule of the species' canonical form. The point of taking
    it from the canonical form rather than from, say, the oldest molecule
    is that every copy of a species then prices identically, however each
    copy was assembled. A **complex-wide** tag raises no such question:
    the observable is evaluated over the whole complex, so every molecule
    in it reads the same value. `context_dor_price` in the BNG2-oracle
    suite pins the three readings apart.
  - **Observable scope inside a local function.** An observable *applied
    to the function's own tag* — `Mod(x)` — is evaluated at the tagged
    molecule (per-molecule or complex-wide, per the tag). An observable
    written **bare** — `Vol` — is the ordinary system-wide count, exactly
    as it is anywhere else, and keeps its global value inside a local
    function. So `lf(x) = k*Vol*Mod(x)` scales a per-instance factor by a
    global one, which is how growth-dilution and Shea-Ackers style rate
    laws are written.
    BNG2's XML marks both kinds `<Reference type="Observable"/>` with
    nothing to distinguish them, so RM recovers the split by parsing the
    `<Expression>`: local iff applied to one of that function's own
    `<Argument id=>` names, resolved per function so a chain of local
    functions is classified against each callee's own parameter. BNG2's
    generated network states the same split — `_R_local1() ((k*Vol)*1)`,
    the bare observable folded in as a global and the tagged one resolved
    to its per-instance value.
    Two consequences worth naming. A rule whose local rate reads a bare
    observable is **rescanned whenever that observable moves**: it moves
    for every instance at once with no molecule marked affected, so the
    usual affected-molecule delta path cannot see the change. The rescan
    is gated on the value, not on the rule's shape — RM records which
    observables the local-function chain reads at global scope and skips
    the rescan on events where none of them changed, since a per-instance
    rate cannot move if nothing the rate reads moved. That matters because
    a bare observable is usually a volume proxy, a total or a clock and is
    constant for most or all of a run; a rule reading the clock has no
    value to compare and is rescanned unconditionally. And an
    observable used *both ways inside one function* (`O + O(x)`) cannot be
    represented — RM holds one value slot per observable — so RM resolves
    it at local scope and emits a load-time warning naming the function.
    A rate law that reads two tags is taken apart first (see "A rate law
    that reads two tags" below), so where its bare reading is a part of
    its own, as in `k*(1+O(x))*(O/1000)*fB(y)`, that part reads `O`
    system-wide, as BNG2 does, and nothing is warned; a part that still
    reads `O` both ways is warned, naming the rule.
    The **pinned NFsim release gets the scope right but never refreshes**:
    its initial slope matches the true bare-observable value and then the
    whole run proceeds at that t=0 value. `ft_local_fcn_mixed_scope` is
    verdicted against BNG2's ODE for that reason.
  - **Rates that read the clock.** Between two events the pool is fixed,
    but a rate that reads `time` still moves. So RM does not hold such a
    rate at its value from the last event. It places the next event
    where the hazard integrated over time reaches the Exp(1) draw. The
    clock-driven part is sampled over error-controlled panels of at most
    a thousandth of the run, and the rest is integrated exactly. A pulse
    narrower than about a third of a panel can still fall between two
    nodes and go unseen, so a model built on such pulses wants a run, or
    a `simulate` segment, short enough that its panels resolve them, or a
    `set_max_clock_step` that is. That limit makes each `simulate` or
    `step_to` cost some thousand panels, however short it is;
    `set_max_clock_step` can lengthen the panels too, for a session cut
    into many short calls. A model whose clock-driven rates all move along
    a line between events (`k*time()`, `k*(t0-time())*Obs(x)`) has no
    limit, since it hides nothing between two nodes (issue #222). A panel
    that meets a negative rate ahead is shortened, and the run is refused
    only if the clock gets there with the rate still negative. Holding
    the rate is exact only for a rate that cannot move without an event.
    A rate that is 0 at the start (`k*time()`) was taken as an absorbing
    state and never fired, and one that was merely small when held
    outlasted the run (issue #86). A rule takes this path when its
    function chain reads the clock, directly, through another function,
    or as a TFUN counter. A dependency RM cannot enumerate is counted as
    reading it. The clock is read where the evaluator reads it: the call
    `time()`, or a bare `t` or `time` that no model symbol takes. A local
    function's tag is not the clock whatever it is named: `f(t) =
    k*Obs(t)` reads none, since the evaluator drops the argument list
    and reads the observable's slot. Local rates are included. Each
    panel node rescans such a rule in full, so a local rate over many
    instances pays several rescans per event. A global function that
    reads `time` is reported at each sample's own time. The clock is the
    model's: a run from `t_start = 5` reads `time() = 5` on its first
    row (see "Where a run starts" below).
  - **Global function of a local function is ill-defined.** A global
    (no-argument) function that references a *local* function has no
    molecule context at global scope, so its exposed value (`.gdat`
    column, `get_function_values()`) reflects an unspecified per-molecule
    slot — don't rely on it; NFsim treats the same construct as a model
    error.
  - **A negative, NaN or infinite value is refused.** If the expression
    evaluates to one at some point in the trajectory, the run is refused
    there, with an error naming the rule, the function, the value and the
    time: `rule 'RR2' (_R2): rate function 'prod_rate' evaluated to -1 at
    t=0.284939; a rate must be a finite, non-negative number`. RM used to
    clamp such a propensity to zero, warn once per rule and run on (issue
    #147). BioNetGen 2.9.5's stochastic simulators refuse it too:
    `run_network`'s SSA ("Negative rate detected in rxn_rate()") and NFsim
    2.0.1 ("You cannot have a negative propensity (here …)!"), and
    `run_network`'s SSA never returns at a NaN rate. The check is made where each rate is
    evaluated (`checked_rate` in `cpp/rulemonkey/engine.cpp`), so a local
    function is refused at the molecule where it goes negative. A local
    rate's propensity is a running sum of those checked per-molecule
    terms. It is added up afresh whenever rounding could have moved it by
    more than 1e-10 of itself (issue #226), so one that rounds below zero
    where every term is 0 (-1e-19 to -1e-15 on `AN`, `ANx` and
    `isingspin_localfcn`) reads 0. A model that sets off the refusal is mis-authored for
    SSA: a single reaction whose rate flips sign with state is really two
    reactions (one for each direction), each guarded by
    `if(expr > 0, expr, 0)` (or the symmetric form for the other
    direction). If you're porting a continuous-ODE rate law verbatim into
    a BNGL rule, audit for this and split it.
- **`FunctionProduct`** — NFsim's DOR2: the rule rate is the product of
  two per-reactant local-function factors, each evaluated in the context
  of a different tagged reactant (`%x:A(..) + %y:B(..) -> ...
  FunctionProduct("f1(x)", "f2(y)")`, what BNG2 emits for an explicit
  product of two per-instance local functions). RM realizes the propensity
  as `S1·S2` where `S1 = Σ_a w_a·f1(a)` over reactant-A matches and
  `S2 = Σ_b w_b·f2(b)` over reactant-B matches — the local-rate analogue of
  an ordinary bimolecular rule's `a_eff·b_eff·k`. Each reactant draw is
  weighted by its own factor; same-molecule pairs are rejected by the
  sampler as null events (exact for distinct-type reactants, statistically
  exact otherwise), matching NFsim's `DOR2RxnClass`. Each factor honors
  per-molecule or complex-wide scope independently, like a single local
  `Function`.
  - **A rate law that reads two tags.** BNG2 reads each tag of a rate
    law where it sits: `fA(x)*fB(y)`, a function `fAB(x,y)` of both, and
    `FunctionProduct("hAB(x,y)","fB(y)")` all read `x` at the `A` and `y`
    at the `B` (issue #183). RM takes such a rate law apart at load into
    one factor for each place it reads, splitting at `*` and `/` and
    through the functions it calls, and taking a unary minus written on
    an operand off it, so `-fA(x)*(-fB(y))` runs as `fA(x)*fB(y)`. It
    binds a called function's arguments as BNG2 2.9.6 does
    (`Function::evaluate_local`): by position, each argument hiding a name
    a call on the way bound already. In a rate law of the tags `x` and
    `y`, `fx(x)*fx(y)` reads `fx` at `x`, then at `y`. BioNetGen 2.9.5 and
    earlier kept the binding a call on the way had made and read `fx` at
    `x` twice (RuleWorld/bionetgen#376, fixed in 2.9.6), and RM 3.14.1
    and 3.14.2 did the same. An argument a call does not pass (`fa()` for
    `fa(x)`, which BNG2 takes when `fa` is declared after the function
    that calls it) is not bound at all, in either release, so it reads
    what an enclosing scope binds. A name passed that no enclosing scope
    binds, such as an argument the caller's own caller did not pass, is
    bound to the name itself, which BNG2 looks up again where the
    argument is read: `F1()` with `F1(p,x) = F2(x,p)` reads F2's `x` as
    F2's own `p`. An observable applied to an argument that names no tag
    there (one passed a number, a parameter or an expression, or one
    nothing binds) is refused: see "Tier-0 refusals" below. A factor on
    each reactant runs as this
    `FunctionProduct`; a `FunctionProduct` whose two factors both read one
    reactant, or one molecule of a unimolecular rule, or one of whose
    factors reads no tag, runs as a single local `Function` of their
    product, read where the other factor reads. A rate law that cannot be
    taken apart so is refused: see "Tier-0 refusals" below. A factor that
    is negative at run time stops the run, as any negative rate does, with
    a message naming the function RM made for it (`__rm_<rule>_rp<N>`).
    That holds where the other factor is negative too: BNG2 runs the
    positive product, but RM checks each factor as a rate of its own.
- **`MM(kcat, Km)`** — Michaelis-Menten via NFsim's QSS formula:
  `sFree = 0.5·((S − Km − E) + √((S − Km − E)² + 4·Km·S))`,
  `a = kcat·sFree·E/(Km + sFree)`. Mirrors `MMRxnClass::update_a` in
  the NFsim source.
  BNG2's `symmetry_factor` scales one of the two counts **inside** the law
  — normally `S = (substrate match count) · symmetry_factor` — rather than
  the finished propensity. What it corrects is a match multiplicity: a
  pattern with a non-trivial reaction-center automorphism
  (`A(d!1).A(d!1)`) matches each complex more than once. MM is not linear
  in either count, so scaling the propensity instead is exact only below
  saturation; scaling the count is exact everywhere and reproduces BNG2's
  network expansion, which folds the factor into the reaction
  multiplicity and leaves the law reading species counts.
  The count it scales is the one the rule **transforms**. BNG2 refuses
  `MM` on a rule whose two reactant patterns are isomorphic, so the
  reactant automorphism group is the direct product of the two patterns'
  own, and a pure-context pattern contributes 1 (and is already counted
  once per matching complex rather than once per matching molecule). For
  the canonical shape, where the enzyme is a catalyst and so context, that
  is the substrate; a rule that transforms its enzyme slot instead is
  off-spec for MM but BNG2 writes it and attaches the factor there, and RM
  follows.
  If both patterns are transformed the scalar cannot be split and RM
  applies it to the substrate. The pinned NFsim release drops the factor
  here for the same reason it drops it on the local-function paths, so
  `ft_mm_ratelaw_sym` is verdicted against BNG2's ODE.
  **`Km` must be > 0.** `Km = 0` is a removable singularity, not a zero: as
  `Km → 0⁺` the law tends to `a = kcat·min(S, E)` (binding infinitely tight,
  so turnover is substrate-limited when the enzyme is in excess and
  enzyme-limited otherwise), and RM returns exactly that on the `Km = 0`
  line. `Km < 0` is refused at load, and when it arrives through an
  override the run is refused once the rule has both substrate and enzyme
  (issues #46, #147). RM evaluates
  `sFree` in the cancellation-free form `2·Km·S/(q − diff)` when
  `diff = S − Km − E` is negative, which is where the textbook
  `0.5·(diff + q)` loses its significant digits — against 60-digit
  arithmetic the textbook form is off by up to 7.6e-2 relative (at
  `S=50, E=1000, Km=1e-12`) while RM's stays within 2 ulp. BNG2 and NFsim
  both use the textbook form, so RM is the more accurate of the three in
  that corner; everywhere both are well-conditioned they agree to ~1e-15.
  **When MM agrees with BNG2, and when to avoid it.** The law is defined
  over species-level pools, and BNG2's network expansion evaluates it once
  per matching *(substrate, enzyme) species pair*, on that pair's own counts.
  A network-free engine has no species pools and evaluates it once on the
  summed match counts. The two coincide exactly when **both reactant
  patterns pin exactly one species each** — every molecule specifying every
  component its type declares, each with a definite state and a definite
  bond status. Under that condition RM reproduces BNG2 across the whole
  parameter range (verified against BNG2 2.9.3 over twelve regimes spanning
  `E << S`, `E ~ S ~ Km`, `E >> S`, `Km → 0` and `Km → ∞`, agreeing to
  ≤5e-6). Outside it they diverge, by up to the number of matching substrate
  species (measured 2.00x for two species in saturation) and by up to 1.81x
  for a two-species enzyme with the enzyme in excess, since the law is
  nonlinear in both counts. Both divergences vanish where the law is linear.
  RM warns at load on either axis (issue #45). Warnings rather than
  refusals, because both constructs are idiomatic BNGL.

  Since MM exists to keep the *generated network* small and a network-free
  engine never generates one, MM buys nothing here. Writing the mechanism
  out — `S + E <-> SE` then `SE -> P + E` — costs one molecule type and two
  rules, is exact in both engines, needs no warning, and gets multi-substrate
  competition for a shared enzyme right, which neither MM reading does (BNG2's
  per-species expansion hands each substrate species its own full enzyme
  pool, so its total turnover can exceed `kcat·E_total`). Prefer the explicit
  mechanism unless you are reproducing an existing MM model.

  A **`symmetry_factor` on a rule that transforms both reactant patterns**
  cannot be attributed to a slot from the XML, the scalar being a product of
  both patterns' factors. RM applies it to the substrate, which reproduces
  BNG2 for the ordinary shape and anywhere the law is linear, and runs up to
  2x fast against BNG2 in saturation otherwise. Also warned at load.

- **`TFUN`** — table-function rate laws backed by external `.tfun`
  files. RM searches both the XML directory and one level up to handle
  both author-side and harness-side layouts. Counter sources may be
  `time`, a parameter, an observable, or another function. A function has
  room for one `tfun()` call: BNG2 writes only the first one's table into
  the XML (2.9.6 and 2.9.7), and two calls of the same table look the same
  there as two tables, so RM refuses the model (issue #263). Give each
  `tfun()` a function of its own and combine those:
  `g() = tfun(…)`, `h() = tfun(…)`, `f() = g() + h()`.
- **`TotalRate`** — a rate-law *modifier* rather than a type: it says the
  rate law gives the whole propensity rather than a rate per set of
  reactants, so RM does not multiply by the reactant match counts. That is
  the reading BioNetGen documents in `RateLaw.pm`, and NFsim computes the
  same thing. Every `TotalRate` rule warns at load anyway (issue #61):
  BNG2 does not implement the keyword for network simulations — it writes
  the rate law into the `.net` as an ordinary rate constant — so such a
  model cannot be checked against BioNetGen's own result. The one shape
  where RM and NFsim genuinely disagree is refused; see the Tier-0 table
  below.
- **`reactant_N()`** — the reactant match count of the rule's `N`-th
  reactant pattern, resolved against the rule whose rate law reads it
  (issue #59). A rate law that is not a total rate states the rate *per*
  set of reactants, so the propensity is already the law's value times
  those counts, and `reactant_1()*reactant_2()*k` therefore prices the rule
  at `(N1·N2)²·k` rather than `N1·N2·k`. NFsim reads it the same way, so RM
  is not diverging here — but it is easy to write by accident, so it warns.
  Mark the rule `TotalRate` where the law was meant to give the whole
  propensity on its own. These placeholders are excluded from
  `function_names()` and from a `Result`'s `function_values`, having no
  value outside the rule that reads them.

### Observables

- `Molecules` (counts every matching molecule across all complexes).
- `Species` (counts complexes that match, treating each complex as one
  unit). Stoichiometric quantifiers `==N`, `>=N`, `<=N` on Species
  observables are supported (RM has a fast incremental path for these
  and substantially outperforms NFsim on count-relation Species
  observables — see `docs/timing_comparison.md`).
- Multi-pattern observables (BNGL `Molecules X A(),B()` with multiple
  patterns under one observable) — the patterns are summed, never
  merged, for both types. A `Molecules` observable adds each pattern's
  embedding count, so a molecule two patterns match counts twice; a
  `Species` observable adds each pattern's species count, so a *complex*
  two patterns match counts twice, and each pattern's `==N` / `>=N`
  quantifier applies to that pattern's own complex-wide count. This is
  what NFsim reports, and what the incremental tracker keeps per pattern
  rather than per observable (issue #81).
- `{MatchOnce}` on a `Molecules` observable's pattern
  (`Molecules M {MatchOnce}A(b!+)`, written `matchOnce="1"` in the XML)
  makes that pattern add at most 1 per complex, however many ways it
  matches there, as BNG2 counts it (issue #165). A complex holding two
  matching molecules counts once. The other patterns of the observable
  count as usual. BNG2 drops the keyword, with no warning, when a space
  follows the braces (`{MatchOnce} A(b!+)`, RuleWorld/bionetgen#312), so
  RM never sees it there. NFsim 2.0.1 counts every match.
- An observable read inside a local function counts the same way on the
  tagged molecule or complex (issue #165). A `Species` pattern, or a
  `{MatchOnce}` one, adds 1 where it matches (a quantifier applied to the
  matches it has there), and a plain `Molecules` pattern adds its
  matches. With the tag on a molecule, the matches are those whose first
  pattern molecule is the tagged one, as BNG2 evaluates them.

### Strict BNGL semantics

- `block_same_complex_binding` is **on by default**, and from 4.0 it is
  always on. Bimolecular rules only fire across distinct complexes;
  intramolecular ring-closure must be written as an explicit
  `A(x).B(y) -> A(x!1).B(y!1)` rule. NFsim blocks same-complex binding
  with `-bscb`, and in NFsim 1.14.3 with `-cb` alone, which BNG2.pl's
  `simulate_nf` passes by default.
- The same flag enforces the `+` between product patterns. Take a bond the
  rule deletes between two molecules its map sends into different product
  patterns. Once all of the rule's operations apply (every bond it breaks
  or makes, every molecule it deletes), those two molecules must be in
  different complexes. Otherwise the event is a null event: `A(b!1).B(a!1)
  -> A(b) + B(a)` does not fire on a pair also joined by a second bond.
  This is BNG2's rule (`SpeciesGraph::splitConnectedComponents`), and it
  holds whatever the number of reactant patterns. A deleted bond whose two
  molecules stay in one product pattern (`A(b!1,c!2).B(a!1,c!2) ->
  A(b,c!2).B(a,c!2)`) is not a `+` and is not tested this way. The `.`
  that keeps them together is the `ensureConnected` check, which runs
  whatever the flag. Before issue #102 the test ran only for rules with
  one reactant pattern. It checked one deleted bond at a time, and it
  treated every deleted bond of a rule with several product patterns as a
  `+`.
- Testing the two ends of each deleted bond decides the `+` and `.` only
  when each reactant pattern is held together by its own bonds, is cut by
  them into at most two pieces, and loses no molecule out of its complex.
  For every other shape RM splits the whole post-reaction graph, as BNG2
  does: no complex may hold molecules of two product patterns, no product
  pattern may lie in two complexes, and only `DeleteMolecules` allows a
  complex holding none of the molecules the rule names (issue #104). The
  shapes are a molecule deleted out of a complex
  (`A(b!1).B(a!1,c!2).C(b!2) -> A(b) + C(b)`), a pattern cut into three
  pieces (`Ta(b!1,c!2).Tb(a!1).Tc(a!2) -> Ta(b,c) + Tb(a) + Tc(a)` on a
  Ta.Tb.Tc ring, which never fires), and a molecule joined to its pattern
  only by `.`. The loader decides which rules need it; the `+` part of the
  split follows this flag, except for a delete without `DeleteMolecules`,
  which NFsim refuses and RM always tests in full.
- A rule whose right-hand side can never be true never fires, as in BNG2,
  which generates no reaction for it (issue #105). One kind writes two
  molecules into one product pattern that nothing joins: they come from
  different reactant patterns, which sit in different complexes, or the
  rule creates one of them, and no bond it adds joins them
  (`A(s~0) + B(a) -> A(s~1).B(a)`). That rule never fires under either
  setting of the flag. The other kind writes two molecules of one complex
  into different product patterns and deletes no bond or molecule that
  could part them (`A(s~0).B(t~0) -> A(s~1) + B(t~1)`). That one never
  fires under this flag; with it off, the `+` is not tested and the rule
  fires, as a deleted bond's would. Either way the load reports the rule as
  a warning, not an error: BNG2 runs the model, and the rule is almost
  surely a mistake.
- **Deprecated: turning the flag off** (`set_block_same_complex_binding(false)`,
  CLI `-no-bscb`; issue #139). Off, neither half of the `+` is tested, apart
  from a delete without `DeleteMolecules` (above) and a binding on the
  Arrhenius exact path (below), which are tested whatever the flag: a
  bimolecular rule may take both reactants from one complex, and a rule's
  products need not come apart. That is NFsim run with neither `-cb` nor
  `-bscb`, a mode without complex bookkeeping, and not a reading of BNGL:
  BNG2's network never lets one complex supply both reactant patterns of a
  `+`, and generates no reaction for a `+` that cannot hold. On one
  `A(x,y!1).B(x,y!1)` dimer under `A(x) + B(x) <-> A(x!1).B(x!1)` at
  kf = kr = 1, the x ring is closed about half the time with the flag off,
  as in NFsim with no flags, and never with it on, as in BNG2's network and
  in NFsim with `-cb` or `-bscb`. The first call with `false` in a process
  prints a deprecation warning, and 4.0 removes the setting. To reproduce
  an NFsim run made with neither `-cb` nor `-bscb`, run NFsim.

### Parameter overrides

- `set_param(name, value)` rejects names not declared in the loaded XML
  (typos throw rather than silently no-op).
- Overrides cascade through derived parameter expressions. If the BNGL
  declares `B = 2*A`, `set_param("A", x)` recomputes `B` to `2*x` for
  the next run AND for `get_parameter("B")` queries in between runs.
  Overriding `B` directly wins over the cascade — the expression for
  `B` is skipped, and parameters that derive from `B` see the override.
- **Which XML attribute the cascade reads.** BNG2's `writeXML` records
  every parameter twice: `value=` is the derivation already collapsed to
  a number, `expr=` is the derivation itself.

  ```xml
  <Parameter id="LT" type="Constant" value="1806.6422" expr="((AT_nM*1e-9)*NA)*V_sim"/>
  ```

  A loaded parameter is `value`, because that is what NFsim reads
  and BNG2 does not always write the two to the same precision (`NA`
  comes out as `value="6.0221408e+23"` against `expr="6.02214076e23"`).
  The override cascade reads `expr`, because a collapsed number
  re-resolves to itself and so could never propagate an override.

  To keep those two sources from fighting, the cascade takes an
  expr-derived value only where it actually *moves* the parameter off
  its no-override baseline. A parameter the override does not reach
  keeps its loaded `value` bit-for-bit, so a run with an override on
  `X` is numerically identical to the un-overridden run everywhere `X`
  does not reach. Hand-authored XML that puts the expression directly
  in `value=` and omits `expr=` cascades off `value` as before.

  Consequence worth stating plainly: a derived parameter *is*
  overridable even though BNG2 emitted its `value` as a literal. That
  was not true before 3.7.0 — see the issue #23 entry in the changelog.

- **The cascade works from full values, as BNG2 does** (issue #267). BNG2
  writes `third 1/3` as `value="0.33333333" expr="1/3"`, and works what
  derives from it out from 1/3. So does the cascade: after
  `set_param("big", 1e9)`, `1+(third-2*sixth)*big` is 1. Up to 3.15.1 it
  worked from the eight digits, and gave -9. `get_parameter("third")` is
  still 0.33333333 while no override moves it, and setting it to that number
  moves nothing.

- **Functions, energy patterns and Arrhenius rates read the full values too,
  with or without an override** (issue #269). With `big` at 1e9, a function
  `100+(third-2*sixth)*big` is 100 and `if(third*3==1,100,10)` is 100, as in
  BNG2's own simulators. Up to 3.15.1 they were 90 and 10. NFsim reads the
  eight digits, so it still gives those, and the two can differ in a model
  where the rounding matters. So does a table function read at a parameter,
  and `evaluate_expression`: `third*3 == 1` is 1 there, though
  `get_parameter("third")` is 0.33333333. Rate constants and seed amounts are
  the numbers in the XML, which BNG2 has worked out from the full values.

- **The cascade reads `expr` as BNG2 writes it.** BNG2.pl accepts
  operators that ExprTk, which evaluates RuleMonkey's expressions, refuses
  or misreads, and copies them into `expr`. The cascade respells them
  first, with BNG2's meaning and binding:

  | In `expr` | Meaning | Read as |
  |---|---|---|
  | `a**b` | power | `a^b` |
  | `a~=b` | not equal | `a!=b` |
  | `!a`, `~a` | 1 where `a` is 0, and 0 elsewhere | `if(a,0,1)` |
  | `-2^k` | how BNG2 2.9.3 writes `(-2)^k` | `(-2)^k` |

  As in BNG2, `!a**2` is `(!a)**2`, `-a**2` is `(-a)**2`, and
  `a**b**c` is `(a**b)**c`. BNG2 writes those parentheses itself.

- **An override that reaches a parameter with no value is refused.** If an
  override changes a parameter that `expr` reads, and `expr` cannot be
  evaluated, the call throws and leaves the overrides as they were. The
  message names the parameter, its expression and the reason:

  ```
  parameter 'kt' (k*foo) depends on an overridden parameter and cannot be evaluated: …
  ```

  That covers a text ExprTk does not compile, a number with an exponent
  marker other than `e` or `E` (BNG2 takes `1D3`), and an `mratio` call at
  arguments it cannot work out. It holds for `set_param`, `set_params`,
  `parameter_scan` and `bifurcate`. A model with such a parameter still
  loads, on its `value`, and takes overrides that do not reach it. To move
  what the parameter depends on, override the parameter as well, first or in
  the same `set_params` call. Before, it kept its loaded value without a
  word.

- **A condition is read as BNG2.pl reads it** (issue #270). BNG2 works a
  parameter out in Perl, where a zero counts as false only if it is written
  `0`. With `x 0.0` and `c 5` it writes `value="5" expr="if(x,c,7)"`, and
  ExprTk's value of the text is 7. The cascade counts such an `x` as true in
  the condition of an `if`, beside `&&` and `||`, and after `!`: after
  `set_param("c", 4)` the parameter is 4, as in BNG2. So is a zero that
  comes from `x` through another parameter, such as `y x`, `y if(a,x,1)` or
  `y min(x,c)`. `x*1` and `-x` are numbers, and false.

  This is so in a parameter only. BNG2's own simulators and NFsim take 0.0
  for false in a function, and so does RuleMonkey. And an override to the
  value a parameter is loaded with moves nothing, so `set_param("x", 0)`
  leaves `x` true, where `setParameter("x",0)` in BNG2 makes it false.

  In BNG2 2.9.4 and 2.9.5 `x && y` is the value of `y`, and in other versions
  it is 1. The cascade follows whichever gives the `value` in the XML. Where
  both do, because `y` is 1 at load, it goes by the version BNG2 names in the
  comment at the top of the XML, and takes 1 if there is none.

- **An override that reaches a parameter whose `expr` does not give its
  `value` is refused** (issue #258). RuleMonkey cannot tell what the override
  makes of it. Mostly the `value` or the `expr` was edited by hand, as in
  `value="5" expr="c+2"` with `c 5`:

  ```
  parameter 'p' (c+2) depends on an overridden parameter and cannot be worked out: at the loaded parameters its expression gives 7 in RuleMonkey, and the XML has value="5" (override it as well to say what it is)
  ```

  Two rules decide:

  - Worked out from the full values of the parameters it reads, the
    expression has to give the eight digits of `value`, or miss them by no
    more than the last digit of a double does: `1-f^2-2*f*(1-f)-(1-f)^2` can
    be 0 in one and 1e-16 in the other.
  - A parameter that is refused is known to its eight digits only. One that
    reads it, such as `p^9`, has to agree to 1 part in 10,000. What reads it
    is worked out from those digits, a function too, so one that magnifies
    their rounding, such as `1+(p-c/3)*1e9`, is off by as much and is not
    refused. Set `p` to its full value to avoid that.

  In 39,580 parameters from 1,589 models the first comparison is never off by
  more than the rounding of the eighth digit. Both are made at the loaded
  values, so a difference that happens not to show there is not found.
- **The operators are respelled in `expr` only.** In a function, an energy
  pattern or a `value` attribute, `**`, `!`, `~` and `~=` are refused with
  an error. BNG2.pl's own ODE solver and NFsim refuse them in a function
  too. Write `^`, `if(x,0,1)` and `!=` there.
- **A number such as `1D3` is refused everywhere.** BNG2 takes D, F and G
  for the exponent marker of a number, and copies it into the XML as it is
  written. ExprTk reads `1D3` as 1 times a parameter `D3`, and `2F-5` as 2
  times `F`, less 5. Up to 3.15.1 a function ran so where the model has such a
  parameter. BNG2.pl itself takes `1D3` in a parameter as 1. Write `1E3`.
- **`-2^k` is `(-2)^k` in a function and an energy pattern too** (issue
  #261). BNG2 2.9.3 leaves out those brackets everywhere, and writes a
  negated power as `-(2^k)`, so the text has one meaning. Up to 3.15.0
  RuleMonkey read it as `-(2^k)`, and `10+(-2)^k` in a function was 6 at
  `k` = 2, for 14. BNG2 2.9.3's own ODE solver and SSA read the same text
  from the `.net` file and still give the 6: compare with 2.9.5 or later,
  which keep the brackets. A `value` that holds an expression, which BNG2
  does not write, is read as ExprTk reads it, `-2^k` as `-(2^k)`.

- **A `value` that cannot be resolved is refused at load**: an undefined
  symbol, a `distrib_*` random draw or a syntax error (`parameter 'kt'
  (1e-6*foo) cannot be evaluated: … Undefined symbol: 'foo'`), and a
  dependency cycle among the values (`parameter 'a' (b) depends on itself:
  a -> b -> a`). Before, the first loaded as 0 with a warning, and a cycle
  loaded at stale values, with a warning only when it did not settle.
  BNG2.pl 2.9.5 refuses both in BNGL, and NFsim 2.0.1 refuses any `value`
  that is not a number. BNG2's `NaN` and `Inf` literals are numbers, not
  unresolved names: `Inf` loads as infinity, and `NaN` is refused as a NaN
  parameter.
- At load, each parameter is resolved after the parameters its `value`
  reads, so forward references and chains resolve whatever order the
  XML declares them in. At `set_param` time the cascade runs in
  declaration order, iterated to fixed point (capped at
  `parameter_count + 4` passes), so `C = 2*B; B = 2*A; A = 1` declared in
  that order settles after a `set_param("A", x)`. A cycle among the `expr`
  attributes, which only hand-edited XML can have, does not settle there;
  it warns on stderr and leaves stale values.
- `get_parameter(name)` reflects the current overrides + cascade
  immediately, without requiring a `run()` or `initialize()` call.
- `clear_param_overrides()` restores the parsed values, including in the
  rate constants and seed concentrations a prior `run()` baked into the
  parsed model — so it un-does an override that has already been
  simulated, not just the override map. (Before 3.7.0 the baked fields
  were left stale, so `get_parameter()` and the engine disagreed.)

### Initial state and live mutation

- Seed species declared via `ListOfSpecies` with `concentration="N"` or
  `concentration="<expression>"` — expression-backed concentrations
  re-resolve through `set_param` overrides, including through a chain of
  derived parameters (`concentration="LT"`, `LT = f(AT_nM, …)`).
- Amounts are real-valued in the XML and **truncated toward zero** when
  the engine instantiates molecules — NFsim parity, and several corpus
  models depend on it (`NL = 421.5498` seeds 421, not 422). An amount that is
  NaN or negative is refused, and so is one past 2,147,483,647, as NFsim
  refuses a negative one (issues #146, #147).
- `set_initial_amount(key, amount)` pins a seed amount directly, for the
  case no parameter drives it (a bare `concentration="1000"`) or where
  the caller would rather state the molecule count outright. Keyed by
  the BNGL `<Species name=>` pattern or the XML `<Species id=>`. A pin
  outranks the `concentration` expression — including a `set_param`
  applied afterwards — until `clear_initial_amount_overrides()`.
  `initial_species()` reports every seed species with the amount the
  next run would use under the current overrides.
- Single-molecule `Fixed` species (BNGL `$` prefix) — the engine
  replenishes them after each event so their count is held at the
  initial value (matching BNG2's ODE semantics). The clamp target
  follows parameter overrides and direct pins. The clamp counts a
  molecule as a copy of the species as BioNetGen identifies species: it
  carries no bond, not even one between two of its own components, and
  components that share a name hold the seed's states in any order, so
  `C(s~1,s~0)` counts toward `$C(s~0,s~1)` (issue #191). It costs an event
  no more for a species of 100,000 copies than for one of ten (issue #217).
- `add_molecules(type_name, count)` for live perturbation between
  segments of a stateful session. If the change makes a rate negative, NaN
  or infinite, the call throws and the session ends, as for the
  pattern-keyed calls that change the pool (issue #256).

### Functional surface

[Embedding (C++ API)](embedding.md) is the guide to the whole API by task,
including `run_ensemble`, `parameter_scan` and `bifurcate`, which this
section does not list.

- `set_param`, `clear_param_overrides`, `set_initial_amount`,
  `clear_initial_amount_overrides`, `set_molecule_limit`,
  `set_block_same_complex_binding` (deprecated, removed in 4.0) — applied
  at the next `run()` / `initialize()` (throw if a session is currently
  active).
- `get_parameter`, `get_initial_amount`, `initial_species` — read the
  configuration the next run would use; callable with or without a live
  session, since they describe the initial state rather than the pool.
- `save_state(path)` / `load_state(path)` — full pool, RNG, and
  bookkeeping snapshot. The XML used at `load_state` time must match
  the one used at `save_state` time.
- A session advanced in several `simulate()` / `step_to()` calls, or
  carried across `save_state` / `load_state`, continues exactly, but it
  is not the same realization as one `run()` from the same seed. Each
  call ends on a waiting-time draw that outlasts it. That draw is spent,
  and the next call takes a fresh one from its own start, which is exact
  because the waiting time has no memory. A continuation in process and
  one from a saved state take the same numbers. Before issue #89 the
  draw was rolled back and drawn again, which reused a value already
  known to be long, and a session cut into calls shorter than its
  waiting times all but stopped firing.

## Tier-0 refusals (Error severity)

These are emitted as `Severity::Error` entries on
`unsupported_features()`. The CLI exits 2 by default; embedders should
treat at least one of these as a signal to refuse the model.

| Trigger | Why refused |
|---|---|
| `<ListOfCompartments>` non-empty | RM does not implement compartment volume scaling — bimolecular rate constants would be silently incorrect. |
| An `RateLaw type="Arrhenius"` rule outside the shapes RM runs | RM runs an energy rule that makes one bond between two reactant patterns, or breaks one within one, between molecules of two types, with no other operation and no include/exclude constraint: expanded at load where that is exact, and otherwise counted at each firing (see "Energy-based BNGL" below). State-change energy rules, intramolecular ring-closure binding, same-type homodimer binding and >2-reactant rules would be silently dropped, and so would a rule off the expansion in a model with an energy pattern joined only by `.`, so they are refused, with a message naming the rule and the reason. (A bare `<ListOfEnergyPatterns>` with `Function`-type rate laws is fully supported and is **not** a trigger.) |
| A rule with three or more `<ReactantPattern>` children, where a pattern's `.`-joined molecules are not bonded to each other, the rate law is not `Ele`, or there are more than 6 patterns | Rules of 3-6 reactant patterns under an elementary rate law are simulated, each pattern a single molecule or a bonded complex (see "N-ary reactant rules" below). The shapes listed here fall outside that path and would drop onto the two-slot machinery, whose slot B merges patterns 2..n into one bond-free pattern that scores zero embeddings for free reactants — the rule would silently hold zero propensity and never fire, with mass still conserved so the trajectory looks valid (issues #24, #26). Rewrite as a sequence of at most bimolecular steps. |
| Any rule with `RateLaw type="Sat"` | Deprecated; rewrite as `MM(kcat, Km)`. |
| An `MM(kcat,Km)` rule whose `Km` resolves to a negative value | Outside the rate law's domain: the discriminant `(S−Km−E)² + 4·Km·S` can go negative, and where it does not the expression still yields a finite but meaningless rate (issue #46). A `Km` that arrives *after* load through `set_param` / `parameter_scan` cannot be caught here; the run is refused instead, once the rule has both substrate and enzyme (issue #147). |
| Any rule with `RateLaw type="Hill"` | Network-only; use `generate_network()` + ODE/SSA instead of network-free. |
| Any `<MoleculeType population="1">` | Hybrid particle-population SSA not implemented; would be silently treated as ordinary particles with diverging trajectories. |
| Multi-molecule or bonded `<Species Fixed="1">` | RM currently supports only single-molecule, unbonded Fixed species. |
| Two or more `<Species Fixed="1">` of the same `MoleculeType` | RM currently allows at most one Fixed species per molecule type to avoid matching-overlap ambiguity. |
| A `TotalRate` rule whose reactant pattern touches a component that its molecule type declares two or more of | RM and NFsim disagree on the rate and BNG2 cannot settle it, since it does not implement `TotalRate` for network simulations at all (issue #61). Such a component can land on more than one of a molecule's slots, which is exactly what NFsim permutes over: it expands the rule into one reaction class per permutation and gives *each* class the whole total rate, so the rule runs at `rate × #{populated permutations}`, while RM takes the rate law as the whole propensity. Measured on `C(s) + D(t)`: 1.00x with one free site, 2.02x with two, 2.98x with three. BNG2's network expansion implies a third number again. Name the components distinctly, or drop `TotalRate` and fold the reactant counts into the rate law. The test is structural and deliberately conservative — every `TotalRate` rule in NFsim's own validation models (`v21`–`v26`), in `oscSystem`, and in the RuleHub examples names its components distinctly and is **not** refused. |
| `{MatchOnce}` on a reactant pattern the rule transforms, where one complex can hold two placements of its reaction center (or two of a molecule its rate law tags) | BNG2 makes one reaction per species from such a reactant, at the first match it finds; RM counts one per placement of the reaction center, so it would fire the rule up to as many times faster as a complex holds matches — 2x on `{MatchOnce}A(s~0) -> A(s~1)` over `A(b!1,s~0).A(b!1,s~0)` (issue #153). Which match BNG2 finds first depends on how it orders the species' molecules and components, so RM refuses rather than guesses. The message names the rule, the pattern and the reason. See "MatchOnce" below for what runs. |
| A rate law reading `reactant_N()` on a rule with fewer than `N` reactant patterns | There is no such reactant to count, so the placeholder never receives a value: a propensity of zero and a rule that silently never fires (issue #59). |
| A rate law reading `reactant_N()` that is also a local (per-instance) function | RM resolves reactant counts for whole-rule rate functions only. The placeholder would again read zero, giving the same silent no-op. |
| A local rate law that reads tags in two places, where it is not a product of a factor for each place, or the two places are in one reactant pattern | BNG2 reads each tag at the molecule or complex it sits on. RM prices a local rate law as one factor per reactant pattern, each read at one molecule or over one complex, so it cannot read a sum across the reactants (`k*(SA(x)+SB(y))`), a built-in of both tags (`exp(SA(x)-SB(y))`), or two tags on one reactant pattern (`FunctionProduct("fA(x)","fC(y)")` on `A%x(c!1).C%y(a!1)`). RuleMonkey 3.14.0 read each of them at one molecule, at a rate BNG2 does not give the rule, or not at all (issue #183). The message names the rule and both tags. |
| A local rate law that applies an observable to a function argument that names no tag where it is read: one passed a number, a parameter or an expression (`fx(1)`, `fx(k)`), or one that no call passes and nothing binds | BNG2 reads such an observable in the species of its network that the value indexes, a count with no counterpart in a network-free model, and stops generating the network at an argument nothing binds. RM reads an observable applied to an argument only at a tag; RuleMonkey 3.14.2 and earlier read it where the rest of the rate law reads (issue #186). The message names the rule, the observable and the function. |

The CLI's `--ignore-unsupported` flag downgrades these to runs-anyway
mode. Each error message includes the specific behavior change that
results — embedders inspecting the feature list can replicate that
decision per-feature.

## Best-effort warnings (Warn severity)

These are emitted as `Severity::Warn` and the run proceeds.

| Trigger | Effect |
|---|---|
| Any rule with `MoveConnected` operation | Requires compartments; emitted as a warning because RM ignores the operation entirely. |
| Any rule with a `priority` attribute | Honored as ordinary rule firing; the priority modifier is ignored. |
| Any `TotalRate` rule not caught by the refusal above | Runs on RM's reading: the rate law is the whole propensity. Warned because BNG2 does not implement `TotalRate` for network simulations, so there is no BioNetGen result to check the model against. NFsim agrees with RM on these shapes (verified on unimolecular, heterodimer, homodimer carrying `symmetry_factor="0.5"`, zero-order synthesis, and an observable-driven rate law). |
| A rate law reading `reactant_N()` on a rule not marked `TotalRate` | Runs, but the reactant counts land on the propensity twice — once inside the law and once as the rule's own match counts — so the rate grows with the square of each count rather than in proportion to it. NFsim reads it the same way, so this is not a divergence from it. Mark the rule `TotalRate` if the law was meant to give the whole propensity. |
| An `MM(kcat,Km)` rule whose substrate or enzyme pattern can match more than one species | BNG2 expands this into one MM reaction per matching species pair, each evaluating the law on that pair's own counts, so its ODE/SSA runs faster than RM — measured 2.00x for a two-species substrate in saturation, 1.81x for a two-species enzyme with the enzyme in excess. RM applies one law to the summed match counts. Enumerate the species in separate rules for BNG2's reading, or write the enzyme mechanism explicitly (issue #45). |
| An `MM(kcat,Km)` rule with a non-unit `symmetry_factor` that transforms **both** reactant patterns | The factor cannot be attributed to a slot from the XML, the scalar being a product of both patterns' factors. RM applies the whole factor to the substrate count, which reproduces BNG2 for the ordinary catalyst shape and anywhere the law is linear, and runs up to 2x fast against BNG2 in saturation if the symmetry was the enzyme slot's (issues #37, #45). |

## Multi-molecule reactant patterns

A reactant pattern may be a `.`-joined complex — `A(b!1).B(a!1)` — on a
unimolecular, bimolecular, or n-ary rule.

**What is counted is reactions, one per reaction center.** The reaction
center is what the rule changes: every component whose state or bond it
changes, and every molecule it deletes. BNG2 treats two matches of a
pattern into one species that put the center in the same place as a single
reaction, however they differ elsewhere (`filter_identical_by_rxn_center`
in BNG2's `RxnRule.pm`), and RM counts the same way. So in

```bngl
L(r!1,r!2).R(l!1,s~0).R(l!2) -> L(r!1,r!2).R(l!1,s~1).R(l!2)  k
```

an R linked to two other R through two different L fires at `k`, not
`2k`: the two matches differ only in which L, which the rule does not
touch. A center that spans two molecules is counted per placement of the
whole center: `La(r!1,r!2,s~0).Ra(l!1,t~0).Ra(l!2) -> ...`, which also
changes the first R, fires at `2k` on an L between two R, because either R
can be the first. The symmetry factor BNG2 writes into the XML covers what
is left, the automorphisms that move the center itself, and RM applies it
on top.

How RM gets there: each pattern is *seeded* on one of its molecules, its
matches are enumerated by walking the pattern's bonds out of the seed
(branching wherever a symmetric component can be filled more than one
way), and the per-molecule count `c(m)` that weights the draw is the number
of distinct center placements among the whole matches whose seed lands on
`m`. Summed over seed molecules, that is the reaction count only if no
placement can be reached from two seeds — which holds when the seed is
itself in the center. So the seed is the pattern's first molecule *in the
reaction center*, not its first molecule (NFsim, too, heads each reactant
pattern at a molecule the rule transforms). The exceptions: a pattern carrying a per-molecule
local-function tag is seeded on the tagged molecule, where the factor is
evaluated (see the local-function notes above), and a pattern the rule
does not transform at all is pure context, counted once per complex (issue
#33).

Until issue #88 RM seeded every pattern on its first molecule and collapsed
matches only on that molecule's own changed components. A rule that listed
untransformed context first counted each center once per context molecule
that reached it (2x above); a center on two molecules was collapsed to one
(1x where BNG2 has 2x); and the collapse could keep a seed embedding that
dead-ended and drop the one that reached a whole match, which made such a
rule inert. A `.`-joined context molecule with two copies in the complex
(`F().E(s~0)`), and a deleted molecule with symmetric components
(`A(b) -> 0 DeleteMolecules` on an `A(b,b)`), were each counted twice.

Two things follow for the sampler, and both are enforced:

- **The embedding is drawn among the ones that reach a whole match**, not
  among all embeddings of the seed molecule alone, and uniformly over
  center placements, however many whole matches reach each. A seed can offer an
  embedding that goes nowhere: an `A(d,d)` bonded to a D on one `d` and an E
  on the other has two embeddings of `A(d!1)`, and only the one that lands
  on the D extends to `A(d!1).D(d!1)`. Treating the dead end as a null event
  instead would fire the rule slow by exactly the fraction that dead-ends —
  a factor of 2 in that example.
- **The whole assignment must be injective.** Rejecting same-molecule
  *seeds* is not enough: a molecule pulled in through one pattern's bonds
  can be another pattern's match as well (`A(s,d!1).A(s,d!1) + A(s)` can
  draw the dimer's second A for the second slot), and firing on that
  consumes one molecule twice — under `DeleteMolecules`, deleting it twice.
  Such a draw is rejected as a null event. The propensity counts it, so the
  rejection makes the realized rate the injective count exactly rather than
  approximately. Under `-bscb` these draws are already gone: the two seeds
  share a complex, so the same-complex check rejects them first.

## MatchOnce

`{MatchOnce}` before a reactant pattern (`matchOnce="1"` on its
`<ReactantPattern>` in the XML) tells BNG2 to stop at the first match of
the pattern into a species (`isomorphicToSubgraph` in `SpeciesGraph.pm`),
so the rule makes one reaction per species from that reactant, at that
match. RM also reads the attribute on the `<ReactionRule>`, as a default
each pattern's own attribute overrides, and takes `"1"` or `"true"` in any
case. BNG2 writes only the first form. NFsim reads the same two places,
and of these values `"1"`, `"true"` and `"True"`.

RM does not implement the first-match rule. Which match is first is set
by BNG2's order of the species' molecules and components, which sorts them
by name, state and bonds and leaves ties in the order the network
generator met them, so on a species with two matches it can depend on how
the species was made. RM counts a transformed reactant once per placement
of its reaction center (see "Multi-molecule reactant patterns" above).
The two agree wherever one complex holds at most one placement, and RM
runs MatchOnce there:

- **A reactant the rule leaves unchanged** (context). RM counts it once
  per complex whatever the attribute says (issue #33).
- **A reactant whose whole species the rule deletes** (`A() -> 0`, no
  `DeleteMolecules`). Counted once per complex too.
- **A reactant where the rule changes no component a type declares twice,
  and no chain of the bonds the model can make leads from a component the
  pattern does not list free to a second molecule of the type of any
  pattern molecule the rule changes** (one with a component whose state or
  bond the rule changes, or one the rule deletes). Each such molecule then
  holds its part of the reaction center in one way, and a complex the
  pattern matches holds no other molecule that could, so there is one
  placement.

A local rate law tagged on one molecule of the pattern (`%x` on a
molecule) adds that molecule to the ones the last condition is about,
even where the rule does not change it: RM counts one instance per tagged
molecule a placement reaches (see "A per-molecule tag on any molecule of a
pattern" above), so a complex holding two of them holds two instances.
`{MatchOnce}Y(p~0,x!1).X(y!1)%t -> Y(p~1,x!1).X(y!1)%t f(t)` over a `Y`
bound to two `X` is refused, though it changes the one `Y`; tagged on the
ligand of a receptor that binds one, it runs.

For the last, RM follows the bonds the model can make between two
molecules: every one a seed species holds and every one a rule's `AddBond`
makes (BNG2 writes an `AddBond` for every bond a rule makes, a synthesized
molecule's included). From each pattern molecule the rule changes, of type
T, it goes out through each component the pattern does not list free, and
on through every molecule those bonds reach, entering each through one
component and leaving through another, or through a second copy of a name
the type declares twice. If no such chain comes back to T, no complex holds
two. A receptor `R(l,Y~0~P)` bound to a ligand `L(r)` with no other site
runs, whether the pattern is `{MatchOnce}R(Y~0)` or
`{MatchOnce}L(r!1).R(l!1,Y~0)`; so does `{MatchOnce}X(y!1).Y(x!1,p~0) ->
X(y!1).Y(x!1,p~1)` over a `Y` bound to two `X`, which matches twice but
changes the one `Y`. A bond within one molecule, as in a ring a rule
closes on one molecule, brings no second molecule in.

The walk is by molecule type and ignores states and what a rule requires
before it binds, so it can refuse a reactant that no complex the model
makes holds twice; it does not run one that a complex does. The test of a
component the type declares twice is conservative too: it refuses
`{MatchOnce}S(b~0,b~1) -> S(b~1,b~1)`, although the states let only one
copy of `b` be the changed one. A rule that bonds two molecules already
bonded to each other, closing a ring between them as bivalent binding
does (`A(x!1,y).B(x!1,y) -> A(x!1,y!2).B(x!1,y!2)`), looks to the walk like
a chain to a second `A`, so a MatchOnce flip of `A` in the same model is
refused, though no complex holds two. A bond RM cannot place on two
components of the model's types refuses every MatchOnce reactant the walk
would decide.

Anywhere else the reactant is refused at load (Tier 0, above), with a
message naming the rule, the pattern and the reason, and for a chain of
bonds, the bonds. Against BNG2's network, RM was off by 83 to 122 standard
errors on each of eleven refused shapes measured (40 runs of 1000 complexes):
a flip on a dimer, the same as the first of two reactants, a flip on a
chain `U.V.U` through a molecule of another type, a molecule delete on a
dimer, a flip of a component the type declares twice, a flip on either end
of a trimer whose ends differ, a bond made to one of two sites of the same
name, and four two-molecule patterns: a flip on a homodimer,
`{MatchOnce}J(d!1,s~0).J(d!1,s~0) -> J(d!1,s~1).J(d!1,s~0)`, which holds a
match on either subunit; `{MatchOnce}L(r!1,s~0).R(l!1) ->
L(r!1,s~1).R(l!1)` on a receptor `R(l,l)` bound to two ligands; a flip of
both molecules of `{MatchOnce}Hb(p!1,s~0).Pb(h!1,s~0)` on an `Hb`
bound to two `Pb`, which only the walk from `Pb` finds; and the `Y.X`
rule tagged on `X` above. On that last one the two differ without
`{MatchOnce}` too, because BNG2 makes one reaction there and RM one per
tagged molecule (see "A per-molecule tag on any molecule of a pattern"
above).

What the load decided can change only through a species the run adds, so
`add_species`, `set_species_count` and `load_state` refuse one whose bonds
would let a complex hold two placements of a MatchOnce reactant RM ran. They
count every kind of bond the session can already make: the model's own,
and every kind a species added before, or the loaded state, brought in. An
`add_species` or `set_species_count` refused for its bonds changes nothing; a
refused `load_state` leaves no session, as any `load_state` that fails does.

`--ignore-unsupported` runs a model refused at load anyway, counting each
placement, which is the rate BNG2 gives without `{MatchOnce}` for every
reason but a rate law tagged per molecule, where the two differ with or
without the attribute. It does not reach the run-time refusals, which are
exceptions; but they do not check a reactant the load already reported, so
a model run that way is not stopped later for it.

## N-ary reactant rules

A rule may carry three or more `+`-separated reactants — `A + A + A -> P`,
`A + B + C -> P`, `A(s,d!1).D(d!1) + A(s) + A(s) -> P` — under an elementary
rate law. Each reactant pattern may be a single molecule or a `.`-joined
complex, as on a bimolecular rule, so long as its molecules are bonded to
each other. Up to 6 patterns are supported; shapes outside that are refused
at Tier 0 rather than run (issues #24, #26).

Such a rule takes a dedicated path in the engine, separate from the two-slot
machinery that serves uni- and bimolecular rules. Reactant pattern `i` is
*seeded* on its first molecule in the reaction center, and `c_i(m)` counts
the reaction-center placements of the whole pattern that put that seed on
molecule `m` — for a single-molecule pattern, just its embeddings on `m`
(see "Multi-molecule reactant patterns" above). The propensity is mass action over
tuples of *distinct* seed molecules,

```
a = k · symmetry_factor · Σ_{(m_0..m_{n-1}) all distinct} Π_i c_i(m_i)
```

evaluated exactly by expanding the distinct-tuple sum over the partition
lattice of the slot indices (see the `NaryState` comment in
`cpp/rulemonkey/engine.cpp`). BNG2 emits `symmetry_factor = 1/n!` for `n`
identical patterns, so the familiar closed forms fall out: with one embedding
per molecule, `A + A + A` gives `k·N(N−1)(N−2)/6` and `A + B + C` gives
`k·N_A·N_B·N_C`.

Reactants are drawn one slot at a time, weighted by embedding count, and
retried until the `n` seeds are distinct — which reproduces exactly the
distribution the propensity integrates, so for a rule of single-molecule
patterns no null events are spent on coincidences.

Within a slot, the embedding is drawn from the seed embeddings that actually
extend to a whole match — the ones `c_i(m)` counted, as described under
"Multi-molecule reactant patterns" above.

A multi-molecule pattern needs one more step. Seed distinctness does not
prevent a molecule pulled into one slot's complex from also being another
slot's seed, or from sitting inside another slot's complex — firing on such
a draw would consume one molecule twice. Those draws are counted by the
propensity above and rejected by the sampler as null events, so the realized
rate is the injective count `D_inj` exactly:

```
D · k · sf · (D_inj / D)  =  D_inj · k · sf
```

This is the same inflated-propensity/null-event trick the bimolecular
sampler uses for same-molecule and same-complex draws; the cost is wasted
SSA cycles in proportion to how often the patterns overlap, which is rare —
and rarer still under `-bscb`, which rejects same-complex seed pairs first.

### What is and is not covered

| Left-hand side | Handled? |
|---|---|
| `A + A + A`, `A + B + C`, `A + A + B` — 3 to 6 single-molecule patterns, elementary rate | **Yes**, simulated |
| A pattern that is a bonded complex, e.g. `A(s,d!1).D(d!1) + A(s) + A(s)` | **Yes**, simulated |
| 7 or more reactant patterns | No — Tier-0 refusal |
| A `.`-joined pattern whose molecules are not bonded to each other, e.g. `A(s).D(d!+) + A(s) + A(s)` | No — Tier-0 refusal |
| A `Function` (global or local) rate law on 3+ reactants | No — Tier-0 refusal |
| `MM(kcat,Km)` on 3+ reactants | Cannot arise — BNG2 refuses to write the XML |

A left-hand side in the "No" rows is refused at load: `rm_driver` exits 2
and names the rule and which of the three it hit.  `--ignore-unsupported`
runs the model anyway with that rule inert, and the engine then emits its
own `WARN` line for the same rule, so the inertness is stated on both
paths rather than inferred.

That second, engine-side warning is deliberate belt-and-braces.  The
load-time refusal decides from the raw XML, while the engine decides from
the parsed rule; if those two ever disagree about a shape, the run stays
loud instead of quietly producing a valid-looking trajectory.

Before this was implemented such a rule was *silently inert*: it scored zero
embeddings, held zero propensity, and never fired, while the rest of the
model simulated normally and mass stayed conserved.

## Energy-based BNGL (eBNGL)

RM supports energy rules written with the `Arrhenius(phi, Ea0)` rate law
when the rule makes one bond between two reactant patterns, or breaks one
within one, between molecules of two types, with no other operation. It
runs each such rule one of two ways (issue #109):

- **Expanded at load**, where that is exact. The loader expands the rule
  into a finite set of conventional rules with pre-computed rate constants
  (Sekar 2015, *Rule-based Modeling of Cell Signaling*, Ch. 3; ported from
  NFsim, RuleWorld/nfsim commit `c4f1bb2`), which then run through the
  ordinary SSA loop unchanged. The port lives in
  `cpp/rulemonkey/energy_expand.{hpp,cpp}`.
- **Counted at each firing**, everywhere else (the exact path, below).

For a binding rule `mt1(s1) + mt2(s2) <-> mt1(s1!1).mt2(s2!1)`, the
expansion works like this:

- The energy patterns that overlap the reaction-center bond are the only
  ones whose match count changes when the bond forms, so only they
  contribute to ΔG (Sekar Corollary 3.3-43).
- Patterns that pin only the reaction center are "always" contributors;
  patterns that additionally require context (another bound site, or a
  third molecule) are "conditional" and gate on that context.
- The rule expands into `2^n` context variants (n = number of distinct
  context conditions), each a conventional binding or unbinding rule whose
  reactant templates carry the context as extra bound/free component
  constraints. BNG2 writes a reversible rule as two `ReactionRule`s, the
  second named `_reverse_` followed by the first's name, and each is
  expanded in the direction it writes (AddBond: binding, DeleteBond:
  unbinding). A unidirectional rule gives one direction.
- Each expanded rule's rate is BNG2's (`RateLaw.pm`, `evaluate_local`):
  `exp(-(Ea0 + phi·ΔG))`, with ΔG the free-energy change of the reaction
  the rule writes, and `exp(-(Ea0 + (1-phi)·ΔG))` for the reverse half of
  a reversible rule. The binding ΔG of a variant is negated for a rule
  that breaks the bond. So a reversible binding rule binds with
  `phi·ΔG` and unbinds with `(1-phi)·(-ΔG)`, which is the same number as
  `(phi-1)·ΔG`. A rule written in the unbinding direction, reversible or
  unidirectional, takes `phi` on the unbinding.
- There is no `RT`. Energies are in units of RT, as in BNG2's network. A
  model that works in kJ/mol defines its own `RT` and divides by it where
  it uses it, as BNG2's `Models2/energy_example1.bngl` does:
  `Arrhenius(phi, Ea0/RT)`, and an energy pattern worth `Gf/RT`. A
  parameter named `RT` is an ordinary parameter. Until issue #107, RM
  divided every exponent by a parameter named `RT`, or by 2.478 if the
  model had none, so a model without one ran with every energy divided by
  2.478 and a model in BNG2's style was divided twice. It also gave every
  bond-breaking rule `(phi-1)` on the binding ΔG, which is wrong for a
  rule written in the unbinding direction unless `phi = 0.5`.
- `phi` and `Ea0` are the two `Arrhenius` rate constants, whatever the
  model writes there. Energy-pattern values come from the
  `<EnergyPattern expression="...">` attribute.

Each expanded rate is stored as a symbolic expression of the model's
parameters, so `set_param` on `Ea0`, `phi`, an energy-pattern `Gf`, or a
parameter they are written in terms of, such as a model's own `RT`,
**does** re-resolve the baked rates on the next run (same path as
ordinary `Ele` rate constants).

BNG2 writes the reverse half of a reversible rule X as a rule named
`_reverse_X`, with X's rate constants and the mirror image of X's
operation, and the name is the only mark the XML carries. So RM reads a
rule named `_reverse_X` as a reverse half only when the model also has an
Arrhenius rule X with the same rate constants whose one operation is the
opposite bond operation on the same two sites. A rule the modeler labels
`_reverse_X` without such an X is a rule as written, and BNG2 gives it
`phi`; until issue #109, RM gave it `1-phi`. One case cannot be told apart:
two unidirectional rules, X and one labelled `_reverse_X`, that mirror each
other and name the same parameters for phi and Ea0, write the same XML as
one reversible rule, in either orientation. RM reads them as one and gives
the second rule `1-phi`, where BNG2 gives it `phi`. Given numbers instead
of parameters, BNG2 writes each rule its own `_Aphi_N` and `_AEact0_N`, and
the two are told apart.

**Which rules expand.** The expansion turns each energy pattern holding the
reaction-center bond into at most one condition, "this site of a center
molecule is bound to anything", and builds every rule from the two bond
sites alone. That is exact only when every energy pattern whose count the
bond changes is

- the bond alone, `A(b!1).B(a!1)`,
- the bond plus a `!+` on a site of one of its two molecules,
  `A(b!1,c!+).B(a!1)`, or
- the bond plus one bond from a site of one of its two molecules to a
  molecule of a third type, `A(b!1,c!2).B(a!1).C(a!2)`, where nothing but
  C's `a` can ever bind A's `c` (judged from every bond of the seed species
  and the rules' patterns),

where A declares one `c` and does not name it like the reaction site; with
no internal state and no site required free anywhere in the pattern, and
no `!?` that BNG2 counts more than once. BNG2 divides a pattern's matches
by its automorphisms, so k `!?` components on the m same-named components
the rest of the pattern leaves count C(m, k) times: `L(r!1,r!?).R(l!1)`
counts twice on `L(r,r,r)`, and `L(r!1,r!?,r!?).R(l!1)` once. The rule's
own reactant pattern must also name the two bond sites and nothing else,
`!?` aside, and a rule that breaks the bond must write `+` between its
products. An energy pattern that does not hold the bond and does not
constrain either of its sites, such as `A(s~1)`, cannot change with it,
and does not affect the rule.

Outside that, the expansion drops or misapplies the context: an energy
pattern with a state, a site required free, wildcard bonds only
(`L(r!+,r!+)`), a `!+` or a second bond on a site named like the reaction
site, a context site with more than one possible partner, context two
bonds out, two context conditions (which it applies when either is met),
or a `!?` BNG2 counts more than once, and any context in the rule's own
reactant pattern (which it drops, so the rule fires on complexes BNG2 never
lets react). RuleMonkey 3.11.0 ran all of these through the expansion with
no warning, 48 to 52 standard errors off BioNetGen's network on the issue's
reproducers.

**The exact path.** Every other rule runs as itself, with its own reactant
and product patterns, and its rate is counted at each firing as BioNetGen's
network counts it per reaction. BNG2 weighs an energy pattern in a species
by its matches divided by its automorphisms (`EnergyPattern.pm`), and gives
a reaction dG = Σ G × (weight in products − weight in reactants). Matches
and automorphisms are counted by BNG2's own rules (`SpeciesGraph.pm`,
`isomorphicToSubgraph`): a `!+` lands on any component with one bond, which
in a pattern a `!+` or `!?` counts as, so `L(r!+,r!?)` has two
automorphisms; a `~?` asks for some state. For a connected pattern, the
matches a bond changes are exactly those that put some pattern component on
one of the bond's two components, so RM counts dG of a firing from those
alone, on the complexes the bond joins or parts
(`cpp/rulemonkey/energy_match.{hpp,cpp}`). The rule rides the local-rate
machinery: a per-molecule weight bounds the rate of any firing at that
molecule, the engine draws firings against those weights, and keeps each
with probability (its counted rate) / (the weights it was drawn against),
so the rule fires at BNG2's rate.

- A rule that breaks its bond keeps on a molecule the largest counted rate
  among its bonds of the rule's kind.
- A rule that makes its bond splits dG into a term each end's own complex
  decides, and for each pattern bond of the rule's kind a product of the
  matches on its two sides. Each end's weight carries its own term, and
  the product wherever one side is a single site, so the weights are exact
  unless an energy pattern has context on both sides of the bond, such as
  `A(b!1,c!2).B(a!1,d!3).C(a!2).D(a!3)`. Such a product is bounded: end 0's
  weight carries it at the most matches the far side can have, where that
  raises the rate. A pair can then be drawn up to e^(c·|G|·L·R) times more
  often than it fires (c = phi or 1-phi, L and R the two sides' most
  matches). Where that factor exceeds e, the rule is split instead into one
  rule per number of far-side matches, up to 8, each keeping only the pairs
  whose far-side site is in its class, which prices every pair exactly. The
  split rules are named after the rule with `_arr_c0`, `_arr_c1`, …
  appended, as the expanded ones take `_arr_v0`, …. A product left bounded
  past e is reported with a warning, since most draws may then be thinned
  away.
- A rule that makes its bond joins two complexes, as BNG2 applies a rule
  with two reactant patterns, so a drawn pair already in one complex never
  fires, under `-no-bscb` too.
- `set_param` on `phi`, `Ea0`, an energy, or anything they are written in
  terms of re-resolves them for the next run.

The exact path does more work per event than the expansion: the engine
recomputes the weights of every molecule in each complex an event changes,
so the cost per event grows with the size of the complexes events touch,
and in a gelling multivalent system with the size of the gel. On a
bivalent ligand–receptor system that keeps forming and breaking chains, it
measured 20 to 60 µs per event (2,000 to 20,000 molecules), against 2.5 µs
for the same rule expanded, with almost no draw thinned away.

**Refused** (Tier 0): energy rules that change a state or add or delete a
molecule, rules that make or break more than one bond, intramolecular
ring-closure binding, rules with more than two reactants, **same-type
homodimer binding** (`A + A <-> A.A`; the context reactant attribution and
the molecularity-1 symmetry factor are not handled for automorphic
reactants), rules carrying **exclude/include constraints**, and, for a rule
the expansion cannot price, an energy pattern whose molecules are joined
only by `.`: BNG2 counts it per complex, so joining or parting two
complexes can change its count, and so can the bond's sites going from
bound to free. That refusal is spared where neither can happen: a pattern
naming a molecule type no bond can bring into a complex with either of the
rule's two, and, beside an unbinding written with `.` (which never parts a
complex), a pattern that asks nothing of the bond's two sites. Each
refusal names the rule and the reason. To simulate a refused model, use `generate_network()` + ODE/SSA.
Energy patterns paired with `Function`-type rate laws that inline the
Boltzmann factors by hand (e.g. `isingspin_localfcn`, `ft_energy_patterns`)
are a separate, long-supported path and need no expansion.

## Embedder integration pattern

```cpp
rulemonkey::RuleMonkeySimulator sim("model.xml");

bool any_errors = false;
for (const auto& f : sim.unsupported_features()) {
  if (f.severity == rulemonkey::Severity::Error) {
    log_error("RM cannot honor BNGL feature {} ({}): {}",
              f.element, f.feature, /* your model id */);
    any_errors = true;
  } else {
    log_warn("RM warning: {} — {}", f.element, f.feature);
  }
}
if (any_errors) {
  // Decide per-feature whether to refuse or fall back to a
  // different backend; do NOT call sim.run() if you'd misinterpret
  // an Error-level construct.
  return;
}

auto result = sim.run({0.0, t_end, n_points}, seed);
```

### Where a run starts: `t_start`

`TimeSpec::t_start` is where the seed state sits on the model's clock. The
first row records the seed state, the run spans `t_end - t_start`, and a
rate law that reads `time()` reads absolute model time from `t_start` on.
That is BNG's network `simulate` with a nonzero `t_start` (`run_network -i`).
BNG2.pl's `simulate_nf` instead starts NFsim's clock at 0 and reports time
elapsed since `t_start`. For a model whose rates do not read the clock the
two give the same trajectory, shifted by `t_start`.

A session takes the same origin from `initialize(seed, t_start)`, which
leaves `current_time()` at `t_start`. `parameter_scan` starts each fresh
point there. A carry-over chain (`reset_conc = false`, and `bifurcate`)
starts its first point there and continues on the same clock, so its point
`k` covers `[t_start + k*d, t_start + (k+1)*d]` for `d = t_end - t_start`.

Before issue #98, a nonzero `t_start` started the clock at 0 and simulated
`[0, t_start]` before the first row. A run asked for `[5, 7]` ran 7 time
units, and its first row was not the seed state.

Events are placed on the time elapsed since the call started, and the
model's clock is read off it as start + elapsed (issue #110). A waiting time
is never added to the model's clock itself, so a late `t_start` loses no
resolution. For a model whose rates do not read the clock, a run over
`[1e13, 1e13 + 2]` is the run over `[0, 2]`, draw for draw. A grid's points
sit at `i*dt` past `t_start` even where their labels round together. Only
the clock a rate law reads is rounded, as it is for BNG's network
`simulate`: doubles near 1e13 are 2e-3 apart, so from there `time()` moves
in steps of 2e-3. Each `simulate()` or `step_to()` call starts its elapsed
clock again at the session's time. Before #110, waiting times were added to
the model's clock in doubles. From `t_start = 1e12`, where doubles are
1.2e-4 apart, they were rounded away or up to a whole spacing, and the run
fired too slowly. From 1e13 the tolerance for "this sample is at the start"
was 10 time units, so a sample at `t_start + 2` recorded the seed state.

A call leaves `current_time()` at its `t_end`, also when nothing is left to
fire, unless the molecule limit, a cancellation or an error stops it first.
Before #110 a session of a model whose rates do not read the clock kept the
time of its last event once nothing could fire, and the next `simulate()`
from `t_end` was refused. `t_end` must be finite: an infinite one has no
grid to sample and no time to leave the clock at.

### Recording at explicit output times

`TimeSpec` samples a uniform `t_start..t_end / n_points` grid by default.
To record at an explicit, possibly non-uniform list of instants instead
— typically an experimental dataset's time points, so an embedder can fit
against them directly — set `TimeSpec::sample_times` to a sorted-ascending
vector; it overrides the `n_points` grid:

```cpp
rulemonkey::TimeSpec ts;
ts.t_start = 0.0;
ts.t_end   = 120.0;            // still bounds the run
ts.sample_times = {0.0, 5.0, 15.0, 30.0, 60.0, 120.0};  // ascending
auto result = sim.run(ts, seed);   // result.time == sample_times
```

Sampling is non-invasive: output times never draw from the RNG or perturb
reaction selection, so the realization (and `result.event_count`) is
bit-identical to the uniform-grid run at any instants the two schedules
share. `t_end` still bounds the SSA loop, so set it to at least the largest
sample time; times at/after `t_end` (and any below `t_start`) are still
emitted, recorded at the final/initial state. An out-of-order list throws
`std::runtime_error`. This mirrors BNG2.pl's `simulate_nf` `sample_times`.

## Open work

Neither of the two issues this section used to defer to is open any more,
so each entry states its own tracking status rather than implying a live
ticket.

- Compartment volume scaling (cBNGL) — **untracked**.
  [#21](https://github.com/richardposner/RuleMonkey/issues/21) was closed
  as *not planned* (2026-07-13), so nothing schedules this; the gap itself
  is unchanged. Compartments stay a Tier-0 refusal, because a well-mixed
  reading of a compartmental model gets bimolecular rates silently wrong;
  `--ignore-unsupported` runs one anyway at volume = 1.
- Energy-based BNGL (eBNGL) beyond 2-reactant heterodimer binding —
  **untracked**. [#20](https://github.com/richardposner/RuleMonkey/issues/20)
  is closed as *completed*: it delivered the binding case in 3.6.0, and
  does not cover the rest. Still refused at Tier 0 are state-change energy
  rules, intramolecular ring-closure binding, >2-reactant energy rules,
  same-type homodimer binding, binding coupled to another operation, and
  rules carrying exclude/include constraints — the same scope NFsim's own
  eBNGL implements. Connected energy patterns and reactant context of any
  shape run, counted at each firing where the load-time expansion cannot
  price them ([#109](https://github.com/richardposner/RuleMonkey/issues/109));
  an energy pattern joined only by `.` that the rule's bond can reach is
  refused. See "Energy-based BNGL (eBNGL)" above.
- Hybrid particle-population SSA — open work, no scheduled implementation.
- Multi-molecule Fixed species — would require pattern-based
  re-instantiation; not currently implemented (refused at Tier 0).
- Pattern canonical labeling (nauty integration) — flagged in
  `CHANGELOG.md` as the leading candidate for the next major
  performance work; no impact on coverage, only on speed for models
  with many isomorphic complexes.
