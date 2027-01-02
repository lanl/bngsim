# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [3.17.0] — 2027-01-01

### Removed

- **`set_block_same_complex_binding` and the `-no-bscb` flag** (issue #139),
  deprecated since 3.13.0. The warning they printed said 4.0; they go now
  instead. RuleMonkey now always applies BNGL's `+`: the reactants of a rule
  come from different complexes, and its products end in different complexes.
  That was the default, so runs that did not turn it off give the same output
  as before. A program that calls the method no longer compiles: delete a call
  with `true`. `false` and `-no-bscb` ran NFsim's loose mode, without complex
  bookkeeping, which BNGL does not define; to reproduce such a run, run NFsim.
  `rm_driver` and `rm_scan` refuse `-no-bscb` with an error that says so, and
  still accept `-bscb`, which has no effect.

### Changed

- **Faster events** (issues #131, #133 and #173). An observable of molecules
  joined by bonds, such as `A(b!1).B(a!1,s~P)`, is now recounted after an
  event only where the event can have changed it, as observables of one
  molecule already were. Matching such patterns, and carrying the molecules an
  event touched from one step to the next, no longer allocate memory each time.
  Over the 17 models we time, a run takes less CPU time by a factor of 1.1
  (`tlbr`) to 4.3 (`r10`), with a median of 1.5. Results do not change.
- **`rm_driver` and `rm_scan` start 0.2 s sooner on macOS.** They exported
  every ExprTk symbol linked into them, and the macOS loader looked each one
  up by name before the program ran. They now export none. Linux builds and
  programs that embed the library are not affected.
- **The phase timers run only when they are printed.** The engine read the
  clock five times an event for the report `RM_PRINT_TIMING=1` prints, whether
  or not it was asked for. That was 5 to 7% of a run with cheap events.
- **A standalone build computes arithmetic in the order it is written** (issue
  #279). ExprTk regroups it when it parses, so `(a/3)/7` was computed as `a/21`.
  The two can differ in the last bit, and by more at the ends of the range:
  `(a/1e-10)/1e10` with `a` = 1e300 gave 1e300, where the text as written
  overflows. A rate law or function that chains multiplications and divisions,
  or additions and subtractions, can change so, and a run that reads one can
  then take another path from the same seed. None of our test models changes.
  The change comes with the vendored BNGsim expression layer, which moves from
  lanl/bngsim `006ce23` to `af65a60` (lanl/bngsim#2554) and gains a header,
  `exprtk_as_written.hpp`. ExprTk itself does not change. Inside a BNGsim build
  RuleMonkey links BNGsim's own layer, so the change reaches it from there.

### Fixed

- **`set_param("x", 0)` makes a zero written `0.0` false** (issue #275).
  BNG2.pl counts such a zero as true where another parameter tests it, so with
  `x 0.0` and `c 5` it gives `p if(x,c,7)` the value 5, and `setParameter("x",0)`
  makes it 7. In 3.16.0 the override moved nothing, because `x` was loaded as 0,
  and `p` stayed at 5, with no error. `set_params`, `parameter_scan` and
  `bifurcate` did the same: the point `x` = 0 of a scan ran at 5. A model with no
  parameter that tests a zero written so is not affected, and neither is a run
  without overrides.

## [3.16.0] — 2026-12-29

### Added

- **`set_max_clock_step(dt)`** sets the longest step in which a rate that reads
  `time()` is integrated between events (issue #222). The default stays a
  thousandth of each `run`, `simulate` or `step_to` call. A shorter step finds
  narrower pulses, and a longer one makes many short calls cheaper: 1,000
  calls of 0.01 with a rate of `0.01*exp(-0.1*time())` take 0.34 s by default
  and 2.4 ms with a step of 0.01.

### Changed

- **CI and the harness scripts run BioNetGen 2.9.7.** The
  `feature_coverage` and `perf_diff` jobs download 2.9.7, and
  `benchmark_feature_coverage.py`, `benchmark_time_horizon.py` and
  `generate_basicmodels_refs.py` default to `~/Simulations/BioNetGen-2.9.7`.
  No committed XML or reference changes. RuleMonkey's trajectories are
  byte-identical on 2.9.6's and 2.9.7's XML for all 90 `feature_coverage` and
  all 31 `bng_oracle` models. The job's NFsim, which writes the two
  `feature_coverage` references that are not committed, moves from 2.0.2 to
  2.0.3 with the download, and writes the same two on macOS.

### Fixed

- **A jump to a very large rate no longer hangs the run.** With a rate such as
  `if(time()>5.3, 1e12, 0)`, the step across the jump could not be accepted at
  about half of all jump times, and was tried again for ever. No wrong result
  came of it: the run did not return.

- **A falling rate is no longer refused for what it would be after its last
  reactant is gone.** `k*(t0 - time())*Atot` is negative after `t0` only while
  there is an A. If the last one went less than a thousandth of the run before
  `t0`, the run could still be refused, for a time it looked ahead to. A rate
  that is negative at a time the run reaches is refused as before.

- **Two copies of a very symmetric complex can no longer be counted as two
  species.** The label search stopped after 200,000 orders and kept the best so
  far, which could depend on how the complex was built. It took a complex with
  that many equal orders around a core whose molecules all have the same
  neighbors without being equivalent, such as 8 A in a cage of three bonds each
  with 3 ligands on every A. Such a complex now takes a few orders (issue #219).

- **Functions and energy patterns now read the full values of the parameters,
  as BNG2.pl's simulators do (issue #269).** BNG2 writes `third 1/3` into the
  XML as 0.33333333, and functions were evaluated from those eight digits. No
  override was needed, and there was no error or warning: with `big` at 1e9,
  `100+(third-2*sixth)*big` ran at 90 and `if(third*3==1,100,10)` at 10, for
  100 and 100. An energy pattern with such a term gave about 253 bound pairs
  for BNG2's 150.5. `evaluate_expression`, Arrhenius rates and a table read at
  a parameter are fixed too. `get_parameter` still gives the number in the
  XML. NFsim reads the eight digits, so the two now differ where the rounding
  matters. Of the 331 test models, three change (`example2_fit`,
  `example3_fit` and `egfr_nf_iter5p12h10`), each by less than 1 part in 10
  million and in function values only.

- **`set_param` now works derived parameters out from full values, as BNG2.pl
  does (issue #267).** BNG2 writes `third 1/3` into the XML as 0.33333333, and
  RuleMonkey worked what derives from it out from those eight digits. Where an
  override magnified the rounding, the result was wrong, with no error or
  warning: `1+(third-2*sixth)*big` became -9 at `big` = 1e9, for 1. And 3.15.1
  refused valid overrides that reach a parameter the rounding had changed at
  load, such as the remaining fraction `1-3*third`, which is 0 in BNG2 and
  1e-08 from the eight digits. Both now give BNG2's values. In 780 random
  overrides of ordinary expressions checked against BNG2.pl 2.9.7, none is
  refused and none is wrong; 3.15.1 refused 195 and got 6 wrong. After an
  override, a derived parameter can differ from 3.15.1's in the eighth digit
  or beyond. With no override, nothing changes. An override is still refused
  where BNG2 and RuleMonkey read the expression differently (issue #258).

- **Conditions on a zero written `0.0` are now read as BNG2.pl reads them
  (issue #270).** BNG2 counts such a zero as true, so with `x 0.0` it writes
  5 for `p if(x,c,7)` at `c` = 5. RuleMonkey's evaluator gave 7. It knew `p`
  only as the eight digits in the XML, and an override that magnified their
  rounding was wrong, with no error or warning: for `p if(x,c/3,7)`,
  `1+(p-c/3)*big` became 34.3 at `big` = 1e9, for 1. A function with such a
  term was wrong without an override. Now both are right, also where the zero
  comes through another parameter, and overrides that 3.15.1 refused, such as
  one of `c`, are taken. So are those that reach `x && y` as BNG2 2.9.4 and
  2.9.5 write it. We checked 1,478 random overrides of models full of such
  conditions against BNG2.pl 2.9.5, 2.9.6 and 2.9.7: all are taken and right,
  where 1,085 were refused and 28 wrong.

- **A number written `1D3` in a function or an energy pattern is now
  refused.** BNG2.pl takes D, F and G for exponent markers and copies such a
  number into the XML. RuleMonkey's evaluator read `1D3` as 1 times `D3`, so
  in a model with a parameter of that name the function ran at a wrong value,
  with no error or warning. Without one, it did not compile. The error names
  the number and the function. The same goes for a parameter's `value=` and
  for `evaluate_expression`. Write `1E3`. No model in the repository uses such
  a number.

### Performance

- **Ring closure in large complexes is counted in time proportional to the
  complex, not to its square (issue #174).** For a reactant such as
  `L(r).R(l)`, whose molecules no bond in the pattern joins, every ligand of a
  complex searched the whole complex after each binding or release. The free
  sites of the complex are now counted once for all its ligands.
  `rm_tlbr_rings`, with rings in aggregates of a few hundred molecules, runs
  12 times faster (21.3 s to 1.8 s). The output is unchanged.

- **Rules with a local rate no longer match every molecule of a complex again
  after each event (issue #175).** The rates still have to be worked out
  again, but the matches are now kept where the event changed nothing they
  read. `AN` runs 3.4 times faster (6.4 s to 1.9 s). The output is unchanged.

- **Binding and release in large complexes cost what the smaller piece does
  (issue #132).** Breaking a bond searched all of the complex that held it,
  and a molecule joining a large complex could move the large one's members
  over to its own. `tlbr`, whose aggregates reach thousands of molecules,
  runs 8 to 13 times faster, depending on the length of the run (3.4 s to
  0.44 s in the benchmark's). For a rule with a reactant such as
  `L(r).R(l)`, whose molecules no bond in the pattern joins, a seed can give
  another trajectory of the same process, since the equally likely matches in
  a complex are listed in another order. That is so for 3 of the 337 test
  models. The other 334 gave the same output as before at two seeds.

- **A Fixed (`$`) species no longer slows every event in proportion to its
  count (issue #217).** The clamp scanned every molecule of the species' type
  after each event. It now keeps a list of the copies. With `$S(r) 100000`, a
  run of 10,000 events took 8 to 11 s and now takes 0.15 to 0.23 s, close to
  the same model without the `$`, whether no rule touches S, S is context, or
  S binds and unbinds. Where the clamp deletes a copy (one S released from a
  complex, say) it can draw another of the identical copies than before, so a
  seed can give another trajectory of the same process. At one seed, the
  output of all 332 test models is unchanged.

- **Short calls no longer cost a thousand integration steps where the rates
  that read `time()` move along a line (issue #222).** `k*time()` and
  `k*time()*Obs(x)` are such rates. A `simulate` of 0.01 went from 237 to
  2.4 microseconds for the one, and one of 0.1 from 26 ms to 38 microseconds
  for the other, at 100 molecules. Other rates keep the limit on the step, for
  the pulses it finds, unless `set_max_clock_step` sets another.

- **Species output no longer slows down with the symmetry of a complex (issue
  #219).** The search for a complex's canonical label tried every order of a
  molecule's equal arms, k! of them for k arms. It now passes over the orders
  that a symmetry of the complex makes equal. Writing 100 copies of a molecule
  with 8 equal ligands went from 15 s to 0.08 s. The labels are the same.

## [3.15.1] — 2026-12-27

### Fixed

- **A negative number raised to a power is now read correctly in the
  functions and energy patterns of XML from BNG2 2.9.3 (issue #261).** BNG2
  2.9.3 leaves out the brackets and writes `(-2)^k` as `-2^k`, which
  RuleMonkey's evaluator reads as `-(2^k)`. A function `10+(-2)^k` was 6 at
  `k` = 2, for 14, and so was any rate that used it, with no error or
  warning. An energy of `4+(-1.5)^k` was 1.75 for 6.25, which put 927 of
  1000 molecules in a complex for 494. Both are now read as BNG2 means them,
  as `set_param` has read the expression of a derived parameter since 3.15.0.
  Rate constants and seed amounts were right, because BNG2 writes their
  numbers. XML from BNG2 2.9.5 and later keeps the brackets and is not
  affected. BNG2 2.9.3's own simulators make the same mistake, so a
  comparison with them did not show it.

- **`set_param` now refuses an override that reaches a parameter BNG2.pl and
  RuleMonkey read differently (issue #258).** Such a parameter kept its
  loaded value, with no error or warning. BNG2 2.9.6 counts a zero written
  `0.0` as true, so with `x 0.0`, `c 5` and `p if(x,c,7)` it writes `p` as 5,
  where RuleMonkey's evaluator gives 7. After `set_param("c", 4)` `p` was
  still 5, for BNG2's 4. BNG2 2.9.5 and earlier do the same with
  `(a>1)&&c`, which they give the value of `c`. The rounding of the numbers
  in the XML can do it too: `third*3 == 1` holds for 1/3 and not for
  0.33333333. `set_param`, `set_params`, `parameter_scan` and `bifurcate` now
  throw if an override reaches a parameter whose expression did not give its
  own `value=` at load. The error names the parameter and both numbers, and
  the overrides stay as they were. Setting that parameter in the same
  `set_params` call says what it is. No model in the test suite is refused
  an override it took before, and every override still taken gives the same
  parameters, bit for bit. A difference that does not show at the loaded
  values is not found (`docs/model_semantics.md`, "Parameter overrides").

- **A change to a paused session that makes a rate negative now ends the
  session (issue #256).** `add_molecules`, `add_species`, `remove_species`
  and `set_species_count` change the molecules and then work out the rates.
  A rate that came out negative, NaN or infinite was refused, but the
  molecules stayed changed, some rules kept their old rates, and the session
  stayed open. A caller who caught the error and made another change that
  mended the rate ran on with no warning. With 1000 `A(s~0)` added to 1000,
  `A(s~0)` decaying at 1 was 1362 at t = 1 for 736; with 1000 taken from
  2000 it was 187 for 368. Repeating the refused call made the change
  twice. The session now ends at the refusal, as it does in `simulate` and
  `step_to`: `has_session()` is false, and `initialize()` starts a new one.
  To make two changes of which one alone gives such a rate, make the other
  first. A call refused for its arguments still changes nothing.
  `rm_driver` does not make these calls and was not affected.

- **A table function whose expression cannot be read is now refused (issue
  #263).** RuleMonkey dropped the whole expression and used the bare table
  value, with no error or warning. Two `tfun()` calls in one function did
  this, and so did an operator that only BNG2 has (`**`, `!`, `~`, `~=`)
  beside a `tfun()`: with a table value of 0.1, `100*(tfun(…)+tfun(…))` was
  0.1, for 20. Such an expression now stops the run with the error it gives
  in any other function. A function with two `tfun()` calls is refused at
  load, by name, because BNG2 writes only the first one's table into the XML.
  Give each `tfun()` a function of its own and combine those. A function
  with one `tfun()` call and an expression that RuleMonkey can read gives the
  same results as before.

## [3.15.0] — 2026-12-26

### Added

- **`agent_pool_test` checks the molecule pool against a brute-force model
  (issue #127).** `AgentPool`, which holds the molecules, bonds and complex
  membership of a run, could be tested only through whole simulations. It
  moves, unchanged, from `engine.cpp` to the internal header
  `cpp/rulemonkey/agent_pool.hpp`. The test makes 20,000 random edits to a
  pool and after each one checks its complexes, cycle counts, type lists,
  change lists and a save/load round trip against a fresh walk of the bond
  graph. It is the gate for #132, which rewrites how complexes merge and
  split. No change in what RuleMonkey computes.

- **Debug and ASan builds check every rule's stored counts against a fresh
  recount (issue #129).** The event loop updates only the counts it decides
  an event could have changed, so a missed update shows up as a slightly
  wrong propensity and no crash. These builds now work out every rule's
  counts, totals and propensity again from the molecules at the end of each
  run, and stop with the rule, the molecule and both values if any differ.
  `RM_RECOUNT_AUDIT_EVERY=N` in the environment does it after every Nth
  event too. `harness/refactor_equivalence.py --mode audit` runs it over all
  five model suites. Release builds do not contain it.

- **Those audits now cover the observables too (issue #172).** Debug and
  ASan builds check every observable count kept between events against a
  fresh one wherever they check the rules, and every tracked observable
  against a full count at each sample.

### Changed

- **Rules whose reactants are molecules joined by bonds look only where
  the event matters to them too (issue #135).** Such a rule was recounted
  at every molecule near every event. It is now recounted only where the
  event changed a component it names, or where the bonds lead from such a
  change to the molecule it is counted at. `machine`, `fceri_ji`,
  `ensemble` and `tcr` take 35 to 45% less time, `lat` and `egfr_net` 15 to
  20%. NFsim's v21 model scaled to 400 codons, with a rule per codon, is 43
  times faster. Small models change by a few percent at most. Rules with a
  local rate, three or more reactants, or reactant molecules not joined by
  bonds are visited as before. Output is byte-identical.

- **After an event, observables look only at the molecules it changed for
  them (issue #172).** Every observable used to be recounted at every
  molecule near the event. Where each of an observable's patterns is a
  single molecule, an index from each component to the observables that
  read it now gives the counts to refresh. On `tcr` the time spent on
  observables falls by a factor of 5 and the run takes 16% less time. Most
  other models gain a few percent or nothing. Observables with a
  multi-molecule pattern are recounted as before. Output is byte-identical.

- **After an event, rules look only at the molecules it changed for them
  (issue #134).** Every rule over a touched molecule type used to visit
  every molecule near the event, mostly to find its count still valid. For
  rules whose reactants are single molecules, an index from each component
  to the rules that read it now gives the rows to refresh directly. `tcr`
  goes from 130 (rule, molecule) visits per event to 64 and takes 26% less
  time, `ensemble` 25%, `machine` 23% and `e9` 10%. Models with few rules
  are unchanged. Rules with a multi-molecule reactant or a local rate are
  visited as before. The two counts a rule keeps for each molecule take 8
  bytes instead of 12, since the flag that marked them valid is gone.
  Output is byte-identical.

- **Matching a pattern against one molecule is faster (issue #130).** The
  matcher compared component names as strings and allocated several
  buffers on every call, and it runs several times per event. Which
  components of a molecule a pattern component can go to depends only on
  the molecule type, so that is now worked out once, at load, and a match
  tests the bits of a 64-bit mask. All 17 models of
  `harness/perf_baseline.py` take less time per event: 60% less on `AN`,
  46% on `fceri_ji`, 29% on `e1`, 16% on `machine`, and 4% on `tlbr`,
  which spends its time breaking bonds. Molecule types and patterns of
  more than 64 components keep the old matcher. Output is byte-identical.

- **The recount of one molecule's row in a rule's tables is now one
  function (issue #128).** It was written inline in the event loop's
  `incremental_update`. It is now `refresh_mol_row`, which brings a stored
  row and its totals up to date, and `compute_mol_row`, which works out what
  the row should be and changes no stored count. The recount audit (#129)
  and the site index (#134, #135) need to call them. No change in what
  RuleMonkey computes.

- **The error for a pattern molecule of an undeclared type now says where
  it is.** The loader refused such a pattern with only `Unknown molecule
  type 'Zed'`, so a model with many rules and observables had to be searched
  by hand. The message now names the observable, rule or energy pattern and
  the molecule, as the seed-species message added for issue #205 does:
  `XML: observable 'O1' (AB): molecule 'O1_P1_M1' is of type 'Zed', which
  the model does not declare`. `docs/troubleshooting.md` has a new entry for
  both messages.

### Fixed

- **A standalone build refuses ExprTk's own statements instead of running
  them.** ExprTk, which evaluates rate laws, functions and parameters, has a
  language of its own that BNGL does not share. A function written `k := 5`
  set the model's parameter `k` to 5 at every evaluation, `k += 1` made its
  own rate climb without end, and `1 if(k > 0, 2, 3)` read the `if()` alone.
  Assignments, `;`, `~` blocks, `[*]` switches, `var`, `null`, the statement
  form of `if`, shifts, `$f00()` functions and two expressions with no
  operator between them now stop the load, or `evaluate_expression`, with an
  error that names the form. BNG2.pl refuses all of these but one: it accepts
  `~(x)`, logical NOT, and writes it into the XML. In a function RuleMonkey
  read it as `x`, so `if(~(k==1),2,3)` gave 2 at k = 1 where the answer is 3.
  It is now refused there, as BNG2's own simulators and NFsim refuse it. In a
  derived parameter it is read as logical NOT (next entry). The fix comes with
  the vendored BNGsim expression layer, which moves from lanl/bngsim
  `3ba0551` to `006ce23` (lanl/bngsim#2449); ExprTk itself does not change.
  BNGsim already refused these forms under `method="rm"`. No model in the
  repository uses any of them, and every model gives byte-identical output.

- **`set_param` now reaches a derived parameter written with `**`, `!`, `~`
  or `~=`.** BNG2.pl accepts those operators and writes them unchanged into
  the XML, and RuleMonkey's evaluator refuses or misreads them. The failure
  was dropped, so the parameter kept the value it was loaded with, and so did
  every rate and seed amount that depends on it, with no error or warning.
  With `sq = k**2` and `chain = 10*sq`, `set_param("k", 3)` left `chain` at
  10 for BNG2's 90. The same went for `set_params`, `parameter_scan` and
  `bifurcate`. The operators are now read with BNG2's meaning and precedence,
  and 3,200 comparisons on random expressions agree with BNG2.pl 2.9.6. A
  negative number raised to a power in XML from BNG2 2.9.3, which writes
  `(-2)^k` as `-2^k`, was read as `-(2^k)` after an override and is now right
  too.

- **An override that reaches a parameter RuleMonkey cannot evaluate is now
  refused.** This is what is left once those operators are read: an
  expression that does not compile, a number written `1D3`, or an `mratio`
  call at arguments it cannot work out. These also kept the loaded value
  without a word. The error names the parameter and its expression, and the
  overrides stay as they were. A model that is never overridden loads and
  runs as before.

- **A local-rate rule no longer stalls once a much faster molecule has fired
  (issue #226).** RuleMonkey keeps such a rule's propensity as a running sum
  with one term per molecule. A term some 1e16 times larger than the others
  rounded them away, and when it left the sum stayed at 0 or at a rounding
  leftover, so the rule never fired again or fired at a wrong rate, with no
  warning. On the issue's model A1 stayed at 1 for an expected 64.2. The sum
  is now added up afresh whenever rounding could have moved it by more than
  1e-10 of itself. The same goes for the second reactant's sum in a
  `f(x)*g(y)` rate law and for rules priced per complex, which were wrong
  too. Every model of the test suites with such a rule gives byte-identical
  output.

- **A run of 1e-15 time units or less no longer reads the seed state at every
  sample (issue #225).** A sample is taken once the clock is within a
  tolerance of it, and the tolerance was never less than 1e-15, so in a run
  that short every sample was taken before the first event. It is now 1e-12
  of the call's span at any scale. Longer runs are unchanged from a span of
  1e-3 up; between 1e-15 and 1e-3 the tolerance shrinks from 1e-15 to 1e-12
  of the span.

- **A rule's sampler no longer loses a molecule when it grows in an event
  that also deletes one (issue #244).** A rule over more than 300 molecules
  draws them with a tree of counts. When an event both deleted a molecule and
  added one past the end of the tree, the rebuilt tree could hold one count
  too few, and the next molecule in the deleted one's slot was never drawn.
  The rule's total rate was right throughout. Rules of three or more
  reactants had the same fault.

- **A session that goes on after a molecule-limit stop no longer uses rule
  counts from before the stop (issue #243).** The run stopped before the
  event that passed the limit had been counted in the rules, so the next
  `step_to` or `simulate` went on at the old rates, with no warning. With a
  limit every event breaks, `X() -> Z() + Z()` left 5.8 of 200 X at t = 1
  for 73.6. The rules are now brought up to date before the stop. Runs that
  end at the limit, or never reach it, are unchanged. The recount audit
  (#129) now covers limit-stopped calls too.

- **A rule whose context reactant is bonded through a molecule with a choice
  of sites no longer misses its match (issue #236).**
  `A(b!1).B(a!1,c!2).C(b!2,s~1)` matches an A-B complex whose B holds a
  C(s~0) on its first `c` and a C(s~1) on its second. When the rule changes
  nothing in that pattern, RuleMonkey tried only the first `c`, counted no
  match, and the rule never fired, with no warning. Whether it fired
  depended on the order the sites were filled: on the issue's model it made
  0 P for BNG2's 200, and 200 with the two C written the other way round.
  Such patterns are now searched over every site, in rules with one, two or
  three or more reactants. Observables, and reactants the rule changes, were
  right already. New `bng_oracle` model `context_site_choice` scores eleven
  channels against BNG2. Only rules with such a pattern draw differently;
  every other model's output is byte-identical.

- **An observable whose pattern joins molecules by `.` no longer keeps an old
  count (issue #237).** `E(s~1).E(s~0)` means an E(s~1) and an E(s~0)
  anywhere in one complex. After an event, RuleMonkey recounted observables
  only within a fixed number of bonds of it, so an E(s~0) that bound, left,
  changed state or was deleted further away left the count unchanged for the
  rest of the run, with no warning. On the issue's model the count read 0 for
  BNG2's 21.6. Global and local rates that read such an observable used the
  old count too. Such an observable is now recounted over whole complexes:
  after any event that can change it where a rate reads it, and once per
  sample otherwise. All others are updated as before. New `bng_oracle` model
  `observable_dot_joined` scores fifteen observables against BNG2, and
  `observable_dot_test` checks each kept count against a full recount.

- **`rm_driver` and `rm_scan` refuse a numeric argument with trailing text
  instead of truncating it (issue #220).** Both read numbers with
  `std::stoi` / `std::stod` / `std::stoull`, which take the longest numeric
  prefix and drop the rest, and exited 0. `--reps 1e3` ran one replicate and
  `--sd-out` wrote a standard deviation of 0 for a stochastic model (1000
  replicates of the issue's birth-death model give SD 10.2); `n_steps 4x`
  ran 4 steps; `rm_scan --n-points 3x --n-steps 1e2` ran 3 points of 1 step;
  a seed of `1.5` was 1, and `rm_scan --seed -1` wrapped to
  18446744073709551615. Every numeric argument of both drivers must now be
  the whole number. An integer argument takes plain digits or a whole number
  in decimal notation, checked on the digits rather than a rounded double, so
  `--reps 1e3` is 1000 and `1.0000000000000001` is refused. A real argument
  must be a finite decimal number. Trailing text, a fraction for an integer,
  a negative seed, hexadecimal, `inf`, `nan`, surrounding whitespace and
  values out of range stop the run with a message naming the argument and
  the value: `rm_driver: n_steps requires an integer, got '4x' (trailing
  text 'x')`. `rm_scan --reset-conc` takes only 0 or 1, as its usage says;
  any other integer used to count as 1. Spaces around an `rm_scan --values`
  entry are still allowed (`--values "1e-3, 2e-3"`), and `rm_driver ... -1`
  is refused as a negative seed rather than an unknown flag. New test
  `cli_strict_numeric_args` runs both drivers on 43 bad command lines and 9
  pairs of good ones; on `main`, 31 of the bad ones run with exit 0 and 2 of
  the good spellings (`--reps 2e1`, `n_steps 1e1`) print a different table
  from the plain-integer one.

- **A Species observable whose quantity relation a count of zero satisfies
  counts the complexes it does not match (issue #218).** BNG2 applies the
  relation of `Species NoR R()<1` (or `R()<=1`, `R()<2`, `R()==0`,
  `R()>=0`) to every species, so a species with no R counts. RuleMonkey
  counted only complexes the pattern matched, with no warning: on 100 L and
  100 R binding, `NoR R()<1` read 0 for BNG2's 100 at t = 0, and
  `AtMost1R R()<=1` 100 for 200; on the issue's static pool `R()<2` read
  50 for 55. A rate law reading such an observable ran slow, or never
  fired. The sample-time walk, the incremental tracker and a local function
  read through a complex tag now apply the relation to a count of zero, and
  the first two add the complexes they never visit (those with no molecule
  of the pattern's type) from the pool's complex count; the tracker's value
  at session build, which sets the first propensities, includes them too. A
  local function read through a molecule tag counts 0 at a molecule of
  another type, as BNG2 does. A relation other than the five BNG2 writes to
  XML is refused at load rather than counting nothing;
  `docs/troubleshooting.md` has an entry for the message. Models without such observables run
  byte-identical. New test `species_zero_count_test` and BNG2-oracle models
  `species_zero_count` and `species_zero_bind`; all fail on `main`.

- **A Molecules observable ignores a quantity relation, as BNG2 does (issue
  #218).** BNG2 writes the relation of `Molecules M {MatchOnce}R()<2` into
  the XML but its Observable::match never reads it on a Molecules pattern,
  so M counts every species with an R. RuleMonkey applied it to a
  `{MatchOnce}` Molecules pattern, which it counts per complex as it does a
  Species one: on the issue's static pool M read 50 for BNG2's 60. The
  loader now drops the relation on a Molecules observable. No XML in the
  test corpora had one before this change. Pinned by `MoR` in
  `species_zero_count_test` and the `species_zero_count` oracle model.

- **A rule whose context reactant is joined by `.` fires, at BNG2's rate
  (issue #216).** A reactant pattern the rule does not transform, whose
  molecules its own bonds do not all join, means those molecules anywhere in
  one complex: `E(s~1).E(s~0) + S(x~p) -> E(s~1).E(s~0) + S(x~u)`. RuleMonkey
  counted it one reaction per matching complex, as BNG2 does, but drew it by
  walking the pattern's bonds out of the seed molecule, which never reaches a
  molecule no bond leads to. Every draw was a null event and the rule never
  fired: S(x~p) stayed at 500 for BNG2's 370.4 at t = 10, with 154 null events
  and no firing in a run. The same held with the context in the second
  reactant slot, for `E(s~1).E()`, and for a pattern mixing bonded and
  unbonded molecules (`A(b!1).B(a!1).C()`). A unimolecular rule placed the
  `.`-joined molecules only after committing to one bond, so
  `A(b!1).B(a!1).B(x~p) -> A(b!1).B(a!1).B(x~p) + P()` on an A bonded to a
  B(x~u) and a B(x~p) dead-ended on half its draws (88.7 P for BNG2's 120 at
  t = 20). Both samplers now draw such a pattern over its complete embeddings
  at the seed, which place the `.`-joined molecules anywhere in the complex;
  where every embedding fires the same reaction they stop at the first. The
  count had gaps of its own, hidden while the draw failed. It read zero when
  the other reactant held a bond (`E(s~1).E(s~0) + T(y!1).U(y!1)`), checking
  that bond against a slot it had not placed. It followed the first of two
  symmetric sites and missed a match through the second:
  `A(b!1).B(a!1,c!2).C(b!2,s~1).D()` on a B(c,c) whose first c holds a C(s~0)
  never fired. It went stale when a state flipped more bonds from the seed
  than the deepest rule pattern reaches, when the flipped molecule's type
  seeds no rule, and in the second slot whenever a bond changed, because only
  the first slot's patterns asked for whole-complex recounts: 55 for BNG2's 78
  on E-scaffold-scaffold-E whose Es flip, 0 for 76 where the flipping molecule
  is no rule's seed type, and a complex that lost its E(s~0) kept drawing null
  events. Such a slot is now counted by the walk the draw uses. A bond change
  in the complex of any pattern its own bonds leave in pieces, in either slot,
  recounts the whole complex, and so does a state change on a component a
  piece the seed's bonds do not reach tests the state of. An event recorded
  the components it wrote in 64 bits and dropped a write past the 64th, so a
  flip there asked for no recount; such a write now marks the molecule changed
  whole. The same staleness hit such a pattern with a reaction center:
  `K(Y~U).K(Y~U) -> K(Y~U).K(Y~P)` with `K(Y~P) -> K(Y~U)`, on 40 K-X-X-K,
  held 20.7 K(Y~P) at t = 20 for BNG2's 26.7, and is now right too. Under
  `-no-bscb`, with both reactants in one complex, the draw takes an embedding
  of the `.`-joined slot at its seed that avoids the other reactant, where a
  random pick rejected on overlap fired the pair at half its rate on a trimer
  holding one of each; a pair whose only such embedding is seeded at another
  molecule of the complex is still a null event. A rule with no pattern its
  own bonds leave in pieces runs as before, draw for draw. The bng_oracle
  model `context_dot_joined` now scores twenty-one channels against BNG2's
  network and new model `context_dot_joined_b` three in the second slot;
  `dot_context_test` requires that both make no null event, and checks the
  `-no-bscb` pair against its closed form. All fail on `main`.

- **Local rates are right after `add_molecules`, `add_species`,
  `remove_species` and `set_species_count` (issues #238, #239).** These
  calls change the molecules of a paused session and then have to bring
  every rule's rates up to date. For a rule with a local-function rate they
  could leave old rates in place, with no warning, in three ways. `rm_driver`
  does not make these calls and was not affected.
  - A molecule added in the slot of a deleted one was priced from the deleted
    molecule's observable counts. With 500 `A(s~0)` added to a model that
    deletes `A` and flips it at `k1*Aloc(x)`, `A(s~1)` 0.05 later was 26.7
    for 46.0.
  - `add_molecules` skipped a rule whose local rate also reads a global
    observable. With `V` raised from 0 to 400, a rule at `kf*Vol*Uphos(x)`
    never fired, for 220.3 of 400.
  - Such a rule also kept its old rates when the next event brought the
    observable back to its value before the call. After one `V` was added
    with `add_species` and then deleted, every `U` went on to flip with no
    `V` in the system; after `remove_species` took the only `V` and a rule
    made another, the rest never flipped.

  If the added molecules make the local rate of a rule that reads a global
  observable negative or not finite, `add_molecules` now throws, as
  `add_species` already did, instead of the next event.

- **Rules no longer count a deleted molecule whose slot went to a molecule
  of another type in the same event (issue #241).** The event's update chose
  which rules to visit by the type of the molecule now in each slot, so the
  rules over the deleted type kept counting it, and fired too often on the
  molecules that were left. Three things lead there. A rule deletes a
  molecule and the Fixed-species clamp then adds one: with `$Y(s~0)` held at
  10, `X() + Y(s~0) -> Y(s~1)` with `DeleteMolecules` beside `X() -> Z()`,
  from 200 X, made 99.5 Z for the closed form's 66.7. The clamp deletes
  copies of one held species and adds copies of another, as after
  `remove_species` and `add_species` calls on the two: 48.0 for 39.6 in
  `slot_reuse_test`. Or a rule's XML lists its `Delete` before its `Add`,
  which BNG2 never writes. New `slot_reuse_test` checks all three against
  closed forms, and all three fail on `main`.

- **A binding rule between two reactant patterns of one molecule type, on
  one site name, runs at the rate BNG2 gives it (issue #215).** RuleMonkey
  priced such a rule from per-molecule classes of binding sites (matching
  reactant 1 only, reactant 2 only, or both) and counted the pairs of
  "both" sites once, as for the symmetric `A(a) + A(a)`, whatever the
  rule's symmetry factor. Where BNG2 writes 1, either molecule of such a
  pair can be reactant 1, which is two reactions, so these rules ran at up
  to half rate: `A(a,b~P) + A(a)` on 1000 `A(b~P)` gave Afree(1) = 498 for
  BNG2's 333.3, and 600 for 553 on 500 `b~P` plus 500 `b~U`. The same for
  isomorphic patterns that the product tells apart (`A(a,b~P) + A(a,b~P)
  -> A(a!1,b~U).A(a!1,b~P)`), two-molecule patterns, two bonds,
  `exclude_reactants` and a global-function rate law. The classes also
  disagreed with the matches the sampler draws from. Two matches per
  binding site (`A(a,b~P) + A(a)` on `A(a,b~P,b~P)`, where either b can
  turn U) ran at a quarter of the rate, 501 for 200. Isomorphic patterns
  written in two molecule orders (`A(a,c!1).B(x!1,y~P) +
  B(x!1,y~P).A(a,c!1)`, factor 0.5) ran at twice it, 335 for 500, and so
  did a bond made inside one reactant pattern (`A(a,b~P).A(a,b~P) + C()`,
  factor 0.5), 80 for 221. A molecule whose repeated binding site matches
  each pattern on a different site (`R(r~X,r~Y) + R(r~X,r~Y)` binding
  `r~X` to `r~Y`) was paired with itself, N/(N-1) fast. A symmetric rule
  with two matches per binding site (`A(a,b~P) + A(a,b~P) ->
  A(a!1,b~U).A(a!1,b~U)` on `A(a,b~P,b~P)`) ran at a quarter of its rate,
  499 for 200. The
  propensity is now the pairs the sampler draws, every ordered pair of
  matches seeded on two different molecules (`a*b - sum count_a*count_b`),
  times the symmetry factor. A symmetric rule whose molecules have one
  match per binding site, as `A(a) + A(a)`, is unchanged, to the bit. A
  rule whose bond is made inside one reactant pattern now takes the general
  bimolecular path, which pays null events for same-complex pairs: where
  its other reactant is pure context of the same type, that reactant is
  counted per complex, not per molecule, and taking off self-pairs would
  mix the two. `V(a).V(a) + V(b~P)` on two linked V pairs read 3.71 bound
  at t = 1 for 2.53. New `bng_oracle` model `same_site_binding` (BNG2's
  ODE; 24 cases, nine of them controls) and ten new arms of
  `homodimer_rate_test` against the chemical master equation or a closed
  form; both fail on `main`.

- **A rule that makes a molecule whose type declares a component more than
  once gives each such component the state and bond the product lists for it
  (issue #223).** The loader resolved every product component to the first
  type component of its name, and an `<Add>` made its molecule from that, so
  every state and every bond to the new molecule went to the first of the
  repeated components and the others kept their default state and stayed free.
  `0 -> A(x~1,x~1)` at rate 10 made `A(x~0,x~1)`: `Molecules A(x~1,x~1)` read
  0 at t = 1 where BNG2 reads 20. `B(a) -> B(a!1).C(y~1!1,y~0)` made
  `B(a!1).C(y~0,y~0!1)`, where BNG2 makes `B(a!1).C(y~0,y~1!1)`, and
  `include_products` and `exclude_products` judged that wrong molecule. A
  product bonding both sites of `P(x,x)` put both bonds on the first and ended
  the run with an error about a component with two bonds, and one bonding the
  two sites of a new `E(x,x)` to each other bonded the first `x` to itself,
  which `--species` listed as `E(x,x)`. The k-th component of a name the
  product lists is now the type's k-th of that name, as in a seed species, and
  a product that lists a component more times than its type declares it is
  refused at load; BNG2 writes no such product. Matching, and operations on
  molecules a rule matches, were not affected. `add_repeated_components_test`
  checks every complex of a run against BNG2's network on twelve such rules;
  on main it ends with the two-bond error.

- **The feature_coverage CI gate fails when `rm_driver` crashes (issue
  #221).** The runner dropped an RM rep that died on a signal, exited
  nonzero or timed out, and scored the model on the reps left; a model with
  none left was `ERROR`, counted as "other", and neither the exit status nor
  the CI step looked at that. A driver that segfaulted on every seed of a
  model gave `TOTAL: 0 PASS / 0 FAIL / 1 other`, exit 0; one that segfaulted
  on the odd seeds gave PASS from the 5 even ones. Any failed rep now fails
  its model, with the seed, the signal or exit status and the tail of stderr
  in the console and the report. A model the run could not test (no XML,
  `NO_REF`) makes it exit 1 too; a missing `rm_driver`, a model name not
  in the suite (it was dropped without a word), an empty tier or `--reps`
  below 1 exits 2. The CI step had piped the runner into `tee` under a
  shell without `pipefail`, so it never saw the exit status; it now fails
  on it as well as on the FAIL count. `benchmark_full.py` (and
  `basicmodels.py` through it) and `benchmark_validate.py` had filed a
  crashed rep as a TIMEOUT and exited 0; a crash is now a FAIL and those
  runs exit 1 on any FAIL. Both exit 2 before they start on `--reps` below
  1 or a model name not in `sim_params.tsv` (both had filed them as a
  TIMEOUT and a SKIP, exit 0), and `benchmark_full.py` also on a
  missing `rm_driver` or a run that selects no model; `basicmodels.py
  --batch` runs the ids in its range that the corpus has. All three
  runners, and `tests/bng_oracle/check.py`, scored only what a run printed:
  the rows it had, matched to the reference's by time (by position in
  `check.py`), the columns whose names matched the reference's, and values
  that compare against a threshold. A driver that printed the header alone
  passed; one asked for `t_end` 0 passed all 90 feature_coverage models;
  rows 0.001 off the time grid at double the values passed feature_coverage
  and `benchmark_validate.py`; output with every observable renamed passed
  feature_coverage at tz 0 (unless the model declares an invariant) and was
  a SKIP in `benchmark_full.py`; a NaN passed `benchmark_validate.py`,
  `check.py` and `refactor_equivalence.py --mode stat`. A rep that exits 0
  with anything but the `n_steps + 1` rows at `i * t_end / n_steps` (to
  1e-12 of `max(1, t_end)`; `check.py`: that many rows, the last at
  `t_end`), with a row short of a value, or with a value that is not
  finite, is now a failed rep; output with no column for an observable of
  the reference fails its model; and a value that is not finite in either
  driver's output fails the model in `refactor_equivalence.py --mode stat`.
  Stderr that is not UTF-8 is decoded with replacement; it used to make a
  rep fail with no reason given, or end a `benchmark_validate.py` run with
  `UnicodeDecodeError`. `tests/harness/test_rep_failures.py` (ctest
  `rep_failures_test`) runs each harness with stand-in drivers that die on
  a signal, exit 1 or 134, hang, print no rows or a cut-short trajectory,
  or replay a reference with its observables renamed, its rows off the time
  grid, a NaN, a short row or a word in it.

- **A corrupt or truncated state file is refused at load with the file and
  the fault named (issue #224).** `load_state` read the pool with unchecked
  `>>` and used every count and id as an index. On the issue's model, four
  loads of a file cut after its third line gave a bare `ERROR: vector` once
  and hung until killed three times; a molecule naming component 5 of an
  empty component table crashed with a segfault. The
  loader now reads the whole file into a scratch pool first. Every token must
  be a number of the right kind, and every count, id, state, bond partner and
  complex member must lie in range. The pool it describes must be
  consistent: bonds mutual and within one complex, each component on one
  molecule, complexes connected, free lists matching. A file that fails any
  of this is not loaded, and the run stops with, e.g.,
  `State file 'run.st': the file ends before the component-owner count`;
  as before, the simulator then holds no session until the next
  `initialize` or a load that succeeds. A random-number generator state
  that draws only zeros (all its words zero), which would hang the run, is
  refused too. The file is now written and read in the classic locale, so
  a host's global C++ locale with digit grouping no longer writes a
  fingerprint like `5.a8e...`, and in binary mode, so Windows writes LF line
  ends like other platforms (CRLF files still load) and a Ctrl-Z byte no
  longer ends the file there.
  `docs/troubleshooting.md` has a new entry. New test
  `state_file_validation_test` saves a run, checks that it reloads and
  continues exactly as the run that saved it, then refuses the file cut at
  every line end and every seventh byte, and 60 corrupted variants, loads a
  CRLF copy, and round-trips a file under a grouping, decimal-comma global
  locale. On
  `main` the first cut file is refused without the file's name, and a later
  one ends the test with `ERROR: vector` or hangs it until its 300 s
  timeout.

- **A seed species with a component or a state its molecule type does not
  declare is refused at load (issue #209).** Seeding dropped a component it
  could not find on the molecule type, and a state the component does not
  declare, without a word. The molecule was then made with that component in
  its first declared state, so a seed `A(s~9)` for a type that declares
  `s~0~1` started as `A(s~0)`. BNG2.pl writes no such species, so only
  hand-edited XML reaches this; the check refuses none of the 306 XML files
  in the repository. The loader now refuses it as malformed XML, with a message naming
  the species, the molecule and the component or state: `XML: species 'S2'
  (A(b!1,s~0).B(a!1)): molecule 'S2_M1' gives component 's' the state '9',
  but molecule type 'A' declares only s~0~1`. A molecule that names a
  component more times than its type declares it is refused the same way.
  New test `undeclared_seed_component_test` edits a seed component of a
  model BNG2 wrote; it fails on `main`.

- **A seed species with a molecule of a type the model does not declare is
  refused at load (issue #205).** The loader kept the failed type lookup, -1,
  and the run then read molecule type -1 when it made the seed species: a
  segmentation fault, `std::bad_alloc` or `vector` error that varied from
  seed to seed (a heap-buffer-overflow under ASan). A program that embeds
  RuleMonkey crashed in its own process. BNG2.pl refuses such a species, so
  only hand-edited XML reaches this. The loader now refuses it as malformed
  XML, as it already refused an undeclared type in a pattern, with a message
  naming the species, the molecule and the type: `XML: species 'S1' (A(b)):
  molecule 'S1_M1' is of type 'Zed', which the model does not declare`. New
  test `undeclared_molecule_type_test` renames a seed molecule of a model
  BNG2 wrote; it fails on `main`.

- **A value fixed at load that reads `time()` is refused (issue #204).**
  RuleMonkey works out a parameter's value, a seed amount, an energy
  pattern's energy, and an elementary, Michaelis-Menten or Arrhenius rate
  constant once, when it loads the model, with no clock, so `time()` read 0
  there and the run kept that number without a word. A parameter
  `k = 1e-4*time()` loaded as 0, so its rule never fired, and a rate
  constant `1e-4*(1+time())` stayed at 1e-4 for the whole run. The
  `set_param` path read a parameter's `expr` the same way. BNG2.pl refuses
  `time()` in a parameter and written into a rate law, so only hand-edited
  XML reaches this. The loader now refuses such a value, naming the
  parameter, species, energy pattern or rule, and says to write a rate that
  changes with time as a function, which the run evaluates on its clock:
  `parameter 'k' (1e-4*time()) reads time(), but RuleMonkey fixes this
  value when it loads the model, as if time() were 0: …`. New test
  `load_time_clock_test` edits one value at a time in models BNG2 wrote; it
  fails on `main`.

## [3.14.3] — 2026-12-18

### Changed

- **CI and the harness scripts run BioNetGen 2.9.6 (issue #186).** The
  `feature_coverage` and `perf_diff` jobs download 2.9.6, and
  `benchmark_feature_coverage.py`, `benchmark_time_horizon.py` and
  `generate_basicmodels_refs.py` default to `~/Simulations/BioNetGen-2.9.6`.
  The committed `feature_coverage` XML stays 2.9.5's. 2.9.6 writes it
  differently for 58 of the 90 models: 57 gain `direction="-1"` on the
  reverse half of a reversible rule, and `edg_deep_param_chain` writes `a3`
  and `a4` as constant Parameters where 2.9.5 wrote Functions
  (RuleWorld/bionetgen#344). RuleMonkey's trajectories are byte-identical on
  the two (seed 1, all 90). The job's NFsim, which writes the two
  `feature_coverage` references that are not committed, moves from 2.0.1 to
  2.0.2 with the download. 2.9.6's network SSA draws from a portable
  generator (RuleWorld/bionetgen#367, #371), so the SSA reference scripts
  accept it; the existing SSA references stay 2.9.3's.

### Fixed

- **A called local function's arguments bind by position, as BioNetGen 2.9.6
  binds them (issue #186).** In a rate law of the tags `x` and `y`,
  `fx(x)*fx(y)` now reads `fx` at `x`, then at `y`. RuleMonkey 3.14.1 and
  3.14.2, like BioNetGen 2.9.5 and earlier, kept a binding a call on the way
  had made, so `fx(y)` read `x` and the rule ran at `fx(x)^2`
  (RuleWorld/bionetgen#376, fixed in BioNetGen 2.9.6). An argument a call
  does not pass (`fa()` for `fa(x)`) still reads what an enclosing scope
  binds, as in both BioNetGen releases. `local_two_tags`'s XML and
  references are regenerated with 2.9.6: P15 (`fx15(x)*fx15(y)/k`) runs at
  2k per pair where it ran at 4k, and P16 (the same through a function of
  both tags) at k where it ran at 2k. New columns pin a call that passes
  fewer arguments than the function declares (P19) and a unimolecular rate
  law that calls a function at one tag under the name of the other (U20),
  which 3.14.2 refused for reading two molecules of one reactant pattern.
  The change can refuse a rate law that 3.14.2 ran: `k1*g(x)*g(z)` with both
  tags on one reactant pattern, which 3.14.2 ran as `k1*g(x)^2`, is now
  refused as any rate law reading two molecules of one pattern is
  (`tests/cpp/local_two_tags_test.cpp` pins it). A rate law in which no
  called function is passed a different value for an argument name bound
  further out (a tag of the rate law, or an argument of the function that
  calls it) loads, runs or is refused as before, unless it reads an
  observable at an argument that names no tag (below).
- **A name passed that no enclosing scope binds is looked up where it is
  read, as BioNetGen does, and an observable read at an argument that names
  no tag is refused (issue #186).** BioNetGen sets such an argument to the
  name itself, as when a function passes on an argument its own caller did
  not pass, and looks the name up again where the argument is read:
  `F1()` with `F1(p,x) = F2(x,p)` reads F2's `x` as F2's own `p`.
  RuleMonkey 3.14.2 read some of these at the wrong molecule:
  `local_two_tags` P22, 6k per pair under BioNetGen 2.9.6, ran at 4k. P21
  pins the other shape. An observable applied to an argument passed a
  number, a parameter or an expression (`fx(1)`, `fx(k)`), which BioNetGen
  reads in the species of its network that the value indexes, or to one
  that nothing binds, for which BioNetGen stops generating the network, was
  read where the rest of the rate law reads, at a rate BioNetGen does not
  give the rule. The rule is now refused at load, with a message naming
  the observable and the function; `tests/cpp/local_two_tags_test.cpp`
  pins all three.
- **A parameter whose value cannot be resolved ran at 0, and a dependency
  cycle among parameters ran at stale values.** A `<Parameter value=>` that
  does not compile (an undefined symbol, a `distrib_*` random draw, a syntax
  error) was warned about ("could not be resolved … Using fallback value
  0") and the run went on with the parameter at 0. A cycle among the values
  was warned about ("did not converge … a dependency cycle is likely") only
  when the resolution passes did not settle (`a = b+1; b = a+1`); one that
  settled (`a = b; b = a`, or `a = 2*a`) loaded every parameter on it as 0
  with no warning. Both are now refused at load, naming the parameter, its
  value and the reason: `parameter 'kt' (1e-6*foo) cannot be evaluated:
  … Undefined symbol: 'foo'`, `parameter 'a' (b) depends on itself: a -> b
  -> a`. The loader now orders the parameters by what each value reads, so
  forward references and chains declared in any order load as before.
  BioNetGen 2.9.5 refuses all of these: BNG2.pl stops with "Parameter 'foo'
  is referenced but not defined", "Function dependency cycle: b -> a -> b"
  or "Parameter a is defined recursively", and NFsim 2.0.1 stops on any
  parameter value in the XML that is not a number ("I couldn't understand
  your parameter"). No XML under `tests/` hit either warning, and every
  model there runs byte-identically. The cascade `set_param` runs over the
  `expr` attributes still warns on a cycle there, which only hand-edited
  XML can have, since BNG2.pl refuses one.

## [3.14.2] — 2026-12-14

### Changed

- **A standalone build refuses an XML function that uses `for`, `while`,
  `repeat`, `switch` or `return` (issue #196).** The vendored BNGsim
  expression layer moves from lanl/bngsim `c420b55` to `a4f20e2`, which
  takes ExprTk from `66883f0` to `1e4a80b`, upstream's current master.
  `1e4a80b` fixes leaks on failed compiles and some vector bounds bugs, and
  adds a double free (lanl/bngsim#1489): compiling a loop whose body uses
  `break` or `continue` as an operand, such as `while (1 < 0) { -break }`,
  aborts the process. BNGsim now turns off ExprTk's loops, `switch` and
  `return` in every parser it builds (lanl/bngsim#2339), so no `break` or
  `continue` node is ever built. A standalone build compiled these forms
  before, and a rate function written with `for`, `while`, `repeat` or
  `switch` ran (one with `return` evaluated to NaN, which the rate check
  refuses). It now stops with ExprTk's error, for example `Invalid use of
  reserved symbol 'while'`, and `rm_driver` exits 1. BNGL has none of these
  keywords and BNG2.pl never writes them. Inside a BNGsim build RuleMonkey
  links BNGsim's own expression layer, so the change reaches it from there.

### Fixed

- **A `$` species is held at its count when its copies hold equivalent
  components' states in another order, or carry a bond between two of
  their own components (issue #191).** The clamp that holds a Fixed
  species decided which molecules were copies of it by comparing each
  component's state in the order the seed writes them, and by the
  molecule being alone in its complex. With equivalent components it
  missed copies holding the same states in another order:
  `$C(s~0,s~1) 100` beside `C(s~1,s~1) -> C(s~0,s~1)`, which makes
  `C(s~1,s~0)` half the time, rose to 116.8 by t = 10 (mean of seeds 1
  to 100), where BioNetGen's network holds it at 100. And it counted a
  molecule whose bond joins two of its own components: `$A(a,b) 100`
  beside `A(a,b) -> A(a!1,b!1)` at rate 0.1 and `A(a!1,b!1) -> A(a,b)`
  at 0.2 fell to 68.5 by t = 10 (seeds 1 to 100), where BNG2.pl's ODE
  holds it at 100. The clamp now takes a copy to carry no bond and to
  hold each set of equivalent components' states in some order, as
  BioNetGen identifies a species. A stated component a hand-written
  seed gives no state is held in its first state, the state seeding
  gives it, where the clamp took any state (BNG2.pl writes no such
  seed). New test `fixed_species_identity_test` holds five `$` species
  exactly at every sample, and checks the species three of them feed
  against closed forms and a linear ODE.

- **Equivalent components of a molecule type BNG2.pl infers share one
  state list.** From a model with no `molecule types` block, BNG2.pl
  lists the states each component is written with, so two components
  named `s` can get different lists: issue #191's model with its seed
  written `C(s~1,s~0)` gets `0 1` and `1`. RuleMonkey read a rule or
  observable pattern's state against the first component's list and a
  seed's against each component's own, so the seed's `s~1` was read as
  `s~0`, and `C(s~0,s~1)` read 0 from t = 0 where BioNetGen has 100,
  with or without the `$`. The loader now gives each component of such
  a set the union of the set's states. BNG2.pl refuses a declared type
  whose equivalent components list different states, so a declared type
  is unaffected. A state file an older build saved from a model whose
  lists changed is refused on its schema fingerprint, not misread.

- **A pattern component `s1` no longer also matches the molecule type's
  `s` (issue #193).** The loader resolves the component a pattern names,
  and strips trailing digits from the name only when the type has no
  component of the exact name: older XML numbered repeated components
  `r1`, `r2` for `r`. The rule and observable matcher then ran a name
  test of its own that stripped the digits whether or not the exact name
  existed, so with the type `C(s~0~1,s1~0~1)` a pattern naming `s1` also
  matched `s`. On issue #193's model, `Molecules C(s1~1)` read 150 at
  t = 0 where BioNetGen reads 50, and the rules on `s1` turned `s` over
  too: `C(s~1,s1~0)` read 35.4 at t = 10 (mean of seeds 1 to 200) against
  68.3 in BNG2.pl 2.9.5's ODE. The matcher now reads only the component
  the loader resolved, and the components that share its name. The eBNGL
  expansion's patterns, which the loader resolved by the exact name only,
  now resolve as XML patterns do, and the TotalRate refusal now counts the
  slots the matcher allows a pattern component. Apart from the new test's
  fixture, no XML in the repository declares a type with both `x` and
  `x<digits>` or names a component only through its stripped form; on
  the other 304, RuleMonkey's output at seed 1 is byte-identical to
  before. New test `component_name_digits_test` checks issue #193's model
  and a binding subsystem on `L(r,r,r1)` against closed forms and a
  birth-death chain's master equation.

- **A standalone build no longer misreads a number written directly after
  another number or after a function's name.** ExprTk refuses both, so
  `2 0.5` and `exp 0.5` stop with its error. But the expression layer first
  respells a literal ExprTk would read off by an ulp, and the respelling is
  bracketed, so `2 0.45723577511449437` ran as the product 0.914 and
  `exp 0.49999999999999997` as `exp(0.5)`, 1.649. Both are now refused, as
  the short forms are. The fix comes in with the re-pin above (lanl/bngsim
  `a4f20e2`, from its NFsim refresh, lanl/bngsim#519). No XML in the
  repository reaches it: on all 300, `rm_driver --print-functions` output
  is byte-identical to before.

- **`harness/perf_baseline.py --nfsim` no longer passes `-utl` to NFsim.**
  It took each model's `nfsim_flags` from `sim_params.tsv`, which lists
  `-utl 5` for the ring models. On `rm_tlbr_rings` that run of NFsim 2.0.1
  is wrong: bound-ligand counts 5 to 9 times the exact SSA reference. The
  baseline posted on #124 showed NFsim at 1,519 µs per event there;
  without `-utl` it is about 29,700 µs and agrees with the reference. On
  `bench_blbr_rings_posner1995`, the other baseline model with `-utl 5`,
  the flag changes nothing: 20 of 20 seeds give byte-identical output.

## [3.14.1] — 2026-12-09

### Added

- **An event trace, for measuring how many events could run concurrently
  (issue #177).** A dev-profiles build (`-DRULEMONKEY_ENABLE_DEV_PROFILES=ON`)
  run with `RM_EVENT_TRACE=<path>` writes, for each accepted event, the
  complexes its reactants sat in, the complexes its affected molecules
  sit in after it, and the molecules `fire_rule` marked affected, with rule
  totals every 100 events. It only reads the engine, so the run's output is
  byte-identical (checked on `e1`, `tcr`, `tlbr` and `AN`); no standard build
  compiles it. `harness/event_trace_width.py` turns a trace into
  critical-path widths and the rejection cost a null-event sampler would
  pay, `harness/event_trace_scale.py` scales a model's XML to a larger
  system at the same concentrations, and `harness/event_trace_v21.py`
  writes NFsim's v21 TASEP model at any number of codons. These are tools
  for judging GPU acceleration; nothing in the simulator changes.

- **`harness/perf_baseline.py` measures engine time per event on a fixed
  list of 17 models (issue #126).** It is the speed table every PR in
  #124 reports. Each model runs three times at seed 1 with
  `RM_PRINT_TIMING=1`, and the median engine time divided by the number
  of events is reported with each phase's share. `--ref-driver` adds a
  second driver and the ratio, `--nfsim` adds NFsim as a yardstick, and
  `--profile-driver` adds per-event visits, recounts, multi-molecule
  matches and changed counts from a dev-profiles build. Run parameters
  come from the suites' `sim_params.tsv` and are checked against the
  list. `docs/internals.md` gives the commands.

- **`harness/refactor_equivalence.py` checks a branch against RuleMonkey
  built at its merge-base with `main` (issue #125).** It is the oracle for
  the efficiency work in #124, which must not change what RuleMonkey
  computes. `--build-ref` builds the reference `rm_driver` into
  `build/reference-<sha>/`. `--mode exact` requires byte-identical `.gdat`
  output and sorted species files at seeds 1 and 2, through both the
  one-shot and the session path. `--mode stat`, for a change to the random
  stream, compares the two drivers' ensembles of each observable's time
  integral and fails at `|z| >= 5`. It runs five suites: the corpus,
  basicmodels, feature_coverage, bng_oracle, and `no_bscb`, the first and
  third again under `-no-bscb`, which no other suite runs.
  `docs/internals.md` gives the commands. `benchmark_feature_coverage.py`
  now builds a model's `rm_driver` flags in `rm_flags_for()`, which both
  harnesses call.

  Test infrastructure only: no engine, API or build-system behaviour
  changes for a consumer of the library.

### Fixed

- **A component with more than one bond (`A(b!1!2)`) loaded from XML and
  ran wrong (issue #171).** BNGL lets a component hold more than one bond,
  and BNG2.pl 2.9.5 writes it as two `<Bond>` elements that name the same
  site. RuleMonkey gives a component one bond, and the loader took the
  second `<Bond>` without a word, so it replaced the first: with the seed
  species `A(b!1!2).B(a!1).B(a!2)` at 3, the observable for that species
  read 0. NFsim 2.0.1 exits on such XML. The loader now refuses it as
  unsupported in a seed species or in any pattern, naming the element, the
  bond and the component: `XML: species 'S1' (A(b!1!2).B(a!1).B(a!2)):
  <Bond id="S1_B2" site1="S1_M1_C1"> bonds A(b), which an earlier <Bond> of
  the species already bonds: …`. One case shows in no pattern: a rule
  whose reactant does not write the component free, as
  `A(b!?) + C(a) -> A(b!1).C(a!1)`, which BNG2 runs by giving a bound `b` a
  second bond. RuleMonkey replaced the old bond on `A` while its old
  partner still named `A`. The run now stops at the first such firing with
  a message naming the rule and the component. Of 21,836 BNG XML files on
  the development machine (1.37 million bonds), none has a component with
  two bonds, and no AddBond lands on a component its reactant writes `!?`.

- **A rule that moved a bond by deleting the old partner made no bond
  (found with issue #171).** For
  `A(b!1).B(a!1) + C(a) -> A(b!2).C(a!2) DeleteMolecules`, BNG2 writes no
  DeleteBond: its AddBond comes while `A(b)` is still bound to `B`, and
  its Delete of `B` after. RuleMonkey overwrote the bond on `A`, and
  deleting `B` then broke the new one, so `A` ended free and `C` held a
  bond to nothing. On NFsim's basic model `v34` (an enzyme turns bound `A`
  and `B` into bound `P` and `Q`, `DeleteMolecules`), the observable
  `E1(a!1).P(e1!1)` was always 0, against 0.44 at t = 20 from BNG2.pl
  2.9.3's SSA. The AddBond now breaks a bond whose partner the rule
  deletes, as the Delete would. `v34` agrees with BNG2's SSA (2,000 BNG2
  and 4,000 RM runs; every |z| < 1.6 for `P` and `E1.P` at t = 5 to 20).
  New test `multi_bond_test`, on two models BNG2 wrote, covers both
  entries and fails on `main`. All 212 model XMLs in the test tree run
  byte-identical to `main` at seed 1.

- **A pattern or seed bond whose site its pattern does not hold was dropped,
  or indexed component -1 (issue #169).** BNG2 names each `<Bond>`'s two
  sites by the ids of two distinct components of the bond's own pattern or
  species. The loader dropped a pattern bond whose site it could not find,
  with a warning, so the pattern matched without it: on a model with 10
  `A.C.B` and 3 `A.B`, the observable `A(b!1).B(a!1)` counted 13, not 3, and
  the rule `A(b!1,s~0).B(a!1) -> A(b!1,s~1).B(a!1)` flipped all 13 A. It
  dropped such a seed bond with no warning at all, so the species was made
  without it. A site that named a molecule, not a component, resolved as
  component -1 (a heap-buffer-overflow under ASan, for a pattern), and a
  component bonded to itself was taken as written. NFsim 2.0.1 refuses the
  pattern forms, or crashes on a self-bond. BNG2 never writes any of these.
  The loader now refuses each as malformed XML, with a message naming the
  observable, rule, energy pattern or species, and the bond: `XML:
  observable 'O1' (AB): <Bond id="O1_P1_B1" site2="O1_P1_M2_C9"> names no
  component of its pattern`. New test `malformed_bonds_test` edits the bond
  of a model BNG2 wrote in each place BNG2 writes one; it fails on `main`.
  All 290 XMLs already in the test tree load and run byte-identical to
  `main` at seeds 1 and 2. None of the 147 XMLs BNG2.pl 2.9.5 writes for
  BioNetGen's `Models2` and a local model collection is refused for a
  bond.

- **A local rate law that read two tags ran at the wrong rate, silently, or
  never fired (issue #183).** BNG2 reads each tag of a rate law at the
  molecule or complex it sits on. RM kept one tag per rate law, the last
  Argument BNG2 listed for a `Function` (an order BNG2 takes from a Perl
  hash) and the first of each `FunctionProduct` factor, and read every
  tagged observable there; and it put a `FunctionProduct`'s factors on its
  two sides by reactant pattern, leaving a side empty when both factors read
  one reactant. On `A%x(b) + B%y(a)` at 1000 each, `fA(x)*fB(y)`,
  `fAB(x,y)` and `FunctionProduct("fA(x)","gA(x)")` ran at half BNG2's
  rate, `FunctionProduct("hAB(x,y)","fB(y)")` at a quarter or a half by the
  order BNG2 wrote `hAB`'s arguments in, `FunctionProduct("c(y)","fB(y)")`
  with a `c` that reads no tag at half, and a unimolecular
  `FunctionProduct` never fired. The loader now takes such a rate law apart
  into one factor for each place it reads, splitting at `*` and `/` and
  through the functions it calls, and runs it as a `FunctionProduct` of a
  factor on each reactant, or one local `Function` where it reads one
  place. It binds a called
  function's arguments as BNG2 does: by position, except one whose name a
  call on the way bound already, which keeps that binding, so in a rate law
  of the tags `x` and `y`, `fx(y)` for `fx(x)` reads `x` (which looks like a
  BNG2 bug, filed as RuleWorld/bionetgen#376). A unary minus written on
  an operand is taken off it, so `-fA(x)*(-fB(y))` runs as `fA(x)*fB(y)`;
  a factor negative by its value still stops the run, as any negative rate
  does, even where the other is negative too and BNG2 runs the positive
  product. A rate law that cannot be taken apart so (a sum or a built-in
  of both tags, or two tags on one reactant pattern) is refused, with a
  message naming the rule and both tags by the rule's names for them;
  `--ignore-unsupported` runs it as before. A rate law reading one place
  loads as it did. An observable a rate law reads both at a tag and bare
  (#38) is warned only where RM still reads the two in one function: where
  the bare one is a part of its own, RM now reads it system-wide, as BNG2
  does. New oracle models `local_two_tags` and `local_two_tags_bare` pin
  eighteen shapes against BNG2's ODE, and `local_two_tags_test` the
  refusals, the warnings, the message for a factor that goes negative at
  run time, and, against closed forms, the `FunctionProduct`s with a factor
  that reads no tag, which no BNG2 tool simulates; all fail on `main`.

## [3.14.0] — 2026-12-09

### Added

- **`set_params` takes several parameter overrides as one change (issue
  #159).** Since #146, `set_param` refuses an override that makes any
  parameter NaN, and it checks after every call. A host that moved several
  parameters to a new point one `set_param` at a time was refused when the
  way there passed through a NaN, though the point was valid: with
  `d = sqrt(b - a)` at a = 1, b = 2, `set_param("a", 5)` is refused while b
  is still 2, on the way to a = 5, b = 10, where d = sqrt(5). For some points
  no order works: with `d = sqrt(a*b)`, a move from (1, 1) to (-1, -1)
  passes a NaN whichever goes first. `set_params` checks each name and value
  as `set_param` does, then checks the derived parameters once, on the
  result. A refusal sets nothing. BNGsim hands RuleMonkey every parameter a
  model has changed before each run, so it hit this on fitting and scan
  points (lanl/bngsim#1788). `nan_refusal_test` covers it.

### Changed

- **A rate that evaluates negative, NaN or infinite is refused, not
  clamped to 0 (issue #147).** RuleMonkey clamped such a propensity to 0,
  warned once per rule, and ran on, so a malformed model ran to completion
  and looked valid. It now throws when a rate law evaluates to one, naming
  the rule, its rate function, the value and the time: `rule 'RR2' (_R2):
  rate function 'prod_rate' evaluated to -1 at t=0.284939; a rate must be
  a finite, non-negative number`. `rm_driver` exits 1. That is what
  BioNetGen 2.9.5's stochastic simulators do with a negative rate:
  `run_network`'s SSA stops ("Negative rate detected in rxn_rate()"), and
  NFsim 2.0.1 stops on a negative function rate ("You cannot have a
  negative propensity (here …)!"). At a NaN rate `run_network`'s SSA
  never returns, and its ODE stops with a CVODE error. An `MM` rule whose `Km` an
  override makes negative is refused the same way (issue #46 refused one
  in the XML at load), naming `Km`. The check is made where each rate is
  evaluated, so a local function is refused at the molecule where it goes
  negative. A local rate's propensity is a running sum of those checked
  terms, and where every term is 0 it can round a little below zero
  (-1e-19 to -1e-15 on `AN`, `ANx` and `isingspin_localfcn`); that is read
  as 0, not refused. A session that a refusal stops is ended, since the
  event it interrupted is half applied: `has_session()` then reads false.
  `run_ensemble()` rethrows a replicate's refusal like any other replicate
  error, so the ensemble-wide clamp warning is gone. All 204 models in the
  four suites run byte-identical to `main` at seeds 1 and 2, with no
  refusal. The test `negative_rate_clamp_test` becomes
  `negative_rate_test`, which pins the refusal in `run()`,
  `run_ensemble()` and a session, for a rate constant of -1, Inf and NaN,
  for a local rate law and for a FunctionProduct rule's second factor, and
  pins that `isingspin_localfcn`'s rounding is not refused.

- **CI runs against BioNetGen 2.9.5.** The `feature_coverage` and
  `perf_diff` jobs downloaded BioNetGen 2.9.3. They now download 2.9.5
  (NFsim 2.0.1), and the harness scripts default to
  `~/Simulations/BioNetGen-2.9.5`. Every vendored reference is used as
  before; the harness calls BNG2 and NFsim only for a reference that is
  missing. One reference was missing: 2.9.3's NFsim refused `ft_tfun`, and
  NFsim 2.0.1 runs it. So `ft_tfun`'s NFsim reference, made with NFsim 2.0.1,
  is vendored and listed in `MANIFEST.tsv`. It agrees with the ODE, which
  stays the verdict. Otherwise a run would write that reference into the
  tree, and the next run in the same checkout would refuse to start, since
  the manifest does not list it. `perf_diff` runs twice in one checkout, so
  it now also deletes the untracked files under
  `tests/models/feature_coverage` before checking out the PR head.

  Test infrastructure only: no engine, API or build-system behaviour
  changes for a consumer of the library.

- **The BNG2 references are BioNetGen 2.9.5's, except where 2.9.5 is
  wrong.** The ODE references, and the XML BNG2 writes, of
  `feature_coverage` and `bng_oracle` are regenerated with BioNetGen 2.9.5.
  No verdict moves. Wherever both versions run a model, 2.9.5's ODE output
  is byte-identical to 2.9.3's, so of the 74 ODE references regenerated
  only three files change. `context_dor_price`'s last row moves in the
  tenth digit (2426.122653 to 2426.122652), and 2.9.3 run today gives the
  new value too. `ft_match_once`'s and `ft_total_rate`'s ODE references
  were stale under either version: their columns were those of older
  versions of the models. The XML changes only by two attributes
  RuleMonkey does not read, `output` on `<Observable>` and `automorphisms`
  on an observable's `<Pattern>`, and RuleMonkey's trajectories are
  byte-identical on the old and the new XML of all 110 models.

  Two defects in 2.9.5 keep references on 2.9.3. In its network SSA, runs
  started from different seeds are not independent: for `0 -> A()` at rate
  1, ten of seeds 1-20 put the first event at t = 0.89, and at rate 50 the
  mean of seeds 1-100 at t = 2.5 is 116.05 against an exact 125 (2.9.3:
  123.27). The cause, reported as RuleWorld/bionetgen#367, is that 2.9.4
  and 2.9.5 seed with `rand()`, whose first value on macOS is 16807·seed
  for small seeds such as the 1..N our generators use (Linux untested). So
  no SSA reference is 2.9.5's, and `tests/bng_oracle/generate_references.py`
  takes the SSA install as `BNG2_SSA` and refuses 2.9.4 and 2.9.5 for it.
  And 2.9.5's `run_network` refuses a Michaelis-Menten reaction with other
  than two products, so `ft_mm_ratelaw_sym`'s ODE reference stays 2.9.3's;
  BNG2.pl 2.9.5 writes the same network, byte for byte. The XML of the C++
  tests and the NFsim corpora stays as 2.9.3 wrote it.
  `docs/test_corpora.md` ("Which BioNetGen") has the details.

  The scripts that run BNG2 now set `BNGPATH` to the directory of the
  BNG2.pl they run. BNG2.pl loads its modules and `run_network` from
  `$BNGPATH` when that is set, so with `BNGPATH` at a 2.9.3 tree the
  harness's 2.9.5 default ran 2.9.3. Comments that described 2.9.3's
  `writeXML` order and its time() refresh now say that 2.9.5 does the same,
  which it does, and the TFUN sentinel comment names 2.9.5 as the release
  that writes `__TFUN_VAL__`.

  Test infrastructure only: no engine, API or build-system behaviour
  changes for a consumer of the library.

- **`--full` no longer reads two stale SSA references.** The BNG2 SSA
  references of `ft_match_once` and `ft_total_rate` had the columns of
  older versions of those models, as their ODE references had until the
  change above. `ft_match_once`'s is regenerated with BioNetGen 2.9.3, at
  `--full`'s 10 reps; it is within 0.1 of the ODE and NFsim references at
  every output time. `ft_total_rate`'s ODE and SSA references are deleted
  rather than regenerated. BioNetGen never implemented `TotalRate` for
  network simulations, so its ODE and SSA run every `TotalRate` rule as
  mass action: the ODE had Aoff(48) = 2e-9, where `TotalRate` gives 36.
  The model joins the new `NETWORK_FREE_ONLY` set, for which `--full`
  makes no BNG2 reference, as for the `nf_` and `ss_` tiers; NFsim stays
  its verdict.

  `ft_match_once`'s header said BNG2 never writes a user's `{MatchOnce}`
  on a Molecules observable. BioNetGen 2.9.3 and 2.9.5 both write it, and
  drop it only when a space follows the braces (RuleWorld/bionetgen#312).
  Its `COVERAGE.md` row now says it covers the Species-type form only.

  Test infrastructure only: no verdict of the default mode moves.

- **The 14 models NFsim cannot score are scored on a z (issue #156).**
  `benchmark_feature_coverage.py` took the verdict for the models in
  `NFSIM_UNRELIABLE` from the BNG2 ODE, and passed a model when the largest
  gap between RuleMonkey's mean and the ODE was under 25% of the largest
  value any observable reached. That computed no z, and an engine error of
  10-20% passed. These models now get the time-integrated z (`tz_max` < 5)
  the NFsim models get, in the default mode as well as `--full`, against a
  10000-rep BioNetGen SSA ensemble in `reference/ssa/` (seeds 1-10000). The
  z divides by RuleMonkey's own standard error, as it does for NFsim, so
  the reference's error enters it as noise of standard deviation
  sqrt(10/10000) = 0.03 at the 10 reps CI runs. The ODE check stays as a
  second gate at 25%: it cannot see a small error, but it is independent of
  the SSA reference, which BNG2 can get wrong where its ODE is right. Two
  models BNG2's SSA cannot run are scored on the same z against the ODE
  alone, as the exact mean (`BNG2_SSA_UNUSABLE`):
  - `edg_time_dependent_rate`: BNG2 2.9.3's SSA holds a `time()` rate at
    its value at the last output step, and reads A(19) 3.8% high (z = +5.1
    over 1000 reps). Every channel is first order, so the ODE is the mean.
  - `ft_tfun`: BNG2 2.9.3 cannot parse `tfun()`, and 2.9.5's SSA reads the
    rate as zero for the whole run. The master equation of this
    birth-death process, solved exactly, puts the mean 0.24% above the ODE
    over the run: 0.15 standard errors at 10 reps. RuleMonkey matches the
    exact mean (z = -0.05 over 10000 reps).

  The SSA references are made with BioNetGen 2.9.3, set by `BNG2_SSA` as
  in `bng_oracle`, and the generator refuses 2.9.4 and 2.9.5 for the
  reasons in the entry above. Here 2.9.5 shifted every trajectory late by
  up to one output step: on `edg_deep_param_chain`, where A is Poisson with
  mean 5t, it read A(0.5) = 0 in all 10000 reps and the time integral of A
  2.6% low (z = -29). Over the 10000 reps of 2.9.3, the two models whose
  ODE is the exact mean (`edg_deep_param_chain`,
  `ft_clamped_species_strict`) agree with it to a worst |z| of 1.6, and
  `ft_local_fcn_mixed_scope`'s Aoff agrees with the closed form
  200*exp(-0.01t) (z = +0.11 at t = 50, -0.52 at t = 100).

  On `main` (cea95d3), at `--reps 10` with `NFSIM_BIN` and `BNG2` set, all
  90 models pass, and every model outside the 14 has the same verdict, max_z
  and tz_max as before. The 14 read tz_max: `ft_include_reactants` 1.30,
  `ft_exclude_reactants` 1.63, `ft_exclude_products` 1.63,
  `combo_exclude_with_complex` 1.23, `ft_nested_functions` 1.35,
  `edg_deep_param_chain` 0.01, `edg_time_dependent_rate` 0.36 (ODE),
  `ft_tfun` 0.09 (ODE), `ft_clamped_species_strict` 0.49,
  `ft_energy_arrhenius` 0.97, `ft_energy_arrhenius_coop` 1.97,
  `ft_local_fcn_bimol_sym` 1.49, `ft_mm_ratelaw_sym` 0.86,
  `ft_local_fcn_mixed_scope` 0.75.

  The check does not catch the bias that prompted it at the harness's
  reps. On 5ac0249, `main` before #155, `ft_local_fcn_mixed_scope` still
  passes at 5 and 10 reps (tz 1.04 and 1.18): the bias is 0.52% of Aoff's
  time integral, 0.13 standard deviations of one run's, so the expected tz
  reaches 5 at about 1400 reps. At `--reps 3000` the harness fails it (SSA
  tz 6.76, where the old check read a relative error of 0.005) and passes
  cea95d3 on the same seeds (tz 0.46). At 10 reps the expected tz reaches 5
  at an error of 1.6 standard deviations of one run's time integral: 6% of
  Aoff's on this model, which the 25% check let through.

  The SSA generator runs 250 reps in each BNG2 call, so a rep costs one
  `run_network` rather than a Perl start and a network generation, and it
  writes nothing unless every rep reached `t_end`. The report gains an "RM
  vs SSA" column, names each model's verdict reference, and prints the ODE
  check as a relative error rather than as `max_z=0.00, tz_max=0.00`.

  Test infrastructure only: no engine, API or build-system behaviour
  changes for a consumer of the library.

### Fixed

- **MatchOnce on a reactant the rule transforms was ignored, with no warning
  (issue #153, from lanl/bngsim#1525).** BioNetGen makes one reaction per
  species from a `{MatchOnce}` reactant, at the first match it finds.
  RuleMonkey ignored the attribute and counted one reaction per placement of
  the rule's reaction center, so it fired the rule as many times too fast as
  a complex held matches: `{MatchOnce}A(s~0) -> A(s~1)` on 1000
  `A(b!1,s~0).A(b!1,s~0)` dimers gave `A(s~1)` 790 ± 3 at t = 0.5 (40 runs,
  k = 1), where BNG2.pl 2.9.5's network gives 484. Which match BioNetGen
  finds first depends on how it orders the species' molecules and
  components, ties in the order the network generator met them, so
  RuleMonkey cannot follow it in general. It now refuses such a reactant at
  load, as a `Severity::Error` naming the rule, the pattern and the reason
  (`ReactantPattern@matchOnce`), and runs MatchOnce where it can tell that
  no complex holds two placements, so the two counts agree: on a reactant
  the rule leaves unchanged or deletes whole, and on one where the rule
  changes no component a type declares twice and no chain of the bonds the
  model can make between molecules (a seed species' bonds and every rule's
  `AddBond`), followed by molecule type, leads from a component the pattern
  does not list free to a second molecule of the type of any pattern
  molecule the rule changes or its local rate law tags (RuleMonkey counts
  one reaction per tagged molecule). The message names the chain of bonds it
  found. So `{MatchOnce}L(r!1).R(l!1,Y~0) -> L(r!1).R(l!1,Y~P)` on a
  receptor bound to a one-site ligand runs, and the same rule on a homodimer
  is refused. `--ignore-unsupported` runs a refused model counting each
  placement. The attribute is read on the `<ReactantPattern>`, and on the
  `<ReactionRule>` as a default the pattern's own overrides, as `"1"` or
  `"true"` in any case. `add_species`, `set_species_count` and `load_state`
  now throw on a species or saved state whose bonds, with every kind of bond
  the session can already make, would let a complex hold two placements of a
  MatchOnce reactant the load ran. Against BNG2.pl 2.9.5's network,
  RuleMonkey was off by 83 to 122 standard errors on each of eleven shapes
  now refused (40 runs of 1000 complexes), and within 2.3 on each of
  eighteen shapes it runs (new BNG2-oracle model `match_once`). On one of
  the eleven, a rate law tagged per molecule on a context molecule a complex
  holds twice, the two differ without MatchOnce too: BioNetGen makes one
  reaction there, and RuleMonkey one per tagged molecule. No model in the
  test tree put MatchOnce on a reactant before: all 286 XMLs there, the 210
  models of the four suites among them, run byte-identical to `main` at
  seeds 1 and 2. New test `match_once_test` pins the refused set, the
  attribute's forms and the run-time refusals; it fails on `main`. bngsim
  refuses most of these models itself, in Python, but not a flip of a
  component the type declares twice or a bond made to one of two sites of
  the same name; once it vendors this, RuleMonkey's refusal reaches it for
  every shape.
- **A local rate tagged `t` repriced every instance of its rule at every
  event.** The loader decides for each rate law whether it can move with
  the clock alone, and for a local rate whether it reads anything global.
  It decided both by matching names, and took every `t` and `time` for the
  clock. In `f(t) = k1*As(t)` the tag `t` names the molecule `As` is read
  at, and the evaluator never sees it: BNG2 writes the observable in call
  form and the evaluator reads the slot, dropping the argument list. But
  the rule went on the clock-driven path, which places each event by
  integrating the hazard, repriced every instance at every integration
  node, and then rescanned the rule in full after every event as well. On
  1,000 dimers of `A(b,s~0~1)` the run to t = 0.5, 393 events, took 11.6 s
  in the event loop, against about 1 ms at the constant rate `k1`; it now
  takes about 1 ms. The loader now asks where the clock is read in the
  text the evaluator compiles (`expr::strip_slot_call_args`, shared with
  the engine): the call `time()`, or a bare `t` or `time` while no model
  symbol takes the name (a bare `time` is ExprTk's zero-argument built-in
  then, a form only a hand-written XML reaches, since BNG2 refuses it).
  That also clears two cases that cost the same way: a local rate reading
  a parameter named `t`, which is that parameter (issue #87), and one
  reading an observable named `time` bare, which is that observable and is
  now gated on its value as other observables are (issue #40). The
  trajectory is unchanged: a rate that does not read the clock is held
  exactly by the path that assumes it does not, and every XML in the test
  tree runs byte-identical to `main` at seeds 1 and 2.

  `RM_PRINT_TIMING` now reports, for each rule that prices its instances
  one by one, how many per-instance local-rate evaluations it made
  (`local_rate_evals=`). New test `local_fcn_clock_names_test` runs each
  of the three names against a twin that only renames it and requires the
  same trajectory and the same count, rule by rule; on `main` the tagged
  rule makes 565,082 by t = 1 at seed 1, its twin 200. It also requires
  a rate that reads the clock through the bare `t`, or through a bare
  `time` no symbol takes, to run exactly as `time()`.

- **A spaced `time( )` beside an observable named `time` read the
  observable.** The argument stripper kept only the exact text `time()` as
  the clock call, so beside an observable named `time` the spaced call was
  taken for a call of the observable, its argument list dropped. BNG2
  writes `time()`, so only a hand-written XML reached it. The call is now
  the clock however it is spaced; `time_symbol_test` also runs a fixture
  written that way.

- **`{MatchOnce}` on a Molecules observable was ignored, and a local
  function counted a Species observable per match (issue #165).** BNG2
  writes `Molecules M {MatchOnce}A(b!+)` as `matchOnce="1"` on the
  observable's pattern, and counts that pattern at most once per species.
  RuleMonkey never read the attribute on an observable and counted every
  match, with no warning: on 50 `A(b!1,b!2).B(a!1).B(a!2)`, 30
  `A(b!1,b).B(a!1)`, 20 `A(b,b)` and 10 `A(b!1,b).C(a!1,a!2).A(b!2,b)`,
  `M` read 150 for BNG2's 90. A local function reads an observable on the
  tagged molecule or complex, and there BNG2 counts a Species pattern, as
  it does a MatchOnce one, once where it matches. RuleMonkey's local count
  added every match whatever the observable's type, so `k*SpQ(x)` with
  `SpQ` a Species observable matching twice on each complex ran at 2k.
  RuleMonkey now counts each pattern as BNG2 does, globally and in a local
  function. A Molecules observable made only of MatchOnce patterns is
  tracked as a Species observable is. One that mixes them with plain
  patterns is recounted by a walk of the pool, after every event when a
  rate law reads it, which costs more on a large pool but is exact.
  NFsim 2.0.1 counts every match too, so the new BNG2-oracle model
  `observable_match_once` pins the counts against BNG2's network. It
  fails on 3.13.0's engine, where a local arm's MatchOnce count reads 200
  for BNG2's 100. The trajectories of
  every other model in the test tree are byte-identical at seed 1.
- **A model that declares compartments ran with no error, its transport
  dropped.** RuleMonkey does not implement compartments and refuses such a
  model at load (`ListOfCompartments`, a `Severity::Error`), but it looked
  for `<Compartment>` elements, and BNG2 writes `<compartment>`, lowercase.
  So a BNG2 model with compartments ran: `T()@CP -> T()@EC` on 100
  `T()@CP` left `Tcp` and `Tec` both at 100, where BNG2's SSA moves them
  to 36 and 64 by t = 1. RuleMonkey now refuses it, as documented.
  `--ignore-unsupported` runs it well mixed, as before. No model in the
  test tree declares a compartment. New tests
  `rm_driver_refuses_compartments` and
  `rm_driver_compartments_ignore_unsupported`.
- **A rule operation that named nothing its rule holds was dropped, and the
  rule ran without it.** BNG2 writes each operation of a rule against the
  ids of the rule's own patterns. When one of them named an id the rule's
  patterns do not hold, or a state its component does not declare, the
  loader went on without it, in whole or in part, with no warning, so the
  rule ran doing other than the XML said:
  - a `StateChange` to an unknown site flipped nothing, and one to an
    undeclared state left the component in no state at all, so no rule or
    observable naming a state matched it again;
  - an `AddBond` to an unknown site bonded nothing, as did one naming a
    component of a product molecule the rule maps from a reactant rather
    than adds, or one ahead of the `Add` that makes its molecule, and one
    bonding a component to itself ran as written;
  - a `DeleteBond` naming an unknown first site broke no bond, and one
    naming two components the pattern does not bond broke whatever bond
    its first site held;
  - a `Delete` of an unknown id deleted nothing;
  - an `Add` of a molecule the rule maps from a reactant, or a second `Add`
    of one molecule, made an extra copy, an `Add` of a molecule in a state
    its type does not declare made it in the type's first state, and one
    with a component its type does not declare made it without that
    component;
  - a `PLUS` or `MINUS` on a component with no states did nothing;
  - an element that is no operation was skipped.

  A `StateChange` naming a molecule or a pattern, not a component, indexed
  component -1, as did an `AddBond` naming a molecule; on `main` the new
  test dies with SIGBUS at the second of these. An `Add` of an unknown id
  ended the run with the bare message "vector" or "std::bad_alloc",
  depending on the seed. BNG2 never writes any of these, so each comes from
  XML written or edited by something else. The loader now refuses each as
  malformed XML, as it refuses a missing attribute, with a message naming
  the rule, the operation and the id: `XML: rule 'RR1' (flip):
  <StateChange site="RR1_RP1_M1_C9"> names no component of the rule's
  reactant patterns`.

  It also refuses, each with a message of its own, two forms BNG2.pl 2.9.5
  does write:
  - a `StateChange` to the state `?`, for a product component written `~?`
    where the reactant gives it none (`A(s~0) -> A(s~?)`, `A(s) ->
    A(s~?)`). BNG2's network then holds species in the state `?`, which the
    type does not declare (RuleWorld/bionetgen#368); NFsim 2.0.1 exits on
    the XML; RuleMonkey ran it leaving the component in no state.
  - an `AddBond` naming, by its product id, a component the product lists
    and its labeled reactant does not, or lists fewer of (`A%1(x) + B(a) ->
    A%1(x,y!1).B(a!1)`). BNG2's network binds `A(x)` instead
    (RuleWorld/bionetgen#369), NFsim 2.0.1 exits on the XML, and RuleMonkey
    bonded nothing.

  New test `malformed_operations_test` edits each kind of operation of a
  model BNG2 wrote, and loads BNG2's XML of the labeled rule; it fails on
  `main`. All 276 XMLs already in the test tree, the 210 models of the four
  suites among them, load and run byte-identical to `main` at seeds 1 and
  2.
- **A slow channel fired at the running total's rounding error once a fast
  channel emptied (issue #150, from lanl/bngsim#1667).** Every waiting
  time and selection is drawn against `total_propensity`, a running sum
  that each propensity write updates by its change. The main loop re-summed
  it from scratch only every 4,096 events, or when it read 0 or less. Each
  write rounds at the magnitude of the totals it passes through, so a fast
  channel that emptied inside one interval left its rounding as the whole
  of what the survivors were drawn against. When the draw landed past the
  true cumulative sum, the fallthrough gave the event to the last rule with
  positive propensity. `0 -> D` at 1e-6 beside `A + B -> C` at kf, with
  1000 A and 1000 B, should give D(2e7) a mean of 20 at every kf. Over 100
  seeds it read 38.14 at kf = 1e4, where the leftover was 1.907e-6, one
  spacing of doubles at 1e10. It read 0 at kf = 123456.7, where the
  leftover was a positive 7.3e-11. At kf = 1e5 the leftover was exactly 0,
  the `<= 0` test re-summed, and the run was right. The engine now also
  counts the writes that changed a propensity since the last re-sum, and
  keeps the largest total held since then. Each such write rounds twice,
  each time by at most half a spacing of doubles at that high water, so
  the drift is at most epsilon · writes · high water. The main loop
  re-sums whenever that bound exceeds 1e-10 of the total. While the total
  stays near its high water, the bound reaches that only after about
  450,000 writes, so the periodic re-sum mostly comes first. A write that
  leaves a propensity unchanged adds an exact 0 and is not counted; that
  is 75–80% of writes on AN and egfr_nf_iter5p12h10. At seed 1 the guard
  fires in 49 of the 204 models in the four suites, most of them a few
  times a run. egfr_nf_iter5p12h10 has it most often, once per 186 events.
  All 204 are byte-identical to `main` at seeds 1 and 2, the 49 included:
  a fresh sum differs from the running one in bits too low to change a
  draw on those trajectories. Wall time, min of 3 alternating reps against
  `main`, is within noise: 0.98–1.01× on the five models where the guard
  fires most (egfr_nf_iter5p12h10, AN, PushPull,
  bench_blbr_heterogeneity_goldstein1980, r02 at 5 reps) and on lat and
  tcr, where it never fires. New test
  `propensity_drift_test` runs #150's model at all four kf against the
  closed form ks·t, at both samples; it fails on `main` at kf = 1e4 and
  123456.7.
- **A table function at a NaN index ran at the table's last value, or read
  past the end of the table (issue #146, from lanl/bngsim#1789).** Both
  endpoint tests in `TableFunction::evaluate` are false for NaN, so a NaN
  index fell through to the binary search, which placed it past the last
  breakpoint. The step method returned the last y, and the run went on at
  that rate: #146's model, `A -> 0` at a step table x = 0,1,2 → y = 5,6,7
  indexed by `d = sqrt(k)`, ran at 7 at k = -1, the same as at d = 2.5. The
  linear method read `xs[n]` and `ys[n]`, one past the end (an ASan
  container-overflow at `table_function.cpp:96`). A NaN index now gives NaN
  for both methods, and the run is refused on the NaN rate (see #147
  above). An infinite index still takes the boundary clamp. A table with a
  NaN x is now refused at load: the ordering check let NaN through, and
  with NaN last a finite index could run the search off the end. BioNetGen
  2.9.5's `run_network` reads a table function, and its ODE stops with an
  error at a NaN index.
- **A parameter that evaluates to NaN ran, and was reported as a dependency
  cycle (issue #146).** Load-time parameter resolution and the cascade that
  `set_param` and every `run()` go through tested convergence with `!=`.
  NaN never equals itself, so a parameter that resolved to NaN ran both
  loops to their cap and printed "did not converge … a dependency cycle is
  likely", and the run went on with it. Both loops now count NaN to NaN as
  settled, and a parameter that evaluates to NaN is refused, naming the
  expression that produced it: `parameter 'd' (sqrt(k)) evaluates to NaN`.
  The constructor refuses one in the XML. `set_param` refuses a NaN value,
  and an override that makes a derived parameter NaN, and then leaves the
  overrides as they were. BioNetGen 2.9.5 refuses it too: BNG2.pl stops on
  `sqrt(k)`, `ln(k)` or `0/0` at k = -1, and NFsim 2.0.1 stops on the
  `value="NaN"` BNG2.pl writes for `k^0.5`, which BNG2.pl lets through.
- **BNG2's NaN and infinite parameter values were loaded as 0 (issue
  #146).** Where BNG2.pl accepts a parameter that evaluates to NaN or
  overflows, it writes the value as Perl prints it: `h k^0.5` at k = -1 as
  `value="NaN"`, `big 10^400` as `value="Inf"`. ExprTk read those as
  undefined symbols, so RuleMonkey warned that the parameter "could not be
  resolved" and used 0. NaN is now refused as above, and `Inf` and `-Inf`
  load as infinities, unless a parameter carries that name; case is
  ignored, for older Perls' `nan` and `inf`.
- **A NaN or negative seed amount ran (issues #146, #147).** A seed
  species' amount went through a bare `static_cast<int>`, which is
  undefined behaviour for NaN (a UBSan report under the asan preset) and in
  practice seeded no copies; a negative amount also seeded none. Both are
  now refused, as NFsim 2.0.1 refuses a negative amount ("I cannot, in good
  conscience, make a negative number (-10) of species") and a NaN one; BNG2's
  `run_network` SSA hangs on a NaN amount and stops on a negative one. A
  run checks its seed amounts before it starts, and a `Fixed` species'
  amount is checked at load too. The same cast took an amount past INT_MAX
  to INT_MAX on arm64, where a seed of 3e9 grew past 8 GB in 20 s, and to
  INT_MIN, so no copies, on x86-64. Such an amount is now refused ("seed
  species 'A()': amount 3e+09 is more copies than can be seeded
  (2147483647 at most)"). `rm_driver` exits 1 on each of these refusals.
  New test `nan_refusal_test` covers these four entries on #146's table
  indexed by `c() = sqrt(k)`, and `table_function_test` adds the
  NaN-index, infinite-index and NaN-x cases. Both fail on `main`. The
  linear read fails only under the asan preset, and the 3e9 seed runs away
  on `main`, so that check was confirmed apart.
- **A local-rate rule went on pricing molecules another rule had deleted.**
  A molecule an event deletes keeps its row in every rule's per-molecule
  tables until `incremental_update`'s per-molecule pass takes it to zero.
  For a rule with a local rate law that pass walks a set of its own, the
  event's molecules widened to their whole complexes, since a local
  observable is read over the complex. The set was built from live
  molecules only, and a deleted molecule has no complex, so it dropped out:
  its count and local propensity stayed in the rule's total until a new
  molecule took its slot. New test `deleted_local_rate_test` deletes every
  A at kdel = 5 while a local rate flips it at k1 = 1. Over its 100 seeds
  `main` read A(s~1) 100.8 at t = 0.25 and 58.9 at t = 0.5, for the closed
  form's 63.4 and 32.3. A deleted molecule now stays in that set. BNG2
  writes a rule whose tag is on the reactant side only, `A(m~0)%x ->
  A(m~1)`, as a whole-molecule `Delete` and `Add`, so
  `ft_local_fcn_mixed_scope` deletes a molecule at every event. It is the
  one model in the four suites whose output changes at seeds 1 and 2, and
  `main` was wrong on it: over 2000 seeds Aoff(50) read
  120.60 ± 0.15 for the closed form 200·e^-0.5 = 121.31 (z = -4.7), and
  now reads 121.28 ± 0.15.
- **The Fixed-species clamp left the copies it deleted in every observable
  and rule count.** `replenish_fixed_species` holds a `$` species at its
  count by deleting the surplus an event makes, and erased each molecule it
  deleted from the event's set of touched molecules. That set is what the
  per-molecule update walks to take a deleted molecule's rows and
  observable contributions out, so each copy the clamp deleted stayed
  counted until a new molecule took its slot. New test
  `deleted_fixed_species_test` holds $A(s~0) at 100 while 1000 A(s~1)
  convert into it. Over its 50 seeds `main` had A(s~0) off the clamped 100
  at all 250 samples after t = 0, and A()(5) read 601 for the closed form's
  107. The clamp now leaves a deleted molecule in the set, as `fire_rule`
  does. The clamp deletes in eleven feature-coverage models, and no model
  in the four suites changes output at seeds 1 and 2.
- **A molecule deleted out of a complex left stale `.` matches in the
  complex, and its own counts behind (issue #148).** A rule whose pattern
  joins molecules with `.` counts its matches across the whole complex, so
  after an event makes or breaks a bond the engine recounts whole
  complexes. Deleting a molecule out of a complex takes its bonds with it,
  but did not count as a bond change, so the complex it shrank or split was
  recounted only near the deleted molecule's neighbours, within the longest
  reactant pattern of the model. #148's model, `C() -> 0` on A.D.C.B.B
  beside `A(s~0).B(t~0) -> A(s~1).B(t~1)`: A1(0.5) read 1312, 1256 and 1263
  at seeds 1–3, for BNG2's 788. And where the recount did run, its set was
  rebuilt from live molecules only, so a deleted molecule dropped out and
  its counts stayed for the rest of the run: on `X(y!1,z!2).Y(x!1).Z(x!2)
  -> X(y,z) + Z(x)`, Ytot(0.5) read 1000, the seed, for BNG2's 82. A
  deleted molecule with bonds now sets `bond_changed`, and a deleted
  molecule stays in the recount's set. A whole-species delete (`A() -> 0`
  without the keyword) takes the complex entire, so it leaves nothing to
  recount; its molecules reach the update by the same set. New
  BNG2-oracle models `delete_split` and `delete_gone` pin both halves. On
  `main`, `delete_split`'s A1(0.5) reads 1266 over the test's 96 seeds,
  for BNG2's 788, and `delete_gone`'s Ytot never leaves the seed. Ten
  models already in the four suites delete a bonded molecule, `machine`
  and `ensemble` among them, and none changes output at seeds 1 and 2.
  New audit `kDeletedRowSelfCheck`, on in Debug and ASan builds, checks
  after every event that each molecule the event deleted holds no count,
  no local propensity and no observable contribution in any rule, and
  aborts if one does. Taking out this fix's half of the recount, or
  either of the two fixes above, makes it abort on `delete_gone`,
  `deleted_local_rate_test` and `deleted_fixed_species_test` respectively.
- **`include_reactants` and `exclude_reactants` tested one molecule, not
  the reactant species (issue #149).** BNG2 applies a reactant constraint
  to each species the reactant pattern could match, before it looks for the
  pattern in it (`RxnRule::find_embeddings`). RuleMonkey tested it against
  the reactant pattern's first molecule alone, so on `A(s~0) -> A(s~1)`,
  `include_reactants(1,B)` looked for a B inside the A: the include never
  fired, and `exclude_reactants(1,B)` never excluded. #149's model read
  IB(2) 0 at seeds 1–3, for BNG2's 865, and the exclude XB(2) 882, 868 and
  860, for 0. The constraint is now tested over the whole complex the
  reactant pattern matched. It is still checked on the event already
  drawn, and a failing draw is a null event, so the rule's rate stays
  exact. New BNG2-oracle model `reactant_constraints` adds a partner two
  bonds from the A (FB(2) read 0, for 865). The five corpus models with a
  reactant constraint name the reacting molecule's own type in it, and
  run byte-identical at seeds 1 and 2. The scan
  costs time in proportion to the complex: on 10,000 molecules in chains,
  where every event is a reactant-constrained state flip, simulation time
  went from 0.17 to 0.18 s on chains of 100 and to 0.22 s on chains of
  1000.
- **A constraint pattern of several molecules was not tested as one
  pattern.** BNG2 embeds the whole constraint pattern in the species
  (`isomorphicToSubgraph`), so `include_reactants(1,B(e!1).E(b!1))` asks
  for a B bound to an E. RuleMonkey lost the pattern twice over. The loader
  parsed a constraint pattern without the map that resolves its bonds, so
  every bond in it was dropped, without the warning a dropped bond gets
  elsewhere. And the engine tried each molecule of the pattern on its own
  and took any one match as a match of the pattern. On `main`, which
  tested only the reactant molecule, `include_reactants(1,B(e!1).E(b!1))`
  never fired on A.B.E (BondBE(2) 0 at seeds 1–3, for BNG2's 865), and
  `exclude_reactants(1,B2(t~1).E2())` never excluded (DotBoth(2) 847, 855
  and 863, for 0). With #149's fix alone, which looks across the species
  molecule by molecule, the include fired on A.B.X.E, where B and E are
  both bound but to an X between them (BondBXE(2) 861, 867 and 864, for
  0), and the exclude blocked A2.B2(t~1) and A2.B2(t~0).E2 (DotNoE(2) and
  DotT0(2) 0, for 865). Constraint patterns now keep their bonds, and each
  is matched as one embedding in the species, through the same multi-
  molecule matcher observables use. `parse_pattern`'s id map is now a
  required argument, so no pattern can be parsed without its bonds again.
  New BNG2-oracle model `constraint_embedding`. No corpus model's output
  changes at seeds 1 and 2.
- **The patterns of one `include_reactants` or `include_products` list
  were all required, not alternatives.** BNG2 keeps a species if any
  pattern of an include list embeds in it (`RxnRule::find_embeddings`,
  `RxnRule::build_reaction`), so `include_reactants(1,Bi,Ei)` admits an Ai
  whose complex holds a Bi or an Ei. RuleMonkey made a separate constraint
  of each pattern and required every one, so the list read as Bi and Ei.
  With the species-wide test of #149 in place, IB(2) and IE(2) read 0 at
  seeds 1–3, for BNG2's 865. A constraint is now one list, holding all of
  its patterns: an include passes if any is there, and an exclude rejects
  if any is, which is what the separate exclude constraints already did.
  New BNG2-oracle model `include_or`, with an exclude list as its control.
  No corpus model has an include list of two patterns, and none changes
  output at seeds 1 and 2.
- **`include_products` and `exclude_products` tested a reactant molecule
  before the event, not the product species after it.** BNG2 applies a
  product constraint to the species each product pattern ends up in, once
  the rule's operations have been applied (`RxnRule::build_reaction`).
  RuleMonkey tested it against the one reactant molecule mapped to the
  product pattern's first molecule, before the event: blind to what the
  rule itself changes and to everything bonded to the molecule. New
  BNG2-oracle model `product_constraints` has a channel for each: a state
  the rule writes, `include_products(1,A1(s~1))` (P1(2) read 0 at seeds
  1–3, for BNG2's 865); an unbinding that leaves an excluded C2 on the A2
  (S1off(2) 865 to 870, for 0); a molecule and bond the rule adds (T3(2) 0,
  for 865); a bond it makes inside a complex, under a two-molecule include
  pattern (Ring4(2) 0, for 865); and a molecule it deletes, leaving an
  excluded Y5 on the X5 (Dy(2) 131, 152 and 139, for 1000). The engine now
  copies the complexes the drawn match touches into a flat scratch graph,
  applies the rule's operations to the copy in the order `fire_rule`
  applies them, and tests each constraint on the complex its product
  pattern is part of. The embedding code is templated on the pool so the
  same matcher reads the copy. Only a rule with a product constraint pays,
  and only on an event already drawn; a failing draw is a null event, so
  the rate stays exact. The four corpus models with a product constraint
  run byte-identical at seeds 1 and 2. The copy costs time in proportion
  to the complex. Simulation time on `ft_exclude_products` went from 9.3
  to 10.4 ms (minimum of 11 alternating runs). On 10,000 molecules in
  chains, where every event is a product-constrained state flip, it went
  from 0.17 to 0.26 s on chains of 10, to 0.49 s on chains of 100, and to
  2.83 s on chains of 1000.

## [3.13.0] — 2026-11-12

### Deprecated

- **`-no-bscb` and `set_block_same_complex_binding(false)` (issue #139).**
  Both turn off, for nearly every rule, the checks that apply BNGL's `+`:
  a bimolecular rule may then take both reactants from one complex, and a
  rule's products need not come apart. That is NFsim run with neither
  `-cb` nor `-bscb`, a mode without complex bookkeeping, and not a reading
  of BNGL: BNG2's network never lets one complex supply both reactant
  patterns of a `+`, and generates no reaction for a `+` that cannot hold.
  The flag let RM be compared with NFsim references made in that mode, and
  those were regenerated with `-bscb` on 2026-04-10. BNG2.pl's
  `simulate_nf` passes `-cb` by default, and in NFsim 1.14.3 `-cb` alone
  already blocks same-complex binding, so few NFsim runs ever used the
  loose mode. Behaviour is unchanged. The first call with `false` in a
  process now prints a one-line deprecation warning to stderr, which
  covers `rm_driver` and `rm_scan` too, and `-no-bscb` is gone from their
  usage text. 4.0 removes the flag, the method and the mode, and RM then
  always applies the `+`; a call with `true` only sets the default and can
  be deleted now. Until then a new test, `no_bscb_deprecation_test`, pins
  the mode on one `A(x,y!1).B(x,y!1)` dimer under `A(x) + B(x) <->
  A(x!1).B(x!1)`: the free x sites close the ring at kf and open it at kr
  with the flag off, closed a fraction kf/(kf+kr) of the time as NFsim
  does with no flags (0.46 and 0.48 at kf = kr = 1, two seeds), and never
  with it on, as in BNG2's network and NFsim with `-cb` or `-bscb`.

### Fixed

- **A per-complex reactant count reached the propensity late when a bond
  formed or broke far from the rule's own molecules.** An untransformed
  reactant pattern is counted once per matching complex (#33, #42). A
  merge or split changes that count wherever in the complex the bond is,
  and the per-complex tally followed it. But the rule's propensity was
  recomputed only when a molecule of one of the rule's own types was in
  the event's affected set, which reaches `max_pattern_depth` bonds out
  from the molecules the event changed. Breaking the middle bond of
  `E-A-B-B-A-E` takes the number of complexes holding an `E` from 1 to 2
  with no `E` in that set, so `E() + S(p~0) -> E() + S(p~1)` kept the old
  count until an `E` was next touched, in practice the next time the rule
  itself fired. On one such chain cut and rejoined at rate 100 each,
  `S(p~1)` at t = 100 over 96 seeds read 233.4 ± 1.8 against BNG2's SSA
  258.6 ± 0.5 (z = −14), and 233.9 ± 1.5 against 258.8 ± 0.4 (z = −16)
  for the same rule written with a third reactant pattern, which takes the
  n-ary path. The same chain with its catalyst one bond from the cut was
  always right. The tally drain now marks each rule whose tally it moved,
  so the propensity is recomputed in the same event. New BNG2-oracle model
  `context_remote_move`. Every other model in the four suites, 202 of
  them, is byte-identical to 3.12.0 at seeds 1 and 2.
- **Under a decimal-comma locale the loader read `0.5` as `0`, with no
  error (issue #122).** A rule's `symmetry_factor` and a TFUN's inline
  `xData`/`yData` were read with `std::stod`, which follows the decimal
  point of the C locale and stops at the `.`. A TFUN read from a `.tfun`
  file went through an iostream, which follows the C++ global locale; under
  `de_DE` that takes the `.` for a thousands separator and refused `0
  2.0` as a malformed line. Only a program that embeds RuleMonkey and sets
  its own locale is affected: a ring closure (`symmetry_factor="0.5"`)
  then never fired, and a TFUN of `0.5` read as 0. `rm_driver` and
  `rm_scan` never set a locale. All three reads now use `strtod_l` with a
  "C" locale of their own (`_strtod_l` on Windows), which returns the same
  double `stod` returns in the "C" locale. They also refuse a value that is
  only partly a number: `stod` read `0.5x` as 0.5. New
  `locale_number_test` compares each model's trajectory under `de_DE`,
  set by `setlocale` and as the C++ global locale, with the "C" locale's;
  it is skipped where no decimal-comma locale is installed.

## [3.12.0] — 2026-10-22

### Added

- **Replicate ensembles: `run_ensemble()` and `rm_driver --reps` (issue
  #113).** `run_ensemble(ts, EnsembleSpec{n_reps, n_threads,
  keep_trajectories}, base_seed)` runs `n_reps` independent replicates on
  worker threads and returns the per-time-point mean and sample standard
  deviation (n - 1) of every observable and global function. Replicate `i`
  is seeded `base_seed + i` and is bit-identical to `run(ts, base_seed + i)`,
  so any one can be rerun alone. Statistics are folded in replicate order,
  so the result is bit-identical for every thread count. Cancellation polls
  the callback under a lock; a replicate's own exception stops only the
  replicates numbered above it and is rethrown as itself, so the error
  reported is the lowest-numbered one whatever the timing.

  `rm_driver --reps N [--threads T] [--sd-out <path>]` writes the ensemble
  mean as an ordinary `.gdat` on stdout and the SD in the same layout to
  `--sd-out`, matching the `*.mean.tsv` / `*.std.tsv` reference pairs.
  `--reps 1` prints exactly the single run. Single-trajectory output is
  byte-identical to `main`.

  `run()` on one simulator must still not be called from two threads at
  once, since it re-applies overrides to the shared parsed model;
  `run_ensemble()` is the supported way to parallelise one simulator.
  `librulemonkey` now links `Threads::Threads`, and the installed package
  config finds it for `find_package(RuleMonkey)` consumers.

  A new `tsan` preset (`RULEMONKEY_ENABLE_TSAN`) and CI job run the
  threaded tests under ThreadSanitizer.

  A rule's "propensity clamped to 0" warning prints once for the whole
  ensemble, not once per replicate. Like `run()`, `run_ensemble()` may be
  called while a session is active.

### Fixed

- **A run from a late `t_start` lost its waiting times to rounding (issue
  #110).** Since #98 the seed state sits at `t_start` on the model's
  clock, and every event was placed at `t + tau` in doubles. Once the
  total propensity times |t| neared 1e15, `tau` was below the spacing of
  the doubles near `t` and was rounded away or up to a whole spacing. The
  run fired too slowly or not at all, with no error. `A(s~0) -> A(s~1)` at
  k = 0.5 from 1e5 copies, mean of 10 seeds at `t_start + 2` against
  1e5·e⁻¹ = 36788: z = −290 from `t_start = 1e12`. From 1e13 the tolerance
  for "this sample is at the start", 1e-12·|t_end|, was 10 time units, so
  the sample at `t_start + 2` recorded the seed state. A run from 1e13 of
  the same decay at `k + a*(time() - T0)` did not finish in 20 minutes; it
  takes a fraction of a second now. RM now keeps the clock as an origin,
  where each `run()`, `simulate()` or `step_to()` call starts, plus the time
  elapsed since, and places events, samples and the clock-driven hazard's
  panels on the elapsed part. `time()`, a TFUN's time
  counter, the sample labels and the saved state read origin + elapsed. For
  a model whose rates do not read the clock, a run, a session or a
  `parameter_scan` from `t_start = 1e13` is the one from 0, draw for draw,
  over a span the doubles there hold exactly;
  a grid's points sit at `i*dt` past `t_start` even from 1e16, where their
  labels round together. Only the clock a rate law reads is rounded, as it
  is for BNG's network `simulate`. A run from `t_start = 0` is unchanged by
  construction. `rm_driver --print-functions` output from `--t-start` 0 and
  from 5 is byte-identical to `main` on all 262 XMLs under `tests/`, two
  seeds each, rates that read the clock included.
- **A session that reached an absorbing state kept the time of its last
  event.** For a model whose rates do not read the clock, `simulate()` and
  `step_to()` stopped without moving the clock to `t_end` once nothing could
  fire, so the next `simulate()` from `t_end` was refused for starting after
  the session's time. A session from an empty pool stayed at its start. The clock now goes to `t_end`, as it does
  when a draw outlasts the call. `rm_driver --save-state` saved the last
  event's time, so a `--load-state` continuation from `t_end` was refused:
  split at half its run, 11 of the 262 XMLs under `tests/` failed so on
  `main`. The other 251 continue byte-identically. In a `parameter_scan`
  carry-over chain, the point after one that decays out now starts at that
  point's `t_end`, not at its last event.
- **An infinite `t_end` was accepted and went wrong.** `run({0, inf, 2})`
  labelled its rows NaN, inf, inf and recorded every one at the end state.
  With no grid, its two rows, labelled 0 and inf, both recorded the seed
  state. A model that never stops firing never returned. With the fix
  above, `step_to(inf)` on a pool that decays out would leave
  `current_time()` at inf, a state `load_state` cannot read back. Every
  run, `simulate()`, `step_to()`, ensemble and scan now refuses a `t_end`
  that is not finite, as `initialize()` already refuses such a `t_start`.
  `simulate()` also refuses a NaN segment start. Its tolerance check,
  `|t_start - session time| > tol`, is false for NaN, so the call ran with
  its first row labelled NaN. A NaN anywhere in `sample_times` is refused
  as well. It passed the ascending-order check, then stalled the sample
  cursor, so every later sample recorded the final state: with
  `{0, NaN, 1, 2, 4}`, the rows at 1 and 2 held the state at 4.
- **`simulate(TimeSpec)` ran a `t_end` before the session's time.** With
  `sample_times` set, it checked only the last sample against the session's
  time. A `t_end` before it ran nothing and labelled the session's state
  with the later sample times. That includes `t_end` left at its default
  0 on a session past 0, which is how `session_sample_times_test` called
  it: its rows at 6.5, 8 and 10 were the state at 5, and the test checked
  only their labels. It is now refused, as `simulate(t_start, t_end, n)`
  refuses a `t_end` before the session's time. A caller that leaves
  `t_end` unset with `sample_times` has to set it.
- **Arrhenius rules ran at the wrong rate wherever the load-time expansion
  could not represent an energy pattern's context, or the rule's own
  (issue #109); they now run at BioNetGen's rate.** RM expanded each
  Arrhenius rule at load into conventional rules with fixed rates. The
  expansion turns each energy pattern holding the rule's bond into at most
  one "this site of a center molecule is bound to anything" condition, and
  builds every rule from the two bond sites alone. Outside what that can
  express, it dropped or misapplied the context with no warning:
  - It dropped an energy pattern carrying a state, one written with
    wildcard bonds only (`L(r!+,r!+)`), and one whose context bond sits on
    a second site named like the reaction site.
  - It applied a pattern that requires a site free whether the site was
    free or not, a `!+` on a site named like the reaction site whether the
    other site was bound or not, and a context site's pattern whatever the
    site was bound to.
  - It applied context two bonds out whether it was there or not, and a
    pattern with two context conditions when either was met.
  - It counted once a pattern with a `!?` that BioNetGen counts more than
    once, such as `L(r!1,r!?).R(l!1)` on `L(r,r,r)`, which BioNetGen
    counts twice (k `!?` on m same-named components count C(m, k) times).
  - It dropped any context in the rule's own reactant pattern, so
    `A(b!1,s~1).B(a!1) -> A(b,s~1) + B(a)` unbound `A(s~0)` complexes too.

  Measured on the issue's reproducers, each ran 48 to 52 standard errors
  off BioNetGen's network. Results from 3.11.0 and earlier are wrong for
  any such model.

  The expansion is kept where it is exact, and such a model runs
  byte-identical to before. Every other Arrhenius rule now runs as itself,
  with dG counted at each firing as BioNetGen's network counts it per
  reaction (new `energy_match.{hpp,cpp}`):
  - The weight is matches divided by automorphisms, both counted by
    BioNetGen's rules, so a `!+` lands on a `!?` and a `~?` needs a state.
  - The sum runs over the energy patterns the bond changes, which for a
    connected pattern are the matches on the bond's two sites.

  The rule draws firings against per-molecule weights that bound its rate,
  and keeps each with probability rate / bound. The weights are exact
  unless an energy pattern has context on both sides of the bond. Such a
  pattern is bounded, and split into one rule per class of its far side
  where the bound would inflate the rate past e. Each class rule, named
  with `_arr_cK` appended, keeps only the pairs in its class. A pattern
  left bounded past that is reported with a warning.

  This costs more per event than the expansion: 20 to 60 µs against
  2.5 µs on a bivalent ligand–receptor system of 2,000 to 20,000
  molecules, growing with the size of the complexes events touch.

  Still refused, with the rule and the reason named:
  - an Arrhenius rule that changes a state, makes or breaks two bonds,
    closes a ring, binds a homodimer, or carries include/exclude
    constraints;
  - a rule off the expansion whose bond can reach an energy pattern joined
    only by `.` and change it.

  The issue's nine reproducers, nine more unbinding shapes and ten binding
  ones are pinned against BNG2 in the new `arrhenius_context` (unbinding,
  ode) and `arrhenius_context_bind` (reversible binding, ssa) oracle
  models; main misses them by up to 61 standard errors on binding and by
  an unbounded z on a rule that never fires there. `energy_match_test` pins the
  counting against BioNetGen's species weights, `arrhenius_context_test`
  what is still refused, and `arrhenius_set_param_test` the exact path
  under an override.
- **A rule labelled `_reverse_X` took the reverse half's phi (issue
  #109).** BNG2 writes the reverse half of a reversible rule X as a rule
  named `_reverse_X`, and that name is the only mark the XML carries, so RM
  gave every Arrhenius rule of that name `1-phi`. A rule the modeler labels
  `_reverse_X` is a rule as written, and BNG2 gives it `phi`: measured at
  443 of 1000 complexes left at t = 2 under BNG2 against 645 under RM. A
  rule is now read as a reverse half only if the model also has an
  Arrhenius rule X with the same rate constants and the mirror-image bond
  operation, which is what BNG2 writes for a reversible rule. Two
  unidirectional rules, X and `_reverse_X`, that mirror each other and name
  the same parameters for phi and Ea0 write the same XML as one reversible
  rule, so they are still read as one. Pinned by five new columns of the
  `arrhenius_formula` BNG2-oracle model: no rule X; an unrelated rule X; and
  an Arrhenius rule X that differs from the mirror image in its rate
  constants, its operation, or its sites. Before the fix, main misses the
  first by 102 standard errors. Two more columns pin the lone `!+`, which
  the expansion prices exactly and which stays accepted.
- **A function settled ahead of a function it reads got a stale value
  (issue #111).** RM settles the function table whenever the state it
  reads moves, and it settled it in declaration order. BNG2 does not
  promise that is a dependency order: 2.9.3's `writeXML` moves only a
  function's direct references ahead of it, so a chain declared top down,
  `a() = b()`, `b() = 2*c()`, `c() = k`, is written as `b, a, c`. `b()`
  then read `c()` before `c()` was settled. With `0 -> B() a()` the rate
  was 0 at the start, nothing fired to re-settle it, and `B` never
  appeared; the reported `a` column still read 20. The same chain through
  local functions, `l1(x) = k*2*l2(x)`, `l2(x) = l3(x) + 1`,
  `l3(x) = A0(x)`, read `l3` at its global value instead of the
  molecule's and started about 50 times too fast. Results from 3.11.0 and
  earlier are wrong for any model whose XML lists a function ahead of one
  it reads. The table is now settled in dependency order, computed once
  per model. A cycle, a function reading itself included, has no value to
  settle to, so such a model is now refused with an error.
  `rm_driver --print-functions` output is byte-identical to `main` on all
  242 XMLs under `tests/` that predate this fix.
- **A table function indexed by a function crashed the process (issue
  #111).** A `TFUN` with `ctrName` naming a global function, such as
  `clock() = time()`, overflowed the stack on the first rate evaluation:
  settling the table evaluated the TFUN's counter, and the counter asked
  for the table to be settled first. The settle order above now puts each
  TFUN after its counter function, and the TFUN reads the counter's settled
  value. A `tfun()` index is not a reference BNG2 orders by at all, so a
  TFUN can come ahead of its counter in any BNG2 version. A counter that is
  itself a table with no expression used to read 0.
- **A function that read a table function got the bare table value.** For
  `f() = k*tfun(...)` the settled value of `f()` was the table value
  without the `k`, so a function reading `f()`, such as a rate law
  `kf*f()`, ran at the wrong rate, and the reported `f` column was wrong.
  A rule whose rate law is `f()` itself computed it correctly. The settled
  value is now the whole expression.
- **A rate law that read `reactant_N()` through a helper function never
  fired (issue #59).** RM binds the asking rule's reactant counts into the
  placeholder before it evaluates the rule's rate law, but only for that
  one evaluation. A rate law that reads the placeholder through another
  function, `2*g()` with `g() = reactant_1()*kf()`, read `g`'s settled
  value, computed with the placeholder at 0. The rate was 0 and the rule
  never fired, with no error or warning. A helper read by two rules held
  one rule's value: with `g()` as one rule's rate law and `3*g()` as
  another's, the second rule ran at the first rule's count. A TFUN whose
  counter reads the placeholder was not seen to read it at all. And
  `reactant_1() TotalRate`, which BNG2 writes with the placeholder itself
  as the rate function, read 0. Results from 3.11.0 and earlier are wrong
  for any model with one of these shapes. Each evaluation of such a rate
  law now re-evaluates the functions between it and the placeholder
  against its own rule's counts. A reported helper reads its value against
  the rule whose whole rate law it is, or else the first rule whose rate
  law reads it; a function no rule reads reports with the placeholder at
  0. A local rate law that reaches the placeholder through a helper is
  refused at load, as one that reads it directly already was.
  `rm_driver --print-functions` output is byte-identical to before this fix
  on all 245 XMLs under `tests/` that predate it, with and without
  `--ignore-unsupported`.

## [3.11.0] — 2026-10-13

### Changed

- **A run's seed state now sits at `t_start` (issue #98).** `run(ts)` with
  `ts.t_start > 0` used to start the clock at 0, simulate `[0, t_start]`,
  and record its first row at `t_start` from whatever that stretch left. A
  run asked for `[5, 7]` ran 7 time units, and its first row was not the
  seed state. This matched neither BNG's network `simulate`
  (`run_network -i t_start`, absolute time from the current state) nor
  `simulate_nf` (NFsim's clock from 0, elapsed time). Since #86 a rate
  that reads `time()` is integrated, so where the clock starts decides the
  answer. With `0 -> B() 100*time()` over `[5, 7]`, the mean of `B` over
  100 seeds was 1254 at t = 5 and 2455 at t = 7. It is now 0 and 1203,
  where the network's answer is 0 and 1200.

  The seed state now sits at `t_start` on the model's clock, as in BNG's
  network `simulate`. Sessions take the same origin from the new
  `initialize(seed, t_start = 0)`, which they could not do before:
  `initialize()` put the clock at 0, and `simulate()` refuses a `t_start`
  that disagrees with the session. `parameter_scan` starts each fresh point
  at `per_point.t_start`, and a carry-over chain (`reset_conc = false`,
  `bifurcate`) starts its first point there. With `t_start > 0`, a fresh
  point used to run `[0, t_end]` while a chain's first point ran
  `[0, t_end - t_start]`. `rm_driver --t-start` now does the same with or
  without `--save-state` / `--species`; its session path used to refuse a
  nonzero value.

  A run with `t_start = 0`, which is every corpus, reference and harness
  run, is unchanged: `rm_driver --print-functions` output is
  byte-identical to `main` on all 237 XMLs under `tests/`, two seeds
  each. `clock_origin_test` pins the means, the seed state on the first
  row, a session matching the one-shot run draw for draw, and both kinds
  of scan.

### Fixed

- **Arrhenius rates divided by an `RT` that BioNetGen does not apply, and a
  rule written in the unbinding direction took the wrong `phi` term (issue
  #107).** BioNetGen's network gives a rule with `Arrhenius(phi, Ea0)` the
  rate `exp(-(Ea0 + phi*dG))`, with `dG` the free-energy change of the
  reaction the rule writes. It gives the reverse half of a reversible rule
  `exp(-(Ea0 + (1-phi)*dG))`, with that half's own `dG`. There is no RT:
  energies are in units of RT. A model that works in kJ/mol divides by its
  own `RT` where it uses it, as BioNetGen's `Models2/energy_example1.bngl`
  does. RuleMonkey went wrong in two ways:

  - It divided every exponent by a parameter named `RT`, or by 2.478 if the
    model had none. A model with no `RT` ran with every energy divided by
    2.478, and a model written in BioNetGen's style was divided twice. Five
    corpus models use a parameter named `RT` for the total receptor count;
    none has an Arrhenius rule, but one that did would have divided its
    energies by that count.
  - It gave every rule that breaks a bond `(phi-1)` on the binding `dG`,
    the term for the reverse half of a reversible binding rule. A rule
    written in the unbinding direction, reversible or unidirectional, takes
    `phi` on its own `dG` in BioNetGen, and its reverse half takes `1-phi`.
    RuleMonkey swapped the two, which matters unless `phi = 0.5`.

  Each rule's rate is now BioNetGen's (`arrhenius_rate`), both as the
  number a run uses and as the expression `set_param` re-resolves, and a
  parameter named `RT` is an ordinary parameter. **Results change for every
  Arrhenius model that does not set `RT = 1`**, and for any rule written in
  the unbinding direction with `phi` other than 0.5. On
  `tests/bng_oracle/models/arrhenius_formula.bngl` (no `RT`, phi = 0.3)
  and `arrhenius_rt.bngl` (energies in kJ/mol over the model's own
  `RT = 2.5`), 1000 of each, mean of 24 seeds at t = 500 unless noted,
  BNG2's network against RuleMonkey before and after:

  | model | column | BNG2 | before | after |
  |---|---|---|---|---|
  | formula | `Rev_bound` | 715.7 | 922.2 | 716.6 |
  | formula | `Revu_bound`, t = 250 | 975.8 | 949.4 | 976.1 |
  | formula | `Bind_uni` | 333.3 | 999.8 | 334.0 |
  | formula | `Break_uni` | 606.5 | 0 | 609.2 |
  | formula | `Ctx_pair` | 368.6 | 494.6 | 368.4 |
  | formula | `Ctx_bare` | 142.2 | 470.0 | 139.0 |
  | rt | `Rev_bound` | 715.7 | 924.4 | 721.8 |
  | rt | `Break_uni` | 606.5 | 0 | 606.7 |

  `arrhenius_set_param_test` runs both models with a parameter overridden
  to the value it already has, which sends every rate through its
  expression, and scores them against the same references. The other 239
  XMLs under `tests/` are byte-identical to `main` at two seeds each.
  `product_split.bngl` drops the `RT = 1` it set to sidestep the old
  division, and matches `main`'s run of the old model byte for byte. The
  two feature-coverage Arrhenius models keep `RT = 1`, because NFsim, which
  generates their references, still divides by it (RuleWorld/nfsim#102).

- **With `DeleteMolecules`, a rule ignored the `+` and `.` between the
  molecules it names (issue #104), and other shapes escaped them too.**
  BNG2 applies all of a rule's operations, then splits the result into
  complexes. No complex may hold molecules of two product patterns, no
  product pattern may lie in two complexes, and only `DeleteMolecules`
  allows a complex holding none of the molecules the rule names.
  RuleMonkey tested the two ends of each deleted bond. That decides a rule
  only when each reactant pattern is held together by its own bonds, cut by
  them into at most two pieces, and loses no molecule out of its complex.
  Outside those shapes:

  - Under the keyword it tested nothing. `A(b!1).B(a!1,c!2).C(b!2) ->
    A(b) + C(b)` fired on a ring that keeps A and C together, and the same
    rule written `-> A(b).C(b)` fired on a chain that parts them.
  - Without the keyword it counted species. `Xk(c!1).Ck(x!1,y!2).Yk(c!2)
    -> Xk(c) + Yk(c)`, on a Ck that also holds an Ek where Xk and Yk are
    also bonded, leaves two species, as many as the rule has product
    patterns, but the wrong two. It fired.
  - `Ta(b!1,c!2).Tb(a!1).Tc(a!2) -> Ta(b,c) + Tb(a) + Tc(a)` cuts its
    pattern into three pieces. It fired where Tb and Tc stay bonded, and
    `-> Ta(b,c) + Tb(a).Tc(a)` fired where they come apart.
  - A molecule joined to its pattern only by `.` was not tested.

  The loader now decides per rule whether the per-bond checks are exact
  (`Rule::checks_product_split`). For the other rules the engine splits the
  post-reaction graph as BNG2 does (`products_split_as_written`, which
  replaces #97's species count). The `+` part follows `-bscb`, as for a
  deleted bond, except in a delete without the keyword, which NFsim refuses
  and which is tested in full, as before. On
  `tests/bng_oracle/models/product_split_full.bngl` (1000 of each,
  t = 500, mean of 24 seeds), BNG2's network against RuleMonkey before and
  after:

  | column | BNG2 | before | after |
  |---|---|---|---|
  | `Plus_ring` | 1000 | 606.3 | 1000 |
  | `Dot_chain` | 1000 | 604.3 | 1000 |
  | `Count_ring` | 1000 | 604.4 | 1000 |
  | `Three_ring` | 1000 | 606.7 | 1000 |
  | `Pair_chain` | 1000 | 607.0 | 1000 |
  | `Dotted_onP` | 1000 | 607.0 | 1000 |
  | `Dotted_held` | 1000 | 606.6 | 1000 |

  The other seven columns, each the same rule on a species it may fire on,
  agree before and after. Every corpus rule either took this path already
  (the no-keyword deletes in `species_delete`) or is one the per-bond
  checks decide. A build that ran both on every event of those rules found
  no disagreement in 15.3 million events across the 240 XMLs under
  `tests/`, 79,306 of them rejections. The other 238 XMLs are byte-identical
  to `main` at two seeds each. `rm_tlbr_rings` and
  `bench_blbr_rings_posner1995` run within 2% of `main` (17.71 s against
  17.76 s, and 3.50 s against 3.56 s, best of 3).

- **A rule fired although its right-hand side could never be true (issue
  #105).** `A(s~0) + B(a) -> A(s~1).B(a)` writes A and B in one complex,
  but they start in two and the rule bonds nothing. A molecule the rule
  creates and bonds to nothing is the same case. BNG2 generates no reaction
  for such a rule; RuleMonkey fired it. It fired the mirror image too,
  `A(s~0).B(t~0) -> A(s~1) + B(t~1)`, which writes two molecules of one
  complex apart and deletes nothing that could part them. The loader now
  finds both shapes from the rule's map and operations
  (`Rule::products_never_join`, `Rule::products_never_split`), and the
  engine holds such a rule at zero propensity. The mirror case is inert
  under `-bscb`, the default, which enforces the `+`; with `-no-bscb` it
  fires, as a deleted bond's would.

  The load reports each such rule as a warning, not an error. BNG2 accepts
  the model, and the rule has a definite meaning there, doing nothing, so
  RuleMonkey runs the model as BNG2 does instead of refusing what BNG2
  runs. The rule is almost surely a mistake, which is why it is reported.
  NFsim's fix for the same bug warns too. On
  `tests/bng_oracle/models/products_never_form.bngl` (1000 of each,
  t = 500, mean of 24 seeds):

  | column | BNG2 | before | after |
  |---|---|---|---|
  | `Join_on` | 0 | 334.3 | 0 |
  | `Bare_on` | 0 | 396.2 | 0 |
  | `Lone_on` | 0 | 390.7 | 0 |
  | `Apart_on` | 0 | 392.0 | 0 |

  The two controls agree before and after. `products_never_form_test`
  pins the warnings, their severity, and the `-no-bscb` case. No corpus
  model has either shape.

- **The `+` between product patterns was tested only for rules with one
  reactant pattern, one deleted bond at a time, and on every deleted bond
  (issue #102).** BNG2 applies all of a rule's operations, then rejects the
  reaction if one complex holds molecules the rule maps into different
  product patterns (`SpeciesGraph::splitConnectedComponents`), whatever
  the rule's molecularity. RuleMonkey got three things wrong:

  - It skipped the test for rules with two or more reactant patterns, so
    `A(b!1).B(a!1) + C(s) -> A(b) + B(a) + C(s)` broke the A-B bond of a
    pair also joined by a second bond.
  - It searched for another path with only the one bond removed, so
    `A(b!1,c!2).B(a!1,c!2) -> A(b,c) + B(a,c)`, which deletes both bonds
    of a ring, never fired.
  - It tested every deleted bond of a rule with several product patterns,
    so `C(s!3).A(b!1,d!3).B(a!1) -> C(s) + A(b,d).B(a)` never fired on a
    ring A.B. Its A-B bond keeps A and B in one product pattern.

  The loader now marks each `DeleteBond` whose two molecules the rule's map
  sends into different product patterns (`RuleOp::separates_products`).
  The engine checks those bonds after every bond the rule breaks or makes
  and every molecule it deletes. The cycle-free shortcut is kept, so a
  tree complex needs no search. On `tests/bng_oracle/models/product_split.bngl`
  (1000 of each, t = 500, mean of 24 seeds), BNG2's network against
  RuleMonkey before and after:

  | column | BNG2 | before | after |
  |---|---|---|---|
  | `Split2_ring` | 1000 | 608.5 | 1000 |
  | `Both_ring` | 606.5 | 1000 | 607.7 |
  | `Keep_ring` | 606.5 | 1000 | 607.9 |
  | `Swap2_ring` | 1000 | 720.1 | 1000 |
  | `Swap2_single` | 666.7 | 716.4 | 665.6 |

  The other six columns are controls, and they agree before and after.
  NFsim `-bscb` gets six of the eleven wrong, so the model is in the
  BNG2-oracle suite. Every other model under `tests/` is byte-identical to
  `main`, 237 XMLs at two seeds each. `rm_tlbr_rings`, the heaviest
  ring-unbinding model, runs within 1% of `main`.

- **`run()` accepted a window that ends before it starts.** `run({7, 5, n})`
  ran nothing and labelled one state with every sample time.
  `simulate()` and `parameter_scan` already refuse such a window, and
  `run()` now refuses it too. A failed `initialize()` now leaves no
  session active, rather than one that was never initialized.

- **A whole-species delete fired once per matching molecule, not once per
  species.** A rule that drops every molecule of a reactant pattern without
  the DeleteMolecules keyword deletes the species the pattern matched, and
  BNG2 makes that species the rule's reaction center
  (`RxnRule::find_reaction_center`), so every match into one species is one
  reaction. RM, like NFsim, anchored the delete at the pattern's first
  molecule and counted one instance per match of it. On 2000 copies at
  `k t = 0.5`, BNG2's network leaves 1213 of each of these; RM left about
  736 of the first four:

  | rule | species | RM before |
  |---|---|---|
  | `A() -> 0` | `A.A` | 2k |
  | `A(b!1).A(b!1) -> 0` | `A.A` | 2k |
  | `A() -> 0` | `A.B.A` | 2k |
  | `A().B() -> 0` | `A.B.A` | 2k |
  | `B().A() -> 0` | `A.B.A` | k |

  The last two rows are the #88 defect again: the same graph, two rates.
  NFsim gives the same wrong answers with or without `-cb` / `-bscb`. A
  whole-species delete is now counted per complex, through the tally
  context patterns use (issue #33), wherever its molecule type can share a
  complex; a type that is a monomer for the whole run has one match per
  complex already and keeps the cheaper per-molecule count, so the common
  `X() -> 0` degradation rule pays nothing. `add_species`, which can put a
  type into a complex the model never makes, refreshes that.

- **A partial delete without the keyword deleted the whole species.**
  BNG2 writes `DeleteMolecules="0"` on a molecule id when a rule drops some
  molecules of a pattern and keeps the rest (`C(x!1).D(x!1) -> D(x)`); only
  the dropped molecules go, and the reaction happens only if what is left
  forms exactly as many species as the rule has product patterns. RM read
  every `"0"` as "delete the whole species", so it took the D the rule
  keeps, and it fired where BNG2 does not (a C that also holds an E, or a
  bridge whose two ends are also bonded directly). Only the named molecules
  go now, and a draw that would leave the wrong number of species is a null
  event. NFsim refuses such a rule at load. No corpus model uses one.

  `tests/bng_oracle/models/species_delete.bngl` pins both against BNG2's
  network — NFsim cannot be the reference for either — and
  `species_delete_api_test` pins the `add_species` path. 186 of 190 corpus
  models are byte-identical; `r08`, `r24`, `r25` and `r26` delete molecules
  that can bind, so their deletes moved onto the per-complex count with the
  same counts (each complex holds one match) and a different draw stream.
  All four pass against NFsim.

- **A rule's rate depended on the order its reactant pattern listed
  molecules in (issue #88).** BNG2 counts one reaction per distinct
  placement of a rule's reaction center — the components whose state or
  bond it changes and the molecules it deletes — however the matches
  differ in untransformed context. RM seeded every reactant pattern on its
  first molecule, summed over seeds, and collapsed matches only on the
  seed's own changed components. So

  ```bngl
  L(r!1,r!2).R(l!1,s~0).R(l!2) -> L(r!1,r!2).R(l!1,s~1).R(l!2)  k
  ```

  fired at `2k` on an R linked through two L, once per L, while the same
  graph written R first fired at `k`. The same per-seed count went wrong
  in five more ways, all fixed here and all measured against BNG2's
  generated network:

  - a center spanning two molecules was collapsed on one of them, so an L
    between two R whose rule also changes the first R fired at `k`, not
    `2k`;
  - the collapse kept the first seed embedding of each group whether or
    not it reached a whole match, which left a rule written transformed
    first inert on an R whose first `l` led to a dead end;
  - the walk out of the seed committed to the first partner embedding,
    which left a rule inert when a symmetric partner's first way of
    filling the pattern dead-ended;
  - a `.`-joined context molecule with two copies in the complex
    (`F().E(s~0)`) and a deleted molecule with symmetric components
    (`A(b) -> 0 DeleteMolecules` on an `A(b,b)`) each counted 2x;
  - a per-molecule local function tagged on a molecule other than the
    first was evaluated at the first, where `R(l!1,s~0).L(r!1)%x` read
    its observable of L as 0 and never fired.

  Each reactant pattern is now seeded on its first molecule in the
  reaction center (on the tagged molecule when it carries a per-molecule
  tag) — NFsim, too, heads each reactant at a molecule the rule transforms
  — and its whole matches are collapsed on the whole center. The bimolecular and n-ary paths share
  the change. A rule that already lists a center molecule first keeps its
  seed, and its exact draw stream wherever the old count was right, except
  where a seed embedding reaches several whole matches through a
  `.`-joined molecule (the draw is now over center placements directly).

  In the corpora, the change is visible on `ensemble`: its Ste5
  dimerization, `Ste4(ste5!1).Ste5(ste5,ste4!1,loc~c) + Ste5(...).Ste4(...)`,
  lists Ste4 first, so its homodimer correction never saw the shared Ste5
  and the rule fired about 2x. Sixteen other corpus models list context
  first in some rule and change their draw stream; on a shared mid-run
  state their rule propensities are identical to main's. `rm_tlbr_rings`
  changes stream through the `.`-joined case. The other 171 of the 189
  corpus models are byte-identical. `tests/cpp/reaction_center_test`
  pins every case above with an exact binomial expectation, and
  `ft_reaction_center_seed` runs the issue's chemistry both ways round
  against NFsim.

- **An observable named `time` was never bound, so a bare `time` in a rate
  law read the clock instead (issue #87).** BNG2 rejects a *parameter*
  named `time` but accepts an observable of that name, and the bare word is
  then the observable while the call form `time()` is still the clock. RM
  entered the clock under `time`, let the observable overwrite that entry,
  and then skipped the name when binding, so the expression evaluator fell
  back to its built-in clock, silently. With `Molecules time A()` holding 5,
  `0 -> B() k*(time+1)` gave B(2) near 400 (`k*(t+1)` integrated) instead of
  1200. The observable is now bound like any other.

  The vendored bngsim expression layer is refreshed to bngsim `5eb6e91`,
  which carries lanl/bngsim#810: a model scalar named `time` is registered
  under a mangled key and `time()` stays the clock. Without it, binding the
  observable would have turned `time()` into the observable too. The
  refresh also brings bngsim's `rint` as BNG's `floor(x + 0.5)` (#771),
  `round` as C's `round` (#684), and `&&`/`||` rewritten after the symbol
  remap (#770); no model in RM's corpus uses any of them, and an embedded
  build already links the host bngsim's layer. Its dependency-collector
  change (#779) is in a call RM does not make.

  A parameter named `t` read the clock the same way. RM aliases a bare `t`
  to the clock, and the alias overwrote the parameter's entry; an observable
  or function named `t` already won. A model symbol named `t` now always
  takes the name.

- **A rate law that reads `time()` was held at its value from the last
  event, so one that is 0 at the start of a run never fired (issue #86).**
  The SSA drew each waiting time from the propensity at the last event and
  held it until the next one. That is exact only for a rate that cannot
  move without an event, and a rate that reads the clock can. At zero total
  propensity the loop took the state as absorbing and recorded the rest of
  the run unchanged:

  ```bngl
  begin functions
    f() = k*time()
  end functions
  begin reaction rules
    0 -> B() f()
  end reaction rules
  ```

  With `k = 100` this returned `B = 0` at t = 2 in every seed, against
  `k t²/2 = 200`. The zero was only the extreme case. A rate that is merely
  small when it is held draws a waiting time from that small value and
  outlasts the run, and a rate that passes through zero mid-run freezes near
  zero once an event lands there.

  RM now places the next event where the hazard integrated over time
  reaches the Exp(1) draw (the time-change theorem), using the same draw as
  before. The rest of the propensity is constant between events and is
  integrated exactly. The part that moves with the clock is sampled over
  error-controlled panels: five Gauss–Lobatto nodes, a quartic integral,
  and a step controlled against Simpson's rule. No panel is longer than a
  thousandth of the run. A rate that reads 0 at every node has no error to
  measure, and the cap is what stops a step from growing over a pulse. It
  bounds the miss rather than removing it. A pulse wider than about a third
  of a panel always gets a node. A narrower one can still fall between
  nodes, and then whether it is seen depends on the length of the run.
  This is the scheme bngsim's network SSA uses for the same job. A rule takes this
  path when its rate-law function chain reads `time`, directly, through
  another function, or as a TFUN counter. Local rates are included.
  Every other model runs the direct method exactly as before.

  Mean count at t = 2 over 100 seeds, one zero-order rule per model, so the
  count is Poisson with mean Λ(2):

  | rate | Λ(2) | before | after |
  |---|---:|---:|---:|
  | `100*time()` | 200 | 0 | 200.6 |
  | `100*time() + 0.1` | 200.2 | 30.6 | 200.7 |
  | `300*(time()-1)^2` | 200 | 145.7 | 200.6 |
  | `if(time()>1, 200, 0)` | 200 | 0 | 200.6 |
  | 20000 on (1, 1.01) | 200 | 0 | 200.6 |
  | TFUN over time, 0 → 200 | 200 | 0 | 200.6 |
  | local `kl*time()*Aobs(x)`, 5 A | 200 | 0 | 198.0 |

  Every shape with Λ(2) = 200 that draws the same random numbers reports
  the same count in every seed. That is all of them except the local rate,
  which also draws the instance. The count is then the number of partial
  sums of the draws below 200, which shows the integration holding in each
  realization, not just on average.

  Blast radius: only models whose rates read the clock change. Output was
  compared byte for byte against 3.10.1's engine on all 89
  feature-coverage models and the 141 corpus, reference and fixture
  models, two seeds each. The only differences were
  `edg_time_dependent_rate` and the new fixtures. On
  a 56 000-event binding model with a `sin(time())` forcing, wall time rose
  10%. A *local* rate that reads `time()` costs much more, about 10x per
  event on a 2 000-instance rule, because each node is a full rescan of the
  rule, as the per-event refresh of such a rule already was. No corpus
  model has that shape.

  Two adjacent defects are fixed with it:

  - A global function that reads `time()` now reports the sample's time in
    the `.gdat` / `Result::function_data` row. It used to report the time
    of the last event before the sample, so `clock() = time()` read 0 at
    every sample of a run that had not fired yet. Under the new loop it
    would have reported the *next* event's time, since the clock now
    reaches that event before the samples it passes are recorded.
  - Continuing a session in process and continuing it from `save_state` /
    `load_state` now agree with each other for such a model. In process,
    the next segment started from the rate the last event had left.
    `load_state` re-evaluates every rate at the saved time. Neither then
    reproduced an unsplit run when the calls were short against the
    waiting time, for any model, because the overshoot rollback reused the
    same draw. That was issue #89, fixed below.

  The feature-coverage reference for `edg_time_dependent_rate` was wrong
  as well, and is regenerated. BNG2 2.9.3's network ODE refreshes a
  function of `time()` only at output steps. On the model's 100-step grid
  that read A(50) = 6.2135, against the analytic 6.0278: 3% high, and
  17.70 on a 10-step grid. The old RM carried an error of the same sign and
  about the same size, so the two agreed. Against the corrected
  reference, over 400 seeds, the integral of `A_total` sits at z = +3.13
  before this change and −0.75 after. The harness now integrates that
  model's ODE on a grid 100x finer and keeps every 100th row
  (`ODE_OVERSAMPLE`), which reads 6.0319.

- **A session advanced in calls short against its waiting times all but
  stopped firing (issue #89).** Every `simulate()` / `step_to()` call ends
  on a waiting-time draw that lands past its `t_end`. RM rolled the RNG
  back to before that draw, so the next call drew the same Exp(1) value
  again and spent it from its own start. A value that has outlasted one
  call is already known to exceed the hazard over it, so spending it again
  is not a fresh draw. With a constant propensity the result is worse than
  a bias. Once the draw that straddles a boundary exceeds one call's worth
  of hazard, nothing fires, the propensity does not move, and the same
  value comes back at every later call, so the session stays frozen to the
  end.

  The draw is now spent, and the next call takes a fresh one. That is
  exact: the pool and the clock at `t_end` are the whole state, and the
  waiting time has no memory. It holds for a rate that reads `time()` as
  well, since the next search integrates the hazard from `t_end`.
  Continuing in process and continuing from `save_state` / `load_state`
  still agree bit for bit. The RNG is left past the spent draw, which is
  the state the file records, so both take the same next number.

  Mean count over 100 seeds, one zero-order rule per model, so the count
  is Poisson with a known mean however the run is cut:

  | rate, how the session is advanced | expected | before | after |
  |---|---:|---:|---:|
  | 1, one call to t = 100 | 100 | 101.5 | 101.5 |
  | 1, 100 `simulate()` calls of 1.0 | 100 | 1.82 | 101.1 |
  | 1, 1000 `simulate()` calls of 0.1 | 100 | 0.16 | 100.7 |
  | 1, 1000 `step_to()` calls of 0.1 | 100 | 0.16 | 100.7 |
  | `100*time()`, one call to t = 2 | 200 | 200.6 | 200.6 |
  | `100*time()`, 20 `simulate()` calls of 0.1 | 200 | 181.6 | 202.9 |
  | `100*time()`, 40 `step_to()` calls of 0.05 | 200 | 151.8 | 201.4 |
  | `100*time()`, 200 `simulate()` calls of 0.01 | 200 | 6.4 | 200.0 |

  For rate 1 in calls of 1.0, the fraction of calls that fire nothing
  should be e⁻¹ = 0.368. It was 0.988, and is now 0.364.

  Blast radius: every split run's trajectory changes from its first
  boundary on. That covers segmented `simulate()`, `step_to()`, a
  continuation through `save_state` / `load_state`, and `parameter_scan`
  with `reset_conc => 0` and `bifurcate`, which thread a chain through a
  state file. A one-shot run is byte-identical. On all 232
  feature-coverage, reference, oracle and fixture models, two seeds each,
  the output of `rm_driver --print-functions` matches `main` (093c4ec)
  byte for byte; 226 of them run, and the other 6 are refusal fixtures
  that refuse the same way. A `parameter_scan` with `reset_conc => 1` (the
  default) is byte-identical too. Where the calls are long against the
  waiting times only the random stream changes. `ft_continue` split at t =
  50, as its BNGL describes, reads AB(100) = 49.95 ± 0.26 before and 50.41
  ± 0.28 after, against 49.99 ± 0.27 in one call (200 seeds), and its
  first 50 time units and the join row are unchanged. `A_plus_A` chained
  over 20 points of 0.5 ends at AA = 249.6 before and 249.9 after, against
  250.0 in one call. A chain of short points was wrong before: over 100
  points of 0.01 it ended at AA = 56.6, against 206.7 after and 205.1 in
  one call.

  `save_load_test` asserted that a split run's final value equals an
  uninterrupted run's. That held only because the rollback kept the two
  aligned on the same draws, and it now compares the save/load
  continuation with the in-process one, sample for sample.

  The comment on `Result::event_count` said it counts the events "during
  this run". It counts the whole session, so a session advanced in several
  calls reports a running total and the events in one call are the
  difference of consecutive results. The comment now says so, and the new
  test pins it.

- **Carry-over scans running at the same time in separate processes
  shared one temp file (issue #92).** `parameter_scan` with
  `reset_conc => 0`, and every `bifurcate`, pass each point's final state
  to the next point by saving and reloading the session. That went through
  `rm_scan_<n>.rmstate` in the temp directory, and `n` came from a counter
  that restarts at 0 in every process, so two processes running chains at
  once wrote and read the same `rm_scan_0.rmstate`. Six concurrent
  `rm_scan` chains on `A_plus_A`, 300 points each, three times over: 17 of
  the 18 failed. Some read errors (`Cannot open state file`,
  `Invalid state file header`, `missing END marker`, `vector`), and some
  ran away; one was at 7.9 GB when killed. A load that does succeed can
  continue from the other process's pool, clock and RNG without a word, so
  even a clean exit proved nothing.

  The state now stays in memory, and a chain no longer touches the temp
  directory. The same 18 chains all finish and match an uncontended run
  byte for byte. Output is otherwise unchanged. `rm_scan` sweeps with
  `reset_conc` 0 and 1 and bifurcations on `A_plus_A`,
  `ft_nested_functions` and `zero_order_birth_model`, 20 seeds each, are
  byte-identical to before. So are the files `save_state` writes.

## [3.10.1] — 2026-08-25

### Fixed

- **A rate law reading a *multi-pattern* `Species` observable still
  full-walked the pool after every event (issue #81).** #80 let a
  `Species` observable that a rate law reads onto the incremental
  tracker, but `init_incremental_observables` admitted one only when it
  declared exactly a single pattern. A multi-pattern `Species` observable
  — `Molecules` has taken any number of patterns all along — kept falling
  through to `compute_rate_dependent_observables`, which walks every
  complex holding a molecule of the seed type, from scratch, once per
  pattern, after every SSA event:

  ```bngl
  begin observables
    Species Rtot  R(x~U), R(x~P), R(), S()
  end observables
  begin functions
    conv_rate() = kt*Rtot
  end functions
  begin reaction rules
    R(x~U) -> R(x~P)  kp
    R() -> P()        conv_rate()
  end reaction rules
  ```

  | seed `R` | before | after | `Molecules` twin |
  |---:|---:|---:|---:|
  | 2 500 | 1 067 us/event | 17.4 us/event | 13.7 us/event |
  | 5 000 | 1 979 us/event | 13.6 us/event | 15.6 us/event |
  | 10 000 | 3 502 us/event | 14.3 us/event | 9.9 us/event |
  | 30 000 | 9 615 us/event | 12.5 us/event | 9.5 us/event |
  | 100 000 | did not finish | 10.3 us/event | 8.1 us/event |

  Lifting the restriction was a semantics change rather than a gate
  change, which is why #80 left it. The full walk in
  `evaluate_observable` re-walks the pool once per pattern and adds one
  for every complex *that pattern* passes on its own, applying that
  pattern's quantity relation to that pattern's own complex-wide count.
  So a complex matched by two of an observable's patterns counts twice,
  and `Species Mixed A()>=3, B()==1` cannot be answered from one number
  per complex at all. The tracker kept exactly one — one tally, one
  verdict, one row of per-molecule contributions — so admitting these
  observables meant splitting those tables per pattern first.
  `obs_cx_match_count` and `obs_cx_passed` are now indexed
  `[observable][pattern]`, and a `Species` observable keeps its
  per-molecule contributions per pattern instead of summed across them
  (the sum is what a `Molecules` observable's value *is*, and what a
  `Species` observable cannot use).

  A one-pattern `Species` observable holds exactly what it held before;
  an n-pattern one holds n times as much, which is the cost of
  representing what the walk computes. Almost nothing in the tree pays
  it. The largest multi-pattern `Species` observables there are
  histograms — `Clusters EGFR()==1, ..., EGFR()==20` in
  `egfr_nf_iter5p12h10` and `example2_fit` — whose patterns are
  structurally unconstrained and which no rate law reads, so they stay
  off the tracker under the same rule that keeps `rm_tlbr_rings`'s 300
  `Size_N R()=N` observables off it. Their peak RSS is unmoved or lower
  over three runs each — `egfr_nf_iter5p12h10` 380.2-382.5 MB before and
  372.0-382.5 MB after, `example2_fit` 372.1-383.5 against 382.0-384.7,
  `rm_tlbr_rings` 9.8-9.9 MB against 8.6-8.8 MB. The one model in the
  tree that newly allocates is `edg_multi_pattern_obs`, whose
  `HetSpec A(s!+), B(a!+), C(a!+)` now holds three contribution rows over
  a 90-molecule arena — about 2 kB, and its peak RSS moves from
  3.2-3.3 MB to 3.3-3.4 MB. Across all 164 models the peak-RSS sweep
  moves by less than its own run-to-run spread, which reaches several
  percent on models that declare no `Species` observable at all.

  Admitting an observable also moves it off the per-sample full walk,
  which is a trade rather than a win, and `edg_multi_pattern_obs` scaled
  to a 90 000-molecule pool prices it: 5.96-7.35 s before against
  4.26-4.40 s after at the suite's 60 samples, and 3.64-3.96 s before
  against 4.15-4.33 s after at 2 samples. Tracking wins wherever the run
  is sampled at all, and loses a little where it is barely sampled —
  which is the same trade every non-trivial single-pattern `Species`
  observable has taken since the tracker learned about them.

  The trajectory is unchanged too: all 164 produce byte-identical output,
  and the whole tree runs clean under `kSpeciesIncrObsInvariant`, which
  re-derives every tracked observable from a full walk at every sample.
  `multi_pattern_species_obs_test` is the coverage that was missing. One
  arm runs the defect shape against a `Molecules`-observable twin that is
  exact on both trajectory and cost — 2369x on the pre-fix engine, 1.7x
  after. The other pins the per-pattern semantics on a seed whose answer
  is computable by hand: every seeded
  `A(s!1,t,b!3).A(s!2,t!1,b).A(s,t!2,b).B(a!3)` trimer satisfies both
  patterns of two different observables, so a tally merged across an
  observable's patterns reports half. It then re-checks every observable
  against a from-scratch walk after a polymerising run, with each
  rate-read observable paired against an unread twin — one served by the
  full walk at every sample, one tracked on the once-per-sample flush
  cadence over the same drained dead-complex side channel.

- **An observable pattern with no molecules in it segfaulted session
  build (found while fixing issue #81).** The incremental tracker keys
  every one of its tables off `pat.molecules[0]`, and nothing checked
  that a pattern had a `[0]`: an `<Observable>` carrying a `<Pattern>`
  whose `<ListOfMolecules>` is empty indexed an empty vector in the
  seeding walk and took the process down before the first sample.
  `evaluate_observable` has always skipped such a pattern, so the shape
  was never wrong, only unsurvivable. An observable that carries one is
  now left to the full walk entire, which skips the pattern and counts
  the rest. BNGL has no syntax for a pattern with nothing in it and BNG2
  will never write one, so only a host handing RuleMonkey XML directly
  reaches this; `empty_pattern_obs_model.xml` is that XML, and arm 3 of
  `multi_pattern_species_obs_test` runs it.

- **`Species` observables with several patterns were documented as taking
  the union of the matching species.** They do not, and never did — both
  observable types sum across their patterns, so a complex two patterns
  match is counted once per pattern. The NFsim reference for
  `edg_multi_pattern_obs` settles it: at t=0.5 it reports 11.4 bound B,
  11.6 bound C, 4.6 doubly-bound A and `HetSpec` 34.40, which is the sum
  11.4 + 11.4 + 11.6 and not the merge 11.4 + 11.6 - 4.6 = 18.40. Fixed
  in `docs/model_semantics.md` and in that fixture's own header, which
  had additionally called the double count a regression.

- **A rate law reading a `Species` observable full-walked the pool after
  every event (issue #79).** A `Species` observable is tracked
  incrementally, but the tracked value only settles when its dirty
  complexes are flushed, and that flush fired at sample time — far too
  late for a rate law that reads the value on the very next propensity
  recompute. So `init_incremental_observables` excluded any
  rate-dependent `Species` observable from the tracker outright and left
  it to `compute_rate_dependent_observables`, which walks every complex
  holding a molecule of the pattern's seed type, from scratch, after
  every SSA event.

  That made a one-rule model quadratic in its own seed population:

  ```bngl
  begin observables
    Species Rtot rho()
  end observables
  begin functions
    rate() = kt*Rtot
  end functions
  begin reaction rules
    rho() -> pi()  rate()
  end reaction rules
  ```

  | seed `rho` | before | after |
  |---:|---:|---:|
  | 10 000 | 88.9 us/event | 5.3 us/event |
  | 30 000 | 174.8 us/event | 3.3 us/event |
  | 100 000 | 559.0 us/event | 3.3 us/event |
  | 300 000 | did not finish | 3.6 us/event |

  The charge does not need the observable to move. A rate over a
  `Species` observable of an inert pool that no rule touches paid a flat
  ~650 us/event for a value that could not have changed — the per-event
  cost is the walk itself, sized by the observable's own pattern, which
  is why it tracked neither the arena nor the rule's instance count.

  Such an observable is now tracked like any other, with the dirty-cx
  flush also run after each event — and only for the observables a rate
  law actually reads, so an unrelated `Species` observable keeps its
  once-per-sample cadence rather than picking up the same per-event
  charge. Dead-complex bookkeeping stays global: the pool's side channel
  is drained, not copied, so every tracked `Species` observable takes the
  notification into its own dirty set before any of them is skipped.

  Per-event cost is now flat in population and level with NFsim, and the
  trajectory is unchanged — all 164 corpus, feature-coverage and
  BNG2-oracle models produce byte-identical output, since none of them
  happened to contain this shape. `dynamic_rate_species_obs_test` is the
  coverage that was missing: one arm runs the defect against a
  `Molecules`-observable twin that is exact on both trajectory and cost,
  the other pins the tracker's bookkeeping over a polymerising pool
  against a from-scratch walk.

## [3.10.0] — 2026-08-21

### Added

- **What a rule's per-molecule tables actually hold, measured across the
  three corpora (issue #71).** #72 narrowed the per-molecule row from 80
  bytes to 12 and left #71's other two directions — sizing the tables, and
  the Fenwick samplers, by what the rule can see rather than by the molecule
  arena — alone, for the reason the issue gives: both need a stable dense
  per-type slot in the pool, which is a design question with a known failure
  shape (#62 made type-index removal a swap-with-back, and #64 had to fix
  what that broke), and the case for paying for it is residency on real
  models rather than on a synthetic scale-up. That case was asserted, not
  measured. It is measured now, and it is a good deal stronger than the
  issue supposed.

  `rule_table_bytes` is the accounting: what each rule holds across
  `mol_data`, `mol_aux`, an n-ary rule's per-slot count tables and every
  Fenwick tree. The `[RM tables]` stderr block prints it per rule and per
  model at the end of a run, under its own `RM_PRINT_TABLES=1` gate rather
  than `RM_PRINT_TIMING`'s — the block walks each rule's seed-type
  populations, and `RM_PRINT_TIMING` is what the wall-clock harnesses set on
  every replicate, so a memory question would otherwise put its cost on a
  timing measurement. Rows *written*, not rows allocated: counting
  `capacity()` put several corpus models over 100% of their own peak RSS,
  the untouched tail of a geometrically grown vector being address space and
  not residency. So every number below is a floor.

  `harness/rule_table_footprint.py` sweeps all 189 models of
  `feature_coverage`, `corpus` and `nfsim_basicmodels` with it — one
  replicate each at the suite's canonical `(t_end, n_steps)` — pairing each
  model's footprint against the peak RSS of its own `rm_driver` process,
  taken from `os.wait4` so it is that run's number.

  Across all 189 the median share is 1.79%, which is the wrong number to
  read: 67 of them have arenas under 200 molecules, where the whole peak is
  a 3.2 MB process floor. Conditioned on size it inverts. Of the 26 models
  whose arena reaches 10 000 molecules the **median share is 48.6%**, and
  six are over 90%:

  | model | rules | arena | tables | peak RSS | share |
  |---|---:|---:|---:|---:|---:|
  | `tcr_gen27ind33` | 158 | 155 471 | 887.2 MB | 955.5 MB | **92.9%** |
  | `example4_fit` | 158 | 158 456 | 904.3 MB | 980.8 MB | 92.2% |
  | `tcr` | 158 | 67 042 | 387.2 MB | 425.7 MB | 91.0% |
  | `ensemble` | 232 | 101 231 | 780.8 MB | 948.9 MB | 82.3% |
  | `egfr_nf_iter5p12h10` | 26 | 302 009 | 294.9 MB | 387.6 MB | 76.1% |
  | `CaMKII_holo` | 77 | 10 893 | 28.1 MB | 54.7 MB | 51.5% |

  50 of the 189 are at or above 10% of peak and 15 at or above 50%. Per
  suite the medians are 14.9% (`corpus`), 2.3% (`nfsim_basicmodels`) and
  0.4% (`feature_coverage`), which tracks median arena size (4 500, 1 271,
  100). The unit cost is 44 bytes per (rule holding a table x arena row) at
  the median and 92 at the worst — 12 for the narrow row, 76 where the shape
  reads the wide half, plus 8 per row per Fenwick-sampled slot; samplers are
  24% of all the table bytes in the sweep. So the issue's "a dozen rules
  over a few million molecules spends gigabytes on tables that are mostly
  zeroes" is not the hypothetical it was labelled as: `ensemble` is 232
  rules over 101 231 molecules and spends 780 MB, and it is in the reference
  corpus.

  The block also reports `reach` — one past the highest live molecule id a
  rule can index, over its seed types — and `reach_bytes`, what the same
  tables would hold cut to it. That is the shortcut #71 names and warns does
  not generalize. Summed over the sweep it says the tables could be 59.2% of
  their size: half on the `tcr` family, 8.5% on `CaMKII_holo`, and 99.9% on
  `egfr_nf_iter5p12h10`, whose seed types span the arena.

  It is a bound on what a table needs, and **not** on what sizing it that
  way delivers, which was measured before this was written up. Building the
  tables at `reach` in the rescan is safe — every read bounds-checks or
  grows first, the audit #68 relied on — but it does not hold: the sweep
  re-run against it keeps 83.7% of the bytes, not 59.2%, and no peak RSS at
  all. `CaMKII_holo` keeps 100% of a table its rules can reach 8.5% of, in a
  0.3 s run. The reason is in `incremental_update`, which hands every rule
  every molecule an event touched and grows that rule's table to cover it
  **whatever its type**, so each table converges on the arena no matter what
  it was sized to. A molecule of a type neither slot seeds on scores zero on
  both counts forever; the row exists only because the loop made one.

  Sizing by reach *and* declining to materialize those rows does hold, tried
  as an experiment against the same sweep: `tcr` 387.2 -> 194.0 MB,
  `ensemble` 780.8 -> 491.5 MB, `CaMKII_holo` 28.1 -> 8.4 MB, `lat` 122.3 ->
  92.3 MB, and `egfr_nf_iter5p12h10` unmoved at 294.7 MB, which is what
  `reach` predicts for it. That is a change to the hot per-molecule loop
  with a hazard the naive form has — an id the pool has handed to a molecule
  of another type still owes its predecessor's count back to `a_total`, the
  failure shape #62 introduced and #64 fixed — so it is not in this PR.
  #71's directions 3 and 4 stay open with both numbers attached: what the
  tables cost, and what the cheap sizing does and does not buy.

  `rule_table_footprint_test` is the gate on the accounting, over three
  fixtures already in the tree: `pool_churn_model` for the narrow row, the
  wide row and a seedless rule that must hold no table at all (#68),
  `trimolecular_model` for an n-ary rule's per-slot count tables and the
  three Fenwick samplers its 400-molecule seed type earns, and
  `rule_table_shape_model` for one rule per wide-half group. Each rule's row
  width is pinned exactly, so a field added to either per-molecule struct
  fails it and says what it costs; the summary is checked against the
  per-rule detail it claims to sum. `docs/internals.md` gains the
  corresponding subsection under "Step 4 — the per-rule tables".

  Nothing outside the gated block changes: `feature_coverage` is 89/89
  against the vendored NFsim ensembles, and ctest is 47/47 release and ASan.

- **Load-time diagnostics for the two `MM(kcat,Km)` constructs where RM
  cannot reproduce BNG2 (issue #45).** BNG2.pl is the reference RM is written
  against, so both of these are divergences from it and both now say so at
  load. They are `Severity::Warn` rather than refusals because the constructs
  are idiomatic BNGL and refusing would put a large share of real MM models
  out of reach. What the warning buys is that the divergence is named at load
  instead of being discovered by diffing trajectories against BNG2.

  **A substrate pattern that can match more than one species.** BNG2's
  network expansion emits one MM reaction per matching *(substrate, enzyme)
  species pair*, each evaluating the law on that pair's own counts, while RM
  applies one law to the summed match counts. Measured: a two-species
  substrate in saturation runs at **2.00x** under BNG2 (product at t=40:
  783.9 against RM's 398.4), and a two-species **enzyme** with the enzyme in
  excess runs at **1.81x** (BNG2 82.11 against RM 45.26), the law being
  nonlinear in both counts. Both vanish where the law is linear. BNG2's own
  `checkSpeciesGraph` check covers the substrate only, so the enzyme axis is
  silent there; RM checks both slots. Matching BNG2 would need a live map
  from species canonical form to match count on each slot, maintained per
  event, which is the species-level bookkeeping a network-free engine exists
  to avoid, and it costs most on the very models that carry the construct. BNG2 warns
  about this at rule-read time via `checkSpeciesGraph(..., IsSpecies => 1)`
  but the warning dies in the XML, so RM recomputes the predicate: a pattern
  matches at most one species iff every molecule specifies every component
  its type declares, each with a definite state and a definite bond status.
  Validated against BNG2 2.9.3 on seven cases — complete patterns, a missing
  component, an unspecified state, `!+` and `!?` bonds, a stateless molecule
  type, a complete two-molecule complex — agreeing on all of them. This is
  not hypothetical: `CaMKII_holo` in the reference corpus has it, its
  `CaMKII(Y286~P)` substrate leaving six of seven components unspecified.

  `docs/model_semantics.md` gains the corresponding modelling note: MM
  reproduces BNG2 exactly when both reactant patterns pin one species each,
  and since MM exists to keep a generated network small and network-free
  never generates one, writing the mechanism out (`S + E <-> SE -> P + E`)
  is exact in both engines, needs no warning, and gets shared-enzyme
  competition right, which neither MM reading does.

  **A `symmetry_factor` that cannot be attributed.** It belongs to the
  reactant pattern the rule transforms (#37); when the rule transforms
  **both**, the scalar is a product of both patterns' factors and the XML is
  one number with no way to split it. RM applies it to the substrate, which
  reproduces BNG2 for the ordinary shape where the enzyme is a catalyst and
  anywhere the law is linear (the rate goes as `S*E` there), and runs up to
  2x fast against BNG2 in saturation if the symmetry was the enzyme slot's.
  Now named at load either way.

  The transformed/context derivation that #33 and #37 both read is now a
  single shared function (`reactant_pattern_transforms` in `model.hpp`)
  rather than one copy in the engine's `init_rule_states` and another in the
  loader; the engine's inline copy is replaced by a call to it. Behaviour is
  unchanged: all 88 feature-coverage models and all 71 nfsim-corpus models
  are byte-identical against the pre-change binary. `mm_diagnostics_test`
  pins both diagnostics on a fixture where each rule trips exactly one, with
  `mm_symmetry_model` (four MM rules, including #37's enzyme-slot arm whose
  factor *is* attributable) as the negative control.

- `tests/models/feature_coverage/ft_local_fcn_bimol.bngl` and
  `ft_local_fcn_bimol_sym.bngl`, plus the `local_fcn_bimol_test` ctest
  case, covering the two DOR1 shapes fixed below — a bimolecular rule
  with a local-function rate, and the same rule carrying BNG2's
  `symmetry_factor`. No existing corpus model used a local function on
  a bimolecular rule, which is why the gap survived three minor
  releases.

### Changed

- **1-WL color refinement runs as a worklist over the cells that can still
  split, cutting the representative election 2.6x on a 80-subunit catalyst
  and the `.species` sweep 1.7x (issue #56).** #53 left the election's cost
  almost entirely inside the refinement itself, recomputed from scratch on
  every edit of a tagged complex however small the edit was. Re-measured
  here by an early return placed between the two stages, the split is 0.04 s
  of graph building against 2.43 s of refinement on the 20-subunit probe:
  the bridge is 2% and the refinement is the rest.

  The textbook round recolors *every* vertex by (own color, sorted neighbor
  colors) and re-ranks the whole vertex set, which is `O(rounds × V log V)`
  — and a chain needs on the order of `O(n)` rounds for the colors to
  propagate in from its ends. Most of that work is provably empty. A round
  never merges two cells and never reorders them (the own color leads the
  signature, so a round splits each cell *internally* and orders the pieces
  among themselves), so a cell whose members all carry the same
  neighbor-color slice comes out whole, and it can only stop carrying the
  same slice when a cell holding one of their neighbors splits. A round
  therefore examines the cells marked by the previous round's splits —
  every cell, on the first round — and nothing else.

  This is a change of *which cells a round looks at*, not of the rounds. A
  cell's color while refining is now its start index in the partition array,
  which is order-preserving and leaves an untouched cell's color literally
  unchanged, so nothing is renumbered that was not split; one pass at the
  end recovers the dense `0..k-1` ranking. The output is the same coloring,
  which is what keeps every canonical label and every elected representative
  byte-for-byte what they were. Two small-case specializations ride along:
  degree 2 is the common case for a slice sort (a bonded-component vertex
  has exactly two edges by construction, and those vertices outnumber the
  molecules), and the two-member cell is what most of a refinement's
  trailing rounds are cutting.

  Election overhead against the same model with the election gated off,
  best of 5, `--preset release`, on #53's probe shape — a chain of
  `W(l,r,m~0~1)` carrying the tag on a pure-context slot, with a toggle rule
  editing the chain on essentially every event and `0*Mod(x)` keeping every
  instance priced the same. `t_end` is scaled as `400/n` so every column
  runs the same number of events:

  | chain | before | after | |
  |---|---:|---:|---:|
  | 5-subunit | 0.150 s | 0.140 s | 1.1x |
  | 10-subunit | 0.550 s | 0.340 s | 1.6x |
  | 20-subunit | 2.550 s | 1.430 s | 1.8x |
  | 40-subunit | 7.260 s | 3.420 s | 2.1x |
  | 80-subunit | 18.080 s | 6.900 s | **2.6x** |

  Which is the point: #53's fix scaled the wrong way (5.4x on a 5-subunit
  catalyst, 1.8x on a 20-subunit one) because it removed a per-call constant
  and left the per-vertex work alone. This one grows the other way, taking
  the measured exponent from `n^1.73` to `n^1.40`. The 5-subunit column
  barely moves and is expected not to: at 13 vertices there are three
  refinement rounds to skip work in.

  The `.species` batch sweep is the other consumer and the one with the
  large complexes. Output is byte-identical on `machine`, `ensemble`,
  `egfr_net`, `egfr_nf_iter5p12h10`, `bench_tlbr_yang2008`, `rm_tlbr_rings`
  and `tlbr`; the `tlbr` sweep (largest complex 2757 molecules) runs 356.4 s
  → 210.0 s, and the models whose complexes are small are unchanged inside
  noise. A differential harness over 10,032 generated complexes — random
  connected complexes up to 20 molecules, plus chains, rings, state-carrying
  chains and stars up to 129 molecules — puts `canonicalize().label`,
  `.mol_order`, `canonical_order()` and `canonical_order_fast()`
  byte-identical against the pre-change canonicalizer.

  `canonical_test` gains the two things that catch this going wrong. An
  under-refining worklist is silent — the individualization search still
  finds a correct canonical form, just a different one — so the assertion
  that catches it is `fast_path`, and the new `lr_chain` shapes are chains
  of `A(l,r)` up to 24 long, asymmetric (the reversal is not an
  automorphism, `l` and `r` being different names) but only one hop per
  round to prove it, plus 12-chains carrying per-molecule states. And the
  property test's fast-path / search / answered / declined counts are now
  pinned exactly rather than bounded, since that split is precisely what
  moves when refinement stops one round early. 37/37 ctest under release and
  under ASan+UBSan, 29/29 corpus guard tier, 88/88 feature coverage,
  `bng_oracle` green.

  Pinning those counts needed one adjacent fix, which CI found: the property
  generator drew through `std::uniform_int_distribution` and `std::shuffle`,
  and neither is portable. Same engine, same seed, three different samples —
  3927 complexes under libc++, 3919 under libstdc++, 3892 under the MSVC
  STL. The file already says a property test must be reproducible so a
  failure is re-runnable, and it was reproducible only across runs on one
  platform: a failure CI reports from Linux could not be re-run on a
  developer's mac. The generator draws through a hand-rolled `pick` and
  Fisher-Yates `shuffle_v` now, so every platform walks the same sample and
  the counts are a property of the canonicalizer rather than of the standard
  library. Building the new test against the pre-change canonicalizer gives
  the identical 3586 / 345 / 7788 / 74, which is what makes them a
  regression gate at all.

- **The canonical-representative election no longer builds a string, cutting
  its cost 5.4x where it is live (issue #53).** #52 prices a pure-context
  reactant slot carrying a per-molecule local function tag at the complex's
  canonically-first matching molecule. Getting that one permutation cost a
  `canonical::canonical_order` call per representative change, and that call
  went through the pure core built for the `.species` batch sweep: a
  `std::string` per molecule and per bonded component, interned through a
  `std::map`, on top of a fresh `ComplexGraph`, adjacency and refinement
  scratch every time — on the order of 50 heap allocations to answer with
  one integer.

  The canonicalizer now also takes integers. `RankedComplex` describes the
  same port graph with a dense rank in place of every name, `Workspace`
  holds the refinement buffers across calls, and `canonical_order_fast`
  answers from those with no allocation once warm. The ranks are not free
  integers — the refined colors, and so the ordering, depend on the *order*
  of the initial colors and not only on which vertices share one — so
  `rank_molecule_type_names` / `rank_component_names` / `rank_state_names`
  derive them from the names and are the single place that correspondence is
  written down. The three are not one rule: a color string writes a molecule
  type as `Type(` and a component as `name~`, and `~` outranks every
  character a BNGL identifier may hold while `(` is outranked by all of
  them, so a name that is a prefix of another sorts *before* it as a
  molecule type and *after* it as a component name.

  The engine builds a RankedComplex straight off the pool — `type_index`,
  `comp_type_index`, `state_index` and `bond_partner` are all already dense
  integers — into buffers the next election reuses. The rank tables are
  model-wide and built at the first rule that elects, so a model without the
  construct never builds them.

  Where refinement leaves two molecules genuinely interchangeable (a ring, a
  homo-oligomer) the canonical order is the one belonging to the
  lexicographically minimal *render*, so only the strings can pick it and
  the election falls back to the `ComplexGraph` path. That gate is
  deliberately weaker than a canonical leaf: individualization only ever
  splits color classes and refinement never reorders colors that already
  differ, so once the molecule colors are distinct no leaf the search could
  reach can reorder them. `canonical_order` uses the same relaxed gate now
  and skips the search entirely on a complex whose only residual symmetry is
  *within* a molecule — 277 of the 304 complexes the property test sends to
  the search.

  Measured on #53's probe (best of 5, `--preset release`), a tagged catalyst
  chain that a toggle rule edits on essentially every event, against the
  same model with the election gated off:

  | | 5-subunit catalyst | 20-subunit catalyst |
  |---|---:|---:|
  | no election | 0.079 s | 0.062 s |
  | before (`d9880f4`) | 0.286 s | 0.515 s |
  | after | 0.117 s | 0.316 s |
  | election overhead | 0.207 → 0.038 s (**5.4x**) | 0.453 → 0.254 s (1.8x) |

  What is left is the refinement itself. The engine → graph bridge is down
  from 23% of the added cost to 2–3%, and 97% of what remains is 1-WL
  refinement recomputed from scratch on every edit. The 20-subunit column is
  the honest one: allocation was never the whole cost on a large complex,
  and making the refinement itself cheaper — an incremental or cached order
  — is a different change with a different blast radius.

  The `.species` batch sweep, the canonicalizer's other consumer, got faster
  too, with unchanged output: both entry points now build the port graph
  into one shared reusable core with a flat edge list rather than a
  `vector<vector<int>>` per vertex, and refinement stops on a discrete
  partition instead of spending one more round proving it is stable.
  `.species` is byte-identical on `machine`, `ensemble`, `egfr_net`,
  `egfr_nf_iter5p12h10`, `bench_tlbr_yang2008`, `rm_tlbr_rings` and `tlbr`
  (whose largest complex is 2757 molecules); the `tlbr` sweep runs 282.8 s →
  243.8 s.

  `canonical_test` is what pins the two rankings together: every hand-built
  shape and every complex the property test generates also goes through
  `canonical_order_fast`, checked against `canonicalize().mol_order` — 7800
  answers and 54 declines — and the generator's alphabet gained the
  prefix-name and prefix-state shapes that are the only way the rankings
  could silently disagree. Dropping the `~` from `rank_component_names`
  fails 354 assertions, two of them in the deterministic hand-built cases.
  29/29 corpus guard tier, 88/88 feature coverage, 37/37 ctest under both
  release and ASan.

- **`ctest --preset asan` instruments the test executables too.** The
  sanitizer flags reached the library, the vendored expression object
  library and the two CLIs, but not `tests/`. libc++ emits container
  annotations only from instrumented code, so a test TU that hands a
  `std::vector` to the library to fill desynchronizes them, and ASan reports
  a container-overflow against an ordinary `resize` inside the library —
  the same failure mode the `rm_bngsim_expr` case already documents, one
  boundary further out. The flags are now applied directory-wide below the
  CLI targets, which also means the test harnesses' own code is sanitized
  for the first time. All 37 tests pass with it on.

- **The `TotalRate` keyword now warns at load, and is refused where RM and
  NFsim genuinely disagree.** BioNetGen does not implement TotalRate for network
  simulations — `RxnRule.pm` carries the TODO saying it is "currently
  implemented only for XML network-free output" — and `generate_network`
  duly writes the rate law into the `.net` as an ordinary rate constant, so
  the ODE integrates plain mass action and the observable crashes to zero
  where NFsim holds it flat. There is no BNG2 result to check a TotalRate
  model against.

  That leaves NFsim as the only implementation, and it disagrees with RM.
  NFsim expands a rule whose reactant pattern has interchangeable components
  into one independent reaction class per permutation (`_R1_sym1`,
  `_R1_sym2`, ...). For an ordinary rate law that is correct, since the
  matches partition across the classes and sum back; under TotalRate every
  class returns the *whole* total rate, so the rule runs at
  `rate x #{permutations whose reactant lists are all non-empty}`. Measured
  on `C(s) + D(t)`: **1.00x** with one free site, **2.02x** with two,
  **2.98x** with three, and 1.00x again when every C has the same slot
  pre-bound, since only one permutation is populated then. That factor counts
  NFsim's internal reaction classes rather than anything in the model — it is
  capped by the permutation count however many molecules exist, and steps down
  as classes empty. BNG2's network expansion writes the statistical factor per
  species and live (`3*_rateLaw1`, `2*_rateLaw1`, `_rateLaw1`), implying a
  third number again.

  All three disagree, so RM refuses **those** rules instead of silently
  picking a reading. The test is structural and deliberately conservative: a
  TotalRate rule is refused when any reactant pattern touches a component
  whose molecule type declares two or more of that name, which is what lets a
  pattern component land on more than one slot.

  Every other TotalRate rule warns and runs. RM reads the keyword the way
  BioNetGen documents it in `RateLaw.pm` ("If true, this ratelaw specifies the
  Total reaction rate") — the propensity is the rate law's value — and NFsim
  computes the same thing there, so the two agree. Measured on unimolecular,
  heterodimer, homodimer carrying `symmetry_factor="0.5"`, zero-order
  synthesis, and a rate law that is a function of an observable. The warning
  exists because nothing can check such a model against BioNetGen's own result.

  Refusing every TotalRate rule was considered and rejected once the blast
  radius was measured: it would take out six models from **NFsim's own
  validation suite** (`v21`–`v26`), `oscSystem` in RM's corpus suite, and
  around eleven curated RuleHub biology examples, every one of which RM runs
  in agreement with NFsim today (verified over 12 seeds each: `oscSystem`
  worst z = 1.04, `r21` z = 1.40). Neither the basicmodels suite nor
  `oscSystem` is reachable from `ctest` or the guard tier, so that breakage
  would not have surfaced in CI.

  `ft_total_rate` was rewritten along with this. The model it replaces fired
  four events over its whole run and could not tell TotalRate from anything
  else, and its header stated the semantics wrongly ("binding rate is exactly
  `k*[A]*[B]`" — TotalRate removes the counts entirely rather than merely
  suppressing site multiplicity). The new one fires 313 events across three
  arms whose closed forms separate TotalRate from mass action in both
  directions: two linear-decay arms where mass action is curved, and an
  observable-driven arm that is exponential where mass action would be
  hyperbolic. Every arm names its components distinctly, so it is the warned
  shape rather than the refused one, and it scores tz = 2.36 against a
  20-replicate NFsim ensemble.

### Fixed

- **The clang-tidy gate had been off, and said nothing about it.** Three
  independent faults, only one of which was visible:

  1. `.git/hooks/` was empty in a working clone — `pre-commit install` had
     never been run, so *no* hook fired on commit: not clang-tidy, not
     clang-format, not ruff, not the whitespace fixers. Nothing in the
     README said to install them.
  2. The hook was `language: system`, so it ran only for whoever happened
     to have an LLVM on `PATH`, and `scripts/clang-tidy-staged.sh` exited
     **0** when it found none. pre-commit prints nothing for a passing
     hook, so a machine with no clang-tidy reported a clean lint.
  3. Installing one by hand does not necessarily help: macOS SDK 26's
     libc++ headers use `__builtin_clzg` / `__builtin_ctzg`, which
     front-ends older than clang 19 lack, so clang-tidy 18 emits thousands
     of `clang-diagnostic-error`s out of `<algorithm>` and `<charconv>`
     and never reaches any RuleMonkey code.

  The hook now takes its binary from pre-commit — `language: python` with
  `additional_dependencies: ['clang-tidy==21.1.6']`, the same wheel family
  the clang-format hook already pins — so it cannot be missing or the
  wrong version, and no system LLVM is required. "Not found" is now a real
  fault and exits non-zero, and the script carries a front-end version
  floor that names the SDK mismatch instead of drowning in it. Both
  failure paths print `NOT LINTED` rather than a hint that scrolls past.
  The one remaining soft path is a missing
  `build/release/compile_commands.json`, which a fresh clone genuinely has
  until the first `cmake --preset release`; it too now says plainly that
  nothing was checked.

  With the gate actually running, clang-tidy 21.1.6 over all 44 C++
  translation units reports **seven** findings, all `misc-const-correctness`
  and none in code this repo has touched recently: six variables that can
  be declared `const` (three in `canonical_test`, one each in
  `seed_build_test` and `species_enumeration_test`, plus a `char*` pair in
  `simulator.cpp`) — fixed. The seventh is a false positive: the check
  wants `const char*` for `strtol`'s endptr, whose parameter is `char**`,
  so the suggested form does not compile; that site takes a targeted
  `NOLINT` with the reason, next to the `NOLINTBEGIN` it already carried
  for a different checker's false positive on the same lines.

  `pre-commit run --all-files` is now green on every hook. Verified
  end-to-end rather than by inspection: a planted `int* p = 0;` in
  `smoke_test.cpp` fails the hook on `modernize-use-nullptr`, and a
  clang-tidy 18 on `PATH` is refused by name instead of reporting the
  standard library as broken.

  The README gains a "Contributing setup" section, since the gate is only
  as real as the `pre-commit install` nobody was told to run. `.clang-tidy`
  loses a stale comment claiming `WarningsAsErrors` was intentionally
  empty — it has not been empty since the ratchet was flipped — and gains
  the front-end version floor.

  And a `clang_tidy` CI job now runs the gate somewhere it cannot be
  skipped, which is the durable half of this: a hook only runs in a clone
  where someone ran `pre-commit install`, and nothing notices when that has
  not happened. The job runs the *hook*, not its own clang-tidy invocation,
  so the version pin, the check list and the wrapper script are the same
  ones a developer gets locally rather than a second spelling that drifts.
  It configures without building — nothing in this tree is generated, so
  `cmake --preset release` alone produces the `compile_commands.json`
  clang-tidy reads — and is independent of the `build` job, since a broken
  build leg should not withhold lint feedback.

  The job runs only the clang-tidy hook. clang-format, ruff and the
  whitespace hooks sit in the same "runs only if installed" position and
  could be swept in by dropping the hook id from that step; that is left as
  a separate decision rather than taken here.

  It earned itself on the first run, with a finding no amount of local
  macOS linting could have produced: `bugprone-misplaced-widening-cast` on
  `static_cast<unsigned long long>(rej_sum + q.fc_total_matches)` in
  `engine_profile.hpp`. `uint64_t` is `unsigned long` on Linux, so the cast
  is a no-op applied after the addition and the check fires; on macOS the
  two types coincide and it does not. No defect either way — both operands
  are already 64-bit, so nothing can overflow ahead of the cast — but the
  widening now sits on an operand rather than the sum, which is what the
  check asks for and is honest about the `%llu` it feeds.

- **A rule's per-molecule table was sized by the whole molecule arena
  *and* by every field any rule shape could want, so a rule that reads two
  of eleven fields was charged for all of them (issue #71).** After #70,
  `init_rule_states` was a third of an `error.bngl` session build at
  `scale=100`, and five sixths of that third was allocating, zeroing and
  re-walking side tables — not matching. The tables cost resident memory on
  the same terms: 785 MB of a 1.69 GB peak on a model with two rules that
  build one.

  `PerMolRuleData` was 80 bytes: two embedding counts, a cache flag, a
  three-field shared-component split, four doubles of local-rate state, and
  two pure-context complex ids. It is now 12 bytes — the counts and the
  flag, which every rule reads — with the other nine fields moved to a
  `PerMolRuleAux` row in a second table a rule allocates only if its shape
  reads one. The predicate (`rule_needs_mol_aux`) is the union of what
  writes each group: two reactant slots for the shared-component split, a
  local rate law (including the FunctionProduct B side) for the four rate
  fields, a pure-context slot for the complex ids. A unimolecular,
  non-local rule with no pure-context slot — the shape this is about —
  allocates no second table at all, so its row goes 80 bytes to 12; a rule
  that does need one pays 76 across the two, and neither its build nor its
  event loop measurably moves.

  Both tables are indexed by mol_id and either the aux table is empty or it
  is *exactly* as long as the other, which is what `grow_mol_tables` is
  for: an aux table shorter than `mol_data` is an out-of-bounds read on the
  next event, not a wrong number. All 63 `mol_data` sites were audited onto
  one side or the other.

  The `cache_init` flag goes the same way — #71's cheapest item. It is now
  part of the value the rescan fills the table with, instead of a second
  full pass over the table writing one byte per 80-byte row afterwards. A
  full rescan is what validates every row, including the zero-valued
  defaults for molecules of types the rule cannot seed on, so the fill can
  carry the flag. The default in `PerMolRuleData` itself stays false, and
  the on-demand growth path still takes it: those rows are for molecules
  born since the rescan, which genuinely have not been computed.

  Measured on macOS arm64, release preset, `error.bngl` at `scale=100`
  (4 661 136 molecules, three rules, two of which build a table), `t_end=1`
  so the SSA loop is empty. Best of seven paired runs — the two binaries
  alternated so both saw the same machine, which had other work on it:

  | | before | after | |
  |---|---:|---:|---:|
  | `init_rule_states` | 0.385 s | 0.144 s | **2.7x** |
  | session build | 1.147 s | 0.886 s | 1.3x |
  | peak RSS | 1.74 GB | 1.10 GB | |

  Per rule, inside the phase, same seven paired runs:

  | | `delta()->0` | `I(N!1).I(N!1)->0` |
  |---|---:|---:|
  | seed-type population | 1.55e6 | 3.11e6 |
  | `mol_data` fill | 0.087 → 0.009 s | 0.081 → 0.009 s |
  | the embedding scan | 0.017 → 0.008 s | 0.051 → 0.032 s |
  | Fenwick init + fill | 0.031 → 0.031 s | 0.052 → 0.051 s |
  | `cache_init` tail pass | 0.032 s → gone | 0.021 s → gone |
  | total | 0.174 → 0.048 s | 0.213 → 0.099 s |

  The fill goes down by more than the 6.7x the row width alone predicts,
  and the embedding scan gets faster without being touched at all: writing
  one count into a 12-byte row touches a fraction of the cache lines an
  80-byte row does. The Fenwick column is flat, which is both expected —
  that code is untouched here — and a check on the harness. What is left of
  the phase is now mostly that Fenwick `init`, a 37 MB zeroing sized by the
  arena for a tree only ever updated at ids of one type. That is #71's
  fourth item, and it is left alone with the third for the reason the issue
  gives: both need a stable dense per-type slot in the pool, which is a
  design question and should be measured before it is attempted.

  Where it bites hardest is the shape #71 sharpened it to — the same model
  plus four molecule types seeded with one molecule each and one
  unimolecular rule apiece. Rules that between them can see four molecules:

  | | before | after | |
  |---|---:|---:|---:|
  | `init_rule_states` | 0.908 s | 0.206 s | **4.4x** |
  | session build | 1.682 s | 0.986 s | 1.7x |
  | peak RSS | 3.12 GB | 1.33 GB | |

  Nothing regresses for the shapes that do carry an aux row. On
  `A(b) + B(a) <-> A(b!1).B(a!1)` with 2e6 of each, peak RSS goes 1.40 GB
  to 1.06 GB — the forward rule saves 4 bytes a row, and the unbinding
  rule, which is unimolecular, saves 68 — and session build is 3.92 s
  against 3.99 s, best of three. If that 2% is real rather than noise it is
  the second `assign` on a row that only got 4 bytes narrower, which is
  what an aux-carrying rule trades for the arithmetic above. Three
  feature-coverage stress models run to a 20 000-unit horizon are unchanged
  within 1% (13.47/8.36/10.37 s against 13.02/8.44/10.41 s), which is the
  event-loop check: the aux row costs one predicate test and one more
  indexed table per updated molecule.

  `rule_table_shape_test` is the new gate: one rule of each aux group plus
  one of the no-aux shape in a single pool, every reacting molecule made by
  a maker rule so each arm is priced on rows created after the session
  build sized the tables. Structural assertions are exact; the four arm
  means are 4-sigma bands against analytic references (the CME steady state
  for the homodimer, plain exponential survivor counts for the rest), so
  each arm is priced rather than merely observed. Deleting the aux-table
  growth segfaults it. `docs/internals.md` gains a "Step 4 — the per-rule
  tables" section covering the two-table invariant.

  ctest 46/46 release and ASan; feature_coverage 89/89 and basicmodels
  29/29 against the vendored NFsim ensembles.

- **`init_species` re-resolved every seed species once per copy, and grew
  the pool by doubling while it did (issue #67).** After #65, session
  build was two thirds of an `error.bngl` replicate's setup and two
  thirds of *that* was `init_species` — populating the pool from the seed
  species, at a flat ~330 ns per molecule, before any matching,
  propensity or observable work happens. It is now ~110 ns per molecule:
  at `scale=100` (4.66e6 molecules) `init_species` takes 0.52 s where it
  took 1.55 s, session build 1.12 s against 2.05 s, a full `t_end=2400`
  replicate 8.6 s against 10.3 s, and peak RSS 1.93 GB against 2.23 GB —
  for a byte-identical `.gdat`.

  Three things, none of which changes what the pool ends up holding.

  **The per-copy work did not depend on the copy.** For each of the
  `count` copies of a seed species, the walk rebuilt the species-XML
  component index → molecule-type component index mapping — a
  `std::unordered_map<std::string, int>` keyed by component name, built
  and thrown away once per molecule — re-ran the state-name lookups
  through it, re-resolved the bond endpoints against it, and allocated
  two scratch vectors. All of that is a function of the `SpeciesInit` and
  the model alone. Each seed species is now resolved once into a
  `SeedTemplate` and the copies are stamped out from it; on
  `I(N!1).I(N!1)` at 1.55e6 copies, the old shape meant 3.1e6 name-keyed
  hash maps built and destroyed.

  **Nothing was reserved.** `molecules_`, `components_`, `comp_to_mol_`,
  the per-type indices, the complex map and the move side-channel all
  grew by doubling through the whole walk, from totals the first pass now
  knows before the second starts. `molecules_` is the expensive one —
  each element carries a `comp_ids` vector, so every reallocation moves
  4.7e6 of them. `AgentPool::reserve_for_seed` is a capacity hint and
  nothing more: a total that is short, or that does not fit the `int` the
  pool addresses molecules with, costs only the growth it failed to
  pre-empt. The complex map is sized by the complexes the seed *leaves*
  rather than the one-per-molecule the walk creates before its bonds
  merge them, since a hash map never gives a bucket array back.

  **A newborn complex marked itself dirty.** `add_molecule` inserted the
  complex it had just created into `cxs_dirty_`, the canonical-label
  cache's invalidation set — one hash insert per molecule, which left the
  set holding every complex in the model. It was information-free the
  whole time, by the set's own documented contract: complex ids come from
  a counter that never recycles, so a just-born complex cannot have a
  cache entry, and `cached_label_of` already treats an absent id as
  dirty. Every mutator that edits an *existing* complex still marks.
  `cx_edits_` is a different question — its reader has to see the birth
  rather than ask whether an edit is outstanding — so that one still gets
  the id.

  Verified byte-identical against a build of the parent commit: every
  `.gdat` over the 187 model XMLs in `tests/reference/nfsim`,
  `tests/models/feature_coverage` and `tests/cpp`, and every
  `--species` census over the 160 of them that produce one.

  `seed_build_test` pins the seed walk itself. Its model's seed species
  list their components out of the molecule type's declaration order —
  which BNG2's `writeXML` normalizes away, so the XML is hand-edited on
  top of BNG2's output and the test refuses to run if that ordering is
  ever regenerated out of it. Every count it makes is a hand-derived
  integer, and each of the three ways the hoist could go wrong (a bond
  endpoint resolved without the mapping, duplicate component names
  collapsed onto one slot, the states applied to the first copy only) was
  introduced on purpose and confirmed to fail it. Its last arm runs past
  the seed, where `kCanonicalCacheSelfCheck` (Debug and ASan) covers the
  dropped dirty mark; deleting a mark that *is* needed was likewise
  confirmed to abort there.

  What remains of the issue is its last direction: `complex_members_` is
  a hash map to a heap-allocated vector per complex, the overwhelming
  majority of them singletons, and it is now most of what `init_species`
  still spends. That one changes `AgentPool`'s representation rather than
  one loop — the pool is read from the matching layer, the propensity
  layer, the observable tracker, save/load and species enumeration — so
  it stays open.

- **The `basicmodels` parity suite could not run from a clean clone: its
  reference manifest gated on gitignored files (issue #63).**
  `MANIFEST.tsv` is bootstrapped by walking the live reference tree, and
  the machine that bootstrapped `tests/reference/basicmodels/` still held
  the `replicates/` scratch its ensembles had been aggregated from — so
  2900 of that manifest's 3018 rows named per-rep `.gdat` files that
  `.gitignore` (`tests/reference/*/replicates/`) keeps out of the
  repository. Verification hard-fails on a missing file, so
  `harness/basicmodels.py` refused to start anywhere those had not been
  generated locally, over files no verdict reads: the comparison opens the
  aggregated `ensemble/*.{mean,std,tint}.tsv`, which are vendored, and
  `PROVENANCE.md` describes `replicates/` as scratch in the same breath as
  writing it. Regenerating was not a way out either — that path re-runs
  NFsim 100 times per model against a locally patched NFsim build that is
  not vendored. The suite is the manual gate for 29 curated models and
  (like `oscSystem`) is not reachable from `ctest`, so an engine change
  that moves every trajectory had nothing to check itself against.

  The manifest now covers the vendored artifacts and only those, which is
  what the corpus manifest next to it already did: the tree walk prunes
  `replicates/` and OS noise (`.DS_Store`, `Thumbs.db`) on both write and
  verify, so one manifest serves a clean clone and a machine holding a
  freshly regenerated ensemble alike. The second case used to fail the
  other way — as `untracked file in reference tree` — which is why the
  fix has to be symmetric rather than a one-off row deletion. The
  basicmodels manifest is rewritten accordingly, dropping 2900 rows and
  keeping 118. Every hash it keeps is byte-identical to the one it
  carried, bar `PROVENANCE.md`'s — edited here to state the coverage rule
  next to the `replicates/` line that already called them gitignored — so
  no reference data changed. `harness/basicmodels.py` then runs all 29
  models green from a tree with no `replicates/` in it.

  Four smaller defects in the same helper — three on the path anyone
  hitting a manifest problem walks, the fourth caught by the new test on
  CI's Windows leg:

  - Rows reaching outside that coverage are now one diagnostic naming the
    count and the first path, rather than one `missing reference file`
    line per file. The failure in #63 printed 2900 of them and pushed the
    line saying what to do about it off the screen; the list is capped at
    20 with an `… and N more` tail for the same reason.
  - The abort's regeneration hint named `--generate-refs` /
    `--force-refs` regardless of who called it. `benchmark_full.py` (and so
    `basicmodels.py`) accepts neither — it takes `--no-verify-manifest
    --write-manifest` — so the one line telling you how to fix the tree
    named flags that would have errored. Each caller now supplies its own.
  - Manifest paths are written `/`-separated on every platform.
    `os.path.relpath` yields backslashes on Windows, and while the
    existence check tolerates either, the untracked-file check compares
    the two spellings directly: a manifest written on Windows would have
    reported every file in the tree as untracked. Latent until now
    because nothing in the build verified a manifest.
  - The `# root` header line was `os.path.relpath(ref_root)` — relative
    to the working directory rather than to the repository, which the
    format comment claimed and which is what the committed manifests
    actually hold. So the line moved with wherever the harness was
    invoked from, and on Windows, writing a manifest for a tree on
    another drive than the CWD raised `ValueError: path is on mount 'C:',
    start on mount 'D:'` and took the writer down with it. Now
    repo-relative, falling back to an absolute path for a tree outside
    the repository. The line is cosmetic — `read_manifest` skips comments
    — but nothing else in `write_manifest` could fail, so it was the
    whole failure.

  Windows checkouts could never have passed the gate at all, and this is
  the first change that would have noticed: Git for Windows converts text
  files to CRLF on checkout, so every `.tsv` and `.xml` under a reference
  root hashes differently there — CI's Windows leg reported 306 of 306
  `feature_coverage` files as drifted, against a tree that is pristine
  (the live hash it printed is exactly the CRLF rewrite of the committed
  bytes). A new `.gitattributes` marks the hashed trees `-text`, so their
  bytes survive a checkout unchanged everywhere. `-text` rather than
  `text eol=lf`: normalising on the way in as well would mean a reference
  regenerated on Windows — Python text mode writes CRLF — is committed as
  something other than what its author hashed, and the manifest would
  fault on the next fresh checkout.

  `ctest` gains `ref_manifest_test` (`tests/harness/test_ref_manifest.py`,
  stdlib-only, no `rm_driver`), which pins the coverage rule on a
  synthetic tree and verifies every committed `MANIFEST.tsv` against the
  tree beside it. On CI that checkout is a clean clone, so a manifest that
  reaches outside its coverage now fails the build on all three OS legs
  instead of surfacing when someone reaches for a parity suite.

- **A rule with no reactant pattern to seed on still got a per-molecule
  table, one 80-byte entry per molecule in the pool, that nothing ever
  read (issue #67).** `rescan_all_molecules_for_rule` sized and zeroed
  `rs.mol_data` before deciding whether the rule had a seed molecule at
  all, so a zero-order synthesis (`0 -> X()`) took the allocation and the
  373 MB of zeroing on a 4.7e6-molecule pool, then returned from the
  early-out below it without ever indexing the table. The n-ary early-out
  a few lines above already returned without building `mol_data`, on the
  same reasoning; this extends that to the seedless case, and clears the
  table rather than leaving it sized.

  Every indexed read of `mol_data` elsewhere either bounds-checks against
  its size or resizes first, so an empty table gives the same "no entry
  for this molecule" answer a zeroed one gave.

  The cost is per rule of that shape and per session build, so it shows
  up mainly as resident memory. On `error.bngl` at 4.7e6 molecules, whose
  one such rule is `0 -> tim()`:

  | | peak RSS | session build |
  |---|---:|---:|
  | before | 2.21 GB | 2.26–2.39 s |
  | after  | 1.88 GB | 2.16–2.26 s |

  and on the same model with four more zero-order rules added:

  | | peak RSS | session build |
  |---|---:|---:|
  | before | 3.46 GB | 2.67–2.72 s |
  | after  | 1.91 GB | 2.14–2.20 s |

  — i.e. the added rules now cost essentially nothing, where each one
  used to cost 373 MB and about 0.09 s.

  `pool_churn_test`'s synthesis arm is the regression guard: its
  `0 -> W()` rule is exactly this shape, and the test pins the population
  a molecule limit stops it at to an exact integer. That arm now also
  prices the rule — a ±6 sd band on its Poisson yield — rather than only
  observing that it fired, since a seedless rule's propensity has nothing
  to come from but its rate.

- **Session build counted every tracked observable twice, and seeded it the
  slow way both times (issue #65).** With the per-event costs from #62
  gone, `Engine::initialize()` was what a run spent most of its wall
  clock on: 14.0 s of a 22.0 s replicate of `error.bngl` at 4.7e6
  molecules, against 8.1 s for the SSA loop it was setting up. It is now
  2.7 s, and the replicate is 9.9 s.

  **The observable walk and the tracker's tables were computed
  independently.** `initialize()` ran `compute_observables()` — a
  from-scratch walk of every observable — and then
  `init_incremental_observables()`, which recomputed the same
  per-molecule embedding counts to seed `obs_mol_contrib`. On
  `Species Initiator_I2_SSA I(N!1).I(N!1)` over 3.1e6 `I` molecules that
  is 3.1e6 multi-molecule embedding counts, done twice. The second
  computation subsumes the first: the contribs are the walk's
  per-molecule terms and the per-complex pass flags are its per-complex
  verdicts. The tracker now runs first and settles `obs_values` out of
  its own tables (`seed_tracked_obs_values`), and the walk that follows
  skips every observable the tracker keeps.

  **Seeding took the generic matcher where the per-event path takes
  shortcuts.** `incremental_update_observables` computes a molecule's
  contribution through a dispatch — a structurally unconstrained pattern
  (`T()`) contributes one per molecule of its type with no matching at
  all, a 2-molecule/1-bond pattern goes through the
  `count_2mol_1bond_fc` specialization, and only what is left falls to
  the generic BFS. The seeding loop called the generic BFS
  unconditionally, including for patterns whose `FastMatchSlot` had been
  built a few lines above it in the same function. The generic path
  allocates per call — `bond_infos`, a vector-of-vectors adjacency, a
  `std::function` closure per seed embedding, and inside
  `count_embeddings_single` a `std::vector<bool>` and a vector-of-vectors
  of candidates — and the init profile was about half allocator traffic
  as a result. Both callers now share one `tracked_obs_contrib`, so
  seeding gets the shortcuts and the two can no longer answer
  differently.

  The Species per-complex seeding also deduped complexes with a fresh
  `std::unordered_set<int>` — the same thing #62 replaced in
  `evaluate_observable`, in the other copy of that walk. It now uses the
  same generation stamp.

  Measured on `error.bngl` at `scale=100`, `t_end=2400, n_steps=240`, for
  a byte-identical `.gdat`:

  | | session build | SSA loop | process wall |
  |---|---:|---:|---:|
  | before | 14.0 s | 8.1 s | 22.0 s |
  | after  |  2.7 s | 7.2 s |  9.9 s |

  Session build against system size, `initialize()` alone:

  | population (`I20`) | before | after |
  |-------------------:|-------:|------:|
  |             1.55e4 | 0.083 s | 0.024 s |
  |             1.55e5 | 0.862 s | 0.212 s |
  |             4.66e5 | 2.753 s | 0.676 s |
  |             9.32e5 | 7.221 s | 1.299 s |
  |             1.55e6 | 14.186 s | 2.369 s |

  Still linear in population, which it has to be — the tracker's tables
  are per-molecule — so this is the constant, not the exponent. The SSA
  loop comes out about 11% faster too, reproducibly across runs; the
  likely reason is that build no longer leaves the allocator holding
  hundreds of millions of freed small blocks, but that was not chased
  further.

  What the seeded values are now rests on an equality rather than on a
  second measurement, so it is checked both ways.
  `kLocalObsTrackInvariant` (Debug and ASan builds, the gate that already
  covers the contrib table's other fast-path read) re-derives every
  tracked observable from scratch at init and aborts on a mismatch;
  `init_obs_seed_test` pins the seeded values in Release, against
  hand-computed counts over the model's seed species and against a
  from-scratch walk of the identical initial pool.

- **A three-rule model could not finish one replicate in eleven hours,
  because per-event cost grew with the molecule population (issue #62).**
  `error.bngl` is three rules over 4.7e6 molecules, every rate law a
  constant, and NFsim's per-event cost on it is flat at 5–7 µs from
  1.5e4 molecules to 9.3e5. RuleMonkey's was 53 µs/event at the small
  end and 2798 µs/event at 100x the population — the two engines
  executing essentially the same number of events, so the growth was
  pure per-event cost. None of it was in the matching or propensity code
  the model's shape would point at (the issue's own triage note flags
  `percx_resum_rates`, which this model never reaches: its rate laws are
  all constants, so the local-rate path never engages). Three pool walks
  were responsible; each is now an O(1) side table.

  **Removing a molecule from its type index was O(population of that
  type).** `AgentPool::delete_molecule` erased the id from
  `type_mol_index_[type]` with an order-preserving `std::remove` — a
  linear scan over every live molecule of that type, plus the shift,
  charged on every deletion. It was 59% of a sampled profile of the SSA
  loop at 2.8e6 molecules, and it is not a niche path: any rule that degrades,
  dissociates into nothing, or changes a molecule's type deletes. The
  list's order carries no meaning — `molecules_of_type` consumers scan it
  whole or sample from it by weight, and the Fenwick samplers key on
  molecule id rather than on position — so removal is now a
  swap-with-back through a `type_mol_pos_` side table. On the reproducer
  at `t_end=60` this alone took the SSA loop from 32.6 s to 2.6 s.

  **The `-gml` molecule limit re-counted the whole pool on every event.**
  The limit check called `active_molecule_count()`, which scanned
  `molecules_` for `.active`. A cap that cannot possibly bind therefore
  cost exactly what a binding one would, per event, forever.
  `error.bngl` declares `gml=>2.147e9` — an eyeballed `INT_MAX`, i.e.
  "no limit" — over 4.7e6 molecules: measured, that cap cost 104.6 s
  against 32.3 s for the identical run with no cap at all, and it now
  costs nothing measurable (1.05 s against 1.23 s, inside run-to-run
  spread). The three models in a 210-model NFsim-parity sweep that could
  not produce a RuleMonkey replicate are exactly the three declaring
  `gml >= 1e9`. The count is now a tally maintained by `add_molecule` /
  `delete_molecule`.

  **A Species observable outside the incremental tracker rebuilt a hash
  set of every complex, at every sample.** The full walk deduped
  complexes by inserting each complex id into a fresh
  `std::unordered_set<int>` — one node allocated per complex, per
  observable, per sample time — and then copied each complex's member
  vector by value to walk it (`auto` where the accessor returns a
  reference). Species observables whose pattern is a bare `T()` are
  deliberately excluded from per-event tracking, because a model like
  `rm_tlbr_rings` declares 300 of them and tracking all 300 costs more
  than the walk; that trade assumed the walk was cheap, which it was not
  at 1.5e6 complexes. Dedupe is now a generation stamp on the member
  molecules — molecule ids are dense, so no hashing is needed — the
  member list is taken by reference, and a molecule with no bonded
  component skips the complex lookup entirely, since it is alone in its
  complex by definition. Sample-time cost on the reproducer fell 6.4x.

  Measured end to end on `error.bngl` at its own `scale=100`, on one
  machine, at the model's own `t_end=2400, n_steps=240` horizon: the SSA
  loop goes from 1223 s to 9.9 s, and the whole `rm_driver` invocation
  from 1239 s to 25.4 s, for a byte-identical `.gdat`. (The reporter saw
  more than eleven hours where this machine takes twenty minutes; at
  `t_end=60` the two agree to within a percent, so the difference is in
  the horizon or the host, not in the effect.) Per-event cost across
  system size, SSA-loop wall over `events=`, at `t_end=60` (the population
  column is the model's own `I20`, as in the issue's table; the pool
  holds three molecules per unit of it):

  | population (`I20`) | before (µs/event) | after (µs/event) |
  |-------------------:|------------------:|-----------------:|
  |             1.55e4 |                53 |             10.6 |
  |             1.55e5 |               243 |             17.2 |
  |             4.66e5 |               839 |             38.4 |
  |             9.32e5 |              1664 |             65.3 |
  |             1.55e6 |              2798 |             86.8 |

  The remaining growth at this horizon is the fixed per-run cost — first
  touch of the pool's pages, and seven whole-pool sample points — spread
  over few events; at the real horizon the same configuration runs at
  22.8 µs/event.

  Two O(1) checks guard the new tables on every deletion under
  `kPoolIndexSelfCheck` (compiled in for Debug and ASan, out of Release,
  like the canonical-cache and local-observable self-checks): the
  recorded type-index position against the type list's own contents, and
  the live tally against `molecules_` minus the free-id list.

- **A run stopped by a molecule limit reported its last sample rows one
  event behind the pool they described (issue #62).** The limit check sat
  before the observable refresh, and the breaching event is not rolled
  back, so the trailing sample rows — written after the SSA loop exits —
  carried pre-event values for every incrementally tracked observable
  while the untracked ones, which full-walk the live pool at sample time,
  carried post-event values. The same row disagreed with itself, and with
  `get_molecule_count()` on the session left behind. The check now runs
  after the refresh; the cost is one event's worth of propensity update
  that is then discarded.

- **A rate law built on `reactant_N()` had a propensity of zero, so the rule
  never fired and the run finished with no events at all (issue #59).** A
  BNGL model that wants the match count of a rule's Nth reactant pattern
  inside that rule's own rate law declares an empty function by that name
  and writes it into the rate expression:

  ```
  begin functions
     reactant_1()
     reactant_2()
     NucF()=if(Dimer<1,kNuc,0)
  end functions
  A(b) + A(b) -> A(b!1).A(b!1)   reactant_1()*reactant_2()*NucF()
  ```

  BNG2 emits both placeholders as ordinary functions with an empty
  `<Expression>`, so nothing in the XML says what they mean — the name is
  the whole convention, and NFsim reads it the same way. RM read them as
  what they literally are, a function with no body, i.e. the constant zero,
  so every rate law built on one evaluated to zero. The rule's propensity
  was zero, no reaction ever fired, and nothing was reported: the run
  finished instantly with the initial condition unchanged and an exit code
  of zero. The rate law is not a total rate, so the count the placeholder
  supplies is multiplied in on top of the ordinary mass-action count, which
  is what NFsim does and what RM now does.

  The engine resolves the placeholder against the rule being priced, using
  the same per-pattern match count that already multiplies the rate, and
  the load-time walk records per rule which counts its rate function reads
  so models that never mention the construct pay nothing.  A placeholder is
  not reported as a function: it has no value outside the rule that reads
  it, and NFsim drops an empty-bodied declaration rather than creating a
  function for one, so `function_names()`, `get_function_values()`,
  `Result::function_names` and `rm_driver --print-functions` carry no column
  named after one.  Rate laws that read a placeholder, `_rateLaw1` and the
  like, report the value the engine actually uses. Two shapes are
  refused at load rather than resolved to zero: a count of a reactant the
  rule does not have (`reactant_2()` on a one-reactant rule), and a count
  read from a rate law that is also a local, per-instance function.

  A third shape warns. A rate law that is not a total rate states the rate
  *per set of reactants*, so the propensity is that value times the reactant
  match counts, and `reactant_N()` supplies those same counts a second time
  inside the rate. A bimolecular rule written `reactant_1()*reactant_2()*k`
  is therefore priced at `(N1*N2)^2 * k`, not `N1*N2*k`, which is not what
  the BNGL source reads like. NFsim does the same thing, so RM is not
  diverging and does not refuse; the warning exists so that reading is named
  at load instead of found by wondering why a rate constant is off by orders
  of magnitude. `TotalRate` is the one shape where the construct means what
  it looks like — there the rate function states the whole propensity, so
  `reactant_1()*k` is exactly mass action at `k` — and the warning is silent
  there. Verified against NFsim on a `TotalRate` model: RM 35.8, NFsim 37.7
  over 20 seeds each, against the `100*exp(-1) = 36.8` the law predicts.

  Reported on `actin_branch_forFitToData.bngl`, whose only initially
  possible reaction is a nucleation rule of exactly this shape, so the whole
  model was inert. It now nucleates and grows a filament, and over twelve
  seeds its subunit count at `t = 10` averages 78.3 against NFsim's 73.9,
  agreeing inside the seed-to-seed spread. The regression test measures the
  propensity itself rather than just checking that something fires: running
  400 replicates of the reported reproducer to exactly the mean waiting time
  of the expected propensity, 62.3% of them have fired against the 63.2% the
  rate predicts.

- **A pure-context reactant pattern carrying a per-molecule local function
  tag was priced at the lowest-id matching molecule, so two identical
  complexes charged different rates (issue #52).** #33 gives a reactant
  pattern the rule does not transform one instance per matching *complex*.
  When that pattern also carries a per-molecule tag, the collapse has to
  decide *which* of the complex's matching molecules prices the survivor,
  and the candidates price differently. RM picked the lowest live molecule
  id — a fact about pool history, not about the complex — so the same
  species answered differently depending on how each copy was assembled.

  On the reproducer, a homodimer catalyst holding one modified and one
  unmodified subunit against 4000 substrate, RM ran **5.5x** fast against
  BNG2 and disagreed with **itself** by 5.7x across two seedings of the
  same chemical state: seeded pre-formed it converted 1.95 substrate by
  `t = 1` against BNG2's 2.00, but assembled during the run it converted
  11.09 — the half-and-half average of the two candidate prices, since the
  assembling rule modifies either subunit with equal probability.

  #33's commit recorded that BNG2 "cannot arbitrate — its network expansion
  has no local functions". That is not what BNG2 does. It expands the rule
  to a `ConstantExpression` obtained by evaluating the tagged observable at
  the **canonically-first** matching molecule of the species, which is a
  property of the species, so every copy of a species prices identically.
  Confirmed against BNG2 2.9.3 by generating the network with the observable
  reading each state in turn: flipping which state it counts flips the
  emitted constant, and both times it lands on the canonically-first subunit
  rather than on the smaller value — so this is neither a default to zero
  nor a minimum.

  RM now takes the representative from the complex's canonical form, via a
  new `canonical::canonical_order` — the ordering the canonical label is
  rendered in, which inherits the label's guarantee that isomorphic
  complexes order corresponding molecules identically. The representative is
  what both prices the complex and fires, so count, price and draw stay
  mutually consistent as #33 left them.

  **The canonicalizer stays off the hot path for everything else.** The
  election runs only where the choice is observable — a pure-context slot
  whose local factor is evaluated *per molecule* and is not the constant 1
  the DOR1 normalization puts on the untagged side — and, within that, only
  on complexes holding more than one match, since one candidate needs no
  election. A complex-wide tag evaluates its observable over the whole
  complex, so every molecule in it prices the same and the cheap lowest-id
  representative is kept. Every rule with no local function keeps it too.
  Measured on the three corpus models that carry per-complex tallies:
  `r08` -0.9%, `machine` +0.7%, `ensemble` -1.5% — all inside run-to-run
  noise, and none of them reaches `canonical.cpp` at all. Where the
  election *is* live the cost is real: a probe with a 5-subunit tagged
  catalyst that every event edits runs **4.3x** slow, three quarters of it
  inside the canonicalizer's allocations. That shape was previously wrong
  by 5.5x, so the trade is taken; making the canonical order allocation-free
  from the engine side is its own piece of work.

  Re-electing on the right events needed one new signal: a state change
  inside a complex reorders its canonical form without moving any molecule
  between complexes, so #33's complex-move side-channel never mentions it
  even though the molecule that should price the complex has changed. The
  pool now also logs edited complex ids, gated on some rule actually needing
  a canonical representative, so it is a predictable branch and nothing else
  for every other model.

  `tests/bng_oracle/models/context_dor_price.bngl` pins it against BNG2's own
  expansion: three columns of the same chemistry that BNG2 gives the
  identical rate — the dimer seeded pre-formed, the identical species
  assembled in-run, and one whose canonically-first molecule carries the
  *larger* value, which is the discriminator against "price at the cheapest
  instance". The suite scores **137 sigma** against the pre-fix engine and
  1.4 after.

- **`MM(kcat,Km)` at the `Km <= 0` boundary: a rate of 0 where the limit is
  `kcat*min(S,E)`, and a NaN propensity the sampler kept firing against
  (issue #46).** The MM branch guarded its division with
  `if (Km + sFree <= 0) return 0;`. That answers 0 where the limit is not 0,
  and does not answer at all where the expression is NaN.

  **`Km == 0` is a removable singularity, not a zero.** With `Km = 0`,
  `sFree = max(S-E, 0)`, so `S > E` already read `kcat*E` but `S <= E` read
  0/0 — and the limit there is `kcat*S`, since `sFree -> Km*S/(E-S)` as
  `Km -> 0+`. The law on the whole `Km = 0` line is `a = kcat*min(S,E)`:
  binding infinitely tight, so turnover is substrate-limited when the enzyme
  is in excess and enzyme-limited otherwise. RM returned 0 instead, which
  left the rule silently inert — and froze a model that *started* in the
  good branch: with `Km = 0, S0 = 200, E0 = 100` the run proceeded at
  exactly `kcat*E` until the substrate decayed to `S == E`, then stopped
  dead at `S = 100` forever, mass conserved, no warning.

  **The approach to that limit was wrong before it was reached.** Taking
  `sFree` as `0.5*(diff + sqrt(diff^2 + 4*Km*S))` cancels catastrophically
  for `diff < 0`, which is exactly the regime `Km*S << (E-S)^2`. On
  `S=100, E=200, kcat=1`, where the limit is 100, the old form read 100.093
  at `Km=1e-12`, **117.392** at `1e-14`, and 0 from about `1e-15` down — so
  a scan or a fit walking `Km` toward zero passed through a band where the
  propensity was silently wrong by an arbitrary amount before going inert.
  `sFree` is now taken in the conjugate form `2*Km*S/(q - diff)` when
  `diff < 0`, which is algebraically identical and adds like-signed
  quantities. Against 60-digit arithmetic over 171 `(S, E, Km)` points, the
  old form's worst relative error is **7.6e-2** (at `S=50, E=1000,
  Km=1e-12`) and the new form's is **3.7e-16**, i.e. under 2 ulp. BNG2 and
  NFsim both use the textbook form, so in that corner RM is now the most
  accurate of the three; wherever both forms are well-conditioned they agree
  to ~1e-15, and all 88 feature-coverage models are byte-identical.

  **`Km < 0` produced a NaN that the sampler drew events against.**
  `set_rule_propensity` clamped on `new_value < 0`, which is false for NaN,
  and `std::max` returned NaN unchanged — so `total_propensity` became NaN
  and the SSA kept going. Measured: an MM rule with `Km = -1` fired **80
  events** against a NaN propensity, exited 0, and wrote an
  ordinary-looking `.gdat`. Three changes: the MM branch reports `Km < 0` as
  a domain error rather than letting a half-defined expression through (with
  a negative `Km` the discriminant can go negative, and where it does not
  the rate is finite but meaningless); the clamp now tests `!(v >= 0)` so
  NaN takes it too, from **any** rate law, and names a negative MM `Km` when
  that is the cause; and a statically negative `Km` is refused at load as a
  Tier-0 Error, since `Km` resolves through the parameter cascade. A `Km`
  arriving later through `set_param` / `parameter_scan` cannot be caught at
  load and takes the clamp — which is the reachable path, since `Km` is a
  fitted parameter in RM's embedders.

  Blast radius: all 88 feature-coverage models byte-identical against the
  pre-fix binary at their own parameters, ctest 36/36, guard tier 29/29. The
  new `mm_km_domain_test` drives `ft_mm_ratelaw` entirely through
  `set_param` against closed-form oracles — with `Km = 0` and the enzyme in
  excess the law is `kcat*S`, so the substrate is an exact binomial death
  process `S(t) ~ Binomial(S0, exp(-kcat*t))` — and covers `Km = 0` on both
  sides of `S = E`, the cancellation band at `Km = 1e-14` and `1e-16`, and a
  negative `Km` arriving through an override. Against the pre-fix engine it
  fails 15 of its checks.

- **`MM(kcat,Km)` dropped BNG2's `symmetry_factor` — the last member of the
  set (issue #37).** `compute_propensity` applies the factor on every rate
  law it handles except the Michaelis-Menten branch, which returned
  `kcat*sFree*E/(Km+sFree)` computed off the raw substrate match count. A
  rule whose substrate pattern has a non-trivial reaction-center
  automorphism — an enzyme taking apart a symmetric dimer, where either
  molecule can seed the match — therefore ran fast: 2x deep in the linear
  regime, tapering to 1x deep in saturation. #36 fixed the same defect on
  the local-function and `FunctionProduct` paths and filed this one
  separately because, unlike those, it needed an oracle established rather
  than read off.

  The factor scales a reactant **count**, inside the law — `S = (match
  count) · symmetry_factor` — not the finished propensity. What it corrects
  is a match multiplicity: the pattern matches each complex twice, so the law
  was handed more of that reactant than exists. MM is not linear in either
  count, so scaling the propensity instead is exact only below saturation
  and dropping the factor is exact only inside it; scaling the count is
  exact everywhere and the three agree wherever the law is linear. That is
  also what BNG2 integrates: its network expansion builds one reaction per
  rule application and folds the factor into the reaction multiplicity (2
  maps x 0.5 = 1), leaving the rate law reading species counts. bngsim's
  patched NFsim (lanl/bngsim#195, fixed in #278) puts it in the same place.

  Which count: the one the rule **transforms**. BNG2 refuses `MM` on a rule
  whose two reactant patterns are isomorphic (*"Michaelis-Menton type
  ratelaw requires non-identical reactants"*), so no automorphism can carry
  one pattern onto the other and the reactant automorphism group is the
  direct product of the two patterns' own. A pure-context pattern
  contributes 1 and is already counted per complex (issue #33), so after the
  factor the law reads complex counts on both sides — exactly what BNG2's
  ODE integrates. For the canonical shape, where the enzyme is a catalyst
  and so context, that is the substrate: BNG2 emits `symmetry_factor="1"`
  when only the enzyme is symmetric and the rule leaves it alone. A rule
  that transforms its enzyme slot instead is off-spec for MM — the QSS
  derivation assumes a conserved enzyme — but BNG2 writes the XML for it and
  attaches the factor there, and RM now attributes the scalar rather than
  assuming the substrate; assuming it would have left that shape 2x fast in
  saturation. All three behaviours verified against BNG2 2.9.3 directly.

  Blast radius: none. Across all 208 model XMLs in the tree, `MM` appears in
  four models that predate this change — `ft_mm_ratelaw`, `CaMKII_holo` and
  `context_symmetry` (two rules) — and every one carries
  `symmetry_factor="1"`, so the new multiplier is exactly 1.0 and every
  existing trajectory is bit-identical. The full feature-coverage suite is
  unchanged.

  Nothing exercised it, which is why it was filed rather than fixed
  alongside #36: no model in any corpus paired a non-unit `symmetry_factor`
  with `MM`, so the fix had to bring its own coverage. Two models now do.
  `tests/cpp/mm_symmetry_model.bngl` drives the `mm_symmetry_test` ctest
  with four arms against a mean-field firing-count oracle — a symmetric
  dimer in saturation, a symmetric dimer in the linear regime, an asymmetric
  control with `symmetry_factor="1"`, and one whose symmetry sits in the
  transformed enzyme slot — because no single arm separates the candidate
  propensities: dropping the factor fails only the linear arm (16.6 firings
  against 9.1 expected), putting it on the propensity fails only the
  saturated one (5.2 against 9.9), and assuming the substrate fails only the
  enzyme-slot one (36.6 against 19.0, which is BNG2's own ODE for that arm).
  Feature-coverage model `ft_mm_ratelaw_sym` adds the ensemble
  comparison: an enzyme disassembling a recycled dimer pool, with a
  turnover counter so the discrepancy accumulates instead of being bounded
  by the pool. Verdicted against BNG2's ODE (turnovers at t=30: ODE 736,
  BNG2 SSA 731, RM 739, RM before the fix 988) and listed in
  `NFSIM_UNRELIABLE`, since the pinned NFsim release builds `MMRxnClass`
  with `baseRate=1` and reads 994.

- **A local rate reading a bare observable was rescanned every event even
  when that observable never moved (issue #40).** #38's fix gave such a
  rule a full O(N) rescan after **every** event. The rescan itself is
  necessary — a moving global changes every instance's rate at once with
  no molecule marked affected, so the affected-molecule delta path cannot
  see it — but the guard answered *"can this rule read a moving global?"*
  when the question that gates an O(N) rescan is *"did that global
  actually move?"*. A bare observable is typically a volume proxy, a total
  or a clock, so on most models it answers yes to the first and no to the
  second for the entire run, and every one of those rescans recomputes
  rates that cannot have changed. Correctness was never affected; this was
  cost only.

  RM now records **what** the local-function chain reads at global scope —
  the resolved observable slots, plus flags for `time` and for a
  dependency the loader cannot enumerate — and caches those values at each
  rescan. When they are all unchanged the rescan is skipped and the rule
  falls through to the ordinary delta path, which still owns whatever the
  event itself touched. The skip is exact, not an approximation: if
  nothing the rate reads globally has moved, no per-instance rate can have
  moved either. A rule reading `time` is unavoidably dirty every event and
  keeps the unconditional rescan.

  On bngsim's `context_symmetry` fixture — 15 rules, 4000 molecules per
  pool, two DOR pools whose local functions read a `Src()` count that
  nothing in the model touches — the full `t_end=2000` run goes from
  **35.7 s to 0.12 s**, which is exactly what the same model costs with
  that observable replaced by the literal `1`, and the trajectories are
  byte-identical across seeds. The whole difference was overhead.

  Blast radius: a byte-identity sweep of all 87 feature-coverage models
  against the pre-fix binary finds 86 identical and one changed —
  `ft_local_fcn_mixed_scope`, the only model whose bare observable moves.
  Its rule now takes the delta path on the events that do *not* move that
  observable, and incremental accumulation differs from a full re-sum in
  the last bits, so the SSA draws a different realization of the same
  process. Not a different distribution: over 80 seeds per build the two
  sit at Aoff 72.0 vs 72.7 and Boff 57.4 vs 56.6 — z of +0.6 and −0.7
  between them, both straddling the analytic 73.58 and 56.49, and the
  model's own `local_fcn_global_obs_test` oracle (4 SE over 40 reps) is
  unchanged. Every other model is bit-for-bit unchanged,
  as is the local-function hot path — isingspin_localfcn 0.07s → 0.07s, t3
  17.1 → 16.5, AN 6.74 → 6.73, min of 3.

  Nothing caught this because none of the 199 model XMLs across the three
  corpora references a bare observable inside a local function — the same
  coverage hole that hid #34, #36 and #38 — so no corpus model entered the
  rescan path at all and `perf_diff` saw nothing. That hole is now closed
  at a scale where the cost shows: feature-coverage model
  `ss_local_fcn_const_global` (22000 instances, ~12800 events, a bare
  observable that is constant for the whole run) and the
  `local_fcn_rescan_gate_test` ctest, which runs it against a twin with
  that observable folded into a parameter and requires the two to agree on
  the trajectory (byte-identical) **and** on the wall time (1.01x measured,
  213.8x before this fix, bound at 5x). A third arm moves the observable
  with `add_molecules` from outside the event loop — where the value cache
  is the only thing watching — and checks the doubled rate reaches every
  instance.

- **A bare (global) observable inside a local function was evaluated at
  local scope, so the rule silently never fired (issue #38).** Inside a
  local function, an observable applied to the tag — `Mod(x)` — is local,
  and one written bare — `Vol` — is the ordinary system-wide count. RM
  treated **every** observable a local function referenced as local and
  evaluated it at the tagged molecule. A bare observable is typically a
  system-wide quantity — a volume proxy, a total count, a clock — and so is
  essentially never present in the tagged molecule's own complex: it read
  0, the product went to 0, the propensity went to 0, and the rule never
  fired at all. No warning, mass conserved, trajectory flat — the same
  signature as #34, and not specific to it: a plain unimolecular rule
  `A(m~0)%x -> A(m~1)  flip(x)` with `flip(x) = kf*Obs_Src*A0(x)` held 500
  molecules at 500 where BNG2's ODE reaches 67.7.

  The XML cannot answer the question. BNG2 emits both kinds identically —
  `<Reference name="Cnt_Wz" type="Observable"/>` next to
  `<Reference name="Obs_Src" type="Observable"/>` — and the distinction
  survives only in the `<Expression>`: an observable is local iff it
  appears applied to one of that function's own `<Argument id=>` names.
  The loader now classifies from the expression, per function, so a chain
  of local functions is resolved against each callee's own parameter. BNG2
  states the intended scoping directly in the network it generates —
  `_R_local1() ((kc*Obs_Src)*1)`, the bare observable folded in as a global
  and the tagged one resolved per instance — and RM now matches it.

  Three things fall out of the corrected classification:

  - The **rate-dependent closure** stops excluding bare observables, so
    they are globally refreshed after each event instead of only at sample
    points. Both consumers of the local-observable set are fed from the one
    classification.
  - A local rate that reads a bare observable is now **rescanned after
    every event**. That observable moves for every instance at once with no
    molecule marked affected, so the affected-molecule delta path cannot
    see it; without the rescan every instance keeps the rate it had when
    the observable was last read. Marking is narrow — a local rate built
    from tagged observables and constants alone keeps the delta path, which
    is every model in all three corpora, so no existing model takes a
    per-event rescan.
  - RM holds one value slot per observable, so the union of the
    per-function local sets can only stand in for them while they agree.
    When one local function reads an observable that another localizes,
    each function is now given its own view of the observable slots
    immediately before it is evaluated. Models that do not mix the two
    scopings keep the single-override fast path unchanged.

  An observable written **both ways inside one function** (`O + O(x)`)
  wants two values from one slot and cannot be represented. RM resolves it
  at local scope — the reading that needs the machinery — and emits a
  load-time warning naming the function and observable, rather than
  mis-evaluating it in silence.

  Blast radius: a scan of all 199 model XMLs across the three corpora finds
  67 local functions and **zero** referencing a bare observable, `time`, or
  a global function — the same coverage hole that hid #34 and #36. So the
  change is inert for every existing model, and the new coverage is what
  exercises it: feature-coverage models `ft_local_fcn_global_obs`
  (unimolecular and bimolecular DOR1 arms, each with a subpopulation whose
  tagged observable is 0 so the two possible scope errors separate) and
  `ft_local_fcn_mixed_scope` (one observable at both scopes across two
  functions, plus a bare observable that moves mid-run), and the
  `local_fcn_global_obs_test` ctest against exact analytic oracles.

  The pinned NFsim 2.9.3 gets the classification right but never refreshes
  a bare observable: on `ft_local_fcn_mixed_scope` its initial slope is
  exactly `kb*Aoff(0)` and the whole run then proceeds at that t=0 value,
  giving 27.1 against the true 56.5. BNG2's ODE (56.49) and SSA (54.4)
  agree with each other and with RM, so that model joins the ODE-verdict
  set. This fix and #34 together unblock lanl/bngsim#301.

- **A bimolecular rule with a local-function rate fired once and then went
  inert (issue #34).** For a rule like
  `S(s~0) + E()%x -> S(s~1) + E()%x  lf(x)` — NFsim's DOR1, one tagged
  reactant carrying a per-instance factor — no branch of the propensity
  code applied. `recompute_rule_state` handled `FunctionProduct` (two
  tagged reactants) and `is_local` with molecularity ≤ 1, but a local
  `Function` on a two-reactant rule fell through to the mass-action path,
  which evaluated the local function against no molecule at all and left
  `rs.local_propensity_total` at zero while `has_local_rates` stayed true.
  The first `incremental_update` then read that never-populated accumulator
  as the rule's propensity. The rule fired once, off the load-time
  mass-action value, and never again.

  Nothing surfaced it: no clamp warning (the rate law is never negative —
  the documented clamp diagnostic was not involved), mass conserved, and
  the substrate observable simply flat. On the issue's reproducer RM
  converted 1 of 2000 substrate molecules over an interval where NFsim
  converts about 92%.

  The loader now normalizes such a rule to a `FunctionProduct` whose
  untagged factor is the constant 1, so the existing DOR2 propensity,
  incremental update and sampler cover it. Verified for all four shapes a
  single tag can take — on either reactant, in per-molecule or
  complex-wide observable scope, and on a single- or multi-molecule
  tagged pattern — against **BNG2's network → ODE**, with an exact
  binomial death-process oracle and NFsim both agreeing. The test model
  uses a heterodimer enzyme context on purpose, so the per-molecule vs
  per-complex context-multiplicity defect of lanl/bngsim#281 (RM issue
  #33) — where the pinned NFsim over-counts a symmetric *context* pattern
  N-fold, with or without any local function involved — cannot reach the
  result.

- **BNG2's `symmetry_factor` did not reach the local-function or
  `FunctionProduct` propensity paths (issue #36).** Those paths build the
  propensity directly from `Σ w·f(mol)` rather than through
  `compute_propensity`, which applies the factor for every other rate
  law — so a rule with a symmetric reaction center and a local-function
  rate ran at `1/symmetry_factor` times its intended rate, 2x for a
  homodimer. Found while cross-checking #34 against BNG2 rather than
  against NFsim alone.

  The pinned NFsim release has the identical defect for the identical
  reason (every rate law except the ones routing through `setBaseRate()`
  is constructed with `baseRate = 1` and never recovers the factor), so
  NFsim is not a valid oracle here; it is fixed upstream in bngsim's
  vendored NFsim, lanl/bngsim#195 → #278. BNG2's network expansion has
  always applied the factor. RM now matches BNG2's ODE exactly
  (`ODE_tz = 0.00`).

  No model in any of the three corpora pairs a non-unit `symmetry_factor`
  with a local function, so this is inert for every existing model — the
  new `ft_local_fcn_bimol_sym` is the only coverage of the combination,
  and it verdicts against BNG2's ODE. The untagged homodimer path is
  untouched: its `/2` in `compute_propensity` already is the 0.5, and
  `homodimer_rate_test` still pins it against the chemical master
  equation.

## [3.9.0] — 2026-08-07

### Added

- **Windows / MSVC is now a CI gate (issue #29).** The `build` job runs
  `ubuntu-latest`, `macos-latest` and `windows-latest`; the Windows leg
  configures, compiles with MSVC 14.51 and passes all 30 ctest cases in
  under two minutes. Before this, no part of RuleMonkey had ever been
  compiled with MSVC — the code's `_MSC_VER` guards were an assessment from
  reading the source, not a tested claim, and one of them was missing (see
  below).

  All three legs share the same Ninja `release` preset. A multi-config
  Visual Studio generator would leave `CMAKE_BUILD_TYPE` empty and silently
  change which self-check defines compile in, so the Windows leg instead
  puts the MSVC environment on `PATH` first — the hosted image does not
  expose `cl.exe` to a non-VS generator, and CMake would otherwise
  configure against whatever compiler it found (the Strawberry Perl gcc).

  Two MSVC-only compile flags come with it, applied directory-wide and
  gated on `MSVC` so the Clang/GNU `-Wall -Wextra -Werror` sets are
  untouched: `/bigobj`, without which the vendored exprtk translation unit
  stops at `fatal error C1128`, and `/utf-8`, which pins source decoding so
  RM's non-ASCII diagnostic strings do not depend on the build machine's
  active code page. The tree compiles clean at MSVC's default `/W3` — zero
  warnings.

  The `asan` job stays ubuntu/macos: `-fsanitize=address,undefined` is the
  GCC/Clang spelling, MSVC ships no UBSan, and `CMakeLists.txt` already
  refuses `RULEMONKEY_ENABLE_ASAN` outside Clang/GCC.

### Changed

- **CI workflow actions moved off Node 20 (issue #30).** `actions/checkout`,
  `actions/setup-python` and `actions/upload-artifact` are on v7. The two pins
  with no Node 24 version were retired rather than bumped:
  `seanmiddleditch/gha-setup-ninja` is gone entirely — it is archived upstream
  and its latest release is still Node 20, while all three runner images ship
  Ninja 1.13.2 on PATH — and the MSVC environment now comes from a `vswhere` +
  `vcvars64.bat` step rather than `ilammy/msvc-dev-cmd`, every available
  MSVC-environment action being Node 20 as well. A full run now carries no
  deprecation annotations on any job.

  Build pipeline only: no engine, API or build-system behaviour changes for a
  consumer of the library.

### Fixed

- **`__builtin_popcount` made the engine uncompilable with MSVC.**
  `build_nary_partitions`, which pre-expands the Möbius coefficients for a
  rule with three or more reactant patterns, reached for the GCC/Clang
  builtin with no `_MSC_VER` counterpart — unlike `highest_pow2` a few lines
  above it, which carries GCC/Clang, MSVC and generic branches — so `cl.exe`
  stopped at `engine.cpp` with `error C3861: '__builtin_popcount':
  identifier not found`. This was the only MSVC break in the tree.

  It is now a portable Kernighan loop rather than a third per-compiler
  branch: the code runs once per partition at rule setup over a mask of at
  most `kMaxNarySlots` bits, so there is nothing for an intrinsic to win,
  and MSVC's `__popcnt` would have carried its own caveats (x86-only, and it
  assumes a POPCNT-capable target).

## [3.8.1] — 2026-08-06

### Fixed

- **The ASan build left the vendored expression layer uninstrumented.**
  `RULEMONKEY_ENABLE_ASAN` applied `-fsanitize=address,undefined` to
  `rulemonkey`, `rm_driver` and `rm_scan`, but not to the `rm_bngsim_expr`
  object library, whose objects are folded into `librulemonkey.a` by
  `target_sources`. libc++ emits `std::vector` container annotations only
  from instrumented translation units, so `ExprTkEvaluator`'s
  `vector<string>` members — grown inside the uninstrumented
  `expression.cpp`, read from instrumented code — carried annotations the
  two sides disagreed about, and ASan aborted with `container-overflow` at
  `expression.cpp:817`. Every one of the 30 ctest binaries died there,
  inside `RuleMonkeySimulator`'s constructor, before reaching its first
  assertion.

  Whether it fires depends on how much of `<vector>` the toolchain's libc++
  annotates: the CI macOS runner never reported it, Xcode 26.5 does, and
  v3.7.0 reproduces it identically at the same line — so this is a latent
  hole in the sanitizer gate rather than a regression. The gate was passing
  by aborting before it could check anything. With the object library
  instrumented, all 30 tests pass clean under `-fsanitize=address,undefined`.

- **`benchmark_feature_coverage.py` aborted the run instead of skipping when
  `NFSIM_BIN` was unset.** Four models carry a BNG2 ODE reference and no
  NFsim one, because NFsim refuses them: `ft_tfun`, `ft_nested_functions`,
  `edg_time_dependent_rate`, `edg_deep_param_chain`. On a checkout without
  `NFSIM_BIN`, `generate_nfsim_reference` tried to regenerate the missing
  reference anyway, reaching `subprocess.run` with an empty `argv[0]` and
  taking the whole suite down with `PermissionError: [Errno 13] Permission
  denied: ''` — mid-model, after the ODE comparison for that model had
  already passed. The script's own docstring promises the missing-ref model
  "is skipped with a warning".

  It now returns early when no NFsim binary is configured, which is the
  skip path that was always intended. The full 82-model suite runs to
  completion on a bare checkout again (82 PASS), instead of stopping at the
  first ODE-only model. CI is unaffected: it sets `NFSIM_BIN` from the
  BioNetGen tarball, which is why the suite has never hit this there.

## [3.8.0] — 2026-08-06

### Added

- **Multi-molecule reactant patterns on n-ary rules (issue #26).** An n-ary
  rule now accepts the same reactant patterns a bimolecular rule does: a
  reactant may be a `.`-joined complex, not only a single molecule. The
  issue's reproducer — `A(s,d!1).D(d!1) + A(s) + A(s) -> P()` with
  `DeleteMolecules` — was refused at load before; it now simulates, and over
  30 seeds RM makes 109-122 P (mean 117.4) against NFsim's 110-124
  (mean 117.0) on the same XML.

  Each slot spans `[reactant_pattern_starts[i], starts[i+1])` and is counted
  by the same multi-molecule counter the bimolecular path uses, seeded on the
  pattern's first molecule; the sampler resolves the rest of the slot's
  molecules by walking its bonds, drawing among the seed embeddings that
  reach a whole match rather than among all of them — an `A(d,d)` bonded to a
  D and an E offers two embeddings of `A(d!1)` but only one extends to
  `A(d!1).D(d!1)`, and calling the other a null event would halve the rate.

  The propensity keeps the exact partition-lattice sum over *distinct seeds*,
  which for multi-molecule patterns is an upper bound on the true count: a
  molecule inside one slot's complex may be another slot's seed, or sit
  inside another slot's complex, and firing on such a draw would consume it
  twice. Those draws are rejected as null events, so the realized rate is the
  injective count `D_inj` exactly — `D · k · sf · (D_inj/D) = D_inj · k · sf`
  — the same inflated-propensity trick the bimolecular sampler already uses
  for same-molecule and same-complex draws. On the overlap fixture, dropping
  the rejection runs 25% hot (1124 events against the analytic 900).

  One n-ary shape stays refused, and the refusal is new: a `.`-joined
  reactant whose molecules are *not* bonded to each other (`A(s).D(d!+)`,
  meaning "both, anywhere in the same complex"). The sampler reaches a
  slot's non-seed molecules by following bonds, so it cannot place those —
  the count would be non-zero and every draw a null event, which is the
  silent inertness of #24 again. The engine gate and the load-time refusal
  are updated together, as before.

  Uni- and bimolecular trajectories are bit-identical, and so are n-ary
  rules of single-molecule patterns: the injectivity check is skipped
  outright for them and consumes no draws. All 180 corpus XMLs produce
  byte-identical trajectories against the previous build. A new
  feature-coverage model, `ft_nary_complex_reactant`, holds the NFsim parity
  in CI: the complex population turns over through a binding rule, so the
  per-slot counts are maintained incrementally rather than only at load.

- **N-ary reactant rules (issue #24).** A rule may now carry three or more
  `+`-separated reactants — `A + A + A -> P`, `A + B + C -> P` — when every
  reactant pattern is a single molecule and the rate law is elementary. Up
  to 6 patterns are supported. (The single-molecule restriction was lifted
  by #26, above.)

  These rules take a path of their own, separate from the two reactant
  slots that serve uni- and bimolecular rules. The propensity is mass
  action over tuples of *distinct* molecules, evaluated exactly by
  expanding the distinct-tuple sum over the partition lattice of the slot
  indices; reactants are drawn per slot by embedding count and retried
  until distinct, which reproduces precisely the distribution the
  propensity integrates, so no null events are spent on coincidences. BNG2
  emits `symmetry_factor = 1/n!` for `n` identical patterns, so the
  textbook forms fall out — `k·N(N−1)(N−2)/6` for `A + A + A`,
  `k·N_A·N_B·N_C` for `A + B + C`.

  Verified against the closed-form propensity on constant-population
  fixtures over 200 replicates: `A + A + A` (symmetry factor 1/6),
  `A + B + C` (1) and `A + A + B` (1/2) all land within 0.1% of exact. On
  the issue's reproducer RM now fires the trimolecular rule 127-130 times
  against NFsim's reported 126-129, and the four-body rule 98 against
  NFsim's 98-99. Uni- and bimolecular trajectories are bit-identical — the
  new path is inert below three patterns, and no model in the 185-XML
  corpus reaches it.

### Fixed

- **Bimolecular rules on a multi-molecule reactant fired slow.** The sampler
  draws the seed molecule weighted by `count_a`, which `count_multi_mol_fast`
  defines as the number of seed embeddings that reach a whole match (`c`). It
  then chose among *all* `S >= c` embeddings of the seed molecule alone and
  turned a choice that dead-ended into a null event, so the rule fired at
  `c/S` of its rate — silently, with mass conserved and nothing in the
  trajectory looking wrong.

  `S > c` whenever the seed molecule has more than one way to satisfy the
  pattern's own components but only some of them reach the rest of the
  pattern. On `A(d!1).D(d!1) + X()` with `A(d,d)` bonded to a D on one `d`
  and an E on the other, `A(d!1)` has two embeddings and one reaches the D:
  RM produced 51.7 P over 10 seeds where NFsim produced 98.8 and the closed
  form is 100. The sampler now filters to the embeddings that reach a whole
  match before drawing, which puts that model at 100.0. A pattern with a
  single seed embedding skips the filter — `c/S` is 0 or 1 there and no rate
  is lost — so the common one-bond multi-molecule rules pay nothing.

  The multi-molecule *unimolecular* selector always shuffled and took the
  first extending embedding, and the n-ary path added in #26 filters; this
  brings the bimolecular path in line with both.

- **A bimolecular rule could consume one molecule twice.** `mol_a != mol_b`
  separates the two *seeds* only. A molecule reached through one pattern's
  bonds can be the other pattern's match as well — `A(s,d!1).A(s,d!1) +
  A(s) -> P()` can draw the dimer's second A for the second slot — and
  firing on that consumed it twice; under `DeleteMolecules` it was deleted
  twice and mass balance broke. On a 5-dimer fixture, 33 of 60 seeds ended
  with more P than the A budget allows. The sampler now rejects a
  non-injective assignment as a null event, exactly as the n-ary path does,
  which is statistically exact because the propensity counts those draws.

  Reachable only with `-bscb` off: under the default the two seeds share a
  complex, so the same-complex check rejects the draw first. That is why no
  corpus model moved.

  Both fixes leave every trajectory in the 181-model corpus byte-identical —
  the filter is skipped where it cannot matter and neither check consumes a
  `uniform()` draw. New feature-coverage model `ft_multimol_deadend_seed`
  fails against its NFsim reference at tz=18.0 on the previous build and
  passes at tz=1.5 now; `multimol_rate_test` pins both in ctest.

- **Rules with three or more reactant patterns no longer fail silently
  (issue #24).** The engine carries exactly two reactant slots, and every
  consumer of `reactant_pattern_starts` treats slot B as the whole tail
  `[starts[1], molecules.size())`. A rule written `A + A + A -> P`
  therefore collapsed its second and third patterns into one bond-free
  slot-B pattern, which `count_multi_mol_fast_generic` can only satisfy
  from inside the seed molecule's own complex — so three free monomers
  scored zero embeddings, `b_total` stayed zero, and the rule's propensity
  was identically zero. The cutoff was exactly at three: two identical
  reactant patterns were, and remain, correct.

  Nothing reported the loss. The rule simply behaved as if it were absent
  while the rest of the model simulated normally, and because mass was
  still conserved the trajectory looked entirely valid — the reporter only
  found it by running the same XML through NFsim, which fires the rule
  ~126 times over the same horizon. In the 194-rule model where it
  surfaced, an unrelated first-order decay arm tracked its closed-form
  solution to within 1% while one molecule sat at its seeded value of 50 at
  every output time.

  The common shapes are now simulated (see Added above). The rest — a
  disconnected `.`-joined reactant pattern, a `Function` rate law, or more
  than 6 patterns — are refused at Tier 0, naming the rule and which of the
  three it hit, rather than going quietly inert. `--ignore-unsupported` runs
  them anyway, with the rule still inert.

  Because that refusal is decided from the raw XML while the engine decides
  from the parsed rule, the engine additionally emits its own `WARN` for any
  rule of 3+ reactant patterns it cannot represent. If the two checks ever
  disagree about a shape, the run stays loud instead of quietly producing a
  valid-looking trajectory — which was the entire failure mode here.

## [3.7.0] — 2026-07-29

### Fixed

- **`set_param` now reaches derived parameters, and through them the
  seed-species populations (issue #23).** BNG2's `writeXML` records every
  parameter twice — `<Parameter value="1806.6422">`, already collapsed to a
  number, and `<Parameter expr="((AT_nM*1e-9)*NA)*V_sim">`, the symbolic
  derivation. RuleMonkey read only `value`, deliberately, because that is
  what NFsim reads and BNG2 sometimes writes fewer digits there than `expr`
  carries. The trap was that the `set_param` override cascade *also*
  re-resolved `value`: a collapsed number re-resolves to itself, so an
  override on a base parameter could never move a parameter derived from
  it, and any `<Species concentration="LT">` seeded from that derivation
  stayed at its XML-time amount.

  The failure was silent and only visible against another engine. A
  dose-response scan written as one loaded model plus a `set_param` per
  point ran the XML's default dose at *every* point without error or
  warning — the reporter hit it through BNGsim's `RuleMonkeySession`, whose
  NFsim twin re-bakes the XML per point and therefore tracked the dose.

  The cascade now re-derives from `expr`, gated on the value actually
  moving under the active overrides: a parameter the override does not
  reach keeps its loaded `value` bit-for-bit. Without that gate, merely
  calling `set_param` on an unrelated parameter would re-round every
  derived quantity in the model to `expr` precision (`NA` alone differs in
  its 9th digit between the two attributes, and every bimolecular rate
  constant divides by it). Hand-authored XML with no `expr` attribute is
  unaffected. The no-override path is untouched, confirmed by the full
  three-corpus parity ladder.

- **Clearing an override now un-bakes the previous run.** `apply_overrides`
  mutates the parsed model in place, so once a run had baked overridden
  numbers into `RateLaw::rate_value` / `SpeciesInit::concentration`, a
  later `clear_param_overrides()` restored the parameter map but left those
  fields stale — `get_parameter()` reported the default while the engine
  kept simulating the cleared override. The existing regression test missed
  it because it never ran between the set and the clear. Seed amounts are
  now kept coherent with the parameter map between runs (the same contract
  `get_parameter()` already offered), and a latch drives one restoring pass
  over the baked rate constants when the last override is dropped.

### Added

- **Post-load control over seed-species amounts (issue #23).**
  `initial_species()` reports one row per `<Species>` — XML id, BNGL
  pattern, the `concentration` attribute verbatim, the amount the next run
  would seed under current overrides, and whether it is pinned.
  `get_initial_amount(key)` / `set_initial_amount(key, amount)` /
  `clear_initial_amount_overrides()` read and pin that amount, keyed by the
  BNGL pattern (`"L(r1,r2)"`) or the XML id (`"S1"`).

  `set_param` remains the right entry point when a parameter drives the
  amount — the derivation is the modeller's own. These cover what it
  cannot reach: a bare `<Species concentration="1000">` with no parameter
  behind it, and callers that would rather state the molecule count
  outright. A pin outranks the `concentration` expression (including a
  later `set_param`), a `Fixed="1"` species' clamp target follows it, and
  amounts truncate toward zero at instantiation like any seed amount.

  Together these close the upstream ask behind issue #23: a driver can
  refresh initial populations in place and walk a scan on one loaded
  model, instead of re-emitting and re-parsing an XML per point.

## [3.6.1] — 2026-07-10

### Changed

- **Re-pinned the vendored BNGsim expression layer to public `lanl/bngsim`
  (issue #11).** The ExprTk swap (issue #6) vendored four files under
  `third_party/` (`exprtk.hpp` + `bngsim_expr/{include,src}`), pinned by
  `third_party/bngsim_expr/VENDOR{,.json}`. That pin referenced a commit on
  the now-retired private `wshlavacek/PyBNF-Private` monorepo, where BNGsim
  lived under a `bngsim/` subdir. BNGsim is now published standalone at the
  public `lanl/bngsim`, whose history does not carry the old private commit,
  so the pin has been moved to `lanl/bngsim@5ce19a4`. Provenance in
  `VENDOR`/`VENDOR.json` now records the public remote and drops the stale
  `bngsim` subdir.

  Two of the four files advanced in the public tree and were refreshed to
  match the new pin: `expression.hpp`/`expression.cpp` gain a `tgamma`
  built-in (SBML factorial support) and a `referenced_variable_addresses`
  accessor (BNGsim forward-sensitivity work, GH #212). Neither is used by
  RuleMonkey, and the remainder is clang-format only — the change is a
  behavioral no-op for RM, confirmed by the full 80-model feature-coverage
  suite (80 PASS / 0 FAIL at `--reps 5`) and the 26-test unit suite.

### Added

- **CI drift-guard for the vendored BNGsim expression layer (issue #11).** A
  new `vendor_check` job in `.github/workflows/ci.yml` clones `lanl/bngsim`
  (public, no credential) with full history and runs
  `scripts/vendor_exprtk.py --check --bngsim-repo bngsim`, byte-comparing the
  vendored files against their pinned commit. Version skew between
  RuleMonkey's standalone copy and BNGsim's expression layer is an ODR
  violation, so drift now fails the build. This was blocked until BNGsim went
  public: the previous private source repo would have required a stored
  deploy key to clone.

## [3.6.0] — 2026-07-03

### Added

- **Energy-based BNGL (eBNGL) `Arrhenius` rate laws via load-time rule
  expansion (issue #20).** RM now natively runs 2-reactant binding energy
  rules — the `A(s1) + B(s2) <-> A(s1!1).B(s2!1)  Arrhenius(phi, Ea0)` form
  paired with a `begin energy patterns` block — matching NFsim's own eBNGL
  coverage (RuleWorld/nfsim commit `c4f1bb2`, Kutuva & Faeder). Previously
  any `RateLaw type="Arrhenius"` was a Tier-0 refusal.

  The implementation is a faithful port of NFsim's Sekar (2015, Ch. 3)
  expansion algorithm (`cpp/rulemonkey/energy_expand.{hpp,cpp}`): at model
  load each energy rule is expanded into a finite set of conventional rules
  with pre-computed rate constants, so the hot SSA loop is untouched. Only
  energy patterns overlapping the reaction-center bond contribute to ΔG
  (Sekar Corollary 3.3-43); patterns adding extra context gate `2^n` rule
  variants whose reactant templates carry the context as bound/free
  component constraints, with rates
  `k_fwd = exp(-(Ea0 + phi·ΔG)/RT)`, `k_rev = exp(-(Ea0 + (phi-1)·ΔG)/RT)`.
  Each direction is expanded independently from its own BNG2-emitted
  `ReactionRule`. Rates are stored symbolically, so `set_param` on an energy
  parameter (`Ea0`, `phi`, `RT`, or an energy-pattern `Gf`) re-resolves the
  baked rates on the next run — verified by `set_param_test`.

  Validated four ways: `energy_expand_test` pins the ported expansion to
  NFsim's own printed `k_fwd`/`k_rev` for the reference `v40` model and the
  cooperative scaffold; and two new feature-coverage models
  (`ft_energy_arrhenius`, `ft_energy_arrhenius_coop`) match BNG2's
  independent network expansion under both ODE (verdict) and SSA, and NFsim
  at steady state to within ~0.03 particles. BNG2, NFsim, and RM produce
  identical expanded rate constants.

  Scope (Phase 1, matching NFsim): 2-reactant heterodimer binding only.
  Shapes RM does not expand are refused as Tier-0 errors (recorded during
  expansion, where the fully-parsed rule is available) with a specific
  message: state-change energy rules, intramolecular ring-closure binding,
  >2-reactant rules, same-type homodimer binding, rules coupling binding to
  another operation, and rules carrying exclude/include constraints. Two
  NFsim-parity quirks (multi-context-bond OR-union, state-gated patterns) are
  reproduced faithfully and documented. See `docs/model_semantics.md` →
  "Energy-based BNGL (eBNGL)".

  The two eBNGL models are added to the harness `NFSIM_UNRELIABLE` set:
  NFsim's eBNGL path is seed-invariant (every `-seed` yields a byte-identical
  trajectory), so its multi-rep "ensemble" collapses to a single realization
  and is useless as a z-score reference; the verdict uses BNG2 ODE instead.

## [3.5.0] — 2026-06-22

### Added

- **`simulate(const TimeSpec&)` on the stateful session API.** The session now
  has an explicit-`TimeSpec` overload alongside
  `simulate(t_start, t_end, n_points)`, so a live, continuing session can
  record at exactly `TimeSpec::sample_times` (the arbitrary, possibly
  non-uniform output instants honored by `run_ssa` since issue #16) instead of
  only a uniform grid. It is the stateful counterpart of `run(TimeSpec)`: it
  continues from the current session state (no re-seed / reset) and routes
  through the same `run_ssa` path. The segment must start at the current
  session time (`sample_times.front()`, or `t_start` when `sample_times` is
  empty, must equal `current_time()`); a disagreeing start throws, mirroring
  the convenience overload. This lets in-process hosts (e.g. BNGsim) sample a
  network-free protocol at a dataset's exact time points mid-run. Covered by
  `session_sample_times_test` (bit-identical to a uniform session run at the
  shared instants, mid-protocol continuation, start-alignment validation).

## [3.4.0] — 2026-06-20

### Added

- **`FunctionProduct` rate laws (NFsim's DOR2).** RuleMonkey now runs
  rules whose rate is `RateLaw type="FunctionProduct"` — the per-instance
  product of two per-reactant local-function factors, each evaluated in
  the context of a different tagged reactant (what BNG2 emits for
  `%x:A(..) + %y:B(..) -> ... FunctionProduct("f1(x)", "f2(y)")`). RM
  previously refused these at Tier-0, which broke `method=>"nf"` ↔
  `method=>"rm"` interchange for the ~6–8% of network-free corpus models
  that use the idiom. The propensity is realized as `S1·S2`, where
  `S1 = Σ_a w_a·f1(a)` over reactant-A matches and `S2 = Σ_b w_b·f2(b)`
  over reactant-B matches — the local-rate analogue of an ordinary
  bimolecular rule's `a_eff·b_eff·k`. Each reactant draw is weighted by
  its own factor, and same-molecule pairs reject as null events (exact for
  distinct-type reactants, statistically exact otherwise), matching
  NFsim's `DOR2RxnClass`. Each factor honors per-molecule or complex-wide
  scope independently. Validated against NFsim 2.9.3 (300–400-rep
  ensembles) on the issue reproducer, a pure-binding isolation, and a
  discriminating methylation+unbinding model — all within SSA noise
  (maxAbsDiff < 1.1, RMSE < 0.5). Adds the `nf_function_product`
  feature-coverage model (NFsim-only reference).
  Closes [#19](https://github.com/richardposner/RuleMonkey/issues/19).

### Fixed

- **Local observables were read globally during initial propensity
  setup.** `local_obs_indices` (the set of observable slots a local
  function localizes) was populated *after* the first per-rule propensity
  rescan in `init_rule_states`, so at `t=0` a local-function rule's
  observables were evaluated over the whole system instead of the tagged
  molecule's scope (e.g. a free monomer's local count read as the
  system-wide count), giving a wildly wrong initial propensity until the
  first incremental update partially corrected it. Surfaced by the
  `FunctionProduct` transient; the fix (computing `local_obs_indices`
  before the rescan loop) also hardens the single-local-function path.

## [3.3.0] — 2026-06-19

### Added

- **Explicit output times: `TimeSpec::sample_times`.** `run()` (and any
  path through `Engine::run_ssa`) can now record output at an explicit,
  possibly non-uniform list of instants instead of the uniform
  `t_start..t_end / n_points` grid. Set the new
  `std::vector<double> TimeSpec::sample_times` to a sorted-ascending
  vector and it overrides `n_points`; `Result::time` then echoes the
  requested list, one row per instant. This is the network-free analogue
  of BNG2.pl's `simulate_nf` `sample_times` branch — the motivating use is
  recording at an experimental dataset's time points so an embedder
  (PyBNF via [bngsim](https://github.com/lanl/bngsim)) can fit
  against them directly, without the per-segment `step_to` workaround that
  rebases the propensity sum and drops `event_count`. Sampling is
  non-invasive: output times never draw from the RNG or perturb reaction
  selection, so a run with explicit `sample_times` is bit-identical to the
  uniform-grid run at any shared instants and `event_count` is unchanged.
  `t_end` still bounds the SSA loop; times at/after `t_end` (or below
  `t_start`) are recorded at the final/initial state, and an out-of-order
  list throws `std::runtime_error`.
  Closes [#16](https://github.com/richardposner/RuleMonkey/issues/16).

## [3.2.1] — 2026-05-23

### Fixed

- **Exact-species pattern methods are now component-order-insensitive.**
  The `#9` session methods `get_species_count` / `remove_species` /
  `set_species_count` matched a species only when its components were
  written in RuleMonkey's own canonical order; a semantically identical
  pattern with the components swapped (e.g. `X(p~0,y)` for the canonical
  `X(y,p~0)`) silently matched nothing and returned 0. The `add_species`
  path, by contrast, already placed components by molecule-type
  declaration index, so it *did* canonicalize — leaving
  `set_species_count` with a non-canonical pattern diffing against a
  wrong baseline of 0 and overshooting its target. The fix routes the
  match path through the same declaration-order placement
  (`pattern_to_complex_graph` now orders each molecule's components by
  `comp_type_index` and remaps bond endpoints accordingly), matching
  `extract_complex` and NFsim's order-insensitive exact-species matcher.
  Closes [#13](https://github.com/richardposner/RuleMonkey/issues/13);
  follow-up to
  [#9](https://github.com/richardposner/RuleMonkey/issues/9).

## [3.2.0] — 2026-05-18

### Added

- **Parameter sweeps: `parameter_scan` and `bifurcate`.**
  `RuleMonkeySimulator` gains two methods — `parameter_scan(ScanSpec,
  seed)` and `bifurcate(ScanSpec, seed)` — the RuleMonkey equivalents of
  BioNetGen's `parameter_scan` and `bifurcate` actions. A sweep runs the
  model at each value of one parameter (an explicit value list, or a
  linear / geometric `min`/`max`/`n_points` range) and records the
  *endpoint* observable and global-function values, matching BNG's
  extraction of the last `.gdat` row per run. `parameter_scan` with
  `reset_conc=false` and `bifurcate` carry molecular state over between
  points; `bifurcate` runs the forward and backward sweeps as one
  continuous trajectory so a bistable model surfaces hysteresis. New
  `ScanSpec` / `ScanResult` / `BifurcateResult` types in `types.hpp`. A
  new `rm_scan` command-line tool exposes both modes and writes the
  result in tab-separated `.scan` format on stdout (function columns
  gated behind `--print-functions`, mirroring
  [#7](https://github.com/richardposner/RuleMonkey/issues/7); see
  [`docs/scan_format.md`](docs/scan_format.md)). Closes
  [#8](https://github.com/richardposner/RuleMonkey/issues/8). SSA
  trajectories and existing output are unchanged; the header-only ABI
  change means consumers must rebuild against the new headers.

- **Global-function values in the public API.** `rulemonkey::Result`
  now carries `function_names` and `function_data` alongside
  `observable_names` / `observable_data`, populated at every output time
  point; `function_data` is column-major (`function_data[fn_idx][t_idx]`)
  and parallel to `observable_data`. `RuleMonkeySimulator` gains
  `function_names()` (XML declaration order, captured at construction)
  and `get_function_values()` (live-session readback, mirroring
  `get_observable_values()`). These expose the BNGL `begin functions`
  entries — the derived quantities models commonly use as their
  measured/fitted outputs (e.g. `Clusters() = monomer + dimer + …`) —
  which the engine already evaluates internally for rate laws. Only
  *global* (non-local) functions are surfaced; local functions evaluate
  per-molecule and have no single global value, so `function_names` may
  be shorter than the model's full `begin functions` block. The API
  surface is unconditional. Closes
  [#7](https://github.com/richardposner/RuleMonkey/issues/7). SSA
  trajectories and observable output are unchanged; the header-only ABI
  change means consumers must rebuild against the new headers.

- **`rm_driver --print-functions`.** A new opt-in flag that appends the
  model's global-function values as trailing `.gdat` columns (after the
  observables). Off by default, mirroring BNGL's `print_functions=>1`:
  the default `.gdat` stays observables-only and byte-identical to what
  earlier RM versions emitted. The flag governs only `rm_driver`'s text
  output — the in-process `Result` API exposes the values regardless.

- **`tests/cpp/function_values_test.cpp`** — regression test for the new
  function surface: `function_names()` declaration order, the
  column-major shape of `Result::function_data`, per-sample algebraic
  consistency with the observables each function derives from (covering
  nested function-of-function settle order), live `get_function_values()`
  readback against `get_observable_values()`, the no-session throw, and
  the empty-not-absent function surface of a model with no functions.

- **Cooperative cancellation hook on `run()` / `simulate()` / `step_to()`.**
  Each of the three public entry points now accepts an optional
  `rulemonkey::CancelCallback` (a `std::function<bool()>`) that the SSA
  event loop polls roughly every 1024 events; returning `false` raises
  `rulemonkey::Cancelled` (a `std::runtime_error` subclass) at a safe
  between-event point.  Empty callbacks disable polling and pay no
  per-event overhead.  This unblocks the BNGsim `timeout` kwarg for the
  RuleMonkey backend (closes
  [#3](https://github.com/richardposner/RuleMonkey/issues/3)); the prior
  workaround of wrapping each evaluation in a subprocess can now go
  away.  Source-compatible — existing callers see only the defaulted
  parameter — but mangled-name ABI changes, so consumers must rebuild
  against the new headers.

- **`tests/cpp/cancellation_test.cpp`** — regression test for the four
  behavioral contracts the new hook adds: pre-cancelled callback throws
  on entry, `Cancelled` inherits `std::runtime_error`, mid-session
  `simulate()` cancellation leaves the session live with
  `current_time()` strictly inside the requested window and is
  recoverable via `destroy_session()` + re-`initialize()`, and an
  always-true callback produces a bit-identical trajectory to the
  no-callback path.

- **Species enumeration, canonical complex labeling, and `.species`
  output.** RuleMonkey can now enumerate the distinct chemical species
  in the live pool by graph isomorphism. A new DIY canonical-labeling
  core (`cpp/rulemonkey/canonical.{hpp,cpp}` — 1-WL color refinement
  plus individualization–refinement for symmetric residue such as rings
  and homo-oligomers; no nauty/bliss, preserving the cleanroom property)
  assigns each complex a canonical normalized-BNGL label.
  `RuleMonkeySimulator` gains `enumerate_species()` (returns `SpeciesRow`
  records — a new type in `types.hpp`), `write_species_file(path)`
  (BNG-format `.species` output, live species only, NFsim `-ss` parity —
  see [`docs/species_format.md`](docs/species_format.md)),
  `species_count(canonical_species)`, and `total_complex_count()`. A new
  `rm_driver --species <path>` flag writes the `.species` file from the
  command line. A cached-incremental labeling mode (per-complex cached
  label with dirty-bit invalidation in the structural mutators) is built
  and validated by a Debug/ASan-build invariant — cached label equals a
  from-scratch recompute, gated by the `RULEMONKEY_CANONICAL_CACHE_SELFCHECK`
  compile definition — awaiting its downstream consumer. Closes
  [#9](https://github.com/richardposner/RuleMonkey/issues/9) §2. New
  ctest cases `canonical_test`, `species_enumeration_test`. Header-only
  ABI change — consumers must rebuild against the new headers.

- **Session API: live expression evaluation and pattern-keyed species
  methods.** On an active session, `RuleMonkeySimulator` gains
  `evaluate_expression(expr, extra)` — compiles and evaluates an
  arbitrary BNGL expression against the live session (parameters,
  observables, global functions, and `time()`/`t`; an optional `extra`
  map shadows those names on clash) — and four pattern-keyed species
  methods, `get_species_count` / `add_species` / `remove_species` /
  `set_species_count`, each taking a BNGL species-pattern string. A new
  runtime BNGL species-pattern parser (`cpp/rulemonkey/pattern_parser.{hpp,cpp}`)
  backs the latter four: it accepts exact, fully-specified, connected
  species (every component listed, stateful components with a concrete
  `~state`, numeric bonds) and rejects partial patterns (`!+` / `!?` /
  omitted components). `get_species_count` canonicalizes the parsed
  species and reuses the `species_count` lookup above;
  `add_`/`remove_`/`set_` resync all rule propensities after the
  structural change. Closes
  [#9](https://github.com/richardposner/RuleMonkey/issues/9) §1 (and,
  with §2 above and §3 — which needed no work — issue #9 in full). New
  ctest cases `evaluate_expression_test`, `pattern_parser_test`,
  `species_methods_test`. Header-only ABI change — consumers must
  rebuild against the new headers.

### Changed

- **Expression evaluator: hand-rolled parser replaced with ExprTk.** The
  BNGL rate-law / function / parameter math evaluator (`expr_eval`) is now
  [ExprTk](https://www.partow.net/programming/exprtk/), via the
  `bngsim::ExprTkEvaluator` wrapper RuleMonkey shares with its BNGsim
  integration host. All four expression consumers — global functions,
  rate-law ASTs, the simulator parameter cascade, and local functions —
  moved at once; the hand-rolled recursive-descent parser and `AstNode`
  tree-walker are gone. Expression evaluation is ~16–30% faster per call
  on function-rate models (no effect on mass-action); SSA trajectories
  are bit-identical to 3.1.x. Closes
  [#6](https://github.com/richardposner/RuleMonkey/issues/6). No public
  API or header change. Build note: ExprTk is vendored under
  `third_party/` and compiled only in a standalone build — a CMake gate
  (`if(TARGET bngsim::expression)`) links the host's copy inside a BNGsim
  build instead. `scripts/vendor_exprtk.py --check` guards the vendored
  copy against drift from its pinned BNGsim commit.

- **CMake vendoring defaults.** The minimum CMake version is now 3.20.
  `RULEMONKEY_BUILD_TESTS` and `RULEMONKEY_BUILD_CLI` default to
  `PROJECT_IS_TOP_LEVEL`, `RULEMONKEY_WARNINGS_AS_ERRORS` defaults off
  when RuleMonkey is added as a subdirectory, and tests no longer depend
  on `CMAKE_SOURCE_DIR`.

- **Local-function rate laws: redundant per-molecule observable
  re-evaluation eliminated.** On models with local-function rate laws,
  `evaluate_local_rate` recomputed each rule's local observables from
  scratch (`count_embeddings_*`) for every affected molecule on every
  event — up to ~75% of wall time on local-function-heavy models.
  `evaluate_observable_on` now routes tracked `Molecules`-type
  observables through the per-molecule `obs_mol_contrib` table that the
  species-observable incremental machinery already maintains and
  refreshes before the propensity recompute each event: per-molecule
  scope becomes a table read, complex-wide scope a sum over the complex
  — no embedding counts. A from-scratch recompute remains as a
  bounds-checked fallback, and a Debug/ASan-build invariant (gated by
  the `RULEMONKEY_LOCAL_OBS_SELFCHECK` compile definition) cross-checks
  the fast path against it. Wall-time reductions: `isingspin_localfcn`
  71%, `ANx` 20%, `AN` 16%, `t3` 9%. Closes
  [#10](https://github.com/richardposner/RuleMonkey/issues/10). No
  public API or header change; SSA trajectories are bit-identical.

## [3.1.2] — 2026-05-02

### Added

- **`docs/internals.md`** — engine-internals reading guide for
  contributors about to modify `cpp/rulemonkey/engine.cpp`.  Covers
  the SSA event loop, the three pattern-matching layers
  (`count_embeddings_single`, `count_multi_mol_fast`,
  `count_2mol_1bond_fc`), complex tracking on bind/unbind, propensity
  computation and `incremental_update`, the 2-mol/1-bond fast-path
  specialization, `fire_rule`'s OpType switch, and the five
  `select_reactants` paths.  Cites engine.cpp line ranges as anchors.

- **"Adding a new profile" recipe in `engine_profile.hpp`.** Five
  mechanical steps to wire a gate, struct, member, increment site,
  and report function for a new hot path.  Existing per-profile gate
  comments and field-level documentation were already strong; the
  missing piece was a contributor recipe.

- **`tests/cpp/error_paths_test.cpp`** — pins down that the
  documented public-API error surfaces throw `std::runtime_error`
  (not `std::exception`, not silent failure) for: missing XML file,
  malformed XML, unknown `set_param` name, and the four mutators
  that reject calls while a session is active (`set_param`,
  `clear_param_overrides`, `set_molecule_limit`,
  `set_block_same_complex_binding`).  Previously these paths
  existed in `simulator.cpp` but were only exercised indirectly by
  the corpus parity tests.

- **`harness/perf_diff.py`** — diffs per-model wall-time between two
  `feature_coverage_report.md` files.  Sorts by absolute `Δ%`;
  flags ±15% as `SLOWER` / `FASTER`; marks `NEW` / `GONE` for
  models present on only one side.  Companion `.github/workflows/perf-diff.yml`
  runs the full feature_coverage benchmark on both PR base and HEAD
  on the same runner (controls hardware variance) and uploads the
  diff as an artifact.  Not a hard gate — shared GitHub runners are
  noisy enough that single-model deltas of 30%+ come from
  neighbour-VM contention rather than real regressions.

### Changed

- **`-Werror` is on by default** for the in-tree build, gated by
  `RULEMONKEY_WARNINGS_AS_ERRORS=ON`.  Default ON so a stray warning
  shows up on the developer's machine before it lands in CI.
  Downstream consumers building RM as a subdirectory or against an
  installed package can opt out with
  `-DRULEMONKEY_WARNINGS_AS_ERRORS=OFF` if their toolchain flags
  things ours does not.  Verified clean against AppleClang 17;
  CI exercises Linux clang and gcc.

- **CI `asan` job is now a Linux + macOS matrix.** Same code, same
  compiler family (clang), but different stdlib (libstdc++ vs
  libc++) and different sanitizer-runtime image — exactly the
  divergence that hides UB on one platform and reveals it on the
  other.  The CI step sets
  `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1` and
  `ASAN_OPTIONS=detect_leaks=0` to keep diagnostic output uniform
  across platforms.

## [3.1.1] — 2026-04-30

### Added

- **Schema fingerprint on `save_state` / `load_state`.** The pool
  serialization keys molecule and component instances by integer
  indices into `Model::molecule_types` and `MoleculeType::components`,
  so a state file written against one XML can be read against a
  structurally different XML without runtime errors but with every
  index referring to a different schema slot — silently corrupt
  trajectories.  `save_state` now embeds an FNV-1a 64-bit hash over
  the canonical schema text (molecule type names, ordered component
  names, ordered allowed states); `load_state` recomputes the hash
  and throws on mismatch with both digests in the error message.
  Parameter values, rate constants, and seed species do NOT
  participate, so a checkpoint can still resume with mutated
  `set_param` overrides.  State file marker bumped `RM_STATE_V1` →
  `RM_STATE_V2`; V1 files are refused explicitly with a "re-save
  with this build" message.

- **`tests/cpp/save_load_test.cpp`** — new ctest suite covering
  (a) round-trip equivalence of split-run continuation vs an
  uninterrupted run, (b) fingerprint-mismatch refusal across two
  structurally different XMLs, (c) explicit V1 marker rejection.

- **Regression coverage in `tests/cpp/set_param_test.cpp`** and a new
  `tests/cpp/derived_param_model.xml` fixture — two-layer derived-
  parameter chains (`A_tot = A_base * A_factor`,
  `kp = kp_base * kp_mult`) plus get_parameter-coherence and
  unknown-name-rejection cases. Each new assertion was verified to
  fail on the unfixed engine via stash-and-rerun.

### Changed

- **`set_param` validates parameter names against the loaded XML.**
  Typo'd names previously leaked into `param_overrides` as silent
  no-ops; they now throw `std::runtime_error("Unknown parameter
  '...'")`. Mirrors `get_parameter`'s existing throw on unknown
  names.

- **`expr_eval` builtin dispatch returns `std::optional<double>`.**
  `eval_builtin` previously used `quiet_NaN()` as the
  no-signature-matched sentinel, which the caller couldn't
  distinguish from a legitimate NaN result on out-of-domain input
  (`pow(-2, 0.5)`, `acos(2)`, `log10` / `log2` / `atan2` of
  out-of-domain input).  An ad-hoc allowlist on `{log, ln, sqrt}`
  preserved their NaN results; every other builtin's NaN fell
  through to variable lookup and surfaced as a confusing
  "unknown function 'pow'" error.  Switched the return type to
  `std::optional<double>`: a signature match returns the math
  result (NaN included), no match returns `nullopt`.  The caller
  now throws "wrong arity for builtin 'X'" rather than falling
  through, eliminating the NaN-as-sentinel pattern.

- **`CountMultiProfile` and `CmmFcProfile` are per-Engine.**
  These two profile structs (whose call sites are static free
  functions with no Engine pointer in scope) were file-scope mutable
  globals — first plain `inline`, then briefly `inline thread_local`
  as a one-keyword race fix.  TLS eliminated the concurrent-write
  race but preserved a separate cross-Engine accumulation issue:
  Engine B's report on the same thread would include Engine A's
  counts.  Now `CountMultiProfile* cm_prof` / `CmmFcProfile* fc_prof`
  are threaded through `count_multi_mol_fast`,
  `count_multi_mol_fast_generic`, and `count_2mol_1bond_fc`; both
  structs live as `Engine::Impl` members alongside the other six
  profile structs.  `report_count_multi(p)` and
  `report_cmm_fc(q, cm)` take their data by const reference.  Result:
  per-Engine reports show only that Engine's contributions even
  under BNGsim's ThreadPoolExecutor + PyBNF integration target where
  multiple `RuleMonkeySimulator` instances run concurrently in one
  process.  Default-build runtime cost: zero (every increment is
  inside `if constexpr (k*Profile)` and dead-strips).
  Dev-build runtime cost: one extra pointer in the call signatures.
  Output format unchanged.

- **Parameter forward-reference resolution iterates to fixed point.**
  `load_model` previously did a single retry pass after the initial
  resolution pass, which handled at most one level of forward
  reference.  BNG2 emits parameters in dependency order so this
  never bit in practice, but arbitrary XML declaring
  `P3 = 2*P2; P2 = P1; P1 = 1` in that order would have left `P3`
  stale.  Now iterates until either every value is stable or the cap
  (param-count + 4) is hit.

- **CONTRACT comment on `*_expr` fields in `model.hpp`.**  Each
  symbolic-source field (`rate_expr`, `mm_kcat_expr`, `mm_Km_expr`,
  `concentration_expr`) now carries an inline note saying it must be
  re-resolved in `RuleMonkeySimulator::Impl::apply_overrides`.
  Defensive against future parser extensions that add a 5th
  parameter-derived field and forget to wire it into the override
  cascade — exactly the regression that the 3.1.x `apply_overrides`
  fix was designed to close.

- **`asan` preset disables `RULEMONKEY_INSTALL`; CMakeLists refuses
  `RULEMONKEY_INSTALL=ON` with `RULEMONKEY_ENABLE_ASAN=ON`.**  The asan
  flags are PRIVATE compile / PUBLIC link on the `rulemonkey` target,
  so an asan-instrumented installed archive would propagate
  `-fsanitize=address,undefined` to every downstream
  `find_package(RuleMonkey)` consumer's final link line — failing
  outright unless the consumer also enables asan, and producing a
  binary that runs against the wrong runtime even when it links.
  Asan is dev-only; the supported `asan` preset now auto-disables
  install, and the build refuses the dangerous combo with an
  actionable error message pointing at `-DRULEMONKEY_INSTALL=OFF`.

- **Tier-0 refusal error strings in `scan_unsupported` no longer say
  "RM v1".**  The Tier-0 refusals for multi-mol / duplicate-type
  Fixed species emitted "RM v1 only supports …" / "RM v1 allows at
  most …" — a reader could mistake "v1" for RuleMonkey 1.x rather
  than the scope of the Fixed-species feature.  Tightened to "RM
  currently …" in the user-visible strings, the supporting comments
  in `simulator.cpp` and `model.hpp`, and the `edg_fixed_competition`
  test fixture comment (the docs-side change landed in the prior
  cycle).

- **`docs/model_semantics.md`**: new "Parameter overrides" section
  documents the cascade behavior and the unknown-name rejection;
  the parameter-resolution paragraph now correctly distinguishes
  parse-time fixed-point iteration from `apply_overrides`'s
  single-pass cascade.

- **Cross-references throughout the repo**: dropped wrong-direction
  pointer from `harness/benchmark_full.py` at "docs/FAILING_MODELS.md"
  (the canonical tier list is the inline `SMOKE_MODELS` /
  `GUARD_MODELS` Python lists), repointed three references to the
  out-of-tree `compute_noise_floor.py` at the artifact
  (`tests/reference/nfsim/noise_floor.tsv`) and its `PROVENANCE.md`,
  fixed a `docs/sprint_basicmodels_failures.md` path that lived at
  `dev/`, and replaced a `harness/dev/` pointer in
  `docs/timing_comparison.md` with a pointer at the actual
  implementation (`init_incremental_observables` /
  `flush_species_incr_observables` in `cpp/rulemonkey/engine.cpp`).

### Removed

- **All references to the `nfsim-rm` development repository.**  That
  repo is being archived; this repo supersedes it.  Removed
  hardcoded `~/Code/nfsim-rm/build/NFsim` defaults from three
  harness scripts (`benchmark_feature_coverage.py`,
  `benchmark_rm_vs_nfsim_timing.py`, `generate_basicmodels_refs.py`)
  — `NFSIM_BIN` must now be set explicitly when regenerating
  references.  Stripped `nfsim-rm` cross-references from
  `harness/benchmark_full.py`, `tests/reference/basicmodels/PROVENANCE.md`,
  and `tests/reference/nfsim/PROVENANCE.md`.  The "Regen tooling"
  section of the latter is rewritten to honestly state that the
  regeneration scripts are not currently in this repo's tree, and
  that `mean.tsv` / `std.tsv` / `tint.tsv` / `noise_floor.tsv` are
  treated as frozen artifacts.

- **Dead pytest config in `pyproject.toml`.** The
  `[tool.pytest.ini_options]` block declared
  `testpaths = ["tests", "harness"]`, but `tests/` is C++-only and
  `harness/` holds benchmark/research scripts — no `test_*.py`,
  `*_test.py`, or `conftest.py` exists anywhere.  Running `pytest`
  from the repo root collected zero tests, which is a misleading
  signal for an external reader.  Removed the config block and the
  unused `pytest>=8.0` dev dependency; the suite is C++ ctest plus
  harness-driven Python scripts.

- **Dead helper functions and locals in `simulator.cpp`.**
  Three unused free functions in the XML-parser anonymous namespace
  (`need_child`, `has_attr`, `any_rule_has_child`) and two unused
  local variables (`rp_start_0`, `rp_start_1` inside the
  same-components detection) had been triggering compiler
  `-Wunused-function` / `-Wunused-variable` warnings on every clean
  build.  Removed; the library now compiles warning-free under both
  the `release` and `asan` presets.

### Fixed

- **`save_state` / `load_state` had no XML-mismatch guard.** The
  public docstring promised "the model XML must match the one used
  to save the state" but nothing enforced it; loading state from a
  structurally different XML produced silently corrupt trajectories
  rather than an error.  See "Schema fingerprint" under Added above
  for the fix.

- **Null-deref window in `parse_pattern` species-bonds fallback.**
  `<Species>` parsing fell back to `find_child(*mol_list,
  "ListOfBonds")` when no top-level `<ListOfBonds>` existed, but
  dereferenced `*mol_list` unconditionally — a degenerate
  `<Species>` without `<ListOfMolecules>` would null-deref.  BNG2
  doesn't emit such species, but hand-crafted XML or a future
  emitter could trip it.  Guarded with `if (!bl && mol_list)`.

- **Confusing arity-mismatch errors from `expr_eval` builtins.**
  See "expr_eval builtin dispatch" under Changed above.

- **`get_parameter` returned the parsed-at-load value between
  `set_param` and the next `run()` / `initialize()`.** The
  override map only synced into `model.parameters` inside
  `apply_overrides()`, which only ran on session start. Embedders
  querying overrides via `get_parameter()` between runs saw stale
  values. `set_param` and `clear_param_overrides` now invoke a
  light `sync_parameters()` so the public read is coherent
  immediately.

- **Derived parameter expressions (`B = 2*A`) did not cascade
  through `set_param` overrides.** Parameter values were resolved
  once at XML parse time and the override map only splatted the
  literal name's value, leaving downstream derivations frozen at
  their parsed numeric. Captured the symbolic expression for each
  declared parameter at parse time (`Model::parameter_exprs`) and
  re-cascade in declaration order inside `sync_parameters()` so
  set_param on a base parameter propagates to every derived
  parameter that references it. Override on a derived parameter
  still wins (skips the expression for that name).

### Fixed (docs)

- **CHANGELOG 3.0.0 model count off by one.** The 3.0.0 entry said
  "51 BNGL feature-coverage models"; `git ls-tree v3.0.0 --
  tests/models/feature_coverage/` counts 52 `.bngl` files.  Corrected.

- **README pointer to the find_package / add_subdirectory snippet.**
  The "Embedding (C++ API)" section pointed readers at
  `examples/CMakeLists.txt` for the CMake consumption snippet, but
  that file is two lines (`add_executable` + `target_link_libraries`).
  The actual snippets live in the doc-comment header of
  `examples/embed.cpp`.  Updated the pointer.

- **`docs/model_semantics.md` "RM v1" wording.**  The Tier-0 refusals
  table for multi-molecule and duplicate Fixed species said "RM v1
  only supports …" / "RM v1 allows at most …".  RM is at 3.x; a
  reader could mistake "v1" for RuleMonkey 1.x rather than the v1
  scope of the Fixed-species feature itself.  Wording tightened to
  "RM currently …" (this cycle extended the same tightening to the
  user-visible error strings — see Changed above).

## [3.1.0] — 2026-04-29

### Fixed

- **Self-binding propensity under bscb under-counted by `(N-1)/N`**
  (`9f25bba`). `compute_propensity` was subtracting within-molecule
  pair contributions (`extra_eff`) at propensity time AND
  `select_reactants` was rejecting `mol_a == mol_b` at sample time —
  the same self-pairs were removed twice. Hetero-binding was
  unaffected (`extra_eff` is naturally zero across distinct molecule
  types); the bias only appeared on `A+A` shapes (both symmetric
  `A(c)+A(c)` and asymmetric same-type `A(l)+A(r)`). Hidden under
  the standard 20-rep 5σ benchmark noise floor; emerged at 100+
  reps. RM-vs-NFsim avg-z dropped from ~−1.0 to ~−0.2 across the
  affected models post-fix; vs deterministic ODE on
  `combo_addbond_connected`, RM moved from z=−3.21 to z=−1.64 (now
  better than NFsim's z=−2.02). Surfaced by the new `edg_*` stress
  suite at 500 reps. Same bias also affected the existing
  `combo_addbond_connected` corpus model.

- **MM(kcat, Km) rate law was silently zero-rate** (`6421017`).
  The XML loader parsed `RateLawType::MM` and stored `mm_kcat` /
  `mm_Km` on the rule, but the engine never read those fields —
  every MM rule ran at zero propensity. Confirmed live: an MM rule
  on a 100-substrate / 5-enzyme system left S unchanged at 100
  forever in RM, while NFsim depleted S to ~10 by t=30. Now uses
  NFsim's QSS formula `sFree = 0.5·((S−Km−E) + √((S−Km−E)² + 4·Km·S))`,
  `a = kcat·sFree·E/(Km+sFree)` (mirrors `MMRxnClass::update_a` in
  the NFsim source). Verified at 50 reps each: RM and NFsim agree
  within stochastic noise.

- **TFUN sentinel substitution + .tfun file resolution**
  (`cb03071`). Two bugs in RM's TFUN code path, both surfaced by
  the new `ft_tfun.bngl` test:
  - Sentinel name mismatch: RM looked for `__TFUN_VAL__` (single
    underscore) but BNG2 2.9.3 emits `__TFUN__VAL__` (double
    underscore). The dev branch `fix-tfun-has-tfuns-reset` reverts
    to the single-underscore form for the new lowercase `tfun()`
    syntax. RM now accepts both, longer match first.
  - File-resolution path: RM only searched relative to the XML
    directory; the harness lays out XML in `tests/.../xml/` with
    the `.tfun` next to the source BNGL one level up. RM now falls
    back to `<xml_dir>/..` so author-side and harness-side
    layouts both work.

- **Multi-mol Molecules observable counts on palindromic patterns
  with symmetric components** (`5d90724`). The BFS in
  `count_multi_molecule_embeddings` committed to the first valid
  partner embedding consistent with the walked bond and silently
  `count_multi_molecule_embeddings` committed to the first valid
  partner embedding consistent with the walked bond and silently
  dropped sym-equivalent alternatives. On a 5-mol palindromic
  observable like `B(c!1).R(b!1,a!2).A(r!2,r!3).R(b!4,a!3).B(c!4)`
  with a sym partner reached via a non-sym bond endpoint (the
  basicmodels v07 / r07 shape), this under-counted by exactly the
  partner's symmetry factor. Replaced the BFS body with a recursive
  enumerator that branches over every partner embedding consistent
  with the walked bond. Untouched: rule rates (different code path),
  `Species` observables (deduped by complex anyway), single-mol
  observables, and the 2-mol-1-bond fast path.

- **Multi-mol unimolecular rule rates over-counted on hosts with
  symmetric components** (`7472a07`). `count_multi_mol_fast` (the
  generic path; the 2-mol-1-bond specialization is gated off for
  this shape) called `count_embeddings_single` for the seed without
  `reacting_local`, so injective embeddings differing only in
  non-reacting sym slots were never deduped. On the basicmodels
  v02 / r02 unbind rule `X(y!1, p~0).Y(x!1) -> X(y, p~0) + Y(x)`
  this fired at 2× the BNG2-strict rate. Threaded `reacting_local`
  through `count_multi_mol_fast` → `count_multi_mol_fast_generic` →
  the seed-side `count_embeddings_single` call. Phos remains
  correct (mult=2): StateChange targets the matched p, so the two
  sym embeddings produce different keys under dedup and stay
  distinct.

- **Compile-time embedding correction was double-applied for
  multi-mol patterns after the seed-dedup fix** (`3423b0d`). The
  previous fix subsumed the work `compute_embedding_correction_multimol`
  was doing, so applying both halved the rate when the pattern had
  sym non-reacting components (the basicmodels v18 / r18 shape).
  Set `embedding_correction_a/_b = 1.0` for multi-mol (mirroring
  single-mol, which always did this). Removed
  `compute_embedding_correction[_multimol]` and `_impl` —
  ~110 lines of dead code.

### Added

- **`edg_*` stress-test suite — 20 honest probes designed to break
  RM** (`38d2087`, `6617a84`, `563495b`). Targets feature
  combinations not covered by the existing `ft_*` / `combo_*`
  suite: state-increment ladders, synthesis-into-pre-bonded
  complexes, time-explicit rates, pattern-level local functions,
  ternary embeddings, branched aggregates, multi-Fixed competition,
  zero-rate edge cases, and several `A+A` self-binding shapes that
  were hiding the propensity bug above. 18 models use BNG2 ODE as
  the deterministic verdict reference; the two polymer-style models
  (`edg_pattern_local_fcn`, `edg_branched_polymer`) use 100-rep
  NFsim refs since their network generation is intractable. Per-
  model rationale and 500-rep verification table at
  `tests/models/feature_coverage/EDG_RATIONALE.md`.

- **Tier-0 refusal for Sat / Hill / FunctionProduct rate laws**
  (`13bb424`). The rule loader recognised only `Ele`, `Function`,
  and `MM`; everything else fell through to the default Ele type
  with `rate_value=0.0`, so rules using `Sat()` / `Hill()` /
  `FunctionProduct()` silently produced zero propensity and never
  fired. RM now refuses loudly. Each error names the offending
  rule id and gives per-type guidance: Sat → "use MM instead"
  (mirroring NFsim's own policy at `NFinput.cpp:2459`); Hill →
  "use generate_network + ODE"; FunctionProduct → "rewrite as a
  single Function".

- **Feature-coverage tests for MM and TFUN** (`6421017`,
  `cb03071`).  `ft_mm_ratelaw.bngl` exercises `MM(kcat,Km)`
  against NFsim; `ft_tfun.bngl` exercises the new lowercase
  `tfun()` syntax against BNG dev-branch ODE (set
  `BNG2=$HOME/Code/bionetgen/bng2/BNG2.pl` to regenerate). Both
  code paths now have regression coverage; both exposed real RM
  bugs while being authored.

- **`examples/embed.cpp` + `examples/CMakeLists.txt`**
  (`a797b81`).  Minimal compilable C++ embedding example showing
  both stateless `run()` and stateful session usage. Off by
  default; opt in via `cmake -DRULEMONKEY_BUILD_EXAMPLES=ON`.

- Three feature_coverage regression tests pinning the sym-K shapes
  fixed above:
  - `ft_multimol_sym_obs.bngl` — 5-mol palindromic observable with
    sym partner (the r07 shape).
  - `ft_multimol_unimol_unbind_sym.bngl` — multi-mol unimolecular
    unbind on a host with sym components, where operations don't
    differentiate the embeddings (the r02 shape).
  - `ft_multimol_pattern_sym_nonreacting.bngl` — multi-mol pattern
    with sym non-reacting components on the seed (the r18 shape,
    catches the embedding-correction × dedup double-apply).
  Each was verified to fail pre-fix and pass post-fix via stash-
  and-rerun.

### Changed

- **README**: replaced the bare "Public API" snippet with a longer
  "Embedding (C++ API)" section that pairs stateless and session
  usage and points at the new example and public headers
  (`a797b81`).

- **`harness/benchmark_feature_coverage.py`**: added
  `_copy_aux_files()` to stage `*.tfun` next to the BNGL when
  invoking BNG2 / NFsim from a tempdir; `_run_one_nfsim_rep` now
  runs with `cwd=tmpdir` so NFsim's relative-path lookups
  resolve. New `RM_ONLY` set (currently empty) for any future
  model that has no third-party reference.

- **Two existing models cleaned up post-`edg_*` benchmark**
  (`6617a84`): `edg_fixed_competition` dropped a bogus
  `conserved Total_S = 90` invariant (S is consumed by catalysis,
  not conserved); `edg_ring_break_constraint` corrected
  `conserved A_total` from 30 → 40 (miscounted seed: 10×2-mer +
  5×4-mer = 40 A's); `edg_deep_param_chain` magnitudes bumped so
  the default 5-rep ODE comparison is stable. Harness routes
  `edg_time_dependent_rate` and `edg_deep_param_chain` through
  ODE verdict (NFsim rejects `time()` and function-of-function
  chains).

- `tests/reference/basicmodels/PROVENANCE.md` rewritten to lead
  with what the suite *is* (29 imported tests, source, reference
  flow) and treat the seven upstream NFsim tests not carried over
  as a clearly-labeled appendix grouped by reason.
  `harness/basicmodels.py` and
  `harness/generate_basicmodels_refs.py` docstrings tightened to
  a one-line origin pointer.

### Removed

- **Dead `extra_eff` machinery** (`d061f18`). After the self-
  binding propensity fix above, `compute_extra()`,
  `PerMolRuleData::extra`, `RuleState::total_extra`, and
  `extra_eff` in `compute_propensity` became unused — within-mol
  pair removal is now handled at sample time by
  `select_reactants`, not at propensity time. 35 lines removed
  from `engine.cpp`.

- **Four upstream NFsim regression tests dropped from the
  basicmodels suite** (`85feae1`, `9fb2efb`). All four tested
  NFsim-specific behaviors that don't apply to RuleMonkey:
  - `r33` and `r35` pinned NFsim issues #22 / #21 ("occupied-
    site bond error") and #14 (RHS `.` between products that
    NFsim splits anyway). On the BNGL these tests carry,
    BNG2.pl's `generate_network` produces the chemistry-correct
    behavior (bound by free-B count for r33; zero reactions for
    r35) and RuleMonkey matches BNG2.pl. The NFsim references
    captured the historic NFsim quirks, which by design diverge
    from BNGL strict.
  - `r31` is a crash regression test with no `begin observables`
    block (the author's own comment: *"validation harness will
    run NFsim on this XML and ensure it doesn't crash"*).
  - `r34` includes a `begin observables` block but the author
    deliberately commented out the only line in it.

  After the removals the suite is clean **29 PASS / 0 FAIL /
  0 NO_MATCH**. Joins the pre-existing r27 / r28 / r36 in the
  PROVENANCE appendix.

### Verification

End-to-end benchmark state on 2026-04-29 (post-fix):

| Suite                                       | Result |
|---------------------------------------------|---|
| `feature_coverage` (77 models, --reps 5)    | 77 PASS / 0 FAIL |
| `benchmark_full --tier full` (71 corpus)    | 71 PASS / 0 FAIL |
| `nfsim_basicmodels`         (29 models)     | 29 PASS / 0 FAIL |

177 / 177 models PASS RM-vs-NFsim z-score (or RM-vs-ODE rel-err
for `NFSIM_UNRELIABLE` models) post-fix.

## [3.0.0] — 2026-04-26

First release of the cleanroom C++17 rewrite. Not source-, ABI-, or
CLI-compatible with RuleMonkey 2.0.25.

### Added
- Cleanroom C++17 simulation engine (`librulemonkey`) with no external
  dependencies beyond the standard library — including an in-house XML
  parser, so neither TinyXML nor any other third-party XML library is
  required.
- Public C++ API at `include/rulemonkey/{simulator,types}.hpp` exposing
  `rulemonkey::RuleMonkeySimulator` for in-process embedding (init / run /
  step_to / simulate / add_molecules / set_param / save_state / load_state).
- `rm_driver` batch CLI emitting `.gdat`-format trajectories.
- Test corpora under `tests/models/`:
  - `feature_coverage/` — 52 BNGL feature-coverage models with invariants
    and golden values.
  - `corpus/` — 71 real-world rule-based models for efficiency and
    correctness benchmarking.
  - `nfsim_basicmodels/` — 36 models from the NFsim parity suite.
- 100-replicate ensemble reference trajectories under
  `tests/reference/nfsim/` (regenerated 2026-04-10) — 69 of 71 models
  from a gold-standard NFsim build, with `toy_jim` and `rm_tlbr_rings`
  replaced by hand-rolled Gillespie SSA where NFsim was confirmed to
  produce incorrect output. SSA scripts under `harness/ssa/`. See
  `tests/reference/nfsim/PROVENANCE.md` for the full provenance and
  per-model exceptions table.
- Python harness scripts under `harness/` for end-to-end benchmarking
  and validation.
- CMake (≥3.25) build with Ninja generator and configurable presets;
  smoke test wired into CTest.
- GitHub Actions CI for Linux and macOS.

### Changed
- License: **GPLv3 → MIT.** Cleanroom code reuses no legacy source.
- Build system: **autotools → CMake** with Ninja.
- Engine language: **C → C++17.**
- Default semantics: strict BNGL `block_same_complex_binding` is now on
  by default; pass `-no-bscb` for compatibility with NFsim runs that
  omitted `-bscb`.

### Removed
- Legacy C implementation (RuleMonkey 2.0.25). Preserved in the parent
  fork's git history (`richardposner/RuleMonkey`).
- Vendored `dSFMT-1.3` and `nauty22`. The cleanroom uses
  `std::mersenne_twister_engine` for RNG and **does not currently
  exploit graph canonical labeling** for complex/species identification.
  Re-introducing canonical labeling is a candidate optimization for a
  future minor release.

### Known limitations
- No Python bindings yet. Python access is via the `rm_driver`
  subprocess. Native bindings (`pybind11` + `scikit-build-core`) are
  planned for 3.1.0 alongside the BNGsim integration.
- Compartments are refused at Tier 0 (exit code 2). Volume scaling and
  surface chemistry remain open work.
- Arrhenius rate laws and a small set of unsupported BNGL constructs
  cause hard refusals; pass `--ignore-unsupported` to demote to
  warnings for testing.

### Lineage
The legacy implementation, RuleMonkey 2.0.25, was introduced in:

> Colvin J, Monine MI, Gutenkunst RN, Hlavacek WS, Von Hoff DD, Posner
> RG. *RuleMonkey: software for stochastic simulation of rule-based
> models.* BMC Bioinformatics 11:404 (2010). PMID: 20673321.

[Unreleased]: https://github.com/richardposner/RuleMonkey/compare/v3.17.0...HEAD
[3.17.0]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.17.0
[3.16.0]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.16.0
[3.15.1]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.15.1
[3.15.0]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.15.0
[3.14.3]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.14.3
[3.14.2]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.14.2
[3.14.1]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.14.1
[3.14.0]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.14.0
[3.13.0]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.13.0
[3.12.0]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.12.0
[3.11.0]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.11.0
[3.10.1]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.10.1
[3.10.0]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.10.0
[3.9.0]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.9.0
[3.8.1]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.8.1
[3.8.0]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.8.0
[3.7.0]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.7.0
[3.6.1]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.6.1
[3.6.0]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.6.0
[3.5.0]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.5.0
[3.4.0]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.4.0
[3.3.0]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.3.0
[3.2.1]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.2.1
[3.2.0]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.2.0
[3.1.2]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.1.2
[3.1.1]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.1.1
[3.1.0]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.1.0
[3.0.0]: https://github.com/richardposner/RuleMonkey/releases/tag/v3.0.0
