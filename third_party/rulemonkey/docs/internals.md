# RuleMonkey internals

Reading guide for the SSA engine. Targets a reader who is about to modify
`cpp/rulemonkey/engine.cpp` and wants to know where load-bearing code lives
and why it is shaped the way it is. All line numbers are relative to
`engine.cpp` at the time of writing — they will drift; treat them as anchors,
grep for the function name to confirm.

For BNGL semantics and what is supported / refused, see `model_semantics.md`.
For the dev-time profiler, see the preamble in `cpp/rulemonkey/engine_profile.hpp`.

## Session build

`Engine::initialize` (near the bottom of `engine.cpp`) runs four steps,
and their order is load-bearing:

1. `init_species` — build the pool from the seed species.
2. `init_incremental_observables` — classify each observable, build the
   tracker's per-molecule contrib table and per-complex pass flags, and
   settle `obs_values` for every tracked observable out of those tables
   (`seed_tracked_obs_values`).
3. `compute_observables(skip_tracked)` — the from-scratch walk, now only
   for the observables the tracker does not keep.
4. `init_rule_states` — needs `obs_values` settled, because a Function
   rate law reads it.

Step 2 comes before step 3 on purpose. Building the tracker's tables
costs exactly the per-molecule embedding counts a full observable walk
costs, so running the walk first and the tracker second counted every
tracked observable twice — half of session build on a large pool
(issue #65). It reads only the model and the pool, so it does not mind
running before the other two.

Both step 2's seeding and the per-event delta path go through
`tracked_obs_contrib`, which owns the dispatch: a structurally
unconstrained pattern (`T()`) contributes one per molecule of its type
with no matching at all, a 2-molecule/1-bond pattern takes the
`count_2mol_1bond_fc` specialization, and the rest fall to the generic
BFS. Keep them on the shared routine — seeding used to write its own
call and silently missed both shortcuts.

`kLocalObsTrackInvariant` (Debug and ASan) proves the seeded values
against a from-scratch walk at init, in addition to its original job on
`evaluate_observable_on`.

### Step 1 — the seed walk

`init_species` runs in two passes. The first resolves each seed species
into a `SeedTemplate`: the molecule types to create, the (component
slot, state index) pairs to pin, and the bond endpoints, all of them
already mapped through `build_comp_mapping` from the species XML's
component order into the molecule type's declaration order. The second
stamps out the copies. Nothing in a template depends on which copy is
being made, so resolving one per copy — which is what this used to do —
rebuilt a name-keyed `unordered_map` per molecule per copy, and was
about a sixth of session build on a million-molecule pool (issue #67).
A change here that leaves copy 1 right and copies 2..N wrong is the
failure mode; `seed_build_test` is the gate.

The first pass also totals the seed: molecules, components, and
molecules per type. `AgentPool::reserve_for_seed` takes those and
reserves every arena the walk grows, which otherwise doubles its way
through the build — `molecules_` most expensively, since each element
carries a vector. It is a capacity hint and nothing more: a total that
is short, or that does not fit the `int` the pool addresses molecules
with, costs only the growth it failed to pre-empt.

### Step 4 — the per-rule tables

`init_rule_states` settles each rule's shape (which reactant slots it
has, whether its rate law is local, whether either slot is pure context)
and then hands it to `rescan_all_molecules_for_rule`, which sizes that
rule's per-molecule tables by the molecule arena and fills them.

Those tables are **two** vectors, both indexed by molecule id and kept
exactly the same length:

- `mol_data` (`PerMolRuleData`, 8 bytes) — the two slots' embedding
  counts. Every rule with a reactant pattern molecule to seed on carries
  one.
- `mol_aux` (`PerMolRuleAux`, 64 bytes) — the shared-component split,
  the four local-rate fields, and the pure-context complex ids. Only
  allocated where `RuleState::needs_mol_aux` says the rule's shape reads
  one; left empty otherwise.

The row width is what a rule's table costs, once per molecule in the
pool, in zeroing at every session build and in residency for the whole
run. Before the split every rule paid the full 80-byte row, so a
unimolecular non-local rule with no pure-context slot — which reads two
of the eleven fields — cost 373 MB and about 0.1 s per session build on
a 4.7e6-molecule pool for a table it wrote a handful of entries of
(issue #71). Two things follow for anyone editing this:

- Every site that grows one table must grow the other, which is what
  `grow_mol_tables` is for. A `mol_aux` shorter than `mol_data` is an
  out-of-bounds read on the next event, not a wrong number.
- `rule_needs_mol_aux` is the single definition of which shapes get the
  wide row. Reading a `mol_aux` field from a path a shape outside that
  predicate can reach is the other way to break this.

A row starts at zero, which is the right answer for a molecule of a type
the rule cannot seed on. A molecule of a seed type born since the rescan
gets its row from the event that made it: it is stamped as changed in every
component, so every rule over its type computes it (see "Site index").

Two rules never get either table: an n-ary rule (three or more reactant
patterns), whose counts live on `NaryState`, and a rule with no reactant
pattern molecule to seed on (issue #68). Every indexed read of
`mol_data` bounds-checks against its size or grows it first, so an empty
table gives the same "no entry for this molecule" answer a zeroed one
does.

`rule_table_shape_test` is the gate: one rule of each shape over
molecules made after the session build sized the tables, each arm priced
against an analytic reference.

#### What the tables hold

The row width is settled; the **sizing** is not. Both tables are
`assign(pool.molecule_count(), ...)` — the whole molecule arena, per rule
— and so is the Fenwick sampler a slot gets once its type population
passes `FENWICK_THRESHOLD`, and so are an n-ary rule's per-slot `counts`
(plus `raw` / `cx_of` on its context slots). None of that is a function
of the population the rule can actually see: a rule whose seed type holds
one molecule out of four million is charged for four million rows.

`RuleTableBytes` / `rule_table_bytes` account for what that comes to, and
the `[RM tables]` block prints it per rule and per model at the end of a
run, alongside the existing `[RM timing]` and `[RM per-rule]` blocks but
under its own `RM_PRINT_TABLES=1` gate — `reach` below walks each rule's
seed-type populations, and `RM_PRINT_TIMING` is what the wall-clock
harnesses set on every replicate:

```
[RM tables] arena=8030 rules=26 tabled=26 bytes=13747584 (13.1 MB) mol=11948640 sampler=1798944 reach_bytes=12239584
  RR1 (_R1): rows=8030 reach=7530 mol=578160 sampler=128496
  ...
```

Three things about the numbers.

They count rows *written* (`size()`), not rows allocated (`capacity()`).
Everything in `[0, size)` has been written by the `assign` that sized the
table or the `resize` that grew it, so it is resident; the tail up to
`capacity()` is address space the geometric growth of `resize(mid + 1)`
reserved and nothing has touched. Counting capacity put several corpus
models over 100% of their own peak RSS, which is the tell. So this is a
floor on what the tables cost, which is the right side to err on for an
argument that they are too big.

`reach_bytes` is the same total with every table cut to the highest live
molecule id its rule can index — one past the top of its seed types'
populations. Issue #71 names sizing the tables that way as the obvious
shortcut and warns it does not generalize; `reach_bytes` is what makes
that warning a number.

Read it as a bound on what a table *needs*, not on what sizing it that
way *delivers*. Building the tables at `reach` is safe — every read
bounds-checks or grows first — but it does not hold for a rule outside the
site index: `incremental_update` hands it every molecule an event touched
and grows its table to cover it whatever its type, so the table converges
on the arena regardless. A molecule of a type neither slot seeds on scores
zero on both counts forever; its row exists only because the loop made
one. Measured before there was an index: sizing by reach alone kept 83.7%
of the bytes over the sweep against the 59.2% `reach_bytes` implies, and
`CaMKII_holo` kept all of a table its rules reach 8.5% of. An indexed rule
(issue #134) grows its table only for molecules of its own seed types.

The per-complex tallies (`PerCxTally`) are deliberately not counted: they
are sized by matching complexes rather than by the arena, so they are not
part of the product this measures.

`harness/rule_table_footprint.py` sweeps the three corpora with it,
pairing each model's table footprint against the peak RSS of its own
`rm_driver` process. What that sweep found, over all 189 models: on the
26 whose arena reaches 10 000 molecules the median share of peak RSS
held in these tables is 48.6%, and six are over 90% — `tcr_gen27ind33`
is 158 rules over 155 471 molecules and holds 887 MB of a 956 MB peak.
The unit cost is 44 bytes per (rule holding a table x arena row) at the
median, and a quarter of the total is Fenwick samplers. `rule_table_footprint_test` is the gate on the
accounting itself, and pins each rule shape's row width exactly: a field
added to either per-molecule struct is a byte per molecule per rule of
resident memory for the whole run, which is the change issue #71 says has
to be made deliberately.

## SSA event loop

Public entry: `Engine::run` (lines 7099–7103) → `Impl::run_ssa`
(lines 6501–7079). One iteration of the loop:

1. Recompute total propensity if a baseline-flush is due (line 6577).
   Propensity is otherwise maintained by delta-updates from
   `incremental_update`. A flush is due every 4,096 events, to absorb
   floating-point drift over long runs. It is also due sooner, whenever
   the drift the running sum could carry exceeds 1e-10 of the total
   (issue #150). That bound is epsilon × (writes that changed a
   propensity since the last flush) × (largest total held since then).
   It matters when the total falls far below its high water, as when a
   fast channel empties beside a slow one. A local-rate rule's own sums
   over its molecules or complexes go by the same bound, each on its own
   (`settle_local_sum`, issue #226), since the flush adds up the
   propensities those sums give.
2. Sample a Δt via exponential draw on `total_propensity` (line 6605).
   When a rate law reads `time` (`clock_rules` is non-empty, issue #86),
   the same Exp(1) draw is spent against the hazard integrated over time
   instead (`next_clocked_event_time`), since such a propensity moves
   between events.
3. Record observables for any sample times the step crosses (line 6609).
4. Sample a rule index, weighted by per-rule propensity (lines 6625–6661).
5. `select_reactants` — pick the actual molecules and embeddings to fire
   on (line 6665).
6. `fire_rule` — apply the rule's ops, mark affected molecules
   (line 6912).
7. Update species-observable counts incrementally (line 6978).
8. `incremental_update` — recompute propensity for rules whose
   counts could have changed (line 6984).

Per-phase chrono (`timing_sample`, `timing_fire`, `timing_obs`,
`timing_update`, `timing_record`, lines 6987–6990) is always-on and cheap;
the deeper profile structs in `engine_profile.hpp` are dev-time only.

## Pattern matching

The engine matches BNGL patterns onto the live molecule pool by
enumerating injective mappings that respect type, internal-state, and
bond constraints. Three layers:

- `count_embeddings_single` — single-molecule patterns.
  Deduplicates mappings that differ only in non-reacting components
  (`reacting_local` parameter), matching NFsim's convention so propensity
  is invariant under reordering of inert sites. It works on
  `PatternMolecule::compiled` (issue #130): for each pattern component, a
  64-bit mask of the type's components it can map to, with the state and
  bond it asks for. `load_model` fills it for reactant, include / exclude
  and observable patterns (`compile_patterns`), never during a run. A
  molecule type or pattern of more than 64 components has none and takes
  `count_embeddings_single_reference`, the matcher as it was before.
- `count_multi_mol_fast` dispatcher — checks `FastMatchSlot.enabled`.
  If on, dispatches to the 2-mol/1-bond fast path; otherwise a slot with
  a reaction center goes to `count_slot_instances` and a pure-context
  slot to the generic body.
- `count_slot_instances` / `collect_slot_instances` — multi-molecule
  patterns with a reaction center (issue #88). `walk_slot_embeddings`
  enumerates every whole match from the seed, walking the *pattern*
  adjacency graph (`PatternAdj`) and branching over every partner
  embedding consistent with the bond it walked; the matches are then
  collapsed by `center_image`, the actual components and molecules the
  rule's center (`SlotCenter`) lands on. The count is the number of
  distinct images. The seed is chosen by `slot_seed` — in the center, or
  on a per-molecule tag — and is generally not the slot's first molecule;
  `RuleState::seed_pat_a/_b` and `NaryState::slot_seed` hold it, and
  `slot_begin`/`slot_end` bound the slot.
- `count_slot_product` — patterns of two pieces that no pattern bond joins,
  such as the `L(r).R(l)` of a ring closure (issue #174). The count at a seed
  is the matches of the seed's own piece times the matches of the other piece
  in the seed's complex. The second number is the same for every seed of the
  complex, so `rest_in_complex` counts it once per rule and event, where
  `count_slot_instances` goes over the whole complex again for each seed.
  `build_slot_product` takes a slot if the pieces share no molecule type and
  each has a part of the reaction center, in a rule with one or two reactants
  and no local rate. Draws still go through `collect_slot_instances`.
- `count_ctx_walk` — pure-context multi-molecule patterns that the generic
  body below could miss a match of: those the pattern's own bonds do not
  join (issue #216), and those they join through a molecule with two or more
  sites the next bond could use (issue #236, `slot_has_partner_choice`).
  `RuleState::ctx_walk_a/_b` and `NaryState::slot_walk` mark the slots. It
  runs `walk_slot_embeddings`, and the samplers draw from the same walk.
- `count_multi_mol_fast_generic` — the other pure-context multi-molecule
  patterns. Enumerates seed embeddings via `count_embeddings_single`, then BFS over
  the pattern adjacency graph, committing to the first consistent partner
  embedding. The recursion is over pattern molecules, not pool molecules;
  termination is guaranteed because the pattern graph is finite and
  visited.

### The 2-mol/1-bond fast path

`count_2mol_1bond_fc` (lines 1463–1697) is taken when `build_fastmatch_slot`
(lines 1257–1287) finds a pattern with: exactly 2 molecules, both with bond
degree 1, no self-bonds, and both sides fully constrained. The path skips
seed-side enumeration entirely — it iterates pre-computed seed bond
candidates and traces the existing pool bond to the partner instead of
running BFS. Reduces a frequent shape (`A(b!1).B(a!1)`) from
O(N_seed_embs · partner-BFS) to O(seed_bond_candidates).

The invariant gate `kFastMatchInvariant` (in `engine_profile.hpp`) runs
generic and fast in parallel and asserts equality — flip it on while
refactoring either path, off before benchmarking.
`kSingleMatchInvariant` does the same for `count_embeddings_single`
against `count_embeddings_single_reference`: the count and the list of
assignments must agree, in order, since the samplers index that list with
a random draw. `kSlotProductInvariant` checks `count_slot_product` against
`count_slot_instances`, and is on wherever the recount audit is.

## Complex tracking

Each molecule belongs to a complex (a connected component of the
bond graph). `AgentPool`, in `cpp/rulemonkey/agent_pool.hpp`, maintains
complex membership and a per-complex cycle-bond count; the cycle count is
what lets `compute_propensity` classify same-complex bond candidates
without re-walking the graph.

- `add_bond` — sets bidirectional partners; if endpoints
  are in different complexes, calls `merge_complexes`; if same,
  increments the cycle count (the new bond closes a cycle).
- `merge_complexes` — the complex with more members keeps its id and takes
  in the other's (issue #132), so a molecule that joins a large aggregate
  costs one move, whichever end of the bond it is on.
- `remove_bond` — clears partners, then
  `split_complex_if_needed`.
- `split_complex_if_needed` — singleton complexes short-circuit.
  Otherwise two searches, one from each end of the bond, take turns a
  component at a time (`ends_still_joined`, issue #132). If they meet, the
  removed bond was a cycle edge — decrement cycle count. If one runs out
  first, it was a tree edge, and that search holds a whole piece: the piece
  gets a new id and a cycle count of `edges − vertices + 1`, and the rest
  keep the old id and the remainder. Parting two pieces so costs what the
  smaller one does. A cycle edge can still cost the length of its cycle.

Which piece keeps the id is therefore not a property of `mol_a` or `mol_b`,
and the order of a complex's member list says nothing. No count and no
probability may depend on either. A trajectory can, in two ways.
`walk_slot_embeddings`, for a piece no pattern bond joins, goes over
the members in list order, and a draw picks the r-th match: the matches are
equally likely in any order, but which one a random number picks changes. And
the local rates of a complex's molecules are added up in an order that
follows the list, so their sum can round differently.

`agent_pool_test` is the gate: it drives the pool through 20,000 random
edits and after each one checks the complexes, the cycle counts and the
change lists the engine drains against a fresh walk of the bond graph. It
then parts and joins a chain of 5,000 molecules, and checks that the cost is
the smaller piece's.

### Pool side tables

Four `AgentPool` lookups sit on the per-event path, so all four are O(1)
side tables rather than walks, and all four have an ordering or
bookkeeping contract a future edit can break silently:

- `type_mol_index_[type]` — the live molecules of one type. Removal is a
  swap-with-back using `type_mol_pos_[mol_id]`, **not** an order-preserving
  erase: the erase is O(population of the type) and every deletion pays it,
  which is enough on its own to make per-event cost grow with system size
  (issue #62). The list is therefore in no particular order. Nothing may
  depend on its order — `molecules_of_type` consumers scan it whole or
  sample from it by weight, and the Fenwick samplers key on molecule id,
  not on position.
- `active_mol_count_` — the live molecule count, maintained by
  `add_molecule` / `delete_molecule`. `active_molecule_count()` is read
  every event when a molecule limit is set, so it must never go back to
  scanning for `.active`.
- `cx_pos_[mol_id]` — where a molecule sits in its complex's member list, so
  that a split or a deletion takes it out by swap-with-back and does not go
  over the list. Every write to a member list has to write it too.
- `cycle_bond_count_` — see above.

`kPoolIndexSelfCheck` (Debug and ASan builds, gated from CMakeLists.txt)
proves the first three: the recorded position against the type list's own
contents, and the tally against `molecules_ − free_mol_ids_`, on every
deletion, and `cx_pos_` against the member list whenever a molecule is taken
out of one. All the checks are O(1).

### Who marks a complex dirty

`cxs_dirty_` is the canonical-label cache's invalidation set, and
`cached_label_of` treats an id that is *absent* from the label cache as
dirty too. Complex ids come from `next_complex_id_++` and are never
recycled, so a complex that was just born cannot have a cache entry —
which makes marking it dirty information-free. `add_molecule` therefore
does not mark, and at seed time that is one hash insert saved per
molecule (issue #67). Every mutator that edits an *existing* complex —
`set_state`, `add_bond`, `remove_bond`, `merge_complexes`,
`split_complex_if_needed` — still must, and missing one there is the bug
`kCanonicalCacheSelfCheck` exists to catch.

`cx_edits_` is not the same question and does not follow the same rule.
Its reader has to see each edit rather than ask whether one is
outstanding, so a birth is appended to it even though it is not marked
dirty.

## Propensity

`compute_propensity` (lines 2268–2347) implements three rate-law shapes:

- Unimolecular: `(a_total / ca) · rate · symmetry`.
- Bimolecular heterodimer: `a_eff · b_eff · rate · symmetry`.
- Bimolecular homodimer same-components: `(a_eff·b_eff −
  Σ_m count_a(m)·count_b(m)) · rate · symmetry` — the sum takes off the
  self-pairs, so they cost no null events (issue #215).
- Michaelis–Menten quasi-steady-state: lines 2284–2298.

`incremental_update` (lines 4488–4870+) is the hot path. After
`fire_rule` marks affected molecules, this function: (1) optionally
expands affected molecules to whole complexes if any local-rate rules
exist (lines 4516–4534), (2) maps affected types to candidate rule
indices (lines 4549–4578), (3) for each candidate, takes the molecules
whose rows could have changed and hands each to `refresh_mol_row`. For a
rule in the site index those come from `collect_rows_to_refresh`; for any
other rule they are the whole affected set.
That takes the old row out of the rule's totals, has `compute_mol_row`
work out the new one via the pattern-matching layer above, adds it back,
and updates the samplers and per-complex tallies. `compute_mol_row`
changes no stored count, so it can also be asked what a row should be.
`rescan_all_molecules_for_rule` is the from-scratch counterpart, for when
a whole rule has to be priced again, as at session start; the comment above
it lists how the two differ. Per-rule deltas
feed `set_rule_propensity` and a running `total_propensity` sum;
baseline flushes at the loop top (line 6577) absorb FP drift. They come
every 4,096 events, and sooner when the drift bound of issue #150 says
they must.

### Site index

A slot that is one molecule counts the same as long as none of the
components its pattern names changes. `build_site_index` (issue #134) uses
that. For every molecule type it lists the rules by the component they read. `fire_rule` stamps each molecule it
changes with the components changed (`event_mol_change_mask`), and
`collect_rows_to_refresh` looks those up:

- a molecule the event did not itself change, reached only over bonds:
  no row;
- a changed one: the rules that read a changed component, and those whose
  pattern names no component;
- a new one, or a deleted one: every indexed rule over its type. When a
  new molecule of another type took a deleted one's slot in the same event,
  the rules over the type that left as well.

A slot of several molecules joined by bonds (issue #135) also counts by the
components of the molecules its bonds lead to, and is counted at one of
them, its seed. So each of its other pattern molecules is listed under the
components it reads, with the route over the pattern's bonds back to the
seed (`SeedRoutes`). When such a component changes, `seeds_from` walks that
route from the changed molecule, over the bonds there are after the event,
and the rows of the seeds it reaches are refreshed. The walk needs no record
of the bonds the event removed: a match that used one had its near end on a
molecule that was stamped for losing it, and the way from there to the seed
is intact. Reaching a seed whose count did not change costs a recount and
nothing else. Rules whose slots agree on a route, or on the first steps of
one, share the walk.

A molecule type may have more components than the change mask has bits, as
the mRNA of a long v21 model does. For those `fire_rule` also lists the
changed components one by one (`event_wide_changes`).

Which rules are candidates does not depend on the index, and each still has
its propensity worked out again even when none of its rows moved: a tally
or a rate can move without one. Rules with three or more reactants, or a slot
whose molecules are not all joined by bonds, are not indexed
(`RuleState::site_indexed`). A mistake here is a row not refreshed, which is
what the recount audit looks for.

A rule with a local rate is indexed for its counts only
(`RuleState::counts_indexed`, issue #175). Its rate can move with any molecule
of the complex, so each event still goes over every row of the complexes it
touched. A row the index does not list keeps its counts, and only its rate is
worked out again; one with no match is passed over.

The tracked observables have an index of the same kind (issues #172 and
#173), with routes of its own. An observable is in it if the molecules of
each of its patterns are joined by the pattern's bonds and are of types with
at most 64 components (`build_obs_site_index`).
`refresh_indexed_observables` picks the rows to recount by the rules above,
except that a pattern naming no component moves only when its molecule is
made or deleted. Any other observable is recounted over whole complexes
(`ObsSpan`), or, with a type of more than 64 components, at every molecule
of the affected set.

A Species observable also keeps a count per complex, and that can move when
no row does, because the complex gained or lost members. So the complex of
every molecule the event changed is marked for recounting, whichever
components changed.

### What an event reuses

`fire_rule` returns a reference to one `FireResult`, filled again for each
event. The sets of molecules in it and in the updates after it are `MolSet`s
(`cpp/rulemonkey/mol_set.hpp`, issue #133): a list of ids and, for each id, its place in the list, so that
adding one, asking for one and emptying the set take constant time and no
allocation. The order in which molecules are visited is the order they went
in. The counts are integers and do not depend on it. The sum of a local rate
can, in its last bits.

The matchers of multi-molecule patterns write into one buffer per thread
(`MatchFrame`, issue #131). Each walk, and each level of a walk, works at the
end of the buffer and takes off what it added.

## `select_reactants` — five paths

Lines 4983–5350+. The paths are exclusive and labeled in
`SrProfile`:

- `kPathZero` — zero-order synthesis, no seed.
- `kPathUniSingle` — unimolecular, single-molecule pattern. Sample a
  molecule weighted by embedding count, then uniformly sample one
  embedding.
- `kPathUniMultiFm` — unimolecular, multi-molecule pattern, fast-path
  active. Sample seed molecule, resolve partner via
  `select_2mol_1bond_fc_match` (no BFS).
- `kPathUniMultiGen` — same shape, generic path. Sample seed, then
  `select_multi_mol_unimolecular` draws one of the seed's reaction
  instances (`collect_slot_instances`). Where a uniform draw over the
  seed embeddings that reach a whole match is already uniform over the
  instances (`SlotInstances::seed_draw_is_uniform`) it keeps the old
  shuffle-and-take-first draw sequence, which `select_2mol_1bond_fc_match`
  mirrors draw for draw.
- `kPathBimol` — bimolecular. Sample two seed molecules weighted by
  embedding counts; enumerate embeddings on each side (reaction instances
  on a multi-molecule side with a center); uniformly sample one pair. Same-components rules retry up to 64 times for
  distinct seeds (the `homodimer_rate_test` is the regression gate on
  this loop).

## `fire_rule`

Lines 6071–6320+. Switches on `OpType` (definitions in `model.hpp`):

- `StateChange` (6161) — flip a component's internal state.
- `DeleteBond` (6179) — `pool.remove_bond` → potential complex split.
- `AddBond` (6197) — `pool.add_bond` → potential complex merge.
- `AddMolecule` (6234) — `pool.add_molecule`, register in
  `product_mol_to_actual` so subsequent `AddBond` ops in the same rule
  can target it.
- `DeleteMolecule` (6253) — mark inactive, queue for compaction.

`bond_changed` says the event may have changed a complex's membership:
an `AddBond`, a `DeleteBond`, or a `DeleteMolecule` that takes bonds with
it (issue #148). It gates expanding the affected set to whole complexes
after firing — rules with a `.` between pattern molecules and local-rate
rules need the expansion; a StateChange needs it only where it flips a
state that a `.`-joined piece tests (`cx_state_mask_`, issue #216).
An observable with a `.`-joined pattern that a rate reads is recounted over
whole complexes on the same two conditions, with a mask of its own
(`obs_cx_state_mask_`, issue #237). One that no rate reads waits for the
next sample, when the complexes of every molecule touched since the last one
are recounted once (`ObsSpan`, `recount_deferred_observables`). The other
observables take the depth-limited set. A molecule the
event deleted stays in the affected set through every expansion, so the
per-molecule pass of `incremental_update` takes its counts out of each
rule's totals. `update_fixed_copies` goes by the same set: it keeps the list
of each Fixed species' copies (`FixedCopies`, issue #217) from the molecules
the event touched, and the clamp adds or deletes by the length of that list.
Debug and ASan builds check it against the pool after each event
(`audit_fixed_copies`). A change of the pool from outside the event loop
drops the lists, and the next event builds them again. A deleted molecule's
slot can go to a new molecule in the same event: the
Fixed-species clamp adds after the rule has deleted, and an XML can list a
`Delete` before an `Add`. The new molecule can be of another type, so
`FireResult::deleted` keeps the type of each deleted molecule, and
`incremental_update` visits the rules over that type as well as those over
the slot's present one. `kDeletedRowSelfCheck` (Debug and ASan builds, gated from
CMakeLists.txt) checks that after every event those builds run: each
molecule the event deleted, unless its slot was reused, holds no count,
no local propensity and no observable contribution in any rule.

## Recount audit

`incremental_update` refreshes only the rows it decides an event could
have moved. A row it should have refreshed and did not is a wrong
propensity, usually slightly wrong, and no crash. The recount audit (#129)
looks for one. `audit_rule_state` works every rule's state out again from
the pool and compares it with what the event loop has kept:

- each molecule's row, and the totals over the rows;
- the Fenwick samplers' totals;
- the per-complex tallies;
- the slot tables of a rule with three or more reactants;
- each rule's propensity, and their sum.

`audit_observable_state` (#172) does the same for the tracked observables:

- each molecule's row;
- a Molecules observable's value;
- a Species observable's count and verdict for each complex.

It skips what is waiting for the next sample: a complex marked dirty, and an
observable whose recount is deferred. At every sample these builds also
compare all tracked observables with a full walk
(`kSpeciesIncrObsInvariant`).

Counts must match exactly. Rates and sums of rates may differ by rounding.
A sum kept by adding and subtracting is also allowed the rounding its own
writes can have left in it (`RunningSumDrift`), because a sum whose large
terms have gone is left holding their rounding. On the first
value that differs the audit prints the rule, the molecule, the field, both
values and the event count, and aborts.

`kRecountAudit` gates it: on in Debug and ASan builds, out of Release. It
runs at the end of every `run_ssa` call, except that the rules are not
audited after a call of no length in a model with a rate that reads the
clock.
`RM_RECOUNT_AUDIT_EVERY=N` in the environment also runs it after every Nth
event; it is read once, as the engine is built. One audit costs O((rules
+ observables) x molecules) and changes nothing in the engine.

It does not cover a sampler's weights one by one, or the rates of a rule the
loader refuses and `--ignore-unsupported` lets through (three or more
reactants with a local rate). Another model the loader refuses can fail the audit when run that
way, since RuleMonkey does not price it correctly.

## Event trace

A dev-profiles build (`-DRULEMONKEY_ENABLE_DEV_PROFILES=ON`) can record,
for each accepted event, which complexes its reactants sat in, which
complexes its affected molecules sit in afterwards, and its `affected` set
as `fire_rule` returned it (issue #177). It is for measuring how many events
of a trajectory are independent of one another, which bounds what any
parallel algorithm could gain. `kEventTrace` in `engine_profile.hpp` gates
it; `RM_EVENT_TRACE=<path>` turns it on, and the other `RM_EVENT_TRACE_*`
variables in `event_trace.hpp` choose the slice. It only reads the engine,
so stdout is unchanged, unless `RM_EVENT_TRACE_EXIT=1` ends the process
once the trace is full.

```bash
RM_EVENT_TRACE=/tmp/tcr.trc RM_EVENT_TRACE_MAX=1000000 \
  build/devprof/rm_driver tests/reference/nfsim/xml/tcr.xml 60 12 1 > /dev/null
python3 harness/event_trace_width.py /tmp/tcr.trc --json tcr.json --tsv tcr.tsv
```

`harness/event_trace_width.py` holds the definitions of what it reports
(rounds, serial steps, event-level and neighbourhood-level depth, double
touch, and candidates per accepted event under two bounding schemes) and
checks itself on a hand-made trace with `--self-test`.
`harness/event_trace_scale.py` makes an s-times-larger copy of a model's
XML at the same concentrations, and checks a scaled run against the
unscaled model's mean.

## Schema fingerprint

`compute_schema_fingerprint` (lines 61+) is FNV-1a over molecule type
names, ordered component names, and ordered allowed states.
`save_state` writes the fingerprint; `load_state` rejects on mismatch.
Parameter values and rate constants are deliberately *not* in the
fingerprint — those legally vary between save and load (e.g., resuming
a checkpoint with new `set_param` overrides). The caveat is documented
on `Simulator::save_state` in `include/rulemonkey/simulator.hpp`.

## Where to start when something is wrong

- Trajectory diverges from NFsim → bisect the BNGL (see
  memory/feedback note "bisect before reading"), then look at
  `compute_propensity` for the rule shape that diverges.
- Wall-time regression on a feature_coverage model → enable
  `RM_DEV_PROFILES`, run that model standalone, compare profile output
  against the previous commit. The hot phases are usually `incremental_update`
  or `count_multi_mol_fast_generic`.
- Crash under ASan → almost always `AgentPool` index reuse after
  `DeleteMolecule`. Check that the affected-molecules set was not
  populated with the deleted mid before compaction.
- Per-event cost that grows with population → look for a walk over the
  whole pool on the event path, not for an algorithmic change in
  matching. Run the model at two scales, divide wall time by
  `events=` from `RM_PRINT_TIMING=1`, and compare: a per-event cost
  that tracks system size is a scan somewhere. The phase timers name
  which of `fire_rule` / `incr_update` / `record_at` it lives in.
  Sampling the process (`sample`, `perf`) then names the function
  directly — this is how the pool side tables above were found.

## Verifying a refactor

A change meant to leave results alone is checked against RuleMonkey
itself, built at the branch's merge-base with `main`, by
`harness/refactor_equivalence.py` (#124, #125). Rebase onto current
`main` first, so that the reference is `main` as it stands. The script
runs four suites: the corpus, basicmodels, feature_coverage and
bng_oracle. Both drivers get identical arguments, taken from the code
the other harnesses already use.

```bash
cmake --build --preset release --target rm_driver
python3 harness/refactor_equivalence.py --build-ref
```

`--build-ref` checks the merge-base out into a temporary worktree,
builds its `rm_driver` in Release with tests off, and keeps the binary
at `build/reference-<sha>/rm_driver`. `--ref-commit` picks another
commit. A built reference is reused, since a commit never changes.

**Class A (byte-identical).** Code moves, and speedups that keep the
random stream.

```bash
python3 harness/refactor_equivalence.py --mode exact --jobs 12
```

Every model runs at seeds 1 and 2, once through the one-shot path and
once with `--species` (session mode). The `.gdat` on stdout must match
byte for byte, and the final species files after sorting their lines.
The PR passes when the report, `build/refactor_equivalence_report.md`,
lists every model IDENTICAL. The script refuses a `build/release`
driver older than the sources, which would otherwise compare the
reference with itself.

**Class B (stream-changing).** List the models exact mode finds
different, explain why each can differ, and show the ensembles agree.

```bash
python3 harness/refactor_equivalence.py --mode exact --allow-diff --jobs 12
python3 harness/refactor_equivalence.py --mode stat --from-exact-report --reps 200 --jobs 12
```

Stat mode runs N single-seed replicates per driver (seeds 1..N),
reduces each observable to its trapezoidal time integral, and fails a
model at `max |z| >= 5` on the difference of the two ensemble means, or
when an observable is constant in both ensembles at different values.
The per-time-point `|z|` it also prints is a screen and does not gate.
The default of 20 replicates sees a shift of about 1.6 replicate
standard deviations; a class B PR runs 200. Reference replicates are
cached under the reference directory.

**The recount audit**, for either class, runs the PR's own code with the
[recount audit](#recount-audit) on. Debug and ASan drivers have it but are
slow over whole suites, so build an optimized one:

```bash
cmake -S . -B build/audit -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DRULEMONKEY_BUILD_TESTS=OFF -DCMAKE_CXX_FLAGS=-DRULEMONKEY_RECOUNT_AUDIT
cmake --build build/audit --target rm_driver
python3 harness/refactor_equivalence.py --mode audit \
    --audit-driver build/audit/rm_driver --jobs 12
```

Every model runs once at seed 1 with about 200 audits spread over its
events, and passes if the driver exits 0. A driver without the audit is
an error, not a pass, and one older than the sources is refused.

`--quick` skips models whose reference run takes over 5 s, timed once
per reference and cached. `--suite` and `--models` narrow the set.

## Measuring speed

Every speed PR in #124 reports the table `harness/perf_baseline.py`
(#126) prints, before and after, measured on an otherwise idle
machine. It times a fixed list of 17 models (the corpus and
basicmodels models of #126; their `t_end` and `n_steps` come from the
suites' `sim_params.tsv` files and are checked against the list). Each
model runs three times at seed 1 with the driver's default flags and
`RM_PRINT_TIMING=1`; the median of the engine time (`[RM timing]
total`), divided by the number of events, is the figure reported, with
each phase's share.

```bash
python3 harness/perf_baseline.py --ref-driver build/reference-<sha>/rm_driver
NFSIM_BIN=... python3 harness/perf_baseline.py --nfsim \
    --profile-driver build/profile/rm_driver
```

`--ref-driver` adds a second driver, such as the merge-base reference
that `refactor_equivalence.py --build-ref` keeps, and the ratio.
`--nfsim` adds NFsim with `-bscb` as a yardstick, without the `-utl`
that `sim_params.tsv` lists for the ring models (see
`tests/reference/nfsim/PROVENANCE.md`). `--profile-driver` takes a
driver built with `-DRULEMONKEY_ENABLE_DEV_PROFILES=ON` and reports,
per event, the (rule, molecule) visits, recounts,
multi-molecule matches and changed counts from its `[incr_update
profile]` block. `--models` narrows the list. The report goes to stdout
and `build/perf_baseline.md`. The script never fails a build.
