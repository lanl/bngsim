#pragma once

// Interface-only contract snapshot for the RuleMonkey <-> BNGsim boundary.
// This header is intentionally free of engine code.

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "rulemonkey/types.hpp"

namespace rulemonkey {

enum class Method {
  NfExact,
};

// Public embedding surface for in-process callers.
//
// Construction parses and validates the XML immediately. Each simulator owns
// its parsed model, parameter overrides, and molecule-limit configuration; no
// prior run state is reused across `run()` calls.
class RuleMonkeySimulator {
public:
  // Parses and validates `xml_path` immediately.
  //
  // Throws std::runtime_error if the path is empty or missing, the method is
  // unsupported, the XML cannot be imported by the active runtime, a
  // parameter evaluates to NaN, or a `Fixed="1"` species' amount is NaN,
  // negative or more than INT_MAX copies (issues #146, #147).
  explicit RuleMonkeySimulator(const std::string& xml_path, Method method = Method::NfExact);
  ~RuleMonkeySimulator();

  RuleMonkeySimulator(const RuleMonkeySimulator&) = delete;
  RuleMonkeySimulator& operator=(const RuleMonkeySimulator&) = delete;

  // Move is canonical pImpl: only the unique_ptr<Impl> is rebound, no
  // engine state is copied.  Defined out-of-line in simulator.cpp because
  // Impl is incomplete in this header.
  RuleMonkeySimulator(RuleMonkeySimulator&&) noexcept;
  RuleMonkeySimulator& operator=(RuleMonkeySimulator&&) noexcept;

  // Executes a fresh simulation from the parsed model plus the current
  // instance-local parameter overrides and molecule limit.
  //
  // The seed state sits at `ts.t_start` on the model's clock: the first row
  // records it, and the run spans `ts.t_end - ts.t_start`.  A rate law that
  // reads time() reads that clock, absolute model time, as BNG's network
  // simulate does with a nonzero t_start (issue #98).  Before #98, a
  // nonzero `t_start` started the clock at 0 and simulated [0, t_start]
  // before the first row.  Events are placed on the time elapsed since
  // `ts.t_start`, so a late start loses no resolution: only the clock a
  // rate law reads is rounded (issue #110).  Throws std::runtime_error if
  // `ts.t_end` is not finite or is earlier than `ts.t_start`.
  //
  // A malformed model is refused when the run reaches it: std::runtime_error
  // if a seed amount is NaN, negative or more than INT_MAX copies, or a rate
  // law evaluates to NaN, an infinity or a negative number (issues #146,
  // #147).  The message names the species, or the rule, its rate function,
  // the value and the time.  No partial result is returned.
  //
  // Each call seeds a new RNG from `seed`; repeated calls with the same XML,
  // method, TimeSpec, overrides, molecule limit, and seed are reproducible
  // within the same runtime build. Prior successful or failed runs do not
  // mutate reusable simulator state.
  //
  // `should_continue`, if non-empty, is polled periodically from the SSA loop
  // (see CancelCallback in types.hpp).  A `false` return throws
  // `rulemonkey::Cancelled` out of this call; the simulator instance is left
  // in a usable state and a subsequent run() may be issued.
  Result run(const TimeSpec& ts, std::uint64_t seed = 42,
             const CancelCallback& should_continue = {});

  // Runs `spec.n_reps` independent replicates of run(ts, ...) across
  // `spec.n_threads` worker threads and returns their per-time-point mean
  // and sample standard deviation (issue #113).
  //
  // Replicate `i` is seeded with `base_seed + i` and is bit-identical to
  // run(ts, base_seed + i), so any one replicate can be reproduced alone.
  // Statistics are accumulated in replicate order whatever order the
  // workers finish in, so the result is bit-identical for every
  // `n_threads`.  Parameter overrides, initial-amount overrides, the
  // molecule limit and the bscb setting apply to every replicate, as they
  // would to run().  Like run(), it may be called while a session is
  // active and leaves the session untouched.
  //
  // This is the supported way to run replicates of one simulator in
  // parallel: run() itself must not be called concurrently on the same
  // instance, because it re-applies overrides to the shared parsed model.
  //
  // `should_continue`, if non-empty, is polled from the worker threads,
  // one call at a time under a lock, so it need not be thread-safe itself.
  // A `false` return stops every replicate and throws
  // `rulemonkey::Cancelled` (or a replicate's own exception, if one had
  // already failed); no partial result is returned.
  //
  // If replicates throw (an unsorted `ts.sample_times`, an allocation
  // failure, or an exception escaping `should_continue`, including a
  // `Cancelled` it throws itself),
  // replicates numbered above the lowest failing one are stopped, every
  // replicate below it runs to completion, and the lowest-numbered
  // replicate's exception is rethrown — the same error whatever the thread
  // count or timing.  The simulator stays usable after either kind of
  // throw.  The molecule limit is not an error: a replicate that exceeds
  // it stops firing and holds that state for its remaining samples, as in
  // run(), and is averaged in like any other.  A refused rate or seed
  // amount (see run()) is a replicate's exception like any other.
  //
  // Throws std::runtime_error if `spec.n_reps < 1`, `spec.n_threads < 0`,
  // or `ts.t_end` is earlier than `ts.t_start`.
  EnsembleResult run_ensemble(const TimeSpec& ts, const EnsembleSpec& spec,
                              std::uint64_t base_seed = 42,
                              const CancelCallback& should_continue = {});

  // Runs a parameter sweep: for each value of `spec.parameter`, simulates the
  // model over `spec.per_point` and records the endpoint observable and
  // global-function values (the values at `per_point.t_end`).  This is the
  // RM equivalent of BNG's `parameter_scan` action.
  //
  // With `spec.reset_conc == true` (the default) every point is an
  // independent run from the model's seed species at `per_point.t_start` —
  // the dose-response case.  With `reset_conc == false` each point
  // continues from the previous point's final molecular state (BNG
  // `reset_conc=>0`); the sweep is then one continuous-time trajectory from
  // `per_point.t_start`, so time-dependent rate laws see a cumulative clock
  // rather than a per-point reset.
  //
  // Every point uses the same `seed`: as in BNG, the seed is a run-level
  // setting, not per-point, so the points share a random stream and differ
  // only by the swept parameter.
  //
  // Throws std::runtime_error if a session is active, if `spec.parameter` is
  // not a declared parameter, or if the spec is otherwise invalid (empty
  // value set, `n_points < 1`, `n_points < 2` with distinct `par_min`/
  // `par_max`, or `log_scale` with a non-positive bound).
  ScanResult parameter_scan(const ScanSpec& spec, std::uint64_t seed = 42);

  // Runs `spec` as a forward sweep (par_min -> par_max) immediately followed
  // by a backward sweep (par_max -> par_min), as one continuous trajectory:
  // molecular state carries over across every point and across the
  // forward/backward turn, so a bistable model traces out a hysteresis loop.
  // This is the RM equivalent of BNG's `bifurcate` action.
  //
  // `spec.reset_conc` is ignored — bifurcation requires carry-over.  The
  // returned `BifurcateResult` aligns both branches to the same ascending
  // parameter axis (see types.hpp).
  //
  // Throws std::runtime_error under the same conditions as parameter_scan().
  BifurcateResult bifurcate(const ScanSpec& spec, std::uint64_t seed = 42);

  // Creates or resets a live session from the parsed model plus the current
  // stored parameter overrides and molecule limit.  The seed state sits at
  // `t_start` on the model's clock, so `current_time()` reads `t_start` and
  // a rate law that reads time() starts from its value there (issue #98);
  // the first `simulate()` then takes `t_start` as its segment start.
  //
  // Throws std::runtime_error if `t_start` is not finite, or if a seed
  // amount is refused (see run()).  A throw leaves no session active.
  void initialize(std::uint64_t seed = 42, double t_start = 0.0);

  // Advances the active session to absolute logical time `time` and
  // discards the sampled trajectory.  Internally this still records
  // observable values at the segment endpoints (current_time and
  // `time`) — the in-process engine has no zero-sample fast path —
  // but the caller sees no `Result`.  Suitable for "equilibrate then
  // perturb then sample" flows where the equilibration trajectory
  // is uninteresting.  `time` must be finite (issue #110).
  //
  // `should_continue`, if non-empty, enables cooperative cancellation; a
  // `false` return throws `rulemonkey::Cancelled` mid-advance.  The session's
  // `current_time()` then reflects the last fully-applied event, so the
  // caller may inspect partial state, resume by calling step_to / simulate
  // again, or call `destroy_session()` to discard the run.
  //
  // A rate refused mid-advance (see run()) throws std::runtime_error and
  // ends the session, since the event it interrupted is half applied:
  // `has_session()` is then false, and `initialize()` starts a new one.
  // simulate() does the same.
  void step_to(double time, const CancelCallback& should_continue = {});

  // Samples a segment from the active session starting at the current session
  // time and ending at `t_end`.  Like step_to, it leaves `current_time()` at
  // `t_end`, also when nothing is left to fire (issue #110), unless the
  // molecule limit, a cancellation or an error stops it first.  Throws
  // std::runtime_error if `t_end` is not finite.
  //
  // `should_continue` has the same cooperative-cancellation semantics as on
  // `run()`; if it returns false mid-segment, `Cancelled` is thrown and the
  // session is left at the time of the last completed event.  No partial
  // Result is returned in that case.
  Result simulate(double t_start, double t_end, int n_points,
                  const CancelCallback& should_continue = {});

  // Samples a segment from the active session honoring an explicit `TimeSpec`
  // — in particular `ts.sample_times`, recording at exactly those sorted
  // output instants in a single SSA pass.  This is the stateful counterpart of
  // `run(TimeSpec)`: it continues from the current session state (no re-seed /
  // reset) and routes through the same `run_ssa` path, which already honors
  // `TimeSpec::sample_times` (see issue #16).  The segment must start at the
  // current session time: `ts.sample_times.front()` — or `ts.t_start` when
  // `sample_times` is empty — must equal `current_time()`, and `ts.t_end`,
  // which bounds the run, must be finite and not earlier than it.
  // `should_continue` has the same cooperative-cancellation semantics as the
  // other session calls.
  Result simulate(const TimeSpec& ts, const CancelCallback& should_continue = {});

  // Adds `count` default, unbound molecules of the named imported
  // `MoleculeType` to the active session.
  //
  // A rate that the added molecules make negative, NaN or infinite throws
  // std::runtime_error and ends the session, as in step_to(): the molecules
  // are in, and not every rule's rate allows for them (issue #256).  To make
  // two changes of which one alone gives such a rate, make the other first.
  // add_species, remove_species and set_species_count do the same.  A call
  // refused for its arguments changes nothing, and the session goes on.
  void add_molecules(const std::string& molecule_type_name, int count);

  // Enumerates the live species in the active session: every complex in
  // the pool is canonicalized and graph-isomorphic complexes are grouped
  // into one `SpeciesRow` with a summed instance count, sorted by the
  // canonical species string.  This is a one-shot pool walk — intended
  // to be called while the simulation is paused (between `simulate()`
  // segments or after a run), not per event.
  // Throws std::runtime_error if no session is active.
  std::vector<SpeciesRow> enumerate_species() const;

  // Writes `enumerate_species()` to `path` as a BNG-format `.species`
  // file: `#` comment header followed by one `<pattern>  <count>` line
  // per species, readable by BNG2.pl's `readNFspecies` (issue #9 §2).
  // Throws std::runtime_error if no session is active or `path` cannot
  // be opened for writing.
  void write_species_file(const std::string& path) const;

  // Returns the number of live complex instances of the species whose
  // canonical BNGL string equals `canonical_species`.
  //
  // `canonical_species` must be a string that RuleMonkey itself emitted
  // — a `SpeciesRow::species` from `enumerate_species()` or a data-line
  // pattern from a written `.species` file.  This method does NOT parse
  // or canonicalize: a string that is not byte-identical to a canonical
  // label RM would emit yields 0, even when it denotes the same
  // species.  For pattern-keyed lookup from an arbitrary hand-written
  // BNGL species string, use `get_species_count(pattern)` below — it
  // parses and canonicalizes the pattern internally.
  //
  // This is a batch query — internally a full pool walk, the same cost
  // as `enumerate_species()`.  To read many species at once, call
  // `enumerate_species()` once and index its rows rather than calling
  // this per species.
  // Throws std::runtime_error if no session is active.
  long species_count(const std::string& canonical_species) const;

  // Returns the total number of live complexes in the active session's
  // pool — the network-free analogue of the total complex/particle
  // population.  Equals the sum of every `enumerate_species()` row
  // count, but is computed without canonicalization and so is cheaper
  // than `enumerate_species()` when only the total is needed.
  // Throws std::runtime_error if no session is active.
  long total_complex_count() const;

  // --- Pattern-keyed species methods (issue #9 §1) -----------------------
  //
  // These four methods accept a runtime BNGL species-pattern string —
  // e.g. `"A(b!1).B(a!1)"` — parsed against the loaded molecule types
  // by RuleMonkey's runtime pattern parser.  Unlike `species_count()`
  // above, the string need NOT be a canonical label RuleMonkey emitted:
  // it is parsed and canonicalized internally.
  //
  // Scope is exact, fully-specified, connected species (issue #9 §1
  // design decision A): every molecule lists every component, every
  // stateful component carries a concrete `~state`, bonds are numeric
  // labels, and the molecules form one complex.  A malformed,
  // under-specified, or wildcard pattern (`!+`, `!?`, omitted
  // components) throws std::runtime_error naming the offending token.
  //
  // All four throw std::runtime_error if no session is active.  They
  // are paused-session calls — none advances logical time or touches
  // the SSA event loop.  The three that change the pool end the session if
  // a rate is refused after the change, as add_molecules does.

  // Returns the number of live complexes that are the species denoted
  // by `pattern`.
  int get_species_count(const std::string& pattern) const;

  // Instantiates `count` fresh copies of the species `pattern` into the
  // active session's pool.  Throws if `count <= 0`, and, changing nothing,
  // if the species holds a kind of bond between two molecules that would
  // let a complex hold two placements of the reaction center of a MatchOnce
  // reactant the model's load ran (issue #153; docs/model_semantics.md, "MatchOnce").
  void add_species(const std::string& pattern, int count);

  // Removes `count` live copies of the species `pattern` from the pool.
  // Throws if `count <= 0`, or if fewer than `count` copies are live.
  void remove_species(const std::string& pattern, int count);

  // Drives the live count of species `pattern` to exactly `count`,
  // adding or removing the difference.  Throws if `count < 0`, and, for a
  // positive `count`, as add_species does for a MatchOnce reactant.
  void set_species_count(const std::string& pattern, int count);

  // Returns the current active-session molecule count for the named imported
  // `MoleculeType`.
  int get_molecule_count(const std::string& molecule_type_name) const;

  // Returns the current active-session observable values in the same order
  // as `observable_names()`.  Non-const because the engine recomputes lazily
  // — calling this between SSA events forces a fresh evaluation of every
  // observable against current pool state.
  std::vector<double> get_observable_values();

  // Returns the current active-session global-function values in the same
  // order as `function_names()`.  These are the BNGL `begin functions`
  // entries with no local (per-molecule) arguments — the derived
  // quantities models commonly use as their measured outputs.  Non-const
  // for the same reason as `get_observable_values()`: a between-event call
  // forces a fresh evaluation of the observables the functions depend on.
  // Throws std::runtime_error if no session is active.
  std::vector<double> get_function_values();

  // Evaluates the BNGL expression `expr` against the active session's
  // current state and returns its numeric value (issue #9 §1).
  //
  // Resolvable symbols: every declared parameter, the bare clock `t` and
  // the `time()` builtin, every observable, and every global function —
  // all settled against the current pool, exactly as a rate law would
  // see them between events.  The `extra` map supplies additional
  // name=value bindings layered on top; an `extra` name shadows a model
  // symbol on a clash, so callers can probe "what would this expression
  // be if X were Y" without mutating session state.  A parameter counts with
  // its full value here, as it does in a function: `third*3 == 1` is true of
  // `third 1/3`, for which get_parameter() returns the 0.33333333 in the XML.
  //
  // Non-const for the same reason as get_observable_values(): a
  // between-event call recomputes observables (and the functions derived
  // from them) before evaluating.
  // Throws std::runtime_error if no session is active or if `expr` does
  // not compile (syntax error / unresolved identifier).
  double evaluate_expression(const std::string& expr,
                             const std::unordered_map<std::string, double>& extra = {});

  // Returns the numeric parameter value that the simulator would currently use
  // for the named declared parameter, accounting for any active overrides.
  // Derived parameter expressions (e.g., `B = 2*A` declared in the BNGL)
  // re-resolve when their inputs are overridden, so this reflects the
  // post-cascade value, not the parsed-at-load-time value.  A parameter that no
  // override moves is given with the eight digits BNG2 writes of it.
  double get_parameter(const std::string& name) const;

  // Saves the active session state to a file. The session must be active.
  // The file embeds a 64-bit fingerprint of the model schema (molecule
  // types, components, allowed states) which `load_state` verifies on
  // read; parameter values, rate constants, and seed species do not
  // participate, so callers may legitimately mutate those between save
  // and load.
  //
  // *Portability caveat*: the RNG state is serialized via the C++ stdlib's
  // `operator<<` for `std::mt19937_64`, which is required by the standard
  // to round-trip within the same implementation but is NOT specified to
  // be byte-identical across different stdlib implementations (libc++ vs
  // libstdc++ vs MSVC STL).  Save/load is reliably reproducible only
  // between RuleMonkey binaries built against the same stdlib.  Crossing
  // stdlibs (e.g. saving with libstdc++ and loading with libc++) may
  // throw on read or, worse, succeed and continue from a divergent RNG
  // state.  If you need cross-stdlib state portability, generate the
  // checkpoint and resume on the same toolchain — RuleMonkey does not
  // currently hand-serialize the Mersenne Twister state.
  void save_state(const std::string& path) const;

  // Creates a new session by loading state from a file. Replaces any
  // existing session.  Throws std::runtime_error if the file's schema
  // fingerprint does not match the model XML this simulator was
  // constructed from (the pool serialization is keyed by molecule-type
  // and component indices, so a mismatched XML would silently produce
  // corrupt trajectories).  The schema must match exactly; non-schema
  // fields (parameter values, rate constants, seed concentrations) may
  // differ between save and load.  Throws too, as add_species does, if the
  // saved state holds a kind of bond between two molecules that would let a
  // complex hold two placements of the reaction center of a MatchOnce
  // reactant the model's load ran.
  // A load_state that throws leaves no session.
  //
  // *Important caveat*: the fingerprint covers molecule-type schema only
  // — molecule type names, component names, and allowed states.  It does
  // NOT cover ReactionRule patterns/operators or Observable patterns.
  // Loading a session into a simulator constructed from a different XML
  // that adds, removes, or restructures rules / observables (while keeping
  // the molecule-type schema unchanged) will succeed silently.  The pool
  // state is valid in absolute terms but the trajectory continuation
  // will reflect the *new* simulator's rules / observables, which may
  // not be what the caller intended.  Do not rely on save/load to pin
  // down a frozen rule set; instead, treat the source XML as the
  // canonical contract and only resume sessions across simulators built
  // from the same XML (or a strict superset that intentionally extends
  // the rule list).
  void load_state(const std::string& path);

  // Reports whether a live runtime/session state is currently active.
  bool has_session() const;

  // Returns the active session's current logical time.  Useful when
  // resuming after `load_state` to feed `simulate(t_start, …)` with
  // the matching segment-start time.  Throws if no session is active.
  double current_time() const;

  // Destroys any live runtime/session state while preserving parsed-model
  // metadata and stored configuration. Safe to call repeatedly.
  void destroy_session();

  // Sets an instance-local override for a declared parameter. The override is
  // applied to subsequent `run()` calls and future `initialize()` calls, and
  // is reflected immediately in `get_parameter()` (including any derived
  // parameters that reference `name`).
  //
  // The override propagates through the model's own derivations, so it
  // reaches every quantity the parameter feeds: rate constants, and — via
  // any `<Species concentration=>` expression naming an affected parameter
  // — the seed-species populations the next run starts from.  A dose
  // scan can therefore reuse one loaded model, one `set_param` per point,
  // instead of re-emitting XML (issue #23).  Propagation follows the
  // `<Parameter expr=>` derivations BNG2 emits; a parameter the override
  // does not reach keeps its loaded `value` exactly, so runs stay
  // numerically identical outside the override's dependency cone.  What it
  // does reach is worked out as BNG2.pl does it, from the full values of the
  // other parameters and not from the eight digits of `value` (issue #267).
  // Setting a parameter to its loaded value moves nothing.
  //
  // Throws std::runtime_error if `name` is not a parameter declared in the
  // loaded XML, or if a session is currently active; call `destroy_session()`
  // first to mutate overrides, then re-`initialize()`.  Also throws if
  // `value` is NaN, or if the override makes a parameter evaluate to NaN
  // (issues #146, #147); the overrides are then left as they were.  A seed
  // amount the override makes negative is refused by the next run.
  //
  // Throws too, and leaves the overrides as they were, if the override
  // reaches a derived parameter it cannot work out: one whose `expr=` has no
  // value, or did not give the parameter's own `value=` at load (issue #258).
  // The XML was then edited by hand, or BNG2.pl reads the text in a way
  // RuleMonkey does not know.  The message names the parameter.
  // Override it as well, first or in the same `set_params`, to say what it is.
  void set_param(const std::string& name, double value);

  // Sets several parameter overrides as one change (issue #159).  Each name
  // and value is checked as by `set_param`, and the derived parameters are
  // checked once, on the result.  A point that `set_param` could reach only
  // through a NaN is then taken: with `d = sqrt(b - a)` at a = 1, b = 2,
  // `set_param("a", 5)` is refused while b is still 2, and
  // `set_params({{"a", 5}, {"b", 10}})` sets d = sqrt(5).  A name given twice
  // takes its last value.  Throws as `set_param` does, and nothing is set:
  // the overrides are left as they were.
  void set_params(const std::vector<std::pair<std::string, double>>& values);

  // Clears all instance-local parameter overrides.
  // Throws std::runtime_error if a session is currently active.
  void clear_param_overrides();

  // --- Seed-species amounts (issue #23) ----------------------------------
  //
  // Post-load control over the *initial* population — the `<Species>`
  // block the next `run()` / `initialize()` seeds the pool from.  These
  // let a driver walk a dose-response curve on one loaded model instead
  // of re-emitting and re-parsing an XML per scan point.
  //
  // Two ways in.  When the amount is parameter-driven — BNG2 emits
  // `<Species concentration="LT">` alongside `<Parameter id="LT"
  // expr="((AT_nM*1e-9)*NA)*V_sim">` — prefer `set_param("AT_nM", dose)`:
  // the derivation re-runs, so the seed amount tracks the dose exactly as
  // the modeller wrote it.  `set_initial_amount` is the escape hatch for
  // amounts no parameter drives (a literal `concentration="1000"`) or for
  // a caller that wants to state the molecule count outright.

  // Returns one row per seed species in XML declaration order, each
  // reporting the amount the next run/initialize would use under the
  // current overrides.  Callable with or without a live session; the
  // rows describe the *initial* state either way, not the live pool
  // (for that, see `enumerate_species()`).
  std::vector<InitialSpeciesRow> initial_species() const;

  // Returns the amount the next run/initialize would seed for one
  // species.  `key` is the BNGL pattern from `<Species name=>`
  // ("L(r1,r2)"), or the XML `<Species id=>` ("S1") as a fallback.
  // Throws std::runtime_error if `key` matches no seed species, or if it
  // matches more than one by name.
  double get_initial_amount(const std::string& key) const;

  // Pins a seed species' initial amount, overriding whatever its
  // `concentration` expression resolves to.  Takes effect on the next
  // `run()` / `initialize()`; the pin survives `set_param` and
  // `clear_param_overrides` and is released only by
  // `clear_initial_amount_overrides()`.
  //
  // `amount` is a real-valued molecule count, matching the XML
  // attribute's own units; the engine truncates toward zero when it
  // instantiates (NFsim parity), so 999.9 seeds 999 molecules.  A
  // `Fixed="1"` species' clamp target follows the override too.
  //
  // Throws std::runtime_error if a session is currently active (call
  // `destroy_session()` first, then re-`initialize()`), if `key` matches
  // no seed species or is ambiguous, or if `amount` is negative or
  // non-finite.
  void set_initial_amount(const std::string& key, double amount);

  // Releases every `set_initial_amount` pin, so seed amounts go back to
  // their `concentration` expressions under the active parameter
  // overrides.
  // Throws std::runtime_error if a session is currently active.
  void clear_initial_amount_overrides();

  // Sets an instance-local global molecule limit for subsequent runs and
  // future `initialize()` calls.
  // Throws std::runtime_error if a session is currently active.
  void set_molecule_limit(int limit);

  // Sets the longest step, in the model's time, in which subsequent runs and
  // future `initialize()` calls integrate a rate that reads `time()`, to place
  // the next event (issue #222).  0, the default, stands for a thousandth of
  // each call: of `t_end` - `t_start` for `run`, and of the time a `simulate`
  // or `step_to` covers.  A change of the rate narrower than about a third of
  // a step can go unseen.
  //
  // By default every such call costs some thousand steps, however short it is.
  // A caller that advances a session in many short calls can set a step that
  // suits the model, a thousandth of the whole time say, and one with narrower
  // pulses a shorter one.  Of no effect on a rate that only moves along a line
  // between events, such as `k*time()`: it is integrated exactly at any step.
  // Throws std::runtime_error if `dt` is negative or not finite, or if a
  // session is currently active.
  void set_max_clock_step(double dt);

  // DEPRECATED (issue #139): passing `false` is deprecated, and the method
  // itself is removed in RuleMonkey 4.0, after which RuleMonkey always runs
  // the default.  A call with `true` sets the default and can be deleted.
  //
  // `true`, the default, applies BNGL's `+` as BNG2.pl's network does: the
  // reactant patterns of a bimolecular rule come from different complexes,
  // and the molecules a rule writes into different product patterns end in
  // different complexes.  `false` drops both checks for nearly every rule
  // (docs/model_semantics.md lists the exceptions), which is NFsim's loose
  // mode without complex bookkeeping (NFsim run without `-cb` or `-bscb`).
  // It is not a BNGL semantics: a ring closes through a `+` rule, and a
  // `+` rule opens it without the products coming apart.  The first call
  // with `false` in a process prints a deprecation warning to stderr.
  // Throws std::runtime_error if a session is currently active.
  void set_block_same_complex_binding(bool value);

  // Returns observable names in XML declaration order captured at
  // construction. The returned vector is a copy.
  std::vector<std::string> observable_names() const;

  // Returns global-function names in XML declaration order captured at
  // construction — the `begin functions` entries with no local arguments,
  // parallel to a Result's `function_names`.  Local functions are
  // excluded, as are `reactant_N()` placeholders, which have a value only
  // inside the rule whose rate law reads them; the vector is empty for a
  // model without global functions.
  // The returned vector is a copy.
  std::vector<std::string> function_names() const;

  // Returns parameter names in XML declaration order captured at
  // construction. The returned vector is a copy.
  std::vector<std::string> parameter_names() const;

  // Returns the original constructor XML path string.
  const std::string& xml_path() const;

  // Returns the validated runtime method for this simulator instance.
  Method method() const;

  // Returns the list of unsupported BNGL features detected in the XML at
  // load time.  Each entry has a `Severity` of `Warn` (best-effort run, may
  // still produce useful output) or `Error` (RM cannot honor BNGL semantics
  // for this construct — the rm_driver CLI refuses to run such models
  // unless --ignore-unsupported is passed; embedders should inspect the
  // severities themselves before deciding to call run()).
  const std::vector<UnsupportedFeature>& unsupported_features() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace rulemonkey
