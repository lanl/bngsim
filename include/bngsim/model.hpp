// bngsim/include/bngsim/model.hpp — Instance-based network model
//
// All state is per-instance. No globals. Thread-safe for independent instances.

#pragma once

#include "bngsim/expression.hpp"
#include "bngsim/types.hpp"

#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace bngsim {

// Forward declarations
class ModelBuilder;
class NetFileLoader;
class TableFunction;
enum class InterpolationMethod;
struct ModelImplData;

/// Resolved metadata for one registered TableFunction, used by the
/// model-based codegen path to emit the C call for a tfun-backed BNGL
/// function. The index kind is "time", "parameter", "function", or
/// "observable"; the corresponding index field carries the 0-based array
/// index (parameter, function or observable), and the others are -1. A
/// "parameter" is a slot no function owns. A table over a model function,
/// `tfun([...], [...], h)`, is "function", indexed by `h`'s position in the
/// model's functions: `h`'s parameter slot holds its value only where the
/// interpreter has written it, so compiled code reads the function (issue
/// #965).
struct TableFunctionSpec {
    std::string name;
    std::string index_kind;
    int index_param_idx = -1;
    int index_obs_idx = -1;
    int index_func_idx = -1;
    /// The table is read as a step (method=>"step"), not interpolated: its
    /// value jumps at each breakpoint of its index.
    bool step = false;
    // The table itself (issue #709): "linear" or "step", and the knots.
    std::string method;
    std::vector<double> xs;
    std::vector<double> ys;
    /// An expression of the model calls the table (TableFunction::read_by_model).
    bool read = false;
};

class NetworkModel {
    friend class ModelBuilder; // Sole construction path for all input formats
    friend class NetFileLoader;

  public:
    // Forward-declared here; defined in src/model_impl.hpp (internal).
    // Public so that internal helpers (parse functions) can reference the type.
    struct Impl;

    NetworkModel();
    ~NetworkModel();

    // Non-copyable, movable
    NetworkModel(const NetworkModel &) = delete;
    NetworkModel &operator=(const NetworkModel &) = delete;
    NetworkModel(NetworkModel &&) noexcept;
    NetworkModel &operator=(NetworkModel &&) noexcept;

    // ─── Factory ─────────────────────────────────────────────────────────────
    // Load from a .net file. A relative `tfun('file')` path is read from
    // `table_dir` where it is given, else from the .net's own directory: a
    // network Model.from_bngl generated and keeps in its cache names its
    // table files relative to the model's directory (issue #1674).
    static NetworkModel from_net(const std::string &path, const std::string &table_dir = "");

    // ─── Clone ───────────────────────────────────────────────────────────────
    // Deep copy for parallel workers (each worker gets its own model instance)
    NetworkModel clone() const;

    // ─── Held copy (issue #2051, phase 3.4 of #1781) ────────────────────────
    // A copy whose functions and derived parameters read a branch vector in
    // place of their comparisons and kinks. bngsim._held writes the texts.
    struct HeldSpec {
        // The branch slots, appended to the parameters as internal parameters,
        // each 0 until set_branch_values() writes it.
        std::vector<std::string> branches;
        // (function name, held text): the text is the function's declared
        // and evaluated text both.
        std::vector<std::pair<std::string, std::string>> functions;
        // (derived parameter name, held text).
        std::vector<std::pair<std::string, std::string>> parameters;
        // (event index, held trigger text): a trigger that reads a slot in
        // place of a comparison of a counter clock (issue #2375).
        std::vector<std::pair<int, std::string>> triggers;
    };
    // clone(), with the branch slots added and the texts replaced. The copy
    // carries no analytic functional Jacobian and no pole guards, since both
    // were found from the texts it replaces. Throws where a name is taken or
    // unknown, or a text does not compile.
    NetworkModel held_copy(const HeldSpec &spec) const;
    // The branch slots' values, in HeldSpec::branches order. Writing them
    // re-derives the derived parameters, which may read them; nothing else
    // moves. Empty on a model that is no held copy.
    void set_branch_values(const std::vector<double> &values);

    // Sets branch slot `slot` alone, and no derived parameter: for one a derived parameter does
    // not read, as none reads a switch on the state.
    void set_branch_value(int slot, double value);
    std::vector<double> branch_values() const;
    // The index of each branch slot's parameter, in HeldSpec::branches order.
    const std::vector<int> &branch_parameters() const;

    // ─── Probes (issue #2051) ────────────────────────────────────────────────
    // Expressions read at a state, in this model's names: the live branches a
    // held copy starts from are read on a clone of the model it holds. Replaces
    // the probes set before; clone() carries them.
    void set_probes(const std::vector<std::string> &texts);
    // Each probe at (t, conc), with the observables, the functions and what a
    // rateOf reads evaluated there, leaving the model as it was.
    std::vector<double> evaluate_probes(double t, const double *conc);

    // ─── Parameter access ────────────────────────────────────────────────────
    // Writes the parameter, re-evaluates every expression-valued parameter that
    // reads it, and re-resolves every species initial condition that names one
    // of those parameters (issue #79) — `A() Stot` declares A's IC to BE Stot,
    // so a dose scan over Stot has to move it. See refresh_param_ref_ics() for
    // which of `initial_conc` / `concentration` follows and when.
    //
    // Issue #188 — writing a *derived* (expression-backed) parameter overrides
    // its expression, BNG `setParameter` style, and the override is keyed on the
    // value: it lasts exactly while the parameter does not hold what its
    // expression produces, so writing that value back lifts it. `force_override`
    // pins the parameter independently of its value, for the one caller that
    // needs "treat this as an independent input" to survive an identity write —
    // `bngsim.jax.differentiable_solve(flat=True)`, whose documented legacy
    // semantics are that every parameter, derived included, is its own axis.
    // That mode used to get it for free from an unconditional detach; asking for
    // it by name is what lets an ordinary write round-trip.
    void set_param(const std::string &name, double value, bool force_override = false);

    // Hold each derived parameter's pin as `src` holds it: follow its
    // expression where src's follows it, keep the value it holds where src's
    // is pinned, and drop its expression for good where src's has dropped
    // it (force_override, or an expression that would not evaluate). For a
    // model and its held copy, which hold src's parameters in src's order
    // (the copy's branch slots after them). A pin is decided when set_param
    // writes the parameter, by the value written against what the expression
    // gives then, so a copy that writes src's values in an order of its own
    // can decide it otherwise where the two tie: this copies the pin itself.
    // A parameter made to follow its expression again is derived again here,
    // from this model's own expression, with what a write of it moves.
    // Refused where src has more parameters than this model, or follows an
    // expression this model has dropped; one src pins and this model has
    // dropped stays dropped. Returns whether any pin moved.
    bool copy_param_pins_from(const NetworkModel &src);

    // Whether this model, of the same parameters as `src` and maybe more after
    // them, holds them as src does: the value of each that is not internal, and
    // every pin. Then nothing of src's parameters is left to carry here, and
    // copy_param_pins_from(src) moves no pin.
    bool holds_the_params_of(const NetworkModel &src) const;

    double get_param(const std::string &name) const;
    std::vector<std::string> param_names() const;

    // Re-derive every expression-valued parameter from the current parameter
    // values — the propagation step of a parameter write, on its own, for the
    // callers that move a parameter without going through set_param(): the
    // CVODES sensitivity RHS mirrors its FD probe straight into the parameter
    // array, and the steady-state solver probes ∂f/∂p the same way.
    //
    // One call converges a chain of any depth (issue #568). The order is
    // dependency order, fixed at build(), not declaration order: `bb = a*3`
    // declared before `a = base*2` would otherwise read `a`'s pre-write value
    // and leave `bb` one link behind per call — a wrong rate constant, silently,
    // since a derived parameter is routinely a rate law. It is not a fixed-point
    // iteration and needs no convergence check: `build()` refuses a reference
    // cycle (issue #617), so every parameter here has an order in which one
    // pass is exact.
    //
    // `skip_param_idx` (0-based into parameters(), -1 for none) holds one
    // parameter at whatever the caller just wrote, so a finite-difference probe
    // of a *derived* parameter is not re-derived back to its nominal value and
    // returned as a zero column. Its dependents still follow the held value —
    // which is the probe's whole point.
    void refresh_derived_params(int skip_param_idx = -1);

    // The derived parameters refresh_derived_params() re-derives, in the
    // dependency order it walks them (0-based into parameters()). A caller that
    // re-derives only some of them (the dependents of one probed parameter)
    // must walk them in this order.
    const std::vector<int> &derived_param_order() const;

    // ─── State management ────────────────────────────────────────────────────
    void reset(); // restore species to initial concentrations

    // Snapshot current species concentrations as the new "initial" state.
    // Subsequent reset() calls restore to this snapshot.
    // Mirrors the BNG saveConcentrations() action.
    void save_concentrations();

    // Where `src` stands, as clone() copies it: the species, the clock, the
    // initial-condition baseline, and the flags and dx/dθ seeds that go with
    // them and with the baseline. For a model and its held copy (issue #2052),
    // which hold the same species in the same order; refused otherwise.
    void copy_run_state_from(const NetworkModel &src);

    // Set a single species concentration by name.
    // Mirrors the BNG setConcentration() action. Over an SSA run's state it
    // is stored as that run stores it (see ssa_counts_stored).
    // `rule_value` is for the write a run makes itself: the value an
    // assignment rule gives a species it defines, copied into the species'
    // slot after the run. Without it such a species refuses a new value
    // (RuleDefinedSpeciesWriteError): the run would put the rule's over it.
    void set_concentration(const std::string &name, double value, bool rule_value = false);

    // Whether some reaction's rate is taken times the species' slot: it lists
    // the species among its reactants and multiplies its rate by them (not a
    // reaction read from SBML). Throws for a name that is not a species.
    bool species_is_reactant(const std::string &name) const;

    // Issue #1510: mark a loaded species slot a continuous quantity, not a
    // molecule count (Species::continuous), so SSA/PSA do not round it to a
    // whole number. ModelBuilder::set_species_continuous marks a model as it is
    // built; a .net carries no mark, so Model.from_net marks the
    // assignment-rule targets of an sbml_to_net network here, after the load.
    // No-op if species_idx0 is out of range.
    void set_species_continuous(int species_idx0);

    // Get a single species concentration by name; over an SSA run's state, at
    // the size its compartment has at the model's time (see ssa_counts_stored).
    double get_concentration(const std::string &name) const;

    // ─── Bulk state-vector access (GH #102) ──────────────────────────────────
    // Copy / assign all n_species() concentrations as one contiguous block, in
    // species()/species_names() order, for low-overhead per-step state exchange
    // with an external orchestrator (a hybrid SSA/ODE kernel driving bngsim
    // per-step). O(n_species) with no per-name hash lookups; `out`/`in` must
    // each point to at least n_species() doubles. set_state_from only writes the
    // species concentrations — observables and other derived state are left as
    // they were and get recomputed by the next RHS / observable evaluation.
    // Both take the values as stored, an SSA run's counts included (see
    // ssa_counts_stored).
    void get_state_into(double *out) const;
    void set_state_from(const double *in);

    // The IC baseline `species[].initial_conc` as one contiguous block, same
    // ordering (GH #113). reset() returns the live state to exactly this, so
    // comparing the two answers "is this species still at the initial condition
    // the model declares, or has an assignment superseded it?" — which is what
    // decides whether a parameter-graph ∂x_i(0)/∂p seed (issue #43) still applies.
    void get_initial_state_into(double *out) const;

    // ─── Accessors ───────────────────────────────────────────────────────────
    int n_species() const;
    int n_reactions() const;
    int n_observables() const;
    int n_parameters() const;
    int n_functions() const;
    int n_events() const;
    // Number of discontinuity triggers (GH #72): time-dependent piecewise
    // conditions registered as CVODE root functions so the integrator stops
    // at each `time` threshold and cannot step over a narrow forcing pulse.
    int n_discontinuity_triggers() const;

    const std::vector<Species> &species() const;
    const std::vector<Reaction> &reactions() const;
    const std::vector<Observable> &observables() const;
    const std::vector<Parameter> &parameters() const;
    const std::vector<Function> &functions() const;
    const std::vector<Event> &events() const;

    // Forward-sensitivity support classification for this model's events
    // (GH #212, widened by issue #49 and issue #144). Returns a human-readable
    // reason string when the model has at least one event that forward
    // sensitivity cannot propagate through for the requested sensitivity
    // parameters, or std::nullopt when every event is covered by the jump
    //     s⁺ = ∂h/∂x·(s⁻ + f⁻·∂t*/∂p) + ∂h/∂p − f⁺·∂t*/∂p
    // the integrator applies at each fire. An event is covered iff it has no
    // *effective* delay and its ∂t*/∂p is known, which holds when
    //   * its trigger reads no species/observable/rate and none of the
    //     requested sensitivity parameters, so ∂t*/∂p = 0 (GH #212 Phase 1), or
    //   * its index is in `event_time_compensated`, meaning the Python detector
    //     resolved the trigger's threshold and will supply ∂t*/∂p (issue #49), or
    //   * its trigger reduces to a single relational comparison, so the solver
    //     can differentiate the crossing itself at each fire — the implicit
    //     function theorem on g(x(t*), p, t*) = 0 (issue #144). This is the
    //     case that covers a *state-dependent* trigger like `v > 30`, whose
    //     crossing time moves with every parameter through the trajectory.
    // Persistence only matters when there IS a delay: per SBML L3v2 §4.11.3 a
    // non-persistent trigger can only cancel a fire during the window between
    // trigger time and execution time, which a zero-delay event has none of.
    // Names are resolved against parameters(); an unknown name yields a reason
    // rather than throwing. A model with no events returns std::nullopt.
    std::optional<std::string>
    event_sensitivity_unsupported_reason(const std::vector<std::string> &sens_param_names,
                                         const std::vector<int> &event_time_compensated = {}) const;

    // Whether event `event_idx` queues nothing this run: its delay is a literal
    // 0, or an expression that reads only fixed (non-expression) parameters and
    // evaluates to 0 for their current values (issue #835). Parameters cannot
    // move during a run, so neither can such a delay; a delay that reads state,
    // time or a derived parameter is never fixed. `reads`, when given, receives
    // the indices into parameters() the expression reads. The answer holds for
    // the current parameter values only — a later set_param can change it.
    bool event_delay_is_fixed_zero(int event_idx, std::vector<int> *reads = nullptr) const;

    // ─── Event-trigger residuals for a moving crossing (issue #144) ──────────
    //
    // The CVODE root function is the *boolean* trigger offset by 0.5, which is
    // a step and carries no derivative. Differentiating the crossing time needs
    // the trigger's residual instead: for `lhs ⋈ rhs` (⋈ one of < <= > >=) that
    // is `lhs − rhs`, whose zero set is the crossing surface. Only the ratio
    //     dt*/dp = −(∂g/∂x·S + ∂g/∂p) / (∂g/∂t + ∂g/∂x·f)
    // is ever formed, so the residual's overall sign is irrelevant and no
    // orientation is imposed.
    //
    // event_trigger_residual_expr() returns the ExprTk expression id of that
    // residual for event `event_idx0`, compiling it into this model's evaluator
    // on first use, or -1 when the trigger is not a single relational
    // comparison (a conjunction, a negation, an equality, or a bare boolean).
    // `why`, when non-null, receives the reason for a -1. Results are cached
    // per event; the cache is derived from the trigger's own text, so a clone
    // re-derives it rather than copying an evaluator id across evaluators.
    int event_trigger_residual_expr(int event_idx0, std::string *why = nullptr) const;

    // Species whose perturbation can move that residual — the finite-difference
    // support of ∂g/∂x. Tight (the species the residual names, plus the species
    // behind any observable it names) when every other symbol it reads is
    // state-free; every species otherwise, because a rateOf accessor or a
    // parameter carrying an SBML assignment rule can read the whole state.
    // Empty when event_trigger_residual_expr() is -1.
    const std::vector<int> &event_trigger_residual_species(int event_idx0) const;

    // The comparison that residual comes from, so that two triggers turning
    // true at one read can be told apart (issue #947): the residual oriented
    // to rise where the trigger turns true, with whitespace dropped
    // (`tau <= time` and `time >= tau` give one text), and in `*strict`
    // whether it is `<` or `>` rather than `<=` or `>=`. Empty, and `*strict`
    // false, when event_trigger_residual_expr() is -1.
    const std::string &event_trigger_comparison(int event_idx0, bool *strict = nullptr) const;

    // Of the events in `rising`, those whose trigger is a strict comparison
    // with the non-strict one on the same residual also in `rising`, each
    // with that twin: `time/3 > tau` beside `time/3 >= tau` (issue #947).
    std::vector<std::pair<int, int>> strict_beside_non_strict(const std::vector<int> &rising) const;

    // How deep rateOf is nested, over the species whose rateOf is read at
    // all: 0 where none of their derivatives reads a rateOf, 1 for
    // `S' = rateOf(A)` with a rateOf(S) somewhere, and so on (a few where it
    // cannot be said). One refresh of the rateOf buffer is exact at depth 0,
    // and each level takes one more. `Y' = rateOf(X)` with no rateOf(Y)
    // anywhere is depth 0: what is read is rateOf(X).
    int rateof_nesting() const;

    // The same over the species whose rateOf a derivative reads, which is
    // what the right-hand side needs before it is evaluated:
    // `S' = rateOf(A); T' = k*rateOf(S)` is 1, and with one probe T' read
    // rateOf(S) as the call before left it (T(1) = 0.44 for 0.216 at the
    // default tolerances, lanl/bngsim#991).
    int rateof_flow_nesting() const;

    // Why this model's right-hand side cannot be evaluated, where the reason is
    // a ring of derivatives that read each other's rateOf (`X' = rateOf(Y);
    // Y' = rateOf(X)`, or `X' = k*rateOf(X)`): each rate is defined by the
    // others at the same instant, and nothing here solves that. The text
    // names the species and lanl/bngsim#991. Empty for every other model.
    //
    // Whoever is about to use the right-hand side asks first (CvodeSimulator
    // and SteadyStateSolver throw it; the bindings raise it). compute_derivs()
    // of such a model fills its output with NaN, so that a caller who did
    // not ask is stopped by the solver and not answered.
    std::string rateof_ring_refusal() const;

    // Does this event's trigger read live state (a species concentration, an
    // observable total, or a rateOf accessor), directly or through a parameter
    // an assignment rule or expression writes (issue #775)? Decided by
    // expression_support()'s species support. Such a trigger's crossing time
    // moves with the parameters *through the trajectory* even when it names
    // none of them, so its ∂t*/∂p is non-zero and must be differentiated at the
    // crossing rather than resolved ahead of the run (issue #52 / issue #144).
    bool event_trigger_is_state_dependent(int event_idx0) const;

    // Indices of the events whose ∂t*/∂p the solver differentiates at each fire
    // (state-dependent trigger + a usable residual). The Python guard subtracts
    // these from its own "blocked" set so the two classifications cannot drift.
    std::vector<int> events_with_runtime_event_time_sens() const;

    // Which species and which parameters a central finite difference over
    // `expr_idx` has to perturb — following observables to the species behind
    // them and derived/rule-bound parameters to the primaries behind them, so a
    // pruned difference cannot report a zero where there is a derivative. Pass
    // nullptr for either output to skip it. See model.cpp for the two
    // silent-zero shapes this exists to close.
    //
    // `may_step_out`, where given: whether the expression, or anything it reads,
    // has something in it that can step or bend (a condition, a rounding, a
    // table), so that a difference across it may be no derivative.
    void expression_support(int expr_idx, std::vector<int> *species_out,
                            std::vector<int> *params_out, bool *may_step_out = nullptr) const;

    // What reading `expr_ids` at a state needs refreshed after the species are
    // written (issue #1278): the observables they read and, in evaluation
    // order, the function groups whose values they read, directly or through
    // one another. `full` where they read anything else that moves with the
    // state (a rateOf accessor, a slot nothing here models) or the model has a
    // table function, whose index is read out of sight: then only
    // update_observables() and evaluate_functions() put every slot right.
    struct ReadPlan {
        bool full = false;
        std::vector<int> observables;
        std::vector<int> groups;    // indices into the function groups, ascending
        std::vector<int> functions; // the functions in those groups, as declared
        // The species they read by name rather than through an observable,
        // ascending and 0-based (issue #2349: with `observables`, the species a
        // reading moves with). Not refreshed: a caller writes the species.
        std::vector<int> species;
        // The parameters they read that no function writes, ascending: what is
        // read moves with the time, the species and these.
        std::vector<int> parameters;
        // Asked for `with_rates` (issue #2060), a species' rateOf does not make
        // the plan `full` where its derivative reads no rateOf itself: these
        // species, ascending, the reactions that change them, in the order of
        // the right-hand side, and the function groups those reactions' rates
        // read, which come before `groups`. A rate reads any species.
        std::vector<int> rates;
        std::vector<int> reactions;
        std::vector<int> rate_groups;
    };
    ReadPlan read_plan(const std::vector<int> &expr_ids, bool with_rates = false) const;

    // read_plan() of each set of expression ids in `sets`, in one pass over the
    // model's slots: a plan per reaction cost a walk over every species,
    // observable and parameter each (issue #2349).
    std::vector<ReadPlan> read_plans(const std::vector<std::vector<int>> &sets,
                                     bool with_rates = false) const;

    // read_plan() over every event's trigger, found once and kept on the model
    // until a function body or a table function changes what it reads. A
    // set_function_eval_expression() or a new table drops it, so a caller that
    // holds it across either takes a copy.
    const ReadPlan &trigger_read_plan() const;

    // read_plan() over `expr_ids`, found once and kept on the model under those
    // ids, and dropped where trigger_read_plan()'s is (issue #1623: the plan of
    // a run's state-switch residuals, found on every run, was a third of a
    // short run). The reference holds until the plans are dropped, so a
    // caller that holds it across a change to a function body takes a copy.
    const ReadPlan &kept_read_plan(const std::vector<int> &expr_ids, bool with_rates = false) const;

    // At time `t`, with the species as the caller wrote them (`conc`): the
    // observables and function groups of `plan`, as update_observables(conc)
    // and evaluate_functions(t, with_deferred) leave them. Every other slot
    // keeps its value.
    void evaluate_read_plan(double t, const double *conc, const ReadPlan &plan,
                            bool with_deferred = true);

    // The species reaction `rxn_idx0`'s SSA propensity reads (issue #719): its
    // reactants, the species its SSA falling factorial is taken over, a live
    // compartment volume it divides by, and whatever
    // expression_support() finds behind each of its rate parameters (the
    // function or expression that writes it). Sorted, into `out`. Returns false
    // when that cannot be decided — a rateOf read, or a table function indexed by
    // something that is neither the time, a parameter nor an observable — and the
    // caller must assume every species.
    bool reaction_rate_species_support(int rxn_idx0, std::vector<int> &out) const;

    // The species the rate of reaction `rxn_idx0` reads in an ODE run, sorted,
    // into `species`, and whether it reads the time, into `time`: as
    // reaction_rate_species_support() and rates_reading_time(), but for
    // what only a propensity reads, and a reactant that a rate law with no
    // species factor (SBML's) takes from without reading it. False when it
    // cannot be decided.
    bool ode_rate_support(int rxn_idx0, std::vector<int> &species, bool &time) const;

    // For each reaction, does a rate parameter take its value from a model
    // function, directly or through a derived parameter (issue #719)? Such a
    // rate moves with whatever the function reads, time included, whatever the
    // reaction's rate-law type.
    std::vector<char> rates_reading_functions() const;

    // For each reaction, does its rate move with time between firings (issue
    // #719)? Decided from the text of every function and derived parameter its
    // rate reads, directly or through one another: a `time()` call, a call to a
    // time-indexed table function, or a rate accessor (which reads the running
    // derivatives) says yes. Never by probing values, which can alias (#654);
    // it may over-report, which costs only time.
    //
    // `pc_functions` (indexed like functions()) marks functions known to be
    // constant between the run's breakpoints: their own clock reads are not
    // counted (issue #719 follow-up).
    //
    // One pass answers for every reaction (issue #2371): a walk for each was
    // O(reactions × parameters) on every run, and read every definition again on
    // a clone's first. What each definition reads is found once and kept with
    // the walks below, shared with clones.
    std::vector<char> rates_reading_time(const std::vector<char> *pc_functions = nullptr) const;

    // Does event `event_idx0`'s trigger read the clock, through the same walk?
    // A trigger that does not can change only when the state does.
    //
    // `pc_functions` as for rates_reading_time. `own_text_held`: the
    // trigger's own text reads the clock only inside conditions whose crossings
    // are the run's breakpoints (the caller resolved them), so its own clock
    // reads are not counted either; a table on the clock, a running derivative
    // and what its definitions read still are.
    bool event_trigger_reads_time(int event_idx0, const std::vector<char> *pc_functions = nullptr,
                                  bool own_text_held = false) const;

    // Does any reaction's rate read the clock (issue #961)? The same walk as
    // rates_reading_time, without a rate accessor, which reads the running
    // derivatives and not the time: at a steady state they are 0 whatever the
    // time. A model whose rates read no clock has an f(y) = 0 to solve even
    // where a function that only reports reads it. False without a walk where
    // functions_use_time() is: no definition can reach the clock then.
    bool rate_laws_read_clock() const;

    // The 0-based indices of the functions whose value moves with the clock,
    // through `time`, a time-indexed table, or a function or derived parameter
    // that does (issue #961). A steady state has no value for one. Empty
    // without a walk where functions_use_time() is.
    std::vector<int> functions_reading_clock() const;

    // What the SSA refreshes after a firing before it reads the propensities
    // the firing moved (issue #2349), decided once per model. For each
    // reaction: whether a function writes one of its rate parameters (a derived
    // parameter is evaluated when a parameter is set, not as the state moves,
    // so one that reads a function holds through a run); and for one that
    // does, the read plan of those functions, their own groups included, and
    // the species its propensity reads: its reactants, its falling
    // factorial's, a live volume, and what the plan reads. `decided` is false
    // where the plan is `full` (a rateOf read, a table function): the caller
    // then has to refresh every observable and function, as before.
    struct RateReads {
        bool reads_functions = false;
        bool decided = true;
        std::vector<int> species; // sorted, 0-based
        ReadPlan plan;
    };
    // Kept until the model's definitions change (definitions_changed).
    const std::vector<RateReads> &reaction_rate_reads() const;

    // For each function group, in the order evaluate_functions() takes them
    // (issue #2349): the species its value reads, through the observables and
    // functions it reads (sorted, 0-based; every species where its plan is
    // `full`), and whether it reads the clock (functions_reading_clock), which
    // moves it with no species changing.
    struct GroupReads {
        std::vector<int> species;
        bool clock = false;
    };
    std::vector<GroupReads> function_group_reads() const;

    // Moves whenever a change after build() can change what the walks above
    // find: a function body replaced, a derived parameter detached or
    // re-attached, a table function kept. A caller that keeps their answers
    // across runs keys them on it (issue #2349). The two walks keep their own
    // answers until it moves, shared with every clone made before then, so an
    // engine built per batch row finds them once.
    std::uint64_t definitions_epoch() const;

    // Moves whenever a parameter that no function writes may have been given a
    // value (set_param, a derived one re-derived, a branch slot): where it has
    // not moved, none has. The functions' own slots are not counted.
    std::uint64_t parameter_writes() const;

    // What the compiled SSA propensities are written from (issue #2349, part
    // 2): for each reaction, its rate parameter, its reactant multiplicities in
    // the order compute_rxn_rate multiplies them, and its reaction_rate_reads();
    // for each function group, in evaluation order, its functions with the
    // parameter each writes and its function_group_reads(); and for each
    // function, the parameter it writes (-1 for none).
    struct SsaPropensityPlan {
        struct Rxn {
            int rate_param_idx0 = -1;
            std::vector<std::pair<int, int>> multiplicities;
            RateReads reads;
        };
        struct Group {
            std::vector<int> functions;
            std::vector<int> params;
            GroupReads reads;
        };
        std::vector<Rxn> reactions;
        std::vector<Group> groups;
        std::vector<int> function_param;
    };
    SsaPropensityPlan ssa_propensity_plan() const;

    // Whether bngsim._ssa_rate_c declined to compile this model's rates (issue
    // #2371), as note_ssa_rates_declined() recorded it. Kept with the walks
    // above: shared with every clone made before the definitions next change,
    // and forgotten by this model when they do.
    bool ssa_rates_declined() const;
    void note_ssa_rates_declined() const;

    // Does the clock reach what a steady state solves for or reports as the
    // state (issues #710, #961)? A rate that reads it (rate_laws_read_clock), a
    // species an assignment rule reports through a function that reads it (a
    // fixed species named for the function, as a time course copies it back),
    // or a compartment size such a function writes. Each still moves where
    // f(y) has settled, so find_steady_state refuses the model and a time
    // course's early stop is held off. A function that only reports is none of
    // these.
    bool state_reads_clock() const;

    // ─── Rate-law switch conditions that read model state (issue #150) ───────
    //
    // The rate-law twin of the state-dependent event trigger issue #144 covers.
    // A condition such as `Virus < 1` inside a `piecewise`/`if()` rate law flips
    // a branch of f at a crossing whose time moves with every parameter through
    // the trajectory, so dx/dθ is DISCONTINUOUS there by the saltation term
    // (f⁻ − f⁺)·dt*/dθ. Nothing carries that term on its own: the analytic
    // sensitivity RHS differentiates the `Piecewise` to a clean in-branch value
    // with no boundary delta, and CVODES' internal difference quotient
    // integrates the variational equation straight across the crossing.
    //
    // What the solver needs is the same object issue #144 builds for a trigger —
    // a residual `lhs − rhs` whose zero set is the crossing surface — reached
    // from a condition's source text instead of an event index. That residual is
    // registered as a CVODE root (so the crossing is LOCATED rather than stepped
    // over, which is also what keeps the integrator out of issue #82's pit) and
    // differentiated there.
    //
    // Resolving one compiles the residual into this model's evaluator; results
    // are cached by source text and, like the trigger-residual cache, are NOT
    // copied by clone() — an expression id means something else in another
    // evaluator. Returns nullptr and sets `why` when the condition is not one
    // this machinery can locate and differentiate: a conjunction, a negation, a
    // comparison one of whose sides is itself a comparison (its residual would be
    // a difference of two booleans — a step, with no gradient to root on), or a
    // comparison that reads no live state at all.
    //
    // An EQUALITY is admitted here where event_trigger_residual_expr() above
    // refuses it (issue #381). The two want different things from the same text:
    // an event needs a rising edge, which `x == c` does not have, while a switch
    // needs the surface its branch can change across, which for `x == c` is the
    // `x − c = 0` that `x < c` names too. A lone equality then measures a zero
    // branch gap at that root and applies no jump, and a redundant one —
    // MODEL2003190004 spells `APC <= 0.2` as `(APC == 0.2) or (APC < 0.2)` —
    // resolves to the residual its sibling atom already registered.
    struct StateSwitch {
        // Compiled `(lhs)-(rhs)`. Rooted on directly — a smooth residual, not
        // the boolean-minus-0.5 step the event and GH #72 roots use, so CVODE
        // brackets the crossing on the same function that is differentiated.
        int residual_expr_idx = -1;
        // Species a central difference of the residual has to perturb
        // (NetworkModel::expression_support).
        std::vector<int> species;
        // The residual's preprocessed text. Identifies the *crossing* rather
        // than its spelling, so `X<1` and `X<=1` resolve to one root.
        std::string residual_source;
    };
    const StateSwitch *state_switch(const std::string &condition_src,
                                    std::string *why = nullptr) const;
    // Does the switch's residual read the clock, through the walk
    // event_trigger_reads_time takes (issue #908)? Never by probing values: a
    // residual h(t)*(S - thr(t)) has no time derivative on its own surface.
    bool state_switch_reads_time(const StateSwitch &sw) const;

    // The evaluator expression id of *expression_src*, compiled into this
    // model's evaluator the first time it is asked for and the same id after
    // (issue #1147: a run's state-switch guards, compiled on every run, grew the
    // evaluator by one expression per guard per run). Cached by source text and,
    // like state_switch(), NOT copied by clone(). Throws as compile() does.
    int compiled_expression(const std::string &expression_src) const;

    // ExprTk expression-table indices of the discontinuity triggers (GH #72).
    const std::vector<int> &discontinuity_triggers() const;
    const std::vector<StoichEntry> &stoichiometry() const;
    const JacobianSparsity &jacobian_sparsity() const;
    // The species each function reads, by function index, 0-based and sorted
    // (issue #2034): through the observables, functions and table-function
    // indexes it names and the rates it reads, as the Jacobian's pattern reads
    // them.
    const std::vector<std::vector<int>> &function_species_reads() const;

    // Same pattern jacobian_sparsity() returns, with the Curtis-Powell-Reid
    // coloring materialized (computed on first call, then cached and shared
    // across clones). build() does not color — only the sparse colored-FD
    // Jacobian callback consumes it — so this is the only accessor whose result
    // has n_colors / colors / color_groups populated. Every pattern with at
    // least one structural nonzero gets a coloring, however dense: a fully dense
    // one degenerates to one column per color, i.e. plain FD.
    const JacobianSparsity &ensure_jacobian_coloring() const;

    // Estimated nnz(L+U)/n^2 of an LU factorization of the Newton matrix
    // I - gamma*J, from KLU's symbolic analysis of the sparsity pattern
    // (computed on first call, then cached and shared across clones). The
    // linear-solver routing consults it (bngsim/sparse_jacobian.hpp); -1 on a
    // build without KLU.
    double estimated_lu_fill() const;

    const AnalyticalJacobianData &analytical_jacobian() const;
    // The reference holds until a compartment size of this model is written
    // and the laws are asked for again (issue #758: laws across compartments
    // of different size are a model's own, for the sizes it has).
    const ConservationLaws &conservation_laws() const;

    // Issue #758 — the species each conservation law holds, by index: those
    // whose coefficient is not rounding. Row reduction leaves 1e-14 to 1e-40
    // of a row's largest coefficient on species that are in no law
    // (MODEL1009150002, 1,604 species). A law across compartments carries
    // each species' volume, which may differ by any factor, so what is
    // compared is the coefficient over the weight the laws were found with
    // (ConservationLaws::species_weight), the stoichiometric one.
    std::vector<std::vector<int>> conservation_law_members() const;

    // Issue #758 — whether the right-hand side keeps the totals that
    // conservation_laws() reports. The steady-state solvers hold each total,
    // so a law the dynamics do not keep gives a root, eigenvalues and
    // sensitivities of another system, with nothing said. This evaluates the
    // rates at two states off the model's own (a law holds at any state; at a
    // steady state the rates are rounding and say nothing) and returns the
    // first law whose total moves by more than 1e-10 of the fluxes through
    // the species it holds (conservation_law_members): its index, the rate
    // at which the total moves, and the size of those fluxes. The fluxes are
    // each species' terms with their absolute values summed, which is what
    // a rate is rounded from; a total that moves by less than 1e-10 of them
    // is not seen. `law` is -1 where every law is kept. A law with a member
    // whose rate is not finite at a state is not asked there. The observable
    // totals and function values an evaluation writes are put back as they
    // were, and the time, the rateOf buffer and the right-hand-side counters
    // are not touched.
    struct ConservationLawDrift {
        int law = -1;
        double drift = 0.0;
        double size = 0.0;
    };
    ConservationLawDrift conservation_law_drift();

    // ─── Functional analytical Jacobian (GH #76) ─────────────────────────────
    // Per-instance symbolically-derived ∂(rate)/∂x for Functional rate laws.
    const FunctionalJacobianData &functional_jacobian() const;

    // True iff the analytical Jacobian covers every reaction: the shared
    // Elementary structure is available AND (there are no Functional reactions
    // OR their per-instance derivative terms are populated). This is the
    // predicate the CVODE strategy dispatch uses to choose analytical vs FD.
    bool analytical_jacobian_complete() const;

    // Read-only context for the Python sympy differentiator: every Functional
    // reaction's rate-law expression, the function map (for inlining), the
    // observable groups, per-species amount/volume metadata, and the
    // constant-parameter names. The engine NEVER calls Python; Python reads
    // this, differentiates, and writes back via set_functional_jacobian.
    FunctionalJacobianContext functional_jacobian_context() const;

    // Compile the supplied per-reaction derivative expressions into this
    // instance's evaluator and populate the functional Jacobian. Returns true
    // on success; false (leaving the model on the FD path) if any expression
    // fails to compile, references a Jacobian entry outside the sparsity
    // pattern, or the finite-difference self-check rejects the assembled
    // Jacobian — last_functional_jacobian_decline() says which. All-or-nothing:
    // callers pass terms for every Functional reaction.
    bool set_functional_jacobian(const std::vector<FunctionalJacobianInput> &terms);

    // The quotients of the right-hand side an ODE run watches for a step across
    // a pole (issue #1339; PoleGuard). Python lists them (bngsim._pole_guards)
    // and sets them once, at the first ODE run's setup; each program is checked
    // against this model here, and a set that does not fit is refused whole.
    // clone() carries them. Empty for a model with none, which an ODE run
    // integrates as before. pole_guards_version() names the set: no two sets
    // given in a process have the same, and 0 is the set a model starts with.
    void set_pole_guards(std::vector<PoleGuard> guards);
    const std::vector<PoleGuard> &pole_guards() const;
    std::uint64_t pole_guards_version() const;

    // Why the last set_functional_jacobian call declined, if it did (issue
    // #534): the kind of refusal and — for the self-check's verdicts — the
    // probe, the entry ∂f[row]/∂x[col] and both values, which used to exist
    // only as a BNGSIM_JAC_DEBUG=1 stderr line. kind is None after a call that
    // returned true, and before any call. clone() carries it.
    const FunctionalJacobianDecline &last_functional_jacobian_decline() const;

    // Assemble the full dense analytical Jacobian at (t, conc) into a
    // column-major n×n buffer (jac[j*n + i] = ∂f_i/∂x_j): Elementary closed-form
    // + Functional symbolic contributions + fixed-species row zeroing. The CVODE
    // dense callback delegates here so a single implementation is exercised by
    // both integration and the entrywise FD validation. GH #76.
    void fill_dense_analytical_jacobian(double t, const double *conc, double *jac);

    // Assemble the analytical Jacobian at (t, conc) into a CSC numeric-value
    // buffer of length nnz (jacobian_sparsity().col_ptrs[n]), indexed by the
    // sparsity pattern's data index — the same math as the dense fill, written
    // sparsely. Zeroes fixed-species rows. The CVODE sparse callback delegates
    // here (after reinstalling the CSC structure), and the large-model branch of
    // the set_functional_jacobian self-check uses it to validate without ever
    // allocating a dense n×n matrix (GH #151). Caller supplies a zero-or-not
    // buffer; this memsets it to 0 first.
    void fill_sparse_analytical_jacobian(double t, const double *conc, double *vals);

    // Assemble the dense Jacobian at (t, conc) by one-sided finite differences of
    // compute_derivs(), into the same column-major n×n buffer the analytical
    // fill writes (issue #523). One RHS evaluation per species plus one for the
    // base point, stepped by the rule in bngsim/fd_jacobian.hpp — the rule the
    // steady-state solver's own difference quotient uses, so a caller who is
    // refused the closed form (analytical_jacobian_complete() false) gets the
    // matrix the solver would have factored, not a different approximation.
    // Fixed-species rows come out zero because compute_derivs zeroes them.
    void fill_dense_fd_jacobian(double t, const double *conc, double *jac);

    // The same matrix with the columns of species far below the state's scale
    // taken at their own step where bngsim/fd_jacobian.hpp's rules allow
    // (fd_own_step_columns, issue #1002), into `jac`, from the floored matrix
    // `floored` that fill_dense_fd_jacobian wrote at the same point. Returns the
    // species (0-based) whose columns differ; empty where none does.
    std::vector<int> fill_dense_fd_jacobian_own_step(double t, const double *conc,
                                                     const double *floored, double *jac);

    // The same matrix with the columns of species far below the state's scale,
    // and of species at 0, taken whole at half the floored step
    // (fd_half_step_columns, issue #1002). Returns the species (0-based) whose
    // columns were taken.
    std::vector<int> fill_dense_fd_jacobian_half_step(double t, const double *conc,
                                                      const double *floored, double *jac);

    // ─── Exact derivatives by dual numbers (issue #1330) ─────────────────────
    // The right-hand side and the functions, evaluated on dual numbers
    // (bngsim/dual.hpp) through an evaluator that compiles the text the
    // interpreter compiled (ExprTkDualEvaluator): their derivatives along a
    // direction, to rounding and with no step, branch by branch. Where the
    // closed form is declined, or not asked for (jacobian="fd"), these give the
    // matrix it would have given, for any law the interpreter evaluates.
    // model_dual.cpp.
    //
    // Each fill evaluates the right-hand side at (t, conc) as compute_derivs()
    // would and refuses — returns false, writing nothing — where the duals'
    // values are not its values (a part of the model the dual evaluation does
    // not follow), or where the model has none (dual_unsupported_reason()).
    // `tie` decides a state that sits where a law changes branch, and `*tied`
    // (where given) is set where one was met; see bngsim/dual.hpp.
    //
    // Empty where the model has a dual evaluation; else what it lacks: a ring
    // of functions that read each other, rateOf, an expression the dual
    // evaluator does not compile.
    std::string dual_unsupported_reason();

    // Dense column-major n×n J (jac[j*n + i] = ∂f_i/∂x_j) at (t, conc). From a
    // side (`tie` Above or Below), `*jumped` (where given) says whether a law's
    // value jumps there, along some species, and `*jumped_columns` (where
    // given, one per species) along which: such a column is that side's branch.
    bool fill_dense_dual_jacobian(double t, const double *conc, double *jac,
                                  DualTie tie = DualTie::Value, bool *tied = nullptr,
                                  bool *jumped = nullptr,
                                  std::vector<char> *jumped_columns = nullptr);

    // The branches the laws take at (t, conc), in the order they take them
    // (bngsim/dual.hpp, dual_note_branch), into `out`: two states whose records
    // dual_branches_differ() are on different branches of some law. False
    // where the model has no dual evaluation.
    bool dual_branches(double t, const double *conc, std::vector<DualBranch> &out);

    // ∂f/∂p for the parameter at `param_idx0`, into `out` (n_species): the
    // total derivative, through the parameters derived from it, as a step of it
    // held against its own expression gives (SteadyStateRhs::sync_params).
    bool fill_dual_dfdp(double t, const double *conc, int param_idx0, double *out,
                        DualTie tie = DualTie::Value, bool *tied = nullptr);

    // Each function's derivative (n_functions, deferred ones included) along
    // the species direction `dconc` (n_species; null for none) and the
    // parameter at `param_idx0` (-1 for none), into `out`. A function whose
    // value has no derivative there gets NaN.
    bool dual_function_derivatives(double t, const double *conc, const double *dconc,
                                   int param_idx0, double *out, DualTie tie = DualTie::Value,
                                   bool *tied = nullptr);

    // One evaluation of the right-hand side at (t, conc), with the state moving
    // along `dconc` (null: it does not), the parameter at `param_idx0` along itself
    // (-1: none) and the time by `dt`. Into `hypots`, the calls of hypot the
    // functions make, each taken on the side it gives (dual.hpp, issue #2538), and
    // where asked for, into `f` the rates, into `scale` the size of the terms each
    // is the sum of, and into `df` their derivatives, which leave out `dt`'s part.
    // Every other tie is as the values decide it. False, writing nothing but the
    // calls, where the model has no dual evaluation or it is not the right-hand
    // side.
    struct DualAlong {
        const double *dconc = nullptr;
        int param_idx0 = -1;
        double dt = 0.0;
    };
    bool dual_rhs_along(double t, const double *conc, const DualAlong &along, DualHypots &hypots,
                        std::vector<double> *f = nullptr, std::vector<double> *scale = nullptr,
                        std::vector<double> *df = nullptr);

    // The value and the derivative of a compiled expression of the evaluator's
    // at (t, conc), along one species, one parameter (with the parameters
    // derived from it) or the time: what an event assigns, whose sensitivity
    // jump reads them (issue #2096). The species an expression names move with
    // the state, as they do where an event reads them. False, writing nothing,
    // where the model or the expression has no dual evaluation, the state sits
    // where a branch changes along the direction, or the parameter moves a
    // compartment's volume, which the dual evaluation does not follow. The
    // caller holds `*value` to its own.
    enum class DualDirection { Species, Parameter, Time };
    bool dual_expression_derivative(int expr_id, double t, const double *conc, DualDirection along,
                                    int idx0, double *value, double *derivative);

    // How many evaluations the fills above have run on LeadDuals since the
    // model's dual evaluation was last built: one for each column or parameter
    // at which a leading term begins (bngsim/dual.hpp, "Two speeds"), and none
    // for any other (issue #2279). For tests of that.
    long long dual_lead_evaluations();

    // (species_idx0, param_idx0) pairs for species whose initial
    // concentration is set directly by a parameter (.net "begin species"
    // entries with a parameter name in the IC column). Used by forward
    // sensitivity to seed s(0) = ∂y(0)/∂p.
    const std::vector<std::pair<int, int>> &species_ic_param_refs() const;

    // The divisor `resolve_ic_from_param` applies to each species_ic_param_refs
    // entry, in the same order (issue #170 stage 3). An amount_valued species
    // stores amount/V_c, so the parameter that names its IC names an *amount*
    // and the stored value — and therefore ∂(stored IC)/∂p — carries a 1/V_c
    // the parameter graph on the Python side cannot see. 1.0 for every other
    // ref, which is every `.net` model and every hOSU=false SBML species.
    std::vector<double> species_ic_param_ref_divisors() const;

    // ∂(stored initial condition)/∂(compartment size), for the species whose
    // stored IC moves when a compartment size is written (issue #170 stage 3).
    // Returns (species_idx0, volume_param_idx0, d_ic_d_volume) triples; empty
    // for `.net`, for a model with no writable compartment size, and once
    // save_concentrations() has redefined the baseline. See model.cpp.
    std::vector<std::tuple<int, int, double>> compartment_ic_sens_seeds() const;

    std::vector<std::string> species_names() const;
    // 0-based indices of species with `reported == true`, in species order
    // (GH #71). The trajectory-output layer projects Result species columns to
    // this subset. When every species is reported (the common case) the caller
    // skips wiring it and the projection is a no-op.
    std::vector<std::size_t> reported_species_indices() const;

    // ─── Pure sinks: write-only accumulator species (issue #74) ──────────────
    // 0-based ascending indices of the species this network only ever writes to:
    // the "degraded" / "produced" / "secreted" pools a BNGL model carries to
    // count cumulative flux. Such a species has a constant non-zero derivative
    // for as long as its producing reactions fire, so ||f(y)||₂/n can never
    // reach tol and steady_state() reports failure however long it integrates —
    // even when every other species has settled. This is what a caller passes
    // (negated) as SteadyStateOptions::steady_state_mask to solve f(y) = 0 on
    // the subspace that HAS a steady state.
    //
    // Three clauses, all structural — no user annotation, nothing measured:
    //   1. the species appears as a product of at least one reaction, and
    //   2. as a reactant of none, and
    //   3. its Jacobian column is structurally empty, i.e. no species'
    //      derivative depends on it.
    //
    // (1)+(2) are the issue's definition. (3) is what makes excluding it
    // provably harmless to the rest of the system, and it is not implied: an
    // Elementary rate law reads only its reactants, but a Functional one reads
    // observables, so a product-only species named in an observable a rate law
    // consumes still feeds back into the dynamics (as does a promoted
    // compartment-volume species, GH #171). jacobian_sparsity() already
    // resolves that dependency transitively through function references
    // (GH #164), so clause 3 is one column-pointer comparison.
    //
    // `fixed` ($-prefixed boundary-condition) species are excluded: compute_derivs
    // zeroes their derivative, so they contribute nothing to the residual and
    // never block convergence in the first place.
    std::vector<int> pure_sink_species() const;

    // Per-reported-species volume_factor (V_c), in reported-species order — the
    // narrow accessor the trajectory-output layer needs to convert stored
    // concentrations back to amounts (Result.as_roadrunner). Avoids
    // materializing the whole model as a Python dict via codegen_data() just to
    // read this one field (T7). Structure-fixed, so the caller may cache it.
    std::vector<double> reported_volume_factors() const;
    std::vector<std::string> observable_names() const;
    std::vector<std::string> function_names() const;
    // Defining expression of each function, parallel to function_names(). Exists
    // so the GH #333 guard can test every rate law for a logarithm without
    // building the whole functional_jacobian_context(), whose function_map runs
    // to tens of thousands of entries on a genome-scale model and would be paid
    // on every Model construction.
    std::vector<std::string> function_expressions() const;
    std::vector<std::string> load_warnings() const;

    // Per-function evaluation expression, parallel to function_names(). Empty
    // where the value is computed from the declared expression, which is every
    // function the GH #333 guard did not rewrite.
    std::vector<std::string> function_eval_expressions() const;

    // Point a function's *value* at a different expression and recompile its
    // evaluator (GH #333), leaving the declared expression — the one that gets
    // differentiated — untouched. Returns false if no function by that name
    // exists; throws if the replacement does not compile, leaving the original
    // in place.
    //
    // The one caller is the Python-side zero-base logarithm guard, which rewrites
    // ``S^n*ln(S)`` to its limit at ``S == 0``. That rewrite is symbolic and
    // therefore lives in Python (sympy), but ``.net`` models are built entirely
    // in C++ via ModelBuilder, so there is no build-time seam to apply it at —
    // hence a post-build replacement here, which both the interpreted ExprTk
    // evaluator and the codegen C emitter pick up because both read this field.
    bool set_function_eval_expression(const std::string &name, const std::string &expression);

    // Evaluate all functions and return their current values (for recording in Result).
    std::vector<double> function_values() const;

    // Function values from the most recent evaluate_functions() call, indexed by
    // function declaration order (parallel to function_names()). Populated as a
    // side effect of evaluate_functions(); reading it avoids a second interpreted
    // ExprTk pass over every function at each output row (GH #136). Valid only
    // after evaluate_functions() has run; sized to n_functions() once it has.
    const std::vector<double> &function_value_cache() const;

    // ─── RHS evaluation (used by simulators) ─────────────────────────────────
    // Compute dx/dt for all species. conc and derivs are n_species-sized arrays.
    // Uses 0-based indexing for the arrays.
    //
    // GH #106: for a model that references rateOf(species), this first runs a
    // derivative *probe* (compute the RHS into a scratch buffer and publish it
    // to the live current_derivs the rate_of__<species> accessors read), then
    // computes the real RHS with rateOf evaluating to the just-published dx/dt.
    // One probe is exact where every rateOf argument is a species whose
    // derivative reads no rateOf; each level a derivative reads a nested one
    // at takes a probe more (rateof_flow_nesting()).
    // Byte-identical to the single-pass body for models without rateOf.
    void compute_derivs(double t, const double *conc, double *derivs);

    // The flux of a subset of reactions, split two ways: `net` is their signed
    // contribution to each species' dx/dt, exactly as compute_derivs sums it,
    // and `gross` the same terms with their absolute values summed, the size of
    // what the net rate is rounded from (issue #763); `gross` may be null. `rxns`
    // null means every reaction, so `net` is dx/dt itself. Zero for a fixed species. Refreshes
    // observables and functions at (t, conc) as compute_derivs does, and reads
    // the rateOf buffer as it stands.
    void compute_flux_split(double t, const double *conc, const std::vector<int> *rxns, double *net,
                            double *gross);

    // True iff the model references rateOf(species) (GH #106). Simulators use
    // this to refresh current_derivs before evaluating rateOf-bearing triggers
    // (CVODE root fn) and to reject rateOf under SSA.
    bool uses_rateof() const;

    // True iff some function's value can move with simulation time alone: a
    // function expression names `time`, or reads a time-indexed table function
    // (issue #654). Decided syntactically at build time, so it is exact for
    // "no function mentions time" and conservative the other way — a function
    // that names `time` but happens to be constant over the run reports true.
    //
    // The SSA reads this to decide whether the direct method needs
    // piecewise-constant sub-stepping: a purely time-dependent rate has no
    // species trigger to refresh it, so without sub-stepping it freezes at its
    // t_start value. The question cannot be answered by evaluating the
    // functions at a few times — three samples that agree say nothing about a
    // function between and beyond them, and a periodic rate whose period
    // divides the probe spacing reads as constant (issue #654).
    bool functions_use_time() const;

    // Refresh the live rateOf derivative buffer (current_derivs) from a probe at
    // (t, conc) without returning the RHS. No-op when !uses_rateof(). Used by the
    // CVODE root function before evaluating event triggers that read rateOf.
    // One probe is exact for a rateOf whose species' derivative reads no
    // rateOf itself; each level of nesting (rateof_nesting()) takes one more,
    // and this makes them: a trigger on `rateOf(S)` with S' = rateOf(A) read a
    // probe behind, and was never seen to rise.
    void refresh_rateof_derivs(double t, const double *conc);

    // Compute propensity for a single reaction (for SSA).
    // conc is 0-based n_species array.
    //
    // Reads whatever observable totals and function-bound parameters the model
    // currently holds: the SSA loop refreshes those itself (update_observables +
    // evaluate_functions, gated on has_functional_rates) before its propensity
    // pass, and this is the per-reaction body of that pass, not the pass.
    double compute_propensity(int rxn_index, const double *conc);

    // Every reaction's SSA propensity at (t, conc) into `out` (n_reactions), in
    // reaction order (issue #523): the refresh the SSA loop runs before its
    // propensity pass — observable totals and function-bound parameters at
    // (t, conc), under the same has_functions gate compute_derivs_core takes —
    // followed by compute_propensity for each reaction. SSA convention
    // throughout: the falling-factorial species factor for a repeated reactant
    // and the reaction's compartment volume factor (Reaction::ssa_volume_factor,
    // or the live compartment-size parameter it names), so this is the
    // amount/time propensity a stochastic step samples from, not the ODE rate.
    // Does not write the model's stored concentrations.
    void compute_propensities(double t, const double *conc, double *out);

    // GH #190 — structure-specialized propensity vector: reads each reaction's
    // rate constant from a runtime params array `p[]` (signature gains
    // `const double* p`) rather than baking it, so the source/.so cache key
    // depends only on model structure — one compile per model, reused across all
    // parameter points (a fit) and replicates (an ensemble). Returns
    // {source, n_unsupported}; reactions not representable as a static-volume
    // mass-action monomial emit `a[r]=0.0` and increment n_unsupported, so the
    // caller should only trust the kernel when n_unsupported == 0.
    std::pair<std::string, int> emit_ssa_propensity_source_structure() const;

    // Update observable group totals from current species concentrations.
    // conc is 0-based n_species array.
    void update_observables(const double *conc);

    // Observable `oi`'s (0-based) total at species concentrations `conc`, as
    // update_observables() would set it, without setting it: what a stop
    // condition's root reads at the times CVODE asks (issue #2018).
    double observable_total(size_t oi, const double *conc) const;

    // Evaluate all functions (updates variable parameters). The right-hand
    // side, the event roots and the analytic Jacobian's refresh pass
    // with_deferred = false: a deferred function is read only by event
    // assignments, and is evaluated with the rest everywhere else (issue #1186).
    void evaluate_functions(double t, bool with_deferred = true);

    // The deferred functions alone, against the functions, the state and the
    // time as they stand: what an event's assignments read after a right-hand
    // side or root evaluation left them behind. A no-op for a model with none:
    // it sets no time, so a batch run at a time other than the one the
    // functions were read at reads `time` as before (issue #1186).
    void evaluate_deferred_functions();

    // The observables and functions at time `t` as a compiled output evaluator
    // read them (issue #2162), written where update_observables() and
    // evaluate_functions(t) leave theirs: `obs` holds the observables' totals in
    // model order, `fvals` the functions' values by declaration index. Nothing is
    // evaluated, and the species are left as they are.
    void set_outputs(double t, const double *obs, const double *fvals);

    // ─── RHS observable/function-eval gate instrumentation (T1) ──────────────
    // compute_derivs_core() refreshes observable totals + function-bound
    // parameters only when has_functions() — the ExprTk evaluator (the sole RHS
    // consumer of observable sums) runs solely inside evaluate_functions(), so
    // for a pure mass-action model both passes are dead work and are skipped.
    // These counters expose that gate for tests/benchmarks: rhs_eval_count() is
    // every RHS call; rhs_observable_eval_count() is the subset that ran the two
    // passes. Mass-action ⇒ the latter stays 0; functional ⇒ the two are equal.
    bool rhs_evaluates_observables() const; // the build-time gate decision
    std::uint64_t rhs_eval_count() const;
    std::uint64_t rhs_observable_eval_count() const;
    void reset_rhs_counters();
    // Every evaluate_functions() call that evaluated the functions, the RHS's
    // and everyone else's; evaluate_read_plan() and evaluate_deferred_functions(),
    // which evaluate part of them, are not counted. Recording a row's functions
    // is one on the interpreter and none with the compiled output evaluator, on
    // either path (issue #2162); a check the run makes at the row counts its
    // own, as a state switch's rest check does where it reads the flow near the
    // switch's surface. Not reset by reset_rhs_counters().
    std::uint64_t function_pass_count() const;

    // How many times this model walked its function bodies for
    // reaction_rate_reads() or function_group_reads(): once for its
    // definitions, however many clones made before they change run the SSA
    // (issue #2349).
    std::uint64_t read_walk_count() const;

    // ─── System time ────────────────────────────────────────────────────────
    double current_time() const;
    void set_current_time(double t);

    // ─── Pre-equilibration / carry-over sensitivity state (GH #210) ──────────
    // A two-phase pre-equilibration (ADR-0052) runs the same persistent
    // Simulator across two run() calls with NO reset between them: the species
    // state is carried over so the equilibration steady state is the
    // measurement phase's initial condition. These hooks let the CVODE
    // simulator (a) know the current species state is carried-over rather than
    // the fresh load/reset ICs, and (b) thread the prior phase's final forward-
    // sensitivity matrix dx/dθ into the next phase's yS(0) seed.

    // True iff the current species state's θ-derivative is NOT the fresh-start
    // seed — i.e. the state was produced by integrating a previous run() (whose
    // dx/dθ is generally nonzero) rather than being a θ-independent initial
    // condition. The simulator sets it at each run's state write-back;
    // save_concentrations() leaves it as it is and records it with the baseline,
    // and reset() sets it back to that (issue #1528): clear for the declared ICs
    // and for a baseline saved from a state no run advanced, set for one that
    // carries a derivative (GH #81) or was saved from an advanced state.
    // set_concentration()/set_state_from()
    // (literal/external IC assignment, θ-independent) do NOT set it. Forward
    // sensitivities requested on a dirty state without carry_sensitivities would
    // be silently wrong (fresh seeding assumes ∂x(0)/∂θ = 0), so the simulator
    // raises in that case.
    bool ic_state_dirty() const;
    void set_ic_state_dirty(bool dirty);

    // Issue #1463: whether the species state is one an SSA/PSA run wrote back.
    // Such a run stores a concentration species in a compartment whose size
    // moves (Species::ssa_live_volume_idx0 / ssa_live_volume_param_idx0) as its
    // count over the load-time size, volume_factor; everywhere else, at the
    // initial conditions or after an ODE run, the value is a concentration. A
    // run that starts from a concentration turns it into a count at the size
    // the compartment has then. Set at an SSA run's write-back; reset() puts
    // back the IC baseline's, which save_concentrations() takes from the state
    // it saves; clone() copies both.
    //
    // What reads such a state as concentrations reads it at the size each
    // compartment has, V_live (issue #1754; before, each read the count over
    // the load-time size as the concentration, X = 300 for 150): the
    // compartment's state slot, or for one an assignment rule sets, the rule's
    // value on the state read as concentrations (ssa_rule_values), as an SSA
    // run's rows and an ODE run read it, not the parameter the rule writes,
    // which holds whatever evaluated it last.
    // get_concentration() reports stored·volume_factor/V_live and
    // set_concentration() stores value·V_live/volume_factor, V_live at the
    // model's time, current_time(), and both leave the model as it was; an ODE
    // run turns the state into concentrations at its start, V_live at t_start
    // (ssa_counts_to_concentrations, which clears the flag); and
    // find_steady_state() solves from them and puts the state back as it was
    // stored. get_state_into()/set_state_from() take the values as stored and
    // leave the flag, so a get_state/set_state round trip is exact. A size
    // written over such a state keeps the counts, as a resize by an event does.
    bool ssa_counts_stored() const;
    void set_ssa_counts_stored(bool stored);

    // Turn an SSA run's state into concentrations and clear ssa_counts_stored
    // (issue #1754); nothing changes when the flag is clear. Each is read at its
    // compartment's size at time t, as get_concentration() reads it at
    // current_time().
    void ssa_counts_to_concentrations(double t);

    // The parameter values with every assignment rule evaluated at time t on
    // `state` (n_species values, as stored), for the sizes of the compartments
    // assignment rules set, read on concentrations (issue #1754): where
    // `counts`, the state is an SSA run's, and a concentration species in a
    // compartment whose size moves is read at that size, the sizes of
    // compartments rules set taken from a first evaluation on the state as
    // stored. A size that reads such a species in a compartment with a state
    // slot is exact; a value that reads one in a compartment a rule sets
    // reads it at the first evaluation's size, so callers read the sizes and
    // nothing else (an SSA run's rows read the rest on a view at these
    // sizes). The parameter a rule writes is no record of the size: building
    // an ODE Simulator evaluates the rules at t = 0, and a write of one of
    // their inputs evaluates none. The model is left as it was: species,
    // observables, functions, parameters and clock.
    std::vector<double> ssa_rule_values(double t, const double *state, bool counts) const;

    // The amount of each species an SSA run starting at t counts, before it
    // rounds them (issue #1754): stored·volume_factor, but for a concentration
    // species in a compartment whose size moves, stored·V_live at t unless the
    // state is an SSA run's counts already. The model is left as it was.
    std::vector<double> ssa_start_amounts(double t) const;

    // True iff a run() has advanced the species state since it was last at the
    // IC baseline: set at each run's state write-back, cleared by reset() and
    // save_concentrations(), untouched by set_concentration()/set_state_from(),
    // copied by clone(). Where ic_state_dirty is about θ (a derivative no save
    // forgets), this is about the initial-condition axis: from the baseline plus
    // literal changes e_k seeds ∂x(t)/∂x_k(0), as on a fresh model; from a state
    // a run moved off the baseline it does not, and the simulator refuses
    // sensitivity_ic there (issue #1528). Writable for protocol primitives that
    // put a captured state back with its flags (Simulator.parameter_scan).
    bool advanced_since_baseline() const;
    void set_advanced_since_baseline(bool advanced);

    // The 0-based species whose declared initial condition an assignment has
    // superseded (Species::ic_superseded, issue #2120), and the setter that
    // marks exactly those: for a protocol primitive that puts a captured state
    // back, which set_state() alone would read again from the values.
    std::vector<int> ic_superseded_species() const;
    void set_ic_superseded_species(const std::vector<int> &species_idx0);
    // Assign the whole state as a caller does (Model.set_state): set_state_from,
    // and each species the write changes is marked superseded exactly where its
    // new value is not its declared initial condition's; one it leaves as it
    // is keeps its mark. set_state_from() marks nothing, since the solvers
    // write and put back states through it (issue #2120).
    void assign_state_from(const double *in);

    // The prior phase's final species forward-sensitivity matrix dx/dθ, stored
    // row-major as [species_idx * n_params + param_idx] (n_species × n_params),
    // captured by the simulator at the end of a parameter-sensitivity run. The
    // accompanying parameter-name vector identifies the columns and must match
    // the next run's sensitivity_params for the seed to be consumed. Empty when
    // no seed is pending. set_concentration() leaves the written species' row
    // unknown (NaN) (issues #1950, #2194);
    // set_state_from() clears it, and so does
    // any non-sensitivity run (which advances state without tracking dx/dθ,
    // invalidating the seed); reset() re-seeds it from the IC baseline's own
    // derivative when there is one and clears it otherwise, and
    // save_concentrations() hands it to the new baseline (GH #81).
    const std::vector<double> &pending_sens_seed() const;
    const std::vector<std::string> &pending_sens_seed_param_names() const;
    // How the run that left the seed ended. A run that starts at the time it did goes on from it;
    // one that starts at another time begins its own clock.
    struct SensSeedEnd {
        double t = std::numeric_limits<double>::quiet_NaN(); // NaN: not known
        // The columns before and after its switches jumped them at that time, as the seed is laid
        // out: empty where none did. Known of a run on the held engine, where the switches it
        // schedules were all that changed there.
        bool knows_jump = false;
        std::vector<double> before;
        std::vector<double> after;
    };
    const SensSeedEnd &pending_sens_seed_end() const;
    void set_pending_sens_seed(std::vector<double> seed, std::vector<std::string> param_names,
                               SensSeedEnd end);
    void clear_pending_sens_seed();

    // Beside the seed (issue #1298): the state a sensitivity run ended at, and
    // which of its slots an assignment had put below 0 (`marks`, empty where
    // the run kept none), so that the sensitivity RHS of a run carrying a seed
    // on treats a slot it starts where that run left it as that run did. The
    // last kCarriedMarksHistory are kept, and copied with the model, but not
    // cleared with the seed: a slot takes a mark only where its value is the
    // one that run left, to the bit, so an older entry reaches no slot that has
    // changed since (a scan reinstalls its seed after clearing it, and returns
    // to the state it started from).
    struct CarriedMarks {
        std::vector<double> state;
        std::vector<char> marks;
    };
    static constexpr std::size_t kCarriedMarksHistory = 64;
    void add_carried_marks(std::vector<double> state, std::vector<char> marks);
    // The entry for a run starting at `y` (`n` slots): the newest whose state is
    // `y` to the bit, else the newest; null where none is kept. A match is made
    // the newest kept, so a state a scan returns to point after point outlasts
    // the run-end states its points add.
    const CarriedMarks *carried_marks_for(const double *y, std::size_t n);

    // True iff the IC baseline (``species[].initial_conc``, as redefined by
    // save_concentrations()) carries its own dx/dθ — i.e. reset() returns to a
    // θ-dependent initial condition and restores that derivative with it. False
    // for the literal .net/SBML ICs (GH #81).
    bool has_baseline_sens_seed() const;

    // True once save_concentrations() has redefined the IC baseline to a
    // captured state, so `species[].initial_conc` is no longer the initial
    // condition the .net / SBML input declares. set_param() stops re-resolving
    // parameter-named ICs from that point on (issue #79) rather than overwrite
    // a pre-equilibrated baseline. Latching, per model instance; carried by
    // clone(). Exposed for introspection and for the clone contract test.
    bool ic_baseline_saved() const;

    // ─── Event state carried between runs (issue #693) ──────────────────────
    // What a run leaves for the next one to continue from, beside the species
    // and the clock: each event trigger's last recorded truth, and the delayed
    // executions not yet applied. A run starting at the carried time continues
    // it: its trigger baselines are the carried ones, not each event's
    // initialValue (which describes a trigger before the simulation starts),
    // so a trigger still true at a leg boundary does not fire again, and the
    // pending executions are queued again. A held run that slides along a
    // switch's surface reads the triggers that compare the state with it off
    // the surface, not off the state, which is on it only to within a rounding
    // (issue #2057): it leaves the surfaces it slides along, and the side the
    // state went to of those it has only just left. So does one that ends as the
    // state crosses the threshold of a trigger. Any other run is a fresh start.
    // Published at every run's state write-back; cleared by reset(); copied by
    // clone().
    //
    // The history is the current trajectory's leg ends, oldest first (at most
    // kEventCarryHistory of them): a run that continues the carry appends to
    // it (after dropping the leg ends past its start: a branch it left), a
    // fresh start replaces it. A caller that rolls the clock back to one of
    // those times (rewind_event_carry: Simulator.set_state(x, time=t0), a
    // predictor-corrector step) continues the events from there. A run is
    // never matched to a history entry implicitly, since its state need not be
    // the one that entry went with.
    struct CarriedEventExecution {
        int event_idx = 0;
        double apply_time = 0.0;
        std::vector<double> frozen_values; // empty unless frozen at the trigger
    };
    // A surface slid along, by the text of its residual, and the value that has there.
    struct CarriedSlide {
        std::string surface;
        double boundary = 0.0;
    };
    // The side of its own surface that a comparison of an event's trigger is on: 0 while the run
    // slides along `surface`, and once it has left, the side it left for until the state is off it
    // by more than `band`. `surface` is empty where the comparison's own is another, or the state
    // has crossed it. `residual` is where the comparison was at the run's end: a state set since
    // is read as it stands.
    struct CarriedSide {
        int event_idx = 0;
        int comparison = 0;
        std::string surface;
        int side = 0;
        double band = 0.0;
        double residual = 0.0;
    };
    struct EventCarry {
        bool valid = false;
        double t = 0.0;
        std::vector<char> trigger;
        std::vector<CarriedEventExecution> pending;
        std::vector<CarriedSlide> slides;
        std::vector<CarriedSide> sides;
    };
    static constexpr std::size_t kEventCarryHistory = 64;
    const EventCarry &event_carry() const;
    const std::deque<EventCarry> &event_carry_history() const;
    // The newest leg end dropped from the full history, or -inf.
    double event_carry_evicted_t() const;
    // Validated against this model's events (std::invalid_argument).
    void set_event_carry(EventCarry carry);
    void set_event_carry_state(EventCarry carry, std::deque<EventCarry> history, double evicted_t);
    // At a run's write-back; `continued`: the run started from the carry.
    void publish_event_carry(EventCarry carry, bool continued);
    void clear_event_carry(); // the carry and the history
    // Roll the events back (or forward) to the leg end at time t: 1 when there
    // is one, -1 when t is older than the retained history and leg ends were
    // dropped from it, 0 otherwise; nothing changes unless 1.
    int rewind_event_carry(double t);
    // The carry a run over n_events events starting at t_start continues, or
    // nullptr when that run is a fresh start.
    const EventCarry *event_carry_for(double t_start, int n_events) const;

    // ─── Table functions ────────────────────────────────────────────────────

    // Under the name of a table function the model has, either overload puts
    // the new data in that table, in place, for the interpreter and compiled
    // code alike; it has to be read over the same index (issue #772). Under a
    // function's name it throws std::invalid_argument, as a function's body
    // cannot be replaced. A table under a new name is added, and nothing in
    // the model reads it. Bad data throws, and leaves any table as it was.
    // New data from a file may have its value column headed with the table's
    // name or the function that calls it; `header_name` is for a new table.

    /// Add a table function from a .tfun file.
    /// @param name        Function name (e.g., "cumNcases")
    /// @param filepath    Path to .tfun file
    /// @param index_name  Index variable: "time" (default), or a parameter/observable name
    /// @param method      Interpolation method: "linear" or "step"; "" (the default)
    ///                    keeps a table's own, and is "linear" for a new one
    /// @param header_name Optional .tfun column-2 header validation name; defaults
    ///                    to `name`. Differs from `name` only for embedded-form
    ///                    tfun where the runtime ID is synthetic but the .tfun
    ///                    file still labels its value column with the original
    ///                    BNG function name.
    void add_table_function(const std::string &name, const std::string &filepath,
                            const std::string &index_name = "time", const std::string &method = "",
                            const std::string &header_name = "");

    /// Add a table function from in-memory data.
    /// @param name       Function name
    /// @param xs         Sorted x values (monotonically increasing)
    /// @param ys         Corresponding y values
    /// @param index_name Index variable name
    /// @param method     Interpolation method: "linear" or "step"; "" (the default)
    ///                   keeps a table's own, and is "linear" for a new one
    void add_table_function(const std::string &name, const std::vector<double> &xs,
                            const std::vector<double> &ys, const std::string &index_name = "time",
                            const std::string &method = "");

    /// Number of registered table functions.
    int n_table_functions() const;

    /// Names of all registered table functions.
    std::vector<std::string> table_function_names() const;

    /// Evaluate the tf_id-th table function at index value x. Used by the
    /// codegen RHS path: the C thunk receives a void* pointing at this model
    /// and dispatches by tf_id (0-based, in the order tfun-bodied functions
    /// appear in the .net "begin functions" block).
    /// @throws std::out_of_range if tf_id is out of bounds.
    double evaluate_table_function_at(int tf_id, double x) const;

    /// Specs for every registered table function, in the same order as
    /// table_function_names() and the runtime dispatch ID. The model-based
    /// codegen path uses this to emit the right index expression
    /// (t / p[idx] / obs[idx]) at each tfun call site.
    std::vector<TableFunctionSpec> table_function_specs() const;

    /// The knots of every time-indexed table function, sorted and unique: the
    /// times at which such a function's value (step) or slope (linear) breaks.
    std::vector<double> time_table_knots() const;

    /// The value of *expression* at each of *times*, with the model's clock set
    /// to that time and everything else left as it stands (issue #891). For an
    /// expression that reads the clock, parameters and builtins only: this is
    /// the evaluator's own arithmetic for a rate law's condition, which is what
    /// decides the double at which the condition flips. A function slot, an
    /// observable or a species is read at its present value, not at the time
    /// asked. Compiled once per text; the clock is put back before returning.
    ///
    /// *shift* is the value of the variable `bngsim_scan_shift_` while the
    /// expression is evaluated. A condition on a counter that started at 7 is
    /// asked about as a text over `time() + bngsim_scan_shift_`, so the text,
    /// and with it the compiled expression, is one for every run whatever the
    /// counter started at.
    /// @throws std::runtime_error if the expression does not compile.
    std::vector<double> evaluate_over_times(const std::string &expression,
                                            const std::vector<double> &times,
                                            double shift = 0.0) const;

    // ─── Draws in event assignments (issue #2351) ────────────────────────────
    // Whether an event assignment calls a `distrib_*` function.
    bool events_draw() const;
    // Hand the evaluator the stream a run keeps for its events (nullptr: none).
    // SSA, PSA and ODE set it for the length of a run and clear it after.
    void set_event_rng(std::mt19937_64 *rng);

    // ─── Expression evaluator access ─────────────────────────────────────────
    ExpressionEvaluator &evaluator();

  private:
    std::unique_ptr<Impl> impl_;

    // clone(), and held_copy() where `held` is given (issue #2051).
    NetworkModel clone_(const HeldSpec *held) const;

    // The dual evaluation (model_dual.cpp): built on first use, and again when
    // the model's expressions change; `seed_param` is a parameter index or -1.
    // An evaluation runs on a lane of the shadow, on Duals or on LeadDuals
    // (issue #2279): dual_evaluate_ on the lane given, dual_evaluate_seeded_,
    // for one along a direction, on Duals and where a leading term begins
    // there, again on LeadDuals.
    struct DualShadow;
    DualShadow *dual_shadow_();
    // `dt` moves the time, and with `names_move` a species an expression names
    // moves as `dconc` says. `reads`, where given, is what the caller reads
    // next: no other observable or function is evaluated.
    template <class Lane>
    bool dual_evaluate_(Lane &lane, double t, const double *conc, const double *dconc,
                        int seed_param, bool functions_only, bool with_deferred, double dt = 0.0,
                        bool names_move = false, const ReadPlan *reads = nullptr);
    bool dual_evaluate_seeded_(DualShadow &shadow, DualContext &ctx, double t, const double *conc,
                               const double *dconc, int seed_param, bool functions_only,
                               bool with_deferred);
    // A Jacobian's column at the two speeds, with only the functions that move
    // along it evaluated; the reactions' part of an evaluation; the lane of
    // LeadDuals, built on first use; and the functions each column moves.
    bool dual_evaluate_column_(DualShadow &shadow, DualContext &ctx, double t, const double *conc,
                               const double *dconc, int column, bool &lead_ready);
    template <class Lane> bool dual_reactions_(Lane &lane, const double *conc, const double *dconc);
    bool dual_lead_lane_(DualShadow &shadow);
    bool dual_moving_(DualShadow &shadow);
    bool dual_matches_rhs_(DualShadow &shadow, double t, const double *conc);

    // What a rate or a trigger reads through the model's definitions (#719).
    struct RateDeps {
        bool time = false;    // the clock, directly or through a definition
        bool clock = false;   // the same, without a rate accessor (issue #961)
        bool unknown = false; // something whose reads cannot be named
        std::set<int> species;
    };
    // What a definition's text says it reads: the clock, a rate accessor, and
    // what the index of a table function it calls names.
    struct TextScan;
    // Who reads the time through whom (issue #2371). A node for each parameter,
    // by index, then one for each function; a parameter a function writes reads
    // that function.
    struct TimeReads {
        std::vector<char> time;                // moves with the time whatever functions are held
        std::vector<char> clock;               // the same, without a rate accessor
        std::vector<char> own_clock;           // the function's own text reads the clock
        std::vector<int> reads_all;            // reads a running derivative: every parameter
        std::vector<std::vector<int>> readers; // the nodes that read it directly
    };
    const TimeReads &time_reads_() const;
    TimeReads find_time_reads_() const;
    // Which nodes read the clock, a rate accessor apart.
    std::vector<char> nodes_reading_clock_() const;
    RateDeps rate_dependencies_(std::vector<int> params, const std::vector<std::string> &texts,
                                const std::vector<char> *pc_functions = nullptr,
                                bool texts_clock = true) const;
    RateDeps reaction_rate_dependencies_(int rxn_idx0) const;
    // One probe of the right-hand side into the rateOf buffer:
    // compute_derivs() makes 1 + rateof_flow_nesting() of them before its own
    // pass, and refresh_rateof_derivs() 1 + rateof_nesting(). On a probe a
    // species its reaction does not change takes nothing of the rate
    // (compute_derivs_core).
    void refresh_rateof_derivs_once_(double t, const double *conc);
    // The rateOf buffer's entries of `plan.rates` alone, to the bit as
    // refresh_rateof_derivs() leaves them, with `plan.rate_groups` evaluated.
    void refresh_planned_rates_(const double *conc, const ReadPlan &plan);
    // Fills, once and under a mutex, what rateof_nesting() and
    // rateof_flow_nesting() answer from.
    void ensure_rateof_reads_() const;
    // What the expressions `groups[k]` read between them, for each k: the
    // species named and the species whose rateOf is read. `known[k]` false
    // where something else is read.
    void expression_reads_(const std::vector<std::vector<int>> &groups,
                           std::vector<std::vector<int>> &species_out,
                           std::vector<std::vector<int>> &rateof_out,
                           std::vector<char> &known) const;
    void set_load_warnings_(std::vector<std::string> warnings);

    /// The single-pass RHS body (GH #106). compute_derivs() and
    /// refresh_rateof_derivs() wrap this: the rateOf probe and the real pass are
    /// both `compute_derivs_core` calls, differing only in which buffer they read
    /// (current_derivs, via the rate_of__<species> accessors) and write.
    ///
    /// `probe` true for a pass into the rateOf buffer. A species its reaction
    /// does not change takes zero times the rate (Reaction::net_loss), which
    /// is nothing unless the rate is not finite; and on a probe a rate law
    /// reads rateOfs that are not filled yet, or are the call before's, so
    /// `1/rateOf(A)` is infinite there with nothing wrong with the model. A
    /// probe leaves those species alone, and what they are told of a rate
    /// that is not finite they are told by compute_derivs()'s own pass, where
    /// the rate is the model's.
    void compute_derivs_core(double t, const double *conc, double *derivs, bool probe = false);

    /// Solve one strongly-connected group of functions — `var_param_bindings`
    /// entries [lo, hi) — instead of sweeping it once (issue #621). See
    /// model.cpp for why it is Newton on g(x) = F(x) - x rather than iteration
    /// of F. Called only for a group of two or more, so an acyclic model never
    /// reaches it.
    void solve_function_cycle(size_t lo, size_t hi);

    /// One observable's total, and one function group's values: what
    /// update_observables() and evaluate_functions() do for each, and what
    /// evaluate_read_plan() does for the ones a plan names (issue #1278).
    void update_observable_(size_t oi, const double *conc);
    void evaluate_function_group_(size_t g, bool with_deferred);

    // reaction_rate_reads() and function_group_reads() as found, before the
    // slot that keeps them (issue #2349).
    std::vector<RateReads> find_reaction_rate_reads_() const;
    std::vector<GroupReads> find_function_group_reads_() const;

    /// Internal helper: register a TableFunction with the expression evaluator
    /// and bind its index pointer to the appropriate model variable.
    void register_table_function_(TableFunction &tf);

    /// The table function named `name`, or nullptr.
    TableFunction *table_named_(const std::string &name) const;

    /// The function whose body calls the table `name`, or "" (issue #772).
    std::string function_calling_table_(const std::string &name) const;

    /// Throw if a function is named `name` and the table does not back it
    /// (issue #772).
    void require_new_table_name_(const std::string &name, bool backs_a_function) const;

    /// Throw unless new data for `held`, read over `index_name`, may replace
    /// its data: the builder declaring one name twice, or a different index,
    /// is refused (issue #772).
    void require_replaceable_(const TableFunction &held, const std::string &index_name,
                              bool backs_a_function) const;
    void require_same_index_(const TableFunction &held, const std::string &index_name) const;

    /// Register `tf` and keep it; `backs_a_function` says the model reads it.
    void keep_table_function_(std::unique_ptr<TableFunction> tf, bool backs_a_function);

    /// The interpolation `method` names, or with "" `held`'s own (linear for
    /// a new table).
    InterpolationMethod method_for_(const TableFunction *held, const std::string &method,
                                    const std::string &name) const;

    /// add_table_function's two shapes. ModelBuilder calls them with
    /// `backs_a_function` set for a `.net` tfun, whose table takes the name of
    /// the function it is the body of; the public overloads never set it.
    void add_table_function_(const std::string &name, const std::string &filepath,
                             const std::string &index_name, const std::string &method,
                             const std::string &header_name, bool backs_a_function);
    void add_table_function_(const std::string &name, const std::vector<double> &xs,
                             const std::vector<double> &ys, const std::string &index_name,
                             const std::string &method, bool backs_a_function);

    /// Re-resolve every species IC that a parameter names, from the current
    /// parameter values (issue #79). Called at the end of set_param(), after
    /// the derived-parameter re-evaluation. See model.cpp for the rules.
    void refresh_param_ref_ics();

    /// Re-derive the storage convention (`Species::volume_factor`, and an
    /// amount-declared `initial_conc = amount/V`) from the current compartment
    /// sizes (issue #170). Called from set_param() when the written parameter is
    /// a compartment size, after the derived-parameter re-evaluation. See
    /// model.cpp for why only the species-side halves live here.
    void refresh_compartment_volume_state();

    /// Does this bound address carry live state — a species concentration, an
    /// observable total, or a rateOf accessor (issue #52)? The single
    /// definition of "moves with the trajectory"; the event-sensitivity guard
    /// and the state-dependent-trigger classification both read it, so the two
    /// cannot disagree about what makes a trigger state-dependent.
    bool is_state_address(const double *addr) const;
};

// Hands `model`'s evaluator a run's event stream for the life of the object, so
// a draw in an event assignment takes its number from it, and takes it back
// when the run ends, however it ends (issue #2351).
class EventRngBinding {
  public:
    EventRngBinding(NetworkModel &model, std::mt19937_64 &rng) : model_(model) {
        model_.set_event_rng(&rng);
    }
    ~EventRngBinding() { model_.set_event_rng(nullptr); }
    EventRngBinding(const EventRngBinding &) = delete;
    EventRngBinding &operator=(const EventRngBinding &) = delete;

  private:
    NetworkModel &model_;
};

} // namespace bngsim
