// bngsim/src/model_impl.hpp — Definition of NetworkModel::Impl
//
// Shared between model.cpp and net_file_loader.cpp.
// NOT part of the public API — lives in src/, not include/.

#pragma once

#include "bngsim/expression.hpp"
#include "bngsim/model.hpp"
#include "bngsim/table_function.hpp"
#include "bngsim/types.hpp"

#include <atomic>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bngsim {

// ─── Shared immutable model data ─────────────────────────────────────────────
//
// All data that is IMMUTABLE after build() completes. Shared across clones
// via shared_ptr<const> to eliminate deep-copying of large vectors.
// For fceri_gamma (3744 sp, 58K rxns), this avoids copying ~10MB of
// reaction data per clone() call.
//
// Safety contract: after ModelBuilder::build() populates this struct and
// wraps it in shared_ptr<const>, no code path modifies it. All const refs
// returned by NetworkModel accessors point into this struct.
//
// A held copy (issue #2051) has parameters its source has not, so it has its
// own: held_shared_data() in model.cpp copies every field build() fills. A
// field added here is copied there too.
struct SharedModelData {
    std::vector<Reaction> reactions;
    std::vector<StoichEntry> stoichiometry;

    // Name → index lookups (0-based)
    std::unordered_map<std::string, int> param_name_to_idx;
    std::unordered_map<std::string, int> observable_name_to_idx;
    std::unordered_map<std::string, int> function_name_to_idx;
    std::unordered_map<std::string, int> species_name_to_idx;

    // Variable parameters: indices of parameters whose values come from functions.
    // (func_idx, param_idx) — both 0-based into their respective vectors.
    //
    // Ordered by strongly-connected component, each group after the groups it
    // reads (GH #76, issue #621). `function_scc_starts` cuts it into those
    // groups: group g is the half-open range
    // [function_scc_starts[g], function_scc_starts[g+1]), and the vector ends
    // with a sentinel equal to var_param_bindings.size(), so the group count is
    // function_scc_starts.size() - 1.
    //
    // A group of ONE is an ordinary function: evaluating it once, in this order,
    // is exact, which is every function in every model in the corpus but one.
    // A group of two or more is a simultaneous system — functions that read each
    // other — which no order resolves one at a time; `evaluate_functions()`
    // solves such a group instead of sweeping it. Keeping the grouping here
    // rather than rediscovering it per call is what keeps the acyclic path
    // identical to a plain ordered walk.
    std::vector<std::pair<int, int>> var_param_bindings;
    std::vector<int> function_scc_starts;

    // Derived (expression-valued) parameters in DEPENDENCY order: 0-based
    // indices into `parameters`, each listed after every derived parameter its
    // expression reads (issue #568). Exactly the parameters build() left with
    // `evaluator_id >= 0` — the set `NetworkModel::refresh_derived_params()`
    // walks, and the only set any re-evaluation pass may walk, since a
    // declaration-order pass over a chain reads a stale link. Not every
    // parameter: a constant, a demoted `gamma = 1/7` and a function-bound slot
    // are all absent. A reference cycle cannot appear here at all — `build()`
    // refuses one (issue #617) rather than publishing an order that does not
    // exist — so one pass over this vector is always exact.
    std::vector<int> derived_param_order;

    // Species whose initial concentration is set by a parameter (.net "begin
    // species" entries with a parameter name in the IC column). Stored as
    // (species_idx0, param_idx0) pairs. Used by forward-sensitivity setup to
    // seed s(0) = ∂y(0)/∂p with the IC Jacobian column.
    std::vector<std::pair<int, int>> species_ic_param_refs;

    // Directory from which the .net file was loaded (for resolving relative
    // paths to .tfun files).
    std::string net_file_dir;

    // Jacobian sparsity pattern (CSC format) for sparse ODE solver.
    //
    // The CSC structure (n/nnz/col_ptrs/row_indices/density) is computed by
    // build() and immutable thereafter. The Curtis-Powell-Reid coloring fields
    // inside it are NOT: they are lazily materialized (GH #29) by
    // ensure_jacobian_coloring() on first use, because only the sparse-FD
    // Jacobian callback consumes them and only a minority of models ever take
    // that path. `mutable` covers exactly that one deferred write — the same
    // sanctioned exception to the "immutable after build()" contract above as
    // conservation_laws below, with the same guarantee: the coloring is written
    // exactly once under jac_coloring_once and never changes afterward, so every
    // const ref returned by jacobian_sparsity() stays valid across it. The CSC
    // structure is never touched after build(), so a reader holding `jac_sparsity`
    // for its col_ptrs/row_indices races with no one; readers of the *coloring*
    // must go through ensure_jacobian_coloring().
    mutable JacobianSparsity jac_sparsity;
    // The species each function reads (function_species_reads(), issue #2034).
    std::vector<std::vector<int>> function_species_reads;
    mutable std::once_flag jac_coloring_once;

    // Estimated fill of an LU factorization of the Newton matrix I - gamma*J:
    // nnz(L+U) / n^2 from KLU's symbolic analysis (BTF + AMD) of `jac_sparsity`
    // plus the diagonal — an upper bound on what the AMD-ordered solver fills,
    // close to it on the nets it matters for (compute_lu_fill_estimate has the
    // numbers). The linear-solver routing reads it
    // (bngsim/sparse_jacobian.hpp: a Jacobian that is sparse but whose LU fills
    // in is factored densely), and only for models in the size range where that
    // question arises, so it is computed lazily, once, by
    // ensure_lu_fill_estimate() and shared across clones — the same sanctioned
    // deferred write as the coloring above. -1 until computed, and on a build
    // without KLU.
    mutable double lu_fill_estimate = -1.0;
    mutable std::once_flag lu_fill_once;

    // Analytical Jacobian pre-computed structure.
    AnalyticalJacobianData analytical_jac;

    // Conservation laws detected from the stoichiometry matrix.
    //
    // Lazily materialized (GH #102): the detector is dense O(ns^3) Gaussian
    // elimination, consumed ONLY by the steady-state solver and the public
    // conservation_laws() accessor — never by ODE/SSA integration. It is NOT
    // computed at build(); ensure_conservation_laws() computes it on first
    // access and caches it here (once, thread-safe, shared across clones), so
    // ODE/SSA-only runs never pay for it. This is the one sanctioned exception
    // to the "immutable after build()" contract above: the write happens exactly
    // once under conservation_laws_once and the materialized value never changes
    // afterward, so a const ref to it stays valid. (A model whose laws follow
    // its compartment sizes returns its own instead, issue #758 below, and that
    // ref holds until a size is written and the laws are asked for again.)
    // When conservation_laws_enabled is false (set_compute_conservation_laws(
    // false)) it is never computed and stays empty (n_species only), for callers
    // that need the full unreduced system.
    mutable ConservationLaws conservation_laws;
    mutable std::once_flag conservation_laws_once;
    bool conservation_laws_enabled = true;

    // Issue #758 — a law across compartments of different size has the sizes
    // in its coefficients (A + 2·B for V = 1 and 2), and a size is a parameter
    // a write can move (#170). Where a reaction joins species under different
    // size parameters the laws are therefore kept by each model for the sizes
    // it has (NetworkModel::Impl::volume_laws), and not here.
    mutable bool conservation_follow_volumes = false;
    mutable std::once_flag conservation_follow_volumes_once;
};

// Lazily compute (once) and return the model's conservation laws. On the first
// call with conservation_laws_enabled it runs the dense stoichiometric
// null-space detector, caches the result in `sd`, and returns it; later calls
// return the cached value; a disabled model returns the empty laws immediately.
// `species` supplies only the species count and fixed flags — both structural
// and identical across clones, so any instance may trigger the shared compute.
// Defined in model_builder.cpp next to detect_conservation_laws().
const ConservationLaws &ensure_conservation_laws(const SharedModelData &sd,
                                                 const std::vector<Species> &species);

// Issue #758 — whether the model's laws move with a compartment size a write
// can change (decided once, from structure), and the laws at the volumes
// `species` has now. Defined in model_builder.cpp beside the detector.
bool conservation_laws_follow_volumes(const SharedModelData &sd,
                                      const std::vector<Species> &species);
// Issue #758 — the species each law of `cl` holds: NetworkModel::
// conservation_law_members() for laws already in hand.
std::vector<std::vector<int>> conservation_law_members_of(const ConservationLaws &cl);

ConservationLaws conservation_laws_at(const SharedModelData &sd,
                                      const std::vector<Species> &species);

// Lazily compute (once) the Curtis-Powell-Reid coloring of the Jacobian
// sparsity pattern and return the pattern with it materialized. The coloring is
// consumed ONLY by the sparse colored-FD Jacobian callback, so build() does not
// compute it; the first caller that needs it pays, later calls and other clones
// reuse it. A pattern with no structural nonzeros is left uncolored (n_colors
// stays 0) — there is nothing to perturb. Defined in model_builder.cpp next to
// compute_coloring().
const JacobianSparsity &ensure_jacobian_coloring(const SharedModelData &sd);

// Lazily compute (once) and return SharedModelData::lu_fill_estimate. -1 on a
// build without KLU or when the symbolic analysis fails. Defined in
// model_builder.cpp next to compute_coloring().
double ensure_lu_fill_estimate(const SharedModelData &sd);

// The value to STORE in `species[i].concentration` / `.initial_conc` when
// parameter `param_value` names species `sp`'s initial condition — i.e. one
// entry of SharedModelData::species_ic_param_refs resolved at the current
// parameter values.
//
// Two callers must agree on this, which is the whole reason it is a function:
// ModelBuilder::build() resolves the refs once at load, and
// NetworkModel::set_param() re-resolves them whenever a parameter moves
// (issue #79). A rule that lived in only one of them is the drift that #79's
// dose scan ran into from the other side.
//
// The conversion is the SBML loader's, inverted. A `.net` IC column and every
// hOSU=false SBML species store a concentration and the parameter names it
// directly, so the factor is 1 and this is the identity. A
// hasOnlySubstanceUnits=true species's symbol denotes an AMOUNT (the loader's
// `amount_valued`), and the engine stores amount/V_static — so a parameter that
// names its IC names an amount and has to be divided by the compartment volume,
// exactly as the loader's initialAmount / initialAssignment branches do. V = 0
// is left undivided, matching those branches.
inline double resolve_ic_from_param(const Species &sp, double param_value) {
    if (sp.amount_valued && sp.volume_factor != 0.0)
        return param_value / sp.volume_factor;
    return param_value;
}

// Full definition of NetworkModel::Impl.
// model.hpp forward-declares it; this header provides the body.
//
// ── CLONE() CONTRACT — read this when adding a new field below ──────────────
//
// `NetworkModel::clone()` is hand-rolled (model.cpp:60). Every per-instance
// field of `Impl` must be addressed there explicitly. There is no
// compile-time enforcement; the canonical exercise is
// `python/tests/test_model_clone.py` — extend it when you add a field.
//
// For each new mutable field, decide:
//
//   1. **Deep copy** vs share-pointer. If the field is mutated after build()
//      it must be deep-copied. If it's immutable post-build, prefer adding
//      it to `SharedModelData` instead.
//
//   2. **Evaluator rebinding**. If the field exposes addresses to the
//      ExprTk evaluator (e.g., `&p.value`, `&obs.total`, `&sp.concentration`),
//      the cloned evaluator must rebind those addresses to the clone's
//      copy of the field via `define_variable`.
//
//   3. **Expression re-compile**. If the field stores `evaluator_id` indices
//      (parameter expressions, function bodies, event trigger / delay /
//      priority / assignment-RHS expressions, table-function callable
//      registrations), each index is local to the *original* evaluator. The
//      clone must read the cached preprocessed string from the original
//      evaluator's `preprocessed_expr(idx)` and re-compile it via
//      `compile_preprocessed` to get a fresh index in the cloned evaluator.
//
//   4. **Order dependency**. Re-compilation order matters: a parameter
//      expression that references a function-derived parameter slot needs
//      the parameter rebound first; a function expression that references
//      a table function needs the table function registered first; an
//      event trigger that references a species needs the species rebound
//      first. The current ordering in `clone()` is documented at its top.
//
// Past silent-correctness bugs caught only after a real symptom:
//   * `events` was never copied at all (Phase 5b). DSMTS event cases
//     fired 0/N reps because cloned models had empty event lists.
//   * Species names were not rebound to the cloned evaluator. Event
//     trigger expressions referencing species failed to compile in the
//     clone with `ExprTk ERR239 — Undefined symbol`.
//   * `Event::assignment_rescale_size_expr` (issue #936) kept the source's
//     expression index, so every clone read another expression as a resized
//     compartment's size. Any new evaluator-indexed field must be recompiled
//     in `clone()` too.
//
// Both bugs were latent because the .net regression corpus has no events
// and no species-referencing trigger expressions. Convention is the only
// thing keeping this file consistent — the test file enforces it.
struct NetworkModel::Impl {
    // ── Shared immutable data (shared across clones) ─────────────────────
    std::shared_ptr<const SharedModelData> shared;

    // ── Mutable per-instance data ────────────────────────────────────────
    std::vector<Species> species;

    // Issue #758 — this model's conservation laws where they follow its
    // compartment sizes, with the volume factors they were found at. Found
    // again when a size has been written. A clone takes the pointer, so a
    // batch whose entries write no size finds the laws once, on the model it
    // clones, and not once an entry.
    mutable std::shared_ptr<const ConservationLaws> volume_laws;
    mutable std::vector<double> volume_laws_at;
    std::vector<Observable> observables;
    std::vector<Parameter> parameters;
    std::vector<Function> functions;

    // Whether model has any functional rate laws or table functions.
    // Mutable because register_table_function_() can set it post-build.
    bool has_functions = false;

    // Whether any function's value can move with simulation time alone, i.e.
    // whether some function expression names `time` or reads a time-indexed
    // table function (issue #654). Established SYNTACTICALLY: build() scans the
    // compiled function expressions for the `time` token, and
    // register_table_function_() sets it for a time-indexed tfun (hence mutable
    // post-build, like has_functions). The SSA reads it to decide whether the
    // direct method needs piecewise-constant sub-stepping — a decision that
    // cannot be made by sampling the functions, because three (or any finite
    // number of) probe values do not determine that a function is constant.
    bool functions_use_time = false;

    // Cache of the most recent function values, indexed by function
    // *declaration* index (parallel to `functions`). Populated as a side effect
    // of evaluate_functions() so the output-recording path can read function
    // values without a second interpreted ExprTk pass over every function (GH
    // #136 — observable/expression evaluation dominated large-model wall time).
    // Lazily sized on the first evaluate_functions() call; a function whose
    // evaluator_id < 0 keeps its 0.0 slot, matching function_values(). Pure
    // recomputable cache: clone() leaves it default-empty (re-filled on the
    // clone's next evaluate_functions()), so it is exempt from the clone
    // contract below.
    std::vector<double> function_value_cache;

    // Reusable buffers for solve_function_cycle() (issue #621), so a model with
    // a cyclic function group does not allocate four vectors per RHS evaluation.
    // Per-instance and pure scratch: every field is overwritten before it is
    // read, so clone() leaves it empty like function_value_cache.
    struct FnCycleScratch {
        std::vector<double> x, f, g, jac;
    };
    FnCycleScratch fn_cycle_scratch;

    // System time
    double current_time = 0.0;

    // ── Pre-equilibration / carry-over sensitivity state (GH #210) ───────────
    // ic_state_dirty: true once a run() has advanced the species state past the
    // load/reset ICs (or a snapshot of such a state was restored).
    // set_concentration/set_state leave it as it is. pending_sens_seed: the prior
    // phase's final dx/dθ (row-major [species*np + param]) plus its column
    // parameter names and how it ended, threaded into the next phase's yS(0)
    // seed when carry_sensitivities is set. clone() copies these (a clone is a faithful
    // snapshot of live state, like `species`/`current_time`); reset() sets them
    // back to the baseline's own (baseline_dirty, baseline_sens_seed below),
    // set_concentration zeroes its species' row (issue #1950), and the other
    // manual-state mutators clear the seed.
    bool ic_state_dirty = false;
    std::vector<double> pending_sens_seed;
    std::vector<std::string> pending_sens_seed_param_names;
    NetworkModel::SensSeedEnd pending_sens_seed_end;
    // The states recent sensitivity runs ended at and which of their slots an
    // assignment had put below 0, oldest first, for the sensitivity RHS of a
    // run that carries a seed on (issue #1298; NetworkModel::carried_marks_for).
    std::deque<NetworkModel::CarriedMarks> carried_marks;

    // Whether the species state is an SSA/PSA run's (NetworkModel::
    // ssa_counts_stored, issue #1463), and whether the IC baseline is one.
    bool ssa_counts_stored = false;
    bool baseline_ssa_counts_stored = false;

    // Event state carried between runs (issue #693; NetworkModel::event_carry).
    NetworkModel::EventCarry event_carry;
    std::deque<NetworkModel::EventCarry> event_carry_history;
    double event_carry_evicted_t = -std::numeric_limits<double>::infinity();

    // ── Has save_concentrations() redefined the IC baseline? (issue #79) ──────
    // set_param() re-resolves every species IC that names the written parameter
    // (or a derived parameter that reads it), because `A() Stot` says A's
    // initial condition IS Stot and a dose scan over Stot has to move it. That
    // claim only holds while `initial_conc` is still the DECLARED initial
    // condition. save_concentrations() redefines it to the current — typically
    // pre-equilibrated — state, at which point the .net/SBML IC no longer
    // describes the baseline and re-resolving it would silently discard the
    // equilibration. Latching here retires the rebuild for the model's
    // remaining life; there is no un-save. clone() copies it with the baseline
    // it describes.
    bool ic_baseline_saved = false;

    // ── The IC baseline's own θ-derivative (GH #81) ───────────────────────────
    // save_concentrations() redefines initial_conc to the *current* state, which
    // in a pre-equilibration protocol is x_ss(θ) — a baseline whose ∂x(0)/∂θ is
    // the carried dx/dθ, not zero. Stashing that derivative alongside the new
    // baseline lets reset() restore the baseline WITH its derivative, instead of
    // silently reverting a θ-dependent initial condition to fresh-start seeding.
    // Empty for the declared ICs and for a save_concentrations() taken with no
    // carried derivative. clone() copies these with the baseline they describe.
    std::vector<double> baseline_sens_seed;
    std::vector<std::string> baseline_sens_seed_param_names;
    NetworkModel::SensSeedEnd baseline_sens_seed_end;
    // Whether the baseline is a state a run advanced (issue #1528): the
    // ic_state_dirty of the state save_concentrations() captured. With no seed
    // above, such a baseline is x(θ) with no known dx/dθ, not literal ICs, and
    // reset() puts the carried-over mark back with it, so a sensitivity run
    // from it raises as one from the live state would. False for the declared
    // ICs and for a save of a state no run advanced (set_concentration doses
    // on a fresh model). clone() copies it with the baseline.
    bool baseline_dirty = false;
    // Whether a run() has advanced the live state since it was last at the IC
    // baseline (issue #1528, from the review of its fix). Set at each run's
    // state write-back; cleared by save_concentrations() (the state is now the
    // baseline) and by reset() (the state is the baseline again); left alone by
    // set_concentration/set_state_from (literal changes of a state relative to
    // the baseline); copied by clone(). ic_state_dirty above is about θ: a state
    // a run ever produced is x(θ) with no known dx/dθ, saved or not. This is
    // about the initial-condition axis: e_k seeds ∂x(t)/∂x_k(0) while the state
    // is the baseline plus literal changes, as on a fresh model, and does not
    // once a run has moved the state off it, so the simulator refuses
    // sensitivity_ic there. (Comparing the state with the baseline bit for bit
    // read a run that ended where it started, at a fixed point, as the baseline,
    // and a literal dose on a saved baseline as a carried state.)
    bool advanced_since_baseline = false;

    // RHS instrumentation counters (T1 — gate ODE RHS observable/function eval).
    // Diagnostics only: rhs_eval_count counts every compute_derivs_core() call;
    // rhs_obs_func_eval_count counts the subset of those calls that actually ran
    // update_observables() + evaluate_functions() (i.e. has_functions). For a
    // pure mass-action model the second stays 0 while the first grows — the
    // observable/function passes are dead work and are skipped. Pure
    // recomputable per-instance state: clone() builds a fresh Impl so both reset
    // to 0 in the clone (same exemption as function_value_cache), and nothing
    // numeric depends on them — exempt from the clone contract below.
    std::uint64_t rhs_eval_count = 0;
    std::uint64_t rhs_obs_func_eval_count = 0;
    // Every evaluate_functions() call that evaluated the functions, from
    // wherever it came (issue #2162). Diagnostics only, and exempt from the
    // clone contract as the two above are.
    std::uint64_t function_pass_count = 0;

    // ── SBML rateOf csymbol support (GH #106) ────────────────────────────
    // True iff the model references rateOf(species) anywhere (event triggers,
    // rate-rule / assignment-rule functions). When false, compute_derivs() is
    // byte-identical to pre-#106 and these buffers stay empty.
    bool uses_rateof = false;
    // Live instantaneous species derivatives dx/dt. The `rate_of__<species>`
    // accessor variables are ExprTk-bound to &current_derivs[species_idx0], so
    // this vector is sized once at build() (to n_species, zero-init) and never
    // resized — the bound addresses must stay stable. Refreshed by the probe in
    // compute_derivs() / refresh_rateof_derivs() before any rateOf read.
    std::vector<double> current_derivs;
    // Scratch output for the probe pass so it never writes the accessor source
    // (current_derivs) while compute_derivs_core reads it. Published into
    // current_derivs atomically once the probe completes. Sized with
    // current_derivs.
    std::vector<double> rateof_scratch;

    // Expression evaluator (ExprTk)
    std::unique_ptr<ExprTkEvaluator> evaluator;

    // Table functions
    // Stored as unique_ptrs so the TableFunction objects have stable addresses
    // for the ExprTk zero-arg function adapter pointers.
    std::vector<std::unique_ptr<TableFunction>> table_functions;

    // Events
    // Discrete state assignments triggered by boolean conditions.
    std::vector<Event> events;

    // ── Event-trigger residuals for forward sensitivity (issue #144) ─────
    // Per event, parallel to `events`: the ExprTk expression id of the
    // trigger's residual `lhs − rhs`, the species that can move it, and the
    // reason there is none. Sentinels are deliberately distinct so "not looked
    // at yet" can never be read as "looked at, and there is none":
    //     -2 → not resolved yet (the lazy state; also the state a clone starts in)
    //     -1 → resolved, and the trigger is not a single relational comparison
    //    >=0 → the compiled residual
    // A pure recomputable cache: every entry is a function of the trigger's own
    // preprocessed text, so clone() re-derives rather than copying an
    // expression id that means nothing in the clone's evaluator. Sized lazily
    // by NetworkModel::event_trigger_residual_expr().
    std::vector<int> event_trigger_residual_idx;
    std::vector<std::vector<int>> event_trigger_residual_species;
    std::vector<std::string> event_trigger_residual_reason;
    // And the comparison the residual comes from (issue #947): its rising
    // orientation without whitespace, and whether it is strict. Empty where
    // there is no residual.
    std::vector<std::string> event_trigger_comparison;
    std::vector<char> event_trigger_strict;

    // For each species, the species whose rateOf its derivative reads; state
    // 1 known, 2 cannot be said (0 until they are filled).
    std::vector<std::vector<int>> derivative_rateof_reads;
    int derivative_rateof_reads_state = 0;
    // The species whose rateOf something other than a derivative reads (an
    // event's trigger, value, delay or priority; a function that is no rate
    // law). Filled with derivative_rateof_reads.
    std::vector<int> rateof_read_elsewhere;
    int rateof_nesting = 0;
    int rateof_flow_nesting = 0;
    // The species of a ring of derivatives that read each other's rateOf
    // (`X' = rateOf(Y); Y' = rateOf(X)`, or `X' = rateOf(X)`), in the order
    // each reads the next: an algebraic loop, which the model is refused for
    // (NetworkModel::rateof_ring_refusal). Empty where there is none.
    std::vector<int> rateof_ring;
    // The six above are filled once, under the mutex, and read only after
    // `rateof_reads_ready` says so (NetworkModel::ensure_rateof_reads_). A
    // clone asks its original for them, and may do so while the original is
    // being evaluated on another thread: with the lists marked known before
    // they were filled, such a clone came away with empty ones.
    std::mutex rateof_reads_mutex;
    std::atomic<bool> rateof_reads_ready{false};

    // Memo for NetworkModel::expression_support(), keyed by expression id:
    // (species support, parameter support). The event-jump differences ask for
    // the same handful of expressions at every fire, and the walk builds
    // address→index maps over the whole model each time — on a spiking model
    // that is the difference between O(1) and O(n_species) per fire.
    //
    // The answer is a property of the expression graph, which build() fixes
    // except for two post-build mutations, and both CLEAR this memo (issue
    // #773): set_param() flipping a parameter's is_expression (a detach shrinks
    // a support; since #188 a re-attach grows it back, and a stale shrunken
    // entry would under-difference, writing dh/dp = 0 for real primaries), and
    // set_function_eval_expression() replacing a function body. Any new
    // mutation of is_expression, a parameter or function evaluator_id, or
    // var_param_bindings after build() must clear it too.
    // Recomputable, so clone() leaves it empty (same exemption as
    // function_value_cache).
    struct ExpressionSupport {
        std::vector<int> species;
        std::vector<int> params;
        bool may_step = false;
    };
    std::unordered_map<int, ExpressionSupport> expression_support_cache;

    // Memo for NetworkModel::trigger_read_plan() (issue #1278): read_plan()
    // over every event's trigger, found once rather than once a run. It follows
    // the references expression_support() follows, from expressions build()
    // fixes, so it is reset where a function body is replaced
    // (set_function_eval_expression) and where a table function is kept, which
    // makes the plan whole. Any new post-build mutation of a function body,
    // var_param_bindings or the events must reset it too. Indices only, but
    // recomputable, so clone() leaves it empty like expression_support_cache.
    std::optional<NetworkModel::ReadPlan> trigger_read_plan_memo;
    // Memo for NetworkModel::kept_read_plan() (issue #1623), by the expression
    // ids asked for: the same walk, reset wherever trigger_read_plan_memo is,
    // and left empty by clone() as it is.
    std::map<std::pair<std::vector<int>, bool>, NetworkModel::ReadPlan> kept_read_plans;
    // NetworkModel::definitions_epoch() (issue #2349): moved wherever the memos
    // above are dropped, so a caller that keeps what the walks found (the SSA's
    // dependency graph, across runs) knows when to find it again.
    std::uint64_t definitions_epoch = 0;

    // NetworkModel::parameter_writes().
    std::uint64_t parameter_writes = 0;
    // What read_plans() found each expression reads directly, by expression id
    // (issue #2349): one parse per body for the rate, group and trigger walks
    // together, where each walk parsed it again. Addresses into this instance,
    // so clone() leaves it empty. A replaced body compiles to a new id (compile()
    // only appends), so no entry goes stale; it is dropped where
    // definitions_epoch moves all the same, in case an id is ever reused.
    std::unordered_map<int, std::vector<const double *>> direct_reads_memo;
    // reaction_rate_reads() and function_group_reads(), found once for these
    // definitions (issue #2349). Indices only, so clone() shares the slot: a
    // run_batch row's clone and fresh engine read what the first row found,
    // where each row walked every function again. A change to the definitions
    // gives this instance a new slot and leaves its clones theirs.
    struct SsaReadsSlot {
        std::once_flag rates_once;
        std::once_flag groups_once;
        std::once_flag time_once;
        std::vector<NetworkModel::RateReads> rates;
        std::vector<NetworkModel::GroupReads> groups;
        NetworkModel::TimeReads time;            // rates_reading_time() (issue #2371)
        std::atomic<bool> rates_declined{false}; // ssa_rates_declined() (issue #2371)
    };
    std::shared_ptr<SsaReadsSlot> ssa_reads = std::make_shared<SsaReadsSlot>();
    std::uint64_t read_walk_count = 0; // the walks this instance made into a slot

    // ── Rate-law state-switch residuals (issue #150) ─────────────────────
    // Memo for NetworkModel::state_switch(), keyed by the condition's SOURCE
    // text. `first` is the resolved switch (residual_expr_idx -1 when the
    // condition is not one), `second` the reason there is none. Holds an
    // evaluator expression id, so clone() leaves it empty and re-derives from
    // the same text — the identical contract to event_trigger_residual_idx.
    std::unordered_map<std::string, std::pair<NetworkModel::StateSwitch, std::string>>
        state_switch_cache;

    // Memo for NetworkModel::evaluate_over_times(), keyed by the expression's
    // source text. Holds an evaluator expression id, so clone() leaves it empty,
    // as it does state_switch_cache.
    std::unordered_map<std::string, int> clock_expression_cache;
    // Memo for NetworkModel::compiled_expression(), keyed by source text
    // (issue #1147). Holds evaluator expression ids, so clone() leaves it empty.
    std::unordered_map<std::string, int> compiled_expression_cache;
    // The variable `bngsim_scan_shift_` those expressions may read, defined in
    // the evaluator at the first call. A clone's evaluator is its own, so the
    // flag is not copied.
    double scan_shift = 0.0;
    bool scan_shift_defined = false;

    // Discontinuity triggers (GH #72)
    // ExprTk expression-table indices for time-dependent inequality
    // conditions found in piecewise expressions that feed the ODE RHS
    // (e.g. a chemo-dosing assignment rule that is nonzero only during
    // narrow `[t0, t0+w]` windows). They carry NO state assignment — their
    // sole purpose is to be registered as CVODE root functions so the
    // adaptive integrator stops exactly at each `time` threshold crossing
    // and cannot step over a narrow pulse. Empty for the overwhelming
    // majority of models (no time-dependent piecewise), in which case the
    // integrator behaves byte-identically to pre-#72.
    std::vector<int> discontinuity_trigger_expr_idx;

    // The quotients an ODE run watches for a step across a pole (issue #1339),
    // set after build() by set_pole_guards() (Python-driven). Plain programs
    // over state, observables and parameters by index, with no evaluator ids,
    // so clone() copies them as they are.
    std::vector<PoleGuard> pole_guards;
    std::uint64_t pole_guards_version = 0;

    // User-visible diagnostics produced while loading a model.
    std::vector<std::string> load_warnings;

    // Issue #2051: a held copy's branch slots, as 0-based indices into
    // `parameters` (held_copy() appends them), and the expression ids of the
    // probes set_probes() compiled. clone() carries both, the probes compiled
    // again into the clone's evaluator from the preprocessed-string cache.
    std::vector<int> branch_params;
    std::vector<int> probe_ids;

    // Functional analytical Jacobian (GH #76). Per-instance because its
    // ExprTk derivative-expression ids are local to `evaluator`. Populated
    // after build() by set_functional_jacobian() (Python-driven). Empty
    // (populated=false) ⇒ the model uses the FD Jacobian for its Functional
    // reactions, exactly as pre-#76.
    FunctionalJacobianData functional_jac;

    // The texts its terms compiled, the species terms' in their order and then
    // the observable terms', shared by every clone. A clone compiles them when
    // its Jacobian is first filled here (issue #2489): a run on generated C
    // fills it there and reads none of them, and on a published model they were
    // 26 MB of text and 1.2 s of every clone (BIOMD0000000628).
    std::shared_ptr<const std::vector<std::string>> functional_jac_texts;
    bool functional_jac_compiled = true;
    void compile_functional_jac();
    template <class Each> void each_functional_jac_id(Each &&each) {
        for (auto &term : functional_jac.species_terms)
            each(term.deriv_eval_id);
        for (auto &term : functional_jac.observable_terms)
            for (int &id : term.dfunc_dobs_eval_ids)
                each(id);
    }

    // Why the last set_functional_jacobian call declined (issue #534): the
    // kind of refusal and, for the self-check's verdicts, the probe, the entry
    // and both values. Reset on entry to every attach, so kind is None after a
    // success. Plain data: clone() copies it right after functional_jac.
    FunctionalJacobianDecline functional_jac_decline;

    // The right-hand side and functions on dual numbers (issue #1330;
    // model_dual.cpp). Built on first use and again when the expressions it
    // compiled change; it holds addresses into this instance (its parameters,
    // its tables), so clone() leaves it empty and the clone builds its own.
    std::shared_ptr<NetworkModel::DualShadow> dual_shadow;

    Impl()
        : shared(std::make_shared<SharedModelData>()),
          evaluator(std::make_unique<ExprTkEvaluator>()) {}
};

// ─── rateOf accessor registration (GH #106) ──────────────────────────────────
//
// Register the per-species `rate_of__<species>` ExprTk variables, each bound to
// &current_derivs[i], so a compiled expression that references rateOf(species)
// reads the live dx/dt the probe publishes into current_derivs. The naming
// convention (prefix `rate_of__` + the species name, which is already the
// loader's _safe_name form) lives here so ModelBuilder::build() and
// NetworkModel::clone() stay in lock-step with the loader's token emission.
//
// Preconditions: current_derivs is already sized to species.size() and will not
// be resized afterwards (the bound addresses must stay stable), and this runs
// BEFORE any expression containing a rate_of__ token is compiled.
inline void register_rateof_accessors(ExprTkEvaluator &eval, std::vector<Species> &species,
                                      std::vector<double> &current_derivs) {
    for (std::size_t i = 0; i < species.size(); ++i) {
        eval.define_variable("rate_of__" + species[i].name, &current_derivs[i]);
    }
}

} // namespace bngsim
