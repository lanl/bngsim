// bngsim/include/bngsim/types.hpp — Core data structures for BNG network models
//
// All state is instance-based. No globals. No static mutable state.

#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bngsim {

struct LoadedLibrary; // bngsim/dynamic_library.hpp

// A hard failure of the integrator (issue #1702): CVODE gave up with a flag, or
// a step collapsed so the run made no progress. The message is what it always
// was; `flag_name` is SUNDIALS' name for the flag ("CV_TOO_MUCH_ACC"), or
// "stalled" for a collapsed step. The pybind11 layer raises it as
// bngsim.SimulationError with the code the flag names, so a program need not
// read the message for it.
class SolverFailure : public std::runtime_error {
  public:
    SolverFailure(const std::string &what, std::string flag_name)
        : std::runtime_error(what), flag_name_(std::move(flag_name)) {}
    const std::string &flag_name() const noexcept { return flag_name_; }

  private:
    std::string flag_name_;
};

// A held run refused for a switch whose crossings never end (contract D6, issue #2057): which, by
// its branch slot, when, and how many of them the run took.
class Chattering : public SolverFailure {
  public:
    Chattering(const std::string &what, int slot, double t, long count)
        : SolverFailure(what, "chattering"), slot_(slot), t_(t), count_(count) {}
    int slot() const noexcept { return slot_; }
    double t() const noexcept { return t_; }
    long count() const noexcept { return count_; }

  private:
    int slot_;
    double t_;
    long count_;
};

// A run refused because its state has come to rest on a switch's surface (issue #1548).
class StateAtRest : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

// A forward-sensitivity run the solver declines partway, by declaration: it
// reached a construct whose derivative it cannot produce, and refuses rather
// than return columns it knows are wrong (issue #1279). The pybind11 layer
// maps it to bngsim.SensitivityRefusedDuringRunError: a
// SensitivityUnsupportedError, the type the Python checks raise before a run,
// and the SimulationError a std::runtime_error became, which an existing
// `except SimulationError` caught. Thrown for a refusal whose condition no
// choice of requested parameters changes (the run has sensitivities, and the
// trajectory). One whose condition turns on a requested column (a crossing or a
// fire it moves, two times it parts) is SensitivityRefusedForParameters below:
// compute_all_sensitivities retries a failed chunk one column at a time (GH
// #243) and re-raises this type without trying. The exception is #1279's
// refusal of a held equality, typed first: where a restart lands on the stop it
// turns on whether a requested column moves the restart.
class SensitivityUnsupported : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

// A forward-sensitivity refusal partway through a run, by declaration, whose
// condition can turn on the columns requested: a crossing or a fire a column
// moves, two times a column parts, an edge a column moves the run onto. A
// smaller set of columns may run, so compute_all_sensitivities retries a chunk
// that throws it one column at a time (GH #243) and names the columns that run
// alone, where it re-raises the SensitivityUnsupported it derives from at once.
// The pybind11 layer maps it to bngsim.SensitivityRefusedForParametersError, a
// SensitivityRefusedDuringRunError, so a caller tells it from a solver failure
// by its type (issue #1435). A guard against a state the solver should not
// reach (a message that asks for the model to be reported) is not a refusal
// and stays a std::runtime_error.
class SensitivityRefusedForParameters : public SensitivityUnsupported {
  public:
    using SensitivityUnsupported::SensitivityUnsupported;
};

// ─── Rate law types ─────────────────────────────────────────────────────────
//
// Three native rate law types. Legacy BioNetGen Sat/Hill tokens are not
// first-class native types here; the .net loader rewrites supported cases into
// synthetic Functional rate laws and emits migration guidance.
enum class RateLawType {
    Elementary,      // k * R1 * R2 * ...  (mass action)
    Functional,      // expr(observables, params, t) [* R1 * R2 * ...]
    MichaelisMenten, // kcat * E * sFree/(Km + sFree)  — tQSSA formula
};

// ─── Species ─────────────────────────────────────────────────────────────────
struct Species {
    int index;            // 1-based index from .net file
    std::string name;     // e.g. "A(b!1).B(a!1)"
    double concentration; // current concentration/count
    double initial_conc;  // initial concentration (for reset)
    bool fixed;           // boundary condition ($-prefixed species)

    // Issue #2120: an assignment (set_concentration, Model.set_state) gave this
    // species a value its declared initial condition did not give it at the
    // time, so that condition no longer describes it, whatever later moves
    // `initial_conc` onto the same number (a set_param of the parameter it
    // names). The #113 seeding and the #79 re-dose read it beside the value
    // test `concentration != initial_conc`, which alone took a coincidence for
    // the condition. Cleared by reset() and save_concentrations(), and by an
    // assignment that changes the species to the value the condition gives
    // (the ambiguous case #113 keeps the row for); an assignment that leaves
    // the species as it is leaves the mark; copied by clone().
    bool ic_superseded = false;

    // Storage→amount conversion factor used by the SSA fire step. The SBML
    // loader stores species values as `amount/V_c` regardless of hOSU, so
    // each ±1 amount fire is `±1/V_c` in storage units. Set to the species's
    // compartment volume by the SBML loader; default 1.0 leaves `.net` and
    // V=1 SBML behavior identical (fires of ±1).
    double volume_factor = 1.0;

    // Amount-valued symbol semantics (GH #75). When true, this species's
    // symbol denotes an *amount* rather than the stored concentration in
    // every rate-law / mass-action context. The engine multiplies the stored
    // value by `volume_factor` (= amount) wherever the species participates
    // in a reaction's species factor. This is the single core capability that
    // replaces the SBML loader's three independent hOSU amount-restoration
    // rewrites (the `hosu_numerator` product, the `_wrap_hosu_amounts` AST
    // rewrite, and the observable-weight reweighting): the loader now SELECTS
    // this flag per species (hasOnlySubstanceUnits=true in a V≠1 compartment)
    // instead of pre-baking `*V_c` into emitted math three different ways.
    //
    // Invariance: default false ⇒ the species factor reads the stored value
    // unchanged, so `.net` models, V=1 SBML, and every hOSU=false species are
    // byte-identical. amount = stored when volume_factor = 1.0, so V=1 hOSU
    // species are byte-identical too. Only hOSU=true species in V≠1
    // compartments move — exactly the set the loader's rewrites targeted.
    bool amount_valued = false;

    // GH #144 (case 4) — live compartment-volume index for the CROSS-COMPARTMENT
    // ODE per-species accumulation divide. A cross-compartment reaction is
    // emitted with per_species_volume_scaling=true, and compute_derivs divides
    // each species's storage derivative by its compartment volume. For an
    // hOSU=false species in a VARIABLE-volume compartment storage tracks the live
    // concentration `amount/V_live`, so the reaction term must be `/V_live`, not
    // the static `/volume_factor` (= V_static) — otherwise the post-resize
    // derivative is off by V_live/V_static (the loader's long-standing
    // "may be off by the volume ratio" warning). When >=0, this is the 0-based
    // index of the promoted compartment species whose stored value IS V_live(t);
    // compute_derivs reads conc[ode_live_volume_idx0] as the divisor for this
    // species in the per_species_volume_scaling branch. hOSU=true species keep
    // `/volume_factor` (their storage is amount/V_static — correct). Consulted
    // ONLY in that branch, so single-compartment reactions (which divide the rate
    // function by the live symbol instead) and every `.net`/static-V species are
    // unaffected. Default -1 ⇒ use volume_factor (byte-identical to pre-#144).
    int ode_live_volume_idx0 = -1;

    // Issue #741 — under SSA an hOSU=false species in a rate-rule or
    // event-resized compartment is stored as amount/V_static (the count is
    // conserved across a resize). An event assigning it a concentration c
    // therefore stores c·V_live/V_static, V_live read just before the event's
    // assignments apply. When >= 0, the 0-based index of the promoted
    // compartment species holding V_live; volume_factor is V_static. Read only
    // by the SSA/PSA event path.
    int ssa_live_volume_idx0 = -1;
    // The same for a species in a compartment an assignment rule sizes (issues
    // #1464, #1659), which has no state slot: when >= 0, the 0-based index of
    // the parameter the rule's function writes the size into.
    int ssa_live_volume_param_idx0 = -1;

    // GH #231 (rateOf sub-cluster 3) — when true, the SBML ``rateOf`` csymbol for
    // this species reports d(amount)/dt, NOT the stored d(conc)/dt the rateOf
    // buffer holds by default. A hasOnlySubstanceUnits=true species's symbol
    // denotes its amount, so its ``rateOf`` is the amount-rate; bngsim stores
    // concentration (amount/V_c), so d(amount)/dt = V·d(conc)/dt + conc·V̇. The
    // SBML loader sets this only for a hOSU=true species in a CONSTANT-volume
    // compartment, where V̇=0 and the amount-rate is exactly volume_factor·
    // current_derivs; refresh_rateof_derivs (and the codegen rateOf map) scale the
    // published rateOf buffer by volume_factor for these species so every
    // rate_of__<species> accessor reads the amount-rate uniformly. This holds for
    // a VARIABLE-volume compartment too (rate-rule / event-resized): the integrator
    // stores amount/V_static and rescales to live volume separately, so
    // rateof_scratch is already d(amount)/dt / V_static and ×volume_factor recovers
    // the amount-rate with no conc·V̇ correction (suite 01455/01457 constant-V,
    // 01463 rate-rule varvol). An assignment-rule compartment is the same (#736):
    // its species are stored as amount/V_static too, and volume_factor is that
    // V_static. Default false ⇒ byte-identical for .net, V=1, and every hOSU=false
    // species (volume_factor=1 also a no-op).
    bool report_rateof_amount = false;

    // Reported in the trajectory output? (GH #71) When false this species is a
    // genuine integrator state variable — it has an ODE slot, observable, and
    // participates in the RHS/Jacobian exactly like any other species — but is
    // *projected out* of the user-facing trajectory columns (Result.species /
    // species_names, .cdat). The SBML loader sets this false for an SBML
    // *parameter* or *compartment* that is mutated only by an event assignment:
    // such a symbol must be promoted to a species to carry per-trajectory state
    // the engine can write, but it is not a floating species and RoadRunner does
    // not emit it as a trajectory column. Default true keeps `.net`, every
    // ordinary SBML species, and rate-rule-promoted parameters byte-identical
    // (rate-rule targets ARE reported — RoadRunner reports them too).
    bool reported = true;

    // Issue #718 — the slot holds a continuous quantity, not a molecule count:
    // an SBML parameter, compartment or stoichiometry symbol promoted to a
    // state slot (because an event or a rate rule writes it), or the target of
    // an assignment or rate rule. The SSA rounds every other slot to a whole
    // number of molecules at the start of a run, as run_network does, and must
    // not round these: a rate constant of 0.4 ran as 0. Set by the SBML loader
    // (ModelBuilder::set_species_continuous); false for every `.net` species.
    bool continuous = false;

    // Declared with a negative initial value (issue #706): a quantity that is
    // negative by design, which the GH #135 non-finite-RHS retry must not clamp
    // to 0. Set wherever the DECLARED initial value is set (the builder, and the
    // parameter / compartment-size re-resolves of it), never by
    // save_concentrations(): a saved baseline can hold a depleted concentration
    // a hair below 0, which is exactly what that retry exists to rescue, and
    // reading initial_conc < 0 would take the rescue away from it.
    bool declared_negative = false;

    // Issue #170 — 0-based index of the compartment-size PARAMETER that
    // `volume_factor` IS. The two are the same number at load; recording which
    // parameter it came from is what lets `set_param` re-derive the storage
    // convention instead of leaving it at the build-time volume. Consulted only
    // by `refresh_compartment_volume_state`, so a `.net` model / a species in a
    // promoted (rate-rule or event-resized) compartment keeps -1 and nothing
    // about it moves. Species are per-instance state (unlike reactions, which
    // clones share), which is why the volume can live here at all.
    int volume_param_idx0 = -1;

    // Issue #170 — the species's declared initial AMOUNT, when that is how the
    // SBML declared it (`initialAmount`, or an amount-unit initialAssignment).
    // Storage is `amount/V_c`, so the *stored* initial condition is a function of
    // the compartment size and has to be re-resolved when the size moves — the
    // same "two fields, two rules" problem issue #79 solved for a parameter-named
    // IC, with the amount as the invariant instead of the parameter value. NaN
    // (the default) means the IC was declared as a concentration and is
    // volume-independent, which is every `.net` species and most SBML ones.
    double initial_amount = std::numeric_limits<double>::quiet_NaN();
};

// ─── Parameter ───────────────────────────────────────────────────────────────
struct Parameter {
    int index;              // 1-based index
    std::string name;       // e.g. "kf", "kon"
    double value;           // current numeric value
    std::string expression; // original expression string (empty if constant)
    bool is_expression;     // true if value was defined by expression
    int evaluator_id = -1;  // compiled expression ID (for re-evaluation after set_param)

    // Issue #164 — this parameter IS an SBML compartment size, so its value is
    // folded into load-time constants a write cannot reach: `Species::
    // volume_factor`, an amount-declared `Species::initial_conc` (= amount/V),
    // the Elementary scalar rate (Π V^n / V_storage), `Reaction::
    // ssa_volume_factor`, and the emitted C `inv_vf` table. `set_param` refuses
    // a value-CHANGING write rather than move the kinetic-law `p[]` reference
    // and leave the storage divide at its build-time value — which is not a
    // missing update but an internally inconsistent model (on issue #164's own
    // two-compartment model a write to a compartment the trajectory is exactly
    // invariant to moved A(5) by 20x). Reload at the new size instead
    // (`Model.from_sbml*(..., compartment_sizes={...})`). Issue #170 made the
    // volume live and retired the blanket refusal; the flag stays because a
    // compartment size is still not *differentiable* (issue #170 stage 3), so
    // `compute_all_sensitivities` drops these columns rather than report a
    // partial one, and because callers introspect it.
    bool is_compartment_size = false;

    // Issue #170 — this compartment size is one of the residue the loader could
    // NOT make live, so a value-changing write is still refused. Two cases, both
    // decided at load and both named in the message: an ASSIGNMENT-RULE
    // compartment (the rule recomputes its size every step, so a write does not
    // survive the next evaluation), and a compartment whose storage divide the
    // mass-action classifier cannot attribute to one parameter — a reaction whose
    // species span two compartments that merely happen to share a load-time size
    // is admitted as a single scalar rate, which stops being valid the moment the
    // two sizes differ. Default false ⇒ writable, which is every `.net` parameter
    // and the great majority of SBML compartments.
    bool volume_write_refused = false;

    // A parameter slot bngsim SYNTHESIZED, which is not a knob of the model.
    // `set_param` refuses a value-changing write to one and
    // `primary_param_names` leaves it out of the knobs an optimizer is handed.
    // Distinct from `is_expression`: a derived parameter is recomputed from
    // primaries, these are not primaries in the first place. Two kinds:
    //
    //   * Issue #170 — `_V0_<comp>`: the compartment size as it was at load,
    //     which the reaction's rate parameter divides the live size by so the
    //     ratio is exactly 1.0 there. Writing it would rescale every rate in
    //     that compartment while the volume itself stayed put, and would leave
    //     the next `set_param` on the compartment computing its ratio against
    //     the wrong baseline.
    //   * Issue #227 — a function's backing slot: storage for the value
    //     `evaluate_functions()` writes there before every RHS evaluation, so a
    //     write to it survives until the next one and its sensitivity column is
    //     identically zero forever. `ModelBuilder::build()` sets this itself for
    //     every function that does not already name a declared parameter.
    bool is_internal = false;
};

// Issue #164 — thrown by `NetworkModel::set_param` for a value-changing write to
// a compartment-size parameter. A distinct type so the Python binding can
// surface the explanation instead of folding it into its generic "parameter not
// found" translation.
class CompartmentSizeWriteError : public std::runtime_error {
  public:
    explicit CompartmentSizeWriteError(const std::string &what) : std::runtime_error(what) {}
};

// Thrown by `NetworkModel::set_concentration` for a value-changing write to a
// species an assignment rule defines: the fixed species named for the rule's
// function, which every run copies the function's value into
// (build_assignment_rule_copyback). The write was accepted and read back, and
// the run then put the rule's value over it. A distinct type so the Python
// binding does not fold it into "Species not found".
class RuleDefinedSpeciesWriteError : public std::runtime_error {
  public:
    explicit RuleDefinedSpeciesWriteError(const std::string &what) : std::runtime_error(what) {}
};

// ─── Observable Group ────────────────────────────────────────────────────────
//
// Groups define observables as weighted sums of species:
//   observable = Σ factor_i * species[index_i]
//
// In .net files: "1 Obs_name  1,2*3,5" means species 1 (factor 1.0),
// species 3 (factor 2.0), species 5 (factor 1.0).
struct GroupEntry {
    int species_index; // 1-based species index
    double factor;     // multiplicity factor (default 1.0)
};

struct Observable {
    int index;        // 1-based index
    std::string name; // e.g. "Atot", "R_bound"
    std::vector<GroupEntry> entries;
    double total; // cached sum (updated before rate evaluation)
};

// ─── Reaction ────────────────────────────────────────────────────────────────
struct Reaction {
    int index;                         // 1-based index
    std::vector<int> reactant_indices; // 1-based species indices
    std::vector<int> product_indices;  // 1-based species indices
    // The two lists above folded to (0-based species, multiplicity), in order of
    // first appearance, and then by net change, by ModelBuilder::build: the
    // species a firing takes from, with how many it takes more than it gives
    // back (`net_loss`), and the species it adds to, with how many more it
    // gives than it took (`net_gain`). They are what the ODE right-hand side
    // takes the rate off and puts it on, one update per species.
    //
    // Folded (issue #801): a coefficient is one index entry per unit, so an SBML
    // stoichiometry of 1e6 is a million entries, and was a million updates.
    //
    // By net change: a species on both sides of a reaction in equal numbers (a
    // catalyst written as `E + S -> E + P`) is in `net_loss` with a multiplicity
    // of zero. Applied one side after the other, its derivative held
    // `(x - rate) + rate`, which is the rounding of `rate` and not nothing: 0
    // for a synthesis of 0.01 beside a rate of 1e15. `0 * rate` is nothing
    // exactly for a rate that is finite, and NaN for one that is not, so a rate
    // law outside its domain still reaches the derivative of every free species
    // its reaction names and fails the run, as it did. A species on one side
    // alone is in its side's list with the multiplicity it has there, as before.
    std::vector<std::pair<int, double>> net_loss;
    std::vector<std::pair<int, double>> net_gain;
    RateLawType rate_law_type;
    std::string comment; // trailing #comment from .net

    // For ELEMENTARY: rate_law_params[0] is the rate constant parameter index
    // For FUNCTIONAL: function_name is the function reference
    // For MICHAELIS_MENTEN: rate_law_params = [kcat_index, Km_index]
    std::vector<int> rate_law_param_indices; // parameter indices
    std::string function_name;               // for Functional rate laws

    // Precomputed stoichiometry coefficient (for rate expressions with "2*kp" etc.)
    double stat_factor = 1.0;

    // BNGL convention: a Functional rate `f` on `A + B → C` has total
    // propensity `f * count(A) * count(B)` — the species factor multiplies in
    // automatically. This is what the .net loader emits and what
    // `compute_rxn_rate` does when this flag is true (the default).
    //
    // The SBML loader's unified emission registers a function whose
    // expression already includes the species factor (BNG's writeSBML emits
    // kinetic laws like `_rateLaw * S` explicitly), so multiplying by
    // species_factor again would double-count. SBML-side reactions set this
    // flag to false; the engine then treats `f` as the full propensity.
    bool apply_species_factor = true;

    // SSA-only multiplier converting an ODE-units rate (storage/time) to an
    // amount/time propensity. SBML's kinetic law value is in extent/time
    // (amount/time) per L3 spec, but our ODE rate evaluation gives storage
    // units/time = amount/(V_c·time). The SBML loader sets this to V_c (the
    // reaction's compartment volume) so SSA propensity = ODE_rate · V_c.
    // Default 1.0 leaves `.net` and V=1 SBML behavior unchanged.
    double ssa_volume_factor = 1.0;

    // Issue #170 — 0-based index of the compartment-size parameter that
    // `ssa_volume_factor` IS (they hold the same number at load). Reactions are
    // SHARED across model clones, so this factor cannot be rescaled in place on a
    // write the way per-instance species state can; reading the parameter at
    // propensity time makes it live with no per-instance storage at all. -1 (the
    // default) ⇒ use the static `ssa_volume_factor`, which is `.net`, V=1 SBML,
    // and every cross-compartment emission (whose factor is 1.0 by construction —
    // the per-species divide carries the volume there instead).
    int ssa_volume_param_idx0 = -1;

    // Cross-compartment ODE accumulator: when true, compute_derivs divides
    // the rate by `species[si].volume_factor` per affected species instead
    // of accumulating the same rate everywhere. SBML-loader path for
    // unified Functional emission of reactions whose involved species span
    // multiple V_c values (mixed-V_s); the per-species `/V_c(s)` cannot be
    // folded into a single scalar `stat_factor`. SSA fire-step is unaffected
    // (it already divides storage delta by per-species volume_factor).
    // Default false leaves `.net` and uniform-V_s SBML behavior unchanged.
    bool per_species_volume_scaling = false;

    // GH #81 — synthetic reaction emitted from an SBML *rate rule*
    // (`dX/dt = f`). The SBML loader compiles a rate rule into a Functional
    // reaction `[] → [X]` whose rate is the rule RHS; under ODE this adds
    // `+f` to derivs[X] (the correct continuous derivative). Under exact SSA,
    // treating it as a stochastic birth/death *channel* is wrong: the target
    // X is a deterministic continuous quantity (it may even be a real-valued
    // concentration), and modeling it as integer ±1 fires injects Poisson
    // noise, rounds X to integers, and — when |f| is large — floods the
    // propensity sum so the sampler crawls. When true, the SSA/PSA loop
    // EXCLUDES this reaction from stochastic selection and instead advances
    // its target species deterministically (forward Euler) at each sub-step,
    // exactly as the CVODE path integrates `+f`. The propensities that read X
    // then follow its continuous trajectory (the loop sub-steps and refreshes
    // them). Default false leaves `.net` and every non-rate-rule reaction
    // byte-identical; the ODE path ignores this field entirely.
    bool is_rate_rule_ode = false;

    // GH #81 — live compartment-volume correction for SSA propensities in a
    // VARIABLE-volume compartment (event resize, Tier 1; rate-rule V(t),
    // Tier 2). The SSA state stores every species as `amount/V_static`
    // (V_static = load-time V_c = `ssa_volume_factor`), and the molecule
    // count `conc·V_static` is the engine-wide invariant — so the stored slot
    // is count-preserving when V moves, but each hOSU=false CONCENTRATION
    // factor in the law is then stale by `V_static/V_live`. For a mass-action
    // (monomial) law with `n_h` such factors the EXACT propensity correction
    // is `propensity *= (V_static/V_live)^(n_h-1)`: unimolecular (n_h=1) is a
    // no-op, bimolecular scales 1/V, zeroth-order synthesis scales V. The live
    // volume is read from `conc[ssa_live_volume_idx0]` — the promoted
    // compartment species the rate rule integrates / the event writes (it has
    // volume_factor=1.0, so its stored value IS V_live(t)) — and V_static is
    // `ssa_volume_factor`. `ssa_live_volume_exp` is `n_h - 1`.
    //
    // A scalar correction is exact ONLY for monomial laws (the rate function
    // is shared with ODE; the only SSA-specific lever is this multiplier), so
    // the loader sets these fields only on mass-action varvol reactions and
    // refuses non-mass-action varvol reactions under SSA. Default idx0=-1
    // leaves `.net`, static-V, and V=1 SBML byte-identical; the ODE path
    // ignores both fields. Skipped when V_live<=0 or exp==0.
    int ssa_live_volume_idx0 = -1;
    double ssa_live_volume_exp = 0.0; // n_h - 1

    // GH #144 (case 4) — CROSS-COMPARTMENT SSA live-volume correction. A reaction
    // spanning ≥2 compartments, with ≥1 variable-volume, has a SEPARATE
    // V_static/V_live ratio per varvol compartment — a product the single scalar
    // above cannot express (and in the cross-compartment emission ssa_volume_factor
    // is 1.0, so it cannot even serve as the numerator). Each term is
    // (live_idx0 = promoted compartment species whose stored value is V_live(t);
    // v_static = that compartment's load-time volume V_c; exp = m_c, the count of
    // hOSU=false reactant law-factors in compartment c). compute_rxn_rate multiplies
    // the SSA propensity by ∏_terms pow(v_static / conc[live_idx0], exp). Unlike the
    // single-compartment scalar (exp = n_f − 1, because its emission divides the
    // function by the live symbol and uses ssa_volume_factor = V_static), the
    // cross-compartment emission uses the bare law with ssa_volume_factor = 1.0, so
    // exp = m_c with no −1. Default empty ⇒ no-op (the scalar path and every
    // single-compartment / .net / static-V reaction are byte-identical); the ODE
    // path ignores this. Applied AFTER the scalar correction; a reaction uses one
    // mechanism or the other, never both.
    struct LiveVolumeTerm {
        int live_idx0;   // promoted compartment species index (stored value = V_live)
        double v_static; // V_c at load time (the propensity-correction numerator)
        double exp;      // m_c: hOSU=false reactant law-factor count in compartment c
    };
    std::vector<LiveVolumeTerm> ssa_live_volume_terms;

    // SSA-only: the falling factorial for a species that appears m >= 2 times
    // as a factor of a kinetic law evaluated as written (a Functional SBML
    // reaction the loader could not read as mass action: a boundary reactant,
    // reactants in compartments of different sizes, an assignment-rule
    // compartment, a law divided by a volume). The law holds n^m for such a
    // species; the SSA propensity multiplies by ∏_{j<m} (n − j)/n, so it holds
    // n(n−1)…(n−m+1), as the Elementary path's species factor does, and as a
    // `.net` reaction with the same reactants does. Pairs of (0-based species
    // index, m). Empty for every other reaction; the ODE path ignores it.
    std::vector<std::pair<int, int>> ssa_falling_factorial;

    // GH #81 (Tier 2) — an ODE-only reaction: excluded from SSA entirely
    // (neither fired as a channel nor integrated). The SBML loader emits the
    // #86 concentration-dilution term `-[S]·V̇/V` for an hOSU=false species in a
    // rate-rule (continuously variable-volume) compartment as a Functional
    // reaction `[] → [S]`. Under ODE that term makes the stored concentration
    // track amount/V_live (correct). Under SSA the stored value is amount/V_static
    // and the molecule COUNT (conc·V_static) must be conserved when V moves —
    // dilution does not destroy molecules, it only lowers their concentration —
    // so the dilution must NOT run (firing it as a negative-rate channel would
    // consume molecules; integrating it would shrink the count). The volume's
    // effect on reaction RATES is captured instead by the ssa_live_volume_*
    // propensity correction. Default false leaves `.net` and every ordinary
    // reaction byte-identical; the ODE path ignores this field.
    bool ode_only = false;

    // ── Pre-computed for SSA propensity evaluation ───────────────────────
    // Reactant multiplicities: (0-based species index, count) pairs.
    // Pre-computed at load time to avoid heap allocation in hot loop.
    // For A + A → B, this would be {(idx_A, 2)}.
    // For A + B → C, this would be {(idx_A, 1), (idx_B, 1)}.
    std::vector<std::pair<int, int>> reactant_multiplicities;

    // 0-based index of the rate constant parameter (first entry of
    // rate_law_param_indices, converted to 0-based). -1 if invalid.
    int rate_param_idx0 = -1;

    // For MichaelisMenten: 0-based indices + reactant species
    int mm_kcat_idx0 = -1;
    int mm_km_idx0 = -1;
    int mm_enzyme_idx0 = -1;
    int mm_substrate_idx0 = -1;
};

// ─── Function ────────────────────────────────────────────────────────────────
//
// Functions in .net files define expressions that compute variable rate parameters.
// Example: "1 _rateLaw1() k3/(K4+G)"
// The function depends on parameters and observables.
struct Function {
    int index;              // 1-based index
    std::string name;       // e.g. "_rateLaw1", "michment"
    std::string expression; // e.g. "k3/(K4+G)"
    int evaluator_id = -1;  // index into expression evaluator array

    // GH #333: the expression the *value* is computed from, when it must differ
    // from the declared one. Empty means "same as expression", which is every
    // model that does not multiply a power by a logarithm of its own base.
    //
    // The two are separate rather than one rewritten string because the declared
    // form is what gets *differentiated*, and the guarded form is not
    // differentiable in the sense bngsim needs: writing the limit as a run-time
    // branch puts a state-dependent condition (`S == 0`) in the rate law, which
    // the forward-sensitivity path correctly reads as a moving state switch and
    // refuses (the #52 / #150 machinery). Overwriting `expression` therefore
    // traded a NaN at one point for a declined analytic sensitivity RHS over the
    // whole run. Keeping the declared law smooth lets the derivative emitters go
    // on differentiating it and apply their own guard (#310, #317) to the result,
    // while only the value consumers -- the ExprTk evaluator and the codegen C
    // emitter -- read the branch.
    std::string eval_expression;

    // Issue #1186: read only by event assignments, so the right-hand side
    // (interpreted and compiled), the event roots and the analytic Jacobian's
    // refresh leave it alone, and it is evaluated where an event executes, as
    // everywhere else that evaluates the functions. A size jump's sides through
    // a diamond of rules are written as functions of their own (#1145), and
    // evaluated at every step they cost more than the model. Nothing that is
    // not deferred may read one.
    bool deferred = false;
};

// ─── Stoichiometry entry (sparse) ────────────────────────────────────────────
struct StoichEntry {
    int species_index;  // 1-based
    int reaction_index; // 1-based
    double coefficient; // positive for products, negative for reactants
};

// ─── Jacobian sparsity pattern (CSC format for SUNDIALS/KLU) ─────────────────
//
// Computed at model load time from the stoichiometry matrix.
// J[i][j] ≠ 0 iff species j participates as a reactant in any reaction
// that affects species i (through stoichiometry).
// For functional rate laws, ALL species are conservatively marked as
// dependencies (since the rate expression can reference any observable).
//
// Stored in Compressed Sparse Column (CSC) format:
//   col_ptrs[j]   = index into row_indices where column j starts
//   col_ptrs[j+1] = index where column j ends
//   row_indices[k] = row index of the k-th nonzero
//
// Size: col_ptrs has n_species+1 entries, row_indices has nnz entries.
struct JacobianSparsity {
    int n;                            // matrix dimension (n_species)
    int nnz;                          // number of structural nonzeros
    std::vector<int64_t> col_ptrs;    // CSC column pointers (n+1)
    std::vector<int64_t> row_indices; // CSC row indices (nnz)
    double density;                   // nnz / (n*n), for diagnostics

    // ── Graph coloring (Curtis-Powell-Reid) for colored FD Jacobian ──────
    // Two columns share a color iff their sparsity patterns don't overlap
    // (no row index in common). This allows simultaneous perturbation of
    // all same-color columns in one RHS evaluation, reducing Jacobian cost
    // from O(N) to O(n_colors) ≈ 5–20 RHS evals for typical BNG networks.
    //
    // NOT populated by build() (GH #29): only the sparse-FD Jacobian callback
    // consumes the coloring, so it is materialized on first use by
    // NetworkModel::ensure_jacobian_coloring() — read these fields only through
    // that accessor, never off a bare jacobian_sparsity(). A fully dense pattern
    // colors to one column per color, i.e. colored FD degenerates to plain FD;
    // that is correct (just not a speedup), so there is no density ceiling.
    int n_colors = 0;                           // chromatic number (0 = not computed)
    std::vector<int> colors;                    // color assignment per column (size n)
    std::vector<std::vector<int>> color_groups; // columns grouped by color (size n_colors)

    bool empty() const { return n == 0; }
    bool has_coloring() const { return n_colors > 0 && !colors.empty(); }
};

// ─── Analytical Jacobian (pre-computed structure) ────────────────────────────
//
// For Elementary mass-action reactions v_r = k_r * sf * ∏_j x_j^{m_j}, the
// partial derivative ∂v_r/∂x_j = k_r * sf * m_j * x_j^{m_j-1} * ∏_{i≠j} x_i^{m_i}
// can be computed analytically. The Jacobian entry is:
//   J[i][j] = Σ_r S[i][r] * ∂v_r/∂x_j
// where S[i][r] is the net stoichiometric coefficient.
//
// This structure pre-computes ALL lookups at model load time so that Jacobian
// evaluation is a single O(nnz) pass with zero hash-map lookups or searches.
// For egfr_net (356 sp, 3749 rxn): ~30K operations vs O(N)=356 RHS evals for FD.

struct AnalyticalJacobianData {

    /// One "other reactant" entry: species and its multiplicity.
    struct OtherReactant {
        int species_idx;  // 0-based
        int multiplicity; // m_i (how many times this species appears)
    };

    /// Per unique reactant species j in a reaction: where to accumulate J entries.
    struct PerReactant {
        int species_idx;  // j (0-based) — the differentiation variable
        int multiplicity; // m_j

        // For each affected species i: (CSC data index, stoich coefficient)
        // J[i][j] += stoich * ∂v_r/∂x_j at these CSC positions.
        std::vector<std::pair<int64_t, double>> affected;

        // Other reactant species (excluding j) for computing the product.
        // Empty for unimolecular reactions.
        std::vector<OtherReactant> others;
    };

    /// Pre-computed terms for one reaction.
    struct ReactionTerms {
        // Defaults make a value-initialized ReactionTerms an inert placeholder
        // (rate_param_idx0 < 0 ⇒ the Elementary scatter skips it). Functional /
        // MM reactions push such a placeholder to keep ajd.reactions aligned
        // one-per-reaction; their contribution comes from the functional path.
        int rate_param_idx0 = -1; // 0-based parameter index for rate constant
        double stat_factor = 1.0; // statistical factor (e.g., 0.5 for A+A→)
        // Amount-valued reactant product (GH #75): ∏_{reactants} V_c^{m_i} over
        // amount_valued reactants (1.0 for hOSU=false / V=1). The RHS species
        // factor reads each amount_valued reactant as `x·V_c`, which introduces
        // this constant multiplier on the rate v_r and hence the same constant
        // on every ∂v_r/∂x_j. Folding it here keeps the analytical Jacobian
        // consistent with `compute_species_factor_ode`. Default 1.0 leaves
        // `.net` and V=1 SBML Jacobians byte-identical.
        double amount_factor = 1.0;
        // Issue #170 — the same product, one factor per amount_valued reactant in
        // the SAME order, as (compartment-size parameter index, static V_c). A
        // parameter index ≥ 0 is read live from `params` at scatter time; -1 keeps
        // the static value (a promoted, i.e. non-parameter, compartment).
        // `analytical_jac` is shared build-time state, so a volume written after
        // the build cannot rescale `amount_factor` in place. Populated ONLY when
        // at least one factor is live, and multiplied in the recorded order so the
        // scatter reproduces `amount_factor`'s exact rounding; empty ⇒ the scatter
        // reads `amount_factor` and `.net` / V=1 / hOSU=false stay byte-identical.
        std::vector<std::pair<int, double>> amount_volume_terms;
        std::vector<PerReactant> reactants; // one per unique reactant species
    };

    std::vector<ReactionTerms>
        reactions; // one per reaction (Elementary terms; empty placeholder for Functional/MM)

    /// Michaelis–Menten (tQSSA) closed-form Jacobian term (GH #76 task 3). For
    /// `rate = kcat·stat·sFree·E/(Km+sFree)` with
    /// `sFree = ½·((S-Km-E) + √((S-Km-E)² + 4·Km·S))` (unclamped — GH #93), ∂rate/∂E and
    /// ∂rate/∂S are emitted in closed form (the chain rule through sFree done
    /// analytically), exactly matching compute_rxn_rate's MM formula, and
    /// scattered by net stoichiometry. This makes MM models analytically
    /// covered (they previously cleared `available` and ran on finite
    /// differences). Like the Elementary terms, the closed form is trusted (it is
    /// the exact derivative of the engine's own rate law — validated against both
    /// central FD and sympy in the test suite), so it carries no per-step
    /// self-check.
    struct MMTerm {
        int e_idx;           // 0-based enzyme species (first reactant)
        int s_idx;           // 0-based substrate species (second reactant)
        int kcat_param_idx0; // 0-based kcat parameter
        int km_param_idx0;   // 0-based Km parameter
        double stat_factor;
        // Affected rows i for the E and S columns: (CSC data index, net stoich
        // coeff). J[i][E] += coeff·∂rate/∂E and J[i][S] += coeff·∂rate/∂S over the
        // reaction's net-stoichiometric species.
        std::vector<std::pair<int64_t, double>> e_affected;
        std::vector<std::pair<int64_t, double>> s_affected;
    };
    std::vector<MMTerm> mm_reactions;

    // Structural availability of the *shared* (Elementary) analytical Jacobian:
    // true iff the sparsity is non-empty and no reaction is of a type the
    // engine cannot cover analytically. Functional reactions ARE coverable —
    // their derivative expressions are supplied per-instance after build via
    // NetworkModel::set_functional_jacobian (GH #76) — so they do NOT clear
    // this flag; instead they are counted in n_functional and the model-level
    // predicate NetworkModel::analytical_jacobian_complete() additionally
    // requires the per-instance functional terms to be populated.
    //
    // For all-Elementary models n_functional == 0 and the analytical Jacobian
    // is complete the moment build() finishes — byte-identical to pre-#76.
    bool available = false;
    int n_functional = 0; // # of Functional reactions needing per-instance derivative terms
};

// ─── Functional analytical Jacobian (per-instance, GH #76) ───────────────────
//
// Symbolically-derived ∂(rate_r)/∂x_j for Functional rate laws. The derivative
// expressions are produced by the Python sympy core (bngsim._jacobian),
// compiled into THIS model instance's ExprTk evaluator (so the ids are
// instance-local — a clone compiles them when it first reads them), and evaluated in the CVODE
// Jacobian callback after update_observables()/evaluate_functions() have synced
// observables/functions to the callback's state.
//
// The expressions are written in observable / parameter / time symbols — the
// symbols ExprTk keeps live during integration (species variables are stale) —
// so evaluating them yields the correct ∂func/∂x_j at the current state.
struct FunctionalJacobianData {
    // SBML / apply_species_factor==false path (per-species granularity): the
    // Python core has already chain-ruled ∂func/∂obs_k through each
    // observable's species group into one expression per dependent species.
    struct SpeciesTerm {
        int species_idx;   // j (0-based) — the differentiation variable / column
        int deriv_eval_id; // ExprTk id of the stat-free ∂func/∂x_j expression
        // One affected row i of this column j. coeff folds the reaction
        // stat_factor and the net stoichiometric coefficient (±1) but NOT the
        // volume divide (GH #171): the per-species accumulation divide is applied
        // at EVAL time so a variable-volume compartment uses the LIVE volume
        // conc[live_idx] rather than a baked-in static V. For a static-volume /
        // non-varvol row live_idx = -1 and the divide is by static_divisor
        // (= volume_factor for a per_species_volume_scaling row, else 1.0 — a
        // no-op that is byte-identical to the pre-#171 folded coeff). Scatter:
        //   J[i][j] += coeff * eval(deriv_eval_id) / divisor,
        //   divisor = (live_idx>=0 && conc[live_idx]>0) ? conc[live_idx]
        //                                               : static_divisor.
        struct Affected {
            int64_t csc;           // CSC data index of (row i, col j)
            double coeff;          // stat_factor · net_stoich (volume UNFOLDED)
            int live_idx;          // ode_live_volume_idx0 of row i, or -1
            double static_divisor; // volume_factor(i) [psvs] or 1.0
            // Issue #170 — compartment-size parameter index behind
            // `static_divisor`, or -1. When ≥ 0 the scatter reads it from `params`
            // so a written volume moves the psvs divide; the two hold the same
            // number at load, so this is a no-op until something is written.
            int static_divisor_param_idx0 = -1;
        };
        // Mirrors the Elementary PerReactant::affected layout so both callbacks
        // share the CSC→row scatter.
        std::vector<Affected> affected;
    };
    std::vector<SpeciesTerm> species_terms;

    // GH #171 — the new ∂/∂V_live column for a cross-compartment variable-volume
    // (per_species_volume_scaling) reaction. The per-species accumulation divide
    //   dSᵢ/dt = (stat·netstoichᵢ·func)/V_live
    // gains a Jacobian column at the promoted compartment species
    // V_live = conc[live_idx]:
    //   ∂(dSᵢ/dt)/∂V_live = −(stat·netstoichᵢ·func)/V_live² = −(varvol RHS of i)/V_live.
    // func is read at eval time from the reaction's bound rate parameter
    // (func_param_idx0), exactly as the per-observable path reads it, so the RHS
    // and the Jacobian share one identical func value. One term per
    // per_species_volume_scaling reaction that has ≥1 live-volume affected row.
    // A row whose live volume is ≤0 at eval used the static divisor in the RHS
    // (constant in V), so its ∂/∂V is 0 and it is simply skipped.
    struct VolumeColumnTerm {
        int func_param_idx0 = -1; // reaction's bound rate param → func value
        struct Entry {
            int64_t csc;  // CSC data index of (row i, col live_idx)
            double coeff; // stat_factor · net_stoich (volume UNFOLDED)
            int live_idx; // col = ode_live_volume_idx0 of row i (>=0)
        };
        std::vector<Entry> entries;
    };
    std::vector<VolumeColumnTerm> volume_terms;

    // .net / apply_species_factor==true path (per-observable granularity, GH #76
    // task 2). For a Functional rate `rate = func(observables) · ∏_reactants x`,
    // the column derivative is the product rule
    //   ∂rate/∂x_j = (∂func/∂x_j)·∏R + func·∂(∏R)/∂x_j,
    // with the chain rule ∂func/∂x_j = Σ_k (∂func/∂obs_k)·(∂obs_k/∂x_j). The
    // Python core emits ∂func/∂obs_k (observable symbols, live during
    // integration); the C++ scatter chain-rules through each observable's
    // species group and applies the mass-action product rule for the species
    // factor — reusing the Elementary ∂(∏R)/∂x_j machinery. `func` itself is read
    // from the reaction's bound rate parameter (evaluate_functions refreshes it),
    // so the RHS and the Jacobian share an identical func value.
    struct ObservableTerm {
        // ∂func/∂obs_k for each observable k the rate depends on (index = k).
        std::vector<int> dfunc_dobs_eval_ids; // ExprTk ids of ∂func/∂obs_k

        // One scatter column j: a species that is in some observable group of the
        // rate's observables (term A), and/or a reactant (term B, product rule).
        struct Column {
            int species_j; // j (0-based) — the differentiation variable / column
            // Term A: ∂func/∂x_j = Σ over (k, g_kj) of g_kj · eval(dfunc_dobs[k]),
            // where g_kj = ∂obs_k/∂x_j is the observable group factor. (#170) The
            // V_j multiplier an amount-valued column carries is NOT folded in
            // here: the scatter applies `species[j].volume_factor` — which it
            // already reads live for terms B — in the same `(g·V)·d` order the
            // fold used, so the arithmetic is unchanged and a written volume
            // moves it.
            std::vector<std::pair<int, double>> a_terms; // (k index, g_kj)
            // Term B: present iff j is a reactant. ∂(∏R)/∂x_j is assembled from
            // mult_j + the reaction's reactant multiset (below).
            bool is_reactant = false;
            int mult_j = 0; // multiplicity of j in the reactant multiset
            // Affected rows i: (CSC data index, coeff) where coeff folds the
            // reaction stat_factor, the net stoichiometric coefficient (±1), and a
            // 1/V_i divide when per_species_volume_scaling. J[i][j] += coeff ·
            // ((∂func/∂x_j)·∏R + func·∂(∏R)/∂x_j). Mirrors SpeciesTerm::affected.
            std::vector<std::pair<int64_t, double>> affected;
        };
        std::vector<Column> columns;

        // Reactant multiset (0-based species, multiplicity) for ∏R and ∂(∏R)/∂x_j.
        std::vector<std::pair<int, int>> reactants;
        // The reaction's bound rate parameter index (= func value after
        // evaluate_functions). -1 ⇒ no resolvable func source (skip the term).
        int func_param_idx0 = -1;
    };
    std::vector<ObservableTerm> observable_terms;

    // True once set_functional_jacobian has successfully populated terms for
    // every Functional reaction. Until then the model uses the FD Jacobian.
    bool populated = false;
};

// ─── Why the last functional-Jacobian attach declined (issue #534) ───────────
//
// NetworkModel::set_functional_jacobian returns false on a dozen paths, and the
// most informative of them — the finite-difference self-check's verdict: which
// probe, which entry, both values — used to exist only as a stderr line under
// BNGSIM_JAC_DEBUG=1. The gate now records its verdict here, on the instance,
// for NetworkModel::last_functional_jacobian_decline(); the Python attach
// driver folds it into Model.analytical_jacobian_status with species names.
// Reset on entry to every attach, so it describes the LAST call only: after a
// call that returned true, kind is None.
struct FunctionalJacobianDecline {
    enum class Kind {
        None,               // the last attach succeeded, or none has run
        NoSparsity,         // the model has no Jacobian sparsity pattern to attach into
        BadReactionIndex,   // a term names a reaction the model does not have (rxn_idx)
        BadObservableIndex, // a per-observable term names an observable the model does not have
        BakedVolume,        // a per-observable term on a variable-volume reaction would bake a
                            // writable compartment size into its coefficient (#170; row)
        CompileFailed,      // a derivative expression did not compile (rxn_idx, target_idx, detail)
        TermOutsidePattern, // a derivative entry (row, col) has no slot in the sparsity pattern
        NonfiniteEntry,     // self-check: an analytical entry is non-finite where the RHS is finite
        FdMismatch,         // self-check: a trustworthy analytical↔finite-difference mismatch
    };
    Kind kind = Kind::None;

    // The term the decline came from, for the pre-self-check kinds; -1 otherwise.
    int rxn_idx = -1;
    // Whether that term was a per-observable (.net) one, which is the index
    // space target_idx is in: an observable index when true, a species index
    // when false.
    bool per_observable = false;
    // The term's differentiation target (CompileFailed, BadObservableIndex, and
    // the per-species TermOutsidePattern); -1 otherwise.
    int target_idx = -1;

    // The Jacobian entry ∂f[row]/∂x[col], 0-based species indices, for
    // TermOutsidePattern, NonfiniteEntry and FdMismatch (BakedVolume names the
    // species whose volume is writable in `row`); -1 otherwise.
    int row = -1;
    int col = -1;

    // The self-check kinds: which probe state (0 is the seed state, 1.. the
    // spread-out states), the analytical entry there, and — FdMismatch only —
    // the central difference converged across the three steps (finest step).
    // NaN where not applicable.
    int probe = -1;
    double analytical = std::numeric_limits<double>::quiet_NaN();
    double finite_difference = std::numeric_limits<double>::quiet_NaN();
    // NonfiniteEntry: how many entries were non-finite at that probe; row, col
    // and analytical describe the first.
    int64_t n_nonfinite = 0;

    // CompileFailed: what the expression compiler said.
    std::string detail;

    // The kind as the snake_case token the Python side keys on.
    const char *kind_name() const {
        switch (kind) {
        case Kind::None:
            return "none";
        case Kind::NoSparsity:
            return "no_sparsity";
        case Kind::BadReactionIndex:
            return "bad_reaction_index";
        case Kind::BadObservableIndex:
            return "bad_observable_index";
        case Kind::BakedVolume:
            return "baked_volume";
        case Kind::CompileFailed:
            return "compile_failed";
        case Kind::TermOutsidePattern:
            return "term_outside_pattern";
        case Kind::NonfiniteEntry:
            return "nonfinite_entry";
        case Kind::FdMismatch:
            return "fd_mismatch";
        }
        return "none";
    }
};

// ─── Context handed to the Python differentiator (GH #76) ────────────────────
//
// Assembled by NetworkModel::functional_jacobian_context() from the built
// model and converted to a Python dict at the binding layer. The Python side
// (bngsim._jacobian) differentiates each Functional rate law and returns
// derivative expressions via set_functional_jacobian. The C++ engine never
// calls Python — Python drives this read→differentiate→write round-trip.
struct FunctionalJacobianContext {
    struct Rxn {
        int rxn_idx;                    // 0-based reaction index
        std::string rate_expr;          // the reaction's rate-law (function) expression
        bool apply_species_factor;      // false: per-species (SBML); true: per-observable (.net)
        std::vector<int> reactant_idx0; // 0-based reactant species
        std::vector<int> product_idx0;  // 0-based product species
        double stat_factor;
        bool per_species_volume_scaling;
    };
    std::vector<Rxn> functional_reactions;
    // name -> expression, for every user function (inlining source).
    std::vector<std::pair<std::string, std::string>> function_map;
    // observable name -> [(species_idx0, factor)] group.
    std::vector<std::pair<std::string, std::vector<std::pair<int, double>>>> observables;
    // (amount_valued, volume_factor) per species_idx0.
    std::vector<std::pair<bool, double>> species_meta;
    // (#170 stage 2) The NAME of the compartment-size parameter `volume_factor`
    // IS, per species_idx0, or "" when there is none. The per-species chain rule
    // multiplies an amount_valued species's ∂rate/∂x by its V_c; folding that into
    // the coefficient (which is what species_meta above supports) freezes it at the
    // volume the derivative was built at, and J·yS is part of the *sensitivity RHS*
    // — a wrong answer, not a slower one — so a live volume is carried as this
    // symbol instead. A name rather than an index because the symbolic core works
    // in names and both emitters (ExprTk, C) already resolve them.
    std::vector<std::string> species_volume_param;
    // parameter names safe to treat as constants (not function-bound).
    std::vector<std::string> constant_names;
};

// Input to NetworkModel::set_functional_jacobian: per Functional reaction, the
// derivative expressions the Python core produced.
struct FunctionalJacobianInput {
    int rxn_idx;         // 0-based reaction index
    bool per_observable; // false: targets are species_idx0; true: observable_idx0
    // (target_idx0, derivative ExprTk string). target is a species index when
    // per_observable is false, else an observable index.
    std::vector<std::pair<int, std::string>> deriv_terms;
};

// ─── Conservation laws ───────────────────────────────────────────────────────
//
// Detected via rank-revealing Gaussian elimination of the stoichiometry matrix.
// Each conservation law is a linear combination of species that remains constant
// during the dynamics: Σ L[k,i] * y[i] = const_k for all time.
//
// Used by the reduced-space Newton solver (steady_state.cpp) to handle models
// where conservation laws make the full Jacobian singular. The reduced system
// has N - n_laws independent equations; dependent species are reconstructed
// from the conservation constraints after convergence.
struct ConservationLaws {
    int n_laws = 0;    // number of conservation laws
    int n_species = 0; // total species count

    // Each law: coefficients[k] has n_species entries (the k-th row of L).
    // Σ coefficients[k][i] * y[i] = constants[k]
    std::vector<std::vector<double>> coefficients; // n_laws × n_species

    // Dependent species index (0-based) for each law — the species eliminated
    // in the reduced system. Chosen as the last pivot during row reduction.
    std::vector<int> dependent; // size n_laws

    // Independent species indices (0-based) — the free variables in the
    // reduced system. Size = n_species - n_laws.
    std::vector<int> independent;

    // Conservation constants computed from initial conditions.
    // constants[k] = Σ coefficients[k][i] * y0[i]
    std::vector<double> constants; // size n_laws

    // Issue #758 — what each species' coefficient was weighted by when the
    // laws were found: its volume factor where a reaction with the per-species
    // divide is in the model, and 1 otherwise. coefficients[k][i] over
    // species_weight[i] is the stoichiometric coefficient, the one to compare
    // when asking whether a coefficient is rounding. Size n_species, or empty
    // (read as all 1) where no law was looked for.
    std::vector<double> species_weight;

    bool empty() const { return n_laws == 0; }
};

// ─── Event ───────────────────────────────────────────────────────────────────
//
// Discrete state assignments triggered by boolean conditions.
// Used for drug dosing, cell division, threshold switches in SBML models.
// Events fire when a trigger expression transitions from false→true.
// Supported by ODE (CVODE rootfinding) and SSA engines.
struct Event {
    std::string id;            // unique identifier
    int trigger_expr_idx = -1; // index into evaluator for trigger expression
    // The trigger expression AS WRITTEN by the loader, kept alongside the
    // compiled id (issue #49). The evaluator only stores a *preprocessed* form
    // (reserved-word mangling, `obs()` → `obs`), which is the wrong thing to
    // hand a symbolic differentiator; the Python event-time detector needs the
    // model's own spelling so a threshold parameter matches by name.
    std::string trigger_source;
    std::vector<std::pair<int, int>> assignments; // (species_idx_0based, value_expr_idx)
    // GH #81 (Tier 1) — per-assignment "apply under ODE only" flag, parallel
    // to `assignments`. The SBML loader injects a per-species concentration
    // rescale `s := s·V_old/V_new` when an event resizes a compartment: under
    // ODE the stored value is the true concentration `amount/V_live`, so the
    // rescale preserves amount; under SSA the stored value is `amount/V_static`
    // and the count `conc·V_static` must be preserved unchanged, so the rescale
    // must NOT run (it would corrupt counts). Entries are true only for those
    // injected rescales. Empty (the default) ⇒ every assignment applies in both
    // modes — byte-identical for `.net` and every non-resize event.
    std::vector<bool> assignment_ode_only;
    // Issue #936 — for an injected resize rescale, parallel to `assignments`:
    // the compiled size expression of the compartment, and the index of this
    // event's own assignment to the same species (-1: none). Such an entry is
    // not applied from its expression: the engine reads the size before and
    // after the event's other assignments apply and stores base·before/after,
    // the base being that assignment's value or else the species' value at
    // execution. Empty, or -1 per entry, for every other assignment.
    std::vector<int> assignment_rescale_size_expr;
    std::vector<int> assignment_rescale_base;
    double delay = 0.0;         // delay (used iff delay_expr_idx == -1)
    int delay_expr_idx = -1;    // optional compiled delay expression
    int priority = 0;           // static fallback priority
    int priority_expr_idx = -1; // optional compiled priority expression
    bool persistent = true;     // SBML L3: trigger must stay true through delay
    bool initial_value =
        true; // trigger state at t=0 (true = treat as already true → no fire at t=0)
    bool use_values_from_trigger_time = true; // SBML L3: snapshot RHS at trigger time
    // Issue #1054 — the SBML loader's rescale where a piecewise assignment-rule
    // compartment size jumps: the compartment's id, and empty for every other
    // event. The size at the instant of a jump is already the new one, so the
    // concentrations there are the rescaled ones. The ODE engine executes such
    // an event before anything else at its instant, and the other events
    // triggered there read their trigger, values and delay after it.
    std::string size_jump_compartment;
    // Issue #1181 — for such an event, the compartment's size before its jump
    // (the size with its own condition on the side it leaves, the others as
    // they stand), compiled; -1 where the loader gave none. Where more than one
    // jump of a compartment executes at one instant, the engine reads it just
    // before the instant, with every condition there on the side it leaves.
    int size_jump_before_expr = -1;
};

// ─── Sensitivity options ─────────────────────────────────────────────────────
//
// When sensitivity_params is non-empty, CVODES computes dY/dp alongside the
// ODE integration. This enables gradient-based optimization and Fisher
// Information Matrix computation.
//
// ic_species_names requests forward sensitivity with respect to a species's
// initial concentration: dY(t)/dY_k(0). The variational ODE is the same as
// for parameter sens but with df/dp ≡ 0 and the seed yS_k(0) = e_k. Requires
// the codegen sens RHS path (the codegen .so dispatches df/dp = 0 via a
// sentinel parameter index, so no codegen change is needed; but the CVODES
// internal-FD fallback can't perturb a non-existent parameter).
// One initial-condition sensitivity seed: species ``species_idx0`` gets its IC
// from a parameter, and ``d_ic_d_primary`` is ∂(that IC)/∂(primary parameter
// ``primary_param_idx0``), i.e. the entry of the IC Jacobian column that seeds
// yS_species(0) for the requested primary (issue #43). A direct-primary IC
// contributes coefficient 1; a derived (ConstantExpression) IC contributes the
// chain-rule partial ∂(expr)/∂primary computed by the Python codegen layer.
struct ICParamSensSeed {
    int species_idx0;
    int primary_param_idx0;
    double d_ic_d_primary;
};

// One *switch-time* crossing whose time depends on a requested sensitivity
// parameter (issue #48). A switch time is a fitted parameter that sets *when* a
// step in the dynamics happens — the `if(t>=sigma, ...)` onset times of the
// Lin2021 COVID model, gated on a unit-rate counter clock.
//
// The variational source term carries no information about such a parameter:
// ∂f/∂sigma is a clean 0 inside each smooth branch (sympy drops the boundary
// delta when the parameter appears only in the condition). The ENTIRE gradient
// is a finite jump in the sensitivity column at the crossing t*:
//
//     s(t*⁺) = s(t*⁻) + (f⁻ − f⁺)·∂t*/∂p
//
// with f⁻/f⁺ the RHS on the before/after branch at the crossing state x(t*).
// This is the GH #212 event-sensitivity jump generalized to ∂t*/∂p ≠ 0 (there
// the state jumps and the event time is fixed; here the time moves and the
// state is continuous).
//
// The crossing must additionally be *reached* cleanly on the before-branch:
// with sensitivities active CVODES fails error control on the step approaching
// the kink and collapses h to ~1e-15 before any root can fire, so a
// discontinuity-trigger root alone cannot break the step. CvodeSimulator::run()
// uses CVodeSetStopTime(t_star) instead — the crossing time of a time/counter
// clock is known a priori.
//
// Detection and the chain rule live in the Python layer
// (bngsim._switch_sensitivity), which resolves each `if()` condition's threshold
// to its fitted primaries (`sigma = t0 + t_delta` ⇒ a jump for `t0` at BOTH the
// t0 and sigma switches, for `t_delta` only at sigma) and evaluates
// ∂(threshold)/∂primary with the same sympy machinery as the #43 IC seeds.
struct SwitchTimeSens {
    // Model time of the crossing. For a unit-rate counter clock c (dc/dt = 1),
    // t_star = t_start + (threshold − c(t_start)); for literal `time`, the
    // threshold itself.
    double t_star = 0.0;
    // The clock whose crossing of `threshold` flips the branch: a 0-based
    // species index for a counter clock, or -1 for literal simulation `time`.
    // run() perturbs this variable by a few ulp on either side of `threshold`
    // to read off f⁻ and f⁺ at the SAME state x(t*), so the smooth part of the
    // RHS cancels to roundoff and the difference is the branch jump alone.
    int clock_species_idx0 = -1;
    double threshold = 0.0;
    // ∂t*/∂p for each sensitivity *parameter* column, in param_names order
    // (size n_sens_p). IC-sensitivity columns are not covered: a clock IC that
    // is itself a fitted initial condition would move t*, which the Python
    // detector refuses rather than silently zeroing.
    std::vector<double> dtstar_dp;
    // ── Isolating one of several crossings on the same instant (issue #375) ──
    // The f⁻/f⁺ read above nudges the CLOCK, which flips every condition
    // thresholding that clock at this instant *together* — so where two switch
    // times coincide, the difference is their sum and each parameter would be
    // charged with the other's jump. These are parameter deltas applied only
    // while f⁻ is read, sized so this crossing's threshold alone rises off the
    // instant: with the clock held on the after side, this condition falls back
    // to its before-branch and no other one moves. The difference is then this
    // crossing's own jump, and the core's per-crossing sum is correct again.
    //
    // Empty — every model whose switch times are distinct, which is nearly all
    // of them — takes the plain f⁻ − f⁺ path unchanged. The Python detector
    // (bngsim._switch_sensitivity) picks the parameter and the step, and refuses
    // the run outright when no parameter is private to one of the crossings.
    std::vector<int> isolate_param_idx0;
    std::vector<double> isolate_delta; // parallel to isolate_param_idx0
    // A crossing no requested column moves is on this one's clock and within
    // one instant of it (issue #767). It has no record, and flips with every
    // nudge of the clock that reads this one.
    bool fixed_on_instant = false;
    // The other crossings on this instant, each as its clock and the value it
    // crosses at: (-1, t*) for the time, (species, threshold) for a counter.
    // The test of whether the instant's conditions commute puts every clock
    // before the earliest of these and past the latest (issue #951).
    std::vector<std::pair<int, double>> instant_clocks;
    // Every crossing on this instant that is on another clock, in the same
    // form, whether or not a rate law reads it together with this one. No
    // nudge of this crossing's clock flips those, and the right-hand side a
    // comoving column enters its frame against has to have them made.
    std::vector<std::pair<int, double>> instant_other_clocks;
    // This crossing shares its instant with one that has no parameter of its
    // own, and is read as coming after it (issue #1822). With sigma = t0 +
    // t_delta and t_delta on its bound of 0, no parameter moves t0 alone; the
    // detector isolates sigma and emits t0 with the instant's merged jump. The
    // jump read for this crossing, with the other already made, is then its
    // jump for a parameter that delays it. Where a rate law composes the two,
    // a product of their gates, that is one side of a kink and the other side
    // is another number: the commute test (issue #951) refuses such an instant
    // otherwise. For such a crossing the core takes the side it read, where
    // what it read is a jump, and reports it in Result::one_sided_switches.
    // Whether that side is the feasible one at a bound is not the core's to
    // know.
    //
    // Three things the detector says of a crossing on a shared instant, as bits
    // of instant_role:
    //   kReadAfterTheOther (1)  what is described above: one of a pair, read as
    //       the later. Its reading has to be a jump where a law composes the
    //       two, and the side read is then taken and reported.
    //   kBesideALeftOver (2)  it is isolated beside a crossing that has no
    //       parameter of its own, and dtstar_dp here is its own less that
    //       one's: not how fast this crossing moves.
    //   kLeftOver (4)  it is that crossing, emitted with the merged jump.
    // An instant main refused whole is one with a left-over crossing, bits 2
    // and 4. What this code cannot do there it refuses; with bit 1 alone, the
    // other crossing fixed for the columns asked, main ran, and nothing is
    // refused that main returned.
    static constexpr int kReadAfterTheOther = 1;
    static constexpr int kBesideALeftOver = 2;
    static constexpr int kLeftOver = 4;
    int instant_role = 0;
    bool read_after_the_other() const { return (instant_role & kReadAfterTheOther) != 0; }
    bool beside_a_left_over() const { return (instant_role & kBesideALeftOver) != 0; }
    bool on_a_left_over_instant() const {
        return (instant_role & (kBesideALeftOver | kLeftOver)) != 0;
    }
};

// One event whose crossing time moves with the sensitivity parameters (issue
// #49). The GH #212 event jump assumes ∂t*/∂p = 0 (the event fires at a fixed
// instant and only the state jumps); the issue #48 switch jump assumes the
// mirror image (the state is continuous and only the time moves). An event
// whose trigger thresholds a *fitted* constant — `time >= T0` with T0 in
// sens_params — is neither corner, and the general jump carries both:
//
//     s⁺ = ∂h/∂x·(s⁻ + f⁻·∂t*/∂p) + ∂h/∂p − f⁺·∂t*/∂p
//
// Read as: shift s⁻ along the pre-event flow by how far the event time moves,
// apply the event's own Jacobian, then shift back along the post-event flow.
// Setting ∂t*/∂p = 0 recovers the GH #212 jump exactly; setting h = identity
// recovers the issue #48 jump exactly.
struct EventTimeSens {
    int event_idx0 = -1; // index into NetworkModel::events()
    // ∂t*/∂p for each sensitivity *parameter* column, in param_names order
    // (size n_sens_p). IC-sensitivity columns are not covered, for the same
    // reason SwitchTimeSens does not cover them.
    std::vector<double> dtstar_dp;
};

struct SensitivityOptions {
    std::vector<std::string> param_names;      // which params to differentiate w.r.t.
    std::vector<std::string> ic_species_names; // species names for IC sens
    std::string method = "staggered";          // "simultaneous" or "staggered"
    bool error_control = true;                 // include sensitivities in error test

    // Initial-condition sensitivity seeds ∂x_i(0)/∂p for species whose IC is a
    // parameter reference (issue #43). Computed by the Python codegen layer via
    // the sympy derived-parameter chain rule and injected here; when non-empty
    // they are used EXCLUSIVELY for fresh-start seeding (they already cover the
    // direct-parameter ICs with coefficient 1), so the seeding loop no longer
    // assumes the coefficient is 1 or that the requested parameter is the exact
    // one named on the species line. Empty ⇒ fall back to the model's
    // species_ic_param_refs() (direct-parameter ICs only, coefficient 1).
    std::vector<ICParamSensSeed> ic_param_sens;

    // Switch-time crossings to stop at and jump across (issue #48). Empty for
    // every model without a fitted switch time among param_names — the
    // integration loop then never sets a stop time and the run is byte-identical
    // to the pre-#48 path. Sorted ascending by t_star by the Python layer.
    std::vector<SwitchTimeSens> switch_times;

    // 0-based indices of parameters to hold at their nominal value against
    // CVODES' internal finite-difference sensitivity probe (issue #48). These
    // are switch-time parameters, which enter f only through an `if()`
    // condition: ∂f/∂p is 0 in each branch interior, so pinning yields the
    // correct source term AND stops the probe from displacing the switch into
    // the approach to it (which stalls the solver). See
    // CvodeUserData::sens_param_pinned. The Python detector only lists a
    // parameter here after verifying every occurrence of it is inside a
    // condition.
    std::vector<int> switch_pinned_params;

    // Rate-law conditions that read model state (issue #150), as source text —
    // one relational atom per entry, `Virus<1`. run() resolves each through
    // NetworkModel::state_switch into a residual, registers that residual as a
    // CVODE root so the crossing is located, and applies the saltation jump
    //     s⁺ = s⁻ + (f⁻ − f⁺)·dt*/dθ
    // there with dt*/dθ differentiated exactly as issue #144 does for a
    // state-dependent event trigger. The root is registered for every run,
    // plain ones included: without it a step can span a narrow state-gated
    // window and read the branch as off at both ends (issue #897). The jump is
    // applied only when the run has sensitivity columns. Empty for every model
    // without such a condition, which leaves the root set untouched.
    std::vector<std::string> state_switch_conditions;
    // Parallel to state_switch_conditions: the 0-based reactions whose rate law
    // reads each condition. The sensitivity jump reads what a crossing changes
    // from these reactions' flux alone (issue #763). A condition with no entry
    // (this vector left short or empty) is judged over the whole right-hand
    // side, as before. An empty entry means no listed rate law reads the
    // condition, so the crossing is taken as continuous. In either mapped case a
    // jump the pre-#763 test reads, and that the listed reactions do not account
    // for, is judged as before: the list has missed a reaction.
    std::vector<std::vector<int>> state_switch_reactions;
    // Issue #959: conditions over model state that a plain run watches for a
    // state pinned on their surface (issue #928) without rooting on them. An
    // SBML model's thresholds are rooted by the loader's discontinuity
    // triggers, so they are not state_switch_conditions, and a run that could
    // neither cross one nor pass it took batches of steps until its wall clock
    // ran out. Read only by a run without sensitivity columns.
    std::vector<std::string> stall_watch_conditions;

    // Parallel to state_switch_conditions (issue #1147): for each, the if()
    // branches its step or bend calls switch a rate law in, as an expression
    // that reads 1 where one of them is on, or "" where one of its readings
    // stands in no branch. A plain run steps on through a crossing whose every
    // branch is off, which changes nothing, rather than restart there. Empty
    // (the default) restarts at every crossing, as before.
    std::vector<std::string> state_switch_guards;

    // Issue #1279: the rate-law equalities over model state (`Bobs==0`), as
    // source text, that a sensitivity run watches for the state leaving their
    // surface. A state on one holds its branch for a stretch, and leaving is a
    // switch no root locates or jumps (issue #1228). Each is rooted where its
    // residual leaves exactly 0, and the run is refused there only where the
    // rate laws that read it change and no jump at that instant covers it. A
    // stretch the state never leaves, or leaves only at an event, runs. Empty
    // (the default) watches none. Read only by a run with sensitivity columns.
    std::vector<std::string> held_equality_conditions;
    // Parallel to held_equality_conditions: the 0-based reactions whose rate
    // law reads each, whose flux is what can change where the state leaves.
    std::vector<std::vector<int>> held_equality_reactions;
    // Parallel to held_equality_conditions: the state_switch_conditions written
    // inside each (`q-Aobs>0` in `if(fB()==0, kb, 0)` with fB gated on it). A
    // leaving at the instant one of them is crossed is that crossing's: its
    // jump reads the equality's readers either side of its own surface.
    std::vector<std::vector<std::string>> held_equality_inner;

    // Events whose crossing time moves with a requested parameter (issue #49).
    // Empty for every model whose events fire at fixed instants — the event
    // jump then collapses to the GH #212 form and the run is byte-identical to
    // the pre-#49 path. Detection and the chain rule from each trigger
    // threshold to its fitted primaries live in bngsim._switch_sensitivity.
    std::vector<EventTimeSens> event_times;
};

class NetworkModel;
class SteadyMarchEngine; // src/steady_march.hpp

// --- Steady-state options -----------------------------------------------------
//
// Steady-state solver. Default method "integration" runs CVODE with early
// termination on the BNG2.pl parity criterion ||f(y)||_2 / n_species < tol
// (run_network -c). method "newton" runs the two-tier integrate-first solver
// (GH #27): the same CVODE burst carries the state into the physical root's
// basin, then a KINSOL Newton polish is accepted only once it is seed-stable
// AND linearly stable (issue #78), else integration continues — so "newton" is
// "integration" plus a polish that GH #28 measured at 1.4-3.9x the wall clock
// across six published models. What it buys for that is a far tighter root
// (residual ~1e-13 vs ~1e-9). "kinsol" is an accepted input alias for "newton".
// Both tiers factor the model's closed-form Jacobian when it has one and
// `jacobian` asks for it (issue #127); before that each differenced its own, at
// one RHS evaluation per unknown per setup.
struct SteadyStateOptions {
    double tol = 1e-9; // convergence tolerance: ||f(y)||_2 / n_species < tol
    // What `converged` asks of a state (issue #1001). "scaled" (the default):
    // the parity test below, and a run taken on from the state for max_time
    // (at most 1e6) moves no species by more than rtol·|y_i| + atol_i (the
    // march's own tolerances): what tells a state the system rests at from one
    // under tol that a run leaves (a model in small units, or a slow one). An
    // unstable root a run from it does not leave passes. The Newton step
    // from the state to the root within the same tolerances (to 512 unknowns)
    // decides where the solve stops, not `converged`; the state it stops at is
    // polished, on the conserved totals of the state the solve starts at.
    // Where the step is taken, a state over tol passes the parity test where
    // every rate is rounding of its terms, the step is within tolerance and
    // the totals are the start's (issue #2198): on a stiff model the
    // rounding of f at the root is above tol. A burst-free Newton solve
    // (newton_burst false), which reports unstable roots, takes no runs and
    // is decided by the parity test.
    // "residual": BNG2.pl's parity test alone, ||f(y)||_2 / n_species < tol,
    // a number in the model's units of concentration per time, kept for
    // comparisons with run_network.
    std::string criterion = "scaled";
    // Set by find_steady_state, for "scaled": whether the step is taken; the
    // largest species the solve starts with, which caps the absolute part of
    // the criterion's tolerances; each species' scale at the start, rtol of
    // which caps the atol the run test integrates at, as run() would hold it
    // (issue #1895; a species the state holds below zero is capped by its
    // scale there too); and, for a burst-free Newton solve, that its root is
    // accepted by the residual test, at whatever iterate KINSOL ends.
    bool criterion_by_distance = false;
    double criterion_start_size = 0.0;
    std::vector<double> criterion_start_scales;
    bool criterion_by_residual = false;
    // Set by find_steady_state (issue #2198): the state the solve starts at,
    // whose conserved totals the two-tier solver's Newton tier and the polish
    // solve on (a march keeps them only to its tolerance); and, for the polish
    // alone, that a state over `tol` is accepted where it is at a root to
    // the rounding of its rates.
    std::vector<double> start_state;
    bool accept_at_rounding = false;
    // Set by find_steady_state for the solve it takes again: under "scaled",
    // a stop waits for the masked species the kept ones read to be within
    // their tolerances by the Newton step, where the first solve stopped
    // beside one still moving at a state the run test then refused.
    bool wait_for_moving_inputs = false;
    double max_time = 1e6; // max integration time for the integration path
    double rtol = 1e-8;    // CVODE relative tolerance
    double atol = 1e-8;    // CVODE absolute tolerance
    int max_steps = 20000; // max CVODE internal steps per output point
    // Per-species absolute tolerance for the CVODE march (issue #196). Same
    // contract as SolverOptions::atol_vec: empty keeps CVodeSStolerances and
    // the scalar `atol` above; non-empty must carry exactly n_species entries
    // ordered like Model.species_names and routes to CVodeSVtolerances. The
    // convergence criterion ||f(y)||_2/n_species < `tol` is a norm over all
    // species and stays scalar either way — this changes the accuracy the
    // march is held to on the way to the root, not the test for having
    // arrived.
    std::vector<double> atol_vec;
    // Tracking depth for the march (issue #213). Same contract and same rule as
    // SolverOptions::atol_track_decades: 0 is off, > 0 needs a strictly
    // positive atol_vec to track below. The convergence criterion is a norm and
    // stays scalar; what this changes is the accuracy of the state the march
    // arrives at, which matters for a species that decays toward zero on the
    // way to the root and is under its own atol long before the residual
    // settles.
    double atol_track_decades = 0.0;
    // "integration" (default; CVODE parity early-stop), "newton" (two-tier
    // integrate-then-polish), or "kinsol" (alias for newton).
    std::string method = "integration";
    // Issue #524: false makes "newton" solve from the state it is given, with
    // no integration burst first, and report the stability certificate's verdict
    // instead of rejecting an unstable root. What enumerating roots from many
    // starting states needs: a burst carries every start into an attractor's
    // basin, and a saddle is discarded on purpose. Ignored by "integration".
    bool newton_burst = true;
    // Issue #1191: false makes the burst-free solve above skip the stability
    // certificate, a dense eigendecomposition of the reduced Jacobian, and
    // report no verdict. steady_states() certifies each distinct root once
    // instead of every start that converged to it (91 times over on egfr_net,
    // whose call took 7.2 s and takes 2.7 s). Ignored by the two-tier solver.
    bool certify_root = true;
    // Issue #1191: true makes the burst-free solve take no Newton step and
    // certify the state it is given, converged where that state passes `tol`.
    // How steady_states() certifies each root, at the state it reports:
    // solved again from there, 6 of fceri_ji's 15 roots did not converge a
    // second time and came back with no verdict. Ignored by the two-tier solver.
    bool certify_start = false;
    // Jacobian strategy (same values as SolverOptions). Read by everything that
    // needs the matrix: dY_ss/dp and the issue #78 stability certificate, which
    // need it as a MATRIX (via ss_fill_state_jacobian), and — since issue #127 —
    // the CVODE march (CVodeSetJacFn) and the KINSOL polish (KINSetJacFn), which
    // need it as a Newton step. "fd" pins the difference quotient for all four;
    // so does "jax", whose Python callback is plumbed only into CvodeSimulator.
    // A model with no closed form differences whatever this says.
    std::string jacobian = "auto";

    // ─── Which direct linear solver the march factors with (issue #128) ───────
    // The same two overrides SolverOptions carries, read by the same shared rule
    // (route_to_sparse_linear_solver in bngsim/sparse_jacobian.hpp), so
    // steady_state() routes a model to KLU exactly where run() does. Before #128
    // the steady-state paths had no sparse option at all: a caller who
    // constructed a Simulator with force_sparse_linear_solver=True still got a
    // dense factorization out of steady_state(), silently.
    //
    // These reach the CVODE MARCH only — the tier-1 integration that both
    // methods run. The KINSOL polish and the dY_ss/dp solve factor a *reduced*
    // matrix whose pattern is a different object (the conservation-law
    // projection fills in entries the model's pattern does not have), and both
    // factor once per solve rather than once per integration step, so they stay
    // dense. Setting both flags is an error, as it is for a run().
    bool force_dense_linear_solver = false;
    bool force_sparse_linear_solver = false;

    // The ordering KLU factors the Newton matrix in, for this solve alone (issue
    // #2306): "amd", "colamd" or "natural", in any case. Empty leaves it to
    // BNGSIM_KLU_ORDERING, and to AMD where that is unset (klu_ordering.hpp).
    // Read only where the solver is KLU; any other name is an error there.
    std::string klu_ordering;

    // Code-generated RHS shared library path. Honored by every steady-state
    // path — the CVODE march, the KINSOL polish, the residual check, and the
    // sensitivity assembly — exactly as SolverOptions::codegen_so_path is by the
    // time-course solve (issue #63). Empty ⇒ the interpreted ExprTk RHS.
    std::string codegen_so_path;
    // The library at codegen_so_path, already loaded by the caller and kept
    // loaded across calls (issue #2225). Used when its path is codegen_so_path;
    // otherwise, or when unset, the solve loads the library and closes it again
    // when it returns, as every solve did before.
    std::shared_ptr<const LoadedLibrary> codegen_library;

    // In-process MIR micro-JIT source (GH #78), the JIT-backend analogue of
    // codegen_so_path: the SAME C the codegen emits, compiled in-process instead
    // of being built into a .so by `cc`. Takes precedence when both are set,
    // matching SolverOptions. Added by issue #63 — without it the MIR backend was
    // not even representable for a steady-state solve.
    std::string codegen_c_source;

    // Sensitivity: parameter names for steady-state sensitivity dY_ss/dp
    std::vector<std::string> sensitivity_params;
    // ∂x_i(0)/∂p for the state the solve starts from, as SolverOptions carries
    // it for a time course (issue #704). A conserved total is Σ L[k,i]·x_i(0),
    // so a parameter that sets an initial amount moves the steady state through
    // it. Empty: the model's species_ic_param_refs() identity seeding applies.
    std::vector<ICParamSensSeed> ic_param_sens;

    // ─── Which species the convergence test is taken over (issue #74) ─────────
    // Per-species selector, length n_species (or EMPTY, the default, meaning
    // every species — byte-for-byte the BNG2.pl parity criterion). Non-zero ⇒
    // that species enters the norm; zero ⇒ it is excluded and the solver stops
    // asking whether it has settled.
    //
    // Why this exists. A write-only accumulator species — a "degraded" /
    // "produced" pool some reaction produces and none consumes — has a constant
    // non-zero derivative forever, so ||f(y)||₂/n has a floor above tol and the
    // solve reports failure however far it integrates, even when every other
    // species is settled to 1e-10. Before this option there was no way to say
    // "solve f(y) = 0 on this subspace", so such a model was outside
    // steady_state()'s reach entirely. NetworkModel::pure_sink_species()
    // identifies the accumulators structurally; the mask is the caller's
    // decision about them. AMICI spells the same knob
    // Model.set_steadystate_mask.
    //
    // What it changes, and what it does NOT. Everything still integrates: the
    // excluded species' equations stay in the RHS and their trajectories are
    // returned as always. The mask restricts (a) the residual norm, and (b) the
    // KINSOL polish's unknown set and the dY_ss/dp linear system, which are the
    // same subspace question — a pure sink contributes a zero Jacobian COLUMN,
    // so leaving it in makes both systems singular at every seed (this is
    // exactly GH #27 Bug 3, "Barua 2013's 404×404 rank-deficient system").
    // Excluded species are held at their integrated values there, and their
    // dY_ss/dp rows come back NaN because a species with no steady value has no
    // steady-state gradient.
    //
    // Issue #1526: an excluded species that a kept one reads, directly or
    // through other excluded species, is an input of the kept equations. It is
    // not measured, but a Newton root, the start, and a stop under the
    // "residual" criterion are taken only where it is at rest (steady_state.cpp,
    // ss_inputs_let_a_root).
    //
    // The divisor follows the mask: ||f_included||₂ / n_included, so `tol` keeps
    // its meaning as a per-species residual scale no matter how many species
    // were excluded. With no mask, n_included == n_species and nothing changes.
    std::vector<uint8_t> steady_state_mask;

    // Rate-law conditions over model state, as source text, one relational atom
    // each (Model.state_switch_root_conditions, the set a plain run() roots;
    // issue #897). The march roots their residuals and restarts on each
    // crossing, so a window the approach to the steady state passes through is
    // not stepped over (issue #904): a rate on while 0.5 < S < 0.505 left Y at
    // 0 for 0.199, with converged=True. Empty roots nothing, as before.
    std::vector<std::string> state_switch_conditions;

    // The held engine (src/steady_march.hpp), which marches a held copy with
    // switches and says on which branches its right-hand side is read (issue
    // #2058). CvodeSimulator::steady_state_held sets it for one solve; null
    // everywhere else, and the solve then reads each switch live.
    SteadyMarchEngine *march_engine = nullptr;
    // The model that held copy was made from, which says what the copy's
    // switches were written over: its events, and what reads the time. Null
    // where the model solved is the one that was given.
    const NetworkModel *written_model = nullptr;
};

// --- Steady-state result ------------------------------------------------------
struct SteadyStateResult {
    std::vector<double> concentrations; // n_species steady-state values
    std::vector<std::string> species_names;
    double residual = 0.0; // max|f(y)| at convergence
    // Issue #1001: the largest |δ_i| over rtol·|y_i| + atol_i at the returned
    // state, δ the Newton step to the root, which under "scaled" decided
    // where the solve stopped (SteadyStateOptions::criterion). Measured under
    // "scaled" only, for a system of up to 512 unknowns; NaN under "residual"
    // and above that, and +inf where the reduced Jacobian is singular at a
    // state that is not a root.
    double newton_distance = std::numeric_limits<double>::quiet_NaN();
    // Issue #1001, the run test of "scaled": the largest move of a measured
    // species over its tolerance, across the run taken on from the returned
    // state; at most 1 passes. +inf where the run could not be taken to its
    // time; NaN where none was taken (under "residual", where the parity test
    // already refused, and for a burst-free Newton solve). Issue #2207: where
    // the march ran away from the returned state and it passes the residual
    // test, the march's own move from it.
    double continued_run_distance = std::numeric_limits<double>::quiet_NaN();
    std::string criterion;   // the criterion `converged` was decided by
    std::string method_used; // "integration" or "newton"
    bool converged = false;
    int n_steps = 0; // CVODE steps or Newton iterations
    int n_rhs_evals = 0;
    // Issue #904: the crossings the march stopped at, of a rate-law condition
    // over model state (SteadyStateOptions::state_switch_conditions) or of an
    // SBML model's discontinuity trigger; it restarts on the first 1000 and
    // counts the 1001st, where it stops rooting them to march over a state
    // that slides along its threshold as it did before. And whether it did.
    int n_state_switch_roots = 0;
    bool state_switch_roots_dropped = false;

    // Observable totals and raw function values AT the returned state (issue
    // #247), evaluated once after the solve by the same update_observables() +
    // evaluate_functions() pair the RHS uses. Parallel to
    // NetworkModel::observable_names() and ::function_names().
    //
    // These exist because an SBML <assignmentRule>-target species has no ODE:
    // its slot is emitted `fixed`, so `concentrations` holds its INITIAL value
    // forever, and the value it should report is its rule's — carried under the
    // same bare name as an observable (linear-on-species rule) or a function
    // (everything else). The time-course path solves this by overwriting the
    // column from Result's own observable/expression arrays; a steady state had
    // no such arrays, so it reported the frozen slot. Populated on every solve,
    // sensitivity or not, since that is exactly the case that was wrong.
    std::vector<double> observable_values;
    std::vector<double> function_values;

    // Steady-state sensitivity: dY_ss/dp = -J^{-1} * df/dp
    // Shape: (n_species, n_params) stored row-major
    std::vector<double> sensitivity; // empty if no sensitivity requested
    std::vector<std::string> sens_param_names;
    int n_sens_params = 0;

    // ─── Which numerical path actually ran (issue #63) ────────────────────────
    // Before #63 a steady-state solve was opaque: an interpreted run and a
    // codegen run were indistinguishable from Python, and dY_ss/dp came back
    // looking the same whether both of its factors were finite-differenced or
    // derived in closed form. These three fields say which, so a caller can
    // assert on it and a benchmark can attribute its numbers.
    //
    // rhs_backend: "exprtk" (interpreted), "codegen-so" (dlopen'd .so), or
    // "codegen-jit" (in-process MIR). Mirrors Simulator.codegen_backend.
    std::string rhs_backend = "exprtk";
    // solver_jacobian_source: which Newton matrix the SOLVER tiers factored —
    // "codegen" (the compiled bngsim_codegen_jac), "analytical" (the interpreted
    // fill), or "finite-difference" (CVODE's and KINSOL's own difference
    // quotients, one RHS evaluation per unknown per setup). Issue #127: before
    // it this was always "finite-difference", on models whose closed form was
    // already loaded in the same object. Unlike the three sens_* fields below it
    // is set on every solve, sensitivity or not, and it describes the march as
    // well as the polish — both tiers take the same gate.
    std::string solver_jacobian_source;
    // Did the closed-form Jacobian have to be called off (issue #127)? True when
    // the solve was retried on difference quotients because CVODE gave up on the
    // march with the closed form installed — the GH #176 failure, whose usual
    // cause is a rate law that is discontinuous in a state variable. Only
    // jacobian="auto" retries; "analytical" surfaces the failure instead. The
    // returned answer is the retry's, so solver_jacobian_source reads
    // "finite-difference" alongside this.
    bool solver_jacobian_retried = false;
    // integrator_failed: whether the solve returned ended on a hard failure
    // of the integrator (CVODE gave up: its step budget, its error or
    // convergence test at the least step; or the march stalled after a
    // restart at a state switch), as against one that ran to max_time and
    // had not settled (issue #2441). What calls the closed-form
    // Jacobian off above, reported: the Python layer makes its own second
    // solve, at coarser absolute tolerances, on the same evidence.
    bool integrator_failed = false;
    // linear_solver: which direct linear solver the CVODE march factored its
    // Newton matrix with (issue #128) — "klu" (sparse CSC), "dense" (the
    // built-in dense LU) or "lapack-dense" (the GH #84 BLAS factor). The
    // steady-state analogue of SolverStats::linear_solver on a run(), and the
    // only way to tell the routing apart from the outside: every corner returns
    // the same answer, at 1.9-3.1x the wall clock on a 1000+ species model. It
    // describes the MARCH; the KINSOL polish and the sensitivity solve factor a
    // reduced matrix and are always dense.
    std::string linear_solver;
    // klu_ordering: the ordering that march's KLU factors in, "amd", "colamd"
    // or "natural" (issue #2306), by the rule the march sets it with:
    // SteadyStateOptions::klu_ordering, else BNGSIM_KLU_ORDERING as it reads
    // when the solve returns, else AMD. Empty where linear_solver is not "klu".
    std::string klu_ordering;
    // jacobian_source: how J in dY_ss/dp = -J⁻¹·(∂f/∂p) was built —
    // "codegen" (compiled analytical), "analytical" (interpreted analytical),
    // "automatic-differentiation" (exact, by dual numbers through the
    // interpreter, where there is no closed form or jacobian="fd" asked for
    // none; issue #1330), "finite-difference" (a model with no dual
    // evaluation), or "" when no sensitivity was requested.
    std::string sens_jacobian_source;
    // dfdp_source: how ∂f/∂p was built — "codegen" (the analytical
    // ∂f/∂p the codegen sensitivity RHS emits), "automatic-differentiation"
    // (where it emits none; issue #1330) or "finite-difference"; "" when no
    // sensitivity was requested.
    std::string sens_dfdp_source;
    // output_source: what answered the d(func)/dp block below (issues #75,
    // #1002, #1330), over the functions a result returns (not the
    // auto-generated _rateLawN): "codegen" (the compiled
    // bngsim_codegen_output_sens chain rule, every one),
    // "automatic-differentiation" (dual numbers, every one: rows the chain
    // rule declines, or a model with none), "codegen+automatic-differentiation"
    // (every one, by the two), "partial" (some; the rest are NaN rows), or
    // "none" (not one: each NaN for its own reason). A row is not differenced.
    // "" when no sensitivity was requested or the model has no function a
    // result returns. The observable block is an exact linear projection
    // either way and is not covered by this field.
    std::string sens_output_source;
    // Whether that chain rule was called at all: false where the artifact has
    // none (no symbol, a whole-model decline), so that a refusal of a NaN row
    // can tell "no chain rule" from a row it gave NaN for (issue #1002).
    bool sens_output_evaluated = false;
    // How close to singular the factored (reduced) Jacobian was:
    // min|U_jj| / max|U_jj| from its LU. dY_ss/dp only exists when that Jacobian
    // has full rank; a steady state that is a continuum rather than an isolated
    // point makes it rank-deficient and there is then no unique answer to report.
    // Well-posed corpus models land at 1e-4 - 1e-1; singular ones at 1e-12 - 1e-9.
    // 0.0 when no sensitivity was requested. See lu_diag_rcond in steady_state.cpp.
    double sens_jacobian_rcond = 0.0;
    // Issue #995 — whether the steady state is an isolated root of the system
    // dY_ss/dp was solved on, one the system rests at, and the returned state
    // on it: what makes -J⁻¹·(∂f/∂p) the derivative. See ss_measure_root in
    // steady_state.cpp, which takes one Newton step from the returned state
    // and factors the system again there, and find_steady_state, which takes
    // a run on for max_time from a millionth beside the returned state.
    //
    // sens_root_determinant_ratio: the determinant of that system at the
    //   corrected state over the one at the returned state. 1, to the accuracy
    //   of the solve, at an isolated root; 1e-8 or 0 where the Jacobian is
    //   singular at the steady state the solve was approaching (a continuum of
    //   steady states); 1/2 at a root of higher order; anything where a rate
    //   law is discontinuous between the two states or the returned state is
    //   far from its root. 0 where the matrix has no factorization, and not a
    //   number where the corrected state is not one.
    // sens_root_pivot_share: the least a pivot of the factorization at the
    //   returned state is of the terms it was computed from. 1 for a pivot
    //   nothing cancelled into, 1e-16 for one that is what rounding left of a
    //   zero: a matrix that is singular whatever the state. 0 where a pivot is
    //   an exact zero.
    // sens_root_condition: the componentwise condition number of that system
    //   at the returned state, the Perron root of |A⁻¹|·|A|: how many times a
    //   relative error in each entry of the Jacobian is magnified in the
    //   columns. The same in any units of the species and of the equations.
    //   Infinite where the matrix has no inverse.
    // sens_root_column_shift: the largest move of a column of dY_ss/dp when it
    //   is solved again a Newton step on, as a fraction of the larger the
    //   column is at the two states, each entry over its species' scale, and
    //   of no less than 1e-3/|p|. How far the columns are from those of the
    //   root. Where the first step moves one by more than 1% of itself (what
    //   rounding makes of a column apart), the state is stepped on until none
    //   does, up to ten steps, and this is the move at the last. The move is
    //   the correction the column in hand needs there, its own rounding
    //   included; where that is what moved it, and not the state, the column
    //   is refined where it is (issue #2434), and this is how far that one is
    //   from the column at the stepped state. It is no less than what the
    //   column leaves of the equations it solves, against their terms.
    // sens_root_state_shift: the largest move of a species under that step,
    //   over its scale, and sens_root_state_species the species (0-based). A
    //   state that moves is stepped on as one whose columns move is.
    // sens_root_newton_steps: the Newton steps that were taken so. 0 where
    //   neither the state the solver stopped at nor its columns moved, or only
    //   the columns' rounding did: the state is then the solver's own. Otherwise concentrations,
    //   residual and sensitivity are those of the stepped state (a species the mask left out
    //   follows a law that holds it with the stepped ones).
    // sens_root_hold_shift: the same at the state that run ends at: how far
    //   the columns are from those of where a run ends. Not a number where the
    //   run could not be made. sens_root_hold_drift is the largest move of a
    //   species over the run, against the larger of its two values;
    //   sens_root_hold_steps and sens_root_hold_time are the steps the run
    //   took and the time it reached, which is short of max_time where it
    //   used up its steps (max_steps).
    // sens_root_growth_rate / sens_root_spectral_radius: the largest real part
    //   among the eigenvalues of that system at the returned state, and the
    //   largest eigenvalue in size (up to 512 unknowns, with the eigensolver of
    //   root_stability). Above 512, those of the species the state has at a
    //   zero, among themselves: whether one grows from next to nothing. Not a
    //   number, and 0, where none were taken.
    // sens_root_relaxation: the most of a column of dY_ss/dp that a run of
    //   max_time would leave unestablished, as a fraction of the column's
    //   largest entry (as above): the bound A⁻¹·column/max_time where that is
    //   small, and what a few implicit steps over max_time leave of the column
    //   where it is not. A column that is mostly left is that of a steady
    //   state no run of that length reaches.
    // sens_species_scale: what an entry for each species is small against
    //   (ss_species_scales): its own concentration, the larger of the returned
    //   and the corrected one. A species at a zero, one that the steady state
    //   has none of and nothing there makes, is taken over where it has been
    //   and the largest such among the species the Jacobian couples it to, no
    //   more than a conserved total it belongs to allows. Empty when no
    //   sensitivity was requested.
    // sens_mask_held_species / sens_mask_reader_species: a species the mask
    //   left out and no law gives, which is held where the solve left it, and
    //   a kept species whose rate reads it (0-based; -1 where there is none).
    //   The columns are then not those of the steady state.
    // sens_root_*_species / sens_root_*_param: the species (0-based) or the
    //   column (0-based, into sens_param_names) each of the above is read at;
    //   -1 where none.
    double sens_root_determinant_ratio = 1.0;
    double sens_root_pivot_share = 1.0;
    double sens_root_condition = 1.0;
    double sens_root_column_shift = 0.0;
    double sens_root_relaxation = 0.0;
    double sens_root_hold_drift = 0.0;
    double sens_root_hold_shift = 0.0;
    int sens_root_determinant_species = -1;
    int sens_root_pivot_species = -1;
    int sens_root_condition_species = -1;
    int sens_root_column_param = -1;
    int sens_root_relaxation_param = -1;
    int sens_root_hold_species = -1;
    int sens_root_hold_param = -1;
    std::vector<double> sens_species_scale; // one per species; empty with no sensitivities
    int sens_root_newton_steps = 0;
    double sens_root_state_shift = 0.0;
    int sens_root_state_species = -1;
    int sens_root_hold_steps = 0;
    double sens_root_hold_time = 0.0;
    double sens_root_growth_rate = std::numeric_limits<double>::quiet_NaN();
    double sens_root_spectral_radius = 0.0;
    int sens_mask_held_species = -1;
    int sens_mask_reader_species = -1;

    // ─── Whether a differenced Jacobian's step decides the answer (issue #1002) ───
    // Where sens_jacobian_source is "finite-difference", the columns are solved
    // again with the matrix that has the columns of species far below the
    // state's scale at their own step (fd_own_step_columns, in
    // bngsim/fd_jacobian.hpp). sens_fd_own_step_species are the species
    // (0-based) whose columns that changed; empty where none did, and then
    // there is nothing to compare. Where an entry of the two answers is
    // further apart than 1e-4 of itself (1e-10 of its column's largest, at
    // least), sens_fd_disagree_species and
    // sens_fd_disagree_param are the entry furthest apart (0-based species, and
    // column into sens_param_names; -1 where none is) and sens_fd_floored and
    // sens_fd_own_step its two values, the first being the one in
    // `sensitivity`.
    //
    // They are solved a third time with the matrix that has the columns of
    // those species, and of species at 0, at half the floored step, whole
    // (fd_half_step_columns): sens_fd_half_step_species are the species whose
    // columns were taken. The entry put on the result is the one furthest from
    // the floored answer by either, and sens_fd_half_step its value at half
    // the step. Where a matrix has no column taken, its value is the floored
    // one.
    std::vector<int> sens_fd_own_step_species;
    std::vector<int> sens_fd_half_step_species;
    int sens_fd_disagree_species = -1;
    int sens_fd_disagree_param = -1;
    double sens_fd_floored = 0.0;
    double sens_fd_own_step = 0.0;
    double sens_fd_half_step = 0.0;

    // ─── A state where a law changes branch (issue #1330) ───────────────────
    // Where J or ∂f/∂p was taken by dual numbers and the steady state sits
    // where a law changes branch (`if(X > c, …)` at X = c, abs(X) or max(X, 0)
    // at X = 0, a step of floor()), the derivative of the branch the state is
    // on is one of two one-sided ones (bngsim/dual.hpp). The columns are then
    // solved again with the matrices from each side. Where an entry of either
    // is further from the first than 1e-8 of itself (1e-10 of its column's
    // largest, at least), sens_tie_species and sens_tie_param are the entry
    // furthest apart (0-based species and column into sens_param_names; -1
    // where none is), sens_tie_value its value in `sensitivity`, and
    // sens_tie_above / sens_tie_below its values from the two sides (NaN where
    // a side has none). steady_state() refuses it: there is no derivative.
    // sens_tie_jump is set where the entry is refused because a law's value
    // jumps along that species there and the parameter moves the species, so
    // that the steady state crosses the jump (both sides may agree then).
    int sens_tie_species = -1;
    int sens_tie_param = -1;
    double sens_tie_value = 0.0;
    double sens_tie_above = 0.0;
    double sens_tie_below = 0.0;
    bool sens_tie_jump = false;
    // A state held on a jump: a Newton step from the state, to the root of the
    // branches its laws take, changes some law's branch (where the model has a
    // dual evaluation, however J was taken) and leaves a residual larger than
    // the one it started from (each over its species' terms, Σ|J_ij|·|y_j|,
    // at least 1e-9 of the largest species', and over 1e-14 of them), and the
    // branch moves the species whose residual grew most. The state is then
    // within the solver's tolerance of a jump in a law's value
    // that no root of its branch is beside: `f` jumps across 0 there, and the
    // state is held on the jump (2·k2·rint(X·1e12)/1e12·X, a staircase whose
    // steps are under the tolerance), where it does not move as the branch
    // would. sens_held_species is the species whose residual the step left
    // largest (0-based; -1 where none), and sens_held_before /
    // sens_held_after the largest residual before and after the step, each
    // over its terms. steady_state() refuses it.
    int sens_held_species = -1;
    double sens_held_before = 0.0;
    double sens_held_after = 0.0;

    // ─── Observable / function output sensitivities at steady state (GH #12) ───
    // The chain-rule projection of the species dY_ss/dp above onto the model's
    // observables and global functions, so a gradient consumer can read
    // d(observable)/dp and d(function)/dp directly instead of re-deriving the
    // output Jacobian:
    //   d(obs_j)/dp  = Σ_i (∂obs_j/∂x_i)·dY_ss_i/dp                (exact; linear groups)
    //   d(func_m)/dp = Σ_i (∂func_m/∂x_i)·dY_ss_i/dp + ∂func_m/∂p
    // The function total derivative carries BOTH the state-chain term and the
    // function's explicit parameter dependence (e.g. `k3/(K4+G)` w.r.t. k3). It
    // comes from the same compiled bngsim_codegen_output_sens evaluator the CVODES
    // forward-sensitivity path uses, and a function's row is NaN where that
    // evaluator declines (issue #1002) — see sens_output_source. IC-axis output
    // sensitivities are structurally zero at a stable steady state (∂x*/∂x(0)=0)
    // and are not stored. Both blocks are row-major (n_rows × n_sens_params) and
    // empty unless sensitivity was requested AND the solve converged; the
    // function block has one row per RAW function (declaration order, including
    // the auto-generated _rateLawN intermediates), which the pybind layer
    // filters to the user-facing set that Result.expression_names exposes.
    std::vector<std::string> observable_names;  // n_observables
    std::vector<std::string> function_names;    // n_functions (raw, incl _rateLawN)
    std::vector<double> observable_sensitivity; // (n_observables × n_sens_params)
    std::vector<double> function_sensitivity;   // (n_functions × n_sens_params)
    // For each raw function the compiled evaluator did not answer, the first
    // species (0-based) its value reads that has no dY_ss/dp row: one mask=
    // left out, or a rule target (whose row the Python layer fills from its
    // rule afterwards). -1 where it reads no such species, and for every row
    // the compiled evaluator answered; empty when function_sensitivity is.
    std::vector<int> function_sens_missing_species;
    // For each raw function, 1 where its row was left NaN because its
    // derivative by dual numbers depends on the side the state is approached
    // from (issue #1330; see sens_tie_species); else 0. Empty when
    // function_sensitivity is.
    std::vector<int> function_sens_tied;

    // ─── What the convergence test covered, and why it failed (issue #74) ─────
    // How many species entered ||f||₂/n — n_species unless
    // SteadyStateOptions::steady_state_mask restricted it. Lets a caller assert
    // the mask took effect instead of inferring it from a residual that moved.
    int n_residual_species = 0;

    // 0-based indices of the species the mask excluded, ascending; empty when
    // no mask was supplied. These are the species whose concentrations are
    // returned but which the convergence test does not measure, and whose
    // dY_ss/dp rows are NaN. Those a kept species reads are asked to be at
    // rest where a Newton root, the start or a "residual" stop is taken
    // (issue #1526).
    std::vector<int> excluded_species;

    // ─── Can the system rest on the returned root? (issue #78) ────────────────
    // The linear-stability verdict on the root a KINSOL polish returned, from the
    // eigenvalues of the Jacobian restricted to the species the polish solved
    // for: "stable" (every eigenvalue in the closed left half-plane),
    // "undetermined" (the certificate declined — too many unknowns for an O(n³)
    // spectrum, a Jacobian it could not factor, or an entirely zero one), or
    // "unstable". Empty when the result came from integration, which needs no
    // certificate: a trajectory cannot come to rest on an unstable equilibrium.
    //
    // "unstable" appears only when the caller's own initial condition was already
    // that root — there is then nowhere else to fall back to, and reporting it
    // beats returning it silently. Every burst-seeded polish that certifies
    // unstable is discarded and the solve keeps integrating; see
    // n_unstable_roots_rejected.
    std::string root_stability;

    // How many candidate Newton roots this solve rejected as unstable (issue
    // #78). Non-zero says the polish landed on a saddle the trajectory was
    // passing near — on a bistable model the seed-stability guard cannot catch
    // that, because near a separatrix the trajectory slows down and two
    // successively tighter bursts hand Newton the same seed. Explains a
    // method_used of "integration" from a method="newton" solve.
    int n_unstable_roots_rejected = 0;

    // The spectrum root_stability was read off (issue #523): the eigenvalues of
    // the Jacobian restricted to the species the polish solved for — one per
    // unknown, so n_species minus one per conservation law minus the masked
    // species, not n_species — sorted by descending real part with a conjugate
    // pair adjacent and its +imaginary member first. The full-system spectrum
    // is this plus one zero per conservation law. Filled whenever the
    // certificate computed a spectrum, whatever it then concluded; empty when it
    // did not run (an integration result) or declined before the eigensolver
    // (more than 512 unknowns, every species pinned, a solver failure), which is
    // every "undetermined" except the all-zero spectrum, reported as-is.
    std::vector<std::complex<double>> eigenvalues;

    // Names of the write-only accumulator species (pure sinks, see
    // NetworkModel::pure_sink_species) that were INCLUDED in the convergence
    // test and carry a non-negligible |f| at the returned state. Non-empty only
    // on a failed solve, and then it is the answer to "why": the residual has a
    // structural floor, not a slow tail, and no amount of extra max_time will
    // move it. Before issue #74 a model like this returned converged=false with
    // nothing at all to distinguish that from ordinary numerical trouble.
    std::vector<std::string> unconverged_pure_sinks;
};

// One fixed time-discontinuity crossing the integrator must land exactly on
// (issue #305), and the clock the condition that flips there reads.
//
// A condition can threshold literal simulation time, or a *counter* species —
// one fed by a zeroth-order reaction at rate 1, which is how a BNGL model makes
// time available to a rate law (issue #443). The two need different treatment
// at the stop and that is the whole reason this is a record rather than a bare
// time. A counter is integrated, so at the stop it reads a couple of parts in
// 1e14 BELOW the threshold it is defined as reaching there: the condition is
// still false, the run restarts on the branch that just ended, and the jump
// lands inside the first step after a restart with no history — the one place
// the stop time exists to prevent it. Landing the counter on its threshold
// first is issue #82's fix, and run() applies it here through the same
// `land_clock_on_threshold` the issue #48 sensitivity jump uses.
struct CrossingStop {
    double t_star = 0.0;
    // 0-based species index of the counter clock, or -1 for literal simulation
    // `time` — the same encoding SwitchTimeSens::clock_species_idx0 uses.
    int clock_species_idx0 = -1;
    // What the counter reads at t_star. Unused when clock_species_idx0 < 0.
    double threshold = 0.0;
    // Whether the integrator is restarted here. It is where the right-hand
    // side jumps: the history behind the stop belongs to the branch that ended.
    // Where it only bends (a breakpoint of a `linear` table function, issue
    // #709) the step is made to end on the stop and the run goes on from its
    // history, which costs a step where a restart costs half a dozen.
    bool restart = true;
};

// ─── Stop conditions asked during the run (issue #2018) ──────────────────────
// Asked after each row a run records, with the row's index in the run's grid,
// its time, the state the row holds (every state entry, in the model's order)
// and its observables; true ends the run there, with that row its last. At a
// root of a StopRoot, `at_root` is true, the state and observables are those
// at the root, and the row is the one the run was integrating toward; true
// then makes the root's time that row's, and the run ends there. A condition
// used to be read off the whole result after the run, so a run that failed
// after the condition was met failed, and a long span was paid for in full.
using StopCheck = std::function<bool(int row, double t, const double *state, int n_state,
                                     const double *observables, int n_observables, bool at_root)>;

// One instruction of a StopRoot's program, a stack machine over the run's
// state: a number, an observable, a state entry or the time pushed, or the two
// (one, for Neg) on top replaced by what the operation gives.
struct StopRootOp {
    enum Kind : int {
        Const = 0,
        Observable = 1, // index: the observable's 0-based index
        Species = 2,    // index: the state entry's 0-based index
        Time = 3,
        Add = 4,
        Sub = 5,
        Mul = 6,
        Div = 7,
        Pow = 8,
        Neg = 9,
    };
    int kind = Const;
    int index = 0;
    double value = 0.0;
};

// g(t, x) for a stop condition `lhs > rhs` (or <, >=, <=, or a number read as
// met where it is > 0): lhs - rhs, whose sign changes where the condition
// turns. The ODE run finds it as a root, as it finds an event's trigger, and
// asks StopCheck at it; the condition decides, the root only says where.
//
// at_zero is what a g of exactly 0 reads as: a number too small to be any
// other g, on the side the condition is on at equality (`>`: not met, `>=`:
// met). CVODE then sees g change sign exactly where the condition does, and
// returns the root where it already holds; and it never sees a g parked at 0,
// which it refuses to go on from ("root found at and very near t") where a
// conserved total is compared with its own value. 0 reads 0 as 0.
//
// holds is the sign g has where the condition holds: +1 for `>`, `>=` and a
// number, -1 for `<` and `<=`. The held engine looks for where one starts to hold.
struct StopRoot {
    std::vector<StopRootOp> program;
    double at_zero = 0.0;
    double holds = 1.0;
};

// One instruction of a PoleGuard's program (issue #1339): a stack machine over
// the state, as StopRootOp's is, that also reads a parameter's current value
// and a few functions. Python compiles the programs (bngsim._pole_guards).
struct PoleGuardOp {
    enum Kind : int {
        Const = 0,
        Observable = 1, // index: the observable's 0-based index
        Species = 2,    // index: the state entry's 0-based index
        Param = 3,      // index: the parameter's 0-based index, read as it is now
        Add = 4,
        Sub = 5,
        Mul = 6,
        Div = 7,
        Pow = 8,
        Neg = 9,
        Exp = 10,
        Log = 11,
        Sqrt = 12,
        Abs = 13,
        Min = 14,
        Max = 15,
        Time = 16, // the run's time, where the state is read
        Sin = 17,
        Cos = 18,
        // What an if() in a rate law turns on, for a quotient in one of its
        // branches (issue #2248). Each takes two operands, as Add does.
        Gt = 19,   // 1 where the first is above the second, else 0
        Ge = 20,   // 1 where the first is at or above the second, else 0
        Gate = 21, // the second where the first is not 0, else 0, whatever the second is
    };
    int kind = Const;
    int index = 0;
    double value = 0.0;
};

// A quotient N/D of the right-hand side whose denominator reads the state
// (issue #1339). Where D changes sign between two states of a run and a rate
// that reads the quotient grows without bound where D is 0 between them, the
// run stepped across a pole, where the solution ends, and is refused. `rates`:
// the rate of each reaction or rate rule that reads it, an empty program for
// one that is no program (where N is then read in its place). `owner` (the
// function it is in, as the message names it: "'R1'", "the rate rule for
// 'X'"), `text` and `denominator_text` are for the refusal's message.
struct PoleGuard {
    std::vector<PoleGuardOp> numerator;
    std::vector<PoleGuardOp> denominator;
    std::string owner;
    std::string text;
    std::string denominator_text;
    std::vector<std::vector<PoleGuardOp>> rates;
};

// ─── Solver options ──────────────────────────────────────────────────────────
struct SolverOptions {
    double rtol = 1e-8;         // relative tolerance
    double atol = 1e-8;         // absolute tolerance
    int max_steps = 20000;      // max internal steps per output point
    double max_step_size = 0.0; // 0 = no limit

    // ─── Fixed time-discontinuity crossings to land on (issue #305) ──────────
    // Model times at which a time-dependent `piecewise`/`if()` branch flips,
    // for crossings whose time is a constant of the run. Sorted ascending by
    // the Python layer (bngsim._switch_sensitivity.fixed_crossing_stops), and
    // empty for every model that registers no GH #72 discontinuity trigger —
    // which leaves that model's stepping untouched.
    //
    // These are STEPPING aids, not gradient terms, and that is the whole reason
    // they are separate from SensitivityOptions::switch_times: a crossing no
    // fitted parameter moves contributes a ∂t*/∂p of exactly 0 and needs no
    // jump, but it still has to be *reached*.
    //
    // Reaching it is not something the GH #72 root can do on its own. CVODE
    // tests for a root only on a step it ACCEPTS, and at a large enough jump
    // the error test rejects every step that contains the crossing: h shrinks,
    // the accepted steps land short, t creeps to the last double below t*, and
    // from there every h that would carry it across is under one ulp, so
    // t + h == t and the run dies with the issue #54 stall error. g is never
    // evaluated at any t ≥ t*, so the registered root never fires — not once.
    // Measured on Weber_BMC2015 (a `piecewise` on `(time - PdBu_time) < 0`,
    // PdBu_time = 24 fixed): 6 of 100 box-sampled parameter points, every one
    // wedged at nextafter(24, -inf), with 0 root returns and half of 20,000
    // steps rejected. Registration is necessary; reachability is the other
    // half, and CVodeSetStopTime is what supplies it — the same mechanism
    // issue #48 uses for a crossing that a fitted parameter moves.
    std::vector<CrossingStop> crossing_stops;
    // The same crossings before the ones on one instant are merged to a single
    // stop: one entry per (time, clock, threshold), sorted by time. The loop
    // stops once at an instant; the event jump asks each fixed switch on it
    // for its own jump (issue #767), and two counters crossing their
    // thresholds together are two. Empty falls back to crossing_stops.
    std::vector<CrossingStop> crossing_probes;

    // ─── Per-species absolute tolerance (issue #196) ─────────────────────────
    // Empty (the default) leaves the scalar `atol` above on CVodeSStolerances,
    // so every call that does not set this is bit-for-bit unchanged. Non-empty
    // routes the state solve to CVodeSVtolerances with this vector instead.
    //
    // A scalar atol is one number asked to mean the same thing for every state.
    // On a model whose species span decades that is not a tolerance, it is a
    // choice of which end to resolve: the value the smallest species needs
    // makes the model unintegrable, and the value the model integrates at
    // leaves the smallest species below the noise floor. There is no scalar
    // that satisfies both, which is why the answer is a vector.
    //
    // The contract is exact and unforgiving on purpose: `n_species` entries,
    // ordered like NetworkModel::species() (== Model.species_names), each
    // finite and >= 0. A length mismatch is an error, never a broadcast — a
    // silently recycled tolerance would mean a different species than the
    // caller wrote down.
    //
    // Scalar-shaped consumers of `atol` keep reading the scalar: the
    // steady_state early-stop cutoff (which is a norm over all species, so it
    // has no per-species reading) and nothing else. The two per-species
    // readers — the GH #95 event chatter floor and the GH #214 sensitivity
    // atolS — read this vector when it is set.
    std::vector<double> atol_vec;

    // ─── Tracking absolute tolerance (issue #213) ────────────────────────────
    // How many decades below its own entry in `atol_vec` a species keeps being
    // resolved relatively. 0 (the default) is off and leaves the vector above
    // exactly as #196 set it; anything > 0 routes the state solve to
    // CVodeWFtolerances with the AtolTracking rule in bngsim/atol_vector.hpp:
    //
    //     atol_i(y) = clamp(rtol·|y_i|, atol_vec[i]·10^-decades, atol_vec[i])
    //
    // A vector is a statement about which species; this is the statement about
    // WHEN. A tolerance built from initial values is one number for that
    // species for the whole run, so a species that starts at order one and
    // decays to something tiny drops below its own atol partway through and
    // stops being error-controlled from there on — the #196 failure reached
    // through time rather than through the species list.
    //
    // Requires a non-empty `atol_vec` whose every entry is strictly > 0: the
    // vector is the ceiling being tracked below, and a zero ceiling scales to
    // a zero floor (an infinite error weight at a species sitting at zero).
    // Both are rejected at setup rather than at the first failed step.
    double atol_track_decades = 0.0;

    // Jacobian strategy for ODE solver:
    //   "auto"       — analytical if available, else finite-difference (default)
    //   "analytical" — force analytical Jacobian (error if not available)
    //   "fd"         — force finite-difference Jacobian (baseline)
    //   "jax"        — JAX AD Jacobian via Python callback
    std::string jacobian = "auto";

    // Force the dense direct linear solver even when the model would otherwise
    // auto-select sparse KLU (GH #102). The Jacobian *strategy* (analytical /
    // fd / jax above) is orthogonal to the linear-solver *kind* (dense vs
    // sparse): this only overrides the latter. Default false keeps the
    // auto-selection (SPARSE_THRESHOLD / SPARSE_DENSITY_MAX, then the LU-fill
    // test — route_to_sparse_linear_solver in bngsim/sparse_jacobian.hpp). Set
    // true to benchmark the dense path against KLU on the same model; has no
    // effect in a build without KLU (already always dense).
    bool force_dense_linear_solver = false;

    // Force sparse KLU even when the model is below the size threshold or above
    // the density ceiling that the auto rule uses (GH #29). The mirror image of
    // force_dense_linear_solver above: that flag can only push the decision
    // toward dense, so without this one the auto rule cannot be measured
    // against its own alternative on the models it sends to dense. Bypasses
    // only the SPARSE_THRESHOLD / SPARSE_DENSITY_MAX gates and the LU-fill test
    // (so it keeps on KLU a model whose factor fill would move it off) — the hard
    // requirements (KLU compiled in, non-empty sparsity pattern, non-JAX
    // Jacobian) still hold, so this is a no-op in a build without KLU. Setting
    // it together with force_dense_linear_solver is an error, not a precedence
    // question; CvodeSimulator::run() rejects the pair.
    bool force_sparse_linear_solver = false;

    // The ordering KLU factors the Newton matrix in, for this run alone (issue
    // #2306): "amd", "colamd" or "natural", in any case. Empty leaves it to
    // BNGSIM_KLU_ORDERING, and to AMD where that is unset (klu_ordering.hpp).
    // Read only where the solver is KLU; any other name is an error there.
    std::string klu_ordering;

    // This run continues the trajectory the previous run on the same simulator
    // left off (Simulator.run_until, and so ReactionKernel.advance), rather than
    // starting an independent one. The warm path then keeps the GH #132 adaptive
    // factorization count instead of restarting it: the gate asks whether an
    // *integration* is factorization-bound, and a coupling loop is one
    // integration cut into many short runs, each of which alone would stay under
    // BNGSIM_LAPACK_DENSE_K forever. An independent run still restarts it, so a
    // short run is not pushed onto the BLAS factor by a long one before it.
    bool continues_trajectory = false;

    // The caller retries this run if it fails (issue #2276): Simulator.run's
    // jacobian="auto" attempt on the analytical Jacobian, which GH #176 makes
    // again on a difference quotient. SUNDIALS' own error lines for it are then
    // dropped, as the caller raises the failure or says it retried; without
    // this, a batch whose every row retries printed an [ERROR] line per row.
    bool quiet_solver_errors = false;

    // Whether each output row evaluates and records the observables, and the
    // functions (issue #2164). Simulator.run(record="species") clears each where
    // nothing after the run reads it. The warm path then evaluates only what is
    // asked, and still evaluates a row's functions where the run itself reads
    // them: an assignment rule's species, or a stop condition. The cold path
    // records every row as before, and the Python layer drops the two blocks.
    bool record_observables = true;
    bool record_functions = true;

    // Whether a sensitivity run computes and holds the sensitivities of the
    // observables, and of the functions (issue #2553): each block is as large
    // as the species' own where the model has as many of them as species.
    // Simulator.run(record="species") clears each where no reported species is
    // read from it. Every engine that runs sensitivities follows these.
    bool output_sens_observables = true;
    bool output_sens_functions = true;

    // JAX AD Jacobian callback.
    // If set, CVODE calls this function to fill the dense Jacobian matrix.
    // Signature: fn(t, y_ptr, jac_col_major_ptr, n_species)
    // The callback fills jac_col_major_ptr with the N×N Jacobian in
    // column-major order (matching SUNDenseMatrix layout).
    // Set from Python via pybind11. Only used when jacobian="jax".
    std::function<void(double, const double *, double *, int)> jax_jac_fn;

    // Code-generated RHS shared library path.
    // If non-empty, dlopen() this .so and use its bngsim_codegen_rhs function
    // instead of the ExprTk-based compute_derivs(). Parameters are read from
    // a runtime array (not baked as literals), so the .so is compiled once per
    // model structure and reused across all parameter evaluations.
    std::string codegen_so_path;

    // Code-generated RHS C source for the in-process MIR micro-JIT (GH #78).
    // If non-empty (and bngsim was built with BNGSIM_ENABLE_MIR), this is the
    // SAME C source the codegen emits for codegen_so_path, but JIT-compiled
    // in-process via c2mir + MIR_gen (~1-2 ms) instead of `cc -O3` + dlopen
    // (~80 ms-seconds). The resulting bngsim_codegen_rhs (and optional sens/jac)
    // plug into the identical CVODE callback seam as the dlopen path. Mutually
    // exclusive with codegen_so_path in practice; if both are set, the JIT
    // source wins.
    std::string codegen_c_source;

    // Forward sensitivity analysis via CVODES.
    // When sensitivity.param_names is non-empty, CVODES computes dY/dp
    // alongside the ODE integration. Default: empty (no sensitivities).
    SensitivityOptions sensitivity;

    // Wall-clock timeout in seconds. 0 (default) disables timeout. When > 0
    // the integration loop checks elapsed wall-clock time at each outer step
    // and at each pending-event sub-step; exceeding the limit throws
    // `bngsim::TimeoutError`. Partial results are not currently salvaged from
    // a timed-out integration.
    double timeout_seconds = 0.0;

    // Steady-state early-termination (BNG2.pl ``simulate({steady_state=>1})``
    // parity). When true, the CVODE simulator checks ||f(t,y)||_2 / n_species
    // at each output point AFTER recording it; once that norm falls below
    // ``steady_state_tol`` the integration stops and the Result is truncated
    // to only the rows actually integrated. Matches run_network -c semantics
    // (Network3 network.cpp uses NORM(derivs, n)/n < atol as the criterion).
    bool steady_state = false;
    // Tolerance for the ``steady_state`` check above. <= 0 means "use atol",
    // matching BNG2.pl which reuses its integration atol as the dx/dt cutoff.
    double steady_state_tol = 0.0;

    // Pre-equilibration / carry-over output sensitivities (GH #210). When true
    // AND the model's species state was carried over from a prior run (a
    // two-phase pre-equilibration: equilibrate-unmeasured then perturb-and-
    // measure, no reset between phases — ADR-0052), this run seeds the forward-
    // sensitivity initial conditions yS(0) from the prior phase's final
    // sensitivity matrix dx/dθ (NetworkModel::pending_sens_seed()) instead of
    // the fresh-start seed (0 for parameter columns + the IC-parameter identity).
    // That makes the measurement phase's dx/dθ correct across the boundary: the
    // phase-2 IC is the phase-1 steady state x_ss(θ), so ∂x(0)/∂θ = dx_ss/dθ,
    // not zero. Without this flag, requesting sensitivities on a carried-over
    // state RAISES (no silent wrong derivatives) — see cvode_simulator.cpp.
    // Default false (fresh-start seeding, unchanged behavior).
    bool carry_sensitivities = false;

    // Seed for random tie-breaking among simultaneous equal-priority events
    // (GH #242). SBML L3v2 §4.11.6: when several events fire at the same instant
    // with equal priority, one is chosen at random each round. bngsim implements
    // this with a per-run std::mt19937_64 seeded here (see the event-firing
    // drain in cvode_simulator.cpp). The RNG is consumed ONLY at a genuine
    // equal-priority tie, so every model without such ties is byte-identical
    // regardless of the seed, and a model WITH ties is fully reproducible for a
    // fixed seed (the PyBNF-fitting requirement). The ODE path is otherwise
    // deterministic and has no other use for this. A fixed default keeps the
    // suite / any fit reproducible out of the box; callers that want an
    // independent random realization pass their own seed.
    uint64_t event_seed = 0x9E3779B97F4A7C15ULL;

    // Stop conditions asked during the run (issue #2018; see StopCheck). Empty
    // and unset by default, which leaves a run as it was.
    StopCheck stop_check;
    std::vector<StopRoot> stop_roots;
};

// ─── Time specification ──────────────────────────────────────────────────────
struct TimeSpec {
    double t_start = 0.0;
    double t_end = 100.0;
    int n_points = 101; // number of output points (including t_start)

    // Optional explicit output times. When non-empty, overrides the uniform
    // spacing derived from {t_start, t_end, n_points}. Must be sorted
    // ascending with at least 3 elements.
    std::vector<double> sample_times;

    // Resolve output times: returns sample_times if non-empty, otherwise
    // computes uniform spacing from t_start/t_end/n_points.
    std::vector<double> output_times() const {
        if (!sample_times.empty()) {
            return sample_times;
        }
        std::vector<double> t_out(n_points);
        double dt = (n_points > 1) ? (t_end - t_start) / (n_points - 1) : 0.0;
        for (int i = 0; i < n_points; ++i) {
            t_out[i] = t_start + i * dt;
        }
        // The last point is t_end itself, as np.linspace makes it: the state a
        // run writes back is t_end's, and a run that continues it starts from
        // the last time reported (issue #693), which t_start + (n-1)·dt can
        // miss by an ulp (0 + 73·0.1 = 7.300000000000001).
        if (n_points > 1)
            t_out.back() = t_end;
        return t_out;
    }

    // Effective number of output points.
    int effective_n_points() const {
        return sample_times.empty() ? n_points : static_cast<int>(sample_times.size());
    }

    // Refuse a schedule no backend can walk (issues #1504, #1523), naming
    // `where`. Every backend records its first row unconditionally, so a grid
    // with no points runs off an empty t_out: CvodeSimulator::run read the ends
    // of one and died on a null pointer. A time that is not finite is a target
    // no backend reaches: CVODE spun inside a single CVode call, where the
    // wall-clock budget is never checked, SSA ran until the budget or for ever,
    // and a NaN came back as a row labelled t = nan. The Python layer refuses
    // both before a run; this keeps a direct core caller from reaching either.
    // Throws std::invalid_argument (ValueError in Python).
    void require_walkable(const char *where) const {
        auto fmt = [](double t) {
            char buf[32];
            std::snprintf(buf, sizeof buf, "%.17g", t);
            return std::string(buf);
        };
        if (effective_n_points() < 1) {
            throw std::invalid_argument(std::string(where) +
                                        ": the output grid has no points (n_points = " +
                                        std::to_string(effective_n_points()) + ")");
        }
        if (!std::isfinite(t_start) || !std::isfinite(t_end)) {
            throw std::invalid_argument(std::string(where) +
                                        ": t_start and t_end must be finite, got " + fmt(t_start) +
                                        " and " + fmt(t_end));
        }
        for (double t : sample_times) {
            if (!std::isfinite(t)) {
                throw std::invalid_argument(std::string(where) +
                                            ": sample_times must all be finite, got " + fmt(t));
            }
        }
    }
};

// Where a run that keeps its own clock starts it (issue #1059, for SSA and PSA;
// whether an ODE run of a model that reads no clock is moved, issue #1681, and
// see ode_elapsed_clock_origin below for where it starts). At the end of the run nearer 0,
// t_start or (for a run at negative times) t_end: counted from there the run's
// own time is nowhere coarser than the absolute one. Counted from a far negative
// t_start, the half of a run toward 0 was, and lost its waiting times as a far
// start had (z = -289 at -2 to 0 from -1e12). That end is rounded toward 0 to a
// multiple of an ulp at the run's far end, so every time x in the run is on the
// run's clock exactly, x - origin, and origin + (x - origin) is x: from t_start
// itself, a row past 2*t_start was read an ulp from the time it reported. A run
// across 0 keeps 0, as does one whose near end is within 2^20, where the doubles
// are 1.2e-10 apart: every such run is the one it always was.
inline double elapsed_clock_origin(const TimeSpec &times) {
    constexpr double kElapsedFrom = 1048576.0; // 2^20
    // (Not `near` and `far`: <windows.h> defines both as empty macros.)
    const double t_near = times.t_start >= 0.0 ? times.t_start
                          : times.t_end <= 0.0 ? times.t_end
                                               : 0.0;
    if (!(std::fabs(t_near) >= kElapsedFrom) || !std::isfinite(times.t_start) ||
        !std::isfinite(times.t_end))
        return 0.0;
    const double t_far = std::max(std::fabs(times.t_start), std::fabs(times.t_end));
    const double ulp = std::nextafter(t_far, std::numeric_limits<double>::infinity()) - t_far;
    return t_near - std::fmod(t_near, ulp);
}

// Where an ODE run of a model that reads no clock starts its own clock (issue
// #1681): moved exactly when elapsed_clock_origin moves a run, and from its
// start where that leaves every time in it exact, as elapsed_clock_origin's
// near end does for a run above 0. Below 0 that is a run that starts no more
// than twice as far from 0 as it ends (2 t_end <= t_start < t_end): every time
// x in it is within a factor 2 of t_start, so x - t_start is exact, and t_start
// is on its own spacing. Such a run is the run from 0, but for where its
// crossing stops land (see CvodeSimulator::run). An ODE run takes its
// finest steps at its start, and counted from its end it took them where the
// doubles were a span from 0: a run to -1e17 from 2^46 before it put a
// crossing 2.5 after its start on doubles 2^-6 apart, and dX/dsigma came back
// -0.685 for -0.164 with no error. A run below 0 that starts farther out is
// counted from its end, as elapsed_clock_origin has it: from its start, the
// times near its end need not all be exact. No one origin is fine at both
// ends of a long run, so a switch late in one counted from its start is taken
// where the doubles are coarse, as in a run from 0.
inline double ode_elapsed_clock_origin(const TimeSpec &times) {
    const double near_end = elapsed_clock_origin(times);
    // (Where 2 t_end overflows it is -inf, and the run starts within twice it.)
    if (near_end == 0.0 || times.t_start >= 0.0 || times.t_start < 2.0 * times.t_end)
        return near_end;
    return times.t_start;
}

// A seed species a network-free engine was started with at a whole count
// because its amount was not one (issue #1954): the species' BNGL pattern (its
// XML id where it has no name), the amount, the count, rounded half-up, and
// whether the amount was set by the caller (`set_species_amounts`) and is not
// the XML's, which is the one the engine run on its own reads.
struct RoundedSeedAmount {
    std::string species;
    double amount = 0.0;
    double count = 0.0;
    bool set_by_caller = false;
};

} // namespace bngsim
