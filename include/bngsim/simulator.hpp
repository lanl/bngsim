// bngsim/include/bngsim/simulator.hpp — Simulator interfaces (ODE + SSA)
//
// CvodeSimulator wraps SUNDIALS v7 CVODE.
// SsaSimulator implements Gillespie's direct method.

#pragma once

#include "bngsim/held.hpp"
#include "bngsim/model.hpp"
#include "bngsim/result.hpp"
#include "bngsim/types.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace bngsim {

// A run far from t = 0 is integrated on its own clock, which starts at the origin
// ode_elapsed_clock_origin gives. This moves its times there, its rows written out as sample
// times. It returns the origins it moved them by, one after the other (none for a run it leaves
// as it is), and moved_back() gives a time of that clock on the clock that was asked for.
std::vector<double> onto_own_clock(TimeSpec &times);
double moved_back(double t, const std::vector<double> &origins);
// A failure's message with a note, where it names a time, that says what to add to it.
std::string on_the_runs_clock(const std::string &what, double origin);

// ─── CVODE ODE Simulator ─────────────────────────────────────────────────────
//
// Uses BDF method with Newton iteration (correct for stiff biochemical systems).
// Auto-selects dense (N<50) or sparse (KLU, N≥50) direct solver based on
// model size. Jacobian sparsity pattern is computed at load time from the
// stoichiometry matrix (CSC format for SUNDIALS/KLU).
// SUNDIALS v7 SUNContext for per-instance re-entrancy.
class CvodeSimulator {
  public:
    explicit CvodeSimulator(NetworkModel &model);
    ~CvodeSimulator();

    // Non-copyable, non-movable (owns SUNDIALS resources)
    CvodeSimulator(const CvodeSimulator &) = delete;
    CvodeSimulator &operator=(const CvodeSimulator &) = delete;

    // Run simulation, return results
    Result run(const TimeSpec &times, const SolverOptions &opts = {});

    // A run on the held engine (issue #2052): the model is a held copy
    // (NetworkModel::held_copy), integrated between the instants of `plan`,
    // where its branch slots flip and the run restarts. Its own loop
    // (src/held_engine.cpp), not a mode of run(); see
    // docs/development/held-engine.md.
    Result run_held(const TimeSpec &times, const SolverOptions &opts, const HeldPlan &plan);

    // find_steady_state() on the held engine (issue #2058), of a held copy: the march to the steady
    // state is a held run, and Newton's method is taken on the branches the state is on.
    // `plan_from` gives the plan of a run from a state, on a clock that starts at 0, to a time.
    using HeldPlanFrom =
        std::function<std::shared_ptr<const HeldPlan>(const std::vector<double> &, double)>;
    SteadyStateResult steady_state_held(const SteadyStateOptions &opts,
                                        const HeldPlanFrom &plan_from);

    // Solver configuration
    void set_tolerances(double rtol, double atol);
    // Per-species absolute tolerances (issue #196). `atol` must hold exactly
    // model.n_species() entries, ordered like NetworkModel::species(), each
    // finite and >= 0; a length mismatch throws here rather than at the next
    // run(). An empty vector clears the per-species tolerance and returns the
    // simulator to the scalar overload above (which also clears it).
    //
    // A run whose SolverOptions carries its own atol_vec uses that one. A run
    // whose SolverOptions carries only a scalar does NOT override this — an
    // empty opts.atol_vec means "this run says nothing about a per-species
    // tolerance", exactly as opts.atol <= 0 means it says nothing about the
    // scalar. Call this with an empty vector to actually clear it.
    void set_tolerances(double rtol, const std::vector<double> &atol);
    void set_max_steps(int max_steps);

    // The steps the last run() took where t + h == t, the first row it
    // recorded after one (-1 for none), and the spacing of the doubles there,
    // as SolverStats::n_roundoff_steps, roundoff_first_row and
    // roundoff_spacing hold them (issue #1837): kept for a run that raised,
    // whose Result is never returned.
    std::tuple<long, int, double> last_run_roundoff_steps() const;

    // What the non-finite retry put back on the trajectory the last run that
    // returned left, one mark per species, for a run that continues it (issue
    // #1826), and its setter: a Simulator that rebuilds this object on the
    // same trajectory (intervene, restore) hands the marks on.
    std::vector<char> trajectory_clamp_kept() const;
    void set_trajectory_clamp_kept(std::vector<char> kept);

    // The next run factorizes its Newton matrix from the beginning, as a new
    // simulator's first run does. Without it a run on the sparse solver starts
    // from the pivot order the last one ended on, and differs from a new
    // simulator's in its last digits: a batch row's then turned on the rows its
    // worker ran before it (issue #2489).
    void forget_pivot_order();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ─── SSA Simulator ───────────────────────────────────────────────────────────
//
// Gillespie's direct method with dependency graph + 4-ary sum tree.
// Dependency graph: O(k) propensity updates per step (k ≈ 5–20).
// Sum tree: O(log N) reaction selection, drift-free (issue #713).
// Per-instance RNG (std::mt19937_64). Deterministic seeding.
//
// When poplevel > 0, uses the Partial Scaling Algorithm (PSA) of
// Lin, Feng, Hlavacek, J. Chem. Phys. 150, 244101 (2019):
//   - N_min^r = min population among REACTANT species only (Eq. 14)
//   - Per-reaction scaling factor λ_r = 1/max(1, ⌊N_min^r / N_c⌋)
//   - Propensities scaled down by λ_r
//   - Stoichiometric coefficients scaled up by 1/λ_r
//   - N_c = poplevel (critical population size)
class SsaSimulator {
  public:
    explicit SsaSimulator(NetworkModel &model);
    ~SsaSimulator();

    // Non-copyable
    SsaSimulator(const SsaSimulator &) = delete;
    SsaSimulator &operator=(const SsaSimulator &) = delete;

    // Run exact SSA simulation with deterministic seed.
    // `timeout_seconds <= 0` (default) disables the wall-clock budget; a
    // positive value causes the loop to throw `bngsim::TimeoutError` once
    // elapsed time exceeds the limit.
    //
    // `stop` (issue #2018), when set, is asked at each row the run records,
    // with the row as the result holds it; where it holds, the run ends
    // there: the result is cut after that row and the model is left at its
    // state and time.
    //
    // `max_sim_steps` (issue #2352), when set, caps the reactions the run
    // fires, counted from its start, as run_network's -M does. The run that
    // reaches it ends at that firing: the rows at the grid's times before it
    // are those of the run without the cap (same seed, same draws), one more
    // row follows at the firing's time with the state after it (and after the
    // events it triggers at that time), the result is cut there, its
    // ssa_diagnostics().ended_by reads "max_sim_steps", and the model is left
    // at that state and time. An event or a rate rule is not a firing. Not
    // set, nothing changes. A value below 1 is refused, and so is a cap given
    // together with `stop` (std::invalid_argument).
    //
    // `stop_if` (issue #2352), when set, is a condition the run ends at, as
    // run_network's --stop_cond: an expression written as a function body of
    // the model is, over its observables, parameters, functions and time().
    // It holds where its value is not zero, a NaN included. It is asked once
    // before the first firing and then after each firing (in PSA a scaled
    // firing), once the events the firing raised at its time have run, and
    // not between firings: an event or a rate rule is not a firing. Where it
    // holds before the first firing the run ends at its start and the result
    // is its first row; where it holds after a firing the run ends there as
    // at a cap, with one more row at the firing's time. ssa_diagnostics()
    // .ended_by reads "stop_if" (also where the same firing reaches the cap),
    // and the model is left at that state and time. Asking draws nothing: with
    // the same seed the rows before the end are those of the run without it.
    // A blank text, one that does not compile, and one given together with
    // `stop` are refused (std::invalid_argument).
    //
    // `output_step_interval` (issue #2352), when set to N, has the run write
    // a row every N firings, counted from its start, as run_network's -I: at
    // the N-th, the 2N-th, ... firing, a row at that firing's time with the
    // state after it (and after the events it triggers at that time), among
    // the rows at the grid's times, in time order (a firing whose time
    // rounds onto a grid time shares that time with the grid's row).
    // In PSA a firing is a scaled firing; an event or a rate rule is not one.
    // The firing a cap or a stop_if ends the run at has the one row that end
    // gives it. A firing past the grid's last row writes none. Writing a row
    // draws nothing and moves nothing a later draw reads: with the same seed
    // the rows at the grid's times are those of the run without it.
    // ssa_diagnostics().n_output_step_rows counts the rows. Not set, nothing
    // changes. A value below 1 is refused, and so is one given together with
    // `stop` (std::invalid_argument); rows past what a result can index are
    // refused where they are reached (std::length_error).
    Result run(const TimeSpec &times, uint64_t seed = 42, double timeout_seconds = 0.0,
               const StopCheck &stop = StopCheck(),
               std::optional<std::int64_t> max_sim_steps = std::nullopt,
               const std::optional<std::string> &stop_if = std::nullopt,
               std::optional<std::int64_t> output_step_interval = std::nullopt);

    // Refuse (std::invalid_argument) a `stop_if` that run() would refuse for
    // its text, before a caller prepares a run with it.
    void check_stop_if(const std::string &stop_if);

    // Run PSA (Partial Scaling Algorithm) simulation.
    // poplevel = N_c, the critical population size (must be > 1).
    // Lin, Feng, Hlavacek, J. Chem. Phys. 150, 244101 (2019).
    // `max_sim_steps`, `stop_if` and `output_step_interval` as for run(); a
    // firing is a scaled firing (one leap).
    Result run_psa(const TimeSpec &times, uint64_t seed, double poplevel,
                   double timeout_seconds = 0.0, const StopCheck &stop = StopCheck(),
                   std::optional<std::int64_t> max_sim_steps = std::nullopt,
                   const std::optional<std::string> &stop_if = std::nullopt,
                   std::optional<std::int64_t> output_step_interval = std::nullopt);

    // GH #190 — supply the path to a cc-compiled value-specialized propensity
    // .so (symbol bngsim_ssa_propensities), produced by the Python codegen
    // layer. When set and the model is recompute-all eligible (pure mass-action
    // exact SSA, no events, small reaction count), the run takes the RR-style
    // recompute-all + flat-scan loop by default — no MIR required. A no-op for
    // ineligible models (PSA, events, functional/rate-rule rates, large nr),
    // which keep the incremental sum-tree path. Empty string clears it.
    void set_propensity_library(const std::string &so_path);

    // Issue #1213: whether the caller allows compiled propensities. false is
    // the caller's codegen=False, and acts as BNGSIM_SSA_NO_CODEGEN does: the
    // run takes the interpreted path, including on a MIR build with no cc
    // library, where the default otherwise JITs the propensities in-process.
    void set_codegen(bool enabled);

    // Issue #719: times at which a time-dependent rate may jump (an if() of
    // time, a table function's breakpoint). The continuous loop never steps
    // across one, so a jump is not smeared by the quadrature and a pulse that
    // is narrower than a step is not stepped over. Applies to every later run;
    // an empty list clears it. Unsorted and repeated times are accepted.
    void set_breakpoints(const std::vector<double> &times);

    // Functions, by name, that read the clock only inside conditions whose
    // crossings are breakpoints, so are constant between them. A rate that reads
    // the clock only through these is held constant and re-read at each
    // breakpoint instead of being integrated. An empty list clears it.
    void set_piecewise_constant_functions(const std::vector<std::string> &names);

    // Events, by index, whose trigger's own text reads the clock only inside
    // comparisons of the clock with a threshold that reads none. One that also
    // reads no state, and the clock nowhere else, changes only where the clock
    // passes a threshold: the loop reads it ahead and not before every firing
    // (issue #2369). An empty list clears it.
    //
    // `stops`: every time one of their conditions changes, as the caller
    // resolved them and before any two are folded into one. The breakpoints
    // fold two changes a few doubles apart onto the later, and a trigger true
    // only between them would be read false at that one and half way to it.
    // The reading ahead stops at each of these as it does at a breakpoint.
    //
    // `placed`: those of `events` whose every threshold is itself one of the
    // `stops`, to within rounding of the time, and not a time that stands for
    // it. Where every trigger read ahead is one, the reading goes as far as the
    // next stop. Elsewhere it goes no further than a thousandth of the run.
    void set_piecewise_constant_triggers(const std::vector<int> &events,
                                         const std::vector<double> &stops = {},
                                         const std::vector<int> &placed = {});
    // The events whose trigger the last run read ahead so, if it passed any
    // window on that reading; none otherwise. For tests and diagnosis.
    std::vector<int> held_triggers() const;
    // How many times the last run read them ahead of the loop (each reading is
    // of all of them, at one time). For tests: a count, where a timing is not
    // one.
    long held_trigger_reads() const;
    // How many reactions the last run took from its table of plain mass-action
    // rates, and not from their records (RateTable, ssa_simulator.cpp); 0 for a
    // run that used none. For tests: the two give the same trajectory.
    int rate_table_size() const;

    // GH #616 — record, at every output time, each reaction's cumulative firing
    // count N_r(t) and integrated propensity ∫ |a_r| ds: the two accumulators a
    // likelihood-ratio (Girsanov) parameter gradient of an SSA ensemble is built
    // from (Result::reaction_firing_counts / reaction_propensity_integrals). Off
    // by default — the loops are untouched and the result carries no such block.
    // Enabling it changes no trajectory: the RNG draw order and every propensity
    // are the same with it on or off. Exact SSA only; run_psa() ignores it,
    // because a scaled channel's count and intensity are not the exact process's.
    void set_record_reaction_stats(bool enabled);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    // Internal: shared SSA/PSA simulation loop
    // step_cap: the firings after which the run ends; INT64_MAX for no cap.
    // stop_if_expr: the evaluator id of the run's stop_if; -1 for none.
    // step_interval: the firings between two rows written at firings;
    // INT64_MAX for none.
    Result run_internal(const TimeSpec &times, uint64_t seed, double poplevel,
                        double timeout_seconds, const StopCheck &stop, std::int64_t step_cap,
                        int stop_if_expr, std::int64_t step_interval);
};

} // namespace bngsim
