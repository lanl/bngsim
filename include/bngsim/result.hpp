// bngsim/include/bngsim/result.hpp — Simulation result container
//
// Stores simulation output in memory as arrays of species, observables,
// expressions, and optional sensitivities.

#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace bngsim {

// Which direct linear solver the ODE integrator actually used for a run
// (SolverStats::linear_solver). Reported for benchmark observability — in
// particular to confirm the GH #84 density-aware gate routed a model to the
// BLAS dense factor vs the built-in dense LU vs KLU.
enum LinearSolverKind {
    LINEAR_SOLVER_DENSE = 0,        // SUNDIALS built-in unblocked dense LU
    LINEAR_SOLVER_KLU = 1,          // KLU sparse direct (low-density Jacobians)
    LINEAR_SOLVER_LAPACK_DENSE = 2, // GH #84: BLAS dgetrf factor + built-in back-solve
};

struct SolverStats {
    std::int64_t n_steps = 0;     // total internal solver steps (SSA firings past 2^31, #2352)
    std::int64_t n_rhs_evals = 0; // RHS function evaluations (SSA: firings, #2352)
    int n_jac_evals = 0;          // linear-solver setups (CVodeGetNumLinSolvSetups)
    // RHS evaluations spent forming Jacobians by difference quotients, which
    // n_rhs_evals does not count (issue #1333): bngsim's dense and colored
    // quotients' (#1302's jump test included), and CVODE's own where it forms
    // one, which no run leaves it to. 0 where every Jacobian is closed-form.
    int n_jac_rhs_evals = 0;
    // Jacobians CVODE asked for (CVodeGetNumJacEvals), one that a failed f
    // call cut short included: n_jac_evals counts the linear solver's setups,
    // and a setup can reuse the Jacobian it last formed.
    int n_jac_formations = 0;
    int n_err_test_fails = 0;    // error test failures
    int n_nonlin_iters = 0;      // nonlinear solver iterations
    int n_nonlin_conv_fails = 0; // nonlinear (Newton) convergence failures —
                                 // the most direct robustness signal for the
                                 // Jacobian: an inexact Jacobian makes Newton
                                 // give up more often, forcing step cuts

    // The SENSITIVITY counters, which are separate in CVODES and were missing
    // here (issue #384). The two above come from CVodeGetNum*, which count the
    // state solve only; a forward-sensitivity run can reject nineteen steps on
    // its sensitivity error test and still report `n_err_test_fails == 0`. That
    // is not a smaller number than the truth, it is a different quantity, and
    // reading it as "the solve was clean" is how a poisoned column got called
    // healthy. 0 on a run with no sensitivities.
    int n_sens_err_test_fails = 0;    // CVodeGetSensNumErrTestFails
    int n_sens_nonlin_conv_fails = 0; // CVodeGetSensNumNonlinSolvConvFails

    // The steps CVODE took where t + h == t in double precision (issue #1837),
    // CVODES' own count: each moved the state by h and the clock not at all, so
    // a row after one can be wrong with no solver error. roundoff_first_row is
    // the first row recorded after one, -1 where none was taken, and
    // roundoff_spacing the spacing of the doubles on the integrator's clock
    // between it and the row before (the larger at either end), which such a
    // step is under half of. 0, -1 and 0 on every other backend, and in a build
    // against a system SUNDIALS, which counts none.
    int n_roundoff_steps = 0;
    int roundoff_first_row = -1;
    double roundoff_spacing = 0.0;

    int linear_solver = LINEAR_SOLVER_DENSE; // LinearSolverKind actually used

    // The ordering the run's KLU solver factored in, as SUNDIALS' code: 0 AMD,
    // 1 COLAMD, 2 natural (issue #2306). What SolverOptions::klu_ordering or
    // BNGSIM_KLU_ORDERING came to when the solver was made, which for a solver
    // kept from an earlier run is that run's. -1 where linear_solver is not KLU.
    int klu_ordering = -1;

    // GH #132 adaptive gate: of this run's dense factorizations, how many took the
    // BLAS dgetrf path. Only meaningful when linear_solver == LAPACK_DENSE — that
    // solver runs the built-in dense GETRF for the first K factorizations (K=5 by
    // default) and only switches to dgetrf once a run refactors past K at N>=256,
    // so a short LAPACK-dense run reports 0 here (it stayed byte-identical to the
    // built-in dense LU). Two exceptions: a model the LU-fill test moved off KLU
    // (bngsim/sparse_jacobian.hpp) takes dgetrf from its first factorization, and
    // a run that continues the previous one (SolverOptions::continues_trajectory)
    // keeps the count it started with, so it can be past K from its first
    // factorization. Either way the figure counts this run's factorizations
    // only. 0 on every other solver/backend.
    int n_dense_blas_factorizations = 0;

    // Steady-state early-termination flags (set when SolverOptions::steady_state
    // is true). steady_state_reached is true iff ||f||/n fell below the
    // tolerance before t_end; steady_state_residual records the final
    // ||f(t,y)||_2 / n_species value at the last recorded row.
    bool steady_state_reached = false;
    double steady_state_residual = 0.0;
};

// GH #110 — SSA boundary diagnostics. The exact SSA evaluates rate laws
// literally: it neither floors species at zero nor suppresses a reaction whose
// rate law evaluates negative. Instead a negative-rate reaction fires in
// REVERSE (products → reactants) with propensity |v|, so the SSA's expected
// drift equals the ODE RHS (ν·v) at every state — the two engines agree at the
// level of means. Both boundary events are otherwise invisible, so we surface
// them: the Python layer turns nonzero counts into one filterable warning each.
// These are modeler-facing signals, not errors — non-negativity and reaction
// directionality are the rate law's responsibility (e.g. piecewise(X<=0,0,k)).
// Default-constructed (all zero / empty) on every non-SSA result.
struct SsaDiagnostics {
    // A species count crossed from >= 0 to < 0 after a fire (no floor applied).
    long n_negative_crossings = 0;
    std::string first_negative_species; // name of the first species to cross; empty ⇒ none

    // A reaction's rate law evaluated negative and was fired in reverse.
    long n_reverse_fires = 0;
    std::string first_reverse_reaction; // label of the first reaction reversed; empty ⇒ none

    // Issue #718 — molecule counts that were not whole numbers at the start of
    // this run (or run_until leg) and were rounded to one. Non-count state slots
    // (event-assigned parameters and compartments, rate-rule targets) are never
    // rounded, so they never count here.
    long n_rounded_populations = 0;
    std::string first_rounded_species; // name of the first rounded species; empty ⇒ none

    // GH #190 — how propensities were evaluated this run, for accurate reporting
    // (parity matrix / instrumentation). One of: "cc" (cc-compiled .so +
    // recompute-all), "mir" (in-process MIR JIT + recompute-all), or "interpreted"
    // (per-reaction compute_propensity + sum tree — native arithmetic for
    // mass-action, ExprTk for Functional rate laws). Default "interpreted".
    std::string propensity_backend = "interpreted";

    // Issue #2352 — what ended the run before its last time: "max_sim_steps"
    // where the cap on its firings did (SsaSimulator::run's max_sim_steps), in
    // which case the result's last row is at the last firing's time; "stop_if"
    // where the run's stop_if held, after a firing (the last row at its time)
    // or before the first (the first row the only one). Empty for a run that
    // went to its end time, and on every other backend.
    std::string ended_by;

    // Issue #2352 — the rows the run wrote at firings, between its grid's
    // rows (SsaSimulator::run's output_step_interval). The result holds them
    // beside the grid's rows, each at its firing's time. 0 for a run without
    // the argument, and on every other backend.
    std::int64_t n_output_step_rows = 0;

    // ─── GH #15 — PSA partial-scaling diagnostics ──────────────────────────────
    // Populated only when the run used partial scaling (poplevel > 1); left at the
    // defaults (false / 0 / empty) under exact SSA and every non-SSA backend.
    // Semantics follow docs/notes.tex (Lin–Feng–Hlavacek adaptive scaling): for
    // reaction r, the integer leap multiplier is m_r(N) = max(1, floor(N'_min /
    // N_c)) where N'_min is the smallest population participating in r, a_r is its
    // unscaled propensity, and T is the simulated horizon. These are a cheap audit
    // layer for a PSA run — measured accept/reject signals, not a certification of
    // accuracy.
    bool psa_active = false;

    // Per-reaction, time-integrated over the run. The integral form is stored (not
    // just the average) because the affine covariance source of notes.tex is
    // Σ_r q̄_r ξ_r ξ_rᵀ with the dwell-time average q̄_r = (1/T)∫(m_r−1)a_r dt,
    // while a transient correction wants the time-resolved integral — keeping ∫
    // and T (below) lets a downstream consumer form either. q̄_r (not m̄_r alone)
    // is the correct statistic for attributing variance inflation to a reaction:
    // E[m·a] ≠ E[m]·a(E[N]). Vectors are indexed in parallel with
    // psa_reaction_index (the 1-based Reaction::index).
    std::vector<int> psa_reaction_index;   // 1-based reaction index per entry
    std::vector<double> psa_mbar_integral; // ∫ m_r dt        (÷ psa_time ⇒ m̄_r)
    std::vector<double> psa_qexc_integral; // ∫ (m_r−1)·a_r dt (÷ psa_time ⇒ q̄_r)

    double psa_time = 0.0;                  // T = ∫ dt (simulated horizon)
    double psa_exact_event_integral = 0.0;  // ∫ Σ_r a_r dt      (would-be exact rate)
    double psa_scaled_event_integral = 0.0; // ∫ Σ_r a_r/m_r dt  (actual scaled rate)
    // The measured per-path speedup ŝ = exact/scaled is formed in the Python layer.

    // Activation signal (notes.tex finite-time coupling theorem): a channel can
    // only scale once a participating population reaches 2·N_c, since
    // floor(N/N_c) ≥ 2 requires N ≥ 2·N_c. If the peak never crossed it, no
    // channel ever scaled and the run was pathwise identical to exact SSA.
    // psa_peak_population is the running max over the populations (in counts)
    // participating in scaling-eligible reactions.
    double psa_peak_population = 0.0;
    bool psa_activation_crossed = false; // psa_peak_population >= 2·poplevel
};

class Result {
  public:
    Result();
    ~Result();
    // Declared because the destructor is: without these a Result has no move, and
    // each `result = run(...)` and each return to Python copied every block of
    // the run (issue #2553).
    Result(const Result &);
    Result &operator=(const Result &);
    Result(Result &&) noexcept;
    Result &operator=(Result &&) noexcept;

    // Allocate storage for n_times output points
    void allocate(int n_times, int n_species, int n_observables);

    // Record a single time point (called by simulators)
    void record(int time_index, double t,
                const double *species_conc,     // n_species values
                const double *observable_vals); // n_observables values

    // Overwrite the time of a recorded row (an SSA run that counted its clock
    // from t_start reports the times asked for, issue #1059).
    void set_time(int time_index, double t);

    // Record expression (function) values at a time point.
    // Must be called after set_expression_names() and allocate().
    void record_expressions(int time_index,
                            const double *expr_vals); // n_expressions values

    // ─── Accessors ───────────────────────────────────────────────────────────
    int n_times() const;
    int n_species() const;
    int n_observables() const;

    // Raw data access (row-major: [time_index * n_cols + col_index])
    const std::vector<double> &time() const;
    const std::vector<double> &species_data() const;    // n_times × n_species
    const std::vector<double> &observable_data() const; // n_times × n_observables
    const std::vector<double> &expression_data() const; // n_times × n_expressions
    int n_expressions() const;

    // Named access helpers
    void set_species_names(const std::vector<std::string> &names);
    void set_observable_names(const std::vector<std::string> &names);
    void set_expression_names(const std::vector<std::string> &names);
    const std::vector<std::string> &species_names() const;
    const std::vector<std::string> &observable_names() const;
    const std::vector<std::string> &expression_names() const;

    // Trajectory-output projection (GH #71). 0-based indices, in species order,
    // of the species that should appear as trajectory columns. Empty (the
    // default) means "all species reported" — no projection, byte-identical.
    // Set by the simulators from NetworkModel::reported_species_indices() only
    // when at least one species is unreported (an event-mutated parameter/
    // compartment promoted to a species). The Python bindings and to_cdat
    // project species_data/species_names to this subset; the stored species_
    // matrix and species_names_ stay complete so sensitivities and internal
    // indexing are unaffected.
    void set_reported_species_indices(std::vector<std::size_t> indices);
    const std::vector<std::size_t> &reported_species_indices() const;

    // Solver diagnostics
    SolverStats &solver_stats();
    const SolverStats &solver_stats() const;

    // SSA boundary diagnostics (GH #110). Populated only by SsaSimulator;
    // default-constructed (all zero) on every other backend.
    SsaDiagnostics &ssa_diagnostics();
    const SsaDiagnostics &ssa_diagnostics() const;

    // ─── Sensitivity data (CVODES forward sensitivities) ────────────────────
    //
    // dY_i/dp_j at each output time point. Only populated when CVODES
    // sensitivity analysis is enabled (opts.sensitivity.param_names non-empty).
    //
    // Layout: sensitivities_[time_idx * (ns * np) + species_idx * np + param_idx]
    // where ns = n_species, np = n_sens_params.
    void allocate_sensitivities(int n_times, int n_species, int n_params);
    void record_sensitivities(int time_index, const double *const *sens_data, int n_species,
                              int n_params);
    void set_sens_param_names(const std::vector<std::string> &names);
    const std::vector<double> &sensitivity_data() const;

    // A switch time whose columns are one-sided derivatives (issue #1822): it
    // sits on the instant of another switch, a rate law composes the two, and
    // the run is on a kink in every parameter that moves this one apart from
    // the other (sigma = 2*t0 + d and t0: both d and t0). `columns` are the parameter columns
    // (0-based) and `directions` the sign of the step each derivative is for: +1 where the
    // parameter is increased, -1 where it is decreased.
    struct OneSidedSwitch {
        double t = 0.0;
        std::vector<int> columns;
        std::vector<int> directions;
    };
    void add_one_sided_switch(OneSidedSwitch entry);
    const std::vector<OneSidedSwitch> &one_sided_switches() const;
    // Each of their times by `moved`, as for a run on its own clock (onto_own_clock).
    void move_one_sided_switches(const std::function<double(double)> &moved);
    int n_sens_params() const;
    const std::vector<std::string> &sens_param_names() const;

    // ─── Initial-condition sensitivity data (CVODES forward IC sensitivities) ──
    //
    // dY_i(t)/dY_k(0) at each output time, where k iterates over the species
    // listed in opts.sensitivity.ic_species_names. Stored separately from
    // parameter sensitivities to keep the two axes semantically distinct.
    //
    // Layout: sensitivities_ic_[time_idx * (ns * nic) + species_idx * nic + ic_idx]
    void allocate_sensitivities_ic(int n_times, int n_species, int n_ic);
    void record_sensitivities_ic(int time_index, const double *const *sens_data, int n_species,
                                 int n_ic);
    void set_sens_ic_species_names(const std::vector<std::string> &names);
    const std::vector<double> &sensitivity_ic_data() const;
    int n_sens_ic_species() const;
    const std::vector<std::string> &sens_ic_species_names() const;

    // ─── SSA per-reaction event statistics (GH #616) ─────────────────────────
    //
    // For each output time t_i and reaction r: the number of firings of r on
    // [t_start, t_i], and ∫_{t_start}^{t_i} |a_r| ds — the two accumulators a
    // likelihood-ratio (Girsanov) parameter gradient of an SSA ensemble is built
    // from. Populated only by an SsaSimulator with set_record_reaction_stats(true);
    // empty (n_reaction_stats() == 0) otherwise, and on every other backend.
    //
    // Layout: [time_idx * n_reactions + reaction_idx] for both blocks. Counts are
    // stored as doubles (exact below 2^53) so the two blocks share one dtype.
    void allocate_reaction_stats(int n_times, int n_reactions);
    void record_reaction_stats(int time_index, const double *counts, const double *integrals);
    void set_reaction_labels(const std::vector<std::string> &labels);
    int n_reaction_stats() const;
    const std::vector<double> &reaction_firing_counts() const;
    const std::vector<double> &reaction_propensity_integrals() const;
    const std::vector<std::string> &reaction_labels() const;

    // ─── Observable / expression output sensitivities (GH #196) ──────────────
    //
    // Chain-rule sensitivities of observable and expression (function) outputs.
    // Storage only — populated by a later stage (the sensitivity-stitching
    // issue); empty until then, and every accessor returns an empty buffer.
    //
    // Two axes are reused, not duplicated: the parameter axis is the same as the
    // species parameter sensitivities (sens_param_names()), and the IC axis is
    // the same as the species IC sensitivities (sens_ic_species_names()) — an
    // observable/expression is differentiated wrt the same parameters / initial
    // conditions as a species. The row axis is the observable (resp. expression)
    // list, in the simulator's recording order.
    //
    // Layout mirrors the species blocks:
    //   observable_sensitivities_   [t*(no*np)  + o*np  + p]  d obs_o  / dp_p
    //   expression_sensitivities_   [t*(ne*np)  + e*np  + p]  d expr_e / dp_p
    //   observable_sensitivities_ic_[t*(no*nic) + o*nic + k]  d obs_o  / dY_k(0)
    //   expression_sensitivities_ic_[t*(ne*nic) + e*nic + k]  d expr_e / dY_k(0)
    // The row count (no / ne) is whatever the recording stage allocated; it is
    // recovered from the buffer size, so no separate count field is stored.
    void allocate_observable_sensitivities(int n_times, int n_observables, int n_params);
    void record_observable_sensitivities(int time_index, const double *const *sens_data,
                                         int n_observables, int n_params);
    const std::vector<double> &observable_sensitivity_data() const;

    void allocate_expression_sensitivities(int n_times, int n_expressions, int n_params);
    void record_expression_sensitivities(int time_index, const double *const *sens_data,
                                         int n_expressions, int n_params);
    const std::vector<double> &expression_sensitivity_data() const;

    void allocate_observable_sensitivities_ic(int n_times, int n_observables, int n_ic);
    void record_observable_sensitivities_ic(int time_index, const double *const *sens_data,
                                            int n_observables, int n_ic);
    const std::vector<double> &observable_sensitivity_ic_data() const;

    void allocate_expression_sensitivities_ic(int n_times, int n_expressions, int n_ic);
    void record_expression_sensitivities_ic(int time_index, const double *const *sens_data,
                                            int n_expressions, int n_ic);
    const std::vector<double> &expression_sensitivity_ic_data() const;

    // Shrink the recorded buffers to the first ``new_n_times`` rows. Used by
    // CvodeSimulator after a ``steady_state`` early-stop to drop the pre-
    // allocated rows that were never integrated. Must satisfy
    // ``0 <= new_n_times <= n_times()``; calling with new_n_times == n_times()
    // is a no-op.
    void truncate(int new_n_times);

    // Drop the observables and the functions, with their names and their
    // output sensitivities, keeping the time, the species and the species
    // sensitivities (issue #2164): what a run asked for its species alone
    // returns where it had to evaluate them anyway.
    void drop_outputs();

    // ─── Handing a sensitivity block over (issue #2553) ──────────────────────
    //
    // Moves the block out, with only the rows `keep` names of each time point
    // (ascending; every row where it names them all), so that the run's caller
    // holds it once and not beside this result's copy. The block's accessor
    // throws from then on, and so does a change to the rows of this result.
    enum class SensitivityBlock {
        Species,
        SpeciesIc,
        Observable,
        ObservableIc,
        Expression,
        ExpressionIc
    };
    std::vector<double> take_sensitivities(SensitivityBlock which, const std::vector<size_t> &keep);

    // Keep only rows ``[begin, end)`` of every recorded buffer, as ``truncate``
    // keeps ``[0, end)``. A run that reports at sample times over a longer
    // interval (issue #2012) walks a grid with the interval's start before the
    // first sample time and its end after the last, so that it integrates the
    // whole interval in one solve; this drops the rows the caller did not ask
    // for. Must satisfy ``0 <= begin <= end <= n_times()``.
    void keep_rows(int begin, int end);

    // Rows a run writes between the rows of its grid (issue #2352, an SSA or
    // PSA run's output_step_interval). The run writes such a row where it
    // writes its next grid row, then moves it out: ``move_row_out`` appends
    // row ``k`` of every recorded buffer to ``rows``, as a row that reports
    // the time ``t``, and fills row ``k`` with zeros again, as ``allocate``
    // left it. ``rows`` holds nothing but those rows. ``merge_rows`` then puts
    // them among this result's: row ``i`` of ``rows`` goes before the row
    // that was this result's row ``before[i]`` (after its last row where
    // ``before[i]`` is ``n_times()`` or more), in their own order.
    // ``before`` holds one index for each row of ``rows`` and does not
    // decrease. Together the rows must be fewer than an ``int`` counts
    // (``std::length_error``).
    void move_row_out(int k, double t, Result &rows);
    void merge_rows(Result &&rows, const std::vector<int> &before);

    // ─── Export (convenience, not core) ──────────────────────────────────────
    // BNG .gdat format. Function headers are always bare (no "()") and
    // identical across every simulation method (issue #58). With
    // print_functions=true, user-named function columns are appended after the
    // observables; with print_rate_laws=true, the auto-generated _rateLawN
    // columns are also appended (still bare). Both default false keeps the
    // observables-only output.
    void to_gdat(const std::string &path, bool print_functions = false,
                 bool print_rate_laws = false) const;
    void to_cdat(const std::string &path) const; // BNG .cdat format

  private:
    int n_times_ = 0;
    int n_species_ = 0;
    int n_observables_ = 0;

    std::vector<double> time_;
    std::vector<double> species_;     // row-major [time][species]
    std::vector<double> observables_; // row-major [time][observable]

    int n_expressions_ = 0;
    std::vector<double> expressions_; // row-major [time][expression]

    // Sensitivity data
    int n_sens_params_ = 0;
    void refuse_taken(SensitivityBlock which) const;
    void refuse_any_taken(const char *what) const;
    unsigned taken_ = 0;                // one bit per SensitivityBlock handed over (issue #2553)
    std::vector<double> sensitivities_; // row-major [time][species][param]
    std::vector<std::string> sens_param_names_;
    std::vector<OneSidedSwitch> one_sided_switches_;

    // IC sensitivity data
    int n_sens_ic_species_ = 0;
    std::vector<double> sensitivities_ic_; // row-major [time][species][ic_species]
    std::vector<std::string> sens_ic_species_names_;

    // GH #616 — SSA per-reaction event statistics
    int n_reaction_stats_ = 0;
    std::vector<double> reaction_counts_;    // row-major [time][reaction]
    std::vector<double> reaction_integrals_; // row-major [time][reaction]
    std::vector<std::string> reaction_labels_;

    // GH #196 — observable/expression output sensitivities (storage only; empty
    // until a later stage populates them). Parameter axis = sens_param_names_;
    // IC axis = sens_ic_species_names_. Row counts recovered from buffer size.
    std::vector<double> observable_sensitivities_;    // [time][observable][param]
    std::vector<double> expression_sensitivities_;    // [time][expression][param]
    std::vector<double> observable_sensitivities_ic_; // [time][observable][ic_species]
    std::vector<double> expression_sensitivities_ic_; // [time][expression][ic_species]

    std::vector<std::string> species_names_;
    std::vector<std::string> observable_names_;
    std::vector<std::string> expression_names_;

    // GH #71 — empty ⇒ all species reported (no projection).
    std::vector<std::size_t> reported_species_indices_;

    SolverStats stats_;
    SsaDiagnostics ssa_diag_;
};

// The BNG .cdat writer, over arrays (`species` row-major [time][species],
// `n_times` rows of `n_species` columns, the columns `cols` written in that
// order). Pointers, so a caller's buffer is read where it lies.
// Result::to_cdat calls it with its own stored species. Python calls it with
// the species a run reports, which the solve's post-processing corrects after
// the core's copy is written (an assignment-rule species, a resized
// compartment's concentrations): written from the core's copy, the .cdat
// disagreed with Result.species (issue #1505).
void write_cdat(const std::string &path, const double *time, std::size_t n_times,
                const double *species, std::size_t n_species,
                const std::vector<std::string> &species_names,
                const std::vector<std::size_t> &cols);

// ─── Non-finite forward sensitivities (issue #384) ───────────────────────────
//
// CVODES can return CV_SUCCESS with NaN in the sensitivity vectors. The error
// test is a comparison, and every comparison against NaN is false, so a column
// that has already gone non-finite is not rejected by the machinery whose job
// is to reject it — the run reports a clean solve and hands back a poisoned
// gradient. BIOMD0000000480 is the case: the `parameter_63` column tracks the
// reference to six significant figures for 963 of 1001 output points and then
// all 41 of its rows go NaN together, with n_err_test_fails == 0.
//
// Refuse rather than warn. `Result.gradient` reduces the tensor, so one NaN
// cell poisons a scalar an optimizer will happily step on, and the failure is
// silent all the way to a wrong fit. Every NaN reaching here is a numerical
// failure: the DECLARED NaN rows — an assignmentRule species whose own output
// sensitivity codegen refuses (#198/#221) — are written by the Python layer
// afterwards, so at this point the tensor should be finite everywhere.
//
// These live here, not in the CVODES simulator, so that the diagnostic can be
// handed a tensor directly (issue #389). Every witness that provokes the
// blow-up for real is a floating-point event, and the one the first version of
// the test used — BIOMD0000000480's knife edge — does not occur on every host;
// a guard whose only test is a witness that may or may not fire is a guard that
// goes quietly green exactly where it is most needed.

// One sensitivity axis. `data` is row-major [time][species][column]; `times`
// supplies the output times for the message. Throws std::runtime_error naming
// the FIRST affected output point and every column implicated there, and
// returns normally when every cell is finite. `axis` names the column axis in
// the message ("parameter column" / "initial-condition column").
void refuse_nonfinite_sensitivity_block(const std::vector<double> &data,
                                        const std::vector<double> &times, int n_times,
                                        int n_species, int n_cols,
                                        const std::vector<std::string> &col_names,
                                        const std::string &axis);

// Both sensitivity axes of a completed run. No-op when the run carried none.
void refuse_nonfinite_sensitivities(const Result &result);

} // namespace bngsim
