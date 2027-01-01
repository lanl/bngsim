// bngsim/src/steady_state.cpp -- steady-state solver
//
// Default (integration): CVODE integration with early termination on the
//   BNG2.pl parity criterion ||f(y)||_2 / n_species < tol (run_network -c).
// newton: two-tier integrate-first solver (GH #27). Tier 1 is a CVODE burst
//   that carries the state into the physical root's basin; tier 2 is a KINSOL
//   Newton polish, accepted only once it is seed-stable (agrees across two
//   successively tighter bursts). Falls back to integration otherwise. See
//   solve_by_newton_two_tier for the rationale (why Newton-first returned wrong
//   / NaN roots). Since tier 1 IS the integration path, tier 2 can only add
//   work; GH #28 measured that net cost at 1.4-3.9x across six published
//   dose-response models, which is why "integration" is now the default.
// Steady-state sensitivity: dY_ss/dp = -J^{-1} * df/dp
//
// Convergence criterion: every integrate-to-steady-state path here uses the
// SAME rule as Simulator.run(steady_state=True) / BNG2.pl run_network -c:
// the L2 norm of the derivative vector divided by n_species, ||f||_2 / n.
//
// Codegen (issue #63): every RHS evaluation in this file goes through
// SteadyStateRhs, which dispatches to the code-generated `bngsim_codegen_rhs`
// when SteadyStateOptions carries a .so path or a MIR-JIT source and to
// NetworkModel::compute_derivs otherwise. The same object also exposes the
// compiled analytical Jacobian and the analytical ∂f/∂p the codegen sensitivity
// RHS emits, which is what dY_ss/dp is assembled from when they are available.
// Before #63 this file read no codegen option at all: a Simulator whose
// codegen_backend reported "cc" still solved for steady state on the interpreted
// path, and both factors of dY_ss/dp were always finite differences.

#include "bngsim/steady_state.hpp"
#include "bngsim/atol_vector.hpp"
#include "bngsim/codegen_abi.hpp"
#include "bngsim/dense_eigenvalues.hpp"
#include "bngsim/dq_jacobian.hpp"
#include "bngsim/dynamic_library.hpp"
#include "bngsim/fd_jacobian.hpp"
#include "bngsim/function_columns.hpp"
#include "bngsim/klu_ordering.hpp"
#include "bngsim/mir_jit.hpp"
#include "bngsim/mir_jit_cache.hpp"
#include "bngsim/model.hpp"
#include "bngsim/nonneg_clamp.hpp"
#include "bngsim/types.hpp"
#include "newton_guard.hpp"

#include <cvodes/cvodes.h>
#include <kinsol/kinsol.h>
#include <nvector/nvector_serial.h>
#include <sundials/sundials_context.h>
#include <sundials/sundials_logger.h>
#include <sunlinsol/sunlinsol_dense.h>
#include <sunmatrix/sunmatrix_dense.h>

#ifdef BNGSIM_HAS_KLU
#include <sunlinsol/sunlinsol_klu.h>
#include <sunmatrix/sunmatrix_sparse.h>
#endif

#include "bngsim/lapack_dense_linsol.hpp"
#include "bngsim/platform_compat.hpp"
#include "bngsim/sparse_jacobian.hpp"
#include "bngsim/sundials_guards.hpp"

#include "held_hypot_corner.hpp"
#include "steady_march.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace bngsim {

// ---------------------------------------------------------------------------
// The RHS this solver evaluates: codegen when one is attached, else interpreted
// ---------------------------------------------------------------------------

// Every f(y) in this file is evaluated through here (issue #63).
//
// Backends. A non-empty SteadyStateOptions::codegen_c_source JIT-compiles the
// emitted C in-process (MIR); otherwise a non-empty codegen_so_path is dlopen'd;
// otherwise the interpreted NetworkModel::compute_derivs runs. The precedence
// and the symbol set match CvodeSimulator::Impl::setup_codegen_rhs, so a
// Simulator gets the same RHS from steady_state() as from run(). A load or
// compile failure THROWS rather than quietly reverting to the interpreter — a
// silent downgrade to a 10x slower path is exactly the failure mode #63 is about.
//
// Beyond f(y) this also carries the two derivative callbacks the sensitivity
// assembly wants, when the artifact provides them:
//   * `bngsim_codegen_jac` — the dense column-major analytical Jacobian, the
//     compiled mirror of NetworkModel::fill_dense_analytical_jacobian;
//   * `bngsim_codegen_sens_rhs` — evaluated at yS = 0, whose J·yS term then
//     vanishes and leaves the bare analytical ∂f/∂p column;
//   * `bngsim_codegen_output_sens` — the compiled d(func)/dθ chain rule, fed the
//     solved dY_ss/dp columns (issue #75).
//
// Parameter values reach the compiled code through a contiguous mirror rather
// than the model's Parameter vector, so any caller that mutates a parameter
// (the finite-difference ∂f/∂p fallback below) must call sync_params()
// afterwards. The interpreted backend reads the model directly and does not care.
// The SteadyStateResult spelling of a derivative taken by dual numbers (issue
// #1330): sens_jacobian_source, sens_dfdp_source and sens_output_source.
static constexpr const char *kAutomaticDifferentiation = "automatic-differentiation";

class SteadyStateRhs {
  public:
    SteadyStateRhs(NetworkModel &model, const SteadyStateOptions &opts)
        : model_(model), engine_(opts.march_engine) {
        const bool use_jit = !opts.codegen_c_source.empty();
        if (!use_jit && opts.codegen_so_path.empty()) {
            return; // interpreted
        }

        // The compiled Jacobian comes in two shapes and the codegen emits exactly
        // one of them per model: dense for a dense-routed model, CSC for a
        // sparse/KLU-routed one (GH #162). Both are resolved, and each of the
        // two fills below converts from whichever shape this model has —
        // otherwise a model would silently drop back to the interpreted Jacobian
        // whenever the shape it needs is not the shape it was emitted in. That
        // happens in both directions: the sensitivity solve and the KINSOL
        // polish always factor densely (so a CSC artifact is scattered into a
        // dense buffer), and since issue #128 the march may factor sparsely
        // under force_sparse_linear_solver on a model the codegen emitted dense
        // (so a dense artifact is gathered into the CSC values).
        if (use_jit) {
            // Shared with every other user of the source (issue #2190), so a
            // steady_state() call after a run, or after another one, compiles
            // nothing.
            jit_ = MirJitCache::get(opts.codegen_c_source);
            rhs_fn_ = jit_->symbol<CodegenRhsFn>("bngsim_codegen_rhs");
            jac_fn_ = jit_->try_symbol<CodegenJacFn>("bngsim_codegen_jac");
            jac_sparse_fn_ = jit_->try_symbol<CodegenJacSparseFn>("bngsim_codegen_jac_sparse");
            sens_fn_ = jit_->try_symbol<CodegenSensRhsFn>("bngsim_codegen_sens_rhs");
            output_sens_fn_ = jit_->try_symbol<CodegenOutputSensFn>("bngsim_codegen_output_sens");
            backend_ = "codegen-jit";
        } else {
            // The caller's library when it holds one for this path, kept loaded
            // between solves as run() keeps its own (issue #2225); otherwise one
            // for this solve alone. Opened and closed on every call, the load
            // was most of a solve on a small model.
            if (opts.codegen_library && opts.codegen_library->path == opts.codegen_so_path)
                lib_ = opts.codegen_library;
            else
                lib_ = std::make_shared<const LoadedLibrary>(opts.codegen_so_path);
            const DynamicLibrary &lib = lib_->lib;
            rhs_fn_ = lib.symbol<CodegenRhsFn>("bngsim_codegen_rhs");
            jac_fn_ = lib.try_symbol<CodegenJacFn>("bngsim_codegen_jac");
            jac_sparse_fn_ = lib.try_symbol<CodegenJacSparseFn>("bngsim_codegen_jac_sparse");
            sens_fn_ = lib.try_symbol<CodegenSensRhsFn>("bngsim_codegen_sens_rhs");
            output_sens_fn_ = lib.try_symbol<CodegenOutputSensFn>("bngsim_codegen_output_sens");
            backend_ = "codegen-so";
        }

        so_data_.tfun_ctx = &model_;
        so_data_.tfun_eval = tfun_eval_thunk;
        sync_params();
    }

    // Non-copyable / non-movable: so_data_.param_values points into param_buf_.
    SteadyStateRhs(const SteadyStateRhs &) = delete;
    SteadyStateRhs &operator=(const SteadyStateRhs &) = delete;

    const std::string &backend() const { return backend_; }

    // The held engine, where the model is a held copy with switches (issue
    // #2058): it moves the branches this right-hand side is read on. Null
    // elsewhere.
    SteadyMarchEngine *engine() const { return engine_; }
    // Whether the state slides along a surface. f is then the flow along it,
    // and no branch's Jacobian is its derivative.
    bool sliding() const { return engine_ != nullptr && engine_->sliding(); }

    // Re-mirror the model's live parameter values into the buffer the compiled
    // code reads, re-deriving constant-expression parameters first.
    //
    // The re-derivation is the same one cvode_rhs/cvode_codegen_rhs perform
    // under a sensitivity probe (issue #2): BNG2.pl encodes a rate law like
    // `chi*kon` as a derived parameter `_rateLaw{N}`, so perturbing `kon`
    // without re-evaluating `_rateLaw{N}` leaves the rate constant at its
    // nominal value and the chain-rule term silently drops out of ∂f/∂p. It runs
    // on the interpreted backend too — compute_derivs()/evaluate_functions()
    // never refresh derived parameters, only set_param() does, so before #63 the
    // finite-difference ∂f/∂p below inherited exactly that hole.
    //
    // `held` is the index of a parameter the caller has just written by hand and
    // wants left alone. Re-deriving it would overwrite the write — and when that
    // write is a finite-difference probe of a *derived* parameter, silently
    // return a zero column. Holding it and re-deriving everything else is
    // exactly NetworkModel::set_param's rule (it detaches the target from its
    // expression, then refreshes the rest), so the FD probe and an explicit
    // set_param see the same model — down to walking the same dependency order,
    // so a probe of `base` reaches `bb = a*3` through `a = base*2` in one call
    // whatever order the three were declared in (issue #568).
    void sync_params(int held = -1) {
        model_.refresh_derived_params(held);
        if (!rhs_fn_) {
            return; // interpreted backend reads the model directly
        }
        const auto &params = model_.parameters();
        param_buf_.resize(params.size());
        for (size_t i = 0; i < params.size(); ++i) {
            param_buf_[i] = params[i].value;
        }
        so_data_.param_values = param_buf_.data();
    }

    // f(t, y) -> ydot. The interpreted branch is compute_derivs() alone:
    // compute_derivs_core() already refreshes observable totals and
    // function-bound parameters for every model that has functions, and skips
    // both for pure mass-action models where they are dead work (the GH #106/T1
    // gate). The compiled RHS evaluates observables and functions internally.
    void eval(double t, const double *y, double *ydot) {
        follow();
        if (sliding()) {
            engine_->flows(y, ydot);
            return;
        }
        if (rhs_fn_) {
            rhs_fn_(t, const_cast<double *>(y), ydot, &so_data_);
            return;
        }
        model_.compute_derivs(t, y, ydot);
    }

    // Is a closed-form Jacobian available at all — compiled or interpreted?
    // A compiled Jacobian (either shape) is emitted only when the interpreted
    // one is complete, so the model predicate alone would answer this; both are
    // checked so the two never drift.
    bool has_analytical_jacobian() const {
        return jac_fn_ != nullptr || jac_sparse_fn_ != nullptr ||
               model_.analytical_jacobian_complete();
    }
    // "codegen" / "analytical" / "finite-difference" for SteadyStateResult.
    const char *jacobian_source() const {
        if (jac_fn_ || jac_sparse_fn_)
            return "codegen";
        if (model_.analytical_jacobian_complete())
            return "analytical";
        return "finite-difference";
    }
    // Dense COLUMN-MAJOR n×n: jac[j*n + i] = ∂f_i/∂x_j. Precondition:
    // has_analytical_jacobian(). Every fill memsets the buffer itself.
    //
    // void, not int, so the compiled Jacobian's return code is dropped here —
    // as it is in fill_sparse_jacobian and eval(), and unlike the three
    // cvode_simulator.cpp mirrors, which propagate it. That is a decision and
    // not an oversight: the emitter's ONLY return statement is `return 0;`, so
    // there is no code to carry. The reasoning, and what has to change if that
    // ever stops being true, is in bngsim/codegen_abi.hpp; the invariant it
    // rests on is enforced by test_emitted_c_has_no_nonzero_return rather than
    // left to this comment.
    void fill_dense_jacobian(double t, const double *y, double *jac) {
        follow();
        if (jac_fn_) {
            jac_fn_(t, const_cast<double *>(y), jac, &so_data_);
            return;
        }
        if (jac_sparse_fn_) {
            // CSC values → dense column-major. The emitted C zeroes the value
            // array; the dense buffer is ours to clear.
            const int ns = model_.n_species();
            const auto &sp = model_.jacobian_sparsity();
            const int nnz = sp.col_ptrs[ns];
            csc_vals_.assign(static_cast<size_t>(nnz), 0.0);
            jac_sparse_fn_(t, const_cast<double *>(y), csc_vals_.data(), &so_data_);
            std::memset(jac, 0, static_cast<size_t>(ns) * ns * sizeof(double));
            for (int col = 0; col < ns; ++col) {
                for (int k = sp.col_ptrs[col]; k < sp.col_ptrs[col + 1]; ++k) {
                    jac[static_cast<size_t>(col) * ns + sp.row_indices[k]] = csc_vals_[k];
                }
            }
            return;
        }
        model_.fill_dense_analytical_jacobian(t, y, jac);
    }

    // CSC values, length jacobian_sparsity().nnz, indexed by the pattern's data
    // index — what KLU factors on the march's sparse route (issue #128). The
    // mirror of fill_dense_jacobian, and it has the same precondition
    // (has_analytical_jacobian()), the same self-zeroing contract (every branch
    // clears the buffer it fills) and the same dropped return code, for the
    // reason given there and in bngsim/codegen_abi.hpp.
    void fill_sparse_jacobian(double t, const double *y, double *vals) {
        follow();
        if (jac_sparse_fn_) {
            jac_sparse_fn_(t, const_cast<double *>(y), vals, &so_data_);
            return;
        }
        if (jac_fn_) {
            // Dense column-major → CSC. The compiled dense fill is emitted for
            // models the auto rule routes DENSE, so this runs only under
            // force_sparse_linear_solver; it is still the compiled derivative,
            // which beats dropping to the interpreted sparse fill.
            const int ns = model_.n_species();
            const auto &sp = model_.jacobian_sparsity();
            dense_vals_.assign(static_cast<size_t>(ns) * ns, 0.0);
            jac_fn_(t, const_cast<double *>(y), dense_vals_.data(), &so_data_);
            for (int col = 0; col < ns; ++col) {
                for (int k = sp.col_ptrs[col]; k < sp.col_ptrs[col + 1]; ++k) {
                    vals[k] = dense_vals_[static_cast<size_t>(col) * ns + sp.row_indices[k]];
                }
            }
            return;
        }
        model_.fill_sparse_analytical_jacobian(t, y, vals);
    }

    // The Jacobian and ∂f/∂p exact by dual numbers through the interpreted
    // evaluator (issue #1330; NetworkModel::fill_dense_dual_jacobian), for a
    // model with no closed form or a solve that asked for none. False where
    // the model has no dual evaluation, which leaves the caller to difference.
    bool fill_dual_jacobian(double t, const double *y, double *jac, DualTie tie = DualTie::Value,
                            bool *tied = nullptr, std::vector<char> *jumped_columns = nullptr) {
        return model_.fill_dense_dual_jacobian(t, y, jac, tie, tied, nullptr, jumped_columns);
    }
    bool eval_dual_dfdp(double t, const double *y, int param_index, double *out,
                        DualTie tie = DualTie::Value, bool *tied = nullptr) {
        return model_.fill_dual_dfdp(t, y, param_index, out, tie, tied);
    }
    bool dual_branches(double t, const double *y, std::vector<DualBranch> &out) {
        return model_.dual_branches(t, y, out);
    }

    // The analytical ∂f/∂p exists only in the compiled artifact — there is no
    // interpreted counterpart, so an absent symbol means the caller must
    // difference. Since GH #67 that is no longer "every Functional/MM model":
    // the sensitivity emitter (generate_sens_from_model) covers a Functional
    // rate law that is smooth algebra. What is left absent is
    // Michaelis-Menten and the laws carrying a condition or a non-smooth builtin.
    bool has_analytical_dfdp() const { return sens_fn_ != nullptr; }

    // ∂f/∂p_{param_index} at (t, y) into `out` (n_species).
    //
    // The emitted bngsim_codegen_sens_rhs computes ySdot = J(t,y)·yS + ∂f/∂p_iP.
    // Handing it an all-zero yS zeroes the first term exactly (it is a matrix
    // product, not a difference quotient), leaving the analytical ∂f/∂p column —
    // the same derivative CVODES integrates against on the time-course path.
    void eval_dfdp(double t, const double *y, int param_index, double *out) {
        follow();
        const int ns = model_.n_species();
        zero_seed_.assign(static_cast<size_t>(ns), 0.0);
        tmp1_.assign(static_cast<size_t>(ns), 0.0);
        tmp2_.assign(static_cast<size_t>(ns), 0.0);
        ydot_scratch_.assign(static_cast<size_t>(ns), 0.0);
        plist_[0] = param_index;

        CodegenSensUserDataForSO sens_data;
        sens_data.param_values = so_data_.param_values;
        sens_data.plist = plist_;
        sens_data.n_sens = 1;

        sens_fn_(/*Ns=*/1, t, const_cast<double *>(y), ydot_scratch_.data(), /*iS=*/0,
                 zero_seed_.data(), out, &sens_data, tmp1_.data(), tmp2_.data());
    }

    // Is the compiled output-sensitivity chain rule available (issue #75)?
    //
    // Absent for three reasons, all of which the caller answers the same way (fall
    // back to finite differences): the model has no compiled artifact at all; the
    // artifact was built without `_want_output_sens` so the symbol was never
    // emitted; or `_analyze_output_sens` declined the whole model, for a reason its
    // `decline` field gives (an embedded table-function wrapper, no user-selectable
    // functions, and the others listed there).
    bool has_analytical_output_sens() const { return output_sens_fn_ != nullptr; }

    // d(func_m)/dθ_c into func_sens_out[c*n_func + m], from the per-column state
    // sensitivities state_sens[c][i] = dx_i/dθ_c. `plist[c]` is the differentiated
    // parameter's index in the model's Parameter vector — the same index space
    // eval_dfdp uses, since both read the codegen's `p[]` mirror.
    //
    // The emitter leaves a function it did not differentiate (one outside the
    // user-function closure) at whatever the caller pre-filled, and writes NaN for
    // one it declined; the caller must therefore pre-fill with a non-finite
    // sentinel and treat every non-finite row as "no compiled answer".
    void eval_output_sens(double t, const double *y, const double *const *state_sens,
                          const int *plist, int n_sens, double *obs_sens_out,
                          double *func_sens_out) {
        follow();
        output_sens_fn_(t, y, so_data_.param_values, state_sens, plist, n_sens, obs_sens_out,
                        func_sens_out, &so_data_);
    }

  private:
    // Reads the branches again where the engine moved them.
    void follow() {
        if (engine_ != nullptr && engine_->generation() != seen_) {
            seen_ = engine_->generation();
            sync_params();
        }
    }

    // Trampoline the codegen .so calls to evaluate a table function; ctx is the
    // owning NetworkModel (mirrors codegen_tfun_eval_thunk in cvode_simulator).
    static double tfun_eval_thunk(int tf_id, double x, void *ctx) {
        return static_cast<NetworkModel *>(ctx)->evaluate_table_function_at(tf_id, x);
    }

    NetworkModel &model_;
    SteadyMarchEngine *const engine_;
    std::uint64_t seen_ = 0;
    std::shared_ptr<const LoadedLibrary> lib_;
    std::shared_ptr<const MirJit> jit_;
    CodegenRhsFn rhs_fn_ = nullptr;
    CodegenJacFn jac_fn_ = nullptr;
    CodegenJacSparseFn jac_sparse_fn_ = nullptr;
    CodegenSensRhsFn sens_fn_ = nullptr;
    CodegenOutputSensFn output_sens_fn_ = nullptr;
    CodegenUserDataForSO so_data_{};
    std::vector<double> param_buf_;
    std::string backend_ = "exprtk";
    // eval_dfdp scratch, kept on the object so a per-parameter loop does not
    // reallocate four n_species vectors per column.
    std::vector<double> zero_seed_, tmp1_, tmp2_, ydot_scratch_;
    std::vector<double> csc_vals_;   // CSC → dense Jacobian scatter buffer
    std::vector<double> dense_vals_; // dense → CSC Jacobian gather buffer (#128)
    int plist_[1] = {0};
};

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

struct SteadyStateUserData {
    SteadyStateRhs *rhs;
    NetworkModel *model;
    // Scratch for the colored finite-difference sparse Jacobian (issue #128),
    // sized once when that callback is selected so a per-step Jacobian
    // allocates nothing. Empty on every other path.
    std::vector<double> fd_y_pert, fd_fy_pert, fd_h_vals;
    // The dense difference quotient bngsim forms in place of CVODE's (issue
    // #1002): the march's CVODE session and the rows its jump test evaluates.
    void *dq_cvode_mem = nullptr;
    std::vector<double> dq_scratch;
    bool dq_debug = false;
    // Tracking absolute tolerance for the march (issue #213). Inactive for
    // every solve that does not ask for it.
    AtolTracking atol_tracking;
    // The run test's GH #135 retry (issue #1357): on for the run test alone,
    // which then integrates as the time course does; see ss_eval_rhs. Its
    // slots and clamped state are built on the first NaN f or Jacobian, and
    // nonneg_atol, the march's atol per slot, is the band its second reading
    // takes as 0 (issue #1340).
    bool clamp_nonfinite = false;
    std::vector<char> nonneg_mask;
    std::vector<double> nonneg_scratch;
    std::vector<double> nonneg_atol;
    // The narrowed readings (issue #1661, ss_read_narrowed): the slots each row
    // of f reads, the rows the reading retried has NaN, the slots they read.
    SlotsReadByRow nonneg_rows;
    bool nonneg_rows_built = false;
    std::vector<char> nonneg_bad_rows;
    std::vector<char> nonneg_read;
    std::vector<char> nonneg_kept; // put back once, at any depth since
    // What a callback threw, if one did (issue #589). SUNDIALS is C, so an
    // exception must not unwind through its frames; guard_ss_callback parks the
    // first one here and returns the unrecoverable-failure code, and the solve
    // rethrows it once CVode()/KINSol() has returned.
    std::exception_ptr callback_error;
    // The residuals of the rate-law conditions over model state the march roots
    // (issue #904), as expression indices. Null where it roots none.
    const std::vector<int> *state_switch_roots = nullptr;
    // The SBML loader's discontinuity triggers (GH #72), boolean conditions
    // rooted as `condition - 0.5` ahead of the residuals, as run() roots them.
    const std::vector<int> *discontinuity_roots = nullptr;
};

// CVODE's error-weight callback for the tracking absolute tolerance (issue
// #213), over this file's user-data type. The rule itself lives once, in
// bngsim/atol_vector.hpp; only the cast differs from the CvodeSimulator twin.
static int ss_tracking_ewt(N_Vector y, N_Vector ewt, void *user_data) {
    return fill_tracking_ewt(static_cast<SteadyStateUserData *>(user_data)->atol_tracking, y, ewt);
}

// Does SteadyStateOptions::jacobian ask for the closed form?
//
// One rule, five sites: the CVODE march and the KINSOL polish install their
// Jacobian callback under it (issue #127), and dY_ss/dp, the #78 stability
// certificate and the reported source read it through ss_fill_state_jacobian.
// "fd" pins the difference quotient everywhere, as it does in the rest of the
// library. "jax" also lands on differences here — the JAX Jacobian is a Python
// callback plumbed only into CvodeSimulator, so claiming it in a steady-state
// solve would be a lie about which matrix ran.
static bool ss_want_analytical_jacobian(const std::string &strategy) {
    return strategy == "auto" || strategy == "analytical";
}

// Do the two solver tiers hand their Newton matrix a closed form (issue #127)?
//
// Both tiers ask this one question, so neither can end up differencing while the
// other does not, and SteadyStateResult::solver_jacobian_source is answered from
// the same predicate rather than from a second reading of the options.
static bool ss_install_solver_jacobian(const SteadyStateRhs &rhs, const SteadyStateOptions &opts) {
    return ss_want_analytical_jacobian(opts.jacobian) && rhs.has_analytical_jacobian();
}

// What the march and the polish actually factored: "codegen" / "analytical" when
// the callback is installed, "finite-difference" for CVODE's and KINSOL's own
// difference quotients.
static const char *ss_solver_jacobian_source(const SteadyStateRhs &rhs,
                                             const SteadyStateOptions &opts) {
    return ss_install_solver_jacobian(rhs, opts) ? rhs.jacobian_source() : "finite-difference";
}

namespace {

// Set for the length of a solve the retry below may replace (issue #2276): each
// march made meanwhile sends CVODE's error log to the null sink. A failure the
// retry takes is the retry's to report, and the result records it; SUNDIALS'
// [ERROR] line for it, on standard error, reached no filter a caller holds, once
// per solve of a batch. An unconverged attempt whose march failed is always
// retried; one that converged all the same (a restart, or KINSOL's root) keeps
// its result and loses only the line, as KINSOL's own errors are dropped.
// BNGSIM_LOG_SPENT_BATCHES=1, which keeps all SUNDIALS says, keeps this too.
thread_local bool g_ss_quiet_attempt = false;

class QuietSteadyStateAttempt {
  public:
    explicit QuietSteadyStateAttempt(bool on) : before_(g_ss_quiet_attempt) {
        g_ss_quiet_attempt = on && !caller_keeps_all_sundials_errors();
    }
    ~QuietSteadyStateAttempt() { g_ss_quiet_attempt = before_; }
    QuietSteadyStateAttempt(const QuietSteadyStateAttempt &) = delete;
    QuietSteadyStateAttempt &operator=(const QuietSteadyStateAttempt &) = delete;

  private:
    bool before_;
};

} // namespace

// The subspace f(y) = 0 is solved on (issue #74).
//
// Resolved once per solve from SteadyStateOptions::steady_state_mask and then
// threaded through everything that asks a convergence question: the residual
// norm, the KINSOL polish's unknown set, and the dY_ss/dp linear system. With no
// mask `masked` is false, `included` is 0..ns-1 and every formula below reduces
// to exactly what it computed before this existed.
struct ResidualSubspace {
    std::vector<int> included; // 0-based species indices, ascending
    std::vector<int> excluded; // the complement, ascending (empty when !masked)
    std::vector<char> keep;    // per-species selector, length ns
    bool masked = false;       // false ⇒ every species (BNG2.pl parity)

    // Issue #1526: the masked species a kept one reads, and the ones among these the
    // "scaled" criterion's Newton step holds. Filled by ss_with_masked_inputs;
    // both empty with no mask.
    std::vector<int> inputs;      // ascending
    std::vector<int> held_inputs; // ascending, a subset of `inputs`
    // `inputs` and `included` together, ascending: the species the Newton step
    // that asks the inputs is measured over (ss_inputs_within_tolerance).
    std::vector<int> inputs_and_kept;

    bool includes(int i) const { return keep[static_cast<size_t>(i)] != 0; }
};

// Validate the caller's mask and expand it into the form the solver indexes.
static ResidualSubspace make_subspace(const SteadyStateOptions &opts, int ns) {
    ResidualSubspace sub;
    const bool have_mask = !opts.steady_state_mask.empty();

    if (have_mask && static_cast<int>(opts.steady_state_mask.size()) != ns) {
        throw std::runtime_error(
            "steady_state_mask has " + std::to_string(opts.steady_state_mask.size()) +
            " entries but the model has " + std::to_string(ns) +
            " species: the mask is one selector per species, in species order.");
    }

    sub.keep.assign(static_cast<size_t>(ns), 1);
    if (have_mask) {
        for (int i = 0; i < ns; ++i) {
            sub.keep[static_cast<size_t>(i)] =
                opts.steady_state_mask[static_cast<size_t>(i)] ? 1 : 0;
        }
    }
    for (int i = 0; i < ns; ++i) {
        if (sub.keep[static_cast<size_t>(i)]) {
            sub.included.push_back(i);
        } else {
            sub.excluded.push_back(i);
        }
    }

    // `masked` tracks whether anything was actually EXCLUDED, not whether a mask
    // was supplied. An all-true mask therefore takes byte-for-byte the same code
    // path as no mask — including the KINSOL and dY_ss/dp full-space branches,
    // which the restricted path below deliberately does not reproduce
    // (see solve_by_newton). Without this, `mask=ones(n)` would quietly mean
    // something different from `mask=None`.
    sub.masked = !sub.excluded.empty();

    if (sub.included.empty()) {
        throw std::runtime_error("steady_state_mask excludes every species: there is no subspace "
                                 "left to solve f(y) = 0 on. Select at least one species.");
    }
    return sub;
}

// Compute the steady-state residual ||f(y)||_2 / n over the subspace.
//
// Unmasked this is the BNG2.pl parity criterion ||f(y)||_2 / n_species — the
// SAME quantity Simulator.run(steady_state=True) checks at each output point
// (Network3 network.cpp run_network -c). It is the single convergence criterion
// used by every integrate-to-steady-state path and by the post-solve
// verification of the Newton path, so there is one rule.
//
// Masked (issue #74) both the sum and the divisor run over the included species,
// so `tol` still reads as a per-species residual scale rather than shrinking with
// the number of species the caller dropped.
static double compute_residual(SteadyStateRhs &rhs, const double *y, int ns,
                               const ResidualSubspace &sub) {
    std::vector<double> f(ns, 0.0);
    rhs.eval(0.0, y, f.data()); // steady state: time irrelevant
    double sumsq = 0.0;
    for (int i : sub.included) {
        sumsq += f[i] * f[i];
    }
    const size_t n = sub.included.size();
    return (n > 0) ? std::sqrt(sumsq) / static_cast<double>(n) : 0.0;
}

// ── A mask says which species are measured, not which move (issue #1526) ─────
//
// A masked species that a kept one reads is an input of the kept equations.
// While it moves, the kept species are at rest only for now: with 0 -> M,
// M -> 0, M -> M + X, X -> 0 and only X kept, X' = ks M - kd X is 0 at
// M = X = 0 with M' = 1, and X = 0 was returned, converged, for a steady
// state of 2. The same under-tol residual holds for as long as the input is
// on its way, not for one step: with three masked stages before the kept
// one, D' ~ t^3/6 stays under tol = 1e-9 until t = 1.8e-3.
//
// The inputs are the masked species from which a chain of reads leads to a kept
// species, read off the Jacobian's pattern (entry (i, j): f_i reads y_j). A
// $-fixed species is not one, and no chain passes through it: its value does
// not change, so nothing behind it reaches the kept species. This is not
// ss_distance_system's set of species that move. That set leaves out a species
// whose own rate reads nothing (a counter made at a constant rate), which a
// kept species can read like any other: with T' = 1 and X' = ks T - kd X the
// kept residual is 0 at the start and X grows without bound. And it holds
// masked species that read each other where no kept species reads either, on
// which the kept ones do not wait.
//
// `held_inputs` are the inputs that set does leave out (an empty row of the
// pattern): the "scaled" criterion's Newton step holds each at its value,
// so the step says nothing of where such an input takes the kept species.
static ResidualSubspace ss_with_masked_inputs(const NetworkModel &model, ResidualSubspace sub) {
    sub.inputs.clear();
    sub.held_inputs.clear();
    sub.inputs_and_kept.clear();
    if (!sub.masked)
        return sub;
    const int ns = model.n_species();
    const auto un = static_cast<size_t>(ns);
    const auto &sp = model.jacobian_sparsity();
    if (sp.n != ns || sp.col_ptrs.size() != un + 1)
        return sub; // no pattern to read: as before #1526
    const auto &species = model.species();
    // What each species' rate reads: the pattern by row.
    std::vector<std::vector<int>> read_by(un);
    for (int j = 0; j < ns; ++j) {
        const auto uj = static_cast<size_t>(j);
        for (auto k = sp.col_ptrs[uj]; k < sp.col_ptrs[uj + 1]; ++k) {
            const auto i = sp.row_indices[static_cast<size_t>(k)];
            if (i >= 0 && i < ns)
                read_by[static_cast<size_t>(i)].push_back(j);
        }
    }
    // Back from the kept species along the reads, never through a $-fixed one.
    std::vector<char> reached(un, 0);
    std::vector<int> queue;
    for (int i : sub.included) {
        if (!species[i].fixed) {
            reached[static_cast<size_t>(i)] = 1;
            queue.push_back(i);
        }
    }
    for (size_t at = 0; at < queue.size(); ++at) {
        for (int j : read_by[static_cast<size_t>(queue[at])]) {
            const auto uj = static_cast<size_t>(j);
            if (reached[uj] || species[j].fixed)
                continue;
            reached[uj] = 1;
            queue.push_back(j);
        }
    }
    for (int j : sub.excluded) {
        const auto uj = static_cast<size_t>(j);
        if (!reached[uj])
            continue;
        sub.inputs.push_back(j);
        if (read_by[uj].empty())
            sub.held_inputs.push_back(j);
    }
    if (!sub.inputs.empty()) {
        std::set_union(sub.inputs.begin(), sub.inputs.end(), sub.included.begin(),
                       sub.included.end(), std::back_inserter(sub.inputs_and_kept));
    }
    return sub;
}

// ── The branches of a switched model (contract G12, issue #2058) ─────────────
//
// On the held engine the right-hand side is read on the branches the engine
// stands on. These two do nothing where there is no engine.

// Has the engine stand, when this ends, where it stood when it began.
class SsStandsBack {
  public:
    explicit SsStandsBack(const SteadyStateRhs &rhs) : engine_(rhs.engine()) {
        if (engine_ != nullptr)
            at_ = engine_->standing();
    }
    ~SsStandsBack() { now(); }
    SsStandsBack(const SsStandsBack &) = delete;
    SsStandsBack &operator=(const SsStandsBack &) = delete;

    void now() const {
        if (at_ != nullptr)
            engine_->stand(at_);
    }
    // Leaves the engine where it stands.
    void stay() { at_ = nullptr; }

  private:
    SteadyMarchEngine *const engine_;
    std::shared_ptr<const SteadyMarchEngine::Standing> at_;
};

// Whether y, at rest by `at_rest` on the branches the engine stands on, is so on
// those a clock has yet to put the state on. A species at rest while a counter is
// on its way to a threshold is at rest only until then.
template <class AtRest>
static bool ss_at_rest_ahead(const SteadyStateRhs &rhs, const double *y, const AtRest &at_rest) {
    return rhs.engine() == nullptr || rhs.engine()->on_all_ahead(y, at_rest);
}

// Whether every rate of `set` at y is what rounding left of the terms it was
// summed from (issue #1526). Defined with the rounding floor it uses, below.
static bool ss_rates_are_rounding(NetworkModel &model, SteadyStateRhs &rhs,
                                  const SteadyStateOptions &opts, const ResidualSubspace &sub,
                                  const double *y, const std::vector<int> &set);

// Whether every rate of `set` at y is 0. True of an empty set.
static bool ss_rates_are_zero(SteadyStateRhs &rhs, const double *y, int ns,
                              const std::vector<int> &set) {
    if (set.empty())
        return true;
    std::vector<double> f(static_cast<size_t>(ns), 0.0);
    rhs.eval(0.0, y, f.data());
    for (int j : set) {
        if (!(f[static_cast<size_t>(j)] == 0.0))
            return false;
    }
    return true;
}

// The kept residual, as compute_residual gives it, and through `over_set` the
// same norm over `set` (0 for an empty one), from one evaluation of f.
static double ss_residual_and(SteadyStateRhs &rhs, const double *y, int ns,
                              const ResidualSubspace &sub, const std::vector<int> &set,
                              double *over_set) {
    std::vector<double> f(static_cast<size_t>(ns), 0.0);
    rhs.eval(0.0, y, f.data());
    double sumsq = 0.0;
    for (int i : sub.included) {
        sumsq += f[static_cast<size_t>(i)] * f[static_cast<size_t>(i)];
    }
    double over = 0.0;
    for (int j : set) {
        over += f[static_cast<size_t>(j)] * f[static_cast<size_t>(j)];
    }
    *over_set = set.empty() ? 0.0 : std::sqrt(over) / static_cast<double>(set.size());
    const size_t n = sub.included.size();
    return (n > 0) ? std::sqrt(sumsq) / static_cast<double>(n) : 0.0;
}

// Issue #1001: the most unknowns the Newton step of the "scaled" criterion is
// taken for. Above it, as #997's checks, the step is not taken (a dense
// factorization of the reduced Jacobian) and the residual test applies.
static constexpr int kNewtonDistanceMost = 512;

// Defined with the factorization it uses, below.
static double ss_newton_distance(NetworkModel &model, SteadyStateRhs &rhs,
                                 const SteadyStateOptions &opts, const ResidualSubspace &sub,
                                 const double *y, const std::vector<int> *over = nullptr);

// Whether a solve may stop at a state (issue #1001): where a march, a burst
// or a polish ends, and where the solve starts. Under either criterion the
// BNG2.pl parity test, ||f(y)||_2/n < tol. Under "scaled" also the Newton step
// from the state to the root within each species' own tolerance
// (ss_newton_distance at most 1), where the step is taken: a model in molar
// units, or a slow one, is under tol far from its steady state, and was
// returned there (x = 0.89 for 1 at a scale of 1e-9; BIOMD0000000407 one step
// from where it starts). Under "scaled" this is not `converged`, which the
// runs taken on from the returned state decide (find_steady_state).
//
// Issue #2198: the polish (accept_at_rounding) also takes a state over tol
// that is at a root to rounding (ss_at_root_to_rounding).
static bool ss_at_root_to_rounding(NetworkModel &model, SteadyStateRhs &rhs,
                                   const SteadyStateOptions &opts, const ResidualSubspace &sub,
                                   const double *y, double residual,
                                   const double *distance = nullptr);

static bool ss_accepts(NetworkModel &model, SteadyStateRhs &rhs, const SteadyStateOptions &opts,
                       const ResidualSubspace &sub, const double *y, double residual) {
    if (!(residual < opts.tol)) {
        return opts.accept_at_rounding &&
               ss_at_root_to_rounding(model, rhs, opts, sub, y, residual);
    }
    if (!opts.criterion_by_distance || opts.criterion_by_residual) {
        return true;
    }
    const double distance = ss_newton_distance(model, rhs, opts, sub, y);
    return std::isnan(distance) || distance <= 1.0;
}

// ── Whether the masked inputs are at rest (issue #1526) ─────────────────────
//
// Asked of a state before it is taken with a masked input unmeasured: a Newton
// root, the start, and a stop under "residual". The measure is the "scaled"
// criterion's, under either criterion: the Newton step from the state, on the
// system's own equations (ss_distance_system), moves no input and no kept
// species by more than its tolerance (ss_newton_distance over both), and each
// input that step holds, a counter whose rate reads nothing, has a rate of 0.
// The kept species are in the measure because the step is one step of the
// whole system: over the inputs alone it passed an input whose rate the step
// cancels by moving a kept species, which "residual" asks by its residual
// only. BIOMD0000000341 with I masked starts at (250, 2.8, 37) with G' and
// B' at 0 to rounding and I' = 1.31; the step moves I by 1.5e-15 and B by
// 0.04 (dI'/dB is 32.7), and the start came back converged for (100, 10,
// 300). It is not tol,
// which is a number in the model's units and says nothing of a species a mask
// leaves out, often because its rate cannot come under tol:
//
//   - In small units every rate is under tol. With G of BIOMD0000000341
//     masked, the root I = B = 0 has dG/dt = 504; in units 1e-12 times smaller
//     that is 5.04e-10, and (249.994, 0, 0) came back converged and 'stable'
//     under "scaled" as it had before the inputs were asked. The step takes G
//     350 from there in any units. A counter at T' = 1e-12 passed at the
//     start the same way.
//   - In large units no rate is. With A + B <-> C at 1e9 the flux is 7e11, and
//     f(A), f(B) and f(C) are whole multiples of 1.2e-4, one unit in the last
//     place of the flux, at the steady state itself; at a state the
//     integrator left, 7e-3. A march that waited for 1e-9 ended unconverged
//     at the steady state with a kept residual of 0. The step from there
//     moves C by 1e-8, of 1e9.
//
// Where the step cannot be had, the inputs are at rest where every rate is
// what rounding left of its terms (ss_rates_are_rounding), which the first
// case fails and the second, at the steady state, passes. That is above
// kNewtonDistanceMost unknowns, where the step is not taken, and where the
// system's matrix is singular and the step reads +inf: three such pools
// beside E + S -> E with E at 0, whose rows of the Jacobian are parallel,
// were unconverged at the steady state with every pool's rate at 7.8e-3.
static bool ss_inputs_within_tolerance(NetworkModel &model, SteadyStateRhs &rhs,
                                       const SteadyStateOptions &opts, const ResidualSubspace &sub,
                                       const double *y) {
    if (sub.inputs.empty())
        return true;
    if (!ss_rates_are_zero(rhs, y, model.n_species(), sub.held_inputs))
        return false;
    const double distance = ss_newton_distance(model, rhs, opts, sub, y, &sub.inputs_and_kept);
    if (std::isfinite(distance))
        return distance <= 1.0;
    return ss_rates_are_rounding(model, rhs, opts, sub, y, sub.inputs);
}

// Whether the masked inputs let a state the dynamics did not lead to be
// taken: a Newton root, or the start. Where the criterion is the residual
// test ("residual", and "scaled" above kNewtonDistanceMost unknowns), inputs
// whose residual is under tol, the test the kept species are held to, are at
// rest as well. That norm is over the inputs alone, as the kept one is over
// the kept species alone. Under "scaled" not an input the step holds, which
// is at rest at a rate of 0.
static bool ss_inputs_let_a_root(NetworkModel &model, SteadyStateRhs &rhs,
                                 const SteadyStateOptions &opts, const ResidualSubspace &sub,
                                 const double *y, double tol) {
    if (sub.inputs.empty())
        return true;
    if (!opts.criterion_by_distance) {
        const int ns = model.n_species();
        if (opts.criterion == "scaled" && !ss_rates_are_zero(rhs, y, ns, sub.held_inputs))
            return false;
        double inputs_resid = 0.0;
        ss_residual_and(rhs, y, ns, sub, sub.inputs, &inputs_resid);
        if (inputs_resid < tol)
            return true;
    }
    return ss_inputs_within_tolerance(model, rhs, opts, sub, y);
}

// Whether the masked inputs let a march or a burst stop at y. Under
// "residual" the residual test is the verdict, so as for a root: no run is
// taken on from the state, and nothing else says the kept species stay at
// rest. Under "scaled" the verdict is the run test's, which integrates every
// species, and the Newton step that says where to stop moves the inputs it
// can. So only the inputs that step holds: with one of those moving, the step
// put the kept species at the root for the input's value now, and the march
// stopped at its first step (T' = 1, X' = ks T^4/(K + T^4) - kd X ended at
// X = 2.8e-36, unconverged, where X is 2 by t = 100).
static bool ss_inputs_let_a_stop(NetworkModel &model, SteadyStateRhs &rhs,
                                 const SteadyStateOptions &opts, const ResidualSubspace &sub,
                                 const double *y, double tol) {
    if (opts.criterion != "scaled")
        return ss_inputs_let_a_root(model, rhs, opts, sub, y, tol);
    return ss_rates_are_zero(rhs, y, model.n_species(), sub.held_inputs);
}

// Whether the solve taken again (ss_stopped_beside_a_moving_input) may stop
// at y: no input is one the step moves by more than its tolerance, where the
// step is had. True of any other solve. The test factors a Jacobian, so it is
// asked where the criterion's step is (stops_at, and a burst's end), and not
// at every step a march passes.
static bool ss_waited_inputs_let_a_stop(NetworkModel &model, SteadyStateRhs &rhs,
                                        const SteadyStateOptions &opts, const ResidualSubspace &sub,
                                        const double *y) {
    if (!opts.wait_for_moving_inputs || !opts.criterion_by_distance || sub.inputs.empty())
        return true;
    const double distance = ss_newton_distance(model, rhs, opts, sub, y, &sub.inputs_and_kept);
    return !std::isfinite(distance) || distance <= 1.0;
}

// Whether a march or a burst may stop at y: the criterion's own test, and the
// masked inputs such a stop waits for at rest (issue #1526), on the branches a
// clock has yet to put the state on too (issue #2058).
static bool ss_lets_a_march_stop(NetworkModel &model, SteadyStateRhs &rhs,
                                 const SteadyStateOptions &opts, const ResidualSubspace &sub,
                                 const double *y, double residual) {
    const auto at_rest = [&](double resid) {
        return ss_accepts(model, rhs, opts, sub, y, resid) &&
               ss_inputs_let_a_stop(model, rhs, opts, sub, y, opts.tol) &&
               ss_waited_inputs_let_a_stop(model, rhs, opts, sub, y);
    };
    return at_rest(residual) && ss_at_rest_ahead(rhs, y, [&] {
               return at_rest(compute_residual(rhs, y, model.n_species(), sub));
           });
}

// Whether a solve under "scaled" that stopped by its criterion at y, a state
// the run test then refused, stopped beside a masked input that was still
// moving: the step that said where to stop moves an input by more than its
// tolerance. The step puts the kept species at the root for the inputs' values
// now, and where a kept species reads an input through a law that is flat
// there, it sees none of what the input's move will do. With M' = 1 - M and
// X' = M^4/(1 + M^4) - 0.5 X from 0 and only X kept, dX'/dM is 1.4e-23 at the
// first step's M = 1.5e-8: the step moved M by 1 and X by nothing, the march
// stopped at its 2nd step, and the solve came back unconverged at X = 9.9e-32
// at any max_time, where X is 1 at rest. Such a solve is taken again with
// its stops waiting for those inputs (wait_for_moving_inputs). Not where the
// run test passes the state: a kept species at rest beside an input that
// grows without end is a steady state of what is kept.
static bool ss_stopped_beside_a_moving_input(NetworkModel &model, SteadyStateRhs &rhs,
                                             const SteadyStateOptions &opts,
                                             const ResidualSubspace &sub, const double *y) {
    if (opts.criterion != "scaled" || !opts.criterion_by_distance || sub.inputs.empty() ||
        opts.wait_for_moving_inputs)
        return false;
    const double distance = ss_newton_distance(model, rhs, opts, sub, y, &sub.inputs_and_kept);
    return std::isfinite(distance) && distance > 1.0;
}

// A steady state must be finite and (up to a small scale-relative slack)
// non-negative. Newton can walk a species negative, where Hill/power rate laws
// return NaN — compute_residual then returns NaN, and `NaN >= tol` is false, so
// the old convergence check accepted it (GH #27 Bug 1). This predicate rejects
// any non-finite or clearly-negative concentration. The negativity floor is
// relative to the largest concentration so a root that lands a near-zero species
// at -1e-9 (roundoff around a true zero, e.g. simple decay's A*≈0) still passes.
//
// `slack` widens it to an absolute size below which a species counts as nothing
// (ss_negative_slack). Where every species heads to 0 the largest is itself
// roundoff: a burst-free Newton solve of the issue #1001 cubic at a scale of
// 1e-9 reached its root at 0 as -5.9e-24, within 6e-5 of its tolerance, and was
// thrown out as negative.
//
// ss_negative_depth is how far below zero that is, which the run test reads
// too (ss_below_zero_at_zero). It skips an entry that is not finite.
static double ss_negative_depth(const std::vector<double> &y, double slack = 0.0) {
    double maxabs = 0.0;
    for (double v : y) {
        if (std::isfinite(v))
            maxabs = std::max(maxabs, std::abs(v));
    }
    return std::max(1e-7 * std::max(maxabs, 1e-300), slack);
}

static bool ss_state_is_physical(const std::vector<double> &y, double slack = 0.0) {
    for (double v : y) {
        if (!std::isfinite(v))
            return false;
    }
    const double neg_floor = -ss_negative_depth(y, slack);
    for (double v : y) {
        if (v < neg_floor)
            return false;
    }
    return true;
}

// Species i's absolute tolerance, the march's own (issue #1001): atol_vec's
// entry where one is given, else the scalar.
static double ss_species_atol(const SteadyStateOptions &opts, int i) {
    return static_cast<size_t>(i) < opts.atol_vec.size() ? opts.atol_vec[static_cast<size_t>(i)]
                                                         : opts.atol;
}

// The size below which the "scaled" criterion counts a species as nothing
// (issue #1001): the smallest of the absolute tolerances. None under
// "residual".
static double ss_negative_slack(const SteadyStateOptions &opts) {
    if (!opts.criterion_by_distance)
        return 0.0;
    double least = opts.atol;
    for (double a : opts.atol_vec)
        least = std::min(least, a);
    return least;
}

// The finest rtol the "scaled" criterion asks for (issue #1001): a run taken
// on for 1e6 does not tell a move finer than that from its own error. Asked for
// 1e-12, the runs from egfr_net_red's, Kocieniewski_2012's, SHP2_base_model's
// and Motivating_example's steady states moved them 3 to 5 tolerances.
static constexpr double kCriterionRtolLeast = 1e-10;

// Species i's tolerance under "scaled" at a value of `yi` (issue #1001):
// rtol·|y_i| + atol_i, with the march's own tolerances, so that the test asks
// of a state what the integrator resolves, but atol_i no more than rtol times
// `largest`, the largest species of the state measured. steady_state() gives
// the march, by default, the smaller of what atol="auto" derives and the
// scalar 1e-8: no looser than the residual test's march, and in a model in
// small units no coarser than the model. Derived from the start alone, a
// species that starts at 0 beside one at 1e8 was held to 1 (X = 0.83 returned
// for 0.874), and one that decays from 1e7 to 7e-4 to 0.1. Where every species
// starts at 0 the start has no size, and without the cap 0 -> X at 1e-9, X -> 0
// at 1 was returned at x = 0.69e-9. The rtol is kCriterionRtolLeast at least.
static double ss_scaled_tolerance(const SteadyStateOptions &opts, int i, double yi,
                                  double largest) {
    const double rtol = std::max(opts.rtol, kCriterionRtolLeast);
    return rtol * std::abs(yi) + std::min(ss_species_atol(opts, i), rtol * largest);
}

// The largest species, measured or not, of `y` (and of `y + delta`, where
// given) and of the state the solve started at: what ss_scaled_tolerance caps
// atol at. Of the measured ones alone, a model draining into a masked sink had
// none but what it drained to nothing.
static double ss_largest_species(const NetworkModel &model, const SteadyStateOptions &opts,
                                 const double *y, const double *delta = nullptr) {
    double largest = opts.criterion_start_size;
    for (int i = 0; i < model.n_species(); ++i) {
        if (model.species()[i].fixed)
            continue;
        const auto ui = static_cast<size_t>(i);
        largest = std::max(largest, std::abs(y[ui]));
        if (delta)
            largest = std::max(largest, std::abs(y[ui] + delta[ui]));
    }
    return largest;
}

// Whether each conserved total at `y` is the one the solve started with
// (SteadyStateOptions::start_state), to within the tolerances of its members
// that move, rtol·|y_i| + atol_i as ss_scaled_tolerance has them (issue
// #2198). The march keeps a total only to its own tolerance, and a march of
// 1e6 drifted off one of BIOMD0000000211's by 2.9 times that. True with no
// law; false where the start was not recorded.
static bool ss_keeps_start_totals(const NetworkModel &model, const SteadyStateOptions &opts,
                                  const double *y) {
    const auto &cl = model.conservation_laws();
    if (cl.empty())
        return true;
    const int ns = model.n_species();
    if (static_cast<int>(opts.start_state.size()) != ns)
        return false;
    const double largest = ss_largest_species(model, opts, y);
    for (int k = 0; k < cl.n_laws; ++k) {
        const auto &row = cl.coefficients[static_cast<size_t>(k)];
        double moved = 0.0;
        double allowed = 0.0;
        for (int i = 0; i < ns; ++i) {
            const double c = row[static_cast<size_t>(i)];
            if (c == 0.0 || model.species()[i].fixed)
                continue;
            moved += c * (y[i] - opts.start_state[static_cast<size_t>(i)]);
            allowed += std::abs(c) * ss_scaled_tolerance(opts, i, y[i], largest);
        }
        if (!(std::abs(moved) <= allowed))
            return false;
    }
    return true;
}

// Whether a state the parity test refuses is at a root all the same, to the
// precision its rates can be had in (issue #2198). The parity test is a number
// in the model's units, and on a stiff model it is below what double
// precision leaves of f at the root itself: eps·||Σ_j |J_ij·y_j|||_2/n, the
// rounding of the terms each rate is summed from, is 6.2e-9 at
// BIOMD0000000019's steady state and 2.6e-9 at MODEL1510230005's, over tol =
// 1e-9. Whether such a model converged was then a matter of how the last step
// of a march rounded: compiled or interpreted, factored by KLU or by the dense
// LU, the same model came back converged on one and not on another, at the
// same state to within 0.003 tolerances, and a polish that took the state to
// the root to rounding was thrown away. Asked of the polish
// (accept_at_rounding) and of the state a solve returns (find_steady_state),
// under "scaled" and where the Newton step is had:
//
//   - each conserved total is the one the solve started with
//     (ss_keeps_start_totals). The step keeps a state's own totals, and a
//     march that drifted off them is at the root of others;
//   - every kept rate is what rounding left of its terms
//     (ss_rates_are_rounding: within kFdNoiseFactor of its floor);
//   - the Newton step to the root moves no species by more than its
//     tolerance (`distance` where the caller has it, else
//     ss_newton_distance), a finite step: where the reduced matrix is
//     singular the step says nothing, and rates at rounding do not place a
//     root. MODEL1102210001's floor is 5.1e-4 (species reach 5e19), and its
//     "newton" states, 6.5 to 13 tolerances from the steady state at a
//     residual of 1.8e-4, have a step of +inf.
//
// Not asked under "residual", which is BNG2.pl's test and nothing else, nor
// above kNewtonDistanceMost unknowns, where no step is taken.
static bool ss_at_root_to_rounding(NetworkModel &model, SteadyStateRhs &rhs,
                                   const SteadyStateOptions &opts, const ResidualSubspace &sub,
                                   const double *y, double residual, const double *distance) {
    if (!opts.criterion_by_distance || !std::isfinite(residual))
        return false;
    if (distance != nullptr && !(std::isfinite(*distance) && *distance <= 1.0))
        return false;
    if (!ss_keeps_start_totals(model, opts, y))
        return false;
    if (!ss_rates_are_rounding(model, rhs, opts, sub, y, sub.included))
        return false;
    const double step =
        distance != nullptr ? *distance : ss_newton_distance(model, rhs, opts, sub, y);
    return std::isfinite(step) && step <= 1.0;
}

// Do two candidate steady states agree to AGREE_RTOL? Used by the two-tier
// solver (GH #27 Bug 2) to accept a KINSOL root only once it is *seed-stable*:
// two Newton solves from successively tighter integration bursts landing on the
// same state. The floor `1e-6*max|b|` keeps near-zero species (relative diff
// explodes as a component → 0) from dominating; this is the scale-robust analog
// of the benchmark's XCHECK metric.
static bool ss_states_agree(const std::vector<double> &a, const std::vector<double> &b,
                            double agree_rtol) {
    if (a.size() != b.size())
        return false;
    double maxabs = 0.0;
    for (double v : a)
        maxabs = std::max(maxabs, std::abs(v));
    for (double v : b)
        maxabs = std::max(maxabs, std::abs(v));
    const double floor = 1e-6 * std::max(maxabs, 1e-300);
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double denom = floor + std::abs(b[i]);
        worst = std::max(worst, std::abs(a[i] - b[i]) / denom);
    }
    return worst < agree_rtol;
}

// How close to singular was the factored matrix? min|U_jj| / max|U_jj| read off
// the U diagonal of an in-place LU (both SUNLinSol_Dense and SUNLinSol_LapackDense
// leave the factors in the SUNMatrix data, column-major, so A[j*n+j] is U_jj).
//
// Why this is worth reporting (issue #63). dY_ss/dp = -J⁻¹·(∂f/∂p) is only
// defined when the (reduced) Jacobian at the root has full rank. When it is not,
// the returned matrix is whatever the LU made of a singular system, and nothing
// else on the result says so — the finite-difference Jacobian this predates
// carried ~sqrt(eps) noise that perturbed the singular direction just enough to
// return a finite, modest-looking, entirely meaningless answer. An exact
// analytical Jacobian does not launder that.
//
// Read this as a diagnostic, NOT as a rank test, and do not build a refusal on
// it. Two measurements on the 585-model ode_fullnet corpus say why:
//
//   * min|U_jj|/max|U_jj| is not rank-revealing. Before the conservation-law
//     reduction was repaired (see detect_conservation_laws in model_builder.cpp),
//     97 of 419 solvable models had a genuinely rank-deficient reduced Jacobian,
//     and the two populations OVERLAPPED across five decades: full-rank models ran
//     down to 1.5e-13 while rank-deficient ones reached 1.7e-8. The best single
//     threshold still misclassified 6; the shipped 1e-8 misclassified 10. The
//     six-orders-of-magnitude separation the first version of this comment
//     claimed was an artifact of an eight-model sample.
//   * Most of what it was flagging was not the model. IGF1R_model_v1 (rank
//     578/579), Reduced_IGF1R_hela (546/549) and fceri_fyn (1274/1276) were
//     singular because the reduction picked a dependent-species set it could not
//     solve for, not because their steady states were continua. With that fixed
//     all three are full rank and well conditioned (1.5e-3, 4.7e-3, 1.6e-4), and
//     their dY_ss/dp now matches a finite difference of the steady state itself.
//
// What remains below the floor is a real minority, so the warning still earns
// its place. A refusal would need a rank-revealing factorization or a proper
// condition estimator (LAPACK dgecon), not this ratio.
//
// One caution on reading a small value here, learned from lanl/bngsim#176. For a
// matrix that is EXACTLY singular in exact arithmetic, this ratio does not
// measure conditioning at all — it measures which way the last pivot happened to
// round, and the two outcomes are on opposite sides of a branch: a clean 0.0
// takes the caller to the non-finite refusal, while a denormal-ish 1e-17 looks
// like a merely ill-conditioned answer. tests/data/nested_derived_rate_const.net
// is such a model (equilibrium set a line; reduced Jacobian exactly singular),
// and on one macOS/Accelerate build it reports 0.00e+00 under SUNDIALS' built-in
// GETRF and 1.26e-17 under LAPACK dgetrf — same machine, same arithmetic width.
// So a value at or below eps says "singular, and the LU rounded"; only a value
// comfortably above eps is reporting conditioning. Do not use such a model to
// exercise the warning path.
static double lu_diag_rcond(const double *lu, int n) {
    if (n <= 0)
        return 0.0;
    double dmin = std::abs(lu[0]);
    double dmax = dmin;
    for (int j = 1; j < n; ++j) {
        const double d = std::abs(lu[static_cast<size_t>(j) * n + j]);
        dmin = std::min(dmin, d);
        dmax = std::max(dmax, d);
    }
    if (!(dmax > 0.0) || !std::isfinite(dmax) || !std::isfinite(dmin))
        return 0.0;
    return dmin / dmax;
}

// Build the dense direct linear solver for an n×n steady-state system, applying
// the GH #84 gate (bngsim/lapack_dense_linsol.hpp). This is the whole story for
// the KINSOL polish and the sensitivity solve, which factor the *reduced*
// matrix and have no sparse route; the march reaches it only when
// ss_use_sparse_linsol says dense (issue #128).
//
// `force_dense` is the caller's force_dense_linear_solver, passed on for parity
// with CvodeSimulator::Impl::choose_linear_solver_kind. The gate is opt-in and
// does not currently consult it (nor density; n only against the gate's minimum
// size) — it is threaded through so the two solvers cannot answer this question
// from different inputs if it ever does.
//
// `fill_routed` is ss_fill_routed_dense() for the march's full system: a model the
// LU-fill test moved off KLU factors with the BLAS solver from its first call,
// exactly as run() does. The reduced systems of the polish and the sensitivity
// solve never had a sparse route and keep the gate above.
static SUNLinearSolver ss_make_dense_linsol(N_Vector v, SUNMatrix A, SUNContext ctx,
                                            NetworkModel &model, int n, bool force_dense = false,
                                            bool fill_routed = false) {
    if (fill_routed)
        return make_fill_routed_dense_linear_solver(v, A, ctx);
    const bool use_lapack = should_use_lapack_dense(n, model.jacobian_sparsity().density,
                                                    /*force_dense=*/force_dense);
    return make_dense_linear_solver(v, A, ctx, use_lapack);
}

// Did the LU-fill test (bngsim/sparse_jacobian.hpp) move the march off KLU? The
// same predicate CvodeSimulator::Impl::fill_routed_dense asks, from the same inputs.
static bool ss_fill_routed_dense(NetworkModel &model, const SteadyStateOptions &opts, int ns) {
    return fill_routes_to_dense(model.jacobian_sparsity(), ns,
                                routing_lu_fill(model, ns, opts.jacobian), opts.jacobian,
                                opts.force_dense_linear_solver, opts.force_sparse_linear_solver);
}

// Does the CVODE march factor with KLU rather than densely (issue #128)?
//
// The shared rule run() takes (bngsim/sparse_jacobian.hpp) — same threshold,
// same density test, same force flags — and then one requirement of its own:
// something to fill the CSC values with. KLU cannot fall back on CVODE's
// built-in difference quotient, which covers dense and banded matrices only, so
// a sparse route needs either the closed form or a graph coloring, and a
// pattern with no structural nonzero has neither.
//
// Such a pattern reaches this check only under force_sparse_linear_solver: the
// shared rule's automatic test sends it to the dense solver (issue #1296).
// run() takes that request, on KLU with the closed form and with a refusal by
// name under jacobian="fd". The march declines it and factors densely, exactly
// as it did before #128: f(y) ≡ 0 is a steady state, which solves immediately.
//
// One predicate, so the marcher and the reported name cannot disagree about
// what ran.
static bool ss_use_sparse_linsol(NetworkModel &model, const SteadyStateRhs &rhs,
                                 const SteadyStateOptions &opts, int ns) {
    const auto &sp = model.jacobian_sparsity();
    if (!route_to_sparse_linear_solver(sp, ns, opts.jacobian, opts.force_dense_linear_solver,
                                       opts.force_sparse_linear_solver,
                                       routing_lu_fill(model, ns, opts.jacobian))) {
        return false;
    }
    // A closed form fills any pattern; otherwise it takes a coloring, which
    // every pattern with a structural nonzero has (a fully dense one degenerates
    // to one column per color, which is correct and merely not a speedup).
    return ss_install_solver_jacobian(rhs, opts) ? sp.nnz > 0
                                                 : model.ensure_jacobian_coloring().has_coloring();
}

// What the march factored with, for SteadyStateResult::linear_solver.
static const char *ss_linear_solver_name(NetworkModel &model, const SteadyStateRhs &rhs,
                                         const SteadyStateOptions &opts, int ns) {
    if (ss_use_sparse_linsol(model, rhs, opts, ns)) {
        return "klu";
    }
    return ss_fill_routed_dense(model, opts, ns) ||
                   should_use_lapack_dense(ns, model.jacobian_sparsity().density,
                                           opts.force_dense_linear_solver)
               ? "lapack-dense"
               : "dense";
}

// ---------------------------------------------------------------------------
// Tier 1: CVODE integration with early termination
// ---------------------------------------------------------------------------

// Run a SUNDIALS callback body without letting an exception escape into C
// frames (issue #589): park the first one on the user data and return -1, the
// unrecoverable-failure code of both CVODE and KINSOL. rethrow_ss_callback_error
// raises it once the solver call returns. The steady-state twin of
// guard_cvode_callback in src/cvode_impl.hpp.
template <class Data, class Body> static int guard_ss_callback(void *ud, Body &&body) noexcept {
    try {
        return body();
    } catch (...) {
        auto *data = static_cast<Data *>(ud);
        if (data != nullptr && !data->callback_error) {
            data->callback_error = std::current_exception();
        }
        return -1;
    }
}

template <class Data> static void rethrow_ss_callback_error(Data &data) {
    if (data.callback_error) {
        std::exception_ptr err = data.callback_error;
        data.callback_error = nullptr;
        std::rethrow_exception(err);
    }
}

// The march's state clamped as the time course clamps it (GH #135), over the
// slots issue #706 allows (bngsim/nonneg_clamp.hpp).
static const double *ss_clamped_state(SteadyStateUserData *data, const double *y) {
    if (data->nonneg_mask.size() != static_cast<std::size_t>(data->model->n_species()))
        data->nonneg_mask = nonneg_clamp_mask_of(*data->model);
    clamp_nonneg_into(data->nonneg_mask, y, data->nonneg_scratch);
    return data->nonneg_scratch.data();
}

// The time course's second reading (clamp_state_near_zero, issue #1340), for
// where f or the Jacobian at ss_clamped_state is still NaN: that state, with
// each slot the mask leaves alone that is below 0 by less than the march's
// atol read at 0 too. Null where no slot is in that band. The run test is
// taken over a budget of steps (take_on_for), so a slot taken on down through
// the band there ends with those steps, not on a wall clock, and it needs no
// counterpart to the time course's drained_through_band.
static const double *ss_near_zero_state(SteadyStateUserData *data, const double *y) {
    ss_clamped_state(data, y);
    if (!read_near_zero_into(data->nonneg_mask, y, data->nonneg_atol, data->nonneg_scratch))
        return nullptr;
    return data->nonneg_scratch.data();
}

// The time course's narrowed readings (read_narrowed, issue #1661), taken
// before ss_clamped_state and ss_near_zero_state: only the slots a row in
// data->nonneg_bad_rows reads put at 0, then the band slots such a row reads
// too, and the slots restore_where_finite can put back (read_narrowed_into).
// True where one is finite (`read_at` left it where the callback keeps it);
// false where none is, and the callback then reads as before.
template <class ReadAt>
static bool ss_read_narrowed(SteadyStateUserData *data, const double *y, ReadAt &&read_at) {
    if (data->nonneg_mask.size() != static_cast<std::size_t>(data->model->n_species()))
        data->nonneg_mask = nonneg_clamp_mask_of(*data->model);
    if (!data->nonneg_rows_built) {
        data->nonneg_rows =
            slots_read_by_row(data->model->jacobian_sparsity(), data->model->n_species());
        data->nonneg_rows_built = true;
    }
    // The band follows a NaN only, as it does on the full clamp below: an
    // infinity is refused (ss_eval_rhs).
    return read_narrowed_into(data->nonneg_mask, data->nonneg_rows, data->nonneg_bad_rows, y,
                              data->nonneg_atol, data->nonneg_scratch, data->nonneg_read,
                              data->nonneg_kept, nullptr, /*band_after_infinite=*/false, read_at);
}

// A NaN, and no infinity, in v: the reading the run test retries
// (bngsim/nonneg_clamp.hpp's read_values, which the time course reads too).
static bool ss_reads_nan_only(const double *v, std::size_t n) {
    return read_values(v, n) == ClampReading::nan_only;
}

// f for the march. In the run test (clamp_nonfinite), with the time course's
// GH #135 retry (issue #1357): where f is NaN, it is taken again at the
// nonnegative-clamped state, and only then, so a model whose f is finite is
// run as before to the bit. An infinite f is left as it was: the time course
// spares a slot it reads at a pole (spare_at_pole, BIOMD0000000338), and a run
// test that met one was refused before and still is. A species at 0 that a
// corrector iterate takes an ulp below it makes a fractional power of it NaN,
// for any step: glioblastoma_egfrviii raises AKT(s~P) to 3.5, and the compiled
// march came to it at exactly 0 on x86-64 Linux. CVODE could not take one step
// from there on either Jacobian, the run test measured inf, and a state at
// residual 2e-40 was refused, though Simulator.run from it, which clamps, moves
// nothing. The march itself is left unclamped: its residual is not clamped,
// and a march that went on through such a state ended at one where the
// residual was NaN.
static void ss_eval_rhs(SteadyStateUserData *data, double t, const double *y, double *ydot) {
    data->rhs->eval(t, y, ydot);
    const auto un = static_cast<std::size_t>(data->model->n_species());
    if (data->clamp_nonfinite && ss_reads_nan_only(ydot, un)) {
        nonfinite_rows_of_f(ydot, un, data->nonneg_bad_rows);
        auto read_at = [&](const double *x) {
            data->rhs->eval(t, x, ydot);
            return read_values(ydot, un);
        };
        if (ss_read_narrowed(data, y, read_at))
            return; // issue #1661
        data->rhs->eval(t, ss_clamped_state(data, y), ydot);
        if (ss_reads_nan_only(ydot, un)) {
            if (const double *z = ss_near_zero_state(data, y))
                data->rhs->eval(t, z, ydot);
        }
    }
}

static int cvode_ss_rhs_body(sunrealtype t, N_Vector y, N_Vector ydot, void *ud) {
    auto *data = static_cast<SteadyStateUserData *>(ud);
    ss_eval_rhs(data, static_cast<double>(t), N_VGetArrayPointer(y), N_VGetArrayPointer(ydot));
    return 0;
}

static int cvode_ss_rhs(sunrealtype t, N_Vector y, N_Vector ydot, void *ud) {
    return guard_ss_callback<SteadyStateUserData>(
        ud, [&] { return cvode_ss_rhs_body(t, y, ydot, ud); });
}

// The march's Jacobian: the closed form the same object already carries (issue
// #127), compiled or interpreted, straight into the dense matrix's column-major
// data array — the layout SteadyStateRhs::fill_dense_jacobian writes and the one
// SUNDenseMatrix stores. Installed by SteadyStateMarcher's constructor; without
// it CVODE differences its own, at one RHS evaluation per species per setup.
//
// The mirror of CvodeSimulator's cvode_analytical_dense_jac / cvode_codegen_
// dense_jac. In the run test, with their GH #135 retry, as f has it there
// (ss_eval_rhs, issue #1357): a Jacobian with a NaN and no infinity is filled
// again at the clamped state. CVODE takes it at its prediction, which a species
// at 0 that falls puts below 0 at the first step: glioblastoma_egfrviii's
// AKT(s~P), at exactly 0 on x86-64 Linux with f = -1e-39, where
// d/dx x^3.5 = 3.5·x^2.5 is NaN.
static int cvode_ss_dense_jac_body(sunrealtype t, N_Vector y, N_Vector /*fy*/, SUNMatrix J,
                                   void *ud, N_Vector /*tmp1*/, N_Vector /*tmp2*/,
                                   N_Vector /*tmp3*/) {
    auto *data = static_cast<SteadyStateUserData *>(ud);
    const auto un = static_cast<std::size_t>(data->model->n_species());
    data->rhs->fill_dense_jacobian(static_cast<double>(t), N_VGetArrayPointer(y),
                                   SUNDenseMatrix_Data(J));
    if (data->clamp_nonfinite && ss_reads_nan_only(SUNDenseMatrix_Data(J), un * un)) {
        nonfinite_rows_of_dense(SUNDenseMatrix_Data(J), un, data->nonneg_bad_rows);
        auto read_at = [&](const double *x) {
            data->rhs->fill_dense_jacobian(static_cast<double>(t), x, SUNDenseMatrix_Data(J));
            return read_values(SUNDenseMatrix_Data(J), un * un);
        };
        if (ss_read_narrowed(data, N_VGetArrayPointer(y), read_at))
            return 0; // issue #1661
        data->rhs->fill_dense_jacobian(static_cast<double>(t),
                                       ss_clamped_state(data, N_VGetArrayPointer(y)),
                                       SUNDenseMatrix_Data(J));
        if (ss_reads_nan_only(SUNDenseMatrix_Data(J), un * un)) {
            if (const double *z = ss_near_zero_state(data, N_VGetArrayPointer(y)))
                data->rhs->fill_dense_jacobian(static_cast<double>(t), z, SUNDenseMatrix_Data(J));
        }
    }
    return 0;
}

static int cvode_ss_dense_jac(sunrealtype t, N_Vector y, N_Vector fy, SUNMatrix J, void *ud,
                              N_Vector tmp1, N_Vector tmp2, N_Vector tmp3) {
    return guard_ss_callback<SteadyStateUserData>(
        ud, [&] { return cvode_ss_dense_jac_body(t, y, fy, J, ud, tmp1, tmp2, tmp3); });
}

// f at a state the solver never asked about (issue #1002), through the solver's
// own callback `call(out)`, leaving no exception parked that the solve would
// rethrow. False where it fails or is not finite there.
template <class Data, class Call>
static bool ss_dq_side_point(Data *data, N_Vector f, Call &&call) {
    const bool had_error = static_cast<bool>(data->callback_error);
    const int rc = call(f);
    if (!had_error) {
        data->callback_error = nullptr;
    }
    if (rc != 0) {
        return false;
    }
    const double *fd = N_VGetArrayPointer(f);
    const sunindextype n = N_VGetLength(f);
    for (sunindextype i = 0; i < n; ++i) {
        if (!std::isfinite(fd[i])) {
            return false;
        }
    }
    return true;
}

// The march with no closed form to install (issue #1002): the quotient CVODE
// would difference, formed by bngsim with the jump test (bngsim/dq_jacobian.hpp).
static int cvode_ss_dense_dq_jac_body(sunrealtype t, N_Vector y, N_Vector fy, SUNMatrix J, void *ud,
                                      N_Vector tmp1, N_Vector tmp2, N_Vector tmp3) {
    auto *data = static_cast<SteadyStateUserData *>(ud);
    int mended = 0;
    const int rc = cvode_dense_dq_past_jumps(
        data->dq_cvode_mem, y, fy, J, tmp1, tmp2, tmp3, data->dq_scratch,
        [&](N_Vector out) { return cvode_ss_rhs(t, y, out, ud); },
        [&](N_Vector out) {
            return ss_dq_side_point(data, out,
                                    [&](N_Vector o) { return cvode_ss_rhs(t, y, o, ud); });
        },
        &mended);
    if (mended > 0 && data->dq_debug) {
        std::fprintf(stderr,
                     "[jac] steady-state march dense DQ t=%.17g: %d entries step across a jump\n",
                     static_cast<double>(t), mended);
    }
    return rc;
}

static int cvode_ss_dense_dq_jac(sunrealtype t, N_Vector y, N_Vector fy, SUNMatrix J, void *ud,
                                 N_Vector tmp1, N_Vector tmp2, N_Vector tmp3) {
    return guard_ss_callback<SteadyStateUserData>(
        ud, [&] { return cvode_ss_dense_dq_jac_body(t, y, fy, J, ud, tmp1, tmp2, tmp3); });
}

#ifdef BNGSIM_HAS_KLU
// The same Jacobian, written into the CSC values KLU factors (issue #128), for a
// march the routing rule sent to the sparse linear solver. The structure has to
// be reinstalled first: CVODE may SUNMatZero() before the callback, and
// SUNMatZero_Sparse clears the index arrays along with the values.
//
// In the run test, with the GH #135 retry, as cvode_ss_dense_jac has it.
static int cvode_ss_sparse_jac_body(sunrealtype t, N_Vector y, N_Vector /*fy*/, SUNMatrix J,
                                    void *ud, N_Vector /*tmp1*/, N_Vector /*tmp2*/,
                                    N_Vector /*tmp3*/) {
    auto *data = static_cast<SteadyStateUserData *>(ud);
    const auto &sp = data->model->jacobian_sparsity();
    install_csc_structure(SUNSparseMatrix_IndexPointers(J), SUNSparseMatrix_IndexValues(J), sp);
    data->rhs->fill_sparse_jacobian(static_cast<double>(t), N_VGetArrayPointer(y),
                                    SUNSparseMatrix_Data(J));
    const auto nnz = static_cast<std::size_t>(sp.nnz);
    if (data->clamp_nonfinite && ss_reads_nan_only(SUNSparseMatrix_Data(J), nnz)) {
        nonfinite_rows_of_pattern(SUNSparseMatrix_Data(J), sp,
                                  static_cast<std::size_t>(data->model->n_species()),
                                  data->nonneg_bad_rows);
        auto read_at = [&](const double *x) {
            data->rhs->fill_sparse_jacobian(static_cast<double>(t), x, SUNSparseMatrix_Data(J));
            return read_values(SUNSparseMatrix_Data(J), nnz);
        };
        if (ss_read_narrowed(data, N_VGetArrayPointer(y), read_at))
            return 0; // issue #1661
        data->rhs->fill_sparse_jacobian(static_cast<double>(t),
                                        ss_clamped_state(data, N_VGetArrayPointer(y)),
                                        SUNSparseMatrix_Data(J));
        if (ss_reads_nan_only(SUNSparseMatrix_Data(J), nnz)) {
            if (const double *z = ss_near_zero_state(data, N_VGetArrayPointer(y)))
                data->rhs->fill_sparse_jacobian(static_cast<double>(t), z, SUNSparseMatrix_Data(J));
        }
    }
    return 0;
}

static int cvode_ss_sparse_jac(sunrealtype t, N_Vector y, N_Vector fy, SUNMatrix J, void *ud,
                               N_Vector tmp1, N_Vector tmp2, N_Vector tmp3) {
    return guard_ss_callback<SteadyStateUserData>(
        ud, [&] { return cvode_ss_sparse_jac_body(t, y, fy, J, ud, tmp1, tmp2, tmp3); });
}

// A sparse-routed march with no closed form to install: the Curtis-Powell-Reid
// colored difference quotient, at one RHS evaluation per COLOR rather than per
// species. Not an optimization but a requirement — CVODE's built-in difference
// quotient covers dense and banded matrices only, so a sparse matrix with no
// Jacobian callback fails linear-solver initialization outright.
//
// It differences the march's OWN right-hand side (SteadyStateRhs::eval, compiled
// when a codegen artifact is attached), not NetworkModel::compute_derivs — the
// matrix therefore belongs to the system being integrated even when the two
// backends differ. cvode_colored_jac on the time-course path predates the
// codegen RHS and still differences the interpreted one.
//
// Unlike the time-course quotient, this one leaves the jump test (issue #1002)
// off. Its frozen iteration changes the march's path and not where it ends: in
// 24 variants of a model with three basins started on a jump, and every model
// of that issue's tests, the march on this quotient ended where the closed
// form's did, and KLU's ordering kept a species held at 0 there.
static int cvode_ss_colored_jac_body(sunrealtype t, N_Vector y, N_Vector fy, SUNMatrix J, void *ud,
                                     N_Vector tmp1, N_Vector /*tmp2*/, N_Vector /*tmp3*/) {
    auto *data = static_cast<SteadyStateUserData *>(ud);
    const int ns = data->model->n_species();
    // Bare accessor: the marcher materialized the coloring before installing
    // this callback, and the materialized value never changes afterward.
    const auto &sp = data->model->jacobian_sparsity();

    install_csc_structure(SUNSparseMatrix_IndexPointers(J), SUNSparseMatrix_IndexValues(J), sp);

    // Each column's step as the march's dense quotient takes it, on its error
    // weights (in tmp1, CVODE's scratch for this callback) and its step (#1254),
    // so the two routes of one march form one matrix.
    const double *ewt = nullptr;
    sunrealtype min_inc = 1.0;
    if (data->dq_cvode_mem != nullptr &&
        cvode_dq_min_inc(data->dq_cvode_mem, fy, tmp1, ns, &min_inc)) {
        ewt = N_VGetArrayPointer(tmp1);
    }

    // Sized once, when the callback was selected, so this hot path allocates
    // nothing per Jacobian evaluation. f as the march takes it (ss_eval_rhs),
    // so the quotient is formed from the f that fy is.
    colored_fd_jacobian(
        sp, ns, static_cast<double>(t), N_VGetArrayPointer(y), N_VGetArrayPointer(fy),
        SUNSparseMatrix_Data(J), data->fd_y_pert.data(), data->fd_fy_pert.data(),
        data->fd_h_vals.data(),
        [data](double tt, const double *yy, double *ydot) {
            ss_eval_rhs(data, tt, yy, ydot);
            return 0; // cvode_ss_rhs's code
        },
        nullptr, nullptr, ewt, min_inc);
    return 0;
}

static int cvode_ss_colored_jac(sunrealtype t, N_Vector y, N_Vector fy, SUNMatrix J, void *ud,
                                N_Vector tmp1, N_Vector tmp2, N_Vector tmp3) {
    return guard_ss_callback<SteadyStateUserData>(
        ud, [&] { return cvode_ss_colored_jac_body(t, y, fy, J, ud, tmp1, tmp2, tmp3); });
}
#endif // BNGSIM_HAS_KLU

// The march's root function (issue #904): the SBML loader's discontinuity
// triggers and then the residuals of the rate-law conditions over model state,
// read as run()'s root function reads them. The
// state goes to the observables and the functions and not to the species,
// whose values the solve reads afterwards as where it started (the Newton seed,
// the conservation totals).
static int cvode_ss_root_fn(sunrealtype t, N_Vector y, sunrealtype *gout, void *user_data) {
    return guard_ss_callback<SteadyStateUserData>(user_data, [&] {
        auto *ud = static_cast<SteadyStateUserData *>(user_data);
        NetworkModel *mdl = ud->model;
        const double *y_ptr = N_VGetArrayPointer(y);
        mdl->update_observables(y_ptr);
        mdl->evaluate_functions(static_cast<double>(t));
        if (mdl->uses_rateof()) {
            mdl->refresh_rateof_derivs(static_cast<double>(t), y_ptr);
            mdl->evaluate_functions(static_cast<double>(t));
        }
        auto &eval = mdl->evaluator();
        std::size_t k = 0;
        if (ud->discontinuity_roots != nullptr) {
            for (int idx : *ud->discontinuity_roots) {
                gout[k++] = eval.evaluate(idx) - 0.5;
            }
        }
        if (ud->state_switch_roots != nullptr) {
            for (int idx : *ud->state_switch_roots) {
                gout[k++] = eval.evaluate(idx);
            }
        }
        return 0;
    });
}

// The previous engine under the march: CVODE, one internal step at a time, on the right-hand side
// as it is, whose switches read the state live.
class LiveStepper final : public SteadyStepper {
  public:
    // How many crossings of a rate-law condition one session restarts on
    // (issue #904) before it roots them no more. A state that slides along a
    // threshold, its rate switching on one side and off the other, crosses it
    // every few steps for as long as the march lasts; past this many it is
    // marched as it was before roots, over the switch.
    static constexpr int MAX_ROOT_RESTARTS = 1000;

    LiveStepper(NetworkModel &model, SteadyStateRhs &rhs, const SteadyStateOptions &opts)
        : ud_{&rhs, &model}, ns_(model.n_species()) {

        if (!ctx_) {
            throw std::runtime_error(sun_context_failure(ctx_, " (steady_state)"));
        }
        if (g_ss_quiet_attempt) {
            SUNLogger logger = nullptr;
            if (SUNContext_GetLogger(ctx_, &logger) == SUN_SUCCESS && logger != nullptr) {
                SUNLogger_SetErrorFilename(logger, bngsim::null_device);
            }
        }

        y_ = NVectorGuard(N_VNew_Serial(ns_, ctx_));
        double *y_data = y_.data();
        for (int i = 0; i < ns_; ++i) {
            y_data[i] = model.species()[i].concentration;
        }

        cvode_mem_ = CvodeMemGuard(CVodeCreate(CV_BDF, ctx_));
        if (CVodeInit(cvode_mem_, cvode_ss_rhs, 0.0, y_) != CV_SUCCESS) {
            throw std::runtime_error("CVodeInit failed (steady_state)");
        }
        guard_newton(cvode_mem_, cvode_ss_rhs, y_);

        // Scalar atol, the per-species vector when the caller supplied one
        // (issue #196), or the tracking rule over that vector (issue #213). The
        // convergence test below is unaffected by all three — it is
        // ||f(y)||_2/n_species against opts.tol, a norm with no per-species
        // reading. What tracking changes is the accuracy of the state the march
        // ARRIVES at: a species decaying toward zero is under its own atol long
        // before the residual norm settles, so without it the reported root
        // holds that species' noise floor rather than its value.
        ud_.atol_tracking = make_atol_tracking(opts.rtol, opts.atol_vec, opts.atol_track_decades);
        apply_cvode_tolerances(cvode_mem_, ctx_, opts.rtol, opts.atol, opts.atol_vec, ns_,
                               ud_.atol_tracking.active() ? ss_tracking_ewt : nullptr);
        ud_.nonneg_atol.resize(static_cast<std::size_t>(ns_));
        for (int i = 0; i < ns_; ++i)
            ud_.nonneg_atol[static_cast<std::size_t>(i)] = ss_species_atol(opts, i);
        CVodeSetUserData(cvode_mem_, &ud_);
        CVodeSetMaxNumSteps(cvode_mem_, opts.max_steps);

        setup_linear_solver(model, rhs, opts);

        // Issue #904: a rate law switched by a condition over model state is
        // constant on each side of its switch, so a step across a narrow window
        // reads it as off at both ends and the window is lost, as it was in
        // run() before #897. Root each residual, once per crossing (`X<1` and
        // `X<=1` are one). An SBML model's conditions come as the loader's
        // discontinuity triggers instead (GH #72), which run() roots as well;
        // they are rooted here too, or a piecewise window in a kinetic law is
        // still stepped over on the way to the steady state.
        discontinuity_roots_ = model.discontinuity_triggers();
        std::unordered_set<std::string> crossings;
        for (const std::string &condition : opts.state_switch_conditions) {
            const NetworkModel::StateSwitch *sw = model.state_switch(condition);
            if (sw != nullptr && crossings.insert(sw->residual_source).second) {
                state_switch_roots_.push_back(sw->residual_expr_idx);
            }
        }
        const std::size_t n_roots = discontinuity_roots_.size() + state_switch_roots_.size();
        if (n_roots > 0) {
            ud_.discontinuity_roots = &discontinuity_roots_;
            ud_.state_switch_roots = &state_switch_roots_;
            if (CVodeRootInit(cvode_mem_, static_cast<int>(n_roots), cvode_ss_root_fn) !=
                CV_SUCCESS) {
                throw std::runtime_error("CVodeRootInit failed (steady_state)");
            }
            // As run() does for the same roots (register_roots): a residual at
            // exactly zero from the start (`P > 0` over a species that starts at
            // 0) draws a benign "some root functions identically 0" warning, on
            // every solve. This context's warnings go to the null sink, unless
            // the caller set SUNLOGGER_WARNING_FILENAME (issue #1680); errors
            // still come back as flags.
            drop_sundials_warnings(ctx_);
        }
    }

    double time() const override { return static_cast<double>(t_); }
    double *state() override { return y_.data(); }

    void stop_at(double t) override {
        t_stop_ = static_cast<sunrealtype>(t);
        CVodeSetStopTime(cvode_mem_, t_stop_);
    }

    Step step() override {
        // `tout` is NOT the budget (issue #235). In CV_ONE_STEP CVODE returns
        // after one internal step whatever tout is, so tout only picks the
        // integration direction and bounds the FIRST step: cvHin starts from
        // the geometric mean of its bracket, whose upper end is
        // proportional to |tout - t|, making h0 ∝ √tout. Passing t_stop there
        // therefore made a knob documented as "max integration time" set the
        // initial step, and with it the whole trajectory — measurably so:
        // max_time 1e6 vs 2e6 gave h0 1.4901161193847657e-10 vs
        // 2.1073424255447016e-10, exactly √2 apart, and the marches then
        // diverged from step 1 (563 steps to converge vs 124189 and a
        // give-up). The budget is enforced by CVodeSetStopTime (stop_at) and by
        // the march's own loop, which is where a budget belongs.
        const int flag = CVode(cvode_mem_, t_stop_, y_, &t_, CV_ONE_STEP);
        if (flag < 0) {
            // A callback that threw is the cause, not a solver failure to
            // retry on difference quotients: raise it as it was raised.
            rethrow_ss_callback_error(ud_);
            return Step::Failed;
        }
        if (flag == CV_ROOT_RETURN)
            return Step::Root;
        return flag == CV_TSTOP_RETURN ? Step::Stop : Step::Took;
    }

    // Keeps the state and t; discards the step, the order and the BDF history.
    // Tolerances, user data and the linear solver survive CVodeReInit, so the
    // only thing that changes is what the integrator believes about where it
    // has been. The counts are banked first, which CVodeReInit zeroes.
    bool restart() override {
        long int nst = 0, nfe = 0;
        CVodeGetNumSteps(cvode_mem_, &nst);
        CVodeGetNumRhsEvals(cvode_mem_, &nfe);
        steps_before_reinit_ += nst;
        rhs_evals_before_reinit_ += nfe;
        return CVodeReInit(cvode_mem_, t_, y_) == CV_SUCCESS;
    }
    bool put_back() override { return restart(); }

    // Restart on a root the march returned at (issue #904), or, past
    // MAX_ROOT_RESTARTS of them, root no more and go on as the march went
    // before it rooted anything: with its history, over the switch. A fresh
    // start on a threshold the state slides along is what the history spares
    // it; one failed the corrector at hmin there.
    bool restart_on_root() override {
        if (++root_restarts_ > MAX_ROOT_RESTARTS) {
            roots_dropped_ = true;
            return CVodeRootInit(cvode_mem_, 0, nullptr) == CV_SUCCESS;
        }
        return restart();
    }
    int roots() const override { return root_restarts_; }
    bool roots_dropped() const override { return roots_dropped_; }

    // CVodeReInit zeroes CVODE's own counters, so a march that escaped a
    // stagnation (issue #235) would otherwise report only the work done since
    // its last escape — understating the cost of exactly the runs a caller
    // most wants to see the cost of.
    long steps() const override {
        long int nst = 0;
        CVodeGetNumSteps(cvode_mem_, &nst);
        return nst + steps_before_reinit_;
    }
    long rhs_evals() const override {
        long int nfe = 0;
        CVodeGetNumRhsEvals(cvode_mem_, &nfe);
        return nfe + rhs_evals_before_reinit_;
    }

    void allow_error_test_failures(int n) override { CVodeSetMaxErrTestFails(cvode_mem_, n); }
    void clamp_nonfinite() override { ud_.clamp_nonfinite = true; }

  private:
    // The Newton matrix and the solver that factors it.
    //
    // Two decisions, taken the way CvodeSimulator::run takes them:
    //
    //   * dense vs sparse (issue #128) — ss_use_sparse_linsol, the shared
    //     size/density/force-flag rule. Until then this was unconditionally a
    //     SUNDenseMatrix, so the march factored densely on the very models
    //     run() routes to KLU: BaruaBCR_2012 (1122 species) solves in 1.78 s
    //     against the dense 5.59 s, fceri_fyn (1281) in 6.92 s against 13.25 s.
    //   * which Jacobian fills it (issue #127) — ss_install_solver_jacobian,
    //     the same gate tier 2 applies to KINSetJacFn, so a solve does not
    //     difference in one tier and not the other. Until then the march ran
    //     CVODE's internal difference quotient whatever opts.jacobian said, on
    //     models whose closed form is assembled, compiled and loaded in this
    //     very object.
    //
    // The two are independent — the issue #128 attribution ran all four corners
    // and every one returned the same state — except on the sparse route, where
    // "no callback" is not an option: CVODE's built-in difference quotient
    // covers dense and banded matrices only.
    void setup_linear_solver(NetworkModel &model, SteadyStateRhs &rhs,
                             const SteadyStateOptions &opts) {
#ifdef BNGSIM_HAS_KLU
        // ss_use_sparse_linsol has already materialized the coloring when the
        // colored difference quotient is the fill, so the bare accessor below
        // (and in cvode_ss_colored_jac) reads a populated pattern.
        if (ss_use_sparse_linsol(model, rhs, opts, ns_)) {
            const bool analytical = ss_install_solver_jacobian(rhs, opts);
            const auto &sp = model.jacobian_sparsity();

            A_ = SUNMatrixGuard(SUNSparseMatrix(ns_, ns_, sp.nnz, CSC_MAT, ctx_));
            if (!A_) {
                throw std::runtime_error("SUNSparseMatrix failed (steady_state)");
            }
            install_csc_structure(SUNSparseMatrix_IndexPointers(A_),
                                  SUNSparseMatrix_IndexValues(A_), sp);

            LS_ = SUNLinSolGuard(SUNLinSol_KLU(y_, A_, ctx_));
            if (!LS_) {
                throw std::runtime_error("SUNLinSol_KLU failed (steady_state)");
            }
            // AMD, not SUNDIALS' COLAMD (issue #2176), or the solve's own (#2306).
            set_klu_ordering(LS_, opts.klu_ordering);
            CVodeSetLinearSolver(cvode_mem_, LS_, A_);

            if (!analytical) {
                ud_.fd_y_pert.resize(static_cast<size_t>(ns_));
                ud_.fd_fy_pert.resize(static_cast<size_t>(ns_));
                ud_.fd_h_vals.assign(static_cast<size_t>(ns_), 0.0);
                // Each column's step on the march's error weights, as the
                // dense quotient takes it (#1254).
                ud_.dq_cvode_mem = cvode_mem_;
            }
            if (CVodeSetJacFn(cvode_mem_, analytical ? cvode_ss_sparse_jac
                                                     : cvode_ss_colored_jac) != CV_SUCCESS) {
                throw std::runtime_error("CVodeSetJacFn failed (steady_state, sparse)");
            }
            return;
        }
#endif
        A_ = SUNMatrixGuard(SUNDenseMatrix(ns_, ns_, ctx_));
        LS_ = SUNLinSolGuard(ss_make_dense_linsol(y_, A_, ctx_, model, ns_,
                                                  opts.force_dense_linear_solver,
                                                  ss_fill_routed_dense(model, opts, ns_)));
        CVodeSetLinearSolver(cvode_mem_, LS_, A_);

        if (ss_install_solver_jacobian(rhs, opts)) {
            if (CVodeSetJacFn(cvode_mem_, cvode_ss_dense_jac) != CV_SUCCESS) {
                throw std::runtime_error("CVodeSetJacFn failed (steady_state)");
            }
        } else {
            // No closed form: the quotient CVODE would form, with the jump
            // test (issue #1002).
            ud_.dq_cvode_mem = cvode_mem_;
            ud_.dq_debug = std::getenv("BNGSIM_JAC_DEBUG") != nullptr;
            if (CVodeSetJacFn(cvode_mem_, cvode_ss_dense_dq_jac) != CV_SUCCESS) {
                throw std::runtime_error(
                    "CVodeSetJacFn failed (steady_state, difference quotient)");
            }
        }
    }

    SteadyStateUserData ud_;
    int ns_;
    // Declared in construction order; the guards tear down in reverse, so the
    // SUNContext outlives everything created from it.
    SunContextGuard ctx_;
    NVectorGuard y_;
    CvodeMemGuard cvode_mem_;
    SUNMatrixGuard A_;
    SUNLinSolGuard LS_;
    sunrealtype t_ = 0.0;
    sunrealtype t_stop_ = 0.0;
    // Work done before each restart; CVodeReInit resets CVODE's counters, and
    // these carry the total across the resets.
    long int steps_before_reinit_ = 0;
    long int rhs_evals_before_reinit_ = 0;
    // The discontinuity triggers and residuals the march roots (issue #904),
    // which ud_ points at, and the crossings it restarted on.
    std::vector<int> discontinuity_roots_;
    std::vector<int> state_switch_roots_;
    int root_restarts_ = 0;
    bool roots_dropped_ = false;
};

// A CVODE session held across successive marches of the SAME trajectory.
//
// The two-tier solver's burst ladder (solve_by_newton_two_tier) walks one
// trajectory to a progressively tighter residual, so building a SUNContext,
// CVODE memory, dense SUNMatrix and linear solver per rung is pure overhead —
// and worse, it restarts BDF at order 1 with a fresh initial step, discarding
// the step-size/order history the previous rung paid to build up. Holding one
// session across the rungs makes the ladder what its header claims: a single
// march to the tightest rung, not a restart per rung. solve_by_integration is
// then just the one-leg case of the same code.
class SteadyStateMarcher {
  public:
    // Consecutive steps with no meaningful residual improvement before the march
    // decides BDF has been captured and re-initializes (issue #235). Generous on
    // purpose: a slow approach still improves, however gradually, and only a
    // genuinely frozen march trips this. The observed capture holds its residual
    // constant to five significant figures for >100,000 steps, so any threshold
    // in the hundreds separates the two cleanly.
    static constexpr long STAGNATION_STEPS = 400;

    // How many times one march may escape before concluding the model, not the
    // integrator, is what will not settle. A limit cycle would otherwise buy a
    // fresh restart every 400 steps forever.
    static constexpr int MAX_REINITS = 4;

    // Improvement smaller than this counts as none: without it, a residual
    // drifting in the last bits would read as progress and the capture would
    // never be recognized.
    static constexpr double STAGNATION_RTOL = 1e-3;

    // How many of the switches a clock turns start that count again (issue
    // #2058).
    static constexpr int kScheduledResets = 1000;

    SteadyStateMarcher(NetworkModel &model, SteadyStateRhs &rhs, const SteadyStateOptions &opts,
                       const ResidualSubspace &sub)
        : model_(model), rhs_(rhs), opts_(opts), sub_(sub), ns_(model.n_species()),
          stepper_(rhs.engine() != nullptr ? rhs.engine()->stepper(opts, g_ss_quiet_attempt)
                                           : std::make_unique<LiveStepper>(model, rhs, opts)),
          y_(stepper_->state()) {}

    // March forward one internal CVODE step at a time, checking the BNG2.pl
    // parity criterion ||f(y)||_2 / n_species < tol after each step. This is
    // the SAME rule Simulator.run(steady_state=True) applies (run_network -c);
    // the old geometric time-horizon (t = 10, 100, 1000, ...) has been
    // removed so there is one convergence rule everywhere. Each march is capped
    // at max_time of ADDITIONAL simulated time via CVodeSetStopTime, so a
    // non-equilibrating system returns unconverged rather than running forever
    // — and a ladder rung gets exactly the budget it got back when every rung
    // built its own integrator starting from t = 0.
    bool march(double tol, double *residual_out) {
        const double t_stop = stepper_->time() + opts_.max_time;
        stepper_->stop_at(t_stop);

        double *y_data = y_;
        bool converged = false;
        march_failed_ = false;
        march_stalled_ = false;
        departed_ = 0.0;

        // Stagnation escape (issue #235). BDF can reach a configuration where the
        // state, the step size, the order and the accumulated history are
        // mutually self-consistent at a point that is NOT a steady state, and
        // then reproduce it indefinitely: measured on
        // ltype_calcium_discontinuous_jacobian.net, the march held h = 8.091,
        // q = 2, every failure counter frozen and the residual constant at
        // 1.7400e-07 for over 100,000 steps, until the budget ran out. It was not
        // chattering and not struggling — it was captured.
        //
        // The state it was captured at is 2e-9 (relative) from the true root, and
        // the trap is in the integrator's history rather than in the problem: a
        // fresh march started from that exact state converges in FOUR steps. So
        // the escape is to keep the state and throw the history away.
        //
        // This is why the failure looked like a lottery in two unrelated
        // parameters — the parking gap in #176 and max_time here. Neither creates
        // the trap; they only decide whether a given trajectory falls into it,
        // max_time because CVODE also derives the initial step from the `tout` it
        // is handed. Tuning either one just re-rolls that dice, which is why this
        // fixes the mechanism instead.
        double best_resid = std::numeric_limits<double>::infinity();
        long stagnant = 0;
        int reinits = 0;
        // Whether the state the march stops at was asked by ss_accepts
        // (accept_by_distance), which is only every so many steps.
        bool asked = false;
        // The last state that passed the residual test (accept_by_distance),
        // its residual, and whether ss_accepts was asked there.
        std::vector<double> passed;
        double passed_resid = 0.0;
        bool passed_asked = false;
        // Issue #1526: the least the masked inputs' residual has been (a
        // march that waits for these); and this march's steps at which the
        // kept species passed and the inputs' residual did not, with the
        // count the inputs are next asked at.
        double best_inputs_resid = std::numeric_limits<double>::infinity();
        long inputs_steps = 0;
        long inputs_check_at = 1;
        // Whether the inputs were asked at the state the march stops at.
        bool inputs_asked = false;
        // Issue #2058: the switches a clock had turned by the last step.
        long scheduled = stepper_->scheduled_taken();
        int scheduled_resets = 0;
        // Issue #2207: the state nearest a root the march came to, its start
        // included, for a march that runs away (ran_away_from). Kept by a
        // solve's march alone: a run that is taken on is asked where it goes.
        Nearest nearest;
        if (step_budget_ < 0) {
            const double start_resid = compute_residual(rhs_, y_data, ns_, sub_);
            if (std::isfinite(start_resid)) {
                nearest.y.assign(y_data, y_data + ns_);
                nearest.resid = nearest.peak_before = start_resid;
                nearest.at_start = !marched_;
            }
        }
        marched_ = true;

        while (stepper_->time() < t_stop) {
            const SteadyStepper::Step took = stepper_->step();
            if (took == SteadyStepper::Step::Failed) {
                // Integration failed -- report unconverged. Remembered, not just
                // broken out of: under jacobian="auto" a hard integrator failure
                // is what triggers the retry on difference quotients (issue #127,
                // mirroring GH #176 on the time-course path).
                integrator_failed_ = march_failed_ = true;
                break;
            }
            const bool at_stop = took == SteadyStepper::Step::Stop;

            // compute_residual evaluates f at y through the same backend the
            // integrator just used, refreshing observables/functions internally.
            // Issue #1526: a stop by the residual test waits for the masked
            // inputs too, by the tolerance this march is taken to. Both norms
            // come from the one evaluation of f.
            double inputs_resid = 0.0;
            double resid = reads_inputs_resid_ ? ss_residual_and(rhs_, y_data, ns_, sub_,
                                                                 sub_.inputs, &inputs_resid)
                                               : compute_residual(rhs_, y_data, ns_, sub_);
            if (step_budget_ < 0 && std::isfinite(resid)) {
                if (resid < 0.5 * nearest.resid) {
                    nearest.y.assign(y_data, y_data + ns_);
                    nearest.resid = resid;
                    nearest.at_start = false;
                    nearest.peak_before = std::max(nearest.peak_before, nearest.peak_after);
                    nearest.peak_after = 0.0;
                } else {
                    nearest.peak_after = std::max(nearest.peak_after, resid);
                }
            }
            // A switch a clock turned (issue #2058) sets the rates anew: the
            // residual goes back over its least, and that is no stall. For
            // the first kScheduledResets of them, so that a clock that goes on
            // turning one does not keep the march from ending.
            if (const long taken = stepper_->scheduled_taken(); taken != scheduled) {
                scheduled = taken;
                if (++scheduled_resets <= kScheduledResets) {
                    best_resid = std::numeric_limits<double>::infinity();
                    best_inputs_resid = std::numeric_limits<double>::infinity();
                    stagnant = 0;
                    reinits = 0;
                }
            }
            bool reached =
                !by_distance_ && resid < tol && inputs_resid < tol &&
                ss_at_rest_ahead(rhs_, y_data, [&] {
                    double over_inputs = 0.0;
                    return ss_residual_and(rhs_, y_data, ns_, sub_,
                                           reads_inputs_resid_ ? sub_.inputs : std::vector<int>{},
                                           &over_inputs) < tol &&
                           over_inputs < tol;
                });
            // Inputs over tol at a state the kept species pass may be at
            // rest all the same, which no step brings under tol
            // (ss_inputs_within_tolerance). Asked at the first such step and
            // then at each doubling of the count, as the criterion's step is
            // below: the test factors a Jacobian.
            inputs_asked = waits_for_inputs_ && resid < tol && !reached &&
                           (++inputs_steps >= inputs_check_at || at_stop);
            if (inputs_asked) {
                inputs_check_at = 2 * inputs_steps;
                reached = ss_inputs_within_tolerance(model_, rhs_, opts_, sub_, y_data) &&
                          ss_at_rest_ahead(rhs_, y_data, [&] {
                              return compute_residual(rhs_, y_data, ns_, sub_) < tol &&
                                     ss_inputs_within_tolerance(model_, rhs_, opts_, sub_, y_data);
                          });
            }
            asked = false;
            if (by_distance_) {
                if (++distance_steps_ >= distance_check_at_ || at_stop) {
                    distance_check_at_ = 2 * distance_steps_;
                    reached = stops_at(y_data, resid);
                    asked = true;
                }
                // Issue #1526: not a state a masked input the step holds is
                // moving at. With T' = 1 and X' = ks T - kd X, the first step
                // passed (X' = 5e-10) and came back as the march's state from
                // t = 50, where X is 96.
                // Nor one a clock has yet to turn a switch at (issue #2058).
                if (resid < tol &&
                    ss_inputs_let_a_stop(model_, rhs_, opts_, sub_, y_data, opts_.tol) &&
                    ss_at_rest_ahead(rhs_, y_data, [&] {
                        return compute_residual(rhs_, y_data, ns_, sub_) < tol;
                    })) {
                    passed.assign(y_data, y_data + ns_);
                    passed_resid = resid;
                    passed_asked = asked;
                }
            }
            if (reached) {
                converged = true;
                *residual_out = resid;
                break;
            }

            if (at_stop) {
                // Exhausted this march's time budget without converging.
                break;
            }
            if (took == SteadyStepper::Step::Root) {
                // A rate-law condition crossed (issue #904): start again on the
                // root, as run() does on one, so the steps after it read the
                // law on its new side and not a history across the switch.
                const bool rooting = !stepper_->roots_dropped();
                const bool restarted = stepper_->restart_on_root();
                if (rooting && stepper_->roots_dropped()) {
                    // Past the most crossings it restarts on. The state and
                    // residual here are kept, for a march that then ends
                    // further from a steady state than this (below).
                    dropped_at_.assign(y_data, y_data + ns_);
                    dropped_residual_ = resid;
                }
                if (!restarted) {
                    integrator_failed_ = march_failed_ = true;
                    break;
                }
                stepper_->stop_at(t_stop);
                // Where nothing else ends a run of crossings, this step
                // counts below as any other does (issue #2058).
                if (stepper_->roots_are_few())
                    continue;
            }
            if (step_budget_ >= 0 && ++steps_taken_ >= step_budget_) {
                // A run that is taken on (take_on_for): out of steps.
                break;
            }

            // Issue #1526: a march that waits for masked inputs is making
            // progress while the inputs' residual falls. Read off the kept residual
            // alone, a kept species at rest beside two masked ones ringing
            // down over 400 time units was "not settling" after 2,000 steps,
            // and came back unconverged 2.8e-7 from a steady state the same
            // model reaches with no mask. Each residual is read against its
            // own least: read off the larger of the two, kept species still
            // ringing down beside inputs whose rates are rounding (1e-2, and
            // not falling) stalled the same way. And the inputs' residual
            // counts only at a step the kept species pass, which is where a
            // march waits for its inputs. Until then its progress is the
            // kept residual's, as with no mask: counted at every step, the
            // creep of one masked species kept a march from being called
            // stalled that had to be. ltype_calcium_discontinuous_jacobian
            // with its first species masked marched 1,105,643 steps along
            // its switch to a state that is not the steady one (0.0027 for
            // 0.0131), where the stall after 2,000 is what sends the solve
            // to difference quotients, which reach it in 603; and a network
            // that does not settle took 106,791 steps of a max_time of 10
            // for 2,460. At a step the kept species pass, the progress is the
            // inputs' alone. The kept residual going on falling under tol is
            // not progress: hawse_reduced_boolean with only its 16th species
            // kept, which comes to rest while the species it reads never do,
            // marched 10,024,846 steps of a max_time of 100 on a kept
            // residual falling from 1e-9 to 7e-44, and is given up on after
            // 1,520,862, the steps that bring that species under tol. Nor is
            // the kept residual's least taken at such a step, where a rate
            // that changes sign is under tol for one step and over it again
            // at the next.
            bool falling = false;
            if (waits_by_step_) {
                // The solve taken again (wait_for_moving_inputs): the kept
                // species and the inputs together, as a march with no mask
                // reads every species. hawse_reduced_boolean with only its
                // 16th species kept, read at a step the kept species pass
                // only, marched 1,520,864 steps on its kept residual before
                // it was given up on, where the solve before it took 1.
                const double both = resid + inputs_resid;
                falling = both < best_resid * (1.0 - STAGNATION_RTOL);
                if (falling)
                    best_resid = both;
            } else if (waits_for_inputs_ && resid < tol) {
                falling = inputs_resid < best_inputs_resid * (1.0 - STAGNATION_RTOL);
                if (falling)
                    best_inputs_resid = inputs_resid;
            } else {
                falling = resid < best_resid * (1.0 - STAGNATION_RTOL);
                if (falling)
                    best_resid = resid;
            }
            if (falling) {
                stagnant = 0;
            } else if (++stagnant >= STAGNATION_STEPS) {
                stagnant = 0;
                if (++reinits > MAX_REINITS && step_budget_ < 0) {
                    stalled_ = march_stalled_ = true;
                    // Escaped as often as it is worth escaping and still not
                    // settling: this is the model, not the history. Stop here
                    // rather than spend the rest of the budget confirming it.
                    // (A run that is taken on has its steps for a budget, and
                    // goes on: its residual is not asked to fall.)
                    break;
                }
                // Keep the state and t; discard the integrator's history.
                if (!stepper_->restart()) {
                    integrator_failed_ = march_failed_ = true;
                    break;
                }
                stepper_->stop_at(t_stop);
                best_resid = std::numeric_limits<double>::infinity();
                best_inputs_resid = std::numeric_limits<double>::infinity();
            }
        }

        if (!converged) {
            *residual_out = compute_residual(rhs_, y_data, ns_, sub_);
            // Issue #2207: where the march ran away (ran_away_from), the state
            // it ran to, which is not returned: the state it passed is, or
            // else the one nearest a root it came to (below).
            std::vector<double> ran_to;
            if (ran_away_from(nearest))
                ran_to.assign(y_data, y_data + ns_);
            // Marched over a switch the state slides along (past
            // MAX_ROOT_RESTARTS) and ended further from a steady state than
            // where it stopped rooting: BDF with a history across the switch
            // can run away there: an SBML slide, held at S = 0.5 by its flow
            // from both sides, came back at S = 253 under jacobian="fd" and
            // rtol 1e-8, a value its flow (at most 2) cannot reach. Neither is
            // a steady state; return the state where it stopped rooting,
            // which is where the flow holds it.
            if (stepper_->roots_dropped() && step_budget_ < 0 &&
                !(*residual_out <= dropped_residual_)) {
                std::copy(dropped_at_.begin(), dropped_at_.end(), y_data);
                *residual_out = dropped_residual_;
                asked = false;
                inputs_asked = false;
                ran_to.clear();
                if (!stepper_->put_back()) {
                    integrator_failed_ = march_failed_ = true;
                }
            }
            // A march stopped between the steps the criterion is asked at, for
            // not settling or by the integrator, is asked where it stopped
            // (issue #1001): BIOMD0000000252 stalled at step 5411, between the
            // asks at 4096 and 8192, at a state within its tolerance (0.88),
            // and came back unconverged.
            if (by_distance_ && !asked) {
                converged = stops_at(y_data, *residual_out);
            }
            // So is a march that waits for masked inputs (issue #2074), whose
            // inputs are asked only at the 1st, 2nd, 4th, ... step at which
            // the kept species pass and the inputs do not (inputs_steps). With
            // the inputs at rest and a kept species coming within its
            // tolerance between the 1,024th and 2,048th such step, a march
            // called stalled at the 2,005th came back unconverged, X 2e-9
            // (relative) from its steady state.
            if (waits_for_inputs_ && !inputs_asked && *residual_out < tol) {
                const auto let_a_stop = [&] {
                    return ss_inputs_let_a_stop(model_, rhs_, opts_, sub_, y_data, tol);
                };
                converged =
                    let_a_stop() && ss_at_rest_ahead(rhs_, y_data, [&] {
                        return compute_residual(rhs_, y_data, ns_, sub_) < tol && let_a_stop();
                    });
            }
            // Stopped at a state the residual test refuses, the march returns
            // the last state it passed, asked there, where it was not, whether
            // the step takes it (issue #1001). The step only says where to
            // stop, and the runs decide. On a species at 2e12 f is rounding, 0
            // at one step and 2.6e-6 at the next: Monro2008 passed at step
            // 517, between asks, and stopped at its max_time at step 518 with
            // a residual of 1.3e-6. Where the step cannot be had (across a
            // jump), or is 1e52 tolerances (a species at 5e19), the march was
            // taken on past the state the residual test stops at, which a run
            // from it does not move, until it ran away: BIOMD0000000463 to a
            // residual of 2e16, MODEL1102210001 to 1.5e-4. Or on until the
            // integrator failed, and a retry on difference quotients failed the
            // same way: glioblastoma-egfrviii-signaling passed at step 2075 and
            // came back with a residual of NaN. A failure is still reported,
            // so that a state the step does not take is retried on difference
            // quotients: MODEL1712050008's retry comes to rest.
            //
            // With a mask, the kept species can pass where they are at rest
            // only for now, beside a masked species they read that is still
            // moving (issue #2042). With 0 -> M, M -> 0, M -> M + X, X -> 0
            // and only X kept, X' = M passed in the first steps, and a state
            // from those steps came back from max_time 1, 3 and 10,
            // unconverged (M = 1.9e-10 to 3.4e-10), where the model is at
            // M = 0.63 to 1 and X = 0.31 to 1.97. So the
            // state passed is returned where the step takes it, where the
            // march ended at a state that is no number or failed, or where the
            // masked inputs are at rest there too (passed_inputs_rest); a
            // march that ended where it could go on returns that state, as it
            // does with no mask and nothing passed. With no inputs, as with no
            // mask, this is the rule above.
            if (by_distance_ && !converged && !passed.empty() && !(*residual_out < tol)) {
                // Asked on the branches a run from it is on (issue #2058).
                SsStandsBack where_it_ended(rhs_);
                if (rhs_.engine() != nullptr)
                    rhs_.engine()->stand_at_start(passed.data(), opts_, g_ss_quiet_attempt);
                const bool taken = !passed_asked && stops_at(passed.data(), passed_resid);
                // A failure of this march, as integrator_failed() reports one
                // (a stall after root restarts is retried as a failure), or a
                // state that is no number.
                const bool ended_unusable = march_failed_ ||
                                            (march_stalled_ && stepper_->roots() > 0) ||
                                            !std::isfinite(*residual_out) || !state_finite();
                if (taken || ended_unusable || !ran_to.empty() ||
                    passed_inputs_rest(passed.data())) {
                    std::copy(passed.begin(), passed.end(), y_data);
                    *residual_out = passed_resid;
                    converged = taken;
                    if (!ran_to.empty()) {
                        departed_ = departure(passed.data(), ran_to.data());
                        ran_to.clear();
                    }
                    where_it_ended.stay();
                    if (!stepper_->put_back()) {
                        integrator_failed_ = march_failed_ = true;
                    }
                }
            }
            // Issue #2207: a march that ran away with nothing passed returns
            // the state nearest a root it came to, and not the one it ran to,
            // which is no steady state: a concentration is far below zero
            // there, at a residual far above any the march had read.
            // BIOMD0000000463's march came to within 4e-9 to 6e-9 of its root
            // near t = 960 to 1200 and, a species stepped below zero beside
            // one it reacts with, ran on in four time units to a residual of
            // 4.6e17 with a species at -8.5e5; compiled with KLU, it passed
            // once, at 6.7e-10, and ran to -5.4. Whether a march passes the
            // residual test before it runs away is in the last digits: the
            // compiled and interpreted right-hand sides differ there by an ulp
            // of their terms. Either way the move it ran from the state it
            // returns is kept (departed()): the march is a run from that state
            // that left it.
            if (!ran_to.empty() && !converged) {
                std::copy(nearest.y.begin(), nearest.y.end(), y_data);
                *residual_out = nearest.resid;
                departed_ = departure(nearest.y.data(), ran_to.data());
                if (!stepper_->put_back()) {
                    integrator_failed_ = march_failed_ = true;
                }
            }
        }
        return converged;
    }

    // Issue #2207: the largest move of a measured species from the march's
    // last ran-away-from state to where it ran, over its tolerance at that
    // state (the run test's measure, ss_continued_run_once); 0 where the march
    // did not run away.
    double departed() const { return departed_; }

    // Snapshot the march so far as a solver result. Step / RHS-eval counts are
    // cumulative over every march on this session, which is what a caller that
    // laddered through several rungs wants to see.
    SteadyStateResult make_result(bool converged, double residual) {
        SteadyStateResult result;
        result.method_used = "integration";
        result.species_names = model_.species_names();
        result.concentrations.assign(y_, y_ + ns_);
        result.converged = converged;
        result.residual = residual;
        result.n_residual_species = static_cast<int>(sub_.included.size());
        result.excluded_species = sub_.excluded;

        result.n_steps = static_cast<int>(stepper_->steps());
        result.n_rhs_evals = static_cast<int>(stepper_->rhs_evals());
        result.n_state_switch_roots = stepper_->roots();
        result.state_switch_roots_dropped = stepper_->roots_dropped();
        return result;
    }

    // Did CVODE give up on a march (any negative flag), as opposed to running
    // out of this march's time budget? Sticky across the ladder's rungs.
    //
    // A march that rooted a crossing (issue #904) and then stopped settling
    // counts as one. l-type-calcium-channel-dynamics' `if((-70+V)<-20, ...)`
    // failed the error test at hmin with the closed-form Jacobian, which is
    // what calls that Jacobian off for a difference quotient (GH #176, issue
    // #127). Restarted on the crossing, the same march no longer fails there;
    // it is captured after it, and without this it returned unconverged
    // where the retry converges.
    bool integrator_failed() const {
        return integrator_failed_ || (stalled_ && stepper_->roots() > 0);
    }

    // The time this session's marches have reached.
    double time() const { return stepper_->time(); }

    // Let a step fail its error test this many times before the integrator
    // gives up (CVODE allows 7). A march from a state moved off a steady state
    // has to bring its first step down to the time of the fastest mode, 5e-15
    // for a rate of 1e14, and each failure brings it down by a factor of five
    // at most.
    void allow_error_test_failures(int n) { stepper_->allow_error_test_failures(n); }

    // Retry a NaN f and Jacobian at the clamped state, as the time course does
    // (GH #135), for the run test (issue #1357; ss_eval_rhs).
    void clamp_nonfinite_as_the_time_course() { stepper_->clamp_nonfinite(); }

    // Make the marches of this session a run that is taken on: `steps` steps
    // in all, and no stopping because the residual has ceased to fall, which
    // at a steady state it has. A march of a solve stops there, having no
    // steady state to find; this one is asked whether it gets to its time.
    void take_on_for(long steps) { step_budget_ = steps; }
    // Stop the march by the caller's criterion (ss_accepts) and not by the
    // residual alone (issue #1001). The Newton step costs a factorization, so
    // it is asked at the first, second, fourth, eighth... step of the march,
    // and where it stops.
    void accept_by_distance() { by_distance_ = opts_.criterion_by_distance; }

    // Whether the march may stop at y where the criterion is asked
    // (accept_by_distance): the criterion's own test, and the masked inputs
    // such a stop waits for at rest (issue #1526).
    bool stops_at(const double *y, double resid) {
        return ss_lets_a_march_stop(model_, rhs_, opts_, sub_, y, resid);
    }

    // Whether the masked species the kept ones read (the inputs, issue #1526)
    // are at rest at a state the kept species passed, for the state a march
    // that stops unconverged returns (issue #2042), by the measure a root or
    // a start is held to (ss_inputs_within_tolerance): the Newton step moves
    // no input or kept species by more than its tolerance, which tol in the
    // model's units cannot say, or where the step cannot be had, every rate
    // is rounding. True with no inputs. Asked once, where the march stops.
    // Where it is false the march returns the state it stopped at, which is
    // where the dynamics went.
    bool passed_inputs_rest(const double *y) {
        return ss_inputs_within_tolerance(model_, rhs_, opts_, sub_, y);
    }

    // Whether such a run used up its steps.
    bool out_of_steps() const { return step_budget_ >= 0 && steps_taken_ >= step_budget_; }

    // Issue #2207: the state nearest a root a march came to, its residual, and
    // the largest residuals the march read up to it and after it. Taken again
    // each time the residual halves, so that it is copied tens of times a
    // march and not at every step, and its residual is within twice the
    // least.
    struct Nearest {
        std::vector<double> y;
        double resid = std::numeric_limits<double>::infinity();
        double peak_before = 0.0;
        double peak_after = 0.0;
        // Whether it is still the state the solve started from (the first
        // march's start; a rung of the ladder starts where the last one ended).
        bool at_start = false;
    };

    // How many times its least residual a march's residual has to rise to,
    // after it, to have run away (ran_away_from). A run-away grows its
    // residual by orders of magnitude, in a few units of time: from 4e-9 to
    // 4.6e17 in BIOMD0000000463. A species drained at a steady rate past zero
    // keeps it (BIOMD0000000231: 0.0098 to 0.016 over 1e6, NADH to -9.3e4),
    // which is where the model takes it.
    static constexpr double kRunAwayGrowth = 1e6;

    // Issue #2207: whether a solve's march that ended at y_, unconverged, ran
    // away from the state nearest a root it came to, a state past the solve's
    // start (at under half its residual): to a finite state, its
    // residual after that state above every residual before it and
    // kRunAwayGrowth times its own (or tol's, where its own is less), with a
    // measured species that is a concentration (nonneg_clamp_mask_of: not
    // $-fixed, not set by a rule, not declared negative by its initial
    // value) further below zero than its tolerance and kRunAwayGrowth times
    // further than it was from zero at that state. That is the march's error,
    // grown from zero: two species that react with each other, both below
    // zero, react at a positive rate and are drained on. A species the model
    // takes below zero from where it was is not: a quantity drained from 1 to
    // its rest at -2 past an unstable root the march starts at, or one a mask
    // leaves out, drained below zero by a species the kept one reads. Nor does
    // a march that came nearest a root at its start: a species at 0 there, at
    // its rest until an unstable start's variable grows, and then taken to -3.
    bool ran_away_from(const Nearest &nearest) const {
        if (step_budget_ >= 0 || nearest.y.empty() || nearest.at_start || !state_finite() ||
            !(nearest.peak_after > nearest.peak_before) ||
            !(nearest.peak_after > kRunAwayGrowth * std::max(nearest.resid, opts_.tol)))
            return false;
        const double *y = y_;
        const double largest = ss_largest_species(model_, opts_, nearest.y.data());
        const std::vector<char> mask = nonneg_clamp_mask_of(model_);
        for (int i : sub_.included) {
            const auto ui = static_cast<size_t>(i);
            const double below = -y[i];
            if (mask[ui] && below > ss_scaled_tolerance(opts_, i, 0.0, largest) &&
                below >= kRunAwayGrowth * std::abs(nearest.y[ui]))
                return true;
        }
        return false;
    }

    // The largest move of a measured species from `from` to `to`, over its
    // tolerance at `from`, as the run test measures one; +inf where a move is
    // not a number.
    double departure(const double *from, const double *to) const {
        const double largest = ss_largest_species(model_, opts_, from);
        double most = 0.0;
        for (int i : sub_.included) {
            if (model_.species()[i].fixed)
                continue;
            const double d = std::abs(to[i] - from[i]);
            if (!std::isfinite(d))
                return std::numeric_limits<double>::infinity();
            if (d > 0.0)
                most = std::max(most, d / ss_scaled_tolerance(opts_, i, from[i], largest));
        }
        return most;
    }

    // Whether every species is a number where the march stopped. One that
    // overflowed is not on its way to zero, where restart_at_zero puts it.
    bool state_finite() const {
        for (int i = 0; i < ns_; ++i) {
            if (!std::isfinite(y_[i]))
                return false;
        }
        return true;
    }

    // Start again where a march the integrator gave up on stopped, with every
    // species that `was` not below zero and is now put at zero. A species on
    // its way to zero is stepped below it, and a rate that has no value there
    // (a Hill exponent of 2.5) ends the march; at zero it has one. False if
    // the integrator cannot be started again.
    bool restart_at_zero(const std::vector<double> &was) {
        for (int i = 0; i < ns_; ++i) {
            if (was[static_cast<size_t>(i)] >= 0.0 && !(y_[i] >= 0.0)) {
                y_[i] = 0.0;
            }
        }
        if (!stepper_->put_back()) {
            return false;
        }
        integrator_failed_ = false;
        stalled_ = false;
        return true;
    }

  private:
    NetworkModel &model_;
    SteadyStateRhs &rhs_;
    const SteadyStateOptions &opts_;
    const ResidualSubspace &sub_;
    // Issue #1526: whether a stop of this march by the residual test waits
    // for the masked inputs: where that test is the solve's verdict (the
    // "residual" criterion) and the mask leaves an input out. Under "scaled"
    // above kNewtonDistanceMost unknowns the march stops by the residual test
    // too, with no step to say where, and the run test decides: it stops as
    // it did. Waiting there for an input 7.5e-7 short of its rest left a
    // state the polish, with the input held, moved by less than a tolerance,
    // which the run test then refused, where the run taken on first had
    // carried both to rest.
    const bool waits_for_inputs_ = opts_.criterion != "scaled" && !sub_.inputs.empty();
    // The solve taken again (wait_for_moving_inputs) waits for its inputs by
    // the step, and its march reads the inputs' residual for its stall test.
    const bool waits_by_step_ = opts_.wait_for_moving_inputs && !sub_.inputs.empty();
    const bool reads_inputs_resid_ = waits_for_inputs_ || waits_by_step_;
    // accept_by_distance (issue #1001): on, and the step the next check is at.
    bool by_distance_ = false;
    long distance_steps_ = 0;
    long distance_check_at_ = 1;
    int ns_;
    const std::unique_ptr<SteadyStepper> stepper_;
    double *const y_; // the stepper's state
    bool integrator_failed_ = false;
    // Whether the current march failed or stalled, where integrator_failed_
    // and stalled_ keep those of an earlier march on the same marcher (a
    // burst).
    bool march_failed_ = false;
    bool march_stalled_ = false;
    long step_budget_ = -1; // of a run that is taken on; none for a solve
    long steps_taken_ = 0;
    // The state, and its residual, where the march stopped rooting.
    std::vector<double> dropped_at_;
    double dropped_residual_ = 0.0;
    // A march stopped for not settling after its stagnation escapes.
    bool stalled_ = false;
    // Issue #2207: the move of the last march that ran away (departed()), and
    // whether this marcher has marched yet.
    double departed_ = 0.0;
    bool marched_ = false;
};

static SteadyStateResult solve_by_integration(NetworkModel &model, SteadyStateRhs &rhs,
                                              const SteadyStateOptions &opts,
                                              const ResidualSubspace &sub,
                                              bool *integrator_failed = nullptr,
                                              double *departed = nullptr) {
    SteadyStateMarcher marcher(model, rhs, opts, sub);
    marcher.accept_by_distance();
    double residual = 0.0;
    const bool converged = marcher.march(opts.tol, &residual);
    if (integrator_failed) {
        *integrator_failed = marcher.integrator_failed();
    }
    if (departed) {
        *departed = marcher.departed();
    }
    return marcher.make_result(converged, residual);
}

// ---------------------------------------------------------------------------
// Tier 2: KINSOL Newton solver (with reduced-space for conservation laws)
// ---------------------------------------------------------------------------

// User data for reduced-space KINSOL
struct ReducedKinsolData {
    SteadyStateRhs *rhs;
    NetworkModel *model;
    const ConservationLaws *cl;
    // Scratch for the reduced Jacobian callback (issue #127): the state it fills
    // at, the full ns×ns fill, and its projection onto the unknowns. Held here so
    // a Jacobian setup allocates nothing.
    std::vector<double> jac_y_full, jac_full, jac_red;
    // What a callback threw, if one did (issue #589). SUNDIALS is C, so an
    // exception must not unwind through its frames; guard_ss_callback parks the
    // first one here and returns the unrecoverable-failure code, and the solve
    // rethrows it once CVode()/KINSol() has returned.
    std::exception_ptr callback_error;
};

// The reduced Jacobian's projection through the conservation-law reconstruction.
// Defined with ss_fill_state_jacobian further down, next to the other consumer
// of the same matrix (dY_ss/dp and the #78 certificate); declared here because
// the KINSOL polish now needs it too (issue #127).
static void ss_reduce_jacobian(const double *J, int ns, const ConservationLaws &cl,
                               const std::vector<int> &idx, std::vector<double> &J_red);

// Reconstruct full y from independent species y_ind using conservation laws
static void reconstruct_full(const double *y_ind, double *y_full, int ns,
                             const ConservationLaws &cl) {

    // First, copy independent species into full vector
    for (size_t k = 0; k < cl.independent.size(); ++k) {
        y_full[cl.independent[k]] = y_ind[k];
    }
    // Then, reconstruct dependent species from conservation constraints
    // Σ L[k,i] * y_full[i] = constants[k]
    // L[k,dep] * y_full[dep] = constants[k] - Σ_{i≠dep} L[k,i] * y_full[i]
    for (int k = 0; k < cl.n_laws; ++k) {
        int dep = cl.dependent[k];
        double coeff_dep = cl.coefficients[k][dep];
        if (std::abs(coeff_dep) < 1e-15)
            continue; // degenerate
        double rhs = cl.constants[k];
        for (int i = 0; i < ns; ++i) {
            if (i != dep) {
                rhs -= cl.coefficients[k][i] * y_full[i];
            }
        }
        y_full[dep] = rhs / coeff_dep;
    }
}

// Reduced-space KINSOL RHS: evaluate f(y) for independent species only
static int kinsol_reduced_rhs_body(N_Vector y_ind, N_Vector fval, void *ud) {
    auto *data = static_cast<ReducedKinsolData *>(ud);
    NetworkModel *model = data->model;
    const auto &cl = *data->cl;
    const int ns = model->n_species();
    const int n_ind = static_cast<int>(cl.independent.size());

    const double *y_ind_data = N_VGetArrayPointer(y_ind);
    double *f_ind = N_VGetArrayPointer(fval);

    // Reconstruct full state vector
    std::vector<double> y_full(ns, 0.0);
    // Initialize with current concentrations (for fixed species)
    const auto &species = model->species();
    for (int i = 0; i < ns; ++i)
        y_full[i] = species[i].concentration;
    reconstruct_full(y_ind_data, y_full.data(), ns, cl);

    // Compute full f(y)
    std::vector<double> f_full(ns, 0.0);
    data->rhs->eval(0.0, y_full.data(), f_full.data());

    // Extract independent species residuals
    for (int k = 0; k < n_ind; ++k) {
        f_ind[k] = f_full[cl.independent[k]];
    }
    return 0;
}

static int kinsol_reduced_rhs(N_Vector y_ind, N_Vector fval, void *ud) {
    return guard_ss_callback<ReducedKinsolData>(
        ud, [&] { return kinsol_reduced_rhs_body(y_ind, fval, ud); });
}

// Reduced-space KINSOL Jacobian: ∂f_ind/∂y_ind of the residual above (#127).
//
// Two things have to match kinsol_reduced_rhs exactly or the Newton step is a
// step for a different system:
//
//   * the STATE — the model's live concentrations, with the unknowns overwritten
//     from y_ind and the law-dependent species reconstructed from them. A
//     species that is neither (a mask-excluded one, issue #74) is a constant
//     here, which is why nothing below differentiates it.
//   * the PROJECTION — d/dy_ind of that reconstruction, which is what
//     ss_reduce_jacobian applies to the full fill. KINSOL's difference quotient
//     gets it for free by differencing the reduced residual itself; a closed-form
//     fill is of the FULL system and has to be projected by hand.
static int kinsol_reduced_jac_body(N_Vector y_ind, N_Vector /*fval*/, SUNMatrix J, void *ud,
                                   N_Vector /*tmp1*/, N_Vector /*tmp2*/) {
    auto *data = static_cast<ReducedKinsolData *>(ud);
    NetworkModel &model = *data->model;
    const auto &cl = *data->cl;
    const int ns = model.n_species();
    const int n_ind = static_cast<int>(cl.independent.size());

    const auto &species = model.species();
    data->jac_y_full.resize(static_cast<size_t>(ns));
    for (int i = 0; i < ns; ++i) {
        data->jac_y_full[static_cast<size_t>(i)] = species[i].concentration;
    }
    reconstruct_full(N_VGetArrayPointer(y_ind), data->jac_y_full.data(), ns, cl);

    // Every fill_dense_jacobian branch memsets its buffer, so resize (not assign)
    // is enough — the zeroing is not skipped, it is done once instead of twice.
    data->jac_full.resize(static_cast<size_t>(ns) * ns);
    data->rhs->fill_dense_jacobian(0.0, data->jac_y_full.data(), data->jac_full.data());
    ss_reduce_jacobian(data->jac_full.data(), ns, cl, cl.independent, data->jac_red);
    std::memcpy(SUNDenseMatrix_Data(J), data->jac_red.data(),
                static_cast<size_t>(n_ind) * n_ind * sizeof(double));
    return 0;
}

static int kinsol_reduced_jac(N_Vector y_ind, N_Vector fval, SUNMatrix J, void *ud, N_Vector tmp1,
                              N_Vector tmp2) {
    return guard_ss_callback<ReducedKinsolData>(
        ud, [&] { return kinsol_reduced_jac_body(y_ind, fval, J, ud, tmp1, tmp2); });
}

// Full-space KINSOL RHS (for models without conservation laws)
static int kinsol_rhs_body(N_Vector y, N_Vector fval, void *ud) {
    auto *data = static_cast<SteadyStateUserData *>(ud);
    const double *yp = N_VGetArrayPointer(y);
    double *fp = N_VGetArrayPointer(fval);

    data->rhs->eval(0.0, yp, fp);

    // Zero out fixed species residuals (the codegen RHS already zeroes them;
    // this keeps the interpreted path identical and is a no-op otherwise)
    const auto &species = data->model->species();
    for (const auto &s : species) {
        if (s.fixed) {
            fp[s.index - 1] = 0.0;
        }
    }
    return 0;
}

static int kinsol_rhs(N_Vector y, N_Vector fval, void *ud) {
    return guard_ss_callback<SteadyStateUserData>(ud, [&] { return kinsol_rhs_body(y, fval, ud); });
}

// Full-space KINSOL Jacobian: the plain ns×ns fill (issue #127).
//
// It matches kinsol_rhs's fixed-species handling without doing anything about
// it, because both sides of the closed form already do: a fixed species'
// derivative is zero by definition, so fill_dense_analytical_jacobian zeroes its
// ROW as its last step and the emitted C does the same. That row is structurally
// zero in the difference quotient this replaces too, so a full-space system with
// a fixed species is singular either way; since issue #2198 a model with one
// takes the restricted system (ss_restricts) and does not come here.
static int kinsol_jac_body(N_Vector y, N_Vector /*fval*/, SUNMatrix J, void *ud, N_Vector /*tmp1*/,
                           N_Vector /*tmp2*/) {
    auto *data = static_cast<SteadyStateUserData *>(ud);
    data->rhs->fill_dense_jacobian(0.0, N_VGetArrayPointer(y), SUNDenseMatrix_Data(J));
    return 0;
}

static int kinsol_jac(N_Vector y, N_Vector fval, SUNMatrix J, void *ud, N_Vector tmp1,
                      N_Vector tmp2) {
    return guard_ss_callback<SteadyStateUserData>(
        ud, [&] { return kinsol_jac_body(y, fval, J, ud, tmp1, tmp2); });
}

// Which species a restricted steady-state system treats as UNKNOWNS.
//
// Three callers ask it: the KINSOL polish (solve_by_newton), the dY_ss/dp linear
// solve (compute_ss_sensitivity), and the stability certificate at the accepted
// root (issue #78).
//
//   * conservation laws present — the reduction's independent species; a
//     dependent one is not an unknown but a linear function of the others.
//   * mask present (issue #74) — narrowed to the species the mask kept.
//   * `fixed` species — dropped: their derivative is zeroed by definition, so
//     keeping one as an unknown adds a structurally zero ROW and makes the
//     system singular for a reason that has nothing to do with the model.
//
// All three callers build the restricted system wherever the model has a law,
// a mask or a fixed species (ss_restricts), and come here with neither laws nor
// a mask where it has only a fixed species (issues #961, #2198). Until #2198
// the unmasked form with laws was cl.independent verbatim, fixed species
// included, and the polish and the certificate took it so, as they took the
// full system of a model with a fixed species and no law: KINSOL failed its
// first linear setup (KIN_LSETUP_FAIL) on every such model, the "newton"
// method fell back to integration, and the polish never ran. A + $S -> B + $S,
// B -> A came back from method="newton" by integration, with no stability
// verdict, where the same model with S free came back by Newton, 'stable'.
static std::vector<int> ss_unknown_species(const NetworkModel &model, const ConservationLaws &cl,
                                           const ResidualSubspace &sub) {
    std::vector<int> unknowns;
    if (cl.empty()) {
        unknowns.reserve(sub.included.size());
        for (int i : sub.included) {
            if (!model.species()[i].fixed)
                unknowns.push_back(i);
        }
    } else {
        unknowns.reserve(cl.independent.size());
        for (int i : cl.independent) {
            if (sub.includes(i) && !model.species()[i].fixed)
                unknowns.push_back(i);
        }
    }
    return unknowns;
}

// Whether a solve's Newton system is the restricted one ss_unknown_species
// gives, rather than every species: where the model has a law, the mask
// leaves a species out, or a species is fixed.
static bool ss_restricts(const NetworkModel &model, const ConservationLaws &cl,
                         const ResidualSubspace &sub) {
    return !cl.empty() || sub.masked ||
           std::any_of(model.species().begin(), model.species().end(),
                       [](const Species &s) { return s.fixed; });
}

// The system the "scaled" criterion's Newton step is taken on (issue #1001):
// the unknowns, stepped by their own equations, and the laws the rest follow
// from. A mask says which species are measured, not which move: the step is
// the system's own. A $-fixed species is not stepped, and neither is a masked
// species with no step of its own to take: one nothing reads (an empty column
// of the Jacobian's pattern, the write-only accumulator of
// NetworkModel::pure_sink_species), or one whose rate reads nothing (an empty
// row: a counter run at a constant rate, which has no root, and with which the
// matrix was singular at every state). It is held, and takes up the change of
// one law it is in, the laws being reduced so that no other one holds it.
// Every other species moves.
//
// Holding masked species, as the solvers do, left a kept dependent of a law
// with nothing to move it: A -> S under mask=~model.is_pure_sink() (S the
// sink, A the law's dependent) was accepted where it started, [1, 0], and
// A <-> B with only A kept at A = 1 for a root at 1/3. Moving the unread ones
// too left A -> B, A -> C with no equation for the split, a matrix singular
// at every state; and holding a read one, C in A + B <-> C -> D, stepped A
// and B as if C did not drain.
//
// What is left of the laws is reduced (Gauss-Jordan) over the species that
// move, so the step is the Newton step on what remains of the conservation
// manifold, whatever the species order. Without an unread masked species it
// is the solvers' unmasked reduced system, unknown for unknown.
// find_steady_state counts the unknowns against kNewtonDistanceMost with the
// same rule.
struct SsDistanceSystem {
    std::vector<int> unknowns;
    ConservationLaws laws;
};

static SsDistanceSystem ss_distance_system(const NetworkModel &model, const ResidualSubspace &sub) {
    const auto &cl = model.conservation_laws();
    const auto &species = model.species();
    const int ns = model.n_species();
    const auto un = static_cast<size_t>(ns);
    std::vector<char> unread(un, 0); // held: masked, and no step of its own
    bool any_unread = false;
    const auto &sp = model.jacobian_sparsity();
    if (sp.n == ns && sp.col_ptrs.size() == un + 1) {
        std::vector<char> reads(un, 0); // a nonempty row of the pattern
        for (const auto i : sp.row_indices) {
            if (i >= 0 && i < ns)
                reads[static_cast<size_t>(i)] = 1;
        }
        for (int j = 0; j < ns; ++j) {
            const auto uj = static_cast<size_t>(j);
            unread[uj] = !sub.includes(j) && !species[j].fixed &&
                         (sp.col_ptrs[uj + 1] == sp.col_ptrs[uj] || !reads[uj]);
            any_unread = any_unread || unread[uj];
        }
    }
    SsDistanceSystem s;
    if (!any_unread) {
        s.laws = cl;
        if (cl.empty()) {
            for (int i = 0; i < ns; ++i) {
                if (!species[i].fixed)
                    s.unknowns.push_back(i);
            }
        } else {
            for (int i : cl.independent) {
                if (!species[i].fixed)
                    s.unknowns.push_back(i);
            }
        }
        return s;
    }

    // Each species' column is scaled to its largest coefficient, so that a
    // tolerance read off a row tells rounding from a coefficient that is
    // merely small: a law weighted by compartment size (issue #758) holds a
    // species in a 1 fL cell beside one in 1 mL at 1e-12, and a tolerance of
    // 1e-12 of the row took the sink of A -> S for no member of its law, which
    // was then accepted where it started.
    std::vector<double> col_scale(un, 0.0);
    for (const auto &row : cl.coefficients) {
        for (size_t i = 0; i < un; ++i) {
            col_scale[i] = std::max(col_scale[i], std::abs(row[i]));
        }
    }
    for (auto &c : col_scale) {
        if (!(c > 0.0))
            c = 1.0;
    }
    std::vector<std::vector<double>> rows = cl.coefficients;
    for (auto &row : rows) {
        for (size_t i = 0; i < un; ++i) {
            row[i] /= col_scale[i];
        }
    }
    const auto eliminate = [&](size_t r, size_t col) {
        for (size_t o = 0; o < rows.size(); ++o) {
            if (o == r || rows[o][col] == 0.0)
                continue;
            const double m = rows[o][col] / rows[r][col];
            for (size_t i = 0; i < un; ++i) {
                rows[o][i] -= m * rows[r][i];
            }
            rows[o][col] = 0.0;
        }
    };
    const auto row_max = [&](size_t r) {
        double big = 0.0;
        for (size_t i = 0; i < un; ++i) {
            if (!species[static_cast<int>(i)].fixed)
                big = std::max(big, std::abs(rows[r][i]));
        }
        return big;
    };
    // Each unread species takes up one law, which leaves the others.
    std::vector<char> used(rows.size(), 0);
    for (size_t j = 0; j < un; ++j) {
        if (!unread[j])
            continue;
        size_t best = rows.size();
        double best_v = 0.0;
        for (size_t r = 0; r < rows.size(); ++r) {
            const double v = std::abs(rows[r][j]);
            if (!used[r] && v > 1e-12 * row_max(r) && v > best_v) {
                best = r;
                best_v = v;
            }
        }
        if (best < rows.size()) {
            eliminate(best, j);
            used[best] = 1;
        }
    }
    // What is left is reduced on the species that move.
    std::vector<char> pivot(un, 0);
    s.laws.n_species = ns;
    std::vector<size_t> kept_rows;
    for (size_t r = 0; r < rows.size(); ++r) {
        if (used[r])
            continue;
        const double big = row_max(r);
        size_t p = un;
        double best_v = 1e-12 * big;
        for (size_t i = 0; i < un; ++i) {
            if (species[static_cast<int>(i)].fixed || unread[i] || pivot[i])
                continue;
            if (std::abs(rows[r][i]) > best_v) {
                best_v = std::abs(rows[r][i]);
                p = i;
            }
        }
        if (p == un)
            continue;
        eliminate(r, p);
        pivot[p] = 1;
        kept_rows.push_back(r);
    }
    for (size_t r : kept_rows) {
        const double big = row_max(r);
        size_t p = un;
        for (size_t i = 0; i < un; ++i) {
            if (std::abs(rows[r][i]) > 1e-12 * big) {
                if (pivot[i])
                    p = i;
                rows[r][i] *= col_scale[i];
            } else {
                rows[r][i] = 0.0;
            }
        }
        s.laws.dependent.push_back(static_cast<int>(p));
        s.laws.coefficients.push_back(rows[r]);
    }
    s.laws.n_laws = static_cast<int>(s.laws.dependent.size());
    for (int i = 0; i < ns; ++i) {
        const auto ui = static_cast<size_t>(i);
        if (!species[i].fixed && !unread[ui] && !pivot[ui])
            s.unknowns.push_back(i);
    }
    return s;
}

// Issue #1190: re-pivot each law onto the member that carries the most of its
// total at the state being solved, |L_ki·y_i|, so the species reconstruct_full
// rebuilds as T − Σ L·y_others holds the subtraction's round-off at its own
// scale. Pivoted on its largest coefficient, an all-ones law rebuilt its first
// member: the Gardner toggle drawn from a pool P (R1 + R2 + P = T) rebuilt R1,
// ~28, as T − R2 − P, and from T = 1e8 its ~1e-16·T of round-off put the root's
// residual at 2.2e-9 over tol = 1e-9, so every start of steady_states() failed.
// Rebuilt from P instead, the round-off is 1e-16 of P.
//
// The rows stay in reduced echelon form: each new pivot's column is eliminated
// from every other law, so a dependent species reads in its own law only and
// the rebuild does not depend on law order. A `fixed` species and one the mask
// leaves out are never moved to: either must keep its value, and a rebuilt
// species moves. But a law whose own pivot the mask leaves out keeps it: the
// model's pivots rebuild it, as steady_states() documents. Moved off it, A <-> B
// with only B in the mask held A, left no unknown, and failed where the model's
// pivot converged. A coefficient under 1e-12 of its row's largest is
// no pivot either, as in ss_distance_system: what elimination leaves of a
// cancelled one is rounding, and the row would be divided by it. A law with no
// other member keeps the pivot it had. The totals are recomputed at `y`, and
// the independent species are the rest.
//
// `least_share`: a law whose own pivot carries at least this much of what its
// largest member does is left as it is, to the last bit. The columns of
// dY_ss/dp are had with kDependentShare (issue #2434); infinity moves them all.
// Returns whether any law was moved.
static bool pivot_on_largest_members(ConservationLaws &cl, const NetworkModel &model,
                                     const ResidualSubspace &sub, const double *y,
                                     double least_share = std::numeric_limits<double>::infinity()) {
    const int ns = cl.n_species;
    const bool every_law = std::isinf(least_share);
    bool any_moved = false;
    std::vector<char> is_pivot(static_cast<size_t>(ns), 0);
    for (int k = 0; k < cl.n_laws; ++k) {
        std::vector<double> &row = cl.coefficients[static_cast<size_t>(k)];
        const int keep = cl.dependent[static_cast<size_t>(k)];
        int best = -1;
        if (keep >= 0 && !sub.includes(keep)) {
            best = keep;
        } else {
            double row_max = 0.0;
            for (int i = 0; i < ns; ++i) {
                if (!model.species()[i].fixed) {
                    row_max = std::max(row_max, std::abs(row[static_cast<size_t>(i)]));
                }
            }
            double best_share = -1.0;
            for (int i = 0; i < ns; ++i) {
                const double c = row[static_cast<size_t>(i)];
                if (!(std::abs(c) > 1e-12 * row_max) || is_pivot[static_cast<size_t>(i)] ||
                    model.species()[i].fixed || !sub.includes(i)) {
                    continue;
                }
                const double share = std::abs(c * y[i]);
                if (share > best_share) {
                    best_share = share;
                    best = i;
                }
            }
            const bool keep_usable = keep >= 0 && !is_pivot[static_cast<size_t>(keep)] &&
                                     std::abs(row[static_cast<size_t>(keep)]) >= 1e-15;
            if (best < 0 || (best_share == 0.0 && keep_usable)) {
                best = keep; // no member to move to, or none carries any of the total
            }
            if (keep_usable &&
                std::abs(row[static_cast<size_t>(keep)] * y[keep]) >= least_share * best_share) {
                best = keep;
            }
        }
        if (best == keep && !every_law) {
            if (keep >= 0) {
                is_pivot[static_cast<size_t>(keep)] = 1;
            }
            continue;
        }
        if (best < 0 || is_pivot[static_cast<size_t>(best)] ||
            std::abs(row[static_cast<size_t>(best)]) < 1e-15) {
            continue;
        }
        const double pivot = row[static_cast<size_t>(best)];
        for (double &v : row) {
            v /= pivot;
        }
        row[static_cast<size_t>(best)] = 1.0; // exact, as the model's laws have it
        for (int j = 0; j < cl.n_laws; ++j) {
            if (j == k) {
                continue;
            }
            std::vector<double> &other = cl.coefficients[static_cast<size_t>(j)];
            const double f = other[static_cast<size_t>(best)];
            if (f == 0.0) {
                continue;
            }
            for (int i = 0; i < ns; ++i) {
                other[static_cast<size_t>(i)] -= f * row[static_cast<size_t>(i)];
            }
            other[static_cast<size_t>(best)] = 0.0;
        }
        any_moved = true;
        cl.dependent[static_cast<size_t>(k)] = best;
        is_pivot[static_cast<size_t>(best)] = 1;
    }
    if (!any_moved && !every_law) {
        return false;
    }
    for (int k = 0; k < cl.n_laws; ++k) {
        double c = 0.0;
        for (int i = 0; i < ns; ++i) {
            c += cl.coefficients[static_cast<size_t>(k)][static_cast<size_t>(i)] * y[i];
        }
        cl.constants[static_cast<size_t>(k)] = c;
    }
    std::vector<char> dep(static_cast<size_t>(ns), 0);
    for (int d : cl.dependent) {
        if (d >= 0) {
            dep[static_cast<size_t>(d)] = 1;
        }
    }
    cl.independent.clear();
    for (int i = 0; i < ns; ++i) {
        if (!dep[static_cast<size_t>(i)]) {
            cl.independent.push_back(i);
        }
    }
    return true;
}

// `linsolv_failed`, when non-null, reports whether KINSOL failed because it
// could not set up or apply the dense linear solver at all — as opposed to
// merely failing to converge. For a *structurally* singular reduced Jacobian
// (GH #27 Bug 3, e.g. Barua 2013's 404×404 rank-deficient system) that is a
// property of the sparsity pattern, not of the seed, so every subsequent
// attempt fails identically. The two-tier ladder uses this to stop probing
// KINSOL instead of building MAX_NEWTON_ATTEMPTS dense n_ind×n_ind
// factorizations that are all doomed.
//
// `fresh_jacobian` evaluates the Jacobian at every iterate, where KINSOL by
// default keeps one for ten: the polish of the "scaled" criterion (issue
// #1001) has ten iterations, and on the matrix of where it starts they close
// a gap only linearly. X' = 1e-6·(1 - X²) beside 520 unknowns, polished from
// X = 0.698, ended 3.7e-5 short of 1.
static SteadyStateResult solve_by_newton(NetworkModel &model, SteadyStateRhs &rhs,
                                         const SteadyStateOptions &opts,
                                         const ResidualSubspace &sub,
                                         bool *linsolv_failed = nullptr, int max_iters = 200,
                                         bool fresh_jacobian = false) {

    if (linsolv_failed) {
        *linsolv_failed = false;
    }

    const int ns = model.n_species();
    const auto &cl = model.conservation_laws();
    SteadyStateResult result;
    result.method_used = "newton";
    result.species_names = model.species_names();
    result.concentrations.resize(ns);
    result.n_residual_species = static_cast<int>(sub.included.size());
    result.excluded_species = sub.excluded;

    // ── Recompute conservation constants from CURRENT concentrations ──
    // (important: PSet may have changed ICs since model load time)
    ConservationLaws cl_copy = cl;
    // Issue #1190: the burst-free solve has no integration to fall back on
    // when the rebuilt species' round-off fails `tol`, so it rebuilds the
    // largest member of each law. The certificate keeps the model's
    // pivots, and dY_ss/dp all but those it can read nothing from
    // (ss_move_off_trace_dependents).
    //
    // Issue #2198: so does a solve from where a march ended, the two-tier
    // solver's Newton tier and the polish, on the totals of the state the
    // solve started at (SteadyStateOptions::start_state). A march keeps a
    // total only to its tolerance: MODEL1510230003's, interpreted at rtol
    // 1e-6, ended 3.3 times its members' tolerances off one, and polished on
    // the totals where it ended came back converged there, 3.3 tolerances
    // from the steady state. On the model's pivots, a dependent at 1e-6 of
    // its total keeps only the digits the total leaves it, and
    // MODEL1510230005's polish, compiled with KLU, was refused by either
    // method.
    const bool repivot = !cl_copy.empty();
    if (repivot) {
        std::vector<double> y_now(static_cast<size_t>(ns));
        model.get_state_into(y_now.data());
        pivot_on_largest_members(cl_copy, model, sub, y_now.data()); // and the totals
        if (opts.newton_burst && static_cast<int>(opts.start_state.size()) == ns) {
            for (int k = 0; k < cl_copy.n_laws; ++k) {
                double c = 0.0;
                for (int i = 0; i < ns; ++i) {
                    c += cl_copy.coefficients[k][i] * opts.start_state[static_cast<size_t>(i)];
                }
                cl_copy.constants[k] = c;
            }
        }
    }

    // ── Which species Newton actually solves for (issue #74) ──────────────────
    // The conservation-law reduction already drops the dependent species; a mask
    // drops the ones whose settling was never asked about. Both mean the same
    // thing here — "not an unknown, hold it at the value integration left" —
    // because reconstruct_full() pre-fills y_full from the model's live
    // concentrations, so an excluded species keeps that value and its equation
    // leaves the system along with it. Leaving a write-only accumulator IN is
    // precisely what makes this system singular at EVERY seed: nothing consumes
    // it, so its Jacobian column is structurally zero (GH #27 Bug 3 called this
    // out on Barua 2013's 404×404 reduced system without naming the cause).
    //
    // A mask with no conservation laws drives the same reduced machinery with a
    // zero-law reduction, so there is one code path for "some species are not
    // unknowns" rather than a second restricted full-space RHS.
    //
    // The restricted form also drops `fixed` ($-prefixed) species, and is taken
    // for a model that has one, law or no law (issue #2198) — see
    // ss_unknown_species, which is where that rule lives, shared with the
    // dY_ss/dp solve and the stability certificate. The full system is that of
    // a model with no law, no mask and no fixed species; an all-true mask is
    // not masked at all (see make_subspace).
    const bool use_reduced = ss_restricts(model, cl_copy, sub);
    if (use_reduced) {
        if (cl_copy.empty()) {
            cl_copy.n_species = ns;
        }
        std::vector<int> unknowns = ss_unknown_species(model, cl_copy, sub);
        if (unknowns.empty()) {
            // Every included species is fixed or pinned by a conservation law,
            // so there is no Newton system to build, and nothing to move: the
            // state is the solve's, converged where it passes as any root does
            // (issue #2198; a model of $-fixed species alone took the full
            // system before, whose zero rows KINSOL read as a root at once).
            model.get_state_into(result.concentrations.data());
            result.residual = compute_residual(rhs, result.concentrations.data(), ns, sub);
            result.converged =
                ss_accepts(model, rhs, opts, sub, result.concentrations.data(), result.residual) &&
                ss_state_is_physical(result.concentrations, ss_negative_slack(opts));
            return result;
        }
        cl_copy.independent = std::move(unknowns);
    }
    const int n_ind = use_reduced ? static_cast<int>(cl_copy.independent.size()) : ns;

    // RAII guards
    SunContextGuard ctx;
    if (!ctx) {
        throw std::runtime_error(sun_context_failure(ctx, " (kinsol)"));
    }

    // Route this KINSOL context's error/warning log to the null sink. In the
    // two-tier solver a KINSOL failure (non-convergence, or the unrecoverable
    // dense linear-solver setup failure on a structurally singular reduced
    // Jacobian — GH #27 Bug 3, e.g. Barua 2013's 404×404 rank-deficient system)
    // is EXPECTED and handled by falling back to integration, so its stderr
    // spam is noise. Hard misuse still surfaces via the flag checks below.
    // The warnings go to standard error otherwise (issue #1680), and a caller
    // who set SUNLOGGER_WARNING_FILENAME keeps them where it says; the
    // expected errors are dropped either way.
    {
        SUNLogger logger = nullptr;
        if (SUNContext_GetLogger(ctx, &logger) == SUN_SUCCESS && logger != nullptr) {
            SUNLogger_SetErrorFilename(logger, bngsim::null_device);
            if (!caller_routes_sundials_warnings()) {
                SUNLogger_SetWarningFilename(logger, bngsim::null_device);
            }
        }
    }

    NVectorGuard y(N_VNew_Serial(n_ind, ctx));
    double *y_data = y.data();

    if (use_reduced) {
        // Extract independent species concentrations
        for (int k = 0; k < n_ind; ++k) {
            y_data[k] = model.species()[cl_copy.independent[k]].concentration;
        }
    } else {
        for (int i = 0; i < ns; ++i) {
            y_data[i] = model.species()[i].concentration;
        }
    }

    NVectorGuard scale(N_VNew_Serial(n_ind, ctx));
    N_VConst(1.0, scale);

    KinsolMemGuard kin_mem(KINCreate(ctx));
    if (!kin_mem) {
        throw std::runtime_error("KINCreate failed");
    }

    int flag;
    ReducedKinsolData rd{&rhs, &model, &cl_copy};
    SteadyStateUserData ud{&rhs, &model};

    if (use_reduced) {
        flag = KINInit(kin_mem, kinsol_reduced_rhs, y);
        KINSetUserData(kin_mem, &rd);
    } else {
        flag = KINInit(kin_mem, kinsol_rhs, y);
        KINSetUserData(kin_mem, &ud);
    }

    if (flag != KIN_SUCCESS) {
        throw std::runtime_error("KINInit failed");
    }

    // Under "scaled" the polish is taken to the root, where its steps stop
    // moving the state, and the root is then asked what any state is asked
    // (issue #1001); a norm of f in the model's units would stop it short.
    KINSetFuncNormTol(kin_mem,
                      opts.criterion_by_distance ? std::numeric_limits<double>::min() : opts.tol);
    KINSetScaledStepTol(kin_mem, 1e-15); // allow very small steps
    KINSetNumMaxIters(kin_mem, max_iters);
    if (fresh_jacobian)
        KINSetMaxSetupCalls(kin_mem, 1);
    // Set max Newton step large enough for the problem scale
    double max_newton_step = 0.0;
    for (int i = 0; i < n_ind; ++i) {
        double v = std::abs(y_data[i]);
        if (v > max_newton_step)
            max_newton_step = v;
    }
    // Issue #1190: re-pivoted, each law's largest member is rebuilt rather than
    // solved for, but the step Newton has to take can still be the size of its
    // total. Sized by the unknowns alone, A <-> B at a total of 1e8, from A = 1
    // to a root at A ≈ 1e8, took five steps of 1e6 and KINSOL gave up, where the
    // model's pivots, with B an unknown, converged in two.
    if (repivot) {
        for (int d : cl_copy.dependent) {
            if (d >= 0) {
                max_newton_step =
                    std::max(max_newton_step, std::abs(model.species()[d].concentration));
            }
        }
    }
    max_newton_step = std::max(max_newton_step * 100.0, 1e6);
    KINSetMaxNewtonStep(kin_mem, max_newton_step);

    SUNMatrixGuard A_guard(SUNDenseMatrix(n_ind, n_ind, ctx));
    SUNLinSolGuard LS_guard(ss_make_dense_linsol(y, A_guard, ctx, model, n_ind));
    KINSetLinearSolver(kin_mem, LS_guard, A_guard);

    // The polish's Newton matrix (issue #127). Same gate as the march, so a
    // single solve does not difference in one tier and use the closed form in
    // the other; the reduced callback carries the projection onto the unknown
    // set that the difference quotient it replaces got for free.
    if (ss_install_solver_jacobian(rhs, opts)) {
        flag = KINSetJacFn(kin_mem, use_reduced ? kinsol_reduced_jac : kinsol_jac);
        if (flag != KIN_SUCCESS) {
            throw std::runtime_error("KINSetJacFn failed");
        }
    }

    // Solve — use KIN_NONE (pure Newton) for reduced systems since the
    // reduced Jacobian is non-singular by construction. For full-space
    // systems, also use KIN_NONE (the auto fallback to integration
    // handles convergence failure gracefully).
    flag = KINSol(kin_mem, y, KIN_NONE, scale, scale);
    rethrow_ss_callback_error(rd);
    rethrow_ss_callback_error(ud);

    // Distinguish "the linear solver is unusable on this system" from ordinary
    // non-convergence — see the note on `linsolv_failed` above.
    if (linsolv_failed) {
        *linsolv_failed = (flag == KIN_LINSOLV_NO_RECOVERY || flag == KIN_LINIT_FAIL ||
                           flag == KIN_LSETUP_FAIL || flag == KIN_LSOLVE_FAIL);
    }

    // Check result
    long int nfe = 0, nni = 0;
    KINGetNumFuncEvals(kin_mem, &nfe);
    KINGetNumNonlinSolvIters(kin_mem, &nni);
    result.n_steps = static_cast<int>(nni);
    result.n_rhs_evals = static_cast<int>(nfe);

    // Under "scaled", a burst-free solve and the polish are accepted by the
    // residual test (issue #1001) at whatever iterate KINSOL ends: stopped by
    // the step, a burst-free solve went its 200 iterations on every start of
    // egfr_path, its RA() going to 0 as 1/t.
    if (flag >= 0 || (opts.criterion_by_residual && flag == KIN_MAXITER_REACHED)) {
        result.converged = true;
    }

    // Reconstruct full concentrations
    if (use_reduced) {
        std::vector<double> y_full(ns, 0.0);
        for (int i = 0; i < ns; ++i)
            y_full[i] = model.species()[i].concentration;
        reconstruct_full(y_data, y_full.data(), ns, cl_copy);
        for (int i = 0; i < ns; ++i)
            result.concentrations[i] = y_full[i];
    } else {
        for (int i = 0; i < ns; ++i)
            result.concentrations[i] = y_data[i];
    }

    // Compute actual residual using full state and verify convergence.
    //
    // GH #27 Bug 1: the old guard was `if (residual >= tol) converged = false`.
    // When Newton walks a species negative, Hill/power rate laws yield NaN, so
    // compute_residual returns NaN — and `NaN >= tol` is false, so a NaN result
    // was reported converged (returning conc=[nan, …]). Use the positive test
    // `!(residual < tol)` (true for NaN) and additionally reject any non-finite
    // or clearly-negative concentration, so an unphysical Newton root never
    // passes as a converged steady state.
    result.residual = compute_residual(rhs, result.concentrations.data(), ns, sub);
    if (!ss_accepts(model, rhs, opts, sub, result.concentrations.data(), result.residual) ||
        !ss_state_is_physical(result.concentrations, ss_negative_slack(opts))) {
        result.converged = false;
    }

    // RAII guards handle cleanup automatically

    return result;
}

// ---------------------------------------------------------------------------
// Two-tier steady-state solver (GH #27): integrate FIRST, then Newton
// ---------------------------------------------------------------------------
//
// The manuscript's two-tier method is tier 1 = CVODE integration with early
// termination, tier 2 = KINSOL Newton polish. The previous default ran them in
// the OPPOSITE order — Newton seeded at the raw initial condition, integration
// only as a non-convergence fallback — so on any model whose f(y)=0 has several
// roots (e.g. kinetic proofreading) Newton would *converge* to a spurious root
// the dynamics never reach and the fallback never fired (GH #27 Bug 2).
//
// Here integration carries the state into the physical root's basin and Newton
// polishes from there. The open question the issue flags is how tight the burst
// must be — it is model-dependent. We make it ADAPTIVE without ever trusting a
// single unvalidated Newton solve: a KINSOL root is accepted only when it is
// *seed-stable*, i.e. two Newton solves from successively tighter integration
// bursts land on the same state (ss_states_agree). A unique-root model confirms
// on the first pair of bursts (fast — the speedup the issue wants to see); a
// multi-root model's Newton roots keep drifting with the seed until the burst
// has essentially converged, so it simply integrates to the physical root. Any
// non-finite / non-converged / structurally-singular (Bug 3) Newton attempt is
// discarded and integration continues. The result is correct on every model,
// with the root-finding speedup surfacing exactly where it is trustworthy.
//
// Burst tolerances form a scale-free ladder: the residual ||f||_2/n at the IC,
// reduced by a decade for the first burst and by two decades per rung after,
// floored at opts.tol. Each rung CONTINUES the previous burst's march on a
// single SteadyStateMarcher — same CVODE memory, so the BDF order and step size
// carry over too, not just the state (integration conserves mass, so the reduced
// Newton's conservation constants, recomputed from that state, are unchanged).
// The total integration work is therefore one march to the tightest rung, not a
// restart per rung; only the stop criterion tightens.

// The most sets of branches one attempt is solved on (ss_newton_from).
static constexpr std::size_t kMostBranchesTried = 100;

// Newton polish seeded from `seed`; returns the KINSOL result. The model's live
// species are set to `seed` first (solve_by_integration / solve_by_newton read
// the IC from there). KINSOL construction can throw (KINInit/KINCreate) — the
// caller treats a throw as a failed, non-accepted attempt.
//
// On the held engine KINSOL solves on the branches the engine stands on, and its
// root is one only where the sign of every switch's surface there gives the
// branch it was solved on (contract G12, issue #2058). Where one does not, the
// solve is made again from the root on the branches the signs give. A root whose
// branches come round again, as on both sides of a surface the flow holds the
// state on, is none. The engine is left standing on the branches of the root.
//
// A root on a surface to within the root finder's tolerance agrees with either
// side of it. Where it is a root on one side alone, and not on the side the
// condition is written to have there, the root the model has on that side is the
// one taken: a calcium channel's `if(V < 50, ...)` whose first branch comes to
// rest at V = 50. A state that comes to rest on a surface where the two sides'
// rates are the same, `if(r > 0, r, 0)` at r = 0, is a root on both.
static SteadyStateResult ss_newton_from(NetworkModel &model, SteadyStateRhs &rhs,
                                        const SteadyStateOptions &opts, const ResidualSubspace &sub,
                                        const std::vector<double> &seed,
                                        bool *linsolv_failed = nullptr, int max_iters = 200,
                                        bool fresh_jacobian = false) {
    model.set_state_from(seed.data());
    SteadyStateResult r =
        solve_by_newton(model, rhs, opts, sub, linsolv_failed, max_iters, fresh_jacobian);
    SteadyMarchEngine *const engine = rhs.engine();
    if (engine == nullptr)
        return r;
    // (A matrix that is singular on another branch says nothing of this one's.)
    const auto solve_again = [&] {
        model.set_state_from(r.concentrations.data());
        SteadyStateResult next =
            solve_by_newton(model, rhs, opts, sub, nullptr, max_iters, fresh_jacobian);
        next.n_steps += r.n_steps;
        next.n_rhs_evals += r.n_rhs_evals;
        return next;
    };
    std::vector<std::shared_ptr<const SteadyMarchEngine::Standing>> tried{engine->standing()};
    while (r.converged && !engine->agree_at(r.concentrations.data())) {
        tried.push_back(engine->standing());
        const auto again = [&](const auto &at) { return at->same_branches(*tried.back()); };
        if (tried.size() > kMostBranchesTried ||
            std::any_of(tried.begin(), tried.end() - 1, again)) {
            r.converged = false;
            return r;
        }
        r = solve_again();
    }
    if (!r.converged)
        return r;
    SsStandsBack where_it_was_solved(rhs);
    const double *y = r.concentrations.data();
    if (!engine->agree_at(y, /*as_written=*/true) &&
        !ss_accepts(model, rhs, opts, sub, y, compute_residual(rhs, y, model.n_species(), sub))) {
        SteadyStateResult as_written = solve_again();
        if (as_written.converged &&
            engine->agree_at(as_written.concentrations.data(), /*as_written=*/true)) {
            where_it_was_solved.stay();
            return as_written;
        }
    }
    return r;
}

// ── Is a polished root one the dynamics can actually rest on? (issue #78) ────
//
// Seed stability and dynamical stability are different properties, and only the
// second is what a caller asking for a steady state wants. The ladder's
// agreement test asks whether REFINING THE SEED moves the root; near a
// separatrix the trajectory slows to a crawl, so two successively tighter bursts
// hand KINSOL near-identical seeds a few percent from the saddle, both polish to
// it, and the two agree — the guard is satisfied precisely where it is needed.
// The Gardner toggle at alpha_2 = 53.53 returns the saddle [28.245, 1.830] with
// residual 2.8e-10 and converged=True, a state one part in 1e6 either side of
// which runs away to a DIFFERENT attractor.
//
// What settles it is the Jacobian's spectrum at the root: a steady state the
// system can occupy has every eigenvalue in the closed left half-plane.
// `Undetermined` means the certificate could not answer (see the definition
// below) and the root is then accepted exactly as it was before #78 — a guard
// that cannot decide must not overturn behavior.
enum class RootStability { Undetermined, Stable, Unstable };

// The verdict and the spectrum it was read off (issue #523). `eigenvalues` is
// filled whenever the eigensolver ran and answered — the reduced Jacobian's
// spectrum, sorted by descending real part — and left empty when the certificate
// declined before that point (too many unknowns, no unknowns, a solver failure).
// An all-zero spectrum is reported as-is alongside `Undetermined`: the numbers
// are real, it is the verdict they cannot support.
struct RootCertificate {
    RootStability verdict = RootStability::Undetermined;
    std::vector<std::complex<double>> eigenvalues;
};

static RootCertificate certify_root_stability(NetworkModel &model, SteadyStateRhs &rhs,
                                              const SteadyStateOptions &opts,
                                              const ResidualSubspace &sub,
                                              const std::vector<double> &y);

// SteadyStateResult::root_stability spelling of a verdict.
static const char *root_stability_name(RootStability s) {
    switch (s) {
    case RootStability::Stable:
        return "stable";
    case RootStability::Unstable:
        return "unstable";
    default:
        return "undetermined";
    }
}

// Issue #524: KINSOL from the state the model holds, on the reduced system, and
// nothing else. Converged only on a finite, physical root under `tol`; the
// stability certificate's verdict and spectrum are reported on it, never acted
// on: enumerating roots wants the saddles too. The model's state is restored.
//
// A throw is not caught. The ladder below may treat one as a failed attempt
// because integration answers after it; here nothing does, and what throws is a
// rate law refusing (issue #589) or KINSOL not building, on every start alike.
// Caught, it came back as a result with no state, which find_steady_state then
// read past the end of: the mratio refusal crashed the interpreter.
static SteadyStateResult solve_by_newton_from_state(NetworkModel &model, SteadyStateRhs &rhs,
                                                    const SteadyStateOptions &opts,
                                                    const ResidualSubspace &sub) {
    const int ns = model.n_species();
    std::vector<double> start(ns);
    model.get_state_into(start.data());
    struct Restore {
        NetworkModel &model;
        const std::vector<double> &state;
        ~Restore() { model.set_state_from(state.data()); }
    } restore{model, start};
    // The certificate's verdict and spectrum on a root. Issue #1191: a caller
    // that certifies each distinct root once skips it, and the result carries
    // no verdict.
    const auto certify = [&](SteadyStateResult &root) {
        if (!opts.certify_root)
            return;
        RootCertificate cert = certify_root_stability(model, rhs, opts, sub, root.concentrations);
        root.root_stability = root_stability_name(cert.verdict);
        root.eigenvalues = std::move(cert.eigenvalues);
    };
    // Issue #1191: the start taken as the root, with no Newton step, so the
    // verdict is that of the state the caller reports. Solved again from
    // there instead, 6 of fceri_ji's 15 roots did not converge a second time.
    if (opts.certify_start) {
        SteadyStateResult at;
        at.method_used = "newton";
        at.species_names = model.species_names();
        at.concentrations = start;
        at.n_residual_species = static_cast<int>(sub.included.size());
        at.excluded_species = sub.excluded;
        at.residual = compute_residual(rhs, start.data(), ns, sub);
        at.converged = ss_accepts(model, rhs, opts, sub, start.data(), at.residual) &&
                       ss_state_is_physical(start, ss_negative_slack(opts));
        if (at.converged)
            certify(at);
        return at;
    }
    // One solve from a state: KINSOL, the few steps of #1190 where round-off
    // alone failed it, and the polish.
    const auto solve_from = [&](const std::vector<double> &from) {
        // solve_by_newton already demotes a non-finite, unphysical or over-tol root.
        SteadyStateResult r = ss_newton_from(model, rhs, opts, sub, from);
        // Issue #1190: each law is pivoted on its largest member at the state the
        // solve starts from, and Newton can end where another member is the
        // largest: a start with R1 drawn above the pool ended on the toggle's
        // roots, 4e-11 and 2e-7 of them off, at a residual of 2.7e-9 and 4.4e-8
        // over tol = 1e-9, with the round-off in a member grown small. A few steps
        // from where it ended, pivoted there, settle a root round-off alone failed;
        // a start that is not near a root stays failed.
        if (!r.converged && !r.concentrations.empty() &&
            ss_state_is_physical(r.concentrations, ss_negative_slack(opts))) { // and finite
            SteadyStateResult again =
                ss_newton_from(model, rhs, opts, sub, r.concentrations, nullptr, 5);
            if (again.converged) {
                again.n_steps += r.n_steps;
                again.n_rhs_evals += r.n_rhs_evals;
                r = std::move(again);
            }
        }
        if (r.converged) {
            // KINSOL stops at the first iterate under tol, and along a slow mode
            // that can be well off the root: from 40 starts each, Haugh2b, nfkb and
            // four more nets with one steady state clustered as 2 to 5, the copies
            // 1e-5 to 0.26 off it in some species. Newton converges quadratically
            // from there, so a few more steps place the root; they are kept when
            // they leave the residual no larger, which round-off can prevent.
            SteadyStateOptions polish = opts;
            polish.tol = opts.tol * 1e-3;
            SteadyStateResult p =
                ss_newton_from(model, rhs, polish, sub, r.concentrations, nullptr, 3);
            // Under "scaled" (issue #1001) the polished state is kept only if it
            // passes that test too: a residual no larger is not a step no larger.
            if (p.residual <= r.residual &&
                ss_state_is_physical(p.concentrations, ss_negative_slack(opts)) &&
                (!opts.criterion_by_distance ||
                 ss_accepts(model, rhs, opts, sub, p.concentrations.data(), p.residual))) {
                p.converged = true;
                p.n_steps += r.n_steps;
                p.n_rhs_evals += r.n_rhs_evals;
                r = std::move(p);
            }
        }
        return r;
    };
    SteadyStateResult r = solve_from(start);
    if (r.converged) {
        // Issue #1730: under "scaled" this solve is accepted by the residual
        // test wherever KINSOL ends, and it can end well short of its root. On
        // a nanomolar switch on a conservation law one start ran its 200
        // iterations out 0.5% off the root, a Newton step of 3.8e4 tolerances
        // from it, under tol all the same. Solved once more from there, it
        // reached the root in four steps. The second answer is kept where it
        // is within tolerance of its root, or nearer than a first whose step
        // could be taken; a first with no step to take (a singular matrix,
        // +inf) is not given up for a state merely some finite way off. A
        // start whose state goes to its root as 1/t stays where the first
        // solve left it, converged by the residual as before, and so does one
        // whose second solve throws: the first answer was a result before
        // there was a second solve. Above kNewtonDistanceMost unknowns the
        // step is not taken (NaN) and nothing is solved again.
        if (opts.criterion_by_residual) {
            const double short_by =
                ss_newton_distance(model, rhs, opts, sub, r.concentrations.data());
            // Reported as measured here (find_steady_state), not measured
            // again: a Jacobian and a factorization a solve.
            r.newton_distance = short_by;
            if (short_by > 1.0) {
                try {
                    SteadyStateResult again = solve_from(r.concentrations);
                    const double then =
                        again.converged
                            ? ss_newton_distance(model, rhs, opts, sub, again.concentrations.data())
                            : short_by;
                    const int steps = r.n_steps + again.n_steps;
                    const int evals = r.n_rhs_evals + again.n_rhs_evals;
                    if (again.converged &&
                        (then <= 1.0 || (std::isfinite(short_by) && then < short_by))) {
                        r = std::move(again);
                        r.newton_distance = then;
                    }
                    r.n_steps = steps; // the second solve's work, kept or not
                    r.n_rhs_evals = evals;
                } catch (const std::exception &) {
                    model.set_state_from(r.concentrations.data());
                }
            }
        }
        certify(r);
    }
    return r;
}

static SteadyStateResult solve_by_newton_two_tier(NetworkModel &model, SteadyStateRhs &rhs,
                                                  const SteadyStateOptions &opts,
                                                  const ResidualSubspace &sub,
                                                  bool *integrator_failed = nullptr,
                                                  double *departed = nullptr) {
    const int ns = model.n_species();

    // Snapshot the initial condition so the model is restored on return (the
    // public contract: steady_state() without sensitivity leaves ICs intact).
    std::vector<double> ic(ns);
    model.get_state_into(ic.data());

    auto restore = [&]() { model.set_state_from(ic.data()); };

    // Accept a KINSOL result only if it converged to a finite, physical root,
    // and one the dynamics can vouch for (issue #1526): KINSOL holds every
    // species the mask leaves out where the seed has it, so a root of the kept
    // equations is a steady state only where the masked inputs are at rest
    // too (ss_inputs_let_a_root). With G of
    // BIOMD0000000341 masked, I = B = 0 is a root for every G;
    // two bursts agreed on it and (249.994, 0, 0) came back, converged and
    // 'stable', with dG/dt = 504, for (100, 10, 300). A root turned down
    // costs nothing but the attempt: the march goes on.
    auto root_of_the_kept = [&](const SteadyStateResult &r) {
        return r.converged && r.method_used == "newton" &&
               ss_accepts(model, rhs, opts, sub, r.concentrations.data(), r.residual) &&
               ss_state_is_physical(r.concentrations, ss_negative_slack(opts));
    };
    // And on the branches a clock has yet to put the state on (issue #2058).
    auto accept = [&](const SteadyStateResult &r) {
        const double *y = r.concentrations.data();
        const auto inputs_let_it = [&] {
            return ss_inputs_let_a_root(model, rhs, opts, sub, y, opts.tol);
        };
        return root_of_the_kept(r) && inputs_let_it() && ss_at_rest_ahead(rhs, y, [&] {
                   return ss_accepts(model, rhs, opts, sub, y, compute_residual(rhs, y, ns, sub)) &&
                          inputs_let_it();
               });
    };

    // How many burst-seeded roots the stability certificate turned down, carried
    // onto whatever this solve ends up returning (issue #78) — otherwise a
    // rejection is invisible from the outside and the fallback to integration
    // reads as an ordinary slow solve.
    int n_rejected = 0;
    // Set once the ladder's integrator exists; every return below funnels through
    // `finish`, so reading it there reports a failed march from any rung without
    // a flag at each exit (issue #127's retry trigger).
    const SteadyStateMarcher *ladder = nullptr;
    auto finish = [&](SteadyStateResult r) {
        r.n_unstable_roots_rejected = n_rejected;
        if (integrator_failed) {
            *integrator_failed = ladder != nullptr && ladder->integrator_failed();
        }
        return r;
    };

    double r0 = compute_residual(rhs, ic.data(), ns, sub);
    if (!std::isfinite(r0) && rhs.engine() != nullptr && !rhs.sliding()) {
        // The branch a run goes to from a surface it starts on can have no value on it,
        // as 1/n in `if(n > 0, 1/n, 0)` at n = 0: the rates there are those as written.
        const SsStandsBack on_the_branch(rhs);
        rhs.engine()->agree_at(ic.data(), /*as_written=*/true);
        r0 = compute_residual(rhs, ic.data(), ns, sub);
    }

    // IC already at steady state: a single Newton polish (which converges
    // immediately) reports the canonical "newton" without any integration.
    //
    // The certificate runs here but does NOT reject: the caller's own initial
    // condition is the root, so integration would return the very same state and
    // there is nothing else to fall back to. An unstable verdict is reported
    // instead of acted on — "you handed me an equilibrium the system cannot sit
    // on" is the useful answer, and it is one the caller could not previously get.
    //
    // Issue #1526: where a masked input is moving at the start, the kept
    // species are at rest only until it arrives (X = 0 with dM/dt = 1), and
    // integration would not return this state. `accept` turns the root down
    // then, and the ladder below integrates. `start_waits_for_inputs`: the
    // start is a root of the kept equations, turned down for its inputs, or
    // for a switch a clock has yet to turn, alone.
    bool start_waits_for_inputs = false;
    if (ss_accepts(model, rhs, opts, sub, ic.data(), r0)) {
        SsStandsBack at_the_start(rhs);
        SteadyStateResult r;
        try {
            r = ss_newton_from(model, rhs, opts, sub, ic);
        } catch (...) {
            r.converged = false;
        }
        if (accept(r)) {
            RootCertificate cert = certify_root_stability(model, rhs, opts, sub, r.concentrations);
            r.root_stability = root_stability_name(cert.verdict);
            r.eigenvalues = std::move(cert.eigenvalues);
            restore();
            at_the_start.stay();
            return finish(std::move(r));
        }
        start_waits_for_inputs = root_of_the_kept(r);
    }

    constexpr double AGREE_RTOL = 1e-4; // seed-stability tolerance (see header)
    constexpr int MAX_RUNGS = 14;
    // Cap on burst-seeded Newton attempts. Two agreeing attempts accept a
    // unique-root model on rung 1; a multi-root model's attempts keep drifting,
    // so after this many we stop probing and just integrate (KINSOL adds only
    // cost there). Correctness is unaffected: integration is always the answer.
    constexpr int MAX_NEWTON_ATTEMPTS = 6;

    std::vector<double> prev_newton;
    bool have_prev = false;
    int newton_attempts = 0;
    // Cleared the moment KINSOL reports it cannot factor the system at all
    // (Bug 3: Barua 2013's reduced Jacobian is structurally singular, so it is
    // singular at EVERY seed). Retrying then only buys MAX_NEWTON_ATTEMPTS
    // doomed dense n_ind×n_ind factorizations, which on a 409-species model is
    // the dominant cost of a solve that was always going to end in integration.
    bool newton_viable = true;

    // The root the certificate last turned down (issue #78). While the
    // trajectory is still creeping past a saddle, every rung's polish lands back
    // on it; without this, each landing would pay for another eigen-decomposition
    // to reach the same verdict.
    std::vector<double> rejected_root;
    bool have_rejected = false;

    std::vector<double> seed = ic;
    // The bursts' targets are residuals relative to the start's, and under
    // "scaled" go on falling: the parity tolerance is a number in the model's
    // units, which a model in small units is under from the start (#1001).
    const double bt_floor = opts.criterion_by_distance ? 0.0 : opts.tol;
    double bt = std::max(r0 * 0.1, bt_floor);

    // One integrator for the whole ladder: each rung CONTINUES this march (the
    // early-exit Newton probe above may have left the model's live state
    // elsewhere, so re-seed it from the IC the marcher is about to read).
    restore();
    SteadyStateMarcher marcher(model, rhs, opts, sub);
    ladder = &marcher;
    // A state the ladder's march returns, with how far that march ran from
    // it where it ran away (issue #2207, SteadyStateMarcher::departed).
    auto finish_march = [&](SteadyStateResult r) {
        if (departed)
            *departed = marcher.departed();
        return finish(std::move(r));
    };

    // Issue #1526: a burst target of 0 is one no march reaches. It is what a
    // start turned down for its inputs alone leaves where the criterion is
    // the step's (the bursts' floor is 0 there, and tol elsewhere) and the
    // kept residual is exactly 0 at the start (X = 0 while M is on its way):
    // the burst was then a march to the end of max_time, or to where the
    // kept residual stopped falling. hawse_reduced_boolean with only its
    // 16th species kept took 12,877,345 steps of a max_time of 100 there,
    // its kept residual still falling beside species that never settle.
    // The ladder has no rung to offer such a start, and goes to its last
    // march, the one method="integration" runs: 1 step and the run test on
    // that model. So does every such start where the criterion is the
    // step's, whatever its kept residual: the run test is the verdict there,
    // and a tenth of a residual of rounding size is a target as far out of
    // reach. MODEL1712050008 with only S4_c kept starts with a kept residual
    // of 8.9e-16, and came back unconverged from a burst of 2,735 steps, for
    // the 1 step method="integration" takes.
    const bool no_rung = start_waits_for_inputs && opts.criterion_by_distance;
    for (int rung = 0; rung < MAX_RUNGS && !no_rung; ++rung) {
        // Tier 1: continue integrating from the previous rung's end state to bt.
        double burst_residual = 0.0;
        const bool burst_converged = marcher.march(bt, &burst_residual);
        SteadyStateResult burst = marcher.make_result(burst_converged, burst_residual);
        seed = burst.concentrations;

        if (ss_lets_a_march_stop(model, rhs, opts, sub, burst.concentrations.data(),
                                 burst.residual)) {
            // Integration itself reached the parity tolerance — done. (Under
            // "scaled", a burst out of time may stop at a state that is; the
            // residual test leaves the burst's own verdict as it was.)
            if (opts.criterion_by_distance) {
                burst.converged = true;
            }
            restore();
            return finish_march(std::move(burst));
        }
        if (!burst.converged) {
            // Could not reach even this (looser) burst tolerance within max_time
            // (a slow/oscillatory system, or a residual floor above tol like
            // Barua 2013). Integration is the best available answer.
            restore();
            return finish_march(std::move(burst));
        }

        // Tier 2: Newton polish from the burst state. Accept only when a second
        // attempt lands on the same root (seed-stable); the first attempt just
        // seeds the comparison. A raw-IC Newton is never trusted alone — that is
        // exactly the Bug 2 hazard. None from a state on a slide, which is at
        // rest at no branch's root (issue #2058).
        if (newton_viable && newton_attempts < MAX_NEWTON_ATTEMPTS && !rhs.sliding()) {
            SsStandsBack where_the_burst_ended(rhs);
            ++newton_attempts;
            SteadyStateResult nr;
            bool linsolv_failed = false;
            try {
                nr = ss_newton_from(model, rhs, opts, sub, seed, &linsolv_failed);
            } catch (...) {
                // KINCreate / KINInit failed: as unrecoverable as a singular
                // factorization, and just as seed-independent.
                nr.converged = false;
                linsolv_failed = true;
            }
            if (linsolv_failed) {
                newton_viable = false;
            }
            if (accept(nr)) {
                if (have_rejected &&
                    ss_states_agree(nr.concentrations, rejected_root, AGREE_RTOL)) {
                    // The root the certificate already turned down. Keep
                    // integrating; do not re-certify and do not let it re-pair.
                } else if (have_prev &&
                           ss_states_agree(nr.concentrations, prev_newton, AGREE_RTOL)) {
                    // Seed-stable. Is it a state the dynamics can rest on?
                    RootCertificate cert =
                        certify_root_stability(model, rhs, opts, sub, nr.concentrations);
                    if (cert.verdict == RootStability::Unstable) {
                        // A saddle the trajectory is merely passing near. Discard
                        // it and keep integrating: the burst leaves the saddle's
                        // neighborhood on its own, and a later rung polishes the
                        // attractor the system actually reaches (issue #78).
                        ++n_rejected;
                        rejected_root = nr.concentrations;
                        have_rejected = true;
                        prev_newton.clear();
                        have_prev = false;
                    } else {
                        nr.root_stability = root_stability_name(cert.verdict);
                        nr.eigenvalues = std::move(cert.eigenvalues);
                        restore();
                        where_the_burst_ended.stay();
                        return finish(std::move(nr)); // seed-stable and dynamically stable
                    }
                } else {
                    prev_newton = nr.concentrations;
                    have_prev = true;
                }
            }
        }

        if (bt <= bt_floor)
            break;
        bt = std::max(bt * 0.01, bt_floor);
    }

    // Ladder exhausted without a seed-stable Newton: continue the same march to
    // the full tolerance (a correct, if slower, answer).
    marcher.accept_by_distance();
    double fin_residual = 0.0;
    const bool fin_converged = marcher.march(opts.tol, &fin_residual);
    SteadyStateResult fin = marcher.make_result(fin_converged, fin_residual);
    restore();
    return finish_march(std::move(fin));
}

// ---------------------------------------------------------------------------
// Steady-state sensitivity: dY_ss/dp = -J^{-1} * df/dp
// ---------------------------------------------------------------------------

// kFdEps, the species probe step and the dense column sweep live in
// bngsim/fd_jacobian.hpp (issue #523) so Model.jacobian()'s fallback runs the
// same rule this file does. The parameter probes below are still this file's.

// One-sided step for probing a PARAMETER of value p (issue #76).
//
// Relative to the parameter itself, because the step has to stay inside the
// region where the rate law is locally linear in p and |p| is the only scale
// the model offers for that. What this replaced, `eps * max(|p|, 1)`, floored
// the step at an absolute sqrt(eps) — a small probe only for a parameter of
// order 1. `ode/before_bunching` carries KD = 1e-9, so the probe was 1500% of
// it, the difference quotient was a secant across a decade and a half of the
// rate law's curvature, and dY_ss/dKD came back 15.9x low. A parameter of
// exactly zero has no scale of its own; 1.0 is what the old floor used and
// there is nothing better to be had.
//
// The price is the other end of the tradeoff: where the parameter's own term is
// a tiny fraction of the RHS component it sits in, a step this small loses the
// response to cancellation where the old wide step did not. That is what
// `param_fd_widen()` below repairs, per component (issue #123).
static inline double param_fd_step(double p) { return kFdEps * (p != 0.0 ? std::abs(p) : 1.0); }

// The absolute step `param_fd_step` replaced. Still the right probe for a
// component whose response to the relative one is roundoff — see
// `param_fd_widen()`. Equal to the relative step for |p| >= 1, which is how the
// callers know there is no second probe to take.
static inline double param_fd_wide_step(double p) { return kFdEps * std::max(std::abs(p), 1.0); }

// Unit roundoff (DBL_EPSILON), the relative spacing of doubles.
static constexpr double kUround = 2.220446049250313e-16;

// How many times its own roundoff a probe's response has to be before the
// difference quotient counts as signal (issue #123).
//
// The quotient's relative error is about noise/response, so this is "prefer the
// wide probe once the narrow one is worse than 1%" — matched to the wide
// probe's own typical accuracy on the models where the two disagree, and flat
// in the corpus measurement across two decades either side (see the PR table:
// columns wrong by >1e-3 read 165 / 117 / 91 at C = 16 / 100 / 1000 against 231
// for the relative step alone, while the #76 fixes it preserves fall away above
// this — 184 of 191 at 100, 151 at 1e5).
static constexpr double kFdNoiseFactor = 100.0;

// The absolute roundoff floor of each component of g, given the terms g was
// assembled from (`term_scale`) and g itself.
//
// |g_i| alone is the wrong scale at a steady state: there f_i is a cancellation
// of large rate terms, so its roundoff is set by the TERMS and not by the
// near-zero sum, and a floor built from |f_i| would call every response signal.
static inline double roundoff_floor(double g_i, double term_scale_i) {
    return kUround * std::max(std::abs(g_i), std::abs(term_scale_i));
}

// Term scale of each f_i from the Jacobian row: Σ_j |J_ij|·|y_j|. A rate term of
// degree d in the species contributes d times the term itself, so the row sum is
// the size of what f_i was assembled from — which is what its roundoff scales
// with. J is column-major (J[j*ns + i] = ∂f_i/∂x_j) and already assembled, so
// this is O(n²) arithmetic over memory the caller is holding anyway.
static void rhs_term_scale(const double *J, const double *y, int ns, std::vector<double> &out) {
    out.assign(static_cast<size_t>(ns), 0.0);
    for (int j = 0; j < ns; ++j) {
        const double yj = std::abs(y[j]);
        if (yj == 0.0) {
            continue;
        }
        const double *col = J + static_cast<size_t>(j) * ns;
        for (int i = 0; i < ns; ++i) {
            out[static_cast<size_t>(i)] += std::abs(col[i]) * yj;
        }
    }
}

// Should component i take its ∂g/∂p from the wide probe instead of the narrow
// one? True exactly when the narrow probe's response does not clear that
// component's roundoff floor by `kFdNoiseFactor` — i.e. when the quotient it
// would give is roundoff rather than a derivative.
static inline bool param_fd_widen(double response, double g_i, double term_scale_i) {
    return std::abs(response) <= kFdNoiseFactor * roundoff_floor(g_i, term_scale_i);
}

// ---------------------------------------------------------------------------
// The Jacobian at a state, and its restriction to the unknown subspace
// ---------------------------------------------------------------------------

// Dense column-major J (ns×ns) at `y`: closed form when the model has one,
// else exact by dual numbers where the model has a dual evaluation (issue
// #1330), else one-sided finite differences (one RHS evaluation per column).
// Returns the SteadyStateResult::sens_jacobian_source spelling of which ran.
// `*tied` (where given) says whether the dual one met a state where a law
// changes branch, from which side the matrix is not the same (dual.hpp).
// `exact` false keeps the difference quotient where there is no closed form:
// for a measure that steers the solve, which was tuned on it and which the
// retry on differences (find_steady_state) chose it for.
//
// Shared by dY_ss/dp and the stability certificate (issue #78) so the two read
// the SAME matrix. Left as its own function rather than inlined twice: an FD
// step rule that exists at two sites is a rule that will be improved at one of
// them (the ∂f/∂p probes needed three passes — #63, #76, #123 — to get right).
static const char *ss_fill_state_jacobian(SteadyStateRhs &rhs, const double *y, int ns,
                                          const ResidualSubspace &sub, bool want_analytical,
                                          double *J, bool *tied = nullptr, bool exact = true) {
    if (tied != nullptr) {
        *tied = false;
    }
    if (want_analytical && rhs.has_analytical_jacobian()) {
        rhs.fill_dense_jacobian(0.0, y, J);
        return rhs.jacobian_source();
    }
    // A difference quotient reads a secant, and a law can be written whose
    // secants agree at every pair of steps a check takes (issue #1330). The
    // derivative itself needs no check.
    if (exact && rhs.fill_dual_jacobian(0.0, y, J, DualTie::Value, tied)) {
        return kAutomaticDifferentiation;
    }
    // J[:,j] = (f(y + h·e_j) − f(y)) / h — the sweep in bngsim/fd_jacobian.hpp,
    // which NetworkModel::fill_dense_fd_jacobian runs on the interpreted RHS for
    // the public Model.jacobian() fallback (issue #523).
    fd_dense_state_jacobian([&](double t, const double *yy, double *f) { rhs.eval(t, yy, f); }, 0.0,
                            y, ns, sub.excluded, J);
    return "finite-difference";
}

// Whether every rate of `set` at `y` is what rounding left of the terms it
// was summed from (issue #1526): |f_j| within kFdNoiseFactor of its roundoff
// floor, the measure param_fd_widen calls a response noise by. The terms are
// read off row j of the Jacobian, Σ_k |∂f_j/∂y_k|·|y_k| as rhs_term_scale
// sums a row, on differences where there is no closed form: a size, not a
// derivative. Only the rows of `set` are wanted, so only those are summed,
// over the entries the Jacobian's pattern has in those rows (the pattern
// `set` was read off: ss_with_masked_inputs): the closed form through its
// sparse values, and the differences one column at a time over the columns
// such a row reads. This function fills no n x n matrix, at any size: it is
// asked above kNewtonDistanceMost unknowns. (A model whose compiled fill is
// the dense one goes through that fill's own buffer, SteadyStateRhs::
// fill_sparse_jacobian.) f and its terms scale together, so the answer is
// the same in any units. A rate of exactly 0 passes, and a rate that is not
// a number, or whose row is not finite, does not. The model's state is left
// as it was.
static bool ss_rates_are_rounding(NetworkModel &model, SteadyStateRhs &rhs,
                                  const SteadyStateOptions &opts, const ResidualSubspace &sub,
                                  const double *y, const std::vector<int> &set) {
    const int ns = model.n_species();
    const auto un = static_cast<size_t>(ns);
    std::vector<double> f(un, 0.0);
    rhs.eval(0.0, y, f.data());
    bool all_zero = true;
    for (int j : set) {
        if (!std::isfinite(f[static_cast<size_t>(j)]))
            return false;
        all_zero = all_zero && f[static_cast<size_t>(j)] == 0.0;
    }
    if (all_zero)
        return true;
    const auto &sp = model.jacobian_sparsity();
    if (sp.n != ns || sp.col_ptrs.size() != un + 1)
        return false; // no pattern to read the rows off
    // Where each species of `set` is in `terms`; -1 for the rest.
    std::vector<int> slot(un, -1);
    for (size_t k = 0; k < set.size(); ++k)
        slot[static_cast<size_t>(set[k])] = static_cast<int>(k);
    std::vector<double> terms(set.size(), 0.0);
    // The analytical fill takes its observables from `y`, but the differences
    // run the RHS: the model is put on the state first and handed back after
    // (ss_newton_distance), also where a fill throws.
    struct RestoreState {
        NetworkModel &model;
        std::vector<double> saved;
        ~RestoreState() { model.set_state_from(saved.data()); }
    } restore{model, std::vector<double>(un)};
    model.get_state_into(restore.saved.data());
    model.set_state_from(y);
    if (ss_want_analytical_jacobian(opts.jacobian) && rhs.has_analytical_jacobian()) {
        std::vector<double> vals(static_cast<size_t>(sp.col_ptrs[un]), 0.0);
        rhs.fill_sparse_jacobian(0.0, y, vals.data());
        for (size_t col = 0; col < un; ++col) {
            const double y_col = std::abs(y[col]);
            if (y_col == 0.0)
                continue;
            for (auto k = sp.col_ptrs[col]; k < sp.col_ptrs[col + 1]; ++k) {
                const int at = slot[static_cast<size_t>(sp.row_indices[static_cast<size_t>(k)])];
                if (at >= 0)
                    terms[static_cast<size_t>(at)] +=
                        std::abs(vals[static_cast<size_t>(k)]) * y_col;
            }
        }
    } else {
        // The quotients fd_dense_state_jacobian takes, at its step, for the
        // columns a row of `set` reads.
        const double y_scale = state_probe_scale(y, ns, sub.excluded);
        std::vector<double> f1(un, 0.0);
        std::vector<double> y_pert(y, y + ns);
        for (size_t col = 0; col < un; ++col) {
            const double y_col = std::abs(y[col]);
            if (y_col == 0.0)
                continue;
            bool read = false;
            for (auto k = sp.col_ptrs[col]; k < sp.col_ptrs[col + 1] && !read; ++k)
                read = slot[static_cast<size_t>(sp.row_indices[static_cast<size_t>(k)])] >= 0;
            if (!read)
                continue;
            const double h = fd_probe(y[col], state_fd_step(y[col], y_scale), &y_pert[col]);
            rhs.eval(0.0, y_pert.data(), f1.data());
            y_pert[col] = y[col];
            for (auto k = sp.col_ptrs[col]; k < sp.col_ptrs[col + 1]; ++k) {
                const auto row = static_cast<size_t>(sp.row_indices[static_cast<size_t>(k)]);
                const int at = slot[row];
                if (at >= 0)
                    terms[static_cast<size_t>(at)] += std::abs((f1[row] - f[row]) / h) * y_col;
            }
        }
    }
    for (size_t k = 0; k < set.size(); ++k) {
        const auto uj = static_cast<size_t>(set[k]);
        if (!(std::abs(f[uj]) <= kFdNoiseFactor * roundoff_floor(f[uj], terms[k])))
            return false;
    }
    return true;
}

// Restrict the full column-major J to the unknown species `idx`, projecting the
// dependent species out through the conservation-law reconstruction:
//
//   J_red[i][j] = ∂f_{idx_i}/∂y_{idx_j}
//               = J[idx_i][idx_j] + Σ_k J[idx_i][dep_k] · D[k][j]
//
// where D[k][j] = ∂y_{dep_k}/∂y_{idx_j} is exactly what differentiating
// reconstruct_full() gives. That is the chain rule an older comment here
// described and then abandoned ("for simplicity and robustness, use FD on the
// reduced residual directly"); with a closed-form J to project it is both exact
// and cheaper — the FD sweep cost n_ind more RHS evaluations on top of the ns
// that had already built a full J the reduced path then never looked at.
//
// D follows reconstruct_full()'s ordering: law k solves for its dependent from
// every OTHER species, so it sees the dependents of laws k' < k already updated
// (derivative D[k'][j]) and those of laws k' > k still at their unperturbed
// values (derivative 0). A degenerate law (|L[k,dep]| below the reconstruction
// floor) is skipped there, so its row stays 0. With no laws this is a plain
// submatrix, which is what a mask-only restriction wants.
static void ss_reduce_jacobian(const double *J, int ns, const ConservationLaws &cl,
                               const std::vector<int> &idx, std::vector<double> &J_red) {
    const int n_ind = static_cast<int>(idx.size());
    std::vector<double> D(static_cast<size_t>(cl.n_laws) * n_ind, 0.0);
    for (int k = 0; k < cl.n_laws; ++k) {
        const int dep = cl.dependent[k];
        const double coeff_dep = cl.coefficients[k][dep];
        if (std::abs(coeff_dep) < 1e-15)
            continue; // degenerate — reconstruct_full skips it too
        double *Dk = D.data() + static_cast<size_t>(k) * n_ind;
        for (int j = 0; j < n_ind; ++j) {
            // i = idx_j contributes L[k][idx_j]·1; every other independent
            // contributes 0.
            double acc = cl.coefficients[k][idx[j]];
            // i = dep_{k'} for k' < k contributes L[k][dep_k']·D[k'][j].
            for (int kp = 0; kp < k; ++kp) {
                const int dep_p = cl.dependent[kp];
                if (dep_p == dep)
                    continue; // excluded by the i ≠ dep sum
                acc += cl.coefficients[k][dep_p] * D[static_cast<size_t>(kp) * n_ind + j];
            }
            Dk[j] = -acc / coeff_dep;
        }
    }

    J_red.assign(static_cast<size_t>(n_ind) * n_ind, 0.0);
    for (int j = 0; j < n_ind; ++j) {
        double *col = J_red.data() + static_cast<size_t>(j) * n_ind; // column-major
        const double *Jcol_ind = J + static_cast<size_t>(idx[j]) * ns;
        for (int i = 0; i < n_ind; ++i) {
            col[i] = Jcol_ind[idx[i]];
        }
        for (int k = 0; k < cl.n_laws; ++k) {
            const double d = D[static_cast<size_t>(k) * n_ind + j];
            if (d == 0.0)
                continue;
            const double *Jcol_dep = J + static_cast<size_t>(cl.dependent[k]) * ns;
            for (int i = 0; i < n_ind; ++i) {
                col[i] += Jcol_dep[idx[i]] * d;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Linear-stability certificate at a Newton root (issue #78)
// ---------------------------------------------------------------------------

// How far right of the imaginary axis an eigenvalue has to be, RELATIVE to the
// spectral radius, before the root is called unstable.
//
// The two populations are nowhere near each other, so this is picked from a gap
// rather than tuned. Over the 585-model ode_fullnet corpus every root the
// two-tier solver accepts has max Re(λ)/max|λ| ≤ 3.4e-17 — the zero eigenvalues
// of a conserved system, at roundoff — while the Gardner saddle this issue
// reports sits at +0.169. The floor under the threshold is this file's own
// eigensolver: cross-checked against LAPACK on ~1,000 corpus Jacobians its
// max Re(λ) agrees to 1.1e-8 of the spectral radius in the worst case (a
// defective eigenvalue, where eps^(1/m) accuracy is all any method has), so
// 1e-6 clears the measured error by a hundredfold and the observed instability
// by five decades. Erring low would cost only speed — a rejected root falls back
// to integration, which is the correct answer either way.
static constexpr double kStabilityRelTol = 1e-6;

// Above this many unknowns the certificate declines rather than pay for the
// spectrum. The eigen-decomposition is O(n³) and unblocked: 0.05 s at n=256 and
// 0.68 s at n=512 on a dense matrix, less on the structurally sparse Jacobians
// this corpus has (0.05 s at 356 unknowns, 0.26 s at 624, 2.1 s at 1281 —
// against KINSOL solves of 0.15 s, 0.55 s and 15.2 s on the same models). 512
// bounds the worst case under a second and still covers all but 8 of the
// 585-model corpus. A declined root is reported as "undetermined" and accepted,
// exactly as before #78 — the limit is visible on the result rather than silent.
static constexpr int kStabilitySpectrumMaxN = 512;

// How far apart an entry of the columns solved with the matrices from the two
// sides of a law's change of branch (issue #1330) may be, as a part of itself,
// and the least it is held to, as a part of its column's largest. Both are
// exact matrices: where the side does not matter, the two answers differ by
// what solving a different matrix rounds, and where it does, by the kink.
static constexpr double kDualSidesAgree = 1e-8;
static constexpr double kDualEntryFloor = 1e-10;

// The surfaces of the held engine's switches a root is on, as the hyperplanes the
// states beside it are divided by (issue #2060).
struct SsRootSurfaces {
    struct Plane {
        std::vector<double> gradient; // by the species of the solve; 0 for the others
        // Each surface that is this plane at the root, and whether it rises with it.
        std::vector<std::pair<int, bool>> surfaces;
    };
    // The planes a state can be on either side of, and those it can be on one side
    // of, with that side: a species at 0 has nowhere below it to go.
    std::vector<Plane> crossed;
    std::vector<std::pair<Plane, bool>> beside;
};

// `kept_up`: 1 for each species that cannot go below 0 (nonneg_clamp_mask_of).
static SsRootSurfaces ss_root_surfaces(SteadyMarchEngine &engine, const ResidualSubspace &sub,
                                       const std::vector<char> &kept_up,
                                       const std::vector<double> &y) {
    std::vector<SsRootSurfaces::Plane> planes;
    for (const int r : engine.surfaces_at(y.data(), /*in_rhs=*/true)) {
        std::vector<double> g;
        engine.surface(r, y.data(), &g);
        double size = 0.0;
        for (std::size_t i = 0; i < g.size(); ++i) {
            if (!sub.includes(static_cast<int>(i)))
                g[i] = 0.0;
            size = std::max(size, std::abs(g[i]));
        }
        if (!(size > 0.0) || !std::isfinite(size))
            continue;
        const auto first = std::find_if(g.begin(), g.end(), [](double v) { return v != 0.0; });
        const bool rises = *first > 0.0;
        for (double &v : g)
            v /= rises ? size : -size;
        const auto same = [&](const SsRootSurfaces::Plane &plane) {
            for (std::size_t i = 0; i < g.size(); ++i)
                if (std::abs(plane.gradient[i] - g[i]) > kDualSidesAgree)
                    return false;
            return true;
        };
        auto at = std::find_if(planes.begin(), planes.end(), same);
        if (at == planes.end())
            at = planes.insert(planes.end(), SsRootSurfaces::Plane{g, {}});
        at->surfaces.emplace_back(r, rises);
    }
    SsRootSurfaces out;
    for (SsRootSurfaces::Plane &plane : planes) {
        bool above = false, below = false;
        for (std::size_t i = 0; i < y.size(); ++i) {
            const bool either = plane.gradient[i] != 0.0 && (y[i] != 0.0 || kept_up[i] == 0);
            above = above || either || plane.gradient[i] > 0.0;
            below = below || either || plane.gradient[i] < 0.0;
        }
        if (above && below)
            out.crossed.push_back(std::move(plane));
        else
            out.beside.emplace_back(std::move(plane), above);
    }
    return out;
}

// The matrix at a state on the branches the engine stands on: on the unknowns, with
// its rates and the size of what each was summed from.
struct SsSideOfRoot {
    std::vector<double> matrix, rates, terms;
};

// Where the rates of a side of a surface the root is on take a state beside it: nowhere, where
// they are 0 on it as the root's are; away from the surface; back to it; or along it, where the
// species that jump are not the ones the switch reads.
enum class SsBeside { AtRest, Away, Back, Along };

static SsBeside ss_beside_the_surface(const SsRootSurfaces::Plane &plane, bool above,
                                      const SsSideOfRoot &root, const SsSideOfRoot &side) {
    double way = 0.0;
    bool jumps = false;
    for (std::size_t i = 0; i < plane.gradient.size(); ++i) {
        const double jump = side.rates[i] - root.rates[i];
        if (std::abs(jump) > kDualSidesAgree * std::max(root.terms[i], side.terms[i])) {
            way += plane.gradient[i] * jump;
            jumps = true;
        }
    }
    if (way == 0.0)
        return jumps ? SsBeside::Along : SsBeside::AtRest;
    return (way > 0.0) == above ? SsBeside::Away : SsBeside::Back;
}

// The verdict on a root that is on the surface of a switch, on the held engine
// (issue #2060). The engine reads the rates on one side of it, and the matrix there
// says nothing of the other: S = 0 is at rest on the branch S does not grow on, in
// `if(S > 0, 2*S/(1 + S), 0) - S`, and any S at all grows. So the matrix of each side
// a state can be on is read, and the root is unstable where any is, with that
// side's spectrum. A side whose rates are not 0 at the root takes the state away
// from it, and the root is unstable, or brings it back, as `if(X > 0, -k, 0)` does at
// X = 0, and then the matrix is the other side's. Or it takes the state along the
// surface, as `B' = if(S > 0, 1, 0) - B` does for as long as any S is left, and no
// verdict is given. On more than one surface a state can cross, each side of one is
// read with each of the others, and a verdict is given only where all agree: an
// unstable matrix may be that of a corner its own runs leave at once.
//
// `read_side(y)` gives an SsSideOfRoot, and `read_spectrum(M)` a matrix's certificate.
// False where the root is on no surface.
template <class ReadSide, class ReadSpectrum>
static bool ss_certify_on_surfaces(SteadyStateRhs &rhs, const SteadyStateOptions &opts,
                                   const ResidualSubspace &sub, const std::vector<char> &kept_up,
                                   std::vector<double> y, const ReadSide &read_side,
                                   const ReadSpectrum &read_spectrum, RootCertificate &cert) {
    if (rhs.engine() == nullptr)
        return false;
    SteadyMarchEngine &engine = *rhs.engine();
    // A species rounding left below 0 is at 0.
    const double depth = ss_negative_depth(y, ss_negative_slack(opts));
    for (double &v : y)
        if (v < 0.0 && v >= -depth)
            v = 0.0;
    const SsRootSurfaces on = ss_root_surfaces(engine, sub, kept_up, y);
    if (on.crossed.empty() && on.beside.empty())
        return false;
    // Each side of one is read with each of the others: 8 matrices at the most.
    constexpr std::size_t kMostSurfacesRead = 3;
    if (on.crossed.size() > kMostSurfacesRead)
        return true;
    const SsStandsBack back(rhs);
    const auto stand = [&](const SsRootSurfaces::Plane &plane, bool above) {
        for (const auto &[r, rises] : plane.surfaces)
            engine.stand_beside(r, y.data(), above == rises);
    };
    const auto runs_away = [&](SsSideOfRoot &side) {
        cert = read_spectrum(side.matrix);
        cert.verdict = RootStability::Unstable;
        return true;
    };
    SsSideOfRoot root = read_side(y);
    for (const auto &[plane, above] : on.beside) {
        stand(plane, above);
        SsSideOfRoot side = read_side(y);
        const SsBeside goes = ss_beside_the_surface(plane, above, root, side);
        if (goes == SsBeside::Along)
            return true;
        if (goes == SsBeside::Away)
            return runs_away(side);
        if (goes == SsBeside::Back)
            stand(plane, !above);
    }
    std::vector<std::vector<double>> matrices;
    std::vector<RootCertificate> sides;
    const std::size_t n_sides = std::size_t{1} << on.crossed.size();
    for (std::size_t k = 0; k < n_sides; ++k) {
        for (std::size_t c = 0; c < on.crossed.size(); ++c)
            stand(on.crossed[c], ((k >> c) & 1U) != 0);
        SsSideOfRoot side = read_side(y);
        SsBeside goes = SsBeside::AtRest;
        for (std::size_t c = 0; c < on.crossed.size() && goes == SsBeside::AtRest; ++c)
            goes = ss_beside_the_surface(on.crossed[c], ((k >> c) & 1U) != 0, root, side);
        if (goes == SsBeside::Along || (goes != SsBeside::AtRest && on.crossed.size() > 1))
            return true;
        if (goes == SsBeside::Away)
            return runs_away(side);
        // (Where it brings the state back, the other side of the one surface is read.)
        if (goes == SsBeside::AtRest &&
            std::find(matrices.begin(), matrices.end(), side.matrix) == matrices.end()) {
            matrices.push_back(side.matrix);
            sides.push_back(read_spectrum(side.matrix));
        }
    }
    const auto is = [](RootStability verdict) {
        return [verdict](const RootCertificate &side) { return side.verdict == verdict; };
    };
    if (sides.empty())
        return true;
    const auto unstable = std::find_if(sides.begin(), sides.end(), is(RootStability::Unstable));
    const bool one_verdict = std::all_of(sides.begin(), sides.end(), is(sides.front().verdict));
    if (unstable != sides.end() && (on.crossed.size() <= 1 || one_verdict)) {
        cert = *unstable;
    } else if (one_verdict && !sides.front().eigenvalues.empty()) {
        // The spectrum with the largest real part.
        cert = *std::max_element(sides.begin(), sides.end(), [](const auto &a, const auto &b) {
            return a.eigenvalues[0].real() < b.eigenvalues[0].real();
        });
    }
    return true;
}

static RootCertificate certify_root_stability(NetworkModel &model, SteadyStateRhs &rhs,
                                              const SteadyStateOptions &opts,
                                              const ResidualSubspace &sub,
                                              const std::vector<double> &y) {
    RootCertificate cert;
    const int ns = model.n_species();
    if (ns <= 0 || static_cast<int>(y.size()) != ns)
        return cert;

    // The unknown subspace the polish solved on — the same set, for the same
    // reasons (see ss_unknown_species). It has to be this matrix and not the full
    // one when a mask is in play: a species the caller excluded was held fixed
    // during the solve, so its equation is not part of the dynamics that decides
    // whether THIS root is an attractor. With conservation laws the two agree
    // anyway (range(J) ⊆ ker(L) makes the full spectrum the reduced one plus a
    // zero per law), but the reduced form says so exactly instead of relying on
    // the threshold to ignore those zeros.
    const auto &cl = model.conservation_laws();
    const bool use_reduced = ss_restricts(model, cl, sub);
    std::vector<int> idx;
    if (use_reduced) {
        idx = ss_unknown_species(model, cl, sub);
        if (idx.empty())
            return cert; // every species pinned; no dynamics left
    }
    const int n = use_reduced ? static_cast<int>(idx.size()) : ns;
    if (n > kStabilitySpectrumMaxN)
        return cert;

    // The analytical fill takes its observables from `y`, but the FD fallback
    // runs the RHS, so put the model on the root first and hand it back after.
    // The ns×ns buffer is the same one dY_ss/dp assembles for the same matrix.
    std::vector<double> saved(ns);
    model.get_state_into(saved.data());
    model.set_state_from(y.data());
    std::vector<double> J(static_cast<size_t>(ns) * ns, 0.0);
    bool tied = false;
    ss_fill_state_jacobian(rhs, y.data(), ns, sub, ss_want_analytical_jacobian(opts.jacobian),
                           J.data(), &tied);
    const auto restrict_to_unknowns = [&](std::vector<double> &full) {
        std::vector<double> out;
        if (use_reduced) {
            ss_reduce_jacobian(full.data(), ns, cl, idx, out);
        } else {
            out = std::move(full);
        }
        return out;
    };
    // The verdict and spectrum of one matrix on the unknowns.
    const auto read_spectrum = [n](std::vector<double> &M) {
        RootCertificate out;
        std::vector<double> wr(static_cast<size_t>(n)), wi(static_cast<size_t>(n));
        if (!dense_eigenvalues(M.data(), n, wr.data(), wi.data()))
            return out;

        // Surface the spectrum (issue #523) in a fixed order — descending real
        // part, so eigenvalues[0] is the one the verdict turns on, and a
        // conjugate pair sits adjacent with its +imaginary member first. The
        // eigensolver's own order follows its deflation and is not one a caller
        // can rely on.
        out.eigenvalues.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i)
            out.eigenvalues.emplace_back(wr[i], wi[i]);
        std::stable_sort(out.eigenvalues.begin(), out.eigenvalues.end(),
                         [](const std::complex<double> &a, const std::complex<double> &b) {
                             if (a.real() != b.real())
                                 return a.real() > b.real();
                             return a.imag() > b.imag();
                         });

        double max_re = -std::numeric_limits<double>::infinity();
        double radius = 0.0;
        for (int i = 0; i < n; ++i) {
            max_re = std::max(max_re, wr[i]);
            radius = std::max(radius, std::hypot(wr[i], wi[i]));
        }
        if (!(radius > 0.0)) {
            // Every eigenvalue is zero: the linearization says nothing at all
            // about this root (a fully degenerate system, or one the mask
            // emptied).
            return out;
        }
        out.verdict =
            (max_re > kStabilityRelTol * radius) ? RootStability::Unstable : RootStability::Stable;
        return out;
    };
    const auto read_side = [&](const std::vector<double> &at) {
        SsSideOfRoot side;
        side.rates.resize(static_cast<size_t>(ns));
        rhs.eval(0.0, at.data(), side.rates.data());
        std::vector<double> full(static_cast<size_t>(ns) * ns, 0.0);
        ss_fill_state_jacobian(rhs, at.data(), ns, sub, ss_want_analytical_jacobian(opts.jacobian),
                               full.data());
        // The derivative of `2/(1 + 1/S)` is a number at every S > 0 and none at 0.
        if (!std::all_of(full.begin(), full.end(), [](double v) { return std::isfinite(v); }))
            ss_fill_state_jacobian(rhs, at.data(), ns, sub, /*want_analytical=*/false, full.data(),
                                   nullptr, /*exact=*/false);
        rhs_term_scale(full.data(), at.data(), ns, side.terms);
        side.matrix = restrict_to_unknowns(full);
        return side;
    };
    if (ss_certify_on_surfaces(rhs, opts, sub, nonneg_clamp_mask_of(model), y, read_side,
                               read_spectrum, cert)) {
        model.set_state_from(saved.data());
        return cert;
    }
    // A root where a law changes branch (dual.hpp: abs(S), or sqrt(S·S) = |S|,
    // at S = 0) has a Jacobian from each side, and the one at the state is
    // neither: abs'(0) reads 0, where from above the slope is 1 and from below
    // −1 (issue #2279). Where the two sides differ on the unknowns, each side's
    // matrix is read, as the linearization for a step from the root onto that
    // side; the root is an attractor only if no step it can take runs away. A
    // species at 0 cannot step below 0, so the matrix from below takes the
    // column from above for such a species. Where that leaves the two sides
    // one (every column that differs is of a species at 0: |S| or
    // if(S < 0, 0, f) at S = 0), the matrix from above is the root's. Where
    // one species' column is left differing, the two are the Jacobians of the
    // two sides of its kink, and the root is unstable where either side is,
    // with that side's spectrum. Where more than one is (min(A, B) at A = B),
    // each matrix takes every column from one side, and neither need be the
    // Jacobian of a side a state is on: the root has a verdict only where the
    // two give the same one. Otherwise the root is stable where both sides
    // are, and undetermined. Of two sides that give one verdict, the spectrum
    // is that of the side whose largest real part is the larger. So a root
    // that S > 0 runs away from is not certified for the stable matrix below
    // it, nor read "stable" off the matrix of slope 0, and one that S > 0
    // returns to is not discarded for a side no state is on (−k·|S| at
    // S = 0). Where the sides agree the law's branch does not change the
    // matrix, and it is read as before. A closed form takes abs'(0) = 0 too and says nothing of
    // a branch (issue #507): its matrix is read as before.
    if (tied) {
        std::vector<double> above(J.size(), 0.0), below(J.size(), 0.0);
        const bool sides = rhs.fill_dual_jacobian(0.0, y.data(), above.data(), DualTie::Above) &&
                           rhs.fill_dual_jacobian(0.0, y.data(), below.data(), DualTie::Below);
        model.set_state_from(saved.data());
        if (!sides) {
            return cert;
        }
        // restrict_to_unknowns may take its argument's storage: each side is
        // read through a copy, and `below` is changed before it is read again.
        std::vector<double> scratch = above;
        std::vector<double> m_above = restrict_to_unknowns(scratch);
        scratch = below;
        // A NaN entry compares unequal, and its side's spectrum is not read.
        if (m_above != restrict_to_unknowns(scratch)) {
            // Column j is ∂f/∂y_j (ss_reduce_jacobian reads it so). A NaN
            // entry compares unequal.
            int columns_apart = 0;
            for (int j = 0; j < ns; ++j) {
                const auto col = static_cast<std::ptrdiff_t>(j) * ns;
                if (y[static_cast<size_t>(j)] <= 0.0) {
                    std::copy(above.begin() + col, above.begin() + col + ns, below.begin() + col);
                } else if (!std::equal(above.begin() + col, above.begin() + col + ns,
                                       below.begin() + col)) {
                    ++columns_apart;
                }
            }
            std::vector<double> m_below = restrict_to_unknowns(below);
            // Compared before either is read: the eigensolver works in place.
            const bool one_side = m_below == m_above;
            RootCertificate from_above = read_spectrum(m_above);
            if (one_side) {
                return from_above;
            }
            RootCertificate from_below = read_spectrum(m_below);
            const bool up = from_above.verdict == RootStability::Unstable;
            const bool down = from_below.verdict == RootStability::Unstable;
            if (columns_apart == 1 && up != down) {
                return up ? from_above : from_below;
            }
            if (from_above.verdict == RootStability::Undetermined ||
                from_above.verdict != from_below.verdict) {
                return cert;
            }
            return from_above.eigenvalues[0].real() >= from_below.eigenvalues[0].real()
                       ? from_above
                       : from_below;
        }
    }
    model.set_state_from(saved.data());

    std::vector<double> M = restrict_to_unknowns(J);
    return read_spectrum(M);
}

// dY_ss/dp = -J⁻¹·(∂f/∂p) by the implicit function theorem.
//
// Both factors prefer closed form and fall back to differencing (issue #63):
//
//   J      — the compiled `bngsim_codegen_jac`, else the interpreted
//            fill_dense_analytical_jacobian when analytical_jacobian_complete,
//            else one-sided finite differences (n_species RHS evaluations).
//            This is the same "analytical when complete, FD otherwise" rule
//            jacobian="auto" applies everywhere else, and the same matrix the
//            #78 stability certificate reads (both go through
//            ss_fill_state_jacobian) — and, since issue #127, the same one the
//            march and the polish factor, under the same gate.
//   ∂f/∂p  — the analytical column the codegen sensitivity RHS emits (see
//            SteadyStateRhs::eval_dfdp), else one-sided finite differences in
//            the parameter (one RHS evaluation per parameter).
//
// Before #63 both were unconditionally finite-differenced, at a fixed
// √eps step, through the *interpreted* RHS — ~1300 ExprTk RHS evaluations to
// assemble one Jacobian on a 1281-species model, for a matrix the model already
// had in closed form. Which path ran is now recorded on the result
// (sens_jacobian_source / sens_dfdp_source) rather than being invisible.
// Issue #74 — a mask restricts this solve to the same subspace the convergence
// test used. It has to: a write-only accumulator contributes a structurally zero
// Jacobian COLUMN, so including it makes -J⁻¹ singular at every root and the
// gradient comes back NaN (which is honest, but useless). Restricting the system
// to the included species, with the excluded ones held at the values integration
// left, is exact whenever nothing else's derivative reads them — which is clause
// 3 of NetworkModel::pure_sink_species(), so the recommended mask satisfies it by
// construction. Excluded species get a NaN row: a species with no steady value
// has no steady-state gradient, and 0.0 would be a confident wrong answer.
// ∂x_i(start)/∂p for each requested column, row-major [species*np + param]: how
// the state the solve starts from moves with a parameter that sets an initial
// amount (issue #704). The seeds Python derives from the parameter graph where
// it supplied any, as the time-course seeding takes them (issue #43); else the
// loader's identity references, for a species still at its initial condition
// (issue #113), none once save_concentrations() has made the state its own
// baseline (issue #79), and each over the volume the loader divides an
// amount-valued species by. Read while the model still holds the starting
// state.
static std::vector<double> ss_start_state_sensitivity(const NetworkModel &model,
                                                      const SteadyStateOptions &opts, int ns) {
    const int np = static_cast<int>(opts.sensitivity_params.size());
    std::vector<double> dx0(static_cast<size_t>(ns) * np, 0.0);
    const auto &params = model.parameters();
    std::unordered_map<int, std::vector<int>> columns;
    for (int p = 0; p < np; ++p) {
        for (size_t i = 0; i < params.size(); ++i) {
            if (params[i].name == opts.sensitivity_params[static_cast<size_t>(p)]) {
                columns[static_cast<int>(i)].push_back(p);
                break;
            }
        }
    }
    if (!opts.ic_param_sens.empty()) {
        for (const auto &seed : opts.ic_param_sens) {
            const auto it = columns.find(seed.primary_param_idx0);
            if (it == columns.end() || seed.species_idx0 < 0 || seed.species_idx0 >= ns) {
                continue;
            }
            for (const int p : it->second) {
                dx0[static_cast<size_t>(seed.species_idx0) * np + p] += seed.d_ic_d_primary;
            }
        }
        return dx0;
    }
    if (model.ic_baseline_saved()) {
        return dx0;
    }
    const auto &species = model.species();
    const auto &refs = model.species_ic_param_refs();
    const std::vector<double> divisors = model.species_ic_param_ref_divisors();
    for (size_t r = 0; r < refs.size(); ++r) {
        const auto &ref = refs[r];
        const auto it = columns.find(ref.second);
        if (it == columns.end() || ref.first < 0 || ref.first >= ns) {
            continue;
        }
        const auto &sp = species[static_cast<size_t>(ref.first)];
        if (sp.concentration != sp.initial_conc || sp.ic_superseded) {
            continue; // issue #2120
        }
        for (const int p : it->second) {
            dx0[static_cast<size_t>(ref.first) * np + p] = 1.0 / divisors[r];
        }
    }
    return dx0;
}

// ---------------------------------------------------------------------------
// Is the steady state a regular root of the system dY_ss/dp is solved on, and
// is the returned state on it? (issue #995)
// ---------------------------------------------------------------------------
//
// -J⁻¹·(∂f/∂p) is the derivative of the steady state only where the steady
// state is an isolated root with a Jacobian of full rank there. Where the roots
// form a continuum, where a run ends depends on the path it took, and the
// derivative of that end point is not in the root equations at all. `S + I ->
// 2 I`, `I -> R` ends at whatever S the epidemic left: every state with I = 0 is
// a steady state, dS*/dg is 66.05 by the final-size relation, and the solve
// returned 26.25.
//
// The matrix at the state a solve RETURNS does not say so. Integration stops
// within `tol` of the steady state, not on it, and there the Jacobian of such a
// system has full rank: for the model above its determinant is b·g·I with
// I = 1.3e-9, and after any scaling of rows and columns it is a matrix of order
// one in every entry. Its conditioning, however it is measured, is that of an
// ordinary system. What marks it is that the determinant is PROPORTIONAL TO
// WHAT IS LEFT OF THE RESIDUAL: it goes to zero as the state goes to the steady
// state. So the question is asked of the limit:
//
//   1. Factor the matrix at the returned state, y.
//   2. Take one Newton step from y towards the root, y_c = y − J⁻¹·f(y). (A
//      concentration the step takes below zero is set to zero only where the
//      rates have no value below it.)
//   3. Factor the matrix at y_c in the same elimination order.
//
// and, of where a run goes from it:
//
//   4. Take a run on for the time the solve was given, from y with every
//      concentration moved by up to a millionth of itself, to y_h.
//
// Where the columns at y_c are not those at y, y is short of the root, and
// steps 2 and 3 are taken again from y_c, and from where that leads, until the
// columns stay: the root is what the columns are wanted at.
//
// What is read from that is each a ratio of two quantities in the same units:
// two determinants, a pivot and its terms, a column and the same column at
// another state. An entry of a column, and a move of a concentration, are taken
// over the species' own concentration (ss_species_scales), so that the units of
// a species, the size of its compartment or the scale of a rate change nothing
// that is asked of it. (A species at a zero has no concentration to be taken
// over: it is taken over where it has been and what stands beside it.)
//
//   determinant    The determinant at y_c over the one at y. At an isolated
//                  root the step is as small as the solve was accurate and the
//                  ratio is 1 to that. Where the Jacobian is singular at the
//                  steady state, the determinant at y is as large as y is far
//                  from it, and the step removes most of that: the ratio is
//                  1e-8, or 0. At a double root, which a species nears as
//                  1/t, a Newton step halves the distance and the ratio is
//                  1/2; at one of order m it is ((m-1)/m)^(m-1), which is
//                  0.70 at 1.2, and the columns of such a root are asked
//                  like any others. A rate law that is discontinuous between the
//                  two states, `if(x > 1, a, b)` settled at x = 1 where the
//                  step crosses it, shows the same way, and so does a state
//                  far from its root: the ratio is then negative, or large.
//   pivot share    The least a pivot of the factorization at y is of the terms
//                  it was computed from (ss_pivot_share). A matrix that is
//                  singular at EVERY state has a zero pivot that is computed
//                  as whatever rounding left, at y and at y_c alike, and where
//                  the rows that cancel do not depend on the state the two
//                  residues are the same number: the ratio above reads 1. Two
//                  products of one irreversible branch are such a matrix, and
//                  the pivot of the second is 4e-18 of its terms.
//   condition      The componentwise condition number of the matrix at y, the
//                  Perron root of |A⁻¹|·|A|: how many times a relative error in
//                  each entry is magnified in a solution. A pool of species
//                  that exchange among themselves and are produced but never
//                  consumed is singular at every state too, with no pivot
//                  that small (BIOMD0000000328: 3.88 for -6.32, at 2e16).
//                  Neither of the two does for the other: the two products
//                  above read 3.7, the null vectors of the two sides having no
//                  entry in common. A scaling of the rows or of the columns
//                  leaves both where they are, as it does not min|U|/max|U|.
//   column shift   The largest move of a column of dY_ss/dp, as a fraction of
//                  its largest entry, when the columns are solved again at y_c.
//                  `tol` bounds the residual, not the distance to the root, and
//                  a model whose concentrations are 1e-6 passes it a long way
//                  off: BIOMD0000000002 is accepted 0.02% from its steady
//                  state, where every column is 5.9% from the derivative. The
//                  re-solve says so, and the state is then stepped on, a
//                  Newton step at a time, until the columns of two states in a
//                  row agree: the state and the columns that are returned are
//                  those of the root (6, in ss_measure_root). What is left for
//                  the caller to refuse is a state whose columns have not
//                  settled when the steps end (kZeroColumn has the two
//                  measures of a column's move, and which is reported).
//   hold           The same at y_h: what the columns of where a run ends are,
//                  and whether the run got there. An integration stops at the
//                  first state whose residual is under `tol`, which says where
//                  the run is and not where it is going: BIOMD0000000407
//                  starts at 3.5e-10 and is returned as it starts, beside a
//                  root that is stable, so that nothing above marks it, and a
//                  run takes one of its species from 2.448 to 3e-4. And a
//                  root, however exactly the state is on it, can be one the
//                  system leaves: Newton finds the fixed point inside the
//                  limit cycle of BIOMD0000000005. The run starts a millionth
//                  beside y because one started on such a root stays on it.
//                  It has the steps of one output point (max_steps), and one
//                  that uses them short of its time was not seen to stay.
//   growth         The largest real part among the eigenvalues of the matrix,
//                  beside the largest eigenvalue in size, up to the size the
//                  certificate of a Newton root is held to (issue #78). The
//                  run shows a state the system leaves within its time. One
//                  it leaves by an oscillation that grows by less than 1e4 in
//                  that time the run does not show, and neither does the
//                  relaxation below, whose implicit steps damp whatever
//                  oscillates. The spectrum does, and the caller refuses
//                  where the growth over max_time is more than a hundredth:
//                  the limit goes with the time, as the question does. A
//                  system above that size is asked for the eigenvalues of the
//                  species it has at a zero, among themselves.
//   relaxation     How much of a column a run of the time the solve was given
//                  (max_time) would leave unestablished. A species whose
//                  turnover is switched off at the steady state has a pivot
//                  that is a number, 7e-105 in MODEL1607210000, and a column
//                  that is the ratio of two such: 12,500 where no run moves the
//                  species at all. Nothing above marks it, the state being a
//                  root to the last bit.
//
// A species the mask left out that an equation of the kept species reads is
// found where the system is built (compute_ss_sensitivity). All of it is
// reported on the result; the caller refuses the columns (the Python layer, in
// Simulator._raise_if_not_an_isolated_root, which holds the limits and the
// corpus measurement behind them).

// A column is asked how far it moved under a Newton step twice
// (ss_measure_root, 4), each time against the larger it is at the two states,
// with each entry over its species' scale.
//
// For whether to step on, against that and what rounding makes of a column:
// an entry is computed to 1e-16 of its terms, which are the fluxes over |p|,
// and no move of a column under kZeroColumn of 1/|p|, 1e4 times that, is one.
// (A parameter that scales every rate has a column of nothing, by
// cancellation: 7e-17 in a network of seven species, moving by 1.4e-16 under
// every step.) A column of 5,000, for a
// parameter of 1e-8, is 5e-5 of 1/|p| and came back 4% off beside a root that
// was nearly double, at a state a step moved by under 1%.
//
// For whether its columns are those of the root, which is what is reported and
// what the caller refuses on, against no less than kSmallColumn of 1/|p|: a
// species moving by 0.1% of its scale when the parameter doubles. A column that
// is nothing at the root is, at any state, what the state's own rounding makes
// of 0/0, and can move by all of itself under every step. Where that is under
// a hundredth of kSmallColumn of 1/|p| it is returned as the nothing it is;
// above that it is not known (BIOMD0000001000 has a cascade that has run out
// and species its turnover has stopped for, and a step that moved the state by
// 1e-14 took a column of theirs from -2.5e-4 to -12,494).
//
// (One measure did for both, twice. Against kSmallColumn alone, the column of
// 5,000 was not asked. Against the largest the column had been at any state,
// the -12,494 was 0.06% of a transient three steps before and was returned.)
static constexpr double kZeroColumn = 1e-12;
static constexpr double kSmallColumn = 1e-3;

// The least a species' scale is of the largest among the species the Jacobian
// couples it to (ss_species_scales). An entry of a column is computed to about
// 1e-16 of the column's largest terms times the condition of the solve, and a
// species nine orders below its neighbours has entries that are that.
static constexpr double kScaleFloor = 1e-9;

// A species may be at a zero where one Newton step takes it to no more than
// this of where it was returned (ss_species_scales).
static constexpr double kZeroShare = 0.5;

// Or where the step takes it under this of what it is computed beside: the
// terms that make it, over its own rate of loss, and a conserved total it
// belongs to or, for a species in none, the largest of the species the
// Jacobian couples it to. A Newton step is computed to 1e-16 of those, and a
// value a thousand times that is what rounding left, whatever sign it has:
// species that have run out sit at 1e-24, of either sign, beside others at
// 1e5, and each step leaves them there.
static constexpr double kRoundingShare = 1e-13;

// How far down the species that may be at a zero are put, of where they were
// returned, to see whether one grows from there (ss_species_scales).
static constexpr double kNextToNothing = 1e-6;

// The most a column may move, of its largest entry, between two states a
// Newton step apart for the columns to be those of the root, and the Newton
// steps that are taken from the returned state until none moves by more
// (ss_measure_root, 6). The first is the limit the caller refuses above
// (Simulator._SS_ROOT_COLUMN_SHIFT_MAX), and the two are one number.
static constexpr double kColumnsSettled = 0.01;
static constexpr int kNewtonSteps = 10;

// What the caller refuses on before it asks how the steps went, whatever they
// found (Simulator._SS_ROOT_DETERMINANT_RATIO_MIN, _PIVOT_SHARE_MIN and
// _CONDITION_MAX: the same numbers). No step after the first is taken for a
// result that is refused already: each is a Jacobian and a factorization, and
// with them a network of 1,281 species whose determinant had said no took
// three times what it takes main.
static constexpr double kDeterminantKept = 0.6;
static constexpr double kPivotShareLeast = 1e-13;
static constexpr double kConditionMost = 1e13;

// How far, of itself, each concentration is moved before the run is taken on
// from the returned state (find_steady_state): a state the system rests at
// takes that back, and one it does not rest at leaves. A species that is not
// there is not moved.
static constexpr double kHoldKick = 1e-6;

// The failures of the error test a step of that run may have
// (SteadyStateMarcher::allow_error_test_failures).
static constexpr int kHoldErrorTestFailures = 60;

// How many times a run taken on from the returned state is started again where
// its integrator gave up (find_steady_state).
static constexpr int kHoldRestarts = 4;

// What is left of a column after the time the solve was given is found in two
// steps (ss_measure_root, 4). Under this much by the one-solve bound, the
// second is not taken: it costs a factorization.
static constexpr double kRelaxationBoundEnough = 1e-3;
// The implicit steps the time is taken in where it is. What they leave of a
// mode of relaxation time τ is (1 + T/(k·τ))^-k against exp(-T/τ): 1.5e-3 for
// 4.5e-5 at T = 10·τ, 0.39 for 0.37 at T = τ. They err towards a refusal.
static constexpr int kRelaxationSteps = 8;

// LU of the n×n column-major `a` with partial pivoting (the first largest entry
// of a column, as SUNDIALS' dense factorization takes it), in place. `row[k]`
// is the row of the original matrix that ended at k. Returns the column of an
// exact zero pivot, or -1.
//
// With `rounding_is_zero`, a pivot within n·eps of the magnitudes it was made
// of (each update adds |l|·|u| to an entry's) is a zero pivot too. Whether a
// singular matrix shows an exact one is rounding. Two equal columns leave
// x - (x/p)*p: exactly 0 where the product and the difference are rounded
// apart, as on x86-64, and the residue of the division where they are fused
// into one multiply-add, as on arm64. The factors and the solve from them are
// the same either way.
static int ss_lu_pivoted(std::vector<double> &a, int n, std::vector<int> &row,
                         bool rounding_is_zero = false) {
    row.resize(static_cast<size_t>(n));
    for (int k = 0; k < n; ++k) {
        row[static_cast<size_t>(k)] = k;
    }
    std::vector<double> mag; // what each entry was made of, where asked for
    if (rounding_is_zero) {
        mag.resize(a.size());
        for (size_t i = 0; i < a.size(); ++i) {
            mag[i] = std::abs(a[i]);
        }
    }
    const double tol = static_cast<double>(n) * std::numeric_limits<double>::epsilon();
    for (int k = 0; k < n; ++k) {
        double *col_k = a.data() + static_cast<size_t>(k) * n;
        int p = k;
        for (int i = k + 1; i < n; ++i) {
            if (std::abs(col_k[i]) > std::abs(col_k[p])) {
                p = i;
            }
        }
        if (p != k) {
            for (int j = 0; j < n; ++j) {
                std::swap(a[static_cast<size_t>(j) * n + k], a[static_cast<size_t>(j) * n + p]);
            }
            for (int j = 0; j < n && !mag.empty(); ++j) {
                std::swap(mag[static_cast<size_t>(j) * n + k], mag[static_cast<size_t>(j) * n + p]);
            }
            std::swap(row[static_cast<size_t>(k)], row[static_cast<size_t>(p)]);
        }
        const double pivot = col_k[k];
        if (pivot == 0.0 || !std::isfinite(pivot)) {
            return k;
        }
        if (!mag.empty() && std::abs(pivot) <= tol * mag[static_cast<size_t>(k) * n + k]) {
            return k;
        }
        for (int i = k + 1; i < n; ++i) {
            col_k[i] /= pivot;
        }
        for (int j = k + 1; j < n; ++j) {
            double *col_j = a.data() + static_cast<size_t>(j) * n;
            if (!mag.empty()) {
                // Added whatever u is: one that is 0 by rounding stands for
                // what it was made of as well.
                double *mag_j = mag.data() + static_cast<size_t>(j) * n;
                for (int i = k + 1; i < n; ++i) {
                    mag_j[i] += std::abs(col_k[i]) * mag_j[k];
                }
            }
            const double u = col_j[k];
            if (u == 0.0) {
                continue;
            }
            for (int i = k + 1; i < n; ++i) {
                col_j[i] -= col_k[i] * u;
            }
        }
    }
    return -1;
}

// LU of `a` in the row order another factorization chose, with no pivoting of
// its own. A pivot that is zero here leaves non-finite entries behind it, which
// the comparison reads as a pivot that moved.
static void ss_lu_in_row_order(std::vector<double> &a, int n, const std::vector<int> &row) {
    std::vector<double> b(a.size());
    for (int j = 0; j < n; ++j) {
        const double *src = a.data() + static_cast<size_t>(j) * n;
        double *dst = b.data() + static_cast<size_t>(j) * n;
        for (int k = 0; k < n; ++k) {
            dst[k] = src[row[static_cast<size_t>(k)]];
        }
    }
    for (int k = 0; k < n; ++k) {
        double *col_k = b.data() + static_cast<size_t>(k) * n;
        const double pivot = col_k[k];
        for (int i = k + 1; i < n; ++i) {
            col_k[i] /= pivot;
        }
        for (int j = k + 1; j < n; ++j) {
            double *col_j = b.data() + static_cast<size_t>(j) * n;
            const double u = col_j[k];
            if (u == 0.0) {
                continue;
            }
            for (int i = k + 1; i < n; ++i) {
                col_j[i] -= col_k[i] * u;
            }
        }
    }
    a.swap(b);
}

// Solve with the factors one of the two routines above left: `b` holds the
// right-hand side on entry and the solution on return.
static void ss_lu_solve(const std::vector<double> &lu, int n, const std::vector<int> &row,
                        std::vector<double> &b) {
    std::vector<double> x(static_cast<size_t>(n));
    for (int k = 0; k < n; ++k) {
        x[static_cast<size_t>(k)] = b[static_cast<size_t>(row[static_cast<size_t>(k)])];
    }
    for (int k = 0; k < n; ++k) {
        const double xk = x[static_cast<size_t>(k)];
        if (xk == 0.0) {
            continue;
        }
        const double *col_k = lu.data() + static_cast<size_t>(k) * n;
        for (int i = k + 1; i < n; ++i) {
            x[static_cast<size_t>(i)] -= col_k[i] * xk;
        }
    }
    for (int k = n - 1; k >= 0; --k) {
        const double *col_k = lu.data() + static_cast<size_t>(k) * n;
        x[static_cast<size_t>(k)] /= col_k[k];
        const double xk = x[static_cast<size_t>(k)];
        if (xk == 0.0) {
            continue;
        }
        for (int i = 0; i < k; ++i) {
            x[static_cast<size_t>(i)] -= col_k[i] * xk;
        }
    }
    b.swap(x);
}

// The nonzeros of an n×n column-major matrix, a column at a time.
struct SsNonzeros {
    std::vector<size_t> start;
    std::vector<int> row;
    std::vector<double> value;

    SsNonzeros(const std::vector<double> &a, int n) : start(1, 0) {
        for (int j = 0; j < n; ++j) {
            const double *col = a.data() + static_cast<size_t>(j) * n;
            for (int i = 0; i < n; ++i) {
                if (col[i] != 0.0) {
                    row.push_back(i);
                    value.push_back(col[i]);
                }
            }
            start.push_back(row.size());
        }
    }
};

// The factors ss_lu_pivoted or ss_lu_in_row_order left, for solving many
// right-hand sides: ss_lu_solve's elimination, over the nonzeros alone where
// they are few enough for that to be the faster (a fifth of the entries, in a
// model of 1,396 species). The solution is the same one. Holds references: the
// factors and the row order have to outlive it.
class SsFactors {
  public:
    SsFactors(const std::vector<double> &lu, int n, const std::vector<int> &row)
        : lu_(lu), n_(n), row_(row) {
        const auto zeros = static_cast<size_t>(std::count(lu.begin(), lu.end(), 0.0));
        sparse_ = (lu.size() - zeros) * kSparseShare <= lu.size();
        if (sparse_) {
            entries_ = SsNonzeros(lu, n);
        }
    }

    void solve(std::vector<double> &b) const {
        if (!sparse_) {
            ss_lu_solve(lu_, n_, row_, b);
            return;
        }
        std::vector<double> x(static_cast<size_t>(n_));
        for (int k = 0; k < n_; ++k) {
            x[static_cast<size_t>(k)] = b[static_cast<size_t>(row_[static_cast<size_t>(k)])];
        }
        for (int k = 0; k < n_; ++k) {
            const double xk = x[static_cast<size_t>(k)];
            if (xk == 0.0) {
                continue;
            }
            const size_t first = entries_.start[static_cast<size_t>(k)];
            for (size_t q = entries_.start[static_cast<size_t>(k) + 1];
                 q-- > first && entries_.row[q] > k;) {
                x[static_cast<size_t>(entries_.row[q])] -= entries_.value[q] * xk;
            }
        }
        for (int k = n_ - 1; k >= 0; --k) {
            x[static_cast<size_t>(k)] /= lu_[static_cast<size_t>(k) * n_ + k];
            const double xk = x[static_cast<size_t>(k)];
            if (xk == 0.0) {
                continue;
            }
            const size_t end = entries_.start[static_cast<size_t>(k) + 1];
            for (size_t q = entries_.start[static_cast<size_t>(k)]; q < end && entries_.row[q] < k;
                 ++q) {
                x[static_cast<size_t>(entries_.row[q])] -= entries_.value[q] * xk;
            }
        }
        b.swap(x);
    }

  private:
    // An entry reached through its index costs about this many of a dense run.
    static constexpr size_t kSparseShare = 4;
    const std::vector<double> &lu_;
    int n_;
    const std::vector<int> &row_;
    bool sparse_ = false;
    SsNonzeros entries_{{}, 0};
};

// r = b - a·x.
static void ss_residual(const SsNonzeros &a, int n, const std::vector<double> &b,
                        const std::vector<double> &x, std::vector<double> &r) {
    r = b;
    for (int j = 0; j < n; ++j) {
        const double xj = x[static_cast<size_t>(j)];
        if (xj == 0.0) {
            continue;
        }
        const size_t end = a.start[static_cast<size_t>(j) + 1];
        for (size_t k = a.start[static_cast<size_t>(j)]; k < end; ++k) {
            r[static_cast<size_t>(a.row[k])] -= a.value[k] * xj;
        }
    }
}

// Iterative refinement (issue #2434): x += a⁻¹·(b - a·x), by the factors `lu` of
// `a`, until a pass moves x by no more than kRefinedShare of its largest entry,
// each entry over its `scale`: one pass, for an x that had no more error.
//
// An elimination leaves an error in every entry that is rounding of the largest
// ones, whatever the entry itself is: a species at 8e-15 beside others at 1e3
// had an entry of -2.4e-15 for -3.2e-18. One pass leaves an error that is
// rounding of the terms of the entry's own equation, and what it moves x by is
// the error x had. From x = 0 a pass is the plain solve.
//
// The first pass is taken whatever it gives, a value that is no number
// included, for the caller to read. A later one that moves x by over twice what
// the one before did is not: the factors then correct nothing. (One that moves
// it as far is: a pass whose own rounding is most of its move is undone by the
// next.)
static constexpr double kRefinedShare = 1e-3;
static constexpr int kRefinePasses = 4;
static void ss_lu_refine(const SsNonzeros &a, const SsFactors &lu, int n,
                         const std::vector<double> &b, const std::vector<double> &scale,
                         std::vector<double> &x) {
    std::vector<double> d;
    double before = std::numeric_limits<double>::infinity();
    for (int pass = 0; pass < kRefinePasses; ++pass) {
        ss_residual(a, n, b, x, d);
        lu.solve(d);
        double moved = 0.0, top = 0.0;
        for (int i = 0; i < n; ++i) {
            const size_t k = static_cast<size_t>(i);
            const double by = std::abs(d[k]) / scale[k];
            moved = std::isfinite(by) ? std::max(moved, by) : by;
            if (!std::isfinite(moved)) {
                break;
            }
            top = std::max(top, std::abs(x[k] + d[k]) / scale[k]);
        }
        if (pass > 0 && !(moved < 2.0 * before)) {
            return;
        }
        for (int i = 0; i < n; ++i) {
            x[static_cast<size_t>(i)] += d[static_cast<size_t>(i)];
        }
        if (!(moved > kRefinedShare * top)) {
            return;
        }
        before = moved;
    }
}

// How far x is from a·x = b, by the equation it meets worst: what is left of
// each, over what its terms are for entries the size of their `scale`
// (`terms`, ss_row_terms). Rounding leaves 1e-16 of it, whatever the matrix.
//
// A pass of refinement cannot see an error that it makes again: beside entries
// of order 1 its own rounding is 1e-32, the same at every pass, and a species at
// 8e-35 of a pool of 12 had an entry of -2.1e-35 for 6.6e-36 that no pass moved.
static double ss_unmet(const SsNonzeros &a, int n, const std::vector<double> &b,
                       const std::vector<double> &x, const std::vector<double> &terms,
                       std::vector<double> &left) {
    ss_residual(a, n, b, x, left);
    double worst = 0.0;
    for (int i = 0; i < n; ++i) {
        const double r = std::abs(left[static_cast<size_t>(i)]);
        if (r != 0.0) {
            const double share = r / terms[static_cast<size_t>(i)];
            worst = std::isfinite(share) ? std::max(worst, share)
                                         : std::numeric_limits<double>::infinity();
        }
    }
    return worst;
}

static std::vector<double> ss_row_terms(const SsNonzeros &a, int n,
                                        const std::vector<double> &scale) {
    std::vector<double> terms(static_cast<size_t>(n), 0.0);
    for (int j = 0; j < n; ++j) {
        const size_t end = a.start[static_cast<size_t>(j) + 1];
        for (size_t k = a.start[static_cast<size_t>(j)]; k < end; ++k) {
            terms[static_cast<size_t>(a.row[k])] +=
                std::abs(a.value[k]) * scale[static_cast<size_t>(j)];
        }
    }
    return terms;
}

// Below this fraction of the probe step, a species' secant to 0 is not taken.
static constexpr double kSecantResolvable = 1e-4;

// The differenced Jacobian `J` (forward quotients, f(y) = `f0`) with the
// columns `cols` taken backwards instead, at the same step, or to 0 where the
// step would take the species below it (issue #1001). A column whose backward
// probe leaves the right-hand side non-finite keeps its forward quotient.
//
// Where the step to 0 is below kSecantResolvable of the probe it moves the rows
// by less than their rounding (a species at 1.7e-44 in BIOMD0000000358 lost
// its column, and a root was refused), and a species at 0 has no other side.
// There the column is taken forwards again at half the step. Across a jump
// within the step the quotient is the jump over the step, and grows as the
// step shrinks; a smooth law's holds or, where its slope is 0, shrinks with it
// (a dimerization near 0). A quotient that grows by half, by more than the
// row's rounding (kFdNoise·eps of its terms, |f| and each |J·y|), sets
// `*straddles`: `if(X<1e-12, 1e-6, 1e3)` with X at 9e-15 and a species of 1
// beside it was accepted on the forward column alone.
static std::vector<double> ss_backward_columns(SteadyStateRhs &rhs, const double *y,
                                               const std::vector<double> &f0,
                                               const std::vector<double> &J, int ns,
                                               const ResidualSubspace &sub,
                                               const std::vector<int> &cols, bool *straddles) {
    const auto un = static_cast<size_t>(ns);
    std::vector<double> back = J;
    *straddles = false;
    const double y_scale = state_probe_scale(y, ns, sub.excluded);
    std::vector<double> terms(un, 0.0);
    for (size_t i = 0; i < un; ++i) {
        double t = std::abs(f0[i]);
        for (size_t j = 0; j < un; ++j)
            t += std::abs(J[j * un + i] * y[j]);
        terms[i] = t;
    }
    std::vector<double> y_pert(y, y + ns), f1(un), col(un);
    for (int j : cols) {
        const auto uj = static_cast<size_t>(j);
        double step = fd_probe(y[j], -state_fd_step(y[j], y_scale), &y_pert[uj]);
        bool halved = false;
        if (y[j] >= 0.0 && y_pert[uj] < 0.0) {
            if (y[j] >= kSecantResolvable * std::abs(step)) {
                y_pert[uj] = 0.0;
                step = -y[j];
            } else {
                step = fd_probe(y[j], 0.5 * std::abs(step), &y_pert[uj]);
                halved = true;
            }
        }
        rhs.eval(0.0, y_pert.data(), f1.data());
        y_pert[uj] = y[j];
        bool finite = true;
        for (size_t i = 0; i < un; ++i) {
            col[i] = (f1[i] - f0[i]) / step;
            finite = finite && std::isfinite(col[i]);
        }
        if (!finite)
            continue;
        if (halved) {
            for (size_t i = 0; i < un; ++i) {
                const double forward = J[uj * un + i];
                if (std::abs(col[i]) > 1.5 * std::abs(forward) &&
                    std::abs(col[i] - forward) * std::abs(step) >
                        kFdNoise * std::numeric_limits<double>::epsilon() * terms[i]) {
                    *straddles = true;
                    return back;
                }
            }
        }
        std::copy(col.begin(), col.end(), back.begin() + static_cast<std::ptrdiff_t>(uj * un));
    }
    return back;
}

// The Newton step from `y` to the root, in each species' own tolerance (issue
// #1001): max_i |δ_i| / (rtol·|y_i| + atol_i) over the species the test
// covers, δ = −J⁻¹f on ss_distance_system (each law's dependent species
// following from the unknowns), atol_i the march's own (ss_scaled_tolerance).
// At most 1, the state is within its tolerance of the root it linearizes to,
// whatever the model's units: f and J scale together, and δ does not. 0 where
// f is 0 on the unknowns, which is a root whatever J is there (a catalyst at 0
// leaves J singular at every state it holds still). +inf where J is singular
// at a state that is not one. NaN where the step is not taken (more unknowns
// than kNewtonDistanceMost). The model's state is left as it was. `over`
// names the species the step is measured over in place of the covered ones
// (issue #1526: the masked inputs).
//
// A differenced Jacobian is taken both ways, and the larger of the two steps is
// the distance. One-sided across a rate law that switches, `if(X<1, 0.1,
// 100)`, the quotient is the jump over the step, and the step through it is
// about the probe step: jacobian="fd" accepted that model, which has no steady
// state, where the march stopped on its switch. A root within a step of a
// switch (GH #176's model, whose state approaches its threshold) is within
// tolerance by both.
//
// The distance is first order, and what it does not see is a slope so steep
// that a rate with a floor reads as within tolerance of 0: X' = 0.001 +
// 1e8·|X - 1| has no root, and a step of 5e-12 at its kink. Checking the step
// on the right-hand side (each rate to fall by half, or to its rounding)
// refused it, and 63 corpus roots with it, whose rates are rounding the
// estimate does not see.
static double ss_newton_distance(NetworkModel &model, SteadyStateRhs &rhs,
                                 const SteadyStateOptions &opts, const ResidualSubspace &sub,
                                 const double *y, const std::vector<int> *over) {
    const int ns = model.n_species();
    const auto un = static_cast<size_t>(ns);
    const SsDistanceSystem system = ss_distance_system(model, sub);
    const ConservationLaws &cl = system.laws;
    const std::vector<int> &idx = system.unknowns;
    const int n = static_cast<int>(idx.size());
    const double inf = std::numeric_limits<double>::infinity();
    // Nor is a step had on a slide (issue #2058): the flow along it has no
    // branch's Jacobian.
    if (n > kNewtonDistanceMost || rhs.sliding())
        return std::numeric_limits<double>::quiet_NaN();
    if (n == 0)
        return 0.0;

    struct RestoreState {
        NetworkModel &model;
        std::vector<double> saved;
        ~RestoreState() { model.set_state_from(saved.data()); }
    } restore{model, std::vector<double>(un)};
    model.get_state_into(restore.saved.data());
    model.set_state_from(y);
    std::vector<double> f(un, 0.0);
    rhs.eval(0.0, y, f.data());
    bool at_root = true;
    for (int i : idx) {
        at_root = at_root && f[static_cast<size_t>(i)] == 0.0;
    }
    if (at_root) {
        return 0.0;
    }

    const bool want_analytical = ss_want_analytical_jacobian(opts.jacobian);
    // J at `at`, the model moved there for it; true where it was differenced.
    // A measure that decides where the solve stops: on differences where there
    // is no closed form, as it was tuned (not the dual numbers of issue #1330).
    const auto jacobian_at = [&](const double *at, std::vector<double> &Jm) {
        Jm.assign(un * un, 0.0);
        model.set_state_from(at);
        return std::strcmp(ss_fill_state_jacobian(rhs, at, ns, sub, want_analytical, Jm.data(),
                                                  nullptr, /*exact=*/false),
                           "finite-difference") == 0;
    };
    // The Newton step for rates `fm` through `Jm`, every species' share of it:
    // the unknowns' own, a law's dependent the change that keeps its total (in
    // reconstruct_full's order), and 0 for a species held. Empty where the
    // reduced matrix is singular, which leaves the state uncertified unless
    // its rates are 0 (at_root, above). Singular by its rounding as well as
    // exactly: a root that is not isolated, IIa_alpha2M and IIa_ATIII fed by
    // IIa alone at IIa = 0 in BIOMD0000000358, was refused on x86-64 and
    // certified on arm64, where the zero pivot came out as -7.9e-43.
    const auto newton_step = [&](const std::vector<double> &Jm, const std::vector<double> &fm) {
        std::vector<double> M;
        ss_reduce_jacobian(Jm.data(), ns, cl, idx, M);
        std::vector<int> row;
        if (ss_lu_pivoted(M, n, row, /*rounding_is_zero=*/true) >= 0)
            return std::vector<double>();
        std::vector<double> b(static_cast<size_t>(n));
        for (int j = 0; j < n; ++j)
            b[static_cast<size_t>(j)] = -fm[static_cast<size_t>(idx[static_cast<size_t>(j)])];
        ss_lu_solve(M, n, row, b);
        std::vector<double> delta(un, 0.0);
        for (int j = 0; j < n; ++j)
            delta[static_cast<size_t>(idx[static_cast<size_t>(j)])] = b[static_cast<size_t>(j)];
        for (int k = 0; k < cl.n_laws; ++k) {
            const int dep = cl.dependent[k];
            const double coeff_dep = cl.coefficients[k][dep];
            if (std::abs(coeff_dep) < 1e-15)
                continue;
            double acc = 0.0;
            for (int i = 0; i < ns; ++i) {
                if (i != dep)
                    acc += cl.coefficients[k][i] * delta[static_cast<size_t>(i)];
            }
            delta[static_cast<size_t>(dep)] = -acc / coeff_dep;
        }
        return delta;
    };
    // The step's size in each measured species' tolerance: the covered
    // ones, or those of `over`.
    const std::vector<int> &measured = over != nullptr ? *over : sub.included;
    const auto size_of = [&](const std::vector<double> &delta) {
        const double largest = ss_largest_species(model, opts, y, delta.data());
        double distance = 0.0;
        for (int i : measured) {
            if (model.species()[i].fixed)
                continue;
            const double d = delta[static_cast<size_t>(i)];
            if (!std::isfinite(d))
                return inf;
            if (d == 0.0)
                continue;
            distance =
                std::max(distance, std::abs(d) / ss_scaled_tolerance(opts, i, y[i], largest));
        }
        return distance;
    };
    std::vector<double> J;
    const bool differenced = jacobian_at(y, J);
    const std::vector<double> delta = newton_step(J, f);
    if (delta.empty())
        return inf;
    double distance = size_of(delta);
    if (!(distance <= 1.0))
        return distance;
    if (differenced) {
        // The columns the reduced matrix reads: the unknowns' and the laws'.
        std::vector<int> cols = idx;
        for (int dep : cl.dependent) {
            if (!model.species()[dep].fixed)
                cols.push_back(dep);
        }
        bool straddles = false;
        const std::vector<double> back_J =
            ss_backward_columns(rhs, y, f, J, ns, sub, cols, &straddles);
        if (straddles)
            return inf;
        const std::vector<double> back = newton_step(back_J, f);
        distance = back.empty() ? inf : std::max(distance, size_of(back));
        if (!(distance <= 1.0))
            return distance;
    }
    return distance;
}

// ss_reduce_jacobian for magnitudes: |J| restricted to `idx`, every product of
// the reconstruction added with its sign dropped. What the reduced matrix's
// entries were made of: a law's column and a species' own can cancel in the
// reduction as two rows can in the elimination, and an entry that is what such
// a cancellation left is as uncertain as the terms were large.
static void ss_reduce_jacobian_mass(const double *J, int ns, const ConservationLaws &cl,
                                    const std::vector<int> &idx, std::vector<double> &mass) {
    const int n_ind = static_cast<int>(idx.size());
    std::vector<double> D(static_cast<size_t>(cl.n_laws) * n_ind, 0.0);
    for (int k = 0; k < cl.n_laws; ++k) {
        const int dep = cl.dependent[k];
        const double coeff_dep = std::abs(cl.coefficients[k][dep]);
        if (coeff_dep < 1e-15)
            continue;
        double *Dk = D.data() + static_cast<size_t>(k) * n_ind;
        for (int j = 0; j < n_ind; ++j) {
            double acc = std::abs(cl.coefficients[k][idx[j]]);
            for (int kp = 0; kp < k; ++kp) {
                const int dep_p = cl.dependent[kp];
                if (dep_p == dep)
                    continue;
                acc += std::abs(cl.coefficients[k][dep_p]) * D[static_cast<size_t>(kp) * n_ind + j];
            }
            Dk[j] = acc / coeff_dep;
        }
    }
    mass.assign(static_cast<size_t>(n_ind) * n_ind, 0.0);
    for (int j = 0; j < n_ind; ++j) {
        double *col = mass.data() + static_cast<size_t>(j) * n_ind;
        const double *Jcol_ind = J + static_cast<size_t>(idx[j]) * ns;
        for (int i = 0; i < n_ind; ++i) {
            col[i] = std::abs(Jcol_ind[idx[i]]);
        }
        for (int k = 0; k < cl.n_laws; ++k) {
            const double d = D[static_cast<size_t>(k) * n_ind + j];
            if (d == 0.0)
                continue;
            const double *Jcol_dep = J + static_cast<size_t>(cl.dependent[k]) * ns;
            for (int i = 0; i < n_ind; ++i) {
                col[i] += std::abs(Jcol_dep[idx[i]]) * d;
            }
        }
    }
}

// The componentwise condition number of a matrix ss_lu_pivoted factored: the
// Perron root of |A⁻¹|·|A| (Bauer's and Skeel's), which is how many times a
// relative error in each entry of the matrix is magnified in a solution, at
// worst. `magnitude` is |A|, or a bound on it (ss_reduce_jacobian_mass). A
// scaling of the rows leaves
// |A⁻¹|·|A| as it is and a scaling of the columns is a similarity of it, so the
// root is the same in any units. It is 1 for a diagonal matrix whatever its
// entries, about 1/eps for a matrix that is singular but for rounding, and
// infinite where the inverse is not a number.
//
// The root is bounded from above by max_i (M·v)_i / v_i for any positive v
// (Collatz and Wielandt), and the bound closes on it as v is iterated; what is
// returned is the smallest bound seen, so that it errs towards a refusal.
// `at` is the unknown with the largest share of the iterated vector.
static double ss_componentwise_condition(const std::vector<double> &lu, int n,
                                         const std::vector<int> &row,
                                         const std::vector<double> &magnitude, int &at) {
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> inverse(static_cast<size_t>(n) * n);
    std::vector<double> e(static_cast<size_t>(n));
    at = 0;
    for (int j = 0; j < n; ++j) {
        std::fill(e.begin(), e.end(), 0.0);
        e[static_cast<size_t>(j)] = 1.0;
        ss_lu_solve(lu, n, row, e);
        double *col = inverse.data() + static_cast<size_t>(j) * n;
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(e[static_cast<size_t>(i)])) {
                at = i;
                return inf;
            }
            col[i] = std::abs(e[static_cast<size_t>(i)]);
        }
    }
    std::vector<double> v(static_cast<size_t>(n), 1.0), w(static_cast<size_t>(n)),
        u(static_cast<size_t>(n));
    double bound = inf;
    for (int sweep = 0; sweep < 60; ++sweep) {
        std::fill(w.begin(), w.end(), 0.0);
        for (int j = 0; j < n; ++j) {
            const double vj = v[static_cast<size_t>(j)];
            const double *col = magnitude.data() + static_cast<size_t>(j) * n;
            for (int i = 0; i < n; ++i) {
                w[static_cast<size_t>(i)] += col[i] * vj;
            }
        }
        std::fill(u.begin(), u.end(), 0.0);
        for (int j = 0; j < n; ++j) {
            const double wj = w[static_cast<size_t>(j)];
            if (wj == 0.0) {
                continue;
            }
            const double *col = inverse.data() + static_cast<size_t>(j) * n;
            for (int i = 0; i < n; ++i) {
                u[static_cast<size_t>(i)] += col[i] * wj;
            }
        }
        double top = 0.0, grew = 0.0;
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(u[static_cast<size_t>(i)])) {
                at = i;
                return inf;
            }
            grew = std::max(grew, u[static_cast<size_t>(i)] / v[static_cast<size_t>(i)]);
            if (u[static_cast<size_t>(i)] > top) {
                top = u[static_cast<size_t>(i)];
                at = i;
            }
        }
        const bool settled = grew >= 0.99 * bound;
        bound = std::min(bound, grew);
        if (settled || !(top > 0.0)) {
            break;
        }
        // Kept positive, so that the next ratio is a bound too.
        for (int i = 0; i < n; ++i) {
            v[static_cast<size_t>(i)] = std::max(u[static_cast<size_t>(i)] / top, 1e-30);
        }
    }
    return bound;
}

// The system a masked solve has to answer for (issue #995).
//
// A masked-out species is held where the integration left it. A law that has
// one was kept all the same, with its total: the law's dependent was solved
// from the others with the masked species a constant. That is an equation of
// the model only while the masked species does not move. `S + I -> 2 I`,
// `I -> R` with the sink R masked out left one unknown, I, with S following
// from S + I = T − R: a 1×1 system with a pivot of order one, which returned
// dS*/dg = 0 at a conditioning ratio of exactly 1. The equations of the species
// the mask KEPT say otherwise: f_S = 0 and f_I = 0 in S and I, with R in
// neither, are the singular pair of the unmasked model.
//
// So the columns are solved on those equations, with the laws that hold among
// the kept species alone. A masked species is taken out of the laws that have
// it, by one of them: that law is subtracted from the others in the proportion
// that cancels the species there, and is then dropped, and the species it was
// solved for becomes an unknown with its own equation. `A + P` and `B + P` with
// P masked out leave `B − A`, which the kept species do keep. (A masked species
// a law is solved FOR is in no other law, and the law gives it.) `laws` and
// `unknowns` come back as that system: the model's laws and `solve_idx`, in
// their order, where no law holds a masked species.
static void ss_kept_species_system(const NetworkModel &model, const ConservationLaws &cl,
                                   const ResidualSubspace &sub, const std::vector<int> &solve_idx,
                                   ConservationLaws &laws, std::vector<int> &unknowns) {
    laws = cl;
    unknowns = solve_idx;
    if (cl.empty() || !sub.masked) {
        return;
    }
    // Which species a law holds is asked of the coefficients over the volumes
    // they carry (issue #758): row reduction leaves 1e-17 on species a law
    // does not hold.
    std::vector<std::vector<int>> members = model.conservation_law_members();
    const auto holds = [&](int k, int i) {
        return std::find(members[static_cast<size_t>(k)].begin(),
                         members[static_cast<size_t>(k)].end(),
                         i) != members[static_cast<size_t>(k)].end();
    };
    std::vector<char> dropped(static_cast<size_t>(cl.n_laws), 0);
    for (const int e : sub.excluded) {
        int by = -1;
        for (int k = 0; k < cl.n_laws; ++k) {
            if (!dropped[static_cast<size_t>(k)] && laws.dependent[k] != e && holds(k, e)) {
                by = k;
                break;
            }
        }
        if (by < 0) {
            continue;
        }
        const std::vector<double> pivot_law = laws.coefficients[by];
        const double at_e = pivot_law[static_cast<size_t>(e)];
        for (int k = 0; k < cl.n_laws; ++k) {
            if (k == by || dropped[static_cast<size_t>(k)] || laws.dependent[k] == e ||
                !holds(k, e)) {
                continue;
            }
            const double m = laws.coefficients[k][static_cast<size_t>(e)] / at_e;
            for (int i = 0; i < cl.n_species; ++i) {
                laws.coefficients[k][static_cast<size_t>(i)] -=
                    m * pivot_law[static_cast<size_t>(i)];
            }
            laws.coefficients[k][static_cast<size_t>(e)] = 0.0;
            auto &mine = members[static_cast<size_t>(k)];
            mine.erase(std::remove(mine.begin(), mine.end(), e), mine.end());
            for (const int i : members[static_cast<size_t>(by)]) {
                if (i != e && std::find(mine.begin(), mine.end(), i) == mine.end()) {
                    mine.push_back(i);
                }
            }
        }
        dropped[static_cast<size_t>(by)] = 1;
        const int freed = laws.dependent[by];
        if (sub.includes(freed) && !model.species()[static_cast<size_t>(freed)].fixed) {
            unknowns.push_back(freed);
        }
    }
    ConservationLaws kept;
    kept.n_species = cl.n_species;
    kept.species_weight = cl.species_weight;
    for (int k = 0; k < cl.n_laws; ++k) {
        if (dropped[static_cast<size_t>(k)]) {
            continue;
        }
        kept.coefficients.push_back(laws.coefficients[k]);
        kept.dependent.push_back(laws.dependent[k]);
        kept.constants.push_back(laws.constants[k]);
        ++kept.n_laws;
    }
    kept.independent = unknowns;
    laws = kept;
}

// The laws of the column system, moved off a dependent that carries next to
// nothing of its total at the steady state `y` (issue #2434), and `unknowns`
// with them.
//
// A dependent's column is what the law leaves it: minus the sum of the other
// members'. For a species at 1e-20 of a pool of 10 that is what two entries of
// order 1 cancel to, their rounding of 1e-16, and no refinement of the unknowns
// gives it: S1 <-> S2, S2 -> P by an enzyme at 1e-20, P -> S1, with P read first
// and so the law's dependent, had a dP/da up to 1e7 times what it is. Solved for
// a member that carries the total, P is an unknown, with its own equation.
//
// What is left of a dependent at the share kept is 1e-16/kDependentShare of it.
static constexpr double kDependentShare = 1e-6;
static void ss_move_off_trace_dependents(ConservationLaws &laws, std::vector<int> &unknowns,
                                         const NetworkModel &model, const ResidualSubspace &sub,
                                         const double *y) {
    const std::vector<int> were = laws.dependent;
    if (!pivot_on_largest_members(laws, model, sub, y, kDependentShare)) {
        return;
    }
    const auto is_dependent = [&](int i) {
        return std::find(laws.dependent.begin(), laws.dependent.end(), i) != laws.dependent.end();
    };
    unknowns.erase(std::remove_if(unknowns.begin(), unknowns.end(), is_dependent), unknowns.end());
    for (const int i : were) {
        if (!is_dependent(i)) {
            unknowns.push_back(i);
        }
    }
}

// What a displacement of the unknowns is on every species: each law's dependent
// follows from its law, in reconstruct_full's order, and nothing else moves.
static void ss_follow_laws(const ConservationLaws &laws, int ns, std::vector<double> &moved) {
    for (int k = 0; k < laws.n_laws; ++k) {
        const int dep = laws.dependent[k];
        const double cd = laws.coefficients[k][dep];
        if (std::abs(cd) < 1e-15) {
            continue;
        }
        double s = 0.0;
        for (int i = 0; i < ns; ++i) {
            if (i != dep) {
                s += laws.coefficients[k][i] * moved[static_cast<size_t>(i)];
            }
        }
        moved[static_cast<size_t>(dep)] = -s / cd;
    }
}

// The smallest share a pivot of ss_lu_pivoted's factorization is of the terms
// it was computed from (issue #995). `mass` bounds the magnitude of each entry's
// terms as the matrix was built (ss_reduce_jacobian_mass), and the elimination
// is repeated on it with every product added: a pivot nothing cancelled into is
// all of its mass, 1, and one that is what a cancellation left is rounding's
// share of it, 1e-16. The two are in the same units, a row's and a column's
// both, so the share is the same in any. `at` is the unknown of the pivot.
//
// It is what tells a matrix that is singular whatever the state where the
// condition number does not: two sinks of one conserved total have the same
// column, the pivot of the second is 8e-20, and the Perron root of |A⁻¹|·|A|
// is 3.7, the null vectors of the two sides having no entry in common.
static double ss_pivot_share(const std::vector<double> &lu, int n, const std::vector<int> &row,
                             const std::vector<double> &mass, int &at) {
    std::vector<double> m(mass.size());
    for (int j = 0; j < n; ++j) {
        const double *src = mass.data() + static_cast<size_t>(j) * n;
        double *dst = m.data() + static_cast<size_t>(j) * n;
        for (int k = 0; k < n; ++k) {
            dst[k] = src[row[static_cast<size_t>(k)]];
        }
    }
    for (int k = 0; k < n; ++k) {
        const double *lower = lu.data() + static_cast<size_t>(k) * n;
        for (int j = k + 1; j < n; ++j) {
            double *col_j = m.data() + static_cast<size_t>(j) * n;
            const double u = col_j[k];
            if (u == 0.0) {
                continue;
            }
            for (int i = k + 1; i < n; ++i) {
                col_j[i] += std::abs(lower[i]) * u;
            }
        }
    }
    double least = std::numeric_limits<double>::infinity();
    at = 0;
    for (int j = 0; j < n; ++j) {
        const double pivot = std::abs(lu[static_cast<size_t>(j) * n + j]);
        const double of = m[static_cast<size_t>(j) * n + j];
        const double share = of > 0.0 ? pivot / of : (pivot > 0.0 ? 1.0 : 0.0);
        if (!(share >= least)) {
            least = std::isfinite(share) ? share : 0.0;
            at = j;
        }
    }
    return least;
}

// What an entry for each species is small against (issue #995).
//
// An entry of dY_ss/dp, and a move of a concentration, are judged against the
// species' own scale: the larger of its concentration at the returned state and
// at the corrected one. Its units are the species' own, so that nothing another
// species holds, and no rescaling of one, changes what is asked of it.
//
// A species at a zero has no such scale: X in `X -> 0` is returned at 2e-9 and
// corrected to nothing, and its column, -X/k, is what the tolerance left of a
// zero. A species is at a zero where the steady state has none of it and
// nothing there makes any. It may be one where a Newton step halves it
// (kZeroShare) or takes it under what rounding leaves of a zero, 1e-13
// (kRoundingShare) of what makes it, Σ|J_ij|·y_j over |J_ii|, and of a
// conserved total it belongs to or, in no total, of the largest species the
// Jacobian couples it to. Among those, it is one where its rate is zero
// at the corrected state with all of them set to zero: nothing that is left
// makes it. A species with a rate there is made by something that stays, and
// has a steady value, however small; it is taken out, and the rest are asked
// again, until none is. Nor is it one that grows from next to nothing: zero is
// a steady state of anything that makes itself, and not where it rests.
// Whether a species is at a zero is then a matter of what
// makes it and not of how small it is: `0 -> S -> 0` from 1, stopped at 1e-7
// on its way to 1e-11, has a rate of k0 at S = 0, and keeps its own scale.
//
// A species at a zero is taken over where it has been, the larger of its start
// and its two values, and over the largest such among the species the Jacobian
// couples it to, which is no more than a conserved total it belongs to allows
// (the total over its coefficient, where every coefficient of the law is
// positive) and no less than kScaleFloor of those neighbours. Nor is it taken
// over less than what rounding leaves (kRoundingShare) of the model's largest
// species, so that rounding is no size of its own: P made at (X - ks/kd)² has a
// slope of 0 in X at rest, which couples it to nothing, and a run from P = 0
// leaves it at 1e-27.
//
// Earlier versions took more than that. The largest concentration in the
// model let an inert species at 1 hide a state 37% short of its steady state
// in two species at 1e-6; the largest among a species' neighbours, and its own
// starting value, let `0 -> S -> 0` started at 1 come back 12% from a steady
// state of 1e-6; the solve's absolute tolerance as the size of a zero did the
// same for a steady value under it (1e-9 beside 1, at the default 1e-8); and
// what one Newton step does, alone, took the species stopped at 1e-7 for one
// running out.
//
// `ended_a_run`: `y_c` is where a run from beside `y_ss` ended, and not a
// Newton step from it or a state a run was started beside.
static std::vector<double> ss_species_scales(SteadyStateRhs &rhs, const NetworkModel &model,
                                             const double *J, int ns,
                                             const std::vector<double> &start, const double *y_ss,
                                             const double *y_c, bool ended_a_run = false,
                                             std::vector<char> *zeros = nullptr) {
    std::vector<double> own(static_cast<size_t>(ns)), was(static_cast<size_t>(ns));
    std::vector<double> scale(static_cast<size_t>(ns));
    std::vector<char> at_zero(static_cast<size_t>(ns), 0), falling(static_cast<size_t>(ns), 0);
    double all = 0.0;
    for (int i = 0; i < ns; ++i) {
        const size_t k = static_cast<size_t>(i);
        own[k] = std::max(std::abs(y_ss[i]), std::abs(y_c[i]));
        was[k] = std::max(own[k], k < start.size() ? std::abs(start[k]) : 0.0);
        all = std::max(all, was[k]);
    }
    std::vector<int> parent(static_cast<size_t>(ns));
    for (int i = 0; i < ns; ++i) {
        parent[static_cast<size_t>(i)] = i;
    }
    const auto find = [&](int i) {
        while (parent[static_cast<size_t>(i)] != i) {
            parent[static_cast<size_t>(i)] =
                parent[static_cast<size_t>(parent[static_cast<size_t>(i)])];
            i = parent[static_cast<size_t>(i)];
        }
        return i;
    };
    for (int j = 0; j < ns; ++j) {
        const double *col = J + static_cast<size_t>(j) * ns;
        for (int i = 0; i < ns; ++i) {
            if (i != j && col[i] != 0.0) {
                const int a = find(i), b = find(j);
                if (a != b) {
                    parent[static_cast<size_t>(a)] = b;
                }
            }
        }
    }
    std::vector<double> group(static_cast<size_t>(ns), 0.0);
    for (int i = 0; i < ns; ++i) {
        const int r = find(i);
        group[static_cast<size_t>(r)] =
            std::max(group[static_cast<size_t>(r)], was[static_cast<size_t>(i)]);
    }
    // The most a conserved total allows each of its species.
    std::vector<double> allowed(static_cast<size_t>(ns), std::numeric_limits<double>::infinity());
    const ConservationLaws &laws = model.conservation_laws();
    if (!laws.empty()) {
        const std::vector<std::vector<int>> members = model.conservation_law_members();
        for (int k = 0; k < laws.n_laws; ++k) {
            const std::vector<int> &held = members[static_cast<size_t>(k)];
            double total = 0.0;
            bool pool = !held.empty();
            for (const int i : held) {
                const double c = laws.coefficients[k][static_cast<size_t>(i)];
                if (!(c > 0.0)) {
                    pool = false;
                    break;
                }
                total += c * y_ss[i];
            }
            if (!pool || !(total > 0.0)) {
                continue;
            }
            for (const int i : held) {
                allowed[static_cast<size_t>(i)] =
                    std::min(allowed[static_cast<size_t>(i)],
                             total / laws.coefficients[k][static_cast<size_t>(i)]);
            }
        }
    }
    // What makes each species, in its own units: the other species' terms of
    // its rate over its own rate of loss.
    std::vector<double> made(static_cast<size_t>(ns), 0.0);
    for (int j = 0; j < ns; ++j) {
        const double *col = J + static_cast<size_t>(j) * ns;
        for (int i = 0; i < ns; ++i) {
            if (i != j && col[i] != 0.0) {
                made[static_cast<size_t>(i)] += std::abs(col[i]) * own[static_cast<size_t>(j)];
            }
        }
    }
    for (int i = 0; i < ns; ++i) {
        const size_t k = static_cast<size_t>(i);
        const double loss = std::abs(J[k * static_cast<size_t>(ns) + k]);
        const double fed = loss > 0.0 && std::isfinite(made[k] / loss) ? made[k] / loss : 0.0;
        const double returned = std::abs(y_ss[i]), corrected = std::abs(y_c[i]);
        const double beside = group[static_cast<size_t>(find(i))];
        // What rounding is of: the pool, for a species that is in one, and
        // what stands beside it otherwise. The product of a species that ran
        // out holds all of what the two shared, 1e-12 beside a catalyst at
        // 1,000, and no rate reads it: nothing need make what a law keeps, and
        // it is not rounding of its own total.
        const bool pooled = std::isfinite(allowed[k]);
        const double around = std::max(fed, pooled ? allowed[k] : beside);
        const bool rounding = corrected <= kRoundingShare * around;
        const bool halved = corrected <= kZeroShare * returned;
        // What a Newton step halves may be at a zero, and so may what a run
        // came up from. What a run brought down by half and left above
        // rounding is something where the run ended, and is taken over what
        // it is there. (X' = v·X²/(K² + X²) - d·X has a root at nothing that
        // it rests at as well as the one a run from above ends at, 1e-9:
        // stopped at 1e-7 it is halved by a step, nothing makes it at zero and
        // it does not grow from next to nothing. Beside a species at 200 whose
        // column is asked, X's own entry is no part of what the steps go by,
        // and came back 124 times what it is. The run ends with X at 1e-9.)
        at_zero[k] = rounding || (halved && !ended_a_run);
        // Asked whether it grows from next to nothing (below): one that came
        // down to something. One that came down to rounding is not asked:
        // species that have run out are at what a tolerance left of them, of
        // either sign and in no proportion (z at -5e-14 and ez at 4e-13 where
        // a run ends in BIOMD0000000092, in which e + z <-> ez -> e + w has
        // used z up), and one of them grows towards what the other would keep
        // of it.
        falling[k] = halved && !rounding;
    }
    // Those that something left over makes are not at a zero, and neither is one
    // that grows from next to nothing: with every such species at a millionth
    // of where it was returned (kNextToNothing), in the proportions they have,
    // a species that is running out is still running out, and one whose rate
    // makes it grow rests somewhere else. A population above what its
    // surroundings carry falls towards that, and a Newton step can take it more
    // than half the way, with nothing at zero to make it. (Asked of a species
    // that was halved from something, and not of one that was at rounding
    // before: what that has is no proportion of anything.)
    {
        std::vector<double> at(static_cast<size_t>(ns)), rate(static_cast<size_t>(ns));
        bool settled = false;
        // Each pass takes at least one species out, or is the last.
        for (int pass = 0; pass <= 2 * ns && !settled; ++pass) {
            bool any = false, any_falling = false;
            for (int i = 0; i < ns; ++i) {
                const size_t k = static_cast<size_t>(i);
                at[k] = at_zero[k] ? 0.0 : y_c[i];
                any = any || at_zero[k];
                any_falling = any_falling || (at_zero[k] && falling[k]);
            }
            settled = true;
            if (!any) {
                break;
            }
            std::fill(rate.begin(), rate.end(), 0.0);
            rhs.eval(0.0, at.data(), rate.data());
            for (int i = 0; i < ns; ++i) {
                const size_t k = static_cast<size_t>(i);
                // A rate that is not a number is not a rate of zero.
                if (at_zero[k] && !(rate[k] == 0.0)) {
                    at_zero[k] = 0;
                    settled = false;
                }
            }
            if (!settled || !any_falling) {
                continue;
            }
            for (int i = 0; i < ns; ++i) {
                const size_t k = static_cast<size_t>(i);
                at[k] = at_zero[k] ? kNextToNothing * std::abs(y_ss[i]) : y_c[i];
            }
            std::fill(rate.begin(), rate.end(), 0.0);
            rhs.eval(0.0, at.data(), rate.data());
            for (int i = 0; i < ns; ++i) {
                const size_t k = static_cast<size_t>(i);
                if (at_zero[k] && falling[k] && rate[k] > 0.0) {
                    at_zero[k] = 0;
                    settled = false;
                }
            }
        }
    }
    for (int i = 0; i < ns; ++i) {
        const size_t k = static_cast<size_t>(i);
        double &v = scale[k];
        if (at_zero[k]) {
            const double beside = group[static_cast<size_t>(find(i))];
            v = std::max(
                {was[k], std::min(beside, allowed[k]), kScaleFloor * beside, kRoundingShare * all});
        } else {
            v = own[k];
        }
        if (!(v > 0.0) || !std::isfinite(v)) {
            v = all > 0.0 ? all : 1.0;
        }
    }
    if (zeros != nullptr) {
        *zeros = at_zero;
    }
    return scale;
}

// What compute_ss_sensitivity hands ss_measure_root so that it can solve the
// columns a second time, at another state.
struct SsColumnSystem {
    const ConservationLaws *laws = nullptr; // the laws the solve used
    const std::vector<int> *unknowns = nullptr;
    // ∂f/∂p (ns×np, column-major by parameter) at a state, given its Jacobian.
    std::function<void(const double *y, const double *J, std::vector<double> &dfdp)> fill_dfdp;
    // What the conserved totals and the fixed species a parameter sets add to
    // the right-hand side of unknown r for parameter p, given the Jacobian.
    std::function<double(const double *J, int r, int p)> forcing;
    std::vector<double> param_values; // one per column
    // What ss_species_scales takes: the model and the state the solve started
    // from.
    const NetworkModel *model = nullptr;
    const std::vector<double> *start = nullptr;
    // The state a run of `horizon` from the returned state ended at, where one
    // was made (an integration result), and whether its integrator gave up.
    const std::vector<double> *held = nullptr;
    bool hold_failed = false;
    double horizon = 0.0; // the time the solve was given to settle in (max_time)
};

// Whether a parameter moves species i on the branch the state is on: its entry
// of dY_ss/dp is more than kDualSidesAgree of the species' own scale per unit
// of the parameter, |y_i|/|p| (|y_i| where p is 0), with kDualEntryFloor of
// the column's largest at least, or more than kDualSidesAgree of the column's
// largest. Against the column's largest alone, X beside G at 1e8 (dX*/dp =
// 6.7e-4 where dG*/dp = 1e8) read as not moving; against its own scale alone,
// a parameter of 1e-10 that makes X (dX*/dz = 4.76, X* = 6.19) did, where one
// of 0 did not.
static bool ss_species_moves(double entry, double y_i, double p_value, double column_largest) {
    const double per_p = std::abs(p_value) > 0.0 ? std::abs(p_value) : 1.0;
    const double own = std::abs(y_i) / per_p;
    const double size = std::abs(entry);
    return !(size <= kDualSidesAgree * std::max(own, kDualEntryFloor * column_largest)) ||
           !(size <= kDualSidesAgree * column_largest);
}

// The least residual, of a species' terms, that a state held on a jump is
// refused for (ss_measure_held_on_a_jump): over what f's rounding leaves where
// a law changes branch within a Newton step.
static constexpr double kHeldResidual = 1e-14;

// Issue #1330: a state held on a jump in a law's value. Where the state is
// within the solver's tolerance of a jump that no root of its branch is beside,
// `f` jumps across 0 there and the state is held on the jump:
// 2·k2·rint(X·1e12)/1e12·X, a staircase whose steps are under the tolerance,
// at q = 1e-3 in #1330's comment, or 1e-12·if(X > c, 1, 0) in a loss. Held,
// the state does not move as the branch would (dX*/dp = 6.7e-4 from the
// branch, nothing on the jump), and the derivative of the branch, however it
// was taken, is not the state's.
//
// A Newton step from such a state, to the root of the branch, crosses the jump:
// some law takes another branch at the state it leads to (dual_branches, where
// the model has a dual evaluation), and the residual there is larger than the
// one it left. A step that changes no law's branch is not asked, so that no
// smooth model is: BIOMD0000000419 has a residual of 5e-14 of its terms, and
// its step leaves 1e-13. A step across a law's kink, where the root is on the
// other branch, leaves a smaller residual; the columns there are #995's
// (ss_measure_root, 6). Each species' residual is taken over its terms
// (rhs_term_scale), at least kScaleFloor of the largest species': egfr_path
// has Shc at 2.7e5 bound only by receptor species at nothing, its terms 2e-30
// beside others' 220. A species whose residual is not a number at either
// state is passed over. `f` is the right-hand side at the returned state and
// `to` the state the step leads to. Leaves the right-hand side's caches as an
// evaluation at the returned state leaves them.
static void ss_measure_held_on_a_jump(SteadyStateRhs &rhs, SteadyStateResult &result,
                                      const double *J, int ns, const std::vector<int> &unknowns,
                                      const ResidualSubspace &sub,
                                      const std::vector<double> &param_values,
                                      const std::vector<double> &f, const std::vector<double> &to) {
    const double *y_ss = result.concentrations.data();
    std::vector<DualBranch> at_state, at_step;
    if (!rhs.dual_branches(0.0, y_ss, at_state) || !rhs.dual_branches(0.0, to.data(), at_step) ||
        !dual_branches_differ(at_state, at_step)) {
        return;
    }
    std::vector<double> terms, f_to(static_cast<size_t>(ns), 0.0);
    rhs_term_scale(J, y_ss, ns, terms);
    double largest = 0.0;
    for (const int i : unknowns) {
        if (sub.includes(i) && std::isfinite(terms[static_cast<size_t>(i)])) {
            largest = std::max(largest, terms[static_cast<size_t>(i)]);
        }
    }
    if (!(largest > 0.0)) {
        return; // nothing moves anything
    }
    rhs.eval(0.0, to.data(), f_to.data());
    double before = 0.0, after = 0.0;
    int at = -1;
    for (const int i : unknowns) {
        if (!sub.includes(i)) {
            continue;
        }
        const size_t k = static_cast<size_t>(i);
        const double over = std::max(terms[k], kScaleFloor * largest);
        const double r0 = std::abs(f[k]) / over;
        const double r1 = std::abs(f_to[k]) / over;
        if (!std::isfinite(r0) || !std::isfinite(r1)) {
            continue;
        }
        before = std::max(before, r0);
        if (r1 > after) {
            after = r1;
            at = i;
        }
    }
    rhs.eval(0.0, y_ss, f_to.data());
    if (!(after > std::max(before, kHeldResidual))) {
        return;
    }
    // Held where it is, the species does not move with a parameter. Where the
    // branch does not move it either, the columns are the held state's: the
    // upstream l-type calcium model holds Voltage at 50 by laws of its own.
    const int np = result.n_sens_params;
    bool moves = false;
    for (int p = 0; p < np && !moves; ++p) {
        double largest_entry = 0.0;
        for (const int i : sub.included) {
            const double v = result.sensitivity[static_cast<size_t>(i) * np + p];
            if (std::isfinite(v)) {
                largest_entry = std::max(largest_entry, std::abs(v));
            }
        }
        moves = ss_species_moves(result.sensitivity[static_cast<size_t>(at) * np + p], y_ss[at],
                                 param_values[static_cast<size_t>(p)], largest_entry);
    }
    if (moves) {
        result.sens_held_species = at;
        result.sens_held_before = before;
        result.sens_held_after = after;
    }
}

// The measurements described above, written to the result. `J` is the full
// Jacobian at the returned state and `dfdp` the ∂f/∂p the columns were solved
// from. Leaves the right-hand side's caches as an evaluation at the returned
// state leaves them.
static void ss_measure_root(SteadyStateRhs &rhs, SteadyStateResult &result, const double *J, int ns,
                            int np, const SsColumnSystem &sys, const ResidualSubspace &sub,
                            bool want_analytical) {
    const ConservationLaws &laws = *sys.laws;
    const std::vector<int> &unknowns = *sys.unknowns;
    const int n = static_cast<int>(unknowns.size());
    const double *y_ss = result.concentrations.data();
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    result.sens_root_determinant_ratio = 1.0;
    result.sens_root_pivot_share = 1.0;
    result.sens_root_condition = 1.0;
    result.sens_root_column_shift = 0.0;
    result.sens_root_state_shift = 0.0;
    result.sens_root_state_species = -1;
    result.sens_root_relaxation = 0.0;
    result.sens_root_hold_drift = 0.0;
    result.sens_root_hold_shift = 0.0;
    result.sens_root_growth_rate = nan;
    result.sens_root_spectral_radius = 0.0;
    result.sens_root_determinant_species = -1;
    result.sens_root_pivot_species = -1;
    result.sens_root_condition_species = -1;
    result.sens_root_column_param = -1;
    result.sens_root_relaxation_param = -1;
    result.sens_root_hold_species = -1;
    result.sens_root_hold_param = -1;
    const auto unknown = [&](int k) { return unknowns[static_cast<size_t>(k)]; };
    // The scales, set where the corrected state is known (measure_at).
    std::vector<double> species_scale(static_cast<size_t>(ns), 1.0);
    const auto scale_of = [&](int i) { return species_scale[static_cast<size_t>(i)]; };

    if (sys.hold_failed) {
        result.sens_root_hold_drift = nan;
        result.sens_root_hold_shift = nan;
    }
    if (n == 0) {
        return;
    }

    // 1. The matrix at the returned state: its spectrum, its factors, what
    //    each pivot is of its terms, and its condition number.
    std::vector<double> A, magnitude;
    ss_reduce_jacobian(J, ns, laws, unknowns, A);
    ss_reduce_jacobian_mass(J, ns, laws, unknowns, magnitude);
    // With the certificate's own eigensolver and its own limit on the size
    // (issue #78), on the matrix the columns are solved with: at the returned
    // state here, and again at the state that is stepped to, where one is (6).
    // The state as the solver left it.
    const std::vector<double> returned(y_ss, y_ss + ns);
    // The eigenvalues are those of every unknown, a species the model does
    // not have included: one at nothing whose rate is nothing, and which
    // would grow if there were any. A state it could invade is refused for
    // that, also where nothing makes it and a run from the model's start
    // stays (a resident at its capacity beside an invader the model does not
    // start with: BIOMD0000000908 without its `vs`). Leaving such a species
    // out takes knowing that nothing asked for would make it, at any order:
    // not a rate constant of zero or its own initial amount (`0 -> N` at
    // eps = 0, dN*/deps = -1, the slope of the branch the system leaves), a
    // total or a fixed species that the parameter moves, or any of those
    // squared, where every first derivative is nothing. A rule that left it
    // out was wrong in each of those in turn, and lifted one model of 791.
    // (Issue #961 has what a rule that does it has to see.)
    const auto read_spectrum = [&](const std::vector<double> &reduced) {
        result.sens_root_growth_rate = nan;
        result.sens_root_spectral_radius = 0.0;
        if (n > kStabilitySpectrumMaxN || n == 0) {
            return;
        }
        std::vector<double> spectrum_of(reduced), wr(static_cast<size_t>(n)),
            wi(static_cast<size_t>(n));
        if (dense_eigenvalues(spectrum_of.data(), n, wr.data(), wi.data())) {
            double max_re = -inf, radius = 0.0;
            for (int i = 0; i < n; ++i) {
                max_re = std::max(max_re, wr[static_cast<size_t>(i)]);
                radius = std::max(
                    radius, std::hypot(wr[static_cast<size_t>(i)], wi[static_cast<size_t>(i)]));
            }
            result.sens_root_growth_rate = max_re;
            result.sens_root_spectral_radius = radius;
        }
    };
    read_spectrum(A);
    std::vector<int> row;
    const int zero_at = ss_lu_pivoted(A, n, row);
    if (zero_at >= 0) {
        // No factorization: the matrix is singular as it stands.
        result.sens_root_determinant_ratio = 0.0;
        result.sens_root_pivot_share = 0.0;
        result.sens_root_condition = inf;
        result.sens_root_column_shift = inf;
        result.sens_root_relaxation = inf;
        result.sens_root_determinant_species = unknown(zero_at);
        result.sens_root_pivot_species = unknown(zero_at);
        result.sens_root_condition_species = unknown(zero_at);
        return;
    }
    std::vector<double> pivots(static_cast<size_t>(n));
    for (int j = 0; j < n; ++j) {
        pivots[static_cast<size_t>(j)] = A[static_cast<size_t>(j) * n + j];
    }
    int share_at = 0;
    result.sens_root_pivot_share = ss_pivot_share(A, n, row, magnitude, share_at);
    result.sens_root_pivot_species = unknown(share_at);
    int condition_at = 0;
    result.sens_root_condition = ss_componentwise_condition(A, n, row, magnitude, condition_at);
    result.sens_root_condition_species = unknown(condition_at);

    // 2. A Newton step towards the root, on the reduced system: the unknowns
    //    move by −A⁻¹·f, each law's dependent follows from its law, and nothing
    //    else moves. One is taken from the returned state with its factors,
    //    and, where the columns are found to move, another from each state
    //    that leads to (6).
    //
    //    A step gives the state it leads to and the same with a concentration
    //    it took below zero set to zero. The second is for a rate that has no
    //    value below zero (a Hill exponent of 2.5): the first is tried, and the
    //    second only where the first cannot be evaluated. A variable that has a
    //    sign has no such limit, and taking one for it hid a state 39% short of
    //    its root.
    std::vector<double> f(static_cast<size_t>(ns), 0.0);
    struct Stepped {
        std::vector<double> to, floored;
        bool finite = true, below_zero = false;
    };
    const auto newton_step = [&](const std::vector<double> &lu, const double *from) {
        Stepped stepped;
        rhs.eval(0.0, from, f.data());
        std::vector<double> step(static_cast<size_t>(n));
        for (int k = 0; k < n; ++k) {
            step[static_cast<size_t>(k)] = -f[static_cast<size_t>(unknown(k))];
        }
        ss_lu_solve(lu, n, row, step);
        std::vector<double> moved(static_cast<size_t>(ns), 0.0);
        for (int k = 0; k < n; ++k) {
            moved[static_cast<size_t>(unknown(k))] = step[static_cast<size_t>(k)];
        }
        ss_follow_laws(laws, ns, moved);
        stepped.to.resize(static_cast<size_t>(ns));
        stepped.floored.resize(static_cast<size_t>(ns));
        for (int i = 0; i < ns; ++i) {
            const size_t k = static_cast<size_t>(i);
            const double v = from[i] + moved[k];
            stepped.finite = stepped.finite && std::isfinite(v);
            stepped.to[k] = v;
            const bool below = returned[k] >= 0.0 && v < 0.0;
            stepped.below_zero = stepped.below_zero || below;
            stepped.floored[k] = below ? 0.0 : v;
        }
        return stepped;
    };
    Stepped stepped = newton_step(A, y_ss);
    if (!stepped.finite) {
        result.sens_root_determinant_ratio = nan;
        result.sens_root_column_shift = inf;
        result.sens_root_relaxation = inf;
        return;
    }
    ss_measure_held_on_a_jump(rhs, result, J, ns, unknowns, sub, sys.param_values, f, stepped.to);
    const auto all_finite = [](const std::vector<double> &v) {
        for (const double x : v) {
            if (!std::isfinite(x)) {
                return false;
            }
        }
        return true;
    };

    // The columns in hand (`in_hand`) and the state they are of (`at`): the
    // returned ones, until the state is stepped on (6). `stepped_columns` are
    // those of the state last measured, and `A_at` its factors.
    std::vector<double> in_hand(result.sensitivity), stepped_columns, A_at, matrix_at;
    // How far a column moved under the last step, of itself (kZeroColumn): what
    // the steps go by. What is reported is that against kSmallColumn.
    double moved_of_itself = 0.0;
    // Of each column: how far it moved, what the one it moved to leaves of its
    // equations (ss_unmet), and what the two are read against, kSmallColumn's
    // scale and kZeroColumn's.
    struct ColumnMove {
        double by, unmet, scale, scale_of_itself;
    };
    std::vector<ColumnMove> column_moves;
    std::vector<double> at(returned);
    std::vector<char> at_a_zero; // which species are at a zero, at the last state measured
    bool factored_at = false;

    // The columns at another state are had from the ones in hand, by one pass of
    // refinement on that state's system (ss_lu_refine), in place of a solve from
    // nothing: it is one solve either way, and the move is then the error the
    // ones in hand have there. Two solves from nothing have each the rounding of
    // its elimination, which for a species at next to nothing can be more than
    // its entry (issue #2434). Where the step moved the state, the two are
    // different numbers, and no step settles them (12 of 50 conditions of a
    // model of 1,396 species were refused); where it left the state as it was,
    // they are the same wrong one, which was returned (an enzyme at 1e-20 with
    // a substrate at 30: its product's column, up to 2e8 times what it is).
    const auto unknown_scales = [&](const std::vector<double> &of_species) {
        std::vector<double> of(static_cast<size_t>(n));
        for (int r = 0; r < n; ++r) {
            of[static_cast<size_t>(r)] = of_species[static_cast<size_t>(unknown(r))];
        }
        return of;
    };
    // The right-hand side of the column of p, from ∂f/∂p at a state with the
    // Jacobian `J_at`.
    const auto column_rhs = [&](const std::vector<double> &dfdp_at, const double *J_at, int p,
                                std::vector<double> &b) {
        for (int r = 0; r < n; ++r) {
            b[static_cast<size_t>(r)] =
                -(dfdp_at[static_cast<size_t>(p) * ns + unknown(r)] + sys.forcing(J_at, r, p));
        }
    };
    // The unknowns' entries of the column of p to refine from: 0, from which a
    // pass is a solve from nothing, for one that is no number.
    const auto column_of = [&](const std::vector<double> &columns, int p, std::vector<double> &x) {
        for (int r = 0; r < n; ++r) {
            const double v = columns[static_cast<size_t>(unknown(r)) * np + p];
            x[static_cast<size_t>(r)] = std::isfinite(v) ? v : 0.0;
        }
    };
    // The largest entry of what a vector over the unknowns is on every species,
    // each over its scale: the unknowns directly, a law's dependent through its
    // law.
    std::vector<double> over(static_cast<size_t>(ns));
    const auto largest = [&](const std::vector<double> &on_unknowns, double times) {
        std::fill(over.begin(), over.end(), 0.0);
        for (int r = 0; r < n; ++r) {
            over[static_cast<size_t>(unknown(r))] = on_unknowns[static_cast<size_t>(r)] * times;
        }
        ss_follow_laws(laws, ns, over);
        double top = 0.0;
        for (const int i : sub.included) {
            const double c = std::abs(over[static_cast<size_t>(i)]) / scale_of(i);
            top = std::isfinite(c) ? std::max(top, c) : inf;
        }
        return top;
    };
    const auto over_scale = [&](double entry, double scale) {
        return scale > 0.0 ? entry / scale : (entry > 0.0 ? inf : 0.0);
    };
    // The largest entry of the column of p, each over its species' scale.
    const auto top_of = [&](const std::vector<double> &columns, int p) {
        double top = 0.0;
        for (const int i : sub.included) {
            const double v = columns[static_cast<size_t>(i) * np + p];
            if (std::isfinite(v)) {
                top = std::max(top, std::abs(v) / scale_of(i));
            }
        }
        return top;
    };
    // The least that a move of the column of p is read against is `share` of
    // what p is.
    const auto least_of = [&](double share, int p) {
        const double pv = std::abs(sys.param_values[static_cast<size_t>(p)]);
        return share * (1.0 / (pv > 0.0 ? pv : 1.0));
    };
    const auto set_scales = [&](ColumnMove &move, double size, int p) {
        move.scale = std::max(size, least_of(kSmallColumn, p));
        move.scale_of_itself = std::max(size, least_of(kZeroColumn, p));
    };
    // The most that a column moved by, or leaves of its equations.
    const auto read_moves = [&]() {
        result.sens_root_column_shift = moved_of_itself = 0.0;
        result.sens_root_column_param = -1;
        for (int p = 0; p < np; ++p) {
            const ColumnMove &move = column_moves[static_cast<size_t>(p)];
            const double by = move.by >= move.unmet ? move.by : move.unmet;
            const double reported = over_scale(by, move.scale);
            if (!(reported <= result.sens_root_column_shift)) {
                result.sens_root_column_shift = std::isfinite(reported) ? reported : inf;
                result.sens_root_column_param = p;
            }
            const double of_itself = over_scale(by, move.scale_of_itself);
            if (!(of_itself <= moved_of_itself)) {
                moved_of_itself = std::isfinite(of_itself) ? of_itself : inf;
            }
        }
    };
    // The solver's columns `columns`, corrected where the first step moved them
    // and hardly the state. A move that the limit allows is the solve's error,
    // and the column it moved to is the corrected one. A larger one may be the
    // state's, which moves a column far more than itself beside a root that is
    // nearly not isolated: the column is refined at the solver's own state, by
    // the factors `A` has, and what is left between that one and the one at the
    // stepped state is the state's. True where a column was corrected.
    const auto correct_returned = [&](std::vector<double> &columns,
                                      const std::vector<double> &stepped_to) {
        std::vector<int> refined;
        bool corrected = false;
        for (int p = 0; p < np; ++p) {
            const ColumnMove &move = column_moves[static_cast<size_t>(p)];
            const double by =
                over_scale(move.by >= move.unmet ? move.by : move.unmet, move.scale_of_itself);
            if (!(by <= kColumnsSettled)) {
                refined.push_back(p);
            } else if (by > kRefinedShare * kRefinedShare &&
                       result.sens_root_state_shift <= kRefinedShare * by) {
                for (int i = 0; i < ns; ++i) {
                    const size_t e = static_cast<size_t>(i) * np + p;
                    columns[e] = stepped_to[e];
                }
                corrected = true;
            }
        }
        if (refined.empty()) {
            return corrected;
        }
        std::vector<double> matrix, dfdp_at;
        ss_reduce_jacobian(J, ns, laws, unknowns, matrix);
        const SsNonzeros nonzeros(matrix, n);
        const SsFactors factors(A, n, row);
        const std::vector<double> scales = unknown_scales(species_scale);
        sys.fill_dfdp(returned.data(), J, dfdp_at);
        std::vector<double> b(static_cast<size_t>(n)), x(static_cast<size_t>(n)),
            moved(static_cast<size_t>(ns));
        for (const int p : refined) {
            column_rhs(dfdp_at, J, p, b);
            column_of(columns, p, x);
            ss_lu_refine(nonzeros, factors, n, b, scales, x);
            // The totals' own share of a law's dependent is in its entry already.
            std::fill(moved.begin(), moved.end(), 0.0);
            for (int r = 0; r < n; ++r) {
                const size_t e = static_cast<size_t>(unknown(r)) * np + p;
                moved[static_cast<size_t>(unknown(r))] = x[static_cast<size_t>(r)] - columns[e];
                b[static_cast<size_t>(r)] = stepped_to[e] - x[static_cast<size_t>(r)];
            }
            ColumnMove &move = column_moves[static_cast<size_t>(p)];
            move.by = largest(b, 1.0);
            ss_follow_laws(laws, ns, moved);
            for (int i = 0; i < ns; ++i) {
                columns[static_cast<size_t>(i) * np + p] += moved[static_cast<size_t>(i)];
            }
            for (int r = 0; r < n; ++r) {
                columns[static_cast<size_t>(unknown(r)) * np + p] = x[static_cast<size_t>(r)];
            }
            set_scales(move, std::max(top_of(columns, p), top_of(stepped_to, p)), p);
        }
        read_moves();
        return true;
    };

    // 3 and 4, at the state a step from `at` led to. False where the rates have
    // no value there. `first`: the step is the one from the returned state,
    // which is the one the determinant is asked of.
    const auto measure_at = [&](const std::vector<double> &state, bool first) {
        // 3. The matrix at the stepped state, in the same elimination order.
        std::vector<double> J_c(static_cast<size_t>(ns) * ns, 0.0);
        ss_fill_state_jacobian(rhs, state.data(), ns, sub, want_analytical, J_c.data());
        bool evaluated = all_finite(J_c);
        std::vector<double> A_c;
        ss_reduce_jacobian(J_c.data(), ns, laws, unknowns, A_c);
        if (!first && n <= kStabilitySpectrumMaxN) {
            matrix_at = A_c; // for the spectrum, if this is the state returned
        }
        const SsNonzeros nonzeros(A_c, n);
        ss_lu_in_row_order(A_c, n, row);
        species_scale = ss_species_scales(rhs, *sys.model, J, ns, *sys.start, at.data(),
                                          state.data(), false, &at_a_zero);
        // How far the step moved the state, each species over its scale.
        double state_shift = 0.0;
        result.sens_root_state_species = -1;
        for (const int i : sub.included) {
            const size_t k = static_cast<size_t>(i);
            const double moved_by = std::abs(state[k] - at[k]) / scale_of(i);
            if (!(moved_by <= state_shift)) {
                state_shift = std::isfinite(moved_by) ? moved_by : inf;
                result.sens_root_state_species = i;
            }
        }
        result.sens_root_state_shift = state_shift;
        // The determinant at y_c over the one at y, as the product of the
        // pivots' ratios. A pivot on its own is not a property of the matrix:
        // where an entry that is next to nothing goes to nothing, the
        // elimination passes what it carried from one pivot to another, 7 times
        // one and a seventh of the next, and their product does not move.
        double log_ratio = 0.0, furthest = -1.0;
        bool negative = false, factored = true;
        int furthest_at = -1;
        for (int j = 0; j < n; ++j) {
            const double r = A_c[static_cast<size_t>(j) * n + j] / pivots[static_cast<size_t>(j)];
            const double moved_by = std::abs(std::log(std::abs(r)));
            // A pivot that is zero or not a number moved without bound.
            if (!(moved_by <= furthest)) {
                furthest = moved_by;
                furthest_at = unknown(j);
            }
            if (!std::isfinite(r) || r == 0.0) {
                factored = false;
                log_ratio = std::isfinite(r) ? -inf : nan;
                break;
            }
            log_ratio += std::log(std::abs(r));
            negative = negative != (r < 0.0);
        }
        if (first) {
            result.sens_root_determinant_ratio = (negative ? -1.0 : 1.0) * std::exp(log_ratio);
            result.sens_root_determinant_species = furthest_at;
        }
        factored_at = factored;
        stepped_columns = in_hand;

        // 4. The columns again, at the corrected state, against the ones
        //    returned, and how much of each a run of the time the solve was
        //    given would leave unestablished. Skipped where the factors at y_c
        //    are not numbers: the determinant has said so.
        //
        //    Each entry is taken over its species' scale (ss_species_scales),
        //    so that a column is compared in units no species sets for another.
        //
        //    A step of p moves the state towards the new steady state as
        //    d(δy)/dt = A·δy + b, so that what is left of the column x after a
        //    time T is exp(A·T)·x. A⁻¹·x/T bounds it, entry by entry, for a
        //    system that relaxes, and is one solve: where that is under the
        //    limit nothing more is asked. Where it is not, a small share of
        //    the column on a slow mode reads the same as all of it on a frozen
        //    one, and the run is taken in kRelaxationSteps implicit steps of
        //    T/k, x ← (I − A·T/k)⁻¹·x, which leaves each share its own
        //    fraction.
        double relaxation = factored ? 0.0 : inf;
        result.sens_root_column_shift = moved_of_itself = relaxation;
        result.sens_root_column_param = -1;
        result.sens_root_relaxation_param = -1;
        if (factored) {
            std::vector<double> dfdp_c;
            sys.fill_dfdp(state.data(), J_c.data(), dfdp_c);
            evaluated = evaluated && all_finite(dfdp_c);
            std::vector<double> x(static_cast<size_t>(n)), b(static_cast<size_t>(n)), unmet;
            column_moves.assign(static_cast<size_t>(np), {});
            const SsFactors factors(A_c, n, row);
            const std::vector<double> entry_scales = unknown_scales(species_scale);
            const std::vector<double> terms = ss_row_terms(nonzeros, n, entry_scales);
            std::vector<double> scales(static_cast<size_t>(np), 0.0);
            std::vector<double> bounds(static_cast<size_t>(np), 0.0);
            std::vector<double> columns; // the re-solved columns, kept for the slow ones
            std::vector<int> slow;
            for (int p = 0; p < np; ++p) {
                column_rhs(dfdp_c, J_c.data(), p, b);
                column_of(in_hand, p, x);
                ss_lu_refine(nonzeros, factors, n, b, entry_scales, x);
                // How far the column moved (the total's own share is the same
                // at both states and drops out of a dependent's entry).
                std::vector<double> change(x);
                for (int r = 0; r < n; ++r) {
                    change[static_cast<size_t>(r)] -=
                        in_hand[static_cast<size_t>(unknown(r)) * np + p];
                }
                const double change_size = largest(change, 1.0);
                // The column at this state: the one in hand and its move, on
                // every species (`over` is what `largest` left).
                for (int i = 0; i < ns; ++i) {
                    stepped_columns[static_cast<size_t>(i) * np + p] +=
                        over[static_cast<size_t>(i)];
                }
                const double top = top_of(stepped_columns, p);
                ColumnMove &move = column_moves[static_cast<size_t>(p)];
                move.by = change_size;
                move.unmet = ss_unmet(nonzeros, n, b, x, terms, unmet);
                set_scales(move, std::max(top_of(in_hand, p), top), p);
                // What a run leaves of a column is a share of the one at this
                // state, not of one in hand that may be far more than it is.
                const double scale = std::max(top, least_of(kSmallColumn, p));
                scales[static_cast<size_t>(p)] = scale;
                if (!(sys.horizon > 0.0)) {
                    continue; // no horizon, no question
                }
                // A⁻¹·column/T, the bound.
                std::vector<double> lag(x);
                factors.solve(lag);
                const double bound = over_scale(largest(lag, 1.0 / sys.horizon), scale);
                bounds[static_cast<size_t>(p)] = bound;
                if (!(bound <= kRelaxationBoundEnough)) {
                    slow.push_back(p);
                    columns.insert(columns.end(), x.begin(), x.end());
                }
            }
            read_moves();
            if (!slow.empty()) {
                // (A − k/T·I), factored once for every slow column.
                const double rate = kRelaxationSteps / sys.horizon;
                std::vector<double> M;
                ss_reduce_jacobian(J_c.data(), ns, laws, unknowns, M);
                for (int j = 0; j < n; ++j) {
                    M[static_cast<size_t>(j) * n + j] -= rate;
                }
                std::vector<int> M_row;
                const bool M_factored = ss_lu_pivoted(M, n, M_row) < 0;
                for (size_t q = 0; q < slow.size(); ++q) {
                    const int p = slow[q];
                    double left = inf;
                    if (M_factored) {
                        std::copy(columns.begin() + static_cast<std::ptrdiff_t>(q * n),
                                  columns.begin() + static_cast<std::ptrdiff_t>((q + 1) * n),
                                  x.begin());
                        for (int step_k = 0; step_k < kRelaxationSteps; ++step_k) {
                            for (double &v : x) {
                                v *= -rate;
                            }
                            ss_lu_solve(M, n, M_row, x);
                        }
                        left = over_scale(largest(x, 1.0), scales[static_cast<size_t>(p)]);
                    }
                    bounds[static_cast<size_t>(p)] = left;
                }
            }
            for (int p = 0; p < np; ++p) {
                const double left = bounds[static_cast<size_t>(p)];
                if (!(left <= relaxation)) {
                    relaxation = std::isfinite(left) ? left : inf;
                    result.sens_root_relaxation_param = p;
                }
            }
        }
        result.sens_root_relaxation = relaxation;
        A_at = std::move(A_c);
        return evaluated;
    };

    // 6. Where the columns moved, or the state did, they are not those of the
    //    root: the state is short of it. (The state is asked as well as the
    //    columns: a column that is rounding beside 1/|p| is not asked how far
    //    it moved, and a parameter that hardly matters, asked alone, comes
    //    back four orders off at a state four orders from its root.) They
    //    are then taken at the stepped state, which is nearer, and that state
    //    is stepped again, until a step moves neither the state nor any column
    //    by more than kColumnsSettled of itself, or kNewtonSteps are spent. The
    //    last state is the one returned, with its columns, where the step to
    //    it moved the state and the columns by no more than the caller
    //    refuses above (a column against kSmallColumn, as reported): those of
    //    the root, to what a Newton step still moves them by. Where the first
    //    step moves nothing, nothing is changed, and the result is the
    //    solver's own to the last bit.
    //
    //    Where the first step moves a column and not the state, the error may be
    //    the solve's and not the state's (ss_lu_refine): it is corrected, and
    //    the column returned at the solver's state if what is left is within the
    //    limit. (Moves of under a millionth are left: a column of zeros stays
    //    one.)
    int steps = 0;
    bool returned_refined = false; // some of `in_hand` are refined, at the solver's state
    const bool singular_whatever_the_state = !(result.sens_root_pivot_share >= kPivotShareLeast) ||
                                             !(result.sens_root_condition <= kConditionMost);
    for (int k = 1; k <= kNewtonSteps; ++k) {
        const std::vector<double> *to = &stepped.to;
        bool evaluated = measure_at(*to, k == 1);
        if (!evaluated && stepped.below_zero) {
            to = &stepped.floored;
            evaluated = measure_at(*to, k == 1);
        }
        const double kept = result.sens_root_determinant_ratio;
        const bool refused_already = singular_whatever_the_state || !(kept >= kDeterminantKept) ||
                                     !(kept <= 1.0 / kDeterminantKept);
        const bool state_settled = result.sens_root_state_shift <= kColumnsSettled;
        if (k == 1 && state_settled && evaluated && factored_at && !refused_already) {
            returned_refined = correct_returned(in_hand, stepped_columns);
        }
        const bool settled = moved_of_itself <= kColumnsSettled && state_settled;
        const bool usable = evaluated && factored_at && all_finite(stepped_columns);
        if (settled || !usable || refused_already || k == kNewtonSteps) {
            const bool theirs =
                usable && state_settled && result.sens_root_column_shift <= kColumnsSettled;
            if (theirs && k > 1) {
                in_hand = stepped_columns;
                at = *to;
                steps = k;
            }
            break;
        }
        in_hand = stepped_columns;
        returned_refined = false;
        at = *to;
        stepped = newton_step(A_at, at.data());
        if (!stepped.finite) {
            result.sens_root_column_shift = inf;
            break;
        }
    }
    result.sens_species_scale = species_scale;
    result.sens_root_newton_steps = steps;
    if (returned_refined) {
        result.sensitivity = in_hand;
    }
    if (steps > 0) {
        // The excluded species' rows are what they were (the caller writes
        // them), and a law's dependent has followed its law.
        result.sensitivity = in_hand;
        // A species at a zero is returned at zero where the last step left it
        // below: -1e-27 is what rounding left, and no concentration.
        for (int i = 0; i < ns; ++i) {
            const size_t k = static_cast<size_t>(i);
            if (k < at_a_zero.size() && at_a_zero[k] && returned[k] >= 0.0 && at[k] < 0.0) {
                at[k] = 0.0;
            }
        }
        std::copy(at.begin(), at.end(), result.concentrations.begin());
        result.residual = compute_residual(rhs, at.data(), ns, sub);
        // The eigenvalues are those of the state that is returned.
        if (!matrix_at.empty()) {
            read_spectrum(matrix_at);
        }
        // A species the mask left out was not stepped. Where a law of the model
        // holds it with species that were, and with no other that was left
        // out, it is what that law leaves of its total: a sink that the kept
        // species drain is given what they lost.
        const ConservationLaws &whole = sys.model->conservation_laws();
        if (sub.masked && !whole.empty()) {
            const std::vector<Species> &all_species = sys.model->species();
            for (int k = 0; k < whole.n_laws; ++k) {
                int only = -1, left_out = 0;
                double total = 0.0, kept = 0.0;
                for (int i = 0; i < ns; ++i) {
                    const double c = whole.coefficients[k][static_cast<size_t>(i)];
                    if (c == 0.0) {
                        continue;
                    }
                    total += c * returned[static_cast<size_t>(i)];
                    if (sub.includes(i)) {
                        kept += c * at[static_cast<size_t>(i)];
                    } else {
                        ++left_out;
                        only = i;
                    }
                }
                if (left_out == 1 && !all_species[static_cast<size_t>(only)].fixed) {
                    result.concentrations[static_cast<size_t>(only)] =
                        (total - kept) / whole.coefficients[k][static_cast<size_t>(only)];
                }
            }
        }
    }

    // A system too large for its spectrum (1) is still asked this much of it:
    // whether a species the returned state has at a zero grows from next to
    // nothing. Such species have no rate while they are all at nothing, whatever
    // the others hold, so that the Jacobian has no entry from the others in
    // their rows, and the eigenvalues of their own block are among its own.
    // (N' = r·N·S·(1 - N/K), seeded at a hundredth of K, is stepped to N = 0,
    // which it leaves at r·S. The run that is taken on does not always say so:
    // among 520 other species its error test is met by a step that is long
    // for r·S, and an implicit step that long lands on N = 0 and stays.)
    if (n > kStabilitySpectrumMaxN) {
        std::vector<int> zeros;
        for (const int i : sub.included) {
            const size_t k = static_cast<size_t>(i);
            if (k < at_a_zero.size() && at_a_zero[k]) {
                zeros.push_back(i);
            }
        }
        const int m = static_cast<int>(zeros.size());
        if (m > 0 && m <= kStabilitySpectrumMaxN) {
            std::vector<double> J_at(static_cast<size_t>(ns) * ns, 0.0);
            ss_fill_state_jacobian(rhs, result.concentrations.data(), ns, sub, want_analytical,
                                   J_at.data());
            std::vector<double> block(static_cast<size_t>(m) * m);
            for (int a = 0; a < m; ++a) {
                for (int b = 0; b < m; ++b) {
                    block[static_cast<size_t>(a) * m + b] =
                        J_at[static_cast<size_t>(zeros[static_cast<size_t>(a)]) * ns +
                             zeros[static_cast<size_t>(b)]];
                }
            }
            std::vector<double> wr(static_cast<size_t>(m)), wi(static_cast<size_t>(m));
            if (all_finite(block) && dense_eigenvalues(block.data(), m, wr.data(), wi.data())) {
                double max_re = -inf, radius = 0.0;
                for (int a = 0; a < m; ++a) {
                    max_re = std::max(max_re, wr[static_cast<size_t>(a)]);
                    radius = std::max(
                        radius, std::hypot(wr[static_cast<size_t>(a)], wi[static_cast<size_t>(a)]));
                }
                result.sens_root_growth_rate = max_re;
                result.sens_root_spectral_radius = radius;
            }
        }
    }

    // 5. The columns once more, at the state the run that was taken on ended
    //    at, against the ones returned: what the columns of where a run ends
    //    are. With its own factorization, since that state need not be near.
    //    A species the run's last step took below zero is at zero where the
    //    rates have no value otherwise, as in 2 (MODEL2502210001 with its sink
    //    masked out ends so).
    if (sys.held != nullptr && !sys.hold_failed) {
        std::vector<double> y_h(*sys.held);
        std::vector<double> J_h(static_cast<size_t>(ns) * ns, 0.0);
        ss_fill_state_jacobian(rhs, y_h.data(), ns, sub, want_analytical, J_h.data());
        if (!all_finite(J_h)) {
            for (int i = 0; i < ns; ++i) {
                if (returned[static_cast<size_t>(i)] >= 0.0 && y_h[static_cast<size_t>(i)] < 0.0) {
                    y_h[static_cast<size_t>(i)] = 0.0;
                }
            }
            ss_fill_state_jacobian(rhs, y_h.data(), ns, sub, want_analytical, J_h.data());
        }
        // What each species' entries are taken over here is asked of these
        // two states, the returned one and the one the run ended at
        // (ss_species_scales), and either way round: of the two, either can be
        // the one nearer the steady state. A species that has run out is at
        // nothing in the state Newton stepped to and at 1e-12 where the run
        // from the solver's state has got to (BIOMD0000000178, and a substrate
        // an enzyme has used up), or the other way about, where the steps
        // stopped with a cascade still on its way down: it is at a zero in
        // both. How far the run moved each species is taken over the same.
        std::vector<double> held_scale =
            ss_species_scales(rhs, *sys.model, J, ns, *sys.start, y_ss, y_h.data(), true);
        {
            const std::vector<double> other =
                ss_species_scales(rhs, *sys.model, J, ns, *sys.start, y_h.data(), y_ss);
            for (int i = 0; i < ns; ++i) {
                held_scale[static_cast<size_t>(i)] =
                    std::max(held_scale[static_cast<size_t>(i)], other[static_cast<size_t>(i)]);
            }
        }
        const auto scale_of = [&](int i) { return held_scale[static_cast<size_t>(i)]; };
        {
            double furthest = 0.0;
            for (const int i : sub.included) {
                const double moved_by =
                    std::abs(y_h[static_cast<size_t>(i)] - y_ss[i]) / scale_of(i);
                if (!(moved_by <= furthest)) {
                    furthest = std::isfinite(moved_by) ? moved_by : inf;
                    result.sens_root_hold_species = i;
                }
            }
            result.sens_root_hold_drift = furthest;
        }
        std::vector<double> A_h;
        ss_reduce_jacobian(J_h.data(), ns, laws, unknowns, A_h);
        const SsNonzeros nonzeros(A_h, n);
        std::vector<int> row_h;
        double worst = 0.0;
        if (!all_finite(J_h) || ss_lu_pivoted(A_h, n, row_h) >= 0) {
            worst = inf;
        } else {
            std::vector<double> dfdp_h;
            sys.fill_dfdp(y_h.data(), J_h.data(), dfdp_h);
            const SsFactors factors(A_h, n, row_h);
            const std::vector<double> entry_scales = unknown_scales(held_scale);
            std::vector<double> x(static_cast<size_t>(n)), b(static_cast<size_t>(n));
            for (int p = 0; p < np; ++p) {
                column_rhs(dfdp_h, J_h.data(), p, b);
                column_of(result.sensitivity, p, x);
                ss_lu_refine(nonzeros, factors, n, b, entry_scales, x);
                std::fill(over.begin(), over.end(), 0.0);
                for (int r = 0; r < n; ++r) {
                    over[static_cast<size_t>(unknown(r))] =
                        x[static_cast<size_t>(r)] -
                        result.sensitivity[static_cast<size_t>(unknown(r)) * np + p];
                }
                ss_follow_laws(laws, ns, over);
                double top = 0.0, change = 0.0;
                for (const int i : sub.included) {
                    const double v = result.sensitivity[static_cast<size_t>(i) * np + p];
                    if (std::isfinite(v)) {
                        top = std::max(top, std::abs(v) / scale_of(i));
                    }
                    const double c = std::abs(over[static_cast<size_t>(i)]) / scale_of(i);
                    change = std::isfinite(c) ? std::max(change, c) : inf;
                }
                // Against kSmallColumn where the run moved no species by more
                // than a step may (kColumnsSettled): it ended at this root, as
                // nearly as its tolerance has it, and what a column that small
                // is there is that tolerance. Of itself where it moved one.
                const double pv = std::abs(sys.param_values[static_cast<size_t>(p)]);
                const bool stayed = result.sens_root_hold_drift <= kColumnsSettled;
                const double moved_by =
                    change /
                    std::max(top, (stayed ? kSmallColumn : kZeroColumn) / (pv > 0.0 ? pv : 1.0));
                if (!(moved_by <= worst)) {
                    worst = std::isfinite(moved_by) ? moved_by : inf;
                    result.sens_root_hold_param = p;
                }
            }
        }
        result.sens_root_hold_shift = worst;
    }

    // The caches as an evaluation at the returned state leaves them, for what
    // is computed after this.
    rhs.eval(0.0, y_ss, f.data());
}

// How far apart an entry of the columns from the difference-quotient matrices
// of issue #1002 may be, as a part of itself, before they are not the same
// answer. Held to 1e-4 of the column's largest entry instead, an entry small
// within its column could be far off and pass: X + X -> X + X + G at k = 1e-6
// beside G at 1e8 returned dG*/ds = 6.6e-5 for 5.9e-5, 1.4e-5 of dX*/ds.
static constexpr double kFdAnswersAgree = 1e-4;

// The least an entry is held to, as a part of its column's largest: an entry
// that is the rounding of a column (1e-36 beside 4.8) cannot agree with itself
// to 1e-4 at two steps, and is not an answer to confirm.
static constexpr double kFdEntryFloor = 1e-6;

// Issue #1002: a Jacobian that is a difference quotient is stepped at the
// floored step (bngsim/fd_jacobian.hpp), which reads a term of second order in
// a species far below the state's scale as a secant across it. The species'
// own step reads it, and misses a term that answers in the grain of a sum with
// something larger. So the columns are solved again with the second matrix,
// the first's with those species' columns at their own step
// (fd_own_step_columns), and a third time with them, and the columns of
// species at 0, at half the floored step (fd_half_step_columns), which a
// secant moves with and a slope does not, in a row the own step cannot read
// too. Where either answer is further from the floored one than
// kFdAnswersAgree of the entry (of kFdEntryFloor of its column's largest, at
// least), the entry that is furthest is put on the result, which
// steady_state() refuses. Where they agree, the columns are
// the floored matrix's, as they were. `solve_columns(J, sens, rcond)` is the
// solve that gave result.sensitivity, at the state result.concentrations.
//
// A column that is no number at half the step (a rate that is not one between
// the state and the floored step) confirms nothing. It is put back as the
// floored step has it, so that it does not spoil the solve of the others, and
// a column of the answer that reads it, where its species' entry is not 0, is
// refused with no number for its half-step value.
template <class Solve>
static void ss_confirm_differenced_columns(SteadyStateRhs &rhs, SteadyStateResult &result,
                                           const double *J, int ns, int np,
                                           const ResidualSubspace &sub, Solve &&solve_columns) {
    if (result.sens_jacobian_source != "finite-difference") {
        return;
    }
    const double *y_ss = result.concentrations.data();
    std::vector<double> f0(static_cast<size_t>(ns));
    rhs.eval(0.0, y_ss, f0.data());
    const auto eval = [&](const double *yy, double *f) { rhs.eval(0.0, yy, f); };
    std::vector<double> J_own(static_cast<size_t>(ns) * ns);
    result.sens_fd_own_step_species =
        fd_own_step_columns(eval, y_ss, ns, ns, sub.excluded, f0.data(), J, J_own.data());
    std::vector<double> J_half(static_cast<size_t>(ns) * ns);
    result.sens_fd_half_step_species =
        fd_half_step_columns(eval, y_ss, ns, ns, sub.excluded, f0.data(), J, J_half.data());
    std::vector<int> no_number;
    for (const int j : result.sens_fd_half_step_species) {
        const size_t at = static_cast<size_t>(j) * ns;
        if (!std::all_of(J_half.begin() + at, J_half.begin() + at + ns,
                         [](double v) { return std::isfinite(v); })) {
            std::copy(J + at, J + at + ns, J_half.begin() + at);
            no_number.push_back(j);
        }
    }
    // The caches as an evaluation at the state leaves them.
    rhs.eval(0.0, y_ss, f0.data());
    if (result.sens_fd_own_step_species.empty() && result.sens_fd_half_step_species.empty()) {
        return;
    }
    std::vector<double> own = result.sensitivity;
    if (!result.sens_fd_own_step_species.empty()) {
        solve_columns(J_own.data(), own, nullptr);
    }
    std::vector<double> half = result.sensitivity;
    if (!result.sens_fd_half_step_species.empty()) {
        solve_columns(J_half.data(), half, nullptr);
    }
    for (int p = 0; p < np; ++p) {
        if (std::any_of(no_number.begin(), no_number.end(), [&](int j) {
                return result.sensitivity[static_cast<size_t>(j) * np + p] != 0.0;
            })) {
            for (int i = 0; i < ns; ++i) {
                half[static_cast<size_t>(i) * np + p] = std::numeric_limits<double>::quiet_NaN();
            }
        }
    }
    double worst = 0.0;
    for (int p = 0; p < np; ++p) {
        double largest = 0.0;
        for (const int i : sub.included) {
            const double v = result.sensitivity[static_cast<size_t>(i) * np + p];
            if (std::isfinite(v)) {
                largest = std::max(largest, std::abs(v));
            }
        }
        for (const int i : sub.included) {
            const size_t k = static_cast<size_t>(i) * np + p;
            if (!std::isfinite(result.sensitivity[k])) {
                continue; // no answer to confirm
            }
            // (An answer that is no number is as far apart as can be, which
            // std::max would not keep.)
            const double own_apart = std::abs(own[k] - result.sensitivity[k]);
            const double half_apart = std::abs(half[k] - result.sensitivity[k]);
            const double apart = std::isnan(own_apart) || std::isnan(half_apart)
                                     ? std::numeric_limits<double>::quiet_NaN()
                                     : std::max(own_apart, half_apart);
            const double held_to =
                std::max(std::abs(result.sensitivity[k]), kFdEntryFloor * largest);
            if (apart <= kFdAnswersAgree * held_to) {
                continue;
            }
            const double share = held_to > 0.0 && std::isfinite(apart)
                                     ? apart / held_to
                                     : std::numeric_limits<double>::infinity();
            if (result.sens_fd_disagree_species < 0 || share > worst) {
                worst = share;
                result.sens_fd_disagree_species = i;
                result.sens_fd_disagree_param = p;
                result.sens_fd_floored = result.sensitivity[k];
                result.sens_fd_own_step = own[k];
                result.sens_fd_half_step = half[k];
            }
        }
    }
}

// Issue #1330: J or ∂f/∂p was taken by dual numbers at a state that sits where
// a law changes branch (`jacobian_tied`, `dfdp_tied`): the derivative of the
// branch the state is on is one of two one-sided ones. The columns are solved
// again with each side's (DualTie::Above, DualTie::Below), and where either
// answer is further from the first than kDualSidesAgree of the entry
// (kDualEntryFloor of its column's largest, at least), the entry furthest apart
// is put on the result, which steady_state() refuses: the steady state has no
// derivative there. Where they agree, the side did not matter, and the columns
// are the first's. `solve_columns(J, sens, rcond)` is the solve that gave
// result.sensitivity, reading ∂f/∂p from `dfdp`, which is swapped for each
// side's and put back.
template <class Solve>
static void ss_confirm_dual_sides(SteadyStateRhs &rhs, SteadyStateResult &result, const double *J,
                                  std::vector<double> &dfdp, const std::vector<int> &pidx, int ns,
                                  int np, const ResidualSubspace &sub,
                                  const std::vector<double> &param_values, bool jacobian_tied,
                                  bool dfdp_tied, Solve &&solve_columns) {
    if (!jacobian_tied && !dfdp_tied) {
        return;
    }
    const double *y_ss = result.concentrations.data();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const DualTie which[2] = {DualTie::Above, DualTie::Below};
    std::vector<double> sides[2];
    // The species along which a law's value jumps from either side.
    std::vector<char> jumps(static_cast<size_t>(ns), 0);
    for (int k = 0; k < 2; ++k) {
        std::vector<double> J_side(J, J + static_cast<size_t>(ns) * ns);
        std::vector<char> side_jumps;
        bool ok = !jacobian_tied ||
                  rhs.fill_dual_jacobian(0.0, y_ss, J_side.data(), which[k], nullptr, &side_jumps);
        for (size_t j = 0; j < side_jumps.size() && j < jumps.size(); ++j) {
            jumps[j] = static_cast<char>(jumps[j] || side_jumps[j]);
        }
        const std::vector<double> dfdp_kept = dfdp;
        for (int p = 0; ok && dfdp_tied && p < np; ++p) {
            ok = rhs.eval_dual_dfdp(0.0, y_ss, pidx[static_cast<size_t>(p)],
                                    dfdp.data() + static_cast<size_t>(p) * ns, which[k]);
        }
        sides[k] = result.sensitivity;
        if (ok) {
            solve_columns(J_side.data(), sides[k], nullptr);
        } else {
            std::fill(sides[k].begin(), sides[k].end(), nan);
        }
        dfdp = dfdp_kept;
    }
    // The caches as an evaluation at the state leaves them.
    std::vector<double> f0(static_cast<size_t>(ns));
    rhs.eval(0.0, y_ss, f0.data());

    double worst = 0.0;
    for (int p = 0; p < np; ++p) {
        double largest = 0.0;
        for (const int i : sub.included) {
            const double v = result.sensitivity[static_cast<size_t>(i) * np + p];
            if (std::isfinite(v)) {
                largest = std::max(largest, std::abs(v));
            }
        }
        for (const int i : sub.included) {
            const size_t k = static_cast<size_t>(i) * np + p;
            const double v = result.sensitivity[k];
            if (!std::isfinite(v)) {
                continue; // no answer to confirm
            }
            double apart = 0.0;
            for (const auto &side : sides) {
                const double d = std::abs(side[k] - v);
                apart =
                    std::isnan(d) ? std::numeric_limits<double>::infinity() : std::max(apart, d);
            }
            const double held_to = std::max(std::abs(v), kDualEntryFloor * largest);
            // A species along which a law's value jumps, moved by the
            // parameter: the steady state crosses the jump, and has no
            // derivative (floor(X) at X* = 2 with dX*/ds = 1/k1: G* steps from
            // 1 to 2). Held where it is (dX*/dp = 0), it stays on the jump.
            const bool crosses =
                jumps[static_cast<size_t>(i)] &&
                ss_species_moves(v, y_ss[i], param_values[static_cast<size_t>(p)], largest);
            if (crosses) {
                apart = std::numeric_limits<double>::infinity();
            }
            if (apart <= kDualSidesAgree * held_to) {
                continue;
            }
            const double share = held_to > 0.0 && std::isfinite(apart)
                                     ? apart / held_to
                                     : std::numeric_limits<double>::infinity();
            if (result.sens_tie_species < 0 || share > worst) {
                worst = share;
                result.sens_tie_species = i;
                result.sens_tie_param = p;
                result.sens_tie_value = v;
                result.sens_tie_above = sides[0][k];
                result.sens_tie_below = sides[1][k];
                result.sens_tie_jump = crosses;
            }
        }
    }
}

// The parameters that move a steady state off surface `r` of a switch, which it is
// on, or the surface off it, as places in `pidx`: by dg/dp = Σ ∂g/∂x_i·dY_ss_i/dp +
// ∂g/∂p for g, 0 on the surface. The columns are `sensitivity`'s. ∂g/∂p is a
// difference, which is 0 for a parameter g does not read.
static std::vector<int> ss_parameters_that_cross(NetworkModel &model, SteadyStateRhs &rhs, int r,
                                                 const double *y,
                                                 const std::vector<double> &sensitivity,
                                                 const std::vector<int> &pidx) {
    SteadyMarchEngine &engine = *rhs.engine();
    auto &params = const_cast<std::vector<Parameter> &>(model.parameters());
    const size_t ns = static_cast<size_t>(model.n_species());
    const size_t np = pidx.size();
    std::vector<double> gx;
    const double g = engine.surface(r, y, &gx);
    std::vector<int> out;
    for (size_t p = 0; p < np; ++p) {
        double &value = params[static_cast<size_t>(pidx[p])].value;
        const double at = value;
        double largest = 0.0;
        for (size_t i = 0; i < ns; ++i)
            if (std::isfinite(sensitivity[i * np + p]))
                largest = std::max(largest, std::abs(sensitivity[i * np + p]));
        double moved = 0.0, terms = 0.0;
        for (size_t i = 0; i < ns; ++i) {
            const double entry = sensitivity[i * np + p];
            if (gx[i] == 0.0 || !std::isfinite(entry) ||
                !ss_species_moves(entry, y[i], at, largest))
                continue;
            moved += gx[i] * entry;
            terms += std::abs(gx[i] * entry);
        }
        double stepped = 0.0;
        const double h = fd_probe(at, param_fd_step(at), &stepped);
        value = stepped;
        rhs.sync_params(pidx[p]);
        const double gp = (engine.surface(r, y, nullptr) - g) / h;
        value = at;
        rhs.sync_params(pidx[p]);
        moved += gp;
        terms += std::abs(gp);
        // To what the difference tells of them.
        if (!(std::abs(moved) <= 1e-6 * terms))
            out.push_back(static_cast<int>(p));
    }
    return out;
}

// What ss_confirm_dual_sides is to a law read as it is written, for one read on
// the branches the held engine stands on (issue #2058), which has no tie. Where
// the state is on the surface of a switch, the columns are solved again on the
// branches of each side. A parameter that leaves the state on the surface has the
// column of the branches the state is on. One that takes it off has a derivative
// only where the two sides give one column and no rate jumps between them, and is
// refused by name where they do not (contract G5, G9). `dfdp`, which the solve
// reads, is left as a side's: nothing reads it after.
template <class Solve>
static void ss_refuse_where_the_side_decides(NetworkModel &model, SteadyStateRhs &rhs,
                                             const SteadyStateResult &result, const double *J,
                                             std::vector<double> &dfdp,
                                             const std::vector<int> &pidx,
                                             const ResidualSubspace &sub, bool want_analytical,
                                             const SsColumnSystem &system, Solve &&solve_columns) {
    if (rhs.engine() == nullptr) {
        return;
    }
    const int ns = model.n_species();
    const size_t np = pidx.size();
    const double *y = result.concentrations.data();
    for (const int r : rhs.engine()->surfaces_at(y, /*in_rhs=*/true)) {
        const std::vector<int> crossing =
            ss_parameters_that_cross(model, rhs, r, y, result.sensitivity, pidx);
        if (crossing.empty()) {
            continue;
        }
        std::vector<double> sides[2], flow[2];
        for (int k = 0; k < 2; ++k) {
            const SsStandsBack back(rhs);
            rhs.engine()->stand_beside(r, y, /*above=*/k == 1);
            std::vector<double> J_side(static_cast<size_t>(ns) * ns, 0.0);
            ss_fill_state_jacobian(rhs, y, ns, sub, want_analytical, J_side.data());
            system.fill_dfdp(y, J_side.data(), dfdp);
            sides[k] = result.sensitivity;
            solve_columns(J_side.data(), sides[k], nullptr);
            flow[k].resize(static_cast<size_t>(ns));
            rhs.eval(0.0, y, flow[k].data());
        }
        std::vector<double> terms;
        rhs_term_scale(J, y, ns, terms);
        bool jumps = false;
        for (int i = 0; i < ns; ++i) {
            const auto ui = static_cast<size_t>(i);
            jumps = jumps || !(std::abs(flow[1][ui] - flow[0][ui]) <= kDualSidesAgree * terms[ui]);
        }
        std::string refused;
        int n_refused = 0;
        for (const int p : crossing) {
            double largest = 0.0;
            for (const int i : sub.included) {
                for (const auto &side : sides) {
                    const double v = side[static_cast<size_t>(i) * np + static_cast<size_t>(p)];
                    largest = std::isfinite(v) ? std::max(largest, std::abs(v)) : largest;
                }
            }
            bool apart = jumps;
            for (const int i : sub.included) {
                const size_t k = static_cast<size_t>(i) * np + static_cast<size_t>(p);
                const double held_to = std::max(std::abs(sides[0][k]), kDualEntryFloor * largest);
                apart =
                    apart || !(std::abs(sides[1][k] - sides[0][k]) <= kDualSidesAgree * held_to);
            }
            if (apart) {
                ++n_refused;
                refused +=
                    (refused.empty() ? "" : ", ") +
                    model.parameters()[static_cast<size_t>(pidx[static_cast<size_t>(p)])].name;
            }
        }
        if (!refused.empty()) {
            throw RunRefused{std::make_exception_ptr(SensitivityRefusedForParameters(
                "steady_state(sensitivity_params=...): the steady state is on the surface of " +
                rhs.engine()->name(r) + ", and a change of " + refused +
                " takes it off. The two sides of the surface do not give one derivative there, so "
                "the steady state has none in " +
                refused + ". Leave " + (n_refused > 1 ? "them" : "it") +
                " out of sensitivity_params, or ask at a value that puts the steady state beside "
                "the surface."))};
        }
    }
}

// The same of a corner that has no switch: hypot(u, v) where u and v are both 0
// (issue #2538), whose partials read 0 there. A column that is no number is no
// answer to refuse.
static void ss_refuse_off_a_corner(NetworkModel &model, const SteadyStateResult &result,
                                   const std::vector<int> &pidx, const ResidualSubspace &sub) {
    HypotCorners corners(model);
    if (!corners.any()) {
        return;
    }
    const size_t ns = static_cast<size_t>(model.n_species());
    const size_t np = pidx.size();
    std::vector<double> dx(ns * np);
    std::vector<HypotCorners::Column> columns;
    std::vector<int> of;
    // A species the mask leaves out has no column, whatever its rate does.
    std::vector<double> error(ns, 0.0);
    for (const int i : sub.excluded) {
        error[static_cast<size_t>(i)] = std::numeric_limits<double>::infinity();
    }
    for (size_t p = 0; p < np; ++p) {
        double *column = dx.data() + p * ns;
        bool finite = true;
        for (size_t i = 0; i < ns; ++i) {
            column[i] = result.sensitivity[i * np + p];
            finite = finite && std::isfinite(column[i]);
        }
        if (!finite) {
            continue;
        }
        columns.push_back({column, pidx[p], error});
        of.push_back(pidx[p]);
    }
    const HypotCorners::Found found =
        corners.of_a_steady_state(result.concentrations.data(), columns);
    if (found.columns.empty()) {
        return;
    }
    std::string refused;
    for (const int c : found.columns) {
        const int p = of[static_cast<size_t>(c)];
        refused += (refused.empty() ? "" : ", ") + model.parameters()[static_cast<size_t>(p)].name;
    }
    throw RunRefused{std::make_exception_ptr(SensitivityRefusedForParameters(
        "steady_state(sensitivity_params=...): the steady state is on the corner of " +
        corners.name(found) + ", and a change of " + refused +
        " moves u or v. The slope of hypot there for an increase is the opposite of the one for a "
        "decrease, so the steady state has no derivative in " +
        refused + ". Leave " + (found.columns.size() > 1 ? "them" : "it") +
        " out of sensitivity_params, or ask at a value that puts the steady state off the "
        "corner."))};
}

static void
compute_ss_sensitivity(NetworkModel &model, SteadyStateRhs &rhs, SteadyStateResult &result,
                       const std::vector<std::string> &param_names,
                       const std::string &opts_jacobian, const ResidualSubspace &sub,
                       const std::vector<double> &dx0, const std::vector<double> &start_state,
                       const std::vector<double> *held_state, bool hold_failed, double horizon) {

    const int ns = model.n_species();
    const int np = static_cast<int>(param_names.size());
    if (ns == 0 || np == 0)
        return;

    const double *y_ss = result.concentrations.data();
    const auto &params = model.parameters();

    // Map param names to indices
    std::vector<int> pidx(np);
    for (int p = 0; p < np; ++p) {
        bool found = false;
        for (size_t i = 0; i < params.size(); ++i) {
            if (params[i].name == param_names[p]) {
                pidx[p] = static_cast<int>(i);
                found = true;
                break;
            }
        }
        if (!found) {
            throw std::runtime_error("Steady-state sensitivity: parameter '" + param_names[p] +
                                     "' not found");
        }
    }

    // ── Step 1: dense Jacobian J at y_ss, column-major (J[j*ns+i] = ∂f_i/∂x_j) ──
    std::vector<double> J(static_cast<size_t>(ns) * ns, 0.0);
    std::vector<double> f0(ns), f1(ns);

    // jacobian="fd" pins the finite-difference assembly, the same escape hatch it
    // is everywhere else in the library (and the A/B lever for checking the
    // closed-form path against the one that predates #63) — see
    // ss_want_analytical_jacobian, which is also what the two solver tiers gate
    // their own Jacobian callback on.
    const bool want_analytical = ss_want_analytical_jacobian(opts_jacobian);
    bool jacobian_tied = false;
    result.sens_jacobian_source =
        ss_fill_state_jacobian(rhs, y_ss, ns, sub, want_analytical, J.data(), &jacobian_tied);

    // ── Step 2: ∂f/∂p for each sensitivity parameter ──────────────────────────
    // A function of the state and its Jacobian, so that the check of issue
    // #995 (ss_measure_root) can ask for it again at the state one Newton step
    // on. At the returned state it is what it was.
    // `dfdp_tied` is whether the last dual ∂f/∂p met a law changing branch.
    bool dfdp_tied = false;
    const auto fill_dfdp = [&](const double *y_at, const double *J_at, std::vector<double> &out) {
        out.assign(static_cast<size_t>(ns) * np, 0.0); // column-major: out[p*ns+i]
        dfdp_tied = false;
        // Exact by dual numbers where there is no compiled ∂f/∂p (issue
        // #1330), every column or none, so that a result has one source.
        const auto dual_dfdp = [&]() {
            for (int p = 0; p < np; ++p) {
                bool tied = false;
                if (!rhs.eval_dual_dfdp(0.0, y_at, pidx[p],
                                        out.data() + static_cast<size_t>(p) * ns, DualTie::Value,
                                        &tied)) {
                    return false;
                }
                dfdp_tied = dfdp_tied || tied;
            }
            return true;
        };
        if (rhs.has_analytical_dfdp()) {
            result.sens_dfdp_source = "codegen";
            for (int p = 0; p < np; ++p) {
                rhs.eval_dfdp(0.0, y_at, pidx[p], out.data() + static_cast<size_t>(p) * ns);
            }
        } else if (dual_dfdp()) {
            result.sens_dfdp_source = kAutomaticDifferentiation;
        } else {
            dfdp_tied = false;
            std::fill(out.begin(), out.end(), 0.0);
            // Finite differences in the parameter, at the fixed steady state:
            // ∂f/∂p[:,p] = (f(y; p+h) − f(y; p)) / h. sync_params() re-derives
            // constant-expression parameters after each write, so a rate law stored
            // as a derived `_rateLaw{N}` picks up the chain rule (issue #2).
            //
            // Two probes, and each component takes the one that answered (issue
            // #123). The relative step is the derivative-preserving one, but where
            // p's own term is a small fraction of the f_i it sits in, it moves f_i by
            // less than f_i's own roundoff and the quotient is noise; those
            // components take the wide (pre-#76 absolute) probe instead, which
            // carries a secant error but not a fabricated one. Every entry is
            // therefore one of the two quotients this file already knew how to
            // compute — the rule chooses between them, it does not invent a third.
            result.sens_dfdp_source = "finite-difference";
            rhs.sync_params();
            rhs.eval(0.0, y_at, f0.data());

            std::vector<double> term_scale;
            rhs_term_scale(J_at, y_at, ns, term_scale);
            std::vector<double> f_wide(ns);

            for (int p = 0; p < np; ++p) {
                int pi = pidx[p];
                double pval = params[pi].value;
                double p_plus = 0.0;
                const double h = fd_probe(pval, param_fd_step(pval), &p_plus);

                // Perturb parameter, holding it against re-derivation so a probe of a
                // derived parameter is not immediately undone.
                const_cast<std::vector<Parameter> &>(params)[pi].value = p_plus;
                rhs.sync_params(pi);
                rhs.eval(0.0, y_at, f1.data());

                // Restore parameter
                const_cast<std::vector<Parameter> &>(params)[pi].value = pval;
                rhs.sync_params(pi);

                double *col = out.data() + static_cast<size_t>(p) * ns;
                for (int i = 0; i < ns; ++i) {
                    col[i] = (f1[i] - f0[i]) / h;
                }

                // The wide probe, for the components the narrow one could not
                // resolve. Skipped entirely when the two steps coincide (|p| >= 1),
                // which is where it would cost an RHS evaluation for nothing.
                const double h_wide_req = param_fd_wide_step(pval);
                if (h_wide_req <= param_fd_step(pval)) {
                    continue;
                }
                double p_wide = 0.0;
                const double h_wide = fd_probe(pval, h_wide_req, &p_wide);
                const_cast<std::vector<Parameter> &>(params)[pi].value = p_wide;
                rhs.sync_params(pi);
                rhs.eval(0.0, y_at, f_wide.data());
                const_cast<std::vector<Parameter> &>(params)[pi].value = pval;
                rhs.sync_params(pi);

                for (int i = 0; i < ns; ++i) {
                    if (param_fd_widen(f1[i] - f0[i], f0[i], term_scale[i])) {
                        col[i] = (f_wide[i] - f0[i]) / h_wide;
                    }
                }
            }
        }
    };
    std::vector<double> dfdp;
    fill_dfdp(y_ss, J.data(), dfdp);

    // Step 3: Solve J * sens[:,p] = -dfdp[:,p] for each parameter.
    //
    // If conservation laws are present, J is singular (rank-deficient).
    // Use reduced-space solve: extract independent rows/cols from J and df/dp,
    // solve the reduced system, then reconstruct dependent species from
    // conservation constraints (their sensitivity follows from the chain rule).

    const auto &all_laws = model.conservation_laws();

    result.sensitivity.resize(ns * np, 0.0);
    result.sens_param_names = param_names;
    result.n_sens_params = np;

    // Issue #995: what ss_measure_root needs to solve the columns again.
    SsColumnSystem column_system;
    column_system.fill_dfdp = fill_dfdp;
    column_system.model = &model;
    column_system.start = &start_state;
    column_system.held = held_state;
    column_system.hold_failed = hold_failed;
    column_system.horizon = horizon;
    result.sens_mask_held_species = -1;
    result.sens_mask_reader_species = -1;
    for (int p = 0; p < np; ++p) {
        column_system.param_values.push_back(params[static_cast<size_t>(pidx[p])].value);
    }

    // A `$`-fixed species is no unknown of the columns (issue #961): its row of J
    // is 0, and solved for as one it made the solve singular, in a model with no
    // law and no mask (the full solve below) as beside a law, among whose
    // independents ss_unknown_species kept it until #2198. The columns were
    // refused as "dY_ss/dp does not exist".
    if (ss_restricts(model, all_laws, sub)) {
        // Reduced-space sensitivity solve.
        //
        // `solve_idx` is the unknown set: ss_unknown_species' (the
        // conservation-law independents, narrowed to the species the mask kept,
        // issue #74) without the `fixed` ones. A model with no law lands here
        // too, masked or with a fixed species, with every law loop below a
        // no-op — one code path for "some species are not unknowns", mirroring
        // solve_by_newton. A fixed species' row is the seed of a parameter that
        // sets it (set_by_a_parameter, below) and 0 for any other, not NaN: it
        // is the mask, not fixedness, that means "no answer".
        //
        // Issue #995: a law that holds a masked-out species is not an equation
        // of the species the mask kept. Such a species is taken out of the
        // laws by one of them, which is dropped, and the species that law was
        // solved for is an unknown, with its own equation. See
        // ss_kept_species_system. Without a mask, or where no law holds a
        // masked species, `cl` is the model's laws and `solve_idx` the unknowns
        // as they come here.
        ConservationLaws cl;
        std::vector<int> solve_idx;
        std::vector<int> unknowns = ss_unknown_species(model, all_laws, sub);
        ss_kept_species_system(model, all_laws, sub, unknowns, cl, solve_idx);
        // Issue #995: a species the mask left out, that no law gives, is held
        // where the solve left it. That is its part in the derivative only
        // where no equation the columns are solved on reads it: `A <-> M` with
        // M left out and A kept has dA*/dkf = −4/9 where A with M held gives
        // −2/3. Which species is read, and by whose equation, goes on the
        // result, and the request is refused by it.
        if (sub.masked) {
            const auto &all_species = model.species();
            for (const int e : sub.excluded) {
                if (all_species[static_cast<size_t>(e)].fixed) {
                    continue; // a boundary condition is the constant it is held as
                }
                bool given_by_a_law = false;
                for (int k = 0; k < cl.n_laws; ++k) {
                    given_by_a_law = given_by_a_law || cl.dependent[k] == e;
                }
                if (given_by_a_law) {
                    continue;
                }
                const double *read_by = J.data() + static_cast<size_t>(e) * ns;
                for (const int r : solve_idx) {
                    if (read_by[r] != 0.0) {
                        result.sens_mask_held_species = e;
                        result.sens_mask_reader_species = r;
                        break;
                    }
                }
                if (result.sens_mask_held_species >= 0) {
                    break;
                }
            }
        }
        ss_move_off_trace_dependents(cl, solve_idx, model, sub, y_ss);
        // No unknown may be left: every species fixed, left out by the mask, or
        // given by a law of its own (X in `$S + X -> $S + X`). Then nothing the
        // columns are solved for moves, and each row is a seed or follows from
        // a total, with no system to solve (solve_columns). They were NaN, and
        // refused as singular where dS/dS0 = 1 (issue #961).
        const int n_ind = static_cast<int>(solve_idx.size());

        // Issue #704: a conserved total is set by the state the solve starts
        // from, T_k = Σ_i L[k,i]·x_i(0), so it moves with a parameter that sets
        // an initial amount: dT_k/dp = Σ_i L[k,i]·∂x_i(0)/∂p. The reduction
        // held it fixed, which left the column of such a parameter at 0, or at
        // the fixed-total partial where the parameter is in a rate law too
        // (0.1875 for 0.9375, and the wrong sign on the other species).
        //
        // `moved[k][p]` is ∂y_dep_k/∂p with the unknowns held: what the
        // reconstruction gives its dependent when the total alone moves. A
        // law's dependent is in no other law (L[:, dependent] is the identity,
        // see detect_conservation_laws), so that is dT_k/dp over its own
        // coefficient. It forces the unknowns through ∂f/∂y_dep, and is added
        // back to the dependent below.
        //
        // A law that has a species the mask left out, and that does not
        // reconstruct it, is not among these (issue #995): that species is
        // held where the integration left it, and what the law says of the
        // others is theirs to say, through their own equations. For S + E <->
        // ES -> E + P with P masked out, S and ES end at 0 whatever S0 is, and
        // their equations give that. (Where the masked species is the law's
        // dependent it is reconstructed from the total, which moves.) Row
        // reduction leaves 1e-17 on species the law does not hold.
        std::vector<double> dT(static_cast<size_t>(cl.n_laws) * np, 0.0);
        std::vector<double> moved(static_cast<size_t>(cl.n_laws) * np, 0.0);
        bool totals_move = false;
        for (int k = 0; k < cl.n_laws; ++k) {
            const int dep = cl.dependent[k];
            const double cd = cl.coefficients[k][dep];
            for (int p = 0; p < np; ++p) {
                double total = 0.0;
                for (int i = 0; i < ns; ++i) {
                    total += cl.coefficients[k][i] * dx0[static_cast<size_t>(i) * np + p];
                }
                dT[static_cast<size_t>(k) * np + p] = total;
                if (std::abs(cd) < 1e-15) {
                    continue; // degenerate: reconstruct_full skips it too
                }
                moved[static_cast<size_t>(k) * np + p] = total / cd;
                totals_move = totals_move || total != 0.0;
            }
        }
        // A fixed species is no unknown and is in no law, and stays where it
        // started: where a parameter sets that, `$A() A0`, its row is the
        // seed, and it forces the unknowns through ∂f/∂x_fixed. Both were
        // left at 0: dX*/dA0 = 0 for kp/kd = 2 in `$A -> $A + X`, `X ->`.
        std::vector<int> set_by_a_parameter;
        for (int i = 0; i < ns; ++i) {
            if (!model.species()[static_cast<size_t>(i)].fixed) {
                continue;
            }
            for (int p = 0; p < np; ++p) {
                if (dx0[static_cast<size_t>(i) * np + p] != 0.0) {
                    set_by_a_parameter.push_back(i);
                    break;
                }
            }
        }

        // The rows of column p that are given once the unknowns' are in `sens`:
        // a fixed species a parameter sets is its seed, and each law's dependent
        // follows from its law.
        const auto fill_given_rows = [&](std::vector<double> &sens, int p) {
            for (const int i : set_by_a_parameter) {
                sens[static_cast<size_t>(i) * np + p] = dx0[static_cast<size_t>(i) * np + p];
            }

            // Reconstruct dependent species sensitivity from conservation:
            // Σ L[k,i] * dy_i/dp = dT_k/dp →
            // dy_dep/dp = (dT_k/dp - Σ_{i≠dep} L[k,i] * dy_i/dp) / L[k,dep]
            // (issue #704: the total's own derivative used to be taken as 0).
            for (int k = 0; k < cl.n_laws; ++k) {
                int dep = cl.dependent[k];
                double cd = cl.coefficients[k][dep];
                if (std::abs(cd) < 1e-15)
                    continue;
                double s = 0.0;
                for (int i = 0; i < ns; ++i)
                    if (i != dep)
                        s += cl.coefficients[k][i] * sens[i * np + p];
                // Written as it was where the total does not move, so that such
                // a column is the same to the last bit, the sign of a 0 included.
                const double moved_total = dT[static_cast<size_t>(k) * np + p];
                sens[dep * np + p] = moved_total != 0.0 ? (moved_total - s) / cd : -s / cd;
            }
        };

        // The columns from a Jacobian `Jm`, into `sens` (species-major, ns×np),
        // and the pivot ratio of its factorization into `rcond` where that is
        // not null. A function of the matrix so that issue #1002's check can
        // solve them again with another (ss_confirm_differenced_columns).
        const auto solve_columns = [&](const double *Jm, std::vector<double> &sens, double *rcond) {
            if (n_ind == 0) {
                // No system: every row is given (see n_ind above).
                if (rcond != nullptr) {
                    *rcond = 1.0;
                }
                for (int p = 0; p < np; ++p) {
                    fill_given_rows(sens, p);
                }
                return;
            }
            // The reduced Jacobian (n_ind × n_ind), projected through the
            // conservation-law reconstruction — see ss_reduce_jacobian, which the
            // stability certificate shares.
            std::vector<double> J_red;
            ss_reduce_jacobian(Jm, ns, cl, solve_idx, J_red);

            // Build reduced df/dp
            std::vector<double> dfdp_red(n_ind * np, 0.0);
            for (int p = 0; p < np; ++p)
                for (int i = 0; i < n_ind; ++i)
                    dfdp_red[p * n_ind + i] = dfdp[p * ns + solve_idx[i]];

            if (totals_move) {
                for (int p = 0; p < np; ++p) {
                    for (int k = 0; k < cl.n_laws; ++k) {
                        const double m = moved[static_cast<size_t>(k) * np + p];
                        if (m == 0.0) {
                            continue;
                        }
                        const double *Jcol_dep = Jm + static_cast<size_t>(cl.dependent[k]) * ns;
                        for (int i = 0; i < n_ind; ++i) {
                            dfdp_red[p * n_ind + i] += Jcol_dep[solve_idx[i]] * m;
                        }
                    }
                }
            }
            for (const int i : set_by_a_parameter) {
                for (int p = 0; p < np; ++p) {
                    const double seed = dx0[static_cast<size_t>(i) * np + p];
                    if (seed == 0.0) {
                        continue;
                    }
                    const double *Jcol = Jm + static_cast<size_t>(i) * ns;
                    for (int r = 0; r < n_ind; ++r) {
                        dfdp_red[p * n_ind + r] += Jcol[solve_idx[r]] * seed;
                    }
                }
            }

            // Solve J_red * sens_ind = -dfdp_red using SUNDIALS with RAII guards.
            //
            // ONE factorization for all np right-hand sides. The loop used to re-copy
            // J_red into A and re-run SUNLinSolSetup on every parameter, paying np
            // dense n_ind³ LU factorizations of the SAME matrix — on a 1276-wide
            // reduced system that is the dominant cost of the whole assembly. Dense
            // LU solve does not modify the stored factors, so hoisting is a pure win.
            SunContextGuard ctx;
            SUNMatrixGuard A_guard(SUNDenseMatrix(n_ind, n_ind, ctx));
            NVectorGuard bv(N_VNew_Serial(n_ind, ctx));
            NVectorGuard xv(N_VNew_Serial(n_ind, ctx));
            SUNLinSolGuard LS_guard(ss_make_dense_linsol(xv, A_guard, ctx, model, n_ind));

            sunrealtype *A_data = SUNDenseMatrix_Data(A_guard);
            std::memcpy(A_data, J_red.data(), static_cast<size_t>(n_ind) * n_ind * sizeof(double));
            // A zero pivot stops the factorization where it is and leaves the rest
            // of the pivot array unset, and a solve through it reads and writes
            // wherever those entries point: MODEL1601050000 (2,047 species)
            // faulted there. There is no solution to report, so the columns are
            // NaN, which the caller refuses as it did the non-finite values such a
            // solve returned when it returned.
            const bool factored = SUNLinSolSetup(LS_guard, A_guard) == 0;
            if (rcond != nullptr) {
                *rcond = factored ? lu_diag_rcond(A_data, n_ind) : 0.0;
            }

            for (int p = 0; p < np; ++p) {
                double *b_data = N_VGetArrayPointer(bv);
                for (int i = 0; i < n_ind; ++i)
                    b_data[i] = -dfdp_red[p * n_ind + i];
                double *x_data = N_VGetArrayPointer(xv);
                if (factored) {
                    SUNLinSolSolve(LS_guard, A_guard, xv, bv, 0.0);
                } else {
                    std::fill(x_data, x_data + n_ind, std::numeric_limits<double>::quiet_NaN());
                }

                // Fill the solved species' sensitivity
                for (int i = 0; i < n_ind; ++i)
                    sens[solve_idx[i] * np + p] = x_data[i];
                fill_given_rows(sens, p);
            }
        };
        solve_columns(J.data(), result.sensitivity, &result.sens_jacobian_rcond);
        ss_confirm_differenced_columns(rhs, result, J.data(), ns, np, sub, solve_columns);
        ss_confirm_dual_sides(rhs, result, J.data(), dfdp, pidx, ns, np, sub,
                              column_system.param_values, jacobian_tied, dfdp_tied, solve_columns);
        ss_refuse_where_the_side_decides(model, rhs, result, J.data(), dfdp, pidx, sub,
                                         want_analytical, column_system, solve_columns);

        // Issue #995: whether this was an isolated root, and the state on it,
        // asked of the same system. The totals and the fixed species force the
        // unknowns at the corrected state as they did above, through its
        // Jacobian.
        column_system.laws = &cl;
        column_system.unknowns = &solve_idx;
        column_system.forcing = [&](const double *J_at, int r, int p) {
            double add = 0.0;
            if (totals_move) {
                for (int k = 0; k < cl.n_laws; ++k) {
                    const double m = moved[static_cast<size_t>(k) * np + p];
                    if (m != 0.0) {
                        add += J_at[static_cast<size_t>(cl.dependent[k]) * ns +
                                    solve_idx[static_cast<size_t>(r)]] *
                               m;
                    }
                }
            }
            for (const int i : set_by_a_parameter) {
                const double seed = dx0[static_cast<size_t>(i) * np + p];
                if (seed != 0.0) {
                    add += J_at[static_cast<size_t>(i) * ns + solve_idx[static_cast<size_t>(r)]] *
                           seed;
                }
            }
            return add;
        };
        ss_measure_root(rhs, result, J.data(), ns, np, column_system, sub, want_analytical);
        ss_refuse_off_a_corner(model, result, pidx, sub);

        // A masked-out species was held fixed above, which is what made the
        // system solvable — but "held fixed" is not a gradient. Its row read 0
        // through the dependent reconstruction (correct: the law sees it as a
        // constant) and is overwritten with NaN now that the reconstruction is
        // done, because a species with no steady value has no ∂x*/∂p to report.
        for (int i : sub.excluded) {
            for (int p = 0; p < np; ++p)
                result.sensitivity[static_cast<size_t>(i) * np + p] =
                    std::numeric_limits<double>::quiet_NaN();
        }

        // RAII guards handle cleanup
    } else {
        // Full-space solve (no conservation laws, still using RAII guards)
        const auto solve_columns = [&](const double *Jm, std::vector<double> &sens, double *rcond) {
            SunContextGuard ctx;
            SUNMatrixGuard A_guard(SUNDenseMatrix(ns, ns, ctx));
            sunrealtype *A_data = SUNDenseMatrix_Data(A_guard);
            std::memcpy(A_data, Jm, ns * ns * sizeof(double));

            NVectorGuard b(N_VNew_Serial(ns, ctx));
            NVectorGuard x(N_VNew_Serial(ns, ctx));
            SUNLinSolGuard LS_guard(ss_make_dense_linsol(x, A_guard, ctx, model, ns));
            // One factorization, np solves — see the note on the reduced branch,
            // and on a factorization that stops at a zero pivot.
            const bool factored = SUNLinSolSetup(LS_guard, A_guard) == 0;
            if (rcond != nullptr) {
                *rcond = factored ? lu_diag_rcond(A_data, ns) : 0.0;
            }

            for (int p = 0; p < np; ++p) {
                double *b_data = N_VGetArrayPointer(b);
                for (int i = 0; i < ns; ++i)
                    b_data[i] = -dfdp[p * ns + i];
                double *x_data = N_VGetArrayPointer(x);
                if (factored) {
                    SUNLinSolSolve(LS_guard, A_guard, x, b, 0.0);
                } else {
                    std::fill(x_data, x_data + ns, std::numeric_limits<double>::quiet_NaN());
                }
                for (int i = 0; i < ns; ++i)
                    sens[i * np + p] = x_data[i];
            }
        };
        solve_columns(J.data(), result.sensitivity, &result.sens_jacobian_rcond);
        ss_confirm_differenced_columns(rhs, result, J.data(), ns, np, sub, solve_columns);
        ss_confirm_dual_sides(rhs, result, J.data(), dfdp, pidx, ns, np, sub,
                              column_system.param_values, jacobian_tied, dfdp_tied, solve_columns);
        ss_refuse_where_the_side_decides(model, rhs, result, J.data(), dfdp, pidx, sub,
                                         want_analytical, column_system, solve_columns);

        // Issue #995: whether this was an isolated root, and the state on it.
        std::vector<int> every_species(static_cast<size_t>(ns));
        for (int i = 0; i < ns; ++i) {
            every_species[static_cast<size_t>(i)] = i;
        }
        column_system.laws = &all_laws;
        column_system.unknowns = &every_species;
        column_system.forcing = [](const double *, int, int) { return 0.0; };
        ss_measure_root(rhs, result, J.data(), ns, np, column_system, sub, want_analytical);
        ss_refuse_off_a_corner(model, result, pidx, sub);

        // RAII guards handle cleanup
    }
}

// ---------------------------------------------------------------------------
// Steady-state OUTPUT sensitivities (GH #12)
// ---------------------------------------------------------------------------
//
// Project the species sensitivity dY_ss/dp (from compute_ss_sensitivity) onto
// the model's observables and global functions, so a gradient consumer can read
// d(observable)/dp and d(function)/dp directly instead of re-deriving the output
// Jacobian:
//
//   d(obs_j)/dp  = Σ_i (∂obs_j/∂x_i)·dY_ss_i/dp                (exact; linear groups)
//   d(func_m)/dp = Σ_i (∂func_m/∂x_i)·dY_ss_i/dp + ∂func_m/∂p
//
// Observables are Σ factor·x, so ∂obs/∂x is exactly the group factor and the
// observable projection is exact.
//
// The function total derivative comes from the compiled chain rule,
// `bngsim_codegen_output_sens` (GH #198, issue #75): the evaluator the CVODES
// forward-sensitivity path uses, handed the solved dY_ss/dp columns. Both terms
// are closed form, in the same artifact as the RHS, so value and derivative
// cannot diverge.
//
// A row it does not answer has no derivative here, and is left NaN (issue
// #1002). That is a function the analysis declines (written NaN: an if()
// conditional, a max(), an abs(), and the others its per-function reason
// names), one it leaves outside the user-function closure (left untouched: the
// auto-generated _rateLawN), every row of an artifact with no evaluator, and a
// supported function that reads a species with no row. Until #1002 these rows
// were differenced, at a step of 1.5e-8 of the state's largest concentration in
// each species and √eps of each parameter. Beside a species at 1e8 that step is
// 1.5 in a species at 0: `abs(X)*abs(X)/(K^2 + X^2) + G` at X* = 0 with
// K = 1.05 read 2.13 for a derivative of 0, and no comparison of steps can
// catch it, since its secants at the step and at half of it are the same. An
// if() of a parameter at 0 was differenced across its jump (1.1e7 for 0 in the
// corpus). After a run, output_sensitivities refuses such a function by name,
// and the Python layer refuses it here the same way, with the analysis' reason.
//
// A row is NaN where an input is, too: a species mask= leaves out, and a rule
// target (whose row the Python layer fills from its rule afterwards), have NaN
// rows. Which such species a row reads is recorded, for the refusal to name
// (function_sens_missing_species): each species with no row is stepped, and a
// function whose value moves reads it. No quotient of the step is returned. A
// solve with no such species steps nothing.
//
// Getting the symbol here at all took a Python-side re-prep: it is emitted only
// when the model carries `_want_output_sens`, which Simulator.__init__ set from its
// CONSTRUCTOR sensitivity_params, while steady_state() takes its own
// sensitivity_params as a METHOD argument. Simulator._prepare_output_sens_codegen()
// now runs the GH #205 dance (set the flag, drop a plain-RHS artifact that would
// shadow the sensitivity one, regenerate, restore on failure) for both entry
// points; without it the ordinary
// `Simulator(m, method="ode").steady_state(sensitivity_params=[...])` call lands
// here with no symbol to call.
//
// Precondition: result.sensitivity is populated and the model species are set to
// the steady state. The model is left evaluated at the steady state with the
// original parameter values on return.
static void compute_ss_output_sensitivity(NetworkModel &model, SteadyStateRhs &rhs,
                                          SteadyStateResult &result,
                                          const std::vector<std::string> &param_names) {
    const int ns = model.n_species();
    const int np = static_cast<int>(param_names.size());
    const int n_obs = model.n_observables();
    const int n_func = model.n_functions();
    if (np == 0 || result.sensitivity.empty()) {
        return;
    }

    result.observable_names = model.observable_names();
    result.function_names = model.function_names();

    const double *y_ss = result.concentrations.data();

    // ── Observables: exact linear projection through the group factors ────────
    // obs_j = Σ_{(i,f) ∈ group_j} f·v_i·x_i  ⇒  d(obs_j)/dp = Σ f·v_i·dY_ss_i/dp,
    // where v_i is the amount-valued volume factor (issue #119).
    //
    // v_i is NOT cosmetic and NOT 1 in general. update_observables() — the single
    // site defining what an observable's VALUE is — multiplies an amount-valued
    // species (SBML hasOnlySubstanceUnits="true", GH #75-SBML) by its
    // volume_factor, because such a symbol denotes the species's amount rather
    // than the stored concentration. A derivative that omits it is not the
    // derivative of the value the same result reports: it is off by the
    // compartment volume, and inversely proportional to a quantity the true answer
    // does not depend on at all. The CVODES path (obs_sens_terms) and the compiled
    // emitter (_emit_obs_sens_lines) both already fold it in, so this site was the
    // lone dissenter — and within one SteadyStateResult its `expression:` rows
    // were right (both of their paths carry the factor) while `observable:` rows
    // were wrong.
    //
    // v_i = 1 for every .net model (amount_valued is SBML-only), for V_c = 1, and
    // for hOSU=false, so this is a no-op everywhere it was previously correct.
    if (n_obs > 0) {
        result.observable_sensitivity.assign(static_cast<size_t>(n_obs) * np, 0.0);
        const auto &observables = model.observables();
        const auto &species_list = model.species();
        for (int j = 0; j < n_obs; ++j) {
            double *out = result.observable_sensitivity.data() + static_cast<size_t>(j) * np;
            for (const auto &entry : observables[j].entries) {
                const int i = entry.species_index - 1; // group entries are 1-based
                if (i < 0 || i >= ns) {
                    continue;
                }
                const auto &sp = species_list[i];
                const double weight =
                    sp.amount_valued ? entry.factor * sp.volume_factor : entry.factor;
                const double *dxi = result.sensitivity.data() + static_cast<size_t>(i) * np;
                for (int p = 0; p < np; ++p) {
                    out[p] += weight * dxi[p];
                }
                // Issue #170 stage 3: `weight` is not constant in every parameter.
                // When the amount conversion above reads a *writable* compartment
                // size, that size is the coefficient, so its own column carries a
                // direct ∂weight/∂V·x_i on top of the chain rule — the observable's
                // units move with the volume. Same term the CVODES path and the
                // compiled emitter add; this site is the third of the three, and
                // keeping them together is what stopped the #119 divergence above.
                if (sp.amount_valued && sp.volume_param_idx0 >= 0) {
                    const std::string &vname =
                        model.parameters()[static_cast<std::size_t>(sp.volume_param_idx0)].name;
                    for (int p = 0; p < np; ++p) {
                        if (param_names[static_cast<std::size_t>(p)] == vname) {
                            out[p] += entry.factor * y_ss[i];
                        }
                    }
                }
            }
        }
    }

    // ── Functions: the compiled chain rule, and no derivative where it has none ──
    if (n_func > 0) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        // NaN until the compiled evaluator answers the row (issue #1002).
        result.function_sensitivity.assign(static_cast<size_t>(n_func) * np, nan);
        result.function_sens_missing_species.assign(static_cast<size_t>(n_func), -1);

        // param_names[p] was validated to exist by compute_ss_sensitivity, which
        // throws on an unknown name — so a -1 here cannot happen on the live path.
        // It is still checked below rather than asserted: the compiled evaluator
        // is not called with one, and every row stays NaN.
        const auto &params = model.parameters();
        std::vector<int> pidx(np, -1);
        for (int p = 0; p < np; ++p) {
            for (size_t k = 0; k < params.size(); ++k) {
                if (params[k].name == param_names[p]) {
                    pidx[p] = static_cast<int>(k);
                    break;
                }
            }
        }

        // Which function rows the compiled evaluator answered. None, until it
        // says otherwise.
        std::vector<uint8_t> answered(n_func, 0);

        if (rhs.has_analytical_output_sens() &&
            std::all_of(pidx.begin(), pidx.end(), [](int i) { return i >= 0; })) {
            rhs.sync_params();

            // The ABI wants one contiguous n_species column per sensitivity
            // direction; result.sensitivity is species-major (sensitivity[i*np+p]),
            // so transpose it into np columns. plist carries the differentiated
            // parameter index for each — every column here is a parameter column
            // (the >= n_params sentinel marks an IC column, which the steady-state
            // path does not compute).
            std::vector<double> sens_cols(static_cast<size_t>(np) * ns);
            std::vector<const double *> col_ptrs(np);
            for (int p = 0; p < np; ++p) {
                double *col = sens_cols.data() + static_cast<size_t>(p) * ns;
                for (int i = 0; i < ns; ++i) {
                    col[i] = result.sensitivity[static_cast<size_t>(i) * np + p];
                }
                col_ptrs[p] = col;
            }

            // NaN pre-fill is the detector: the emitter writes NaN for a function
            // it declined and leaves one outside the user closure untouched, so a
            // finite value is exactly "the compiled evaluator answered this row".
            std::vector<double> fs(static_cast<size_t>(np) * n_func, nan);
            rhs.eval_output_sens(0.0, y_ss, col_ptrs.data(), pidx.data(), np,
                                 /*obs_sens_out=*/nullptr, fs.data());
            result.sens_output_evaluated = true;

            for (int m = 0; m < n_func; ++m) {
                bool row_ok = true;
                for (int p = 0; p < np && row_ok; ++p) {
                    row_ok = std::isfinite(fs[static_cast<size_t>(p) * n_func + m]);
                }
                if (!row_ok) {
                    continue; // left NaN
                }
                for (int p = 0; p < np; ++p) {
                    result.function_sensitivity[static_cast<size_t>(m) * np + p] =
                        fs[static_cast<size_t>(p) * n_func + m];
                }
                answered[m] = 1;
            }
        }

        // Issue #1330: a row the compiled chain rule leaves, or every row of
        // a model with none, by dual numbers: each function's derivative along
        // the solved column dY_ss/dp with the parameter itself moving, which
        // is d(func)/dp, state chain and explicit term at once. A species with
        // no row (NaN) gives NaN to whatever reads it, as above. Where the
        // state sits on a function's change of branch (dual.hpp), the row is
        // taken from each side, and left NaN where the sides differ.
        // An internal `__bngsim_` function (a legacy .net Sat/Hill law's
        // rewrite, issue #2239) is a row no result returns, and the compiled
        // evaluator leaves it outside the user-function closure: left
        // unanswered, it calls neither for this pass nor for the scan for
        // species with no row below.
        const auto any_unanswered = [&]() {
            for (int m = 0; m < n_func; ++m) {
                if (!answered[m] &&
                    !is_internal_name(result.function_names[static_cast<size_t>(m)])) {
                    return true;
                }
            }
            return false;
        };
        result.function_sens_tied.assign(static_cast<size_t>(n_func), 0);
        std::vector<uint8_t> by_dual(n_func, 0);
        if (any_unanswered() &&
            std::all_of(pidx.begin(), pidx.end(), [](int i) { return i >= 0; })) {
            const auto columns = [&](DualTie tie, bool *tied, std::vector<double> &out) {
                out.assign(static_cast<size_t>(np) * n_func, nan);
                std::vector<double> dconc(static_cast<size_t>(ns));
                bool any = false;
                for (int p = 0; p < np; ++p) {
                    for (int i = 0; i < ns; ++i) {
                        dconc[static_cast<size_t>(i)] =
                            result.sensitivity[static_cast<size_t>(i) * np + p];
                    }
                    bool met = false;
                    if (!model.dual_function_derivatives(
                            0.0, y_ss, dconc.data(), pidx[p],
                            out.data() + static_cast<size_t>(p) * n_func, tie, &met)) {
                        return false;
                    }
                    any = any || met;
                }
                if (tied != nullptr) {
                    *tied = any;
                }
                return true;
            };
            std::vector<double> dual_rows; // [p*n_func + m]
            bool tied = false;
            if (columns(DualTie::Value, &tied, dual_rows)) {
                std::vector<double> above, below;
                const bool sides = tied && columns(DualTie::Above, nullptr, above) &&
                                   columns(DualTie::Below, nullptr, below);
                for (int m = 0; m < n_func; ++m) {
                    if (answered[m]) {
                        continue;
                    }
                    bool row_ok = true;
                    bool row_tied = false;
                    for (int p = 0; p < np && row_ok; ++p) {
                        const size_t k = static_cast<size_t>(p) * n_func + m;
                        const double v = dual_rows[k];
                        row_ok = std::isfinite(v);
                        if (row_ok && tied) {
                            for (const std::vector<double> *side : {&above, &below}) {
                                const double w = sides ? (*side)[k] : nan;
                                if (!(std::abs(w - v) <=
                                      kDualSidesAgree * std::max(std::abs(v), std::abs(w)))) {
                                    row_tied = true;
                                }
                            }
                        }
                    }
                    if (row_ok && row_tied) {
                        result.function_sens_tied[static_cast<size_t>(m)] = 1;
                        continue;
                    }
                    if (!row_ok) {
                        continue;
                    }
                    for (int p = 0; p < np; ++p) {
                        result.function_sensitivity[static_cast<size_t>(m) * np + p] =
                            dual_rows[static_cast<size_t>(p) * n_func + m];
                    }
                    answered[m] = 1;
                    by_dual[m] = 1;
                }
            }
        }

        // Counted over the rows a result returns: an auto-generated _rateLawN
        // is not among them, and the evaluator does not differentiate one
        // outside the user-function closure. Nor is an internal `__bngsim_`
        // function (issue #2239): the .net Hill rewrite's row, answered by
        // dual numbers, had labelled a steady state whose returned rows the
        // compiled chain rule answered whole as
        // "codegen+automatic-differentiation".
        int n_returned = 0;
        int n_returned_answered = 0;
        int n_returned_by_dual = 0;
        for (int m = 0; m < n_func; ++m) {
            if (is_user_function(result.function_names[static_cast<size_t>(m)])) {
                ++n_returned;
                n_returned_answered += answered[m];
                n_returned_by_dual += by_dual[m];
            }
        }
        result.sens_output_source =
            n_returned == 0 ? ""
            : n_returned_answered == n_returned
                ? (n_returned_by_dual == 0            ? "codegen"
                   : n_returned_by_dual == n_returned ? kAutomaticDifferentiation
                                                      : "codegen+automatic-differentiation")
            : n_returned_answered == 0 ? "none"
                                       : "partial";

        // The species with no row that each row left NaN reads, for the refusal
        // to name. A function whose own value is not finite reads as moved by
        // every step (NaN is no value it can equal), and its row is NaN for its
        // value, not for a missing row. Only which values move is read here,
        // so the parameters need not be derived again for it.
        std::vector<int> rowless;
        if (any_unanswered()) {
            for (int i = 0; i < ns; ++i) {
                const double *dxi = result.sensitivity.data() + static_cast<size_t>(i) * np;
                if (!std::all_of(dxi, dxi + np, [](double v) { return std::isfinite(v); })) {
                    rowless.push_back(i);
                }
            }
        }
        if (!rowless.empty()) {
            model.update_observables(y_ss);
            model.evaluate_functions(0.0);
            const std::vector<double> f0(model.function_value_cache());
            const double y_scale = state_probe_scale(y_ss, ns, result.excluded_species);
            std::vector<double> y_pert(ns);
            for (const int i : rowless) {
                std::memcpy(y_pert.data(), y_ss, ns * sizeof(double));
                fd_probe(y_ss[i], state_fd_step(y_ss[i], y_scale), &y_pert[i]);
                model.update_observables(y_pert.data());
                model.evaluate_functions(0.0);
                const std::vector<double> &f1 = model.function_value_cache();
                for (int m = 0; m < n_func; ++m) {
                    if (!answered[m] && result.function_sens_missing_species[m] < 0 &&
                        std::isfinite(f0[m]) && f1[m] != f0[m]) {
                        result.function_sens_missing_species[m] = i;
                    }
                }
            }
        }
        // Leave the model evaluated at the steady state with original parameters.
        model.update_observables(y_ss);
        model.evaluate_functions(0.0);
    }
}

// The polish a march that stalls short of its root is given (find_steady_state):
// its iterations, and the furthest from the root, in tolerances, it is tried
// at. Further, the step is not a step's worth: from 6e7 tolerances out the
// polish took BIOMD0000000407 to the root a run reaches by 1e8, where a run of
// the max_time asked, 1e6, is still moving.
static constexpr int kPolishIters = 10;
static constexpr double kPolishFurthest = 1e3;

// The longest the runs are taken on for, max_time being longer: the default
// max_time. Taken on for 1e10, the runs from egfr_net's steady state took 228
// s, and integrated their own error along directions nothing restores past
// tolerance.
static constexpr double kRunHorizonMost = 1e6;

// The runs' step budget, in max_steps: integrated at a hundredth of the
// criterion's tolerances, the run from BIOMD0000000211 needed more than its
// 20,000 steps to reach 1e6, and at a thousandth MODEL1510230005's more than
// 200,000.
static constexpr long kRunSteps = 50;

// The tightest rtol the runs are integrated at, a caller's rtol being tight:
// asked for 1e-12, the runs at 1e-14 and 1e-15 could not be taken to their
// time, and Kocieniewski_2012 was refused after 10.7 s where main took 0.03.
static constexpr double kRunRtolLeast = 1e-13;

// The least move, in tolerances, that a run that does not halve it at a tenth
// of the tolerances takes for a drift (ss_continued_run).
static constexpr double kDriftAtLeast = 10.0;

// The share of the largest species below which a run() counts a species as
// rounding and holds it as though it were at that share (issue #1420): the
// Python layer's Simulator._ATOL_SCALE_RELEVANT, which a test pins this to.
static constexpr double kStartScaleShare = 1e-6;

// Each species' scale at the state the solve starts from, the one rtol of
// which the run test's atol is no coarser than (issue #1895): run()'s
// per-species rule for a scalar atol from the same start (issue #1420,
// Simulator._atol_from_scale). Its own magnitude, and for one below the floor
// the floor: the smallest magnitude a species not $-fixed starts at, but not
// under kStartScaleShare of the largest of them. A species below the floor
// keeps its own magnitude where `rtol` of it is more than double precision
// resolves beside the largest (issue #1439). Where no species not $-fixed
// starts above 0, the floor is derive_atol's own, as it is there: the
// smallest magnitude any species starts at, a $-fixed one too, but not above
// 1, and 1 where every species starts at 0; and no species keeps a magnitude
// below it. A $Src at 1.32e-13 feeding species that all start at 0 holds them
// to rtol of 1.32e-13. With no scale read there, the run test's run kept a
// coarse atol, and passed a root of f with S at -7.1e-14 and P at -1.05e-14,
// from which run() fails. The default atol is finer than rtol times this
// (_steady_state_atol takes a share of machine epsilon, the same fallback,
// and at most 1e-8), so its runs are never capped by the start's scale (a
// species the state holds below zero can be, by its own; see
// ss_continued_run_once). A value that is not finite counts as 0, as it does
// there.
static std::vector<double> ss_scales_of(const NetworkModel &model, const double *values,
                                        double rtol) {
    const int ns = model.n_species();
    std::vector<double> scales(static_cast<size_t>(ns));
    double largest = 0.0;
    double least = std::numeric_limits<double>::infinity();
    double least_any = std::numeric_limits<double>::infinity();
    for (int i = 0; i < ns; ++i) {
        double v = std::abs(values[i]);
        if (!std::isfinite(v))
            v = 0.0;
        scales[static_cast<size_t>(i)] = v;
        if (v > 0.0)
            least_any = std::min(least_any, v);
        if (model.species()[i].fixed)
            continue;
        largest = std::max(largest, v);
        if (v > 0.0)
            least = std::min(least, v);
    }
    if (!std::isfinite(least)) {
        const double floor = std::min(least_any, 1.0);
        for (double &v : scales)
            v = std::max(v, floor);
        return scales;
    }
    const double floor = std::max(least, kStartScaleShare * largest);
    const double resolvable = std::numeric_limits<double>::epsilon() * largest;
    for (int i = 0; i < ns; ++i) {
        double &v = scales[static_cast<size_t>(i)];
        const bool kept = !model.species()[i].fixed && v < floor && rtol * v > resolvable;
        v = kept ? v : std::max(v, floor);
    }
    return scales;
}

// The same rule read at the state the solve starts from.
static std::vector<double> ss_start_scales(const NetworkModel &model, double rtol) {
    std::vector<double> start(static_cast<size_t>(model.n_species()));
    for (int i = 0; i < model.n_species(); ++i)
        start[static_cast<size_t>(i)] = model.species()[i].concentration;
    return ss_scales_of(model, start.data(), rtol);
}

// The state `y` with each measured concentration (nonneg_clamp_mask_of, and
// not left out by the mask) that it holds below zero, no deeper than a state
// may hold one (ss_negative_depth, which counts such a species as nothing), at
// zero.
//
// - A species further below zero is left as it is, since a model can take one
//   there: MODEL2003180001 rests with mcmn at -1930 and cdt1n at -11.9, as
//   libRoadRunner has it too, and from those at 0 a run moves 1.9e18 of its
//   tolerances.
// - So is a species the mask leaves out, which is not measured: Mahasa2016
//   with only its last species kept stops with TN1 at -2.7e-6, and from TN1 at
//   0 the kept one moves by 2.6e-4 of itself.
// - So is a species that zero makes a rate no number of. BIOMD0000000888's
//   g·N·T²/(h + T²) is 0/0 at T = 0 with h = 0, and its state holds T at
//   -1e-42. The species a non-finite row reads are put back, and then tried
//   at zero again one at a time, deepest first, each kept there where every
//   rate is still a number.
//
// Empty where none is left at zero, or where that changes no rate (a species
// at -1e-54, or one that only reacts with a species at 0): the run test of
// `y` itself is then the whole test.
static std::vector<double> ss_below_zero_at_zero(NetworkModel &model, SteadyStateRhs &rhs,
                                                 const SteadyStateOptions &opts,
                                                 const ResidualSubspace &sub,
                                                 const std::vector<double> &y) {
    const int ns = model.n_species();
    const auto un = static_cast<size_t>(ns);
    if (y.size() != un)
        return {};
    const std::vector<char> mask = nonneg_clamp_mask_of(model);
    const double depth = ss_negative_depth(y, ss_negative_slack(opts));
    std::vector<double> at_zero = y;
    std::vector<char> put(un, 0);
    bool any = false;
    for (int i : sub.included) {
        const auto ui = static_cast<size_t>(i);
        if (mask[ui] && at_zero[ui] < 0.0 && at_zero[ui] >= -depth) {
            at_zero[ui] = 0.0;
            put[ui] = 1;
            any = true;
        }
    }
    if (!any)
        return {};
    std::vector<double> f(un), g(un);
    rhs.eval(0.0, y.data(), f.data());
    rhs.eval(0.0, at_zero.data(), g.data());
    bool finite = true;
    for (double v : g)
        finite = finite && std::isfinite(v);
    if (!finite) {
        const SlotsReadByRow rows = slots_read_by_row(model.jacobian_sparsity(), ns);
        if (!rows.covers(un))
            return {};
        std::vector<size_t> back;
        for (size_t r = 0; r < un; ++r) {
            if (std::isfinite(g[r]))
                continue;
            for (int64_t k = rows.row_ptr[r]; k < rows.row_ptr[r + 1]; ++k) {
                const auto j = static_cast<size_t>(rows.cols[static_cast<size_t>(k)]);
                if (put[j]) {
                    at_zero[j] = y[j];
                    put[j] = 0;
                    back.push_back(j);
                }
            }
        }
        // A row that is 0/0 at T = 0 may read a species whose root is below
        // zero, too, and that species is put back with T. They are tried at
        // zero again deepest first, each kept there where every rate is still
        // a number with it and those kept before it: a T at -1e-42 is tried
        // after an X at -1e-9.
        std::sort(back.begin(), back.end(),
                  [&](size_t a, size_t b) { return y[a] < y[b] || (y[a] == y[b] && a < b); });
        const auto all_finite = [&]() {
            rhs.eval(0.0, at_zero.data(), g.data());
            for (double v : g)
                if (!std::isfinite(v))
                    return false;
            return true;
        };
        for (size_t j : back) {
            at_zero[j] = 0.0;
            if (all_finite())
                put[j] = 1;
            else
                at_zero[j] = y[j];
        }
        rhs.eval(0.0, at_zero.data(), g.data());
    }
    bool moves = false;
    for (size_t i = 0; i < un; ++i) {
        if (!std::isfinite(g[i]))
            return {};
        moves = moves || g[i] != f[i];
    }
    return moves ? at_zero : std::vector<double>{};
}

// One run of the run test of the "scaled" criterion (issue #1001): from `y`,
// taken on for max_time (at most kRunHorizonMost) and integrated at `tighter`
// times the criterion's tolerances (at an rtol of kRunRtolLeast at least, and
// each species' atol no coarser than rtol of its scale at the start, issue
// #1895), in kRunSteps times max_steps at most. Returns the largest move of a measured
// species from `y` over its tolerance (ss_scaled_tolerance), and +inf where
// the run cannot be taken to its time (the integrator gives up past
// kHoldRestarts restarts, or the steps run out, or a species overflows). The
// model's state is left as it was. Where `end` is given and the run is taken
// to its time, it is left holding the state the run ends at.
//
// A species that overflows is not started again from zero, as one stepped
// below zero is: C' = k·C, left out by the mask, overflowed within the run,
// was put at 0, and the run's end was returned with C = 0 and converged=True.
static double ss_continued_run_once(NetworkModel &model, SteadyStateRhs &rhs,
                                    const SteadyStateOptions &opts, const ResidualSubspace &sub,
                                    const std::vector<double> &y, double tighter,
                                    std::vector<double> *end = nullptr,
                                    const std::vector<double> *held = nullptr) {
    const int ns = model.n_species();
    const auto un = static_cast<size_t>(ns);
    const double inf = std::numeric_limits<double>::infinity();
    auto &species = const_cast<std::vector<Species> &>(model.species());

    SteadyStateOptions run_opts = opts;
    run_opts.max_time = std::min(opts.max_time, kRunHorizonMost);
    const double by = std::max(tighter, std::min(1.0, kRunRtolLeast / opts.rtol));
    run_opts.rtol = opts.rtol * by;
    // A run that tests the state (`end` not given) is integrated with each
    // species' atol no coarser than the criterion's rtol times that species'
    // scale at the start (issue #1895, ss_start_scales): as run() would hold
    // it, given the same scalar, from the same start. The march takes the
    // caller's atol as given, and where that is coarser than the model, the
    // state it stops at is its error, and so is the state's scale:
    // BIOMD0000000609, every species under 1.4e-13 at the start, marched at
    // its SED-ML file's atol of 1e-9 with its accumulator masked, came back
    // with that accumulator at 3.9e-9 and four species below zero, two of
    // them near -1.5e-14, on a
    // root of f that is not the model's steady state (eigenvalues 337 and
    // 4.6). A run at the march's atol, or at rtol times the state's largest
    // (3.9e-15), stayed on it and passed it. Each species held to rtol of its
    // own scale at the start (1.3e-20 for the sulphate), the run leaves it, as
    // run() from it does. One cap for every species, rtol times the start's
    // largest, would not do: an accumulator that had already run set it, and
    // the run passed the same root. Nor a floor finer than run()'s: at a
    // share of machine epsilon, BIOMD0000000696's species at 0, held to
    // 6e-18 at a stable root they sit on within 1e-19, took some 5,000
    // steps a unit of time, and the run ran out of its steps. The default
    // atol is never coarser than this, nor is any atol no coarser than rtol
    // times each species' scale: such a run is the one it was, to the bit (a
    // scalar stays a scalar where no species is capped), but for a species
    // below zero (below). Where every species not $-fixed starts at 0, the
    // scale is run()'s too: a $-fixed species, or 1.
    //
    // A species the state holds below zero is held, too, no coarser than
    // run() would hold it from the state itself (the same rule read at
    // `y`). The start's scale does not resolve it where the march's error
    // carried it far from where it started: SRC_NET (every species not
    // $-fixed at 0, P fed from a $Src at 1.32e-13) at a feed of 100, marched
    // at atol 1e-9, came back with S at -6.6e-12, past ten thousand times its
    // steady value, and P at -8.9e-15, and a run held to the start's scale
    // stayed there, where run() from it fails. Only a species below zero:
    // one above it at a stable state is no question of sign, and read at the
    // state the cap would tighten the default's runs wherever a species has
    // drained (BIOMD0000000696's species at 0 sit at 1e-19 to 1e-25).
    const auto un_scales = opts.criterion_start_scales.size();
    const bool cap = end == nullptr && un_scales == un;
    const double rtol_c = std::max(opts.rtol, kCriterionRtolLeast);
    std::vector<double> coarsest;
    if (cap) {
        coarsest.resize(un);
        // `held`: the state the run test asks of, where the run starts from
        // it with its species below zero at zero (ss_continued_run). Those
        // species are held as the run from that state holds them.
        const std::vector<double> &as = held ? *held : y;
        const std::vector<double> here = ss_scales_of(model, as.data(), rtol_c);
        for (size_t i = 0; i < un; ++i) {
            coarsest[i] = rtol_c * opts.criterion_start_scales[i];
            if (as[i] < 0.0 && !species[static_cast<int>(i)].fixed)
                coarsest[i] = std::min(coarsest[i], rtol_c * here[i]);
        }
    }
    if (cap && run_opts.atol_vec.empty()) {
        bool capped = false;
        for (size_t i = 0; i < un && !capped; ++i)
            capped = coarsest[i] < opts.atol;
        if (capped)
            run_opts.atol_vec.assign(un, opts.atol);
    }
    if (cap && run_opts.atol_vec.size() == un) {
        for (size_t i = 0; i < un; ++i)
            run_opts.atol_vec[i] = std::min(run_opts.atol_vec[i], coarsest[i]);
    }
    run_opts.atol = opts.atol * by;
    for (double &a : run_opts.atol_vec)
        a *= by;

    std::vector<double> saved(un);
    for (size_t i = 0; i < un; ++i) {
        saved[i] = species[static_cast<int>(i)].concentration;
        species[static_cast<int>(i)].concentration = y[i];
    }
    double moved = inf;
    SsStandsBack stood(rhs);
    try {
        SteadyStateMarcher run(model, rhs, run_opts, sub);
        run.allow_error_test_failures(kHoldErrorTestFailures);
        // The run test asks what a run from the state does, so it integrates
        // as the time course does (issue #1357). A run whose end is adopted
        // (`end`) is the march's, and is left as the march is.
        if (end == nullptr)
            run.clamp_nonfinite_as_the_time_course();
        run.take_on_for(kRunSteps * static_cast<long>(opts.max_steps));
        double left = 0.0;
        run.march(0.0, &left);
        for (int again = 0; again < kHoldRestarts && run.integrator_failed() &&
                            run.time() < run_opts.max_time && !run.out_of_steps();
             ++again) {
            if (!run.state_finite() || !run.restart_at_zero(y))
                break;
            run.march(0.0, &left);
        }
        if (!run.integrator_failed() && run.time() >= run_opts.max_time && run.state_finite()) {
            const std::vector<double> at = run.make_result(false, left).concentrations;
            if (end) {
                *end = at;
                stood.stay();
            }
            // The largest move of a measured species from `y`, over its
            // tolerance there. A run from `held` with its species below zero
            // at zero (ss_continued_run) is read against `held`: how much
            // further from it than the run's start a species ends, over its
            // tolerance at `held`. Such a run passes where it rests where it
            // starts, or where the species put at zero head back toward
            // `held`, however slowly: Y' = -k·(Y + c) rests at -c, and from 0
            // a run at k = 1e-6 is still 37% of the way short of it at t =
            // 1e6. Another species the kick moves, through a conservation law
            // or a rate it feeds, has no such slack.
            const std::vector<double> &state = held ? *held : y;
            const double big = ss_largest_species(model, opts, state.data());
            moved = 0.0;
            for (int i : sub.included) {
                if (species[i].fixed)
                    continue;
                const auto ui = static_cast<size_t>(i);
                const double d = std::abs(at[ui] - state[ui]) - std::abs(y[ui] - state[ui]);
                if (!std::isfinite(d)) {
                    moved = inf;
                    break;
                }
                if (d > 0.0)
                    moved = std::max(moved, d / ss_scaled_tolerance(opts, i, state[ui], big));
            }
        }
    } catch (const std::exception &) {
        moved = inf;
    }
    for (size_t i = 0; i < un; ++i) {
        species[static_cast<int>(i)].concentration = saved[i];
    }
    return moved;
}

// The run test of the "scaled" criterion (issue #1001): a run taken on from
// the state for max_time moves no measured species beyond its tolerance.
// Returns the run's measure (at most 1 passes).
//
// The residual test passes states a run leaves: a model in small units, or a
// slow one, is under tol far from its steady state (BIOMD0000000407, one step
// from where it starts, which a run takes one species of from 2.448 to 3e-4).
//
// The run is taken at the criterion's own tolerances, and where it moves the
// state, again at a tenth of them, and a tenth of that, and a tenth of that up
// to kNewtonDistanceMost unknowns (above, a thousandth took multisite_phos,
// 1026 species, 34 s to main's whole solve's 0.8): a drift moves the state at
// every tolerance, and the run's own error shrinks with them, though not
// always at each step. BIOMD0000000211 moved by 194 tolerances at the
// criterion's own, 15.7 at a tenth and 0.68 at a hundredth; MODEL1510230005 by
// 84, 4.8, 6.9 and 0.03. A move of more than kDriftAtLeast that does not halve
// at a tenth of the tolerances is a drift, and the runs stop there: HIV_v1_1,
// which a run moves by 327 and 203, could not be taken to its time at a
// hundredth in 150 s.
//
// An unstable root that a run from it does not leave passes, as it passes the
// residual test: the issue's cubic at x = 0.3, exact in floating point. A run
// kicked off the state as well refused states the system rests at (a counter
// whose pulse is at 0; air_travel_model's continuum, where a kick of 4.4
// tolerances on a large species landed a small one 909 of its own away), and
// each way of measuring the kick let some unstable root through. The Newton
// path reports a root's eigenvalues (root_stability).
//
// One kick is taken: a state that holds a measured concentration below zero,
// and whose rates that concentration moves, is asked again with it at zero
// (ss_below_zero_at_zero). It passes only where a run from there takes no
// species further from the state than where it starts, by more than the
// species' tolerance. A root that only a concentration below zero holds up is
// no state the system rests at. X' = a·Y + b·X - c·X²
// has its roots at X ≈ -a·Y/b and b/c; at a = 1e-6, b = c = 1e3 and Y = 1,
// the march from X = 0 stepped onto the first, an unstable root at -1e-9
// that BDF's long steps hold, and so did the run from it, and the solve came
// back converged there, where a resolved run from 0 rests at 1.
// BIOMD0000000457 at atol 1e-11 came back converged with species_40 at
// 2.5e-7 for 2.05e-6, on a root with an eigenvalue of 2.1e5 that species_71
// at -2.5e-12 holds up; from species_71 at 0 a run leaves at once. Yang2008's
// state holds x19 at -1.1e-8 and a run from 0 stays there, and a run from 0
// heads back to a state the system does rest at below zero (Y' = -k·(Y + c)). The
// second run is taken only where the first passed. It catches a root that a
// run at the criterion's tolerances leaves; one whose departure starts below
// what they resolve does not show: Hansen2019's unburnt state at atol 1e-11,
// which run() at those tolerances does not leave either. Nor does a root
// deeper below zero than a state may hold a species (ss_below_zero_at_zero).
static double ss_continued_run(NetworkModel &model, SteadyStateRhs &rhs,
                               const SteadyStateOptions &opts, const ResidualSubspace &sub,
                               const std::vector<double> &y) {
    const auto runs_from = [&](const std::vector<double> &from) {
        const std::vector<double> *held = &from == &y ? nullptr : &y;
        double still = ss_continued_run_once(model, rhs, opts, sub, from, 1.0, nullptr, held);
        double last = still;
        for (double tighter : {1e-1, 1e-2, 1e-3}) {
            if (!(still > 1.0) || !std::isfinite(still) ||
                (tighter < 1e-2 && !opts.criterion_by_distance) ||
                opts.rtol * tighter * 10.0 <= kRunRtolLeast)
                break;
            const double again =
                ss_continued_run_once(model, rhs, opts, sub, from, tighter, nullptr, held);
            if (!std::isfinite(again))
                break;
            still = std::min(still, again);
            if (again > kDriftAtLeast && !(again <= 0.5 * last))
                break;
            last = again;
        }
        return still;
    };
    double still = runs_from(y);
    if (still <= 1.0) {
        const std::vector<double> at_zero = ss_below_zero_at_zero(model, rhs, opts, sub, y);
        if (!at_zero.empty())
            still = std::max(still, runs_from(at_zero));
    }
    return still;
}

// The observables and functions at the state returned, which the model holds. On
// the held engine as a row of a run reads them (issue #2058): with each switch as
// its condition gives it there, and along a slide the blend of its sides.
static void ss_read_outputs(NetworkModel &model, SteadyStateRhs &rhs, SteadyStateResult &result) {
    const double *y = result.concentrations.data();
    const size_t n_obs = model.observables().size();
    std::vector<double> values;
    const auto read = [&]() -> const double * {
        rhs.sync_params();
        model.update_observables(y);
        model.evaluate_functions(0.0);
        values.clear();
        for (const auto &o : model.observables()) {
            values.push_back(o.total);
        }
        const std::vector<double> &functions = model.function_value_cache();
        values.insert(values.end(), functions.begin(), functions.end());
        return values.data();
    };
    const double *at = read();
    if (rhs.engine() != nullptr)
        at = rhs.engine()->outputs(y, values.size(), read);
    const std::vector<double> all(at, at + values.size());
    const auto functions = all.begin() + static_cast<std::ptrdiff_t>(n_obs);
    result.observable_values.assign(all.begin(), functions);
    result.function_values.assign(functions, all.end());
}

// The derivatives of the observables and functions, read as ss_read_outputs reads
// their values: on the held engine with each switch as its condition gives it at
// the state (issue #2058). A function whose switch the state is on the surface of
// has none in a parameter that takes the state off it, where the two sides differ.
static void ss_output_columns(NetworkModel &model, SteadyStateRhs &rhs, SteadyStateResult &result,
                              const std::vector<std::string> &names) {
    SteadyMarchEngine *const engine = rhs.engine();
    if (engine == nullptr) {
        compute_ss_output_sensitivity(model, rhs, result, names);
        return;
    }
    const double *y = result.concentrations.data();
    // The columns and the values of the functions, on the branches above or below
    // surface `r`, or on neither's (r < 0).
    const auto columns = [&](SteadyStateResult &of, int r, bool above) {
        std::vector<double> values;
        engine->outputs(y, 0, [&]() -> const double * {
            if (r >= 0) {
                engine->stand_beside(r, y, above);
            }
            compute_ss_output_sensitivity(model, rhs, of, names);
            rhs.sync_params();
            model.update_observables(y);
            model.evaluate_functions(0.0);
            values = model.function_value_cache();
            return nullptr;
        });
        return values;
    };
    columns(result, -1, false);
    std::vector<int> pidx;
    for (const std::string &name : names) {
        const auto &params = model.parameters();
        const auto it = std::find_if(params.begin(), params.end(),
                                     [&](const Parameter &p) { return p.name == name; });
        pidx.push_back(static_cast<int>(it - params.begin()));
    }
    const size_t np = names.size();
    for (const bool in_rhs : {true, false}) {
        for (const int r : engine->surfaces_at(y, in_rhs)) {
            const std::vector<int> crossing =
                ss_parameters_that_cross(model, rhs, r, y, result.sensitivity, pidx);
            if (crossing.empty()) {
                continue;
            }
            SteadyStateResult above = result, below = result;
            const std::vector<double> value_above = columns(above, r, true);
            const std::vector<double> value_below = columns(below, r, false);
            const auto differ = [](double a, double b) {
                return !(std::abs(a - b) <= kDualSidesAgree * std::max(std::abs(a), std::abs(b)));
            };
            for (size_t m = 0; m < value_above.size(); ++m) {
                bool tied = differ(value_above[m], value_below[m]);
                for (const int p : crossing) {
                    const size_t k = m * np + static_cast<size_t>(p);
                    tied = tied ||
                           (std::isfinite(result.function_sensitivity[k]) &&
                            differ(above.function_sensitivity[k], below.function_sensitivity[k]));
                }
                if (tied) {
                    result.function_sens_tied[m] = 1;
                    std::fill_n(result.function_sensitivity.begin() +
                                    static_cast<std::ptrdiff_t>(m * np),
                                np, std::numeric_limits<double>::quiet_NaN());
                }
            }
        }
    }
}

// Ends a solve on the held engine whose state comes to rest on a slide (issue
// #2058), where what was asked of it has no answer there: Newton's method, which
// solves on one branch (contract G12, D9), and the derivatives (D4).
static void ss_refuse_on_a_slide(const SteadyStateRhs &rhs, bool newton, bool columns) {
    if (!rhs.sliding() || (!newton && !columns)) {
        return;
    }
    const std::string where = rhs.engine()->name_of_the_slide();
    if (newton) {
        throw RunRefused{std::make_exception_ptr(SolverFailure(
            "steady_state(method=\"newton\"): the state comes to rest on the surface of " + where +
                ", held there by the flows on its two sides, which point into it. The root of the "
                "rates on each side lies on the other, so Newton's method, which solves on one "
                "side at a time, settles on neither. method=\"integration\" follows the state "
                "along the surface to its rest.",
            "branches_not_settled"))};
    }
    throw RunRefused{std::make_exception_ptr(SensitivityUnsupported(
        "steady_state(sensitivity_params=...): the state comes to rest on the surface of " + where +
        ", held there by the flows on its two sides, which point into it. It is at rest on neither "
        "branch of the rate law, and its derivative is that of neither. Leave sensitivity_params "
        "out, or write the held value as an algebraic constraint."))};
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

static SteadyStateResult ss_find(NetworkModel &model, const SteadyStateOptions &opts_in) {
    // The solvers read the criterion's floor off the options (issue #1001).
    SteadyStateOptions opts = opts_in;

    const int ns = model.n_species();
    if (ns == 0) {
        throw std::runtime_error("Cannot find steady state: model has no species");
    }
    // A ring of derivatives on each other's rateOf has no right-hand side to
    // find a root of (lanl/bngsim#991).
    if (std::string why = model.rateof_ring_refusal(); !why.empty()) {
        throw std::runtime_error("Cannot find steady state: " + why);
    }

    // Issue #710 — both solvers look for a root of f(y) with the right-hand
    // side read at t = 0, and fire no event. A model that reads the time has no
    // f(y) = 0 without a time being chosen, and an event needs a trajectory:
    // `k*(1 - exp(-time()))` came back at its initial state as converged.
    //
    // A compartment size that jumps (issue #1054) keeps its species' amounts
    // through an event the loader adds, which is no event of the model's own,
    // so it is named for what it is.
    const NetworkModel &written = opts.written_model != nullptr ? *opts.written_model : model;
    bool own_event = false;
    std::string jumps;
    for (const auto &ev : written.events()) {
        if (ev.size_jump_compartment.empty()) {
            own_event = true;
        } else if (jumps.empty()) {
            jumps = ev.size_jump_compartment;
        }
    }
    if (!own_event && !jumps.empty()) {
        throw std::runtime_error(
            "Cannot find steady state: the size of compartment '" + jumps +
            "', which an assignment rule sets, jumps where a piecewise the rule reads switches, "
            "and the amounts in it are kept there by a rescale of their concentrations that the "
            "steady-state solvers never make. Integrate it with "
            "run().");
    }
    // A function that reads the time and that only reports, `minutes :=
    // time/60`, leaves f(y) = 0 one to solve: it is reported as NaN below,
    // having no steady value (issue #961). One that a rate reads, or that a
    // species or a compartment size is reported through, is refused.
    if (written.n_events() > 0 || written.state_reads_clock()) {
        throw std::runtime_error(
            "Cannot find steady state: the model has an event, or the time reaches its state "
            "through a rate, a species an assignment rule reports or a compartment size, and "
            "the steady-state solvers read the right-hand side at t = 0 and fire no event. "
            "Integrate it with run().");
    }

    // Same refusal run() makes (issue #128): the pair is a contradiction, not a
    // precedence question, and both flags exist to measure the auto rule — a
    // solve that quietly honors one of them hands a benchmark auto-selected
    // numbers under a "forced" label.
    if (opts.force_dense_linear_solver && opts.force_sparse_linear_solver) {
        throw std::invalid_argument(
            "force_dense_linear_solver and force_sparse_linear_solver are mutually "
            "exclusive; set at most one. Leave both false for the size/density "
            "auto-selection.");
    }

    // Per-species atol for the march (issue #196), checked here so a
    // wrong-length vector names itself rather than surfacing from inside the
    // marcher's constructor.
    validate_atol_vector(opts.atol_vec, ns, "find_steady_state()");
    validate_atol_tracking(opts.atol_track_decades, opts.atol_vec, ns, "find_steady_state()");

    // Normalize and validate method. "kinsol" is an input alias for "newton";
    // "auto" was removed (newton already means try-Newton-then-parity-fallback).
    std::string method = opts.method;
    if (method == "kinsol") {
        method = "newton";
    }
    if (method != "integration" && method != "newton") {
        throw std::runtime_error("Invalid steady-state method '" + opts.method +
                                 "'. "
                                 "Must be \"newton\", \"integration\", or \"kinsol\" "
                                 "(alias for \"newton\").");
    }
    // `newton_burst` is the "newton" method's (issue #1190): solve_by_newton
    // reads it to re-pivot the laws, and the "scaled" polish of an integration
    // solve, which copies these options, would otherwise read it there too.
    if (method == "integration")
        opts.newton_burst = true;

    // Which species the convergence test covers (issue #74). Validated up front
    // so a wrong-length mask is a clear error rather than a solve that quietly
    // tested the wrong species.
    const ResidualSubspace sub = ss_with_masked_inputs(model, make_subspace(opts, ns));

    // The solvers read the state as concentrations: an SSA run's counts are
    // read at the size each compartment has now (issue #1754). From c = 3.9,
    // where the counts are over the load-time 2, [X] settled at 48.8 for 25.
    // A solve writes no species, so the state goes back as it was stored, on
    // every exit.
    struct KeepSsaCounts {
        NetworkModel &model;
        std::vector<double> stored;
        ~KeepSsaCounts() {
            if (stored.empty())
                return;
            auto &species = const_cast<std::vector<Species> &>(model.species());
            for (std::size_t i = 0; i < stored.size(); ++i)
                species[i].concentration = stored[i];
            model.set_ssa_counts_stored(true);
        }
    } keep_ssa_counts{model, {}};
    if (model.ssa_counts_stored()) {
        keep_ssa_counts.stored.resize(static_cast<std::size_t>(ns));
        model.get_state_into(keep_ssa_counts.stored.data());
        model.ssa_counts_to_concentrations(0.0); // where the solvers read f(y)
    }

    // Issue #1001: whether the Newton step steers where the solve stops.
    // Above kNewtonDistanceMost unknowns it is not taken, and the solve stops
    // by the residual test alone: KINSOL's stopping rule, the ladder's floor
    // and the march's checks too, or the polish of BaruaBCR_2012 (1122
    // species) is never accepted and the solve takes 18 s where it took 2.
    if (opts.criterion != "residual" && opts.criterion != "scaled") {
        throw std::invalid_argument("Invalid steady-state criterion '" + opts.criterion +
                                    "'. Must be \"scaled\" or \"residual\".");
    }
    opts.criterion_by_distance =
        opts.criterion == "scaled" &&
        static_cast<int>(ss_distance_system(model, sub).unknowns.size()) <= kNewtonDistanceMost;
    opts.criterion_start_size = 0.0;
    for (int i = 0; i < ns; ++i) {
        if (!model.species()[i].fixed)
            opts.criterion_start_size =
                std::max(opts.criterion_start_size, std::abs(model.species()[i].concentration));
    }
    opts.criterion_start_scales = ss_start_scales(model, std::max(opts.rtol, kCriterionRtolLeast));
    // Issue #2198: the totals the laws hold, which a polish of where a march
    // ended solves on (solve_by_newton).
    opts.start_state.assign(static_cast<size_t>(ns), 0.0);
    model.get_state_into(opts.start_state.data());

    SteadyMarchEngine *const engine = opts.march_engine;

    // Resolve the RHS backend once for the whole solve: the codegen artifact is
    // loaded (or JIT-compiled) a single time and shared by the march, the KINSOL
    // polish, the residual check and the sensitivity assembly (issue #63).
    SteadyStateRhs rhs(model, opts);

    SteadyStateResult result;
    bool integrator_failed = false;
    // Issue #2207: how far the march ran from the state it returned, where it
    // ran away from it (SteadyStateMarcher::departed), while that state is
    // the one the solve returns.
    double march_departed = 0.0;

    // One dispatch, so the retry below re-runs exactly what the first attempt ran.
    auto solve = [&](const SteadyStateOptions &o) {
        integrator_failed = false;
        march_departed = 0.0;
        // Issue #2058: the branches a run from the start is on, which every
        // evaluation before the first march is read on.
        if (engine != nullptr)
            engine->stand_at_start(opts.start_state.data(), o, g_ss_quiet_attempt);
        if (method == "integration") {
            // Default: CVODE marched to the BNG2.pl parity criterion.
            return solve_by_integration(model, rhs, o, sub, &integrator_failed, &march_departed);
        }
        // "newton": two-tier integrate-first solver (GH #27). A short CVODE
        // burst carries the state into the physical root's basin, then KINSOL
        // polishes; the polish is accepted only once it is seed-stable (agrees
        // across two successively tighter bursts), otherwise integration
        // continues. This is correct on multi-root and NaN-prone models where
        // the old Newton-first ordering returned spurious / non-finite roots.
        // Opt in for the tighter residual the polish delivers; it costs more
        // wall clock than plain integration (GH #28).
        if (!o.newton_burst) {
            // Issue #1001: under "scaled", KINSOL is taken to the root and its
            // root accepted by the residual test at whatever iterate KINSOL ends;
            // no run is taken. Accepted by the step, egfr_path's RA() going to 0
            // as 1/t left every start of steady_states() unconverged. Under
            // "residual" the solve is main's.
            SteadyStateOptions by_residual = o;
            by_residual.criterion_by_residual = o.criterion == "scaled";
            return solve_by_newton_from_state(model, rhs, by_residual, sub);
        }
        return solve_by_newton_two_tier(model, rhs, o, sub, &integrator_failed, &march_departed);
    };

    {
        // The retry below may replace this solve, so it is quiet (issue #2276).
        const QuietSteadyStateAttempt quiet(opts.jacobian == "auto" &&
                                            ss_install_solver_jacobian(rhs, opts));
        result = solve(opts);
    }
    const SteadyStateOptions *effective = &opts;
    // Issue #1730: a burst-free Newton solve measured the Newton step of the
    // state it returns, and the report below takes that where the state is
    // still the one measured.
    const std::vector<double> distance_measured_at =
        std::isnan(result.newton_distance) ? std::vector<double>{} : result.concentrations;

    // ── The analytical Jacobian is a bet; this is how it is called off ────────
    //
    // Same policy as GH #176 on the time-course path, for the same failure and
    // (measured) the same model: a rate law that is genuinely discontinuous in a
    // state variable — l-type-calcium-channel-dynamics' `if((-70+V)<-20, …)`,
    // whose threshold the state approaches asymptotically — has an exact
    // derivative that omits the jump, so the closed-form Jacobian cannot warn
    // CVODE's corrector about the step. The predictor overshoots, the local
    // error test fails repeatedly and the step collapses to hmin. A difference
    // quotient straddles the discontinuity and supplies a regularizing slope,
    // which is why FD integrates the same model cleanly. On the 585-model corpus
    // that is one model, and before issue #127 installed a Jacobian at all the
    // march never met it.
    //
    // "auto" means "try the closed form" and therefore has to include calling it
    // off; an explicit jacobian="analytical" is a deliberate choice and is not
    // second-guessed — it surfaces the failure, exactly as GH #176 leaves it.
    // The trigger is a HARD integrator failure, not mere non-convergence: a model
    // that simply needs more max_time returns at its stop time with no CVODE
    // error, and retrying it would only spend the same budget twice.
    SteadyStateOptions fd_opts;
    if (!result.converged && integrator_failed && opts.jacobian == "auto" &&
        ss_install_solver_jacobian(rhs, opts)) {
        fd_opts = opts;
        fd_opts.jacobian = "fd";
        SteadyStateResult retried = solve(fd_opts);
        result = std::move(retried);
        result.solver_jacobian_retried = true;
        effective = &fd_opts;
    }

    // Of the solve returned: the retry's, where there was one (issue #2441).
    result.integrator_failed = integrator_failed;
    result.rhs_backend = rhs.backend();
    // Which Newton matrix the tiers themselves factored (issue #127). Answered
    // from the predicate the install sites use, not from a second reading of
    // opts.jacobian, so it cannot describe a callback that was never installed —
    // and read off the options the ANSWER came from, so a retried solve reports
    // the difference quotient that produced it.
    result.solver_jacobian_source = ss_solver_jacobian_source(rhs, *effective);
    // And which linear solver factored it (issue #128). Read off the same
    // predicate the marcher routes on, and off the effective options for the
    // same reason as above — though a retry cannot change this one, since only
    // jacobian="jax" moves the routing and the retry sets "fd".
    result.linear_solver = ss_linear_solver_name(model, rhs, *effective, ns);
#ifdef BNGSIM_HAS_KLU
    // The ordering that march's KLU factors in (issue #2306), read off the rule
    // the marcher sets it by, as linear_solver is read off the routing's: a
    // solve that made no march (a burst-free Newton solve) reports both all the
    // same. Left empty where the variable names no ordering: a march would have
    // refused it, and a solve that made none is not failed for its report.
    if (result.linear_solver == "klu") {
        const int code = klu_ordering_or_none(effective->klu_ordering);
        if (code >= 0) {
            result.klu_ordering = klu_ordering_name(code);
        }
    }
#endif
    // The state the march ran away from (issue #2207), to tell whether the
    // solve still returns it after the polish below.
    const std::vector<double> ran_from =
        march_departed > 1.0 ? result.concentrations : std::vector<double>{};
    // The state a solve stopped at by its criterion, to ask of where the run
    // test refuses it (ss_stopped_beside_a_moving_input).
    const std::vector<double> stopped_at =
        result.converged && !integrator_failed ? result.concentrations : std::vector<double>{};

    // ── "scaled": the residual test and the runs (issue #1001) ───────────────
    // `converged` is decided here, at the state returned: the parity test,
    // which no state the residual criterion refuses passes, and the runs taken
    // on from it. The Newton step decided where the solve stopped and is
    // reported; it decides nothing here. Where it was asked alone, its
    // tolerances held a species that starts at 0 beside one at 1e8 to 1, and
    // X = 0.83 was returned converged for 0.874; and a step through a matrix
    // singular but for rounding said nothing, so that genuine steady states
    // (BIOMD0000000520, a run from it moving 3.5e-10) were refused. Before the
    // reasons a solve failed are looked for and before dY_ss/dp, which both
    // read the verdict. A burst-free Newton solve, which enumerates roots and
    // reports an unstable one as unstable, takes no runs.
    if (opts.criterion == "scaled" && !(method == "newton" && !opts.newton_burst) &&
        static_cast<int>(result.concentrations.size()) == ns) {
        result.newton_distance =
            opts.criterion_by_distance
                ? ss_newton_distance(model, rhs, *effective, sub, result.concentrations.data())
                : std::numeric_limits<double>::quiet_NaN();
        // The state the solve stopped at is polished where it is within a
        // step's worth of its root: a march that stalled short of it
        // (BIOMD0000000685's 1.62 tolerances from it, BIOMD0000000252's 1.64
        // at a residual of 2.1e-7), and one that stopped within tolerance, so
        // that dY_ss/dp is that of the root and not of a state a tolerance
        // off it (a species settling at 1e-11 from 1, at atol 1e-8, came back
        // 0.4% off with its column). The polish is kept where it passes the
        // parity test and is nearer the root; the runs then decide. Above
        // kNewtonDistanceMost unknowns, where no step is taken, always, the
        // dynamics taken on first where the polish would move a species more
        // than its tolerance. A Jacobian singular at the state reads an
        // infinite step and is not polished.
        //
        // Issue #1526: the polish holds every species the mask leaves out, a
        // masked input included. The run test below integrates every species
        // from the state the polish leaves, and gives the verdict. Above
        // kNewtonDistanceMost unknowns the polish is taken directly only
        // where the masked inputs are at rest (below).
        if (rhs.sliding()) {
            // On a slide (issue #2058) there is no step to say how far its
            // rest is, and no branch's root to polish onto it: taken on as far
            // as a run goes, as a state no step is had at is below.
            std::vector<double> end;
            if (ran_from.empty() &&
                std::isfinite(ss_continued_run_once(model, rhs, *effective, sub,
                                                    result.concentrations, 1.0, &end)))
                result.concentrations = std::move(end);
        } else if (std::isnan(result.newton_distance) ||
                   result.newton_distance <= kPolishFurthest) {
            std::vector<double> held(static_cast<size_t>(ns));
            model.get_state_into(held.data());
            // The branches of the state returned, which a polish that is not
            // kept may have left (issue #2058).
            SsStandsBack where_it_rests(rhs);
            try {
                // Accepted, as a burst-free solve is, by the parity test at
                // whatever iterate KINSOL ends: taken past the residual, it
                // reports success only where its steps stop.
                SteadyStateOptions polish = *effective;
                polish.criterion_by_residual = true;
                // Issue #2198: or at a root to rounding, where the step is had.
                polish.accept_at_rounding = true;
                // Above kNewtonDistanceMost unknowns KINSOL stops by the
                // residual test, which the state passes already: asked for a
                // thousandth of tol, it takes multisite_phos (1026 species)
                // from 3.8 tolerances off its root to a residual of 8e-16.
                if (!effective->criterion_by_distance)
                    polish.tol = effective->tol * 1e-3;
                // How far, in tolerances, `to` is from `from`.
                const auto went = [&](const std::vector<double> &from,
                                      const std::vector<double> &to) {
                    const double largest = ss_largest_species(model, *effective, from.data());
                    double most = 0.0;
                    for (int i : sub.included) {
                        if (model.species()[i].fixed)
                            continue;
                        const auto ui = static_cast<size_t>(i);
                        most = std::max(most,
                                        std::abs(to[ui] - from[ui]) /
                                            ss_scaled_tolerance(*effective, i, from[ui], largest));
                    }
                    return most;
                };
                // Issue #2198: a polish of a state the ladder did not take
                // as a root (a march's, by either method) is kept where the
                // stability certificate does not call its root unstable
                // (issue #78), as the ladder's roots are. A trajectory does
                // not come to rest on a saddle, but the polish can put the
                // state on one, which a run from it then does not leave.
                // Once the fixed species were out of its unknowns, the polish
                // took BIOMD0000000457's march, 0.21 of a step from a saddle
                // (an eigenvalue of 2.1e5), onto it, to a residual of 9e-22,
                // and the solve came back converged there, 1,800 tolerances
                // from where the dynamics come to rest; and under "newton",
                // the same from 0.74 of a step, at the saddle the ladder had
                // turned down. A start that is such a root is still taken
                // where the run test takes it (the cubic's 0.3).
                // Asked only of a polish about to be kept: the certificate is a
                // dense eigendecomposition (kStabilitySpectrumMaxN).
                const bool certify_polish = result.method_used != "newton";
                const auto polished = [&](const std::vector<double> &from) {
                    SteadyStateResult q =
                        ss_newton_from(model, rhs, polish, sub, from, nullptr, kPolishIters, true);
                    if (!q.converged || static_cast<int>(q.concentrations.size()) != ns)
                        q.converged = false;
                    return q;
                };
                const auto adopt = [&](const SteadyStateResult &q, double after) {
                    if (certify_polish &&
                        certify_root_stability(model, rhs, *effective, sub, q.concentrations)
                                .verdict == RootStability::Unstable) {
                        ++result.n_unstable_roots_rejected;
                        return;
                    }
                    result.concentrations = q.concentrations;
                    result.n_steps += q.n_steps;
                    result.n_rhs_evals += q.n_rhs_evals;
                    result.newton_distance = after;
                    where_it_rests.stay();
                };
                const auto step_at = [&](const SteadyStateResult &q) {
                    return effective->criterion_by_distance
                               ? ss_newton_distance(model, rhs, *effective, sub,
                                                    q.concentrations.data())
                               : std::numeric_limits<double>::quiet_NaN();
                };
                // Whether the masked inputs are at rest at the state the solve
                // has, asked on that state's branches and not the polish's.
                const auto inputs_let_the_state_be = [&] {
                    const SsStandsBack after(rhs);
                    where_it_rests.now();
                    return ss_inputs_let_a_root(model, rhs, *effective, sub,
                                                result.concentrations.data(), effective->tol);
                };
                const double before = result.newton_distance;
                const double before_residual =
                    compute_residual(rhs, result.concentrations.data(), ns, sub);
                SteadyStateResult p = polished(result.concentrations);
                if (!std::isnan(before)) {
                    // Kept where it is nearer the root by the step: KINSOL
                    // solves for a law's unknowns and makes its dependent from
                    // the total, which loses the digits of a dependent at 1e-6
                    // beside a partner at 1e6. An exact state was polished to
                    // one 381 tolerances off, which the runs then refused. The
                    // step is had after where it was before: whether it is
                    // taken depends on the count of unknowns, not the state.
                    // And no further than kPolishFurthest tolerances, the
                    // furthest a step is polished from: with the mask leaving
                    // out G of BIOMD0000000341, whose own equation pins I and
                    // B, KINSOL went 1e8 tolerances, from a step of 1.9e-6, to
                    // a root of the rest with G held, I = B = 0, where the
                    // march had stopped at the dynamics' root. The step sees
                    // half the way to a root a species reaches as 1/t (A + B
                    // -> C at equal totals), so a march stopped at max_time
                    // more than about 500 tolerances from one is refused.
                    //
                    // Issue #2198: kept too where its step is within tolerance,
                    // nearer or not, where it is the better state by what the
                    // step does not see. The step keeps a state's own totals,
                    // and a march that drifted off the start's
                    // (ss_keeps_start_totals), which the polish is on, is at
                    // the root of others: in 0.19.0, compiled with KLU,
                    // BIOMD0000000211's march came back converged 7.4
                    // tolerances from the steady state along a law, 1.5e-6 of
                    // a step from the root of its drifted totals, which no
                    // polish back onto the start's is nearer than by the
                    // step. And within a tolerance, the step's size is
                    // rounding: BIOMD0000000019's march, compiled with the
                    // dense LU, stopped at a residual of 3.5e-9, 8.0e-7 of a
                    // step from its root, and its polish, at 3.9e-10, 1.0e-6.
                    // A polish over tol, at a root to rounding, takes the
                    // place of a state under it only off the start's totals.
                    // Elsewhere the rule is as it was: polished where the
                    // march kept its totals and passed tol, MODEL2502210001
                    // went from 0.114 of a step to 0.139, onto a state with
                    // its kept species at 0 or near it, and the run test's
                    // run took two of them 327 tolerances below zero.
                    const bool off_totals =
                        !ss_keeps_start_totals(model, *effective, result.concentrations.data());
                    const bool passes_where_not =
                        p.residual < effective->tol && !(before_residual < effective->tol);
                    if (p.converged &&
                        (p.residual < effective->tol || !(before_residual < effective->tol) ||
                         off_totals) &&
                        went(result.concentrations, p.concentrations) <= kPolishFurthest) {
                        const double after = step_at(p);
                        if (after < before || (after <= 1.0 && (off_totals || passes_where_not)))
                            adopt(p, after);
                    }
                } else if (p.converged && p.residual < before_residual &&
                           went(result.concentrations, p.concentrations) <= 1.0 &&
                           inputs_let_the_state_be()) {
                    adopt(p, step_at(p));
                } else if (ran_from.empty()) {
                    // (Not from a state the march ran away from, issue #2207:
                    // a run taken on from it runs away as the march did, and
                    // the state it ran to would come back after all.)
                    //
                    // No step says how far the root is, and the polish would
                    // move a species more than its tolerance, or failed, or
                    // did not lower the residual: which root it goes to is
                    // KINSOL's, not the dynamics'. Above 512 unknowns, the
                    // cubic at 1e-9, stopped at its first step from 0.15 on
                    // its way to 0, was polished to its other root at 1, and at
                    // 0.3 + 1e-6 to beside its unstable root. The dynamics are
                    // taken on first, as far as a run goes, and polished from
                    // there, no further than kPolishFurthest tolerances: where
                    // the march stopped further off than that, fceri_fyn's
                    // run, from 3e4 tolerances, reaches its root, and a bound
                    // on the polish alone refused it. The state is the run's
                    // end, the species the mask leaves out too: put back where
                    // the march left them, they broke sums the reactions do
                    // not show (X -> 0 and 0 -> Y at one rate keep X + Y,
                    // which came back 0.9995 for 1 with converged=True; a rate
                    // rule; a dilution). An accumulator the mask leaves out
                    // goes on with the run, as it would on any run.
                    //
                    // Issue #1526: so too where a masked input is not at
                    // rest. The polish holds it, moves the kept species less
                    // than a tolerance to the root for the input's value
                    // now, and the run test refuses that state: the issue's
                    // model with M slow (k0 = k1 = 1e-3) beside 520 species
                    // at rest came back unconverged at X = 2e-9, two steps
                    // from its start.
                    std::vector<double> end;
                    const double moved = ss_continued_run_once(model, rhs, *effective, sub,
                                                               result.concentrations, 1.0, &end);
                    if (std::isfinite(moved) && static_cast<int>(end.size()) == ns) {
                        where_it_rests.stay();
                        result.concentrations = end;
                        result.newton_distance = std::numeric_limits<double>::quiet_NaN();
                        const double end_residual =
                            compute_residual(rhs, result.concentrations.data(), ns, sub);
                        SteadyStateResult q = polished(result.concentrations);
                        if (q.converged && q.residual < end_residual &&
                            went(result.concentrations, q.concentrations) <= kPolishFurthest)
                            adopt(q, step_at(q));
                    }
                }
            } catch (const std::exception &) {
            }
            model.set_state_from(held.data());
        }
        const double residual = compute_residual(rhs, result.concentrations.data(), ns, sub);
        result.residual = residual;
        // Issue #2198: or at a root to rounding, by the step had above.
        if (residual < effective->tol ||
            ss_at_root_to_rounding(model, rhs, *effective, sub, result.concentrations.data(),
                                   residual, &result.newton_distance)) {
            if (!ran_from.empty() && result.concentrations == ran_from) {
                // Issue #2207: the march went on from this state and ran away
                // from it, which is a run from it that left it, by the run
                // test's measure. Another run from it is asked nothing: at an
                // integrator's steps it stays or leaves by the last digits
                // (BIOMD0000000463's passed state, compiled with KLU: 30 steps
                // to t = 1e6, 0.32 tolerances; interpreted, from its own,
                // 1,275 steps and 1.2e15).
                result.continued_run_distance = march_departed;
                result.converged = false;
            } else {
                result.continued_run_distance =
                    ss_continued_run(model, rhs, *effective, sub, result.concentrations);
                result.converged = result.continued_run_distance <= 1.0;
            }
        } else {
            result.converged = false;
        }
        // A stop beside a masked input that was still moving, refused: the
        // solve is taken again with its stops waiting for those inputs, and
        // that solve is the answer where it converges, or where it ends at a
        // state of finite numbers, which is where the dynamics went.
        if (!result.converged && static_cast<int>(stopped_at.size()) == ns &&
            ss_stopped_beside_a_moving_input(model, rhs, *effective, sub, stopped_at.data())) {
            SteadyStateOptions waiting = opts_in;
            waiting.wait_for_moving_inputs = true;
            // On the Jacobian the answer came from: a closed form that failed
            // the first solve is not marched on again.
            waiting.jacobian = effective->jacobian;
            SsStandsBack where_the_first_rests(rhs);
            try {
                SteadyStateResult again = ss_find(model, waiting);
                const bool finite =
                    std::all_of(again.concentrations.begin(), again.concentrations.end(),
                                [](double v) { return std::isfinite(v); });
                // The work of both solves is counted, whichever is returned.
                const int steps = result.n_steps + again.n_steps;
                const int rhs_evals = result.n_rhs_evals + again.n_rhs_evals;
                if (again.converged || finite) {
                    // Either solve's retry on difference quotients is reported.
                    again.solver_jacobian_retried =
                        again.solver_jacobian_retried || result.solver_jacobian_retried;
                    result = std::move(again);
                    result.n_steps = steps;
                    result.n_rhs_evals = rhs_evals;
                    where_the_first_rests.stay();
                    return result;
                }
                result.n_steps = steps;
                result.n_rhs_evals = rhs_evals;
            } catch (const std::exception &) {
                // The first answer was a result before there was a second
                // solve.
            }
        }
    }

    if (result.converged) {
        ss_refuse_on_a_slide(rhs, method == "newton", !opts.sensitivity_params.empty());
    }

    // ── Why did it fail? (issue #74) ──────────────────────────────────────────
    // A failed solve used to say only converged=false, which reads as "needs more
    // time" — the one thing that cannot help when the residual has a structural
    // floor. If any write-only accumulator was IN the convergence test and is
    // carrying flux at the returned state, name it: that is the whole answer, and
    // finding it by hand on a 409-species network is a long afternoon.
    //
    // The bar is "this species ALONE keeps the residual above tol": since
    // ||f||₂/n ≥ |f_i|/n, that is |f_i| > tol·n_included. A sink whose production
    // has genuinely stopped (every producing reaction dead at the root) is
    // therefore not reported — it is not what is holding the residual up.
    if (!result.converged) {
        const std::vector<int> sinks = model.pure_sink_species();
        if (!sinks.empty()) {
            std::vector<double> f(ns, 0.0);
            rhs.eval(0.0, result.concentrations.data(), f.data());
            const auto &names = result.species_names;
            const double floor = opts.tol * static_cast<double>(sub.included.size());
            for (int i : sinks) {
                if (sub.includes(i) && std::abs(f[i]) > floor) {
                    result.unconverged_pure_sinks.push_back(
                        i < static_cast<int>(names.size()) ? names[i] : std::to_string(i));
                }
            }
        }
    }

    // ── Outputs at the returned state (issue #247) ────────────────────────────
    // Evaluate the observables and functions once, at the state actually being
    // returned, so a caller can report what an <assignmentRule> target species
    // *is* there rather than the initial value its `fixed` slot still holds. The
    // same pair the RHS runs, in the same order (observables feed the functions),
    // against freshly synced parameters. Deliberately outside the sensitivity
    // branch and outside `converged`: the frozen-value bug is worst on a plain
    // solve, and an unconverged state is still the state being reported.
    //
    // Cost is one observable pass plus one function evaluation on a solve that
    // has just run thousands of them.
    {
        // Save and restore the model's species state around this, as the
        // sensitivity block below also does (issue #705). Carrying the state out
        // of it silently changes what a second steady_state() on the same
        // Simulator starts from. Measured:
        // an accumulator whose plain solve ends at 49990 came back at 99990 on
        // the second call — it had integrated twice.
        auto &species = const_cast<std::vector<Species> &>(model.species());
        std::vector<double> saved(static_cast<size_t>(ns));
        for (int i = 0; i < ns; ++i) {
            saved[static_cast<size_t>(i)] = species[i].concentration;
            species[i].concentration = result.concentrations[i];
        }
        ss_read_outputs(model, rhs, result);
        // The name lists were previously written only by
        // compute_ss_output_sensitivity, so a plain solve reported no observables
        // at all — which is also why the values above had nothing to be indexed
        // against. Write them here so every solve carries them; the sensitivity
        // path re-assigns the identical vectors.
        result.observable_names = model.observable_names();
        result.function_names = model.function_names();
        for (int i = 0; i < ns; ++i) {
            species[i].concentration = saved[static_cast<size_t>(i)];
        }
    }

    // Compute sensitivity if requested and converged
    if (result.converged && !opts.sensitivity_params.empty()) {
        // The sensitivity solve is taken at the steady state, so the model is
        // moved there for it, and put back afterwards, on every exit (issue
        // #705). It used to be left at x_ss with ic_state_dirty still false, so
        // the next run() integrated from the steady state with a fresh zero
        // seed (A = [1, 1, 1, 1] instead of relaxing from its initial
        // condition, with a wrong dA/dp), and a second sensitivity steady_state()
        // started from the first one's answer and drifted. The plain solve
        // already left the model untouched; now both do, which is also what
        // steady_state_batch() does by running on clones.
        // Issue #704: how the starting state moves with each column, read
        // before the model is moved off it.
        const std::vector<double> dx0 = ss_start_state_sensitivity(model, opts, ns);
        auto &species = const_cast<std::vector<Species> &>(model.species());
        struct RestoreSpecies {
            std::vector<Species> &species;
            std::vector<double> saved;
            ~RestoreSpecies() {
                for (std::size_t i = 0; i < saved.size(); ++i) {
                    species[i].concentration = saved[i];
                }
            }
        } restore{species, std::vector<double>(static_cast<std::size_t>(ns))};
        for (int i = 0; i < ns; ++i) {
            restore.saved[static_cast<std::size_t>(i)] = species[i].concentration;
            species[i].concentration = result.concentrations[i];
        }
        // Issue #995: an integration stops at the first state whose residual
        // is under `tol`, and that says where the run is and not where it is
        // going: BIOMD0000000407 starts at 3.5e-10, is returned as it starts,
        // and a run takes one of its species from 2.448 to 3e-4. A Newton root
        // can be one the system leaves: BIOMD0000000005 has a root with
        // eigenvalues 0.16 ± 0.18i, inside its limit cycle. So a run is taken
        // on for the time the solve was given, from the returned state with
        // every concentration moved by up to a millionth of itself (each by
        // its own share of that, of either sign, so that no symmetry of the
        // model is kept), and the
        // columns are refused where it does not come back (ss_measure_root,
        // 5). A species that is not there is not moved: a state is not asked
        // whether it would last an invasion nothing in the request brings. The
        // run has the steps of one output point, max_steps
        // (SteadyStateMarcher::take_on_for), and is not stopped for a residual
        // that has ceased to fall, as a march of the solve is: at a steady
        // state it has.
        std::vector<double> held_state;
        bool held = false, hold_failed = false;
        {
            const auto take_on = [&](const SteadyStateOptions &with) {
                const SsStandsBack where_it_rests(rhs);
                for (int i = 0; i < ns; ++i) {
                    // The golden ratio's multiples, in (−1, 1): no two alike.
                    const double share = 2.0 * std::fmod((i + 1) * 0.6180339887498949, 1.0) - 1.0;
                    const bool moved = sub.includes(i) && !species[i].fixed;
                    species[i].concentration =
                        result.concentrations[i] * (moved ? 1.0 + kHoldKick * share : 1.0);
                }
                SteadyStateMarcher hold(model, rhs, with, sub);
                hold.allow_error_test_failures(kHoldErrorTestFailures);
                hold.take_on_for(with.max_steps);
                double left = 0.0;
                hold.march(0.0, &left);
                // An integrator that gives up short of the time is started
                // again where it stopped, a few times (restart_at_zero).
                for (int again = 0; again < kHoldRestarts && hold.integrator_failed() &&
                                    hold.time() < opts.max_time && !hold.out_of_steps();
                     ++again) {
                    if (!hold.restart_at_zero(result.concentrations)) {
                        break;
                    }
                    hold.march(0.0, &left);
                }
                SteadyStateResult on = hold.make_result(false, left);
                result.sens_root_hold_steps += on.n_steps;
                result.sens_root_hold_time = hold.time();
                held_state = std::move(on.concentrations);
                bool failed = hold.integrator_failed();
                for (const double v : held_state) {
                    failed = failed || !std::isfinite(v);
                }
                return failed;
            };
            try {
                hold_failed = take_on(*effective);
                // As the solve itself does where the closed-form Jacobian
                // stops the integrator (issue #127): once more on differences.
                if (hold_failed && effective->jacobian == "auto" &&
                    ss_install_solver_jacobian(rhs, *effective)) {
                    SteadyStateOptions by_differences = *effective;
                    by_differences.jacobian = "fd";
                    hold_failed = take_on(by_differences);
                }
                held = !hold_failed;
            } catch (const std::exception &) {
                hold_failed = true;
            }
            // The run leaves the model where it ended.
            for (int i = 0; i < ns; ++i) {
                species[i].concentration = result.concentrations[i];
            }
        }
        compute_ss_sensitivity(model, rhs, result, opts.sensitivity_params, opts.jacobian, sub, dx0,
                               restore.saved, held ? &held_state : nullptr, hold_failed,
                               opts.max_time);
        // The observables and functions are those of the state that is
        // returned (issue #995): where the state was stepped on, the ones read
        // above are the solver's, and a species an assignment rule gives is
        // reported from them. (Z := 2·A came back 5.77e-11 beside the A of 1e-7
        // that the steps led to.)
        if (result.sens_root_newton_steps > 0) {
            for (int i = 0; i < ns; ++i) {
                species[i].concentration = result.concentrations[i];
            }
            if (engine != nullptr && !engine->agree_at(result.concentrations.data())) {
                throw RunRefused{std::make_exception_ptr(SensitivityUnsupported(
                    "steady_state(sensitivity_params=...): the root that Newton's method steps to "
                    "from the state the solve stopped at, where the derivatives are read, is on "
                    "the other side of a switch, and is no steady state there. Ask with a smaller "
                    "tol, so that the solve itself goes past the switch."))};
            }
            ss_read_outputs(model, rhs, result);
        }
        // GH #12 — project dY_ss/dp onto observables/functions for direct
        // d(output)/dp access (mirrors Result.output_sensitivities).
        ss_output_columns(model, rhs, result, opts.sensitivity_params);
    }

    // What `converged` was decided by, and under "scaled" the Newton step from
    // the state returned in its units (issue #1001). The residual test does not
    // take it: a Jacobian more per solve, by difference quotients where there
    // is no closed form, is not a cost of the parity path. Measured with the
    // Jacobian the answer came from: after the retry on differences, the
    // closed form that stopped the march read +inf at nn_xor.bngl's Newton
    // root, which the differenced one had accepted. (dY_ss/dp can step the
    // state on, so it is measured again where it is returned.)
    // A burst-free Newton solve under "scaled" is decided by the residual test
    // alone, and says so.
    result.criterion = (opts.criterion == "scaled" && method == "newton" && !opts.newton_burst)
                           ? "residual"
                           : opts.criterion;
    if (opts.criterion_by_distance && static_cast<int>(result.concentrations.size()) == ns &&
        !(effective == &opts && !distance_measured_at.empty() &&
          distance_measured_at == result.concentrations)) {
        result.newton_distance =
            ss_newton_distance(model, rhs, *effective, sub, result.concentrations.data());
    }

    // A function that moves with the clock has no steady value: what was read
    // is its value at t = 0 (issue #961). No rate reads one, or the model was
    // refused above. The sensitivity block is n_func rows or empty.
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const std::size_t n_func = result.function_values.size();
        const std::size_t np = n_func == 0 ? 0 : result.function_sensitivity.size() / n_func;
        for (const int f : written.functions_reading_clock()) {
            const auto fu = static_cast<std::size_t>(f);
            if (fu >= n_func) {
                continue;
            }
            result.function_values[fu] = nan;
            std::fill_n(result.function_sensitivity.begin() + static_cast<std::ptrdiff_t>(fu * np),
                        np, nan);
        }
    }

    return result;
}

SteadyStateResult find_steady_state(NetworkModel &model, const SteadyStateOptions &opts) {
    try {
        return ss_find(model, opts);
    } catch (const RunRefused &refusal) {
        std::rethrow_exception(refusal.why);
    }
}

} // namespace bngsim
