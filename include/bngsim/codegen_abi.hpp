// bngsim/include/bngsim/codegen_abi.hpp — the codegen .so / MIR-JIT calling contract
//
// The C source emitted by ``bngsim/python/bngsim/_codegen.py`` exports a fixed
// set of symbols with a fixed set of signatures, and passes state through two
// plain structs whose FIELD ORDER IS PART OF THE ABI. Both the CVODES simulator
// (src/cvode_simulator.cpp) and the steady-state solver (src/steady_state.cpp)
// resolve those symbols, so the declarations live here rather than being
// duplicated per translation unit — a divergence between two copies of an ABI
// struct is silent memory corruption, not a compile error.
//
// Anything added here must mirror the emitter. The current contract:
//
//   bngsim_codegen_rhs        (generate_rhs_from_model)  — dx/dt
//   bngsim_codegen_sens_rhs   (generate_sens_from_model) — ySdot = J·yS + ∂f/∂p_iS
//   bngsim_codegen_sens_term_scale (same emitter)     — Σ|term| per row of ∂f/∂p_iS
//   bngsim_codegen_jac        (generate_jacobian_*)   — dense column-major J
//   bngsim_codegen_jac_sparse (generate_jacobian_*)   — CSC value array
//   bngsim_codegen_outputs    (generate_outputs_*)    — observable/function values
//   bngsim_codegen_output_sens(generate_output_sens_*)— d(output)/dθ
//
// Only the RHS is mandatory; every other symbol is resolved with try_symbol and
// may be absent (a Functional/MM model has no analytical sens RHS, a model
// without a complete analytical Jacobian has no compiled Jacobian, etc.).
//
// ─── The int return value, and why two consumers ignore it ───────────────────
//
// Every function here returns int, and the intended meaning is CVODES': 0 on
// success, > 0 recoverable (retry the step), < 0 unrecoverable. Nothing has ever
// returned anything else. `return 0;` is the ONLY return statement the emitter
// produces, in every exported function and on every branch it has — dense and
// CSC Jacobian, flat and GH #165 chunked, Elementary / Michaelis-Menten /
// Functional. There is no early exit to carry an error out of: a domain problem
// shows up as a non-finite value in the output buffer, which is what the
// callers' jac_has_nonfinite / rhs_has_nonfinite clamp retries exist to catch.
//
// So the consumers split, deliberately, and neither side is an oversight:
//
//   * cvode_simulator.cpp propagates it (cvode_codegen_rhs,
//     cvode_codegen_dense_jac, cvode_codegen_sparse_jac all `return rc`). They
//     are CVODE callbacks whose signature already has the channel, so honoring
//     it costs one line.
//   * steady_state.cpp does NOT (SteadyStateRhs::eval, ::fill_dense_jacobian,
//     ::fill_sparse_jacobian are void). Those are library methods with five
//     callers between them, one of which — ss_fill_state_jacobian, shared by
//     dY_ss/dp and the issue #78 certificate — has no error channel to forward
//     to. Threading one through for a code that cannot be produced would add a
//     failure path nothing can reach and nothing can test.
//
// **If you ever emit a nonzero return, that split stops being safe** and
// steady_state.cpp's three methods have to grow the channel. The invariant is
// pinned rather than merely written down here:
// python/tests/test_codegen_jacobian.py::test_emitted_c_has_no_nonzero_return
// fails on the first `return 1;` anyone adds, and says what to fix.

#pragma once

namespace bngsim {

// Tfun callback type: invoked by the codegen .so to evaluate a table function at
// the given index value. ctx is opaque on the .so side; callers set it to the
// owning NetworkModel pointer.
using CodegenTfunEvalFn = double (*)(int tf_id, double x, void *ctx);

// Lightweight struct matching the CodegenUserData layout expected by the .so.
// MUST mirror the typedef emitted by _codegen.py (generate_rhs_from_model). Field order
// is part of the ABI contract between the codegen .so and its callers.
struct CodegenUserDataForSO {
    double *param_values;
    void *tfun_ctx;
    CodegenTfunEvalFn tfun_eval;
};

// The user_data struct the codegen *sensitivity* RHS expects. Mirrors the
// CodegenSensUserData typedef emitted by generate_sens_from_model; same ABI caveat.
struct CodegenSensUserDataForSO {
    double *param_values;
    int *plist; // plist[iS] = parameter index for sensitivity direction iS
    int n_sens;
};

// dx/dt. Reads parameters from CodegenUserDataForSO::param_values (NOT from the
// model object), zeroes fixed-species rows itself.
using CodegenRhsFn = int (*)(double t, double *y, double *ydot, void *user_data);

// CVSensRhs1Fn-compatible: ySdot = J(t,y)·yS + ∂f/∂p_{plist[iS]}. user_data is a
// CodegenSensUserDataForSO. tmp1/tmp2 are unused by the current emitter but are
// part of the CVODES signature.
//
// Note for non-CVODES callers: passing an all-zero yS makes the J·yS term vanish,
// so ySdot comes back as the bare analytical ∂f/∂p column — which is how the
// steady-state solver gets ∂f/∂p without differencing anything.
using CodegenSensRhsFn = int (*)(int Ns, double t, double *y, double *ydot, int iS, double *yS,
                                 double *ySdot, void *user_data, double *tmp1, double *tmp2);

// Issue #177: scale_out[i] = Σ|term| over the very contributions the function
// above sums into row i of ∂f/∂p_{plist[iS]} — the magnitude of the arithmetic
// behind a value, which the value itself does not carry. ε·scale_out[i] is the
// roundoff of that row, and a sensitivity absolute tolerance set below it asks
// for accuracy float64 does not have, so CVODES shrinks h without bound.
//
// Emitted alongside bngsim_codegen_sens_rhs and takes the same
// CodegenSensUserDataForSO, so wherever the analytic sensitivity RHS is
// resolved this is too. Resolved with try_symbol like everything else here: a
// .so built before v28 of the emitter simply does not have it, and the caller
// then keeps the unfloored tolerance rather than failing to load.
using CodegenSensTermScaleFn = int (*)(int Ns, double t, double *y, int iS, double *scale_out,
                                       void *user_data);

// Issue #545: comoving sensitivity columns. For a parameter p that moves a clock
// crossing at c = ∂t*/∂p, the column V = S + c·f — clock rows left at zero — obeys
// V' = J·V + β, where β is the derivative of f along p and every clock together.
// Where f carries a power of a base that vanishes at that crossing, ∂f/∂p is
// unbounded past it and β is not, so the solver integrates V from such a crossing
// to the next restart and reads S = V − c·f wherever S is wanted.
//
// bngsim_codegen_sens_rhs_comoving and bngsim_codegen_sens_term_scale_comoving
// have the two signatures above and take the same CodegenSensUserDataForSO, but
// read plist[iS] as a comoving case index (>= N_PARAMS) instead of a parameter.
// bngsim_codegen_comoving_case(iP, k, p, &c) returns parameter iP's k-th case and
// its c, or -1 past the last; a case is entered only at a crossing whose ∂t*/∂p
// matches that c. bngsim_codegen_comoving_clock(k) returns the k-th unit-rate
// clock species, or -1 past the last. All four are resolved with try_symbol, and a
// .so that lacks any of them keeps every column plain.
using CodegenComovingCaseFn = int (*)(int iP, int k, const double *p, double *c_out);
using CodegenComovingClockFn = int (*)(int k);
// Issue #760: bngsim_codegen_comoving_approach(case, p) says what a case's
// singular powers are doing at the parameter values p, as bits.
//   1: its crossing is approached through one, the closing edge of a window
//      `(1-s)^(a-1)` with an exponent under 1 that is not 0. The forcing of the
//      plain column is unbounded BEFORE that crossing, so the solver puts such a
//      column in its frame at a stop it takes short of it.
//   2: every power the case has closes at its crossing, with an exponent of 1
//      or more at these values. The frame is of no use, and the column stays
//      plain.
//   4: a power of the case, opening or closing, has an exponent under 1 at
//      these values, 0 included. The forcing of the plain column is unbounded at
//      that crossing, or is 0·∞ there (issue #958). Read only to refuse a run
//      whose column needs a frame it cannot have.
// Resolved with try_symbol; a .so without it enters only at the crossing.
using CodegenComovingApproachFn = int (*)(int case_idx, const double *p);
// Issue #948: bngsim_codegen_counter_power(k, p) returns the k-th of the
// counter clock species that a rate law has a singular power of at the
// parameter values p, and -1 past the last. A power of a counter is singular
// with an exponent between 0 and 1, and with one under 0 where its base is 0 at
// a condition the same law has on that counter: a pole on the window's own
// edge. Where that is not worked out (a condition that is not linear in the
// counter, or reads a state, a selection or the counter under another name; a
// base that holds a selection) it is taken to be. A species none of whose
// powers is singular at p is not counted. Read
// off the powers themselves, so it is emitted for a model with no comoving case
// too. Resolved with try_symbol.
using CodegenCounterPowerFn = int (*)(int k, const double *p);
// Issue #1003: bngsim_codegen_edge_without_case(iP, t, p) is 1 where parameter
// iP moves the edge of a power that is singular at the parameter values p, has
// no comoving case that removes that power from its column, and the crossing
// at the time t is that edge: the power's base is 0 there to rounding. 0
// otherwise. The shift a case is entered at has to be a number over p alone;
// for a parameter in the denominator or the scale of the edge's time, or under
// a base that is not linear in the time, it is not, and the generator makes no
// case. A column of such a parameter is refused at such a crossing. Where the
// base cannot be asked at t (it reads a counter or a state), every crossing is
// taken to be its edge. Emitted with or without a comoving case, and listed by
// name (every parameter a singular power's base reads, at every crossing) for
// a model whose plan of cases ended early. Resolved with try_symbol; a .so
// without it refuses nothing.
using CodegenEdgeWithoutCaseFn = int (*)(int iP, double t, const double *p);

// Issue #2054: whether branch slot iP of a held copy (the index of its
// parameter) switches a power of the time, or of a counter, that is singular
// at the parameter values p (an exponent under 1) on or off, and the crossing
// at the time t is that power's edge: its base is 0 there to rounding, or
// cannot be asked (it reads a counter or a state). It gives the sides of the
// crossing such powers are on, as bits: 1 before it (a closing power), 2
// after it (an opening one), 3 both (where the side cannot be told); 0 where
// the slot switches none. A comoving frame removes from its column the powers
// whose edge moves at its own c, so a column in a frame on that side of an
// instant where another slot flips such a power, and moves it at another
// rate, keeps that power's unbounded forcing. Emitted with the comoving cases
// of a held copy. Resolved with try_symbol; a .so without
// it refuses nothing.
using CodegenSlotPowerFn = int (*)(int iP, double t, const double *p);

// Dense analytical Jacobian into an n×n COLUMN-MAJOR buffer
// (jac[j*n + i] = ∂f_i/∂x_j). The emitted C memsets the buffer itself.
using CodegenJacFn = int (*)(double t, double *y, double *jac_colmajor, void *user_data);

// Sparse (CSC) analytical Jacobian: fills the nnz-length value array indexed by
// the model's sparsity pattern. The emitted C memsets the array itself.
using CodegenJacSparseFn = int (*)(double t, double *y, double *jac_data, void *user_data);

// Observable / expression value evaluator: fills obs_out[N_OBS], func_out[N_FUNC].
using CodegenOutputsFn = int (*)(double t, double *y, double *obs_out, double *func_out,
                                 void *user_data);

// Observable + expression output-sensitivity evaluator (GH #198):
// func_sens_out[c*N_FUNC + m] = d func_m/dθ_c from the per-column state
// sensitivities. plist[c] is the differentiated parameter index for a parameter
// column (>= N_PARAMS marks an IC column, which skips the parameter term).
using CodegenOutputSensFn = int (*)(double t, const double *y, const double *p,
                                    const double *const *state_sens, const int *plist, int n_sens,
                                    double *obs_sens_out, double *func_sens_out, void *user_data);

} // namespace bngsim
