// bngsim/src/newton_guard.cpp — a CVODES Newton solve that has to have solved its equation
// (issue #1630). newton_guard.hpp says what is added and why.

#include "newton_guard.hpp"

#include "bngsim/fd_jacobian.hpp"

#include <sundials/sundials_nvector_senswrapper.h>
#include <sunnonlinsol/sunnonlinsol_newton.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef BNGSIM_SUNDIALS_COUNTS_ROUNDOFF_STEPS // a build that has CVODES' private headers
extern "C" int bngsim_cvodes_drop_to_order_one(void *cvode_mem, N_Vector positive,
                                               const long *far_off_y);
#endif

namespace bngsim {
namespace {

// A state that has moved by this factor since the Jacobian was taken has its solve judged by the
// residual. The derivative of a power law moves by at most about as much as its argument.
constexpr double kMoved = 10.0;
// The part of what is left that a correction takes off, below which its Jacobian was far too large.
constexpr double kTaken = 0.01;
// Less than this part of it is the rounding of two residuals, and nothing taken off.
constexpr double kNothing = 1e-10;
constexpr int kRescueIterations = 50;
constexpr double kSmallest = std::numeric_limits<double>::min();
// A pool is empty where it holds less than this of its tolerance and is drained at any value.
constexpr double kEmpty = 0.1;
// How often one may be found so before it comes above its tolerance again.
constexpr int kEmptied = 10;
// After how many rescues the order drops to 1.
constexpr int kRescues = 20;
constexpr int kNoRescue = std::numeric_limits<int>::min();

// Every vector here is a serial one, and a small model's step is short enough to feel a call.
double *data_of(N_Vector v) { return NV_DATA_S(v); }

SUNNonlinearSolverContent_Newton content(SUNNonlinearSolver nls) {
    return static_cast<SUNNonlinearSolverContent_Newton>(nls->content);
}

struct NlsGuard {
    SUNNonlinearSolver nls = nullptr;
    ~NlsGuard() {
        if (nls)
            SUNNonlinSolFree(nls);
    }
};

// The state the Jacobian in use was taken at. The state's solver and the columns' share both.
struct JacobianState {
    std::vector<double> y;
    bool known = false;
};

struct NewtonGuard {
    NlsGuard solver;
    std::shared_ptr<JacobianState> jacobian;
    bool columns = false; // the vectors hold the sensitivity columns
    void *cvode_mem = nullptr;
    int *starved = nullptr;
    const long *off_y = nullptr;
    const long *far_off_y = nullptr;
    const std::vector<char> *unread_rows = nullptr;
    CVRhsFn rhs = nullptr; // where the solver rescues: the rates
    sunindextype n = 0;

    SUNNonlinSolConvTestFn converged = nullptr;
    SUNNonlinSolSysFn residual_of = nullptr;
    SUNNonlinSolLSetupFn setup = nullptr;
    SUNNonlinSolLSolveFn linear_solve = nullptr;
    int (*solve)(SUNNonlinearSolver, N_Vector, N_Vector, N_Vector, sunrealtype, sunbooleantype,
                 void *) = nullptr;

    NVectorGuard before;         // the residual the last correction was solved for
    NVectorGuard after;          // the residual at a converged iterate
    NVectorGuard positive;       // each component's last positive value, for the rescue
    std::vector<double> iterate; // the rescue's state, held to full relative precision
    // The pool that ran out last, in the step to when, from what value, and how often.
    sunindextype emptied_at = -1;
    double emptied_t = 0.0;
    double emptied_from = 0.0;
    int emptied = 0;
    int rescues = 0;              // since the order last dropped
    int stale_setups = 0;         // of this solve
    bool unreadable = false;      // the rates were unreadable at some state of this integration
    bool may_be_unsolved = false; // the last residual was above the tolerances, and is in *before*
    N_Vector weights = nullptr;
    bool failed_reading = false; // this solve met a state its equation was not solved at
    bool no_reading = false;     // ... where the rates or their derivatives could not be read
    bool no_rates = false;       // ... where the rates could not

    // The state being solved for: CVODES' prediction and its work vector.
    N_Vector predicted = nullptr;
    N_Vector state = nullptr;
    N_Vector rates = nullptr; // CVODES' place for the rates at *state*, read by its setup
    N_Vector history = nullptr;
    double history_factor = 0.0;
    double gamma = 0.0;
    double t = 0.0;
    void *user_data = nullptr;

    // Most models' rates can be read at any state, and their runs are spared what only such a state
    // needs.
    bool met_unreadable() const { return unreadable || (off_y != nullptr && *off_y > 0); }

    bool read_system() {
        sunrealtype tn = 0.0, g = 0.0, rl1 = 0.0;
        if (CVodeGetNonlinearSystemData(cvode_mem, &tn, &predicted, &state, &rates, &g, &rl1,
                                        &history, &user_data) != CV_SUCCESS)
            return false;
        t = static_cast<double>(tn);
        gamma = static_cast<double>(g);
        history_factor = static_cast<double>(rl1);
        return true;
    }

    // At the start of a solve: a step to no later than the one that found the pool empty takes its
    // place, and the pool is as it was before. One that has come above its tolerance starts anew.
    void settle_emptied(N_Vector w) {
        double &last_positive = NV_Ith_S(static_cast<N_Vector>(positive), emptied_at);
        if (emptied_from > 0.0 && read_system()) {
            if (t <= emptied_t) {
                last_positive = emptied_from;
                --emptied;
            }
            emptied_from = 0.0;
        }
        if (last_positive * NV_Ith_S(w, emptied_at) > 1.0)
            emptied_at = -1;
    }
};

// Calls judge(k) for each vector the solve holds, one per sensitivity column, until one is true.
template <class Judge> bool any_part(const NewtonGuard &g, Judge &&judge) {
    const int parts = g.columns ? NV_NVECS_SW(g.before.v) : 1;
    for (int k = 0; k < parts; ++k)
        if (judge(k))
            return true;
    return false;
}

N_Vector part(const NewtonGuard &g, N_Vector v, int k) { return g.columns ? NV_VEC_SW(v, k) : v; }

// Whether a component of the residual `v` is above its tolerance, by the little less that a
// correction which takes next to nothing off leaves of it. Every iterate of every solve asks.
bool above_tolerance(const NewtonGuard &g, N_Vector v) {
    return any_part(g, [&](int k) {
        const double *b = data_of(part(g, v, k));
        const double *w = data_of(part(g, g.weights, k));
        const sunindextype n = g.n;
        std::int64_t above = 0;
        for (sunindextype i = 0; i < n; ++i)
            above |= static_cast<std::int64_t>(std::abs(b[i]) * w[i] > 1.0 - 2.0 * kTaken);
        return above != 0;
    });
}

// Each positive component of `y` that is more than the rounding of `scale` is where a rescue
// starts it.
void note_positive(NewtonGuard &g, const double *y, const double *scale) {
    double *last_positive = data_of(g.positive);
    for (sunindextype i = 0; i < g.n; ++i)
        if (y[i] > 1e-13 * std::abs(scale[i]))
            last_positive[i] = y[i];
}

// The functions CVODES gave the solver take CVODES' memory; the solver is run with the guard in its
// place, and these hand each its own.

int counted_residual(N_Vector correction, N_Vector out, void *guard) {
    NewtonGuard &g = *static_cast<NewtonGuard *>(guard);
    const int flag = g.residual_of(correction, out, g.cvode_mem);
    if (flag == 0) {
        g.may_be_unsolved = above_tolerance(g, out);
        if (g.may_be_unsolved)
            any_part(g, [&](int k) {
                const double *b = data_of(part(g, out, k));
                std::copy(b, b + g.n, data_of(part(g, g.before, k)));
                return false;
            });
    } else if (flag > 0) {
        g.failed_reading = true;
        g.no_reading = true;
        g.no_rates = true;
        g.unreadable = true;
        // The prediction itself cannot be read. Unless the Jacobian is marked current, CVODES'
        // solver reads the same state again, and again.
        if (content(g.solver.nls)->curiter == 0)
            content(g.solver.nls)->jcur = SUNTRUE;
    }
    return flag;
}

int passed_solve(N_Vector b, void *guard) {
    const NewtonGuard &g = *static_cast<NewtonGuard *>(guard);
    return g.linear_solve(b, g.cvode_mem);
}

int noted_setup(sunbooleantype jbad, sunbooleantype *jcur, void *guard) {
    NewtonGuard &g = *static_cast<NewtonGuard *>(guard);
    if (!g.read_system())
        return CV_MEM_NULL;
    if (g.rhs != nullptr && !g.met_unreadable()) {
        const double *y = data_of(g.state);
        note_positive(g, y, y);
    }
    const int flag = g.setup(jbad, jcur, g.cvode_mem);
    if (flag > 0) {
        // The rates' derivatives cannot be read here. CVODES' solver asks for the setup again as
        // long as the Jacobian is not marked current, without end.
        g.failed_reading = true;
        g.no_reading = true;
        *jcur = SUNTRUE;
        return flag;
    }
    if (flag == 0 && *jcur) {
        const double *y = data_of(g.state);
        std::copy(y, y + g.n, g.jacobian->y.begin());
        g.jacobian->known = true;
    } else if (flag == 0 && jbad && ++g.stale_setups > 1) {
        // The first call after a change of the step size may keep the old one. The next takes a
        // new one, but for a step cut to nothing: CVODES never calls that Jacobian current.
        *jcur = SUNTRUE;
    }
    return flag;
}

// Whether component `i` moved, since the Jacobian was taken, by so much that its rates can be of
// another steepness here, or went below 0.
bool moved(const NewtonGuard &g, const double *now, sunindextype i) {
    const double then = g.jacobian->y[static_cast<std::size_t>(i)];
    const double a = std::abs(then), b = std::abs(now[i]);
    return b > kMoved * a || a > kMoved * b || (now[i] < 0.0 && then >= 0.0);
}

// Whether the last correction, which took the residual from *before* to *after*, says that a
// component that moved is not solved for: what is left is above its tolerance, next to nothing was
// taken off, and at that rate the component is still off by more than its tolerance. That is what
// a Jacobian far too large does.
bool unsolved(const NewtonGuard &g, const double *now, N_Vector after, N_Vector before,
              N_Vector correction, N_Vector weights) {
    const double *a = data_of(after), *b = data_of(before);
    const double *d = data_of(correction), *w = data_of(weights);
    for (sunindextype i = 0; i < g.n; ++i) {
        const double left = std::abs(a[i]) * w[i], taken = std::abs(b[i] - a[i]);
        if (left > 1.0 && taken < kTaken * std::abs(a[i]) &&
            (taken <= kNothing * std::abs(a[i]) || left * std::abs(d[i]) > taken) &&
            moved(g, now, i))
            return true;
    }
    return false;
}

int judged_convergence(SUNNonlinearSolver nls, N_Vector correction, N_Vector last, sunrealtype tol,
                       N_Vector weights, void *guard) {
    NewtonGuard &g = *static_cast<NewtonGuard *>(guard);
    const int flag = g.converged(nls, correction, last, tol, weights, g.cvode_mem);
    if (flag != 0 || !g.jacobian->known)
        return flag;
    if (g.may_be_unsolved && g.read_system()) {
        // Where CVODES' residual reads the state.
        const double *now = data_of(g.state);
        if (!g.columns) {
            const double *p = data_of(g.predicted), *c = data_of(correction);
            for (sunindextype i = 0; i < g.n; ++i)
                g.iterate[static_cast<std::size_t>(i)] = p[i] + c[i];
            now = g.iterate.data();
        }
        const bool elsewhere = any_part(g, [&](int k) {
            const double *b = data_of(part(g, g.before, k));
            const double *d = data_of(part(g, last, k));
            const double *w = data_of(part(g, weights, k));
            // A correction takes off itself at least, where the rates hold the component back.
            for (sunindextype i = 0; i < g.n; ++i)
                if (std::abs(b[i]) * w[i] > 1.0 - 2.0 * kTaken &&
                    std::abs(d[i]) < 2.0 * kTaken * std::abs(b[i]) && moved(g, now, i))
                    return true;
            return false;
        });
        if (elsewhere) {
            const int read = g.residual_of(correction, g.after, g.cvode_mem);
            if (read < 0)
                return read;
            if (read > 0 || any_part(g, [&](int k) {
                    return unsolved(g, now, part(g, g.after, k), part(g, g.before, k),
                                    part(g, last, k), part(g, weights, k));
                })) {
                g.failed_reading = true;
                return SUN_NLS_CONV_RECVR;
            }
        }
    }
    if (g.rhs != nullptr && g.met_unreadable() && g.read_system()) {
        const double *p = data_of(g.predicted), *c = data_of(correction);
        for (sunindextype i = 0; i < g.n; ++i)
            g.iterate[static_cast<std::size_t>(i)] = p[i] + c[i];
        note_positive(g, g.iterate.data(), p);
    }
    return 0;
}

// While one lives, a difference quotient steps on each component's own size alone.
struct OwnStep {
    OwnStep() { dq_steps_on_own_size() = true; }
    ~OwnStep() { dq_steps_on_own_size() = false; }
    OwnStep(const OwnStep &) = delete;
    OwnStep &operator=(const OwnStep &) = delete;
};

int drop_the_order(NewtonGuard &g, N_Vector weights) {
#ifdef BNGSIM_SUNDIALS_COUNTS_ROUNDOFF_STEPS
    // A state below 0 by more than the tolerances is there for a reason; its last positive value
    // would be a jump.
    double *last_positive = data_of(g.positive);
    const double *w = data_of(weights);
    double *usable = data_of(g.after);
    for (sunindextype i = 0; i < g.n; ++i)
        usable[i] = last_positive[i] * w[i] < 0.1 ? last_positive[i] : 0.0;
    return bngsim_cvodes_drop_to_order_one(g.cvode_mem, g.after, g.far_off_y);
#else
    (void)g;
    (void)weights;
    return 0;
#endif
}

// Whether component i of y is taken from however little there is of it: its rate at the smallest
// double, on the branches in force. Negative where the run has to stop.
int is_drained_at_any_value(NewtonGuard &g, const std::vector<double> &y, sunindextype i) {
    std::copy(y.begin(), y.end(), data_of(g.state));
    data_of(g.state)[i] = kSmallest;
    const int flag = g.rhs(g.t, g.state, g.rates, g.user_data);
    if (flag != 0)
        return flag < 0 ? -1 : 0;
    return static_cast<int>(data_of(g.rates)[i] <= 0.0);
}

// Solves the step's equation from the last positive state. 0 where it is solved, with the
// correction in *correction*; negative where a rate function failed for good; kNoRescue otherwise.
int rescue(NewtonGuard &g, N_Vector correction, N_Vector weights, double tol) {
    SUNNonlinearSolverContent_Newton c = content(g.solver.nls);
    const double *p = data_of(g.predicted);
    const double *w = data_of(weights);
    double *last_positive = data_of(g.positive);
    double *cor = data_of(correction);
    double *step = data_of(c->delta);
    std::vector<double> &y = g.iterate;
    for (sunindextype i = 0; i < g.n; ++i)
        y[static_cast<std::size_t>(i)] =
            p[i] <= 0.0 && last_positive[i] > 0.0 ? last_positive[i] : p[i];
    const OwnStep steps;
    sunindextype empty = -1, fed = -1;
    for (int it = 0; it < kRescueIterations; ++it) {
        // The rates at y itself. CVODES' own residual reads them at the prediction plus the
        // correction, whose rounding is coarser than a root near 0.
        std::copy(y.begin(), y.end(), data_of(g.state));
        const long far_before = g.far_off_y != nullptr ? *g.far_off_y : 0;
        int flag = g.rhs(g.t, g.state, g.rates, g.user_data);
        if (flag != 0)
            return flag < 0 ? CV_RHSFUNC_FAIL : kNoRescue;
        if (g.far_off_y != nullptr && *g.far_off_y != far_before)
            return kNoRescue;
        const double *f = data_of(g.rates), *z = data_of(g.history);
        for (sunindextype i = 0; i < g.n; ++i)
            step[i] =
                g.history_factor * z[i] + (y[static_cast<std::size_t>(i)] - p[i]) - g.gamma * f[i];
        double off = 0.0;
        for (sunindextype i = 0; i < g.n; ++i)
            off = std::max(off, std::abs(step[i]) * w[i]);
        // Twice: the first call after a change of the step size takes no new Jacobian.
        g.stale_setups = 0;
        sunbooleantype current = SUNFALSE;
        for (int k = 0; k < 2 && !current; ++k) {
            flag = g.setup(SUNTRUE, &current, g.cvode_mem);
            if (flag != 0)
                return flag < 0 ? flag : kNoRescue;
        }
        if (!current)
            return kNoRescue;
        g.jacobian->y = y;
        g.jacobian->known = true;
        N_VScale(-1.0, c->delta, c->delta);
        flag = g.linear_solve(c->delta, g.cvode_mem);
        if (flag != 0)
            return flag < 0 ? flag : kNoRescue;
        bool done = true;
        for (sunindextype i = 0; i < g.n; ++i) {
            double &v = y[static_cast<std::size_t>(i)];
            const double d = step[i];
            if (i == empty)
                continue;
            if (!std::isfinite(d))
                return kNoRescue;
            if (v > 0.0 && v + d <= 0.0) {
                // One that overshoots every double comes back from the smallest, and a root below
                // that one leaves it there.
                if (v <= kSmallest)
                    return kNoRescue;
                if (empty < 0 && i != fed && v * w[i] <= kEmpty) {
                    const int drained = is_drained_at_any_value(g, y, i);
                    if (drained < 0)
                        return CV_RHSFUNC_FAIL;
                    if (drained > 0) {
                        // One that came back is emptied at order 1. A history of more steps holds
                        // how fast it fell, and carries it past 0 and back without end, in steps
                        // that never grow.
                        const int dropped = g.emptied > 0 ? drop_the_order(g, weights) : 0;
                        if (dropped != 0)
                            return dropped < 0 ? CV_RHSFUNC_FAIL : SUN_NLS_CONV_RECVR;
                        empty = i;
                        v = kSmallest;
                        done = false;
                        continue;
                    }
                    fed = i;
                }
                v = std::max(v * std::exp(std::max(d / v, -700.0)), kSmallest);
                done = false;
            } else {
                v += d;
                if (std::abs(d) > 1e-3 * std::abs(v) &&
                    (std::abs(d) * w[i] > 1e-3 * tol || off > 0.1 * tol))
                    done = false;
            }
        }
        if (!done)
            continue;
        // A pool that nothing feeds stays empty. One that comes back from 0 only to run out again
        // is fed, and balances at a value no double holds.
        if (empty >= 0) {
            g.emptied = g.emptied_at == empty ? g.emptied + 1 : 1;
            g.emptied_at = empty;
            g.emptied_t = g.t;
            g.emptied_from = last_positive[empty];
            last_positive[empty] = 0.0;
            if (g.starved != nullptr)
                *g.starved = static_cast<int>(empty);
            if (g.emptied > kEmptied)
                return kNoRescue;
        }
        for (sunindextype i = 0; i < g.n; ++i) {
            double &v = y[static_cast<std::size_t>(i)];
            if (i == empty)
                v = 0.0;
            cor[i] = v - p[i];
            // CVODES keeps the state as the prediction plus the correction. One lost in that sum's
            // rounding stays on its side of 0.
            if (v > 0.0 && p[i] + cor[i] <= 0.0)
                cor[i] = std::nextafter(-p[i], std::numeric_limits<double>::infinity());
            if (v > 0.0)
                last_positive[i] = v;
        }
        g.jacobian->y = y;
        g.jacobian->known = true;
        // CVODES reads the correction's norm from its own convergence test.
        c->curiter = 1;
        if (g.converged(g.solver.nls, correction, c->delta, tol, weights, g.cvode_mem) != 0)
            return kNoRescue;
        c->jcur = SUNFALSE;
        return 0;
    }
    return kNoRescue;
}

// The rescue at the order the step has. Where it finds nothing, the order drops to 1, in a step
// CVODES cuts: a formula of higher order can have no root above 0. kNoRescue at order 1 already.
int solve_from_above(NewtonGuard &g, N_Vector correction, N_Vector weights, double tol) {
    // A pool that balances near its tolerance can go below 0 and be put back without end, on a
    // history of several steps that carries it past and back.
    const bool hops = ++g.rescues > kRescues;
    const int rescued = hops ? kNoRescue : rescue(g, correction, weights, tol);
    if (rescued != kNoRescue)
        return rescued;
    g.rescues = 0;
    const int dropped = drop_the_order(g, weights);
    if (dropped == 0)
        return hops ? rescue(g, correction, weights, tol) : kNoRescue;
    return dropped < 0 ? CV_RHSFUNC_FAIL : SUN_NLS_CONV_RECVR;
}

// Whether a component now below 0, whose own rate had to be read at another state there, has a rate
// that differs above 0 by something the step's tolerance sees. The power 2.5 of a species that
// fades away is read at 0 too, and nothing turns on it. After `rhs` at g.state, whose rates are in
// g.rates.
bool is_steep_at_zero(NewtonGuard &g) {
    const double *y = data_of(g.state), *last_positive = data_of(g.positive);
    bool asked = false;
    for (sunindextype i = 0; i < g.n && !asked; ++i)
        asked =
            y[i] < 0.0 && last_positive[i] > 0.0 && (*g.unread_rows)[static_cast<std::size_t>(i)];
    if (!asked)
        return false;
    const std::vector<char> rows = *g.unread_rows;
    double *f = data_of(g.after);
    std::copy(data_of(g.rates), data_of(g.rates) + g.n, f);
    std::copy(y, y + g.n, g.iterate.begin());
    double *above = data_of(g.state);
    for (sunindextype i = 0; i < g.n; ++i)
        if (above[i] < 0.0 && last_positive[i] > 0.0)
            above[i] = last_positive[i];
    if (g.rhs(g.t, g.state, g.rates, g.user_data) != 0)
        return true;
    for (sunindextype i = 0; i < g.n; ++i)
        if (g.iterate[static_cast<std::size_t>(i)] < 0.0 && last_positive[i] > 0.0 &&
            rows[static_cast<std::size_t>(i)] &&
            g.gamma * std::abs(data_of(g.rates)[i] - f[i]) * data_of(g.weights)[i] > 0.01)
            return true;
    return false;
}

// After a solve that converged. Where it put a component below 0 that was above it, and the rates
// cannot be read there but at another state, the step's equation is solved again from above 0. 0
// where the solution stands, or was replaced.
int mend_below_zero(NewtonGuard &g, N_Vector correction, N_Vector weights, double tol) {
    const double *p = data_of(g.predicted), *c = data_of(correction);
    double *last_positive = data_of(g.positive);
    if (g.off_y == nullptr || g.unread_rows == nullptr)
        return 0;
    int below = 0;
    for (sunindextype i = 0; i < g.n; ++i)
        below |= static_cast<int>(p[i] + c[i] < 0.0) & static_cast<int>(last_positive[i] > 0.0);
    if (below == 0)
        return 0;
    N_VLinearSum(1.0, g.predicted, 1.0, correction, g.state);
    const long so_far = *g.off_y;
    const int flag = g.rhs(g.t, g.state, g.rates, g.user_data);
    if (flag < 0)
        return CV_RHSFUNC_FAIL;
    if (flag > 0 || (*g.off_y != so_far && is_steep_at_zero(g))) {
        const std::vector<double> stands(c, c + g.n);
        const int solved = solve_from_above(g, correction, weights, tol);
        if (solved != kNoRescue)
            return solved;
        std::copy(stands.begin(), stands.end(), data_of(correction));
    }
    // It stands, and is not asked about again until the component is back above 0.
    for (sunindextype i = 0; i < g.n; ++i)
        if (p[i] + c[i] < 0.0)
            last_positive[i] = 0.0;
    return 0;
}

// Whether a solve that failed on a reading has to do with a component running out: one last above 0
// that the prediction or the last state read has at 0 or below or, where the rates could be read,
// that is predicted to fall, or below its tolerance. A solution that grows past every bound, or
// ln(1 - A) as A comes to 1, has none, and there the failure is CVODES' to count: rescued, such a
// run went on in steps that no longer move the time.
bool runs_out(const NewtonGuard &g) {
    const double *p = data_of(g.predicted), *y = data_of(g.state), *w = data_of(g.weights);
    const double *last_positive = data_of(g.positive);
    for (sunindextype i = 0; i < g.n; ++i)
        if (last_positive[i] > 0.0 &&
            (p[i] <= 0.0 || y[i] <= 0.0 ||
             (!g.no_rates && (p[i] < last_positive[i] || p[i] * w[i] <= 1.0))))
            return true;
    return false;
}

int guarded_solve(SUNNonlinearSolver nls, N_Vector y0, N_Vector correction, N_Vector weights,
                  sunrealtype tol, sunbooleantype call_setup, void * /*cvode_mem*/) {
    NewtonGuard &g = *static_cast<NewtonGuard *>(content(nls)->ctest_data);
    if (g.emptied_at >= 0)
        g.settle_emptied(weights);
    g.weights = weights;
    g.may_be_unsolved = false;
    g.failed_reading = false;
    g.no_rates = false;
    g.no_reading = false;
    g.stale_setups = 0;
    const int flag = g.solve(nls, y0, correction, weights, tol, call_setup, &g);
    if (flag == 0 && g.starved != nullptr)
        *g.starved = -1; // what stops the run after this is something else
    if (flag == 0 && (g.rhs == nullptr || !g.met_unreadable()))
        return 0;
    if (!g.read_system())
        return flag;
    if (flag == 0)
        return mend_below_zero(g, correction, weights, static_cast<double>(tol));
    if (flag < 0 || g.rhs == nullptr || !g.failed_reading || (g.no_reading && !runs_out(g)))
        return flag;
    const int solved = solve_from_above(g, correction, weights, static_cast<double>(tol));
    return solved != kNoRescue ? solved : flag;
}

SUNErrCode keep_setup(SUNNonlinearSolver nls, SUNNonlinSolLSetupFn setup) {
    auto &g = *static_cast<NewtonGuard *>(content(nls)->ctest_data);
    g.setup = setup;
    content(nls)->LSetup = setup != nullptr ? noted_setup : nullptr;
    return SUN_SUCCESS;
}

SUNErrCode keep_solve(SUNNonlinearSolver nls, SUNNonlinSolLSolveFn solve) {
    static_cast<NewtonGuard *>(content(nls)->ctest_data)->linear_solve = solve;
    content(nls)->LSolve = passed_solve;
    return SUN_SUCCESS;
}

std::shared_ptr<NewtonGuard> make_guard(CvodeMemGuard &mem, SUNNonlinearSolver nls, N_Vector like,
                                        N_Vector y) {
    auto g = std::make_shared<NewtonGuard>();
    g->solver.nls = nls;
    if (nls == nullptr)
        throw std::runtime_error("The Newton solver could not be created");
    g->cvode_mem = mem.mem;
    g->n = NV_LENGTH_S(y);
    g->before = NVectorGuard(N_VClone(like));
    g->after = NVectorGuard(N_VClone(like));
    if (!g->before || !g->after)
        throw std::runtime_error("N_VClone failed for the Newton solver's residuals");
    return g;
}

// After CVODES has given the solver its functions: puts the guard's in their place.
void take_over(const std::shared_ptr<NewtonGuard> &g, CvodeMemGuard &mem) {
    SUNNonlinearSolver nls = g->solver.nls;
    SUNNonlinearSolverContent_Newton c = content(nls);
    g->residual_of = c->Sys;
    g->converged = c->CTest;
    g->solve = nls->ops->solve;
    c->Sys = counted_residual;
    c->CTest = judged_convergence;
    c->ctest_data = g.get();
    nls->ops->solve = guarded_solve;
    // CVODES sets these at each start of an integration.
    nls->ops->setlsetupfn = keep_setup;
    nls->ops->setlsolvefn = keep_solve;
    mem.kept.push_back(g);
}

} // namespace

void restart_guard(CvodeMemGuard &mem, N_Vector y) {
    for (const std::shared_ptr<void> &kept : mem.kept) {
        NewtonGuard &g = *static_cast<NewtonGuard *>(kept.get());
        g.jacobian->known = false;
        g.unreadable = false;
        g.emptied_at = -1;
        g.emptied = 0;
        g.emptied_from = 0.0;
        g.rescues = 0;
        if (g.positive)
            N_VScale(1.0, y, g.positive);
    }
}

void restart_guard_clock(CvodeMemGuard &mem, double t) {
    for (const std::shared_ptr<void> &kept : mem.kept)
        static_cast<NewtonGuard *>(kept.get())->emptied_t -= t;
}

void guard_newton(CvodeMemGuard &mem, CVRhsFn rhs, N_Vector y, int *starved, const long *off_y,
                  const long *far_off_y, const std::vector<char> *unread_rows) {
    auto g = make_guard(mem, SUNNonlinSol_Newton(y, y->sunctx), y, y);
    g->jacobian = std::make_shared<JacobianState>();
    g->jacobian->y.resize(static_cast<std::size_t>(g->n));
    g->rhs = rhs;
    g->starved = starved;
    g->off_y = off_y;
    g->far_off_y = far_off_y;
    g->unread_rows = unread_rows;
    g->iterate.resize(static_cast<std::size_t>(g->n));
    g->positive = NVectorGuard(N_VClone(y));
    if (!g->positive)
        throw std::runtime_error("N_VClone failed for the Newton solver's start");
    N_VScale(1.0, y, g->positive);
    if (CVodeSetNonlinearSolver(mem, g->solver.nls) != CV_SUCCESS)
        throw std::runtime_error("CVodeSetNonlinearSolver failed");
    take_over(g, mem);
}

void guard_newton_sens(CvodeMemGuard &mem, int n_sens, int sens_method, N_Vector y) {
    const bool together = sens_method == CV_SIMULTANEOUS;
    const int count = together ? n_sens + 1 : n_sens;
    NVectorGuard like(N_VNew_SensWrapper(count, y));
    if (!like)
        throw std::runtime_error("N_VNew_SensWrapper failed");
    auto g = make_guard(mem, SUNNonlinSol_NewtonSens(count, y, y->sunctx), like, y);
    g->columns = true;
    g->jacobian = std::static_pointer_cast<NewtonGuard>(mem.kept.front())->jacobian;
    const int flag = together ? CVodeSetNonlinearSolverSensSim(mem, g->solver.nls)
                              : CVodeSetNonlinearSolverSensStg(mem, g->solver.nls);
    if (flag != CV_SUCCESS)
        throw std::runtime_error("CVodeSetNonlinearSolverSens failed: " + std::to_string(flag));
    take_over(g, mem);
}

} // namespace bngsim
