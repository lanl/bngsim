// bngsim/src/newton_guard.hpp — a CVODES Newton solve that has to have solved its equation
// (issue #1630).
//
// CVODES judges a Newton iteration by the size of its correction, and keeps one Jacobian for up to
// 50 steps. A Jacobian far too large makes every correction almost nothing, so the iteration
// "converges" at once on the predictor, the error test passes, and the step grows. The outflow
// V*S^h/(K^h + S^h) of a small h has a derivative of 1e37 at S = 1e-40 and of 1 at S = 1: a run
// whose pool ran out came back with S = 1e60, and no error.
//
// Three things are added to CVODES' own Newton solver, which runs first and unchanged:
//
//   * The guard. Where a state has moved by more than a factor since the Jacobian was taken, or
//     has gone below 0, a converged iterate is judged by the equation's residual too. One that has
//     not been reduced, or that the rates cannot be read at, is no solution: CVODES' solver then
//     takes a new Jacobian, and cuts the step if that does not do.
//   * The rescue. Near an empty pool the predictor lands below 0, where a power is not a number,
//     and no step CVODES cuts to gets far. The step's equation has a positive root all the same.
//     It is solved from the last positive state, with a new Jacobian at each iterate and the
//     correction of a state that would leave the positive side taken in its logarithm.
//     So is one that was solved below 0 only because the rates were read at another state there:
//     bngsim reads S^h at 0 where S is below it, and the pool then hops about 0.
//   * The drop to order 1. A formula of higher order can have no positive root there, since its
//     history still falls as it did before the pool ran out. The first-order one always has.
//
// The last two run only in a solve that has failed, or that ended below 0 that way.

#pragma once

#include <bngsim/sundials_guards.hpp>

namespace bngsim {

// Gives *mem* the guarded solver for the state. After CVodeInit. `*starved`, where given, holds the
// component whose value the failed step's equation puts below the smallest double, and -1 else.
// `*off_y`, where given, counts the times `rhs` read the rates at another state than it was asked.
void guard_newton(CvodeMemGuard &mem, CVRhsFn rhs, N_Vector y, int *starved = nullptr,
                  const long *off_y = nullptr);

// The same for the sensitivity columns: the staggered solve, or the simultaneous one, which holds
// the state too. After CVodeSensInit1. The guard alone: a rescue is the state's.
void guard_newton_sens(CvodeMemGuard &mem, int n_sens, int sens_method, N_Vector y);

} // namespace bngsim
