// bngsim/src/integrator.hpp — the integrator under the held engine's loop
//
// Issue #2052, phase 3.5 of the integrator refactor (#1781), extended for roots
// by issue #2055 (phase 3.8). The held loop (held_engine.cpp) is written
// against this interface and nothing else of the solver, so that CVODES (today,
// the integrator in held_integrator.hpp) and IDAS (issue #2032) can both sit
// under it. docs/development/held-engine.md writes the whole interface down,
// the parts later phases add included.
//
// What it holds, and what it leaves to whoever builds it:
//
// * Settings: the tolerances, the step limits, the linear solver and the
//   Jacobian are the integrator's own, given when it is built and fixed for
//   the run. The loop sets none of them. So are the columns' tolerances, and
//   the times the integrator refreshes them at.
// * Counters: the integrator keeps its steps and evaluations across its
//   restarts, and whoever built it records them in the run's result.
// * Columns: a run with forward-sensitivity columns integrates them with the
//   state. They restart with it, and the loop jumps them at each instant by
//   crossing::batch_jump (contract G5, G7). They are column-major: column j of
//   the n-by-columns() block is [j*n, (j+1)*n), as the crossing record holds
//   them.
// * Stop conditions: an integrator may be given a watch, a test of (t, x) that
//   it asks along each of its steps (contract G7 step 8, D18). Where the test
//   first holds, advance() returns AdvanceOutcome::Stopped there. One that
//   starts to hold at the row asked for, or at the next stop or root, is the
//   loop's to ask, with all that happens there done.
// * Roots: when the plan has rooted surfaces (state switches and D11 (a)
//   root_on_t time switches), advance() returns AdvanceOutcome::Root at each
//   located crossing (from CVODES's rootfinder or D14's step screen) with the
//   surface indices that triggered.

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <utility>
#include <vector>

namespace bngsim {

namespace held {

// A first step from an instant: its length, and the state and the columns at its end
// (read_first_flows).
struct FirstStep {
    double h = 0.0;
    std::vector<double> x;
    std::vector<double> s;
};

} // namespace held

enum class AdvanceOutcome : std::uint8_t {
    Reached, // reached min(tout, stop) with no root
    Root,    // stopped at a located root at time() <= min(tout, stop)
    Step,    // took one step short of there (an integrator set to take one at a time)
    Stopped, // a condition the integrator watches starts to hold at time(), short of there
};

// One surface or event-trigger crossing reported by Integrator::advance().
struct RootHit {
    int surface = -1;         // index into HeldPlan::roots (-1 for event root)
    int boundary = 0;         // 0: single-surface g=0; -1: cell lower bound; +1: cell upper bound
    int direction = 0;        // +1: negative->positive, -1: positive->negative, 0: left/hit 0
    bool parked_exit = false; // true when a parked root strictly left g == 0
    bool grazing_near_miss =
        false;          // true when a jump root grazed within tolerance without crossing
    bool leaps = false; // true when the residual changes sign with no zero, at a pole or a jump
    int event_idx = -1; // index into NetworkModel::events() (-1 for switch surface root)
};

struct AdvanceResult {
    AdvanceOutcome outcome = AdvanceOutcome::Reached;
    std::vector<RootHit> hits;
    double root_tol = 0.0; // root finder's bracket width at the located time
};

class Integrator {
  public:
    virtual ~Integrator() = default;

    // The number of state variables.
    virtual int size() const = 0;

    // The number of forward-sensitivity columns: 0 in a plain run.
    virtual int columns() const = 0;

    // The relative tolerance it steps to.
    virtual double relative_tolerance() const { return 1e-8; }

    // The time state() stands at: the last time advance() reached or
    // restart() put the integrator at.
    virtual double time() const = 0;

    // The state at time(). Written by advance() and restart(); the caller may
    // read it, and pass it back to restart().
    virtual double *state() = 0;

    // The columns at time(), size() by columns(); null in a plain run. Read
    // where they are asked for: the pointer is good until the next call of
    // advance(), restart() or this.
    virtual const double *sensitivities() = 0;
    // The columns at time(), into `s`, as they are with the state at `x`, a rounding error from
    // state(). It tells in a column carried in a frame of the integrator's own (columns_in_frames):
    // that one is read against the flows at the state, on the branches it was integrated on.
    virtual void sensitivities_at(const double *, std::vector<double> &s) {
        const double *as_read = sensitivities();
        s.assign(as_read, as_read + static_cast<std::size_t>(size()) * columns());
    }

    // Advances toward `tout`, never past `stop` (+inf: no stop). Returns
    // Reached with time() at min(tout, stop) exactly (contract G2), or Root
    // with time() at the located crossing (contract G3, D14) and state() there.
    virtual AdvanceResult advance(double tout, double stop) = 0;

    // Restarts at (t, x) with the columns `s` (null in a plain run), dropping
    // the history: the next advance() takes a first step from t (contract
    // G4). `x` may be state().
    virtual void restart(double t, const double *x, const double *s) = 0;

    // Contract G3: a crossing that changes the flows by next to nothing needs no restart. The
    // integrator can stand at time() inside the last step it took, whose end is ahead.
    // flows_ahead() gives the right-hand side on what is left of that step, on the branches the
    // model holds now, and false where there is none or the integrator has to restart anyway.
    // goes_on_over() is asked at the same time(), with the branches changed and `before` as
    // flows_ahead() gave it: where the difference is too small to tell, the integrator keeps the
    // step and goes on past time() with no restart, and it returns true.
    virtual bool flows_ahead(std::vector<double> &f) {
        (void)f;
        return false;
    }
    virtual bool goes_on_over(const std::vector<double> &before) {
        (void)before;
        return false;
    }

    // Whether `t` is where the integrator last restarted, to within the
    // solver's roundoff of that time, and it has taken no step since.
    virtual bool where_it_restarted(double t) const = 0;

    // Whether a row or an instant at `t` is reached where the integrator
    // stands, with no step (contract D2 (a), #1646): `t` is that close, and
    // the integrator takes no step so short, or the state does not move over
    // it (issue #1836).
    virtual bool too_close(double t) const = 0;

    // The right-hand side at (t, x), on the branches the model holds now, and,
    // given columns `s`, theirs into `fs`, where the integrator can evaluate it
    // outside a step: true where it wrote `fs`. One that differences the flow
    // inside its own steps (CVODES' difference quotient) has none to give.
    // `fs` is the right-hand side of what a restart at (t, x) with `s` would
    // integrate: an integrator that carries a column in a frame of its own
    // there (CVODES' comoving frames) gives the frame's.
    //
    // Where it is not finite, an amount the integrator's error left a little below 0 is taken as
    // 0, as its own steps take it: a power or a logarithm has no value below 0.
    virtual bool flows(double t, const double *x, double *f, const double *s, double *fs) = 0;

    // Which columns a restart at `t` carries in such a frame, one for each; empty where none
    // is. `flows` gives the frame's right-hand side at `t` alone: a time after it there is no
    // instant to enter the frame at.
    virtual std::vector<char> columns_in_frames(double t) const {
        (void)t;
        return {};
    }

    // The right-hand side alone.
    void flows(double t, const double *x, double *f) { flows(t, x, f, nullptr, nullptr); }

    // The same with every amount as it stands, one the solver's error left below 0 too.
    virtual void flows_as_they_stand(double t, const double *x, double *f) { flows(t, x, f); }

    // The right-hand side at (t, x) together with each species's reaction term
    // scale (sum of |term|) and term count, for G9's zero-to-within-rounding
    // check on balanced one-species flows (issue #2055). Default uses |f[i]|.
    virtual void flows_with_scale(double t, const double *x, double *f, double *f_scale,
                                  std::size_t *f_terms) {
        flows(t, x, f);
        const int n = size();
        for (int i = 0; i < n; ++i) {
            f_scale[i] = std::fabs(f[i]);
            f_terms[i] = f[i] != 0.0 ? 1 : 0;
        }
    }

    // The model's parameters changed (a branch slot was set): the
    // integrator reads them again before its next evaluation.
    virtual void parameters_changed() = 0;

    // Optional one-sided limit of the right-hand side at a restart exactly on
    // a surface (PR #2302 review, #2055: e.g. atan(1/X) at X = 0 on X < 0).
    // When set, the integrator returns `f_limit` for an evaluation at `(t, x)`
    // to the bit, while keeping `x` unmoved (contract G3). Cleared on restart.
    virtual void set_restart_limit(double t, const double *x, const double *f_limit) {
        (void)t;
        (void)x;
        (void)f_limit;
    }

    // First steps from here, where the flows have no value at the instant itself
    // (held::read_first_flows). The next advance() begins with the first of them that ends short of
    // where it is to go. Dropped by restart().
    virtual void set_first_steps(std::vector<held::FirstStep> steps) { (void)steps; }

    // The columns' right-hand side `fs` to start a restart at `(t, x)` with
    // columns `s` from, where on `(t, x)` it is not finite while the columns
    // are (issue #2377): the integrator returns it for an evaluation at
    // `(t, x, s)` to the bit, as set_restart_limit does for the flows. Kept
    // across a restart at that point and dropped by one anywhere else.
    // `off` is a time after which the state is off the surface: the restart's
    // first step is that long, for in one that does not move the state its
    // Jacobian is not finite either (issue #1836).
    // `refusal` is the error the run met there before such a start: the
    // integrator raises it in place of a failure, a step too small to move
    // its clock, or steps that move the clock but never the state away from
    // that start, where the columns are not resolved at the tolerance. False
    // where the integrator cannot take it, or would not read it.
    virtual bool set_columns_start(double t, const double *x, const double *s, const double *fs,
                                   double off, std::exception_ptr refusal) {
        (void)t;
        (void)x;
        (void)s;
        (void)fs;
        (void)off;
        (void)refusal;
        return false;
    }

    // Issue #2059: the columns' right-hand side over the first `window` of a
    // restart at `(t, x)` on or just past a surface where it is infinite and
    // its integral is not, as d/dXth of (X - Xth)^p for 0 < p < 1. For each
    // entry (column by column) that `on` marks, the integrator returns
    // `at_start` at `t`, on a straight line to `at_end` at `t + window`, and
    // its own right-hand side everywhere else. Kept, dropped and given up on
    // as a start of set_columns_start's is. False where the integrator cannot
    // take it.
    struct ColumnsOpening {
        double window = 0.0;
        std::vector<char> on;
        std::vector<double> at_start;
        std::vector<double> at_end;
        // The state at `t + window`, and the marked entries of the columns, which the
        // integrator goes on from once it is there: closer than its own tolerances put
        // them, and the power it goes on with is of the distance the state has gone.
        std::vector<double> x_end;
        std::vector<double> s_end;
        // For a time inside the window, where the straight line has another part of the
        // integral than the power has: the columns at `t`, each marked entry's exponent
        // plus 1, and how long before `t` the state was on the surface.
        std::vector<double> s_start;
        std::vector<double> powers;
        double past = 0.0;
        // As set_columns_start's; 0 where the state is off the surface already.
        double off = 0.0;
    };
    virtual bool set_columns_opening(double t, const double *x, const ColumnsOpening &opening,
                                     std::exception_ptr refusal) {
        (void)t;
        (void)x;
        (void)opening;
        (void)refusal;
        return false;
    }

    // Issue #2407: a restart at `(t, x)` that a state crossing left on or just
    // past a surface where the columns' right-hand side is not finite, which
    // reads `species`. The integrator raises `refusal`, D8's on the surface,
    // as set_columns_start's, until those species leave that start, and
    // reads the columns' right-hand side as it is. Where a start is set at
    // that point already, it keeps it, and only `species` count for leaving
    // it. Kept across a restart at that point and dropped by one anywhere
    // else. False where the integrator cannot take it.
    virtual bool watch_columns_start(double t, const double *x, const std::vector<int> &species,
                                     std::exception_ptr refusal) {
        (void)t;
        (void)x;
        (void)species;
        (void)refusal;
        return false;
    }

    // Raises the refusal of a start given to either of those two, where the run has not left it.
    virtual void refuse_unresolved_start() {}

    // Whether the integrator carries column `column`, as it stands, in a
    // frame of its own whose edge moves at `rate` in it (CVODES' comoving
    // frames, which carry a column across the edge of a singular power).
    // The loop jumps such a column at a bend that moves at that rate (G5):
    // the stop can fall short of the edge, and the column's rise over the
    // sliver left is unbounded in slope. One with no frames carries none.
    virtual bool frame_owns(int column, double rate) const {
        (void)column;
        (void)rate;
        return false;
    }
};

} // namespace bngsim
