// bngsim/src/integrator.hpp — the integrator under the held engine's loop
//
// Issue #2052, phase 3.5 of the integrator refactor (#1781). The held loop
// (held_engine.cpp) is written against this interface and nothing else of the
// solver, so that CVODES (today, the integrators in cvode_simulator.cpp) and
// IDAS (issue #2032) can both sit under it. docs/development/held-engine.md
// writes the whole interface down, the parts later phases add included.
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
// * Roots: not in this interface yet. A state switch (#2055) needs them: a
//   root function over the state, and advance() returning at a root as it
//   returns at a stop. The page above says how they will enter.

#pragma once

namespace bngsim {

class Integrator {
  public:
    virtual ~Integrator() = default;

    // The number of state variables.
    virtual int size() const = 0;

    // The number of forward-sensitivity columns: 0 in a plain run.
    virtual int columns() const = 0;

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

    // Advances toward `tout`, never past `stop` (+inf: no stop), and returns
    // with time() at min(tout, stop) exactly and state() there. A stop is hit
    // exactly: the time returned is the double `stop`, whatever step the
    // solver would otherwise take (contract G2).
    virtual void advance(double tout, double stop) = 0;

    // Restarts at (t, x) with the columns `s` (null in a plain run), dropping
    // the history: the next advance() takes a first step from t (contract
    // G4). `x` may be state().
    virtual void restart(double t, const double *x, const double *s) = 0;

    // Whether `t` is too close to where the integrator last restarted for it
    // to take a step there: no step taken since, and t within the solver's
    // roundoff of that time. A row or an instant that close is reached where
    // the integrator stands, with no step (contract D2 (a), #1646).
    virtual bool too_close(double t) const = 0;

    // The right-hand side at (t, x), on the branches the model holds now, and,
    // given columns `s`, theirs into `fs`, where the integrator can evaluate it
    // outside a step: true where it wrote `fs`. One that differences the flow
    // inside its own steps (CVODES' difference quotient) has none to give.
    // `fs` is the right-hand side of what a restart at (t, x) with `s` would
    // integrate: an integrator that carries a column in a frame of its own
    // there (CVODES' comoving frames) gives the frame's.
    virtual bool flows(double t, const double *x, double *f, const double *s, double *fs) = 0;

    // The right-hand side alone.
    void flows(double t, const double *x, double *f) { flows(t, x, f, nullptr, nullptr); }

    // The model's parameters changed (a branch slot was set): the
    // integrator reads them again before its next evaluation.
    virtual void parameters_changed() = 0;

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
