// bngsim/src/integrator.hpp — the integrator under the held engine's loop
//
// Issue #2052, phase 3.5 of the integrator refactor (#1781). The held loop
// (held_engine.cpp) is written against this interface and nothing else of the
// solver, so that CVODES (today, CvodesIntegrator in cvode_simulator.cpp) and
// IDAS (issue #2032) can both sit under it. docs/development/held-engine.md
// writes the whole interface down, the parts later phases add included.
//
// What it holds, and what it leaves to whoever builds it:
//
// * Settings: the tolerances, the step limits, the linear solver and the
//   Jacobian are the integrator's own, given when it is built and fixed for
//   the run. The loop sets none of them.
// * Counters: the integrator keeps its steps and evaluations across its
//   restarts, and whoever built it records them in the run's result.
// * Roots: not in this interface yet. A state switch (#2055) needs them: a
//   root function over the state, and advance() returning at a root as it
//   returns at a stop. The page above says how they will enter.
// * Columns: not in this interface yet. The forward-sensitivity columns
//   restart with the state, and jump by crossing::batch_jump there.

#pragma once

namespace bngsim {

class Integrator {
  public:
    virtual ~Integrator() = default;

    // The number of state variables.
    virtual int size() const = 0;

    // The time state() stands at: the last time advance() reached or
    // restart() put the integrator at.
    virtual double time() const = 0;

    // The state at time(). Written by advance() and restart(); the caller may
    // read it, and pass it back to restart().
    virtual double *state() = 0;

    // Advances toward `tout`, never past `stop` (+inf: no stop), and returns
    // with time() at min(tout, stop) exactly and state() there. A stop is hit
    // exactly: the time returned is the double `stop`, whatever step the
    // solver would otherwise take (contract G2).
    virtual void advance(double tout, double stop) = 0;

    // Restarts at (t, x), dropping the history: the next advance() takes a
    // first step from t (contract G4). `x` may be state().
    virtual void restart(double t, const double *x) = 0;

    // Whether `t` is too close to where the integrator last restarted for it
    // to take a step there: no step taken since, and t within the solver's
    // roundoff of that time. A row or an instant that close is reached where
    // the integrator stands, with no step (contract D2 (a), #1646).
    virtual bool too_close(double t) const = 0;

    // The right-hand side at (t, x), on the branches the model holds now.
    virtual void flows(double t, const double *x, double *f) = 0;

    // The model's parameters changed (a branch slot was set): the
    // integrator reads them again before its next evaluation.
    virtual void parameters_changed() = 0;
};

} // namespace bngsim
