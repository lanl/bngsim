// bngsim/src/held_engine.hpp — the held engine's run loop
//
// Issue #2052, phase 3.5 of the integrator refactor (#1781). The loop of a run
// on the held copy of a model (issue #2051): it integrates between the
// instants of its plan, stops at each exactly, flips the branch slots there
// and restarts. It is written against the Integrator interface and the Host
// below alone; docs/development/held-engine.md says what it owes, by the
// contract's numbers (docs/development/integrator-contract.md).

#pragma once

#include "bngsim/held.hpp"
#include "integrator.hpp"

#include <vector>

namespace bngsim::held {

// What the loop asks of the run beyond the integrator: the model's slots, the
// run's rows, and its refusals.
class Host {
  public:
    virtual ~Host() = default;

    // Sets the slots one instant flips.
    virtual void flip(const std::vector<HeldFlip> &flips) = 0;

    // The value slot `slot` holds now.
    virtual double branch(int slot) const = 0;

    // Records row `i` at time `t` from the state `x` and the columns `s`
    // (null in a plain run), which it leaves as it found them.
    virtual void row(int i, double t, const double *x, const double *s) = 0;

    // A row or an instant at `t`, reached with no step from `t_now`, where
    // the integrator stands (Integrator::too_close): refused where the model
    // moves past its tolerance over the gap.
    virtual void in_band(double t_now, double t, const double *x) = 0;

    // The right-hand side `f` at (t, x) on the branches just set, and the
    // columns' `fs` where the integrator gave them (else null): refused by
    // name where either is not finite, before the integrator is handed it.
    virtual void require_finite(double t, const double *x, const double *f, const double *fs) = 0;

    // The right-hand side `f` at (t, x) on the branches the instant at `t`
    // leaves, each flipped slot at its value before it (`flips`), which the
    // columns' jump there reads (G5): refused by name where it is not finite.
    virtual void require_finite_before(double t, const double *x, const double *f,
                                       const std::vector<HeldFlip> &flips) = 0;

    // Refuses the run's columns at the instant `t` that have no derivative
    // there (contract D12, owed): `at_a_tie`, those the order of the instant's
    // crossings decides, which their τ order differently; `no_tau`, those whose
    // τ is not finite.
    [[noreturn]] virtual void refuse_columns(double t, const std::vector<int> &at_a_tie,
                                             const std::vector<int> &no_tau) = 0;

    // Called once per row and once per stop: the run's time budget.
    virtual void tick() = 0;

    // Whether two values of one counter clock are within one instant of each
    // other, as the plan reads a clock's rounding (#737): how far a clock the
    // run integrated may stand from where the plan has it at an instant and
    // still be moved there (HeldInstant::clocks).
    virtual bool one_instant(double a, double b) const = 0;
};

// Runs a held plan over the output times `t_out`, the first at the start,
// from the integrator as it stands there.
void run(Integrator &integ, Host &host, const HeldPlan &plan, const std::vector<double> &t_out);

} // namespace bngsim::held
