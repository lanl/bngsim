// bngsim/include/bngsim/held.hpp — what a held run is told before it starts
//
// Issue #2052, phase 3.5 of the integrator refactor (#1781). A held run
// integrates the held copy of a model (issue #2051), whose switches read one
// branch slot each, and flips a slot only at the instants its plan lists. The
// plan is worked out before the run from the model's crossing schedule (issue
// #2050) at the run's parameter values: see python/bngsim/_held_engine.py and
// docs/development/held-engine.md.

#pragma once

#include <vector>

namespace bngsim {

// One slot set at an instant: slot `slot` of the held copy (in the order
// NetworkModel::set_branch_values takes them) takes `value`, the side its
// switch holds on just after the instant (contract G2, G7 step 2). `in_rhs`
// says the system reads the switch: the run restarts there. A switch only an
// output reads flips with no restart.
//
// `tau` is ∂t*/∂p of the crossing, one entry per column of a run with
// forward-sensitivity columns, in the run's order (its parameters, then its
// initial values): the schedule's exact dT/dp, 0 for an initial value, which
// moves no time switch, and 0 where the flip only bends the right-hand side,
// whose columns do not jump (contract G5). Empty where no column moves the
// crossing, and in a run with no columns.
struct HeldFlip {
    int slot = -1;
    double value = 0.0;
    bool in_rhs = true;
    std::vector<double> tau;
};

// Everything that happens at one instant (contract G7): its time and its
// flips, applied as one batch.
struct HeldInstant {
    double t = 0.0;
    std::vector<HeldFlip> flips;
};

// A held run's plan: every slot's value just after the start, the instants in
// (t_start, t_end] in ascending order, and the stops at smooth narrow pulses
// (issue #1286), where the run stops and no branch flips.
struct HeldPlan {
    std::vector<double> branches;
    std::vector<HeldInstant> instants;
    std::vector<double> stops;
};

} // namespace bngsim
