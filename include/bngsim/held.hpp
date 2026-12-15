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
// initial values): the schedule's exact dT/dp, plus, for a crossing on a
// counter clock, dT/dx(t_start) times the clock's rows of the columns where
// the run starts (contract D7); and 0 where the flip only bends the
// right-hand side, whose columns do not jump (contract G5). NaN in a column
// the crossing time has no derivative in. Empty where no column moves the
// crossing, and in a run with no columns.
//
// `moves` is the same ∂t*/∂p for a flip that bends the right-hand side as
// well as for one that jumps it: how fast the crossing moves with each
// column. The integrator reads it to carry a column across the edge of a
// power that is singular there, in a frame that moves with the edge
// (V = S + c·f, docs/development/sensitivity-terms.md §7). Empty where no
// column moves the crossing, and in a run with no columns.
struct HeldFlip {
    int slot = -1;
    double value = 0.0;
    bool in_rhs = true;
    std::vector<double> tau;
    std::vector<double> moves;
};

// Everything that happens at one instant (contract G7): its time and its
// flips, applied as one batch.
//
// `clocks` lists the model's moving counter clocks at an instant that sets a
// slot the system reads, and `clock_values` where each stands at `t` by the
// plan, x_i(t_start) + r_i·(t − t_start) (contract D7). An integrated clock can
// stand a rounding error short of that, where the side just set is not
// defined (a power of the clock's distance past the crossing). Only there,
// where the flows on the new branches are not finite, the run moves each clock
// within the reach of one instant to its value and reads the flows again.
// Empty in a model with no moving clock.
struct HeldInstant {
    double t = 0.0;
    std::vector<HeldFlip> flips;
    std::vector<int> clocks;
    std::vector<double> clock_values;
};

// A held run's plan: every slot's value just after the start, the instants in
// (t_start, t_end] in ascending order, and the stops at smooth narrow pulses
// (issue #1286), where the run stops and no branch flips.
//
// In a run with columns on a model with counter clocks, the τ of a crossing
// on a clock read the clock's rows of the columns where the run starts:
// `start_species` lists the clocks, and `start_rows` their rows, the row of
// start_species[k] at [k * columns, (k + 1) * columns). The run checks them
// against the columns it starts with. Empty otherwise.
struct HeldPlan {
    std::vector<double> branches;
    std::vector<HeldInstant> instants;
    std::vector<double> stops;
    std::vector<int> start_species;
    std::vector<double> start_rows;
};

} // namespace bngsim
