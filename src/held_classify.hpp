// The side each switch standing on its surface goes to, by G9 of the contract
// (docs/development/integrator-contract.md): the flow on each side is read, and the switch
// follows it or parks. Where both flows point into the surface the run slides along it (G8), or is
// refused where it does not follow a slide.

#pragma once

#include "bngsim/held.hpp"
#include "held_engine.hpp"
#include "held_surfaces.hpp"
#include "integrator.hpp"

#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

struct SettledSurface {
    int surface = -1;
    bool exact_on = false;
    bool from_hit = false;
    bool from_parked_cascade = false;
    bool flipped = false;
    bool has_rhs_jump = false;
    bool rhs_jump_flipped = false;
    bool parked = false;
    bool more_than_one_solution = false;
    bool was_coupled = false;
    bool flow_jumps_on_surface = false;
    int chosen_side = 0;
    std::vector<int> sp;
    std::vector<double> gx;
    double gt = 0.0;
    std::vector<int> scc_surfaces; // other surface indices in the same coupled SCC
};

// A surface the state stands on, to be classified.
struct SurfaceTask {
    int surface = -1;
    double boundary = 0.0;
    bool exact_on = false;
    bool from_hit = false;
    int parked_exit_side = 0; // non-zero if a parked switch strictly left 0 to this side
    int slide_exit_side = 0;  // non-zero if a slide along it ended to this side
};

// What settling some switches changed.
struct SettledBranches {
    bool any = false;
    bool rhs = false; // a slot a rate law reads
    // The rates by their one-sided limits, where a rate is not to be read on the surface itself.
    bool has_limit = false;
    std::vector<double> limit;
    // Species that empty and stop there, off 0 by where the crossing was found: they are 0 now.
    std::vector<int> emptied;
};

// Classifies the surfaces of `tasks` at `(t, x)` (contract G9, D13, D16), sets their slots on
// `host` and tells `integ`. `second_order` also moves a parked switch off its surface where the
// flow carries it off a little later. `settled_out`, where given, takes one entry a surface.
SettledBranches classify_surfaces(Integrator &integ, Host &host, const HeldPlan &plan, double t,
                                  const double *x, const std::vector<SurfaceTask> &tasks,
                                  bool second_order, std::vector<SettledSurface> *settled_out);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
