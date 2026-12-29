// Which side of its surface each state switch of a held run is on, by G9 of the contract
// (docs/development/integrator-contract.md).

#pragma once

#include "bngsim/held.hpp"
#include "held_classify.hpp"
#include "held_engine.hpp"
#include "held_surfaces.hpp"
#include "integrator.hpp"

#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

struct RootSettleInfo {
    std::vector<SettledSurface> surfaces;
    std::vector<HeldFlip> changed_flips; // rooted flips that actually changed value
    std::vector<double> changed_old;     // parallel old values before settle_roots
    std::vector<int> changed_surface;    // parallel surface index (-1 if direct/dependent)
    std::vector<int> moved_off;          // surfaces hit, then moved off by another's flip
    std::vector<int> moved_onto;         // surfaces another's flip moved onto a boundary
};

// What settling the surfaces at one instant changed.
struct SettledRoots {
    bool rhs = false;   // a slot a rate law reads
    bool roots = false; // a rooted slot, so the cells the integrator watches
    // The rates by their one-sided limits, where a rate is not to be read on a surface itself.
    bool has_limit = false;
    std::vector<double> limit;
    // Species that come to 0 and stop there, for the caller to set to 0. Left where the crossing
    // was found, a rounding off it, one would go on at the next event, `X == 0` being false.
    std::vector<int> emptied;
};

// Re-evaluates all rooted surfaces after a flip (or at the start of the run):
// off-surface roots whose slots no longer match `u` update immediately; roots
// sitting exactly on a surface are collected and classified by G9. A surface
// whose residual another's flip moves is read again where it then stands (G7
// step 4): `u_arrived`, where given, holds the residuals before the scheduled
// flips already made at this instant.
//
// `second_order` also moves a parked switch off its surface where the flow
// carries it off a little later. `info`, where given, is for the columns.
SettledRoots settle_roots(Integrator &integ, Host &host, const HeldPlan &plan, double t,
                          const double *x, const std::vector<RootHit> &hits, bool second_order,
                          RootSettleInfo *info = nullptr,
                          const std::vector<double> *u_arrived = nullptr);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
