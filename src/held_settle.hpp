// Which side of its surface each state switch of a held run is on, by G9 of the contract
// (docs/development/integrator-contract.md).

#pragma once

#include "bngsim/held.hpp"
#include "held_engine.hpp"
#include "integrator.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// Whether every value of `v` is finite.
inline bool all_finite(const std::vector<double> &v) {
    return std::all_of(v.begin(), v.end(), [](double z) { return std::isfinite(z); });
}

inline bool same_value(double a, double b) { return a == b || (std::isnan(a) && std::isnan(b)); }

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

struct RootSettleInfo {
    std::vector<SettledSurface> surfaces;
    std::vector<HeldFlip> changed_flips; // rooted flips that actually changed value
    std::vector<double> changed_old;     // parallel old values before settle_roots
    std::vector<int> changed_surface;    // parallel surface index (-1 if direct/dependent)
    std::vector<int> moved_off;          // surfaces hit, then moved off by another's flip
    std::vector<int> moved_onto;         // surfaces another's flip moved onto a boundary
};

// Value a rooted slot holds at an off-surface residual value `u`.
double slot_value_at(const HeldRootSlot &sl, double u, double roundn_scale);

// The surface of `root` nearest the residual `u`: false where it has none.
bool nearest_surface(const HeldRoot &root, double u, double &boundary_val);

// Re-evaluates all rooted surfaces after a flip (or at the start of the run):
// off-surface roots whose slots no longer match `u` update immediately; roots
// sitting exactly on a surface are collected and classified by G9. A surface
// whose residual another's flip moves is read again where it then stands (G7
// step 4): `u_arrived`, where given, holds the residuals before the scheduled
// flips already made at this instant.
bool settle_roots(Integrator &integ, Host &host, const HeldPlan &plan, double t, const double *x,
                  const std::vector<RootHit> &hits, bool &rhs_changed, bool &root_changed,
                  std::vector<double> &limit_f, bool &has_limit,
                  bool allow_second_order_cascade = false, RootSettleInfo *info_out = nullptr,
                  const std::vector<double> *u_arrived = nullptr);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
