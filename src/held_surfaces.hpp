// Where the surfaces of a state switch lie, and what its slots hold on each side of one.

#pragma once

#include "bngsim/held.hpp"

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

// Value a rooted slot holds at an off-surface residual value `u`.
double slot_value_at(const HeldRootSlot &sl, double u, double roundn_scale);

// Whether residual `u` sits exactly on a surface of `root`, and if so which
// boundary value `boundary_val` it sits on.
bool on_exact_surface(const HeldRoot &root, double u, double &boundary_val);

// The surface of `root` nearest the residual `u`: false where it has none.
bool nearest_surface(const HeldRoot &root, double u, double &boundary_val);

// Active cell bounds [lo, hi] for a cell-bounded root given its current slot value.
void cell_bounds_of(const HeldRoot &root, double slot_val, double roundn_scale, double &lo,
                    double &hi);

// Slot values on the negative side (`u < c`), on the surface (`u == c`), and
// on the positive side (`u > c`) of boundary `c`.
void slot_values_at_boundary(const HeldRootSlot &sl, double c, double roundn_scale, double &v_neg,
                             double &v_zero, double &v_pos);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
