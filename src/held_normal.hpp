// The residual of a rooted surface at a state, and whether two residuals have one surface (contract
// G8, issue #2057).

#pragma once

#include "bngsim/model.hpp"
#include "held_roots.hpp"

#include <cstddef>
#include <vector>

namespace bngsim {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// A residual at a state: its value from its boundary and its partials.
struct HeldNormal {
    double g = 0.0;
    double gt = 0.0;
    std::vector<int> species;
    std::vector<double> gx;

    double along(const double *f) const {
        double v = 0.0;
        for (std::size_t k = 0; k < species.size(); ++k)
            v += gx[k] * f[species[k]];
        return v;
    }
    // The size of what it is the sum of at (t, x), which its rounding is measured against.
    double size(double t, const double *x, double boundary) const;
};

void held_read_normal(NetworkModel &model, const HeldRootRuntime &roots, double t, const double *x,
                      int surface, double boundary, HeldNormal &out);

// Whether two residuals, read at (t, x) from their boundaries, have the same zeros there: one's
// partials and its value are a multiple of the other's, to within rounding. `way` is -1 where that
// is less than 0. `n`: how many species there are.
bool held_same_zeros(const HeldNormal &a, double boundary_a, const HeldNormal &b, double boundary_b,
                     double t, const double *x, std::size_t n, int &way);

// The same of two surfaces of the plan, at the boundary each is nearest to.
// The state moved onto `surface`, but for rounding, along its gradient. A run is on a surface to
// within how well it finds a crossing, and two residuals of one curved surface (`X*Z - 1` and
// `X - 1/Z`) have one direction on it only.
std::vector<double> held_put_on_surface(NetworkModel &model, const HeldRootRuntime &roots, double t,
                                        const double *x, int surface, double boundary);

bool held_same_surface(NetworkModel &model, const HeldRootRuntime &roots, double t, const double *x,
                       int surface, int other, int &way);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim
