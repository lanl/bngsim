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
// The same of a residual compiled apart from the plan's surfaces, where the model stands.
// `partials` are those in the state, and `gx_ids` their expressions.
HeldNormal held_read_normal(NetworkModel &model, int residual_id, int gt_id,
                            const std::vector<HeldPartial> &partials,
                            const std::vector<int> &gx_ids);

// Whether two residuals read at one state change in the same direction there: the partials of `b`
// in the state are `ratio` times those of `a`, to within rounding. `moves`, by species: 0 for one
// to be taken for a number.
bool held_same_direction(const HeldNormal &a, const HeldNormal &b, const std::vector<char> &moves,
                         double &ratio);
// Whether, `b` being `ratio` times `a` in every species, it is so in the time as well: where both
// are 0 they are one surface.
bool held_same_in_time(const HeldNormal &a, const HeldNormal &b, double ratio);

// The state moved onto `surface`, but for rounding, along its gradient. A run is on a surface to
// within how well it finds a crossing, and two residuals of one curved surface (`X*Z - 1` and
// `X - 1/Z`) have one direction on it only.
std::vector<double> held_put_on_surface(NetworkModel &model, const HeldRootRuntime &roots, double t,
                                        const double *x, int surface, double boundary);

// Whether two surfaces of the plan are one at (t, x), each at the boundary it is nearest to. `way`
// is -1 where one's residual falls as the other's rises.
bool held_same_surface(NetworkModel &model, const HeldRootRuntime &roots, double t, const double *x,
                       int surface, int other, int &way);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim
