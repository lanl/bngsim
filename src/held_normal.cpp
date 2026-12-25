// The residual of a rooted surface at a state. See held_normal.hpp.

#include "held_normal.hpp"

#include "held_engine.hpp"
#include "held_surfaces.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace bngsim {

double HeldNormal::size(double t, const double *x, double boundary) const {
    double sum = std::fabs(boundary) + std::fabs(gt * t);
    for (std::size_t k = 0; k < species.size(); ++k)
        sum += std::fabs(gx[k] * x[species[k]]);
    return sum;
}

void held_read_normal(NetworkModel &model, const HeldRootRuntime &roots, double t, const double *x,
                      int surface, double boundary, HeldNormal &out) {
    held_eval_root_grad(model, &roots, surface, t, x, out.species, out.gx, out.gt);
    const int id = roots.roots[static_cast<std::size_t>(surface)].residual_id;
    out.g = model.evaluator().evaluate(id) - boundary;
}

bool held_same_zeros(const HeldNormal &a, double boundary_a, const HeldNormal &b, double boundary_b,
                     double t, const double *x, std::size_t n, int &way) {
    std::vector<double> ga(n, 0.0);
    std::vector<double> gb(n, 0.0);
    for (std::size_t k = 0; k < a.species.size(); ++k)
        ga[static_cast<std::size_t>(a.species[k])] += a.gx[k];
    for (std::size_t k = 0; k < b.species.size(); ++k)
        gb[static_cast<std::size_t>(b.species[k])] += b.gx[k];
    const auto largest = static_cast<std::size_t>(
        std::max_element(ga.begin(), ga.end(),
                         [](double u, double v) { return std::fabs(u) < std::fabs(v); }) -
        ga.begin());
    if (n == 0 || ga[largest] == 0.0 || gb[largest] == 0.0)
        return false;
    const double ratio = gb[largest] / ga[largest];
    const double few_ulps = held::kHeldRootTolUlps * std::numeric_limits<double>::epsilon();
    double size = std::fabs(boundary_b) + std::fabs(ratio * boundary_a);
    for (std::size_t i = 0; i < n; ++i) {
        if (!(std::fabs(gb[i] - ratio * ga[i]) <= few_ulps * std::fabs(gb[largest])))
            return false;
        size += 2.0 * std::fabs(gb[i] * x[i]);
    }
    const double by_time = std::fabs(b.gt) + std::fabs(ratio * a.gt);
    size += by_time * std::fabs(t);
    if (!(std::fabs(b.gt - ratio * a.gt) <= few_ulps * by_time) ||
        !(std::fabs(b.g - ratio * a.g) <= few_ulps * size))
        return false;
    way = ratio > 0.0 ? 1 : -1;
    return true;
}

std::vector<double> held_put_on_surface(NetworkModel &model, const HeldRootRuntime &roots, double t,
                                        const double *x, int surface, double boundary) {
    std::vector<double> on(x, x + model.n_species());
    HeldNormal at;
    for (int step = 0; step < 2; ++step) {
        held_read_normal(model, roots, t, on.data(), surface, boundary, at);
        double most = 0.0;
        for (const double g : at.gx)
            most = std::max(most, std::fabs(g));
        double square = 0.0;
        for (const double g : at.gx)
            square += (g / most) * (g / most);
        const double by = at.g / most / square;
        if (!(most > 0.0) || !std::isfinite(by))
            break;
        for (std::size_t k = 0; k < at.species.size(); ++k)
            on[static_cast<std::size_t>(at.species[k])] -= by * (at.gx[k] / most);
    }
    return on;
}

bool held_same_surface(NetworkModel &model, const HeldRootRuntime &roots, double t, const double *x,
                       int surface, int other, int &way) {
    const HeldRoot &ra = roots.plan->roots[static_cast<std::size_t>(surface)];
    const HeldRoot &rb = roots.plan->roots[static_cast<std::size_t>(other)];
    if (!ra.grad_complete || !rb.grad_complete)
        return false;
    double at_a = 0.0;
    double at_b = 0.0;
    if (!held::nearest_surface(ra, held_eval_root(model, &roots, surface, t, x), at_a) ||
        !held::nearest_surface(rb, held_eval_root(model, &roots, other, t, x), at_b))
        return false;
    HeldNormal a;
    HeldNormal b;
    const std::vector<double> on = held_put_on_surface(model, roots, t, x, surface, at_a);
    held_read_normal(model, roots, t, on.data(), surface, at_a, a);
    held_read_normal(model, roots, t, on.data(), other, at_b, b);
    return held_same_zeros(a, at_a, b, at_b, t, on.data(), on.size(), way);
}

} // namespace bngsim
