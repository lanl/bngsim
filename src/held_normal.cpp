// The residual of a rooted surface at a state. See held_normal.hpp.

#include "held_normal.hpp"

#include "held_engine.hpp"
#include "held_surfaces.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace bngsim {

namespace {
constexpr double few_ulps = held::kHeldRootTolUlps * std::numeric_limits<double>::epsilon();
} // namespace

double HeldNormal::size(double t, const double *x, double boundary) const {
    double sum = std::fabs(boundary) + std::fabs(gt * t);
    for (std::size_t k = 0; k < species.size(); ++k)
        sum += std::fabs(gx[k] * x[species[k]]);
    return sum;
}

void held_read_normal(NetworkModel &model, const HeldRootRuntime &roots, double t, const double *x,
                      int surface, double boundary, HeldNormal &out) {
    held_eval_root_grad(model, &roots, surface, t, x, out.species, out.gx, out.gt);
    const auto &root = roots.roots[static_cast<std::size_t>(surface)];
    out.g = model.evaluator().evaluate(root.residual_id) - root.lift - boundary;
}

HeldNormal held_read_normal(NetworkModel &model, int residual_id, int gt_id,
                            const std::vector<HeldPartial> &partials,
                            const std::vector<int> &gx_ids) {
    ExpressionEvaluator &eval = model.evaluator();
    HeldNormal out;
    out.g = eval.evaluate(residual_id);
    out.gt = gt_id >= 0 ? eval.evaluate(gt_id) : 0.0;
    for (std::size_t k = 0; k < gx_ids.size(); ++k) {
        out.species.push_back(partials[k].species);
        out.gx.push_back(eval.evaluate(gx_ids[k]));
    }
    return out;
}

bool held_same_direction(const HeldNormal &a, const HeldNormal &b, const std::vector<char> &moves,
                         double &ratio) {
    const std::size_t n = moves.size();
    const auto by_species = [&](const HeldNormal &of) {
        std::vector<double> gx(n, 0.0);
        for (std::size_t k = 0; k < of.species.size(); ++k)
            if (const auto i = static_cast<std::size_t>(of.species[k]); moves[i] != 0)
                gx[i] += of.gx[k];
        return gx;
    };
    const std::vector<double> ga = by_species(a);
    const std::vector<double> gb = by_species(b);
    const auto largest = static_cast<std::size_t>(
        std::max_element(ga.begin(), ga.end(),
                         [](double u, double v) { return std::fabs(u) < std::fabs(v); }) -
        ga.begin());
    if (n == 0 || ga[largest] == 0.0 || gb[largest] == 0.0)
        return false;
    ratio = gb[largest] / ga[largest];
    for (std::size_t i = 0; i < n; ++i)
        if (!(std::fabs(gb[i] - ratio * ga[i]) <= few_ulps * std::fabs(gb[largest])))
            return false;
    return true;
}

bool held_same_in_time(const HeldNormal &a, const HeldNormal &b, double ratio) {
    return std::fabs(b.gt - ratio * a.gt) <= few_ulps * (std::fabs(b.gt) + std::fabs(ratio * a.gt));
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
    double ratio = 0.0;
    if (!held_same_direction(a, b, std::vector<char>(on.size(), 1), ratio) ||
        !held_same_in_time(a, b, ratio))
        return false;
    way = ratio > 0.0 ? 1 : -1;
    const double size = b.size(t, on.data(), at_b) + std::fabs(ratio) * a.size(t, on.data(), at_a);
    return std::fabs(b.g - ratio * a.g) <= few_ulps * size;
}

} // namespace bngsim
