// The events' triggers while a run slides. See held_slid_triggers.hpp.

#include "held_slid_triggers.hpp"

#include "held_engine.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace bngsim {

namespace {
// How many comparisons of one trigger can be read as on a surface: the bits of a set of them.
constexpr std::size_t most_comparisons = std::numeric_limits<std::uint64_t>::digits;
} // namespace

SlidTriggers::SlidTriggers(NetworkModel &model, const HeldSolver &solver, const HeldPlan &plan,
                           Compile compile)
    : model_(model), solver_(solver), plan_(plan), compile_(std::move(compile)),
      root_of_(static_cast<std::size_t>(model.n_events()), -1) {
    for (std::size_t k = 0; k < plan_.event_roots.size(); ++k)
        if (!plan_.event_roots[k].comparisons.empty())
            root_of_[static_cast<std::size_t>(plan_.event_roots[k].event_idx)] =
                static_cast<int>(k);
}

void SlidTriggers::compile_comparisons() {
    const auto compiled = [&](const std::string &text) {
        return text.empty() || text == "0" ? -1 : compile_(text);
    };
    for (const HeldEventRoot &root : plan_.event_roots) {
        std::vector<Comparison> of_root;
        for (const HeldComparison &c : root.comparisons) {
            Comparison one;
            one.residual_id = compile_(c.residual_expr);
            one.gt_id = compiled(c.gt_expr);
            for (const HeldPartial &p : c.gx)
                one.gx_ids.push_back(compile_(p.expr));
            of_root.push_back(std::move(one));
        }
        comparisons_.push_back(std::move(of_root));
    }
}

void SlidTriggers::at(double t, const double *x) {
    sync_model(model_, t, x, model_.n_species());
    model_.evaluate_deferred_functions();
}

HeldNormal SlidTriggers::read(std::size_t root, std::size_t comparison) {
    const Comparison &c = comparisons_[root][comparison];
    const std::vector<HeldPartial> &gx = plan_.event_roots[root].comparisons[comparison].gx;
    HeldNormal out;
    out.g = model_.evaluator().evaluate(c.residual_id);
    out.gt = c.gt_id >= 0 ? model_.evaluator().evaluate(c.gt_id) : 0.0;
    for (std::size_t k = 0; k < gx.size(); ++k) {
        out.species.push_back(gx[k].species);
        out.gx.push_back(model_.evaluator().evaluate(c.gx_ids[k]));
    }
    return out;
}

void SlidTriggers::begin(double t, const double *x, int surface, const HeldNormal &on,
                         double boundary) {
    if (std::all_of(root_of_.begin(), root_of_.end(), [](int k) { return k < 0; }))
        return;
    if (comparisons_.empty())
        compile_comparisons();
    at(t, x);
    const double rounding = held::kHeldRootTolUlps * std::numeric_limits<double>::epsilon();
    for (std::size_t k = 0; k < comparisons_.size(); ++k) {
        for (std::size_t c = 0; c < std::min(comparisons_[k].size(), most_comparisons); ++c) {
            const HeldNormal here = read(k, c);
            Match m;
            m.root = k;
            m.comparison = c;
            m.surface = surface;
            if (!held_same_zeros(on, boundary, here, 0.0, t, x,
                                 static_cast<std::size_t>(model_.n_species()), m.way))
                continue;
            m.band =
                held::kHeldRestBand * held_state_tol_g(solver_.rtol, solver_.atol, solver_.atol_v,
                                                       x, here.species, here.gx) +
                rounding * here.size(t, x, 0.0);
            forget([&](const Match &o) { return o.root == k && o.comparison == c; });
            matches_.push_back(m);
        }
    }
}

void SlidTriggers::end(int surface, int side) {
    if (side == 0)
        forget([&](const Match &m) { return m.surface == surface; });
    for (Match &m : matches_)
        if (m.surface == surface)
            m.side = side * m.way;
}

void SlidTriggers::come_to(int surface) {
    forget([&](const Match &m) { return m.surface == surface && m.side != 0; });
}

template <class Which> void SlidTriggers::forget(Which which) {
    matches_.erase(std::remove_if(matches_.begin(), matches_.end(), which), matches_.end());
}

double SlidTriggers::residual(const Match &m) const {
    return model_.evaluator().evaluate(comparisons_[m.root][m.comparison].residual_id);
}

// Event `ei`'s trigger, its comparisons with those surfaces that `is_read` read as on them or
// beside them.
template <class IsRead> int SlidTriggers::read_trigger(int ei, IsRead is_read) {
    const int k = root_of_[static_cast<std::size_t>(ei)];
    if (k < 0)
        return -1;
    Reading reading;
    for (const Match &m : matches_) {
        if (m.root != static_cast<std::size_t>(k) || !is_read(m))
            continue;
        const HeldComparison &c = plan_.event_roots[m.root].comparisons[m.comparison];
        const bool holds = m.side == 0 ? c.holds_on : (m.side > 0 ? c.holds_above : c.holds_below);
        const std::uint64_t bit = std::uint64_t{1} << m.comparison;
        reading.given |= bit;
        reading.holds |= holds ? bit : 0;
    }
    return reading.given == 0 ? -1 : expression(static_cast<std::size_t>(k), reading);
}

int SlidTriggers::on_a_step(int ei) {
    return read_trigger(
        ei, [&](const Match &m) { return m.side == 0 || std::fabs(residual(m)) <= m.band; });
}

int SlidTriggers::at_an_instant(int ei) {
    if (matches_.empty())
        return -1;
    forget([&](const Match &m) { return m.side != 0 && !(std::fabs(residual(m)) <= m.band); });
    return read_trigger(ei, [&](const Match &m) { return std::fabs(residual(m)) <= m.band; });
}

// The text of the trigger of the root `root` read so, compiled once.
int SlidTriggers::expression(std::size_t root, const Reading &reading) {
    const auto [at, is_new] = compiled_.try_emplace({root, reading}, -1);
    if (is_new) {
        const HeldEventRoot &of = plan_.event_roots[root];
        std::string text = of.around.front();
        for (std::size_t c = 0; c < of.comparisons.size(); ++c) {
            const bool given = c < most_comparisons && (reading.given >> c & 1U) != 0;
            const char *value = c < most_comparisons && (reading.holds >> c & 1U) != 0 ? "1" : "0";
            text += given ? value : "(" + of.comparisons[c].text + ")";
            text += of.around[c + 1];
        }
        at->second = compile_(text);
    }
    return at->second;
}

double SlidTriggers::least_on_side(double t, const double *x, int surface, int side) {
    double least = std::numeric_limits<double>::infinity();
    const auto is_one = [&](const Match &m) { return m.surface == surface; };
    if (std::none_of(matches_.begin(), matches_.end(), is_one))
        return least;
    at(t, x);
    for (const Match &m : matches_)
        if (is_one(m))
            least = std::min(least, side * m.way * residual(m));
    return least;
}

} // namespace bngsim
