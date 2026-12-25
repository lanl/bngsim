// The events' triggers on their threshold. See held_crossing_sides.hpp.

#include "held_crossing_sides.hpp"

#include "held_slides.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace bngsim::held {

EventRoots::EventRoots(const HeldPlan &plan, int n_events)
    : plan_(plan), index_(static_cast<std::size_t>(n_events), -1) {
    for (std::size_t k = 0; k < plan_.event_roots.size(); ++k) {
        const int ei = plan_.event_roots[k].event_idx;
        if (ei >= 0 && ei < n_events)
            index_[static_cast<std::size_t>(ei)] = static_cast<int>(k);
    }
}

const EventRoots::Entry *EventRoots::of(int ei) const {
    const int k = index_[static_cast<std::size_t>(ei)];
    if (k < 0 || runtime == nullptr || static_cast<std::size_t>(k) >= runtime->event_roots.size())
        return nullptr;
    return &runtime->event_roots[static_cast<std::size_t>(k)];
}

double EventResiduals::of(int ei) const {
    const EventRoots::Entry *root = roots_.of(ei);
    if (root != nullptr && root->has_residual && root->residual_id >= 0)
        return m_.eval.evaluate(root->residual_id);
    return m_.residual(ei);
}

const std::vector<double> &EventResiduals::flows() {
    if (flows_.empty()) {
        if (roots_.runtime != nullptr && roots_.runtime->sliding()) {
            flows_.resize(static_cast<std::size_t>(m_.ns));
            roots_.runtime->slides->flows(t_, x_, flows_.data());
        } else {
            flows_ = m_.flows(t_, x_);
        }
        m_.at(t_, x_);
    }
    return flows_;
}

double EventResiduals::drift(int ei) {
    const EventRoots::Entry *root = roots_.of(ei);
    if (root == nullptr || !root->has_residual)
        return 0.0;
    return drift(held_read_normal(m_.model, root->residual_id, root->gt_id, roots_.planned(ei).gx,
                                  root->gx_ids),
                 [&] { return m_.eval.evaluate(root->residual_id); });
}

double EventResiduals::drift(const HeldNormal &g, const std::function<double()> &read) {
    const double rate = g.gt + g.along(flows().data());
    return rate != 0.0 ? rate : a_little_on(read);
}

double EventResiduals::a_little_on(const std::function<double()> &read) {
    const double dt =
        std::max(root_tol_ > 0.0 ? root_tol_ : 0.0, 1e-12 * std::max(1.0, std::fabs(t_)));
    const std::vector<double> &f = flows();
    std::vector<double> xp(x_, x_ + m_.ns);
    for (std::size_t si = 0; si < xp.size(); ++si)
        xp[si] += dt * f[si];
    m_.at(t_ + dt, xp.data());
    const double past = read();
    m_.at(t_, x_);
    return past;
}

double EventResiduals::rounding(const HeldNormal &g) const {
    return kHeldRootTolUlps * std::numeric_limits<double>::epsilon() *
           (g.size(t_, x_, 0.0) + std::fabs(g.g));
}

double EventResiduals::error(const HeldNormal &g) const {
    return kHeldRestBand *
           held_state_tol_g(tol_.rtol, tol_.atol, tol_.each_atol, x_, g.species, g.gx);
}

double EventResiduals::moves_in_an_instant(const HeldNormal &g) {
    return root_tol_ > 0.0 ? root_tol_ * std::fabs(g.gt + g.along(flows().data())) : 0.0;
}

// ─── The sides ──────────────────────────────────────────────────────────────

void CrossingSides::attach(HeldRootRuntime *roots) {
    roots_ = roots;
    sides_.assign(roots->event_roots.size(), {});
    how_many_ = 0;
}

void CrossingSides::put(std::size_t root, std::vector<Side> sides) {
    how_many_ += sides.size();
    how_many_ -= sides_[root].size();
    sides_[root] = std::move(sides);
}

template <class Which> bool CrossingSides::let_go(std::size_t root, Which which) {
    std::vector<Side> &those = sides_[root];
    const auto end = std::remove_if(those.begin(), those.end(), which);
    const auto gone = static_cast<std::size_t>(those.end() - end);
    those.erase(end, those.end());
    how_many_ -= gone;
    return gone > 0;
}

bool CrossingSides::was_hit(int ei) const {
    const std::vector<Side> *those = of(ei);
    return those != nullptr && std::any_of(those->begin(), those->end(), [&](const Side &one) {
               return one.hit_at == m_.model.current_time();
           });
}

void CrossingSides::add_to(int ei, HeldComparisons::Given &given) const {
    if (!has(ei))
        return;
    const auto root = static_cast<std::size_t>(root_of(ei));
    for (const Side &one : sides_[root])
        if (!given.has(one.comparison) && is_within(root, one, one.band))
            given.add(one.comparison, comparisons().holds(root, one.comparison, one.side));
}

bool CrossingSides::take(int ei, bool holds, EventResiduals &at, bool hit) {
    const int k = root_of(ei);
    if (k < 0)
        return false;
    const auto root = static_cast<std::size_t>(k);
    const bool whole = comparisons().is_whole(root);
    HeldComparisons::Given given;
    if (roots_->slides != nullptr)
        given = roots_->slides->triggers().given(ei);
    std::vector<Side> on;
    for (std::size_t c = 0; c < comparisons().count(root); ++c) {
        // An equality is the same on both sides.
        if (given.has(c) || comparisons().holds(root, c, 1) == comparisons().holds(root, c, -1))
            continue;
        const HeldNormal g = comparisons().read(root, c);
        Side one;
        one.comparison = c;
        one.residual = g.g;
        one.band = at.rounding(g);
        if (hit) {
            one.band += at.moves_in_an_instant(g);
            one.hit_at = m_.model.current_time();
        }
        double near_it = one.band;
        for (const Side &before : sides_[root])
            if (before.comparison == c) {
                one.band = std::max(one.band, before.band);
                one.hit_at = std::max(one.hit_at, before.hit_at);
                near_it = std::max(one.band, before.reach);
            }
        one.reach = one.band + at.error(g);
        if (!(std::fabs(g.g) <= near_it) && !(hit && whole))
            continue;
        const double drift = at.drift(g, [&] { return comparisons().residual(root, c); });
        if (!(std::fabs(drift) > 0.0))
            continue;
        one.side = drift > 0.0 ? 1 : -1;
        given.add(c, comparisons().holds(root, c, one.side));
        on.push_back(one);
    }
    if (on.empty() ||
        (m_.eval.evaluate(roots_->comparisons->expression(root, given)) > 0.5) != holds)
        return false;
    put(root, std::move(on));
    return true;
}

// Of an instant read again a double later, a trigger is still on the side it took at a hit, but
// where a switch has moved its threshold since: it is then read as it stands.
void CrossingSides::begin_read(double t, const double *x) {
    if (!any())
        return;
    const auto each = [&](const auto &visit) {
        for (std::size_t root = 0; root < sides_.size(); ++root)
            for (Side &one : sides_[root])
                visit(root, one);
    };
    bool is_again = false;
    each([&](std::size_t, const Side &one) { is_again = is_again || one.hit_at == t; });
    if (is_again) {
        m_.at(std::nextafter(t, never), x);
        each([&](std::size_t root, Side &one) {
            if (one.hit_at == t && residual(root, one) != one.residual)
                one.hit_at = never;
        });
        m_.at(t, x);
    }
    each([&](std::size_t root, Side &one) {
        if (one.hit_at != t)
            one.hit_at = never;
        one.residual = residual(root, one);
    });
    let_go_of_those_off(t, x);
}

void CrossingSides::keep_against_the_flow(int ei, EventResiduals &at) {
    if (!has(ei))
        return;
    const auto root = static_cast<std::size_t>(root_of(ei));
    for (Side &one : sides_[root]) {
        if (!one.is_kept)
            continue;
        const HeldNormal g = comparisons().read(root, one.comparison);
        const auto read = [&] { return comparisons().residual(root, one.comparison); };
        if (g.g * one.side < 0.0 && at.drift(g, read) * one.side > 0.0)
            one.band = one.reach;
    }
}

void CrossingSides::let_go_if_moved(int ei, EventResiduals &at, bool written) {
    if (!has(ei))
        return;
    const auto root = static_cast<std::size_t>(root_of(ei));
    let_go(root, [&](const Side &one) {
        const HeldNormal g = comparisons().read(root, one.comparison);
        if (g.g != one.residual || !written)
            return g.g != one.residual;
        const auto read = [&] { return comparisons().residual(root, one.comparison); };
        return !(at.drift(g, read) * one.side > 0.0);
    });
}

void CrossingSides::settle(int ei, bool holds, EventResiduals &at) {
    const int k = root_of(ei);
    if (k < 0)
        return;
    const auto root = static_cast<std::size_t>(k);
    // One that reads the time alone is found to the double, and is off its threshold there.
    const bool is_kept = !roots_->reads_time_alone(roots_->event_roots[root].cvode_slot) &&
                         take(ei, holds, at, false);
    const double t = m_.model.current_time();
    for (Side &one : sides_[root]) {
        one.is_kept = is_kept;
        one.hit_at = one.hit_at == t ? std::nextafter(t, -never) : never;
    }
    let_go(root, [&](const Side &one) { return !one.is_kept && one.hit_at == never; });
}

void CrossingSides::let_go_of(int ei) {
    if (has(ei))
        put(static_cast<std::size_t>(root_of(ei)), {});
}

bool CrossingSides::let_go_of_those_off(double t, const double *x) {
    m_.at(t, x);
    bool any_gone = false;
    for (std::size_t root = 0; root < sides_.size(); ++root)
        if (!sides_[root].empty())
            any_gone =
                let_go(root, [&](const Side &one) { return !is_within(root, one, one.reach); }) ||
                any_gone;
    return any_gone;
}

void CrossingSides::leave_to_the_next(std::vector<NetworkModel::CarriedSide> &carried) const {
    for (std::size_t root = 0; root < sides_.size(); ++root)
        for (const Side &one : sides_[root])
            if (one.is_kept && is_within(root, one, one.reach))
                carried.push_back({comparisons().event_of(root), static_cast<int>(one.comparison),
                                   /*surface=*/"", one.side, one.band, residual(root, one)});
}

void CrossingSides::take_over(const std::vector<NetworkModel::CarriedSide> &carried,
                              EventResiduals &at) {
    for (const NetworkModel::CarriedSide &from : carried) {
        const int k = root_of(from.event_idx);
        const auto root = static_cast<std::size_t>(k);
        Side one;
        one.comparison = static_cast<std::size_t>(from.comparison);
        if (k < 0 || from.side == 0 || one.comparison >= comparisons().count(root) ||
            (roots_->slides != nullptr &&
             roots_->slides->triggers().given(from.event_idx).has(one.comparison)))
            continue;
        const HeldNormal g = comparisons().read(root, one.comparison);
        const auto read = [&] { return comparisons().residual(root, one.comparison); };
        if (std::fabs(g.g - from.residual) > at.rounding(g) ||
            !(at.drift(g, read) * from.side > 0.0))
            continue;
        one.side = from.side;
        one.residual = g.g;
        one.band = from.band;
        one.reach = std::max(one.band, std::fabs(g.g));
        one.is_kept = true;
        sides_[root].push_back(one);
        ++how_many_;
    }
}

} // namespace bngsim::held
