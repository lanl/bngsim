// See held_followers.hpp.

#include "held_followers.hpp"

#include "held_schedule.hpp"
#include "held_settle.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

namespace bngsim::held {

void add_flips_just_before(Flips &flips, const std::optional<RecentFlips> &last,
                           const HeldPlan &plan, double t0, double t, double root_tol) {
    if (last && t > last->t && (t - last->t <= root_tol || just_after(last->t) == t))
        for (std::size_t k = 0; k < last->flips.after.size(); ++k)
            flips.add(last->flips.after[k], last->flips.before[k].value);
    if (just_after(t0) != t)
        return;
    for (const HeldFlip &was : plan.start_row_flips) {
        HeldFlip is = was;
        is.value = plan.branches[static_cast<std::size_t>(was.slot)];
        flips.add(std::move(is), was.value);
    }
}

void speed_just_past(const Flips &flips, const std::vector<RecentEvents> &recent, double t,
                     std::vector<double> &speed) {
    const bool past_events = !recent.empty() && just_after(recent.back().t) == t;
    for (std::size_t j = 0; j < speed.size(); ++j) {
        const int column = static_cast<int>(j);
        if (!flips.empty())
            speed[j] = rate_of(flips.after.front(), column);
        const bool apart =
            std::any_of(flips.after.begin(), flips.after.end(), [&](const HeldFlip &fl) {
                return !taus_agree(rate_of(fl, column), speed[j]);
            });
        if (apart || (past_events && recent.back().tau[j] != 0.0))
            speed[j] = std::numeric_limits<double>::quiet_NaN();
    }
}

Followers::Followers(Integrator &integ, Host &host, const HeldPlan &plan, double t,
                     const std::vector<double> &x, const std::vector<double> &x_after,
                     std::vector<HeldFlip> before, Flips flips)
    : integ_(integ), host_(host), plan_(plan), t_(t), x_(x), x_after_(x_after),
      before_(std::move(before)), flips_(std::move(flips)) {
    for (const HeldFlip &fl : before_)
        keep(fl.slot);
    for (const HeldFlip &fl : flips_.after)
        keep(fl.slot);
    for (const HeldDependent &dep : plan_.dependents)
        keep(dep.slot);
    for (const HeldRoot &root : plan_.roots)
        for (const HeldRootSlot &sl : root.slots)
            keep(sl.slot);
    find_rooted();
    put_back();
}

std::optional<std::vector<double>> Followers::speed_of(const std::function<bool()> &turned,
                                                       std::vector<int> &at_a_tie) {
    auto speed = speed_apart(turned, at_a_tie);
    put_back();
    return speed;
}

std::optional<std::vector<double>> Followers::speed_apart(const std::function<bool()> &turned,
                                                          std::vector<int> &at_a_tie) {
    const std::size_t n = flips_.after.size();
    if (turned_with(std::vector<char>(n, 0), turned) ||
        !turned_with(std::vector<char>(n, 1), turned))
        return std::nullopt;
    std::vector<std::size_t> each(n);
    std::iota(each.begin(), each.end(), std::size_t{0});
    std::vector<double> speed(static_cast<std::size_t>(integ_.columns()), 0.0);
    for (int j = 0; j < integ_.columns(); ++j) {
        const std::vector<RateGroup> groups =
            grouped(each, [&](std::size_t k) { return rate_of(flips_.after[k], j); });
        const std::optional<double> by =
            groups.size() == 1 ? groups.front().tau : turned_apart(groups, turned);
        if (by.has_value())
            speed[static_cast<std::size_t>(j)] = *by;
        else
            add_unique(at_a_tie, j);
    }
    return speed;
}

std::optional<std::vector<double>>
Followers::speed_of_event(int event, double root_tol,
                          const std::function<HeldEventRootTau()> &own_crossing,
                          std::vector<int> &at_a_tie) {
    const auto fires = [&] {
        std::vector<char> truths;
        host_.columns().eval_event_triggers(t_, x_, truths);
        const auto ei = static_cast<std::size_t>(event);
        return ei < truths.size() && truths[ei] != 0;
    };
    std::optional<std::vector<double>> speed = speed_apart(fires, at_a_tie);
    if (speed.has_value()) {
        stand(std::vector<char>(flips_.after.size(), 0));
        const HeldEventRootTau own = own_crossing();
        if (own.away <= std::max(root_tol, kHeldOrderBand * own.sigma_t))
            for (std::size_t j = 0; j < speed->size(); ++j)
                if (!taus_agree((*speed)[j], own.tau[j]))
                    add_unique(at_a_tie, static_cast<int>(j));
    }
    put_back();
    return speed;
}

void Followers::put_back() {
    host_.row_branches(kept_);
    bool in_rhs = false;
    host_.update_dependents(t_, x_after_.data(), in_rhs);
    integ_.parameters_changed();
}

void Followers::find_rooted() {
    host_.row_branches(before_);
    bool in_rhs = false;
    host_.update_dependents(t_, x_.data(), in_rhs);
    for (std::size_t r = 0; r < plan_.roots.size(); ++r)
        for (std::size_t k = 0; k < plan_.roots[r].slots.size(); ++k) {
            const int slot = plan_.roots[r].slots[k].slot;
            if (std::none_of(flips_.after.begin(), flips_.after.end(),
                             [&](const HeldFlip &fl) { return fl.slot == slot; }))
                rooted_.push_back({r, k});
        }
    const std::vector<HeldFlip> off = rooted_off();
    rooted_.erase(std::remove_if(rooted_.begin(), rooted_.end(),
                                 [&](const std::pair<std::size_t, std::size_t> &at) {
                                     const int slot = plan_.roots[at.first].slots[at.second].slot;
                                     return std::any_of(
                                         off.begin(), off.end(),
                                         [&](const HeldFlip &fl) { return fl.slot == slot; });
                                 }),
                  rooted_.end());
}

std::vector<HeldFlip> Followers::rooted_off() {
    std::vector<HeldFlip> off;
    if (rooted_.empty())
        return off;
    host_.eval_roots(t_, x_.data(), u_);
    for (const auto &[r, k] : rooted_) {
        const HeldRootSlot &sl = plan_.roots[r].slots[k];
        const double scale =
            host_.eval_roundn_scale(static_cast<int>(r), static_cast<int>(k), t_, x_.data());
        const double side = slot_value_at(sl, u_[r], scale);
        if (!same_value(side, host_.branch(sl.slot)))
            off.push_back(HeldFlip{sl.slot, side, sl.in_rhs, {}, {}});
    }
    return off;
}

void Followers::stand(const std::vector<char> &flipped) {
    std::vector<HeldFlip> slots = before_;
    for (std::size_t k = 0; k < flipped.size(); ++k)
        slots.push_back(flipped[k] != 0 ? flips_.after[k] : flips_.before[k]);
    host_.row_branches(slots);
    for (std::size_t pass = 0; pass <= plan_.dependents.size() + rooted_.size(); ++pass) {
        bool in_rhs = false;
        const bool changed = host_.update_dependents(t_, x_.data(), in_rhs);
        const std::vector<HeldFlip> off = rooted_off();
        host_.row_branches(off);
        if (!changed && off.empty())
            break;
    }
    integ_.parameters_changed();
}

std::optional<double> Followers::turned_apart(std::vector<RateGroup> groups,
                                              const std::function<bool()> &turned) {
    if (!std::all_of(groups.begin(), groups.end(),
                     [](const RateGroup &g) { return std::isfinite(g.tau); }))
        return std::nullopt;
    std::sort(groups.begin(), groups.end(),
              [](const RateGroup &a, const RateGroup &b) { return a.tau < b.tau; });
    const std::optional<double> up = turned_by(groups, turned);
    std::reverse(groups.begin(), groups.end());
    return up == turned_by(groups, turned) ? up : std::nullopt;
}

std::optional<double> Followers::turned_by(const std::vector<RateGroup> &groups,
                                           const std::function<bool()> &turned) {
    std::optional<double> by;
    std::vector<char> so_far(flips_.after.size(), 0);
    bool was = false;
    for (const auto &[tau, members] : groups) {
        for (const std::size_t k : members)
            so_far[k] = 1;
        const bool now = turned_with(so_far, turned);
        if (now && !was) {
            if (by.has_value())
                return std::nullopt;
            by = tau;
        }
        was = now;
    }
    return by;
}

} // namespace bngsim::held
