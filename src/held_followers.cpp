// See held_followers.hpp.

#include "held_followers.hpp"

#include "held_schedule.hpp"
#include "held_settle.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace bngsim::held {

void FlipsHere::add(const HeldFlip &was, const HeldFlip &is, std::vector<double> speed) {
    before.push_back(was);
    after.push_back(is);
    speeds.push_back(std::move(speed));
}

void add_flips_just_before(FlipsHere &flips, const RecentBatch &last, const HeldPlan &plan,
                           double t0, double t, double root_tol, int nc) {
    const double since = t - last.t;
    if (last.valid && since > 0.0 && (since <= root_tol || just_after(last.t) == t))
        for (std::size_t k = 0; k < last.new_flips.size(); ++k)
            flips.add(last.orig_flips[k], last.new_flips[k], speeds_of(last.new_flips[k], nc));
    if (just_after(t0) != t)
        return;
    for (const HeldFlip &was : plan.start_row_flips) {
        HeldFlip is = was;
        is.value = plan.branches[static_cast<std::size_t>(was.slot)];
        flips.add(was, is, speeds_of(is, nc));
    }
}

void speed_just_past(const FlipsHere &flips, const RecentEventBatch &events, double t,
                     std::vector<double> &speed) {
    const bool past_events = events.valid && just_after(events.t) == t;
    for (std::size_t j = 0; j < speed.size(); ++j) {
        if (!flips.speeds.empty())
            speed[j] = flips.speeds.front()[j];
        const bool apart =
            std::any_of(flips.speeds.begin(), flips.speeds.end(),
                        [&](const auto &other) { return !taus_agree(other[j], speed[j]); });
        if (apart || (past_events && events.tau[j] != 0.0))
            speed[j] = std::numeric_limits<double>::quiet_NaN();
    }
}

Followers::Followers(Integrator &integ, Host &host, const HeldPlan &plan, double t,
                     const std::vector<double> &x, std::vector<HeldFlip> before, FlipsHere flips)
    : integ_(integ), host_(host), plan_(plan), t_(t), x_(x), before_(std::move(before)),
      flips_(std::move(flips)) {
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
}

std::optional<std::vector<double>> Followers::speed_of(const std::function<bool()> &turned,
                                                       std::vector<int> &at_a_tie) {
    const std::size_t n = flips_.after.size();
    if (turned_with(std::vector<char>(n, 0), turned) ||
        !turned_with(std::vector<char>(n, 1), turned))
        return std::nullopt;
    std::vector<double> speed(static_cast<std::size_t>(integ_.columns()), 0.0);
    for (std::size_t j = 0; j < speed.size(); ++j) {
        const std::vector<Group> groups = groups_in(j);
        const std::optional<double> by =
            groups.size() == 1 ? groups.front().first : turned_apart(groups, turned);
        if (by.has_value())
            speed[j] = *by;
        else if (std::find(at_a_tie.begin(), at_a_tie.end(), static_cast<int>(j)) == at_a_tie.end())
            at_a_tie.push_back(static_cast<int>(j));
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
    std::optional<std::vector<double>> speed = speed_of(fires, at_a_tie);
    if (!speed.has_value())
        return speed;
    stand(std::vector<char>(flips_.after.size(), 0));
    const HeldEventRootTau own = own_crossing();
    if (own.away <= std::max(root_tol, kHeldOrderBand * own.sigma_t))
        for (std::size_t j = 0; j < speed->size(); ++j)
            if (!taus_agree((*speed)[j], own.tau[j]) &&
                std::find(at_a_tie.begin(), at_a_tie.end(), static_cast<int>(j)) == at_a_tie.end())
                at_a_tie.push_back(static_cast<int>(j));
    return speed;
}

void Followers::put_back(const std::vector<double> &x) {
    host_.row_branches(kept_);
    bool in_rhs = false;
    host_.update_dependents(t_, x.data(), in_rhs);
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

std::vector<Followers::Group> Followers::groups_in(std::size_t j) const {
    std::vector<Group> groups;
    for (std::size_t k = 0; k < flips_.speeds.size(); ++k) {
        const double tau = flips_.speeds[k][j];
        const auto same = std::find_if(groups.begin(), groups.end(),
                                       [&](const Group &g) { return taus_agree(g.first, tau); });
        if (same != groups.end())
            same->second.push_back(k);
        else
            groups.push_back({tau, {k}});
    }
    return groups;
}

std::optional<double> Followers::turned_apart(std::vector<Group> groups,
                                              const std::function<bool()> &turned) {
    if (!std::all_of(groups.begin(), groups.end(),
                     [](const Group &g) { return std::isfinite(g.first); }))
        return std::nullopt;
    std::sort(groups.begin(), groups.end());
    const std::optional<double> up = turned_by(groups, turned);
    std::reverse(groups.begin(), groups.end());
    return up == turned_by(groups, turned) ? up : std::nullopt;
}

std::optional<double> Followers::turned_by(const std::vector<Group> &groups,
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
