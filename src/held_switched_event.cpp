// An event that fires because a switch flips. See held_switched_event.hpp.

#include "held_switched_event.hpp"

#include "held_columns_batch.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace bngsim::held {

namespace {

double just_after(double t) { return std::nextafter(t, std::numeric_limits<double>::infinity()); }

} // namespace

SwitchedEvent::SwitchedEvent(ColumnsBatch &batch, int event)
    : b_(batch), event_(event), flips_(batch.all) {
    add_flipped_just_before();
    for (const HeldFlip &fl : flips_.after)
        back_.push_back(HeldFlip{fl.slot, b_.host.branch(fl.slot), true, {}, {}});
}

void SwitchedEvent::add_flipped_just_before() {
    const RecentFlips &last = b_.loop.last_flips;
    const double since = b_.at.t - last.t;
    if (last.valid && since > 0.0 && (since <= b_.root_tol || just_after(last.t) == b_.at.t))
        for (std::size_t k = 0; k < last.flips.after.size(); ++k)
            flips_.add(last.flips.after[k], last.flips.before[k].value);
    if (just_after(b_.loop.t0) == b_.at.t)
        for (const HeldFlip &as_written : b_.plan.start_row_flips) {
            HeldFlip held = as_written;
            held.value = b_.plan.branches[static_cast<std::size_t>(held.slot)];
            flips_.add(std::move(held), as_written.value);
        }
}

std::optional<std::vector<double>> SwitchedEvent::speed() {
    const std::size_t n_flips = flips_.after.size();
    if (n_flips == 0)
        return std::nullopt;
    std::optional<std::vector<double>> speed;
    if (!fires_with(std::vector<char>(n_flips, 0)) && fires_with(std::vector<char>(n_flips, 1))) {
        std::vector<std::size_t> each(n_flips);
        std::iota(each.begin(), each.end(), std::size_t{0});
        speed.emplace(static_cast<std::size_t>(b_.nc), 0.0);
        for (int j = 0; j < b_.nc; ++j) {
            const std::vector<RateGroup> groups =
                grouped(each, [&](std::size_t k) { return rate_of(flips_.after[k], j); });
            const std::optional<double> by =
                groups.size() == 1 ? groups.front().tau : speed_apart(groups);
            if (by.has_value())
                (*speed)[static_cast<std::size_t>(j)] = *by;
            else
                add_unique(b_.at_a_tie, j);
        }
        check_own_crossing(*speed);
    }
    b_.set_slots(back_, b_.x_after);
    b_.set_back();
    return speed;
}

void SwitchedEvent::set_before(const std::vector<HeldFlip> &flips) {
    std::vector<HeldFlip> slots = b_.slots_moved.before;
    slots.insert(slots.end(), flips.begin(), flips.end());
    b_.set_slots(slots, b_.at.x);
}

bool SwitchedEvent::fires_with(const std::vector<char> &flipped) {
    std::vector<HeldFlip> sides;
    for (std::size_t k = 0; k < flipped.size(); ++k)
        sides.push_back(flipped[k] != 0 ? flips_.after[k] : flips_.before[k]);
    set_before(sides);
    std::vector<char> truths;
    b_.cols.eval_event_triggers(b_.at.t, b_.at.x, truths);
    const auto ei = static_cast<std::size_t>(event_);
    return ei < truths.size() && truths[ei] != 0;
}

std::optional<double> SwitchedEvent::speed_apart(std::vector<RateGroup> groups) {
    if (!std::all_of(groups.begin(), groups.end(),
                     [](const RateGroup &g) { return std::isfinite(g.tau); }))
        return std::nullopt;
    std::sort(groups.begin(), groups.end(),
              [](const RateGroup &a, const RateGroup &b) { return a.tau < b.tau; });
    const std::optional<double> up = fired_by(groups);
    std::reverse(groups.begin(), groups.end());
    return up == fired_by(groups) ? up : std::nullopt;
}

// None where more than one turns the trigger true, flipped in this order.
std::optional<double> SwitchedEvent::fired_by(const std::vector<RateGroup> &groups) {
    std::optional<double> by;
    std::vector<char> so_far(flips_.after.size(), 0);
    bool was = false;
    for (const RateGroup &g : groups) {
        for (const std::size_t k : g.members)
            so_far[k] = 1;
        const bool now = fires_with(so_far);
        if (now && !was) {
            if (by.has_value())
                return std::nullopt;
            by = g.tau;
        }
        was = now;
    }
    return by;
}

void SwitchedEvent::check_own_crossing(const std::vector<double> &speed) {
    set_before(flips_.before);
    const Arrival &at = b_.at;
    const HeldEventRootTau own = b_.cols.eval_event_root_tau(
        event_, at.t, at.t_span, at.x.data(), at.s.data(), at.f, at.f_scale, at.f_terms);
    if (own.away > b_.band(own.sigma_t))
        return;
    for (int j = 0; j < b_.nc; ++j)
        if (!taus_agree(speed[static_cast<std::size_t>(j)], own.tau[static_cast<std::size_t>(j)]))
            add_unique(b_.at_a_tie, j);
}

} // namespace bngsim::held
