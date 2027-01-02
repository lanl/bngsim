// The switches of a held run as a row, or the events of an instant, read them. See
// held_as_written.hpp.

#include "held_as_written.hpp"

#include "held_settle.hpp"
#include "held_surfaces.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <map>
#include <vector>

namespace bngsim::held {

void AsWritten::took(const HeldInstant *in) {
    if (in == nullptr)
        return;
    // A row can have two: Loop::take_timers_at_the_row.
    if (t_ != in->t)
        flips_.clear();
    drop_slots(flips_, in->flips);
    drop_slots(flips_, in->row_flips);
    flips_.insert(flips_.end(), in->row_flips.begin(), in->row_flips.end());
    t_ = in->t;
    if (!in->flips.empty())
        flipped_at_ = in->t;
    sched_.took(*in, host_);
}

void AsWritten::replanned(double t, const HeldRescheduleResult &rr) {
    if (t_ != t) {
        flips_.clear();
        t_ = t;
    }
    flipped_at_ = t;
    sched_.moved(rr.immediate_flips);
    drop_slots(flips_, rr.immediate_flips);
    flips_.insert(flips_.end(), rr.row_flips.begin(), rr.row_flips.end());
}

void AsWritten::rooted_at(double t, const double *x) {
    rooted_.clear();
    host_.eval_roots(t, x, u_);
    const Slides *slides = host_.slides();
    for (int r = 0; r < host_.n_roots(); ++r) {
        if (slides != nullptr && slides->on(r))
            continue; // its slots hold what its conditions give on it
        const HeldRoot &root = plan_.roots[static_cast<std::size_t>(r)];
        const double u = u_[static_cast<std::size_t>(r)];
        for (std::size_t j = 0; j < root.slots.size(); ++j) {
            const HeldRootSlot &sl = root.slots[j];
            const double scale = host_.eval_roundn_scale(r, static_cast<int>(j), t, x);
            const double want = slot_value_at(sl, u, scale);
            const double cur = host_.branch(sl.slot);
            if (!same_value(want, cur))
                rooted_.push_back(HeldFlip{sl.slot, want, sl.in_rhs, {}, {}});
        }
    }
}

bool AsWritten::set(double t, const double *x) {
    if (t_ != t)
        return false;
    const int n_rooted = host_.n_roots();
    const bool flips = !flips_.empty();
    if (!flips) {
        if (n_rooted == 0)
            return false;
        rooted_at(t, x);
        if (rooted_.empty())
            return false;
    }
    back_.clear();
    const auto keep = [&](int slot, bool in_rhs) {
        back_.push_back(HeldFlip{slot, host_.branch(slot), in_rhs, {}, {}});
    };
    for (const HeldFlip &fl : flips_)
        keep(fl.slot, fl.in_rhs);
    for (const HeldDependent &dep : plan_.dependents)
        keep(dep.slot, dep.in_rhs);
    for (int r = 0; r < n_rooted; ++r)
        for (const HeldRootSlot &sl : plan_.roots[static_cast<std::size_t>(r)].slots)
            keep(sl.slot, sl.in_rhs);
    host_.row_branches(flips ? flips_ : rooted_);
    const std::size_t passes = plan_.dependents.size() + static_cast<std::size_t>(n_rooted) + 1;
    for (std::size_t pass = 0; pass < passes; ++pass) {
        bool dep_rhs = false;
        bool changed = host_.update_dependents(t, x, dep_rhs);
        rooted_at(t, x);
        if (!rooted_.empty()) {
            host_.row_branches(rooted_);
            changed = true;
        }
        if (!changed)
            break;
    }
    integ_.parameters_changed();
    return true;
}

void AsWritten::set_back() {
    host_.row_branches(back_);
    integ_.parameters_changed();
}

void AsWritten::hold_bends(bool is_set, double t, const double *x) {
    std::vector<HeldFlip> bends;
    if (is_set && integ_.columns() > 0) {
        std::map<int, double> held;
        for (const HeldFlip &fl : back_)
            held.emplace(fl.slot, fl.value);
        host_.eval_roots(t, x, u_);
        for (int r = 0; r < host_.n_roots(); ++r) {
            const HeldRoot &root = plan_.roots[static_cast<std::size_t>(r)];
            double boundary = 0.0;
            if (!on_exact_surface(root, u_[static_cast<std::size_t>(r)], boundary))
                continue;
            for (std::size_t j = 0; j < root.slots.size(); ++j) {
                const HeldRootSlot &sl = root.slots[j];
                const auto own = held.find(sl.slot);
                if (sl.is_jump || own == held.end())
                    continue;
                double below = 0.0;
                double on = 0.0;
                double above = 0.0;
                slot_values_at_boundary(sl, boundary,
                                        host_.eval_roundn_scale(r, static_cast<int>(j), t, x),
                                        below, on, above);
                // Another is of a place an event has moved the state from.
                if (same_value(own->second, below) || same_value(own->second, above))
                    bends.push_back(HeldFlip{sl.slot, own->second, sl.in_rhs, {}, {}});
            }
        }
    }
    host_.hold_bends(std::move(bends));
}

void AsWritten::row(int i, double t) {
    const double *x = integ_.state();
    const bool is_set = set(t, x);
    if (host_.read_at_row(t, x))
        integ_.parameters_changed();
    host_.row(i, t, x, integ_.sensitivities());
    if (is_set)
        set_back();
}

void AsWritten::hold_between_turns(double t) {
    const Turns turns = sched_.turns(t, host_);
    const std::vector<Turn> turned = turns.in_rounding();
    std::vector<signed char> sides;
    if (!turned.empty()) {
        std::vector<HeldFlip> back;
        for (const Turn &turn : turned)
            back.push_back(HeldFlip{turn.slot, host_.branch(turn.slot), false, {}, {}});
        for (const HeldDependent &dep : plan_.dependents)
            back.push_back(HeldFlip{dep.slot, host_.branch(dep.slot), dep.in_rhs, {}, {}});
        const auto read = [&](bool all, double Turn::*side, double at) {
            std::vector<HeldFlip> set;
            for (const Turn &turn : turned)
                if (all || turns.rounded(turn))
                    set.push_back(HeldFlip{turn.slot, turn.*side, false, {}, {}});
            host_.row_branches(back);
            host_.row_branches(set);
            bool rhs = false;
            for (std::size_t pass = 0; pass <= plan_.dependents.size(); ++pass)
                if (!host_.update_dependents(at, integ_.state(), rhs))
                    break;
            return host_.read_triggers(at, integ_.state());
        };
        const std::vector<char> past =
            read(true, &Turn::after, just_after(std::max(t, turns.last())));
        const std::vector<char> after = read(false, &Turn::after, t);
        const std::vector<char> before = read(false, &Turn::before, t);
        host_.row_branches(back);
        integ_.parameters_changed();
        for (std::size_t ei = 0; ei < past.size(); ++ei)
            sides.push_back(past[ei] == after[ei] || past[ei] == before[ei] ? past[ei] : -1);
    }
    host_.hold_triggers(std::move(sides));
}

bool AsWritten::fire(double t, const std::vector<HeldEventStop> &stops,
                     const std::vector<RootHit> &hits, const std::vector<int> &seeds,
                     double root_tol, bool on_crossing, const std::function<void(int)> &after_fire,
                     std::vector<int> &fired, std::vector<HeldEventFireInfo> *records) {
    bool is_set = set(t, integ_.state());
    hold_bends(is_set, t, integ_.state());
    hold_between_turns(t);
    bool set_any = is_set;
    const std::function<void(int)> hook = [&](int ei) {
        if (is_set)
            set_back();
        if (after_fire)
            after_fire(ei);
        is_set = set(t, integ_.state());
        hold_bends(is_set, t, integ_.state());
        hold_between_turns(t);
        set_any = set_any || is_set;
    };
    const bool any = host_.fire_events(t, integ_.state(), sched_.event_stops(stops, t, host_), hits,
                                       seeds, root_tol, on_crossing, hook, fired, records);
    if (is_set)
        set_back();
    read_again_at_ = set_any || flipped_at_ == t ? just_after(t) : never_again;
    return any;
}

bool AsWritten::hold_as_past_the_start() {
    if (plan_.start_row_flips.empty())
        return false;
    const std::vector<char> past = host_.read_triggers(just_after(t0_), integ_.state());
    host_.hold_triggers({past.begin(), past.end()});
    return true;
}

bool AsWritten::read_at_start(const std::function<bool()> &read) {
    const bool is_set = hold_as_past_the_start() && set(t0_, integ_.state());
    hold_bends(is_set, t0_, integ_.state());
    const bool any = read();
    if (is_set)
        set_back();
    if (flipped_at_ == t0_)
        read_again_at_ = just_after(t0_);
    return any;
}

} // namespace bngsim::held
