// The stops of a held run. See held_schedule.hpp.

#include "held_schedule.hpp"

#include <algorithm>
#include <cstddef>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bngsim::held {

namespace {

std::vector<Stop> build_stops(const std::vector<HeldInstant> &instants,
                              const std::vector<double> &pulse_stops, double t_start,
                              bool strict_ascending) {
    std::vector<Stop> out;
    out.reserve(instants.size() + pulse_stops.size());
    double last = t_start;
    for (const HeldInstant &in : instants) {
        if (!(in.t > last)) {
            if (strict_ascending) {
                throw std::invalid_argument(
                    "run_held: the plan's instants must be after the start and ascending, got " +
                    std::to_string(in.t) + " after " + std::to_string(last));
            }
            continue;
        }
        out.push_back({in.t, &in, false});
        last = in.t;
    }
    std::vector<double> pulses(pulse_stops);
    std::sort(pulses.begin(), pulses.end());
    for (double t : pulses) {
        if (!(t > t_start))
            continue;
        out.push_back({t, nullptr, true});
    }
    // An instant and a pulse stop on one double are one stop: the instant,
    // restarted as a pulse stop is.
    std::stable_sort(out.begin(), out.end(), [](const Stop &a, const Stop &b) {
        return a.t < b.t || (a.t == b.t && a.instant != nullptr && b.instant == nullptr);
    });
    std::vector<Stop> merged;
    merged.reserve(out.size());
    for (const Stop &s : out) {
        if (!merged.empty() && merged.back().t == s.t) {
            merged.back().pulse = merged.back().pulse || s.pulse;
            continue;
        }
        merged.push_back(s);
    }
    return merged;
}

template <class List, class LeftOut> void drop(List &list, const LeftOut &left_out) {
    list.erase(std::remove_if(list.begin(), list.end(), left_out), list.end());
}

// Adds `in` to `plan`, in the order of a plan: its instants by time, and each one's switches
// and events by index.
void merge(const HeldInstant &in, std::vector<HeldInstant> &plan) {
    const auto at =
        std::lower_bound(plan.begin(), plan.end(), in.t,
                         [](const HeldInstant &other, double t) { return other.t < t; });
    if (at == plan.end() || at->t != in.t) {
        plan.insert(at, in);
        return;
    }
    const auto add = [](auto &to, const auto &from, const auto &before) {
        to.insert(to.end(), from.begin(), from.end());
        std::stable_sort(to.begin(), to.end(), before);
    };
    const auto by_slot = [](const HeldFlip &a, const HeldFlip &b) { return a.slot < b.slot; };
    add(at->flips, in.flips, by_slot);
    add(at->row_flips, in.row_flips, by_slot);
    add(at->event_stops, in.event_stops,
        [](const HeldEventStop &a, const HeldEventStop &b) { return a.event_idx < b.event_idx; });
    if (at->clocks.empty()) {
        at->clocks = in.clocks;
        at->clock_values = in.clock_values;
    }
}

} // namespace

StopSchedule::StopSchedule(const HeldPlan &plan, double t_start)
    : stops(build_stops(plan.instants, plan.stops, t_start, /*strict_ascending=*/true)) {}

void StopSchedule::replace_after(double t_now, HeldRescheduleResult &&rr,
                                 const std::vector<int> &fired, const HeldPlan &plan,
                                 const Host &host) {
    std::set<int> slots;
    std::set<int> triggers;
    for (const int ei : fired) {
        const HeldEventMeta &meta = plan.event_meta.at(static_cast<std::size_t>(ei));
        slots.insert(meta.moved_slots.begin(), meta.moved_slots.end());
        triggers.insert(meta.moved_triggers.begin(), meta.moved_triggers.end());
    }
    drop_taken(t_now, rr.instants, triggers, host);
    for (const HeldInstant &due : still_due(t_now, rr.instants, slots, triggers, host))
        merge(due, rr.instants);
    dyn_instants = std::move(rr.instants);
    stops = build_stops(dyn_instants, rr.stops, t_now, /*strict_ascending=*/false);
    idx = 0;
}

const std::vector<HeldEventStop> &StopSchedule::event_stops(const std::vector<HeldEventStop> &at_t,
                                                            double t, const Host &host) {
    const Stop *next = peek();
    if (next == nullptr || next->instant == nullptr || next->instant->event_stops.empty() ||
        !host.one_instant(t, next->t))
        return at_t;
    const bool past_a_crossing = std::any_of(
        at_t.begin(), at_t.end(), [](const HeldEventStop &st) { return st.moved_from_crossing; });
    read_ = at_t;
    for (const HeldEventStop &st : next->instant->event_stops) {
        if (st.moved_from_crossing && !past_a_crossing)
            continue;
        read_.push_back(st);
        read_.back().to_come = true;
    }
    return read_;
}

Turns StopSchedule::turns(double t, const Host &host) const {
    Turns all = turned_.reach(t, host) ? turned_ : Turns{};
    for (std::size_t i = idx; i < stops.size() && host.one_instant(t, stops[i].t); ++i)
        if (stops[i].instant != nullptr)
            all.add(*stops[i].instant, host);
    return all;
}

void StopSchedule::drop_taken(double t_now, std::vector<HeldInstant> &next,
                              const std::set<int> &moved, const Host &host) const {
    const auto has_yet = [&](int ei, double t) {
        for (std::size_t i = idx; i < stops.size(); ++i) {
            if (stops[i].t > t && !host.one_instant(t, stops[i].t))
                return false;
            if (stops[i].instant == nullptr || !host.one_instant(t, stops[i].t))
                continue;
            for (const HeldEventStop &st : stops[i].instant->event_stops)
                if (st.event_idx == ei)
                    return true;
        }
        return false;
    };
    for (HeldInstant &in : next) {
        if (!host.one_instant(t_now, in.t))
            return;
        drop(in.event_stops, [&](const HeldEventStop &st) {
            return moved.count(st.event_idx) == 0 && !has_yet(st.event_idx, in.t);
        });
    }
}

std::vector<HeldInstant> StopSchedule::still_due(double t_now, const std::vector<HeldInstant> &next,
                                                 std::set<int> slots, std::set<int> triggers,
                                                 const Host &host) const {
    std::vector<HeldInstant> due;
    for (std::size_t i = idx; i < stops.size() && host.one_instant(t_now, stops[i].t); ++i)
        if (stops[i].instant != nullptr)
            due.push_back(*stops[i].instant);
    if (due.empty())
        return due;
    for (const HeldInstant &in : next) {
        if (!host.one_instant(t_now, in.t))
            break;
        for (const HeldFlip &fl : in.flips)
            slots.insert(fl.slot);
        for (const HeldEventStop &st : in.event_stops)
            triggers.insert(st.event_idx);
    }
    const auto of_a_slot = [&](const HeldFlip &fl) { return slots.count(fl.slot) != 0; };
    for (HeldInstant &in : due) {
        drop(in.flips, of_a_slot);
        drop(in.row_flips, of_a_slot);
        drop(in.event_stops,
             [&](const HeldEventStop &st) { return triggers.count(st.event_idx) != 0; });
    }
    drop(due, [](const HeldInstant &in) { return in.flips.empty() && in.event_stops.empty(); });
    return due;
}

void check_clocks(const HeldInstant &in, int n) {
    if (in.clocks.size() != in.clock_values.size())
        throw std::invalid_argument("run_held: an instant at t = " + std::to_string(in.t) +
                                    " has " + std::to_string(in.clock_values.size()) +
                                    " clock values for " + std::to_string(in.clocks.size()) +
                                    " clocks");
    for (int i : in.clocks)
        if (i < 0 || i >= n)
            throw std::invalid_argument("run_held: an instant at t = " + std::to_string(in.t) +
                                        " names clock species " + std::to_string(i) +
                                        ", which the model does not have");
}

} // namespace bngsim::held
