// The stops of a held run. See held_schedule.hpp.

#include "held_schedule.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bngsim::held {

namespace {

template <class List, class LeftOut> void drop(List &list, const LeftOut &left_out) {
    list.erase(std::remove_if(list.begin(), list.end(), left_out), list.end());
}

// Adds what `in` does to `to`, each list in the order of a plan: by index.
void merge(const HeldInstant &in, HeldInstant &to) {
    const auto add = [](auto &list, const auto &from, const auto &before) {
        list.insert(list.end(), from.begin(), from.end());
        std::stable_sort(list.begin(), list.end(), before);
    };
    const auto by_slot = [](const HeldFlip &a, const HeldFlip &b) { return a.slot < b.slot; };
    add(to.flips, in.flips, by_slot);
    add(to.row_flips, in.row_flips, by_slot);
    add(to.event_stops, in.event_stops,
        [](const HeldEventStop &a, const HeldEventStop &b) { return a.event_idx < b.event_idx; });
    to.lands_clocks = to.lands_clocks || in.lands_clocks;
}

int trigger_key(int event_idx) { return -1 - event_idx; }

} // namespace

StopSchedule::StopSchedule(const HeldPlan &plan, double t_start)
    : clocks_(Clocks(), &plan.clocks), start_over_(plan.start_over) {
    double last = t_start;
    for (const HeldInstant &in : plan.instants) {
        if (!(in.t > last))
            throw std::invalid_argument(
                "run_held: the plan's instants must be after the start and ascending, got " +
                std::to_string(in.t) + " after " + std::to_string(last));
        last = in.t;
        // The plan's own instant, not a copy.
        stops_.emplace_hint(stops_.end(), in.t, Stop{in.t, Instant(Instant(), &in), false, {}});
    }
    set_pulses(plan.stops, t_start);
}

StopSchedule::Clocks StopSchedule::clocks_of(const Stop &stop) const {
    if (stop.clocks != nullptr || stop.instant == nullptr)
        return stop.clocks;
    return stop.instant->lands_clocks && !clocks_->species.empty() ? clocks_ : nullptr;
}

Stop StopSchedule::next() const {
    Stop stop = stops_.begin()->second;
    stop.clocks = clocks_of(stop);
    return stop;
}

void StopSchedule::advance() {
    if (stops_.empty())
        return;
    const auto first = stops_.begin();
    list(first->first, first->second.instant.get(), false);
    stops_.erase(first);
}

void StopSchedule::list(double t, const HeldInstant *in, bool listed) {
    if (!crossings_.has_value() || in == nullptr)
        return;
    const auto one = [&](int key) {
        if (listed)
            (*crossings_)[key].insert(t);
        else
            (*crossings_)[key].erase(t);
    };
    for (const HeldFlip &fl : in->flips)
        one(fl.slot);
    for (const HeldEventStop &st : in->event_stops)
        one(trigger_key(st.event_idx));
}

void StopSchedule::put(double t, Instant in, Clocks clocks) {
    auto at = stops_.lower_bound(t);
    if (at == stops_.end() || at->first != t) {
        if (in == nullptr)
            return;
        at = stops_.emplace_hint(at, t, Stop{t, nullptr, false, {}});
    }
    Stop &stop = at->second;
    list(t, stop.instant.get(), false);
    list(t, in.get(), true);
    stop.instant = std::move(in);
    stop.clocks = std::move(clocks);
    if (stop.instant == nullptr && !stop.pulse)
        stops_.erase(at);
}

void StopSchedule::set_pulses(const std::vector<double> &pulses, double t_start) {
    for (const double t : pulses_) {
        const auto at = stops_.find(t);
        if (at == stops_.end())
            continue;
        at->second.pulse = false;
        if (at->second.instant == nullptr)
            stops_.erase(at);
    }
    pulses_ = pulses;
    drop(pulses_, [&](double t) { return !(t > t_start); });
    // An instant and a pulse stop on one double are one stop: the instant, restarted as a pulse
    // stop is.
    for (const double t : pulses_)
        stops_.try_emplace(t, Stop{t, nullptr, true, {}}).first->second.pulse = true;
}

template <class Change> void StopSchedule::amend(double t, const Change &change, Clocks clocks) {
    const auto at = stops_.find(t);
    const Instant now = at == stops_.end() ? nullptr : at->second.instant;
    as_given_.emplace(t, now);
    HeldInstant in;
    in.t = t;
    if (now != nullptr)
        in = *now;
    change(in);
    const bool idle = in.flips.empty() && in.event_stops.empty();
    put(t, idle ? nullptr : std::make_shared<const HeldInstant>(std::move(in)), std::move(clocks));
}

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
    for (const int k : slots)
        taken_.erase(k);
    for (const int ei : triggers)
        taken_.erase(trigger_key(ei));
    if (!crossings_.has_value()) {
        crossings_.emplace();
        for (const auto &[t, stop] : stops_)
            list(t, stop.instant.get(), true);
    }
    const std::map<int, double> next = next_of_those_taken();
    const std::vector<Stop> due = just_past(t_now, host);
    splice(t_now, std::move(rr));
    drop_taken(next);
    keep_due(t_now, due, std::move(slots), std::move(triggers), host);
}

void StopSchedule::splice(double t_now, HeldRescheduleResult &&rr) {
    if (rr.whole) {
        stops_.clear();
        crossings_->clear();
    } else {
        for (auto &[t, in] : as_given_)
            put(t, std::move(in));
        while (next_time() <= t_now)
            advance();
    }
    as_given_.clear();
    for (const double t : rr.gone)
        put(t, nullptr);
    for (HeldInstant &in : rr.instants) {
        const double t = in.t;
        if (t > t_now)
            put(t, std::make_shared<const HeldInstant>(std::move(in)));
    }
    clocks_ = std::make_shared<const HeldClocks>(std::move(rr.clocks));
    set_pulses(rr.stops, t_now);
}

std::map<int, double> StopSchedule::next_of_those_taken() const {
    std::map<int, double> next;
    for (const auto &[key, t_taken] : taken_) {
        const auto of_key = crossings_->find(key);
        if (of_key != crossings_->end() && !of_key->second.empty())
            next.emplace(key, *of_key->second.begin());
    }
    return next;
}

void StopSchedule::drop_taken(const std::map<int, double> &due) {
    const std::map<int, double> next = next_of_those_taken();
    for (auto it = taken_.begin(); it != taken_.end();) {
        const auto [key, t_taken] = *it;
        const auto again = next.find(key);
        const auto was = due.find(key);
        if (again == next.end() ||
            (was != due.end() &&
             again->second - t_taken >= std::fabs(was->second - again->second))) {
            it = taken_.erase(it); // its clocks are past it, and stay so
            continue;
        }
        const auto of_slot = [key = key](const HeldFlip &fl) { return fl.slot == key; };
        amend(again->second, [&, key = key](HeldInstant &in) {
            drop(in.flips, of_slot);
            drop(in.row_flips, of_slot);
            drop(in.event_stops,
                 [&](const HeldEventStop &st) { return trigger_key(st.event_idx) == key; });
        });
        ++it;
    }
}

std::vector<Stop> StopSchedule::just_past(double t, const Host &host) const {
    std::vector<Stop> out;
    for (const auto &[at, stop] : stops_) {
        if (!host.one_instant(t, at))
            break;
        if (stop.instant != nullptr) {
            out.push_back(stop);
            out.back().clocks = clocks_of(stop);
        }
    }
    return out;
}

void StopSchedule::keep_due(double t_now, const std::vector<Stop> &due, std::set<int> slots,
                            std::set<int> triggers, const Host &host) {
    if (due.empty())
        return;
    for (const Stop &stop : just_past(t_now, host)) {
        for (const HeldFlip &fl : stop.instant->flips)
            slots.insert(fl.slot);
        for (const HeldEventStop &st : stop.instant->event_stops)
            triggers.insert(st.event_idx);
    }
    const auto of_a_slot = [&](const HeldFlip &fl) { return slots.count(fl.slot) != 0; };
    for (const Stop &stop : due) {
        HeldInstant in = *stop.instant;
        drop(in.flips, of_a_slot);
        drop(in.row_flips, of_a_slot);
        drop(in.event_stops,
             [&](const HeldEventStop &st) { return triggers.count(st.event_idx) != 0; });
        if (in.flips.empty() && in.event_stops.empty())
            continue;
        // Its clocks land where the last plan had them, unless this one lands them there itself.
        in.lands_clocks = stop.clocks != nullptr;
        const auto at = stops_.find(stop.t);
        const bool lands = at != stops_.end() && clocks_of(at->second) != nullptr;
        amend(
            stop.t, [&](HeldInstant &here) { merge(in, here); }, lands ? nullptr : stop.clocks);
    }
}

const std::vector<HeldEventStop> &StopSchedule::event_stops(const std::vector<HeldEventStop> &at_t,
                                                            double t, const Host &host) {
    const Stop *next = peek();
    if (next == nullptr || next->instant == nullptr || next->instant->event_stops.empty() ||
        next->t <= start_over_ || !host.one_instant(t, next->t))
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
    for (const auto &[at, stop] : stops_) {
        if (!host.one_instant(t, at))
            break;
        if (stop.instant != nullptr)
            all.add(*stop.instant, host);
    }
    return all;
}

void StopSchedule::took(const HeldInstant &in, const Host &host) {
    turned_.add(in, host);
    for (const HeldFlip &fl : in.flips)
        taken_[fl.slot] = in.t;
    for (const HeldEventStop &st : in.event_stops)
        taken_[trigger_key(st.event_idx)] = in.t;
}

void check_clocks(const HeldClocks &clocks, int n) {
    if (clocks.start.size() != clocks.species.size() ||
        clocks.rates.size() != clocks.species.size())
        throw std::invalid_argument("run_held: the plan has " +
                                    std::to_string(clocks.start.size()) + " starting values and " +
                                    std::to_string(clocks.rates.size()) + " rates for " +
                                    std::to_string(clocks.species.size()) + " clocks");
    for (const int i : clocks.species)
        if (i < 0 || i >= n)
            throw std::invalid_argument("run_held: the plan names clock species " +
                                        std::to_string(i) + ", which the model does not have");
}

} // namespace bngsim::held
