// The stops of a held run. See held_schedule.hpp.

#include "held_schedule.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <memory>
#include <optional>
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

// Whether the run and its rows have nothing to do at `in`.
bool idle(const HeldInstant &in) {
    return in.flips.empty() && in.row_flips.empty() && in.event_stops.empty();
}

int trigger_key(int event_idx) { return -1 - event_idx; }

bool has(const std::vector<int> &list, int i) {
    return std::find(list.begin(), list.end(), i) != list.end();
}

// Whether two lists of the plan do the same, in a run with no columns.
bool same(const std::vector<HeldFlip> &a, const std::vector<HeldFlip> &b) {
    return std::equal(
        a.begin(), a.end(), b.begin(), b.end(), [](const HeldFlip &x, const HeldFlip &y) {
            return x.slot == y.slot && x.in_rhs == y.in_rhs && x.rounding == y.rounding &&
                   (x.value == y.value || (std::isnan(x.value) && std::isnan(y.value)));
        });
}

bool same(const std::vector<HeldEventStop> &a, const std::vector<HeldEventStop> &b) {
    return std::equal(
        a.begin(), a.end(), b.begin(), b.end(), [](const HeldEventStop &x, const HeldEventStop &y) {
            return x.event_idx == y.event_idx && x.touch == y.touch && x.strict == y.strict &&
                   x.reads_state == y.reads_state && x.fires_after == y.fires_after &&
                   x.stays == y.stays && x.moved_from_crossing == y.moved_from_crossing &&
                   x.on_timer == y.on_timer && x.past_timer == y.past_timer &&
                   x.never_holds == y.never_holds;
        });
}

bool same(const HeldInstant *a, const HeldInstant *b) {
    if (a == nullptr || b == nullptr)
        return a == b;
    return a->t == b->t && a->lands_clocks == b->lands_clocks && same(a->flips, b->flips) &&
           same(a->row_flips, b->row_flips) && same(a->event_stops, b->event_stops);
}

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
    placed_at_.erase(first->first);
    stops_.erase(first);
}

void StopSchedule::move(double from, double to, const Which &which, bool switches) {
    if (from == to)
        return;
    const Stop was = stops_.at(from);
    HeldInstant moved;
    if (switches)
        moved = *was.instant;
    moved.event_stops = was.instant->event_stops;
    drop(moved.event_stops, [&](const HeldEventStop &st) { return !which(st); });
    HeldInstant left = *was.instant;
    drop(left.event_stops, which);
    if (switches) {
        left.flips.clear();
        left.row_flips.clear();
        left.lands_clocks = false;
    }
    amend(
        from, [&](HeldInstant &in) { in = left; }, was.clocks);
    const auto there = stops_.find(to);
    const Clocks theirs = there != stops_.end() ? there->second.clocks : nullptr;
    amend(
        to, [&](HeldInstant &in) { merge(moved, in); }, switches ? clocks_of(was) : theirs);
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
    put(t, idle(in) ? nullptr : std::make_shared<const HeldInstant>(std::move(in)),
        std::move(clocks));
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
        for (auto it = stops_.begin(); it != stops_.end();) {
            it->second.instant = nullptr;
            it->second.clocks = nullptr;
            it = it->second.pulse && it->first > t_now ? std::next(it) : stops_.erase(it);
        }
        crossings_->clear();
    } else {
        for (auto &[t, in] : as_given_)
            put(t, std::move(in));
        while (next_time() <= t_now)
            advance();
        // The replan knows nothing of the stops the run has placed since the last.
        for (const double t : placed_at_)
            put(t, nullptr);
    }
    as_given_.clear();
    placed_at_.clear();
    for (const double t : rr.gone)
        put(t, nullptr);
    for (HeldInstant &in : rr.instants) {
        const double t = in.t;
        if (t > t_now)
            put(t, std::make_shared<const HeldInstant>(std::move(in)));
    }
    clocks_ = std::make_shared<const HeldClocks>(std::move(rr.clocks));
    if (!rr.same_stops)
        set_pulses(rr.stops, t_now);
}

bool StopSchedule::place_timers(double t_now, const std::vector<int> &fired,
                                const std::vector<int> &triggers,
                                const std::vector<TimerStop> &placed, const HeldPlan &plan) {
    if (!crossings_.has_value() || !as_given_.empty() || !theirs_alone(t_now, triggers))
        return false;
    // An event that stands true after its fire is held true at its trigger's next crossing.
    const bool stands = std::any_of(fired.begin(), fired.end(), [&](int ei) {
        const auto of_event = crossings_->find(trigger_key(ei));
        return !has(triggers, ei) && of_event != crossings_->end() && !of_event->second.empty();
    });
    if (stands)
        return false;
    std::optional<Changes> changed = changes(triggers, placed, plan);
    if (!changed.has_value())
        return false;
    for (auto &[t, stops] : *changed) {
        if (stops.empty()) {
            put(t, nullptr);
            placed_at_.erase(t);
            continue;
        }
        HeldInstant in;
        in.t = t;
        in.event_stops = std::move(stops);
        put(t, std::make_shared<const HeldInstant>(std::move(in)));
        placed_at_.insert(t);
    }
    // As after a replan, which has each crossing the run took past: nothing else has moved.
    taken_.clear();
    return true;
}

std::optional<StopSchedule::Changes> StopSchedule::changes(const std::vector<int> &triggers,
                                                           const std::vector<TimerStop> &placed,
                                                           const HeldPlan &plan) const {
    Changes all;
    for (const int ei : triggers) {
        const auto of_trigger = crossings_->find(trigger_key(ei));
        if (of_trigger != crossings_->end())
            for (const double t : of_trigger->second)
                all[t];
    }
    for (const TimerStop &p : placed)
        all[p.t].push_back(p.stop);
    const auto moves = [&](const HeldEventStop &st) {
        return !st.stays &&
               plan.event_meta.at(static_cast<std::size_t>(st.event_idx)).moves_schedule;
    };
    Changes changed;
    for (auto &[t, stops] : all) {
        const auto at = stops_.find(t);
        const HeldInstant *in = at != stops_.end() ? at->second.instant.get() : nullptr;
        std::vector<HeldEventStop> now;
        std::vector<HeldEventStop> others;
        if (in != nullptr)
            for (const HeldEventStop &st : in->event_stops)
                (has(triggers, st.event_idx) ? now : others).push_back(st);
        // A trigger held at its crossing (HeldEventStop::stays) has a stop there where the run
        // stops for something else, but where that can have the plan worked out again
        // (Planner._hold_at_crossings), which lists these after the others.
        const auto stays = [](const HeldEventStop &st) { return st.stays; };
        std::stable_sort(stops.begin(), stops.end(), [](const auto &a, const auto &b) {
            return a.stays != b.stays ? b.stays : a.event_idx < b.event_idx;
        });
        const bool alone = others.empty() && std::all_of(stops.begin(), stops.end(), stays) &&
                           (in == nullptr || (in->flips.empty() && in->row_flips.empty()));
        if (alone || std::any_of(stops.begin(), stops.end(), moves))
            drop(stops, stays);
        if (same(now, stops))
            continue;
        if (!theirs_alone(t, triggers))
            return std::nullopt;
        changed.emplace(t, std::move(stops));
    }
    return changed;
}

bool StopSchedule::theirs_alone(double t, const std::vector<int> &triggers) const {
    const auto theirs = [&](const Stop &stop) {
        return !stop.pulse && stop.instant->flips.empty() && stop.instant->row_flips.empty() &&
               std::all_of(stop.instant->event_stops.begin(), stop.instant->event_stops.end(),
                           [&](const HeldEventStop &st) { return has(triggers, st.event_idx); });
    };
    const auto from = stops_.lower_bound(t);
    for (auto it = from; it != stops_.end() && !apart(t, it->first); ++it)
        if (!theirs(it->second))
            return false;
    for (auto it = from; it != stops_.begin();) {
        --it;
        if (apart(t, it->first))
            break;
        if (!theirs(it->second))
            return false;
    }
    return true;
}

bool StopSchedule::same_rest(const StopSchedule &other) const {
    return taken_ == other.taken_ &&
           std::equal(stops_.begin(), stops_.end(), other.stops_.begin(), other.stops_.end(),
                      [](const auto &a, const auto &b) {
                          return a.first == b.first && a.second.pulse == b.second.pulse &&
                                 same(a.second.instant.get(), b.second.instant.get());
                      });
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
        if (idle(in))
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
