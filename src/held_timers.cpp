// The triggers a held run places itself: see held_timers.hpp.

#include "held_timers.hpp"
#include "held_schedule.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace bngsim {

CvodeSimulator::Impl::HeldTimers::HeldTimers(Impl &impl, const HeldPlan &plan)
    : model_(impl.model) {
    std::vector<int> ids;
    for (const HeldTimer &listed : plan.timers) {
        Timer timer;
        timer.trigger_id = impl.compile_held_expr(listed.trigger);
        ids.push_back(timer.trigger_id);
        for (std::size_t k = 0; k < listed.times.size(); ++k) {
            timer.comparisons.push_back(
                {impl.compile_held_expr(listed.times[k]), static_cast<bool>(listed.strict.at(k))});
            ids.push_back(timer.comparisons.back().time_id);
        }
        timers_.emplace(listed.event_idx, std::move(timer));
    }
    if (timers_.empty())
        return;
    reads_ = model_.kept_read_plan(ids);
    // A function can hold a switch of its own, whose slot stands on its side now and not at the
    // time asked about.
    if (reads_.full || !reads_.functions.empty())
        timers_.clear();
}

bool CvodeSimulator::Impl::HeldTimers::stops(double t_now, double t_end, const double *x,
                                             const std::vector<int> &triggers,
                                             std::vector<held::TimerStop> &out) {
    const auto known = [&](int ei) { return timers_.count(ei) != 0; };
    if (!held::apart(t_now, t_end) || !std::all_of(triggers.begin(), triggers.end(), known))
        return false;
    if (triggers.empty())
        return true;
    model_.evaluate_read_plan(t_now, x, reads_);
    const bool placed = std::all_of(triggers.begin(), triggers.end(), [&](int ei) {
        return place(ei, timers_.at(ei), t_now, t_end, out);
    });
    model_.set_current_time(t_now);
    return placed;
}

bool CvodeSimulator::Impl::HeldTimers::find_crossings(const Timer &timer, double t_now,
                                                      double t_end) {
    crossings_.clear();
    model_.set_current_time(t_now);
    for (const Comparison &c : timer.comparisons) {
        const double t = model_.evaluator().evaluate(c.time_id);
        if (std::isfinite(t) && t > t_now && t <= t_end)
            crossings_.push_back({t, c.strict});
    }
    std::sort(crossings_.begin(), crossings_.end(),
              [](const Crossing &a, const Crossing &b) { return a.t < b.t; });
    double last = t_now;
    for (const Crossing &c : crossings_) {
        if (!held::apart(last, c.t))
            return false;
        last = c.t;
    }
    return held::apart(last, t_end);
}

bool CvodeSimulator::Impl::HeldTimers::holds(const Timer &timer, double t) {
    model_.set_current_time(t);
    return model_.evaluator().evaluate(timer.trigger_id) > 0.5;
}

bool CvodeSimulator::Impl::HeldTimers::side_between(const Timer &timer, double a, double b,
                                                    bool &side) {
    // _held_plan._READ_AT
    side = holds(timer, a + (b - a) * 0.3819660112501051);
    return holds(timer, a + (b - a) * 0.6180339887498949) == side;
}

bool CvodeSimulator::Impl::HeldTimers::place(int event_idx, const Timer &timer, double t_now,
                                             double t_end, std::vector<held::TimerStop> &out) {
    if (!find_crossings(timer, t_now, t_end))
        return false;
    bool before = false;
    const double first = crossings_.empty() ? t_end : crossings_.front().t;
    // A trigger that turns at the fire itself is the plan's to place.
    if (!side_between(timer, t_now, first, before) || holds(timer, t_now) != before)
        return false;
    for (std::size_t j = 0; j < crossings_.size(); ++j) {
        const auto [t, strict] = crossings_[j];
        bool after = false;
        if (!side_between(timer, t, j + 1 < crossings_.size() ? crossings_[j + 1].t : t_end, after))
            return false;
        // As Planner._line_crossing: at the crossing the trigger can still stand on the side
        // before it (`time > 5` at 5), and then it turns a double later.
        const bool at_t = holds(timer, t);
        const bool turns_later = at_t != after;
        HeldEventStop stop;
        stop.event_idx = event_idx;
        stop.strict = strict;
        stop.fires_after = at_t;
        stop.stays = turns_later && at_t == before;
        if (!stop.stays || !at_t)
            out.push_back({t, stop});
        if (turns_later) {
            HeldEventStop later;
            later.event_idx = event_idx;
            later.fires_after = after;
            later.moved_from_crossing = after;
            out.push_back({held::just_after(t), later});
        }
        before = after;
    }
    return true;
}

} // namespace bngsim
