// What a plain held run does at an instant where something changes (contract G7), and the steps
// it shares with a run that carries columns (held_columns_batch.hpp). See held_loop.hpp.

#include "held_column_jump.hpp"
#include "held_loop.hpp"
#include "held_schedule.hpp"
#include "held_settle.hpp"
#include "held_surfaces.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bngsim::held {

namespace {

// Whether residuals `a` and `b` of a surface stand alike to it: both on it, or on one side.
bool alike(const HeldRoot &root, double a, double b) {
    double boundary = 0.0;
    return on_exact_surface(root, a, boundary) == on_exact_surface(root, b, boundary) &&
           std::all_of(root.slots.begin(), root.slots.end(), [&](const HeldRootSlot &sl) {
               return same_value(slot_value_at(sl, a, 1.0), slot_value_at(sl, b, 1.0));
           });
}

} // namespace

void Loop::apply_plain(double t, const Stop *stop, const std::vector<RootHit> &hits,
                       double root_tol) {
    static const std::vector<HeldEventStop> none;
    const HeldInstant *in = stop != nullptr ? stop->instant.get() : nullptr;
    const bool flips = in != nullptr && !in->flips.empty();
    if (stop != nullptr && stop->clocks != nullptr)
        land_clocks(*stop->clocks, t);
    Changes now;
    std::vector<double> u_arrived;
    if (flips)
        flip_plain(*stop, u_arrived, now);
    // The flows on the rest of the step the run is inside of, as they are before the crossing.
    std::vector<double> ahead;
    bool may_go_on = false;
    if (has_roots) {
        std::vector<RootHit> crossed;
        std::copy_if(hits.begin(), hits.end(), std::back_inserter(crossed),
                     [](const RootHit &h) { return h.surface >= 0; });
        if (!crossed.empty()) {
            host.check_departing_refusals(t, integ.state(), crossed);
            if (stop == nullptr)
                host.check_rest(t, t_prev_row, t_last, integ.state(), true, crossed);
            may_go_on = stop == nullptr && t < t_last && integ.flows_ahead(ahead);
        }
        // Not only the slots the right-hand side reads: a flip of one the outputs read moves the
        // switches that read it (`X > thr` beside `thr := piecewise(0.5, time >= 2, 5)`).
        if (!crossed.empty() || flips || (stop != nullptr && !has_events))
            settle(t, crossed, u_arrived.empty() ? nullptr : &u_arrived, now);
    }
    bool fired = false;
    if (has_events) {
        std::vector<RootHit> triggers;
        std::copy_if(hits.begin(), hits.end(), std::back_inserter(triggers),
                     [](const RootHit &h) { return h.event_idx >= 0; });
        std::vector<int> events;
        fired = as_written.fire(
            t, in != nullptr ? in->event_stops : none, triggers, {}, root_tol,
            /*on_crossing=*/true, [&](int ei) { after_fire(t, ei, now); }, events, nullptr);
        if (replan_after(t, now.moved_events, nullptr)) {
            now.rhs = true;
            may_go_on = false;
        }
        host.go_on_from(t, integ.state());
    }
    // Where no branch changed the right-hand side did not, and the integrator goes on past `t`
    // without a restart: a graze, or a root an ulp of the interpolant off.
    const bool changed = t < t_last && (now.rhs || now.cells || fired);
    // Whether the integrator is to be given `f`.
    const bool given = changed && check_flows(t, nullptr, now.has_lim ? &now.lim : nullptr);
    if (!changed && !(stop != nullptr && stop->pulse))
        return;
    if (may_go_on && !fired && !given && !now.has_lim && integ.goes_on_over(ahead))
        return;
    integ.restart(t, integ.state(), nullptr);
    if (given)
        give_first_flows(t);
    else if (now.has_lim)
        integ.set_restart_limit(t, integ.state(), now.lim.data());
}

void Loop::flip_plain(const Stop &stop, std::vector<double> &u_arrived, Changes &out) {
    const HeldInstant &in = *stop.instant;
    const double *x = integ.state();
    if (has_roots)
        host.eval_roots(in.t, x, u_arrived);
    host.check_departing_instant_refusals(in.t, x, in, stop.clocks.get());
    host.flip(in.flips);
    bool dep_rhs = false;
    host.update_dependents(in.t, x, dep_rhs);
    integ.parameters_changed();
    out.rhs = dep_rhs || std::any_of(in.flips.begin(), in.flips.end(),
                                     [](const HeldFlip &fl) { return fl.in_rhs; });
}

void Loop::settle(double t, const std::vector<RootHit> &hits, const std::vector<double> *u_arrived,
                  Changes &out) {
    Slides *slides = host.slides();
    RootSettleInfo info;
    SettledRoots got = settle_roots(integ, host, plan, t, integ.state(), hits,
                                    /*second_order=*/true, nc > 0 ? &info : nullptr, u_arrived);
    for (const int j : got.emptied)
        integ.state()[j] = 0.0;
    out.rhs = out.rhs || got.rhs;
    out.cells = out.cells || got.roots;
    for (SettledSurface &ss : info.surfaces)
        out.settled.push_back(std::move(ss));
    for (std::size_t k = 0; k < info.changed_flips.size(); ++k)
        out.flips.add(std::move(info.changed_flips[k]), info.changed_old[k]);
    if (got.has_limit) {
        out.lim = std::move(got.limit);
        out.has_lim = true;
    }
    if (slides == nullptr)
        return;
    for (const RootHit &hit : hits)
        slides->comes_to(t, integ.state(), hit.surface);
    if (slides->put_on_sides(t, integ.state()))
        integ.parameters_changed();
}

bool Loop::land_clocks(const HeldClocks &clocks, double t) {
    double *x = integ.state();
    bool moved = false;
    std::vector<double> there;
    std::vector<double> landed;
    for (std::size_t k = 0; k < clocks.species.size(); ++k) {
        const auto i = static_cast<std::size_t>(clocks.species[k]);
        const double v = clocks.at(k, t);
        if (v == x[i] || !std::isfinite(v) || !host.one_instant(x[i], v))
            continue;
        host.eval_roots(t, x, there);
        const double integrated = std::exchange(x[i], v);
        host.eval_roots(t, x, landed);
        bool over_one = false;
        for (std::size_t r = 0; r < there.size(); ++r)
            over_one = over_one || !alike(plan.roots[r], there[r], landed[r]);
        if (!over_one)
            moved = true;
        else
            x[i] = integrated;
    }
    return moved;
}

void Loop::after_fire(double t, int fired, Changes &out) {
    if (host.event_moves_schedule(fired)) {
        out.moved_events.push_back(fired);
        if (!plan.event_meta.at(static_cast<std::size_t>(fired)).moved_slots.empty())
            read_moved_switches(t, fired, out);
    }
    if (has_roots) {
        host.note_event_on_surface(t, integ.state(), fired);
        settle(t, {}, nullptr, out);
    }
}

void Loop::read_moved_switches(double t, int fired, Changes &out) {
    const HeldRescheduleResult rr =
        host.reschedule(t, plan_end(t), integ.state(), nullptr, {fired}, /*with_future=*/false, {});
    if (nc > 0)
        for (const HeldFlip &fl : rr.immediate_flips)
            out.flips.add(fl, host.branch(fl.slot));
    if (flip_replanned(t, rr))
        out.rhs = true;
}

bool Loop::flip_replanned(double t, const HeldRescheduleResult &rr) {
    if (rr.immediate_flips.empty())
        return false;
    host.flip(rr.immediate_flips);
    as_written.replanned(t, rr);
    bool dep_rhs = false;
    host.update_dependents(t, integ.state(), dep_rhs);
    integ.parameters_changed();
    return true;
}

bool Loop::replan_after(double t, const std::vector<int> &moved_events, const double *s) {
    if (moved_events.empty())
        return false;
    std::optional<StopSchedule> placed; // to check, where the plan asks for it
    if (may_place_timers && plan.check_timers) {
        placed.emplace(sched);
        if (!place_timers(t, moved_events, *placed))
            placed.reset();
    } else if (may_place_timers && place_timers(t, moved_events, sched)) {
        placed_since.insert(moved_events.begin(), moved_events.end());
        return false;
    }
    HeldRescheduleResult rr =
        host.reschedule(t, plan_end(t), integ.state(), s, moved_events, /*with_future=*/true,
                        {placed_since.begin(), placed_since.end()});
    placed_since.clear();
    may_place_timers = rr.may_place_timers;
    // The switches these events moved cross here as the new plan has them, if at all.
    const auto moved_here = [&](const HeldFlip &fl) {
        return std::any_of(moved_events.begin(), moved_events.end(), [&](int ei) {
            return contains(plan.event_meta.at(static_cast<std::size_t>(ei)).moved_slots, fl.slot);
        });
    };
    start_jumps.erase(std::remove_if(start_jumps.begin(), start_jumps.end(), moved_here),
                      start_jumps.end());
    start_jumps.insert(start_jumps.end(), rr.start_jumps.begin(), rr.start_jumps.end());
    start_triggers = std::move(rr.start_triggers);
    const bool moved = flip_replanned(t, rr);
    check_clocks(rr.clocks, n);
    sched.replace_after(t, std::move(rr), moved_events, plan, host);
    if (placed.has_value() && !sched.same_rest(*placed))
        throw std::runtime_error("held replan at t = " + std::to_string(t) +
                                 ": the stops the run places itself differ from the replan's");
    return moved;
}

bool Loop::place_timers(double t, const std::vector<int> &moved_events, StopSchedule &to) {
    std::vector<int> triggers;
    for (const int ei : moved_events) {
        const HeldEventMeta &meta = plan.event_meta.at(static_cast<std::size_t>(ei));
        if (!meta.moved_slots.empty())
            return false;
        triggers.insert(triggers.end(), meta.moved_triggers.begin(), meta.moved_triggers.end());
    }
    std::sort(triggers.begin(), triggers.end());
    triggers.erase(std::unique(triggers.begin(), triggers.end()), triggers.end());
    std::vector<TimerStop> stops;
    return host.timer_stops(t, plan_end(t), integ.state(), triggers, stops) &&
           to.place_timers(t, moved_events, triggers, stops, plan);
}

std::vector<FirstStep> Loop::take_limits(double t, const std::vector<double> *lim, bool to_start,
                                         std::vector<double> &flows, const double *s,
                                         std::vector<double> *of_s) {
    for (std::size_t i = 0; lim != nullptr && i < flows.size(); ++i)
        if (std::isfinite(flows[i]))
            flows[i] = (*lim)[i];
    if (all_finite(flows))
        return {};
    return read_first_flows(integ, t, t_last - t, integ.state(), s, to_start, flows, of_s);
}

bool Loop::check_flows(double t, const double *s, const std::vector<double> *lim, bool bend) {
    const double *x = integ.state();
    const auto read_at = [&](double at) {
        return integ.flows(at, x, f.data(), nc > 0 ? s : nullptr, nc > 0 ? fs.data() : nullptr) &&
               nc > 0;
    };
    bool cols = read_at(t);
    // An event of `time > on` fires a double past the instant a release begins at. The release is
    // finite there, and far too steep to go on from.
    if (t != began_at && all_finite(f)) {
        cols = read_at(began_at);
        if (all_finite(f))
            cols = read_at(t);
        else
            t = began_at;
    }
    first_steps.clear();
    if (!all_finite(f)) {
        first_steps =
            take_limits(t, lim, /*to_start=*/true, f, cols ? s : nullptr, cols ? &fs : nullptr);
        host.require_finite(t, x, f.data(), cols ? fs.data() : nullptr);
        return true;
    }
    take_limits(t, lim, /*to_start=*/true, f);
    // Either is the edge of a power: a branch the plan marks not finite past its surface,
    // or columns that are not finite here.
    const bool opened = !cols || (plan.refusals.empty() && all_finite(fs)) ||
                        columns_opening(integ, host, t, x, f, s, fs, bend);
    if (cols && opened && !all_finite(fs))
        columns_inside(integ, host, t, x, f, s, fs);
    host.require_finite(t, x, f.data(), cols ? fs.data() : nullptr);
    return lim != nullptr;
}

void Loop::give_first_flows(double t) {
    integ.set_restart_limit(t, integ.state(), f.data());
    integ.set_first_steps(std::move(first_steps));
}

} // namespace bngsim::held
