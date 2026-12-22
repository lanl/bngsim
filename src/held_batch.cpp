// What a plain held run does at an instant where something changes (contract G7), and the steps
// it shares with a run that carries columns (held_columns_batch.hpp). See held_loop.hpp.

#include "held_column_jump.hpp"
#include "held_loop.hpp"
#include "held_schedule.hpp"
#include "held_settle.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <utility>
#include <vector>

namespace bngsim::held {

void Loop::apply_plain(double t, const Stop *stop, const std::vector<RootHit> &hits,
                       double root_tol) {
    static const std::vector<HeldEventStop> none;
    const HeldInstant *in = stop != nullptr ? stop->instant : nullptr;
    const bool flips = in != nullptr && !in->flips.empty();
    Changes now;
    std::vector<double> u_arrived;
    // Whether `f` holds the flows as they are now.
    bool f_read = flips && flip_plain(*in, u_arrived, now);
    if (has_roots) {
        std::vector<RootHit> crossed;
        std::copy_if(hits.begin(), hits.end(), std::back_inserter(crossed),
                     [](const RootHit &h) { return h.surface >= 0; });
        if (!crossed.empty()) {
            host.check_departing_refusals(t, integ.state(), crossed);
            if (stop == nullptr)
                host.check_rest(t, t_prev_row, t_last, integ.state(), true);
        }
        // Not only the slots the right-hand side reads: a flip of one the outputs read moves the
        // switches that read it (`X > thr` beside `thr := piecewise(0.5, time >= 2, 5)`).
        if (!crossed.empty() || flips || (stop != nullptr && !has_events))
            settle(t, crossed, u_arrived.empty() ? nullptr : &u_arrived, now);
        f_read = f_read && !now.cells && !now.has_lim;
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
        if (replan_after(t, now.moved_events, nullptr))
            now.rhs = true;
        host.sync_event_roots();
    }
    // Where no branch changed the right-hand side did not, and the integrator goes on past `t`
    // without a restart: a graze, or a root an ulp of the interpolant off.
    const bool changed = t < t_last && (now.rhs || now.cells || fired);
    if (changed && f_read && !fired)
        host.require_finite(t, integ.state(), f.data(), nullptr);
    else if (changed)
        check_flows(t, nullptr, now.has_lim ? &now.lim : nullptr);
    if (!changed && !(stop != nullptr && stop->pulse))
        return;
    integ.restart(t, integ.state(), nullptr);
    if (now.has_lim)
        integ.set_restart_limit(t, integ.state(), now.lim.data());
}

bool Loop::flip_plain(const HeldInstant &in, std::vector<double> &u_arrived, Changes &out) {
    const double *x = integ.state();
    if (has_roots)
        host.eval_roots(in.t, x, u_arrived);
    host.check_departing_instant_refusals(in.t, x, in);
    host.flip(in.flips);
    bool dep_rhs = false;
    host.update_dependents(in.t, x, dep_rhs);
    integ.parameters_changed();
    out.rhs = dep_rhs || std::any_of(in.flips.begin(), in.flips.end(),
                                     [](const HeldFlip &fl) { return fl.in_rhs; });
    if (!out.rhs || in.clocks.empty())
        return false;
    integ.flows(in.t, x, f.data());
    land_clocks(in, in.t, f);
    return true;
}

void Loop::settle(double t, const std::vector<RootHit> &hits, const std::vector<double> *u_arrived,
                  Changes &out) {
    bool rhs = false;
    bool cells = false;
    std::vector<double> lim;
    bool has_lim = false;
    RootSettleInfo info;
    settle_roots(integ, host, plan, t, integ.state(), hits, rhs, cells, lim, has_lim,
                 /*allow_second_order_cascade=*/true, nc > 0 ? &info : nullptr, u_arrived);
    out.rhs = out.rhs || rhs;
    out.cells = out.cells || cells;
    for (SettledSurface &ss : info.surfaces)
        out.settled.push_back(std::move(ss));
    for (std::size_t k = 0; k < info.changed_flips.size(); ++k)
        out.flips.add(std::move(info.changed_flips[k]), info.changed_old[k]);
    if (has_lim) {
        out.lim = std::move(lim);
        out.has_lim = true;
    }
}

void Loop::land_clocks(const HeldInstant &in, double t, std::vector<double> &flows) {
    if (all_finite(flows))
        return;
    double *x = integ.state();
    bool moved = false;
    for (std::size_t k = 0; k < in.clocks.size(); ++k) {
        const auto i = static_cast<std::size_t>(in.clocks[k]);
        const double v = in.clock_values[k];
        if (x[i] == v || !std::isfinite(v) || !host.one_instant(x[i], v))
            continue;
        x[i] = v;
        moved = true;
    }
    if (moved)
        integ.flows(t, x, flows.data());
}

void Loop::after_fire(double t, int fired, Changes &out) {
    if (host.event_moves_schedule(fired)) {
        out.moved_events.push_back(fired);
        const HeldRescheduleResult rr =
            host.reschedule(t, t_last, integ.state(), nullptr, {fired}, /*with_future=*/false);
        if (nc > 0)
            for (const HeldFlip &fl : rr.immediate_flips)
                out.flips.add(fl, host.branch(fl.slot));
        if (flip_replanned(t, rr))
            out.rhs = true;
    }
    if (has_roots) {
        host.note_event_on_surface(t, integ.state(), fired);
        settle(t, {}, nullptr, out);
    }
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
    HeldRescheduleResult rr =
        host.reschedule(t, t_last, integ.state(), s, moved_events, /*with_future=*/true);
    const bool moved = flip_replanned(t, rr);
    for (const HeldInstant &in : rr.instants)
        check_clocks(in, n);
    sched.replace_after(t, std::move(rr), moved_events, plan, host);
    return moved;
}

void Loop::check_flows(double t, const double *s, const std::vector<double> *lim) {
    if (lim != nullptr) {
        host.require_finite(t, integ.state(), lim->data(), nullptr);
        return;
    }
    const bool cols = integ.flows(t, integ.state(), f.data(), nc > 0 ? s : nullptr,
                                  nc > 0 ? fs.data() : nullptr) &&
                      nc > 0;
    if (cols && !all_finite(fs))
        columns_inside(integ, host, t, integ.state(), f, s, fs);
    host.require_finite(t, integ.state(), f.data(), cols ? fs.data() : nullptr);
}

} // namespace bngsim::held
