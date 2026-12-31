// The start of a held run: the side each switch is on, and the events at it. See held_loop.hpp.

#include "held_column_jump.hpp"
#include "held_event_jump.hpp"
#include "held_loop.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace bngsim::held {

void Loop::start() {
    check_clocks(plan.clocks, n);
    host.lift_surfaces(t0, integ.state());
    settle_at_start();
    if (has_events) {
        fire_at_start();
        pass_timers_already_taken();
    }
    // The branches the run starts on are the side after the start (D1 (a));
    // a model with none has nothing to set, and the solver reads its start first.
    if (!plan.branches.empty() &&
        check_flows(t0, integ.sensitivities(), has_start_lim ? &start_lim : nullptr))
        give_first_flows(t0);
    if (has_roots)
        host.check_rest(t0, t0, t_last, integ.state(), false, {});
}

void Loop::settle_at_start() {
    // A slot that reads others takes the value they give it past the start,
    // where one of them may leave a surface (`floor(ceil(t))` at 0).
    bool dep_rhs = false;
    if (host.update_dependents(t0, integ.state(), dep_rhs)) {
        integ.parameters_changed();
        if (dep_rhs && !has_roots)
            integ.restart(t0, integ.state(), integ.sensitivities());
    }
    if (!has_roots)
        return;
    // A run that goes on from one that slid along a surface settles as that one would have here.
    Slides *slides = host.slides();
    const bool slid = slides != nullptr && slides->any();
    RootSettleInfo info;
    SettledRoots got = settle_roots(integ, host, plan, t0, integ.state(), {},
                                    /*second_order=*/true, nc > 0 ? &info : nullptr);
    if (slid && slides->put_on_sides(t0, integ.state()))
        integ.parameters_changed();
    has_start_lim = got.has_limit;
    start_lim = std::move(got.limit);
    if (nc > 0) {
        refuse_columns_off_surfaces(t0, info.surfaces, integ.sensitivities());
        start_surfaces = std::move(info.surfaces);
    }
    if (got.rhs || got.roots || dep_rhs)
        restart_at_start(integ.sensitivities());
    else if (has_start_lim)
        integ.set_restart_limit(t0, integ.state(), start_lim.data());
}

void Loop::pass_timers_already_taken() {
    const std::vector<char> held = host.triggers_held();
    const auto taken = [&](const HeldEventStop &st) {
        return st.on_timer &&
               (held.at(static_cast<std::size_t>(st.event_idx)) != 0) == st.fires_after;
    };
    for (const Stop *next = sched.peek(); next != nullptr; next = sched.peek()) {
        if (next->instant == nullptr || next->pulse || !host.one_instant(t0, next->t))
            return;
        const HeldInstant &in = *next->instant;
        if (!in.flips.empty() || !in.row_flips.empty() ||
            !std::all_of(in.event_stops.begin(), in.event_stops.end(), taken))
            return;
        sched.advance();
    }
}

void Loop::fire_at_start() {
    std::vector<int> firing;
    bool any_fired = false;
    std::vector<double> s_after;
    const auto columns = [&]() { return s_after.empty() ? integ.sensitivities() : s_after.data(); };
    // Each trigger is read as written at the start too, and once more past it.
    if (as_written.read_at_start(
            [&] { return host.init_events_at_start(t0, integ.state(), firing); })) {
        std::vector<double> s_before;
        if (nc > 0)
            s_before.assign(integ.sensitivities(),
                            integ.sensitivities() +
                                static_cast<std::size_t>(n) * static_cast<std::size_t>(nc));
        Changes after;
        std::vector<int> fired;
        std::vector<HeldEventFireInfo> fires;
        any_fired = as_written.fire(
            t0, {}, {}, firing, 0.0, /*on_crossing=*/false,
            [&](int ei) { after_fire(t0, ei, after); }, fired, nc > 0 ? &fires : nullptr);
        if (any_fired && before_last_jump != nullptr) {
            // The events change the columns that jump is of: it is left as the last run made it.
            before_last_jump = nullptr;
            start_jumps.clear();
        }
        if (after.has_lim) {
            start_lim = std::move(after.lim);
            has_start_lim = true;
        }
        if (nc > 0 && any_fired && !fires.empty()) {
            s_after = columns_after_start(fires, s_before);
            refuse_columns_off_surfaces(t0, after.settled, s_after.data());
            start_surfaces = after.settled;
        }
        if (!after.moved_events.empty())
            replan_after(t0, after.moved_events, columns());
    }
    if (!any_fired) {
        host.finish_events_at_start(t0, integ.state(), false);
        host.go_on_from(t0, integ.state());
        return;
    }
    as_written.read_at_start([&] {
        host.finish_events_at_start(t0, integ.state(), true);
        return true;
    });
    host.go_on_from(t0, integ.state());
    restart_at_start(columns());
}

std::vector<double> Loop::columns_after_start(const std::vector<HeldEventFireInfo> &fires,
                                              const std::vector<double> &s_before) {
    const auto un = static_cast<std::size_t>(n);
    const auto unc = static_cast<std::size_t>(nc);
    std::vector<char> species_moves(un, 0);
    for (std::size_t j = 0; j < unc; ++j)
        for (std::size_t i = 0; i < un; ++i)
            if (s_before[j * un + i] != 0.0)
                species_moves[i] = 1;
    crossing::Batch batch;
    batch.n = un;
    batch.np = unc;
    batch.s_before = s_before;
    batch.f_before.assign(un, 0.0);
    batch.f_after.assign(un, 0.0);
    batch.tau.assign(unc, 0.0);
    batch.fires = differentiate(host.columns(), t0, fires, std::move(species_moves),
                                /*any_tau_moves=*/false);
    return crossing::batch_jump(batch);
}

namespace {

// τ in column `j` of a switch whose time events have just set, counted from when they fire: 0 where
// it moves with one of them. `fired` has the τ of each event that fired of its own. NaN where they
// do not move together, and the switch moves with none.
double tau_from_events(double tau, const std::vector<std::vector<double>> &fired, std::size_t j,
                       double rel_tol) {
    if (fired.empty())
        return tau;
    const double first = fired.front()[j];
    const auto moves_as = [&](double other) {
        return [=](const std::vector<double> &event) {
            return same_to_rounding(event[j], other, rel_tol);
        };
    };
    if (std::any_of(fired.begin(), fired.end(), moves_as(tau)))
        return 0.0;
    return std::all_of(fired.begin(), fired.end(), moves_as(first))
               ? tau - first
               : std::numeric_limits<double>::quiet_NaN();
}

} // namespace

void Loop::jump_at_start() {
    if (start_jumps.empty() && start_triggers.empty())
        return;
    const std::vector<double> *lim = has_start_lim ? &start_lim : nullptr;
    const std::vector<double> s(integ.sensitivities(),
                                integ.sensitivities() +
                                    static_cast<std::size_t>(n) * static_cast<std::size_t>(nc));
    const std::vector<double> *before = before_last_jump;
    const std::vector<double> s_after = jump_late(t0, s, {}, lim, start_surfaces, before);
    if (before != nullptr || s_after != s)
        note_jump(t0, before != nullptr || !plan.goes_on, before != nullptr ? *before : s);
    if (s_after == s)
        return;
    const bool given = check_flows(t0, s_after.data(), lim);
    restart_at_start(s_after.data());
    if (given)
        give_first_flows(t0);
}

std::vector<double> Loop::jump_late(double t, const std::vector<double> &s,
                                    const std::vector<std::vector<double>> &fired,
                                    const std::vector<double> *lim,
                                    const std::vector<SettledSurface> &surfaces,
                                    const std::vector<double> *before) {
    const auto from_events = [&](std::vector<double> tau) {
        for (std::size_t j = 0; j < tau.size(); ++j)
            tau[j] = tau_from_events(tau[j], fired, j, host.columns().event_jump_rel_tol());
        return tau;
    };
    const auto moves = [](double tau) { return tau != 0.0; };
    std::vector<int> at_a_tie;
    for (const std::vector<double> &of_crossing : std::exchange(start_triggers, {})) {
        const std::vector<double> tau = from_events(of_crossing);
        for (std::size_t j = 0; j < tau.size(); ++j)
            if (moves(tau[j]))
                add_unique(at_a_tie, static_cast<int>(j));
    }
    if (!at_a_tie.empty())
        host.columns().refuse_columns(t, at_a_tie, {}, {});
    Flips flips;
    for (HeldFlip fl : std::exchange(start_jumps, {})) {
        fl.tau = from_events(std::move(fl.tau));
        if (std::none_of(fl.tau.begin(), fl.tau.end(), moves))
            continue;
        const double before = std::exchange(fl.value, host.branch(fl.slot));
        flips.add(std::move(fl), before);
    }
    if (flips.empty())
        return s;
    const double *x = integ.state();
    const std::vector<double> f_before = flows_with(integ, host, t, x, flips.before, flips.after);
    host.require_finite_before(t, x, f_before.data(), flips.before);
    std::vector<double> f_after(static_cast<std::size_t>(n), 0.0);
    integ.flows(t, x, f_after.data());
    take_limits(t, lim, /*to_start=*/false, f_after);
    host.require_finite(t, x, f_after.data(), nullptr);
    std::vector<double> s_after =
        before != nullptr
            ? jump_again(t, s, *before, flips, f_before, f_after)
            : Jump(integ, host, flips, s, f_before, FlipsAt::kStart).after(t, x, f_after, {}, {});
    refuse_columns_off_surfaces(t, surfaces, s_after.data());
    return s_after;
}

std::vector<double> Loop::jump_again(double t, const std::vector<double> &s,
                                     const std::vector<double> &before, const Flips &flips,
                                     const std::vector<double> &f_before,
                                     const std::vector<double> &f_after) {
    const std::vector<double> anew = Jump(integ, host, flips, before, f_before, FlipsAt::kGoneOver)
                                         .after(t, integ.state(), f_after, {}, {});
    const std::vector<double> x(integ.state(), integ.state() + n);
    std::vector<double> out = s;
    std::vector<int> one_sided;
    std::vector<int> at_a_tie;
    for (int j = 0; j < nc; ++j) {
        bool later = false;
        bool earlier = false;
        for (const HeldFlip &fl : flips.after) {
            later = later || tau_of(fl, j) > 0.0;
            earlier = earlier || tau_of(fl, j) < 0.0;
        }
        const auto from = static_cast<std::ptrdiff_t>(j) * n;
        const std::vector<double> col(anew.begin() + from, anew.begin() + from + n);
        if ((!later && !earlier) || host.columns().is_the_same(j, x, x, s.data() + from, col))
            continue;
        (later && earlier ? at_a_tie : one_sided).push_back(j);
        if (later)
            std::copy(col.begin(), col.end(), out.begin() + from);
    }
    if (!at_a_tie.empty())
        host.columns().refuse_columns(t, at_a_tie, {}, {{}, slots_of(flips)});
    if (!one_sided.empty())
        host.columns().note_one_sided(t, one_sided);
    return out;
}

void Loop::restart_at_start(const double *s) {
    if (has_start_lim)
        integ.set_restart_limit(t0, integ.state(), start_lim.data());
    integ.restart(t0, integ.state(), s);
    if (has_start_lim)
        integ.set_restart_limit(t0, integ.state(), start_lim.data());
}

void Loop::refuse_columns_off_surfaces(double t, const std::vector<SettledSurface> &surfaces,
                                       const double *s) {
    std::vector<int> no_tau;
    columns_off_surfaces(t, surfaces, s, nullptr, nullptr, {}, no_tau);
    if (!no_tau.empty())
        host.columns().refuse_columns(t, {}, no_tau, {});
}

namespace {

// How far a column moves the state off `ss`: g_p + g_x·(s + f·tau) + g_t·tau. The state's own move
// and the instant's cancel where the column keeps it on, so each is a term of the sum.
crossing::Sum off_surface(const SettledSurface &ss, double gp, const double *s,
                          const std::vector<double> *flows, double tau) {
    crossing::Sum off;
    const auto add = [&off](double term) {
        off.value += term;
        off.scale += std::fabs(term);
        off.terms += term != 0.0 ? 1 : 0;
    };
    for (std::size_t k = 0; k < ss.sp.size(); ++k) {
        const auto i = static_cast<std::size_t>(ss.sp[k]);
        add(ss.gx[k] * s[i]);
        if (flows != nullptr)
            add(ss.gx[k] * ((*flows)[i] * tau));
    }
    add(gp);
    if (flows != nullptr)
        add(ss.gt * tau);
    return off;
}

} // namespace

void Loop::columns_off_surfaces(double t, const std::vector<SettledSurface> &surfaces,
                                const double *s, const std::vector<double> *flows,
                                const std::vector<double> *tau, const std::vector<int> &tied,
                                std::vector<int> &no_tau) {
    const auto un = static_cast<std::size_t>(n);
    for (const SettledSurface &ss : surfaces) {
        if (!ss.exact_on || !ss.has_rhs_jump || !ss.flow_jumps_on_surface)
            continue;
        std::vector<double> gp;
        host.columns().eval_root_gp(ss.surface, t, integ.state(), gp);
        gp.resize(static_cast<std::size_t>(nc), 0.0);
        for (int j = 0; j < nc; ++j) {
            if (contains(no_tau, j) || contains(tied, j))
                continue;
            const auto uj = static_cast<std::size_t>(j);
            const crossing::Sum off =
                off_surface(ss, gp[uj], s + uj * un, flows, tau != nullptr ? (*tau)[uj] : 0.0);
            if (off.terms > 0 && !crossing::zero_to_within_rounding(off))
                no_tau.push_back(j);
        }
        if (ss.parked) {
            std::vector<int> on_a_border;
            host.columns().eval_gdot_column_moves(ss.surface, t, integ.state(), s, on_a_border);
            for (const int j : on_a_border)
                add_unique(no_tau, j);
        }
    }
}

} // namespace bngsim::held
