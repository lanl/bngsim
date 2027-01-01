// One instant of a run with sensitivity columns: its switches. See held_columns_batch.hpp; what
// its events add is in held_event_columns.cpp.

#include "held_columns_batch.hpp"
#include "held_roots.hpp"
#include "held_surfaces.hpp"

#include "bngsim/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <utility>
#include <vector>

namespace bngsim::held {

ColumnsBatch::ColumnsBatch(Loop &loop, double t, const Stop *stop, const std::vector<RootHit> &hits,
                           double root_tol, const Stop *next)
    : loop(loop), integ(loop.integ), host(loop.host), cols(loop.host.columns()), plan(loop.plan),
      n(loop.n), nc(loop.nc), stop(stop), instant(stop != nullptr ? stop->instant.get() : nullptr),
      scheduled(instant != nullptr && !instant->flips.empty()), root_tol(root_tol), next(next),
      steps_on(t < loop.t_last), restart(stop != nullptr && stop->pulse) {
    at.t = t;
    at.t_span = loop.t_span;
    for (const RootHit &h : hits) {
        if (h.surface >= 0)
            switch_hits.push_back(h);
        if (h.event_idx >= 0)
            event_hits.push_back(h);
    }
}

void ColumnsBatch::apply() {
    arrive();
    if (loop.has_events) {
        find_event_crossing_speeds();
        find_crossings_ahead();
    } else if (loop.has_roots && !scheduled && !crossed) {
        // The state came near a surface and turned back, and the run goes on as it was, but for a
        // restart at a smooth pulse's stop (G4): only the columns that would have it touch have no
        // derivative.
        if (!no_tau.empty())
            cols.refuse_columns(at.t, {}, no_tau, who_crosses());
        s_after = at.s;
        finish(false);
        return;
    }
    if (!scheduled && crossed)
        host.check_rest(at.t, loop.t_prev_row, loop.t_last, integ.state(), true, switch_hits);
    flip_scheduled();
    settle();
    check_coupled_crossings();
    check_moved_surfaces(
        integ, host, plan, at, settled, crossings,
        [this](int j, bool &ambiguous) { return driving_tau(j, ambiguous); }, at_a_tie);
    list_flips();
    if (loop.has_events) {
        apply_with_events();
        return;
    }
    check_order_here();
    check_order_nearby();
    jump_over_flips();
    finish(sched_rhs || root_rhs || cells);
    remember();
}

void ColumnsBatch::arrive() {
    const auto un = static_cast<std::size_t>(n);
    const double *x = integ.state();
    at.x.assign(x, x + n);
    at.s.assign(integ.sensitivities(), integ.sensitivities() + un * static_cast<std::size_t>(nc));
    read_flows_before();
    if (scheduled && stop->clocks != nullptr && loop.land_clocks(*stop->clocks, at.t))
        read_where_the_clocks_landed();
    if (scheduled) {
        host.check_departing_instant_refusals(at.t, x, *instant, stop->clocks.get());
        if (loop.has_roots)
            host.eval_roots(at.t, x, u_arrived);
    }
    if (!switch_hits.empty()) {
        host.check_departing_refusals(at.t, x, switch_hits);
        find_crossing_speeds();
    }
}

void ColumnsBatch::read_flows_before() {
    const auto un = static_cast<std::size_t>(n);
    at.f.assign(un, 0.0);
    if (loop.has_roots || loop.has_events) {
        at.f_scale.assign(un, 0.0);
        at.f_terms.assign(un, 0);
        integ.flows_with_scale(at.t, at.x.data(), at.f.data(), at.f_scale.data(),
                               at.f_terms.data());
    } else if (scheduled && moves_columns(integ, at.t, instant->flips)) {
        integ.flows(at.t, at.x.data(), at.f.data());
    }
}

void ColumnsBatch::read_where_the_clocks_landed() {
    const Arrival integrated = at;
    at.x.assign(integ.state(), integ.state() + n);
    read_flows_before();
    if (all_finite(at.f)) {
        integ.sensitivities_at(at.x.data(), at.s);
    } else {
        at.f = integrated.f;
        at.f_scale = integrated.f_scale;
        at.f_terms = integrated.f_terms;
    }
}

void ColumnsBatch::find_crossing_speeds() {
    for (const RootHit &h : switch_hits) {
        if (h.surface >= host.n_roots() || crossings.count(h.surface) > 0)
            continue;
        if (h.leaps)
            refuse_a_leap(h.surface);
        RootTauInfo speed = compute_root_tau(integ, host, plan, h.surface, h.grazing_near_miss, at);
        if (!h.grazing_near_miss) {
            crossed = true;
            if (speed.reads_state)
                sigma_t = std::max(sigma_t, speed.sigma_t);
        }
        // A column that moves a graze of a jump is refused though the state turns back off the
        // surface without flipping (`graze_exact`). Of one it crosses, list_flips() decides.
        if (speed.has_rhs_jump && h.grazing_near_miss && !flows_meet_on(h.surface))
            add_no_tau(speed);
        crossings.emplace(h.surface, std::move(speed));
    }
}

// How a parameter moves the instant is read off the residual's gradient, which at a pole or a jump
// of the residual is not that of the surface.
void ColumnsBatch::refuse_a_leap(int surface) const {
    const HeldRoot &root = plan.roots[static_cast<std::size_t>(surface)];
    if (std::none_of(root.slots.begin(), root.slots.end(),
                     [](const HeldRootSlot &sl) { return sl.in_rhs; }))
        return;
    std::ostringstream msg;
    msg << "Forward sensitivity: at t = " << std::setprecision(17) << at.t
        << " a rate-law condition changes sign at a pole or a jump of what it compares (residual '"
        << root.residual_expr
        << "'), not at a zero. bngsim has no derivative of the instant there. Drop sensitivities "
           "for this run, or write the condition without the pole, as `Y > 7` for `1/(Y - 7) > 0`.";
    throw SensitivityUnsupported(msg.str());
}

void ColumnsBatch::flip_scheduled() {
    if (!scheduled)
        return;
    for (const HeldFlip &fl : instant->flips) {
        sched.add(fl, host.branch(fl.slot));
        sched_rhs = sched_rhs || fl.in_rhs;
    }
    host.flip(instant->flips);
    bool dep_rhs = false;
    if (host.update_dependents(at.t, integ.state(), dep_rhs))
        sched_rhs = sched_rhs || dep_rhs;
    integ.parameters_changed();
}

void ColumnsBatch::settle() {
    if (!loop.has_roots || (!scheduled && switch_hits.empty()))
        return;
    SettledRoots got =
        settle_roots(integ, host, plan, at.t, integ.state(), switch_hits, /*second_order=*/true,
                     &settled, u_arrived.empty() ? nullptr : &u_arrived);
    for (const int j : got.emptied)
        integ.state()[j] = 0.0;
    emptied = std::move(got.emptied);
    root_rhs = got.rhs;
    cells = got.roots;
    has_lim = got.has_limit;
    lim = std::move(got.limit);
}

void ColumnsBatch::check_coupled_crossings() {
    for (const SettledSurface &ss : settled.surfaces) {
        const auto a = crossings.find(ss.surface);
        if (!ss.was_coupled || a == crossings.end())
            continue;
        for (const int peer : ss.scc_surfaces) {
            const auto b = crossings.find(peer);
            if (peer <= ss.surface || b == crossings.end() ||
                (!a->second.has_rhs_jump && !b->second.has_rhs_jump))
                continue;
            for (int j = 0; j < nc; ++j) {
                const double ta = a->second.tau[static_cast<std::size_t>(j)];
                const double tb = b->second.tau[static_cast<std::size_t>(j)];
                if (!std::isfinite(ta) || !std::isfinite(tb))
                    add_unique(no_tau, j);
                else if (!taus_agree(ta, tb))
                    add_unique(at_a_tie, j);
            }
        }
    }
}

double ColumnsBatch::driving_tau(int j, bool &ambiguous) const {
    ambiguous = false;
    bool have = false;
    double tau = 0.0;
    const auto note = [&](double rate) {
        if (!have)
            tau = rate;
        else if (!taus_agree(tau, rate))
            ambiguous = true;
        have = true;
    };
    for (const HeldFlip &fl : sched.after)
        if (fl.in_rhs)
            note(rate_of(fl, j));
    for (const auto &[surface, speed] : crossings)
        if (!speed.grazing_near_miss)
            note(speed.tau[static_cast<std::size_t>(j)]);
    return tau;
}

bool ColumnsBatch::is_jump(int surface, int slot) const {
    const auto in = [&](const HeldRoot &r) {
        return std::find_if(r.slots.begin(), r.slots.end(),
                            [&](const HeldRootSlot &sl) { return sl.slot == slot; });
    };
    if (surface >= 0) {
        const HeldRoot &r = plan.roots[static_cast<std::size_t>(surface)];
        const auto sl = in(r);
        return sl == r.slots.end() || sl->is_jump;
    }
    for (const HeldRoot &r : plan.roots)
        if (const auto sl = in(r); sl != r.slots.end())
            return sl->is_jump;
    return true;
}

// Whether the switch on `surface` flipped because another did, not because the state crossed it:
// one read off its surface (`mod_state`'s inner comparison), or parked on it
// (`parked_on_surface`).
bool ColumnsBatch::follows_another(int surface) const {
    if (surface < 0 || crossings.count(surface) == 0)
        return true;
    const auto last = std::find_if(settled.surfaces.rbegin(), settled.surfaces.rend(),
                                   [&](const SettledSurface &ss) { return ss.surface == surface; });
    return last != settled.surfaces.rend() && last->from_parked_cascade;
}

std::vector<double> ColumnsBatch::tau_of_root_flip(const HeldFlip &fl, int surface, bool is_jump) {
    if (!follows_another(surface))
        return crossings.at(surface).tau;
    std::vector<double> tau(static_cast<std::size_t>(nc), 0.0);
    for (int j = 0; j < nc; ++j) {
        bool ambiguous = false;
        tau[static_cast<std::size_t>(j)] = driving_tau(j, ambiguous);
        if (ambiguous && fl.in_rhs && is_jump)
            add_unique(at_a_tie, j);
    }
    return tau;
}

bool ColumnsBatch::flows_meet_on(int surface) {
    const HeldRoot &root_here = plan.roots[static_cast<std::size_t>(surface)];
    if (root_here.surface_kind != HeldSurfaceKind::Zero)
        return false;
    // Its slots below the surface, above it, and as they are.
    std::vector<HeldFlip> below;
    std::vector<HeldFlip> above;
    std::vector<HeldFlip> now;
    for (std::size_t k = 0; k < root_here.slots.size(); ++k) {
        const HeldRootSlot &sl = root_here.slots[k];
        const double tiny = std::numeric_limits<double>::denorm_min();
        const double scale =
            host.eval_roundn_scale(surface, static_cast<int>(k), at.t, at.x.data());
        below.push_back({sl.slot, slot_value_at(sl, -tiny, scale), sl.in_rhs, {}, {}});
        above.push_back({sl.slot, slot_value_at(sl, tiny, scale), sl.in_rhs, {}, {}});
        now.push_back({sl.slot, host.branch(sl.slot), sl.in_rhs, {}, {}});
    }
    const std::vector<double> stands(integ.state(), integ.state() + n);
    std::vector<int> sp;
    std::vector<double> gx;
    double gt = 0.0;
    const auto un = static_cast<std::size_t>(n);
    struct Flow {
        std::vector<double> f;
        std::vector<double> scale;
        std::vector<std::size_t> terms;
    };
    const auto flow_on = [&](const std::vector<HeldFlip> &flips, const std::vector<double> &x) {
        set_slots(flips, x);
        Flow out{std::vector<double>(un), std::vector<double>(un), std::vector<std::size_t>(un)};
        integ.flows_with_scale(at.t, x.data(), out.f.data(), out.scale.data(), out.terms.data());
        return out;
    };
    // How far the flows below are from those above, at `x`.
    const auto apart_at = [&](const std::vector<double> &x) {
        const Flow a = flow_on(below, x);
        const Flow b = flow_on(above, x);
        set_slots(now, stands);
        std::vector<crossing::Sum> out(un);
        for (std::size_t i = 0; i < un; ++i)
            out[i] = {a.f[i] - b.f[i], a.scale[i] + b.scale[i], a.terms[i] + b.terms[i]};
        return out;
    };
    // At the point of the surface next to `x`. Where no double lands on it, the flows of a bend are
    // apart by what is left to go, `off`, at the rate they come apart in a step off it.
    const auto meet_by = [&](std::vector<double> x) {
        host.eval_root_grad(surface, at.t, x.data(), sp, gx, gt);
        const double off = move_onto_surface(host, surface, at.t, sp, gx, x);
        if (!(std::fabs(off) <= cols.root_tol_g(surface, x.data(), sp, gx)))
            return false;
        const std::vector<crossing::Sum> apart = apart_at(x);
        std::vector<double> left(un, 0.0);
        if (off != 0.0) {
            for (std::size_t k = 0; k < sp.size(); ++k)
                x[static_cast<std::size_t>(sp[k])] *= 1.0 + std::copysign(0x1p-20, gx[k]);
            const double way = host.eval_root(surface, at.t, x.data()) - off;
            const std::vector<crossing::Sum> further = apart_at(x);
            for (std::size_t i = 0; way != 0.0 && i < un; ++i)
                left[i] = 2.0 * std::fabs((further[i].value - apart[i].value) / way * off);
        }
        for (std::size_t i = 0; i < un; ++i) // NaN is not
            if (!(std::fabs(apart[i].value) <= crossing::rounding_bound(apart[i]) + left[i]))
                return false;
        return true;
    };
    // They may be the same at the one point because a species they jump by happens to be 0 there,
    // so another is read, with every species moved by a part of its own: by less for those the
    // surface reads, for the way back onto it.
    if (!meet_by(stands))
        return false;
    std::vector<double> elsewhere = stands;
    double largest = 0.0;
    for (const double v : stands)
        largest = std::max(largest, std::fabs(v));
    for (std::size_t i = 0; i < un; ++i) {
        const int size = contains(sp, static_cast<int>(i)) ? -21 : -11;
        const double part = std::ldexp(part_of_its_own(i), size);
        elsewhere[i] += part * (stands[i] != 0.0 ? stands[i] : largest > 0.0 ? largest : 1.0);
    }
    if (!meet_by(elsewhere))
        return false;
    // A state that passes, however slowly, is on the surface for no time, and one that settles
    // beside it goes on with the branch of its own side.
    host.eval_root_grad(surface, at.t, stands.data(), sp, gx, gt);
    const bool rests = gt == 0.0 &&
                       std::fabs(host.eval_root(surface, at.t, stands.data())) <=
                           held_rounding_g(stands.data(), sp, gx, 0.0) &&
                       std::all_of(sp.begin(), sp.end(), [&](int i) {
                           const auto k = static_cast<std::size_t>(i);
                           return std::fabs(at.f[k]) <=
                                  crossing::rounding_bound({at.f[k], at.f_scale[k], at.f_terms[k]});
                       });
    return !rests || columns_meet(stands, below, above, now);
}

bool ColumnsBatch::columns_meet(const std::vector<double> &x, const std::vector<HeldFlip> &below,
                                const std::vector<HeldFlip> &above,
                                const std::vector<HeldFlip> &now) {
    const auto un = static_cast<std::size_t>(n);
    const auto rates_on = [&](const std::vector<HeldFlip> &flips) {
        set_slots(flips, x);
        std::vector<double> f(un);
        std::vector<double> fs(at.s.size());
        if (!integ.flows(at.t, x.data(), f.data(), at.s.data(), fs.data()))
            fs.clear();
        return fs;
    };
    const std::vector<double> a = rates_on(below);
    const std::vector<double> b = rates_on(above);
    const std::vector<double> c = rates_on(now); // and leaves them set
    if (a.empty() || b.empty() || c.empty())
        return false;
    // Their rounding is that of a column turned over as fast as the state is.
    double turnover = 0.0;
    double largest = 0.0;
    for (std::size_t i = 0; i < un; ++i) {
        turnover = std::max(turnover, at.f_scale[i]);
        largest = std::max(largest, std::fabs(x[i]));
    }
    for (std::size_t j = 0; j < static_cast<std::size_t>(nc); ++j) {
        double column = 0.0;
        for (std::size_t i = 0; i < un; ++i)
            column = std::max(column, std::fabs(at.s[j * un + i]));
        const double noise = largest > 0.0 ? 1e-9 * turnover * column / largest : 0.0;
        for (std::size_t k = j * un; k < (j + 1) * un; ++k) {
            const auto [low, high] = std::minmax({a[k], b[k], c[k]});
            if (!(high - low <= noise + 1e-6 * std::max(std::fabs(low), std::fabs(high))))
                return false;
        }
    }
    return true;
}

void ColumnsBatch::add_no_tau(const RootTauInfo &speed) {
    for (int j = 0; j < nc; ++j)
        if (!std::isfinite(speed.tau[static_cast<std::size_t>(j)]))
            add_unique(no_tau, j);
}

void ColumnsBatch::list_flips() {
    std::set<int> meet; // the surfaces with no τ in some column, that turn out to need none
    for (const auto &[surface, speed] : crossings) {
        if (speed.grazing_near_miss)
            continue;
        root.surfaces.push_back(surface);
        if (!speed.has_rhs_jump || !speed.grazing)
            continue;
        if (flows_meet_on(surface))
            meet.insert(surface);
        else
            add_no_tau(speed);
    }
    for (std::size_t k = 0; k < settled.changed_flips.size(); ++k) {
        HeldFlip fl = settled.changed_flips[k];
        const int surface = settled.changed_surface[k];
        if (fl.in_rhs) {
            const bool jumps = meet.count(surface) == 0 && is_jump(surface, fl.slot);
            fl.moves = tau_of_root_flip(fl, surface, jumps);
            if (jumps) // a bend leaves the columns as they are (G5)
                fl.tau = fl.moves;
        } else if (loop.has_events) {
            fl.tau = tau_of_root_flip(fl, surface, false); // for the events that read it
        }
        root.add(std::move(fl), settled.changed_old[k]);
    }
    all = sched;
    all.surfaces = root.surfaces;
    all.before.insert(all.before.end(), root.before.begin(), root.before.end());
    all.after.insert(all.after.end(), root.after.begin(), root.after.end());
    // A jump or bend that moves with a parameter may need the columns in its moving frame (issues
    // #1003, #958).
    for (const HeldFlip &fl : root.after)
        if (fl.in_rhs)
            cols.check_root_comoving(at.t, fl.moves);
}

Crossers ColumnsBatch::who_crosses() const {
    Crossers out;
    for (const HeldEventFireInfo &fire : records)
        add_unique(out.events, fire.event_idx);
    for (const int event : beside.events)
        add_unique(out.events, event);
    out.slots = slots_of(all);
    for (const int slot : beside.slots)
        add_unique(out.slots, slot);
    // What an event reads crosses here too, and what crossed just before.
    for (const Flips *more : {&slots_moved, &sources})
        if (out.events.size() + out.slots.size() < 2)
            for (const HeldFlip &fl : more->after)
                add_unique(out.slots, fl.slot);
    return out;
}

double ColumnsBatch::band(double sigma) const { return std::max(root_tol, kHeldOrderBand * sigma); }

void ColumnsBatch::check_order(const double *x, const Flips &cur, const Flips &nbr) {
    const std::size_t tied = at_a_tie.size();
    held::check_order(integ, host, at.t, x, cur, nbr, at_a_tie);
    if (at_a_tie.size() > tied)
        for (const int slot : slots_of(nbr))
            add_unique(beside.slots, slot);
    if (loop.has_events)
        set_back();
}

void ColumnsBatch::check_order_here() {
    if (!crossed || !root_rhs)
        return;
    // One may couple into the other alone: a scheduled flip that changes how fast the state meets
    // a surface, though the flows of the two commute.
    if (scheduled && sched_rhs && !root.empty())
        check_order(at.x.data(), root, sched);
    if (root.surfaces.size() < 2)
        return;
    const std::vector<Flips> by_surface = flips_by_surface();
    for (auto a = by_surface.begin(); a != by_surface.end(); ++a)
        for (auto b = std::next(a); b != by_surface.end(); ++b)
            check_order(at.x.data(), *a, *b);
}

std::vector<Flips> ColumnsBatch::flips_by_surface() const {
    std::map<int, Flips> of;
    for (std::size_t k = 0; k < root.after.size(); ++k) {
        const int surface = settled.changed_surface[k];
        if (surface < 0 || crossings.count(surface) == 0)
            continue;
        of[surface].surfaces = {surface};
        of[surface].add(root.after[k], root.before[k].value);
    }
    std::vector<Flips> out;
    for (auto &[surface, flips] : of)
        out.push_back(std::move(flips));
    return out;
}

void ColumnsBatch::check_order_nearby() {
    const double *x = integ.state();
    const double here = band(sigma_t);
    // A crossing can come so soon after an instant that the run's time there is the same double.
    const auto within = [&](double t_recent, double reach) { return at.t - t_recent <= reach; };
    if (roots_flipped()) {
        for (const RecentFlips &recent : loop.recent_sched)
            if (within(recent.t, here))
                check_order(x, root, recent.flips);
        for (const RecentFlips &recent : loop.recent_roots)
            if (within(recent.t, std::max(here, recent.band)) &&
                std::none_of(root.surfaces.begin(), root.surfaces.end(),
                             [&](int r) { return contains(recent.flips.surfaces, r); }))
                check_order(x, root, recent.flips);
        if (loop.has_events)
            check_events_nearby();
        if (next != nullptr && next->instant != nullptr && next->t > at.t &&
            next->t - at.t <= here) {
            Flips ahead;
            for (const HeldFlip &fl : next->instant->flips)
                ahead.add(fl, host.branch(fl.slot));
            check_order(x, root, ahead);
        }
    }
    // A stop that flips nothing, or a smooth pulse's, may have stood between that crossing and
    // this instant, so that the crossing's own look ahead did not see this one.
    if (scheduled && sched_rhs)
        for (const RecentFlips &recent : loop.recent_roots)
            if (within(recent.t, recent.band))
                check_order(at.x.data(), sched, recent.flips);
}

void ColumnsBatch::read_flows_after() {
    f_after.assign(static_cast<std::size_t>(n), 0.0);
    integ.flows(at.t, integ.state(), f_after.data());
    loop.take_limits(at.t, has_lim ? &lim : nullptr, /*to_start=*/false, f_after);
}

void ColumnsBatch::jump_over_flips() {
    const bool jumps =
        moves_columns(integ, at.t, all.after) || !at_a_tie.empty() || !no_tau.empty();
    s_after = at.s;
    if (jumps && !all.empty())
        host.require_finite_before(at.t, integ.state(), at.f.data(), all.before);
    if (jumps || (steps_on && (sched_rhs || root_rhs || cells))) {
        read_flows_after();
        if (jumps) // of the others, finish() asks no more than to start on them
            host.require_finite(at.t, integ.state(), f_after.data(), nullptr);
        restart = true;
    }
    if (!jumps)
        return;
    if (all.empty())
        cols.refuse_columns(at.t, at_a_tie, no_tau, who_crosses());
    s_after = Jump(integ, host, all, at.s, at.f)
                  .after(at.t, integ.state(), f_after, at_a_tie, no_tau, beside.slots);
}

void ColumnsBatch::finish(bool changed) {
    bool given = false; // whether the loop's flows are to be given to the integrator
    // One that has emptied is 0 whatever the parameters are, and not a rounding off it, which
    // `X*Y == 0` would take for a move off its surface.
    for (std::size_t i = 0; !any_fired && i < s_after.size(); ++i)
        if (std::find(emptied.begin(), emptied.end(), static_cast<int>(i) % n) != emptied.end())
            s_after[i] = 0.0;
    if (s_after != at.s)
        loop.note_jump(at.t,
                       !any_fired && switch_hits.empty() && emptied.empty() &&
                           host.one_instant(at.t, loop.t_last),
                       at.s);
    if (steps_on && changed) {
        const bool bend = roots_flipped() && !moves_columns(integ, at.t, all.after);
        given = loop.check_flows(at.t, s_after.data(), has_lim ? &lim : nullptr, bend);
        watch_columns_past_surfaces(integ, host, plan, at.t, integ.state(), s_after.data(),
                                    settled.surfaces);
        restart = true;
    }
    if (!restart)
        return;
    integ.restart(at.t, integ.state(), s_after.data());
    if (given)
        loop.give_first_flows(at.t);
    else if (has_lim)
        integ.set_restart_limit(at.t, integ.state(), lim.data());
}

void ColumnsBatch::remember() {
    if (!records.empty())
        remember_instant(loop.recent_events,
                         RecentEvents{at.t, band(event_sigma_t), std::move(at.x), x_after,
                                      first_tau, std::move(records), std::move(held_before)});
    if (!loop.has_roots && !loop.has_events)
        return;
    if (roots_flipped())
        remember_instant(loop.recent_roots, RecentFlips{at.t, band(sigma_t), std::move(root)});
    if (scheduled && loop.has_events)
        loop.last_flips = RecentFlips{at.t, 0.0, sched};
    if (scheduled && sched_rhs)
        remember_instant(loop.recent_sched, RecentFlips{at.t, 0.0, std::move(sched)});
}

} // namespace bngsim::held
