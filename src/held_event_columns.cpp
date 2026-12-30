// One instant of a run with sensitivity columns: what its events add. See held_columns_batch.hpp.

#include "held_columns_batch.hpp"
#include "held_event_jump.hpp"
#include "held_replay.hpp"
#include "held_surfaces.hpp"
#include "held_tied_fires.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <utility>
#include <vector>

namespace bngsim::held {

namespace {

// How far a crossing's speed that a search found may be from the one worked out: the square of what
// its two one-sided differences may be apart by (kTurnSmoothTol).
constexpr double kTurnSpeedTol = 1e-6;

} // namespace

void ColumnsBatch::find_event_crossing_speeds() {
    for (const RootHit &h : event_hits) {
        if (event_crossings.count(h.event_idx) > 0)
            continue;
        HeldEventRootTau speed = cols.eval_event_root_tau(
            h.event_idx, at.t, at.t_span, at.x.data(), at.s.data(), at.f, at.f_scale, at.f_terms);
        if (speed.reads_state)
            event_sigma_t = std::max(event_sigma_t, speed.sigma_t);
        if (speed.searched)
            searched.insert(h.event_idx);
        event_crossings.emplace(h.event_idx, std::move(speed));
    }
}

// An event may fire a rounding error before the state comes to a surface, and move it off again:
// the run then never finds the crossing, which comes first under another parameter value (D15).
void ColumnsBatch::find_crossings_ahead() {
    if (!loop.has_roots)
        return;
    std::vector<double> u;
    std::vector<int> sp;
    std::vector<double> gx;
    bool evaluated = false;
    host.eval_roots(at.t, at.x.data(), u);
    for (int r = 0; r < host.n_roots(); ++r) {
        const auto ur = static_cast<std::size_t>(r);
        const HeldRoot &at_r = plan.roots[ur];
        double boundary = 0.0;
        if (!at_r.reads_state || crossings.count(r) > 0 || !nearest_surface(at_r, u[ur], boundary))
            continue;
        double gt = 0.0;
        host.eval_root_grad(r, at.t, at.x.data(), sp, gx, gt, evaluated);
        evaluated = at_r.grad_complete;
        const double speed =
            crossing::sparse_dot_plus_scaled(sp, gx, at.f, at.f_scale, at.f_terms, gt).value;
        const double to_go = (boundary - u[ur]) / speed;
        const double sigma = cols.root_tol_g(r, at.x.data(), sp, gx) / std::fabs(speed);
        if (!(to_go >= 0.0) || !(to_go <= band(std::max(sigma, event_sigma_t))))
            continue;
        evaluated = false;
        const RootTauInfo tau = compute_root_tau(integ, host, plan, r, false, at);
        const double past = std::nextafter(boundary, speed > 0.0 ? HUGE_VAL : -HUGE_VAL);
        Flips flips;
        flips.surfaces = {r};
        for (std::size_t k = 0; k < at_r.slots.size(); ++k) {
            const HeldRootSlot &sl = at_r.slots[k];
            const double scale = host.eval_roundn_scale(r, static_cast<int>(k), at.t, at.x.data());
            HeldFlip fl{sl.slot, slot_value_at(sl, past, scale), sl.in_rhs, {}, tau.tau};
            if (sl.is_jump || !sl.in_rhs)
                fl.tau = tau.tau;
            if (!same_value(fl.value, host.branch(sl.slot)))
                flips.add(std::move(fl), host.branch(sl.slot));
        }
        if (!flips.empty())
            crossings_ahead.push_back(std::move(flips));
    }
}

void ColumnsBatch::apply_with_events() {
    fire();
    if (!scheduled && !crossed && root.empty() && !any_fired && no_tau.empty() &&
        at_a_tie.empty()) {
        // Nothing happened: a trigger touched, or a surface nearly so.
        host.go_on_from(at.t, integ.state());
        s_after = at.s;
        finish(false);
        return;
    }
    list_slots_moved();
    find_followers();
    differentiate_fires();
    read_flows_after_fires();
    fix_the_time_of_empty_fires();
    check_order_here();
    check_order_nearby();
    check_fires_nearby();
    TiedFires(*this).check();
    EventJump(*this).apply();
    loop.columns_off_surfaces(at.t, after.settled, s_after.data(), &f_after, &first_tau, at_a_tie,
                              no_tau);
    if (!at_a_tie.empty() || !no_tau.empty())
        cols.refuse_columns(at.t, at_a_tie, no_tau, who_crosses());
    if (!one_sided.empty())
        cols.note_one_sided(at.t, one_sided);

    loop.replan_after(at.t, after.moved_events, s_after.data());
    std::vector<std::vector<double>> of_events; // the τ of each that fired of its own
    for (const HeldEventFireInfo &fire : records)
        if (!fire.is_cascade)
            of_events.push_back(tau_of_event(fire.event_idx));
    s_after = loop.jump_late(at.t, s_after, of_events, has_lim ? &lim : nullptr, after.settled);
    host.go_on_from(at.t, integ.state());
    // The columns reach the row only through a restart, at the last output too.
    restart = restart || any_fired || s_after != at.s;
    finish(sched_rhs || root_rhs || after.rhs || cells || any_fired);
    remember();
}

void ColumnsBatch::fire() {
    static const std::vector<HeldEventStop> none;
    held_before = host.triggers_held();
    any_fired = loop.as_written.fire(
        at.t, instant != nullptr ? instant->event_stops : none, event_hits, {}, root_tol,
        /*on_crossing=*/true, [this](int ei) { loop.after_fire(at.t, ei, after); }, fired,
        &records);
    cells = cells || after.cells;
    if (after.has_lim) {
        lim = std::move(after.lim);
        has_lim = true;
    }
    for (std::size_t fi = 0; fi < records.size(); ++fi) {
        const HeldEventFireInfo &fire = records[fi];
        primary.push_back(fire.is_cascade && fire.armed_by ? primary[*fire.armed_by] : fi);
    }
}

void ColumnsBatch::find_followers() {
    if (!any_fired)
        return;
    sources = sched;
    std::vector<std::size_t> followed; // of all, those that follow one, and only events read
    for (std::size_t k = 0; k < root.after.size(); ++k) {
        if (!follows_another(settled.changed_surface[k]))
            sources.add(root.after[k], root.before[k].value);
        else if (!root.after[k].in_rhs)
            followed.push_back(sched.after.size() + k);
    }
    add_flips_just_before(sources, loop.last_flips, plan, loop.t0, at.t, root_tol);
    if (sources.empty())
        return;
    followers.emplace(integ, host, plan, at.t, at.x, x_after, slots_moved.before, sources);
    for (const std::size_t k : followed) {
        HeldFlip &fl = all.after[k];
        if (auto speed = followers->speed_of(
                [&] { return same_value(host.branch(fl.slot), fl.value); }, at_a_tie))
            fl.tau = std::move(*speed);
    }
}

const std::vector<double> &ColumnsBatch::tau_of_event(int ei) {
    const auto known = event_tau.find(ei);
    if (known != event_tau.end())
        return known->second;
    std::vector<double> tau = find_tau_of_event(ei);
    if (searched.count(ei) > 0)
        take_worked_out(tau);
    return event_tau.emplace(ei, std::move(tau)).first->second;
}

// Puts what another crossing near this instant has for each column in place of one a search found,
// where the two are one to the search's error: `floor(X) >= 3` is found, and turns where a rate
// law's `floor(X)` does, whose speed is worked out.
void ColumnsBatch::take_worked_out(std::vector<double> &found) const {
    const auto take = [&found](const std::vector<double> &tau) {
        for (std::size_t j = 0; j < std::min(found.size(), tau.size()); ++j)
            if (std::fabs(found[j] - tau[j]) <= kTurnSpeedTol * std::fabs(found[j]))
                found[j] = tau[j];
    };
    const auto take_flips = [&take](const Flips &flips) {
        for (const HeldFlip &fl : flips.after)
            take(fl.tau.empty() ? fl.moves : fl.tau); // a bend has `moves` alone
    };
    for (const auto &[ei, tau] : event_tau)
        take(tau);
    take_flips(all);
    for (const Flips &of : crossings_ahead)
        take_flips(of);
    for (const RecentFlips &of : loop.recent_roots)
        take_flips(of.flips);
    for (const auto &[r, crossing] : crossings)
        take(crossing.tau);
}

std::vector<double> ColumnsBatch::find_tau_of_event(int ei) {
    const auto stop_of = [ei](const HeldInstant *in) -> const HeldEventStop * {
        if (in != nullptr)
            for (const HeldEventStop &st : in->event_stops)
                if (st.event_idx == ei)
                    return &st;
        return nullptr;
    };
    const HeldEventStop *here = stop_of(instant);
    if (here != nullptr && !here->tau.empty())
        return here->tau;
    // First, for a switch that moves a threshold past the state looks like a crossing to a root
    // search.
    if (followers.has_value()) {
        const auto own_crossing = [&] {
            HeldEventRootTau own = cols.eval_event_root_tau(
                ei, at.t, at.t_span, at.x.data(), at.s.data(), at.f, at.f_scale, at.f_terms);
            if (own.searched)
                searched.insert(ei);
            return own;
        };
        if (auto speed = followers->speed_of_event(ei, root_tol, own_crossing, at_a_tie))
            return std::move(*speed);
    }
    if (const auto found = event_crossings.find(ei); found != event_crossings.end())
        return found->second.tau;
    // One the root search found just before its own scheduled instant.
    if (next != nullptr && host.one_instant(at.t, next->t))
        if (const HeldEventStop *st = stop_of(next->instant.get());
            st != nullptr && !st->tau.empty())
            return st->tau;
    std::vector<double> tau(static_cast<std::size_t>(nc), 0.0);
    if (here == nullptr)
        speed_just_past(sources, loop.recent_events, at.t, tau);
    return tau;
}

void ColumnsBatch::differentiate_fires() {
    const auto un = static_cast<std::size_t>(n);
    bool any_tau_moves = false;
    first_tau.assign(static_cast<std::size_t>(nc), 0.0);
    bool first = true;
    for (const HeldEventFireInfo &fire : records) {
        if (fire.is_cascade)
            continue;
        const std::vector<double> &tau = tau_of_event(fire.event_idx);
        any_tau_moves =
            any_tau_moves || std::any_of(tau.begin(), tau.end(), [](double v) { return v != 0.0; });
        if (first)
            first_tau = tau;
        first = false;
    }
    std::vector<char> species_moves(un, 0);
    for (std::size_t i = 0; i < un; ++i) {
        bool moves = any_tau_moves && at.f[i] != 0.0;
        for (std::size_t k = i; !moves && k < at.s.size(); k += un)
            moves = at.s[k] != 0.0;
        species_moves[i] = moves ? 1 : 0;
    }
    fires = differentiate(cols, at.t, records, std::move(species_moves), any_tau_moves, &inputs);
}

void ColumnsBatch::read_flows_after_fires() {
    read_flows_after();
    x_after.assign(integ.state(), integ.state() + n);
    // Only a column whose crossing moves reads them: the others have their row though a branch is
    // not finite past it, and finish() asks no more of it than to start on.
    const auto moves = [](double tau) { return tau != 0.0; };
    const auto any_moves = [&](const std::vector<double> &tau) {
        return std::any_of(tau.begin(), tau.end(), moves);
    };
    const bool read = std::any_of(event_tau.begin(), event_tau.end(),
                                  [&](const auto &of) { return any_moves(of.second); }) ||
                      std::any_of(all.after.begin(), all.after.end(), [&](const HeldFlip &fl) {
                          return fl.in_rhs && any_moves(fl.tau);
                      });
    if (read)
        host.require_finite(at.t, x_after.data(), f_after.data(), nullptr);
    else if (!all_finite(f_after))
        std::fill(f_after.begin(), f_after.end(), 0.0);
}

// A state that comes to rest on an event's threshold crosses it by the solver's error alone, at a
// time with no derivative: V decays to 0, and `at (V < 0): V = 0` guards it. Where no switch turns
// there, and the events change the state and the column by no more than that error, the column is
// the same whenever they fire, and whether they do. One that also counts, or gives a dose, is
// refused: whether it fires is then in the result.
void ColumnsBatch::fix_the_time_of_empty_fires() {
    if (!slots_moved.empty())
        return;
    for (int j = 0; j < nc; ++j) {
        const auto uj = static_cast<std::size_t>(j);
        if (std::all_of(event_tau.begin(), event_tau.end(),
                        [&](const auto &of) { return std::isfinite(of.second[uj]); }))
            continue;
        const double *s = at.s.data() + uj * static_cast<std::size_t>(n);
        const EventJump jump(*this);
        if (!cols.is_the_same(j, at.x, x_after, s, jump.at_a_fixed_time(j)) &&
            !jump.sets_only_flags(j))
            continue;
        for (auto &[ei, tau] : event_tau)
            if (!std::isfinite(tau[uj]))
                tau[uj] = 0.0;
        if (!std::isfinite(first_tau[uj]))
            first_tau[uj] = 0.0;
    }
}

void ColumnsBatch::list_slots_moved() {
    x_after.assign(integ.state(), integ.state() + n);
    std::map<int, double> before;
    for (const HeldFlip &fl : all.before)
        before.emplace(fl.slot, fl.value);
    for (const HeldFlip &fl : after.flips.before)
        before.emplace(fl.slot, fl.value);
    for (const auto &[slot, value] : before)
        slots_moved.add(HeldFlip{slot, host.branch(slot), true, {}, {}}, value);
}

void ColumnsBatch::set_slots(const std::vector<HeldFlip> &flips, const std::vector<double> &x) {
    host.flip(flips);
    bool dep_rhs = false;
    host.update_dependents(at.t, x.data(), dep_rhs);
    integ.parameters_changed();
}

void ColumnsBatch::set_back() {
    if (!slots_moved.empty())
        set_slots(slots_moved.after, x_after);
}

bool ColumnsBatch::moved_by(const std::vector<int> &surfaces, const std::vector<double> &x0,
                            const std::vector<double> &x1) const {
    for (const int r : surfaces) {
        if (r < 0 || r >= host.n_roots())
            continue;
        for (const HeldPartial &gp : plan.roots[static_cast<std::size_t>(r)].gx) {
            const auto i = static_cast<std::size_t>(gp.species);
            if (x0[i] != x1[i])
                return true;
        }
    }
    return false;
}

// An event just before that put the state next to a surface it crosses here: moved with a parameter
// the other way, it puts the state past the surface, and the switch turns with the event. One that
// moved nothing the surface reads was checked against this crossing where it fired.
void ColumnsBatch::check_events_nearby() {
    for (const RecentEvents &recent : loop.recent_events)
        check_crossed_after(recent);
}

void ColumnsBatch::check_crossed_after(const RecentEvents &last) {
    if (at.t <= last.t || at.t - last.t > std::max(band(sigma_t), last.band) ||
        !moved_by(root.surfaces, last.x_before, last.x_after))
        return;
    std::vector<int> apart;
    for (int j = 0; j < nc; ++j)
        if (std::any_of(root.after.begin(), root.after.end(), [&](const HeldFlip &fl) {
                return fl.in_rhs &&
                       !taus_agree(rate_of(fl, j), last.tau[static_cast<std::size_t>(j)]);
            }))
            apart.push_back(j);
    if (apart.empty())
        return;
    const auto flows_on = [&](const std::vector<HeldFlip> &flips) {
        set_slots(flips, last.x_after);
        std::vector<double> f(static_cast<std::size_t>(n), 0.0);
        integ.flows(at.t, last.x_after.data(), f.data());
        return f;
    };
    const std::vector<double> without = flows_on(root.before);
    const std::vector<double> with = flows_on(root.after);
    set_back();
    if (!flows_agree(without, with))
        name_beside(last, apart);
}

void ColumnsBatch::name_beside(const RecentEvents &last, const std::vector<int> &tied) {
    for (const int j : tied)
        add_unique(at_a_tie, j);
    for (const HeldEventFireInfo &fire : last.records)
        add_unique(beside.events, fire.event_idx);
}

std::vector<int> ColumnsBatch::events_fired() const {
    std::vector<int> out;
    for (const HeldEventFireInfo &fire : records)
        if (!fire.is_cascade)
            out.push_back(fire.event_idx);
    return out;
}

// Whether event `event`, fired here, would have fired had `earlier` left the state alone: one they
// brought to its threshold cannot come before them, nor one that they had fall and that rises again
// here (`at (X < s)`, below s all along but for a refill that sets X to s).
bool ColumnsBatch::fires_without(int event, const RecentEvents &earlier) const {
    const auto ei = static_cast<std::size_t>(event);
    if (earlier.held[ei] != 0)
        return false;
    std::vector<char> holds;
    cols.eval_event_triggers(at.t, at.x, holds);
    if (holds[ei] == 0)
        return true; // one a root search found may stand just short
    std::vector<double> x = at.x;
    for (std::size_t i = 0; i < x.size(); ++i)
        if (earlier.x_before[i] != earlier.x_after[i])
            x[i] = earlier.x_before[i];
    cols.eval_event_triggers(at.t, x, holds);
    return holds[ei] != 0;
}

// Whether the events of `last` and these leave one state, and set off the same others, whichever
// come first.
bool ColumnsBatch::fires_commute(const RecentEvents &last) const {
    const auto after = [&](const std::vector<HeldEventFireInfo> &one,
                           const std::vector<HeldEventFireInfo> &other) {
        const Replay first = fire_again(host, at.t, one, all_of(one), last.x_before, last.x_before);
        Replay both = fire_again(host, at.t, other, all_of(other), first.x, first.x);
        add_rises(both.rose, first.rose);
        return both;
    };
    Replay up = after(last.records, records);
    Replay down = after(records, last.records);
    drop_first_events(last.records, up.rose, down.rose);
    drop_first_events(records, up.rose, down.rose);
    if (up.rose != down.rose)
        return false;
    for (std::size_t i = 0; i < up.x.size(); ++i)
        if (!orders_agree(up.x[i], down.x[i], last.x_before[i]))
            return false;
    return true;
}

// Events just before these, as where one waits for `time >= 3` and a switch at `time > 3` sets off
// the other a double later.
void ColumnsBatch::check_fires_nearby() {
    if (!records.empty())
        for (const RecentEvents &recent : loop.recent_events)
            check_fired_after(recent);
}

void ColumnsBatch::check_fired_after(const RecentEvents &last) {
    if (at.t <= last.t ||
        (just_after(last.t) != at.t && at.t - last.t > std::max(band(event_sigma_t), last.band)))
        return;
    std::vector<int> apart;
    const std::vector<int> here = events_fired();
    for (int j = 0; j < nc; ++j)
        if (std::any_of(here.begin(), here.end(), [&](int ei) {
                const auto uj = static_cast<std::size_t>(j);
                return !taus_agree(tau_of_event(ei)[uj], last.tau[uj]);
            }))
            apart.push_back(j);
    if (apart.empty())
        return;
    if (std::none_of(here.begin(), here.end(), [&](int ei) { return fires_without(ei, last); }))
        return;
    const bool commute = fires_commute(last);
    set_back();
    if (!commute)
        name_beside(last, apart);
}

} // namespace bngsim::held
