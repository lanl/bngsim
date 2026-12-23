// The events fired where scheduled switches flip. See held_tied_fires.hpp.

#include "held_tied_fires.hpp"

#include "held_columns_batch.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace bngsim::held {

namespace {

// What a fire reads: `now`, or where its values are those of its trigger's time, what the fire
// `after` left (of those in `left`), and `start` where there is none.
const std::vector<double> &read_by(bool from_trigger_time, const std::optional<std::size_t> &after,
                                   const std::map<std::size_t, std::vector<double>> &left,
                                   const std::vector<double> &now,
                                   const std::vector<double> &start) {
    if (!from_trigger_time)
        return now;
    if (after.has_value())
        if (const auto it = left.find(*after); it != left.end())
            return it->second;
    return start;
}

} // namespace

TiedFires::TiedFires(ColumnsBatch &batch) : b_(batch), n_(static_cast<std::size_t>(batch.n)) {
    for (const HeldFlip &fl : batch.after.flips.after)
        slots_moved_.insert(fl.slot);
}

void TiedFires::check() {
    if (b_.records.empty())
        return;
    const std::optional<RecentFlips> &last = b_.loop.last_flips;
    if (b_.instant != nullptr && last &&
        std::nextafter(last->t, std::numeric_limits<double>::infinity()) == b_.at.t)
        check_against(last->flips, firsts(/*moved=*/true));
    if (b_.scheduled)
        check_against(b_.sched, firsts(/*moved=*/false));
    if (b_.loop.has_roots)
        check_against_crossings();
}

void TiedFires::check_against_crossings() {
    std::vector<std::size_t> all;
    for (std::size_t fi = 0; fi < b_.records.size(); ++fi)
        if (!b_.records[fi].is_cascade)
            all.push_back(fi);
    if (b_.root.surfaces.size() == 1)
        check_against(b_.root, all);
    else
        for (const Flips &of : b_.flips_by_surface())
            check_against(of, all);
    for (const RecentFlips &recent : b_.loop.recent_roots)
        if (b_.at.t > recent.t &&
            b_.at.t - recent.t <= std::max(b_.band(b_.event_sigma_t), recent.band))
            check_against(recent.flips, all);
    for (const Flips &of : b_.crossings_ahead)
        check_against(of, all);
}

std::vector<std::size_t> TiedFires::firsts(bool moved) const {
    std::vector<std::size_t> out;
    for (std::size_t fi = 0; fi < b_.records.size(); ++fi)
        if (!b_.records[fi].is_cascade && moved_from_crossing(b_.records[fi].event_idx) == moved)
            out.push_back(fi);
    return out;
}

bool TiedFires::moved_from_crossing(int event) const {
    if (b_.instant == nullptr)
        return false;
    const std::vector<HeldEventStop> &stops = b_.instant->event_stops;
    return std::any_of(stops.begin(), stops.end(), [&](const HeldEventStop &st) {
        return st.event_idx == event && st.moved_from_crossing;
    });
}

void TiedFires::check_against(const Flips &switches, std::vector<std::size_t> firsts) {
    switches_ = &switches;
    held_ = as_held(b_.host, switches.after);
    firsts_ = std::move(firsts);
    for (int j = 0; j < b_.nc; ++j)
        if (!contains(b_.at_a_tie, j) && !has_derivative(j))
            b_.at_a_tie.push_back(j);
}

bool TiedFires::has_derivative(int j) {
    const auto rate = [&](std::size_t k) { return rate_of(switches_->after[k], j); };
    const auto tau = [&](std::size_t fi) {
        return b_.tau_of_event(b_.records[fi].event_idx)[static_cast<std::size_t>(j)];
    };
    for (const RateGroup &firsts : grouped(firsts_, tau)) {
        std::vector<std::size_t> apart;
        for (std::size_t k = 0; k < switches_->after.size(); ++k)
            if (!taus_agree(rate(k), firsts.tau))
                apart.push_back(k);
        if (apart.empty())
            continue;
        const Tied tied = fires_of(firsts);
        for (const RateGroup &g : grouped(apart, rate)) {
            Flips switches;
            switches.surfaces = switches_->surfaces;
            for (const std::size_t k : g.members)
                switches.add(switches_->after[k], switches_->before[k].value);
            if (!commutes(j, tied, switches))
                return false;
        }
    }
    return true;
}

TiedFires::Tied TiedFires::fires_of(const RateGroup &firsts) const {
    Tied out;
    out.tau = firsts.tau;
    for (std::size_t fi = 0; fi < b_.records.size(); ++fi) {
        if (std::find(firsts.members.begin(), firsts.members.end(), b_.primary[fi]) ==
            firsts.members.end())
            continue;
        out.fires.push_back(fi);
        const auto ei = static_cast<std::size_t>(b_.records[fi].event_idx);
        if (ei < b_.plan.event_meta.size())
            out.slots.insert(b_.plan.event_meta[ei].moved_slots.begin(),
                             b_.plan.event_meta[ei].moved_slots.end());
    }
    out.x_before = b_.at.x;
    out.x_after = b_.x_after;
    if (out.fires.size() == b_.records.size())
        return out;
    // Others fired too: what those before the first of these left, then these alone.
    std::vector<double> x = b_.at.x;
    std::map<std::size_t, std::vector<double>> left;
    const auto fire = [&](std::size_t fi) {
        const HeldEventFireInfo &of = b_.records[fi];
        const std::vector<double> read =
            read_by(of.from_trigger_time, of.read_after, left, x, b_.at.x);
        b_.cols.eval_event_apply(b_.at.t, read, of.event_idx, x);
        left[fi] = x;
    };
    for (std::size_t fi = 0; fi < out.fires.front(); ++fi)
        fire(fi);
    out.x_before = x;
    for (const std::size_t fi : out.fires)
        fire(fi);
    out.x_after = x;
    return out;
}

bool TiedFires::commutes(int j, const Tied &tied, const Flips &switches) {
    Flips rhs;
    for (std::size_t k = 0; k < switches.after.size(); ++k)
        if (switches.after[k].in_rhs)
            rhs.add(switches.after[k], switches.before[k].value);
    rhs.surfaces = switches.surfaces;
    if (!rhs.empty() && !flows_commute(tied, rhs))
        return false;
    bool same = events_do_the_same(tied, switches);
    set_back();
    if (same) {
        same = partials_match(j, tied, switches);
        set_back();
    }
    return same;
}

void TiedFires::set_before(const std::vector<HeldFlip> &flips, const std::vector<double> &x) {
    if (!b_.slots_moved.empty())
        b_.host.flip(b_.slots_moved.before);
    b_.set_slots(flips, x);
}

void TiedFires::set_back() {
    b_.set_slots(held_, b_.x_after);
    b_.set_back();
}

bool TiedFires::flows_commute(const Tied &tied, const Flips &rhs) {
    const auto flows = [&](const std::vector<double> &x) {
        std::vector<double> f(n_, 0.0);
        b_.integ.flows(b_.at.t, x.data(), f.data());
        return f;
    };
    const auto before = [&](const std::vector<HeldFlip> &flips) {
        set_before(flips, tied.x_before);
        return flows(tied.x_before);
    };
    const auto after = [&](const std::vector<HeldFlip> &flips) {
        if (!b_.slots_moved.empty())
            b_.host.flip(b_.slots_moved.after);
        b_.set_slots(flips, tied.x_after);
        return flows(tied.x_after);
    };
    CornerFlows at;
    at.f00 = before(rhs.before);
    at.f10 = before(rhs.after);
    if (b_.moved_by(rhs.surfaces, tied.x_before, tied.x_after)) {
        // The switch turns with the event.
        at.f01 = b_.f_after;
        at.f11 = b_.f_after;
        set_back();
        return carried_flow_matches(tied, at);
    }
    at.f01 = after(rhs.before);
    at.f11 = after(rhs.after);
    // After an event that moves the switch's time, or how fast the state comes to its surface, the
    // switch flips at another time than without it.
    const bool moved =
        std::any_of(rhs.after.begin(), rhs.after.end(),
                    [&](const HeldFlip &fl) {
                        return tied.slots.count(fl.slot) > 0 || slots_moved_.count(fl.slot) > 0;
                    }) ||
        flow_changes_surface(b_.host, b_.at.t, tied.x_after.data(), rhs.surfaces, at.f00, at.f01,
                             b_.cols.event_jump_rel_tol());
    set_back();
    return (!moved || flows_agree(at.f01, at.f11)) && carried_flow_matches(tied, at);
}

// Whether the change the switches make in the flow, carried through these fires, is the change
// they make in it after them.
bool TiedFires::carried_flow_matches(const Tied &tied, const CornerFlows &at) const {
    std::vector<double> start(n_, 0.0);
    for (std::size_t i = 0; i < n_; ++i) {
        for (const double f : {at.f00[i], at.f10[i], at.f01[i], at.f11[i]})
            if (!std::isfinite(f))
                return false;
        start[i] = at.f00[i] - at.f10[i];
    }
    std::vector<double> v = start;
    std::map<std::size_t, std::vector<double>> left;
    std::vector<char> assigned(n_, 0);
    for (const std::size_t fi : tied.fires) {
        const crossing::Fire &fire = b_.fires[fi];
        const std::vector<double> read =
            read_by(fire.reads_trigger_time, fire.armed_by, left, v, start);
        for (std::size_t r = 0; r < fire.rows.size(); ++r) {
            const auto h_x = fire.h_x.begin() + static_cast<std::ptrdiff_t>(r * n_);
            v[fire.rows[r]] = std::inner_product(read.begin(), read.end(), h_x, 0.0);
            assigned[fire.rows[r]] = 1;
        }
        left[fi] = v;
    }
    const double rel_tol = b_.cols.event_jump_rel_tol();
    for (std::size_t i = 0; i < n_; ++i) {
        const double after = at.f01[i] - at.f11[i];
        if (assigned[i] != 0) {
            if (!same_to_rounding(v[i], after, rel_tol))
                return false;
            continue;
        }
        crossing::Sum diff;
        diff.value = v[i] - after;
        for (const double f : {at.f00[i], at.f10[i], at.f01[i], at.f11[i]}) {
            diff.scale += std::fabs(f);
            diff.terms += f != 0.0 ? 1 : 0;
        }
        if (!crossing::zero_to_within_rounding(diff))
            return false;
    }
    return true;
}

TiedFires::Replay TiedFires::replay(const Tied &tied, const std::vector<HeldFlip> &flips) {
    const double t = b_.at.t;
    Replay out;
    set_before(flips, tied.x_before);
    b_.cols.eval_event_triggers(t, b_.at.x, out.true_before);
    std::vector<char> last;
    b_.cols.eval_event_triggers(t, tied.x_before, last);
    out.rose.assign(last.size(), 0);
    out.x = tied.x_before;
    std::map<std::size_t, std::vector<double>> left;
    std::vector<char> now;
    for (const std::size_t fi : tied.fires) {
        const HeldEventFireInfo &of = b_.records[fi];
        // One whose values wait on a fire not among these reads the state these begin from.
        const std::vector<double> read =
            read_by(of.from_trigger_time, of.read_after, left, out.x,
                    of.read_after.has_value() ? tied.x_before : b_.at.x);
        b_.cols.eval_event_apply(t, read, of.event_idx, out.x);
        left[fi] = out.x;
        bool dep_rhs = false;
        b_.host.update_dependents(t, out.x.data(), dep_rhs);
        b_.cols.eval_event_triggers(t, out.x, now);
        for (std::size_t ei = 0; ei < now.size(); ++ei)
            if (last[ei] == 0 && now[ei] != 0)
                out.rose[ei] = 1;
        last = now;
    }
    return out;
}

double TiedFires::priority(std::size_t fi, const std::vector<HeldFlip> &flips) {
    const HeldEventFireInfo &of = b_.records[fi];
    set_before(flips, of.x_at_read);
    return b_.cols.eval_event_priority(b_.at.t, of.x_at_read, of.event_idx);
}

bool TiedFires::events_do_the_same(const Tied &tied, const Flips &switches) {
    const Replay before = replay(tied, switches.before);
    const Replay after = replay(tied, switches.after);
    for (std::size_t i = 0; i < n_; ++i) {
        if (!std::isfinite(before.x[i]) || !std::isfinite(after.x[i]))
            return false;
        if (!orders_agree(before.x[i], after.x[i], tied.x_before[i]))
            return false;
    }
    if (before.rose != after.rose)
        return false;
    for (const std::size_t fi : tied.fires) {
        const auto ei = static_cast<std::size_t>(b_.records[fi].event_idx);
        if (!b_.records[fi].is_cascade && ei < before.true_before.size() &&
            before.true_before[ei] != after.true_before[ei])
            return false;
    }
    if (b_.records.size() < 2)
        return true;
    for (std::size_t fi = 0; fi < b_.records.size(); ++fi) {
        const double without = priority(fi, switches.before);
        if (!same_to_rounding(without, priority(fi, switches.after), 0.0))
            return false;
    }
    return true;
}

bool TiedFires::differentiate_on(const std::vector<HeldFlip> &side, std::size_t fi,
                                 bool any_tau_moves, crossing::Fire &out) {
    HeldEventFireInfo of = b_.records[fi];
    std::vector<double> &held = of.b_at_read;
    for (const HeldFlip &fl : side)
        if (fl.slot >= 0 && static_cast<std::size_t>(fl.slot) < held.size())
            held[static_cast<std::size_t>(fl.slot)] = fl.value;
    if (!held.empty() && !b_.plan.dependents.empty()) {
        std::vector<HeldFlip> flips;
        for (std::size_t slot = 0; slot < held.size(); ++slot)
            flips.push_back(HeldFlip{static_cast<int>(slot), held[slot], true, {}, {}});
        b_.set_slots(flips, of.x_at_read);
        for (const HeldDependent &dep : b_.plan.dependents)
            if (dep.slot >= 0 && static_cast<std::size_t>(dep.slot) < held.size())
                held[static_cast<std::size_t>(dep.slot)] = b_.host.branch(dep.slot);
        set_back();
    }
    const FireInputs &with = b_.inputs[fi];
    try {
        b_.cols.build_event_fire_jacobian(b_.at.t, of, with.assigned_before, with.species_moves,
                                          any_tau_moves, out);
    } catch (const std::exception &) {
        return false;
    }
    return true;
}

// Whether each of these fires has the same partials on the two sides of the switches, in what
// column `j` moves: a bend changes no value (`piecewise(time - c, time >= c, 0)`), only these.
bool TiedFires::partials_match(int j, const Tied &tied, const Flips &switches) {
    const auto uj = static_cast<std::size_t>(j);
    const auto unc = static_cast<std::size_t>(b_.nc);
    const double rel_tol = b_.cols.event_jump_rel_tol();
    const bool moves = tied.tau != 0.0;
    const double tau = std::isfinite(tied.tau) ? tied.tau : 0.0;
    std::vector<double> start(n_, 0.0);
    for (std::size_t i = 0; i < n_; ++i)
        start[i] = b_.at.s[uj * n_ + i] + (tau != 0.0 ? b_.at.f[i] * tau : 0.0);
    std::vector<double> s = start;
    std::map<std::size_t, std::vector<double>> left;
    for (const std::size_t fi : tied.fires) {
        const HeldEventFireInfo &of = b_.records[fi];
        const std::vector<double> read =
            read_by(of.from_trigger_time, of.read_after, left, s, start);
        // The fire itself read a strict switch on its branch before (`time > c` at c).
        crossing::Fire before;
        crossing::Fire after;
        if (!differentiate_on(switches.before, fi, moves, before) ||
            !differentiate_on(switches.after, fi, moves, after) ||
            before.rows.size() != after.rows.size())
            return false;
        for (std::size_t r = 0; r < after.rows.size(); ++r) {
            const std::size_t p = r * unc + uj;
            if (!same_to_rounding(before.h_p[p], after.h_p[p], rel_tol) ||
                (moves && !same_to_rounding(before.h_t[r], after.h_t[r], rel_tol)))
                return false;
            double row = after.h_p[p] + (tau != 0.0 ? after.h_t[r] * tau : 0.0);
            for (std::size_t i = 0; i < n_; ++i) {
                const std::size_t at = r * n_ + i;
                row += after.h_x[at] * read[i];
                const bool species_moves =
                    read[i] != 0.0 || (!std::isfinite(tied.tau) && b_.at.f[i] != 0.0);
                if (species_moves && !same_to_rounding(before.h_x[at], after.h_x[at], rel_tol))
                    return false;
            }
            s[after.rows[r]] = row;
        }
        left[fi] = s;
    }
    return true;
}

} // namespace bngsim::held
