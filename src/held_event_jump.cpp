// The columns' jump over the events of an instant. See held_event_jump.hpp.

#include "held_event_jump.hpp"

#include "held_columns_batch.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <utility>
#include <vector>

namespace bngsim::held {

std::vector<crossing::Fire> differentiate(ColumnsHost &cols, double t,
                                          const std::vector<HeldEventFireInfo> &records,
                                          std::vector<char> species_moves, bool any_tau_moves,
                                          std::vector<FireInputs> *inputs) {
    std::vector<char> assigned_before(species_moves.size(), 0);
    std::vector<crossing::Fire> fires(records.size());
    for (std::size_t fi = 0; fi < records.size(); ++fi) {
        if (inputs != nullptr)
            inputs->push_back({assigned_before, species_moves});
        cols.build_event_fire_jacobian(t, records[fi], assigned_before, species_moves,
                                       any_tau_moves, fires[fi]);
        fires[fi].place = fi;
        for (const std::size_t row : fires[fi].rows) {
            assigned_before[row] = 1;
            species_moves[row] = 1;
        }
    }
    return fires;
}

EventJump::EventJump(ColumnsBatch &batch) : b_(batch), n_(static_cast<std::size_t>(batch.n)) {}

void EventJump::apply() {
    b_.s_after = b_.at.s;
    for (int j = 0; j < b_.nc; ++j) {
        if (contains(b_.no_tau, j) || contains(b_.at_a_tie, j))
            continue;
        const std::vector<double> taus = taus_in(j);
        if (!all_finite(taus))
            b_.no_tau.push_back(j);
        else if (std::all_of(taus.begin(), taus.end(),
                             [&](double tau) { return taus_agree(taus.front(), tau); }))
            jump_together(j, taus.empty() ? 0.0 : taus.front());
        else
            jump_apart(j);
    }
}

std::vector<double> EventJump::taus_in(int j) {
    std::vector<double> taus;
    for (const HeldFlip &fl : b_.all.after)
        if (fl.in_rhs || !b_.records.empty())
            taus.push_back(tau_of(fl, j));
    for (const HeldEventFireInfo &fire : b_.records)
        if (!fire.is_cascade)
            taus.push_back(b_.tau_of_event(fire.event_idx)[static_cast<std::size_t>(j)]);
    return taus;
}

void EventJump::write(int j, const std::vector<double> &s) {
    std::copy(s.begin(), s.end(),
              b_.s_after.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(j) * n_));
}

crossing::Fire EventJump::fire_in(int j, std::size_t fi) const {
    const auto nc = static_cast<std::size_t>(b_.nc);
    crossing::Fire one = b_.fires[fi];
    std::vector<double> h_p(one.rows.size());
    for (std::size_t r = 0; r < h_p.size(); ++r)
        h_p[r] = one.h_p[r * nc + static_cast<std::size_t>(j)];
    one.h_p = std::move(h_p);
    return one;
}

void EventJump::jump_together(int j, double tau) {
    const double *s = b_.at.s.data() + static_cast<std::size_t>(j) * n_;
    crossing::Batch batch;
    batch.n = n_;
    batch.np = 1;
    batch.s_before.assign(s, s + n_);
    batch.f_before = b_.at.f;
    batch.f_after = b_.f_after;
    batch.tau = {tau};
    for (std::size_t fi = 0; fi < b_.fires.size(); ++fi)
        batch.fires.push_back(fire_in(j, fi));
    write(j, crossing::batch_jump(batch));
}

void EventJump::jump_apart(int j) {
    std::vector<Group> groups = groups_in(j);
    Terms terms{std::vector<double>(n_, 0.0), std::vector<double>(n_, 0.0),
                std::vector<std::size_t>(n_, 0)};
    End up;
    End down;
    bool same =
        events_commute(groups) && jump_in_order(j, groups, terms, up) && as_fired(groups, up.x);
    if (same) {
        std::reverse(groups.begin(), groups.end());
        same = jump_in_order(j, groups, terms, down) && same_end(j, up, down, terms);
    }
    if (same)
        write(j, up.s);
    else
        b_.at_a_tie.push_back(j);
}

std::vector<EventJump::Group> EventJump::groups_in(int j) {
    std::vector<Group> groups;
    const auto of = [&](double tau) -> Group & {
        for (Group &g : groups)
            if (taus_agree(g.tau, tau))
                return g;
        groups.push_back(Group{tau, {}, {}, {}});
        return groups.back();
    };
    for (std::size_t k = 0; k < b_.all.after.size(); ++k)
        if (b_.all.after[k].in_rhs || !b_.records.empty())
            of(tau_of(b_.all.after[k], j)).flips.push_back(k);
    for (std::size_t fi = 0; fi < b_.records.size(); ++fi) {
        const int began = b_.records[b_.primary[fi]].event_idx;
        Group &g = of(b_.tau_of_event(began)[static_cast<std::size_t>(j)]);
        g.fires.push_back(fi);
        if (!b_.records[fi].is_cascade)
            g.first_events.push_back(b_.records[fi].event_idx);
    }
    std::sort(groups.begin(), groups.end(),
              [](const Group &a, const Group &b) { return a.tau < b.tau; });
    return groups;
}

bool EventJump::events_commute(const std::vector<Group> &groups) const {
    std::vector<int> up;
    std::vector<int> down;
    for (const Group &g : groups)
        up.insert(up.end(), g.first_events.begin(), g.first_events.end());
    for (auto g = groups.rbegin(); g != groups.rend(); ++g)
        down.insert(down.end(), g->first_events.begin(), g->first_events.end());
    return up.size() < 2 || up == down ||
           b_.cols.eval_event_orders_commute(b_.at.t, b_.at.x, up, down);
}

// Two events that each add a dose to what they read when they were triggered leave one dose where
// they fire together, and two however little apart: a jump in the state, not only in its columns.
bool EventJump::as_fired(const std::vector<Group> &groups, const std::vector<double> &x) const {
    const auto fire_events = [](const Group &g) { return !g.first_events.empty(); };
    const bool cascade = std::any_of(b_.records.begin(), b_.records.end(),
                                     [](const HeldEventFireInfo &of) { return of.is_cascade; });
    if (cascade || std::count_if(groups.begin(), groups.end(), fire_events) < 2)
        return true;
    for (const crossing::Fire &fire : b_.fires)
        for (const std::size_t row : fire.rows)
            if (!orders_agree(x[row], b_.x_after[row], b_.at.x[row]))
                return false;
    return true;
}

std::vector<double> EventJump::state_after(const Group &g, const std::vector<double> &x) {
    if (!g.flips.empty()) {
        std::vector<HeldFlip> flips;
        for (const std::size_t k : g.flips)
            flips.push_back(b_.all.after[k]);
        b_.set_slots(flips, x);
    }
    std::vector<double> next = x;
    if (!g.first_events.empty()) {
        b_.cols.eval_events_map(b_.at.t, x, g.first_events, next);
        if (!b_.after.flips.empty())
            b_.set_slots(b_.after.flips.after, next);
    }
    return next;
}

std::vector<crossing::Fire> EventJump::fires_in(int j, const Group &g) const {
    std::map<std::size_t, std::size_t> place;
    for (std::size_t k = 0; k < g.fires.size(); ++k)
        place[g.fires[k]] = k;
    std::vector<crossing::Fire> fires;
    for (std::size_t k = 0; k < g.fires.size(); ++k) {
        crossing::Fire one = fire_in(j, g.fires[k]);
        one.place = k;
        one.priority.reset();
        if (one.armed_by.has_value()) {
            const auto armed = place.find(*one.armed_by);
            if (armed != place.end())
                one.armed_by = armed->second;
            else
                one.armed_by.reset();
        }
        fires.push_back(std::move(one));
    }
    return fires;
}

bool EventJump::jump_in_order(int j, const std::vector<Group> &groups, Terms &terms, End &end) {
    const auto count = [&](const std::vector<double> &f, double tau) {
        for (std::size_t i = 0; i < n_; ++i) {
            const double term = std::fabs(f[i] * tau);
            if (term != 0.0) {
                terms.scale[i] += term;
                ++terms.count[i];
            }
        }
    };
    const double *s = b_.at.s.data() + static_cast<std::size_t>(j) * n_;
    end.s.assign(s, s + n_);
    end.x = b_.at.x;
    std::vector<double> f = b_.at.f;
    if (!b_.slots_moved.empty())
        b_.set_slots(b_.slots_moved.before, end.x);
    for (std::size_t k = 0; k < groups.size(); ++k) {
        const Group &g = groups[k];
        std::vector<double> x_next = state_after(g, end.x);
        std::vector<double> f_next = b_.f_after;
        if (k + 1 < groups.size()) {
            b_.integ.flows(b_.at.t, x_next.data(), f_next.data());
            if (!all_finite(f_next)) {
                b_.set_back();
                return false;
            }
        }
        count(f, g.tau);
        count(f_next, g.tau);
        for (std::size_t i = 0; i < n_; ++i)
            terms.jump[i] += std::fabs((f_next[i] - f[i]) * g.tau);
        std::vector<crossing::Fire> fires = fires_in(j, g);
        for (const crossing::Fire &fire : fires) // whose partials are differences
            for (std::size_t r = 0; r < fire.rows.size(); ++r)
                for (std::size_t i = 0; i < n_; ++i)
                    terms.jump[fire.rows[r]] += std::fabs(fire.h_x[r * n_ + i] * f[i] * g.tau);
        crossing::Batch batch;
        batch.n = n_;
        batch.np = 1;
        batch.s_before = std::move(end.s);
        batch.f_before = std::move(f);
        batch.f_after = f_next;
        batch.tau = {g.tau};
        batch.fires = std::move(fires);
        end.s = crossing::batch_jump(batch);
        end.x = std::move(x_next);
        f = std::move(f_next);
    }
    b_.set_back();
    return true;
}

bool EventJump::same_end(int j, const End &a, const End &b, const Terms &terms) const {
    const double *s = b_.at.s.data() + static_cast<std::size_t>(j) * n_;
    for (std::size_t i = 0; i < n_; ++i)
        if (!orders_agree(a.x[i], b.x[i], b_.at.x[i]))
            return false;
    const double rel_tol = b_.fires.empty() ? 0.0 : b_.cols.event_jump_rel_tol();
    for (std::size_t i = 0; i < n_; ++i) {
        const double sa = std::fabs(a.s[i]);
        const double sb = std::fabs(b.s[i]);
        crossing::Sum diff;
        diff.value = a.s[i] - b.s[i];
        diff.scale = terms.scale[i] + 2.0 * std::fabs(s[i]) + sa + sb;
        diff.terms = terms.count[i] + 4;
        const bool within_fd =
            rel_tol > 0.0 && std::fabs(diff.value) <= rel_tol * std::max({sa, sb, terms.jump[i]});
        if (!crossing::zero_to_within_rounding(diff) && !within_fd)
            return false;
    }
    return true;
}

} // namespace bngsim::held
