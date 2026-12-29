// The columns' jump over the events of an instant. See held_event_jump.hpp.

#include "held_event_jump.hpp"

#include "held_columns_batch.hpp"
#include "held_replay.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <utility>
#include <vector>

namespace bngsim::held {

namespace {

// How many of the solver's estimated errors a rate may be off 0 by and count as 0
// (sets_only_flags). A rate that is not 0 is off by about 1 / rtol of them.
constexpr double kErrorsApart = 10.0;

// Whether some column moves the value that row `r` of `fire` writes: by its own parameter, or
// through a species it moves, `species_moves`, that the value reads.
bool carries(const crossing::Fire &fire, std::size_t r, const std::vector<char> &species_moves) {
    const std::size_t n = species_moves.size();
    for (std::size_t i = 0; i < n; ++i)
        if (species_moves[i] != 0 && fire.h_x[r * n + i] != 0.0) // NaN is one
            return true;
    const std::size_t nc = fire.rows.empty() ? 0 : fire.h_p.size() / fire.rows.size();
    return std::any_of(fire.h_p.begin() + static_cast<std::ptrdiff_t>(r * nc),
                       fire.h_p.begin() + static_cast<std::ptrdiff_t>((r + 1) * nc),
                       [](double v) { return v != 0.0; });
}

} // namespace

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
        const std::vector<char> read = species_moves;
        for (std::size_t r = 0; r < fires[fi].rows.size(); ++r) {
            const std::size_t row = fires[fi].rows[r];
            assigned_before[row] = 1;
            // Never taken off: a later fire may read the value as it was before them all.
            if (any_tau_moves || carries(fires[fi], r, read))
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
            write(j, jumped(j, taus.empty() ? 0.0 : taus.front()));
        else
            jump_apart(j);
    }
}

bool EventJump::turn_back_here(const ColumnsHost::Flags &flags,
                               const std::vector<double> &beside) const {
    if (flags.species < 0)
        return false;
    const auto i = static_cast<std::size_t>(flags.species);
    const double error = kErrorsApart * (beside[i] - b_.at.x[i]);
    std::vector<char> above;
    std::vector<char> below;
    std::vector<double> x = b_.at.x;
    x[i] = b_.at.x[i] + error;
    b_.cols.eval_event_triggers(b_.at.t, x, above);
    x[i] = b_.at.x[i] - error;
    b_.cols.eval_event_triggers(b_.at.t, x, below);
    return std::all_of(
        flags.writers.begin(), flags.writers.end(), [&](const std::vector<int> &writers) {
            const auto fires = [&](const std::vector<char> &side, const std::vector<char> &other) {
                return std::count_if(writers.begin(), writers.end(), [&](int event) {
                    const auto ei = static_cast<std::size_t>(event);
                    return side[ei] != 0 && other[ei] == 0;
                });
            };
            const auto up = fires(above, below);
            const auto down = fires(below, above);
            return up > 0 && down > 0 && static_cast<std::size_t>(up + down) == writers.size();
        });
}

bool EventJump::sets_only_flags(int j) const {
    // One that moves a switch's time decides what comes later, and a switch may turn on what a
    // flag does.
    if (!b_.plan.branches.empty() || !b_.after.moved_events.empty())
        return false;
    const std::size_t row = static_cast<std::size_t>(j) * n_;
    std::vector<double> x = b_.at.x;
    std::vector<double> s = b_.at.s;
    b_.cols.move_by_error(j, x, s.data() + row);
    const std::vector<int> fired = b_.events_fired();
    const bool only_flags = std::all_of(fired.begin(), fired.end(), [&](int event) {
        return turn_back_here(b_.cols.flags_of(event), x);
    });
    if (!only_flags) {
        b_.set_slots({}, b_.x_after);
        return false;
    }
    const auto none = [](const std::vector<double> &v) { // NaN is one
        return std::all_of(v.begin(), v.end(), [](double d) { return d == 0.0; });
    };
    std::vector<std::size_t> flags;
    for (const crossing::Fire &fire : b_.fires) {
        if (!none(fire.h_x) || !none(fire.h_p) || !none(fire.h_t))
            return false;
        flags.insert(flags.end(), fire.rows.begin(), fire.rows.end());
    }
    // How far the rates after the events are from those before, of the state and then the column.
    // Empty where they cannot be read.
    const auto apart_at = [&](const std::vector<double> &x, std::vector<double> s) {
        const double t = b_.at.t;
        std::vector<crossing::Sum> apart;
        std::vector<double> f(n_);
        std::vector<double> fs(s.size());
        std::vector<double> f_past(n_);
        std::vector<double> fs_past(s.size());
        if (!b_.integ.flows(t, x.data(), f.data(), s.data(), fs.data()))
            return apart;
        const Replay past = fire_again(b_.host, t, b_.records, all_of(b_.records), x, x);
        for (const std::size_t i : flags)
            f[i] = fs[row + i] = s[row + i] = 0.0;
        b_.integ.flows(t, past.x.data(), f_past.data(), s.data(), fs_past.data());
        for (std::size_t i = 0; i < n_; ++i)
            apart.push_back({f[i] - f_past[i], std::fabs(f[i]) + std::fabs(f_past[i]), 2});
        for (std::size_t i = row; i < row + n_; ++i)
            apart.push_back({fs[i] - fs_past[i], std::fabs(fs[i]) + std::fabs(fs_past[i]), 2});
        return apart;
    };
    const std::vector<crossing::Sum> here = apart_at(b_.at.x, b_.at.s);
    const std::vector<crossing::Sum> beside = apart_at(x, s);
    b_.set_slots({}, b_.x_after);
    if (here.empty() || beside.empty())
        return false;
    for (std::size_t i = 0; i < here.size(); ++i) // NaN is not
        if (!(std::fabs(here[i].value) <=
              crossing::rounding_bound(here[i]) +
                  kErrorsApart * std::fabs(beside[i].value - here[i].value)))
            return false;
    return true;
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

std::vector<double> EventJump::jumped(int j, double tau) const {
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
    return crossing::batch_jump(batch);
}

void EventJump::jump_apart(int j) {
    std::vector<Group> groups = groups_in(j);
    Terms terms{std::vector<double>(n_, 0.0), std::vector<double>(n_, 0.0),
                std::vector<std::size_t>(n_, 0)};
    End up;
    End down;
    // In the order they come in where the column's parameter increases.
    const bool has_up = jump_in_order(j, groups, terms, up) && as_fired(groups, up);
    bool same = has_up;
    if (same) {
        std::reverse(groups.begin(), groups.end());
        same = jump_in_order(j, groups, terms, down) && same_end(j, up, down, terms);
    }
    // Crossings of the time and of counter clocks, with no event: as Jump has them.
    const bool one_sided = !same && has_up && b_.records.empty() && b_.all.surfaces.empty();
    if (same || one_sided)
        write(j, up.s);
    else
        b_.at_a_tie.push_back(j);
    if (one_sided)
        b_.one_sided.push_back(j);
}

std::vector<EventJump::Group> EventJump::groups_in(int j) {
    std::vector<Group> groups;
    const auto of = [&](double tau) -> Group & {
        for (Group &g : groups)
            if (taus_agree(g.tau, tau))
                return g;
        groups.push_back(Group{tau, {}, {}});
        return groups.back();
    };
    for (std::size_t k = 0; k < b_.all.after.size(); ++k)
        if (b_.all.after[k].in_rhs || !b_.records.empty())
            of(tau_of(b_.all.after[k], j)).flips.push_back(k);
    for (std::size_t fi = 0; fi < b_.records.size(); ++fi) {
        const int began = b_.records[b_.primary[fi]].event_idx;
        Group &g = of(b_.tau_of_event(began)[static_cast<std::size_t>(j)]);
        g.fires.push_back(fi);
    }
    std::sort(groups.begin(), groups.end(),
              [](const Group &a, const Group &b) { return a.tau < b.tau; });
    return groups;
}

// Two events that each add a dose to what they read when they were triggered leave one dose where
// they fire together, and two however little apart: a jump in the state, not only in its columns.
// So may two that set off a third.
bool EventJump::as_fired(const std::vector<Group> &groups, const End &apart) {
    const auto fire_events = [](const Group &g) { return !g.fires.empty(); };
    if (std::count_if(groups.begin(), groups.end(), fire_events) < 2)
        return true;
    for (const crossing::Fire &fire : b_.fires)
        for (const std::size_t row : fire.rows)
            if (!orders_agree(apart.x[row], b_.x_after[row], b_.at.x[row]))
                return false;
    if (!b_.cols.events_move_triggers())
        return true;
    if (!b_.slots_moved.empty())
        b_.set_slots(b_.slots_moved.before, b_.at.x);
    if (!b_.all.empty())
        b_.set_slots(b_.all.after, b_.at.x);
    Replay together =
        fire_again(b_.host, b_.at.t, b_.records, all_of(b_.records), b_.at.x, b_.at.x);
    b_.set_back();
    std::vector<int> rose = apart.rose;
    drop_first_events(b_.records, together.rose, rose);
    return together.rose == rose;
}

void EventJump::go_past(const Group &g, End &end) {
    if (!g.flips.empty()) {
        std::vector<HeldFlip> flips;
        for (const std::size_t k : g.flips)
            flips.push_back(b_.all.after[k]);
        b_.set_slots(flips, end.x);
    }
    if (g.fires.empty())
        return;
    Replay fired = fire_again(b_.host, b_.at.t, b_.records, g.fires, end.x, end.x);
    end.x = std::move(fired.x);
    add_rises(end.rose, fired.rose);
    if (!b_.after.flips.empty())
        b_.set_slots(b_.after.flips.after, end.x);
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
    end.rose.assign(b_.plan.event_meta.size(), 0);
    std::vector<double> f = b_.at.f;
    if (!b_.slots_moved.empty())
        b_.set_slots(b_.slots_moved.before, end.x);
    for (std::size_t k = 0; k < groups.size(); ++k) {
        const Group &g = groups[k];
        go_past(g, end);
        std::vector<double> f_next = b_.f_after;
        if (k + 1 < groups.size()) {
            b_.integ.flows(b_.at.t, end.x.data(), f_next.data());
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
        f = std::move(f_next);
    }
    b_.set_back();
    return true;
}

bool EventJump::same_end(int j, const End &a, const End &b, const Terms &terms) const {
    const double *s = b_.at.s.data() + static_cast<std::size_t>(j) * n_;
    std::vector<int> rose_a = a.rose;
    std::vector<int> rose_b = b.rose;
    drop_first_events(b_.records, rose_a, rose_b);
    if (rose_a != rose_b)
        return false;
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
