// The triggers of a held run's events. See held_triggers.hpp.

#include "held_triggers.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace bngsim::held {

namespace {

const double never = -std::numeric_limits<double>::infinity();

} // namespace

Triggers::Triggers(EventModel &model, const HeldPlan &plan, const SolverSteps &solver,
                   double t_start, bool with_columns)
    : m_(model), plan_(plan), solver_(solver), t_start_(t_start), with_columns_(with_columns) {
    const auto n = static_cast<std::size_t>(m_.n_events);
    holds_.assign(n, false);
    changed_at_.assign(n, never);
    fell_in_batch_at_.assign(n, never);
    true_before_another_at_.assign(n, never);
    before_write_.assign(n, Before::not_known);
    moves_schedule_.assign(n, false);
    is_scheduled_.assign(n, false);
    start_hold_.assign(n, 0);
    flat_start_.assign(n, 0);
    residual_before_.assign(n, 0.0);
    start_hold_end_ =
        t_start_ + kStartHoldUlps * std::numeric_limits<double>::epsilon() * std::fabs(t_start_);
    on_touch_.assign(n, 0);
    touch_t_.assign(n, std::numeric_limits<double>::quiet_NaN());
    for (std::size_t ei = 0; ei < std::min(n, plan_.event_meta.size()); ++ei) {
        moves_schedule_[ei] = plan_.event_meta[ei].moves_schedule;
        is_scheduled_[ei] = plan_.event_meta[ei].is_scheduled;
    }
    read_supports();
}

void Triggers::read_supports() {
    const auto n = static_cast<std::size_t>(m_.n_events);
    support_.resize(n);
    rate_at_crossing_.resize(n);
    reads_a_moving_species_.assign(n, 0);
    // A species no reaction changes has no rate (a counter that only events set): a trigger that
    // reads no other has no clock to carry (short_of_taken_crossing), and no rate to record at its
    // crossing.
    std::vector<char> moves(static_cast<std::size_t>(m_.ns), 0);
    for (const StoichEntry &e : m_.model.stoichiometry()) {
        if (e.species_index >= 1 && e.species_index <= m_.ns)
            moves[static_cast<std::size_t>(e.species_index - 1)] = 1;
    }
    for (std::size_t ei = 0; ei < n; ++ei) {
        m_.model.expression_support(m_.events[ei].trigger_expr_idx, &support_[ei], nullptr);
        for (const int sp : support_[ei])
            if (sp >= 0 && sp < m_.ns && moves[static_cast<std::size_t>(sp)] != 0)
                reads_a_moving_species_[ei] = 1;
    }
    // The support leaves out a clock the trigger reads through a flag (`w > 0.5`, with w the
    // switch `X > a`), as the run holds the flag's switch. The plan names it.
    reads_ = support_;
    for (std::size_t ei = 0; ei < std::min(n, plan_.event_meta.size()); ++ei) {
        const auto &clocks = plan_.event_meta[ei].clocks;
        reads_[ei].insert(reads_[ei].end(), clocks.begin(), clocks.end());
    }
}

void Triggers::attach(HeldRootRuntime *roots) {
    m_.roots = roots;
    roots->event_start_hold = &start_hold_;
    roots->trigger_was_true = &holds_;
    roots->start_hold_end = start_hold_end_;
}

bool Triggers::leave_touches(double t) {
    bool lapsed = false;
    for (int ei = 0; ei < m_.n_events; ++ei) {
        const auto ui = static_cast<std::size_t>(ei);
        if (on_touch_[ui] == 0 || one_switch_instant(t, touch_t_[ui]))
            continue;
        on_touch_[ui] = 0;
        if (holds_[ui]) {
            set(ei, false, t);
            lapsed = lapsed || !m_.event(ei).persistent;
        }
    }
    return lapsed;
}

std::vector<char> Triggers::read_those_of_the_state(double t, const double *x) {
    m_.at(t, x);
    m_.model.evaluate_deferred_functions();
    std::vector<char> holds;
    for (int ei = 0; ei < m_.n_events; ++ei)
        holds.push_back(!scheduled(ei) && read(ei, t));
    return holds;
}

void Triggers::rise_in_the_instant(int ei, double t, bool strict) {
    const auto ui = static_cast<std::size_t>(ei);
    const auto here = [&](double at) { return std::isfinite(at) && one_switch_instant(t, at); };
    if (strict && here(true_before_another_at_[ui])) {
        holds_[ui] = false;
        true_before_another_at_[ui] = -std::numeric_limits<double>::infinity();
    } else if (here(fell_in_batch_at_[ui])) {
        holds_[ui] = true;
    }
}

void Triggers::note_before_write(int fired, double t, const double *x) {
    std::fill(before_write_.begin(), before_write_.end(), Before::not_known);
    if (!moves_schedule(fired))
        return;
    for (int ei = 0; ei < m_.n_events; ++ei) {
        if (!moves_trigger(fired, ei))
            continue;
        const auto ui = static_cast<std::size_t>(ei);
        const bool now = read(ei, t);
        if (now && ei != fired)
            true_before_another_at_[ui] = t;
        // Only one that turned at this instant can be on its threshold.
        const double turned = changed_at_[ui];
        const bool turned_here = std::isfinite(turned) && one_switch_instant(t, turned);
        before_write_[ui] = turned_here && on_its_threshold(ei, t, x, now) ? Before::on_its_threshold
                            : now                                         ? Before::is_true
                                                                          : Before::is_false;
    }
}

std::vector<char> Triggers::those_off_their_value() {
    std::vector<char> off(holds_.size(), 0);
    for (int ei = 0; ei < m_.n_events; ++ei)
        off[static_cast<std::size_t>(ei)] = scheduled(ei) && m_.trigger(ei) != holds(ei);
    return off;
}

bool Triggers::read_just_past(int ei, double t, const double *x) {
    if (held_by_the_start(ei, t))
        return false;
    m_.at(std::nextafter(t, std::numeric_limits<double>::infinity()), x);
    const bool val = m_.trigger(ei);
    m_.at(t, x);
    return val;
}

void Triggers::note_rates_at_crossing(int ei, const std::vector<double> &f) {
    const auto &support = support_[static_cast<std::size_t>(ei)];
    auto &rates = rate_at_crossing_[static_cast<std::size_t>(ei)];
    rates.resize(support.size());
    for (std::size_t k = 0; k < support.size(); ++k)
        rates[k] =
            support[k] >= 0 && support[k] < m_.ns ? f[static_cast<std::size_t>(support[k])] : 0.0;
}

// How far, in time, a clock at `xc` moving at `rate` can stand from where the schedule has it. A
// counter clock's rate is constant between the schedule's stops, so the solver integrates it
// exactly but for rounding: each step rounds the clock by a double or so of its size, and the time
// by one of the time's. The measured drift is a quarter of a double a step at most, so two a step
// bound it. No less than one instant's rounding. A clock integrated beside a fast species takes
// many steps and can stand hundreds to tens of thousands of doubles off the schedule, not a few.
// One counting up to 0 from -1000 has passed through doubles of 1000, and the time it took is as
// large: the time's doubles cover them (issue #2383).
double Triggers::clock_reach(double xc, double rate, double t) const {
    const double steps = std::max(kSwitchInstantUlps, 2.0 * static_cast<double>(solver_.taken()));
    const double t_size = std::max(std::fabs(t), std::fabs(t_start_));
    return steps * std::numeric_limits<double>::epsilon() *
           (std::max(std::fabs(xc), 1.0) / std::fabs(rate) + t_size);
}

// What event `ei`'s trigger reads with the clocks it reads carried along their rates, at the same
// time `t`, as far as the first of them reaches: on, or back where `way` is -1. A clock that has
// stopped since the schedule took the trigger's last crossing (an event set its rate to 0 there) is
// carried along the rate it had at that crossing. One with no rate now and none recorded (a counter
// events set, a species nothing moves) stands where it was set, and is read as it stands. Nothing
// where no clock is carried.
std::optional<bool> Triggers::read_carried(int ei, double t, const double *x, double way) {
    const auto ui = static_cast<std::size_t>(ei);
    if (!reads_a_moving_species(ei))
        return std::nullopt;
    const auto &at_crossing = rate_at_crossing_[ui];
    std::vector<double> f = m_.flows(t, x);
    double dt = std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < support_[ui].size(); ++k) {
        const int sp = support_[ui][k];
        if (sp < 0 || sp >= m_.ns)
            continue;
        auto &rate = f[static_cast<std::size_t>(sp)];
        if (rate == 0.0 && k < at_crossing.size())
            rate = at_crossing[k];
        if (rate == 0.0 || !std::isfinite(rate))
            continue;
        dt = std::min(dt, clock_reach(x[sp], rate, t));
    }
    if (!std::isfinite(dt) || !(dt > 0.0)) {
        m_.at(t, x);
        return std::nullopt;
    }
    std::vector<double> xs(x, x + m_.ns);
    for (const int sp : support_[ui])
        if (sp >= 0 && sp < m_.ns && std::isfinite(f[static_cast<std::size_t>(sp)]))
            xs[static_cast<std::size_t>(sp)] += way * dt * f[static_cast<std::size_t>(sp)];
    m_.at(t, xs.data());
    const bool reads = m_.trigger(ei);
    m_.at(t, x);
    return reads;
}

// Whether trigger `ei` reads `held` a rounding on: a clock behind the schedule is short of a
// crossing taken, and reads `held` there; one ahead of it is past a crossing still to come, and
// does not. One that has stopped stands as short of it as where it stopped.
bool Triggers::short_of_taken_crossing(int ei, double t, const double *x, bool held) {
    return read_carried(ei, t, x, 1.0) == held;
}

bool Triggers::on_its_threshold(int ei, double t, const double *x, bool now) {
    return read_carried(ei, t, x, 1.0) == !now || read_carried(ei, t, x, -1.0) == !now;
}

} // namespace bngsim::held
