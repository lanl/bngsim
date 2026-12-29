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
    set_false_at_.assign(n, never);
    off_before_.assign(n, 0);
    put_back_.assign(n, 0);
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

void Triggers::rise_in_the_instant(int ei, double t) {
    const auto ui = static_cast<std::size_t>(ei);
    const auto here = [&](double at) { return std::isfinite(at) && one_switch_instant(t, at); };
    if (here(fell_in_batch_at_[ui]) && !here(set_false_at_[ui]))
        holds_[ui] = true;
}

void Triggers::note_those_off_their_value(int fired, double t, const std::vector<bool> &holds) {
    if (!moves_schedule(fired))
        return;
    for (const int ei : plan_.event_meta[static_cast<std::size_t>(fired)].moved_triggers) {
        const auto ui = static_cast<std::size_t>(ei);
        off_before_[ui] = scheduled(ei) && read(ei, t) != holds[ui];
    }
}

bool Triggers::read_after_write(int ei, double t, const double *x, bool held,
                                const std::vector<char> &written,
                                const std::vector<double> &moved_by, bool itself) {
    const auto ui = static_cast<std::size_t>(ei);
    put_back_[ui] = 0;
    const bool raw = read(ei, t);
    if (raw == held)
        return held;
    const bool on_threshold = short_of_taken_crossing(ei, t, x, held);
    if (on_threshold && as_it_was(ei, t, x, held, written, moved_by))
        return held;
    if (on_threshold && itself && held && turns_back_at_once(ei, t, x, held)) {
        put_back_[ui] = 1;
        return held;
    }
    const std::optional<bool> &on_it = plan_.event_meta[ui].holds_on_threshold;
    if (held && !itself && on_it != true)
        set_false_at_[ui] = t;
    return on_threshold ? on_it.value_or(raw) : raw;
}

bool Triggers::turns_back_at_once(int ei, double t, const double *x, bool held) {
    const std::vector<double> rates = rates_now(ei, t, x);
    const double dt = least_reach(ei, t, x, rates);
    if (!std::isfinite(dt))
        return read_just_past(ei, t, x) == held;
    const bool reads_held = read_with_clocks_moved(ei, t + dt, x, rates, dt) == held;
    m_.at(t, x);
    return reads_held;
}

bool Triggers::as_it_was(int ei, double t, const double *x, bool held, std::vector<char> written,
                         const std::vector<double> &moved_by) {
    const auto ui = static_cast<std::size_t>(ei);
    const std::vector<double> rates = clock_rates(ei, t, x);
    for (std::size_t k = 0; k < rates.size(); ++k) {
        if (rates[k] == 0.0)
            continue;
        const auto sp = static_cast<std::size_t>(support_[ui][k]);
        const double reach = std::fabs(rates[k]) * clock_reach(x[sp], rates[k], t);
        if (written[sp] == SET && moved_by[sp] <= reach)
            written[sp] = GIVEN_BACK;
    }
    const auto &species = reads(ei);
    const bool given_back = std::any_of(species.begin(), species.end(), [&](int sp) {
        return sp >= 0 && sp < m_.ns && written[static_cast<std::size_t>(sp)] == GIVEN_BACK;
    });
    return (off_before_[ui] != 0 || given_back) &&
           short_of_taken_crossing(ei, t, x, held, &written);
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

// The rate of each species of support_[ei], or 0 for one that is no clock. Leaves the model at
// (t, x).
std::vector<double> Triggers::rates_now(int ei, double t, const double *x) {
    const auto &support = support_[static_cast<std::size_t>(ei)];
    const std::vector<double> f = m_.flows(t, x);
    m_.at(t, x);
    std::vector<double> rates(support.size(), 0.0);
    for (std::size_t k = 0; k < rates.size(); ++k)
        if (support[k] >= 0 && support[k] < m_.ns &&
            std::isfinite(f[static_cast<std::size_t>(support[k])]))
            rates[k] = f[static_cast<std::size_t>(support[k])];
    return rates;
}

// The same, where a clock that has stopped since the schedule took the trigger's last crossing (an
// event set its rate to 0 there) has the rate it had at that crossing.
std::vector<double> Triggers::clock_rates(int ei, double t, const double *x) {
    const auto &at_crossing = rate_at_crossing_[static_cast<std::size_t>(ei)];
    std::vector<double> rates = rates_now(ei, t, x);
    for (std::size_t k = 0; k < std::min(rates.size(), at_crossing.size()); ++k)
        if (rates[k] == 0.0 && std::isfinite(at_crossing[k]))
            rates[k] = at_crossing[k];
    return rates;
}

// Whether event `ei`'s trigger reads `held` with the clocks it reads carried on along their rates,
// at the same time `t`, as far as the first of them reaches: a clock behind the schedule is short
// of a crossing taken, and reads `held` there; one ahead of it is past a crossing still to come,
// and does not. A clock that has stopped stands as short of its crossing as where it stopped
// (clock_rates). One with no rate now and none recorded (a counter events set, a species nothing
// moves), and one in `set`, stands where it was set, and is read as it stands. False where no clock
// is carried.
bool Triggers::short_of_taken_crossing(int ei, double t, const double *x, bool held,
                                       const std::vector<char> *set) {
    const auto ui = static_cast<std::size_t>(ei);
    if (!reads_a_moving_species(ei))
        return false;
    std::vector<double> rates = clock_rates(ei, t, x);
    for (std::size_t k = 0; k < rates.size(); ++k)
        if (rates[k] != 0.0 && set != nullptr &&
            (*set)[static_cast<std::size_t>(support_[ui][k])] == SET)
            rates[k] = 0.0;
    const double dt = least_reach(ei, t, x, rates);
    if (!std::isfinite(dt) || !(dt > 0.0))
        return false;
    const bool reads_held = read_with_clocks_moved(ei, t, x, rates, dt) == held;
    m_.at(t, x);
    return reads_held;
}

bool Triggers::turns_on(int ei, double t, const double *x, double row) {
    if (!reads_a_moving_species(ei))
        return false;
    const std::vector<double> rates = clock_rates(ei, t, x);
    const double reach = least_reach(ei, row, x, rates);
    if (!std::isfinite(reach))
        return false;
    const bool before = read_with_clocks_moved(ei, row, x, rates, (row - t) - reach);
    const bool after = read_with_clocks_moved(ei, row, x, rates, (row - t) + reach);
    m_.at(t, x);
    return before == holds(ei) && after != before;
}

// The least clock_reach at `t` of the clocks of trigger `ei` that `rates` moves; infinity for none.
double Triggers::least_reach(int ei, double t, const double *x,
                             const std::vector<double> &rates) const {
    double dt = std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < rates.size(); ++k)
        if (rates[k] != 0.0)
            dt = std::min(dt,
                          clock_reach(x[support_[static_cast<std::size_t>(ei)][k]], rates[k], t));
    return dt;
}

// Trigger `ei` at the time `t`, where its clocks have run on from `x` for `dt` at `rates`. Leaves
// the model there.
bool Triggers::read_with_clocks_moved(int ei, double t, const double *x,
                                      const std::vector<double> &rates, double dt) {
    std::vector<double> xs(x, x + m_.ns);
    for (std::size_t k = 0; k < rates.size(); ++k)
        if (rates[k] != 0.0)
            xs[static_cast<std::size_t>(support_[static_cast<std::size_t>(ei)][k])] +=
                dt * rates[k];
    m_.at(t, xs.data());
    return m_.trigger(ei);
}

} // namespace bngsim::held
