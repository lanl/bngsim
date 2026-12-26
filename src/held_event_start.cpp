// The triggers of a held run's events at the start of the run. See held_triggers.hpp.

#include "held_triggers.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace bngsim::held {

void Triggers::carry_on(const std::vector<std::vector<double>> &rates_at_crossing,
                        const std::vector<double> &state) {
    if (rates_at_crossing.size() != rate_at_crossing_.size())
        return;
    rate_at_crossing_ = rates_at_crossing;
    left_at_ = state;
}

std::vector<int> Triggers::start(double t0, const double *x,
                                 const NetworkModel::EventCarry *carry) {
    m_.at(t0, x);
    if (carry != nullptr)
        note_what_was_set(t0, x, carry->trigger);
    std::vector<char> now(holds_.size(), 0);
    for (int ei = 0; ei < m_.n_events; ++ei) {
        const auto ui = static_cast<std::size_t>(ei);
        now[ui] = carry != nullptr ? read_at_leg_start(ei, t0, x, carry->trigger[ui] != 0)
                                   : m_.trigger(ei);
    }
    std::vector<int> rising;
    for (int ei = 0; ei < m_.n_events; ++ei) {
        const auto ui = static_cast<std::size_t>(ei);
        const bool was = carry != nullptr ? carry->trigger[ui] != 0 : m_.event(ei).initial_value;
        holds_[ui] = now[ui] != 0;
        if (holds_[ui] && !was)
            rising.push_back(ei);
        // A leg that takes over a trigger true where the last one left it and reads it false: a
        // clock the last leg fired on, a rounding error short of its threshold (at (c >= 5) on a
        // leg ending at 5).
        if (carry != nullptr && was && !holds_[ui])
            fell_in_batch_at_[ui] = t0;
    }
    return rising;
}

void Triggers::note_what_was_set(double t0, const double *x, const std::vector<char> &held) {
    set_since_.assign(static_cast<std::size_t>(m_.ns), UNTOUCHED);
    moved_since_.assign(set_since_.size(), 0.0);
    if (left_at_.size() != set_since_.size())
        return;
    for (std::size_t sp = 0; sp < left_at_.size(); ++sp) {
        if (x[sp] != left_at_[sp])
            set_since_[sp] = SET;
        moved_since_[sp] = std::fabs(x[sp] - left_at_[sp]);
    }
    m_.at(t0, left_at_.data());
    for (int ei = 0; ei < m_.n_events; ++ei) {
        const auto ui = static_cast<std::size_t>(ei);
        off_before_[ui] = scheduled(ei) && m_.trigger(ei) != (held[ui] != 0);
    }
    m_.at(t0, x);
}

bool Triggers::read_at_leg_start(int ei, double t0, const double *x, bool held) {
    if (!scheduled(ei))
        return kept(ei, m_.trigger(ei), held);
    if (reads_any(ei, set_since_))
        return read_after_write(ei, t0, x, held, set_since_, moved_since_, /*itself=*/false);
    return turns_at_once(ei, t0) ? held : read_scheduled(ei, t0, x, held);
}

bool Triggers::turns_at_once(int ei, double t0) const {
    for (const HeldInstant &in : plan_.instants) {
        if (!one_switch_instant(in.t, t0) && in.t > plan_.start_over)
            return false;
        for (const HeldEventStop &st : in.event_stops)
            if (st.event_idx == ei && !st.touch)
                return true;
    }
    return false;
}

void Triggers::read_after_start(double t0, const double *x) {
    m_.at(t0, x);
    for (int ei = 0; ei < m_.n_events; ++ei) {
        const auto ui = static_cast<std::size_t>(ei);
        holds_[ui] = is_scheduled_[ui] ? read_scheduled(ei, t0, x, holds_[ui])
                                       : kept(ei, m_.trigger(ei), holds_[ui]);
    }
}

void Triggers::hold_those_on_a_threshold(double t0, const double *x) {
    const auto un = static_cast<std::size_t>(m_.ns);
    std::vector<double> x0;
    double delta = 1e-6;
    // The state a time `step` on, along the flows.
    const auto state_at = [&](double step) {
        std::vector<double> f(un, 0.0);
        m_.at(t0, x0.data());
        m_.model.compute_derivs(t0 + step, x0.data(), f.data());
        std::vector<double> xs(x0);
        for (std::size_t j = 0; j < un; ++j)
            xs[j] += step * f[j];
        return xs;
    };
    for (int ei = 0; ei < m_.n_events; ++ei) {
        const auto ui = static_cast<std::size_t>(ei);
        if (holds_[ui])
            continue;
        const int gidx = m_.model.event_trigger_residual_expr(ei);
        if (gidx < 0 || m_.eval.evaluate(gidx) != 0.0)
            continue;
        if (x0.empty()) {
            x0.assign(x, x + m_.ns);
            const std::vector<double> f0 =
                m_.flows(std::nextafter(t0, std::numeric_limits<double>::infinity()), x);
            for (std::size_t j = 0; j < un; ++j)
                if (x0[j] != 0.0 && f0[j] != 0.0)
                    delta = std::min(delta, 1e-6 * std::fabs(x0[j] / f0[j]));
        }
        const std::vector<double> x_full = state_at(delta);
        const std::vector<double> x_half = state_at(0.5 * delta);
        m_.at(t0 + delta, x_full.data());
        const double g_full = m_.eval.evaluate(gidx);
        const bool leaves_into_true = m_.trigger(ei);
        m_.at(t0 + 0.5 * delta, x_half.data());
        const double g_half = m_.eval.evaluate(gidx);
        m_.at(t0, x0.data());
        const bool first_order = g_full != 0.0 && g_half != 0.0 && std::fabs(g_full / g_half) < 3.0;
        start_hold_[ui] = (first_order && leaves_into_true) ? 0 : 1;
        flat_start_[ui] = first_order ? 0 : 1;
    }
}

void Triggers::note_those_held(double t) {
    if (!(t < start_hold_end_))
        return;
    for (int ei = 0; ei < m_.n_events; ++ei)
        if (start_hold_[static_cast<std::size_t>(ei)] != 0)
            residual_before_[static_cast<std::size_t>(ei)] = m_.residual(ei);
}

void Triggers::let_go_if_moved(int ei, double t) {
    const auto ui = static_cast<std::size_t>(ei);
    if (held_by_the_start(ei, t) && m_.residual(ei) != residual_before_[ui]) {
        start_hold_[ui] = 0;
        flat_start_[ui] = 0;
    }
}

void Triggers::refuse_flat_start(int ei, double t) const {
    if (!with_columns_ || flat_start_[static_cast<std::size_t>(ei)] == 0)
        return;
    sunrealtype h0 = 0.0;
    if (solver_.cvode_mem != nullptr)
        CVodeGetActualInitStep(solver_.cvode_mem, &h0);
    const double at_start_until =
        start_hold_end_ + 100.0 * std::numeric_limits<double>::epsilon() *
                              (std::fabs(start_hold_end_) + std::fabs(static_cast<double>(h0)));
    if (!(t > at_start_until)) {
        throw SensitivityUnsupported(
            "Forward sensitivity (held engine): event '" + m_.event(ei).id +
            "' fires at t=" + diag_number(t) +
            " where its trigger starts on its threshold and leaves with no "
            "first-order motion. The time it fires has no derivative there: "
            "what moves the threshold, or the trajectory's first motion, moves it from the "
            "start to later. Drop sensitivities for this run.");
    }
}

} // namespace bngsim::held
