// The guards on events that fire again and again. See held_repeat_guard.hpp.

#include "held_repeat_guard.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bngsim::held {

namespace {

// How many tolerances from where its event had put it, or would put it now, a species goes with the
// trigger true before the run is refused, the tolerance at the largest size it had till then. A
// species that has decayed to 0 is below 0 by the solver's error alone, and `at (V < 0): V = 0` is
// written for that: the run goes on. In MODEL2202230002 V has been at 2e5, and is up to 160 of
// them below 0.
constexpr double kLeftBehind = 1024.0;

} // namespace

RepeatGuard::RepeatGuard(EventModel &model, const SolverSteps &solver, const Tolerances &tol,
                         double t_start, double t_end)
    : m_(model), solver_(solver), tol_(tol), horizon_(t_end - t_start) {
    const auto n = static_cast<std::size_t>(m_.n_events);
    asleep_.assign(n, 0);
    last_fired_at_.assign(n, -std::numeric_limits<double>::infinity());
    count_.assign(n, 0);
    in_batches_.assign(n, 0);
    off_.assign(n, {});
}

bool RepeatGuard::wake(const double *x) {
    const double noise = REARM_TOL_FACTOR * tol_.atol;
    bool any = false;
    for (int ei = 0; ei < m_.n_events; ++ei) {
        if (!asleep(ei))
            continue;
        const auto &assigned = m_.event(ei).assignments;
        const auto stands_above = [&](const auto &a) { return std::fabs(x[a.first]) > noise; };
        if (std::none_of(assigned.begin(), assigned.end(), stands_above))
            continue;
        asleep_[static_cast<std::size_t>(ei)] = 0;
        count_[static_cast<std::size_t>(ei)] = 0;
        any = true;
    }
    return any;
}

bool RepeatGuard::within_tolerances(const std::vector<double> &before, const double *x) const {
    for (std::size_t si = 0; si < before.size(); ++si)
        if (std::fabs(x[si] - before[si]) > tol_.atol_of(si) + tol_.rtol * std::fabs(x[si]))
            return false;
    return true;
}

bool RepeatGuard::at_the_last_batch(double t, double root_tol) const {
    double band = root_tol;
    if (!(band > 0.0) && solver_.cvode_mem != nullptr) {
        sunrealtype h = 0.0;
        CVodeGetCurrentStep(solver_.cvode_mem, &h);
        band = 100.0 * std::numeric_limits<double>::epsilon() *
               (std::fabs(t) + std::fabs(static_cast<double>(h)));
    }
    const double two_doubles =
        2.0 * (std::nextafter(t, std::numeric_limits<double>::infinity()) - t);
    return t - last_batch_at_ <= std::max(1.01 * band, two_doubles);
}

void RepeatGuard::note(double t, const std::vector<double> &before, const double *x,
                       const std::vector<int> &risers, double root_tol) {
    const bool again = at_the_last_batch(t, root_tol);
    if (!again) {
        batches_ = 0;
        std::fill(in_batches_.begin(), in_batches_.end(), 0);
    }
    for (const int ei : risers)
        in_batches_[static_cast<std::size_t>(ei)] = 1;
    if (again && ++batches_ > CASCADE_LIMIT)
        throw_without_end(t);
    last_batch_at_ = t;

    const bool noise = within_tolerances(before, x);
    const double soon = 1e-6 * std::max(std::fabs(t), horizon_ > 0.0 ? horizon_ : 1.0);
    for (const int ei : risers) {
        const auto ui = static_cast<std::size_t>(ei);
        const double gap = t - last_fired_at_[ui];
        last_fired_at_[ui] = t;
        if (!noise || !(gap <= soon))
            count_[ui] = 0;
        else if (++count_[ui] >= CHATTER_LIMIT)
            asleep_[ui] = 1;
    }
}

void RepeatGuard::watch(int sp) {
    if (std::none_of(watched_.begin(), watched_.end(),
                     [&](const auto &one) { return one.first == sp; }))
        watched_.emplace_back(sp, 0.0);
}

void RepeatGuard::carry_on(const std::vector<std::pair<int, double>> &largest,
                           const std::vector<Off> &off, const std::vector<double> &left,
                           const double *x) {
    if (largest.size() != watched_.size() || off.size() != off_.size())
        return;
    watched_ = largest;
    for (std::size_t ei = 0; ei < off.size(); ++ei) {
        const auto &[t, set] = off[ei];
        if (std::all_of(set.begin(), set.end(), [&](const auto &one) {
                return left[static_cast<std::size_t>(one.first)] == x[one.first];
            }))
            turned_itself_off(static_cast<int>(ei), t, set);
    }
}

double RepeatGuard::largest_of(int sp) const {
    for (const auto &[watched, size] : watched_)
        if (watched == sp)
            return size;
    return 0.0;
}

void RepeatGuard::turned_itself_off(int ei, double t, std::vector<std::pair<int, double>> set) {
    if (std::fabs(t) < std::numeric_limits<double>::min())
        t = 0.0; // a double past the start at 0, as a message has it
    Off &off = off_[static_cast<std::size_t>(ei)];
    n_off_ += static_cast<int>(!set.empty()) - static_cast<int>(!off.second.empty());
    off = {t, std::move(set)};
}

void RepeatGuard::refuse_one_left_behind(double t, const double *x, std::mt19937_64 &draws) {
    std::vector<int> left; // species with an event's trigger true and the event not fired for it
    if (n_off_ != 0) {
        m_.at(t, x);
        m_.model.evaluate_deferred_functions();
    }
    for (int ei = 0; n_off_ != 0 && ei < m_.n_events; ++ei) {
        const Off &off = off_[static_cast<std::size_t>(ei)];
        if (off.second.empty())
            continue;
        if (!m_.trigger_as_written(ei)) {
            // It is seen when it turns true again, but where it sleeps.
            if (!asleep(ei))
                turned_itself_off(ei, t, {});
            continue;
        }
        const std::mt19937_64 as_they_were = draws;
        for (const auto &[sp, put] : off.second) {
            if (is_far(sp, x, put) || is_far(sp, x, would_set(ei, sp)))
                throw_left_behind(ei, sp, off);
            left.push_back(sp);
        }
        draws = as_they_were; // no event has fired
    }
    // One left behind keeps the size it had till then: its tolerance would grow as it does, and
    // from an rtol of 1e-3 on it would never be far.
    for (auto &[sp, size] : watched_)
        if (std::find(left.begin(), left.end(), sp) == left.end())
            size = std::max(size, std::fabs(x[sp]));
}

bool RepeatGuard::is_far(int sp, const double *x, double from) const {
    const double noise = tol_.atol_of(static_cast<std::size_t>(sp)) +
                         tol_.rtol * std::max(largest_of(sp), std::fabs(from));
    return !(std::fabs(x[sp] - from) <= kLeftBehind * noise);
}

// What event `ei` would set species `sp` to where the model is.
double RepeatGuard::would_set(int ei, int sp) const {
    double value = 0.0;
    for (const auto &assigned : m_.event(ei).assignments)
        if (assigned.first == sp)
            value = m_.eval.evaluate(assigned.second);
    return value;
}

void RepeatGuard::throw_left_behind(int ei, int sp, const Off &off) const {
    std::string put;
    for (const auto &one : off.second)
        if (one.first == sp)
            put = diag_number(one.second);
    throw std::runtime_error(
        "Event '" + m_.name(ei) + "' fired at t=" + diag_number(off.first) + " and set '" +
        m_.model.species()[static_cast<std::size_t>(sp)].name + "' to " + put +
        ", which turns its own trigger false, and there the trigger turns true again at once, so "
        "the event fires infinitely often at one instant (Zeno behaviour) and the run has no "
        "continuation past it. To hold a species at a limit, write the limit into its rates (for "
        "example if(N < 3, rate, 0)), or have the event move it past the threshold rather than "
        "onto it.");
}

void RepeatGuard::throw_without_end(double t) const {
    std::string ids;
    int named = 0;
    for (int ei = 0; ei < m_.n_events; ++ei) {
        if (in_batches_[static_cast<std::size_t>(ei)] == 0)
            continue;
        if (named == 8) {
            ids += ", ...";
            break;
        }
        ids += (named++ ? ", '" : "'") + m_.event(ei).id + "'";
    }
    throw std::runtime_error(
        "Events fired " + std::to_string(CASCADE_LIMIT) +
        " times in a row, each within CVODE's root tolerance of the last, "
        "ending at t=" +
        diag_number(t) + " (" + ids +
        "): an assignment among them puts a trigger back where the flow makes it "
        "true again at once, so they fire infinitely often at one instant (Zeno "
        "behaviour) and the run has no continuation past it. Change the "
        "assignment or the trigger so that the event leaves its trigger false "
        "for a time, for example by moving the state past the threshold rather "
        "than onto it.");
}

} // namespace bngsim::held
