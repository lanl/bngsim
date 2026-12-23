// The guards on events that fire again and again. See held_repeat_guard.hpp.

#include "held_repeat_guard.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace bngsim::held {

RepeatGuard::RepeatGuard(const EventModel &model, const SolverSteps &solver, const Tolerances &tol,
                         double t_start, double t_end)
    : m_(model), solver_(solver), tol_(tol), horizon_(t_end - t_start) {
    const auto n = static_cast<std::size_t>(m_.n_events);
    asleep_.assign(n, 0);
    last_fired_at_.assign(n, -std::numeric_limits<double>::infinity());
    count_.assign(n, 0);
    in_batches_.assign(n, 0);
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
