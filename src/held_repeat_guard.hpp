// The guards on events of a held run that fire again and again (contract D6): a clamp that fires
// at the size of the tolerances sleeps (GH #95), and events that fire without end at one instant
// end the run (issue #1158).

#pragma once

#include "held_triggers.hpp"

#include <limits>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// The tolerances of a run. `each_atol` is by species, empty where one serves for all.
struct Tolerances {
    double rtol = 0.0;
    double atol = 0.0;
    const std::vector<double> &each_atol;

    double atol_of(std::size_t species) const {
        return each_atol.empty() ? atol : each_atol[species];
    }
};

class RepeatGuard {
  public:
    RepeatGuard(const EventModel &model, const SolverSteps &solver, const Tolerances &tol,
                double t_start, double t_end);

    bool asleep(int ei) const { return asleep_[static_cast<std::size_t>(ei)] != 0; }
    const std::vector<char> &those_asleep() const { return asleep_; }
    // Wakes the clamps whose species stand above the noise of the tolerances again at `x`, an
    // output row. Whether one woke.
    bool wake(const double *x);

    // Counts a batch at `t` that the events `risers` began, from the state `before` to `x`. Throws
    // where batches have fired without end within the root tolerance `root_tol` of each other.
    void note(double t, const std::vector<double> &before, const double *x,
              const std::vector<int> &risers, double root_tol);

  private:
    bool within_tolerances(const std::vector<double> &before, const double *x) const;
    // Whether `t` is as good as the time of the last batch, to the roots' tolerance.
    bool at_the_last_batch(double t, double root_tol) const;
    [[noreturn]] void throw_without_end(double t) const;

    const EventModel &m_;
    const SolverSteps &solver_;
    const Tolerances tol_;
    const double horizon_;
    std::vector<char> asleep_;
    std::vector<double> last_fired_at_;
    std::vector<int> count_; // each one's firings in a row within the tolerances
    // The batches in a row at as good as one time, and the events in them.
    double last_batch_at_ = -std::numeric_limits<double>::infinity();
    long batches_ = 0;
    std::vector<char> in_batches_;
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
