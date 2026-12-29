// The guards on events of a held run that fire again and again (contract D6): a clamp that fires
// at the size of the tolerances sleeps (GH #95), and events that fire without end at one instant
// end the run (issue #1158). So does one that puts back what its own trigger reads where the flow
// makes it true again at once (issue #2060).

#pragma once

#include "held_triggers.hpp"

#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

class RepeatGuard {
  public:
    RepeatGuard(EventModel &model, const SolverSteps &solver, const Tolerances &tol, double t_start,
                double t_end);

    bool asleep(int ei) const { return asleep_[static_cast<std::size_t>(ei)] != 0; }
    const std::vector<char> &those_asleep() const { return asleep_; }
    // Wakes the clamps whose species stand above the noise of the tolerances again at `x`, an
    // output row. Whether one woke.
    bool wake(const double *x);

    // Counts a batch at `t` that the events `risers` began, from the state `before` to `x`. Throws
    // where batches have fired without end within the root tolerance `root_tol` of each other.
    void note(double t, const std::vector<double> &before, const double *x,
              const std::vector<int> &risers, double root_tol);

    // What an event has turned its own trigger false by: its time, and the species it set of those
    // the trigger reads, with their values. Empty where it has not.
    using Off = std::pair<double, std::vector<std::pair<int, double>>>;

    // Event `ei` has fired at `t`, and turned its own trigger false by setting the species of
    // `set`, which the trigger reads, to those values. With none, it has not.
    void turned_itself_off(int ei, double t, std::vector<std::pair<int, double>> set);
    // Watches species `sp`, which an event sets and its own trigger reads.
    void watch(int sp);
    bool watches() const { return !watched_.empty(); }
    // What a run that goes on from this one takes over: largest() and off(). `left` is the state
    // this one ends in, and `x` the one the next starts from: what was set since is let go of.
    const std::vector<std::pair<int, double>> &largest() const { return watched_; }
    const std::vector<Off> &off() const { return off_; }
    void carry_on(const std::vector<std::pair<int, double>> &largest, const std::vector<Off> &off,
                  const std::vector<double> &left, const double *x);
    // The run has come to (t, x), with every event up to there fired. Throws where the trigger of
    // one that turned itself off is true again, the event has not fired for it, and the state is
    // far from where the event had put it, or would now: `at (N > 3): N = 3`, where N grows at 3,
    // and `at (N > K): N = K`, where K falls. `draws` are those of the event assignments.
    void refuse_one_left_behind(double t, const double *x, std::mt19937_64 &draws);

  private:
    bool within_tolerances(const std::vector<double> &before, const double *x) const;
    // Whether `t` is as good as the time of the last batch, to the roots' tolerance.
    bool at_the_last_batch(double t, double root_tol) const;
    double largest_of(int sp) const;
    // Whether species `sp` is further from the value `from` than the solver's error can have it.
    bool is_far(int sp, const double *x, double from) const;
    double would_set(int ei, int sp) const;
    [[noreturn]] void throw_left_behind(int ei, int sp, const Off &off) const;
    [[noreturn]] void throw_without_end(double t) const;

    EventModel &m_;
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
    std::vector<Off> off_; // by event
    // Species, and the largest size each has had but where refuse_one_left_behind() finds it so.
    std::vector<std::pair<int, double>> watched_;
    int n_off_ = 0;
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
