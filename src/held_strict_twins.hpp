// A strict trigger beside its non-strict twin on the same threshold (issue #947): of `X > a` and
// `X >= a`, both true where X crosses a, the strict one comes a moment later.

#pragma once

#include "held_triggers.hpp"

#include <utility>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

class StrictTwins {
  public:
    // Finds those of the events `risers`, which turn true at the crossing (t, x).
    void find(EventModel &model, const SolverSteps &solver, const std::vector<int> &risers,
              double t, const double *x);

    // Whether event `ei` still waits for the events of its instant.
    bool waits(int ei) const { return !waits_.empty() && waits_[static_cast<std::size_t>(ei)]; }
    void let_go(int ei) { waits_[static_cast<std::size_t>(ei)] = false; }
    // Whether an event has moved its residual since.
    bool moved(EventModel &model, int ei) const {
        return model.residual(ei) != residual_[static_cast<std::size_t>(ei)];
    }

    // Each strict event with its twin.
    const std::vector<std::pair<int, int>> &pairs() const { return pairs_; }
    void clear() { pairs_.clear(); }

  private:
    std::vector<std::pair<int, int>> pairs_;
    std::vector<bool> waits_; // by event; empty where there are none
    std::vector<double> residual_;
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
