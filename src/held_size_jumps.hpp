// The events of a held run that make a compartment's size jump (issues #74, #1054, #1181).

#pragma once

#include "held_execution.hpp"
#include "held_triggers.hpp"

#include <functional>
#include <string>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

class SizeJumps {
  public:
    explicit SizeJumps(const EventModel &model);

    bool any() const { return any_; }
    // Whether the jump of one compartment writes what the jump of another rescales.
    bool any_follow() const { return any_follow_; }
    bool follows(int a, int b) const;

    // Which of `queue` wait for a jump they follow; empty where none does, or each would.
    std::vector<char> waiting(const EventModel &model, const std::vector<Execution> &queue) const;

  private:
    bool any_ = false;
    bool any_follow_ = false;
    std::vector<std::vector<int>> follows_;
};

// Where a compartment's size jumps more than once at the instant (t, x), has the first of those
// jumps in `queue` rescale its concentrations by the whole of them, and the others stand down.
// Refuses a run with columns, which have no derivative of that.
void rescale_once_each(EventModel &model, Triggers &triggers, const SolverSteps &solver, double t,
                       const double *x, bool with_columns, std::vector<Execution> &queue);

// Writes the values `nv` of event `ei` to `x` and the model at `t`. The concentrations a resize
// rescales come last, by the size the other values leave the compartment with, and into `nv` too.
void write_values(EventModel &model, int ei, std::vector<double> &nv, double t, double *x,
                  const std::function<void(int)> &on_after_fire);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
