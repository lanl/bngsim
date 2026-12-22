// An event that fires because a switch flips: how fast the time it fires at moves.

#pragma once

#include "held_order.hpp"

#include <optional>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

class ColumnsBatch;

// An event whose trigger reads a switch, as `X > 1 + 0.8*w` reads `w`, can turn true because the
// switch flips and not because the state reaches a surface: it fires when the switch does, or just
// after, and moves with it in each column.
class SwitchedEvent {
  public:
    SwitchedEvent(ColumnsBatch &batch, int event);

    // How fast it moves in every column; none where no switch that flips here fired it. Lists the
    // columns that have no derivative here among the batch's ties.
    std::optional<std::vector<double>> speed();

  private:
    // The switches that flipped just before this instant: what reads one may fire a double later,
    // where the switch is strict (`time > T`), or where a root search next looks.
    void add_flipped_just_before();
    // Whether its trigger is true with these of the switches flipped.
    bool fires_with(const std::vector<char> &flipped);
    // Column `j`'s, where several flip that move apart in it: that of the one whose flip fires the
    // event, if it is the same one whichever way the column separates them.
    std::optional<double> speed_apart(std::vector<RateGroup> groups);
    std::optional<double> fired_by(const std::vector<RateGroup> &groups);
    // Where the state came to the threshold just as the switch moved it, which of the two fires
    // the event depends on which way a column moves them.
    void check_own_crossing(const std::vector<double> &speed);
    // Sets every slot the batch changed to its value before it, and `flips`, at the state before.
    void set_before(const std::vector<HeldFlip> &flips);

    ColumnsBatch &b_;
    const int event_;
    Flips flips_;
    std::vector<HeldFlip> back_; // what they hold as the run goes on
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
