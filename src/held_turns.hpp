// The switches that turn at one instant of a held run, whose times can be a rounding error apart.

#pragma once

#include "bngsim/held.hpp"
#include "held_engine.hpp"

#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// Whether `flips` set the slot `slot`.
bool sets(const std::vector<HeldFlip> &flips, int slot);

// Leaves out of `flips` those of the slots of `moved`.
void drop_slots(std::vector<HeldFlip> &flips, const std::vector<HeldFlip> &moved);

// A switch that turns at one instant, which can be several times a rounding error apart.
struct Turn {
    int slot;
    double before; // what it holds before the instant
    double after;  // and past all of it
    int rounding;  // HeldFlip::rounding
};

// The switches that turn at one instant.
class Turns {
  public:
    // Adds those of `in`, which the run has not set yet.
    void add(const HeldInstant &in, const Host &host);

    // Leaves out the switches of `moved`, which an event has set.
    void drop(const std::vector<HeldFlip> &moved);

    bool reach(double t, const Host &host) const {
        return !turns_.empty() && host.one_instant(last_, t);
    }

    // Where the last of them turns.
    double last() const { return last_; }

    // Those the instant leaves changed: not a switch that holds at one time alone (`time == 2`).
    // None where the order they turn in is exact.
    std::vector<Turn> in_rounding() const;

    // Whether the time of `turn` can be told from the others' no better than its rounding.
    bool rounded(const Turn &turn) const { return turn.rounding >= (apart_ ? 1 : 2); }

  private:
    std::vector<Turn> turns_;
    double last_ = 0.0;
    bool apart_ = false; // whether they turn at more than one time
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
