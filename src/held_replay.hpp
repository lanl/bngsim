// The events that fired at an instant, fired again from another state or on other switches: for
// whether an order of what happens there changes what is left (contract D12, D15).

#pragma once

#include "held_engine.hpp"

#include <cstddef>
#include <map>
#include <optional>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// What a fire reads: `now`, or where its values are those of its trigger's time, what the fire
// `after` left (of those in `left`), and `start` where there is none.
const std::vector<double> &read_by(bool from_trigger_time, const std::optional<std::size_t> &after,
                                   const std::map<std::size_t, std::vector<double>> &left,
                                   const std::vector<double> &now,
                                   const std::vector<double> &start);

struct Replay {
    std::vector<double> x; // what the fires leave
    std::vector<int> rose; // how often each event's trigger rose in them, by event
};

// Fires those of `records` listed in `fires` again, in that order, from the state `x`, on the
// switches as they are set. One whose values wait on no other's reads `at_trigger` for its
// trigger's time.
Replay fire_again(Host &host, double t, const std::vector<HeldEventFireInfo> &records,
                  const std::vector<std::size_t> &fires, const std::vector<double> &x,
                  const std::vector<double> &at_trigger);

// All of `records`, in the order they fired.
std::vector<std::size_t> all_of(const std::vector<HeldEventFireInfo> &records);

// Adds the rises `more` to `rose`.
void add_rises(std::vector<int> &rose, const std::vector<int> &more);

// Leaves the events of `records` that no other set off out of two counts of rises: they fire at
// their own crossings, and may read either side of them.
void drop_first_events(const std::vector<HeldEventFireInfo> &records, std::vector<int> &a,
                       std::vector<int> &b);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
