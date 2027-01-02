// The events that only set flags: where the state rests on the level they wait for, rounding sets
// when they fire, and that is of no matter to the rest of the run
// (docs/development/held-engine.md).

#pragma once

#include <vector>

namespace bngsim {

class NetworkModel;

namespace held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// The flags of an event that writes nothing else (`species` is -1 for any other): it waits for
// `species` to cross a level that does not move, and each species it writes gets a constant, from
// events of that kind alone, the events `writers` lists for it. Nothing reads them but reactions
// whose rates read no species but that one and its flags, and not the time. With `species` on the
// level, such a rate is the same for the rest of the run.
struct Flags {
    int species = -1;
    std::vector<std::vector<int>> writers;
};
Flags find_flags(const NetworkModel &model, int event);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace held
} // namespace bngsim
