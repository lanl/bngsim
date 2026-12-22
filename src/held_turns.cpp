// The switches that turn at one instant of a held run. See held_turns.hpp.

#include "held_turns.hpp"

#include <algorithm>
#include <iterator>
#include <vector>

namespace bngsim::held {

bool sets(const std::vector<HeldFlip> &flips, int slot) {
    return std::any_of(flips.begin(), flips.end(),
                       [&](const HeldFlip &fl) { return fl.slot == slot; });
}

void drop_slots(std::vector<HeldFlip> &flips, const std::vector<HeldFlip> &moved) {
    flips.erase(std::remove_if(flips.begin(), flips.end(),
                               [&](const HeldFlip &fl) { return sets(moved, fl.slot); }),
                flips.end());
}

void Turns::add(const HeldInstant &in, const Host &host) {
    if (in.flips.empty())
        return;
    if (!reach(in.t, host))
        *this = Turns{};
    apart_ = apart_ || (!turns_.empty() && in.t != last_);
    last_ = in.t;
    for (const HeldFlip &fl : in.flips) {
        const auto it = std::find_if(turns_.begin(), turns_.end(),
                                     [&](const Turn &turn) { return turn.slot == fl.slot; });
        if (it == turns_.end())
            turns_.push_back({fl.slot, host.branch(fl.slot), fl.value, fl.rounding});
        else
            it->after = fl.value;
    }
}

void Turns::drop(const std::vector<HeldFlip> &moved) {
    turns_.erase(std::remove_if(turns_.begin(), turns_.end(),
                                [&](const Turn &turn) { return sets(moved, turn.slot); }),
                 turns_.end());
}

std::vector<Turn> Turns::in_rounding() const {
    std::vector<Turn> out;
    std::copy_if(turns_.begin(), turns_.end(), std::back_inserter(out),
                 [](const Turn &turn) { return turn.before != turn.after; });
    if (out.size() < 2 ||
        std::none_of(out.begin(), out.end(), [&](const Turn &turn) { return rounded(turn); }))
        out.clear();
    return out;
}

} // namespace bngsim::held
