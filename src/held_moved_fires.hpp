// A strict event fire moved to the double after its crossing (`time > 5` fires at the next double
// after 5), beside switches scheduled on the crossing itself (issue #2376).

#pragma once

#include "crossing_record.hpp"
#include "held_engine.hpp"
#include "held_order.hpp"

#include <cstddef>
#include <functional>
#include <set>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

class ColumnsBatch;

// The event and the switches cross together, though the run takes the switches a double earlier.
// A column that moves the two apart has a derivative only where the events do the same with the
// switches flipped as without: assign the same values with the same partials, arm the same
// events, in the same order, and leave the flows changed as much.
class MovedFires {
  public:
    explicit MovedFires(ColumnsBatch &batch);

    // Lists the columns with no derivative among the batch's ties.
    void check();

  private:
    // Members whose crossings move alike in one column, by their index.
    struct Group {
        double tau = 0.0;
        std::vector<std::size_t> members;
    };
    // The moved fires of one group, in order, with those they armed.
    struct Moved {
        double tau = 0.0;
        std::vector<std::size_t> fires;
        std::set<int> slots; // the switches those events move
        std::vector<double> x_before;
        std::vector<double> x_after;
    };
    // What the moved fires do on one setting of the switches.
    struct Replay {
        std::vector<double> x;
        std::vector<char> true_before; // each event's trigger before the batch
        std::vector<char> rose;        // and whether it rose in it
    };

    static std::vector<Group> grouped(const std::vector<std::size_t> &members,
                                      const std::function<double(std::size_t)> &rate);
    bool has_derivative(int j);
    Moved moved_fires(const Group &firsts) const;
    bool commutes(int j, const Moved &moved, const Flips &switches);

    bool flows_commute(const Moved &moved, const Flips &rhs);
    bool carried_flow_matches(const Moved &moved, const CornerFlows &at) const;
    bool events_do_the_same(const Moved &moved, const Flips &switches);
    Replay replay(const Moved &moved, const std::vector<HeldFlip> &flips);
    double priority(std::size_t fi, const std::vector<HeldFlip> &flips);
    bool partials_match(int j, const Moved &moved, const Flips &switches);
    // Fire `fi` differentiated on the branches before `switches`; false where it cannot be.
    bool differentiate_before(std::size_t fi, const Flips &switches, bool any_tau_moves,
                              crossing::Fire &out);

    // Sets every slot the batch changed to its value before it, and `flips`, for a probe at `x`.
    void set_before(const std::vector<HeldFlip> &flips, const std::vector<double> &x);
    void set_back(const std::vector<HeldFlip> &flips);

    ColumnsBatch &b_;
    const std::size_t n_;
    std::vector<std::size_t> firsts_; // the moved fires no other fired
    std::set<int> slots_moved_;       // by the batch's events
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
