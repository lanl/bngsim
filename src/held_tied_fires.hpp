// The events fired where scheduled switches flip, against those switches.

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

// An event and a switch that cross together may do so at one instant (`time >= 5`), or the event a
// double later, where its trigger is strict (`time > 5` fires at the next double after 5, issue
// #2376). Either way a column that moves the two apart has a derivative only where the events do
// the same with the switches flipped as without: assign the same values with the same partials,
// arm the same events, in the same order, and leave the flows changed as much.
class TiedFires {
  public:
    explicit TiedFires(ColumnsBatch &batch);

    // Lists the columns with no derivative among the batch's ties.
    void check();

  private:
    // Members whose crossings move alike in one column, by their index.
    struct Group {
        double tau = 0.0;
        std::vector<std::size_t> members;
    };
    // The fires of one group, in order, with those they armed.
    struct Tied {
        double tau = 0.0;
        std::vector<std::size_t> fires;
        std::set<int> slots; // the switches those events move
        std::vector<double> x_before;
        std::vector<double> x_after;
    };
    // What those fires do on one setting of the switches.
    struct Replay {
        std::vector<double> x;
        std::vector<char> true_before; // each event's trigger before the batch
        std::vector<char> rose;        // and whether it rose in it
    };

    static std::vector<Group> grouped(const std::vector<std::size_t> &members,
                                      const std::function<double(std::size_t)> &rate);
    // Checks the fires begun by an event moved past its crossing (`moved`), or by one on it.
    void check_against(const Flips &switches, bool moved);
    bool moved_from_crossing(int event) const;
    bool has_derivative(int j);
    Tied fires_of(const Group &firsts) const;
    bool commutes(int j, const Tied &tied, const Flips &switches);

    bool flows_commute(const Tied &tied, const Flips &rhs);
    bool carried_flow_matches(const Tied &tied, const CornerFlows &at) const;
    bool events_do_the_same(const Tied &tied, const Flips &switches);
    Replay replay(const Tied &tied, const std::vector<HeldFlip> &flips);
    double priority(std::size_t fi, const std::vector<HeldFlip> &flips);
    bool partials_match(int j, const Tied &tied, const Flips &switches);
    // Fire `fi` differentiated with the switches as `side` has them; false where it cannot be.
    bool differentiate_on(const std::vector<HeldFlip> &side, std::size_t fi, bool any_tau_moves,
                          crossing::Fire &out);

    // Sets every slot the batch changed to its value before it, and `flips`, for a probe at `x`.
    void set_before(const std::vector<HeldFlip> &flips, const std::vector<double> &x);
    void set_back(const std::vector<HeldFlip> &flips);

    ColumnsBatch &b_;
    const std::size_t n_;
    std::set<int> slots_moved_;       // by the batch's events
    const Flips *switches_ = nullptr; // those checked against now
    std::vector<std::size_t> firsts_; // and the fires checked, without those another fire armed
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
