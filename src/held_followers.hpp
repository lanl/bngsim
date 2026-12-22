// What fires or turns because a switch of a held run flipped, and not at a crossing of its own:
// how fast it moves in every sensitivity column (contract G5, D12).

#pragma once

#include "bngsim/held.hpp"
#include "held_column_jump.hpp"
#include "held_engine.hpp"
#include "integrator.hpp"

#include <cstddef>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// The switches one instant flips, each with its value before and after and how fast its crossing
// moves in every column.
struct FlipsHere {
    std::vector<HeldFlip> before;
    std::vector<HeldFlip> after;
    std::vector<std::vector<double>> speeds;

    void add(const HeldFlip &was, const HeldFlip &is, std::vector<double> speed);
};

// Adds to `flips` the switches that flipped just before `t`. What reads one may fire a double after
// it, where the switch is strict (`time > T`), or where a root search next looks. On the run's
// first double those are the ones on its start.
void add_flips_just_before(FlipsHere &flips, const RecentBatch &last, const HeldPlan &plan,
                           double t0, double t, double root_tol, int nc);

// How fast an event moves that came of what happened a double before it, where reading its trigger
// again does not tell of what: its clocks have not moved yet, or an event there moved a switch onto
// that time. It is the speed all of that has in a column, and NaN, which the run refuses, where
// they differ. An event there tells only that nothing moved, for what it moved may be elsewhere.
void speed_just_past(const FlipsHere &flips, const RecentEventBatch &events, double t,
                     std::vector<double> &speed);

// What follows the switches that flip at one instant: an event whose trigger reads one, as
// `X > 1 + 0.8*w` reads `w`, or another switch whose argument does. It turns when the switch does,
// not at a crossing of its own, and moves with it in every column. To find out which switch it
// follows, the slots are set each way the switches can stand, at the state before the instant;
// put_back() sets them as the run holds them.
class Followers {
  public:
    // `before` is every slot the instant changed, its events' too, as it was before.
    Followers(Integrator &integ, Host &host, const HeldPlan &plan, double t,
              const std::vector<double> &x, std::vector<HeldFlip> before, FlipsHere flips);

    // How fast what `turned` tells of moves in every column. Where several switches flip that move
    // apart in one, that is the speed of the switch that turns it, if it is the same one whichever
    // way the column separates them; else the column has no derivative here and is added to
    // `at_a_tie`. None where these switches did not turn it.
    std::optional<std::vector<double>> speed_of(const std::function<bool()> &turned,
                                                std::vector<int> &at_a_tie);

    // An event's. `own_crossing` reads its own crossing of its threshold: where the state came to
    // that just as the switch moved it, which of the two fires the event depends on which way a
    // column moves them.
    std::optional<std::vector<double>>
    speed_of_event(int event, double root_tol,
                   const std::function<HeldEventRootTau()> &own_crossing,
                   std::vector<int> &at_a_tie);

    // `x` is the state after the instant.
    void put_back(const std::vector<double> &x);

  private:
    using Group = std::pair<double, std::vector<std::size_t>>; // flips that move together

    void keep(int slot) { kept_.push_back(HeldFlip{slot, host_.branch(slot), true, {}, {}}); }

    // The slots with a surface of their own that follow too: those that are not among the flips
    // and whose argument gives the side they stood on before the instant. It may not for a state
    // at rest on its threshold, whose side the run settled; such a slot stays as it was.
    void find_rooted();
    // Those of them that stand on another side than their argument gives, with that side.
    std::vector<HeldFlip> rooted_off();
    // Sets every slot as it is with these of the switches flipped.
    void stand(const std::vector<char> &flipped);
    bool turned_with(const std::vector<char> &flipped, const std::function<bool()> &turned) {
        stand(flipped);
        return turned();
    }

    std::vector<Group> groups_in(std::size_t j) const;
    // The speed of the group that turns it, whichever way the column separates them.
    std::optional<double> turned_apart(std::vector<Group> groups,
                                       const std::function<bool()> &turned);
    // The speed of the group whose flip turns it, when they flip in this order; none if several do.
    std::optional<double> turned_by(const std::vector<Group> &groups,
                                    const std::function<bool()> &turned);

    Integrator &integ_;
    Host &host_;
    const HeldPlan &plan_;
    const double t_;
    const std::vector<double> &x_;
    const std::vector<HeldFlip> before_;
    const FlipsHere flips_;
    std::vector<HeldFlip> kept_;                              // as the run holds them
    std::vector<std::pair<std::size_t, std::size_t>> rooted_; // surface, and which of its slots
    std::vector<double> u_;
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
