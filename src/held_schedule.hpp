// The stops of a held run: the instants of its plan and the smooth pulses' stops, in order.

#pragma once

#include "bngsim/held.hpp"
#include "held_engine.hpp"
#include "held_turns.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

const double never_again = std::numeric_limits<double>::infinity();
inline double just_after(double t) { return std::nextafter(t, never_again); }
// Whether two times are far enough apart for the run to place a timer at one of them.
inline bool apart(double a, double b) {
    return std::fabs(a - b) > kHeldTimerApart * std::max({std::fabs(a), std::fabs(b), 1.0});
}

// One place the run stops: an instant of the plan, a smooth-pulse stop, or
// both on one double.
struct Stop {
    double t = 0.0;
    std::shared_ptr<const HeldInstant> instant; // null for a pulse's stop alone
    bool pulse = false;
    // Where the plan has the clocks the run may have to land here (HeldInstant::lands_clocks);
    // null for none. StopSchedule::next() gives it.
    std::shared_ptr<const HeldClocks> clocks;
};

// The plan a run has in hand, from the next stop on (G2, #2056). It starts as the instants and
// pulses of a HeldPlan, which has to outlive it. Where an event moves the schedule it takes what
// that changed (HeldRescheduleResult, #2435), in time that grows with the change and only as the
// logarithm of the plan. The pulses, which are few, it takes anew each time.
class StopSchedule {
  public:
    StopSchedule(const HeldPlan &plan, double t_start);

    bool has_next() const { return !stops_.empty(); }
    // The next stop, null after the last. It stays where it is until the run is past it or has the
    // plan of its rest replaced.
    const Stop *peek() const { return stops_.empty() ? nullptr : &stops_.begin()->second; }
    double next_time() const { return stops_.empty() ? never_again : stops_.begin()->first; }
    // The next stop, with the clocks it may have to land.
    Stop next() const;
    void advance();
    // The first stop after `t`, or null.
    const Stop *after(double t) const {
        const auto at = stops_.upper_bound(t);
        return at == stops_.end() ? nullptr : &at->second;
    }
    // Has the run take at `to`, with what is there, those of the event stops of the instant `from`
    // that `which` names, and with `switches` what the instant turns.
    using Which = std::function<bool(const HeldEventStop &)>;
    void move(double from, double to, const Which &which, bool switches);

    // The plan `rr` the events `fired` at `t_now` gave the rest of the run. It starts from the
    // clocks as the run integrated them, which can stand a rounding error to either side of a
    // crossing that is here. What those events do not move keeps to this plan there: the new one
    // neither leaves out a crossing still due nor has one the run has taken again.
    void replace_after(double t_now, HeldRescheduleResult &&rr, const std::vector<int> &fired,
                       const HeldPlan &plan, const Host &host);

    // Puts `placed`, the stops the host gives of `triggers` after the fires of `fired` at `t_now`
    // (Host::timer_stops), in place of theirs, as the plan's replan would have them. False, with
    // nothing changed, where that is the plan's to work out: where one that changes is close to a
    // stop of something else, or where the last replan left something to put right.
    bool place_timers(double t_now, const std::vector<int> &fired, const std::vector<int> &triggers,
                      const std::vector<TimerStop> &placed, const HeldPlan &plan);
    // Whether the stops still to come are those of `other`, to the last bit.
    bool same_rest(const StopSchedule &other) const;

    // The event crossings to read at `t`: those the plan has there, `at_t`, and those it has a
    // rounding error later, at the next stop. An event whose trigger holds already fires with the
    // others, as one tied with them. A strict trigger does not hold yet at its crossing (contract
    // D17), so it waits for its own stop unless another such trigger is read at `t`. So does one
    // that the last run ended on: its clock may read either side here.
    const std::vector<HeldEventStop> &event_stops(const std::vector<HeldEventStop> &at_t, double t,
                                                  const Host &host);

    // The run is at `in`, whose switches it has not set yet.
    void took(const HeldInstant &in, const Host &host);

    // An event has set the switches of `moved`, whatever the plan had them do.
    void moved(const std::vector<HeldFlip> &moved) { turned_.drop(moved); }

    // The switches that turn at the instant `t` is in, those still to come with those it has set.
    Turns turns(double t, const Host &host) const;

  private:
    using Instant = std::shared_ptr<const HeldInstant>;
    using Clocks = std::shared_ptr<const HeldClocks>;

    // Where the plan has the clocks `stop` may have to land; null for none.
    Clocks clocks_of(const Stop &stop) const;
    // Has the run take `in` at `t`, or nothing where it is null, in place of what it has there.
    // `clocks`: as Stop::clocks where it is not the plan's in hand.
    void put(double t, Instant in, Clocks clocks = nullptr);
    void set_pulses(const std::vector<double> &pulses, double t_start);
    // Changes by `change` what the run takes at `t` from what the plan has there, until the next
    // replan. An instant left with nothing to do is taken out.
    template <class Change> void amend(double t, const Change &change, Clocks clocks = nullptr);

    // Puts what `rr` changed after `t_now` into the plan as it was given, less what the run has
    // amended.
    void splice(double t_now, HeldRescheduleResult &&rr);

    // The next crossing the plan has of each switch and trigger the run has taken one of.
    std::map<int, double> next_of_those_taken() const;
    // Drops each crossing the run has taken. A plan that starts from a clock as the run
    // integrated it has the crossing again where the clock stands short of it, by the rounding of
    // every step: beside a fast species that is thousands of doubles, not one instant's. It is
    // the one nearer to when the run took it than to the next one the last plan had, `due`.
    void drop_taken(const std::map<int, double> &due);

    // What the plan has an instant at a rounding error after `t`.
    std::vector<Stop> just_past(double t, const Host &host) const;
    // Keeps what the last plan had there, `due`, and this one leaves out: its switches and its
    // triggers' crossings, less those of `slots` and `triggers`, which the events moved.
    void keep_due(double t_now, const std::vector<Stop> &due, std::set<int> slots,
                  std::set<int> triggers, const Host &host);

    // The stops of `triggers` that change: by time, those they are to have there (place_timers).
    using Changes = std::map<double, std::vector<HeldEventStop>>;
    std::optional<Changes> changes(const std::vector<int> &triggers,
                                   const std::vector<TimerStop> &placed,
                                   const HeldPlan &plan) const;
    // Whether every stop closer to `t` than kHeldTimerApart is of `triggers` alone.
    bool theirs_alone(double t, const std::vector<int> &triggers) const;

    // Lists the crossings of `in` at `t` in crossings_, or takes them out.
    void list(double t, const HeldInstant *in, bool listed);

    std::map<double, Stop> stops_; // those still to come
    Clocks clocks_;                // where the plan has the moving clocks
    std::vector<double> pulses_;   // the pulses' stops
    // What the plan as it was given has at each time the run amended: null for nothing.
    std::map<double, Instant> as_given_;
    // When each switch and trigger crosses, from the run's first replan on. Their keys are those of
    // taken_.
    std::optional<std::map<int, std::set<double>>> crossings_;

    // Where the run has placed timers itself since the last replan.
    std::set<double> placed_at_;

    double start_over_; // HeldPlan::start_over
    std::vector<HeldEventStop> read_;
    Turns turned_; // the switches the run has set at its last instant
    // When the run took the last crossing of each switch and trigger, until a plan has it past. A
    // switch's key is its slot, and a trigger's -1 less its event's index.
    std::map<int, double> taken_;
};

// Checks the clocks a plan lists against the model's `n` species.
void check_clocks(const HeldClocks &clocks, int n);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
