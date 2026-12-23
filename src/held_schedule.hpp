// The stops of a held run: the instants of its plan and the smooth pulses' stops, in order.

#pragma once

#include "bngsim/held.hpp"
#include "held_engine.hpp"
#include "held_turns.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <set>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

const double never_again = std::numeric_limits<double>::infinity();
inline double just_after(double t) { return std::nextafter(t, never_again); }

// One place the run stops: an instant of the plan, a smooth-pulse stop, or
// both on one double.
struct Stop {
    double t;
    const HeldInstant *instant;
    bool pulse;
};

// Dynamic schedule of stops (G2, #2056): starts as a zero-copy view over
// plan.instants / plan.stops, and replaces all future stops after `t_now` when
// an event moves a scheduled clock, switch, or smooth pulse.
struct StopSchedule {
    std::vector<HeldInstant> dyn_instants;
    std::vector<Stop> stops;
    std::size_t idx = 0;

    StopSchedule(const HeldPlan &plan, double t_start);

    bool has_next() const { return idx < stops.size(); }
    const Stop *peek() const { return idx < stops.size() ? &stops[idx] : nullptr; }
    double next_time() const {
        return idx < stops.size() ? stops[idx].t : std::numeric_limits<double>::infinity();
    }
    void advance() {
        if (idx < stops.size())
            ++idx;
    }

    // The plan `rr` the events `fired` at `t_now` gave the rest of the run. It starts from the
    // clocks as the run integrated them, which can stand a rounding error to either side of a
    // crossing that is here. What those events do not move keeps to this plan there: the new one
    // neither leaves out a crossing still due nor has one the run has taken again.
    void replace_after(double t_now, HeldRescheduleResult &&rr, const std::vector<int> &fired,
                       const HeldPlan &plan, const Host &host);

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
    // Drops from `next` each crossing the run has taken. A plan that starts from a clock as the run
    // integrated it has the crossing again where the clock stands short of it, by the rounding of
    // every step: beside a fast species that is thousands of doubles, not one instant's. It is
    // the one nearer to when the run took it than to the next one this plan has.
    void drop_taken(std::vector<HeldInstant> &next);

    // What this plan has due a rounding error after `t_now` and `next` leaves out: its switches and
    // its triggers' crossings, less those of `slots` and `triggers`, which the events moved.
    std::vector<HeldInstant> still_due(double t_now, const std::vector<HeldInstant> &next,
                                       std::set<int> slots, std::set<int> triggers,
                                       const Host &host) const;

    double start_over_; // HeldPlan::start_over
    std::vector<HeldEventStop> read_;
    Turns turned_; // the switches the run has set at its last instant
    // When the run took the last crossing of each switch and trigger, until a plan has it past. A
    // switch's key is its slot, and a trigger's -1 less its event's index.
    std::map<int, double> taken_;
};

// Checks the clocks an instant lists against the model's `n` species.
void check_clocks(const HeldInstant &in, int n);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
