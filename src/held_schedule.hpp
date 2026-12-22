// The stops of a held run: the instants of its plan and the smooth pulses' stops, in order.

#pragma once

#include "bngsim/held.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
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
    void replace_after(double t_now, std::vector<HeldInstant> &&new_instants,
                       const std::vector<double> &new_stops);
};

// Checks the clocks an instant lists against the model's `n` species.
void check_clocks(const HeldInstant &in, int n);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
