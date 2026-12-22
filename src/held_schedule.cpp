// The stops of a held run. See held_schedule.hpp.

#include "held_schedule.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bngsim::held {

namespace {

std::vector<Stop> build_stops(const std::vector<HeldInstant> &instants,
                              const std::vector<double> &pulse_stops, double t_start,
                              bool strict_ascending) {
    std::vector<Stop> out;
    out.reserve(instants.size() + pulse_stops.size());
    double last = t_start;
    for (const HeldInstant &in : instants) {
        if (!(in.t > last)) {
            if (strict_ascending) {
                throw std::invalid_argument(
                    "run_held: the plan's instants must be after the start and ascending, got " +
                    std::to_string(in.t) + " after " + std::to_string(last));
            }
            continue;
        }
        out.push_back({in.t, &in, false});
        last = in.t;
    }
    std::vector<double> pulses(pulse_stops);
    std::sort(pulses.begin(), pulses.end());
    for (double t : pulses) {
        if (!(t > t_start))
            continue;
        out.push_back({t, nullptr, true});
    }
    // An instant and a pulse stop on one double are one stop: the instant,
    // restarted as a pulse stop is.
    std::stable_sort(out.begin(), out.end(), [](const Stop &a, const Stop &b) {
        return a.t < b.t || (a.t == b.t && a.instant != nullptr && b.instant == nullptr);
    });
    std::vector<Stop> merged;
    merged.reserve(out.size());
    for (const Stop &s : out) {
        if (!merged.empty() && merged.back().t == s.t) {
            merged.back().pulse = merged.back().pulse || s.pulse;
            continue;
        }
        merged.push_back(s);
    }
    return merged;
}

} // namespace

StopSchedule::StopSchedule(const HeldPlan &plan, double t_start)
    : stops(build_stops(plan.instants, plan.stops, t_start, /*strict_ascending=*/true)) {}

void StopSchedule::replace_after(double t_now, std::vector<HeldInstant> &&new_instants,
                                 const std::vector<double> &new_stops) {
    dyn_instants = std::move(new_instants);
    stops = build_stops(dyn_instants, new_stops, t_now, /*strict_ascending=*/false);
    idx = 0;
}

void check_clocks(const HeldInstant &in, int n) {
    if (in.clocks.size() != in.clock_values.size())
        throw std::invalid_argument("run_held: an instant at t = " + std::to_string(in.t) +
                                    " has " + std::to_string(in.clock_values.size()) +
                                    " clock values for " + std::to_string(in.clocks.size()) +
                                    " clocks");
    for (int i : in.clocks)
        if (i < 0 || i >= n)
            throw std::invalid_argument("run_held: an instant at t = " + std::to_string(in.t) +
                                        " names clock species " + std::to_string(i) +
                                        ", which the model does not have");
}

} // namespace bngsim::held
