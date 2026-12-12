// bngsim/src/held_engine.cpp — the held engine's run loop (issue #2052)
//
// See held_engine.hpp. What it owes, by the contract's numbers
// (docs/development/integrator-contract.md):
//
// * G1: a branch holds between instants. The loop sets a slot only at an
//   instant of its plan.
// * G2: a time crossing is a stop hit exactly. The integrator never steps past
//   the next stop, and returns on it at the double the plan gives.
// * G4: the run restarts exactly at (t*, x(t*)), on the new branches, and the
//   restart takes its first step. It restarts at a smooth pulse's stop too,
//   where no branch flips, as today's engine does (#1286).
// * G6, D1 (a): a row asked at t reports the solution at t, and a row exactly
//   on an instant the side after it: the instants at or before a row are
//   applied before the row is recorded.
// * G7: the flips of one instant are one batch.
// * D2 (a): two instants a double apart are two instants, the second applied
//   with no step, so the solver's refusal of a step that short (CVODES'
//   CV_TOO_CLOSE) never reaches the caller. A row within the solver's roundoff
//   of the start or of a restart is owed the same way (#1646).
// * The comment from PR #2302 on #2052: a right-hand side that is not finite
//   on the branches just set is refused by name, never handed to the solver.

#include "held_engine.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace bngsim::held {

namespace {

// One place the run stops: an instant of the plan, a smooth-pulse stop, or
// both on one double.
struct Stop {
    double t;
    const HeldInstant *instant;
    bool pulse;
};

std::vector<Stop> stops_of(const HeldPlan &plan, double t_start) {
    std::vector<Stop> out;
    out.reserve(plan.instants.size() + plan.stops.size());
    double last = t_start;
    for (const HeldInstant &in : plan.instants) {
        if (!(in.t > last))
            throw std::invalid_argument(
                "run_held: the plan's instants must be after the start and ascending, got " +
                std::to_string(in.t) + " after " + std::to_string(last));
        out.push_back({in.t, &in, false});
        last = in.t;
    }
    std::vector<double> pulses(plan.stops);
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

void run(Integrator &integ, Host &host, const HeldPlan &plan, const std::vector<double> &t_out) {
    if (t_out.empty())
        return;
    const double t0 = t_out.front();
    const std::vector<Stop> stops = stops_of(plan, t0);
    const int n = integ.size();
    std::vector<double> f(static_cast<std::size_t>(n));

    // The branches the run starts on are the side after the start (D1 (a));
    // a model with none is today's, whose start the solver reads first.
    if (!plan.branches.empty()) {
        integ.flows(t0, integ.state(), f.data());
        host.require_finite(t0, integ.state(), f.data());
    }
    host.row(0, t0, integ.state());

    // An instant on the run's last row sets the row's branches (D1 (a)), and
    // nothing is integrated after it: its flows are not handed to the
    // integrator, so they are neither checked (D8) nor restarted from. A model
    // written only up to the run's end (an SBML piecewise with no otherwise,
    // BIOMD0000000527) runs to that end, as on today's engine.
    const double t_last = t_out.back();
    std::size_t k = 0;
    const int n_out = static_cast<int>(t_out.size());
    for (int i = 1; i < n_out; ++i) {
        host.tick();
        const double tout = t_out[static_cast<std::size_t>(i)];
        // Every instant at or before the row, in time order, each as one
        // batch (G7), before the row is recorded (D1 (a)).
        for (; k < stops.size() && stops[k].t <= tout; ++k) {
            host.tick();
            const Stop &s = stops[k];
            if (integ.too_close(s.t)) {
                // D2 (a): a double, or a few, after a restart, which the
                // solver will not step over. The state is where it stands.
                host.in_band(integ.time(), s.t, integ.state());
            } else {
                integ.advance(s.t, s.t);
            }
            // A smooth pulse's stop restarts the run, as today's engine does
            // (#1286): the fall after the peak is taken from a first step.
            const bool steps_on = s.t < t_last;
            bool restart = s.pulse;
            if (s.instant != nullptr && !s.instant->flips.empty()) {
                host.flip(s.instant->flips);
                integ.parameters_changed();
                if (steps_on && std::any_of(s.instant->flips.begin(), s.instant->flips.end(),
                                            [](const HeldFlip &fl) { return fl.in_rhs; })) {
                    integ.flows(s.t, integ.state(), f.data());
                    host.require_finite(s.t, integ.state(), f.data());
                    restart = true;
                }
            }
            if (restart)
                integ.restart(s.t, integ.state());
        }
        if (tout == integ.time()) {
            // A row on the time the run stands at: a restart's row (D1 (a)),
            // or a row asked again.
        } else if (integ.too_close(tout)) {
            host.in_band(integ.time(), tout, integ.state());
        } else {
            const double stop =
                k < stops.size() ? stops[k].t : std::numeric_limits<double>::infinity();
            integ.advance(tout, stop);
        }
        host.row(i, tout, integ.state());
    }
}

} // namespace bngsim::held
