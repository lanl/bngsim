// The guard of a held run against crossings that never end (contract D6, G10; issue #2057).

#pragma once

#include "held_engine.hpp"
#include "integrator.hpp"

#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// Whether a function that crossed zero at a `speed`, and again after `gap`, went no further from it
// between the two than `tolerance`: which side it was on is then set by the run's error. On its way
// out and back at this speed at either end, it went a quarter of speed·gap.
inline bool stayed_within(double tolerance, double speed, double gap) {
    return std::fabs(speed) * gap < 4.0 * tolerance;
}

// A slide is followed as one (held_slides.hpp), so the run stops at none of the crossings it would
// chatter through. What is left are crossings that go on for ever: `sin(1/(T - time())) > 0`'s
// pile up at T, and those of a state that spirals onto a surface come ever closer together. The
// guard counts each switch's crossings and refuses the run, by name (solver.chattering), where
// many in a row lie closer together than the run can tell apart.
class CrossingGuard {
  public:
    CrossingGuard(Integrator &integ, Host &host, const HeldPlan &plan, double t_span)
        : integ_(integ), host_(host), plan_(plan), t_span_(t_span), of_(plan.roots.size()) {}

    // The run stands at `t` on the crossings `hits`, the branches as they were before them.
    void stopped_at(double t, const std::vector<RootHit> &hits);

    // Refuses the run by the same name where each of a switch's last gaps is a fraction of the one
    // before, and the instant they close in on is still to come: the run is about to be refused for
    // what it meets there, and this is why.
    void refuse_if_closing_in(double t) const;

  private:
    struct Crossings {
        double t = std::numeric_limits<double>::quiet_NaN();  // the last
        double gap = std::numeric_limits<double>::infinity(); // from the one before it
        double shrinks_by = 1.0;                              // the last gap over the one before
        long count = 0;
        int close = 0;       // how many gaps in a row were too short to tell the two ends apart
        double widest = 0.0; // of those
        int shrinking = 0;   // how many in a row were a fraction of the one before
    };

    bool too_close(int r, double t, double gap) const;
    [[noreturn]] void refuse(int r, double t, const std::string &why) const;

    Integrator &integ_;
    Host &host_;
    const HeldPlan &plan_;
    const double t_span_;
    std::vector<Crossings> of_; // by surface
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
