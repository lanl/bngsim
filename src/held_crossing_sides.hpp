// A rooted event found on its threshold: which side of it the trigger goes to (issue #2056).

#pragma once

#include "held_triggers.hpp"

#include <limits>
#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

// The event roots of a held run, by event.
class EventRoots {
  public:
    using Entry = HeldRootRuntime::EventRootEntry;

    EventRoots(const HeldPlan &plan, int n_events);

    HeldRootRuntime *runtime = nullptr;

    // The compiled root of event `ei`, null where it has none, and what the plan has of it.
    const Entry *of(int ei) const;
    const HeldEventRoot &planned(int ei) const {
        return plan_.event_roots[static_cast<std::size_t>(index_[static_cast<std::size_t>(ei)])];
    }

  private:
    const HeldPlan &plan_;
    std::vector<int> index_; // by event, into HeldPlan::event_roots; -1 for none
};

// The residuals of the rooted events where the run is, at (t, x).
class EventResiduals {
  public:
    EventResiduals(EventModel &model, const EventRoots &roots, double root_tol, double t,
                   const double *x)
        : m_(model), roots_(roots), root_tol_(root_tol), t_(t), x_(x) {}

    double of(int ei) const;
    // Its rate along the flows, 0 where it has no residual. Where that is 0, the residual a root
    // tolerance on, whose sign is the side the state goes to.
    double drift(int ei);
    // The flows, worked out where they are first asked for.
    const std::vector<double> &flows();
    void forget_flows() { flows_.clear(); }

  private:
    EventModel &m_;
    const EventRoots &roots_;
    const double root_tol_;
    const double t_;
    const double *x_;
    std::vector<double> flows_;
};

// Per event, the side of its threshold the last read took for it. The state may stand a rounding
// error short of that side.
class CrossingSides {
  public:
    explicit CrossingSides(int n_events)
        : side_(static_cast<std::size_t>(n_events), 0),
          residual_(static_cast<std::size_t>(n_events), 0.0) {}

    // Starts a read at (t, x). Read again a double later, where the time alone has moved on, an
    // event is still on the side it took: read as it stands, it would fall there, and rise and
    // fire once more. A switch that has moved the threshold since has it read as it stands.
    void begin_read(EventModel &model, const EventResiduals &residuals, double t, const double *x);

    // +1 or -1; 0 where the trigger is to be read as it stands.
    int of(int ei) const { return side_[static_cast<std::size_t>(ei)]; }
    void take(int ei, int side, double residual) {
        side_[static_cast<std::size_t>(ei)] = static_cast<signed char>(side);
        residual_[static_cast<std::size_t>(ei)] = residual;
    }
    // Lets go of the side of event `ei` where an event has moved its residual, or has written what
    // its trigger reads (`written`) and left a state that does not go to that side: before it and
    // after, `piecewise(X, Y < 0.6, 0) - 2` is -2 at Y = 0.6 and at Y = 1.6.
    void let_go_if_moved(int ei, EventResiduals &residuals, bool written);

  private:
    std::vector<signed char> side_;
    std::vector<double> residual_; // where it took the side
    double last_read_at_ = -std::numeric_limits<double>::infinity();
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
