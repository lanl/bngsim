// The events of a held run that have triggered and wait out their delay.

#pragma once

#include "held_triggers.hpp"

#include <vector>

namespace bngsim::held {

#if defined(__GNUC__)
#pragma GCC visibility push(hidden)
#endif

struct PendingEvent {
    int event_idx = -1;
    double apply_time = 0.0;
    std::vector<double> frozen_values; // read at the trigger time, where the event asks for that
};

class PendingEvents {
  public:
    // When the first of them is due; infinity where there is none.
    double earliest() const;

    void add(PendingEvent pe);
    // Takes out those due at `t`, in the order they were added.
    std::vector<PendingEvent> take_due(double t);
    // Drops those of event `ei`; and those of each event that does not persist and whose trigger
    // holds no longer.
    void drop_of(int ei);
    bool has(int ei) const;
    void drop_lapsed(const EventModel &model, const Triggers &triggers);

    std::vector<PendingEvent> &all() { return all_; }

  private:
    std::vector<PendingEvent> all_;
    mutable bool changed_ = true; // since earliest_ was worked out
    mutable double earliest_ = 0.0;
};

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif

} // namespace bngsim::held
